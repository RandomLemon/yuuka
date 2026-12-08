#include "../common.cuh"

#include <type_traits>
#include "../quant.cuh"
#include "../yuuka_kernels.h"

namespace {

constexpr unsigned kThreads = 256;
constexpr unsigned kNormThreads = kThreads / 4;
constexpr unsigned kHCMixWidth = 2560 / 4;
constexpr unsigned kHCMixStreams = 4;
constexpr unsigned kWave = 32;
constexpr unsigned kStreamsPerRow = 4;
constexpr unsigned kHCMixTiles = kHCMixWidth / kWave;
constexpr unsigned kHCMixThreads = kHCMixStreams * kWave;
constexpr unsigned kMaxVectorBlocks = UINT32_MAX / kThreads;
// The fused reduce/combine stages the updated residual row in LDS. The static
// scratch of the kernel is about 5 KiB, so the stage is bounded to keep the
// whole workgroup inside the 64 KiB LDS limit.
constexpr size_t kMaxCombineStageBytes = 56 * 1024;

__global__ void replicate(float * dst, const float * src, uint64_t hidden,
                          uint64_t streams, uint64_t elements) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < elements; i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = src[i / hidden / streams * hidden + i % hidden];
    }
}

template <bool WriteBF16>
__global__ void norm(float * dst, uint16_t * bf16, const float * src, const float * weight,
                     uint64_t hidden, uint64_t streams, float eps) {
    __shared__ float scratch[kThreads];
    const uint64_t group = blockIdx.x;
    src += group * hidden;
    dst += group * hidden;
    weight += group % streams * hidden;
    float sq = 0.0f;
    for (uint64_t c = threadIdx.x; c < hidden; c += blockDim.x) {
        sq += src[c] * src[c];
    }
    const float scale = rsqrtf(block_reduce_sum<kThreads>(sq, scratch) / float(hidden) + eps);
    for (uint64_t c = threadIdx.x; c < hidden; c += blockDim.x) {
        const float value = src[c] * scale * weight[c];
        dst[c] = value;
        if constexpr (WriteBF16) bf16[group * hidden + c] = bf16_rne(value);
    }
}

__global__ void scale_silu(float * x, uint64_t elements, float scale) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < elements; i += uint64_t(gridDim.x) * blockDim.x) {
        x[i] = gate_activation(x[i] * scale, YUUKA_GATE_SILU);
    }
}

__global__ void read_mix(float * out, const float * normed, const float * gate,
                          uint64_t hidden, uint64_t streams, uint64_t elements) {
    const float inv = 1.0f / float(streams);
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < elements; i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t base = i / hidden * streams * hidden + i % hidden;
        float sum = 0.0f;
        for (uint64_t s = 0; s < streams; ++s) {
            const uint64_t j = base + s * hidden;
            sum += normed[j] * gate_activation(gate[j], YUUKA_GATE_SIGMOID);
        }
        out[i] = inv * sum;
    }
}

__global__ void write_combine(float * residual, const float * sub_out, const float * inject,
                               uint64_t hidden, uint64_t streams, uint64_t elements) {
    const float inv = 1.0f / float(streams);
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < elements; i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t group = i / hidden;
        const uint64_t j = group / streams * hidden + i % hidden;
        const float gate = 2.0f * gate_activation(inject[group] * inv, YUUKA_GATE_SIGMOID);
        residual[i] += gate * sub_out[j];
    }
}

__global__ void replicate_vec4(float4 * dst, const float4 * src,
                                 uint64_t width, uint64_t streams) {
    const uint64_t row = blockIdx.x;
    for (uint64_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float4 v = src[row * width + c];
        for (uint64_t s = 0; s < streams; ++s) dst[(row * streams + s) * width + c] = v;
    }
}

template <bool WriteBF16, bool Update>
__global__ void norm_vec4(float4 * dst, uint2 * bf16, const float4 * src,
                         const float4 * weight, uint64_t width, uint64_t streams,
                         float eps, float4 * residual, const float4 * sub_out,
                         const float * inject) {
    __shared__ float4 scratch[kNormThreads];
    __shared__ float scale;
    const uint64_t group = blockIdx.x;
    src += group * width;
    dst += group * width;
    weight += group % streams * width;
    float gate = 0.0f;
    if constexpr (Update) {
        residual += group * width;
        sub_out += group / streams * width;
        gate = 2.0f * gate_activation(inject[group] * (1.0f / float(streams)), YUUKA_GATE_SIGMOID);
    }
    // Each vector lane preserves four adjacent lanes of the scalar kernel.
    // Its tree adds equal components until the final two scalar levels.
    float4 sq{};
    for (uint64_t c = threadIdx.x; c < width; c += kNormThreads) {
        float4 v = src[c];
        if constexpr (Update) {
            const float4 u = sub_out[c];
            v = make_float4(v.x + gate * u.x, v.y + gate * u.y,
                            v.z + gate * u.z, v.w + gate * u.w);
            residual[c] = v;
        }
        sq.x = fmaf(v.x, v.x, sq.x);
        sq.y = fmaf(v.y, v.y, sq.y);
        sq.z = fmaf(v.z, v.z, sq.z);
        sq.w = fmaf(v.w, v.w, sq.w);
    }
    scratch[threadIdx.x] = sq;
    __syncthreads();
    if (threadIdx.x < kWave) {
        const float4 hi = scratch[threadIdx.x + kWave];
        sq.x += hi.x;
        sq.y += hi.y;
        sq.z += hi.z;
        sq.w += hi.w;
        #pragma unroll
        for (int stride = kWave / 2; stride > 0; stride >>= 1) {
            sq.x += __shfl_down(sq.x, stride);
            sq.y += __shfl_down(sq.y, stride);
            sq.z += __shfl_down(sq.z, stride);
            sq.w += __shfl_down(sq.w, stride);
        }
        if (threadIdx.x == 0) {
            const float sum = (sq.x + sq.z) + (sq.y + sq.w);
            scale = rsqrtf(__fadd_rn(sum / float(4 * width), eps));
        }
    }
    __syncthreads();
    for (uint64_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float4 v = src[c], w = weight[c];
        const float4 result = make_float4(v.x * scale * w.x, v.y * scale * w.y,
                                          v.z * scale * w.z, v.w * scale * w.w);
        dst[c] = result;
        if constexpr (WriteBF16) bf16[group * width + c] = pack_bf16x4(result);
    }
}

__device__ __forceinline__ float expand_bf16(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ void store_residual_nt(float4 * dst, float4 value) {
    // The residual is written once and read by the next sublayer's norm after
    // a barrier; the streaming hint keeps it out of the MALL-resident window.
    using Vec4f = float __attribute__((ext_vector_type(4)));
    const Vec4f v = {value.x, value.y, value.z, value.w};
    __builtin_nontemporal_store(v, reinterpret_cast<Vec4f *>(dst));
}

// One workgroup per token row keeps the four streams in one launch. Each
// stream still runs on kNormThreads threads, so the FP32 RMS reduction tree is
// bit-identical to norm_vec4. The final loop reuses the exact normalized
// registers for the optional four-channel injection dot product.
template <bool WriteBF16, bool Update, bool FuseInject, bool WriteScales = false,
          bool PackedInput = false, bool InjectQ8 = false>
__global__ void norm_vec4_row(float4 * dst, uint2 * bf16, const float4 * src,
                              const float4 * weight, uint64_t width, uint64_t streams,
                              float eps, float4 * residual, const float4 * sub_out,
                              const float * inject, const uint2 * inject_w,
                              float * inject_out, float * scales_out = nullptr) {
    __shared__ float4 scratch[kStreamsPerRow][kNormThreads];
    __shared__ float scale[kStreamsPerRow];
    __shared__ float partial[kStreamsPerRow][4][kNormThreads];
    const unsigned s = threadIdx.x / kNormThreads;
    const unsigned tid = threadIdx.x % kNormThreads;
    const uint64_t group = uint64_t(blockIdx.x) * streams + s;
    src += group * width;
    weight += s * width;
    float gate = 0.0f;
    if constexpr (Update) {
        residual += group * width;
        sub_out += uint64_t(blockIdx.x) * width;
        gate = 2.0f * gate_activation(inject[group] * (1.0f / float(streams)),
                                      YUUKA_GATE_SIGMOID);
    }
    float4 sq{};
    for (uint64_t c = tid; c < width; c += kNormThreads) {
        float4 v = src[c];
        if constexpr (Update) {
            const float4 u = sub_out[c];
            v = make_float4(v.x + gate * u.x, v.y + gate * u.y,
                            v.z + gate * u.z, v.w + gate * u.w);
            store_residual_nt(residual + c, v);
        }
        sq.x = fmaf(v.x, v.x, sq.x);
        sq.y = fmaf(v.y, v.y, sq.y);
        sq.z = fmaf(v.z, v.z, sq.z);
        sq.w = fmaf(v.w, v.w, sq.w);
    }
    scratch[s][tid] = sq;
    __syncthreads();
    if (tid < kWave) {
        const float4 hi = scratch[s][tid + kWave];
        sq.x += hi.x;
        sq.y += hi.y;
        sq.z += hi.z;
        sq.w += hi.w;
        #pragma unroll
        for (int stride = kWave / 2; stride > 0; stride >>= 1) {
            sq.x += __shfl_down(sq.x, stride);
            sq.y += __shfl_down(sq.y, stride);
            sq.z += __shfl_down(sq.z, stride);
            sq.w += __shfl_down(sq.w, stride);
        }
        if (tid == 0) {
            const float sum = (sq.x + sq.z) + (sq.y + sq.w);
            scale[s] = rsqrtf(__fadd_rn(sum / float(4 * width), eps));
        }
    }
    __syncthreads();
    const float norm_scale = scale[s];
    if constexpr (WriteScales) {
        if (threadIdx.x % kNormThreads == 0) {
            scales_out[uint64_t(blockIdx.x) * streams + s] = norm_scale;
        }
    }
    [[maybe_unused]] float4 injection[4];
    if constexpr (FuseInject) {
        #pragma unroll
        for (int out = 0; out < 4; ++out) injection[out] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    for (uint64_t c = tid; c < width; c += kNormThreads) {
        const float4 v = src[c], w = weight[c];
        const float4 result = make_float4(v.x * norm_scale * w.x, v.y * norm_scale * w.y,
                                          v.z * norm_scale * w.z, v.w * norm_scale * w.w);
        if (dst != nullptr) {
            dst[group * width + c] = result;
        }
        if constexpr (WriteBF16) {
            if constexpr (PackedInput) {
                const uint64_t col4 = uint64_t(s) * width + c;
                const int64_t span = hc_packed_input_index(
                    blockIdx.x, col4 * 4, streams * width * 4);
                bf16[2 * span + col4 % 2] = pack_bf16x4(result);
            } else {
                bf16[group * width + c] = pack_bf16x4(result);
            }
        }
        if constexpr (FuseInject) {
            const uint64_t base = uint64_t(s) * width + c;
            if constexpr (InjectQ8) {
                // Q8_0 rows are [out, streams*hidden]: four int8 digits per
                // float4 lane, with one FP16 scale per 32 values.
                const auto *q8 = reinterpret_cast<const uint8_t *>(inject_w);
                const uint64_t row_bytes = (uint64_t(streams) * width * 4 / 32) * 34;
                const uint64_t index = base * 4;
                const uint64_t block = index / 32;
                const uint64_t within = index % 32;
                #pragma unroll
                for (int out = 0; out < 4; ++out) {
                    const uint8_t *src = q8 + uint64_t(out) * row_bytes + block * 34;
                    const float scale = load_f16_device(src);
                    uint32_t packed = 0;
                    __builtin_memcpy(&packed, src + 2 + within, 4);
                    const int8_t *digit = reinterpret_cast<const int8_t *>(&packed);
                    injection[out].x = fmaf(result.x, scale * float(digit[0]), injection[out].x);
                    injection[out].y = fmaf(result.y, scale * float(digit[1]), injection[out].y);
                    injection[out].z = fmaf(result.z, scale * float(digit[2]), injection[out].z);
                    injection[out].w = fmaf(result.w, scale * float(digit[3]), injection[out].w);
                }
            } else {
                #pragma unroll
                for (int out = 0; out < 4; ++out) {
                    const uint2 bits = inject_w[uint64_t(out) * streams * width + base];
                    injection[out].x = fmaf(result.x, expand_bf16(uint16_t(bits.x)), injection[out].x);
                    injection[out].y = fmaf(result.y, expand_bf16(uint16_t(bits.x >> 16)), injection[out].y);
                    injection[out].z = fmaf(result.z, expand_bf16(uint16_t(bits.y)), injection[out].z);
                    injection[out].w = fmaf(result.w, expand_bf16(uint16_t(bits.y >> 16)), injection[out].w);
                }
            }
        }
    }
    if constexpr (FuseInject) {
        #pragma unroll
        for (int out = 0; out < 4; ++out) {
            partial[s][out][tid] = (injection[out].x + injection[out].z) +
                                   (injection[out].y + injection[out].w);
        }
        __syncthreads();
        if (threadIdx.x < 4) {
            float total = 0.0f;
            #pragma unroll
            for (unsigned source = 0; source < kStreamsPerRow; ++source) {
                #pragma unroll 4
                for (unsigned i = 0; i < kNormThreads; ++i) {
                    total += partial[source][threadIdx.x][i];
                }
            }
            inject_out[uint64_t(blockIdx.x) * streams + threadIdx.x] = total;
        }
    }
}

// hc_norm_quant_q8_kernel fuses the Q8_0 prefill down projection's activation
// preparation: it computes one RMS scale per (row,stream), writes the Q8_1
// digits and block scales of the normalized row for the int8 GEMM, and
// accumulates the four injection gates over the same normalized values. It
// reproduces norm_vec4_row's scale reduction and quantize_q8_1_kernel's block
// arithmetic exactly, so the int8 down output and the injection match the split
// norm, quantize, and injection sequence. One CTA owns one row; the first pass
// reduces the stream scales, the second pass quantizes 128-value chunks (eight
// lanes per 32-value block) and folds the inject dot products.
__global__ void hc_norm_quant_q8(float * inject_out, float * scales, int8_t * qs,
                                 float2 * ds, const float * residual, const float * norm_w,
                                 const uint8_t * inject_w, uint64_t hidden,
                                 uint64_t streams, float eps) {
    const uint64_t row = blockIdx.x;
    const uint64_t width = hidden * streams;
    const float * src = residual + row * width;
    __shared__ float4 scratch[kStreamsPerRow][kNormThreads];
    __shared__ float scale[kStreamsPerRow];
    __shared__ float warp_inject[kThreads / kWave][4];
    const unsigned s = threadIdx.x / kNormThreads;
    const unsigned tid = threadIdx.x % kNormThreads;
    const uint64_t w4 = hidden / 4;
    float4 sq{};
    for (uint64_t c = tid; c < w4; c += kNormThreads) {
        const float4 v = reinterpret_cast<const float4 *>(src + s * hidden)[c];
        sq.x = fmaf(v.x, v.x, sq.x);
        sq.y = fmaf(v.y, v.y, sq.y);
        sq.z = fmaf(v.z, v.z, sq.z);
        sq.w = fmaf(v.w, v.w, sq.w);
    }
    scratch[s][tid] = sq;
    __syncthreads();
    if (tid < kWave) {
        const float4 hi = scratch[s][tid + kWave];
        sq.x += hi.x;
        sq.y += hi.y;
        sq.z += hi.z;
        sq.w += hi.w;
        #pragma unroll
        for (int stride = kWave / 2; stride > 0; stride >>= 1) {
            sq.x += __shfl_down(sq.x, stride);
            sq.y += __shfl_down(sq.y, stride);
            sq.z += __shfl_down(sq.z, stride);
            sq.w += __shfl_down(sq.w, stride);
        }
        if (tid == 0) {
            const float sum = (sq.x + sq.z) + (sq.y + sq.w);
            scale[s] = rsqrtf(__fadd_rn(sum / float(hidden), eps));
        }
    }
    __syncthreads();
    const float norm_scale = scale[s];
    if (tid == 0) {
        scales[row * streams + s] = norm_scale;
    }

    const int warp = threadIdx.x / kWave;
    const int lane = threadIdx.x % kWave;
    const uint64_t warps_per_row = width / 128;
    const uint64_t inject_row_bytes = (width / 32) * 34;
    float inject[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint64_t chunk = static_cast<uint64_t>(warp); chunk < warps_per_row;
         chunk += kThreads / kWave) {
        const uint64_t col0 = chunk * 128 + lane * 4;
        const unsigned st = static_cast<unsigned>(col0 / hidden);
        const uint64_t c0 = col0 % hidden;
        const float chunk_scale = scale[st];
        const float * normed = src + st * hidden + c0;
        const float * weight = norm_w + st * hidden + c0;
        const float4 v = *reinterpret_cast<const float4 *>(normed);
        const float4 w = *reinterpret_cast<const float4 *>(weight);
        const float4 value = make_float4(v.x * chunk_scale * w.x, v.y * chunk_scale * w.y,
                                         v.z * chunk_scale * w.z, v.w * chunk_scale * w.w);
        const uint64_t block = col0 / 32;
        const uint64_t within = col0 % 32;
        #pragma unroll
        for (int out = 0; out < 4; ++out) {
            const uint8_t * isrc = inject_w + static_cast<uint64_t>(out) * inject_row_bytes +
                                   block * 34;
            const float iscale = load_f16_device(isrc);
            uint32_t packed = 0;
            __builtin_memcpy(&packed, isrc + 2 + within, 4);
            const int8_t * digit = reinterpret_cast<const int8_t *>(&packed);
            inject[out] = fmaf(value.x, iscale * float(digit[0]), inject[out]);
            inject[out] = fmaf(value.y, iscale * float(digit[1]), inject[out]);
            inject[out] = fmaf(value.z, iscale * float(digit[2]), inject[out]);
            inject[out] = fmaf(value.w, iscale * float(digit[3]), inject[out]);
        }

        float amax = fmaxf(fmaxf(fabsf(value.x), fabsf(value.y)),
                           fmaxf(fabsf(value.z), fabsf(value.w)));
        #pragma unroll
        for (int offset = 1; offset < 8; offset <<= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffull, amax, offset));
        }
        const float d = amax / 127.0f;
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        const int q0 = static_cast<int>(fmaxf(-127.0f, fminf(127.0f, rintf(value.x * inv))));
        const int q1 = static_cast<int>(fmaxf(-127.0f, fminf(127.0f, rintf(value.y * inv))));
        const int q2 = static_cast<int>(fmaxf(-127.0f, fminf(127.0f, rintf(value.z * inv))));
        const int q3 = static_cast<int>(fmaxf(-127.0f, fminf(127.0f, rintf(value.w * inv))));
        *reinterpret_cast<int32_t *>(qs + row * width + col0) = pack4_i8(q0, q1, q2, q3);
        float sum = static_cast<float>(q0 + q1 + q2 + q3);
        #pragma unroll
        for (int offset = 1; offset < 8; offset <<= 1) {
            sum += __shfl_xor_sync(0xffffffffffffffffull, sum, offset);
        }
        if ((lane & 7) == 0) {
            ds[row * (width / 32) + col0 / 32] = make_float2(d, d * sum);
        }
    }

    #pragma unroll
    for (int out = 0; out < 4; ++out) {
        float value = inject[out];
        #pragma unroll
        for (int stride = kWave / 2; stride > 0; stride >>= 1) {
            value += __shfl_down(value, stride);
        }
        if (lane == 0) {
            warp_inject[warp][out] = value;
        }
    }
    __syncthreads();
    if (threadIdx.x < 4) {
        float total = 0.0f;
        #pragma unroll
        for (unsigned source = 0; source < kThreads / kWave; ++source) {
            total += warp_inject[source][threadIdx.x];
        }
        inject_out[row * streams + threadIdx.x] = total;
    }
}

// unpack_f16x4 widens four F16 halfs stored as two dwords into one float4.
__device__ __forceinline__ float4 unpack_f16x4(uint2 packed) {
    const float2 lo = __half22float2(__builtin_bit_cast(__half2, packed.x));
    const float2 hi = __half22float2(__builtin_bit_cast(__half2, packed.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

// moe_reduce_hc_combine_q8 fuses the three passes that follow the routed expert
// down projection into one: the weighted sum of the routed expert rows plus the
// gated shared expert, the hyper-connection residual update, and the next
// mixer's norm, Q8_1 quantization, and Q8_0 injection dots.
//
// The arithmetic of each stage is the arithmetic of the split route it replaces:
//   - the reduce keeps moe_reduce_add_vec4_kernel's ascending-slot FP32 sum and
//     its block-reduced shared gate, so the sublayer output is bit-identical;
//   - the residual update keeps write_combine_vec4's r + gate * sub_out form;
//   - the norm, quantization, and injection keep hc_norm_quant_q8's per-stream
//     reduction tree, warp-to-chunk assignment, and accumulation order.
// Only the memory round trips between the stages are removed. The updated
// residual row is staged in LDS, so the norm pass never re-reads it from global
// memory, and the sublayer output is never materialized.
template <bool kExpertF16, bool kStageRow>
__global__ void moe_reduce_hc_combine_q8(
    float * residual, const void * expert_out, const float * weights,
    const float * shared_out, const void * shared_gate, const float * shared_norm,
    const float * inject, const float * norm_w, const uint8_t * inject_w,
    float * inject_out, float * scales, int8_t * qs, float2 * ds,
    int used, int hidden, int streams, float eps, uint32_t gate_dtype) {
    extern __shared__ float4 stage[];
    __shared__ float gate_scratch[kThreads];
    __shared__ float4 scratch[kStreamsPerRow][kNormThreads];
    __shared__ float scale[kStreamsPerRow];
    __shared__ float warp_inject[kThreads / kWave][4];

    const uint64_t row = blockIdx.x;
    const uint64_t width = uint64_t(hidden) * streams;
    const uint64_t w4 = hidden / 4;

    // Shared expert gate: the same block reduction the reduce kernel uses.
    const float * shared_row = shared_norm + row * hidden;
    float gate_sum = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += kThreads) {
        const float w = gate_dtype == YUUKA_DTYPE_BF16
            ? load_bf16_device(static_cast<const uint8_t *>(shared_gate) + int64_t(i) * 2)
            : static_cast<const float *>(shared_gate)[i];
        gate_sum += w * shared_row[i];
    }
    const float shared_weight = 1.0f / (1.0f + expf(-block_reduce_sum<kThreads>(
        gate_sum, gate_scratch)));

    // One sublayer output column per float4 lane, then every stream's update.
    const float * weight_row = weights + row * used;
    const float4 * shared_out_row = reinterpret_cast<const float4 *>(shared_out + row * hidden);
    float gates[kStreamsPerRow];
    #pragma unroll
    for (unsigned s = 0; s < kStreamsPerRow; ++s) {
        gates[s] = 2.0f * gate_activation(inject[row * streams + s] * (1.0f / float(streams)),
                                         YUUKA_GATE_SIGMOID);
    }
    for (uint64_t col = threadIdx.x; col < w4; col += kThreads) {
        float4 sum{};
        for (int slot = 0; slot < used; ++slot) {
            const int64_t offset = (int64_t(row) * used + slot) * int64_t(w4) + int64_t(col);
            float4 value;
            if constexpr (kExpertF16) {
                value = unpack_f16x4(static_cast<const uint2 *>(expert_out)[offset]);
            } else {
                using Vec4f = float __attribute__((ext_vector_type(4)));
                const Vec4f nv = __builtin_nontemporal_load(
                    static_cast<const Vec4f *>(expert_out) + offset);
                value = make_float4(nv[0], nv[1], nv[2], nv[3]);
            }
            const float weight = weight_row[slot];
            sum.x += weight * value.x;
            sum.y += weight * value.y;
            sum.z += weight * value.z;
            sum.w += weight * value.w;
        }
        const float4 sh = shared_out_row[col];
        sum.x += shared_weight * sh.x;
        sum.y += shared_weight * sh.y;
        sum.z += shared_weight * sh.z;
        sum.w += shared_weight * sh.w;
        #pragma unroll
        for (unsigned s = 0; s < kStreamsPerRow; ++s) {
            float4 * dst = reinterpret_cast<float4 *>(residual) +
                           (row * streams + s) * w4 + col;
            const float4 r = *dst;
            const float4 v = make_float4(r.x + gates[s] * sum.x, r.y + gates[s] * sum.y,
                                         r.z + gates[s] * sum.z, r.w + gates[s] * sum.w);
            *dst = v;
            if constexpr (kStageRow) stage[s * w4 + col] = v;
        }
    }
    __syncthreads();

    // Per-stream RMS scale over the staged row.
    const unsigned s = threadIdx.x / kNormThreads;
    const unsigned tid = threadIdx.x % kNormThreads;
    float4 sq{};
    for (uint64_t c = tid; c < w4; c += kNormThreads) {
        const float4 v = kStageRow
            ? stage[s * w4 + c]
            : reinterpret_cast<const float4 *>(residual + row * width + s * hidden)[c];
        sq.x = fmaf(v.x, v.x, sq.x);
        sq.y = fmaf(v.y, v.y, sq.y);
        sq.z = fmaf(v.z, v.z, sq.z);
        sq.w = fmaf(v.w, v.w, sq.w);
    }
    scratch[s][tid] = sq;
    __syncthreads();
    if (tid < kWave) {
        const float4 hi = scratch[s][tid + kWave];
        sq.x += hi.x;
        sq.y += hi.y;
        sq.z += hi.z;
        sq.w += hi.w;
        #pragma unroll
        for (int stride = kWave / 2; stride > 0; stride >>= 1) {
            sq.x += __shfl_down(sq.x, stride);
            sq.y += __shfl_down(sq.y, stride);
            sq.z += __shfl_down(sq.z, stride);
            sq.w += __shfl_down(sq.w, stride);
        }
        if (tid == 0) {
            const float sum = (sq.x + sq.z) + (sq.y + sq.w);
            scale[s] = rsqrtf(__fadd_rn(sum / float(hidden), eps));
        }
    }
    __syncthreads();
    if (tid == 0) {
        scales[row * streams + s] = scale[s];
    }

    // Q8_1 digits, block scales, and the four Q8_0 injection dots.
    const int warp = threadIdx.x / kWave;
    const int lane = threadIdx.x % kWave;
    const uint64_t warps_per_row = width / 128;
    const uint64_t inject_row_bytes = (width / 32) * 34;
    float inject_dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint64_t chunk = static_cast<uint64_t>(warp); chunk < warps_per_row;
         chunk += kThreads / kWave) {
        const uint64_t col0 = chunk * 128 + lane * 4;
        const unsigned st = static_cast<unsigned>(col0 / hidden);
        const uint64_t c0 = col0 % hidden;
        const float chunk_scale = scale[st];
        const float4 v = kStageRow
            ? stage[st * w4 + c0 / 4]
            : *reinterpret_cast<const float4 *>(residual + row * width + st * hidden + c0);
        const float4 w = *reinterpret_cast<const float4 *>(norm_w + st * hidden + c0);
        const float4 value = make_float4(v.x * chunk_scale * w.x, v.y * chunk_scale * w.y,
                                         v.z * chunk_scale * w.z, v.w * chunk_scale * w.w);
        const uint64_t block = col0 / 32;
        const uint64_t within = col0 % 32;
        #pragma unroll
        for (int out = 0; out < 4; ++out) {
            const uint8_t * isrc = inject_w + static_cast<uint64_t>(out) * inject_row_bytes +
                                   block * 34;
            const float iscale = load_f16_device(isrc);
            uint32_t packed = 0;
            __builtin_memcpy(&packed, isrc + 2 + within, 4);
            const int8_t * digit = reinterpret_cast<const int8_t *>(&packed);
            inject_dot[out] = fmaf(value.x, iscale * float(digit[0]), inject_dot[out]);
            inject_dot[out] = fmaf(value.y, iscale * float(digit[1]), inject_dot[out]);
            inject_dot[out] = fmaf(value.z, iscale * float(digit[2]), inject_dot[out]);
            inject_dot[out] = fmaf(value.w, iscale * float(digit[3]), inject_dot[out]);
        }

        float amax = fmaxf(fmaxf(fabsf(value.x), fabsf(value.y)),
                           fmaxf(fabsf(value.z), fabsf(value.w)));
        #pragma unroll
        for (int offset = 1; offset < 8; offset <<= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffull, amax, offset));
        }
        const float d = amax / 127.0f;
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        const int q0 = static_cast<int>(fmaxf(-127.0f, fminf(127.0f, rintf(value.x * inv))));
        const int q1 = static_cast<int>(fmaxf(-127.0f, fminf(127.0f, rintf(value.y * inv))));
        const int q2 = static_cast<int>(fmaxf(-127.0f, fminf(127.0f, rintf(value.z * inv))));
        const int q3 = static_cast<int>(fmaxf(-127.0f, fminf(127.0f, rintf(value.w * inv))));
        *reinterpret_cast<int32_t *>(qs + row * width + col0) = pack4_i8(q0, q1, q2, q3);
        float sum = static_cast<float>(q0 + q1 + q2 + q3);
        #pragma unroll
        for (int offset = 1; offset < 8; offset <<= 1) {
            sum += __shfl_xor_sync(0xffffffffffffffffull, sum, offset);
        }
        if ((lane & 7) == 0) {
            ds[row * (width / 32) + col0 / 32] = make_float2(d, d * sum);
        }
    }

    #pragma unroll
    for (int out = 0; out < 4; ++out) {
        float value = inject_dot[out];
        #pragma unroll
        for (int stride = kWave / 2; stride > 0; stride >>= 1) {
            value += __shfl_down(value, stride);
        }
        if (lane == 0) {
            warp_inject[warp][out] = value;
        }
    }
    __syncthreads();
    if (threadIdx.x < 4) {
        float total = 0.0f;
        #pragma unroll
        for (unsigned source = 0; source < kThreads / kWave; ++source) {
            total += warp_inject[source][threadIdx.x];
        }
        inject_out[row * streams + threadIdx.x] = total;
    }
}

__global__ void scale_silu_vec4(float4 * x, uint64_t elements, float scale) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < elements; i += uint64_t(gridDim.x) * blockDim.x) {
        const float4 v = x[i];
        x[i] = make_float4(gate_activation(v.x * scale, YUUKA_GATE_SILU),
                           gate_activation(v.y * scale, YUUKA_GATE_SILU),
                           gate_activation(v.z * scale, YUUKA_GATE_SILU),
                           gate_activation(v.w * scale, YUUKA_GATE_SILU));
    }
}

__global__ void read_mix_vec4(float4 * out, const float4 * normed, const float4 * gate,
                              uint64_t width, uint64_t streams) {
    const uint64_t row = blockIdx.x;
    const float inv = 1.0f / float(streams);
    for (uint64_t c = threadIdx.x; c < width; c += blockDim.x) {
        const uint64_t base = row * streams * width + c;
        float4 sum{};
        for (uint64_t s = 0; s < streams; ++s) {
            const uint64_t j = base + s * width;
            const float4 v = normed[j], g = gate[j];
            sum.x += v.x * gate_activation(g.x, YUUKA_GATE_SIGMOID);
            sum.y += v.y * gate_activation(g.y, YUUKA_GATE_SIGMOID);
            sum.z += v.z * gate_activation(g.z, YUUKA_GATE_SIGMOID);
            sum.w += v.w * gate_activation(g.w, YUUKA_GATE_SIGMOID);
        }
        out[row * width + c] = make_float4(inv * sum.x, inv * sum.y, inv * sum.z, inv * sum.w);
    }
}

__global__ void read_mix_vec4_wave(float4 * out, const float4 * normed, const float4 * gate) {
    // Each wave evaluates one stream. The first wave blends those values
    // in the same order as the scalar read-mix kernel.
    __shared__ float4 values[kHCMixStreams][kWave], gates[kHCMixStreams][kWave];
    const unsigned s = threadIdx.x / kWave, lane = threadIdx.x % kWave;
    const uint64_t row = blockIdx.x / kHCMixTiles;
    const unsigned c = blockIdx.x % kHCMixTiles * kWave + lane;
    const uint64_t j = (row * kHCMixStreams + s) * kHCMixWidth + c;
    const float4 g = gate[j];
    const float4 v = normed[j];
    values[s][lane] = v;
    gates[s][lane] = make_float4(gate_activation(g.x, YUUKA_GATE_SIGMOID),
                                gate_activation(g.y, YUUKA_GATE_SIGMOID),
                                gate_activation(g.z, YUUKA_GATE_SIGMOID),
                                gate_activation(g.w, YUUKA_GATE_SIGMOID));
    __syncthreads();
    if (s == 0) {
        float4 sum{};
        #pragma unroll
        for (unsigned i = 0; i < kHCMixStreams; ++i) {
            const float4 x = values[i][lane], a = gates[i][lane];
            sum.x += x.x * a.x;
            sum.y += x.y * a.y;
            sum.z += x.z * a.z;
            sum.w += x.w * a.w;
        }
        out[row * kHCMixWidth + c] = make_float4(0.25f * sum.x, 0.25f * sum.y,
                                           0.25f * sum.z, 0.25f * sum.w);
    }
}

template <bool kFourStreams>
__global__ void write_combine_vec4(float4 * residual, const float4 * sub_out,
                                   const float * inject, uint64_t width, uint64_t streams) {
    if constexpr (kFourStreams) streams = 4;
    const uint64_t group = blockIdx.x;
    const float gate = 2.0f * gate_activation(inject[group] * (1.0f / float(streams)), YUUKA_GATE_SIGMOID);
    residual += group * width;
    sub_out += group / streams * width;
    for (uint64_t c = threadIdx.x; c < width; c += blockDim.x) {
        const float4 r = residual[c], v = sub_out[c];
        residual[c] = make_float4(r.x + gate * v.x, r.y + gate * v.y,
                                  r.z + gate * v.z, r.w + gate * v.w);
    }
}

bool aligned16(const void * ptr) {
    return reinterpret_cast<uintptr_t>(ptr) % alignof(float4) == 0;
}

unsigned blocks(uint64_t elements) {
    const uint64_t grid = (elements + kThreads - 1) / kThreads;
    return static_cast<unsigned>(grid < 65535 ? grid : 65535);
}

} // namespace

namespace yuuka {

hipError_t launch_hc_norm_packed_input(float * residual, const float * sub_out, const float * inject,
    const float * weight, float * dst, uint16_t * bf16, const uint16_t * inject_w,
    float * inject_out, float * scales, float eps, hipStream_t stream, bool inject_q8) {
    // The plan validates the fixed shape and adjacent consuming projection.
    constexpr unsigned rows = 512, width = 2560 / 4;
    const auto launch = [&](auto update, auto write_scales, auto q8_tag) {
        norm_vec4_row<true, decltype(update)::value, true, decltype(write_scales)::value, true,
                      decltype(q8_tag)::value><<<rows, kThreads, 0, stream>>>(
                reinterpret_cast<float4 *>(dst), reinterpret_cast<uint2 *>(bf16),
                reinterpret_cast<const float4 *>(residual), reinterpret_cast<const float4 *>(weight),
                width, kStreamsPerRow, eps, reinterpret_cast<float4 *>(residual),
                reinterpret_cast<const float4 *>(sub_out), inject,
                reinterpret_cast<const uint2 *>(inject_w), inject_out, scales);
    };
    const auto run = [&](auto q8_tag) {
        if (sub_out != nullptr) {
            if (scales != nullptr) launch(std::true_type{}, std::true_type{}, q8_tag);
            else launch(std::true_type{}, std::false_type{}, q8_tag);
        } else {
            if (scales != nullptr) launch(std::false_type{}, std::true_type{}, q8_tag);
            else launch(std::false_type{}, std::false_type{}, q8_tag);
        }
    };
    if (inject_q8) run(std::true_type{});
    else run(std::false_type{});
    return hipGetLastError();
}

void launch_hc_replicate(float * dst, const float * src, uint64_t hidden,
                          uint64_t streams, uint64_t rows, hipStream_t stream) {
    if (rows <= kMaxVectorBlocks && hidden % 4 == 0 && aligned16(dst) && aligned16(src)) {
        replicate_vec4<<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
            reinterpret_cast<float4 *>(dst), reinterpret_cast<const float4 *>(src), hidden / 4, streams);
        return;
    }
    const uint64_t elements = rows * streams * hidden;
    replicate<<<blocks(elements), kThreads, 0, stream>>>(dst, src, hidden, streams, elements);
}

hipError_t launch_hc_norm(float * dst, const float * src, const float * weight,
                          uint64_t hidden, uint64_t streams, uint64_t rows, float eps,
                          hipStream_t stream, uint16_t * bf16,
                          const uint16_t * inject_w, float * inject_out, float * scales,
                          bool inject_q8) {
    const bool fused = inject_w != nullptr || inject_out != nullptr;
    const bool write_scales = scales != nullptr;
    if (write_scales && (dst != nullptr || bf16 == nullptr || !fused ||
                         reinterpret_cast<uintptr_t>(scales) % alignof(float) != 0)) {
        return hipErrorInvalidValue;
    }
    const bool skip_norm = dst == nullptr;
    if (fused || skip_norm) {
        if (inject_w == nullptr && inject_out != nullptr) {
            return hipErrorInvalidValue;
        }
        if (inject_w != nullptr && inject_out == nullptr) {
            return hipErrorInvalidValue;
        }
        if ((skip_norm && bf16 == nullptr) || streams != kStreamsPerRow ||
            hidden % 4 != 0 || rows > UINT32_MAX || !aligned16(src) || !aligned16(weight) ||
            (dst != nullptr && !aligned16(dst)) ||
            reinterpret_cast<uintptr_t>(bf16) % alignof(uint2) != 0 ||
            reinterpret_cast<uintptr_t>(inject_w) % alignof(uint2) != 0 ||
            reinterpret_cast<uintptr_t>(inject_out) % alignof(float) != 0) {
            return hipErrorInvalidValue;
        }
        const auto grid = static_cast<unsigned>(rows);
        const auto launch = [&](auto write_bf16, auto fuse_inject, auto write_scales, auto q8_tag) {
            norm_vec4_row<decltype(write_bf16)::value, false,
                          decltype(fuse_inject)::value,
                          decltype(write_scales)::value, false,
                          decltype(q8_tag)::value><<<grid, kThreads, 0, stream>>>(
                reinterpret_cast<float4 *>(dst), reinterpret_cast<uint2 *>(bf16),
                reinterpret_cast<const float4 *>(src), reinterpret_cast<const float4 *>(weight),
                hidden / 4, streams, eps, nullptr, nullptr, nullptr,
                reinterpret_cast<const uint2 *>(inject_w), inject_out, scales);
        };
        const auto run = [&](auto q8_tag) {
            if (write_scales) {
                launch(std::true_type{}, std::true_type{}, std::true_type{}, q8_tag);
            } else if (bf16 != nullptr) {
                if (fused) launch(std::true_type{}, std::true_type{}, std::false_type{}, q8_tag);
                else launch(std::true_type{}, std::false_type{}, std::false_type{}, q8_tag);
            } else {
                launch(std::false_type{}, std::true_type{}, std::false_type{}, q8_tag);
            }
        };
        if (inject_q8) run(std::true_type{});
        else run(std::false_type{});
        return hipGetLastError();
    }
    const auto groups = static_cast<unsigned>(rows * streams);
    if (hidden % 4 == 0 && aligned16(dst) && aligned16(src) && aligned16(weight) &&
        reinterpret_cast<uintptr_t>(bf16) % alignof(uint2) == 0) {
        const auto launch = [&](auto write_bf16) {
            norm_vec4<decltype(write_bf16)::value, false><<<groups, kNormThreads, 0, stream>>>(
                reinterpret_cast<float4 *>(dst), reinterpret_cast<uint2 *>(bf16),
                reinterpret_cast<const float4 *>(src), reinterpret_cast<const float4 *>(weight),
                hidden / 4, streams, eps, nullptr, nullptr, nullptr);
        };
        if (bf16 != nullptr) launch(std::true_type{});
        else launch(std::false_type{});
    } else if (bf16 != nullptr) {
        norm<true><<<groups, kThreads, 0, stream>>>(dst, bf16, src, weight, hidden, streams, eps);
    } else {
        norm<false><<<groups, kThreads, 0, stream>>>(dst, nullptr, src, weight, hidden, streams, eps);
    }
    return hipGetLastError();
}

hipError_t launch_hc_write_norm(float * residual, const float * sub_out, const float * inject,
    const float * weight, float * dst, uint16_t * bf16, uint64_t hidden, uint64_t streams,
    uint64_t rows, float eps, hipStream_t stream,
    const uint16_t * inject_w, float * inject_out, float * scales, bool inject_q8) {
    const bool fused = inject_w != nullptr || inject_out != nullptr;
    const bool write_scales = scales != nullptr;
    if (write_scales && (dst != nullptr || bf16 == nullptr || !fused ||
                         reinterpret_cast<uintptr_t>(scales) % alignof(float) != 0)) {
        return hipErrorInvalidValue;
    }
    const bool skip_norm = dst == nullptr;
    if (fused || skip_norm) {
        if (inject_w == nullptr && inject_out != nullptr) {
            return hipErrorInvalidValue;
        }
        if (inject_w != nullptr && inject_out == nullptr) {
            return hipErrorInvalidValue;
        }
        if ((skip_norm && bf16 == nullptr) || streams != kStreamsPerRow ||
            hidden % 4 != 0 || rows > UINT32_MAX || !aligned16(residual) ||
            !aligned16(sub_out) || !aligned16(weight) || !aligned16(inject) ||
            (dst != nullptr && !aligned16(dst)) ||
            reinterpret_cast<uintptr_t>(bf16) % alignof(uint2) != 0 ||
            reinterpret_cast<uintptr_t>(inject_w) % alignof(uint2) != 0 ||
            reinterpret_cast<uintptr_t>(inject_out) % alignof(float) != 0) {
            return hipErrorInvalidValue;
        }
        auto * src = reinterpret_cast<float4 *>(residual);
        const auto grid = static_cast<unsigned>(rows);
        const auto launch = [&](auto write_bf16, auto fuse_inject, auto write_scales, auto q8_tag) {
            norm_vec4_row<decltype(write_bf16)::value, true,
                          decltype(fuse_inject)::value,
                          decltype(write_scales)::value, false,
                          decltype(q8_tag)::value><<<grid, kThreads, 0, stream>>>(
                reinterpret_cast<float4 *>(dst), reinterpret_cast<uint2 *>(bf16), src,
                reinterpret_cast<const float4 *>(weight), hidden / 4, streams, eps, src,
                reinterpret_cast<const float4 *>(sub_out), inject,
                reinterpret_cast<const uint2 *>(inject_w), inject_out, scales);
        };
        const auto run = [&](auto q8_tag) {
            if (write_scales) {
                launch(std::true_type{}, std::true_type{}, std::true_type{}, q8_tag);
            } else if (bf16 != nullptr) {
                if (fused) launch(std::true_type{}, std::true_type{}, std::false_type{}, q8_tag);
                else launch(std::true_type{}, std::false_type{}, std::false_type{}, q8_tag);
            } else {
                launch(std::false_type{}, std::true_type{}, std::false_type{}, q8_tag);
            }
        };
        if (inject_q8) run(std::true_type{});
        else run(std::false_type{});
        return hipGetLastError();
    }
    if (hidden % 4 == 0 && aligned16(residual) && aligned16(sub_out) &&
        aligned16(weight) && aligned16(dst) &&
        reinterpret_cast<uintptr_t>(bf16) % alignof(uint2) == 0) {
        const auto groups = static_cast<unsigned>(rows * streams);
        const auto launch = [&](auto write_bf16) {
            auto * src = reinterpret_cast<float4 *>(residual);
            norm_vec4<decltype(write_bf16)::value, true><<<groups, kNormThreads, 0, stream>>>(
                reinterpret_cast<float4 *>(dst), reinterpret_cast<uint2 *>(bf16), src,
                reinterpret_cast<const float4 *>(weight), hidden / 4, streams, eps, src,
                reinterpret_cast<const float4 *>(sub_out), inject);
        };
        if (bf16 != nullptr) launch(std::true_type{});
        else launch(std::false_type{});
    } else {
        launch_hc_write_combine(residual, sub_out, inject, hidden, streams, rows, stream);
        const auto error = hipGetLastError();
        if (error != hipSuccess) return error;
        const auto status = launch_hc_norm(dst, residual, weight, hidden, streams, rows, eps,
                                           stream, bf16, nullptr, nullptr, scales);
        if (status != hipSuccess) return status;
    }
    return hipGetLastError();
}

hipError_t launch_hc_norm_quant_q8(float * inject_out, float * scales, void * qs, void * ds,
                                   const float * residual, const float * norm_w,
                                   const void * inject_w, uint64_t hidden, uint64_t streams,
                                   uint64_t rows, float eps, hipStream_t stream) {
    if (inject_out == nullptr || scales == nullptr || qs == nullptr || ds == nullptr ||
        residual == nullptr || norm_w == nullptr || inject_w == nullptr ||
        streams != kStreamsPerRow || hidden == 0 || hidden % 4 != 0 || rows == 0 ||
        rows > UINT32_MAX || (hidden * streams) % 128 != 0 ||
        !aligned16(residual) || !aligned16(norm_w) ||
        reinterpret_cast<uintptr_t>(scales) % alignof(float) != 0 ||
        reinterpret_cast<uintptr_t>(inject_out) % alignof(float) != 0 ||
        reinterpret_cast<uintptr_t>(qs) % alignof(int32_t) != 0 ||
        reinterpret_cast<uintptr_t>(ds) % alignof(float2) != 0) {
        return hipErrorInvalidValue;
    }
    hc_norm_quant_q8<<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
        inject_out, scales, static_cast<int8_t *>(qs), static_cast<float2 *>(ds),
        residual, norm_w, static_cast<const uint8_t *>(inject_w), hidden, streams, eps);
    return hipGetLastError();
}

hipError_t launch_moe_reduce_hc_combine_q8(
    float * residual, const void * expert_out, const float * weights,
    const float * shared_out, const void * shared_gate, const float * shared_norm,
    const float * inject, const float * norm_w, const void * inject_w,
    float * inject_out, float * scales, void * qs, void * ds,
    uint64_t hidden, uint64_t streams, uint64_t rows, uint64_t used, float eps,
    hipStream_t stream, bool expert_f16, uint32_t shared_gate_dtype,
    bool stage_row) {
    const size_t stage_bytes = stage_row
        ? static_cast<size_t>(streams) * (hidden / 4) * sizeof(float4) : 0;
    if (residual == nullptr || expert_out == nullptr || weights == nullptr ||
        shared_out == nullptr || shared_gate == nullptr || shared_norm == nullptr ||
        inject == nullptr || norm_w == nullptr || inject_w == nullptr ||
        inject_out == nullptr || scales == nullptr || qs == nullptr || ds == nullptr ||
        streams != kStreamsPerRow || hidden == 0 || hidden % 4 != 0 || rows == 0 ||
        used == 0 || rows > UINT32_MAX || hidden > INT32_MAX || used > INT32_MAX ||
        (hidden * streams) % 128 != 0 || stage_bytes > kMaxCombineStageBytes ||
        !aligned16(residual) || !aligned16(shared_out) || !aligned16(shared_norm) ||
        !aligned16(norm_w) ||
        reinterpret_cast<uintptr_t>(expert_out) % (expert_f16 ? alignof(uint2)
                                                             : alignof(float4)) != 0 ||
        reinterpret_cast<uintptr_t>(inject) % alignof(float) != 0 ||
        reinterpret_cast<uintptr_t>(inject_out) % alignof(float) != 0 ||
        reinterpret_cast<uintptr_t>(scales) % alignof(float) != 0 ||
        reinterpret_cast<uintptr_t>(qs) % alignof(int32_t) != 0 ||
        reinterpret_cast<uintptr_t>(ds) % alignof(float2) != 0) {
        return hipErrorInvalidValue;
    }
    const auto launch = [&](auto f16_tag, auto stage_tag) {
        moe_reduce_hc_combine_q8<decltype(f16_tag)::value, decltype(stage_tag)::value>
            <<<static_cast<unsigned>(rows), kThreads, stage_bytes, stream>>>(
            residual, expert_out, weights, shared_out, shared_gate, shared_norm,
            inject, norm_w, static_cast<const uint8_t *>(inject_w), inject_out, scales,
            static_cast<int8_t *>(qs), static_cast<float2 *>(ds),
            static_cast<int>(used), static_cast<int>(hidden), static_cast<int>(streams),
            eps, shared_gate_dtype);
    };
    if (expert_f16) {
        if (stage_row) launch(std::true_type{}, std::true_type{});
        else launch(std::true_type{}, std::false_type{});
    } else {
        if (stage_row) launch(std::false_type{}, std::true_type{});
        else launch(std::false_type{}, std::false_type{});
    }
    return hipGetLastError();
}

void launch_hc_scale_silu(float * x, uint64_t elements, float scale, hipStream_t stream) {
    if (elements % 4 == 0 && aligned16(x)) {
        scale_silu_vec4<<<blocks(elements / 4), kThreads, 0, stream>>>(
            reinterpret_cast<float4 *>(x), elements / 4, scale);
        return;
    }
    scale_silu<<<blocks(elements), kThreads, 0, stream>>>(x, elements, scale);
}

void launch_hc_read_mix(float * out, const float * normed, const float * gate,
                         uint64_t hidden, uint64_t streams, uint64_t rows, hipStream_t stream) {
    if (rows <= kMaxVectorBlocks && hidden % 4 == 0 && aligned16(out) &&
        aligned16(normed) && aligned16(gate)) {
        auto * dst = reinterpret_cast<float4 *>(out);
        const auto * src = reinterpret_cast<const float4 *>(normed);
        const auto * gates = reinterpret_cast<const float4 *>(gate);
        if (streams == kHCMixStreams && hidden == 4 * kHCMixWidth && rows >= 128 &&
            rows <= UINT32_MAX / kHCMixTiles / kHCMixThreads) {
            read_mix_vec4_wave<<<static_cast<unsigned>(rows * kHCMixTiles),
                                 kHCMixThreads, 0, stream>>>(dst, src, gates);
        } else {
            read_mix_vec4<<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
                dst, src, gates, hidden / 4, streams);
        }
        return;
    }
    const uint64_t elements = rows * hidden;
    read_mix<<<blocks(elements), kThreads, 0, stream>>>(out, normed, gate, hidden, streams, elements);
}

void launch_hc_write_combine(float * residual, const float * sub_out, const float * inject,
                              uint64_t hidden, uint64_t streams, uint64_t rows, hipStream_t stream) {
    if (rows * streams <= kMaxVectorBlocks && hidden % 4 == 0 &&
        aligned16(residual) && aligned16(sub_out)) {
        const auto groups = static_cast<unsigned>(rows * streams);
        auto * dst = reinterpret_cast<float4 *>(residual);
        const auto * src = reinterpret_cast<const float4 *>(sub_out);
        if (streams == 4) {
            write_combine_vec4<true><<<groups, kThreads, 0, stream>>>(dst, src, inject, hidden / 4, streams);
        } else {
            write_combine_vec4<false><<<groups, kThreads, 0, stream>>>(dst, src, inject, hidden / 4, streams);
        }
        return;
    }
    const uint64_t elements = rows * streams * hidden;
    write_combine<<<blocks(elements), kThreads, 0, stream>>>(
        residual, sub_out, inject, hidden, streams, elements);
}

} // namespace yuuka
