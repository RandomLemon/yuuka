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

__global__ void replicate(float * dst, const float * src, uint64_t hidden,
                          uint64_t streams, uint64_t elements) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < elements; i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = src[i / hidden / streams * hidden + i % hidden];
    }
}

// concat_batch packs [rows, hidden] and [rows, streams, hidden] into the
// [rows*streams, 2*hidden] input rows of the MTP draft projection.
__global__ void concat_batch(float * out, const float * en, const float * hn,
                             uint64_t hidden, uint64_t streams, uint64_t rows) {
    const uint64_t groups = rows * streams;
    for (uint64_t group = uint64_t(blockIdx.x); group < groups; group += uint64_t(gridDim.x)) {
        const uint64_t row = group / streams;
        const float * e = en + row * hidden;
        const float * h = hn + group * hidden;
        float * o = out + group * (2 * hidden);
        for (uint64_t c = threadIdx.x; c < hidden; c += blockDim.x) {
            o[c] = e[c];
            o[hidden + c] = h[c];
        }
    }
}

__global__ void concat_batch_vec4(float4 * out, const float4 * en, const float4 * hn,
                                  uint64_t width, uint64_t streams, uint64_t rows) {
    const uint64_t groups = rows * streams;
    for (uint64_t group = uint64_t(blockIdx.x); group < groups; group += uint64_t(gridDim.x)) {
        const uint64_t row = group / streams;
        const float4 * e = en + row * width;
        const float4 * h = hn + group * width;
        float4 * o = out + group * (2 * width);
        for (uint64_t c = threadIdx.x; c < width; c += blockDim.x) {
            o[c] = e[c];
            o[width + c] = h[c];
        }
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
        x[i] = hc_scaled_silu(x[i], scale);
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

// hc_norm_quant_q8_kernel fuses the prefill down projection's activation
// preparation: it computes one RMS scale per (row,stream), writes the Q8_1
// digits and block scales of the normalized row for the int8 GEMM, and
// accumulates the four injection gates over the same normalized values. It
// reproduces norm_vec4_row's scale reduction and quantize_q8_1_kernel's block
// arithmetic exactly, so the int8 down output and the injection match the split
// norm, quantize, and injection sequence. One CTA owns one row; the first pass
// reduces the stream scales, the second pass quantizes 128-value chunks (eight
// lanes per 32-value block) and folds the inject dot products.
template <uint32_t InjectDType, bool kTiledOut = false>
__global__ void hc_norm_quant_q8(float * inject_out, float * scales, int8_t * qs,
                                 float2 * ds, const float * residual, const float * norm_w,
                                 const uint8_t * inject_w, uint64_t hidden,
                                 uint64_t streams, float eps, uint64_t inject_row_bytes) {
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
        #pragma unroll
        for (int out = 0; out < 4; ++out) {
            const uint8_t * irow = inject_w + static_cast<uint64_t>(out) * inject_row_bytes;
            hc_inject4<InjectDType>(irow, col0, value, inject[out]);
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
        const int32_t packed = pack4_i8(q0, q1, q2, q3);
        if constexpr (kTiledOut) {
            store_q8_tiled_lane(qs, row, width, col0, lane, packed, d);
        } else {
            *reinterpret_cast<int32_t *>(qs + row * width + col0) = packed;
            float sum = static_cast<float>(q0 + q1 + q2 + q3);
            #pragma unroll
            for (int offset = 1; offset < 8; offset <<= 1) {
                sum += __shfl_xor_sync(0xffffffffffffffffull, sum, offset);
            }
            if ((lane & 7) == 0) {
                ds[row * (width / 32) + col0 / 32] = make_float2(d, d * sum);
            }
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

// hc_write_norm_quant_q8 fuses the attention or FFN residual update
// (HC_WRITE_COMBINE) with the next mixer's norm, Q8_1 quantization, and
// injection (HC_NORM_QUANT_Q8). Each CTA owns one row: it forms the updated
// four-stream residual row, optionally stages it in LDS, and then runs the
// same RMS reduction, 128-value quantization chunks, and injection dot
// accumulation as hc_norm_quant_q8. Every arithmetic expression and reduction
// order follows the two split kernels, so the updated residual, Q8_1 digits,
// block scales, scales, and injection gates are bit-identical. The inject
// gates are read into registers before the new injection output is written,
// which allows the input and output injection ranges to alias.
template <uint32_t InjectDType, bool kStageRow, bool kTiledOut = false>
__global__ void hc_write_norm_quant_q8(
    float * residual, const float * sub_out, const float * inject, const float * norm_w,
    const uint8_t * inject_w, float * inject_out, float * scales, int8_t * qs,
    float2 * ds, uint64_t hidden, uint64_t streams, float eps,
    uint64_t inject_row_bytes) {
    extern __shared__ float4 stage[];
    const uint64_t row = blockIdx.x;
    const uint64_t width = hidden * streams;
    const uint64_t w4 = hidden / 4;
    const float inv_streams = 1.0f / float(streams);
    const float4 * sub_row = reinterpret_cast<const float4 *>(sub_out + row * hidden);
    __shared__ float4 scratch[kStreamsPerRow][kNormThreads];
    __shared__ float scale[kStreamsPerRow];
    __shared__ float warp_inject[kThreads / kWave][4];

    float gates[kStreamsPerRow];
    #pragma unroll
    for (unsigned st = 0; st < kStreamsPerRow; ++st) {
        gates[st] = 2.0f * gate_activation(inject[row * streams + st] * inv_streams,
                                            YUUKA_GATE_SIGMOID);
    }
    for (uint64_t c = threadIdx.x; c < w4; c += kThreads) {
        const float4 sub = sub_row[c];
        float4 * base = reinterpret_cast<float4 *>(residual) +
                        row * streams * w4 + c;
        // Load every stream before storing so the four memory streams overlap
        // in flight instead of serializing behind a possible alias.
        const float4 r0 = base[0 * w4];
        const float4 r1 = base[1 * w4];
        const float4 r2 = base[2 * w4];
        const float4 r3 = base[3 * w4];
        const float4 v0 = make_float4(r0.x + gates[0] * sub.x, r0.y + gates[0] * sub.y,
                                      r0.z + gates[0] * sub.z, r0.w + gates[0] * sub.w);
        const float4 v1 = make_float4(r1.x + gates[1] * sub.x, r1.y + gates[1] * sub.y,
                                      r1.z + gates[1] * sub.z, r1.w + gates[1] * sub.w);
        const float4 v2 = make_float4(r2.x + gates[2] * sub.x, r2.y + gates[2] * sub.y,
                                      r2.z + gates[2] * sub.z, r2.w + gates[2] * sub.w);
        const float4 v3 = make_float4(r3.x + gates[3] * sub.x, r3.y + gates[3] * sub.y,
                                      r3.z + gates[3] * sub.z, r3.w + gates[3] * sub.w);
        base[0 * w4] = v0;
        base[1 * w4] = v1;
        base[2 * w4] = v2;
        base[3 * w4] = v3;
        if constexpr (kStageRow) {
            stage[0 * w4 + c] = v0;
            stage[1 * w4 + c] = v1;
            stage[2 * w4 + c] = v2;
            stage[3 * w4 + c] = v3;
        }
    }
    __syncthreads();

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
    const float norm_scale = scale[s];
    if (tid == 0) {
        scales[row * streams + s] = norm_scale;
    }

    const int warp = threadIdx.x / kWave;
    const int lane = threadIdx.x % kWave;
    const uint64_t warps_per_row = width / 128;
    float injection[4] = {0.0f, 0.0f, 0.0f, 0.0f};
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
        #pragma unroll
        for (int out = 0; out < 4; ++out) {
            const uint8_t * irow = inject_w + static_cast<uint64_t>(out) * inject_row_bytes;
            hc_inject4<InjectDType>(irow, col0, value, injection[out]);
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
        const int32_t packed = pack4_i8(q0, q1, q2, q3);
        if constexpr (kTiledOut) {
            store_q8_tiled_lane(qs, row, width, col0, lane, packed, d);
        } else {
            *reinterpret_cast<int32_t *>(qs + row * width + col0) = packed;
            float sum = static_cast<float>(q0 + q1 + q2 + q3);
            #pragma unroll
            for (int offset = 1; offset < 8; offset <<= 1) {
                sum += __shfl_xor_sync(0xffffffffffffffffull, sum, offset);
            }
            if ((lane & 7) == 0) {
                ds[row * (width / 32) + col0 / 32] = make_float2(d, d * sum);
            }
        }
    }

    #pragma unroll
    for (int out = 0; out < 4; ++out) {
        float value = injection[out];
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
        x[i] = make_float4(hc_scaled_silu(v.x, scale),
                           hc_scaled_silu(v.y, scale),
                           hc_scaled_silu(v.z, scale),
                           hc_scaled_silu(v.w, scale));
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

unsigned blocks(uint64_t elements) {
    const uint64_t grid = (elements + kThreads - 1) / kThreads;
    return static_cast<unsigned>(grid < 65535 ? grid : 65535);
}

} // namespace

namespace yuuka {

hipError_t launch_hc_norm_packed_input(float * residual, const float * sub_out, const float * inject,
    const float * weight, float * dst, uint16_t * bf16, const uint16_t * inject_w,
    float * inject_out, float * scales, uint64_t hidden, uint64_t streams, uint64_t rows,
    float eps, hipStream_t stream, bool inject_q8) {
    // The packed input layout is local to this four-stream activation layout;
    // the hidden width and row count arrive from the launch parameters and the
    // native capability table restricts the production cell.
    if (streams != kStreamsPerRow || hidden == 0 || hidden % 4 != 0 ||
        hidden / 4 > UINT32_MAX || rows == 0 || rows > UINT32_MAX ||
        !aligned16(dst) || !aligned16(weight) ||
        reinterpret_cast<uintptr_t>(bf16) % alignof(uint2) != 0 ||
        reinterpret_cast<uintptr_t>(inject_w) % alignof(uint2) != 0 ||
        reinterpret_cast<uintptr_t>(inject_out) % alignof(float) != 0) {
        return hipErrorInvalidValue;
    }
    const unsigned width = static_cast<unsigned>(hidden / 4);
    const auto launch = [&](auto update, auto write_scales, auto q8_tag) {
        norm_vec4_row<true, decltype(update)::value, true, decltype(write_scales)::value, true,
                      decltype(q8_tag)::value><<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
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

hipError_t launch_hc_concat(float * out, const float * en, const float * hn,
                            uint64_t hidden, uint64_t streams, uint64_t rows,
                            hipStream_t stream) {
    if (out == nullptr || en == nullptr || hn == nullptr || hidden == 0 ||
        streams == 0 || rows == 0 || rows > UINT64_MAX / streams || hidden > UINT64_MAX / 2) {
        return hipErrorInvalidValue;
    }
    const uint64_t groups = rows * streams;
    if (groups > UINT64_MAX / 2 / hidden) {
        return hipErrorInvalidValue;
    }
    const unsigned grid = static_cast<unsigned>(groups < 65535 ? groups : 65535);
    if (hidden % 4 == 0 && aligned16(out) && aligned16(en) && aligned16(hn)) {
        concat_batch_vec4<<<grid, kThreads, 0, stream>>>(
            reinterpret_cast<float4 *>(out), reinterpret_cast<const float4 *>(en),
            reinterpret_cast<const float4 *>(hn), hidden / 4, streams, rows);
    } else {
        concat_batch<<<grid, kThreads, 0, stream>>>(out, en, hn, hidden, streams, rows);
    }
    return hipGetLastError();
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
                                   uint64_t rows, float eps, uint32_t dtype,
                                   bool tiled_out, hipStream_t stream) {
    const uint64_t width = hidden * streams;
    const bool kquant_inject =
        dtype == YUUKA_DTYPE_Q4_K || dtype == YUUKA_DTYPE_Q5_K ||
        dtype == YUUKA_DTYPE_Q6_K;
    if (inject_out == nullptr || scales == nullptr || qs == nullptr || ds == nullptr ||
        residual == nullptr || norm_w == nullptr || inject_w == nullptr ||
        streams != kStreamsPerRow || hidden == 0 || hidden % 4 != 0 || rows == 0 ||
        rows > UINT32_MAX || width % 128 != 0 ||
        (dtype != YUUKA_DTYPE_Q8_0 && !kquant_inject) ||
        (kquant_inject && width % 256 != 0) ||
        !aligned16(residual) || !aligned16(norm_w) ||
        reinterpret_cast<uintptr_t>(scales) % alignof(float) != 0 ||
        reinterpret_cast<uintptr_t>(inject_out) % alignof(float) != 0 ||
        reinterpret_cast<uintptr_t>(qs) % alignof(int32_t) != 0 ||
        reinterpret_cast<uintptr_t>(ds) % alignof(float2) != 0) {
        return hipErrorInvalidValue;
    }
    const auto * weights = static_cast<const uint8_t *>(inject_w);
    const uint64_t row_bytes = yuuka_packed_row_bytes(dtype, width);
    if (row_bytes == 0) {
        return hipErrorNotSupported;
    }
    const auto launch = [&](auto tag, auto tiled_tag) {
        constexpr uint32_t kDType = decltype(tag)::value;
        constexpr bool kTiled = decltype(tiled_tag)::value;
        hc_norm_quant_q8<kDType, kTiled>
            <<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
            inject_out, scales, static_cast<int8_t *>(qs), static_cast<float2 *>(ds),
            residual, norm_w, weights, hidden, streams, eps, row_bytes);
    };
    const auto run = [&](auto tag) {
        if (tiled_out) launch(tag, std::true_type{});
        else launch(tag, std::false_type{});
    };
    switch (dtype) {
        case YUUKA_DTYPE_Q8_0:
            run(std::integral_constant<uint32_t, YUUKA_DTYPE_Q8_0>{});
            break;
        case YUUKA_DTYPE_Q4_K:
            run(std::integral_constant<uint32_t, YUUKA_DTYPE_Q4_K>{});
            break;
        case YUUKA_DTYPE_Q5_K:
            run(std::integral_constant<uint32_t, YUUKA_DTYPE_Q5_K>{});
            break;
        default:
            run(std::integral_constant<uint32_t, YUUKA_DTYPE_Q6_K>{});
            break;
    }
    return hipGetLastError();
}

hipError_t launch_hc_write_norm_quant_q8(
    float * residual, const float * sub_out, const float * inject, const float * norm_w,
    const void * inject_w, float * inject_out, float * scales, void * qs, void * ds,
    uint64_t hidden, uint64_t streams, uint64_t rows, float eps, uint32_t dtype,
    bool stage_row, bool tiled_out, hipStream_t stream) {
    const uint64_t width = hidden * streams;
    const bool kquant_inject = dtype == YUUKA_DTYPE_Q4_K || dtype == YUUKA_DTYPE_Q5_K ||
                               dtype == YUUKA_DTYPE_Q6_K;
    const size_t stage_bytes = stage_row ? static_cast<size_t>(width) * sizeof(float) : 0;
    if (residual == nullptr || sub_out == nullptr || inject == nullptr || norm_w == nullptr ||
        inject_w == nullptr || inject_out == nullptr || scales == nullptr || qs == nullptr ||
        ds == nullptr || streams != kStreamsPerRow || hidden == 0 || hidden % 4 != 0 ||
        rows == 0 || rows > UINT32_MAX || width % 128 != 0 ||
        (dtype != YUUKA_DTYPE_Q8_0 && !kquant_inject) ||
        (kquant_inject && width % 256 != 0) || width > 56 * 1024 / sizeof(float) ||
        !aligned16(residual) || !aligned16(sub_out) || !aligned16(norm_w) ||
        reinterpret_cast<uintptr_t>(inject) % alignof(float) != 0 ||
        reinterpret_cast<uintptr_t>(inject_out) % alignof(float) != 0 ||
        reinterpret_cast<uintptr_t>(scales) % alignof(float) != 0 ||
        reinterpret_cast<uintptr_t>(qs) % alignof(int32_t) != 0 ||
        reinterpret_cast<uintptr_t>(ds) % alignof(float2) != 0) {
        return hipErrorInvalidValue;
    }
    const auto * weights = static_cast<const uint8_t *>(inject_w);
    const uint64_t row_bytes = yuuka_packed_row_bytes(dtype, width);
    if (row_bytes == 0) {
        return hipErrorNotSupported;
    }
    const auto launch = [&](auto tag, auto stage_tag, auto tiled_tag) {
        constexpr uint32_t kDType = decltype(tag)::value;
        constexpr bool kTiled = decltype(tiled_tag)::value;
        hc_write_norm_quant_q8<kDType, decltype(stage_tag)::value, kTiled>
            <<<static_cast<unsigned>(rows), kThreads, stage_bytes, stream>>>(
                residual, sub_out, inject, norm_w, weights, inject_out, scales,
                static_cast<int8_t *>(qs), static_cast<float2 *>(ds), hidden, streams,
                eps, row_bytes);
    };
    const auto run = [&](auto tag) {
        if (tiled_out) {
            if (stage_row) launch(tag, std::true_type{}, std::true_type{});
            else launch(tag, std::false_type{}, std::true_type{});
        } else {
            if (stage_row) launch(tag, std::true_type{}, std::false_type{});
            else launch(tag, std::false_type{}, std::false_type{});
        }
    };
    switch (dtype) {
        case YUUKA_DTYPE_Q8_0:
            run(std::integral_constant<uint32_t, YUUKA_DTYPE_Q8_0>{});
            break;
        case YUUKA_DTYPE_Q4_K:
            run(std::integral_constant<uint32_t, YUUKA_DTYPE_Q4_K>{});
            break;
        case YUUKA_DTYPE_Q5_K:
            run(std::integral_constant<uint32_t, YUUKA_DTYPE_Q5_K>{});
            break;
        case YUUKA_DTYPE_Q6_K:
            run(std::integral_constant<uint32_t, YUUKA_DTYPE_Q6_K>{});
            break;
        default:
            return hipErrorNotSupported;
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
