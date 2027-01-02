#include "../yuuka_kernels.h"
#include "../common.cuh"

#if defined(YUUKA_DIRECT_BF16_WMMA)
namespace {

constexpr int kThreads = 256;
constexpr int kTileM = 64;
constexpr int kStep = 64;

#if defined(__gfx1151__)
constexpr int kSpans = kStep / 8;
using Operand = short __attribute__((ext_vector_type(16)));
using Accum = float __attribute__((ext_vector_type(8)));
using Words = uint32_t __attribute__((ext_vector_type(8)));

template <int TileRows>
__device__ __forceinline__ int bf16_tile_offset(int row, int span) {
    return span * TileRows + (row ^ span);
}

__device__ __forceinline__ Operand bf16_operand(uint4 a, uint4 b) {
    const Words words{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(Operand, words);
}

template <int TileRows>
__device__ __forceinline__ Operand load_operand(const uint4 * tile, int row,
                                                int k16, int half_wave) {
    // The two lane halves present their eight K values in opposite order.
    const uint4 a = tile[bf16_tile_offset<TileRows>(row, 2 * k16 + half_wave)];
    const uint4 b = tile[bf16_tile_offset<TileRows>(row, 2 * k16 + (half_wave ^ 1))];
    return bf16_operand(a, b);
}

template <int TileN>
__device__ __forceinline__ Operand load_packed_weight_operand(
    const uint4 * tile, int row, int k16, int half_wave) {
    // Within each K fragment, the eight-value spans of consecutive output
    // channels are contiguous. Both loads preserve the LDS operand order.
    const auto * fragment = tile + k16 * 2 * TileN + row;
    return bf16_operand(fragment[half_wave * TileN], fragment[(half_wave ^ 1) * TileN]);
}

template <int TileRows, bool MaskRows>
__device__ __forceinline__ void stage_tile(uint4 * tile, const uint4 * src,
                                         int64_t r0, int64_t rows,
                                         int64_t k0, int64_t width) {
    for (int i = threadIdx.x; i < TileRows * kSpans; i += kThreads) {
        const int row = i / kSpans;
        const int span = i % kSpans;
        uint4 value{};
        if (!MaskRows || r0 + row < rows) {
            value = src[(r0 + row) * (width / 8) + k0 / 8 + span];
        }
        tile[bf16_tile_offset<TileRows>(row, span)] = value;
    }
}
#endif

template <int TileM, int TileN, bool Mix = false, bool NormBF16 = false,
          bool Reconstruct = false, bool PackedWeight = false, bool PackedInput = false>
__global__ void gemm_bf16_direct(float * out, const uint4 * x, const uint4 * w,
                                 int64_t width, int64_t channels, int64_t rows,
                                 const void * normed = nullptr,
                                 const float * residual = nullptr,
                                 const float * scales = nullptr,
                                 const float * norm_w = nullptr) {
#if defined(__gfx1151__)
    constexpr int kNFrags = TileN / 64, kMFrags = TileM / 32;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int half_wave = lane >> 4;
    const int m_wave = warp / 4 * (TileM / 2);
    const int n_wave = warp % 4 * kNFrags * 16;
    const int64_t m0 = int64_t(blockIdx.y) * TileM;
    const int64_t n0 = int64_t(blockIdx.x) * TileN;
    const int64_t slice_width = width / gridDim.z;
    const int64_t k_begin = blockIdx.z * slice_width;
    const int64_t k_end = k_begin + slice_width;

    __shared__ uint4 input_tile[PackedInput ? 1 : TileM * kSpans];
    __shared__ uint4 weight_tile[PackedWeight ? 1 : TileN * kSpans];
    static_assert(!PackedWeight || !Mix);
    static_assert(!PackedInput || PackedWeight);
    constexpr int streams = Mix ? 4 : 1;
    Accum output[streams][kMFrags][kNFrags]{};
    for (int64_t k = k_begin; k < k_end; k += kStep) {
        if constexpr (!PackedInput) {
            stage_tile<TileM, true>(input_tile, x, m0, rows, k, width);
        }
        #pragma unroll
        for (int s = 0; s < streams; ++s) {
            if constexpr (!PackedWeight) {
                stage_tile<TileN, false>(weight_tile, w, n0 + s * channels, channels, k, width);
            }
            if constexpr (!PackedInput) __syncthreads();
            #pragma unroll
            for (int k16 = 0; k16 < kStep / 16; ++k16) {
                Operand b[kNFrags];
                #pragma unroll
                for (int j = 0; j < kNFrags; ++j) {
                    const int row = n_wave + j * 16 + (lane & 15);
                    if constexpr (PackedWeight) {
                        const auto * tile = w + (int64_t(blockIdx.x) * width + k) / 16 * (2 * TileN);
                        b[j] = load_packed_weight_operand<TileN>(tile, row, k16, half_wave);
                    } else {
                        b[j] = load_operand<TileN>(weight_tile, row, k16, half_wave);
                    }
                }
                #pragma unroll
                for (int i = 0; i < kMFrags; ++i) {
                    Operand a;
                    const int row = m_wave + i * 16 + (lane & 15);
                    if constexpr (PackedInput) {
                        const auto * span = x + hc_packed_input_index(m0 + row, k + 16 * k16, width);
                        a = bf16_operand(span[half_wave * 16], span[(half_wave ^ 1) * 16]);
                    } else {
                        a = load_operand<TileM>(input_tile, row, k16, half_wave);
                    }
                    #pragma unroll
                    for (int j = 0; j < kNFrags; ++j) {
                        output[s][i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                            a, b[j], output[s][i][j]);
                    }
                }
            }
            if constexpr (!PackedInput) __syncthreads();
        }
    }

    float * slice = out + int64_t(blockIdx.z) * rows * channels;
    #pragma unroll
    for (int i = 0; i < kMFrags; ++i) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int64_t row = m0 + m_wave + i * 16 + 2 * e + half_wave;
            if (row < rows) {
                #pragma unroll
                for (int j = 0; j < kNFrags; ++j) {
                    const int64_t col = n0 + n_wave + j * 16 + (lane & 15);
                    if constexpr (Mix) {
                        float value = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < streams; ++s) {
                            const int64_t index = (row * streams + s) * channels + col;
                            float norm;
                            if constexpr (Reconstruct) {
                                norm = (residual[index] * scales[row * streams + s]) *
                                       norm_w[s * channels + col];
                            } else if constexpr (NormBF16) {
                                norm = load_bf16_device(
                                    static_cast<const uint16_t *>(normed) + index);
                            } else {
                                norm = static_cast<const float *>(normed)[index];
                            }
                            const float gate =
                                gate_activation(output[s][i][j][e], YUUKA_GATE_SIGMOID);
                            value += norm * gate;
                        }
                        slice[row * channels + col] = value * 0.25f;
                    } else {
                        slice[row * channels + col] = output[0][i][j][e];
                    }
                }
            }
        }
    }
#else
    (void)out;
    (void)x;
    (void)w;
    (void)width;
    (void)channels;
    (void)rows;
    (void)normed;
    (void)residual;
    (void)scales;
    (void)norm_w;
#endif
}

template <typename Value>
__global__ void splitk_reduce(Value * out, const Value * partial, uint64_t items, int splits) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < items; i += uint64_t(gridDim.x) * blockDim.x) {
        Value sum = partial[i];
        for (int s = 1; s < splits; ++s) {
            const Value value = partial[uint64_t(s) * items + i];
            if constexpr (sizeof(Value) == sizeof(float4)) {
                sum.x += value.x;
                sum.y += value.y;
                sum.z += value.z;
                sum.w += value.w;
            } else {
                sum += value;
            }
        }
        out[i] = sum;
    }
}

template <typename Value>
void launch_reduce(Value * out, const Value * partial, uint64_t items, int splits,
                   hipStream_t stream) {
    const uint64_t blocks = (items + kThreads - 1) / kThreads;
    splitk_reduce<<<static_cast<unsigned>(blocks < 65535 ? blocks : 65535), kThreads, 0, stream>>>(
        out, partial, items, splits);
}

} // namespace
#endif

namespace {

__global__ void gemm_bf16_packed(float * out, const uint16_t * x, const uint16_t * w,
                                  uint64_t width, uint64_t channels, uint64_t items) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < items; i += uint64_t(gridDim.x) * blockDim.x) {
        const uint16_t * a = x + (i / channels) * width;
        const uint16_t * b = w + (i % channels) * width;
        float sum = 0.0f;
        for (uint64_t k = 0; k < width; ++k) {
            sum = fmaf(load_bf16_device(a + k), load_bf16_device(b + k), sum);
        }
        out[i] = sum;
    }
}

} // namespace

namespace yuuka {

template <int TileM, bool PackedWeight = false, bool PackedInput = false>
bool launch_bf16_direct_impl(float * out, void * scratch, uint64_t scratch_bytes,
                             const void * x, const void * w, uint64_t n_in,
                             uint64_t n_out, uint64_t batch, int split_hint,
                             hipStream_t stream) {
#if defined(YUUKA_DIRECT_BF16_WMMA)
    if (n_in == 0 || n_in % kStep != 0 || n_out == 0 || n_out % 64 != 0 || batch < 32 ||
        (reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) % alignof(uint4) != 0) {
        return false;
    }
    const auto * input = static_cast<const uint4 *>(x);
    const auto * weights = static_cast<const uint4 *>(w);
    const uint64_t row_tiles = (batch + TileM - 1) / TileM;
    if constexpr (!PackedWeight) {
        if (n_out >= 512 && n_out % 128 == 0) {
            gemm_bf16_direct<TileM, 128><<<dim3(n_out / 128, row_tiles), kThreads, 0, stream>>>(
                out, input, weights, n_in, n_out, batch);
            return true;
        }
    }

    // Keep one accumulation for short prompts to preserve greedy parity.
    // Larger tiles can fill the device with fewer K slices.
    const int preferred_splits = split_hint > 0 ? split_hint
                                               : (batch == 128 ? 8 : batch <= 384 ? 4 : 2);
    const uint64_t elements = batch * n_out;
    const bool can_split = batch >= 128 && n_out < 512 && n_in >= 2048 &&
        n_in % (preferred_splits * kStep) == 0 &&
        elements <= scratch_bytes / (preferred_splits * sizeof(float)) &&
        reinterpret_cast<uintptr_t>(scratch) % alignof(float4) == 0;
    const int splits = can_split ? preferred_splits : 1;
    auto * partial = static_cast<float *>(scratch);
    gemm_bf16_direct<TileM, 64, false, false, false, PackedWeight, PackedInput>
        <<<dim3(n_out / 64, row_tiles, splits), kThreads, 0, stream>>>(
            can_split ? partial : out, input, weights, n_in, n_out, batch);
    if (can_split && hipPeekAtLastError() == hipSuccess) {
        // Each native tile has a multiple of four output elements.
        if (reinterpret_cast<uintptr_t>(out) % alignof(float4) == 0) {
            launch_reduce(reinterpret_cast<float4 *>(out), reinterpret_cast<const float4 *>(partial),
                          elements / 4, splits, stream);
        } else {
            launch_reduce(out, partial, elements, splits, stream);
        }
    }
    return true;
#else
    (void)out;
    (void)scratch;
    (void)scratch_bytes;
    (void)x;
    (void)w;
    (void)n_in;
    (void)n_out;
    (void)batch;
    (void)stream;
    return false;
#endif
}

bool launch_gemm_bf16_wmma_direct(float * out, void * scratch, uint64_t scratch_bytes,
                                 const void * x, const void * w, uint64_t n_in,
                                 uint64_t n_out, uint64_t batch, hipStream_t stream) {
    return launch_bf16_direct_impl<kTileM>(out, scratch, scratch_bytes, x, w, n_in, n_out,
                                           batch, 0, stream);
}

bool launch_gemm_bf16_wmma_direct_tilem(float * out, void * scratch, uint64_t scratch_bytes,
                                       const void * x, const void * w, uint64_t n_in,
                                       uint64_t n_out, uint64_t batch, uint64_t tile_m,
                                       uint64_t splits, hipStream_t stream) {
    if (tile_m == 128) {
        return launch_bf16_direct_impl<128>(out, scratch, scratch_bytes, x, w, n_in, n_out,
                                            batch, int(splits), stream);
    }
    return launch_bf16_direct_impl<kTileM>(out, scratch, scratch_bytes, x, w, n_in, n_out,
                                           batch, int(splits), stream);
}

bool has_packed_hc_down_bf16() {
#if defined(YUUKA_DIRECT_BF16_WMMA)
    return true;
#else
    return false;
#endif
}

bool launch_hc_down_bf16_packed(float * out, void * scratch, uint64_t scratch_bytes,
                               const void * x, const void * packed, uint64_t n_in,
                               uint64_t n_out, uint64_t rows,
                               hipStream_t stream, bool packed_input) {
    if (packed_input) {
        return launch_bf16_direct_impl<kTileM, true, true>(
            out, scratch, scratch_bytes, x, packed, n_in, n_out, rows, 0, stream);
    }
    return launch_bf16_direct_impl<kTileM, true>(out, scratch, scratch_bytes, x, packed,
                                                 n_in, n_out, rows, 0, stream);
}

hipError_t launch_hc_up_read_mix(float * out, const uint16_t * x, const uint16_t * w,
    const void * normed, float * scratch, uint64_t rank, uint64_t hidden,
    uint64_t streams, uint64_t rows, hipStream_t stream, bool norm_bf16,
    const float * residual, const float * scales, const float * norm_w) {
    const bool reconstruct = residual != nullptr;
    if (reconstruct && (norm_bf16 || normed != nullptr || scales == nullptr ||
                        norm_w == nullptr)) {
        return hipErrorInvalidValue;
    }
#if defined(YUUKA_DIRECT_BF16_WMMA)
    const auto addresses = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) |
                           reinterpret_cast<uintptr_t>(out);
    const uint64_t norm_alignment = norm_bf16 ? 2 : 4;
    if (streams == 4 && rank % kStep == 0 && hidden % 64 == 0 && rows >= 32 &&
        rows <= 65535 * kTileM && hidden / 64 <= UINT32_MAX / kThreads &&
        addresses % alignof(uint4) == 0 &&
        (reconstruct || reinterpret_cast<uintptr_t>(normed) % norm_alignment == 0)) {
        const dim3 grid(hidden / 64, (rows + kTileM - 1) / kTileM);
        if (reconstruct) {
            gemm_bf16_direct<kTileM, 64, true, false, true><<<grid, kThreads, 0, stream>>>(
                out, reinterpret_cast<const uint4 *>(x), reinterpret_cast<const uint4 *>(w),
                rank, hidden, rows, nullptr, residual, scales, norm_w);
        } else if (norm_bf16) {
            gemm_bf16_direct<kTileM, 64, true, true><<<grid, kThreads, 0, stream>>>(
                out, reinterpret_cast<const uint4 *>(x), reinterpret_cast<const uint4 *>(w),
                rank, hidden, rows, normed);
        } else {
            gemm_bf16_direct<kTileM, 64, true, false><<<grid, kThreads, 0, stream>>>(
                out, reinterpret_cast<const uint4 *>(x), reinterpret_cast<const uint4 *>(w),
                rank, hidden, rows, normed);
        }
        return hipGetLastError();
    }
#endif
    if (norm_bf16 || reconstruct) {
        // The portable fallback blends FP32 normalized rows only.
        return hipErrorNotSupported;
    }
    const uint64_t channels = streams * hidden;
    if (!launch_gemm_bf16_wmma_direct(scratch, nullptr, 0, x, w, rank, channels, rows, stream)) {
        const uint64_t items = rows * channels;
        constexpr unsigned threads = 256;
        const uint64_t blocks = (items - 1) / threads + 1;
        gemm_bf16_packed<<<static_cast<unsigned>(blocks < 65535 ? blocks : 65535),
                           threads, 0, stream>>>(scratch, x, w, rank, channels, items);
    }
    const auto error = hipGetLastError();
    if (error != hipSuccess) return error;
    launch_hc_read_mix(out, static_cast<const float *>(normed), scratch, hidden, streams, rows,
                       stream);
    return hipGetLastError();
}

} // namespace yuuka
