#include "../common.cuh"
#include "../quant.cuh"
#include "../yuuka_kernels.h"

#include <rocwmma/rocwmma.hpp>

namespace {

constexpr int kBlockN = 64;
// The plain GEMM stages a 64-row tile with a 32-wide K step: 16 KiB of shared
// memory, so four CTAs stay resident per 64 KiB LDS CU. The fused gate/up
// kernel stages three tiles and also uses a 32-wide K step.
constexpr int kFusedBlockK = 32;
constexpr int kThreads = 256;

// write_q4k_word decodes four Q4_K values from one packed 32-bit word. Even
// sub-blocks occupy the low nibble and odd sub-blocks the high nibble of the
// same byte, so four consecutive bytes hold eight values.
__device__ __forceinline__ void write_q4k_word(uint32_t word, bool high_nibble,
                                               float scale, float min,
                                               __half * out) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int shift = 8 * i + (high_nibble ? 4 : 0);
        const int q = static_cast<int>((word >> shift) & 0xF);
        out[i] = __float2half(scale * static_cast<float>(q) - min);
    }
}

// q8_0_magic_halves converts four signed Q8_0 code bytes to two half2 values
// with the 1024 magic construction. Flipping each code's sign bit carries
// q + 128 as an unsigned byte; the 1024 magic makes that byte the mantissa of
// a 1024 + code F16, and subtracting 1152 takes it back to the signed code.
// The packed FMA then rounds d * q once, which is the same round-to-nearest
// image the scalar d * float(q) conversion produces.
#if defined(__gfx1151__)
__device__ __forceinline__ void q8_0_magic_halves(uint32_t codes, __half2 magic,
                                                  __half2 scale,
                                                  __half2 &low, __half2 &high) {
    codes ^= 0x80808080u;
    constexpr uint32_t kHalfMagic = 0x64646464u;  // 0x64 is the F16 1024 high byte.
    const uint32_t p0 = __builtin_amdgcn_perm(codes, kHalfMagic, 0x01050004u);
    const uint32_t p1 = __builtin_amdgcn_perm(codes, kHalfMagic, 0x03070206u);
    const __half2 zero = __float2half2_rn(0.0f);
    low = __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), scale, zero);
    high = __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), scale, zero);
}

// decode_q8_0_magic_span writes valid consecutive Q8_0 values starting at k.
// valid is a multiple of four and the span lies inside one 32-value block, so
// each four-code group shares the block scale. The arithmetic is the packed
// form of decode_span<Q8_0>: the same F16 scale and the same single rounding.
template <int Span>
__device__ __forceinline__ void decode_q8_0_magic_span(const uint8_t * row,
                                                       int64_t k, int valid,
                                                       __half * out) {
    const uint8_t * blk = row + (k / 32) * 34;
    const int lane0 = static_cast<int>(k & 31);
    const __half2 scale = __half2half2(*reinterpret_cast<const __half *>(blk));
    const __half2 magic = __float2half2_rn(-1152.0f);
    int j = 0;
    for (; j + 4 <= valid; j += 4) {
        const uint32_t codes = load_u32_pair(blk + 2 + lane0 + j);
        __half2 low, high;
        q8_0_magic_halves(codes, magic, scale, low, high);
        *reinterpret_cast<__half2 *>(out + j) = low;
        *reinterpret_cast<__half2 *>(out + j + 2) = high;
    }
    // A span shorter than four values does not occur for the packed Q8_0 rows
    // the route serves; keep the scalar decoder as the explicit fallback.
    for (; j < valid; ++j) {
        const int8_t q = static_cast<int8_t>(blk[2 + lane0 + j]);
        out[j] = __float2half(__half2float(scale.x) * static_cast<float>(q));
    }
}
#endif

// write_q5k_word decodes four Q5_K values from one packed ql word and the four
// matching qh bytes. Bit sub of each qh byte carries the fifth value bit.
__device__ __forceinline__ void write_q5k_word(uint32_t ql, uint32_t qh,
                                               bool high_nibble, int sub,
                                               float scale, float min,
                                               __half * out) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int shift = 8 * i + (high_nibble ? 4 : 0);
        int q = static_cast<int>((ql >> shift) & 0xF);
        if ((qh >> (8 * i)) & static_cast<uint32_t>(1u << sub)) {
            q += 16;
        }
        out[i] = __float2half(scale * static_cast<float>(q) - min);
    }
}

// decode_span decodes Span consecutive weight values at absolute k offset. The
// helper writes exactly out[0..valid-1] and the caller zeroes the rest of the
// span. Span is 8, 16, or 32 within a 32-value quantization segment, so
// each block header, scale, and min is hoisted once per span. Q4_K and Q5_K use
// vector global loads: their row byte sizes are multiples of 16 and the span
// offsets are 8 or 16-byte aligned by construction. Q4_0, Q5_0, and Q8_0 decode
// with scalar loads.
template <uint32_t DType, int Span>
__device__ __forceinline__ void decode_span(const uint8_t * row, int64_t k,
                                            int valid, __half * out) {
    if constexpr (DType == YUUKA_DTYPE_IQ4_NL || DType == YUUKA_DTYPE_IQ4_XS) {
        for (int j = 0; j < valid; ++j) {
            out[j] = __float2half(packed_value(DType, row, k + j));
        }
        return;
    }
    if constexpr (DType == YUUKA_DTYPE_F32) {
        const auto * values = reinterpret_cast<const float *>(row) + k;
        for (int j = 0; j < valid; ++j) {
            out[j] = __float2half(values[j]);
        }
    } else if constexpr (DType == YUUKA_DTYPE_F16) {
        const auto * values = reinterpret_cast<const __half *>(row) + k;
        for (int j = 0; j < valid; ++j) {
            out[j] = values[j];
        }
    } else if constexpr (DType == YUUKA_DTYPE_BF16) {
        for (int j = 0; j < valid; ++j) {
            out[j] = __float2half(load_bf16_device(row + 2 * (k + j)));
        }
    } else if (DType == YUUKA_DTYPE_Q4_0) {
        const uint8_t * blk = row + (k / 32) * 18;
        const float d = load_f16_device(blk);
        const int lane0 = static_cast<int>(k & 31);
        for (int j = 0; j < valid; ++j) {
            const int lane = lane0 + j;
            const uint8_t packed = blk[2 + (lane & 15)];
            const int q = (lane < 16) ? (packed & 0xF) : (packed >> 4);
            out[j] = __float2half(d * static_cast<float>(q - 8));
        }
    } else if (DType == YUUKA_DTYPE_Q5_0) {
        const uint8_t * blk = row + (k / 32) * 22;
        const float d = load_f16_device(blk);
        const uint32_t qh = static_cast<uint32_t>(blk[2]) |
                            (static_cast<uint32_t>(blk[3]) << 8) |
                            (static_cast<uint32_t>(blk[4]) << 16) |
                            (static_cast<uint32_t>(blk[5]) << 24);
        const int lane0 = static_cast<int>(k & 31);
        for (int j = 0; j < valid; ++j) {
            const int lane = lane0 + j;
            const uint8_t packed = blk[6 + (lane & 15)];
            const int high =
                (lane < 16) ? static_cast<int>(((qh >> lane) << 4) & 0x10)
                            : static_cast<int>((qh >> ((lane & 15) + 12)) & 0x10);
            const int q = (lane < 16 ? (packed & 0xF) : (packed >> 4)) | high;
            out[j] = __float2half(d * static_cast<float>(q - 16));
        }
    } else if (DType == YUUKA_DTYPE_Q8_0) {
        const uint8_t * blk = row + (k / 32) * 34;
        const float d = load_f16_device(blk);
        const int lane0 = static_cast<int>(k & 31);
        for (int j = 0; j < valid; ++j) {
            const int8_t q = static_cast<int8_t>(blk[2 + lane0 + j]);
            out[j] = __float2half(d * static_cast<float>(q));
        }
    } else if (DType == YUUKA_DTYPE_Q4_K) {
        const int sub = static_cast<int>((k % 256) / 32);
        const int within = static_cast<int>(k & 31);
        const uint8_t * blk = row + (k / 256) * 144;
        const float d = load_f16_device(blk);
        const float dm = load_f16_device(blk + 2);
        uint8_t sc = 0;
        uint8_t m = 0;
        get_scale_min_k4(sub, blk + 4, sc, m);
        const float scale = d * static_cast<float>(sc);
        const float min = dm * static_cast<float>(m);
        const uint8_t * qs = blk + 16 + (sub / 2) * 32 + within;
        const bool high_nibble = (sub & 1) != 0;
        if (valid == Span) {
            if constexpr (Span >= 16) {
                #pragma unroll
                for (int offset = 0; offset < Span; offset += 16) {
                    const uint4 packed = *reinterpret_cast<const uint4 *>(qs + offset);
                    write_q4k_word(packed.x, high_nibble, scale, min, out + offset);
                    write_q4k_word(packed.y, high_nibble, scale, min, out + offset + 4);
                    write_q4k_word(packed.z, high_nibble, scale, min, out + offset + 8);
                    write_q4k_word(packed.w, high_nibble, scale, min, out + offset + 12);
                }
            } else {
                const uint2 packed = *reinterpret_cast<const uint2 *>(qs);
                write_q4k_word(packed.x, high_nibble, scale, min, out);
                write_q4k_word(packed.y, high_nibble, scale, min, out + 4);
            }
            return;
        }
        for (int j = 0; j < valid; ++j) {
            const int q = high_nibble ? static_cast<int>(qs[j] >> 4)
                                      : static_cast<int>(qs[j] & 0xF);
            out[j] = __float2half(scale * static_cast<float>(q) - min);
        }
    } else if (DType == YUUKA_DTYPE_Q5_K) {
        const int sub = static_cast<int>((k % 256) / 32);
        const int within = static_cast<int>(k & 31);
        const uint8_t * blk = row + (k / 256) * 176;
        const float d = load_f16_device(blk);
        const float dm = load_f16_device(blk + 2);
        uint8_t sc = 0;
        uint8_t m = 0;
        get_scale_min_k4(sub, blk + 4, sc, m);
        const float scale = d * static_cast<float>(sc);
        const float min = dm * static_cast<float>(m);
        const uint8_t * ql = blk + 48 + (sub / 2) * 32 + within;
        const uint8_t * qh = blk + 16 + within;
        const bool high_nibble = (sub & 1) != 0;
        if (valid == Span) {
            if constexpr (Span >= 16) {
                #pragma unroll
                for (int offset = 0; offset < Span; offset += 16) {
                    const uint4 packed = *reinterpret_cast<const uint4 *>(ql + offset);
                    const uint4 high = *reinterpret_cast<const uint4 *>(qh + offset);
                    write_q5k_word(packed.x, high.x, high_nibble, sub, scale, min, out + offset);
                    write_q5k_word(packed.y, high.y, high_nibble, sub, scale, min, out + offset + 4);
                    write_q5k_word(packed.z, high.z, high_nibble, sub, scale, min, out + offset + 8);
                    write_q5k_word(packed.w, high.w, high_nibble, sub, scale, min, out + offset + 12);
                }
            } else {
                const uint2 packed = *reinterpret_cast<const uint2 *>(ql);
                const uint2 high = *reinterpret_cast<const uint2 *>(qh);
                write_q5k_word(packed.x, high.x, high_nibble, sub, scale, min, out);
                write_q5k_word(packed.y, high.y, high_nibble, sub, scale, min, out + 4);
            }
            return;
        }
        for (int j = 0; j < valid; ++j) {
            int q = high_nibble ? static_cast<int>(ql[j] >> 4)
                                : static_cast<int>(ql[j] & 0xF);
            if (qh[j] & static_cast<uint8_t>(1u << sub)) {
                q += 16;
            }
            out[j] = __float2half(scale * static_cast<float>(q) - min);
        }
    }
}

// Each span stays inside one Q6_K scale group. Block starts are only
// two-byte aligned, so the packed words are assembled from 16-bit halves.
template <int Span>
__device__ __forceinline__ void decode_q6k_span(const uint8_t * blk, int j,
                                                  __half * out) {
    const int8_t * sc = reinterpret_cast<const int8_t *>(blk + 192);
    const int half_block = j / 128;
    const int l = j & 127;
    const uint8_t * ql = blk + half_block * 64 + (l & 63);
    const uint8_t * qh = blk + 128 + half_block * 32 + (l & 31);
    const int ql_shift = (l / 64) * 4;
    const int qh_shift = (l / 32) * 2;
    const float d = load_f16_device(blk + 208) *
                    static_cast<float>(sc[half_block * 8 + l / 16]);
    #pragma unroll
    for (int offset = 0; offset < Span; offset += 4) {
        const auto * low = reinterpret_cast<const uint16_t *>(ql + offset);
        const auto * high = reinterpret_cast<const uint16_t *>(qh + offset);
        const uint32_t ql_word = uint32_t(low[0]) | (uint32_t(low[1]) << 16);
        const uint32_t qh_word = uint32_t(high[0]) | (uint32_t(high[1]) << 16);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = static_cast<int>((ql_word >> (8 * i + ql_shift)) & 0xF) |
                          (static_cast<int>((qh_word >> (8 * i + qh_shift)) & 3) << 4);
            out[offset + i] = __float2half(d * static_cast<float>(q - 32));
        }
    }
}

template <int BlockM, int BlockK>
__device__ __forceinline__ void load_a_tile(__half * tile, const float * x,
                                            int64_t m0, int64_t k0, int64_t rows,
                                            int64_t n_in) {
    for (int idx = threadIdx.x; idx < BlockM * BlockK; idx += kThreads) {
        const int r = idx / BlockK;
        const int c = idx % BlockK;
        const int64_t gr = m0 + r;
        const int64_t gk = k0 + c;
        const float value = (gr < rows && gk < n_in) ? x[gr * n_in + gk] : 0.0f;
        tile[r * BlockK + c] = __float2half(value);
    }
}

// load_b_tile stages a kBlockN x BlockK weight tile. Block-quantized layouts
// decode one contiguous span per thread: the block header is amortized, Q4_K and
// Q5_K use vector global loads, and no decoded span is staged in registers or
// scratch. Q6_K decodes four values per thread from one ql word and one qh word;
// the dense layouts keep the element mapping where consecutive lanes read
// consecutive row bytes, because they have no header worth hoisting above the
// per-value cost.
template <uint32_t DType, int BlockK>
__device__ __forceinline__ void load_b_tile(__half * tile, const uint8_t * w,
                                            int64_t n0, int64_t k0, int64_t n_in,
                                            int64_t n_out, uint64_t row_bytes) {
    constexpr int kThreadsPerRow = kThreads / kBlockN;
    constexpr int kSpan = BlockK / kThreadsPerRow;
    constexpr int kRowsPerPass = kThreads / kThreadsPerRow;
    static_assert(BlockK % kThreadsPerRow == 0, "span must divide the K step");
    static_assert(kSpan == 8 || kSpan == 16, "span decoder supports 8 or 16 values");
    if (DType == YUUKA_DTYPE_F32 || DType == YUUKA_DTYPE_F16 || DType == YUUKA_DTYPE_BF16) {
        for (int idx = threadIdx.x; idx < kBlockN * BlockK; idx += kThreads) {
            const int s = idx / BlockK;
            const int c = idx % BlockK;
            const int64_t gn = n0 + s;
            const int64_t gk = k0 + c;
            float value = 0.0f;
            if (gn < n_out && gk < n_in) {
                const uint8_t * row = w + gn * row_bytes;
                if (DType == YUUKA_DTYPE_F32) {
                    value = reinterpret_cast<const float *>(row)[gk];
                } else {
                    value = packed_value(DType, row, gk);
                }
            }
            tile[s * BlockK + c] = __float2half(value);
        }
        return;
    }
    if (DType == YUUKA_DTYPE_Q6_K) {
        static_assert(BlockK == 32, "the Q6_K span covers 32 K values per row");
        // Eight lanes cover one row and four values per lane, so a pass stages
        // 32 rows.
        const int row_in_group = threadIdx.x / 8;
        const int col0 = (threadIdx.x % 8) * 4;
        for (int r = row_in_group; r < kBlockN; r += kThreads / 8) {
            __half * dst = tile + r * BlockK + col0;
            const int64_t gn = n0 + r;
            const int64_t gk = k0 + col0;
            const bool in_range = gn < n_out && gk < n_in;
            const int64_t remaining = in_range ? n_in - gk : 0;
            const int valid =
                in_range ? static_cast<int>(remaining < 4 ? remaining : 4) : 0;
            const uint8_t * row = w + gn * row_bytes;
            if (valid == 4) {
                decode_q6k_span<4>(row + (gk / 256) * 210, static_cast<int>(gk % 256), dst);
                continue;
            }
            for (int j = 0; j < valid; ++j) {
                const int64_t col = gk + j;
                dst[j] = __float2half(
                    q6k_value(row + (col / 256) * 210, static_cast<int>(col % 256)));
            }
            for (int j = valid; j < 4; ++j) {
                dst[j] = __float2half(0.0f);
            }
        }
        return;
    }
    const int row_in_group = threadIdx.x / kThreadsPerRow;
    const int col0 = (threadIdx.x % kThreadsPerRow) * kSpan;
    for (int r = row_in_group; r < kBlockN; r += kRowsPerPass) {
        __half * dst = tile + r * BlockK + col0;
        const int64_t gn = n0 + r;
        const int64_t gk = k0 + col0;
        const bool in_range = gn < n_out && gk < n_in;
        const int64_t remaining = in_range ? n_in - gk : 0;
        const int valid =
            in_range ? static_cast<int>(remaining < kSpan ? remaining : kSpan) : 0;
        if (valid == kSpan) {
            decode_span<DType, kSpan>(w + gn * row_bytes, gk, kSpan, dst);
            continue;
        }
        if (valid > 0) {
            decode_span<DType, kSpan>(w + gn * row_bytes, gk, valid, dst);
        }
        for (int j = valid; j < kSpan; ++j) {
            dst[j] = __float2half(0.0f);
        }
    }
}

// gemm_wmma_kernel computes a BlockM x 64 output tile with eight waves. Each
// wave owns one A fragment and NFragments B fragments; the 32-row variant keeps
// one fragment per wave, and the 64-row variant reuses one decoded B tile
// across two accumulator fragments. A and B staging is double buffered over a
// BlockK-wide K step: the next slice loads while the current slice feeds WMMA.
// The C staging tile aliases the A/B staging memory after the K loop.
template <uint32_t DType, int BlockM, int NFragments, int BlockK>
__global__ void gemm_wmma_kernel(float * out, const float * x, const uint8_t * w,
                                 int64_t n_in, int64_t n_out, int64_t rows,
                                 uint64_t row_bytes) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    constexpr int kWaveCols = kBlockN / 16 / NFragments;
    const int wm = warp / kWaveCols;
    const int wn = warp % kWaveCols;
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BlockM;
    const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kBlockN;

    __shared__ __align__(16) unsigned char staging[
        2 * (BlockM + kBlockN) * BlockK * sizeof(__half)];
    __half * a_tile = reinterpret_cast<__half *>(staging);
    __half * b_tile = a_tile + 2 * BlockM * BlockK;
    float * c_tile = reinterpret_cast<float *>(staging);

    rocwmma::fragment<rocwmma::accumulator, 16, 16, 16, float> c_frag0;
    rocwmma::fragment<rocwmma::accumulator, 16, 16, 16, float> c_frag1;
    rocwmma::fill_fragment(c_frag0, 0.0f);
    if constexpr (NFragments == 2) {
        rocwmma::fill_fragment(c_frag1, 0.0f);
    }

    load_a_tile<BlockM, BlockK>(a_tile, x, m0, 0, rows, n_in);
    load_b_tile<DType, BlockK>(b_tile, w, n0, 0, n_in, n_out, row_bytes);
    __syncthreads();

    int current = 0;
    for (int64_t k0 = 0; k0 < n_in; k0 += BlockK) {
        const int next = current ^ 1;
        if (k0 + BlockK < n_in) {
            load_a_tile<BlockM, BlockK>(a_tile + next * BlockM * BlockK, x, m0,
                                        k0 + BlockK, rows, n_in);
            load_b_tile<DType, BlockK>(b_tile + next * kBlockN * BlockK, w, n0,
                                       k0 + BlockK, n_in, n_out, row_bytes);
        }
        const __half * a_cur = a_tile + current * BlockM * BlockK;
        const __half * b_cur = b_tile + current * kBlockN * BlockK;
        rocwmma::fragment<rocwmma::matrix_a, 16, 16, 16, __half, rocwmma::row_major> a_frag;
        rocwmma::fragment<rocwmma::matrix_b, 16, 16, 16, __half, rocwmma::col_major> b_frag0;
        rocwmma::fragment<rocwmma::matrix_b, 16, 16, 16, __half, rocwmma::col_major> b_frag1;
        for (int kk = 0; kk < BlockK; kk += 16) {
            rocwmma::load_matrix_sync(a_frag, a_cur + (wm * 16) * BlockK + kk,
                                      BlockK);
            rocwmma::load_matrix_sync(
                b_frag0, b_cur + (wn * NFragments * 16) * BlockK + kk, BlockK);
            rocwmma::mma_sync(c_frag0, a_frag, b_frag0, c_frag0);
            if constexpr (NFragments == 2) {
                rocwmma::load_matrix_sync(
                    b_frag1, b_cur + (wn * NFragments * 16 + 16) * BlockK + kk,
                    BlockK);
                rocwmma::mma_sync(c_frag1, a_frag, b_frag1, c_frag1);
            }
        }
        __syncthreads();
        current = next;
    }

    rocwmma::store_matrix_sync(c_tile + (wm * 16) * kBlockN + (wn * NFragments * 16),
                               c_frag0, kBlockN, rocwmma::mem_row_major);
    if constexpr (NFragments == 2) {
        rocwmma::store_matrix_sync(
            c_tile + (wm * 16) * kBlockN + (wn * NFragments * 16 + 16), c_frag1,
            kBlockN, rocwmma::mem_row_major);
    }
    __syncthreads();
    for (int idx = tid; idx < BlockM * kBlockN; idx += kThreads) {
        const int r = idx / kBlockN;
        const int c = idx % kBlockN;
        const int64_t gr = m0 + r;
        const int64_t gn = n0 + c;
        if (gr < rows && gn < n_out) {
            out[gr * n_out + gn] = c_tile[r * kBlockN + c];
        }
    }
}

// gemm_wmma_k32_kernel is the 32x64 tile with a 32-wide K step and one
// accumulator fragment per wave. It stays the measured choice for small row
// counts, where the 64-row tile wastes rows on partial M tiles.
template <uint32_t DType>
__global__ void gemm_wmma_k32_kernel(float * out, const float * x,
                                     const uint8_t * w, int64_t n_in,
                                     int64_t n_out, int64_t rows,
                                     uint64_t row_bytes) {
    constexpr int kM32 = 32;
    constexpr int kK32 = 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wm = warp / (kBlockN / 16);
    const int wn = warp % (kBlockN / 16);
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * kM32;
    const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kBlockN;

    __shared__ __align__(16) __half a_tile[kM32 * kK32];
    __shared__ __align__(16) __half b_tile[kBlockN * kK32];
    __shared__ float c_tile[kM32 * kBlockN];

    rocwmma::fragment<rocwmma::accumulator, 16, 16, 16, float> c_frag;
    rocwmma::fill_fragment(c_frag, 0.0f);

    for (int64_t k0 = 0; k0 < n_in; k0 += kK32) {
        load_a_tile<kM32, kK32>(a_tile, x, m0, k0, rows, n_in);
        load_b_tile<DType, kK32>(b_tile, w, n0, k0, n_in, n_out, row_bytes);
        __syncthreads();
        rocwmma::fragment<rocwmma::matrix_a, 16, 16, 16, __half, rocwmma::row_major> a_frag;
        rocwmma::fragment<rocwmma::matrix_b, 16, 16, 16, __half, rocwmma::col_major> b_frag;
        for (int kk = 0; kk < kK32; kk += 16) {
            if (k0 + kk >= n_in) {
                break;
            }
            rocwmma::load_matrix_sync(a_frag, a_tile + (wm * 16) * kK32 + kk, kK32);
            rocwmma::load_matrix_sync(b_frag, b_tile + (wn * 16) * kK32 + kk, kK32);
            rocwmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        __syncthreads();
    }

    rocwmma::store_matrix_sync(c_tile + (wm * 16) * kBlockN + wn * 16, c_frag,
                               kBlockN, rocwmma::mem_row_major);
    __syncthreads();
    for (int idx = tid; idx < kM32 * kBlockN; idx += kThreads) {
        const int r = idx / kBlockN;
        const int c = idx % kBlockN;
        const int64_t gr = m0 + r;
        const int64_t gn = n0 + c;
        if (gr < rows && gn < n_out) {
            out[gr * n_out + gn] = c_tile[r * kBlockN + c];
        }
    }
}

// gemm_wmma_swiglu_kernel computes two GEMMs that share the same activation
// tile and writes silu(gate) * up in one epilogue. Both weight matrices have
// the same shape and dtype. The C staging tile aliases the A/B staging memory
// after the K loop, and no gate or up intermediate is written to global memory.
template <uint32_t DType, int BlockM, int NFragments>
__global__ void gemm_wmma_swiglu_kernel(float * out, const float * x,
                                        const uint8_t * w_gate,
                                        const uint8_t * w_up, int64_t n_in,
                                        int64_t n_out, int64_t rows,
                                        uint64_t row_bytes) {
    constexpr int kK = kFusedBlockK;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    constexpr int kWaveCols = kBlockN / 16 / NFragments;
    const int wm = warp / kWaveCols;
    const int wn = warp % kWaveCols;
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BlockM;
    const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kBlockN;

    __shared__ __align__(16) unsigned char staging[
        2 * (BlockM + 2 * kBlockN) * kK * sizeof(__half)];
    __half * a_tile = reinterpret_cast<__half *>(staging);
    __half * gate_tile = a_tile + 2 * BlockM * kK;
    __half * up_tile = gate_tile + 2 * kBlockN * kK;
    float * c_tile = reinterpret_cast<float *>(staging);

    rocwmma::fragment<rocwmma::accumulator, 16, 16, 16, float> gate0;
    rocwmma::fragment<rocwmma::accumulator, 16, 16, 16, float> gate1;
    rocwmma::fragment<rocwmma::accumulator, 16, 16, 16, float> up0;
    rocwmma::fragment<rocwmma::accumulator, 16, 16, 16, float> up1;
    rocwmma::fill_fragment(gate0, 0.0f);
    rocwmma::fill_fragment(up0, 0.0f);
    if constexpr (NFragments == 2) {
        rocwmma::fill_fragment(gate1, 0.0f);
        rocwmma::fill_fragment(up1, 0.0f);
    }

    load_a_tile<BlockM, kK>(a_tile, x, m0, 0, rows, n_in);
    load_b_tile<DType, kK>(gate_tile, w_gate, n0, 0, n_in, n_out, row_bytes);
    load_b_tile<DType, kK>(up_tile, w_up, n0, 0, n_in, n_out, row_bytes);
    __syncthreads();

    int current = 0;
    for (int64_t k0 = 0; k0 < n_in; k0 += kK) {
        const int next = current ^ 1;
        if (k0 + kK < n_in) {
            load_a_tile<BlockM, kK>(a_tile + next * BlockM * kK, x, m0,
                                    k0 + kK, rows, n_in);
            load_b_tile<DType, kK>(gate_tile + next * kBlockN * kK, w_gate, n0,
                                   k0 + kK, n_in, n_out, row_bytes);
            load_b_tile<DType, kK>(up_tile + next * kBlockN * kK, w_up, n0,
                                   k0 + kK, n_in, n_out, row_bytes);
        }
        const __half * a_cur = a_tile + current * BlockM * kK;
        const __half * g_cur = gate_tile + current * kBlockN * kK;
        const __half * u_cur = up_tile + current * kBlockN * kK;
        rocwmma::fragment<rocwmma::matrix_a, 16, 16, 16, __half, rocwmma::row_major> a_frag;
        rocwmma::fragment<rocwmma::matrix_b, 16, 16, 16, __half, rocwmma::col_major> g_frag0;
        rocwmma::fragment<rocwmma::matrix_b, 16, 16, 16, __half, rocwmma::col_major> u_frag0;
        rocwmma::fragment<rocwmma::matrix_b, 16, 16, 16, __half, rocwmma::col_major> g_frag1;
        rocwmma::fragment<rocwmma::matrix_b, 16, 16, 16, __half, rocwmma::col_major> u_frag1;
        for (int kk = 0; kk < kK; kk += 16) {
            rocwmma::load_matrix_sync(a_frag, a_cur + (wm * 16) * kK + kk, kK);
            rocwmma::load_matrix_sync(
                g_frag0, g_cur + (wn * NFragments * 16) * kK + kk, kK);
            rocwmma::load_matrix_sync(
                u_frag0, u_cur + (wn * NFragments * 16) * kK + kk, kK);
            rocwmma::mma_sync(gate0, a_frag, g_frag0, gate0);
            rocwmma::mma_sync(up0, a_frag, u_frag0, up0);
            if constexpr (NFragments == 2) {
                rocwmma::load_matrix_sync(
                    g_frag1, g_cur + (wn * NFragments * 16 + 16) * kK + kk, kK);
                rocwmma::load_matrix_sync(
                    u_frag1, u_cur + (wn * NFragments * 16 + 16) * kK + kk, kK);
                rocwmma::mma_sync(gate1, a_frag, g_frag1, gate1);
                rocwmma::mma_sync(up1, a_frag, u_frag1, up1);
            }
        }
        __syncthreads();
        current = next;
    }

    for (uint32_t i = 0; i < gate0.num_elements; ++i) {
        const float g = gate0.x[i];
        gate0.x[i] = (g / (1.0f + expf(-g))) * up0.x[i];
    }
    if constexpr (NFragments == 2) {
        for (uint32_t i = 0; i < gate1.num_elements; ++i) {
            const float g = gate1.x[i];
            gate1.x[i] = (g / (1.0f + expf(-g))) * up1.x[i];
        }
    }

    rocwmma::store_matrix_sync(c_tile + (wm * 16) * kBlockN + (wn * NFragments * 16),
                               gate0, kBlockN, rocwmma::mem_row_major);
    if constexpr (NFragments == 2) {
        rocwmma::store_matrix_sync(
            c_tile + (wm * 16) * kBlockN + (wn * NFragments * 16 + 16), gate1,
            kBlockN, rocwmma::mem_row_major);
    }
    __syncthreads();
    for (int idx = tid; idx < BlockM * kBlockN; idx += kThreads) {
        const int r = idx / kBlockN;
        const int c = idx % kBlockN;
        const int64_t gr = m0 + r;
        const int64_t gn = n0 + c;
        if (gr < rows && gn < n_out) {
            out[gr * n_out + gn] = c_tile[r * kBlockN + c];
        }
    }
}



template <uint32_t DType, int BlockM, int NFragments, int BlockK>
void launch_wmma_tile(float * out, const float * x, const uint8_t * w,
                      int64_t n_in, int64_t n_out, int64_t rows,
                      uint64_t row_bytes, hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>((n_out + kBlockN - 1) / kBlockN),
                    static_cast<unsigned>((rows + BlockM - 1) / BlockM));
    gemm_wmma_kernel<DType, BlockM, NFragments, BlockK>
        <<<grid, kThreads, 0, stream>>>(out, x, w, n_in, n_out, rows, row_bytes);
}

#if defined(YUUKA_DIRECT_FP16_WMMA)
constexpr int kDirectMinRows = 17;
constexpr int kDirectMaxRows = 127;

template <uint32_t DType>
bool direct_fp16_shape(const float * x, const uint8_t * w, int64_t n_in,
                       int64_t n_out, int64_t rows) {
    constexpr size_t weight_alignment = DType == YUUKA_DTYPE_Q6_K ? 2 : 16;
    return rows >= kDirectMinRows && rows <= kDirectMaxRows &&
           n_in % 256 == 0 && n_out % 128 == 0 &&
           reinterpret_cast<uintptr_t>(x) % alignof(float4) == 0 &&
           reinterpret_cast<uintptr_t>(w) % weight_alignment == 0;
}

#if defined(__gfx1151__)
using DirectOperand = _Float16 __attribute__((ext_vector_type(16)));
using DirectAccum = float __attribute__((ext_vector_type(8)));
using DirectWords = uint32_t __attribute__((ext_vector_type(8)));

#if defined(YUUKA_DIRECT_FP16_WMMA)
__device__ __forceinline__ uint32_t short_tail_pack_half_pair(float low, float high) {
    return __builtin_bit_cast(uint32_t, __floats2half2_rn(low, high));
}

__device__ __forceinline__ uint32_t short_tail_bf16_to_half_pair(uint32_t bits) {
    return short_tail_pack_half_pair(__uint_as_float(bits << 16),
                                     __uint_as_float(bits & 0xffff0000u));
}

__device__ __forceinline__ DirectOperand short_tail_operand(uint4 own) {
    // The GFX11 WMMA operand starts with the lane's own eight K values.
    // The other eight come from the lane for the same row in the other half-wave.
    const DirectWords words{own.x, own.y, own.z, own.w,
                            __shfl_xor(own.x, 16), __shfl_xor(own.y, 16),
                            __shfl_xor(own.z, 16), __shfl_xor(own.w, 16)};
    return __builtin_bit_cast(DirectOperand, words);
}
#endif

// Each 16-value fragment has two planes of eight values. Each plane
// advances one 16-byte bank group per row. XOR the K span into the row
// index to spread adjacent K stores across distinct bank groups.
template <int TileRows>
__device__ __forceinline__ int direct_half8_offset(int row, int k8) {
    return k8 * TileRows + (row ^ k8);
}

template <int TileRows>
__device__ __forceinline__ DirectOperand direct_operand(const uint4 * tile,
                                                         int row, int k16, int half_wave) {
    // Match rocWMMA's GFX11 half-wave ordering. The upper lanes start
    // with the second eight K values before reading the lower half.
    const uint4 first = tile[direct_half8_offset<TileRows>(row, 2 * k16 + half_wave)];
    const uint4 second = tile[direct_half8_offset<TileRows>(row, 2 * k16 + (half_wave ^ 1))];
    const DirectWords words{first.x, first.y, first.z, first.w,
                            second.x, second.y, second.z, second.w};
    return __builtin_bit_cast(DirectOperand, words);
}

template <int TileM, int StepK, int Threads = kThreads>
__device__ __forceinline__ void stage_direct_fp16_inputs(
    uint4 * tile, const float * x, int64_t m0, int64_t k0, int64_t rows, int64_t n_in) {
    constexpr int kSpans = StepK / 8;
    for (int idx = threadIdx.x; idx < TileM * kSpans; idx += Threads) {
        const int r = idx / kSpans;
        const int k8 = idx % kSpans;
        uint4 packed{};
        if (m0 + r < rows) {
            const auto * src = reinterpret_cast<const float4 *>(x + (m0 + r) * n_in + k0 + 8 * k8);
            const float4 first = src[0];
            const float4 second = src[1];
            const __half2 pair0 = __floats2half2_rn(first.x, first.y);
            const __half2 pair1 = __floats2half2_rn(first.z, first.w);
            const __half2 pair2 = __floats2half2_rn(second.x, second.y);
            const __half2 pair3 = __floats2half2_rn(second.z, second.w);
            packed = make_uint4(__builtin_bit_cast(uint32_t, pair0),
                                __builtin_bit_cast(uint32_t, pair1),
                                __builtin_bit_cast(uint32_t, pair2),
                                __builtin_bit_cast(uint32_t, pair3));
        }
        tile[direct_half8_offset<TileM>(r, k8)] = packed;
    }
}

// stage_direct_f16_inputs stages an already converted F16 activation tile. The
// cast pass and the in-kernel FP32 conversion both round through
// __float2half, so the staged halves are the same bits.
template <int TileM, int StepK, int Threads = kThreads>
__device__ __forceinline__ void stage_direct_f16_inputs(
    uint4 * tile, const __half * x, int64_t m0, int64_t k0, int64_t rows, int64_t n_in) {
    constexpr int kSpans = StepK / 8;
    for (int idx = threadIdx.x; idx < TileM * kSpans; idx += Threads) {
        const int r = idx / kSpans;
        const int k8 = idx % kSpans;
        uint4 packed{};
        if (m0 + r < rows) {
            packed = *reinterpret_cast<const uint4 *>(x + (m0 + r) * n_in + k0 + 8 * k8);
        }
        tile[direct_half8_offset<TileM>(r, k8)] = packed;
    }
}

template <uint32_t DType, int TileN, int StepK, bool Fused, int Threads = kThreads,
          bool MagicQ8 = false>
__device__ __forceinline__ void stage_direct_fp16_weights(
    uint4 * gate_tile, uint4 * up_tile, const uint8_t * gate, const uint8_t * up,
    int64_t n0, int64_t k0, uint64_t row_bytes) {
    constexpr int kSpanSize = DType == YUUKA_DTYPE_Q6_K ? 16 : 32;
    constexpr int kSpans = StepK / kSpanSize;
    constexpr int kGateSpans = TileN * kSpans;
    for (int idx = threadIdx.x; idx < (Fused ? 2 : 1) * kGateSpans; idx += Threads) {
        const bool second = Fused && idx >= kGateSpans;
        const int span = idx % kGateSpans;
        const int col = span / kSpans;
        const int slot = span % kSpans;
        const int64_t k = k0 + kSpanSize * slot;
        uint4 * dst = second ? up_tile : gate_tile;
        const uint8_t * row = (second ? up : gate) + (n0 + col) * row_bytes;
        alignas(16) __half values[kSpanSize];
        if constexpr (DType == YUUKA_DTYPE_Q8_0 && MagicQ8) {
            decode_q8_0_magic_span<kSpanSize>(row, k, kSpanSize, values);
        } else if constexpr (DType == YUUKA_DTYPE_Q6_K) {
            decode_q6k_span<kSpanSize>(row + (k / 256) * 210, static_cast<int>(k % 256), values);
        } else {
            decode_span<DType, kSpanSize>(row, k, kSpanSize, values);
        }
        constexpr int kHalfVectors = kSpanSize / 8;
        #pragma unroll
        for (int block = 0; block < kHalfVectors; ++block) {
            uint4 packed;
            __builtin_memcpy(&packed, values + 8 * block, sizeof(packed));
            dst[direct_half8_offset<TileN>(col, slot * kHalfVectors + block)] = packed;
        }
    }
}
#endif

#if defined(YUUKA_DIRECT_FP16_WMMA)
constexpr int kHCShortK = 10240;
constexpr int kHCShortN = 320;

// One wave owns a 16x16 output tile and accumulates the original K16 WMMA
// fragments in order. It consumes the original FP32 input and BF16 weights.
__global__ void hc_down_short_tail_kernel(float * out, const float * x,
                                          const uint16_t * weights, int rows) {
#if defined(__gfx1151__)
    const int lane = threadIdx.x;
    const int half_wave = lane / 16;
    const int m0 = blockIdx.y * 16;
    const int m = m0 + lane % 16;
    const int n = blockIdx.x * 16 + lane % 16;
    const uint16_t * w = weights + n * kHCShortK + 8 * half_wave;
    // Mask invalid M rows before loading them. All lanes still enter WMMA.
    const float * input = x + (m < rows ? m * kHCShortK + 8 * half_wave : 0);
    DirectAccum accum{};
    #pragma unroll 2
    for (int k = 0; k < kHCShortK; k += 16) {
        uint4 a_half{};
        if (m < rows) {
            const auto * vec = reinterpret_cast<const float4 *>(input + k);
            const float4 lo = vec[0], hi = vec[1];
            a_half = make_uint4(short_tail_pack_half_pair(lo.x, lo.y),
                                short_tail_pack_half_pair(lo.z, lo.w),
                                short_tail_pack_half_pair(hi.x, hi.y),
                                short_tail_pack_half_pair(hi.z, hi.w));
        }
        const uint4 b_bf16 = *reinterpret_cast<const uint4 *>(w + k);
        const uint4 b_half = make_uint4(short_tail_bf16_to_half_pair(b_bf16.x),
                                       short_tail_bf16_to_half_pair(b_bf16.y),
                                       short_tail_bf16_to_half_pair(b_bf16.z),
                                       short_tail_bf16_to_half_pair(b_bf16.w));
        const DirectOperand a = short_tail_operand(a_half);
        const DirectOperand b = short_tail_operand(b_half);
        accum = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, accum);
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int token = m0 + 2 * i + half_wave;
        if (token < rows) out[token * kHCShortN + n] = accum[i];
    }
#else
    (void)out;
    (void)x;
    (void)weights;
    (void)rows;
#endif
}
#endif

template <uint32_t DType, int TileM, int TileN, int StepK, bool Fused>
__global__ void gemm_wmma_direct_kernel(
    float * out, const float * x, const uint8_t * gate, const uint8_t * up,
    int64_t n_in, int64_t n_out, int64_t rows, uint64_t row_bytes) {
#if defined(__gfx1151__)
    constexpr int kChannelWaves = TileN / 16;
    constexpr int kTokenWaves = (kThreads / 32) / kChannelWaves;
    constexpr int kTokenFrags = TileM / (16 * kTokenWaves);
    constexpr int kWeightVectors = TileN * StepK / 8;
    const int wave = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int m_wave = (wave / kChannelWaves) * 16 * kTokenFrags;
    const int n_wave = (wave % kChannelWaves) * 16;
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * TileM;
    const int64_t n0 = static_cast<int64_t>(blockIdx.x) * TileN;

    __shared__ uint4 weights[(Fused ? 2 : 1) * kWeightVectors];
    __shared__ uint4 inputs[TileM * StepK / 8];
    uint4 * up_tile = Fused ? weights + kWeightVectors : nullptr;
    DirectAccum gate_acc[kTokenFrags]{};
    DirectAccum up_acc[kTokenFrags]{};
    for (int64_t k = 0; k < n_in; k += StepK) {
        stage_direct_fp16_inputs<TileM, StepK>(inputs, x, m0, k, rows, n_in);
        stage_direct_fp16_weights<DType, TileN, StepK, Fused>(
            weights, up_tile, gate, up, n0, k, row_bytes);
        __syncthreads();
        #pragma unroll
        for (int k16 = 0; k16 < StepK / 16; ++k16) {
            const auto b_gate = direct_operand<TileN>(weights, n_wave + (lane & 15), k16, lane >> 4);
            DirectOperand b_up{};
            if constexpr (Fused) {
                b_up = direct_operand<TileN>(up_tile, n_wave + (lane & 15), k16, lane >> 4);
            }
            #pragma unroll
            for (int t = 0; t < kTokenFrags; ++t) {
                const auto a = direct_operand<TileM>(inputs, m_wave + t * 16 + (lane & 15), k16, lane >> 4);
                gate_acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b_gate, gate_acc[t]);
                if constexpr (Fused) {
                    up_acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b_up, up_acc[t]);
                }
            }
        }
        __syncthreads();
    }

    const int64_t gn = n0 + n_wave + (lane & 15);
    #pragma unroll
    for (int t = 0; t < kTokenFrags; ++t) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int64_t gm = m0 + m_wave + t * 16 + 2 * e + (lane >> 4);
            if (gm < rows) {
                float value = gate_acc[t][e];
                if constexpr (Fused) {
                    value = (value / (1.0f + expf(-value))) * up_acc[t][e];
                }
                out[gm * n_out + gn] = value;
            }
        }
    }
#else
    (void)out;
    (void)x;
    (void)gate;
    (void)up;
    (void)n_in;
    (void)n_out;
    (void)rows;
    (void)row_bytes;
#endif
}

// gemm_wmma_wide_kernel computes a 128-token by TileN-channel output tile with
// a StepK-wide K stage. Each wave owns ChanFrags 16-channel fragments and
// kTokenFrags 16-token fragments, so a decoded weight fragment is reused across
// every token fragment the wave owns. The 256-channel form gives every wave
// 32 channels and half the row tile; the 128-channel reference form keeps all
// eight token fragments in one wave. Activations may already be F16 (ActF16),
// in which case the CTA copies them instead of converting FP32.
//
// The transpose epilogue stages 32-channel by 128-token slabs through LDS
// (stride 48 floats) and writes each 32-channel row as one 128-byte global
// line; it requires a 256-channel tile with one token wave.
//
// Conv fuses the gated delta-net four-tap depthwise convolution into the
// epilogue of the production 512-thread tile. The CTA stages each 32-token
// window of the full 256-channel row tile through the same stage LDS, so a
// wave's 32 channels over 32 tokens are CTA-local. Tokens 3..31 of a window
// are convolved from the window; the first three and the chunk's last three
// stay raw in raw_out for the boundary pass and the carry state.
template <uint32_t DType, int TileN, int ChanFrags, int Threads, int StepK,
          bool ActF16, bool Transpose, bool Conv = false, int TileM = 128>
__global__ __launch_bounds__(Threads) void gemm_wmma_wide_kernel(
    float * out, const void * x, const uint8_t * w, int64_t n_in, int64_t n_out,
    int64_t rows, uint64_t row_bytes, const float * conv_w, float * raw_out) {
#if defined(__gfx1151__)
    constexpr int kTileM = TileM;
    constexpr int kWaves = Threads / 32;
    constexpr int kChannelWaves = TileN / (16 * ChanFrags);
    constexpr int kTokenWaves = kWaves / kChannelWaves;
    constexpr int kTokenFrags = kTileM / (16 * kTokenWaves);
    static_assert(kChannelWaves * kTokenWaves == kWaves, "wave layout must cover the tile");
    constexpr int kWeightVectors = TileN * StepK / 8;
    constexpr int kInputVectors = kTileM * StepK / 8;
    constexpr int kStageBytes = (kWeightVectors + kInputVectors) * 16;

    const int wave = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int m_wave = (wave / kChannelWaves) * 16 * kTokenFrags;
    const int n_wave = (wave % kChannelWaves) * 16 * ChanFrags;
    // Row tiles run first in launch order, so every channel block's weight
    // stage is reused across the whole row sweep while it is still resident.
    const int64_t m0 = static_cast<int64_t>(blockIdx.x) * kTileM;
    const int64_t n0 = static_cast<int64_t>(blockIdx.y) * TileN;

    __shared__ __align__(16) unsigned char storage[kStageBytes];
    uint4 * weights = reinterpret_cast<uint4 *>(storage);
    uint4 * inputs = weights + kWeightVectors;

    DirectAccum accum[kTokenFrags][ChanFrags]{};
    for (int64_t k = 0; k < n_in; k += StepK) {
        if constexpr (ActF16) {
            stage_direct_f16_inputs<kTileM, StepK, Threads>(
                inputs, static_cast<const __half *>(x), m0, k, rows, n_in);
        } else {
            stage_direct_fp16_inputs<kTileM, StepK, Threads>(
                inputs, static_cast<const float *>(x), m0, k, rows, n_in);
        }
        stage_direct_fp16_weights<DType, TileN, StepK, false, Threads, true>(
            weights, nullptr, w, nullptr, n0, k, row_bytes);
        __syncthreads();
        #pragma unroll
        for (int k16 = 0; k16 < StepK / 16; ++k16) {
            DirectOperand b[ChanFrags];
            #pragma unroll
            for (int f = 0; f < ChanFrags; ++f) {
                b[f] = direct_operand<TileN>(
                    weights, n_wave + f * 16 + (lane & 15), k16, lane >> 4);
            }
            #pragma unroll
            for (int t = 0; t < kTokenFrags; ++t) {
                const auto a = direct_operand<kTileM>(
                    inputs, m_wave + t * 16 + (lane & 15), k16, lane >> 4);
                #pragma unroll
                for (int f = 0; f < ChanFrags; ++f) {
                    accum[t][f] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                        a, b[f], accum[t][f]);
                }
            }
        }
        __syncthreads();
    }

    if constexpr (Conv) {
        static_assert(ActF16, "the fused convolution reads the cached F16 activation");
        static_assert(!Transpose, "the fused convolution stages its own window");
        static_assert(ChanFrags == 2 && kChannelWaves * 32 == TileN,
                      "the fused convolution owns 32 channels per wave");
        static_assert(kTileM % kSsmConvTileTokens == 0,
                      "the convolution window must tile the row tile");
        constexpr int kConvWindow = kSsmConvTileTokens;
        constexpr int kConvStride = TileN + 16;
        static_assert(kConvWindow * kConvStride * sizeof(float) <= kStageBytes,
                      "the convolution window reuses the stage LDS");
        constexpr int kTokensPerWave = kTileM / kTokenWaves;
        static_assert(kTokensPerWave % kConvWindow == 0,
                      "a wave's token range must cover whole convolution windows");
        constexpr int kWindows = kTileM / kConvWindow;
        constexpr int kWindowFrags = kConvWindow / 16;
        static_assert(kWindowFrags <= kTokenFrags, "the window must fit the wave");
        const int token_wave = wave / kChannelWaves;
        float * slab = reinterpret_cast<float *>(storage);
        for (int win = 0; win < kWindows; ++win) {
            if (token_wave == (win * kConvWindow) / kTokensPerWave) {
                const int first_frag = ((win * kConvWindow) % kTokensPerWave) / 16;
                #pragma unroll
                for (int g = 0; g < kWindowFrags; ++g) {
                    const int t = first_frag + g;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int local = g * 16 + 2 * e + (lane >> 4);
                        #pragma unroll
                        for (int f = 0; f < ChanFrags; ++f) {
                            slab[local * kConvStride + n_wave + f * 16 + (lane & 15)] =
                                accum[t][f][e];
                        }
                    }
                }
            }
            __syncthreads();
            constexpr int kQuadsPerRow = TileN / 4;
            constexpr int kQuads = kConvWindow * kQuadsPerRow;
            for (int idx = threadIdx.x; idx < kQuads; idx += Threads) {
                const int local = idx / kQuadsPerRow;
                const int channel = (idx % kQuadsPerRow) * 4;
                const int64_t gt = m0 + win * kConvWindow + local;
                if (gt >= rows) {
                    continue;
                }
                const int64_t gq = gt * n_out + n0 + channel;
                const float4 current = *reinterpret_cast<const float4 *>(
                    slab + local * kConvStride + channel);
                // The boundary pass owns the first three rows of every window;
                // the carry state needs the chunk's last three rows raw.
                if (local < 3 || local >= kConvWindow - 3 || gt + 3 >= rows) {
                    *reinterpret_cast<float4 *>(raw_out + gq) = current;
                }
                if (local >= 3) {
                    const float4 x0 = *reinterpret_cast<const float4 *>(
                        slab + (local - 3) * kConvStride + channel);
                    const float4 x1 = *reinterpret_cast<const float4 *>(
                        slab + (local - 2) * kConvStride + channel);
                    const float4 x2 = *reinterpret_cast<const float4 *>(
                        slab + (local - 1) * kConvStride + channel);
                    const float4 w0 = *reinterpret_cast<const float4 *>(
                        conv_w + (n0 + channel) * 4);
                    const float4 w1 = *reinterpret_cast<const float4 *>(
                        conv_w + (n0 + channel + 1) * 4);
                    const float4 w2 = *reinterpret_cast<const float4 *>(
                        conv_w + (n0 + channel + 2) * 4);
                    const float4 w3 = *reinterpret_cast<const float4 *>(
                        conv_w + (n0 + channel + 3) * 4);
                    const float4 value{
                        ssm_conv4_value(w0, x0.x, x1.x, x2.x, current.x),
                        ssm_conv4_value(w1, x0.y, x1.y, x2.y, current.y),
                        ssm_conv4_value(w2, x0.z, x1.z, x2.z, current.z),
                        ssm_conv4_value(w3, x0.w, x1.w, x2.w, current.w)};
                    *reinterpret_cast<float4 *>(out + gq) = value;
                }
            }
            __syncthreads();
        }
    } else if constexpr (!Transpose) {
        const int64_t gn = n0 + n_wave + (lane & 15);
        #pragma unroll
        for (int t = 0; t < kTokenFrags; ++t) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int64_t gm = m0 + m_wave + t * 16 + 2 * e + (lane >> 4);
                if (gm < rows) {
                    #pragma unroll
                    for (int f = 0; f < ChanFrags; ++f) {
                        out[gm * n_out + gn + f * 16] = accum[t][f][e];
                    }
                }
            }
        }
    } else {
        static_assert(kTokenWaves == 1, "the transpose epilogue owns the whole row tile");
        constexpr int kSlabChannels = 32;
        constexpr int kWavesPerSlab = kSlabChannels / (16 * ChanFrags);
        constexpr int kSlabStride = 48;
        constexpr int kSlabFloats = kTileM * kSlabStride;
        constexpr int kSlabsPerPass =
            (2 * kSlabFloats * sizeof(float) <= kStageBytes) ? 2 : 1;
        constexpr int kSlabBytes = kSlabsPerPass * kSlabFloats * sizeof(float);
        constexpr int kSlabGroups = kChannelWaves / kWavesPerSlab;
        constexpr int kPasses = kSlabGroups / kSlabsPerPass;
        static_assert(kSlabGroups % kSlabsPerPass == 0, "slabs must fill whole passes");
        static_assert(kSlabBytes <= kStageBytes, "the epilogue slabs reuse the stage LDS");
        float * slab = reinterpret_cast<float *>(storage);
        const int group = wave / kWavesPerSlab;
        for (int pass = 0; pass < kPasses; ++pass) {
            if (group / kSlabsPerPass == pass) {
                const int local = group % kSlabsPerPass;
                const int channel = (wave % kWavesPerSlab) * 16 * ChanFrags + (lane & 15);
                float * dst = slab + local * kSlabFloats;
                #pragma unroll
                for (int t = 0; t < kTokenFrags; ++t) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int row = t * 16 + 2 * e + (lane >> 4);
                        #pragma unroll
                        for (int f = 0; f < ChanFrags; ++f) {
                            dst[row * kSlabStride + channel + f * 16] = accum[t][f][e];
                        }
                    }
                }
            }
            __syncthreads();
            constexpr int kStoresPerPass = kSlabsPerPass * kTileM * (kSlabChannels / 4);
            for (int idx = threadIdx.x; idx < kStoresPerPass; idx += Threads) {
                const int local = idx / (kTileM * 8);
                const int rem = idx % (kTileM * 8);
                const int token = rem / 8;
                const int quad = rem % 8;
                const int64_t gm = m0 + token;
                if (gm < rows) {
                    const uint4 value = *reinterpret_cast<const uint4 *>(
                        slab + local * kSlabFloats + token * kSlabStride + quad * 4);
                    const int64_t gn = n0 + (pass * kSlabsPerPass + local) * kSlabChannels +
                                       quad * 4;
                    *reinterpret_cast<uint4 *>(out + gm * n_out + gn) = value;
                }
            }
            __syncthreads();
        }
    }
#else
    (void)out;
    (void)x;
    (void)w;
    (void)n_in;
    (void)n_out;
    (void)rows;
    (void)row_bytes;
    (void)conv_w;
    (void)raw_out;
#endif
}

template <uint32_t DType, int TileN, int ChanFrags, int Threads, int StepK,
          bool ActF16, bool Transpose, bool Conv = false, int TileM = 128>
void launch_wmma_wide_tile(float * out, const void * x, const uint8_t * w,
                           int64_t n_in, int64_t n_out, int64_t rows,
                           uint64_t row_bytes, hipStream_t stream,
                           const float * conv_w = nullptr, float * raw_out = nullptr) {
    const dim3 grid(static_cast<unsigned>((rows + TileM - 1) / TileM),
                    static_cast<unsigned>(n_out / TileN));
    gemm_wmma_wide_kernel<DType, TileN, ChanFrags, Threads, StepK, ActF16, Transpose, Conv,
                          TileM>
        <<<grid, Threads, 0, stream>>>(out, x, w, n_in, n_out, rows, row_bytes, conv_w,
                                       raw_out);
}

// launch_wmma_wide selects the measured wide dense form. The 256-channel tile
// keeps two channel fragments and two token waves per 512-thread block, so one
// decoded weight stage serves all 128 tokens and each activation fragment feeds
// two WMMA chains. The 128-channel reference form and its 512-thread layout
// serve the tile-width invariance test and the A/B measurement.
template <uint32_t DType, bool ActF16>
bool launch_wmma_wide(float * out, const void * x, const uint8_t * w, int64_t n_in,
                      int64_t n_out, int64_t rows, uint64_t row_bytes,
                      uint32_t channel_tile, uint32_t threads, hipStream_t stream) {
    if (rows < 128 || n_in <= 0 || n_in % 64 != 0 || n_out <= 0 || n_out % 128 != 0 ||
        reinterpret_cast<uintptr_t>(w) % 2 != 0) {
        return false;
    }
    constexpr size_t kInputAlign = ActF16 ? 2 : alignof(float4);
    if (reinterpret_cast<uintptr_t>(x) % kInputAlign != 0) {
        return false;
    }
    const bool wide256 = n_out % 256 == 0;
    const bool tile256 = channel_tile == 256 || (channel_tile == 0 && wide256);
    if (channel_tile != 0 && channel_tile != 128 && channel_tile != 256) {
        return false;
    }
    if (tile256) {
        if (!wide256) {
            return false;
        }
        if constexpr (ActF16) {
            if (threads == 0 || threads == 512) {
                launch_wmma_wide_tile<DType, 256, 2, 512, 64, ActF16, false>(
                    out, x, w, n_in, n_out, rows, row_bytes, stream);
                return true;
            }
            if (threads == 256) {
                // The 256-thread form keeps all eight token fragments in one
                // wave and writes through the LDS transpose epilogue. It is the
                // A/B arm for the 512-thread direct-store form.
                launch_wmma_wide_tile<DType, 256, 2, 256, 64, ActF16, true>(
                    out, x, w, n_in, n_out, rows, row_bytes, stream);
                return true;
            }
        }
        return false;
    }
    if constexpr (ActF16) {
        if (threads == 512) {
            launch_wmma_wide_tile<DType, 128, 1, 512, 64, ActF16, false>(
                out, x, w, n_in, n_out, rows, row_bytes, stream);
            return true;
        }
    }
    if (threads != 0 && threads != 256) {
        return false;
    }
    if constexpr (ActF16) {
        launch_wmma_wide_tile<DType, 128, 1, 256, 64, ActF16, false>(
            out, x, w, n_in, n_out, rows, row_bytes, stream);
        return true;
    }
    return false;
}

template <uint32_t DType, int TileM, int TileN, int StepK, bool Fused>
void launch_wmma_direct_tile(float * out, const float * x,
                             const uint8_t * gate, const uint8_t * up,
                             int64_t n_in, int64_t n_out, int64_t rows,
                             uint64_t row_bytes, hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>(n_out / TileN),
                    static_cast<unsigned>((rows + TileM - 1) / TileM));
    gemm_wmma_direct_kernel<DType, TileM, TileN, StepK, Fused>
        <<<grid, kThreads, 0, stream>>>(out, x, gate, up, n_in, n_out, rows, row_bytes);
}
template <uint32_t DType, bool Fused>
bool launch_wmma_direct(float * out, const float * x, const uint8_t * gate,
                        const uint8_t * up, int64_t n_in, int64_t n_out, int64_t rows,
                        uint64_t row_bytes, hipStream_t stream) {
    if (!direct_fp16_shape<DType>(x, gate, n_in, n_out, rows) ||
        (Fused && !direct_fp16_shape<DType>(x, up, n_in, n_out, rows))) {
        return false;
    }
    // A narrower fused tile keeps the two accumulator sets and both
    // weight matrices resident while doubling the fused K step.
    constexpr int kTileN = Fused ? 64 : 128;
    if (rows <= 32) {
        launch_wmma_direct_tile<DType, 32, kTileN, 64, Fused>(
            out, x, gate, up, n_in, n_out, rows, row_bytes, stream);
    } else {
        launch_wmma_direct_tile<DType, 64, kTileN, 64, Fused>(
            out, x, gate, up, n_in, n_out, rows, row_bytes, stream);
    }
    return true;
}

// The wide prefill tile covers 128 output channels by 128 tokens. The eight
// waves each own one 16-channel fragment and all eight token fragments, so one
// decoded weight tile serves the whole row tile. It is the F16 route's answer to
// the 64-token int8 direct tile: half as many weight stages and global weight
// reads for a 128-row submission, at the same 16 KiB + 16 KiB shared-memory
// footprint per CTA as the two int8 token subtiles it replaces.
template <uint32_t DType>
bool launch_wmma_direct_wide(float * out, const float * x, const uint8_t * w,
                             int64_t n_in, int64_t n_out, int64_t rows,
                             uint64_t row_bytes, hipStream_t stream) {
    if (rows < 128 || n_in <= 0 || n_in % 64 != 0 || n_out <= 0 ||
        n_out % 128 != 0 ||
        reinterpret_cast<uintptr_t>(x) % alignof(float4) != 0 ||
        reinterpret_cast<uintptr_t>(w) % 2 != 0) {
        return false;
    }
    launch_wmma_direct_tile<DType, 128, 128, 64, false>(
        out, x, w, nullptr, n_in, n_out, rows, row_bytes, stream);
    return true;
}
#endif

// launch_wmma_selected chooses the measured tile. The 64x64 tile with a 32-wide
// K step reuses a decoded B tile across two accumulator fragments, stages
// 16 KiB so four CTAs stay resident, and is used for wide projections at 64 or
// more rows. Tall-K projections keep the 32x64 tile: halving the output columns
// per CTA doubles the CTA count that hides the long K loop, and F16 and Q6_K
// tall-K shapes measured 40-90% slower with the 64-row tile. The 32x64 tile
// also stays for small batches, where the wasted rows of the 64-row tile
// dominate.
template <uint32_t DType>
void launch_wmma_selected(float * out, const float * x, const uint8_t * w,
                          int64_t n_in, int64_t n_out, int64_t rows,
                          uint64_t row_bytes, hipStream_t stream) {
#if defined(YUUKA_DIRECT_FP16_WMMA)
    if constexpr (DType == YUUKA_DTYPE_BF16) {
        if (n_in == kHCShortK && n_out == kHCShortN && rows >= 17 && rows <= 31 &&
            reinterpret_cast<uintptr_t>(x) % alignof(float4) == 0 &&
            reinterpret_cast<uintptr_t>(w) % alignof(uint4) == 0) {
            const dim3 grid(kHCShortN / 16, 2);
            hc_down_short_tail_kernel<<<grid, 32, 0, stream>>>(
                out, x, reinterpret_cast<const uint16_t *>(w), static_cast<int>(rows));
            return;
        }
    }
    if constexpr (DType == YUUKA_DTYPE_Q4_K || DType == YUUKA_DTYPE_Q5_K ||
                  DType == YUUKA_DTYPE_Q6_K) {
        if (launch_wmma_direct<DType, false>(out, x, w, nullptr, n_in, n_out,
                                             rows, row_bytes, stream)) {
            return;
        }
    }
#endif
    if (rows >= 64 && n_in <= n_out) {
        launch_wmma_tile<DType, 64, 2, 32>(out, x, w, n_in, n_out, rows,
                                           row_bytes, stream);
        return;
    }
    const dim3 grid(static_cast<unsigned>((n_out + kBlockN - 1) / kBlockN),
                    static_cast<unsigned>((rows + 31) / 32));
    gemm_wmma_k32_kernel<DType><<<grid, kThreads, 0, stream>>>(
        out, x, w, n_in, n_out, rows, row_bytes);
}

template <uint32_t DType, int BlockM, int NFragments>
void launch_wmma_swiglu_tile(float * out, const float * x, const uint8_t * w_gate,
                             const uint8_t * w_up, int64_t n_in, int64_t n_out,
                             int64_t rows, uint64_t row_bytes,
                             hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>((n_out + kBlockN - 1) / kBlockN),
                    static_cast<unsigned>((rows + BlockM - 1) / BlockM));
    gemm_wmma_swiglu_kernel<DType, BlockM, NFragments>
        <<<grid, kThreads, 0, stream>>>(out, x, w_gate, w_up, n_in, n_out, rows,
                                        row_bytes);
}

// launch_wmma_swiglu_selected uses the fused 64-row tile for wide projections at
// 64 or more rows, otherwise the 32-row tile. The fused kernel keeps its
// 32-wide K step because it stages gate and up tiles as well as the activation.
template <uint32_t DType>
void launch_wmma_swiglu_selected(float * out, const float * x,
                                 const uint8_t * w_gate, const uint8_t * w_up,
                                 int64_t n_in, int64_t n_out, int64_t rows,
                                 uint64_t row_bytes, hipStream_t stream) {
#if defined(YUUKA_DIRECT_FP16_WMMA)
    if constexpr (DType == YUUKA_DTYPE_Q4_K || DType == YUUKA_DTYPE_Q5_K ||
                  DType == YUUKA_DTYPE_Q6_K) {
        if (launch_wmma_direct<DType, true>(out, x, w_gate, w_up, n_in, n_out,
                                            rows, row_bytes, stream)) {
            return;
        }
    }
#endif
    if (rows >= 64 && n_in <= n_out) {
        launch_wmma_swiglu_tile<DType, 64, 2>(out, x, w_gate, w_up, n_in, n_out,
                                              rows, row_bytes, stream);
    } else {
        launch_wmma_swiglu_tile<DType, 32, 1>(out, x, w_gate, w_up, n_in, n_out,
                                              rows, row_bytes, stream);
    }
}

} // namespace

namespace {

#if defined(YUUKA_DIRECT_FP16_WMMA)
constexpr int kHcMixTileM = 128;   // tokens per CTA
constexpr int kHcMixStepK = 64;
constexpr int kHcMixStreams = 4;

// stage_hc_mix_weights stages the up-projection tile so that the four stream
// values of one hidden channel occupy four adjacent tile columns. Column
// c = channel * 4 + stream maps to the packed weight row
// stream * hidden + channel; the column order inside a 16-wide WMMA fragment
// then places the four stream lanes of a channel next to each other, which the
// read-mix epilogue folds with two half-wave shuffles.
#if defined(__gfx1151__)
constexpr int kHcMixTileN = 128;   // 32 hidden channels x 4 streams
template <uint32_t DType>
__device__ __forceinline__ void stage_hc_mix_weights(
    uint4 * tile, const uint8_t * w, int64_t channel0, int64_t k0, int64_t hidden,
    uint64_t row_bytes) {
    constexpr int kSpanSize = DType == YUUKA_DTYPE_Q6_K ? 16 : 32;
    constexpr int kSpans = kHcMixStepK / kSpanSize;
    constexpr int kHalfVectors = kSpanSize / 8;
    for (int idx = threadIdx.x; idx < kHcMixTileN * kSpans; idx += kThreads) {
        const int column = idx / kSpans;
        const int slot = idx % kSpans;
        const int64_t k = k0 + kSpanSize * slot;
        const int stream = column & 3;
        const int channel = column >> 2;
        const uint8_t * row = w + (stream * hidden + channel0 + channel) * row_bytes;
        alignas(16) __half values[kSpanSize];
        if constexpr (DType == YUUKA_DTYPE_Q6_K) {
            decode_q6k_span<kSpanSize>(row + (k / 256) * 210, static_cast<int>(k % 256),
                                       values);
        } else {
            decode_span<DType, kSpanSize>(row, k, kSpanSize, values);
        }
        #pragma unroll
        for (int block = 0; block < kHalfVectors; ++block) {
            uint4 packed;
            __builtin_memcpy(&packed, values + 8 * block, sizeof(packed));
            tile[direct_half8_offset<kHcMixTileN>(column,
                                                  slot * kHalfVectors + block)] = packed;
        }
    }
}
#endif

// hc_up_read_mix_q8_kernel computes the hyper-connection up projection
// (rank -> streams * hidden) and folds the read-mix in the epilogue. Each CTA
// owns 32 hidden channels for all four streams of 128 tokens, so one decoded
// weight tile serves the whole row block exactly like the wide dense tile. The
// normalized value of each stream lane is reconstructed from the residual, the
// per-(row,stream) scale, and the stream norm weight. The four stream lanes of
// a channel are adjacent inside a WMMA fragment, so two half-wave shuffles
// reduce them and only the first stream lane writes the averaged row.
template <uint32_t DType>
__global__ void hc_up_read_mix_q8_kernel(float * out, const float * x, const uint8_t * w,
                                         const float * residual, const float * scales,
                                         const float * norm_w, int64_t rank,
                                         int64_t hidden, int64_t rows,
                                         uint64_t row_bytes) {
#if defined(__gfx1151__)
    constexpr int kChannelWaves = kHcMixTileN / 16;          // 8
    constexpr int kTokenFrags = kHcMixTileM / 16;            // 8
    const int wave = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int n_wave = (wave % kChannelWaves) * 16;
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * kHcMixTileM;
    const int64_t channel0 = static_cast<int64_t>(blockIdx.x) * 32;

    __shared__ uint4 weights[kHcMixTileN * kHcMixStepK / 8];
    __shared__ uint4 inputs[kHcMixTileM * kHcMixStepK / 8];
    DirectAccum accum[kTokenFrags]{};
    for (int64_t k = 0; k < rank; k += kHcMixStepK) {
        stage_direct_fp16_inputs<kHcMixTileM, kHcMixStepK>(inputs, x, m0, k, rows, rank);
        stage_hc_mix_weights<DType>(weights, w, channel0, k, hidden, row_bytes);
        __syncthreads();
        #pragma unroll
        for (int k16 = 0; k16 < kHcMixStepK / 16; ++k16) {
            const auto b = direct_operand<kHcMixTileN>(
                weights, n_wave + (lane & 15), k16, lane >> 4);
            #pragma unroll
            for (int t = 0; t < kTokenFrags; ++t) {
                const auto a = direct_operand<kHcMixTileM>(
                    inputs, t * 16 + (lane & 15), k16, lane >> 4);
                accum[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, accum[t]);
            }
        }
        __syncthreads();
    }

    const int stream = lane & 3;
    const int channel = n_wave / 4 + ((lane & 15) >> 2);
    const int64_t gn = channel0 + channel;
    #pragma unroll
    for (int t = 0; t < kTokenFrags; ++t) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int64_t row = m0 + t * 16 + 2 * e + (lane >> 4);
            float value = 0.0f;
            if (row < rows) {
                const int64_t index = (row * kHcMixStreams + stream) * hidden + gn;
                const float na = residual[index] * scales[row * kHcMixStreams + stream] *
                                 norm_w[stream * hidden + gn];
                value = na * gate_activation(accum[t][e], YUUKA_GATE_SIGMOID);
            }
            // Reduce the four stream contributions of this channel. All lanes
            // enter the shuffles so a partial row never diverges them.
            value += __shfl_xor(value, 1);
            value += __shfl_xor(value, 2);
            if (row < rows && stream == 0) {
                out[row * hidden + gn] = 0.25f * value;
            }
        }
    }
#else
    (void)out;
    (void)x;
    (void)w;
    (void)residual;
    (void)scales;
    (void)norm_w;
    (void)rank;
    (void)hidden;
    (void)rows;
    (void)row_bytes;
#endif
}
#endif

} // namespace

namespace yuuka {

// The paired narrow kernel feeds WMMA directly from registers. The upper
// half-wave starts with the second eight K values, as in rocWMMA's GFX11
// operand layout. FP16 conversions and the K16 accumulation order match the
// existing single-matrix path.
#if defined(__gfx1151__)
using NarrowOperand = _Float16 __attribute__((ext_vector_type(16)));
using NarrowAccumulator = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ void narrow_half4(NarrowOperand & operand, int group,
                                             float a, float b, float c, float d) {
    using Words = uint32_t __attribute__((ext_vector_type(8)));
    auto words = __builtin_bit_cast(Words, operand);
    words[group * 2] = __builtin_bit_cast(uint32_t, __floats2half2_rn(a, b));
    words[group * 2 + 1] = __builtin_bit_cast(uint32_t, __floats2half2_rn(c, d));
    operand = __builtin_bit_cast(NarrowOperand, words);
}

__device__ __forceinline__ NarrowOperand narrow_q8_operand(const uint8_t * digits,
                                                           float scale, int half_wave) {
    NarrowOperand operand{};
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t word = load_u32_pair(digits + 4 * (g ^ (2 * half_wave)));
        narrow_half4(operand, g,
            scale * int8_t(word), scale * int8_t(word >> 8),
            scale * int8_t(word >> 16), scale * int8_t(word >> 24));
    }
    return operand;
}
#endif

template <int Waves>
__global__ void prefill_q8_0_pair_wmma_kernel(float * out0, float * out1,
                                               const float * x, const uint8_t * w0,
                                               const uint8_t * w1, int64_t width,
                                               int64_t rank, int64_t rows) {
#if defined(__gfx1151__)
    const int lane = threadIdx.x % 32;
    const int half_wave = lane / 16;
    const int64_t row = (int64_t(blockIdx.y) * Waves + threadIdx.x / 32) * 16;
    const int64_t channel = int64_t(blockIdx.x) * 16 + lane % 16;
    const int64_t input_row = row + lane % 16;
    const int64_t weight_stride = width / 32 * 34;
    w0 += channel * weight_stride;
    w1 += channel * weight_stride;
    NarrowAccumulator result0{}, result1{};
    for (int64_t k = 0; k < width; k += 32) {
        const float scale0 = load_f16_device(w0);
        const float scale1 = load_f16_device(w1);
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            NarrowOperand activation{};
            if (input_row < rows) {
                const auto * tile = reinterpret_cast<const float4 *>(x + input_row * width + k + part * 16);
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const float4 value = tile[g ^ (2 * half_wave)];
                    narrow_half4(activation, g, value.x, value.y, value.z, value.w);
                }
            }
            const auto beta = narrow_q8_operand(w0 + 2 + part * 16, scale0, half_wave);
            const auto alpha = narrow_q8_operand(w1 + 2 + part * 16, scale1, half_wave);
            result0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(activation, beta, result0);
            result1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(activation, alpha, result1);
        }
        w0 += 34;
        w1 += 34;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int64_t token = row + 2 * i + half_wave;
        if (token < rows) {
            out0[token * rank + channel] = result0[i];
            out1[token * rank + channel] = result1[i];
        }
    }
#else
    (void)out0;
    (void)out1;
    (void)x;
    (void)w0;
    (void)w1;
    (void)width;
    (void)rank;
    (void)rows;
#endif
}

void launch_prefill_q8_0_pair(float * out0, float * out1, const float * x,
                              const void * w0, const void * w1, uint64_t n_in,
                              uint64_t n_out, uint64_t rows, hipStream_t stream) {
    constexpr int waves = 1;
    const dim3 grid(n_out / 16, (rows + 16 * waves - 1) / (16 * waves));
    prefill_q8_0_pair_wmma_kernel<waves><<<grid, waves * 32, 0, stream>>>(
        out0, out1, x, static_cast<const uint8_t *>(w0), static_cast<const uint8_t *>(w1),
        n_in, n_out, rows);
}

bool launch_gemm_f16_wide(float * out, const void * x, const void * w,
                          uint64_t n_in, uint64_t n_out, uint64_t batch,
                          uint32_t dtype, uint32_t flags, uint32_t channel_tile,
                          uint32_t threads, hipStream_t stream) {
#if defined(YUUKA_DIRECT_FP16_WMMA)
    const uint64_t row_bytes = yuuka_packed_row_bytes(dtype, n_in);
    if (row_bytes == 0) {
        return false;
    }
    const auto * weights = static_cast<const uint8_t *>(w);
    const bool act_f16 = (flags & YUUKA_OP_FLAG_F16_ACT) != 0;
    if (!act_f16) {
        // The FP32-activation form keeps the original 128-channel reference
        // kernel so the tile-invariance test has an unchanged oracle.
        if (channel_tile > 128 || (threads != 0 && threads != 256)) {
            return false;
        }
        switch (dtype) {
            case YUUKA_DTYPE_Q8_0:
                return launch_wmma_direct_wide<YUUKA_DTYPE_Q8_0>(
                    out, static_cast<const float *>(x), weights,
                    static_cast<int64_t>(n_in), static_cast<int64_t>(n_out),
                    static_cast<int64_t>(batch), row_bytes, stream);
            case YUUKA_DTYPE_BF16:
                return launch_wmma_direct_wide<YUUKA_DTYPE_BF16>(
                    out, static_cast<const float *>(x), weights,
                    static_cast<int64_t>(n_in), static_cast<int64_t>(n_out),
                    static_cast<int64_t>(batch), row_bytes, stream);
            case YUUKA_DTYPE_F16:
                return launch_wmma_direct_wide<YUUKA_DTYPE_F16>(
                    out, static_cast<const float *>(x), weights,
                    static_cast<int64_t>(n_in), static_cast<int64_t>(n_out),
                    static_cast<int64_t>(batch), row_bytes, stream);
            default:
                return false;
        }
    }
    if (reinterpret_cast<uintptr_t>(out) % alignof(uint4) != 0) {
        return false;
    }
    switch (dtype) {
        case YUUKA_DTYPE_Q8_0:
            return launch_wmma_wide<YUUKA_DTYPE_Q8_0, true>(
                out, x, weights, static_cast<int64_t>(n_in),
                static_cast<int64_t>(n_out), static_cast<int64_t>(batch),
                row_bytes, channel_tile, threads, stream);
        case YUUKA_DTYPE_BF16:
            return launch_wmma_wide<YUUKA_DTYPE_BF16, true>(
                out, x, weights, static_cast<int64_t>(n_in),
                static_cast<int64_t>(n_out), static_cast<int64_t>(batch),
                row_bytes, channel_tile, threads, stream);
        case YUUKA_DTYPE_F16:
            return launch_wmma_wide<YUUKA_DTYPE_F16, true>(
                out, x, weights, static_cast<int64_t>(n_in),
                static_cast<int64_t>(n_out), static_cast<int64_t>(batch),
                row_bytes, channel_tile, threads, stream);
        default:
            return false;
    }
#else
    (void)out;
    (void)x;
    (void)w;
    (void)n_in;
    (void)n_out;
    (void)batch;
    (void)dtype;
    (void)flags;
    (void)channel_tile;
    (void)threads;
    (void)stream;
    return false;
#endif
}

// launch_gemm_f16_ssm_conv is the wide F16 dense GEMM with the four-tap
// depthwise convolution fused into the epilogue of the production 512-thread
// 256-channel tile. conv_out receives the convolved rows and raw_out the raw
// rows of each 32-token tile's first and last three tokens, which the boundary
// pass and the carry state consume. The convolution arithmetic is
// ssm_conv4_value, shared with the standalone convolution, so the fused and
// split routes are bit-identical. It returns false for any shape the fused
// tile does not serve; the caller must not launch then.
bool launch_gemm_f16_ssm_conv(float * conv_out, float * raw_out, const void * x,
                              const void * w, const float * conv_w, uint64_t n_in,
                              uint64_t n_out, uint64_t batch, uint32_t dtype,
                              hipStream_t stream) {
#if defined(YUUKA_DIRECT_FP16_WMMA)
    const uint64_t row_bytes = yuuka_packed_row_bytes(dtype, n_in);
    if (row_bytes == 0 || conv_out == nullptr || raw_out == nullptr || conv_w == nullptr ||
        batch < 128 || n_in == 0 || n_in % 64 != 0 || n_out == 0 || n_out % 256 != 0) {
        return false;
    }
    if (reinterpret_cast<uintptr_t>(x) % 2 != 0 ||
        reinterpret_cast<uintptr_t>(conv_out) % alignof(float4) != 0 ||
        reinterpret_cast<uintptr_t>(raw_out) % alignof(float4) != 0 ||
        reinterpret_cast<uintptr_t>(conv_w) % alignof(float4) != 0) {
        return false;
    }
    const auto * weights = static_cast<const uint8_t *>(w);
    const auto * input = static_cast<const void *>(x);
    const int64_t in = static_cast<int64_t>(n_in);
    const int64_t out = static_cast<int64_t>(n_out);
    const int64_t rows = static_cast<int64_t>(batch);
    switch (dtype) {
        case YUUKA_DTYPE_Q8_0:
            launch_wmma_wide_tile<YUUKA_DTYPE_Q8_0, 256, 2, 512, 64, true, false, true>(
                conv_out, input, weights, in, out, rows, row_bytes, stream, conv_w,
                raw_out);
            return true;
        case YUUKA_DTYPE_BF16:
            launch_wmma_wide_tile<YUUKA_DTYPE_BF16, 256, 2, 512, 64, true, false, true>(
                conv_out, input, weights, in, out, rows, row_bytes, stream, conv_w,
                raw_out);
            return true;
        case YUUKA_DTYPE_F16:
            launch_wmma_wide_tile<YUUKA_DTYPE_F16, 256, 2, 512, 64, true, false, true>(
                conv_out, input, weights, in, out, rows, row_bytes, stream, conv_w,
                raw_out);
            return true;
        default:
            return false;
    }
#else
    (void)conv_out;
    (void)raw_out;
    (void)x;
    (void)w;
    (void)conv_w;
    (void)n_in;
    (void)n_out;
    (void)batch;
    (void)dtype;
    (void)stream;
    return false;
#endif
}

void launch_gemm_wmma_f32out(float * out, const float * x, const void * w,
                             uint64_t n_in, uint64_t n_out, uint64_t batch,
                             uint32_t dtype, hipStream_t stream) {
    if (n_in == 0 || n_out == 0 || batch == 0) {
        return;
    }
    const uint64_t row_bytes = yuuka_packed_row_bytes(dtype, n_in);
    if (row_bytes == 0) {
        return;
    }
    const auto * weights = static_cast<const uint8_t *>(w);
    const int64_t m = static_cast<int64_t>(batch);
    const int64_t in = static_cast<int64_t>(n_in);
    const int64_t on = static_cast<int64_t>(n_out);
    switch (dtype) {
        case YUUKA_DTYPE_F32:
            launch_wmma_selected<YUUKA_DTYPE_F32>(out, x, weights, in, on, m,
                                                  row_bytes, stream);
            break;
        case YUUKA_DTYPE_F16:
            launch_wmma_selected<YUUKA_DTYPE_F16>(out, x, weights, in, on, m,
                                                  row_bytes, stream);
            break;
        case YUUKA_DTYPE_BF16:
            launch_wmma_selected<YUUKA_DTYPE_BF16>(out, x, weights, in, on, m,
                                                  row_bytes, stream);
            break;
        case YUUKA_DTYPE_IQ4_NL:
            launch_wmma_selected<YUUKA_DTYPE_IQ4_NL>(out, x, weights, in, on, m,
                                                  row_bytes, stream);
            break;
        case YUUKA_DTYPE_IQ4_XS:
            launch_wmma_selected<YUUKA_DTYPE_IQ4_XS>(out, x, weights, in, on, m,
                                                  row_bytes, stream);
            break;
        case YUUKA_DTYPE_Q4_0:
            launch_wmma_selected<YUUKA_DTYPE_Q4_0>(out, x, weights, in, on, m,
                                                   row_bytes, stream);
            break;
        case YUUKA_DTYPE_Q5_0:
            launch_wmma_selected<YUUKA_DTYPE_Q5_0>(out, x, weights, in, on, m,
                                                   row_bytes, stream);
            break;
        case YUUKA_DTYPE_Q8_0:
            launch_wmma_selected<YUUKA_DTYPE_Q8_0>(out, x, weights, in, on, m,
                                                   row_bytes, stream);
            break;
        case YUUKA_DTYPE_Q4_K:
            launch_wmma_selected<YUUKA_DTYPE_Q4_K>(out, x, weights, in, on, m,
                                                   row_bytes, stream);
            break;
        case YUUKA_DTYPE_Q5_K:
            launch_wmma_selected<YUUKA_DTYPE_Q5_K>(out, x, weights, in, on, m,
                                                   row_bytes, stream);
            break;
        case YUUKA_DTYPE_Q6_K:
            launch_wmma_selected<YUUKA_DTYPE_Q6_K>(out, x, weights, in, on, m,
                                                   row_bytes, stream);
            break;
        default:
            break;
    }
}

void launch_gemm_wmma_swiglu_f32out(float * out, const float * x,
                                    const void * w_gate, const void * w_up,
                                    uint64_t n_in, uint64_t n_out, uint64_t batch,
                                    uint32_t dtype, hipStream_t stream) {
    if (n_in == 0 || n_out == 0 || batch == 0) {
        return;
    }
    const uint64_t row_bytes = yuuka_packed_row_bytes(dtype, n_in);
    if (row_bytes == 0) {
        return;
    }
    const auto * gate = static_cast<const uint8_t *>(w_gate);
    const auto * up = static_cast<const uint8_t *>(w_up);
    const int64_t m = static_cast<int64_t>(batch);
    const int64_t in = static_cast<int64_t>(n_in);
    const int64_t on = static_cast<int64_t>(n_out);
    switch (dtype) {
        case YUUKA_DTYPE_F32:
            launch_wmma_swiglu_selected<YUUKA_DTYPE_F32>(out, x, gate, up, in, on,
                                                         m, row_bytes, stream);
            break;
        case YUUKA_DTYPE_F16:
            launch_wmma_swiglu_selected<YUUKA_DTYPE_F16>(out, x, gate, up, in, on,
                                                         m, row_bytes, stream);
            break;
        case YUUKA_DTYPE_BF16:
            launch_wmma_swiglu_selected<YUUKA_DTYPE_BF16>(out, x, gate, up, in, on,
                                                         m, row_bytes, stream);
            break;
        case YUUKA_DTYPE_IQ4_NL:
            launch_wmma_swiglu_selected<YUUKA_DTYPE_IQ4_NL>(out, x, gate, up, in, on,
                                                         m, row_bytes, stream);
            break;
        case YUUKA_DTYPE_IQ4_XS:
            launch_wmma_swiglu_selected<YUUKA_DTYPE_IQ4_XS>(out, x, gate, up, in, on,
                                                         m, row_bytes, stream);
            break;
        case YUUKA_DTYPE_Q4_0:
            launch_wmma_swiglu_selected<YUUKA_DTYPE_Q4_0>(out, x, gate, up, in, on,
                                                          m, row_bytes, stream);
            break;
        case YUUKA_DTYPE_Q5_0:
            launch_wmma_swiglu_selected<YUUKA_DTYPE_Q5_0>(out, x, gate, up, in, on,
                                                          m, row_bytes, stream);
            break;
        case YUUKA_DTYPE_Q8_0:
            launch_wmma_swiglu_selected<YUUKA_DTYPE_Q8_0>(out, x, gate, up, in, on,
                                                          m, row_bytes, stream);
            break;
        case YUUKA_DTYPE_Q4_K:
            launch_wmma_swiglu_selected<YUUKA_DTYPE_Q4_K>(out, x, gate, up, in, on,
                                                          m, row_bytes, stream);
            break;
        case YUUKA_DTYPE_Q5_K:
            launch_wmma_swiglu_selected<YUUKA_DTYPE_Q5_K>(out, x, gate, up, in, on,
                                                          m, row_bytes, stream);
            break;
        case YUUKA_DTYPE_Q6_K:
            launch_wmma_swiglu_selected<YUUKA_DTYPE_Q6_K>(out, x, gate, up, in, on,
                                                          m, row_bytes, stream);
            break;
        default:
            break;
    }
}

hipError_t launch_hc_up_read_mix_q8(float * out, const float * x, const void * w,
    const float * residual, const float * scales, const float * norm_w,
    uint64_t rank, uint64_t hidden, uint64_t streams, uint64_t rows,
    uint32_t dtype, hipStream_t stream) {
#if defined(YUUKA_DIRECT_FP16_WMMA)
    if (streams != kHcMixStreams || rank == 0 || rank % kHcMixStepK != 0 ||
        hidden == 0 || hidden % 32 != 0 || rows < kHcMixTileM ||
        rows > 65535ull * kHcMixTileM || out == nullptr || x == nullptr || w == nullptr ||
        residual == nullptr || scales == nullptr || norm_w == nullptr) {
        return hipErrorInvalidValue;
    }
    const uint64_t row_bytes = yuuka_packed_row_bytes(dtype, rank);
    if (row_bytes == 0) {
        return hipErrorNotSupported;
    }
    const auto addresses = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) |
                           reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(residual);
    if (addresses % alignof(uint4) != 0) {
        return hipErrorInvalidValue;
    }
    const auto * weights = static_cast<const uint8_t *>(w);
    const dim3 grid(static_cast<unsigned>(hidden / 32),
                    static_cast<unsigned>((rows + kHcMixTileM - 1) / kHcMixTileM));
    switch (dtype) {
        case YUUKA_DTYPE_Q8_0:
            hc_up_read_mix_q8_kernel<YUUKA_DTYPE_Q8_0><<<grid, kThreads, 0, stream>>>(
                out, x, weights, residual, scales, norm_w,
                static_cast<int64_t>(rank), static_cast<int64_t>(hidden),
                static_cast<int64_t>(rows), row_bytes);
            return hipGetLastError();
        case YUUKA_DTYPE_Q6_K:
            hc_up_read_mix_q8_kernel<YUUKA_DTYPE_Q6_K><<<grid, kThreads, 0, stream>>>(
                out, x, weights, residual, scales, norm_w,
                static_cast<int64_t>(rank), static_cast<int64_t>(hidden),
                static_cast<int64_t>(rows), row_bytes);
            return hipGetLastError();
        default:
            return hipErrorNotSupported;
    }
#else
    (void)out;
    (void)x;
    (void)w;
    (void)residual;
    (void)scales;
    (void)norm_w;
    (void)rank;
    (void)hidden;
    (void)streams;
    (void)rows;
    (void)dtype;
    (void)stream;
    return hipErrorNotSupported;
#endif
}

} // namespace yuuka
