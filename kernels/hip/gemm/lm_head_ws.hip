#include "../common.cuh"
#include "../quant.cuh"
#include "../yuuka_kernels.h"

// Multi-row streaming GEMV with a wide row tile for the qwen4exp prefill graph.
//
// The streaming LM head (lm_head.hip) gives one wave four output channels and a
// 16-row tile, so a chunk of R rows decodes every packed weight value
// ceil(R/16) times. This kernel keeps that mapping and staging but widens the
// tile to 32 rows: a wave decodes a K step of its four channels once and reuses
// it across 32 activation rows, which halves the decode work of a long chunk.
//
// A one-channel-per-wave form that staged the decoded span in shared memory and
// reused it across eight 16-row groups was measured first and rejected: on
// gfx1151 it runs at 0.30x-0.66x the row-blocked route at 2048 -> 8192 for
// Q8_0, Q4_K and BF16, because it quadruples the activation traffic per weight
// byte and drops the shared-memory activation tile. The 32-row tile keeps both
// and measures 0.0156 ms per row against 0.0182 for the 16-row tile on Q8_0 and
// 0.0119 against 0.0183 on Q4_K.
//
// The equality with the 16-row streaming tile is bitwise, not approximate. For
// every (channel, row) pair a lane owns the same four consecutive k values of
// each 128-value half, accumulates them in ascending k with the same fmaf chain,
// and the epilogue is the same warp_reduce_sum tree over the same 32 lane
// partials. A submission of R rows therefore produces exactly the bytes that
// ceil(R/16) submissions of the 16-row streaming form produce for the same row
// slices; only the number of decodes differs.

namespace {

constexpr int kWarpsPerBlock = 8;
constexpr int kChansPerWarp = 4;
constexpr int kThreads = 32 * kWarpsPerBlock;
constexpr int kStepK = 256;  // values staged per step, one Q4_K/Q5_K/Q6_K block
constexpr int kTileRows = 32;
constexpr int kMaxRows = 512;

template <uint32_t DType, int MaxRows, int kChans>
__global__ void lm_head_ws_kernel(float * out, const float * x, const uint8_t * w,
                                  int64_t n_in, int64_t n_out, int64_t rows,
                                  int64_t row_bytes) {
    extern __shared__ __align__(16) float xs[];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t ch0 =
        (static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp) * kChans;
    // A warp whose channels are all past the output width must still reach the
    // barriers that stage the activation tile, so it skips its own work
    // instead of returning.
    const bool active = ch0 < n_out;
    const int j0 = 4 * lane;
    const int64_t steps = (n_in + kStepK - 1) / kStepK;
    // The complete tile can stage four contiguous activations per lane instead
    // of issuing one scalar load per lane for each row.
    constexpr bool kKQuant = DType == YUUKA_DTYPE_Q4_K || DType == YUUKA_DTYPE_Q5_K ||
                             DType == YUUKA_DTYPE_Q6_K;
    const bool vector_stage = kKQuant && rows == MaxRows &&
                              reinterpret_cast<uintptr_t>(x) % alignof(float4) == 0;
    // An inactive wave keeps a valid pointer so the guarded decode below never
    // forms one past the weight buffer.
    const uint8_t * base = active ? w + ch0 * row_bytes : w;

    float acc[kChans][MaxRows];
    #pragma unroll
    for (int c = 0; c < kChans; ++c) {
        #pragma unroll
        for (int m = 0; m < MaxRows; ++m) {
            acc[c][m] = 0.0f;
        }
    }

    for (int64_t step = 0; step < steps; ++step) {
        if (vector_stage) {
            constexpr int kVectorsPerRow = kStepK / 4;
            auto * tile = reinterpret_cast<float4 *>(xs);
            for (int idx = threadIdx.x; idx < MaxRows * kVectorsPerRow; idx += kThreads) {
                const int m = idx / kVectorsPerRow;
                const int k = (idx % kVectorsPerRow) * 4;
                const float * src = x + m * n_in + step * kStepK + k;
                tile[idx] = *reinterpret_cast<const float4 *>(src);
            }
        } else {
            for (int64_t m = 0; m < rows; ++m) {
                const float * src = x + m * n_in + step * kStepK;
                for (int idx = static_cast<int>(threadIdx.x); idx < kStepK;
                     idx += kThreads) {
                    xs[m * kStepK + idx] = step * kStepK + idx < n_in ? src[idx] : 0.0f;
                }
            }
        }
        __syncthreads();
        // Each step is a whole number of 128-value halves: a lane covers four
        // consecutive values in each, which is the layout decode_span4 expects.
        #pragma unroll
        for (int half = 0; half < kStepK / 128; ++half) {
            const int base_j = half * 128 + j0;
            if (step * kStepK + base_j >= n_in) {
                continue;
            }
            if (active) {
                float wv[kChans][4];
                #pragma unroll
                for (int c = 0; c < kChans; ++c) {
                    if (ch0 + c >= n_out) {
                        break;
                    }
                    decode_span4<DType>(base + c * row_bytes,
                                        step * kStepK + base_j, wv[c]);
                }
                #pragma unroll
                for (int m = 0; m < MaxRows; ++m) {
                    if (m >= rows) {
                        continue;
                    }
                    const float4 xv = *reinterpret_cast<const float4 *>(
                        xs + m * kStepK + base_j);
                    #pragma unroll
                    for (int c = 0; c < kChans; ++c) {
                        if (ch0 + c >= n_out) {
                            break;
                        }
                        acc[c][m] = fmaf(wv[c][0], xv.x, acc[c][m]);
                        acc[c][m] = fmaf(wv[c][1], xv.y, acc[c][m]);
                        acc[c][m] = fmaf(wv[c][2], xv.z, acc[c][m]);
                        acc[c][m] = fmaf(wv[c][3], xv.w, acc[c][m]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!active) {
        return;
    }
    #pragma unroll
    for (int c = 0; c < kChans; ++c) {
        if (ch0 + c >= n_out) {
            break;
        }
        #pragma unroll
        for (int m = 0; m < MaxRows; ++m) {
            if (m >= rows) {
                continue;
            }
            const float total = warp_reduce_sum(acc[c][m]);
            if (lane == 0) {
                out[m * n_out + ch0 + c] = total;
            }
        }
    }
}

template <uint32_t DType>
void launch_lm_head_ws_tile(float * out, const float * x, const uint8_t * w,
                            int64_t n_in, int64_t n_out, int64_t rows,
                            int64_t row_bytes, hipStream_t stream) {
    const size_t shared = static_cast<size_t>(rows) * kStepK * sizeof(float);
    const unsigned blocks = static_cast<unsigned>(
        (n_out + kWarpsPerBlock * kChansPerWarp - 1) / (kWarpsPerBlock * kChansPerWarp));
    lm_head_ws_kernel<DType, kTileRows, kChansPerWarp><<<blocks, kThreads, shared, stream>>>(
        out, x, w, n_in, n_out, rows, row_bytes);
}

// launch_lm_head_ws_rows walks the submission in 32-row tiles on one stream, so
// one plan operation covers a whole prefill chunk.
template <uint32_t DType>
void launch_lm_head_ws_rows(float * out, const float * x, const uint8_t * w,
                            int64_t n_in, int64_t n_out, int64_t rows,
                            int64_t row_bytes, hipStream_t stream) {
    for (int64_t first = 0; first < rows; first += kTileRows) {
        const int64_t take = rows - first < kTileRows ? rows - first : kTileRows;
        launch_lm_head_ws_tile<DType>(out + first * n_out, x + first * n_in, w, n_in,
                                      n_out, take, row_bytes, stream);
    }
}

void dispatch_lm_head_ws(float * out, const float * x, const uint8_t * w,
                         int64_t n_in, int64_t n_out, int64_t rows,
                         int64_t row_bytes, uint32_t dtype, hipStream_t stream) {
    switch (dtype) {
        case YUUKA_DTYPE_F32:
            launch_lm_head_ws_rows<YUUKA_DTYPE_F32>(out, x, w, n_in, n_out, rows,
                                                    row_bytes, stream);
            break;
        case YUUKA_DTYPE_F16:
            launch_lm_head_ws_rows<YUUKA_DTYPE_F16>(out, x, w, n_in, n_out, rows,
                                                    row_bytes, stream);
            break;
        case YUUKA_DTYPE_BF16:
            launch_lm_head_ws_rows<YUUKA_DTYPE_BF16>(out, x, w, n_in, n_out, rows,
                                                     row_bytes, stream);
            break;
        case YUUKA_DTYPE_IQ4_NL:
            launch_lm_head_ws_rows<YUUKA_DTYPE_IQ4_NL>(out, x, w, n_in, n_out, rows,
                                                       row_bytes, stream);
            break;
        case YUUKA_DTYPE_IQ4_XS:
            launch_lm_head_ws_rows<YUUKA_DTYPE_IQ4_XS>(out, x, w, n_in, n_out, rows,
                                                       row_bytes, stream);
            break;
        case YUUKA_DTYPE_Q4_0:
            launch_lm_head_ws_rows<YUUKA_DTYPE_Q4_0>(out, x, w, n_in, n_out, rows,
                                                     row_bytes, stream);
            break;
        case YUUKA_DTYPE_Q5_0:
            launch_lm_head_ws_rows<YUUKA_DTYPE_Q5_0>(out, x, w, n_in, n_out, rows,
                                                     row_bytes, stream);
            break;
        case YUUKA_DTYPE_Q8_0:
            launch_lm_head_ws_rows<YUUKA_DTYPE_Q8_0>(out, x, w, n_in, n_out, rows,
                                                     row_bytes, stream);
            break;
        case YUUKA_DTYPE_Q4_K:
            launch_lm_head_ws_rows<YUUKA_DTYPE_Q4_K>(out, x, w, n_in, n_out, rows,
                                                     row_bytes, stream);
            break;
        case YUUKA_DTYPE_Q5_K:
            launch_lm_head_ws_rows<YUUKA_DTYPE_Q5_K>(out, x, w, n_in, n_out, rows,
                                                     row_bytes, stream);
            break;
        case YUUKA_DTYPE_Q6_K:
            launch_lm_head_ws_rows<YUUKA_DTYPE_Q6_K>(out, x, w, n_in, n_out, rows,
                                                     row_bytes, stream);
            break;
        default:
            break;
    }
}

} // namespace

namespace yuuka {

void launch_lm_head_ws_f32out(float * out, const float * x, const void * w,
                               uint64_t n_in, uint64_t n_out, uint64_t rows,
                               uint32_t dtype, hipStream_t stream) {
    if (n_in == 0 || n_out == 0 || rows == 0 || rows > kMaxRows ||
        n_in % (dtype == YUUKA_DTYPE_BF16 || dtype == YUUKA_DTYPE_IQ4_NL ? 32 : 256) != 0) {
        return;
    }
    const uint64_t row_bytes = yuuka_packed_row_bytes(dtype, n_in);
    if (row_bytes == 0) {
        return;
    }
    dispatch_lm_head_ws(out, x, static_cast<const uint8_t *>(w),
                        static_cast<int64_t>(n_in), static_cast<int64_t>(n_out),
                        static_cast<int64_t>(rows), static_cast<int64_t>(row_bytes),
                        dtype, stream);
}

} // namespace yuuka
