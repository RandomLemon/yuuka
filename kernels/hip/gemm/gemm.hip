#include "../yuuka_kernels.h"
#include "../common.cuh"

#include <cstdlib>

namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float load_f16(const void * ptr) {
    return __half2float(*reinterpret_cast<const __half *>(ptr));
}

// One thread computes one output column for one batch row. This is a
// correctness baseline, not the Phase 3 tiled GEMM.
__global__ void gemm_f32_kernel(float * out, const float * x, const float * w,
                                int64_t n_in, int64_t n_out, int64_t batch) {
    const int64_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t row = blockIdx.y;
    if (col >= n_out || row >= batch) {
        return;
    }
    const float * x_row = x + row * n_in;
    const float * w_row = w + col * n_in;
    float sum = 0.0f;
    for (int64_t i = 0; i < n_in; ++i) {
        sum += x_row[i] * w_row[i];
    }
    out[row * n_out + col] = sum;
}

// gemm_f32_router_tile_kernel is the measured 2048x256 MoE router cell.
// One block covers 64 tokens by 64 output channels with a 16x16 thread grid;
// each thread accumulates a 4x4 output tile. Both operands are staged in LDS
// 32 K values at a time, and every output keeps the scalar kernel's single
// FP32 accumulator in strictly ascending K order. The padded row stride keeps
// the two lane groups of a warp on different banks.
constexpr int kRouterRows = 64;
constexpr int kRouterCols = 64;
constexpr int kRouterStep = 32;
constexpr int kRouterStride = kRouterStep + 1;
// The router tile serves one prefill submission, including a final partial
// 64-row block; the largest submission is the planner's maxPrefillChunk of
// 16384 rows. The legacy A/B tile keeps its own 4096-row validation bound in
// the plan bridge.
constexpr int kRouterMaxRows = 16384;

template <bool RowFirst>
__global__ void gemm_f32_router_tile_kernel(float * out, const float * x,
                                            const float * w, int batch) {
    __shared__ float xs[kRouterRows * kRouterStride];
    __shared__ float ws[kRouterCols * kRouterStride];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    // RowFirst runs the row blocks of one channel block back to back so the
    // cold 2 MiB weight matrix is reused while it is resident.
    const int row0 = (RowFirst ? blockIdx.x : blockIdx.y) * kRouterRows;
    const int col0 = (RowFirst ? blockIdx.y : blockIdx.x) * kRouterCols;
    const int tid = ty * 16 + tx;
    float sum[4][4] = {};
    for (int k0 = 0; k0 < 2048; k0 += kRouterStep) {
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int index = tid * 4 + part * 1024;
            const int row = index / kRouterStep;
            const int kk = index % kRouterStep;
            // A partial final block zeroes the padded rows so their outputs
            // stay finite and are not stored.
            if (row0 + row < batch) {
                *reinterpret_cast<float4 *>(xs + row * kRouterStride + kk) =
                    *reinterpret_cast<const float4 *>(
                        x + int64_t(row0 + row) * 2048 + k0 + kk);
            } else {
                *reinterpret_cast<float4 *>(xs + row * kRouterStride + kk) =
                    make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            *reinterpret_cast<float4 *>(ws + row * kRouterStride + kk) =
                *reinterpret_cast<const float4 *>(
                    w + int64_t(col0 + row) * 2048 + k0 + kk);
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < kRouterStep; ++kk) {
            float xv[4];
            float wv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                xv[i] = xs[(ty + 16 * i) * kRouterStride + kk];
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                wv[j] = ws[(tx + 16 * j) * kRouterStride + kk];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sum[i][j] += xv[i] * wv[j];
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (row0 + ty + 16 * i >= batch) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[int64_t(row0 + ty + 16 * i) * 256 + col0 + tx + 16 * j] =
                sum[i][j];
        }
    }
}

// gemm_f32_router_wide_kernel is the wide FP32 MoE router tile selected for
// submissions of at least 256 rows. One block covers 104 tokens by all 256
// output channels with a 32x13 thread grid; each thread accumulates an 8x8
// output tile. Both operands are staged in LDS 32 K values at a time in a
// padded layout, and the next K stage is loaded into registers before the
// current stage's compute loop so global fetch overlaps the FMAs. Every output
// keeps the scalar kernel's single FP32 accumulator in strictly ascending K
// order. The weight tile loads five 52-row groups, and the last four padded
// rows are never read by the compute stage.
constexpr int kRouterWideRows = 104;
constexpr int kRouterWideCols = 256;
constexpr int kRouterWideThreadY = 13;
constexpr int kRouterWideStep = 32;
constexpr int kRouterWideStride = kRouterWideStep + 1;
constexpr int kRouterWideLoadRows = 52;
constexpr int kRouterWideWeightParts = 5;
constexpr int kRouterWideWeightRows = kRouterWideLoadRows * kRouterWideWeightParts;
constexpr int kRouterWideMinRows = 256;

__global__ void gemm_f32_router_wide_kernel(float * out, const float * x,
                                            const float * w, int batch) {
    __shared__ float xs[kRouterWideRows * kRouterWideStride];
    __shared__ float ws[kRouterWideWeightRows * kRouterWideStride];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 32 + tx;
    const int row0 = blockIdx.x * kRouterWideRows;
    const int load_row = tid / 8;
    const int kk = (tid % 8) * 4;
    float sum[8][8] = {};
    const auto load_step = [&](int k0, float4 (& gx)[2], float4 (& gw)[5]) {
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int row = part * kRouterWideLoadRows + load_row;
            const int safe_row = row0 + row < batch ? row0 + row : batch - 1;
            gx[part] = *reinterpret_cast<const float4 *>(
                x + int64_t(safe_row) * 2048 + k0 + kk);
        }
        #pragma unroll
        for (int part = 0; part < kRouterWideWeightParts; ++part) {
            const int row = part * kRouterWideLoadRows + load_row;
            const int col = row < kRouterWideCols ? row : kRouterWideCols - 1;
            gw[part] = *reinterpret_cast<const float4 *>(
                w + int64_t(col) * 2048 + k0 + kk);
        }
    };
    const auto store_step = [&](const float4 (& gx)[2], const float4 (& gw)[5]) {
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int row = part * kRouterWideLoadRows + load_row;
            float * xd = xs + row * kRouterWideStride + kk;
            xd[0] = gx[part].x;
            xd[1] = gx[part].y;
            xd[2] = gx[part].z;
            xd[3] = gx[part].w;
        }
        #pragma unroll
        for (int part = 0; part < kRouterWideWeightParts; ++part) {
            const int row = part * kRouterWideLoadRows + load_row;
            float * wd = ws + row * kRouterWideStride + kk;
            wd[0] = gw[part].x;
            wd[1] = gw[part].y;
            wd[2] = gw[part].z;
            wd[3] = gw[part].w;
        }
    };
    float4 gx[2], gw[5];
    load_step(0, gx, gw);
    store_step(gx, gw);
    __syncthreads();
    for (int k0 = 0; k0 < 2048; k0 += kRouterWideStep) {
        const int next_k = k0 + kRouterWideStep < 2048 ? k0 + kRouterWideStep : k0;
        float4 ngx[2], ngw[5];
        load_step(next_k, ngx, ngw);
        #pragma unroll 1
        for (int step = 0; step < kRouterWideStep; ++step) {
            float xv[8];
            float wv[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                xv[i] = xs[(ty + kRouterWideThreadY * i) * kRouterWideStride + step];
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                wv[j] = ws[(tx + 32 * j) * kRouterWideStride + step];
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sum[i][j] += xv[i] * wv[j];
                }
            }
        }
        __syncthreads();
        store_step(ngx, ngw);
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = row0 + ty + kRouterWideThreadY * i;
        if (row >= batch) continue;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            out[int64_t(row) * 256 + tx + 32 * j] = sum[i][j];
        }
    }
}

__device__ __forceinline__ float expand_bf16(uint16_t bits) {
    return __uint_as_float(uint32_t(bits) << 16);
}

// For four output channels, sharing each activation across the whole output
// avoids four waves loading the same long row.
__global__ void gemm_bf16_four_channels_kernel(float * __restrict__ out,
                                               const float4 * __restrict__ x,
                                               const uint2 * __restrict__ w,
                                               int64_t vectors) {
    const int lane = threadIdx.x % 32;
    const int64_t row = int64_t(blockIdx.x) * 8 + 2 * (threadIdx.x / 32);
    float sum[2][4] = {};
    for (int64_t k = lane; k < vectors; k += 32) {
        const float4 act[2] = {x[row * vectors + k], x[(row + 1) * vectors + k]};
        #pragma unroll
        for (int col = 0; col < 4; ++col) {
            const uint2 bits = w[col * vectors + k];
            const float w0 = expand_bf16(uint16_t(bits.x));
            const float w1 = expand_bf16(uint16_t(bits.x >> 16));
            const float w2 = expand_bf16(uint16_t(bits.y));
            const float w3 = expand_bf16(uint16_t(bits.y >> 16));
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                sum[r][col] = fmaf(act[r].x, w0, sum[r][col]);
                sum[r][col] = fmaf(act[r].y, w1, sum[r][col]);
                sum[r][col] = fmaf(act[r].z, w2, sum[r][col]);
                sum[r][col] = fmaf(act[r].w, w3, sum[r][col]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        #pragma unroll
        for (int col = 0; col < 4; ++col) {
            const float value = warp_reduce_sum(sum[r][col]);
            if (lane == 0) out[(row + r) * 4 + col] = value;
        }
    }
}

// A wave owns one output channel and reuses its weight vector across eight rows.
constexpr int kNarrowRows = 8;

__global__ void gemm_bf16_narrow_kernel(float * out, const float4 * x,
                                        const uint2 * weights, int64_t vectors,
                                        int64_t channels, int64_t rows) {
    const int64_t first = int64_t(blockIdx.x) * kNarrowRows;
    const int64_t col = int64_t(blockIdx.y) * blockDim.y + threadIdx.y;
    if (col >= channels) return;
    float sum[kNarrowRows] = {};
    for (int64_t k = threadIdx.x; k < vectors; k += 32) {
        const uint2 bits = weights[col * vectors + k];
        const float w0 = expand_bf16(uint16_t(bits.x));
        const float w1 = expand_bf16(uint16_t(bits.x >> 16));
        const float w2 = expand_bf16(uint16_t(bits.y));
        const float w3 = expand_bf16(uint16_t(bits.y >> 16));
        #pragma unroll
        for (int r = 0; r < kNarrowRows; ++r) {
            if (first + r < rows) {
                const float4 v = x[(first + r) * vectors + k];
                sum[r] = fmaf(v.x, w0, sum[r]);
                sum[r] = fmaf(v.y, w1, sum[r]);
                sum[r] = fmaf(v.z, w2, sum[r]);
                sum[r] = fmaf(v.w, w3, sum[r]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < kNarrowRows; ++r) {
        const float value = warp_reduce_sum(sum[r]);
        if (threadIdx.x == 0 && first + r < rows) out[(first + r) * channels + col] = value;
    }
}

constexpr int kNarrow4Rows = 4;
constexpr int kNarrow4Waves = 4;

// Reuse each activation across a four-channel group. Each output keeps the
// same consecutive FMA updates and wave reduction as the one-channel path.
__global__ void gemm_bf16_narrow_4ch_kernel(float * out, const float4 * x,
                                            const uint2 * weights, int64_t vectors,
                                            int64_t channels, int64_t rows) {
    const int64_t first = int64_t(blockIdx.x) * kNarrow4Rows;
    const int64_t col = (int64_t(blockIdx.y) * kNarrow4Waves + threadIdx.y) * 4;
    if (col >= channels) return;
    float sum[kNarrow4Rows][4]{};
    for (int64_t k = threadIdx.x; k < vectors; k += 32) {
        float4 act[kNarrow4Rows]{};
        #pragma unroll
        for (int r = 0; r < kNarrow4Rows; ++r) {
            if (first + r < rows) act[r] = x[(first + r) * vectors + k];
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint2 bits = weights[(col + c) * vectors + k];
            const float w0 = expand_bf16(uint16_t(bits.x));
            const float w1 = expand_bf16(uint16_t(bits.x >> 16));
            const float w2 = expand_bf16(uint16_t(bits.y));
            const float w3 = expand_bf16(uint16_t(bits.y >> 16));
            #pragma unroll
            for (int r = 0; r < kNarrow4Rows; ++r) {
                sum[r][c] = fmaf(act[r].x, w0, sum[r][c]);
                sum[r][c] = fmaf(act[r].y, w1, sum[r][c]);
                sum[r][c] = fmaf(act[r].z, w2, sum[r][c]);
                sum[r][c] = fmaf(act[r].w, w3, sum[r][c]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < kNarrow4Rows; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float value = warp_reduce_sum(sum[r][c]);
            if (threadIdx.x == 0 && first + r < rows) out[(first + r) * channels + col + c] = value;
        }
    }
}

// Each channel accumulates FP32 activations and BF16 weights in ascending K
// order. Only the aligned path uses vector loads from global memory.
template <bool Aligned>
__global__ void gemm_bf16_router_tile_kernel(float * out, const float * x,
                                            const uint8_t * w, int64_t n_in,
                                            int64_t n_out, int64_t batch) {
    __shared__ float xs[kRouterRows * kRouterStride];
    __shared__ float ws[kRouterCols * kRouterStride];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int64_t row0 = int64_t(blockIdx.y) * kRouterRows;
    const int64_t col0 = int64_t(blockIdx.x) * kRouterCols;
    float sum[4][4] = {};
    for (int64_t k0 = 0; k0 < n_in; k0 += kRouterStep) {
        if constexpr (Aligned) {
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                const int index = tid * 4 + part * 1024;
                const int row = index / kRouterStep;
                const int kk = index % kRouterStep;
                const float4 xv = *reinterpret_cast<const float4 *>(
                    x + (row0 + row) * n_in + k0 + kk);
                const uint2 wv = *reinterpret_cast<const uint2 *>(
                    w + 2 * ((col0 + row) * n_in + k0 + kk));
                // Padded LDS rows are not uniformly aligned for vector stores.
                float * ax = xs + row * kRouterStride + kk;
                float * bw = ws + row * kRouterStride + kk;
                ax[0] = xv.x;
                ax[1] = xv.y;
                ax[2] = xv.z;
                ax[3] = xv.w;
                bw[0] = expand_bf16(uint16_t(wv.x));
                bw[1] = expand_bf16(uint16_t(wv.x >> 16));
                bw[2] = expand_bf16(uint16_t(wv.y));
                bw[3] = expand_bf16(uint16_t(wv.y >> 16));
            }
        } else {
            #pragma unroll
            for (int part = 0; part < 8; ++part) {
                const int index = tid + part * kThreads;
                const int row = index / kRouterStep;
                const int kk = index % kRouterStep;
                const int64_t k = k0 + kk;
                const int lds = row * kRouterStride + kk;
                xs[lds] = row0 + row < batch && k < n_in
                    ? x[(row0 + row) * n_in + k] : 0.0f;
                ws[lds] = col0 + row < n_out && k < n_in
                    ? load_bf16_device(w + 2 * ((col0 + row) * n_in + k)) : 0.0f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < kRouterStep; ++kk) {
            float xv[4], wv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                xv[i] = xs[(ty + 16 * i) * kRouterStride + kk];
                wv[i] = ws[(tx + 16 * i) * kRouterStride + kk];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sum[i][j] = fmaf(xv[i], wv[j], sum[i][j]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t row = row0 + ty + 16 * i;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t col = col0 + tx + 16 * j;
            if (Aligned || (row < batch && col < n_out)) {
                out[row * n_out + col] = sum[i][j];
            }
        }
    }
}

__global__ void gemm_f16_kernel(float * out, const float * x, const void * w,
                                int64_t n_in, int64_t n_out, int64_t batch) {
    const int64_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t row = blockIdx.y;
    if (col >= n_out || row >= batch) {
        return;
    }
    const float * x_row = x + row * n_in;
    const uint8_t * w_row = static_cast<const uint8_t *>(w) + col * n_in * 2;
    float sum = 0.0f;
    for (int64_t i = 0; i < n_in; ++i) {
        sum += x_row[i] * load_f16(w_row + i * 2);
    }
    out[row * n_out + col] = sum;
}

} // namespace

namespace yuuka {

void launch_gemm_f32(float * out, const float * x, const float * w,
                     uint64_t n_in, uint64_t n_out, uint64_t batch,
                     uint32_t flags, uint32_t order_mode, hipStream_t stream) {
    // The router projection is the only measured cell. Submissions up to the
    // prefill row cap use the wide 104x256 tile from 256 rows upward and the
    // 64x64 tile below it; both include a partial final row block and keep one
    // ascending-K FP32 accumulator per output. Compact and unmeasured shapes
    // keep the scalar contract. YUUKA_OP_FLAG_F32_ROUTER_LEGACY restores the
    // 64x64 tile for the whole range for A/B measurement.
    if (n_in == 2048 && n_out == 256 && batch > 0 && batch <= kRouterMaxRows &&
        reinterpret_cast<uintptr_t>(x) % alignof(float4) == 0 &&
        reinterpret_cast<uintptr_t>(w) % alignof(float4) == 0) {
        const bool legacy = (flags & YUUKA_OP_FLAG_F32_ROUTER_LEGACY) != 0;
        if (!legacy && batch >= kRouterWideMinRows) {
            const unsigned row_blocks = static_cast<unsigned>(
                (batch + kRouterWideRows - 1) / kRouterWideRows);
            gemm_f32_router_wide_kernel<<<dim3(row_blocks), dim3(32, kRouterWideThreadY),
                                          0, stream>>>(out, x, w, static_cast<int>(batch));
            return;
        }
        // The grid order picks the operand kept resident. Up to the 512-row
        // chunk the 2 MiB weight matrix is the cold operand, so the row blocks
        // of one channel block run back to back; above it the 4-16 MiB
        // activation is, so the channel blocks of one row block run together.
        // order_mode is the plan-supplied A/B choice: 0 = measured row/column
        // cutoff at 512 rows, 1 = row-major grid, 2 = column-major grid.
        const bool row_first = order_mode == 1 ? true : (order_mode == 2 ? false : batch <= 512);
        const unsigned row_blocks = static_cast<unsigned>((batch + kRouterRows - 1) / kRouterRows);
        const dim3 block(16, 16);
        if (row_first) {
            gemm_f32_router_tile_kernel<true><<<dim3(row_blocks, 4), block, 0, stream>>>(
                out, x, w, static_cast<int>(batch));
        } else {
            gemm_f32_router_tile_kernel<false><<<dim3(4, row_blocks), block, 0, stream>>>(
                out, x, w, static_cast<int>(batch));
        }
        return;
    }
    const dim3 grid(static_cast<unsigned>((n_out + kThreads - 1) / kThreads),
                    static_cast<unsigned>(batch));
    gemm_f32_kernel<<<grid, kThreads, 0, stream>>>(
        out, x, w, static_cast<int64_t>(n_in), static_cast<int64_t>(n_out),
        static_cast<int64_t>(batch));
}

void launch_gemm_f16(float * out, const float * x, const void * w,
                     uint64_t n_in, uint64_t n_out, uint64_t batch,
                     hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>((n_out + kThreads - 1) / kThreads),
                    static_cast<unsigned>(batch));
    gemm_f16_kernel<<<grid, kThreads, 0, stream>>>(
        out, x, w, static_cast<int64_t>(n_in), static_cast<int64_t>(n_out),
        static_cast<int64_t>(batch));
}

void launch_gemm_bf16(float * out, const float * x, const void * w,
                      uint64_t n_in, uint64_t n_out, uint64_t batch,
                      hipStream_t stream) {
    const bool vector_aligned = reinterpret_cast<uintptr_t>(x) % alignof(float4) == 0 &&
                                reinterpret_cast<uintptr_t>(w) % alignof(uint2) == 0;
    if (n_out < kRouterCols && n_in % 4 == 0 && vector_aligned) {
        if (n_out == 4 && batch >= 128 && batch % 8 == 0) {
            gemm_bf16_four_channels_kernel<<<batch / 8, 128, 0, stream>>>(
                out, reinterpret_cast<const float4 *>(x), reinterpret_cast<const uint2 *>(w), n_in / 4);
            return;
        }
        if (n_out > 4 && n_out % 4 == 0) {
            constexpr int channels_per_block = kNarrow4Waves * 4;
            const dim3 grid((batch + kNarrow4Rows - 1) / kNarrow4Rows,
                            (n_out + channels_per_block - 1) / channels_per_block);
            gemm_bf16_narrow_4ch_kernel<<<grid, dim3(32, kNarrow4Waves), 0, stream>>>(
                out, reinterpret_cast<const float4 *>(x), static_cast<const uint2 *>(w),
                n_in / 4, n_out, batch);
            return;
        }
        const unsigned waves = n_out <= 4 ? 4 : 8;
        const dim3 grid((batch + kNarrowRows - 1) / kNarrowRows, (n_out + waves - 1) / waves);
        gemm_bf16_narrow_kernel<<<grid, dim3(32, waves), 0, stream>>>(
            out, reinterpret_cast<const float4 *>(x), static_cast<const uint2 *>(w),
            n_in / 4, n_out, batch);
        return;
    }
    const dim3 grid(static_cast<unsigned>((n_out + kRouterCols - 1) / kRouterCols),
                    static_cast<unsigned>((batch + kRouterRows - 1) / kRouterRows));
    const dim3 block(16, 16);
    const auto * packed = static_cast<const uint8_t *>(w);
    if (n_in % kRouterStep == 0 && n_out % kRouterCols == 0 && batch % kRouterRows == 0 &&
        vector_aligned) {
        gemm_bf16_router_tile_kernel<true><<<grid, block, 0, stream>>>(
            out, x, packed, n_in, n_out, batch);
    } else {
        gemm_bf16_router_tile_kernel<false><<<grid, block, 0, stream>>>(
            out, x, packed, n_in, n_out, batch);
    }
}

} // namespace yuuka
