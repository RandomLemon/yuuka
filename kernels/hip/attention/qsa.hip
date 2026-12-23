#include "../kv.cuh"
#include "../yuuka_kernels.h"

#include <algorithm>
#include <rocwmma/rocwmma.hpp>

namespace {

constexpr int kThreads = 256;
constexpr int kWave = 32;
constexpr int kWavesPerBlock = kThreads / kWave;
constexpr int kHeadTile = 256;
// kKeyTile is the number of keys staged in LDS per round of the scalar
// attention route. The per-key online-softmax order does not depend on the
// tile width, so this is a staging parameter only. Sixteen keys hold 32 KiB
// for the K and V tiles and cut the barrier count fourfold against four keys.
constexpr int kKeyTile = 16;
constexpr int kHeadsPerBlock = 12;
// Head groups the sparse WMMA path serves: the 12:1 Qwen3.5 QSA shape and the
// 8:1 Qwen4 shape.
constexpr int kSparseHeads8 = 8;

using yuuka::QSAWindow;

__device__ int64_t start_position(QSAWindow window) {
    const uint32_t position = window.dynamic == nullptr
        ? window.position : static_cast<uint32_t>(window.dynamic[1]);
    return int64_t(position) + window.displacement;
}

__device__ int64_t paged_row(const int32_t * table, int logical, int page_width) {
    return int64_t(table[logical / page_width]) * page_width + logical % page_width;
}

__device__ float block_mean(const float * raw, const float * tail, int dim, int d,
                             int first, int start, int ratio) {
    float sum = 0.0f;
    for (int t = 0; t < ratio; ++t) {
        const int p = first + t;
        sum += p < start ? tail[int64_t(t) * dim + d] : raw[int64_t(p - start) * dim + d];
    }
    return sum * (1.0f / ratio);
}

__global__ void indexer_write(const float * raw, const float * weight, float * tail,
                               void * pool, const int32_t * table, int dim, int rot,
                               float eps, float rope_base, QSAWindow window) {
    const int64_t start64 = start_position(window);
    if (start64 + window.rows > window.capacity) return;
    const int start = int(start64);
    const int end = start + window.rows;
    const int block = start / window.ratio + int(blockIdx.x);
    if (block >= end / window.ratio) {
        // One-token graph replay can fill or complete a block with one launch.
        if (window.rows == 1) {
            float * dst = tail + int64_t(start % window.ratio) * dim;
            for (int d = threadIdx.x; d < dim; d += blockDim.x) dst[d] = raw[d];
        }
        return;
    }
    const int first = block * window.ratio;
    const int64_t row = paged_row(table, block, window.block_size / window.ratio);
    __shared__ float scratch[kThreads];
    float sq = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float mean = block_mean(raw, tail, dim, d, first, start, window.ratio);
        sq += mean * mean;
    }
    const float inv = rsqrtf(block_reduce_sum<kThreads>(sq, scratch) / dim + eps);
    // One lane rotates both halves of its coordinate pair; each coordinate is
    // normalized once, and the rotation uses the block's first token position.
    const int half = rot / 2;
    for (int d = threadIdx.x; d < half; d += blockDim.x) {
        const float a = block_mean(raw, tail, dim, d, first, start, window.ratio) * inv * weight[d];
        const float b = block_mean(raw, tail, dim, d + half, first, start, window.ratio) *
                        inv * weight[d + half];
        const float theta = first * powf(rope_base, -2.0f * d / rot);
        float sin_theta, cos_theta;
        sincosf(theta, &sin_theta, &cos_theta);
        kv_store(pool, window.dtype, row, d, dim, a * cos_theta - b * sin_theta);
        kv_store(pool, window.dtype, row, d + half, dim, a * sin_theta + b * cos_theta);
    }
    for (int d = rot + int(threadIdx.x); d < dim; d += blockDim.x) {
        const float value = block_mean(raw, tail, dim, d, first, start, window.ratio) * inv * weight[d];
        kv_store(pool, window.dtype, row, d, dim, value);
    }
}

__global__ void indexer_tail(const float * raw, float * tail, int dim, QSAWindow window) {
    const int start = int(start_position(window));
    const int end = start + window.rows;
    const int first = max(start, end - end % window.ratio);
    const int64_t count = int64_t(end - first) * dim;
    for (int64_t i = threadIdx.x; i < count; i += blockDim.x) {
        const int p = first + int(i / dim);
        const int d = int(i % dim);
        tail[int64_t(p % window.ratio) * dim + d] = raw[int64_t(p - start) * dim + d];
    }
}

__global__ void indexer_scores(const float * queries, const void * pool, const int32_t * table,
                                float * scores, int heads, int dim, int budget,
                                int first_row, QSAWindow window) {
    const int64_t position = start_position(window) + first_row + blockIdx.y;
    if (position >= window.capacity) return;
    const int full = int((position + 1) / window.ratio);
    if (full <= budget) return;
    const int row = first_row + int(blockIdx.y);
    queries += int64_t(row) * heads * dim;
    scores += int64_t(blockIdx.y) * (window.capacity / window.ratio);
    const int blocks_per_page = window.block_size / window.ratio;
    // A thread owns one candidate. Preserve the reference's FP32 dot order so
    // cancellation cannot change the threshold or break an equal-score tie.
    for (int64_t b = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         b < full; b += int64_t(gridDim.x) * blockDim.x) {
        const int64_t key = paged_row(table, int(b), blocks_per_page);
        float score = 0.0f;
        for (int h = 0; h < heads; ++h) {
            const float * q = queries + int64_t(h) * dim;
            float dot = 0.0f;
            for (int d = 0; d < dim; ++d) {
                dot = __fadd_rn(dot, __fmul_rn(q[d], kv_load(pool, window.dtype, key, d, dim)));
            }
            score += dot > 0.0f ? dot : 0.0f;
        }
        scores[b] = score;
    }
}

constexpr int kScoreTileKeys = 32;
constexpr int kScoreTileRows = 16;
constexpr int kScoreWidth = 128;

__device__ __forceinline__ void stage_score_keys_f16(float (&keys)[kScoreWidth][kScoreTileKeys],
    const uint4 * pool, const int32_t * table, int first_key, int full, QSAWindow window) {
    // Consecutive key lanes read consecutive LDS banks. Convert each
    // packed key once, before the shared dot products.
    constexpr int kVectorsPerKey = kScoreWidth / 8;
    #pragma unroll
    for (int i = threadIdx.x; i < kScoreTileKeys * kVectorsPerKey; i += kThreads) {
        const int key = i / kVectorsPerKey;
        const int span = i % kVectorsPerKey;
        uint4 v{};
        if (first_key + key < full) {
            const auto physical = paged_row(table, first_key + key, window.block_size / window.ratio);
            v = pool[physical * kVectorsPerKey + span];
        }
        const uint32_t packed[] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            const float2 pair = __half22float2(__builtin_bit_cast(__half2, packed[d]));
            keys[8 * span + 2 * d][key] = pair.x;
            keys[8 * span + 2 * d + 1][key] = pair.y;
        }
    }
}

__global__ void indexer_scores_tiled_f16(const float4 * queries, const uint4 * pool,
    const int32_t * table, float * scores, int budget, int first_row, int strip,
    int full, QSAWindow window) {
    __shared__ float keys[kScoreWidth][kScoreTileKeys];
    const int first_key = blockIdx.x * kScoreTileKeys;
    stage_score_keys_f16(keys, pool, table, first_key, full, window);
    __syncthreads();
    const int r = blockIdx.y * kScoreTileRows + threadIdx.x / (kScoreTileKeys / 2);
    if (r >= strip) return;
    const int row = first_row + r;
    const int visible = int((start_position(window) + row + 1) / window.ratio);
    const int lane_key = threadIdx.x % (kScoreTileKeys / 2);
    if (visible <= budget || first_key + lane_key >= visible) return;
    constexpr int kHeads = 4, kQueryVectors = kScoreWidth / 4;
    const float4 * q = queries + int64_t(row) * kHeads * kQueryVectors;
    float sums[kHeads][2]{};
    #pragma unroll 2
    for (int d = 0; d < kQueryVectors; ++d) {
        float4 weight[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int k = lane_key + j * (kScoreTileKeys / 2);
            weight[j] = make_float4(keys[4 * d][k], keys[4 * d + 1][k],
                                    keys[4 * d + 2][k], keys[4 * d + 3][k]);
        }
        #pragma unroll
        for (int h = 0; h < kHeads; ++h) {
            const float4 x = q[h * kQueryVectors + d];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float dot = sums[h][j];
                const float4 v = weight[j];
                dot = __fadd_rn(dot, __fmul_rn(x.x, v.x));
                dot = __fadd_rn(dot, __fmul_rn(x.y, v.y));
                dot = __fadd_rn(dot, __fmul_rn(x.z, v.z));
                sums[h][j] = __fadd_rn(dot, __fmul_rn(x.w, v.w));
            }
        }
    }
    float total[2]{};
    #pragma unroll
    for (int h = 0; h < kHeads; ++h) {
        total[0] += sums[h][0] > 0.0f ? sums[h][0] : 0.0f;
        total[1] += sums[h][1] > 0.0f ? sums[h][1] : 0.0f;
    }
    const bool second = first_key + lane_key + kScoreTileKeys / 2 < visible;
    auto * out = scores + int64_t(r) * (window.capacity / window.ratio) + first_key + lane_key;
    out[0] = total[0];
    if (second) out[kScoreTileKeys / 2] = total[1];
}

#if defined(YUUKA_QSA_WAVE_SCORES)
constexpr int kScoreRowsPerWave = 4;
constexpr int kWaveScoreRows = kWavesPerBlock * kScoreRowsPerWave;

// One wave shares each query operand while its 32 lanes own different keys.
// Reuse one quartet of LDS key loads across all rows and heads in the wave.
__global__ void indexer_scores_full_wave_f16(const float4 * queries, const uint4 * pool,
    const int32_t * table, float * scores, int budget, int first_row, int strip,
    int full, QSAWindow window) {
    static_assert(kScoreTileKeys == kWave);
    constexpr int kHeads = 4, kQueryVectors = kScoreWidth / 4;
    __shared__ float keys[kScoreWidth][kScoreTileKeys];
    const int first_key = blockIdx.x * kScoreTileKeys;
    stage_score_keys_f16(keys, pool, table, first_key, full, window);
    __syncthreads();

    const int key_lane = threadIdx.x % kWave;
#if defined(__gfx1151__)
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / kWave);
#else
    const int wave = threadIdx.x / kWave;
#endif
    const int r0 = int(blockIdx.y) * kWaveScoreRows + wave * kScoreRowsPerWave;
    const int64_t position = start_position(window) + first_row + r0;
    int visible[kScoreRowsPerWave];
    bool needs_score[kScoreRowsPerWave];
    bool active = false;
    #pragma unroll
    for (int j = 0; j < kScoreRowsPerWave; ++j) {
        visible[j] = int((position + j + 1) / window.ratio);
        needs_score[j] = r0 + j < strip && visible[j] > budget && first_key < visible[j];
        active |= needs_score[j];
    }
    if (!active) return;
    const float4 * q = queries + int64_t(first_row + r0) * kHeads * kQueryVectors;
    float sums[kScoreRowsPerWave][kHeads]{};
    #pragma unroll 2
    for (int d = 0; d < kQueryVectors; ++d) {
        const float4 v = make_float4(keys[4 * d][key_lane], keys[4 * d + 1][key_lane],
                                     keys[4 * d + 2][key_lane], keys[4 * d + 3][key_lane]);
        #pragma unroll
        for (int j = 0; j < kScoreRowsPerWave; ++j) {
            if (!needs_score[j]) continue;
            #pragma unroll
            for (int h = 0; h < kHeads; ++h) {
                const float4 x = q[(j * kHeads + h) * kQueryVectors + d];
                float dot = sums[j][h];
                dot = __fadd_rn(dot, __fmul_rn(x.x, v.x));
                dot = __fadd_rn(dot, __fmul_rn(x.y, v.y));
                dot = __fadd_rn(dot, __fmul_rn(x.z, v.z));
                sums[j][h] = __fadd_rn(dot, __fmul_rn(x.w, v.w));
            }
        }
    }
    const int key = first_key + key_lane;
    #pragma unroll
    for (int j = 0; j < kScoreRowsPerWave; ++j) {
        if (!needs_score[j] || key >= visible[j]) continue;
        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < kHeads; ++h) {
            total += sums[j][h] > 0.0f ? sums[j][h] : 0.0f;
        }
        scores[int64_t(r0 + j) * (window.capacity / window.ratio) + key] = total;
    }
}
#endif

// Inclusive integer scan and total for one 256-thread block.
__device__ int prefix_count(int value, int * wave_counts, int & total) {
    const int lane = threadIdx.x % kWave;
    const int wave = threadIdx.x / kWave;
    for (int step = 1; step < kWave; step *= 2) {
        const int prior = __shfl_up(value, step, kWave);
        if (lane >= step) value += prior;
    }
    if (lane == kWave - 1) wave_counts[wave] = value;
    __syncthreads();
    int earlier = 0;
    total = 0;
    for (int w = 0; w < kWavesPerBlock; ++w) {
        const int count = wave_counts[w];
        if (w < wave) earlier += count;
        total += count;
    }
    __syncthreads();
    return earlier + value;
}

template <bool ParallelHistogram = false>
__global__ void indexer_select(const float * scores, int32_t * selected, int budget,
                                int first_row, QSAWindow window) {
    const int64_t position = start_position(window) + first_row + blockIdx.x;
    if (position >= window.capacity) return;
    const int full = int((position + 1) / window.ratio);
    const int lane = threadIdx.x;
    selected += int64_t(first_row + blockIdx.x) * budget;
    if (full <= budget) {
        for (int64_t b = lane; b < full; b += blockDim.x) selected[b] = int(b);
        return;
    }
    scores += int64_t(blockIdx.x) * (window.capacity / window.ratio);
    // Keep hot digits from different waves in different LDS banks.
    constexpr int kHistStride = 257;
    __shared__ int hist[ParallelHistogram ? kWavesPerBlock * kHistStride : 256];
    __shared__ int wave_counts[kWavesPerBlock];
    __shared__ uint32_t threshold;
    __shared__ int next_rank;
    __shared__ int cutoff_count;
    if (lane == 0) threshold = 0;
    __syncthreads();
    int rank = budget;
    uint32_t mask = 0;
    // IEEE-754 bit order agrees with numeric order for these nonnegative scores.
    for (int shift = 24; shift >= 0; shift -= 8) {
        if constexpr (ParallelHistogram) {
            #pragma unroll
            for (int wave = 0; wave < kWavesPerBlock; ++wave) hist[wave * kHistStride + lane] = 0;
        } else {
            hist[lane] = 0;
        }
        const uint32_t prefix = threshold;
        __syncthreads();
        int * local = hist;
        if constexpr (ParallelHistogram) local += (lane / kWave) * kHistStride;
        for (int64_t b = lane; b < full; b += kThreads) {
            const uint32_t bits = __float_as_uint(scores[b]);
            if ((bits & mask) == prefix) atomicAdd(local + ((bits >> shift) & 255u), 1);
        }
        __syncthreads();
        if constexpr (ParallelHistogram) {
            const int digit = 255 - lane;
            int count = 0;
            #pragma unroll
            for (int wave = 0; wave < kWavesPerBlock; ++wave) count += hist[wave * kHistStride + digit];
            int total;
            const int above = prefix_count(count, wave_counts, total) - count;
            if (above < rank && rank <= above + count) {
                threshold |= uint32_t(digit) << shift;
                next_rank = rank - above;
                cutoff_count = count;
            }
        } else if (lane == 0) {
            for (int digit = 255; digit >= 0; --digit) {
                if (rank <= hist[digit]) {
                    threshold |= uint32_t(digit) << shift;
                    break;
                }
                rank -= hist[digit];
            }
        }
        mask |= 255u << shift;
        __syncthreads();
        if constexpr (ParallelHistogram) rank = next_rank;
    }

    const uint32_t cutoff = threshold;
    bool all_equal = false;
    int need_equal;
    if constexpr (ParallelHistogram) {
        // Radix narrowing already leaves the requested rank within the
        // cutoff bin. If the whole bin is selected, ties need no scan.
        need_equal = rank;
        all_equal = cutoff_count == rank;
    } else {
        int greater = 0;
        for (int64_t b = lane; b < full; b += kThreads) greater += __float_as_uint(scores[b]) > cutoff;
        int total_greater;
        prefix_count(greater, wave_counts, total_greater);
        need_equal = budget - total_greater;
    }
    int emitted = 0, seen_equal = 0;
    for (int64_t base = 0; base < full && emitted < budget; base += kThreads) {
        const int64_t block = base + lane;
        const uint32_t bits = block < full ? __float_as_uint(scores[block]) : 0;
        const bool equal = block < full && bits == cutoff;
        int chunk_equal = 0, eq_rank = 0;
        if (!all_equal) eq_rank = prefix_count(equal, wave_counts, chunk_equal);
        const bool take = block < full && (bits > cutoff || (equal && (all_equal || seen_equal + eq_rank <= need_equal)));
        int chunk_emit;
        const int emit_rank = prefix_count(take, wave_counts, chunk_emit);
        if (take) selected[emitted + emit_rank - 1] = int(block);
        seen_equal += chunk_equal;
        emitted += chunk_emit;
    }
}

struct SparseAttention {
    int heads;
    int kv_heads;
    int dim;
    int budget;
    int head_tiles;
    int dim_tiles;
    int waves;
    float scale;
};

__device__ __forceinline__ int64_t selected_row(const int32_t * selected,
                                                const int32_t * table, int index,
                                                int selected_tokens, int full,
                                                QSAWindow window) {
    const int logical = index < selected_tokens
        ? selected[index / window.ratio] * window.ratio + index % window.ratio
        : full * window.ratio + (index - selected_tokens);
    return paged_row(table, logical, window.block_size);
}

constexpr int kSparseKeys = 16;
constexpr int kSparseThreads = 128;
#if defined(__gfx1151__)
constexpr int kHalfStride = kHeadTile;
using SparseOperand = _Float16 __attribute__((ext_vector_type(16)));
using SparseAccum = float __attribute__((ext_vector_type(8)));
using SparseWords = uint32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ SparseOperand sparse_operand(uint4 a, uint4 b) {
    const SparseWords words{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(SparseOperand, words);
}
#else
constexpr int kHalfStride = kHeadTile + 16;
using FragA = rocwmma::fragment<rocwmma::matrix_a, 16, 16, 16, __half, rocwmma::row_major>;
using FragBCol = rocwmma::fragment<rocwmma::matrix_b, 16, 16, 16, __half, rocwmma::col_major>;
using FragBRow = rocwmma::fragment<rocwmma::matrix_b, 16, 16, 16, __half, rocwmma::row_major>;
using FragAcc = rocwmma::fragment<rocwmma::accumulator, 16, 16, 16, float>;
#endif

using SparseTile = __half[kSparseKeys][kHalfStride];

__device__ __forceinline__ void pack_half4(__half * dst, float4 v) {
    auto * pairs = reinterpret_cast<__half2 *>(dst);
    pairs[0] = __floats2half2_rn(v.x, v.y);
    pairs[1] = __floats2half2_rn(v.z, v.w);
}

__device__ __forceinline__ uint2 pack_half4_words(float4 value) {
    const __half2 a = __floats2half2_rn(value.x, value.y);
    const __half2 b = __floats2half2_rn(value.z, value.w);
    return make_uint2(__builtin_bit_cast(uint32_t, a), __builtin_bit_cast(uint32_t, b));
}

__device__ __forceinline__ int sparse_key_col(int row, int col) {
#if defined(__gfx1151__)
    return col ^ ((row & 7) * 8);
#else
    (void)row;
    return col;
#endif
}

template <uint32_t DType>
__device__ __forceinline__ uint2 sparse_packed4(const void * pool, int64_t row,
                                               int64_t col, int64_t kv_dim) {
    if constexpr (DType == YUUKA_DTYPE_F16) {
        return static_cast<const uint2 *>(pool)[(row * kv_dim + col) / 4];
    } else {
        float4 value;
        if constexpr (DType == YUUKA_DTYPE_F32) {
            value = static_cast<const float4 *>(pool)[(row * kv_dim + col) / 4];
        } else {
            const auto * block = static_cast<const uint8_t *>(pool) +
                (row * (kv_dim / 32) + col / 32) * 34;
            const float scale = load_f16_device(block);
            const auto * qs = reinterpret_cast<const uint16_t *>(block + 2 + col % 32);
            const uint16_t lo = qs[0], hi = qs[1];
            value = make_float4(scale * int8_t(lo), scale * int8_t(lo >> 8),
                                scale * int8_t(hi), scale * int8_t(hi >> 8));
        }
        return pack_half4_words(value);
    }
}

template <uint32_t DType, int Threads = kSparseThreads>
__device__ __forceinline__ void stage_sparse_kv(SparseTile & tile,
                                                const void * pool, const int64_t * physical,
                                                int count, int64_t column, int64_t kv_dim) {
    constexpr int kVec = DType == YUUKA_DTYPE_F16 ? 8 : 4;
    constexpr int kVectors = kHeadTile / kVec;
    for (int i = threadIdx.x; i < kSparseKeys * kVectors; i += Threads) {
        const int key = i / kVectors;
        const int d = (i % kVectors) * kVec;
        __half * dst = tile[key] + sparse_key_col(key, d);
        if constexpr (DType == YUUKA_DTYPE_F16) {
            uint4 packed{};
            if (key < count) {
                packed = static_cast<const uint4 *>(pool)[(physical[key] * kv_dim + column + d) / 8];
            }
            *reinterpret_cast<uint4 *>(dst) = packed;
        } else {
            *reinterpret_cast<uint2 *>(dst) = key < count
                ? sparse_packed4<DType>(pool, physical[key], column + d, kv_dim) : uint2{};
        }
    }
}

#if defined(__gfx1151__)
__device__ __forceinline__ SparseOperand sparse_qk_operand(const SparseTile & tile,
                                                          int row, int col, int half_wave) {
    const auto * vectors = reinterpret_cast<const uint4 *>(tile[row]);
    return sparse_operand(vectors[sparse_key_col(row, col + half_wave * 8) / 8],
                          vectors[sparse_key_col(row, col + (half_wave ^ 1) * 8) / 8]);
}

__device__ __forceinline__ uint4 sparse_query_half(const float4 * q) {
    const auto a = pack_half4_words(q[0]);
    const auto b = pack_half4_words(q[1]);
    return make_uint4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ int sparse_value_offset(int pair, int col) {
    return pair * kHeadTile + (col ^ (pair * 4));
}

// packed_key_pair interleaves two keys' half words for the transposed V tile.
__device__ __forceinline__ uint4 packed_key_pair(uint2 a, uint2 b) {
    return make_uint4((a.x & 0xffffu) | (b.x << 16), (a.x >> 16) | (b.x & 0xffff0000u),
                      (a.y & 0xffffu) | (b.y << 16), (a.y >> 16) | (b.y & 0xffff0000u));
}

// Transpose pairs of keys into words so PV reads eight LDS words per lane.
// The same allocation holds the row-major key tile before softmax.
template <uint32_t DType, int Threads = kSparseThreads>
__device__ __forceinline__ void stage_sparse_values(SparseTile & tile, const void * pool,
    const int64_t * physical, int count, int64_t column, int64_t kv_dim) {
    static_assert(sizeof(SparseTile) == (kSparseKeys / 2) * kHeadTile * sizeof(uint32_t));
    auto * words = reinterpret_cast<uint32_t *>(tile);
    for (int i = threadIdx.x; i < (kSparseKeys / 2) * (kHeadTile / 4); i += Threads) {
        const int pair = i / (kHeadTile / 4);
        const int d = i % (kHeadTile / 4) * 4;
        const int key = 2 * pair;
        const uint2 a = key < count
            ? sparse_packed4<DType>(pool, physical[key], column + d, kv_dim) : uint2{};
        const uint2 b = key + 1 < count
            ? sparse_packed4<DType>(pool, physical[key + 1], column + d, kv_dim) : uint2{};
        *reinterpret_cast<uint4 *>(words + sparse_value_offset(pair, d)) =
            packed_key_pair(a, b);
    }
}

__device__ __forceinline__ SparseOperand sparse_pv_operand(const SparseTile & tile,
                                                           int col, int half_wave) {
    const auto * words = reinterpret_cast<const uint32_t *>(tile);
    const int a = 4 * half_wave, b = a ^ 4;
    return sparse_operand(
        make_uint4(words[sparse_value_offset(a, col)], words[sparse_value_offset(a + 1, col)],
                   words[sparse_value_offset(a + 2, col)], words[sparse_value_offset(a + 3, col)]),
        make_uint4(words[sparse_value_offset(b, col)], words[sparse_value_offset(b + 1, col)],
                   words[sparse_value_offset(b + 2, col)], words[sparse_value_offset(b + 3, col)]));
}
#endif

// A block covers every query head of one KV head for a single row. Its waves
// split QK over K columns, then split PV over output columns. K and V share
// one LDS tile when both are staged, with probabilities staged separately.
// HeadsPerBlock is the group size the block serves: 12 for the Qwen3.5 QSA
// shape and 8 for Qwen4. The probability tile is 16 head rows wide, so the rows
// past the group stay zero and contribute nothing to the PV product.
template <uint32_t DType, bool DirectK = false, int HeadsPerBlock = kHeadsPerBlock>
__global__ void attention_sparse_wmma(const float * q, const void * keys, const void * values,
                                       float * out, const int32_t * table, const int32_t * selected,
                                       int heads, int kv_heads, int budget, float scale,
                                       QSAWindow window) {
    constexpr int kHeadsPerWave = HeadsPerBlock / 4;
    constexpr int kHeadRows = 16;
    static_assert(!DirectK || DType == YUUKA_DTYPE_F16);
#if defined(__gfx1151__)
    constexpr bool kReadKDirectly = DirectK;
#else
    constexpr bool kReadKDirectly = false;
#endif
    const int row = blockIdx.y, kv_head = blockIdx.x;
    const int visible = int(start_position(window) + row + 1);
    const int full = visible / 4;
    const int selected_tokens = min(full, budget) * 4;
    const int total = selected_tokens + visible % 4;
    const int lane = threadIdx.x % kWave, warp = threadIdx.x / kWave;
    const int low_lane = lane & 15, half_wave = lane >> 4;
    const int64_t head_row = int64_t(row) * heads + kv_head * HeadsPerBlock;
    q += head_row * 2 * kHeadTile;
    out += head_row * kHeadTile;
    selected += int64_t(row) * budget;
    const int64_t kv_dim = int64_t(kv_heads) * kHeadTile;
    const int64_t kv_column = int64_t(kv_head) * kHeadTile;

    __shared__ __align__(16) SparseTile tile;
    __shared__ int64_t physical[kSparseKeys];
    __shared__ float partial[4][HeadsPerBlock][kSparseKeys];
    __shared__ __align__(16) __half prob[kHeadRows][kSparseKeys];
    __shared__ float rescale[HeadsPerBlock];

    SparseTile * qh = nullptr;
    if constexpr (!kReadKDirectly) {
        __shared__ __align__(16) SparseTile staged_q;
        qh = &staged_q;
        for (int i = threadIdx.x; i < kHeadRows * kHeadTile / 4; i += kSparseThreads) {
            const int h = i / (kHeadTile / 4);
            const int d = i % (kHeadTile / 4) * 4;
            float4 value{};
            if (h < HeadsPerBlock) {
                value = reinterpret_cast<const float4 *>(q)[(2 * h * kHeadTile + d) / 4];
            }
            pack_half4(staged_q[h] + sparse_key_col(h, d), value);
        }
    }
#if defined(__gfx1151__)
    SparseOperand query[4]{};
    if constexpr (kReadKDirectly) {
        // Each wave keeps its four query fragments for all key tiles. The
        // inactive head lanes supply zeros without loading query or gate data.
        if (low_lane < HeadsPerBlock) {
            const auto * q_row = reinterpret_cast<const float4 *>(q + 2 * low_lane * kHeadTile);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const auto * fragment = q_row + (warp * 64 + k * 16) / 4;
                query[k] = sparse_operand(sparse_query_half(fragment + 2 * half_wave),
                                          sparse_query_half(fragment + 2 * (half_wave ^ 1)));
            }
        }
    }
#endif
    if (threadIdx.x < (kHeadRows - HeadsPerBlock) * kSparseKeys) {
        prob[HeadsPerBlock + threadIdx.x / kSparseKeys][threadIdx.x % kSparseKeys] = __float2half(0.0f);
    }
    float maximum[kHeadsPerWave];
    float sums[kHeadsPerWave] = {};
    float acc[4][HeadsPerBlock / 2] = {};
    #pragma unroll
    for (int i = 0; i < kHeadsPerWave; ++i) maximum[i] = -INFINITY;

    for (int64_t first = 0; first < total; first += kSparseKeys) {
        const int count = min(kSparseKeys, int(total - first));
        if (int(threadIdx.x) < count) {
            physical[threadIdx.x] = selected_row(selected, table, int(first + threadIdx.x),
                                                  selected_tokens, full, window);
        }
        __syncthreads();
        if constexpr (!kReadKDirectly) {
            stage_sparse_kv<DType>(tile, keys, physical, count, kv_column, kv_dim);
            __syncthreads();
        }

#if defined(__gfx1151__)
        const uint4 * key_row = nullptr;
        if constexpr (kReadKDirectly) {
            if (low_lane < count) {
                key_row = static_cast<const uint4 *>(keys) +
                          (physical[low_lane] * kv_dim + kv_column) / 8;
            }
        }
        SparseAccum score{};
#else
        FragAcc score;
        rocwmma::fill_fragment(score, 0.0f);
#endif
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int d = warp * 64 + k * 16;
#if defined(__gfx1151__)
            SparseOperand a, b;
            if constexpr (kReadKDirectly) {
                // The two vectors have the same half-wave order as the
                // staged tile. Masked key rows supply all-zero operands.
                uint4 first_half{}, other_half{};
                if (key_row != nullptr) {
                    first_half = key_row[d / 8 + half_wave];
                    other_half = key_row[d / 8 + (half_wave ^ 1)];
                }
                a = sparse_operand(first_half, other_half);
                b = query[k];
            } else {
                a = sparse_qk_operand(tile, low_lane, d, half_wave);
                b = sparse_qk_operand(*qh, low_lane, d, half_wave);
            }
            score = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, score);
#else
            FragA a;
            FragBCol b;
            rocwmma::load_matrix_sync(a, &tile[0][d], kHalfStride);
            rocwmma::load_matrix_sync(b, &(*qh)[0][d], kHalfStride);
            rocwmma::mma_sync(score, a, b, score);
#endif
        }
        if (low_lane < HeadsPerBlock) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
#if defined(__gfx1151__)
                partial[warp][low_lane][2 * e + half_wave] = score[e];
#else
                partial[warp][low_lane][2 * e + half_wave] = score.x[e];
#endif
            }
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < kHeadsPerWave; ++i) {
            const int h = warp * kHeadsPerWave + i;
            const float value = low_lane < count ?
                (partial[0][h][low_lane] + partial[1][h][low_lane] +
                 partial[2][h][low_lane] + partial[3][h][low_lane]) * scale : -INFINITY;
            float peak = value;
            #pragma unroll
            for (int offset = 8; offset > 0; offset /= 2) {
                peak = fmaxf(peak, __shfl_xor(peak, offset));
            }
            const float next = fmaxf(maximum[i], peak);
            const float keep = expf(maximum[i] - next);
            const float weight = low_lane < count ? expf(value - next) : 0.0f;
            float sum = weight;
            #pragma unroll
            for (int offset = 8; offset > 0; offset /= 2) sum += __shfl_xor(sum, offset);
            maximum[i] = next;
            sums[i] = keep * sums[i] + sum;
            if (half_wave == 0) prob[h][low_lane] = __float2half(weight);
            if (lane == 0) rescale[h] = keep;
        }
#if defined(__gfx1151__)
        stage_sparse_values<DType>(tile, values, physical, count, kv_column, kv_dim);
#else
        stage_sparse_kv<DType>(tile, values, physical, count, kv_column, kv_dim);
#endif
        __syncthreads();

#if defined(__gfx1151__)
        const auto * packed_prob = reinterpret_cast<const uint4 *>(prob[low_lane]);
        const auto p = sparse_operand(packed_prob[half_wave], packed_prob[half_wave ^ 1]);
#else
        FragA p;
        rocwmma::load_matrix_sync(p, &prob[0][0], kSparseKeys);
#endif
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
#if defined(__gfx1151__)
            const auto v = sparse_pv_operand(tile, warp * 64 + i * 16 + low_lane, half_wave);
            const auto product = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p, v, SparseAccum{});
#else
            FragBRow v;
            FragAcc product;
            rocwmma::load_matrix_sync(v, &tile[0][warp * 64 + i * 16], kHalfStride);
            rocwmma::fill_fragment(product, 0.0f);
            rocwmma::mma_sync(product, p, v, product);
#endif
            #pragma unroll
            for (int e = 0; e < HeadsPerBlock / 2; ++e) {
#if defined(__gfx1151__)
                const float value = product[e];
#else
                const float value = product.x[e];
#endif
                acc[i][e] = acc[i][e] * rescale[2 * e + half_wave] + value;
            }
        }
        __syncthreads();
    }

    if (lane == 0) {
        for (int i = 0; i < kHeadsPerWave; ++i) rescale[warp * kHeadsPerWave + i] = 1.0f / sums[i];
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = warp * 64 + i * 16 + low_lane;
        #pragma unroll
        for (int e = 0; e < HeadsPerBlock / 2; ++e) {
            const int h = 2 * e + half_wave;
            const float gate = q[(2 * h + 1) * kHeadTile + d];
            out[h * kHeadTile + d] = acc[i][e] * rescale[h] * gate_activation(gate, YUUKA_GATE_SIGMOID);
        }
    }
}

// attention_sparse_wmma_packed serves the 8:1 Qwen4 QSA group with four query
// rows in one workgroup: the 32 (query, head) rows fill exactly two 16-row
// WMMA panels, so no row of the score or probability tile is padding. One
// 256-thread block covers the full GQA group of one KV head, so each staged
// K/V tile serves every query head of that KV head once.
//
// The key sweep runs over the union of the four rows' selected blocks. The
// union is built once per block from the four ascending selections with a
// block-wide bitmap and scan; a compact entry carries the block index and a
// four-bit membership mask. The always-visible partial block of each row is
// appended after the selected blocks. The per-row mask and the causal bound
// are applied inside the online softmax, so a row's key sequence stays
// ascending and a masked key contributes exactly zero.
//
// Each wave keeps one panel and 64 head-dimension values: four of the eight
// waves cover one panel's 256-wide QK product, and the same four cover its
// 64-wide output strips of the PV product. The softmax runs four heads per
// half-wave over the sixteen key lanes, which preserves the single-row tile's
// four-partial sum, maximum, and probability arithmetic.
[[maybe_unused]] constexpr int kPackedQueries = 4;
[[maybe_unused]] constexpr int kPackedColumns = kSparseHeads8 * kPackedQueries;
[[maybe_unused]] constexpr int kPackedThreads = 256;
[[maybe_unused]] constexpr int kPackedThreadWaves = kPackedThreads / kWave;
[[maybe_unused]] constexpr int kPackedKeysPerBlock = 4;
[[maybe_unused]] constexpr int kPackedBlocksPerTile = kSparseKeys / kPackedKeysPerBlock;
[[maybe_unused]] constexpr int kPackedBudget = 512;
[[maybe_unused]] constexpr int kPackedListBlocks = kPackedQueries * kPackedBudget + 4;
[[maybe_unused]] constexpr int kPackedBlocksPerPass = 65536;
[[maybe_unused]] constexpr int kPackedPassWords = kPackedBlocksPerPass / 32;
[[maybe_unused]] constexpr int kPackedKeySentinel = 0x3fffffff;

template <uint32_t DType>
__launch_bounds__(kPackedThreads, 1)
__global__ void attention_sparse_wmma_packed(
    const float * q, const void * keys, const void * values, float * out,
    const int32_t * table, const int32_t * selected, int heads, int kv_heads,
    int budget, float scale, QSAWindow window) {
#if defined(__gfx1151__)
    const auto packed_paged_row = [](const int32_t * table, int logical,
                                     int page_width, int64_t & row) {
        const int page = logical / page_width;
        if (page < 0) return false;
        row = int64_t(table[page]) * page_width + logical % page_width;
        return true;
    };
    static_assert(kSparseKeys == 16, "packed tile needs a sixteen-key tile");
    static_assert(kHeadTile == 256, "packed tile needs a 256-wide head");
    static_assert(kPackedKeysPerBlock == 4, "packed tile assumes ratio four");
    const int tid = threadIdx.x;
    const int wave = tid / kWave;
    const int lane = tid % kWave;
    const int low_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int sub = wave * 2 + half_wave;
    const int row0 = int(blockIdx.y) * kPackedQueries;
    const int kv_head = int(blockIdx.x);
    const int64_t start64 = start_position(window);
    const int first_visible = int(start64) + row0 + 1;
    const int live = min(kPackedQueries, window.rows - row0);
    const auto full_of = [&](int r) {
        return r < live ? (first_visible + r) / window.ratio : 0;
    };
    const auto visible_of = [&](int r) {
        return r < live ? first_visible + r : 0;
    };

    __shared__ __align__(16) SparseTile tile;
    __shared__ union {
        float partial[kPackedThreadWaves][16][kSparseKeys];
        uint32_t words[kPackedPassWords];
    } scratch;
    __shared__ uint16_t word_prefix[kPackedPassWords];
    __shared__ uint32_t union_list[kPackedListBlocks];
    __shared__ int32_t union_count;
    __shared__ __align__(16) __half prob[kPackedColumns][kSparseKeys];
    __shared__ float rescale[kPackedColumns];
    __shared__ int64_t physical[kSparseKeys];
    __shared__ int32_t key_pos[kSparseKeys];
    __shared__ int32_t key_block[kSparseKeys];
    __shared__ uint8_t key_member[kSparseKeys];
    __shared__ int wave_counts[kPackedThreadWaves];

    // Build the union of the four selections, plus the always-visible partial
    // block of each row, in ascending block order. A pass covers one 64K-block
    // window so the bitmap stays bounded at deep context; entries stay ordered
    // across passes because each pass covers a later window.
    const int n_blocks = full_of(live - 1);
    int count = 0;
    for (int first = 0; first < n_blocks; first += kPackedBlocksPerPass) {
        const int last = min(n_blocks, first + kPackedBlocksPerPass);
        const int words = (last - first + 31) / 32;
        for (int w = tid; w < words; w += kPackedThreads) scratch.words[w] = 0u;
        __syncthreads();
        for (int i = tid; i < live * budget; i += kPackedThreads) {
            const int r = i / budget;
            const int j = i - r * budget;
            if (j >= full_of(r)) continue;
            const int block = selected[int64_t(row0 + r) * budget + j];
            if (block >= first && block < last) {
                atomicOr(&scratch.words[(block - first) >> 5], 1u << (block & 31));
            }
        }
        __syncthreads();
        const int per_thread = (words + kPackedThreads - 1) / kPackedThreads;
        const int first_word = tid * per_thread;
        int local = 0;
        for (int j = 0; j < per_thread; ++j) {
            const int w = first_word + j;
            if (w < words) local += __popc(scratch.words[w]);
        }
        int total = 0;
        const int inclusive = prefix_count(local, wave_counts, total);
        const int base = inclusive - local;
        int run = base;
        for (int j = 0; j < per_thread; ++j) {
            const int w = first_word + j;
            if (w < words) {
                word_prefix[w] = uint16_t(run);
                run += __popc(scratch.words[w]);
            }
        }
        __syncthreads();
        // One contiguous output range per thread keeps the emission balanced
        // even when a dense window sets most bits of a few words.
        const int chunk = (total + kPackedThreads - 1) / kPackedThreads;
        const int begin = tid * chunk;
        const int end = min(total, begin + chunk);
        if (begin < end) {
            int lo = 0, hi = words;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (int(word_prefix[mid]) <= begin) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            int w = lo - 1;
            uint32_t bits = scratch.words[w];
            int skip = begin - int(word_prefix[w]);
            while (skip > 0) {
                bits &= bits - 1u;
                --skip;
            }
            for (int k = begin; k < end; ++k) {
                while (bits == 0u) {
                    ++w;
                    bits = scratch.words[w];
                }
                const int bit = __builtin_ctz(bits);
                const int block = first + w * 32 + bit;
                unsigned members = 0;
                for (int r = 0; r < live; ++r) {
                    const int len = min(full_of(r), budget);
                    const int32_t * list = selected + int64_t(row0 + r) * budget;
                    int l = 0, h = len;
                    while (l < h) {
                        const int mid = (l + h) >> 1;
                        if (list[mid] < block) {
                            l = mid + 1;
                        } else {
                            h = mid;
                        }
                    }
                    if (l < len && list[l] == block) members |= 1u << r;
                }
                union_list[count + k] = (uint32_t(block) << 4) | members;
                bits &= bits - 1u;
            }
        }
        count += total;
        __syncthreads();
    }
    if (tid == 0) {
        int tail = count;
        // The partial block of every row in the group is always visible; the
        // rows differ by at most three tokens, so this appends at most two
        // blocks, and a block already selected by a later row is skipped.
        for (int block = full_of(0); block <= full_of(live - 1); ++block) {
            if (tail > 0 && int(union_list[tail - 1] >> 4) >= block) continue;
            union_list[tail++] = uint32_t(block) << 4;
        }
        union_count = tail;
    }
    __syncthreads();

    // Keep this wave's four query fragments for its panel in registers. All
    // sixteen columns of a panel are live; a row past the chunk supplies zero.
    const int panel = wave >> 2;
    const int dim_quarter = wave & 3;
    SparseOperand query[4]{};
    {
        const int column = panel * 16 + low_lane;
        const int query_row = row0 + (column >> 3);
        const int head = column & 7;
        if (query_row < window.rows) {
            const int64_t base = int64_t(query_row) * heads + kv_head * kSparseHeads8 + head;
            const auto * q_row = reinterpret_cast<const float4 *>(q + base * 2 * kHeadTile);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const auto * fragment = q_row + (dim_quarter * 64 + k * 16) / 4;
                query[k] = sparse_operand(sparse_query_half(fragment + 2 * half_wave),
                                          sparse_query_half(fragment + 2 * (half_wave ^ 1)));
            }
        }
    }
    float maximum[2] = {-INFINITY, -INFINITY};
    float sums[2] = {0.0f, 0.0f};
    float acc[4][8] = {};

    const int64_t kv_dim = int64_t(kv_heads) * kHeadTile;
    const int64_t kv_column = int64_t(kv_head) * kHeadTile;
    const int visible_max = visible_of(live - 1);

    for (int first = 0; first < union_count; first += kPackedBlocksPerTile) {
        if (tid < kSparseKeys) {
            int32_t position = kPackedKeySentinel;
            int32_t block = kPackedKeySentinel;
            uint8_t members = 0;
            int64_t row = 0;
            const int entry = first + tid / kPackedKeysPerBlock;
            if (entry < union_count) {
                const uint32_t packed = union_list[entry];
                block = int32_t(packed >> 4);
                position = block * window.ratio + tid % kPackedKeysPerBlock;
                members = uint8_t(packed & 15u);
                // Tokens past the last visible one belong to no row and may
                // lie past the pool capacity; they are never staged.
                if (position < visible_max &&
                    !packed_paged_row(table, position, window.block_size, row)) {
                    row = 0;
                }
                if (position >= visible_max) position = kPackedKeySentinel;
            }
            key_pos[tid] = position;
            key_block[tid] = block;
            key_member[tid] = members;
            physical[tid] = row;
        }
        __syncthreads();
        int tile_count = 0;
        while (tile_count < kSparseKeys && key_pos[tile_count] < visible_max) ++tile_count;
        stage_sparse_kv<DType, kPackedThreads>(tile, keys, physical, tile_count,
                                               kv_column, kv_dim);
        __syncthreads();

        SparseAccum score{};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const auto a = sparse_qk_operand(tile, low_lane,
                                             dim_quarter * 64 + k * 16, half_wave);
            score = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, query[k], score);
        }
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            scratch.partial[wave][low_lane][2 * e + half_wave] = score[e];
        }
        __syncthreads();

        const int position = key_pos[low_lane];
        const int block = key_block[low_lane];
        const unsigned members = key_member[low_lane];
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int column = pass * 16 + sub;
            const int query_slot = column >> 3;
            const bool visible = position < visible_of(query_slot) &&
                                 (block >= full_of(query_slot) ||
                                  ((members >> query_slot) & 1u) != 0);
            float value = -INFINITY;
            if (visible) {
                const int row = column & 15;
                float total = scratch.partial[pass * 4][row][low_lane] +
                              scratch.partial[pass * 4 + 1][row][low_lane];
                total += scratch.partial[pass * 4 + 2][row][low_lane];
                total += scratch.partial[pass * 4 + 3][row][low_lane];
                value = total * scale;
            }
            float peak = value;
            #pragma unroll
            for (int offset = 8; offset > 0; offset >>= 1) {
                peak = fmaxf(peak, __shfl_xor(peak, offset));
            }
            const bool any = peak > -INFINITY;
            const float next = any ? fmaxf(maximum[pass], peak) : maximum[pass];
            const float keep = any ? expf(maximum[pass] - next) : 1.0f;
            const float weight = visible ? expf(value - next) : 0.0f;
            float sum = weight;
            #pragma unroll
            for (int offset = 8; offset > 0; offset >>= 1) {
                sum += __shfl_xor(sum, offset);
            }
            maximum[pass] = next;
            sums[pass] = keep * sums[pass] + sum;
            prob[column][low_lane] = __float2half(weight);
            if (low_lane == 0) rescale[column] = keep;
        }
        __syncthreads();

        stage_sparse_values<DType, kPackedThreads>(tile, values, physical, tile_count,
                                                   kv_column, kv_dim);
        __syncthreads();

        const auto * packed_prob = reinterpret_cast<const uint4 *>(prob[panel * 16 + low_lane]);
        const auto p = sparse_operand(packed_prob[half_wave], packed_prob[half_wave ^ 1]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto v = sparse_pv_operand(tile, dim_quarter * 64 + i * 16 + low_lane,
                                             half_wave);
            const auto product =
                __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p, v, SparseAccum{});
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = 2 * e + half_wave;
                acc[i][e] = acc[i][e] * rescale[panel * 16 + row] + product[e];
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        if (low_lane == 0) rescale[pass * 16 + sub] = 1.0f / sums[pass];
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int row = 2 * e + half_wave;
            const int column = panel * 16 + row;
            const int query_row = row0 + (column >> 3);
            if (query_row >= window.rows) continue;
            const int head = kv_head * kSparseHeads8 + (column & 7);
            const int d = dim_quarter * 64 + i * 16 + low_lane;
            const int64_t base = int64_t(query_row) * heads + head;
            const float gate = q[base * 2 * kHeadTile + kHeadTile + d];
            out[base * kHeadTile + d] = acc[i][e] * rescale[column] *
                gate_activation(gate, YUUKA_GATE_SIGMOID);
        }
    }
#else
    (void)q; (void)keys; (void)values; (void)out; (void)table; (void)selected;
    (void)heads; (void)kv_heads; (void)budget; (void)scale; (void)window;
#endif
}


// The P5.3 packed QSA tile reuses the four-query union mask in LDS and the
// transposed V tile, and adds a two-stage software pipeline: the next tile's
// S product overlaps the current tile's PV, and softmax overlaps staging the
// following K and V tiles from registers prefetched one step earlier. Dense
// attention uses the same pipeline with 16 query rows by two query heads per
// workgroup; its key tile is the consecutive causal window.
constexpr int kPipeQueryRowsDense = 16;
constexpr int kPipeHeadsDense = 2;
[[maybe_unused]] constexpr int kPipeKeys = 16;
[[maybe_unused]] constexpr int kPipeDim = 256;
[[maybe_unused]] constexpr int kPipeScoreStride = 17;
[[maybe_unused]] constexpr int kPipeInvalidPos = 0x7fffffff;


union QsaPipeStage {
    SparseTile tile;
    uint32_t words[kPackedPassWords];
};

union QsaPipePrefix {
    SparseTile tile;
    uint16_t prefix[kPackedPassWords];
};

// Wait only for LDS traffic before the barrier. __syncthreads also drains
// outstanding global loads and drops the L0 cache, which would serialize the
// register prefetch behind every tile barrier.
[[maybe_unused]] __device__ __forceinline__ void pipe_lds_sync() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
}

#if defined(__gfx1151__)
__device__ __forceinline__ SparseOperand pipe_k_operand(const SparseTile & tile,
                                                        int row, int d) {
    const auto * vectors = reinterpret_cast<const uint4 *>(tile[row]);
    return sparse_operand(vectors[sparse_key_col(row, d) / 8],
                          vectors[sparse_key_col(row, d + 8) / 8]);
}

__device__ __forceinline__ int64_t pipe_broadcast_row(int64_t row) {
    const uint64_t bits = uint64_t(row);
    const uint32_t lo = __shfl(uint32_t(bits), 0);
    const uint32_t hi = __shfl(uint32_t(bits >> 32), 0);
    return int64_t(uint64_t(lo) | (uint64_t(hi) << 32));
}

__device__ __forceinline__ SparseOperand pipe_v_operand(const SparseTile & tile,
                                                        int col) {
    const auto * words = reinterpret_cast<const uint32_t *>(&tile);
    return sparse_operand(
        make_uint4(words[sparse_value_offset(0, col)], words[sparse_value_offset(1, col)],
                   words[sparse_value_offset(2, col)], words[sparse_value_offset(3, col)]),
        make_uint4(words[sparse_value_offset(4, col)], words[sparse_value_offset(5, col)],
                   words[sparse_value_offset(6, col)], words[sparse_value_offset(7, col)]));
}
#endif

template <bool Sparse>
__launch_bounds__(kPackedThreads, 2)
__global__ void attention_wmma_pipe_f16(
    const float * q, const void * keys, const void * values, float * out,
    const int32_t * table, const int32_t * selected, int heads, int kv_heads,
    int budget, float scale, QSAWindow window) {
#if defined(__gfx1151__)
    constexpr bool kSparse = Sparse;
    static_assert(kSparseKeys == kPipeKeys, "pipeline tile needs sixteen keys");
    static_assert(kHeadTile == kPipeDim, "pipeline tile needs a 256-wide head");
    static_assert(kPackedKeysPerBlock == 4, "pipeline tile assumes ratio four");
    const int tid = threadIdx.x;
    const int wave = tid / kWave;
    const int lane = tid % kWave;
    const int low_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int group = heads / kv_heads;
    const int kv_head = kSparse ? int(blockIdx.x)
                                : int(blockIdx.y) / (group / kPipeHeadsDense);
    const int row0 = kSparse ? int(blockIdx.y) * kPackedQueries
                             : int(blockIdx.x) * kPipeQueryRowsDense;
    const int query_rows = kSparse ? kPackedQueries : kPipeQueryRowsDense;
    const int live = min(query_rows, window.rows - row0);
    const int first_head = kSparse
        ? kv_head * group
        : kv_head * group + (int(blockIdx.y) % (group / kPipeHeadsDense)) * kPipeHeadsDense;
    const int start = int(start_position(window));
    const int first_visible = start + row0 + 1;
    const int visible_max = kSparse ? (live > 0 ? first_visible + live - 1 : 0)
                                    : start + row0 + live;
    const auto full_of = [&](int r) {
        return r < live ? (first_visible + r) / window.ratio : 0;
    };
    const auto visible_of = [&](int r) {
        return r < live ? first_visible + r : 0;
    };

    __shared__ __align__(16) QsaPipeStage k_stage;
    __shared__ __align__(16) QsaPipePrefix v_stage;
    __shared__ __align__(16) float scores[4][2][16][kPipeScoreStride];
    __shared__ __align__(16) __half prob[2][16][kPipeKeys];
    __shared__ __align__(16) float row_scale[2][2][8];
    __shared__ __align__(16) float row_sum[2][2][8];
    __shared__ uint32_t union_list[kSparse ? kPackedListBlocks : 1];
    __shared__ int union_count;
    __shared__ int wave_counts[kPackedThreadWaves];

    if constexpr (kSparse) {
        // Build the four-query union list in ascending block order, then append
        // each row's always-visible partial block. The bitmap and prefix scan
        // reuse the K/V stage storage before the first tile is staged.
        const int n_blocks = full_of(live - 1);
        int count = 0;
        for (int first = 0; first < n_blocks; first += kPackedBlocksPerPass) {
            const int last = min(n_blocks, first + kPackedBlocksPerPass);
            const int words = (last - first + 31) / 32;
            for (int w = tid; w < words; w += kPackedThreads) k_stage.words[w] = 0u;
            __syncthreads();
            for (int i = tid; i < live * budget; i += kPackedThreads) {
                const int r = i / budget;
                const int j = i - r * budget;
                if (j >= full_of(r)) continue;
                const int block = selected[int64_t(row0 + r) * budget + j];
                if (block >= first && block < last) {
                    atomicOr(&k_stage.words[(block - first) >> 5], 1u << (block & 31));
                }
            }
            __syncthreads();
            const int per_thread = (words + kPackedThreads - 1) / kPackedThreads;
            const int first_word = tid * per_thread;
            int local = 0;
            for (int j = 0; j < per_thread; ++j) {
                const int w = first_word + j;
                if (w < words) local += __popc(k_stage.words[w]);
            }
            int total = 0;
            const int inclusive = prefix_count(local, wave_counts, total);
            const int base = inclusive - local;
            int run = base;
            for (int j = 0; j < per_thread; ++j) {
                const int w = first_word + j;
                if (w < words) {
                    v_stage.prefix[w] = uint16_t(run);
                    run += __popc(k_stage.words[w]);
                }
            }
            __syncthreads();
            const int chunk = (total + kPackedThreads - 1) / kPackedThreads;
            const int begin = tid * chunk;
            const int end = min(total, begin + chunk);
            if (begin < end) {
                int lo = 0, hi = words;
                while (lo < hi) {
                    const int mid = (lo + hi) >> 1;
                    if (int(v_stage.prefix[mid]) <= begin) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                int w = lo - 1;
                uint32_t bits = k_stage.words[w];
                int skip = begin - int(v_stage.prefix[w]);
                while (skip > 0) {
                    bits &= bits - 1u;
                    --skip;
                }
                for (int k = begin; k < end; ++k) {
                    while (bits == 0u) {
                        ++w;
                        bits = k_stage.words[w];
                    }
                    const int bit = __builtin_ctz(bits);
                    const int block = first + w * 32 + bit;
                    unsigned members = 0;
                    for (int r = 0; r < live; ++r) {
                        const int len = min(full_of(r), budget);
                        const int32_t * list = selected + int64_t(row0 + r) * budget;
                        int l = 0, h = len;
                        while (l < h) {
                            const int mid = (l + h) >> 1;
                            if (list[mid] < block) {
                                l = mid + 1;
                            } else {
                                h = mid;
                            }
                        }
                        if (l < len && list[l] == block) members |= 1u << r;
                    }
                    union_list[count + k] = (uint32_t(block) << 4) | members;
                    bits &= bits - 1u;
                }
            }
            count += total;
            __syncthreads();
        }
        if (tid == 0) {
            int tail = count;
            for (int block = full_of(0); block <= full_of(live - 1); ++block) {
                if (tail > 0 && int(union_list[tail - 1] >> 4) >= block) continue;
                union_list[tail++] = uint32_t(block) << 4;
            }
            union_count = tail;
        }
        __syncthreads();
    }

    const auto tile_used = [&](int tile) {
        if constexpr (kSparse) {
            return tile < union_count
                ? min(kPackedBlocksPerTile, union_count - tile) : 0;
        } else {
            return tile < visible_max ? min(kPipeKeys, visible_max - tile) : 0;
        }
    };
    const auto tile_count = [&](int tile) { return tile_used(tile); };
    const auto advance_tile = [&](int tile) {
        if constexpr (kSparse) {
            return tile + tile_used(tile);
        } else {
            return tile + kPipeKeys;
        }
    };
    const auto tile_key = [&](int tile, int key) {
        if constexpr (kSparse) {
            const int slot = key >> 2;
            if (tile + slot >= union_count) return kPipeInvalidPos;
            const uint32_t entry = union_list[tile + slot];
            const int block = int(entry >> 4);
            const int pos = block * window.ratio + (key & 3);
            return pos < visible_max ? pos : kPipeInvalidPos;
        } else {
            if (key >= tile_count(tile)) return kPipeInvalidPos;
            const int pos = tile + key;
            return pos < visible_max ? pos : kPipeInvalidPos;
        }
    };

    const int64_t kv_dim = int64_t(kv_heads) * kHeadTile;
    const int64_t kv_column = int64_t(kv_head) * kHeadTile;
    const auto load_k = [&](int tile, uint4 (&regs)[2]) {
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int key = wave + n * 8;
            const int d = lane * 8;
            const int pos = tile_key(tile, key);
            int64_t row = 0;
            if (lane == 0 && pos != kPipeInvalidPos) {
                row = paged_row(table, pos, window.block_size);
            }
            row = pipe_broadcast_row(row);
            uint4 v{};
            if (pos != kPipeInvalidPos) {
                v = static_cast<const uint4 *>(keys)[(row * kv_dim + kv_column + d) / 8];
            }
            regs[n] = v;
        }
    };
    const auto load_v = [&](int tile, uint2 (&a)[2], uint2 (&b)[2]) {
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int pair = wave / 2 + n * 4;
            const int d = (lane + (wave & 1) * 32) * 4;
            const int p0 = tile_key(tile, pair * 2);
            const int p1 = tile_key(tile, pair * 2 + 1);
            int64_t row0 = 0, row1 = 0;
            if (lane == 0) {
                if (p0 != kPipeInvalidPos) row0 = paged_row(table, p0, window.block_size);
                if (p1 != kPipeInvalidPos) row1 = paged_row(table, p1, window.block_size);
            }
            row0 = pipe_broadcast_row(row0);
            row1 = pipe_broadcast_row(row1);
            uint2 a0{}, b0{};
            if (p0 != kPipeInvalidPos) {
                a0 = static_cast<const uint2 *>(values)[(row0 * kv_dim + kv_column + d) / 4];
            }
            if (p1 != kPipeInvalidPos) {
                b0 = static_cast<const uint2 *>(values)[(row1 * kv_dim + kv_column + d) / 4];
            }
            a[n] = a0;
            b[n] = b0;
        }
    };
    const auto stage_k = [&](const uint4 (&regs)[2]) {
        auto * tile = &k_stage.tile;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int idx = tid + n * kPackedThreads;
            const int key = idx / (kHeadTile / 8);
            const int d = (idx % (kHeadTile / 8)) * 8;
            *reinterpret_cast<uint4 *>((*tile)[key] + sparse_key_col(key, d)) = regs[n];
        }
    };
    const auto stage_v = [&](const uint2 (&a)[2], const uint2 (&b)[2]) {
        auto * words = reinterpret_cast<uint32_t *>(&v_stage.tile);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int idx = tid + n * kPackedThreads;
            const int pair = idx / (kHeadTile / 4);
            const int d = (idx % (kHeadTile / 4)) * 4;
            *reinterpret_cast<uint4 *>(words + sparse_value_offset(pair, d)) =
                packed_key_pair(a[n], b[n]);
        }
    };

    SparseOperand query[4]{};
    {
        const int rb = wave >> 2;
        const int kh = wave & 3;
        int token = window.rows;
        int head = -1;
        if constexpr (kSparse) {
            const int column = rb * 16 + low_lane;
            const int qs = column >> 3;
            token = row0 + qs;
            head = kv_head * group + (column & 7);
            if (qs >= live) token = window.rows;
        } else {
            token = row0 + low_lane;
            head = first_head + rb;
        }
        if (token < window.rows && head >= 0) {
            const int64_t base = (int64_t(token) * heads + head) * 2 * kHeadTile;
            const auto * q_row = reinterpret_cast<const float4 *>(q + base);
            const int dim0 = kh * (kHeadTile / 4);
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const auto * fragment = q_row + (dim0 + ks * 16) / 4;
                const uint4 lo = sparse_query_half(fragment);
                const uint4 hi = sparse_query_half(fragment + 2);
                query[ks] = sparse_operand(lo, hi);
            }
        }
    }

    const auto compute_scores = [&]() {
        const int rb = wave >> 2;
        const int kh = wave & 3;
        SparseAccum score{};
        const auto * tile = &k_stage.tile;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const SparseOperand kf = pipe_k_operand(
                *tile, low_lane, kh * (kHeadTile / 4) + ks * 16);
            score = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(query[ks], kf, score);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            scores[kh][rb][2 * e + half_wave][low_lane] = score[e];
        }
    };

    const float log2_scale = scale * 1.4426950408889634f;
    float running_max0 = -INFINITY, running_max1 = -INFINITY;
    float running_sum0 = 0.0f, running_sum1 = 0.0f;
    const auto softmax_row = [&](int rb, int row, int tile,
                                 float & run_max, float & run_sum) {
        const int key = low_lane;
        float total = scores[0][rb][row][key] + scores[1][rb][row][key];
        total += scores[2][rb][row][key];
        total += scores[3][rb][row][key];
        bool valid = false;
        if constexpr (kSparse) {
            const int column = rb * 16 + row;
            const int qs = column >> 3;
            const int visible = visible_of(qs);
            const int full = full_of(qs);
            const int slot = key >> 2;
            int block = -1;
            uint32_t members = 0;
            if (tile + slot < union_count) {
                const uint32_t entry = union_list[tile + slot];
                block = int(entry >> 4);
                members = entry & 15u;
            }
            bool block_ok = false;
            if (qs < live && block >= 0) {
                block_ok = block >= full || ((members >> qs) & 1u) != 0;
            }
            valid = block_ok && block * window.ratio + (key & 3) < visible;
        } else {
            const int token_row = row0 + row;
            const bool row_live = token_row < window.rows;
            const int key_pos = tile + key;
            valid = row_live && key < tile_count(tile) &&
                    key_pos <= start + token_row;
        }
        const float value = valid ? total * log2_scale : -INFINITY;
        float peak = value;
#pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            peak = fmaxf(peak, __shfl_xor(peak, offset));
        }
        const float prev = run_max;
        const float next_max = fmaxf(prev, peak);
        const float keep = prev == -INFINITY ? 0.0f : exp2f(prev - next_max);
        const float weight = valid ? exp2f(value - next_max) : 0.0f;
        prob[rb][row][key] = __float2half(weight);
        float sum = weight;
#pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            sum += __shfl_xor(sum, offset);
        }
        run_max = next_max;
        run_sum = __fmaf_rn(keep, run_sum, sum);
        if (key == 0) row_scale[rb][row & 1][row >> 1] = keep;
    };
    const auto softmax = [&](int tile) {
        const int row = wave * 2 + half_wave;
        softmax_row(0, row, tile, running_max0, running_sum0);
        softmax_row(1, row, tile, running_max1, running_sum1);
    };

    SparseAccum acc[2][2]{};
    const auto accumulate = [&]() {
        float scales[2][8];
#pragma unroll
        for (int rb = 0; rb < 2; ++rb) {
            const auto * sf = reinterpret_cast<const float4 *>(row_scale[rb][half_wave]);
            const float4 f0 = sf[0];
            const float4 f1 = sf[1];
            scales[rb][0] = f0.x; scales[rb][1] = f0.y;
            scales[rb][2] = f0.z; scales[rb][3] = f0.w;
            scales[rb][4] = f1.x; scales[rb][5] = f1.y;
            scales[rb][6] = f1.z; scales[rb][7] = f1.w;
        }
#pragma unroll
        for (int rb = 0; rb < 2; ++rb) {
#pragma unroll
            for (int t = 0; t < 2; ++t) {
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[rb][t][e] *= scales[rb][e];
            }
        }
        SparseOperand p[2];
#pragma unroll
        for (int rb = 0; rb < 2; ++rb) {
            const auto * pv = reinterpret_cast<const uint4 *>(prob[rb][low_lane]);
            p[rb] = sparse_operand(pv[0], pv[1]);
        }
        const auto * vt = &v_stage.tile;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int dim_chunk = wave + t * 8;
            const SparseOperand vf = pipe_v_operand(*vt, dim_chunk * 16 + low_lane);
#pragma unroll
            for (int rb = 0; rb < 2; ++rb) {
                acc[rb][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    p[rb], vf, acc[rb][t]);
            }
        }
    };

    uint4 k_regs[2]{};
    uint2 va[2]{}, vb[2]{};
    int cursor = 0;
    const int cur = cursor;
    cursor = advance_tile(cur);
    if (tile_count(cur) > 0) {
        load_k(cur, k_regs);
        load_v(cur, va, vb);
        stage_k(k_regs);
        stage_v(va, vb);
    }
    const int next = cursor;
    cursor = advance_tile(next);
    if (tile_count(next) > 0) {
        load_k(next, k_regs);
        load_v(next, va, vb);
    }
    pipe_lds_sync();
    if (tile_count(cur) > 0) compute_scores();
    pipe_lds_sync();
    if (tile_count(cur) > 0) softmax(cur);
    if (tile_count(next) > 0) stage_k(k_regs);
    int k_tile = cursor;
    cursor = advance_tile(k_tile);
    if (tile_count(k_tile) > 0) load_k(k_tile, k_regs);
    pipe_lds_sync();

    int cur_tile = cur;
    int next_tile = next;
    while (tile_count(cur_tile) > 0) {
        if (tile_count(next_tile) > 0) compute_scores();
        accumulate();
#pragma unroll
        for (int rb = 0; rb < 2; ++rb) {
#pragma unroll
            for (int t = 0; t < 2; ++t) asm volatile("" : "+v"(acc[rb][t]));
        }
        pipe_lds_sync();
        if (tile_count(next_tile) > 0) {
            softmax(next_tile);
            stage_v(va, vb);
            stage_k(k_regs);
        }
        cur_tile = next_tile;
        next_tile = k_tile;
        k_tile = cursor;
        cursor = advance_tile(k_tile);
        if (tile_count(next_tile) > 0) load_v(next_tile, va, vb);
        if (tile_count(k_tile) > 0) load_k(k_tile, k_regs);
        pipe_lds_sync();
    }

    if (low_lane == 0) {
        const int row = wave * 2 + half_wave;
        row_sum[0][row & 1][row >> 1] = running_sum0;
        row_sum[1][row & 1][row >> 1] = running_sum1;
    }
    pipe_lds_sync();
#pragma unroll
    for (int rb = 0; rb < 2; ++rb) {
        const auto * sf = reinterpret_cast<const float4 *>(row_sum[rb][half_wave]);
        const float4 f0 = sf[0];
        const float4 f1 = sf[1];
        const float inv[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int dim_chunk = wave + t * 8;
            const int d = dim_chunk * 16 + low_lane;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int local_row = 2 * e + half_wave;
                int token;
                int head;
                if constexpr (kSparse) {
                    const int column = rb * 16 + local_row;
                    const int qs = column >> 3;
                    if (qs >= live) continue;
                    token = row0 + qs;
                    if (token >= window.rows) continue;
                    head = kv_head * group + (column & 7);
                } else {
                    token = row0 + local_row;
                    if (token >= window.rows) continue;
                    head = first_head + rb;
                }
                const int64_t q_base = (int64_t(token) * heads + head) * 2 * kHeadTile;
                const int64_t out_base = (int64_t(token) * heads + head) * kHeadTile;
                const float gate = q[q_base + kHeadTile + d];
                const float denom = inv[e];
                const float value = denom > 0.0f ? acc[rb][t][e] / denom : 0.0f;
                out[out_base + d] = value * gate_activation(gate, YUUKA_GATE_SIGMOID);
            }
        }
    }
#else
    (void)q; (void)keys; (void)values; (void)out; (void)table; (void)selected;
    (void)heads; (void)kv_heads; (void)budget; (void)scale; (void)window;
#endif
}

__device__ __forceinline__ void load_f16x4(float * dst, const void * pool, int64_t offset) {
    const uint2 packed = static_cast<const uint2 *>(pool)[offset / 4];
    const float2 lo = __half22float2(__builtin_bit_cast(__half2, packed.x));
    const float2 hi = __half22float2(__builtin_bit_cast(__half2, packed.y));
    dst[0] = lo.x;
    dst[1] = lo.y;
    dst[2] = hi.x;
    dst[3] = hi.y;
}

__global__ void attention(const float * q_gated, const void * keys, const void * values,
                           float * out, const int32_t * table, const int32_t * selected,
                           float * partial, SparseAttention shape, QSAWindow window) {
    const int dim = shape.dim;
    const int64_t group_index = int64_t(blockIdx.x) / shape.dim_tiles;
    const int group = shape.heads / shape.kv_heads;
    const int row = int(group_index / shape.head_tiles / shape.kv_heads);
    const int64_t position = start_position(window) + row;
    if (position >= window.capacity) return;
    const int kv_head = int((group_index / shape.head_tiles) % shape.kv_heads);
    const int head0 = int(group_index % shape.head_tiles) * shape.waves;
    const int warp = threadIdx.x / kWave;
    const int lane = threadIdx.x % kWave;
    const int64_t head = int64_t(kv_head) * group + head0 + warp;
    const bool active = head0 + warp < group;
    const int d_out = int(blockIdx.x % shape.dim_tiles) * kHeadTile;
    const int64_t head_row = int64_t(row) * shape.heads + head;
    const float * q = active ? q_gated + head_row * 2 * dim : nullptr;

    const int visible = int(position + 1);
    const int full = visible / window.ratio;
    const int selected_tokens = min(full, shape.budget) * window.ratio;
    const int total = selected_tokens + visible % window.ratio;
    const int split = int(blockIdx.y);
    const int splits = int(gridDim.y);
    const int begin = int(int64_t(total) * split / splits);
    const int end = int(int64_t(total) * (split + 1) / splits);
    selected += int64_t(row) * shape.budget;
    const int64_t kv_dim = int64_t(shape.kv_heads) * dim;
    const int64_t kv_column = int64_t(kv_head) * dim;
    __shared__ float tile_k[kKeyTile][kHeadTile + 1];
    __shared__ float tile_v[kKeyTile][kHeadTile + 1];
    const uintptr_t pools = reinterpret_cast<uintptr_t>(keys) | reinterpret_cast<uintptr_t>(values);
    const bool vector_kv = window.dtype == YUUKA_DTYPE_F16 && kv_dim % 4 == 0 &&
        kv_column % 4 == 0 && pools % alignof(uint2) == 0;
    constexpr int kLaneValues = kHeadTile / kWave;
    float acc[kLaneValues] = {};
    float max_score = -INFINITY, sum_exp = 0.0f;

    for (int64_t first = begin; first < end; first += kKeyTile) {
        const int count = min(kKeyTile, int(end - first));
        float dots[kKeyTile] = {};
        // All query heads for this KV head share the staged key/value tile.
        // Additional K tiles keep the same layout when the head exceeds 256.
        for (int64_t k0 = 0; k0 < dim; k0 += kHeadTile) {
            const int width = min(kHeadTile, int(dim - k0));
            if (vector_kv && width == kHeadTile) {
                // Broadcast one address per key within each wave. The loop
                // bound is a multiple of the wave size, including tail tiles.
                const int64_t physical = lane < count
                    ? selected_row(selected, table, int(first + lane), selected_tokens, full, window) : 0;
                constexpr int kVectors = kHeadTile / 4;
                for (int i = threadIdx.x; i < count * kVectors; i += blockDim.x) {
                    const int t = i / kVectors, d = (i % kVectors) * 4;
                    const int64_t offset = __shfl(physical, t) * kv_dim + kv_column + k0 + d;
                    load_f16x4(tile_k[t] + d, keys, offset);
                    if (k0 == d_out) load_f16x4(tile_v[t] + d, values, offset);
                }
            } else {
                for (int i = threadIdx.x; i < count * width; i += blockDim.x) {
                    const int t = i / width, d = i % width;
                    const int64_t physical = selected_row(
                        selected, table, int(first + t), selected_tokens, full, window);
                    tile_k[t][d] = kv_load(keys, window.dtype, physical, kv_column + k0 + d, kv_dim);
                    if (k0 == d_out) {
                        tile_v[t][d] = kv_load(values, window.dtype, physical, kv_column + k0 + d, kv_dim);
                    }
                }
            }
            __syncthreads();
            if (active) {
                for (int d = lane; d < width; d += kWave) {
                    const float query = q[k0 + d];
                    for (int t = 0; t < count; ++t) dots[t] += query * tile_k[t][d];
                }
            }
            if (k0 + kHeadTile < dim) __syncthreads();
        }
        if (active) {
            for (int t = 0; t < count; ++t) {
                const float score = warp_reduce_sum(dots[t]) * shape.scale;
                const float next_max = fmaxf(max_score, score);
                const float keep = expf(max_score - next_max);
                const float add = expf(score - next_max);
                sum_exp = keep * sum_exp + add;
                max_score = next_max;
                #pragma unroll
                for (int j = 0; j < kLaneValues; ++j) {
                    const int d = lane + j * kWave;
                    if (int64_t(d_out) + d < dim) acc[j] = keep * acc[j] + add * tile_v[t][d];
                }
            }
        }
        __syncthreads();
    }

    if (!active) return;
    float * dst = partial == nullptr ? out + head_row * dim
        : partial + (int64_t(split) * shape.heads + head) * (int64_t(dim) + 2);
    for (int j = 0; j < kLaneValues; ++j) {
        const int64_t d = int64_t(d_out) + lane + j * kWave;
        if (d < dim) {
            dst[d] = partial != nullptr ? acc[j]
                : acc[j] / sum_exp * gate_activation(q[dim + d], YUUKA_GATE_SIGMOID);
        }
    }
    if (partial != nullptr && d_out == 0 && lane == 0) {
        dst[dim] = max_score;
        dst[int64_t(dim) + 1] = sum_exp;
    }
}

__global__ void attention_merge(const float * partial, const float * q, float * out,
                                 int heads, int dim, QSAWindow window) {
    if (start_position(window) >= window.capacity) return;
    const int head = blockIdx.x;
    const int64_t stride = int64_t(dim) + 2;
    partial += int64_t(head) * stride;
    q += (int64_t(2) * head + 1) * dim;
    out += int64_t(head) * dim;
    float maximum = -INFINITY;
    for (unsigned s = 0; s < YUUKA_QSA_DECODE_SPLITS; ++s) {
        maximum = fmaxf(maximum, partial[int64_t(s) * heads * stride + dim]);
    }
    float total = 0.0f;
    float weights[YUUKA_QSA_DECODE_SPLITS];
    for (unsigned s = 0; s < YUUKA_QSA_DECODE_SPLITS; ++s) {
        const float * row = partial + int64_t(s) * heads * stride;
        weights[s] = row[int64_t(dim) + 1] == 0.0f ? 0.0f : expf(row[dim] - maximum);
        total += weights[s] * row[int64_t(dim) + 1];
    }
    for (int64_t d = threadIdx.x; d < dim; d += blockDim.x) {
        float sum = 0.0f;
        for (unsigned s = 0; s < YUUKA_QSA_DECODE_SPLITS; ++s) {
            sum += partial[int64_t(s) * heads * stride + d] * weights[s];
        }
        out[d] = sum / total * gate_activation(q[d], YUUKA_GATE_SIGMOID);
    }
}

} // namespace

namespace yuuka {

hipError_t launch_qsa_indexer_write(const float * raw, const float * weight, float * tail,
                                     void * pool, const int32_t * table, int dim, int rot,
                                     float eps, float rope_base, QSAWindow window,
                                     hipStream_t stream) {
    const unsigned blocks = (int64_t(window.rows) + window.ratio - 1) / window.ratio;
    indexer_write<<<blocks, kThreads, 0, stream>>>(raw, weight, tail, pool, table, dim, rot,
                                                  eps, rope_base, window);
    hipError_t error = hipGetLastError();
    if (error != hipSuccess || window.rows == 1) return error;
    indexer_tail<<<1, kThreads, 0, stream>>>(raw, tail, dim, window);
    return hipGetLastError();
}

hipError_t launch_qsa_select(const float * queries, const void * pool, const int32_t * table,
                              int32_t * selected, float * scratch, int heads, int dim,
                              int budget, int strip_rows, QSAWindow window, hipStream_t stream) {
    for (int row = 0; row < window.rows;) {
        const int strip = std::min({strip_rows, window.rows - row, 65535});
        const int full = window.dynamic != nullptr ? window.capacity / window.ratio
            : (int64_t(window.position) + window.displacement + row + strip) / window.ratio;
        // Two or more rows share the staged key tile, so the depth-2/3 verify
        // blocks also reuse each compressed key across rows instead of taking
        // the per-row scalar scorer.
        const bool tiled = window.dynamic == nullptr && window.dtype == YUUKA_DTYPE_F16 &&
                dim == kScoreWidth && heads == 4 && strip >= 2 &&
                unsigned((full - 1) / kScoreTileKeys + 1) <= UINT32_MAX / kThreads &&
                (reinterpret_cast<uintptr_t>(pool) | reinterpret_cast<uintptr_t>(queries)) % 16 == 0;
        if (full > budget) {
            if (tiled) {
                const unsigned key_tiles = (full - 1) / kScoreTileKeys + 1;
                const auto * q = reinterpret_cast<const float4 *>(queries);
                const auto * keys = reinterpret_cast<const uint4 *>(pool);
#if defined(YUUKA_QSA_WAVE_SCORES)
                if (strip >= kWaveScoreRows && window.ratio == 4) {
                    const dim3 grid(key_tiles, (strip - 1) / kWaveScoreRows + 1);
                    indexer_scores_full_wave_f16<<<grid, kThreads, 0, stream>>>(
                        q, keys, table, scratch, budget, row, strip, full, window);
                } else
#endif
                {
                    const dim3 grid(key_tiles, (strip - 1) / kScoreTileRows + 1);
                    indexer_scores_tiled_f16<<<grid, kThreads, 0, stream>>>(
                        q, keys, table, scratch, budget, row, strip, full, window);
                }
            } else {
                const unsigned chunks = std::min(256, (full - 1) / kThreads + 1);
                indexer_scores<<<dim3(chunks, strip), kThreads, 0, stream>>>(
                    queries, pool, table, scratch, heads, dim, budget, row, window);
            }
            const hipError_t error = hipGetLastError();
            if (error != hipSuccess) return error;
        }
        if (tiled && full > budget) {
            indexer_select<true><<<strip, kThreads, 0, stream>>>(scratch, selected, budget, row, window);
        } else {
            indexer_select<><<<strip, kThreads, 0, stream>>>(scratch, selected, budget, row, window);
        }
        const hipError_t error = hipGetLastError();
        if (error != hipSuccess) return error;
        row += strip;
    }
    return hipSuccess;
}

// launch_qsa_scalar_attention is the QSA kernel for one row per block: it tiles
// keys but not query rows, so every row reads its selected window. It serves
// decode, the head groups the WMMA routes do not cover, and the chunks that
// cross the pool capacity.
static hipError_t launch_qsa_scalar_attention(const float * q, const void * keys,
                                        const void * values, float * out,
                                        const int32_t * table, const int32_t * selected,
                                        float * scratch, int heads, int kv_heads, int dim,
                                        int budget, float scale, QSAWindow window,
                                        hipStream_t stream) {
    const int group = heads / kv_heads;
    const int head_tiles = (group - 1) / kHeadsPerBlock + 1;
    const int dim_tiles = (dim - 1) / kHeadTile + 1;
    const int waves = std::min(kHeadsPerBlock, group);
    const int64_t blocks = int64_t(window.rows) * kv_heads * head_tiles * dim_tiles;
    if (blocks > INT32_MAX) return hipErrorInvalidConfiguration;
    const SparseAttention shape{heads, kv_heads, dim, budget, head_tiles, dim_tiles, waves, scale};
    const unsigned splits = scratch == nullptr ? 1 : YUUKA_QSA_DECODE_SPLITS;
    attention<<<dim3(static_cast<unsigned>(blocks), splits), waves * kWave, 0, stream>>>(
        q, keys, values, out, table, selected, scratch, shape, window);
    const hipError_t error = hipGetLastError();
    if (error != hipSuccess || scratch == nullptr) return error;
    attention_merge<<<heads, kThreads, 0, stream>>>(scratch, q, out, heads, dim, window);
    return hipGetLastError();
}

// launch_sparse_attention_group runs the sparse WMMA kernel for the query-head
// group of one KV head.
template <uint32_t DType, bool DirectK = false>
hipError_t launch_sparse_attention_group(
    const float * q, const void * keys, const void * values, float * out,
    const int32_t * table, const int32_t * selected, int heads, int kv_heads,
    int budget, float scale, QSAWindow window, int group, hipStream_t stream) {
    const dim3 grid(kv_heads, window.rows);
    if (group == kSparseHeads8) {
        attention_sparse_wmma<DType, DirectK, kSparseHeads8>
            <<<grid, kSparseThreads, 0, stream>>>(q, keys, values, out, table,
                                                  selected, heads, kv_heads,
                                                  budget, scale, window);
    } else {
        attention_sparse_wmma<DType, DirectK, kHeadsPerBlock>
            <<<grid, kSparseThreads, 0, stream>>>(q, keys, values, out, table,
                                                  selected, heads, kv_heads,
                                                  budget, scale, window);
    }
    return hipGetLastError();
}

// launch_sparse_attention_packed runs the four-query packed tile. It needs
// the full eight-head GQA group, a 256-wide head, ratio four, and an F16
// pool; the launcher validates those before selecting it.
#if defined(YUUKA_QSA_PACKED)
template <uint32_t DType>
hipError_t launch_sparse_attention_packed(
    const float * q, const void * keys, const void * values, float * out,
    const int32_t * table, const int32_t * selected, int heads, int kv_heads,
    int budget, float scale, QSAWindow window, hipStream_t stream) {
    const unsigned groups = (window.rows + kPackedQueries - 1) / kPackedQueries;
    const dim3 grid(kv_heads, groups);
    attention_sparse_wmma_packed<DType><<<grid, kPackedThreads, 0, stream>>>(
        q, keys, values, out, table, selected, heads, kv_heads, budget, scale,
        window);
    return hipGetLastError();
}

// launch_qsa_pipe_f16 runs the P5.3 software-pipelined packed tile. sparse
// selects the four-query union schedule; otherwise the 16-query by two-head
// dense causal schedule is used. The launcher validates the 8:1 F16 256-wide
// ratio-four shape and pool alignment before selecting it.
hipError_t launch_qsa_pipe_f16(
    const float * q, const void * keys, const void * values, float * out,
    const int32_t * table, const int32_t * selected, int heads, int kv_heads,
    int budget, float scale, QSAWindow window, hipStream_t stream, bool sparse) {
    if (sparse) {
        const unsigned groups = (window.rows + kPackedQueries - 1) / kPackedQueries;
        const dim3 grid(kv_heads, groups);
        attention_wmma_pipe_f16<true><<<grid, kPackedThreads, 0, stream>>>(
            q, keys, values, out, table, selected, heads, kv_heads, budget,
            scale, window);
    } else {
        const int group = heads / kv_heads;
        const unsigned query_groups =
            (window.rows + kPipeQueryRowsDense - 1) / kPipeQueryRowsDense;
        const dim3 grid(query_groups, kv_heads * (group / kPipeHeadsDense));
        attention_wmma_pipe_f16<false><<<grid, kPackedThreads, 0, stream>>>(
            q, keys, values, out, table, selected, heads, kv_heads, budget,
            scale, window);
    }
    return hipGetLastError();
}
#endif

hipError_t launch_qsa_attention(const float * q, const void * keys, const void * values,
                                 float * out, const int32_t * table, const int32_t * selected,
                                 float * scratch, int heads, int kv_heads, int dim, int budget,
                                 float scale, QSAWindow window, hipStream_t stream,
                                 bool allow_sparse, bool prefer_packed, bool legacy,
                                 bool dense_split) {
#if !defined(YUUKA_QSA_PACKED)
    (void)prefer_packed;
    (void)legacy;
    (void)dense_split;
#endif
    if (scratch == nullptr && window.dynamic == nullptr && window.rows > 1) {
        const int64_t start = int64_t(window.position) + window.displacement;
        const int64_t end_visible = start + window.rows;
        // The selector returns every completed block when they fit in budget.
        // WMMA's vector loads also require more alignment than scalar QSA.
        const size_t pool_alignment = window.dtype == YUUKA_DTYPE_F32 ? alignof(float4) :
            window.dtype == YUUKA_DTYPE_F16 ? alignof(uint2) : alignof(uint16_t);
        const uintptr_t pools = reinterpret_cast<uintptr_t>(keys) | reinterpret_cast<uintptr_t>(values);
        if (end_visible <= window.capacity && end_visible / window.ratio <= budget &&
            int64_t(heads) * dim * 2 <= INT32_MAX && pools % pool_alignment == 0 &&
            attention_wmma_supported(heads, kv_heads, dim, window.block_size,
                                     window.dtype, /*allow_ratio12=*/true) &&
            attention_wmma_preferred(window.rows, int(start), window.dtype)) {
#if defined(YUUKA_QSA_PACKED)
            const int group = heads / kv_heads;
            if (!legacy && allow_sparse && group == kSparseHeads8 &&
                window.dtype == YUUKA_DTYPE_F16 && dim == kHeadTile &&
                window.ratio == 4 && window.rows >= 64 &&
                pools % alignof(uint4) == 0 &&
                reinterpret_cast<uintptr_t>(q) % alignof(float4) == 0) {
                return launch_qsa_pipe_f16(
                    q, keys, values, out, table, selected, heads, kv_heads,
                    budget, scale, window, stream, /*sparse=*/false);
            }
#endif
            return launch_attention_prefill_paged_wmma_f32(
                out, q, keys, values, table, window.block_size, kv_heads, heads,
                dim, kv_heads * dim, window.rows, int(start), scale, window.dtype,
                /*dense=*/0, stream, /*allow_ratio12=*/true);
        }
        // A window that crosses the selection budget splits into the
        // pre-budget rows, which attend every visible key through the dense
        // tile, and the remaining rows, which take the sparse packed tile.
        // The dense boundary is the token budget (budget blocks times ratio),
        // so each row's key sweep and rounding do not depend on where the
        // prefill chunk boundaries fall. Both sub-launches reuse the P5.3
        // pipeline tiles; the unsplit route keeps the whole-window choice.
        const int group = heads / kv_heads;
#if defined(YUUKA_QSA_PACKED)
        if (dense_split && !legacy && allow_sparse && group == kSparseHeads8 &&
            window.dtype == YUUKA_DTYPE_F16 && dim == kHeadTile && window.ratio == 4 &&
            window.rows >= 128 && window.rows <= 65535 &&
            budget <= kPackedBudget && end_visible <= window.capacity &&
            pools % alignof(uint4) == 0 &&
            reinterpret_cast<uintptr_t>(q) % alignof(float4) == 0) {
            const int64_t token_budget = int64_t(budget) * window.ratio;
            const int64_t dense_rows = start < token_budget
                ? std::min<int64_t>(window.rows, token_budget - start) : 0;
            const int64_t sparse_rows = window.rows - dense_rows;
            const int64_t blocks = (int64_t(window.capacity) + window.ratio - 1) /
                                   window.ratio;
            if (dense_rows >= 64 && sparse_rows >= 64 &&
                blocks < (int64_t(1) << 28)) {
                const int64_t q_stride = int64_t(heads) * 2 * dim;
                const int64_t out_stride = int64_t(heads) * dim;
                QSAWindow sparse_window = window;
                sparse_window.rows = int(sparse_rows);
                sparse_window.displacement += uint32_t(dense_rows);
                const float * sparse_q = q + dense_rows * q_stride;
                float * sparse_out = out + dense_rows * out_stride;
                const int32_t * sparse_selected = selected + dense_rows * budget;
                const unsigned groups =
                    static_cast<unsigned>((sparse_rows + kPackedQueries - 1) / kPackedQueries);
                attention_wmma_pipe_f16<true><<<dim3(kv_heads, groups), kPackedThreads, 0,
                                                stream>>>(
                    sparse_q, keys, values, sparse_out, table, sparse_selected, heads,
                    kv_heads, budget, scale, sparse_window);
                hipError_t error = hipGetLastError();
                if (error != hipSuccess) return error;
                QSAWindow dense_window = window;
                dense_window.rows = int(dense_rows);
                const unsigned query_groups =
                    static_cast<unsigned>((dense_rows + kPipeQueryRowsDense - 1) /
                                          kPipeQueryRowsDense);
                attention_wmma_pipe_f16<false>
                    <<<dim3(query_groups, kv_heads * (group / kPipeHeadsDense)),
                       kPackedThreads, 0, stream>>>(
                        q, keys, values, out, table, selected, heads, kv_heads,
                        budget, scale, dense_window);
                return hipGetLastError();
            }
        }
#endif
        // One row per block over every query head of a KV head. The 12:1 group
        // has had the measured sparse WMMA tile; the 8:1 group takes it only
        // when the caller selects the numerically drifting fast tier, because
        // the bitwise reference keeps the scalar arithmetic. Any other group
        // and the first-eviction boundary stay on the scalar route, and a chunk
        // whose last row is the first to evict keeps it too.
        const bool sparse_group =
            group == kHeadsPerBlock || (group == kSparseHeads8 && allow_sparse);
        // The packed four-query tile is the measured 8:1 schedule for prefill
        // chunks and for the small speculative-verify row blocks (gated by the
        // fast tier and the packed-tile opt-out). Other small row blocks keep
        // the scalar route.
        const bool verify_packed = allow_sparse && prefer_packed && group == kSparseHeads8 &&
            window.rows >= 2;
        if (end_visible <= window.capacity && end_visible > (int64_t(budget) + 1) * 4 &&
            (window.rows >= 64 || verify_packed) && window.rows <= 65535 && window.ratio == 4 &&
            dim == kHeadTile && sparse_group &&
            int64_t(heads) * dim * 2 <= INT32_MAX &&
            reinterpret_cast<uintptr_t>(q) % alignof(float4) == 0) {
#if defined(YUUKA_QSA_PACKED)
            // The packed tile keeps the four query rows' masks in one union and
            // halves the padded matrix work, so the 8:1 group prefers it. The
            // production route software-pipelines the key sweep; the legacy
            // route keeps the pre-P5.3 four-query tile for A/B measurement.
            if (prefer_packed && group == kSparseHeads8 &&
                window.dtype == YUUKA_DTYPE_F16 && budget <= kPackedBudget &&
                pools % alignof(uint4) == 0 &&
                int64_t(heads) * dim * 2 <= INT32_MAX) {
                const int64_t blocks = (int64_t(window.capacity) + window.ratio - 1) /
                                       window.ratio;
                if (!legacy && blocks < (int64_t(1) << 28)) {
                    return launch_qsa_pipe_f16(
                        q, keys, values, out, table, selected, heads, kv_heads,
                        budget, scale, window, stream, /*sparse=*/true);
                }
                return launch_sparse_attention_packed<YUUKA_DTYPE_F16>(
                    q, keys, values, out, table, selected, heads, kv_heads, budget,
                    scale, window, stream);
            }
#endif
            if (window.dtype == YUUKA_DTYPE_F16 && pools % alignof(uint4) == 0) {
                return launch_sparse_attention_group<YUUKA_DTYPE_F16, true>(
                    q, keys, values, out, table, selected, heads, kv_heads, budget,
                    scale, window, group, stream);
            }
            if (window.dtype == YUUKA_DTYPE_F32 && pools % alignof(float4) == 0) {
                return launch_sparse_attention_group<YUUKA_DTYPE_F32>(
                    q, keys, values, out, table, selected, heads, kv_heads, budget,
                    scale, window, group, stream);
            }
            if (window.dtype == YUUKA_DTYPE_Q8_0 && pools % alignof(uint16_t) == 0) {
                return launch_sparse_attention_group<YUUKA_DTYPE_Q8_0>(
                    q, keys, values, out, table, selected, heads, kv_heads, budget,
                    scale, window, group, stream);
            }
        }
    }
    return launch_qsa_scalar_attention(q, keys, values, out, table, selected, scratch,
                                        heads, kv_heads, dim, budget, scale, window, stream);
}

#if defined(YUUKA_TEST_QSA_SPARSE_F16)
hipError_t qsa_sparse_f16_lds_for_test(size_t & direct, size_t & staged) {
    hipFuncAttributes attr{};
    const auto * direct_kernel = reinterpret_cast<const void *>(attention_sparse_wmma<YUUKA_DTYPE_F16, true>);
    hipError_t error = hipFuncGetAttributes(&attr, direct_kernel);
    if (error != hipSuccess) return error;
    direct = attr.sharedSizeBytes;
    const auto * staged_kernel = reinterpret_cast<const void *>(attention_sparse_wmma<YUUKA_DTYPE_F16>);
    error = hipFuncGetAttributes(&attr, staged_kernel);
    if (error != hipSuccess) return error;
    staged = attr.sharedSizeBytes;
    return hipSuccess;
}

hipError_t launch_qsa_sparse_f16_staged_for_test(
    const float * q, const void * keys, const void * values, float * out,
    const int32_t * table, const int32_t * selected, int heads, int kv_heads,
    int budget, float scale, QSAWindow window, hipStream_t stream) {
    const dim3 grid(kv_heads, window.rows);
    attention_sparse_wmma<YUUKA_DTYPE_F16><<<grid, kSparseThreads, 0, stream>>>(
        q, keys, values, out, table, selected, heads, kv_heads, budget, scale, window);
    return hipGetLastError();
}

hipError_t launch_qsa_sparse_f16_direct8_for_test(
    const float * q, const void * keys, const void * values, float * out,
    const int32_t * table, const int32_t * selected, int heads, int kv_heads,
    int budget, float scale, QSAWindow window, hipStream_t stream) {
    const dim3 grid(kv_heads, window.rows);
    attention_sparse_wmma<YUUKA_DTYPE_F16, true, kSparseHeads8>
        <<<grid, kSparseThreads, 0, stream>>>(q, keys, values, out, table,
                                              selected, heads, kv_heads, budget,
                                              scale, window);
    return hipGetLastError();
}

hipError_t qsa_packed_f16_attrs_for_test(int & registers, size_t & lds,
                                          int & blocks) {
    hipFuncAttributes attr{};
    const auto * packed = reinterpret_cast<const void *>(
        attention_sparse_wmma_packed<YUUKA_DTYPE_F16>);
    hipError_t error = hipFuncGetAttributes(&attr, packed);
    if (error != hipSuccess) return error;
    registers = attr.numRegs;
    lds = attr.sharedSizeBytes;
    void (*fn)(const float *, const void *, const void *, float *,
               const int32_t *, const int32_t *, int, int, int, float,
               QSAWindow) = attention_sparse_wmma_packed<YUUKA_DTYPE_F16>;
    error = hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn,
                                                         kPackedThreads, 0);
    return error;
}

// launch_qsa_packed_f16_for_test runs the four-query packed tile directly so a
// test can hold it to the single-row tile on the same inputs.
hipError_t launch_qsa_packed_f16_for_test(
    const float * q, const void * keys, const void * values, float * out,
    const int32_t * table, const int32_t * selected, int heads, int kv_heads,
    int budget, float scale, QSAWindow window, hipStream_t stream) {
#if defined(YUUKA_QSA_PACKED)
    return launch_sparse_attention_packed<YUUKA_DTYPE_F16>(
        q, keys, values, out, table, selected, heads, kv_heads, budget, scale,
        window, stream);
#else
    (void)q; (void)keys; (void)values; (void)out; (void)table; (void)selected;
    (void)heads; (void)kv_heads; (void)budget; (void)scale; (void)window;
    (void)stream;
    return hipErrorNotSupported;
#endif
}

// qsa_pipe_f16_attrs_for_test reports the resource usage and occupancy of the
// P5.3 software-pipelined dense or sparse QSA kernel.
hipError_t qsa_pipe_f16_attrs_for_test(bool sparse, int & registers, size_t & lds,
                                        int & blocks) {
#if defined(YUUKA_QSA_PACKED)
    hipFuncAttributes attr{};
    if (sparse) {
        const auto * kernel = reinterpret_cast<const void *>(
            attention_wmma_pipe_f16<true>);
        hipError_t error = hipFuncGetAttributes(&attr, kernel);
        if (error != hipSuccess) return error;
        registers = attr.numRegs;
        lds = attr.sharedSizeBytes;
        void (*fn)(const float *, const void *, const void *, float *,
                   const int32_t *, const int32_t *, int, int, int, float,
                   QSAWindow) = attention_wmma_pipe_f16<true>;
        return hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn,
                                                            kPackedThreads, 0);
    }
    const auto * kernel = reinterpret_cast<const void *>(
        attention_wmma_pipe_f16<false>);
    hipError_t error = hipFuncGetAttributes(&attr, kernel);
    if (error != hipSuccess) return error;
    registers = attr.numRegs;
    lds = attr.sharedSizeBytes;
    void (*fn)(const float *, const void *, const void *, float *,
               const int32_t *, const int32_t *, int, int, int, float,
               QSAWindow) = attention_wmma_pipe_f16<false>;
    return hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn,
                                                        kPackedThreads, 0);
#else
    (void)sparse; (void)registers; (void)lds; (void)blocks;
    return hipErrorNotSupported;
#endif
}
#endif

} // namespace yuuka
