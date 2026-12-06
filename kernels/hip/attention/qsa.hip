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

template <uint32_t DType>
__device__ __forceinline__ void stage_sparse_kv(SparseTile & tile,
                                                const void * pool, const int64_t * physical,
                                                int count, int64_t column, int64_t kv_dim) {
    constexpr int kVec = DType == YUUKA_DTYPE_F16 ? 8 : 4;
    constexpr int kVectors = kHeadTile / kVec;
    for (int i = threadIdx.x; i < kSparseKeys * kVectors; i += kSparseThreads) {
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

// Transpose pairs of keys into words so PV reads eight LDS words per lane.
// The same allocation holds the row-major key tile before softmax.
template <uint32_t DType>
__device__ __forceinline__ void stage_sparse_values(SparseTile & tile, const void * pool,
    const int64_t * physical, int count, int64_t column, int64_t kv_dim) {
    static_assert(sizeof(SparseTile) == (kSparseKeys / 2) * kHeadTile * sizeof(uint32_t));
    auto * words = reinterpret_cast<uint32_t *>(tile);
    for (int i = threadIdx.x; i < (kSparseKeys / 2) * (kHeadTile / 4); i += kSparseThreads) {
        const int pair = i / (kHeadTile / 4);
        const int d = i % (kHeadTile / 4) * 4;
        const int key = 2 * pair;
        const uint2 a = key < count
            ? sparse_packed4<DType>(pool, physical[key], column + d, kv_dim) : uint2{};
        const uint2 b = key + 1 < count
            ? sparse_packed4<DType>(pool, physical[key + 1], column + d, kv_dim) : uint2{};
        *reinterpret_cast<uint4 *>(words + sparse_value_offset(pair, d)) = make_uint4(
            (a.x & 0xffffu) | (b.x << 16), (a.x >> 16) | (b.x & 0xffff0000u),
            (a.y & 0xffffu) | (b.y << 16), (a.y >> 16) | (b.y & 0xffff0000u));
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
        const bool tiled = window.dynamic == nullptr && window.dtype == YUUKA_DTYPE_F16 &&
                dim == kScoreWidth && heads == 4 && strip >= 4 &&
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
hipError_t launch_qsa_scalar_attention(const float * q, const void * keys,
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

hipError_t launch_qsa_attention(const float * q, const void * keys, const void * values,
                                 float * out, const int32_t * table, const int32_t * selected,
                                 float * scratch, int heads, int kv_heads, int dim, int budget,
                                 float scale, QSAWindow window, hipStream_t stream,
                                 bool allow_sparse) {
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
            return launch_attention_prefill_paged_wmma_f32(
                out, q, keys, values, table, window.block_size, kv_heads, heads,
                dim, kv_heads * dim, window.rows, int(start), scale, window.dtype,
                /*dense=*/0, stream, /*allow_ratio12=*/true);
        }
        // One row per block over every query head of a KV head. The 12:1 group
        // has had the measured sparse WMMA tile; the 8:1 group takes it only
        // when the caller selects the numerically drifting fast tier, because
        // the bitwise reference keeps the scalar arithmetic. Any other group
        // and the first-eviction boundary stay on the scalar route, and a chunk
        // whose last row is the first to evict keeps it too.
        const int group = heads / kv_heads;
        const bool sparse_group =
            group == kHeadsPerBlock || (group == kSparseHeads8 && allow_sparse);
        if (end_visible <= window.capacity && end_visible > (int64_t(budget) + 1) * 4 &&
            window.rows >= 64 && window.rows <= 65535 && window.ratio == 4 &&
            dim == kHeadTile && sparse_group &&
            int64_t(heads) * dim * 2 <= INT32_MAX &&
            reinterpret_cast<uintptr_t>(q) % alignof(float4) == 0) {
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

// launch_qsa_scalar_for_test bypasses the prefill dispatch so a test can hold
// the scalar route to the same inputs as the sparse WMMA route.
hipError_t launch_qsa_scalar_for_test(
    const float * q, const void * keys, const void * values, float * out,
    const int32_t * table, const int32_t * selected, int heads, int kv_heads,
    int dim, int budget, float scale, QSAWindow window, hipStream_t stream) {
    return launch_qsa_scalar_attention(q, keys, values, out, table, selected, nullptr,
                                       heads, kv_heads, dim, budget, scale, window,
                                       stream);
}
#endif

} // namespace yuuka
