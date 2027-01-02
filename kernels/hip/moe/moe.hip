#include "../common.cuh"
#include "../iq_decode.cuh"
#include "../quant.cuh"
#include "../yuuka_kernels.h"
// The MoE work-tile layout helper and its descriptor types are part of
// the public C ABI, so this TU needs the ABI header as well.
#include "yuuka_hip.h"

#include <type_traits>

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
// One warp decodes eight weight values per lane per K step, so a step covers
// 256 values of the packed row and costs one codebook fetch per lane.
constexpr int kLaneValues = 8;
constexpr int kStepK = 32 * kLaneValues;
// Assignments that share one decoded weight span. The tile bounds the decode
// work of one expert row to count/kTile spans and keeps the accumulators of the
// tile in registers. It is the measured lever at these shapes, because the
// expert stage is limited by the per-value codebook decode, but it costs
// registers: the eight-value IQ span decoders afford a tile of eight, while the
// scalar decoder of the general dtypes is larger and measures better at four.
constexpr int kAssignTileIQ = 8;
constexpr int kAssignTileGeneric = 4;
// Output rows one warp owns. Tiling output rows trades activation traffic for
// registers and measured neutral at a tile of four on a 128-row chunk, so the
// selected form keeps one row per warp.
constexpr int kRowsPerWarp = 1;
constexpr int kRowsPerBlock = kWarps * kRowsPerWarp;
constexpr float kMasked = -INFINITY;

// moe_packed_value decodes element index of one packed expert weight row. It is
// the scalar path: eight general matvec dtypes plus the IQ2/IQ3 codebooks that
// only the MoE kernels and yuuka_dequant_f16 read. The span decoders below
// cover the IQ codebooks eight values at a time; the scalar form stays for the
// tails and for the dtypes without a span decoder.
__device__ __forceinline__ float moe_packed_value(uint32_t dtype,
                                                  const uint8_t * row,
                                                  int64_t index) {
    switch (dtype) {
    case YUUKA_DTYPE_IQ2_XXS:
        return yuuka_iq::iq2xxs_value(row + (index / 256) * 66, static_cast<int>(index % 256));
    case YUUKA_DTYPE_IQ2_XS:
        return yuuka_iq::iq2xs_value(row + (index / 256) * 74, static_cast<int>(index % 256));
    case YUUKA_DTYPE_IQ2_S:
        return yuuka_iq::iq2s_value(row + (index / 256) * 82, static_cast<int>(index % 256));
    case YUUKA_DTYPE_IQ1_M:
        return yuuka_iq::iq1m_value(row + (index / 256) * 56, static_cast<int>(index % 256));
    case YUUKA_DTYPE_IQ3_S:
        return yuuka_iq::iq3s_value(row + (index / 256) * 110, static_cast<int>(index % 256));
    case YUUKA_DTYPE_IQ3_XXS:
        return yuuka_iq::iq3xxs_value(row + (index / 256) * 98, static_cast<int>(index % 256));
    case YUUKA_DTYPE_Q2_0:
        return yuuka_iq::q2_0_value(row + (index / 64) * 18, static_cast<int>(index % 64));
    default:
        return packed_value(dtype, row, index);
    }
}

// MoeCodebook selects the compile-time decode form of a launch. Generic keeps
// the runtime dtype, so the eight general matvec dtypes share one
// instantiation.
enum class MoeCodebook { Generic, IQ1M, IQ2XS, IQ2XXS, IQ2S, IQ3S, IQ3XXS, IQ4NL, IQ4XS, Q2_0 };

// moe_span8 decodes the eight values that start at base, which must be a
// multiple of eight and inside the row. The IQ forms fetch one codebook entry
// (two for IQ3_S) for the whole span instead of one per value.
template <MoeCodebook kCodebook>
__device__ __forceinline__ void moe_span8(uint32_t dtype, const uint8_t * row,
                                          int64_t base, float (&out)[kLaneValues]) {
    if constexpr (kCodebook == MoeCodebook::IQ1M) {
        yuuka_iq::iq1m_span8(row + (base / 256) * 56, static_cast<int>(base % 256), out);
    } else if constexpr (kCodebook == MoeCodebook::IQ2XS) {
        yuuka_iq::iq2xs_span8(row + (base / 256) * 74, static_cast<int>(base % 256), out);
    } else if constexpr (kCodebook == MoeCodebook::IQ2XXS) {
        yuuka_iq::iq2xxs_span8(row + (base / 256) * 66, static_cast<int>(base % 256), out);
    } else if constexpr (kCodebook == MoeCodebook::IQ2S) {
        yuuka_iq::iq2s_span8(row + (base / 256) * 82, static_cast<int>(base % 256), out);
    } else if constexpr (kCodebook == MoeCodebook::IQ3S) {
        yuuka_iq::iq3s_span8(row + (base / 256) * 110, static_cast<int>(base % 256), out);
    } else if constexpr (kCodebook == MoeCodebook::IQ3XXS) {
        yuuka_iq::flash_span8<YUUKA_DTYPE_IQ3_XXS>(row + (base / 256) * 98, base % 256, out);
    } else if constexpr (kCodebook == MoeCodebook::IQ4NL) {
        yuuka_iq::flash_span8<YUUKA_DTYPE_IQ4_NL>(row + (base / 32) * 18, base % 32, out);
    } else if constexpr (kCodebook == MoeCodebook::IQ4XS) {
        yuuka_iq::flash_span8<YUUKA_DTYPE_IQ4_XS>(row + (base / 256) * 136, base % 256, out);
    } else if constexpr (kCodebook == MoeCodebook::Q2_0) {
        yuuka_iq::flash_span8<YUUKA_DTYPE_Q2_0>(row + (base / 64) * 18, base % 64, out);
    } else {
        #pragma unroll
        for (int k = 0; k < kLaneValues; ++k) {
            out[k] = packed_value(dtype, row, base + k);
        }
    }
}

// moe_dot_values is the same product for an activation span that is already in
// registers, which is the reuse the output-row tile depends on.
__device__ __forceinline__ float moe_dot_values(const float (&x)[kLaneValues],
                                                const float (&w)[kLaneValues]) {
    float sum = x[0] * w[0] + x[1] * w[1] + x[2] * w[2] + x[3] * w[3];
    sum += x[4] * w[4] + x[5] * w[5] + x[6] * w[6] + x[7] * w[7];
    return sum;
}

// moe_route_kernel selects the top-k experts of every row, normalizes the
// selected softmax weights, and bins assignments by expert. One warp handles
// one row: each lane owns every 32nd expert in registers, a slot is a butterfly
// max with a lowest-index tie-break that matches the ascending scan of the
// reference selection, and the winner is masked out of the register set, so a
// slot costs one pass over the row instead of a scan per slot.
template <int kPerLane, bool kBin>
__global__ void moe_route_kernel(const float * logits, int rows, int experts,
                                 int used, int bucket_capacity, int32_t * ids,
                                 float * weights, int32_t * counts,
                                 int32_t * assign_rows, int32_t * assign_slots,
                                 float * assign_weights) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5);
    if (row >= rows) {
        return;
    }
    const float * row_logits = logits + static_cast<int64_t>(row) * experts;
    int32_t * row_ids = ids + static_cast<int64_t>(row) * used;
    float * row_weights = weights + static_cast<int64_t>(row) * used;

    float mine[kPerLane];
    #pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        const int expert = lane + 32 * i;
        mine[i] = expert < experts ? row_logits[expert] : kMasked;
    }
    #pragma unroll 1
    for (int slot = 0; slot < used; ++slot) {
        float best = kMasked;
        int best_index = 0x7fffffff;
        #pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            const int expert = lane + 32 * i;
            if (mine[i] > best || (mine[i] == best && expert < best_index)) {
                best = mine[i];
                best_index = expert;
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffffffffffull, best, offset);
            const int other_index =
                __shfl_xor_sync(0xffffffffffffffffull, best_index, offset);
            if (other > best || (other == best && other_index < best_index)) {
                best = other;
                best_index = other_index;
            }
        }
        if (lane == 0) {
            row_ids[slot] = best_index;
        }
        #pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            if (lane + 32 * i == best_index) {
                mine[i] = kMasked;
            }
        }
    }

    // Weights: lane slot holds the exponent of its slot, the warp sums the
    // selected slots, and the lanes below used bin their assignment.
    float weight = 0.0f;
    if (lane < used) {
        weight = expf(row_logits[row_ids[lane]] - row_logits[row_ids[0]]);
    }
    const float total = warp_reduce_sum(weight);
    if (lane >= used) {
        return;
    }
    const float normalized = total > 0.0f ? weight / total : weight;
    row_weights[lane] = normalized;
    if constexpr (kBin) {
        const int expert = row_ids[lane];
        const int index = atomicAdd(counts + expert, 1);
        if (assign_rows != nullptr && index < bucket_capacity) {
            const int64_t base = static_cast<int64_t>(expert) * bucket_capacity + index;
            assign_rows[base] = row;
            assign_slots[base] = lane;
            assign_weights[base] = normalized;
        }
    } else {
        (void)bucket_capacity;
        (void)counts;
        (void)assign_rows;
        (void)assign_slots;
        (void)assign_weights;
    }
}

// The inclusive scan of the padded count supplies exclusive bucket starts and
// keeps counts for the deterministic scatter. pad_align is 1 for the unpadded
// compact layout and 16 for the F16 work-tile layout.
__global__ void moe_route_prefix_sum_kernel(int32_t * counts, int32_t * offsets,
                                            int experts, int pad_align) {
    __shared__ int32_t scan[1024];
    const int expert = threadIdx.x;
    const int32_t raw = expert < experts ? counts[expert] : 0;
    const int32_t count = pad_align > 1
        ? (raw + pad_align - 1) / pad_align * pad_align
        : raw;
    scan[expert] = count;
    __syncthreads();
    for (int step = 1; step < int(blockDim.x); step *= 2) {
        const int32_t prior = expert >= step ? scan[expert - step] : 0;
        __syncthreads();
        scan[expert] += prior;
        __syncthreads();
    }
    if (expert < experts) {
        offsets[expert] = scan[expert] - count;
    }
}

// One thread owns one expert and emits its assignments in ascending slot order,
// so the compact bucket layout is deterministic across runs. The F16 WMMA
// expert route is not invariant to row placement inside a tile at the last
// bit, and a run-to-run assignment permutation can flip greedy tokens on near
// ties; keeping the slot order stable removes that source of variation.
__global__ void moe_route_scatter_kernel(const int32_t * ids, const float * weights,
                                          const int32_t * counts, const int32_t * offsets,
                                          int32_t * assign_rows, int32_t * assign_slots,
                                          float * assign_weights, int slots, int used,
                                          int experts, int pad_align) {
    const int stride = int(gridDim.x) * int(blockDim.x);
    for (int expert = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
         expert < experts; expert += stride) {
        int dst = offsets[expert];
        const int limit = dst + counts[expert];
        if (dst < limit) {
            for (int idx = 0; idx < slots && dst < limit; ++idx) {
                if (ids[idx] != expert) {
                    continue;
                }
                assign_rows[dst] = idx / used;
                assign_slots[dst] = idx % used;
                assign_weights[dst] = weights[idx];
                ++dst;
            }
        }
        if (pad_align > 1) {
            const int padded = (counts[expert] + pad_align - 1) / pad_align * pad_align;
            const int base = offsets[expert];
            for (int j = counts[expert]; j < padded; ++j) {
                assign_rows[base + j] = -1;
                assign_slots[base + j] = -1;
                assign_weights[base + j] = 0.0f;
            }
        }
    }
}

// The ordered scatter gives one warp to each expert and scans slots in
// coalesced 32-slot ballots. Each lane's rank inside the ballot is its
// popcount below the lane, so every expert still receives its assignments in
// ascending (row, slot) order while the work is spread across the device and
// each id is read once per warp instead of once per thread. Padding rows after
// the live count are marked -1 when the F16 tile layout is requested.
__global__ void moe_route_scatter_ordered_kernel(
    const int32_t * ids, const float * weights, const int32_t * counts,
    const int32_t * offsets, int32_t * assign_rows, int32_t * assign_slots,
    float * assign_weights, int slots, int used, int experts, int pad_align) {
    const int lane = threadIdx.x & 31;
    const int expert = int(blockIdx.x) * kWarps + (threadIdx.x >> 5);
    if (expert >= experts) {
        return;
    }
    const int base_offset = offsets[expert];
    const int count = counts[expert];
    if (count > 0) {
        int dst = base_offset;
        const int limit = dst + count;
        for (int base = 0; base < slots && dst < limit; base += 32) {
            const int idx = base + lane;
            const int id = idx < slots ? ids[idx] : -1;
            const unsigned mask =
                __ballot_sync(0xffffffffffffffffull, id == expert);
            if (id == expert) {
                const int rank = __builtin_popcount(mask & ((1u << lane) - 1u));
                const int at = dst + rank;
                assign_rows[at] = idx / used;
                assign_slots[at] = idx % used;
                assign_weights[at] = weights[idx];
            }
            dst += __builtin_popcount(mask);
        }
    }
    if (pad_align > 1) {
        const int padded = (count + pad_align - 1) / pad_align * pad_align;
        for (int j = count + lane; j < padded; j += 32) {
            assign_rows[base_offset + j] = -1;
            assign_slots[base_offset + j] = -1;
            assign_weights[base_offset + j] = 0.0f;
        }
    }
}

// Emits deterministic ascending (expert, first, take) work-tile descriptors
// into the single packed descriptor buffer after scatter restores counts[].
__global__ void moe_route_build_tiles_kernel(const int32_t * counts, void * tiles,
                                             int experts, uint64_t off_small16,
                                             uint64_t off_large32, uint64_t off_large64) {
    __shared__ int32_t wave_s16[kWarps];
    __shared__ int32_t wave_l32[kWarps];
    __shared__ int32_t wave_l64[kWarps];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;

    int32_t c[4];
    int32_t s16 = 0, l32 = 0, l64 = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int e = 4 * tid + k;
        const int32_t cnt = e < experts ? counts[e] : 0;
        c[k] = cnt;
        if (cnt > 0 && cnt <= 16) {
            s16 += 1;
        } else if (cnt > 16) {
            l32 += (cnt - 1) / 32 + 1;
            l64 += (cnt - 1) / 64 + 1;
        }
    }

    int32_t inc16 = s16, inc32 = l32, inc64 = l64;
    #pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        const int32_t p16 = __shfl_up(inc16, step, 32);
        const int32_t p32 = __shfl_up(inc32, step, 32);
        const int32_t p64 = __shfl_up(inc64, step, 32);
        if (lane >= step) {
            inc16 += p16;
            inc32 += p32;
            inc64 += p64;
        }
    }
    if (lane == 31) {
        wave_s16[wave] = inc16;
        wave_l32[wave] = inc32;
        wave_l64[wave] = inc64;
    }
    __syncthreads();

    int32_t off16 = inc16 - s16;
    int32_t off32 = inc32 - l32;
    int32_t off64 = inc64 - l64;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        if (w < wave) {
            off16 += wave_s16[w];
            off32 += wave_l32[w];
            off64 += wave_l64[w];
        }
    }

    auto * base = static_cast<uint8_t *>(tiles);
    if (tid == kThreads - 1) {
        auto * header = reinterpret_cast<int32_t *>(base);
        header[0] = off16 + s16;
        header[1] = off32 + l32;
        header[2] = off64 + l64;
        header[3] = 0;
    }

    auto * out16 = reinterpret_cast<yuuka_moe_work_tile *>(base + off_small16);
    auto * out32 = reinterpret_cast<yuuka_moe_work_tile *>(base + off_large32);
    auto * out64 = reinterpret_cast<yuuka_moe_work_tile *>(base + off_large64);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int e = 4 * tid + k;
        const int32_t cnt = c[k];
        if (cnt <= 0) continue;
        if (cnt <= 16) {
            out16[off16++] = yuuka_moe_work_tile{e, 0, cnt};
        } else {
            for (int32_t first = 0; first < cnt; first += 32) {
                const int32_t take = cnt - first < 32 ? cnt - first : 32;
                out32[off32++] = yuuka_moe_work_tile{e, first, take};
            }
            for (int32_t first = 0; first < cnt; first += 64) {
                const int32_t take = cnt - first < 64 ? cnt - first : 64;
                out64[off64++] = yuuka_moe_work_tile{e, first, take};
            }
        }
    }
}

// Emits the compact list of occupied F16 WMMA (expert, token-tile)
// descriptors into buf[9]. Each live expert emits one descriptor per 128-row
// tile of its 16-row-padded bucket; take counts the padded rows in that tile
// so the consumer masks padding rows through the -1 assignment entries.
__global__ void moe_route_build_f16_tiles_kernel(const int32_t * counts, void * tiles,
                                                 int experts) {
    if (threadIdx.x != 0) {
        return;
    }
    auto * header = static_cast<int32_t *>(tiles);
    auto * out = reinterpret_cast<yuuka_moe_work_tile *>(
        static_cast<uint8_t *>(tiles) + 16);
    int32_t count = 0;
    for (int expert = 0; expert < experts; ++expert) {
        const int32_t live = counts[expert];
        if (live <= 0) {
            continue;
        }
        const int32_t padded = (live + 15) / 16 * 16;
        for (int32_t first = 0; first < padded; first += 128) {
            const int32_t take = padded - first < 128 ? padded - first : 128;
            out[count++] = yuuka_moe_work_tile{expert, first, take};
        }
    }
    header[0] = count;
    header[1] = 0;
    header[2] = 0;
    header[3] = 0;
}

// moe_gate_up_grouped_kernel computes one expert output row for every token
// assigned to that expert. One warp owns kRowsPerWarp output rows, decodes the
// packed gate and up rows once per K step, and reuses that span across a tile of
// assignments, so a chunk costs one weight-row decode per expert row instead of
// one per assignment, and one activation read per out-row tile instead of one
// per output row.
template <MoeCodebook kCodebook, int kTile>
__global__ void moe_gate_up_grouped_kernel(
    const float * norm, const uint8_t * gate_exps, const uint8_t * up_exps,
    const int32_t * counts, const int32_t * assign_rows,
    const int32_t * assign_slots, float * gate_out, float * up_out, int rows,
    int experts, int used, int hidden, int ffn, uint64_t hidden_row_bytes,
    uint32_t dtype, const int32_t * offsets) {
    const int lane = threadIdx.x & 31;
    const int expert = blockIdx.x;
    const int out_row0 = blockIdx.y * kRowsPerBlock + (threadIdx.x >> 5) * kRowsPerWarp;
    if (expert >= experts || out_row0 >= ffn) {
        return;
    }
    const int64_t bucket = offsets != nullptr ? offsets[expert] :
        static_cast<int64_t>(expert) * rows * used;
    const int count = counts[expert];
    for (int a0 = 0; a0 < count; a0 += kTile) {
        const int take = count - a0 < kTile ? count - a0 : kTile;
        int64_t tile_offset[kTile];
        float gate_acc[kRowsPerWarp][kTile];
        float up_acc[kRowsPerWarp][kTile];
        #pragma unroll
        for (int j = 0; j < kTile; ++j) {
            tile_offset[j] = j < take
                ? static_cast<int64_t>(assign_rows[bucket + a0 + j]) * hidden
                : 0;
            #pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                gate_acc[r][j] = 0.0f;
                up_acc[r][j] = 0.0f;
            }
        }
        for (int64_t base = 0; base < hidden; base += kStepK) {
            const int64_t idx = base + kLaneValues * lane;
            const bool full = idx + kLaneValues <= hidden;
            float x[kTile][kLaneValues];
            if (full) {
                #pragma unroll
                for (int j = 0; j < kTile; ++j) {
                    const float * src = norm + tile_offset[j] + idx;
                    if (j < take) {
                        // Cropped spans and arbitrary K strides are only FP32-aligned.
                        __builtin_memcpy(x[j], src, sizeof(x[j]));
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const int out_row = out_row0 + r;
                if (out_row >= ffn) {
                    break;
                }
                const uint8_t * gate_row = gate_exps +
                    static_cast<int64_t>(expert * ffn + out_row) * hidden_row_bytes;
                const uint8_t * up_row = up_exps +
                    static_cast<int64_t>(expert * ffn + out_row) * hidden_row_bytes;
                if (full) {
                    float gate_w[kLaneValues];
                    float up_w[kLaneValues];
                    moe_span8<kCodebook>(dtype, gate_row, idx, gate_w);
                    moe_span8<kCodebook>(dtype, up_row, idx, up_w);
                    #pragma unroll
                    for (int j = 0; j < kTile; ++j) {
                        if (j >= take) {
                            continue;
                        }
                        gate_acc[r][j] += moe_dot_values(x[j], gate_w);
                        up_acc[r][j] += moe_dot_values(x[j], up_w);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < kTile; ++j) {
                        if (j >= take) {
                            continue;
                        }
                        const float * src = norm + tile_offset[j];
                        for (int64_t i = idx; i < hidden; ++i) {
                            gate_acc[r][j] += src[i] * moe_packed_value(dtype, gate_row, i);
                            up_acc[r][j] += src[i] * moe_packed_value(dtype, up_row, i);
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int out_row = out_row0 + r;
            if (out_row >= ffn) {
                break;
            }
            #pragma unroll
            for (int j = 0; j < kTile; ++j) {
                if (j >= take) {
                    continue;
                }
                const float g = warp_reduce_sum(gate_acc[r][j]);
                const float u = warp_reduce_sum(up_acc[r][j]);
                if (lane == 0) {
                    const int64_t dst =
                        (static_cast<int64_t>(assign_rows[bucket + a0 + j]) * used +
                         assign_slots[bucket + a0 + j]) * ffn + out_row;
                    gate_out[dst] = g;
                    up_out[dst] = u;
                }
            }
        }
    }
}

// moe_down_grouped_kernel computes one expert down-projection row for every
// token assigned to that expert, with the same output-row x assignment tile as
// the gate/up kernel.
template <MoeCodebook kCodebook, int kTile>
__global__ void moe_down_grouped_kernel(
    const float * act, const uint8_t * down_exps, const int32_t * counts,
    const int32_t * assign_rows, const int32_t * assign_slots, float * out,
    int rows, int experts, int used, int hidden, int ffn,
    uint64_t ffn_row_bytes, uint32_t dtype, const int32_t * offsets) {
    const int lane = threadIdx.x & 31;
    const int expert = blockIdx.x;
    const int out_row0 = blockIdx.y * kRowsPerBlock + (threadIdx.x >> 5) * kRowsPerWarp;
    if (expert >= experts || out_row0 >= hidden) {
        return;
    }
    const int64_t bucket = offsets != nullptr ? offsets[expert] :
        static_cast<int64_t>(expert) * rows * used;
    const int count = counts[expert];
    for (int a0 = 0; a0 < count; a0 += kTile) {
        const int take = count - a0 < kTile ? count - a0 : kTile;
        int64_t tile_offset[kTile];
        float acc[kRowsPerWarp][kTile];
        #pragma unroll
        for (int j = 0; j < kTile; ++j) {
            tile_offset[j] = j < take
                ? (static_cast<int64_t>(assign_rows[bucket + a0 + j]) * used +
                   assign_slots[bucket + a0 + j]) * ffn
                : 0;
            #pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                acc[r][j] = 0.0f;
            }
        }
        for (int64_t base = 0; base < ffn; base += kStepK) {
            const int64_t idx = base + kLaneValues * lane;
            const bool full = idx + kLaneValues <= ffn;
            float x[kTile][kLaneValues];
            if (full) {
                #pragma unroll
                for (int j = 0; j < kTile; ++j) {
                    if (j < take) {
                        const float * src = act + tile_offset[j] + idx;
                        // Cropped spans and arbitrary K strides are only FP32-aligned.
                        __builtin_memcpy(x[j], src, sizeof(x[j]));
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const int out_row = out_row0 + r;
                if (out_row >= hidden) {
                    break;
                }
                const uint8_t * weight_row = down_exps +
                    static_cast<int64_t>(expert * hidden + out_row) * ffn_row_bytes;
                if (full) {
                    float w[kLaneValues];
                    moe_span8<kCodebook>(dtype, weight_row, idx, w);
                    #pragma unroll
                    for (int j = 0; j < kTile; ++j) {
                        if (j >= take) {
                            continue;
                        }
                        acc[r][j] += moe_dot_values(x[j], w);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < kTile; ++j) {
                        if (j >= take) {
                            continue;
                        }
                        const float * src = act + tile_offset[j];
                        for (int64_t i = idx; i < ffn; ++i) {
                            acc[r][j] += src[i] *
                                moe_packed_value(dtype, weight_row, i);
                        }
                    }
                }
            }
        }
        for (int j = 0; j < kTile; ++j) {
            if (j >= take) {
                continue;
            }
            const int64_t dst_base =
                (static_cast<int64_t>(assign_rows[bucket + a0 + j]) * used +
                 assign_slots[bucket + a0 + j]) * hidden;
            #pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const int out_row = out_row0 + r;
                if (out_row >= hidden) {
                    break;
                }
                const float sum = warp_reduce_sum(acc[r][j]);
                if (lane == 0) {
                    out[dst_base + out_row] = sum;
                }
            }
        }
    }
}

// Typed grouped expert kernels.
//
// The grouped kernels above decode a general matvec dtype through
// packed_value, which dispatches on the runtime dtype once per value, so a
// K-quant expert row pays a branch and an unshared block walk for every one of
// its eight values. These kernels keep the same mapping, assignment tile, and
// accumulation order, but decode the span with the compile-time dtype of the
// launch: two decode_span4 calls, which restate the per-value arithmetic of
// packed_value digit for digit.
//
// The decode is therefore the only difference, and the output is bitwise equal
// to the grouped kernel for the same assignments. On gfx1151 at the qwen4exp
// expert shape (256 experts, top-8, hidden 2048, expert FFN 512, Q4_K gate/up)
// the typed form measures 2.43 ms against 4.14 ms at 16 rows and 29.66 ms
// against 46.66 ms at 512 rows. Widening the assignment tile instead, which is
// what a shared-memory accumulator tile would buy, measures neutral at 8 and
// 16 assignments and 1.3x slower at 32, so these kernels keep the measured
// tile.

template <uint32_t DType>
__device__ __forceinline__ void moe_span8_typed(const uint8_t * row, int64_t base,
                                               float (&out)[kLaneValues]) {
    float lo[4];
    float hi[4];
    decode_span4<DType>(row, base, lo);
    decode_span4<DType>(row, base + 4, hi);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[i] = lo[i];
        out[i + 4] = hi[i];
    }
}

template <MoeCodebook kCodebook, uint32_t kDType>
__device__ __forceinline__ void moe_ws_span8(uint32_t dtype, const uint8_t * row,
                                             int64_t base, float (&out)[kLaneValues]) {
    if constexpr (kCodebook == MoeCodebook::Generic) {
        moe_span8_typed<kDType>(row, base, out);
    } else {
        moe_span8<kCodebook>(dtype, row, base, out);
    }
}

template <MoeCodebook kCodebook, uint32_t kDType, int kTile>
__global__ void moe_gate_up_grouped_ws_kernel(
    const float * norm, const uint8_t * gate_exps, const uint8_t * up_exps,
    const int32_t * counts, const int32_t * assign_rows,
    const int32_t * assign_slots, float * gate_out, float * up_out, int rows,
    int experts, int used, int hidden, int ffn, uint64_t hidden_row_bytes,
    uint32_t dtype, const int32_t * offsets) {
    const int lane = threadIdx.x & 31;
    const int expert = blockIdx.x;
    const int out_row0 = blockIdx.y * kRowsPerBlock + (threadIdx.x >> 5) * kRowsPerWarp;
    if (expert >= experts || out_row0 >= ffn) {
        return;
    }
    const int64_t bucket = offsets != nullptr ? offsets[expert] :
        static_cast<int64_t>(expert) * rows * used;
    const int count = counts[expert];
    for (int a0 = 0; a0 < count; a0 += kTile) {
        const int take = count - a0 < kTile ? count - a0 : kTile;
        int64_t tile_offset[kTile];
        float gate_acc[kRowsPerWarp][kTile];
        float up_acc[kRowsPerWarp][kTile];
        #pragma unroll
        for (int j = 0; j < kTile; ++j) {
            tile_offset[j] = j < take
                ? static_cast<int64_t>(assign_rows[bucket + a0 + j]) * hidden
                : 0;
            #pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                gate_acc[r][j] = 0.0f;
                up_acc[r][j] = 0.0f;
            }
        }
        for (int64_t base = 0; base < hidden; base += kStepK) {
            const int64_t idx = base + kLaneValues * lane;
            const bool full = idx + kLaneValues <= hidden;
            float x[kTile][kLaneValues];
            if (full) {
                #pragma unroll
                for (int j = 0; j < kTile; ++j) {
                    const float * src = norm + tile_offset[j] + idx;
                    if (j < take) {
                        __builtin_memcpy(x[j], src, sizeof(x[j]));
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const int out_row = out_row0 + r;
                if (out_row >= ffn) {
                    break;
                }
                const uint8_t * gate_row = gate_exps +
                    static_cast<int64_t>(expert * ffn + out_row) * hidden_row_bytes;
                const uint8_t * up_row = up_exps +
                    static_cast<int64_t>(expert * ffn + out_row) * hidden_row_bytes;
                if (full) {
                    float gate_w[kLaneValues];
                    float up_w[kLaneValues];
                    moe_ws_span8<kCodebook, kDType>(dtype, gate_row, idx, gate_w);
                    moe_ws_span8<kCodebook, kDType>(dtype, up_row, idx, up_w);
                    #pragma unroll
                    for (int j = 0; j < kTile; ++j) {
                        if (j >= take) {
                            continue;
                        }
                        gate_acc[r][j] += moe_dot_values(x[j], gate_w);
                        up_acc[r][j] += moe_dot_values(x[j], up_w);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < kTile; ++j) {
                        if (j >= take) {
                            continue;
                        }
                        const float * src = norm + tile_offset[j];
                        for (int64_t i = idx; i < hidden; ++i) {
                            gate_acc[r][j] += src[i] * moe_packed_value(dtype, gate_row, i);
                            up_acc[r][j] += src[i] * moe_packed_value(dtype, up_row, i);
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int out_row = out_row0 + r;
            if (out_row >= ffn) {
                break;
            }
            #pragma unroll
            for (int j = 0; j < kTile; ++j) {
                if (j >= take) {
                    continue;
                }
                const float g = warp_reduce_sum(gate_acc[r][j]);
                const float u = warp_reduce_sum(up_acc[r][j]);
                if (lane == 0) {
                    const int64_t dst =
                        (static_cast<int64_t>(assign_rows[bucket + a0 + j]) * used +
                         assign_slots[bucket + a0 + j]) * ffn + out_row;
                    gate_out[dst] = g;
                    up_out[dst] = u;
                }
            }
        }
    }
}

template <MoeCodebook kCodebook, uint32_t kDType, int kTile>
__global__ void moe_down_grouped_ws_kernel(
    const float * act, const uint8_t * down_exps, const int32_t * counts,
    const int32_t * assign_rows, const int32_t * assign_slots, float * out,
    int rows, int experts, int used, int hidden, int ffn,
    uint64_t ffn_row_bytes, uint32_t dtype, const int32_t * offsets) {
    const int lane = threadIdx.x & 31;
    const int expert = blockIdx.x;
    const int out_row0 = blockIdx.y * kRowsPerBlock + (threadIdx.x >> 5) * kRowsPerWarp;
    if (expert >= experts || out_row0 >= hidden) {
        return;
    }
    const int64_t bucket = offsets != nullptr ? offsets[expert] :
        static_cast<int64_t>(expert) * rows * used;
    const int count = counts[expert];
    for (int a0 = 0; a0 < count; a0 += kTile) {
        const int take = count - a0 < kTile ? count - a0 : kTile;
        int64_t tile_offset[kTile];
        float acc[kRowsPerWarp][kTile];
        #pragma unroll
        for (int j = 0; j < kTile; ++j) {
            tile_offset[j] = j < take
                ? (static_cast<int64_t>(assign_rows[bucket + a0 + j]) * used +
                   assign_slots[bucket + a0 + j]) * ffn
                : 0;
            #pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                acc[r][j] = 0.0f;
            }
        }
        for (int64_t base = 0; base < ffn; base += kStepK) {
            const int64_t idx = base + kLaneValues * lane;
            const bool full = idx + kLaneValues <= ffn;
            float x[kTile][kLaneValues];
            if (full) {
                #pragma unroll
                for (int j = 0; j < kTile; ++j) {
                    if (j < take) {
                        const float * src = act + tile_offset[j] + idx;
                        __builtin_memcpy(x[j], src, sizeof(x[j]));
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const int out_row = out_row0 + r;
                if (out_row >= hidden) {
                    break;
                }
                const uint8_t * weight_row = down_exps +
                    static_cast<int64_t>(expert * hidden + out_row) * ffn_row_bytes;
                if (full) {
                    float w[kLaneValues];
                    moe_ws_span8<kCodebook, kDType>(dtype, weight_row, idx, w);
                    #pragma unroll
                    for (int j = 0; j < kTile; ++j) {
                        if (j >= take) {
                            continue;
                        }
                        acc[r][j] += moe_dot_values(x[j], w);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < kTile; ++j) {
                        if (j >= take) {
                            continue;
                        }
                        const float * src = act + tile_offset[j];
                        for (int64_t i = idx; i < ffn; ++i) {
                            acc[r][j] += src[i] *
                                moe_packed_value(dtype, weight_row, i);
                        }
                    }
                }
            }
        }
        for (int j = 0; j < kTile; ++j) {
            if (j >= take) {
                continue;
            }
            const int64_t dst_base =
                (static_cast<int64_t>(assign_rows[bucket + a0 + j]) * used +
                 assign_slots[bucket + a0 + j]) * hidden;
            #pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const int out_row = out_row0 + r;
                if (out_row >= hidden) {
                    break;
                }
                const float sum = warp_reduce_sum(acc[r][j]);
                if (lane == 0) {
                    out[dst_base + out_row] = sum;
                }
            }
        }
    }
}

// Q8_1 expert route.
//
// The FP32 grouped kernels above decode eight weight values into eight FP32
// values and multiply them against an FP32 activation, once per assignment in
// the tile. This route instead quantizes the activation tile to Q8_1 and dots
// the packed int8 digits of eight weights against eight activation digits with
// two dp4a instructions, so one assignment costs two instructions per eight
// values instead of eight converts and eight FMAs, and the activation is read
// from shared memory as one eight-byte word per assignment.
//
// The tile, the K step, and the staging were measured on gfx1151 at the MoE
// prefill shapes (docs/kernels.md): sixteen assignments per tile halve the
// weight decode against the FP32 tile of eight, and a 256-value K step stages
// sixteen assignment rows of int8 activations in 4.2 KiB, which keeps the
// block resident. A row is padded by eight bytes so neighbouring rows do not
// land on the same LDS banks.
constexpr int kQ8Tile = 16;
constexpr int kQ8StepK = 256;
constexpr int kQ8XStride = kQ8StepK + 8;
constexpr int kQ8RowsPerBlock = 8;
constexpr int kQ8Block32 = kQ8StepK / 32;

static_assert(kQ8Tile * 16 == kThreads, "one thread stages one 16-byte row chunk");
static_assert(kQ8Tile * kQ8Block32 <= kThreads, "the scale tile fits one pass");
static_assert(kQ8RowsPerBlock == kWarps, "one warp owns one output row");

// dot4_i8 is the signed int8 dot product of the four digits packed in each
// operand; both digits of an IQ row and of a Q8_1 activation are signed, so both
// negation flags are set (see kernels/hip/gemv/gemv_i8.hip).
__device__ __forceinline__ int dot4_i8(int32_t a, int32_t b) {
    return __builtin_amdgcn_sudot4(true, a, true, b, 0, false);
}

// moe_dot8 decodes the eight values that start at base of one packed IQ expert
// row into packed int8 digits and returns the scale of the span. It is
// instantiated only for the IQ codebooks, so it takes no runtime dtype.
template <MoeCodebook kCodebook>
__device__ __forceinline__ void moe_dot8(const uint8_t * row, int64_t base,
                                         int32_t (&w)[2], float & scale) {
    if constexpr (kCodebook == MoeCodebook::IQ2XXS) {
        yuuka_iq::iq2xxs_dot8(row + (base / 256) * 66, static_cast<int>(base % 256), w, scale);
    } else if constexpr (kCodebook == MoeCodebook::IQ2XS) {
        yuuka_iq::iq2xs_dot8(row + (base / 256) * 74, static_cast<int>(base % 256), w, scale);
    } else if constexpr (kCodebook == MoeCodebook::IQ2S) {
        yuuka_iq::iq2s_dot8(row + (base / 256) * 82, static_cast<int>(base % 256), w, scale);
    } else {
        static_assert(kCodebook == MoeCodebook::IQ3S,
                      "the Q8_1 expert route serves the IQ codebooks only");
        yuuka_iq::iq3s_dot8(row + (base / 256) * 110, static_cast<int>(base % 256), w, scale);
    }
}

// moe_gate_up_grouped_q8_kernel computes one expert gate and up output row for
// every assignment binned to that expert, from Q8_1 activations. One warp owns
// one output row, decodes its gate and up weight spans once per 256-value K
// step, and reuses them across a tile of sixteen assignments read from shared
// memory.
template <MoeCodebook kCodebook>
__global__ void moe_gate_up_grouped_q8_kernel(
    const int8_t * norm_qs, const float2 * norm_ds, const uint8_t * gate_exps,
    const uint8_t * up_exps, const int32_t * counts, const int32_t * assign_rows,
    const int32_t * assign_slots, float * gate_out, float * up_out, int rows,
    int used, int hidden, int ffn, uint64_t hidden_row_bytes, const int32_t * offsets) {
    __shared__ __align__(16) int8_t xs[kQ8Tile][kQ8XStride];
    __shared__ float2 xds[kQ8Tile][kQ8Block32];
    const int lane = threadIdx.x & 31;
    const int expert = blockIdx.x;
    const int out_row = blockIdx.y * kQ8RowsPerBlock + (threadIdx.x >> 5);
    // A warp past the output width still stages and synchronizes, so the block
    // barriers stay uniform; only the decode, the accumulation, and the store
    // are skipped. The planned shapes make every warp active.
    const bool active = out_row < ffn;
    const int weight_row = active ? out_row : 0;
    const int64_t bucket = offsets != nullptr ? offsets[expert] :
        static_cast<int64_t>(expert) * rows * used;
    const int count = counts[expert];
    const uint8_t * gate_row =
        gate_exps + static_cast<int64_t>(expert * ffn + weight_row) * hidden_row_bytes;
    const uint8_t * up_row =
        up_exps + static_cast<int64_t>(expert * ffn + weight_row) * hidden_row_bytes;
    for (int a0 = 0; a0 < count; a0 += kQ8Tile) {
        const int take = count - a0 < kQ8Tile ? count - a0 : kQ8Tile;
        float gate_acc[kQ8Tile];
        float up_acc[kQ8Tile];
        #pragma unroll
        for (int j = 0; j < kQ8Tile; ++j) {
            gate_acc[j] = 0.0f;
            up_acc[j] = 0.0f;
        }
        for (int base = 0; base < hidden; base += kQ8StepK) {
            // Stage the assignment rows' int8 digits and block scales before
            // any warp decodes, so the K step is one LDS read per assignment.
            {
                const int j = threadIdx.x >> 4;
                const int chunk = threadIdx.x & 15;
                int4 value = make_int4(0, 0, 0, 0);
                if (j < take) {
                    const int64_t src =
                        static_cast<int64_t>(assign_rows[bucket + a0 + j]) * hidden;
                    value = *reinterpret_cast<const int4 *>(
                        norm_qs + src + base + chunk * 16);
                }
                // A row is padded by eight bytes, so the staged row base is
                // eight-byte aligned and the store is two eight-byte writes.
                int2 * dst = reinterpret_cast<int2 *>(xs[j] + chunk * 16);
                dst[0] = make_int2(value.x, value.y);
                dst[1] = make_int2(value.z, value.w);
            }
            if (threadIdx.x < kQ8Tile * kQ8Block32) {
                const int j = threadIdx.x >> 3;
                const int b = threadIdx.x & 7;
                float2 value = make_float2(0.0f, 0.0f);
                if (j < take) {
                    const int64_t src =
                        static_cast<int64_t>(assign_rows[bucket + a0 + j]) * (hidden / 32);
                    value = norm_ds[src + base / 32 + b];
                }
                xds[j][b] = value;
            }
            __syncthreads();
            if (active) {
                const int idx = base + lane * 8;
                int32_t gate_w[2];
                int32_t up_w[2];
                float gate_scale = 0.0f;
                float up_scale = 0.0f;
                moe_dot8<kCodebook>(gate_row, idx, gate_w, gate_scale);
                moe_dot8<kCodebook>(up_row, idx, up_w, up_scale);
                #pragma unroll
                for (int j = 0; j < kQ8Tile; ++j) {
                    if (j >= take) {
                        continue;
                    }
                    const int2 xw = *reinterpret_cast<const int2 *>(xs[j] + lane * 8);
                    const float x_scale = xds[j][lane / 4].x;
                    const int gate_sum =
                        dot4_i8(gate_w[0], xw.x) + dot4_i8(gate_w[1], xw.y);
                    const int up_sum =
                        dot4_i8(up_w[0], xw.x) + dot4_i8(up_w[1], xw.y);
                    gate_acc[j] += static_cast<float>(gate_sum) * (gate_scale * x_scale);
                    up_acc[j] += static_cast<float>(up_sum) * (up_scale * x_scale);
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int j = 0; j < kQ8Tile; ++j) {
            if (j >= take) {
                continue;
            }
            const float g = warp_reduce_sum(gate_acc[j]);
            const float u = warp_reduce_sum(up_acc[j]);
            if (active && lane == 0) {
                const int slot = assign_rows[bucket + a0 + j] * used +
                                 assign_slots[bucket + a0 + j];
                const int64_t dst = static_cast<int64_t>(slot) * ffn + out_row;
                gate_out[dst] = g;
                up_out[dst] = u;
            }
        }
    }
}

// moe_down_grouped_q8_kernel computes one expert down-projection row for every
// assignment binned to that expert, from the Q8_1 SwiGLU activations, with the
// same output-row and assignment tile as the gate/up form.
template <MoeCodebook kCodebook>
__global__ void moe_down_grouped_q8_kernel(
    const int8_t * act_qs, const float2 * act_ds, const uint8_t * down_exps,
    const int32_t * counts, const int32_t * assign_rows,
    const int32_t * assign_slots, float * out, int rows, int used, int hidden,
    int ffn, uint64_t ffn_row_bytes, const int32_t * offsets) {
    __shared__ __align__(16) int8_t xs[kQ8Tile][kQ8XStride];
    __shared__ float2 xds[kQ8Tile][kQ8Block32];
    const int lane = threadIdx.x & 31;
    const int expert = blockIdx.x;
    const int out_row = blockIdx.y * kQ8RowsPerBlock + (threadIdx.x >> 5);
    const bool active = out_row < hidden;
    const int weight_row = active ? out_row : 0;
    const int64_t bucket = offsets != nullptr ? offsets[expert] :
        static_cast<int64_t>(expert) * rows * used;
    const int count = counts[expert];
    const uint8_t * weight = down_exps +
        static_cast<int64_t>(expert * hidden + weight_row) * ffn_row_bytes;
    for (int a0 = 0; a0 < count; a0 += kQ8Tile) {
        const int take = count - a0 < kQ8Tile ? count - a0 : kQ8Tile;
        float acc[kQ8Tile];
        #pragma unroll
        for (int j = 0; j < kQ8Tile; ++j) {
            acc[j] = 0.0f;
        }
        for (int base = 0; base < ffn; base += kQ8StepK) {
            {
                const int j = threadIdx.x >> 4;
                const int chunk = threadIdx.x & 15;
                int4 value = make_int4(0, 0, 0, 0);
                if (j < take) {
                    const int slot = assign_rows[bucket + a0 + j] * used +
                                     assign_slots[bucket + a0 + j];
                    value = *reinterpret_cast<const int4 *>(
                        act_qs + static_cast<int64_t>(slot) * ffn + base + chunk * 16);
                }
                // A row is padded by eight bytes, so the staged row base is
                // eight-byte aligned and the store is two eight-byte writes.
                int2 * dst = reinterpret_cast<int2 *>(xs[j] + chunk * 16);
                dst[0] = make_int2(value.x, value.y);
                dst[1] = make_int2(value.z, value.w);
            }
            if (threadIdx.x < kQ8Tile * kQ8Block32) {
                const int j = threadIdx.x >> 3;
                const int b = threadIdx.x & 7;
                float2 value = make_float2(0.0f, 0.0f);
                if (j < take) {
                    const int slot = assign_rows[bucket + a0 + j] * used +
                                     assign_slots[bucket + a0 + j];
                    value = act_ds[static_cast<int64_t>(slot) * (ffn / 32) + base / 32 + b];
                }
                xds[j][b] = value;
            }
            __syncthreads();
            if (active) {
                const int idx = base + lane * 8;
                int32_t w[2];
                float scale = 0.0f;
                moe_dot8<kCodebook>(weight, idx, w, scale);
                #pragma unroll
                for (int j = 0; j < kQ8Tile; ++j) {
                    if (j >= take) {
                        continue;
                    }
                    const int2 xw = *reinterpret_cast<const int2 *>(xs[j] + lane * 8);
                    const float x_scale = xds[j][lane / 4].x;
                    const int sum = dot4_i8(w[0], xw.x) + dot4_i8(w[1], xw.y);
                    acc[j] += static_cast<float>(sum) * (scale * x_scale);
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int j = 0; j < kQ8Tile; ++j) {
            if (j >= take) {
                continue;
            }
            const float sum = warp_reduce_sum(acc[j]);
            if (active && lane == 0) {
                const int slot = assign_rows[bucket + a0 + j] * used +
                                 assign_slots[bucket + a0 + j];
                out[static_cast<int64_t>(slot) * hidden + out_row] = sum;
            }
        }
    }
}

// Combine each column in slot order, optionally including the old residual.
template <int kFixedSlots>
__device__ __forceinline__ void moe_reduce_column(float * dst, const float * expert_out,
                                                    const float * weights, int used,
                                                    int hidden, int64_t col, bool overwrite) {
    float sum = 0.0f;
    if constexpr (kFixedSlots != 0) used = kFixedSlots;
    #pragma unroll
    for (int slot = 0; slot < used; ++slot) {
        sum += weights[slot] * expert_out[int64_t(slot) * hidden + col];
    }
    if (overwrite) {
        dst[col] = sum;
    } else {
        dst[col] += sum;
    }
}

__device__ __forceinline__ float4 unpack_bf16x4(uint2 packed) {
    return make_float4(
        __uint_as_float((packed.x & 0xffffu) << 16),
        __uint_as_float(packed.x & 0xffff0000u),
        __uint_as_float((packed.y & 0xffffu) << 16),
        __uint_as_float(packed.y & 0xffff0000u));
}

template <bool kExpertBF16, bool kFusedShared>
__global__ void moe_reduce_add_kernel(
    float * x, const void * expert_out, const float * weights, int used,
    int hidden, bool overwrite, const float * shared_out,
    const void * shared_gate, const float * shared_norm,
    uint32_t shared_gate_dtype) {
    const int64_t row = blockIdx.x;
    float shared_weight = 0.0f;
    if constexpr (kFusedShared) {
        const float * n = shared_norm + row * hidden;
        float gate_sum = 0.0f;
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
            const float w = shared_gate_dtype == YUUKA_DTYPE_BF16
                ? load_bf16_device(static_cast<const uint8_t *>(shared_gate) + int64_t(i) * 2)
                : static_cast<const float *>(shared_gate)[i];
            gate_sum += w * n[i];
        }
        __shared__ float scratch[kThreads];
        gate_sum = block_reduce_sum<kThreads>(gate_sum, scratch);
        shared_weight = 1.0f / (1.0f + expf(-gate_sum));
    } else {
        (void)shared_out;
        (void)shared_gate;
        (void)shared_norm;
        (void)shared_gate_dtype;
    }
    float * dst = x + row * hidden;
    const float * w_row = weights + row * used;
    const float * sh_row = kFusedShared ? (shared_out + row * hidden) : nullptr;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float sum = 0.0f;
        for (int slot = 0; slot < used; ++slot) {
            const int64_t idx = (row * used + slot) * hidden + col;
            const float val = kExpertBF16
                ? load_bf16_device(static_cast<const uint8_t *>(expert_out) + idx * 2)
                : static_cast<const float *>(expert_out)[idx];
            sum += w_row[slot] * val;
        }
        float total = overwrite ? sum : (dst[col] + sum);
        if constexpr (kFusedShared) {
            total += shared_weight * sh_row[col];
        }
        dst[col] = total;
    }
}

template <bool kExpertBF16, bool kFusedShared>
__global__ void moe_reduce_add_vec4_kernel(
    float4 * x, const void * expert_out, const float * weights, int used,
    int width, bool overwrite, const float4 * shared_out,
    const void * shared_gate, const float * shared_norm,
    uint32_t shared_gate_dtype) {
    const int64_t row = blockIdx.x;
    const int hidden = width * 4;
    float shared_weight = 0.0f;
    if constexpr (kFusedShared) {
        const float * n = shared_norm + row * hidden;
        float gate_sum = 0.0f;
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
            const float w = shared_gate_dtype == YUUKA_DTYPE_BF16
                ? load_bf16_device(static_cast<const uint8_t *>(shared_gate) + int64_t(i) * 2)
                : static_cast<const float *>(shared_gate)[i];
            gate_sum += w * n[i];
        }
        __shared__ float scratch[kThreads];
        gate_sum = block_reduce_sum<kThreads>(gate_sum, scratch);
        shared_weight = 1.0f / (1.0f + expf(-gate_sum));
    } else {
        (void)shared_out;
        (void)shared_gate;
        (void)shared_norm;
        (void)shared_gate_dtype;
    }
    float4 * dst = x + row * width;
    const float * w_row = weights + row * used;
    const float4 * sh_row = kFusedShared ? (shared_out + row * width) : nullptr;
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        float4 sum{};
        for (int slot = 0; slot < used; ++slot) {
            float4 value;
            const int64_t offset = (row * used + slot) * width + col;
            if constexpr (kExpertBF16) {
                value = unpack_bf16x4(static_cast<const uint2 *>(expert_out)[offset]);
            } else {
                using Vec4f = float __attribute__((ext_vector_type(4)));
                const Vec4f nv = __builtin_nontemporal_load(
                    static_cast<const Vec4f *>(expert_out) + offset);
                value = make_float4(nv[0], nv[1], nv[2], nv[3]);
            }
            const float weight = w_row[slot];
            sum.x += weight * value.x;
            sum.y += weight * value.y;
            sum.z += weight * value.z;
            sum.w += weight * value.w;
        }
        if (!overwrite) {
            const float4 residual = dst[col];
            sum.x = residual.x + sum.x;
            sum.y = residual.y + sum.y;
            sum.z = residual.z + sum.z;
            sum.w = residual.w + sum.w;
        }
        if constexpr (kFusedShared) {
            const float4 sh = sh_row[col];
            sum.x += shared_weight * sh.x;
            sum.y += shared_weight * sh.y;
            sum.z += shared_weight * sh.z;
            sum.w += shared_weight * sh.w;
        }
        dst[col] = sum;
    }
}

// One lane per column spreads the single row over more compute units.
template <int kFixedSlots>
__global__ void moe_reduce_add_one_kernel(float * x, const float * expert_out,
                                          const float * weights, int used, int hidden,
                                          bool overwrite) {
    const int64_t col = int64_t(blockIdx.x) * 32 + threadIdx.x;
    moe_reduce_column<kFixedSlots>(x, expert_out, weights, used, hidden, col, overwrite);
}

// The selected-expert decode specialization serves only the one-token,
// eight-slot, hidden-2048/expert-FFN-512 shape on gfx1151. Each wave owns
// kSelectedRows output rows and loads the activation span once per K step, so
// the span is reused by gate and up and by both rows.
#ifndef YUUKA_MOE_SELECTED_ROWS
#define YUUKA_MOE_SELECTED_ROWS 1
#endif
#ifndef YUUKA_MOE_SELECTED_WARPS
#define YUUKA_MOE_SELECTED_WARPS 4
#endif
constexpr int kSelectedRows = YUUKA_MOE_SELECTED_ROWS;
constexpr int kSelectedWarps = YUUKA_MOE_SELECTED_WARPS;
constexpr int kSelectedThreads = 32 * kSelectedWarps;
constexpr int kSelectedRowsPerBlock = kSelectedWarps * kSelectedRows;
// The multi-row selected down kernel gives each warp four output rows so the
// activation span load is reused across the tile while the packed weight rows
// are still decoded once per row. The gate/up kernel keeps one row per warp:
// the measured four-row tile regressed it, while the down projection's short
// 512-value reduction benefits from the narrower grid.
constexpr int kSelectedGateUpRowTile = 1;
constexpr int kSelectedDownRowTile = 4;

__device__ __forceinline__ void load_values8(const float * x,
                                             float (&out)[kLaneValues]) {
    const float4 lo = *reinterpret_cast<const float4 *>(x);
    const float4 hi = *reinterpret_cast<const float4 *>(x + 4);
    out[0] = lo.x;
    out[1] = lo.y;
    out[2] = lo.z;
    out[3] = lo.w;
    out[4] = hi.x;
    out[5] = hi.y;
    out[6] = hi.z;
    out[7] = hi.w;
}

template <MoeCodebook kCodebook, uint32_t kDType = 0>
__global__ void moe_gate_up_selected_tuned_kernel(
    const float * norm, const int32_t * ids, const uint8_t * gate_exps,
    const uint8_t * up_exps, float * act, int used, int hidden, int ffn,
    uint64_t hidden_row_bytes) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int slot = blockIdx.y;
    if (slot >= used) {
        return;
    }
    const int first_row =
        blockIdx.x * kSelectedRowsPerBlock + warp * kSelectedRows;
    if (first_row >= ffn) {
        return;
    }
    const int expert = ids[slot];
    const float * x = norm;
    const int64_t steps = hidden / kStepK;
    float gate_acc[kSelectedRows];
    float up_acc[kSelectedRows];
    #pragma unroll
    for (int r = 0; r < kSelectedRows; ++r) {
        gate_acc[r] = 0.0f;
        up_acc[r] = 0.0f;
    }
    for (int64_t step = 0; step < steps; ++step) {
        const int64_t idx = step * kStepK + kLaneValues * lane;
        float xv[kLaneValues];
        load_values8(x + idx, xv);
        #pragma unroll
        for (int r = 0; r < kSelectedRows; ++r) {
            const int row = first_row + r;
            if (row >= ffn) {
                continue;
            }
            const int64_t base =
                static_cast<int64_t>(expert * ffn + row) * hidden_row_bytes;
            float gate_w[kLaneValues];
            float up_w[kLaneValues];
            moe_ws_span8<kCodebook, kDType>(0, gate_exps + base, idx, gate_w);
            moe_ws_span8<kCodebook, kDType>(0, up_exps + base, idx, up_w);
            gate_acc[r] += moe_dot_values(xv, gate_w);
            up_acc[r] += moe_dot_values(xv, up_w);
        }
    }
    #pragma unroll
    for (int r = 0; r < kSelectedRows; ++r) {
        const int row = first_row + r;
        const float gate = warp_reduce_sum(gate_acc[r]);
        const float up = warp_reduce_sum(up_acc[r]);
        if (lane == 0 && row < ffn) {
            act[static_cast<int64_t>(slot) * ffn + row] =
                (gate / (1.0f + expf(-gate))) * up;
        }
    }
}

template <MoeCodebook kCodebook, uint32_t kDType = 0>
__global__ void moe_down_selected_tuned_kernel(
    const float * act, const int32_t * ids, const uint8_t * down_exps, float * out,
    int used, int hidden, int ffn, uint64_t ffn_row_bytes) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int slot = blockIdx.y;
    if (slot >= used) {
        return;
    }
    const int first_row =
        blockIdx.x * kSelectedRowsPerBlock + warp * kSelectedRows;
    if (first_row >= hidden) {
        return;
    }
    const int expert = ids[slot];
    const float * x = act + static_cast<int64_t>(slot) * ffn;
    float acc[kSelectedRows];
    #pragma unroll
    for (int r = 0; r < kSelectedRows; ++r) {
        acc[r] = 0.0f;
    }
    for (int64_t base = 0; base < ffn; base += kStepK) {
        const int64_t idx = base + kLaneValues * lane;
        if (idx + kLaneValues > ffn) {
            continue;
        }
        float xv[kLaneValues];
        load_values8(x + idx, xv);
        #pragma unroll
        for (int r = 0; r < kSelectedRows; ++r) {
            const int row = first_row + r;
            if (row >= hidden) {
                continue;
            }
            const int64_t base =
                static_cast<int64_t>(expert * hidden + row) * ffn_row_bytes;
            float w[kLaneValues];
            moe_ws_span8<kCodebook, kDType>(0, down_exps + base, idx, w);
            acc[r] += moe_dot_values(xv, w);
        }
    }
    #pragma unroll
    for (int r = 0; r < kSelectedRows; ++r) {
        const int row = first_row + r;
        const float total = warp_reduce_sum(acc[r]);
        if (lane == 0 && row < hidden) {
            out[static_cast<int64_t>(slot) * hidden + row] = total;
        }
    }
}

// moe_gate_up_selected_kernel computes kRowTile expert-FFN rows for one
// selected expert of one token. One warp owns kRowTile output rows and shares
// each activation span load across them while still decoding the packed rows
// eight values per codebook fetch with the same accumulation order as the
// one-row form.
template <MoeCodebook kCodebook, int kRowTile>
__global__ void moe_gate_up_selected_kernel(
    const float * norm, const int32_t * ids, const uint8_t * gate_exps,
    const uint8_t * up_exps, float * act, int rows, int used, int hidden,
    int ffn, uint64_t hidden_row_bytes, uint32_t dtype) {
    const int lane = threadIdx.x & 31;
    const int first_row = (blockIdx.x * kWarps + (threadIdx.x >> 5)) * kRowTile;
    const int slot_index = blockIdx.y;
    if (first_row >= ffn || slot_index >= rows * used) {
        return;
    }
    const int expert = ids[slot_index];
    const int row = slot_index / used;
    const float * x = norm + static_cast<int64_t>(row) * hidden;
    float gate[kRowTile];
    float up[kRowTile];
    #pragma unroll
    for (int r = 0; r < kRowTile; ++r) {
        gate[r] = 0.0f;
        up[r] = 0.0f;
    }
    for (int64_t base = 0; base < hidden; base += kStepK) {
        const int64_t idx = base + kLaneValues * lane;
        if (idx + kLaneValues <= hidden) {
            float xv[kLaneValues];
            const float4 lo = *reinterpret_cast<const float4 *>(x + idx);
            const float4 hi = *reinterpret_cast<const float4 *>(x + idx + 4);
            xv[0] = lo.x;
            xv[1] = lo.y;
            xv[2] = lo.z;
            xv[3] = lo.w;
            xv[4] = hi.x;
            xv[5] = hi.y;
            xv[6] = hi.z;
            xv[7] = hi.w;
            #pragma unroll
            for (int r = 0; r < kRowTile; ++r) {
                const int out_row = first_row + r;
                if (out_row >= ffn) {
                    break;
                }
                const int64_t row_index =
                    static_cast<int64_t>(expert * ffn + out_row) * hidden_row_bytes;
                float gate_w[kLaneValues];
                float up_w[kLaneValues];
                moe_span8<kCodebook>(dtype, gate_exps + row_index, idx, gate_w);
                moe_span8<kCodebook>(dtype, up_exps + row_index, idx, up_w);
                gate[r] += moe_dot_values(xv, gate_w);
                up[r] += moe_dot_values(xv, up_w);
            }
        } else {
            #pragma unroll
            for (int r = 0; r < kRowTile; ++r) {
                const int out_row = first_row + r;
                if (out_row >= ffn) {
                    break;
                }
                const int64_t row_index =
                    static_cast<int64_t>(expert * ffn + out_row) * hidden_row_bytes;
                for (int64_t i = idx; i < hidden; ++i) {
                    gate[r] += x[i] * moe_packed_value(dtype, gate_exps + row_index, i);
                    up[r] += x[i] * moe_packed_value(dtype, up_exps + row_index, i);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < kRowTile; ++r) {
        const int out_row = first_row + r;
        if (out_row >= ffn) {
            break;
        }
        const float g = warp_reduce_sum(gate[r]);
        const float u = warp_reduce_sum(up[r]);
        if (lane == 0) {
            act[static_cast<int64_t>(slot_index) * ffn + out_row] =
                (g / (1.0f + expf(-g))) * u;
        }
    }
}

// moe_down_selected_kernel computes kRowTile down-projection rows for one
// selected expert of one token, sharing each activation span load across the
// output-row tile.
template <MoeCodebook kCodebook, int kRowTile>
__global__ void moe_down_selected_kernel(
    const float * act, const int32_t * ids, const uint8_t * down_exps, float * out,
    int rows, int used, int hidden, int ffn, uint64_t ffn_row_bytes,
    uint32_t dtype) {
    const int lane = threadIdx.x & 31;
    const int first_row = (blockIdx.x * kWarps + (threadIdx.x >> 5)) * kRowTile;
    const int slot_index = blockIdx.y;
    if (first_row >= hidden || slot_index >= rows * used) {
        return;
    }
    const int expert = ids[slot_index];
    const float * x = act + static_cast<int64_t>(slot_index) * ffn;
    float acc[kRowTile];
    #pragma unroll
    for (int r = 0; r < kRowTile; ++r) {
        acc[r] = 0.0f;
    }
    for (int64_t base = 0; base < ffn; base += kStepK) {
        const int64_t idx = base + kLaneValues * lane;
        if (idx + kLaneValues <= ffn) {
            float xv[kLaneValues];
            const float4 lo = *reinterpret_cast<const float4 *>(x + idx);
            const float4 hi = *reinterpret_cast<const float4 *>(x + idx + 4);
            xv[0] = lo.x;
            xv[1] = lo.y;
            xv[2] = lo.z;
            xv[3] = lo.w;
            xv[4] = hi.x;
            xv[5] = hi.y;
            xv[6] = hi.z;
            xv[7] = hi.w;
            #pragma unroll
            for (int r = 0; r < kRowTile; ++r) {
                const int out_row = first_row + r;
                if (out_row >= hidden) {
                    break;
                }
                const int64_t row_index =
                    static_cast<int64_t>(expert * hidden + out_row) * ffn_row_bytes;
                float w[kLaneValues];
                moe_span8<kCodebook>(dtype, down_exps + row_index, idx, w);
                acc[r] += moe_dot_values(xv, w);
            }
        } else {
            #pragma unroll
            for (int r = 0; r < kRowTile; ++r) {
                const int out_row = first_row + r;
                if (out_row >= hidden) {
                    break;
                }
                const int64_t row_index =
                    static_cast<int64_t>(expert * hidden + out_row) * ffn_row_bytes;
                for (int64_t i = idx; i < ffn; ++i) {
                    acc[r] += x[i] * moe_packed_value(dtype, down_exps + row_index, i);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < kRowTile; ++r) {
        const int out_row = first_row + r;
        if (out_row >= hidden) {
            break;
        }
        const float sum = warp_reduce_sum(acc[r]);
        if (lane == 0) {
            out[static_cast<int64_t>(slot_index) * hidden + out_row] = sum;
        }
    }
}

// moe_shared_add_kernel adds the sigmoid-gated shared expert output to the
// residual stream. The gate is one dot product of the per-layer gate vector
// with the normalized row.
template <bool kVector>
__global__ void moe_shared_add_kernel(float * x, const float * src,
                                      const void * gate, const float * norm,
                                      int rows, int hidden, uint32_t dtype) {
    const int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const float * n = norm + static_cast<int64_t>(row) * hidden;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float w = dtype == YUUKA_DTYPE_BF16
            ? load_bf16_device(static_cast<const uint8_t *>(gate) + int64_t(i) * 2)
            : static_cast<const float *>(gate)[i];
        sum += w * n[i];
    }
    __shared__ float scratch[kThreads];
    sum = block_reduce_sum<kThreads>(sum, scratch);
    const float weight = 1.0f / (1.0f + expf(-sum));
    if constexpr (kVector) {
        const int64_t offset = int64_t(row) * hidden;
        auto * dst = reinterpret_cast<float4 *>(x + offset);
        const auto * values = reinterpret_cast<const float4 *>(src + offset);
        for (int i = threadIdx.x; i < hidden / 4; i += blockDim.x) {
            float4 result = dst[i];
            const float4 value = values[i];
            result.x += weight * value.x;
            result.y += weight * value.y;
            result.z += weight * value.z;
            result.w += weight * value.w;
            dst[i] = result;
        }
    } else {
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
            const int64_t index = int64_t(row) * hidden + i;
            x[index] += weight * src[index];
        }
    }
}


// The fused MoE reduce + hyper-connection combine stages four streams with the
// same per-stream reduction tree as the hyper-connection kernels.
constexpr unsigned kNormThreads = kThreads / 4;
constexpr unsigned kWave = 32;
constexpr unsigned kStreamsPerRow = 4;
constexpr size_t kMaxCombineStageBytes = 56 * 1024;

// unpack_f16x4 widens four F16 halfs stored as two dwords into one float4.
__device__ __forceinline__ float4 unpack_f16x4(uint2 packed) {
    const float2 lo = __half22float2(__builtin_bit_cast(__half2, packed.x));
    const float2 hi = __half22float2(__builtin_bit_cast(__half2, packed.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

// moe_reduce_hc_combine_q8 fuses the three passes that follow the routed expert
// down projection into one: the weighted sum of the routed expert rows plus the
// gated shared expert, the hyper-connection residual update, and the next
// mixer's norm, Q8_1 quantization, and Q8_0/K-quant injection dots.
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
template <bool kExpertF16, bool kStageRow, uint32_t kInjectDType,
          bool kTiledOut = false>
__global__ void moe_reduce_hc_combine_q8(
    float * residual, const void * expert_out, const float * weights,
    const float * shared_out, const void * shared_gate, const float * shared_norm,
    const float * inject, const float * norm_w, const uint8_t * inject_w,
    float * inject_out, float * scales, int8_t * qs, float2 * ds,
    int used, int hidden, int streams, float eps, uint32_t gate_dtype,
    uint64_t inject_row_bytes) {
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
    const bool expert_f16_vec8 = kExpertF16 && (hidden % 8 == 0) &&
                                 (reinterpret_cast<uintptr_t>(expert_out) % 16 == 0);
    if constexpr (kExpertF16) {
        if (expert_f16_vec8) {
            // Eight columns per lane per iteration: one 16-byte vector load per
            // expert row unpacks two float4 accumulators. The per-column slot
            // order, shared term, and residual form match the four-column loop
            // below bit for bit.
            using Vec4u = uint32_t __attribute__((ext_vector_type(4)));
            const uint64_t w8 = hidden / 8;
            for (uint64_t col = threadIdx.x; col < w8; col += kThreads) {
                float4 sum0{}, sum1{};
                for (int slot = 0; slot < used; ++slot) {
                    const int64_t offset =
                        (int64_t(row) * used + slot) * int64_t(w8) + int64_t(col);
                    const Vec4u packed = __builtin_nontemporal_load(
                        static_cast<const Vec4u *>(expert_out) + offset);
                    const float4 value0 = unpack_f16x4(make_uint2(packed[0], packed[1]));
                    const float4 value1 = unpack_f16x4(make_uint2(packed[2], packed[3]));
                    const float weight = weight_row[slot];
                    sum0.x += weight * value0.x;
                    sum0.y += weight * value0.y;
                    sum0.z += weight * value0.z;
                    sum0.w += weight * value0.w;
                    sum1.x += weight * value1.x;
                    sum1.y += weight * value1.y;
                    sum1.z += weight * value1.z;
                    sum1.w += weight * value1.w;
                }
                const uint64_t c0 = col * 2;
                const float4 sh0 = shared_out_row[c0];
                const float4 sh1 = shared_out_row[c0 + 1];
                sum0.x += shared_weight * sh0.x;
                sum0.y += shared_weight * sh0.y;
                sum0.z += shared_weight * sh0.z;
                sum0.w += shared_weight * sh0.w;
                sum1.x += shared_weight * sh1.x;
                sum1.y += shared_weight * sh1.y;
                sum1.z += shared_weight * sh1.z;
                sum1.w += shared_weight * sh1.w;
                #pragma unroll
                for (unsigned s = 0; s < kStreamsPerRow; ++s) {
                    float4 * dst0 = reinterpret_cast<float4 *>(residual) +
                                    (row * streams + s) * w4 + c0;
                    const float4 r0 = *dst0;
                    const float4 v0 = make_float4(r0.x + gates[s] * sum0.x,
                                                  r0.y + gates[s] * sum0.y,
                                                  r0.z + gates[s] * sum0.z,
                                                  r0.w + gates[s] * sum0.w);
                    *dst0 = v0;
                    float4 * dst1 = dst0 + 1;
                    const float4 r1 = *dst1;
                    const float4 v1 = make_float4(r1.x + gates[s] * sum1.x,
                                                  r1.y + gates[s] * sum1.y,
                                                  r1.z + gates[s] * sum1.z,
                                                  r1.w + gates[s] * sum1.w);
                    *dst1 = v1;
                    if constexpr (kStageRow) {
                        stage[s * w4 + c0] = v0;
                        stage[s * w4 + c0 + 1] = v1;
                    }
                }
            }
        }
    }
    if (!expert_f16_vec8) {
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

    // Q8_1 digits, block scales, and the four Q8_0/K-quant injection dots.
    const int warp = threadIdx.x / kWave;
    const int lane = threadIdx.x % kWave;
    const uint64_t warps_per_row = width / 128;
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
        #pragma unroll
        for (int out = 0; out < 4; ++out) {
            const uint8_t * irow = inject_w + static_cast<uint64_t>(out) * inject_row_bytes;
            hc_inject4<kInjectDType>(irow, col0, value, inject_dot[out]);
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

} // namespace

namespace yuuka {

namespace {

// moe_codebook maps a dtype to the compile-time decode form of the expert
// kernels.
MoeCodebook moe_codebook(uint32_t dtype) {
    switch (dtype) {
    case YUUKA_DTYPE_IQ1_M:
        return MoeCodebook::IQ1M;
    case YUUKA_DTYPE_IQ2_XS:
        return MoeCodebook::IQ2XS;
    case YUUKA_DTYPE_IQ2_XXS:
        return MoeCodebook::IQ2XXS;
    case YUUKA_DTYPE_IQ2_S:
        return MoeCodebook::IQ2S;
    case YUUKA_DTYPE_IQ3_S:
        return MoeCodebook::IQ3S;
    case YUUKA_DTYPE_IQ3_XXS:
        return MoeCodebook::IQ3XXS;
    case YUUKA_DTYPE_IQ4_NL:
        return MoeCodebook::IQ4NL;
    case YUUKA_DTYPE_IQ4_XS:
        return MoeCodebook::IQ4XS;
    case YUUKA_DTYPE_Q2_0:
        return MoeCodebook::Q2_0;
    default:
        return MoeCodebook::Generic;
    }
}

// moe_route_grid selects the route instantiation whose per-lane register set
// covers the expert count. The bound is 32 values per lane, so up to 1024
// experts; the launcher rejects a larger count instead of silently truncating
// the candidate set.
int moe_route_per_lane(int experts) {
    const int needed = (experts + 31) / 32;
    if (needed <= 1) {
        return 1;
    }
    if (needed <= 2) {
        return 2;
    }
    if (needed <= 4) {
        return 4;
    }
    if (needed <= 8) {
        return 8;
    }
    if (needed <= 16) {
        return 16;
    }
    if (needed <= 32) {
        return 32;
    }
    return 0;
}

} // namespace

int launch_moe_route(const float * logits, int rows, int experts, int used,
                     int bucket_capacity, int32_t * ids, float * weights,
                     int32_t * counts, int32_t * assign_rows,
                     int32_t * assign_slots, float * assign_weights,
                     int32_t * offsets, hipStream_t stream, void * tiles,
                     void * f16_tiles, uint32_t flags) {
    const bool padded = f16_tiles != nullptr;
    if (rows <= 0 || experts <= 0 || used <= 0 || used > experts ||
        bucket_capacity < rows * used ||
        ((tiles != nullptr || f16_tiles != nullptr) && offsets == nullptr) ||
        (tiles != nullptr && f16_tiles != nullptr) ||
        (padded && offsets == nullptr)) {
        return YUUKA_ERR_INVALID_ARGUMENT;
    }
    const int per_lane = moe_route_per_lane(experts);
    if (per_lane == 0) {
        return YUUKA_ERR_INVALID_ARGUMENT;
    }
    const hipError_t err =
        hipMemsetAsync(counts, 0, static_cast<size_t>(experts) * sizeof(int32_t), stream);
    if (err != hipSuccess) {
        return YUUKA_ERR_DEVICE;
    }
    const dim3 grid(static_cast<unsigned>((rows + kWarps - 1) / kWarps));
    int32_t * sparse_rows = offsets == nullptr ? assign_rows : nullptr;
    #define YUUKA_LAUNCH_MOE_ROUTE(PER_LANE)                                          \
        moe_route_kernel<PER_LANE, true><<<grid, kThreads, 0, stream>>>(                \
            logits, rows, experts, used, bucket_capacity, ids, weights, counts,        \
            sparse_rows, assign_slots, assign_weights)
    switch (per_lane) {
    case 1:
        YUUKA_LAUNCH_MOE_ROUTE(1);
        break;
    case 2:
        YUUKA_LAUNCH_MOE_ROUTE(2);
        break;
    case 4:
        YUUKA_LAUNCH_MOE_ROUTE(4);
        break;
    case 8:
        YUUKA_LAUNCH_MOE_ROUTE(8);
        break;
    case 16:
        YUUKA_LAUNCH_MOE_ROUTE(16);
        break;
    default:
        YUUKA_LAUNCH_MOE_ROUTE(32);
        break;
    }
    #undef YUUKA_LAUNCH_MOE_ROUTE
    if (hipGetLastError() != hipSuccess) {
        return YUUKA_ERR_DEVICE;
    }
    if (offsets != nullptr) {
        const int pad_align = padded ? 16 : 1;
        moe_route_prefix_sum_kernel<<<1, per_lane * 32, 0, stream>>>(
            counts, offsets, experts, pad_align);
        if (hipGetLastError() != hipSuccess) {
            return YUUKA_ERR_DEVICE;
        }
        const int slots = rows * used;
        if ((flags & YUUKA_OP_FLAG_MOE_LEGACY_SCATTER) != 0) {
            const unsigned blocks = static_cast<unsigned>((experts + kThreads - 1) / kThreads);
            moe_route_scatter_kernel<<<blocks, kThreads, 0, stream>>>(
                ids, weights, counts, offsets, assign_rows, assign_slots, assign_weights,
                slots, used, experts, pad_align);
        } else {
            const unsigned blocks =
                static_cast<unsigned>((experts + kWarps - 1) / kWarps);
            moe_route_scatter_ordered_kernel<<<blocks, kThreads, 0, stream>>>(
                ids, weights, counts, offsets, assign_rows, assign_slots, assign_weights,
                slots, used, experts, pad_align);
        }
        if (hipGetLastError() != hipSuccess) {
            return YUUKA_ERR_DEVICE;
        }
        if (tiles != nullptr) {
            yuuka_moe_tiles_layout layout{};
            if (!yuuka_moe_tiles_compute_layout(uint64_t(rows), uint64_t(experts), uint64_t(used), &layout)) {
                return YUUKA_ERR_INVALID_ARGUMENT;
            }
            moe_route_build_tiles_kernel<<<1, kThreads, 0, stream>>>(
                counts, tiles, experts, layout.off_small16, layout.off_large32, layout.off_large64);
            if (hipGetLastError() != hipSuccess) {
                return YUUKA_ERR_DEVICE;
            }
        }
        if (f16_tiles != nullptr) {
            moe_route_build_f16_tiles_kernel<<<1, 32, 0, stream>>>(
                counts, f16_tiles, experts);
            if (hipGetLastError() != hipSuccess) {
                return YUUKA_ERR_DEVICE;
            }
        }
    }
    return YUUKA_OK;
}

// launch_moe_route_selected is the decode and verify router form. It skips the
// count memset and assignment atomics because the selected-expert kernels
// consume only the ids and weights. One warp owns one row, so the multi-row
// verify block runs several rows in one launch with the same top-k and softmax
// arithmetic as the binned kernel.
int launch_moe_route_selected(const float * logits, int rows, int experts, int used,
                              int32_t * ids, float * weights,
                              hipStream_t stream) {
    if (logits == nullptr || ids == nullptr || weights == nullptr ||
        rows <= 0 || experts <= 0 || experts > 1024 || used <= 0 ||
        used > experts || used > 32) {
        return YUUKA_ERR_INVALID_ARGUMENT;
    }
    const int per_lane = moe_route_per_lane(experts);
    if (per_lane == 0) {
        return YUUKA_ERR_INVALID_ARGUMENT;
    }
    const dim3 grid(static_cast<unsigned>((rows + kWarps - 1) / kWarps));
    const unsigned threads = static_cast<unsigned>(min(rows, kWarps) * 32);
    #define YUUKA_LAUNCH_MOE_ROUTE_SELECTED(PER_LANE)                                  \
        moe_route_kernel<PER_LANE, false><<<grid, threads, 0, stream>>>(                \
            logits, rows, experts, used, 1, ids, weights, nullptr, nullptr, nullptr,    \
            nullptr)
    switch (per_lane) {
    case 1:
        YUUKA_LAUNCH_MOE_ROUTE_SELECTED(1);
        break;
    case 2:
        YUUKA_LAUNCH_MOE_ROUTE_SELECTED(2);
        break;
    case 4:
        YUUKA_LAUNCH_MOE_ROUTE_SELECTED(4);
        break;
    case 8:
        YUUKA_LAUNCH_MOE_ROUTE_SELECTED(8);
        break;
    case 16:
        YUUKA_LAUNCH_MOE_ROUTE_SELECTED(16);
        break;
    default:
        YUUKA_LAUNCH_MOE_ROUTE_SELECTED(32);
        break;
    }
    #undef YUUKA_LAUNCH_MOE_ROUTE_SELECTED
    if (hipGetLastError() != hipSuccess) {
        return YUUKA_ERR_DEVICE;
    }
    return YUUKA_OK;
}

void launch_moe_gate_up_grouped(const float * norm, const void * gate_exps,
                                const void * up_exps, const int32_t * counts,
                                const int32_t * assign_rows,
                                const int32_t * assign_slots, float * gate_out,
                                float * up_out, int rows, int experts, int used,
                                int hidden, int ffn, uint64_t hidden_row_bytes,
                                uint32_t dtype, const int32_t * offsets, hipStream_t stream) {
    if (rows <= 0 || experts <= 0 || used <= 0 || hidden <= 0 || ffn <= 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned>(experts),
                    static_cast<unsigned>((ffn + kRowsPerBlock - 1) / kRowsPerBlock));
    const auto * gate = static_cast<const uint8_t *>(gate_exps);
    const auto * up = static_cast<const uint8_t *>(up_exps);
    #define YUUKA_LAUNCH_MOE_GATE_UP_GROUPED(CODEBOOK, TILE)                           \
        moe_gate_up_grouped_kernel<CODEBOOK, TILE><<<grid, kThreads, 0, stream>>>(            \
            norm, gate, up, counts, assign_rows, assign_slots, gate_out, up_out,       \
            rows, experts, used, hidden, ffn, hidden_row_bytes, dtype, offsets)
    switch (moe_codebook(dtype)) {
    case MoeCodebook::IQ1M:
        YUUKA_LAUNCH_MOE_GATE_UP_GROUPED(MoeCodebook::IQ1M, kAssignTileIQ);
        break;
    case MoeCodebook::IQ2XS:
        YUUKA_LAUNCH_MOE_GATE_UP_GROUPED(MoeCodebook::IQ2XS, kAssignTileIQ);
        break;
    case MoeCodebook::IQ2XXS:
        YUUKA_LAUNCH_MOE_GATE_UP_GROUPED(MoeCodebook::IQ2XXS, kAssignTileIQ);
        break;
    case MoeCodebook::IQ2S:
        YUUKA_LAUNCH_MOE_GATE_UP_GROUPED(MoeCodebook::IQ2S, kAssignTileIQ);
        break;
    case MoeCodebook::IQ3S:
        YUUKA_LAUNCH_MOE_GATE_UP_GROUPED(MoeCodebook::IQ3S, kAssignTileIQ);
        break;
    case MoeCodebook::IQ3XXS:
        YUUKA_LAUNCH_MOE_GATE_UP_GROUPED(MoeCodebook::IQ3XXS, kAssignTileIQ);
        break;
    case MoeCodebook::IQ4NL:
        YUUKA_LAUNCH_MOE_GATE_UP_GROUPED(MoeCodebook::IQ4NL, kAssignTileIQ);
        break;
    case MoeCodebook::IQ4XS:
        YUUKA_LAUNCH_MOE_GATE_UP_GROUPED(MoeCodebook::IQ4XS, kAssignTileIQ);
        break;
    case MoeCodebook::Q2_0:
        YUUKA_LAUNCH_MOE_GATE_UP_GROUPED(MoeCodebook::Q2_0, kAssignTileIQ);
        break;
    default:
        YUUKA_LAUNCH_MOE_GATE_UP_GROUPED(MoeCodebook::Generic, kAssignTileGeneric);
        break;
    }
    #undef YUUKA_LAUNCH_MOE_GATE_UP_GROUPED
}

void launch_moe_down_grouped(const float * act, const void * down_exps,
                             const int32_t * counts, const int32_t * assign_rows,
                             const int32_t * assign_slots, float * out, int rows,
                             int experts, int used, int hidden, int ffn,
                             uint64_t ffn_row_bytes, uint32_t dtype,
                             const int32_t * offsets, hipStream_t stream) {
    if (rows <= 0 || experts <= 0 || used <= 0 || hidden <= 0 || ffn <= 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned>(experts),
                    static_cast<unsigned>((hidden + kRowsPerBlock - 1) / kRowsPerBlock));
    const auto * down = static_cast<const uint8_t *>(down_exps);
    #define YUUKA_LAUNCH_MOE_DOWN_GROUPED(CODEBOOK, TILE)                              \
        moe_down_grouped_kernel<CODEBOOK, TILE><<<grid, kThreads, 0, stream>>>(               \
            act, down, counts, assign_rows, assign_slots, out, rows, experts, used,     \
            hidden, ffn, ffn_row_bytes, dtype, offsets)
    switch (moe_codebook(dtype)) {
    case MoeCodebook::IQ1M:
        YUUKA_LAUNCH_MOE_DOWN_GROUPED(MoeCodebook::IQ1M, kAssignTileIQ);
        break;
    case MoeCodebook::IQ2XS:
        YUUKA_LAUNCH_MOE_DOWN_GROUPED(MoeCodebook::IQ2XS, kAssignTileIQ);
        break;
    case MoeCodebook::IQ2XXS:
        YUUKA_LAUNCH_MOE_DOWN_GROUPED(MoeCodebook::IQ2XXS, kAssignTileIQ);
        break;
    case MoeCodebook::IQ2S:
        YUUKA_LAUNCH_MOE_DOWN_GROUPED(MoeCodebook::IQ2S, kAssignTileIQ);
        break;
    case MoeCodebook::IQ3S:
        YUUKA_LAUNCH_MOE_DOWN_GROUPED(MoeCodebook::IQ3S, kAssignTileIQ);
        break;
    case MoeCodebook::IQ3XXS:
        YUUKA_LAUNCH_MOE_DOWN_GROUPED(MoeCodebook::IQ3XXS, kAssignTileIQ);
        break;
    case MoeCodebook::IQ4NL:
        YUUKA_LAUNCH_MOE_DOWN_GROUPED(MoeCodebook::IQ4NL, kAssignTileIQ);
        break;
    case MoeCodebook::IQ4XS:
        YUUKA_LAUNCH_MOE_DOWN_GROUPED(MoeCodebook::IQ4XS, kAssignTileIQ);
        break;
    case MoeCodebook::Q2_0:
        YUUKA_LAUNCH_MOE_DOWN_GROUPED(MoeCodebook::Q2_0, kAssignTileIQ);
        break;
    default:
        YUUKA_LAUNCH_MOE_DOWN_GROUPED(MoeCodebook::Generic, kAssignTileGeneric);
        break;
    }
    #undef YUUKA_LAUNCH_MOE_DOWN_GROUPED
}

// launch_moe_gate_up_grouped_ws and launch_moe_down_grouped_ws run the typed
// grouped kernels. The IQ codebooks keep their span decoders; every general
// matvec dtype is instantiated with its own compile-time decode.
void launch_moe_gate_up_grouped_ws(const float * norm, const void * gate_exps,
                                   const void * up_exps, const int32_t * counts,
                                   const int32_t * assign_rows,
                                   const int32_t * assign_slots, float * gate_out,
                                   float * up_out, int rows, int experts, int used,
                                   int hidden, int ffn, uint64_t hidden_row_bytes,
                                   uint32_t dtype, const int32_t * offsets,
                                   hipStream_t stream) {
    if (rows <= 0 || experts <= 0 || used <= 0 || hidden <= 0 || ffn <= 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned>(experts),
                    static_cast<unsigned>((ffn + kRowsPerBlock - 1) / kRowsPerBlock));
    const auto * gate = static_cast<const uint8_t *>(gate_exps);
    const auto * up = static_cast<const uint8_t *>(up_exps);
    #define YUUKA_LAUNCH_MOE_GATE_UP_GROUPED_WS(CODEBOOK, DTYPE, TILE)                 \
        moe_gate_up_grouped_ws_kernel<CODEBOOK, DTYPE, TILE>                                  \
            <<<grid, kThreads, 0, stream>>>(                                                  \
                norm, gate, up, counts, assign_rows, assign_slots, gate_out, up_out,   \
                rows, experts, used, hidden, ffn, hidden_row_bytes, dtype, offsets)
    switch (moe_codebook(dtype)) {
    case MoeCodebook::IQ1M:
        YUUKA_LAUNCH_MOE_GATE_UP_GROUPED_WS(MoeCodebook::IQ1M, 0, kAssignTileIQ);
        break;
    case MoeCodebook::IQ2XS:
        YUUKA_LAUNCH_MOE_GATE_UP_GROUPED_WS(MoeCodebook::IQ2XS, 0, kAssignTileIQ);
        break;
    case MoeCodebook::IQ2XXS:
        YUUKA_LAUNCH_MOE_GATE_UP_GROUPED_WS(MoeCodebook::IQ2XXS, 0, kAssignTileIQ);
        break;
    case MoeCodebook::IQ2S:
        YUUKA_LAUNCH_MOE_GATE_UP_GROUPED_WS(MoeCodebook::IQ2S, 0, kAssignTileIQ);
        break;
    case MoeCodebook::IQ3S:
        YUUKA_LAUNCH_MOE_GATE_UP_GROUPED_WS(MoeCodebook::IQ3S, 0, kAssignTileIQ);
        break;
    case MoeCodebook::IQ3XXS:
        YUUKA_LAUNCH_MOE_GATE_UP_GROUPED_WS(MoeCodebook::IQ3XXS, 0, kAssignTileIQ);
        break;
    case MoeCodebook::IQ4NL:
        YUUKA_LAUNCH_MOE_GATE_UP_GROUPED_WS(MoeCodebook::IQ4NL, 0, kAssignTileIQ);
        break;
    case MoeCodebook::IQ4XS:
        YUUKA_LAUNCH_MOE_GATE_UP_GROUPED_WS(MoeCodebook::IQ4XS, 0, kAssignTileIQ);
        break;
    case MoeCodebook::Q2_0:
        YUUKA_LAUNCH_MOE_GATE_UP_GROUPED_WS(MoeCodebook::Q2_0, 0, kAssignTileIQ);
        break;
    default:
        switch (dtype) {
        case YUUKA_DTYPE_F32:
            YUUKA_LAUNCH_MOE_GATE_UP_GROUPED_WS(MoeCodebook::Generic, YUUKA_DTYPE_F32, kAssignTileGeneric);
            break;
        case YUUKA_DTYPE_F16:
            YUUKA_LAUNCH_MOE_GATE_UP_GROUPED_WS(MoeCodebook::Generic, YUUKA_DTYPE_F16, kAssignTileGeneric);
            break;
        case YUUKA_DTYPE_BF16:
            YUUKA_LAUNCH_MOE_GATE_UP_GROUPED_WS(MoeCodebook::Generic, YUUKA_DTYPE_BF16, kAssignTileGeneric);
            break;
        case YUUKA_DTYPE_Q4_0:
            YUUKA_LAUNCH_MOE_GATE_UP_GROUPED_WS(MoeCodebook::Generic, YUUKA_DTYPE_Q4_0, kAssignTileGeneric);
            break;
        case YUUKA_DTYPE_Q5_0:
            YUUKA_LAUNCH_MOE_GATE_UP_GROUPED_WS(MoeCodebook::Generic, YUUKA_DTYPE_Q5_0, kAssignTileGeneric);
            break;
        case YUUKA_DTYPE_Q8_0:
            YUUKA_LAUNCH_MOE_GATE_UP_GROUPED_WS(MoeCodebook::Generic, YUUKA_DTYPE_Q8_0, kAssignTileGeneric);
            break;
        case YUUKA_DTYPE_Q4_K:
            YUUKA_LAUNCH_MOE_GATE_UP_GROUPED_WS(MoeCodebook::Generic, YUUKA_DTYPE_Q4_K, kAssignTileGeneric);
            break;
        case YUUKA_DTYPE_Q5_K:
            YUUKA_LAUNCH_MOE_GATE_UP_GROUPED_WS(MoeCodebook::Generic, YUUKA_DTYPE_Q5_K, kAssignTileGeneric);
            break;
        case YUUKA_DTYPE_Q6_K:
            YUUKA_LAUNCH_MOE_GATE_UP_GROUPED_WS(MoeCodebook::Generic, YUUKA_DTYPE_Q6_K, kAssignTileGeneric);
            break;
        default:
            break;
        }
        break;
    }
    #undef YUUKA_LAUNCH_MOE_GATE_UP_GROUPED_WS
}

void launch_moe_down_grouped_ws(const float * act, const void * down_exps,
                                const int32_t * counts, const int32_t * assign_rows,
                                const int32_t * assign_slots, float * out, int rows,
                                int experts, int used, int hidden, int ffn,
                                uint64_t ffn_row_bytes, uint32_t dtype,
                                const int32_t * offsets, hipStream_t stream) {
    if (rows <= 0 || experts <= 0 || used <= 0 || hidden <= 0 || ffn <= 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned>(experts),
                    static_cast<unsigned>((hidden + kRowsPerBlock - 1) / kRowsPerBlock));
    const auto * down = static_cast<const uint8_t *>(down_exps);
    #define YUUKA_LAUNCH_MOE_DOWN_GROUPED_WS(CODEBOOK, DTYPE, TILE)                    \
        moe_down_grouped_ws_kernel<CODEBOOK, DTYPE, TILE>                                     \
            <<<grid, kThreads, 0, stream>>>(                                                  \
                act, down, counts, assign_rows, assign_slots, out, rows, experts, used, \
                hidden, ffn, ffn_row_bytes, dtype, offsets)
    switch (moe_codebook(dtype)) {
    case MoeCodebook::IQ1M:
        YUUKA_LAUNCH_MOE_DOWN_GROUPED_WS(MoeCodebook::IQ1M, 0, kAssignTileIQ);
        break;
    case MoeCodebook::IQ2XS:
        YUUKA_LAUNCH_MOE_DOWN_GROUPED_WS(MoeCodebook::IQ2XS, 0, kAssignTileIQ);
        break;
    case MoeCodebook::IQ2XXS:
        YUUKA_LAUNCH_MOE_DOWN_GROUPED_WS(MoeCodebook::IQ2XXS, 0, kAssignTileIQ);
        break;
    case MoeCodebook::IQ2S:
        YUUKA_LAUNCH_MOE_DOWN_GROUPED_WS(MoeCodebook::IQ2S, 0, kAssignTileIQ);
        break;
    case MoeCodebook::IQ3S:
        YUUKA_LAUNCH_MOE_DOWN_GROUPED_WS(MoeCodebook::IQ3S, 0, kAssignTileIQ);
        break;
    case MoeCodebook::IQ3XXS:
        YUUKA_LAUNCH_MOE_DOWN_GROUPED_WS(MoeCodebook::IQ3XXS, 0, kAssignTileIQ);
        break;
    case MoeCodebook::IQ4NL:
        YUUKA_LAUNCH_MOE_DOWN_GROUPED_WS(MoeCodebook::IQ4NL, 0, kAssignTileIQ);
        break;
    case MoeCodebook::IQ4XS:
        YUUKA_LAUNCH_MOE_DOWN_GROUPED_WS(MoeCodebook::IQ4XS, 0, kAssignTileIQ);
        break;
    case MoeCodebook::Q2_0:
        YUUKA_LAUNCH_MOE_DOWN_GROUPED_WS(MoeCodebook::Q2_0, 0, kAssignTileIQ);
        break;
    default:
        switch (dtype) {
        case YUUKA_DTYPE_F32:
            YUUKA_LAUNCH_MOE_DOWN_GROUPED_WS(MoeCodebook::Generic, YUUKA_DTYPE_F32, kAssignTileGeneric);
            break;
        case YUUKA_DTYPE_F16:
            YUUKA_LAUNCH_MOE_DOWN_GROUPED_WS(MoeCodebook::Generic, YUUKA_DTYPE_F16, kAssignTileGeneric);
            break;
        case YUUKA_DTYPE_BF16:
            YUUKA_LAUNCH_MOE_DOWN_GROUPED_WS(MoeCodebook::Generic, YUUKA_DTYPE_BF16, kAssignTileGeneric);
            break;
        case YUUKA_DTYPE_Q4_0:
            YUUKA_LAUNCH_MOE_DOWN_GROUPED_WS(MoeCodebook::Generic, YUUKA_DTYPE_Q4_0, kAssignTileGeneric);
            break;
        case YUUKA_DTYPE_Q5_0:
            YUUKA_LAUNCH_MOE_DOWN_GROUPED_WS(MoeCodebook::Generic, YUUKA_DTYPE_Q5_0, kAssignTileGeneric);
            break;
        case YUUKA_DTYPE_Q8_0:
            YUUKA_LAUNCH_MOE_DOWN_GROUPED_WS(MoeCodebook::Generic, YUUKA_DTYPE_Q8_0, kAssignTileGeneric);
            break;
        case YUUKA_DTYPE_Q4_K:
            YUUKA_LAUNCH_MOE_DOWN_GROUPED_WS(MoeCodebook::Generic, YUUKA_DTYPE_Q4_K, kAssignTileGeneric);
            break;
        case YUUKA_DTYPE_Q5_K:
            YUUKA_LAUNCH_MOE_DOWN_GROUPED_WS(MoeCodebook::Generic, YUUKA_DTYPE_Q5_K, kAssignTileGeneric);
            break;
        case YUUKA_DTYPE_Q6_K:
            YUUKA_LAUNCH_MOE_DOWN_GROUPED_WS(MoeCodebook::Generic, YUUKA_DTYPE_Q6_K, kAssignTileGeneric);
            break;
        default:
            break;
        }
        break;
    }
    #undef YUUKA_LAUNCH_MOE_DOWN_GROUPED_WS
}

void launch_moe_gate_up_grouped_q8(const int8_t * norm_qs,
                                   const float2 * norm_ds, const void * gate_exps,
                                   const void * up_exps, const int32_t * counts,
                                   const int32_t * assign_rows,
                                   const int32_t * assign_slots, float * gate_out,
                                   float * up_out, int rows, int experts, int used,
                                   int hidden, int ffn, uint64_t hidden_row_bytes,
                                   uint32_t dtype, const int32_t * offsets, hipStream_t stream) {
    if (rows <= 0 || experts <= 0 || used <= 0 || hidden <= 0 || ffn <= 0 ||
        hidden % kQ8StepK != 0 || ffn % kQ8StepK != 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned>(experts),
                    static_cast<unsigned>((ffn + kQ8RowsPerBlock - 1) / kQ8RowsPerBlock));
    const auto * gate = static_cast<const uint8_t *>(gate_exps);
    const auto * up = static_cast<const uint8_t *>(up_exps);
    #define YUUKA_LAUNCH_MOE_GATE_UP_GROUPED_Q8(CODEBOOK)                              \
        moe_gate_up_grouped_q8_kernel<CODEBOOK><<<grid, kThreads, 0, stream>>>(        \
            norm_qs, norm_ds, gate, up, counts, assign_rows, assign_slots, gate_out,   \
            up_out, rows, used, hidden, ffn, hidden_row_bytes, offsets)
    switch (moe_codebook(dtype)) {
    case MoeCodebook::IQ2XXS:
        YUUKA_LAUNCH_MOE_GATE_UP_GROUPED_Q8(MoeCodebook::IQ2XXS);
        break;
    case MoeCodebook::IQ2XS:
        YUUKA_LAUNCH_MOE_GATE_UP_GROUPED_Q8(MoeCodebook::IQ2XS);
        break;
    case MoeCodebook::IQ2S:
        YUUKA_LAUNCH_MOE_GATE_UP_GROUPED_Q8(MoeCodebook::IQ2S);
        break;
    case MoeCodebook::IQ3S:
        YUUKA_LAUNCH_MOE_GATE_UP_GROUPED_Q8(MoeCodebook::IQ3S);
        break;
    default:
        break;
    }
    #undef YUUKA_LAUNCH_MOE_GATE_UP_GROUPED_Q8
}

void launch_moe_down_grouped_q8(const int8_t * act_qs, const float2 * act_ds,
                                const void * down_exps, const int32_t * counts,
                                const int32_t * assign_rows,
                                const int32_t * assign_slots, float * out, int rows,
                                int experts, int used, int hidden, int ffn,
                                uint64_t ffn_row_bytes, uint32_t dtype,
                                const int32_t * offsets, hipStream_t stream) {
    if (rows <= 0 || experts <= 0 || used <= 0 || hidden <= 0 || ffn <= 0 ||
        hidden % kQ8StepK != 0 || ffn % kQ8StepK != 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned>(experts),
                    static_cast<unsigned>((hidden + kQ8RowsPerBlock - 1) / kQ8RowsPerBlock));
    const auto * down = static_cast<const uint8_t *>(down_exps);
    #define YUUKA_LAUNCH_MOE_DOWN_GROUPED_Q8(CODEBOOK)                                 \
        moe_down_grouped_q8_kernel<CODEBOOK><<<grid, kThreads, 0, stream>>>(           \
            act_qs, act_ds, down, counts, assign_rows, assign_slots, out, rows,        \
            used, hidden, ffn, ffn_row_bytes, offsets)
    switch (moe_codebook(dtype)) {
    case MoeCodebook::IQ2XXS:
        YUUKA_LAUNCH_MOE_DOWN_GROUPED_Q8(MoeCodebook::IQ2XXS);
        break;
    case MoeCodebook::IQ2XS:
        YUUKA_LAUNCH_MOE_DOWN_GROUPED_Q8(MoeCodebook::IQ2XS);
        break;
    case MoeCodebook::IQ2S:
        YUUKA_LAUNCH_MOE_DOWN_GROUPED_Q8(MoeCodebook::IQ2S);
        break;
    case MoeCodebook::IQ3S:
        YUUKA_LAUNCH_MOE_DOWN_GROUPED_Q8(MoeCodebook::IQ3S);
        break;
    default:
        break;
    }
    #undef YUUKA_LAUNCH_MOE_DOWN_GROUPED_Q8
}

void launch_moe_reduce_add(float * x, const void * expert_out,
                           const float * weights, int rows, int used, int hidden,
                           bool overwrite, hipStream_t stream,
                           bool expert_bf16, const float * shared_out,
                           const void * shared_gate, const float * shared_norm,
                           uint32_t shared_gate_dtype) {
    const bool fused_shared = shared_out != nullptr;
    if (!expert_bf16 && !fused_shared && rows == 1 && hidden % 32 == 0 && used <= 16) {
        if (used == 8) {
            moe_reduce_add_one_kernel<8><<<hidden / 32, 32, 0, stream>>>(
                x, static_cast<const float *>(expert_out), weights, used, hidden, overwrite);
        } else {
            moe_reduce_add_one_kernel<0><<<hidden / 32, 32, 0, stream>>>(
                x, static_cast<const float *>(expert_out), weights, used, hidden, overwrite);
        }
        return;
    }
    const size_t expert_align = expert_bf16 ? alignof(uint2) : alignof(float4);
    const bool use_vec4 = hidden % 4 == 0 &&
                          (reinterpret_cast<uintptr_t>(x) % alignof(float4) == 0) &&
                          (reinterpret_cast<uintptr_t>(expert_out) % expert_align == 0) &&
                          (!fused_shared || reinterpret_cast<uintptr_t>(shared_out) % alignof(float4) == 0);
    auto dispatch = [&](auto bf16_tag, auto shared_tag) {
        constexpr bool kBF16 = decltype(bf16_tag)::value;
        constexpr bool kShared = decltype(shared_tag)::value;
        if (use_vec4) {
            moe_reduce_add_vec4_kernel<kBF16, kShared>
                <<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
                    reinterpret_cast<float4 *>(x), expert_out, weights, used, hidden / 4,
                    overwrite, reinterpret_cast<const float4 *>(shared_out),
                    shared_gate, shared_norm, shared_gate_dtype);
        } else {
            moe_reduce_add_kernel<kBF16, kShared>
                <<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
                    x, expert_out, weights, used, hidden, overwrite,
                    shared_out, shared_gate, shared_norm, shared_gate_dtype);
        }
    };
    if (expert_bf16) {
        if (fused_shared) dispatch(std::true_type{}, std::true_type{});
        else dispatch(std::true_type{}, std::false_type{});
    } else {
        if (fused_shared) dispatch(std::false_type{}, std::true_type{});
        else dispatch(std::false_type{}, std::false_type{});
    }
}

void launch_moe_gate_up_selected(const float * norm, const int32_t * ids,
                                 const void * gate_exps, const void * up_exps,
                                 float * act, int rows, int used, int hidden,
                                 int ffn, uint64_t hidden_row_bytes,
                                 uint32_t dtype, bool force_fp32,
                                 hipStream_t stream) {
    if (rows <= 0 || used <= 0 || hidden <= 0 || ffn <= 0) {
        return;
    }
    const auto * gate = static_cast<const uint8_t *>(gate_exps);
    const auto * up = static_cast<const uint8_t *>(up_exps);
    const auto codebook = moe_codebook(dtype);
    if (rows == 1 && hidden % kStepK == 0) {
        const dim3 tuned_grid(
            static_cast<unsigned>((ffn + kSelectedRowsPerBlock - 1) / kSelectedRowsPerBlock),
            static_cast<unsigned>(used));
        // K-quants take the compile-time typed span decode, which is the same
        // arithmetic as packed_value and bitwise equal to the generic kernel.
        // The IQ codebooks keep their codebook-specific span decoders.
        #define YUUKA_TYPED_CASE(DT) \
            case DT: \
                moe_gate_up_selected_tuned_kernel<MoeCodebook::Generic, DT> \
                    <<<tuned_grid, kSelectedThreads, 0, stream>>>(\
                        norm, ids, gate, up, act, used, hidden, ffn, hidden_row_bytes); \
                return
        if (!force_fp32) {
            switch (dtype) {
                YUUKA_TYPED_CASE(YUUKA_DTYPE_Q4_K);
                YUUKA_TYPED_CASE(YUUKA_DTYPE_Q5_K);
                YUUKA_TYPED_CASE(YUUKA_DTYPE_Q6_K);
                default: break;
            }
        }
        #undef YUUKA_TYPED_CASE
        if (codebook != MoeCodebook::Generic) {
            #define YUUKA_TUNED_CASE(KIND) \
                case MoeCodebook::KIND: \
                    moe_gate_up_selected_tuned_kernel<MoeCodebook::KIND> \
                        <<<tuned_grid, kSelectedThreads, 0, stream>>>(\
                            norm, ids, gate, up, act, used, hidden, ffn, hidden_row_bytes); \
                    return
            switch (codebook) {
                YUUKA_TUNED_CASE(IQ1M);
                YUUKA_TUNED_CASE(IQ2XS);
                YUUKA_TUNED_CASE(IQ2XXS);
                YUUKA_TUNED_CASE(IQ2S);
                YUUKA_TUNED_CASE(IQ3S);
                YUUKA_TUNED_CASE(IQ3XXS);
                YUUKA_TUNED_CASE(IQ4NL);
                YUUKA_TUNED_CASE(IQ4XS);
                YUUKA_TUNED_CASE(Q2_0);
                case MoeCodebook::Generic: break;
            }
            #undef YUUKA_TUNED_CASE
        }
    }
    const dim3 grid(
        static_cast<unsigned>((ffn + kWarps * kSelectedGateUpRowTile - 1) /
                              (kWarps * kSelectedGateUpRowTile)),
        static_cast<unsigned>(rows * used));
    #define YUUKA_LAUNCH_MOE_GATE_UP_SELECTED(CODEBOOK)                                \
        moe_gate_up_selected_kernel<CODEBOOK, kSelectedGateUpRowTile>                  \
            <<<grid, kThreads, 0, stream>>>(                                           \
                norm, ids, gate, up, act, rows, used, hidden, ffn, hidden_row_bytes, dtype)
    switch (codebook) {
    case MoeCodebook::IQ1M:
        YUUKA_LAUNCH_MOE_GATE_UP_SELECTED(MoeCodebook::IQ1M);
        break;
    case MoeCodebook::IQ2XS:
        YUUKA_LAUNCH_MOE_GATE_UP_SELECTED(MoeCodebook::IQ2XS);
        break;
    case MoeCodebook::IQ2XXS:
        YUUKA_LAUNCH_MOE_GATE_UP_SELECTED(MoeCodebook::IQ2XXS);
        break;
    case MoeCodebook::IQ2S:
        YUUKA_LAUNCH_MOE_GATE_UP_SELECTED(MoeCodebook::IQ2S);
        break;
    case MoeCodebook::IQ3S:
        YUUKA_LAUNCH_MOE_GATE_UP_SELECTED(MoeCodebook::IQ3S);
        break;
    case MoeCodebook::IQ3XXS:
        YUUKA_LAUNCH_MOE_GATE_UP_SELECTED(MoeCodebook::IQ3XXS);
        break;
    case MoeCodebook::IQ4NL:
        YUUKA_LAUNCH_MOE_GATE_UP_SELECTED(MoeCodebook::IQ4NL);
        break;
    case MoeCodebook::IQ4XS:
        YUUKA_LAUNCH_MOE_GATE_UP_SELECTED(MoeCodebook::IQ4XS);
        break;
    case MoeCodebook::Q2_0:
        YUUKA_LAUNCH_MOE_GATE_UP_SELECTED(MoeCodebook::Q2_0);
        break;
    default:
        YUUKA_LAUNCH_MOE_GATE_UP_SELECTED(MoeCodebook::Generic);
        break;
    }
    #undef YUUKA_LAUNCH_MOE_GATE_UP_SELECTED
}

void launch_moe_down_selected(const float * act, const int32_t * ids,
                              const void * down_exps, float * out, int rows,
                              int used, int hidden, int ffn,
                              uint64_t ffn_row_bytes, uint32_t dtype,
                              bool force_fp32, hipStream_t stream) {
    if (rows <= 0 || used <= 0 || hidden <= 0 || ffn <= 0) {
        return;
    }
    const auto * down = static_cast<const uint8_t *>(down_exps);
    const auto codebook = moe_codebook(dtype);
    if (rows == 1 && ffn % kLaneValues == 0) {
        const dim3 tuned_grid(
            static_cast<unsigned>((hidden + kSelectedRowsPerBlock - 1) / kSelectedRowsPerBlock),
            static_cast<unsigned>(used));
        #define YUUKA_TYPED_CASE(DT) \
            case DT: \
                moe_down_selected_tuned_kernel<MoeCodebook::Generic, DT> \
                    <<<tuned_grid, kSelectedThreads, 0, stream>>>(\
                        act, ids, down, out, used, hidden, ffn, ffn_row_bytes); \
                return
        if (!force_fp32) {
            switch (dtype) {
                YUUKA_TYPED_CASE(YUUKA_DTYPE_Q4_K);
                YUUKA_TYPED_CASE(YUUKA_DTYPE_Q5_K);
                YUUKA_TYPED_CASE(YUUKA_DTYPE_Q6_K);
                default: break;
            }
        }
        #undef YUUKA_TYPED_CASE
        if (codebook != MoeCodebook::Generic) {
            #define YUUKA_TUNED_CASE(KIND) \
                case MoeCodebook::KIND: \
                    moe_down_selected_tuned_kernel<MoeCodebook::KIND> \
                        <<<tuned_grid, kSelectedThreads, 0, stream>>>(\
                            act, ids, down, out, used, hidden, ffn, ffn_row_bytes); \
                    return
            switch (codebook) {
                YUUKA_TUNED_CASE(IQ1M);
                YUUKA_TUNED_CASE(IQ2XS);
                YUUKA_TUNED_CASE(IQ2XXS);
                YUUKA_TUNED_CASE(IQ2S);
                YUUKA_TUNED_CASE(IQ3S);
                YUUKA_TUNED_CASE(IQ3XXS);
                YUUKA_TUNED_CASE(IQ4NL);
                YUUKA_TUNED_CASE(IQ4XS);
                YUUKA_TUNED_CASE(Q2_0);
                case MoeCodebook::Generic: break;
            }
            #undef YUUKA_TUNED_CASE
        }
    }
    const dim3 grid(
        static_cast<unsigned>((hidden + kWarps * kSelectedDownRowTile - 1) /
                              (kWarps * kSelectedDownRowTile)),
        static_cast<unsigned>(rows * used));
    #define YUUKA_LAUNCH_MOE_DOWN_SELECTED(CODEBOOK)                                   \
        moe_down_selected_kernel<CODEBOOK, kSelectedDownRowTile>                       \
            <<<grid, kThreads, 0, stream>>>(                                           \
                act, ids, down, out, rows, used, hidden, ffn, ffn_row_bytes, dtype)
    switch (codebook) {
    case MoeCodebook::IQ1M:
        YUUKA_LAUNCH_MOE_DOWN_SELECTED(MoeCodebook::IQ1M);
        break;
    case MoeCodebook::IQ2XS:
        YUUKA_LAUNCH_MOE_DOWN_SELECTED(MoeCodebook::IQ2XS);
        break;
    case MoeCodebook::IQ2XXS:
        YUUKA_LAUNCH_MOE_DOWN_SELECTED(MoeCodebook::IQ2XXS);
        break;
    case MoeCodebook::IQ2S:
        YUUKA_LAUNCH_MOE_DOWN_SELECTED(MoeCodebook::IQ2S);
        break;
    case MoeCodebook::IQ3S:
        YUUKA_LAUNCH_MOE_DOWN_SELECTED(MoeCodebook::IQ3S);
        break;
    case MoeCodebook::IQ3XXS:
        YUUKA_LAUNCH_MOE_DOWN_SELECTED(MoeCodebook::IQ3XXS);
        break;
    case MoeCodebook::IQ4NL:
        YUUKA_LAUNCH_MOE_DOWN_SELECTED(MoeCodebook::IQ4NL);
        break;
    case MoeCodebook::IQ4XS:
        YUUKA_LAUNCH_MOE_DOWN_SELECTED(MoeCodebook::IQ4XS);
        break;
    case MoeCodebook::Q2_0:
        YUUKA_LAUNCH_MOE_DOWN_SELECTED(MoeCodebook::Q2_0);
        break;
    default:
        YUUKA_LAUNCH_MOE_DOWN_SELECTED(MoeCodebook::Generic);
        break;
    }
    #undef YUUKA_LAUNCH_MOE_DOWN_SELECTED
}

void launch_moe_shared_add(float * x, const float * src, const void * gate,
                           const float * norm, int rows, int hidden,
                           uint32_t dtype, hipStream_t stream) {
    if (rows <= 0 || hidden <= 0) {
        return;
    }
    if (rows > 1 && hidden % 4 == 0 &&
        (reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(src)) % alignof(float4) == 0) {
        moe_shared_add_kernel<true><<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
            x, src, gate, norm, rows, hidden, dtype);
    } else {
        moe_shared_add_kernel<false><<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
            x, src, gate, norm, rows, hidden, dtype);
    }
}


hipError_t launch_moe_reduce_hc_combine_q8(
    float * residual, const void * expert_out, const float * weights,
    const float * shared_out, const void * shared_gate, const float * shared_norm,
    const float * inject, const float * norm_w, const void * inject_w,
    float * inject_out, float * scales, void * qs, void * ds,
    uint64_t hidden, uint64_t streams, uint64_t rows, uint64_t used, float eps,
    hipStream_t stream, bool expert_f16, uint32_t shared_gate_dtype,
    uint32_t inject_dtype, bool stage_row, bool tiled_out) {
    const uint64_t width = hidden * streams;
    const bool inject_is_q8 = inject_dtype == YUUKA_DTYPE_Q8_0;
    const bool inject_is_kquant = inject_dtype == YUUKA_DTYPE_Q4_K ||
                                  inject_dtype == YUUKA_DTYPE_Q5_K ||
                                  inject_dtype == YUUKA_DTYPE_Q6_K;
    const size_t stage_bytes = stage_row
        ? static_cast<size_t>(streams) * (hidden / 4) * sizeof(float4) : 0;
    if (residual == nullptr || expert_out == nullptr || weights == nullptr ||
        shared_out == nullptr || shared_gate == nullptr || shared_norm == nullptr ||
        inject == nullptr || norm_w == nullptr || inject_w == nullptr ||
        inject_out == nullptr || scales == nullptr || qs == nullptr || ds == nullptr ||
        streams != kStreamsPerRow || hidden == 0 || hidden % 4 != 0 || rows == 0 ||
        used == 0 || rows > UINT32_MAX || hidden > INT32_MAX || used > INT32_MAX ||
        width % 128 != 0 || width > UINT64_MAX / 4 ||
        (!inject_is_q8 && !inject_is_kquant) ||
        (inject_is_kquant && width % 256 != 0) ||
        stage_bytes > kMaxCombineStageBytes ||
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
    const uint64_t inject_row_bytes = yuuka_packed_row_bytes(inject_dtype, width);
    if (inject_row_bytes == 0) {
        return hipErrorNotSupported;
    }
    const auto launch_dtype = [&](auto dtype_tag) {
        constexpr uint32_t kInjectDType = decltype(dtype_tag)::value;
        const auto launch = [&](auto f16_tag, auto stage_tag, auto tiled_tag) {
            moe_reduce_hc_combine_q8<decltype(f16_tag)::value, decltype(stage_tag)::value,
                                     kInjectDType, decltype(tiled_tag)::value>
                <<<static_cast<unsigned>(rows), kThreads, stage_bytes, stream>>>(
                residual, expert_out, weights, shared_out, shared_gate, shared_norm,
                inject, norm_w, static_cast<const uint8_t *>(inject_w), inject_out,
                scales, static_cast<int8_t *>(qs), static_cast<float2 *>(ds),
                static_cast<int>(used), static_cast<int>(hidden),
                static_cast<int>(streams), eps, shared_gate_dtype, inject_row_bytes);
        };
        const auto run = [&](auto f16_tag) {
            if (tiled_out) {
                if (stage_row) launch(f16_tag, std::true_type{}, std::true_type{});
                else launch(f16_tag, std::false_type{}, std::true_type{});
            } else {
                if (stage_row) launch(f16_tag, std::true_type{}, std::false_type{});
                else launch(f16_tag, std::false_type{}, std::false_type{});
            }
        };
        if (expert_f16) run(std::true_type{});
        else run(std::false_type{});
    };
    switch (inject_dtype) {
        case YUUKA_DTYPE_Q8_0:
            launch_dtype(std::integral_constant<uint32_t, YUUKA_DTYPE_Q8_0>{});
            break;
        case YUUKA_DTYPE_Q4_K:
            launch_dtype(std::integral_constant<uint32_t, YUUKA_DTYPE_Q4_K>{});
            break;
        case YUUKA_DTYPE_Q5_K:
            launch_dtype(std::integral_constant<uint32_t, YUUKA_DTYPE_Q5_K>{});
            break;
        case YUUKA_DTYPE_Q6_K:
            launch_dtype(std::integral_constant<uint32_t, YUUKA_DTYPE_Q6_K>{});
            break;
        default:
            return hipErrorNotSupported;
    }
    return hipGetLastError();
}

} // namespace yuuka
