#include "../common.cuh"
#include "../gemm/mmq_tile.cuh"
#include "../iq_decode.cuh"
#include "../quant.cuh"
#include "../yuuka_kernels.h"
// The MoE work-tile layout helper and its descriptor types are part of
// the public C ABI, so this TU needs the ABI header as well.
#include "yuuka_hip.h"

#include <algorithm>
#include <type_traits>

#include <rocwmma/rocwmma.hpp>

// Int8 WMMA (MMQ) grouped expert GEMM for the qwen35moe prefill FFN.
//
// The grouped dp4a route (moe_gate_up_q8 / moe_down_q8) is arithmetic bound at
// the assignment counts a prefill chunk produces: the expert set, 9.06 GB of
// IQ weights, costs 99.4 ms at 128 rows and 363.2 ms at 512 rows against a
// 37 ms read floor. This route keeps the Q8_1 activation tile and the int8
// WMMA of the dense MMQ GEMM (kernels/hip/gemm/mmq_tile.cuh) and replaces only
// the assignment loop: a block owns one expert and one tile of output
// channels, walks that expert's assignment bucket in kTileJ-sized tiles, and
// reuses one decoded weight tile across the whole assignment tile.
//
// The design follows llama.cpp's MMQ mul_mat_id at the algorithmic level:
// int8 WMMA, an assignment tile per weight tile, and a device-side per-expert
// loop over the bucket. The staging, tile shape, scale layout, and scatter are
// this repository's; the codebooks and their scale granularity are documented
// in docs/kernels.md section 5.5. The IQ codebooks decode through the dot8
// forms of kernels/hip/iq_decode.cuh, so the digits are the ones the dp4a route
// and the FP32 reference path see.
//
// Two properties are load bearing:
//   - the bucket counts stay on the device, so the launch is HIP-Graph
//     capturable and never synchronizes;
//   - the activation rows are gathered through the routing arrays, so the
//     kernel needs no compaction pass and no host-side permutation.

namespace {

using yuuka_mmq::fragment_offset;
using yuuka_mmq::kFragRows;
using yuuka_mmq::kLaneBytes;
using yuuka_mmq::kPairBytes;
using yuuka_mmq::kSpan;
using yuuka_mmq::set_fragment;
using yuuka_mmq::stage_weights;

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
// The int8 WMMA is 16 rows wide, so an assignment tile is a multiple of 16.
constexpr int kMinTileJ = 16;
constexpr int kMaxTileJ = 128;

// is_iq_codebook reports whether DType is one of the IQ codebooks the MoE
// kernels decode. They carry codebook indices instead of plain nibbles, so
// their digits come from the iq*_dot8 decoders in kernels/hip/iq_decode.cuh.
template <uint32_t DType>
constexpr bool is_iq_codebook() {
    return DType == YUUKA_DTYPE_IQ2_XXS || DType == YUUKA_DTYPE_IQ2_XS ||
           DType == YUUKA_DTYPE_IQ2_S || DType == YUUKA_DTYPE_IQ3_S ||
           DType == YUUKA_DTYPE_IQ3_XXS || DType == YUUKA_DTYPE_IQ4_NL ||
           DType == YUUKA_DTYPE_IQ4_XS || DType == YUUKA_DTYPE_Q2_0;
}

// iq_scale_per_16 reports whether a codebook carries one weight scale per 16
// values instead of one per 32. IQ2_S stores the scale of a 32-value group in
// the two nibbles of one byte, the low nibble for the first 16 values and the
// high nibble for the second, so applying its scale per 32 values would be
// wrong. IQ2_XXS and IQ3_S hold one scale per 32-value group.
template <uint32_t DType>
constexpr bool iq_scale_per_16() {
    return DType == YUUKA_DTYPE_IQ2_S || DType == YUUKA_DTYPE_IQ2_XS;
}

// stage_iq_weights stages the kTileI x kStepK IQ weight tile. One thread owns one
// (row, 32-value group) task: it fetches that group's header once, decodes all
// thirty-two values, and writes both WMMA halves' 16-byte lane slots plus the
// two scale entries of the group. The dense K-quant staging is per lane slot
// instead, which fetches the same group header twice (once per half); here a
// group costs one header fetch per row and one codebook fetch per eight values.
template <uint32_t DType, int kTileI, int kStepK>
__device__ __forceinline__ void stage_iq_weights(int8_t * tile_a, float * scale_a,
                                                 const uint8_t * w, uint64_t row_bytes,
                                                 int64_t n0, int64_t n_out, int64_t k0,
                                                 const uint8_t * iq4_lut) {
    constexpr int kPairsPerStep = kStepK / 32;
    constexpr int kTasks = kTileI * kPairsPerStep;
    constexpr int kTasksPerThread = (kTasks + kThreads - 1) / kThreads;
    constexpr int kBlockValues = DType == YUUKA_DTYPE_IQ4_NL ? 32 :
                                 DType == YUUKA_DTYPE_Q2_0 ? 64 : 256;
    constexpr uint64_t kBlockBytes = DType == YUUKA_DTYPE_IQ2_XXS ? 66 :
                                     DType == YUUKA_DTYPE_IQ2_XS ? 74 :
                                     DType == YUUKA_DTYPE_IQ2_S ? 82 :
                                     DType == YUUKA_DTYPE_IQ3_S ? 110 :
                                     DType == YUUKA_DTYPE_IQ3_XXS ? 98 :
                                     DType == YUUKA_DTYPE_IQ4_XS ? 136 : 18;
    #pragma unroll
    for (int i = 0; i < kTasksPerThread; ++i) {
        const int task = threadIdx.x + i * kThreads;
        if (task >= kTasks) {
            continue;
        }
        // Threads cover rows first, so consecutive threads of a warp stage
        // consecutive rows and the group index is spread over the block.
        const int row = task % kTileI;
        const int pair = task / kTileI;
        const int group = row / kFragRows;
        const int row_in_frag = row % kFragRows;
        int8_t * low = tile_a + fragment_offset<false, kPairsPerStep>(
                                    group, pair, row_in_frag, 0);
        int8_t * high = tile_a + fragment_offset<false, kPairsPerStep>(
                                    group, pair, row_in_frag, kSpan);
        const int64_t gn = n0 + row;
        if (gn >= n_out) {
            *reinterpret_cast<int4 *>(low) = make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4 *>(high) = make_int4(0, 0, 0, 0);
            continue;
        }
        const uint8_t * row_ptr = w + gn * row_bytes;
        const int64_t k = k0 + static_cast<int64_t>(pair) * 32;
        const int j = static_cast<int>(k % kBlockValues);
        const uint8_t * blk = row_ptr + (k / kBlockValues) * kBlockBytes;
        int32_t w8[8];
        float scale_lo = 0.0f;
        float scale_hi = 0.0f;
        if constexpr (DType == YUUKA_DTYPE_IQ2_XXS) {
            yuuka_iq::iq2xxs_dot32(blk, j, w8, scale_lo, scale_hi);
        } else if constexpr (DType == YUUKA_DTYPE_IQ2_XS) {
            yuuka_iq::iq2xs_dot32(blk, j, w8, scale_lo, scale_hi);
        } else if constexpr (DType == YUUKA_DTYPE_IQ2_S) {
            yuuka_iq::iq2s_dot32(blk, j, w8, scale_lo, scale_hi);
        } else if constexpr (DType == YUUKA_DTYPE_IQ3_S) {
            yuuka_iq::iq3s_dot32(blk, j, w8, scale_lo, scale_hi);
        } else {
            yuuka_iq::flash_dot32<DType>(blk, j, w8, scale_lo, scale_hi, iq4_lut);
        }
        // Runs 0 and 2 fill the first WMMA half's lane slot (values 0..7 and
        // 16..23) and runs 1 and 3 the second (values 8..15 and 24..31).
        *reinterpret_cast<int4 *>(low) = make_int4(w8[0], w8[1], w8[4], w8[5]);
        *reinterpret_cast<int4 *>(high) = make_int4(w8[2], w8[3], w8[6], w8[7]);
        // The scale tiles are indexed per 16-value slice of the staged K step, so
        // the two slices of the group write their own entry; a per-32 codebook
        // carries one scale and writes it to both.
        const int slice = static_cast<int>(k % kStepK) / 16;
        scale_a[slice * kTileI + row] = scale_lo;
        scale_a[(slice + 1) * kTileI + row] = scale_hi;
    }
}

// stage_iq_direct_weights stages the two contiguous 16-byte slices of each
// 32-value group for the native WMMA operand layout. Keeping the task loop
// un-unrolled keeps IQ4_NL J=16/J=32 at <= 96 VGPRs (16 waves/SIMD, 0 spills).
template <uint32_t DType, int kTileI, int kStepK, bool kPermIQ4 = false,
          int kStageThreads = kThreads>
__device__ __forceinline__ void stage_iq_direct_weights(
    int8_t * tile_a, float * scale_a, const uint8_t * w, uint64_t row_bytes,
    int64_t n0, int64_t n_out, int64_t k0, const uint8_t * iq4_lut) {
    constexpr int kPairsPerStep = kStepK / 32;
    constexpr int kTasks = kTileI * kPairsPerStep;
    constexpr int kTasksPerThread = (kTasks + kStageThreads - 1) / kStageThreads;
    constexpr int kBlockValues = DType == YUUKA_DTYPE_IQ4_NL ? 32 :
                                 DType == YUUKA_DTYPE_Q2_0 ? 64 : 256;
    constexpr uint64_t kBlockBytes = DType == YUUKA_DTYPE_IQ2_XXS ? 66 :
                                     DType == YUUKA_DTYPE_IQ2_XS ? 74 :
                                     DType == YUUKA_DTYPE_IQ2_S ? 82 :
                                     DType == YUUKA_DTYPE_IQ3_S ? 110 :
                                     DType == YUUKA_DTYPE_IQ3_XXS ? 98 :
                                     DType == YUUKA_DTYPE_IQ4_XS ? 136 : 18;
    #pragma nounroll
    for (int i = 0; i < kTasksPerThread; ++i) {
        const int stage_tid = kStageThreads == kThreads ? threadIdx.x : threadIdx.x % kStageThreads;
        const int task = stage_tid + i * kStageThreads;
        if (task >= kTasks) {
            continue;
        }
        const int row = task / kPairsPerStep;
        const int pair = task % kPairsPerStep;
        int8_t * dst = tile_a +
            fragment_offset<true, kPairsPerStep>(row / kFragRows, pair,
                                                 row % kFragRows, 0);
        const int64_t gn = n0 + row;
        if (gn >= n_out) {
            *reinterpret_cast<int4 *>(dst) = make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4 *>(dst + kPairBytes / 2) =
                make_int4(0, 0, 0, 0);
            continue;
        }
        const uint8_t * row_ptr = w + gn * row_bytes;
        const int64_t k = k0 + static_cast<int64_t>(pair) * 32;
        const int j = static_cast<int>(k % kBlockValues);
        const uint8_t * blk = row_ptr + (k / kBlockValues) * kBlockBytes;
        int32_t w8[8];
        float scale_lo = 0.0f;
        float scale_hi = 0.0f;
#if defined(__gfx1151__)
        if constexpr (kPermIQ4) {
            static_assert(DType == YUUKA_DTYPE_IQ4_NL);
            yuuka_iq::iq4nl_dot32_perm(blk, w8, scale_lo, scale_hi);
        } else
#endif
        if constexpr (DType == YUUKA_DTYPE_IQ2_XXS) {
            yuuka_iq::iq2xxs_dot32(blk, j, w8, scale_lo, scale_hi);
        } else if constexpr (DType == YUUKA_DTYPE_IQ2_XS) {
            yuuka_iq::iq2xs_dot32(blk, j, w8, scale_lo, scale_hi);
        } else if constexpr (DType == YUUKA_DTYPE_IQ2_S) {
            yuuka_iq::iq2s_dot32(blk, j, w8, scale_lo, scale_hi);
        } else if constexpr (DType == YUUKA_DTYPE_IQ3_S) {
            yuuka_iq::iq3s_dot32(blk, j, w8, scale_lo, scale_hi);
        } else {
            yuuka_iq::flash_dot32<DType>(blk, j, w8, scale_lo, scale_hi, iq4_lut);
        }
        *reinterpret_cast<int4 *>(dst) =
            make_int4(w8[0], w8[1], w8[2], w8[3]);
        *reinterpret_cast<int4 *>(dst + kPairBytes / 2) =
            make_int4(w8[4], w8[5], w8[6], w8[7]);
        const int slice = static_cast<int>(k % kStepK) / 16;
        scale_a[slice * kTileI + row] = scale_lo;
        scale_a[(slice + 1) * kTileI + row] = scale_hi;
    }
}

// stage_iq_direct_activations gathers the routed activation tile in the
// same direct layout. Both Q8_1 halves and the block scale are read once per
// (assignment, pair); assignments beyond take are zeroed without dereferencing
// their bucket entry.
template <int kTileJ, int kStepK, bool kActivationBySlot>
__device__ __forceinline__ void stage_iq_direct_activations(
    int8_t * tile_b, float2 * scale_b, const int8_t * xs, const float2 * xds,
    const int32_t * assign_rows, const int32_t * assign_slots, int used, int64_t bucket, int a0, int take,
    int64_t n_in, int64_t k0, bool compact_act) {
    constexpr int kPairsPerStep = kStepK / 32;
    for (int index = threadIdx.x; index < kTileJ * kPairsPerStep;
         index += kThreads) {
        const int token = index % kTileJ;
        const int pair = index / kTileJ;
        auto * dst = reinterpret_cast<int4 *>(
            tile_b + fragment_offset<true, kPairsPerStep>(
                         token / kFragRows, pair, token % kFragRows, 0));
        float2 scale = make_float2(0.0f, 0.0f);
        int4 low = make_int4(0, 0, 0, 0);
        int4 high = make_int4(0, 0, 0, 0);
        if (token < take) {
            const int64_t j = bucket + a0 + token;
            int64_t row;
            if constexpr (kActivationBySlot) {
                row = compact_act ? j : int64_t(assign_rows[j]) * used + assign_slots[j];
            } else {
                (void)used;
                (void)assign_slots;
                (void)compact_act;
                row = assign_rows[j];
            }
            const int8_t * src = xs + row * n_in + k0 + pair * 32;
            low = *reinterpret_cast<const int4 *>(src);
            high = *reinterpret_cast<const int4 *>(src + 16);
            scale = xds[row * (n_in / 32) + (k0 / 32) + pair];
        }
        dst[0] = low;
        dst[kPairBytes / (2 * sizeof(int4))] = high;
        scale_b[pair * kTileJ + token] = scale;
    }
}

// stage_weight_tile stages the weight tile with the decoder of the dtype's
// family: the shared K-quant span for Q4_K/Q5_K/Q6_K, and the IQ group staging
// above for the codebooks. Both fill the same fragment layout.
template <uint32_t DType, int kTileI, int kStepK>
__device__ __forceinline__ void stage_weight_tile(int8_t * tile_a, float * scale_a,
                                                  const uint8_t * w,
                                                  uint64_t row_bytes, int64_t n0,
                                                  int64_t n_out, int64_t k0,
                                                  const uint8_t * iq4_lut) {
    if constexpr (is_iq_codebook<DType>()) {
        stage_iq_weights<DType, kTileI, kStepK>(tile_a, scale_a, w, row_bytes, n0, n_out,
                                                k0, iq4_lut);
    } else {
        (void)iq4_lut;
        stage_weights<DType, kTileI, kStepK, kThreads>(tile_a, scale_a, w, row_bytes,
                                                       n0, n_out, k0);
    }
}

// Tile maps the assignments and output channels to eight waves. Two token
// groups split the assignments across four waves each and use a 64-channel
// tile. A single token group uses all eight waves and 128 channels.
template <int kTileJ, bool kFused = false>
struct Tile {
    static_assert(kTileJ >= kMinTileJ && kTileJ <= kMaxTileJ && kTileJ % kFragRows == 0,
                  "assignment tile must be a measured multiple of the WMMA width");
    static constexpr int kWidth = kTileJ;
    // Two token groups keep a fused J=32 wave at one accumulator fragment
    // per projection, the same register footprint as J=16.
    static constexpr int kTokenHalves = kTileJ > 64 || (kFused && kTileJ == 32) ? 2 : 1;
    static constexpr int kRowGroups = kWarps / kTokenHalves;
    static constexpr int kTileI = kRowGroups * kFragRows;
    static constexpr int kTokensPerWarp = kTileJ / kTokenHalves;
    static constexpr int kTokenTiles = kTokensPerWarp / kFragRows;
    static constexpr int kRowGroupsJ = kTileJ / kFragRows;
    static_assert(kTileI % kFragRows == 0);
    static_assert(kTokensPerWarp % kFragRows == 0);
    static_assert(kTokenTiles >= 1 && kTokenTiles <= 4);
    static_assert(kRowGroups * kTokenHalves == kWarps);
    static_assert(kTokensPerWarp * kTokenHalves == kTileJ);
};

// Dtypes whose expert rows the fused descriptor path decodes directly into
// the WMMA operand layout. The kernel guards the device path with the target
// architecture; the host-side sizing uses the same predicate without the
// guard, so a non-gfx1151 build may reserve the second weight slice without
// using it.
template <uint32_t DType, bool kActivationBySlot, bool kFused>
constexpr bool is_direct_iq_codebook() {
    return (kFused || kActivationBySlot || DType == YUUKA_DTYPE_IQ2_S || DType == YUUKA_DTYPE_IQ2_XS) &&
        (DType == YUUKA_DTYPE_IQ2_XS || DType == YUUKA_DTYPE_IQ2_S ||
         DType == YUUKA_DTYPE_IQ3_S || DType == YUUKA_DTYPE_IQ3_XXS ||
         DType == YUUKA_DTYPE_IQ4_XS || DType == YUUKA_DTYPE_IQ4_NL || DType == YUUKA_DTYPE_Q2_0);
}

// Shared maps the tile to the dynamic shared-memory slices. The A slice holds
// the decoded weight tile, the B slice the gathered Q8_1 activation tile, and
// the scale slices the per-16/per-32 weight scales and per-32 activation
// scales of the same K step.

template <typename T, int kStepK, bool kDualA = false>
struct Shared {
    static constexpr int kPairsPerStep = kStepK / 32;
    static constexpr int kABytes = T::kRowGroups * kPairsPerStep * kPairBytes;
    static constexpr int kBBytes = T::kRowGroupsJ * kPairsPerStep * kPairBytes;
    static constexpr int kAScaleBytes = (kStepK / 16) * T::kTileI * sizeof(float);
    static constexpr int kBScaleBytes = kPairsPerStep * T::kWidth * sizeof(float2);
    static constexpr int kAScaleOffset = kABytes + kBBytes;
    static constexpr int kBScaleOffset = kAScaleOffset + kAScaleBytes;
    // A second weight-digit and weight-scale slice for the fused J=32
    // descriptor bucket, where gate and up are staged together and share one
    // activation tile. The weight slices are disjoint; the activation bytes
    // and their scales stay single.
    static constexpr int kALayoutBytes = kBScaleOffset + kBScaleBytes;
    static constexpr int kA2Offset = kALayoutBytes;
    static constexpr int kAScale2Offset = kA2Offset + (kDualA ? kABytes : 0);
    static constexpr int kBytes = kAScale2Offset + (kDualA ? kAScaleBytes : 0);
    static_assert(kStepK % 32 == 0);
    static_assert(kBytes <= 64 * 1024, "exceeds the gfx1151 LDS budget");
};

// stage_activations_gather stages the current assignment tile in fragment
// order. The rows are indirect through the expert's bucket, which is the one
// difference from the dense GEMM: the gate/up projections read the activation
// row of assign_rows, and the down projection reads the slot of the
// assignment, because its activation row is the SwiGLU product of that slot.
// Tokens past take are zeroed together with their scale, so the epilogue skips
// them instead of biasing the tile.
template <int kTileJ, int kStepK, bool kActivationBySlot>
__device__ __forceinline__ void stage_activations_gather(
    int8_t * tile_b, float2 * scale_b, const int8_t * xs, const float2 * xds,
    const int32_t * assign_rows, const int32_t * assign_slots, int64_t bucket,
    int a0, int take, int64_t used, int64_t n_in, int64_t k0, bool compact_act) {
    using T = Tile<kTileJ>;
    constexpr int kPairsPerStep = kStepK / 32;
    constexpr int kRegions = T::kRowGroupsJ * kPairsPerStep;
    constexpr int kRegionsPerWarp = (kRegions + kWarps - 1) / kWarps;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row_in_frag = lane & 15;
    const int half = lane >> 4;
    #pragma unroll
    for (int i = 0; i < kRegionsPerWarp; ++i) {
        const int region = warp * kRegionsPerWarp + i;
        if (region >= kRegions) {
            continue;
        }
        const int group = region / kPairsPerStep;
        const int pair = region % kPairsPerStep;
        const int token = group * kFragRows + row_in_frag;
        const int64_t col = k0 + pair * 32 + half * kSpan;
        int8_t * dst = tile_b + fragment_offset<false, kPairsPerStep>(
                                    group, pair, row_in_frag, half * kSpan);
        uint2 low = make_uint2(0, 0);
        uint2 high = make_uint2(0, 0);
        float2 scale = make_float2(0.0f, 0.0f);
        // token is the position inside this assignment tile, which is what
        // take counts; the bucket index adds the tile's start.
        if (token < take) {
            const int64_t j = bucket + a0 + token;
            int64_t row;
            if constexpr (kActivationBySlot) {
                row = compact_act ? j : int64_t(assign_rows[j]) * used + assign_slots[j];
            } else {
                (void)used;
                (void)assign_slots;
                (void)compact_act;
                row = assign_rows[j];
            }
            low = *reinterpret_cast<const uint2 *>(xs + row * n_in + col);
            high = *reinterpret_cast<const uint2 *>(xs + row * n_in + col + 16);
            scale = xds[row * (n_in / 32) + col / 32];
        }
        *reinterpret_cast<int4 *>(dst) =
            make_int4(static_cast<int>(low.x), static_cast<int>(low.y),
                      static_cast<int>(high.x), static_cast<int>(high.y));
        scale_b[pair * kTileJ + token] = scale;
    }
}

// Accumulate both WMMA slices in one 32-value activation block.
template <uint32_t DType, typename T, bool kDirect = false>
__device__ __forceinline__ void accumulate_pair(
    float (&sum)[T::kTokenTiles][8], const int8_t * tile_a,
    const int8_t * tile_b, const float * scale_a, const float2 * scale_b,
    int a_base, const int (&b_base)[T::kTokenTiles],
    int row_base, int col_base, int lane, int pair) {
    // One WMMA slice is 16 K values. Q6_K and IQ2_S carry one weight scale per
    // slice, Q4_K, Q5_K, IQ2_XXS, and IQ3_S one per 32 values, and only Q4_K and
    // Q5_K add a per-row minimum term.
    constexpr bool kScalePer16 = DType == YUUKA_DTYPE_Q6_K || iq_scale_per_16<DType>();
    constexpr int kSlicesPerScale = kScalePer16 ? 1 : 2;
    constexpr bool kHasMinimum = DType == YUUKA_DTYPE_Q4_K || DType == YUUKA_DTYPE_Q5_K;

    using Frag = rocwmma::fragment<rocwmma::accumulator, 16, 16, 16, int32_t>;
    using Accum = int32_t __attribute__((ext_vector_type(8)));
    std::conditional_t<kDirect, Accum, Frag> c[T::kTokenTiles];
    int4 av;
    int4 bv[T::kTokenTiles];
    if constexpr (!kDirect) {
        av = *reinterpret_cast<const int4 *>(tile_a + a_base + pair * kPairBytes);
        #pragma unroll
        for (int t = 0; t < T::kTokenTiles; ++t) {
            bv[t] = *reinterpret_cast<const int4 *>(
                tile_b + b_base[t] + pair * kPairBytes);
        }
    }
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int slice = 2 * pair + s;
        if (slice % kSlicesPerScale == 0) {
            #pragma unroll
            for (int t = 0; t < T::kTokenTiles; ++t) {
                if constexpr (kDirect) c[t] = Accum{};
                else rocwmma::fill_fragment(c[t], 0);
            }
        }
        rocwmma::fragment<rocwmma::matrix_a, 16, 16, 16, int8_t,
                          rocwmma::row_major> a;
        if constexpr (!kDirect) {
            set_fragment(a, s == 0 ? av.x : av.z, s == 0 ? av.y : av.w);
        }
        #pragma unroll
        for (int t = 0; t < T::kTokenTiles; ++t) {
            if constexpr (kDirect) {
#if defined(__gfx1151__)
                using Operand = int32_t __attribute__((ext_vector_type(4)));
                const int offset = pair * kPairBytes + s * (kPairBytes / 2);
                const auto a_direct = *reinterpret_cast<const Operand *>(tile_a + a_base + offset);
                const auto b_direct = *reinterpret_cast<const Operand *>(tile_b + b_base[t] + offset);
                c[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                    true, a_direct, true, b_direct, c[t], true);
#endif
            } else {
                rocwmma::fragment<rocwmma::matrix_b, 16, 16, 16, int8_t,
                                  rocwmma::col_major> b;
                set_fragment(b, s == 0 ? bv[t].x : bv[t].z,
                             s == 0 ? bv[t].y : bv[t].w);
                rocwmma::mma_sync(c[t], a, b, c[t]);
            }
        }
        if ((slice + 1) % kSlicesPerScale != 0) {
            continue;
        }
        // The weight scales belong to this lane's eight rows, so
        // they load once per scale block and serve every token
        // fragment. Q4_K and Q5_K also carry a per-row minimum that
        // the activation block sum multiplies; Q6_K and the IQ
        // codebooks have no minimum.
        const int block = slice / kSlicesPerScale;
        const int b32 = kScalePer16 ? (block >> 1) : block;
        const int slot0 = kScalePer16 ? block : 2 * block;
        float wd[8];
        float wm[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int row = row_base + 2 * e + (lane >> 4);
            wd[e] = scale_a[slot0 * T::kTileI + row];
            wm[e] = kHasMinimum ? scale_a[(slot0 + 1) * T::kTileI + row]
                                : 0.0f;
        }
        #pragma unroll
        for (int t = 0; t < T::kTokenTiles; ++t) {
            const float2 dsb =
                scale_b[b32 * T::kWidth + col_base + t * kFragRows + (lane & 15)];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int dot = [&]() {
                    if constexpr (kDirect) return c[t][e];
                    else return c[t].x[e];
                }();
                sum[t][e] = fmaf(wd[e] * dsb.x,
                                 static_cast<float>(dot),
                                 fmaf(wm[e], dsb.y, sum[t][e]));
            }
        }
    }
}

// Adjacent waves own the two 16-channel halves of each Q8_1 block.
template <typename T, int kStepK, bool kSplitWaves = false>
__device__ __forceinline__ void quantize_gate_up(
    const float (&gate)[T::kTokenTiles][8],
    const float (&up)[T::kTokenTiles][8], unsigned char * smem,
    int8_t * act_qs, float2 * act_ds, const int32_t * rows, const int32_t * slots,
    int64_t start, int take, int64_t n0, int ffn, int used, bool compact_act) {
    constexpr int kStatsBytes = kWarps * kFragRows * sizeof(float);
    constexpr int kTokensPerStoreWave = kFragRows / T::kRowGroups;
    // Pad one word per token so different tokens' digits start in different
    // LDS banks. Each token still supports aligned 32-bit stores.
    constexpr int kDigitStride = T::kTileI + sizeof(int32_t);
    constexpr int kDigitEnd = 2 * kStatsBytes + T::kTokenHalves * kFragRows * kDigitStride;
    constexpr int kProjectionThreads = kThreads / 2;
    static_assert(kDigitEnd <= Shared<T, kStepK>::kBytes);
    auto * peaks = reinterpret_cast<float *>(smem);
    auto * sums = reinterpret_cast<int32_t *>(smem + kStatsBytes);
    auto * digits = reinterpret_cast<int8_t *>(smem + 2 * kStatsBytes);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row_group = warp % T::kRowGroups;
    const int half = kSplitWaves ? 0 : warp / T::kRowGroups;
    const int row_base = row_group * kFragRows;
    const int key = lane & 15, channel_parity = lane >> 4;
    const int stat = warp * kFragRows + key, other = (warp ^ 1) * kFragRows + key;
    const int token_base = half * T::kTokensPerWarp;
    const bool quantizes = !kSplitWaves || warp < T::kRowGroups;
    const bool stores = !kSplitWaves || warp >= T::kRowGroups;
    auto * paired_up = reinterpret_cast<float *>(smem + kDigitEnd);
    if constexpr (kSplitWaves) {
        static_assert(T::kTokenTiles == 1 && 2 * T::kRowGroups == kWarps);
        static_assert(kDigitEnd + 8 * kProjectionThreads * sizeof(float) <= Shared<T, kStepK>::kBytes);
        // Accumulator elements are stored separately with adjacent lanes
        // adjacent in LDS. Upper waves publish up, then store the Q8 digits.
        if (!quantizes) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                paired_up[e * kProjectionThreads + threadIdx.x % kProjectionThreads] = up[0][e];
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int t = 0; t < T::kTokenTiles; ++t) {
        float v[8];
        float peak = 0.0f;
        if (quantizes) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float u = kSplitWaves ? paired_up[e * kProjectionThreads + threadIdx.x] : up[t][e];
                v[e] = (gate[t][e] / (1.0f + expf(-gate[t][e]))) * u;
                peak = fmaxf(peak, fabsf(v[e]));
            }
            peak = fmaxf(peak, __shfl_xor(peak, 16));
            if (channel_parity == 0) peaks[stat] = peak;
        }
        __syncthreads();
        float d = 0.0f;
        int sum = 0;
        if (quantizes) {
            const float amax = fmaxf(peak, peaks[other]);
            d = amax / 127.0f;
            const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
            auto * staged = digits + (half * kFragRows + key) * kDigitStride + row_base;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int q = static_cast<int>(fmaxf(-127.0f, fminf(127.0f, rintf(v[e] * inv))));
                sum += q;
                staged[2 * e + channel_parity] = int8_t(q);
            }
            sum += __shfl_xor(sum, 16);
            if (channel_parity == 0) sums[stat] = sum;
        }
        __syncthreads();
        const int tok = token_base + t * kFragRows + key;
        if (quantizes && (warp & 1) == 0 && channel_parity == 0 && tok < take) {
            const int64_t dst_row = compact_act
                ? (start + tok)
                : (int64_t(rows[start + tok]) * used + slots[start + tok]);
            act_ds[dst_row * (ffn / 32) + (n0 + row_base) / 32] =
                make_float2(d, d * float(sum + sums[other]));
        }
        if (stores && lane < T::kTileI / 4) {
            #pragma unroll
            for (int i = 0; i < kTokensPerStoreWave; ++i) {
                const int r = row_group * kTokensPerStoreWave + i;
                const int token = token_base + t * kFragRows + r;
                if (token < take) {
                    const int64_t dst_row = compact_act
                        ? (start + token)
                        : (int64_t(rows[start + token]) * used + slots[start + token]);
                    const auto * src = digits + (half * kFragRows + r) * kDigitStride;
                    auto * dst = act_qs + dst_row * ffn + n0;
                    reinterpret_cast<int32_t *>(dst)[lane] = reinterpret_cast<const int32_t *>(src)[lane];
                }
            }
        }
        __syncthreads();
    }
}

// store_tile_coalesced transposes each 16-token fragment slice through the
// already-allocated K-loop LDS buffer so each wave issues contiguous 128-bit
// stores for a single destination row instead of 16-way scattered 4B writes.
template <typename T, int kStepK, bool kActivationBySlot, bool kOutBF16,
          bool kTrailingSync>
__device__ __forceinline__ void store_tile_coalesced(
    void * out, const float (&sum)[T::kTokenTiles][8], unsigned char * smem,
    const int32_t * assign_rows, const int32_t * assign_slots,
    int64_t bucket, int a0, int take, int64_t n0, int64_t n_out, int used,
    bool compact_act) {
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row_group = warp % T::kRowGroups;
    const int half = warp / T::kRowGroups;
    const int row_base = row_group * kFragRows;
    const int token_in_frag = lane & 15;
    const int channel_parity = lane >> 4;

    if constexpr (kOutBF16) {
        constexpr int kStageStride = T::kTileI + 8;
        static_assert(T::kTokenHalves * kFragRows * kStageStride * sizeof(uint16_t) <=
                      Shared<T, kStepK>::kBytes);
        auto * stage = reinterpret_cast<uint16_t *>(smem);
        auto * dst_base = static_cast<uint16_t *>(out);
        const bool full_vec = (n0 + T::kTileI <= n_out) &&
                              (reinterpret_cast<uintptr_t>(dst_base) % 16 == 0) &&
                              (n_out % 8 == 0);
        constexpr int kVecCols = T::kTileI / 8;
        constexpr int kTotalSub = kThreads / kVecCols;
        const int sub_id = threadIdx.x / kVecCols;
        const int col8 = threadIdx.x % kVecCols;
        #pragma unroll
        for (int t = 0; t < T::kTokenTiles; ++t) {
            uint16_t * row_stage =
                stage + (half * kFragRows + token_in_frag) * kStageStride + row_base;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                row_stage[2 * e + channel_parity] = bf16_rne(sum[t][e]);
            }
            __syncthreads();
            if (full_vec) {
                #pragma unroll
                for (int row_slot = sub_id; row_slot < T::kTokenHalves * kFragRows;
                     row_slot += kTotalSub) {
                    const int h_idx = row_slot / kFragRows;
                    const int r = row_slot % kFragRows;
                    const int token = h_idx * T::kTokensPerWarp + t * kFragRows + r;
                    if (token < take) {
                        const int64_t j = bucket + a0 + token;
                        const int64_t dst_row = (!kActivationBySlot && compact_act)
                            ? j
                            : (static_cast<int64_t>(assign_rows[j]) * used + assign_slots[j]);
                        const uint4 v = reinterpret_cast<const uint4 *>(
                            stage + row_slot * kStageStride)[col8];
                        reinterpret_cast<uint4 *>(dst_base + dst_row * n_out + n0)[col8] = v;
                    }
                }
            } else {
                for (int row_slot = warp; row_slot < T::kTokenHalves * kFragRows;
                     row_slot += kWarps) {
                    const int h_idx = row_slot / kFragRows;
                    const int r = row_slot % kFragRows;
                    const int token = h_idx * T::kTokensPerWarp + t * kFragRows + r;
                    if (token < take) {
                        const int64_t j = bucket + a0 + token;
                        const int64_t dst_row = (!kActivationBySlot && compact_act)
                            ? j
                            : (static_cast<int64_t>(assign_rows[j]) * used + assign_slots[j]);
                        for (int c = lane; c < T::kTileI; c += 32) {
                            if (n0 + c < n_out) {
                                dst_base[dst_row * n_out + n0 + c] =
                                    stage[row_slot * kStageStride + c];
                            }
                        }
                    }
                }
            }
            if (kTrailingSync || t + 1 < T::kTokenTiles) {
                __syncthreads();
            }
        }
    } else {
        constexpr int kStageStride = T::kTileI + 4;
        static_assert(T::kTokenHalves * kFragRows * kStageStride * sizeof(float) <=
                      Shared<T, kStepK>::kBytes);
        auto * stage = reinterpret_cast<float *>(smem);
        auto * dst_base = static_cast<float *>(out);
        const bool full_vec = (n0 + T::kTileI <= n_out) &&
                              (reinterpret_cast<uintptr_t>(dst_base) % 16 == 0) &&
                              (n_out % 4 == 0);
        constexpr int kVecCols = T::kTileI / 4;
        constexpr int kTotalSub = kThreads / kVecCols;
        const int sub_id = threadIdx.x / kVecCols;
        const int col4 = threadIdx.x % kVecCols;
        #pragma unroll
        for (int t = 0; t < T::kTokenTiles; ++t) {
            float * row_stage =
                stage + (half * kFragRows + token_in_frag) * kStageStride + row_base;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                row_stage[2 * e + channel_parity] = sum[t][e];
            }
            __syncthreads();
            if (full_vec) {
                #pragma unroll
                for (int row_slot = sub_id; row_slot < T::kTokenHalves * kFragRows;
                     row_slot += kTotalSub) {
                    const int h_idx = row_slot / kFragRows;
                    const int r = row_slot % kFragRows;
                    const int token = h_idx * T::kTokensPerWarp + t * kFragRows + r;
                    if (token < take) {
                        const int64_t j = bucket + a0 + token;
                        const int64_t dst_row = (!kActivationBySlot && compact_act)
                            ? j
                            : (static_cast<int64_t>(assign_rows[j]) * used + assign_slots[j]);
                        const float4 v = reinterpret_cast<const float4 *>(
                            stage + row_slot * kStageStride)[col4];
                        if constexpr (kActivationBySlot) {
                            // Down outputs span 52.4 MiB (> 32 MiB MALL) at 512 rows;
                            // non-temporal stores avoid RFO traffic and MALL eviction.
                            using Vec4f = float __attribute__((ext_vector_type(4)));
                            const Vec4f nv = {v.x, v.y, v.z, v.w};
                            __builtin_nontemporal_store(
                                nv, reinterpret_cast<Vec4f *>(dst_base + dst_row * n_out + n0) + col4);
                        } else {
                            reinterpret_cast<float4 *>(dst_base + dst_row * n_out + n0)[col4] = v;
                        }
                    }
                }
            } else {
                for (int row_slot = warp; row_slot < T::kTokenHalves * kFragRows;
                     row_slot += kWarps) {
                    const int h_idx = row_slot / kFragRows;
                    const int r = row_slot % kFragRows;
                    const int token = h_idx * T::kTokensPerWarp + t * kFragRows + r;
                    if (token < take) {
                        const int64_t j = bucket + a0 + token;
                        const int64_t dst_row = (!kActivationBySlot && compact_act)
                            ? j
                            : (static_cast<int64_t>(assign_rows[j]) * used + assign_slots[j]);
                        for (int c = lane; c < T::kTileI; c += 32) {
                            if (n0 + c < n_out) {
                                dst_base[dst_row * n_out + n0 + c] =
                                    stage[row_slot * kStageStride + c];
                            }
                        }
                    }
                }
            }
            if (kTrailingSync || t + 1 < T::kTokenTiles) {
                __syncthreads();
            }
        }
    }
}

enum class TileBucket { All, Small, Large };
constexpr int kFlatExperts = 512;

#ifndef YUUKA_MOE_FLAT_POLICY
#define YUUKA_MOE_FLAT_POLICY 0
#endif
static_assert(YUUKA_MOE_FLAT_POLICY == 0 || YUUKA_MOE_FLAT_POLICY == 16 ||
              YUUKA_MOE_FLAT_POLICY == 32, "invalid MMQ work-tile policy");

template <int TileJ>
__device__ __forceinline__ int bucket_tiles(int count, TileBucket bucket) {
    if (count <= 0 || (bucket == TileBucket::Small && count > 16) ||
        (bucket == TileBucket::Large && count <= 16)) {
        return 0;
    }
    return (count - 1) / TileJ + 1;
}

struct FlatWork {
    int expert;
    int first;
};

template <int TileJ>
__device__ __forceinline__ FlatWork pick_flat_tile(const int32_t * counts, int experts,
    TileBucket bucket, int * prefix) {
    // Adjacent experts share one thread. Scan the pair totals across each
    // wave, then add the eight preceding wave totals within this block.
    auto * wave_end = prefix + kFlatExperts + 1;
    auto * work = wave_end + kWarps;
    const int thread = threadIdx.x;
    const int lane = thread % 32;
    const int wave = thread / 32;
    const int e = 2 * thread;
    const int low = e < experts ? bucket_tiles<TileJ>(counts[e], bucket) : 0;
    const int high = e + 1 < experts ? bucket_tiles<TileJ>(counts[e + 1], bucket) : 0;
    int total = low + high;
    #pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        const int earlier = __shfl_up(total, step);
        if (lane >= step) total += earlier;
    }
    if (lane == 31) wave_end[wave] = total;
    __syncthreads();
    int before = total - low - high;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        if (w < wave) before += wave_end[w];
    }
    if (thread == 0) prefix[0] = 0;
    if (e < experts) prefix[e + 1] = before + low;
    if (e + 1 < experts) prefix[e + 2] = before + low + high;
    __syncthreads();
    if (thread == 0) {
        const int tile = blockIdx.x;
        work[0] = -1;
        work[1] = 0;
        if (tile < prefix[experts]) {
            int low_expert = 0, high_expert = experts;
            while (low_expert + 1 < high_expert) {
                const int mid = (low_expert + high_expert) / 2;
                if (prefix[mid] <= tile) low_expert = mid;
                else high_expert = mid;
            }
            work[0] = low_expert;
            work[1] = (tile - prefix[low_expert]) * TileJ;
        }
    }
    __syncthreads();
    const FlatWork result{work[0], work[1]};
    __syncthreads();
    return result;
}

// moe_gemm_mmq_kernel computes one tile of output channels for an expert.
// The flat schedule assigns a single assignment tile to each block. The
// expert schedule lets one block walk the whole bucket.
//
// kActivationBySlot selects the activation layout: false reads the normalized
// tile row of the assignment (gate/up), true reads the SwiGLU slot of the
// assignment (down). The output is always written to the slot row, which is
// what moe_reduce_add and the down projection expect.
template <uint32_t DType, int kTileJ, int kStepK, bool kActivationBySlot,
          bool kDirectIQ2 = false, bool kFused = false, bool kFlat = false,
          bool kDesc = false, bool kOutBF16 = false>
__global__ void moe_gemm_mmq_kernel(
    void * out, const int8_t * xs, const float2 * xds, const uint8_t * w,
    uint64_t row_bytes, const int32_t * counts, const int32_t * assign_rows,
    const int32_t * assign_slots, const int32_t * offsets, int rows, int used, int n_in, int n_out,
    const uint8_t * up_w, int8_t * act_qs, float2 * act_ds, int experts, TileBucket kind,
    const void * tiles, int table_idx, uint64_t table_byte_off, bool compact_act) {
    using T = Tile<kTileJ, kFused>;
    constexpr int kPairsPerStep = kStepK / 32;
#if defined(__gfx1151__)
    constexpr bool kDirectIQ = is_direct_iq_codebook<DType, kActivationBySlot, kFused>();
#else
    constexpr bool kDirectIQ = false;
#endif
// kPermIQ4 is the measured permuted-LUT arm of the IQ4_NL decode on gfx1151.
#if defined(__gfx1151__)
    constexpr bool kPermIQ4 = kDirectIQ && kDesc && kActivationBySlot && !kOutBF16 &&
                              DType == YUUKA_DTYPE_IQ4_NL;
#else
    constexpr bool kPermIQ4 = false;
#endif
    constexpr bool kDualA = kDesc && kFused && kTileJ == 32 && kDirectIQ;
    using S = Shared<T, kStepK, kDualA>;
    int expert = int(blockIdx.x);
    int work_first = 0;
    int work_take = 0;
    int count = 0;
    if constexpr (kDesc) {
        const auto * header = static_cast<const int32_t *>(tiles);
        if (int(blockIdx.y) >= header[table_idx]) return;
        const auto * desc = reinterpret_cast<const yuuka_moe_work_tile *>(
            static_cast<const uint8_t *>(tiles) + table_byte_off);
        const yuuka_moe_work_tile tile = desc[blockIdx.y];
        expert = tile.expert;
        work_first = tile.first;
        work_take = tile.take;
        count = work_first + work_take;
    } else {
        (void)tiles;
        (void)table_idx;
        (void)table_byte_off;
    }

    extern __shared__ __align__(16) unsigned char smem[];
    int8_t * tile_a = reinterpret_cast<int8_t *>(smem);
    int8_t * tile_b = tile_a + S::kABytes;
    float * scale_a = reinterpret_cast<float *>(smem + S::kAScaleOffset);
    float2 * scale_b = reinterpret_cast<float2 *>(smem + S::kBScaleOffset);

    if constexpr (!kDesc) {
        if constexpr (kFlat) {
            static_assert(S::kBytes >= (kFlatExperts + 1 + kWarps + 2) * sizeof(int));
            const FlatWork work = pick_flat_tile<kTileJ>(counts, experts, kind, reinterpret_cast<int *>(smem));
            if (work.expert < 0) return;
            expert = work.expert;
            work_first = work.first;
        }
        count = counts[expert];
        if (count <= 0) {
            return;
        }
    }

    __shared__ uint4 iq4_lookup;
    if constexpr (!kPermIQ4 && (DType == YUUKA_DTYPE_IQ4_NL || DType == YUUKA_DTYPE_IQ4_XS)) {
        if (threadIdx.x == 0) {
            iq4_lookup = make_uint4(0xbfad9881u, 0xf6eaddcfu, 0x26190d01u, 0x71594535u);
        }
        __syncthreads();
    }
    const uint8_t * iq4_lut = reinterpret_cast<const uint8_t *>(&iq4_lookup);

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int64_t n0 = static_cast<int64_t>(kDesc ? blockIdx.x : blockIdx.y) * T::kTileI;
    const uint8_t * weights =
        w + static_cast<int64_t>(expert) * n_out * row_bytes;
    const int64_t bucket = offsets != nullptr ? offsets[expert] :
        static_cast<int64_t>(expert) * rows * used;

    const int row_base = (warp % T::kRowGroups) * kFragRows;
    const int col_base = (warp / T::kRowGroups) * T::kTokensPerWarp;
    const int operand_lane = kDirectIQ ? lane % kFragRows : lane;
    const int a_base = (warp % T::kRowGroups) * kPairsPerStep * kPairBytes
                       + operand_lane * kLaneBytes;
    int b_base[T::kTokenTiles];
    #pragma unroll
    for (int t = 0; t < T::kTokenTiles; ++t) {
        const int group = col_base / kFragRows + t;
        b_base[t] = group * kPairsPerStep * kPairBytes + operand_lane * kLaneBytes;
    }

    float sum[T::kTokenTiles][8];
    float up_sum[T::kTokenTiles][8];

    for (int a0 = work_first;; a0 += kTileJ) {
        const int take = kDesc ? work_take : (count - a0 < kTileJ ? count - a0 : kTileJ);
        #pragma unroll
        for (int t = 0; t < T::kTokenTiles; ++t) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                sum[t][e] = 0.0f;
                if constexpr (kFused) up_sum[t][e] = 0.0f;
            }
        }
        for (int64_t k0 = 0; k0 < n_in; k0 += kStepK) {
            if constexpr (kFused && kTileJ <= 32) {
                if constexpr (kDirectIQ) {
                    stage_iq_direct_activations<kTileJ, kStepK, false>(
                        tile_b, scale_b, xs, xds, assign_rows, assign_slots, used, bucket, a0, take,
                        n_in, k0, false);
                } else {
                    stage_activations_gather<kTileJ, kStepK, false>(
                        tile_b, scale_b, xs, xds, assign_rows, assign_slots, bucket,
                        a0, take, used, n_in, k0, false);
                }
                const auto * up_weights = up_w + int64_t(expert) * n_out * row_bytes;
                if constexpr (kDualA) {
                    int8_t * tile_a2 = reinterpret_cast<int8_t *>(smem + S::kA2Offset);
                    float * scale_a2 = reinterpret_cast<float *>(smem + S::kAScale2Offset);
                    stage_iq_direct_weights<DType, T::kTileI, kStepK>(
                        tile_a, scale_a, weights, row_bytes, n0, n_out, k0, iq4_lut);
                    stage_iq_direct_weights<DType, T::kTileI, kStepK>(
                        tile_a2, scale_a2, up_weights, row_bytes, n0, n_out, k0, iq4_lut);
                    __syncthreads();
                    float partial[T::kTokenTiles][8];
                    #pragma unroll
                    for (int t = 0; t < T::kTokenTiles; ++t) {
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) partial[t][e] = sum[t][e];
                    }
                    #pragma nounroll
                    for (int pair = 0; pair < kPairsPerStep; ++pair) {
                        accumulate_pair<DType, T, kDirectIQ>(partial, tile_a, tile_b, scale_a, scale_b,
                            a_base, b_base, row_base, col_base, lane, pair);
                    }
                    #pragma unroll
                    for (int t = 0; t < T::kTokenTiles; ++t) {
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) sum[t][e] = partial[t][e];
                    }
                    #pragma unroll
                    for (int t = 0; t < T::kTokenTiles; ++t) {
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) partial[t][e] = up_sum[t][e];
                    }
                    #pragma nounroll
                    for (int pair = 0; pair < kPairsPerStep; ++pair) {
                        accumulate_pair<DType, T, kDirectIQ>(partial, tile_a2, tile_b, scale_a2, scale_b,
                            a_base, b_base, row_base, col_base, lane, pair);
                    }
                    #pragma unroll
                    for (int t = 0; t < T::kTokenTiles; ++t) {
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) up_sum[t][e] = partial[t][e];
                    }
                    __syncthreads();
                } else {
                    #pragma nounroll
                    for (int phase = 0; phase < 2; ++phase) {
                        const auto * matrix = phase == 0 ? weights : up_weights;
                        if constexpr (kDirectIQ) {
                            stage_iq_direct_weights<DType, T::kTileI, kStepK>(
                                tile_a, scale_a, matrix, row_bytes, n0, n_out, k0, iq4_lut);
                        } else {
                            stage_weight_tile<DType, T::kTileI, kStepK>(
                                tile_a, scale_a, matrix, row_bytes, n0, n_out, k0, iq4_lut);
                        }
                        __syncthreads();
                        float partial[T::kTokenTiles][8];
                        #pragma unroll
                        for (int t = 0; t < T::kTokenTiles; ++t) {
                            #pragma unroll
                            for (int e = 0; e < 8; ++e) partial[t][e] = phase == 0 ? sum[t][e] : up_sum[t][e];
                        }
                        #pragma nounroll
                        for (int pair = 0; pair < kPairsPerStep; ++pair) {
                            accumulate_pair<DType, T, kDirectIQ>(partial, tile_a, tile_b, scale_a, scale_b,
                                a_base, b_base, row_base, col_base, lane, pair);
                        }
                        if (phase == 0) {
                            #pragma unroll
                            for (int t = 0; t < T::kTokenTiles; ++t) {
                                #pragma unroll
                                for (int e = 0; e < 8; ++e) sum[t][e] = partial[t][e];
                            }
                        } else {
                            #pragma unroll
                            for (int t = 0; t < T::kTokenTiles; ++t) {
                                #pragma unroll
                                for (int e = 0; e < 8; ++e) up_sum[t][e] = partial[t][e];
                            }
                        }
                        __syncthreads();
                    }
                }
            } else {
                if constexpr (kDirectIQ2 || kDirectIQ) {
                    stage_iq_direct_weights<DType, T::kTileI, kStepK, kPermIQ4>(
                        tile_a, scale_a, weights, row_bytes, n0, n_out, k0, iq4_lut);
                    stage_iq_direct_activations<kTileJ, kStepK, kActivationBySlot>(
                        tile_b, scale_b, xs, xds, assign_rows, assign_slots, used, bucket, a0, take,
                        n_in, k0, compact_act);
                } else {
                    stage_weight_tile<DType, T::kTileI, kStepK>(
                        tile_a, scale_a, weights, row_bytes, n0, n_out, k0, iq4_lut);
                    stage_activations_gather<kTileJ, kStepK, kActivationBySlot>(
                        tile_b, scale_b, xs, xds, assign_rows, assign_slots, bucket,
                        a0, take, used, n_in, k0, compact_act);
                }
                __syncthreads();
                if constexpr (kDirectIQ && !kDirectIQ2 && kActivationBySlot && kTileJ == 32) {
                    #pragma nounroll
                    for (int pair = 0; pair < kPairsPerStep; ++pair) {
                        accumulate_pair<DType, T, kDirectIQ>(sum, tile_a, tile_b, scale_a, scale_b,
                                                        a_base, b_base, row_base, col_base, lane, pair);
                    }
                } else {
                    #pragma unroll
                    for (int pair = 0; pair < kPairsPerStep; ++pair) {
#if defined(__gfx1151__)
                        if constexpr (kDirectIQ2) {
                            using Operand = int32_t __attribute__((ext_vector_type(4)));
                            using Accum = int32_t __attribute__((ext_vector_type(8)));
                            const int operand_lane = lane % kFragRows;
                            const int direct_a = (row_base / kFragRows) *
                                                     kPairsPerStep * kPairBytes +
                                                 operand_lane * kLaneBytes;
                            const int slice_offset = pair * kPairBytes;
                            const Operand a0 = *reinterpret_cast<const Operand *>(
                                tile_a + direct_a + slice_offset);
                            const Operand a1 = *reinterpret_cast<const Operand *>(
                                tile_a + direct_a + slice_offset + kPairBytes / 2);
                            float wd[8];
                            #pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                const int direct_row = row_base + 2 * e + (lane >> 4);
                                wd[e] = scale_a[(2 * pair) * T::kTileI + direct_row];
                            }
                            #pragma unroll
                            for (int t = 0; t < T::kTokenTiles; ++t) {
                                const int direct_b = (col_base / kFragRows + t) *
                                                         kPairsPerStep * kPairBytes +
                                                     operand_lane * kLaneBytes;
                                const Operand b0 = *reinterpret_cast<const Operand *>(
                                    tile_b + direct_b + slice_offset);
                                const Operand b1 = *reinterpret_cast<const Operand *>(
                                    tile_b + direct_b + slice_offset + kPairBytes / 2);
                                Accum accum = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                                    true, a0, true, b0, Accum{}, true);
                                accum = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                                    true, a1, true, b1, accum, true);
                                const float2 dsb =
                                    scale_b[pair * kTileJ + col_base + t * kFragRows +
                                            (lane & 15)];
                                #pragma unroll
                                for (int e = 0; e < 8; ++e) {
                                    sum[t][e] = fmaf(wd[e] * dsb.x,
                                                     static_cast<float>(accum[e]),
                                                     fmaf(0.0f, dsb.y, sum[t][e]));
                                }
                            }
                            continue;
                        }
#endif
                        accumulate_pair<DType, T, kDirectIQ>(sum, tile_a, tile_b, scale_a, scale_b,
                                                        a_base, b_base, row_base, col_base, lane, pair);
                    }
                }
                __syncthreads();
                if constexpr (kFused) {
                    const auto * up_weights = up_w + int64_t(expert) * n_out * row_bytes;
                    if constexpr (kDirectIQ) {
                        stage_iq_direct_weights<DType, T::kTileI, kStepK>(
                            tile_a, scale_a, up_weights, row_bytes, n0, n_out, k0, iq4_lut);
                    } else {
                        stage_weight_tile<DType, T::kTileI, kStepK>(
                            tile_a, scale_a, up_weights, row_bytes, n0, n_out, k0, iq4_lut);
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int pair = 0; pair < kPairsPerStep; ++pair) {
                        accumulate_pair<DType, T, kDirectIQ>(up_sum, tile_a, tile_b, scale_a, scale_b,
                                                        a_base, b_base, row_base, col_base, lane, pair);
                    }
                    __syncthreads();
                }
            }
        }
        if constexpr (kFused) {
            quantize_gate_up<T, kStepK>(sum, up_sum, smem, act_qs, act_ds,
                                        assign_rows, assign_slots, bucket + a0,
                                        take, n0, n_out, used, compact_act);
        } else {
            store_tile_coalesced<T, kStepK, kActivationBySlot, kOutBF16,
                                 !(kDesc || kFlat)>(
                out, sum, smem, assign_rows, assign_slots, bucket, a0, take,
                n0, n_out, used, compact_act);
        }
        if (kDesc || kFlat || count - a0 <= kTileJ) break;
    }
}

template <uint32_t DType, int kTileJ, int kStepK, bool kActivationBySlot,
          bool kDirectIQ2 = false, bool kFused = false, bool kFlat = false,
          bool kDesc = false, bool kOutBF16 = false>
void launch_tile(void * out, const int8_t * xs, const float2 * xds,
                 const uint8_t * w, uint64_t row_bytes, const int32_t * counts,
                 const int32_t * assign_rows, const int32_t * assign_slots,
                 int rows, int experts, int used, int n_in, int n_out,
                 const int32_t * offsets, hipStream_t stream,
                 const uint8_t * up_w = nullptr, int8_t * act_qs = nullptr,
                 float2 * act_ds = nullptr, TileBucket kind = TileBucket::All,
                 const void * tiles = nullptr, int table_idx = 0,
                 uint64_t table_byte_off = 0, uint64_t desc_max_tiles = 0,
                 bool compact_act = false) {
    using T = Tile<kTileJ, kFused>;
    constexpr bool kDualA =
        kDesc && kFused && kTileJ == 32 &&
        is_direct_iq_codebook<DType, kActivationBySlot, kFused>();
    using S = Shared<T, kStepK, kDualA>;
    static const hipError_t attribute = hipFuncSetAttribute(
        reinterpret_cast<const void *>(
            &moe_gemm_mmq_kernel<DType, kTileJ, kStepK, kActivationBySlot,
                                 kDirectIQ2, kFused, kFlat, kDesc, kOutBF16>),
        hipFuncAttributeMaxDynamicSharedMemorySize, S::kBytes);
    // A rejected attribute makes the launch below fail with a clear device
    // error through the caller's hipGetLastError check; nothing runs silently.
    (void)attribute;
    constexpr int kTileI = T::kTileI;
    const unsigned ch_blocks = static_cast<unsigned>((int64_t(n_out) + kTileI - 1) / kTileI);
    dim3 grid;
    if constexpr (kDesc) {
        if (desc_max_tiles == 0) return;
        // Channel tiles walk blockIdx.x so adjacent blocks share an expert's
        // activation tile in L2/MALL; blockIdx.y indexes the descriptor table.
        grid = dim3(ch_blocks, static_cast<unsigned>(desc_max_tiles));
    } else {
        uint64_t blocks = experts;
        if constexpr (kFlat) {
            const uint64_t assignments = uint64_t(rows) * used;
            if (kind == TileBucket::Small) {
                blocks = std::min(uint64_t(experts), assignments);
            } else {
                const uint64_t active = kind == TileBucket::Large ? assignments / 17 : assignments;
                if (active == 0) return;
                blocks = std::min(uint64_t(experts), active) + assignments / kTileJ;
            }
        }
        grid = dim3(static_cast<unsigned>(blocks), ch_blocks);
    }
    moe_gemm_mmq_kernel<DType, kTileJ, kStepK, kActivationBySlot, kDirectIQ2, kFused, kFlat, kDesc, kOutBF16>
        <<<grid, kThreads, S::kBytes, stream>>>(
            out, xs, xds, w, row_bytes, counts, assign_rows, assign_slots, offsets, rows,
            used, n_in, n_out, up_w, act_qs, act_ds, experts, kind, tiles, table_idx,
            table_byte_off, compact_act);
}

// assignment_tile_step selects the K step that keeps two blocks resident per
// CU for the tile width. The wide assignment tile stages twice the activation
// bytes, so it halves the K step, which is the same 30 KiB budget the dense
// GEMM measured.
template <int kTileJ>
constexpr int assignment_tile_step() {
    return kTileJ <= 64 ? 128 : 64;
}

constexpr bool supported_tile(int tile_j) {
    return tile_j == 16 || tile_j == 32 || tile_j == 64 || tile_j == 128;
}

#if defined(YUUKA_MOE_J16_SPLIT_WAVES)
// The lower four waves compute gate and the upper four compute up for the
// same 64 channels and 16 assignments. Each wave retains one FP32 fragment.
struct SplitGateUpTile : Tile<16, true> {
    static constexpr int kRowGroups = kWarps / 2;
    static constexpr int kTileI = kRowGroups * kFragRows;
};

constexpr int kSplitGateUpStepK = 128;
using SplitGateUpShared = Shared<SplitGateUpTile, kSplitGateUpStepK, true>;
static_assert(SplitGateUpShared::kBytes == Shared<Tile<16, true>, kSplitGateUpStepK>::kBytes);

template <uint32_t DType>
__global__ void moe_gate_up_split_waves_j16_kernel(
    const int8_t * xs, const float2 * xds, const uint8_t * gate_w,
    const uint8_t * up_w, uint64_t row_bytes, const int32_t * assign_rows,
    const int32_t * offsets, int n_in, int n_out, int8_t * act_qs,
    float2 * act_ds, const void * tiles, uint64_t table_byte_off) {
    using T = SplitGateUpTile;
    using S = SplitGateUpShared;
    constexpr int kStepK = kSplitGateUpStepK;
    constexpr int kProjectionThreads = kThreads / 2;
    constexpr int kPairs = kStepK / 32;
    static_assert(is_direct_iq_codebook<DType, false, true>());
    if (int(blockIdx.y) >= static_cast<const int32_t *>(tiles)[0]) return;
    const auto * desc = reinterpret_cast<const yuuka_moe_work_tile *>(
        static_cast<const uint8_t *>(tiles) + table_byte_off);
    const yuuka_moe_work_tile work = desc[blockIdx.y];
    const int64_t bucket = offsets[work.expert];
    const int64_t n0 = int64_t(blockIdx.x) * T::kTileI;
    const bool up = threadIdx.x >= kProjectionThreads;
    const auto * weights = (up ? up_w : gate_w) + int64_t(work.expert) * n_out * row_bytes;

    extern __shared__ __align__(16) unsigned char smem[];
    auto * tile_a = reinterpret_cast<int8_t *>(smem + (up ? S::kA2Offset : 0));
    auto * scale_a = reinterpret_cast<float *>(smem + (up ? S::kAScale2Offset : S::kAScaleOffset));
    auto * tile_b = reinterpret_cast<int8_t *>(smem + S::kABytes);
    auto * scale_b = reinterpret_cast<float2 *>(smem + S::kBScaleOffset);
    const int lane = threadIdx.x % 32;
    const int row_group = (threadIdx.x / 32) % T::kRowGroups;
    const int operand_lane = lane % kFragRows;
    const int a_base = row_group * kPairs * kPairBytes + operand_lane * kLaneBytes;
    const int b_base[1] = {operand_lane * kLaneBytes};
    float sum[1][8] = {};
    for (int64_t k0 = 0; k0 < n_in; k0 += kStepK) {
        stage_iq_direct_activations<T::kWidth, kStepK, false>(
            tile_b, scale_b, xs, xds, assign_rows, nullptr, 0, bucket, work.first,
            work.take, n_in, k0, false);
        stage_iq_direct_weights<DType, T::kTileI, kStepK, false, kProjectionThreads>(
            tile_a, scale_a, weights, row_bytes, n0, n_out, k0, nullptr);
        __syncthreads();
        #pragma nounroll
        for (int pair = 0; pair < kPairs; ++pair) {
            accumulate_pair<DType, T, true>(sum, tile_a, tile_b, scale_a, scale_b,
                a_base, b_base, row_group * kFragRows, 0, lane, pair);
        }
        __syncthreads();
    }
    quantize_gate_up<T, kStepK, true>(sum, sum, smem, act_qs, act_ds, nullptr,
        nullptr, bucket + work.first, work.take, n0, n_out, 0, true);
}

template <uint32_t DType>
void launch_split_gate_up_j16(
    const int8_t * xs, const float2 * xds, const uint8_t * w, uint64_t row_bytes,
    const int32_t * assign_rows, const int32_t * offsets, int n_in, int n_out,
    const uint8_t * up_w, int8_t * act_qs, float2 * act_ds, const void * tiles,
    uint64_t table_byte_off, uint64_t max_tiles, hipStream_t stream) {
    const dim3 grid(n_out / SplitGateUpTile::kTileI, static_cast<unsigned>(max_tiles));
    moe_gate_up_split_waves_j16_kernel<DType>
        <<<grid, kThreads, SplitGateUpShared::kBytes, stream>>>(
            xs, xds, w, up_w, row_bytes, assign_rows, offsets, n_in, n_out,
            act_qs, act_ds, tiles, table_byte_off);
}
#endif

#ifndef YUUKA_MOE_DESC_LARGE_J64
#define YUUKA_MOE_DESC_LARGE_J64 0
#endif

template <uint32_t DType, bool BySlot, bool Fused, bool OutBF16 = false>
bool launch_flat_mmq(void * out, const int8_t * xs, const float2 * xds, const uint8_t * w,
    uint64_t row_bytes, const int32_t * counts, const int32_t * assign_rows,
    const int32_t * assign_slots, int rows, int experts, int used, int n_in,
    int n_out, int tile_j, const int32_t * offsets, hipStream_t stream,
    const uint8_t * up_w, int8_t * act_qs, float2 * act_ds, const void * tiles,
    bool compact_act) {
    if (tiles != nullptr && YUUKA_MOE_FLAT_POLICY == 0) {
        yuuka_moe_tiles_layout layout{};
        if (yuuka_moe_tiles_compute_layout(uint64_t(rows), uint64_t(experts), uint64_t(used), &layout)) {
            const uint64_t assignments = uint64_t(rows) * used;
            const uint64_t max_s16 = std::min(uint64_t(experts), assignments);
            const uint64_t active_large = assignments / 17;
            const bool use_j64 = !Fused && ((YUUKA_MOE_DESC_LARGE_J64 == 1 && BySlot) ||
                                            (YUUKA_MOE_DESC_LARGE_J64 == 2) ||
                                            (BySlot && tile_j >= 64));
            // Tight mathematical upper bounds on large-bucket tile counts:
            // for every expert with c >= 17, ceil(c/32) <= 2*c/33 (tight at c=33)
            // and ceil(c/64) <= c/17 (tight at c=17), while also bounded by
            // experts + assignments/J.
            const uint64_t tight_large = active_large == 0 ? 0 :
                (use_j64 ? active_large : (2u * assignments) / 33u);
            const uint64_t cap_large = use_j64 ? layout.cap_large64 : layout.cap_large32;
            const uint64_t max_large = std::min(tight_large, cap_large);
            if (max_s16 <= 65535 && max_large <= 65535) {
                bool split_small = false;
#if defined(YUUKA_MOE_J16_SPLIT_WAVES)
                if constexpr (Fused && !BySlot && !OutBF16 &&
                              (DType == YUUKA_DTYPE_IQ2_S || DType == YUUKA_DTYPE_IQ3_XXS ||
                               DType == YUUKA_DTYPE_IQ3_S)) {
                    split_small = compact_act && n_in % kSplitGateUpStepK == 0 &&
                                  n_out % SplitGateUpTile::kTileI == 0;
                    if (split_small) {
                        launch_split_gate_up_j16<DType>(xs, xds, w, row_bytes, assign_rows,
                            offsets, n_in, n_out, up_w, act_qs, act_ds, tiles,
                            layout.off_small16, max_s16, stream);
                    }
                }
#endif
                if (!split_small) {
                    constexpr int kSmallK = assignment_tile_step<16>();
                    launch_tile<DType, 16, kSmallK, BySlot, false, Fused, false, true, OutBF16>(
                        out, xs, xds, w, row_bytes, counts, assign_rows, assign_slots, rows, experts,
                        used, n_in, n_out, offsets, stream, up_w, act_qs, act_ds, TileBucket::Small,
                        tiles, 0, layout.off_small16, max_s16, compact_act);
                }
                if (max_large == 0 || hipPeekAtLastError() != hipSuccess) return true;
                if constexpr (!Fused) {
                    if (use_j64) {
                        launch_tile<DType, 64, assignment_tile_step<64>(), BySlot, false, false, false, true, OutBF16>(
                            out, xs, xds, w, row_bytes, counts, assign_rows, assign_slots, rows, experts,
                            used, n_in, n_out, offsets, stream, up_w, act_qs, act_ds, TileBucket::Large,
                            tiles, 2, layout.off_large64, max_large, compact_act);
                        return true;
                    }
                }
                constexpr int kLarge32K = assignment_tile_step<32>();
                launch_tile<DType, 32, kLarge32K, BySlot, false, Fused, false, true, OutBF16>(
                    out, xs, xds, w, row_bytes, counts, assign_rows, assign_slots, rows, experts,
                    used, n_in, n_out, offsets, stream, up_w, act_qs, act_ds, TileBucket::Large,
                    tiles, 1, layout.off_large32, max_large, compact_act);
                return true;
            }
        }
    }
    // pick_flat_tile scans at most kFlatExperts (512) experts in LDS; fall back
    // to the legacy expert-grid launcher when experts exceeds that bound.
    if (experts > kFlatExperts) {
        return false;
    }
    const auto launch = [&](auto tile, TileBucket kind) {
        constexpr int J = decltype(tile)::value;
        constexpr int K = Fused && J <= 32 ? 64 : assignment_tile_step<J>();
        launch_tile<DType, J, K, BySlot, false, Fused, true, false, OutBF16>(
            out, xs, xds, w, row_bytes, counts, assign_rows, assign_slots, rows, experts, used,
            n_in, n_out, offsets, stream, up_w, act_qs, act_ds, kind, nullptr, 0, 0, 0,
            compact_act);
    };
    if (YUUKA_MOE_FLAT_POLICY == 16 || rows < 128) {
        launch(std::integral_constant<int, 16>{}, TileBucket::All);
        return true;
    }
    if (YUUKA_MOE_FLAT_POLICY == 32) {
        launch(std::integral_constant<int, 32>{}, TileBucket::All);
        return true;
    }
    launch(std::integral_constant<int, 16>{}, TileBucket::Small);
    if (hipPeekAtLastError() != hipSuccess) return true;
    if constexpr (BySlot) {
        if (tile_j >= 64) {
            launch(std::integral_constant<int, 64>{}, TileBucket::Large);
            return true;
        }
    }
    launch(std::integral_constant<int, 32>{}, TileBucket::Large);
    return true;
}

template <bool kActivationBySlot, bool kFused = false, bool kOutBF16 = false>
int launch_moe_mmq(void * out, const int8_t * xs, const float2 * xds,
                   const uint8_t * w, uint64_t row_bytes, const int32_t * counts,
                   const int32_t * assign_rows, const int32_t * assign_slots,
                   int rows, int experts, int used, int n_in, int n_out,
                   uint32_t dtype, int tile_j, const int32_t * offsets, hipStream_t stream,
                   const uint8_t * up_w = nullptr, int8_t * act_qs = nullptr,
                   float2 * act_ds = nullptr, const void * tiles = nullptr,
                   bool compact_act = false) {
    if (rows <= 0 || experts <= 0 || used <= 0 || n_in <= 0 || n_out <= 0 ||
        !supported_tile(tile_j) || ((tiles != nullptr || compact_act) && offsets == nullptr)) {
        return YUUKA_ERR_INVALID_ARGUMENT;
    }
    // The measured qwen35moe gate/up cell. The direct layout keeps both
    // (assignment, pair) operands contiguous and applies one FP32 scale after
    // the exact int32 dot of each 32-value group.
    if constexpr (!kActivationBySlot && !kFused && !kOutBF16) {
        if (dtype == YUUKA_DTYPE_IQ2_XXS && tile_j == 32 && rows == 512 &&
            n_in == 2048 && n_out == 512) {
            launch_tile<YUUKA_DTYPE_IQ2_XXS, 32, 128, false, true>(
                out, xs, xds, w, row_bytes, counts, assign_rows, assign_slots,
                rows, experts, used, n_in, n_out, offsets, stream, nullptr, nullptr,
                nullptr, TileBucket::All, nullptr, 0, 0, 0, compact_act);
            return YUUKA_OK;
        }
    }
    // Compact IQ buckets use the flattened/descriptor schedule. Sparse buckets
    // and IQ2_XXS retain the measured expert grid of the legacy routes.
    if (experts <= (tiles != nullptr ? 1024 : kFlatExperts) && offsets != nullptr &&
        tile_j <= (kFused ? 32 : 64) && uint64_t(rows) * used + experts <= UINT32_MAX / kThreads &&
        uint64_t(n_out) <= 65535 * 64) {
        #define YUUKA_MOE_FLAT_CASE(DT) \
            case DT: \
                if (launch_flat_mmq<DT, kActivationBySlot, kFused, kOutBF16>(out, xs, xds, w, row_bytes, \
                    counts, assign_rows, assign_slots, rows, experts, used, n_in, n_out, tile_j, \
                    offsets, stream, up_w, act_qs, act_ds, tiles, compact_act)) { \
                    return YUUKA_OK; \
                } \
                break
        switch (dtype) {
            YUUKA_MOE_FLAT_CASE(YUUKA_DTYPE_IQ2_S);
            YUUKA_MOE_FLAT_CASE(YUUKA_DTYPE_IQ2_XS);
            YUUKA_MOE_FLAT_CASE(YUUKA_DTYPE_IQ3_S);
            YUUKA_MOE_FLAT_CASE(YUUKA_DTYPE_IQ3_XXS);
            YUUKA_MOE_FLAT_CASE(YUUKA_DTYPE_IQ4_XS);
            YUUKA_MOE_FLAT_CASE(YUUKA_DTYPE_IQ4_NL);
            YUUKA_MOE_FLAT_CASE(YUUKA_DTYPE_Q2_0);
            default: break;
        }
        #undef YUUKA_MOE_FLAT_CASE
    }
    #define YUUKA_MOE_MMQ_CASE(DT, J)                                                 \
        if (dtype == (DT) && tile_j == (J)) {                                        \
            launch_tile<DT, J, (kFused && J <= 32) ? 64 : assignment_tile_step<J>(), kActivationBySlot,       \
                        false, kFused, false, false, kOutBF16>(                        \
                out, xs, xds, w, row_bytes, counts, assign_rows, assign_slots, rows,  \
                experts, used, n_in, n_out, offsets, stream, up_w, act_qs, act_ds,    \
                TileBucket::All, nullptr, 0, 0, 0, compact_act);                      \
            return YUUKA_OK;                                                         \
        }
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_Q4_K, 16)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_Q4_K, 32)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_Q4_K, 64)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_Q4_K, 128)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_Q5_K, 16)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_Q5_K, 32)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_Q5_K, 64)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_Q5_K, 128)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_Q6_K, 16)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_Q6_K, 32)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_Q6_K, 64)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_Q6_K, 128)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ2_XXS, 16)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ2_XXS, 32)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ2_XXS, 64)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ2_XXS, 128)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ2_XS, 16)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ2_XS, 32)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ2_XS, 64)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ2_XS, 128)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ2_S, 16)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ2_S, 32)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ2_S, 64)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ2_S, 128)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ3_S, 16)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ3_S, 32)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ3_S, 64)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ3_S, 128)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ3_XXS, 16)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ3_XXS, 32)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ3_XXS, 64)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ3_XXS, 128)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ4_NL, 16)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ4_NL, 32)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ4_NL, 64)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ4_NL, 128)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ4_XS, 16)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ4_XS, 32)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ4_XS, 64)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_IQ4_XS, 128)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_Q2_0, 16)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_Q2_0, 32)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_Q2_0, 64)
    YUUKA_MOE_MMQ_CASE(YUUKA_DTYPE_Q2_0, 128)
    #undef YUUKA_MOE_MMQ_CASE
    // Unreached for a validated plan: the C ABI rejects an unsupported dtype
    // or tile width before the op is submitted.
    return YUUKA_ERR_UNSUPPORTED;
}

} // namespace

namespace yuuka {

int launch_moe_gate_up_mmq(const int8_t * norm_qs, const float2 * norm_ds,
                          const void * gate_exps, const void * up_exps,
                          const int32_t * counts, const int32_t * assign_rows,
                          const int32_t * assign_slots, float * gate_out,
                          float * up_out, int rows, int experts, int used,
                          int hidden, int ffn, uint64_t hidden_row_bytes,
                          uint32_t dtype, int tile_j, const int32_t * offsets,
                          hipStream_t stream, const void * tiles,
                          uint32_t flags) {
    if ((flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_MOE_COMPACT_ACT)) != 0u) {
        return YUUKA_ERR_UNSUPPORTED;
    }
    const bool compact_act = (flags & YUUKA_OP_FLAG_MOE_COMPACT_ACT) != 0u;
    int status = launch_moe_mmq<false>(
        gate_out, norm_qs, norm_ds, static_cast<const uint8_t *>(gate_exps),
        hidden_row_bytes, counts, assign_rows, assign_slots, rows, experts, used,
        hidden, ffn, dtype, tile_j, offsets, stream, nullptr, nullptr, nullptr,
        tiles, compact_act);
    if (status != YUUKA_OK) {
        return status;
    }
    if (hipPeekAtLastError() != hipSuccess) {
        return YUUKA_ERR_DEVICE;
    }
    return launch_moe_mmq<false>(
        up_out, norm_qs, norm_ds, static_cast<const uint8_t *>(up_exps),
        hidden_row_bytes, counts, assign_rows, assign_slots, rows, experts, used,
        hidden, ffn, dtype, tile_j, offsets, stream, nullptr, nullptr, nullptr,
        tiles, compact_act);
}

int launch_moe_gate_up_swiglu_q8_mmq(
    const int8_t * norm_qs, const float2 * norm_ds, const void * gate_exps,
    const void * up_exps, const int32_t * counts, const int32_t * assign_rows,
    const int32_t * assign_slots, int8_t * act_qs, float2 * act_ds, int rows,
    int experts, int used, int hidden, int ffn, uint64_t hidden_row_bytes,
    uint32_t dtype, int tile_j, const int32_t * offsets, hipStream_t stream,
    const void * tiles, uint32_t flags) {
    if ((flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_MOE_COMPACT_ACT)) != 0u) {
        return YUUKA_ERR_UNSUPPORTED;
    }
    const bool compact_act = (flags & YUUKA_OP_FLAG_MOE_COMPACT_ACT) != 0u;
    return launch_moe_mmq<false, true>(
        nullptr, norm_qs, norm_ds, static_cast<const uint8_t *>(gate_exps),
        hidden_row_bytes, counts, assign_rows, assign_slots, rows, experts, used,
        hidden, ffn, dtype, tile_j, offsets, stream, static_cast<const uint8_t *>(up_exps),
        act_qs, act_ds, tiles, compact_act);
}

int launch_moe_down_mmq(const int8_t * act_qs, const float2 * act_ds,
                       const void * down_exps, const int32_t * counts,
                       const int32_t * assign_rows, const int32_t * assign_slots,
                       void * out, int rows, int experts, int used, int hidden,
                       int ffn, uint64_t ffn_row_bytes, uint32_t dtype,
                       int tile_j, const int32_t * offsets, hipStream_t stream,
                       const void * tiles, uint32_t flags) {
    if ((flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_MOE_COMPACT_ACT |
                   YUUKA_OP_FLAG_MOE_OUT_BF16)) != 0u) {
        return YUUKA_ERR_UNSUPPORTED;
    }
    const bool compact_act = (flags & YUUKA_OP_FLAG_MOE_COMPACT_ACT) != 0u;
    if ((flags & YUUKA_OP_FLAG_MOE_OUT_BF16) != 0u) {
        return launch_moe_mmq<true, false, true>(
            out, act_qs, act_ds, static_cast<const uint8_t *>(down_exps),
            ffn_row_bytes, counts, assign_rows, assign_slots, rows, experts, used,
            ffn, hidden, dtype, tile_j, offsets, stream, nullptr, nullptr, nullptr,
            tiles, compact_act);
    }
    return launch_moe_mmq<true, false, false>(
        out, act_qs, act_ds, static_cast<const uint8_t *>(down_exps),
        ffn_row_bytes, counts, assign_rows, assign_slots, rows, experts, used,
        ffn, hidden, dtype, tile_j, offsets, stream, nullptr, nullptr, nullptr,
        tiles, compact_act);
}

} // namespace yuuka
