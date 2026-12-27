#include "../common.cuh"
#include "../iq_decode.cuh"
#include "../quant.cuh"
#include "../yuuka_kernels.h"
#include "mmq_tile.cuh"

#include <rocwmma/rocwmma.hpp>


// Int8 MMQ prefill GEMM and its Q8_1 activation quantizer.
//
// The design follows llama.cpp's MMQ approach (MIT, commit b1b770d90) at the
// algorithmic level: activations are quantized to int8 with one FP32 scale and
// one FP32 block sum per 32 values, packed K-quant weights stay quantized and
// are decoded to int8, and the 16x16x16 int8 WMMA accumulates exact int32
// products. The 32-value weight scale is applied after each pair of 16-wide
// slices, which is exact because the int32 partial sum is exact and the scale
// is constant across the block. The Q4_K/Q5_K min term becomes a per-row
// weight minimum dotted with the activation block sum.
//
// The implementation here is independent: staging, tile shape, scale layout,
// and epilogue were written for this repository and validated against the CPU
// reference in tests/hip/prefill_test.cpp.
//
// The generic gfx1151 path was tuned on Q4_K 2560 -> 9216 at M=512.
// Its staging and K loop are organized for instruction issue:
//   - both operands are staged in fragment register order, so each fragment
//     pair is one ds_read_b128 and the staging stores are conflict free
//     (LDSBankConflict 0.0% against 35.9% for row-major staging);
//   - the K step is 128 values, which keeps the staged operands at 30 KiB and
//     therefore two blocks resident per CU (occupancy 45.6% against 23.9%);
//   - the epilogue writes the accumulators straight to global memory instead
//     of transposing through a 33 KiB LDS tile, which would break the two-block
//     residency for a store pattern that is already two 64-byte runs per warp.
// See docs/kernels.md for the contract and docs/benchmarks.md for the attribution.

namespace {

constexpr int kTileI = 64;   // output channels (weight rows)
constexpr int kTileJ = 128;  // tokens
constexpr int kStepK = 128;  // K values staged per step
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kBlock32 = kStepK / 32;
constexpr int64_t kDirectRows = 512;
constexpr int64_t kDirectInput = 2560;
constexpr int64_t kDirectOutput = 9216;
// The same launch grid supplies twice as many channel blocks and half as
// many token blocks as the direct layout. Remap its x half inside the kernel.
constexpr int kDirectTileI = 2 * kTileI;
constexpr int kDirectTileJ = kTileJ / 2;
constexpr int kDirectBlocksI = kDirectOutput / kDirectTileI;
constexpr int kDirectWeightStride = (kDirectInput / 256) * 144;
static_assert(kDirectRows % kTileJ == 0 && kDirectOutput % kDirectTileI == 0);
static_assert(kDirectInput % 256 == 0);

// Both operands are staged in the fragment register order of the int8 WMMA
// instead of plain rows. The layout itself lives in mmq_tile.cuh, which the
// grouped MoE expert GEMM shares; it was measured on gfx1151 against the CPU
// product (see docs/kernels.md).
using yuuka_mmq::fragment_offset;
using yuuka_mmq::kFragRows;
using yuuka_mmq::kLaneBytes;
using yuuka_mmq::kPairBytes;
using yuuka_mmq::kSpan;
using yuuka_mmq::set_fragment;
using yuuka_mmq::stage_weights;
constexpr int kRowGroupsI = kTileI / kFragRows;  // 4
constexpr int kRowGroupsJ = kTileJ / kFragRows;  // 8
constexpr int kPairsPerStep = kStepK / 32;       // 4

// One thread decodes a 32-value IQ4 group into the two WMMA half slots.
template <uint32_t DType>
__device__ __forceinline__ void stage_iq4_weights(
    int8_t * tile, float * scales, const uint8_t * w, uint64_t row_bytes,
    int64_t n0, int64_t n_out, int64_t k0, const uint8_t * iq4_lut) {
    static_assert(DType == YUUKA_DTYPE_IQ4_NL || DType == YUUKA_DTYPE_IQ4_XS);
    static_assert(kTileI * kPairsPerStep == kThreads);
    constexpr int block_values = DType == YUUKA_DTYPE_IQ4_NL ? 32 : 256;
    constexpr int block_bytes = DType == YUUKA_DTYPE_IQ4_NL ? 18 : 136;
    const int row = threadIdx.x % kTileI;
    const int pair = threadIdx.x / kTileI;
    const int group = row / kFragRows, lane = row % kFragRows;
    int32_t words[8] = {};
    float lo = 0.0f, hi = 0.0f;
    if (n0 + row < n_out) {
        const int64_t k = k0 + int64_t(pair) * 32;
        const uint8_t * block = w + (n0 + row) * row_bytes + (k / block_values) * block_bytes;
        yuuka_iq::flash_dot32<DType>(block, int(k % block_values), words, lo, hi, iq4_lut);
    }
    auto * first = reinterpret_cast<int4 *>(tile + fragment_offset<false, kPairsPerStep>(
        group, pair, lane, 0));
    auto * second = reinterpret_cast<int4 *>(tile + fragment_offset<false, kPairsPerStep>(
        group, pair, lane, kSpan));
    *first = make_int4(words[0], words[1], words[4], words[5]);
    *second = make_int4(words[2], words[3], words[6], words[7]);
    scales[2 * pair * kTileI + row] = lo;
    scales[(2 * pair + 1) * kTileI + row] = hi;
}

// The direct layout keeps both 16-value halves of one row in a 16-byte slot,
// so one thread writes a 32-value group without lane exchanges. IQ4_NL blocks
// are 32 values and IQ4_XS blocks are 256 values wide; both carry one scale
// per 32-value sub-block.
template <uint32_t DType>
__device__ __forceinline__ void stage_direct_iq4_weights(
    int8_t * tile_a, float * scale_a, const uint8_t * w, uint64_t row_bytes,
    int64_t n0, int64_t k0, const uint8_t * iq4_lut) {
    static_assert(DType == YUUKA_DTYPE_IQ4_NL || DType == YUUKA_DTYPE_IQ4_XS);
    constexpr int block_values = DType == YUUKA_DTYPE_IQ4_NL ? 32 : 256;
    constexpr int block_bytes = DType == YUUKA_DTYPE_IQ4_NL ? 18 : 136;
    #pragma nounroll
    for (int index = threadIdx.x; index < kDirectTileI * kPairsPerStep; index += kThreads) {
        const int channel = index % kDirectTileI;
        const int pair = index / kDirectTileI;
        const int64_t k = k0 + int64_t(pair) * 32;
        const uint8_t * block = w + (n0 + channel) * row_bytes +
                                (k / block_values) * block_bytes;
        int32_t words[8];
        float lo = 0.0f, hi = 0.0f;
        yuuka_iq::flash_dot32<DType>(block, int(k % block_values), words, lo, hi, iq4_lut);
        auto * dst = reinterpret_cast<int4 *>(
            tile_a + fragment_offset<true, kPairsPerStep>(
                         channel / kFragRows, pair, channel % kFragRows, 0));
        dst[0] = make_int4(words[0], words[1], words[2], words[3]);
        dst[kPairBytes / (2 * sizeof(int4))] =
            make_int4(words[4], words[5], words[6], words[7]);
        scale_a[(2 * pair) * kDirectTileI + channel] = lo;
        scale_a[(2 * pair + 1) * kDirectTileI + channel] = hi;
    }
}

// One dynamic shared-memory allocation, sliced by offset. A and B hold the
// staged int8 operands for the current K step and the scale tiles carry the
// weight and activation scales for the same step. The total stays at 30 KiB so
// that two blocks remain resident per CU.
constexpr int kABytes = kRowGroupsI * kPairsPerStep * kPairBytes;
constexpr int kBBytes = kRowGroupsJ * kPairsPerStep * kPairBytes;
constexpr int kOperandBytes = kABytes + kBBytes;
constexpr int kAScaleBytes = (kStepK / 16) * kTileI * sizeof(float);
constexpr int kBScaleBytes = kBlock32 * kTileJ * sizeof(float2);
constexpr int kAScaleOffset = kOperandBytes;
constexpr int kBScaleOffset = kAScaleOffset + kAScaleBytes;
constexpr int kSharedBytes = kBScaleOffset + kBScaleBytes;
constexpr int kDirectABytes = kDirectTileI * kStepK;
constexpr int kDirectBScaleOffset = kAScaleOffset + (kStepK / 16) * kDirectTileI * sizeof(float);
static_assert(kDirectABytes + kDirectTileJ * kStepK == kAScaleOffset);
static_assert(kDirectBScaleOffset + kBlock32 * kDirectTileJ * sizeof(float2) == kSharedBytes);
static_assert(kABytes == 8192 && kBBytes == 16384, "unexpected operand staging size");
static_assert(kSharedBytes == 30720, "unexpected shared memory budget");
static_assert(kSharedBytes <= 64 * 1024, "exceeds the gfx1151 LDS budget");

// stage_activations copies the Q8_1 activation tile and its block scales in the
// same warp-region form. Rows beyond the batch are zeroed, which also zeroes
// their scale and sum, so the epilogue masks them instead of biasing the tile.
__device__ __forceinline__ void stage_activations(int8_t * tile_b, float2 * scale_b,
                                                  const int8_t * xs, const float2 * xds,
                                                  int64_t m0, int64_t rows,
                                                  int64_t n_in, int64_t k0) {
    constexpr int kRegionsPerWarp = (kRowGroupsJ * kPairsPerStep) / kWarps;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row_in_frag = lane & 15;
    const int half = lane >> 4;
    #pragma unroll
    for (int i = 0; i < kRegionsPerWarp; ++i) {
        const int region = warp * kRegionsPerWarp + i;
        const int group = region / kPairsPerStep;
        const int pair = region % kPairsPerStep;
        const int token = group * kFragRows + row_in_frag;
        const int64_t gm = m0 + token;
        const int64_t col = k0 + pair * 32 + half * kSpan;
        int8_t * dst = tile_b + fragment_offset<false, kPairsPerStep>(
                                    group, pair, row_in_frag, half * kSpan);
        uint2 low = make_uint2(0, 0);
        uint2 high = make_uint2(0, 0);
        float2 scale = make_float2(0.0f, 0.0f);
        if (gm < rows) {
            low = *reinterpret_cast<const uint2 *>(xs + gm * n_in + col);
            high = *reinterpret_cast<const uint2 *>(xs + gm * n_in + col + 16);
            scale = xds[gm * (n_in / 32) + (col / 32)];
        }
        *reinterpret_cast<int4 *>(dst) =
            make_int4(static_cast<int>(low.x), static_cast<int>(low.y),
                      static_cast<int>(high.x), static_cast<int>(high.y));
        scale_b[pair * kTileJ + token] = scale;
    }
}

template <uint32_t DType>
__device__ __forceinline__ uint32_t direct_digits(uint32_t ql, uint32_t qh,
                                                int nibble, int subblock) {
    uint32_t digits = (ql >> (4 * nibble)) & 0x0f0f0f0fu;
    if constexpr (DType == YUUKA_DTYPE_Q5_K) {
        digits |= ((qh >> subblock) & 0x01010101u) << 4;
    }
    return digits;
}

// Load the low and high nibbles of two neighboring subblocks together.
// Q5_K also shares their packed high-bit bytes.
template <uint32_t DType>
__device__ __forceinline__ void stage_direct_weights(
    int8_t * tile_a, float * scale_a, const uint8_t * w, uint64_t row_bytes,
    int64_t n0, int64_t k0) {
    constexpr bool kQ5 = DType == YUUKA_DTYPE_Q5_K;
    constexpr int kBlockBytes = kQ5 ? 176 : 144;
    constexpr int kLowOffset = kQ5 ? 48 : 16;
    for (int index = threadIdx.x; index < kDirectTileI * (kPairsPerStep / 2);
         index += kThreads) {
        const int channel = index % kDirectTileI;
        const int packed_pair = index / kDirectTileI;
        const uint8_t * row = w + (n0 + channel) * row_bytes;
        const uint8_t * block = row + (k0 / 256) * kBlockBytes;
        const int first_sub = ((k0 % 256) / 32) + packed_pair * 2;
        const auto * input = reinterpret_cast<const uint4 *>(
            block + kLowOffset + (first_sub / 2) * 32);
        const uint4 low = input[0];
        const uint4 high = input[1];
        uint4 high_bits_low{};
        uint4 high_bits_high{};
        if constexpr (kQ5) {
            const auto * bits = reinterpret_cast<const uint4 *>(block + 16);
            high_bits_low = bits[0];
            high_bits_high = bits[1];
        }
        const float scale = load_f16_device(block);
        const float minimum = -load_f16_device(block + 2);
        #pragma unroll
        for (int nibble = 0; nibble < 2; ++nibble) {
            const int pair = 2 * packed_pair + nibble;
            const int subblock = first_sub + nibble;
            auto * dst = reinterpret_cast<uint4 *>(
                tile_a + fragment_offset<true, kPairsPerStep>(channel / 16, pair, channel % 16, 0));
            dst[0] = make_uint4(
                direct_digits<DType>(low.x, high_bits_low.x, nibble, subblock),
                direct_digits<DType>(low.y, high_bits_low.y, nibble, subblock),
                direct_digits<DType>(low.z, high_bits_low.z, nibble, subblock),
                direct_digits<DType>(low.w, high_bits_low.w, nibble, subblock));
            dst[kPairBytes / (2 * sizeof(uint4))] = make_uint4(
                direct_digits<DType>(high.x, high_bits_high.x, nibble, subblock),
                direct_digits<DType>(high.y, high_bits_high.y, nibble, subblock),
                direct_digits<DType>(high.z, high_bits_high.z, nibble, subblock),
                direct_digits<DType>(high.w, high_bits_high.w, nibble, subblock));
            uint8_t sc = 0;
            uint8_t mn = 0;
            get_scale_min_k4(subblock, block + 4, sc, mn);
            scale_a[(2 * pair) * kDirectTileI + channel] = scale * static_cast<float>(sc);
            scale_a[(2 * pair + 1) * kDirectTileI + channel] = minimum * static_cast<float>(mn);
        }
    }
}

// Q8_0 carries one FP16 scale per 32 values and no minimum, so one 32-value
// group is one fragment pair: the even scale slot holds the block scale and the
// odd slot stays zero, which is the kHasMinimum == false, kScalePer16 == false
// epilogue form. The digits start two bytes into the 34-byte block, so the
// group is read as 16-bit halves and written as the two 16-byte slice slots.
template <int TileI = kDirectTileI>
[[maybe_unused]] __device__ __forceinline__ void stage_direct_q8_0_weights(
    int8_t * tile_a, float * scale_a, const uint8_t * w, uint64_t row_bytes,
    int64_t n0, int64_t k0) {
    for (int index = threadIdx.x; index < TileI * kPairsPerStep;
         index += kThreads) {
        const int channel = index % TileI;
        const int pair = index / TileI;
        const uint8_t * row = w + (n0 + channel) * row_bytes;
        const uint8_t * block = row + ((k0 / 32) + pair) * 34;
        uint32_t words[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            words[i] = load_u32_pair(block + 2 + 4 * i);
        }
        auto * dst = reinterpret_cast<uint4 *>(
            tile_a + fragment_offset<true, kPairsPerStep>(
                         channel / 16, pair, channel % 16, 0));
        dst[0] = make_uint4(words[0], words[1], words[2], words[3]);
        dst[kPairBytes / (2 * sizeof(uint4))] =
            make_uint4(words[4], words[5], words[6], words[7]);
        scale_a[(2 * pair) * TileI + channel] = load_f16_device(block);
        // The odd scale slot carries no minimum and the epilogue does not read
        // it for Q8_0, so the store is not issued.
    }
}

// Decode one 32-value Q6_K region with the same nibble order as q6k_span8.
// Packed words use two-byte-aligned loads. The high bit prevents a borrow
// between bytes when recentering the unsigned digits to signed int8.
[[maybe_unused]] __device__ __forceinline__ void stage_direct_q6_weights(
    int8_t * tile_a, float * scale_a, const uint8_t * w, uint64_t row_bytes,
    int64_t n0, int64_t k0) {
    for (int index = threadIdx.x; index < kDirectTileI * kPairsPerStep; index += kThreads) {
        const int channel = index % kDirectTileI;
        const int pair = index / kDirectTileI;
        const uint8_t * row = w + (n0 + channel) * row_bytes;
        const uint8_t * block = row + (k0 / 256) * 210;
        const int segment = static_cast<int>(k0 % 256) / 32 + pair;
        const int half = segment / 4;
        const int region = segment % 4;
        const uint8_t * ql = block + half * 64 + (region & 1) * 32;
        const uint8_t * qh = block + 128 + half * 32;
        uint32_t digits[8];
        #pragma unroll
        for (int word = 0; word < 8; ++word) {
            const uint32_t low = (load_u32_pair(ql + 4 * word) >> ((region / 2) * 4)) & 0x0f0f0f0fu;
            const uint32_t high = (load_u32_pair(qh + 4 * word) >> (region * 2)) & 0x03030303u;
            const uint32_t packed = low | (high << 4);
            digits[word] = ((packed | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        }
        auto * dst = reinterpret_cast<uint4 *>(
            tile_a + fragment_offset<true, kPairsPerStep>(channel / 16, pair, channel % 16, 0));
        dst[0] = make_uint4(digits[0], digits[1], digits[2], digits[3]);
        dst[kPairBytes / (2 * sizeof(uint4))] = make_uint4(digits[4], digits[5], digits[6], digits[7]);
        const float scale = load_f16_device(block + 208);
        const auto * scales = reinterpret_cast<const int8_t *>(block + 192 + 2 * segment);
        scale_a[(2 * pair) * kDirectTileI + channel] = scale * static_cast<float>(scales[0]);
        scale_a[(2 * pair + 1) * kDirectTileI + channel] = scale * static_cast<float>(scales[1]);
    }
}

// stage_packed_q6_weights copies one predecoded 128x128 tile into the Direct
// LDS layout. The packed tile stores, per 32-value pair and ascending channel,
// a 32-byte signed-digit vector and the two FP32 per-16 scale planes, which is
// exactly the tile stage_direct_q6_weights would produce.
[[maybe_unused]] __device__ __forceinline__ void stage_packed_q6_weights(
    int8_t * tile_a, float * scale_a, const uint8_t * packed,
    int64_t n_in, int64_t n0, int64_t k0) {
    constexpr uint64_t kTileBytes = 20480;
    const uint64_t tiles_per_row = uint64_t(n_in / 128);
    const uint64_t tile_index = uint64_t(n0 / kDirectTileI) * tiles_per_row +
                                uint64_t(k0 / 128);
    const uint8_t * base = packed + tile_index * kTileBytes;
    for (int index = threadIdx.x; index < kDirectTileI * kPairsPerStep; index += kThreads) {
        const int channel = index % kDirectTileI;
        const int pair = index / kDirectTileI;
        const uint64_t slot = uint64_t(pair * kDirectTileI + channel);
        const uint8_t * src = base + slot * 32;
        auto * dst = reinterpret_cast<int4 *>(
            tile_a + fragment_offset<true, kPairsPerStep>(channel / 16, pair, channel % 16, 0));
        dst[0] = *reinterpret_cast<const int4 *>(src);
        dst[kPairBytes / (2 * sizeof(int4))] = *reinterpret_cast<const int4 *>(src + 16);
        scale_a[(2 * pair) * kDirectTileI + channel] =
            *reinterpret_cast<const float *>(base + 16384 + slot * 4);
        scale_a[(2 * pair + 1) * kDirectTileI + channel] =
            *reinterpret_cast<const float *>(base + 16384 + 2048 + slot * 4);
    }
}

// One thread owns both 16-byte slices and
// writes the corresponding scale once. Each slice is contiguous in LDS so
// both halves of the consumer wave can load the same operand.
template <bool MaskRows, int TileJ = kDirectTileJ>
[[maybe_unused]] __device__ __forceinline__ void stage_direct_activations(
    int8_t * tile_b, float2 * scale_b, const int8_t * xs, const float2 * xds,
    int64_t n_in, int64_t m0, int64_t k0, int64_t rows) {
    for (int index = threadIdx.x; index < TileJ * kPairsPerStep; index += kThreads) {
        const int token = index % TileJ;
        const int pair = index / TileJ;
        const int64_t row = m0 + token;
        const int64_t col = k0 + pair * 32;
        auto * dst = reinterpret_cast<uint4 *>(tile_b + fragment_offset<true, kPairsPerStep>(
            token / kFragRows, pair, token % kFragRows, 0));
        if (MaskRows && row >= rows) {
            dst[0] = make_uint4(0, 0, 0, 0);
            dst[kPairBytes / (2 * sizeof(uint4))] = make_uint4(0, 0, 0, 0);
            scale_b[pair * TileJ + token] = make_float2(0.0f, 0.0f);
            continue;
        }
        const auto * input = reinterpret_cast<const uint4 *>(xs + row * n_in + col);
        dst[0] = input[0];
        dst[kPairBytes / (2 * sizeof(uint4))] = input[1];
        scale_b[pair * TileJ + token] = xds[row * (n_in / 32) + col / 32];
    }
}

// stage_direct_activations_tiled reads one 16-token x 32-K tiled Q8 tile per
// fragment group. The tile already keeps the two 16-byte WMMA halves adjacent
// per token and the 16 token scales in the trailing 64 bytes, so each staging
// slot is filled with two direct 16-byte copies and one scale load.
template <bool MaskRows, int TileJ = kDirectTileJ>
__device__ __forceinline__ void stage_direct_activations_tiled(
    int8_t * tile_b, float2 * scale_b, const uint8_t * xs_tiled,
    int64_t n_in, int64_t m0, int64_t k0, int64_t rows) {
    const int64_t num_blocks = n_in / 32;
    for (int index = threadIdx.x; index < TileJ * kPairsPerStep; index += kThreads) {
        const int token = index % TileJ;
        const int pair = index / TileJ;
        const int64_t row = m0 + token;
        auto * dst = reinterpret_cast<uint4 *>(tile_b + fragment_offset<true, kPairsPerStep>(
            token / kFragRows, pair, token % kFragRows, 0));
        if (MaskRows && row >= rows) {
            dst[0] = make_uint4(0, 0, 0, 0);
            dst[kPairBytes / (2 * sizeof(uint4))] = make_uint4(0, 0, 0, 0);
            scale_b[pair * TileJ + token] = make_float2(0.0f, 0.0f);
            continue;
        }
        const int64_t tile_index = (row / YUUKA_Q8_TILED_TOKENS) * num_blocks +
                                   (k0 / 32 + pair);
        const int64_t token_in_tile = row % YUUKA_Q8_TILED_TOKENS;
        const uint8_t * tile = xs_tiled + tile_index * YUUKA_Q8_TILED_BYTES;
        dst[0] = *reinterpret_cast<const uint4 *>(tile + token_in_tile * 16);
        dst[kPairBytes / (2 * sizeof(uint4))] =
            *reinterpret_cast<const uint4 *>(tile + 256 + token_in_tile * 16);
        const float d = *reinterpret_cast<const float *>(
            tile + YUUKA_Q8_TILED_SCALE_OFFSET + token_in_tile * sizeof(float));
        // Q8_0 weights have no minimum term, so the odd scale sum stays zero.
        scale_b[pair * TileJ + token] = make_float2(d, 0.0f);
    }
}

// quantize_q8_1_kernel writes Q8_1 activations: one warp per 128 contiguous
// values, four values per lane. Each 32-value block keeps its amax-derived FP32
// scale and the scaled integer sum, which is what the Q4_K/Q5_K minimum term
// needs. n is a multiple of 128, so a warp never crosses a row.
template <bool SwiGLU, bool TiledOut = false>
__global__ void quantize_q8_1_kernel(int8_t * qs, float2 * ds, const float * x,
                                     const float * up, int64_t n, int64_t warps) {
    const int64_t warp =
        static_cast<int64_t>(blockIdx.x) * kWarps + threadIdx.x / 32;
    if (warp >= warps) {
        return;
    }
    const int lane = threadIdx.x % 32;
    const int64_t warps_per_row = n / 128;
    const int64_t row = warp / warps_per_row;
    const int64_t col0 = (warp % warps_per_row) * 128 + lane * 4;
    const int64_t index = row * n + col0;
    float4 value = *reinterpret_cast<const float4 *>(x + index);
    if constexpr (SwiGLU) {
        const float4 u = *reinterpret_cast<const float4 *>(up + index);
        value.x = (value.x / (1.0f + expf(-value.x))) * u.x;
        value.y = (value.y / (1.0f + expf(-value.y))) * u.y;
        value.z = (value.z / (1.0f + expf(-value.z))) * u.z;
        value.w = (value.w / (1.0f + expf(-value.w))) * u.w;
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
    if constexpr (TiledOut) {
        store_q8_tiled_lane(qs, uint64_t(row), uint64_t(n), uint64_t(col0), lane,
                            packed, d);
    } else {
        *reinterpret_cast<int32_t *>(qs + index) = packed;
        float sum = static_cast<float>(q0 + q1 + q2 + q3);
        #pragma unroll
        for (int offset = 1; offset < 8; offset <<= 1) {
            sum += __shfl_xor_sync(0xffffffffffffffffull, sum, offset);
        }
        if ((lane & 7) == 0) {
            ds[row * (n / 32) + col0 / 32] = make_float2(d, d * sum);
        }
    }
}

constexpr unsigned kChannelGroup = 8;

// Eight waves cover 64 channels by 128 tokens in the generic layout or 128
// channels by 64 tokens in the direct layout. Each wave computes one 16-channel
// weight fragment against four 16-token fragments. The int32
// accumulator mapping was measured on gfx1151 against the CPU product:
// lane l element e holds output row 2*e + l/16 of column l%16 inside the
// 16x16 tile. Consequently one activation scale per lane (its column) and eight
// weight scales per lane (its rows) are applied per block.
template <uint32_t DType, bool Direct = false, bool FixedShape = Direct,
          bool MaskRows = false, bool Swizzle = false, bool PackedW = false,
          int TileJ = kDirectTileJ, bool TiledAct = false>
__global__ void gemm_mmq_kernel(float * out, const int8_t * xs, const float2 * xds,
                                const uint8_t * w, int64_t n_in, int64_t n_out,
                                int64_t rows, uint64_t row_bytes) {
#if defined(__gfx1151__)
    constexpr bool kUseDirect = Direct;
#else
    constexpr bool kUseDirect = false;
#endif
    static_assert(!kUseDirect || kTileJ % TileJ == 0, "token tile must divide the direct band");
    static_assert(!(kUseDirect && FixedShape) || TileJ == kDirectTileJ,
                  "the fixed shape keeps the measured 64-token tile");
    static_assert(!(kUseDirect && Swizzle) || TileJ == kDirectTileJ,
                  "the swizzled schedule keeps the measured 64-token tile");
    static_assert(!TiledAct || (Direct && DType == YUUKA_DTYPE_Q8_0),
                  "tiled Q8 activations serve the direct Q8_0 tile only");
    constexpr int kTFrag = kUseDirect ? TileJ / 16 : 4;
    constexpr int kTilesPerY = kUseDirect ? kTileJ / TileJ : 1;
    if constexpr (kUseDirect && FixedShape) {
        n_in = kDirectInput;
        n_out = kDirectOutput;
        rows = kDirectRows;
        row_bytes = kDirectWeightStride;
    }
    extern __shared__ __align__(16) unsigned char smem[];
    int8_t * tile_a = reinterpret_cast<int8_t *>(smem);
    int8_t * tile_b = tile_a + (kUseDirect ? kDirectABytes : kABytes);
    float * scale_a = reinterpret_cast<float *>(smem + kAScaleOffset);
    float2 * scale_b = reinterpret_cast<float2 *>(
        smem + (kUseDirect ? kDirectBScaleOffset : kBScaleOffset));

    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int row_base = (kUseDirect ? warp : (warp & 3)) * 16;
    const int col_base = kUseDirect ? 0 : (warp / 4) * 64;

    const unsigned direct_blocks_i = FixedShape ? kDirectBlocksI : gridDim.x / kTilesPerY;
    int64_t n0;
    int64_t m0;
    if constexpr (kUseDirect && Swizzle) {
        // Revisit each group of eight channel tiles over all token tiles
        // before the next group. The host selects shapes with full groups.
        const unsigned id = blockIdx.y * gridDim.x + blockIdx.x;
        const unsigned token_tiles = kTilesPerY * gridDim.y;
        const unsigned band = id / kChannelGroup;
        const unsigned channel = (band / token_tiles) * kChannelGroup + id % kChannelGroup;
        n0 = static_cast<int64_t>(channel) * kDirectTileI;
        m0 = static_cast<int64_t>(band % token_tiles) * TileJ;
    } else {
        n0 = kUseDirect ? static_cast<int64_t>(blockIdx.x % direct_blocks_i) * kDirectTileI
                        : static_cast<int64_t>(blockIdx.x) * kTileI;
        m0 = static_cast<int64_t>(blockIdx.y) * kTileJ
             + (kUseDirect ? (blockIdx.x / direct_blocks_i) * TileJ : 0);
    }
    if (kUseDirect && MaskRows && m0 >= rows) {
        return;
    }

    // Q6_K carries one scale per 16 values and Q4_K/Q5_K one per 32 values, so
    // the slice group that shares a scale differs by dtype.
    constexpr bool kScalePer16 = (DType == YUUKA_DTYPE_Q6_K);
    constexpr bool kHasMinimum = DType == YUUKA_DTYPE_Q4_K || DType == YUUKA_DTYPE_Q5_K;
    constexpr int kSlicesPerScale = kScalePer16 ? 1 : 2;

    // One A row group and four B token groups. For direct WMMA, lanes
    // separated by 16 read the same complete slice without a lane exchange.
    const int operand_lane = kUseDirect ? lane % kFragRows : lane;
    const int a_base = row_base / kFragRows * kPairsPerStep * kPairBytes
                       + operand_lane * kLaneBytes;
    int b_base[kTFrag];
    #pragma unroll
    for (int t = 0; t < kTFrag; ++t) {
        const int group = col_base / kFragRows + t;
        b_base[t] = group * kPairsPerStep * kPairBytes + operand_lane * kLaneBytes;
    }

    float sum[kTFrag][8];
    #pragma unroll
    for (int t = 0; t < kTFrag; ++t) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            sum[t][e] = 0.0f;
        }
    }

    rocwmma::fragment<rocwmma::accumulator, 16, 16, 16, int32_t> c[kTFrag];

    __shared__ uint4 iq4_lookup;
    if constexpr (DType == YUUKA_DTYPE_IQ4_NL || DType == YUUKA_DTYPE_IQ4_XS) {
        if (threadIdx.x == 0) {
            iq4_lookup = make_uint4(0xbfad9881u, 0xf6eaddcfu, 0x26190d01u, 0x71594535u);
        }
        __syncthreads();
    }

    // A 128-value K step keeps the staged operands at 30 KiB, so two blocks
    // stay resident per CU: the staging stalls of one block are covered by the
    // MMAs of the other instead of idling the CU at a barrier.
    const int64_t steps = n_in / kStepK;
    for (int64_t step = 0; step < steps; ++step) {
        const int64_t k0 = step * kStepK;
        if constexpr (kUseDirect) {
            if constexpr (PackedW) {
                static_assert(DType == YUUKA_DTYPE_Q6_K,
                              "only Q6_K has a packed tile layout");
                stage_packed_q6_weights(tile_a, scale_a, w, n_in, n0, k0);
            } else if constexpr (DType == YUUKA_DTYPE_Q8_0) {
                stage_direct_q8_0_weights(tile_a, scale_a, w, row_bytes, n0, k0);
            } else if constexpr (kScalePer16) {
                stage_direct_q6_weights(tile_a, scale_a, w, row_bytes, n0, k0);
            } else if constexpr (DType == YUUKA_DTYPE_IQ4_NL ||
                                 DType == YUUKA_DTYPE_IQ4_XS) {
                stage_direct_iq4_weights<DType>(
                    tile_a, scale_a, w, row_bytes, n0, k0,
                    reinterpret_cast<const uint8_t *>(&iq4_lookup));
            } else {
                stage_direct_weights<DType>(tile_a, scale_a, w, row_bytes, n0, k0);
            }
            if constexpr (TiledAct) {
                stage_direct_activations_tiled<MaskRows, TileJ>(
                    tile_b, scale_b, reinterpret_cast<const uint8_t *>(xs),
                    n_in, m0, k0, rows);
            } else {
                stage_direct_activations<MaskRows, TileJ>(tile_b, scale_b, xs, xds, n_in, m0, k0, rows);
            }
        } else {
            if constexpr (DType == YUUKA_DTYPE_IQ4_NL || DType == YUUKA_DTYPE_IQ4_XS) {
                stage_iq4_weights<DType>(tile_a, scale_a, w, row_bytes, n0, n_out, k0,
                                         reinterpret_cast<const uint8_t *>(&iq4_lookup));
            } else {
                stage_weights<DType, kTileI, kStepK, kThreads>(tile_a, scale_a, w,
                                                              row_bytes, n0, n_out, k0);
            }
            stage_activations(tile_b, scale_b, xs, xds, m0, rows, n_in, k0);
        }
        __syncthreads();
        #pragma unroll
        for (int pair = 0; pair < kPairsPerStep; ++pair) {
#if defined(__gfx1151__)
            if constexpr (kUseDirect) {
                static_assert(DType == YUUKA_DTYPE_Q4_K || DType == YUUKA_DTYPE_Q5_K ||
                              DType == YUUKA_DTYPE_Q6_K || DType == YUUKA_DTYPE_Q8_0 ||
                              DType == YUUKA_DTYPE_IQ4_NL ||
                              DType == YUUKA_DTYPE_IQ4_XS);
                using Operand = int32_t __attribute__((ext_vector_type(4)));
                using Accum = int32_t __attribute__((ext_vector_type(8)));
                const int slice_offset = pair * kPairBytes;
                const Operand a0 = *reinterpret_cast<const Operand *>(
                    tile_a + a_base + slice_offset);
                const Operand a1 = *reinterpret_cast<const Operand *>(
                    tile_a + a_base + slice_offset + kPairBytes / 2);
                float wd[8];
                float wm[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row = row_base + 2 * e + (lane >> 4);
                    wd[e] = scale_a[(2 * pair) * kDirectTileI + row];
                }
                // The odd scale slot carries the Q4_K/Q5_K minimum or the
                // Q6_K second 16-value scale. Q8_0 and the IQ4 codebooks have
                // neither, so the epilogue skips the load and the extra FMA.
                constexpr bool kSingleScale = !kHasMinimum && !kScalePer16;
                if constexpr (!kSingleScale) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int row = row_base + 2 * e + (lane >> 4);
                        wm[e] = scale_a[(2 * pair + 1) * kDirectTileI + row];
                    }
                }
                #pragma unroll
                for (int t = 0; t < kTFrag; ++t) {
                    const auto * b = reinterpret_cast<const Operand *>(
                        tile_b + b_base[t] + slice_offset);
                    Accum accum = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, a0, true, b[0], Accum{}, true);
                    const float2 dsb =
                        scale_b[pair * TileJ + col_base + t * 16 + (lane & 15)];
                    if constexpr (kScalePer16) {
                        const Accum high = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                            true, a1, true, b[kPairBytes / (2 * sizeof(Operand))], Accum{}, true);
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const float low = fmaf(wd[e] * dsb.x, static_cast<float>(accum[e]), sum[t][e]);
                            sum[t][e] = fmaf(wm[e] * dsb.x, static_cast<float>(high[e]), low);
                        }
                    } else if constexpr (kSingleScale) {
                        accum = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                            true, a1, true, b[kPairBytes / (2 * sizeof(Operand))], accum, true);
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            sum[t][e] = fmaf(wd[e] * dsb.x, static_cast<float>(accum[e]), sum[t][e]);
                        }
                    } else {
                        accum = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                            true, a1, true, b[kPairBytes / (2 * sizeof(Operand))], accum, true);
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            sum[t][e] = fmaf(wd[e] * dsb.x, static_cast<float>(accum[e]),
                                             fmaf(wm[e], dsb.y, sum[t][e]));
                        }
                    }
                }
                continue;
            }
#endif
            // One 128-bit load per operand fragment pair: .xy carries the 16
            // values of the first slice, .zw the second.
            const int4 av =
                *reinterpret_cast<const int4 *>(tile_a + a_base + pair * kPairBytes);
            int4 bv[kTFrag];
            #pragma unroll
            for (int t = 0; t < kTFrag; ++t) {
                bv[t] = *reinterpret_cast<const int4 *>(tile_b + b_base[t] +
                                                        pair * kPairBytes);
            }
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int slice = 2 * pair + s;
                if (slice % kSlicesPerScale == 0) {
                    #pragma unroll
                    for (int t = 0; t < kTFrag; ++t) {
                        rocwmma::fill_fragment(c[t], 0);
                    }
                }
                rocwmma::fragment<rocwmma::matrix_a, 16, 16, 16, int8_t,
                                  rocwmma::row_major> a;
                set_fragment(a, s == 0 ? av.x : av.z, s == 0 ? av.y : av.w);
                #pragma unroll
                for (int t = 0; t < kTFrag; ++t) {
                    rocwmma::fragment<rocwmma::matrix_b, 16, 16, 16, int8_t,
                                      rocwmma::col_major> b;
                    set_fragment(b, s == 0 ? bv[t].x : bv[t].z,
                                 s == 0 ? bv[t].y : bv[t].w);
                    rocwmma::mma_sync(c[t], a, b, c[t]);
                }
                if ((slice + 1) % kSlicesPerScale != 0) {
                    continue;
                }
                // The weight scales belong to this lane's eight rows, so they
                // are loaded once per scale block and reused by all four
                // accumulator tiles. Q4_K/Q5_K additionally carry a per-row
                // minimum that the activation block sum multiplies; Q6_K has
                // no minimum.
                const int block = slice / kSlicesPerScale;
                const int b32 = kScalePer16 ? (block >> 1) : block;
                const int scale_row = kUseDirect ? pair : b32;
                const int scale_stride = kUseDirect ? TileJ : kTileJ;
                const int slot0 = kScalePer16 ? block : 2 * block;
                float wd[8];
                float wm[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row = row_base + 2 * e + (lane >> 4);
                    wd[e] = scale_a[slot0 * kTileI + row];
                    if constexpr (kHasMinimum) {
                        wm[e] = scale_a[(slot0 + 1) * kTileI + row];
                    }
                }
                #pragma unroll
                for (int t = 0; t < kTFrag; ++t) {
                    const float2 dsb =
                        scale_b[scale_row * scale_stride + col_base + t * 16 + (lane & 15)];
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if constexpr (kHasMinimum) {
                            sum[t][e] = fmaf(wd[e] * dsb.x, static_cast<float>(c[t].x[e]),
                                             fmaf(wm[e], dsb.y, sum[t][e]));
                        } else {
                            sum[t][e] = fmaf(wd[e] * dsb.x, static_cast<float>(c[t].x[e]),
                                             sum[t][e]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    // Write the accumulators straight to global memory. For a fixed fragment
    // the warp's 16 low lanes cover 16 consecutive tokens of one output
    // channel, so each store instruction still covers two 64-byte runs; a
    // shared-memory transpose would cost 33 KiB of the LDS budget that keeps
    // two blocks resident per CU.
    #pragma unroll
    for (int t = 0; t < kTFrag; ++t) {
        const int64_t gm = m0 + col_base + t * 16 + (lane & 15);
        if ((!kUseDirect || MaskRows) && gm >= rows) {
            continue;
        }
        float * dst = out + gm * n_out;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int64_t gn = n0 + row_base + 2 * e + (lane >> 4);
            if (kUseDirect || gn < n_out) {
                dst[gn] = sum[t][e];
            }
        }
    }
}

template <uint32_t DType, bool Direct = false, bool FixedShape = Direct,
          bool MaskRows = false, bool Swizzle = false, bool PackedW = false,
          int TileJ = kDirectTileJ, bool TiledAct = false>
void launch_mmq_tile(float * out, const int8_t * xs, const float2 * xds,
                     const uint8_t * w, int64_t n_in, int64_t n_out, int64_t rows,
                     uint64_t row_bytes, hipStream_t stream) {
    static const hipError_t attribute = hipFuncSetAttribute(
        reinterpret_cast<const void *>(
            &gemm_mmq_kernel<DType, Direct, FixedShape, MaskRows, Swizzle, PackedW, TileJ, TiledAct>),
        hipFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes);
    // A rejected attribute makes the launch below fail with a clear device
    // error through the caller's hipGetLastError check; nothing runs silently.
    (void)attribute;
    const unsigned channel_blocks = static_cast<unsigned>((n_out + kTileI - 1) / kTileI);
    // The direct layout keeps the physical y band at 128 tokens and packs
    // kTileJ/TileJ token tiles into x after the 128-channel blocks.
    const unsigned blocks_i = channel_blocks / 2;
    const unsigned x_blocks = Direct ? blocks_i * (kTileJ / TileJ) : channel_blocks;
    const dim3 grid(x_blocks, static_cast<unsigned>((rows + kTileJ - 1) / kTileJ));
    gemm_mmq_kernel<DType, Direct, FixedShape, MaskRows, Swizzle, PackedW, TileJ, TiledAct>
        <<<grid, kThreads, kSharedBytes, stream>>>(
            out, xs, xds, w, n_in, n_out, rows, row_bytes);
}

template <uint32_t DType, bool MaskRows, bool PackedW, int TileJ>
void launch_direct_mmq_tile_mode(float * out, const int8_t * xs, const float2 * xds,
                                 const uint8_t * w, int64_t n_in, int64_t n_out, int64_t rows,
                                 uint64_t row_bytes, bool swizzle, hipStream_t stream) {
    if (swizzle) {
        launch_mmq_tile<DType, true, false, MaskRows, true, PackedW, TileJ>(
            out, xs, xds, w, n_in, n_out, rows, row_bytes, stream);
    } else {
        launch_mmq_tile<DType, true, false, MaskRows, false, PackedW, TileJ>(
            out, xs, xds, w, n_in, n_out, rows, row_bytes, stream);
    }
}

template <uint32_t DType, bool PackedW = false>
void launch_direct_mmq(float * out, const int8_t * xs, const float2 * xds,
                       const uint8_t * w, int64_t n_in, int64_t n_out, int64_t rows,
                       uint64_t row_bytes, int tile_j, bool swizzle, hipStream_t stream) {
    // swizzle is resolved by the Go planner and passed explicitly by the bridge;
    // this launcher only dispatches on the explicit parameter.
    if constexpr (DType == YUUKA_DTYPE_Q8_0) {
        if (tile_j == 32) {
            // Q8_0 direct is never swizzled; keep only non-swizzle instantiations.
            if (rows % 32 != 0) {
                launch_mmq_tile<DType, true, false, true, false, PackedW, 32>(
                    out, xs, xds, w, n_in, n_out, rows, row_bytes, stream);
            } else {
                launch_mmq_tile<DType, true, false, false, false, PackedW, 32>(
                    out, xs, xds, w, n_in, n_out, rows, row_bytes, stream);
            }
            return;
        }
    }
    if (rows % kTileJ != 0) {
        launch_direct_mmq_tile_mode<DType, true, PackedW, kDirectTileJ>(
            out, xs, xds, w, n_in, n_out, rows, row_bytes, swizzle, stream);
    } else {
        launch_direct_mmq_tile_mode<DType, false, PackedW, kDirectTileJ>(
            out, xs, xds, w, n_in, n_out, rows, row_bytes, swizzle, stream);
    }
}

// launch_direct_q8_tiled feeds the existing Q8_0 direct tile from the tiled Q8
// layout. The per-output K accumulation order and scale application are
// unchanged, so the FP32 result is bit-identical to the row-major Q8_1 form.
void launch_direct_q8_tiled(float * out, const uint8_t * xt, const uint8_t * w,
                            int64_t n_in, int64_t n_out, int64_t rows,
                            uint64_t row_bytes, int tile_j, hipStream_t stream) {
    if (tile_j == 32) {
        if (rows % 32 != 0) {
            launch_mmq_tile<YUUKA_DTYPE_Q8_0, true, false, true, false, false, 32, true>(
                out, reinterpret_cast<const int8_t *>(xt), nullptr, w,
                n_in, n_out, rows, row_bytes, stream);
        } else {
            launch_mmq_tile<YUUKA_DTYPE_Q8_0, true, false, false, false, false, 32, true>(
                out, reinterpret_cast<const int8_t *>(xt), nullptr, w,
                n_in, n_out, rows, row_bytes, stream);
        }
        return;
    }
    if (rows % 64 != 0) {
        launch_mmq_tile<YUUKA_DTYPE_Q8_0, true, false, true, false, false, 64, true>(
            out, reinterpret_cast<const int8_t *>(xt), nullptr, w,
            n_in, n_out, rows, row_bytes, stream);
    } else {
        launch_mmq_tile<YUUKA_DTYPE_Q8_0, true, false, false, false, false, 64, true>(
            out, reinterpret_cast<const int8_t *>(xt), nullptr, w,
            n_in, n_out, rows, row_bytes, stream);
    }
}


// ---------------------------------------------------------------------------
// W8A8 blocked Q8_0 GEMM with tiled Q8 activations.
//
// The activation operand is the 576-byte tiled layout shared with ABI 41:
// one tile per 16 tokens by 32 K values, holding two 256-byte WMMA-fragment
// halves followed by 16 FP32 token scales. A 256-thread CTA (eight wave32
// waves) computes a BM x BN output tile from BK K blocks per LDS stage. The
// next stage is fetched into registers while the current stage's WMMA work
// runs, the weight scales use a swizzled slot order for conflict-free
// vector loads, and the epilogue transposes 16x32 result tiles through LDS
// so every global store covers a contiguous 128-byte line (or 64 bytes for
// the F16 hyper-connection output). The FP32 result is bit-identical to the
// direct Q8_0 MMQ tile: both apply the same ascending K-block FMAs with the
// same exact int32 WMMA partial sums and FP32 scale expression.
constexpr int kW8Threads = 256;
constexpr int kW8Warps = kW8Threads / 32;
using W8Vec4 = int32_t __attribute__((ext_vector_type(4)));
constexpr int kW8RasterTokens = 4096;
constexpr int kW8OutStride = 36;
constexpr int kW8TailMaxK = 10240;
[[maybe_unused]] constexpr int kW8TailMaxSteps = kW8TailMaxK / 32 / 32;

[[maybe_unused]] __device__ __forceinline__ int w8a8_scale_slot(int row_in_frag) {
    return ((row_in_frag & 1) * 8) + (row_in_frag >> 1);
}

// w8a8_grouped_tile maps a linear block id to the grouped 2D raster order:
// token tiles are grouped in windows of kRasterTokens / BN tiles, and each
// group sweeps all row tiles before the next token window. The mapping is a
// bijection of (blockIdx.x, blockIdx.y) so every output tile has one owner.
template <int BN>
__device__ __forceinline__ void w8a8_grouped_tile(unsigned & row_tile,
                                                  unsigned & token_tile) {
    constexpr unsigned kGroupTiles = kW8RasterTokens / BN;
    const unsigned per_group = kGroupTiles * gridDim.y;
    const unsigned linear = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned group = linear / per_group;
    const unsigned first = group * kGroupTiles;
    const unsigned width = min(kGroupTiles, gridDim.x - first);
    const unsigned rem = linear - group * per_group;
    token_tile = first + (rem % width);
    row_tile = rem / width;
}

template <int BM, int BN, int BK, int WM, int WN, bool kSiluF16,
          bool kRowsFastest>
__global__ void w8a8_blocked_kernel(
    void * out_raw, const uint8_t * x_tiled, const uint8_t * w,
    int64_t n_in, int64_t n_out, int64_t rows, uint64_t row_bytes, float scale) {
#if defined(__gfx1151__)
    static_assert(WM * WN == kW8Warps, "eight wave32 waves own the CTA");
    static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0,
                  "wave grid must divide the output tile");
    static_assert(BN / 16 <= kW8Warps,
                  "one wave stages each token subtile");
    constexpr int kRowTiles = BM / 16;
    constexpr int kTokTiles = BN / 16;
    constexpr int kWaveRowTiles = kRowTiles / WM;
    constexpr int kWaveTokTiles = kTokTiles / WN;
    static_assert(kWaveRowTiles == 1 || kWaveRowTiles % 2 == 0,
                  "the epilogue transposes pairs of row tiles");
    constexpr int kPrefetch = (BM * BK + kW8Threads - 1) / kW8Threads;
    constexpr bool kPartialFetch = (kPrefetch * kW8Threads) != BM * BK;
    constexpr int kABytes = BK * kRowTiles * 32 * 16;
    constexpr int kDwBytes = BK * kRowTiles * 16 * 4;
    constexpr int kBBytes = BK * kTokTiles * 32 * 16;
    constexpr int kDxBytes = BK * kTokTiles * 16 * 4;
    constexpr int kLdsBytes = kABytes + kDwBytes + kBBytes + kDxBytes;
    constexpr int kScratchBytes = kW8Warps * 16 * kW8OutStride * 4;
    static_assert(kLdsBytes >= kScratchBytes,
                  "the epilogue reuses the full staging LDS");

    extern __shared__ __align__(16) unsigned char smem[];
    auto * s_a = reinterpret_cast<W8Vec4 (*)[kRowTiles][32]>(smem);
    auto * s_dw = reinterpret_cast<float (*)[kRowTiles][16]>(smem + kABytes);
    auto * s_b = reinterpret_cast<W8Vec4 (*)[kTokTiles][32]>(
        smem + kABytes + kDwBytes);
    auto * s_dx = reinterpret_cast<float (*)[kTokTiles][16]>(
        smem + kABytes + kDwBytes + kBBytes);

    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int sub_lane = lane & 15;
    const int half = lane >> 4;
    const int wave_row = warp / WN;
    const int wave_tok = warp % WN;

    unsigned row_tile = 0;
    unsigned token_tile = 0;
    if constexpr (kRowsFastest) {
        row_tile = blockIdx.x;
        token_tile = blockIdx.y;
    } else {
        w8a8_grouped_tile<BN>(row_tile, token_tile);
    }
    const int64_t r_block = static_cast<int64_t>(row_tile) * BM;
    const int64_t t_block = static_cast<int64_t>(token_tile) * BN;
    const int64_t num_blocks = n_in / 32;
    const int64_t tt_block = t_block / YUUKA_Q8_TILED_TOKENS;
    const int64_t num_act_tiles =
        (rows + YUUKA_Q8_TILED_TOKENS - 1) / YUUKA_Q8_TILED_TOKENS;

    float acc[kWaveRowTiles][kWaveTokTiles][8];
    #pragma unroll
    for (int i = 0; i < kWaveRowTiles; ++i) {
        #pragma unroll
        for (int j = 0; j < kWaveTokTiles; ++j) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                acc[i][j][e] = 0.0f;
            }
        }
    }

    // Weight fetch registers: each thread owns kPrefetch (row, K-block) units
    // per stage. The row pointers stay fixed across the K loop.
    const uint8_t * w_row[kPrefetch];
    float row_live[kPrefetch];
    int row_rr[kPrefetch];
    int row_kk[kPrefetch];
    #pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
        const int idx = p * kW8Threads + tid;
        const bool valid = !kPartialFetch || idx < BM * BK;
        const int rr = valid ? idx % BM : 0;
        const int kk = valid ? idx / BM : 0;
        row_rr[p] = rr;
        row_kk[p] = kk;
        const int64_t r = r_block + rr;
        const bool live = valid && r < n_out;
        row_live[p] = live ? 1.0f : 0.0f;
        const int64_t clamped = live ? r : (n_out > 0 ? n_out - 1 : 0);
        w_row[p] = w + static_cast<uint64_t>(clamped) * row_bytes;
    }

    W8Vec4 r_q0[kPrefetch];
    W8Vec4 r_q1[kPrefetch];
    float r_dw[kPrefetch];
    W8Vec4 r_b[BK];
    float r_dx[BK];
    const int b_tile = warp;
    const bool b_active = b_tile < kTokTiles;
    const int64_t wanted_tile = tt_block + b_tile;
    const bool b_live = b_active && wanted_tile < num_act_tiles;
    const uint8_t * b_base = b_live
        ? x_tiled + static_cast<uint64_t>(wanted_tile * num_blocks) *
                        YUUKA_Q8_TILED_BYTES
        : nullptr;

    const auto fetch_stage = [&](int kb0) {
        #pragma unroll
        for (int p = 0; p < kPrefetch; ++p) {
            if constexpr (kPartialFetch) {
                if (p * kW8Threads + tid >= BM * BK) {
                    continue;
                }
            }
            const int kb = kb0 + row_kk[p];
            if (row_live[p] == 0.0f) {
                r_q0[p] = W8Vec4{};
                r_q1[p] = W8Vec4{};
                r_dw[p] = 0.0f;
                continue;
            }
            const uint8_t * block = w_row[p] + static_cast<uint64_t>(kb) * 34;
            __builtin_memcpy(&r_q0[p], block + 2, sizeof(W8Vec4));
            __builtin_memcpy(&r_q1[p], block + 18, sizeof(W8Vec4));
            r_dw[p] = load_f16_device(block);
        }
        if (b_active) {
            #pragma unroll
            for (int i = 0; i < BK; ++i) {
                if (!b_live) {
                    r_b[i] = W8Vec4{};
                    r_dx[i] = 0.0f;
                    continue;
                }
                const uint8_t * tile =
                    b_base + static_cast<uint64_t>(kb0 + i) *
                                 YUUKA_Q8_TILED_BYTES;
                r_b[i] = *reinterpret_cast<const W8Vec4 *>(
                    tile + static_cast<uint64_t>(lane) * 16);
                const int64_t gm = t_block +
                    static_cast<int64_t>(b_tile) * YUUKA_Q8_TILED_TOKENS + lane;
                r_dx[i] = (lane < 16 && gm < rows)
                    ? *reinterpret_cast<const float *>(
                          tile + YUUKA_Q8_TILED_SCALE_OFFSET +
                          static_cast<uint64_t>(lane) * sizeof(float))
                    : 0.0f;
            }
        }
    };

    const auto commit_stage = [&]() {
        #pragma unroll
        for (int p = 0; p < kPrefetch; ++p) {
            if constexpr (kPartialFetch) {
                if (p * kW8Threads + tid >= BM * BK) {
                    continue;
                }
            }
            const int rr = row_rr[p];
            const int kk = row_kk[p];
            const int rs = rr / 16;
            const int rl = rr % 16;
            // Swizzled weight-scale slots put the eight scales a lane reads
            // for one half wave in two consecutive float4s.
            s_a[kk][rs][rl] = r_q0[p];
            s_a[kk][rs][16 + rl] = r_q1[p];
            s_dw[kk][rs][w8a8_scale_slot(rl)] = r_dw[p];
        }
        if (b_active) {
            #pragma unroll
            for (int i = 0; i < BK; ++i) {
                s_b[i][b_tile][lane] = r_b[i];
                if (lane < 16) {
                    s_dx[i][b_tile][lane] = r_dx[i];
                }
            }
        }
    };

    using Accum = int32_t __attribute__((ext_vector_type(8)));
    fetch_stage(0);
    for (int kb0 = 0; kb0 < static_cast<int>(num_blocks); kb0 += BK) {
        commit_stage();
        __syncthreads();
        if (kb0 + BK < static_cast<int>(num_blocks)) {
            fetch_stage(kb0 + BK);
        }
        #pragma unroll
        for (int kb = 0; kb < BK; ++kb) {
            W8Vec4 a0[kWaveRowTiles];
            W8Vec4 a1[kWaveRowTiles];
            float wd[kWaveRowTiles][8];
            #pragma unroll
            for (int i = 0; i < kWaveRowTiles; ++i) {
                const int rs = wave_row * kWaveRowTiles + i;
                a0[i] = s_a[kb][rs][sub_lane];
                a1[i] = s_a[kb][rs][16 + sub_lane];
                const float4 lo = *reinterpret_cast<const float4 *>(
                    &s_dw[kb][rs][half * 8]);
                const float4 hi = *reinterpret_cast<const float4 *>(
                    &s_dw[kb][rs][half * 8 + 4]);
                wd[i][0] = lo.x;
                wd[i][1] = lo.y;
                wd[i][2] = lo.z;
                wd[i][3] = lo.w;
                wd[i][4] = hi.x;
                wd[i][5] = hi.y;
                wd[i][6] = hi.z;
                wd[i][7] = hi.w;
            }
            #pragma unroll
            for (int j = 0; j < kWaveTokTiles; ++j) {
                const int ts = wave_tok * kWaveTokTiles + j;
                const W8Vec4 b0 = s_b[kb][ts][sub_lane];
                const W8Vec4 b1 = s_b[kb][ts][16 + sub_lane];
                const float dx = s_dx[kb][ts][sub_lane];
                #pragma unroll
                for (int i = 0; i < kWaveRowTiles; ++i) {
                    Accum c{};
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, a0[i], true, b0, c, true);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, a1[i], true, b1, c, true);
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        acc[i][j][e] = __fmaf_rn(
                            __fmul_rn(wd[i][e], dx),
                            static_cast<float>(c[e]), acc[i][j][e]);
                    }
                }
            }
#if defined(__clang_major__) && __clang_major__ >= 23
            // Keep the next K block's prefetched operands from being hoisted
            // above this block's WMMA sequence, which spills on gfx1151.
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
        __syncthreads();
    }

    // All warps have finished reading the operand stage; reuse the staging
    // LDS as a wave-private transpose scratch. Stride 36 floats keeps the
    // row writes and float4 row reads out of one bank group.
    __syncthreads();
    float * scratch = reinterpret_cast<float *>(smem) +
                      warp * 16 * kW8OutStride;
    if constexpr (kWaveRowTiles == 1) {
        #pragma unroll
        for (int j = 0; j < kWaveTokTiles; ++j) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                scratch[sub_lane * kW8OutStride + 2 * e + half] =
                    acc[0][j][e];
            }
            __syncwarp();
            const int64_t r0 = r_block +
                static_cast<int64_t>(wave_row * 16);
            const int64_t t0 = t_block +
                static_cast<int64_t>((wave_tok * kWaveTokTiles + j) * 16);
            const int tok_l = lane >> 1;
            const int row_l = (lane & 1) * 8;
            const int64_t tok = t0 + tok_l;
            if (tok < rows) {
                const float * src =
                    scratch + tok_l * kW8OutStride + row_l;
                if (r0 + 16 <= n_out) {
                    if constexpr (kSiluF16) {
                        auto * dst = static_cast<__half *>(out_raw) +
                            tok * n_out + r0 + row_l;
                        const float4 v0 =
                            *reinterpret_cast<const float4 *>(src);
                        const float4 v1 =
                            *reinterpret_cast<const float4 *>(src + 4);
                        const __half2 h0 = __floats2half2_rn(
                            hc_scaled_silu(v0.x, scale),
                            hc_scaled_silu(v0.y, scale));
                        const __half2 h1 = __floats2half2_rn(
                            hc_scaled_silu(v0.z, scale),
                            hc_scaled_silu(v0.w, scale));
                        const __half2 h2 = __floats2half2_rn(
                            hc_scaled_silu(v1.x, scale),
                            hc_scaled_silu(v1.y, scale));
                        const __half2 h3 = __floats2half2_rn(
                            hc_scaled_silu(v1.z, scale),
                            hc_scaled_silu(v1.w, scale));
                        *reinterpret_cast<uint4 *>(dst) =
                            make_uint4(__builtin_bit_cast(uint32_t, h0),
                                       __builtin_bit_cast(uint32_t, h1),
                                       __builtin_bit_cast(uint32_t, h2),
                                       __builtin_bit_cast(uint32_t, h3));
                    } else {
                        auto * dst = static_cast<float *>(out_raw) +
                            tok * n_out + r0 + row_l;
                        reinterpret_cast<float4 *>(dst)[0] =
                            reinterpret_cast<const float4 *>(src)[0];
                        reinterpret_cast<float4 *>(dst)[1] =
                            reinterpret_cast<const float4 *>(src)[1];
                    }
                } else {
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const int64_t r = r0 + row_l + q;
                        if (r < n_out) {
                            const float value = src[q];
                            if constexpr (kSiluF16) {
                                static_cast<__half *>(out_raw)[tok * n_out + r] =
                                    __float2half_rn(hc_scaled_silu(value, scale));
                            } else {
                                static_cast<float *>(out_raw)[tok * n_out + r] =
                                    value;
                            }
                        }
                    }
                }
            }
            __syncwarp();
        }
    } else {
    #pragma unroll
    for (int i = 0; i < kWaveRowTiles; i += 2) {
        #pragma unroll
        for (int j = 0; j < kWaveTokTiles; ++j) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                scratch[sub_lane * kW8OutStride + 2 * e + half] =
                    acc[i][j][e];
                scratch[sub_lane * kW8OutStride + 16 + 2 * e + half] =
                    acc[i + 1][j][e];
            }
            __syncwarp();
            const int64_t r0 = r_block +
                static_cast<int64_t>((wave_row * kWaveRowTiles + i) * 16);
            const int64_t t0 = t_block +
                static_cast<int64_t>((wave_tok * kWaveTokTiles + j) * 16);
            const int tok_l = lane >> 1;
            const int row_l = (lane & 1) * 16;
            const int64_t tok = t0 + tok_l;
            if (tok < rows) {
                const float * src =
                    scratch + tok_l * kW8OutStride + row_l;
                if (r0 + 32 <= n_out) {
                    if constexpr (kSiluF16) {
                        auto * dst = static_cast<__half *>(out_raw) +
                            tok * n_out + r0 + row_l;
                        #pragma unroll
                        for (int blk = 0; blk < 2; ++blk) {
                            const float4 v0 =
                                *reinterpret_cast<const float4 *>(src + blk * 8);
                            const float4 v1 =
                                *reinterpret_cast<const float4 *>(src + blk * 8 + 4);
                            const __half2 h0 = __floats2half2_rn(
                                hc_scaled_silu(v0.x, scale),
                                hc_scaled_silu(v0.y, scale));
                            const __half2 h1 = __floats2half2_rn(
                                hc_scaled_silu(v0.z, scale),
                                hc_scaled_silu(v0.w, scale));
                            const __half2 h2 = __floats2half2_rn(
                                hc_scaled_silu(v1.x, scale),
                                hc_scaled_silu(v1.y, scale));
                            const __half2 h3 = __floats2half2_rn(
                                hc_scaled_silu(v1.z, scale),
                                hc_scaled_silu(v1.w, scale));
                            *reinterpret_cast<uint4 *>(dst + blk * 8) =
                                make_uint4(__builtin_bit_cast(uint32_t, h0),
                                           __builtin_bit_cast(uint32_t, h1),
                                           __builtin_bit_cast(uint32_t, h2),
                                           __builtin_bit_cast(uint32_t, h3));
                        }
                    } else {
                        auto * dst = static_cast<float *>(out_raw) +
                            tok * n_out + r0 + row_l;
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            reinterpret_cast<float4 *>(dst)[q] =
                                reinterpret_cast<const float4 *>(src)[q];
                        }
                    }
                } else {
                    #pragma unroll
                    for (int q = 0; q < 16; ++q) {
                        const int64_t r = r0 + row_l + q;
                        if (r < n_out) {
                            const float value = src[q];
                            if constexpr (kSiluF16) {
                                static_cast<__half *>(out_raw)[tok * n_out + r] =
                                    __float2half_rn(hc_scaled_silu(value, scale));
                            } else {
                                static_cast<float *>(out_raw)[tok * n_out + r] =
                                    value;
                            }
                        }
                    }
                }
            }
            __syncwarp();
        }
    }
    }
#else
    (void)out_raw; (void)x_tiled; (void)w; (void)n_in; (void)n_out;
    (void)rows; (void)row_bytes; (void)scale;
#endif
}

// Short-tail kernel for the tokens past the last full 128-token tile. Each
// wave owns one output row of one token, computes the exact int32 dot of every
// 32-value K block with dp4a, and replays the blocked kernel's ascending-block
// FMA order through lane reads so the tail output is bit-identical.
template <bool kSiluF16>
__launch_bounds__(256) __global__ void w8a8_tail_kernel(
    void * out_raw, const uint8_t * x_tiled, const uint8_t * w,
    int64_t first, int64_t rows, int64_t n_in, int64_t n_out,
    uint64_t row_bytes, float scale) {
#if defined(__gfx1151__)
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kW8Warps + warp;
    const int64_t tok = first + blockIdx.y;
    if (row >= n_out || tok >= rows) {
        return;
    }
    const int num_kb = static_cast<int>(n_in / 32);
    const uint64_t tl = static_cast<uint64_t>(tok) % YUUKA_Q8_TILED_TOKENS;
    const int64_t tt = tok / YUUKA_Q8_TILED_TOKENS;
    const uint8_t * w_row = w + static_cast<uint64_t>(row) * row_bytes;
    float prod[kW8TailMaxSteps];
    float value[kW8TailMaxSteps];
    #pragma unroll
    for (int s = 0; s < kW8TailMaxSteps; ++s) {
        const int kb = s * 32 + lane;
        float p = 0.0f;
        float v = 0.0f;
        if (kb < num_kb) {
            const uint8_t * block = w_row + static_cast<uint64_t>(kb) * 34;
            const uint8_t * tile = x_tiled +
                (static_cast<uint64_t>(tt) * static_cast<uint64_t>(num_kb) +
                 static_cast<uint64_t>(kb)) * YUUKA_Q8_TILED_BYTES;
            const int4 lo = *reinterpret_cast<const int4 *>(tile + tl * 16);
            const int4 hi = *reinterpret_cast<const int4 *>(tile + 256 + tl * 16);
            const int32_t xw[8] = {lo.x, lo.y, lo.z, lo.w,
                                   hi.x, hi.y, hi.z, hi.w};
            int c = 0;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int32_t ww = static_cast<int32_t>(
                    load_u32_pair(block + 2 + 4 * q));
                c = __builtin_amdgcn_sudot4(true, ww, true, xw[q], c, false);
            }
            const float dw = load_f16_device(block);
            const float dx = *reinterpret_cast<const float *>(
                tile + YUUKA_Q8_TILED_SCALE_OFFSET + tl * sizeof(float));
            p = __fmul_rn(dw, dx);
            v = static_cast<float>(c);
        }
        prod[s] = p;
        value[s] = v;
    }
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < kW8TailMaxSteps; ++s) {
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            if (s * 32 + l < num_kb) {
                const float p = __shfl_sync(0xffffffffffffffffull, prod[s], l);
                const float v = __shfl_sync(0xffffffffffffffffull, value[s], l);
                acc = __fmaf_rn(p, v, acc);
            }
        }
    }
    if (lane == 0) {
        if constexpr (kSiluF16) {
            static_cast<__half *>(out_raw)[tok * n_out + row] =
                __float2half_rn(hc_scaled_silu(acc, scale));
        } else {
            static_cast<float *>(out_raw)[tok * n_out + row] = acc;
        }
    }
#else
    (void)out_raw; (void)x_tiled; (void)w; (void)first; (void)rows;
    (void)n_in; (void)n_out; (void)row_bytes; (void)scale;
#endif
}

template <int BM, int BN, int BK, int WM, int WN, bool kSiluF16,
          bool kRowsFastest>
void launch_w8a8_blocked(void * out, const uint8_t * x_tiled, const uint8_t * w,
                         int64_t n_in, int64_t n_out, int64_t rows,
                         uint64_t row_bytes, float scale, hipStream_t stream) {
    constexpr int kRowTiles = BM / 16;
    constexpr int kTokTiles = BN / 16;
    constexpr int kLdsBytes = BK * (kRowTiles * 32 * 16 + kRowTiles * 16 * 4 +
                                    kTokTiles * 32 * 16 + kTokTiles * 16 * 4);
    static_assert(kLdsBytes >= kW8Warps * 16 * kW8OutStride * 4,
                  "epilogue scratch must fit the staging LDS");
    static const hipError_t attribute = hipFuncSetAttribute(
        reinterpret_cast<const void *>(
            &w8a8_blocked_kernel<BM, BN, BK, WM, WN, kSiluF16, kRowsFastest>),
        hipFuncAttributeMaxDynamicSharedMemorySize, kLdsBytes);
    (void)attribute;
    const unsigned row_blocks =
        static_cast<unsigned>((n_out + BM - 1) / BM);
    const unsigned token_blocks =
        static_cast<unsigned>((rows + BN - 1) / BN);
    const dim3 grid = kRowsFastest ? dim3(row_blocks, token_blocks)
                                   : dim3(token_blocks, row_blocks);
    w8a8_blocked_kernel<BM, BN, BK, WM, WN, kSiluF16, kRowsFastest>
        <<<grid, kW8Threads, kLdsBytes, stream>>>(
            out, x_tiled, w, n_in, n_out, rows, row_bytes, scale);
}

template <bool kSiluF16>
void launch_w8a8_tail(void * out, const uint8_t * x_tiled, const uint8_t * w,
                      int64_t first, int64_t rows, int64_t n_in, int64_t n_out,
                      uint64_t row_bytes, float scale, hipStream_t stream) {
    if (first >= rows) {
        return;
    }
    const dim3 grid(static_cast<unsigned>((n_out + kW8Warps - 1) / kW8Warps),
                    static_cast<unsigned>(rows - first));
    w8a8_tail_kernel<kSiluF16><<<grid, kW8Threads, 0, stream>>>(
        out, x_tiled, w, first, rows, n_in, n_out, row_bytes, scale);
}

template <bool kSiluF16>
void launch_w8a8_q8(void * out, const uint8_t * x_tiled, const uint8_t * w,
                    int64_t n_in, int64_t n_out, int64_t batch, float scale,
                    hipStream_t stream) {
    const uint64_t row_bytes = static_cast<uint64_t>((n_in / 32) * 34);
    const int64_t tail = batch % 128;
    const bool split_tail = batch > 128 && tail != 0 && tail <= 16 &&
                            n_in <= kW8TailMaxK;
    const int64_t main_rows = split_tail ? batch - tail : batch;
    if constexpr (kSiluF16) {
        if (main_rows <= 1024 && n_in % 256 == 0) {
            launch_w8a8_blocked<32, 128, 8, 1, 8, true, true>(
                out, x_tiled, w, n_in, n_out, main_rows, row_bytes, scale, stream);
        } else {
            launch_w8a8_blocked<64, 128, 4, 2, 4, true, false>(
                out, x_tiled, w, n_in, n_out, main_rows, row_bytes, scale, stream);
        }
    } else {
        if (main_rows >= 96) {
            if (n_out <= 512) {
                launch_w8a8_blocked<64, 128, 4, 2, 4, false, false>(
                    out, x_tiled, w, n_in, n_out, main_rows, row_bytes, scale, stream);
            } else {
                launch_w8a8_blocked<128, 128, 2, 4, 2, false, false>(
                    out, x_tiled, w, n_in, n_out, main_rows, row_bytes, scale, stream);
            }
        } else {
            launch_w8a8_blocked<128, 64, 4, 4, 2, false, false>(
                out, x_tiled, w, n_in, n_out, main_rows, row_bytes, scale, stream);
        }
    }
    if (split_tail) {
        launch_w8a8_tail<kSiluF16>(out, x_tiled, w, main_rows, batch, n_in,
                                   n_out, row_bytes, scale, stream);
    }
}

// Fused Q8_0 gate/up pair with SwiGLU and tiled Q8 output. Four waves own
// 64 gate channels and four waves own the corresponding 64 up channels for a
// 64-token tile, so the activation stage is shared and each warp keeps one
// accumulator set. The K loop and scale expression match the split direct
// Q8_0 projections bit for bit. After the K loop the gate warps publish their
// results in LDS, the up warps compute SiLU(gate)*up in place, and the block
// quantizes each 32-channel block into the tiled Q8 layout the down MMQ reads.
constexpr int kPairTileI = 64;
constexpr int kPairTileJ = 64;
constexpr int kPairRowGroups = kPairTileI / kFragRows;  // 4
constexpr int kPairTokGroups = kPairTileJ / kFragRows;  // 4
constexpr int kPairTileBytes = kPairRowGroups * kPairsPerStep * kPairBytes;
constexpr int kPairActBytes = kPairTokGroups * kPairsPerStep * kPairBytes;
constexpr int kPairScaleFloats = (2 * kPairsPerStep) * kPairTileI;
constexpr int kPairActScales = kPairsPerStep * kPairTileJ;
constexpr int kPairSharedBytes = 2 * kPairTileBytes + kPairActBytes +
                                 2 * kPairScaleFloats * sizeof(float) +
                                 kPairActScales * sizeof(float2);
static_assert(kPairSharedBytes == kSharedBytes,
              "paired SwiGLU staging must keep the two-block LDS budget");
[[maybe_unused]] constexpr int kPairScratchStride = 68;  // 64 channels plus 4 padding floats

template <bool MaskRows>
__global__ void gemm_swiglu_q8_tiled_kernel(
    int8_t * out_tiled, const int8_t * xs, const float2 * xds,
    const uint8_t * gate_w, const uint8_t * up_w, int64_t n_in, int64_t n_out,
    int64_t rows, uint64_t row_bytes) {
#if defined(__gfx1151__)
    extern __shared__ __align__(16) unsigned char smem[];
    int8_t * gate_tile = reinterpret_cast<int8_t *>(smem);
    int8_t * up_tile = gate_tile + kPairTileBytes;
    int8_t * act_tile = up_tile + kPairTileBytes;
    float * gate_scale = reinterpret_cast<float *>(smem + 2 * kPairTileBytes + kPairActBytes);
    float * up_scale = gate_scale + kPairScaleFloats;
    float2 * act_scale = reinterpret_cast<float2 *>(
        smem + 2 * kPairTileBytes + kPairActBytes +
        2 * kPairScaleFloats * sizeof(float));

    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const bool up_warp = warp >= kPairRowGroups;
    const int row_group = warp % kPairRowGroups;
    const int row_base = row_group * kFragRows;
    const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kPairTileI;
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * kPairTileJ;

    float sum[kPairTokGroups][8];
    #pragma unroll
    for (int t = 0; t < kPairTokGroups; ++t) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            sum[t][e] = 0.0f;
        }
    }

    const int operand_lane = lane % kFragRows;
    const int a_base = row_group * kPairsPerStep * kPairBytes +
                       operand_lane * kLaneBytes;
    int b_base[kPairTokGroups];
    #pragma unroll
    for (int t = 0; t < kPairTokGroups; ++t) {
        b_base[t] = t * kPairsPerStep * kPairBytes + operand_lane * kLaneBytes;
    }

    for (int64_t k0 = 0; k0 < n_in; k0 += kStepK) {
        stage_direct_q8_0_weights<kPairTileI>(
            gate_tile, gate_scale, gate_w, row_bytes, n0, k0);
        stage_direct_q8_0_weights<kPairTileI>(
            up_tile, up_scale, up_w, row_bytes, n0, k0);
        stage_direct_activations<MaskRows, kPairTileJ>(
            act_tile, act_scale, xs, xds, n_in, m0, k0, rows);
        __syncthreads();

        using Operand = int32_t __attribute__((ext_vector_type(4)));
        using Accum = int32_t __attribute__((ext_vector_type(8)));
        const int8_t * a_tile = up_warp ? up_tile : gate_tile;
        const float * a_scale = up_warp ? up_scale : gate_scale;
        #pragma unroll
        for (int pair = 0; pair < kPairsPerStep; ++pair) {
            const int slice_offset = pair * kPairBytes;
            const Operand a0 = *reinterpret_cast<const Operand *>(
                a_tile + a_base + slice_offset);
            const Operand a1 = *reinterpret_cast<const Operand *>(
                a_tile + a_base + slice_offset + kPairBytes / 2);
            float wd[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row_base + 2 * e + (lane >> 4);
                wd[e] = a_scale[(2 * pair) * kPairTileI + row];
            }
            #pragma unroll
            for (int t = 0; t < kPairTokGroups; ++t) {
                const auto * b = reinterpret_cast<const Operand *>(
                    act_tile + b_base[t] + slice_offset);
                Accum accum = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                    true, a0, true, b[0], Accum{}, true);
                accum = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                    true, a1, true, b[kPairBytes / (2 * sizeof(Operand))],
                    accum, true);
                const float2 dsb =
                    act_scale[pair * kPairTileJ + t * 16 + (lane & 15)];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    sum[t][e] = fmaf(wd[e] * dsb.x, static_cast<float>(accum[e]),
                                     sum[t][e]);
                }
            }
        }
        __syncthreads();
    }

    // Reuse the K-loop staging buffer for the 64x64 SwiGLU tile. Padding the
    // row stride avoids the 16-way bank conflict of a 64-float row stride.
    float * scratch = reinterpret_cast<float *>(smem);
    if (!up_warp) {
        #pragma unroll
        for (int t = 0; t < kPairTokGroups; ++t) {
            const int token = t * kFragRows + (lane & 15);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int channel = row_base + 2 * e + (lane >> 4);
                scratch[token * kPairScratchStride + channel] = sum[t][e];
            }
        }
    }
    __syncthreads();
    if (up_warp) {
        #pragma unroll
        for (int t = 0; t < kPairTokGroups; ++t) {
            const int token = t * kFragRows + (lane & 15);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int channel = row_base + 2 * e + (lane >> 4);
                float * slot = scratch + token * kPairScratchStride + channel;
                const float g = *slot;
                *slot = (g / (1.0f + expf(-g))) * sum[t][e];
            }
        }
    }
    __syncthreads();

    // 128 blocks of 32 channels per 64-token tile; eight warps write four
    // blocks per iteration and the eight-lane groups reduce the absmax.
    constexpr int kBlocksPerTile = kPairTileJ * (kPairTileI / 32);
    const int lane_in_group = lane & 7;
    const int group = lane >> 3;
    const int pos = lane_in_group * 4;
    for (int base = 0; base < kBlocksPerTile; base += kWarps * 4) {
        const int block_id = base + warp * 4 + group;
        const int token = block_id / (kPairTileI / 32);
        const int kb_local = block_id % (kPairTileI / 32);
        const int64_t gm = m0 + token;
        const bool live = !MaskRows || gm < rows;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (live) {
            const float * src = scratch + token * kPairScratchStride +
                                kb_local * 32 + pos;
            v0 = src[0];
            v1 = src[1];
            v2 = src[2];
            v3 = src[3];
        }
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)),
                           fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int offset = 1; offset < 8; offset <<= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffull, amax, offset));
        }
        const float d = amax / 127.0f;
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        const int q0 = static_cast<int>(fmaxf(-127.0f, fminf(127.0f, rintf(v0 * inv))));
        const int q1 = static_cast<int>(fmaxf(-127.0f, fminf(127.0f, rintf(v1 * inv))));
        const int q2 = static_cast<int>(fmaxf(-127.0f, fminf(127.0f, rintf(v2 * inv))));
        const int q3 = static_cast<int>(fmaxf(-127.0f, fminf(127.0f, rintf(v3 * inv))));
        if (live) {
            const int64_t tt = gm / YUUKA_Q8_TILED_TOKENS;
            const int64_t tl = gm % YUUKA_Q8_TILED_TOKENS;
            const int64_t kb = n0 / 32 + kb_local;
            const int64_t num_blocks = n_out / 32;
            int8_t * tile = out_tiled +
                (tt * num_blocks + kb) * YUUKA_Q8_TILED_BYTES;
            const uint32_t upos = static_cast<uint32_t>(pos);
            *reinterpret_cast<int32_t *>(
                tile + ((upos >> 4u) * 256u) + tl * 16 + (upos & 15u)) =
                pack4_i8(q0, q1, q2, q3);
            if (lane_in_group == 0) {
                *reinterpret_cast<float *>(
                    tile + YUUKA_Q8_TILED_SCALE_OFFSET + tl * sizeof(float)) = d;
            }
        }
    }
#else
    (void)out_tiled; (void)xs; (void)xds; (void)gate_w; (void)up_w;
    (void)n_in; (void)n_out; (void)rows; (void)row_bytes;
#endif
}

template <bool MaskRows>
void launch_swiglu_q8_tiled_tile(int8_t * out, const int8_t * xs,
                                 const float2 * xds, const uint8_t * gate_w,
                                 const uint8_t * up_w, int64_t n_in, int64_t n_out,
                                 int64_t rows, uint64_t row_bytes,
                                 hipStream_t stream) {
    static const hipError_t attribute = hipFuncSetAttribute(
        reinterpret_cast<const void *>(&gemm_swiglu_q8_tiled_kernel<MaskRows>),
        hipFuncAttributeMaxDynamicSharedMemorySize, kPairSharedBytes);
    (void)attribute;
    const dim3 grid(static_cast<unsigned>(n_out / kPairTileI),
                    static_cast<unsigned>((rows + kPairTileJ - 1) / kPairTileJ));
    gemm_swiglu_q8_tiled_kernel<MaskRows>
        <<<grid, kThreads, kPairSharedBytes, stream>>>(
            out, xs, xds, gate_w, up_w, n_in, n_out, rows, row_bytes);
}

} // namespace

namespace yuuka {

void launch_quantize_q8_1(void * qs, void * ds, const float * x, uint64_t n,
                          uint64_t batch, hipStream_t stream) {
    if (n == 0 || batch == 0 || n % 128 != 0) {
        return;
    }
    const int64_t warps = static_cast<int64_t>((n * batch) / 128);
    const int64_t blocks = (warps + kWarps - 1) / kWarps;
    quantize_q8_1_kernel<false><<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(
        static_cast<int8_t *>(qs), static_cast<float2 *>(ds), x, nullptr,
        static_cast<int64_t>(n), warps);
}

void launch_silu_mul_quantize_q8_1(void * qs, void * ds, const float * gate,
                                  const float * up, uint64_t n, uint64_t batch,
                                  hipStream_t stream) {
    const int64_t warps = static_cast<int64_t>((n * batch) / 128);
    const int64_t blocks = (warps + kWarps - 1) / kWarps;
    quantize_q8_1_kernel<true><<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(
        static_cast<int8_t *>(qs), static_cast<float2 *>(ds), gate, up,
        static_cast<int64_t>(n), warps);
}

void launch_quantize_q8_1_tiled(void * out_tiled, const float * x, uint64_t n,
                                uint64_t batch, hipStream_t stream) {
    if (n == 0 || batch == 0 || n % 128 != 0) {
        return;
    }
    const int64_t warps = static_cast<int64_t>((n * batch) / 128);
    const int64_t blocks = (warps + kWarps - 1) / kWarps;
    quantize_q8_1_kernel<false, true>
        <<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(
            static_cast<int8_t *>(out_tiled), nullptr, x, nullptr,
            static_cast<int64_t>(n), warps);
}

void launch_silu_mul_quantize_q8_1_tiled(void * out_tiled, const float * gate,
                                         const float * up, uint64_t n, uint64_t batch,
                                         hipStream_t stream) {
    if (n == 0 || batch == 0 || n % 128 != 0) {
        return;
    }
    const int64_t warps = static_cast<int64_t>((n * batch) / 128);
    const int64_t blocks = (warps + kWarps - 1) / kWarps;
    quantize_q8_1_kernel<true, true>
        <<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(
            static_cast<int8_t *>(out_tiled), nullptr, gate, up,
            static_cast<int64_t>(n), warps);
}

void launch_gemm_swiglu_q8_tiled(void * out_tiled, const void * qs, const void * ds,
                                 const void * gate_w, const void * up_w,
                                 uint64_t n_in, uint64_t n_out, uint64_t batch,
                                 hipStream_t stream) {
    if (n_in == 0 || n_out == 0 || batch < 64 || n_in % 128 != 0 ||
        n_out % kPairTileI != 0) {
        return;
    }
    const uint64_t row_bytes = (n_in / 32) * 34;
    const auto * gate = static_cast<const uint8_t *>(gate_w);
    const auto * up = static_cast<const uint8_t *>(up_w);
    const auto * xs = static_cast<const int8_t *>(qs);
    const auto * xds = static_cast<const float2 *>(ds);
    auto * out = static_cast<int8_t *>(out_tiled);
    const int64_t in = static_cast<int64_t>(n_in);
    const int64_t on = static_cast<int64_t>(n_out);
    const int64_t m = static_cast<int64_t>(batch);
    if (batch % kPairTileJ != 0) {
        launch_swiglu_q8_tiled_tile<true>(
            out, xs, xds, gate, up, in, on, m, row_bytes, stream);
    } else {
        launch_swiglu_q8_tiled_tile<false>(
            out, xs, xds, gate, up, in, on, m, row_bytes, stream);
    }
}

void launch_w8a8_q8_f32out(float * out, const void * x_tiled, const void * w,
                           uint64_t n_in, uint64_t n_out, uint64_t batch,
                           hipStream_t stream) {
    if (n_in == 0 || n_out == 0 || batch < 64 || n_in % 128 != 0 || n_out % 128 != 0) {
        return;
    }
    launch_w8a8_q8<false>(out, static_cast<const uint8_t *>(x_tiled),
                          static_cast<const uint8_t *>(w),
                          static_cast<int64_t>(n_in), static_cast<int64_t>(n_out),
                          static_cast<int64_t>(batch), 1.0f, stream);
}

void launch_w8a8_q8_silu_f16(void * out, const void * x_tiled, const void * w,
                             uint64_t n_in, uint64_t n_out, uint64_t batch,
                             float scale, hipStream_t stream) {
    if (n_in == 0 || n_out == 0 || batch < 96 || n_in % 128 != 0 || n_out % 128 != 0) {
        return;
    }
    launch_w8a8_q8<true>(out, static_cast<const uint8_t *>(x_tiled),
                         static_cast<const uint8_t *>(w),
                         static_cast<int64_t>(n_in), static_cast<int64_t>(n_out),
                         static_cast<int64_t>(batch), scale, stream);
}

void launch_gemm_mmq_f32out(float * out, const void * qs, const void * ds,
                            const void * w, uint64_t n_in, uint64_t n_out,
                            uint64_t batch, uint32_t dtype, bool direct, int tile_j,
                            bool tiled_act, bool swizzle, hipStream_t stream) {
    if (n_in == 0 || n_out == 0 || batch == 0 || n_in % kStepK != 0) {
        return;
    }
    const uint64_t block_bytes =
        dtype == YUUKA_DTYPE_Q4_K    ? 144u
        : dtype == YUUKA_DTYPE_Q5_K  ? 176u
        : dtype == YUUKA_DTYPE_Q6_K  ? 210u
        : dtype == YUUKA_DTYPE_IQ4_NL ? 18u
        : dtype == YUUKA_DTYPE_IQ4_XS ? 136u
        : dtype == YUUKA_DTYPE_Q8_0 ? 34u
                                     : 0u;
    const uint64_t block_values =
        dtype == YUUKA_DTYPE_IQ4_NL || dtype == YUUKA_DTYPE_Q8_0 ? 32 : 256;
    if (block_bytes == 0 || n_in % block_values != 0) {
        return;
    }
    const uint64_t row_bytes = (n_in / block_values) * block_bytes;
    const auto * activations = static_cast<const int8_t *>(qs);
    const auto * scales = static_cast<const float2 *>(ds);
    const auto * weights = static_cast<const uint8_t *>(w);
    const int64_t in = static_cast<int64_t>(n_in);
    const int64_t on = static_cast<int64_t>(n_out);
    const int64_t m = static_cast<int64_t>(batch);
    // The planner requests the direct layout only for 16-byte aligned weight
    // and activation spans, and yuuka_plan_add enforces that precondition, so
    // the plan field decides the route here.
    const bool use_direct = direct;
    (void)tiled_act;
    switch (dtype) {
        case YUUKA_DTYPE_Q4_K:
            if (use_direct && in == kDirectInput && on == kDirectOutput && m == kDirectRows) {
                // Fixed-shape direct cell: honor the host swizzle policy too
                // (2560->9216 at 512 rows is a measured swizzled Q4_K cell).
                if (swizzle) {
                    launch_mmq_tile<YUUKA_DTYPE_Q4_K, true, true, false, true>(
                        out, activations, scales, weights, in, on, m, row_bytes, stream);
                } else {
                    launch_mmq_tile<YUUKA_DTYPE_Q4_K, true>(
                        out, activations, scales, weights, in, on, m, row_bytes, stream);
                }
                break;
            }
            if (use_direct) {
                launch_direct_mmq<YUUKA_DTYPE_Q4_K>(
                    out, activations, scales, weights, in, on, m, row_bytes, kDirectTileJ, swizzle, stream);
                break;
            }
            launch_mmq_tile<YUUKA_DTYPE_Q4_K>(out, activations, scales, weights, in,
                                             on, m, row_bytes, stream);
            break;
        case YUUKA_DTYPE_Q5_K:
            if (use_direct) {
                launch_direct_mmq<YUUKA_DTYPE_Q5_K>(
                    out, activations, scales, weights, in, on, m, row_bytes, kDirectTileJ, swizzle, stream);
                break;
            }
            launch_mmq_tile<YUUKA_DTYPE_Q5_K>(out, activations, scales, weights, in,
                                             on, m, row_bytes, stream);
            break;
        case YUUKA_DTYPE_Q6_K:
            if (use_direct) {
                launch_direct_mmq<YUUKA_DTYPE_Q6_K>(
                    out, activations, scales, weights, in, on, m, row_bytes, kDirectTileJ, swizzle, stream);
                break;
            }
            launch_mmq_tile<YUUKA_DTYPE_Q6_K>(out, activations, scales, weights, in,
                                             on, m, row_bytes, stream);
            break;
        case YUUKA_DTYPE_IQ4_NL:
            if (use_direct) {
                launch_direct_mmq<YUUKA_DTYPE_IQ4_NL>(
                    out, activations, scales, weights, in, on, m, row_bytes, kDirectTileJ, swizzle, stream);
                break;
            }
            launch_mmq_tile<YUUKA_DTYPE_IQ4_NL>(out, activations, scales, weights, in,
                                               on, m, row_bytes, stream);
            break;
        case YUUKA_DTYPE_IQ4_XS:
            if (use_direct) {
                launch_direct_mmq<YUUKA_DTYPE_IQ4_XS>(
                    out, activations, scales, weights, in, on, m, row_bytes, kDirectTileJ, swizzle, stream);
                break;
            }
            launch_mmq_tile<YUUKA_DTYPE_IQ4_XS>(out, activations, scales, weights, in,
                                               on, m, row_bytes, stream);
            break;
        case YUUKA_DTYPE_Q8_0:
            // Q8_0 is served only by the direct layout; the plan op carries
            // the explicit direct flag and tile chosen by the Go planner.
            if (use_direct) {
                if (tiled_act) {
                    launch_direct_q8_tiled(
                        out, reinterpret_cast<const uint8_t *>(qs), weights,
                        in, on, m, row_bytes, tile_j, stream);
                } else {
                    launch_direct_mmq<YUUKA_DTYPE_Q8_0>(
                        out, activations, scales, weights, in, on, m, row_bytes, tile_j, swizzle, stream);
                }
            }
            break;
        default:
            break;
    }
}


} // namespace yuuka
