#include "../common.cuh"
#include "../quant.cuh"
#include "../yuuka_kernels.h"

// F16 WMMA grouped expert GEMM for the qwen4exp prefill FFN.
//
// The int8 MMQ route re-decodes an expert's K-quant weights once per assignment
// tile and pays a per-32 scale/min epilogue on every accumulation. This route
// decodes Q4_K/Q5_K/Q6_K/Q8_0 expert weights to F16 once per K stage, keeps the
// decoded weights in registers across a 128-assignment tile, and dots them with
// GFX11 F16 WMMA at F32 accumulation. The activations are an F16 copy of the
// layer input (gate/up) or the F16 SwiGLU rows (down), so no Q8_1 quantization
// pass is needed and the SwiGLU product is rounded once.
//
// Layout notes (verified against the gfx11 WMMA operand contract by
// tests/hip/moe_f16_tile_invariance_test.cpp and the probe recorded in
// docs/benchmarks/qwen4_35b_a3b.md):
//   - one 16x16x16 F16 operand holds 16 F16 values per lane: the lane's row
//     (lane % 16) contributes the K8 half at 8 * (lane / 16) first, then the
//     other K8 half;
//   - the C fragment holds eight F32 values per lane: C[2*i + lane/16][lane%16].
//
// Two routes live in this file:
//
//   * The production route keeps the packed weight codes in registers and
//     stages only the activations in LDS. Each wave owns 16 output rows; per
//     K32 block a lane loads the 16 packed bytes of one row, decodes one K16
//     half, and exchanges eight dwords with its partner lane, so every weight
//     is decoded exactly once per wave. The B operand of a WMMA reads row n from
//     lane n for even K and from lane 16+n for odd K, so each lane only has to
//     supply the eight values the hardware reads from it and the operand
//     assembly is a register rename plus a four-dword rotation for the upper
//     half-wave. The stage is 64 K (two K32 blocks) and the activation tile is
//     single-buffered, which keeps LDS at 18,688 B (gate/up) and 24,832 B
//     (down) against the 37-47 KiB of the LDS weight-block form.
//
//   * The reference route (`YUUKA_OP_FLAG_MOE_F16_REFERENCE`) is the previous
//     LDS weight-block form. It is the bit-exactness oracle of the native
//     tile-invariance test and the A/B arm of the Phase 7 measurements; no
//     production session selects it.
//
// Both routes decode with the same per-value arithmetic (`ds * q - dm` in F32,
// then one round-to-nearest F16 pair), walk the same ascending-K chain of K16
// WMMAs, and write the same epilogue, so their outputs are bit-identical.
//
// A wave packs eight gate channels (B rows 0..7) and eight up channels (rows
// 8..15) into one B fragment, so one WMMA multiplies both projections. The
// gate lane and the up lane of the same channel exchange their C values with
// shfl_xor(8), evaluate silu(gate) * up, and stage the F16 result for a
// coalesced write in compact assignment order.

namespace {

constexpr int kThreads = 256;
// Assignment tile per weight pass. The kernel skips the 16-row subtiles past
// the live bucket rows, so a short bucket only pays its rounded-up 16 rows.
constexpr int kTokenTile = 128;
constexpr int kTokenFrag = 16;
constexpr int kTokenTiles = kTokenTile / kTokenFrag;
// Gate/up: each CTA computes 64 gate and 64 up channels for one expert.
constexpr int kOutChannels = 64;
constexpr int kOutStride = kOutChannels + 8;
// Down: each CTA computes 128 hidden channels for one expert.
constexpr int kDownChannels = 128;
constexpr int kDownStride = kDownChannels + 4;
// The F16 down output stages eight halfs per vector store, so its row stride
// is padded to a multiple of eight halfs.
constexpr int kDownStrideF16 = kDownChannels + 8;
// Production route: two K32 blocks (four K16 slices) per stage.
constexpr int kStepK = 64;
// Reference route: one K32 block (two K16 slices) per stage.
constexpr int kReferenceStepK = 32;

using F16Operand = _Float16 __attribute__((ext_vector_type(16)));
using F16Accum = float __attribute__((ext_vector_type(8)));
using F16Words = uint32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
    const __half2 pair = __floats2half2_rn(lo, hi);
    return __builtin_bit_cast(uint32_t, pair);
}

// operand_from_words builds one 16-value operand from eight packed half2
// words in ascending element order.
__device__ __forceinline__ F16Operand operand_from_words(const uint32_t w[8]) {
    const F16Words words{w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]};
    return __builtin_bit_cast(F16Operand, words);
}

// operand_from_words_rotated builds the same operand for a lane whose row is
// read at element (k + 8) % 16: the two K8 halves swap, which is a rename of
// the two four-dword groups.
__device__ __forceinline__ F16Operand operand_from_words_rotated(const uint32_t w[8]) {
    const F16Words words{w[4], w[5], w[6], w[7], w[0], w[1], w[2], w[3]};
    return __builtin_bit_cast(F16Operand, words);
}

// ---------------------------------------------------------------------------
// Reference route: LDS weight-block staging (kept for bit-exactness and A/B).
// ---------------------------------------------------------------------------

// The gate/up and down reference kernels cache one 256-value weight block of
// their 128 channels in LDS when the packed row stride is a multiple of 16
// bytes (Q4_K/Q5_K). The GGUF row layout is then read once per block with
// fully coalesced 16-byte loads instead of one strided 8-byte load per lane per
// K stage.
template <uint32_t DType>
constexpr int wblock_row_bytes() {
    if constexpr (DType == YUUKA_DTYPE_Q4_K) {
        return 144;
    } else if constexpr (DType == YUUKA_DTYPE_Q5_K) {
        return 176;
    } else {
        return 0;
    }
}

template <uint32_t DType>
constexpr bool has_wblock() {
    return wblock_row_bytes<DType>() != 0;
}

template <uint32_t DType>
constexpr int wblock_bytes() {
    return has_wblock<DType>() ? 128 * wblock_row_bytes<DType>() : 16;
}

// load_gate_up_wblock copies the 64 gate and 64 up channel blocks of one
// 256-value block into the shared cache. The 64 rows of each matrix are
// contiguous, so consecutive threads read consecutive 16-byte chunks.
template <uint32_t DType>
__device__ __forceinline__ void load_gate_up_wblock(
    uint8_t * tile, const uint8_t * gate_w, const uint8_t * up_w,
    int64_t expert_stride, int n0, uint64_t row_bytes, int64_t block) {
    if constexpr (has_wblock<DType>()) {
        constexpr int kB = wblock_row_bytes<DType>();
        constexpr int kVec = kB / 16;
        const uint8_t * base[2] = {
            gate_w + expert_stride + int64_t(n0) * row_bytes,
            up_w + expert_stride + int64_t(n0) * row_bytes,
        };
        for (int idx = threadIdx.x; idx < 2 * 64 * kVec; idx += kThreads) {
            const int matrix = idx / (64 * kVec);
            const int rem = idx % (64 * kVec);
            const int row = rem / kVec;
            const int vec = rem % kVec;
            const uint4 value = *reinterpret_cast<const uint4 *>(
                base[matrix] + int64_t(row) * row_bytes + block * kB + vec * 16);
            *reinterpret_cast<uint4 *>(
                tile + (matrix * 64 + row) * kB + vec * 16) = value;
        }
    }
}

// load_down_wblock copies the 128 output channel blocks of one 256-value block
// into the shared cache.
template <uint32_t DType>
__device__ __forceinline__ void load_down_wblock(
    uint8_t * tile, const uint8_t * down_w, int64_t expert_stride, int n0,
    uint64_t row_bytes, int64_t block) {
    if constexpr (has_wblock<DType>()) {
        constexpr int kB = wblock_row_bytes<DType>();
        constexpr int kVec = kB / 16;
        const uint8_t * base = down_w + expert_stride + int64_t(n0) * row_bytes;
        for (int idx = threadIdx.x; idx < 128 * kVec; idx += kThreads) {
            const int row = idx / kVec;
            const int vec = idx % kVec;
            const uint4 value = *reinterpret_cast<const uint4 *>(
                base + int64_t(row) * row_bytes + block * kB + vec * 16);
            *reinterpret_cast<uint4 *>(tile + int64_t(row) * kB + vec * 16) = value;
        }
    }
}

// decode_span8_words decodes eight consecutive weights of one packed row that
// start at a multiple of eight inside one quantization block, applies the
// block scale (and the Q4_K/Q5_K minimum) in F32 once, and returns four packed
// half2 words. The caller's span always lies inside one 32-value group for
// Q4_K, Q5_K, and Q8_0 and inside one 16-value group for Q6_K, which is what
// lets the scale and minimum be hoisted.
template <uint32_t DType>
__device__ __forceinline__ void decode_span8_words(const uint8_t * row, int64_t k,
                                                   uint32_t out[4]) {
    if constexpr (DType == YUUKA_DTYPE_Q4_K) {
        const uint8_t * blk = row + (k / 256) * 144;
        const int j = static_cast<int>(k & 255);
        const int sub = j / 32;
        const int within = j & 31;
        uint8_t sc = 0;
        uint8_t m = 0;
        get_scale_min_k4(sub, blk + 4, sc, m);
        const float ds = load_f16_device(blk) * static_cast<float>(sc);
        const float dm = load_f16_device(blk + 2) * static_cast<float>(m);
        const uint2 raw = *reinterpret_cast<const uint2 *>(
            blk + 16 + (sub / 2) * 32 + within);
        const uint32_t words[2] = {raw.x, raw.y};
        const int shift = (sub & 1) ? 4 : 0;
        float v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q = static_cast<int>((words[i / 4] >> (8 * (i & 3) + shift)) & 0xF);
            v[i] = ds * static_cast<float>(q) - dm;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) out[i] = pack_half2(v[2 * i], v[2 * i + 1]);
    } else if constexpr (DType == YUUKA_DTYPE_Q5_K) {
        const uint8_t * blk = row + (k / 256) * 176;
        const int j = static_cast<int>(k & 255);
        const int sub = j / 32;
        const int within = j & 31;
        uint8_t sc = 0;
        uint8_t m = 0;
        get_scale_min_k4(sub, blk + 4, sc, m);
        const float ds = load_f16_device(blk) * static_cast<float>(sc);
        const float dm = load_f16_device(blk + 2) * static_cast<float>(m);
        const uint2 raw = *reinterpret_cast<const uint2 *>(
            blk + 48 + (sub / 2) * 32 + within);
        const uint2 high = *reinterpret_cast<const uint2 *>(blk + 16 + within);
        const uint32_t words[2] = {raw.x, raw.y};
        const uint32_t highs[2] = {high.x, high.y};
        const int shift = (sub & 1) ? 4 : 0;
        float v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int q = static_cast<int>((words[i / 4] >> (8 * (i & 3) + shift)) & 0xF);
            if ((highs[i / 4] >> (8 * (i & 3))) & (1u << sub)) q += 16;
            v[i] = ds * static_cast<float>(q) - dm;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) out[i] = pack_half2(v[2 * i], v[2 * i + 1]);
    } else if constexpr (DType == YUUKA_DTYPE_Q6_K) {
        const uint8_t * blk = row + (k / 256) * 210;
        const int j = static_cast<int>(k & 255);
        const int half = j / 128;
        const int l = j & 127;
        const int seg = l / 32;
        const int within = l & 31;
        const uint8_t * ql = blk + half * 64 + 32 * (seg & 1) + within;
        const uint8_t * qh = blk + 128 + half * 32 + within;
        uint32_t qlw[2];
        uint32_t qhw[2];
        __builtin_memcpy(qlw, ql, 8);
        __builtin_memcpy(qhw, qh, 8);
        const int sc = static_cast<int>(reinterpret_cast<const int8_t *>(
            blk + 192 + half * 8)[2 * seg + within / 16]);
        const float d = load_f16_device(blk + 208) * static_cast<float>(sc);
        const int nibble = (seg & 2) ? 4 : 0;
        const int bits = 2 * seg;
        float v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q = static_cast<int>((qlw[i / 4] >> (8 * (i & 3) + nibble)) & 0xF) |
                          (static_cast<int>((qhw[i / 4] >> (8 * (i & 3) + bits)) & 3) << 4);
            v[i] = d * static_cast<float>(q - 32);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) out[i] = pack_half2(v[2 * i], v[2 * i + 1]);
    } else if constexpr (DType == YUUKA_DTYPE_Q8_0) {
        const uint8_t * blk = row + (k / 32) * 34;
        const int within = static_cast<int>(k & 31);
        const float d = load_f16_device(blk);
        uint32_t words[2];
        __builtin_memcpy(words, blk + 2 + within, 8);
        float v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q = static_cast<int8_t>((words[i / 4] >> (8 * (i & 3))) & 0xFF);
            v[i] = d * static_cast<float>(q);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) out[i] = pack_half2(v[2 * i], v[2 * i + 1]);
    } else {
        static_assert(DType == YUUKA_DTYPE_Q4_K, "unsupported F16 expert dtype");
    }
}

// stage_f16_activations gathers the 128-row activation tile into the swizzled
// F16 span layout. Each entry is one 8-value span of one assignment; the row
// index is indirect for gate/up and the compact slot for down. Tokens past take
// are zeroed so their WMMA rows contribute nothing.
template <bool kBySlot, int kStep>
__device__ __forceinline__ void stage_f16_activations(
    uint4 * tile, const uint16_t * src, const int32_t * assign_rows,
    int64_t bucket, int a0, int take, int64_t n_in, int64_t k0) {
    constexpr int kSpans = kStep / 8;
    for (int idx = threadIdx.x; idx < kTokenTile * kSpans; idx += kThreads) {
        const int token = idx / kSpans;
        const int span = idx % kSpans;
        uint4 value = make_uint4(0, 0, 0, 0);
        if (token < take) {
            const int64_t row = kBySlot ? bucket + a0 + token
                                        : int64_t(assign_rows[bucket + a0 + token]);
            value = *reinterpret_cast<const uint4 *>(
                src + row * n_in + k0 + 8 * span);
        }
        tile[span * kTokenTile + (token ^ span)] = value;
    }
}

// load_f16_operand reads one lane's 16-value A fragment from the swizzled
// activation tile: its own K8 half followed by the other half.
__device__ __forceinline__ F16Operand load_f16_operand(
    const uint4 * tile, int token, int k16, int half) {
    const int first = 2 * k16 + half;
    const int second = 2 * k16 + (half ^ 1);
    const uint4 a = tile[first * kTokenTile + (token ^ first)];
    const uint4 b = tile[second * kTokenTile + (token ^ second)];
    const F16Words words{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(F16Operand, words);
}

// compute_stage runs one K stage of the 16-row subtiles that have live
// assignments. Each accumulator fragment is independent, so the WMMA of one
// subtile hides the LDS latency of the next.
template <int kStep>
__device__ __forceinline__ void compute_stage(
    F16Accum (&accs)[kTokenTiles], const uint4 * act, const F16Operand * op,
    int live, int lane) {
    // Slice outer, token tile inner: the eight accumulators are independent, so
    // consecutive WMMA instructions do not wait on each other's results.
    #pragma unroll
    for (int s = 0; s < kStep / 16; ++s) {
        #pragma unroll
        for (int t = 0; t < kTokenTiles; ++t) {
            if (t < live) {
                const F16Operand a = load_f16_operand(
                    act, t * kTokenFrag + (lane & 15), s, lane >> 4);
                accs[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, op[s], accs[t]);
            }
        }
    }
}

// gather_partner exchanges the four packed F16 words with the other half-wave.
__device__ __forceinline__ void gather_partner(const uint32_t own[4], uint32_t other[4]) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) other[i] = __shfl_xor(own[i], 16);
}

// decode_gate_up_weights decodes the K16 slices of one K stage for this wave's
// packed 8 gate + 8 up channel fragment. Gate rows occupy B rows 0..7 and up
// rows 8..15. When the dtype has a shared weight block cache the decode reads
// it; otherwise it reads the packed GGUF rows directly.
template <uint32_t DType, int kStep>
__device__ __forceinline__ void decode_gate_up_weights(
    F16Operand op[kStep / 16], const uint8_t * wblock, const uint8_t * gate_w,
    const uint8_t * up_w, uint64_t row_bytes, int64_t expert_stride, int n0,
    int wave, int lane, int64_t k0) {
    const int row = lane & 15;
    const bool up = row >= 8;
    const int local = (up ? 64 : 0) + 8 * wave + (row & 7);
    const uint8_t * source;
    int64_t kbase;
    if constexpr (has_wblock<DType>()) {
        source = wblock + int64_t(local) * wblock_row_bytes<DType>();
        kbase = k0 & 255;
    } else {
        source = (up ? up_w : gate_w) + expert_stride +
                 int64_t(n0 + 8 * wave + (row & 7)) * row_bytes;
        kbase = k0;
    }
    const int half = lane >> 4;
    #pragma unroll
    for (int s = 0; s < kStep / 16; ++s) {
        uint32_t own[4];
        uint32_t other[4];
        decode_span8_words<DType>(source, kbase + 16 * s + 8 * half, own);
        gather_partner(own, other);
        const F16Words words{own[0], own[1], own[2], own[3],
                             other[0], other[1], other[2], other[3]};
        op[s] = __builtin_bit_cast(F16Operand, words);
    }
}

// decode_down_weights decodes the K16 slices of one K stage for this wave's
// 16 output channels.
template <uint32_t DType, int kStep>
__device__ __forceinline__ void decode_down_weights(
    F16Operand op[kStep / 16], const uint8_t * wblock, const uint8_t * down_w,
    uint64_t row_bytes, int64_t expert_stride, int n0, int wave, int lane,
    int64_t k0) {
    const uint8_t * source;
    int64_t kbase;
    if constexpr (has_wblock<DType>()) {
        source = wblock + int64_t(16 * wave + (lane & 15)) * wblock_row_bytes<DType>();
        kbase = k0 & 255;
    } else {
        source = down_w + expert_stride +
                 int64_t(n0 + 16 * wave + (lane & 15)) * row_bytes;
        kbase = k0;
    }
    const int half = lane >> 4;
    #pragma unroll
    for (int s = 0; s < kStep / 16; ++s) {
        uint32_t own[4];
        uint32_t other[4];
        decode_span8_words<DType>(source, kbase + 16 * s + 8 * half, own);
        gather_partner(own, other);
        const F16Words words{own[0], own[1], own[2], own[3],
                             other[0], other[1], other[2], other[3]};
        op[s] = __builtin_bit_cast(F16Operand, words);
    }
}

// write_gate_up_tile stages the SwiGLU rows of one 16-row subtile through the
// shared F16 tile and writes them to the compact activation rows. The gate and
// up lanes of a channel exchange their accumulators with shfl_xor(8); only the
// gate lanes stage, and every thread of the block participates in the copy.
// The caller executes the function for every subtile below the live count, so
// the barrier below is block-uniform.
__device__ __forceinline__ void write_gate_up_tile(
    uint16_t * out, uint16_t * stage, const F16Accum &acc, int t, int take,
    int64_t bucket, int a0, int n0, int n_out, int wave, int lane) {
    const int half = lane >> 4;
    const int col = lane & 15;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        // Every lane participates in the exchange; only the gate lanes stage.
        const float partner = __shfl_xor(acc[i], 8);
        const float gate = col < 8 ? acc[i] : partner;
        const float up = col < 8 ? partner : acc[i];
        const float v = (gate / (1.0f + expf(-gate))) * up;
        if (col < 8) {
            const int token = 2 * i + half;
            stage[token * kOutStride + 8 * wave + col] =
                __builtin_bit_cast(uint16_t, __float2half(v));
        }
    }
    __syncthreads();
    constexpr int kVecs = kTokenFrag * (kOutChannels / 8);
    for (int idx = threadIdx.x; idx < kVecs; idx += kThreads) {
        const int token = idx / (kOutChannels / 8);
        const int col8 = idx % (kOutChannels / 8);
        const int row = t * kTokenFrag + token;
        if (row < take) {
            const int64_t dst = int64_t(bucket + a0 + row) * n_out + n0;
            *reinterpret_cast<uint4 *>(out + dst + 8 * col8) =
                reinterpret_cast<const uint4 *>(stage + token * kOutStride)[col8];
        }
    }
    __syncthreads();
}

// write_down_tile stages the down rows of one 16-row subtile and writes them to
// (assignment row, slot) order for the existing reduce-add. kF16Out rounds the
// accumulated row to F16 once; the FP32 form writes the accumulators unchanged.
template <bool kF16Out>
__device__ __forceinline__ void write_down_tile(
    void * out, void * stage, const F16Accum &acc, int t, int take,
    int64_t bucket, int a0, int n0, int n_out, int used,
    const int32_t * assign_rows, const int32_t * assign_slots, int wave, int lane) {
    const int half = lane >> 4;
    const int col = lane & 15;
    if constexpr (kF16Out) {
        uint16_t * st = static_cast<uint16_t *>(stage);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int token = 2 * i + half;
            st[token * kDownStrideF16 + 16 * wave + col] =
                __builtin_bit_cast(uint16_t, __float2half(acc[i]));
        }
        __syncthreads();
        constexpr int kVecs = kTokenFrag * (kDownChannels / 8);
        uint16_t * dst = static_cast<uint16_t *>(out);
        for (int idx = threadIdx.x; idx < kVecs; idx += kThreads) {
            const int token = idx / (kDownChannels / 8);
            const int col8 = idx % (kDownChannels / 8);
            const int row = t * kTokenFrag + token;
            if (row < take) {
                const int64_t j = bucket + a0 + row;
                const int64_t at =
                    (int64_t(assign_rows[j]) * used + assign_slots[j]) * n_out + n0;
                *reinterpret_cast<uint4 *>(dst + at + 8 * col8) =
                    reinterpret_cast<const uint4 *>(st + token * kDownStrideF16)[col8];
            }
        }
        __syncthreads();
    } else {
        float * st = static_cast<float *>(stage);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int token = 2 * i + half;
            st[token * kDownStride + 16 * wave + col] = acc[i];
        }
        __syncthreads();
        constexpr int kVecs = kTokenFrag * (kDownChannels / 4);
        float * dst = static_cast<float *>(out);
        for (int idx = threadIdx.x; idx < kVecs; idx += kThreads) {
            const int token = idx / (kDownChannels / 4);
            const int col4 = idx % (kDownChannels / 4);
            const int row = t * kTokenFrag + token;
            if (row < take) {
                const int64_t j = bucket + a0 + row;
                const int64_t at =
                    (int64_t(assign_rows[j]) * used + assign_slots[j]) * n_out + n0;
                reinterpret_cast<uint4 *>(dst + at)[col4] =
                    reinterpret_cast<const uint4 *>(st + token * kDownStride)[col4];
            }
        }
        __syncthreads();
    }
}

template <uint32_t DType>
__global__ void moe_gate_up_pair_f16_reference_kernel(
    uint16_t * out, const uint16_t * norm, const uint8_t * gate_w,
    const uint8_t * up_w, uint64_t row_bytes, const int32_t * counts,
    const int32_t * assign_rows, int n_in, int n_out,
    const int32_t * offsets) {
    const int expert = blockIdx.y;
    const int64_t bucket = offsets[expert];
    const int take = counts[expert];
    if (take <= 0) {
        return;
    }
    const int64_t expert_stride = int64_t(expert) * n_out * row_bytes;
    const int wave = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int n0 = blockIdx.x * kOutChannels;

    __shared__ __align__(16) uint4 act[2][kTokenTile * (kReferenceStepK / 8)];
    __shared__ __align__(16) uint8_t wblock[wblock_bytes<DType>()];
    __shared__ __align__(16) uint16_t stage[kTokenFrag * kOutStride];

    for (int a0 = 0; a0 < take; a0 += kTokenTile) {
        const int cnt = take - a0 < kTokenTile ? take - a0 : kTokenTile;
        const int live = (cnt + kTokenFrag - 1) / kTokenFrag;
        F16Accum accs[kTokenTiles]{};
        // Prefetch the next K stage's activations and decoded weights while the
        // current stage runs. The weight and activation loads of one stage are
        // on the critical path before its barrier otherwise, and the K stage
        // loop is long enough for that latency to dominate.
        if constexpr (has_wblock<DType>()) {
            load_gate_up_wblock<DType>(wblock, gate_w, up_w, expert_stride, n0,
                                       row_bytes, 0);
        }
        stage_f16_activations<false, kReferenceStepK>(act[0], norm, assign_rows, bucket, a0, cnt,
                                                      n_in, 0);
        __syncthreads();
        F16Operand op[2][kReferenceStepK / 16];
        decode_gate_up_weights<DType, kReferenceStepK>(op[0], wblock, gate_w, up_w, row_bytes,
                                                       expert_stride, n0, wave, lane, 0);
        for (int k0 = 0; k0 < n_in; k0 += 2 * kReferenceStepK) {
            stage_f16_activations<false, kReferenceStepK>(act[1], norm, assign_rows, bucket, a0, cnt,
                                                          n_in, k0 + kReferenceStepK);
            decode_gate_up_weights<DType, kReferenceStepK>(op[1], wblock, gate_w, up_w, row_bytes,
                                                           expert_stride, n0, wave, lane,
                                                           k0 + kReferenceStepK);
            compute_stage<kReferenceStepK>(accs, act[0], op[0], live, lane);
            __syncthreads();
            if (k0 + 2 * kReferenceStepK < n_in) {
                const bool new_block =
                    has_wblock<DType>() && ((k0 + 2 * kReferenceStepK) & 255) == 0;
                if (new_block) {
                    load_gate_up_wblock<DType>(wblock, gate_w, up_w, expert_stride,
                                               n0, row_bytes,
                                               (k0 + 2 * kReferenceStepK) / 256);
                }
                stage_f16_activations<false, kReferenceStepK>(act[0], norm, assign_rows, bucket, a0,
                                                              cnt, n_in, k0 + 2 * kReferenceStepK);
                if (new_block) {
                    __syncthreads();
                }
                decode_gate_up_weights<DType, kReferenceStepK>(op[0], wblock, gate_w, up_w, row_bytes,
                                                               expert_stride, n0, wave, lane,
                                                               k0 + 2 * kReferenceStepK);
            }
            compute_stage<kReferenceStepK>(accs, act[1], op[1], live, lane);
            __syncthreads();
        }
        #pragma unroll
        for (int t = 0; t < kTokenTiles; ++t) {
            if (t < live) {
                write_gate_up_tile(out, stage, accs[t], t, cnt, bucket, a0, n0,
                                   n_out, wave, lane);
            }
        }
    }
}

template <uint32_t DType, bool kF16Out>
__global__ void moe_down_f16_reference_kernel(
    void * out, const uint16_t * act_in, const uint8_t * down_w,
    uint64_t row_bytes, const int32_t * counts, const int32_t * assign_rows,
    const int32_t * assign_slots, int n_in, int n_out,
    int used, const int32_t * offsets) {
    const int expert = blockIdx.y;
    const int64_t bucket = offsets[expert];
    const int take = counts[expert];
    if (take <= 0) {
        return;
    }
    const int64_t expert_stride = int64_t(expert) * n_out * row_bytes;
    const int lane = threadIdx.x % 32;
    const int n0 = blockIdx.x * kDownChannels;

    __shared__ __align__(16) uint4 act[2][kTokenTile * (kReferenceStepK / 8)];
    __shared__ __align__(16) uint8_t wblock[wblock_bytes<DType>()];
    __shared__ __align__(16) float stage[kTokenFrag * kDownStride];

    for (int a0 = 0; a0 < take; a0 += kTokenTile) {
        const int cnt = take - a0 < kTokenTile ? take - a0 : kTokenTile;
        const int live = (cnt + kTokenFrag - 1) / kTokenFrag;
        F16Accum accs[kTokenTiles]{};
        if constexpr (has_wblock<DType>()) {
            load_down_wblock<DType>(wblock, down_w, expert_stride, n0, row_bytes, 0);
        }
        stage_f16_activations<true, kReferenceStepK>(act[0], act_in, assign_rows, bucket, a0, cnt,
                                                     n_in, 0);
        __syncthreads();
        F16Operand op[2][kReferenceStepK / 16];
        decode_down_weights<DType, kReferenceStepK>(op[0], wblock, down_w, row_bytes, expert_stride,
                                                    n0, threadIdx.x / 32, lane, 0);
        for (int k0 = 0; k0 < n_in; k0 += 2 * kReferenceStepK) {
            stage_f16_activations<true, kReferenceStepK>(act[1], act_in, assign_rows, bucket, a0,
                                                         cnt, n_in, k0 + kReferenceStepK);
            decode_down_weights<DType, kReferenceStepK>(op[1], wblock, down_w, row_bytes,
                                                        expert_stride, n0, threadIdx.x / 32, lane,
                                                        k0 + kReferenceStepK);
            compute_stage<kReferenceStepK>(accs, act[0], op[0], live, lane);
            __syncthreads();
            if (k0 + 2 * kReferenceStepK < n_in) {
                const bool new_block =
                    has_wblock<DType>() && ((k0 + 2 * kReferenceStepK) & 255) == 0;
                if (new_block) {
                    load_down_wblock<DType>(wblock, down_w, expert_stride, n0,
                                            row_bytes, (k0 + 2 * kReferenceStepK) / 256);
                }
                stage_f16_activations<true, kReferenceStepK>(act[0], act_in, assign_rows, bucket, a0,
                                                             cnt, n_in, k0 + 2 * kReferenceStepK);
                if (new_block) {
                    __syncthreads();
                }
                decode_down_weights<DType, kReferenceStepK>(op[0], wblock, down_w, row_bytes,
                                                            expert_stride, n0, threadIdx.x / 32,
                                                            lane, k0 + 2 * kReferenceStepK);
            }
            compute_stage<kReferenceStepK>(accs, act[1], op[1], live, lane);
            __syncthreads();
        }
        #pragma unroll
        for (int t = 0; t < kTokenTiles; ++t) {
            if (t < live) {
                write_down_tile<kF16Out>(out, stage, accs[t], t, cnt, bucket, a0, n0,
                                         n_out, used, assign_rows, assign_slots,
                                         threadIdx.x / 32, lane);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Production route: packed weight codes in registers, activations in LDS.
// ---------------------------------------------------------------------------

constexpr int kSpans = kStepK / 8;
constexpr int kStageVecs = kTokenTile * kSpans;

// block_header holds the per-block scale state the decode needs. Q4_K and Q5_K
// keep the 16-byte block header (d, dmin, twelve scale bytes); Q6_K keeps the
// block scale and reads its scale byte from the packed row; Q8_0 carries no
// hoisted state because its scale changes every 32 values.
template <uint32_t DType>
struct block_header {
    uint32_t words[4];
    float d;
};

template <uint32_t DType>
__device__ __forceinline__ block_header<DType> load_block_header(const uint8_t * row,
                                                                 int64_t k) {
    block_header<DType> header;
    header.words[0] = 0;
    header.words[1] = 0;
    header.words[2] = 0;
    header.words[3] = 0;
    header.d = 0.0f;
    if constexpr (DType == YUUKA_DTYPE_Q4_K || DType == YUUKA_DTYPE_Q5_K) {
        constexpr int kBlock = (DType == YUUKA_DTYPE_Q4_K) ? 144 : 176;
        load_span16(row + (k / 256) * kBlock, header.words);
    } else if constexpr (DType == YUUKA_DTYPE_Q6_K) {
        const uint8_t * blk = row + (k / 256) * 210;
        header.d = load_f16_device(blk + 208);
    }
    return header;
}

// scale_min_k4_words restates get_scale_min_k4 over the twelve scale bytes of a
// hoisted Q4_K/Q5_K block header.
__device__ __forceinline__ void scale_min_k4_words(const uint32_t * s, int j,
                                                   uint8_t & d, uint8_t & m) {
    const auto at = [s](int i) {
        return static_cast<uint8_t>(s[i / 4] >> (8 * (i & 3)));
    };
    if (j < 4) {
        d = static_cast<uint8_t>(at(j) & 63);
        m = static_cast<uint8_t>(at(j + 4) & 63);
    } else {
        d = static_cast<uint8_t>((at(j + 4) & 0xF) | ((at(j - 4) >> 6) << 4));
        m = static_cast<uint8_t>((at(j + 4) >> 4) | ((at(j) >> 6) << 4));
    }
}

// decode16_words decodes the sixteen consecutive weights of one packed row that
// start at k (a multiple of 16) into eight packed half2 words. The per-value
// arithmetic is the one of decode_span8_words: the block scale and minimum are
// applied in F32 and the value is rounded to F16 once. The digit spans are the
// code words the caller loaded; only the block index arithmetic uses k.
template <uint32_t DType>
__device__ __forceinline__ void decode16_words(const uint8_t * row, int64_t k,
                                               const block_header<DType> & header,
                                               const uint32_t primary[4],
                                               const uint32_t secondary[4],
                                               uint32_t out[8]) {
    if constexpr (DType == YUUKA_DTYPE_Q4_K || DType == YUUKA_DTYPE_Q5_K) {
        const int j = static_cast<int>(k & 255);
        const int sub = j / 32;
        uint8_t sc = 0;
        uint8_t m = 0;
        scale_min_k4_words(header.words + 1, sub, sc, m);
        const uint8_t * head = reinterpret_cast<const uint8_t *>(header.words);
        const float ds = load_f16_device(head) * static_cast<float>(sc);
        const float dm = load_f16_device(head + 2) * static_cast<float>(m);
        const int shift = (sub & 1) ? 4 : 0;
        float v[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int q = static_cast<int>((primary[i / 4] >> (8 * (i & 3) + shift)) & 0xF);
            if constexpr (DType == YUUKA_DTYPE_Q5_K) {
                if ((secondary[i / 4] >> (8 * (i & 3))) & (1u << sub)) q += 16;
            }
            v[i] = ds * static_cast<float>(q) - dm;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = pack_half2(v[2 * i], v[2 * i + 1]);
    } else if constexpr (DType == YUUKA_DTYPE_Q6_K) {
        const uint8_t * blk = row + (k / 256) * 210;
        const int j = static_cast<int>(k & 255);
        const int half = j / 128;
        const int l = j & 127;
        const int seg = l / 32;
        const int within = l & 31;
        const int sc = static_cast<int>(reinterpret_cast<const int8_t *>(
            blk + 192 + half * 8)[2 * seg + within / 16]);
        const float d = header.d * static_cast<float>(sc);
        const int nibble = (seg & 2) ? 4 : 0;
        const int bits = 2 * seg;
        float v[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int q = static_cast<int>((primary[i / 4] >> (8 * (i & 3) + nibble)) & 0xF) |
                          (static_cast<int>((secondary[i / 4] >> (8 * (i & 3) + bits)) & 3) << 4);
            v[i] = d * static_cast<float>(q - 32);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = pack_half2(v[2 * i], v[2 * i + 1]);
    } else {
        static_assert(DType == YUUKA_DTYPE_Q8_0, "unsupported F16 expert dtype");
        const float d = load_f16_device(row + (k / 32) * 34);
        float v[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int q = static_cast<int8_t>((primary[i / 4] >> (8 * (i & 3))) & 0xFF);
            v[i] = d * static_cast<float>(q);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = pack_half2(v[2 * i], v[2 * i + 1]);
    }
}

// load_code_spans loads the packed bytes that cover the sixteen weights of one
// row at k: the digit span every dtype has and, for Q5_K and Q6_K, the span
// that carries the upper digit bits. Q4_K and Q5_K rows are sixteen-byte
// aligned at the digit offset; Q6_K and Q8_0 rows are not, so they go through
// load_span16.
template <uint32_t DType>
__device__ __forceinline__ void load_code_spans(const uint8_t * row, int64_t k,
                                                uint32_t primary[4],
                                                uint32_t secondary[4]) {
    secondary[0] = 0;
    secondary[1] = 0;
    secondary[2] = 0;
    secondary[3] = 0;
    if constexpr (DType == YUUKA_DTYPE_Q4_K) {
        const int j = static_cast<int>(k & 255);
        const uint4 raw = *reinterpret_cast<const uint4 *>(
            row + (k / 256) * 144 + 16 + ((j / 32) / 2) * 32 + (j & 31));
        primary[0] = raw.x;
        primary[1] = raw.y;
        primary[2] = raw.z;
        primary[3] = raw.w;
    } else if constexpr (DType == YUUKA_DTYPE_Q5_K) {
        const int j = static_cast<int>(k & 255);
        const uint8_t * blk = row + (k / 256) * 176;
        const uint4 raw = *reinterpret_cast<const uint4 *>(
            blk + 48 + ((j / 32) / 2) * 32 + (j & 31));
        primary[0] = raw.x;
        primary[1] = raw.y;
        primary[2] = raw.z;
        primary[3] = raw.w;
        const uint4 high = *reinterpret_cast<const uint4 *>(blk + 16 + (j & 31));
        secondary[0] = high.x;
        secondary[1] = high.y;
        secondary[2] = high.z;
        secondary[3] = high.w;
    } else if constexpr (DType == YUUKA_DTYPE_Q6_K) {
        const int j = static_cast<int>(k & 255);
        const uint8_t * blk = row + (k / 256) * 210;
        const int half = j / 128;
        const int l = j & 127;
        load_span16(blk + half * 64 + 32 * ((l / 32) & 1) + (l & 31), primary);
        load_span16(blk + 128 + half * 32 + (l & 31), secondary);
    } else {
        load_span16(row + (k / 32) * 34 + 2 + static_cast<int>(k & 31), primary);
    }
}

// decode_and_compute decodes the four K16 slices of one stage and dots them
// against the staged activation tile. Only the lanes the WMMA reads the A
// operand from load it: row r comes from lane r for even r and from lane r + 16
// for odd r, so half of the wave never touches LDS for the activation operand.
// The operands of one K32 block stay live together; the next block's decode
// reuses the same registers.
template <uint32_t DType>
__device__ __forceinline__ void decode_and_compute(
    F16Accum (&accs)[kTokenTiles], const uint4 * act, const uint8_t * row, int64_t k0,
    int half, const block_header<DType> & header, int live, int lane) {
    const int token_row = lane & 15;
    #pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const int64_t k = k0 + 32 * blk + 16 * half;
        uint32_t primary[4];
        uint32_t secondary[4];
        load_code_spans<DType>(row, k, primary, secondary);
        uint32_t own[8];
        uint32_t partner[8];
        decode16_words<DType>(row, k, header, primary, secondary, own);
        #pragma unroll
        for (int i = 0; i < 8; ++i) partner[i] = __shfl_xor(own[i], 16);
        F16Operand op[2];
        if (half == 0) {
            op[0] = operand_from_words(own);
            op[1] = operand_from_words(partner);
        } else {
            op[0] = operand_from_words_rotated(partner);
            op[1] = operand_from_words_rotated(own);
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            #pragma unroll
            for (int t = 0; t < kTokenTiles; ++t) {
                if (t < live) {
                    const F16Operand a = load_f16_operand(
                        act, t * kTokenFrag + token_row, 2 * blk + s, half);
                    accs[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                        a, op[s], accs[t]);
                }
            }
        }
    }
}

template <uint32_t DType>
__global__ void moe_gate_up_pair_f16_kernel(
    uint16_t * out, const uint16_t * norm, const uint8_t * gate_w,
    const uint8_t * up_w, uint64_t row_bytes, const int32_t * counts,
    const int32_t * assign_rows, int n_in, int n_out,
    const int32_t * offsets) {
    const int expert = blockIdx.y;
    const int64_t bucket = offsets[expert];
    const int take = counts[expert];
    if (take <= 0) {
        return;
    }
    const int64_t expert_stride = int64_t(expert) * n_out * row_bytes;
    const int wave = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row = lane & 15;
    const int half = lane >> 4;
    const int n0 = blockIdx.x * kOutChannels;
    const uint8_t * row_ptr = (row >= 8 ? up_w : gate_w) + expert_stride +
                              int64_t(n0 + 8 * wave + (row & 7)) * row_bytes;

    __shared__ __align__(16) uint4 act[kStageVecs];
    __shared__ __align__(16) uint16_t stage[kTokenFrag * kOutStride];

    for (int a0 = 0; a0 < take; a0 += kTokenTile) {
        const int cnt = take - a0 < kTokenTile ? take - a0 : kTokenTile;
        const int live = (cnt + kTokenFrag - 1) / kTokenFrag;
        F16Accum accs[kTokenTiles]{};
        block_header<DType> header{};

        for (int64_t k0 = 0; k0 < n_in; k0 += kStepK) {
            stage_f16_activations<false, kStepK>(act, norm, assign_rows, bucket, a0, cnt,
                                                 n_in, k0);
            __syncthreads();
            if ((k0 & 255) == 0) {
                // The block header changes every fourth stage.
                header = load_block_header<DType>(row_ptr, k0);
            }
            decode_and_compute<DType>(accs, act, row_ptr, k0, half, header, live, lane);
            __syncthreads();
        }
        #pragma unroll
        for (int t = 0; t < kTokenTiles; ++t) {
            if (t < live) {
                write_gate_up_tile(out, stage, accs[t], t, cnt, bucket, a0, n0,
                                   n_out, wave, lane);
            }
        }
    }
}

template <uint32_t DType, bool kF16Out>
__global__ void moe_down_f16_kernel(
    void * out, const uint16_t * act_in, const uint8_t * down_w,
    uint64_t row_bytes, const int32_t * counts, const int32_t * assign_rows,
    const int32_t * assign_slots, int n_in, int n_out,
    int used, const int32_t * offsets) {
    const int expert = blockIdx.y;
    const int64_t bucket = offsets[expert];
    const int take = counts[expert];
    if (take <= 0) {
        return;
    }
    const int64_t expert_stride = int64_t(expert) * n_out * row_bytes;
    const int wave = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row = lane & 15;
    const int half = lane >> 4;
    const int n0 = blockIdx.x * kDownChannels;
    const uint8_t * row_ptr = down_w + expert_stride +
                              int64_t(n0 + 16 * wave + row) * row_bytes;

    __shared__ __align__(16) uint4 act[kStageVecs];
    __shared__ __align__(16) float stage[kTokenFrag * kDownStride];
    __shared__ __align__(16) uint16_t stage_f16[kTokenFrag * kDownStrideF16];

    for (int a0 = 0; a0 < take; a0 += kTokenTile) {
        const int cnt = take - a0 < kTokenTile ? take - a0 : kTokenTile;
        const int live = (cnt + kTokenFrag - 1) / kTokenFrag;
        F16Accum accs[kTokenTiles]{};
        block_header<DType> header{};

        for (int64_t k0 = 0; k0 < n_in; k0 += kStepK) {
            stage_f16_activations<true, kStepK>(act, act_in, assign_rows, bucket, a0, cnt,
                                                n_in, k0);
            __syncthreads();
            if ((k0 & 255) == 0) {
                header = load_block_header<DType>(row_ptr, k0);
            }
            decode_and_compute<DType>(accs, act, row_ptr, k0, half, header, live, lane);
            __syncthreads();
        }
        #pragma unroll
        for (int t = 0; t < kTokenTiles; ++t) {
            if (t < live) {
                write_down_tile<kF16Out>(out, kF16Out ? static_cast<void *>(stage_f16)
                                                      : static_cast<void *>(stage),
                                         accs[t], t, cnt, bucket, a0, n0,
                                         n_out, used, assign_rows, assign_slots,
                                         wave, lane);
            }
        }
    }
}

template <uint32_t DType>
int launch_gate_up(void * out, const uint16_t * norm, const void * gate_exps,
                   const void * up_exps, const int32_t * counts,
                   const int32_t * assign_rows, int experts, int hidden,
                   int ffn, uint64_t row_bytes, const int32_t * offsets,
                   hipStream_t stream, bool reference) {
    const dim3 grid(static_cast<unsigned>(ffn / kOutChannels),
                    static_cast<unsigned>(experts));
    if (reference) {
        moe_gate_up_pair_f16_reference_kernel<DType><<<grid, kThreads, 0, stream>>>(
            static_cast<uint16_t *>(out), norm, static_cast<const uint8_t *>(gate_exps),
            static_cast<const uint8_t *>(up_exps), row_bytes, counts, assign_rows,
            hidden, ffn, offsets);
    } else {
        moe_gate_up_pair_f16_kernel<DType><<<grid, kThreads, 0, stream>>>(
            static_cast<uint16_t *>(out), norm, static_cast<const uint8_t *>(gate_exps),
            static_cast<const uint8_t *>(up_exps), row_bytes, counts, assign_rows,
            hidden, ffn, offsets);
    }
    return hipPeekAtLastError() == hipSuccess ? YUUKA_OK : YUUKA_ERR_DEVICE;
}

template <uint32_t DType>
int launch_down(void * out, const uint16_t * act, const void * down_exps,
                const int32_t * counts, const int32_t * assign_rows,
                const int32_t * assign_slots, int experts, int used, int hidden,
                int ffn, uint64_t row_bytes, const int32_t * offsets,
                hipStream_t stream, bool reference, bool out_f16) {
    const dim3 grid(static_cast<unsigned>(hidden / kDownChannels),
                    static_cast<unsigned>(experts));
    if (reference) {
        if (out_f16) {
            moe_down_f16_reference_kernel<DType, true><<<grid, kThreads, 0, stream>>>(
                out, act, static_cast<const uint8_t *>(down_exps), row_bytes, counts,
                assign_rows, assign_slots, ffn, hidden, used, offsets);
        } else {
            moe_down_f16_reference_kernel<DType, false><<<grid, kThreads, 0, stream>>>(
                out, act, static_cast<const uint8_t *>(down_exps), row_bytes, counts,
                assign_rows, assign_slots, ffn, hidden, used, offsets);
        }
    } else {
        if (out_f16) {
            moe_down_f16_kernel<DType, true><<<grid, kThreads, 0, stream>>>(
                out, act, static_cast<const uint8_t *>(down_exps), row_bytes, counts,
                assign_rows, assign_slots, ffn, hidden, used, offsets);
        } else {
            moe_down_f16_kernel<DType, false><<<grid, kThreads, 0, stream>>>(
                out, act, static_cast<const uint8_t *>(down_exps), row_bytes, counts,
                assign_rows, assign_slots, ffn, hidden, used, offsets);
        }
    }
    return hipPeekAtLastError() == hipSuccess ? YUUKA_OK : YUUKA_ERR_DEVICE;
}

bool f16_expert_dtype(uint32_t dtype) {
    return dtype == YUUKA_DTYPE_Q4_K || dtype == YUUKA_DTYPE_Q5_K ||
           dtype == YUUKA_DTYPE_Q6_K || dtype == YUUKA_DTYPE_Q8_0;
}

constexpr uint32_t kFlagMask =
    YUUKA_OP_FLAG_MOE_F16_REFERENCE | YUUKA_OP_FLAG_MOE_OUT_F16;

} // namespace

namespace yuuka {

int launch_moe_gate_up_f16(const uint16_t * norm, const void * gate_exps,
                           const void * up_exps, const int32_t * counts,
                           const int32_t * assign_rows, uint16_t * out,
                           int rows, int experts, int used, int hidden, int ffn,
                           uint64_t hidden_row_bytes, uint32_t dtype,
                           const int32_t * offsets, hipStream_t stream,
                           uint32_t flags) {
    if (norm == nullptr || gate_exps == nullptr || up_exps == nullptr ||
        counts == nullptr || assign_rows == nullptr || out == nullptr ||
        offsets == nullptr || rows <= 0 || experts <= 0 || used <= 0 ||
        hidden <= 0 || ffn <= 0 || hidden % kStepK != 0 ||
        ffn % kOutChannels != 0 ||
        hidden_row_bytes != yuuka_packed_row_bytes(dtype, uint64_t(hidden)) ||
        !f16_expert_dtype(dtype) || hidden % 256 != 0 ||
        (flags & ~YUUKA_OP_FLAG_MOE_F16_REFERENCE) != 0) {
        return YUUKA_ERR_INVALID_ARGUMENT;
    }
    const bool reference = (flags & YUUKA_OP_FLAG_MOE_F16_REFERENCE) != 0;
    switch (dtype) {
        case YUUKA_DTYPE_Q4_K:
            return launch_gate_up<YUUKA_DTYPE_Q4_K>(out, norm, gate_exps, up_exps,
                                                    counts, assign_rows, experts,
                                                    hidden, ffn, hidden_row_bytes,
                                                    offsets, stream, reference);
        case YUUKA_DTYPE_Q5_K:
            return launch_gate_up<YUUKA_DTYPE_Q5_K>(out, norm, gate_exps, up_exps,
                                                    counts, assign_rows, experts,
                                                    hidden, ffn, hidden_row_bytes,
                                                    offsets, stream, reference);
        case YUUKA_DTYPE_Q6_K:
            return launch_gate_up<YUUKA_DTYPE_Q6_K>(out, norm, gate_exps, up_exps,
                                                    counts, assign_rows, experts,
                                                    hidden, ffn, hidden_row_bytes,
                                                    offsets, stream, reference);
        default:
            return launch_gate_up<YUUKA_DTYPE_Q8_0>(out, norm, gate_exps, up_exps,
                                                    counts, assign_rows, experts,
                                                    hidden, ffn, hidden_row_bytes,
                                                    offsets, stream, reference);
    }
}

int launch_moe_down_f16(const uint16_t * act, const void * down_exps,
                        const int32_t * counts, const int32_t * assign_rows,
                        const int32_t * assign_slots, void * out, int rows,
                        int experts, int used, int hidden, int ffn,
                        uint64_t ffn_row_bytes, uint32_t dtype,
                        const int32_t * offsets, hipStream_t stream,
                        uint32_t flags) {
    if (act == nullptr || down_exps == nullptr || counts == nullptr ||
        assign_rows == nullptr || assign_slots == nullptr || out == nullptr ||
        offsets == nullptr || rows <= 0 || experts <= 0 || used <= 0 ||
        hidden <= 0 || ffn <= 0 || ffn % kStepK != 0 ||
        hidden % kDownChannels != 0 ||
        ffn_row_bytes != yuuka_packed_row_bytes(dtype, uint64_t(ffn)) ||
        !f16_expert_dtype(dtype) || ffn % 256 != 0 ||
        (flags & ~kFlagMask) != 0) {
        return YUUKA_ERR_INVALID_ARGUMENT;
    }
    const bool reference = (flags & YUUKA_OP_FLAG_MOE_F16_REFERENCE) != 0;
    const bool out_f16 = (flags & YUUKA_OP_FLAG_MOE_OUT_F16) != 0;
    switch (dtype) {
        case YUUKA_DTYPE_Q4_K:
            return launch_down<YUUKA_DTYPE_Q4_K>(out, act, down_exps, counts,
                                                 assign_rows, assign_slots, experts,
                                                 used, hidden, ffn, ffn_row_bytes,
                                                 offsets, stream, reference, out_f16);
        case YUUKA_DTYPE_Q5_K:
            return launch_down<YUUKA_DTYPE_Q5_K>(out, act, down_exps, counts,
                                                 assign_rows, assign_slots, experts,
                                                 used, hidden, ffn, ffn_row_bytes,
                                                 offsets, stream, reference, out_f16);
        case YUUKA_DTYPE_Q6_K:
            return launch_down<YUUKA_DTYPE_Q6_K>(out, act, down_exps, counts,
                                                 assign_rows, assign_slots, experts,
                                                 used, hidden, ffn, ffn_row_bytes,
                                                 offsets, stream, reference, out_f16);
        default:
            return launch_down<YUUKA_DTYPE_Q8_0>(out, act, down_exps, counts,
                                                 assign_rows, assign_slots, experts,
                                                 used, hidden, ffn, ffn_row_bytes,
                                                 offsets, stream, reference, out_f16);
    }
}

} // namespace yuuka
