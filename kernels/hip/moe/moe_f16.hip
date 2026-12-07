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
// Layout notes (verified against the gfx11 WMMA operand contract):
//   - one 16x16x16 F16 operand holds 16 F16 values per lane: the lane's row
//     (lane % 16) contributes the K8 half at 8 * (lane / 16) first, then the
//     other K8 half;
//   - the C fragment holds eight F32 values per lane: C[2*i + lane/16][lane%16].
//
// A wave packs eight gate channels (B rows 0..7) and eight up channels (rows
// 8..15) into one B fragment, so one WMMA multiplies both projections. The
// gate lane and the up lane of the same channel exchange their C values with
// shfl_xor(8), evaluate silu(gate) * up, and stage the F16 result for a
// coalesced write in compact assignment order.
//
// Every weight value is decoded exactly once per tile: the lower half-wave
// decodes the first K8 half of its row and the upper half-wave the second, and
// the two halves exchange the packed F16 words before the WMMA. Q4_K and Q5_K
// apply their block scale and minimum in F32 once per 32-value group; Q6_K and
// Q8_0 apply their scale once per 16- or 32-value group. The result is rounded
// to F16 once, which is the only weight rounding the route introduces.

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
constexpr int kStepK = 32;

// The gate/up and down kernels cache one 256-value weight block of their 128
// channels in LDS when the packed row stride is a multiple of 16 bytes
// (Q4_K/Q5_K). The GGUF row layout is then read once per block with
// fully coalesced 16-byte loads instead of one strided 8-byte load per lane per
// K stage, which is the measured difference between the on-the-fly decode
// running at ~70 GB/s and the device read rate.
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
            *reinterpret_cast<uint4 *>(
                tile + int64_t(row) * kB + vec * 16) = value;
        }
    }
}

using F16Operand = _Float16 __attribute__((ext_vector_type(16)));
using F16Accum = float __attribute__((ext_vector_type(8)));
using F16Words = uint32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
    const __half2 pair = __floats2half2_rn(lo, hi);
    return __builtin_bit_cast(uint32_t, pair);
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
template <bool kBySlot>
__device__ __forceinline__ void stage_f16_activations(
    uint4 * tile, const uint16_t * src, const int32_t * assign_rows,
    int64_t bucket, int a0, int take, int64_t n_in, int64_t k0) {
    constexpr int kSpans = kStepK / 8;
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
__device__ __forceinline__ void compute_stage(
    F16Accum (&accs)[kTokenTiles], const uint4 * act, const F16Operand * op,
    int live, int lane) {
    // Slice outer, token tile inner: the eight accumulators are independent, so
    // consecutive WMMA instructions do not wait on each other's results.
    #pragma unroll
    for (int s = 0; s < kStepK / 16; ++s) {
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

// operand_from_halves builds the B fragment from the lane's own K8 half and the
// partner half-wave's words.
__device__ __forceinline__ F16Operand operand_from_halves(
    const uint32_t own[4], const uint32_t other[4]) {
    const F16Words words{own[0], own[1], own[2], own[3],
                         other[0], other[1], other[2], other[3]};
    return __builtin_bit_cast(F16Operand, words);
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
template <uint32_t DType>
__device__ __forceinline__ void decode_gate_up_weights(
    F16Operand op[kStepK / 16], const uint8_t * wblock, const uint8_t * gate_w,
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
    for (int s = 0; s < kStepK / 16; ++s) {
        uint32_t own[4];
        uint32_t other[4];
        decode_span8_words<DType>(source, kbase + 16 * s + 8 * half, own);
        gather_partner(own, other);
        op[s] = operand_from_halves(own, other);
    }
}

// decode_down_weights decodes the K16 slices of one K stage for this wave's
// 16 output channels.
template <uint32_t DType>
__device__ __forceinline__ void decode_down_weights(
    F16Operand op[kStepK / 16], const uint8_t * wblock, const uint8_t * down_w,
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
    for (int s = 0; s < kStepK / 16; ++s) {
        uint32_t own[4];
        uint32_t other[4];
        decode_span8_words<DType>(source, kbase + 16 * s + 8 * half, own);
        gather_partner(own, other);
        op[s] = operand_from_halves(own, other);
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

// write_down_tile stages the F32 down rows of one 16-row subtile and writes
// them to (assignment row, slot) order for the existing reduce-add.
__device__ __forceinline__ void write_down_tile(
    float * out, float * stage, const F16Accum &acc, int t, int take,
    int64_t bucket, int a0, int n0, int n_out, int used,
    const int32_t * assign_rows, const int32_t * assign_slots, int wave, int lane) {
    const int half = lane >> 4;
    const int col = lane & 15;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int token = 2 * i + half;
        stage[token * kDownStride + 16 * wave + col] = acc[i];
    }
    __syncthreads();
    constexpr int kVecs = kTokenFrag * (kDownChannels / 4);
    for (int idx = threadIdx.x; idx < kVecs; idx += kThreads) {
        const int token = idx / (kDownChannels / 4);
        const int col4 = idx % (kDownChannels / 4);
        const int row = t * kTokenFrag + token;
        if (row < take) {
            const int64_t j = bucket + a0 + row;
            const int64_t dst =
                (int64_t(assign_rows[j]) * used + assign_slots[j]) * n_out + n0;
            reinterpret_cast<uint4 *>(out + dst)[col4] =
                reinterpret_cast<const uint4 *>(stage + token * kDownStride)[col4];
        }
    }
    __syncthreads();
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
    const int n0 = blockIdx.x * kOutChannels;

    __shared__ __align__(16) uint4 act[2][kTokenTile * (kStepK / 8)];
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
        stage_f16_activations<false>(act[0], norm, assign_rows, bucket, a0, cnt,
                                     n_in, 0);
        __syncthreads();
        F16Operand op[2][kStepK / 16];
        decode_gate_up_weights<DType>(op[0], wblock, gate_w, up_w, row_bytes,
                                      expert_stride, n0, wave, lane, 0);
        for (int k0 = 0; k0 < n_in; k0 += 2 * kStepK) {
            stage_f16_activations<false>(act[1], norm, assign_rows, bucket, a0, cnt,
                                         n_in, k0 + kStepK);
            decode_gate_up_weights<DType>(op[1], wblock, gate_w, up_w, row_bytes,
                                          expert_stride, n0, wave, lane, k0 + kStepK);
            compute_stage(accs, act[0], op[0], live, lane);
            __syncthreads();
            if (k0 + 2 * kStepK < n_in) {
                const bool new_block =
                    has_wblock<DType>() && ((k0 + 2 * kStepK) & 255) == 0;
                if (new_block) {
                    load_gate_up_wblock<DType>(wblock, gate_w, up_w, expert_stride,
                                               n0, row_bytes,
                                               (k0 + 2 * kStepK) / 256);
                }
                stage_f16_activations<false>(act[0], norm, assign_rows, bucket, a0,
                                             cnt, n_in, k0 + 2 * kStepK);
                if (new_block) {
                    __syncthreads();
                }
                decode_gate_up_weights<DType>(op[0], wblock, gate_w, up_w, row_bytes,
                                              expert_stride, n0, wave, lane,
                                              k0 + 2 * kStepK);
            }
            compute_stage(accs, act[1], op[1], live, lane);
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

template <uint32_t DType>
__global__ void moe_down_f16_kernel(
    float * out, const uint16_t * act_in, const uint8_t * down_w,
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

    __shared__ __align__(16) uint4 act[2][kTokenTile * (kStepK / 8)];
    __shared__ __align__(16) uint8_t wblock[wblock_bytes<DType>()];
    __shared__ __align__(16) float stage[kTokenFrag * kDownStride];

    for (int a0 = 0; a0 < take; a0 += kTokenTile) {
        const int cnt = take - a0 < kTokenTile ? take - a0 : kTokenTile;
        const int live = (cnt + kTokenFrag - 1) / kTokenFrag;
        F16Accum accs[kTokenTiles]{};
        if constexpr (has_wblock<DType>()) {
            load_down_wblock<DType>(wblock, down_w, expert_stride, n0, row_bytes, 0);
        }
        stage_f16_activations<true>(act[0], act_in, assign_rows, bucket, a0, cnt,
                                    n_in, 0);
        __syncthreads();
        F16Operand op[2][kStepK / 16];
        decode_down_weights<DType>(op[0], wblock, down_w, row_bytes, expert_stride,
                                   n0, threadIdx.x / 32, lane, 0);
        for (int k0 = 0; k0 < n_in; k0 += 2 * kStepK) {
            stage_f16_activations<true>(act[1], act_in, assign_rows, bucket, a0,
                                        cnt, n_in, k0 + kStepK);
            decode_down_weights<DType>(op[1], wblock, down_w, row_bytes,
                                       expert_stride, n0, threadIdx.x / 32, lane,
                                       k0 + kStepK);
            compute_stage(accs, act[0], op[0], live, lane);
            __syncthreads();
            if (k0 + 2 * kStepK < n_in) {
                const bool new_block =
                    has_wblock<DType>() && ((k0 + 2 * kStepK) & 255) == 0;
                if (new_block) {
                    load_down_wblock<DType>(wblock, down_w, expert_stride, n0,
                                            row_bytes, (k0 + 2 * kStepK) / 256);
                }
                stage_f16_activations<true>(act[0], act_in, assign_rows, bucket, a0,
                                            cnt, n_in, k0 + 2 * kStepK);
                if (new_block) {
                    __syncthreads();
                }
                decode_down_weights<DType>(op[0], wblock, down_w, row_bytes,
                                           expert_stride, n0, threadIdx.x / 32,
                                           lane, k0 + 2 * kStepK);
            }
            compute_stage(accs, act[1], op[1], live, lane);
            __syncthreads();
        }
        #pragma unroll
        for (int t = 0; t < kTokenTiles; ++t) {
            if (t < live) {
                write_down_tile(out, stage, accs[t], t, cnt, bucket, a0, n0,
                                n_out, used, assign_rows, assign_slots,
                                threadIdx.x / 32, lane);
            }
        }
    }
}

template <uint32_t DType>
int launch_gate_up(void * out, const uint16_t * norm, const void * gate_exps,
                   const void * up_exps, const int32_t * counts,
                   const int32_t * assign_rows, int experts, int hidden,
                   int ffn, uint64_t row_bytes, const int32_t * offsets,
                   hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>(ffn / kOutChannels),
                    static_cast<unsigned>(experts));
    moe_gate_up_pair_f16_kernel<DType><<<grid, kThreads, 0, stream>>>(
        static_cast<uint16_t *>(out), norm, static_cast<const uint8_t *>(gate_exps),
        static_cast<const uint8_t *>(up_exps), row_bytes, counts, assign_rows,
        hidden, ffn, offsets);
    return hipPeekAtLastError() == hipSuccess ? YUUKA_OK : YUUKA_ERR_DEVICE;
}

template <uint32_t DType>
int launch_down(void * out, const uint16_t * act, const void * down_exps,
                const int32_t * counts, const int32_t * assign_rows,
                const int32_t * assign_slots, int experts, int used, int hidden,
                int ffn, uint64_t row_bytes, const int32_t * offsets,
                hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>(hidden / kDownChannels),
                    static_cast<unsigned>(experts));
    moe_down_f16_kernel<DType><<<grid, kThreads, 0, stream>>>(
        static_cast<float *>(out), act, static_cast<const uint8_t *>(down_exps),
        row_bytes, counts, assign_rows, assign_slots, ffn, hidden, used, offsets);
    return hipPeekAtLastError() == hipSuccess ? YUUKA_OK : YUUKA_ERR_DEVICE;
}

bool f16_expert_dtype(uint32_t dtype) {
    return dtype == YUUKA_DTYPE_Q4_K || dtype == YUUKA_DTYPE_Q5_K ||
           dtype == YUUKA_DTYPE_Q6_K || dtype == YUUKA_DTYPE_Q8_0;
}

} // namespace

namespace yuuka {

int launch_moe_gate_up_f16(const uint16_t * norm, const void * gate_exps,
                           const void * up_exps, const int32_t * counts,
                           const int32_t * assign_rows, uint16_t * out,
                           int rows, int experts, int used, int hidden, int ffn,
                           uint64_t hidden_row_bytes, uint32_t dtype,
                           const int32_t * offsets, hipStream_t stream) {
    if (norm == nullptr || gate_exps == nullptr || up_exps == nullptr ||
        counts == nullptr || assign_rows == nullptr || out == nullptr ||
        offsets == nullptr || rows <= 0 || experts <= 0 || used <= 0 ||
        hidden <= 0 || ffn <= 0 || hidden % kStepK != 0 ||
        ffn % kOutChannels != 0 ||
        hidden_row_bytes != yuuka_packed_row_bytes(dtype, uint64_t(hidden)) ||
        !f16_expert_dtype(dtype) || hidden % 256 != 0) {
        return YUUKA_ERR_INVALID_ARGUMENT;
    }
    switch (dtype) {
        case YUUKA_DTYPE_Q4_K:
            return launch_gate_up<YUUKA_DTYPE_Q4_K>(out, norm, gate_exps, up_exps,
                                                    counts, assign_rows, experts,
                                                    hidden, ffn, hidden_row_bytes,
                                                    offsets, stream);
        case YUUKA_DTYPE_Q5_K:
            return launch_gate_up<YUUKA_DTYPE_Q5_K>(out, norm, gate_exps, up_exps,
                                                    counts, assign_rows, experts,
                                                    hidden, ffn, hidden_row_bytes,
                                                    offsets, stream);
        case YUUKA_DTYPE_Q6_K:
            return launch_gate_up<YUUKA_DTYPE_Q6_K>(out, norm, gate_exps, up_exps,
                                                    counts, assign_rows, experts,
                                                    hidden, ffn, hidden_row_bytes,
                                                    offsets, stream);
        default:
            return launch_gate_up<YUUKA_DTYPE_Q8_0>(out, norm, gate_exps, up_exps,
                                                    counts, assign_rows, experts,
                                                    hidden, ffn, hidden_row_bytes,
                                                    offsets, stream);
    }
}

int launch_moe_down_f16(const uint16_t * act, const void * down_exps,
                        const int32_t * counts, const int32_t * assign_rows,
                        const int32_t * assign_slots, void * out, int rows,
                        int experts, int used, int hidden, int ffn,
                        uint64_t ffn_row_bytes, uint32_t dtype,
                        const int32_t * offsets, hipStream_t stream) {
    if (act == nullptr || down_exps == nullptr || counts == nullptr ||
        assign_rows == nullptr || assign_slots == nullptr || out == nullptr ||
        offsets == nullptr || rows <= 0 || experts <= 0 || used <= 0 ||
        hidden <= 0 || ffn <= 0 || ffn % kStepK != 0 ||
        hidden % kDownChannels != 0 ||
        ffn_row_bytes != yuuka_packed_row_bytes(dtype, uint64_t(ffn)) ||
        !f16_expert_dtype(dtype) || ffn % 256 != 0) {
        return YUUKA_ERR_INVALID_ARGUMENT;
    }
    switch (dtype) {
        case YUUKA_DTYPE_Q4_K:
            return launch_down<YUUKA_DTYPE_Q4_K>(out, act, down_exps, counts,
                                                 assign_rows, assign_slots, experts,
                                                 used, hidden, ffn, ffn_row_bytes,
                                                 offsets, stream);
        case YUUKA_DTYPE_Q5_K:
            return launch_down<YUUKA_DTYPE_Q5_K>(out, act, down_exps, counts,
                                                 assign_rows, assign_slots, experts,
                                                 used, hidden, ffn, ffn_row_bytes,
                                                 offsets, stream);
        case YUUKA_DTYPE_Q6_K:
            return launch_down<YUUKA_DTYPE_Q6_K>(out, act, down_exps, counts,
                                                 assign_rows, assign_slots, experts,
                                                 used, hidden, ffn, ffn_row_bytes,
                                                 offsets, stream);
        default:
            return launch_down<YUUKA_DTYPE_Q8_0>(out, act, down_exps, counts,
                                                 assign_rows, assign_slots, experts,
                                                 used, hidden, ffn, ffn_row_bytes,
                                                 offsets, stream);
    }
}

} // namespace yuuka
