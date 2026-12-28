#ifndef YUUKA_TYPES_H
#define YUUKA_TYPES_H

/* Constants shared by the public C ABI header (yuuka_hip.h, same directory)
 * and the device translation units.
 *
 * The device headers include this file instead of the ABI header, so a change
 * to the declarations, handles or host-side helpers in yuuka_hip.h no longer
 * recompiles every kernel translation unit. It lives next to yuuka_hip.h
 * because yuuka_hip.h includes it and must stay self-contained for cgo and for
 * an installed copy of the ABI header. The values below are part of the
 * ABI contract: changing one is an ABI change and must bump
 * YUUKA_HIP_ABI_VERSION together with the matching Go binding.
 */

#include <stdint.h>

typedef enum yuuka_status {
    YUUKA_OK = 0,
    YUUKA_ERR_INVALID_ARGUMENT = 1,
    YUUKA_ERR_UNSUPPORTED = 2,
    YUUKA_ERR_DEVICE = 3,
    YUUKA_ERR_ALLOCATION = 4,
    YUUKA_ERR_INTERNAL = 5
} yuuka_status;

/* Output activation for gated RMSNorm and recurrent operators. */
#define YUUKA_GATE_SILU 0u
#define YUUKA_GATE_SIGMOID 1u

#define YUUKA_QSA_DECODE_SPLITS 16u

/* Packed weight dtypes, numbered as GGML ggml_type values so a GGUF type maps
 * to a plan dtype without a lookup table. */
typedef enum yuuka_dtype {
    YUUKA_DTYPE_F32 = 0,
    YUUKA_DTYPE_F16 = 1,
    YUUKA_DTYPE_Q4_0 = 2,
    YUUKA_DTYPE_Q5_0 = 6,
    YUUKA_DTYPE_Q8_0 = 8,
    YUUKA_DTYPE_Q4_K = 12,
    YUUKA_DTYPE_Q5_K = 13,
    YUUKA_DTYPE_Q6_K = 14,
    /* IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S, IQ3_XXS, IQ1_M and Q2_0 are MoE/dequant only. */
    YUUKA_DTYPE_IQ2_XXS = 16,
    YUUKA_DTYPE_IQ2_XS = 17,
    YUUKA_DTYPE_IQ3_XXS = 18,
    YUUKA_DTYPE_IQ4_NL = 20,
    YUUKA_DTYPE_IQ3_S = 21,
    YUUKA_DTYPE_IQ2_S = 22,
    YUUKA_DTYPE_IQ4_XS = 23,
    YUUKA_DTYPE_IQ1_M = 29,
    YUUKA_DTYPE_BF16 = 30,
    YUUKA_DTYPE_Q2_0 = 42
} yuuka_dtype;

#define YUUKA_OP_FLAG_TAIL 0x1u
#define YUUKA_OP_FLAG_PREFILL_BLAS 0x2u
// Forces the tiled paged prefill attention kernel where the FP16 MMA kernel
// would otherwise be selected. Validation and measurement only.
#define YUUKA_OP_FLAG_PREFILL_ATTENTION_TILED 0x4u
// Explicit split-count field written by the Go planner; zero is the
// single-pass route (not an automatic policy lookup).
#define YUUKA_OP_FLAG_PREFILL_SPLIT_MASK 0x18u
#define YUUKA_OP_FLAG_PREFILL_SPLIT_1 0x08u
#define YUUKA_OP_FLAG_PREFILL_SPLIT_2 0x10u
#define YUUKA_OP_FLAG_PREFILL_SPLIT_4 0x18u
// BF16 GEMM reserves n[3] writable bytes starting at off[3].
#define YUUKA_OP_FLAG_BF16_SCRATCH 0x20u
// Compact Q8 intermediate activations between MoE gate/up and down.
#define YUUKA_OP_FLAG_MOE_COMPACT_ACT 0x40u
// BF16 MoE down output / reduce input storage.
#define YUUKA_OP_FLAG_MOE_OUT_BF16 0x80u
// HC_UP_READ_MIX reads buf2 as BF16 normalized values instead of FP32.
#define YUUKA_OP_FLAG_HC_NORM_BF16 0x100u
/* HC norm writes one FP32 scale per (row,stream) to buf[8] instead of the
 * FP32 norm matrix; the mix consumer reconstructs each lane. HC up/mix reads
 * residual (buf[5]), scales (buf[6]) and the stream norm weights (buf[7]). */
#define YUUKA_OP_FLAG_HC_NORM_SCALES 0x200u
/* Set only on BF16_HC_PACKED GEMM at M=512. The preceding HC_NORM or
 * HC_WRITE_NORM must write the same activation span and provide FP32 norm
 * or reconstruction scales with fused injection. On successful append the
 * plan marks that producer to write the group-of-16 packed BF16 layout.
 * The activation span is reserved for this GEMM until overwritten. */
#define YUUKA_OP_FLAG_HC_PACKED_INPUT 0x400u
// Forces the untyped selected-expert decode kernels for K-quant experts.
// Validation and measurement only; the typed span decode is the default.
#define YUUKA_OP_FLAG_MOE_SELECTED_FP32 0x800u
// HC_NORM / HC_WRITE_NORM fused injection reads Q8_0 weights instead of BF16.
#define YUUKA_OP_FLAG_HC_INJECT_Q8 0x1000u
/* _MOE_GATE_UP (route YUUKA_ROUTE_MOE_F16) / _MOE_DOWN (route YUUKA_ROUTE_MOE_F16) run the LDS weight-block reference route
 * instead of the register-resident production route. Bit-exactness oracle and
 * A/B measurement only; no production session sets it. */
#define YUUKA_OP_FLAG_MOE_F16_REFERENCE 0x2000u
/* _MOE_DOWN (route YUUKA_ROUTE_MOE_F16) writes its [rows*used, hidden] output as F16 instead of FP32.
 * The F16 rows are the round-to-nearest image of the FP32 rows. */
#define YUUKA_OP_FLAG_MOE_OUT_F16 0x4000u
/* GEMM path F16_128 reads buf1 as a pre-converted F16 activation copy of
 * n[2] * n[0] halves instead of FP32. The cast is bit-identical to the
 * kernel's in-tile FP32 conversion, so the route does not change the result. */
#define YUUKA_OP_FLAG_F16_ACT 0x8000u
/* QSA_ATTENTION keeps the single-row sparse tile for the 8:1 group instead of
 * the four-query packed tile. A/B measurement only; no production session
 * sets it. */
#define YUUKA_OP_FLAG_QSA_SINGLE_ROW 0x10000u
/* GEMM path F16_128 fuses the gated delta-net four-tap depthwise convolution
 * into the epilogue. buf[3] receives the raw rows of each 32-token tile's first
 * and last three tokens, buf[4] holds n[1]*4 FP32 taps in [channel][tap]
 * order, and buf[2] receives the convolved rows. The convolution arithmetic is
 * the standalone kernel's, so the fused and split routes are bit-identical.
 * Requires F16_ACT, the 256-channel/512-thread tile, n[1]%4 == 0, and 16-byte
 * aligned buf[2]/buf[3]/buf[4] offsets. */
#define YUUKA_OP_FLAG_SSM_CONV 0x20000u
/* RECURRENT_CHUNK reads buf[2] as the fused projection's output: every row is
 * already convolved and gated except the first three of each 32-token tile,
 * which stay raw for the boundary pass. The op skips the standalone
 * convolution, patches those tiles from buf[2] and buf[0], then updates the
 * carry state from the raw rows and runs the recurrence. buf[2] and buf[11]
 * must be 16-byte aligned and u[0] must be 4. */
#define YUUKA_OP_FLAG_SSM_CONV_APPLIED 0x40000u
/* MOE_ROUTE with compact offsets writes buckets padded to 16 rows (padding
 * entries have rows and slots -1 and weights 0) and emits F16 WMMA work-tile
 * descriptors into buf[9]; _MOE_GATE_UP (route YUUKA_ROUTE_MOE_F16) and _MOE_DOWN (route YUUKA_ROUTE_MOE_F16) consume the padded
 * buckets and the descriptor buffer in buf[7]. The unpadded form remains the
 * bit-exactness oracle and the A/B arm. */
#define YUUKA_OP_FLAG_MOE_F16_TILES 0x80000u
/* MOE_ROUTE runs the legacy one-thread-per-expert ordered scatter instead of
 * the warp-per-expert ordered scatter. A/B measurement only. */
#define YUUKA_OP_FLAG_MOE_LEGACY_SCATTER 0x100000u
/* GEMM path AUTO or WMMA with F32 2048->256 weights keeps the legacy 64x64
 * FP32 router tile at every row count instead of the wide 104x256 tile from
 * 256 rows. A/B measurement only; both tiles are bit-identical. */
#define YUUKA_OP_FLAG_F32_ROUTER_LEGACY 0x200000u

/* The F32 GEMM path's u[2] kernel form. It must be explicit: 0 is rejected.
 * SCALAR is the dense scalar kernel and serves every shape. The three tile
 * forms serve only the measured 2048->256 router cell with
 * 1..YUUKA_F32_ROUTER_MAX_ROWS rows and 16-byte aligned weights and
 * activations: TILE64_ROW_FIRST and TILE64_COLUMN_FIRST are the 64x64 tile
 * with the row-major and column-major grid order, and WIDE104 is the wide
 * 104x256 tile, which needs at least YUUKA_F32_ROUTER_WIDE_MIN_ROWS rows. The
 * measured default is WIDE104 from YUUKA_F32_ROUTER_WIDE_MIN_ROWS rows,
 * TILE64_ROW_FIRST up to YUUKA_F32_ROUTER_ORDER_ROWS rows, and
 * TILE64_COLUMN_FIRST above it; YUUKA_OP_FLAG_F32_ROUTER_LEGACY keeps the
 * 64x64 tile for the whole range. */
#define YUUKA_F32_SCHEDULE_SCALAR 1u
#define YUUKA_F32_SCHEDULE_TILE64_ROW_FIRST 2u
#define YUUKA_F32_SCHEDULE_TILE64_COLUMN_FIRST 3u
#define YUUKA_F32_SCHEDULE_WIDE104 4u
#define YUUKA_F32_ROUTER_MAX_ROWS 16384u
#define YUUKA_F32_ROUTER_WIDE_MIN_ROWS 256u
#define YUUKA_F32_ROUTER_ORDER_ROWS 512u
/* GEMM path F16_128 with F16_ACT applies the QSA query or indexer head
 * preparation in the production 256-channel, 512-thread epilogue. buf[3]
 * holds the FP32 head norm weights [head_dim]; n[3]=head_dim,
 * n[4]=head_stride, n[5]=rot_dim; f[0]=eps, f[1]=rope_base, and f[2] is the
 * non-negative token displacement stored as an exact integer. Active head
 * segments (the first head_dim columns of each head_stride) are normalized and
 * rotated; the remaining columns are stored unchanged. u[2] and u[3] must be
 * zero. The epilogue matches RMSNORM_HEADS route BATCH plus ROPE route BATCH
 * bit for bit, and the plan execution position supplies the RoPE base row. */
#define YUUKA_OP_FLAG_ATTN_NORM_ROPE 0x400000u
/* GEMM path F16_128 with F16_ACT writes the projection directly to a paged KV
 * pool: buf[2] pool, buf[3] int32 block table. With ATTN_NORM_ROPE also set
 * (the key projection) buf[4] holds FP32 head norm weights and
 * n[3]=head_dim, n[4]=rot_dim, n[5]=block_size; head_stride equals head_dim.
 * Without ATTN_NORM_ROPE (the value projection) n[3] and n[4] must be zero.
 * In both cases u[2]=capacity, u[3]=pool dtype (F32, F16, or Q8_0), and f[2]
 * is the non-negative integer token displacement. The paged row mapping and
 * storage/quantization match KV_WRITE route PAGED_BATCH and QSA key
 * preparation bit for bit. Position + displacement + batch must not exceed
 * capacity at execution. */
#define YUUKA_OP_FLAG_ATTN_KV_STORE 0x800000u
/* GEMM_SWIGLU writes its FP32 SwiGLU result as F16 into buf[2] instead of
 * FP32. The conversion is the round-to-nearest image of the FP32 result, so a
 * following wide F16 projection can consume it without a cast pass. buf[0] and
 * buf[1] remain the gate and up weights and buf[2] the F16 output. */
#define YUUKA_OP_FLAG_SWIGLU_OUT_F16 0x1000000u
/* SILU_MUL writes its FP32 SiLU(gate)*up result as F16 into buf[2] instead of
 * FP32. The conversion is the round-to-nearest image, matching CAST_F16. */
#define YUUKA_OP_FLAG_SILU_OUT_F16 0x2000000u
/* GEMM path MMQ with Q8_0 weights reads buf[1] as the tiled Q8 activation
 * layout instead of row-major Q8_1 digits plus scales: one 576-byte tile per
 * (16-token tile, 32-value K block), holding two 256-byte WMMA-fragment-order
 * halves followed by 16 FP32 token scales. buf[3] must be null. The default
 * consumer is the W8A8 blocked kernel. */
#define YUUKA_OP_FLAG_MMQ_TILED_ACT 0x4000000u
/* With YUUKA_OP_FLAG_MMQ_TILED_ACT, keeps the legacy direct Q8_0 tile for A/B
 * measurement instead of the W8A8 blocked kernel. Both produce bit-identical
 * FP32 output. */
#define YUUKA_OP_FLAG_MMQ_TILED_LEGACY 0x8000000u
/* With YUUKA_OP_FLAG_MMQ_TILED_ACT, writes one F16 value per output element
 * holding round-to-nearest silu(v * f[0]) where v is the FP32 GEMM result.
 * The bytes match HC_SCALE_SILU followed by CAST_F16. Requires Q8_0 weights,
 * n_in%128 and n_out%128 == 0, 16-byte aligned output, and at least 96 rows.
 * Mutually exclusive with YUUKA_OP_FLAG_MMQ_TILED_LEGACY. */
#define YUUKA_OP_FLAG_MMQ_SILU_F16 0x10000000u
/* QUANT_Q8_1, SILU_MUL_QUANT_Q8_1, HC_NORM_QUANT_Q8, HC_WRITE_NORM_QUANT_Q8,
 * and MOE_REDUCE_HC_COMBINE_Q8 write the 576-byte tiled Q8 layout into their
 * digit destination instead of row-major Q8_1 digits plus block scales. The
 * scale buffer must still be a valid buffer of the row-major size but is not
 * written. The tiled destination needs 16-byte alignment and the tiled layout
 * byte size. */
#define YUUKA_OP_FLAG_Q8_TILED_OUT 0x20000000u
/* HC_UP_READ_MIX_Q8 reads buf[1] as F16 low-rank rows instead of FP32. The
 * F16 values are the round-to-nearest image of the FP32 rows the split route
 * would consume, so the up/read-mix result is bit-identical. */
#define YUUKA_OP_FLAG_HC_INPUT_F16 0x40000000u
/* _MOE_GATE_UP (route YUUKA_ROUTE_MOE_F16) / _MOE_DOWN (route YUUKA_ROUTE_MOE_F16) with YUUKA_OP_FLAG_MOE_F16_TILES run the
 * wide 512-thread output tile: 128 gate plus 128 up channels or 256 down
 * channels per workgroup. The per-wave accumulator tile and K order are
 * unchanged, so the wide route is bit-identical to the 256-thread tiled route.
 * It requires 256-aligned down widths and is the measured gfx1151 default;
 * Options.DisableMoEF16Wide keeps the narrow route for A/B measurement. */
#define YUUKA_OP_FLAG_MOE_F16_WIDE 0x80000000u

/* Tiled Q8 activation layout shared by the dense Q8_0 projections. Each
 * (16-token tile, 32-value K block) tile is 576 bytes: 16 tokens x 16 bytes
 * for the first 16 K values at offset 0, 16 tokens x 16 bytes for the second
 * 16 K values at offset 256, and 16 FP32 token scales at offset 512. Tiles are
 * ordered token-tile-major, then K block. */
#define YUUKA_Q8_TILED_TOKENS 16u
#define YUUKA_Q8_TILED_BYTES 576u
#define YUUKA_Q8_TILED_SCALE_OFFSET 512u

static inline int yuuka_q8_tiled_bytes(uint64_t rows, uint64_t width,
                                        uint64_t * out) {
    if (rows == 0 || width == 0 || width % 32u != 0 || out == NULL) {
        return 0;
    }
    const uint64_t tiles = (rows + YUUKA_Q8_TILED_TOKENS - 1u) /
                           YUUKA_Q8_TILED_TOKENS;
    const uint64_t blocks = width / 32u;
    if (tiles > UINT64_MAX / blocks) {
        return 0;
    }
    const uint64_t total = tiles * blocks;
    if (total > UINT64_MAX / YUUKA_Q8_TILED_BYTES) {
        return 0;
    }
    *out = total * YUUKA_Q8_TILED_BYTES;
    return 1;
}

#endif /* YUUKA_TYPES_H */
