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
    /* IQ2_XXS, IQ2_S, IQ3_S, IQ3_XXS and Q2_0 are MoE/dequant only. */
    YUUKA_DTYPE_IQ2_XXS = 16,
    YUUKA_DTYPE_IQ3_XXS = 18,
    YUUKA_DTYPE_IQ4_NL = 20,
    YUUKA_DTYPE_IQ3_S = 21,
    YUUKA_DTYPE_IQ2_S = 22,
    YUUKA_DTYPE_IQ4_XS = 23,
    YUUKA_DTYPE_BF16 = 30,
    YUUKA_DTYPE_Q2_0 = 42
} yuuka_dtype;

#define YUUKA_OP_FLAG_TAIL 0x1u
#define YUUKA_OP_FLAG_PREFILL_BLAS 0x2u
// Forces the tiled paged prefill attention kernel where the FP16 MMA kernel
// would otherwise be selected. Validation and measurement only.
#define YUUKA_OP_FLAG_PREFILL_ATTENTION_TILED 0x4u
// These values are mutually exclusive choices in the split-count field.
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
/* MOE_GATE_UP_F16 / MOE_DOWN_F16 run the LDS weight-block reference route
 * instead of the register-resident production route. Bit-exactness oracle and
 * A/B measurement only; no production session sets it. */
#define YUUKA_OP_FLAG_MOE_F16_REFERENCE 0x2000u
/* MOE_DOWN_F16 writes its [rows*used, hidden] output as F16 instead of FP32.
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

#endif /* YUUKA_TYPES_H */
