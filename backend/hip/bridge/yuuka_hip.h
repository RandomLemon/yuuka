#ifndef YUUKA_HIP_H
#define YUUKA_HIP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define YUUKA_HIP_ABI_VERSION 31

/* Output activation for gated RMSNorm and recurrent operators. */
#define YUUKA_GATE_SILU 0u
#define YUUKA_GATE_SIGMOID 1u

#define YUUKA_QSA_DECODE_SPLITS 16u

#if defined(_WIN32)
#define YUUKA_API __declspec(dllexport)
#elif defined(__GNUC__)
#define YUUKA_API __attribute__((visibility("default")))
#else
#define YUUKA_API
#endif

/* Opaque handles. Ownership is documented per function. */
typedef struct yuuka_device yuuka_device;
typedef struct yuuka_buffer yuuka_buffer;
typedef struct yuuka_stream yuuka_stream;
typedef struct yuuka_event yuuka_event;

typedef enum yuuka_status {
    YUUKA_OK = 0,
    YUUKA_ERR_INVALID_ARGUMENT = 1,
    YUUKA_ERR_UNSUPPORTED = 2,
    YUUKA_ERR_DEVICE = 3,
    YUUKA_ERR_ALLOCATION = 4,
    YUUKA_ERR_INTERNAL = 5
} yuuka_status;

typedef struct yuuka_device_info {
    char name[256];
    char gcn_arch[64];
    char hip_version[64];
    uint64_t total_memory;
    uint32_t compute_units;
    uint32_t clock_mhz;
    int32_t pci_domain;
    int32_t pci_bus;
    int32_t pci_device;
    /* True only if this device and native build support packed HC down. */
    uint32_t packed_hc_down_bf16;
} yuuka_device_info;

/* Returns the ABI version compiled into the shared library. */
YUUKA_API uint32_t yuuka_abi_version(void);

/* Returns a thread-local message for the most recent failed call. */
YUUKA_API const char * yuuka_last_error(void);

/* Opens device index and returns a handle owned by the caller. */
YUUKA_API yuuka_status yuuka_device_open(int32_t index, yuuka_device ** out);
YUUKA_API void yuuka_device_close(yuuka_device * dev);
YUUKA_API yuuka_status yuuka_device_info_get(const yuuka_device * dev, yuuka_device_info * info);

/* Device allocations are owned by the caller and freed exactly once. */
YUUKA_API yuuka_status yuuka_buffer_alloc(yuuka_device * dev, uint64_t bytes, yuuka_buffer ** out);
YUUKA_API void yuuka_buffer_free(yuuka_buffer * buf);
YUUKA_API uint64_t yuuka_buffer_size(const yuuka_buffer * buf);
YUUKA_API void * yuuka_buffer_ptr(const yuuka_buffer * buf);

/* Explicit stream and event objects. Events are single-use completion signals. */
YUUKA_API yuuka_status yuuka_stream_create(yuuka_device * dev, yuuka_stream ** out);
YUUKA_API void yuuka_stream_destroy(yuuka_stream * stream);
YUUKA_API yuuka_status yuuka_stream_synchronize(yuuka_stream * stream);
YUUKA_API yuuka_status yuuka_event_create(yuuka_device * dev, yuuka_event ** out);
YUUKA_API void yuuka_event_destroy(yuuka_event * event);
YUUKA_API yuuka_status yuuka_event_wait(yuuka_event * event);

/* Host transfers are synchronous with respect to the host buffer. */
YUUKA_API yuuka_status yuuka_memcpy_h2d(yuuka_buffer * dst, const void * src, uint64_t bytes);
YUUKA_API yuuka_status yuuka_memcpy_d2h(void * dst, const yuuka_buffer * src, uint64_t bytes);
YUUKA_API yuuka_status yuuka_memcpy_d2h_at(void * dst, const yuuka_buffer * src,
                                           uint64_t offset, uint64_t bytes);
YUUKA_API yuuka_status yuuka_memset(yuuka_stream * stream, yuuka_buffer * dst, int value, uint64_t bytes);

/* Asynchronous device-to-device copy on stream. Offsets and length must fit
 * both buffers. Used to give a request a private prefix block. */
YUUKA_API yuuka_status yuuka_buffer_copy(yuuka_stream * stream,
                                yuuka_buffer * dst, uint64_t dst_offset,
                                const yuuka_buffer * src, uint64_t src_offset,
                                uint64_t bytes, yuuka_event * completion);

/* Uploads the two dynamic decode parameters: int32 token and int32 position.
 * Graph replay reads them from device memory so kernel arguments stay fixed. */
YUUKA_API yuuka_status yuuka_dynamic_set(yuuka_stream * stream, yuuka_buffer * dynamic,
                                int32_t token, uint32_t position);

/* Elementwise smoke operation used by the ABI test. */
YUUKA_API yuuka_status yuuka_add_f32(yuuka_stream * stream, yuuka_buffer * dst,
                           const yuuka_buffer * a, const yuuka_buffer * b,
                           uint64_t n, yuuka_event * completion);

/* Fused quantized matrix-vector product.
 *
 * out[n_out] = W[n_out, n_in] * x[n_in]
 * W uses the packed GGUF layout selected by dtype. Supported dtype values are
 * declared in yuuka_dtype. The operation is submitted on stream and signals
 * completion after the kernel. No host synchronization is performed.
 */
typedef enum yuuka_op_code {
    YUUKA_OP_GEMV = 1,
    YUUKA_OP_RMSNORM = 2,
    YUUKA_OP_L2NORM = 3,
    YUUKA_OP_GATED_RMSNORM = 4,
    YUUKA_OP_ROPE = 5,
    YUUKA_OP_ATTENTION = 6,
    YUUKA_OP_CONV1D = 7,
    YUUKA_OP_GDN = 8,
    YUUKA_OP_SILU_MUL = 9,
    YUUKA_OP_ADD = 10,
    YUUKA_OP_COPY = 11,
    YUUKA_OP_SCALE = 12,
    YUUKA_OP_EMBEDDING = 13,
    YUUKA_OP_KV_WRITE = 14,
    YUUKA_OP_RMSNORM_HEADS = 15,
    YUUKA_OP_GEMM = 16,
    YUUKA_OP_GEMV_BATCH = 17,
    YUUKA_OP_RMSNORM_BATCH = 18,
    YUUKA_OP_RMSNORM_HEADS_BATCH = 19,
    YUUKA_OP_ROPE_BATCH = 20,
    YUUKA_OP_KV_WRITE_BATCH = 21,
    YUUKA_OP_ATTENTION_PREFILL = 22,
    YUUKA_OP_RECURRENT_CHUNK = 23,
    YUUKA_OP_EMBEDDING_BATCH = 24,
    YUUKA_OP_CAST_F16 = 25,
    YUUKA_OP_KV_WRITE_PAGED = 26,
    YUUKA_OP_ATTENTION_PAGED = 27,
    YUUKA_OP_KV_WRITE_BATCH_PAGED = 28,
    YUUKA_OP_ATTENTION_PREFILL_PAGED = 29,
    YUUKA_OP_MOE_ROUTE = 30,
    YUUKA_OP_MOE_GATE_UP = 31,
    YUUKA_OP_MOE_DOWN = 32,
    YUUKA_OP_MOE_REDUCE_ADD = 33,
    YUUKA_OP_GEMM_SWIGLU = 34,
    YUUKA_OP_DEQUANT_F16 = 35,
    YUUKA_OP_QUANT_Q8_1 = 36,
    YUUKA_OP_LM_HEAD = 37,
    YUUKA_OP_GEMV_Q8_1 = 38,
    YUUKA_OP_RECURRENT_TOKEN = 39,
    YUUKA_OP_CONV_L2NORM = 40,
    YUUKA_OP_GEMV_RESIDUAL = 41,
    YUUKA_OP_GEMV_PAIR = 42,
    YUUKA_OP_SILU_MUL_QUANT_Q8_1 = 43,
    YUUKA_OP_MOE_GATE_UP_SELECTED = 44,
    YUUKA_OP_MOE_DOWN_SELECTED = 45,
    YUUKA_OP_MOE_SHARED_ADD = 46,
    YUUKA_OP_MOE_GATE_UP_Q8 = 47,
    YUUKA_OP_MOE_DOWN_Q8 = 48,
    YUUKA_OP_MOE_GATE_UP_MMQ = 49,
    YUUKA_OP_MOE_DOWN_MMQ = 50,
    YUUKA_OP_MOE_ROUTE_SELECTED = 51,
    YUUKA_OP_PREFILL_Q8_0_PAIR = 52,
    YUUKA_OP_HC_REPLICATE = 53,
    YUUKA_OP_HC_NORM = 54,
    YUUKA_OP_HC_SCALE_SILU = 55,
    YUUKA_OP_HC_READ_MIX = 56,
    YUUKA_OP_HC_WRITE_COMBINE = 57,
    YUUKA_OP_PLE_DEQUANT = 58,
    YUUKA_OP_PLE_GATE_MUL = 59,
    YUUKA_OP_PLE_CONV_ADD = 60,
    YUUKA_OP_QSA_INDEXER_WRITE = 61,
    YUUKA_OP_QSA_SELECT = 62,
    YUUKA_OP_QSA_ATTENTION = 63,
    YUUKA_OP_CAST_BF16 = 64,
    YUUKA_OP_HC_WRITE_NORM = 65,
    YUUKA_OP_HC_UP_READ_MIX = 66,
    YUUKA_OP_LM_HEAD_WS = 67,
    YUUKA_OP_MOE_GATE_UP_GROUPED_WS = 68,
    YUUKA_OP_MOE_DOWN_GROUPED_WS = 69,
    YUUKA_OP_ARGMAX = 70,
    YUUKA_OP_MOE_GATE_UP_F16 = 71,
    YUUKA_OP_MOE_DOWN_F16 = 72,
    YUUKA_OP_HC_UP_READ_MIX_Q8 = 73,
    YUUKA_OP_HC_NORM_QUANT_Q8 = 74,
    YUUKA_OP_MOE_REDUCE_HC_COMBINE_Q8 = 75
} yuuka_op_code;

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

/* Pre-built MoE work-tile descriptor and deterministic 16-byte-aligned table
 * layout produced by MOE_ROUTE (when buf[8] is non-null) and consumed by
 * MOE_GATE_UP_MMQ (buf[10]) and MOE_DOWN_MMQ (buf[8]).
 *
 * Layout inside the single packed descriptor buffer:
 *   [0, 16)         int32_t tile_counts[4] = {n_small16, n_large32, n_large64, 0}
 *   [off_small16)   yuuka_moe_work_tile tiles_small16[cap_small16]   (1 <= count <= 16, J=16)
 *   [off_large32)   yuuka_moe_work_tile tiles_large32[cap_large32]   (count > 16, J=32)
 *   [off_large64)   yuuka_moe_work_tile tiles_large64[cap_large64]   (count > 16, J=64)
 */
typedef struct yuuka_moe_work_tile {
    int32_t expert;
    int32_t first;
    int32_t take;
} yuuka_moe_work_tile;

typedef struct yuuka_moe_tiles_layout {
    uint64_t cap_small16;
    uint64_t cap_large32;
    uint64_t cap_large64;
    uint64_t off_small16;
    uint64_t off_large32;
    uint64_t off_large64;
    uint64_t total_bytes;
} yuuka_moe_tiles_layout;

static inline uint64_t yuuka_align16_u64(uint64_t n) {
    return (n + 15u) & ~((uint64_t)15u);
}

static inline int yuuka_moe_tiles_compute_layout(uint64_t rows, uint64_t experts,
                                                 uint64_t used,
                                                 yuuka_moe_tiles_layout * out) {
    if (rows == 0 || experts == 0 || used == 0 || used > experts || out == NULL) {
        return 0;
    }
    if (rows > UINT64_MAX / used) {
        return 0;
    }
    const uint64_t assignments = rows * used;
    const uint64_t cap_s16 = experts < assignments ? experts : assignments;
    const uint64_t add32 = assignments / 32u;
    const uint64_t add64 = assignments / 64u;
    if (experts > UINT64_MAX - add32 || experts > UINT64_MAX - add64) {
        return 0;
    }
    const uint64_t cap_l32 = experts + add32;
    const uint64_t cap_l64 = experts + add64;
    const uint64_t tile_sz = sizeof(yuuka_moe_work_tile);
    if (cap_s16 > (UINT64_MAX - 15u) / tile_sz ||
        cap_l32 > (UINT64_MAX - 15u) / tile_sz ||
        cap_l64 > (UINT64_MAX - 15u) / tile_sz) {
        return 0;
    }
    const uint64_t bytes_s16 = yuuka_align16_u64(cap_s16 * tile_sz);
    const uint64_t bytes_l32 = yuuka_align16_u64(cap_l32 * tile_sz);
    const uint64_t bytes_l64 = yuuka_align16_u64(cap_l64 * tile_sz);
    const uint64_t off_s16 = 16u;
    if (off_s16 > UINT64_MAX - bytes_s16) return 0;
    const uint64_t off_l32 = off_s16 + bytes_s16;
    if (off_l32 > UINT64_MAX - bytes_l32) return 0;
    const uint64_t off_l64 = off_l32 + bytes_l32;
    if (off_l64 > UINT64_MAX - bytes_l64) return 0;
    out->cap_small16 = cap_s16;
    out->cap_large32 = cap_l32;
    out->cap_large64 = cap_l64;
    out->off_small16 = off_s16;
    out->off_large32 = off_l32;
    out->off_large64 = off_l64;
    out->total_bytes = off_l64 + bytes_l64;
    return 1;
}

/* GEMM implementation selection carried in yuuka_op.u[1]. AUTO uses the
 * compiled default for the dtype. BLAS uses matching F16 or BF16 weights,
 * activations and scratch, with FP32 accumulation. F16 uses the scratch before
 * casting to FP32. BF16 may use native WMMA or rocBLAS. With BF16_SCRATCH,
 * n[3] declares a writable scratch span in bytes starting at off[3].
 * Otherwise BF16 reserves the legacy 2*n[1]*n[2] bytes. WMMA is the custom rocWMMA
 * kernel, which accepts FP32 x and every supported weight dtype. MMQ is the
 * int8 route: Q4_K/Q5_K/Q6_K, IQ4_NL, or IQ4_XS weights, Q8_1 activations in buf[1], their
 * float2 block scales in buf[3], and FP32 output. BF16_HC_PACKED uses the BLAS
 * buffer slots, BF16_SCRATCH, and native WMMA only on gfx1151. Its BF16
 * weight layout is [n_out/64][n_in/16][2][64][8]; n_in=10240, n_out=320,
 * and 32..4096 rows. The input and weights have 16-byte alignment. */
#define YUUKA_GEMM_PATH_AUTO 0u
#define YUUKA_GEMM_PATH_BLAS 1u
#define YUUKA_GEMM_PATH_WMMA 2u
#define YUUKA_GEMM_PATH_MMQ 3u
#define YUUKA_GEMM_PATH_BF16_HC_PACKED 4u
/* F16_128 is the prefill-only wide WMMA route: Q8_0/BF16/F16 weights decoded to
 * F16 in shared memory, 128 or 256 output channels and 128 tokens per CTA, and
 * FP32 output. It takes the same buffer slots as WMMA. u[2] overrides the
 * channel tile (0 picks 256 when n_out is 256-aligned, 128 keeps the reference
 * tile); u[3] overrides the wave layout (0 selects the measured 512-thread
 * form, 256 the 256-thread transpose form, and 512 the 512-thread form
 * explicitly). With YUUKA_OP_FLAG_F16_ACT the activation operand buf1 is the
 * F16 copy of n[2] * n[0] halves instead of FP32. With
 * YUUKA_OP_FLAG_SSM_CONV the epilogue fuses the four-tap depthwise
 * convolution: buf2 is the convolved output, buf3 the raw boundary rows, and
 * buf4 the FP32 taps; u[2] must be 0 or 256 and u[3] 0 or 512. */
#define YUUKA_GEMM_PATH_F16_128 5u

#define YUUKA_MOE_GATE_UP_MMQ_SPLIT 0u
#define YUUKA_MOE_GATE_UP_MMQ_SWIGLU_Q8 1u

/* Hyper-connections consume FP32 buffers at four-byte-aligned offsets and
 * support graph replay. The common dims are n={hidden,streams,rows}.
 * HC_REPLICATE: buf0 [rows,hidden] -> buf1 [rows,streams,hidden].
 * HC_NORM: buf0 [rows,streams,hidden], buf1 weights [streams,hidden],
 *          buf2 [rows,streams,hidden], f[0]=eps. buf2 may alias buf0 exactly.
 *          Optional buf3 stores the same output in BF16 with a two-byte offset.
 *          buf2 may be null when buf3 is present. Optional fused injection
 *          uses buf4 BF16 weights [4,streams*hidden], or Q8_0 weights with
 *          YUUKA_OP_FLAG_HC_INJECT_Q8, and buf5 FP32 output [rows,streams];
 *          buf4 and buf5 are both present or both null.
 * HC_SCALE_SILU: buf0 [elements] in place, n={elements}, f[0]=scale.
 * HC_READ_MIX: buf0 normalized and buf1 gate [rows,streams,hidden],
 *              buf2 [rows,hidden]. Mean over streams after sigmoid gating.
 * HC_WRITE_COMBINE: buf0 residual [rows,streams,hidden] in place,
 *                   buf1 sublayer output [rows,hidden], buf2 inject [rows,streams].
 * HC_WRITE_NORM: buf0 residual, buf1 sublayer output, and buf2 inject as in
 *                HC_WRITE_COMBINE. buf3 weights [streams,hidden], buf4 FP32
 *                norm [rows,streams,hidden], optional buf5 BF16 norm, f[0]=eps.
 *                buf4 may be null when buf5 is present. Optional fused
 *                injection uses buf6 weights as in HC_NORM (BF16, or Q8_0 with
 *                YUUKA_OP_FLAG_HC_INJECT_Q8) and buf7 FP32 output
 *                [rows,streams]; buf6 and buf7 are both present or both null.
 * HC_UP_READ_MIX: n={rank,hidden,streams,rows}. buf0 BF16 weights
 *                 [streams*hidden,rank], buf1 BF16 input [rows,rank],
 *                 buf2 normalized values [rows,streams,hidden] as FP32, or BF16
 *                 when YUUKA_OP_FLAG_HC_NORM_BF16 is set, buf3 FP32 out
 *                 [rows,hidden], buf4 FP32 fallback gate [rows,streams,hidden].
 *                 BF16 operands use two-byte-aligned offsets. The native
 *                 kernel leaves buf4 untouched.
 * The fused injection output of a sublayer norm is the four-channel gate dot
 * product of the exact FP32 normalized values. Its accumulation order differs
 * from the standalone injection projection, so plans that consume it are
 * checked against that projection with an explicit tolerance.
 * Other output/input overlaps are invalid.
 *
 * HC_UP_READ_MIX_Q8: prefill-only fused Q8_0/Q6_K up projection and read-mix.
 *   n={rank,hidden,streams,rows}, u[0]=weight dtype. buf0 FP32 out
 *   [rows,hidden], buf1 FP32 low-rank input [rows,rank], buf2 packed weights
 *   [streams*hidden,rank], buf3 FP32 residual [rows,streams,hidden], buf4 FP32
 *   per-(row,stream) norms scales [rows,streams], buf5 FP32 stream norm weights
 *   [streams,hidden]. The kernel reconstructs each lane's normalized value from
 *   the residual, the scale, and the norm weight, so no FP32 normalized matrix
 *   is required. It requires streams==4, rank divisible by 64, hidden divisible
 *   by 32, and rows>=128; otherwise the kernel fails and the caller keeps the
 *   split up projection and HC_READ_MIX.
 *
 * HC_NORM_QUANT_Q8: prefill-only fused norm + inject + Q8_1 quantize for the
 *   int8 down projection. n={hidden,streams,rows}, f[0]=eps. buf0 FP32 residual
 *   [rows,streams,hidden], buf1 FP32 norm weights [streams,hidden], buf2 Q8_0
 *   injection weights [streams,streams*hidden], buf3 FP32 injection output
 *   [rows,streams], buf4 FP32 per-(row,stream) scales [rows,streams], buf5 int8
 *   Q8_1 digits [rows,streams*hidden], buf6 float2 Q8_1 block scales
 *   [rows,streams*hidden/32]. It matches the split norm + quantize + inject
 *   arithmetic and lets the planner drop the FP32 normalized matrix.
 *
 * MOE_REDUCE_HC_COMBINE_Q8: prefill-only fusion of MOE_REDUCE_ADD (with the
 *   shared expert), HC_WRITE_COMBINE, and HC_NORM_QUANT_Q8 into one pass over
 *   the routed expert rows. n={hidden,streams,rows,used}, f[0]=eps,
 *   u[0]=shared gate dtype. buf0 FP32 residual [rows,streams,hidden] in place,
 *   buf1 expert rows [rows*used,hidden] (FP32, or F16 with
 *   YUUKA_OP_FLAG_MOE_OUT_F16), buf2 FP32 weights [rows,used], buf3 FP32 shared
 *   expert output [rows,hidden], buf4 shared gate [hidden], buf5 FP32 shared
 *   norm [rows,hidden], buf6 FP32 inject [rows,streams] of the sublayer being
 *   added, and buf7..buf12 the HC_NORM_QUANT_Q8 operands and outputs of the
 *   next mixer: buf7 FP32 norm weights [streams,hidden], buf8 Q8_0 injection
 *   weights [streams,streams*hidden], buf9 FP32 injection output
 *   [rows,streams], buf10 FP32 scales [rows,streams], buf11 int8 Q8_1 digits
 *   [rows,streams*hidden], buf12 float2 block scales
 *   [rows,streams*hidden/32]. Every stage keeps the arithmetic of the split op
 *   it replaces; only the memory round trips between them are removed.
 *   u[1] selects the norm operand: 0 stages the updated residual row in LDS,
 *   1 re-reads the row the same workgroup just wrote.
 */
/* Int8 decode matvec: out[n_out] = W[n_out, n_in] * x. buf[0] holds the packed
 * weights, buf[3] the FP32 output, n[0] = n_in, n[1] = n_out, u[0] = dtype.
 * u[1] selects where the Q8_1 activation comes from:
 *
 *   0  buf[1] holds the int8 digits and buf[2] their float2 block scales, both
 *      written by YUUKA_OP_QUANT_Q8_1;
 *   1  buf[1] holds the FP32 activation row and the block quantizes it into
 *      shared memory itself, so no quantization operation is submitted.
 *
 * Q4_K, Q5_K, Q6_K, and Q8_0 are supported; rows are not, because speculative
 * verification keeps the FP32 streaming kernel. */
/* Number of buffer slots and matching byte offsets in one plan operation. */
enum { YUUKA_OP_BUF_SLOTS = 16 };

typedef struct yuuka_op {
    uint32_t code;
    uint32_t flags;
    yuuka_buffer * buf[YUUKA_OP_BUF_SLOTS];
    uint64_t off[YUUKA_OP_BUF_SLOTS];
    uint64_t n[6];
    uint32_t u[4];
    float f[4];
} yuuka_op;

typedef struct yuuka_plan yuuka_plan;
typedef struct yuuka_graph yuuka_graph;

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

YUUKA_API yuuka_status yuuka_gemv(yuuka_stream * stream, yuuka_buffer * out,
                        const yuuka_buffer * x, const yuuka_buffer * w,
                        uint64_t n_in, uint64_t n_out, uint32_t dtype,
                        yuuka_event * completion);

/* Batched matrix-vector product for prefill:
 *
 * out[batch, n_out] = W[n_out, n_in] * x[batch, n_in]
 *
 * x and out are contiguous FP32 row-major [batch, n_in] and [batch, n_out].
 * Weights can be F32, F16, or BF16. BF16 uses ascending-K FP32 accumulation.
 */
YUUKA_API yuuka_status yuuka_gemm(yuuka_stream * stream, yuuka_buffer * out,
                        const yuuka_buffer * x, const yuuka_buffer * w,
                        uint64_t n_in, uint64_t n_out, uint64_t batch,
                        uint32_t dtype, yuuka_event * completion);

/* Custom rocWMMA FP16/quantized GEMM:
 *
 * out[batch, n_out] = W[n_out, n_in] * x[batch, n_in]
 *
 * x is FP32 row-major; the kernel converts each tile to FP16 in shared memory.
 * w may be any supported dtype, including Q4_K, Q5_K, Q6_K, and Q8_0. This path
 * stages one weight tile at a time and never materializes a dequantized weight
 * matrix; the BLAS route below does materialize one FP16 weight tile per call
 * in a caller-owned scratch.
 */
YUUKA_API yuuka_status yuuka_gemm_wmma(yuuka_stream * stream, yuuka_buffer * out,
                        const yuuka_buffer * x, const yuuka_buffer * w,
                        uint64_t n_in, uint64_t n_out, uint64_t batch,
                        uint32_t dtype, yuuka_event * completion);

/* Int8 MMQ prefill route:
 *
 * out[batch, n_out] = W[n_out, n_in] * x[batch, n_in]
 *
 * The two calls are the split form of one GEMM. yuuka_quantize_q8_1 converts
 * FP32 activations into Q8_1: qs holds batch*n int8 values and ds holds
 * batch*(n/32) float2 entries {scale, scale * integer block sum}; n must be a
 * multiple of 128. yuuka_gemm_mmq multiplies those activations by packed
 * Q4_K/Q5_K/Q6_K, IQ4_NL, or IQ4_XS weights. The kernel decodes the weights to int8
 * and accumulates exact int32 products before applying the FP32 scale.
 * n_in must be a multiple of 256 for K-quants and IQ4_XS or 128 for IQ4_NL. Both
 * calls submit asynchronously on stream and can record completion. */
YUUKA_API yuuka_status yuuka_quantize_q8_1(yuuka_stream * stream, yuuka_buffer * qs,
                        yuuka_buffer * ds, const yuuka_buffer * x,
                        uint64_t n, uint64_t batch, yuuka_event * completion);
YUUKA_API yuuka_status yuuka_gemm_mmq(yuuka_stream * stream, yuuka_buffer * out,
                        const yuuka_buffer * qs, const yuuka_buffer * ds,
                        const yuuka_buffer * w, uint64_t n_in, uint64_t n_out,
                        uint64_t batch, uint32_t dtype, yuuka_event * completion);

/* Packed Q6_K MMQ prototype:
 *
 * out[batch, n_out] = W[n_out, n_in] * x[batch, n_in]
 *
 * w holds predecoded tiles instead of GGUF Q6_K blocks. Each tile covers 128
 * output channels and 128 input values and stores, per 32-value pair and
 * ascending channel, a 32-byte signed-digit vector followed by one FP32 scale
 * plane per 16-value slice; a tile is 20,480 bytes. The buffer holds
 * (n_out/128) * (n_in/128) tiles in channel-major order. The admitted shapes
 * are the measured Direct Q6_K cells (2560 x 6144/10240/12288) at 64..1024
 * rows; a 6144-wide input cell does not pay off and stays on GGUF bytes. */
YUUKA_API yuuka_status yuuka_gemm_mmq_packed(yuuka_stream * stream, yuuka_buffer * out,
                        const yuuka_buffer * qs, const yuuka_buffer * ds,
                        const yuuka_buffer * w, uint64_t n_in, uint64_t n_out,
                        uint64_t batch, yuuka_event * completion);

/* rocBLAS prefill route:
 *
 * out[batch, n_out] = W[n_out, n_in] * x[batch, n_in]
 *
 * x16 must hold batch*n_in FP16 elements and w must hold FP16 weights. out16 is
 * a caller-owned FP16 scratch of n_out*batch elements: rocBLAS accumulates in
 * FP32 and rounds each output once into that scratch, and this call casts it
 * into out, which stays FP32.
 */
YUUKA_API yuuka_status yuuka_gemm_blas(yuuka_stream * stream, yuuka_buffer * out,
                        yuuka_buffer * out16, const yuuka_buffer * x16,
                        const yuuka_buffer * w, uint64_t n_in, uint64_t n_out,
                        uint64_t batch, yuuka_event * completion);

/* Streaming LM head for the prefill tail:
 *
 * out[rows, n_out] = W[n_out, n_in] * x[rows, n_in]
 *
 * x and out are row-major [rows, n_in] and [rows, n_out]. Every packed weight
 * element is read once and reused across all rows, so the call runs at the
 * streaming weight bandwidth; rows is limited to 16, which covers the last-row
 * chunk tail and the speculative verification row block. Supports dense GEMV
 * dtypes. The K alignment is 32 for BF16 and IQ4_NL, and 256 for other types.
 * The same operation also accepts a single row for decode.
 */
YUUKA_API yuuka_status yuuka_lm_head(yuuka_stream * stream, yuuka_buffer * out,
                        const yuuka_buffer * x, const yuuka_buffer * w,
                        uint64_t n_in, uint64_t n_out, uint64_t rows,
                        uint32_t dtype, yuuka_event * completion);

/* Weight-staged multi-row streaming head:
 *
 * out[rows, n_out] = W[n_out, n_in] * x[rows, n_in]
 *
 * Same dtypes, K alignment, and per-row arithmetic as yuuka_lm_head, with rows
 * in [1, 512]. Each 16-row group of the output is bitwise equal to one
 * yuuka_lm_head submission over that row slice.
 */
YUUKA_API yuuka_status yuuka_lm_head_ws(yuuka_stream * stream, yuuka_buffer * out,
                        const yuuka_buffer * x, const yuuka_buffer * w,
                        uint64_t n_in, uint64_t n_out, uint64_t rows,
                        uint32_t dtype, yuuka_event * completion);

/* Dequantizes a packed quantized weight matrix into an FP16 scratch:
 *
 * dst[n_out, n_in] = dequant(src[n_out, n_in])
 *
 * src is a packed Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_S, IQ3_S, IQ3_XXS, IQ4_NL,
 * IQ4_XS, or Q2_0 matrix. K must contain whole storage blocks: 32 values for
 * IQ4_NL, 64 for Q2_0, and 256 for the other types. The destination holds
 * n_in*n_out*2 bytes. This operation rounds decoded weights to FP16.
 */
YUUKA_API yuuka_status yuuka_dequant_f16(yuuka_stream * stream, yuuka_buffer * dst,
                        const yuuka_buffer * src, uint64_t n_in, uint64_t n_out,
                        uint32_t dtype, yuuka_event * completion);

/* Converts n contiguous FP32 elements to FP16. The destination must hold
 * n*2 bytes. Used to prepare rocBLAS baseline inputs. */
YUUKA_API yuuka_status yuuka_cast_f32_to_f16(yuuka_stream * stream, yuuka_buffer * dst,
                        const yuuka_buffer * src, uint64_t n, yuuka_event * completion);

/* Batched quantized/unquantized GEMV:
 *
 * out[batch, n_out] = W[n_out, n_in] * x[batch, n_in]
 *
 * Unlike gemm, this path supports every decode dtype and reuses each packed
 * weight element across the batch. batch is limited to 16.
 */
YUUKA_API yuuka_status yuuka_gemv_batch(yuuka_stream * stream, yuuka_buffer * out,
                        const yuuka_buffer * x, const yuuka_buffer * w,
                        uint64_t n_in, uint64_t n_out, uint64_t batch,
                        uint32_t dtype, yuuka_event * completion);

/* Plans batch generic device operations into one submission.
 *
 * GEMV, GEMM, GEMM_SWIGLU, GEMV_BATCH, LM_HEAD, the legacy single-token family (RMSNORM, L2NORM,
 * GATED_RMSNORM, RMSNORM_HEADS, ROPE, ATTENTION, CONV1D, GDN, SILU_MUL, ADD,
 * COPY, SCALE, and KV_WRITE), the fused delta-net pair (CONV_L2NORM and
 * RECURRENT_TOKEN), the fused decode matvec pair (GEMV_RESIDUAL and
 * GEMV_PAIR), and the chunked prefill family are validated when
 * added: RMSNORM_BATCH, RMSNORM_HEADS_BATCH, ROPE_BATCH, KV_WRITE_BATCH,
 * ATTENTION_PREFILL, RECURRENT_CHUNK, EMBEDDING_BATCH, CAST_F16, CAST_BF16,
 * DEQUANT_F16, QUANT_Q8_1, and SILU_MUL_QUANT_Q8_1. Unsupported
 * dtypes and widths that violate the quantization block layout fail with
 * YUUKA_ERR_UNSUPPORTED; invalid dimensions, batch sizes, and undersized
 * buffers fail with YUUKA_ERR_INVALID_ARGUMENT. A rejected operation is not
 * appended, so execution cannot silently skip it.
 *
 * Dynamic positions: ROPE_BATCH, KV_WRITE_BATCH, ATTENTION_PREFILL, and the
 * legacy single-token operators consume the position passed to
 * yuuka_plan_execute. Prefill plans pass the chunk start. ROPE_BATCH and
 * ATTENTION_PREFILL_PAGED add their descriptor's token displacement.
 * Attention and KV write batches reject ranges beyond their capacity.
 *
 * Buffer layouts for the prefill family:
 *   RMSNORM_BATCH:       buf0 src, buf1 weight, buf2 dst; n={cols,rows,
 *                        src_stride,dst_stride}
 *   RMSNORM_HEADS_BATCH: buf0 src, buf1 weight, buf2 dst; n={size,heads,
 *                        stride,rows}; rows are contiguous [rows,heads,stride]
 *   ROPE_BATCH:          buf0 data; n={heads,stride,head_dim,rot_dim,rows,
 *                        row_stride}; u[0]=token displacement
 *   KV_WRITE_BATCH:      buf0 k, buf1 v, buf2 k_cache, buf3 v_cache;
 *                        n={kv_dim,rows}; u[0]=capacity
 *   ATTENTION_PREFILL:   buf0 q, buf1 k_cache, buf2 v_cache, buf3 out;
 *                        n={kv_heads,heads,head_dim,kv_dim,rows}; u[0]=capacity;
 *                        u[3] must be zero (gated query layout only)
 * Gated RMSNorm and recurrent output activation is SiLU by default.
 * Set u[0] for GATED_RMSNORM or RECURRENT_TOKEN, and u[1] for RECURRENT_CHUNK,
 * to YUUKA_GATE_SIGMOID to use sigmoid.
 *   RECURRENT_CHUNK:     buf0 conv_state, buf1 matrix_state, buf2 qkv, buf3 z,
 *                        buf4 alpha, buf5 beta, buf6 conv weights, buf7 dt,
 *                        buf8 a, buf9 norm, buf10 out, buf11 conv scratch;
 *                        optional buf12 triangular scratch or buf13 prepared
 *                        FP32 Q[rows,groups,128], K[rows,groups,128],
 *                        decay[rows,heads], beta[rows,heads] (state=128);
 *                        n={rows,groups,heads,state,conv_dim,inner};
 *                        u[0]=conv kernel; f[0]=eps; f[1]=q scale. With
 *                        YUUKA_OP_FLAG_SSM_CONV_APPLIED, buf2 holds the fused
 *                        projection's raw boundary rows and buf11 its convolved
 *                        rows; the op patches the first three rows of each
 *                        32-token tile instead of running the convolution.
 *   EMBEDDING_BATCH:     buf0 weight table, buf1 out, buf2 int32 tokens;
 *                        n={cols,rows,row_bytes,vocab}; u[0]=dtype
 *   CAST_F16:            buf0 FP32 src, buf1 FP16 dst; n[0]=elements
 *   CAST_BF16:           buf0 FP32 src, buf1 BF16 dst; n[0]=elements
 *   DEQUANT_F16:         buf0 packed weights, buf1 FP16 dst;
 *                        n[0]=n_in, n[1]=n_out, u[0]=dtype
 *   QUANT_Q8_1:          buf0 FP32 src, buf1 int8 dst, buf2 float2 block
 *                        scales; n={n, batch}; n must be a multiple of 128
 *   SILU_MUL_QUANT_Q8_1: buf0 FP32 gate, buf1 FP32 up, buf2 int8 dst,
 *                        buf3 float2 block scales; n={width,rows}; offsets
 *                        must be aligned to 16, 16, 4 and 8 bytes
 *   PREFILL_Q8_0_PAIR:   buf0/1 Q8_0 weights, buf2 shared FP32 inputs,
 *                        buf3/4 FP32 outputs; n={n_in,n_out,rows};
 *                        u[0/1]=Q8_0; gfx1151 only, n_in multiple of 128
 *                        and n_out multiple of 16. WMMA rounds the
 *                        inputs and dequantized weights to FP16.
 *   GEMM with path MMQ:  buf0 packed weights, buf1 Q8_1 int8 activations,
 *                        buf2 FP32 out, buf3 float2 block scales;
 *                        n={n_in,n_out,rows}; u[0]=Q4_K/Q5_K/Q6_K;
 *                        n_in must be a multiple of 256
 *   GEMM_SWIGLU:         buf0 gate weights, buf1 up weights, buf2 FP32 x,
 *                        buf3 out; n={n_in,n_out,rows}; u[0]=dtype. Both
 *                        weights share dtype and shape; out holds
 *                        silu(W_gate*x) * (W_up*x) in FP32.
 *   LM_HEAD:             buf0 packed weights, buf1 FP32 x, buf2 FP32 out;
 *                        n={n_in,n_out,rows}; u[0]=dtype. See yuuka_lm_head
 *                        for input alignment and supported row counts.
 *   LM_HEAD_WS:          buf0 packed weights, buf1 FP32 x, buf2 FP32 out;
 *                        n={n_in,n_out,rows}; u[0]=dtype. See yuuka_lm_head_ws
 *                        for input alignment and supported row counts.
 *   MOE_GATE_UP_GROUPED_WS / MOE_DOWN_GROUPED_WS: the weight-staged grouped
 *                        expert forms; same buffers and dimensions as
 *                        MOE_GATE_UP and MOE_DOWN.
 *   RECURRENT_TOKEN:     buf0 state, buf1 q, buf2 k, buf3 v, buf4 alpha,
 *                        buf5 beta, buf6 dt, buf7 a, buf8 out, buf9 norm
 *                        weight, buf10 gate; all buffer offsets are in bytes;
 *                        n={groups,heads,state}; f[0]=eps. state is
 *                        [heads,state,state] FP32 in the chunked prefill
 *                        layout, q and k are [groups,state], v, out, and gate
 *                        are [heads,state], and out receives the gated RMSNorm
 *                        of the head rather than the raw delta-net result.
 *                        state must be 128, and the operation fails with
 *                        YUUKA_ERR_UNSUPPORTED for any other width.
 *   GEMV_RESIDUAL:       buf0 packed weights, buf1 FP32 x, buf2 FP32 out,
 *                        buf3 FP32 residual; n={n_in,n_out,rows}; u[0]=dtype.
 *                        Same shape rules as LM_HEAD; out = W x + residual, and
 *                        out may alias the residual row.
 *   GEMV_PAIR:           buf0 weights A, buf1 weights B, buf2 FP32 x,
 *                        buf3 FP32 out A, buf4 FP32 out B;
 *                        n={n_in,n_out_a,n_out_b}; u[0]=dtype (both matrices),
 *                        u[2]=epilogue. Both matrices are walked over the same
 *                        activation row in one launch, which is the decode
 *                        counterpart of GEMM_SWIGLU and the projection merge of
 *                        the decode plan. Epilogue 0 writes both rows;
 *                        epilogue 1 requires n_out_a == n_out_b and writes
 *                        silu(A x) * (B x) into out A with buf4 unused. u[1] must
 *                        equal u[0]: a mixed-dtype pair is rejected, because a
 *                        run-time dispatch inside the span loop is measured 60%
 *                        slower than the templated decode.
 *   CONV_L2NORM:         buf0 conv state, buf1 conv weights, buf2 qkv, buf3 out;
 *                        n={channels,kernel,qk_channels,q_channels,state};
 *                        f[0]=eps; f[1]=q scale. out receives the SiLU of the
 *                        convolution, and its first qk_channels channels are
 *                        then L2 normalized per group of state values, with
 *                        q_scale applied to the first q_channels. channels and
 *                        qk_channels must be multiples of 256 and state must be
 *                        128; other shapes fail with YUUKA_ERR_UNSUPPORTED.
 *
 * Paged family. The block table is an int32 buffer with ceil(capacity/block_size)
 * entries mapping logical token positions to pool blocks. The pool holds
 * ceil(capacity/block_size)*block_size rows of kv_dim values in u[2] format
 * (F32, F16, or Q8_0). u[2] defaults to zero (F32). Q8_0 rows use one FP16
 * scale and 32 int8 values per 32-column group, with a padded trailing group.
 *   KV_WRITE_PAGED:         buf0 k, buf1 v, buf2 k_pool, buf3 v_pool,
 *                           buf4 block table; n[0]=kv_dim; u[0]=block_size;
 *                           u[1]=capacity; u[2]=pool dtype
 *   KV_WRITE_BATCH_PAGED:   same buffers; n={kv_dim,rows};
 *                           u[0]=block_size; u[1]=capacity; u[2]=pool dtype
 *   ATTENTION_PAGED:        buf0 q, buf1 k_pool, buf2 v_pool, buf3 out,
 *                           buf4 scores, buf5 block table;
 *                           n={kv_heads,heads,head_dim,kv_dim,score_stride};
 *                           u[0]=block_size; u[1]=capacity; u[2]=pool dtype;
 *                           u[3]=1 selects the dense query layout (no output
 *                           gate), u[3]=0 selects the gated Qwen3.5 layout
 *   ATTENTION_PREFILL_PAGED: buf0 q, buf1 k_pool, buf2 v_pool, buf3 out,
 *                           buf4 block table; flags bit 1 enables experimental
 *                           BLAS F16 KV path with buf5 FP16 scratch;
 *                           optional buf6 holds split-key FP32 scratch
 *                           with four [rows,heads,head_dim+2] records and
 *                           one [rows,heads] prefix maximum array for gated
 *                           256-wide, four-query-per-KV-head F16/F32/Q8_0;
 *                           off[1] and off[2] select pool ranges aligned to
 *                           16 bytes (F32 WMMA), 8 bytes (F16 WMMA), or
 *                           2 bytes (Q8_0). Forced tiled F32 and F16 use
 *                           natural FP32 and FP16 alignment;
 *                           n={kv_heads,heads,head_dim,kv_dim,rows,displacement};
 *                           first query position is execute position plus
 *                           displacement tokens;
 *                           u[0]=block_size; u[1]=capacity; u[2]=pool dtype;
 *                           u[3]=1 selects the dense query layout (no output
 *                           gate), u[3]=0 selects the gated Qwen3.5 layout
 *
 * MoE family. ids and weights are [rows, used]. counts is [experts].
 * With a null offsets slot, assignment buffers are [experts, rows*used].
 * With offsets int32[experts], the router packs each assignment buffer into
 * rows*used entries and writes its exclusive bucket starts. Grouped consumers
 * use matching counts, offsets and assignment buffers from the same route.
 * Expert tensors accept dense matvec dtypes and IQ2_XXS, IQ2_S, IQ3_S,
 * IQ3_XXS, and Q2_0. The grouped and selected kernels implement prefill and
 * decode respectively.
 *   MOE_ROUTE:      buf0 logits [rows,experts], buf1 ids, buf2 weights,
 *                   buf3 counts, buf4 assign_rows, buf5 assign_slots,
 *                   buf6 assign_weights, optional buf7 offsets, optional buf8
 *                   work-tile descriptors (requires buf7); n={rows,experts,used}
 *   MOE_ROUTE_SELECTED: buf0 logits [1,experts], buf1 ids int32[used],
 *                   buf2 weights F32[used]; n={1,experts,used}; offsets are zero.
 *                   One wave computes the same top-k ids and normalized weights
 *                   as MOE_ROUTE without the count memset or assignment bins.
 *                   It serves one-row decode; a prefill tail that consumes the
 *                   bins keeps MOE_ROUTE.
 *   MOE_GATE_UP:    buf0 norm, buf1 gate_exps, buf2 up_exps, buf3 counts,
 *                   buf4 assign_rows, buf5 assign_slots, buf6 gate_out,
 *                   buf7 up_out, optional buf8 offsets; n={hidden,ffn,rows,experts,used}; u[0]=dtype
 *   MOE_DOWN:       buf0 act, buf1 down_exps, buf2 counts, buf3 assign_rows,
 *                   buf4 assign_slots, buf5 out, optional buf6 offsets; n={ffn,hidden,rows,experts,used};
 *                   u[0]=dtype
 *   MOE_REDUCE_ADD: buf0 x, buf1 expert_out (FP32, or BF16 when
 *                   YUUKA_OP_FLAG_MOE_OUT_BF16 is set), buf2 weights;
 *                   optional all-or-none fused shared expert in buf3 shared_out,
 *                   buf4 shared_gate, buf5 shared_norm; n={hidden,rows,used};
 *                   u[0]=0 accumulates, 1 overwrites; u[1]=shared_gate dtype
 *                   (F32 default or BF16).
 *   MOE_GATE_UP_SELECTED: buf0 norm [rows,hidden], buf1 ids int32[rows*used],
 *                   buf2 gate_exps, buf3 up_exps, buf4 act [rows*used,ffn]
 *                   holding silu(gate)*up; n={hidden,ffn,rows,used,experts};
 *                   u[0] is the single dtype of both expert matrices
 *   MOE_DOWN_SELECTED:    buf0 act [rows*used,ffn], buf1 ids int32[rows*used],
 *                   buf2 down_exps, buf3 out [rows*used,hidden];
 *                   n={ffn,hidden,rows,used,experts}; u[0]=dtype
 *   MOE_SHARED_ADD: buf0 x [rows,hidden], buf1 src [rows,hidden], buf2 gate
 *                   weight [hidden], buf3 norm [rows,hidden]; n={hidden,rows}.
 *                   u[0] is F32 (default) or BF16. Computes sigmoid(dot(gate, norm[row]))
 *                   and accumulates the gated src row into x.
 *
 * Q8_1 expert family. These are the grouped kernels over an int8 activation
 * tile: QUANT_Q8_1 produces norm_qs/norm_ds from the normalized rows, and
 * SILU_MUL_QUANT_Q8_1 produces act_qs/act_ds from the gate and up outputs. Only
 * IQ2_XXS, IQ2_S, and IQ3_S weights are accepted, hidden and ffn must be
 * multiples of 256, and the K width of each op must be a multiple of 256. The
 * grouped assignment inputs are the MOE_ROUTE outputs. Gate/up accepts optional
 * offsets in buf9 and down accepts optional offsets in buf7.
 *   MOE_GATE_UP_Q8: buf0 norm_qs int8[rows,hidden], buf1 norm_ds
 *                   float2[rows,hidden/32], buf2 gate_exps, buf3 up_exps,
 *                   buf4 counts, buf5 assign_rows, buf6 assign_slots,
 *                   buf7 gate_out [rows*used,ffn], buf8 up_out [rows*used,ffn];
 *                   n={hidden,ffn,rows,experts,used}; u[0]=dtype
 *   MOE_DOWN_Q8: buf0 act_qs int8[rows*used,ffn], buf1 act_ds
 *                float2[rows*used,ffn/32], buf2 down_exps, buf3 counts,
 *                buf4 assign_rows, buf5 assign_slots, buf6 out [rows*used,hidden];
 *                n={ffn,hidden,rows,experts,used}; u[0]=dtype
 *
 * Int8 WMMA expert family. These are the grouped kernels over the same Q8_1
 * activation tile, with the assignment bucket walked in tiles of n[5] rows and
 * the int8 weights dotted by 16x16x16 WMMA instead of dp4a. They accept the
 * K-quant expert dtypes (Q4_K, Q5_K, Q6_K), IQ2_XXS, IQ2_S, IQ3_S, IQ3_XXS,
 * IQ4_NL, IQ4_XS, and Q2_0. K must be a multiple of 128 for IQ4_NL and Q2_0,
 * and of 256 for the other dtypes. Output width must be a multiple of 128. Optional offsets are in buf9 for gate/up and buf7
 * for down. Q4_K and Q5_K weight offsets must be eight-byte-aligned.
 * The assignment inputs are the MOE_ROUTE outputs. n[5] is
 * the assignment tile width, one of 16, 32, 64, 128, and it is a plan-build-time
 * dispatch decision, not a runtime option.
 *   MOE_GATE_UP_MMQ: buf0 norm_qs int8[rows,hidden], buf1 norm_ds
 *                    float2[rows,hidden/32], buf2 gate_exps, buf3 up_exps,
 *                    buf4 counts, buf5 assign_rows, buf6 assign_slots,
 *                    optional buf9 offsets, optional buf10 work-tile descriptors;
 *                    n={hidden,ffn,rows,experts,used,tile_j}; u[0]=dtype;
 *                    flags may include YUUKA_OP_FLAG_MOE_COMPACT_ACT (requires
 *                    buf9 offsets) to store outputs in compact assignment order.
 *                    u[1]=SPLIT (0): buf7 gate_out, buf8 up_out, both
 *                    float[rows*used,ffn] (must not overlap buf10 descriptors).
 *                    u[1]=SWIGLU_Q8 (1): buf7 int8[rows*used,ffn] (aligned
 *                    to 16 bytes), buf8 float2[rows*used,ffn/32] (aligned to
 *                    8 bytes). The two outputs must not overlap other spans.
 *   MOE_DOWN_MMQ: buf0 act_qs int8[rows*used,ffn], buf1 act_ds
 *                 float2[rows*used,ffn/32], buf2 down_exps, buf3 counts,
 *                 buf4 assign_rows, buf5 assign_slots, buf6 out [rows*used,hidden]
 *                 (FP32, or BF16 when YUUKA_OP_FLAG_MOE_OUT_BF16 is set),
 *                 optional buf7 offsets, optional buf8 work-tile descriptors;
 *                 n={ffn,hidden,rows,experts,used,tile_j}; u[0]=dtype;
 *                 flags may include YUUKA_OP_FLAG_MOE_COMPACT_ACT (requires
 *                 buf7 offsets) and YUUKA_OP_FLAG_MOE_OUT_BF16.
 *
 * F16 WMMA expert family. These are the grouped kernels over an F16 activation
 * tile; the packed K-quant or Q8_0 weights are decoded to F16 once per K64
 * stage and kept in registers across a 128-assignment tile. They serve Q4_K,
 * Q5_K, Q6_K, and Q8_0 experts with K and output width multiples of 256, and
 * require the compact offsets from MOE_ROUTE. The assignment tile is always
 * 128 and the kernel skips the 16-row subtiles past the live bucket rows.
 *   MOE_GATE_UP_F16: buf0 norm uint16[rows,hidden], buf1 gate_exps,
 *                    buf2 up_exps, buf3 counts, buf4 assign_rows,
 *                    buf5 out uint16[rows*used,ffn] (compact assignment order),
 *                    buf6 offsets; n={hidden,ffn,rows,experts,used};
 *                    u[0]=dtype; flags may include
 *                    YUUKA_OP_FLAG_MOE_F16_REFERENCE.
 *   MOE_DOWN_F16: buf0 act uint16[rows*used,ffn], buf1 down_exps,
 *                 buf2 counts, buf3 assign_rows, buf4 assign_slots,
 *                 buf5 out float[rows*used,hidden] (or uint16 when
 *                 YUUKA_OP_FLAG_MOE_OUT_F16 is set), buf6 offsets;
 *                 n={ffn,hidden,rows,experts,used}; u[0]=dtype; flags may
 *                 include YUUKA_OP_FLAG_MOE_F16_REFERENCE and
 *                 YUUKA_OP_FLAG_MOE_OUT_F16.
 *
 * Per-layer embedding operations support graph replay at any row count:
 *   PLE_DEQUANT: buf0 packed [rows,cols], buf1 F32 [rows,cols].
 *                n={cols,rows}; u[0]=IQ4_NL/BF16/F16/F32.
 *   PLE_GATE_MUL: buf0 normalized keys, buf1 normalized queries, buf2
 *                 values [rows,hidden], buf3 output. Keys, queries, and
 *                 output are F32 [rows,streams,hidden]. n={hidden,streams,rows}.
 *   PLE_CONV_ADD: buf0 residual, buf1 gated, buf2 conv input (F32 [rows,width]),
 *                 buf3 history F32 [(kernel-1)*dilation,width] (oldest first),
 *                 buf4 weights [width,kernel]. n={width,rows,kernel,dilation};
 *                 u[0]=F32/F16. Updates residual and history in place.
 *
 * QSA shares the block table between the compressed indexer and main KV.
 * QSA graph capture requires one row and reads the position from dynamic[1].
 * All forms use position + displacement. The caller supplies an in-range
 * position during replay, a valid device block table and, for standalone
 * attention, ascending in-range selected block IDs. Offsets match element
 * alignment (4 for float/int32, 2 for half and packed weights). Writable ranges
 * are disjoint from other operands of the same operation.
 *   QSA_INDEXER_WRITE: buf0 raw K [rows,idx_dim], buf1 K norm [idx_dim],
 *                      buf2 raw tail [ratio-1,idx_dim], buf3 indexer pool,
 *                      buf4 block table. n={idx_dim,rot_dim,ratio,rows,displacement};
 *                      u={block_size,capacity,pool_dtype,0}; f={eps,rope_base}.
 *                      Writes completed blocks of mean->RMSNorm->block-start RoPE.
 *   QSA_SELECT: buf0 indexer Q [rows,idx_heads,idx_dim], buf1 indexer pool,
 *               buf2 block table, buf3 int32 selected [rows,budget],
 *               buf4 F32 scores [strip_rows,capacity/ratio].
 *               n={idx_heads,idx_dim,ratio,budget,rows,displacement};
 *               u={block_size,capacity,pool_dtype,strip_rows}.
 *               Only the first min((position+1)/ratio,budget) IDs are written.
 *   QSA_ATTENTION: buf0 gated Q [rows,heads,2*head_dim], buf1 K pool, buf2 V pool,
 *                  buf3 output [rows,heads,head_dim], buf4 block table, buf5 selected
 *                  blocks in ascending order as produced by QSA_SELECT. When
 *                  every visible block fits in budget, prefill may use causal
 *                  attention over the entire prefix. Optional buf6 F32
 *                  [8,heads,head_dim+2] for split decode. The flags may
 *                  include YUUKA_OP_FLAG_QSA_SINGLE_ROW to keep the single-row
 *                  sparse tile for the 8:1 group (A/B only).
 *                  n={kv_heads,heads,head_dim,ratio,budget,rows};
 *                  u={block_size,capacity,pool_dtype,displacement}; f[0]=scale.
 * Indexer pools support F32 and F16; main KV also supports Q8_0.
 *
 * Graph capture executes a plan with device-resident dynamic parameters.
 * Position-dependent ops must have a dynamic-parameter kernel; plans containing
 * any other position-dependent op are rejected with YUUKA_ERR_UNSUPPORTED and
 * the caller falls back to normal submission. Ops whose arguments do not depend
 * on the token or position are capturable as-is. */
YUUKA_API yuuka_status yuuka_graph_create(yuuka_plan * plan, yuuka_stream * stream,
                                          yuuka_buffer * dynamic, int run_tail,
                                          yuuka_graph ** out);
YUUKA_API yuuka_status yuuka_graph_replay(yuuka_graph * graph, yuuka_stream * stream,
                                          yuuka_event * completion);
YUUKA_API void yuuka_graph_destroy(yuuka_graph * graph);
YUUKA_API yuuka_status yuuka_plan_create(yuuka_device * dev, yuuka_plan ** out);
YUUKA_API void yuuka_plan_destroy(yuuka_plan * plan);
YUUKA_API yuuka_status yuuka_plan_add(yuuka_plan * plan, const yuuka_op * op);
YUUKA_API yuuka_status yuuka_plan_execute(yuuka_plan * plan, yuuka_stream * stream,
                                          int32_t token, uint32_t position,
                                          int run_tail, yuuka_event * completion);

/* Diagnostic execution path. Records HIP events around every submitted
 * operation, synchronizes once, and returns per-op codes and elapsed
 * nanoseconds. It is intended for offline attribution, not the hot path. */
YUUKA_API yuuka_status yuuka_plan_execute_profiled(
    yuuka_plan * plan, yuuka_stream * stream, int32_t token, uint32_t position,
    int run_tail, uint32_t * op_codes, uint64_t * op_times_ns,
    uint64_t capacity, uint64_t * op_count, yuuka_event * completion);

#ifdef __cplusplus
}
#endif

#endif
