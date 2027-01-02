#ifndef YUUKA_HIP_H
#define YUUKA_HIP_H

#include <stddef.h>
#include <stdint.h>

/* The status, dtype, gate, op-flag and QSA constants live in the device-side
 * types header so the kernel translation units do not include this file. */
#include "yuuka_types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define YUUKA_HIP_ABI_VERSION 57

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

/* Destructors/free return YUUKA_OK or the first cleanup status with context in
 * yuuka_last_error. Callers should synchronize the relevant stream before
 * destroying streams, plans, graphs, or buffers whose work may still be
 * pending on the device; destruction releases the caller's handle reference.
 * Passing NULL returns YUUKA_OK. */

/* Opens device index and returns a handle owned by the caller. */
YUUKA_API yuuka_status yuuka_device_open(int32_t index, yuuka_device ** out);
YUUKA_API yuuka_status yuuka_device_close(yuuka_device * dev);
YUUKA_API yuuka_status yuuka_device_info_get(const yuuka_device * dev, yuuka_device_info * info);

/* Device allocations are owned by the caller, who calls yuuka_buffer_free
 * once. Plans retain every bound buffer slot on yuuka_plan_add and graphs
 * retain captured slots plus the dynamic buffer, so device memory stays
 * allocated until the last plan/graph reference is destroyed. Once the caller
 * frees a buffer, plan_execute, graph_create, and graph_replay referencing it
 * fail with YUUKA_ERR_INVALID_ARGUMENT without touching freed memory. */
YUUKA_API yuuka_status yuuka_buffer_alloc(yuuka_device * dev, uint64_t bytes, yuuka_buffer ** out);
YUUKA_API yuuka_status yuuka_buffer_free(yuuka_buffer * buf);
/* ABI compatibility/test introspection accessors; production Go has no call
 * site and reads buffer lengths and device pointers through its own handles. */
YUUKA_API uint64_t yuuka_buffer_size(const yuuka_buffer * buf);
YUUKA_API void * yuuka_buffer_ptr(const yuuka_buffer * buf);

/* Explicit stream and event objects. An event is a completion signal that may
 * be waited after completion and re-recorded for a new submission; plan-owned
 * side ranges create their own internal fork and join events. */
YUUKA_API yuuka_status yuuka_stream_create(yuuka_device * dev, yuuka_stream ** out);
YUUKA_API yuuka_status yuuka_stream_destroy(yuuka_stream * stream);
YUUKA_API yuuka_status yuuka_stream_synchronize(yuuka_stream * stream);
YUUKA_API yuuka_status yuuka_event_create(yuuka_device * dev, yuuka_event ** out);
YUUKA_API yuuka_status yuuka_event_destroy(yuuka_event * event);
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

/* Updates the two dynamic decode parameters (int32 token, uint32 position
 * stored in the second int32 slot) via a small device kernel on stream with
 * by-value arguments (no host staging buffer). The write is stream-ordered:
 * later Graph.Replay / kernels submitted on the same stream observe the new
 * values, while callers using a different stream for replay must synchronize
 * the streams themselves. Because arguments are passed by value on the stream,
 * back-to-back calls without host synchronization never overwrite unread host
 * staging. */
YUUKA_API yuuka_status yuuka_dynamic_set(yuuka_stream * stream, yuuka_buffer * dynamic,
                                int32_t token, uint32_t position);

/* Elementwise smoke operation. Test-only ABI compatibility shim: no production Go call site. */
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
    /* Code 17 retired in ABI 51 (was GEMV_BATCH); use YUUKA_OP_GEMV
     * with route YUUKA_ROUTE_GEMV_BATCH. Never reuse value 17. */
    /* Code 18 retired in ABI 51 (was RMSNORM_BATCH); use YUUKA_OP_RMSNORM
     * with route YUUKA_ROUTE_RMSNORM_BATCH. Never reuse value 18. */
    /* Code 19 retired in ABI 51 (was RMSNORM_HEADS_BATCH); use YUUKA_OP_RMSNORM_HEADS
     * with route YUUKA_ROUTE_RMSNORM_HEADS_BATCH. Never reuse value 19. */
    /* Code 20 retired in ABI 51 (was ROPE_BATCH); use YUUKA_OP_ROPE
     * with route YUUKA_ROUTE_ROPE_BATCH. Never reuse value 20. */
    /* Code 21 retired in ABI 51 (was KV_WRITE_BATCH); use YUUKA_OP_KV_WRITE
     * with route YUUKA_ROUTE_KV_WRITE_BATCH. Never reuse value 21. */
    YUUKA_OP_ATTENTION_PREFILL = 22,
    YUUKA_OP_RECURRENT_CHUNK = 23,
    /* Code 24 retired in ABI 51 (was EMBEDDING_BATCH); use YUUKA_OP_EMBEDDING
     * with route YUUKA_ROUTE_EMBEDDING_BATCH. Never reuse value 24. */
    YUUKA_OP_CAST_F16 = 25,
    /* Code 26 retired in ABI 51 (was KV_WRITE_PAGED); use YUUKA_OP_KV_WRITE
     * with route YUUKA_ROUTE_KV_WRITE_PAGED. Never reuse value 26. */
    /* Code 27 retired in ABI 51 (was ATTENTION_PAGED); use YUUKA_OP_ATTENTION
     * with route YUUKA_ROUTE_ATTENTION_PAGED. Never reuse value 27. */
    /* Code 28 retired in ABI 51 (was KV_WRITE_BATCH_PAGED); use YUUKA_OP_KV_WRITE
     * with route YUUKA_ROUTE_KV_WRITE_PAGED_BATCH. Never reuse value 28. */
    /* Code 29 retired in ABI 51 (was ATTENTION_PREFILL_PAGED); use YUUKA_OP_ATTENTION_PREFILL
     * with route YUUKA_ROUTE_ATTENTION_PREFILL_PAGED. Never reuse value 29. */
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
    /* Code 44 retired in ABI 51 (was MOE_GATE_UP_SELECTED); use YUUKA_OP_MOE_GATE_UP
     * with route YUUKA_ROUTE_MOE_SELECTED. Never reuse value 44. */
    /* Code 45 retired in ABI 51 (was MOE_DOWN_SELECTED); use YUUKA_OP_MOE_DOWN
     * with route YUUKA_ROUTE_MOE_SELECTED. Never reuse value 45. */
    YUUKA_OP_MOE_SHARED_ADD = 46,
    /* Code 47 retired in ABI 51 (was MOE_GATE_UP_Q8); use YUUKA_OP_MOE_GATE_UP
     * with route YUUKA_ROUTE_MOE_Q8. Never reuse value 47. */
    /* Code 48 retired in ABI 51 (was MOE_DOWN_Q8); use YUUKA_OP_MOE_DOWN
     * with route YUUKA_ROUTE_MOE_Q8. Never reuse value 48. */
    /* Code 49 retired in ABI 51 (was MOE_GATE_UP_MMQ); use YUUKA_OP_MOE_GATE_UP
     * with route YUUKA_ROUTE_MOE_MMQ. Never reuse value 49. */
    /* Code 50 retired in ABI 51 (was MOE_DOWN_MMQ); use YUUKA_OP_MOE_DOWN
     * with route YUUKA_ROUTE_MOE_MMQ. Never reuse value 50. */
    /* Code 51 retired in ABI 51 (was MOE_ROUTE_SELECTED); use YUUKA_OP_MOE_ROUTE
     * with route YUUKA_ROUTE_MOE_ROUTE_SELECTED. Never reuse value 51. */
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
    /* Code 67 retired in ABI 51 (was LM_HEAD_WS); use YUUKA_OP_LM_HEAD
     * with route YUUKA_ROUTE_LM_HEAD_WIDE. Never reuse value 67. */
    /* Code 68 retired in ABI 51 (was MOE_GATE_UP_GROUPED_WS); use YUUKA_OP_MOE_GATE_UP
     * with route YUUKA_ROUTE_MOE_GROUPED_WS. Never reuse value 68. */
    /* Code 69 retired in ABI 51 (was MOE_DOWN_GROUPED_WS); use YUUKA_OP_MOE_DOWN
     * with route YUUKA_ROUTE_MOE_GROUPED_WS. Never reuse value 69. */
    YUUKA_OP_ARGMAX = 70,
    /* Code 71 retired in ABI 51 (was MOE_GATE_UP_F16); use YUUKA_OP_MOE_GATE_UP
     * with route YUUKA_ROUTE_MOE_F16. Never reuse value 71. */
    /* Code 72 retired in ABI 51 (was MOE_DOWN_F16); use YUUKA_OP_MOE_DOWN
     * with route YUUKA_ROUTE_MOE_F16. Never reuse value 72. */
    YUUKA_OP_HC_UP_READ_MIX_Q8 = 73,
    YUUKA_OP_HC_NORM_QUANT_Q8 = 74,
    YUUKA_OP_MOE_REDUCE_HC_COMBINE_Q8 = 75,
    YUUKA_OP_HC_CONCAT = 76,
    /* Increments the graph dynamic position slot on the device by n[0]. It is
     * graph-only and has no buffer slots. */
    YUUKA_OP_DYNAMIC_ADVANCE = 77,
    YUUKA_OP_HC_WRITE_NORM_QUANT_Q8 = 78,
    /* Fused Q8_0 gate/up MMQ pair writing SiLU(gate)*up directly in the tiled
     * Q8 layout. buf0 gate weights, buf1 up weights, buf2 Q8_1 activation
     * digits [rows,n_in], buf3 float2 Q8_1 block scales [rows,n_in/32], buf4
     * tiled Q8 output [ceil(rows/16)*(n_out/32)*576]; n={n_in,n_out,rows};
     * u[0]=dtype (Q8_0). n_in%128==0, n_out%64==0, rows>=64. The layout and
     * quantization match the split MMQ pair plus SILU_MUL_QUANT_Q8_1 bit for
     * bit; see docs/kernels.md. */
    YUUKA_OP_GEMM_SWIGLU_Q8_TILED = 79
} yuuka_op_code;

/* Route selector for opcodes whose math is shared and only the launch strategy
 * or the address layout differs. Zero is the opcode's generic route. Each
 * unified opcode documents the routes it accepts; an unknown route is rejected
 * at plan-add time. A route value is only meaningful on the opcode that names
 * it, so the same number may label different forms of different opcodes. */
typedef enum yuuka_route {
    /* The generic form: one row, one token, or a dense cache. */
    YUUKA_ROUTE_DEFAULT = 0,
    /* Chunked row forms of the prefill operators. */
    YUUKA_ROUTE_GEMV_BATCH = 1,
    YUUKA_ROUTE_RMSNORM_BATCH = 1,
    YUUKA_ROUTE_RMSNORM_HEADS_BATCH = 1,
    YUUKA_ROUTE_ROPE_BATCH = 1,
    YUUKA_ROUTE_EMBEDDING_BATCH = 1,
    /* KV_WRITE addressing and row forms: one dense row (default), dense rows,
     * one paged row, or paged rows. */
    YUUKA_ROUTE_KV_WRITE_BATCH = 1,
    YUUKA_ROUTE_KV_WRITE_PAGED = 2,
    YUUKA_ROUTE_KV_WRITE_PAGED_BATCH = 3,
    /* Paged forms of the attention operators. */
    YUUKA_ROUTE_ATTENTION_PAGED = 1,
    YUUKA_ROUTE_ATTENTION_PREFILL_PAGED = 1,
    /* The MoE router that skips the assignment bins (one warp per row). */
    YUUKA_ROUTE_MOE_ROUTE_SELECTED = 1,
    /* MOE_GATE_UP and MOE_DOWN expert routes. */
    YUUKA_ROUTE_MOE_GROUPED = 0,
    YUUKA_ROUTE_MOE_GROUPED_WS = 1,
    YUUKA_ROUTE_MOE_Q8 = 2,
    YUUKA_ROUTE_MOE_MMQ = 3,
    YUUKA_ROUTE_MOE_F16 = 4,
    YUUKA_ROUTE_MOE_SELECTED = 5,
    /* LM_HEAD routes. */
    YUUKA_ROUTE_LM_HEAD_STREAMING = 0,
    YUUKA_ROUTE_LM_HEAD_WIDE = 1,
    /* GEMM F16_128 keeps the pre-P5.1 one-stage staging loop and direct
     * launch order instead of the register-prefetched kernel. A/B measurement
     * only; both forms are bit-identical. */
    YUUKA_ROUTE_GEMM_F16_LEGACY = 1,
    /* HC_UP_READ_MIX_Q8 keeps the pre-P5.2 32-hidden-channel, 256-thread
     * shuffle kernel instead of the staged vectorized epilogue that preserves
     * the same four-stream reduction order. A/B measurement only; both forms
     * are bit-identical. */
    YUUKA_ROUTE_HC_MIX_LEGACY = 1,
    /* QSA_ATTENTION keeps the pre-P5.3 dense WMMA route and four-query sparse
     * tile instead of the software-pipelined dense and sparse packed tiles.
     * A/B measurement only; the fast-tier routes have different rounding. */
    YUUKA_ROUTE_QSA_LEGACY = 1,
    /* QSA_ATTENTION keeps the P5.3 software-pipelined dense and sparse packed
     * tiles but runs the whole row window through one dense or sparse choice
     * instead of splitting pre-budget rows into a dense launch and the
     * remaining rows into a sparse launch. A/B measurement only. */
    YUUKA_ROUTE_QSA_PIPE_UNSPLIT = 2,
    /* RECURRENT_CHUNK route 1 runs the fused per-value-head row-split
     * recurrence with its windowed LDS prefetch and fused gate epilogue. It
     * requires a 128-wide state and rejects the chunk/prepared scratch slots;
     * route 0 keeps the existing chunkwise, prepared, and split-register
     * selection. The qwen4exp planner selects it on the gfx1151 fast prefill
     * route. */
    YUUKA_ROUTE_GDN_ROWSPLIT = 1,
    /* PREFILL_Q8_0_PAIR route 1 computes 32 channels of both matrices (64
     * outputs) per wave and shares the activation operand across all four
     * WMMA accumulators, packing generic decoded weight spans directly into
     * the operand layout. It requires a rank divisible by 32 and supports
     * every dense dtype the op accepts; route 0 keeps the 16-channel-per-matrix
     * paired kernel. Both routes are bit-identical. */
    YUUKA_ROUTE_PREFILL_PAIR_WIDE = 1
} yuuka_route;

/* HC_UP_READ_MIX_Q8 u[1] input selector: apply the HC_SCALE_SILU expression
 * (value * f[0] into SiLU) to raw FP32 low-rank rows in the input stage before
 * their F16 conversion. u[1]=0 reads the rows ready for conversion. */
#define YUUKA_HC_MIX_INPUT_SCALED_SILU 1u

/* Op flags, gate modes and dtypes are defined in yuuka_types.h, which the
 * device translation units include directly. */

/* Pre-built MoE work-tile descriptor and deterministic 16-byte-aligned table
 * layout produced by MOE_ROUTE (when buf[8] is non-null) and consumed by
 * _MOE_GATE_UP (route YUUKA_ROUTE_MOE_MMQ) (buf[10]) and _MOE_DOWN (route YUUKA_ROUTE_MOE_MMQ) (buf[8]).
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

/* MOE_ROUTE with YUUKA_OP_FLAG_MOE_F16_TILES requires compact offsets and an
 * F16 work-tile descriptor buffer in buf[9]. The layout is a 16-byte header
 * holding the int32 tile count, followed by yuuka_moe_work_tile descriptors.
 * Each descriptor covers 128 rows of one expert's 16-row-padded bucket; its
 * take counts the padded rows and its first is a multiple of 128. */
typedef struct yuuka_moe_f16_tiles_layout {
    uint64_t capacity;
    uint64_t off_tiles;
    uint64_t total_bytes;
} yuuka_moe_f16_tiles_layout;

static inline int yuuka_moe_f16_tiles_compute_layout(uint64_t rows, uint64_t experts,
                                                      uint64_t used,
                                                      yuuka_moe_f16_tiles_layout * out) {
    if (rows == 0 || experts == 0 || used == 0 || used > experts || out == NULL) {
        return 0;
    }
    if (rows > UINT64_MAX / used) {
        return 0;
    }
    const uint64_t assignments = rows * used;
    const uint64_t extra = assignments / 128u;
    if (experts > UINT64_MAX - extra) {
        return 0;
    }
    const uint64_t cap = experts + extra;
    const uint64_t tile_sz = sizeof(yuuka_moe_work_tile);
    if (cap > (UINT64_MAX - 15u) / tile_sz) {
        return 0;
    }
    const uint64_t bytes = yuuka_align16_u64(cap * tile_sz);
    if (16u > UINT64_MAX - bytes) {
        return 0;
    }
    out->capacity = cap;
    out->off_tiles = 16u;
    out->total_bytes = 16u + bytes;
    return 1;
}

/* Upper bound on the number of assignment entries in 16-row-padded buckets:
 * each non-empty expert adds at most 15 padding rows, and at most min(experts,
 * rows*used) experts can be non-empty. */
static inline int yuuka_moe_padded_rows(uint64_t rows, uint64_t experts,
                                        uint64_t used, uint64_t * out) {
    if (rows == 0 || experts == 0 || used == 0 || used > experts || out == NULL) {
        return 0;
    }
    if (rows > UINT64_MAX / used) {
        return 0;
    }
    const uint64_t assignments = rows * used;
    const uint64_t nonempty = experts < assignments ? experts : assignments;
    if (nonempty > UINT64_MAX / 15u) {
        return 0;
    }
    const uint64_t padding = nonempty * 15u;
    if (assignments > UINT64_MAX - padding) {
        return 0;
    }
    *out = assignments + padding;
    return 1;
}

/* GEMM implementation selection carried in yuuka_op.u[1]. The plan must name
 * the implementation: AUTO is rejected by yuuka_plan_add, and the host resolves
 * it (see SelectGemmPath in Go) before the op is appended. BLAS uses matching
 * F16 or BF16 weights,
 * activations and scratch, with FP32 accumulation. F16 uses the scratch before
 * casting to FP32. BF16 may use native WMMA or rocBLAS. With BF16_SCRATCH,
 * n[3] declares a writable scratch span in bytes starting at off[3].
 * Otherwise BF16 reserves the legacy 2*n[1]*n[2] bytes. WMMA is the custom rocWMMA
 * kernel, which accepts FP32 x and every supported weight dtype. MMQ is the
 * int8 route: Q4_K/Q5_K/Q6_K, IQ4_NL, or IQ4_XS weights, Q8_1 activations in buf[1], their
 * float2 block scales in buf[3], and FP32 output. BF16_HC_PACKED uses the BLAS
 * buffer slots, BF16_SCRATCH, and native WMMA only on gfx1151. Its BF16
 * weight layout is [n_out/64][n_in/16][2][64][8]; n_in=10240, n_out=320,
 * and 32..16384 rows. The input and weights have 16-byte alignment. */
#define YUUKA_GEMM_PATH_AUTO 0u
#define YUUKA_GEMM_PATH_BLAS 1u
#define YUUKA_GEMM_PATH_WMMA 2u
#define YUUKA_GEMM_PATH_MMQ 3u
#define YUUKA_GEMM_PATH_BF16_HC_PACKED 4u
/* F16_128 is the prefill-only wide WMMA route: Q8_0/BF16/F16/Q4_K/Q5_K/Q6_K/IQ4_XS
 * weights decoded to F16 in shared memory, 128 or 256 output channels and 128 tokens per CTA, and
 * FP32 output. It takes the same buffer slots as WMMA. u[2] is the channel
 * tile and u[3] the wave layout, and both must be explicit: the plain form with
 * YUUKA_OP_FLAG_F16_ACT takes u[2] 128 or 256 (256 needs n_out % 256 == 0) with
 * u[3] 512 or 256, and the FP32-activation reference form requires u[2]=128 and
 * u[3]=256. With YUUKA_OP_FLAG_F16_ACT the activation operand buf1 is the
 * F16 copy of n[2] * n[0] halves instead of FP32. With
 * YUUKA_OP_FLAG_SSM_CONV the epilogue fuses the four-tap depthwise
 * convolution: buf2 is the convolved output, buf3 the raw boundary rows, and
 * buf4 the FP32 taps; it requires u[2]=256 and u[3]=512. The attention
 * epilogues use u[2]/u[3] for their own fields: 0 with ATTN_NORM_ROPE alone,
 * capacity and pool dtype with ATTN_KV_STORE. route may be
 * YUUKA_ROUTE_DEFAULT or YUUKA_ROUTE_GEMM_F16_LEGACY. */
#define YUUKA_GEMM_PATH_F16_128 5u
/* F32 is the native FP32 kernel with FP32 activations: the scalar dense form,
 * or the measured 2048->256 router tile when u[2] selects one of its
 * schedules. It requires F32 weights. BF16 is the native BF16 kernel with FP32
 * activations, and requires BF16 weights. */
#define YUUKA_GEMM_PATH_F32 6u
#define YUUKA_GEMM_PATH_BF16 7u
/* The F32 path's u[2] kernel form is YUUKA_F32_SCHEDULE_*; see yuuka_types.h,
 * which the kernel translation units include. */
/* The F16_128 path also carries the two QSA attention projection epilogue flags
 * YUUKA_OP_FLAG_ATTN_NORM_ROPE and YUUKA_OP_FLAG_ATTN_KV_STORE. See their
 * definitions in yuuka_types.h: with F16_ACT they fold head RMSNorm, RoPE,
 * and paged KV store into the projection tile with the split operators'
 * arithmetic. */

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
 * HC_UP_READ_MIX_Q8: prefill-only fused up projection and read-mix for
 *   Q8_0/Q4_K/Q5_K/Q6_K weights. n={rank,hidden,streams,rows}, u[0]=weight
 *   dtype, route 0 selects the production staged epilogue and route
 *   YUUKA_ROUTE_HC_MIX_LEGACY the pre-P5.2 lane-shuffle epilogue. Both keep the
 *   same 32-hidden-channel, 256-thread, 128-token tile and are bit-identical.
 *   u[1]=0 reads the low-rank rows ready for F16 conversion;
 *   u[1]=YUUKA_HC_MIX_INPUT_SCALED_SILU applies hc_scaled_silu(value, f[0]) to
 *   raw FP32 rows in the input stage (rejecting the F16-input form). buf0 FP32
 *   out [rows,hidden], buf1 FP32 low-rank input [rows,rank] (or F16 with
 *   YUUKA_OP_FLAG_HC_INPUT_F16), buf2 packed weights [streams*hidden,rank],
 *   buf3 FP32 residual [rows,streams,hidden], buf4 FP32 per-(row,stream) norms
 *   scales [rows,streams], buf5 FP32 stream norm weights [streams,hidden]. The
 *   kernel reconstructs each lane's normalized value from the residual, the
 *   scale, and the norm weight, so no FP32 normalized matrix is required. It
 *   requires streams==4, rank divisible by 64, hidden divisible by 32, and
 *   rows>=128; the weight dtype also needs its block alignment on rank (256
 *   for the K-quants). Otherwise the kernel fails and the caller keeps the
 *   split up projection and HC_READ_MIX.
 *
 * HC_NORM_QUANT_Q8: prefill-only fused norm + inject + Q8_1 quantize for the
 *   int8 down projection. n={hidden,streams,rows}, f[0]=eps. buf0 FP32 residual
 *   [rows,streams,hidden], buf1 FP32 norm weights [streams,hidden], buf2
 *   injection weights [streams,streams*hidden] in u[0] (0 selects Q8_0; Q4_K,
 *   Q5_K, and Q6_K are also accepted), buf3 FP32 injection output
 *   [rows,streams], buf4 FP32 per-(row,stream) scales [rows,streams], buf5 int8
 *   Q8_1 digits [rows,streams*hidden], buf6 float2 Q8_1 block scales
 *   [rows,streams*hidden/32]. It matches the split norm + quantize + inject
 *   arithmetic and lets the planner drop the FP32 normalized matrix.
 *
 * HC_WRITE_NORM_QUANT_Q8: prefill-only fusion of HC_WRITE_COMBINE and
 *   HC_NORM_QUANT_Q8 for one sublayer residual update followed by the next
 *   mixer's norm, Q8_1 quantization, and injection. n={hidden,streams,rows},
 *   f[0]=eps, u[0]=injection weight dtype (0 selects Q8_0; Q4_K, Q5_K, and
 *   Q6_K are also accepted), u[1]=0 stages the updated residual row in LDS for
 *   the norm pass and u[1]=1 re-reads it for A/B measurement. buf0 FP32
 *   residual [rows,streams,hidden] updated in place, buf1 FP32 sublayer output
 *   [rows,hidden], buf2 FP32 injection gates [rows,streams] of the sublayer
 *   being added, buf3 FP32 norm weights [streams,hidden], buf4 packed
 *   injection weights [streams,streams*hidden] in u[0], buf5 FP32 injection
 *   output [rows,streams], buf6 FP32 per-(row,stream) scales [rows,streams],
 *   buf7 int8 Q8_1 digits [rows,streams*hidden], buf8 float2 Q8_1 block scales
 *   [rows,streams*hidden/32]. buf2 and buf5 may be the same buffer range
 *   because the gates are read before the new injection is written; every
 *   other writable overlap is rejected. The arithmetic is the split
 *   HC_WRITE_COMBINE plus HC_NORM_QUANT_Q8 arithmetic, so residual, digits,
 *   scales, and injection are bit-identical. Requires streams==4, hidden
 *   divisible by 4, streams*hidden divisible by 128 (and by 256 for K-quant
 *   injection), and streams*hidden*4 <= 56 KiB for the LDS stage.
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
 *   next mixer: buf7 FP32 norm weights [streams,hidden], buf8 injection
 *   weights [streams,streams*hidden] in u[2] (0 selects Q8_0; Q4_K, Q5_K, and
 *   Q6_K are also accepted), buf9 FP32 injection output
 *   [rows,streams], buf10 FP32 scales [rows,streams], buf11 int8 Q8_1 digits
 *   [rows,streams*hidden], buf12 float2 block scales
 *   [rows,streams*hidden/32]. Every stage keeps the arithmetic of the split op
 *   it replaces; only the memory round trips between them are removed. When the
 *   expert rows are F16 and 16-byte aligned, the reduce reads eight columns per
 *   lane per iteration with a 16-byte vector load unpacked into two float4
 *   accumulators; the per-column arithmetic is unchanged. u[1] selects the norm
 *   operand: 0 stages the updated residual row in LDS,
 *   1 re-reads the row the same workgroup just wrote.
 *
 * HC_CONCAT: prefill-only batched input interleave for the MTP draft block.
 *   n={hidden,streams,rows}. buf0 FP32 [rows,hidden], buf1 FP32
 *   [rows,streams,hidden], buf2 FP32 out [rows*streams,2*hidden]. For each row
 *   r and stream s, output row r*streams+s holds en[r] followed by hn[r,s].
 *
 * DYNAMIC_ADVANCE: graph-only device update of the dynamic parameter buffer.
 *   n[0] is the unsigned position increment (at least 1). It requires the
 *   captured graph's dynamic buffer, leaves the token slot unchanged, and has
 *   no buffer slots. A direct plan execution without the graph parameter
 *   buffer is rejected, because the operation has no scalar fallback.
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
    /* YUUKA_ROUTE_* selector for opcodes whose launch strategy is shared. */
    uint32_t route;
    /* Reserved for pointer alignment; must be zero. */
    uint32_t reserved;
    yuuka_buffer * buf[YUUKA_OP_BUF_SLOTS];
    uint64_t off[YUUKA_OP_BUF_SLOTS];
    uint64_t n[6];
    uint32_t u[4];
    float f[4];
} yuuka_op;

typedef struct yuuka_plan yuuka_plan;
typedef struct yuuka_graph yuuka_graph;

/* ABI compatibility/test shim: production Go submits this operation through the plan (yuuka_plan_add and plan execution) and has no direct call site; retained for ABI compatibility and native tests. */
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
/* ABI compatibility/test shim: production Go submits this operation through the plan (yuuka_plan_add and plan execution) and has no direct call site; retained for ABI compatibility and native tests. */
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
/* ABI compatibility/test shim: production Go submits this operation through the plan (yuuka_plan_add and plan execution) and has no direct call site; retained for ABI compatibility and native tests. */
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
 * n_in must be a multiple of 256 for K-quants and IQ4_XS or 128 for IQ4_NL. The
 * direct entry point has no policy parameters: Q8_0 uses the 64-token direct
 * layout and other dtypes use the portable generic tile; measured direct
 * routes require a plan op with explicit n[3]/u[2]/u[3]. Both calls submit
 * asynchronously on stream and can record completion. */
/* ABI compatibility/test shim: production Go submits this operation through the plan (yuuka_plan_add and plan execution) and has no direct call site; retained for ABI compatibility and native tests. */
YUUKA_API yuuka_status yuuka_quantize_q8_1(yuuka_stream * stream, yuuka_buffer * qs,
                        yuuka_buffer * ds, const yuuka_buffer * x,
                        uint64_t n, uint64_t batch, yuuka_event * completion);
/* ABI compatibility/test shim: production Go submits this operation through the plan (yuuka_plan_add and plan execution) and has no direct call site; retained for ABI compatibility and native tests. */
YUUKA_API yuuka_status yuuka_gemm_mmq(yuuka_stream * stream, yuuka_buffer * out,
                        const yuuka_buffer * qs, const yuuka_buffer * ds,
                        const yuuka_buffer * w, uint64_t n_in, uint64_t n_out,
                        uint64_t batch, uint32_t dtype, yuuka_event * completion);

/* rocBLAS prefill route:
 *
 * out[batch, n_out] = W[n_out, n_in] * x[batch, n_in]
 *
 * x16 must hold batch*n_in FP16 elements and w must hold FP16 weights. out16 is
 * a caller-owned FP16 scratch of n_out*batch elements: rocBLAS accumulates in
 * FP32 and rounds each output once into that scratch, and this call casts it
 * into out, which stays FP32.
 */
/* ABI compatibility/test shim: production Go submits this operation through the plan (yuuka_plan_add and plan execution) and has no direct call site; retained for ABI compatibility and native tests. */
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
/* ABI compatibility/test shim: production Go submits this operation through the plan (yuuka_plan_add and plan execution) and has no direct call site; retained for ABI compatibility and native tests. */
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
/* ABI compatibility/test shim: production Go submits this operation through the plan (yuuka_plan_add and plan execution) and has no direct call site; retained for ABI compatibility and native tests. */
YUUKA_API yuuka_status yuuka_lm_head_ws(yuuka_stream * stream, yuuka_buffer * out,
                        const yuuka_buffer * x, const yuuka_buffer * w,
                        uint64_t n_in, uint64_t n_out, uint64_t rows,
                        uint32_t dtype, yuuka_event * completion);

/* Dequantizes a packed quantized weight matrix into an FP16 scratch:
 *
 * dst[n_out, n_in] = dequant(src[n_out, n_in])
 *
 * src is a packed Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S, IQ3_XXS,
 * IQ4_NL, IQ4_XS, IQ1_M, or Q2_0 matrix. K must contain whole storage blocks:
 * 32 values for IQ4_NL, 64 for Q2_0, and 256 for the other types. The
 * destination holds n_in*n_out*2 bytes. This operation rounds decoded weights
 * to FP16.
 */
/* ABI compatibility/test shim: production Go submits this operation through the plan (yuuka_plan_add and plan execution) and has no direct call site; retained for ABI compatibility and native tests. */
YUUKA_API yuuka_status yuuka_dequant_f16(yuuka_stream * stream, yuuka_buffer * dst,
                        const yuuka_buffer * src, uint64_t n_in, uint64_t n_out,
                        uint32_t dtype, yuuka_event * completion);

/* Converts n contiguous FP32 elements to FP16. The destination must hold
 * n*2 bytes. Used to prepare rocBLAS baseline inputs. */
/* ABI compatibility/test shim: production Go submits this operation through the plan (yuuka_plan_add and plan execution) and has no direct call site; retained for ABI compatibility and native tests. */
YUUKA_API yuuka_status yuuka_cast_f32_to_f16(yuuka_stream * stream, yuuka_buffer * dst,
                        const yuuka_buffer * src, uint64_t n, yuuka_event * completion);

/* Batched quantized/unquantized GEMV:
 *
 * out[batch, n_out] = W[n_out, n_in] * x[batch, n_in]
 *
 * Unlike gemm, this path supports every decode dtype and reuses each packed
 * weight element across the batch. batch is limited to 16.
 */
/* ABI compatibility/test shim: production Go submits this operation through the plan (yuuka_plan_add and plan execution) and has no direct call site; retained for ABI compatibility and native tests. */
YUUKA_API yuuka_status yuuka_gemv_batch(yuuka_stream * stream, yuuka_buffer * out,
                        const yuuka_buffer * x, const yuuka_buffer * w,
                        uint64_t n_in, uint64_t n_out, uint64_t batch,
                        uint32_t dtype, yuuka_event * completion);

/* Plans batch generic device operations into one submission.
 *
 * GEMV, GEMM, GEMM_SWIGLU, LM_HEAD, the generic single-token family (RMSNORM,
 * L2NORM, GATED_RMSNORM, RMSNORM_HEADS, ROPE, ATTENTION, CONV1D, GDN, SILU_MUL,
 * ADD, COPY, SCALE, EMBEDDING, and KV_WRITE), the fused delta-net pair
 * (CONV_L2NORM and RECURRENT_TOKEN), the fused decode matvec pair
 * (GEMV_RESIDUAL and GEMV_PAIR), the chunked prefill family (ATTENTION_PREFILL,
 * RECURRENT_CHUNK, CAST_F16, CAST_BF16, DEQUANT_F16, QUANT_Q8_1, and
 * SILU_MUL_QUANT_Q8_1), and the MoE family are validated when added. The batch,
 * paged, and selected forms are routes on their base opcode:
 *   GEMV              route YUUKA_ROUTE_GEMV_BATCH
 *   RMSNORM           route YUUKA_ROUTE_RMSNORM_BATCH
 *   RMSNORM_HEADS     route YUUKA_ROUTE_RMSNORM_HEADS_BATCH
 *   ROPE              route YUUKA_ROUTE_ROPE_BATCH
 *   EMBEDDING         route YUUKA_ROUTE_EMBEDDING_BATCH
 *   KV_WRITE          routes YUUKA_ROUTE_KV_WRITE_{BATCH,PAGED,PAGED_BATCH}
 *   ATTENTION         route YUUKA_ROUTE_ATTENTION_PAGED
 *   ATTENTION_PREFILL route YUUKA_ROUTE_ATTENTION_PREFILL_PAGED
 *   MOE_ROUTE         route YUUKA_ROUTE_MOE_ROUTE_SELECTED
 * Unsupported dtypes and widths that violate the quantization block layout fail
 * with YUUKA_ERR_UNSUPPORTED; invalid dimensions, batch sizes, and undersized
 * buffers fail with YUUKA_ERR_INVALID_ARGUMENT. A rejected operation is not
 * appended, so execution cannot silently skip it.
 *
 * Slot offsets and overlap: for validated plan slots, off[i] is the byte
 * offset into buf[i] used by both validators and op_ptr-based launchers.
 * Range and alignment checks run at off[i] (never silently at offset 0). A
 * writable span must not partially overlap another slot's span (writable or
 * read-only) unless an explicit in-place contract applies (for example
 * RMSNORM allows exact same-buffer/same-offset spans whose kernel reads each
 * element before writing it after block barriers, and HC_* ops with
 * documented in-place pairs). Dimensions passed to launchers as int are
 * checked to fit INT32_MAX and products are overflow-checked before use.
 *
 * Dynamic positions: ROPE (route BATCH), KV_WRITE (route BATCH),
 * ATTENTION_PREFILL, and the generic single-token operators consume the position
 * passed to yuuka_plan_execute. Prefill plans pass the chunk start. ROPE route
 * BATCH and ATTENTION_PREFILL route PAGED add their descriptor's token
 * displacement. Attention and KV write batches reject ranges beyond their
 * capacity.
 *
 * Buffer layouts for the prefill family:
 *   RMSNORM route BATCH:       buf0 src, buf1 weight, buf2 dst; n={cols,rows,
 *                              src_stride,dst_stride}
 *   RMSNORM_HEADS route BATCH: buf0 src, buf1 weight, buf2 dst; n={size,heads,
 *                              stride,rows}; rows are contiguous
 *                              [rows,heads,stride]
 *   ROPE route BATCH:          buf0 data; n={heads,stride,head_dim,rot_dim,rows,
 *                              row_stride}; u[0]=token displacement
 *   KV_WRITE route BATCH:      buf0 k, buf1 v, buf2 k_cache, buf3 v_cache;
 *                              n={kv_dim,rows}; u[0]=capacity
 *   ATTENTION_PREFILL:         buf0 q, buf1 k_cache, buf2 v_cache, buf3 out;
 *                              n={kv_heads,heads,head_dim,kv_dim,rows};
 *                              u[0]=capacity; u[3] must be zero (gated query
 *                              layout only)
 * Gated RMSNorm and recurrent output activation is SiLU by default.
 * Set u[0] for GATED_RMSNORM or RECURRENT_TOKEN, and u[1] for RECURRENT_CHUNK,
 * to YUUKA_GATE_SIGMOID to use sigmoid.
 *   RECURRENT_CHUNK:     buf0 conv_state (updated in place), buf1 matrix_state
 *                        (updated in place), buf2 qkv (read-only), buf3 z
 *                        (read-only), buf4 alpha, buf5 beta, buf6 conv weights
 *                        (read-only), buf7 dt (read-only), buf8 a (read-only),
 *                        buf9 norm (read-only), buf10 out (written), buf11 conv
 *                        scratch (written);
 *                        buf4 alpha and buf5 beta are read by the gates but
 *                        OVERWRITTEN in place by the triangular path when
 *                        optional buf12 triangular scratch is supplied (do not
 *                        reuse alpha/beta as live inputs afterwards).
 *                        Optional buf13 prepared FP32 Q[rows,groups,128], K
 *                        [rows,groups,128], decay[rows,heads], beta[rows,heads]
 *                        (state=128) is also written scratch. Every slot's
 *                        range is validated at its own off[i]; read-only slots
 *                        and writable slots must not overlap except disjoint
 *                        spans.
 *                        n={rows,groups,heads,state,conv_dim,inner};
 *                        u[0]=conv kernel; f[0]=eps; f[1]=q scale. With
 *                        YUUKA_OP_FLAG_SSM_CONV_APPLIED, buf2 holds the fused
 *                        projection's raw boundary rows and buf11 its convolved
 *                        rows; the op patches the first three rows of each
 *                        32-token tile instead of running the convolution.
 *                        Route 0 keeps the chunk/prepared/split-register
 *                        selection from buf12/buf13. Route
 *                        YUUKA_ROUTE_GDN_ROWSPLIT runs the fused
 *                        per-value-head row-split kernel, needs state=128 and
 *                        rejects buf12/buf13, and requires an 8-byte aligned
 *                        state offset; its arithmetic matches the prepared
 *                        route bit for bit.
 *   EMBEDDING route BATCH: buf0 weight table, buf1 out, buf2 int32 tokens;
 *                        n={cols,rows,row_bytes,vocab}; u[0]=dtype
 *   CAST_F16:            buf0 FP32 src, buf1 FP16 dst; n[0]=elements
 *   CAST_BF16:           buf0 FP32 src, buf1 BF16 dst; n[0]=elements
 *   SILU_MUL:            buf0 and buf1 FP32 gate/up inputs, buf2 output;
 *                        n[0]=elements. With YUUKA_OP_FLAG_SILU_OUT_F16 buf2 is
 *                        F16 instead of FP32; out[0..1] and buf2 offset must be
 *                        4/4/2-byte aligned.
 *   DEQUANT_F16:         buf0 packed weights, buf1 FP16 dst;
 *                        n[0]=n_in, n[1]=n_out, u[0]=dtype
 *   QUANT_Q8_1:          buf0 FP32 src, buf1 int8 dst, buf2 float2 block
 *                        scales; n={n, batch}; n must be a multiple of 128.
 *                        With YUUKA_OP_FLAG_Q8_TILED_OUT buf1 receives the
 *                        tiled Q8 layout (16-byte aligned) and buf2 is not
 *                        written.
 *   SILU_MUL_QUANT_Q8_1: buf0 FP32 gate, buf1 FP32 up, buf2 int8 dst,
 *                        buf3 float2 block scales; n={width,rows}; offsets
 *                        must be aligned to 16, 16, 4 and 8 bytes. With
 *                        YUUKA_OP_FLAG_Q8_TILED_OUT buf2 receives the tiled
 *                        Q8 layout (16-byte aligned) and buf3 is not written.
 *   PREFILL_Q8_0_PAIR:   buf0/1 equal-shaped narrow weights, buf2 shared
 *                        FP32 inputs, buf3/4 FP32 outputs;
 *                        n={n_in,n_out,rows}; u[0]=u[1] selects Q8_0, BF16,
 *                        F16, F32, Q4_K, Q5_K, Q6_K, or IQ4_XS; gfx1151 only,
 *                        n_in aligned to the dtype block and 32, n_out
 *                        multiple of 16. WMMA rounds the inputs and dequantized
 *                        weights to FP16. route 0 is the 16-channel-per-matrix
 *                        paired kernel; route 1
 *                        (YUUKA_ROUTE_PREFILL_PAIR_WIDE) computes 32 channels of
 *                        both matrices per wave when n_out is divisible by 32,
 *                        sharing the activation operand across four WMMA
 *                        accumulators and packing generic decoded weight spans
 *                        directly into the operand layout. Both routes are
 *                        bit-identical. The opcode name is retained for ABI
 *                        compatibility.
 *   GEMM with path MMQ:  buf0 packed weights, buf1 Q8_1 int8 activations,
 *                        buf2 FP32 out, buf3 float2 block scales;
 *                        n={n_in,n_out,rows,direct}; u[0]=Q4_K/Q5_K/Q6_K/Q8_0/IQ4;
 *                        u[2]=explicit direct tile_j (32 or 64);
 *                        u[3]=explicit swizzle (0 or 1);
 *                        n_in must be a multiple of 256 (Q8_0 direct: 128).
 *                        With YUUKA_OP_FLAG_MMQ_TILED_ACT buf1 is the tiled
 *                        Q8 layout and buf3 must be null; requires Q8_0,
 *                        K%128 and N%128 == 0, gfx1151, and at least 64 rows.
 *                        The default consumer is the W8A8 blocked kernel;
 *                        YUUKA_OP_FLAG_MMQ_TILED_LEGACY selects the direct
 *                        tile for A/B. YUUKA_OP_FLAG_MMQ_SILU_F16 writes F16
 *                        round-to-nearest silu(v * f[0]) output instead of
 *                        FP32 and requires at least 96 rows and a 16-byte
 *                        aligned output offset.
 *   GEMM path F16_128 with ATTN_NORM_ROPE: buf0 packed weights, buf1 F16
 *                        activation, buf2 FP32 out, buf3 FP32 head norm
 *                        weights; n[3]=head_dim, n[4]=head_stride,
 *                        n[5]=rot_dim; f[0]=eps, f[1]=rope_base,
 *                        f[2]=token displacement (exact integer); u[2]=u[3]=0.
 *                        Requires F16_ACT, the production 256-channel tile,
 *                        N%256 == 0, and head fields that tile the output.
 *   GEMM path F16_128 with ATTN_KV_STORE: buf0 packed weights, buf1 F16
 *                        activation, buf2 KV pool, buf3 block table, and buf4
 *                        FP32 head norm weights when ATTN_NORM_ROPE is also
 *                        set; without it n[3]=n[4]=0. With ATTN_NORM_ROPE,
 *                        n[3]=head_dim, n[4]=rot_dim; both forms set
 *                        n[5]=block_size, u[2]=capacity, u[3]=pool dtype
 *                        (F32/F16/Q8_0), and f[2]=token displacement. Requires
 *                        F16_ACT, N%256 == 0, and position+displacement+rows
 *                        <= capacity at execution.
 *   GEMM with YUUKA_OP_FLAG_F32_ROUTER_LEGACY: path AUTO or WMMA, F32
 *                        weights of 2048 input by 256 output channels, up to
 *                        4096 rows, and buf1 FP32 activations; keeps the legacy
 *                        64x64 FP32 router tile for A/B measurement. The wide
 *                        104x256 tile is selected from 256 rows otherwise.
 *   GEMM_SWIGLU:         buf0 gate weights, buf1 up weights, buf2 FP32 x,
 *                        buf3 out; n={n_in,n_out,rows}; u[0]=dtype. Both
 *                        weights share dtype and shape; out holds
 *                        silu(W_gate*x) * (W_up*x) in FP32. With
 *                        YUUKA_OP_FLAG_SWIGLU_OUT_F16 buf3 holds the F16
 *                        round-to-nearest image of the same result.
 *   GEMM_SWIGLU_Q8_TILED: buf0 gate weights, buf1 up weights, buf2 Q8_1
 *                        activation digits, buf3 Q8_1 block scales, buf4 tiled
 *                        Q8 output; n={n_in,n_out,rows}; u[0]=Q8_0; requires
 *                        gfx1151, K%128 and N%64 == 0, rows>=64. Writes
 *                        ceil(rows/16)*(n_out/32)*576 bytes; the tile layout
 *                        and values match the split MMQ pair plus
 *                        SILU_MUL_QUANT_Q8_1 bit for bit.
 *   LM_HEAD:             buf0 packed weights, buf1 FP32 x, buf2 FP32 out;
 *                        n={n_in,n_out,rows}; u[0]=dtype. The generic route is
 *                        the streaming form of yuuka_lm_head; route
 *                        YUUKA_ROUTE_LM_HEAD_WIDE selects the wide streaming
 *                        form of yuuka_lm_head_ws. See those entry points for
 *                        input alignment and supported row counts.
 *   MOE_GATE_UP route YUUKA_ROUTE_MOE_GROUPED_WS and MOE_DOWN route
 *                        YUUKA_ROUTE_MOE_GROUPED_WS: the weight-staged grouped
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
 *                        n={n_in,n_out_a,n_out_b,rows}; u[0]=dtype (both
 *                        matrices), u[2]=epilogue. Both matrices are walked over
 *                        the same activation row in one launch, which is the
 *                        decode counterpart of GEMM_SWIGLU and the projection
 *                        merge of the decode plan. rows is zero or one for the
 *                        single-row decode form, and 2..16 for the multi-row
 *                        verify form with row-major [rows,n_in] and
 *                        [rows,n_out] buffers. Rows 2..5 use the packed-span
 *                        pair kernel and rows 6..16 the multi-row streaming
 *                        pair tile. Epilogue 0 writes both rows;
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
 *   KV_WRITE route PAGED:   buf0 k, buf1 v, buf2 k_pool, buf3 v_pool,
 *                           buf4 block table; n[0]=kv_dim; u[0]=block_size;
 *                           u[1]=capacity; u[2]=pool dtype
 *   KV_WRITE route PAGED_BATCH: same buffers; n={kv_dim,rows};
 *                           u[0]=block_size; u[1]=capacity; u[2]=pool dtype
 *   ATTENTION route PAGED:  buf0 q, buf1 k_pool, buf2 v_pool, buf3 out,
 *                           buf4 scores, buf5 block table;
 *                           n={kv_heads,heads,head_dim,kv_dim,score_stride};
 *                           u[0]=block_size; u[1]=capacity; u[2]=pool dtype;
 *                           u[3]=1 selects the dense query layout (no output
 *                           gate), u[3]=0 selects the gated Qwen3.5 layout
 *   ATTENTION_PREFILL route PAGED: buf0 q, buf1 k_pool, buf2 v_pool, buf3 out,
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
 * Expert tensors accept dense matvec dtypes and IQ2_XXS, IQ2_XS, IQ2_S,
 * IQ3_S, IQ3_XXS, IQ1_M, and Q2_0. The grouped and selected kernels implement
 * prefill and decode respectively.
 *   MOE_ROUTE:      buf0 logits [rows,experts], buf1 ids, buf2 weights,
 *                   buf3 counts, buf4 assign_rows, buf5 assign_slots,
 *                   buf6 assign_weights, optional buf7 offsets, optional buf8
 *                   MMQ work-tile descriptors (requires buf7), optional buf9 F16
 *                   work-tile descriptors when YUUKA_OP_FLAG_MOE_F16_TILES is
 *                   set (requires buf7, padded buckets, and no buf8); the
 *                   ordered scatter preserves ascending routing-slot order and
 *                   YUUKA_OP_FLAG_MOE_LEGACY_SCATTER selects the A/B arm;
 *                   n={rows,experts,used}
 *   MOE_ROUTE route YUUKA_ROUTE_MOE_ROUTE_SELECTED: buf0 logits [rows,experts],
 *                   buf1 ids int32[rows*used], buf2 weights F32[rows*used];
 *                   n={rows,experts,used}; offsets are zero. One warp per row
 *                   computes the same top-k ids and normalized weights as the
 *                   generic route without the count memset or assignment bins.
 *                   It serves the one-row decode and the small multi-row
 *                   speculative verify blocks; a prefill tail that consumes the
 *                   bins keeps the generic route.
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
 *   _MOE_GATE_UP (route YUUKA_ROUTE_MOE_SELECTED): buf0 norm [rows,hidden], buf1 ids int32[rows*used],
 *                   buf2 gate_exps, buf3 up_exps, buf4 act [rows*used,ffn]
 *                   holding silu(gate)*up; n={hidden,ffn,rows,used,experts};
 *                   u[0] is the single dtype of both expert matrices
 *   _MOE_DOWN (route YUUKA_ROUTE_MOE_SELECTED):    buf0 act [rows*used,ffn], buf1 ids int32[rows*used],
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
 * IQ2_XXS, IQ2_XS, IQ2_S, and IQ3_S weights are accepted, hidden and ffn must
 * be multiples of 256, and the K width of each op must be a multiple of 256. The
 * grouped assignment inputs are the MOE_ROUTE outputs. Gate/up accepts optional
 * offsets in buf9 and down accepts optional offsets in buf7.
 *   _MOE_GATE_UP (route YUUKA_ROUTE_MOE_Q8): buf0 norm_qs int8[rows,hidden], buf1 norm_ds
 *                   float2[rows,hidden/32], buf2 gate_exps, buf3 up_exps,
 *                   buf4 counts, buf5 assign_rows, buf6 assign_slots,
 *                   buf7 gate_out [rows*used,ffn], buf8 up_out [rows*used,ffn];
 *                   n={hidden,ffn,rows,experts,used}; u[0]=dtype
 *   _MOE_DOWN (route YUUKA_ROUTE_MOE_Q8): buf0 act_qs int8[rows*used,ffn], buf1 act_ds
 *                float2[rows*used,ffn/32], buf2 down_exps, buf3 counts,
 *                buf4 assign_rows, buf5 assign_slots, buf6 out [rows*used,hidden];
 *                n={ffn,hidden,rows,experts,used}; u[0]=dtype
 *
 * Int8 WMMA expert family. These are the grouped kernels over the same Q8_1
 * activation tile, with the assignment bucket walked in tiles of n[5] rows and
 * the int8 weights dotted by 16x16x16 WMMA instead of dp4a. They accept the
 * K-quant expert dtypes (Q4_K, Q5_K, Q6_K), IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S,
 * IQ3_XXS, IQ4_NL, IQ4_XS, and Q2_0. K must be a multiple of 128 for IQ4_NL and Q2_0,
 * and of 256 for the other dtypes. Output width must be a multiple of 128. Optional offsets are in buf9 for gate/up and buf7
 * for down. Q4_K and Q5_K weight offsets must be eight-byte-aligned.
 * The assignment inputs are the MOE_ROUTE outputs. n[5] is
 * the assignment tile width, one of 16, 32, 64, 128, and it is a plan-build-time
 * dispatch decision, not a runtime option.
 *   _MOE_GATE_UP (route YUUKA_ROUTE_MOE_MMQ): buf0 norm_qs int8[rows,hidden], buf1 norm_ds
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
 *   _MOE_DOWN (route YUUKA_ROUTE_MOE_MMQ): buf0 act_qs int8[rows*used,ffn], buf1 act_ds
 *                 float2[rows*used,ffn/32], buf2 down_exps, buf3 counts,
 *                 buf4 assign_rows, buf5 assign_slots, buf6 out [rows*used,hidden]
 *                 (FP32, or BF16 when YUUKA_OP_FLAG_MOE_OUT_BF16 is set),
 *                 optional buf7 offsets, optional buf8 work-tile descriptors;
 *                 n={ffn,hidden,rows,experts,used,tile_j}; u[0]=dtype;
 *                 flags may include YUUKA_OP_FLAG_MOE_COMPACT_ACT (requires
 *                 buf7 offsets) and YUUKA_OP_FLAG_MOE_OUT_BF16.
 *
 * F16 WMMA expert family. These are the grouped kernels over an F16 activation
 * tile; the packed K-quant/IQ weight codes are decoded to F16 once per K64
 * stage and kept in registers across a 128-assignment tile. They serve Q4_K,
 * Q5_K, Q6_K, Q8_0, and the IQ codebooks with K and output width multiples of
 * 256, and require the compact offsets from MOE_ROUTE. The unpadded route walks
 * each compact bucket in 128-assignment tiles and skips the 16-row subtiles past
 * the live bucket rows. With YUUKA_OP_FLAG_MOE_F16_TILES the buckets are
 * 16-row padded (padding entries -1), buf[7] holds the F16 work-tile
 * descriptors from MOE_ROUTE, and one workgroup runs one (expert, token tile,
 * channel tile) item.
 *   _MOE_GATE_UP (route YUUKA_ROUTE_MOE_F16): buf0 norm uint16[rows,hidden], buf1 gate_exps,
 *                    buf2 up_exps, buf3 counts, buf4 assign_rows,
 *                    buf5 out uint16[rows*used,ffn] (compact assignment order;
 *                    padded_rows*ffn when tiled), buf6 offsets, optional buf7 F16
 *                    work-tile descriptors when YUUKA_OP_FLAG_MOE_F16_TILES is
 *                    set; n={hidden,ffn,rows,experts,used}; u[0]=dtype; flags
 *                    may include YUUKA_OP_FLAG_MOE_F16_REFERENCE or
 *                    YUUKA_OP_FLAG_MOE_F16_TILES (exclusive), plus
 *                    YUUKA_OP_FLAG_MOE_F16_WIDE with the tiled route for the
 *                    512-thread 128+128 channel output tile.
 *   _MOE_DOWN (route YUUKA_ROUTE_MOE_F16): buf0 act uint16[rows*used,ffn] (padded_rows*ffn when tiled),
 *                 buf1 down_exps, buf2 counts, buf3 assign_rows,
 *                 buf4 assign_slots, buf5 out float[rows*used,hidden] (or uint16
 *                 when YUUKA_OP_FLAG_MOE_OUT_F16 is set), buf6 offsets, optional
 *                 buf7 F16 work-tile descriptors when
 *                 YUUKA_OP_FLAG_MOE_F16_TILES is set; n={ffn,hidden,rows,experts,used};
 *                 u[0]=dtype; flags may include
 *                 YUUKA_OP_FLAG_MOE_F16_REFERENCE, YUUKA_OP_FLAG_MOE_F16_TILES
 *                 (exclusive), YUUKA_OP_FLAG_MOE_F16_WIDE with the tiled route
 *                 for the 512-thread 256-channel output tile, and
 *                 YUUKA_OP_FLAG_MOE_OUT_F16.
 *
 * Per-layer embedding operations support graph replay at any row count:
 *   PLE_DEQUANT: buf0 packed [rows,cols], buf1 F32 [rows,cols].
 *                n={cols,rows}; u[0]=IQ4_NL/Q8_0/BF16/F16/F32.
 *   PLE_GATE_MUL: buf0 normalized keys, buf1 normalized queries, buf2
 *                 values [rows,hidden], buf3 output. Keys, queries, and
 *                 output are F32 [rows,streams,hidden]. n={hidden,streams,rows}.
 *   PLE_CONV_ADD: buf0 residual, buf1 gated, buf2 conv input (F32 [rows,width]),
 *                 buf3 history F32 [(kernel-1)*dilation,width] (oldest first),
 *                 buf4 weights [width,kernel]. n={width,rows,kernel,dilation};
 *                 u[0]=F32/F16/BF16. Updates residual and history in place.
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
 *                  sparse tile for the 8:1 group (A/B only). route may be
 *                  YUUKA_ROUTE_DEFAULT, YUUKA_ROUTE_QSA_LEGACY, or
 *                  YUUKA_ROUTE_QSA_PIPE_UNSPLIT: route 0 runs the P5.3
 *                  software-pipelined dense and sparse packed tiles on the fast
 *                  8:1 F16 256-wide prefill shapes and takes pre-budget queries
 *                  through the dense tile even when the window crosses the
 *                  selection budget; route 1 keeps the pre-P5.3 dense WMMA route
 *                  and four-query sparse tile for A/B measurement; route 2
 *                  keeps the P5.3 pipeline without the pre-budget dense split
 *                  for A/B measurement.
 *                  n={kv_heads,heads,head_dim,ratio,budget,rows};
 *                  u={block_size,capacity,pool_dtype,displacement}; f[0]=scale.
 * Indexer pools support F32 and F16; main KV also supports Q8_0.
 *
 * Graph capture executes a plan with device-resident dynamic parameters.
 * Position-dependent ops must have a dynamic-parameter kernel; plans containing
 * any other position-dependent op are rejected with YUUKA_ERR_UNSUPPORTED and
 * the caller falls back to normal submission. Ops whose arguments do not depend
 * on the token or position are capturable as-is, EXCEPT rocBLAS GEMM (GEMM path
 * YUUKA_GEMM_PATH_BLAS, F16 or BF16) and BLAS prefill attention: their rocBLAS
 * handles are stream-owned (one handle per stream for F16 BLAS, BF16 BLAS, and
 * BLAS attention, each guarded by its own mutex and destroyed on stream
 * destroy) and rejected with YUUKA_ERR_UNSUPPORTED at graph creation.
 * yuuka_graph_replay requires graph and stream to belong to the same device
 * and a non-NULL completion event to belong to the stream's device. */
YUUKA_API yuuka_status yuuka_graph_create(yuuka_plan * plan, yuuka_stream * stream,
                                          yuuka_buffer * dynamic, int run_tail,
                                          yuuka_graph ** out);
YUUKA_API yuuka_status yuuka_graph_replay(yuuka_graph * graph, yuuka_stream * stream,
                                          yuuka_event * completion);
YUUKA_API yuuka_status yuuka_graph_destroy(yuuka_graph * graph);
YUUKA_API yuuka_status yuuka_plan_create(yuuka_device * dev, yuuka_plan ** out);
YUUKA_API yuuka_status yuuka_plan_destroy(yuuka_plan * plan);
/* Execution and completion event contract:
 * - Validation failures before any work is submitted leave completion untouched.
 * - If execution fails after work may have been submitted (including after
 *   forking a side stream), the bridge first orders the main stream after any
 *   running side range and then still records completion on the main stream
 *   (when completion is non-NULL), returning the non-OK status with the failure
 *   message. Callers must check the return status, and before reusing or
 *   freeing buffers referenced by the failed submission must wait on
 *   completion (or otherwise synchronize the stream).
 */
YUUKA_API yuuka_status yuuka_plan_add(yuuka_plan * plan, const yuuka_op * op);
YUUKA_API yuuka_status yuuka_plan_execute(yuuka_plan * plan, yuuka_stream * stream,
                                          int32_t token, uint32_t position,
                                          int run_tail, yuuka_event * completion);

/* Plan-level optional side-stream schedule. A plan may register ordered,
 * disjoint ranges [begin, end) of operations that execute on a caller-supplied
 * side stream while the remaining operations run on the main stream. begin,
 * end, and join are plan operation indices; the main stream waits for the side
 * range completion before executing operation join. Each range must be ordered
 * after the previous range's join operation and contain no tail operations; the
 * join operation must also not be tail. The plan owns the per-range fork and
 * join events; the streams are caller-owned. Passing a plan with ranges to the
 * plain yuuka_plan_execute or yuuka_graph_create executes or captures every
 * operation serially on the main stream in plan order. */
YUUKA_API yuuka_status yuuka_plan_add_parallel(yuuka_plan * plan, uint64_t begin,
                                               uint64_t end, uint64_t join);
YUUKA_API yuuka_status yuuka_plan_execute_parallel(
    yuuka_plan * plan, yuuka_stream * stream, yuuka_stream * side_stream,
    int32_t token, uint32_t position, int run_tail, yuuka_event * completion);

/* Diagnostic execution path for a side-stream plan. The per-operation timings
 * are recorded on each operation's own stream, so concurrently executed side
 * operations overlap in wall time while their individual durations remain
 * separate. It synchronizes both streams once before returning. */
YUUKA_API yuuka_status yuuka_plan_execute_profiled_parallel(
    yuuka_plan * plan, yuuka_stream * stream, yuuka_stream * side_stream,
    int32_t token, uint32_t position, int run_tail, uint32_t * op_codes,
    uint64_t * op_times_ns, uint64_t capacity, uint64_t * op_count,
    yuuka_event * completion);

/* Diagnostic execution path. Records HIP events around every submitted
 * operation, synchronizes once, and returns per-op codes and elapsed
 * nanoseconds. It is intended for offline attribution, not the hot path. */
YUUKA_API yuuka_status yuuka_plan_execute_profiled(
    yuuka_plan * plan, yuuka_stream * stream, int32_t token, uint32_t position,
    int run_tail, uint32_t * op_codes, uint64_t * op_times_ns,
    uint64_t capacity, uint64_t * op_count, yuuka_event * completion);

/* Captures a side-stream plan with fork/join events; side_stream must differ
 * from stream and both must belong to the plan's device. This is the
 * graph-capture counterpart of yuuka_plan_execute_parallel. */
YUUKA_API yuuka_status yuuka_graph_create_parallel(
    yuuka_plan * plan, yuuka_stream * stream, yuuka_stream * side_stream,
    yuuka_buffer * dynamic, int run_tail, yuuka_graph ** out);

#ifdef __cplusplus
}
#endif

#endif
