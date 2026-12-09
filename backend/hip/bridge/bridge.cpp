#include "yuuka_hip.h"

#include "yuuka_kernels.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <new>
#include <string>
#include <vector>

struct yuuka_device {
    hipDeviceProp_t prop;
    int index;
};

struct yuuka_buffer {
    void * ptr;
    uint64_t bytes;
};

struct yuuka_stream {
    hipStream_t stream;
    // Pinned staging for the two-int32 dynamic parameter update. Reused after
    // the previous replay has completed; calls are serialized per stream.
    int32_t * dynamic_staging;
    void * bf16_blas = nullptr;
    std::mutex bf16_blas_mutex{};
};

struct yuuka_event {
    hipEvent_t event;
};

struct yuuka_plan {
    std::vector<yuuka_op> ops;
    bool gfx1151;
};

struct yuuka_graph {
    hipGraph_t graph;
    hipGraphExec_t exec;
};

namespace {

thread_local std::string g_last_error;

yuuka_status fail(yuuka_status status, const char * format, ...) {
    char buffer[512];
    va_list args;
    va_start(args, format);
    std::vsnprintf(buffer, sizeof(buffer), format, args);
    va_end(args);
    g_last_error = buffer;
    return status;
}

const char * hip_error(hipError_t err) {
    return hipGetErrorString(err);
}

bool is_gfx1151(const char * arch) {
    return std::strncmp(arch, "gfx1151", 7) == 0 && (arch[7] == '\0' || arch[7] == ':');
}

bool check_gemv_shapes(uint64_t n_in, uint32_t dtype) {
    switch (dtype) {
        case YUUKA_DTYPE_F32:
        case YUUKA_DTYPE_F16:
        case YUUKA_DTYPE_BF16:
            return n_in != 0;
        case YUUKA_DTYPE_Q4_0:
        case YUUKA_DTYPE_IQ4_NL:
        case YUUKA_DTYPE_Q5_0:
        case YUUKA_DTYPE_Q8_0:
            return n_in % 32 == 0;
        case YUUKA_DTYPE_Q4_K:
        case YUUKA_DTYPE_IQ4_XS:
        case YUUKA_DTYPE_Q5_K:
        case YUUKA_DTYPE_Q6_K:
            return n_in % 256 == 0;
        default:
            return false;
    }
}

bool checked_row_bytes(uint64_t n_in, uint32_t dtype, uint64_t * out) {
    uint64_t blocks = 0;
    switch (dtype) {
        case YUUKA_DTYPE_F32:
            return !__builtin_mul_overflow(n_in, uint64_t(4), out);
        case YUUKA_DTYPE_F16:
        case YUUKA_DTYPE_BF16:
            return !__builtin_mul_overflow(n_in, uint64_t(2), out);
        case YUUKA_DTYPE_Q4_0:
        case YUUKA_DTYPE_IQ4_NL:
            blocks = n_in / 32;
            return !__builtin_mul_overflow(blocks, uint64_t(18), out);
        case YUUKA_DTYPE_Q5_0:
            blocks = n_in / 32;
            return !__builtin_mul_overflow(blocks, uint64_t(22), out);
        case YUUKA_DTYPE_Q8_0:
            blocks = n_in / 32;
            return !__builtin_mul_overflow(blocks, uint64_t(34), out);
        case YUUKA_DTYPE_Q4_K:
            blocks = n_in / 256;
            return !__builtin_mul_overflow(blocks, uint64_t(144), out);
        case YUUKA_DTYPE_Q5_K:
            blocks = n_in / 256;
            return !__builtin_mul_overflow(blocks, uint64_t(176), out);
        case YUUKA_DTYPE_Q6_K:
            blocks = n_in / 256;
            return !__builtin_mul_overflow(blocks, uint64_t(210), out);
        case YUUKA_DTYPE_IQ4_XS:
            return !__builtin_mul_overflow(n_in / 256, uint64_t(136), out);
        default:
            return false;
    }
}

// check_moe_iq_dtype reports whether a dtype is one of the IQ codebooks the MoE
// kernels decode, whose rows hold 256-value blocks. The Q8_1 expert route
// serves these alone.
bool check_moe_iq_dtype(uint64_t n_in, uint32_t dtype) {
    switch (dtype) {
        case YUUKA_DTYPE_IQ2_XXS:
        case YUUKA_DTYPE_IQ2_S:
        case YUUKA_DTYPE_IQ3_S:
            return n_in % 256 == 0;
        default:
            return false;
    }
}

// check_moe_dtype reports whether the MoE expert kernels decode a dtype. It
// accepts the general matvec dtypes plus the IQ2/IQ3 codebooks, which only the
// MoE kernels and yuuka_dequant_f16 read; general GEMV, GEMM, and LM-head
// validation keeps using check_gemv_shapes so those paths stay closed.
bool check_moe_dtype(uint64_t n_in, uint32_t dtype) {
    switch (dtype) {
        case YUUKA_DTYPE_IQ3_XXS:
            return n_in % 256 == 0;
        case YUUKA_DTYPE_Q2_0:
            return n_in % 64 == 0;
        case YUUKA_DTYPE_IQ2_XXS:
        case YUUKA_DTYPE_IQ2_S:
        case YUUKA_DTYPE_IQ3_S:
            return check_moe_iq_dtype(n_in, dtype);
        default:
            return check_gemv_shapes(n_in, dtype);
    }
}

// moe_row_bytes returns the packed byte stride of one expert weight row. It
// mirrors checked_row_bytes and adds the 66, 82, and 110 byte IQ blocks.
bool moe_row_bytes(uint64_t n_in, uint32_t dtype, uint64_t * out) {
    uint64_t blocks = 0;
    switch (dtype) {
        case YUUKA_DTYPE_IQ3_XXS:
            return !__builtin_mul_overflow(n_in / 256, uint64_t(98), out);
        case YUUKA_DTYPE_Q2_0:
            return !__builtin_mul_overflow(n_in / 64, uint64_t(18), out);
        case YUUKA_DTYPE_IQ2_XXS:
            blocks = n_in / 256;
            return !__builtin_mul_overflow(blocks, uint64_t(66), out);
        case YUUKA_DTYPE_IQ2_S:
            blocks = n_in / 256;
            return !__builtin_mul_overflow(blocks, uint64_t(82), out);
        case YUUKA_DTYPE_IQ3_S:
            blocks = n_in / 256;
            return !__builtin_mul_overflow(blocks, uint64_t(110), out);
        default:
            return checked_row_bytes(n_in, dtype, out);
    }
}

bool kv_dtype_ok(uint32_t dtype) {
    return dtype == YUUKA_DTYPE_F32 || dtype == YUUKA_DTYPE_F16 ||
           dtype == YUUKA_DTYPE_Q8_0;
}

bool kv_row_bytes(uint32_t dtype, uint64_t kv_dim, uint64_t * out) {
    switch (dtype) {
        case YUUKA_DTYPE_F32:
            return !__builtin_mul_overflow(kv_dim, uint64_t(4), out);
        case YUUKA_DTYPE_F16:
            return !__builtin_mul_overflow(kv_dim, uint64_t(2), out);
        case YUUKA_DTYPE_Q8_0:
            return !__builtin_mul_overflow((kv_dim + 31) / 32, uint64_t(34), out);
        default:
            return false;
    }
}

bool kv_pool_bytes(uint32_t dtype, uint64_t blocks, uint64_t block_size,
                   uint64_t kv_dim, uint64_t * out) {
    uint64_t row_bytes = 0;
    uint64_t rows = 0;
    if (!kv_row_bytes(dtype, kv_dim, &row_bytes) ||
        __builtin_mul_overflow(blocks, block_size, &rows) ||
        __builtin_mul_overflow(rows, row_bytes, out)) {
        return false;
    }
    return true;
}

bool checked_float_bytes(uint64_t elements, uint64_t * out) {
    return !__builtin_mul_overflow(elements, uint64_t(sizeof(float)), out);
}

bool buffer_range_ok(const yuuka_buffer * buf, uint64_t offset, uint64_t bytes) {
    return buf != nullptr && offset <= buf->bytes && bytes <= buf->bytes - offset;
}

bool aligned_op_range(const yuuka_op & op, int slot, uint64_t bytes, uint64_t alignment) {
    return op.off[slot] % alignment == 0 &&
           buffer_range_ok(op.buf[slot], op.off[slot], bytes);
}

// check_q8_1_layout checks the Q8_1 activation pair used by the MMQ route: the
// int8 tile holds batch*n bytes and the scale tile holds batch*(n/32) float2
// entries. The plain quantizer requires n to be a multiple of 128 because one
// warp covers 128 contiguous values; the MMQ GEMM additionally requires n_in to
// be a multiple of 256, which check_gemv_shapes already enforces for K-quants.
yuuka_status check_q8_1_layout(uint64_t n, uint64_t batch, const yuuka_buffer * qs,
                               uint64_t qs_offset, const yuuka_buffer * ds,
                               uint64_t ds_offset) {
    if (n == 0 || batch == 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "q8_1 dimensions must be positive");
    }
    if (n % 128 != 0) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "q8_1 width %llu is not a multiple of 128",
                    static_cast<unsigned long long>(n));
    }
    uint64_t elements = 0;
    uint64_t quant_bytes = 0;
    uint64_t scale_bytes = 0;
    if (__builtin_mul_overflow(n, batch, &elements) ||
        __builtin_mul_overflow(elements, uint64_t(1), &quant_bytes) ||
        __builtin_mul_overflow((n / 32) * uint64_t(2 * sizeof(float)), batch,
                               &scale_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "q8_1 dimensions overflow");
    }
    if (!buffer_range_ok(qs, qs_offset, quant_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "q8_1 quantized buffer is too small");
    }
    if (!buffer_range_ok(ds, ds_offset, scale_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "q8_1 scale buffer is too small");
    }
    return YUUKA_OK;
}

// validate_q8_1_quantize checks the quantizer call: the FP32 source must hold
// batch*n elements on top of the Q8_1 pair.
yuuka_status validate_q8_1_quantize(uint64_t n, uint64_t batch,
                                    const yuuka_buffer * x, uint64_t x_offset,
                                    const yuuka_buffer * qs, uint64_t qs_offset,
                                    const yuuka_buffer * ds, uint64_t ds_offset) {
    yuuka_status status = check_q8_1_layout(n, batch, qs, qs_offset, ds, ds_offset);
    if (status != YUUKA_OK) {
        return status;
    }
    uint64_t input_bytes = 0;
    if (__builtin_mul_overflow(n * batch, uint64_t(sizeof(float)), &input_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "q8_1 dimensions overflow");
    }
    if (!buffer_range_ok(x, x_offset, input_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "q8_1 input buffer is too small");
    }
    return YUUKA_OK;
}

// validate_quantize_plan_op checks a Q8_1 activation quantization plan
// operation: buf0 is the FP32 source, buf1 the int8 destination, buf2 the
// float2 block scales, and n is {width, rows}.
yuuka_status validate_quantize_plan_op(const yuuka_op & op) {
    for (int i = 0; i < 3; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "quantize q8_1 buffer %d is null", i);
        }
    }
    return validate_q8_1_quantize(op.n[0], op.n[1], op.buf[0], op.off[0], op.buf[1],
                                  op.off[1], op.buf[2], op.off[2]);
}

yuuka_status validate_silu_mul_quantize_plan_op(const yuuka_op & op) {
    const uint64_t n = op.n[0];
    const uint64_t rows = op.n[1];
    const yuuka_status status = validate_q8_1_quantize(
        n, rows, op.buf[0], op.off[0], op.buf[2], op.off[2], op.buf[3], op.off[3]);
    if (status != YUUKA_OK) {
        return status;
    }
    const uint64_t elements = n * rows;
    const uint64_t bytes[] = {elements * 4, elements * 4, elements, elements / 4};
    if (!buffer_range_ok(op.buf[1], op.off[1], bytes[1])) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "silu q8_1 up buffer is too small");
    }
    if (op.off[0] % 16 != 0 || op.off[1] % 16 != 0 ||
        op.off[2] % 4 != 0 || op.off[3] % 8 != 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "silu q8_1 buffer offset is unaligned");
    }
    for (int dst = 2; dst < 4; ++dst) {
        for (int src = 0; src < dst; ++src) {
            if (op.buf[src] == op.buf[dst] && op.off[src] < op.off[dst] + bytes[dst] &&
                op.off[dst] < op.off[src] + bytes[src]) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT, "silu q8_1 output overlaps buffer %d", src);
            }
        }
    }
    return YUUKA_OK;
}

// validate_gemv_plan_op checks a GEMV or GEMV_BATCH operation before it enters
// the plan. Unsupported dtypes and block-misaligned widths are capability
// failures; invalid dimensions and undersized buffers are argument failures.
// The check mirrors the direct GEMV entry points so a plan cannot silently
// submit an operation that the direct API would reject.
yuuka_status validate_gemv_plan_op(const yuuka_op & op, bool batched) {
    for (int i = 0; i < 3; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemv op buffer %d is null", i);
        }
    }
    const uint64_t n_in = op.n[0];
    const uint64_t n_out = op.n[1];
    const uint64_t batch = batched ? op.n[2] : 1;
    const uint32_t dtype = op.u[0];
    if (!check_gemv_shapes(n_in, dtype)) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "unsupported gemv dtype %u or input width %llu",
                    dtype, static_cast<unsigned long long>(n_in));
    }
    if (n_out == 0 || batch == 0 || (batched && batch > 16)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "invalid gemv output width %llu or batch %llu",
                    static_cast<unsigned long long>(n_out),
                    static_cast<unsigned long long>(batch));
    }
    uint64_t weight_bytes = 0;
    uint64_t weight_row_bytes = 0;
    uint64_t input_elements = 0;
    uint64_t output_elements = 0;
    if (!checked_row_bytes(n_in, dtype, &weight_row_bytes) ||
        __builtin_mul_overflow(weight_row_bytes, n_out, &weight_bytes) ||
        __builtin_mul_overflow(n_in, batch, &input_elements) ||
        __builtin_mul_overflow(n_out, batch, &output_elements)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemv dimensions overflow");
    }
    uint64_t input_bytes = 0;
    uint64_t output_bytes = 0;
    if (__builtin_mul_overflow(input_elements, uint64_t(sizeof(float)), &input_bytes) ||
        __builtin_mul_overflow(output_elements, uint64_t(sizeof(float)), &output_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemv dimensions overflow");
    }
    if (!buffer_range_ok(op.buf[0], op.off[0], weight_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemv weight buffer is too small");
    }
    if (!buffer_range_ok(op.buf[1], op.off[1], input_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemv input buffer is too small");
    }
    if (!buffer_range_ok(op.buf[2], op.off[2], output_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemv output buffer is too small");
    }
    return YUUKA_OK;
}

bool check_stream_width(uint64_t n_in, uint32_t dtype) {
    const uint64_t alignment =
        dtype == YUUKA_DTYPE_BF16 || dtype == YUUKA_DTYPE_IQ4_NL ? 32 : 256;
    return check_gemv_shapes(n_in, dtype) && n_in % alignment == 0;
}

// validate_lm_head_plan_op checks the streaming LM head operation. It accepts
// the same dtypes as the GEMV family, with the streaming K alignment, and
// caps the row block at 16 because the
// accumulators live in registers.
yuuka_status validate_lm_head_plan_op(const yuuka_op & op) {
    for (int i = 0; i < 3; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "lm head buffer %d is null", i);
        }
    }
    const uint64_t n_in = op.n[0];
    const uint64_t n_out = op.n[1];
    const uint64_t rows = op.n[2];
    const uint32_t dtype = op.u[0];
    if (!check_stream_width(n_in, dtype)) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "unsupported lm head dtype %u or input width %llu",
                    dtype, static_cast<unsigned long long>(n_in));
    }
    if (n_out == 0 || rows == 0 || rows > 16) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "invalid lm head output width %llu or row block %llu",
                    static_cast<unsigned long long>(n_out),
                    static_cast<unsigned long long>(rows));
    }
    if ((op.off[0] % 16) != 0 || (op.off[1] % 16) != 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "lm head offsets must be 16-byte aligned");
    }
    uint64_t row_bytes = 0;
    uint64_t weight_bytes = 0;
    uint64_t input_bytes = 0;
    uint64_t output_bytes = 0;
    if (!checked_row_bytes(n_in, dtype, &row_bytes) ||
        __builtin_mul_overflow(row_bytes, n_out, &weight_bytes) ||
        __builtin_mul_overflow(n_in, rows * uint64_t(sizeof(float)), &input_bytes) ||
        __builtin_mul_overflow(n_out, rows * uint64_t(sizeof(float)), &output_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "lm head dimensions overflow");
    }
    if (!buffer_range_ok(op.buf[0], op.off[0], weight_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "lm head weight buffer is too small");
    }
    if (!buffer_range_ok(op.buf[1], op.off[1], input_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "lm head input buffer is too small");
    }
    if (!buffer_range_ok(op.buf[2], op.off[2], output_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "lm head output buffer is too small");
    }
    return YUUKA_OK;
}

// validate_gemv_i8_plan_op checks an int8 decode matvec: weights, the Q8_1
// digits and block scales of the activation, and one FP32 output row.
// check_stream_matvec_shapes applies the LM_HEAD shape rules that the two fused
// streaming forms share: a packed dtype the kernel implements, a 256-aligned
// input width, a bounded row block, 16-byte aligned offsets, and the derived
// buffer sizes.
struct stream_matvec_sizes {
    uint64_t row_bytes = 0;
    uint64_t weight_bytes = 0;
    uint64_t input_bytes = 0;
    uint64_t output_bytes = 0;
};

yuuka_status check_stream_matvec_shapes(const yuuka_op & op, uint64_t max_rows,
                                        stream_matvec_sizes * sizes) {
    const uint64_t n_in = op.n[0];
    const uint64_t n_out = op.n[1];
    const uint64_t rows = op.n[2];
    if (!check_stream_width(n_in, op.u[0])) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unsupported dtype %u or input width %llu",
                    op.u[0], static_cast<unsigned long long>(n_in));
    }
    if (n_out == 0 || rows == 0 || rows > max_rows) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "invalid output width %llu or row block %llu",
                    static_cast<unsigned long long>(n_out),
                    static_cast<unsigned long long>(rows));
    }
    for (int i = 0; i < 4; ++i) {
        if ((op.off[i] % 16) != 0) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "stream matvec offsets must be"
                                                   " 16-byte aligned");
        }
    }
    uint64_t row_bytes = 0;
    if (!checked_row_bytes(n_in, op.u[0], &row_bytes) ||
        __builtin_mul_overflow(row_bytes, n_out, &sizes->weight_bytes) ||
        __builtin_mul_overflow(n_in, rows * uint64_t(sizeof(float)), &sizes->input_bytes) ||
        __builtin_mul_overflow(n_out, rows * uint64_t(sizeof(float)),
                               &sizes->output_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "stream matvec dimensions overflow");
    }
    sizes->row_bytes = row_bytes;
    return YUUKA_OK;
}

// validate_lm_head_ws_plan_op checks the weight-staged multi-row streaming
// form. It accepts the same dtypes and K alignment as the 16-row streaming
// head and bounds the submission at 512 rows, which is the widest chunk the
// kernel stages.
yuuka_status validate_lm_head_ws_plan_op(const yuuka_op & op) {
    for (int i = 0; i < 3; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "lm head ws buffer %d is null", i);
        }
    }
    stream_matvec_sizes sizes;
    yuuka_status status = check_stream_matvec_shapes(op, 512, &sizes);
    if (status != YUUKA_OK) {
        return status;
    }
    if (!buffer_range_ok(op.buf[0], op.off[0], sizes.weight_bytes) ||
        !buffer_range_ok(op.buf[1], op.off[1], sizes.input_bytes) ||
        !buffer_range_ok(op.buf[2], op.off[2], sizes.output_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "lm head ws buffer is too small");
    }
    return YUUKA_OK;
}

// validate_gemv_residual_plan_op checks the streaming matvec with the residual
// epilogue: buf0 weights, buf1 x, buf2 out, buf3 residual. out may alias the
// residual row, so both ranges are checked independently.
yuuka_status validate_gemv_residual_plan_op(const yuuka_op & op) {
    for (int i = 0; i < 4; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemv residual buffer %d is null", i);
        }
    }
    stream_matvec_sizes sizes;
    yuuka_status status = check_stream_matvec_shapes(op, 16, &sizes);
    if (status != YUUKA_OK) {
        return status;
    }
    if (!buffer_range_ok(op.buf[0], op.off[0], sizes.weight_bytes) ||
        !buffer_range_ok(op.buf[1], op.off[1], sizes.input_bytes) ||
        !buffer_range_ok(op.buf[2], op.off[2], sizes.output_bytes) ||
        !buffer_range_ok(op.buf[3], op.off[3], sizes.output_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemv residual buffer is too small");
    }
    return YUUKA_OK;
}

// validate_gemv_pair_plan_op checks the two-matrix streaming form: buf0 and buf1
// are packed matrices that may differ in dtype and width, buf2 is the shared
// activation row, and buf3/buf4 are their outputs. Epilogue 0 writes both rows;
// epilogue 1 is the SwiGLU product, which needs equal widths and leaves buf4
// unused.
yuuka_status validate_gemv_pair_plan_op(const yuuka_op & op) {
    const uint64_t n_out_a = op.n[1];
    const uint64_t n_out_b = op.n[2];
    const uint32_t epilogue = op.u[2];
    if (epilogue > 1) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "unknown gemv pair epilogue %u", epilogue);
    }
    for (int i = 0; i < 4; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemv pair buffer %d is null", i);
        }
    }
    if (epilogue == 1 && (n_out_a != n_out_b || op.buf[4] != nullptr)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "gemv swiglu pair needs equal widths and no second output");
    }
    if (epilogue == 0 && op.buf[4] == nullptr) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemv pair buffer 4 is null");
    }
    const uint64_t n_in = op.n[0];
    if (!check_stream_width(n_in, op.u[0])) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unsupported gemv pair dtype %u or input"
                                          " width %llu",
                    op.u[0], static_cast<unsigned long long>(n_in));
    }
    if (op.u[1] != 0 && op.u[1] != op.u[0]) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "gemv pair needs one dtype for both matrices, got %u and %u",
                    op.u[0], op.u[1]);
    }
    if (n_out_a == 0 || n_out_b == 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid gemv pair output widths");
    }
    for (int i = 0; i < 5; ++i) {
        if ((op.off[i] % 16) != 0) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "gemv pair offsets must be 16-byte aligned");
        }
    }
    uint64_t row_bytes = 0;
    uint64_t weight_bytes_a = 0;
    uint64_t weight_bytes_b = 0;
    uint64_t input_bytes = 0;
    uint64_t output_bytes_a = 0;
    uint64_t output_bytes_b = 0;
    if (!checked_row_bytes(n_in, op.u[0], &row_bytes) ||
        __builtin_mul_overflow(row_bytes, n_out_a, &weight_bytes_a) ||
        __builtin_mul_overflow(row_bytes, n_out_b, &weight_bytes_b) ||
        __builtin_mul_overflow(n_in, uint64_t(sizeof(float)), &input_bytes) ||
        __builtin_mul_overflow(n_out_a, uint64_t(sizeof(float)), &output_bytes_a) ||
        __builtin_mul_overflow(n_out_b, uint64_t(sizeof(float)), &output_bytes_b)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemv pair dimensions overflow");
    }
    if (!buffer_range_ok(op.buf[0], op.off[0], weight_bytes_a) ||
        !buffer_range_ok(op.buf[1], op.off[1], weight_bytes_b) ||
        !buffer_range_ok(op.buf[2], op.off[2], input_bytes) ||
        !buffer_range_ok(op.buf[3], op.off[3], output_bytes_a) ||
        (epilogue == 0 && !buffer_range_ok(op.buf[4], op.off[4], output_bytes_b))) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemv pair buffer is too small");
    }
    return YUUKA_OK;
}

yuuka_status validate_prefill_q8_0_pair(const yuuka_op & op) {
    const uint64_t width = op.n[0], rank = op.n[1], rows = op.n[2];
    if (width == 0 || rank == 0 || rows == 0 ||
        width > INT32_MAX || rank > INT32_MAX || rows > INT32_MAX) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid prefill Q8_0 pair dimensions");
    }
    if (op.u[0] != YUUKA_DTYPE_Q8_0 || op.u[1] != YUUKA_DTYPE_Q8_0 ||
        width % 128 != 0 || rank % 16 != 0) {
        return fail(YUUKA_ERR_UNSUPPORTED, "prefill Q8_0 pair needs Q8_0 weights, width divisible by 128 and rank divisible by 16");
    }
    const uint64_t weight_bytes = (width / 32) * 34 * rank;
    const uint64_t out_bytes = rows * rank * sizeof(float);
    const uint64_t bytes[] = {weight_bytes, weight_bytes, rows * width * sizeof(float),
                              out_bytes, out_bytes};
    constexpr uint64_t align[] = {2, 2, 16, 4, 4};
    for (int i = 0; i < 5; ++i) {
        if (op.off[i] % align[i] != 0 || !buffer_range_ok(op.buf[i], op.off[i], bytes[i])) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid prefill Q8_0 pair buffer %d range or alignment", i);
        }
    }
    for (int dst = 3; dst < 5; ++dst) {
        for (int src = 0; src < dst; ++src) {
            if (op.buf[src] == op.buf[dst] && op.off[src] < op.off[dst] + bytes[dst] &&
                op.off[dst] < op.off[src] + bytes[src]) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT, "prefill Q8_0 pair output overlaps buffer %d", src);
            }
        }
    }
    return YUUKA_OK;
}

yuuka_status validate_gemv_i8_plan_op(const yuuka_op & op) {
    const uint32_t source = op.u[1];
    if (source > 1) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "unknown int8 gemv activation source %u",
                    source);
    }
    // The output always lives in buf[3]; the fused form leaves buf[2] unused.
    for (int i = 0; i < 4; ++i) {
        if (i == 2 && source == 1) {
            continue;
        }
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "int8 gemv buffer %d is null", i);
        }
    }
    const uint64_t n_in = op.n[0];
    const uint64_t n_out = op.n[1];
    const uint32_t dtype = op.u[0];
    if (n_in == 0 || n_out == 0 || n_in % 256 != 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "invalid int8 gemv shape %llu -> %llu",
                    static_cast<unsigned long long>(n_in),
                    static_cast<unsigned long long>(n_out));
    }
    const bool k_quant = dtype == YUUKA_DTYPE_Q4_K || dtype == YUUKA_DTYPE_Q5_K ||
                         dtype == YUUKA_DTYPE_Q6_K;
    if (!k_quant && dtype != YUUKA_DTYPE_Q8_0) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unsupported int8 gemv dtype %u", dtype);
    }
    uint64_t row_bytes = 0;
    uint64_t weight_bytes = 0;
    uint64_t digit_bytes = 0;
    uint64_t scale_bytes = 0;
    uint64_t out_bytes = 0;
    if (!checked_row_bytes(n_in, dtype, &row_bytes) ||
        __builtin_mul_overflow(row_bytes, n_out, &weight_bytes) ||
        __builtin_mul_overflow(n_in, uint64_t(1), &digit_bytes) ||
        __builtin_mul_overflow(n_in / 32, uint64_t(2 * sizeof(float)), &scale_bytes) ||
        __builtin_mul_overflow(n_out, uint64_t(sizeof(float)), &out_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "int8 gemv dimensions overflow");
    }
    if (!buffer_range_ok(op.buf[0], op.off[0], weight_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "int8 gemv weight buffer is too small");
    }
    if (source == 0) {
        if (!buffer_range_ok(op.buf[1], op.off[1], digit_bytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "int8 gemv digit buffer is too small");
        }
        if (!buffer_range_ok(op.buf[2], op.off[2], scale_bytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "int8 gemv scale buffer is too small");
        }
    } else if (!buffer_range_ok(op.buf[1], op.off[1], n_in * sizeof(float))) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "int8 gemv activation buffer is too small");
    }
    if (!buffer_range_ok(op.buf[3], op.off[3], out_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "int8 gemv output buffer is too small");
    }
    return YUUKA_OK;
}

struct plan_span {
    uint64_t bytes;
    uint64_t alignment;
    bool writable = false;
    bool optional = false;
};

yuuka_status validate_plan_spans(const yuuka_op & op, std::initializer_list<plan_span> spans) {
    const auto * all = spans.begin();
    for (size_t i = 0; i < spans.size(); ++i) {
        if (all[i].optional && op.buf[i] == nullptr) continue;
        if (!aligned_op_range(op, int(i), all[i].bytes, all[i].alignment)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "op %u has an invalid buffer %zu", op.code, i);
        }
        for (size_t j = 0; j < i; ++j) {
            if ((all[i].writable || all[j].writable) && op.buf[i] == op.buf[j] &&
                op.off[i] < op.off[j] + all[j].bytes && op.off[j] < op.off[i] + all[i].bytes) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT, "op %u buffers %zu and %zu overlap", op.code, i, j);
            }
        }
    }
    return YUUKA_OK;
}

// q6k_packed_shape admits exactly the measured Direct Q6_K cells that the
// prepacked tile layout serves.
bool q6k_packed_shape(uint64_t n_in, uint64_t n_out, int64_t rows) {
    return n_in == 2560 && rows >= 64 && rows <= 1024 &&
           (n_out == 6144 || n_out == 10240 || n_out == 12288);
}

// check_mmq_weights admits the int8 MMQ weight dtypes. Q8_0 has no generic tile:
// the direct layout is its only form, so its shape must also be one the direct
// layout serves, and every other Q8_0 shape has to stay on the WMMA route.
yuuka_status check_mmq_weights(uint64_t n_in, uint64_t n_out, uint64_t batch,
                               uint32_t dtype) {
    switch (dtype) {
        case YUUKA_DTYPE_Q4_K:
        case YUUKA_DTYPE_Q5_K:
        case YUUKA_DTYPE_Q6_K:
        case YUUKA_DTYPE_IQ4_NL:
        case YUUKA_DTYPE_IQ4_XS:
            return YUUKA_OK;
        case YUUKA_DTYPE_Q8_0:
            if (yuuka::mmq_direct_serves(dtype, n_in, n_out, batch)) {
                return YUUKA_OK;
            }
            return fail(YUUKA_ERR_UNSUPPORTED,
                        "Q8_0 mmq requires 128-aligned input and output widths and at "
                        "least 64 rows, got %llu -> %llu at %llu rows",
                        static_cast<unsigned long long>(n_in),
                        static_cast<unsigned long long>(n_out),
                        static_cast<unsigned long long>(batch));
        default:
            return fail(YUUKA_ERR_UNSUPPORTED,
                        "mmq weights must be Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL, or IQ4_XS, got %u",
                        dtype);
    }
}

// validate_gemm_plan_op checks a prefill GEMM operation. Path AUTO and WMMA
// read FP32 activations and accept every supported weight dtype. Path BLAS is
// the rocBLAS FP16 baseline and therefore requires FP16 activations.
// MMQ requires the Q8_1 activation pair and one of the int8 weight dtypes.
yuuka_status validate_gemm_plan_op(const yuuka_op & op) {
    for (int i = 0; i < 3; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm op buffer %d is null", i);
        }
    }
    const uint64_t n_in = op.n[0];
    const uint64_t n_out = op.n[1];
    const uint64_t batch = op.n[2];
    const uint32_t dtype = op.u[0];
    const uint32_t path = op.u[1];
    const bool packed_hc = path == YUUKA_GEMM_PATH_BF16_HC_PACKED;
    const bool wide_f16 = path == YUUKA_GEMM_PATH_F16_128;
    const bool wide_f16_act = wide_f16 && (op.flags & YUUKA_OP_FLAG_F16_ACT) != 0;
    const bool ssm_conv = wide_f16 && (op.flags & YUUKA_OP_FLAG_SSM_CONV) != 0;
    const bool input_16bit = path == YUUKA_GEMM_PATH_BLAS || packed_hc;
    if ((op.flags & YUUKA_OP_FLAG_F16_ACT) != 0 && !wide_f16) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "F16 activation flag requires the wide F16 path");
    }
    if ((op.flags & YUUKA_OP_FLAG_SSM_CONV) != 0 && !wide_f16) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "SSM convolution flag requires the wide F16 path");
    }
    if (ssm_conv && !wide_f16_act) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "fused SSM convolution requires the F16 activation flag");
    }
    if (!check_gemv_shapes(n_in, dtype)) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "unsupported gemm dtype %u or input width %llu",
                    dtype, static_cast<unsigned long long>(n_in));
    }
    if (path != YUUKA_GEMM_PATH_AUTO && path != YUUKA_GEMM_PATH_BLAS &&
        path != YUUKA_GEMM_PATH_WMMA && path != YUUKA_GEMM_PATH_MMQ &&
        !packed_hc && !wide_f16) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unknown gemm path %u", path);
    }
    if (wide_f16 && (dtype != YUUKA_DTYPE_Q8_0 && dtype != YUUKA_DTYPE_BF16 &&
                     dtype != YUUKA_DTYPE_F16)) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "wide F16 GEMM requires Q8_0, BF16, or F16 weights, got %u", dtype);
    }
    if (wide_f16 && (n_in % 64 != 0 || n_out % 128 != 0 || batch < 128)) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "wide F16 GEMM needs K%%64 and N%%128 == 0 and at least 128 rows");
    }
    if (wide_f16) {
        const uint32_t channel_tile = op.u[2];
        const uint32_t threads = op.u[3];
        if (channel_tile != 0 && channel_tile != 128 && channel_tile != 256) {
            return fail(YUUKA_ERR_UNSUPPORTED, "wide F16 GEMM channel tile must be 0, 128, or 256");
        }
        if (threads != 0 && threads != 256 && threads != 512) {
            return fail(YUUKA_ERR_UNSUPPORTED, "wide F16 GEMM thread count must be 0, 256, or 512");
        }
        if (channel_tile == 256 && n_out % 256 != 0) {
            return fail(YUUKA_ERR_UNSUPPORTED, "the 256-channel F16 tile needs N%%256 == 0");
        }
        if (ssm_conv) {
            if (n_out % 256 != 0 || n_out % 4 != 0) {
                return fail(YUUKA_ERR_UNSUPPORTED,
                            "the fused SSM convolution needs N%%256 and N%%4 == 0");
            }
            if ((channel_tile != 0 && channel_tile != 256) ||
                (threads != 0 && threads != 512)) {
                return fail(YUUKA_ERR_UNSUPPORTED,
                            "the fused SSM convolution needs the 256-channel, 512-thread tile");
            }
            if (op.buf[3] == nullptr || op.buf[4] == nullptr) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "the fused SSM convolution needs the raw-row and tap buffers");
            }
        }
    }
    if (packed_hc && (dtype != YUUKA_DTYPE_BF16 || n_in != 10240 || n_out != 320 ||
                      batch < 32 || batch > 4096)) {
        return fail(YUUKA_ERR_UNSUPPORTED, "packed HC BF16 GEMM requires 10240 x 320 and 32..4096 rows");
    }
    if (packed_hc && ((op.flags & YUUKA_OP_FLAG_BF16_SCRATCH) == 0 ||
                      (op.flags & ~(YUUKA_OP_FLAG_BF16_SCRATCH | YUUKA_OP_FLAG_TAIL |
                                    YUUKA_OP_FLAG_HC_PACKED_INPUT)) != 0)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "packed HC BF16 GEMM requires a declared scratch span");
    }
    if ((op.flags & YUUKA_OP_FLAG_HC_PACKED_INPUT) != 0) {
        if (!packed_hc || batch != 512) {
            return fail(YUUKA_ERR_UNSUPPORTED, "packed HC input requires packed weights and 512 rows");
        }
        if (op.n[3] < batch * n_out * 2 * sizeof(float)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "packed HC input requires two FP32 split-K slices");
        }
    }
    if (path == YUUKA_GEMM_PATH_MMQ) {
        const yuuka_status weights = check_mmq_weights(n_in, n_out, batch, dtype);
        if (weights != YUUKA_OK) {
            return weights;
        }
        if (op.buf[3] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "mmq route requires the Q8_1 scale buffer");
        }
    }
    if (input_16bit) {
        if (dtype != YUUKA_DTYPE_F16 && dtype != YUUKA_DTYPE_BF16) {
            return fail(YUUKA_ERR_UNSUPPORTED,
                        "rocBLAS route requires F16 or BF16 weights, got %u", dtype);
        }
        if (n_in > 0x7fffffffULL || n_out > 0x7fffffffULL || batch > 0x7fffffffULL) {
            return fail(YUUKA_ERR_UNSUPPORTED, "rocBLAS dimensions exceed int32");
        }
        if (op.buf[3] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "rocBLAS route requires a 16-bit scratch buffer");
        }
    }
    if (n_in == 0 || n_out == 0 || batch == 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm dimensions must be positive");
    }
    uint64_t weight_bytes = 0;
    uint64_t weight_row_bytes = 0;
    uint64_t input_elements = 0;
    uint64_t output_elements = 0;
    if (!checked_row_bytes(n_in, dtype, &weight_row_bytes) ||
        __builtin_mul_overflow(weight_row_bytes, n_out, &weight_bytes) ||
        __builtin_mul_overflow(n_in, batch, &input_elements) ||
        __builtin_mul_overflow(n_out, batch, &output_elements)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm dimensions overflow");
    }
    uint64_t input_bytes = 0;
    uint64_t output_bytes = 0;
    const uint64_t input_element_bytes =
        (input_16bit || wide_f16_act) ? uint64_t(2)
        : path == YUUKA_GEMM_PATH_MMQ ? uint64_t(1)
                                     : uint64_t(sizeof(float));
    if (__builtin_mul_overflow(input_elements, input_element_bytes, &input_bytes) ||
        __builtin_mul_overflow(output_elements, uint64_t(sizeof(float)), &output_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm dimensions overflow");
    }
    if (!buffer_range_ok(op.buf[0], op.off[0], weight_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm weight buffer is too small");
    }
    if (!buffer_range_ok(op.buf[1], op.off[1], input_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm input buffer is too small");
    }
    if (!buffer_range_ok(op.buf[2], op.off[2], output_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm output buffer is too small");
    }
    if (input_16bit) {
        uint64_t scratch_bytes = 0;
        if (__builtin_mul_overflow(output_elements, uint64_t(2), &scratch_bytes) ||
            !buffer_range_ok(op.buf[3], op.off[3], scratch_bytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "rocBLAS 16-bit scratch buffer is too small");
        }
        if (dtype == YUUKA_DTYPE_BF16) {
            if ((op.flags & YUUKA_OP_FLAG_BF16_SCRATCH) != 0) {
                if (op.n[3] < scratch_bytes) {
                    return fail(YUUKA_ERR_INVALID_ARGUMENT, "BF16 GEMM scratch reservation is too small");
                }
                scratch_bytes = op.n[3];
            }
            const uint64_t alignment = packed_hc ? 16 : 2;
            return validate_plan_spans(op, {{weight_bytes, alignment}, {input_bytes, alignment},
                {output_bytes, 4, true}, {scratch_bytes, alignment, true}});
        }
    }
    if (path == YUUKA_GEMM_PATH_MMQ) {
        yuuka_status status = check_q8_1_layout(n_in, batch, op.buf[1], op.off[1],
                                                op.buf[3], op.off[3]);
        if (status != YUUKA_OK) {
            return status;
        }
        if (dtype == YUUKA_DTYPE_IQ4_NL || dtype == YUUKA_DTYPE_IQ4_XS) {
            const uint64_t scale_bytes = (n_in / 32) * batch * sizeof(float2);
            return validate_plan_spans(op, {{weight_bytes, 2}, {input_bytes, 8},
                {output_bytes, 4, true}, {scale_bytes, 8}});
        }
    }
    if (ssm_conv) {
        uint64_t tap_elements = 0;
        if (__builtin_mul_overflow(n_out, uint64_t(4), &tap_elements)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "fused SSM convolution taps overflow");
        }
        if (!aligned_op_range(op, 2, output_bytes, 16) ||
            !aligned_op_range(op, 3, output_bytes, 16) ||
            !aligned_op_range(op, 4, tap_elements * sizeof(float), 16)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "fused SSM convolution buffer is too small or misaligned");
        }
        if (op.buf[2] == op.buf[3] &&
            op.off[2] < op.off[3] + output_bytes &&
            op.off[3] < op.off[2] + output_bytes) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "fused SSM convolution outputs overlap");
        }
    }
    return YUUKA_OK;
}

// A packed HC input is local to a pair of adjacent ops. Both must be
// executed or skipped together and agree on the exact BF16 activation span.
yuuka_status validate_hc_packed_input_producer(const yuuka_op & norm, const yuuka_op & gemm) {
    const bool write = norm.code == YUUKA_OP_HC_WRITE_NORM;
    if ((!write && norm.code != YUUKA_OP_HC_NORM) ||
        norm.n[0] != 2560 || norm.n[1] != 4 || norm.n[2] != 512 ||
        ((norm.flags ^ gemm.flags) & YUUKA_OP_FLAG_TAIL) != 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "packed HC input requires a matching preceding HC norm");
    }
    const int dst = write ? 4 : 2;
    const int bf16 = write ? 5 : 3;
    const int inject_w = write ? 6 : 4;
    const int weight = write ? 3 : 1;
    const bool scales = (norm.flags & YUUKA_OP_FLAG_HC_NORM_SCALES) != 0;
    if (norm.buf[bf16] != gemm.buf[1] || norm.off[bf16] != gemm.off[1] ||
        norm.buf[inject_w] == nullptr || (!scales && (norm.buf[dst] == nullptr || norm.buf[8] != nullptr))) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "packed HC input needs the norm BF16 span and fused FP32 mix inputs");
    }
    if (norm.off[0] % 16 != 0 || norm.off[weight] % 16 != 0 ||
        (norm.buf[dst] != nullptr && norm.off[dst] % 16 != 0) ||
        norm.off[inject_w] % 8 != 0 ||
        (write && (norm.off[1] % 16 != 0 || norm.off[2] % 16 != 0))) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "packed HC norm buffer offset is misaligned");
    }
    return YUUKA_OK;
}

// validate_gemm_swiglu_plan_op checks a fused gate/up GEMM. Both weight
// matrices must use the same dtype and shape, activations are FP32, and the
// output is one FP32 SwiGLU result per output element.
yuuka_status validate_gemm_swiglu_plan_op(const yuuka_op & op) {
    for (int i = 0; i < 4; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm_swiglu op buffer %d is null", i);
        }
    }
    const uint64_t n_in = op.n[0];
    const uint64_t n_out = op.n[1];
    const uint64_t batch = op.n[2];
    const uint32_t dtype = op.u[0];
    if (!check_gemv_shapes(n_in, dtype)) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "unsupported gemm_swiglu dtype %u or input width %llu",
                    dtype, static_cast<unsigned long long>(n_in));
    }
    if (n_in == 0 || n_out == 0 || batch == 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "gemm_swiglu dimensions must be positive");
    }
    uint64_t weight_row_bytes = 0;
    uint64_t weight_bytes = 0;
    uint64_t input_elements = 0;
    uint64_t output_elements = 0;
    if (!checked_row_bytes(n_in, dtype, &weight_row_bytes) ||
        __builtin_mul_overflow(weight_row_bytes, n_out, &weight_bytes) ||
        __builtin_mul_overflow(n_in, batch, &input_elements) ||
        __builtin_mul_overflow(n_out, batch, &output_elements)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm_swiglu dimensions overflow");
    }
    uint64_t input_bytes = 0;
    uint64_t output_bytes = 0;
    if (__builtin_mul_overflow(input_elements, uint64_t(sizeof(float)), &input_bytes) ||
        __builtin_mul_overflow(output_elements, uint64_t(sizeof(float)), &output_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm_swiglu dimensions overflow");
    }
    if (!buffer_range_ok(op.buf[0], op.off[0], weight_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm_swiglu gate buffer is too small");
    }
    if (!buffer_range_ok(op.buf[1], op.off[1], weight_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm_swiglu up buffer is too small");
    }
    if (!buffer_range_ok(op.buf[2], op.off[2], input_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm_swiglu input buffer is too small");
    }
    if (!buffer_range_ok(op.buf[3], op.off[3], output_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm_swiglu output buffer is too small");
    }
    return YUUKA_OK;
}

// range_elements checks a [rows, width] region with an explicit row stride.
bool range_elements(const yuuka_buffer * buf, uint64_t offset, uint64_t rows,
                    uint64_t stride, uint64_t width) {
    if (buf == nullptr || rows == 0 || stride < width) {
        return false;
    }
    uint64_t elems = 0;
    if (__builtin_mul_overflow(rows - 1, stride, &elems) ||
        __builtin_add_overflow(elems, width, &elems)) {
        return false;
    }
    uint64_t bytes = 0;
    if (__builtin_mul_overflow(elems, uint64_t(sizeof(float)), &bytes)) {
        return false;
    }
    return buffer_range_ok(buf, offset, bytes);
}

yuuka_status validate_batch_norm_plan_op(const yuuka_op & op) {
    const uint64_t cols = op.n[0];
    const uint64_t rows = op.n[1];
    const uint64_t src_stride = op.n[2];
    const uint64_t dst_stride = op.n[3];
    if (cols == 0 || rows == 0 || src_stride < cols || dst_stride < cols) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid batch norm dimensions");
    }
    if (op.buf[0] == nullptr || op.buf[1] == nullptr || op.buf[2] == nullptr) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "batch norm buffer is null");
    }
    if (!range_elements(op.buf[0], op.off[0], rows, src_stride, cols) ||
        !range_elements(op.buf[2], op.off[2], rows, dst_stride, cols)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "batch norm buffer is too small");
    }
    uint64_t weight_bytes = 0;
    if (__builtin_mul_overflow(cols, uint64_t(sizeof(float)), &weight_bytes) ||
        !buffer_range_ok(op.buf[1], 0, weight_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "batch norm weight is too small");
    }
    return YUUKA_OK;
}

yuuka_status validate_batch_heads_plan_op(const yuuka_op & op) {
    const uint64_t size = op.n[0];
    const uint64_t heads = op.n[1];
    const uint64_t stride = op.n[2];
    const uint64_t rows = op.n[3];
    if (size == 0 || heads == 0 || rows == 0 || stride < size) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid head norm dimensions");
    }
    if (op.buf[0] == nullptr || op.buf[1] == nullptr || op.buf[2] == nullptr) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "head norm buffer is null");
    }
    if (!range_elements(op.buf[0], op.off[0], rows, heads * stride, heads * stride) ||
        !range_elements(op.buf[2], op.off[2], rows, heads * stride, heads * stride)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "head norm buffer is too small");
    }
    uint64_t weight_bytes = 0;
    if (__builtin_mul_overflow(size, uint64_t(sizeof(float)), &weight_bytes) ||
        !buffer_range_ok(op.buf[1], 0, weight_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "head norm weight is too small");
    }
    return YUUKA_OK;
}

yuuka_status validate_rope_batch_plan_op(const yuuka_op & op) {
    const uint64_t heads = op.n[0];
    const uint64_t stride = op.n[1];
    const uint64_t head_dim = op.n[2];
    const uint64_t rot_dim = op.n[3];
    const uint64_t rows = op.n[4];
    const uint64_t row_stride = op.n[5];
    if (heads == 0 || rows == 0 || rot_dim == 0 || rot_dim % 2 != 0 ||
        rot_dim > head_dim || stride < head_dim || row_stride < heads * stride ||
        rows > INT32_MAX || op.u[0] > INT32_MAX || rows - 1 > uint64_t(INT32_MAX) - op.u[0]) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid batch RoPE dimensions");
    }
    if (rot_dim / 2 > 1024) {
        return fail(YUUKA_ERR_UNSUPPORTED, "batch RoPE rotation dimension is too large");
    }
    if (op.buf[0] == nullptr) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "batch RoPE buffer is null");
    }
    if (!range_elements(op.buf[0], op.off[0], rows, row_stride, heads * stride)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "batch RoPE buffer is too small");
    }
    return YUUKA_OK;
}

yuuka_status validate_kv_write_batch_plan_op(const yuuka_op & op) {
    const uint64_t kv_dim = op.n[0];
    const uint64_t rows = op.n[1];
    const uint64_t capacity = op.u[0];
    if (kv_dim == 0 || rows == 0 || capacity < rows) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid batch KV write dimensions");
    }
    for (int i = 0; i < 4; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "batch KV write buffer %d is null", i);
        }
    }
    if (!range_elements(op.buf[0], op.off[0], rows, kv_dim, kv_dim) ||
        !range_elements(op.buf[1], op.off[1], rows, kv_dim, kv_dim) ||
        !range_elements(op.buf[2], op.off[2], capacity, kv_dim, kv_dim) ||
        !range_elements(op.buf[3], op.off[3], capacity, kv_dim, kv_dim)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "batch KV write buffer is too small");
    }
    return YUUKA_OK;
}

yuuka_status validate_attention_prefill_plan_op(const yuuka_op & op) {
    const uint64_t kv_heads = op.n[0];
    const uint64_t heads = op.n[1];
    const uint64_t head_dim = op.n[2];
    const uint64_t kv_dim = op.n[3];
    const uint64_t rows = op.n[4];
    const uint64_t capacity = op.u[0];
    if (kv_heads == 0 || heads == 0 || head_dim == 0 || rows == 0 ||
        capacity < rows || heads % kv_heads != 0 || kv_dim != kv_heads * head_dim) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid prefill attention dimensions");
    }
    if (head_dim > 256) {
        return fail(YUUKA_ERR_UNSUPPORTED, "prefill attention head dimension exceeds 256");
    }
    if (op.u[3] != 0) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "contiguous prefill attention supports only the gated query layout");
    }
    for (int i = 0; i < 4; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "prefill attention buffer %d is null", i);
        }
    }
    const uint64_t q_stride = heads * (op.u[3] != 0 ? head_dim : 2 * head_dim);
    const uint64_t o_stride = heads * head_dim;
    if (!range_elements(op.buf[0], op.off[0], rows, q_stride, q_stride) ||
        !range_elements(op.buf[3], op.off[3], rows, o_stride, o_stride) ||
        !range_elements(op.buf[1], 0, capacity, kv_dim, kv_dim) ||
        !range_elements(op.buf[2], 0, capacity, kv_dim, kv_dim)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "prefill attention buffer is too small");
    }
    return YUUKA_OK;
}

yuuka_status validate_recurrent_chunk_plan_op(const yuuka_op & op) {
    if (op.u[1] > YUUKA_GATE_SIGMOID) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid recurrent chunk gate mode");
    }
    const bool conv_applied = (op.flags & YUUKA_OP_FLAG_SSM_CONV_APPLIED) != 0;
    if ((op.flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_SSM_CONV_APPLIED)) != 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "unsupported recurrent chunk flags");
    }
    const uint64_t rows = op.n[0];
    const uint64_t groups = op.n[1];
    const uint64_t heads = op.n[2];
    const uint64_t state = op.n[3];
    const uint64_t conv_dim = op.n[4];
    const uint64_t inner = op.n[5];
    const uint64_t kernel = op.u[0];
    const uint64_t expected_inner = heads * state;
    const uint64_t expected_conv = 2 * groups * state + expected_inner;
    if (rows == 0 || groups == 0 || heads == 0 || state == 0 || kernel < 2 ||
        inner != expected_inner || conv_dim != expected_conv ||
        (state & (state - 1)) != 0 || state > 1024) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid recurrent chunk dimensions");
    }
    for (int i = 0; i < 12; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "recurrent chunk buffer %d is null", i);
        }
    }
    if (conv_applied) {
        // The fused projection leaves the boundary rows raw in buf2 and the
        // convolved rows in buf11; the boundary pass reads the carry state and
        // both spans as 16-byte vectors.
        if (kernel != 4 || conv_dim % 4 != 0) {
            return fail(YUUKA_ERR_UNSUPPORTED,
                        "convolved recurrent chunk needs the four-tap kernel and a 4-aligned width");
        }
        if (op.off[0] % 16 != 0 || op.off[2] % 16 != 0 || op.off[6] % 16 != 0 ||
            op.off[11] % 16 != 0) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "convolved recurrent chunk buffer offset is misaligned");
        }
    }
    uint64_t need[13] = {};
    uint64_t elems = 0;
    if (__builtin_mul_overflow(conv_dim, kernel - 1, &elems)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "recurrent chunk dimensions overflow");
    }
    need[0] = elems;
    if (__builtin_mul_overflow(heads, state * state, &elems)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "recurrent chunk dimensions overflow");
    }
    need[1] = elems;
    if (__builtin_mul_overflow(rows, conv_dim, &elems)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "recurrent chunk dimensions overflow");
    }
    need[2] = elems;
    need[11] = elems;
    if (__builtin_mul_overflow(rows, inner, &elems)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "recurrent chunk dimensions overflow");
    }
    need[3] = elems;
    need[10] = elems;
    if (__builtin_mul_overflow(rows, heads, &elems)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "recurrent chunk dimensions overflow");
    }
    need[4] = elems;
    need[5] = elems;
    if (__builtin_mul_overflow(conv_dim, kernel, &elems)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "recurrent chunk dimensions overflow");
    }
    need[6] = elems;
    need[7] = heads;
    need[8] = heads;
    need[9] = state;
    // The chunkwise path needs two 32x32 matrices per 32-token chunk of every
    // head; without the scratch buffer the op takes the per-token fallback.
    int buffers = 12;
    need[12] = 0;
    if (op.buf[12] != nullptr) {
        if (__builtin_mul_overflow((rows + 31) / 32, 2 * 32 * 32 * heads, &elems)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "recurrent chunk dimensions overflow");
        }
        need[12] = elems;
        buffers = 13;
    }
    for (int i = 0; i < buffers; ++i) {
        uint64_t bytes = 0;
        if (__builtin_mul_overflow(need[i], uint64_t(sizeof(float)), &bytes) ||
            !buffer_range_ok(op.buf[i], op.off[i], bytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "recurrent chunk buffer %d is too small", i);
        }
    }
    if (op.buf[13] != nullptr) {
        if (op.buf[12] != nullptr || state != 128 || rows > UINT16_MAX ||
            conv_dim > INT32_MAX || groups > INT32_MAX || heads > INT32_MAX) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid prepared recurrent chunk geometry");
        }
        uint64_t bytes = 0;
        const uint64_t width = conv_dim - inner + 2 * heads;
        if (__builtin_mul_overflow(rows, width, &elems) ||
            !checked_float_bytes(elems, &bytes) || (op.off[13] % sizeof(float)) != 0 ||
            !buffer_range_ok(op.buf[13], op.off[13], bytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid prepared recurrent chunk scratch span");
        }
        for (int i = 0; i < 12; ++i) {
            if (op.buf[i] == op.buf[13] && op.off[i] < op.off[13] + bytes &&
                op.off[13] < op.off[i] + need[i] * sizeof(float)) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT, "prepared recurrent chunk scratch overlaps buffer %d", i);
            }
        }
    }
    return YUUKA_OK;
}

yuuka_status validate_embedding_plan_op(const yuuka_op & op) {
    const uint64_t cols = op.n[0];
    const uint64_t row_bytes = op.n[1];
    const uint32_t dtype = op.u[0];
    if (cols == 0 || row_bytes == 0 || op.buf[0] == nullptr || op.buf[1] == nullptr) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid embedding arguments");
    }
    if (!check_gemv_shapes(cols, dtype)) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unsupported embedding dtype %u", dtype);
    }
    uint64_t expected_row = 0;
    if (!checked_row_bytes(cols, dtype, &expected_row) || expected_row != row_bytes) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "embedding dtype %u does not match row layout", dtype);
    }
    uint64_t out_bytes = 0;
    if (__builtin_mul_overflow(cols, uint64_t(sizeof(float)), &out_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "embedding output size overflows");
    }
    if (!buffer_range_ok(op.buf[1], op.off[1], out_bytes) ||
        !buffer_range_ok(op.buf[0], op.off[0], row_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "embedding buffer is too small");
    }
    return YUUKA_OK;
}

yuuka_status validate_embedding_batch_plan_op(const yuuka_op & op) {
    const uint64_t cols = op.n[0];
    const uint64_t rows = op.n[1];
    const uint64_t row_bytes = op.n[2];
    const uint64_t vocab = op.n[3];
    const uint32_t dtype = op.u[0];
    if (cols == 0 || rows == 0 || vocab == 0 || op.buf[0] == nullptr ||
        op.buf[1] == nullptr || op.buf[2] == nullptr) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid batch embedding arguments");
    }
    if (!check_gemv_shapes(cols, dtype)) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unsupported batch embedding dtype %u", dtype);
    }
    uint64_t expected_row = 0;
    if (!checked_row_bytes(cols, dtype, &expected_row) || expected_row != row_bytes) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "batch embedding dtype %u does not match row layout", dtype);
    }
    uint64_t token_bytes = 0;
    uint64_t out_bytes = 0;
    if (__builtin_mul_overflow(rows, uint64_t(4), &token_bytes) ||
        __builtin_mul_overflow(rows, cols, &out_bytes) ||
        __builtin_mul_overflow(out_bytes, uint64_t(sizeof(float)), &out_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "batch embedding dimensions overflow");
    }
    if (!buffer_range_ok(op.buf[1], op.off[1], out_bytes) ||
        !buffer_range_ok(op.buf[2], op.off[2], token_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "batch embedding buffer is too small");
    }
    uint64_t weight_bytes = 0;
    if (__builtin_mul_overflow(row_bytes, vocab, &weight_bytes) ||
        !buffer_range_ok(op.buf[0], op.off[0], weight_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "batch embedding weight buffer is too small");
    }
    return YUUKA_OK;
}

yuuka_status validate_cast_plan_op(const yuuka_op & op) {
    if (op.buf[0] == nullptr || op.buf[1] == nullptr || op.n[0] == 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid cast arguments");
    }
    uint64_t src_bytes = 0;
    uint64_t dst_bytes = 0;
    if (__builtin_mul_overflow(op.n[0], uint64_t(4), &src_bytes) ||
        __builtin_mul_overflow(op.n[0], uint64_t(2), &dst_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "cast dimensions overflow");
    }
    if (!buffer_range_ok(op.buf[0], op.off[0], src_bytes) ||
        !buffer_range_ok(op.buf[1], op.off[1], dst_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "cast buffer is too small");
    }
    return YUUKA_OK;
}

// validate_dequant_plan_op checks an FP16 weight dequantization. Only the
// K-quant and IQ2/IQ3 dtypes with a dequant kernel are accepted; the
// destination is an FP16 scratch sized from the unpacked shape.
yuuka_status validate_dequant_plan_op(const yuuka_op & op) {
    if (op.buf[0] == nullptr || op.buf[1] == nullptr) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "dequant op buffers are null");
    }
    const uint64_t n_in = op.n[0];
    const uint64_t n_out = op.n[1];
    const uint32_t dtype = op.u[0];
    const bool iq = dtype == YUUKA_DTYPE_IQ2_XXS || dtype == YUUKA_DTYPE_IQ2_S ||
                    dtype == YUUKA_DTYPE_IQ3_S || dtype == YUUKA_DTYPE_IQ3_XXS ||
                    dtype == YUUKA_DTYPE_IQ4_NL || dtype == YUUKA_DTYPE_IQ4_XS ||
                    dtype == YUUKA_DTYPE_Q2_0;
    if (!iq && dtype != YUUKA_DTYPE_Q4_K && dtype != YUUKA_DTYPE_Q5_K &&
        dtype != YUUKA_DTYPE_Q6_K) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "unsupported dequant dtype, got %u", dtype);
    }
    if (n_in == 0 || n_out == 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "dequant dimensions must be positive");
    }
    if (!check_moe_dtype(n_in, dtype)) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "invalid dequant input width %llu for dtype %u",
                    static_cast<unsigned long long>(n_in), dtype);
    }
    uint64_t row_bytes = 0;
    uint64_t src_bytes = 0;
    uint64_t elements = 0;
    uint64_t dst_bytes = 0;
    if (!moe_row_bytes(n_in, dtype, &row_bytes) ||
        __builtin_mul_overflow(row_bytes, n_out, &src_bytes) ||
        __builtin_mul_overflow(n_in, n_out, &elements) ||
        __builtin_mul_overflow(elements, uint64_t(2), &dst_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "dequant dimensions overflow");
    }
    if (!buffer_range_ok(op.buf[0], op.off[0], src_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "dequant source buffer is too small");
    }
    if (!buffer_range_ok(op.buf[1], op.off[1], dst_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "dequant destination is too small");
    }
    return YUUKA_OK;
}


uint64_t paged_blocks(uint64_t capacity, uint64_t block_size) {
    return (capacity + block_size - 1) / block_size;
}

yuuka_status validate_paged_pool(const yuuka_op & op, uint64_t kv_dim,
                                 uint64_t block_size, uint64_t capacity,
                                 int table_index) {
    if (block_size == 0 || capacity == 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "paged op needs positive geometry");
    }
    const uint64_t blocks = paged_blocks(capacity, block_size);
    uint64_t rows = 0;
    uint64_t pool_elems = 0;
    uint64_t pool_bytes = 0;
    uint64_t table_bytes = 0;
    if (__builtin_mul_overflow(blocks, block_size, &rows) ||
        __builtin_mul_overflow(rows, kv_dim, &pool_elems) ||
        __builtin_mul_overflow(pool_elems, uint64_t(sizeof(float)), &pool_bytes) ||
        __builtin_mul_overflow(blocks, uint64_t(sizeof(int32_t)), &table_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "paged op dimensions overflow");
    }
    if (!buffer_range_ok(op.buf[table_index], 0, table_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "paged block table is too small");
    }
    return YUUKA_OK;
}

yuuka_status validate_kv_write_paged_plan_op(const yuuka_op & op, bool batched) {
    const uint64_t kv_dim = op.n[0];
    const uint64_t rows = batched ? op.n[1] : 1;
    const uint64_t block_size = op.u[0];
    const uint64_t capacity = op.u[1];
    const uint32_t dtype = op.u[2];
    if (kv_dim == 0 || rows == 0 || capacity < rows) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid paged KV write dimensions");
    }
    if (!kv_dtype_ok(dtype)) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unsupported paged KV dtype %u", dtype);
    }
    for (int i = 0; i < 5; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "paged KV write buffer %d is null", i);
        }
    }
    uint64_t elems = 0;
    uint64_t bytes = 0;
    if (__builtin_mul_overflow(rows, kv_dim, &elems) ||
        __builtin_mul_overflow(elems, uint64_t(sizeof(float)), &bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "paged KV write dimensions overflow");
    }
    if (!buffer_range_ok(op.buf[0], op.off[0], bytes) ||
        !buffer_range_ok(op.buf[1], op.off[1], bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "paged KV write source is too small");
    }
    yuuka_status status = validate_paged_pool(op, kv_dim, block_size, capacity, 4);
    if (status != YUUKA_OK) {
        return status;
    }
    const uint64_t blocks = paged_blocks(capacity, block_size);
    uint64_t pool_bytes = 0;
    if (!kv_pool_bytes(dtype, blocks, block_size, kv_dim, &pool_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "paged KV pool dimensions overflow");
    }
    if (!buffer_range_ok(op.buf[2], 0, pool_bytes) ||
        !buffer_range_ok(op.buf[3], 0, pool_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "paged KV pool is too small");
    }
    return YUUKA_OK;
}

yuuka_status validate_attention_paged_plan_op(const yuuka_op & op) {
    const uint64_t kv_heads = op.n[0];
    const uint64_t heads = op.n[1];
    const uint64_t head_dim = op.n[2];
    const uint64_t kv_dim = op.n[3];
    const uint64_t score_stride = op.n[4];
    const uint64_t block_size = op.u[0];
    const uint64_t capacity = op.u[1];
    const uint32_t dtype = op.u[2];
    if (kv_heads == 0 || heads == 0 || head_dim == 0 || heads % kv_heads != 0 ||
        kv_dim != kv_heads * head_dim || score_stride < capacity) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid paged attention dimensions");
    }
    if (!kv_dtype_ok(dtype)) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unsupported paged attention KV dtype %u", dtype);
    }
    if (head_dim > 256) {
        return fail(YUUKA_ERR_UNSUPPORTED, "paged attention head dimension exceeds 256");
    }
    for (int i = 0; i < 6; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "paged attention buffer %d is null", i);
        }
    }
    yuuka_status status = validate_paged_pool(op, kv_dim, block_size, capacity, 5);
    if (status != YUUKA_OK) {
        return status;
    }
    const uint64_t q_elems = heads * (op.u[3] != 0 ? head_dim : 2 * head_dim);
    uint64_t q_bytes = 0;
    uint64_t out_bytes = 0;
    uint64_t score_bytes = 0;
    uint64_t blocks = paged_blocks(capacity, block_size);
    if (__builtin_mul_overflow(q_elems, uint64_t(sizeof(float)), &q_bytes) ||
        __builtin_mul_overflow(heads * head_dim, uint64_t(sizeof(float)), &out_bytes) ||
        __builtin_mul_overflow(heads, score_stride, &score_bytes) ||
        __builtin_mul_overflow(score_bytes, uint64_t(sizeof(float)), &score_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "paged attention dimensions overflow");
    }
    (void)blocks;
    if (!buffer_range_ok(op.buf[0], op.off[0], q_bytes) ||
        !buffer_range_ok(op.buf[3], op.off[3], out_bytes) ||
        !buffer_range_ok(op.buf[4], op.off[4], score_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "paged attention buffer is too small");
    }
    uint64_t pool_bytes = 0;
    if (!kv_pool_bytes(dtype, paged_blocks(capacity, block_size), block_size, kv_dim, &pool_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "paged attention pool dimensions overflow");
    }
    if (!buffer_range_ok(op.buf[1], 0, pool_bytes) ||
        !buffer_range_ok(op.buf[2], 0, pool_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "paged attention pool is too small");
    }
    return YUUKA_OK;
}

yuuka_status validate_attention_prefill_paged_plan_op(const yuuka_op & op) {
    const uint64_t kv_heads = op.n[0];
    const uint64_t heads = op.n[1];
    const uint64_t head_dim = op.n[2];
    const uint64_t kv_dim = op.n[3];
    const uint64_t rows = op.n[4];
    const uint64_t block_size = op.u[0];
    const uint64_t capacity = op.u[1];
    const uint32_t dtype = op.u[2];
    if (kv_heads == 0 || heads == 0 || head_dim == 0 || rows == 0 ||
        heads % kv_heads != 0 || kv_dim != kv_heads * head_dim || capacity < rows ||
        capacity > INT32_MAX || op.n[5] > capacity - rows) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid paged prefill attention dimensions");
    }
    if (!kv_dtype_ok(dtype)) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unsupported paged prefill KV dtype %u", dtype);
    }
    if (head_dim > 256) {
        return fail(YUUKA_ERR_UNSUPPORTED, "paged prefill attention head dimension exceeds 256");
    }
    for (int i = 0; i < 5; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "paged prefill attention buffer %d is null", i);
        }
    }
    yuuka_status status = validate_paged_pool(op, kv_dim, block_size, capacity, 4);
    if (status != YUUKA_OK) {
        return status;
    }
    const uint64_t q_stride = heads * (op.u[3] != 0 ? head_dim : 2 * head_dim);
    const uint64_t o_stride = heads * head_dim;
    if (!range_elements(op.buf[0], op.off[0], rows, q_stride, q_stride) ||
        !range_elements(op.buf[3], op.off[3], rows, o_stride, o_stride)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "paged prefill attention buffer is too small");
    }
    uint64_t pool_bytes = 0;
    if (!kv_pool_bytes(dtype, paged_blocks(capacity, block_size), block_size, kv_dim, &pool_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "paged prefill pool dimensions overflow");
    }
    const bool wmma_shape = heads / kv_heads == 4 &&
        (head_dim == 64 || head_dim == 128 || head_dim == 256) &&
        (op.flags & YUUKA_OP_FLAG_PREFILL_ATTENTION_TILED) == 0;
    uint64_t pool_alignment = 2;
    if (dtype == YUUKA_DTYPE_F32) pool_alignment = wmma_shape ? 16 : 4;
    if (dtype == YUUKA_DTYPE_F16 && wmma_shape) pool_alignment = 8;
    if (op.off[1] % pool_alignment != 0 || op.off[2] % pool_alignment != 0 ||
        !buffer_range_ok(op.buf[1], op.off[1], pool_bytes) ||
        !buffer_range_ok(op.buf[2], op.off[2], pool_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "paged prefill attention pool is too small or unaligned");
    }
    const uint32_t split_flag = op.flags & YUUKA_OP_FLAG_PREFILL_SPLIT_MASK;
    if (op.buf[6] != nullptr) {
        if (head_dim != 256 || heads / kv_heads != 4 ||
            op.u[3] != 0 ||
            (op.flags & (YUUKA_OP_FLAG_PREFILL_BLAS | YUUKA_OP_FLAG_PREFILL_ATTENTION_TILED)) != 0) {
            return fail(YUUKA_ERR_UNSUPPORTED, "split attention requires gated GQA with head width 256");
        }
        uint64_t bytes = 0;
        if (__builtin_mul_overflow(heads, rows, &bytes) || bytes > INT32_MAX ||
            __builtin_mul_overflow(bytes, (4 * (head_dim + 2) + 1) * sizeof(float), &bytes) ||
            op.off[6] % sizeof(float) != 0 || !buffer_range_ok(op.buf[6], op.off[6], bytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "split attention scratch is too small or unaligned");
        }
        for (int i = 0; i < 5; ++i) {
            if (op.buf[6] == op.buf[i]) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT, "split attention scratch aliases buffer %d", i);
            }
        }
    } else if (split_flag != 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "forced split attention requires scratch");
    }
    if ((op.flags & YUUKA_OP_FLAG_PREFILL_BLAS) != 0) {
        if (dtype != YUUKA_DTYPE_F16 || op.u[3] != 0 || (op.flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_PREFILL_BLAS)) != 0) {
            return fail(YUUKA_ERR_UNSUPPORTED, "BLAS attention requires gated F16 KV");
        }
        uint64_t qElems = 0, kvElems = 0, scoreElems = 0, total = 0, scratchBytes = 0;
        if (__builtin_mul_overflow(heads, rows, &qElems) ||
            __builtin_mul_overflow(qElems, head_dim, &qElems) ||
            __builtin_mul_overflow(kv_heads, capacity, &kvElems) ||
            __builtin_mul_overflow(kvElems, head_dim, &kvElems) ||
            __builtin_mul_overflow(heads, rows, &scoreElems) ||
            __builtin_mul_overflow(scoreElems, capacity, &scoreElems) ||
            __builtin_mul_overflow(qElems, uint64_t(6), &total) ||
            __builtin_mul_overflow(kvElems, uint64_t(4), &kvElems) ||
            __builtin_mul_overflow(scoreElems, uint64_t(6), &scoreElems) ||
            __builtin_add_overflow(total, kvElems, &total) ||
            __builtin_add_overflow(total, scoreElems, &scratchBytes) ||
            !buffer_range_ok(op.buf[5], 0, scratchBytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "BLAS attention scratch too small");
        }
    } else if ((op.flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_PREFILL_ATTENTION_TILED |
                             YUUKA_OP_FLAG_PREFILL_SPLIT_MASK)) != 0u) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unsupported paged attention flags");
    }
    return YUUKA_OK;
}

// Legacy single-token operators share the plan ABI with the chunked and paged
// families. Validate their dimensions and buffer ranges before append so an
// undersized plan cannot reach execution.
yuuka_status validate_rmsnorm_plan_op(const yuuka_op & op) {
    const uint64_t count = op.n[0];
    if (count == 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid RMSNorm size");
    }
    for (int i = 0; i < 3; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "RMSNorm buffer %d is null", i);
        }
    }
    uint64_t bytes = 0;
    if (!checked_float_bytes(count, &bytes) ||
        !buffer_range_ok(op.buf[0], op.off[0], bytes) ||
        !buffer_range_ok(op.buf[1], 0, bytes) ||
        !buffer_range_ok(op.buf[2], op.off[2], bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "RMSNorm buffer is too small");
    }
    return YUUKA_OK;
}

yuuka_status validate_l2norm_plan_op(const yuuka_op & op) {
    const uint64_t heads = op.n[0];
    const uint64_t size = op.n[1];
    if (heads == 0 || size == 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid L2Norm dimensions");
    }
    if (op.buf[0] == nullptr || op.buf[2] == nullptr) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "L2Norm buffer is null");
    }
    uint64_t elements = 0;
    uint64_t bytes = 0;
    if (__builtin_mul_overflow(heads, size, &elements) ||
        !checked_float_bytes(elements, &bytes) ||
        !buffer_range_ok(op.buf[0], op.off[0], bytes) ||
        !buffer_range_ok(op.buf[2], op.off[2], bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "L2Norm buffer is too small");
    }
    return YUUKA_OK;
}

bool checked_product(uint64_t & result, std::initializer_list<uint64_t> factors) {
    result = 1;
    for (uint64_t factor : factors) {
        if (__builtin_mul_overflow(result, factor, &result)) return false;
    }
    return true;
}

yuuka_status validate_ple_plan_op(const yuuka_op & op) {
    const uint64_t width = op.n[0];
    if (width == 0 || op.n[1] == 0 || (op.flags & ~YUUKA_OP_FLAG_TAIL) != 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid PLE dimensions or flags");
    }
    const uint32_t dtype = op.u[0];
    switch (op.code) {
        case YUUKA_OP_PLE_DEQUANT: {
            if (dtype != YUUKA_DTYPE_F32 && dtype != YUUKA_DTYPE_F16 &&
                dtype != YUUKA_DTYPE_BF16 && dtype != YUUKA_DTYPE_IQ4_NL) {
                return fail(YUUKA_ERR_UNSUPPORTED, "unsupported PLE packed row dtype %u", dtype);
            }
            const uint64_t rows = op.n[1];
            uint64_t src_row = 0, src = 0, dst = 0;
            if (!check_gemv_shapes(width, dtype) || !checked_row_bytes(width, dtype, &src_row) ||
                !checked_product(src, {rows, src_row}) || !checked_product(dst, {rows, width, 4})) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid PLE packed row dimensions");
            }
            const uint64_t alignment = dtype == YUUKA_DTYPE_F32 ? 4 : 2;
            return validate_plan_spans(op, {{src, alignment}, {dst, 4, true}});
        }
        case YUUKA_OP_PLE_GATE_MUL: {
            const uint64_t streams = op.n[1], rows = op.n[2];
            uint64_t groups = 0, full_bytes = 0, value_bytes = 0;
            if (rows == 0 || !checked_product(groups, {rows, streams}) || groups > INT32_MAX ||
                !checked_product(full_bytes, {groups, width, 4}) ||
                !checked_product(value_bytes, {rows, width, 4})) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid PLE gate dimensions");
            }
            return validate_plan_spans(op, {{full_bytes, 4}, {full_bytes, 4},
                                            {value_bytes, 4}, {full_bytes, 4, true}});
        }
        case YUUKA_OP_PLE_CONV_ADD: {
            if (dtype != YUUKA_DTYPE_F32 && dtype != YUUKA_DTYPE_F16) {
                return fail(YUUKA_ERR_UNSUPPORTED, "unsupported PLE convolution weight dtype %u", dtype);
            }
            const uint64_t rows = op.n[1], kernel = op.n[2], dilation = op.n[3];
            const uint64_t weight_size = dtype == YUUKA_DTYPE_F32 ? 4 : 2;
            uint64_t row_bytes = 0, history_bytes = 0, weight_bytes = 0;
            if (kernel < 2 || dilation == 0 ||
                !checked_product(row_bytes, {rows, width, 4}) ||
                !checked_product(history_bytes, {kernel - 1, dilation, width, 4}) ||
                !checked_product(weight_bytes, {width, kernel, weight_size})) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid PLE convolution dimensions");
            }
            return validate_plan_spans(op, {{row_bytes, 4, true}, {row_bytes, 4}, {row_bytes, 4},
                     {history_bytes, 4, true}, {weight_bytes, weight_size}});
        }
    }
    return fail(YUUKA_ERR_UNSUPPORTED, "unknown PLE op %u", op.code);
}

struct qsa_extent {
    uint64_t rows;
    uint64_t ratio;
    uint64_t displacement;
};

qsa_extent qsa_dimensions(const yuuka_op & op) {
    switch (op.code) {
        case YUUKA_OP_QSA_INDEXER_WRITE: return {op.n[3], op.n[2], op.n[4]};
        case YUUKA_OP_QSA_SELECT: return {op.n[4], op.n[2], op.n[5]};
        default: return {op.n[5], op.n[3], op.u[3]};
    }
}

yuuka_status validate_qsa_plan_op(const yuuka_op & op) {
    const auto [rows, ratio, displacement] = qsa_dimensions(op);
    const uint64_t block_size = op.u[0], capacity = op.u[1];
    const uint32_t dtype = op.u[2];
    const bool main_kv = op.code == YUUKA_OP_QSA_ATTENTION;
    if (ratio == 0 || block_size == 0 || block_size % ratio != 0 ||
        capacity == 0 || capacity > INT32_MAX || rows == 0 ||
        rows > capacity || displacement > capacity - rows ||
        (op.flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_QSA_SINGLE_ROW)) != 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid QSA paging, row dimensions, or flags");
    }
    if (!kv_dtype_ok(dtype) || (!main_kv && dtype == YUUKA_DTYPE_Q8_0)) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unsupported QSA pool dtype %u", dtype);
    }
    const uint64_t pages = paged_blocks(capacity, block_size);
    const uint64_t table_bytes = pages * sizeof(int32_t);
    const uint64_t pool_alignment = dtype == YUUKA_DTYPE_F32 ? 4 : 2;

    switch (op.code) {
        case YUUKA_OP_QSA_INDEXER_WRITE: {
            const uint64_t dim = op.n[0], rot = op.n[1];
            uint64_t raw = 0, norm = 0, tail = 0, pool = 0;
            if (ratio < 2 || capacity < block_size || rot == 0 || rot > dim ||
                rot % 2 != 0 || dim > INT32_MAX ||
                !(op.f[0] > 0.0f && std::isfinite(op.f[0])) ||
                !(op.f[1] > 0.0f && std::isfinite(op.f[1])) ||
                !checked_product(raw, {rows, dim, 4}) || !checked_float_bytes(dim, &norm) ||
                !checked_product(tail, {ratio - 1, dim, 4}) ||
                !kv_pool_bytes(dtype, pages, block_size / ratio, dim, &pool)) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid QSA indexer write dimensions");
            }
            return validate_plan_spans(op, {{raw, 4}, {norm, 4}, {tail, 4, true},
                                            {pool, pool_alignment, true}, {table_bytes, 4}});
        }
        case YUUKA_OP_QSA_SELECT: {
            const uint64_t heads = op.n[0], dim = op.n[1], budget = op.n[3], strip = op.u[3];
            uint64_t query = 0, pool = 0, selected = 0, scores = 0;
            if (capacity % ratio != 0 || heads == 0 || heads > INT32_MAX ||
                dim == 0 || dim > INT32_MAX || budget == 0 || budget > INT32_MAX ||
                strip == 0 || strip > rows ||
                !checked_product(query, {rows, heads, dim, 4}) ||
                !kv_pool_bytes(dtype, pages, block_size / ratio, dim, &pool) ||
                !checked_product(selected, {rows, budget, 4}) ||
                !checked_product(scores, {strip, capacity / ratio, 4})) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid QSA selection dimensions");
            }
            return validate_plan_spans(op, {{query, 4}, {pool, pool_alignment}, {table_bytes, 4},
                                            {selected, 4, true}, {scores, 4, true}});
        }
        case YUUKA_OP_QSA_ATTENTION: {
            const uint64_t kv_heads = op.n[0], heads = op.n[1], dim = op.n[2], budget = op.n[4];
            const bool split = op.buf[6] != nullptr;
            uint64_t kv_dim = 0, grid_bound = 0, query = 0, pool = 0, out = 0, selected = 0;
            if (kv_heads == 0 || heads == 0 || heads > INT32_MAX || heads % kv_heads != 0 ||
                dim == 0 || dim > INT32_MAX || budget == 0 || budget > INT32_MAX ||
                !std::isfinite(op.f[0]) || (split && rows != 1) ||
                !checked_product(grid_bound, {rows, heads, (dim + 255) / 256}) || grid_bound > INT32_MAX ||
                !checked_product(kv_dim, {kv_heads, dim}) ||
                !checked_product(query, {rows, heads, dim, 2, 4}) ||
                !kv_pool_bytes(dtype, pages, block_size, kv_dim, &pool) ||
                !checked_product(out, {rows, heads, dim, 4}) ||
                !checked_product(selected, {rows, budget, 4})) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid QSA attention dimensions or split scratch");
            }
            const plan_span q{query, 4}, kv{pool, pool_alignment}, o{out, 4, true};
            const plan_span table{table_bytes, 4}, ids{selected, 4};
            if (!split) return validate_plan_spans(op, {q, kv, kv, o, table, ids});
            uint64_t scratch = 0;
            if (!checked_product(scratch, {YUUKA_QSA_DECODE_SPLITS, heads, dim + 2, 4})) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT, "QSA split scratch size overflow");
            }
            return validate_plan_spans(op, {q, kv, kv, o, table, ids, {scratch, 4, true}});
        }
    }
    return fail(YUUKA_ERR_UNSUPPORTED, "unknown QSA op %u", op.code);
}

yuuka_status validate_hc_plan_op(const yuuka_op & op) {
    const uint64_t hidden = op.n[0];
    const uint64_t streams = op.n[1];
    const uint64_t rows = op.n[2];
    if (op.code == YUUKA_OP_HC_UP_READ_MIX_Q8) {
        const uint64_t rank = op.n[0], width = op.n[1];
        const uint64_t mixes = op.n[2], batch = op.n[3];
        uint64_t row_bytes = 0, weights = 0, input_bytes = 0, residual = 0;
        uint64_t out_bytes = 0, scale_bytes = 0, norm_bytes = 0;
        if (mixes != 4 || rank == 0 || width == 0 || batch == 0 ||
            (op.u[0] != YUUKA_DTYPE_Q8_0 && op.u[0] != YUUKA_DTYPE_Q6_K) ||
            !checked_row_bytes(rank, op.u[0], &row_bytes) ||
            __builtin_mul_overflow(mixes, width, &weights) ||
            __builtin_mul_overflow(weights, row_bytes, &weights) ||
            __builtin_mul_overflow(batch, rank, &input_bytes) ||
            __builtin_mul_overflow(input_bytes, uint64_t(4), &input_bytes) ||
            __builtin_mul_overflow(batch, weights / row_bytes, &residual) ||
            __builtin_mul_overflow(residual, uint64_t(4), &residual) ||
            __builtin_mul_overflow(batch, width, &out_bytes) ||
            __builtin_mul_overflow(out_bytes, uint64_t(4), &out_bytes) ||
            __builtin_mul_overflow(batch, uint64_t(4), &scale_bytes) ||
            __builtin_mul_overflow(scale_bytes, uint64_t(4), &scale_bytes) ||
            __builtin_mul_overflow(width, uint64_t(4), &norm_bytes) ||
            __builtin_mul_overflow(norm_bytes, uint64_t(4), &norm_bytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid hyper-connection up/mix Q8 dimensions");
        }
        // buf0 out, buf1 input, buf2 weights, buf3 residual, buf4 scales, buf5 norm.
        return validate_plan_spans(op, {{out_bytes, 16, true}, {input_bytes, 16},
            {weights, 16}, {residual, 16}, {scale_bytes, 4}, {norm_bytes, 4}});
    }
    if (op.code == YUUKA_OP_HC_NORM_QUANT_Q8) {
        uint64_t row_el = 0, stream_el = 0, groups = 0, elements = 0;
        if (hidden == 0 || streams != 4 || rows == 0 || hidden % 4 != 0 ||
            __builtin_mul_overflow(rows, hidden, &row_el) ||
            __builtin_mul_overflow(streams, hidden, &stream_el) ||
            __builtin_mul_overflow(rows, streams, &groups) ||
            __builtin_mul_overflow(groups, hidden, &elements) ||
            stream_el % 128 != 0 || elements > UINT64_MAX / 4) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid HC norm/quant Q8 dimensions");
        }
        const uint64_t residual_bytes = elements * 4;
        const uint64_t norm_bytes = stream_el * 4;
        const uint64_t inject_w_bytes = (stream_el / 32) * 4 * 34;
        const uint64_t group_bytes = groups * 4;
        const uint64_t ds_bytes = (elements / 32) * 8;
        return validate_plan_spans(op, {{residual_bytes, 16}, {norm_bytes, 16},
            {inject_w_bytes, 16}, {group_bytes, 4, true}, {group_bytes, 4, true},
            {elements, 4, true}, {ds_bytes, 8, true}});
    }
    if (op.code == YUUKA_OP_MOE_REDUCE_HC_COMBINE_Q8) {
        const uint64_t used = op.n[3];
        uint64_t row_el = 0, stream_el = 0, groups = 0, elements = 0;
        uint64_t assignments = 0, expert_el = 0, weight_el = 0, gate_bytes = 0;
        if (hidden == 0 || streams != 4 || rows == 0 || used == 0 || hidden % 4 != 0 ||
            hidden > INT32_MAX || rows > INT32_MAX || used > INT32_MAX ||
            (op.u[0] != YUUKA_DTYPE_F32 && op.u[0] != YUUKA_DTYPE_BF16) ||
            op.u[1] > 1 ||
            (op.flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_MOE_OUT_F16)) != 0 ||
            __builtin_mul_overflow(rows, hidden, &row_el) ||
            __builtin_mul_overflow(streams, hidden, &stream_el) ||
            __builtin_mul_overflow(rows, streams, &groups) ||
            __builtin_mul_overflow(groups, hidden, &elements) ||
            __builtin_mul_overflow(rows, used, &assignments) ||
            __builtin_mul_overflow(assignments, hidden, &expert_el) ||
            !checked_float_bytes(assignments, &weight_el) ||
            !checked_row_bytes(hidden, op.u[0], &gate_bytes) ||
            stream_el % 128 != 0 || elements > UINT64_MAX / 4) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "invalid fused MoE reduce + hyper-connection dimensions");
        }
        const bool out_f16 = (op.flags & YUUKA_OP_FLAG_MOE_OUT_F16) != 0;
        for (int i = 0; i < 13; ++i) {
            if (op.buf[i] == nullptr) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "fused MoE reduce + hyper-connection buffer %d is null", i);
            }
        }
        const uint64_t residual_bytes = elements * 4;
        const uint64_t expert_bytes = out_f16 ? expert_el * 2 : expert_el * 4;
        const uint64_t norm_bytes = stream_el * 4;
        const uint64_t inject_w_bytes = (stream_el / 32) * 4 * 34;
        const uint64_t group_bytes = groups * 4;
        const uint64_t ds_bytes = (elements / 32) * 8;
        return validate_plan_spans(op, {
            {residual_bytes, 16, true},
            {expert_bytes, out_f16 ? uint64_t(8) : uint64_t(16)},
            {weight_el, 4},
            {row_el * 4, 16},
            {gate_bytes, op.u[0] == YUUKA_DTYPE_BF16 ? uint64_t(2) : uint64_t(4)},
            {row_el * 4, 16},
            {group_bytes, 4},
            {norm_bytes, 16},
            {inject_w_bytes, 16},
            {group_bytes, 4, true},
            {group_bytes, 4, true},
            {elements, 4, true},
            {ds_bytes, 8, true},
        });
    }
    if (op.code == YUUKA_OP_HC_UP_READ_MIX) {
        const uint64_t rank = op.n[0], width = op.n[1];
        const uint64_t mixes = op.n[2], batch = op.n[3];
        const bool norm_bf16 = (op.flags & YUUKA_OP_FLAG_HC_NORM_BF16) != 0;
        const bool reconstruct = (op.flags & YUUKA_OP_FLAG_HC_NORM_SCALES) != 0;
        if (norm_bf16 && reconstruct) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "HC up/mix cannot combine BF16 and reconstructed norm");
        }
        uint64_t channels, weights, activation, norm, out;
        if (rank == 0 || width == 0 || mixes == 0 || batch == 0 ||
            __builtin_mul_overflow(width, mixes, &channels) ||
            __builtin_mul_overflow(channels, rank, &weights) ||
            __builtin_mul_overflow(batch, rank, &activation) ||
            __builtin_mul_overflow(batch, channels, &norm) ||
            __builtin_mul_overflow(batch, width, &out) ||
            weights > UINT64_MAX / 2 || activation > UINT64_MAX / 2 || norm > UINT64_MAX / 4) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid hyper-connection up/mix dimensions");
        }
        const uint64_t groups = batch * mixes;
        const uint64_t norm_bytes = norm_bf16 ? norm * 2 : norm * 4;
        const uint64_t norm_align = norm_bf16 ? 2 : 4;
        if (reconstruct) {
            if (op.buf[2] != nullptr || op.buf[5] == nullptr || op.buf[6] == nullptr ||
                op.buf[7] == nullptr) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "reconstructed HC up/mix needs residual, scales, and norm weights");
            }
            return validate_plan_spans(op, {{weights * 2, 2}, {activation * 2, 2},
                {0, norm_align, false, true}, {out * 4, 4, true}, {norm * 4, 4, true},
                {norm * 4, 4, false}, {groups * 4, 4, false},
                {mixes * width * 4, 4, false}});
        }
        return validate_plan_spans(op, {{weights * 2, 2}, {activation * 2, 2},
            {norm_bytes, norm_align}, {out * 4, 4, true}, {norm * 4, 4, true}});
    }
    uint64_t row_elements = 0, stream_elements = 0, groups = 0, elements = 0;
    if (hidden == 0 || (op.code != YUUKA_OP_HC_SCALE_SILU &&
        (streams == 0 || rows == 0 ||
         __builtin_mul_overflow(rows, hidden, &row_elements) ||
         __builtin_mul_overflow(streams, hidden, &stream_elements) ||
         __builtin_mul_overflow(rows, streams, &groups) ||
         __builtin_mul_overflow(groups, hidden, &elements)))) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid hyper-connection dimensions");
    }
    const bool write = op.code == YUUKA_OP_HC_WRITE_NORM;
    if (op.code == YUUKA_OP_HC_WRITE_NORM || op.code == YUUKA_OP_HC_NORM) {
        const bool valid = write
            ? (groups <= UINT32_MAX / 256 &&
               op.f[0] > 0.0f && std::isfinite(op.f[0]))
            : (groups <= INT32_MAX && op.f[0] > 0.0f && std::isfinite(op.f[0]));
        if (!valid || elements > UINT64_MAX / 4 || stream_elements > UINT64_MAX / 8) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid hyper-connection norm parameters");
        }
        struct hc_span {
            int slot;
            uint64_t bytes;
            uint64_t align;
            bool writable;
        };
        const bool scales = (op.flags & YUUKA_OP_FLAG_HC_NORM_SCALES) != 0;
        const bool inject_q8 = (op.flags & YUUKA_OP_FLAG_HC_INJECT_Q8) != 0;
        const uint64_t inject_bytes = inject_q8
            ? (stream_elements / 32) * 4 * 34
            : stream_elements * 8;
        hc_span spans[9];
        int count = 0;
        if (write) {
            spans[count++] = {0, elements * 4, 4, true};
            spans[count++] = {1, row_elements * 4, 4, false};
            spans[count++] = {2, groups * 4, 4, false};
            spans[count++] = {3, stream_elements * 4, 4, false};
            spans[count++] = {4, elements * 4, 4, true};
            spans[count++] = {5, elements * 2, 2, true};
            spans[count++] = {6, inject_bytes, 2, false};
            spans[count++] = {7, groups * 4, 4, true};
            for (int i = 0; i < 4; ++i) {
                if (op.buf[spans[i].slot] == nullptr) {
                    return fail(YUUKA_ERR_INVALID_ARGUMENT,
                                "HC write/norm buffer %d is null", spans[i].slot);
                }
            }
            if (op.buf[4] == nullptr && op.buf[5] == nullptr) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "HC write/norm needs an FP32 or BF16 norm output");
            }
            if ((op.buf[6] == nullptr) != (op.buf[7] == nullptr)) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "HC write/norm injection needs both weights and output");
            }
            if (scales) {
                if (op.buf[4] != nullptr || op.buf[5] == nullptr || op.buf[6] == nullptr ||
                    op.buf[7] == nullptr || op.buf[8] == nullptr) {
                    return fail(YUUKA_ERR_INVALID_ARGUMENT,
                                "HC write/norm scales need BF16 norm, fused injection, and buf[8]");
                }
                spans[count++] = {8, groups * 4, 4, true};
            }
        } else {
            spans[count++] = {0, elements * 4, 4, false};
            spans[count++] = {1, stream_elements * 4, 4, false};
            spans[count++] = {2, elements * 4, 4, true};
            spans[count++] = {3, elements * 2, 2, true};
            spans[count++] = {4, inject_bytes, 2, false};
            spans[count++] = {5, groups * 4, 4, true};
            for (int i = 0; i < 2; ++i) {
                if (op.buf[spans[i].slot] == nullptr) {
                    return fail(YUUKA_ERR_INVALID_ARGUMENT, "HC norm buffer %d is null",
                                spans[i].slot);
                }
            }
            if (op.buf[2] == nullptr && op.buf[3] == nullptr) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "HC norm needs an FP32 or BF16 norm output");
            }
            if ((op.buf[4] == nullptr) != (op.buf[5] == nullptr)) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "HC norm injection needs both weights and output");
            }
            if (scales) {
                if (op.buf[2] != nullptr || op.buf[3] == nullptr || op.buf[4] == nullptr ||
                    op.buf[8] == nullptr) {
                    return fail(YUUKA_ERR_INVALID_ARGUMENT,
                                "HC norm scales need BF16 norm, fused injection, and buf[8]");
                }
                spans[count++] = {8, groups * 4, 4, true};
            }
        }
        for (int i = 0; i < count; ++i) {
            if (op.buf[spans[i].slot] == nullptr) continue;
            if (!aligned_op_range(op, spans[i].slot, spans[i].bytes, spans[i].align)) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "invalid hyper-connection buffer %d", spans[i].slot);
            }
        }
        for (int i = 0; i < count; ++i) {
            for (int j = i + 1; j < count; ++j) {
                if (op.buf[spans[i].slot] == nullptr || op.buf[spans[j].slot] == nullptr) continue;
                if (!spans[i].writable && !spans[j].writable) continue;
                if (op.buf[spans[i].slot] != op.buf[spans[j].slot]) continue;
                if (!write && spans[i].slot == 0 && spans[j].slot == 2 &&
                    op.off[0] == op.off[2]) {
                    continue;
                }
                if (op.off[spans[i].slot] < op.off[spans[j].slot] + spans[j].bytes &&
                    op.off[spans[j].slot] < op.off[spans[i].slot] + spans[i].bytes) {
                    return fail(YUUKA_ERR_INVALID_ARGUMENT,
                                "hyper-connection output overlaps buffer %d",
                                spans[j].slot);
                }
            }
        }
        return YUUKA_OK;
    }
    uint64_t count[3] = {};
    int output = 0;
    switch (op.code) {
        case YUUKA_OP_HC_REPLICATE:
            count[0] = row_elements;
            count[1] = elements;
            output = 1;
            break;
        case YUUKA_OP_HC_SCALE_SILU:
            if (!std::isfinite(op.f[0])) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid hyper-connection scale");
            }
            count[0] = hidden;
            break;
        case YUUKA_OP_HC_READ_MIX:
            count[0] = count[1] = elements;
            count[2] = row_elements;
            output = 2;
            break;
        case YUUKA_OP_HC_WRITE_COMBINE:
            count[0] = elements;
            count[1] = row_elements;
            count[2] = groups;
            break;
    }
    uint64_t size[3] = {};
    for (int i = 0; i < 3 && count[i] != 0; ++i) {
        if (op.off[i] % alignof(float) != 0 || !checked_float_bytes(count[i], &size[i]) ||
            !buffer_range_ok(op.buf[i], op.off[i], size[i])) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid hyper-connection buffer %d", i);
        }
    }
    for (int i = 0; i < 3 && size[i] != 0; ++i) {
        if (i == output || op.buf[i] != op.buf[output]) {
            continue;
        }
        if (op.off[i] < op.off[output] + size[output] && op.off[output] < op.off[i] + size[i]) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "hyper-connection output overlaps buffer %d", i);
        }
    }
    return YUUKA_OK;
}

yuuka_status validate_gated_rmsnorm_plan_op(const yuuka_op & op) {
    if (op.u[0] > YUUKA_GATE_SIGMOID) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid gated rmsnorm gate mode");
    }
    const uint64_t size = op.n[0];
    const uint64_t heads = op.n[1];
    const uint64_t stride = heads == 1 ? size : op.n[2];
    if (size == 0 || heads == 0 || stride < size) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid gated RMSNorm dimensions");
    }
    uint64_t weight_bytes = 0;
    if (!checked_float_bytes(size, &weight_bytes) ||
        !aligned_op_range(op, 1, weight_bytes, alignof(float))) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid gated RMSNorm weight range");
    }
    for (int slot : {0, 2, 3}) {
        if (op.off[slot] % alignof(float) != 0 ||
            !range_elements(op.buf[slot], op.off[slot], heads, stride, size)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid gated RMSNorm buffer %d", slot);
        }
    }
    return YUUKA_OK;
}

yuuka_status validate_rmsnorm_heads_plan_op(const yuuka_op & op) {
    const uint64_t size = op.n[0];
    const uint64_t heads = op.n[1];
    const uint64_t stride = op.n[2];
    if (size == 0 || heads == 0 || stride < size) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid head RMSNorm dimensions");
    }
    for (int i = 0; i < 3; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "head RMSNorm buffer %d is null", i);
        }
    }
    uint64_t elements = 0;
    uint64_t bytes = 0;
    uint64_t weight_bytes = 0;
    if (__builtin_mul_overflow(heads, stride, &elements) ||
        !checked_float_bytes(elements, &bytes) ||
        !checked_float_bytes(size, &weight_bytes) ||
        !buffer_range_ok(op.buf[0], op.off[0], bytes) ||
        !buffer_range_ok(op.buf[1], 0, weight_bytes) ||
        !buffer_range_ok(op.buf[2], op.off[2], bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "head RMSNorm buffer is too small");
    }
    return YUUKA_OK;
}

yuuka_status validate_rope_plan_op(const yuuka_op & op) {
    const uint64_t heads = op.n[0];
    const uint64_t stride = op.n[1];
    const uint64_t head_dim = op.n[2];
    const uint64_t rot_dim = op.n[3];
    if (heads == 0 || rot_dim == 0 || rot_dim % 2 != 0 || rot_dim > head_dim ||
        stride < head_dim) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid RoPE dimensions");
    }
    if (rot_dim / 2 > 1024) {
        return fail(YUUKA_ERR_UNSUPPORTED, "RoPE rotation dimension is too large");
    }
    if (op.buf[0] == nullptr) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "RoPE buffer is null");
    }
    uint64_t elements = 0;
    uint64_t bytes = 0;
    if (__builtin_mul_overflow(heads, stride, &elements) ||
        !checked_float_bytes(elements, &bytes) ||
        !buffer_range_ok(op.buf[0], op.off[0], bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "RoPE buffer is too small");
    }
    return YUUKA_OK;
}

yuuka_status validate_attention_plan_op(const yuuka_op & op) {
    const uint64_t kv_heads = op.n[0];
    const uint64_t heads = op.n[1];
    const uint64_t head_dim = op.n[2];
    const uint64_t kv_dim = op.n[3];
    const uint64_t capacity = op.u[0];
    if (kv_heads == 0 || heads == 0 || head_dim == 0 || kv_dim == 0 ||
        capacity == 0 || heads % kv_heads != 0 || kv_dim != kv_heads * head_dim) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid attention dimensions");
    }
    if (head_dim > 256) {
        return fail(YUUKA_ERR_UNSUPPORTED, "attention head dimension exceeds 256");
    }
    for (int i = 0; i < 5; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "attention buffer %d is null", i);
        }
    }
    uint64_t q_elements = 0;
    uint64_t out_elements = 0;
    uint64_t kv_elements = 0;
    uint64_t score_elements = 0;
    uint64_t q_bytes = 0;
    uint64_t out_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t score_bytes = 0;
    if (__builtin_mul_overflow(heads, 2 * head_dim, &q_elements) ||
        __builtin_mul_overflow(heads, head_dim, &out_elements) ||
        __builtin_mul_overflow(capacity, kv_dim, &kv_elements) ||
        __builtin_mul_overflow(heads, capacity, &score_elements) ||
        !checked_float_bytes(q_elements, &q_bytes) ||
        !checked_float_bytes(out_elements, &out_bytes) ||
        !checked_float_bytes(kv_elements, &kv_bytes) ||
        !checked_float_bytes(score_elements, &score_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "attention dimensions overflow");
    }
    if (!buffer_range_ok(op.buf[0], op.off[0], q_bytes) ||
        !buffer_range_ok(op.buf[1], op.off[1], kv_bytes) ||
        !buffer_range_ok(op.buf[2], op.off[2], kv_bytes) ||
        !buffer_range_ok(op.buf[3], op.off[3], out_bytes) ||
        !buffer_range_ok(op.buf[4], op.off[4], score_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "attention buffer is too small");
    }
    return YUUKA_OK;
}

yuuka_status validate_conv1d_plan_op(const yuuka_op & op) {
    const uint64_t channels = op.n[0];
    const uint64_t kernel = op.n[1];
    if (channels == 0 || kernel < 2) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid convolution dimensions");
    }
    for (int i = 0; i < 4; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "convolution buffer %d is null", i);
        }
    }
    uint64_t state_elements = 0;
    uint64_t weight_elements = 0;
    uint64_t state_bytes = 0;
    uint64_t weight_bytes = 0;
    uint64_t channel_bytes = 0;
    if (__builtin_mul_overflow(channels, kernel - 1, &state_elements) ||
        __builtin_mul_overflow(channels, kernel, &weight_elements) ||
        !checked_float_bytes(state_elements, &state_bytes) ||
        !checked_float_bytes(weight_elements, &weight_bytes) ||
        !checked_float_bytes(channels, &channel_bytes) ||
        !buffer_range_ok(op.buf[0], op.off[0], state_bytes) ||
        !buffer_range_ok(op.buf[1], op.off[1], weight_bytes) ||
        !buffer_range_ok(op.buf[2], op.off[2], channel_bytes) ||
        !buffer_range_ok(op.buf[3], op.off[3], channel_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "convolution buffer is too small");
    }
    return YUUKA_OK;
}

yuuka_status validate_gdn_plan_op(const yuuka_op & op) {
    const uint64_t groups = op.n[0];
    const uint64_t heads = op.n[1];
    const uint64_t state_size = op.n[2];
    if (groups == 0 || heads == 0 || state_size == 0 || groups > heads) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid GDN dimensions");
    }
    for (int i = 0; i < 9; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "GDN buffer %d is null", i);
        }
    }
    uint64_t state_elements = 0;
    uint64_t q_elements = 0;
    uint64_t value_elements = 0;
    uint64_t state_bytes = 0;
    uint64_t q_bytes = 0;
    uint64_t value_bytes = 0;
    uint64_t head_bytes = 0;
    if (__builtin_mul_overflow(heads, state_size, &state_elements) ||
        __builtin_mul_overflow(state_elements, state_size, &state_elements) ||
        __builtin_mul_overflow(groups, state_size, &q_elements) ||
        __builtin_mul_overflow(heads, state_size, &value_elements) ||
        !checked_float_bytes(state_elements, &state_bytes) ||
        !checked_float_bytes(q_elements, &q_bytes) ||
        !checked_float_bytes(value_elements, &value_bytes) ||
        !checked_float_bytes(heads, &head_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "GDN dimensions overflow");
    }
    if (!buffer_range_ok(op.buf[0], op.off[0], state_bytes) ||
        !buffer_range_ok(op.buf[1], op.off[1], q_bytes) ||
        !buffer_range_ok(op.buf[2], op.off[2], q_bytes) ||
        !buffer_range_ok(op.buf[3], op.off[3], value_bytes) ||
        !buffer_range_ok(op.buf[4], op.off[4], head_bytes) ||
        !buffer_range_ok(op.buf[5], op.off[5], head_bytes) ||
        !buffer_range_ok(op.buf[6], op.off[6], head_bytes) ||
        !buffer_range_ok(op.buf[7], op.off[7], head_bytes) ||
        !buffer_range_ok(op.buf[8], op.off[8], value_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "GDN buffer is too small");
    }
    return YUUKA_OK;
}

// validate_recurrent_token_plan_op checks the fused per-token delta-net
// operator. The register-resident kernel is compiled for a 128-wide state, so
// any other width is unsupported rather than silently routed elsewhere.
yuuka_status validate_recurrent_token_plan_op(const yuuka_op & op) {
    if (op.u[0] > YUUKA_GATE_SIGMOID) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid recurrent token gate mode");
    }
    const uint64_t groups = op.n[0];
    const uint64_t heads = op.n[1];
    const uint64_t state_size = op.n[2];
    if (groups == 0 || heads == 0 || groups > heads) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid recurrent token dimensions");
    }
    if (state_size != 128) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "recurrent token supports a 128-wide state, got %llu",
                    static_cast<unsigned long long>(state_size));
    }
    for (int i = 0; i < 11; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "recurrent token buffer %d is null", i);
        }
    }
    uint64_t state_elements = 0;
    uint64_t group_elements = 0;
    uint64_t head_elements = 0;
    uint64_t state_bytes = 0;
    uint64_t group_bytes = 0;
    uint64_t row_bytes = 0;
    uint64_t param_bytes = 0;
    uint64_t state_weight_bytes = 0;
    if (__builtin_mul_overflow(heads, state_size, &state_elements) ||
        __builtin_mul_overflow(state_elements, state_size, &state_elements) ||
        __builtin_mul_overflow(groups, state_size, &group_elements) ||
        __builtin_mul_overflow(heads, state_size, &head_elements) ||
        !checked_float_bytes(state_elements, &state_bytes) ||
        !checked_float_bytes(group_elements, &group_bytes) ||
        !checked_float_bytes(head_elements, &row_bytes) ||
        !checked_float_bytes(heads, &param_bytes) ||
        !checked_float_bytes(op.n[2], &state_weight_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "recurrent token dimensions overflow");
    }
    const uint64_t bytes[11] = {state_bytes, group_bytes, group_bytes, row_bytes,
                                param_bytes, param_bytes, param_bytes, param_bytes,
                                row_bytes,  state_weight_bytes, row_bytes};
    for (int i = 0; i < 11; ++i) {
        if (op.off[i] % alignof(float) != 0 ||
            !buffer_range_ok(op.buf[i], op.off[i], bytes[i])) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "recurrent token buffer %d is too small",
                        i);
        }
    }
    return YUUKA_OK;
}

// validate_conv_l2norm_plan_op checks the fused convolution and L2 norm. The
// kernel normalizes whole 128-value groups inside a 256-channel block, so a
// shape whose groups would cross a block boundary is unsupported.
yuuka_status validate_conv_l2norm_plan_op(const yuuka_op & op) {
    const uint64_t channels = op.n[0];
    const uint64_t kernel = op.n[1];
    const uint64_t qk_channels = op.n[2];
    const uint64_t q_channels = op.n[3];
    const uint64_t state = op.n[4];
    if (channels == 0 || kernel < 2 || qk_channels > channels) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid conv L2Norm dimensions");
    }
    if (state != 128) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "conv L2Norm supports a 128-wide norm group, got %llu",
                    static_cast<unsigned long long>(state));
    }
    if (channels % 256 != 0 || qk_channels % 256 != 0 || q_channels % state != 0 ||
        q_channels > qk_channels) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "conv L2Norm requires 256-aligned channels and whole norm groups");
    }
    for (int i = 0; i < 4; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "conv L2Norm buffer %d is null", i);
        }
    }
    uint64_t state_elements = 0;
    uint64_t weight_elements = 0;
    uint64_t state_bytes = 0;
    uint64_t weight_bytes = 0;
    uint64_t channel_bytes = 0;
    if (__builtin_mul_overflow(channels, kernel - 1, &state_elements) ||
        __builtin_mul_overflow(channels, kernel, &weight_elements) ||
        !checked_float_bytes(state_elements, &state_bytes) ||
        !checked_float_bytes(weight_elements, &weight_bytes) ||
        !checked_float_bytes(channels, &channel_bytes) ||
        !buffer_range_ok(op.buf[0], op.off[0], state_bytes) ||
        !buffer_range_ok(op.buf[1], op.off[1], weight_bytes) ||
        !buffer_range_ok(op.buf[2], op.off[2], channel_bytes) ||
        !buffer_range_ok(op.buf[3], op.off[3], channel_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "conv L2Norm buffer is too small");
    }
    return YUUKA_OK;
}

yuuka_status validate_elementwise_plan_op(const yuuka_op & op, int buffers) {
    const uint64_t count = op.n[0];
    if (count == 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid elementwise size");
    }
    for (int i = 0; i < buffers; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "elementwise buffer %d is null", i);
        }
    }
    uint64_t bytes = 0;
    if (!checked_float_bytes(count, &bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "elementwise dimensions overflow");
    }
    for (int i = 0; i < buffers; ++i) {
        if (!buffer_range_ok(op.buf[i], op.off[i], bytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "elementwise buffer %d is too small", i);
        }
    }
    return YUUKA_OK;
}

// validate_argmax_plan_op checks a row-wise argmax over logits [rows, vocab].
// buf[0] is the FP32 logit matrix, buf[1] the int32 token output, and buf[2] an
// optional FP32 maximum-value output. Only the plan tail flag is accepted.
yuuka_status validate_argmax_plan_op(const yuuka_op & op) {
    const uint64_t rows = op.n[0];
    const uint64_t vocab = op.n[1];
    if (rows == 0 || vocab == 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid argmax dimensions");
    }
    if (op.buf[0] == nullptr || op.buf[1] == nullptr) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "argmax logits or tokens buffer is null");
    }
    if ((op.flags & ~YUUKA_OP_FLAG_TAIL) != 0) {
        return fail(YUUKA_ERR_UNSUPPORTED, "argmax plan flags are not supported");
    }
    uint64_t logits_elements = 0;
    uint64_t logits_bytes = 0;
    uint64_t row_bytes = 0;
    if (__builtin_mul_overflow(rows, vocab, &logits_elements) ||
        !checked_float_bytes(logits_elements, &logits_bytes) ||
        !checked_float_bytes(rows, &row_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "argmax dimensions overflow");
    }
    if (op.off[0] % 4 != 0 || op.off[1] % 4 != 0 ||
        !buffer_range_ok(op.buf[0], op.off[0], logits_bytes) ||
        !buffer_range_ok(op.buf[1], op.off[1], row_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "argmax buffer is too small or misaligned");
    }
    if (op.buf[2] != nullptr &&
        (op.off[2] % 4 != 0 || !buffer_range_ok(op.buf[2], op.off[2], row_bytes))) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "argmax value buffer is too small or misaligned");
    }
    return YUUKA_OK;
}

yuuka_status validate_kv_write_plan_op(const yuuka_op & op) {
    const uint64_t kv_dim = op.n[0];
    if (kv_dim == 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid KV write width");
    }
    for (int i = 0; i < 4; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "KV write buffer %d is null", i);
        }
    }
    uint64_t bytes = 0;
    if (!checked_float_bytes(kv_dim, &bytes) ||
        !buffer_range_ok(op.buf[0], op.off[0], bytes) ||
        !buffer_range_ok(op.buf[1], op.off[1], bytes) ||
        !buffer_range_ok(op.buf[2], op.off[2], bytes) ||
        !buffer_range_ok(op.buf[3], op.off[3], bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "KV write buffer is too small");
    }
    return YUUKA_OK;
}

// Compact buckets are indexed by int32 offsets supplied by MOE_ROUTE.
bool check_moe_offsets(const yuuka_op & op, int slot, uint64_t count_bytes) {
    return op.buf[slot] == nullptr ||
           aligned_op_range(op, slot, count_bytes, alignof(int32_t));
}

yuuka_status validate_moe_route_plan_op(const yuuka_op & op) {
    const uint64_t rows = op.n[0];
    const uint64_t experts = op.n[1];
    const uint64_t used = op.n[2];
    if (rows == 0 || experts == 0 || used == 0 || used > experts) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid MoE route dimensions");
    }
    // moe_route_kernel keeps one expert candidate per 32-lane wave in registers
    // and is instantiated up to 32 candidates per lane. A larger expert count
    // would silently drop candidates, so it is rejected here.
    if (experts > 32 * 32 || used > 32) {
        return fail(YUUKA_ERR_UNSUPPORTED, "MoE route supports at most 1024 experts and 32 slots");
    }
    for (int i = 0; i < 7; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "MoE route buffer %d is null", i);
        }
    }
    const uint64_t bucket_experts = op.buf[7] == nullptr ? experts : 1;
    uint64_t logits = 0;
    uint64_t row_used = 0;
    uint64_t buckets = 0;
    if (__builtin_mul_overflow(rows, experts, &logits) ||
        __builtin_mul_overflow(rows, used, &row_used) ||
        row_used > INT32_MAX ||
        __builtin_mul_overflow(row_used, bucket_experts, &buckets)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "MoE route dimensions overflow");
    }
    uint64_t logits_bytes = 0;
    uint64_t row_used_bytes = 0;
    uint64_t count_bytes = 0;
    uint64_t bucket_bytes = 0;
    if (__builtin_mul_overflow(logits, uint64_t(4), &logits_bytes) ||
        __builtin_mul_overflow(row_used, uint64_t(4), &row_used_bytes) ||
        __builtin_mul_overflow(experts, uint64_t(4), &count_bytes) ||
        __builtin_mul_overflow(buckets, uint64_t(4), &bucket_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "MoE route dimensions overflow");
    }
    if (!check_moe_offsets(op, 7, count_bytes) ||
        !aligned_op_range(op, 0, logits_bytes, 4) ||
        !aligned_op_range(op, 1, row_used_bytes, 4) ||
        !aligned_op_range(op, 2, row_used_bytes, 4) ||
        !aligned_op_range(op, 3, count_bytes, 4) ||
        !aligned_op_range(op, 4, bucket_bytes, 4) ||
        !aligned_op_range(op, 5, bucket_bytes, 4) ||
        !aligned_op_range(op, 6, bucket_bytes, 4)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "MoE route buffer is too small");
    }
    if (op.buf[7] != nullptr) {
        const uint64_t sizes[] = {logits_bytes, row_used_bytes, row_used_bytes, count_bytes,
                                  bucket_bytes, bucket_bytes, bucket_bytes};
        for (int i = 0; i < 7; ++i) {
            if (op.buf[i] == op.buf[7] && op.off[i] < op.off[7] + count_bytes &&
                op.off[7] < op.off[i] + sizes[i]) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT, "compact route offsets overlap buffer %d", i);
            }
        }
    }
    if (op.buf[8] != nullptr) {
        if (op.buf[7] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "MoE route work-tile descriptors require compact offsets");
        }
        yuuka_moe_tiles_layout layout{};
        if (!yuuka_moe_tiles_compute_layout(rows, experts, used, &layout)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "MoE work-tile descriptor layout overflows");
        }
        if (!aligned_op_range(op, 8, layout.total_bytes, 16)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "MoE route work-tile buffer is too small or unaligned");
        }
        const uint64_t sizes[] = {logits_bytes, row_used_bytes, row_used_bytes, count_bytes,
                                  bucket_bytes, bucket_bytes, bucket_bytes, count_bytes};
        for (int i = 0; i < 8; ++i) {
            if (op.buf[i] == op.buf[8] && op.off[i] < op.off[8] + layout.total_bytes &&
                op.off[8] < op.off[i] + sizes[i]) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT, "MoE route work-tile buffer overlaps buffer %d", i);
            }
        }
    }
    return YUUKA_OK;
}

// validate_moe_route_selected_plan_op checks the one-row decode router. The
// kernel keeps the top-k body of the binned route but has no counts or bucket
// buffers, so the batch is exactly one row and the selected count is bounded by
// one wave (32 lanes).
yuuka_status validate_moe_route_selected_plan_op(const yuuka_op & op) {
    const uint64_t rows = op.n[0];
    const uint64_t experts = op.n[1];
    const uint64_t used = op.n[2];
    if (rows != 1 || experts == 0 || used == 0 || used > experts) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "invalid selected MoE route dimensions");
    }
    if (experts > 32 * 32 || used > 32) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "selected MoE route supports at most 1024 experts and 32 slots");
    }
    if (op.off[0] != 0 || op.off[1] != 0 || op.off[2] != 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "selected MoE route requires zero offsets");
    }
    for (int i = 0; i < 3; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "selected MoE route buffer %d is null", i);
        }
    }
    uint64_t logits_bytes = 0;
    uint64_t row_bytes = 0;
    if (__builtin_mul_overflow(experts, uint64_t(4), &logits_bytes) ||
        __builtin_mul_overflow(used, uint64_t(4), &row_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "selected MoE route dimensions overflow");
    }
    if (!buffer_range_ok(op.buf[0], 0, logits_bytes) ||
        !buffer_range_ok(op.buf[1], 0, row_bytes) ||
        !buffer_range_ok(op.buf[2], 0, row_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "selected MoE route buffer is too small");
    }
    return YUUKA_OK;
}

yuuka_status validate_moe_gate_up_plan_op(const yuuka_op & op) {
    const uint64_t hidden = op.n[0];
    const uint64_t ffn = op.n[1];
    const uint64_t rows = op.n[2];
    const uint64_t experts = op.n[3];
    const uint64_t used = op.n[4];
    const uint32_t dtype = op.u[0];
    if (hidden == 0 || ffn == 0 || rows == 0 || experts == 0 || used == 0 ||
        used > experts || !check_moe_dtype(hidden, dtype)) {
        return fail(YUUKA_ERR_UNSUPPORTED, "invalid MoE gate/up dimensions or dtype");
    }
    for (int i = 0; i < 8; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "MoE gate/up buffer %d is null", i);
        }
    }
    uint64_t hidden_row = 0;
    uint64_t weight_rows = 0;
    uint64_t weight_bytes = 0;
    uint64_t norm_elements = 0;
    uint64_t norm_bytes = 0;
    uint64_t row_used = 0;
    uint64_t out_elems = 0;
    uint64_t out_bytes = 0;
    const uint64_t bucket_experts = op.buf[8] == nullptr ? experts : 1;
    uint64_t bucket_rows = 0;
    uint64_t bucket_bytes = 0;
    uint64_t count_bytes = 0;
    if (!moe_row_bytes(hidden, dtype, &hidden_row) ||
        __builtin_mul_overflow(ffn, experts, &weight_rows) ||
        __builtin_mul_overflow(weight_rows, hidden_row, &weight_bytes) ||
        __builtin_mul_overflow(rows, hidden, &norm_elements) ||
        !checked_float_bytes(norm_elements, &norm_bytes) ||
        __builtin_mul_overflow(rows, used, &row_used) ||
        __builtin_mul_overflow(row_used, ffn, &out_elems) ||
        !checked_float_bytes(out_elems, &out_bytes) ||
        __builtin_mul_overflow(row_used, bucket_experts, &bucket_rows) ||
        !checked_float_bytes(bucket_rows, &bucket_bytes) ||
        !checked_float_bytes(experts, &count_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "MoE gate/up dimensions overflow");
    }
    if (!check_moe_offsets(op, 8, count_bytes) ||
        !aligned_op_range(op, 0, norm_bytes, 4) ||
        !aligned_op_range(op, 1, weight_bytes, dtype == YUUKA_DTYPE_F32 ? 4 : 2) ||
        !aligned_op_range(op, 2, weight_bytes, dtype == YUUKA_DTYPE_F32 ? 4 : 2) ||
        !aligned_op_range(op, 3, count_bytes, 4) ||
        !aligned_op_range(op, 4, bucket_bytes, 4) ||
        !aligned_op_range(op, 5, bucket_bytes, 4) ||
        !aligned_op_range(op, 6, out_bytes, 4) ||
        !aligned_op_range(op, 7, out_bytes, 4)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "MoE gate/up buffer is too small");
    }
    return YUUKA_OK;
}

yuuka_status validate_moe_down_plan_op(const yuuka_op & op) {
    const uint64_t ffn = op.n[0];
    const uint64_t hidden = op.n[1];
    const uint64_t rows = op.n[2];
    const uint64_t experts = op.n[3];
    const uint64_t used = op.n[4];
    const uint32_t dtype = op.u[0];
    if (ffn == 0 || hidden == 0 || rows == 0 || experts == 0 || used == 0 ||
        used > experts || !check_moe_dtype(ffn, dtype)) {
        return fail(YUUKA_ERR_UNSUPPORTED, "invalid MoE down dimensions or dtype");
    }
    for (int i = 0; i < 6; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "MoE down buffer %d is null", i);
        }
    }
    uint64_t ffn_row = 0;
    uint64_t weight_rows = 0;
    uint64_t weight_bytes = 0;
    uint64_t row_used = 0;
    uint64_t act_elems = 0;
    uint64_t act_bytes = 0;
    uint64_t out_elems = 0;
    uint64_t out_bytes = 0;
    const uint64_t bucket_experts = op.buf[6] == nullptr ? experts : 1;
    uint64_t bucket_rows = 0;
    uint64_t bucket_bytes = 0;
    uint64_t count_bytes = 0;
    if (!moe_row_bytes(ffn, dtype, &ffn_row) ||
        __builtin_mul_overflow(hidden, experts, &weight_rows) ||
        __builtin_mul_overflow(weight_rows, ffn_row, &weight_bytes) ||
        __builtin_mul_overflow(rows, used, &row_used) ||
        __builtin_mul_overflow(row_used, ffn, &act_elems) ||
        !checked_float_bytes(act_elems, &act_bytes) ||
        __builtin_mul_overflow(row_used, hidden, &out_elems) ||
        !checked_float_bytes(out_elems, &out_bytes) ||
        __builtin_mul_overflow(row_used, bucket_experts, &bucket_rows) ||
        !checked_float_bytes(bucket_rows, &bucket_bytes) ||
        !checked_float_bytes(experts, &count_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "MoE down dimensions overflow");
    }
    if (!check_moe_offsets(op, 6, count_bytes) ||
        !aligned_op_range(op, 0, act_bytes, 4) ||
        !aligned_op_range(op, 1, weight_bytes, dtype == YUUKA_DTYPE_F32 ? 4 : 2) ||
        !aligned_op_range(op, 2, count_bytes, 4) ||
        !aligned_op_range(op, 3, bucket_bytes, 4) ||
        !aligned_op_range(op, 4, bucket_bytes, 4) ||
        !aligned_op_range(op, 5, out_bytes, 4)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "MoE down buffer is too small");
    }
    return YUUKA_OK;
}

// validate_moe_gate_up_q8_plan_op checks the grouped gate/up projection over a
// Q8_1 activation tile. It mirrors validate_moe_gate_up_plan_op and adds the
// int8 activation and scale spans plus the IQ-only dtype and 256-value width
// rules the dp4a kernels require.
yuuka_status validate_moe_gate_up_q8_plan_op(const yuuka_op & op) {
    const uint64_t hidden = op.n[0];
    const uint64_t ffn = op.n[1];
    const uint64_t rows = op.n[2];
    const uint64_t experts = op.n[3];
    const uint64_t used = op.n[4];
    const uint32_t dtype = op.u[0];
    if (hidden == 0 || ffn == 0 || rows == 0 || experts == 0 || used == 0 ||
        used > experts || hidden % 256 != 0 || ffn % 256 != 0 ||
        !check_moe_iq_dtype(hidden, dtype)) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "invalid Q8 MoE gate/up dimensions or dtype");
    }
    for (int i = 0; i < 9; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "Q8 MoE gate/up buffer %d is null", i);
        }
    }
    uint64_t hidden_row = 0;
    uint64_t weight_rows = 0;
    uint64_t weight_bytes = 0;
    uint64_t norm_qs_bytes = 0;
    uint64_t norm_ds_bytes = 0;
    uint64_t row_used = 0;
    uint64_t out_elems = 0;
    uint64_t out_bytes = 0;
    const uint64_t bucket_experts = op.buf[9] == nullptr ? experts : 1;
    uint64_t bucket_rows = 0;
    uint64_t bucket_bytes = 0;
    uint64_t count_bytes = 0;
    if (!moe_row_bytes(hidden, dtype, &hidden_row) ||
        __builtin_mul_overflow(ffn, experts, &weight_rows) ||
        __builtin_mul_overflow(weight_rows, hidden_row, &weight_bytes) ||
        __builtin_mul_overflow(rows, hidden, &norm_qs_bytes) ||
        __builtin_mul_overflow(rows * (hidden / 32), uint64_t(8), &norm_ds_bytes) ||
        __builtin_mul_overflow(rows, used, &row_used) ||
        __builtin_mul_overflow(row_used, ffn, &out_elems) ||
        !checked_float_bytes(out_elems, &out_bytes) ||
        __builtin_mul_overflow(row_used, bucket_experts, &bucket_rows) ||
        !checked_float_bytes(bucket_rows, &bucket_bytes) ||
        !checked_float_bytes(experts, &count_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "Q8 MoE gate/up dimensions overflow");
    }
    if (!check_moe_offsets(op, 9, count_bytes) ||
        !aligned_op_range(op, 0, norm_qs_bytes, 16) ||
        !aligned_op_range(op, 1, norm_ds_bytes, 8) ||
        !aligned_op_range(op, 2, weight_bytes, 2) ||
        !aligned_op_range(op, 3, weight_bytes, 2) ||
        !aligned_op_range(op, 4, count_bytes, 4) ||
        !aligned_op_range(op, 5, bucket_bytes, 4) ||
        !aligned_op_range(op, 6, bucket_bytes, 4) ||
        !aligned_op_range(op, 7, out_bytes, 4) ||
        !aligned_op_range(op, 8, out_bytes, 4)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "Q8 MoE gate/up buffer is too small");
    }
    return YUUKA_OK;
}

// check_moe_mmq_dtype reports whether the int8 WMMA expert kernels decode the
// dtype. They stage the K-quants through the shared MMQ tile staging and the IQ
// codebooks through the dot8 decoders of kernels/hip/iq_decode.cuh, so the
// served set is the union of both decode families. Every codebook packs
// packed blocks. IQ4_NL and Q2_0 can also complete a 128-value step.
bool check_moe_mmq_dtype(uint64_t n_in, uint32_t dtype) {
    switch (dtype) {
        case YUUKA_DTYPE_IQ4_NL:
        case YUUKA_DTYPE_Q2_0:
            return n_in % 128 == 0;
        case YUUKA_DTYPE_IQ3_XXS:
        case YUUKA_DTYPE_IQ4_XS:
        case YUUKA_DTYPE_Q4_K:
        case YUUKA_DTYPE_Q5_K:
        case YUUKA_DTYPE_Q6_K:
        case YUUKA_DTYPE_IQ2_XXS:
        case YUUKA_DTYPE_IQ2_S:
        case YUUKA_DTYPE_IQ3_S:
            return n_in % 256 == 0;
        default:
            return false;
    }
}

// check_moe_mmq_tile reports whether the assignment tile width is one of the
// measured instantiations. A width outside this set is a planning error, not a
// reason to silently run another tile.
bool check_moe_mmq_tile(uint64_t tile_j) {
    return tile_j == 16 || tile_j == 32 || tile_j == 64 || tile_j == 128;
}

// validate_moe_gate_up_mmq_plan_op checks the grouped gate/up projection over a
// Q8_1 activation tile with the int8 WMMA expert kernels. It mirrors
// validate_moe_gate_up_q8_plan_op with the K-quant and IQ dtype set, 128-value K
// steps, and the assignment tile width in n[5].
yuuka_status validate_moe_gate_up_mmq_plan_op(const yuuka_op & op) {
    const uint64_t hidden = op.n[0];
    const uint64_t ffn = op.n[1];
    const uint64_t rows = op.n[2];
    const uint64_t experts = op.n[3];
    const uint64_t used = op.n[4];
    const uint64_t tile_j = op.n[5];
    const uint32_t dtype = op.u[0];
    const bool fused = op.u[1] == YUUKA_MOE_GATE_UP_MMQ_SWIGLU_Q8;
    if (!fused && op.u[1] != YUUKA_MOE_GATE_UP_MMQ_SPLIT) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unknown MMQ MoE gate/up mode %u", op.u[1]);
    }
    if (hidden == 0 || ffn == 0 || rows == 0 || experts == 0 || used == 0 ||
        used > experts || hidden % 128 != 0 || ffn % 128 != 0 ||
        !check_moe_mmq_dtype(hidden, dtype) || !check_moe_mmq_tile(tile_j)) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "invalid MMQ MoE gate/up dimensions, dtype, or tile width");
    }
    for (int i = 0; i < 9; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "MMQ MoE gate/up buffer %d is null", i);
        }
    }
    uint64_t hidden_row = 0;
    uint64_t weight_rows = 0;
    uint64_t weight_bytes = 0;
    uint64_t norm_qs_bytes = 0;
    uint64_t norm_ds_bytes = 0;
    uint64_t row_used = 0;
    uint64_t out_elems = 0;
    uint64_t out_bytes = 0;
    const uint64_t bucket_experts = op.buf[9] == nullptr ? experts : 1;
    uint64_t bucket_rows = 0;
    uint64_t bucket_bytes = 0;
    uint64_t count_bytes = 0;
    if (!moe_row_bytes(hidden, dtype, &hidden_row) ||
        __builtin_mul_overflow(ffn, experts, &weight_rows) ||
        __builtin_mul_overflow(weight_rows, hidden_row, &weight_bytes) ||
        __builtin_mul_overflow(rows, hidden, &norm_qs_bytes) ||
        __builtin_mul_overflow(rows * (hidden / 32), uint64_t(8), &norm_ds_bytes) ||
        __builtin_mul_overflow(rows, used, &row_used) ||
        __builtin_mul_overflow(row_used, ffn, &out_elems) ||
        (!fused && !checked_float_bytes(out_elems, &out_bytes)) ||
        __builtin_mul_overflow(row_used, bucket_experts, &bucket_rows) ||
        !checked_float_bytes(bucket_rows, &bucket_bytes) ||
        !checked_float_bytes(experts, &count_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "MMQ MoE gate/up dimensions overflow");
    }
    const uint64_t weight_alignment =
        dtype == YUUKA_DTYPE_Q4_K || dtype == YUUKA_DTYPE_Q5_K ? 8 : 2;
    if ((op.flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_MOE_COMPACT_ACT)) != 0) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unsupported MMQ MoE gate/up flags %u", op.flags);
    }
    if ((op.flags & YUUKA_OP_FLAG_MOE_COMPACT_ACT) != 0 && op.buf[9] == nullptr) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "MMQ MoE gate/up compact activations require compact offsets");
    }
    uint64_t tiles_bytes = 0;
    if (op.buf[10] != nullptr) {
        if (op.buf[9] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "MMQ MoE gate/up work-tile descriptors require compact offsets");
        }
        yuuka_moe_tiles_layout layout{};
        if (!yuuka_moe_tiles_compute_layout(rows, experts, used, &layout)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "MMQ MoE gate/up work-tile layout overflows");
        }
        tiles_bytes = layout.total_bytes;
    }
    if (fused) {
        // The kernel consumes one base offset per expert, including the last
        // expert. The scale pair takes eight bytes per 32 activation digits.
        return validate_plan_spans(op, {{norm_qs_bytes, 16}, {norm_ds_bytes, 8},
            {weight_bytes, weight_alignment}, {weight_bytes, weight_alignment},
            {count_bytes, 4}, {bucket_bytes, 4}, {bucket_bytes, 4},
            {out_elems, 16, true}, {out_elems / 4, 8, true}, {count_bytes, 4, false, true},
            {tiles_bytes, 16, false, true}});
    }
    if (!check_moe_offsets(op, 9, count_bytes) ||
        !aligned_op_range(op, 0, norm_qs_bytes, 16) ||
        !aligned_op_range(op, 1, norm_ds_bytes, 8) ||
        !aligned_op_range(op, 2, weight_bytes, weight_alignment) ||
        !aligned_op_range(op, 3, weight_bytes, weight_alignment) ||
        !aligned_op_range(op, 4, count_bytes, 4) ||
        !aligned_op_range(op, 5, bucket_bytes, 4) ||
        !aligned_op_range(op, 6, bucket_bytes, 4) ||
        !aligned_op_range(op, 7, out_bytes, 4) ||
        !aligned_op_range(op, 8, out_bytes, 4) ||
        (op.buf[10] != nullptr && !aligned_op_range(op, 10, tiles_bytes, 16))) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "MMQ MoE gate/up buffer is too small");
    }
    if (op.buf[10] != nullptr) {
        for (int out_idx : {7, 8}) {
            if (op.buf[out_idx] == op.buf[10] &&
                op.off[out_idx] < op.off[10] + tiles_bytes &&
                op.off[10] < op.off[out_idx] + out_bytes) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "MMQ MoE gate/up output overlaps work-tile descriptors");
            }
        }
    }
    return YUUKA_OK;
}

// validate_moe_down_mmq_plan_op checks the grouped down projection over the
// Q8_1 SwiGLU activations, with the same dtype, width, and tile rules.
yuuka_status validate_moe_down_mmq_plan_op(const yuuka_op & op) {
    const uint64_t ffn = op.n[0];
    const uint64_t hidden = op.n[1];
    const uint64_t rows = op.n[2];
    const uint64_t experts = op.n[3];
    const uint64_t used = op.n[4];
    const uint64_t tile_j = op.n[5];
    const uint32_t dtype = op.u[0];
    if (ffn == 0 || hidden == 0 || rows == 0 || experts == 0 || used == 0 ||
        used > experts || ffn % 128 != 0 || hidden % 128 != 0 ||
        !check_moe_mmq_dtype(ffn, dtype) || !check_moe_mmq_tile(tile_j)) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "invalid MMQ MoE down dimensions, dtype, or tile width");
    }
    for (int i = 0; i < 7; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "MMQ MoE down buffer %d is null", i);
        }
    }
    uint64_t ffn_row = 0;
    uint64_t weight_rows = 0;
    uint64_t weight_bytes = 0;
    uint64_t row_used = 0;
    uint64_t act_bytes = 0;
    uint64_t act_ds_bytes = 0;
    uint64_t out_elems = 0;
    uint64_t out_bytes = 0;
    const uint64_t bucket_experts = op.buf[7] == nullptr ? experts : 1;
    uint64_t bucket_rows = 0;
    uint64_t bucket_bytes = 0;
    uint64_t count_bytes = 0;
    const bool out_bf16 = (op.flags & YUUKA_OP_FLAG_MOE_OUT_BF16) != 0;
    if ((op.flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_MOE_COMPACT_ACT |
                      YUUKA_OP_FLAG_MOE_OUT_BF16)) != 0) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unsupported MMQ MoE down flags %u", op.flags);
    }
    if ((op.flags & YUUKA_OP_FLAG_MOE_COMPACT_ACT) != 0 && op.buf[7] == nullptr) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "MMQ MoE down compact activations require compact offsets");
    }
    if (!moe_row_bytes(ffn, dtype, &ffn_row) ||
        __builtin_mul_overflow(hidden, experts, &weight_rows) ||
        __builtin_mul_overflow(weight_rows, ffn_row, &weight_bytes) ||
        __builtin_mul_overflow(rows, used, &row_used) ||
        __builtin_mul_overflow(row_used, ffn, &act_bytes) ||
        __builtin_mul_overflow(row_used * (ffn / 32), uint64_t(8), &act_ds_bytes) ||
        __builtin_mul_overflow(row_used, hidden, &out_elems) ||
        (out_bf16 ? __builtin_mul_overflow(out_elems, uint64_t(2), &out_bytes)
                  : !checked_float_bytes(out_elems, &out_bytes)) ||
        __builtin_mul_overflow(row_used, bucket_experts, &bucket_rows) ||
        !checked_float_bytes(bucket_rows, &bucket_bytes) ||
        !checked_float_bytes(experts, &count_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "MMQ MoE down dimensions overflow");
    }
    const uint64_t weight_alignment =
        dtype == YUUKA_DTYPE_Q4_K || dtype == YUUKA_DTYPE_Q5_K ? 8 : 2;
    uint64_t tiles_bytes = 0;
    if (op.buf[8] != nullptr) {
        if (op.buf[7] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "MMQ MoE down work-tile descriptors require compact offsets");
        }
        yuuka_moe_tiles_layout layout{};
        if (!yuuka_moe_tiles_compute_layout(rows, experts, used, &layout)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "MMQ MoE down work-tile layout overflows");
        }
        tiles_bytes = layout.total_bytes;
    }
    return validate_plan_spans(op, {{act_bytes, 16}, {act_ds_bytes, 8},
        {weight_bytes, weight_alignment}, {count_bytes, 4}, {bucket_bytes, 4},
        {bucket_bytes, 4}, {out_bytes, out_bf16 ? 2u : 4u, true},
        {count_bytes, 4, false, true}, {tiles_bytes, 16, false, true}});
}

// check_moe_f16_dtype reports whether the F16 WMMA expert kernels decode the
// dtype. They decode the K-quants and Q8_0 with one scale per 32-value group
// (Q6_K per 16) and require K to be a multiple of 256 so every 64-value stage
// stays inside whole quantization blocks.
bool check_moe_f16_dtype(uint64_t n_in, uint32_t dtype) {
    switch (dtype) {
        case YUUKA_DTYPE_Q4_K:
        case YUUKA_DTYPE_Q5_K:
        case YUUKA_DTYPE_Q6_K:
        case YUUKA_DTYPE_Q8_0:
            return n_in % 256 == 0;
        default:
            return false;
    }
}

// validate_moe_gate_up_f16_plan_op checks the F16 WMMA gate/up projection. The
// kernel takes an F16 copy of the layer input and writes the F16 SwiGLU rows in
// compact assignment order, so it requires the compact offsets.
yuuka_status validate_moe_gate_up_f16_plan_op(const yuuka_op & op) {
    const uint64_t hidden = op.n[0];
    const uint64_t ffn = op.n[1];
    const uint64_t rows = op.n[2];
    const uint64_t experts = op.n[3];
    const uint64_t used = op.n[4];
    const uint32_t dtype = op.u[0];
    if (hidden == 0 || ffn == 0 || rows == 0 || experts == 0 || used == 0 ||
        used > experts || hidden % 256 != 0 || ffn % 256 != 0 ||
        !check_moe_f16_dtype(hidden, dtype)) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "invalid F16 MoE gate/up dimensions or dtype");
    }
    for (int i = 0; i < 7; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "F16 MoE gate/up buffer %d is null", i);
        }
    }
    uint64_t hidden_row = 0;
    uint64_t weight_rows = 0;
    uint64_t weight_bytes = 0;
    uint64_t norm_bytes = 0;
    uint64_t row_used = 0;
    uint64_t out_elems = 0;
    uint64_t out_bytes = 0;
    uint64_t count_bytes = 0;
    uint64_t assign_bytes = 0;
    if (!moe_row_bytes(hidden, dtype, &hidden_row) ||
        __builtin_mul_overflow(ffn, experts, &weight_rows) ||
        __builtin_mul_overflow(weight_rows, hidden_row, &weight_bytes) ||
        __builtin_mul_overflow(rows, hidden, &norm_bytes) ||
        __builtin_mul_overflow(rows, used, &row_used) ||
        __builtin_mul_overflow(row_used, ffn, &out_elems) ||
        __builtin_mul_overflow(out_elems, uint64_t(2), &out_bytes) ||
        !checked_float_bytes(experts, &count_bytes) ||
        !checked_float_bytes(row_used, &assign_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "F16 MoE gate/up dimensions overflow");
    }
    // The F16 route reads a whole 256-value block with 16-byte vector loads at
    // block boundaries, so the K-quant weight buffer must be 16-byte aligned.
    const uint64_t weight_alignment =
        dtype == YUUKA_DTYPE_Q4_K || dtype == YUUKA_DTYPE_Q5_K ? 16 : 2;
    if ((op.flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_MOE_F16_REFERENCE)) != 0) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unsupported F16 MoE gate/up flags %u", op.flags);
    }
    return validate_plan_spans(op, {{norm_bytes, 2}, {weight_bytes, weight_alignment},
        {weight_bytes, weight_alignment}, {count_bytes, 4}, {assign_bytes, 4},
        {out_bytes, 16}, {count_bytes, 4}});
}

// validate_moe_down_f16_plan_op checks the F16 WMMA down projection. The
// activation is the F16 SwiGLU tile in compact assignment order and the output
// is FP32 in (row, slot) order for the existing reduce-add.
yuuka_status validate_moe_down_f16_plan_op(const yuuka_op & op) {
    const uint64_t ffn = op.n[0];
    const uint64_t hidden = op.n[1];
    const uint64_t rows = op.n[2];
    const uint64_t experts = op.n[3];
    const uint64_t used = op.n[4];
    const uint32_t dtype = op.u[0];
    if (ffn == 0 || hidden == 0 || rows == 0 || experts == 0 || used == 0 ||
        used > experts || ffn % 256 != 0 || hidden % 128 != 0 ||
        !check_moe_f16_dtype(ffn, dtype)) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "invalid F16 MoE down dimensions or dtype");
    }
    for (int i = 0; i < 7; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "F16 MoE down buffer %d is null", i);
        }
    }
    uint64_t ffn_row = 0;
    uint64_t weight_rows = 0;
    uint64_t weight_bytes = 0;
    uint64_t row_used = 0;
    uint64_t act_bytes = 0;
    uint64_t out_elems = 0;
    uint64_t out_bytes = 0;
    uint64_t count_bytes = 0;
    uint64_t act_elems = 0;
    uint64_t assign_bytes = 0;
    if (!moe_row_bytes(ffn, dtype, &ffn_row) ||
        __builtin_mul_overflow(hidden, experts, &weight_rows) ||
        __builtin_mul_overflow(weight_rows, ffn_row, &weight_bytes) ||
        __builtin_mul_overflow(rows, used, &row_used) ||
        __builtin_mul_overflow(row_used, ffn, &act_elems) ||
        __builtin_mul_overflow(act_elems, uint64_t(2), &act_bytes) ||
        __builtin_mul_overflow(row_used, hidden, &out_elems) ||
        !checked_float_bytes(out_elems, &out_bytes) ||
        !checked_float_bytes(experts, &count_bytes) ||
        !checked_float_bytes(row_used, &assign_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "F16 MoE down dimensions overflow");
    }
    const uint64_t weight_alignment =
        dtype == YUUKA_DTYPE_Q4_K || dtype == YUUKA_DTYPE_Q5_K ? 16 : 2;
    if ((op.flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_MOE_F16_REFERENCE |
                      YUUKA_OP_FLAG_MOE_OUT_F16)) != 0) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unsupported F16 MoE down flags %u", op.flags);
    }
    // The F16 down output stores eight halfs per vector, so its span is half
    // the FP32 span and needs the same 16-byte alignment.
    const bool out_f16 = (op.flags & YUUKA_OP_FLAG_MOE_OUT_F16) != 0;
    if (out_f16) {
        out_bytes = out_elems * 2;
    }
    return validate_plan_spans(op, {{act_bytes, 16}, {weight_bytes, weight_alignment},
        {count_bytes, 4}, {assign_bytes, 4}, {assign_bytes, 4},
        {out_bytes, out_f16 ? 16u : 4u}, {count_bytes, 4}});
}

// validate_moe_down_q8_plan_op checks the grouped down projection over the Q8_1
// SwiGLU activations, with the same dtype and width rules.
yuuka_status validate_moe_down_q8_plan_op(const yuuka_op & op) {
    const uint64_t ffn = op.n[0];
    const uint64_t hidden = op.n[1];
    const uint64_t rows = op.n[2];
    const uint64_t experts = op.n[3];
    const uint64_t used = op.n[4];
    const uint32_t dtype = op.u[0];
    if (ffn == 0 || hidden == 0 || rows == 0 || experts == 0 || used == 0 ||
        used > experts || ffn % 256 != 0 || hidden % 256 != 0 ||
        !check_moe_iq_dtype(ffn, dtype)) {
        return fail(YUUKA_ERR_UNSUPPORTED, "invalid Q8 MoE down dimensions or dtype");
    }
    for (int i = 0; i < 7; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "Q8 MoE down buffer %d is null", i);
        }
    }
    uint64_t ffn_row = 0;
    uint64_t weight_rows = 0;
    uint64_t weight_bytes = 0;
    uint64_t row_used = 0;
    uint64_t act_bytes = 0;
    uint64_t act_ds_bytes = 0;
    uint64_t out_elems = 0;
    uint64_t out_bytes = 0;
    const uint64_t bucket_experts = op.buf[7] == nullptr ? experts : 1;
    uint64_t bucket_rows = 0;
    uint64_t bucket_bytes = 0;
    uint64_t count_bytes = 0;
    if (!moe_row_bytes(ffn, dtype, &ffn_row) ||
        __builtin_mul_overflow(hidden, experts, &weight_rows) ||
        __builtin_mul_overflow(weight_rows, ffn_row, &weight_bytes) ||
        __builtin_mul_overflow(rows, used, &row_used) ||
        __builtin_mul_overflow(row_used, ffn, &act_bytes) ||
        __builtin_mul_overflow(row_used * (ffn / 32), uint64_t(8), &act_ds_bytes) ||
        __builtin_mul_overflow(row_used, hidden, &out_elems) ||
        !checked_float_bytes(out_elems, &out_bytes) ||
        __builtin_mul_overflow(row_used, bucket_experts, &bucket_rows) ||
        !checked_float_bytes(bucket_rows, &bucket_bytes) ||
        !checked_float_bytes(experts, &count_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "Q8 MoE down dimensions overflow");
    }
    if (!check_moe_offsets(op, 7, count_bytes) ||
        !aligned_op_range(op, 0, act_bytes, 16) ||
        !aligned_op_range(op, 1, act_ds_bytes, 8) ||
        !aligned_op_range(op, 2, weight_bytes, 2) ||
        !aligned_op_range(op, 3, count_bytes, 4) ||
        !aligned_op_range(op, 4, bucket_bytes, 4) ||
        !aligned_op_range(op, 5, bucket_bytes, 4) ||
        !aligned_op_range(op, 6, out_bytes, 4)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "Q8 MoE down buffer is too small");
    }
    return YUUKA_OK;
}

yuuka_status validate_moe_reduce_plan_op(const yuuka_op & op) {
    const uint64_t hidden = op.n[0];
    const uint64_t rows = op.n[1];
    const uint64_t used = op.n[2];
    if ((op.flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_MOE_OUT_BF16)) != 0) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unsupported MoE reduce flags %u", op.flags);
    }
    const bool out_bf16 = (op.flags & YUUKA_OP_FLAG_MOE_OUT_BF16) != 0;
    if (hidden == 0 || rows == 0 || used == 0 || op.u[0] > 1 ||
        hidden > INT32_MAX || rows > INT32_MAX || used > INT32_MAX) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid MoE reduce dimensions or accumulation mode");
    }
    for (int i = 0; i < 3; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "MoE reduce buffer %d is null", i);
        }
    }
    const bool has_shared = op.buf[3] != nullptr || op.buf[4] != nullptr || op.buf[5] != nullptr;
    if (has_shared) {
        if (op.buf[3] == nullptr || op.buf[4] == nullptr || op.buf[5] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "fused MoE reduce+shared requires shared_out, gate, and norm buffers");
        }
        if (op.u[1] != YUUKA_DTYPE_F32 && op.u[1] != YUUKA_DTYPE_BF16) {
            return fail(YUUKA_ERR_UNSUPPORTED,
                        "unsupported fused MoE shared gate dtype %u", op.u[1]);
        }
    }
    uint64_t row_hidden = 0;
    uint64_t row_used = 0;
    uint64_t out_elems = 0;
    uint64_t x_bytes = 0;
    uint64_t out_bytes = 0;
    uint64_t weight_bytes = 0;
    uint64_t gate_bytes = 0;
    if (__builtin_mul_overflow(rows, hidden, &row_hidden) ||
        __builtin_mul_overflow(rows, used, &row_used) ||
        __builtin_mul_overflow(row_used, hidden, &out_elems) ||
        !checked_float_bytes(row_hidden, &x_bytes) ||
        (out_bf16 ? __builtin_mul_overflow(out_elems, uint64_t(2), &out_bytes)
                  : !checked_float_bytes(out_elems, &out_bytes)) ||
        !checked_float_bytes(row_used, &weight_bytes) ||
        (has_shared && !checked_row_bytes(hidden, op.u[1], &gate_bytes))) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "MoE reduce dimensions overflow");
    }
    if (has_shared) {
        return validate_plan_spans(op, {
            {x_bytes, 4, true},
            {out_bytes, out_bf16 ? uint64_t(2) : uint64_t(4)},
            {weight_bytes, 4},
            {x_bytes, 4},
            {gate_bytes, op.u[1] == YUUKA_DTYPE_BF16 ? uint64_t(2) : uint64_t(4)},
            {x_bytes, 4},
        });
    }
    if (!aligned_op_range(op, 0, x_bytes, 4) ||
        !aligned_op_range(op, 1, out_bytes, out_bf16 ? 2 : 4) ||
        !aligned_op_range(op, 2, weight_bytes, 4)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "MoE reduce buffer is too small");
    }
    return YUUKA_OK;
}

// validate_moe_gate_up_selected_plan_op checks the decode-form expert gate and
// up projections. Blocks are indexed by (expert-FFN row, routing slot), so the
// act buffer is [rows*used, ffn] and ids is [rows*used].
yuuka_status validate_moe_gate_up_selected_plan_op(const yuuka_op & op) {
    const uint64_t hidden = op.n[0];
    const uint64_t ffn = op.n[1];
    const uint64_t rows = op.n[2];
    const uint64_t used = op.n[3];
    const uint64_t experts = op.n[4];
    const uint32_t dtype = op.u[0];
    if (hidden == 0 || ffn == 0 || rows == 0 || experts == 0 || used == 0 ||
        used > experts || !check_moe_dtype(hidden, dtype)) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "invalid MoE selected gate/up dimensions or dtype");
    }
    for (int i = 0; i < 5; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "MoE selected gate/up buffer %d is null", i);
        }
    }
    uint64_t hidden_row = 0;
    uint64_t weight_rows = 0;
    uint64_t weight_bytes = 0;
    uint64_t norm_elements = 0;
    uint64_t norm_bytes = 0;
    uint64_t slots = 0;
    uint64_t ids_bytes = 0;
    uint64_t act_elements = 0;
    uint64_t act_bytes = 0;
    if (!moe_row_bytes(hidden, dtype, &hidden_row) ||
        __builtin_mul_overflow(ffn, experts, &weight_rows) ||
        __builtin_mul_overflow(weight_rows, hidden_row, &weight_bytes) ||
        __builtin_mul_overflow(rows, hidden, &norm_elements) ||
        !checked_float_bytes(norm_elements, &norm_bytes) ||
        __builtin_mul_overflow(rows, used, &slots) ||
        !checked_float_bytes(slots, &ids_bytes) ||
        __builtin_mul_overflow(slots, ffn, &act_elements) ||
        !checked_float_bytes(act_elements, &act_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "MoE selected gate/up dimensions overflow");
    }
    if (!buffer_range_ok(op.buf[0], 0, norm_bytes) ||
        !buffer_range_ok(op.buf[1], 0, ids_bytes) ||
        !buffer_range_ok(op.buf[2], 0, weight_bytes) ||
        !buffer_range_ok(op.buf[3], 0, weight_bytes) ||
        !buffer_range_ok(op.buf[4], 0, act_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "MoE selected gate/up buffer is too small");
    }
    return YUUKA_OK;
}

// validate_moe_down_selected_plan_op checks the decode-form expert down
// projection.
yuuka_status validate_moe_down_selected_plan_op(const yuuka_op & op) {
    const uint64_t ffn = op.n[0];
    const uint64_t hidden = op.n[1];
    const uint64_t rows = op.n[2];
    const uint64_t used = op.n[3];
    const uint64_t experts = op.n[4];
    const uint32_t dtype = op.u[0];
    if (ffn == 0 || hidden == 0 || rows == 0 || experts == 0 || used == 0 ||
        used > experts || !check_moe_dtype(ffn, dtype)) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "invalid MoE selected down dimensions or dtype");
    }
    for (int i = 0; i < 4; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "MoE selected down buffer %d is null", i);
        }
    }
    uint64_t ffn_row = 0;
    uint64_t weight_rows = 0;
    uint64_t weight_bytes = 0;
    uint64_t slots = 0;
    uint64_t ids_bytes = 0;
    uint64_t act_elements = 0;
    uint64_t act_bytes = 0;
    uint64_t out_elements = 0;
    uint64_t out_bytes = 0;
    if (!moe_row_bytes(ffn, dtype, &ffn_row) ||
        __builtin_mul_overflow(hidden, experts, &weight_rows) ||
        __builtin_mul_overflow(weight_rows, ffn_row, &weight_bytes) ||
        __builtin_mul_overflow(rows, used, &slots) ||
        !checked_float_bytes(slots, &ids_bytes) ||
        __builtin_mul_overflow(slots, ffn, &act_elements) ||
        !checked_float_bytes(act_elements, &act_bytes) ||
        __builtin_mul_overflow(slots, hidden, &out_elements) ||
        !checked_float_bytes(out_elements, &out_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "MoE selected down dimensions overflow");
    }
    if (!buffer_range_ok(op.buf[0], 0, act_bytes) ||
        !buffer_range_ok(op.buf[1], 0, ids_bytes) ||
        !buffer_range_ok(op.buf[2], 0, weight_bytes) ||
        !buffer_range_ok(op.buf[3], 0, out_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "MoE selected down buffer is too small");
    }
    return YUUKA_OK;
}

// validate_moe_shared_add_plan_op checks the sigmoid-gated shared expert
// accumulation. The gate is one F32 or BF16 vector of hidden values.
yuuka_status validate_moe_shared_add_plan_op(const yuuka_op & op) {
    const uint64_t hidden = op.n[0];
    const uint64_t rows = op.n[1];
    const uint32_t dtype = op.u[0];
    if (dtype != YUUKA_DTYPE_F32 && dtype != YUUKA_DTYPE_BF16) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unsupported MoE shared gate dtype %u", dtype);
    }
    if (hidden == 0 || rows == 0 || hidden > INT32_MAX || rows > INT32_MAX) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "invalid MoE shared add dimensions");
    }
    for (int i = 0; i < 4; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "MoE shared add buffer %d is null", i);
        }
    }
    uint64_t elements = 0;
    uint64_t row_bytes = 0;
    uint64_t gate_bytes = 0;
    if (__builtin_mul_overflow(rows, hidden, &elements) ||
        !checked_float_bytes(elements, &row_bytes) ||
        !checked_row_bytes(hidden, dtype, &gate_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "MoE shared add dimensions overflow");
    }
    if (!aligned_op_range(op, 0, row_bytes, 4) ||
        !aligned_op_range(op, 1, row_bytes, 4) ||
        !aligned_op_range(op, 2, gate_bytes, dtype == YUUKA_DTYPE_BF16 ? 2 : 4) ||
        !aligned_op_range(op, 3, row_bytes, 4)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "MoE shared add buffer is too small");
    }
    return YUUKA_OK;
}

template <typename Fn>
yuuka_status guard(Fn && fn) {
    try {
        return fn();
    } catch (const std::bad_alloc &) {
        return fail(YUUKA_ERR_INTERNAL, "host allocation failed");
    } catch (const std::exception & e) {
        return fail(YUUKA_ERR_INTERNAL, "unexpected exception: %s", e.what());
    } catch (...) {
        return fail(YUUKA_ERR_INTERNAL, "unexpected non-standard exception");
    }
}

// op_ptr resolves a slot of the op to a device pointer. Optional slots that the
// op leaves null resolve to null so a launcher can select a fallback path.
template <typename T>
T * op_ptr(yuuka_op const & op, int index) {
    if (op.buf[index] == nullptr) {
        return nullptr;
    }
    return reinterpret_cast<T *>(static_cast<uint8_t *>(op.buf[index]->ptr) + op.off[index]);
}

yuuka_status launch_gemv_batch_dispatch(yuuka_op const & op, hipStream_t stream) {
    auto * out = op_ptr<float>(op, 2);
    const auto * x = op_ptr<const float>(op, 1);
    const void * w = op_ptr<const void>(op, 0);
    const uint64_t n_in = op.n[0];
    const uint64_t n_out = op.n[1];
    const uint64_t batch = op.n[2];
    switch (op.u[0]) {
        case YUUKA_DTYPE_F32:
            yuuka::launch_gemv_batch_f32(out, x, static_cast<const float *>(w), n_in, n_out, batch, stream);
            break;
        case YUUKA_DTYPE_F16:
            yuuka::launch_gemv_batch_f16(out, x, w, n_in, n_out, batch, stream);
            break;
        case YUUKA_DTYPE_BF16:
        case YUUKA_DTYPE_IQ4_NL:
        case YUUKA_DTYPE_IQ4_XS:
            yuuka::launch_gemv_bf16_iq4(out, x, w, n_in, n_out, batch, op.u[0], stream);
            break;
        case YUUKA_DTYPE_Q4_0:
            yuuka::launch_gemv_batch_q4_0(out, x, w, n_in, n_out, batch, stream);
            break;
        case YUUKA_DTYPE_Q5_0:
            yuuka::launch_gemv_batch_q5_0(out, x, w, n_in, n_out, batch, stream);
            break;
        case YUUKA_DTYPE_Q8_0:
            yuuka::launch_gemv_batch_q8_0(out, x, w, n_in, n_out, batch, stream);
            break;
        case YUUKA_DTYPE_Q4_K:
            yuuka::launch_gemv_batch_q4_k(out, x, w, n_in, n_out, batch, stream);
            break;
        case YUUKA_DTYPE_Q5_K:
            yuuka::launch_gemv_batch_q5_k(out, x, w, n_in, n_out, batch, stream);
            break;
        case YUUKA_DTYPE_Q6_K:
            yuuka::launch_gemv_batch_q6_k(out, x, w, n_in, n_out, batch, stream);
            break;
        default:
            return fail(YUUKA_ERR_UNSUPPORTED, "unsupported gemv dtype %u", op.u[0]);
    }
    return YUUKA_OK;
}

yuuka_status launch_gemm_dispatch(yuuka_op const & op, yuuka_stream * owner) {
    const hipStream_t stream = owner->stream;
    auto * out = op_ptr<float>(op, 2);
    const void * w = op_ptr<const void>(op, 0);
    const uint64_t n_in = op.n[0];
    const uint64_t n_out = op.n[1];
    const uint64_t batch = op.n[2];
    const uint32_t dtype = op.u[0];
    const uint32_t path = op.u[1];
    if (path == YUUKA_GEMM_PATH_BF16_HC_PACKED) {
        if (!yuuka::launch_hc_down_bf16_packed(out, op_ptr<void>(op, 3), op.n[3],
                                               op_ptr<const void>(op, 1), w, batch, stream,
                                               (op.flags & YUUKA_OP_FLAG_HC_PACKED_INPUT) != 0)) {
            return fail(YUUKA_ERR_UNSUPPORTED, "packed HC BF16 GEMM requires native gfx1151 WMMA");
        }
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "packed HC BF16 WMMA launch: %s", hip_error(err));
        }
        return YUUKA_OK;
    }
    if (path == YUUKA_GEMM_PATH_F16_128) {
        bool launched;
        if ((op.flags & YUUKA_OP_FLAG_SSM_CONV) != 0) {
            launched = yuuka::launch_gemm_f16_ssm_conv(
                out, op_ptr<float>(op, 3), op_ptr<const void>(op, 1), w,
                op_ptr<const float>(op, 4), n_in, n_out, batch, dtype, stream);
        } else {
            launched = yuuka::launch_gemm_f16_wide(
                out, op_ptr<const void>(op, 1), w, n_in, n_out, batch, dtype,
                op.flags, op.u[2], op.u[3], stream);
        }
        if (!launched) {
            return fail(YUUKA_ERR_UNSUPPORTED,
                        "wide F16 GEMM requires native gfx1151 WMMA and a supported tile");
        }
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "wide F16 WMMA launch: %s", hip_error(err));
        }
        return YUUKA_OK;
    }
    if (path == YUUKA_GEMM_PATH_BLAS) {
        const void * x16 = op_ptr<const void>(op, 1);
        void * out16 = op_ptr<void>(op, 3);
        int status;
        if (dtype == YUUKA_DTYPE_BF16) {
            // The plan may reserve more than the legacy 16-bit scratch span.
            const uint64_t scratch_bytes = (op.flags & YUUKA_OP_FLAG_BF16_SCRATCH) != 0
                ? op.n[3] : n_out * batch * 2;
            if (yuuka::launch_gemm_bf16_wmma_direct(out, out16, scratch_bytes, x16, w,
                                                    n_in, n_out, batch, stream)) {
                const hipError_t err = hipGetLastError();
                if (err != hipSuccess) {
                    return fail(YUUKA_ERR_DEVICE, "BF16 WMMA launch: %s", hip_error(err));
                }
                return YUUKA_OK;
            }
            const std::lock_guard<std::mutex> lock(owner->bf16_blas_mutex);
            if (owner->bf16_blas == nullptr) {
                status = yuuka::create_gemm_blas_handle(stream, &owner->bf16_blas);
                if (status != 0) {
                    return fail(YUUKA_ERR_DEVICE, "rocBLAS handle creation failed with status %d", status);
                }
            }
            status = yuuka::launch_gemm_blas_bf16(owner->bf16_blas, out, out16, x16, w,
                                                  n_in, n_out, batch, stream);
        } else {
            status = yuuka::launch_gemm_blas_f16(out, out16, x16, w, n_in, n_out, batch, stream);
        }
        if (status != 0) {
            return fail(YUUKA_ERR_DEVICE, "rocBLAS gemm failed with status %d", status);
        }
        return YUUKA_OK;
    }
    if (path == YUUKA_GEMM_PATH_MMQ) {
        yuuka::launch_gemm_mmq_f32out(out, op_ptr<const void>(op, 1),
                                      op_ptr<const void>(op, 3), w, n_in, n_out,
                                      batch, dtype, stream);
        return YUUKA_OK;
    }
    if (path == YUUKA_GEMM_PATH_WMMA ||
        (path == YUUKA_GEMM_PATH_AUTO && dtype != YUUKA_DTYPE_F32 &&
         dtype != YUUKA_DTYPE_BF16)) {
        yuuka::launch_gemm_wmma_f32out(out, op_ptr<const float>(op, 1), w,
                                       n_in, n_out, batch, dtype, stream);
        return YUUKA_OK;
    }
    if (dtype == YUUKA_DTYPE_BF16) {
        yuuka::launch_gemm_bf16(out, op_ptr<const float>(op, 1), w,
                                n_in, n_out, batch, stream);
        return YUUKA_OK;
    }
    if (dtype != YUUKA_DTYPE_F32) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unsupported gemm dtype %u", dtype);
    }
    yuuka::launch_gemm_f32(out, op_ptr<const float>(op, 1),
                           static_cast<const float *>(w), n_in, n_out, batch, stream);
    return YUUKA_OK;
}

yuuka_status launch_gemm_swiglu_dispatch(yuuka_op const & op, hipStream_t stream) {    auto * out = op_ptr<float>(op, 3);
    const auto * x = op_ptr<const float>(op, 2);
    const void * gate = op_ptr<const void>(op, 0);
    const void * up = op_ptr<const void>(op, 1);
    yuuka::launch_gemm_wmma_swiglu_f32out(out, x, gate, up, op.n[0], op.n[1],
                                          op.n[2], op.u[0], stream);
    return YUUKA_OK;
}

yuuka_status launch_lm_head_dispatch(yuuka_op const & op, hipStream_t stream) {
    auto * out = op_ptr<float>(op, 2);
    const auto * x = op_ptr<const float>(op, 1);
    const void * w = op_ptr<const void>(op, 0);
    if (out == nullptr || x == nullptr || w == nullptr) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "lm head requires weights, x, and out");
    }
    const uint64_t n_in = op.n[0];
    const uint64_t n_out = op.n[1];
    const uint64_t rows = op.n[2];
    if (n_in == 0 || n_out == 0 || rows == 0 || rows > 16 || !check_stream_width(n_in, op.u[0])) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "invalid lm head shape %llu -> %llu for %llu rows",
                    static_cast<unsigned long long>(n_in),
                    static_cast<unsigned long long>(n_out),
                    static_cast<unsigned long long>(rows));
    }
    uint64_t row_bytes = 0;
    if (!checked_row_bytes(n_in, op.u[0], &row_bytes)) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unsupported lm head dtype %u", op.u[0]);
    }
    yuuka::launch_lm_head_f32out(out, x, w, n_in, n_out, rows, op.u[0], stream);
    return YUUKA_OK;
}

yuuka_status launch_lm_head_ws_dispatch(yuuka_op const & op, hipStream_t stream) {
    auto * out = op_ptr<float>(op, 2);
    const auto * x = op_ptr<const float>(op, 1);
    const void * w = op_ptr<const void>(op, 0);
    if (out == nullptr || x == nullptr || w == nullptr) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "lm head ws requires weights, x, and out");
    }
    const uint64_t n_in = op.n[0];
    const uint64_t n_out = op.n[1];
    const uint64_t rows = op.n[2];
    if (n_in == 0 || n_out == 0 || rows == 0 || rows > 512 || !check_stream_width(n_in, op.u[0])) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "invalid lm head ws shape %llu -> %llu for %llu rows",
                    static_cast<unsigned long long>(n_in),
                    static_cast<unsigned long long>(n_out),
                    static_cast<unsigned long long>(rows));
    }
    uint64_t row_bytes = 0;
    if (!checked_row_bytes(n_in, op.u[0], &row_bytes)) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unsupported lm head ws dtype %u", op.u[0]);
    }
    yuuka::launch_lm_head_ws_f32out(out, x, w, n_in, n_out, rows, op.u[0], stream);
    return YUUKA_OK;
}

yuuka_status launch_gemv_dispatch(yuuka_op const & op, hipStream_t stream) {
    auto * out = op_ptr<float>(op, 2);
    const auto * x = op_ptr<const float>(op, 1);
    const void * w = op_ptr<const void>(op, 0);
    const uint64_t n_in = op.n[0];
    const uint64_t n_out = op.n[1];
    switch (op.u[0]) {
        case YUUKA_DTYPE_F32:
            yuuka::launch_gemv_f32(out, x, static_cast<const float *>(w), n_in, n_out, stream);
            break;
        case YUUKA_DTYPE_F16:
            yuuka::launch_gemv_f16(out, x, w, n_in, n_out, stream);
            break;
        case YUUKA_DTYPE_BF16:
        case YUUKA_DTYPE_IQ4_NL:
        case YUUKA_DTYPE_IQ4_XS:
            yuuka::launch_gemv_bf16_iq4(out, x, w, n_in, n_out, 1, op.u[0], stream);
            break;
        case YUUKA_DTYPE_Q4_0:
            yuuka::launch_gemv_q4_0(out, x, w, n_in, n_out, stream);
            break;
        case YUUKA_DTYPE_Q5_0:
            yuuka::launch_gemv_q5_0(out, x, w, n_in, n_out, stream);
            break;
        case YUUKA_DTYPE_Q8_0:
            yuuka::launch_gemv_q8_0(out, x, w, n_in, n_out, stream);
            break;
        case YUUKA_DTYPE_Q4_K:
            yuuka::launch_gemv_q4_k(out, x, w, n_in, n_out, stream);
            break;
        case YUUKA_DTYPE_Q5_K:
            yuuka::launch_gemv_q5_k(out, x, w, n_in, n_out, stream);
            break;
        case YUUKA_DTYPE_Q6_K:
            yuuka::launch_gemv_q6_k(out, x, w, n_in, n_out, stream);
            break;
        default:
            return fail(YUUKA_ERR_UNSUPPORTED, "unsupported gemv dtype %u", op.u[0]);
    }
    return YUUKA_OK;
}

yuuka_status launch_qsa_op(const yuuka_op & op, uint32_t position,
                          const int32_t * dynamic, hipStream_t stream) {
    const auto [rows, ratio, displacement] = qsa_dimensions(op);
    const uint32_t capacity = op.u[1];
    if (dynamic == nullptr && uint64_t(position) + displacement + rows > capacity) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "QSA position and rows exceed capacity");
    }
    const yuuka::QSAWindow window{int(rows), int(ratio), int(op.u[0]), int(capacity),
                                  op.u[2], position, uint32_t(displacement), dynamic};
    hipError_t error;
    switch (op.code) {
        case YUUKA_OP_QSA_INDEXER_WRITE:
            error = yuuka::launch_qsa_indexer_write(
                op_ptr<const float>(op, 0), op_ptr<const float>(op, 1), op_ptr<float>(op, 2),
                op_ptr<void>(op, 3), op_ptr<const int32_t>(op, 4), int(op.n[0]), int(op.n[1]),
                op.f[0], op.f[1], window, stream);
            break;
        case YUUKA_OP_QSA_SELECT:
            error = yuuka::launch_qsa_select(
                op_ptr<const float>(op, 0), op_ptr<const void>(op, 1), op_ptr<const int32_t>(op, 2),
                op_ptr<int32_t>(op, 3), op_ptr<float>(op, 4), int(op.n[0]), int(op.n[1]),
                int(op.n[3]), int(op.u[3]), window, stream);
            break;
        default:
            // f[1] carries the fast-tier selection; only that tier takes the
            // sparse WMMA tile for the 8:1 group. The packed tile is the
            // default there unless the caller asks for the single-row A/B arm.
            error = yuuka::launch_qsa_attention(
                op_ptr<const float>(op, 0), op_ptr<const void>(op, 1), op_ptr<const void>(op, 2),
                op_ptr<float>(op, 3), op_ptr<const int32_t>(op, 4), op_ptr<const int32_t>(op, 5),
                op_ptr<float>(op, 6), int(op.n[1]), int(op.n[0]), int(op.n[2]), int(op.n[4]),
                op.f[0], window, stream, op.f[1] != 0.0f,
                (op.flags & YUUKA_OP_FLAG_QSA_SINGLE_ROW) == 0);
            break;
    }
    return error == hipSuccess ? YUUKA_OK :
        fail(YUUKA_ERR_DEVICE, "QSA op %u: %s", op.code, hip_error(error));
}

// One descriptor row per opcode. The validator, dispatch, and graph-capture
// policy are registered together so a new opcode cannot be half-wired.
struct OpContext {
    int32_t token;
    uint32_t position;
    yuuka_stream * owner;
    const int32_t * dynamic;
};

enum class CapturePolicy { Replay, Never, QSARow1 };

struct OpDesc {
    yuuka_status (*validate)(const yuuka_op *, bool gfx1151);
    yuuka_status (*dispatch)(const yuuka_op &, const OpContext &);
    CapturePolicy capture;
};

static yuuka_status dispatch_gemv(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka_status status = launch_gemv_dispatch(op, stream);
    if (status != YUUKA_OK) {
        return status;
    }
    return YUUKA_OK;
}

static yuuka_status dispatch_gemm(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka_status status = launch_gemm_dispatch(op, owner);
    if (status != YUUKA_OK) {
        return status;
    }
    return YUUKA_OK;
}

static yuuka_status dispatch_gemm_swiglu(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka_status status = launch_gemm_swiglu_dispatch(op, stream);
    if (status != YUUKA_OK) {
        return status;
    }
    return YUUKA_OK;
}

static yuuka_status dispatch_lm_head(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka_status status = launch_lm_head_dispatch(op, stream);
    if (status != YUUKA_OK) {
        return status;
    }
    return YUUKA_OK;
}

static yuuka_status dispatch_lm_head_ws(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka_status status = launch_lm_head_ws_dispatch(op, stream);
    if (status != YUUKA_OK) {
        return status;
    }
    return YUUKA_OK;
}

static yuuka_status dispatch_gemv_q8_1(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    if (op.u[1] == 0) {
        yuuka::launch_gemv_i8_f32out(
            op_ptr<float>(op, 3), op_ptr<const void>(op, 1),
            op_ptr<const void>(op, 2), op_ptr<const void>(op, 0), op.n[0],
            op.n[1], op.u[0], stream);
    } else {
        yuuka::launch_gemv_i8_fused_f32out(
            op_ptr<float>(op, 3), op_ptr<const float>(op, 1),
            op_ptr<const void>(op, 0), op.n[0], op.n[1], op.u[0], stream);
    }
    return YUUKA_OK;
}

static yuuka_status dispatch_gemv_batch(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka_status status = launch_gemv_batch_dispatch(op, stream);
    if (status != YUUKA_OK) {
        return status;
    }
    return YUUKA_OK;
}

static yuuka_status dispatch_rmsnorm_batch(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_rmsnorm_batch_f32(
        op_ptr<float>(op, 2), op_ptr<const float>(op, 0),
        op_ptr<const float>(op, 1), int(op.n[1]), int(op.n[0]),
        int(op.n[2]), int(op.n[3]), op.f[0], stream);
    return YUUKA_OK;
}

static yuuka_status dispatch_rmsnorm_heads_batch(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_rmsnorm_heads_batch_f32(
        op_ptr<float>(op, 2), op_ptr<const float>(op, 0),
        op_ptr<const float>(op, 1), int(op.n[3]), int(op.n[1]),
        int(op.n[0]), int(op.n[2]), op.f[0], stream);
    return YUUKA_OK;
}

static yuuka_status dispatch_rope_batch(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    const uint64_t first = uint64_t(position) + op.u[0];
    if (first + op.n[4] - 1 > INT32_MAX) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "batch RoPE position exceeds int32");
    }
    yuuka::launch_rope_batch_f32(
        op_ptr<float>(op, 0), int(op.n[4]), int(op.n[0]), int(op.n[1]),
        int(op.n[2]), int(op.n[3]), int(first), op.f[0], int(op.n[5]),
        stream);
    return YUUKA_OK;
}

static yuuka_status dispatch_kv_write_batch(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    const uint64_t rows = op.n[1];
    const uint64_t capacity = op.u[0];
    if (uint64_t(position) + rows > capacity) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "batch KV write at %u with %llu rows exceeds capacity %llu",
                    position, static_cast<unsigned long long>(rows),
                    static_cast<unsigned long long>(capacity));
    }
    yuuka::launch_kv_write_batch_f32(
        op_ptr<float>(op, 2), op_ptr<float>(op, 3),
        op_ptr<const float>(op, 0), op_ptr<const float>(op, 1),
        int(rows), int(op.n[0]), position, stream);
    return YUUKA_OK;
}

static yuuka_status dispatch_attention_prefill(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    const uint64_t rows = op.n[4];
    const uint64_t capacity = op.u[0];
    if (uint64_t(position) + rows > capacity) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "prefill attention at %u with %llu rows exceeds capacity %llu",
                    position, static_cast<unsigned long long>(rows),
                    static_cast<unsigned long long>(capacity));
    }
    yuuka::launch_attention_prefill_f32(
        op_ptr<float>(op, 3), op_ptr<const float>(op, 0),
        op_ptr<const float>(op, 1), op_ptr<const float>(op, 2),
        int(op.n[0]), int(op.n[1]), int(op.n[2]), int(op.n[3]),
        int(rows), int(position), int(capacity), op.f[0], stream);
    return YUUKA_OK;
}

static yuuka_status dispatch_recurrent_chunk(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_recurrent_chunk_f32(
        op_ptr<float>(op, 0), op_ptr<float>(op, 1),
        op_ptr<const float>(op, 2), op_ptr<const float>(op, 3),
        op_ptr<float>(op, 4), op_ptr<float>(op, 5),
        op_ptr<const float>(op, 6), op_ptr<const float>(op, 7),
        op_ptr<const float>(op, 8), op_ptr<const float>(op, 9),
        op_ptr<float>(op, 11), op_ptr<float>(op, 10),
        op_ptr<float>(op, 12), op_ptr<float>(op, 13),
        int(op.n[0]), int(op.n[1]), int(op.n[2]), int(op.n[3]),
        int(op.n[4]), int(op.n[5]), int(op.u[0]), op.f[0], op.f[1],
        op.u[1], (op.flags & YUUKA_OP_FLAG_SSM_CONV_APPLIED) != 0, stream);
    return YUUKA_OK;
}

static yuuka_status dispatch_embedding_batch(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_embedding_batch_f32(
        op_ptr<float>(op, 1), op_ptr<const void>(op, 0),
        op_ptr<const int32_t>(op, 2), int(op.n[1]), op.n[2],
        int64_t(op.n[0]), op.u[0], stream);
    return YUUKA_OK;
}

static yuuka_status dispatch_cast_f16(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_cast_f32_to_f16(
        op_ptr<void>(op, 1), op_ptr<const float>(op, 0), op.n[0], stream);
    return YUUKA_OK;
}

static yuuka_status dispatch_cast_bf16(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_cast_f32_to_bf16(
                    op_ptr<void>(op, 1), op_ptr<const float>(op, 0), op.n[0], stream);
                return YUUKA_OK;
}

static yuuka_status dispatch_dequant_f16(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_dequant_f16(op_ptr<void>(op, 1), op_ptr<const void>(op, 0),
                              op.n[0], op.n[1], op.u[0], stream);
    return YUUKA_OK;
}

static yuuka_status dispatch_quant_q8_1(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_quantize_q8_1(op_ptr<void>(op, 1), op_ptr<void>(op, 2),
                                op_ptr<const float>(op, 0), op.n[0], op.n[1],
                                stream);
    return YUUKA_OK;
}

static yuuka_status dispatch_silu_mul_quant_q8_1(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_silu_mul_quantize_q8_1(
        op_ptr<void>(op, 2), op_ptr<void>(op, 3), op_ptr<const float>(op, 0),
        op_ptr<const float>(op, 1), op.n[0], op.n[1], stream);
    return YUUKA_OK;
}

static yuuka_status dispatch_rmsnorm(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    auto * dst = op_ptr<float>(op, 2);
    const auto * src = op_ptr<const float>(op, 0);
    const auto * weight = op_ptr<const float>(op, 1);
    yuuka::launch_rmsnorm_f32(dst, src, weight, int64_t(op.n[0]), op.f[0], stream);
    return YUUKA_OK;
}

static yuuka_status dispatch_l2norm(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_l2norm_heads_f32(
        op_ptr<float>(op, 2), op_ptr<const float>(op, 0),
        int(op.n[0]), int64_t(op.n[1]), int64_t(op.n[2]),
        op.f[0], op.f[1], stream);
    return YUUKA_OK;
}

static yuuka_status dispatch_ple_dequant(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    uint64_t row_bytes = 0;
    if (!checked_row_bytes(op.n[0], op.u[0], &row_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid PLE packed row size");
    }
    yuuka::launch_ple_dequant(op_ptr<float>(op, 1), op_ptr<const void>(op, 0),
                               op.n[0], op.n[1], row_bytes, op.u[0], stream);
    return YUUKA_OK;
}

static yuuka_status dispatch_ple_gate_mul(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_ple_gate_mul(op_ptr<float>(op, 3), op_ptr<const float>(op, 0),
                                            op_ptr<const float>(op, 1), op_ptr<const float>(op, 2),
                                            op.n[0], op.n[1], op.n[2], stream);
                return YUUKA_OK;
}

static yuuka_status dispatch_ple_conv_add(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    const hipError_t error = yuuka::launch_ple_conv_add(
        op_ptr<float>(op, 0), op_ptr<const float>(op, 1), op_ptr<const float>(op, 2),
        op_ptr<float>(op, 3), op_ptr<const void>(op, 4), op.n[0], op.n[1],
        op.n[2], op.n[3], op.u[0], stream);
    if (error != hipSuccess) return fail(YUUKA_ERR_DEVICE, "PLE convolution: %s", hip_error(error));
    return YUUKA_OK;
}

static yuuka_status dispatch_qsa_indexer_write(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    return launch_qsa_op(op, position, dynamic, stream);
    return YUUKA_OK;
}

static yuuka_status dispatch_hc_replicate(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_hc_replicate(op_ptr<float>(op, 1), op_ptr<const float>(op, 0),
                                            op.n[0], op.n[1], op.n[2], stream);
                return YUUKA_OK;
}

static yuuka_status dispatch_hc_norm(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    const bool inject_q8 = (op.flags & YUUKA_OP_FLAG_HC_INJECT_Q8) != 0;
    const auto error = (op.flags & YUUKA_OP_FLAG_HC_PACKED_INPUT) != 0
        ? yuuka::launch_hc_norm_packed_input(op_ptr<float>(op, 0), nullptr, nullptr,
            op_ptr<const float>(op, 1), op_ptr<float>(op, 2), op_ptr<uint16_t>(op, 3),
            op_ptr<const uint16_t>(op, 4), op_ptr<float>(op, 5), op_ptr<float>(op, 8),
            op.f[0], stream, inject_q8)
        : yuuka::launch_hc_norm(
            op_ptr<float>(op, 2), op_ptr<const float>(op, 0), op_ptr<const float>(op, 1),
            op.n[0], op.n[1], op.n[2], op.f[0], stream, op_ptr<uint16_t>(op, 3),
            op_ptr<const uint16_t>(op, 4), op_ptr<float>(op, 5), op_ptr<float>(op, 8),
            inject_q8);
    if (error != hipSuccess) return fail(YUUKA_ERR_DEVICE, "HC norm: %s", hip_error(error));
    return YUUKA_OK;
}

static yuuka_status dispatch_hc_write_norm(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    const bool inject_q8 = (op.flags & YUUKA_OP_FLAG_HC_INJECT_Q8) != 0;
    const auto error = (op.flags & YUUKA_OP_FLAG_HC_PACKED_INPUT) != 0
        ? yuuka::launch_hc_norm_packed_input(op_ptr<float>(op, 0),
            op_ptr<const float>(op, 1), op_ptr<const float>(op, 2), op_ptr<const float>(op, 3),
            op_ptr<float>(op, 4), op_ptr<uint16_t>(op, 5), op_ptr<const uint16_t>(op, 6),
            op_ptr<float>(op, 7), op_ptr<float>(op, 8), op.f[0], stream, inject_q8)
        : yuuka::launch_hc_write_norm(op_ptr<float>(op, 0),
            op_ptr<const float>(op, 1), op_ptr<const float>(op, 2), op_ptr<const float>(op, 3),
            op_ptr<float>(op, 4), op_ptr<uint16_t>(op, 5), op.n[0], op.n[1], op.n[2],
            op.f[0], stream, op_ptr<const uint16_t>(op, 6), op_ptr<float>(op, 7),
            op_ptr<float>(op, 8), inject_q8);
    if (error != hipSuccess) return fail(YUUKA_ERR_DEVICE, "HC write/norm: %s", hip_error(error));
    return YUUKA_OK;
}

static yuuka_status dispatch_hc_up_read_mix(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    const bool norm_bf16 = (op.flags & YUUKA_OP_FLAG_HC_NORM_BF16) != 0;
    const auto error = yuuka::launch_hc_up_read_mix(op_ptr<float>(op, 3),
        op_ptr<const uint16_t>(op, 1), op_ptr<const uint16_t>(op, 0),
        op_ptr<const void>(op, 2), op_ptr<float>(op, 4), op.n[0], op.n[1], op.n[2],
        op.n[3], stream, norm_bf16, op_ptr<const float>(op, 5),
        op_ptr<const float>(op, 6), op_ptr<const float>(op, 7));
    if (error != hipSuccess) return fail(YUUKA_ERR_DEVICE, "HC up/mix: %s", hip_error(error));
    return YUUKA_OK;
}

static yuuka_status dispatch_hc_up_read_mix_q8(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    const auto error = yuuka::launch_hc_up_read_mix_q8(
        op_ptr<float>(op, 0), op_ptr<const float>(op, 1), op_ptr<const void>(op, 2),
        op_ptr<const float>(op, 3), op_ptr<const float>(op, 4),
        op_ptr<const float>(op, 5), op.n[0], op.n[1], op.n[2], op.n[3],
        op.u[0], stream);
    if (error != hipSuccess) return fail(YUUKA_ERR_DEVICE, "HC up/mix Q8: %s", hip_error(error));
    return YUUKA_OK;
}

static yuuka_status dispatch_hc_scale_silu(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_hc_scale_silu(op_ptr<float>(op, 0), op.n[0], op.f[0], stream);
                return YUUKA_OK;
}

static yuuka_status dispatch_hc_norm_quant_q8(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    const auto error = yuuka::launch_hc_norm_quant_q8(
        op_ptr<float>(op, 3), op_ptr<float>(op, 4), op_ptr<void>(op, 5),
        op_ptr<void>(op, 6), op_ptr<const float>(op, 0), op_ptr<const float>(op, 1),
        op_ptr<const void>(op, 2), op.n[0], op.n[1], op.n[2], op.f[0], stream);
    if (error != hipSuccess) return fail(YUUKA_ERR_DEVICE, "HC norm/quant Q8: %s", hip_error(error));
    return YUUKA_OK;
}

static yuuka_status dispatch_moe_reduce_hc_combine_q8(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    const auto error = yuuka::launch_moe_reduce_hc_combine_q8(
        op_ptr<float>(op, 0), op_ptr<const void>(op, 1), op_ptr<const float>(op, 2),
        op_ptr<const float>(op, 3), op_ptr<const void>(op, 4),
        op_ptr<const float>(op, 5), op_ptr<const float>(op, 6),
        op_ptr<const float>(op, 7), op_ptr<const void>(op, 8),
        op_ptr<float>(op, 9), op_ptr<float>(op, 10), op_ptr<void>(op, 11),
        op_ptr<void>(op, 12), op.n[0], op.n[1], op.n[2], op.n[3], op.f[0], stream,
        (op.flags & YUUKA_OP_FLAG_MOE_OUT_F16) != 0, op.u[0], op.u[1] == 0);
    if (error != hipSuccess) {
        return fail(YUUKA_ERR_DEVICE, "fused MoE reduce + hyper-connection: %s",
                    hip_error(error));
    }
    return YUUKA_OK;
}

static yuuka_status dispatch_hc_read_mix(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_hc_read_mix(op_ptr<float>(op, 2), op_ptr<const float>(op, 0),
                                          op_ptr<const float>(op, 1),
                                          op.n[0], op.n[1], op.n[2], stream);
                return YUUKA_OK;
}

static yuuka_status dispatch_hc_write_combine(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_hc_write_combine(op_ptr<float>(op, 0), op_ptr<const float>(op, 1),
                                               op_ptr<const float>(op, 2),
                                               op.n[0], op.n[1], op.n[2], stream);
                return YUUKA_OK;
}

static yuuka_status dispatch_gated_rmsnorm(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_gated_rmsnorm_heads_f32(
        op_ptr<float>(op, 3), op_ptr<const float>(op, 0),
        op_ptr<const float>(op, 1), op_ptr<const float>(op, 2),
        int(op.n[1]), int64_t(op.n[0]), int64_t(op.n[2]),
        op.f[0], op.u[0], stream);
    return YUUKA_OK;
}

static yuuka_status dispatch_rmsnorm_heads(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_rmsnorm_heads_f32(
        op_ptr<float>(op, 2), op_ptr<const float>(op, 0),
        op_ptr<const float>(op, 1), int(op.n[1]), int64_t(op.n[0]),
        int64_t(op.n[2]), op.f[0], stream);
    return YUUKA_OK;
}

static yuuka_status dispatch_rope(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    if (dynamic != nullptr) {
                    yuuka::launch_rope_dynamic_f32(op_ptr<float>(op, 0),
                                                   int(op.n[0]), int(op.n[1]), int(op.n[2]),
                                                   int(op.n[3]), dynamic, op.f[0], stream);
                } else {
                    yuuka::launch_rope_f32(op_ptr<float>(op, 0),
                                           int(op.n[0]), int(op.n[1]), int(op.n[2]), int(op.n[3]),
                                           int(position), op.f[0], stream);
                }
                return YUUKA_OK;
}

static yuuka_status dispatch_attention(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    if (dynamic != nullptr) {
                    return fail(YUUKA_ERR_UNSUPPORTED,
                                "legacy attention cannot capture dynamic parameters");
                }
                yuuka::launch_attention_f32(
                    op_ptr<float>(op, 3),
                    op_ptr<const float>(op, 0),
                    op_ptr<const float>(op, 1),
                    op_ptr<const float>(op, 2),
                    op_ptr<float>(op, 4),
                    int(op.n[0]), int(op.n[1]), int(op.n[2]), int(op.n[3]),
                    int(position), int(op.u[0]), op.f[0], stream);
                return YUUKA_OK;
}

static yuuka_status dispatch_conv1d(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_conv1d_f32(op_ptr<float>(op, 0),
                                         op_ptr<const float>(op, 1),
                                         op_ptr<const float>(op, 2),
                                         op_ptr<float>(op, 3),
                                         int(op.n[0]), int(op.n[1]), stream);
                return YUUKA_OK;
}

static yuuka_status dispatch_gemv_residual(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_lm_head_residual_f32out(op_ptr<float>(op, 2),
                                                      op_ptr<const float>(op, 1),
                                                      op_ptr<const void>(op, 0),
                                                      op_ptr<const float>(op, 3),
                                                      op.n[0], op.n[1], op.n[2], op.u[0],
                                                      stream);
                return YUUKA_OK;
}

static yuuka_status dispatch_gemv_pair(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_lm_head_pair_f32out(op_ptr<float>(op, 3),
                                                  op_ptr<float>(op, 4),
                                                  op_ptr<const float>(op, 2),
                                                  op_ptr<const void>(op, 0),
                                                  op_ptr<const void>(op, 1), op.n[0],
                                                  op.n[1], op.n[2], op.u[0],
                                                  int(op.u[2]), stream);
                return YUUKA_OK;
}

static yuuka_status dispatch_prefill_q8_0_pair(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_prefill_q8_0_pair(
                    op_ptr<float>(op, 3), op_ptr<float>(op, 4), op_ptr<const float>(op, 2),
                    op_ptr<const void>(op, 0), op_ptr<const void>(op, 1),
                    op.n[0], op.n[1], op.n[2], stream);
                return YUUKA_OK;
}

static yuuka_status dispatch_recurrent_token(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_recurrent_token_f32(
                    op_ptr<float>(op, 0),
                    op_ptr<const float>(op, 1),
                    op_ptr<const float>(op, 2),
                    op_ptr<const float>(op, 3),
                    op_ptr<const float>(op, 4),
                    op_ptr<const float>(op, 5),
                    op_ptr<const float>(op, 6),
                    op_ptr<const float>(op, 7),
                    op_ptr<float>(op, 8),
                    op_ptr<const float>(op, 9),
                    op_ptr<const float>(op, 10),
                    int(op.n[0]), int(op.n[1]), op.f[0], op.u[0], stream);
                return YUUKA_OK;
}

static yuuka_status dispatch_conv_l2norm(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_conv_l2norm_f32(
                    op_ptr<float>(op, 0),
                    op_ptr<const float>(op, 1),
                    op_ptr<const float>(op, 2),
                    op_ptr<float>(op, 3),
                    int(op.n[0]), int(op.n[1]), int(op.n[2]), int(op.n[3]), op.f[0],
                    op.f[1], stream);
                return YUUKA_OK;
}

static yuuka_status dispatch_gdn(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_gdn_f32(
                    op_ptr<float>(op, 0),
                    op_ptr<const float>(op, 1),
                    op_ptr<const float>(op, 2),
                    op_ptr<const float>(op, 3),
                    op_ptr<const float>(op, 4),
                    op_ptr<const float>(op, 5),
                    op_ptr<const float>(op, 6),
                    op_ptr<const float>(op, 7),
                    op_ptr<float>(op, 8),
                    int(op.n[0]), int(op.n[1]), int(op.n[2]), stream);
                return YUUKA_OK;
}

static yuuka_status dispatch_silu_mul(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_silu_mul_f32(op_ptr<float>(op, 2),
                                           op_ptr<const float>(op, 0),
                                           op_ptr<const float>(op, 1),
                                           int64_t(op.n[0]), stream);
                return YUUKA_OK;
}

static yuuka_status dispatch_add(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_add_f32_buffers(op_ptr<float>(op, 0),
                                              op_ptr<const float>(op, 1),
                                              int64_t(op.n[0]), stream);
                return YUUKA_OK;
}

static yuuka_status dispatch_copy(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_copy_f32(op_ptr<float>(op, 0),
                                       op_ptr<const float>(op, 1),
                                       int64_t(op.n[0]), stream);
                return YUUKA_OK;
}

static yuuka_status dispatch_scale(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_scale_f32(op_ptr<float>(op, 0),
                                        int64_t(op.n[0]), op.f[0], stream);
                return YUUKA_OK;
}

static yuuka_status dispatch_argmax(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_argmax_f32(op_ptr<const float>(op, 0), op_ptr<int32_t>(op, 1),
                                         op_ptr<float>(op, 2), int(op.n[0]), int(op.n[1]),
                                         stream);
                return YUUKA_OK;
}

static yuuka_status dispatch_embedding(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    if (dynamic != nullptr) {
                    yuuka::launch_embedding_dynamic_f32(op_ptr<float>(op, 1),
                                                        op_ptr<const void>(op, 0), dynamic,
                                                        op.n[1], int64_t(op.n[0]), op.u[0], stream);
                } else {
                    yuuka::launch_embedding_f32(op_ptr<float>(op, 1),
                                                op_ptr<const void>(op, 0), token, op.n[1],
                                                int64_t(op.n[0]), op.u[0], stream);
                }
                return YUUKA_OK;
}

static yuuka_status dispatch_kv_write(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    if (dynamic != nullptr) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "legacy KV write cannot capture dynamic parameters");
    }
    const uint64_t bytes = op.n[0] * sizeof(float);
    const uint64_t cache_offset = uint64_t(position) * bytes;
    hipError_t err = hipMemcpyAsync(
        static_cast<uint8_t *>(op.buf[2]->ptr) + op.off[2] + cache_offset,
        op_ptr<const void>(op, 0), bytes, hipMemcpyDeviceToDevice, stream);
    if (err != hipSuccess) {
        return fail(YUUKA_ERR_DEVICE, "kv write k: %s", hip_error(err));
    }
    err = hipMemcpyAsync(
        static_cast<uint8_t *>(op.buf[3]->ptr) + op.off[3] + cache_offset,
        op_ptr<const void>(op, 1), bytes, hipMemcpyDeviceToDevice, stream);
    if (err != hipSuccess) {
        return fail(YUUKA_ERR_DEVICE, "kv write v: %s", hip_error(err));
    }
    return YUUKA_OK;
}

static yuuka_status dispatch_kv_write_paged(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    const uint64_t rows = op.code == YUUKA_OP_KV_WRITE_PAGED ? 1 : op.n[1];
    const uint64_t capacity = op.u[1];
    if (uint64_t(position) + rows > capacity) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "paged KV write at %u with %llu rows exceeds capacity %llu",
                    position, static_cast<unsigned long long>(rows),
                    static_cast<unsigned long long>(capacity));
    }
    if (dynamic != nullptr) {
        yuuka::launch_kv_write_paged_dynamic_f32(
            op_ptr<void>(op, 2), op_ptr<void>(op, 3),
            op_ptr<const float>(op, 0), op_ptr<const float>(op, 1),
            int(rows), int(op.n[0]), op_ptr<const int32_t>(op, 4),
            dynamic, int(op.u[0]), op.u[2], stream);
    } else {
        yuuka::launch_kv_write_paged_f32(
            op_ptr<void>(op, 2), op_ptr<void>(op, 3),
            op_ptr<const float>(op, 0), op_ptr<const float>(op, 1),
            int(rows), int(op.n[0]), op_ptr<const int32_t>(op, 4),
            int(op.u[0]), int(position), op.u[2], stream);
    }
    return YUUKA_OK;
}

static yuuka_status dispatch_attention_paged(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    const uint64_t capacity = op.u[1];
    if (uint64_t(position) >= capacity) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "paged attention position %u exceeds capacity %llu",
                    position, static_cast<unsigned long long>(capacity));
    }
    if (dynamic != nullptr) {
        yuuka::launch_attention_paged_dynamic_f32(
            op_ptr<float>(op, 3), op_ptr<const float>(op, 0),
            op_ptr<const void>(op, 1), op_ptr<const void>(op, 2),
            op_ptr<float>(op, 4), op_ptr<const int32_t>(op, 5), dynamic,
            int(op.u[0]), int(op.n[0]), int(op.n[1]), int(op.n[2]),
            int(op.n[3]), int(op.n[4]), op.f[0], op.u[2],
            int(op.u[3]), stream);
    } else {
        yuuka::launch_attention_paged_f32(
            op_ptr<float>(op, 3), op_ptr<const float>(op, 0),
            op_ptr<const void>(op, 1), op_ptr<const void>(op, 2),
            op_ptr<float>(op, 4), op_ptr<const int32_t>(op, 5),
            int(op.u[0]), int(op.n[0]), int(op.n[1]), int(op.n[2]),
            int(op.n[3]), int(position), int(op.n[4]), op.f[0],
            op.u[2], int(op.u[3]), stream);
    }
    return YUUKA_OK;
}

static yuuka_status dispatch_attention_prefill_paged(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    const uint64_t rows = op.n[4];
    const uint64_t capacity = op.u[1];
    const uint64_t first = uint64_t(position) + op.n[5];
    if (first + rows > capacity) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "paged prefill attention at %llu with %llu rows exceeds capacity %llu",
                    static_cast<unsigned long long>(first),
                    static_cast<unsigned long long>(rows),
                    static_cast<unsigned long long>(capacity));
    }
    if ((op.flags & YUUKA_OP_FLAG_PREFILL_BLAS) != 0 && first + rows >= 2048) {
        const int rc = yuuka::launch_attention_prefill_paged_blas_f16(
            op_ptr<float>(op, 3), op_ptr<const float>(op, 0),
            op_ptr<const void>(op, 1), op_ptr<const void>(op, 2),
            op_ptr<const int32_t>(op, 4), int(op.u[0]), int(op.n[0]),
            int(op.n[1]), int(op.n[2]), int(rows), int(first),
            op.f[0], op_ptr<void>(op, 5), stream);
        if (rc != 0) return fail(YUUKA_ERR_DEVICE, "BLAS attention failed: %d", rc);
    } else {
        // The displacement omits leading query rows without changing
        // the parent chunk's WMMA preference.
        const bool prefer_wmma = (op.flags & YUUKA_OP_FLAG_PREFILL_ATTENTION_TILED) == 0 &&
            yuuka::attention_wmma_preferred(int(rows + op.n[5]), int(position), op.u[2]);
        const uint32_t split_flag = op.flags & YUUKA_OP_FLAG_PREFILL_SPLIT_MASK;
        const int forced_splits = split_flag == 0 ? 0 : 1 << ((split_flag >> 3) - 1);
        const hipError_t error = yuuka::launch_attention_prefill_paged_f32(
            op_ptr<float>(op, 3), op_ptr<const float>(op, 0),
            op_ptr<const void>(op, 1), op_ptr<const void>(op, 2),
            op_ptr<const int32_t>(op, 4), int(op.u[0]), int(op.n[0]),
            int(op.n[1]), int(op.n[2]), int(op.n[3]), int(rows),
            int(first), op.f[0], op.u[2], int(op.u[3]), prefer_wmma,
            op_ptr<float>(op, 6), forced_splits, stream);
        if (error != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "paged prefill attention: %s", hip_error(error));
        }
    }
    return YUUKA_OK;
}

static yuuka_status dispatch_moe_route(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    const int rows = int(op.n[0]);
    const int experts = int(op.n[1]);
    const int used = int(op.n[2]);
    const yuuka_status route_status = static_cast<yuuka_status>(
        yuuka::launch_moe_route(
            op_ptr<const float>(op, 0), rows, experts, used, rows * used,
            op_ptr<int32_t>(op, 1), op_ptr<float>(op, 2),
            op_ptr<int32_t>(op, 3), op_ptr<int32_t>(op, 4),
            op_ptr<int32_t>(op, 5), op_ptr<float>(op, 6), op_ptr<int32_t>(op, 7),
            stream, op_ptr<void>(op, 8)));
    if (route_status != YUUKA_OK) {
        return fail(route_status, "MoE route launch failed");
    }
    return YUUKA_OK;
}

static yuuka_status dispatch_moe_route_selected(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    const int experts = int(op.n[1]);
    const int used = int(op.n[2]);
    const yuuka_status route_status = static_cast<yuuka_status>(
        yuuka::launch_moe_route_selected(
            op_ptr<const float>(op, 0), experts, used,
            op_ptr<int32_t>(op, 1), op_ptr<float>(op, 2), stream));
    if (route_status != YUUKA_OK) {
        return fail(route_status, "selected MoE route launch failed");
    }
    return YUUKA_OK;
}

static yuuka_status dispatch_moe_gate_up(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    const int hidden = int(op.n[0]);
    const int ffn = int(op.n[1]);
    const int rows = int(op.n[2]);
    const int experts = int(op.n[3]);
    const int used = int(op.n[4]);
    uint64_t hidden_row_bytes = 0;
    if (!moe_row_bytes(uint64_t(hidden), op.u[0], &hidden_row_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "MoE gate/up row size overflow");
    }
    yuuka::launch_moe_gate_up_grouped(
        op_ptr<const float>(op, 0), op_ptr<const void>(op, 1),
        op_ptr<const void>(op, 2), op_ptr<const int32_t>(op, 3),
        op_ptr<const int32_t>(op, 4), op_ptr<const int32_t>(op, 5),
        op_ptr<float>(op, 6), op_ptr<float>(op, 7), rows, experts,
        used, hidden, ffn, hidden_row_bytes, op.u[0], op_ptr<const int32_t>(op, 8), stream);
    return YUUKA_OK;
}

static yuuka_status dispatch_moe_down(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    const int ffn = int(op.n[0]);
    const int hidden = int(op.n[1]);
    const int rows = int(op.n[2]);
    const int experts = int(op.n[3]);
    const int used = int(op.n[4]);
    uint64_t ffn_row_bytes = 0;
    if (!moe_row_bytes(uint64_t(ffn), op.u[0], &ffn_row_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "MoE down row size overflow");
    }
    yuuka::launch_moe_down_grouped(
        op_ptr<const float>(op, 0), op_ptr<const void>(op, 1),
        op_ptr<const int32_t>(op, 2), op_ptr<const int32_t>(op, 3),
        op_ptr<const int32_t>(op, 4), op_ptr<float>(op, 5), rows,
        experts, used, hidden, ffn, ffn_row_bytes, op.u[0], op_ptr<const int32_t>(op, 6), stream);
    return YUUKA_OK;
}

static yuuka_status dispatch_moe_gate_up_grouped_ws(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    const int hidden = int(op.n[0]);
    const int ffn = int(op.n[1]);
    const int rows = int(op.n[2]);
    const int experts = int(op.n[3]);
    const int used = int(op.n[4]);
    uint64_t hidden_row_bytes = 0;
    if (!moe_row_bytes(uint64_t(hidden), op.u[0], &hidden_row_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "MoE gate/up ws row size overflow");
    }
    yuuka::launch_moe_gate_up_grouped_ws(
        op_ptr<const float>(op, 0), op_ptr<const void>(op, 1),
        op_ptr<const void>(op, 2), op_ptr<const int32_t>(op, 3),
        op_ptr<const int32_t>(op, 4), op_ptr<const int32_t>(op, 5),
        op_ptr<float>(op, 6), op_ptr<float>(op, 7), rows, experts,
        used, hidden, ffn, hidden_row_bytes, op.u[0], op_ptr<const int32_t>(op, 8), stream);
    return YUUKA_OK;
}

static yuuka_status dispatch_moe_down_grouped_ws(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    const int ffn = int(op.n[0]);
    const int hidden = int(op.n[1]);
    const int rows = int(op.n[2]);
    const int experts = int(op.n[3]);
    const int used = int(op.n[4]);
    uint64_t ffn_row_bytes = 0;
    if (!moe_row_bytes(uint64_t(ffn), op.u[0], &ffn_row_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "MoE down ws row size overflow");
    }
    yuuka::launch_moe_down_grouped_ws(
        op_ptr<const float>(op, 0), op_ptr<const void>(op, 1),
        op_ptr<const int32_t>(op, 2), op_ptr<const int32_t>(op, 3),
        op_ptr<const int32_t>(op, 4), op_ptr<float>(op, 5), rows,
        experts, used, hidden, ffn, ffn_row_bytes, op.u[0], op_ptr<const int32_t>(op, 6), stream);
    return YUUKA_OK;
}

static yuuka_status dispatch_moe_reduce_add(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_moe_reduce_add(
        op_ptr<float>(op, 0), op_ptr<const void>(op, 1),
        op_ptr<const float>(op, 2), int(op.n[1]), int(op.n[2]),
        int(op.n[0]), op.u[0] == 1, stream,
        (op.flags & YUUKA_OP_FLAG_MOE_OUT_BF16) != 0,
        op_ptr<const float>(op, 3), op_ptr<const void>(op, 4),
        op_ptr<const float>(op, 5), op.u[1]);
    return YUUKA_OK;
}

static yuuka_status dispatch_moe_gate_up_selected(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    const int hidden = int(op.n[0]);
    const int ffn = int(op.n[1]);
    const int rows = int(op.n[2]);
    const int used = int(op.n[3]);
    uint64_t hidden_row_bytes = 0;
    if (!moe_row_bytes(uint64_t(hidden), op.u[0], &hidden_row_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "MoE selected gate/up row size overflow");
    }
    yuuka::launch_moe_gate_up_selected(
        op_ptr<const float>(op, 0), op_ptr<const int32_t>(op, 1),
        op_ptr<const void>(op, 2), op_ptr<const void>(op, 3),
        op_ptr<float>(op, 4), rows, used, hidden, ffn, hidden_row_bytes,
        op.u[0], (op.flags & YUUKA_OP_FLAG_MOE_SELECTED_FP32) != 0, stream);
    return YUUKA_OK;
}

static yuuka_status dispatch_moe_down_selected(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    const int ffn = int(op.n[0]);
    const int hidden = int(op.n[1]);
    const int rows = int(op.n[2]);
    const int used = int(op.n[3]);
    uint64_t ffn_row_bytes = 0;
    if (!moe_row_bytes(uint64_t(ffn), op.u[0], &ffn_row_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "MoE selected down row size overflow");
    }
    yuuka::launch_moe_down_selected(
        op_ptr<const float>(op, 0), op_ptr<const int32_t>(op, 1),
        op_ptr<const void>(op, 2), op_ptr<float>(op, 3), rows, used,
        hidden, ffn, ffn_row_bytes, op.u[0],
        (op.flags & YUUKA_OP_FLAG_MOE_SELECTED_FP32) != 0, stream);
    return YUUKA_OK;
}

static yuuka_status dispatch_moe_shared_add(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka::launch_moe_shared_add(
        op_ptr<float>(op, 0), op_ptr<const float>(op, 1),
        op_ptr<const void>(op, 2), op_ptr<const float>(op, 3),
        int(op.n[1]), int(op.n[0]), op.u[0], stream);
    return YUUKA_OK;
}

static yuuka_status dispatch_moe_gate_up_q8(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    const int hidden = int(op.n[0]);
    const int ffn = int(op.n[1]);
    const int rows = int(op.n[2]);
    const int experts = int(op.n[3]);
    const int used = int(op.n[4]);
    uint64_t hidden_row_bytes = 0;
    if (!moe_row_bytes(uint64_t(hidden), op.u[0], &hidden_row_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "Q8 MoE gate/up row size overflow");
    }
    yuuka::launch_moe_gate_up_grouped_q8(
        op_ptr<const int8_t>(op, 0),
        reinterpret_cast<const float2 *>(op_ptr<const void>(op, 1)),
        op_ptr<const void>(op, 2), op_ptr<const void>(op, 3),
        op_ptr<const int32_t>(op, 4), op_ptr<const int32_t>(op, 5),
        op_ptr<const int32_t>(op, 6), op_ptr<float>(op, 7),
        op_ptr<float>(op, 8), rows, experts, used, hidden, ffn,
        hidden_row_bytes, op.u[0], op_ptr<const int32_t>(op, 9), stream);
    return YUUKA_OK;
}

static yuuka_status dispatch_moe_down_q8(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    const int ffn = int(op.n[0]);
    const int hidden = int(op.n[1]);
    const int rows = int(op.n[2]);
    const int experts = int(op.n[3]);
    const int used = int(op.n[4]);
    uint64_t ffn_row_bytes = 0;
    if (!moe_row_bytes(uint64_t(ffn), op.u[0], &ffn_row_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "Q8 MoE down row size overflow");
    }
    yuuka::launch_moe_down_grouped_q8(
        op_ptr<const int8_t>(op, 0),
        reinterpret_cast<const float2 *>(op_ptr<const void>(op, 1)),
        op_ptr<const void>(op, 2), op_ptr<const int32_t>(op, 3),
        op_ptr<const int32_t>(op, 4), op_ptr<const int32_t>(op, 5),
        op_ptr<float>(op, 6), rows, experts, used, hidden, ffn,
        ffn_row_bytes, op.u[0], op_ptr<const int32_t>(op, 7), stream);
    return YUUKA_OK;
}

static yuuka_status dispatch_moe_gate_up_mmq(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    const int hidden = int(op.n[0]);
    const int ffn = int(op.n[1]);
    const int rows = int(op.n[2]);
    const int experts = int(op.n[3]);
    const int used = int(op.n[4]);
    const int tile_j = int(op.n[5]);
    uint64_t hidden_row_bytes = 0;
    if (!moe_row_bytes(uint64_t(hidden), op.u[0], &hidden_row_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "MMQ MoE gate/up row size overflow");
    }
    if (op.u[1] == YUUKA_MOE_GATE_UP_MMQ_SWIGLU_Q8) {
        const int status = yuuka::launch_moe_gate_up_swiglu_q8_mmq(
            op_ptr<const int8_t>(op, 0), op_ptr<const float2>(op, 1),
            op_ptr<const void>(op, 2), op_ptr<const void>(op, 3),
            op_ptr<const int32_t>(op, 4), op_ptr<const int32_t>(op, 5),
            op_ptr<const int32_t>(op, 6), op_ptr<int8_t>(op, 7),
            op_ptr<float2>(op, 8), rows, experts, used, hidden, ffn,
            hidden_row_bytes, op.u[0], tile_j, op_ptr<const int32_t>(op, 9),
            stream, op_ptr<const void>(op, 10), op.flags);
        if (status != YUUKA_OK) {
            return fail(static_cast<yuuka_status>(status), "fused MMQ MoE gate/up launch");
        }
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "fused MMQ MoE gate/up launch: %s", hip_error(err));
        }
        return YUUKA_OK;
    }
    const int status = yuuka::launch_moe_gate_up_mmq(
        op_ptr<const int8_t>(op, 0),
        reinterpret_cast<const float2 *>(op_ptr<const void>(op, 1)),
        op_ptr<const void>(op, 2), op_ptr<const void>(op, 3),
        op_ptr<const int32_t>(op, 4), op_ptr<const int32_t>(op, 5),
        op_ptr<const int32_t>(op, 6), op_ptr<float>(op, 7),
        op_ptr<float>(op, 8), rows, experts, used, hidden, ffn,
        hidden_row_bytes, op.u[0], tile_j, op_ptr<const int32_t>(op, 9),
        stream, op_ptr<const void>(op, 10), op.flags);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return fail(YUUKA_ERR_DEVICE, "MMQ MoE gate/up launch: %s", hip_error(err));
    }
    if (status != YUUKA_OK) {
        return fail(static_cast<yuuka_status>(status), "MMQ MoE gate/up launch");
    }
    return YUUKA_OK;
}

static yuuka_status dispatch_moe_down_mmq(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    const int ffn = int(op.n[0]);
    const int hidden = int(op.n[1]);
    const int rows = int(op.n[2]);
    const int experts = int(op.n[3]);
    const int used = int(op.n[4]);
    const int tile_j = int(op.n[5]);
    uint64_t ffn_row_bytes = 0;
    if (!moe_row_bytes(uint64_t(ffn), op.u[0], &ffn_row_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "MMQ MoE down row size overflow");
    }
    const int status = yuuka::launch_moe_down_mmq(
        op_ptr<const int8_t>(op, 0),
        reinterpret_cast<const float2 *>(op_ptr<const void>(op, 1)),
        op_ptr<const void>(op, 2), op_ptr<const int32_t>(op, 3),
        op_ptr<const int32_t>(op, 4), op_ptr<const int32_t>(op, 5),
        op_ptr<void>(op, 6), rows, experts, used, hidden, ffn,
        ffn_row_bytes, op.u[0], tile_j, op_ptr<const int32_t>(op, 7),
        stream, op_ptr<const void>(op, 8), op.flags);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return fail(YUUKA_ERR_DEVICE, "MMQ MoE down launch: %s", hip_error(err));
    }
    if (status != YUUKA_OK) {
        return fail(static_cast<yuuka_status>(status), "MMQ MoE down launch");
    }
    return YUUKA_OK;
}

static yuuka_status dispatch_moe_gate_up_f16(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    const int hidden = int(op.n[0]);
    const int ffn = int(op.n[1]);
    const int rows = int(op.n[2]);
    const int experts = int(op.n[3]);
    const int used = int(op.n[4]);
    uint64_t hidden_row_bytes = 0;
    if (!moe_row_bytes(uint64_t(hidden), op.u[0], &hidden_row_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "F16 MoE gate/up row size overflow");
    }
    const int status = yuuka::launch_moe_gate_up_f16(
        op_ptr<const uint16_t>(op, 0), op_ptr<const void>(op, 1),
        op_ptr<const void>(op, 2), op_ptr<const int32_t>(op, 3),
        op_ptr<const int32_t>(op, 4), op_ptr<uint16_t>(op, 5), rows,
        experts, used, hidden, ffn, hidden_row_bytes, op.u[0],
        op_ptr<const int32_t>(op, 6), stream, op.flags);
    if (status != YUUKA_OK) {
        return fail(static_cast<yuuka_status>(status), "F16 MoE gate/up launch");
    }
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return fail(YUUKA_ERR_DEVICE, "F16 MoE gate/up launch: %s", hip_error(err));
    }
    return YUUKA_OK;
}

static yuuka_status dispatch_moe_down_f16(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    const int ffn = int(op.n[0]);
    const int hidden = int(op.n[1]);
    const int rows = int(op.n[2]);
    const int experts = int(op.n[3]);
    const int used = int(op.n[4]);
    uint64_t ffn_row_bytes = 0;
    if (!moe_row_bytes(uint64_t(ffn), op.u[0], &ffn_row_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "F16 MoE down row size overflow");
    }
    const int status = yuuka::launch_moe_down_f16(
        op_ptr<const uint16_t>(op, 0), op_ptr<const void>(op, 1),
        op_ptr<const int32_t>(op, 2), op_ptr<const int32_t>(op, 3),
        op_ptr<const int32_t>(op, 4), op_ptr<void>(op, 5), rows,
        experts, used, hidden, ffn, ffn_row_bytes, op.u[0],
        op_ptr<const int32_t>(op, 6), stream, op.flags);
    if (status != YUUKA_OK) {
        return fail(static_cast<yuuka_status>(status), "F16 MoE down launch");
    }
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return fail(YUUKA_ERR_DEVICE, "F16 MoE down launch: %s", hip_error(err));
    }
    return YUUKA_OK;
}

static yuuka_status validate_gemv(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_gemv_plan_op(*op, false);
                    return status;
}

static yuuka_status validate_gemv_batch(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_gemv_plan_op(*op, true);
                    return status;
}

static yuuka_status validate_gemm(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    if (op->u[1] == YUUKA_GEMM_PATH_BF16_HC_PACKED &&
                        (!gfx1151 || !yuuka::has_packed_hc_down_bf16())) {
                        return fail(YUUKA_ERR_UNSUPPORTED, "packed HC BF16 GEMM requires a native gfx1151 build and device");
                    }
                    status = validate_gemm_plan_op(*op);
                    return status;
}

static yuuka_status validate_gemm_swiglu(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_gemm_swiglu_plan_op(*op);
                    return status;
}

static yuuka_status validate_rmsnorm_batch(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_batch_norm_plan_op(*op);
                    return status;
}

static yuuka_status validate_rmsnorm_heads_batch(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_batch_heads_plan_op(*op);
                    return status;
}

static yuuka_status validate_rope_batch(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_rope_batch_plan_op(*op);
                    return status;
}

static yuuka_status validate_kv_write_batch(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_kv_write_batch_plan_op(*op);
                    return status;
}

static yuuka_status validate_attention_prefill(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_attention_prefill_plan_op(*op);
                    return status;
}

static yuuka_status validate_recurrent_chunk(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_recurrent_chunk_plan_op(*op);
                    return status;
}

static yuuka_status validate_embedding(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_embedding_plan_op(*op);
                    return status;
}

static yuuka_status validate_embedding_batch(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_embedding_batch_plan_op(*op);
                    return status;
}

static yuuka_status validate_cast_f16(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_cast_plan_op(*op);
                    return status;
}

static yuuka_status validate_cast_bf16(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_cast_plan_op(*op);
                    if (status == YUUKA_OK) {
                        status = validate_plan_spans(*op, {{op->n[0] * 4, 4}, {op->n[0] * 2, 2, true}});
                    }
                    return status;
}

static yuuka_status validate_dequant_f16(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_dequant_plan_op(*op);
                    return status;
}

static yuuka_status validate_quant_q8_1(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_quantize_plan_op(*op);
                    return status;
}

static yuuka_status validate_silu_mul_quant_q8_1(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_silu_mul_quantize_plan_op(*op);
                    return status;
}

static yuuka_status validate_lm_head(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_lm_head_plan_op(*op);
                    return status;
}

static yuuka_status validate_lm_head_ws(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_lm_head_ws_plan_op(*op);
                    return status;
}

static yuuka_status validate_gemv_q8_1(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_gemv_i8_plan_op(*op);
                    return status;
}

static yuuka_status validate_recurrent_token(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_recurrent_token_plan_op(*op);
                    return status;
}

static yuuka_status validate_conv_l2norm(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_conv_l2norm_plan_op(*op);
                    return status;
}

static yuuka_status validate_gemv_residual(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_gemv_residual_plan_op(*op);
                    return status;
}

static yuuka_status validate_gemv_pair(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_gemv_pair_plan_op(*op);
                    return status;
}

static yuuka_status validate_prefill_q8_0_pair(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    if (!gfx1151) {
                        return fail(YUUKA_ERR_UNSUPPORTED, "prefill Q8_0 pair requires gfx1151");
                    }
                    status = validate_prefill_q8_0_pair(*op);
                    return status;
}

static yuuka_status validate_kv_write_paged(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_kv_write_paged_plan_op(*op, false);
                    return status;
}

static yuuka_status validate_kv_write_batch_paged(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_kv_write_paged_plan_op(*op, true);
                    return status;
}

static yuuka_status validate_attention_paged(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_attention_paged_plan_op(*op);
                    return status;
}

static yuuka_status validate_attention_prefill_paged(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_attention_prefill_paged_plan_op(*op);
                    return status;
}

static yuuka_status validate_moe_route(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_moe_route_plan_op(*op);
                    return status;
}

static yuuka_status validate_moe_route_selected(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_moe_route_selected_plan_op(*op);
                    return status;
}

static yuuka_status validate_moe_gate_up(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_moe_gate_up_plan_op(*op);
                    return status;
}

static yuuka_status validate_moe_down(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_moe_down_plan_op(*op);
                    return status;
}

static yuuka_status validate_moe_gate_up_grouped_ws(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_moe_gate_up_plan_op(*op);
                    return status;
}

static yuuka_status validate_moe_down_grouped_ws(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_moe_down_plan_op(*op);
                    return status;
}

static yuuka_status validate_moe_reduce_add(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_moe_reduce_plan_op(*op);
                    return status;
}

static yuuka_status validate_moe_gate_up_selected(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_moe_gate_up_selected_plan_op(*op);
                    return status;
}

static yuuka_status validate_moe_down_selected(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_moe_down_selected_plan_op(*op);
                    return status;
}

static yuuka_status validate_moe_shared_add(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_moe_shared_add_plan_op(*op);
                    return status;
}

static yuuka_status validate_moe_gate_up_q8(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_moe_gate_up_q8_plan_op(*op);
                    return status;
}

static yuuka_status validate_moe_down_q8(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_moe_down_q8_plan_op(*op);
                    return status;
}

static yuuka_status validate_moe_gate_up_mmq(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_moe_gate_up_mmq_plan_op(*op);
                    return status;
}

static yuuka_status validate_moe_down_mmq(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_moe_down_mmq_plan_op(*op);
                    return status;
}

static yuuka_status validate_moe_gate_up_f16(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_moe_gate_up_f16_plan_op(*op);
                    return status;
}

static yuuka_status validate_moe_down_f16(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_moe_down_f16_plan_op(*op);
                    return status;
}

static yuuka_status validate_rmsnorm(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_rmsnorm_plan_op(*op);
                    return status;
}

static yuuka_status validate_l2norm(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_l2norm_plan_op(*op);
                    return status;
}

static yuuka_status validate_ple_dequant(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_ple_plan_op(*op);
                    return status;
}

static yuuka_status validate_qsa_indexer_write(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_qsa_plan_op(*op);
                    return status;
}

static yuuka_status validate_hc_replicate(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_hc_plan_op(*op);
                    return status;
}

static yuuka_status validate_moe_reduce_hc_combine_q8(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_hc_plan_op(*op);
                    return status;
}

static yuuka_status validate_gated_rmsnorm(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_gated_rmsnorm_plan_op(*op);
                    return status;
}

static yuuka_status validate_rmsnorm_heads(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_rmsnorm_heads_plan_op(*op);
                    return status;
}

static yuuka_status validate_rope(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_rope_plan_op(*op);
                    return status;
}

static yuuka_status validate_attention(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_attention_plan_op(*op);
                    return status;
}

static yuuka_status validate_conv1d(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_conv1d_plan_op(*op);
                    return status;
}

static yuuka_status validate_gdn(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_gdn_plan_op(*op);
                    return status;
}

static yuuka_status validate_silu_mul(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_elementwise_plan_op(*op, 3);
                    return status;
}

static yuuka_status validate_add(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_elementwise_plan_op(*op, 2);
                    return status;
}

static yuuka_status validate_scale(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_elementwise_plan_op(*op, 1);
                    return status;
}

static yuuka_status validate_argmax(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_argmax_plan_op(*op);
                    return status;
}

static yuuka_status validate_kv_write(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_kv_write_plan_op(*op);
                    return status;
}

static const OpDesc kOpDesc[YUUKA_OP_MOE_REDUCE_HC_COMBINE_Q8 + 1] = {
    {nullptr, nullptr, CapturePolicy::Replay},
    {validate_gemv, dispatch_gemv, CapturePolicy::Replay}, // 1 GEMV
    {validate_rmsnorm, dispatch_rmsnorm, CapturePolicy::Replay}, // 2 RMSNORM
    {validate_l2norm, dispatch_l2norm, CapturePolicy::Replay}, // 3 L2NORM
    {validate_gated_rmsnorm, dispatch_gated_rmsnorm, CapturePolicy::Replay}, // 4 GATED_RMSNORM
    {validate_rope, dispatch_rope, CapturePolicy::Replay}, // 5 ROPE
    {validate_attention, dispatch_attention, CapturePolicy::Never}, // 6 ATTENTION
    {validate_conv1d, dispatch_conv1d, CapturePolicy::Replay}, // 7 CONV1D
    {validate_gdn, dispatch_gdn, CapturePolicy::Replay}, // 8 GDN
    {validate_silu_mul, dispatch_silu_mul, CapturePolicy::Replay}, // 9 SILU_MUL
    {validate_add, dispatch_add, CapturePolicy::Replay}, // 10 ADD
    {validate_add, dispatch_copy, CapturePolicy::Replay}, // 11 COPY
    {validate_scale, dispatch_scale, CapturePolicy::Replay}, // 12 SCALE
    {validate_embedding, dispatch_embedding, CapturePolicy::Replay}, // 13 EMBEDDING
    {validate_kv_write, dispatch_kv_write, CapturePolicy::Never}, // 14 KV_WRITE
    {validate_rmsnorm_heads, dispatch_rmsnorm_heads, CapturePolicy::Replay}, // 15 RMSNORM_HEADS
    {validate_gemm, dispatch_gemm, CapturePolicy::Replay}, // 16 GEMM
    {validate_gemv_batch, dispatch_gemv_batch, CapturePolicy::Replay}, // 17 GEMV_BATCH
    {validate_rmsnorm_batch, dispatch_rmsnorm_batch, CapturePolicy::Replay}, // 18 RMSNORM_BATCH
    {validate_rmsnorm_heads_batch, dispatch_rmsnorm_heads_batch, CapturePolicy::Replay}, // 19 RMSNORM_HEADS_BATCH
    {validate_rope_batch, dispatch_rope_batch, CapturePolicy::Never}, // 20 ROPE_BATCH
    {validate_kv_write_batch, dispatch_kv_write_batch, CapturePolicy::Never}, // 21 KV_WRITE_BATCH
    {validate_attention_prefill, dispatch_attention_prefill, CapturePolicy::Never}, // 22 ATTENTION_PREFILL
    {validate_recurrent_chunk, dispatch_recurrent_chunk, CapturePolicy::Replay}, // 23 RECURRENT_CHUNK
    {validate_embedding_batch, dispatch_embedding_batch, CapturePolicy::Replay}, // 24 EMBEDDING_BATCH
    {validate_cast_f16, dispatch_cast_f16, CapturePolicy::Replay}, // 25 CAST_F16
    {validate_kv_write_paged, dispatch_kv_write_paged, CapturePolicy::Replay}, // 26 KV_WRITE_PAGED
    {validate_attention_paged, dispatch_attention_paged, CapturePolicy::Replay}, // 27 ATTENTION_PAGED
    {validate_kv_write_batch_paged, dispatch_kv_write_paged, CapturePolicy::Replay}, // 28 KV_WRITE_BATCH_PAGED
    {validate_attention_prefill_paged, dispatch_attention_prefill_paged, CapturePolicy::Never}, // 29 ATTENTION_PREFILL_PAGED
    {validate_moe_route, dispatch_moe_route, CapturePolicy::Replay}, // 30 MOE_ROUTE
    {validate_moe_gate_up, dispatch_moe_gate_up, CapturePolicy::Replay}, // 31 MOE_GATE_UP
    {validate_moe_down, dispatch_moe_down, CapturePolicy::Replay}, // 32 MOE_DOWN
    {validate_moe_reduce_add, dispatch_moe_reduce_add, CapturePolicy::Replay}, // 33 MOE_REDUCE_ADD
    {validate_gemm_swiglu, dispatch_gemm_swiglu, CapturePolicy::Replay}, // 34 GEMM_SWIGLU
    {validate_dequant_f16, dispatch_dequant_f16, CapturePolicy::Replay}, // 35 DEQUANT_F16
    {validate_quant_q8_1, dispatch_quant_q8_1, CapturePolicy::Replay}, // 36 QUANT_Q8_1
    {validate_lm_head, dispatch_lm_head, CapturePolicy::Replay}, // 37 LM_HEAD
    {validate_gemv_q8_1, dispatch_gemv_q8_1, CapturePolicy::Replay}, // 38 GEMV_Q8_1
    {validate_recurrent_token, dispatch_recurrent_token, CapturePolicy::Replay}, // 39 RECURRENT_TOKEN
    {validate_conv_l2norm, dispatch_conv_l2norm, CapturePolicy::Replay}, // 40 CONV_L2NORM
    {validate_gemv_residual, dispatch_gemv_residual, CapturePolicy::Replay}, // 41 GEMV_RESIDUAL
    {validate_gemv_pair, dispatch_gemv_pair, CapturePolicy::Replay}, // 42 GEMV_PAIR
    {validate_silu_mul_quant_q8_1, dispatch_silu_mul_quant_q8_1, CapturePolicy::Replay}, // 43 SILU_MUL_QUANT_Q8_1
    {validate_moe_gate_up_selected, dispatch_moe_gate_up_selected, CapturePolicy::Replay}, // 44 MOE_GATE_UP_SELECTED
    {validate_moe_down_selected, dispatch_moe_down_selected, CapturePolicy::Replay}, // 45 MOE_DOWN_SELECTED
    {validate_moe_shared_add, dispatch_moe_shared_add, CapturePolicy::Replay}, // 46 MOE_SHARED_ADD
    {validate_moe_gate_up_q8, dispatch_moe_gate_up_q8, CapturePolicy::Replay}, // 47 MOE_GATE_UP_Q8
    {validate_moe_down_q8, dispatch_moe_down_q8, CapturePolicy::Replay}, // 48 MOE_DOWN_Q8
    {validate_moe_gate_up_mmq, dispatch_moe_gate_up_mmq, CapturePolicy::Replay}, // 49 MOE_GATE_UP_MMQ
    {validate_moe_down_mmq, dispatch_moe_down_mmq, CapturePolicy::Replay}, // 50 MOE_DOWN_MMQ
    {validate_moe_route_selected, dispatch_moe_route_selected, CapturePolicy::Replay}, // 51 MOE_ROUTE_SELECTED
    {validate_prefill_q8_0_pair, dispatch_prefill_q8_0_pair, CapturePolicy::Replay}, // 52 PREFILL_Q8_0_PAIR
    {validate_hc_replicate, dispatch_hc_replicate, CapturePolicy::Replay}, // 53 HC_REPLICATE
    {validate_hc_replicate, dispatch_hc_norm, CapturePolicy::Replay}, // 54 HC_NORM
    {validate_hc_replicate, dispatch_hc_scale_silu, CapturePolicy::Replay}, // 55 HC_SCALE_SILU
    {validate_hc_replicate, dispatch_hc_read_mix, CapturePolicy::Replay}, // 56 HC_READ_MIX
    {validate_hc_replicate, dispatch_hc_write_combine, CapturePolicy::Replay}, // 57 HC_WRITE_COMBINE
    {validate_ple_dequant, dispatch_ple_dequant, CapturePolicy::Replay}, // 58 PLE_DEQUANT
    {validate_ple_dequant, dispatch_ple_gate_mul, CapturePolicy::Replay}, // 59 PLE_GATE_MUL
    {validate_ple_dequant, dispatch_ple_conv_add, CapturePolicy::Replay}, // 60 PLE_CONV_ADD
    {validate_qsa_indexer_write, dispatch_qsa_indexer_write, CapturePolicy::QSARow1}, // 61 QSA_INDEXER_WRITE
    {validate_qsa_indexer_write, dispatch_qsa_indexer_write, CapturePolicy::QSARow1}, // 62 QSA_SELECT
    {validate_qsa_indexer_write, dispatch_qsa_indexer_write, CapturePolicy::QSARow1}, // 63 QSA_ATTENTION
    {validate_cast_bf16, dispatch_cast_bf16, CapturePolicy::Replay}, // 64 CAST_BF16
    {validate_hc_replicate, dispatch_hc_write_norm, CapturePolicy::Replay}, // 65 HC_WRITE_NORM
    {validate_hc_replicate, dispatch_hc_up_read_mix, CapturePolicy::Replay}, // 66 HC_UP_READ_MIX
    {validate_lm_head_ws, dispatch_lm_head_ws, CapturePolicy::Replay}, // 67 LM_HEAD_WS
    {validate_moe_gate_up_grouped_ws, dispatch_moe_gate_up_grouped_ws, CapturePolicy::Replay}, // 68 MOE_GATE_UP_GROUPED_WS
    {validate_moe_down_grouped_ws, dispatch_moe_down_grouped_ws, CapturePolicy::Replay}, // 69 MOE_DOWN_GROUPED_WS
    {validate_argmax, dispatch_argmax, CapturePolicy::Replay}, // 70 ARGMAX
    {validate_moe_gate_up_f16, dispatch_moe_gate_up_f16, CapturePolicy::Replay}, // 71 MOE_GATE_UP_F16
    {validate_moe_down_f16, dispatch_moe_down_f16, CapturePolicy::Replay}, // 72 MOE_DOWN_F16
    {validate_hc_replicate, dispatch_hc_up_read_mix_q8, CapturePolicy::Replay}, // 73 HC_UP_READ_MIX_Q8
    {validate_hc_replicate, dispatch_hc_norm_quant_q8, CapturePolicy::Replay}, // 74 HC_NORM_QUANT_Q8
    {validate_moe_reduce_hc_combine_q8, dispatch_moe_reduce_hc_combine_q8, CapturePolicy::Replay}, // 75 MOE_REDUCE_HC_COMBINE_Q8
};
static_assert(sizeof(kOpDesc) / sizeof(kOpDesc[0]) == YUUKA_OP_MOE_REDUCE_HC_COMBINE_Q8 + 1,
              "descriptor table must cover every opcode");

// op_is_graph_capturable consults the per-opcode capture policy. Ops whose
// kernel reads the position from device parameters can be replayed; the rest
// either never capture or, for QSA, capture only the single-row kernel.
bool op_is_graph_capturable(const yuuka_op & op) {
    if (op.code < YUUKA_OP_GEMV || op.code > YUUKA_OP_MOE_REDUCE_HC_COMBINE_Q8) {
        return false;
    }
    switch (kOpDesc[op.code].capture) {
        case CapturePolicy::Never:
            return false;
        case CapturePolicy::QSARow1:
            return qsa_dimensions(op).rows == 1;
        default:
            return true;
    }
}

yuuka_status execute_op(yuuka_op const & op, int32_t token, uint32_t position,
                        yuuka_stream * owner, const int32_t * dynamic = nullptr) {
    if (op.code < YUUKA_OP_GEMV || op.code > YUUKA_OP_MOE_REDUCE_HC_COMBINE_Q8) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unknown plan op %u", op.code);
    }
    const OpDesc & desc = kOpDesc[op.code];
    if (desc.dispatch == nullptr) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unknown plan op %u", op.code);
    }
    const OpContext ctx{token, position, owner, dynamic};
    return desc.dispatch(op, ctx);
}
} // namespace

extern "C" {

YUUKA_API uint32_t yuuka_abi_version(void) {
    return YUUKA_HIP_ABI_VERSION;
}

YUUKA_API const char * yuuka_last_error(void) {
    return g_last_error.c_str();
}

YUUKA_API yuuka_status yuuka_device_open(int32_t index, yuuka_device ** out) {
    return guard([&]() -> yuuka_status {
        if (out == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "device output handle is null");
        }
        *out = nullptr;
        int count = 0;
        hipError_t err = hipGetDeviceCount(&count);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "hipGetDeviceCount: %s", hip_error(err));
        }
        if (index < 0 || index >= count) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "device index %d out of range (count=%d)", index, count);
        }
        auto * dev = new yuuka_device{};
        err = hipGetDeviceProperties(&dev->prop, index);
        if (err != hipSuccess) {
            delete dev;
            return fail(YUUKA_ERR_DEVICE, "hipGetDeviceProperties(%d): %s",
                        index, hip_error(err));
        }
        dev->index = index;
        *out = dev;
        return YUUKA_OK;
    });
}

YUUKA_API void yuuka_device_close(yuuka_device * dev) {
    delete dev;
}

YUUKA_API yuuka_status yuuka_device_info_get(const yuuka_device * dev,
                                             yuuka_device_info * info) {
    return guard([&]() -> yuuka_status {
        if (dev == nullptr || info == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "device or info is null");
        }
        std::memset(info, 0, sizeof(*info));
        std::snprintf(info->name, sizeof(info->name), "%s", dev->prop.name);
        std::snprintf(info->gcn_arch, sizeof(info->gcn_arch), "%s", dev->prop.gcnArchName);
        int version = 0;
        if (hipRuntimeGetVersion(&version) == hipSuccess) {
            std::snprintf(info->hip_version, sizeof(info->hip_version), "%d.%d",
                          version / 10000000, (version / 100000) % 100);
        }
        info->total_memory = dev->prop.totalGlobalMem;
        info->compute_units = dev->prop.multiProcessorCount;
        info->clock_mhz = dev->prop.clockRate / 1000;
        info->pci_domain = dev->prop.pciDomainID;
        info->pci_bus = dev->prop.pciBusID;
        info->pci_device = dev->prop.pciDeviceID;
        info->packed_hc_down_bf16 =
            is_gfx1151(dev->prop.gcnArchName) && yuuka::has_packed_hc_down_bf16();
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_buffer_alloc(yuuka_device * dev, uint64_t bytes,
                                          yuuka_buffer ** out) {
    return guard([&]() -> yuuka_status {
        if (dev == nullptr || out == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "device or buffer handle is null");
        }
        *out = nullptr;
        if (bytes == 0) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "cannot allocate a zero-byte buffer");
        }
        hipError_t err = hipSetDevice(dev->index);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "hipSetDevice(%d): %s", dev->index, hip_error(err));
        }
        void * ptr = nullptr;
        err = hipMalloc(&ptr, bytes);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_ALLOCATION, "hipMalloc(%llu): %s",
                        static_cast<unsigned long long>(bytes), hip_error(err));
        }
        *out = new yuuka_buffer{ptr, bytes};
        return YUUKA_OK;
    });
}

YUUKA_API void yuuka_buffer_free(yuuka_buffer * buf) {
    if (buf == nullptr) {
        return;
    }
    if (buf->ptr != nullptr) {
        hipError_t err = hipFree(buf->ptr);
        if (err != hipSuccess) {
            g_last_error = std::string("hipFree: ") + hip_error(err);
        }
    }
    delete buf;
}

YUUKA_API uint64_t yuuka_buffer_size(const yuuka_buffer * buf) {
    return buf == nullptr ? 0 : buf->bytes;
}

YUUKA_API void * yuuka_buffer_ptr(const yuuka_buffer * buf) {
    return buf == nullptr ? nullptr : buf->ptr;
}

YUUKA_API yuuka_status yuuka_stream_create(yuuka_device * dev, yuuka_stream ** out) {
    return guard([&]() -> yuuka_status {
        if (dev == nullptr || out == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "device or stream handle is null");
        }
        *out = nullptr;
        hipError_t err = hipSetDevice(dev->index);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "hipSetDevice(%d): %s", dev->index, hip_error(err));
        }
        hipStream_t stream = nullptr;
        err = hipStreamCreateWithFlags(&stream, hipStreamNonBlocking);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "hipStreamCreateWithFlags: %s", hip_error(err));
        }
        int32_t * dynamic_staging = nullptr;
        err = hipHostMalloc(reinterpret_cast<void **>(&dynamic_staging),
                            2 * sizeof(int32_t), hipHostMallocPortable);
        if (err != hipSuccess) {
            (void)hipStreamDestroy(stream);
            return fail(YUUKA_ERR_ALLOCATION, "hipHostMalloc dynamic staging: %s",
                        hip_error(err));
        }
        *out = new yuuka_stream{stream, dynamic_staging};
        return YUUKA_OK;
    });
}

YUUKA_API void yuuka_stream_destroy(yuuka_stream * stream) {
    if (stream == nullptr) {
        return;
    }
    if (stream->bf16_blas != nullptr) {
        const hipError_t err = hipStreamSynchronize(stream->stream);
        const int status = yuuka::destroy_gemm_blas_handle(stream->bf16_blas);
        if (err != hipSuccess) {
            g_last_error = std::string("BF16 rocBLAS stream synchronize: ") + hip_error(err);
        } else if (status != 0) {
            g_last_error = "BF16 rocBLAS handle destruction failed with status " + std::to_string(status);
        }
    }
    if (stream->stream != nullptr) {
        hipError_t err = hipStreamDestroy(stream->stream);
        if (err != hipSuccess) {
            g_last_error = std::string("hipStreamDestroy: ") + hip_error(err);
        }
    }
    if (stream->dynamic_staging != nullptr) {
        hipError_t err = hipHostFree(stream->dynamic_staging);
        if (err != hipSuccess) {
            g_last_error = std::string("hipHostFree: ") + hip_error(err);
        }
    }
    delete stream;
}

YUUKA_API yuuka_status yuuka_stream_synchronize(yuuka_stream * stream) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "stream is null");
        }
        hipError_t err = hipStreamSynchronize(stream->stream);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "hipStreamSynchronize: %s", hip_error(err));
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_event_create(yuuka_device * dev, yuuka_event ** out) {
    return guard([&]() -> yuuka_status {
        if (dev == nullptr || out == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "device or event handle is null");
        }
        *out = nullptr;
        hipError_t err = hipSetDevice(dev->index);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "hipSetDevice(%d): %s", dev->index, hip_error(err));
        }
        hipEvent_t event = nullptr;
        err = hipEventCreateWithFlags(&event, hipEventDisableTiming);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "hipEventCreateWithFlags: %s", hip_error(err));
        }
        *out = new yuuka_event{event};
        return YUUKA_OK;
    });
}

YUUKA_API void yuuka_event_destroy(yuuka_event * event) {
    if (event == nullptr) {
        return;
    }
    if (event->event != nullptr) {
        hipError_t err = hipEventDestroy(event->event);
        if (err != hipSuccess) {
            g_last_error = std::string("hipEventDestroy: ") + hip_error(err);
        }
    }
    delete event;
}

YUUKA_API yuuka_status yuuka_event_wait(yuuka_event * event) {
    return guard([&]() -> yuuka_status {
        if (event == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "event is null");
        }
        hipError_t err = hipEventSynchronize(event->event);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "hipEventSynchronize: %s", hip_error(err));
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_memcpy_h2d(yuuka_buffer * dst, const void * src,
                                        uint64_t bytes) {
    return guard([&]() -> yuuka_status {
        if (dst == nullptr || src == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "destination or source is null");
        }
        if (bytes > dst->bytes) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "host-to-device copy of %llu bytes exceeds buffer of %llu bytes",
                        static_cast<unsigned long long>(bytes),
                        static_cast<unsigned long long>(dst->bytes));
        }
        hipError_t err = hipMemcpy(dst->ptr, src, bytes, hipMemcpyHostToDevice);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "hipMemcpy host-to-device: %s", hip_error(err));
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_memcpy_d2h(void * dst, const yuuka_buffer * src,
                                        uint64_t bytes) {
    return guard([&]() -> yuuka_status {
        if (dst == nullptr || src == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "destination or source is null");
        }
        if (bytes > src->bytes) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "device-to-host copy of %llu bytes exceeds buffer of %llu bytes",
                        static_cast<unsigned long long>(bytes),
                        static_cast<unsigned long long>(src->bytes));
        }
        hipError_t err = hipMemcpy(dst, src->ptr, bytes, hipMemcpyDeviceToHost);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "hipMemcpy device-to-host: %s", hip_error(err));
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_memcpy_d2h_at(void * dst, const yuuka_buffer * src,
                                           uint64_t offset, uint64_t bytes) {
    return guard([&]() -> yuuka_status {
        if (dst == nullptr || src == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "destination or source is null");
        }
        if (!buffer_range_ok(src, offset, bytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "device-to-host range [%llu,%llu) exceeds buffer of %llu bytes",
                        static_cast<unsigned long long>(offset),
                        static_cast<unsigned long long>(offset + bytes),
                        static_cast<unsigned long long>(src->bytes));
        }
        hipError_t err = hipMemcpy(dst, static_cast<const uint8_t *>(src->ptr) + offset,
                                   bytes, hipMemcpyDeviceToHost);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "hipMemcpy device-to-host: %s", hip_error(err));
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_memset(yuuka_stream * stream, yuuka_buffer * dst,
                                    int value, uint64_t bytes) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr || dst == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "stream or destination is null");
        }
        if (bytes > dst->bytes) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "memset of %llu bytes exceeds buffer of %llu bytes",
                        static_cast<unsigned long long>(bytes),
                        static_cast<unsigned long long>(dst->bytes));
        }
        hipError_t err = hipMemsetAsync(dst->ptr, value, bytes, stream->stream);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "hipMemsetAsync: %s", hip_error(err));
        }
        return YUUKA_OK;
    });
}


YUUKA_API yuuka_status yuuka_buffer_copy(yuuka_stream * stream,
                                         yuuka_buffer * dst, uint64_t dst_offset,
                                         const yuuka_buffer * src, uint64_t src_offset,
                                         uint64_t bytes, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr || dst == nullptr || src == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "stream or buffer is null");
        }
        if (!buffer_range_ok(dst, dst_offset, bytes) ||
            !buffer_range_ok(src, src_offset, bytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "buffer copy range is out of bounds");
        }
        if (bytes == 0) {
            return YUUKA_OK;
        }
        hipError_t err = hipMemcpyAsync(
            static_cast<uint8_t *>(dst->ptr) + dst_offset,
            static_cast<const uint8_t *>(src->ptr) + src_offset,
            bytes, hipMemcpyDeviceToDevice, stream->stream);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "buffer copy: %s", hip_error(err));
        }
        if (completion != nullptr) {
            err = hipEventRecord(completion->event, stream->stream);
            if (err != hipSuccess) {
                return fail(YUUKA_ERR_DEVICE, "hipEventRecord: %s", hip_error(err));
            }
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_dynamic_set(yuuka_stream * stream, yuuka_buffer * dynamic,
                                         int32_t token, uint32_t position) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr || dynamic == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "stream or dynamic buffer is null");
        }
        if (dynamic->bytes < 2 * sizeof(int32_t)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "dynamic buffer must hold two int32 values");
        }
        if (stream->dynamic_staging == nullptr) {
            return fail(YUUKA_ERR_DEVICE, "stream has no pinned dynamic staging buffer");
        }
        stream->dynamic_staging[0] = token;
        stream->dynamic_staging[1] = static_cast<int32_t>(position);
        hipError_t err = hipMemcpyAsync(dynamic->ptr, stream->dynamic_staging,
                                        2 * sizeof(int32_t),
                                        hipMemcpyHostToDevice, stream->stream);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "dynamic parameter upload: %s", hip_error(err));
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_add_f32(yuuka_stream * stream, yuuka_buffer * dst,
                                     const yuuka_buffer * a, const yuuka_buffer * b,
                                     uint64_t n, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr || dst == nullptr || a == nullptr || b == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null stream or buffer");
        }
        const uint64_t bytes = n * sizeof(float);
        if (n == 0) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "element count is zero");
        }
        if (bytes / sizeof(float) != n) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "element count overflows");
        }
        if (dst->bytes < bytes || a->bytes < bytes || b->bytes < bytes) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "add_f32 requires %llu bytes per buffer",
                        static_cast<unsigned long long>(bytes));
        }
        yuuka::launch_add_f32(static_cast<float *>(dst->ptr),
                              static_cast<const float *>(a->ptr),
                              static_cast<const float *>(b->ptr), n, stream->stream);
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "add_f32 launch: %s", hip_error(err));
        }
        if (completion != nullptr) {
            err = hipEventRecord(completion->event, stream->stream);
            if (err != hipSuccess) {
                return fail(YUUKA_ERR_DEVICE, "hipEventRecord: %s", hip_error(err));
            }
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_gemv_batch(yuuka_stream * stream, yuuka_buffer * out,
                                        const yuuka_buffer * x, const yuuka_buffer * w,
                                        uint64_t n_in, uint64_t n_out, uint64_t batch,
                                        uint32_t dtype, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr || out == nullptr || x == nullptr || w == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null stream or buffer");
        }
        if (!check_gemv_shapes(n_in, dtype)) {
            return fail(YUUKA_ERR_UNSUPPORTED,
                        "unsupported gemv dtype %u or input width %llu",
                        dtype, static_cast<unsigned long long>(n_in));
        }
        if (n_out == 0 || batch == 0 || batch > 16) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "output width or batch is invalid");
        }
        uint64_t weight_row_bytes = 0;
        uint64_t weight_bytes = 0;
        uint64_t input_elements = 0;
        uint64_t output_elements = 0;
        uint64_t input_bytes = 0;
        uint64_t output_bytes = 0;
        if (!checked_row_bytes(n_in, dtype, &weight_row_bytes) ||
            __builtin_mul_overflow(weight_row_bytes, n_out, &weight_bytes) ||
            __builtin_mul_overflow(n_in, batch, &input_elements) ||
            __builtin_mul_overflow(n_out, batch, &output_elements) ||
            !checked_float_bytes(input_elements, &input_bytes) ||
            !checked_float_bytes(output_elements, &output_bytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemv batch dimensions overflow");
        }
        if (w->bytes != weight_bytes) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "weight buffer has %llu bytes, expected %llu",
                        static_cast<unsigned long long>(w->bytes),
                        static_cast<unsigned long long>(weight_bytes));
        }
        if (x->bytes < input_bytes || out->bytes < output_bytes) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemv batch buffer is too small");
        }
        const float * x_ptr = static_cast<const float *>(x->ptr);
        float * out_ptr = static_cast<float *>(out->ptr);
        switch (dtype) {
            case YUUKA_DTYPE_F32: yuuka::launch_gemv_batch_f32(out_ptr, x_ptr, static_cast<const float *>(w->ptr), n_in, n_out, batch, stream->stream); break;
            case YUUKA_DTYPE_F16: yuuka::launch_gemv_batch_f16(out_ptr, x_ptr, w->ptr, n_in, n_out, batch, stream->stream); break;
            case YUUKA_DTYPE_BF16:
            case YUUKA_DTYPE_IQ4_NL:
            case YUUKA_DTYPE_IQ4_XS:
                yuuka::launch_gemv_bf16_iq4(out_ptr, x_ptr, w->ptr, n_in, n_out, batch, dtype, stream->stream);
                break;
            case YUUKA_DTYPE_Q4_0: yuuka::launch_gemv_batch_q4_0(out_ptr, x_ptr, w->ptr, n_in, n_out, batch, stream->stream); break;
            case YUUKA_DTYPE_Q5_0: yuuka::launch_gemv_batch_q5_0(out_ptr, x_ptr, w->ptr, n_in, n_out, batch, stream->stream); break;
            case YUUKA_DTYPE_Q8_0: yuuka::launch_gemv_batch_q8_0(out_ptr, x_ptr, w->ptr, n_in, n_out, batch, stream->stream); break;
            case YUUKA_DTYPE_Q4_K: yuuka::launch_gemv_batch_q4_k(out_ptr, x_ptr, w->ptr, n_in, n_out, batch, stream->stream); break;
            case YUUKA_DTYPE_Q5_K: yuuka::launch_gemv_batch_q5_k(out_ptr, x_ptr, w->ptr, n_in, n_out, batch, stream->stream); break;
            case YUUKA_DTYPE_Q6_K: yuuka::launch_gemv_batch_q6_k(out_ptr, x_ptr, w->ptr, n_in, n_out, batch, stream->stream); break;
            default: return fail(YUUKA_ERR_UNSUPPORTED, "unsupported gemv dtype %u", dtype);
        }
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "gemv batch launch: %s", hip_error(err));
        }
        if (completion != nullptr) {
            err = hipEventRecord(completion->event, stream->stream);
            if (err != hipSuccess) {
                return fail(YUUKA_ERR_DEVICE, "hipEventRecord: %s", hip_error(err));
            }
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_gemm(yuuka_stream * stream, yuuka_buffer * out,
                                  const yuuka_buffer * x, const yuuka_buffer * w,
                                  uint64_t n_in, uint64_t n_out, uint64_t batch,
                                  uint32_t dtype, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr || out == nullptr || x == nullptr || w == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null stream or buffer");
        }
        if (!check_gemv_shapes(n_in, dtype) ||
            (dtype != YUUKA_DTYPE_F32 && dtype != YUUKA_DTYPE_F16 && dtype != YUUKA_DTYPE_BF16)) {
            return fail(YUUKA_ERR_UNSUPPORTED,
                        "unsupported gemm dtype %u or input width %llu",
                        dtype, static_cast<unsigned long long>(n_in));
        }
        if (n_out == 0 || batch == 0) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "output width or batch is zero");
        }
        uint64_t weight_row_bytes = 0;
        uint64_t weight_bytes = 0;
        uint64_t input_elements = 0;
        uint64_t output_elements = 0;
        uint64_t input_bytes = 0;
        uint64_t output_bytes = 0;
        if (!checked_row_bytes(n_in, dtype, &weight_row_bytes) ||
            __builtin_mul_overflow(weight_row_bytes, n_out, &weight_bytes) ||
            __builtin_mul_overflow(n_in, batch, &input_elements) ||
            __builtin_mul_overflow(n_out, batch, &output_elements) ||
            !checked_float_bytes(input_elements, &input_bytes) ||
            !checked_float_bytes(output_elements, &output_bytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm dimensions overflow");
        }
        if (w->bytes != weight_bytes) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "weight buffer has %llu bytes, expected %llu",
                        static_cast<unsigned long long>(w->bytes),
                        static_cast<unsigned long long>(weight_bytes));
        }
        if (x->bytes < input_bytes || out->bytes < output_bytes) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm buffer is too small");
        }
        const float * x_ptr = static_cast<const float *>(x->ptr);
        float * out_ptr = static_cast<float *>(out->ptr);
        if (dtype == YUUKA_DTYPE_F32) {
            yuuka::launch_gemm_f32(out_ptr, x_ptr, static_cast<const float *>(w->ptr),
                                   n_in, n_out, batch, stream->stream);
        } else if (dtype == YUUKA_DTYPE_BF16) {
            yuuka::launch_gemm_bf16(out_ptr, x_ptr, w->ptr, n_in, n_out, batch,
                                    stream->stream);
        } else {
            yuuka::launch_gemm_f16(out_ptr, x_ptr, w->ptr, n_in, n_out, batch,
                                   stream->stream);
        }
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "gemm launch: %s", hip_error(err));
        }
        if (completion != nullptr) {
            err = hipEventRecord(completion->event, stream->stream);
            if (err != hipSuccess) {
                return fail(YUUKA_ERR_DEVICE, "hipEventRecord: %s", hip_error(err));
            }
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_gemv(yuuka_stream * stream, yuuka_buffer * out,
                                  const yuuka_buffer * x, const yuuka_buffer * w,
                                  uint64_t n_in, uint64_t n_out, uint32_t dtype,
                                  yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr || out == nullptr || x == nullptr || w == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null stream or buffer");
        }
        if (!check_gemv_shapes(n_in, dtype)) {
            return fail(YUUKA_ERR_UNSUPPORTED,
                        "unsupported gemv dtype %u or input width %llu",
                        dtype, static_cast<unsigned long long>(n_in));
        }
        if (n_out == 0) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "output width is zero");
        }
        uint64_t weight_row_bytes = 0;
        uint64_t weight_bytes = 0;
        uint64_t input_bytes = 0;
        uint64_t output_bytes = 0;
        if (!checked_row_bytes(n_in, dtype, &weight_row_bytes) ||
            __builtin_mul_overflow(weight_row_bytes, n_out, &weight_bytes) ||
            !checked_float_bytes(n_in, &input_bytes) ||
            !checked_float_bytes(n_out, &output_bytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemv dimensions overflow");
        }
        if (w->bytes != weight_bytes) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "weight buffer has %llu bytes, expected %llu",
                        static_cast<unsigned long long>(w->bytes),
                        static_cast<unsigned long long>(weight_bytes));
        }
        if (x->bytes < input_bytes || out->bytes < output_bytes) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "gemv vector buffer is too small");
        }
        const float * x_ptr = static_cast<const float *>(x->ptr);
        float * out_ptr = static_cast<float *>(out->ptr);
        switch (dtype) {
            case YUUKA_DTYPE_F32:
                yuuka::launch_gemv_f32(out_ptr, x_ptr,
                                       static_cast<const float *>(w->ptr),
                                       n_in, n_out, stream->stream);
                break;
            case YUUKA_DTYPE_F16:
                yuuka::launch_gemv_f16(out_ptr, x_ptr, w->ptr, n_in, n_out,
                                       stream->stream);
                break;
            case YUUKA_DTYPE_BF16:
            case YUUKA_DTYPE_IQ4_NL:
            case YUUKA_DTYPE_IQ4_XS:
                yuuka::launch_gemv_bf16_iq4(out_ptr, x_ptr, w->ptr, n_in, n_out, 1, dtype, stream->stream);
                break;
            case YUUKA_DTYPE_Q4_0:
                yuuka::launch_gemv_q4_0(out_ptr, x_ptr, w->ptr, n_in, n_out,
                                        stream->stream);
                break;
            case YUUKA_DTYPE_Q5_0:
                yuuka::launch_gemv_q5_0(out_ptr, x_ptr, w->ptr, n_in, n_out,
                                        stream->stream);
                break;
            case YUUKA_DTYPE_Q8_0:
                yuuka::launch_gemv_q8_0(out_ptr, x_ptr, w->ptr, n_in, n_out,
                                        stream->stream);
                break;
            case YUUKA_DTYPE_Q4_K:
                yuuka::launch_gemv_q4_k(out_ptr, x_ptr, w->ptr, n_in, n_out,
                                        stream->stream);
                break;
            case YUUKA_DTYPE_Q5_K:
                yuuka::launch_gemv_q5_k(out_ptr, x_ptr, w->ptr, n_in, n_out,
                                        stream->stream);
                break;
            case YUUKA_DTYPE_Q6_K:
                yuuka::launch_gemv_q6_k(out_ptr, x_ptr, w->ptr, n_in, n_out,
                                        stream->stream);
                break;
            default:
                return fail(YUUKA_ERR_UNSUPPORTED, "unsupported gemv dtype %u", dtype);
        }
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "gemv launch: %s", hip_error(err));
        }
        if (completion != nullptr) {
            err = hipEventRecord(completion->event, stream->stream);
            if (err != hipSuccess) {
                return fail(YUUKA_ERR_DEVICE, "hipEventRecord: %s", hip_error(err));
            }
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_gemm_wmma(yuuka_stream * stream, yuuka_buffer * out,
                        const yuuka_buffer * x, const yuuka_buffer * w,
                        uint64_t n_in, uint64_t n_out, uint64_t batch,
                        uint32_t dtype, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr || out == nullptr || x == nullptr || w == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null stream or buffer");
        }
        yuuka_op op{};
        op.code = YUUKA_OP_GEMM;
        op.buf[0] = const_cast<yuuka_buffer *>(w);
        op.buf[1] = const_cast<yuuka_buffer *>(x);
        op.buf[2] = out;
        op.n[0] = n_in;
        op.n[1] = n_out;
        op.n[2] = batch;
        op.u[0] = dtype;
        op.u[1] = YUUKA_GEMM_PATH_WMMA;
        yuuka_status status = validate_gemm_plan_op(op);
        if (status != YUUKA_OK) {
            return status;
        }
        yuuka::launch_gemm_wmma_f32out(static_cast<float *>(out->ptr),
                                       static_cast<const float *>(x->ptr),
                                       w->ptr, n_in, n_out, batch, dtype,
                                       stream->stream);
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "wmma gemm launch: %s", hip_error(err));
        }
        if (completion != nullptr) {
            err = hipEventRecord(completion->event, stream->stream);
            if (err != hipSuccess) {
                return fail(YUUKA_ERR_DEVICE, "hipEventRecord: %s", hip_error(err));
            }
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_quantize_q8_1(yuuka_stream * stream, yuuka_buffer * qs,
                        yuuka_buffer * ds, const yuuka_buffer * x, uint64_t n,
                        uint64_t batch, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr || qs == nullptr || ds == nullptr || x == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null stream or buffer");
        }
        yuuka_status status = validate_q8_1_quantize(n, batch, x, 0, qs, 0, ds, 0);
        if (status != YUUKA_OK) {
            return status;
        }
        yuuka::launch_quantize_q8_1(qs->ptr, ds->ptr, static_cast<const float *>(x->ptr),
                                    n, batch, stream->stream);
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "q8_1 quantize launch: %s",
                        hip_error(err));
        }
        if (completion != nullptr) {
            err = hipEventRecord(completion->event, stream->stream);
            if (err != hipSuccess) {
                return fail(YUUKA_ERR_DEVICE, "hipEventRecord: %s", hip_error(err));
            }
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_gemm_mmq(yuuka_stream * stream, yuuka_buffer * out,
                        const yuuka_buffer * qs, const yuuka_buffer * ds,
                        const yuuka_buffer * w, uint64_t n_in, uint64_t n_out,
                        uint64_t batch, uint32_t dtype, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr || out == nullptr || qs == nullptr || ds == nullptr ||
            w == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null stream or buffer");
        }
        const yuuka_status weights = check_mmq_weights(n_in, n_out, batch, dtype);
        if (weights != YUUKA_OK) {
            return weights;
        }
        if (!check_gemv_shapes(n_in, dtype)) {
            return fail(YUUKA_ERR_UNSUPPORTED,
                        "mmq gemm input width %llu does not fit its weight blocks",
                        static_cast<unsigned long long>(n_in));
        }
        if (n_out == 0) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "mmq gemm output width is zero");
        }
        if ((dtype == YUUKA_DTYPE_IQ4_NL || dtype == YUUKA_DTYPE_IQ4_XS) &&
            (out == w || out == qs || out == ds)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "IQ4 GEMM output overlaps an input");
        }
        yuuka_status status = check_q8_1_layout(n_in, batch, qs, 0, ds, 0);
        if (status != YUUKA_OK) {
            return status;
        }
        uint64_t weight_row_bytes = 0;
        uint64_t weight_bytes = 0;
        uint64_t output_bytes = 0, output_elements = 0;
        if (!checked_row_bytes(n_in, dtype, &weight_row_bytes) ||
            __builtin_mul_overflow(weight_row_bytes, n_out, &weight_bytes) ||
            __builtin_mul_overflow(n_out, batch, &output_elements) ||
            !checked_float_bytes(output_elements, &output_bytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "mmq gemm dimensions overflow");
        }
        if (!buffer_range_ok(w, 0, weight_bytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "mmq gemm weight buffer is too small");
        }
        if (!buffer_range_ok(out, 0, output_bytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "mmq gemm output buffer is too small");
        }
        yuuka::launch_gemm_mmq_f32out(static_cast<float *>(out->ptr), qs->ptr, ds->ptr,
                                      w->ptr, n_in, n_out, batch, dtype,
                                      stream->stream);
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "mmq gemm launch: %s", hip_error(err));
        }
        if (completion != nullptr) {
            err = hipEventRecord(completion->event, stream->stream);
            if (err != hipSuccess) {
                return fail(YUUKA_ERR_DEVICE, "hipEventRecord: %s", hip_error(err));
            }
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_gemm_mmq_packed(yuuka_stream * stream, yuuka_buffer * out,
                        const yuuka_buffer * qs, const yuuka_buffer * ds,
                        const yuuka_buffer * w, uint64_t n_in, uint64_t n_out,
                        uint64_t batch, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr || out == nullptr || qs == nullptr || ds == nullptr ||
            w == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null stream or buffer");
        }
        if (!q6k_packed_shape(n_in, n_out, static_cast<int64_t>(batch))) {
            return fail(YUUKA_ERR_UNSUPPORTED,
                        "packed Q6_K gemm requires 2560 input, 6144/10240/12288 output, "
                        "and 64..1024 rows");
        }
        if (out == qs || out == ds || out == w) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "packed Q6_K gemm output overlaps an input");
        }
        const yuuka_status status = check_q8_1_layout(n_in, batch, qs, 0, ds, 0);
        if (status != YUUKA_OK) {
            return status;
        }
        uint64_t tiles = 0;
        uint64_t packed_bytes = 0;
        uint64_t output_elements = 0;
        uint64_t output_bytes = 0;
        if (__builtin_mul_overflow(n_out / 128u, n_in / 128u, &tiles) ||
            __builtin_mul_overflow(tiles, uint64_t(20480), &packed_bytes) ||
            __builtin_mul_overflow(n_out, batch, &output_elements) ||
            !checked_float_bytes(output_elements, &output_bytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "packed Q6_K gemm dimensions overflow");
        }
        if (!buffer_range_ok(w, 0, packed_bytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "packed Q6_K weight buffer is too small");
        }
        if (!buffer_range_ok(out, 0, output_bytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "packed Q6_K output buffer is too small");
        }
        yuuka::launch_gemm_mmq_packed_f32out(static_cast<float *>(out->ptr), qs->ptr,
                                             ds->ptr, w->ptr, n_in, n_out, batch,
                                             stream->stream);
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "packed Q6_K gemm launch: %s",
                        hip_error(err));
        }
        if (completion != nullptr) {
            err = hipEventRecord(completion->event, stream->stream);
            if (err != hipSuccess) {
                return fail(YUUKA_ERR_DEVICE, "hipEventRecord: %s", hip_error(err));
            }
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_gemm_blas(yuuka_stream * stream, yuuka_buffer * out,
                        yuuka_buffer * out16, const yuuka_buffer * x16,
                        const yuuka_buffer * w, uint64_t n_in, uint64_t n_out,
                        uint64_t batch, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr || out == nullptr || out16 == nullptr ||
            x16 == nullptr || w == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null stream or buffer");
        }
        yuuka_op op{};
        op.code = YUUKA_OP_GEMM;
        op.buf[0] = const_cast<yuuka_buffer *>(w);
        op.buf[1] = const_cast<yuuka_buffer *>(x16);
        op.buf[2] = out;
        op.buf[3] = out16;
        op.n[0] = n_in;
        op.n[1] = n_out;
        op.n[2] = batch;
        op.u[0] = YUUKA_DTYPE_F16;
        op.u[1] = YUUKA_GEMM_PATH_BLAS;
        yuuka_status status = validate_gemm_plan_op(op);
        if (status != YUUKA_OK) {
            return status;
        }
        const int blas = yuuka::launch_gemm_blas_f16(static_cast<float *>(out->ptr),
                                                     out16->ptr, x16->ptr, w->ptr,
                                                     n_in, n_out, batch,
                                                     stream->stream);
        if (blas != 0) {
            return fail(YUUKA_ERR_DEVICE, "rocBLAS gemm failed with status %d", blas);
        }
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "rocBLAS gemm launch: %s", hip_error(err));
        }
        if (completion != nullptr) {
            err = hipEventRecord(completion->event, stream->stream);
            if (err != hipSuccess) {
                return fail(YUUKA_ERR_DEVICE, "hipEventRecord: %s", hip_error(err));
            }
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_lm_head(yuuka_stream * stream, yuuka_buffer * out,
                        const yuuka_buffer * x, const yuuka_buffer * w,
                        uint64_t n_in, uint64_t n_out, uint64_t rows,
                        uint32_t dtype, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr || out == nullptr || x == nullptr || w == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null stream or buffer");
        }
        yuuka_op op{};
        op.code = YUUKA_OP_LM_HEAD;
        op.buf[0] = const_cast<yuuka_buffer *>(w);
        op.buf[1] = const_cast<yuuka_buffer *>(x);
        op.buf[2] = out;
        op.n[0] = n_in;
        op.n[1] = n_out;
        op.n[2] = rows;
        op.u[0] = dtype;
        yuuka_status status = validate_lm_head_plan_op(op);
        if (status != YUUKA_OK) {
            return status;
        }
        yuuka::launch_lm_head_f32out(static_cast<float *>(out->ptr),
                                     static_cast<const float *>(x->ptr), w->ptr,
                                     n_in, n_out, rows, dtype, stream->stream);
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "lm head launch: %s", hip_error(err));
        }
        if (completion != nullptr) {
            err = hipEventRecord(completion->event, stream->stream);
            if (err != hipSuccess) {
                return fail(YUUKA_ERR_DEVICE, "hipEventRecord: %s", hip_error(err));
            }
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_lm_head_ws(yuuka_stream * stream, yuuka_buffer * out,
                        const yuuka_buffer * x, const yuuka_buffer * w,
                        uint64_t n_in, uint64_t n_out, uint64_t rows,
                        uint32_t dtype, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr || out == nullptr || x == nullptr || w == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null stream or buffer");
        }
        yuuka_op op{};
        op.code = YUUKA_OP_LM_HEAD_WS;
        op.buf[0] = const_cast<yuuka_buffer *>(w);
        op.buf[1] = const_cast<yuuka_buffer *>(x);
        op.buf[2] = out;
        op.n[0] = n_in;
        op.n[1] = n_out;
        op.n[2] = rows;
        op.u[0] = dtype;
        yuuka_status status = validate_lm_head_ws_plan_op(op);
        if (status != YUUKA_OK) {
            return status;
        }
        yuuka::launch_lm_head_ws_f32out(static_cast<float *>(out->ptr),
                                        static_cast<const float *>(x->ptr), w->ptr,
                                        n_in, n_out, rows, dtype, stream->stream);
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "lm head ws launch: %s", hip_error(err));
        }
        if (completion != nullptr) {
            err = hipEventRecord(completion->event, stream->stream);
            if (err != hipSuccess) {
                return fail(YUUKA_ERR_DEVICE, "hipEventRecord: %s", hip_error(err));
            }
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_cast_f32_to_f16(yuuka_stream * stream, yuuka_buffer * dst,
                        const yuuka_buffer * src, uint64_t n, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr || dst == nullptr || src == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null stream or buffer");
        }
        yuuka_op op{};
        op.code = YUUKA_OP_CAST_F16;
        op.buf[0] = const_cast<yuuka_buffer *>(src);
        op.buf[1] = dst;
        op.n[0] = n;
        yuuka_status status = validate_cast_plan_op(op);
        if (status != YUUKA_OK) {
            return status;
        }
        yuuka::launch_cast_f32_to_f16(dst->ptr, static_cast<const float *>(src->ptr),
                                       n, stream->stream);
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "cast launch: %s", hip_error(err));
        }
        if (completion != nullptr) {
            err = hipEventRecord(completion->event, stream->stream);
            if (err != hipSuccess) {
                return fail(YUUKA_ERR_DEVICE, "hipEventRecord: %s", hip_error(err));
            }
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_dequant_f16(yuuka_stream * stream, yuuka_buffer * dst,
                        const yuuka_buffer * src, uint64_t n_in, uint64_t n_out,
                        uint32_t dtype, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr || dst == nullptr || src == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null stream or buffer");
        }
        yuuka_op op{};
        op.code = YUUKA_OP_DEQUANT_F16;
        op.buf[0] = const_cast<yuuka_buffer *>(src);
        op.buf[1] = dst;
        op.n[0] = n_in;
        op.n[1] = n_out;
        op.u[0] = dtype;
        yuuka_status status = validate_dequant_plan_op(op);
        if (status != YUUKA_OK) {
            return status;
        }
        yuuka::launch_dequant_f16(dst->ptr, src->ptr, n_in, n_out, dtype,
                                  stream->stream);
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "dequant launch: %s", hip_error(err));
        }
        if (completion != nullptr) {
            err = hipEventRecord(completion->event, stream->stream);
            if (err != hipSuccess) {
                return fail(YUUKA_ERR_DEVICE, "hipEventRecord: %s", hip_error(err));
            }
        }
        return YUUKA_OK;
    });
}


YUUKA_API yuuka_status yuuka_graph_create(yuuka_plan * plan, yuuka_stream * stream,
                                          yuuka_buffer * dynamic, int run_tail,
                                          yuuka_graph ** out) {
    return guard([&]() -> yuuka_status {
        if (plan == nullptr || stream == nullptr || dynamic == nullptr || out == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "graph arguments are null");
        }
        if (dynamic->bytes < 2 * sizeof(int32_t)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "dynamic buffer must hold two int32 values");
        }
        *out = nullptr;
        for (const yuuka_op & op : plan->ops) {
            if ((op.flags & YUUKA_OP_FLAG_TAIL) != 0 && run_tail == 0) {
                continue;
            }
            if (op.code == YUUKA_OP_GEMM && op.u[0] == YUUKA_DTYPE_BF16 &&
                op.u[1] == YUUKA_GEMM_PATH_BLAS) {
                return fail(YUUKA_ERR_UNSUPPORTED, "BF16 rocBLAS workspace is stream-owned");
            }
            if (!op_is_graph_capturable(op)) {
                return fail(YUUKA_ERR_UNSUPPORTED,
                            "plan op %u is position-dependent and has no "
                            "dynamic-parameter kernel", op.code);
            }
        }
        hipError_t err = hipStreamSynchronize(stream->stream);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "graph capture synchronize: %s", hip_error(err));
        }
        err = hipStreamBeginCapture(stream->stream, hipStreamCaptureModeThreadLocal);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_UNSUPPORTED, "graph capture begin: %s", hip_error(err));
        }
        for (const yuuka_op & op : plan->ops) {
            if ((op.flags & YUUKA_OP_FLAG_TAIL) != 0 && run_tail == 0) {
                continue;
            }
            for (int i = 0; i < YUUKA_OP_BUF_SLOTS; ++i) {
                if (op.buf[i] != nullptr && op.buf[i]->ptr == nullptr) {
                    hipGraph_t abandoned = nullptr;
                    (void)hipStreamEndCapture(stream->stream, &abandoned);
                    if (abandoned != nullptr) {
                        (void)hipGraphDestroy(abandoned);
                    }
                    return fail(YUUKA_ERR_INVALID_ARGUMENT,
                                "graph op %u has a null buffer", op.code);
                }
            }
            const int32_t * dynamic_ptr = reinterpret_cast<const int32_t *>(dynamic->ptr);
            yuuka_status status = execute_op(op, 0, 0, stream, dynamic_ptr);
            if (status != YUUKA_OK) {
                hipGraph_t abandoned = nullptr;
                (void)hipStreamEndCapture(stream->stream, &abandoned);
                if (abandoned != nullptr) {
                    (void)hipGraphDestroy(abandoned);
                }
                return status;
            }
        }
        hipGraph_t captured = nullptr;
        err = hipStreamEndCapture(stream->stream, &captured);
        if (err != hipSuccess) {
            if (captured != nullptr) {
                (void)hipGraphDestroy(captured);
            }
            return fail(YUUKA_ERR_UNSUPPORTED, "graph capture end: %s", hip_error(err));
        }
        hipGraphExec_t executable = nullptr;
        err = hipGraphInstantiate(&executable, captured, nullptr, nullptr, 0);
        if (err != hipSuccess) {
            (void)hipGraphDestroy(captured);
            return fail(YUUKA_ERR_UNSUPPORTED, "graph instantiate: %s", hip_error(err));
        }
        yuuka_graph * graph = new yuuka_graph();
        graph->graph = captured;
        graph->exec = executable;
        *out = graph;
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_graph_replay(yuuka_graph * graph, yuuka_stream * stream,
                                          yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (graph == nullptr || graph->exec == nullptr || stream == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "graph or stream is null");
        }
        hipError_t err = hipGraphLaunch(graph->exec, stream->stream);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "graph launch: %s", hip_error(err));
        }
        if (completion != nullptr) {
            err = hipEventRecord(completion->event, stream->stream);
            if (err != hipSuccess) {
                return fail(YUUKA_ERR_DEVICE, "hipEventRecord: %s", hip_error(err));
            }
        }
        return YUUKA_OK;
    });
}

YUUKA_API void yuuka_graph_destroy(yuuka_graph * graph) {
    if (graph == nullptr) {
        return;
    }
    if (graph->exec != nullptr) {
        (void)hipGraphExecDestroy(graph->exec);
    }
    if (graph->graph != nullptr) {
        (void)hipGraphDestroy(graph->graph);
    }
    delete graph;
}

YUUKA_API yuuka_status yuuka_plan_create(yuuka_device * dev, yuuka_plan ** out) {
    return guard([&]() -> yuuka_status {
        if (dev == nullptr || out == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "device or plan handle is null");
        }
        *out = new yuuka_plan{{}, is_gfx1151(dev->prop.gcnArchName)};
        return YUUKA_OK;
    });
}

YUUKA_API void yuuka_plan_destroy(yuuka_plan * plan) {
    delete plan;
}

YUUKA_API yuuka_status yuuka_plan_add(yuuka_plan * plan, const yuuka_op * op) {
    return guard([&]() -> yuuka_status {
        if (plan == nullptr || op == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "plan or op is null");
        }
        if (op->code < YUUKA_OP_GEMV || op->code > YUUKA_OP_MOE_REDUCE_HC_COMBINE_Q8) {
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown op code %u", op->code);
        }
        const bool packed_input = (op->flags & YUUKA_OP_FLAG_HC_PACKED_INPUT) != 0;
        if (packed_input && op->code != YUUKA_OP_GEMM) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "only GEMM may request a packed HC input");
        }
        const OpDesc & desc = kOpDesc[op->code];
        if (desc.validate == nullptr) {
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown op code %u", op->code);
        }
        yuuka_status status = desc.validate(op, plan->gfx1151);
        if (status != YUUKA_OK) {
            return status;
        }
        if (packed_input) {
            if (plan->ops.empty()) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT, "packed HC input has no preceding norm");
            }
            status = validate_hc_packed_input_producer(plan->ops.back(), *op);
            if (status != YUUKA_OK) return status;
        }
        plan->ops.push_back(*op);
        if (packed_input) {
            // A rejected append never changes the producer's output layout.
            plan->ops[plan->ops.size() - 2].flags |= YUUKA_OP_FLAG_HC_PACKED_INPUT;
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_plan_execute_profiled(
    yuuka_plan * plan, yuuka_stream * stream, int32_t token, uint32_t position,
    int run_tail, uint32_t * op_codes, uint64_t * op_times_ns,
    uint64_t capacity, uint64_t * op_count, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (plan == nullptr || stream == nullptr || op_count == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "plan, stream, or op_count is null");
        }
        uint64_t executed = 0;
        for (const yuuka_op & op : plan->ops) {
            if ((op.flags & YUUKA_OP_FLAG_TAIL) != 0 && run_tail == 0) {
                continue;
            }
            executed++;
        }
        if (capacity < executed || (executed != 0 && (op_codes == nullptr || op_times_ns == nullptr))) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "profile output capacity %llu is too small for %llu ops",
                        static_cast<unsigned long long>(capacity),
                        static_cast<unsigned long long>(executed));
        }
        std::vector<hipEvent_t> starts;
        std::vector<hipEvent_t> stops;
        std::vector<const yuuka_op *> ops;
        starts.reserve(executed);
        stops.reserve(executed);
        ops.reserve(executed);
        auto cleanup = [&]() {
            for (hipEvent_t ev : starts) {
                hipError_t cleanup_err = hipEventDestroy(ev);
                (void)cleanup_err;
            }
            for (hipEvent_t ev : stops) {
                hipError_t cleanup_err = hipEventDestroy(ev);
                (void)cleanup_err;
            }
        };
        for (const yuuka_op & op : plan->ops) {
            if ((op.flags & YUUKA_OP_FLAG_TAIL) != 0 && run_tail == 0) {
                continue;
            }
            for (int i = 0; i < YUUKA_OP_BUF_SLOTS; ++i) {
                if (op.buf[i] != nullptr && op.buf[i]->ptr == nullptr) {
                    cleanup();
                    return fail(YUUKA_ERR_INVALID_ARGUMENT, "plan op %u has a null buffer", op.code);
                }
            }
            hipEvent_t start = nullptr;
            hipEvent_t stop = nullptr;
            hipError_t err = hipEventCreate(&start);
            if (err != hipSuccess) {
                cleanup();
                return fail(YUUKA_ERR_DEVICE, "profile event create: %s", hip_error(err));
            }
            starts.push_back(start);
            err = hipEventCreate(&stop);
            if (err != hipSuccess) {
                cleanup();
                return fail(YUUKA_ERR_DEVICE, "profile event create: %s", hip_error(err));
            }
            stops.push_back(stop);
            ops.push_back(&op);
            err = hipEventRecord(start, stream->stream);
            if (err != hipSuccess) {
                cleanup();
                return fail(YUUKA_ERR_DEVICE, "profile event record: %s", hip_error(err));
            }
            yuuka_status status = execute_op(op, token, position, stream);
            if (status != YUUKA_OK) {
                cleanup();
                return status;
            }
            err = hipEventRecord(stop, stream->stream);
            if (err != hipSuccess) {
                cleanup();
                return fail(YUUKA_ERR_DEVICE, "profile event record: %s", hip_error(err));
            }
        }
        hipError_t err = hipStreamSynchronize(stream->stream);
        if (err != hipSuccess) {
            cleanup();
            return fail(YUUKA_ERR_DEVICE, "profile synchronize: %s", hip_error(err));
        }
        for (size_t i = 0; i < ops.size(); ++i) {
            float milliseconds = 0.0f;
            err = hipEventElapsedTime(&milliseconds, starts[i], stops[i]);
            if (err != hipSuccess) {
                cleanup();
                return fail(YUUKA_ERR_DEVICE, "profile elapsed time: %s", hip_error(err));
            }
            op_codes[i] = ops[i]->code;
            op_times_ns[i] = static_cast<uint64_t>(milliseconds * 1000000.0f);
        }
        *op_count = executed;
        cleanup();
        if (completion != nullptr) {
            err = hipEventRecord(completion->event, stream->stream);
            if (err != hipSuccess) {
                return fail(YUUKA_ERR_DEVICE, "hipEventRecord: %s", hip_error(err));
            }
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_plan_execute(yuuka_plan * plan, yuuka_stream * stream,
                                          int32_t token, uint32_t position,
                                          int run_tail, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (plan == nullptr || stream == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "plan or stream is null");
        }
        for (const yuuka_op & op : plan->ops) {
            if ((op.flags & YUUKA_OP_FLAG_TAIL) != 0 && run_tail == 0) {
                continue;
            }
            for (int i = 0; i < YUUKA_OP_BUF_SLOTS; ++i) {
                if (op.buf[i] != nullptr && op.buf[i]->ptr == nullptr) {
                    return fail(YUUKA_ERR_INVALID_ARGUMENT, "plan op %u has a null buffer", op.code);
                }
            }
            yuuka_status status = execute_op(op, token, position, stream);
            if (status != YUUKA_OK) {
                return status;
            }
        }
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "plan execute: %s", hip_error(err));
        }
        if (completion != nullptr) {
            err = hipEventRecord(completion->event, stream->stream);
            if (err != hipSuccess) {
                return fail(YUUKA_ERR_DEVICE, "hipEventRecord: %s", hip_error(err));
            }
        }
        return YUUKA_OK;
    });
}

} // extern "C"
