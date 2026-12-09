// Shared bridge helpers: error reporting and the shape/range checks that more
// than one operator family validates with.
//
// No anonymous namespace: the family translation units link against these
// functions, and the shared library is built with hidden visibility.
#include "bridge_internal.h"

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

// set_error stores the message of a void entry point that cannot return a
// status. Those entry points are destructors, so the store must not throw: a
// failed allocation drops the message instead of letting a C++ exception cross
// the C boundary.
void set_error(const char * format, ...) noexcept {
    char buffer[512];
    va_list args;
    va_start(args, format);
    std::vsnprintf(buffer, sizeof(buffer), format, args);
    va_end(args);
    try {
        g_last_error = buffer;
    } catch (...) {
    }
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

uint64_t paged_blocks(uint64_t capacity, uint64_t block_size) {
    return (capacity + block_size - 1) / block_size;
}

