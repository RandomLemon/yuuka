// Shared bridge helpers: error reporting and the shape/range checks that more
// than one operator family validates with.
//
// No anonymous namespace: the family translation units link against these
// functions, and the shared library is built with hidden visibility.
#include "bridge_internal.h"

#include "op_field_attrs.h"
#include "op_schema_gen.h"
#include "quant_traits.h"

#include <cmath>

thread_local std::string g_last_error;

namespace {

// store_last_error never lets a failed std::string allocation escape across
// the C boundary; on allocation failure the previous message stays in place.
void store_last_error(const char * message) noexcept {
    try {
        g_last_error = message != nullptr ? message : "";
    } catch (...) {
    }
}

} // namespace

yuuka_status fail(yuuka_status status, const char * format, ...) noexcept {
    char buffer[512];
    va_list args;
    va_start(args, format);
    std::vsnprintf(buffer, sizeof(buffer), format != nullptr ? format : "", args);
    va_end(args);
    store_last_error(buffer);
    return status;
}

// set_error is the printf-style error helper for paths that do not return a
// status directly; it shares the non-throwing message store of fail.
void set_error(const char * format, ...) noexcept {
    char buffer[512];
    va_list args;
    va_start(args, format);
    std::vsnprintf(buffer, sizeof(buffer), format != nullptr ? format : "", args);
    va_end(args);
    store_last_error(buffer);
}

const char * hip_error(hipError_t err) {
    return hipGetErrorString(err);
}

bool is_gfx1151(const char * arch) {
    return std::strncmp(arch, "gfx1151", 7) == 0 && (arch[7] == '\0' || arch[7] == ':');
}

bool check_gemv_shapes(uint64_t n_in, uint32_t dtype) {
    const yuuka::QuantTrait * trait = yuuka::quant_trait(dtype);
    if (trait == nullptr || !trait->hip_dense || trait->dense_k_align <= 0) {
        return false;
    }
    // A zero width is not a matvec shape even though every block alignment
    // divides it; the planners used to reject it before submission.
    if (n_in == 0) {
        return false;
    }
    if (trait->dense_k_align == 1) {
        return true;
    }
    return n_in % static_cast<uint64_t>(trait->dense_k_align) == 0;
}

bool checked_row_bytes(uint64_t n_in, uint32_t dtype, uint64_t * out) {
    const yuuka::QuantTrait * trait = yuuka::quant_trait(dtype);
    if (trait == nullptr || !trait->hip_dense || trait->block_elements <= 0 ||
        trait->block_bytes <= 0) {
        return false;
    }
    const uint64_t blocks = n_in / static_cast<uint64_t>(trait->block_elements);
    return !__builtin_mul_overflow(blocks, static_cast<uint64_t>(trait->block_bytes), out);
}

// moe_iq_dtype_status classifies the Q8_1 expert route's dtype and width rule
// for one width. The route serves the IQ codebooks the MoE kernels decode,
// whose rows hold 256-value blocks, so a dtype it cannot decode is unsupported
// while a decodable dtype whose width violates the block alignment of its K or
// N side is an invalid argument. Callers test the dtype before the width so an
// undecodable dtype keeps reporting unsupported even when the width is also
// misaligned.
MoeIqStatus moe_iq_dtype_status(uint64_t n_in, uint32_t dtype) {
    const yuuka::QuantTrait * trait = yuuka::quant_trait(dtype);
    if (trait == nullptr || !trait->moe_dp4a || trait->moe_dp4a_k_align <= 0 ||
        trait->moe_dp4a_n_align <= 0) {
        return MoeIqStatus::Unsupported;
    }
    if (n_in % static_cast<uint64_t>(trait->moe_dp4a_k_align) != 0 ||
        n_in % static_cast<uint64_t>(trait->moe_dp4a_n_align) != 0) {
        return MoeIqStatus::Misaligned;
    }
    return MoeIqStatus::Ok;
}

// check_moe_dtype reports whether the MoE expert kernels decode a dtype. It
// accepts the general matvec dtypes plus the IQ2/IQ3 codebooks, which only the
// MoE kernels and yuuka_dequant_f16 read; general GEMV, GEMM, and LM-head
// validation keeps using check_gemv_shapes so those paths stay closed.
bool check_moe_dtype(uint64_t n_in, uint32_t dtype) {
    const yuuka::QuantTrait * trait = yuuka::quant_trait(dtype);
    return trait != nullptr && trait->hip_moe && trait->moe_k_align > 0 &&
           n_in % static_cast<uint64_t>(trait->moe_k_align) == 0;
}

// moe_row_bytes returns the packed byte stride of one expert weight row. It
// mirrors checked_row_bytes and adds the 56, 66, 74, 82, 98, and 110 byte IQ blocks.
bool moe_row_bytes(uint64_t n_in, uint32_t dtype, uint64_t * out) {
    const yuuka::QuantTrait * trait = yuuka::quant_trait(dtype);
    if (trait == nullptr || !trait->hip_moe || trait->block_elements <= 0 ||
        trait->block_bytes <= 0) {
        return false;
    }
    const uint64_t blocks = n_in / static_cast<uint64_t>(trait->block_elements);
    return !__builtin_mul_overflow(blocks, static_cast<uint64_t>(trait->block_bytes), out);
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
    // ptr == nullptr handles (including test null-handle stand-ins) have no
    // live allocation to release; never read released on them.
    if (buf == nullptr) {
        return false;
    }
    if (buf->ptr != nullptr && buf->released.load(std::memory_order_acquire)) {
        return false;
    }
    return offset <= buf->bytes && bytes <= buf->bytes - offset;
}

yuuka_status check_event_stream(const yuuka_event * ev, const yuuka_stream * stream) {
    if (ev == nullptr || stream == nullptr) {
        return YUUKA_OK;
    }
    if (ev->device_index >= 0 && stream->device_index >= 0 &&
        ev->device_index != stream->device_index) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "completion event and stream belong to different devices");
    }
    return YUUKA_OK;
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

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t * out) noexcept {
    return !__builtin_mul_overflow(a, b, out);
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t * out) noexcept {
    return !__builtin_add_overflow(a, b, out);
}

yuuka_status validate_op_spans(const yuuka_op & op, const span_spec * specs, size_t count,
                               std::initializer_list<slot_pair> allowed_aliases) {
    return validate_op_spans(op, specs, count, allowed_aliases.begin(),
                             allowed_aliases.size());
}

yuuka_status validate_op_spans(const yuuka_op & op, const span_spec * specs, size_t count,
                               const slot_pair * allowed_aliases, size_t allowed_count) {
    if (specs == nullptr && count != 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "span spec array is null");
    }
    uint64_t starts[YUUKA_OP_BUF_SLOTS] = {};
    uint64_t ends[YUUKA_OP_BUF_SLOTS] = {};
    bool present[YUUKA_OP_BUF_SLOTS] = {};
    bool writable[YUUKA_OP_BUF_SLOTS] = {};

    for (size_t s = 0; s < count; ++s) {
        const span_spec & sp = specs[s];
        if (sp.slot < 0 || sp.slot >= YUUKA_OP_BUF_SLOTS || sp.alignment == 0) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "op %u invalid span spec slot", op.code);
        }
        if (op.buf[sp.slot] == nullptr) {
            if (sp.optional) {
                continue;
            }
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "op %u buffer %d is null", op.code, sp.slot);
        }
        if (!aligned_op_range(op, sp.slot, sp.bytes, sp.alignment)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "op %u buffer %d range or alignment is invalid", op.code, sp.slot);
        }
        // aligned_op_range proves sp.bytes <= bytes - off, so off + bytes
        // cannot overflow uint64_t.
        present[sp.slot] = true;
        writable[sp.slot] = sp.writable;
        starts[sp.slot] = op.off[sp.slot];
        ends[sp.slot] = op.off[sp.slot] + sp.bytes;
    }

    auto alias_allowed = [&](int a, int b) {
        for (size_t p = 0; p < allowed_count; ++p) {
            const int pa = allowed_aliases[p].a;
            const int pb = allowed_aliases[p].b;
            if ((pa == a && pb == b) || (pa == b && pb == a)) {
                return true;
            }
        }
        return false;
    };

    for (size_t a = 0; a < count; ++a) {
        const int sa = specs[a].slot;
        if (!present[sa]) {
            continue;
        }
        for (size_t b = a + 1; b < count; ++b) {
            const int sb = specs[b].slot;
            if (!present[sb] || sa == sb) {
                continue;
            }
            if (!writable[sa] && !writable[sb]) {
                continue;
            }
            if (starts[sa] == ends[sa] || starts[sb] == ends[sb]) {
                continue; // zero-byte span touches nothing
            }
            if (op.buf[sa] == op.buf[sb] && starts[sa] < ends[sb] && starts[sb] < ends[sa]) {
                if (alias_allowed(sa, sb)) {
                    continue;
                }
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "op %u writable buffers %d and %d overlap", op.code, sa, sb);
            }
        }
    }
    return YUUKA_OK;
}

yuuka_status validate_op_spans(const yuuka_op & op, std::initializer_list<span_spec> specs,
                               std::initializer_list<slot_pair> allowed_aliases) {
    return validate_op_spans(op, specs.begin(), specs.size(), allowed_aliases);
}

yuuka_status validate_plan_spans(const yuuka_op & op, std::initializer_list<plan_span> spans) {
    if (spans.size() > YUUKA_OP_BUF_SLOTS) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "too many plan spans for op %u", op.code);
    }
    span_spec specs[YUUKA_OP_BUF_SLOTS];
    size_t i = 0;
    for (const plan_span & sp : spans) {
        specs[i] = span_spec{int(i), sp.bytes, sp.alignment, sp.writable, sp.optional};
        ++i;
    }
    return validate_op_spans(op, specs, spans.size());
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

// float_finite is the shared precondition for the float op fields a kernel
// consumes. Validators apply it to every f[] slot their dispatcher reads, so a
// NaN or an infinity fails at yuuka_plan_add instead of inside a kernel. The
// value's range is deliberately not constrained: epsilons and RoPE bases come
// from model metadata and may legitimately be zero, and a range check here
// would preempt the more specific validation a caller needs to see.
bool float_finite(float value) {
    return std::isfinite(value);
}

// check_op_field_attr applies one declared per-field encoding attribute. The
// rules live in op_field_attrs.h; this maps a violation to a status and a
// message.
yuuka_status check_op_field_attr(const yuuka_op & op, const yuuka::OpFieldAttrDesc & attr) {
    switch (yuuka::op_field_attr_violation(op, attr)) {
    case yuuka::OpFieldAttrViolation::None:
        return YUUKA_OK;
    case yuuka::OpFieldAttrViolation::RequiredSentinel:
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "op %u route %u field %s is required and may not carry its unset sentinel",
                    op.code, op.route, attr.name);
    case yuuka::OpFieldAttrViolation::NotFinite:
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "op %u route %u field %s is not finite",
                    op.code, op.route, attr.name);
    case yuuka::OpFieldAttrViolation::BelowMin:
    case yuuka::OpFieldAttrViolation::AboveMax:
        if (attr.block == 2u) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "op %u route %u field %s = %g is outside its declared range",
                        op.code, op.route, attr.name,
                        static_cast<double>(yuuka::op_field_attr_f_value(op, attr)));
        }
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "op %u route %u field %s = %llu is outside its declared range",
                    op.code, op.route, attr.name,
                    static_cast<unsigned long long>(yuuka::op_field_attr_u_value(op, attr)));
    }
    return YUUKA_OK;
}

yuuka_status check_op_field_attrs(const yuuka_op & op) {
    const yuuka::OpFieldAttrDesc * attr = nullptr;
    if (yuuka::op_field_attrs_violation(op, &attr) == yuuka::OpFieldAttrViolation::None) {
        return YUUKA_OK;
    }
    return check_op_field_attr(op, *attr);
}

uint64_t paged_blocks(uint64_t capacity, uint64_t block_size) {
    return (capacity + block_size - 1) / block_size;
}

