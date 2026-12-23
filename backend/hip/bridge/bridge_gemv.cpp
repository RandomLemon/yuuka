// Decode matvec family: GEMV, its batched and fused variants, LM head, and the
// Q8_1 quantizers.
#include "bridge_internal.h"

#include "quant_traits.h"
#include "yuuka_kernels.h"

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
    const bool tiled = (op.flags & YUUKA_OP_FLAG_Q8_TILED_OUT) != 0;
    if ((op.flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_Q8_TILED_OUT)) != 0) {
        return fail(YUUKA_ERR_UNSUPPORTED, "quantize q8_1 plan flags are not supported");
    }
    for (int i = 0; i < 3; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "quantize q8_1 buffer %d is null", i);
        }
    }
    if (!tiled) {
        return validate_q8_1_quantize(op.n[0], op.n[1], op.buf[0], op.off[0],
                                      op.buf[1], op.off[1], op.buf[2], op.off[2]);
    }
    const uint64_t n = op.n[0], batch = op.n[1];
    if (n == 0 || batch == 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "q8_1 dimensions must be positive");
    }
    if (n % 128 != 0) {
        return fail(YUUKA_ERR_UNSUPPORTED, "q8_1 width %llu is not a multiple of 128",
                    static_cast<unsigned long long>(n));
    }
    uint64_t elements = 0, input_bytes = 0, tiled_bytes = 0, scale_bytes = 0;
    if (__builtin_mul_overflow(n, batch, &elements) ||
        __builtin_mul_overflow(elements, uint64_t(sizeof(float)), &input_bytes) ||
        !yuuka_q8_tiled_bytes(batch, n, &tiled_bytes) ||
        __builtin_mul_overflow((n / 32) * uint64_t(2 * sizeof(float)), batch,
                               &scale_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "tiled q8_1 dimensions overflow");
    }
    return validate_plan_spans(op, {{input_bytes, 4}, {tiled_bytes, 16, true},
                                    {scale_bytes, 8}});
}

yuuka_status validate_silu_mul_quantize_plan_op(const yuuka_op & op) {
    const uint64_t n = op.n[0];
    const uint64_t rows = op.n[1];
    const bool tiled = (op.flags & YUUKA_OP_FLAG_Q8_TILED_OUT) != 0;
    if ((op.flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_Q8_TILED_OUT)) != 0) {
        return fail(YUUKA_ERR_UNSUPPORTED, "silu_mul_quant_q8_1 flags are not supported");
    }
    if (tiled) {
        for (int i = 0; i < 4; ++i) {
            if (op.buf[i] == nullptr) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "silu q8_1 buffer %d is null", i);
            }
        }
        if (n == 0 || rows == 0) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "silu q8_1 dimensions must be positive");
        }
        if (n % 128 != 0) {
            return fail(YUUKA_ERR_UNSUPPORTED, "silu q8_1 width %llu is not a multiple of 128",
                        static_cast<unsigned long long>(n));
        }
        uint64_t elements = 0, input_bytes = 0, tiled_bytes = 0, scale_bytes = 0;
        if (__builtin_mul_overflow(n, rows, &elements) ||
            __builtin_mul_overflow(elements, uint64_t(sizeof(float)), &input_bytes) ||
            !yuuka_q8_tiled_bytes(rows, n, &tiled_bytes) ||
            __builtin_mul_overflow((n / 32) * uint64_t(2 * sizeof(float)), rows,
                                   &scale_bytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "silu tiled q8_1 dimensions overflow");
        }
        return validate_plan_spans(op, {{input_bytes, 16}, {input_bytes, 16},
                                        {tiled_bytes, 16, true}, {scale_bytes, 8}});
    }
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
    const yuuka::QuantTrait * trait = yuuka::quant_trait(dtype);
    return trait != nullptr && trait->stream_k_align > 0 &&
           check_gemv_shapes(n_in, dtype) &&
           n_in % static_cast<uint64_t>(trait->stream_k_align) == 0;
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
    const uint64_t rows = op.n[3] == 0 ? 1 : op.n[3];
    const uint32_t epilogue = op.u[2];
    if (epilogue > 1) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "unknown gemv pair epilogue %u", epilogue);
    }
    if (rows < 1 || rows > 16) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "gemv pair row block %llu is outside 1..16",
                    static_cast<unsigned long long>(rows));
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
    if (rows > 1 && n_in % 16 != 0) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "multi-row gemv pair input width %llu is not a multiple of 16",
                    static_cast<unsigned long long>(n_in));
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
        __builtin_mul_overflow(n_in, rows, &input_bytes) ||
        __builtin_mul_overflow(input_bytes, uint64_t(sizeof(float)), &input_bytes) ||
        __builtin_mul_overflow(n_out_a, rows, &output_bytes_a) ||
        __builtin_mul_overflow(output_bytes_a, uint64_t(sizeof(float)), &output_bytes_a) ||
        __builtin_mul_overflow(n_out_b, rows, &output_bytes_b) ||
        __builtin_mul_overflow(output_bytes_b, uint64_t(sizeof(float)), &output_bytes_b)) {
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
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid prefill narrow pair dimensions");
    }
    if (op.route != YUUKA_ROUTE_DEFAULT && op.route != YUUKA_ROUTE_PREFILL_PAIR_WIDE) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unknown prefill narrow pair route %u", op.route);
    }
    const yuuka::QuantTrait * trait = yuuka::quant_trait(op.u[0]);
    if (op.u[0] != op.u[1] || trait == nullptr || !trait->hip_dense ||
        !(trait->decode == yuuka::QuantDecode::Q8 || trait->decode == yuuka::QuantDecode::Dense ||
          trait->decode == yuuka::QuantDecode::KQuant || trait->decode == yuuka::QuantDecode::IQ4) ||
        width % 32 != 0 || width % static_cast<uint64_t>(trait->dense_k_align) != 0 ||
        rank % 16 != 0) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "prefill narrow pair needs equal dense weights, width aligned to the dtype and rank divisible by 16");
    }
    if (op.route == YUUKA_ROUTE_PREFILL_PAIR_WIDE && rank % 32 != 0) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "wide prefill narrow pair needs rank divisible by 32");
    }
    uint64_t row_bytes = 0;
    uint64_t weight_bytes = 0;
    if (!checked_row_bytes(width, op.u[0], &row_bytes) ||
        __builtin_mul_overflow(row_bytes, rank, &weight_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "prefill narrow pair dimensions overflow");
    }
    const uint64_t out_bytes = rows * rank * sizeof(float);
    const uint64_t weight_align =
        op.u[0] == YUUKA_DTYPE_Q4_K || op.u[0] == YUUKA_DTYPE_Q5_K ? 16 : 2;
    const uint64_t bytes[] = {weight_bytes, weight_bytes, rows * width * sizeof(float),
                              out_bytes, out_bytes};
    const uint64_t align[] = {weight_align, weight_align, 16, 4, 4};
    for (int i = 0; i < 5; ++i) {
        if (op.off[i] % align[i] != 0 || !buffer_range_ok(op.buf[i], op.off[i], bytes[i])) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "invalid prefill narrow pair buffer %d range or alignment", i);
        }
    }
    for (int dst = 3; dst < 5; ++dst) {
        for (int src = 0; src < dst; ++src) {
            if (op.buf[src] == op.buf[dst] && op.off[src] < op.off[dst] + bytes[dst] &&
                op.off[dst] < op.off[src] + bytes[src]) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "prefill narrow pair output overlaps buffer %d", src);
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
    const yuuka::QuantTrait * trait = yuuka::quant_trait(dtype);
    const bool k_quant = trait != nullptr && trait->int8_matvec;
    if (!k_quant) {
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

yuuka_status dispatch_gemv(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_status status = launch_gemv_dispatch(op, stream);
    if (status != YUUKA_OK) {
        return status;
    }
    return YUUKA_OK;
}

yuuka_status dispatch_lm_head(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_status status = launch_lm_head_dispatch(op, stream);
    if (status != YUUKA_OK) {
        return status;
    }
    return YUUKA_OK;
}

yuuka_status dispatch_lm_head_ws(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_status status = launch_lm_head_ws_dispatch(op, stream);
    if (status != YUUKA_OK) {
        return status;
    }
    return YUUKA_OK;
}

yuuka_status dispatch_gemv_q8_1(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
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

yuuka_status dispatch_gemv_batch(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_status status = launch_gemv_batch_dispatch(op, stream);
    if (status != YUUKA_OK) {
        return status;
    }
    return YUUKA_OK;
}

yuuka_status dispatch_quant_q8_1(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    if ((op.flags & YUUKA_OP_FLAG_Q8_TILED_OUT) != 0) {
        yuuka::launch_quantize_q8_1_tiled(op_ptr<void>(op, 1),
                                          op_ptr<const float>(op, 0), op.n[0],
                                          op.n[1], stream);
    } else {
        yuuka::launch_quantize_q8_1(op_ptr<void>(op, 1), op_ptr<void>(op, 2),
                                    op_ptr<const float>(op, 0), op.n[0], op.n[1],
                                    stream);
    }
    return YUUKA_OK;
}

yuuka_status dispatch_silu_mul_quant_q8_1(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    if ((op.flags & YUUKA_OP_FLAG_Q8_TILED_OUT) != 0) {
        yuuka::launch_silu_mul_quantize_q8_1_tiled(
            op_ptr<void>(op, 2), op_ptr<const float>(op, 0),
            op_ptr<const float>(op, 1), op.n[0], op.n[1], stream);
    } else {
        yuuka::launch_silu_mul_quantize_q8_1(
            op_ptr<void>(op, 2), op_ptr<void>(op, 3), op_ptr<const float>(op, 0),
            op_ptr<const float>(op, 1), op.n[0], op.n[1], stream);
    }
    return YUUKA_OK;
}

yuuka_status dispatch_gemv_residual(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka::launch_lm_head_residual_f32out(op_ptr<float>(op, 2),
                                                      op_ptr<const float>(op, 1),
                                                      op_ptr<const void>(op, 0),
                                                      op_ptr<const float>(op, 3),
                                                      op.n[0], op.n[1], op.n[2], op.u[0],
                                                      stream);
                return YUUKA_OK;
}

yuuka_status dispatch_gemv_pair(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    if (op.n[3] > 1) {
        yuuka::launch_lm_head_pair_rows_f32out(
            op_ptr<float>(op, 3), op_ptr<float>(op, 4), op_ptr<const float>(op, 2),
            op_ptr<const void>(op, 0), op_ptr<const void>(op, 1), op.n[0],
            op.n[1], op.n[2], op.n[3], op.u[0], int(op.u[2]), stream);
        return YUUKA_OK;
    }
    yuuka::launch_lm_head_pair_f32out(op_ptr<float>(op, 3),
                                                  op_ptr<float>(op, 4),
                                                  op_ptr<const float>(op, 2),
                                                  op_ptr<const void>(op, 0),
                                                  op_ptr<const void>(op, 1), op.n[0],
                                                  op.n[1], op.n[2], op.u[0],
                                                  int(op.u[2]), stream);
                return YUUKA_OK;
}

yuuka_status dispatch_prefill_q8_0_pair(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka::launch_prefill_narrow_pair(
        op_ptr<float>(op, 3), op_ptr<float>(op, 4), op_ptr<const float>(op, 2),
        op_ptr<const void>(op, 0), op_ptr<const void>(op, 1),
        op.n[0], op.n[1], op.n[2], op.u[0], op.route, stream);
                return YUUKA_OK;
}

yuuka_status validate_gemv(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    status = validate_gemv_plan_op(*op, false);
                    return status;
}

yuuka_status validate_gemv_batch(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    status = validate_gemv_plan_op(*op, true);
                    return status;
}

yuuka_status validate_quant_q8_1(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    status = validate_quantize_plan_op(*op);
                    return status;
}

yuuka_status validate_silu_mul_quant_q8_1(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    status = validate_silu_mul_quantize_plan_op(*op);
                    return status;
}

yuuka_status validate_lm_head(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    status = validate_lm_head_plan_op(*op);
                    return status;
}

yuuka_status validate_lm_head_ws(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    status = validate_lm_head_ws_plan_op(*op);
                    return status;
}

yuuka_status validate_gemv_q8_1(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    status = validate_gemv_i8_plan_op(*op);
                    return status;
}

yuuka_status validate_gemv_residual(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    status = validate_gemv_residual_plan_op(*op);
                    return status;
}

yuuka_status validate_gemv_pair(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    status = validate_gemv_pair_plan_op(*op);
                    return status;
}

yuuka_status validate_prefill_q8_0_pair(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    if (!gfx1151) {
                        return fail(YUUKA_ERR_UNSUPPORTED, "prefill narrow pair requires gfx1151");
                    }
                    status = validate_prefill_q8_0_pair(*op);
                    return status;
}


// Route selectors on LM_HEAD: the streaming and wide-streaming forms share the
// opcode and differ only in the launch strategy.
yuuka_status validate_lm_head_route(const yuuka_op * op, bool gfx1151) {
    switch (op->route) {
        case YUUKA_ROUTE_LM_HEAD_STREAMING: return validate_lm_head(op, gfx1151);
        case YUUKA_ROUTE_LM_HEAD_WIDE: return validate_lm_head_ws(op, gfx1151);
        default:
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown LM_HEAD route %u", op->route);
    }
}

yuuka_status dispatch_lm_head_route(const yuuka_op & op, const OpContext & ctx) {
    switch (op.route) {
        case YUUKA_ROUTE_LM_HEAD_STREAMING: return dispatch_lm_head(op, ctx);
        case YUUKA_ROUTE_LM_HEAD_WIDE: return dispatch_lm_head_ws(op, ctx);
        default:
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown LM_HEAD route %u", op.route);
    }
}

// Route selector on GEMV: the one-row matvec and the up-to-16-row form share the
// opcode, the validator, and the packed weight layout.
yuuka_status validate_gemv_route(const yuuka_op * op, bool gfx1151) {
    switch (op->route) {
        case YUUKA_ROUTE_DEFAULT: return validate_gemv(op, gfx1151);
        case YUUKA_ROUTE_GEMV_BATCH: return validate_gemv_batch(op, gfx1151);
        default:
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown GEMV route %u", op->route);
    }
}

yuuka_status dispatch_gemv_route(const yuuka_op & op, const OpContext & ctx) {
    switch (op.route) {
        case YUUKA_ROUTE_DEFAULT: return dispatch_gemv(op, ctx);
        case YUUKA_ROUTE_GEMV_BATCH: return dispatch_gemv_batch(op, ctx);
        default:
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown GEMV route %u", op.route);
    }
}
