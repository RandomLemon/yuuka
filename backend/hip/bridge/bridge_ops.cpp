// Single-row operator family: norm, RoPE, elementwise, embedding, cast, and
// dequantize.
#include "bridge_internal.h"

#include "yuuka_kernels.h"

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
    const bool iq = dtype == YUUKA_DTYPE_IQ2_XXS || dtype == YUUKA_DTYPE_IQ2_XS ||
                    dtype == YUUKA_DTYPE_IQ2_S || dtype == YUUKA_DTYPE_IQ3_S ||
                    dtype == YUUKA_DTYPE_IQ3_XXS || dtype == YUUKA_DTYPE_IQ1_M ||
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

// Legacy single-token operators share the plan ABI with the chunked and paged
// families. Validate their dimensions and buffer ranges before append so an
// undersized plan cannot reach execution.
yuuka_status validate_rmsnorm_plan_op(const yuuka_op & op) {
    if (!float_finite(op.f[0])) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "RMSNorm epsilon must be finite");
    }
    const uint64_t count = op.n[0];
    if (count == 0 || count > uint64_t(INT64_MAX)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid RMSNorm size");
    }
    // The kernel uses float4 loads/stores whenever n%4==0 (including weight).
    const uint64_t alignment = (count % 4 == 0) ? 16 : 4;
    uint64_t bytes = 0;
    if (!checked_float_bytes(count, &bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "RMSNorm size overflow");
    }
    // Exact in-place (same buffer and offset) is safe in rmsnorm_f32_kernel
    // because reduction barriers precede writes and each thread reads its
    // element before writing it; partial overlap stays rejected.
    const span_spec specs[] = {{0, bytes, alignment, false},
                               {1, bytes, alignment, false},
                               {2, bytes, alignment, true}};
    slot_pair exact_inplace[2];
    size_t allow_n = 0;
    if (op.buf[0] == op.buf[2] && op.off[0] == op.off[2]) {
        exact_inplace[allow_n++] = slot_pair{0, 2};
    }
    if (op.buf[1] == op.buf[2] && op.off[1] == op.off[2]) {
        exact_inplace[allow_n++] = slot_pair{1, 2};
    }
    return validate_op_spans(op, specs, 3, exact_inplace, allow_n);
}

yuuka_status validate_l2norm_plan_op(const yuuka_op & op) {
    const uint64_t heads = op.n[0];
    const uint64_t size = op.n[1];
    const uint64_t stride = op.n[2];
    if (heads == 0 || size == 0 || stride < size) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid L2Norm dimensions");
    }
    if (!float_finite(op.f[0])) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "L2Norm epsilon must be finite");
    }
    if (!float_finite(op.f[1])) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "L2Norm extra scale must be finite");
    }
    if (op.buf[0] == nullptr || op.buf[2] == nullptr) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "L2Norm buffer is null");
    }
    // The kernel addresses src + head*stride and dst + head*stride, so the
    // span a head touches is (heads-1)*stride + size, not heads*size. Sizing
    // the span as heads*size accepted a stride the kernel then walked past.
    for (int slot : {0, 2}) {
        if (!range_elements(op.buf[slot], op.off[slot], heads, stride, size)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "L2Norm buffer %d does not cover %llu heads of %llu at stride %llu",
                        slot, static_cast<unsigned long long>(heads),
                        static_cast<unsigned long long>(size),
                        static_cast<unsigned long long>(stride));
        }
    }
    return YUUKA_OK;
}

yuuka_status validate_gated_rmsnorm_plan_op(const yuuka_op & op) {
    if (!float_finite(op.f[0])) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "gated RMSNorm epsilon must be finite");
    }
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
    if (!float_finite(op.f[0])) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "head RMSNorm epsilon must be finite");
    }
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
    if (!float_finite(op.f[0])) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "RoPE base must be finite");
    }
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
    if (rows == 0 || vocab == 0 || rows > INT32_MAX || vocab > INT32_MAX) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid argmax dimensions or int32 overflow");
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
    return validate_op_spans(op, {{0, logits_bytes, 4, false},
                                  {1, row_bytes, 4, true},
                                  {2, row_bytes, 4, true, true}});
}

yuuka_status dispatch_cast_f16(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka::launch_cast_f32_to_f16(
        op_ptr<void>(op, 1), op_ptr<const float>(op, 0), op.n[0], stream);
    return YUUKA_OK;
}

yuuka_status dispatch_cast_bf16(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka::launch_cast_f32_to_bf16(
                    op_ptr<void>(op, 1), op_ptr<const float>(op, 0), op.n[0], stream);
                return YUUKA_OK;
}

yuuka_status dispatch_dequant_f16(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka::launch_dequant_f16(op_ptr<void>(op, 1), op_ptr<const void>(op, 0),
                              op.n[0], op.n[1], op.u[0], stream);
    return YUUKA_OK;
}

yuuka_status dispatch_rmsnorm(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    auto * dst = op_ptr<float>(op, 2);
    const auto * src = op_ptr<const float>(op, 0);
    const auto * weight = op_ptr<const float>(op, 1);
    yuuka::launch_rmsnorm_f32(dst, src, weight, int64_t(op.n[0]), op.f[0], stream);
    return YUUKA_OK;
}

yuuka_status dispatch_l2norm(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka::launch_l2norm_heads_f32(
        op_ptr<float>(op, 2), op_ptr<const float>(op, 0),
        int(op.n[0]), int64_t(op.n[1]), int64_t(op.n[2]),
        op.f[0], op.f[1], stream);
    return YUUKA_OK;
}

yuuka_status dispatch_gated_rmsnorm(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka::launch_gated_rmsnorm_heads_f32(
        op_ptr<float>(op, 3), op_ptr<const float>(op, 0),
        op_ptr<const float>(op, 1), op_ptr<const float>(op, 2),
        int(op.n[1]), int64_t(op.n[0]), int64_t(op.n[2]),
        op.f[0], op.u[0], stream);
    return YUUKA_OK;
}

yuuka_status dispatch_rmsnorm_heads(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka::launch_rmsnorm_heads_f32(
        op_ptr<float>(op, 2), op_ptr<const float>(op, 0),
        op_ptr<const float>(op, 1), int(op.n[1]), int64_t(op.n[0]),
        int64_t(op.n[2]), op.f[0], stream);
    return YUUKA_OK;
}

yuuka_status dispatch_rope(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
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

yuuka_status dispatch_silu_mul(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    if ((op.flags & YUUKA_OP_FLAG_SILU_OUT_F16) != 0) {
        yuuka::launch_silu_mul_f16(op_ptr<void>(op, 2),
                                   op_ptr<const float>(op, 0),
                                   op_ptr<const float>(op, 1),
                                   int64_t(op.n[0]), stream);
    } else {
        yuuka::launch_silu_mul_f32(op_ptr<float>(op, 2),
                                   op_ptr<const float>(op, 0),
                                   op_ptr<const float>(op, 1),
                                   int64_t(op.n[0]), stream);
    }
    return YUUKA_OK;
}

yuuka_status dispatch_add(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka::launch_add_f32_buffers(op_ptr<float>(op, 0),
                                              op_ptr<const float>(op, 1),
                                              int64_t(op.n[0]), stream);
                return YUUKA_OK;
}

yuuka_status dispatch_copy(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka::launch_copy_f32(op_ptr<float>(op, 0),
                                       op_ptr<const float>(op, 1),
                                       int64_t(op.n[0]), stream);
                return YUUKA_OK;
}

yuuka_status dispatch_scale(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka::launch_scale_f32(op_ptr<float>(op, 0),
                                        int64_t(op.n[0]), op.f[0], stream);
                return YUUKA_OK;
}

yuuka_status validate_dynamic_advance(const yuuka_op * op, bool gfx1151) {
    (void)gfx1151;
    if (op->n[0] == 0 || op->n[0] > UINT32_MAX ||
        (op->flags & ~YUUKA_OP_FLAG_TAIL) != 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "dynamic advance needs a nonzero uint32 delta and no extraneous flags");
    }
    for (int i = 0; i < YUUKA_OP_BUF_SLOTS; ++i) {
        if (op->buf[i] != nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "dynamic advance has no buffer slots");
        }
    }
    return YUUKA_OK;
}

yuuka_status dispatch_dynamic_advance(const yuuka_op & op, const OpContext & ctx) {
    if (ctx.dynamic == nullptr) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "dynamic advance requires a captured graph parameter buffer");
    }
    const hipError_t error = yuuka::launch_dynamic_advance_f32(
        const_cast<int32_t *>(ctx.dynamic), static_cast<uint32_t>(op.n[0]),
        ctx.owner->stream);
    if (error != hipSuccess) {
        return fail(YUUKA_ERR_DEVICE, "dynamic advance: %s", hip_error(error));
    }
    return YUUKA_OK;
}

yuuka_status dispatch_argmax(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka::launch_argmax_f32(op_ptr<const float>(op, 0), op_ptr<int32_t>(op, 1),
                                         op_ptr<float>(op, 2), int(op.n[0]), int(op.n[1]),
                                         stream);
                return YUUKA_OK;
}

yuuka_status dispatch_embedding(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    const int32_t token = ctx.token;
    const int32_t * dynamic = ctx.dynamic;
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

yuuka_status validate_embedding(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_embedding_plan_op(*op);
}

yuuka_status validate_cast_f16(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_cast_plan_op(*op);
}

yuuka_status validate_cast_bf16(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    status = validate_cast_plan_op(*op);
                    if (status == YUUKA_OK) {
                        status = validate_plan_spans(*op, {{op->n[0] * 4, 4}, {op->n[0] * 2, 2, true}});
                    }
                    return status;
}

yuuka_status validate_dequant_f16(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_dequant_plan_op(*op);
}

yuuka_status validate_rmsnorm(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_rmsnorm_plan_op(*op);
}

yuuka_status validate_l2norm(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_l2norm_plan_op(*op);
}

yuuka_status validate_gated_rmsnorm(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_gated_rmsnorm_plan_op(*op);
}

yuuka_status validate_rmsnorm_heads(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_rmsnorm_heads_plan_op(*op);
}

yuuka_status validate_rope(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_rope_plan_op(*op);
}

yuuka_status validate_silu_mul(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    const bool out_f16 = (op->flags & YUUKA_OP_FLAG_SILU_OUT_F16) != 0;
    if ((op->flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_SILU_OUT_F16)) != 0) {
        return fail(YUUKA_ERR_UNSUPPORTED, "silu_mul plan flags are not supported");
    }
    if (!out_f16) {
        status = validate_elementwise_plan_op(*op, 3);
        return status;
    }
    if (op->n[0] == 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid elementwise size");
    }
    for (int i = 0; i < 3; ++i) {
        if (op->buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "elementwise buffer %d is null", i);
        }
    }
    uint64_t f32_bytes = 0;
    uint64_t f16_bytes = 0;
    if (!checked_float_bytes(op->n[0], &f32_bytes) ||
        __builtin_mul_overflow(op->n[0], uint64_t(sizeof(uint16_t)), &f16_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "elementwise dimensions overflow");
    }
    if (!buffer_range_ok(op->buf[0], op->off[0], f32_bytes) ||
        !buffer_range_ok(op->buf[1], op->off[1], f32_bytes) ||
        !buffer_range_ok(op->buf[2], op->off[2], f16_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "silu F16 buffer is too small");
    }
    if (op->off[0] % 4 != 0 || op->off[1] % 4 != 0 || op->off[2] % 2 != 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "silu F16 buffer offset is unaligned");
    }
    return YUUKA_OK;
}

yuuka_status validate_add(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_elementwise_plan_op(*op, 2);
}

yuuka_status validate_scale(const yuuka_op * op, bool /*gfx1151*/) {
    // The scale multiplies an accumulator, so any finite value is meaningful;
    // a NaN or an infinity is not.
    if (!float_finite(op->f[0])) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "scale must be finite");
    }
    return validate_elementwise_plan_op(*op, 1);
}

yuuka_status validate_argmax(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_argmax_plan_op(*op);
}


// Route selectors on RMSNORM, RMSNORM_HEADS, ROPE, and EMBEDDING: each generic
// form handles one token and its batch route handles a chunk of rows.
yuuka_status validate_rmsnorm_route(const yuuka_op * op, bool gfx1151) {
    switch (op->route) {
        case YUUKA_ROUTE_DEFAULT: return validate_rmsnorm(op, gfx1151);
        case YUUKA_ROUTE_RMSNORM_BATCH: return validate_rmsnorm_batch(op, gfx1151);
        default:
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown RMSNORM route %u", op->route);
    }
}

yuuka_status dispatch_rmsnorm_route(const yuuka_op & op, const OpContext & ctx) {
    switch (op.route) {
        case YUUKA_ROUTE_DEFAULT: return dispatch_rmsnorm(op, ctx);
        case YUUKA_ROUTE_RMSNORM_BATCH: return dispatch_rmsnorm_batch(op, ctx);
        default:
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown RMSNORM route %u", op.route);
    }
}

yuuka_status validate_rmsnorm_heads_route(const yuuka_op * op, bool gfx1151) {
    switch (op->route) {
        case YUUKA_ROUTE_DEFAULT: return validate_rmsnorm_heads(op, gfx1151);
        case YUUKA_ROUTE_RMSNORM_HEADS_BATCH: return validate_rmsnorm_heads_batch(op, gfx1151);
        default:
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown RMSNORM_HEADS route %u", op->route);
    }
}

yuuka_status dispatch_rmsnorm_heads_route(const yuuka_op & op, const OpContext & ctx) {
    switch (op.route) {
        case YUUKA_ROUTE_DEFAULT: return dispatch_rmsnorm_heads(op, ctx);
        case YUUKA_ROUTE_RMSNORM_HEADS_BATCH: return dispatch_rmsnorm_heads_batch(op, ctx);
        default:
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown RMSNORM_HEADS route %u", op.route);
    }
}

yuuka_status validate_rope_route(const yuuka_op * op, bool gfx1151) {
    switch (op->route) {
        case YUUKA_ROUTE_DEFAULT: return validate_rope(op, gfx1151);
        case YUUKA_ROUTE_ROPE_BATCH: return validate_rope_batch(op, gfx1151);
        default:
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown ROPE route %u", op->route);
    }
}

yuuka_status dispatch_rope_route(const yuuka_op & op, const OpContext & ctx) {
    switch (op.route) {
        case YUUKA_ROUTE_DEFAULT: return dispatch_rope(op, ctx);
        case YUUKA_ROUTE_ROPE_BATCH: return dispatch_rope_batch(op, ctx);
        default:
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown ROPE route %u", op.route);
    }
}

yuuka_status validate_embedding_route(const yuuka_op * op, bool gfx1151) {
    switch (op->route) {
        case YUUKA_ROUTE_DEFAULT: return validate_embedding(op, gfx1151);
        case YUUKA_ROUTE_EMBEDDING_BATCH: return validate_embedding_batch(op, gfx1151);
        default:
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown EMBEDDING route %u", op->route);
    }
}

yuuka_status dispatch_embedding_route(const yuuka_op & op, const OpContext & ctx) {
    switch (op.route) {
        case YUUKA_ROUTE_DEFAULT: return dispatch_embedding(op, ctx);
        case YUUKA_ROUTE_EMBEDDING_BATCH: return dispatch_embedding_batch(op, ctx);
        default:
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown EMBEDDING route %u", op.route);
    }
}
