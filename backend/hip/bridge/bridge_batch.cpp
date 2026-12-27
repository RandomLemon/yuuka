// Chunked-prefill batch operators: batched norm, heads, RoPE, KV write,
// attention prefill, and the recurrent chunk.
#include "bridge_internal.h"

#include "yuuka_kernels.h"

yuuka_status validate_batch_norm_plan_op(const yuuka_op & op) {
    if (!float_finite(op.f[0])) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "batch RMSNorm epsilon must be finite");
    }
    const uint64_t cols = op.n[0];
    const uint64_t rows = op.n[1];
    const uint64_t src_stride = op.n[2];
    const uint64_t dst_stride = op.n[3];
    if (cols == 0 || rows == 0 || src_stride < cols || dst_stride < cols ||
        cols > INT32_MAX || rows > INT32_MAX || src_stride > INT32_MAX || dst_stride > INT32_MAX) {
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
        !aligned_op_range(op, 1, weight_bytes, 4)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "batch norm weight is too small or unaligned");
    }
    return YUUKA_OK;
}

yuuka_status validate_batch_heads_plan_op(const yuuka_op & op) {
    if (!float_finite(op.f[0])) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "batch head RMSNorm epsilon must be finite");
    }
    const uint64_t size = op.n[0];
    const uint64_t heads = op.n[1];
    const uint64_t stride = op.n[2];
    const uint64_t rows = op.n[3];
    uint64_t row_width = 0;
    if (size == 0 || heads == 0 || rows == 0 || stride < size ||
        size > INT32_MAX || heads > INT32_MAX || stride > INT32_MAX || rows > INT32_MAX ||
        !checked_mul_u64(heads, stride, &row_width)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid head norm dimensions");
    }
    if (op.buf[0] == nullptr || op.buf[1] == nullptr || op.buf[2] == nullptr) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "head norm buffer is null");
    }
    if (!range_elements(op.buf[0], op.off[0], rows, row_width, row_width) ||
        !range_elements(op.buf[2], op.off[2], rows, row_width, row_width)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "head norm buffer is too small");
    }
    uint64_t weight_bytes = 0;
    if (__builtin_mul_overflow(size, uint64_t(sizeof(float)), &weight_bytes) ||
        !aligned_op_range(op, 1, weight_bytes, 4)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "head norm weight is too small or unaligned");
    }
    return YUUKA_OK;
}

yuuka_status validate_rope_batch_plan_op(const yuuka_op & op) {
    if (!float_finite(op.f[0])) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "batch RoPE base must be finite");
    }
    const uint64_t heads = op.n[0];
    const uint64_t stride = op.n[1];
    const uint64_t head_dim = op.n[2];
    const uint64_t rot_dim = op.n[3];
    const uint64_t rows = op.n[4];
    const uint64_t row_stride = op.n[5];
    uint64_t heads_stride = 0;
    if (heads == 0 || rows == 0 || rot_dim == 0 || rot_dim % 2 != 0 ||
        rot_dim > head_dim || stride < head_dim ||
        heads > INT32_MAX || stride > INT32_MAX || head_dim > INT32_MAX ||
        rot_dim > INT32_MAX || row_stride > INT32_MAX ||
        !checked_mul_u64(heads, stride, &heads_stride) || row_stride < heads_stride ||
        rows > INT32_MAX || op.u[0] > INT32_MAX || rows - 1 > uint64_t(INT32_MAX) - op.u[0]) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid batch RoPE dimensions");
    }
    if (rot_dim / 2 > 1024) {
        return fail(YUUKA_ERR_UNSUPPORTED, "batch RoPE rotation dimension is too large");
    }
    if (op.buf[0] == nullptr) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "batch RoPE buffer is null");
    }
    if (!range_elements(op.buf[0], op.off[0], rows, row_stride, heads_stride)) {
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
    if (!float_finite(op.f[0])) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "prefill attention scale must be finite");
    }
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
    const uint64_t q_stride = heads * 2 * head_dim;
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
    if (!float_finite(op.f[0])) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "recurrent chunk epsilon must be finite");
    }
    if (!float_finite(op.f[1])) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "recurrent chunk q scale must be finite");
    }
    if (op.route != YUUKA_ROUTE_DEFAULT && op.route != YUUKA_ROUTE_GDN_ROWSPLIT) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unknown recurrent chunk route %u", op.route);
    }
    if (op.u[1] > YUUKA_GATE_SIGMOID) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid recurrent chunk gate mode");
    }
    if (op.u[2] > 1 || op.u[3] != 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "recurrent chunk row-pair override u[2] must be 0 or 1 and u[3] zero");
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
    uint64_t gs = 0, expected_inner = 0, expected_conv = 0;
    if (rows == 0 || groups == 0 || heads == 0 || state == 0 || kernel < 2 ||
        kernel > INT32_MAX || rows > INT32_MAX || groups > INT32_MAX ||
        heads > INT32_MAX || state > INT32_MAX || conv_dim > INT32_MAX ||
        inner > INT32_MAX ||
        !checked_mul_u64(heads, state, &expected_inner) ||
        inner != expected_inner ||
        !checked_mul_u64(groups, state, &gs) ||
        !checked_mul_u64(gs, uint64_t(2), &gs) ||
        !checked_add_u64(gs, expected_inner, &expected_conv) ||
        conv_dim != expected_conv ||
        (state & (state - 1)) != 0 || state > 1024) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid recurrent chunk dimensions");
    }
    if (op.route == YUUKA_ROUTE_GDN_ROWSPLIT) {
        if (state != 128) {
            return fail(YUUKA_ERR_UNSUPPORTED,
                        "row-split recurrent chunk requires a 128-wide state");
        }
        if (op.buf[12] != nullptr || op.buf[13] != nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "row-split recurrent chunk cannot use scratch or prepared buffers");
        }
        if (op.off[1] % 8 != 0) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "row-split recurrent chunk state offset is misaligned");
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

    uint64_t need[14] = {};
    if (!checked_mul_u64(conv_dim, kernel - 1, &need[0]) ||
        !checked_mul_u64(heads, state * state, &need[1]) ||
        !checked_mul_u64(rows, conv_dim, &need[2]) ||
        !checked_mul_u64(rows, inner, &need[3]) ||
        !checked_mul_u64(rows, heads, &need[4]) ||
        !checked_mul_u64(conv_dim, kernel, &need[6])) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "recurrent chunk dimensions overflow");
    }
    need[11] = need[2];
    need[10] = need[3];
    need[5] = need[4];
    need[7] = heads;
    need[8] = heads;
    need[9] = state;

    if (op.buf[12] != nullptr) {
        const uint64_t chunks = (rows + 31) / 32;
        uint64_t chunk_matrices = 0;
        if (!checked_mul_u64(heads, uint64_t(2 * 32 * 32), &chunk_matrices) ||
            !checked_mul_u64(chunks, chunk_matrices, &need[12])) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "recurrent chunk scratch size overflow");
        }
    }
    if (op.buf[13] != nullptr) {
        if (op.buf[12] != nullptr || state != 128 || rows > UINT16_MAX) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid prepared recurrent chunk geometry");
        }
        const uint64_t width = conv_dim - inner + 2 * heads;
        if (!checked_mul_u64(rows, width, &need[13])) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid prepared recurrent chunk size");
        }
    }

    uint64_t byte_need[14] = {};
    for (int i = 0; i < 14; ++i) {
        if (!checked_float_bytes(need[i], &byte_need[i])) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "recurrent chunk byte size overflow");
        }
    }
    // conv_state, matrix_state, alpha, beta, conv, out, and scratch/prepared
    // spans are written by the kernel; alpha/beta are overwritten on the
    // triangular scratch path. qkv, z, and weights/gates are read-only.
    constexpr bool w = true, r = false;
    const span_spec specs[14] = {
        {0, byte_need[0], 4, w, false}, {1, byte_need[1], 4, w, false},
        {2, byte_need[2], 4, r, false}, {3, byte_need[3], 4, r, false},
        {4, byte_need[4], 4, w, false}, {5, byte_need[5], 4, w, false},
        {6, byte_need[6], 4, r, false}, {7, byte_need[7], 4, r, false},
        {8, byte_need[8], 4, r, false}, {9, byte_need[9], 4, r, false},
        {10, byte_need[10], 4, w, false}, {11, byte_need[11], 4, w, false},
        {12, byte_need[12], 4, w, true}, {13, byte_need[13], 4, w, true},
    };
    return validate_op_spans(op, specs, 14);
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

yuuka_status dispatch_rmsnorm_batch(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka::launch_rmsnorm_batch_f32(
        op_ptr<float>(op, 2), op_ptr<const float>(op, 0),
        op_ptr<const float>(op, 1), int(op.n[1]), int(op.n[0]),
        int(op.n[2]), int(op.n[3]), op.f[0], stream);
    return YUUKA_OK;
}

yuuka_status dispatch_rmsnorm_heads_batch(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka::launch_rmsnorm_heads_batch_f32(
        op_ptr<float>(op, 2), op_ptr<const float>(op, 0),
        op_ptr<const float>(op, 1), int(op.n[3]), int(op.n[1]),
        int(op.n[0]), int(op.n[2]), op.f[0], stream);
    return YUUKA_OK;
}

yuuka_status dispatch_rope_batch(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    const uint32_t position = ctx.position;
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

yuuka_status dispatch_kv_write_batch(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    const uint32_t position = ctx.position;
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

yuuka_status dispatch_attention_prefill(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    const uint32_t position = ctx.position;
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

yuuka_status dispatch_recurrent_chunk(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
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
        op.u[1], (op.flags & YUUKA_OP_FLAG_SSM_CONV_APPLIED) != 0,
        op.route == YUUKA_ROUTE_GDN_ROWSPLIT, (op.u[2] == 0), stream);
    return YUUKA_OK;
}

yuuka_status dispatch_embedding_batch(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka::launch_embedding_batch_f32(
        op_ptr<float>(op, 1), op_ptr<const void>(op, 0),
        op_ptr<const int32_t>(op, 2), int(op.n[1]), op.n[2],
        int64_t(op.n[0]), op.u[0], stream);
    return YUUKA_OK;
}

yuuka_status validate_rmsnorm_batch(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_batch_norm_plan_op(*op);
}

yuuka_status validate_rmsnorm_heads_batch(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_batch_heads_plan_op(*op);
}

yuuka_status validate_rope_batch(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_rope_batch_plan_op(*op);
}

yuuka_status validate_kv_write_batch(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_kv_write_batch_plan_op(*op);
}

yuuka_status validate_attention_prefill(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_attention_prefill_plan_op(*op);
}

yuuka_status validate_recurrent_chunk(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_recurrent_chunk_plan_op(*op);
}

yuuka_status validate_embedding_batch(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_embedding_batch_plan_op(*op);
}


// Route selector on ATTENTION_PREFILL: the dense form reads the contiguous KV
// cache and the paged form goes through the block table.
yuuka_status validate_attention_prefill_route(const yuuka_op * op, bool gfx1151) {
    switch (op->route) {
        case YUUKA_ROUTE_DEFAULT: return validate_attention_prefill(op, gfx1151);
        case YUUKA_ROUTE_ATTENTION_PREFILL_PAGED:
            return validate_attention_prefill_paged(op, gfx1151);
        default:
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown ATTENTION_PREFILL route %u", op->route);
    }
}

yuuka_status dispatch_attention_prefill_route(const yuuka_op & op, const OpContext & ctx) {
    switch (op.route) {
        case YUUKA_ROUTE_DEFAULT: return dispatch_attention_prefill(op, ctx);
        case YUUKA_ROUTE_ATTENTION_PREFILL_PAGED:
            return dispatch_attention_prefill_paged(op, ctx);
        default:
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown ATTENTION_PREFILL route %u", op.route);
    }
}
