// Decode attention, KV write, paged KV, and the SSM operators.
#include "bridge_internal.h"

#include "yuuka_kernels.h"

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
    if (!aligned_op_range(op, table_index, table_bytes, 4)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "paged block table is too small or unaligned");
    }
    return YUUKA_OK;
}

yuuka_status validate_kv_write_paged_plan_op(const yuuka_op & op, bool batched) {
    const uint64_t kv_dim = op.n[0];
    const uint64_t rows = batched ? op.n[1] : 1;
    const uint64_t block_size = op.u[0];
    const uint64_t capacity = op.u[1];
    const uint32_t dtype = op.u[2];
    if (kv_dim == 0 || rows == 0 || capacity < rows || kv_dim > INT32_MAX ||
        block_size > INT32_MAX || capacity > INT32_MAX) {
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
    const uint64_t pool_align = dtype == YUUKA_DTYPE_F32 ? 4 : 1;
    const uint64_t table_bytes = blocks * sizeof(int32_t);
    return validate_op_spans(op, {{0, bytes, 4, false},
                                  {1, bytes, 4, false},
                                  {2, pool_bytes, pool_align, true},
                                  {3, pool_bytes, pool_align, true},
                                  {4, table_bytes, 4, false}});
}

yuuka_status validate_attention_paged_plan_op(const yuuka_op & op) {
    if (!float_finite(op.f[0])) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "paged attention scale must be finite");
    }
    const uint64_t kv_heads = op.n[0];
    const uint64_t heads = op.n[1];
    const uint64_t head_dim = op.n[2];
    const uint64_t kv_dim = op.n[3];
    const uint64_t score_stride = op.n[4];
    const uint64_t block_size = op.u[0];
    const uint64_t capacity = op.u[1];
    const uint32_t dtype = op.u[2];
    uint64_t expected_kv_dim = 0;
    if (kv_heads == 0 || heads == 0 || head_dim == 0 || heads % kv_heads != 0 ||
        !checked_mul_u64(kv_heads, head_dim, &expected_kv_dim) ||
        kv_dim != expected_kv_dim || score_stride < capacity ||
        block_size > INT32_MAX || capacity > INT32_MAX || score_stride > INT32_MAX ||
        kv_dim > INT32_MAX || op.u[3] > INT32_MAX) {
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
    if (!buffer_range_ok(op.buf[1], op.off[1], pool_bytes) ||
        !buffer_range_ok(op.buf[2], op.off[2], pool_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "paged attention pool is too small");
    }
    return YUUKA_OK;
}

yuuka_status validate_attention_prefill_paged_plan_op(const yuuka_op & op) {
    if (!float_finite(op.f[0])) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "paged prefill attention scale must be finite");
    }
    const uint64_t kv_heads = op.n[0];
    const uint64_t heads = op.n[1];
    const uint64_t head_dim = op.n[2];
    const uint64_t kv_dim = op.n[3];
    const uint64_t rows = op.n[4];
    const uint64_t block_size = op.u[0];
    const uint64_t capacity = op.u[1];
    const uint32_t dtype = op.u[2];
    uint64_t expected_kv_dim = 0;
    if (kv_heads == 0 || heads == 0 || head_dim == 0 || rows == 0 ||
        heads % kv_heads != 0 || !checked_mul_u64(kv_heads, head_dim, &expected_kv_dim) ||
        kv_dim != expected_kv_dim || capacity < rows || capacity > INT32_MAX ||
        op.n[5] > capacity - rows || block_size > INT32_MAX ||
        kv_dim > INT32_MAX || op.u[3] > INT32_MAX) {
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
    uint64_t min_rows = 0;
    uint64_t min_prefix = 0;
    uint64_t q8_min_position = 0;
    if (!float_exact_uint(op.f[1], &min_rows) ||
        !float_exact_uint(op.f[2], &min_prefix) ||
        !float_exact_uint(op.f[3], &q8_min_position)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "paged prefill attention thresholds must be exact non-negative integers");
    }
    // A plan that leaves the tiled flag clear requests the WMMA route, so the
    // geometry must be one the kernel covers; otherwise the route the plan asks
    // for is not the route that would run.
    const bool wmma_requested =
        (op.flags & (YUUKA_OP_FLAG_PREFILL_BLAS | YUUKA_OP_FLAG_PREFILL_ATTENTION_TILED)) == 0;
    if (wmma_requested &&
        !yuuka::attention_wmma_supported(int(heads), int(kv_heads), int(head_dim),
                                         int(block_size), dtype)) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "paged prefill attention requests the WMMA route for a geometry the kernel does not cover");
    }
    uint64_t pool_alignment = 2;
    if (dtype == YUUKA_DTYPE_F32) pool_alignment = wmma_requested ? 16 : 4;
    if (dtype == YUUKA_DTYPE_F16 && wmma_requested) pool_alignment = 8;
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
        if (dtype != YUUKA_DTYPE_F16 || op.u[3] != 0 ||
            (op.flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_PREFILL_BLAS |
                          YUUKA_OP_FLAG_PREFILL_ATTENTION_TILED)) != 0) {
            return fail(YUUKA_ERR_UNSUPPORTED, "BLAS attention requires gated F16 KV");
        }
        // The plan declares the tiled route for the case the prefix threshold in
        // f[2] is not met, so a BLAS plan without it would leave the fallback
        // route undeclared.
        if ((op.flags & YUUKA_OP_FLAG_PREFILL_ATTENTION_TILED) == 0) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "BLAS attention must declare the tiled fallback route");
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
            !aligned_op_range(op, 5, scratchBytes, 4)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "BLAS attention scratch too small or unaligned");
        }
        // BLAS scratch (slot 5) and out (slot 3) are written; q (slot 0) has
        // stride == q_stride and out has stride == o_stride, so both row
        // regions are contiguous byte spans.
        uint64_t q_bytes_s = 0, o_bytes_s = 0;
        const uint64_t pages = paged_blocks(capacity, block_size);
        if (!checked_mul_u64(q_stride, sizeof(float), &q_bytes_s) ||
            !checked_mul_u64(q_bytes_s, rows, &q_bytes_s) ||
            !checked_mul_u64(o_stride, sizeof(float), &o_bytes_s) ||
            !checked_mul_u64(o_bytes_s, rows, &o_bytes_s)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "BLAS attention span overflow");
        }
        yuuka_status st = validate_op_spans(op, {
            {0, q_bytes_s, 4, false}, {1, pool_bytes, pool_alignment, false},
            {2, pool_bytes, pool_alignment, false}, {3, o_bytes_s, 4, true},
            {4, pages * sizeof(int32_t), 4, false}, {5, scratchBytes, 4, true}});
        if (st != YUUKA_OK) {
            return st;
        }
    } else if ((op.flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_PREFILL_ATTENTION_TILED |
                             YUUKA_OP_FLAG_PREFILL_SPLIT_MASK)) != 0u) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unsupported paged attention flags");
    }
    return YUUKA_OK;
}

yuuka_status validate_attention_plan_op(const yuuka_op & op) {
    if (!float_finite(op.f[0])) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "attention scale must be finite");
    }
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
    if (!float_finite(op.f[0])) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "recurrent token epsilon must be finite");
    }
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
    if (!float_finite(op.f[0])) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "conv L2Norm epsilon must be finite");
    }
    if (!float_finite(op.f[1])) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "conv L2Norm q scale must be finite");
    }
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

yuuka_status dispatch_attention(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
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

yuuka_status dispatch_conv1d(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka::launch_conv1d_f32(op_ptr<float>(op, 0),
                                         op_ptr<const float>(op, 1),
                                         op_ptr<const float>(op, 2),
                                         op_ptr<float>(op, 3),
                                         int(op.n[0]), int(op.n[1]), stream);
                return YUUKA_OK;
}

yuuka_status dispatch_recurrent_token(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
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

yuuka_status dispatch_conv_l2norm(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka::launch_conv_l2norm_f32(
                    op_ptr<float>(op, 0),
                    op_ptr<const float>(op, 1),
                    op_ptr<const float>(op, 2),
                    op_ptr<float>(op, 3),
                    int(op.n[0]), int(op.n[1]), int(op.n[2]), int(op.n[3]), op.f[0],
                    op.f[1], stream);
                return YUUKA_OK;
}

yuuka_status dispatch_gdn(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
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

yuuka_status dispatch_kv_write(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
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

static yuuka_status dispatch_kv_write_paged_rows(const yuuka_op & op, const OpContext & ctx,
                                                 uint64_t rows) {
    const hipStream_t stream = ctx.owner->stream;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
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

yuuka_status dispatch_attention_paged(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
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

yuuka_status dispatch_attention_prefill_paged(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    const uint32_t position = ctx.position;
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
    // The plan carries the prefix threshold in f[2]; the comparison against the
    // execution position is arithmetic on that explicit field.
    uint64_t blas_min_prefix = 0;
    if ((op.flags & YUUKA_OP_FLAG_PREFILL_BLAS) != 0 &&
        !float_exact_uint(op.f[2], &blas_min_prefix)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "BLAS attention prefix threshold must be an exact non-negative integer");
    }
    if ((op.flags & YUUKA_OP_FLAG_PREFILL_BLAS) != 0 && first + rows >= blas_min_prefix) {
        yuuka_stream * owner = ctx.owner;
        const std::lock_guard<std::mutex> lock(owner->attn_blas_mutex);
        if (owner->attn_blas == nullptr) {
            const int hstatus = yuuka::create_gemm_blas_handle(stream, &owner->attn_blas);
            if (hstatus != 0) {
                return fail(YUUKA_ERR_DEVICE,
                            "attention rocBLAS handle creation failed with status %d", hstatus);
            }
        }
        const int rc = yuuka::launch_attention_prefill_paged_blas_f16(
            owner->attn_blas,
            op_ptr<float>(op, 3), op_ptr<const float>(op, 0),
            op_ptr<const void>(op, 1), op_ptr<const void>(op, 2),
            op_ptr<const int32_t>(op, 4), int(op.u[0]), int(op.n[0]),
            int(op.n[1]), int(op.n[2]), int(rows), int(first),
            op.f[0], op_ptr<void>(op, 5), stream);
        if (rc != 0) return fail(YUUKA_ERR_DEVICE, "BLAS attention failed: %d", rc);
    } else {
        // The planner resolved the geometry into the tiled flag and wrote the
        // measured position thresholds into f[1..3]; the comparison against the
        // execution position is arithmetic on those explicit fields.
        bool prefer_wmma = (op.flags & YUUKA_OP_FLAG_PREFILL_ATTENTION_TILED) == 0;
        if (prefer_wmma) {
            uint64_t min_rows = 0;
            uint64_t min_prefix = 0;
            uint64_t q8_min_position = 0;
            if (!float_exact_uint(op.f[1], &min_rows) ||
                !float_exact_uint(op.f[2], &min_prefix) ||
                !float_exact_uint(op.f[3], &q8_min_position)) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "paged prefill attention thresholds must be exact non-negative integers");
            }
            const uint64_t wmma_rows = rows + op.n[5];
            prefer_wmma = op.u[2] == YUUKA_DTYPE_Q8_0
                ? uint64_t(position) >= q8_min_position
                : (wmma_rows >= min_rows || uint64_t(position) + wmma_rows >= min_prefix);
        }
        // The Go planner writes the concrete split count into the PREFILL_SPLIT_*
        // flag bits. Zero is an explicit single-pass request, not an automatic
        // policy lookup; the launcher receives the resolved count unchanged.
        const uint32_t split_flag = op.flags & YUUKA_OP_FLAG_PREFILL_SPLIT_MASK;
        const int forced_splits = split_flag == 0
            ? 0 : (1 << ((split_flag >> 3) - 1));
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

yuuka_status validate_recurrent_token(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_recurrent_token_plan_op(*op);
}

yuuka_status validate_conv_l2norm(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_conv_l2norm_plan_op(*op);
}

yuuka_status validate_kv_write_paged(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_kv_write_paged_plan_op(*op, false);
}

yuuka_status validate_kv_write_batch_paged(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_kv_write_paged_plan_op(*op, true);
}

yuuka_status validate_attention_paged(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_attention_paged_plan_op(*op);
}

yuuka_status validate_attention_prefill_paged(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_attention_prefill_paged_plan_op(*op);
}

yuuka_status validate_attention(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_attention_plan_op(*op);
}

yuuka_status validate_conv1d(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_conv1d_plan_op(*op);
}

yuuka_status validate_gdn(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_gdn_plan_op(*op);
}

yuuka_status validate_kv_write(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_kv_write_plan_op(*op);
}


// Route selectors on KV_WRITE and ATTENTION: the dense forms address the cache
// linearly and the paged forms go through the block table in buf4/buf5.
yuuka_status validate_kv_write_route(const yuuka_op * op, bool gfx1151) {
    switch (op->route) {
        case YUUKA_ROUTE_DEFAULT: return validate_kv_write(op, gfx1151);
        case YUUKA_ROUTE_KV_WRITE_BATCH: return validate_kv_write_batch(op, gfx1151);
        case YUUKA_ROUTE_KV_WRITE_PAGED: return validate_kv_write_paged(op, gfx1151);
        case YUUKA_ROUTE_KV_WRITE_PAGED_BATCH: return validate_kv_write_batch_paged(op, gfx1151);
        default:
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown KV_WRITE route %u", op->route);
    }
}

yuuka_status dispatch_kv_write_route(const yuuka_op & op, const OpContext & ctx) {
    switch (op.route) {
        case YUUKA_ROUTE_DEFAULT: return dispatch_kv_write(op, ctx);
        case YUUKA_ROUTE_KV_WRITE_BATCH: return dispatch_kv_write_batch(op, ctx);
        case YUUKA_ROUTE_KV_WRITE_PAGED: return dispatch_kv_write_paged_rows(op, ctx, 1);
        case YUUKA_ROUTE_KV_WRITE_PAGED_BATCH:
            return dispatch_kv_write_paged_rows(op, ctx, op.n[1]);
        default:
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown KV_WRITE route %u", op.route);
    }
}

yuuka_status validate_attention_route(const yuuka_op * op, bool gfx1151) {
    switch (op->route) {
        case YUUKA_ROUTE_DEFAULT: return validate_attention(op, gfx1151);
        case YUUKA_ROUTE_ATTENTION_PAGED: return validate_attention_paged(op, gfx1151);
        default:
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown ATTENTION route %u", op->route);
    }
}

yuuka_status dispatch_attention_route(const yuuka_op & op, const OpContext & ctx) {
    switch (op.route) {
        case YUUKA_ROUTE_DEFAULT: return dispatch_attention(op, ctx);
        case YUUKA_ROUTE_ATTENTION_PAGED: return dispatch_attention_paged(op, ctx);
        default:
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown ATTENTION route %u", op.route);
    }
}
