// Hyper-connection, PLE, and sparse QSA family.
#include "bridge_internal.h"

#include "quant_traits.h"
#include "yuuka_kernels.h"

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
                dtype != YUUKA_DTYPE_BF16 && dtype != YUUKA_DTYPE_IQ4_NL &&
                dtype != YUUKA_DTYPE_Q8_0) {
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
            if (dtype != YUUKA_DTYPE_F32 && dtype != YUUKA_DTYPE_F16 &&
                dtype != YUUKA_DTYPE_BF16) {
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
    // block_size may exceed capacity: one physical page can cover a shorter
    // logical span (paged_row indexes page 0). block_size must still fit int
    // for launch parameters and page arithmetic.
    if (ratio == 0 || block_size == 0 || block_size % ratio != 0 ||
        block_size > INT32_MAX ||
        capacity == 0 || capacity > INT32_MAX || rows == 0 ||
        rows > capacity || displacement > capacity - rows) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid QSA paging or row dimensions");
    }
    if (!kv_dtype_ok(dtype) || (!main_kv && dtype == YUUKA_DTYPE_Q8_0)) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unsupported QSA pool dtype %u", dtype);
    }
    if (main_kv) {
        if (op.route != YUUKA_ROUTE_DEFAULT && op.route != YUUKA_ROUTE_QSA_LEGACY &&
            op.route != YUUKA_ROUTE_QSA_PIPE_UNSPLIT) {
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown QSA attention route %u", op.route);
        }
    } else if (op.route != YUUKA_ROUTE_DEFAULT) {
        return fail(YUUKA_ERR_UNSUPPORTED, "QSA route is only supported on attention");
    }
    const uint64_t pages = paged_blocks(capacity, block_size);
    const uint64_t table_bytes = pages * sizeof(int32_t);
    const uint64_t pool_alignment = dtype == YUUKA_DTYPE_F32 ? 4 : 2;

    switch (op.code) {
        case YUUKA_OP_QSA_INDEXER_WRITE: {
            // The single-row A/B flag belongs to attention only, so the indexer
            // write accepts the tail flag and nothing else.
            if ((op.flags & ~YUUKA_OP_FLAG_TAIL) != 0) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT, "QSA indexer write accepts only the tail flag");
            }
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
            if ((op.flags & ~YUUKA_OP_FLAG_TAIL) != 0) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT, "QSA select accepts only the tail flag");
            }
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
            if ((op.flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_QSA_SINGLE_ROW)) != 0) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid QSA attention flags");
            }
            const uint64_t kv_heads = op.n[0], heads = op.n[1], dim = op.n[2], budget = op.n[4];
            const bool split = op.buf[6] != nullptr;
            uint64_t kv_dim = 0, grid_bound = 0, query = 0, pool = 0, out = 0, selected = 0;
            if (kv_heads == 0 || heads == 0 || heads > INT32_MAX || heads % kv_heads != 0 ||
                dim == 0 || dim > INT32_MAX || budget == 0 || budget > INT32_MAX ||
                !std::isfinite(op.f[0]) || !std::isfinite(op.f[1]) || (split && rows != 1) ||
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
        const bool input_f16 = (op.flags & YUUKA_OP_FLAG_HC_INPUT_F16) != 0;
        if ((op.flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_HC_INPUT_F16)) != 0) {
            return fail(YUUKA_ERR_UNSUPPORTED, "HC up/mix Q8 plan flags are not supported");
        }
        if (op.route != YUUKA_ROUTE_DEFAULT && op.route != YUUKA_ROUTE_HC_MIX_LEGACY) {
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown HC up/mix Q8 route %u", op.route);
        }
        if (op.u[1] > YUUKA_HC_MIX_INPUT_SCALED_SILU ||
            (op.u[1] == YUUKA_HC_MIX_INPUT_SCALED_SILU &&
             (input_f16 || !std::isfinite(op.f[0])))) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "invalid HC up/mix Q8 input mode or scale");
        }
        uint64_t row_bytes = 0, weights = 0, input_bytes = 0, residual = 0;
        uint64_t out_bytes = 0, scale_bytes = 0, norm_bytes = 0;
        const yuuka::QuantTrait * trait = yuuka::quant_trait(op.u[0]);
        const bool up_dtype_ok =
            trait != nullptr && trait->hip_dense && trait->dense_k_align > 0 &&
            (op.u[0] == YUUKA_DTYPE_Q8_0 || op.u[0] == YUUKA_DTYPE_Q6_K ||
             op.u[0] == YUUKA_DTYPE_Q4_K || op.u[0] == YUUKA_DTYPE_Q5_K);
        if (mixes != 4 || rank == 0 || width == 0 || batch == 0 || !up_dtype_ok ||
            rank % 64 != 0 ||
            rank % static_cast<uint64_t>(trait->dense_k_align) != 0 ||
            !checked_row_bytes(rank, op.u[0], &row_bytes) ||
            __builtin_mul_overflow(mixes, width, &weights) ||
            __builtin_mul_overflow(weights, row_bytes, &weights) ||
            __builtin_mul_overflow(batch, rank, &input_bytes) ||
            __builtin_mul_overflow(input_bytes, input_f16 ? uint64_t(2) : uint64_t(4),
                                   &input_bytes) ||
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
    if (op.code == YUUKA_OP_HC_WRITE_NORM_QUANT_Q8) {
        uint64_t row_el = 0, stream_el = 0, groups = 0, elements = 0;
        const bool tiled_out = (op.flags & YUUKA_OP_FLAG_Q8_TILED_OUT) != 0;
        const uint32_t inject_dtype = op.u[0] == 0 ? YUUKA_DTYPE_Q8_0 : op.u[0];
        const yuuka::QuantTrait * trait = yuuka::quant_trait(inject_dtype);
        const bool inject_ok =
            trait != nullptr && trait->hip_dense && trait->dense_k_align > 0 &&
            (inject_dtype == YUUKA_DTYPE_Q8_0 || inject_dtype == YUUKA_DTYPE_Q4_K ||
             inject_dtype == YUUKA_DTYPE_Q5_K || inject_dtype == YUUKA_DTYPE_Q6_K);
        if (hidden == 0 || streams != 4 || rows == 0 || hidden % 4 != 0 ||
            op.u[1] > 1 || !inject_ok ||
            (op.flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_Q8_TILED_OUT)) != 0 ||
            __builtin_mul_overflow(rows, hidden, &row_el) ||
            __builtin_mul_overflow(streams, hidden, &stream_el) ||
            __builtin_mul_overflow(rows, streams, &groups) ||
            __builtin_mul_overflow(groups, hidden, &elements) ||
            stream_el % 128 != 0 ||
            stream_el % static_cast<uint64_t>(trait->block_elements) != 0 ||
            stream_el > 56 * 1024 / 4 ||
            elements > UINT64_MAX / 4) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "invalid HC write/norm/quant Q8 dimensions");
        }
        uint64_t inject_row_bytes = 0;
        uint64_t inject_w_bytes = 0;
        if (!checked_row_bytes(stream_el, inject_dtype, &inject_row_bytes) ||
            __builtin_mul_overflow(inject_row_bytes, uint64_t(4), &inject_w_bytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "HC write/norm/quant Q8 injection size overflow");
        }
        for (int i = 0; i < 9; ++i) {
            if (op.buf[i] == nullptr) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "HC write/norm/quant Q8 buffer %d is null", i);
            }
        }
        uint64_t q8_bytes = elements;
        if (tiled_out && (stream_el % 32 != 0 ||
                          !yuuka_q8_tiled_bytes(rows, stream_el, &q8_bytes))) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "HC write/norm/quant tiled Q8 dimensions overflow");
        }
        const uint64_t residual_bytes = elements * 4;
        const uint64_t norm_bytes = stream_el * 4;
        const uint64_t group_bytes = groups * 4;
        const uint64_t ds_bytes = (elements / 32) * 8;
        const plan_span spans[9] = {
            {residual_bytes, 16, true},
            {row_el * 4, 16, false},
            {group_bytes, 4, false},
            {norm_bytes, 16, false},
            {inject_w_bytes, 16, false},
            {group_bytes, 4, true},
            {group_bytes, 4, true},
            {q8_bytes, tiled_out ? uint64_t(16) : uint64_t(4), true},
            {ds_bytes, 8, true},
        };
        for (int i = 0; i < 9; ++i) {
            if (!aligned_op_range(op, i, spans[i].bytes, spans[i].alignment)) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "HC write/norm/quant Q8 has an invalid buffer %d", i);
            }
        }
        const bool inject_alias = op.buf[2] == op.buf[5] && op.off[2] == op.off[5];
        for (int i = 0; i < 9; ++i) {
            for (int j = 0; j < i; ++j) {
                if ((!spans[i].writable && !spans[j].writable) ||
                    op.buf[i] != op.buf[j] ||
                    op.off[i] >= op.off[j] + spans[j].bytes ||
                    op.off[j] >= op.off[i] + spans[i].bytes) {
                    continue;
                }
                if (inject_alias && ((i == 5 && j == 2) || (i == 2 && j == 5))) {
                    continue;
                }
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "HC write/norm/quant Q8 buffers %d and %d overlap", i, j);
            }
        }
        return YUUKA_OK;
    }
    if (op.code == YUUKA_OP_HC_NORM_QUANT_Q8) {
        uint64_t row_el = 0, stream_el = 0, groups = 0, elements = 0;
        const bool tiled_out = (op.flags & YUUKA_OP_FLAG_Q8_TILED_OUT) != 0;
        const uint32_t inject_dtype = op.u[0] == 0 ? YUUKA_DTYPE_Q8_0 : op.u[0];
        const yuuka::QuantTrait * trait = yuuka::quant_trait(inject_dtype);
        const bool inject_ok =
            trait != nullptr && trait->hip_dense && trait->dense_k_align > 0 &&
            (inject_dtype == YUUKA_DTYPE_Q8_0 || inject_dtype == YUUKA_DTYPE_Q4_K ||
             inject_dtype == YUUKA_DTYPE_Q5_K || inject_dtype == YUUKA_DTYPE_Q6_K);
        if (hidden == 0 || streams != 4 || rows == 0 || hidden % 4 != 0 ||
            (op.flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_Q8_TILED_OUT)) != 0 ||
            !inject_ok ||
            __builtin_mul_overflow(rows, hidden, &row_el) ||
            __builtin_mul_overflow(streams, hidden, &stream_el) ||
            __builtin_mul_overflow(rows, streams, &groups) ||
            __builtin_mul_overflow(groups, hidden, &elements) ||
            stream_el % 128 != 0 ||
            stream_el % static_cast<uint64_t>(trait->block_elements) != 0 ||
            elements > UINT64_MAX / 4) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid HC norm/quant Q8 dimensions");
        }
        uint64_t inject_row_bytes = 0;
        uint64_t inject_w_bytes = 0;
        if (!checked_row_bytes(stream_el, inject_dtype, &inject_row_bytes) ||
            __builtin_mul_overflow(inject_row_bytes, uint64_t(4), &inject_w_bytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "HC norm/quant Q8 injection size overflow");
        }
        uint64_t q8_bytes = elements;
        if (tiled_out && (stream_el % 32 != 0 ||
                          !yuuka_q8_tiled_bytes(rows, stream_el, &q8_bytes))) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "HC norm/quant tiled Q8 dimensions overflow");
        }
        const uint64_t residual_bytes = elements * 4;
        const uint64_t norm_bytes = stream_el * 4;
        const uint64_t group_bytes = groups * 4;
        const uint64_t ds_bytes = (elements / 32) * 8;
        return validate_plan_spans(op, {{residual_bytes, 16}, {norm_bytes, 16},
            {inject_w_bytes, 16}, {group_bytes, 4, true}, {group_bytes, 4, true},
            {q8_bytes, tiled_out ? uint64_t(16) : uint64_t(4), true},
            {ds_bytes, 8, true}});
    }
    if (op.code == YUUKA_OP_MOE_REDUCE_HC_COMBINE_Q8) {
        const uint64_t used = op.n[3];
        uint64_t row_el = 0, stream_el = 0, groups = 0, elements = 0;
        uint64_t assignments = 0, expert_el = 0, weight_el = 0, gate_bytes = 0;
        const uint32_t inject_dtype = op.u[2] == 0 ? YUUKA_DTYPE_Q8_0 : op.u[2];
        const yuuka::QuantTrait * inject_trait = yuuka::quant_trait(inject_dtype);
        const bool inject_ok =
            inject_trait != nullptr && inject_trait->hip_dense &&
            (inject_dtype == YUUKA_DTYPE_Q8_0 || inject_dtype == YUUKA_DTYPE_Q4_K ||
             inject_dtype == YUUKA_DTYPE_Q5_K || inject_dtype == YUUKA_DTYPE_Q6_K);
        if (hidden == 0 || streams != 4 || rows == 0 || used == 0 || hidden % 4 != 0 ||
            hidden > INT32_MAX || rows > INT32_MAX || used > INT32_MAX ||
            (op.u[0] != YUUKA_DTYPE_F32 && op.u[0] != YUUKA_DTYPE_BF16) ||
            op.u[1] > 1 || !inject_ok ||
            (op.flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_MOE_OUT_F16 |
                          YUUKA_OP_FLAG_Q8_TILED_OUT)) != 0 ||
            __builtin_mul_overflow(rows, hidden, &row_el) ||
            __builtin_mul_overflow(streams, hidden, &stream_el) ||
            __builtin_mul_overflow(rows, streams, &groups) ||
            __builtin_mul_overflow(groups, hidden, &elements) ||
            __builtin_mul_overflow(rows, used, &assignments) ||
            __builtin_mul_overflow(assignments, hidden, &expert_el) ||
            !checked_float_bytes(assignments, &weight_el) ||
            !checked_row_bytes(hidden, op.u[0], &gate_bytes) ||
            stream_el % 128 != 0 ||
            stream_el % static_cast<uint64_t>(inject_trait->block_elements) != 0 ||
            elements > UINT64_MAX / 4) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "invalid fused MoE reduce + hyper-connection dimensions");
        }
        uint64_t inject_row_bytes = 0;
        uint64_t inject_w_bytes = 0;
        if (!checked_row_bytes(stream_el, inject_dtype, &inject_row_bytes) ||
            __builtin_mul_overflow(inject_row_bytes, uint64_t(4), &inject_w_bytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "fused MoE reduce + hyper-connection injection size overflow");
        }
        const bool out_f16 = (op.flags & YUUKA_OP_FLAG_MOE_OUT_F16) != 0;
        const bool tiled_out = (op.flags & YUUKA_OP_FLAG_Q8_TILED_OUT) != 0;
        for (int i = 0; i < 13; ++i) {
            if (op.buf[i] == nullptr) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "fused MoE reduce + hyper-connection buffer %d is null", i);
            }
        }
        uint64_t q8_bytes = elements;
        if (tiled_out && (stream_el % 32 != 0 ||
                          !yuuka_q8_tiled_bytes(rows, stream_el, &q8_bytes))) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "fused MoE reduce/combine tiled Q8 dimensions overflow");
        }
        const uint64_t residual_bytes = elements * 4;
        const uint64_t expert_bytes = out_f16 ? expert_el * 2 : expert_el * 4;
        const uint64_t norm_bytes = stream_el * 4;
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
            {inject_w_bytes, inject_dtype == YUUKA_DTYPE_Q8_0 ? uint64_t(16) : uint64_t(2)},
            {group_bytes, 4, true},
            {group_bytes, 4, true},
            {q8_bytes, tiled_out ? uint64_t(16) : uint64_t(4), true},
            {ds_bytes, 8, true},
        });
    }
    if (op.code == YUUKA_OP_HC_CONCAT) {
        if ((op.flags & ~YUUKA_OP_FLAG_TAIL) != 0) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid HC concat flags");
        }
        uint64_t row_elements = 0, stream_elements = 0, groups = 0, elements = 0;
        if (hidden == 0 || streams == 0 || rows == 0 ||
            __builtin_mul_overflow(rows, hidden, &row_elements) ||
            __builtin_mul_overflow(streams, hidden, &stream_elements) ||
            __builtin_mul_overflow(rows, streams, &groups) ||
            __builtin_mul_overflow(groups, hidden, &elements) ||
            elements > UINT64_MAX / 8) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid HC concat dimensions");
        }
        return validate_plan_spans(op, {{row_elements * 4, 4}, {elements * 4, 4},
                                        {elements * 8, 4, true}});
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
                (op.flags & YUUKA_OP_FLAG_QSA_SINGLE_ROW) == 0,
                op.route == YUUKA_ROUTE_QSA_LEGACY,
                op.route != YUUKA_ROUTE_QSA_PIPE_UNSPLIT);
            break;
    }
    return error == hipSuccess ? YUUKA_OK :
        fail(YUUKA_ERR_DEVICE, "QSA op %u: %s", op.code, hip_error(error));
}

yuuka_status dispatch_ple_dequant(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    uint64_t row_bytes = 0;
    if (!checked_row_bytes(op.n[0], op.u[0], &row_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "invalid PLE packed row size");
    }
    yuuka::launch_ple_dequant(op_ptr<float>(op, 1), op_ptr<const void>(op, 0),
                               op.n[0], op.n[1], row_bytes, op.u[0], stream);
    return YUUKA_OK;
}

yuuka_status dispatch_ple_gate_mul(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka::launch_ple_gate_mul(op_ptr<float>(op, 3), op_ptr<const float>(op, 0),
                                            op_ptr<const float>(op, 1), op_ptr<const float>(op, 2),
                                            op.n[0], op.n[1], op.n[2], stream);
                return YUUKA_OK;
}

yuuka_status dispatch_ple_conv_add(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    const hipError_t error = yuuka::launch_ple_conv_add(
        op_ptr<float>(op, 0), op_ptr<const float>(op, 1), op_ptr<const float>(op, 2),
        op_ptr<float>(op, 3), op_ptr<const void>(op, 4), op.n[0], op.n[1],
        op.n[2], op.n[3], op.u[0], stream);
    if (error != hipSuccess) return fail(YUUKA_ERR_DEVICE, "PLE convolution: %s", hip_error(error));
    return YUUKA_OK;
}

yuuka_status dispatch_qsa_indexer_write(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    return launch_qsa_op(op, position, dynamic, stream);
    return YUUKA_OK;
}

yuuka_status dispatch_hc_concat(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    const auto error = yuuka::launch_hc_concat(
        op_ptr<float>(op, 2), op_ptr<const float>(op, 0), op_ptr<const float>(op, 1),
        op.n[0], op.n[1], op.n[2], stream);
    if (error != hipSuccess) return fail(YUUKA_ERR_DEVICE, "HC concat: %s", hip_error(error));
    return YUUKA_OK;
}

yuuka_status dispatch_hc_replicate(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka::launch_hc_replicate(op_ptr<float>(op, 1), op_ptr<const float>(op, 0),
                                            op.n[0], op.n[1], op.n[2], stream);
                return YUUKA_OK;
}

yuuka_status dispatch_hc_norm(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    const bool inject_q8 = (op.flags & YUUKA_OP_FLAG_HC_INJECT_Q8) != 0;
    const auto error = (op.flags & YUUKA_OP_FLAG_HC_PACKED_INPUT) != 0
        ? yuuka::launch_hc_norm_packed_input(op_ptr<float>(op, 0), nullptr, nullptr,
            op_ptr<const float>(op, 1), op_ptr<float>(op, 2), op_ptr<uint16_t>(op, 3),
            op_ptr<const uint16_t>(op, 4), op_ptr<float>(op, 5), op_ptr<float>(op, 8),
            op.n[0], op.n[1], op.n[2], op.f[0], stream, inject_q8)
        : yuuka::launch_hc_norm(
            op_ptr<float>(op, 2), op_ptr<const float>(op, 0), op_ptr<const float>(op, 1),
            op.n[0], op.n[1], op.n[2], op.f[0], stream, op_ptr<uint16_t>(op, 3),
            op_ptr<const uint16_t>(op, 4), op_ptr<float>(op, 5), op_ptr<float>(op, 8),
            inject_q8);
    if (error != hipSuccess) return fail(YUUKA_ERR_DEVICE, "HC norm: %s", hip_error(error));
    return YUUKA_OK;
}

yuuka_status dispatch_hc_write_norm(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    const bool inject_q8 = (op.flags & YUUKA_OP_FLAG_HC_INJECT_Q8) != 0;
    const auto error = (op.flags & YUUKA_OP_FLAG_HC_PACKED_INPUT) != 0
        ? yuuka::launch_hc_norm_packed_input(op_ptr<float>(op, 0),
            op_ptr<const float>(op, 1), op_ptr<const float>(op, 2), op_ptr<const float>(op, 3),
            op_ptr<float>(op, 4), op_ptr<uint16_t>(op, 5), op_ptr<const uint16_t>(op, 6),
            op_ptr<float>(op, 7), op_ptr<float>(op, 8), op.n[0], op.n[1], op.n[2],
            op.f[0], stream, inject_q8)
        : yuuka::launch_hc_write_norm(op_ptr<float>(op, 0),
            op_ptr<const float>(op, 1), op_ptr<const float>(op, 2), op_ptr<const float>(op, 3),
            op_ptr<float>(op, 4), op_ptr<uint16_t>(op, 5), op.n[0], op.n[1], op.n[2],
            op.f[0], stream, op_ptr<const uint16_t>(op, 6), op_ptr<float>(op, 7),
            op_ptr<float>(op, 8), inject_q8);
    if (error != hipSuccess) return fail(YUUKA_ERR_DEVICE, "HC write/norm: %s", hip_error(error));
    return YUUKA_OK;
}

yuuka_status dispatch_hc_up_read_mix(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    const bool norm_bf16 = (op.flags & YUUKA_OP_FLAG_HC_NORM_BF16) != 0;
    const auto error = yuuka::launch_hc_up_read_mix(op_ptr<float>(op, 3),
        op_ptr<const uint16_t>(op, 1), op_ptr<const uint16_t>(op, 0),
        op_ptr<const void>(op, 2), op_ptr<float>(op, 4), op.n[0], op.n[1], op.n[2],
        op.n[3], stream, norm_bf16, op_ptr<const float>(op, 5),
        op_ptr<const float>(op, 6), op_ptr<const float>(op, 7));
    if (error != hipSuccess) return fail(YUUKA_ERR_DEVICE, "HC up/mix: %s", hip_error(error));
    return YUUKA_OK;
}

yuuka_status dispatch_hc_up_read_mix_q8(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    const auto error = yuuka::launch_hc_up_read_mix_q8(
        op_ptr<float>(op, 0), op_ptr<const float>(op, 1), op_ptr<const void>(op, 2),
        op_ptr<const float>(op, 3), op_ptr<const float>(op, 4),
        op_ptr<const float>(op, 5), op.n[0], op.n[1], op.n[2], op.n[3],
        op.u[0], stream, (op.flags & YUUKA_OP_FLAG_HC_INPUT_F16) != 0,
        op.route == YUUKA_ROUTE_HC_MIX_LEGACY,
        op.u[1] == YUUKA_HC_MIX_INPUT_SCALED_SILU, op.f[0]);
    if (error != hipSuccess) return fail(YUUKA_ERR_DEVICE, "HC up/mix Q8: %s", hip_error(error));
    return YUUKA_OK;
}

yuuka_status dispatch_hc_scale_silu(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka::launch_hc_scale_silu(op_ptr<float>(op, 0), op.n[0], op.f[0], stream);
                return YUUKA_OK;
}

yuuka_status dispatch_hc_write_norm_quant_q8(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    const uint32_t inject_dtype = op.u[0] == 0 ? YUUKA_DTYPE_Q8_0 : op.u[0];
    const auto error = yuuka::launch_hc_write_norm_quant_q8(
        op_ptr<float>(op, 0), op_ptr<const float>(op, 1),
        op_ptr<const float>(op, 2), op_ptr<const float>(op, 3),
        op_ptr<const void>(op, 4), op_ptr<float>(op, 5), op_ptr<float>(op, 6),
        op_ptr<void>(op, 7), op_ptr<void>(op, 8), op.n[0], op.n[1], op.n[2],
        op.f[0], inject_dtype, op.u[1] == 0,
        (op.flags & YUUKA_OP_FLAG_Q8_TILED_OUT) != 0, stream);
    if (error != hipSuccess) {
        return fail(YUUKA_ERR_DEVICE, "HC write/norm/quant Q8: %s", hip_error(error));
    }
    return YUUKA_OK;
}

yuuka_status dispatch_hc_norm_quant_q8(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    const uint32_t inject_dtype = op.u[0] == 0 ? YUUKA_DTYPE_Q8_0 : op.u[0];
    const auto error = yuuka::launch_hc_norm_quant_q8(
        op_ptr<float>(op, 3), op_ptr<float>(op, 4), op_ptr<void>(op, 5),
        op_ptr<void>(op, 6), op_ptr<const float>(op, 0), op_ptr<const float>(op, 1),
        op_ptr<const void>(op, 2), op.n[0], op.n[1], op.n[2], op.f[0], inject_dtype,
        (op.flags & YUUKA_OP_FLAG_Q8_TILED_OUT) != 0, stream);
    if (error != hipSuccess) return fail(YUUKA_ERR_DEVICE, "HC norm/quant Q8: %s", hip_error(error));
    return YUUKA_OK;
}

yuuka_status dispatch_moe_reduce_hc_combine_q8(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    const uint32_t inject_dtype = op.u[2] == 0 ? YUUKA_DTYPE_Q8_0 : op.u[2];
    const auto error = yuuka::launch_moe_reduce_hc_combine_q8(
        op_ptr<float>(op, 0), op_ptr<const void>(op, 1), op_ptr<const float>(op, 2),
        op_ptr<const float>(op, 3), op_ptr<const void>(op, 4),
        op_ptr<const float>(op, 5), op_ptr<const float>(op, 6),
        op_ptr<const float>(op, 7), op_ptr<const void>(op, 8),
        op_ptr<float>(op, 9), op_ptr<float>(op, 10), op_ptr<void>(op, 11),
        op_ptr<void>(op, 12), op.n[0], op.n[1], op.n[2], op.n[3], op.f[0], stream,
        (op.flags & YUUKA_OP_FLAG_MOE_OUT_F16) != 0, op.u[0], inject_dtype,
        op.u[1] == 0, (op.flags & YUUKA_OP_FLAG_Q8_TILED_OUT) != 0);
    if (error != hipSuccess) {
        return fail(YUUKA_ERR_DEVICE, "fused MoE reduce + hyper-connection: %s",
                    hip_error(error));
    }
    return YUUKA_OK;
}

yuuka_status dispatch_hc_read_mix(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka::launch_hc_read_mix(op_ptr<float>(op, 2), op_ptr<const float>(op, 0),
                                          op_ptr<const float>(op, 1),
                                          op.n[0], op.n[1], op.n[2], stream);
                return YUUKA_OK;
}

yuuka_status dispatch_hc_write_combine(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka::launch_hc_write_combine(op_ptr<float>(op, 0), op_ptr<const float>(op, 1),
                                               op_ptr<const float>(op, 2),
                                               op.n[0], op.n[1], op.n[2], stream);
                return YUUKA_OK;
}

yuuka_status validate_ple_dequant(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_ple_plan_op(*op);
}

yuuka_status validate_qsa_indexer_write(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_qsa_plan_op(*op);
}

yuuka_status validate_hc_replicate(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_hc_plan_op(*op);
}

yuuka_status validate_hc_concat(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_hc_plan_op(*op);
}

yuuka_status validate_moe_reduce_hc_combine_q8(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_hc_plan_op(*op);
}

