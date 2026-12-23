// Mixture-of-experts family: routing, grouped and selected experts, reduce,
// shared expert, and the fused int8/F16 prefill routes.
#include "bridge_internal.h"

#include "quant_traits.h"
#include "yuuka_kernels.h"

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
    if ((op.flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_MOE_F16_TILES |
                      YUUKA_OP_FLAG_MOE_LEGACY_SCATTER)) != 0) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unsupported MoE route flags %u", op.flags);
    }
    const bool f16_tiles = (op.flags & YUUKA_OP_FLAG_MOE_F16_TILES) != 0;
    for (int i = 0; i < 7; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "MoE route buffer %d is null", i);
        }
    }
    if (f16_tiles &&
        (op.buf[7] == nullptr || op.buf[8] != nullptr || op.buf[9] == nullptr)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "F16 MoE work-tile route requires compact offsets, buf[9] tiles, and no buf[8] tiles");
    }
    uint64_t logits = 0;
    uint64_t row_used = 0;
    uint64_t padded_rows = 0;
    if (__builtin_mul_overflow(rows, experts, &logits) ||
        __builtin_mul_overflow(rows, used, &row_used) ||
        row_used > INT32_MAX ||
        (f16_tiles && (!yuuka_moe_padded_rows(rows, experts, used, &padded_rows) ||
                       padded_rows > INT32_MAX))) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "MoE route dimensions overflow");
    }
    const uint64_t bucket_experts = op.buf[7] == nullptr ? experts : 1;
    const uint64_t bucket_rows = f16_tiles ? padded_rows : row_used;
    uint64_t buckets = 0;
    if (__builtin_mul_overflow(bucket_rows, bucket_experts, &buckets)) {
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
    const uint64_t sizes[] = {logits_bytes, row_used_bytes, row_used_bytes, count_bytes,
                              bucket_bytes, bucket_bytes, bucket_bytes, count_bytes,
                              0, 0};
    if (op.buf[7] != nullptr) {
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
        for (int i = 0; i < 8; ++i) {
            if (op.buf[i] == op.buf[8] && op.off[i] < op.off[8] + layout.total_bytes &&
                op.off[8] < op.off[i] + sizes[i]) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT, "MoE route work-tile buffer overlaps buffer %d", i);
            }
        }
    }
    if (f16_tiles) {
        yuuka_moe_f16_tiles_layout layout{};
        if (!yuuka_moe_f16_tiles_compute_layout(rows, experts, used, &layout)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "F16 MoE work-tile descriptor layout overflows");
        }
        if (!aligned_op_range(op, 9, layout.total_bytes, 16)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "F16 MoE work-tile buffer is too small or unaligned");
        }
        for (int i = 0; i < 9; ++i) {
            if (op.buf[i] == op.buf[9] && op.off[i] < op.off[9] + layout.total_bytes &&
                op.off[9] < op.off[i] + sizes[i]) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT, "F16 MoE work-tile buffer overlaps buffer %d", i);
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
    if (rows == 0 || experts == 0 || used == 0 || used > experts) {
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
    uint64_t slot_bytes = 0;
    if (__builtin_mul_overflow(rows, experts, &logits_bytes) ||
        __builtin_mul_overflow(logits_bytes, uint64_t(4), &logits_bytes) ||
        __builtin_mul_overflow(rows, used, &row_bytes) ||
        __builtin_mul_overflow(row_bytes, uint64_t(4), &slot_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "selected MoE route dimensions overflow");
    }
    if (!buffer_range_ok(op.buf[0], 0, logits_bytes) ||
        !buffer_range_ok(op.buf[1], 0, slot_bytes) ||
        !buffer_range_ok(op.buf[2], 0, slot_bytes)) {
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
    const yuuka::QuantTrait * trait = yuuka::quant_trait(dtype);
    return trait != nullptr && trait->moe_int8_digits && trait->moe_mmq_k_align > 0 &&
           n_in % static_cast<uint64_t>(trait->moe_mmq_k_align) == 0;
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
    const yuuka::QuantTrait * trait = yuuka::quant_trait(dtype);
    return trait != nullptr && trait->f16_expert && trait->moe_f16_k_align > 0 &&
           n_in % static_cast<uint64_t>(trait->moe_f16_k_align) == 0;
}

// validate_moe_gate_up_f16_plan_op checks the F16 WMMA gate/up projection. The
// kernel takes an F16 copy of the layer input and writes the F16 SwiGLU rows in
// compact assignment order, so it requires the compact offsets. With
// YUUKA_OP_FLAG_MOE_F16_TILES the compact buckets are 16-row padded and buf[7]
// supplies the occupied work-tile descriptors.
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
    const bool tiled = (op.flags & YUUKA_OP_FLAG_MOE_F16_TILES) != 0;
    const bool reference = (op.flags & YUUKA_OP_FLAG_MOE_F16_REFERENCE) != 0;
    const bool wide = (op.flags & YUUKA_OP_FLAG_MOE_F16_WIDE) != 0;
    if ((op.flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_MOE_F16_REFERENCE |
                      YUUKA_OP_FLAG_MOE_F16_TILES | YUUKA_OP_FLAG_MOE_F16_WIDE)) != 0) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unsupported F16 MoE gate/up flags %u", op.flags);
    }
    if (tiled && reference) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "F16 MoE gate/up tiles and the LDS reference route are exclusive");
    }
    if (wide && (!tiled || reference)) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "F16 MoE gate/up wide route requires the tiled non-reference route");
    }
    for (int i = 0; i < 7; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "F16 MoE gate/up buffer %d is null", i);
        }
    }
    if (tiled != (op.buf[7] != nullptr)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "F16 MoE gate/up work-tile descriptors require YUUKA_OP_FLAG_MOE_F16_TILES");
    }
    uint64_t hidden_row = 0;
    uint64_t weight_rows = 0;
    uint64_t weight_bytes = 0;
    uint64_t norm_elems = 0;
    uint64_t norm_bytes = 0;
    uint64_t row_used = 0;
    uint64_t bucket_rows = 0;
    uint64_t out_elems = 0;
    uint64_t out_bytes = 0;
    uint64_t count_bytes = 0;
    uint64_t assign_bytes = 0;
    uint64_t tiles_bytes = 0;
    if (!moe_row_bytes(hidden, dtype, &hidden_row) ||
        __builtin_mul_overflow(ffn, experts, &weight_rows) ||
        __builtin_mul_overflow(weight_rows, hidden_row, &weight_bytes) ||
        __builtin_mul_overflow(rows, hidden, &norm_elems) ||
        __builtin_mul_overflow(norm_elems, uint64_t(2), &norm_bytes) ||
        __builtin_mul_overflow(rows, used, &row_used) ||
        (tiled ? !yuuka_moe_padded_rows(rows, experts, used, &bucket_rows)
               : (bucket_rows = row_used, false)) ||
        __builtin_mul_overflow(bucket_rows, ffn, &out_elems) ||
        __builtin_mul_overflow(out_elems, uint64_t(2), &out_bytes) ||
        !checked_float_bytes(experts, &count_bytes) ||
        !checked_float_bytes(bucket_rows, &assign_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "F16 MoE gate/up dimensions overflow");
    }
    if (tiled) {
        yuuka_moe_f16_tiles_layout layout{};
        if (!yuuka_moe_f16_tiles_compute_layout(rows, experts, used, &layout) ||
            bucket_rows > INT32_MAX) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "F16 MoE gate/up work-tile layout overflows");
        }
        tiles_bytes = layout.total_bytes;
    }
    // The F16 route reads a whole 256-value block with 16-byte vector loads at
    // block boundaries, so the K-quant weight buffer must be 16-byte aligned.
    const uint64_t weight_alignment =
        dtype == YUUKA_DTYPE_Q4_K || dtype == YUUKA_DTYPE_Q5_K ? 16 : 2;
    yuuka_status status = validate_plan_spans(op, {{norm_bytes, 2},
        {weight_bytes, weight_alignment}, {weight_bytes, weight_alignment},
        {count_bytes, 4}, {assign_bytes, 4}, {out_bytes, 16}, {count_bytes, 4}});
    if (status != YUUKA_OK) {
        return status;
    }
    if (tiled) {
        if (!aligned_op_range(op, 7, tiles_bytes, 16)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "F16 MoE gate/up work-tile buffer is too small or unaligned");
        }
        const uint64_t sizes[] = {norm_bytes, weight_bytes, weight_bytes, count_bytes,
                                  assign_bytes, out_bytes, count_bytes};
        for (int i = 0; i < 7; ++i) {
            if (op.buf[i] == op.buf[7] && op.off[i] < op.off[7] + tiles_bytes &&
                op.off[7] < op.off[i] + sizes[i]) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "F16 MoE gate/up work-tile buffer overlaps buffer %d", i);
            }
        }
    }
    return YUUKA_OK;
}

// validate_moe_down_f16_plan_op checks the F16 WMMA down projection. The
// activation is the F16 SwiGLU tile in compact assignment order and the output
// is FP32 in (row, slot) order for the existing reduce-add. With
// YUUKA_OP_FLAG_MOE_F16_TILES the buckets and activation are 16-row padded and
// buf[7] supplies the occupied work-tile descriptors.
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
    const bool tiled = (op.flags & YUUKA_OP_FLAG_MOE_F16_TILES) != 0;
    const bool reference = (op.flags & YUUKA_OP_FLAG_MOE_F16_REFERENCE) != 0;
    const bool wide = (op.flags & YUUKA_OP_FLAG_MOE_F16_WIDE) != 0;
    if ((op.flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_MOE_F16_REFERENCE |
                      YUUKA_OP_FLAG_MOE_OUT_F16 | YUUKA_OP_FLAG_MOE_F16_TILES |
                      YUUKA_OP_FLAG_MOE_F16_WIDE)) != 0) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unsupported F16 MoE down flags %u", op.flags);
    }
    if (tiled && reference) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "F16 MoE down tiles and the LDS reference route are exclusive");
    }
    if (wide && (!tiled || reference)) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "F16 MoE down wide route requires the tiled non-reference route");
    }
    if (wide && hidden % 256 != 0) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "F16 MoE down wide route requires a 256-aligned hidden width");
    }
    for (int i = 0; i < 7; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "F16 MoE down buffer %d is null", i);
        }
    }
    if (tiled != (op.buf[7] != nullptr)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "F16 MoE down work-tile descriptors require YUUKA_OP_FLAG_MOE_F16_TILES");
    }
    uint64_t ffn_row = 0;
    uint64_t weight_rows = 0;
    uint64_t weight_bytes = 0;
    uint64_t row_used = 0;
    uint64_t bucket_rows = 0;
    uint64_t act_elems = 0;
    uint64_t act_bytes = 0;
    uint64_t out_elems = 0;
    uint64_t out_bytes = 0;
    uint64_t count_bytes = 0;
    uint64_t assign_bytes = 0;
    uint64_t tiles_bytes = 0;
    if (!moe_row_bytes(ffn, dtype, &ffn_row) ||
        __builtin_mul_overflow(hidden, experts, &weight_rows) ||
        __builtin_mul_overflow(weight_rows, ffn_row, &weight_bytes) ||
        __builtin_mul_overflow(rows, used, &row_used) ||
        (tiled ? !yuuka_moe_padded_rows(rows, experts, used, &bucket_rows)
               : (bucket_rows = row_used, false)) ||
        __builtin_mul_overflow(bucket_rows, ffn, &act_elems) ||
        __builtin_mul_overflow(act_elems, uint64_t(2), &act_bytes) ||
        __builtin_mul_overflow(row_used, hidden, &out_elems) ||
        !checked_float_bytes(out_elems, &out_bytes) ||
        !checked_float_bytes(experts, &count_bytes) ||
        !checked_float_bytes(bucket_rows, &assign_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "F16 MoE down dimensions overflow");
    }
    if (tiled) {
        yuuka_moe_f16_tiles_layout layout{};
        if (!yuuka_moe_f16_tiles_compute_layout(rows, experts, used, &layout) ||
            bucket_rows > INT32_MAX) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "F16 MoE down work-tile layout overflows");
        }
        tiles_bytes = layout.total_bytes;
    }
    const uint64_t weight_alignment =
        dtype == YUUKA_DTYPE_Q4_K || dtype == YUUKA_DTYPE_Q5_K ? 16 : 2;
    // The F16 down output stores eight halfs per vector, so its span is half
    // the FP32 span and needs the same 16-byte alignment.
    const bool out_f16 = (op.flags & YUUKA_OP_FLAG_MOE_OUT_F16) != 0;
    if (out_f16) {
        out_bytes = out_elems * 2;
    }
    yuuka_status status = validate_plan_spans(op, {{act_bytes, 16},
        {weight_bytes, weight_alignment}, {count_bytes, 4}, {assign_bytes, 4},
        {assign_bytes, 4}, {out_bytes, out_f16 ? 16u : 4u}, {count_bytes, 4}});
    if (status != YUUKA_OK) {
        return status;
    }
    if (tiled) {
        if (!aligned_op_range(op, 7, tiles_bytes, 16)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "F16 MoE down work-tile buffer is too small or unaligned");
        }
        const uint64_t sizes[] = {act_bytes, weight_bytes, count_bytes, assign_bytes,
                                  assign_bytes, out_bytes, count_bytes};
        for (int i = 0; i < 7; ++i) {
            if (op.buf[i] == op.buf[7] && op.off[i] < op.off[7] + tiles_bytes &&
                op.off[7] < op.off[i] + sizes[i]) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "F16 MoE down work-tile buffer overlaps buffer %d", i);
            }
        }
    }
    return YUUKA_OK;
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

yuuka_status dispatch_moe_route(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    const int rows = int(op.n[0]);
    const int experts = int(op.n[1]);
    const int used = int(op.n[2]);
    const yuuka_status route_status = static_cast<yuuka_status>(
        yuuka::launch_moe_route(
            op_ptr<const float>(op, 0), rows, experts, used, rows * used,
            op_ptr<int32_t>(op, 1), op_ptr<float>(op, 2),
            op_ptr<int32_t>(op, 3), op_ptr<int32_t>(op, 4),
            op_ptr<int32_t>(op, 5), op_ptr<float>(op, 6), op_ptr<int32_t>(op, 7),
            stream, op_ptr<void>(op, 8), op_ptr<void>(op, 9), op.flags));
    if (route_status != YUUKA_OK) {
        return fail(route_status, "MoE route launch failed");
    }
    return YUUKA_OK;
}

yuuka_status dispatch_moe_route_selected(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    const int rows = int(op.n[0]);
    const int experts = int(op.n[1]);
    const int used = int(op.n[2]);
    const yuuka_status route_status = static_cast<yuuka_status>(
        yuuka::launch_moe_route_selected(
            op_ptr<const float>(op, 0), rows, experts, used,
            op_ptr<int32_t>(op, 1), op_ptr<float>(op, 2), stream));
    if (route_status != YUUKA_OK) {
        return fail(route_status, "selected MoE route launch failed");
    }
    return YUUKA_OK;
}

yuuka_status dispatch_moe_gate_up(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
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

yuuka_status dispatch_moe_down(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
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

yuuka_status dispatch_moe_gate_up_grouped_ws(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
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

yuuka_status dispatch_moe_down_grouped_ws(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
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

yuuka_status dispatch_moe_reduce_add(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka::launch_moe_reduce_add(
        op_ptr<float>(op, 0), op_ptr<const void>(op, 1),
        op_ptr<const float>(op, 2), int(op.n[1]), int(op.n[2]),
        int(op.n[0]), op.u[0] == 1, stream,
        (op.flags & YUUKA_OP_FLAG_MOE_OUT_BF16) != 0,
        op_ptr<const float>(op, 3), op_ptr<const void>(op, 4),
        op_ptr<const float>(op, 5), op.u[1]);
    return YUUKA_OK;
}

yuuka_status dispatch_moe_gate_up_selected(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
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

yuuka_status dispatch_moe_down_selected(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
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

yuuka_status dispatch_moe_shared_add(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka::launch_moe_shared_add(
        op_ptr<float>(op, 0), op_ptr<const float>(op, 1),
        op_ptr<const void>(op, 2), op_ptr<const float>(op, 3),
        int(op.n[1]), int(op.n[0]), op.u[0], stream);
    return YUUKA_OK;
}

yuuka_status dispatch_moe_gate_up_q8(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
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

yuuka_status dispatch_moe_down_q8(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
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

yuuka_status dispatch_moe_gate_up_mmq(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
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

yuuka_status dispatch_moe_down_mmq(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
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

yuuka_status dispatch_moe_gate_up_f16(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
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
        op_ptr<const int32_t>(op, 6), op_ptr<const void>(op, 7), stream,
        op.flags);
    if (status != YUUKA_OK) {
        return fail(static_cast<yuuka_status>(status), "F16 MoE gate/up launch");
    }
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return fail(YUUKA_ERR_DEVICE, "F16 MoE gate/up launch: %s", hip_error(err));
    }
    return YUUKA_OK;
}

yuuka_status dispatch_moe_down_f16(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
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
        op_ptr<const int32_t>(op, 6), op_ptr<const void>(op, 7), stream,
        op.flags);
    if (status != YUUKA_OK) {
        return fail(static_cast<yuuka_status>(status), "F16 MoE down launch");
    }
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return fail(YUUKA_ERR_DEVICE, "F16 MoE down launch: %s", hip_error(err));
    }
    return YUUKA_OK;
}

yuuka_status validate_moe_route(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    status = validate_moe_route_plan_op(*op);
                    return status;
}

yuuka_status validate_moe_route_selected(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    status = validate_moe_route_selected_plan_op(*op);
                    return status;
}

yuuka_status validate_moe_gate_up(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    status = validate_moe_gate_up_plan_op(*op);
                    return status;
}

yuuka_status validate_moe_down(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    status = validate_moe_down_plan_op(*op);
                    return status;
}

yuuka_status validate_moe_gate_up_grouped_ws(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    status = validate_moe_gate_up_plan_op(*op);
                    return status;
}

yuuka_status validate_moe_down_grouped_ws(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    status = validate_moe_down_plan_op(*op);
                    return status;
}

yuuka_status validate_moe_reduce_add(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    status = validate_moe_reduce_plan_op(*op);
                    return status;
}

yuuka_status validate_moe_gate_up_selected(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    status = validate_moe_gate_up_selected_plan_op(*op);
                    return status;
}

yuuka_status validate_moe_down_selected(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    status = validate_moe_down_selected_plan_op(*op);
                    return status;
}

yuuka_status validate_moe_shared_add(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    status = validate_moe_shared_add_plan_op(*op);
                    return status;
}

yuuka_status validate_moe_gate_up_q8(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    status = validate_moe_gate_up_q8_plan_op(*op);
                    return status;
}

yuuka_status validate_moe_down_q8(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    status = validate_moe_down_q8_plan_op(*op);
                    return status;
}

yuuka_status validate_moe_gate_up_mmq(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    status = validate_moe_gate_up_mmq_plan_op(*op);
                    return status;
}

yuuka_status validate_moe_down_mmq(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    status = validate_moe_down_mmq_plan_op(*op);
                    return status;
}

yuuka_status validate_moe_gate_up_f16(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    status = validate_moe_gate_up_f16_plan_op(*op);
                    return status;
}

yuuka_status validate_moe_down_f16(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    status = validate_moe_down_f16_plan_op(*op);
                    return status;
}


// Route selectors on MOE_GATE_UP and MOE_DOWN. The variant opcodes of ABI 32
// are deprecated; the same validators and dispatchers are reached through the
// base opcode plus a route, so a new expert route adds an enum value rather
// than an opcode.
yuuka_status validate_moe_gate_up_route(const yuuka_op * op, bool gfx1151) {
    switch (op->route) {
        case YUUKA_ROUTE_MOE_GROUPED: return validate_moe_gate_up(op, gfx1151);
        case YUUKA_ROUTE_MOE_GROUPED_WS: return validate_moe_gate_up_grouped_ws(op, gfx1151);
        case YUUKA_ROUTE_MOE_Q8: return validate_moe_gate_up_q8(op, gfx1151);
        case YUUKA_ROUTE_MOE_MMQ: return validate_moe_gate_up_mmq(op, gfx1151);
        case YUUKA_ROUTE_MOE_F16: return validate_moe_gate_up_f16(op, gfx1151);
        case YUUKA_ROUTE_MOE_SELECTED: return validate_moe_gate_up_selected(op, gfx1151);
        default:
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown MOE_GATE_UP route %u", op->route);
    }
}

yuuka_status dispatch_moe_gate_up_route(const yuuka_op & op, const OpContext & ctx) {
    switch (op.route) {
        case YUUKA_ROUTE_MOE_GROUPED: return dispatch_moe_gate_up(op, ctx);
        case YUUKA_ROUTE_MOE_GROUPED_WS: return dispatch_moe_gate_up_grouped_ws(op, ctx);
        case YUUKA_ROUTE_MOE_Q8: return dispatch_moe_gate_up_q8(op, ctx);
        case YUUKA_ROUTE_MOE_MMQ: return dispatch_moe_gate_up_mmq(op, ctx);
        case YUUKA_ROUTE_MOE_F16: return dispatch_moe_gate_up_f16(op, ctx);
        case YUUKA_ROUTE_MOE_SELECTED: return dispatch_moe_gate_up_selected(op, ctx);
        default:
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown MOE_GATE_UP route %u", op.route);
    }
}

yuuka_status validate_moe_down_route(const yuuka_op * op, bool gfx1151) {
    switch (op->route) {
        case YUUKA_ROUTE_MOE_GROUPED: return validate_moe_down(op, gfx1151);
        case YUUKA_ROUTE_MOE_GROUPED_WS: return validate_moe_down_grouped_ws(op, gfx1151);
        case YUUKA_ROUTE_MOE_Q8: return validate_moe_down_q8(op, gfx1151);
        case YUUKA_ROUTE_MOE_MMQ: return validate_moe_down_mmq(op, gfx1151);
        case YUUKA_ROUTE_MOE_F16: return validate_moe_down_f16(op, gfx1151);
        case YUUKA_ROUTE_MOE_SELECTED: return validate_moe_down_selected(op, gfx1151);
        default:
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown MOE_DOWN route %u", op->route);
    }
}

yuuka_status dispatch_moe_down_route(const yuuka_op & op, const OpContext & ctx) {
    switch (op.route) {
        case YUUKA_ROUTE_MOE_GROUPED: return dispatch_moe_down(op, ctx);
        case YUUKA_ROUTE_MOE_GROUPED_WS: return dispatch_moe_down_grouped_ws(op, ctx);
        case YUUKA_ROUTE_MOE_Q8: return dispatch_moe_down_q8(op, ctx);
        case YUUKA_ROUTE_MOE_MMQ: return dispatch_moe_down_mmq(op, ctx);
        case YUUKA_ROUTE_MOE_F16: return dispatch_moe_down_f16(op, ctx);
        case YUUKA_ROUTE_MOE_SELECTED: return dispatch_moe_down_selected(op, ctx);
        default:
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown MOE_DOWN route %u", op.route);
    }
}

// Route selector on MOE_ROUTE: the generic route bins every assignment for the
// grouped experts; the selected route serves the one-row decode kernels and
// skips the counts and bins.
yuuka_status validate_moe_route_route(const yuuka_op * op, bool gfx1151) {
    switch (op->route) {
        case YUUKA_ROUTE_DEFAULT: return validate_moe_route(op, gfx1151);
        case YUUKA_ROUTE_MOE_ROUTE_SELECTED: return validate_moe_route_selected(op, gfx1151);
        default:
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown MOE_ROUTE route %u", op->route);
    }
}

yuuka_status dispatch_moe_route_route(const yuuka_op & op, const OpContext & ctx) {
    switch (op.route) {
        case YUUKA_ROUTE_DEFAULT: return dispatch_moe_route(op, ctx);
        case YUUKA_ROUTE_MOE_ROUTE_SELECTED: return dispatch_moe_route_selected(op, ctx);
        default:
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown MOE_ROUTE route %u", op.route);
    }
}
