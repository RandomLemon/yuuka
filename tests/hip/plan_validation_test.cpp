// Verifies that every legacy single-token plan operation is validated before it
// enters the plan. Undersized buffers must fail at yuuka_plan_add instead of
// reaching execution.
#include "slot_schema.h"
#include "yuuka_hip.h"

#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string>
#include <utility>

namespace {

bool expect(yuuka_status got, yuuka_status want, const char * name) {
    if (got == want) {
        std::printf("%s: %s\n", name, got == YUUKA_OK ? "accepted" : "rejected");
        return true;
    }
    std::fprintf(stderr, "%s: status %d, want %d (%s)\n", name, int(got), int(want),
                 yuuka_last_error());
    return false;
}

bool is_retired_op_code(uint32_t code) {
    switch (code) {
        case 17: case 18: case 19: case 20: case 21: case 24: case 26: case 27:
        case 28: case 29: case 44: case 45: case 47: case 48: case 49: case 50:
        case 51: case 67: case 68: case 69: case 71: case 72:
            return true;
        default:
            return false;
    }
}

// ABI 51 retired the 22 ABI 33/34 variant opcodes and reserved their numeric
// values so a stale caller is rejected explicitly instead of reaching a
// shifted slot.
bool test_retired_opcodes(yuuka_plan * plan, yuuka_buffer * roomy) {
    bool ok = true;
    int count = 0;
    for (uint32_t code = 1; code <= YUUKA_OP_GEMM_SWIGLU_Q8_TILED; ++code) {
        if (!is_retired_op_code(code)) continue;
        ++count;
        yuuka_op op{};
        op.code = code;
        for (int i = 0; i < 12; ++i) op.buf[i] = roomy;
        const yuuka_status status = yuuka_plan_add(plan, &op);
        const std::string message = yuuka_last_error() != nullptr ? yuuka_last_error() : "";
        char label[96];
        std::snprintf(label, sizeof(label), "retired op code %u rejected", code);
        ok = expect(status, YUUKA_ERR_UNSUPPORTED, label) && ok;
        if (message.find("unknown op code") == std::string::npos) {
            std::fprintf(stderr, "%s: error message %s does not name the unknown code\n",
                         label, message.c_str());
            ok = false;
        }
    }
    return ok && count == 22;
}

yuuka_op make_op(uint32_t code, yuuka_buffer * buf, uint32_t route = YUUKA_ROUTE_DEFAULT) {
    yuuka_op op{};
    op.code = code;
    op.route = route;
    bind_declared_slots(op, buf);
    return op;
}


// test_declared_slot_binding pins the slot contract: an operation may bind only
// the buffer slots ops.def declares for its (code, route) pair.
bool test_declared_slot_binding(yuuka_plan * plan, yuuka_buffer * roomy) {
    bool ok = true;
    yuuka_op op = make_op(YUUKA_OP_RMSNORM, roomy);
    op.n[0] = 8;
    op.f[0] = 1e-6f;
    ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "declared slots accepted") && ok;

    yuuka_op extra = op;
    extra.buf[3] = roomy;  // RMSNORM declares slots 0 to 2
    const yuuka_status status = yuuka_plan_add(plan, &extra);
    ok = expect(status, YUUKA_ERR_INVALID_ARGUMENT, "undeclared slot binding rejected") && ok;
    const char * message = yuuka_last_error();
    if (message == nullptr || std::strstr(message, "does not declare") == nullptr) {
        std::fprintf(stderr, "undeclared slot rejection message %s does not name the schema\n",
                     message != nullptr ? message : "(null)");
        ok = false;
    }
    return ok;
}

// test_undeclared_route pins the route contract: an operation may only use a
// route ops.def declares for its opcode, so a row declared for another opcode
// cannot make the route legal here.
bool test_undeclared_route(yuuka_plan * plan, yuuka_buffer * roomy) {
    bool ok = true;
    // ADD's validator does not look at the route, so only the declared route set
    // can reject this one.
    yuuka_op op = make_op(YUUKA_OP_ADD, roomy);
    op.n[0] = 4;
    op.route = 7;  // no row declares this route for ADD
    const yuuka_status status = yuuka_plan_add(plan, &op);
    ok = expect(status, YUUKA_ERR_INVALID_ARGUMENT, "undeclared route rejected") && ok;
    const char * message = yuuka_last_error();
    if (message == nullptr || std::strstr(message, "not declared by ops.def") == nullptr) {
        std::fprintf(stderr, "undeclared route rejection message %s does not name ops.def\n",
                     message != nullptr ? message : "(null)");
        ok = false;
    }
    return ok;
}

bool test_qsa_split_span(yuuka_device * device, yuuka_plan * plan) {
    // The split scratch holds one accumulator, maximum, and normalizer per
    // split and head. Derive its size from the ABI constant so the exact-fit
    // case tracks YUUKA_QSA_DECODE_SPLITS.
    constexpr uint64_t scratch_offset = 128;
    constexpr uint64_t scratch_bytes =
        uint64_t(YUUKA_QSA_DECODE_SPLITS) * 1 * (2 + 2) * sizeof(float);
    yuuka_buffer * arena = nullptr;
    if (yuuka_buffer_alloc(device, scratch_offset + scratch_bytes, &arena) != YUUKA_OK) {
        std::fprintf(stderr, "QSA validation setup: %s\n", yuuka_last_error());
        return false;
    }
    yuuka_op op{};
    op.code = YUUKA_OP_QSA_ATTENTION;
    for (int slot = 0; slot < 7; ++slot) op.buf[slot] = arena;
    op.off[1] = 16;
    op.off[2] = 48;
    op.off[3] = 80;
    op.off[4] = 88;
    op.off[5] = 92;
    op.off[6] = scratch_offset;
    op.n[0] = op.n[1] = op.n[4] = op.n[5] = 1;
    op.n[2] = op.n[3] = 2;
    op.u[0] = op.u[1] = 4;
    op.u[2] = YUUKA_DTYPE_F32;
    op.f[0] = 1.0f;
    bool ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "QSA split exact-fit scratch");
    op.off[6] += 4;
    ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT,
                "QSA split short scratch") && ok;
    op.off[6] = 0;
    ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT,
                "QSA split overlapping scratch") && ok;
    // ABI 46 adds the legacy fast-route selector on QSA_ATTENTION only, and
    // ABI 48 adds the unsplit P5.3 pipeline route on the same opcode.
    op.buf[6] = nullptr;
    op.route = YUUKA_ROUTE_QSA_LEGACY;
    ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "QSA legacy attention route") && ok;
    op.route = YUUKA_ROUTE_QSA_PIPE_UNSPLIT;
    ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "QSA unsplit pipeline route") && ok;
    op.route = 7;
    ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_UNSUPPORTED,
                "QSA unknown attention route") && ok;
    op.route = YUUKA_ROUTE_QSA_LEGACY;
    op.code = YUUKA_OP_QSA_SELECT;
    ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_UNSUPPORTED,
                "QSA route on select") && ok;
    op.route = YUUKA_ROUTE_QSA_PIPE_UNSPLIT;
    ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_UNSUPPORTED,
                "QSA unsplit route on select") && ok;
    yuuka_buffer_free(arena);
    return ok;
}

bool test_split_attention_validation(yuuka_device * device, yuuka_buffer * table,
                                     yuuka_dtype dtype) {
    constexpr uint64_t heads = 4, head_dim = 256, capacity = 16;
    constexpr uint64_t scratch_bytes = heads * (4 * (head_dim + 2) + 1) * sizeof(float);
    const uint64_t pool_bytes = capacity *
        (dtype == YUUKA_DTYPE_Q8_0 ? head_dim / 32 * 34 : head_dim * sizeof(float));
    const uint64_t pool_offset = dtype == YUUKA_DTYPE_Q8_0 ? 2 : 16;
    yuuka_buffer * io = nullptr;
    yuuka_buffer * pool = nullptr;
    yuuka_buffer * short_pool = nullptr;
    yuuka_buffer * scratch = nullptr;
    yuuka_buffer * short_scratch = nullptr;
    yuuka_plan * plan = nullptr;
    bool ok = yuuka_buffer_alloc(device, scratch_bytes, &io) == YUUKA_OK &&
              yuuka_buffer_alloc(device, pool_offset + pool_bytes, &pool) == YUUKA_OK &&
              yuuka_buffer_alloc(device, pool_offset + pool_bytes - 1, &short_pool) == YUUKA_OK &&
              yuuka_buffer_alloc(device, scratch_bytes, &scratch) == YUUKA_OK &&
              yuuka_buffer_alloc(device, scratch_bytes - 1, &short_scratch) == YUUKA_OK &&
              yuuka_plan_create(device, &plan) == YUUKA_OK;
    if (ok) {
        yuuka_op op{};
        op.code = YUUKA_OP_ATTENTION_PREFILL;
        op.route = YUUKA_ROUTE_ATTENTION_PREFILL_PAGED;
        op.flags = YUUKA_OP_FLAG_PREFILL_SPLIT_4;
        op.buf[0] = io;
        op.buf[1] = op.buf[2] = pool;
        op.buf[3] = io;
        op.buf[4] = table;
        op.buf[6] = scratch;
        op.off[1] = op.off[2] = pool_offset;
        op.off[3] = 2 * heads * head_dim * sizeof(float);
        op.n[0] = 1;
        op.n[1] = heads;
        op.n[2] = op.n[3] = head_dim;
        op.n[4] = 1;
        op.u[0] = op.u[1] = capacity;
        op.u[2] = dtype;
        const auto add = [&](const yuuka_op & desc, yuuka_status status, const char * name) {
            ok = expect(yuuka_plan_add(plan, &desc), status, name) && ok;
        };
        std::printf("Split attention validation dtype=%u\n", dtype);
        add(op, YUUKA_OK, "split exact-fit pool and scratch");
        yuuka_op bad = op;
        bad.buf[1] = short_pool;
        add(bad, YUUKA_ERR_INVALID_ARGUMENT, "split key pool one byte short");
        bad = op;
        bad.buf[2] = short_pool;
        add(bad, YUUKA_ERR_INVALID_ARGUMENT, "split value pool one byte short");
        bad = op;
        bad.off[1] = 1;
        add(bad, YUUKA_ERR_INVALID_ARGUMENT, "split key pool unaligned");
        bad = op;
        bad.buf[6] = short_scratch;
        add(bad, YUUKA_ERR_INVALID_ARGUMENT, "split scratch one byte short");
        bad.buf[6] = io;
        add(bad, YUUKA_ERR_INVALID_ARGUMENT, "split scratch aliases query");
        bad.buf[6] = nullptr;
        add(bad, YUUKA_ERR_INVALID_ARGUMENT, "forced split without scratch");
        bad = op;
        bad.off[6] = 1;
        add(bad, YUUKA_ERR_INVALID_ARGUMENT, "split scratch unaligned");
        bad = op;
        bad.n[2] = bad.n[3] = 128;
        add(bad, YUUKA_ERR_UNSUPPORTED, "split unsupported head width");
        bad = op;
        bad.u[3] = 1;
        add(bad, YUUKA_ERR_UNSUPPORTED, "split dense query");
        bad = op;
        bad.u[2] = YUUKA_DTYPE_Q4_K;
        add(bad, YUUKA_ERR_UNSUPPORTED, "split unsupported KV dtype");
        bad = op;
        bad.flags |= YUUKA_OP_FLAG_PREFILL_ATTENTION_TILED;
        add(bad, YUUKA_ERR_UNSUPPORTED, "split with forced tiled flag");
        bad = op;
        bad.flags |= 1u << 31;
        add(bad, YUUKA_ERR_UNSUPPORTED, "split with unknown flag");
    } else {
        std::fprintf(stderr, "split validation setup: %s\n", yuuka_last_error());
    }
    if (plan != nullptr) yuuka_plan_destroy(plan);
    for (auto * buf : {io, pool, short_pool, scratch, short_scratch}) {
        if (buf != nullptr) yuuka_buffer_free(buf);
    }
    return ok;
}

// test_moe_f16_wide_validation pins the ABI 43 wide F16 MoE output-tile flag:
// the wide tile needs the tiled non-reference route, and the down projection
// needs a 256-aligned hidden width. A valid tiled wide gate/up and down plan is
// accepted alongside the rejected combinations.
bool test_moe_f16_wide_validation(yuuka_device * device, yuuka_plan * plan) {
    constexpr uint64_t hidden = 256, ffn = 256, rows = 16, experts = 1, used = 1;
    uint64_t padded_rows = 0;
    yuuka_moe_f16_tiles_layout layout{};
    if (!yuuka_moe_padded_rows(rows, experts, used, &padded_rows) ||
        !yuuka_moe_f16_tiles_compute_layout(rows, experts, used, &layout)) {
        std::fprintf(stderr, "F16 MoE wide validation layout failed\n");
        return false;
    }
    const uint64_t row_bytes = 144; // Q4_K row of 256 values
    yuuka_buffer * norm = nullptr;
    yuuka_buffer * gate = nullptr;
    yuuka_buffer * up = nullptr;
    yuuka_buffer * down = nullptr;
    yuuka_buffer * counts = nullptr;
    yuuka_buffer * assign_rows = nullptr;
    yuuka_buffer * assign_slots = nullptr;
    yuuka_buffer * act = nullptr;
    yuuka_buffer * out = nullptr;
    yuuka_buffer * offsets = nullptr;
    yuuka_buffer * tiles = nullptr;
    bool ok =
        yuuka_buffer_alloc(device, rows * hidden * 2, &norm) == YUUKA_OK &&
        yuuka_buffer_alloc(device, experts * ffn * row_bytes, &gate) == YUUKA_OK &&
        yuuka_buffer_alloc(device, experts * ffn * row_bytes, &up) == YUUKA_OK &&
        yuuka_buffer_alloc(device, experts * hidden * row_bytes, &down) == YUUKA_OK &&
        yuuka_buffer_alloc(device, experts * 4, &counts) == YUUKA_OK &&
        yuuka_buffer_alloc(device, padded_rows * 4, &assign_rows) == YUUKA_OK &&
        yuuka_buffer_alloc(device, padded_rows * 4, &assign_slots) == YUUKA_OK &&
        yuuka_buffer_alloc(device, padded_rows * ffn * 2, &act) == YUUKA_OK &&
        yuuka_buffer_alloc(device, rows * used * hidden * 4, &out) == YUUKA_OK &&
        yuuka_buffer_alloc(device, experts * 4, &offsets) == YUUKA_OK &&
        yuuka_buffer_alloc(device, layout.total_bytes + 16, &tiles) == YUUKA_OK;
    if (!ok) {
        std::fprintf(stderr, "F16 MoE wide validation setup: %s\n", yuuka_last_error());
    } else {
        const auto add = [&](const yuuka_op & desc, yuuka_status status, const char * name) {
            ok = expect(yuuka_plan_add(plan, &desc), status, name) && ok;
        };
        yuuka_op gate_op{};
        gate_op.code = YUUKA_OP_MOE_GATE_UP;
        gate_op.route = YUUKA_ROUTE_MOE_F16;
        gate_op.buf[0] = norm;
        gate_op.buf[1] = gate;
        gate_op.buf[2] = up;
        gate_op.buf[3] = counts;
        gate_op.buf[4] = assign_rows;
        gate_op.buf[5] = act;
        gate_op.buf[6] = offsets;
        gate_op.n[0] = hidden;
        gate_op.n[1] = ffn;
        gate_op.n[2] = rows;
        gate_op.n[3] = experts;
        gate_op.n[4] = used;
        gate_op.u[0] = YUUKA_DTYPE_Q4_K;
        yuuka_op wide = gate_op;
        wide.flags = YUUKA_OP_FLAG_MOE_F16_TILES | YUUKA_OP_FLAG_MOE_F16_WIDE;
        wide.buf[7] = tiles;
        add(wide, YUUKA_OK, "F16 MoE wide gate/up");
        yuuka_op bad = wide;
        bad.flags = YUUKA_OP_FLAG_MOE_F16_WIDE;
        bad.buf[7] = nullptr;
        add(bad, YUUKA_ERR_UNSUPPORTED, "F16 MoE wide gate/up without tiles");
        bad = wide;
        bad.flags |= YUUKA_OP_FLAG_MOE_F16_REFERENCE;
        add(bad, YUUKA_ERR_UNSUPPORTED, "F16 MoE wide gate/up with reference route");

        yuuka_op down_op{};
        down_op.code = YUUKA_OP_MOE_DOWN;
        down_op.route = YUUKA_ROUTE_MOE_F16;
        down_op.buf[0] = act;
        down_op.buf[1] = down;
        down_op.buf[2] = counts;
        down_op.buf[3] = assign_rows;
        down_op.buf[4] = assign_slots;
        down_op.buf[5] = out;
        down_op.buf[6] = offsets;
        down_op.n[0] = ffn;
        down_op.n[1] = hidden;
        down_op.n[2] = rows;
        down_op.n[3] = experts;
        down_op.n[4] = used;
        down_op.u[0] = YUUKA_DTYPE_Q4_K;
        yuuka_op wide_down = down_op;
        wide_down.flags = YUUKA_OP_FLAG_MOE_F16_TILES | YUUKA_OP_FLAG_MOE_F16_WIDE;
        wide_down.buf[7] = tiles;
        add(wide_down, YUUKA_OK, "F16 MoE wide down");
        bad = wide_down;
        bad.flags = YUUKA_OP_FLAG_MOE_F16_WIDE;
        bad.buf[7] = nullptr;
        add(bad, YUUKA_ERR_UNSUPPORTED, "F16 MoE wide down without tiles");
        bad = wide_down;
        bad.flags |= YUUKA_OP_FLAG_MOE_F16_REFERENCE;
        add(bad, YUUKA_ERR_UNSUPPORTED, "F16 MoE wide down with reference route");
        bad = wide_down;
        bad.n[1] = 128;
        add(bad, YUUKA_ERR_UNSUPPORTED, "F16 MoE wide down with 128-aligned hidden");
    }
    for (yuuka_buffer * buf : {norm, gate, up, down, counts, assign_rows, assign_slots,
                               act, out, offsets, tiles}) {
        if (buf != nullptr) yuuka_buffer_free(buf);
    }
    return ok;
}

} // namespace

// test_ssm_conv_validation pins the admission of the fused SSM convolution
// flags: the GEMM needs the wide F16 path's F16 activation, the production
// 256-channel/512-thread tile, a 256-aligned convolution width, and the raw-row
// and tap slots; the recurrent op needs the four-tap kernel and 16-byte aligned
// spans.
bool test_ssm_conv_validation(yuuka_device * device, yuuka_plan * plan) {
    constexpr uint64_t n_in = 256, n_out = 256, rows = 128;
    constexpr uint64_t weight_bytes = (n_in / 32) * 34 * n_out;
    constexpr uint64_t input_bytes = n_in * rows * 2;
    constexpr uint64_t output_bytes = n_out * rows * 4;
    constexpr uint64_t tap_bytes = n_out * 4 * 4;
    yuuka_buffer * weights = nullptr;
    yuuka_buffer * input = nullptr;
    yuuka_buffer * out = nullptr;
    yuuka_buffer * raw = nullptr;
    yuuka_buffer * taps = nullptr;
    yuuka_buffer * short_taps = nullptr;
    bool ok = yuuka_buffer_alloc(device, weight_bytes, &weights) == YUUKA_OK &&
              yuuka_buffer_alloc(device, input_bytes, &input) == YUUKA_OK &&
              yuuka_buffer_alloc(device, 16 + output_bytes, &out) == YUUKA_OK &&
              yuuka_buffer_alloc(device, output_bytes, &raw) == YUUKA_OK &&
              yuuka_buffer_alloc(device, tap_bytes, &taps) == YUUKA_OK &&
              yuuka_buffer_alloc(device, tap_bytes - 4, &short_taps) == YUUKA_OK;
    if (!ok) {
        std::fprintf(stderr, "SSM conv validation setup: %s\n", yuuka_last_error());
        return false;
    }
    yuuka_op op{};
    op.code = YUUKA_OP_GEMM;
    op.flags = YUUKA_OP_FLAG_F16_ACT | YUUKA_OP_FLAG_SSM_CONV;
    op.buf[0] = weights;
    op.buf[1] = input;
    op.buf[2] = out;
    op.buf[3] = raw;
    op.buf[4] = taps;
    op.n[0] = n_in;
    op.n[1] = n_out;
    op.n[2] = rows;
    op.u[0] = YUUKA_DTYPE_Q8_0;
    op.u[1] = YUUKA_GEMM_PATH_F16_128;
    op.u[2] = 256;
    op.u[3] = 512;
    const auto add = [&](const yuuka_op & desc, yuuka_status status, const char * name) {
        ok = expect(yuuka_plan_add(plan, &desc), status, name) && ok;
    };
    add(op, YUUKA_OK, "SSM conv GEMM");
    yuuka_op legacy = op;
    legacy.route = YUUKA_ROUTE_GEMM_F16_LEGACY;
    add(legacy, YUUKA_OK, "SSM conv GEMM legacy route");
    yuuka_op bad_tile = op;
    bad_tile.u[2] = 128;
    add(bad_tile, YUUKA_ERR_INVALID_ARGUMENT, "SSM conv GEMM with the 128-channel tile");
    yuuka_op bad_threads = op;
    bad_threads.u[3] = 256;
    add(bad_threads, YUUKA_ERR_INVALID_ARGUMENT, "SSM conv GEMM with the 256-thread layout");
    yuuka_op bad = op;
    bad.route = 2;
    add(bad, YUUKA_ERR_UNSUPPORTED, "wide F16 GEMM unknown route");
    bad = op;
    bad.u[1] = YUUKA_GEMM_PATH_WMMA;
    bad.u[2] = 0;
    bad.u[3] = 0;
    bad.flags = 0;
    bad.route = YUUKA_ROUTE_GEMM_F16_LEGACY;
    add(bad, YUUKA_ERR_UNSUPPORTED, "legacy F16 route on the WMMA path");
    bad = op;
    bad.buf[3] = nullptr;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "SSM conv GEMM without raw rows");
    bad = op;
    bad.buf[4] = nullptr;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "SSM conv GEMM without taps");
    bad = op;
    bad.buf[4] = short_taps;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "SSM conv GEMM with short taps");
    bad = op;
    bad.flags = YUUKA_OP_FLAG_SSM_CONV;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "SSM conv GEMM without F16 activation");
    bad = op;
    bad.u[2] = 128;
    add(bad, YUUKA_ERR_UNSUPPORTED, "SSM conv GEMM with the reference channel tile");
    bad = op;
    bad.u[3] = 256;
    add(bad, YUUKA_ERR_UNSUPPORTED, "SSM conv GEMM with the transpose thread layout");
    bad = op;
    bad.n[1] = 384;
    add(bad, YUUKA_ERR_UNSUPPORTED, "SSM conv GEMM with a non-256-aligned width");
    bad = op;
    bad.off[2] = 4;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "SSM conv GEMM with a misaligned output");

    // Recurrent chunk admission for the applied flag.
    constexpr uint64_t groups = 1, heads = 1, state = 128, inner = state;
    constexpr uint64_t conv_dim = 2 * groups * state + inner;
    constexpr uint64_t chunk_rows = 128;
    constexpr uint64_t conv_state_bytes = conv_dim * 3 * 4;
    constexpr uint64_t rec_state_bytes = heads * state * state * 4;
    constexpr uint64_t rows_bytes = chunk_rows * conv_dim * 4;
    constexpr uint64_t inner_bytes = chunk_rows * inner * 4;
    constexpr uint64_t gate_bytes = chunk_rows * heads * 4;
    constexpr uint64_t conv_weight_bytes = conv_dim * 4 * 4;
    constexpr uint64_t prepared_bytes =
        chunk_rows * (conv_dim - inner + 2 * heads) * 4;
    yuuka_buffer * conv_state = nullptr;
    yuuka_buffer * rec_state = nullptr;
    yuuka_buffer * qkv = nullptr;
    yuuka_buffer * z = nullptr;
    yuuka_buffer * alpha = nullptr;
    yuuka_buffer * beta = nullptr;
    yuuka_buffer * conv_weights = nullptr;
    yuuka_buffer * dt = nullptr;
    yuuka_buffer * av = nullptr;
    yuuka_buffer * norm = nullptr;
    yuuka_buffer * gdn_out = nullptr;
    yuuka_buffer * conv = nullptr;
    yuuka_buffer * prepared = nullptr;
    ok = yuuka_buffer_alloc(device, conv_state_bytes, &conv_state) == YUUKA_OK &&
         yuuka_buffer_alloc(device, rec_state_bytes, &rec_state) == YUUKA_OK &&
         yuuka_buffer_alloc(device, 16 + rows_bytes, &qkv) == YUUKA_OK &&
         yuuka_buffer_alloc(device, inner_bytes, &z) == YUUKA_OK &&
         yuuka_buffer_alloc(device, gate_bytes, &alpha) == YUUKA_OK &&
         yuuka_buffer_alloc(device, gate_bytes, &beta) == YUUKA_OK &&
         yuuka_buffer_alloc(device, conv_weight_bytes, &conv_weights) == YUUKA_OK &&
         yuuka_buffer_alloc(device, heads * 4, &dt) == YUUKA_OK &&
         yuuka_buffer_alloc(device, heads * 4, &av) == YUUKA_OK &&
         yuuka_buffer_alloc(device, state * 4, &norm) == YUUKA_OK &&
         yuuka_buffer_alloc(device, inner_bytes, &gdn_out) == YUUKA_OK &&
         yuuka_buffer_alloc(device, rows_bytes, &conv) == YUUKA_OK &&
         yuuka_buffer_alloc(device, prepared_bytes, &prepared) == YUUKA_OK;
    if (!ok) {
        std::fprintf(stderr, "SSM conv recurrent validation setup: %s\n", yuuka_last_error());
        yuuka_buffer_free(short_taps);
        yuuka_buffer_free(taps);
        yuuka_buffer_free(raw);
        yuuka_buffer_free(out);
        yuuka_buffer_free(input);
        yuuka_buffer_free(weights);
        return false;
    }
    yuuka_op rec{};
    rec.code = YUUKA_OP_RECURRENT_CHUNK;
    rec.flags = YUUKA_OP_FLAG_SSM_CONV_APPLIED;
    rec.buf[0] = conv_state;
    rec.buf[1] = rec_state;
    rec.buf[2] = qkv;
    rec.buf[3] = z;
    rec.buf[4] = alpha;
    rec.buf[5] = beta;
    rec.buf[6] = conv_weights;
    rec.buf[7] = dt;
    rec.buf[8] = av;
    rec.buf[9] = norm;
    rec.buf[10] = gdn_out;
    rec.buf[11] = conv;
    rec.buf[13] = prepared;
    rec.n[0] = chunk_rows;
    rec.n[1] = groups;
    rec.n[2] = heads;
    rec.n[3] = state;
    rec.n[4] = conv_dim;
    rec.n[5] = inner;
    rec.u[0] = 4;
    rec.u[1] = YUUKA_GATE_SIGMOID;
    rec.f[0] = 1e-6f;
    rec.f[1] = 1.0f;
    add(rec, YUUKA_OK, "convolved recurrent chunk");
    bad = rec;
    bad.u[0] = 2;
    add(bad, YUUKA_ERR_UNSUPPORTED, "convolved recurrent chunk with a two-tap kernel");
    bad = rec;
    bad.off[2] = 4;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "convolved recurrent chunk with a misaligned qkv");
    bad = rec;
    bad.off[11] = 4;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "convolved recurrent chunk with a misaligned output");
    bad = rec;
    bad.flags |= 0x80000000u;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "convolved recurrent chunk with unknown flags");

    // ABI 47 adds the fused row-split route to RECURRENT_CHUNK. It is selected
    // only on the fast qwen4exp planner route but is validated at plan-add time
    // on every target: it needs the 128-wide state, an 8-byte aligned state
    // span, and neither of the chunk/prepared scratch slots.
    yuuka_op split = rec;
    split.flags = 0;
    split.buf[13] = nullptr;
    split.route = YUUKA_ROUTE_GDN_ROWSPLIT;
    add(split, YUUKA_OK, "row-split recurrent chunk");
    bad = split;
    bad.route = 2;
    add(bad, YUUKA_ERR_UNSUPPORTED, "unknown recurrent chunk route");
    bad = split;
    bad.buf[13] = prepared;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT,
        "row-split recurrent chunk with prepared scratch");
    bad = split;
    bad.buf[12] = prepared;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT,
        "row-split recurrent chunk with chunk scratch");
    bad = split;
    bad.n[3] = 64;
    bad.n[5] = 64;
    bad.n[4] = 2 * groups * 64 + 64;
    add(bad, YUUKA_ERR_UNSUPPORTED,
        "row-split recurrent chunk with a 64-wide state");
    bad = split;
    bad.off[1] = 4;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT,
        "row-split recurrent chunk with a misaligned state");

    yuuka_buffer_free(prepared);
    yuuka_buffer_free(conv);
    yuuka_buffer_free(gdn_out);
    yuuka_buffer_free(norm);
    yuuka_buffer_free(av);
    yuuka_buffer_free(dt);
    yuuka_buffer_free(conv_weights);
    yuuka_buffer_free(beta);
    yuuka_buffer_free(alpha);
    yuuka_buffer_free(z);
    yuuka_buffer_free(qkv);
    yuuka_buffer_free(rec_state);
    yuuka_buffer_free(conv_state);
    yuuka_buffer_free(short_taps);
    yuuka_buffer_free(taps);
    yuuka_buffer_free(raw);
    yuuka_buffer_free(out);
    yuuka_buffer_free(input);
    yuuka_buffer_free(weights);
    return ok;
}

// test_attn_projection_validation pins the admission of the two attention
// projection epilogue flags on the wide F16 GEMM: the query/indexer norm+RoPE
// form, the key norm+RoPE+paged-store form, and the value paged-store form,
// plus their shape, field, buffer, alignment, and overlap rejections.
bool test_attn_projection_validation(yuuka_device * device, yuuka_plan * plan) {
    constexpr uint64_t n_in = 256, n_out = 512, rows = 128;
    constexpr uint64_t weight_bytes = (n_in / 32) * 34 * n_out;
    constexpr uint64_t input_bytes = n_in * rows * 2;
    constexpr uint64_t output_bytes = n_out * rows * 4;
    constexpr uint64_t norm_bytes = 256 * 4;
    constexpr uint64_t block = 16, capacity = 512;
    constexpr uint64_t table_bytes = (capacity / block) * 4;
    constexpr uint64_t pool_bytes = capacity * n_out * 2;
    yuuka_buffer * weights = nullptr;
    yuuka_buffer * input = nullptr;
    yuuka_buffer * output = nullptr;
    yuuka_buffer * norm = nullptr;
    yuuka_buffer * table = nullptr;
    yuuka_buffer * pool = nullptr;
    yuuka_buffer * short_pool = nullptr;
    bool ok = yuuka_buffer_alloc(device, weight_bytes, &weights) == YUUKA_OK &&
              yuuka_buffer_alloc(device, input_bytes, &input) == YUUKA_OK &&
              yuuka_buffer_alloc(device, 16 + output_bytes, &output) == YUUKA_OK &&
              yuuka_buffer_alloc(device, norm_bytes, &norm) == YUUKA_OK &&
              yuuka_buffer_alloc(device, table_bytes, &table) == YUUKA_OK &&
              yuuka_buffer_alloc(device, pool_bytes, &pool) == YUUKA_OK &&
              yuuka_buffer_alloc(device, pool_bytes - 1, &short_pool) == YUUKA_OK;
    if (!ok) {
        std::fprintf(stderr, "attention projection validation setup: %s\n", yuuka_last_error());
        return false;
    }
    const auto add = [&](const yuuka_op & desc, yuuka_status status, const char * name) {
        ok = expect(yuuka_plan_add(plan, &desc), status, name) && ok;
    };
    yuuka_op query{};
    query.code = YUUKA_OP_GEMM;
    query.flags = YUUKA_OP_FLAG_F16_ACT | YUUKA_OP_FLAG_ATTN_NORM_ROPE;
    query.buf[0] = weights;
    query.buf[1] = input;
    query.buf[2] = output;
    query.buf[3] = norm;
    query.n[0] = n_in;
    query.n[1] = n_out;
    query.n[2] = rows;
    query.n[3] = 256;  // head dim
    query.n[4] = 512;  // head stride
    query.n[5] = 64;   // rotary dim
    query.u[0] = YUUKA_DTYPE_Q8_0;
    query.u[1] = YUUKA_GEMM_PATH_F16_128;
    query.f[0] = 1e-6f;
    query.f[1] = 1e7f;
    add(query, YUUKA_OK, "attention query norm/RoPE epilogue");
    yuuka_op legacy_query = query;
    legacy_query.route = YUUKA_ROUTE_GEMM_F16_LEGACY;
    add(legacy_query, YUUKA_OK, "attention query norm/RoPE legacy route");
    yuuka_op bad = query;
    bad.route = 7;
    add(bad, YUUKA_ERR_UNSUPPORTED, "attention query epilogue unknown route");
    bad = query;
    bad.flags = YUUKA_OP_FLAG_ATTN_NORM_ROPE;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "attention epilogue without F16 activation");
    bad = query;
    bad.u[1] = YUUKA_GEMM_PATH_WMMA;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "attention epilogue on non-wide path");
    bad = query;
    bad.flags |= YUUKA_OP_FLAG_SSM_CONV;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "attention epilogue with SSM convolution");
    bad = query;
    bad.u[2] = 1;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "attention norm/RoPE with nonzero u[2]");
    bad = query;
    bad.n[5] = 128;
    add(bad, YUUKA_ERR_UNSUPPORTED, "attention RoPE with a wide rotation");
    bad = query;
    bad.n[3] = 192;
    add(bad, YUUKA_ERR_UNSUPPORTED, "attention head width not tiling 256");
    bad = query;
    bad.f[0] = 0.0f;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "attention eps zero");
    bad = query;
    bad.f[2] = 1.5f;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "attention fractional displacement");
    bad = query;
    bad.buf[3] = nullptr;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "attention norm weights missing");
    bad = query;
    bad.off[2] = 4;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "attention output misaligned");
    bad = query;
    bad.n[1] = 384;
    add(bad, YUUKA_ERR_UNSUPPORTED, "attention output width not 256-aligned");

    yuuka_op key{};
    key.code = YUUKA_OP_GEMM;
    key.flags = YUUKA_OP_FLAG_F16_ACT | YUUKA_OP_FLAG_ATTN_NORM_ROPE |
                YUUKA_OP_FLAG_ATTN_KV_STORE;
    key.buf[0] = weights;
    key.buf[1] = input;
    key.buf[2] = pool;
    key.buf[3] = table;
    key.buf[4] = norm;
    key.n[0] = n_in;
    key.n[1] = n_out;
    key.n[2] = rows;
    key.n[3] = 256;  // head dim
    key.n[4] = 64;   // rotary dim
    key.n[5] = block;
    key.u[0] = YUUKA_DTYPE_Q8_0;
    key.u[1] = YUUKA_GEMM_PATH_F16_128;
    key.u[2] = capacity;
    key.u[3] = YUUKA_DTYPE_F16;
    key.f[0] = 1e-6f;
    key.f[1] = 1e7f;
    add(key, YUUKA_OK, "attention key norm/RoPE/KV epilogue");
    bad = key;
    bad.buf[3] = nullptr;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "attention key without block table");
    bad = key;
    bad.n[5] = 0;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "attention key with zero block size");
    bad = key;
    bad.u[2] = rows - 1;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "attention key capacity below rows");
    bad = key;
    bad.u[3] = YUUKA_DTYPE_BF16;
    add(bad, YUUKA_ERR_UNSUPPORTED, "attention key with unsupported pool dtype");
    bad = key;
    bad.buf[2] = short_pool;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "attention key with short pool");
    bad = key;
    bad.n[3] = 0;
    add(bad, YUUKA_ERR_UNSUPPORTED, "attention key without head width");
    bad = key;
    bad.f[2] = 0.5f;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "attention key fractional displacement");

    yuuka_op value{};
    value.code = YUUKA_OP_GEMM;
    value.flags = YUUKA_OP_FLAG_F16_ACT | YUUKA_OP_FLAG_ATTN_KV_STORE;
    value.buf[0] = weights;
    value.buf[1] = input;
    value.buf[2] = pool;
    value.buf[3] = table;
    value.n[0] = n_in;
    value.n[1] = n_out;
    value.n[2] = rows;
    value.n[3] = 0;
    value.n[4] = 0;
    value.n[5] = block;
    value.u[0] = YUUKA_DTYPE_Q8_0;
    value.u[1] = YUUKA_GEMM_PATH_F16_128;
    value.u[2] = capacity;
    value.u[3] = YUUKA_DTYPE_F16;
    add(value, YUUKA_OK, "attention value KV epilogue");
    bad = value;
    bad.n[3] = 256;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "attention value with head layout fields");

    yuuka_buffer_free(short_pool);
    yuuka_buffer_free(pool);
    yuuka_buffer_free(table);
    yuuka_buffer_free(norm);
    yuuka_buffer_free(output);
    yuuka_buffer_free(input);
    yuuka_buffer_free(weights);
    return ok;
}

// test_hc_mix_retile_validation pins the ABI 45 HC_UP_READ_MIX_Q8 route and
// input-mode contract: the production route, the legacy route, the fused
// scaled-SiLU input mode, and the invalid route/mode/flag/scale rejections.
bool test_hc_mix_retile_validation(yuuka_device * device, yuuka_plan * plan) {
    constexpr uint64_t rows = 128, hidden = 128, streams = 4, rank = 64;
    constexpr uint64_t row_bytes = (rank / 32) * 34;
    constexpr uint64_t weight_bytes = streams * hidden * row_bytes;
    constexpr uint64_t out_bytes = rows * hidden * 4;
    constexpr uint64_t input_bytes = rows * rank * 4;
    constexpr uint64_t residual_bytes = rows * streams * hidden * 4;
    constexpr uint64_t scale_bytes = rows * streams * 4;
    constexpr uint64_t norm_bytes = streams * hidden * 4;
    yuuka_buffer * out = nullptr;
    yuuka_buffer * x = nullptr;
    yuuka_buffer * w = nullptr;
    yuuka_buffer * residual = nullptr;
    yuuka_buffer * scales = nullptr;
    yuuka_buffer * norm = nullptr;
    bool ok = yuuka_buffer_alloc(device, out_bytes + 16, &out) == YUUKA_OK &&
              yuuka_buffer_alloc(device, input_bytes + 16, &x) == YUUKA_OK &&
              yuuka_buffer_alloc(device, weight_bytes + 16, &w) == YUUKA_OK &&
              yuuka_buffer_alloc(device, residual_bytes + 16, &residual) == YUUKA_OK &&
              yuuka_buffer_alloc(device, scale_bytes + 16, &scales) == YUUKA_OK &&
              yuuka_buffer_alloc(device, norm_bytes + 16, &norm) == YUUKA_OK;
    if (!ok) {
        std::fprintf(stderr, "HC up/mix validation setup: %s\n", yuuka_last_error());
    } else {
        const auto add = [&](const yuuka_op & desc, yuuka_status status, const char * name) {
            ok = expect(yuuka_plan_add(plan, &desc), status, name) && ok;
        };
        yuuka_op op{};
        op.code = YUUKA_OP_HC_UP_READ_MIX_Q8;
        op.buf[0] = out;
        op.buf[1] = x;
        op.buf[2] = w;
        op.buf[3] = residual;
        op.buf[4] = scales;
        op.buf[5] = norm;
        op.n[0] = rank;
        op.n[1] = hidden;
        op.n[2] = streams;
        op.n[3] = rows;
        op.u[0] = YUUKA_DTYPE_Q8_0;
        op.u[1] = 0;
        add(op, YUUKA_OK, "HC up/mix production route");
        yuuka_op legacy = op;
        legacy.route = YUUKA_ROUTE_HC_MIX_LEGACY;
        add(legacy, YUUKA_OK, "HC up/mix legacy route");
        yuuka_op scaled = op;
        scaled.u[1] = YUUKA_HC_MIX_INPUT_SCALED_SILU;
        scaled.f[0] = 0.25f;
        add(scaled, YUUKA_OK, "HC up/mix scaled-SiLU input");
        yuuka_op bad = op;
        bad.route = 7;
        add(bad, YUUKA_ERR_UNSUPPORTED, "HC up/mix unknown route");
        bad = op;
        bad.u[1] = 7;
        add(bad, YUUKA_ERR_INVALID_ARGUMENT, "HC up/mix unknown input mode");
        bad = scaled;
        bad.flags = YUUKA_OP_FLAG_HC_INPUT_F16;
        add(bad, YUUKA_ERR_INVALID_ARGUMENT, "HC up/mix F16 scaled-SiLU");
        bad = scaled;
        bad.f[0] = std::numeric_limits<float>::quiet_NaN();
        add(bad, YUUKA_ERR_INVALID_ARGUMENT, "HC up/mix NaN scale");
        bad = scaled;
        bad.f[0] = std::numeric_limits<float>::infinity();
        add(bad, YUUKA_ERR_INVALID_ARGUMENT, "HC up/mix infinite scale");
    }
    for (auto * buf : {out, x, w, residual, scales, norm}) {
        if (buf != nullptr) yuuka_buffer_free(buf);
    }
    return ok;
}

// The execute-time guard only reads the device pointer of a buffer handle.
// No public call produces an invalidated handle, so the guard test mirrors the
// opaque handle layout to reach that check with a null device allocation.
struct NullBufferHandle {
    void * ptr;
    uint64_t bytes;
};

bool test_plan_path_guards(yuuka_device * device, yuuka_buffer * roomy) {
    yuuka_plan * plan = nullptr;
    yuuka_stream * stream = nullptr;
    bool ok = yuuka_plan_create(device, &plan) == YUUKA_OK &&
              yuuka_stream_create(device, &stream) == YUUKA_OK;
    if (!ok) {
        std::fprintf(stderr, "plan guard setup: %s\n", yuuka_last_error());
        yuuka_plan_destroy(plan);
        yuuka_stream_destroy(stream);
        return false;
    }
    for (uint32_t code : {0u, uint32_t(YUUKA_OP_GEMM_SWIGLU_Q8_TILED) + 1}) {
        yuuka_op op = make_op(code, roomy);
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_UNSUPPORTED,
                    code == 0 ? "opcode below range" : "opcode above range") && ok;
    }
    uint32_t codes[1] = {};
    uint64_t times[1] = {};
    uint64_t count = 1;
    ok = expect(yuuka_plan_execute_profiled(plan, stream, 0, 0, 1, codes, times, 1,
                                            &count, nullptr),
                YUUKA_OK, "rejected opcodes were not appended") && ok;
    if (count != 0) {
        std::fprintf(stderr, "rejected opcodes left %llu plan ops\n",
                     static_cast<unsigned long long>(count));
        ok = false;
    }
    // Every active enum value owns a descriptor row; ABI 51 retired numeric
    // holes report "unknown op code" and no other code may do so.
    for (uint32_t code = YUUKA_OP_GEMV; code <= YUUKA_OP_GEMM_SWIGLU_Q8_TILED; ++code) {
        yuuka_plan * coverage = nullptr;
        if (yuuka_plan_create(device, &coverage) != YUUKA_OK) {
            std::fprintf(stderr, "descriptor coverage create: %s\n", yuuka_last_error());
            ok = false;
            break;
        }
        yuuka_op op{};
        op.code = code;
        const yuuka_status status = yuuka_plan_add(coverage, &op);
        const char * message = yuuka_last_error();
        const bool unknown_code = status == YUUKA_ERR_UNSUPPORTED && message != nullptr &&
            std::strstr(message, "unknown op code") != nullptr;
        if (!is_retired_op_code(code) && unknown_code) {
            std::fprintf(stderr, "opcode %u has no descriptor row\n", code);
            ok = false;
        }
        if (is_retired_op_code(code) && !unknown_code) {
            std::fprintf(stderr, "retired opcode %u did not fail as unknown\n", code);
            ok = false;
        }
        yuuka_plan_destroy(coverage);
    }
    for (int slot : {12, 13}) {
        yuuka_plan * guarded = nullptr;
        if (yuuka_plan_create(device, &guarded) != YUUKA_OK) {
            std::fprintf(stderr, "plan guard create: %s\n", yuuka_last_error());
            ok = false;
            break;
        }
        yuuka_op op = make_op(YUUKA_OP_RMSNORM, roomy);
        op.n[0] = 8;
        op.f[0] = 1e-6f;
        ok = expect(yuuka_plan_add(guarded, &op), YUUKA_OK, "guard op accepted") && ok;
        NullBufferHandle null_buffer{nullptr, 256};
        op.buf[slot] = reinterpret_cast<yuuka_buffer *>(&null_buffer);
        ok = expect(yuuka_plan_add(guarded, &op), YUUKA_OK, "null handle slot accepted") && ok;
        ok = expect(yuuka_plan_execute(guarded, stream, 0, 0, 1, nullptr),
                    YUUKA_ERR_INVALID_ARGUMENT,
                    slot == 12 ? "null handle in slot 12" : "null handle in slot 13") && ok;
        yuuka_plan_destroy(guarded);
    }
    yuuka_stream_destroy(stream);
    yuuka_plan_destroy(plan);
    return ok;
}

// test_every_opcode_rejection sweeps the full opcode range so no opcode can
// enter a plan with a null buffer, an undersized buffer or an out-of-range
// dtype field. The generic probe cannot be a valid shape for every opcode
// (each op needs its own dims and offsets), so the probe asserts what the
// bridge promises for any shape: a missing buffer, a four-byte buffer and an
// unknown dtype are never accepted. The opcodes whose validators never read a
// dtype field are listed instead of being skipped: their probe is accepted
// with an unknown dtype, and this test fails if one of them starts reading the
// field without updating the list.
bool test_every_opcode_rejection(yuuka_device * device) {
    // Opcodes whose validator ignores u[0..2]: RMSNORM, GDN, SILU_MUL, ADD,
    // COPY, SCALE, KV_WRITE, CAST_F16, HC_SCALE_SILU and CAST_BF16.
    const uint32_t dtype_free[] = {2, 8, 9, 10, 11, 12, 14, 25, 55, 64};
    yuuka_buffer * tiny = nullptr;
    yuuka_buffer * roomy = nullptr;
    bool ok = yuuka_buffer_alloc(device, 4, &tiny) == YUUKA_OK &&
              yuuka_buffer_alloc(device, 1u << 16, &roomy) == YUUKA_OK;
    if (!ok) {
        std::fprintf(stderr, "per-opcode rejection setup: %s\n", yuuka_last_error());
        return false;
    }
    int rejected_null = 0;
    int rejected_short = 0;
    int rejected_dtype = 0;
    for (uint32_t code = YUUKA_OP_GEMV; code <= YUUKA_OP_GEMM_SWIGLU_Q8_TILED; ++code) {
        if (code == YUUKA_OP_DYNAMIC_ADVANCE) {
            // The graph-only position update has no buffer slots; its own
            // shape and flag admission is checked here.
            yuuka_op advance{};
            advance.code = code;
            advance.n[0] = 1;
            yuuka_plan * plan = nullptr;
            if (yuuka_plan_create(device, &plan) != YUUKA_OK) return false;
            if (yuuka_plan_add(plan, &advance) != YUUKA_OK) {
                std::fprintf(stderr, "dynamic advance rejected a valid delta\n");
                ok = false;
            }
            yuuka_plan_destroy(plan);
            advance.n[0] = 0;
            plan = nullptr;
            if (yuuka_plan_create(device, &plan) != YUUKA_OK) return false;
            if (yuuka_plan_add(plan, &advance) == YUUKA_OK) {
                std::fprintf(stderr, "dynamic advance accepted a zero delta\n");
                ok = false;
            }
            yuuka_plan_destroy(plan);
            continue;
        }
        bool free_dtype = false;
        for (uint32_t listed : dtype_free) free_dtype = free_dtype || listed == code;
        yuuka_op op{};
        op.code = code;
        op.n[0] = 256;
        op.n[1] = 256;
        op.n[2] = 1;
        op.n[3] = 1;
        op.n[4] = 1;
        op.n[5] = 1;
        op.u[0] = YUUKA_DTYPE_Q8_0;
        op.u[1] = YUUKA_DTYPE_Q8_0;
        op.u[2] = YUUKA_DTYPE_Q8_0;
        op.f[0] = 1.0f;

        yuuka_plan * plan = nullptr;
        if (yuuka_plan_create(device, &plan) != YUUKA_OK) return false;
        if (yuuka_plan_add(plan, &op) == YUUKA_OK) {
            std::fprintf(stderr, "opcode %u accepted null buffers\n", code);
            ok = false;
        } else {
            ++rejected_null;
        }
        yuuka_plan_destroy(plan);

        for (int i = 0; i < YUUKA_OP_BUF_SLOTS; ++i) {
            op.buf[i] = tiny;
            op.off[i] = 0;
        }
        plan = nullptr;
        if (yuuka_plan_create(device, &plan) != YUUKA_OK) return false;
        if (yuuka_plan_add(plan, &op) == YUUKA_OK) {
            std::fprintf(stderr, "opcode %u accepted undersized buffers\n", code);
            ok = false;
        } else {
            ++rejected_short;
        }
        yuuka_plan_destroy(plan);

        // Disjoint slots, so an overlap check cannot mask the dtype decision.
        for (int i = 0; i < YUUKA_OP_BUF_SLOTS; ++i) {
            if (!declared_slot(op.code, op.route, i)) {
                op.buf[i] = nullptr;
                op.off[i] = 0;
                continue;
            }
            op.buf[i] = roomy;
            op.off[i] = uint64_t(i) * 4096;
        }
        op.u[0] = 0xFFFFu;
        op.u[1] = 0xFFFFu;
        op.u[2] = 0xFFFFu;
        plan = nullptr;
        if (yuuka_plan_create(device, &plan) != YUUKA_OK) return false;
        const yuuka_status dtype_status = yuuka_plan_add(plan, &op);
        yuuka_plan_destroy(plan);
        if (free_dtype) {
            if (dtype_status != YUUKA_OK) {
                std::fprintf(stderr, "opcode %u now reads a dtype field (status %d)\n",
                             code, int(dtype_status));
                ok = false;
            }
        } else if (dtype_status == YUUKA_OK) {
            std::fprintf(stderr, "opcode %u accepted an unknown dtype\n", code);
            ok = false;
        } else {
            ++rejected_dtype;
        }
    }
    std::printf("every-opcode rejection: %d null, %d undersized, %d bad-dtype "
                "(%zu dtype-free)\n",
                rejected_null, rejected_short, rejected_dtype,
                sizeof(dtype_free) / sizeof(dtype_free[0]));
    // One bufferless opcode (DYNAMIC_ADVANCE) is checked separately above.
    const int total = YUUKA_OP_GEMM_SWIGLU_Q8_TILED - YUUKA_OP_GEMV;
    ok = ok && rejected_null == total && rejected_short == total;
    yuuka_buffer_free(tiny);
    yuuka_buffer_free(roomy);
    return ok;
}

// test_shared_format_validation covers the ABI 41 fused shared-expert Q8
// SwiGLU op and the tiled-activation MMQ consumer: field, alignment, span,
// overlap, shape, and flag rejections plus the accepted descriptors.
bool test_shared_format_validation(yuuka_device * device, yuuka_plan * plan) {
    constexpr uint64_t n_in = 128, n_out = 64, rows = 64;
    constexpr uint64_t weight_bytes = (n_in / 32) * 34 * n_out;
    constexpr uint64_t down_weight_bytes = 136 * 128;
    constexpr uint64_t digits_bytes = rows * n_in;
    constexpr uint64_t scale_bytes = rows * (n_in / 32) * 8;
    constexpr uint64_t tiled_bytes = (rows / 16) * (n_out / 32) * 576;
    constexpr uint64_t tiled_down_bytes = (rows / 16) * (n_in / 32) * 576;
    constexpr uint64_t out_bytes = rows * 128 * 4;
    yuuka_buffer * gate = nullptr;
    yuuka_buffer * up = nullptr;
    yuuka_buffer * down = nullptr;
    yuuka_buffer * qs = nullptr;
    yuuka_buffer * ds = nullptr;
    yuuka_buffer * tiled = nullptr;
    yuuka_buffer * tiled_down = nullptr;
    yuuka_buffer * out = nullptr;
    yuuka_buffer * tiny = nullptr;
    yuuka_buffer * shared = nullptr;
    bool ok = yuuka_buffer_alloc(device, weight_bytes, &gate) == YUUKA_OK &&
              yuuka_buffer_alloc(device, weight_bytes, &up) == YUUKA_OK &&
              yuuka_buffer_alloc(device, down_weight_bytes, &down) == YUUKA_OK &&
              yuuka_buffer_alloc(device, digits_bytes, &qs) == YUUKA_OK &&
              yuuka_buffer_alloc(device, scale_bytes, &ds) == YUUKA_OK &&
              yuuka_buffer_alloc(device, tiled_bytes, &tiled) == YUUKA_OK &&
              yuuka_buffer_alloc(device, tiled_down_bytes, &tiled_down) == YUUKA_OK &&
              yuuka_buffer_alloc(device, out_bytes, &out) == YUUKA_OK &&
              yuuka_buffer_alloc(device, 4, &tiny) == YUUKA_OK &&
              yuuka_buffer_alloc(device, tiled_bytes + out_bytes + 64, &shared) == YUUKA_OK;
    if (!ok) {
        std::fprintf(stderr, "shared format validation setup: %s\n", yuuka_last_error());
        return false;
    }
    yuuka_device_info info{};
    ok = expect(yuuka_device_info_get(device, &info), YUUKA_OK, "shared device info") && ok;
    const bool gfx1151 = std::strncmp(info.gcn_arch, "gfx1151", 7) == 0;
    const auto add = [&](const yuuka_op & desc, yuuka_status status, const char * name) {
        ok = expect(yuuka_plan_add(plan, &desc), status, name) && ok;
    };
    yuuka_op pair{};
    pair.code = YUUKA_OP_GEMM_SWIGLU_Q8_TILED;
    pair.buf[0] = gate;
    pair.buf[1] = up;
    pair.buf[2] = qs;
    pair.buf[3] = ds;
    pair.buf[4] = tiled;
    pair.n[0] = n_in;
    pair.n[1] = n_out;
    pair.n[2] = rows;
    pair.u[0] = YUUKA_DTYPE_Q8_0;
    add(pair, gfx1151 ? YUUKA_OK : YUUKA_ERR_UNSUPPORTED,
        "fused shared SwiGLU Q8 tiled");
    if (gfx1151) {
        yuuka_op bad = pair;
        bad.flags = YUUKA_OP_FLAG_SWIGLU_OUT_F16;
        add(bad, YUUKA_ERR_UNSUPPORTED, "fused shared SwiGLU with foreign flag");
        bad = pair;
        bad.u[0] = YUUKA_DTYPE_F16;
        add(bad, YUUKA_ERR_UNSUPPORTED, "fused shared SwiGLU with F16 weights");
        bad = pair;
        bad.n[0] = 64;
        add(bad, YUUKA_ERR_UNSUPPORTED, "fused shared SwiGLU unaligned K");
        bad = pair;
        bad.n[1] = 96;
        add(bad, YUUKA_ERR_UNSUPPORTED, "fused shared SwiGLU unaligned N");
        bad = pair;
        bad.n[2] = 63;
        add(bad, YUUKA_ERR_UNSUPPORTED, "fused shared SwiGLU below 64 rows");
        bad = pair;
        bad.n[0] = 0;
        add(bad, YUUKA_ERR_INVALID_ARGUMENT, "fused shared SwiGLU zero width");
        for (int i = 0; i < 5; ++i) {
            bad = pair;
            bad.buf[i] = nullptr;
            add(bad, YUUKA_ERR_INVALID_ARGUMENT, "fused shared SwiGLU missing buffer");
        }
        for (int i = 0; i < 5; ++i) {
            bad = pair;
            bad.buf[i] = tiny;
            add(bad, YUUKA_ERR_INVALID_ARGUMENT, "fused shared SwiGLU short buffer");
        }
        bad = pair;
        bad.off[0] = 1;
        add(bad, YUUKA_ERR_INVALID_ARGUMENT, "fused shared SwiGLU misaligned weights");
        bad = pair;
        bad.off[2] = 4;
        add(bad, YUUKA_ERR_INVALID_ARGUMENT, "fused shared SwiGLU misaligned digits");
        bad = pair;
        bad.off[3] = 4;
        add(bad, YUUKA_ERR_INVALID_ARGUMENT, "fused shared SwiGLU misaligned scales");
        bad = pair;
        bad.off[4] = 8;
        add(bad, YUUKA_ERR_INVALID_ARGUMENT, "fused shared SwiGLU misaligned output");
        bad = pair;
        bad.buf[4] = shared;
        bad.off[4] = 0;
        bad.buf[2] = shared;
        bad.off[2] = 0;
        add(bad, YUUKA_ERR_INVALID_ARGUMENT, "fused shared SwiGLU overlapping output");
    }

    yuuka_op tiled_gemm{};
    tiled_gemm.code = YUUKA_OP_GEMM;
    tiled_gemm.flags = YUUKA_OP_FLAG_MMQ_TILED_ACT;
    tiled_gemm.buf[0] = down;
    tiled_gemm.buf[1] = tiled_down;
    tiled_gemm.buf[2] = out;
    tiled_gemm.n[0] = n_in;
    tiled_gemm.n[1] = 128;
    tiled_gemm.n[2] = rows;
    tiled_gemm.n[3] = 1;
    tiled_gemm.u[0] = YUUKA_DTYPE_Q8_0;
    tiled_gemm.u[1] = YUUKA_GEMM_PATH_MMQ;
    tiled_gemm.u[2] = 64;
    tiled_gemm.u[3] = 0;
    add(tiled_gemm, gfx1151 ? YUUKA_OK : YUUKA_ERR_UNSUPPORTED,
        "tiled Q8 MMQ consumer");
    if (gfx1151) {
        yuuka_op bad = tiled_gemm;
        bad.buf[3] = tiny;
        add(bad, YUUKA_ERR_INVALID_ARGUMENT, "tiled Q8 MMQ with scale buffer");
        bad = tiled_gemm;
        bad.flags |= YUUKA_OP_FLAG_SWIGLU_OUT_F16;
        add(bad, YUUKA_ERR_UNSUPPORTED, "tiled Q8 MMQ with extra flag");
        bad = tiled_gemm;
        bad.u[0] = YUUKA_DTYPE_F16;
        add(bad, YUUKA_ERR_UNSUPPORTED, "tiled Q8 MMQ with F16 weights");
        bad = tiled_gemm;
        bad.u[1] = YUUKA_GEMM_PATH_WMMA;
        bad.u[2] = 0;
        bad.u[3] = 0;
        add(bad, YUUKA_ERR_UNSUPPORTED, "tiled Q8 MMQ off the MMQ path");
        bad = tiled_gemm;
        bad.u[1] = YUUKA_GEMM_PATH_AUTO;
        add(bad, YUUKA_ERR_INVALID_ARGUMENT, "tiled Q8 MMQ with the AUTO path");
        bad = tiled_gemm;
        bad.n[2] = 63;
        add(bad, YUUKA_ERR_UNSUPPORTED, "tiled Q8 MMQ below 64 rows");
        bad = tiled_gemm;
        bad.buf[1] = tiny;
        add(bad, YUUKA_ERR_INVALID_ARGUMENT, "tiled Q8 MMQ short activations");
        bad = tiled_gemm;
        bad.off[0] = 8;
        add(bad, YUUKA_ERR_INVALID_ARGUMENT, "tiled Q8 MMQ misaligned weights");
        bad = tiled_gemm;
        bad.off[1] = 8;
        add(bad, YUUKA_ERR_INVALID_ARGUMENT, "tiled Q8 MMQ misaligned activations");
        bad = tiled_gemm;
        bad.buf[2] = shared;
        bad.off[2] = 0;
        bad.buf[1] = shared;
        bad.off[1] = tiled_down_bytes - 16;
        add(bad, YUUKA_ERR_INVALID_ARGUMENT, "tiled Q8 MMQ short overlapping input");
    }

    yuuka_op f16_swiglu{};
    f16_swiglu.code = YUUKA_OP_GEMM_SWIGLU;
    f16_swiglu.flags = YUUKA_OP_FLAG_SWIGLU_OUT_F16;
    f16_swiglu.buf[0] = gate;
    f16_swiglu.buf[1] = up;
    f16_swiglu.buf[2] = out;
    f16_swiglu.buf[3] = shared;
    f16_swiglu.n[0] = n_in;
    f16_swiglu.n[1] = n_out;
    f16_swiglu.n[2] = rows;
    f16_swiglu.u[0] = YUUKA_DTYPE_Q8_0;
    add(f16_swiglu, YUUKA_OK, "fused SwiGLU F16 output");
    yuuka_op bad = f16_swiglu;
    bad.flags = 0x80000000u;
    add(bad, YUUKA_ERR_UNSUPPORTED, "fused SwiGLU unknown flag");
    bad = f16_swiglu;
    bad.off[3] = 1;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "fused SwiGLU misaligned F16 output");
    bad = f16_swiglu;
    bad.buf[3] = tiny;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "fused SwiGLU short F16 output");
    bad = f16_swiglu;
    bad.u[0] = 0xFFFFu;
    add(bad, YUUKA_ERR_UNSUPPORTED, "fused SwiGLU unknown dtype");

    yuuka_op f16_silu{};
    f16_silu.code = YUUKA_OP_SILU_MUL;
    f16_silu.flags = YUUKA_OP_FLAG_SILU_OUT_F16;
    f16_silu.buf[0] = out;
    f16_silu.buf[1] = out;
    f16_silu.buf[2] = shared;
    f16_silu.n[0] = rows * n_out;
    add(f16_silu, YUUKA_OK, "SILU_MUL F16 output");
    bad = f16_silu;
    bad.flags = 0x80000000u;
    add(bad, YUUKA_ERR_UNSUPPORTED, "SILU_MUL unknown flag");
    bad = f16_silu;
    bad.off[2] = 1;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "SILU_MUL misaligned F16 output");
    bad = f16_silu;
    bad.buf[2] = tiny;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "SILU_MUL short F16 output");
    if (out != nullptr) yuuka_buffer_free(out);
    if (tiled_down != nullptr) yuuka_buffer_free(tiled_down);
    if (tiled != nullptr) yuuka_buffer_free(tiled);
    if (ds != nullptr) yuuka_buffer_free(ds);
    if (qs != nullptr) yuuka_buffer_free(qs);
    if (down != nullptr) yuuka_buffer_free(down);
    if (up != nullptr) yuuka_buffer_free(up);
    if (gate != nullptr) yuuka_buffer_free(gate);
    if (tiny != nullptr) yuuka_buffer_free(tiny);
    if (shared != nullptr) yuuka_buffer_free(shared);
    return ok;
}

bool test_dynamic_advance_graph(yuuka_device * device) {
    yuuka_buffer * dynamic = nullptr;
    yuuka_plan * plan = nullptr;
    yuuka_stream * stream = nullptr;
    yuuka_event * event = nullptr;
    yuuka_graph * graph = nullptr;
    const int32_t initial[2] = {5, 7};
    bool ok = yuuka_buffer_alloc(device, 2 * sizeof(int32_t), &dynamic) == YUUKA_OK &&
              yuuka_memcpy_h2d(dynamic, initial, sizeof(initial)) == YUUKA_OK &&
              yuuka_plan_create(device, &plan) == YUUKA_OK &&
              yuuka_stream_create(device, &stream) == YUUKA_OK &&
              yuuka_event_create(device, &event) == YUUKA_OK;
    if (!ok) {
        std::fprintf(stderr, "dynamic advance setup: %s\n", yuuka_last_error());
    } else {
        yuuka_op op{};
        op.code = YUUKA_OP_DYNAMIC_ADVANCE;
        op.n[0] = 1;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "dynamic advance valid delta") && ok;
        yuuka_op bad = op;
        bad.n[0] = 0;
        ok = expect(yuuka_plan_add(plan, &bad), YUUKA_ERR_INVALID_ARGUMENT,
                    "dynamic advance zero delta") && ok;
        bad = op;
        bad.flags = 0x80000000u;
        ok = expect(yuuka_plan_add(plan, &bad), YUUKA_ERR_INVALID_ARGUMENT,
                    "dynamic advance unknown flag") && ok;
        ok = expect(yuuka_plan_execute(plan, stream, 0, 0, 1, event),
                    YUUKA_ERR_UNSUPPORTED, "dynamic advance direct execution") && ok;
        if (yuuka_graph_create(plan, stream, dynamic, 1, &graph) == YUUKA_OK) {
            for (int replay = 0; replay < 2 && ok; ++replay) {
                ok = expect(yuuka_graph_replay(graph, stream, event), YUUKA_OK,
                            "dynamic advance replay") && ok;
                ok = expect(yuuka_event_wait(event), YUUKA_OK,
                            "dynamic advance wait") && ok;
            }
            if (ok) {
                int32_t got[2] = {};
                ok = expect(yuuka_memcpy_d2h(got, dynamic, sizeof(got)), YUUKA_OK,
                            "dynamic advance download") && ok;
                if (!ok) {
                    // The failed expect already reported the transfer error.
                } else if (got[0] != 5 || got[1] != 9) {
                    std::fprintf(stderr, "dynamic advance left token=%d position=%d, want 5/9\n",
                                 got[0], got[1]);
                    ok = false;
                }
            }
        } else {
            std::fprintf(stderr, "dynamic advance graph capture: %s\n", yuuka_last_error());
            ok = false;
        }
    }
    if (graph != nullptr) yuuka_graph_destroy(graph);
    if (event != nullptr) yuuka_event_destroy(event);
    if (stream != nullptr) yuuka_stream_destroy(stream);
    if (plan != nullptr) yuuka_plan_destroy(plan);
    if (dynamic != nullptr) yuuka_buffer_free(dynamic);
    return ok;
}

// test_wide_f16_tile_validation pins the explicit channel tile and wave layout
// of the wide F16 dense GEMM: the plain F16-activation form takes 128 or 256
// channels with 512 or 256 threads, the FP32-activation reference form takes
// exactly 128 and 256, and no form accepts a sentinel.
bool test_wide_f16_tile_validation(yuuka_device * device) {
    constexpr uint64_t n_in = 512, n_out = 256, rows = 128;
    constexpr uint64_t weight_bytes = 544ULL * n_out;
    yuuka_buffer * w = nullptr;
    yuuka_buffer * x16 = nullptr;
    yuuka_buffer * xb = nullptr;
    yuuka_buffer * out = nullptr;
    yuuka_plan * plan = nullptr;
    bool ok = yuuka_buffer_alloc(device, weight_bytes, &w) == YUUKA_OK &&
              yuuka_buffer_alloc(device, rows * n_in * 2, &x16) == YUUKA_OK &&
              yuuka_buffer_alloc(device, rows * n_in * 4, &xb) == YUUKA_OK &&
              yuuka_buffer_alloc(device, rows * n_out * 4, &out) == YUUKA_OK &&
              yuuka_plan_create(device, &plan) == YUUKA_OK;
    if (!ok) {
        std::fprintf(stderr, "wide F16 tile validation setup: %s\n", yuuka_last_error());
    } else {
        yuuka_op op{};
        op.code = YUUKA_OP_GEMM;
        op.flags = YUUKA_OP_FLAG_F16_ACT;
        op.buf[0] = w;
        op.buf[1] = x16;
        op.buf[2] = out;
        op.n[0] = n_in;
        op.n[1] = n_out;
        op.n[2] = rows;
        op.u[0] = YUUKA_DTYPE_Q8_0;
        op.u[1] = YUUKA_GEMM_PATH_F16_128;
        op.u[2] = 256;
        op.u[3] = 512;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "wide F16 256/512 tile") && ok;

        yuuka_op bad = op;
        bad.u[2] = 0;
        ok = expect(yuuka_plan_add(plan, &bad), YUUKA_ERR_INVALID_ARGUMENT,
                    "wide F16 implicit channel tile") && ok;
        bad = op;
        bad.u[3] = 0;
        ok = expect(yuuka_plan_add(plan, &bad), YUUKA_ERR_INVALID_ARGUMENT,
                    "wide F16 implicit wave layout") && ok;
        bad = op;
        bad.u[2] = 192;
        ok = expect(yuuka_plan_add(plan, &bad), YUUKA_ERR_INVALID_ARGUMENT,
                    "wide F16 unknown channel tile") && ok;
        bad = op;
        bad.u[3] = 384;
        ok = expect(yuuka_plan_add(plan, &bad), YUUKA_ERR_INVALID_ARGUMENT,
                    "wide F16 unknown wave layout") && ok;
        bad = op;
        bad.u[2] = 128;
        bad.u[3] = 256;
        ok = expect(yuuka_plan_add(plan, &bad), YUUKA_OK, "wide F16 128/256 tile") && ok;
        bad = op;
        bad.u[2] = 256;
        bad.u[3] = 256;
        ok = expect(yuuka_plan_add(plan, &bad), YUUKA_OK, "wide F16 256/256 A/B arm") && ok;
        bad = op;
        bad.n[1] = 128;
        bad.u[2] = 256;
        ok = expect(yuuka_plan_add(plan, &bad), YUUKA_ERR_UNSUPPORTED,
                    "wide F16 256-channel tile with a 128-wide output") && ok;

        // The FP32-activation reference form is the fixed 128-channel tile.
        yuuka_op reference = op;
        reference.flags = 0;
        reference.buf[1] = xb;
        reference.u[2] = 128;
        reference.u[3] = 256;
        ok = expect(yuuka_plan_add(plan, &reference), YUUKA_OK,
                    "wide F16 FP32-activation reference tile") && ok;
        bad = reference;
        bad.u[2] = 256;
        bad.u[3] = 512;
        ok = expect(yuuka_plan_add(plan, &bad), YUUKA_ERR_INVALID_ARGUMENT,
                    "wide F16 reference form with the 256-channel tile") && ok;
    }
    if (plan != nullptr) yuuka_plan_destroy(plan);
    if (out != nullptr) yuuka_buffer_free(out);
    if (xb != nullptr) yuuka_buffer_free(xb);
    if (x16 != nullptr) yuuka_buffer_free(x16);
    if (w != nullptr) yuuka_buffer_free(w);
    return ok;
}

bool test_router_flag_validation(yuuka_device * device) {
    constexpr uint64_t n_in = 2048, n_out = 256, rows = 64;
    yuuka_buffer * w = nullptr;
    yuuka_buffer * x = nullptr;
    yuuka_buffer * out = nullptr;
    yuuka_plan * plan = nullptr;
    bool ok = yuuka_buffer_alloc(device, n_in * n_out * 4, &w) == YUUKA_OK &&
              yuuka_buffer_alloc(device, n_in * rows * 4, &x) == YUUKA_OK &&
              yuuka_buffer_alloc(device, n_out * rows * 4, &out) == YUUKA_OK &&
              yuuka_plan_create(device, &plan) == YUUKA_OK;
    if (!ok) {
        std::fprintf(stderr, "router flag validation setup: %s\n", yuuka_last_error());
    } else {
        yuuka_op op{};
        op.code = YUUKA_OP_GEMM;
        op.flags = YUUKA_OP_FLAG_F32_ROUTER_LEGACY;
        op.buf[0] = w;
        op.buf[1] = x;
        op.buf[2] = out;
        op.n[0] = n_in;
        op.n[1] = n_out;
        op.n[2] = rows;
        op.u[0] = YUUKA_DTYPE_F32;
        op.u[1] = YUUKA_GEMM_PATH_F32;
        op.u[2] = YUUKA_F32_SCHEDULE_TILE64_ROW_FIRST;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "legacy router flag") && ok;
        yuuka_op auto_path = op;
        auto_path.flags = 0;
        auto_path.u[1] = YUUKA_GEMM_PATH_AUTO;
        ok = expect(yuuka_plan_add(plan, &auto_path), YUUKA_ERR_INVALID_ARGUMENT,
                    "gemm with the AUTO path") && ok;
        yuuka_op implicit_form = op;
        implicit_form.flags = 0;
        implicit_form.u[2] = 0;
        ok = expect(yuuka_plan_add(plan, &implicit_form), YUUKA_ERR_INVALID_ARGUMENT,
                    "gemm with an implicit F32 kernel form") && ok;
        yuuka_op wide_legacy = op;
        wide_legacy.n[2] = 512;
        wide_legacy.u[2] = YUUKA_F32_SCHEDULE_WIDE104;
        ok = expect(yuuka_plan_add(plan, &wide_legacy), YUUKA_ERR_INVALID_ARGUMENT,
                    "legacy router flag with the wide tile") && ok;
        yuuka_op wmma_legacy = op;
        wmma_legacy.u[1] = YUUKA_GEMM_PATH_WMMA;
        wmma_legacy.u[2] = 0;
        ok = expect(yuuka_plan_add(plan, &wmma_legacy), YUUKA_ERR_UNSUPPORTED,
                    "legacy router flag on the WMMA path") && ok;
        yuuka_op f32_wrong_dtype = op;
        f32_wrong_dtype.flags = 0;
        f32_wrong_dtype.u[0] = YUUKA_DTYPE_F16;
        ok = expect(yuuka_plan_add(plan, &f32_wrong_dtype), YUUKA_ERR_UNSUPPORTED,
                    "F32 path with F16 weights") && ok;
        yuuka_op bf16_wrong_dtype = op;
        bf16_wrong_dtype.flags = 0;
        bf16_wrong_dtype.u[0] = YUUKA_DTYPE_F32;
        bf16_wrong_dtype.u[1] = YUUKA_GEMM_PATH_BF16;
        bf16_wrong_dtype.u[2] = 0;
        ok = expect(yuuka_plan_add(plan, &bf16_wrong_dtype), YUUKA_ERR_UNSUPPORTED,
                    "BF16 path with F32 weights") && ok;
        yuuka_op bad = op;
        bad.u[0] = YUUKA_DTYPE_F16;
        ok = expect(yuuka_plan_add(plan, &bad), YUUKA_ERR_UNSUPPORTED,
                    "legacy router flag with F16") && ok;
        bad = op;
        bad.n[0] = 1024;
        ok = expect(yuuka_plan_add(plan, &bad), YUUKA_ERR_UNSUPPORTED,
                    "legacy router flag with wrong input width") && ok;
        bad = op;
        bad.n[1] = 128;
        ok = expect(yuuka_plan_add(plan, &bad), YUUKA_ERR_UNSUPPORTED,
                    "legacy router flag with wrong output width") && ok;
        bad = op;
        bad.n[2] = 4097;
        ok = expect(yuuka_plan_add(plan, &bad), YUUKA_ERR_UNSUPPORTED,
                    "legacy router flag above row cap") && ok;
        bad = op;
        bad.u[1] = YUUKA_GEMM_PATH_BLAS;
        bad.u[2] = 0;
        ok = expect(yuuka_plan_add(plan, &bad), YUUKA_ERR_UNSUPPORTED,
                    "legacy router flag with BLAS path") && ok;
    }
    if (plan != nullptr) yuuka_plan_destroy(plan);
    if (out != nullptr) yuuka_buffer_free(out);
    if (x != nullptr) yuuka_buffer_free(x);
    if (w != nullptr) yuuka_buffer_free(w);
    return ok;
}


// test_p3_tiled_validation covers the ABI 42 tiled quantizers, the W8A8
// legacy/SILU_F16 GEMM flags, and the tiled HC/MoE producer flags.
bool test_p3_tiled_validation(yuuka_device * device, yuuka_plan * plan) {
    constexpr uint64_t rows = 64, n_in = 128, n_out = 128;
    constexpr uint64_t weight_bytes = 136 * n_out;
    constexpr uint64_t ds_bytes = rows * (n_in / 32) * 8;
    constexpr uint64_t x_bytes = rows * n_in * 4;
    constexpr uint64_t tiled64 = 4 * 4 * 576;
    constexpr uint64_t tiled128 = 8 * 4 * 576;
    constexpr uint64_t out_bytes = rows * n_out * 4;
    yuuka_buffer * w = nullptr;
    yuuka_buffer * x = nullptr;
    yuuka_buffer * ds = nullptr;
    yuuka_buffer * tiled = nullptr;
    yuuka_buffer * tiled_big = nullptr;
    yuuka_buffer * out = nullptr;
    yuuka_buffer * tiny = nullptr;
    bool ok = yuuka_buffer_alloc(device, weight_bytes, &w) == YUUKA_OK &&
              yuuka_buffer_alloc(device, x_bytes, &x) == YUUKA_OK &&
              yuuka_buffer_alloc(device, ds_bytes, &ds) == YUUKA_OK &&
              yuuka_buffer_alloc(device, tiled64, &tiled) == YUUKA_OK &&
              yuuka_buffer_alloc(device, tiled128, &tiled_big) == YUUKA_OK &&
              yuuka_buffer_alloc(device, out_bytes, &out) == YUUKA_OK &&
              yuuka_buffer_alloc(device, 4, &tiny) == YUUKA_OK;
    if (!ok) {
        std::fprintf(stderr, "P3 tiled validation setup: %s\n", yuuka_last_error());
        return false;
    }
    yuuka_device_info info{};
    ok = expect(yuuka_device_info_get(device, &info), YUUKA_OK, "P3 device info") && ok;
    const bool gfx1151 = std::strncmp(info.gcn_arch, "gfx1151", 7) == 0;
    const auto add = [&](const yuuka_op & desc, yuuka_status status, const char * name) {
        ok = expect(yuuka_plan_add(plan, &desc), status, name) && ok;
    };
    yuuka_op quant{};
    quant.code = YUUKA_OP_QUANT_Q8_1;
    quant.flags = YUUKA_OP_FLAG_Q8_TILED_OUT;
    quant.buf[0] = x; quant.buf[1] = tiled; quant.buf[2] = ds;
    quant.n[0] = n_in; quant.n[1] = rows;
    add(quant, YUUKA_OK, "tiled QUANT_Q8_1");
    yuuka_op bad = quant;
    bad.flags |= 0x80000000u;
    add(bad, YUUKA_ERR_UNSUPPORTED, "tiled QUANT_Q8_1 unknown flag");
    bad = quant;
    bad.buf[1] = tiny;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "tiled QUANT_Q8_1 short output");
    bad = quant;
    bad.off[1] = 8;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "tiled QUANT_Q8_1 misaligned output");

    yuuka_op silu{};
    silu.code = YUUKA_OP_SILU_MUL_QUANT_Q8_1;
    silu.flags = YUUKA_OP_FLAG_Q8_TILED_OUT;
    silu.buf[0] = x; silu.buf[1] = x; silu.buf[2] = tiled; silu.buf[3] = ds;
    silu.n[0] = n_in; silu.n[1] = rows;
    add(silu, YUUKA_OK, "tiled SILU_MUL_QUANT_Q8_1");
    bad = silu;
    bad.flags |= 0x80000000u;
    add(bad, YUUKA_ERR_UNSUPPORTED, "tiled SILU_MUL unknown flag");
    bad = silu;
    bad.buf[2] = tiny;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "tiled SILU_MUL short output");
    bad = silu;
    bad.off[2] = 8;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "tiled SILU_MUL misaligned output");

    yuuka_op gemm{};
    gemm.code = YUUKA_OP_GEMM;
    gemm.flags = YUUKA_OP_FLAG_MMQ_TILED_ACT;
    gemm.buf[0] = w; gemm.buf[1] = tiled; gemm.buf[2] = out;
    gemm.n[0] = n_in; gemm.n[1] = n_out; gemm.n[2] = rows; gemm.n[3] = 1;
    gemm.u[0] = YUUKA_DTYPE_Q8_0; gemm.u[1] = YUUKA_GEMM_PATH_MMQ;
    gemm.u[2] = 64; gemm.u[3] = 0;
    add(gemm, gfx1151 ? YUUKA_OK : YUUKA_ERR_UNSUPPORTED, "W8A8 tiled MMQ default");
    yuuka_op legacy = gemm;
    legacy.flags |= YUUKA_OP_FLAG_MMQ_TILED_LEGACY;
    add(legacy, gfx1151 ? YUUKA_OK : YUUKA_ERR_UNSUPPORTED, "W8A8 tiled MMQ legacy");
    bad = gemm;
    bad.flags = YUUKA_OP_FLAG_MMQ_TILED_LEGACY;
    add(bad, YUUKA_ERR_UNSUPPORTED, "legacy tiled flag without tiled activation");
    bad = gemm;
    bad.flags = YUUKA_OP_FLAG_MMQ_SILU_F16;
    add(bad, YUUKA_ERR_UNSUPPORTED, "SILU_F16 flag without tiled activation");

    yuuka_op hc{};
    hc.code = YUUKA_OP_GEMM;
    hc.flags = YUUKA_OP_FLAG_MMQ_TILED_ACT | YUUKA_OP_FLAG_MMQ_SILU_F16;
    hc.buf[0] = w; hc.buf[1] = tiled_big; hc.buf[2] = out;
    hc.n[0] = n_in; hc.n[1] = n_out; hc.n[2] = 128; hc.n[3] = 1;
    hc.u[0] = YUUKA_DTYPE_Q8_0; hc.u[1] = YUUKA_GEMM_PATH_MMQ;
    hc.u[2] = 64; hc.u[3] = 0;
    hc.f[0] = 0.25f;
    add(hc, gfx1151 ? YUUKA_OK : YUUKA_ERR_UNSUPPORTED, "W8A8 HC SILU_F16");
    bad = hc;
    bad.flags |= YUUKA_OP_FLAG_MMQ_TILED_LEGACY;
    add(bad, YUUKA_ERR_UNSUPPORTED, "W8A8 HC legacy and SILU_F16");
    bad = hc;
    bad.n[2] = 95;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "W8A8 HC SILU_F16 below 96 rows");
    bad = hc;
    bad.f[0] = 0.0f;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "W8A8 HC SILU_F16 zero scale");
    bad = hc;
    bad.off[2] = 8;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "W8A8 HC SILU_F16 misaligned output");
    bad = hc;
    bad.buf[1] = tiled;
    add(bad, YUUKA_ERR_INVALID_ARGUMENT, "W8A8 HC SILU_F16 short activations");

    yuuka_buffer_free(tiny);
    yuuka_buffer_free(out);
    yuuka_buffer_free(tiled_big);
    yuuka_buffer_free(tiled);
    yuuka_buffer_free(ds);
    yuuka_buffer_free(x);
    yuuka_buffer_free(w);
    return ok;
}

int main() {
    yuuka_device * device = nullptr;
    if (yuuka_device_open(0, &device) != YUUKA_OK) {
        std::fprintf(stderr, "SKIP: no HIP device: %s\n", yuuka_last_error());
        return 77;
    }
    yuuka_buffer * tiny = nullptr;
    yuuka_buffer * roomy = nullptr;
    yuuka_plan * plan = nullptr;
    bool ok = yuuka_buffer_alloc(device, 4, &tiny) == YUUKA_OK &&
              yuuka_buffer_alloc(device, 256, &roomy) == YUUKA_OK &&
              yuuka_plan_create(device, &plan) == YUUKA_OK;
    if (!ok) {
        std::fprintf(stderr, "setup: %s\n", yuuka_last_error());
        return 1;
    }

    ok = test_plan_path_guards(device, roomy) && ok;
    ok = test_declared_slot_binding(plan, roomy) && ok;
    ok = test_undeclared_route(plan, roomy) && ok;
    ok = test_every_opcode_rejection(device) && ok;
    ok = test_dynamic_advance_graph(device) && ok;
    ok = test_router_flag_validation(device) && ok;
    ok = test_wide_f16_tile_validation(device) && ok;
    ok = test_shared_format_validation(device, plan) && ok;
    ok = test_p3_tiled_validation(device, plan) && ok;
    if (yuuka_buffer_ptr(roomy) == nullptr) {
        std::fprintf(stderr, "yuuka_buffer_ptr returned null for a live buffer\n");
        ok = false;
    }

    // Each undersized operation must be rejected at plan construction.
    {
        yuuka_op op = make_op(YUUKA_OP_RMSNORM, tiny);
        op.n[0] = 8;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT, "RMSNORM") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_L2NORM, tiny);
        op.n[0] = 1;
        op.n[1] = 8;
        op.n[2] = 8;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT, "L2NORM") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_GATED_RMSNORM, tiny);
        op.n[0] = 8;
        op.n[1] = 1;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT, "GATED_RMSNORM") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_RMSNORM_HEADS, tiny);
        op.n[0] = 8;
        op.n[1] = 1;
        op.n[2] = 8;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT, "RMSNORM_HEADS") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_ROPE, tiny);
        op.n[0] = 1;
        op.n[1] = 8;
        op.n[2] = 8;
        op.n[3] = 8;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT, "ROPE") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_ATTENTION, tiny);
        op.n[0] = 1;
        op.n[1] = 1;
        op.n[2] = 8;
        op.n[3] = 8;
        op.u[0] = 8;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT, "ATTENTION") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_CONV1D, tiny);
        op.n[0] = 4;
        op.n[1] = 2;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT, "CONV1D") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_GDN, tiny);
        op.n[0] = 1;
        op.n[1] = 1;
        op.n[2] = 4;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT, "GDN") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_RECURRENT_TOKEN, tiny);
        op.n[0] = 1;
        op.n[1] = 1;
        op.n[2] = 128;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT,
                    "RECURRENT_TOKEN") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_CONV_L2NORM, tiny);
        op.n[0] = 256;
        op.n[1] = 4;
        op.n[2] = 256;
        op.n[3] = 128;
        op.n[4] = 128;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT, "CONV_L2NORM") && ok;
    }
    for (uint32_t code : {YUUKA_OP_SILU_MUL, YUUKA_OP_ADD, YUUKA_OP_COPY, YUUKA_OP_SCALE}) {
        yuuka_op op = make_op(code, tiny);
        op.n[0] = 8;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT, "elementwise") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_KV_WRITE, tiny);
        op.n[0] = 8;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT, "KV_WRITE") && ok;
    }
    {
        // Contiguous prefill attention has no dense query variant; rejecting
        // u[3] here prevents a validation range smaller than the kernel reads.
        yuuka_op op = make_op(YUUKA_OP_ATTENTION_PREFILL, roomy);
        op.n[0] = 1;
        op.n[1] = 1;
        op.n[2] = 4;
        op.n[3] = 4;
        op.n[4] = 1;
        op.u[0] = 1;
        op.u[3] = 1;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_UNSUPPORTED,
                    "ATTENTION_PREFILL dense") && ok;
    }
    {
        // The products rows*hidden and rows*used wrap to zero in 64 bits. The
        // validator must reject the dimensions before checking buffer ranges.
        yuuka_op op = make_op(YUUKA_OP_MOE_REDUCE_ADD, tiny);
        op.n[0] = uint64_t{1} << 32;
        op.n[1] = uint64_t{1} << 32;
        op.n[2] = uint64_t{1} << 32;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT,
                    "MOE_REDUCE_ADD overflow") && ok;
    }
    {
        // The selected router takes logits, ids, and weights only. The roomy
        // buffer holds 64 exponents, 8 ids, and 8 weights; two rows still fit.
        yuuka_op op = make_op(YUUKA_OP_MOE_ROUTE, roomy, YUUKA_ROUTE_MOE_ROUTE_SELECTED);
        op.n[0] = 1;
        op.n[1] = 64;
        op.n[2] = 8;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "MOE_ROUTE_SELECTED") && ok;
    }
    {
        // A multi-row selected verify router needs rows*experts logits and
        // rows*used ids and weights; the 256-byte roomy buffer covers the
        // one-row case only, so this case uses its own larger span.
        yuuka_buffer * multi = nullptr;
        if (yuuka_buffer_alloc(device, 1024, &multi) == YUUKA_OK) {
            yuuka_op op = make_op(YUUKA_OP_MOE_ROUTE, multi, YUUKA_ROUTE_MOE_ROUTE_SELECTED);
            op.n[0] = 2;
            op.n[1] = 64;
            op.n[2] = 8;
            ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK,
                        "MOE_ROUTE route SELECTED two rows") && ok;
            yuuka_buffer_free(multi);
        } else {
            ok = false;
        }
    }
    {
        yuuka_op op = make_op(YUUKA_OP_MOE_ROUTE, roomy, YUUKA_ROUTE_MOE_ROUTE_SELECTED);
        op.n[0] = 0;
        op.n[1] = 64;
        op.n[2] = 8;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT,
                    "MOE_ROUTE route SELECTED zero rows") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_MOE_ROUTE, roomy, YUUKA_ROUTE_MOE_ROUTE_SELECTED);
        op.n[0] = 1;
        op.n[1] = 64;
        op.n[2] = 33;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_UNSUPPORTED,
                    "MOE_ROUTE route SELECTED slots") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_MOE_ROUTE, roomy, YUUKA_ROUTE_MOE_ROUTE_SELECTED);
        op.n[0] = 1;
        op.n[1] = 1025;
        op.n[2] = 8;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_UNSUPPORTED,
                    "MOE_ROUTE route SELECTED experts") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_MOE_ROUTE, tiny, YUUKA_ROUTE_MOE_ROUTE_SELECTED);
        op.n[0] = 1;
        op.n[1] = 2;
        op.n[2] = 1;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT,
                    "MOE_ROUTE route SELECTED short") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_MOE_ROUTE, roomy, YUUKA_ROUTE_MOE_ROUTE_SELECTED);
        op.buf[2] = nullptr;
        op.n[0] = 1;
        op.n[1] = 64;
        op.n[2] = 8;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT,
                    "MOE_ROUTE route SELECTED missing") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_MOE_ROUTE, roomy, YUUKA_ROUTE_MOE_ROUTE_SELECTED);
        op.off[1] = 4;
        op.n[0] = 1;
        op.n[1] = 64;
        op.n[2] = 8;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT,
                    "MOE_ROUTE route SELECTED offset") && ok;
    }
    {
        yuuka_buffer * weights = nullptr;
        yuuka_buffer * out = nullptr;
        if (yuuka_buffer_alloc(device, 4 + 2 * 136, &weights) == YUUKA_OK &&
            yuuka_buffer_alloc(device, 256 * sizeof(float), &out) == YUUKA_OK) {
            yuuka_op op = make_op(YUUKA_OP_EMBEDDING, roomy, YUUKA_ROUTE_EMBEDDING_BATCH);
            op.buf[0] = weights;
            op.buf[1] = out;
            op.off[0] = 4;
            op.n[0] = 256;
            op.n[1] = 1;
            op.n[2] = 136;
            op.n[3] = 2;
            op.u[0] = YUUKA_DTYPE_IQ4_XS;
            ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "embedding offset exact fit") && ok;
            op.off[0] = 5;
            ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT,
                        "embedding offset one byte short") && ok;
        } else {
            std::fprintf(stderr, "embedding validation setup: %s\n", yuuka_last_error());
            ok = false;
        }
        yuuka_buffer_free(out);
        yuuka_buffer_free(weights);
    }
    for (uint32_t dtype : {YUUKA_DTYPE_IQ2_XXS, YUUKA_DTYPE_IQ2_S, YUUKA_DTYPE_IQ3_S,
                           YUUKA_DTYPE_IQ3_XXS, YUUKA_DTYPE_Q2_0}) {
        const std::pair<uint32_t, uint32_t> code_routes[] = {
            {YUUKA_OP_GEMV, YUUKA_ROUTE_DEFAULT},
            {YUUKA_OP_GEMV, YUUKA_ROUTE_GEMV_BATCH},
            {YUUKA_OP_GEMM, YUUKA_ROUTE_DEFAULT},
            {YUUKA_OP_LM_HEAD, YUUKA_ROUTE_DEFAULT},
            {YUUKA_OP_EMBEDDING, YUUKA_ROUTE_DEFAULT},
            {YUUKA_OP_EMBEDDING, YUUKA_ROUTE_EMBEDDING_BATCH},
        };
        for (const auto & cr : code_routes) {
            yuuka_op op = make_op(cr.first, roomy, cr.second);
            op.n[0] = 256;
            op.n[1] = op.n[2] = op.n[3] = 1;
            op.u[0] = dtype;
            ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_UNSUPPORTED,
                        "dense op rejects expert-only dtype") && ok;
        }
    }
    {
        yuuka_op op = make_op(YUUKA_OP_GATED_RMSNORM, roomy);
        op.n[0] = 4;
        op.n[1] = 2;
        op.n[2] = 8;
        op.off[0] = op.off[2] = op.off[3] = 256 - (8 + 4) * 4;
        op.off[1] = 256 - 4 * 4;
        op.u[0] = YUUKA_GATE_SIGMOID;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "sigmoid strided and offset spans") && ok;
        yuuka_op bad = op;
        bad.n[2] = 3;
        ok = expect(yuuka_plan_add(plan, &bad), YUUKA_ERR_INVALID_ARGUMENT, "short gate stride") && ok;
        bad = op;
        bad.off[2] += 4;
        ok = expect(yuuka_plan_add(plan, &bad), YUUKA_ERR_INVALID_ARGUMENT, "short strided gate span") && ok;
        bad = op;
        bad.off[1] += 4;
        ok = expect(yuuka_plan_add(plan, &bad), YUUKA_ERR_INVALID_ARGUMENT, "short norm weight span") && ok;
        bad = op;
        bad.u[0] = 2;
        ok = expect(yuuka_plan_add(plan, &bad), YUUKA_ERR_INVALID_ARGUMENT, "invalid output gate") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_HC_REPLICATE, roomy);
        op.buf[0] = tiny;
        op.n[0] = 1;
        op.n[1] = 4;
        op.n[2] = 1;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "HC replicate exact source size") && ok;
        op.off[0] = 4;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT, "HC short source") && ok;
        op.off[0] = 0;
        op.off[1] = 2;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT, "HC unaligned output") && ok;
        op.off[1] = 0;
        op.buf[0] = roomy;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT, "HC overlapping output") && ok;
    }
    {
        // The streaming LM head keeps one accumulator per row per channel in
        // registers, so a row block above the cap has no kernel.
        yuuka_op op = make_op(YUUKA_OP_LM_HEAD, roomy);
        op.n[0] = 256;
        op.n[1] = 1;
        op.n[2] = 17;
        op.u[0] = YUUKA_DTYPE_Q8_0;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT,
                    "LM_HEAD rows") && ok;
    }
    {
        // A K step that is not a multiple of 256 cannot be one quantization
        // block, which is a capability failure rather than an argument error.
        yuuka_op op = make_op(YUUKA_OP_LM_HEAD, roomy);
        op.n[0] = 384;
        op.n[1] = 1;
        op.n[2] = 1;
        op.u[0] = YUUKA_DTYPE_Q8_0;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_UNSUPPORTED,
                    "LM_HEAD width") && ok;
    }
    {
        // roomy holds 256 bytes, while one 256-wide Q8_0 weight row is 272.
        yuuka_op op = make_op(YUUKA_OP_LM_HEAD, roomy);
        op.n[0] = 256;
        op.n[1] = 1;
        op.n[2] = 1;
        op.u[0] = YUUKA_DTYPE_Q8_0;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT,
                    "LM_HEAD weight size") && ok;
    }
    {
        yuuka_buffer * scratch = nullptr;
        if (yuuka_buffer_alloc(device, 2048, &scratch) != YUUKA_OK) {
            std::fprintf(stderr, "SwiGLU Q8_1 test scratch: %s\n", yuuka_last_error());
            ok = false;
        } else {
            yuuka_op op = make_op(YUUKA_OP_SILU_MUL_QUANT_Q8_1, scratch);
            op.n[0] = 128;
            op.n[1] = 1;
            op.off[0] = 16;
            op.off[1] = 544;
            op.off[2] = 1088;
            op.off[3] = 1224;
            for (int i = 0; i < 4; ++i) {
                yuuka_op bad = op;
                bad.buf[i] = tiny;
                ok = expect(yuuka_plan_add(plan, &bad), YUUKA_ERR_INVALID_ARGUMENT,
                            "SwiGLU Q8_1 short buffer") && ok;
                bad = op;
                ++bad.off[i];
                ok = expect(yuuka_plan_add(plan, &bad), YUUKA_ERR_INVALID_ARGUMENT,
                            "SwiGLU Q8_1 unaligned offset") && ok;
            }
            yuuka_op bad = op;
            bad.off[2] = op.off[1];
            ok = expect(yuuka_plan_add(plan, &bad), YUUKA_ERR_INVALID_ARGUMENT,
                        "SwiGLU Q8_1 overlap") && ok;
            bad = op;
            bad.n[0] = 160;
            ok = expect(yuuka_plan_add(plan, &bad), YUUKA_ERR_UNSUPPORTED,
                        "SwiGLU Q8_1 width") && ok;
            yuuka_plan * fused_plan = nullptr;
            ok = expect(yuuka_plan_create(device, &fused_plan), YUUKA_OK,
                        "SwiGLU Q8_1 plan") && ok;
            if (fused_plan != nullptr) {
                ok = expect(yuuka_plan_add(fused_plan, &op), YUUKA_OK,
                            "SwiGLU Q8_1 valid offset spans") && ok;
                yuuka_plan_destroy(fused_plan);
            }
            yuuka_buffer_free(scratch);
        }
    }

    // The same shapes with roomy buffers must still be accepted.
    {
        yuuka_op op = make_op(YUUKA_OP_RMSNORM, roomy);
        op.n[0] = 8;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "RMSNORM valid") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_L2NORM, roomy);
        op.n[0] = 1;
        op.n[1] = 8;
        op.n[2] = 8;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "L2NORM valid") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_GATED_RMSNORM, roomy);
        op.n[0] = 8;
        op.n[1] = 1;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "GATED_RMSNORM valid") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_RMSNORM_HEADS, roomy);
        op.n[0] = 8;
        op.n[1] = 1;
        op.n[2] = 8;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "RMSNORM_HEADS valid") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_ROPE, roomy);
        op.n[0] = 1;
        op.n[1] = 8;
        op.n[2] = 8;
        op.n[3] = 8;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "ROPE valid") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_ATTENTION, roomy);
        op.n[0] = 1;
        op.n[1] = 1;
        op.n[2] = 8;
        op.n[3] = 8;
        op.u[0] = 8;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "ATTENTION valid") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_CONV1D, roomy);
        op.n[0] = 4;
        op.n[1] = 2;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "CONV1D valid") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_GDN, roomy);
        op.n[0] = 1;
        op.n[1] = 1;
        op.n[2] = 4;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "GDN valid") && ok;
    }
    for (uint32_t code : {YUUKA_OP_SILU_MUL, YUUKA_OP_ADD, YUUKA_OP_COPY, YUUKA_OP_SCALE}) {
        yuuka_op op = make_op(code, roomy);
        op.n[0] = 8;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "elementwise valid") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_KV_WRITE, roomy);
        op.n[0] = 8;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "KV_WRITE valid") && ok;
    }

    // The fused decode matvec forms need a packed weight buffer and a 256-aligned
    // input width, so they are checked separately below.
    // The fused delta-net pair needs more room than the elementwise buffers: the
    // recurrent state is 128x128 FP32 per head.
    yuuka_buffer * wide = nullptr;
    if (yuuka_buffer_alloc(device, 1u << 20, &wide) != YUUKA_OK) {
        std::fprintf(stderr, "wide buffer: %s\n", yuuka_last_error());
        ok = false;
    } else {
        yuuka_op op = make_op(YUUKA_OP_RECURRENT_TOKEN, wide);
        op.n[0] = 1;
        op.n[1] = 2;
        op.n[2] = 128;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "RECURRENT_TOKEN valid") && ok;
        yuuka_op conv = make_op(YUUKA_OP_CONV_L2NORM, wide);
        conv.n[0] = 256;
        conv.n[1] = 4;
        conv.n[2] = 256;
        conv.n[3] = 128;
        conv.n[4] = 128;
        ok = expect(yuuka_plan_add(plan, &conv), YUUKA_OK, "CONV_L2NORM valid") && ok;
        // Both kernels are compiled for the supported geometry, so a shape the
        // plan builder would refuse must be refused here as well.
        yuuka_op narrow = make_op(YUUKA_OP_RECURRENT_TOKEN, wide);
        narrow.n[0] = 1;
        narrow.n[1] = 2;
        narrow.n[2] = 64;
        ok = expect(yuuka_plan_add(plan, &narrow), YUUKA_ERR_UNSUPPORTED,
                    "RECURRENT_TOKEN narrow state") && ok;
        yuuka_op unaligned = make_op(YUUKA_OP_CONV_L2NORM, wide);
        unaligned.n[0] = 192;
        unaligned.n[1] = 4;
        unaligned.n[2] = 128;
        unaligned.n[3] = 128;
        unaligned.n[4] = 128;
        ok = expect(yuuka_plan_add(plan, &unaligned), YUUKA_ERR_UNSUPPORTED,
                    "CONV_L2NORM unaligned channels") && ok;

        // The fused decode matvec forms: the residual epilogue and the two-matrix
        // pair. Two megabytes hold the 256 x 256 Q4_K matrices the shape rules
        // ask for; the input and output rows are 256 floats.
        yuuka_buffer * packed = nullptr;
        yuuka_buffer * rows = nullptr;
        if (yuuka_buffer_alloc(device, 1u << 21, &packed) != YUUKA_OK ||
            yuuka_buffer_alloc(device, 1u << 16, &rows) != YUUKA_OK) {
            std::fprintf(stderr, "fused matvec buffers: %s\n", yuuka_last_error());
            ok = false;
        } else {
            yuuka_op residual = make_op(YUUKA_OP_GEMV_RESIDUAL, packed);
            residual.buf[1] = rows;
            residual.buf[2] = rows;
            residual.buf[3] = rows;
            residual.n[0] = 256;
            residual.n[1] = 256;
            residual.n[2] = 1;
            residual.u[0] = YUUKA_DTYPE_Q4_K;
            ok = expect(yuuka_plan_add(plan, &residual), YUUKA_OK, "GEMV_RESIDUAL valid") && ok;
            yuuka_op pair = make_op(YUUKA_OP_GEMV_PAIR, packed);
            pair.buf[1] = packed;
            pair.buf[2] = rows;
            pair.buf[3] = rows;
            pair.n[0] = 256;
            pair.n[1] = 256;
            pair.n[2] = 256;
            pair.u[0] = YUUKA_DTYPE_Q4_K;
            pair.u[1] = YUUKA_DTYPE_Q4_K;
            pair.u[2] = 0;
            ok = expect(yuuka_plan_add(plan, &pair), YUUKA_OK, "GEMV_PAIR valid") && ok;
            // The SwiGLU epilogue consumes the second row and needs equal widths.
            yuuka_op swiglu = pair;
            swiglu.u[2] = 1;
            swiglu.n[2] = 128;
            ok = expect(yuuka_plan_add(plan, &swiglu), YUUKA_ERR_INVALID_ARGUMENT,
                        "GEMV_PAIR swiglu unequal widths") && ok;
            // A mixed-dtype pair would need a run-time dispatch the kernel does
            // not take, so it is rejected instead of being run the slow way.
            yuuka_op mixed = pair;
            mixed.u[1] = YUUKA_DTYPE_Q6_K;
            ok = expect(yuuka_plan_add(plan, &mixed), YUUKA_ERR_UNSUPPORTED,
                        "GEMV_PAIR mixed dtypes") && ok;
            // The multi-row pair serves the small verify block from 2..16
            // rows (row blocks above five rows are launched in slices) and
            // rejects a row block outside that range.
            yuuka_op multi = pair;
            multi.n[3] = 3;
            ok = expect(yuuka_plan_add(plan, &multi), YUUKA_OK,
                        "GEMV_PAIR multi-row valid") && ok;
            yuuka_op multi16 = pair;
            multi16.n[3] = 16;
            ok = expect(yuuka_plan_add(plan, &multi16), YUUKA_OK,
                        "GEMV_PAIR 16-row valid") && ok;
            yuuka_op multi_bad = pair;
            multi_bad.n[3] = 17;
            ok = expect(yuuka_plan_add(plan, &multi_bad), YUUKA_ERR_UNSUPPORTED,
                        "GEMV_PAIR multi-row above cap") && ok;
            // An unsupported input width is rejected before the kernel sees it.
            yuuka_op narrow_in = residual;
            narrow_in.n[0] = 192;
            ok = expect(yuuka_plan_add(plan, &narrow_in), YUUKA_ERR_UNSUPPORTED,
                        "GEMV_RESIDUAL unaligned input") && ok;

            yuuka_op narrow_pair{};
            narrow_pair.code = YUUKA_OP_PREFILL_Q8_0_PAIR;
            narrow_pair.buf[0] = narrow_pair.buf[1] = packed;
            narrow_pair.buf[2] = narrow_pair.buf[3] = narrow_pair.buf[4] = rows;
            narrow_pair.off[1] = 2176;
            narrow_pair.off[3] = 2048;
            narrow_pair.off[4] = 2240;
            narrow_pair.n[0] = 128;
            narrow_pair.n[1] = 16;
            narrow_pair.n[2] = 3;
            narrow_pair.u[0] = narrow_pair.u[1] = YUUKA_DTYPE_Q8_0;
            yuuka_device_info info{};
            ok = expect(yuuka_device_info_get(device, &info), YUUKA_OK, "device info") && ok;
            const bool gfx1151 = std::strncmp(info.gcn_arch, "gfx1151", 7) == 0;
            ok = expect(yuuka_plan_add(plan, &narrow_pair),
                        gfx1151 ? YUUKA_OK : YUUKA_ERR_UNSUPPORTED,
                        "PREFILL_Q8_0_PAIR valid disjoint ranges") && ok;
            if (gfx1151) {
                yuuka_op invalid = narrow_pair;
                invalid.off[4] -= 4;
                ok = expect(yuuka_plan_add(plan, &invalid), YUUKA_ERR_INVALID_ARGUMENT,
                            "PREFILL_Q8_0_PAIR overlapping outputs") && ok;
                invalid = narrow_pair;
                invalid.off[2] = 4;
                ok = expect(yuuka_plan_add(plan, &invalid), YUUKA_ERR_INVALID_ARGUMENT,
                            "PREFILL_Q8_0_PAIR invalid input alignment") && ok;
                invalid = narrow_pair;
                invalid.buf[1] = tiny;
                ok = expect(yuuka_plan_add(plan, &invalid), YUUKA_ERR_INVALID_ARGUMENT,
                            "PREFILL_Q8_0_PAIR truncated weights") && ok;
                invalid = narrow_pair;
                invalid.u[1] = YUUKA_DTYPE_F16;
                ok = expect(yuuka_plan_add(plan, &invalid), YUUKA_ERR_UNSUPPORTED,
                            "PREFILL_Q8_0_PAIR incompatible dtype") && ok;
                // ABI 50 adds the 64-output wide pair route. It requires rank
                // divisible by 32, supports every dense dtype, and rejects
                // unknown routes.
                invalid = narrow_pair;
                invalid.route = 7;
                ok = expect(yuuka_plan_add(plan, &invalid), YUUKA_ERR_UNSUPPORTED,
                            "PREFILL_Q8_0_PAIR unknown route") && ok;
                invalid = narrow_pair;
                invalid.route = YUUKA_ROUTE_PREFILL_PAIR_WIDE;
                ok = expect(yuuka_plan_add(plan, &invalid), YUUKA_ERR_UNSUPPORTED,
                            "wide PREFILL_Q8_0_PAIR with rank 16") && ok;
                yuuka_op wide_pair = narrow_pair;
                wide_pair.n[1] = 32;
                wide_pair.off[4] = 4096;
                wide_pair.route = YUUKA_ROUTE_PREFILL_PAIR_WIDE;
                ok = expect(yuuka_plan_add(plan, &wide_pair), YUUKA_OK,
                            "wide PREFILL_Q8_0_PAIR rank 32") && ok;
                invalid = wide_pair;
                invalid.u[0] = invalid.u[1] = YUUKA_DTYPE_F16;
                ok = expect(yuuka_plan_add(plan, &invalid), YUUKA_OK,
                            "wide PREFILL_Q8_0_PAIR F16 rank 32") && ok;
            }
            yuuka_buffer_free(rows);
            yuuka_buffer_free(packed);
        }
        yuuka_buffer_free(wide);
    }

    ok = test_qsa_split_span(device, plan) && ok;
    for (yuuka_dtype dtype : {YUUKA_DTYPE_F32, YUUKA_DTYPE_Q8_0}) {
        ok = test_split_attention_validation(device, roomy, dtype) && ok;
    }
    ok = test_ssm_conv_validation(device, plan) && ok;
    ok = test_attn_projection_validation(device, plan) && ok;
    ok = test_moe_f16_wide_validation(device, plan) && ok;
    ok = test_hc_mix_retile_validation(device, plan) && ok;
    ok = test_retired_opcodes(plan, roomy) && ok;
    yuuka_plan_destroy(plan);
    yuuka_buffer_free(roomy);
    yuuka_buffer_free(tiny);
    yuuka_device_close(device);
    return ok ? 0 : 1;
}
