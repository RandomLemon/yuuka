// Verifies that every legacy single-token plan operation is validated before it
// enters the plan. Undersized buffers must fail at yuuka_plan_add instead of
// reaching execution.
#include "yuuka_hip.h"

#include <cstdio>
#include <cstring>
#include <initializer_list>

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

yuuka_op make_op(uint32_t code, yuuka_buffer * buf) {
    yuuka_op op{};
    op.code = code;
    for (int i = 0; i < 12; ++i) op.buf[i] = buf;
    return op;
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
        op.code = YUUKA_OP_ATTENTION_PREFILL_PAGED;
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
    yuuka_op bad = op;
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
    for (uint32_t code : {0u, uint32_t(YUUKA_OP_MOE_REDUCE_HC_COMBINE_Q8) + 1}) {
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
    // Every enum value must own a descriptor row. An unregistered code is the
    // only path that reports "unknown op code" from plan_add.
    for (uint32_t code = YUUKA_OP_GEMV; code <= YUUKA_OP_MOE_REDUCE_HC_COMBINE_Q8; ++code) {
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
        if (status == YUUKA_ERR_UNSUPPORTED && message != nullptr &&
            std::strstr(message, "unknown op code") != nullptr) {
            std::fprintf(stderr, "opcode %u has no descriptor row\n", code);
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
    for (uint32_t code = YUUKA_OP_GEMV; code <= YUUKA_OP_MOE_REDUCE_HC_COMBINE_Q8; ++code) {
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
    const int total = YUUKA_OP_MOE_REDUCE_HC_COMBINE_Q8 - YUUKA_OP_GEMV + 1;
    ok = ok && rejected_null == total && rejected_short == total;
    yuuka_buffer_free(tiny);
    yuuka_buffer_free(roomy);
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
    ok = test_every_opcode_rejection(device) && ok;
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
        // The one-row selected router takes logits, ids, and weights only. The
        // roomy buffer holds 64 exponents, 8 ids, and 8 weights.
        yuuka_op op = make_op(YUUKA_OP_MOE_ROUTE_SELECTED, roomy);
        op.n[0] = 1;
        op.n[1] = 64;
        op.n[2] = 8;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "MOE_ROUTE_SELECTED") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_MOE_ROUTE_SELECTED, roomy);
        op.n[0] = 2;
        op.n[1] = 64;
        op.n[2] = 8;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT,
                    "MOE_ROUTE_SELECTED rows") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_MOE_ROUTE_SELECTED, roomy);
        op.n[0] = 1;
        op.n[1] = 64;
        op.n[2] = 33;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_UNSUPPORTED,
                    "MOE_ROUTE_SELECTED slots") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_MOE_ROUTE_SELECTED, roomy);
        op.n[0] = 1;
        op.n[1] = 1025;
        op.n[2] = 8;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_UNSUPPORTED,
                    "MOE_ROUTE_SELECTED experts") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_MOE_ROUTE_SELECTED, tiny);
        op.n[0] = 1;
        op.n[1] = 2;
        op.n[2] = 1;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT,
                    "MOE_ROUTE_SELECTED short") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_MOE_ROUTE_SELECTED, roomy);
        op.buf[2] = nullptr;
        op.n[0] = 1;
        op.n[1] = 64;
        op.n[2] = 8;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT,
                    "MOE_ROUTE_SELECTED missing") && ok;
    }
    {
        yuuka_op op = make_op(YUUKA_OP_MOE_ROUTE_SELECTED, roomy);
        op.off[1] = 4;
        op.n[0] = 1;
        op.n[1] = 64;
        op.n[2] = 8;
        ok = expect(yuuka_plan_add(plan, &op), YUUKA_ERR_INVALID_ARGUMENT,
                    "MOE_ROUTE_SELECTED offset") && ok;
    }
    {
        yuuka_buffer * weights = nullptr;
        yuuka_buffer * out = nullptr;
        if (yuuka_buffer_alloc(device, 4 + 2 * 136, &weights) == YUUKA_OK &&
            yuuka_buffer_alloc(device, 256 * sizeof(float), &out) == YUUKA_OK) {
            yuuka_op op = make_op(YUUKA_OP_EMBEDDING_BATCH, roomy);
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
        for (uint32_t code : {YUUKA_OP_GEMV, YUUKA_OP_GEMV_BATCH, YUUKA_OP_GEMM,
                              YUUKA_OP_LM_HEAD, YUUKA_OP_EMBEDDING,
                              YUUKA_OP_EMBEDDING_BATCH}) {
            yuuka_op op = make_op(code, roomy);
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
            yuuka_buffer_alloc(device, 4096, &rows) != YUUKA_OK) {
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
    yuuka_plan_destroy(plan);
    yuuka_buffer_free(roomy);
    yuuka_buffer_free(tiny);
    yuuka_device_close(device);
    return ok ? 0 : 1;
}
