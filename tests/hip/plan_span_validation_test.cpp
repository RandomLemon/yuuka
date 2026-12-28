// Negative and non-zero-offset tests for unified off[i] span, overlap, and
// int-narrowing validation plus the non-silent paged prefill launcher guard.
#include "bridge_internal.h"
#include "test_harness.h"

#include <cstring>
#include <string>
#include <vector>

namespace {

// expect_plan_add adds op to a fresh plan and checks status and (optionally) a
// substring of yuuka_last_error, so top-level checks cannot be confused with
// incidental buffer-size rejections.
bool expect_plan_add(context & ctx, const yuuka_op & op, yuuka_status want,
                     const char * label, const char * msg_substr = nullptr) {
    yuuka_plan * plan = nullptr;
    if (yuuka_plan_create(ctx.device, &plan) != YUUKA_OK) {
        return false;
    }
    const yuuka_status got = yuuka_plan_add(plan, &op);
    bool ok = got == want;
    if (ok && want != YUUKA_OK && msg_substr != nullptr) {
        ok = std::strstr(yuuka_last_error(), msg_substr) != nullptr;
    }
    if (!ok) {
        std::fprintf(stderr, "%s: got status %d (%s), want %d substr=%s\n",
                     label, int(got), yuuka_last_error(), int(want),
                     msg_substr != nullptr ? msg_substr : "-");
    }
    (void)yuuka_plan_destroy(plan);
    return ok;
}

int test_rmsnorm_and_argmax(context & ctx) {
    yuuka_buffer * big = upload(ctx, nullptr, 8192);
    CHECK(big != nullptr);
    bool ok = true;

    yuuka_op r{};
    r.code = YUUKA_OP_RMSNORM;
    r.buf[0] = r.buf[1] = r.buf[2] = big;
    r.off[0] = 0;
    r.off[1] = 64;   // non-zero valid weight offset (16-aligned)
    r.off[2] = 128;  // non-zero valid output offset
    r.n[0] = 16;
    r.f[0] = 1e-5f;
    ok &= expect_plan_add(ctx, r, YUUKA_OK, "rmsnorm non-zero offsets");
    r.off[1] = 8192; // one past end: old code checked offset 0 and passed
    ok &= expect_plan_add(ctx, r, YUUKA_ERR_INVALID_ARGUMENT, "rmsnorm off[1] past end");
    r.off[1] = 4;    // misaligned for float4 weight path (n%4==0)
    ok &= expect_plan_add(ctx, r, YUUKA_ERR_INVALID_ARGUMENT, "rmsnorm off[1] misaligned");
    r.off[1] = 64;
    r.off[2] = 96;   // dst [96,160) partially overlaps weight [64,128)
    ok &= expect_plan_add(ctx, r, YUUKA_ERR_INVALID_ARGUMENT, "rmsnorm weight/dst partial overlap");
    r.off[2] = 128;
    r.off[1] = 64;
    r.off[2] = 32;   // dst partially overlaps src [0,64)
    ok &= expect_plan_add(ctx, r, YUUKA_ERR_INVALID_ARGUMENT, "rmsnorm src/dst partial overlap");

    yuuka_buffer * logits = upload(ctx, nullptr, 512);
    yuuka_buffer * tok = upload(ctx, nullptr, 64);
    yuuka_buffer * val = upload(ctx, nullptr, 64);
    CHECK(logits && tok && val);
    yuuka_op a{};
    a.code = YUUKA_OP_ARGMAX;
    a.buf[0] = logits;
    a.buf[1] = tok;
    a.buf[2] = val;
    a.n[0] = 2;
    a.n[1] = 16;
    ok &= expect_plan_add(ctx, a, YUUKA_OK, "argmax baseline");
    a.n[1] = uint64_t(1) << 31; // vocab = 2^31: fits u64 element math, overflows int
    ok &= expect_plan_add(ctx, a, YUUKA_ERR_INVALID_ARGUMENT,
                          "argmax vocab 2^31", "invalid argmax dimensions");
    a.n[1] = 16;
    a.buf[1] = logits; // tokens output overlaps logits input
    ok &= expect_plan_add(ctx, a, YUUKA_ERR_INVALID_ARGUMENT, "argmax tokens overlap logits");
    a.buf[1] = tok;
    a.buf[2] = tok;    // two writable outputs overlap
    ok &= expect_plan_add(ctx, a, YUUKA_ERR_INVALID_ARGUMENT, "argmax values overlap tokens");

    yuuka_buffer_free(val);
    yuuka_buffer_free(tok);
    yuuka_buffer_free(logits);
    yuuka_buffer_free(big);
    return ok ? 0 : 1;
}

int test_paged_and_batch(context & ctx) {
    yuuka_buffer * kvSrc = upload(ctx, nullptr, 512);
    yuuka_buffer * kp = upload(ctx, nullptr, 2048);
    yuuka_buffer * vp = upload(ctx, nullptr, 2048);
    yuuka_buffer * table = upload(ctx, nullptr, 64);
    CHECK(kvSrc && kp && vp && table);
    bool ok = true;

    yuuka_op kv{};
    kv.code = YUUKA_OP_KV_WRITE;
    kv.route = YUUKA_ROUTE_KV_WRITE_PAGED;
    kv.buf[0] = kvSrc;
    kv.buf[1] = kvSrc;
    kv.buf[2] = kp;
    kv.buf[3] = vp;
    kv.buf[4] = table;
    kv.n[0] = 16;
    kv.u[0] = 4;
    kv.u[1] = 4;
    kv.u[2] = YUUKA_DTYPE_F32;
    kv.off[2] = 256;
    kv.off[3] = 512;
    kv.off[4] = 4;   // non-zero aligned table offset
    ok &= expect_plan_add(ctx, kv, YUUKA_OK, "paged kv non-zero offsets");
    kv.off[4] = 64;  // out of range at off[4] (table needs 4 bytes at offset 64 in 64B buffer)
    ok &= expect_plan_add(ctx, kv, YUUKA_ERR_INVALID_ARGUMENT, "paged kv off[4] past end");
    kv.off[4] = 4;
    kv.off[2] = 1900; // [1900, 2156) exceeds 2048B pool
    ok &= expect_plan_add(ctx, kv, YUUKA_ERR_INVALID_ARGUMENT, "paged kv pool off[2] past end");

    // Paged decode attention pool offsets (buf1/buf2) use off[i].
    yuuka_op att{};
    att.code = YUUKA_OP_ATTENTION;
    att.route = YUUKA_ROUTE_ATTENTION_PAGED;
    att.buf[0] = kp;
    att.buf[1] = vp;   // 2048B pool
    att.buf[2] = kp;   // distinct pool buffer for K and V
    att.buf[3] = table;
    att.buf[4] = kvSrc;
    att.buf[5] = table;
    att.n[0] = 1;      // kv_heads
    att.n[1] = 1;      // heads
    att.n[2] = 16;     // head_dim
    att.n[3] = 16;     // kv_dim
    att.n[4] = 4;      // score_stride
    att.u[0] = 4;      // block_size
    att.u[1] = 4;      // capacity
    att.u[2] = YUUKA_DTYPE_F32;
    att.u[3] = 1;      // non-gated query -> q_elems = heads*head_dim (64B fits)
    // Note buf4 score buffer uses kvSrc (512B) and table slot 5 uses table (64B);
    // pool size at block_size 4, kv_dim 16 F32 is 256B.
    att.buf[4] = kvSrc;
    ok &= expect_plan_add(ctx, att, YUUKA_OK, "paged attention offset baseline");
    att.off[1] = 2048 - 64; // [1984, 2240) exceeds 2048B pool (needs 256B)
    ok &= expect_plan_add(ctx, att, YUUKA_ERR_INVALID_ARGUMENT, "paged attention pool off[1] past end");

    // Batch norm and head norm weight offset off[1] and int32 narrowing.
    yuuka_op bn{};
    bn.code = YUUKA_OP_RMSNORM;
    bn.route = YUUKA_ROUTE_RMSNORM_BATCH;
    bn.buf[0] = kp;
    bn.buf[1] = table; // table is 64B; weight 8 floats = 32B
    bn.buf[2] = vp;
    bn.n[0] = 8;
    bn.n[1] = 2;
    bn.n[2] = 8;
    bn.n[3] = 8;
    bn.f[0] = 1e-5f;
    bn.off[1] = 16;
    ok &= expect_plan_add(ctx, bn, YUUKA_OK, "batch norm off[1]=16");
    bn.off[1] = 40; // [40, 72) > 64B table buffer
    ok &= expect_plan_add(ctx, bn, YUUKA_ERR_INVALID_ARGUMENT, "batch norm off[1] past end");
    bn.off[1] = 16;
    bn.n[2] = uint64_t(1) << 40; // src_stride truncates int in launcher
    ok &= expect_plan_add(ctx, bn, YUUKA_ERR_INVALID_ARGUMENT, "batch norm stride int32 overflow");

    // BLAS paged prefill scratch offset off[5] and overlap.
    yuuka_buffer * pool = upload(ctx, nullptr, 65536);
    yuuka_buffer * q = upload(ctx, nullptr, 32768);
    yuuka_buffer * out = upload(ctx, nullptr, 8192);
    yuuka_buffer * bt = upload(ctx, nullptr, 256);
    CHECK(pool && q && out && bt);
    yuuka_op bl{};
    bl.code = YUUKA_OP_ATTENTION_PREFILL;
    bl.route = YUUKA_ROUTE_ATTENTION_PREFILL_PAGED;
    // The plan declares the tiled route for the case the prefix threshold in
    // f[2] is not met, which the validator requires for a BLAS plan.
    bl.flags = YUUKA_OP_FLAG_PREFILL_BLAS | YUUKA_OP_FLAG_PREFILL_ATTENTION_TILED;
    bl.buf[0] = q;
    bl.buf[1] = pool;
    bl.buf[2] = pool; // F16 KV read-only pools: overlap of two read-only spans allowed
    bl.buf[3] = out;
    bl.buf[4] = bt;
    bl.n[0] = 1;      // kv_heads
    bl.n[1] = 4;      // heads (GQA ratio 4)
    bl.n[2] = 64;     // head_dim
    bl.n[3] = 64;     // kv_dim
    bl.n[4] = 8;      // rows
    bl.u[0] = 16;     // block_size
    bl.u[1] = 64;     // capacity
    bl.u[2] = YUUKA_DTYPE_F16;
    bl.u[3] = 0;      // gated query stride 2*head_dim
    bl.f[0] = 0.125f;
    bl.f[2] = 2048.0f; // prefix threshold the dispatch compares against
    // BLAS requires u[3] == 0 per validator check ("BLAS attention requires gated F16 KV").
    // scratchBytes = (6*qElems + 4*kvElems + 6*scoreElems) elements: qElems =
    // heads*rows*head_dim = 2048 -> ~49 KiB FP16 element bytes, allocate 128 KiB.
    // Use a large scratch buffer for BLAS span tests.
    yuuka_buffer * blasScratch = upload(ctx, nullptr, 131072);
    CHECK(blasScratch != nullptr);
    bl.buf[5] = blasScratch;
    bl.off[5] = 256; // valid non-zero 4-aligned scratch offset
    const yuuka_status blas_base = [&]() {
        yuuka_plan * p = nullptr;
        yuuka_plan_create(ctx.device, &p);
        const yuuka_status s = yuuka_plan_add(p, &bl);
        yuuka_plan_destroy(p);
        return s;
    }();
    if (blas_base == YUUKA_OK) {
        ok &= expect_plan_add(ctx, bl, YUUKA_OK, "BLAS prefill off[5]=256");
        bl.off[5] = 131072; // past end of scratch buffer
        ok &= expect_plan_add(ctx, bl, YUUKA_ERR_INVALID_ARGUMENT, "BLAS prefill off[5] past end");
        bl.off[5] = 256;
        bl.buf[5] = out; // scratch overlaps output
        ok &= expect_plan_add(ctx, bl, YUUKA_ERR_INVALID_ARGUMENT, "BLAS prefill scratch overlaps out");
    } else {
        std::fprintf(stderr, "BLAS baseline shape rejected: %s (skip BLAS subcases)\n",
                     yuuka_last_error());
        // BLAS scratch validation fix is also covered by overlap/alignment logic;
        // require baseline valid so test never silently skips a negative case.
        ok = false;
    }

    yuuka_buffer_free(blasScratch);
    yuuka_buffer_free(bt);
    yuuka_buffer_free(out);
    yuuka_buffer_free(q);
    yuuka_buffer_free(pool);
    yuuka_buffer_free(table);
    yuuka_buffer_free(vp);
    yuuka_buffer_free(kp);
    yuuka_buffer_free(kvSrc);
    return ok ? 0 : 1;
}

int test_selected_moe_and_recurrent(context & ctx) {
    bool ok = true;
    // Selected MoE gate/up and down with non-zero offsets.
    yuuka_buffer * mBuf = upload(ctx, nullptr, 32768);
    yuuka_buffer * ids = upload(ctx, nullptr, 256);
    yuuka_buffer * act = upload(ctx, nullptr, 1024);
    yuuka_buffer * norm = upload(ctx, nullptr, 1024);
    yuuka_buffer * out = upload(ctx, nullptr, 1024);
    CHECK(mBuf && ids && act && norm && out);

    yuuka_op gu{};
    gu.code = YUUKA_OP_MOE_GATE_UP;
    gu.route = YUUKA_ROUTE_MOE_SELECTED;
    gu.buf[0] = norm; gu.buf[1] = ids; gu.buf[2] = mBuf; gu.buf[3] = mBuf; gu.buf[4] = act;
    gu.off[0] = 16; gu.off[1] = 4; gu.off[2] = 32; gu.off[3] = 8192; gu.off[4] = 16;
    gu.n[0] = 64; gu.n[1] = 64; gu.n[2] = 1; gu.n[3] = 1; gu.n[4] = 2;
    gu.u[0] = YUUKA_DTYPE_Q8_0;
    ok &= expect_plan_add(ctx, gu, YUUKA_OK, "moe selected gate_up non-zero offsets");
    gu.off[4] = 1024; // act needs 256B at offset 1024 of a 1024B buffer -> out of range
    ok &= expect_plan_add(ctx, gu, YUUKA_ERR_INVALID_ARGUMENT, "moe gate_up off[4] past end");
    gu.off[4] = 16;
    gu.buf[4] = norm; gu.off[4] = 16; // act (writable) overlaps norm (read-only)
    ok &= expect_plan_add(ctx, gu, YUUKA_ERR_INVALID_ARGUMENT, "moe gate_up act overlaps norm");
    gu.buf[4] = act; gu.off[4] = 16;
    gu.n[2] = uint64_t(1) << 32;
    ok &= expect_plan_add(ctx, gu, YUUKA_ERR_INVALID_ARGUMENT,
                          "moe gate_up rows > INT32_MAX", "exceed int32");

    yuuka_op dn{};
    dn.code = YUUKA_OP_MOE_DOWN;
    dn.route = YUUKA_ROUTE_MOE_SELECTED;
    dn.buf[0] = act; dn.buf[1] = ids; dn.buf[2] = mBuf; dn.buf[3] = out;
    dn.off[0] = 4; dn.off[1] = 4; dn.off[2] = 64; dn.off[3] = 8;
    dn.n[0] = 64; dn.n[1] = 64; dn.n[2] = 1; dn.n[3] = 1; dn.n[4] = 2;
    dn.u[0] = YUUKA_DTYPE_Q8_0;
    ok &= expect_plan_add(ctx, dn, YUUKA_OK, "moe selected down non-zero offsets");
    dn.off[3] = 1024; // out needs 256B at offset 1024 of a 1024B buffer
    ok &= expect_plan_add(ctx, dn, YUUKA_ERR_INVALID_ARGUMENT, "moe down off[3] past end");

    // RECURRENT_CHUNK overflow and scratch overlap checks.
    yuuka_op rc{};
    rc.code = YUUKA_OP_RECURRENT_CHUNK;
    rc.n[0] = 8; rc.n[1] = 1; rc.n[2] = 1; rc.n[3] = 128; rc.n[4] = 384; rc.n[5] = 128;
    rc.u[0] = 4; rc.u[1] = YUUKA_GATE_SILU; rc.f[0] = 1e-5f; rc.f[1] = 0.088f;
    const uint64_t float_counts[12] = {1152, 16384, 3072, 1024, 8, 8, 1536, 1, 1, 128, 1024, 3072};
    yuuka_buffer * rb[12] = {};
    for (int i = 0; i < 12; ++i) {
        rb[i] = upload(ctx, nullptr, float_counts[i] * 4);
        CHECK(rb[i] != nullptr);
        rc.buf[i] = rb[i];
    }
    ok &= expect_plan_add(ctx, rc, YUUKA_OK, "recurrent chunk baseline");
    yuuka_op rc_bad = rc;
    rc_bad.n[1] = uint64_t(1) << 56; // groups = 2^56 overflows 2*groups*state
    ok &= expect_plan_add(ctx, rc_bad, YUUKA_ERR_INVALID_ARGUMENT,
                          "recurrent groups=2^56", "invalid recurrent chunk dimensions");
    rc_bad = rc;
    rc_bad.n[1] = uint64_t(1) << 62; // 2*groups wraps 64-bit multiplication
    ok &= expect_plan_add(ctx, rc_bad, YUUKA_ERR_INVALID_ARGUMENT,
                          "recurrent groups=2^62", "invalid recurrent chunk dimensions");
    rc_bad = rc;
    rc_bad.n[0] = uint64_t(1) << 32; // rows > INT32_MAX on route 0 too
    ok &= expect_plan_add(ctx, rc_bad, YUUKA_ERR_INVALID_ARGUMENT,
                          "recurrent route0 rows > INT32_MAX", "invalid recurrent chunk dimensions");

    // Scratch buf12 valid disjoint vs overlapping writable out and read-only qkv.
    yuuka_buffer * scratch = upload(ctx, nullptr, 65536);
    yuuka_buffer * sharedBig = upload(ctx, nullptr, 65536);
    CHECK(scratch && sharedBig);
    yuuka_op rcs = rc;
    rcs.buf[12] = scratch;
    ok &= expect_plan_add(ctx, rcs, YUUKA_OK, "recurrent scratch disjoint accepted");
    rcs.buf[12] = sharedBig;
    rcs.buf[10] = sharedBig;
    rcs.off[10] = 0;
    rcs.off[12] = 64; // overlapping byte ranges in one buffer
    ok &= expect_plan_add(ctx, rcs, YUUKA_ERR_INVALID_ARGUMENT,
                          "recurrent scratch overlaps out", "overlap");
    rcs = rc;
    rcs.buf[12] = sharedBig;
    rcs.buf[2] = sharedBig; // qkv read-only input
    rcs.off[2] = 0;
    rcs.off[12] = 128;
    ok &= expect_plan_add(ctx, rcs, YUUKA_ERR_INVALID_ARGUMENT,
                          "recurrent scratch overlaps qkv", "overlap");
    // Disjoint slices of the same underlying buffer remain allowed.
    rcs = rc;
    rcs.buf[12] = sharedBig;
    rcs.buf[11] = sharedBig; // conv (need 12288B) and scratch (8192B) disjoint
    rcs.off[11] = 0;
    rcs.off[12] = 16384;
    ok &= expect_plan_add(ctx, rcs, YUUKA_OK, "recurrent disjoint sub-spans accepted");

    yuuka_buffer_free(sharedBig);
    yuuka_buffer_free(scratch);
    for (int i = 0; i < 12; ++i) yuuka_buffer_free(rb[i]);
    yuuka_buffer_free(out);
    yuuka_buffer_free(norm);
    yuuka_buffer_free(act);
    yuuka_buffer_free(ids);
    yuuka_buffer_free(mBuf);
    return ok ? 0 : 1;
}

int test_qsa_block_size(context & ctx) {
    yuuka_buffer * b0 = upload(ctx, nullptr, 256);
    yuuka_buffer * b1 = upload(ctx, nullptr, 256);
    yuuka_buffer * b2 = upload(ctx, nullptr, 256);
    yuuka_buffer * pool = upload(ctx, nullptr, 4096);
    yuuka_buffer * tbl = upload(ctx, nullptr, 256);
    CHECK(b0 && b1 && b2 && pool && tbl);
    yuuka_op q{};
    q.code = YUUKA_OP_QSA_INDEXER_WRITE;
    q.buf[0] = b0; q.buf[1] = b1; q.buf[2] = b2; q.buf[3] = pool; q.buf[4] = tbl;
    q.n[0] = 2; q.n[1] = 2; q.n[2] = 2; q.n[3] = 2; q.n[4] = 0;
    q.u[0] = 4; q.u[1] = 8; q.u[2] = YUUKA_DTYPE_F32;
    q.f[0] = 1e-5f; q.f[1] = 1e7f;
    bool ok = expect_plan_add(ctx, q, YUUKA_OK, "qsa baseline");
    q.u[0] = 0x80000000u; // block_size > INT32_MAX: int(u[0]) would go negative
    ok &= expect_plan_add(ctx, q, YUUKA_ERR_INVALID_ARGUMENT,
                          "qsa block_size>INT32_MAX", "QSA paging");
    q.u[0] = 4;
    q.u[1] = 0x80000000u; // capacity > INT32_MAX
    ok &= expect_plan_add(ctx, q, YUUKA_ERR_INVALID_ARGUMENT,
                          "qsa capacity=2^40", "QSA paging");

    yuuka_buffer_free(tbl);
    yuuka_buffer_free(pool);
    yuuka_buffer_free(b2);
    yuuka_buffer_free(b1);
    yuuka_buffer_free(b0);
    return ok ? 0 : 1;
}

int test_launcher_rejects_invalid_params(context & ctx) {
    // Build a valid non-BLAS paged prefill attention plan, verify normal
    // execution succeeds, then white-box mutate rows (n[4]) to 0 after
    // plan_add so dispatch reaches launch_attention_prefill_paged_f32 with
    // rows=0. The launcher must return hipErrorInvalidValue (surfaced as
    // YUUKA_ERR_DEVICE), never silent hipSuccess.
    yuuka_buffer * q = upload(ctx, nullptr, 8192);
    yuuka_buffer * pool1 = upload(ctx, nullptr, 65536);
    yuuka_buffer * pool2 = upload(ctx, nullptr, 65536);
    yuuka_buffer * out = upload(ctx, nullptr, 8192);
    yuuka_buffer * tbl = upload(ctx, nullptr, 256);
    CHECK(q && pool1 && pool2 && out && tbl);

    yuuka_op op{};
    op.code = YUUKA_OP_ATTENTION_PREFILL;
    op.route = YUUKA_ROUTE_ATTENTION_PREFILL_PAGED;
    op.buf[0] = q; op.buf[1] = pool1; op.buf[2] = pool2; op.buf[3] = out;
    op.buf[4] = tbl;
    op.n[0] = 1; op.n[1] = 4; op.n[2] = 64; op.n[3] = 64; op.n[4] = 8; op.n[5] = 0;
    op.u[0] = 16; op.u[1] = 64; op.u[2] = YUUKA_DTYPE_F32; op.u[3] = 1;
    op.f[0] = 0.125f;
    yuuka_plan * plan = nullptr;
    CHECK(yuuka_plan_create(ctx.device, &plan) == YUUKA_OK);
    CHECK_STATUS(yuuka_plan_add(plan, &op));
    CHECK_STATUS(yuuka_plan_execute(plan, ctx.stream, 0, 0, 1, ctx.event));
    CHECK_STATUS(yuuka_event_wait(ctx.event));

    plan->ops[0].n[4] = 0; // mutate after validation: launcher sees rows == 0
    const yuuka_status st = yuuka_plan_execute(plan, ctx.stream, 0, 0, 1, ctx.event);
    if (st == YUUKA_OK) {
        std::fprintf(stderr, "paged prefill launcher silently returned success for rows=0\n");
    }
    yuuka_plan_destroy(plan);
    yuuka_buffer_free(tbl);
    yuuka_buffer_free(out);
    yuuka_buffer_free(pool2);
    yuuka_buffer_free(pool1);
    yuuka_buffer_free(q);
    return st != YUUKA_OK ? 0 : 1;
}

int test_policy_field_overrides(context & ctx) {
    bool ok = true;
    // GEMM F32 kernel form u[2] must be explicit: the four forms are accepted
    // with real non-overlapping buffers, and 0 and 5 are rejected.
    yuuka_buffer * w = upload(ctx, nullptr, 2048ULL * 256 * 4);
    yuuka_buffer * x = upload(ctx, nullptr, 512ULL * 2048 * 4);
    yuuka_buffer * out = upload(ctx, nullptr, 512ULL * 256 * 4);
    CHECK(w && x && out);
    for (uint32_t schedule = YUUKA_F32_SCHEDULE_SCALAR;
         schedule <= YUUKA_F32_SCHEDULE_WIDE104; ++schedule) {
        yuuka_op op{};
        op.code = YUUKA_OP_GEMM;
        op.buf[0] = w; op.buf[1] = x; op.buf[2] = out;
        op.n[0] = 2048; op.n[1] = 256; op.n[2] = 512;
        op.u[0] = YUUKA_DTYPE_F32; op.u[1] = YUUKA_GEMM_PATH_F32;
        op.u[2] = schedule;
        ok &= expect_plan_add(ctx, op, YUUKA_OK, "valid F32 kernel form");
    }
    {
        yuuka_op bad{};
        bad.code = YUUKA_OP_GEMM;
        bad.buf[0] = w; bad.buf[1] = x; bad.buf[2] = out;
        bad.n[0] = 2048; bad.n[1] = 256; bad.n[2] = 512;
        bad.u[0] = YUUKA_DTYPE_F32; bad.u[1] = YUUKA_GEMM_PATH_F32;
        bad.u[2] = 0;
        ok &= expect_plan_add(ctx, bad, YUUKA_ERR_INVALID_ARGUMENT,
                              "implicit F32 kernel form", "F32 gemm kernel form");
        bad.u[2] = 5;
        ok &= expect_plan_add(ctx, bad, YUUKA_ERR_INVALID_ARGUMENT,
                              "unknown F32 kernel form", "F32 gemm kernel form");
        // A tile form outside the measured router cell is unsupported.
        bad.u[2] = YUUKA_F32_SCHEDULE_WIDE104;
        bad.n[0] = 1024;
        ok &= expect_plan_add(ctx, bad, YUUKA_ERR_UNSUPPORTED,
                              "router tile form off the measured cell", "router tile forms");
        // A tile form needs 16-byte aligned weights and activations.
        bad.n[0] = 2048;
        bad.off[1] = 4;
        ok &= expect_plan_add(ctx, bad, YUUKA_ERR_INVALID_ARGUMENT,
                              "misaligned router tile form", "16-byte aligned");
        // The wide tile needs its measured row floor.
        bad.off[1] = 0;
        bad.n[2] = 255;
        ok &= expect_plan_add(ctx, bad, YUUKA_ERR_INVALID_ARGUMENT,
                              "wide router tile below its row floor", "wide F32 router tile");
        // A path that does not read u[2]/u[3] must leave them zero.
        bad.n[2] = 512;
        bad.u[1] = YUUKA_GEMM_PATH_WMMA;
        ok &= expect_plan_add(ctx, bad, YUUKA_ERR_INVALID_ARGUMENT,
                              "stale u[2] on the WMMA path", "does not read");
    }
    {
        yuuka_op bad{};
        bad.code = YUUKA_OP_GEMM;
        bad.buf[0] = w; bad.buf[1] = x; bad.buf[2] = out;
        bad.n[0] = 128; bad.n[1] = 128; bad.n[2] = 128;
        bad.u[0] = YUUKA_DTYPE_Q8_0; bad.u[1] = YUUKA_GEMM_PATH_MMQ;
        bad.u[2] = 16;
        ok &= expect_plan_add(ctx, bad, YUUKA_ERR_INVALID_ARGUMENT, "bad MMQ J", "MMQ direct tile");
        bad.u[2] = 0;
        ok &= expect_plan_add(ctx, bad, YUUKA_ERR_INVALID_ARGUMENT, "MMQ auto J rejected", "MMQ direct tile");
        bad.u[2] = 32; bad.u[3] = 2;
        ok &= expect_plan_add(ctx, bad, YUUKA_ERR_INVALID_ARGUMENT, "bad MMQ swizzle", "swizzle");
        bad.u[3] = 0; bad.n[3] = 2;
        ok &= expect_plan_add(ctx, bad, YUUKA_ERR_INVALID_ARGUMENT, "bad MMQ direct flag", "direct");
    }
    {
        yuuka_op bad{};
        bad.code = YUUKA_OP_GEMM;
        bad.buf[0] = w; bad.buf[1] = x; bad.buf[2] = out;
        bad.n[0] = 128; bad.n[1] = 256; bad.n[2] = 128;
        bad.u[0] = YUUKA_DTYPE_Q8_0; bad.u[1] = YUUKA_GEMM_PATH_F16_128;
        bad.n[3] = 2;
        ok &= expect_plan_add(ctx, bad, YUUKA_ERR_INVALID_ARGUMENT, "bad raster n[3]", "large-raster");
    }
    {
        yuuka_op bad{};
        bad.code = YUUKA_OP_RECURRENT_CHUNK;
        bad.u[2] = 2;
        ok &= expect_plan_add(ctx, bad, YUUKA_ERR_INVALID_ARGUMENT, "bad row pair u[2]", "row-pair");
    }
    {
        yuuka_op bad{};
        bad.code = YUUKA_OP_MOE_GATE_UP; bad.route = YUUKA_ROUTE_MOE_MMQ;
        bad.u[1] = YUUKA_MOE_GATE_UP_MMQ_SPLIT;
        bad.u[2] = 2;
        ok &= expect_plan_add(ctx, bad, YUUKA_ERR_INVALID_ARGUMENT, "bad MMQ direct-all", "direct-all");
    }
    yuuka_buffer_free(w); yuuka_buffer_free(x); yuuka_buffer_free(out);
    return ok ? 0 : 1;
}

} // namespace

int main() {
    context ctx{};
    if (const int status = setup(ctx); status != 0) {
        return status;
    }
    int rc = 0;
    if (test_rmsnorm_and_argmax(ctx) != 0) rc = 1;
    if (test_paged_and_batch(ctx) != 0) rc = 1;
    if (test_selected_moe_and_recurrent(ctx) != 0) rc = 1;
    if (test_qsa_block_size(ctx) != 0) rc = 1;
    if (test_launcher_rejects_invalid_params(ctx) != 0) rc = 1;
    if (test_policy_field_overrides(ctx) != 0) rc = 1;
    teardown(ctx);
    if (rc == 0) {
        std::printf("plan span and offset validation: pass\n");
    }
    return rc;
}
