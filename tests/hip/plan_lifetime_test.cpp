// Native lifetime and error-path checks for the C ABI: error message
// robustness, buffer retain/release semantics, and graph lifetime checks.
#include "bridge_internal.h"
#include "test_harness.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstring>

namespace {

static_assert(sizeof(yuuka_op) == 352 && offsetof(yuuka_op, route) == 8 &&
              offsetof(yuuka_op, buf) == 16 && offsetof(yuuka_op, off) == 144 &&
              offsetof(yuuka_op, n) == 272 && offsetof(yuuka_op, u) == 320 &&
              offsetof(yuuka_op, f) == 336,
              "native test sees pinned yuuka_op layout");

int test_struct_layout_smoke() {
    // Public struct layout smoke check matching bridge.cpp compile-time asserts.
    CHECK(sizeof(yuuka_op) == 352);
    CHECK(offsetof(yuuka_op, code) == 0);
    CHECK(offsetof(yuuka_op, flags) == 4);
    CHECK(offsetof(yuuka_op, route) == 8);
    CHECK(offsetof(yuuka_op, reserved) == 12);
    CHECK(offsetof(yuuka_op, buf) == 16);
    CHECK(offsetof(yuuka_op, off) == 144);
    CHECK(offsetof(yuuka_op, n) == 272);
    CHECK(offsetof(yuuka_op, u) == 320);
    CHECK(offsetof(yuuka_op, f) == 336);
    CHECK(sizeof(yuuka_device_info) == 416);
    CHECK(offsetof(yuuka_device_info, total_memory) == 384);
    return 0;
}

int test_error_paths(context & ctx) {
    // Populate a non-empty thread-local error string, then exercise null and
    // invalid arguments; every failure must keep a readable non-null message.
    CHECK(yuuka_stream_synchronize(nullptr) == YUUKA_ERR_INVALID_ARGUMENT);
    const char * msg = yuuka_last_error();
    CHECK(msg != nullptr && std::strlen(msg) > 0);

    CHECK(yuuka_device_open(-1, nullptr) == YUUKA_ERR_INVALID_ARGUMENT);
    CHECK(std::strlen(yuuka_last_error()) > 0);

    yuuka_buffer * buf = reinterpret_cast<yuuka_buffer *>(0x1);
    CHECK(yuuka_buffer_alloc(ctx.device, 0, &buf) == YUUKA_ERR_INVALID_ARGUMENT);
    CHECK(buf == reinterpret_cast<yuuka_buffer *>(0x1));
    CHECK(std::strlen(yuuka_last_error()) > 0);

    yuuka_plan * plan = nullptr;
    CHECK(yuuka_plan_create(ctx.device, &plan) == YUUKA_OK);
    CHECK(yuuka_plan_add(nullptr, nullptr) == YUUKA_ERR_INVALID_ARGUMENT);
    CHECK(std::strlen(yuuka_last_error()) > 0);
    CHECK(yuuka_plan_add(plan, nullptr) == YUUKA_ERR_INVALID_ARGUMENT);
    CHECK(std::strlen(yuuka_last_error()) > 0);

    // Creation and allocation must not leave the thread's current device
    // switched away from what the caller selected.
    int before = -1;
    CHECK(hipGetDevice(&before) == hipSuccess);
    yuuka_stream * s = nullptr;
    yuuka_event * e = nullptr;
    yuuka_buffer * b = nullptr;
    CHECK(yuuka_stream_create(ctx.device, &s) == YUUKA_OK);
    CHECK(yuuka_event_create(ctx.device, &e) == YUUKA_OK);
    CHECK(yuuka_buffer_alloc(ctx.device, 256, &b) == YUUKA_OK);
    int after = -1;
    CHECK(hipGetDevice(&after) == hipSuccess);
    CHECK(after == before);
    yuuka_stream_destroy(s);
    yuuka_event_destroy(e);
    yuuka_buffer_free(b);
    CHECK(hipGetDevice(&after) == hipSuccess);
    CHECK(after == before);

    yuuka_plan_destroy(plan);
    return 0;
}

int test_buffer_retain(context & ctx) {
    // Two plans share buffers; after the caller frees its handle both plans
    // reject execution, and destroying plans in either order releases the
    // underlying allocations; leak-freedom is checked under ASan/LSan.
    constexpr uint64_t kBytes = 4ull * 1024 * 1024;
    for (int iter = 0; iter < 10; ++iter) {
        const int order = iter % 2;
        yuuka_buffer * a = upload(ctx, nullptr, kBytes);
        yuuka_buffer * b = upload(ctx, nullptr, kBytes);
        CHECK(a != nullptr && b != nullptr);

        yuuka_plan * p1 = nullptr;
        yuuka_plan * p2 = nullptr;
        CHECK(yuuka_plan_create(ctx.device, &p1) == YUUKA_OK);
        CHECK(yuuka_plan_create(ctx.device, &p2) == YUUKA_OK);
        yuuka_op op{};
        op.code = YUUKA_OP_COPY;
        op.buf[0] = a;
        op.buf[1] = b;
        op.n[0] = 4;
        CHECK(yuuka_plan_add(p1, &op) == YUUKA_OK);
        CHECK(yuuka_plan_add(p2, &op) == YUUKA_OK);

        yuuka_buffer_free(a);
        a = nullptr;
        // While plans retain the handle, size/ptr queries report no live span.
        CHECK(yuuka_buffer_size(op.buf[0]) == 0);
        CHECK(yuuka_buffer_ptr(op.buf[0]) == nullptr);
        CHECK(yuuka_plan_execute(p1, ctx.stream, 0, 0, 1, ctx.event) ==
              YUUKA_ERR_INVALID_ARGUMENT);
        CHECK(yuuka_plan_execute(p2, ctx.stream, 0, 0, 1, ctx.event) ==
              YUUKA_ERR_INVALID_ARGUMENT);

        if (order == 0) {
            yuuka_plan_destroy(p1);
            yuuka_plan_destroy(p2);
        } else {
            yuuka_plan_destroy(p2);
            yuuka_plan_destroy(p1);
        }
        yuuka_buffer_free(b);
        b = nullptr;
    }
    return 0;
}

int test_graph_released_buffers(context & ctx) {
    constexpr uint64_t kBytes = 4ull * 1024 * 1024;
    for (int iter = 0; iter < 10; ++iter) {
        yuuka_buffer * src = upload(ctx, nullptr, kBytes);
        yuuka_buffer * dst = upload(ctx, nullptr, kBytes);
        yuuka_buffer * dyn = upload(ctx, nullptr, 8);
        CHECK(src != nullptr && dst != nullptr && dyn != nullptr);
        yuuka_plan * plan = nullptr;
        CHECK(yuuka_plan_create(ctx.device, &plan) == YUUKA_OK);
        yuuka_op op{};
        op.code = YUUKA_OP_COPY;
        op.buf[0] = dst;
        op.buf[1] = src;
        op.n[0] = 4;
        CHECK(yuuka_plan_add(plan, &op) == YUUKA_OK);

        // Releasing the dynamic buffer must make graph_replay fail cleanly.
        yuuka_graph * g_dyn = nullptr;
        CHECK(yuuka_graph_create(plan, ctx.stream, dyn, 1, &g_dyn) == YUUKA_OK);
        yuuka_buffer_free(dyn);
        dyn = nullptr;
        CHECK(yuuka_graph_replay(g_dyn, ctx.stream, ctx.event) ==
              YUUKA_ERR_INVALID_ARGUMENT);
        yuuka_graph_destroy(g_dyn);

        // Releasing a captured slot buffer must make graph_replay fail cleanly.
        yuuka_graph * g_slot = nullptr;
        CHECK(yuuka_graph_create(plan, ctx.stream, dst, 1, &g_slot) == YUUKA_OK);
        yuuka_buffer_free(src);
        src = nullptr;
        CHECK(yuuka_graph_replay(g_slot, ctx.stream, ctx.event) ==
              YUUKA_ERR_INVALID_ARGUMENT);
        yuuka_graph_destroy(g_slot);

        yuuka_plan_destroy(plan);
        yuuka_buffer_free(dst);
    }
    return 0;
}

int test_abi52_destructors(context & ctx) {
    CHECK(YUUKA_HIP_ABI_VERSION == 52);
    CHECK(yuuka_abi_version() == 52);
    CHECK(yuuka_buffer_free(nullptr) == YUUKA_OK);
    CHECK(yuuka_device_close(nullptr) == YUUKA_OK);
    CHECK(yuuka_stream_destroy(nullptr) == YUUKA_OK);
    CHECK(yuuka_event_destroy(nullptr) == YUUKA_OK);
    CHECK(yuuka_graph_destroy(nullptr) == YUUKA_OK);
    CHECK(yuuka_plan_destroy(nullptr) == YUUKA_OK);

    int before = -1, after = -1;
    CHECK(hipGetDevice(&before) == hipSuccess);
    yuuka_buffer * b = upload(ctx, nullptr, 64);
    CHECK(b != nullptr);
    yuuka_plan * plan = nullptr;
    CHECK(yuuka_plan_create(ctx.device, &plan) == YUUKA_OK);
    yuuka_op op{};
    op.code = YUUKA_OP_COPY;
    op.buf[0] = b;
    op.buf[1] = b;
    op.n[0] = 4;
    CHECK(yuuka_plan_add(plan, &op) == YUUKA_OK);

    CHECK(yuuka_buffer_free(b) == YUUKA_OK);
    // Second free is rejected explicitly while the plan retains the handle.
    CHECK(yuuka_buffer_free(b) == YUUKA_ERR_INVALID_ARGUMENT);
    CHECK(std::strlen(yuuka_last_error()) > 0);
    CHECK(hipGetDevice(&after) == hipSuccess);
    CHECK(after == before);
    CHECK(yuuka_plan_destroy(plan) == YUUKA_OK);
    CHECK(hipGetDevice(&after) == hipSuccess);
    CHECK(after == before);
    return 0;
}

int test_parallel_runtime_error_closure(context & ctx) {
    // Side range [0,1) copies 1 MiB into side_out on side stream; join is op 2.
    // Op 1 on main stream is a paged KV write whose position is valid at
    // plan_add (position is runtime) but position=capacity at execute fails
    // inside dispatch_kv_write_paged_rows after side work was forked.
    yuuka_stream * side = nullptr;
    CHECK(yuuka_stream_create(ctx.device, &side) == YUUKA_OK);
    const uint64_t side_floats = 262144; // 1 MiB
    std::vector<float> src_vec(side_floats, 7.0f);
    std::vector<float> zero_vec(side_floats, 0.0f);
    yuuka_buffer * src = upload(ctx, src_vec.data(), side_floats * 4);
    yuuka_buffer * side_out = upload(ctx, zero_vec.data(), side_floats * 4);
    yuuka_buffer * k = upload(ctx, src_vec.data(), 64);
    yuuka_buffer * kv_pool = upload(ctx, zero_vec.data(), 16 * 4 * 4);
    yuuka_buffer * v_pool = upload(ctx, zero_vec.data(), 16 * 4 * 4);
    int32_t block0 = 0;
    yuuka_buffer * table = upload(ctx, &block0, 4);
    CHECK(src != nullptr && side_out != nullptr && k != nullptr &&
          kv_pool != nullptr && v_pool != nullptr && table != nullptr);

    yuuka_plan * plan = nullptr;
    CHECK(yuuka_plan_create(ctx.device, &plan) == YUUKA_OK);
    yuuka_op c{};
    c.code = YUUKA_OP_COPY;
    c.buf[0] = side_out;
    c.buf[1] = src;
    c.n[0] = side_floats;
    CHECK(yuuka_plan_add(plan, &c) == YUUKA_OK); // 0: side copy

    yuuka_op kv{};
    kv.code = YUUKA_OP_KV_WRITE;
    kv.route = YUUKA_ROUTE_KV_WRITE_PAGED;
    kv.buf[0] = k;
    kv.buf[1] = k;
    kv.buf[2] = kv_pool;
    kv.buf[3] = v_pool;
    kv.buf[4] = table;
    kv.n[0] = 16; // kv_dim
    kv.u[0] = 4;  // block_size
    kv.u[1] = 4;  // capacity (4 rows)
    kv.u[2] = YUUKA_DTYPE_F32;
    CHECK(yuuka_plan_add(plan, &kv) == YUUKA_OK); // 1: between end and join
    yuuka_op main_op{};
    main_op.code = YUUKA_OP_COPY;
    main_op.buf[0] = table;
    main_op.buf[1] = k;
    main_op.n[0] = 1;
    // Keep join op simple and valid: copy side_out[0] into side_out[1] is
    // overlapping; instead copy src[0] into table? Table already has block 0.
    // Use another small buffer to avoid clobbering table contents.
    yuuka_buffer * join_out = upload(ctx, zero_vec.data(), 4);
    CHECK(join_out != nullptr);
    main_op.buf[0] = join_out;
    main_op.buf[1] = src;
    main_op.n[0] = 1;
    CHECK(yuuka_plan_add(plan, &main_op) == YUUKA_OK); // 2: join op
    CHECK(yuuka_plan_add_parallel(plan, 0, 1, 2) == YUUKA_OK);

    // Plain parallel execute: position 16 exceeds capacity 4 at dispatch time.
    for (int mode = 0; mode < 2; ++mode) {
        CHECK(yuuka_memcpy_h2d(side_out, zero_vec.data(), side_floats * 4) == YUUKA_OK);
        CHECK(yuuka_stream_synchronize(side) == YUUKA_OK);
        yuuka_status st = YUUKA_OK;
        if (mode == 0) {
            st = yuuka_plan_execute_parallel(plan, ctx.stream, side, 0, 16, 1, ctx.event);
        } else {
            uint32_t codes[3] = {};
            uint64_t times[3] = {};
            uint64_t count = 0;
            st = yuuka_plan_execute_profiled_parallel(
                plan, ctx.stream, side, 0, 16, 1, codes, times, 3, &count, ctx.event);
        }
        CHECK(st == YUUKA_ERR_INVALID_ARGUMENT);
        // Contract: completion is recorded on main even on post-submit failure,
        // and main is ordered after the forked side range before returning.
        CHECK(yuuka_event_wait(ctx.event) == YUUKA_OK);
        std::vector<float> got(side_floats, -1.0f);
        CHECK(yuuka_memcpy_d2h(got.data(), side_out, side_floats * 4) == YUUKA_OK);
        CHECK(got[0] == 7.0f && got[side_floats - 1] == 7.0f);
    }

    // Valid position afterwards still executes cleanly on the same streams.
    CHECK(yuuka_plan_execute_parallel(plan, ctx.stream, side, 0, 0, 1, ctx.event) ==
          YUUKA_OK);
    CHECK(yuuka_event_wait(ctx.event) == YUUKA_OK);

    CHECK(yuuka_plan_destroy(plan) == YUUKA_OK);
    yuuka_buffer_free(join_out);
    yuuka_buffer_free(table);
    yuuka_buffer_free(kv_pool);
    yuuka_buffer_free(v_pool);
    yuuka_buffer_free(k);
    yuuka_buffer_free(side_out);
    yuuka_buffer_free(src);
    CHECK(yuuka_stream_destroy(side) == YUUKA_OK);
    return 0;
}

int test_graph_capture_error_cleanup(context & ctx) {
    // Two failure positions in the parallel schedule:
    //   A) op 0 fails inside side range right after fork (join_event not yet
    //      recorded on side; side capture forked, not joined);
    //   B) op 1 fails after side range completed but before main's join wait.
    // Inject by appending valid RMSNORM ops and mutating plan->ops[k].route to
    // an unknown value after validation (white-box test of internal plan state).
    yuuka_stream * side = nullptr;
    CHECK(yuuka_stream_create(ctx.device, &side) == YUUKA_OK);
    std::vector<float> vals(64, 3.0f);
    yuuka_buffer * src = upload(ctx, vals.data(), sizeof(float) * 64);
    yuuka_buffer * s_out = upload(ctx, nullptr, sizeof(float) * 64);
    yuuka_buffer * m_out = upload(ctx, nullptr, sizeof(float) * 64);
    yuuka_buffer * m_out2 = upload(ctx, nullptr, sizeof(float) * 64);
    yuuka_buffer * dyn = upload(ctx, nullptr, 8);
    CHECK(src && s_out && m_out && m_out2 && dyn);

    for (int fail_index = 0; fail_index <= 1; ++fail_index) {
        yuuka_plan * plan = nullptr;
        CHECK(yuuka_plan_create(ctx.device, &plan) == YUUKA_OK);
        yuuka_op norm{};
        norm.code = YUUKA_OP_RMSNORM;
        norm.buf[0] = src;
        norm.buf[1] = src;
        norm.buf[2] = s_out;
        norm.n[0] = 4;
        norm.f[0] = 1e-5f;
        CHECK(yuuka_plan_add(plan, &norm) == YUUKA_OK); // 0: side range
        yuuka_op norm2 = norm;
        norm2.buf[2] = m_out;
        CHECK(yuuka_plan_add(plan, &norm2) == YUUKA_OK); // 1: between end and join
        yuuka_op cp{};
        cp.code = YUUKA_OP_COPY;
        cp.buf[0] = m_out2;
        cp.buf[1] = src;
        cp.n[0] = 4;
        CHECK(yuuka_plan_add(plan, &cp) == YUUKA_OK); // 2: join op
        CHECK(yuuka_plan_add_parallel(plan, 0, 1, 2) == YUUKA_OK);

        plan->ops[size_t(fail_index)].route = 99999u;

        yuuka_graph * graph = nullptr;
        const yuuka_status st =
            yuuka_graph_create_parallel(plan, ctx.stream, side, dyn, 1, &graph);
        CHECK(st == YUUKA_ERR_UNSUPPORTED);
        CHECK(graph == nullptr);
        CHECK(std::strstr(yuuka_last_error(), "unknown RMSNORM route") != nullptr);

        hipStreamCaptureStatus main_cap = hipStreamCaptureStatusActive;
        hipStreamCaptureStatus side_cap = hipStreamCaptureStatusActive;
        CHECK(hipStreamIsCapturing(ctx.stream->stream, &main_cap) == hipSuccess);
        CHECK(hipStreamIsCapturing(side->stream, &side_cap) == hipSuccess);
        CHECK(main_cap == hipStreamCaptureStatusNone);
        CHECK(side_cap == hipStreamCaptureStatusNone);

        // Restore a valid route; subsequent execute and capture must succeed
        // on the same streams, proving teardown left them usable.
        plan->ops[size_t(fail_index)].route = YUUKA_ROUTE_DEFAULT;
        CHECK(yuuka_plan_execute_parallel(plan, ctx.stream, side, 0, 0, 1, ctx.event) ==
              YUUKA_OK);
        CHECK(yuuka_event_wait(ctx.event) == YUUKA_OK);

        yuuka_graph * g2 = nullptr;
        CHECK(yuuka_graph_create_parallel(plan, ctx.stream, side, dyn, 1, &g2) ==
              YUUKA_OK);
        CHECK(yuuka_graph_replay(g2, ctx.stream, ctx.event) == YUUKA_OK);
        CHECK(yuuka_event_wait(ctx.event) == YUUKA_OK);

        CHECK(yuuka_graph_destroy(g2) == YUUKA_OK);
        CHECK(yuuka_plan_destroy(plan) == YUUKA_OK);
    }

    yuuka_buffer_free(dyn);
    yuuka_buffer_free(m_out2);
    yuuka_buffer_free(m_out);
    yuuka_buffer_free(s_out);
    yuuka_buffer_free(src);
    CHECK(yuuka_stream_destroy(side) == YUUKA_OK);
    return 0;
}

int test_dynamic_set_stream_order(context & ctx) {
    yuuka_buffer * dyn = upload(ctx, nullptr, 8);
    CHECK(dyn != nullptr);

    // Back-to-back writes without host sync: last write on the stream wins.
    for (int i = 0; i < 32; ++i) {
        CHECK(yuuka_dynamic_set(ctx.stream, dyn, 1, 10) == YUUKA_OK);
        const uint32_t want_pos = 0xf0000000u + uint32_t(i);
        CHECK(yuuka_dynamic_set(ctx.stream, dyn, 100 + i, want_pos) == YUUKA_OK);
        // ctx.stream is hipStreamNonBlocking: synchronize the stream before
        // relying on a default-stream synchronous D2H copy.
        CHECK(yuuka_stream_synchronize(ctx.stream) == YUUKA_OK);
        uint32_t got[2] = {};
        CHECK(yuuka_memcpy_d2h(got, dyn, 8) == YUUKA_OK);
        CHECK(got[0] == uint32_t(100 + i));
        CHECK(got[1] == want_pos);
    }

    // Graph replay on the same stream sees the most recent SetDynamic and
    // advances position from it (DYNAMIC_ADVANCE).
    yuuka_plan * plan = nullptr;
    CHECK(yuuka_plan_create(ctx.device, &plan) == YUUKA_OK);
    yuuka_op adv{};
    adv.code = YUUKA_OP_DYNAMIC_ADVANCE;
    adv.n[0] = 7;
    CHECK(yuuka_plan_add(plan, &adv) == YUUKA_OK);
    yuuka_graph * graph = nullptr;
    CHECK(yuuka_graph_create(plan, ctx.stream, dyn, 1, &graph) == YUUKA_OK);

    for (uint32_t base = 0; base < 4; ++base) {
        const uint32_t pos = 0x80000010u + base * 100u;
        CHECK(yuuka_dynamic_set(ctx.stream, dyn, 9, pos - 50u) == YUUKA_OK);
        CHECK(yuuka_dynamic_set(ctx.stream, dyn, 11, pos) == YUUKA_OK);
        CHECK(yuuka_graph_replay(graph, ctx.stream, ctx.event) == YUUKA_OK);
        CHECK(yuuka_event_wait(ctx.event) == YUUKA_OK);
        uint32_t got[2] = {};
        CHECK(yuuka_memcpy_d2h(got, dyn, 8) == YUUKA_OK);
        CHECK(got[0] == 11u);
        CHECK(got[1] == pos + 7u);
    }

    // Size too small and stream mismatch cases fail cleanly.
    yuuka_buffer * tiny = upload(ctx, nullptr, 4);
    CHECK(tiny != nullptr);
    CHECK(yuuka_dynamic_set(ctx.stream, tiny, 1, 2) == YUUKA_ERR_INVALID_ARGUMENT);
    yuuka_buffer_free(tiny);
    yuuka_graph_destroy(graph);
    yuuka_plan_destroy(plan);
    yuuka_buffer_free(dyn);
    return 0;
}

int test_device_index_and_blas_capture(context & ctx) {
    yuuka_buffer * src = upload(ctx, nullptr, 1024);
    yuuka_buffer * dst = upload(ctx, nullptr, 1024);
    yuuka_buffer * dyn = upload(ctx, nullptr, 8);
    CHECK(src && dst && dyn);
    yuuka_plan * plan = nullptr;
    CHECK(yuuka_plan_create(ctx.device, &plan) == YUUKA_OK);
    yuuka_op op{};
    op.code = YUUKA_OP_COPY;
    op.buf[0] = dst;
    op.buf[1] = src;
    op.n[0] = 4;
    CHECK(yuuka_plan_add(plan, &op) == YUUKA_OK);

    yuuka_event * ev = nullptr;
    CHECK(yuuka_event_create(ctx.device, &ev) == YUUKA_OK);
    CHECK(ev->device_index == ctx.stream->device_index);
    CHECK(yuuka_plan_execute(plan, ctx.stream, 0, 0, 1, ev) == YUUKA_OK);
    CHECK(yuuka_event_wait(ev) == YUUKA_OK);

    // White-box mismatched event device index rejected before submission.
    ev->device_index = 99;
    CHECK(yuuka_plan_execute(plan, ctx.stream, 0, 0, 1, ev) ==
          YUUKA_ERR_INVALID_ARGUMENT);
    CHECK(yuuka_buffer_copy(ctx.stream, dst, 0, src, 0, 16, ev) ==
          YUUKA_ERR_INVALID_ARGUMENT);
    ev->device_index = ctx.stream->device_index;
    CHECK(yuuka_plan_execute(plan, ctx.stream, 0, 0, 1, ev) == YUUKA_OK);
    CHECK(yuuka_event_wait(ev) == YUUKA_OK);

    yuuka_graph * g = nullptr;
    CHECK(yuuka_graph_create(plan, ctx.stream, dyn, 1, &g) == YUUKA_OK);
    g->device_index = 99;
    CHECK(yuuka_graph_replay(g, ctx.stream, ctx.event) == YUUKA_ERR_INVALID_ARGUMENT);
    g->device_index = ctx.stream->device_index;
    ctx.event->device_index = 99;
    CHECK(yuuka_graph_replay(g, ctx.stream, ctx.event) == YUUKA_ERR_INVALID_ARGUMENT);
    ctx.event->device_index = 0;
    CHECK(yuuka_graph_replay(g, ctx.stream, ctx.event) == YUUKA_OK);
    CHECK(yuuka_event_wait(ctx.event) == YUUKA_OK);
    CHECK(yuuka_graph_destroy(g) == YUUKA_OK);
    CHECK(yuuka_plan_destroy(plan) == YUUKA_OK);
    CHECK(yuuka_event_destroy(ev) == YUUKA_OK);

    // F16 BLAS GEMM executes on its per-stream handle and is explicitly
    // excluded from graph capture with YUUKA_ERR_UNSUPPORTED.
    yuuka_buffer * w = upload(ctx, nullptr, 64 * 64 * 2);
    yuuka_buffer * x16 = upload(ctx, nullptr, 32 * 64 * 2);
    yuuka_buffer * out = upload(ctx, nullptr, 32 * 64 * 4);
    yuuka_buffer * out16 = upload(ctx, nullptr, 32 * 64 * 2);
    CHECK(w && x16 && out && out16);
    yuuka_plan * bp = nullptr;
    CHECK(yuuka_plan_create(ctx.device, &bp) == YUUKA_OK);
    yuuka_op gemm{};
    gemm.code = YUUKA_OP_GEMM;
    gemm.buf[0] = w;
    gemm.buf[1] = x16;
    gemm.buf[2] = out;
    gemm.buf[3] = out16;
    gemm.n[0] = 64;
    gemm.n[1] = 64;
    gemm.n[2] = 32;
    gemm.u[0] = YUUKA_DTYPE_F16;
    gemm.u[1] = YUUKA_GEMM_PATH_BLAS;
    CHECK(yuuka_plan_add(bp, &gemm) == YUUKA_OK);
    CHECK(yuuka_plan_execute(bp, ctx.stream, 0, 0, 1, ctx.event) == YUUKA_OK);
    CHECK(yuuka_event_wait(ctx.event) == YUUKA_OK);
    yuuka_graph * bg = nullptr;
    const yuuka_status cst = yuuka_graph_create(bp, ctx.stream, dyn, 1, &bg);
    if (cst != YUUKA_ERR_UNSUPPORTED) {
        std::fprintf(stderr, "F16 BLAS graph capture status = %d, want UNSUPPORTED (%s)\n",
                     int(cst), yuuka_last_error());
    }
    CHECK(cst == YUUKA_ERR_UNSUPPORTED);
    CHECK(bg == nullptr);
    CHECK(yuuka_plan_destroy(bp) == YUUKA_OK);
    yuuka_buffer_free(out16);
    yuuka_buffer_free(out);
    yuuka_buffer_free(x16);
    yuuka_buffer_free(w);

    yuuka_buffer_free(dyn);
    yuuka_buffer_free(dst);
    yuuka_buffer_free(src);
    return 0;
}

} // namespace

int main() {
    context ctx{};
    if (const int status = setup(ctx); status != 0) {
        return status;
    }
    int rc = test_struct_layout_smoke();
    if (rc == 0) rc = test_error_paths(ctx);
    if (rc == 0) rc = test_buffer_retain(ctx);
    if (rc == 0) rc = test_graph_released_buffers(ctx);
    if (rc == 0) rc = test_abi52_destructors(ctx);
    if (rc == 0) rc = test_parallel_runtime_error_closure(ctx);
    if (rc == 0) rc = test_graph_capture_error_cleanup(ctx);
    if (rc == 0) rc = test_dynamic_set_stream_order(ctx);
    if (rc == 0) rc = test_device_index_and_blas_capture(ctx);
    teardown(ctx);
    if (rc == 0) {
        std::printf("plan lifetime and error paths: pass\n");
    }
    return rc;
}
