// Native lifetime and error-path checks for the C ABI: error message
// robustness, buffer retain/release semantics, and graph lifetime checks.
#include "yuuka_hip.h"
#include "test_harness.h"

#include <hip/hip_runtime.h>

#include <cstring>

namespace {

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

} // namespace

int main() {
    context ctx{};
    if (const int status = setup(ctx); status != 0) {
        return status;
    }
    int rc = test_error_paths(ctx);
    if (rc == 0) rc = test_buffer_retain(ctx);
    if (rc == 0) rc = test_graph_released_buffers(ctx);
    if (rc == 0) rc = test_abi52_destructors(ctx);
    teardown(ctx);
    if (rc == 0) {
        std::printf("plan lifetime and error paths: pass\n");
    }
    return rc;
}
