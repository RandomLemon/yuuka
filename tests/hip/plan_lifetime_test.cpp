// Native lifetime and error-path checks for the C ABI: error message
// robustness, handle acquisition/destroy safety, and stream device guards.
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
    CHECK(buf == nullptr);
    CHECK(std::strlen(yuuka_last_error()) > 0);

    yuuka_plan * plan = nullptr;
    CHECK(yuuka_plan_create(ctx.device, &plan) == YUUKA_OK);
    CHECK(yuuka_plan_add(nullptr, nullptr) == YUUKA_ERR_INVALID_ARGUMENT);
    CHECK(std::strlen(yuuka_last_error()) > 0);
    CHECK(yuuka_plan_add(plan, nullptr) == YUUKA_ERR_INVALID_ARGUMENT);
    CHECK(std::strlen(yuuka_last_error()) > 0);

    // Creation/destruction and allocation must not leave the thread's current
    // device switched away from what the caller selected.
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

} // namespace

int main() {
    context ctx{};
    if (const int status = setup(ctx); status != 0) {
        return status;
    }
    const int rc = test_error_paths(ctx);
    teardown(ctx);
    if (rc == 0) {
        std::printf("plan lifetime and error paths: pass\n");
    }
    return rc;
}
