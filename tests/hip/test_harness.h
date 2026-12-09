#pragma once

/* Shared harness for the native ABI tests and benchmarks.
 *
 * The raw plan-ABI tests each used to carry their own copy of the context
 * struct, the device open/close pair, the buffer upload helper and the two
 * failure macros. They are identical in every file, so they live here. The
 * helpers are inline so a target that compiles more than one translation unit
 * still links.
 *
 * `check_status` is the raw-ABI form used by the plan tests and the sweeps.
 * It returns false on failure and leaves the message to `yuuka_last_error`.
 * The throwing `check` in operator_fixture.h is a different helper for the
 * operator tests that use `yuuka_test::Fixture`.
 */

#include "host_ref.h"

#include <cstdint>
#include <cstdio>
#include <vector>

#define CHECK(condition)                                                                 \
    do {                                                                                 \
        if (!(condition)) {                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition);    \
            return 1;                                                                    \
        }                                                                                \
    } while (0)

#define CHECK_STATUS(call)                                                               \
    do {                                                                                 \
        const yuuka_status st__ = (call);                                                \
        if (st__ != YUUKA_OK) {                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s -> %d (%s)\n", __FILE__, __LINE__,      \
                         #call, int(st__), yuuka_last_error());                          \
            return 1;                                                                    \
        }                                                                                \
    } while (0)

struct context {
    yuuka_device * device = nullptr;
    yuuka_stream * stream = nullptr;
    yuuka_event * event = nullptr;
};

// setup opens device 0 and creates the stream and the completion event. It
// returns 77 (the CTest skip code) when no HIP device is available.
inline int setup(context & ctx) {
    if (yuuka_device_open(0, &ctx.device) != YUUKA_OK) {
        return 77;
    }
    CHECK_STATUS(yuuka_stream_create(ctx.device, &ctx.stream));
    CHECK_STATUS(yuuka_event_create(ctx.device, &ctx.event));
    return 0;
}

inline void teardown(context & ctx) {
    if (ctx.event != nullptr) yuuka_event_destroy(ctx.event);
    if (ctx.stream != nullptr) yuuka_stream_destroy(ctx.stream);
    if (ctx.device != nullptr) yuuka_device_close(ctx.device);
}

// upload allocates a device buffer and, when data is non-null, fills it. A
// failure returns null and the caller's CHECK reports it.
inline yuuka_buffer * upload(context & ctx, const void * data, uint64_t bytes) {
    yuuka_buffer * buffer = nullptr;
    if (yuuka_buffer_alloc(ctx.device, bytes, &buffer) != YUUKA_OK) {
        return nullptr;
    }
    if (data != nullptr && yuuka_memcpy_h2d(buffer, data, bytes) != YUUKA_OK) {
        yuuka_buffer_free(buffer);
        return nullptr;
    }
    return buffer;
}

inline bool check_status(yuuka_status status, const char * what) {
    if (status == YUUKA_OK) return true;
    std::fprintf(stderr, "%s: %s\n", what, yuuka_last_error());
    return false;
}

// add_op appends one operation and clears the record so the caller can reuse
// it for the next append.
inline yuuka_status add_op(yuuka_plan * plan, yuuka_op & op) {
    const yuuka_status status = yuuka_plan_add(plan, &op);
    op = yuuka_op{};
    return status;
}

// dequant_f16_matrix runs yuuka_dequant_f16 over one packed matrix and returns
// the decoded values as FP32. An empty result means the call failed.
inline std::vector<float> dequant_f16_matrix(context & ctx, const std::vector<uint8_t> & packed,
                                             uint64_t n_in, uint64_t n_out, uint32_t dtype) {
    const uint64_t elements = n_in * n_out;
    std::vector<float> out;
    yuuka_buffer * src = upload(ctx, packed.data(), packed.size());
    yuuka_buffer * dst = upload(ctx, nullptr, elements * 2);
    if (src == nullptr || dst == nullptr) {
        if (src != nullptr) yuuka_buffer_free(src);
        if (dst != nullptr) yuuka_buffer_free(dst);
        return out;
    }
    yuuka_status status =
        yuuka_dequant_f16(ctx.stream, dst, src, n_in, n_out, dtype, ctx.event);
    if (status == YUUKA_OK) {
        status = yuuka_event_wait(ctx.event);
    }
    if (status == YUUKA_OK) {
        std::vector<uint16_t> halves(elements);
        status = yuuka_memcpy_d2h(halves.data(), dst, elements * 2);
        if (status == YUUKA_OK) {
            out.resize(elements);
            for (uint64_t i = 0; i < elements; ++i) {
                out[i] = yuuka_ref::half_to_float(halves[i]);
            }
        }
    }
    if (status != YUUKA_OK) {
        std::fprintf(stderr, "dequant dtype %u failed: %s\n", dtype, yuuka_last_error());
        out.clear();
    }
    yuuka_buffer_free(src);
    yuuka_buffer_free(dst);
    return out;
}
