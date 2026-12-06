// Tests the row-wise argmax op against a serial ascending scan. The reference
// uses the same lowest-index rule as the Go host argmax: replace only on a
// strictly greater value, so a tie keeps the first index and a NaN never
// replaces a finite best.

#include "yuuka_hip.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

#define CHECK_STATUS(call)                                                               \
    do {                                                                                 \
        const yuuka_status st__ = (call);                                                \
        if (st__ != YUUKA_OK) {                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s -> %d (%s)\n", __FILE__, __LINE__,      \
                         #call, int(st__), yuuka_last_error());                          \
            return 1;                                                                    \
        }                                                                                \
    } while (0)

int32_t ReferenceArgmax(const std::vector<float> & row) {
    int best = 0;
    for (size_t i = 1; i < row.size(); ++i) {
        if (row[i] > row[best]) {
            best = static_cast<int>(i);
        }
    }
    return static_cast<int32_t>(best);
}

bool RunCase(yuuka_device * device, yuuka_stream * stream, yuuka_event * event,
             const std::vector<float> & logits, int rows, int vocab) {
    std::vector<int32_t> want_tokens(rows);
    std::vector<float> want_values(rows);
    for (int r = 0; r < rows; ++r) {
        const std::vector<float> row(logits.begin() + size_t(r) * vocab,
                                     logits.begin() + size_t(r + 1) * vocab);
        want_tokens[r] = ReferenceArgmax(row);
        want_values[r] = row[want_tokens[r]];
    }

    yuuka_buffer * logits_buf = nullptr;
    yuuka_buffer * token_buf = nullptr;
    yuuka_buffer * value_buf = nullptr;
    yuuka_plan * plan = nullptr;
    CHECK_STATUS(yuuka_buffer_alloc(device, logits.size() * sizeof(float), &logits_buf));
    CHECK_STATUS(yuuka_buffer_alloc(device, size_t(rows) * sizeof(int32_t), &token_buf));
    CHECK_STATUS(yuuka_buffer_alloc(device, size_t(rows) * sizeof(float), &value_buf));
    CHECK_STATUS(yuuka_memcpy_h2d(logits_buf, logits.data(), logits.size() * sizeof(float)));
    CHECK_STATUS(yuuka_plan_create(device, &plan));

    yuuka_op op{};
    op.code = YUUKA_OP_ARGMAX;
    op.buf[0] = logits_buf;
    op.buf[1] = token_buf;
    op.buf[2] = value_buf;
    op.n[0] = uint64_t(rows);
    op.n[1] = uint64_t(vocab);
    CHECK_STATUS(yuuka_plan_add(plan, &op));
    CHECK_STATUS(yuuka_plan_execute(plan, stream, 0, 0, 1, event));
    CHECK_STATUS(yuuka_event_wait(event));

    std::vector<int32_t> got_tokens(rows);
    std::vector<float> got_values(rows);
    CHECK_STATUS(yuuka_memcpy_d2h(got_tokens.data(), token_buf, got_tokens.size() * sizeof(int32_t)));
    CHECK_STATUS(yuuka_memcpy_d2h(got_values.data(), value_buf, got_values.size() * sizeof(float)));

    bool ok = true;
    for (int r = 0; r < rows; ++r) {
        if (got_tokens[r] != want_tokens[r]) {
            std::fprintf(stderr, "row %d token %d, want %d\n", r, got_tokens[r], want_tokens[r]);
            ok = false;
        }
        if (std::isnan(want_values[r])) {
            if (!std::isnan(got_values[r])) {
                std::fprintf(stderr, "row %d value %g, want NaN\n", r, got_values[r]);
                ok = false;
            }
        } else if (got_values[r] != want_values[r]) {
            std::fprintf(stderr, "row %d value %g, want %g\n", r, got_values[r], want_values[r]);
            ok = false;
        }
    }

    // A plan with a zero-offset int32 token buffer exercises the 32-bit path.
    yuuka_plan_destroy(plan);
    yuuka_buffer_free(logits_buf);
    yuuka_buffer_free(token_buf);
    yuuka_buffer_free(value_buf);
    return ok;
}

} // namespace

int main() {
    yuuka_device * device = nullptr;
    if (yuuka_device_open(0, &device) != YUUKA_OK) {
        std::fprintf(stderr, "SKIP: no HIP device: %s\n", yuuka_last_error());
        return 77;
    }
    yuuka_stream * stream = nullptr;
    yuuka_event * event = nullptr;
    CHECK_STATUS(yuuka_stream_create(device, &stream));
    CHECK_STATUS(yuuka_event_create(device, &event));

    bool ok = true;
    std::mt19937 rng(7);

    // 1. Regular rows with a non-multiple-of-256 vocabulary.
    {
        const int rows = 3, vocab = 1000;
        std::vector<float> logits(size_t(rows) * vocab);
        std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
        for (auto & value : logits) value = dist(rng);
        logits[2 * vocab + 613] = 100.0f;
        ok = RunCase(device, stream, event, logits, rows, vocab) && ok;
    }

    // 2. Ties keep the lowest index.
    {
        const int rows = 2, vocab = 777;
        std::vector<float> logits(size_t(rows) * vocab, 0.25f);
        logits[vocab + 5] = 0.25f;
        ok = RunCase(device, stream, event, logits, rows, vocab) && ok;
    }

    // 3. A NaN at the first index wins; a later NaN never replaces a finite best.
    {
        const int rows = 2, vocab = 4096;
        std::vector<float> logits(size_t(rows) * vocab, 0.0f);
        logits[0] = std::numeric_limits<float>::quiet_NaN();
        logits[vocab + 3] = std::numeric_limits<float>::quiet_NaN();
        logits[vocab + 7] = 3.0f;
        ok = RunCase(device, stream, event, logits, rows, vocab) && ok;
    }

    // 4. A large vocabulary exercises the multi-warp block reduction.
    {
        const int rows = 4, vocab = 151936;
        std::vector<float> logits(size_t(rows) * vocab);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto & value : logits) value = dist(rng);
        logits[2 * vocab + 150001] = 9.0f;
        logits[3 * vocab + 255] = 9.0f;
        ok = RunCase(device, stream, event, logits, rows, vocab) && ok;
    }

    yuuka_event_destroy(event);
    yuuka_stream_destroy(stream);
    yuuka_device_close(device);
    return ok ? 0 : 1;
}
