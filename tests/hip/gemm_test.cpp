#include "yuuka_hip.h"
#include "test_harness.h"
#include "host_ref.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace yuuka_ref;

bool run_case(yuuka_device * device, yuuka_stream * stream, yuuka_event * event,
              uint32_t dtype, const char * name, int64_t n_in, int64_t n_out,
              int64_t batch, std::mt19937 & rng) {
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> x(size_t(n_in * batch));
    std::vector<float> w(size_t(n_in * n_out));
    for (float & value : x) value = dist(rng);
    for (float & value : w) value = dist(rng);

    std::vector<uint8_t> packed;
    const uint8_t * weight_data = reinterpret_cast<const uint8_t *>(w.data());
    uint64_t weight_bytes = uint64_t(w.size() * sizeof(float));
    if (dtype == YUUKA_DTYPE_F16) {
        packed.resize(w.size() * 2);
        for (size_t i = 0; i < w.size(); ++i) {
            const uint16_t h = float_to_half(w[i]);
            packed[i * 2] = uint8_t(h & 0xff);
            packed[i * 2 + 1] = uint8_t(h >> 8);
        }
        weight_data = packed.data();
        weight_bytes = packed.size();
    }

    yuuka_buffer * wbuf = nullptr;
    yuuka_buffer * xbuf = nullptr;
    yuuka_buffer * obuf = nullptr;
    bool ok = check_status(yuuka_buffer_alloc(device, weight_bytes, &wbuf), "alloc weights") &&
              check_status(yuuka_buffer_alloc(device, x.size() * 4, &xbuf), "alloc x") &&
              check_status(yuuka_buffer_alloc(device, size_t(n_out * batch) * 4, &obuf), "alloc out") &&
              check_status(yuuka_memcpy_h2d(wbuf, weight_data, weight_bytes), "h2d weights") &&
              check_status(yuuka_memcpy_h2d(xbuf, x.data(), x.size() * 4), "h2d x");
    if (ok) {
        ok = check_status(yuuka_gemm(stream, obuf, xbuf, wbuf, n_in, n_out, batch, dtype, event),
                   "gemm") &&
             check_status(yuuka_event_wait(event), "event wait");
    }
    std::vector<float> got(size_t(n_out * batch));
    ok = ok && check_status(yuuka_memcpy_d2h(got.data(), obuf, got.size() * 4), "d2h");
    if (ok) {
        for (int64_t row = 0; row < batch; ++row) {
            for (int64_t col = 0; col < n_out; ++col) {
                float expected = 0.0f;
                for (int64_t i = 0; i < n_in; ++i) {
                    float weight = w[size_t(col * n_in + i)];
                    if (dtype == YUUKA_DTYPE_F16) {
                        weight = half_to_float(uint16_t(packed[size_t(col * n_in + i) * 2] |
                                                        (packed[size_t(col * n_in + i) * 2 + 1] << 8)));
                    }
                    expected += x[size_t(row * n_in + i)] * weight;
                }
                const float value = got[size_t(row * n_out + col)];
                if (std::fabs(value - expected) > 2e-3f * (1.0f + std::fabs(expected))) {
                    std::fprintf(stderr, "%s [%lld,%lld]: got %.6f expected %.6f\n",
                                 name, static_cast<long long>(row),
                                 static_cast<long long>(col), value, expected);
                    ok = false;
                    break;
                }
            }
            if (!ok) break;
        }
    }
    std::printf("%s: %s\n", name, ok ? "ok" : "FAILED");
    yuuka_buffer_free(obuf);
    yuuka_buffer_free(xbuf);
    yuuka_buffer_free(wbuf);
    return ok;
}

// run_router_case compares the measured 2048x256 router tile with the scalar
// kernel. The tile serves every whole 64-row block up to 4096 rows, so the
// scalar call uses 4097 rows; its leading rows read the same x and w values.
// The compared matrix must match byte for byte, which also preserves every
// top-k decision, and the weight columns include exact and one-ulp ties.
bool run_router_case(yuuka_device * device, yuuka_stream * stream,
                     yuuka_event * event, int64_t rows,
                     uint32_t flags = 0) {
    constexpr int64_t n_in = 2048, n_out = 256;
    constexpr int64_t control_rows = 4097;
    std::mt19937 rng(9876);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> x(size_t(n_in * control_rows));
    std::vector<float> w(size_t(n_in * n_out));
    for (float & value : x) value = dist(rng);
    for (float & value : w) value = dist(rng);
    // Equal expert columns keep every row's top-k set sensitive to which of
    // the tied channels a kernel visits first; the one-ulp neighbours put a
    // near tie immediately below them.
    for (int64_t column : {1, 3, 5, 7}) {
        std::memcpy(&w[size_t(column * n_in)], &w[0], size_t(n_in) * sizeof(float));
    }
    for (int64_t column : {2, 4}) {
        for (int64_t i = 0; i < n_in; ++i) {
            w[size_t(column * n_in + i)] = std::nextafter(w[size_t(i)], INFINITY);
        }
    }
    yuuka_buffer * wbuf = nullptr;
    yuuka_buffer * xbuf = nullptr;
    yuuka_buffer * obuf = nullptr;
    yuuka_buffer * ocbuf = nullptr;
    bool ok = check_status(yuuka_buffer_alloc(device, w.size() * 4, &wbuf), "alloc router w") &&
              check_status(yuuka_buffer_alloc(device, x.size() * 4, &xbuf), "alloc router x") &&
              check_status(yuuka_buffer_alloc(device, size_t(n_out * rows) * 4, &obuf),
                    "alloc router out") &&
              check_status(yuuka_buffer_alloc(device, size_t(n_out * control_rows) * 4, &ocbuf),
                    "alloc router control out") &&
              check_status(yuuka_memcpy_h2d(wbuf, w.data(), w.size() * 4), "h2d router w") &&
              check_status(yuuka_memcpy_h2d(xbuf, x.data(), x.size() * 4), "h2d router x");
    if (ok && flags == 0) {
        ok = check_status(yuuka_gemm(stream, obuf, xbuf, wbuf, n_in, n_out, rows,
                              YUUKA_DTYPE_F32, event), "router tiled gemm") &&
             check_status(yuuka_event_wait(event), "router tiled wait") &&
             check_status(yuuka_gemm(stream, ocbuf, xbuf, wbuf, n_in, n_out, control_rows,
                              YUUKA_DTYPE_F32, event), "router scalar gemm") &&
             check_status(yuuka_event_wait(event), "router scalar wait");
    } else if (ok) {
        yuuka_plan * plan = nullptr;
        yuuka_op op{};
        op.code = YUUKA_OP_GEMM;
        op.buf[0] = wbuf;
        op.buf[1] = xbuf;
        op.buf[2] = obuf;
        op.n[0] = n_in;
        op.n[1] = n_out;
        op.n[2] = rows;
        op.u[0] = YUUKA_DTYPE_F32;
        op.u[1] = YUUKA_GEMM_PATH_F32;
        op.flags = flags;
        // The legacy flag keeps the 64x64 tile, so the plan names that form
        // with the measured grid order for the row count.
        op.u[2] = rows <= 512 ? YUUKA_F32_SCHEDULE_TILE64_ROW_FIRST
                              : YUUKA_F32_SCHEDULE_TILE64_COLUMN_FIRST;
        ok = check_status(yuuka_plan_create(device, &plan), "create router plan") &&
             check_status(yuuka_plan_add(plan, &op), "add router plan") &&
             check_status(yuuka_plan_execute(plan, stream, 0, 0, 1, event),
                          "execute router plan") &&
             check_status(yuuka_event_wait(event), "router plan wait") &&
             check_status(yuuka_gemm(stream, ocbuf, xbuf, wbuf, n_in, n_out, control_rows,
                              YUUKA_DTYPE_F32, event), "router scalar gemm") &&
             check_status(yuuka_event_wait(event), "router scalar wait");
        if (plan != nullptr) yuuka_plan_destroy(plan);
    }
    std::vector<float> got(size_t(n_out * rows));
    std::vector<float> control(size_t(n_out * control_rows));
    ok = ok && check_status(yuuka_memcpy_d2h(got.data(), obuf, got.size() * 4), "d2h router") &&
         check_status(yuuka_memcpy_d2h(control.data(), ocbuf, control.size() * 4),
               "d2h router control");
    if (ok) {
        const size_t bytes = got.size() * sizeof(float);
        if (std::memcmp(got.data(), control.data(), bytes) != 0) {
            size_t first = 0;
            while (first < got.size() && got[first] == control[first]) ++first;
            std::fprintf(stderr,
                         "router tile differs from scalar at row %zu col %zu: %.9g vs %.9g\n",
                         first / size_t(n_out), first % size_t(n_out), got[first],
                         control[first]);
            ok = false;
        }
        for (size_t i = 0; ok && i < got.size(); ++i) {
            ok = std::isfinite(got[i]);
        }
        // Compare the selected expert sets as a second, independent statement
        // of the same requirement: a byte difference would almost always move
        // one of these sets before it moved the largest logit.
        std::vector<std::pair<float, int>> selected, selected_control;
        for (int64_t row = 0; ok && row < rows; ++row) {
            selected.clear();
            selected_control.clear();
            for (int64_t col = 0; col < n_out; ++col) {
                selected.emplace_back(got[size_t(row * n_out + col)], int(col));
                selected_control.emplace_back(
                    control[size_t(row * n_out + col)], int(col));
            }
            const auto by_value = [](const std::pair<float, int> & a,
                                     const std::pair<float, int> & b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            };
            std::partial_sort(selected.begin(), selected.begin() + 8,
                              selected.end(), by_value);
            std::partial_sort(selected_control.begin(),
                              selected_control.begin() + 8,
                              selected_control.end(), by_value);
            for (int i = 0; i < 8; ++i) {
                if (selected[size_t(i)] != selected_control[size_t(i)]) {
                    std::fprintf(stderr, "router top-8 differs at row %lld slot %d\n",
                                 static_cast<long long>(row), i);
                    ok = false;
                    break;
                }
            }
        }
    }
    std::printf("router F32 2048->256 M=%lld%s tile vs scalar: %s\n",
                static_cast<long long>(rows),
                flags == YUUKA_OP_FLAG_F32_ROUTER_LEGACY ? " legacy" : "",
                ok ? "ok" : "FAILED");
    yuuka_buffer_free(ocbuf);
    yuuka_buffer_free(obuf);
    yuuka_buffer_free(xbuf);
    yuuka_buffer_free(wbuf);
    return ok;
}

enum class Bf16Route { Direct, Auto, AutoShifted };

uint16_t pack_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return uint16_t(bits >> 16);
}

std::vector<int> top10(const float * scores, int count) {
    std::vector<int> ids(size_t(count), 0);
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin() + 10, ids.end(),
                      [scores](int a, int b) {
                          return scores[a] != scores[b] ? scores[a] > scores[b] : a < b;
                      });
    ids.resize(10);
    return ids;
}

bool run_bf16_case(yuuka_device * device, yuuka_stream * stream, yuuka_event * event,
                   int64_t n_in, int64_t n_out, int64_t batch, Bf16Route route,
                   bool ties = false) {
    const size_t offset = route == Bf16Route::AutoShifted ? 1 : 0;
    std::mt19937 rng(9142);
    std::uniform_real_distribution<float> random(-0.5f, 0.5f);
    std::vector<float> x(size_t(n_in * batch) + offset);
    std::vector<uint16_t> w(size_t(n_in * n_out));
    for (size_t i = offset; i < x.size(); ++i) x[i] = random(rng);
    for (auto & weight : w) weight = pack_bf16(random(rng) * (ties ? 0.0002f : 0.25f));
    if (ties) {
        for (int64_t row = 0; row < batch; ++row) x[offset + size_t(row * n_in)] = 0.43761f;
        // Eleven dominant columns put exact ties across the top-10 cutoff.
        // Two of the eleven lead the tie by one BF16 ulp in the first weight.
        for (int col = 0; col < 11; ++col) {
            auto * weights = w.data() + col * n_in;
            std::fill_n(weights, n_in, pack_bf16(0.000003f));
            weights[0] = col == 2 || col == 4 ? 0x3f41 : 0x3f40;
        }
    }

    yuuka_buffer * wbuf = nullptr;
    yuuka_buffer * xbuf = nullptr;
    yuuka_buffer * obuf = nullptr;
    yuuka_plan * plan = nullptr;
    std::vector<float> got(size_t(n_out * batch));
    // AUTO also accepts BF16 weights at an odd byte offset.
    std::vector<uint8_t> packed(w.size() * sizeof(uint16_t) + offset);
    std::memcpy(packed.data() + offset, w.data(), w.size() * sizeof(uint16_t));
    bool ok = check_status(yuuka_buffer_alloc(device, packed.size(), &wbuf), "alloc BF16 w") &&
              check_status(yuuka_buffer_alloc(device, x.size() * 4, &xbuf), "alloc BF16 x") &&
              check_status(yuuka_buffer_alloc(device, got.size() * 4, &obuf), "alloc BF16 out") &&
              check_status(yuuka_memcpy_h2d(wbuf, packed.data(), packed.size()), "upload BF16 w") &&
              check_status(yuuka_memcpy_h2d(xbuf, x.data(), x.size() * 4), "upload BF16 x");
    if (ok && route == Bf16Route::Direct) {
        ok = check_status(yuuka_gemm(stream, obuf, xbuf, wbuf, n_in, n_out, batch,
                              YUUKA_DTYPE_BF16, event), "direct BF16 GEMM");
    } else if (ok) {
        yuuka_op op{};
        op.code = YUUKA_OP_GEMM;
        op.buf[0] = wbuf;
        op.buf[1] = xbuf;
        op.buf[2] = obuf;
        op.off[0] = offset;
        op.off[1] = offset * 4;
        op.n[0] = n_in;
        op.n[1] = n_out;
        op.n[2] = batch;
        op.u[0] = YUUKA_DTYPE_BF16;
        op.u[1] = YUUKA_GEMM_PATH_BF16;
        ok = check_status(yuuka_plan_create(device, &plan), "create BF16 plan") &&
             check_status(yuuka_plan_add(plan, &op), "add BF16 GEMM") &&
             check_status(yuuka_plan_execute(plan, stream, 0, 0, 1, event), "execute BF16 plan");
    }
    ok = ok && check_status(yuuka_event_wait(event), "BF16 wait") &&
         check_status(yuuka_memcpy_d2h(got.data(), obuf, got.size() * 4), "download BF16 out");

    std::vector<float> expected(size_t(n_out), 0.0f);
    float max_abs = 0.0f;
    for (int64_t row = 0; ok && row < batch; ++row) {
        const float * input = x.data() + offset + row * n_in;
        const float * actual = got.data() + row * n_out;
        for (int64_t col = 0; col < n_out; ++col) {
            const uint16_t * weights = w.data() + col * n_in;
            float sum = 0.0f;
            for (int64_t k = 0; k < n_in; ++k) {
                sum = std::fma(input[k], unpack_bf16(weights[k]), sum);
            }
            expected[size_t(col)] = sum;
            const float error = std::fabs(actual[col] - sum);
            const float tolerance = n_out < 64 && n_out != 48
                ? 1e-4f * (1.0f + std::fabs(sum)) : 1e-5f;
            if (!(error <= tolerance)) {
                std::fprintf(stderr, "BF16 row %lld col %lld: got %.9g expected %.9g\n",
                             static_cast<long long>(row), static_cast<long long>(col),
                             actual[col], sum);
                ok = false;
                break;
            }
            max_abs = std::max(max_abs, error);
        }
        if (ok && ties) {
            const std::vector<int> tie_order{2, 4, 0, 1, 3, 5, 6, 7, 8, 9};
            if (top10(expected.data(), int(n_out)) != tie_order ||
                top10(actual, int(n_out)) != tie_order) {
                std::fprintf(stderr, "BF16 top-10 mismatch at row %lld\n",
                             static_cast<long long>(row));
                ok = false;
            }
        }
    }
    const char * name = route == Bf16Route::Direct ? "direct" :
                        route == Bf16Route::Auto ? "AUTO" : "AUTO shifted";
    std::printf("BF16 %s %lldx%lld M=%lld%s max abs %.9g: %s\n", name,
                static_cast<long long>(n_in), static_cast<long long>(n_out),
                static_cast<long long>(batch), ties ? " ties" : "", max_abs,
                ok ? "ok" : "FAILED");
    yuuka_plan_destroy(plan);
    yuuka_buffer_free(obuf);
    yuuka_buffer_free(xbuf);
    yuuka_buffer_free(wbuf);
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
    if (!check_status(yuuka_stream_create(device, &stream), "stream") ||
        !check_status(yuuka_event_create(device, &event), "event")) {
        return 1;
    }
    std::mt19937 rng(1234);
    bool ok = run_case(device, stream, event, YUUKA_DTYPE_F32, "F32", 37, 19, 7, rng) &&
              run_case(device, stream, event, YUUKA_DTYPE_F16, "F16", 37, 19, 7, rng) &&
              run_case(device, stream, event, YUUKA_DTYPE_F32, "F32 batch1", 512, 17, 1, rng) &&
              run_router_case(device, stream, event, 512) &&
              run_router_case(device, stream, event, 1024) &&
              run_router_case(device, stream, event, 2048) &&
              run_router_case(device, stream, event, 65) &&
              run_router_case(device, stream, event, 255) &&
              run_router_case(device, stream, event, 256) &&
              run_router_case(device, stream, event, 1000) &&
              run_router_case(device, stream, event, 1055) &&
              run_router_case(device, stream, event, 2047) &&
              run_router_case(device, stream, event, 512, YUUKA_OP_FLAG_F32_ROUTER_LEGACY) &&
              run_router_case(device, stream, event, 2048, YUUKA_OP_FLAG_F32_ROUTER_LEGACY) &&
              run_router_case(device, stream, event, 1055, YUUKA_OP_FLAG_F32_ROUTER_LEGACY) &&
              run_router_case(device, stream, event, 65, YUUKA_OP_FLAG_F32_ROUTER_LEGACY) &&
              run_bf16_case(device, stream, event, 2560, 512, 512, Bf16Route::Direct) &&
              run_bf16_case(device, stream, event, 2560, 512, 128, Bf16Route::Direct, true) &&
              run_bf16_case(device, stream, event, 2560, 512, 79, Bf16Route::Direct) &&
              run_bf16_case(device, stream, event, 2560, 512, 17, Bf16Route::Direct) &&
              run_bf16_case(device, stream, event, 70, 70, 65, Bf16Route::Direct) &&
              run_bf16_case(device, stream, event, 2560, 512, 64, Bf16Route::Auto) &&
              run_bf16_case(device, stream, event, 2560, 512, 64, Bf16Route::AutoShifted) &&
              run_bf16_case(device, stream, event, 10240, 4, 512, Bf16Route::Auto) &&
              run_bf16_case(device, stream, event, 2560, 32, 512, Bf16Route::Auto) &&
              run_bf16_case(device, stream, event, 2560, 48, 73, Bf16Route::Auto) &&
              run_bf16_case(device, stream, event, 2560, 48, 128, Bf16Route::Auto) &&
              run_bf16_case(device, stream, event, 2560, 48, 347, Bf16Route::Auto) &&
              run_bf16_case(device, stream, event, 2560, 48, 512, Bf16Route::Auto) &&
              run_bf16_case(device, stream, event, 2560, 4, 79, Bf16Route::Auto) &&
              run_bf16_case(device, stream, event, 128, 31, 65, Bf16Route::Auto);

    yuuka_buffer * dummy = nullptr;
    if (ok && check_status(yuuka_buffer_alloc(device, 4, &dummy), "alloc dummy")) {
        if (yuuka_gemm(stream, dummy, dummy, dummy, 256, 1, 1, YUUKA_DTYPE_Q4_K, nullptr) !=
            YUUKA_ERR_UNSUPPORTED) {
            std::fprintf(stderr, "quantized GEMM was not rejected\n");
            ok = false;
        }
        yuuka_buffer_free(dummy);
    }
    yuuka_event_destroy(event);
    yuuka_stream_destroy(stream);
    yuuka_device_close(device);
    return ok ? 0 : 1;
}
