// prefill_sweep compares prefill matrix implementations on gfx1151:
// per-row GEMV, batched GEMV, custom rocWMMA GEMM, the rocBLAS route, and the
// dequant-plus-rocBLAS route for K-quant weights. Use --direct-mmq to
// isolate MMQ at the legacy model shapes, or --qwen4-direct-mmq to screen
// Qwen4 dense K-quant projections with the linked library's dispatch.

#include "yuuka_hip.h"
#include "test_harness.h"
#include "host_ref.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace yuuka_ref;

using Clock = std::chrono::steady_clock;

constexpr int64_t sub128_rows[] = {1, 2, 4, 8, 16, 18, 32, 48, 64, 88, 96, 127};
constexpr struct {
    yuuka_dtype dtype;
    int64_t n_in;
    int64_t n_out;
} model_shapes[] = {
    {YUUKA_DTYPE_Q4_K, 2560, 1024}, {YUUKA_DTYPE_Q4_K, 2560, 4096},
    {YUUKA_DTYPE_Q4_K, 2560, 8192}, {YUUKA_DTYPE_Q4_K, 2560, 9216},
    {YUUKA_DTYPE_Q4_K, 4096, 2560}, {YUUKA_DTYPE_Q4_K, 9216, 2560},
    {YUUKA_DTYPE_Q5_K, 2560, 8192}, {YUUKA_DTYPE_Q5_K, 4096, 2560},
    {YUUKA_DTYPE_Q6_K, 9216, 2560}, {YUUKA_DTYPE_Q6_K, 2560, 1024},
};

struct Buffer {
    yuuka_buffer * buf = nullptr;
    uint64_t bytes = 0;
};

bool alloc(yuuka_device * device, Buffer & b, uint64_t bytes) {
    b.bytes = bytes;
    return check_status(yuuka_buffer_alloc(device, bytes, &b.buf), "alloc");
}

void release(Buffer & b) {
    if (b.buf != nullptr) {
        yuuka_buffer_free(b.buf);
        b.buf = nullptr;
    }
}

const char * dtype_name(yuuka_dtype dtype) {
    switch (dtype) {
        case YUUKA_DTYPE_F32: return "F32";
        case YUUKA_DTYPE_F16: return "F16";
        case YUUKA_DTYPE_BF16: return "BF16";
        case YUUKA_DTYPE_Q8_0: return "Q8_0";
        case YUUKA_DTYPE_Q4_K: return "Q4_K";
        case YUUKA_DTYPE_Q5_K: return "Q5_K";
        case YUUKA_DTYPE_Q6_K: return "Q6_K";
        case YUUKA_DTYPE_IQ4_NL: return "IQ4_NL";
        case YUUKA_DTYPE_IQ4_XS: return "IQ4_XS";
        default: return "?";
    }
}

double elapsed_ms(Clock::time_point start, Clock::time_point stop) {
    return std::chrono::duration<double, std::milli>(stop - start).count();
}

struct Result {
    const char * name;
    double ms;
    bool ok;
};

Result bench_rows(yuuka_device * device, yuuka_stream * stream, yuuka_event * event,
                  yuuka_plan * plan, const char * name, int iterations,
                  std::function<void()> submit, std::function<bool()> wait) {
    for (int i = 0; i < 2; ++i) {
        submit();
        if (!wait()) return {name, 0, false};
    }
    const auto start = Clock::now();
    for (int i = 0; i < iterations; ++i) {
        submit();
        if (!wait()) return {name, 0, false};
    }
    const auto stop = Clock::now();
    (void)device;
    (void)stream;
    (void)event;
    (void)plan;
    return {name, elapsed_ms(start, stop) / iterations, true};
}

bool run_shape(yuuka_device * device, yuuka_stream * stream, yuuka_event * event,
               yuuka_dtype dtype, int64_t n_in, int64_t n_out, int64_t rows) {
    const uint64_t rb = row_bytes(dtype, uint64_t(n_in));
    std::mt19937 rng(12345);
    std::vector<uint8_t> weights(rb * uint64_t(n_out));
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = static_cast<uint8_t>(rng() & 0xff);
    }
    // Use finite scale words in every randomized K-quant block.
    if (dtype == YUUKA_DTYPE_Q4_K || dtype == YUUKA_DTYPE_Q5_K ||
        dtype == YUUKA_DTYPE_Q6_K) {
        const size_t block = row_bytes(dtype, 256);
        for (size_t i = 0; i < weights.size(); i += block) {
            if (dtype != YUUKA_DTYPE_Q6_K) {
                weights[i] = weights[i + 2] = 0x11;
                weights[i + 1] = weights[i + 3] = 0x1c;
            } else {
                weights[i + 208] = 0x11;
                weights[i + 209] = 0x1c;
            }
        }
    }
    std::vector<float> x(size_t(n_in * rows));
    for (float & v : x) v = 0.25f;

    const bool kquant = dtype == YUUKA_DTYPE_Q4_K || dtype == YUUKA_DTYPE_Q5_K ||
                        dtype == YUUKA_DTYPE_Q6_K;
    Buffer wb, xb, ob, x16, o16, w16, rowbuf, qsb, dsb;
    bool ok = alloc(device, wb, weights.size()) &&
              alloc(device, xb, x.size() * 4) && alloc(device, ob, size_t(n_out * rows) * 4) &&
              alloc(device, x16, x.size() * 2) &&
              alloc(device, o16, size_t(n_out * rows) * 2) &&
              alloc(device, rowbuf, size_t(n_in) * 4);
    if (ok && kquant) {
        ok = alloc(device, w16, size_t(n_in * n_out) * 2) &&
             alloc(device, qsb, uint64_t(n_in) * uint64_t(rows)) &&
             alloc(device, dsb, uint64_t(rows) * uint64_t(n_in / 32) * 8);
    }
    if (ok) {
        ok = check_status(yuuka_memcpy_h2d(wb.buf, weights.data(), weights.size()), "h2d w") &&
             check_status(yuuka_memcpy_h2d(xb.buf, x.data(), x.size() * 4), "h2d x");
    }

    yuuka_plan * plan = nullptr;
    if (ok) {
        ok = check_status(yuuka_plan_create(device, &plan), "plan create");
    }
    if (ok) {
        for (int64_t row = 0; row < rows; ++row) {
            yuuka_op op{};
            op.code = YUUKA_OP_GEMV;
            op.buf[0] = wb.buf;
            op.buf[1] = xb.buf;
            op.buf[2] = ob.buf;
            op.off[1] = uint64_t(row * n_in) * 4;
            op.off[2] = uint64_t(row * n_out) * 4;
            op.n[0] = uint64_t(n_in);
            op.n[1] = uint64_t(n_out);
            op.u[0] = dtype;
            if (!check_status(yuuka_plan_add(plan, &op), "add per-row gemv")) {
                ok = false;
                break;
            }
        }
    }

    std::vector<Result> results;
    auto wait_event = [&]() {
        ok = ok && check_status(yuuka_event_wait(event), "wait");
        return ok;
    };
    if (ok) {
        results.push_back(bench_rows(device, stream, event, plan, "row-gemv", 5, [&]() {
            ok = check_status(yuuka_plan_execute(plan, stream, 0, 0, 1, event), "row gemv");
        }, wait_event));
    }
    if (ok && rows <= 16) {
        results.push_back(bench_rows(device, stream, event, plan, "batch-gemv", 5, [&]() {
            ok = check_status(yuuka_gemv_batch(stream, ob.buf, xb.buf, wb.buf, n_in, n_out,
                                        rows, dtype, event), "batched gemv");
        }, wait_event));
    }
    if (ok && rows <= 16 && n_out >= 1024 && n_in % 256 == 0) {
        results.push_back(bench_rows(device, stream, event, plan, "lmhead", 5, [&]() {
            ok = check_status(yuuka_lm_head(stream, ob.buf, xb.buf, wb.buf, n_in, n_out,
                                     rows, dtype, event), "streaming projection");
        }, wait_event));
    }
    if (ok) {
        results.push_back(bench_rows(device, stream, event, plan, "wmma", 5, [&]() {
            ok = check_status(yuuka_gemm_wmma(stream, ob.buf, xb.buf, wb.buf, n_in, n_out,
                                        rows, dtype, event), "wmma");
        }, wait_event));
    }
    if (ok && dtype == YUUKA_DTYPE_F16) {
        results.push_back(bench_rows(device, stream, event, plan, "rocblas", 5, [&]() {
            ok = check_status(yuuka_cast_f32_to_f16(stream, x16.buf, xb.buf, n_in * rows, event),
                       "cast blas input") &&
                 check_status(yuuka_gemm_blas(stream, ob.buf, o16.buf, x16.buf, wb.buf, n_in,
                                       n_out, rows, event), "rocblas");
        }, wait_event));
    }
    if (ok && dtype == YUUKA_DTYPE_Q4_K && n_in == 2560 && n_out == 9216 &&
        rows >= 17 && rows < 128) {
        Buffer up;
        yuuka_plan * fused = nullptr;
        ok = alloc(device, up, weights.size()) &&
             check_status(yuuka_memcpy_h2d(up.buf, weights.data(), weights.size()), "h2d up") &&
             check_status(yuuka_plan_create(device, &fused), "SwiGLU plan create");
        if (ok) {
            yuuka_op op{};
            op.code = YUUKA_OP_GEMM_SWIGLU;
            op.buf[0] = wb.buf;
            op.buf[1] = up.buf;
            op.buf[2] = xb.buf;
            op.buf[3] = ob.buf;
            op.n[0] = n_in;
            op.n[1] = n_out;
            op.n[2] = rows;
            op.u[0] = dtype;
            ok = check_status(yuuka_plan_add(fused, &op), "SwiGLU plan add");
        }
        if (ok) {
            results.push_back(bench_rows(device, stream, event, fused, "swiglu", 5, [&]() {
                ok = check_status(yuuka_plan_execute(fused, stream, 0, 0, 1, event), "SwiGLU execute");
            }, wait_event));
        }
        if (fused != nullptr) yuuka_plan_destroy(fused);
        release(up);
    }
    // The K-quant route expands the packed matrix into FP16 on every call, so
    // the dequantization cost is part of the measured time.
    if (ok && kquant) {
        results.push_back(bench_rows(device, stream, event, plan, "blasq", 5, [&]() {
            ok = check_status(yuuka_dequant_f16(stream, w16.buf, wb.buf, n_in, n_out, dtype, event),
                       "dequantize blas weights") &&
                 check_status(yuuka_cast_f32_to_f16(stream, x16.buf, xb.buf, n_in * rows, event),
                       "cast blas input") &&
                 check_status(yuuka_gemm_blas(stream, ob.buf, o16.buf, x16.buf, w16.buf, n_in,
                                       n_out, rows, event), "quantized rocblas");
        }, wait_event));
    }
    // The MMQ route quantizes the activations on every call, so the Q8_1 pass is
    // part of the measured time.
    if (ok && kquant) {
        results.push_back(bench_rows(device, stream, event, plan, "mmq", 5, [&]() {
            ok = check_status(yuuka_quantize_q8_1(stream, qsb.buf, dsb.buf, xb.buf, n_in, rows,
                                           event), "quantize") &&
                 check_status(yuuka_gemm_mmq(stream, ob.buf, qsb.buf, dsb.buf, wb.buf, n_in, n_out,
                                      rows, dtype, event), "mmq");
        }, wait_event));
    }
    if (ok) {
        const double weight_gb = double(weights.size()) / 1e9;
        const double flops = 2.0 * double(n_in) * double(n_out) * double(rows);
        std::printf("%s M=%4lld N=%5lld K=%5lld", dtype_name(dtype),
                    static_cast<long long>(rows), static_cast<long long>(n_out),
                    static_cast<long long>(n_in));
        for (const Result & r : results) {
            if (!r.ok) {
                std::printf("  %s=FAIL", r.name);
                continue;
            }
            // SwiGLU runs one gate GEMM and one up GEMM.
            const double products = std::strcmp(r.name, "swiglu") == 0 ? 2.0 : 1.0;
            std::printf("  %s=%.3fms %.1fGB/s %.1fTF/s", r.name, r.ms,
                        products * weight_gb / (r.ms / 1000.0),
                        products * flops / (r.ms / 1000.0) / 1e12);
        }
        std::printf("\n");
    }
    if (plan != nullptr) yuuka_plan_destroy(plan);
    release(rowbuf);
    release(dsb);
    release(qsb);
    release(w16);
    release(o16);
    release(x16);
    release(ob);
    release(xb);
    release(wb);
    return ok;
}

bool run_direct_mmq(yuuka_device * device, yuuka_stream * stream, yuuka_event * event,
                    yuuka_dtype dtype, int64_t n_in, int64_t n_out, int64_t rows) {
    const uint64_t rb = row_bytes(dtype, n_in);
    const size_t block_bytes = row_bytes(dtype, 256);
    std::mt19937 rng(12345);
    std::vector<uint8_t> weights(rb * n_out);
    for (auto & value : weights) value = static_cast<uint8_t>(rng());
    for (size_t i = 0; i < weights.size(); i += block_bytes) {
        if (dtype == YUUKA_DTYPE_Q6_K) {
            weights[i + 208] = 0x11;
            weights[i + 209] = 0x1c;
        } else {
            weights[i] = weights[i + 2] = 0x11;
            weights[i + 1] = weights[i + 3] = 0x1c;
        }
    }
    const std::vector<float> x(n_in * rows, 0.25f);
    Buffer wb, xb, ob, qs, ds;
    bool ok = alloc(device, wb, weights.size()) && alloc(device, xb, x.size() * 4) &&
              alloc(device, ob, n_out * rows * 4) && alloc(device, qs, x.size()) &&
              alloc(device, ds, x.size() / 32 * 8) &&
              check_status(yuuka_memcpy_h2d(wb.buf, weights.data(), weights.size()), "h2d w") &&
              check_status(yuuka_memcpy_h2d(xb.buf, x.data(), x.size() * 4), "h2d x") &&
              check_status(yuuka_quantize_q8_1(stream, qs.buf, ds.buf, xb.buf, n_in, rows, event),
                    "quantize") &&
              check_status(yuuka_event_wait(event), "quantize wait");
    if (ok) {
        const auto result = bench_rows(device, stream, event, nullptr, "mmq", 9, [&]() {
            ok = check_status(yuuka_gemm_mmq(stream, ob.buf, qs.buf, ds.buf, wb.buf, n_in,
                                      n_out, rows, dtype, event), "mmq");
        }, [&]() { return ok && check_status(yuuka_event_wait(event), "mmq wait"); });
        ok = result.ok;
        if (ok) {
            std::printf("%s M=%lld N=%lld K=%lld mmq=%.6fms\n", dtype_name(dtype),
                        static_cast<long long>(rows), static_cast<long long>(n_out),
                        static_cast<long long>(n_in), result.ms);
        }
    }
    release(ds);
    release(qs);
    release(ob);
    release(xb);
    release(wb);
    return ok;
}

// run_wide_f16 compares the int8 MMQ direct tile against the 128-token F16
// WMMA route on the same Q8_0 weights and activations. Both routes are plan
// operations, so the comparison exercises the production dispatch layout.
bool run_wide_f16(yuuka_device * device, yuuka_stream * stream, yuuka_event * event,
                  int64_t n_in, int64_t n_out, int64_t rows) {
    const uint64_t rb = row_bytes(YUUKA_DTYPE_Q8_0, n_in);
    std::mt19937 rng(12345);
    std::vector<uint8_t> weights(rb * uint64_t(n_out));
    for (auto & value : weights) value = static_cast<uint8_t>(rng());
    for (size_t i = 0; i < weights.size(); i += 34) {
        weights[i] = 0x00;
        weights[i + 1] = 0x3c;  // f16 1.0 scale, no minimum
    }
    std::vector<float> x(n_in * rows);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = 0.001f * static_cast<float>(i % 97) - 0.04f;
    }
    Buffer wb, xb, ob, qs, ds, ref;
    bool ok = alloc(device, wb, weights.size()) && alloc(device, xb, x.size() * 4) &&
              alloc(device, ob, size_t(n_out * rows) * 4) &&
              alloc(device, ref, size_t(n_out * rows) * 4) &&
              alloc(device, qs, x.size()) && alloc(device, ds, x.size() / 32 * 8) &&
              check_status(yuuka_memcpy_h2d(wb.buf, weights.data(), weights.size()), "h2d w") &&
              check_status(yuuka_memcpy_h2d(xb.buf, x.data(), x.size() * 4), "h2d x") &&
              check_status(yuuka_quantize_q8_1(stream, qs.buf, ds.buf, xb.buf, n_in, rows, event),
                    "quantize") &&
              check_status(yuuka_event_wait(event), "quantize wait");

    const auto run_plan = [&](uint32_t path, const char * name, yuuka_buffer * out) {
        yuuka_plan * plan = nullptr;
        if (!check_status(yuuka_plan_create(device, &plan), "plan create")) {
            return Result{name, 0, false};
        }
        yuuka_op op{};
        op.code = YUUKA_OP_GEMM;
        op.buf[0] = wb.buf;
        op.buf[1] = path == YUUKA_GEMM_PATH_MMQ ? qs.buf : xb.buf;
        if (path == YUUKA_GEMM_PATH_MMQ) {
            op.buf[3] = ds.buf;
        }
        op.buf[2] = out;
        op.n[0] = uint64_t(n_in);
        op.n[1] = uint64_t(n_out);
        op.n[2] = uint64_t(rows);
        if (path == YUUKA_GEMM_PATH_MMQ) {
            op.n[3] = 1;
            op.u[2] = 64;
            op.u[3] = 0;
        }
        op.u[0] = YUUKA_DTYPE_Q8_0;
        op.u[1] = path;
        const bool added = check_status(yuuka_plan_add(plan, &op), name);
        Result result{name, 0, false};
        if (added) {
            result = bench_rows(device, stream, event, plan, name, 9, [&]() {
                ok = check_status(yuuka_plan_execute(plan, stream, 0, 0, 1, event), name);
            }, [&]() { return ok && check_status(yuuka_event_wait(event), "wait"); });
        }
        yuuka_plan_destroy(plan);
        return result;
    };
    const auto mmq = run_plan(YUUKA_GEMM_PATH_MMQ, "mmq", ref.buf);
    ok = ok && mmq.ok;
    const auto f16 = run_plan(YUUKA_GEMM_PATH_F16_128, "f16", ob.buf);
    ok = ok && f16.ok;
    if (ok) {
        const size_t elements = size_t(n_out * rows);
        std::vector<float> a(elements), b(elements);
        ok = check_status(yuuka_memcpy_d2h(a.data(), ref.buf, elements * 4), "d2h mmq") &&
             check_status(yuuka_memcpy_d2h(b.data(), ob.buf, elements * 4), "d2h f16");
        if (ok) {
            double diff = 0.0, scale = 0.0;
            float max_abs = 0.0f;
            for (size_t i = 0; i < elements; ++i) {
                const double d = double(a[i]) - double(b[i]);
                diff += d * d;
                scale += double(a[i]) * double(a[i]);
                max_abs = std::max(max_abs, std::abs(float(d)));
            }
            const double rms = scale > 0.0 ? std::sqrt(diff / scale) : 0.0;
            std::printf("  check rel_rms=%.3e max_abs=%.3e\n", rms, double(max_abs));
            // The int8 reference keeps the exact digits, while this route
            // rounds the weights and the activation tile to F16; the observed
            // relative RMS is 3.3e-3 on full-range random digits.
            ok = rms < 5e-3;
        }
    }
    if (ok) {
        const double flops = 2.0 * double(n_in) * double(n_out) * double(rows);
        std::printf("Q8_0 M=%lld N=%lld K=%lld mmq=%.6fms %.1fTF/s f16=%.6fms %.1fTF/s\n",
                    static_cast<long long>(rows), static_cast<long long>(n_out),
                    static_cast<long long>(n_in), mmq.ms, flops / (mmq.ms / 1000.0) / 1e12,
                    f16.ms, flops / (f16.ms / 1000.0) / 1e12);
    }
    release(ref);
    release(ds);
    release(qs);
    release(ob);
    release(xb);
    release(wb);
    return ok;
}

// run_gdn_sweep compares the prepared split-register recurrent prefill route,
// the fused per-value-head row-split route, and the chunkwise WY route at the
// 128, 512, and 2048 row cells of the GSQ geometry. Every arm includes the
// convolution and carry-state passes the recurrent chunk op owns.
bool run_gdn_sweep(yuuka_device * device, yuuka_stream * stream,
                   yuuka_event * event) {
    (void)event;
    constexpr size_t groups = 16, heads = 32, state = 128, kernel = 4;
    constexpr size_t inner = heads * state, conv = 2 * groups * state + inner;
    const struct {
        const char * name;
        uint32_t route;
        bool prepared;
        bool chunk;
    } arms[] = {
        {"legacy", YUUKA_ROUTE_DEFAULT, true, false},
        {"default", YUUKA_ROUTE_GDN_ROWSPLIT, false, false},
        {"chunk", YUUKA_ROUTE_DEFAULT, false, true},
    };
    bool ok = true;
    for (int64_t rows : {128, 512, 2048}) {
        if (!ok) break;
        const size_t m = static_cast<size_t>(rows);
        const size_t chunks = (m + 31) / 32;
        const size_t prepared_width = conv - inner + 2 * heads;
        size_t elements[14] = {
            conv * (kernel - 1), heads * state * state, m * conv, m * inner,
            m * heads, m * heads, conv * kernel, heads, heads, state, m * inner,
            m * conv, 0, 0,
        };
        for (const auto & arm : arms) {
            if (!ok) break;
            elements[12] = arm.chunk ? chunks * 2 * 32 * 32 * heads : 0;
            elements[13] = arm.prepared ? m * prepared_width : 0;
            Buffer buffers[14];
            yuuka_op op{};
            op.code = YUUKA_OP_RECURRENT_CHUNK;
            op.route = arm.route;
            op.n[0] = m;
            op.n[1] = groups;
            op.n[2] = heads;
            op.n[3] = state;
            op.n[4] = conv;
            op.n[5] = inner;
            op.u[0] = kernel;
            op.u[1] = YUUKA_GATE_SIGMOID;
            op.f[0] = 1e-6f;
            op.f[1] = 1.0f / std::sqrt(float(state));
            for (size_t i = 0; i < 14 && ok; ++i) {
                if (elements[i] == 0) continue;
                ok = alloc(device, buffers[i], elements[i] * sizeof(float));
                op.buf[i] = buffers[i].buf;
                if (ok && i >= 2 && i <= 9) {
                    const std::vector<float> data(elements[i], i == 8 ? -0.1f : 0.02f);
                    ok = check_status(yuuka_memcpy_h2d(buffers[i].buf, data.data(),
                                                       buffers[i].bytes),
                                      "gdn input");
                }
            }
            yuuka_plan * plan = nullptr;
            if (ok) {
                ok = check_status(yuuka_plan_create(device, &plan), "gdn plan") &&
                     check_status(yuuka_plan_add(plan, &op), "add gdn chunk");
            }
            const std::vector<float> zeros(elements[1], 0.0f);
            std::vector<uint64_t> samples;
            for (int rep = 0; rep < 17 && ok; ++rep) {
                uint64_t ns = 0, count = 0;
                uint32_t code = 0;
                ok = check_status(yuuka_memcpy_h2d(buffers[0].buf, zeros.data(),
                                                   buffers[0].bytes),
                                  "reset gdn convolution state") &&
                     check_status(yuuka_memcpy_h2d(buffers[1].buf, zeros.data(),
                                                   buffers[1].bytes),
                                  "reset gdn matrix state") &&
                     check_status(yuuka_plan_execute_profiled(plan, stream, 0, 0, 1,
                                                              &code, &ns, 1, &count, nullptr),
                                  "profile gdn chunk") &&
                     count == 1 && code == YUUKA_OP_RECURRENT_CHUNK;
                if (ok && rep >= 2) samples.push_back(ns);
            }
            if (ok && samples.size() == 15) {
                std::sort(samples.begin(), samples.end());
                std::printf("GDN M=%lld %-7s median=%.4fms samples=",
                            static_cast<long long>(rows), arm.name,
                            double(samples[7]) / 1e6);
                for (size_t i = 0; i < samples.size(); ++i) {
                    std::printf("%s%.4f", i == 0 ? "" : ",",
                                double(samples[i]) / 1e6);
                }
                std::printf("\n");
            }
            if (plan != nullptr) yuuka_plan_destroy(plan);
            for (auto & buffer : buffers) release(buffer);
        }
    }
    return ok;
}

bool run_recurrent(yuuka_device * device, yuuka_stream * stream, int64_t rows) {
    constexpr size_t groups = 16, heads = 32, state = 128, kernel = 4;
    constexpr size_t inner = heads * state, conv = 2 * groups * state + inner;
    const size_t m = static_cast<size_t>(rows);
    const size_t elements[] = {
        conv * (kernel - 1), heads * state * state, m * conv, m * inner,
        m * heads, m * heads, conv * kernel, heads, heads, state, m * inner,
        m * conv, 0, m * (2 * groups * state + 2 * heads),
    };
    Buffer buffers[14];
    yuuka_op op{};
    op.code = YUUKA_OP_RECURRENT_CHUNK;
    op.n[0] = m;
    op.n[1] = groups;
    op.n[2] = heads;
    op.n[3] = state;
    op.n[4] = conv;
    op.n[5] = inner;
    op.u[0] = kernel;
    op.f[0] = 1e-6f;
    op.f[1] = 1.0f / std::sqrt(float(state));
    bool ok = true;
    for (size_t i = 0; i < 14 && ok; ++i) {
        if (elements[i] == 0) continue;
        ok = alloc(device, buffers[i], elements[i] * sizeof(float));
        op.buf[i] = buffers[i].buf;
        if (ok && i >= 2 && i <= 9) {
            const std::vector<float> data(elements[i], i == 8 ? -0.1f : 0.02f);
            ok = check_status(yuuka_memcpy_h2d(buffers[i].buf, data.data(), buffers[i].bytes),
                       "recurrent input");
        }
    }
    yuuka_plan * plans[2]{};
    const auto prepared = op.buf[13];
    for (int path = 0; path < 2 && ok; ++path) {
        op.buf[13] = path == 0 ? nullptr : prepared;
        ok = check_status(yuuka_plan_create(device, &plans[path]), "recurrent plan") &&
             check_status(yuuka_plan_add(plans[path], &op), "add recurrent chunk");
    }
    const std::vector<float> zeros(elements[1], 0.0f);
    std::vector<uint64_t> samples[2];
    for (int rep = 0; rep < 17 && ok; ++rep) {
        for (int i = 0; i < 2 && ok; ++i) {
            const int path = i ^ (rep % 2);
            uint64_t ns = 0, count = 0;
            uint32_t code = 0;
            ok = check_status(yuuka_memcpy_h2d(buffers[0].buf, zeros.data(), buffers[0].bytes),
                       "reset convolution state") &&
                 check_status(yuuka_memcpy_h2d(buffers[1].buf, zeros.data(), buffers[1].bytes),
                       "reset matrix state") &&
                 check_status(yuuka_plan_execute_profiled(plans[path], stream, 0, 0, 1,
                                                     &code, &ns, 1, &count, nullptr),
                       "profile recurrent chunk") && count == 1 &&
                 code == YUUKA_OP_RECURRENT_CHUNK;
            if (ok && rep >= 2) samples[path].push_back(ns);
        }
    }
    if (ok) {
        for (auto & sample : samples) std::sort(sample.begin(), sample.end());
        std::printf("RECURRENT M=%lld inline=%.6fms prepared=%.6fms\n",
                    static_cast<long long>(rows), samples[0][7] / 1e6, samples[1][7] / 1e6);
    }
    for (auto * plan : plans) {
        if (plan != nullptr) yuuka_plan_destroy(plan);
    }
    for (auto & buffer : buffers) release(buffer);
    return ok;
}

// run_lm_head compares the streaming LM head against one GEMV submission per
// row for the shapes the prefill tail actually asks for. The output matrix is
// the widest in the model and is read once, so the crossover between the two
// routes is a bandwidth question and is measured per dtype here rather than
// assumed.
void run_lm_head(yuuka_device * device, yuuka_stream * stream, yuuka_event * event,
                 yuuka_dtype dtype, int64_t n_in, int64_t n_out, int64_t rows) {
    const uint64_t rb = row_bytes(dtype, uint64_t(n_in));
    std::vector<uint8_t> weights(rb * uint64_t(n_out), 0x31);
    std::vector<float> x(size_t(n_in * rows), 0.25f);
    Buffer wb, xb, ob;
    bool ok = alloc(device, wb, weights.size()) &&
              alloc(device, xb, x.size() * 4) &&
              alloc(device, ob, size_t(n_out * rows) * 4) &&
              check_status(yuuka_memcpy_h2d(wb.buf, weights.data(), weights.size()), "h2d w") &&
              check_status(yuuka_memcpy_h2d(xb.buf, x.data(), x.size() * 4), "h2d x");
    yuuka_plan * plan = nullptr;
    if (ok) {
        ok = check_status(yuuka_plan_create(device, &plan), "plan create");
    }
    if (ok) {
        for (int64_t row = 0; row < rows; ++row) {
            yuuka_op op{};
            op.code = YUUKA_OP_GEMV;
            op.buf[0] = wb.buf;
            op.buf[1] = xb.buf;
            op.buf[2] = ob.buf;
            op.off[1] = uint64_t(row * n_in) * 4;
            op.off[2] = uint64_t(row * n_out) * 4;
            op.n[0] = uint64_t(n_in);
            op.n[1] = uint64_t(n_out);
            op.u[0] = dtype;
            if (!check_status(yuuka_plan_add(plan, &op), "add per-row gemv")) {
                ok = false;
                break;
            }
        }
    }
    auto wait_event = [&]() { return check_status(yuuka_event_wait(event), "wait"); };
    const Result row_gemv = ok
        ? bench_rows(device, stream, event, plan, "row-gemv", 5, [&]() {
              (void)yuuka_plan_execute(plan, stream, 0, 0, 1, event);
          }, wait_event)
        : Result{"row-gemv", 0, false};
    const Result lm_head = ok
        ? bench_rows(device, stream, event, plan, "lmhead", 5, [&]() {
              (void)yuuka_lm_head(stream, ob.buf, xb.buf, wb.buf, n_in, n_out,
                                  rows, dtype, event);
          }, wait_event)
        : Result{"lmhead", 0, false};
    if (ok) {
        const double weight_gb = double(weights.size()) / 1e9;
        const double row_rate = row_gemv.ok ? weight_gb / (row_gemv.ms / 1000.0) : 0.0;
        const double head_rate = lm_head.ok ? weight_gb / (lm_head.ms / 1000.0) : 0.0;
        std::printf("LMHEAD %s K=%lld N=%lld M=%lld  row-gemv=%.3fms %.1fGB/s"
                    "  lmhead=%.3fms %.1fGB/s\n",
                    dtype_name(dtype), static_cast<long long>(n_in),
                    static_cast<long long>(n_out), static_cast<long long>(rows),
                    row_gemv.ms, row_rate, lm_head.ms, head_rate);
    }
    if (plan != nullptr) yuuka_plan_destroy(plan);
    release(ob);
    release(xb);
    release(wb);
}

// pack_dense_weights builds valid packed K-quant rows with the same scale and
// minimum layout tests/hip/prefill_test.cpp uses, so the sweep measures the
// production arithmetic instead of a deltas-only shortcut.
std::vector<uint8_t> pack_dense_weights(yuuka_dtype dtype, int64_t n_in,
                                        int64_t n_out, std::mt19937 & rng) {
    std::vector<uint8_t> packed(row_bytes(dtype, uint64_t(n_in)) * uint64_t(n_out));
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    const uint64_t bytes = row_bytes(dtype, uint64_t(n_in));
    for (int64_t row = 0; row < n_out; ++row) {
        uint8_t * dst = packed.data() + uint64_t(row) * bytes;
        if (dtype == YUUKA_DTYPE_F32) {
            for (int64_t i = 0; i < n_in; ++i) {
                const float value = dist(rng);
                std::memcpy(dst + i * 4, &value, 4);
            }
        } else if (dtype == YUUKA_DTYPE_Q5_K) {
            for (int64_t b = 0; b < n_in / 256; ++b) {
                uint8_t * block = dst + b * 176;
                put_half(block, 0.002f);
                put_half(block + 2, 0.001f);
                for (int i = 0; i < 12; ++i) block[4 + i] = uint8_t(rng() & 0xff);
                for (int i = 0; i < 160; ++i) block[16 + i] = uint8_t(rng() & 0xff);
            }
        } else if (dtype == YUUKA_DTYPE_Q4_K) {
            for (int64_t b = 0; b < n_in / 256; ++b) {
                uint8_t * block = dst + b * 144;
                put_half(block, 0.002f);
                put_half(block + 2, 0.001f);
                for (int i = 0; i < 12; ++i) block[4 + i] = uint8_t(rng() & 0xff);
                for (int i = 0; i < 128; ++i) block[16 + i] = uint8_t(rng() & 0xff);
            }
        } else if (dtype == YUUKA_DTYPE_Q6_K) {
            for (int64_t b = 0; b < n_in / 256; ++b) {
                uint8_t * block = dst + b * 210;
                for (int i = 0; i < 192; ++i) block[i] = uint8_t(rng() & 0xff);
                for (int i = 0; i < 16; ++i) {
                    block[192 + i] =
                        uint8_t(int8_t(std::uniform_int_distribution<int>(-10, 10)(rng)));
                }
                put_half(block + 208, 0.002f);
            }
        } else if (dtype == YUUKA_DTYPE_IQ4_XS) {
            for (int64_t b = 0; b < n_in / 256; ++b) {
                uint8_t * block = dst + b * 136;
                put_half(block, 0.002f);
                block[2] = block[3] = 0;
                for (int i = 4; i < 8; ++i) block[i] = uint8_t(rng() & 0xff);
                for (int i = 8; i < 136; ++i) block[i] = uint8_t(rng() & 0xff);
            }
        } else if (dtype == YUUKA_DTYPE_Q8_0) {
            for (int64_t b = 0; b < n_in / 32; ++b) {
                uint8_t * block = dst + b * 34;
                put_half(block, 0.002f);
                for (int i = 2; i < 34; ++i) block[i] = uint8_t(rng() & 0xff);
            }
        } else if (dtype == YUUKA_DTYPE_BF16) {
            for (int64_t i = 0; i < n_in; ++i) {
                const uint16_t bits = uint16_t(0x3D00u | (rng() & 0x7Fu));
                std::memcpy(dst + i * 2, &bits, 2);
            }
        } else if (dtype == YUUKA_DTYPE_F16) {
            for (int64_t i = 0; i < n_in; ++i) put_half(dst + i * 2, dist(rng));
        }
    }
    return packed;
}

// run_wide_f16_sweep measures the wide F16 dense route across the GSQ-RCO
// projection shapes and the P5.1 A/B arms: the production register-prefetched
// kernel, the pre-P5.1 legacy loop and launch order, and the 256-thread
// transpose epilogue.
int run_wide_f16_sweep(yuuka_device * device, yuuka_stream * stream,
                       yuuka_event * event) {
    constexpr int64_t rows = 2048;
    const struct {
        yuuka_dtype dtype;
        int64_t n_in;
        int64_t n_out;
        const char * name;
    } cells[] = {
        {YUUKA_DTYPE_Q5_K, 2048, 8192, "attn q/qkv"},
        {YUUKA_DTYPE_Q4_K, 2048, 8192, "attn q/qkv"},
        {YUUKA_DTYPE_IQ4_XS, 2048, 8192, "attn q/qkv"},
        {YUUKA_DTYPE_Q5_K, 2048, 4096, "recurrent gate"},
        {YUUKA_DTYPE_IQ4_XS, 4096, 2048, "attention out"},
        {YUUKA_DTYPE_Q5_K, 4096, 2048, "ssm out"},
        {YUUKA_DTYPE_Q6_K, 4096, 2048, "ssm out"},
        {YUUKA_DTYPE_BF16, 2048, 8192, "ple key"},
        {YUUKA_DTYPE_BF16, 2048, 512, "attention k/v"},
    };
    const struct {
        const char * name;
        uint32_t route;
        uint32_t threads;
        uint32_t tile;
    } arms[] = {
        {"default", YUUKA_ROUTE_DEFAULT, 0, 0},
        {"legacy", YUUKA_ROUTE_GEMM_F16_LEGACY, 0, 0},
        {"transpose", YUUKA_ROUTE_DEFAULT, 256, 0},
        // The 128-channel tile keeps 32,768 B of LDS and 136 VGPR, which the
        // compiler reports as 10 waves per SIMD against the 256-channel tile's
        // 8. It measures the occupancy-versus-tile trade directly.
        {"tile128", YUUKA_ROUTE_DEFAULT, 0, 128},
    };
    std::mt19937 rng(24680);
    bool ok = true;
    for (const auto & cell : cells) {
        if (!ok) break;
        std::vector<uint8_t> weights =
            pack_dense_weights(cell.dtype, cell.n_in, cell.n_out, rng);
        std::vector<uint8_t> x16(size_t(cell.n_in * rows) * 2);
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t k = 0; k < cell.n_in; ++k) {
                const float v = float(int((r * 37 + k * 13) % 97) - 48) / 256.0f;
                put_half(x16.data() + (size_t(r) * size_t(cell.n_in) + size_t(k)) * 2, v);
            }
        }
        Buffer wb, xb, ob;
        ok = alloc(device, wb, weights.size()) &&
             alloc(device, xb, x16.size()) &&
             alloc(device, ob, size_t(cell.n_out * rows) * 4) &&
             check_status(yuuka_memcpy_h2d(wb.buf, weights.data(), weights.size()),
                          "wide sweep h2d w") &&
             check_status(yuuka_memcpy_h2d(xb.buf, x16.data(), x16.size()),
                          "wide sweep h2d x");
        for (const auto & arm : arms) {
            if (!ok) break;
            yuuka_plan * plan = nullptr;
            ok = check_status(yuuka_plan_create(device, &plan), "wide sweep plan");
            yuuka_op op{};
            op.code = YUUKA_OP_GEMM;
            op.flags = YUUKA_OP_FLAG_F16_ACT;
            op.route = arm.route;
            op.buf[0] = wb.buf;
            op.buf[1] = xb.buf;
            op.buf[2] = ob.buf;
            op.n[0] = uint64_t(cell.n_in);
            op.n[1] = uint64_t(cell.n_out);
            op.n[2] = uint64_t(rows);
            op.u[0] = uint32_t(cell.dtype);
            op.u[1] = YUUKA_GEMM_PATH_F16_128;
            op.u[2] = arm.tile;
            op.u[3] = arm.threads;
            if (ok) ok = check_status(yuuka_plan_add(plan, &op), "wide sweep plan add");
            std::vector<double> samples;
            for (int i = 0; ok && i < 7; ++i) {
                const auto start = Clock::now();
                ok = check_status(yuuka_plan_execute(plan, stream, 0, 0, 1, event),
                                  "wide sweep execute") &&
                     check_status(yuuka_event_wait(event), "wide sweep wait");
                const double ms = elapsed_ms(start, Clock::now());
                if (ok && i >= 2) samples.push_back(ms);
            }
            if (ok && samples.size() == 5) {
                std::sort(samples.begin(), samples.end());
                const double flops = 2.0 * double(cell.n_in) * double(cell.n_out) *
                                     double(rows);
                std::printf("WIDEF16 %-6s K=%lld N=%lld M=%lld %-15s %-9s "
                            "median=%.3fms %.1fTF/s samples=",
                            dtype_name(cell.dtype), static_cast<long long>(cell.n_in),
                            static_cast<long long>(cell.n_out),
                            static_cast<long long>(rows), cell.name, arm.name,
                            samples[2], flops / (samples[2] / 1000.0) / 1e12);
                for (size_t i = 0; i < samples.size(); ++i) {
                    std::printf("%s%.3f", i == 0 ? "" : ",", samples[i]);
                }
                std::printf("\n");
            }
            if (plan != nullptr) yuuka_plan_destroy(plan);
        }
        release(ob);
        release(xb);
        release(wb);
    }
    return ok ? 0 : 1;
}

// run_hc_mix_sweep measures the P5.2 hyper-connection up/read-mix kernel on
// the GSQ shape across the production staged vectorized epilogue, the pre-P5.2
// lane-shuffle legacy epilogue, and ready/scaled-SiLU FP32/F16 inputs.
int run_hc_mix_sweep(yuuka_device * device, yuuka_stream * stream,
                     yuuka_event * event) {
    constexpr int64_t hidden = 2048;
    constexpr int64_t rank = 256;
    constexpr int64_t streams = 4;
    constexpr int64_t width = hidden * streams;
    const struct {
        yuuka_dtype dtype;
        int64_t rows;
        const char * name;
    } cells[] = {
        {YUUKA_DTYPE_Q8_0, 512, "hc-mix"},
        {YUUKA_DTYPE_Q4_K, 512, "hc-mix outlier"},
        {YUUKA_DTYPE_Q5_K, 512, "hc-mix outlier"},
        {YUUKA_DTYPE_Q6_K, 512, "hc-mix outlier"},
        {YUUKA_DTYPE_Q8_0, 128, "hc-mix short"},
        {YUUKA_DTYPE_Q8_0, 2048, "hc-mix chunk"},
    };
    const struct {
        const char * name;
        uint32_t route;
        uint32_t input_mode;
        bool input_f16;
    } arms[] = {
        {"default-f16", YUUKA_ROUTE_DEFAULT, 0, true},
        {"legacy-f16", YUUKA_ROUTE_HC_MIX_LEGACY, 0, true},
        {"default-f32", YUUKA_ROUTE_DEFAULT, 0, false},
        {"legacy-f32", YUUKA_ROUTE_HC_MIX_LEGACY, 0, false},
        {"default-silu", YUUKA_ROUTE_DEFAULT, YUUKA_HC_MIX_INPUT_SCALED_SILU, false},
        {"legacy-silu", YUUKA_ROUTE_HC_MIX_LEGACY, YUUKA_HC_MIX_INPUT_SCALED_SILU, false},
    };
    std::mt19937 rng(97531);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    bool ok = true;
    for (const auto & cell : cells) {
        if (!ok) break;
        const int64_t rows = cell.rows;
        std::vector<uint8_t> weights =
            pack_dense_weights(cell.dtype, rank, width, rng);
        std::vector<float> x(size_t(rows * rank));
        std::vector<uint16_t> x16(size_t(rows * rank));
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = dist(rng);
            x16[i] = yuuka_ref::float_to_half(x[i]);
        }
        std::vector<float> residual(size_t(rows * width));
        for (float & value : residual) value = dist(rng);
        std::vector<float> scales(size_t(rows * streams), 1.0f);
        std::vector<float> norm(static_cast<size_t>(width));
        for (float & value : norm) value = 1.0f + dist(rng) * 0.25f;
        Buffer wb, xb, xb16, rb, sb, nb, ob;
        ok = alloc(device, wb, weights.size()) &&
             alloc(device, xb, x.size() * 4) &&
             alloc(device, xb16, x16.size() * 2) &&
             alloc(device, rb, residual.size() * 4) &&
             alloc(device, sb, scales.size() * 4) &&
             alloc(device, nb, norm.size() * 4) &&
             alloc(device, ob, size_t(rows * hidden) * 4) &&
             check_status(yuuka_memcpy_h2d(wb.buf, weights.data(), weights.size()),
                          "hc-mix h2d w") &&
             check_status(yuuka_memcpy_h2d(xb.buf, x.data(), x.size() * 4),
                          "hc-mix h2d x") &&
             check_status(yuuka_memcpy_h2d(xb16.buf, x16.data(), x16.size() * 2),
                          "hc-mix h2d x16") &&
             check_status(yuuka_memcpy_h2d(rb.buf, residual.data(), residual.size() * 4),
                          "hc-mix h2d residual") &&
             check_status(yuuka_memcpy_h2d(sb.buf, scales.data(), scales.size() * 4),
                          "hc-mix h2d scales") &&
             check_status(yuuka_memcpy_h2d(nb.buf, norm.data(), norm.size() * 4),
                          "hc-mix h2d norm");
        for (const auto & arm : arms) {
            if (!ok) break;
            yuuka_plan * plan = nullptr;
            ok = check_status(yuuka_plan_create(device, &plan), "hc-mix plan");
            yuuka_op op{};
            op.code = YUUKA_OP_HC_UP_READ_MIX_Q8;
            op.route = arm.route;
            op.buf[0] = ob.buf; op.buf[1] = arm.input_f16 ? xb16.buf : xb.buf;
            op.buf[2] = wb.buf;
            op.buf[3] = rb.buf; op.buf[4] = sb.buf; op.buf[5] = nb.buf;
            op.n[0] = uint64_t(rank); op.n[1] = uint64_t(hidden);
            op.n[2] = uint64_t(streams); op.n[3] = uint64_t(rows);
            op.u[0] = uint32_t(cell.dtype);
            op.u[1] = arm.input_mode;
            op.f[0] = 0.25f;
            if (arm.input_f16) op.flags = YUUKA_OP_FLAG_HC_INPUT_F16;
            ok = ok && check_status(yuuka_plan_add(plan, &op), "hc-mix plan add");
            std::vector<double> samples;
            for (int i = 0; ok && i < 9; ++i) {
                const auto start = Clock::now();
                ok = check_status(yuuka_plan_execute(plan, stream, 0, 0, 1, event),
                                  "hc-mix execute") &&
                     check_status(yuuka_event_wait(event), "hc-mix wait");
                const double ms = elapsed_ms(start, Clock::now());
                if (ok && i >= 4) samples.push_back(ms);
            }
            if (ok && samples.size() == 5) {
                std::sort(samples.begin(), samples.end());
                const double median = samples[2];
                const double flops = 2.0 * double(rank) * double(width) * double(rows);
                std::printf("HCMIX %-6s K=%lld N=%lld M=%lld %-15s %-12s "
                            "median=%.4fms %.2fTF/s samples=",
                            dtype_name(cell.dtype), static_cast<long long>(rank),
                            static_cast<long long>(width), static_cast<long long>(rows),
                            cell.name, arm.name, median,
                            flops / (median / 1000.0) / 1e12);
                for (size_t i = 0; i < samples.size(); ++i) {
                    std::printf("%s%.4f", i == 0 ? "" : ",", samples[i]);
                }
                std::printf("\n");
            }
            if (plan != nullptr) yuuka_plan_destroy(plan);
        }
        release(ob); release(nb); release(sb); release(rb); release(xb16); release(xb); release(wb);
    }
    return ok ? 0 : 1;
}

// run_qsa_attention_sweep measures the P5.3 software-pipelined dense and
// sparse QSA tiles against the pre-P5.3 legacy dense WMMA route and
// four-query sparse tile on the Qwen4 16-head/2-KV-head geometry. The dense
// cells have no prefix and fit the selection budget; the sparse cells model a
// 512-row chunk at depth 2048 and 8192 with an ascending truncated selection.
int run_qsa_attention_sweep(yuuka_device * device, yuuka_stream * stream,
                            yuuka_event * event) {
    constexpr int64_t heads = 16, kv_heads = 2, dim = 256;
    constexpr int64_t ratio = 4, budget = 512, block = 16;
    constexpr float scale = 1.0f / 16.0f;
    const struct {
        int64_t rows;
        int64_t position;
        const char * name;
    } cells[] = {
        {128, 0, "dense128"},
        {512, 0, "dense512"},
        {2048, 0, "dense2048"},
        {512, 2048, "depth2048"},
        {512, 8192, "depth8192"},
    };
    std::mt19937 rng(86421);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    bool ok = true;
    for (const auto & cell : cells) {
        if (!ok) break;
        const int64_t rows = cell.rows;
        const int64_t capacity = ((cell.position + rows + block - 1) / block) * block;
        const int64_t pages = capacity / block;
        std::vector<float> queries(size_t(rows * heads * 2 * dim));
        for (float & value : queries) value = dist(rng) * 0.125f;
        std::vector<uint16_t> keys(size_t(capacity * kv_heads * dim));
        std::vector<uint16_t> values(keys.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            keys[i] = float_to_half(dist(rng) * 0.25f);
            values[i] = float_to_half(dist(rng) * 0.25f);
        }
        std::vector<int32_t> table(static_cast<size_t>(pages), 0);
        for (int64_t i = 0; i < pages; ++i) table[size_t(i)] = int32_t(i);
        std::vector<int32_t> selection(size_t(rows * budget), 0);
        if (cell.position > 0) {
            for (int64_t row = 0; row < rows; ++row) {
                const int64_t full = (cell.position + row + 1) / ratio;
                const int64_t count = std::min(full, budget);
                for (int64_t j = 0; j < count; ++j) {
                    const int64_t id = full <= budget ? j : (j * full) / budget;
                    selection[size_t(row * budget + j)] = int32_t(id);
                }
            }
        }
        Buffer qb, kb, vb, ob, tb, sb;
        ok = alloc(device, qb, queries.size() * sizeof(float)) &&
             alloc(device, kb, keys.size() * sizeof(uint16_t)) &&
             alloc(device, vb, values.size() * sizeof(uint16_t)) &&
             alloc(device, ob, size_t(rows * heads * dim) * sizeof(float)) &&
             alloc(device, tb, table.size() * sizeof(int32_t)) &&
             alloc(device, sb, selection.size() * sizeof(int32_t)) &&
             check_status(yuuka_memcpy_h2d(qb.buf, queries.data(),
                                           queries.size() * sizeof(float)),
                          "qsa-attn h2d q") &&
             check_status(yuuka_memcpy_h2d(kb.buf, keys.data(),
                                           keys.size() * sizeof(uint16_t)),
                          "qsa-attn h2d k") &&
             check_status(yuuka_memcpy_h2d(vb.buf, values.data(),
                                           values.size() * sizeof(uint16_t)),
                          "qsa-attn h2d v") &&
             check_status(yuuka_memcpy_h2d(tb.buf, table.data(),
                                           table.size() * sizeof(int32_t)),
                          "qsa-attn h2d table") &&
             check_status(yuuka_memcpy_h2d(sb.buf, selection.data(),
                                           selection.size() * sizeof(int32_t)),
                          "qsa-attn h2d selected");
        for (uint32_t route : {YUUKA_ROUTE_DEFAULT, YUUKA_ROUTE_QSA_LEGACY}) {
            if (!ok) break;
            yuuka_plan * plan = nullptr;
            ok = check_status(yuuka_plan_create(device, &plan), "qsa-attn plan");
            yuuka_op op{};
            op.code = YUUKA_OP_QSA_ATTENTION;
            op.route = route;
            op.buf[0] = qb.buf;
            op.buf[1] = kb.buf;
            op.buf[2] = vb.buf;
            op.buf[3] = ob.buf;
            op.buf[4] = tb.buf;
            op.buf[5] = sb.buf;
            op.n[0] = uint64_t(kv_heads);
            op.n[1] = uint64_t(heads);
            op.n[2] = uint64_t(dim);
            op.n[3] = uint64_t(ratio);
            op.n[4] = uint64_t(budget);
            op.n[5] = uint64_t(rows);
            op.u[0] = uint32_t(block);
            op.u[1] = uint32_t(capacity);
            op.u[2] = YUUKA_DTYPE_F16;
            op.u[3] = 0;
            op.f[0] = scale;
            op.f[1] = 1.0f;
            ok = ok && check_status(yuuka_plan_add(plan, &op), "qsa-attn plan add");
            std::vector<double> samples;
            for (int i = 0; ok && i < 9; ++i) {
                const auto start = Clock::now();
                ok = check_status(yuuka_plan_execute(plan, stream, 0,
                                                     uint32_t(cell.position), 1, event),
                                  "qsa-attn execute") &&
                     check_status(yuuka_event_wait(event), "qsa-attn wait");
                const double ms = elapsed_ms(start, Clock::now());
                if (ok && i >= 4) samples.push_back(ms);
            }
            if (ok && samples.size() == 5) {
                std::sort(samples.begin(), samples.end());
                const double median = samples[2];
                std::printf("QSA %-12s rows=%lld pos=%lld %-7s median=%.4fms samples=",
                            cell.name, static_cast<long long>(rows),
                            static_cast<long long>(cell.position),
                            route == YUUKA_ROUTE_DEFAULT ? "default" : "legacy", median);
                for (size_t i = 0; i < samples.size(); ++i) {
                    std::printf("%s%.4f", i == 0 ? "" : ",", samples[i]);
                }
                std::printf("\n");
            }
            if (plan != nullptr) yuuka_plan_destroy(plan);
        }
        release(sb); release(tb); release(ob); release(vb); release(kb); release(qb);
    }
    return ok ? 0 : 1;
}

int run_moe_dense_cells(yuuka_device * device, yuuka_stream * stream,
                        yuuka_event * event) {
    constexpr int64_t rows = 512;
    const struct {
        yuuka_dtype dtype;
        int64_t n_in;
        int64_t n_out;
        const char * name;
    } cells[] = {
        {YUUKA_DTYPE_F32, 2048, 256, "router"},
        {YUUKA_DTYPE_Q5_K, 2048, 8192, "attn q/qkv"},
        {YUUKA_DTYPE_Q5_K, 2048, 4096, "recurrent gate"},
        {YUUKA_DTYPE_Q5_K, 2048, 512, "kv and shared gate/up"},
        {YUUKA_DTYPE_Q5_K, 4096, 2048, "attention out"},
        {YUUKA_DTYPE_Q6_K, 4096, 2048, "ssm out"},
        {YUUKA_DTYPE_Q6_K, 512, 2048, "shared down"},
    };
    std::mt19937 rng(24680);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    bool ok = true;
    for (const auto & cell : cells) {
        if (!ok) break;
        const bool kquant = cell.dtype != YUUKA_DTYPE_F32;
        std::vector<uint8_t> weights =
            pack_dense_weights(cell.dtype, cell.n_in, cell.n_out, rng);
        std::vector<float> x(size_t(cell.n_in * rows));
        for (float & value : x) value = dist(rng);
        Buffer wb, xb, ob, qsb, dsb;
        ok = alloc(device, wb, weights.size()) &&
             alloc(device, xb, x.size() * 4) &&
             alloc(device, ob, size_t(cell.n_out * rows) * 4);
        if (ok && kquant) {
            ok = alloc(device, qsb, uint64_t(cell.n_in) * uint64_t(rows)) &&
                 alloc(device, dsb, uint64_t(rows) * uint64_t(cell.n_in / 32) * 8);
        }
        if (ok) {
            ok = check_status(yuuka_memcpy_h2d(wb.buf, weights.data(), weights.size()),
                       "h2d dense sweep weights") &&
                 check_status(yuuka_memcpy_h2d(xb.buf, x.data(), x.size() * 4),
                       "h2d dense sweep x");
        }
        auto submit = [&]() {
            if (cell.dtype == YUUKA_DTYPE_F32) {
                return check_status(yuuka_gemm(stream, ob.buf, xb.buf, wb.buf, cell.n_in,
                                        cell.n_out, rows, YUUKA_DTYPE_F32, event),
                             "dense sweep gemm f32");
            }
            return check_status(yuuka_quantize_q8_1(stream, qsb.buf, dsb.buf, xb.buf,
                                             cell.n_in, rows, event),
                         "dense sweep quantize") &&
                   check_status(yuuka_gemm_mmq(stream, ob.buf, qsb.buf, dsb.buf, wb.buf,
                                        cell.n_in, cell.n_out, rows, cell.dtype,
                                        event),
                         "dense sweep gemm mmq");
        };
        auto wait = [&]() { return check_status(yuuka_event_wait(event), "dense sweep wait"); };
        std::vector<double> samples;
        samples.reserve(5);
        for (int i = 0; ok && i < 7; ++i) {
            const auto start = Clock::now();
            ok = submit();
            if (ok) ok = wait();
            const double ms = elapsed_ms(start, Clock::now());
            if (ok && i >= 2) samples.push_back(ms);
        }
        if (ok && samples.size() == 5) {
            std::sort(samples.begin(), samples.end());
            const double weight_gb = double(weights.size()) / 1e9;
            const double flops = 2.0 * double(cell.n_in) * double(cell.n_out) *
                                 double(rows);
            const double median = samples[2];
            std::printf("DENSE %-6s M=%lld K=%lld N=%lld %-22s median=%.3fms"
                        " %.1fGB/s %.1fTF/s samples=",
                        dtype_name(cell.dtype), static_cast<long long>(rows),
                        static_cast<long long>(cell.n_in),
                        static_cast<long long>(cell.n_out), cell.name, median,
                        weight_gb / (median / 1000.0),
                        flops / (median / 1000.0) / 1e12);
            for (size_t i = 0; i < samples.size(); ++i) {
                std::printf("%s%.3f", i == 0 ? "" : ",", samples[i]);
            }
            std::printf("\n");
        }
        release(dsb);
        release(qsb);
        release(ob);
        release(xb);
        release(wb);
    }
    return ok ? 0 : 1;
}

} // namespace

int main(int argc, char ** argv) {
    bool dense = false, direct = false, qwen4_direct = false, sub128 = false;
    bool wide_f16 = false, hc_mix = false, qsa_attn = false, gdn = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--moe-dense") == 0) {
            dense = true;
        } else if (std::strcmp(argv[i], "--wide-f16") == 0) {
            wide_f16 = true;
        } else if (std::strcmp(argv[i], "--hc-mix") == 0) {
            hc_mix = true;
        } else if (std::strcmp(argv[i], "--qsa-attn") == 0) {
            qsa_attn = true;
        } else if (std::strcmp(argv[i], "--gdn") == 0) {
            gdn = true;
        } else if (std::strcmp(argv[i], "--direct-mmq") == 0) {
            direct = true;
        } else if (std::strcmp(argv[i], "--qwen4-direct-mmq") == 0) {
            qwen4_direct = true;
        } else if (std::strcmp(argv[i], "--sub128") == 0) {
            sub128 = true;
        } else {
            std::fprintf(stderr, "usage: %s [--moe-dense] [--wide-f16] [--hc-mix] [--qsa-attn] "
                                 "[--gdn] [--direct-mmq] [--qwen4-direct-mmq] [--sub128]\n",
                         argc == 0 ? "prefill_sweep" : argv[0]);
            return 2;
        }
    }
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
    if (dense) {
        const int status = run_moe_dense_cells(device, stream, event);
        yuuka_event_destroy(event);
        yuuka_stream_destroy(stream);
        yuuka_device_close(device);
        return status;
    }
    if (wide_f16) {
        const int status = run_wide_f16_sweep(device, stream, event);
        yuuka_event_destroy(event);
        yuuka_stream_destroy(stream);
        yuuka_device_close(device);
        return status;
    }
    if (hc_mix) {
        const int status = run_hc_mix_sweep(device, stream, event);
        yuuka_event_destroy(event);
        yuuka_stream_destroy(stream);
        yuuka_device_close(device);
        return status;
    }
    if (qsa_attn) {
        const int status = run_qsa_attention_sweep(device, stream, event);
        yuuka_event_destroy(event);
        yuuka_stream_destroy(stream);
        yuuka_device_close(device);
        return status;
    }
    if (gdn) {
        const int status = run_gdn_sweep(device, stream, event) ? 0 : 1;
        yuuka_event_destroy(event);
        yuuka_stream_destroy(stream);
        yuuka_device_close(device);
        return status;
    }
    if (qwen4_direct) {
        constexpr int64_t shapes[][2] = {
            {2560, 6144}, {2560, 10240}, {2560, 12288}, {6144, 2560},
            {2560, 640}, {2560, 512}, {640, 2560},
        };
        bool ok = true;
        for (auto dtype : {YUUKA_DTYPE_Q4_K, YUUKA_DTYPE_Q5_K, YUUKA_DTYPE_Q6_K,
                           YUUKA_DTYPE_IQ4_NL, YUUKA_DTYPE_IQ4_XS}) {
            for (const auto & shape : shapes) {
                if (dtype != YUUKA_DTYPE_IQ4_NL && shape[0] % 256 != 0) continue;
                for (int64_t rows : {64, 73, 96, 127, 128, 347, 512, 1024}) {
                    ok = run_direct_mmq(device, stream, event, dtype, shape[0],
                                        shape[1], rows) && ok;
                }
            }
        }
        // qwen4exp dense Q8_0 cells. Q8_0 has only the direct tile, so every
        // admitted cell fills a 128-channel output block.
        constexpr int64_t q8_shapes[][2] = {
            {2048, 12288}, {2048, 8192}, {2048, 512}, {512, 2048}, {4096, 2048},
            {256, 8192}, {8192, 256},
        };
        for (const auto & shape : q8_shapes) {
            for (int64_t rows : {128, 347, 512}) {
                ok = run_direct_mmq(device, stream, event, YUUKA_DTYPE_Q8_0, shape[0],
                                    shape[1], rows) && ok;
            }
        }
        // The wide F16 route applies only to the 128-aligned outputs; the
        // 8192->256 hyper-connection down keeps its 32-token int8 tile.
        constexpr int64_t f16_shapes[][2] = {
            {2048, 12288}, {2048, 8192}, {2048, 512}, {512, 2048}, {4096, 2048},
            {256, 8192},
        };
        for (const auto & shape : f16_shapes) {
            for (int64_t rows : {128, 347, 512}) {
                ok = run_wide_f16(device, stream, event, shape[0], shape[1], rows) && ok;
            }
        }
        yuuka_event_destroy(event);
        yuuka_stream_destroy(stream);
        yuuka_device_close(device);
        return ok ? 0 : 1;
    }
    if (direct || sub128) {
        bool ok = true;
        for (const auto & cell : model_shapes) {
            if (sub128) {
                for (int64_t m : sub128_rows) {
                    const auto run = direct ? run_direct_mmq : run_shape;
                    ok = run(device, stream, event, cell.dtype, cell.n_in, cell.n_out, m) && ok;
                }
            } else {
                for (int64_t m : {128, 129, 192, 511, 512, 1024, 2048, 4096}) {
                    ok = run_direct_mmq(device, stream, event, cell.dtype, cell.n_in,
                                        cell.n_out, m) && ok;
                }
            }
        }
        if (sub128 && !direct) {
            for (int64_t m : sub128_rows) ok = run_recurrent(device, stream, m) && ok;
            ok = run_recurrent(device, stream, 128) && ok;
        }
        yuuka_event_destroy(event);
        yuuka_stream_destroy(stream);
        yuuka_device_close(device);
        return ok ? 0 : 1;
    }
    const yuuka_dtype dtypes[] = {YUUKA_DTYPE_F16, YUUKA_DTYPE_Q8_0, YUUKA_DTYPE_Q4_K,
                                  YUUKA_DTYPE_Q5_K, YUUKA_DTYPE_Q6_K};
    const int64_t rows[] = {1, 4, 8, 16, 32, 64, 128, 256, 512};
    const struct {
        int64_t n_in;
        int64_t n_out;
    } shapes[] = {
        {2560, 9216}, {9216, 2560}, {2560, 8192},
    };
    bool ok = true;
    for (yuuka_dtype dtype : dtypes) {
        for (const auto & shape : shapes) {
            for (int64_t m : rows) {
                ok = run_shape(device, stream, event, dtype, shape.n_in, shape.n_out, m) && ok;
            }
        }
    }
    // Prefill tail shapes: every supported output-matrix dtype at the real
    // vocabulary width, plus two smaller widths that show the crossover.
    const yuuka_dtype lm_dtypes[] = {YUUKA_DTYPE_Q4_K, YUUKA_DTYPE_Q6_K,
                                     YUUKA_DTYPE_Q8_0};
    const int64_t lm_out[] = {512, 1024, 2048, 4096, 32768, 248320};
    for (yuuka_dtype dtype : lm_dtypes) {
        for (int64_t n_out : lm_out) {
            for (int64_t m : {1, 16}) {
                run_lm_head(device, stream, event, dtype, 2560, n_out, m);
            }
        }
    }
    yuuka_event_destroy(event);
    yuuka_stream_destroy(stream);
    yuuka_device_close(device);
    return ok ? 0 : 1;
}
