// prefill_sweep compares prefill matrix implementations on gfx1151:
// per-row GEMV, batched GEMV, custom rocWMMA GEMM, the rocBLAS route, and the
// dequant-plus-rocBLAS route for K-quant weights. Use --direct-mmq to
// isolate MMQ at the legacy model shapes, or --qwen4-direct-mmq to screen
// Qwen4 dense K-quant projections with the linked library's dispatch.

#include "yuuka_hip.h"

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

bool check(yuuka_status status, const char * what) {
    if (status == YUUKA_OK) return true;
    std::fprintf(stderr, "%s: %s\n", what, yuuka_last_error());
    return false;
}

bool alloc(yuuka_device * device, Buffer & b, uint64_t bytes) {
    b.bytes = bytes;
    return check(yuuka_buffer_alloc(device, bytes, &b.buf), "alloc");
}

void release(Buffer & b) {
    if (b.buf != nullptr) {
        yuuka_buffer_free(b.buf);
        b.buf = nullptr;
    }
}

uint64_t row_bytes(yuuka_dtype dtype, uint64_t n) {
    switch (dtype) {
        case YUUKA_DTYPE_F32: return n * 4;
        case YUUKA_DTYPE_F16: return n * 2;
        case YUUKA_DTYPE_Q8_0: return (n / 32) * 34;
        case YUUKA_DTYPE_Q4_K: return (n / 256) * 144;
        case YUUKA_DTYPE_Q5_K: return (n / 256) * 176;
        case YUUKA_DTYPE_Q6_K: return (n / 256) * 210;
        case YUUKA_DTYPE_IQ4_NL: return (n / 32) * 18;
        case YUUKA_DTYPE_IQ4_XS: return (n / 256) * 136;
        default: return 0;
    }
}

const char * dtype_name(yuuka_dtype dtype) {
    switch (dtype) {
        case YUUKA_DTYPE_F32: return "F32";
        case YUUKA_DTYPE_F16: return "F16";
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
        ok = check(yuuka_memcpy_h2d(wb.buf, weights.data(), weights.size()), "h2d w") &&
             check(yuuka_memcpy_h2d(xb.buf, x.data(), x.size() * 4), "h2d x");
    }

    yuuka_plan * plan = nullptr;
    if (ok) {
        ok = check(yuuka_plan_create(device, &plan), "plan create");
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
            if (!check(yuuka_plan_add(plan, &op), "add per-row gemv")) {
                ok = false;
                break;
            }
        }
    }

    std::vector<Result> results;
    auto wait_event = [&]() {
        ok = ok && check(yuuka_event_wait(event), "wait");
        return ok;
    };
    if (ok) {
        results.push_back(bench_rows(device, stream, event, plan, "row-gemv", 5, [&]() {
            ok = check(yuuka_plan_execute(plan, stream, 0, 0, 1, event), "row gemv");
        }, wait_event));
    }
    if (ok && rows <= 16) {
        results.push_back(bench_rows(device, stream, event, plan, "batch-gemv", 5, [&]() {
            ok = check(yuuka_gemv_batch(stream, ob.buf, xb.buf, wb.buf, n_in, n_out,
                                        rows, dtype, event), "batched gemv");
        }, wait_event));
    }
    if (ok && rows <= 16 && n_out >= 1024 && n_in % 256 == 0) {
        results.push_back(bench_rows(device, stream, event, plan, "lmhead", 5, [&]() {
            ok = check(yuuka_lm_head(stream, ob.buf, xb.buf, wb.buf, n_in, n_out,
                                     rows, dtype, event), "streaming projection");
        }, wait_event));
    }
    if (ok) {
        results.push_back(bench_rows(device, stream, event, plan, "wmma", 5, [&]() {
            ok = check(yuuka_gemm_wmma(stream, ob.buf, xb.buf, wb.buf, n_in, n_out,
                                        rows, dtype, event), "wmma");
        }, wait_event));
    }
    if (ok && dtype == YUUKA_DTYPE_F16) {
        results.push_back(bench_rows(device, stream, event, plan, "rocblas", 5, [&]() {
            ok = check(yuuka_cast_f32_to_f16(stream, x16.buf, xb.buf, n_in * rows, event),
                       "cast blas input") &&
                 check(yuuka_gemm_blas(stream, ob.buf, o16.buf, x16.buf, wb.buf, n_in,
                                       n_out, rows, event), "rocblas");
        }, wait_event));
    }
    if (ok && dtype == YUUKA_DTYPE_Q4_K && n_in == 2560 && n_out == 9216 &&
        rows >= 17 && rows < 128) {
        Buffer up;
        yuuka_plan * fused = nullptr;
        ok = alloc(device, up, weights.size()) &&
             check(yuuka_memcpy_h2d(up.buf, weights.data(), weights.size()), "h2d up") &&
             check(yuuka_plan_create(device, &fused), "SwiGLU plan create");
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
            ok = check(yuuka_plan_add(fused, &op), "SwiGLU plan add");
        }
        if (ok) {
            results.push_back(bench_rows(device, stream, event, fused, "swiglu", 5, [&]() {
                ok = check(yuuka_plan_execute(fused, stream, 0, 0, 1, event), "SwiGLU execute");
            }, wait_event));
        }
        if (fused != nullptr) yuuka_plan_destroy(fused);
        release(up);
    }
    // The K-quant route expands the packed matrix into FP16 on every call, so
    // the dequantization cost is part of the measured time.
    if (ok && kquant) {
        results.push_back(bench_rows(device, stream, event, plan, "blasq", 5, [&]() {
            ok = check(yuuka_dequant_f16(stream, w16.buf, wb.buf, n_in, n_out, dtype, event),
                       "dequantize blas weights") &&
                 check(yuuka_cast_f32_to_f16(stream, x16.buf, xb.buf, n_in * rows, event),
                       "cast blas input") &&
                 check(yuuka_gemm_blas(stream, ob.buf, o16.buf, x16.buf, w16.buf, n_in,
                                       n_out, rows, event), "quantized rocblas");
        }, wait_event));
    }
    // The MMQ route quantizes the activations on every call, so the Q8_1 pass is
    // part of the measured time.
    if (ok && kquant) {
        results.push_back(bench_rows(device, stream, event, plan, "mmq", 5, [&]() {
            ok = check(yuuka_quantize_q8_1(stream, qsb.buf, dsb.buf, xb.buf, n_in, rows,
                                           event), "quantize") &&
                 check(yuuka_gemm_mmq(stream, ob.buf, qsb.buf, dsb.buf, wb.buf, n_in, n_out,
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
              check(yuuka_memcpy_h2d(wb.buf, weights.data(), weights.size()), "h2d w") &&
              check(yuuka_memcpy_h2d(xb.buf, x.data(), x.size() * 4), "h2d x") &&
              check(yuuka_quantize_q8_1(stream, qs.buf, ds.buf, xb.buf, n_in, rows, event),
                    "quantize") &&
              check(yuuka_event_wait(event), "quantize wait");
    if (ok) {
        const auto result = bench_rows(device, stream, event, nullptr, "mmq", 9, [&]() {
            ok = check(yuuka_gemm_mmq(stream, ob.buf, qs.buf, ds.buf, wb.buf, n_in,
                                      n_out, rows, dtype, event), "mmq");
        }, [&]() { return ok && check(yuuka_event_wait(event), "mmq wait"); });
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
              check(yuuka_memcpy_h2d(wb.buf, weights.data(), weights.size()), "h2d w") &&
              check(yuuka_memcpy_h2d(xb.buf, x.data(), x.size() * 4), "h2d x") &&
              check(yuuka_quantize_q8_1(stream, qs.buf, ds.buf, xb.buf, n_in, rows, event),
                    "quantize") &&
              check(yuuka_event_wait(event), "quantize wait");

    const auto run_plan = [&](uint32_t path, const char * name, yuuka_buffer * out) {
        yuuka_plan * plan = nullptr;
        if (!check(yuuka_plan_create(device, &plan), "plan create")) {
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
        op.u[0] = YUUKA_DTYPE_Q8_0;
        op.u[1] = path;
        const bool added = check(yuuka_plan_add(plan, &op), name);
        Result result{name, 0, false};
        if (added) {
            result = bench_rows(device, stream, event, plan, name, 9, [&]() {
                ok = check(yuuka_plan_execute(plan, stream, 0, 0, 1, event), name);
            }, [&]() { return ok && check(yuuka_event_wait(event), "wait"); });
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
        ok = check(yuuka_memcpy_d2h(a.data(), ref.buf, elements * 4), "d2h mmq") &&
             check(yuuka_memcpy_d2h(b.data(), ob.buf, elements * 4), "d2h f16");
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

std::vector<uint8_t> load_bytes(const char * path, uint64_t expected) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::fprintf(stderr, "cannot open %s\n", path);
        std::exit(1);
    }
    const uint64_t size = static_cast<uint64_t>(ifs.tellg());
    if (expected != 0 && size != expected) {
        std::fprintf(stderr, "%s holds %llu bytes, expected %llu\n", path,
                     static_cast<unsigned long long>(size),
                     static_cast<unsigned long long>(expected));
        std::exit(1);
    }
    std::vector<uint8_t> data(size);
    ifs.seekg(0);
    ifs.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(size));
    return data;
}

// run_q6k_packed checks the predecoded Q6_K route against the GGUF-byte route
// bitwise and times both on the same Q8_1 activations.
bool run_q6k_packed(yuuka_device * device, yuuka_stream * stream, yuuka_event * event,
                    const char * weight_path, const char * packed_path,
                    int64_t n_in, int64_t n_out, int64_t rows) {
    constexpr uint64_t kTileBytes = 20480;
    const uint64_t weight_bytes = row_bytes(YUUKA_DTYPE_Q6_K, n_in) * uint64_t(n_out);
    const uint64_t packed_bytes =
        uint64_t(n_out / 128) * uint64_t(n_in / 128) * kTileBytes;
    const std::vector<uint8_t> weights = load_bytes(weight_path, weight_bytes);
    const std::vector<uint8_t> packed = load_bytes(packed_path, packed_bytes);
    std::vector<float> x(size_t(n_in * rows));
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = 0.001f * static_cast<float>(i % 97) - 0.04f;
    }
    Buffer wb, pb, xb, qs, ds, ref, cand;
    bool ok = alloc(device, wb, weights.size()) && alloc(device, pb, packed.size()) &&
              alloc(device, xb, x.size() * 4) && alloc(device, qs, x.size()) &&
              alloc(device, ds, x.size() / 32 * 8) &&
              alloc(device, ref, uint64_t(n_out * rows) * 4) &&
              alloc(device, cand, uint64_t(n_out * rows) * 4) &&
              check(yuuka_memcpy_h2d(wb.buf, weights.data(), weights.size()), "h2d w") &&
              check(yuuka_memcpy_h2d(pb.buf, packed.data(), packed.size()), "h2d packed") &&
              check(yuuka_memcpy_h2d(xb.buf, x.data(), x.size() * 4), "h2d x") &&
              check(yuuka_quantize_q8_1(stream, qs.buf, ds.buf, xb.buf, n_in, rows, event),
                    "quantize") &&
              check(yuuka_event_wait(event), "quantize wait");
    if (ok) {
        ok = check(yuuka_gemm_mmq(stream, ref.buf, qs.buf, ds.buf, wb.buf, n_in, n_out,
                                  rows, YUUKA_DTYPE_Q6_K, event), "mmq ref") &&
             check(yuuka_gemm_mmq_packed(stream, cand.buf, qs.buf, ds.buf, pb.buf, n_in,
                                         n_out, rows, event), "mmq packed") &&
             check(yuuka_event_wait(event), "compare wait");
    }
    if (ok) {
        const size_t elements = size_t(n_out * rows);
        std::vector<float> a(elements), b(elements);
        ok = check(yuuka_memcpy_d2h(a.data(), ref.buf, elements * 4), "d2h ref") &&
             check(yuuka_memcpy_d2h(b.data(), cand.buf, elements * 4), "d2h packed");
        if (ok) {
            size_t differ = 0;
            for (size_t i = 0; i < elements; ++i) {
                differ += std::memcmp(&a[i], &b[i], sizeof(float)) != 0;
            }
            std::printf("q6k-packed M=%lld: %zu/%zu values differ\n",
                        static_cast<long long>(rows), differ, elements);
            ok = differ == 0;
        }
    }
    if (ok) {
        double names[2] = {0.0, 0.0};
        const auto run = [&](bool use_packed) {
            return bench_rows(device, stream, event, nullptr,
                              use_packed ? "packed" : "mmq", 9, [&]() {
                ok = use_packed
                         ? check(yuuka_gemm_mmq_packed(stream, cand.buf, qs.buf, ds.buf,
                                                       pb.buf, n_in, n_out, rows, event),
                                 "mmq packed")
                         : check(yuuka_gemm_mmq(stream, ref.buf, qs.buf, ds.buf, wb.buf,
                                                n_in, n_out, rows, YUUKA_DTYPE_Q6_K, event),
                                 "mmq");
            }, [&]() { return ok && check(yuuka_event_wait(event), "wait"); });
        };
        const auto mmq = run(false);
        ok = ok && mmq.ok;
        const auto pk = run(true);
        ok = ok && pk.ok;
        if (ok) {
            names[0] = mmq.ms;
            names[1] = pk.ms;
            const double flops = 2.0 * double(n_in) * double(n_out) * double(rows);
            std::printf("q6k-packed M=%lld: gguf=%.6fms %.1fTF/s  packed=%.6fms "
                        "%.1fTF/s  ratio=%.3f\n",
                        static_cast<long long>(rows), names[0],
                        flops / (names[0] / 1000.0) / 1e12, names[1],
                        flops / (names[1] / 1000.0) / 1e12, names[1] / names[0]);
        }
    }
    release(cand);
    release(ref);
    release(ds);
    release(qs);
    release(xb);
    release(pb);
    release(wb);
    return ok;
}

std::vector<std::string> split_paths(const char * list) {
    std::vector<std::string> paths;
    std::string current;
    for (const char * p = list; *p != '\0'; ++p) {
        if (*p == ',') {
            if (!current.empty()) paths.push_back(current);
            current.clear();
        } else {
            current.push_back(*p);
        }
    }
    if (!current.empty()) paths.push_back(current);
    return paths;
}

// run_q6k_rotate times a pass over several real Q6_K tensors in layer order,
// which keeps each layer's weights out of L2 between visits.
bool run_q6k_rotate(yuuka_device * device, yuuka_stream * stream, yuuka_event * event,
                    const std::vector<std::string> & weight_paths,
                    const std::vector<std::string> & packed_paths,
                    int64_t n_in, int64_t n_out, int64_t rows) {
    constexpr uint64_t kTileBytes = 20480;
    if (weight_paths.empty() || weight_paths.size() != packed_paths.size()) {
        std::fprintf(stderr, "rotation needs matching weight and packed lists\n");
        return false;
    }
    const size_t layers = weight_paths.size();
    const uint64_t weight_bytes = row_bytes(YUUKA_DTYPE_Q6_K, n_in) * uint64_t(n_out);
    const uint64_t packed_bytes =
        uint64_t(n_out / 128) * uint64_t(n_in / 128) * kTileBytes;
    std::vector<std::vector<uint8_t>> weights(layers), packed(layers);
    for (size_t i = 0; i < layers; ++i) {
        weights[i] = load_bytes(weight_paths[i].c_str(), weight_bytes);
        packed[i] = load_bytes(packed_paths[i].c_str(), packed_bytes);
    }
    std::vector<float> x(size_t(n_in * rows));
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = 0.001f * static_cast<float>(i % 97) - 0.04f;
    }
    std::vector<Buffer> wb(layers), pb(layers);
    Buffer xb, qs, ds, ref, cand;
    bool ok = alloc(device, xb, x.size() * 4) && alloc(device, qs, x.size()) &&
              alloc(device, ds, x.size() / 32 * 8) &&
              alloc(device, ref, uint64_t(n_out * rows) * 4) &&
              alloc(device, cand, uint64_t(n_out * rows) * 4) &&
              check(yuuka_memcpy_h2d(xb.buf, x.data(), x.size() * 4), "h2d x");
    for (size_t i = 0; ok && i < layers; ++i) {
        ok = alloc(device, wb[i], weights[i].size()) &&
             alloc(device, pb[i], packed[i].size()) &&
             check(yuuka_memcpy_h2d(wb[i].buf, weights[i].data(), weights[i].size()),
                   "h2d w") &&
             check(yuuka_memcpy_h2d(pb[i].buf, packed[i].data(), packed[i].size()),
                   "h2d packed");
    }
    ok = ok && check(yuuka_quantize_q8_1(stream, qs.buf, ds.buf, xb.buf, n_in, rows, event),
                     "quantize") &&
         check(yuuka_event_wait(event), "quantize wait");
    const size_t elements = size_t(n_out * rows);
    std::vector<float> a(elements), b(elements);
    for (size_t i = 0; ok && i < layers; ++i) {
        ok = check(yuuka_gemm_mmq(stream, ref.buf, qs.buf, ds.buf, wb[i].buf, n_in, n_out,
                                  rows, YUUKA_DTYPE_Q6_K, event), "mmq ref") &&
             check(yuuka_gemm_mmq_packed(stream, cand.buf, qs.buf, ds.buf, pb[i].buf,
                                         n_in, n_out, rows, event), "mmq packed") &&
             check(yuuka_event_wait(event), "compare wait") &&
             check(yuuka_memcpy_d2h(a.data(), ref.buf, elements * 4), "d2h ref") &&
             check(yuuka_memcpy_d2h(b.data(), cand.buf, elements * 4), "d2h packed");
        if (!ok) break;
        size_t differ = 0;
        for (size_t j = 0; j < elements; ++j) {
            differ += std::memcmp(&a[j], &b[j], sizeof(float)) != 0;
        }
        std::printf("q6k-rotate layer %zu: %zu/%zu values differ\n", i, differ, elements);
        ok = differ == 0;
    }
    if (ok) {
        const auto pass = [&](bool use_packed) {
            ok = true;
            for (size_t i = 0; ok && i < layers; ++i) {
                ok = use_packed
                         ? check(yuuka_gemm_mmq_packed(stream, cand.buf, qs.buf, ds.buf,
                                                       pb[i].buf, n_in, n_out, rows, event),
                                 "mmq packed")
                         : check(yuuka_gemm_mmq(stream, ref.buf, qs.buf, ds.buf, wb[i].buf,
                                                n_in, n_out, rows, YUUKA_DTYPE_Q6_K, event),
                                 "mmq");
            }
            return ok && check(yuuka_event_wait(event), "pass wait");
        };
        const auto bench_pass = [&](bool use_packed) {
            for (int i = 0; i < 2; ++i) {
                if (!pass(use_packed)) return 0.0;
            }
            std::vector<double> samples;
            for (int i = 0; i < 5; ++i) {
                const auto start = Clock::now();
                if (!pass(use_packed)) return 0.0;
                samples.push_back(elapsed_ms(start, Clock::now()));
            }
            std::sort(samples.begin(), samples.end());
            return samples[2];
        };
        const double gguf = bench_pass(false);
        const double packed_ms = bench_pass(true);
        if (ok && gguf > 0.0 && packed_ms > 0.0) {
            std::printf("q6k-rotate layers=%zu M=%lld: gguf=%.6fms packed=%.6fms "
                        "ratio=%.3f\n",
                        layers, static_cast<long long>(rows), gguf, packed_ms,
                        packed_ms / gguf);
        }
    }
    for (size_t i = 0; i < layers; ++i) {
        release(pb[i]);
        release(wb[i]);
    }
    release(cand);
    release(ref);
    release(ds);
    release(qs);
    release(xb);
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
            ok = check(yuuka_memcpy_h2d(buffers[i].buf, data.data(), buffers[i].bytes),
                       "recurrent input");
        }
    }
    yuuka_plan * plans[2]{};
    const auto prepared = op.buf[13];
    for (int path = 0; path < 2 && ok; ++path) {
        op.buf[13] = path == 0 ? nullptr : prepared;
        ok = check(yuuka_plan_create(device, &plans[path]), "recurrent plan") &&
             check(yuuka_plan_add(plans[path], &op), "add recurrent chunk");
    }
    const std::vector<float> zeros(elements[1], 0.0f);
    std::vector<uint64_t> samples[2];
    for (int rep = 0; rep < 17 && ok; ++rep) {
        for (int i = 0; i < 2 && ok; ++i) {
            const int path = i ^ (rep % 2);
            uint64_t ns = 0, count = 0;
            uint32_t code = 0;
            ok = check(yuuka_memcpy_h2d(buffers[0].buf, zeros.data(), buffers[0].bytes),
                       "reset convolution state") &&
                 check(yuuka_memcpy_h2d(buffers[1].buf, zeros.data(), buffers[1].bytes),
                       "reset matrix state") &&
                 check(yuuka_plan_execute_profiled(plans[path], stream, 0, 0, 1,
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
              check(yuuka_memcpy_h2d(wb.buf, weights.data(), weights.size()), "h2d w") &&
              check(yuuka_memcpy_h2d(xb.buf, x.data(), x.size() * 4), "h2d x");
    yuuka_plan * plan = nullptr;
    if (ok) {
        ok = check(yuuka_plan_create(device, &plan), "plan create");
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
            if (!check(yuuka_plan_add(plan, &op), "add per-row gemv")) {
                ok = false;
                break;
            }
        }
    }
    auto wait_event = [&]() { return check(yuuka_event_wait(event), "wait"); };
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

uint16_t float_to_half(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000;
    const int32_t exp = int32_t((bits >> 23) & 0xff) - 127;
    const uint32_t mant = bits & 0x7fffff;
    if (exp > 15) return uint16_t(sign | 0x7c00);
    if (exp < -24) return uint16_t(sign);
    if (exp < -14) {
        const uint32_t shift = uint32_t(-exp - 14);
        const uint32_t full = mant | 0x800000;
        return uint16_t(sign | ((full + (1u << (shift + 12))) >> (shift + 13)));
    }
    uint32_t rounded = mant + 0x1000;
    int32_t e = exp;
    if (rounded & 0x800000) {
        rounded = 0;
        e++;
        if (e > 15) return uint16_t(sign | 0x7c00);
    }
    return uint16_t(sign | ((e + 15) << 10) | (rounded >> 13));
}

void put_half(uint8_t * dst, float value) {
    const uint16_t half = float_to_half(value);
    dst[0] = uint8_t(half & 0xff);
    dst[1] = uint8_t(half >> 8);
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
        }
    }
    return packed;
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
            ok = check(yuuka_memcpy_h2d(wb.buf, weights.data(), weights.size()),
                       "h2d dense sweep weights") &&
                 check(yuuka_memcpy_h2d(xb.buf, x.data(), x.size() * 4),
                       "h2d dense sweep x");
        }
        auto submit = [&]() {
            if (cell.dtype == YUUKA_DTYPE_F32) {
                return check(yuuka_gemm(stream, ob.buf, xb.buf, wb.buf, cell.n_in,
                                        cell.n_out, rows, YUUKA_DTYPE_F32, event),
                             "dense sweep gemm f32");
            }
            return check(yuuka_quantize_q8_1(stream, qsb.buf, dsb.buf, xb.buf,
                                             cell.n_in, rows, event),
                         "dense sweep quantize") &&
                   check(yuuka_gemm_mmq(stream, ob.buf, qsb.buf, dsb.buf, wb.buf,
                                        cell.n_in, cell.n_out, rows, cell.dtype,
                                        event),
                         "dense sweep gemm mmq");
        };
        auto wait = [&]() { return check(yuuka_event_wait(event), "dense sweep wait"); };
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
    const char * packed_weight = nullptr;
    const char * packed_tiles = nullptr;
    const char * rotate_weights = nullptr;
    const char * rotate_packed = nullptr;
    int64_t packed_n_in = 2560;
    int64_t packed_n_out = 10240;
    std::vector<int64_t> packed_rows = {347, 512};
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--moe-dense") == 0) {
            dense = true;
        } else if (std::strcmp(argv[i], "--direct-mmq") == 0) {
            direct = true;
        } else if (std::strcmp(argv[i], "--qwen4-direct-mmq") == 0) {
            qwen4_direct = true;
        } else if (std::strcmp(argv[i], "--sub128") == 0) {
            sub128 = true;
        } else if (std::strcmp(argv[i], "--q6k-packed") == 0 && i + 2 < argc) {
            packed_weight = argv[++i];
            packed_tiles = argv[++i];
        } else if (std::strcmp(argv[i], "--q6k-rotate") == 0 && i + 2 < argc) {
            rotate_weights = argv[++i];
            rotate_packed = argv[++i];
        } else if (std::strcmp(argv[i], "--n-in") == 0 && i + 1 < argc) {
            packed_n_in = std::strtoll(argv[++i], nullptr, 10);
        } else if (std::strcmp(argv[i], "--n-out") == 0 && i + 1 < argc) {
            packed_n_out = std::strtoll(argv[++i], nullptr, 10);
        } else if (std::strcmp(argv[i], "--rows") == 0 && i + 1 < argc) {
            packed_rows.clear();
            char * list = argv[++i];
            while (*list != '\0') {
                packed_rows.push_back(std::strtoll(list, &list, 10));
                if (*list == ',') ++list;
            }
        } else {
            std::fprintf(stderr, "usage: %s [--moe-dense] [--direct-mmq] "
                                 "[--qwen4-direct-mmq] [--sub128]\n"
                                 "       %s --q6k-packed <weights.bin> <packed.bin> "
                                 "[--rows 347,512]\n"
                                 "       %s --q6k-rotate <w1,w2,...> <p1,p2,...> "
                                 "[--rows 347,512]\n",
                         argc == 0 ? "prefill_sweep" : argv[0],
                         argc == 0 ? "prefill_sweep" : argv[0],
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
    if (!check(yuuka_stream_create(device, &stream), "stream") ||
        !check(yuuka_event_create(device, &event), "event")) {
        return 1;
    }
    if (rotate_weights != nullptr && rotate_packed != nullptr) {
        const std::vector<std::string> weight_paths = split_paths(rotate_weights);
        const std::vector<std::string> packed_paths = split_paths(rotate_packed);
        bool ok = true;
        for (int64_t rows : packed_rows) {
            ok = run_q6k_rotate(device, stream, event, weight_paths, packed_paths,
                                packed_n_in, packed_n_out, rows) && ok;
        }
        yuuka_event_destroy(event);
        yuuka_stream_destroy(stream);
        yuuka_device_close(device);
        return ok ? 0 : 1;
    }
    if (packed_weight != nullptr && packed_tiles != nullptr) {
        bool ok = true;
        for (int64_t rows : packed_rows) {
            ok = run_q6k_packed(device, stream, event, packed_weight, packed_tiles,
                                packed_n_in, packed_n_out, rows) && ok;
        }
        yuuka_event_destroy(event);
        yuuka_stream_destroy(stream);
        yuuka_device_close(device);
        return ok ? 0 : 1;
    }
    if (dense) {
        const int status = run_moe_dense_cells(device, stream, event);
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
