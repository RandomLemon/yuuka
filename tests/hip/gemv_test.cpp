#include "yuuka_hip.h"
#include "test_harness.h"
#include "host_ref.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace yuuka_ref;

float dot_bf16(const uint8_t * row, const float * x, int64_t n) {
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const uint32_t bits = (uint32_t(row[2 * i]) << 16) |
                              (uint32_t(row[2 * i + 1]) << 24);
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        sum += double(x[i]) * value;
    }
    return float(sum);
}

template <bool kExtraScales>
float dot_iq4(const uint8_t * row, const float * x, int64_t n) {
    constexpr int digit[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                1, 13, 25, 38, 53, 69, 89, 113};
    constexpr int block_values = kExtraScales ? 256 : 32;
    constexpr int block_bytes = kExtraScales ? 136 : 18;
    double sum = 0.0;
    for (int64_t j = 0; j < n; ++j) {
        const uint8_t * blk = row + (j / block_values) * block_bytes;
        float scale = half_to_float(uint16_t(blk[0] | (blk[1] << 8)));
        const int idx = int(j % 32);
        const uint8_t * digits = blk + 2;
        if constexpr (kExtraScales) {
            const int group = int(j % 256) / 32;
            const unsigned hi = blk[2] | (unsigned(blk[3]) << 8);
            const int lo = (blk[4 + group / 2] >> (4 * (group % 2))) & 15;
            scale *= float(lo + 16 * int((hi >> (2 * group)) & 3) - 32);
            digits = blk + 8 + group * 16;
        }
        const uint8_t packed = digits[idx % 16];
        sum += double(x[j]) * scale * digit[idx < 16 ? packed & 15 : packed >> 4];
    }
    return float(sum);
}

struct Case {
    const char * name;
    yuuka_dtype dtype;
    int row_bytes;
    float (*ref)(const uint8_t *, const float *, int64_t);
};

bool make_case(yuuka_dtype dtype, const char * name, int64_t n_in, Case & tc) {
    tc.name = name;
    tc.dtype = dtype;
    switch (dtype) {
        case YUUKA_DTYPE_F32: tc.row_bytes = int(n_in * 4); tc.ref = dot_f32; break;
        case YUUKA_DTYPE_BF16: tc.row_bytes = int(n_in * 2); tc.ref = dot_bf16; break;
        case YUUKA_DTYPE_IQ4_NL: tc.row_bytes = int(n_in / 32 * 18); tc.ref = dot_iq4<false>; break;
        case YUUKA_DTYPE_IQ4_XS: tc.row_bytes = int(n_in / 256 * 136); tc.ref = dot_iq4<true>; break;
        case YUUKA_DTYPE_F16: tc.row_bytes = int(n_in * 2); tc.ref = dot_f16; break;
        case YUUKA_DTYPE_Q4_0: tc.row_bytes = int(n_in / 32 * 18); tc.ref = dot_q4_0; break;
        case YUUKA_DTYPE_Q5_0: tc.row_bytes = int(n_in / 32 * 22); tc.ref = dot_q5_0; break;
        case YUUKA_DTYPE_Q8_0: tc.row_bytes = int(n_in / 32 * 34); tc.ref = dot_q8_0; break;
        case YUUKA_DTYPE_Q4_K: tc.row_bytes = int(n_in / 256 * 144); tc.ref = dot_q4_k; break;
        case YUUKA_DTYPE_Q5_K: tc.row_bytes = int(n_in / 256 * 176); tc.ref = dot_q5_k; break;
        case YUUKA_DTYPE_Q6_K: tc.row_bytes = int(n_in / 256 * 210); tc.ref = dot_q6_k; break;
        default: return false;
    }
    return true;
}

void fill_weights(uint8_t * base, yuuka_dtype dtype, int64_t n_in, std::mt19937 & rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    if (dtype == YUUKA_DTYPE_F32) {
        for (int64_t i = 0; i < n_in; ++i) {
            const float value = dist(rng) * 0.1f;
            std::memcpy(base + i * 4, &value, sizeof(value));
        }
    } else if (dtype == YUUKA_DTYPE_BF16) {
        for (int64_t i = 0; i < n_in; ++i) {
            const float value = dist(rng) * 0.1f;
            uint32_t bits;
            std::memcpy(&bits, &value, sizeof(bits));
            base[2 * i] = uint8_t(bits >> 16);
            base[2 * i + 1] = uint8_t(bits >> 24);
        }
    } else if (dtype == YUUKA_DTYPE_IQ4_NL || dtype == YUUKA_DTYPE_IQ4_XS) {
        const int block_values = dtype == YUUKA_DTYPE_IQ4_XS ? 256 : 32;
        const int block_bytes = dtype == YUUKA_DTYPE_IQ4_XS ? 136 : 18;
        for (int64_t b = 0; b < n_in / block_values; ++b) {
            uint8_t * blk = base + b * block_bytes;
            put_half(blk, dtype == YUUKA_DTYPE_IQ4_XS ? 0x1p-16f : 0x1p-12f);
            for (int i = 2; i < block_bytes; ++i) blk[i] = uint8_t(rng());
        }
    } else if (dtype == YUUKA_DTYPE_F16) {
        for (int64_t i = 0; i < n_in; ++i) put_half(base + i * 2, dist(rng) * 0.1f);
    } else if (dtype == YUUKA_DTYPE_Q4_0) {
        for (int64_t b = 0; b < n_in / 32; ++b) {
            uint8_t * blk = base + b * 18;
            put_half(blk, 0.03125f);
            for (int i = 0; i < 16; ++i) blk[2 + i] = uint8_t(rng() % 256);
        }
    } else if (dtype == YUUKA_DTYPE_Q5_0) {
        for (int64_t b = 0; b < n_in / 32; ++b) {
            uint8_t * blk = base + b * 22;
            put_half(blk, 0.03125f);
            for (int i = 0; i < 20; ++i) blk[2 + i] = uint8_t(rng() % 256);
        }
    } else if (dtype == YUUKA_DTYPE_Q8_0) {
        for (int64_t b = 0; b < n_in / 32; ++b) {
            uint8_t * blk = base + b * 34;
            put_half(blk, 0.03125f);
            for (int i = 0; i < 32; ++i) blk[2 + i] = uint8_t(rng() % 256);
        }
    } else if (dtype == YUUKA_DTYPE_Q4_K) {
        for (int64_t b = 0; b < n_in / 256; ++b) {
            uint8_t * blk = base + b * 144;
            put_half(blk, 0.02f);
            put_half(blk + 2, 0.01f);
            for (int i = 0; i < 12; ++i) blk[4 + i] = uint8_t(rng() % 256);
            for (int i = 0; i < 128; ++i) blk[16 + i] = uint8_t(rng() % 256);
        }
    } else if (dtype == YUUKA_DTYPE_Q5_K) {
        for (int64_t b = 0; b < n_in / 256; ++b) {
            uint8_t * blk = base + b * 176;
            put_half(blk, 0.02f);
            put_half(blk + 2, 0.01f);
            for (int i = 0; i < 12; ++i) blk[4 + i] = uint8_t(rng() % 256);
            for (int i = 0; i < 32; ++i) blk[16 + i] = uint8_t(rng() % 256);
            for (int i = 0; i < 128; ++i) blk[48 + i] = uint8_t(rng() % 256);
        }
    } else if (dtype == YUUKA_DTYPE_Q6_K) {
        for (int64_t b = 0; b < n_in / 256; ++b) {
            uint8_t * blk = base + b * 210;
            for (int i = 0; i < 128; ++i) blk[i] = uint8_t(rng() % 256);
            for (int i = 0; i < 64; ++i) blk[128 + i] = uint8_t(rng() % 256);
            for (int i = 0; i < 16; ++i) blk[192 + i] = uint8_t(rng() % 256);
            put_half(blk + 208, 0.01f);
        }
    }
}

} // namespace

bool run_case(yuuka_device * device, yuuka_stream * stream, yuuka_event * event,
              yuuka_dtype dtype, const char * name, int64_t n_in, int64_t n_out,
              std::mt19937 & rng) {
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::vector<float> x(static_cast<size_t>(n_in));
    for (float & value : x) value = xdist(rng);

    Case tc;
    if (!make_case(dtype, name, n_in, tc)) {
        return false;
    }

    std::vector<uint8_t> weights(static_cast<size_t>(tc.row_bytes) * n_out);
    std::vector<float> expected(n_out);
    for (int64_t row = 0; row < n_out; ++row) {
        uint8_t * base = weights.data() + row * tc.row_bytes;
        fill_weights(base, tc.dtype, n_in, rng);
        expected[row] = tc.ref(base, x.data(), n_in);
    }

    yuuka_buffer * wbuf = nullptr;
    yuuka_buffer * xbuf = nullptr;
    yuuka_buffer * obuf = nullptr;
    bool ok = check_status(yuuka_buffer_alloc(device, weights.size(), &wbuf), "alloc weights") &&
              check_status(yuuka_buffer_alloc(device, x.size() * 4, &xbuf), "alloc x") &&
              check_status(yuuka_buffer_alloc(device, n_out * 4, &obuf), "alloc out") &&
              check_status(yuuka_memcpy_h2d(wbuf, weights.data(), weights.size()), "h2d weights") &&
              check_status(yuuka_memcpy_h2d(xbuf, x.data(), x.size() * 4), "h2d x") &&
              check_status(yuuka_gemv(stream, obuf, xbuf, wbuf, n_in, n_out, tc.dtype, event), "gemv") &&
              check_status(yuuka_event_wait(event), "event wait");
    std::vector<float> got(n_out);
    ok = ok && check_status(yuuka_memcpy_d2h(got.data(), obuf, n_out * 4), "d2h");
    if (ok) {
        for (int64_t row = 0; row < n_out; ++row) {
            const float tolerance = 2e-3f * (1.0f + std::fabs(expected[row]));
            if (std::fabs(got[row] - expected[row]) > tolerance) {
                std::fprintf(stderr, "%s n_in=%lld n_out=%lld row %lld: got %.6f expected %.6f\n",
                             tc.name, static_cast<long long>(n_in),
                             static_cast<long long>(n_out),
                             static_cast<long long>(row), got[row], expected[row]);
                ok = false;
                break;
            }
        }
    }
    std::printf("%s n_in=%lld n_out=%lld: %s\n", tc.name,
                static_cast<long long>(n_in), static_cast<long long>(n_out),
                ok ? "ok" : "FAILED");
    yuuka_buffer_free(obuf);
    yuuka_buffer_free(xbuf);
    yuuka_buffer_free(wbuf);
    return ok;
}

bool run_batch_case(yuuka_device * device, yuuka_stream * stream, yuuka_event * event,
                    yuuka_dtype dtype, const char * name, int64_t n_in, int64_t n_out,
                    int64_t batch, std::mt19937 & rng) {
    Case tc;
    if (!make_case(dtype, name, n_in, tc)) {
        return false;
    }
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::vector<float> x(static_cast<size_t>(n_in) * batch);
    for (float & value : x) value = xdist(rng);

    std::vector<uint8_t> weights(static_cast<size_t>(tc.row_bytes) * n_out);
    for (int64_t row = 0; row < n_out; ++row) {
        fill_weights(weights.data() + row * tc.row_bytes, tc.dtype, n_in, rng);
    }
    std::vector<float> expected(static_cast<size_t>(n_out) * batch);
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t row = 0; row < n_out; ++row) {
            expected[b * n_out + row] = tc.ref(
                weights.data() + row * tc.row_bytes, x.data() + b * n_in, n_in);
        }
    }

    yuuka_buffer * wbuf = nullptr;
    yuuka_buffer * xbuf = nullptr;
    yuuka_buffer * obuf = nullptr;
    bool ok = check_status(yuuka_buffer_alloc(device, weights.size(), &wbuf), "alloc batch weights") &&
              check_status(yuuka_buffer_alloc(device, x.size() * 4, &xbuf), "alloc batch x") &&
              check_status(yuuka_buffer_alloc(device, expected.size() * 4, &obuf), "alloc batch out") &&
              check_status(yuuka_memcpy_h2d(wbuf, weights.data(), weights.size()), "h2d batch weights") &&
              check_status(yuuka_memcpy_h2d(xbuf, x.data(), x.size() * 4), "h2d batch x") &&
              check_status(yuuka_gemv_batch(stream, obuf, xbuf, wbuf, n_in, n_out, batch, tc.dtype, event),
                    "gemv batch") &&
              check_status(yuuka_event_wait(event), "batch event wait");
    std::vector<float> got(expected.size());
    ok = ok && check_status(yuuka_memcpy_d2h(got.data(), obuf, got.size() * 4), "d2h batch");
    if (ok) {
        for (size_t i = 0; i < expected.size(); ++i) {
            const float tolerance = 2e-3f * (1.0f + std::fabs(expected[i]));
            if (std::fabs(got[i] - expected[i]) > tolerance) {
                std::fprintf(stderr, "%s n_in=%lld n_out=%lld batch=%lld index %zu: "
                             "got %.6f expected %.6f\n",
                             tc.name, static_cast<long long>(n_in),
                             static_cast<long long>(n_out), static_cast<long long>(batch),
                             i, got[i], expected[i]);
                ok = false;
                break;
            }
        }
    }
    std::printf("%s n_in=%lld n_out=%lld batch=%lld: %s\n", tc.name,
                static_cast<long long>(n_in), static_cast<long long>(n_out),
                static_cast<long long>(batch), ok ? "ok" : "FAILED");
    yuuka_buffer_free(obuf);
    yuuka_buffer_free(xbuf);
    yuuka_buffer_free(wbuf);
    return ok;
}

// run_stream_case checks the streaming channel-parallel matvec, which the
// decode graph selects for every shape the dispatch rule covers.
// It compares one row block against the host dot product and against the
// per-row GEMV on the same weights, so a change of summation order is the only
// source of difference.
bool run_stream_case(yuuka_device * device, yuuka_stream * stream,
                     yuuka_event * event, yuuka_dtype dtype, const char * name,
                     int64_t n_in, int64_t n_out, std::mt19937 & rng) {
    if (n_in % 256 != 0) {
        std::fprintf(stderr, "streaming case %s n_in=%lld is not a K step\n", name,
                     static_cast<long long>(n_in));
        return false;
    }
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::vector<float> x(static_cast<size_t>(n_in));
    for (float & value : x) value = xdist(rng);

    Case tc;
    if (!make_case(dtype, name, n_in, tc)) {
        return false;
    }
    std::vector<uint8_t> weights(static_cast<size_t>(tc.row_bytes) * n_out);
    std::vector<float> expected(n_out);
    for (int64_t row = 0; row < n_out; ++row) {
        uint8_t * base = weights.data() + row * tc.row_bytes;
        fill_weights(base, tc.dtype, n_in, rng);
        expected[row] = tc.ref(base, x.data(), n_in);
    }

    yuuka_buffer * wbuf = nullptr;
    yuuka_buffer * xbuf = nullptr;
    yuuka_buffer * obuf = nullptr;
    yuuka_buffer * rbuf = nullptr;
    bool ok = check_status(yuuka_buffer_alloc(device, weights.size(), &wbuf), "alloc weights") &&
              check_status(yuuka_buffer_alloc(device, x.size() * 4, &xbuf), "alloc x") &&
              check_status(yuuka_buffer_alloc(device, n_out * 4, &obuf), "alloc out") &&
              check_status(yuuka_buffer_alloc(device, n_out * 4, &rbuf), "alloc per-row out") &&
              check_status(yuuka_memcpy_h2d(wbuf, weights.data(), weights.size()), "h2d weights") &&
              check_status(yuuka_memcpy_h2d(xbuf, x.data(), x.size() * 4), "h2d x");
    if (ok) {
        yuuka_plan * stream_plan = nullptr;
        yuuka_plan * row_plan = nullptr;
        ok = check_status(yuuka_plan_create(device, &stream_plan), "stream plan") &&
             check_status(yuuka_plan_create(device, &row_plan), "row plan");
        if (ok) {
            yuuka_op op{};
            op.code = YUUKA_OP_LM_HEAD;
            op.buf[0] = wbuf;
            op.buf[1] = xbuf;
            op.buf[2] = obuf;
            op.n[0] = static_cast<uint64_t>(n_in);
            op.n[1] = static_cast<uint64_t>(n_out);
            op.n[2] = 1;
            op.u[0] = static_cast<uint32_t>(tc.dtype);
            ok = check_status(yuuka_plan_add(stream_plan, &op), "add streaming op");
            yuuka_op row_op{};
            row_op.code = YUUKA_OP_GEMV;
            row_op.buf[0] = wbuf;
            row_op.buf[1] = xbuf;
            row_op.buf[2] = rbuf;
            row_op.n[0] = static_cast<uint64_t>(n_in);
            row_op.n[1] = static_cast<uint64_t>(n_out);
            row_op.u[0] = static_cast<uint32_t>(tc.dtype);
            ok = ok && check_status(yuuka_plan_add(row_plan, &row_op), "add per-row op");
            ok = ok && check_status(yuuka_plan_execute(stream_plan, stream, 0, 0, 1, event),
                             "execute streaming") &&
                 check_status(yuuka_event_wait(event), "streaming event wait") &&
                 check_status(yuuka_plan_execute(row_plan, stream, 0, 0, 1, event),
                       "execute per-row") &&
                 check_status(yuuka_event_wait(event), "per-row event wait");
        }
        if (stream_plan != nullptr) yuuka_plan_destroy(stream_plan);
        if (row_plan != nullptr) yuuka_plan_destroy(row_plan);
    }
    std::vector<float> got(n_out);
    std::vector<float> got_row(n_out);
    ok = ok && check_status(yuuka_memcpy_d2h(got.data(), obuf, n_out * 4), "d2h") &&
         check_status(yuuka_memcpy_d2h(got_row.data(), rbuf, n_out * 4), "d2h per-row");
    float worst_ref = 0.0f;
    float worst_row = 0.0f;
    if (ok) {
        for (int64_t row = 0; row < n_out; ++row) {
            const float tolerance = 2e-3f * (1.0f + std::fabs(expected[row]));
            const float ref_diff = std::fabs(got[row] - expected[row]);
            const float row_diff = std::fabs(got[row] - got_row[row]);
            worst_ref = std::max(worst_ref, ref_diff);
            worst_row = std::max(worst_row, row_diff);
            if (ref_diff > tolerance) {
                std::fprintf(stderr, "%s n_in=%lld n_out=%lld row %lld: got %.6f"
                             " expected %.6f\n", tc.name,
                             static_cast<long long>(n_in), static_cast<long long>(n_out),
                             static_cast<long long>(row), got[row], expected[row]);
                ok = false;
                break;
            }
        }
    }
    std::printf("%s n_in=%lld n_out=%lld streaming: %s (max |ref| %.3g,"
                " max |per-row| %.3g)\n", tc.name,
                static_cast<long long>(n_in), static_cast<long long>(n_out),
                ok ? "ok" : "FAILED", worst_ref, worst_row);
    yuuka_buffer_free(rbuf);
    yuuka_buffer_free(obuf);
    yuuka_buffer_free(xbuf);
    yuuka_buffer_free(wbuf);
    return ok;
}

// run_int8_case checks the int8 decode matvec. It
// quantizes the activation with YUUKA_OP_QUANT_Q8_1 and compares the int8 result
// against the FP32 streaming kernel on the same weights, which isolates the
// arithmetic against an independent reference: the test downloads the Q8_1
// digits and block scales the quantizer wrote, rebuilds the quantized activation
// row, and dots it with the dequantized weights through the same host reference
// the other cells use. That reference is exact, so the tolerance only covers the
// association order of the per-block scale application (1e-3 relative). The
// quantization error itself is a property of Q8_1, not of the kernel, and is
// reported separately as the difference against the FP32 route.
bool run_int8_case(yuuka_device * device, yuuka_stream * stream,
                   yuuka_event * event, yuuka_dtype dtype, const char * name,
                   int64_t n_in, int64_t n_out, std::mt19937 & rng) {
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::vector<float> x(static_cast<size_t>(n_in));
    for (float & value : x) value = xdist(rng);
    Case tc;
    if (!make_case(dtype, name, n_in, tc)) {
        return false;
    }
    std::vector<uint8_t> weights(static_cast<size_t>(tc.row_bytes) * n_out);
    for (int64_t row = 0; row < n_out; ++row) {
        fill_weights(weights.data() + row * tc.row_bytes, tc.dtype, n_in, rng);
    }

    yuuka_buffer * wbuf = nullptr;
    yuuka_buffer * xbuf = nullptr;
    yuuka_buffer * qsbuf = nullptr;
    yuuka_buffer * dsbuf = nullptr;
    yuuka_buffer * refbuf = nullptr;
    yuuka_buffer * int8buf = nullptr;
    bool ok = check_status(yuuka_buffer_alloc(device, weights.size(), &wbuf), "alloc weights") &&
              check_status(yuuka_buffer_alloc(device, x.size() * 4, &xbuf), "alloc x") &&
              check_status(yuuka_buffer_alloc(device, n_in, &qsbuf), "alloc q8 digits") &&
              check_status(yuuka_buffer_alloc(device, (n_in / 32) * 8, &dsbuf), "alloc q8 scales") &&
              check_status(yuuka_buffer_alloc(device, n_out * 4, &refbuf), "alloc ref") &&
              check_status(yuuka_buffer_alloc(device, n_out * 4, &int8buf), "alloc int8") &&
              check_status(yuuka_memcpy_h2d(wbuf, weights.data(), weights.size()), "h2d weights") &&
              check_status(yuuka_memcpy_h2d(xbuf, x.data(), x.size() * 4), "h2d x");
    if (ok) {
        yuuka_plan * ref_plan = nullptr;
        yuuka_plan * int8_plan = nullptr;
        ok = check_status(yuuka_plan_create(device, &ref_plan), "ref plan") &&
             check_status(yuuka_plan_create(device, &int8_plan), "int8 plan");
        if (ok) {
            yuuka_op quant{};
            quant.code = YUUKA_OP_QUANT_Q8_1;
            quant.buf[0] = xbuf;
            quant.buf[1] = qsbuf;
            quant.buf[2] = dsbuf;
            quant.n[0] = static_cast<uint64_t>(n_in);
            quant.n[1] = 1;
            ok = check_status(yuuka_plan_add(int8_plan, &quant), "add quantize");
            yuuka_op ref{};
            ref.code = YUUKA_OP_LM_HEAD;
            ref.buf[0] = wbuf;
            ref.buf[1] = xbuf;
            ref.buf[2] = refbuf;
            ref.n[0] = static_cast<uint64_t>(n_in);
            ref.n[1] = static_cast<uint64_t>(n_out);
            ref.n[2] = 1;
            ref.u[0] = static_cast<uint32_t>(tc.dtype);
            ok = ok && check_status(yuuka_plan_add(ref_plan, &ref), "add fp32 reference");
            yuuka_op i8{};
            i8.code = YUUKA_OP_GEMV_Q8_1;
            i8.buf[0] = wbuf;
            i8.buf[1] = qsbuf;
            i8.buf[2] = dsbuf;
            i8.buf[3] = int8buf;
            i8.n[0] = static_cast<uint64_t>(n_in);
            i8.n[1] = static_cast<uint64_t>(n_out);
            i8.u[0] = static_cast<uint32_t>(tc.dtype);
            ok = ok && check_status(yuuka_plan_add(int8_plan, &i8), "add int8 op");
            ok = ok && check_status(yuuka_plan_execute(ref_plan, stream, 0, 0, 1, event),
                             "execute reference") &&
                 check_status(yuuka_event_wait(event), "reference event wait") &&
                 check_status(yuuka_plan_execute(int8_plan, stream, 0, 0, 1, event),
                       "execute int8") &&
                 check_status(yuuka_event_wait(event), "int8 event wait");
        }
        if (ref_plan != nullptr) yuuka_plan_destroy(ref_plan);
        if (int8_plan != nullptr) yuuka_plan_destroy(int8_plan);
    }
    std::vector<float> ref_out(n_out);
    std::vector<float> int8_out(n_out);
    std::vector<int8_t> digits(static_cast<size_t>(n_in));
    std::vector<float> scales(static_cast<size_t>(n_in / 32) * 2);
    ok = ok && check_status(yuuka_memcpy_d2h(ref_out.data(), refbuf, n_out * 4), "d2h ref") &&
         check_status(yuuka_memcpy_d2h(int8_out.data(), int8buf, n_out * 4), "d2h int8") &&
         check_status(yuuka_memcpy_d2h(digits.data(), qsbuf, n_in), "d2h digits") &&
         check_status(yuuka_memcpy_d2h(scales.data(), dsbuf, (n_in / 32) * 8), "d2h scales");
    // Rebuild the activation the kernel actually multiplies: block scale times
    // digit, exactly as the quantizer wrote them.
    std::vector<float> xq(static_cast<size_t>(n_in));
    for (int64_t i = 0; i < n_in; ++i) {
        xq[i] = scales[(i / 32) * 2] * static_cast<float>(digits[i]);
    }
    float worst = 0.0f;
    float worst_quant = 0.0f;
    if (ok) {
        for (int64_t row = 0; row < n_out; ++row) {
            const float want = tc.ref(weights.data() + row * tc.row_bytes, xq.data(), n_in);
            const float tolerance = 1e-3f * (1.0f + std::fabs(want));
            const float diff = std::fabs(int8_out[row] - want);
            worst = std::max(worst, diff / (1.0f + std::fabs(want)));
            worst_quant = std::max(worst_quant,
                                   std::fabs(int8_out[row] - ref_out[row]) /
                                       (1.0f + std::fabs(ref_out[row])));
            if (diff > tolerance) {
                std::fprintf(stderr, "%s n_in=%lld n_out=%lld row %lld: int8 %.6f"
                             " reference %.6f (fp32 route %.6f)\n", tc.name,
                             static_cast<long long>(n_in), static_cast<long long>(n_out),
                             static_cast<long long>(row), int8_out[row], want,
                             ref_out[row]);
                ok = false;
                break;
            }
        }
    }
    std::printf("%s n_in=%lld n_out=%lld int8: %s (worst %.3g vs quantized reference,"
                " %.3g vs fp32 route)\n", tc.name, static_cast<long long>(n_in),
                static_cast<long long>(n_out), ok ? "ok" : "FAILED", worst,
                worst_quant);
    yuuka_buffer_free(int8buf);
    yuuka_buffer_free(refbuf);
    yuuka_buffer_free(dsbuf);
    yuuka_buffer_free(qsbuf);
    yuuka_buffer_free(xbuf);
    yuuka_buffer_free(wbuf);
    return ok;
}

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
    bool ok = true;
    const int64_t q8_widths[] = {32, 96, 160, 544};
    const int64_t k_widths[] = {256, 512, 768};
    ok = ok && run_case(device, stream, event, YUUKA_DTYPE_F32, "F32", 37, 1, rng);
    ok = ok && run_case(device, stream, event, YUUKA_DTYPE_F32, "F32", 35, 7, rng);
    ok = ok && run_case(device, stream, event, YUUKA_DTYPE_F16, "F16", 35, 1, rng);
    ok = ok && run_case(device, stream, event, YUUKA_DTYPE_F16, "F16", 37, 7, rng);
    ok = ok && run_case(device, stream, event, YUUKA_DTYPE_F16, "F16", 512, 17, rng);
    const struct {
        yuuka_dtype dtype;
        const char * name;
        int64_t width;
    } added[] = {
        {YUUKA_DTYPE_BF16, "BF16", 320}, {YUUKA_DTYPE_BF16, "BF16", 2560},
        {YUUKA_DTYPE_IQ4_NL, "IQ4_NL", 640}, {YUUKA_DTYPE_IQ4_XS, "IQ4_XS", 2560},
    };
    for (const auto & item : added) {
        ok = run_case(device, stream, event, item.dtype, item.name, item.width, 19, rng) && ok;
        ok = run_batch_case(device, stream, event, item.dtype, item.name,
                            item.width, 19, 3, rng) && ok;
    }
    for (int64_t width : q8_widths) {
        ok = ok && run_case(device, stream, event, YUUKA_DTYPE_Q4_0, "Q4_0", width, 1, rng);
        ok = ok && run_case(device, stream, event, YUUKA_DTYPE_Q4_0, "Q4_0", width, 17, rng);
        ok = ok && run_case(device, stream, event, YUUKA_DTYPE_Q5_0, "Q5_0", width, 1, rng);
        ok = ok && run_case(device, stream, event, YUUKA_DTYPE_Q5_0, "Q5_0", width, 17, rng);
        ok = ok && run_case(device, stream, event, YUUKA_DTYPE_Q8_0, "Q8_0", width, 1, rng);
        ok = ok && run_case(device, stream, event, YUUKA_DTYPE_Q8_0, "Q8_0", width, 17, rng);
    }
    for (int64_t width : k_widths) {
        ok = ok && run_case(device, stream, event, YUUKA_DTYPE_Q4_K, "Q4_K", width, 1, rng);
        ok = ok && run_case(device, stream, event, YUUKA_DTYPE_Q4_K, "Q4_K", width, 17, rng);
        ok = ok && run_case(device, stream, event, YUUKA_DTYPE_Q5_K, "Q5_K", width, 17, rng);
        ok = ok && run_case(device, stream, event, YUUKA_DTYPE_Q6_K, "Q6_K", width, 17, rng);
    }

    // The batched GEMV path reuses each packed weight element across rows and
    // must match the reference for every dtype and every measured batch class.
    // Large-K shapes cover the prompt prefill down projection.
    const int64_t batches[] = {1, 2, 3, 4, 8, 16};
    for (int64_t batch : batches) {
        ok = ok && run_batch_case(device, stream, event,
                                  YUUKA_DTYPE_F32, "F32", 37, 17, batch, rng);
        ok = ok && run_batch_case(device, stream, event,
                                  YUUKA_DTYPE_F16, "F16", 37, 17, batch, rng);
        ok = ok && run_batch_case(device, stream, event,
                                  YUUKA_DTYPE_Q4_0, "Q4_0", 96, 17, batch, rng);
        ok = ok && run_batch_case(device, stream, event,
                                  YUUKA_DTYPE_Q5_0, "Q5_0", 96, 17, batch, rng);
        ok = ok && run_batch_case(device, stream, event,
                                  YUUKA_DTYPE_Q8_0, "Q8_0", 96, 17, batch, rng);
        ok = ok && run_batch_case(device, stream, event,
                                  YUUKA_DTYPE_Q4_K, "Q4_K", 512, 17, batch, rng);
        ok = ok && run_batch_case(device, stream, event,
                                  YUUKA_DTYPE_Q5_K, "Q5_K", 256, 17, batch, rng);
        ok = ok && run_batch_case(device, stream, event,
                                  YUUKA_DTYPE_Q6_K, "Q6_K", 768, 17, batch, rng);
    }
    ok = ok && run_batch_case(device, stream, event, YUUKA_DTYPE_Q4_K,
                              "Q4_K large-K", 9216, 2560, 2, rng);
    ok = ok && run_batch_case(device, stream, event, YUUKA_DTYPE_Q4_K,
                              "Q4_K large-K", 9216, 2560, 8, rng);
    ok = ok && run_batch_case(device, stream, event, YUUKA_DTYPE_Q6_K,
                              "Q6_K large-K", 9216, 2560, 2, rng);

    // The streaming family serves the whole decode matvec set, so it is checked
    // for every dtype, at the K-step widths the model uses, at output counts
    // that leave a partial final block, and against the per-row GEMV.
    const int64_t stream_widths[] = {256, 512, 768, 2560};
    const int64_t stream_outputs[] = {1, 5, 33, 129, 1024};
    const struct { yuuka_dtype dtype; const char * name; } stream_dtypes[] = {
        {YUUKA_DTYPE_F32, "F32"}, {YUUKA_DTYPE_F16, "F16"},
        {YUUKA_DTYPE_Q4_0, "Q4_0"}, {YUUKA_DTYPE_Q5_0, "Q5_0"},
        {YUUKA_DTYPE_Q8_0, "Q8_0"}, {YUUKA_DTYPE_Q4_K, "Q4_K"},
        {YUUKA_DTYPE_Q5_K, "Q5_K"}, {YUUKA_DTYPE_Q6_K, "Q6_K"},
    };
    for (const auto & item : stream_dtypes) {
        for (int64_t width : stream_widths) {
            for (int64_t outputs : stream_outputs) {
                ok = ok && run_stream_case(device, stream, event, item.dtype,
                                           item.name, width, outputs, rng);
            }
        }
    }

    // The int8 route covers the K-quants and Q8_0 at one row; it is compared
    // against the FP32 streaming kernel on the same digits' worth of weights.
    const int64_t int8_widths[] = {256, 512, 2560};
    const int64_t int8_outputs[] = {1, 33, 129};
    const struct { yuuka_dtype dtype; const char * name; } int8_dtypes[] = {
        {YUUKA_DTYPE_Q4_K, "Q4_K"}, {YUUKA_DTYPE_Q5_K, "Q5_K"},
        {YUUKA_DTYPE_Q6_K, "Q6_K"}, {YUUKA_DTYPE_Q8_0, "Q8_0"},
    };
    for (const auto & item : int8_dtypes) {
        for (int64_t width : int8_widths) {
            for (int64_t outputs : int8_outputs) {
                ok = ok && run_int8_case(device, stream, event, item.dtype, item.name,
                                         width, outputs, rng);
            }
        }
    }

    yuuka_buffer * dummy = nullptr;
    if (ok && check_status(yuuka_buffer_alloc(device, 4, &dummy), "alloc dummy")) {
        const struct { yuuka_dtype dtype; uint64_t width; } invalid[] = {
            {YUUKA_DTYPE_Q4_0, 33}, {YUUKA_DTYPE_Q5_0, 33},
            {YUUKA_DTYPE_Q4_K, 100}, {YUUKA_DTYPE_Q5_K, 100},
            {YUUKA_DTYPE_Q6_K, 100}, {YUUKA_DTYPE_Q8_0, 33},
        };
        for (const auto & item : invalid) {
            if (yuuka_gemv(stream, dummy, dummy, dummy, item.width, 1, item.dtype, nullptr) !=
                YUUKA_ERR_UNSUPPORTED) {
                std::fprintf(stderr, "invalid width %llu for dtype %u was not rejected\n",
                             static_cast<unsigned long long>(item.width), item.dtype);
                ok = false;
            }
        }
        if (yuuka_gemv(stream, dummy, dummy, dummy, 32, UINT64_MAX / 8,
                       YUUKA_DTYPE_Q8_0, nullptr) != YUUKA_ERR_INVALID_ARGUMENT) {
            std::fprintf(stderr, "overflowing output width was not rejected\n");
            ok = false;
        }
        // A width that is not a K step cannot be served by the streaming family;
        // the plan must reject it so dispatch falls back to the per-row GEMV.
        for (uint64_t width : {32ull, 288ull, 544ull}) {
            yuuka_plan * plan = nullptr;
            if (!check_status(yuuka_plan_create(device, &plan), "plan create")) break;
            yuuka_op op{};
            op.code = YUUKA_OP_LM_HEAD;
            op.buf[0] = dummy;
            op.buf[1] = dummy;
            op.buf[2] = dummy;
            op.n[0] = width;
            op.n[1] = 4;
            op.n[2] = 1;
            op.u[0] = YUUKA_DTYPE_Q8_0;
            if (yuuka_plan_add(plan, &op) == YUUKA_OK) {
                std::fprintf(stderr, "streaming width %llu that is not a K step was"
                             " accepted\n", static_cast<unsigned long long>(width));
                ok = false;
            }
            yuuka_plan_destroy(plan);
        }

        // Plan construction must reject unsupported dtype/shape combinations
        // instead of submitting a silent no-op.
        yuuka_plan * plan = nullptr;
        if (ok && check_status(yuuka_plan_create(device, &plan), "plan create")) {
            yuuka_op op{};
            op.code = YUUKA_OP_GEMV;
            op.buf[0] = dummy;
            op.buf[1] = dummy;
            op.buf[2] = dummy;
            op.n[0] = 256;
            op.n[1] = 1;
            op.u[0] = 100; /* No device kernel or block layout. */
            if (yuuka_plan_add(plan, &op) != YUUKA_ERR_UNSUPPORTED) {
                std::fprintf(stderr, "unsupported plan dtype was not rejected\n");
                ok = false;
            }
            op.u[0] = YUUKA_DTYPE_Q4_K;
            op.n[0] = 100;
            if (yuuka_plan_add(plan, &op) != YUUKA_ERR_UNSUPPORTED) {
                std::fprintf(stderr, "misaligned plan width was not rejected\n");
                ok = false;
            }
            op.code = YUUKA_OP_GEMV;
            op.route = YUUKA_ROUTE_GEMV_BATCH;
            op.u[0] = YUUKA_DTYPE_Q8_0;
            op.n[0] = 32;
            op.n[2] = 17;
            if (yuuka_plan_add(plan, &op) != YUUKA_ERR_INVALID_ARGUMENT) {
                std::fprintf(stderr, "batch 17 plan op was not rejected\n");
                ok = false;
            }
            op.n[2] = 1;
            op.buf[0] = nullptr;
            if (yuuka_plan_add(plan, &op) != YUUKA_ERR_INVALID_ARGUMENT) {
                std::fprintf(stderr, "null plan weight buffer was not rejected\n");
                ok = false;
            }
            op.buf[0] = dummy;
            if (yuuka_plan_add(plan, &op) != YUUKA_ERR_INVALID_ARGUMENT) {
                std::fprintf(stderr, "undersized plan weight buffer was not rejected\n");
                ok = false;
            }
            yuuka_plan_destroy(plan);
        }

        yuuka_buffer * vw = nullptr;
        yuuka_buffer * vx = nullptr;
        yuuka_buffer * vo = nullptr;
        plan = nullptr;
        if (check_status(yuuka_buffer_alloc(device, 34, &vw), "alloc valid w") &&
            check_status(yuuka_buffer_alloc(device, 32 * 4, &vx), "alloc valid x") &&
            check_status(yuuka_buffer_alloc(device, 4, &vo), "alloc valid out") &&
            check_status(yuuka_plan_create(device, &plan), "valid plan create")) {
            yuuka_op op{};
            op.code = YUUKA_OP_GEMV;
            op.buf[0] = vw;
            op.buf[1] = vx;
            op.buf[2] = vo;
            op.n[0] = 32;
            op.n[1] = 1;
            op.u[0] = YUUKA_DTYPE_Q8_0;
            if (yuuka_plan_add(plan, &op) != YUUKA_OK) {
                std::fprintf(stderr, "valid plan op was rejected: %s\n", yuuka_last_error());
                ok = false;
            }
            yuuka_plan_destroy(plan);
        }
        yuuka_buffer_free(vo);
        yuuka_buffer_free(vx);
        yuuka_buffer_free(vw);
        yuuka_buffer_free(dummy);
    }
    yuuka_event_destroy(event);
    yuuka_stream_destroy(stream);
    yuuka_device_close(device);
    return ok ? 0 : 1;
}
