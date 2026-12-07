// Pins the wide F16 WMMA dense prefill GEMM (YUUKA_GEMM_PATH_F16_128) against
// an independent host reference over the same decoded weights and activations.
//
// The route decodes Q8_0/BF16/F16 weights to F16 in shared memory and rounds the
// FP32 activation tile to F16, so the reference dequantizes the same packed
// bytes in FP32, rounds each weight and activation to F16, and accumulates the
// F16 products in F32. The kernel uses 16x16x16 WMMA with a different
// accumulation order than the sequential reference, so the tolerance is the
// F32 summation-order spread rather than a quantization allowance. The test
// covers the minimum 128-row tile, partial tiles, K/N tile boundaries, all
// three dtypes, and a deterministic rerun.

#include "yuuka_hip.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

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
};

int setup(context & ctx) {
    if (yuuka_device_open(0, &ctx.device) != YUUKA_OK) {
        return 77;
    }
    CHECK_STATUS(yuuka_stream_create(ctx.device, &ctx.stream));
    return 0;
}

void teardown(context & ctx) {
    if (ctx.stream != nullptr) yuuka_stream_destroy(ctx.stream);
    if (ctx.device != nullptr) yuuka_device_close(ctx.device);
}

float half_to_float(uint16_t h) {
    const bool negative = (h & 0x8000u) != 0;
    const int exponent = (h >> 10) & 0x1F;
    const int mantissa = h & 0x3FF;
    if (exponent == 0x1F) {
        return negative ? -INFINITY : INFINITY;
    }
    const double value = exponent == 0 ? std::ldexp(double(mantissa), -24)
                                      : std::ldexp(double(mantissa | 0x400), exponent - 25);
    return float(negative ? -value : value);
}

uint16_t float_to_half(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exponent = int32_t((bits >> 23) & 0xFF) - 127;
    const uint32_t mantissa = bits & 0x7FFFFFu;
    if (exponent > 15) {
        return uint16_t(sign | 0x7C00u);
    }
    if (exponent < -24) {
        return uint16_t(sign);
    }
    if (exponent < -14) {
        const uint32_t shift = uint32_t(-exponent - 14);
        const uint32_t full = mantissa | 0x800000u;
        return uint16_t(sign | ((full + (1u << (shift + 12))) >> (shift + 13)));
    }
    uint32_t rounded = mantissa + 0x1000u;
    if (rounded & 0x800000u) {
        rounded = 0;
        ++exponent;
    }
    return exponent > 15 ? uint16_t(sign | 0x7C00u)
                         : uint16_t(sign | (uint32_t(exponent + 15) << 10) |
                                    (rounded >> 13));
}

uint64_t row_bytes(uint32_t dtype, int64_t n_in) {
    return dtype == YUUKA_DTYPE_Q8_0 ? uint64_t(n_in / 32) * 34
                                     : uint64_t(n_in) * 2;
}

// dequant_weight returns the FP32 value of element k of a packed row before the
// F16 rounding the kernel applies.
float dequant_weight(uint32_t dtype, const uint8_t * row, int64_t k) {
    if (dtype == YUUKA_DTYPE_Q8_0) {
        const uint8_t * blk = row + (k / 32) * 34;
        uint16_t scale_bits = 0;
        std::memcpy(&scale_bits, blk, 2);
        const int8_t q = static_cast<int8_t>(blk[2 + (k & 31)]);
        return half_to_float(scale_bits) * float(q);
    }
    uint16_t bits = 0;
    std::memcpy(&bits, row + 2 * k, 2);
    if (dtype == YUUKA_DTYPE_F16) {
        return half_to_float(bits);
    }
    // BF16 is the high half of an F32 bit pattern.
    const uint32_t expanded = uint32_t(bits) << 16;
    float value = 0.0f;
    std::memcpy(&value, &expanded, 4);
    return value;
}

// reference computes out = W * x with F16-rounded operands and F32
// accumulation in ascending K order.
void reference(const std::vector<uint8_t> & weights, uint32_t dtype,
               const std::vector<float> & x, int64_t n_in, int64_t n_out,
               int64_t rows, std::vector<float> & out) {
    out.assign(size_t(n_out * rows), 0.0f);
    const uint64_t rb = row_bytes(dtype, n_in);
    std::vector<uint16_t> x_half(size_t(n_in * rows));
    for (size_t i = 0; i < x_half.size(); ++i) {
        x_half[i] = float_to_half(x[i]);
    }
    std::vector<float> row_half;
    row_half.resize(size_t(n_in));
    for (int64_t j = 0; j < n_out; ++j) {
        const uint8_t * row = weights.data() + uint64_t(j) * rb;
        for (int64_t k = 0; k < n_in; ++k) {
            row_half[size_t(k)] = half_to_float(float_to_half(dequant_weight(dtype, row, k)));
        }
        for (int64_t i = 0; i < rows; ++i) {
            float sum = 0.0f;
            const uint16_t * xr = x_half.data() + size_t(i * n_in);
            for (int64_t k = 0; k < n_in; ++k) {
                sum = std::fma(half_to_float(xr[k]), row_half[size_t(k)], sum);
            }
            out[size_t(i * n_out + j)] = sum;
        }
    }
}

int run_case(context & ctx, uint32_t dtype, int64_t n_in, int64_t n_out, int64_t rows,
             float tolerance) {
    const uint64_t rb = row_bytes(dtype, n_in);
    std::mt19937 rng(0x5EEDu + uint32_t(n_in + n_out + rows));
    std::vector<uint8_t> weights(size_t(rb * uint64_t(n_out)));
    for (auto & value : weights) value = uint8_t(rng() & 0xFF);
    if (dtype == YUUKA_DTYPE_Q8_0) {
        for (size_t off = 0; off < weights.size(); off += 34) {
            const uint16_t scale = float_to_half(0.002f);
            std::memcpy(weights.data() + off, &scale, 2);
        }
    } else if (dtype == YUUKA_DTYPE_F16) {
        for (size_t i = 0; i < weights.size(); i += 2) {
            // F16 exponent 12 (2^-3) with a random mantissa.
            const uint16_t value = uint16_t(0x3000u | (rng() & 0x3FFu));
            std::memcpy(weights.data() + i, &value, 2);
        }
    } else {
        for (size_t i = 0; i < weights.size(); i += 2) {
            // BF16 exponent 0x7D with a random mantissa, so the weights span
            // roughly [0.125, 0.25] and the F16 round-trip is exact.
            const uint16_t value = uint16_t(0x3E80u | (rng() & 0x7Fu));
            std::memcpy(weights.data() + i, &value, 2);
        }
    }
    std::vector<float> x(size_t(n_in * rows));
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = 0.01f * float(int(rng() % 200) - 100);
    }

    yuuka_buffer * w = nullptr;
    yuuka_buffer * xb = nullptr;
    yuuka_buffer * out = nullptr;
    CHECK_STATUS(yuuka_buffer_alloc(ctx.device, weights.size(), &w));
    CHECK_STATUS(yuuka_buffer_alloc(ctx.device, x.size() * 4, &xb));
    CHECK_STATUS(yuuka_buffer_alloc(ctx.device, size_t(n_out * rows) * 4, &out));
    CHECK_STATUS(yuuka_memcpy_h2d(w, weights.data(), weights.size()));
    CHECK_STATUS(yuuka_memcpy_h2d(xb, x.data(), x.size() * 4));

    yuuka_plan * plan = nullptr;
    CHECK_STATUS(yuuka_plan_create(ctx.device, &plan));
    yuuka_op op{};
    op.code = YUUKA_OP_GEMM;
    op.buf[0] = w;
    op.buf[1] = xb;
    op.buf[2] = out;
    op.n[0] = uint64_t(n_in);
    op.n[1] = uint64_t(n_out);
    op.n[2] = uint64_t(rows);
    op.u[0] = dtype;
    op.u[1] = YUUKA_GEMM_PATH_F16_128;
    CHECK_STATUS(yuuka_plan_add(plan, &op));
    CHECK_STATUS(yuuka_plan_execute(plan, ctx.stream, 0, 0, 1, nullptr));
    CHECK_STATUS(yuuka_stream_synchronize(ctx.stream));

    std::vector<float> got(size_t(n_out * rows));
    CHECK_STATUS(yuuka_memcpy_d2h(got.data(), out, got.size() * 4));
    std::vector<float> want;
    reference(weights, dtype, x, n_in, n_out, rows, want);

    double diff = 0.0, scale = 0.0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = double(got[i]) - double(want[i]);
        diff += d * d;
        scale += double(want[i]) * double(want[i]);
        max_abs = std::max(max_abs, std::abs(float(d)));
    }
    const double rms = scale > 0.0 ? std::sqrt(diff / scale) : 0.0;
    const char * name = dtype == YUUKA_DTYPE_Q8_0 ? "Q8_0"
                      : dtype == YUUKA_DTYPE_F16 ? "F16" : "BF16";
    std::printf("f16-wide %s K=%lld N=%lld rows=%lld rel_rms=%.3e max_abs=%.3e\n",
                name,
                static_cast<long long>(n_in), static_cast<long long>(n_out),
                static_cast<long long>(rows), rms, double(max_abs));
    CHECK(rms < tolerance);

    // A second execute over the same plan must reproduce the first bitwise.
    CHECK_STATUS(yuuka_plan_execute(plan, ctx.stream, 0, 0, 1, nullptr));
    CHECK_STATUS(yuuka_stream_synchronize(ctx.stream));
    std::vector<float> again(got.size());
    CHECK_STATUS(yuuka_memcpy_d2h(again.data(), out, again.size() * 4));
    CHECK(std::memcmp(got.data(), again.data(), got.size() * 4) == 0);

    yuuka_plan_destroy(plan);
    yuuka_buffer_free(out);
    yuuka_buffer_free(xb);
    yuuka_buffer_free(w);
    return 0;
}

} // namespace

int main() {
    context ctx;
    const int rc = setup(ctx);
    if (rc != 0) {
        return rc;
    }
    int status = 0;
    // The minimum tile and a partial second tile.
    if (status == 0) status = run_case(ctx, YUUKA_DTYPE_Q8_0, 64, 128, 128, 1e-4f);
    if (status == 0) status = run_case(ctx, YUUKA_DTYPE_Q8_0, 128, 128, 129, 1e-4f);
    if (status == 0) status = run_case(ctx, YUUKA_DTYPE_Q8_0, 256, 256, 512, 1e-4f);
    // The model's 2048-value K width with a partial 128-row tile.
    if (status == 0) status = run_case(ctx, YUUKA_DTYPE_Q8_0, 2048, 128, 128, 1e-4f);
    if (status == 0) status = run_case(ctx, YUUKA_DTYPE_Q8_0, 2048, 512, 129, 1e-4f);
    // BF16 weights over the same tile widths.
    if (status == 0) status = run_case(ctx, YUUKA_DTYPE_BF16, 256, 128, 128, 1e-4f);
    if (status == 0) status = run_case(ctx, YUUKA_DTYPE_BF16, 2048, 512, 128, 1e-4f);
    // F16 weights.
    if (status == 0) status = run_case(ctx, YUUKA_DTYPE_F16, 256, 128, 128, 1e-4f);
    if (status == 0) status = run_case(ctx, YUUKA_DTYPE_F16, 2048, 512, 128, 1e-4f);

    teardown(ctx);
    if (status == 0) {
        std::printf("f16-wide dense GEMM: pass\n");
    }
    return status;
}
