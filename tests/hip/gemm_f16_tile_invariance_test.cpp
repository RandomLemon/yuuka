// Pins the wide F16 WMMA dense tile invariance required by section 4.2 of the
// qwen4 Phase 7 plan: the 256-channel tile, its 512-thread wave layout, and the
// F16 activation copy must produce exactly the bytes of the 128-channel tile
// reading FP32 activations.
//
// The reference arm is the pre-Phase-3 kernel: 128 output channels, 128 tokens
// per CTA, FP32 activations converted in the tile, and the scalar Q8_0 decode.
// The other arms are the F16-activation form of the 128-channel tile and the
// 256-channel tile at 256 and 512 threads, which use the magic-number Q8_0
// decode and read the cached F16 activation. Every arm writes FP32 output, so
// the comparison is a byte-for-byte memcmp over the whole tile.
//
// The test covers Q8_0, BF16, and F16 weights, output widths of 256, 512,
// 2048, and 8192, K widths of 256, 320, 2048, and 4096, the exact 128-row
// tile, partial row tiles, and a 512-row submission.

#include "yuuka_hip.h"

#include <algorithm>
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

yuuka_buffer * upload(context & ctx, const void * data, uint64_t bytes) {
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

// make_weights produces deterministic packed weights for one dtype.
std::vector<uint8_t> make_weights(uint32_t dtype, int64_t n_in, int64_t n_out,
                                  uint32_t seed) {
    const uint64_t rb = row_bytes(dtype, n_in);
    std::vector<uint8_t> weights(size_t(rb * uint64_t(n_out)));
    std::mt19937 rng(seed);
    for (auto & value : weights) value = uint8_t(rng() & 0xFF);
    if (dtype == YUUKA_DTYPE_Q8_0) {
        for (size_t off = 0; off < weights.size(); off += 34) {
            const uint16_t scale = float_to_half(0.002f);
            std::memcpy(weights.data() + off, &scale, 2);
        }
    } else if (dtype == YUUKA_DTYPE_F16) {
        for (size_t i = 0; i < weights.size(); i += 2) {
            const uint16_t value = uint16_t(0x3000u | (rng() & 0x3FFu));
            std::memcpy(weights.data() + i, &value, 2);
        }
    } else {
        for (size_t i = 0; i < weights.size(); i += 2) {
            const uint16_t value = uint16_t(0x3E80u | (rng() & 0x7Fu));
            std::memcpy(weights.data() + i, &value, 2);
        }
    }
    return weights;
}

// run_arm executes one wide F16 GEMM arm and returns the FP32 output.
int run_arm(context & ctx, yuuka_buffer * w, yuuka_buffer * x, yuuka_buffer * x16,
            yuuka_buffer * out, int64_t n_in, int64_t n_out, int64_t rows,
            uint32_t dtype, bool act_f16, uint32_t channel_tile, uint32_t threads,
            std::vector<float> & result) {
    yuuka_plan * plan = nullptr;
    CHECK_STATUS(yuuka_plan_create(ctx.device, &plan));
    yuuka_op op{};
    op.code = YUUKA_OP_GEMM;
    op.flags = act_f16 ? YUUKA_OP_FLAG_F16_ACT : 0;
    op.buf[0] = w;
    op.buf[1] = act_f16 ? x16 : x;
    op.buf[2] = out;
    op.n[0] = uint64_t(n_in);
    op.n[1] = uint64_t(n_out);
    op.n[2] = uint64_t(rows);
    op.u[0] = dtype;
    op.u[1] = YUUKA_GEMM_PATH_F16_128;
    op.u[2] = channel_tile;
    op.u[3] = threads;
    const yuuka_status added = yuuka_plan_add(plan, &op);
    if (added != YUUKA_OK) {
        std::fprintf(stderr, "plan_add failed for tile=%u threads=%u: %s\n",
                     channel_tile, threads, yuuka_last_error());
        yuuka_plan_destroy(plan);
        return 1;
    }
    CHECK_STATUS(yuuka_plan_execute(plan, ctx.stream, 0, 0, 1, nullptr));
    CHECK_STATUS(yuuka_stream_synchronize(ctx.stream));
    result.assign(size_t(n_out * rows), 0.0f);
    CHECK_STATUS(yuuka_memcpy_d2h(result.data(), out, result.size() * 4));
    yuuka_plan_destroy(plan);
    return 0;
}

// cast_activation runs the same FP32 -> F16 conversion the plan uses.
int cast_activation(context & ctx, yuuka_buffer * x, yuuka_buffer * x16, int64_t n) {
    yuuka_plan * plan = nullptr;
    CHECK_STATUS(yuuka_plan_create(ctx.device, &plan));
    yuuka_op op{};
    op.code = YUUKA_OP_CAST_F16;
    op.buf[0] = x;
    op.buf[1] = x16;
    op.n[0] = uint64_t(n);
    CHECK_STATUS(yuuka_plan_add(plan, &op));
    CHECK_STATUS(yuuka_plan_execute(plan, ctx.stream, 0, 0, 1, nullptr));
    CHECK_STATUS(yuuka_stream_synchronize(ctx.stream));
    yuuka_plan_destroy(plan);
    return 0;
}

int run_case(context & ctx, uint32_t dtype, int64_t n_in, int64_t n_out, int64_t rows,
             uint32_t seed) {
    const char * name = dtype == YUUKA_DTYPE_Q8_0 ? "Q8_0"
                      : dtype == YUUKA_DTYPE_F16 ? "F16" : "BF16";
    std::vector<uint8_t> weights = make_weights(dtype, n_in, n_out, seed);
    std::mt19937 rng(seed ^ 0x9E3779B9u);
    std::vector<float> x(size_t(n_in * rows));
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = 0.01f * float(int(rng() % 200) - 100);
    }
    yuuka_buffer * w = upload(ctx, weights.data(), weights.size());
    yuuka_buffer * xb = upload(ctx, x.data(), x.size() * 4);
    yuuka_buffer * x16 = upload(ctx, nullptr, size_t(n_in * rows) * 2);
    yuuka_buffer * out_ref = upload(ctx, nullptr, size_t(n_out * rows) * 4);
    yuuka_buffer * out_128 = upload(ctx, nullptr, size_t(n_out * rows) * 4);
    yuuka_buffer * out_256 = upload(ctx, nullptr, size_t(n_out * rows) * 4);
    yuuka_buffer * out_512 = upload(ctx, nullptr, size_t(n_out * rows) * 4);
    CHECK(w != nullptr && xb != nullptr && x16 != nullptr && out_ref != nullptr &&
          out_128 != nullptr && out_256 != nullptr && out_512 != nullptr);
    if (cast_activation(ctx, xb, x16, n_in * rows) != 0) {
        return 1;
    }

    std::vector<float> reference, arm128, arm256, arm512;
    int status = 0;
    if (status == 0) {
        status = run_arm(ctx, w, xb, x16, out_ref, n_in, n_out, rows, dtype, false,
                         128, 256, reference);
    }
    if (status == 0) {
        status = run_arm(ctx, w, xb, x16, out_128, n_in, n_out, rows, dtype, true,
                         128, 256, arm128);
    }
    if (status == 0) {
        status = run_arm(ctx, w, xb, x16, out_256, n_in, n_out, rows, dtype, true,
                         256, 256, arm256);
    }
    if (status == 0) {
        status = run_arm(ctx, w, xb, x16, out_512, n_in, n_out, rows, dtype, true,
                         256, 512, arm512);
    }
    if (status != 0) {
        return status;
    }

    const size_t bytes = reference.size() * 4;
    const bool same_128 = std::memcmp(reference.data(), arm128.data(), bytes) == 0;
    const bool same_256 = std::memcmp(reference.data(), arm256.data(), bytes) == 0;
    const bool same_512 = std::memcmp(reference.data(), arm512.data(), bytes) == 0;
    std::printf("dense tile %s K=%lld N=%lld rows=%lld f16act=%d tile256=%d/%d\n",
                name, static_cast<long long>(n_in), static_cast<long long>(n_out),
                static_cast<long long>(rows), int(same_128), int(same_256),
                int(same_512));
    CHECK(same_128);
    CHECK(same_256);
    CHECK(same_512);

    yuuka_buffer_free(out_512);
    yuuka_buffer_free(out_256);
    yuuka_buffer_free(out_128);
    yuuka_buffer_free(out_ref);
    yuuka_buffer_free(x16);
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
    // The qwen4exp dense classes: the smallest 256-aligned width, the 512-wide
    // output, and the two 2048/4096-value K widths.
    if (status == 0) status = run_case(ctx, YUUKA_DTYPE_Q8_0, 256, 256, 128, 1);
    if (status == 0) status = run_case(ctx, YUUKA_DTYPE_Q8_0, 2048, 512, 129, 2);
    if (status == 0) status = run_case(ctx, YUUKA_DTYPE_Q8_0, 2048, 2048, 128, 3);
    if (status == 0) status = run_case(ctx, YUUKA_DTYPE_Q8_0, 2048, 8192, 128, 4);
    if (status == 0) status = run_case(ctx, YUUKA_DTYPE_Q8_0, 4096, 2048, 512, 5);
    // A K width that is 64- but not 256-aligned.
    if (status == 0) status = run_case(ctx, YUUKA_DTYPE_Q8_0, 320, 256, 130, 6);
    // The other two weight dtypes.
    if (status == 0) status = run_case(ctx, YUUKA_DTYPE_BF16, 2048, 512, 128, 7);
    if (status == 0) status = run_case(ctx, YUUKA_DTYPE_F16, 256, 256, 128, 8);

    teardown(ctx);
    if (status == 0) {
        std::printf("wide F16 dense tile invariance: all cases pass\n");
    }
    return status;
}
