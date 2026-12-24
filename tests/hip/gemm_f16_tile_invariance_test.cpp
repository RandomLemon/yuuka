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
#include "test_harness.h"
#include "host_ref.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace yuuka_ref;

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
    } else if (dtype == YUUKA_DTYPE_BF16) {
        for (size_t i = 0; i < weights.size(); i += 2) {
            const uint16_t value = uint16_t(0x3E80u | (rng() & 0x7Fu));
            std::memcpy(weights.data() + i, &value, 2);
        }
    } else {
        fill_packed_kquant(weights, dtype, rng);
    }
    return weights;
}

// run_arm executes one wide F16 GEMM arm and returns the FP32 output.
int run_arm(context & ctx, yuuka_buffer * w, yuuka_buffer * x, yuuka_buffer * x16,
            yuuka_buffer * out, int64_t n_in, int64_t n_out, int64_t rows,
            uint32_t dtype, bool act_f16, uint32_t channel_tile, uint32_t threads,
            uint32_t route, std::vector<float> & result,
            uint64_t raster_flag = 0) {
    yuuka_plan * plan = nullptr;
    CHECK_STATUS(yuuka_plan_create(ctx.device, &plan));
    yuuka_op op{};
    op.code = YUUKA_OP_GEMM;
    op.route = route;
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
    op.n[3] = raster_flag; // explicit plain wide F16 large-raster opt-out (plan field)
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
                      : dtype == YUUKA_DTYPE_F16 ? "F16"
                      : dtype == YUUKA_DTYPE_BF16 ? "BF16"
                      : dtype == YUUKA_DTYPE_Q4_K ? "Q4_K"
                      : dtype == YUUKA_DTYPE_Q5_K ? "Q5_K"
                      : dtype == YUUKA_DTYPE_Q6_K ? "Q6_K" : "IQ4_XS";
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
    yuuka_buffer * out_legacy = upload(ctx, nullptr, size_t(n_out * rows) * 4);
    yuuka_buffer * out_raster = upload(ctx, nullptr, size_t(n_out * rows) * 4);
    CHECK(w != nullptr && xb != nullptr && x16 != nullptr && out_ref != nullptr &&
          out_128 != nullptr && out_256 != nullptr && out_512 != nullptr &&
          out_legacy != nullptr && out_raster != nullptr);
    if (cast_activation(ctx, xb, x16, n_in * rows) != 0) {
        return 1;
    }

    std::vector<float> reference, arm128, arm256, arm512, legacy, raster;
    int status = 0;
    if (status == 0) {
        status = run_arm(ctx, w, xb, x16, out_ref, n_in, n_out, rows, dtype, false,
                         128, 256, YUUKA_ROUTE_DEFAULT, reference);
    }
    if (status == 0) {
        status = run_arm(ctx, w, xb, x16, out_128, n_in, n_out, rows, dtype, true,
                         128, 256, YUUKA_ROUTE_DEFAULT, arm128);
    }
    if (status == 0) {
        status = run_arm(ctx, w, xb, x16, out_256, n_in, n_out, rows, dtype, true,
                         256, 256, YUUKA_ROUTE_DEFAULT, arm256);
    }
    if (status == 0) {
        status = run_arm(ctx, w, xb, x16, out_512, n_in, n_out, rows, dtype, true,
                         256, 512, YUUKA_ROUTE_DEFAULT, arm512);
    }
    if (status == 0) {
        status = run_arm(ctx, w, xb, x16, out_legacy, n_in, n_out, rows, dtype, true,
                         256, 512, YUUKA_ROUTE_GEMM_F16_LEGACY, legacy);
    }
    const bool large_activation = size_t(rows) * size_t(n_in) * 2 > (24u << 20);
    if (status == 0 && large_activation) {
        // The P5.5 large-activation raster must be a pure launch-order change;
        // raster_flag=1 is the explicit plan field (no environment variable).
        status = run_arm(ctx, w, xb, x16, out_raster, n_in, n_out, rows, dtype, true,
                         256, 512, YUUKA_ROUTE_DEFAULT, raster, 1);
    }
    if (status != 0) {
        return status;
    }

    const size_t bytes = reference.size() * 4;
    const bool same_128 = std::memcmp(reference.data(), arm128.data(), bytes) == 0;
    const bool same_256 = std::memcmp(reference.data(), arm256.data(), bytes) == 0;
    const bool same_512 = std::memcmp(reference.data(), arm512.data(), bytes) == 0;
    const bool same_legacy = std::memcmp(reference.data(), legacy.data(), bytes) == 0;
    const bool same_raster =
        !large_activation ||
        std::memcmp(arm512.data(), raster.data(), bytes) == 0;
    std::printf("dense tile %s K=%lld N=%lld rows=%lld f16act=%d tile256=%d/%d legacy=%d large_rast=%d\n",
                name, static_cast<long long>(n_in), static_cast<long long>(n_out),
                static_cast<long long>(rows), int(same_128), int(same_256),
                int(same_512), int(same_legacy), int(same_raster));
    CHECK(same_128);
    CHECK(same_256);
    CHECK(same_512);
    CHECK(same_legacy);
    CHECK(same_raster);

    yuuka_buffer_free(out_raster);
    yuuka_buffer_free(out_legacy);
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
    // K-quant and IQ4_XS weights use the same decode for every tile arm.
    if (status == 0) status = run_case(ctx, YUUKA_DTYPE_Q4_K, 2048, 512, 128, 9);
    if (status == 0) status = run_case(ctx, YUUKA_DTYPE_Q5_K, 256, 256, 128, 10);
    if (status == 0) status = run_case(ctx, YUUKA_DTYPE_Q6_K, 2048, 512, 129, 11);
    if (status == 0) status = run_case(ctx, YUUKA_DTYPE_IQ4_XS, 2048, 512, 128, 12);
    // A 4096-wide output exercises the grouped four-channel raster order and a
    // partial row tile at the same time.
    if (status == 0) status = run_case(ctx, YUUKA_DTYPE_Q5_K, 2048, 4096, 257, 13);
    // A submission whose cached F16 activation exceeds 24 MiB exercises the
    // P5.5 all-channel raster and its bitwise comparison with the pre-P5.5
    // group order.
    if (status == 0) status = run_case(ctx, YUUKA_DTYPE_Q5_K, 2048, 512, 6200, 14);

    teardown(ctx);
    if (status == 0) {
        std::printf("wide F16 dense tile invariance: all cases pass\n");
    }
    return status;
}
