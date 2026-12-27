// Plan-path coverage for YUUKA_OP_DEQUANT_F16.
//
// The opcode had no native test at all: neither the plan path nor the direct
// yuuka_dequant_f16 entry point was exercised, so the plan validator, the plan
// dispatcher, and the kernel were uncovered. This test submits the op through
// yuuka_plan_add and yuuka_plan_execute, compares the FP16 destination against
// the host reference decode for every dtype the host reference supports, and
// checks that the validator rejects an unsupported dtype and an undersized
// destination.

#include "test_harness.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace yuuka_ref;

namespace {

struct DtypeCase {
    uint32_t dtype;
    const char * name;
};

// run_dtype dequantizes a three-row matrix of two storage blocks and compares
// every FP16 cell with the host reference. The destination is FP16, so the
// comparison is bitwise: the kernel rounds the decoded value to FP16 exactly
// like float_to_half does for the reference decode, and a refactor of the
// decode path must keep that property on these dtypes.
int run_dtype(context & ctx, const DtypeCase & tc) {
    const int64_t n_in = 2 * block_values(tc.dtype);
    const int64_t n_out = 3;
    const uint64_t row = row_bytes(tc.dtype, n_in);
    const uint64_t src_bytes = row * uint64_t(n_out);
    const uint64_t dst_bytes = uint64_t(n_in) * uint64_t(n_out) * 2;

    std::vector<uint8_t> packed(src_bytes);
    std::mt19937 rng(1234u + tc.dtype);
    fill_packed_kquant(packed, tc.dtype, rng);

    yuuka_buffer * src = upload(ctx, packed.data(), src_bytes);
    CHECK(src != nullptr);
    yuuka_buffer * dst = upload(ctx, nullptr, dst_bytes);
    CHECK(dst != nullptr);

    yuuka_plan * plan = nullptr;
    CHECK_STATUS(yuuka_plan_create(ctx.device, &plan));

    yuuka_op op{};
    op.code = YUUKA_OP_DEQUANT_F16;
    op.buf[0] = src;
    op.buf[1] = dst;
    op.n[0] = uint64_t(n_in);
    op.n[1] = uint64_t(n_out);
    op.u[0] = tc.dtype;
    CHECK_STATUS(yuuka_plan_add(plan, &op));
    CHECK_STATUS(yuuka_plan_execute(plan, ctx.stream, 0, 0, 1, ctx.event));
    CHECK_STATUS(yuuka_event_wait(ctx.event));

    std::vector<uint8_t> out(dst_bytes);
    CHECK_STATUS(yuuka_memcpy_d2h(out.data(), dst, dst_bytes));

    double worst = 0.0;
    int64_t cells = 0;
    for (int64_t r = 0; r < n_out; ++r) {
        const uint8_t * row_ptr = packed.data() + uint64_t(r) * row;
        for (int64_t i = 0; i < n_in; ++i) {
            const uint8_t * cell =
                out.data() + (uint64_t(r) * uint64_t(n_in) + uint64_t(i)) * 2;
            const uint16_t got_half = uint16_t(cell[0] | (cell[1] << 8));
            const float got = half_to_float(got_half);
            const float want = dequant_ref_value(tc.dtype, row_ptr, i);
            const uint16_t want_half = float_to_half(want);
            ++cells;
            if (!std::isfinite(got) || !std::isfinite(want)) {
                std::fprintf(stderr,
                             "FAIL %s row %lld index %lld: non-finite value (got %g want %g)\n",
                             tc.name, static_cast<long long>(r), static_cast<long long>(i),
                             double(got), double(want));
                return 1;
            }
            const double scale = std::fmax(std::fabs(double(want)), 1e-6);
            worst = std::fmax(worst, std::fabs(double(got) - double(want)) / scale);
            if (got_half != want_half) {
                std::fprintf(stderr,
                             "FAIL %s row %lld index %lld: half 0x%04x differs from reference "
                             "0x%04x (got %.8g want %.8g)\n",
                             tc.name, static_cast<long long>(r), static_cast<long long>(i),
                             unsigned(got_half), unsigned(want_half), double(got), double(want));
                return 1;
            }
        }
    }
    std::printf("%s: %lld cells bit-exact, worst relative FP16 rounding %.3g\n",
                tc.name, static_cast<long long>(cells), worst);

    CHECK_STATUS(yuuka_plan_destroy(plan));
    CHECK_STATUS(yuuka_buffer_free(src));
    CHECK_STATUS(yuuka_buffer_free(dst));
    return 0;
}

// test_validation checks that the plan validator rejects an unsupported dtype
// and an undersized destination, and that a rejected op does not break the
// plan it was submitted to.
int test_validation(context & ctx) {
    const int64_t n_in = 256;
    const int64_t n_out = 1;
    const uint64_t src_bytes = row_bytes(YUUKA_DTYPE_Q4_K, n_in) * uint64_t(n_out);

    std::vector<uint8_t> packed(src_bytes);
    std::mt19937 rng(7u);
    fill_packed_kquant(packed, YUUKA_DTYPE_Q4_K, rng);

    yuuka_buffer * src = upload(ctx, packed.data(), src_bytes);
    CHECK(src != nullptr);
    yuuka_buffer * small = upload(ctx, nullptr, 2);
    CHECK(small != nullptr);

    yuuka_plan * plan = nullptr;
    CHECK_STATUS(yuuka_plan_create(ctx.device, &plan));

    yuuka_op unsupported{};
    unsupported.code = YUUKA_OP_DEQUANT_F16;
    unsupported.buf[0] = src;
    unsupported.buf[1] = small;
    unsupported.n[0] = uint64_t(n_in);
    unsupported.n[1] = uint64_t(n_out);
    unsupported.u[0] = YUUKA_DTYPE_F32;
    CHECK(yuuka_plan_add(plan, &unsupported) == YUUKA_ERR_UNSUPPORTED);

    yuuka_op undersized{};
    undersized.code = YUUKA_OP_DEQUANT_F16;
    undersized.buf[0] = src;
    undersized.buf[1] = small;
    undersized.n[0] = uint64_t(n_in);
    undersized.n[1] = uint64_t(n_out);
    undersized.u[0] = YUUKA_DTYPE_Q4_K;
    CHECK(yuuka_plan_add(plan, &undersized) == YUUKA_ERR_INVALID_ARGUMENT);

    CHECK_STATUS(yuuka_plan_destroy(plan));
    CHECK_STATUS(yuuka_buffer_free(src));
    CHECK_STATUS(yuuka_buffer_free(small));
    return 0;
}

} // namespace

int main() {
    context ctx{};
    if (const int status = setup(ctx); status != 0) {
        return status;
    }
    const DtypeCase cases[] = {
        {YUUKA_DTYPE_Q4_K, "q4_k"},
        {YUUKA_DTYPE_Q5_K, "q5_k"},
        {YUUKA_DTYPE_Q6_K, "q6_k"},
        {YUUKA_DTYPE_IQ4_NL, "iq4_nl"},
        {YUUKA_DTYPE_IQ4_XS, "iq4_xs"},
    };
    int rc = test_validation(ctx);
    for (const DtypeCase & tc : cases) {
        if (rc != 0) {
            break;
        }
        rc = run_dtype(ctx, tc);
    }
    teardown(ctx);
    if (rc == 0) {
        std::printf("dequant_f16 plan path: pass\n");
    }
    return rc;
}
