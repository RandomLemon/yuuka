// Bitwise parity of the weight-staged multi-row streaming head.
//
// For every dtype the kernel serves and every tested row count, one
// yuuka_lm_head_ws submission must produce exactly the bytes that
// ceil(rows / 16) yuuka_lm_head submissions produce for the same row slices.
// The shapes keep n_in off the 512-value remap of the one-row decode form, so
// every reference slice runs the 16-row streaming tile the kernel reproduces.

#include "operator_fixture.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using yuuka_test::check;
using yuuka_test::Fixture;

uint64_t row_bytes(yuuka_dtype dtype, int64_t n_in) {
    switch (dtype) {
    case YUUKA_DTYPE_F32:
        return 4 * uint64_t(n_in);
    case YUUKA_DTYPE_F16:
    case YUUKA_DTYPE_BF16:
        return 2 * uint64_t(n_in);
    case YUUKA_DTYPE_Q4_0:
    case YUUKA_DTYPE_IQ4_NL:
        return 18 * uint64_t(n_in / 32);
    case YUUKA_DTYPE_Q5_0:
        return 22 * uint64_t(n_in / 32);
    case YUUKA_DTYPE_Q8_0:
        return 34 * uint64_t(n_in / 32);
    case YUUKA_DTYPE_Q4_K:
        return 144 * uint64_t(n_in / 256);
    case YUUKA_DTYPE_Q5_K:
        return 176 * uint64_t(n_in / 256);
    case YUUKA_DTYPE_Q6_K:
        return 210 * uint64_t(n_in / 256);
    case YUUKA_DTYPE_IQ4_XS:
        return 136 * uint64_t(n_in / 256);
    default:
        throw std::runtime_error("unsupported test dtype");
    }
}

void put_half(uint8_t * dst, float value) {
    const _Float16 half = static_cast<_Float16>(value);
    std::memcpy(dst, &half, 2);
}

void put_bf16(uint8_t * dst, float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, 4);
    const uint16_t truncated = uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
    std::memcpy(dst, &truncated, 2);
}

std::vector<uint8_t> pack_weights(yuuka_dtype dtype, std::mt19937 & rng, int64_t n_in,
                                  int64_t n_out) {
    std::vector<uint8_t> packed(row_bytes(dtype, n_in) * uint64_t(n_out));
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    for (int64_t row = 0; row < n_out; ++row) {
        uint8_t * dst = packed.data() + row * row_bytes(dtype, n_in);
        switch (dtype) {
        case YUUKA_DTYPE_F32:
            for (int64_t i = 0; i < n_in; ++i) {
                const float v = dist(rng);
                std::memcpy(dst + i * 4, &v, 4);
            }
            break;
        case YUUKA_DTYPE_F16:
            for (int64_t i = 0; i < n_in; ++i) {
                put_half(dst + i * 2, dist(rng));
            }
            break;
        case YUUKA_DTYPE_BF16:
            for (int64_t i = 0; i < n_in; ++i) {
                put_bf16(dst + i * 2, dist(rng));
            }
            break;
        case YUUKA_DTYPE_Q4_0:
            for (int64_t b = 0; b < n_in / 32; ++b) {
                put_half(dst + b * 18, 0.01f);
                for (int i = 0; i < 16; ++i) dst[b * 18 + 2 + i] = uint8_t(rng() & 0xff);
            }
            break;
        case YUUKA_DTYPE_IQ4_NL:
            for (int64_t b = 0; b < n_in / 32; ++b) {
                put_half(dst + b * 18, 0.0005f + 0.0002f * float(rng() % 7));
                for (int i = 0; i < 16; ++i) dst[b * 18 + 2 + i] = uint8_t(rng() & 0xff);
            }
            break;
        case YUUKA_DTYPE_Q5_0:
            for (int64_t b = 0; b < n_in / 32; ++b) {
                put_half(dst + b * 22, 0.01f);
                for (int i = 0; i < 20; ++i) dst[b * 22 + 2 + i] = uint8_t(rng() & 0xff);
            }
            break;
        case YUUKA_DTYPE_Q8_0:
            for (int64_t b = 0; b < n_in / 32; ++b) {
                put_half(dst + b * 34, 0.01f);
                for (int i = 0; i < 32; ++i) {
                    dst[b * 34 + 2 + i] = uint8_t(int8_t(
                        std::uniform_int_distribution<int>(-127, 127)(rng)));
                }
            }
            break;
        case YUUKA_DTYPE_Q4_K:
            for (int64_t b = 0; b < n_in / 256; ++b) {
                uint8_t * blk = dst + b * 144;
                put_half(blk, 0.002f);
                put_half(blk + 2, 0.001f);
                for (int i = 0; i < 12; ++i) blk[4 + i] = uint8_t(rng() & 0xff);
                for (int i = 0; i < 128; ++i) blk[16 + i] = uint8_t(rng() & 0xff);
            }
            break;
        case YUUKA_DTYPE_Q5_K:
            for (int64_t b = 0; b < n_in / 256; ++b) {
                uint8_t * blk = dst + b * 176;
                put_half(blk, 0.002f);
                put_half(blk + 2, 0.001f);
                for (int i = 0; i < 12; ++i) blk[4 + i] = uint8_t(rng() & 0xff);
                for (int i = 0; i < 160; ++i) blk[16 + i] = uint8_t(rng() & 0xff);
            }
            break;
        case YUUKA_DTYPE_Q6_K:
            for (int64_t b = 0; b < n_in / 256; ++b) {
                uint8_t * blk = dst + b * 210;
                for (int i = 0; i < 192; ++i) blk[i] = uint8_t(rng() & 0xff);
                for (int i = 0; i < 16; ++i) {
                    blk[192 + i] = uint8_t(int8_t(
                        std::uniform_int_distribution<int>(-10, 10)(rng)));
                }
                put_half(blk + 208, 0.002f);
            }
            break;
        case YUUKA_DTYPE_IQ4_XS:
            for (int64_t b = 0; b < n_in / 256; ++b) {
                uint8_t * blk = dst + b * 136;
                put_half(blk, 0.00005f + 0.00002f * float(rng() % 7));
                for (int i = 2; i < 136; ++i) blk[i] = uint8_t(rng() & 0xff);
            }
            break;
        default:
            throw std::runtime_error("unsupported test dtype");
        }
    }
    return packed;
}

// run_case checks one (dtype, shape, rows) cell. The reference is the row-blocked
// streaming head over the same row slices; the two outputs must match byte for
// byte.
void run_case(Fixture & f, yuuka_dtype dtype, const char * name, int64_t n_in,
              int64_t n_out, int64_t rows, std::mt19937 & rng) {
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> x(size_t(n_in * rows));
    for (float & v : x) v = dist(rng);
    const std::vector<uint8_t> packed = pack_weights(dtype, rng, n_in, n_out);

    auto * wb = f.upload(packed);
    auto * xb = f.upload(x);
    auto * ob = f.alloc(size_t(n_out * rows) * sizeof(float));
    auto * slice = f.alloc(size_t(n_in * 16) * sizeof(float));
    auto * ref = f.alloc(size_t(n_out * rows) * sizeof(float));

    std::vector<float> want(size_t(n_out * rows));
    for (int64_t first = 0; first < rows; first += 16) {
        const int64_t take = rows - first < 16 ? rows - first : 16;
        check(yuuka_memcpy_h2d(slice, x.data() + first * n_in,
                               size_t(n_in * take) * sizeof(float)),
              "stage reference slice");
        check(yuuka_lm_head(f.stream, ref, slice, wb, uint64_t(n_in), uint64_t(n_out),
                            uint64_t(take), dtype, f.event),
              "reference lm head");
        check(yuuka_event_wait(f.event), "reference lm head wait");
        check(yuuka_memcpy_d2h_at(want.data() + first * n_out, ref, 0,
                                  size_t(n_out * take) * sizeof(float)),
              "download reference slice");
    }

    check(yuuka_lm_head_ws(f.stream, ob, xb, wb, uint64_t(n_in), uint64_t(n_out),
                           uint64_t(rows), dtype, f.event),
          "weight-staged lm head");
    check(yuuka_event_wait(f.event), "weight-staged lm head wait");
    const std::vector<float> got = f.download<float>(ob, size_t(n_out * rows));

    for (size_t i = 0; i < want.size(); ++i) {
        if (std::memcmp(&got[i], &want[i], sizeof(float)) != 0) {
            uint32_t got_bits = 0;
            uint32_t want_bits = 0;
            std::memcpy(&got_bits, &got[i], 4);
            std::memcpy(&want_bits, &want[i], 4);
            std::fprintf(stderr,
                         "%s rows=%lld [%zu]: got %.9g (%08x), want %.9g (%08x)\n",
                         name, static_cast<long long>(rows), i, double(got[i]), got_bits,
                         double(want[i]), want_bits);
            throw std::runtime_error("weight-staged lm head differs from the 16-row route");
        }
    }
}

// plan_case checks the plan entry point: a 32-row weight-staged op reproduces
// the two 16-row reference slices, and a row block above the kernel cap is
// rejected instead of launching a partial submission.
void plan_case(Fixture & f, std::mt19937 & rng) {
    const int64_t n_in = 2304;
    const int64_t n_out = 400;
    const int64_t rows = 32;
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> x(size_t(n_in * rows));
    for (float & v : x) v = dist(rng);
    const std::vector<uint8_t> packed =
        pack_weights(YUUKA_DTYPE_Q8_0, rng, n_in, n_out);
    auto * wb = f.upload(packed);
    auto * xb = f.upload(x);
    auto * ob = f.alloc(size_t(n_out * rows) * sizeof(float));
    auto * slice = f.alloc(size_t(n_in * 16) * sizeof(float));
    auto * ref = f.alloc(size_t(n_out * rows) * sizeof(float));

    std::vector<float> want(size_t(n_out * rows));
    for (int64_t first = 0; first < rows; first += 16) {
        check(yuuka_memcpy_h2d(slice, x.data() + first * n_in,
                               size_t(n_in * 16) * sizeof(float)),
              "stage plan reference slice");
        check(yuuka_lm_head(f.stream, ref, slice, wb, uint64_t(n_in), uint64_t(n_out),
                            16, YUUKA_DTYPE_Q8_0, f.event),
              "plan reference lm head");
        check(yuuka_event_wait(f.event), "plan reference wait");
        check(yuuka_memcpy_d2h_at(want.data() + first * n_out, ref, 0,
                                  size_t(n_out * 16) * sizeof(float)),
              "download plan reference slice");
    }

    auto * plan = f.plan();
    yuuka_op op{};
    op.code = YUUKA_OP_LM_HEAD_WS;
    op.buf[0] = wb;
    op.buf[1] = xb;
    op.buf[2] = ob;
    op.n[0] = uint64_t(n_in);
    op.n[1] = uint64_t(n_out);
    op.n[2] = uint64_t(rows);
    op.u[0] = YUUKA_DTYPE_Q8_0;
    check(yuuka_plan_add(plan, &op), "add weight-staged lm head op");
    f.execute(plan);
    const std::vector<float> got = f.download<float>(ob, size_t(n_out * rows));
    if (std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) != 0) {
        throw std::runtime_error("planned weight-staged lm head differs from the 16-row route");
    }

    auto * wide = f.plan();
    yuuka_op over = op;
    over.n[2] = 513;
    if (yuuka_plan_add(wide, &over) != YUUKA_ERR_INVALID_ARGUMENT) {
        throw std::runtime_error("weight-staged lm head accepted 513 rows");
    }
}

} // namespace

int main() {
    yuuka_device * device = nullptr;
    if (yuuka_device_open(0, &device) != YUUKA_OK) {
        std::fprintf(stderr, "SKIP: no HIP device: %s\n", yuuka_last_error());
        return 77;
    }
    try {
        Fixture f(device);
        f.init();
        std::mt19937 rng(1234);
        const struct {
            yuuka_dtype dtype;
            const char * name;
        } dtypes[] = {
            {YUUKA_DTYPE_F32, "F32"},       {YUUKA_DTYPE_F16, "F16"},
            {YUUKA_DTYPE_BF16, "BF16"},     {YUUKA_DTYPE_IQ4_NL, "IQ4_NL"},
            {YUUKA_DTYPE_IQ4_XS, "IQ4_XS"}, {YUUKA_DTYPE_Q4_0, "Q4_0"},
            {YUUKA_DTYPE_Q5_0, "Q5_0"},     {YUUKA_DTYPE_Q8_0, "Q8_0"},
            {YUUKA_DTYPE_Q4_K, "Q4_K"},     {YUUKA_DTYPE_Q5_K, "Q5_K"},
            {YUUKA_DTYPE_Q6_K, "Q6_K"},
        };
        for (const auto & d : dtypes) {
            for (int64_t rows : {int64_t(16), int64_t(17), int64_t(32), int64_t(64),
                                 int64_t(128), int64_t(512)}) {
                run_case(f, d.dtype, d.name, 2304, 400, rows, rng);
            }
            // A single 256-value step with exactly one output block.
            run_case(f, d.dtype, d.name, 256, 32, 17, rng);
        }
        plan_case(f, rng);
        std::printf("weight-staged lm head bitwise parity: pass\n");
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    return 0;
}
