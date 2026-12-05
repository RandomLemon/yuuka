#include "operator_fixture.h"

#include <array>
#include <algorithm>
#include <limits>

namespace {

using yuuka_test::check;
using yuuka_test::compare;
using yuuka_test::Fixture;

void dequant_and_gate(Fixture & f, int rows, int hidden) {
    const int blocks = hidden / 32;
    constexpr int streams = 4;
    constexpr int digits[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                1, 13, 25, 38, 53, 69, 89, 113};
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<uint8_t> packed(rows * blocks * 18);
    std::vector<float> ref(rows * hidden);
    for (int b = 0; b < rows * blocks; ++b) {
        uint8_t * block = packed.data() + b * 18;
        block[1] = uint8_t(0x20 + 4 * (b % 4)); // FP16 scales start at 1/128.
        const float scale = std::ldexp(1.0f, (b % 4) - 7);
        for (int i = 0; i < 16; ++i) {
            const int lo = (i + b) % 16;
            const int hi = (15 - i + 3 * b) % 16;
            block[2 + i] = uint8_t(lo + 16 * hi);
            ref[b * 32 + i] = scale * digits[lo];
            ref[b * 32 + 16 + i] = scale * digits[hi];
        }
    }
    auto * src = f.upload(packed);
    auto * dst = f.upload(std::vector<float>(ref.size(), nan));
    auto * plan = f.plan();
    yuuka_op op{};
    op.code = YUUKA_OP_PLE_DEQUANT;
    op.buf[0] = src;
    op.buf[1] = dst;
    op.n[0] = hidden;
    op.n[1] = rows;
    op.u[0] = YUUKA_DTYPE_IQ4_NL;
    check(yuuka_plan_add(plan, &op), "add PLE dequant");
    op.u[0] = YUUKA_DTYPE_Q4_0;
    if (yuuka_plan_add(plan, &op) != YUUKA_ERR_UNSUPPORTED) {
        throw std::runtime_error("unexpected PLE dequant dtype accepted");
    }

    std::vector<float> keys(rows * streams * hidden);
    std::vector<float> queries(keys.size()), gated(keys.size());
    constexpr std::array<float, streams> dots{0.49f, -0.81f, -1e-9f, 0.0f};
    for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < streams; ++s) {
            const int offset = (r * streams + s) * hidden;
            if (r > 0 && s == streams - 1) {
                // Both the exact sum and the CPU's ordered FP32 sum are zero.
                // A tree reduction can round one term away before cancellation.
                constexpr std::array<float, 5> cancel{1, -1, -0x1p-24f, 0x1p-25f, 0x1p-25f};
                for (size_t i = 0; i < cancel.size(); ++i) {
                    keys[offset + i] = 1.0f;
                    queries[offset + i] = cancel[i];
                }
            } else {
                const int channel = (r * 137 + s * 571) % hidden;
                keys[offset + channel] = 1.0f;
                queries[offset + channel] = dots[s] * std::sqrt(float(hidden));
            }
            const double transformed = dots[s] == 0.0f ? 0.0 :
                std::copysign(std::sqrt(std::max(1e-6, double(std::fabs(dots[s])))), dots[s]);
            const float factor = float(1.0 / (1.0 + std::exp(-transformed)));
            for (int i = 0; i < hidden; ++i) gated[offset + i] = factor * ref[r * hidden + i];
        }
    }
    auto * out = f.upload(std::vector<float>(gated.size(), nan));
    op = yuuka_op{};
    op.code = YUUKA_OP_PLE_GATE_MUL;
    op.buf[0] = f.upload(keys);
    op.buf[1] = f.upload(queries);
    op.buf[2] = dst;
    op.buf[3] = out;
    op.n[0] = hidden;
    op.n[1] = streams;
    op.n[2] = rows;
    check(yuuka_plan_add(plan, &op), "add PLE gate");
    f.execute(plan);
    compare("PLE dequant", f.download<float>(dst, ref.size()), ref, 1e-6f);
    compare("PLE signed gate", f.download<float>(out, gated.size()), gated, 1e-6f);
}

void conv(Fixture & f, uint32_t dtype, int width) {
    constexpr int kernel = 4, dilation = 3, rows = 19;
    constexpr int history_rows = (kernel - 1) * dilation;
    std::vector<float> initial(rows * width), gated(initial.size()), input(initial.size());
    std::vector<float> history(history_rows * width), weights(width * kernel);
    std::vector<uint16_t> half(weights.size());
    for (size_t i = 0; i < initial.size(); ++i) {
        initial[i] = float(int(i % 37) - 18) / 128;
        gated[i] = float(int(i % 41) - 20) / 128;
        input[i] = float(int((i * 7 + i / width) % 43) - 21) / 128;
    }
    for (size_t i = 0; i < history.size(); ++i) {
        history[i] = float(int((i * 13 + i / width) % 47) - 23) / 64;
    }
    for (size_t i = 0; i < weights.size(); ++i) {
        const int exponent = int((i + i / 19) % 5) - 5;
        const bool negative = i % 3 != 0;
        weights[i] = std::ldexp(negative ? -1.0f : 1.0f, exponent);
        half[i] = uint16_t((negative ? 0x8000 : 0) | ((exponent + 15) << 10));
    }
    auto want = initial;
    auto want_history = history;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < width; ++c) {
            double sum = 0.0;
            for (int tap = 0; tap < kernel - 1; ++tap) {
                sum += double(weights[c * kernel + tap]) * want_history[tap * dilation * width + c];
            }
            sum += double(weights[c * kernel + kernel - 1]) * input[r * width + c];
            want[r * width + c] += gated[r * width + c] + float(sum / (1.0 + std::exp(-sum)));
        }
        std::copy(want_history.begin() + width, want_history.end(), want_history.begin());
        std::copy_n(input.data() + r * width, width, want_history.end() - width);
    }

    auto * gw = dtype == YUUKA_DTYPE_F16 ? f.upload(half) : f.upload(weights);
    const auto make_op = [&](yuuka_buffer * dst, yuuka_buffer * skip, yuuka_buffer * in,
                              yuuka_buffer * state, int row, int count) {
        yuuka_op op{};
        op.code = YUUKA_OP_PLE_CONV_ADD;
        op.buf[0] = dst;
        op.buf[1] = skip;
        op.buf[2] = in;
        op.buf[3] = state;
        op.buf[4] = gw;
        op.off[0] = op.off[1] = op.off[2] = uint64_t(row) * width * sizeof(float);
        op.n[0] = width;
        op.n[1] = count;
        op.n[2] = kernel;
        op.n[3] = dilation;
        op.u[0] = dtype;
        return op;
    };
    auto * skip = f.upload(gated);
    auto * in = f.upload(input);
    auto * dst = f.upload(initial);
    auto * state = f.upload(history);
    auto * chunks = f.plan();
    int first = 0;
    for (int count : {2, 5, 1, 11}) {
        const auto op = make_op(dst, skip, in, state, first, count);
        check(yuuka_plan_add(chunks, &op), "add PLE convolution chunk");
        first += count;
    }
    f.execute(chunks);
    compare("PLE chunk residual", f.download<float>(dst, want.size()), want, 1e-6f);
    compare("PLE chunk history", f.download<float>(state, want_history.size()), want_history, 0.0f);

    auto * row_dst = f.alloc(width * sizeof(float));
    auto * row_skip = f.alloc(width * sizeof(float));
    auto * row_input = f.alloc(width * sizeof(float));
    auto * row_state = f.upload(history);
    const auto op = make_op(row_dst, row_skip, row_input, row_state, 0, 1);
    auto * decode = f.plan();
    check(yuuka_plan_add(decode, &op), "add one-row PLE convolution");
    auto * graph = f.capture(decode, f.alloc(8));
    auto got = initial;
    for (int r = 0; r < rows; ++r) {
        const size_t i = size_t(r) * width;
        check(yuuka_memcpy_h2d(row_dst, initial.data() + i, width * sizeof(float)), "stage residual");
        check(yuuka_memcpy_h2d(row_skip, gated.data() + i, width * sizeof(float)), "stage skip");
        check(yuuka_memcpy_h2d(row_input, input.data() + i, width * sizeof(float)), "stage input");
        f.replay(graph);
        check(yuuka_memcpy_d2h(got.data() + i, row_dst, width * sizeof(float)), "download replayed row");
    }
    compare("PLE graph residual", got, want, 1e-6f);
    compare("PLE graph history", f.download<float>(row_state, want_history.size()), want_history, 0.0f);
    compare("PLE chunk and graph replay", f.download<float>(dst, got.size()), got, 1e-6f);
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
        for (int hidden : {2560, 2048}) {
            dequant_and_gate(f, 1, hidden);
            dequant_and_gate(f, 17, hidden);
        }
        for (uint32_t dtype : {YUUKA_DTYPE_F32, YUUKA_DTYPE_F16}) {
            for (int width : {10240, 8192}) conv(f, dtype, width);
        }
        std::printf("PLE dequant, gate, convolution, and graph: pass\n");
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    return 0;
}
