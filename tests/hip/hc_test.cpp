#include "operator_fixture.h"

#include <cstring>
#include <limits>

namespace {

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

uint16_t to_bf16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

float bf16_to_float(uint16_t bits) {
    const uint32_t value = uint32_t(bits) << 16;
    float result = 0.0f;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

void run_case(yuuka_test::Fixture & fixture, int rows, bool graph, int hidden = 2560,
              int offset = 1, int inject_offset = -1) {
    using yuuka_test::check;
    using yuuka_test::compare;
    constexpr int streams = 4;
    if (inject_offset < 0) inject_offset = offset;
    constexpr float eps = 1e-6f, sentinel = 99.0f;
    std::vector<float> src(offset + rows * hidden, sentinel);
    std::vector<float> weight(offset + streams * hidden, sentinel);
    std::vector<float> gate(offset + rows * streams * hidden, sentinel);
    std::vector<float> inject(inject_offset + rows * streams, sentinel);
    std::vector<float> rep(gate.size(), sentinel), normed(gate.size(), sentinel);
    std::vector<float> mixed(src.size(), sentinel);
    for (size_t i = offset; i < src.size(); ++i) src[i] = float(int(i % 47) - 23) * 0.021f;
    for (size_t i = offset; i < weight.size(); ++i) weight[i] = 0.7f + (i % 53) * 0.013f;
    for (size_t i = offset; i < gate.size(); ++i) gate[i] = float(int(i % 61) - 30) * 0.17f;
    for (size_t i = inject_offset; i < inject.size(); ++i) inject[i] = float(int(i % 17) - 8);

    for (int r = 0; r < rows; ++r) {
        double sq = 0.0;
        for (int c = 0; c < hidden; ++c) {
            const double value = src[offset + r * hidden + c];
            sq += value * value;
        }
        const float scale = float(1.0 / std::sqrt(sq / hidden + eps));
        for (int c = 0; c < hidden; ++c) {
            mixed[offset + r * hidden + c] = 0.0f;
            for (int s = 0; s < streams; ++s) {
                const int idx = offset + (r * streams + s) * hidden + c;
                rep[idx] = src[offset + r * hidden + c];
                normed[idx] = rep[idx] * scale * weight[offset + s * hidden + c];
                gate[idx] = gate[idx] * 0.25f;
                gate[idx] *= sigmoid(gate[idx]);
                mixed[offset + r * hidden + c] += normed[idx] * sigmoid(gate[idx]) / streams;
            }
        }
    }
    auto residual = rep;
    for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < streams; ++s) {
            const float blend = 2.0f * sigmoid(inject[inject_offset + r * streams + s] / streams);
            for (int c = 0; c < hidden; ++c) {
                residual[offset + (r * streams + s) * hidden + c] += blend * mixed[offset + r * hidden + c];
            }
        }
    }
    // Upload the pre-SiLU gate and poison all independent outputs.
    auto input_gate = gate;
    for (size_t i = offset; i < gate.size(); ++i) input_gate[i] = float(int(i % 61) - 30) * 0.17f;
    std::vector<float> blank(gate.size(), std::numeric_limits<float>::quiet_NaN());
    std::fill_n(blank.begin(), offset, sentinel);
    auto * src_buf = fixture.upload(src);
    auto * weight_buf = fixture.upload(weight);
    auto * gate_buf = fixture.upload(input_gate);
    auto * inject_buf = fixture.upload(inject);
    auto * rep_buf = fixture.upload(blank);
    auto * norm_buf = graph ? rep_buf : fixture.upload(blank);
    auto * res_buf = fixture.upload(rep);
    blank.resize(mixed.size());
    auto * mix_buf = fixture.upload(blank);
    auto * plan = fixture.plan();
    const auto add = [&](uint32_t code, yuuka_buffer * a, yuuka_buffer * b, yuuka_buffer * c,
                         float parameter = 0.0f) {
        yuuka_op op{};
        op.code = code;
        op.buf[0] = a;
        op.buf[1] = b;
        op.buf[2] = c;
        op.off[0] = op.off[1] = offset * sizeof(float);
        op.off[2] = (code == YUUKA_OP_HC_WRITE_COMBINE ? inject_offset : offset) * sizeof(float);
        op.n[0] = code == YUUKA_OP_HC_SCALE_SILU ? gate.size() - offset : hidden;
        op.n[1] = streams;
        op.n[2] = rows;
        op.f[0] = parameter;
        check(yuuka_plan_add(plan, &op), "add HC operator");
    };
    add(YUUKA_OP_HC_REPLICATE, src_buf, rep_buf, nullptr);
    add(YUUKA_OP_HC_NORM, rep_buf, weight_buf, norm_buf, eps);
    add(YUUKA_OP_HC_SCALE_SILU, gate_buf, nullptr, nullptr, 0.25f);
    add(YUUKA_OP_HC_READ_MIX, norm_buf, gate_buf, mix_buf);
    add(YUUKA_OP_HC_WRITE_COMBINE, res_buf, mix_buf, inject_buf);
    if (graph) {
        fixture.replay(fixture.capture(plan, fixture.alloc(8)));
    } else {
        fixture.execute(plan);
        compare("HC replicate", fixture.download<float>(rep_buf, rep.size()), rep, 0.0f);
    }
    compare("HC norm", fixture.download<float>(norm_buf, normed.size()), normed, 1e-5f);
    compare("HC scale SiLU", fixture.download<float>(gate_buf, gate.size()), gate, 1e-5f);
    compare("HC read mix", fixture.download<float>(mix_buf, mixed.size()), mixed, 1e-5f);
    compare("HC write combine", fixture.download<float>(res_buf, residual.size()), residual, 1e-5f);
    std::printf("HC rows=%d hidden=%d offset=%d graph=%d: pass\n", rows, hidden, offset, int(graph));
}

void check_norm_order(yuuka_test::Fixture & fixture, int hidden) {
    constexpr int streams = 4, rows = 3;
    std::vector<float> input(rows * streams * hidden), weight(streams * hidden);
    for (size_t i = 0; i < input.size(); ++i) input[i] = float(int(i % 51) - 25) * 0.021f;
    for (size_t i = 0; i < weight.size(); ++i) weight[i] = 0.7f + (i % 53) * 0.013f;
    const auto evaluate = [&](int offset) {
        auto src = input, w = weight;
        src.insert(src.begin(), offset, 99.0f);
        w.insert(w.begin(), offset, 99.0f);
        auto * plan = fixture.plan();
        yuuka_op op{};
        op.code = YUUKA_OP_HC_NORM;
        op.buf[0] = fixture.upload(src);
        op.buf[1] = fixture.upload(w);
        op.buf[2] = fixture.alloc(src.size() * sizeof(float));
        op.off[0] = op.off[1] = op.off[2] = offset * sizeof(float);
        op.n[0] = hidden;
        op.n[1] = streams;
        op.n[2] = rows;
        op.f[0] = 1e-6f;
        yuuka_test::check(yuuka_plan_add(plan, &op), "add norm order test");
        fixture.execute(plan);
        return fixture.download<float>(op.buf[2], src.size());
    };
    const auto vector = evaluate(0), scalar = evaluate(1);
    if (std::memcmp(vector.data(), scalar.data() + 1, input.size() * sizeof(float)) != 0) {
        throw std::runtime_error("HC norm changed the scalar reduction order");
    }
}

void check_write_norm(yuuka_test::Fixture & f, int rows, int hidden, int off) {
    using yuuka_test::check;
    constexpr int streams = 4;
    const size_t size = off + size_t(rows) * streams * hidden;
    std::vector<float> residual(size), output(off + size_t(rows) * hidden),
                       inject(rows * streams), weights(off + streams * hidden);
    for (size_t i = 0; i < residual.size(); ++i) residual[i] = float(int(i % 211) - 105) * 0.0021f;
    for (size_t i = 0; i < output.size(); ++i) output[i] = float(int(i % 179) - 89) * 0.0067f;
    for (size_t i = 0; i < inject.size(); ++i) inject[i] = float(int(i % 71) - 35) * 0.03f;
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = 0.7f + (i % 53) * 0.013f;
    auto * sub = f.upload(output);
    auto * gates = f.upload(inject);
    auto * norm_weight = f.upload(weights);
    auto * expected_res = f.upload(residual);
    auto * actual_res = f.upload(residual);
    auto * norm = f.upload(std::vector<float>(size, 99.0f));
    auto * actual = f.upload(std::vector<float>(size, 99.0f));
    auto * rounded = f.upload(std::vector<uint16_t>(size, 0x3333u));
    auto * actual_bf16 = f.upload(std::vector<uint16_t>(size, 0x3333u));
    const auto addr = uint64_t(off) * sizeof(float);
    auto make_op = [&](uint32_t code) {
        yuuka_op op{};
        op.code = code;
        op.n[0] = hidden;
        op.n[1] = streams;
        op.n[2] = rows;
        op.f[0] = 1e-6f;
        return op;
    };
    auto * split = f.plan();
    auto write = make_op(YUUKA_OP_HC_WRITE_COMBINE);
    write.buf[0] = expected_res; write.buf[1] = sub; write.buf[2] = gates;
    write.off[0] = write.off[1] = addr;
    check(yuuka_plan_add(split, &write), "add split HC write");
    auto normalize = make_op(YUUKA_OP_HC_NORM);
    normalize.buf[0] = expected_res; normalize.buf[1] = norm_weight; normalize.buf[2] = norm;
    normalize.off[0] = normalize.off[1] = normalize.off[2] = addr;
    check(yuuka_plan_add(split, &normalize), "add split HC norm");
    yuuka_op cast{};
    cast.code = YUUKA_OP_CAST_BF16;
    cast.buf[0] = norm; cast.buf[1] = rounded;
    cast.off[0] = addr; cast.off[1] = off * sizeof(uint16_t);
    cast.n[0] = size - off;
    check(yuuka_plan_add(split, &cast), "add split HC cast");
    f.execute(split);

    auto * dual = f.plan();
    normalize.buf[2] = actual;
    normalize.buf[3] = actual_bf16;
    normalize.off[3] = off * sizeof(uint16_t);
    check(yuuka_plan_add(dual, &normalize), "add dual HC norm");
    f.execute(dual);
    const auto baseline = f.download<float>(norm, size);
    const auto baseline_bf16 = f.download<uint16_t>(rounded, size);
    auto compare = [&](const char * stage) {
        const auto got = f.download<float>(actual, size);
        if (std::memcmp(got.data(), baseline.data(), size * sizeof(float)) != 0 ||
            f.download<uint16_t>(actual_bf16, size) != baseline_bf16) {
            std::fprintf(stderr, "%s rows=%d hidden=%d off=%d\n", stage, rows, hidden, off);
            yuuka_test::compare("HC FP32 normalization", got, baseline, 0.0f);
            throw std::runtime_error("HC combined norm or BF16 rounding differs");
        }
    };
    compare("HC dual norm");

    auto * fused = f.plan();
    auto op = make_op(YUUKA_OP_HC_WRITE_NORM);
    op.buf[0] = actual_res; op.buf[1] = sub; op.buf[2] = gates;
    op.buf[3] = norm_weight; op.buf[4] = actual; op.buf[5] = actual_bf16;
    op.off[0] = op.off[1] = op.off[3] = op.off[4] = addr;
    op.off[5] = off * sizeof(uint16_t);
    check(yuuka_plan_add(fused, &op), "add fused HC write/norm");
    auto invalid = op;
    invalid.buf[5] = actual;
    invalid.off[5] = addr;
    if (yuuka_plan_add(fused, &invalid) != YUUKA_ERR_INVALID_ARGUMENT) {
        throw std::runtime_error("overlapping HC output accepted");
    }
    const std::vector<float> norm_poison(size, 99.0f);
    const std::vector<uint16_t> bf16_poison(size, 0x3333u);
    check(yuuka_memcpy_h2d(actual, norm_poison.data(), size * sizeof(float)), "reset fused norm");
    check(yuuka_memcpy_h2d(actual_bf16, bf16_poison.data(), size * sizeof(uint16_t)), "reset fused BF16");
    f.execute(fused);
    yuuka_test::compare("HC residual update", f.download<float>(actual_res, size),
                        f.download<float>(expected_res, size), 0.0f);
    compare("HC fused write/norm");
}

void check_up_mix(yuuka_test::Fixture & f, int rows, int hidden, int rank, int offset) {
    using yuuka_test::check;
    constexpr int streams = 4;
    const int cols = streams * hidden;
    const size_t size = size_t(rows) * cols;
    auto generate = [](size_t count, int off) {
        std::vector<uint16_t> out(count + off);
        for (size_t i = off; i < out.size(); ++i) {
            out[i] = uint16_t(0x3d00 + i % 509);
            if (i % 3 == 0) out[i] |= 0x8000;
        }
        return out;
    };
    const auto packed_input = generate(size_t(rows) * rank, 0);
    auto input = packed_input;
    input.insert(input.begin(), offset, 0x7f80u);
    auto * x = f.upload(input);
    auto * w = f.upload(generate(size_t(cols) * rank, 0));
    std::vector<float> normalized(size);
    for (size_t i = 0; i < size; ++i) normalized[i] = float(int(i % 41) - 20) * 0.031f;
    auto * norm = f.upload(normalized);
    auto * split_gates = f.alloc(size * sizeof(float));
    auto * expected = f.alloc(size_t(rows) * hidden * sizeof(float));
    auto * actual = f.alloc(size_t(rows) * hidden * sizeof(float));
    const std::vector<float> poison(size, 99.0f);
    auto * fallback = f.upload(poison);
    auto * split = f.plan();
    yuuka_op gemm{};
    gemm.code = YUUKA_OP_GEMM;
    gemm.buf[0] = w;
    gemm.buf[1] = offset == 0 ? x : f.upload(packed_input);
    gemm.buf[2] = split_gates;
    gemm.buf[3] = f.alloc(size * sizeof(uint16_t));
    gemm.n[0] = rank; gemm.n[1] = cols; gemm.n[2] = rows;
    gemm.u[0] = YUUKA_DTYPE_BF16; gemm.u[1] = YUUKA_GEMM_PATH_BLAS;
    check(yuuka_plan_add(split, &gemm), "add split HC up");
    yuuka_op mix{};
    mix.code = YUUKA_OP_HC_READ_MIX;
    mix.buf[0] = norm; mix.buf[1] = split_gates; mix.buf[2] = expected;
    mix.n[0] = hidden; mix.n[1] = streams; mix.n[2] = rows;
    check(yuuka_plan_add(split, &mix), "add split HC mix");
    f.execute(split);
    auto * fused = f.plan();
    yuuka_op op{};
    op.code = YUUKA_OP_HC_UP_READ_MIX;
    op.buf[0] = w; op.buf[1] = x; op.buf[2] = norm; op.buf[3] = actual; op.buf[4] = fallback;
    op.off[1] = offset * sizeof(uint16_t);
    op.n[0] = rank; op.n[1] = hidden; op.n[2] = streams; op.n[3] = rows;
    check(yuuka_plan_add(fused, &op), "add fused HC up/mix");
    f.execute(fused);
    yuuka_test::compare("HC up/mix", f.download<float>(actual, size_t(rows) * hidden),
                        f.download<float>(expected, size_t(rows) * hidden), 1e-3f);
#ifdef YUUKA_DIRECT_BF16_WMMA
    if ((offset == 0) != (f.download<float>(fallback, size) == poison)) {
        throw std::runtime_error("HC up/mix used the wrong scratch path");
    }
    // The BF16 norm source must reproduce the same mix as a CPU reference over
    // the rounded values and the split-plan gates.
    if (offset == 0) {
        std::vector<uint16_t> norm_bf16(size);
        for (size_t i = 0; i < size; ++i) norm_bf16[i] = to_bf16(normalized[i]);
        auto * norm_bf16_buf = f.upload(norm_bf16);
        auto * actual_bf16 = f.alloc(size_t(rows) * hidden * sizeof(float));
        auto * fused_bf16 = f.plan();
        op.buf[2] = norm_bf16_buf;
        op.buf[3] = actual_bf16;
        op.flags = YUUKA_OP_FLAG_HC_NORM_BF16;
        check(yuuka_plan_add(fused_bf16, &op), "add BF16 fused HC up/mix");
        f.execute(fused_bf16);
        const auto gates = f.download<float>(split_gates, size);
        std::vector<float> expected_bf16(size_t(rows) * hidden);
        for (int row = 0; row < rows; ++row) {
            for (int col = 0; col < hidden; ++col) {
                float sum = 0.0f;
                for (int s = 0; s < streams; ++s) {
                    const size_t index = size_t(row * streams + s) * hidden + col;
                    sum += bf16_to_float(norm_bf16[index]) * sigmoid(gates[index]);
                }
                expected_bf16[size_t(row) * hidden + col] = sum * 0.25f;
            }
        }
        yuuka_test::compare("BF16 HC up/mix", f.download<float>(actual_bf16, size_t(rows) * hidden),
                            expected_bf16, 1e-3f);
    }
#endif
}

float inject_tolerance(bool inject_q8, const std::vector<float> & values) {
    if (!inject_q8) return 1e-3f;
    float peak = 1.0f;
    for (float value : values) peak = std::fmax(peak, std::fabs(value));
    return 1e-3f * peak;
}

std::vector<uint8_t> q8_weights(size_t rows, size_t width) {
    const size_t blocks = width / 32;
    std::vector<uint8_t> packed(rows * blocks * 34);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < blocks; ++b) {
            uint8_t * block = packed.data() + (r * blocks + b) * 34;
            // Vary the FP16 scale so a wrong block or row offset cannot hide
            // behind a uniform scale of one.
            const uint16_t scales[4] = {0x3c00, 0x3a00, 0x3800, 0x3b00};
            const uint16_t scale = scales[(r + b) % 4];
            block[0] = uint8_t(scale & 0xff);
            block[1] = uint8_t(scale >> 8);
            for (size_t j = 0; j < 32; ++j) {
                block[2 + j] = uint8_t(int8_t(int((r * 31 + b * 7 + j) % 33) - 16));
            }
        }
    }
    return packed;
}

void check_up_mix_q8(yuuka_test::Fixture & f, int rows, int hidden, int rank) {
    using yuuka_test::check;
    using yuuka_test::compare;
    constexpr int streams = 4;
    const int cols = streams * hidden;
    const size_t size = size_t(rows) * cols;

    std::vector<float> input(size_t(rows) * rank);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = float(int(i % 71) - 35) * 0.013f;
    }
    const auto packed_weights = q8_weights(size_t(cols), size_t(rank));
    std::vector<float> residual(size), scales(size_t(rows) * streams);
    std::vector<float> norm_weights(size_t(streams) * hidden);
    for (size_t i = 0; i < residual.size(); ++i) {
        residual[i] = float(int(i % 53) - 26) * 0.017f;
    }
    for (size_t i = 0; i < scales.size(); ++i) {
        scales[i] = 0.25f + (i % 7) * 0.031f;
    }
    for (size_t i = 0; i < norm_weights.size(); ++i) {
        norm_weights[i] = 0.7f + (i % 29) * 0.11f;
    }

    auto * x = f.upload(input);
    auto * w = f.upload(packed_weights);
    auto * residual_buf = f.upload(residual);
    auto * scales_buf = f.upload(scales);
    auto * norm_buf = f.upload(norm_weights);
    auto * gate = f.alloc(size * sizeof(float));
    auto * expected = f.alloc(size_t(rows) * hidden * sizeof(float));
    auto * actual = f.alloc(size_t(rows) * hidden * sizeof(float));

    // The split reference runs the trusted Q8_0 WMMA projection and the
    // standalone read-mix over the reconstructed norm on the device.
    check(yuuka_gemm_wmma(f.stream, gate, x, w, rank, cols, rows, YUUKA_DTYPE_Q8_0,
                          f.event), "reference HC up/mix Q8 projection");
    check(yuuka_event_wait(f.event), "wait for reference HC up/mix Q8 projection");
    std::vector<float> normalized(size);
    for (int row = 0; row < rows; ++row) {
        for (int s = 0; s < streams; ++s) {
            for (int c = 0; c < hidden; ++c) {
                const size_t index = size_t(row * streams + s) * hidden + c;
                normalized[index] = (residual[index] * scales[row * streams + s]) *
                                    norm_weights[size_t(s) * hidden + c];
            }
        }
    }
    auto * normalized_buf = f.upload(normalized);
    auto * split = f.plan();
    yuuka_op mix{};
    mix.code = YUUKA_OP_HC_READ_MIX;
    mix.buf[0] = normalized_buf; mix.buf[1] = gate; mix.buf[2] = expected;
    mix.n[0] = hidden; mix.n[1] = streams; mix.n[2] = rows;
    check(yuuka_plan_add(split, &mix), "add HC up/mix Q8 split read-mix");
    f.execute(split);

    auto * fused = f.plan();
    yuuka_op op{};
    op.code = YUUKA_OP_HC_UP_READ_MIX_Q8;
    op.buf[0] = actual; op.buf[1] = x; op.buf[2] = w;
    op.buf[3] = residual_buf; op.buf[4] = scales_buf; op.buf[5] = norm_buf;
    op.n[0] = rank; op.n[1] = hidden; op.n[2] = streams; op.n[3] = rows;
    op.u[0] = YUUKA_DTYPE_Q8_0;
    check(yuuka_plan_add(fused, &op), "add fused HC up/mix Q8");
    // Unsupported shapes must fail plan validation rather than silently run.
    auto bad = op;
    bad.n[2] = 2;
    if (yuuka_plan_add(fused, &bad) != YUUKA_ERR_INVALID_ARGUMENT) {
        throw std::runtime_error("HC up/mix Q8 accepted a non-four-stream shape");
    }
    f.execute(fused);

    const auto got = f.download<float>(actual, size_t(rows) * hidden);
    const auto want = f.download<float>(expected, size_t(rows) * hidden);
    float peak = 1.0f;
    for (float value : want) peak = std::fmax(peak, std::fabs(value));
    compare("HC up/mix Q8", got, want, 5e-3f * peak);
}

void check_norm_quant_q8(yuuka_test::Fixture & f, int rows, int hidden) {
    using yuuka_test::check;
    constexpr int streams = 4;
    const int width = streams * hidden;
    const size_t size = size_t(rows) * width;
    std::vector<float> residual(size), normw(size_t(streams) * hidden);
    for (size_t i = 0; i < residual.size(); ++i) residual[i] = float(int(i % 67) - 33) * 0.019f;
    for (size_t i = 0; i < normw.size(); ++i) normw[i] = 0.7f + (i % 31) * 0.09f;
    const auto inject_q8 = q8_weights(4, size_t(width));

    auto * residual_buf = f.upload(residual);
    auto * normw_buf = f.upload(normw);
    auto * inject_w_buf = f.upload(inject_q8);
    auto * norm_buf = f.alloc(size * sizeof(float));
    auto * split_inject = f.alloc(size_t(rows) * streams * sizeof(float));
    auto * split_qs = f.alloc(size);
    const size_t ds_bytes = size_t(rows) * (width / 32) * 8;
    auto * split_ds = f.alloc(ds_bytes);
    auto * actual_inject = f.alloc(size_t(rows) * streams * sizeof(float));
    auto * actual_scales = f.alloc(size_t(rows) * streams * sizeof(float));
    auto * actual_qs = f.alloc(size);
    auto * actual_ds = f.alloc(ds_bytes);

    // Split reference: the FP32 fused-inject norm then the standalone Q8_1
    // quantize. The fused op must reproduce the same normalized values.
    auto * split = f.plan();
    yuuka_op norm{};
    norm.code = YUUKA_OP_HC_NORM;
    norm.buf[0] = residual_buf; norm.buf[1] = normw_buf; norm.buf[2] = norm_buf;
    norm.buf[4] = inject_w_buf; norm.buf[5] = split_inject;
    norm.flags = YUUKA_OP_FLAG_HC_INJECT_Q8;
    norm.n[0] = hidden; norm.n[1] = streams; norm.n[2] = rows; norm.f[0] = 1e-6f;
    check(yuuka_plan_add(split, &norm), "add split HC norm for norm/quant Q8");
    yuuka_op quant{};
    quant.code = YUUKA_OP_QUANT_Q8_1;
    quant.buf[0] = norm_buf; quant.buf[1] = split_qs; quant.buf[2] = split_ds;
    quant.n[0] = width; quant.n[1] = rows;
    check(yuuka_plan_add(split, &quant), "add split Q8_1 quantize for norm/quant Q8");
    f.execute(split);

    auto * fused = f.plan();
    yuuka_op op{};
    op.code = YUUKA_OP_HC_NORM_QUANT_Q8;
    op.buf[0] = residual_buf; op.buf[1] = normw_buf; op.buf[2] = inject_w_buf;
    op.buf[3] = actual_inject; op.buf[4] = actual_scales; op.buf[5] = actual_qs;
    op.buf[6] = actual_ds;
    op.n[0] = hidden; op.n[1] = streams; op.n[2] = rows; op.f[0] = 1e-6f;
    check(yuuka_plan_add(fused, &op), "add fused HC norm/quant Q8");
    auto bad = op;
    bad.n[1] = 2;
    if (yuuka_plan_add(fused, &bad) != YUUKA_ERR_INVALID_ARGUMENT) {
        throw std::runtime_error("HC norm/quant Q8 accepted a non-four-stream shape");
    }
    f.execute(fused);

    const auto got_qs = f.download<uint8_t>(actual_qs, size);
    const auto want_qs = f.download<uint8_t>(split_qs, size);
    if (got_qs != want_qs) {
        throw std::runtime_error("HC norm/quant Q8 digits differ from the split quantize");
    }
    const auto got_ds = f.download<uint8_t>(actual_ds, ds_bytes);
    const auto want_ds = f.download<uint8_t>(split_ds, ds_bytes);
    if (got_ds != want_ds) {
        throw std::runtime_error("HC norm/quant Q8 block scales differ from the split quantize");
    }
    const auto got_inject = f.download<float>(actual_inject, size_t(rows) * streams);
    const auto want_inject = f.download<float>(split_inject, size_t(rows) * streams);
    float peak = 1.0f;
    for (float value : want_inject) peak = std::fmax(peak, std::fabs(value));
    yuuka_test::compare("HC norm/quant Q8 injection", got_inject, want_inject, 2e-3f * peak);
}

float f16_to_float(uint16_t bits) {
    // Normal halfs only: the generator keeps the exponent inside [1, 30].
    const uint32_t sign = uint32_t(bits & 0x8000u) << 16;
    const uint32_t exponent = (bits >> 10) & 0x1fu;
    const uint32_t mantissa = bits & 0x3ffu;
    const uint32_t wide = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    float value = 0.0f;
    std::memcpy(&value, &wide, sizeof(value));
    return value;
}

uint16_t f16_pattern(size_t index) {
    // Small normal halfs with a repeating digit pattern, so the widened rows
    // stay in a range the Q8_1 quantization of the split route also serves.
    const uint16_t mantissa = uint16_t((index * 37u) % 1024u);
    const uint16_t exponent = uint16_t(10u + (index * 7u) % 6u);
    return uint16_t(((index * 13u) % 2u) << 15) | uint16_t(exponent << 10) | mantissa;
}

// check_reduce_combine_quant_q8 compares the fused routed-expert reduce +
// hyper-connection combine + norm/quantize op against the three split ops it
// replaces. Every output must be bit-identical, which is the contract that lets
// the planner drop the intermediate passes without moving the numerics.
void check_reduce_combine_quant_q8(yuuka_test::Fixture & f, int rows, int hidden, int used,
                                   bool expert_f16 = false, bool gate_bf16 = false,
                                   int row0 = 0) {
    using yuuka_test::check;
    using yuuka_test::compare;
    constexpr int streams = 4;
    const int width = streams * hidden;
    // A row-block submission advances every per-row span, so the case covers a
    // block that does not start at row zero exactly as the planner emits it.
    const size_t total_rows = size_t(row0) + rows;
    const size_t res_size = size_t(rows) * width;
    const size_t expert_size = size_t(rows) * used * hidden;
    const size_t ds_bytes = size_t(rows) * (width / 32) * 8;
    const uint64_t res_off = uint64_t(row0) * width * sizeof(float);
    const uint64_t sub_off = uint64_t(row0) * hidden * sizeof(float);
    const uint64_t expert_off = uint64_t(row0) * used * hidden * sizeof(float);
    const uint64_t weight_off = uint64_t(row0) * used * sizeof(float);
    const uint64_t stream_off = uint64_t(row0) * streams * sizeof(float);
    const uint64_t qs_off = uint64_t(row0) * width;
    const uint64_t ds_off = uint64_t(row0) * (width / 32) * 8;

    std::vector<float> residual(total_rows * width, 91.0f),
                       shared_out(total_rows * hidden, 92.0f),
                       shared_norm(total_rows * hidden, 93.0f),
                       weights(total_rows * used, 94.0f),
                       inject(total_rows * streams, 95.0f),
                       normw(size_t(streams) * hidden);
    for (size_t i = 0; i < residual.size(); ++i) residual[i] = float(int(i % 67) - 33) * 0.019f;
    for (size_t i = 0; i < shared_out.size(); ++i) shared_out[i] = float(int(i % 41) - 20) * 0.031f;
    for (size_t i = 0; i < shared_norm.size(); ++i) shared_norm[i] = float(int(i % 53) - 26) * 0.017f;
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = 0.05f + (i % 7) * 0.03f;
    for (size_t i = 0; i < inject.size(); ++i) inject[i] = float(int(i % 17) - 8) * 0.25f;
    for (size_t i = 0; i < normw.size(); ++i) normw[i] = 0.7f + (i % 31) * 0.09f;
    const auto inject_q8 = q8_weights(4, size_t(width));

    // Expert rows are stored as F16 when the op is asked to read them, so the
    // FP32 arm widens the very same halfs.
    const size_t expert_total = total_rows * used * hidden;
    std::vector<uint16_t> expert_half(expert_total);
    std::vector<float> expert(expert_total);
    for (size_t i = 0; i < expert_total; ++i) {
        expert_half[i] = f16_pattern(i);
        expert[i] = f16_to_float(expert_half[i]);
    }
    std::vector<float> gate(static_cast<size_t>(hidden));
    std::vector<uint16_t> gate_bits(static_cast<size_t>(hidden));
    for (size_t i = 0; i < gate.size(); ++i) {
        gate[i] = float(int(i % 29) - 14) * 0.011f;
        gate_bits[i] = to_bf16(gate[i]);
    }
    const uint32_t gate_dtype = gate_bf16 ? YUUKA_DTYPE_BF16 : YUUKA_DTYPE_F32;

    auto * expected_res = f.upload(residual);
    auto * actual_res = f.upload(residual);
    auto * expert_buf = f.upload(expert);
    auto * expert_half_buf = f.upload(expert_half);
    auto * weights_buf = f.upload(weights);
    auto * shared_out_buf = f.upload(shared_out);
    auto * shared_norm_buf = f.upload(shared_norm);
    auto * gate_buf = gate_bf16 ? f.upload(gate_bits) : f.upload(gate);
    auto * inject_buf = f.upload(inject);
    auto * normw_buf = f.upload(normw);
    auto * inject_w_buf = f.upload(inject_q8);
    auto * sub_out = f.alloc(total_rows * hidden * sizeof(float));
    auto * split_inject = f.alloc(total_rows * streams * sizeof(float));
    auto * split_scales = f.alloc(total_rows * streams * sizeof(float));
    auto * split_qs = f.alloc(total_rows * width);
    auto * split_ds = f.alloc(total_rows * (width / 32) * 8);
    auto * actual_inject = f.alloc(total_rows * streams * sizeof(float));
    auto * actual_scales = f.alloc(total_rows * streams * sizeof(float));
    auto * actual_qs = f.alloc(total_rows * width);
    auto * actual_ds = f.alloc(total_rows * (width / 32) * 8);

    // Split reference: reduce + shared, residual update, then norm/quantize.
    auto * split = f.plan();
    yuuka_op reduce{};
    reduce.code = YUUKA_OP_MOE_REDUCE_ADD;
    reduce.buf[0] = sub_out; reduce.buf[1] = expert_buf; reduce.buf[2] = weights_buf;
    reduce.buf[3] = shared_out_buf; reduce.buf[4] = gate_buf; reduce.buf[5] = shared_norm_buf;
    reduce.off[0] = sub_off; reduce.off[1] = expert_off; reduce.off[2] = weight_off;
    reduce.off[3] = sub_off; reduce.off[5] = sub_off;
    reduce.n[0] = hidden; reduce.n[1] = rows; reduce.n[2] = used;
    reduce.u[0] = 1;
    reduce.u[1] = gate_dtype;
    check(yuuka_plan_add(split, &reduce), "add split MoE reduce");
    yuuka_op combine{};
    combine.code = YUUKA_OP_HC_WRITE_COMBINE;
    combine.buf[0] = expected_res; combine.buf[1] = sub_out; combine.buf[2] = inject_buf;
    combine.off[0] = res_off; combine.off[1] = sub_off; combine.off[2] = stream_off;
    combine.n[0] = hidden; combine.n[1] = streams; combine.n[2] = rows;
    check(yuuka_plan_add(split, &combine), "add split HC write combine");
    yuuka_op quant{};
    quant.code = YUUKA_OP_HC_NORM_QUANT_Q8;
    quant.buf[0] = expected_res; quant.buf[1] = normw_buf; quant.buf[2] = inject_w_buf;
    quant.buf[3] = split_inject; quant.buf[4] = split_scales;
    quant.buf[5] = split_qs; quant.buf[6] = split_ds;
    quant.off[0] = res_off; quant.off[3] = stream_off; quant.off[4] = stream_off;
    quant.off[5] = qs_off; quant.off[6] = ds_off;
    quant.n[0] = hidden; quant.n[1] = streams; quant.n[2] = rows; quant.f[0] = 1e-6f;
    check(yuuka_plan_add(split, &quant), "add split HC norm/quant Q8");
    f.execute(split);

    auto * fused = f.plan();
    yuuka_op op{};
    op.code = YUUKA_OP_MOE_REDUCE_HC_COMBINE_Q8;
    op.buf[0] = actual_res; op.buf[1] = expert_f16 ? expert_half_buf : expert_buf;
    op.buf[2] = weights_buf; op.buf[3] = shared_out_buf; op.buf[4] = gate_buf;
    op.buf[5] = shared_norm_buf; op.buf[6] = inject_buf; op.buf[7] = normw_buf;
    op.buf[8] = inject_w_buf; op.buf[9] = actual_inject; op.buf[10] = actual_scales;
    op.buf[11] = actual_qs; op.buf[12] = actual_ds;
    op.off[0] = res_off; op.off[1] = expert_f16 ? expert_off / 2 : expert_off;
    op.off[2] = weight_off; op.off[3] = sub_off; op.off[5] = sub_off;
    op.off[6] = stream_off; op.off[9] = stream_off; op.off[10] = stream_off;
    op.off[11] = qs_off; op.off[12] = ds_off;
    op.n[0] = hidden; op.n[1] = streams; op.n[2] = rows; op.n[3] = used;
    op.f[0] = 1e-6f;
    op.u[0] = gate_dtype;
    if (expert_f16) op.flags = YUUKA_OP_FLAG_MOE_OUT_F16;
    check(yuuka_plan_add(fused, &op), "add fused MoE reduce + HC combine");
    auto bad = op;
    bad.n[1] = 2;
    if (yuuka_plan_add(fused, &bad) != YUUKA_ERR_INVALID_ARGUMENT) {
        throw std::runtime_error("fused MoE reduce + HC combine accepted a non-four-stream shape");
    }
    f.execute(fused);

    // Only the block the ops were given is compared; the surrounding rows must
    // stay untouched by both routes.
    const auto slice = [](std::vector<float> values, size_t offset, size_t count) {
        return std::vector<float>(values.begin() + offset, values.begin() + offset + count);
    };
    const auto bytes = [](std::vector<uint8_t> values, size_t offset, size_t count) {
        return std::vector<uint8_t>(values.begin() + offset, values.begin() + offset + count);
    };
    compare("fused MoE reduce residual",
            slice(f.download<float>(actual_res, total_rows * width), res_off / 4, res_size),
            slice(f.download<float>(expected_res, total_rows * width), res_off / 4, res_size), 0.0f);
    compare("fused MoE reduce injection",
            slice(f.download<float>(actual_inject, total_rows * streams), row0 * streams, size_t(rows) * streams),
            slice(f.download<float>(split_inject, total_rows * streams), row0 * streams, size_t(rows) * streams), 0.0f);
    compare("fused MoE reduce scales",
            slice(f.download<float>(actual_scales, total_rows * streams), row0 * streams, size_t(rows) * streams),
            slice(f.download<float>(split_scales, total_rows * streams), row0 * streams, size_t(rows) * streams), 0.0f);
    if (bytes(f.download<uint8_t>(actual_qs, total_rows * width), qs_off, res_size) !=
        bytes(f.download<uint8_t>(split_qs, total_rows * width), qs_off, res_size)) {
        throw std::runtime_error("fused MoE reduce Q8_1 digits differ from the split route");
    }
    if (bytes(f.download<uint8_t>(actual_ds, total_rows * (width / 32) * 8), ds_off, ds_bytes) !=
        bytes(f.download<uint8_t>(split_ds, total_rows * (width / 32) * 8), ds_off, ds_bytes)) {
        throw std::runtime_error("fused MoE reduce Q8_1 block scales differ from the split route");
    }
    std::printf("fused MoE reduce + HC combine rows=%d row0=%d hidden=%d used=%d f16=%d bf16gate=%d: pass\n",
                rows, row0, hidden, used, int(expert_f16), int(gate_bf16));
}

void check_fused_norm_inject(yuuka_test::Fixture & f, int rows, int hidden,
                             bool inject_q8 = false) {
    using yuuka_test::check;
    using yuuka_test::compare;
    constexpr int streams = 4;
    const int width = streams * hidden;
    std::vector<float> src(size_t(rows) * width), weights(size_t(streams) * hidden);
    for (size_t i = 0; i < src.size(); ++i) src[i] = float(int(i % 47) - 23) * 0.021f;
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = 0.7f + (i % 53) * 0.013f;
    std::vector<uint16_t> inject_w;
    std::vector<uint8_t> inject_q8_w;
    uint32_t ref_dtype = YUUKA_DTYPE_BF16;
    if (inject_q8) {
        inject_q8_w = q8_weights(4, width);
        ref_dtype = YUUKA_DTYPE_Q8_0;
    } else {
        inject_w.resize(size_t(4) * width);
        for (size_t i = 0; i < inject_w.size(); ++i) {
            inject_w[i] = uint16_t(0x3d00 + i % 509);
            if (i % 3 == 0) inject_w[i] |= 0x8000;
        }
    }
    const size_t normed_size = size_t(rows) * width;
    auto * src_buf = f.upload(src);
    auto * weight_buf = f.upload(weights);
    auto * inject_w_buf = inject_q8 ? f.upload(inject_q8_w) : f.upload(inject_w);
    auto * norm = f.alloc(size_t(rows) * width * sizeof(float));
    auto * rounded = f.alloc(size_t(rows) * width * sizeof(uint16_t));
    auto * expected = f.alloc(size_t(rows) * streams * sizeof(float));
    auto * actual = f.alloc(size_t(rows) * streams * sizeof(float));
    auto * bf16_only = f.alloc(size_t(rows) * streams * sizeof(float));
    auto * fp32_only = f.alloc(size_t(rows) * streams * sizeof(float));
    auto make = [&] {
        yuuka_op op{};
        op.code = YUUKA_OP_HC_NORM;
        op.buf[0] = src_buf; op.buf[1] = weight_buf; op.buf[2] = norm; op.buf[3] = rounded;
        op.n[0] = hidden; op.n[1] = streams; op.n[2] = rows; op.f[0] = 1e-6f;
        if (inject_q8) op.flags = YUUKA_OP_FLAG_HC_INJECT_Q8;
        return op;
    };
    auto * split = f.plan();
    auto op = make();
    check(yuuka_plan_add(split, &op), "add split HC norm");
    f.execute(split);
    const auto gemm_ref = [&](yuuka_buffer * out, const yuuka_buffer * x) {
        return inject_q8
            ? yuuka_gemm_wmma(f.stream, out, x, inject_w_buf, width, streams, rows,
                              ref_dtype, f.event)
            : yuuka_gemm(f.stream, out, x, inject_w_buf, width, streams, rows,
                         ref_dtype, f.event);
    };
    check(gemm_ref(expected, norm), "reference HC injection");
    check(yuuka_event_wait(f.event), "wait for reference HC injection");

    // An exact in-place norm is allowed; a shifted alias is not.
    auto * inplace_src = f.upload(src);
    auto * inplace = f.plan();
    op = make();
    op.buf[0] = inplace_src; op.buf[2] = inplace_src; op.buf[3] = nullptr;
    check(yuuka_plan_add(inplace, &op), "add in-place HC norm");
    auto overlapping = op;
    auto * big = f.alloc(src.size() * sizeof(float) + 16);
    check(yuuka_memcpy_h2d(big, src.data(), src.size() * sizeof(float)), "upload shifted HC norm");
    overlapping.buf[0] = big;
    overlapping.buf[2] = big;
    overlapping.off[2] = 4;
    if (yuuka_plan_add(inplace, &overlapping) != YUUKA_ERR_INVALID_ARGUMENT) {
        throw std::runtime_error("shifted in-place HC norm accepted");
    }
    f.execute(inplace);
    compare("in-place HC norm", f.download<float>(inplace_src, normed_size),
            f.download<float>(norm, normed_size), 0.0f);

    auto * fused = f.plan();
    op = make();
    op.buf[4] = inject_w_buf;
    op.buf[5] = actual;
    check(yuuka_plan_add(fused, &op), "add fused HC norm injection");
    auto bf16_op = op;
    bf16_op.buf[2] = nullptr;
    bf16_op.buf[5] = bf16_only;
    check(yuuka_plan_add(fused, &bf16_op), "add BF16-only HC norm injection");
    auto fp32_op = op;
    fp32_op.buf[3] = nullptr;
    fp32_op.buf[5] = fp32_only;
    check(yuuka_plan_add(fused, &fp32_op), "add FP32-only HC norm injection");
    auto invalid = op;
    invalid.buf[5] = inject_w_buf;
    if (yuuka_plan_add(fused, &invalid) != YUUKA_ERR_INVALID_ARGUMENT) {
        throw std::runtime_error("overlapping HC injection output accepted");
    }
    auto unwritten = make();
    unwritten.buf[2] = nullptr;
    unwritten.buf[3] = nullptr;
    if (yuuka_plan_add(fused, &unwritten) != YUUKA_ERR_INVALID_ARGUMENT) {
        throw std::runtime_error("HC norm without any output accepted");
    }
    f.execute(fused);
    const auto expected_host = f.download<float>(expected, size_t(rows) * streams);
    const float tolerance = inject_tolerance(inject_q8, expected_host);
    compare("fused HC norm injection", f.download<float>(actual, size_t(rows) * streams),
            expected_host, tolerance);
    compare("BF16-only HC norm injection", f.download<float>(bf16_only, size_t(rows) * streams),
            expected_host, tolerance);
    compare("FP32-only HC norm injection", f.download<float>(fp32_only, size_t(rows) * streams),
            expected_host, tolerance);
    compare("BF16-only and FP32 HC norm injection", f.download<float>(bf16_only, size_t(rows) * streams),
            f.download<float>(actual, size_t(rows) * streams), 0.0f);
}

void check_fused_write_norm_inject(yuuka_test::Fixture & f, int rows, int hidden,
                                   bool inject_q8 = false) {
    using yuuka_test::check;
    using yuuka_test::compare;
    constexpr int streams = 4;
    const int width = streams * hidden;
    const size_t size = size_t(rows) * width;
    std::vector<float> residual(size), sub(size_t(rows) * hidden), gates(size_t(rows) * streams);
    std::vector<float> weights(size_t(streams) * hidden);
    for (size_t i = 0; i < residual.size(); ++i) residual[i] = float(int(i % 211) - 105) * 0.0021f;
    for (size_t i = 0; i < sub.size(); ++i) sub[i] = float(int(i % 179) - 89) * 0.0067f;
    for (size_t i = 0; i < gates.size(); ++i) gates[i] = float(int(i % 71) - 35) * 0.03f;
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = 0.7f + (i % 53) * 0.013f;
    std::vector<uint16_t> inject_w;
    std::vector<uint8_t> inject_q8_w;
    uint32_t ref_dtype = YUUKA_DTYPE_BF16;
    if (inject_q8) {
        inject_q8_w = q8_weights(4, width);
        ref_dtype = YUUKA_DTYPE_Q8_0;
    } else {
        inject_w.resize(size_t(4) * width);
        for (size_t i = 0; i < inject_w.size(); ++i) {
            inject_w[i] = uint16_t(0x3d00 + i % 509);
            if (i % 3 == 0) inject_w[i] |= 0x8000;
        }
    }
    auto * expected_res = f.upload(residual);
    auto * actual_res = f.upload(residual);
    auto * sub_buf = f.upload(sub);
    auto * gate_buf = f.upload(gates);
    auto * weight_buf = f.upload(weights);
    auto * inject_w_buf = inject_q8 ? f.upload(inject_q8_w) : f.upload(inject_w);
    auto * expected_norm = f.alloc(size * sizeof(float));
    auto * expected_bf16 = f.alloc(size * sizeof(uint16_t));
    auto * actual_norm = f.alloc(size * sizeof(float));
    auto * actual_bf16 = f.alloc(size * sizeof(uint16_t));
    auto * expected = f.alloc(size_t(rows) * streams * sizeof(float));
    auto * actual = f.alloc(size_t(rows) * streams * sizeof(float));

    auto * split = f.plan();
    yuuka_op combine{};
    combine.code = YUUKA_OP_HC_WRITE_COMBINE;
    combine.buf[0] = expected_res; combine.buf[1] = sub_buf; combine.buf[2] = gate_buf;
    combine.n[0] = hidden; combine.n[1] = streams; combine.n[2] = rows;
    check(yuuka_plan_add(split, &combine), "add split HC write combine");
    yuuka_op norm{};
    norm.code = YUUKA_OP_HC_NORM;
    norm.buf[0] = expected_res; norm.buf[1] = weight_buf;
    norm.buf[2] = expected_norm; norm.buf[3] = expected_bf16;
    norm.n[0] = hidden; norm.n[1] = streams; norm.n[2] = rows; norm.f[0] = 1e-6f;
    check(yuuka_plan_add(split, &norm), "add split HC norm");
    f.execute(split);
    const auto gemm_ref = [&](yuuka_buffer * out, const yuuka_buffer * x) {
        return inject_q8
            ? yuuka_gemm_wmma(f.stream, out, x, inject_w_buf, width, streams, rows,
                              ref_dtype, f.event)
            : yuuka_gemm(f.stream, out, x, inject_w_buf, width, streams, rows,
                         ref_dtype, f.event);
    };
    check(gemm_ref(expected, expected_norm), "reference HC write/norm injection");
    check(yuuka_event_wait(f.event), "wait for reference HC write/norm injection");

    auto * fused = f.plan();
    yuuka_op op{};
    op.code = YUUKA_OP_HC_WRITE_NORM;
    op.buf[0] = actual_res; op.buf[1] = sub_buf; op.buf[2] = gate_buf;
    op.buf[3] = weight_buf; op.buf[4] = actual_norm; op.buf[5] = actual_bf16;
    op.buf[6] = inject_w_buf; op.buf[7] = actual;
    op.n[0] = hidden; op.n[1] = streams; op.n[2] = rows; op.f[0] = 1e-6f;
    if (inject_q8) op.flags = YUUKA_OP_FLAG_HC_INJECT_Q8;
    check(yuuka_plan_add(fused, &op), "add fused HC write/norm injection");
    auto missing = op;
    missing.buf[4] = nullptr;
    missing.buf[5] = nullptr;
    if (yuuka_plan_add(fused, &missing) != YUUKA_ERR_INVALID_ARGUMENT) {
        throw std::runtime_error("HC write/norm without any norm output accepted");
    }
    auto aliased = op;
    aliased.buf[7] = op.buf[2];
    if (yuuka_plan_add(fused, &aliased) != YUUKA_ERR_INVALID_ARGUMENT) {
        throw std::runtime_error("HC write/norm injection output aliasing the active inject accepted");
    }
    aliased = op;
    aliased.buf[7] = op.buf[4];
    if (yuuka_plan_add(fused, &aliased) != YUUKA_ERR_INVALID_ARGUMENT) {
        throw std::runtime_error("HC write/norm injection output aliasing the FP32 norm accepted");
    }
    f.execute(fused);
    compare("fused HC write residual", f.download<float>(actual_res, size),
            f.download<float>(expected_res, size), 0.0f);
    compare("fused HC write norm", f.download<float>(actual_norm, size),
            f.download<float>(expected_norm, size), 0.0f);
    if (f.download<uint16_t>(actual_bf16, size) != f.download<uint16_t>(expected_bf16, size)) {
        throw std::runtime_error("fused HC write BF16 norm differs");
    }
    const auto expected_host = f.download<float>(expected, size_t(rows) * streams);
    compare("fused HC write injection", f.download<float>(actual, size_t(rows) * streams),
            expected_host, inject_tolerance(inject_q8, expected_host));

    // The BF16-only experiment skips the FP32 norm write while keeping the same
    // injection and residual.
    auto * bf16_only = f.plan();
    auto * bf16_res = f.upload(residual);
    op.buf[0] = bf16_res; op.buf[1] = sub_buf; op.buf[2] = gate_buf;
    op.buf[4] = nullptr;
    op.buf[7] = expected;
    check(yuuka_plan_add(bf16_only, &op), "add BF16-only HC write/norm injection");
    f.execute(bf16_only);
    compare("BF16-only HC write residual", f.download<float>(bf16_res, size),
            f.download<float>(expected_res, size), 0.0f);
    compare("BF16-only HC write injection", f.download<float>(expected, size_t(rows) * streams),
            f.download<float>(actual, size_t(rows) * streams), 0.0f);
}

} // namespace

int main() {
    yuuka_device * device = nullptr;
    if (yuuka_device_open(0, &device) != YUUKA_OK) {
        std::fprintf(stderr, "SKIP: no HIP device: %s\n", yuuka_last_error());
        return 77;
    }
    try {
        yuuka_test::Fixture fixture(device);
        fixture.init();
        run_case(fixture, 1, false);
        run_case(fixture, 19, false);
        run_case(fixture, 1, true);
        run_case(fixture, 19, true);
        for (int rows : {1, 19, 64}) {
            for (int offset : {0, 4}) {
                run_case(fixture, rows, false, 2560, offset);
                run_case(fixture, rows, true, 2560, offset, 1);
            }
        }
        run_case(fixture, 128, false, 2560, 0);
        run_case(fixture, 7, false, 2562, 0);
        check_norm_order(fixture, 2560);
        check_norm_order(fixture, 2564);
        for (int rows : {73, 347, 512}) {
            check_write_norm(fixture, rows, 2560, 0);
        }
        check_write_norm(fixture, 73, 2564, 1);
        for (int rows : {32, 73, 347, 512}) {
            check_up_mix(fixture, rows, 2560, 320, 0);
        }
        check_up_mix(fixture, 32, 256, 64, 1);
        for (int rows : {64, 73, 512}) {
            check_fused_norm_inject(fixture, rows, 2560);
            check_fused_write_norm_inject(fixture, rows, 2560);
        }
    check_fused_norm_inject(fixture, 73, 2564);
    check_fused_write_norm_inject(fixture, 73, 2564);
    // The Qwen4 target mixes four streams of a 2048-wide hidden state with a
    // 256-wide low rank.
    run_case(fixture, 19, false, 2048, 0);
    run_case(fixture, 19, true, 2048, 0, 1);
    check_norm_order(fixture, 2048);
    for (int rows : {64, 73}) {
        check_fused_norm_inject(fixture, rows, 2048);
        check_fused_write_norm_inject(fixture, rows, 2048);
    }
    // The qwen4 checkpoint stores the four-channel injection weights as Q8_0,
    // so the norm kernel decodes them directly with the new flag.
    for (int rows : {64, 512}) {
        check_fused_norm_inject(fixture, rows, 2048, true);
        check_fused_write_norm_inject(fixture, rows, 2048, true);
    }
    check_fused_norm_inject(fixture, 73, 2560, true);
    check_fused_write_norm_inject(fixture, 73, 2560, true);
    check_write_norm(fixture, 73, 2048, 0);
    check_up_mix(fixture, 73, 2048, 256, 0);
    for (int rows : {128, 130, 512}) {
        check_up_mix_q8(fixture, rows, 2048, 256);
    }
    check_up_mix_q8(fixture, 128, 2560, 320);
    for (int rows : {64, 128, 512}) {
        check_norm_quant_q8(fixture, rows, 2048);
    }
    check_norm_quant_q8(fixture, 73, 2560);
    // The fused reduce + combine + norm/quant pass must reproduce the three
    // split ops bit for bit, including the F16 expert rows and the BF16 gate.
    for (int rows : {1, 7, 64, 129, 512}) {
        check_reduce_combine_quant_q8(fixture, rows, 2048, 8);
    }
    check_reduce_combine_quant_q8(fixture, 64, 2048, 8, true);
    check_reduce_combine_quant_q8(fixture, 129, 2048, 8, false, true);
    check_reduce_combine_quant_q8(fixture, 64, 2560, 4);
    check_reduce_combine_quant_q8(fixture, 32, 2048, 1);
    // Row-block submissions start at a nonzero row, so the per-row spans of the
    // fused op must advance exactly like the split ops.
    check_reduce_combine_quant_q8(fixture, 512, 2048, 8, false, false, 512);
    check_reduce_combine_quant_q8(fixture, 512, 2048, 8, true, true, 1024);
    check_reduce_combine_quant_q8(fixture, 129, 2048, 8, false, false, 7);
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    return 0;
}
