// rocBLAS and BF16 routes: the FP16 and BF16 GEMMs, the dequant-plus-BLAS
// pair, the streaming LM head, and the gated Q8_1 fusions.

#include "prefill_fixture.h"

namespace {



// Use the binary16 spacing and the default nearest-even rounding mode as
// the independent CPU oracle for the finite operand range of the fixture.
float round_pair_fp16(float value) {
    int exponent = 0;
    std::frexp(value, &exponent);
    const int precision = std::min(24, 11 - exponent);
    return std::ldexp(std::nearbyint(std::ldexp(value, precision)), -precision);
}


bool test_prefill_q8_pair(yuuka_device * device, yuuka_stream * stream,
                          yuuka_event * event, int64_t rows, bool exact_sum,
                          std::mt19937 & rng) {
    constexpr int64_t width = 2560, rank = 32, stride = width / 32 * 34;
    const size_t valid = rows * rank;
    std::uniform_real_distribution<float> input(-0.5f, 0.5f);
    std::uniform_int_distribution<int> exact_input(-7, 7);
    std::vector<float> x(width * rows);
    for (float & value : x) {
        // After FP16 rounding this fixture is on a 1/64 grid. A value just
        // above the grid point also makes the operand conversion observable.
        value = exact_sum ? std::nextafter(std::ldexp(float(exact_input(rng)), -6), 1.0f)
                          : input(rng);
    }
    std::vector<float> rounded_x(x.size());
    std::transform(x.begin(), x.end(), rounded_x.begin(), round_pair_fp16);
    std::vector<uint8_t> weights[2];
    Buffer packed[2], output[2], activation;
    const std::vector<float> sentinel(valid + rank, kGemmSentinel);
    bool ok = alloc(device, activation, x.size() * sizeof(float)) && upload_vec(activation, x);
    for (int p = 0; p < 2; ++p) {
        weights[p] = pack_weights(YUUKA_DTYPE_Q8_0, rng, width, rank);
        for (size_t offset = 0; offset < weights[p].size(); offset += 34) {
            uint8_t * block = weights[p].data() + offset;
            const int scale_index = offset / 34 % 5;
            const float scale = exact_sum ? std::ldexp(float(scale_index), -10)
                                          : scale_index * 0.00075f;
            put_half(block, scale);
            block[2] = 0x80;
            block[33] = 0x7f;
        }
        ok = ok && alloc(device, packed[p], weights[p].size()) &&
             alloc(device, output[p], sentinel.size() * sizeof(float)) &&
             upload_vec(packed[p], weights[p]) && upload_vec(output[p], sentinel);
    }
    yuuka_plan * plan = nullptr;
    if (ok) {
        yuuka_op op{};
        op.code = YUUKA_OP_PREFILL_Q8_0_PAIR;
        op.buf[0] = packed[0].buf;
        op.buf[1] = packed[1].buf;
        op.buf[2] = activation.buf;
        op.buf[3] = output[0].buf;
        op.buf[4] = output[1].buf;
        op.n[0] = width;
        op.n[1] = rank;
        op.n[2] = rows;
        op.u[0] = op.u[1] = YUUKA_DTYPE_Q8_0;
        ok = check_status(yuuka_plan_create(device, &plan), "create Q8_0 pair plan") &&
             check_status(yuuka_plan_add(plan, &op), "add Q8_0 pair") &&
             execute(plan, stream, event, 0);
    }
    for (int p = 0; p < 2 && ok; ++p) {
        std::vector<float> got(sentinel.size());
        ok = download_vec(output[p], got) &&
             std::equal(got.begin() + valid, got.end(), sentinel.begin() + valid);
        std::vector<float> baseline(sentinel.size());
        ok = ok && check_status(yuuka_gemm_wmma(stream, output[p].buf, activation.buf,
                                        packed[p].buf, width, rank, rows, YUUKA_DTYPE_Q8_0, event),
                         "original Q8_0 projection") &&
             check_status(yuuka_event_wait(event), "original Q8_0 projection wait") &&
             download_vec(output[p], baseline);
        if (!ok || std::memcmp(got.data(), baseline.data(), valid * sizeof(float)) != 0) {
            std::fprintf(stderr, "Q8_0 pair differs from original WMMA output %d\n", p);
            ok = false;
            break;
        }
        std::vector<float> rounded_w(width * rank);
        for (int64_t c = 0; c < rank; ++c) {
            const uint8_t * packed_row = weights[p].data() + c * stride;
            for (int64_t k = 0; k < width; k += 32) {
                const uint8_t * block = packed_row + k / 32 * 34;
                const float d = half_to_float(uint16_t(block[0] | (block[1] << 8)));
                for (int l = 0; l < 32; ++l) {
                    rounded_w[c * width + k + l] = round_pair_fp16(d * int8_t(block[2 + l]));
                }
            }
        }
        double max_diff = 0;
        for (int64_t i = 0; i < rows && ok; ++i) {
            for (int64_t c = 0; c < rank; ++c) {
                double expected = 0;
                for (int64_t k = 0; k < width; ++k) {
                    expected += double(rounded_w[c * width + k]) * rounded_x[i * width + k];
                }
                const double diff = std::fabs(got[i * rank + c] - expected);
                // The dyadic fixture bounds the integer numerator of every
                // partial sum below 2^24. The random fixture checks exact
                // legacy WMMA parity above and reports its CPU differential.
                ok = ok && std::isfinite(diff) && (!exact_sum || diff <= 1e-5);
                max_diff = std::max(max_diff, diff);
            }
        }
        std::printf("Q8_0 pair, %lld rows, output %d, %s: %s (CPU max abs %.3g)\n",
                    static_cast<long long>(rows), p, exact_sum ? "exact-sum" : "random",
                    ok ? "ok" : "FAILED", max_diff);
    }
    yuuka_plan_destroy(plan);
    for (int p = 0; p < 2; ++p) {
        release(output[p]);
        release(packed[p]);
    }
    release(activation);
    return ok;
}


// test_prefill_q8_pair_wide runs the route-0 and route-1 Q8_0 paired kernels on
// identical inputs and requires byte-identical outputs and intact sentinel rows.
bool test_prefill_q8_pair_wide(yuuka_device * device, yuuka_stream * stream,
                               yuuka_event * event, int64_t rows, std::mt19937 & rng) {
    constexpr int64_t width = 2048, rank = 32;
    const size_t valid = rows * rank;
    std::uniform_real_distribution<float> input(-0.5f, 0.5f);
    std::vector<float> x(width * rows);
    for (float & value : x) value = input(rng);
    std::vector<uint8_t> weights[2];
    Buffer packed[2], base[2], wide[2], activation;
    const std::vector<float> sentinel(valid + rank, kGemmSentinel);
    bool ok = alloc(device, activation, x.size() * sizeof(float)) && upload_vec(activation, x);
    for (int p = 0; p < 2; ++p) {
        weights[p] = pack_weights(YUUKA_DTYPE_Q8_0, rng, width, rank);
        ok = ok && alloc(device, packed[p], weights[p].size()) &&
             alloc(device, base[p], sentinel.size() * sizeof(float)) &&
             alloc(device, wide[p], sentinel.size() * sizeof(float)) &&
             upload_vec(packed[p], weights[p]) && upload_vec(base[p], sentinel) &&
             upload_vec(wide[p], sentinel);
    }
    yuuka_plan * plan = nullptr;
    if (ok) {
        yuuka_op op{};
        op.code = YUUKA_OP_PREFILL_Q8_0_PAIR;
        op.buf[0] = packed[0].buf;
        op.buf[1] = packed[1].buf;
        op.buf[2] = activation.buf;
        op.n[0] = width;
        op.n[1] = rank;
        op.n[2] = rows;
        op.u[0] = op.u[1] = YUUKA_DTYPE_Q8_0;
        op.buf[3] = base[0].buf;
        op.buf[4] = base[1].buf;
        op.route = YUUKA_ROUTE_DEFAULT;
        yuuka_op wide_op = op;
        wide_op.route = YUUKA_ROUTE_PREFILL_PAIR_WIDE;
        wide_op.buf[3] = wide[0].buf;
        wide_op.buf[4] = wide[1].buf;
        ok = check_status(yuuka_plan_create(device, &plan), "create wide Q8_0 pair plan") &&
             check_status(yuuka_plan_add(plan, &op), "add route-0 Q8_0 pair") &&
             check_status(yuuka_plan_add(plan, &wide_op), "add wide Q8_0 pair") &&
             execute(plan, stream, event, 0);
    }
    for (int p = 0; p < 2 && ok; ++p) {
        std::vector<float> got_base(sentinel.size()), got_wide(sentinel.size());
        ok = download_vec(base[p], got_base) && download_vec(wide[p], got_wide) &&
             std::equal(got_base.begin() + valid, got_base.end(), sentinel.begin() + valid) &&
             std::equal(got_wide.begin() + valid, got_wide.end(), sentinel.begin() + valid);
        if (!ok || std::memcmp(got_base.data(), got_wide.data(), valid * sizeof(float)) != 0) {
            std::fprintf(stderr, "wide Q8_0 pair differs from route 0 at %lld rows, output %d\n",
                         static_cast<long long>(rows), p);
            ok = false;
            break;
        }
    }
    if (plan != nullptr) yuuka_plan_destroy(plan);
    for (int p = 0; p < 2; ++p) {
        release(wide[p]);
        release(base[p]);
        release(packed[p]);
    }
    release(activation);
    std::printf("Q8_0 wide pair, %lld rows: %s\n", static_cast<long long>(rows),
                ok ? "ok" : "FAILED");
    return ok;
}

bool test_prefill_narrow_pair(yuuka_device * device, yuuka_stream * stream,
                              yuuka_event * event, yuuka_dtype dtype, const char * name,
                              int64_t rows, std::mt19937 & rng) {
    constexpr int64_t width = 2048, rank = 32;
    const size_t valid = rows * rank;
    std::uniform_real_distribution<float> input(-0.5f, 0.5f);
    std::vector<float> x(width * rows);
    for (float & value : x) value = input(rng);
    std::vector<uint8_t> weights[2];
    Buffer packed[2], output[2], activation, wide_output[2];
    const std::vector<float> sentinel(valid + rank, kGemmSentinel);
    bool ok = alloc(device, activation, x.size() * sizeof(float)) && upload_vec(activation, x);
    for (int p = 0; p < 2; ++p) {
        weights[p] = pack_weights(dtype, rng, width, rank);
        ok = ok && alloc(device, packed[p], weights[p].size()) &&
             alloc(device, output[p], sentinel.size() * sizeof(float)) &&
             alloc(device, wide_output[p], sentinel.size() * sizeof(float)) &&
             upload_vec(packed[p], weights[p]) && upload_vec(output[p], sentinel) &&
             upload_vec(wide_output[p], sentinel);
    }
    yuuka_plan * plan = nullptr;
    if (ok) {
        yuuka_op op{};
        op.code = YUUKA_OP_PREFILL_Q8_0_PAIR;
        op.buf[0] = packed[0].buf;
        op.buf[1] = packed[1].buf;
        op.buf[2] = activation.buf;
        op.buf[3] = output[0].buf;
        op.buf[4] = output[1].buf;
        op.n[0] = width;
        op.n[1] = rank;
        op.n[2] = rows;
        op.u[0] = op.u[1] = dtype;
        yuuka_op wide_op = op;
        wide_op.route = YUUKA_ROUTE_PREFILL_PAIR_WIDE;
        wide_op.buf[3] = wide_output[0].buf;
        wide_op.buf[4] = wide_output[1].buf;
        ok = check_status(yuuka_plan_create(device, &plan), "create narrow pair plan") &&
             check_status(yuuka_plan_add(plan, &op), "add narrow pair") &&
             check_status(yuuka_plan_add(plan, &wide_op), "add wide narrow pair") &&
             execute(plan, stream, event, 0);
    }
    for (int p = 0; p < 2 && ok; ++p) {
        std::vector<float> got(sentinel.size());
        std::vector<float> got_wide(sentinel.size());
        ok = download_vec(output[p], got) && download_vec(wide_output[p], got_wide) &&
             std::equal(got.begin() + valid, got.end(), sentinel.begin() + valid) &&
             std::equal(got_wide.begin() + valid, got_wide.end(), sentinel.begin() + valid);
        if (!ok || std::memcmp(got.data(), got_wide.data(), valid * sizeof(float)) != 0) {
            std::fprintf(stderr, "%s wide narrow pair differs from route 0 at %lld rows, output %d\n",
                         name, static_cast<long long>(rows), p);
            ok = false;
            break;
        }
        std::vector<float> baseline(sentinel.size());
        ok = ok && check_status(yuuka_gemm_wmma(stream, output[p].buf, activation.buf,
                                        packed[p].buf, width, rank, rows, dtype, event),
                         "separate narrow projection") &&
             check_status(yuuka_event_wait(event), "separate narrow projection wait") &&
             download_vec(output[p], baseline);
        if (!ok || std::memcmp(got.data(), baseline.data(), valid * sizeof(float)) != 0) {
            std::fprintf(stderr, "%s narrow pair differs from original WMMA output %d\n",
                         name, p);
            ok = false;
            break;
        }
    }
    yuuka_plan_destroy(plan);
    for (int p = 0; p < 2; ++p) {
        release(wide_output[p]);
        release(output[p]);
        release(packed[p]);
    }
    release(activation);
    std::printf("%s narrow pair + wide, %lld rows: %s\n", name,
                static_cast<long long>(rows), ok ? "ok" : "FAILED");
    return ok;
}

bool test_silu_mul_quant_q8_1(yuuka_device * device, yuuka_stream * stream,
                             yuuka_event * event, std::mt19937 & rng) {
    constexpr uint64_t width = 256, rows = 17, channels = 65, offset = 16;
    constexpr uint64_t count = width * rows;
    constexpr uint64_t float_prefix = offset / sizeof(float);
    std::vector<float> gate(count + float_prefix), up(count + float_prefix);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    for (uint64_t i = 32; i < count; ++i) {
        gate[i + float_prefix] = dist(rng);
        up[i + float_prefix] = dist(rng);
    }
    // The first block is zero. The second has an exact amax of 127 and
    // positive and negative halfway values to exercise nearest-even rounding.
    for (uint64_t i = 32; i < 64; ++i) {
        gate[i + float_prefix] = 32.0f;
        up[i + float_prefix] = (i == 32 ? 127.0f : i % 2 ? -1.5f : 0.5f) / 32.0f;
    }
    const auto weights = pack_weights(YUUKA_DTYPE_Q4_K, rng, width, channels);
    Buffer gb, ub, ab, qb, sb, wb, ob;
    bool ok = alloc(device, gb, gate.size() * sizeof(float)) &&
              alloc(device, ub, up.size() * sizeof(float)) &&
              alloc(device, ab, count * sizeof(float)) &&
              alloc(device, qb, count + offset) &&
              alloc(device, sb, count / 4 + offset) &&
              alloc(device, wb, weights.size()) &&
              alloc(device, ob, rows * channels * sizeof(float)) &&
              upload_vec(gb, gate) && upload_vec(ub, up) && upload_vec(wb, weights);
    const auto run = [&](bool fused) {
        yuuka_plan * plan = nullptr;
        if (!check_status(yuuka_plan_create(device, &plan), "SwiGLU Q8_1 plan")) return false;
        yuuka_op quantize{};
        quantize.n[0] = width;
        quantize.n[1] = rows;
        bool success = true;
        if (fused) {
            quantize.code = YUUKA_OP_SILU_MUL_QUANT_Q8_1;
            quantize.buf[0] = gb.buf;
            quantize.buf[1] = ub.buf;
            quantize.buf[2] = qb.buf;
            quantize.buf[3] = sb.buf;
            for (int i = 0; i < 4; ++i) quantize.off[i] = offset;
        } else {
            yuuka_op silu{};
            silu.code = YUUKA_OP_SILU_MUL;
            silu.n[0] = count;
            silu.buf[0] = gb.buf;
            silu.buf[1] = ub.buf;
            silu.buf[2] = ab.buf;
            silu.off[0] = silu.off[1] = offset;
            success = check_status(yuuka_plan_add(plan, &silu), "add separate SwiGLU");
            quantize.code = YUUKA_OP_QUANT_Q8_1;
            quantize.buf[0] = ab.buf;
            quantize.buf[1] = qb.buf;
            quantize.buf[2] = sb.buf;
        }
        yuuka_op down{};
        down.code = YUUKA_OP_GEMM;
        down.buf[0] = wb.buf;
        down.buf[1] = qb.buf;
        down.buf[2] = ob.buf;
        down.buf[3] = sb.buf;
        down.off[1] = down.off[3] = fused ? offset : 0;
        down.n[0] = width;
        down.n[1] = channels;
        down.n[2] = rows;
        down.n[3] = 0;
        down.u[0] = YUUKA_DTYPE_Q4_K;
        down.u[1] = YUUKA_GEMM_PATH_MMQ;
        down.u[2] = 64;
        down.u[3] = 0;
        success = success && check_status(yuuka_plan_add(plan, &quantize), "add SwiGLU Q8_1 quantizer") &&
            check_status(yuuka_plan_add(plan, &down), "add down MMQ") && execute(plan, stream, event, 0);
        yuuka_plan_destroy(plan);
        return success;
    };
    std::vector<int8_t> want_q(count), got_q(count);
    std::vector<float> want_scales(count / 16), got_scales(count / 16);
    std::vector<float> activated(count), want_out(rows * channels), got_out(rows * channels);
    ok = ok && run(false) && download_vec(ab, activated) && download_vec(qb, want_q) &&
        download_vec(sb, want_scales) && download_vec(ob, want_out) &&
        check_q8_1("SwiGLU Q8_1", activated, want_q, want_scales, width, rows);
    for (int rep = 0; ok && rep < 2; ++rep) {
        ok = run(true) &&
            check_status(yuuka_memcpy_d2h_at(got_q.data(), qb.buf, offset, count), "SwiGLU digits") &&
            check_status(yuuka_memcpy_d2h_at(got_scales.data(), sb.buf, offset, count / 4), "SwiGLU scales") &&
            download_vec(ob, got_out) && got_q == want_q && got_scales == want_scales &&
            got_out == want_out;
    }
    for (Buffer * buf : {&gb, &ub, &ab, &qb, &sb, &wb, &ob}) release(*buf);
    std::printf("SwiGLU Q8_1 and down MMQ: %s\n", ok ? "ok" : "FAILED");
    return ok;
}


bool test_bf16_cast(yuuka_device * device, yuuka_stream * stream, yuuka_event * event) {
    const std::vector<uint32_t> bits{
        0x3f808000, 0x3f818000, 0xbf818000, 0x3f808001, 0x3f807fff, 0x80000000,
        0x7f800000, 0xff800000, 0x7f800001, 0xffbf1234, 0x00008000, 0x00008001,
    };
    const std::vector<uint16_t> expected{
        0x3f80, 0x3f82, 0xbf82, 0x3f81, 0x3f80, 0x8000,
        0x7f80, 0xff80, 0x7fc0, 0xffff, 0x0000, 0x0001,
    };
    bool ok = true;
    for (size_t offset : {size_t(0), size_t(1)}) {
        Buffer src, dst;
        yuuka_plan * plan = nullptr;
        std::vector<uint16_t> out(bits.size() + offset, 0xffff);
        ok = ok && alloc(device, src, bits.size() * 4) && upload_vec(src, bits) &&
             alloc(device, dst, out.size() * 2) && upload_vec(dst, out) &&
             check_status(yuuka_plan_create(device, &plan), "create BF16 cast plan");
        if (ok) {
            yuuka_op cast{};
            cast.code = YUUKA_OP_CAST_BF16;
            cast.buf[0] = src.buf;
            cast.buf[1] = dst.buf;
            cast.n[0] = bits.size() - offset;
            cast.off[0] = offset * 4;
            cast.off[1] = offset * 2;
            ok = check_status(yuuka_plan_add(plan, &cast), "add BF16 cast") &&
                 execute(plan, stream, event, 0) && download_vec(dst, out) &&
                 std::equal(expected.begin() + offset, expected.end(), out.begin() + offset);
        }
        yuuka_plan_destroy(plan);
        release(dst);
        release(src);
    }
    std::printf("BF16 RNE cast, aligned and shifted: %s\n", ok ? "ok" : "FAILED");
    return ok;
}

bool test_hc_packed_input(yuuka_device * device, yuuka_stream * stream, yuuka_event * event,
                          const Buffer & residual, const std::vector<float> & initial,
                          const yuuka_op & down) {
    constexpr size_t rows = 512, hidden = 2560, streams = 4, width = hidden * streams;
    std::vector<float> weight(width), sub_out(rows * hidden), inject(rows * streams);
    std::vector<uint16_t> inject_w(width * streams);
    for (size_t i = 0; i < weight.size(); ++i) weight[i] = 0.75f + (i % 61) / 128.0f;
    for (size_t i = 0; i < sub_out.size(); ++i) sub_out[i] = float(int(i % 79) - 39) / 256.0f;
    for (size_t i = 0; i < inject.size(); ++i) inject[i] = float(int(i % 23) - 11) / 32.0f;
    for (size_t i = 0; i < inject_w.size(); ++i) inject_w[i] = bf16_bits(float(int(i % 51) - 25) / 256.0f);
    Buffer w, sub, gate, gate_w, gate_out, norm_out, scales;
    bool ok = alloc(device, w, weight.size() * sizeof(float)) && upload_vec(w, weight) &&
              alloc(device, sub, sub_out.size() * sizeof(float)) && upload_vec(sub, sub_out) &&
              alloc(device, gate, inject.size() * sizeof(float)) && upload_vec(gate, inject) &&
              alloc(device, gate_w, inject_w.size() * sizeof(uint16_t)) && upload_vec(gate_w, inject_w) &&
              alloc(device, gate_out, inject.size() * sizeof(float)) &&
              alloc(device, norm_out, initial.size() * sizeof(float)) &&
              alloc(device, scales, inject.size() * sizeof(float));

    const size_t output_size = rows * down.n[1];
    std::vector<float> ref(output_size), actual(output_size);
    std::vector<uint16_t> row_bf16(initial.size()), packed_bf16(initial.size());
    const std::vector<float> poison(output_size, std::numeric_limits<float>::quiet_NaN());
    const auto read = [&](std::vector<float> & data) {
        return check_status(yuuka_memcpy_d2h_at(data.data(), down.buf[2], down.off[2],
                                         data.size() * sizeof(float)), "download HC down");
    };
    for (bool write : {false, true}) {
        for (bool reconstruct : {false, true}) {
            yuuka_plan * control = nullptr;
            yuuka_plan * packed = nullptr;
            ok = ok && check_status(yuuka_plan_create(device, &control), "create HC control plan") &&
                       check_status(yuuka_plan_create(device, &packed), "create HC packed input plan");
            if (ok) {
                yuuka_op norm{};
                norm.code = write ? YUUKA_OP_HC_WRITE_NORM : YUUKA_OP_HC_NORM;
                norm.n[0] = hidden;
                norm.n[1] = streams;
                norm.n[2] = rows;
                norm.f[0] = 1e-6f;
                norm.buf[0] = residual.buf;
                norm.buf[write ? 3 : 1] = w.buf;
                norm.buf[write ? 5 : 3] = down.buf[1];
                norm.buf[write ? 6 : 4] = gate_w.buf;
                norm.buf[write ? 7 : 5] = gate_out.buf;
                if (write) {
                    norm.buf[1] = sub.buf;
                    norm.buf[2] = gate.buf;
                    norm.flags = YUUKA_OP_FLAG_TAIL;
                }
                if (reconstruct) {
                    norm.flags |= YUUKA_OP_FLAG_HC_NORM_SCALES;
                    norm.buf[8] = scales.buf;
                } else {
                    norm.buf[write ? 4 : 2] = norm_out.buf;
                }

                auto row_major = down;
                row_major.flags |= norm.flags & YUUKA_OP_FLAG_TAIL;
                auto packed_down = row_major;
                packed_down.flags |= YUUKA_OP_FLAG_HC_PACKED_INPUT;
                auto bad_producer = norm;
                bad_producer.flags |= YUUKA_OP_FLAG_HC_PACKED_INPUT;
                ok = yuuka_plan_add(packed, &packed_down) == YUUKA_ERR_INVALID_ARGUMENT &&
                     yuuka_plan_add(packed, &bad_producer) == YUUKA_ERR_INVALID_ARGUMENT &&
                     check_status(yuuka_plan_add(control, &norm), "add row-major HC norm") &&
                     check_status(yuuka_plan_add(packed, &norm), "add HC norm for packed down");

                auto invalid = packed_down;
                invalid.flags ^= YUUKA_OP_FLAG_TAIL;
                ok = ok && yuuka_plan_add(control, &invalid) == YUUKA_ERR_INVALID_ARGUMENT;
                invalid = packed_down;
                invalid.off[1] += 16; // Aligned, but not the producer offset.
                ok = ok && yuuka_plan_add(control, &invalid) == YUUKA_ERR_INVALID_ARGUMENT;
                invalid = packed_down;
                invalid.n[3] = rows * down.n[1] * sizeof(float);
                ok = ok && yuuka_plan_add(control, &invalid) == YUUKA_ERR_INVALID_ARGUMENT;
                invalid = packed_down;
                invalid.n[2] -= 1;
                ok = ok && yuuka_plan_add(control, &invalid) == YUUKA_ERR_UNSUPPORTED;
                invalid = packed_down;
                invalid.u[0] = YUUKA_DTYPE_F16;
                ok = ok && yuuka_plan_add(control, &invalid) == YUUKA_ERR_UNSUPPORTED;

                // An unsuccessful append must leave the control norm row-major.
                ok = ok && check_status(yuuka_plan_add(control, &row_major), "add row-major HC down") &&
                     check_status(yuuka_plan_add(packed, &packed_down), "add packed-input HC down") &&
                     upload_vec(residual, initial) && execute(control, stream, event, 0) && read(ref) &&
                     check_status(yuuka_memcpy_d2h(row_bf16.data(), down.buf[1], row_bf16.size() * sizeof(uint16_t)),
                           "download row-major HC activation") &&
                     upload_vec(residual, initial);
                if (ok && write) {
                    ok = check_status(yuuka_memcpy_h2d(down.buf[2], poison.data(),
                                                poison.size() * sizeof(float)), "poison skipped HC output") &&
                         check_status(yuuka_plan_execute(packed, stream, 0, 0, 0, event), "skip packed HC tail") &&
                         check_status(yuuka_event_wait(event), "wait skipped HC tail") && read(actual) &&
                         std::memcmp(poison.data(), actual.data(), poison.size() * sizeof(float)) == 0;
                }
                ok = ok && execute(packed, stream, event, 0) && read(actual) &&
                     check_status(yuuka_memcpy_d2h(packed_bf16.data(), down.buf[1], packed_bf16.size() * sizeof(uint16_t)),
                           "download packed HC activation") &&
                     std::all_of(ref.begin(), ref.end(), [](float v) { return std::isfinite(v); }) &&
                     std::memcmp(ref.data(), actual.data(), ref.size() * sizeof(float)) == 0;
                size_t span = 0;
                for (size_t first = 0; ok && first < rows; first += 16) {
                    for (size_t k = 0; ok && k < width; k += 8) {
                        for (size_t r = first; ok && r < first + 16; ++r) {
                            const auto * expect = row_bf16.data() + r * width + k;
                            ok = std::equal(expect, expect + 8, packed_bf16.data() + span);
                            span += 8;
                        }
                    }
                }
                std::printf("Packed HC input write=%d reconstruct=%d finite bitwise and validation: %s\n",
                            int(write), int(reconstruct), ok ? "ok" : "FAILED");
            }
            yuuka_plan_destroy(packed);
            yuuka_plan_destroy(control);
        }
    }
    for (auto * b : {&w, &sub, &gate, &gate_w, &gate_out, &norm_out, &scales}) release(*b);
    return ok;
}


bool test_gemm_blas_bf16(yuuka_device * device, yuuka_stream * stream, yuuka_event * event,
                        int64_t k, int64_t n, int64_t rows, bool check_streams = false,
                        int reserved_splits = 0) {
    std::mt19937 rng(6412);
    std::uniform_real_distribution<float> dist(-0.125f, 0.125f);
    std::vector<float> input(size_t(rows * k));
    std::vector<uint16_t> weights(size_t(n * k));
    std::vector<float> out(size_t(rows * n));
    constexpr uint16_t sentinel = 0x7fc1;
    const size_t scratch_values = out.size() * (reserved_splits == 0 ? 1 : 2 * reserved_splits);
    std::vector<uint16_t> scratch(scratch_values + 8, sentinel);
    // Exercise scalar Split-K reduction as well as the aligned vector form.
    const uint64_t output_offset = reserved_splits != 0 && rows == 347 ? sizeof(float) : 0;
    for (auto & v : input) v = dist(rng);
    for (auto & v : weights) v = bf16_bits(dist(rng));
    Buffer x, w, casted, output, temp;
    yuuka_plan * plan = nullptr;
    bool ok = alloc(device, x, input.size() * 4) && upload_vec(x, input) &&
              alloc(device, w, weights.size() * 2) && upload_vec(w, weights) &&
              alloc(device, casted, input.size() * 2 + 16) &&
              alloc(device, output, out.size() * 4 + output_offset) &&
              alloc(device, temp, scratch.size() * 2) && upload_vec(temp, scratch) &&
              check_status(yuuka_plan_create(device, &plan), "create BF16 GEMM plan");
    if (ok) {
        yuuka_op cast{};
        cast.code = YUUKA_OP_CAST_BF16;
        cast.buf[0] = x.buf;
        cast.buf[1] = casted.buf;
        cast.n[0] = input.size();
        yuuka_op gemm{};
        gemm.code = YUUKA_OP_GEMM;
        gemm.buf[0] = w.buf;
        gemm.buf[1] = casted.buf;
        gemm.buf[2] = output.buf;
        gemm.buf[3] = temp.buf;
        gemm.off[2] = output_offset;
        gemm.n[0] = k;
        gemm.n[1] = n;
        gemm.n[2] = rows;
        if (reserved_splits != 0) {
            gemm.flags = YUUKA_OP_FLAG_BF16_SCRATCH;
            gemm.n[3] = scratch_values * sizeof(uint16_t);
        } else {
            gemm.n[3] = 1; // Legacy callers do not use this field.
        }
        gemm.u[0] = YUUKA_DTYPE_BF16;
        gemm.u[1] = YUUKA_GEMM_PATH_BLAS;
        if (check_streams) {
            auto overlapping = gemm;
            overlapping.buf[3] = output.buf;
            ok = yuuka_plan_add(plan, &overlapping) == YUUKA_ERR_INVALID_ARGUMENT;
        }
        if (ok && reserved_splits != 0) {
            auto invalid = gemm;
            invalid.n[3] = scratch.size() * sizeof(uint16_t) + 2;
            ok = yuuka_plan_add(plan, &invalid) == YUUKA_ERR_INVALID_ARGUMENT;
            invalid = gemm;
            invalid.buf[2] = temp.buf;
            invalid.off[2] = out.size() * sizeof(uint16_t);
            ok = ok && yuuka_plan_add(plan, &invalid) == YUUKA_ERR_INVALID_ARGUMENT;
        }
        ok = ok && check_status(yuuka_plan_add(plan, &cast), "add BF16 cast") &&
             check_status(yuuka_plan_add(plan, &gemm), "add BF16 GEMM") &&
             execute(plan, stream, event, 0) &&
             check_status(yuuka_memcpy_d2h_at(out.data(), output.buf, output_offset, out.size() * sizeof(float)),
                   "download BF16 GEMM") &&
             download_vec(temp, scratch);
#if defined(YUUKA_DIRECT_BF16_WMMA)
        if (ok && reserved_splits != 0) {
            std::vector<float> repeat(out.size());
            ok = execute(plan, stream, event, 0) &&
                 check_status(yuuka_memcpy_d2h_at(repeat.data(), output.buf, output_offset,
                                           repeat.size() * sizeof(float)), "download repeated BF16 GEMM") &&
                 std::memcmp(repeat.data(), out.data(), out.size() * sizeof(float)) == 0;
            if (!ok) std::fprintf(stderr, "Native BF16 GEMM is not deterministic\n");
        }
        if (ok && k == 10240 && n == 320 && reserved_splits != 0) {
            std::vector<uint16_t> packed(weights.size());
            size_t dst = 0;
            for (int64_t n0 = 0; n0 < n; n0 += 64) {
                for (int64_t k0 = 0; k0 < k; k0 += 16) {
                    for (int half = 0; half < 2; ++half) {
                        for (int col = 0; col < 64; ++col) {
                            std::copy_n(weights.data() + (n0 + col) * k + k0 + half * 8,
                                        8, packed.data() + dst);
                            dst += 8;
                        }
                    }
                }
            }
            Buffer packed_buf;
            yuuka_plan * packed_plan = nullptr;
            ok = alloc(device, packed_buf, packed.size() * sizeof(uint16_t) + 16) &&
                 upload_vec(packed_buf, packed) &&
                 check_status(yuuka_plan_create(device, &packed_plan), "create packed HC down plan");
            auto packed_op = gemm;
            packed_op.u[1] = YUUKA_GEMM_PATH_BF16_HC_PACKED;
            packed_op.buf[0] = packed_buf.buf;
            if (ok) {
                auto invalid = packed_op;
                invalid.n[2] = 31;
                ok = yuuka_plan_add(packed_plan, &invalid) == YUUKA_ERR_UNSUPPORTED;
                invalid = packed_op;
                invalid.off[0] = 2;
                ok = ok && yuuka_plan_add(packed_plan, &invalid) == YUUKA_ERR_INVALID_ARGUMENT;
                invalid = packed_op;
                invalid.buf[2] = temp.buf;
                ok = ok && yuuka_plan_add(packed_plan, &invalid) == YUUKA_ERR_INVALID_ARGUMENT;
                invalid = packed_op;
                invalid.n[3] = temp.bytes + 16;
                ok = ok && yuuka_plan_add(packed_plan, &invalid) == YUUKA_ERR_INVALID_ARGUMENT;
                invalid = packed_op;
                invalid.flags = 0;
                ok = ok && yuuka_plan_add(packed_plan, &invalid) == YUUKA_ERR_INVALID_ARGUMENT;
            }
            std::vector<float> actual(out.size());
            const std::vector<uint8_t> poison(output.bytes, 0xa5);
            ok = ok && upload_vec(output, poison) &&
                 check_status(yuuka_plan_add(packed_plan, &packed_op), "add packed HC down") &&
                 execute(packed_plan, stream, event, 0) &&
                 check_status(yuuka_memcpy_d2h_at(actual.data(), output.buf, output_offset,
                                         actual.size() * sizeof(float)), "download packed HC down") &&
                 std::memcmp(actual.data(), out.data(), out.size() * sizeof(float)) == 0;
            std::printf("Packed HC down BF16 M=%lld bitwise and validation: %s\n",
                        static_cast<long long>(rows), ok ? "ok" : "FAILED");
            if (ok && rows == 512) {
                ok = test_hc_packed_input(device, stream, event, x, input, packed_op);
            }
            yuuka_plan_destroy(packed_plan);
            release(packed_buf);
        }
#endif
        if (ok && check_streams) {
            Buffer peer_input, peer_out, peer_temp;
            yuuka_stream * peer = nullptr;
            yuuka_event * peer_event = nullptr;
            yuuka_plan * peer_plan = nullptr;
            ok = alloc(device, peer_input, input.size() * 2) &&
                 alloc(device, peer_out, out.size() * 4) &&
                 alloc(device, peer_temp, scratch.size() * 2) &&
                 check_status(yuuka_stream_create(device, &peer), "create BF16 peer stream") &&
                 check_status(yuuka_event_create(device, &peer_event), "create BF16 peer event") &&
                 check_status(yuuka_plan_create(device, &peer_plan), "create BF16 peer plan");
            cast.buf[1] = peer_input.buf;
            gemm.buf[1] = peer_input.buf;
            gemm.buf[2] = peer_out.buf;
            gemm.buf[3] = peer_temp.buf;
            std::vector<float> actual(out.size());
            ok = ok && check_status(yuuka_plan_add(peer_plan, &cast), "add peer BF16 cast") &&
                 check_status(yuuka_plan_add(peer_plan, &gemm), "add peer BF16 GEMM") &&
                 execute(peer_plan, peer, peer_event, 0) &&
                 check_status(yuuka_plan_execute(plan, stream, 0, 0, 1, event), "submit BF16 GEMM") &&
                 check_status(yuuka_plan_execute(peer_plan, peer, 0, 0, 1, peer_event), "submit peer BF16 GEMM") &&
                 check_status(yuuka_event_wait(event), "wait BF16 GEMM") &&
                 check_status(yuuka_event_wait(peer_event), "wait peer BF16 GEMM") &&
                 download_vec(peer_out, actual) && actual == out &&
                 download_vec(output, actual) && actual == out;
            yuuka_plan_destroy(peer_plan);
            yuuka_event_destroy(peer_event);
            yuuka_stream_destroy(peer);
            release(peer_temp);
            release(peer_out);
            release(peer_input);
            std::printf("rocBLAS BF16 stream isolation and overlap validation: %s\n", ok ? "ok" : "FAILED");
        }
    }
    for (auto & v : input) v = unpack_bf16(bf16_bits(v));
    float max_abs = 0;
    for (int64_t r = 0; ok && r < rows; ++r) {
        for (int64_t c = 0; c < n; ++c) {
            float ref = 0;
            for (int64_t j = 0; j < k; ++j) {
                ref += input[r * k + j] * unpack_bf16(weights[c * k + j]);
            }
            const float diff = std::fabs(out[r * n + c] - ref);
            if (!(diff <= 1e-3f * (1 + std::fabs(ref)))) {
                std::fprintf(stderr, "rocBLAS BF16 [%lld,%lld]: got %.9g expected %.9g\n",
                             static_cast<long long>(r), static_cast<long long>(c),
                             out[r * n + c], ref);
                ok = false;
                break;
            }
            max_abs = std::max(diff, max_abs);
        }
    }
    const auto unchanged = [](uint16_t v) { return v == sentinel; };
    const bool used_scratch = !std::all_of(scratch.begin(), scratch.begin() + scratch_values, unchanged);
    ok = ok && std::all_of(scratch.begin() + scratch_values, scratch.end(), unchanged);
#if defined(YUUKA_DIRECT_BF16_WMMA)
    if (n % 64 == 0) {
        const bool expect_split = reserved_splits != 0 && rows >= 128;
        ok = ok && (used_scratch == expect_split);
    }
#endif
    std::printf("BF16 GEMM %lld->%lld M=%lld, %s, max abs %.9g: %s\n",
                static_cast<long long>(k), static_cast<long long>(n),
                static_cast<long long>(rows), used_scratch ? "scratch used" : "direct F32",
                max_abs, ok ? "ok" : "FAILED");
    yuuka_plan_destroy(plan);
    release(temp);
    release(output);
    release(casted);
    release(w);
    release(x);
    return ok;
}


bool test_blas(yuuka_device * device, yuuka_stream * stream, yuuka_event * event,
               std::mt19937 & rng) {
    const int64_t n_in = 256, n_out = 96, rows = 17;
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> x(size_t(n_in * rows));
    std::vector<uint8_t> packed = pack_weights(YUUKA_DTYPE_F16, rng, n_in, n_out);
    std::vector<uint16_t> x16(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = dist(rng);
        x16[i] = float_to_half(x[i]);
    }
    Buffer wb, xb, ob, ob16;
    bool ok = alloc(device, wb, packed.size()) && alloc(device, xb, x16.size() * 2) &&
              alloc(device, ob, size_t(n_out * rows) * 4) &&
              alloc(device, ob16, size_t(n_out * rows) * 2) &&
              upload(wb, packed.data(), packed.size()) && upload_vec(xb, x16);
    if (ok) {
        ok = check_status(yuuka_gemm_blas(stream, ob.buf, ob16.buf, xb.buf, wb.buf, n_in,
                                   n_out, rows, event), "gemm blas") &&
             check_status(yuuka_event_wait(event), "blas wait");
    }
    std::vector<float> got(size_t(n_out * rows));
    ok = ok && download_vec(ob, got);
    const uint64_t rb = row_bytes(YUUKA_DTYPE_F16, n_in);
    if (ok) {
        for (int64_t row = 0; row < rows && ok; ++row) {
            for (int64_t col = 0; col < n_out; ++col) {
                const float expected = dot_f16(packed.data() + col * rb,
                                               x.data() + row * n_in, n_in);
                if (std::fabs(got[size_t(row * n_out + col)] - expected) >
                    1e-3f * (1.0f + std::fabs(expected))) {
                    std::fprintf(stderr, "blas mismatch at [%lld,%lld]\n",
                                 static_cast<long long>(row), static_cast<long long>(col));
                    ok = false;
                    break;
                }
            }
        }
    }
    std::printf("rocBLAS F16 route: %s\n", ok ? "ok" : "FAILED");

    // The plan path must produce the same result through an explicit cast.
    Buffer src32, dst16, o16;
    yuuka_plan * plan = nullptr;
    bool plan_ok = ok && alloc(device, src32, x.size() * 4) &&
                   alloc(device, dst16, x.size() * 2) &&
                   alloc(device, o16, size_t(n_out * rows) * 2) &&
                   upload_vec(src32, x) &&
                   check_status(yuuka_plan_create(device, &plan), "plan create");
    if (plan_ok) {
        yuuka_op cast{};
        cast.code = YUUKA_OP_CAST_F16;
        cast.buf[0] = src32.buf;
        cast.buf[1] = dst16.buf;
        cast.n[0] = uint64_t(x.size());
        plan_ok = check_status(yuuka_plan_add(plan, &cast), "add cast");
        yuuka_op gemm{};
        gemm.code = YUUKA_OP_GEMM;
        gemm.buf[0] = wb.buf;
        gemm.buf[1] = dst16.buf;
        gemm.buf[2] = ob.buf;
        gemm.buf[3] = o16.buf;
        gemm.n[0] = uint64_t(n_in);
        gemm.n[1] = uint64_t(n_out);
        gemm.n[2] = uint64_t(rows);
        gemm.u[0] = YUUKA_DTYPE_F16;
        gemm.u[1] = YUUKA_GEMM_PATH_BLAS;
        plan_ok = plan_ok && check_status(yuuka_plan_add(plan, &gemm), "add blas gemm");
    }
    if (plan_ok) {
        plan_ok = execute(plan, stream, event, 0);
    }
    if (plan_ok) {
        std::vector<float> again(size_t(n_out * rows));
        plan_ok = download_vec(ob, again);
        double max_abs = 0;
        for (int64_t row = 0; row < rows && plan_ok; ++row) {
            for (int64_t col = 0; col < n_out; ++col) {
                const float expected = dot_f16(packed.data() + col * rb,
                                               x.data() + row * n_in, n_in);
                max_abs = std::max(max_abs, double(std::fabs(again[size_t(row * n_out + col)] - expected)));
                if (std::fabs(again[size_t(row * n_out + col)] - expected) >
                    1e-3f * (1.0f + std::fabs(expected))) {
                    plan_ok = false;
                    break;
                }
            }
        }
        std::printf("rocBLAS F16 plan path: %s (max abs %.3g)\n", plan_ok ? "ok" : "FAILED", max_abs);
    }
    if (plan != nullptr) yuuka_plan_destroy(plan);
    release(o16);
    release(dst16);
    release(src32);
    release(ob16);
    release(ob);
    release(xb);
    release(wb);
    return ok && plan_ok;
}


// test_dequant_f16 checks the dequantization kernel element by element. Every
// element of the expanded matrix must match an independent decoder of the
// packed format; the kernel rounds its result to FP16, so the comparison allows
// one FP16 unit of relative headroom for a contracted multiply-add.
bool test_dequant_f16(yuuka_device * device, yuuka_stream * stream,
                      yuuka_event * event, yuuka_dtype dtype, const char * name,
                      int64_t n_in, int64_t n_out, std::mt19937 & rng) {
    std::vector<uint8_t> packed = pack_weights(dtype, rng, n_in, n_out);
    Buffer wb, w16;
    bool ok = alloc(device, wb, packed.size()) &&
              alloc(device, w16, size_t(n_in * n_out) * 2) &&
              upload(wb, packed.data(), packed.size());
    if (ok) {
        ok = check_status(yuuka_dequant_f16(stream, w16.buf, wb.buf, n_in, n_out, dtype,
                                     event), "dequant f16") &&
             check_status(yuuka_event_wait(event), "dequant wait");
    }
    std::vector<uint16_t> got(size_t(n_in * n_out));
    ok = ok && download_vec(w16, got);
    const uint64_t rb = row_bytes(dtype, n_in);
    double max_rel = 0.0;
    for (int64_t col = 0; col < n_out && ok; ++col) {
        const uint8_t * wrow = packed.data() + col * rb;
        for (int64_t i = 0; i < n_in; ++i) {
            const float expected = dequant_ref_value(dtype, wrow, i);
            const float value = half_to_float(got[size_t(col * n_in + i)]);
            const double rel = std::fabs(double(value) - double(expected)) /
                               (1.0 + std::fabs(double(expected)));
            max_rel = std::max(max_rel, rel);
            if (std::fabs(double(value) - double(expected)) >
                9.77e-4 * (1.0 + std::fabs(double(expected)))) {
                std::fprintf(stderr, "%s element [%lld,%lld]: got %.6f expected %.6f\n",
                             name, static_cast<long long>(col),
                             static_cast<long long>(i), value, expected);
                ok = false;
                break;
            }
        }
    }
    std::printf("%s: %s (max rel %.3g)\n", name, ok ? "ok" : "FAILED", max_rel);
    release(w16);
    release(wb);
    return ok;
}


// test_gemm_blas_dequant checks the dequant-plus-rocBLAS route end to end: the
// packed K-quant matrix is expanded into FP16, multiplied by FP16 activations
// with an FP32 accumulator, and the FP16 result is cast back to FP32.
//
// The reference is built from the downloaded FP16 weights and the FP16
// activations in float64, so it implements the same operand rounding the route
// uses and the bound covers only the accumulator and the single FP16 rounding
// of the result. Comparing against full-precision weights instead would measure
// the operand rounding of a strongly cancelling synthetic row, which reaches
// 2e-2 here for any FP16-staged route and hides the accumulator behavior.
bool test_gemm_blas_dequant(yuuka_device * device, yuuka_stream * stream,
                            yuuka_event * event, yuuka_dtype dtype,
                            const char * name, int64_t n_in, int64_t n_out,
                            int64_t rows, std::mt19937 & rng) {
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> x(size_t(n_in * rows));
    for (float & v : x) v = dist(rng);
    std::vector<uint16_t> x16(x.size());
    for (size_t i = 0; i < x.size(); ++i) x16[i] = float_to_half(x[i]);
    std::vector<uint8_t> packed = pack_weights(dtype, rng, n_in, n_out);
    Buffer wb, w16, xb, o16, ob;
    bool ok = alloc(device, wb, packed.size()) &&
              alloc(device, w16, size_t(n_in * n_out) * 2) &&
              alloc(device, xb, x16.size() * 2) &&
              alloc(device, o16, size_t(n_out * rows) * 2) &&
              alloc(device, ob, size_t(n_out * rows) * 4) &&
              upload(wb, packed.data(), packed.size()) && upload_vec(xb, x16);
    if (ok) {
        ok = check_status(yuuka_dequant_f16(stream, w16.buf, wb.buf, n_in, n_out, dtype,
                                     event), "dequant f16") &&
             check_status(yuuka_event_wait(event), "dequant wait");
    }
    if (ok) {
        ok = check_status(yuuka_gemm_blas(stream, ob.buf, o16.buf, xb.buf, w16.buf, n_in,
                                   n_out, rows, event), "gemm blas dequant") &&
             check_status(yuuka_event_wait(event), "blas-dequant wait");
    }
    std::vector<uint16_t> host_w16(size_t(n_in * n_out));
    std::vector<float> got(size_t(n_out * rows));
    ok = ok && download_vec(w16, host_w16) && download_vec(ob, got);
    // The full element set of these shapes is tens of billions of reference
    // multiply-adds. The first eight rows cover the row stride, the column
    // mapping, and the tile edge; the elementwise dequant check above covers
    // every expanded weight, and the WMMA test covers row indexing at these
    // shapes.
    const int64_t checked_rows = rows < 8 ? rows : 8;
    if (ok) {
        double max_abs = 0.0;
        double max_rel = 0.0;
        for (int64_t row = 0; row < checked_rows && ok; ++row) {
            for (int64_t col = 0; col < n_out; ++col) {
                float expected = 0.0f;
                for (int64_t i = 0; i < n_in; ++i) {
                    const float w = half_to_float(host_w16[size_t(col * n_in + i)]);
                    expected += w * half_to_float(x16[size_t(row * n_in + i)]);
                }
                const double value = double(got[size_t(row * n_out + col)]);
                const double diff = std::fabs(value - expected);
                max_abs = std::max(max_abs, diff);
                max_rel = std::max(max_rel, diff / (1.0 + std::fabs(expected)));
                // One FP16 unit roundoff of the result, plus the extra
                // roundings rocBLAS performs when it splits K on tall shapes:
                // the FP16 destination forces that reduction through FP16, so
                // the bound is two units rather than one.
                if (diff > 2e-3 * (1.0 + std::fabs(expected))) {
                    std::fprintf(stderr, "%s [%lld,%lld]: got %.6f expected %.6f\n",
                                 name, static_cast<long long>(row),
                                 static_cast<long long>(col), value, expected);
                    ok = false;
                    break;
                }
            }
        }
        std::printf("%s: %s (max abs %.3g, max rel %.3g)\n", name,
                    ok ? "ok" : "FAILED", max_abs, max_rel);
    }
    release(ob);
    release(o16);
    release(xb);
    release(w16);
    release(wb);
    return ok;
}


// test_lm_head runs the streaming prefill LM head over every supported dtype
// and row-block size, including a row block that starts inside the last
// channel tile. The kernel is checked against the independent host dot
// products, and the plan path is checked to reject a row block above the cap.
bool test_lm_head(yuuka_device * device, yuuka_stream * stream, yuuka_event * event,
                  std::mt19937 & rng) {
    const struct {
        yuuka_dtype dtype;
        const char * name;
    } cases[] = {
        {YUUKA_DTYPE_F32, "lm head F32"},
        {YUUKA_DTYPE_F16, "lm head F16"},
        {YUUKA_DTYPE_BF16, "lm head BF16"},
        {YUUKA_DTYPE_IQ4_NL, "lm head IQ4_NL"},
        {YUUKA_DTYPE_IQ4_XS, "lm head IQ4_XS"},
        {YUUKA_DTYPE_Q4_0, "lm head Q4_0"},
        {YUUKA_DTYPE_Q5_0, "lm head Q5_0"},
        {YUUKA_DTYPE_Q8_0, "lm head Q8_0"},
        {YUUKA_DTYPE_Q4_K, "lm head Q4_K"},
        {YUUKA_DTYPE_Q5_K, "lm head Q5_K"},
        {YUUKA_DTYPE_Q6_K, "lm head Q6_K"},
    };
    // 2560 keeps ten full K steps; 400 outputs makes the last block serve four
    // channels and leave the fifth warp idle, which exercises the channel tail.
    // The 256- and 768-value cells cover the packed-span multi-row form's
    // partial K step and its 256-value input projections.
    const struct {
        int64_t n_in;
        int64_t n_out;
        int64_t rows;
    } shapes[] = {
        {2560, 400, 1},
        {2560, 400, 3},
        {2560, 400, 16},
        {512, 96, 2},
        {256, 96, 4},
        {768, 96, 3},
    };
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    bool ok = true;
    for (const auto & c : cases) {
        for (const auto & s : shapes) {
            std::vector<float> x(size_t(s.n_in * s.rows));
            for (float & v : x) v = dist(rng);
            std::vector<uint8_t> packed = pack_weights(c.dtype, rng, s.n_in, s.n_out);
            Buffer wb, xb, ob;
            bool pass = alloc(device, wb, packed.size()) &&
                        alloc(device, xb, x.size() * 4) &&
                        alloc(device, ob, size_t(s.n_out * s.rows) * 4) &&
                        upload(wb, packed.data(), packed.size()) &&
                        upload_vec(xb, x);
            std::vector<float> got(size_t(s.n_out * s.rows));
            std::vector<float> again(size_t(s.n_out * s.rows));
            if (pass) {
                pass = check_status(yuuka_lm_head(stream, ob.buf, xb.buf, wb.buf, s.n_in,
                                          s.n_out, s.rows, c.dtype, event),
                             "lm head") &&
                       check_status(yuuka_event_wait(event), "lm head wait") &&
                       download_vec(ob, got);
            }
            // A second run must reproduce the first one exactly: the kernel
            // reduces each output over a fixed lane order.
            if (pass) {
                pass = check_status(yuuka_lm_head(stream, ob.buf, xb.buf, wb.buf, s.n_in,
                                          s.n_out, s.rows, c.dtype, event),
                             "lm head repeat") &&
                       check_status(yuuka_event_wait(event), "lm head repeat wait") &&
                       download_vec(ob, again);
            }
            if (pass && got != again) {
                std::fprintf(stderr, "%s [%lld]: repeated run differs\n", c.name,
                             static_cast<long long>(s.rows));
                pass = false;
            }
            if (pass) {
                pass = compare_gemm(c.name, packed, x, got, c.dtype, s.n_in,
                                    s.n_out, s.rows);
            }
            ok = ok && pass;
            release(ob);
            release(xb);
            release(wb);
        }
    }
    // The plan entry point rejects a row block above the kernel cap instead of
    // launching a partially covered output block.
    {
        yuuka_plan * plan = nullptr;
        Buffer wb, xb, ob;
        const int64_t n_in = 512, n_out = 64, rows = 17;
        const uint64_t rb = row_bytes(YUUKA_DTYPE_Q8_0, n_in);
        bool pass = alloc(device, wb, rb * uint64_t(n_out)) &&
                    alloc(device, xb, size_t(n_in * rows) * 4) &&
                    alloc(device, ob, size_t(n_out * rows) * 4) &&
                    check_status(yuuka_plan_create(device, &plan), "lm head plan create");
        if (pass) {
            yuuka_op op{};
            op.code = YUUKA_OP_LM_HEAD;
            op.buf[0] = wb.buf;
            op.buf[1] = xb.buf;
            op.buf[2] = ob.buf;
            op.n[0] = n_in;
            op.n[1] = n_out;
            op.n[2] = rows;
            op.u[0] = YUUKA_DTYPE_Q8_0;
            const yuuka_status status = yuuka_plan_add(plan, &op);
            if (status != YUUKA_ERR_INVALID_ARGUMENT) {
                std::fprintf(stderr, "lm head: %lld rows accepted with status %d\n",
                             static_cast<long long>(rows), int(status));
                pass = false;
            }
        }
        if (plan != nullptr) {
            yuuka_plan_destroy(plan);
        }
        release(ob);
        release(xb);
        release(wb);
        std::printf("lm head row cap: %s\n", pass ? "ok" : "FAILED");
        ok = ok && pass;
    }
    return ok;
}

} // namespace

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
    if (yuuka_abi_version() != YUUKA_HIP_ABI_VERSION) {
        std::fprintf(stderr, "ABI version mismatch\n");
        return 1;
    }
    bool ok = true;
    std::mt19937 rng(4323);
    ok = test_blas(device, stream, event, rng) && ok;
    ok = test_bf16_cast(device, stream, event) && ok;
    std::mt19937 iq4_rng(9758);
    ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_IQ4_NL, "MMQ IQ4_NL shared down",
                       640, 2560, 512, iq4_rng, true) && ok;
    ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_IQ4_NL, "MMQ IQ4_NL tail",
                       640, 192, 129, iq4_rng) && ok;
    ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_IQ4_XS, "MMQ IQ4_XS qwen4exp gate",
                       2560, 6144, 512, iq4_rng, true) && ok;
    ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_IQ4_XS, "MMQ IQ4_XS qwen4exp tail",
                       2560, 640, 347, iq4_rng, true) && ok;
    ok = test_gemm_blas_bf16(device, stream, event, 10240, 320, 512, true) && ok;
    ok = test_gemm_blas_bf16(device, stream, event, 10240, 320, 347) && ok;
    ok = test_gemm_blas_bf16(device, stream, event, 10240, 320, 512, false, 8) && ok;
    ok = test_gemm_blas_bf16(device, stream, event, 10240, 320, 347, false, 8) && ok;
    ok = test_gemm_blas_bf16(device, stream, event, 10240, 320, 128, false, 8) && ok;
    ok = test_gemm_blas_bf16(device, stream, event, 10240, 320, 73, false, 8) && ok;
    ok = test_gemm_blas_bf16(device, stream, event, 320, 10240, 512) && ok;
    ok = test_gemm_blas_bf16(device, stream, event, 320, 10240, 73) && ok;
    ok = test_gemm_blas_bf16(device, stream, event, 2560, 10240, 128) && ok;
    ok = test_gemm_blas_bf16(device, stream, event, 2560, 128, 347, false, 8) && ok;
    ok = test_gemm_blas_bf16(device, stream, event, 320, 130, 79, true) && ok;
    ok = test_gemm_blas_bf16(device, stream, event, 2560, 512, 128) && ok;
    ok = test_gemm_blas_bf16(device, stream, event, 320, 192, 79) && ok;
    const struct {
        yuuka_dtype dtype;
        const char * name;
    } blasq_cases[] = {
        {YUUKA_DTYPE_Q4_K, "blas-dequant Q4_K"},
        {YUUKA_DTYPE_Q5_K, "blas-dequant Q5_K"},
        {YUUKA_DTYPE_Q6_K, "blas-dequant Q6_K"},
    };
    const struct {
        int64_t n_in;
        int64_t n_out;
        int64_t rows;
    } blasq_shapes[] = {
        {2560, 9216, 256},
        {2560, 9216, 512},
        {9216, 2560, 64},
        {9216, 2560, 512},
        {2560, 8192, 256},
        {768, 160, 70},
    };
    for (const auto & c : blasq_cases) {
        ok = test_dequant_f16(device, stream, event, c.dtype, c.name, 2560, 256,
                              rng) && ok;
        for (const auto & s : blasq_shapes) {
            ok = test_gemm_blas_dequant(device, stream, event, c.dtype, c.name,
                                        s.n_in, s.n_out, s.rows, rng) && ok;
        }
    }
    ok = test_lm_head(device, stream, event, rng) && ok;
    ok = test_silu_mul_quant_q8_1(device, stream, event, rng) && ok;
    yuuka_device_info info{};
    ok = check_status(yuuka_device_info_get(device, &info), "device info for Q8_0 pair") && ok;
    if (std::strncmp(info.gcn_arch, "gfx1151", 7) == 0) {
        auto pair_rng = rng;
        for (int64_t rows : {128, 131, 512}) {
            ok = test_prefill_q8_pair(device, stream, event, rows, false, pair_rng) && ok;
            ok = test_prefill_q8_pair(device, stream, event, rows, true, pair_rng) && ok;
        }
        for (int64_t rows : {128, 131, 512, 2048}) {
            ok = test_prefill_q8_pair_wide(device, stream, event, rows, pair_rng) && ok;
        }
        const struct {
            yuuka_dtype dtype;
            const char * name;
        } narrow_cases[] = {
            {YUUKA_DTYPE_F32, "F32"},
            {YUUKA_DTYPE_BF16, "BF16"},
            {YUUKA_DTYPE_F16, "F16"},
            {YUUKA_DTYPE_Q4_K, "Q4_K"},
            {YUUKA_DTYPE_Q5_K, "Q5_K"},
            {YUUKA_DTYPE_Q6_K, "Q6_K"},
            {YUUKA_DTYPE_IQ4_XS, "IQ4_XS"},
        };
        auto narrow_rng = rng;
        for (const auto & c : narrow_cases) {
            for (int64_t rows : {128, 131}) {
                ok = test_prefill_narrow_pair(device, stream, event, c.dtype, c.name,
                                              rows, narrow_rng) && ok;
            }
        }
    }
    yuuka_event_destroy(event);
    yuuka_stream_destroy(stream);
    yuuka_device_close(device);
    return ok ? 0 : 1;
}
