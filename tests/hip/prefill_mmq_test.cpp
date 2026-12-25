// Int8 MMQ prefill GEMM: the generic tile, the direct control pairs, the
// row-tail invariance, and the swizzled direct Q6_K route.

#include "prefill_fixture.h"

namespace {



// test_gemm_mmq_direct_control compares a selected direct MMQ cell at M=512
// with the generic tile on the same first 512 rows of an M=513 call. The
// activations are quantized separately for each row count, so the Q8_1 digits
// also have to agree row by row. Direct and generic differ only in staging and
// in how the two int8 WMMAs of a 32-value scale block are accumulated, which
// is exact int32 arithmetic followed by the same FP32 scale expression.
bool test_gemm_mmq_direct_control(yuuka_device * device, yuuka_stream * stream,
                                  yuuka_event * event, yuuka_dtype dtype,
                                  const char * name, int64_t n_in, int64_t n_out,
                                  std::mt19937 & rng) {
    constexpr int64_t rows = 512;
    constexpr int64_t control_rows = rows + 1;
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> x(size_t(n_in * control_rows));
    for (float & v : x) v = dist(rng);
    std::vector<uint8_t> packed = pack_weights(dtype, rng, n_in, n_out);
    const uint64_t qbytes = uint64_t(n_in) * uint64_t(control_rows);
    const uint64_t sbytes = uint64_t(control_rows) * uint64_t(n_in / 32) * 8;
    Buffer wb, xb, qsb, dsb, ob, ocb;
    bool ok = alloc(device, wb, packed.size()) && alloc(device, xb, x.size() * 4) &&
              alloc(device, qsb, qbytes) && alloc(device, dsb, sbytes) &&
              alloc(device, ob, size_t(n_out * rows) * 4) &&
              alloc(device, ocb, size_t(n_out * control_rows) * 4) &&
              upload(wb, packed.data(), packed.size()) && upload_vec(xb, x);
    if (ok) {
        yuuka_plan * direct_plan = nullptr;
        ok = check_status(yuuka_quantize_q8_1(stream, qsb.buf, dsb.buf, xb.buf, n_in, rows,
                                       event), "control q8_1 direct") &&
             check_status(yuuka_event_wait(event), "control quantize direct wait") &&
             check_status(yuuka_plan_create(device, &direct_plan), "control direct plan");
        if (ok) {
            yuuka_op direct{};
            direct.code = YUUKA_OP_GEMM;
            direct.buf[0] = wb.buf;
            direct.buf[1] = qsb.buf;
            direct.buf[2] = ob.buf;
            direct.buf[3] = dsb.buf;
            direct.n[0] = n_in;
            direct.n[1] = n_out;
            direct.n[2] = rows;
            direct.n[3] = 1;
            direct.u[0] = dtype;
            direct.u[1] = YUUKA_GEMM_PATH_MMQ;
            direct.u[2] = 64;
            direct.u[3] = 0;
            ok = check_status(yuuka_plan_add(direct_plan, &direct), "control add direct") &&
                 execute(direct_plan, stream, event, 0);
        }
        if (direct_plan != nullptr) yuuka_plan_destroy(direct_plan);
        ok = ok && check_status(yuuka_quantize_q8_1(stream, qsb.buf, dsb.buf, xb.buf, n_in,
                                       control_rows, event), "control q8_1 generic") &&
             check_status(yuuka_event_wait(event), "control quantize generic wait") &&
             check_status(yuuka_gemm_mmq(stream, ocb.buf, qsb.buf, dsb.buf, wb.buf, n_in,
                                  n_out, control_rows, dtype, event), "control mmq generic") &&
             check_status(yuuka_event_wait(event), "control generic wait");
    }
    std::vector<float> got(size_t(n_out * rows));
    std::vector<float> control(size_t(n_out * control_rows));
    ok = ok && download_vec(ob, got) && download_vec(ocb, control);
    if (ok) {
        const size_t bytes = got.size() * sizeof(float);
        if (std::memcmp(got.data(), control.data(), bytes) != 0) {
            size_t first = 0;
            bool found = false;
            double max_diff = 0.0;
            for (size_t i = 0; i < got.size(); ++i) {
                if (got[i] != control[i] && !found) {
                    first = i;
                    found = true;
                }
                max_diff = std::max(max_diff,
                                    double(std::fabs(got[i] - control[i])));
            }
            std::fprintf(stderr,
                         "%s direct/generic first difference at row %lld col %lld,"
                         " max abs %.3g\n", name,
                         static_cast<long long>(first / size_t(n_out)),
                         static_cast<long long>(first % size_t(n_out)), max_diff);
            ok = false;
        }
    }
    std::printf("%s direct vs generic M=%lld: %s\n", name,
                static_cast<long long>(rows), ok ? "ok" : "FAILED");
    release(ocb);
    release(ob);
    release(dsb);
    release(qsb);
    release(xb);
    release(wb);
    return ok;
}


bool test_gemm_mmq_row_tail(yuuka_device * device, yuuka_stream * stream,
                            yuuka_event * event, yuuka_dtype dtype, int64_t channels,
                            int64_t full_rows, std::mt19937 & rng, int64_t width = 2560,
                            int64_t irregular_rows = 129, bool direct = false,
                            uint32_t tile_j = 64, bool swizzle = false) {
    constexpr float sentinel = -12345.0f;
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> x(width * full_rows);
    for (float & value : x) value = dist(rng);
    const auto packed = pack_weights(dtype, rng, width, channels);
    const std::vector<float> initial(channels * full_rows, sentinel);
    Buffer wb, xb, qs, ds, out;
    bool ok = alloc(device, wb, packed.size()) && alloc(device, xb, x.size() * 4) &&
              alloc(device, qs, x.size()) && alloc(device, ds, x.size() / 32 * 8) &&
              alloc(device, out, initial.size() * 4) &&
              upload(wb, packed.data(), packed.size()) && upload_vec(xb, x);
    const auto run = [&](int64_t rows, std::vector<float> & output) {
        if (!upload_vec(out, initial)) return false;
        if (direct || dtype == YUUKA_DTYPE_Q8_0) {
            yuuka_plan * plan = nullptr;
            bool ran = check_status(yuuka_plan_create(device, &plan), "mmq tail plan");
            if (ran) {
                yuuka_op op{};
                op.code = YUUKA_OP_GEMM;
                op.buf[0] = wb.buf; op.buf[1] = qs.buf; op.buf[2] = out.buf; op.buf[3] = ds.buf;
                op.n[0] = width; op.n[1] = channels; op.n[2] = rows; op.n[3] = 1;
                op.u[0] = dtype; op.u[1] = YUUKA_GEMM_PATH_MMQ;
                op.u[2] = tile_j; op.u[3] = swizzle ? 1 : 0;
                ran = check_status(yuuka_plan_add(plan, &op), "mmq tail plan add") &&
                      execute(plan, stream, event, 0);
            }
            if (plan != nullptr) yuuka_plan_destroy(plan);
            return ran && download_vec(out, output);
        }
        return check_status(yuuka_gemm_mmq(stream, out.buf, qs.buf, ds.buf, wb.buf, width,
                                    channels, rows, dtype, event), "mmq tail gemm") &&
               check_status(yuuka_event_wait(event), "mmq tail wait") && download_vec(out, output);
    };
    std::vector<float> reference(initial.size()), got(initial.size());
    ok = ok && check_status(yuuka_quantize_q8_1(stream, qs.buf, ds.buf, xb.buf, width,
                                        full_rows, event), "mmq tail quantize") &&
         check_status(yuuka_event_wait(event), "mmq tail quantize wait") && run(full_rows, reference);
    if (ok && !std::all_of(reference.begin(), reference.end(), [](float v) {
            return std::isfinite(v) && v != sentinel;
        })) {
        std::fprintf(stderr, "MMQ full tile did not write all finite outputs\n");
        ok = false;
    }
    for (int64_t rows : {irregular_rows, full_rows - 65, full_rows - 1}) {
        if (!ok || !run(rows, got)) {
            ok = false;
            break;
        }
        const size_t valid = size_t(rows * channels);
        if (std::memcmp(got.data(), reference.data(), valid * sizeof(float)) != 0 ||
            std::memcmp(got.data() + valid, initial.data() + valid,
                        (got.size() - valid) * sizeof(float)) != 0) {
            std::fprintf(stderr, "MMQ tail changed valid rows or wrote past row %lld\n",
                         static_cast<long long>(rows));
            ok = false;
            break;
        }
    }
    release(out);
    release(ds);
    release(qs);
    release(xb);
    release(wb);
    return ok;
}


bool test_direct_q6_mmq(yuuka_device * device, yuuka_stream * stream, yuuka_event * event,
                        int64_t width, int64_t channels, std::mt19937 & rng) {
    constexpr int64_t full_rows = 512;
    constexpr int64_t block_values = 256;
    constexpr int64_t block_bytes = 210;
    const int64_t weight_stride = width / block_values * block_bytes;
    auto packed = pack_weights(YUUKA_DTYPE_Q6_K, rng, width, channels);
    std::vector<int8_t> weights(width * channels), digits(width * full_rows);
    std::vector<float> scales(channels * width / 16), activation_scales(full_rows * width / 16);
    for (int64_t n = 0; n < channels; ++n) {
        for (int64_t k = 0; k < width; k += block_values) {
            uint8_t * block = packed.data() + n * weight_stride + k / block_values * block_bytes;
            put_half(block + 208, (1 + rng() % 7) * 0.0005f);
            const float d = half_to_float(uint16_t(block[208] | block[209] << 8));
            for (int j = 0; j < 16; ++j) {
                const int magnitude = 1 + int(rng() % 31);
                const int sign = j % 2 == 0 ? 1 : -1;
                block[192 + j] = uint8_t(int8_t(sign * magnitude));
                scales[(n * width + k) / 16 + j] = d * float(sign * magnitude);
            }
            for (int j = 0; j < block_values; ++j) {
                const int half = j / 128;
                const int region = (j % 128) / 32;
                const int lane = j % 32;
                const uint8_t ql = block[half * 64 + (region % 2) * 32 + lane];
                const uint8_t qh = block[128 + half * 32 + lane];
                const int low = (ql >> (region >= 2 ? 4 : 0)) & 15;
                const int high = (qh >> (2 * region)) & 3;
                weights[n * width + k + j] = int8_t(low + 16 * high - 32);
            }
        }
    }
    for (size_t block = 0; block < digits.size() / 32; ++block) {
        const float dx = (1 + rng() % 5) * 0.001f;
        int total = 0;
        for (int j = 0; j < 32; ++j) {
            const int digit = int(rng() % 255) - 127;
            digits[32 * block + j] = int8_t(digit);
            total += digit;
        }
        activation_scales[2 * block] = dx;
        activation_scales[2 * block + 1] = dx * float(total);
    }
    std::vector<float> expected(full_rows * channels);
    for (int64_t r = 0; r < full_rows; ++r) {
        const int8_t * x = digits.data() + r * width;
        const float * ds = activation_scales.data() + r * (width / 16);
        for (int64_t n = 0; n < channels; ++n) {
            const int8_t * w = weights.data() + n * width;
            const float * dw = scales.data() + n * (width / 16);
            float acc = 0;
            for (int64_t k = 0; k < width; k += 16) {
                int sum = 0;
                for (int j = 0; j < 16; ++j) {
                    sum += int(x[k + j]) * int(w[k + j]);
                }
                acc = std::fma(dw[k / 16] * ds[(k / 32) * 2], float(sum), acc);
            }
            expected[r * channels + n] = acc;
        }
    }

    Buffer wb, qs, ds, out;
    std::vector<float> got((full_rows + 1) * channels);
    bool ok = alloc(device, wb, packed.size()) && upload_vec(wb, packed) &&
              alloc(device, qs, digits.size()) && upload_vec(qs, digits) &&
              alloc(device, ds, activation_scales.size() * sizeof(float)) &&
              upload_vec(ds, activation_scales) &&
              alloc(device, out, got.size() * sizeof(float));
    const auto verify = [&](int64_t rows, const char * route, auto launch) {
        const size_t valid = rows * channels;
        bool match = check_gemm_partial_output(out, valid, got, launch);
        double max_diff = 0;
        for (size_t i = 0; i < valid && match; ++i) {
            const double diff = std::fabs(double(got[i]) - double(expected[i]));
            match = std::isfinite(diff) && diff <= 2e-4;
            max_diff = std::max(max_diff, diff);
        }
        std::printf("Q6_K MMQ %lldx%lld M=%lld %s: %s (max abs %.3g)\n",
                    static_cast<long long>(width), static_cast<long long>(channels),
                    static_cast<long long>(rows), route, match ? "ok" : "FAILED", max_diff);
        return match;
    };
    for (int64_t rows : {127, 128, 129, 192, 511, 512}) {
        if (!ok) break;
        ok = verify(rows, "direct", [&]() {
            yuuka_plan * plan = nullptr;
            bool launched = check_status(yuuka_plan_create(device, &plan), "Q6_K direct plan");
            if (launched) {
                yuuka_op op{};
                op.code = YUUKA_OP_GEMM;
                op.buf[0] = wb.buf;
                op.buf[1] = qs.buf;
                op.buf[2] = out.buf;
                op.buf[3] = ds.buf;
                op.n[0] = width;
                op.n[1] = channels;
                op.n[2] = rows;
                op.n[3] = 1;
                op.u[0] = YUUKA_DTYPE_Q6_K;
                op.u[1] = YUUKA_GEMM_PATH_MMQ;
                op.u[2] = 64;
                op.u[3] = 0;
                launched = check_status(yuuka_plan_add(plan, &op), "Q6_K direct add") &&
                           execute(plan, stream, event, 0);
            }
            if (plan != nullptr) yuuka_plan_destroy(plan);
            return launched;
        });
    }
    if (ok) {
        // Q6_K blocks need only two-byte alignment. Starting this buffer at
        // offset two exercises the generic path for an otherwise direct shape.
        std::vector<uint8_t> shifted(2, 0);
        shifted.insert(shifted.end(), packed.begin(), packed.end());
        Buffer unaligned;
        yuuka_plan * plan = nullptr;
        ok = alloc(device, unaligned, shifted.size()) && upload_vec(unaligned, shifted) &&
             check_status(yuuka_plan_create(device, &plan), "create Q6_K alignment plan");
        if (ok) {
            yuuka_op op{};
            op.code = YUUKA_OP_GEMM;
            op.buf[0] = unaligned.buf;
            op.buf[1] = qs.buf;
            op.buf[2] = out.buf;
            op.buf[3] = ds.buf;
            op.off[0] = 2;
            op.n[0] = width;
            op.n[1] = channels;
            op.n[2] = 129;
            op.n[3] = 0;
            op.u[0] = YUUKA_DTYPE_Q6_K;
            op.u[1] = YUUKA_GEMM_PATH_MMQ;
            op.u[2] = 64;
            op.u[3] = 0;
            ok = check_status(yuuka_plan_add(plan, &op), "add Q6_K alignment op") &&
                 verify(129, "weight offset 2", [&]() { return execute(plan, stream, event, 0); });
        }
        yuuka_plan_destroy(plan);
        release(unaligned);
    }
    release(out);
    release(ds);
    release(qs);
    release(wb);
    return ok;
}


// test_gemm_swiglu_q8_tiled checks the fused Q8_0 gate/up pair and the tiled
// MMQ consumer against the split MMQ pair + SILU_MUL + QUANT_Q8_1 + MMQ
// sequence: the tiled digits and per-token scales must equal the split
// quantization bit for bit (for valid rows) and the down projection output must
// be bit-identical.
bool test_gemm_swiglu_q8_tiled(yuuka_device * device, yuuka_stream * stream,
                               yuuka_event * event, int64_t n_in, int64_t n_out,
                               int64_t hidden, int64_t rows, std::mt19937 & rng) {
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> x(size_t(n_in * rows));
    for (float & v : x) v = dist(rng);
    std::vector<uint8_t> gate = pack_weights(YUUKA_DTYPE_Q8_0, rng, n_in, n_out);
    std::vector<uint8_t> up = pack_weights(YUUKA_DTYPE_Q8_0, rng, n_in, n_out);
    std::vector<uint8_t> down = pack_weights(YUUKA_DTYPE_Q8_0, rng, n_out, hidden);
    uint64_t tiled_bytes = 0;
    if (!yuuka_q8_tiled_bytes(uint64_t(rows), uint64_t(n_out), &tiled_bytes)) {
        std::fprintf(stderr, "tiled Q8 layout overflow\n");
        return false;
    }
    const uint64_t q8_bytes = uint64_t(rows) * uint64_t(n_in);
    const uint64_t ds_bytes = uint64_t(rows) * uint64_t(n_in / 32) * 8;
    const uint64_t swiglu_bytes = uint64_t(rows) * uint64_t(n_out) * 4;
    const uint64_t out_bytes = uint64_t(rows) * uint64_t(hidden) * 4;
    Buffer gate_w, up_w, down_w, xb, qs, ds, gate_f, up_f, swiglu_f, split_q, split_ds,
        tiled, split_out, fused_out;
    bool ok = alloc(device, gate_w, gate.size()) && alloc(device, up_w, up.size()) &&
              alloc(device, down_w, down.size()) && alloc(device, xb, x.size() * 4) &&
              alloc(device, qs, q8_bytes) && alloc(device, ds, ds_bytes) &&
              alloc(device, gate_f, size_t(rows * n_out) * 4) &&
              alloc(device, up_f, size_t(rows * n_out) * 4) &&
              alloc(device, swiglu_f, swiglu_bytes) &&
              alloc(device, split_q, size_t(rows * n_out)) &&
              alloc(device, split_ds, size_t(rows) * size_t(n_out / 32) * 8) &&
              alloc(device, tiled, tiled_bytes) &&
              alloc(device, split_out, out_bytes) &&
              alloc(device, fused_out, out_bytes) &&
              upload(gate_w, gate.data(), gate.size()) &&
              upload(up_w, up.data(), up.size()) &&
              upload(down_w, down.data(), down.size()) &&
              upload_vec(xb, x);
    yuuka_plan * split = nullptr;
    yuuka_plan * fused = nullptr;
    if (ok) ok = check_status(yuuka_plan_create(device, &split), "split plan create") &&
                 check_status(yuuka_plan_create(device, &fused), "fused plan create");
    auto add = [&](yuuka_plan * plan, const yuuka_op & op, const char * what) {
        return check_status(yuuka_plan_add(plan, &op), what);
    };
    if (ok) {
        yuuka_op op{};
        op.code = YUUKA_OP_QUANT_Q8_1;
        op.buf[0] = xb.buf; op.buf[1] = qs.buf; op.buf[2] = ds.buf;
        op.n[0] = uint64_t(n_in); op.n[1] = uint64_t(rows);
        ok = add(split, op, "split quant x") && add(fused, op, "fused quant x");
    }
    auto mmq = [&](yuuka_plan * plan, Buffer & w, Buffer & q, Buffer & s, Buffer & o,
                   int64_t in, int64_t out, const char * what) {
        yuuka_op op{};
        op.code = YUUKA_OP_GEMM;
        op.buf[0] = w.buf; op.buf[1] = q.buf; op.buf[2] = o.buf; op.buf[3] = s.buf;
        op.n[0] = uint64_t(in); op.n[1] = uint64_t(out); op.n[2] = uint64_t(rows);
        op.n[3] = 1; op.u[0] = YUUKA_DTYPE_Q8_0; op.u[1] = YUUKA_GEMM_PATH_MMQ;
        op.u[2] = 64; op.u[3] = 0;
        return add(plan, op, what);
    };
    if (ok) {
        ok = mmq(split, gate_w, qs, ds, gate_f, n_in, n_out, "split gate mmq") &&
             mmq(split, up_w, qs, ds, up_f, n_in, n_out, "split up mmq");
    }
    if (ok) {
        yuuka_op op{};
        op.code = YUUKA_OP_SILU_MUL;
        op.buf[0] = gate_f.buf; op.buf[1] = up_f.buf; op.buf[2] = swiglu_f.buf;
        op.n[0] = uint64_t(rows * n_out);
        ok = add(split, op, "split silu_mul");
    }
    if (ok) {
        yuuka_op op{};
        op.code = YUUKA_OP_QUANT_Q8_1;
        op.buf[0] = swiglu_f.buf; op.buf[1] = split_q.buf; op.buf[2] = split_ds.buf;
        op.n[0] = uint64_t(n_out); op.n[1] = uint64_t(rows);
        ok = add(split, op, "split quant swiglu");
    }
    if (ok) ok = mmq(split, down_w, split_q, split_ds, split_out, n_out, hidden, "split down mmq");
    if (ok) {
        yuuka_op op{};
        op.code = YUUKA_OP_GEMM_SWIGLU_Q8_TILED;
        op.buf[0] = gate_w.buf; op.buf[1] = up_w.buf;
        op.buf[2] = qs.buf; op.buf[3] = ds.buf; op.buf[4] = tiled.buf;
        op.n[0] = uint64_t(n_in); op.n[1] = uint64_t(n_out); op.n[2] = uint64_t(rows);
        op.u[0] = YUUKA_DTYPE_Q8_0;
        ok = add(fused, op, "fused swiglu tiled");
    }
    if (ok) {
        yuuka_op op{};
        op.code = YUUKA_OP_GEMM;
        op.flags = YUUKA_OP_FLAG_MMQ_TILED_ACT;
        op.buf[0] = down_w.buf; op.buf[1] = tiled.buf; op.buf[2] = fused_out.buf;
        op.n[0] = uint64_t(n_out); op.n[1] = uint64_t(hidden); op.n[2] = uint64_t(rows);
        op.n[3] = 1; op.u[0] = YUUKA_DTYPE_Q8_0; op.u[1] = YUUKA_GEMM_PATH_MMQ;
        op.u[2] = 64; op.u[3] = 0;
        ok = add(fused, op, "fused down tiled mmq");
    }
    if (ok) ok = execute(split, stream, event, 0) && execute(fused, stream, event, 0);
    std::vector<int8_t> split_digits(size_t(rows * n_out));
    std::vector<float> split_scales(size_t(rows) * size_t(n_out / 32) * 2);
    std::vector<int8_t> got_tiled(static_cast<size_t>(tiled_bytes));
    std::vector<float> got_out(size_t(rows * hidden));
    std::vector<float> want_out(size_t(rows * hidden));
    ok = ok && download_vec(split_q, split_digits) && download_vec(split_ds, split_scales) &&
         download_vec(tiled, got_tiled) && download_vec(split_out, want_out) &&
         download_vec(fused_out, got_out);
    if (ok) {
        const size_t blocks = size_t(n_out / 32);
        for (int64_t r = 0; r < rows && ok; ++r) {
            const size_t tt = size_t(r / 16);
            const size_t tl = size_t(r % 16);
            for (size_t b = 0; b < blocks && ok; ++b) {
                const size_t base = ((tt * blocks) + b) * YUUKA_Q8_TILED_BYTES;
                for (size_t k = 0; k < 32; ++k) {
                    const int8_t got = got_tiled[base + (k / 16) * 256 + tl * 16 + (k % 16)];
                    const int8_t want = split_digits[size_t(r) * size_t(n_out) + b * 32 + k];
                    if (got != want) {
                        std::fprintf(stderr,
                                     "tiled Q8 digit differs at row %lld block %zu k %zu\n",
                                     static_cast<long long>(r), b, k);
                        ok = false;
                        break;
                    }
                }
                if (!ok) break;
                float got_scale = 0.0f;
                std::memcpy(&got_scale,
                            got_tiled.data() + base + YUUKA_Q8_TILED_SCALE_OFFSET + tl * 4, 4);
                const float want_scale =
                    split_scales[(size_t(r) * blocks + b) * 2];
                if (std::memcmp(&got_scale, &want_scale, sizeof(float)) != 0) {
                    std::fprintf(stderr, "tiled Q8 scale differs at row %lld block %zu\n",
                                 static_cast<long long>(r), b);
                    ok = false;
                }
            }
        }
        if (ok && std::memcmp(got_out.data(), want_out.data(), out_bytes) != 0) {
            for (size_t i = 0; i < got_out.size(); ++i) {
                if (got_out[i] != want_out[i]) {
                    std::fprintf(stderr,
                                 "tiled MMQ down differs at row %zu col %zu\n",
                                 i / size_t(hidden), i % size_t(hidden));
                    break;
                }
            }
            ok = false;
        }
    }
    std::printf("fused shared SwiGLU Q8 tiled %lldx%lld->%lld M=%lld: %s\n",
                static_cast<long long>(n_in), static_cast<long long>(n_out),
                static_cast<long long>(hidden), static_cast<long long>(rows),
                ok ? "ok" : "FAILED");
    if (split != nullptr) yuuka_plan_destroy(split);
    if (fused != nullptr) yuuka_plan_destroy(fused);
    release(fused_out); release(split_out); release(tiled); release(split_ds);
    release(split_q); release(swiglu_f); release(up_f); release(gate_f);
    release(ds); release(qs); release(xb); release(down_w); release(up_w); release(gate_w);
    return ok;
}


// test_gemm_w8a8_q8_tiled checks the P3 tiled Q8 producers and the W8A8
// blocked Q8_0 GEMM against the split P2.4 routes bit for bit: the tiled
// quantizer layout and untouched scale buffer, the blocked FP32 output against
// the direct tile (including short-tail splits), the fused scaled-SiLU F16
// epilogue against HC_SCALE_SILU plus CAST_F16, and the F16 low-rank
// up/read-mix input against the FP32 input route.
bool test_gemm_w8a8_q8_tiled(yuuka_device * device, yuuka_stream * stream,
                             yuuka_event * event, std::mt19937 & rng) {
    std::uniform_real_distribution<float> dist(-0.7f, 0.7f);
    bool ok = true;
    const int64_t fp32_cases[][2] = {
        {64, 128}, {95, 128}, {129, 128}, {143, 128}, {512, 128},
        {129, 640}, {512, 640},
    };
    for (const auto & fp32_case : fp32_cases) {
        const int64_t rows = fp32_case[0], n_out = fp32_case[1];
        const int64_t n_in = 256;
        std::vector<float> x(size_t(rows * n_in));
        for (float & v : x) v = dist(rng);
        std::vector<uint8_t> w = pack_weights(YUUKA_DTYPE_Q8_0, rng, n_in, n_out);
        uint64_t tiled_bytes = 0;
        if (!yuuka_q8_tiled_bytes(uint64_t(rows), uint64_t(n_in), &tiled_bytes)) return false;
        const uint64_t ds_bytes = uint64_t(rows) * uint64_t(n_in / 32) * 8;
        Buffer wb, xb, qs, ds, ds_direct, tiled, direct_out, new_out, legacy_out;
        bool case_ok = alloc(device, wb, w.size()) && alloc(device, xb, x.size() * 4) &&
            alloc(device, qs, uint64_t(rows) * uint64_t(n_in)) &&
            alloc(device, ds, ds_bytes) && alloc(device, ds_direct, ds_bytes) &&
            alloc(device, tiled, tiled_bytes) &&
            alloc(device, direct_out, size_t(rows * n_out) * 4) &&
            alloc(device, new_out, size_t(rows * n_out) * 4) &&
            alloc(device, legacy_out, size_t(rows * n_out) * 4) &&
            upload(wb, w.data(), w.size()) && upload_vec(xb, x);
        std::vector<uint8_t> sentinel(ds_bytes, 0xA5);
        case_ok = case_ok && upload(ds, sentinel.data(), sentinel.size());
        yuuka_plan * direct = nullptr;
        yuuka_plan * blocked = nullptr;
        yuuka_plan * legacy = nullptr;
        if (case_ok) {
            case_ok = check_status(yuuka_plan_create(device, &direct), "direct plan") &&
                check_status(yuuka_plan_create(device, &blocked), "blocked plan") &&
                check_status(yuuka_plan_create(device, &legacy), "legacy plan");
        }
        auto add = [&](yuuka_plan * plan, const yuuka_op & op, const char * what) {
            return check_status(yuuka_plan_add(plan, &op), what);
        };
        if (case_ok) {
            yuuka_op q{};
            q.code = YUUKA_OP_QUANT_Q8_1;
            q.buf[0] = xb.buf; q.buf[1] = qs.buf; q.buf[2] = ds_direct.buf;
            q.n[0] = uint64_t(n_in); q.n[1] = uint64_t(rows);
            case_ok = add(direct, q, "direct quant");
            yuuka_op qt = q;
            qt.flags = YUUKA_OP_FLAG_Q8_TILED_OUT;
            qt.buf[1] = tiled.buf;
            case_ok = case_ok && add(blocked, qt, "tiled quant");
        }
        if (case_ok) {
            yuuka_op g{};
            g.code = YUUKA_OP_GEMM;
            g.buf[0] = wb.buf; g.buf[1] = qs.buf; g.buf[2] = direct_out.buf; g.buf[3] = ds_direct.buf;
            g.n[0] = uint64_t(n_in); g.n[1] = uint64_t(n_out); g.n[2] = uint64_t(rows);
            g.n[3] = 1; g.u[0] = YUUKA_DTYPE_Q8_0; g.u[1] = YUUKA_GEMM_PATH_MMQ;
            g.u[2] = 64; g.u[3] = 0;
            case_ok = add(direct, g, "direct mmq");
            yuuka_op gt = g;
            gt.flags = YUUKA_OP_FLAG_MMQ_TILED_ACT;
            gt.buf[1] = tiled.buf; gt.buf[2] = new_out.buf; gt.buf[3] = nullptr;
            case_ok = case_ok && add(blocked, gt, "blocked mmq");
            yuuka_op gl = gt;
            gl.flags = YUUKA_OP_FLAG_MMQ_TILED_ACT | YUUKA_OP_FLAG_MMQ_TILED_LEGACY;
            gl.buf[2] = legacy_out.buf;
            case_ok = case_ok && add(legacy, gl, "legacy tiled mmq");
        }
        case_ok = case_ok && execute(direct, stream, event, 0) &&
            execute(blocked, stream, event, 0) && execute(legacy, stream, event, 0);
        std::vector<float> want(size_t(rows * n_out)), got(size_t(rows * n_out)),
            leg(size_t(rows * n_out));
        std::vector<uint8_t> got_ds(ds_bytes), got_tiled(tiled_bytes);
        std::vector<int8_t> digits(size_t(rows * n_in));
        case_ok = case_ok && download_vec(direct_out, want) && download_vec(new_out, got) &&
            download_vec(legacy_out, leg) && download_vec(qs, digits) &&
            download_vec(tiled, got_tiled) && download(ds, got_ds.data(), got_ds.size());
        if (case_ok) {
            if (got_ds != sentinel) {
                std::fprintf(stderr, "tiled quant wrote the untouched scale buffer at %lld rows\n",
                             static_cast<long long>(rows));
                case_ok = false;
            }
            const size_t blocks = size_t(n_in / 32);
            for (int64_t r = 0; r < rows && case_ok; ++r) {
                for (size_t b = 0; b < blocks && case_ok; ++b) {
                    const size_t base = ((size_t(r / 16) * blocks) + b) *
                        YUUKA_Q8_TILED_BYTES;
                    const size_t tl = size_t(r % 16);
                    for (size_t k = 0; k < 32; ++k) {
                        if (got_tiled[base + (k / 16) * 256 + tl * 16 + (k % 16)] !=
                            uint8_t(digits[size_t(r) * size_t(n_in) + b * 32 + k])) {
                            case_ok = false;
                            break;
                        }
                    }
                }
            }
            if (case_ok && (std::memcmp(want.data(), got.data(), want.size() * 4) != 0 ||
                            std::memcmp(want.data(), leg.data(), want.size() * 4) != 0)) {
                std::fprintf(stderr, "W8A8 blocked/legacy output differs from direct at %lld rows\n",
                             static_cast<long long>(rows));
                case_ok = false;
            }
        }
        std::printf("W8A8 Q8 tiled GEMM M=%lld N=%lld: %s\n",
                    static_cast<long long>(rows), static_cast<long long>(n_out),
                    case_ok ? "ok" : "FAILED");
        ok = ok && case_ok;
        if (legacy != nullptr) yuuka_plan_destroy(legacy);
        if (blocked != nullptr) yuuka_plan_destroy(blocked);
        if (direct != nullptr) yuuka_plan_destroy(direct);
        release(legacy_out); release(new_out); release(direct_out); release(tiled);
        release(ds_direct); release(ds); release(qs); release(xb); release(wb);
    }
    for (int64_t rows : {128, 512, 1152}) {
        const int64_t n_in = 8192, n_out = 256;
        std::vector<float> x(size_t(rows * n_in));
        for (float & v : x) v = dist(rng);
        std::vector<uint8_t> w = pack_weights(YUUKA_DTYPE_Q8_0, rng, n_in, n_out);
        const uint64_t q8_bytes = uint64_t(rows) * uint64_t(n_in);
        const uint64_t ds_bytes = uint64_t(rows) * uint64_t(n_in / 32) * 8;
        uint64_t tiled_bytes = 0;
        if (!yuuka_q8_tiled_bytes(uint64_t(rows), uint64_t(n_in), &tiled_bytes)) return false;
        Buffer wb, xb, qs, ds, tiled, low_f, low_h, ref_h, new_h;
        bool case_ok = alloc(device, wb, w.size()) && alloc(device, xb, x.size() * 4) &&
            alloc(device, qs, q8_bytes) && alloc(device, ds, ds_bytes) &&
            alloc(device, tiled, tiled_bytes) &&
            alloc(device, low_f, size_t(rows * n_out) * 4) &&
            alloc(device, low_h, size_t(rows * n_out) * 2) &&
            alloc(device, ref_h, size_t(rows * n_out) * 2) &&
            alloc(device, new_h, size_t(rows * n_out) * 2) &&
            upload(wb, w.data(), w.size()) && upload_vec(xb, x);
        yuuka_plan * split = nullptr;
        yuuka_plan * fused = nullptr;
        if (case_ok) {
            case_ok = check_status(yuuka_plan_create(device, &split), "hc split plan") &&
                check_status(yuuka_plan_create(device, &fused), "hc fused plan");
        }
        auto add = [&](yuuka_plan * plan, const yuuka_op & op, const char * what) {
            return check_status(yuuka_plan_add(plan, &op), what);
        };
        if (case_ok) {
            yuuka_op q{};
            q.code = YUUKA_OP_QUANT_Q8_1;
            q.buf[0] = xb.buf; q.buf[1] = qs.buf; q.buf[2] = ds.buf;
            q.n[0] = uint64_t(n_in); q.n[1] = uint64_t(rows);
            case_ok = add(split, q, "hc split quant");
            yuuka_op qt = q;
            qt.flags = YUUKA_OP_FLAG_Q8_TILED_OUT;
            qt.buf[1] = tiled.buf;
            case_ok = case_ok && add(fused, qt, "hc fused tiled quant");
        }
        if (case_ok) {
            yuuka_op g{};
            g.code = YUUKA_OP_GEMM;
            g.buf[0] = wb.buf; g.buf[1] = qs.buf; g.buf[2] = low_f.buf; g.buf[3] = ds.buf;
            g.n[0] = uint64_t(n_in); g.n[1] = uint64_t(n_out); g.n[2] = uint64_t(rows);
            g.n[3] = 1; g.u[0] = YUUKA_DTYPE_Q8_0; g.u[1] = YUUKA_GEMM_PATH_MMQ;
            g.u[2] = 64; g.u[3] = 0;
            case_ok = add(split, g, "hc split down");
            yuuka_op s{};
            s.code = YUUKA_OP_HC_SCALE_SILU;
            s.buf[0] = low_f.buf; s.n[0] = uint64_t(rows * n_out); s.f[0] = 0.25f;
            case_ok = case_ok && add(split, s, "hc scale silu");
            yuuka_op c{};
            c.code = YUUKA_OP_CAST_F16;
            c.buf[0] = low_f.buf; c.buf[1] = ref_h.buf;
            c.n[0] = uint64_t(rows * n_out);
            case_ok = case_ok && add(split, c, "hc cast f16");
        }
        if (case_ok) {
            yuuka_op g{};
            g.code = YUUKA_OP_GEMM;
            g.flags = YUUKA_OP_FLAG_MMQ_TILED_ACT | YUUKA_OP_FLAG_MMQ_SILU_F16;
            g.buf[0] = wb.buf; g.buf[1] = tiled.buf; g.buf[2] = new_h.buf;
            g.n[0] = uint64_t(n_in); g.n[1] = uint64_t(n_out); g.n[2] = uint64_t(rows);
            g.n[3] = 1; g.u[0] = YUUKA_DTYPE_Q8_0; g.u[1] = YUUKA_GEMM_PATH_MMQ;
            g.u[2] = 64; g.u[3] = 0;
            g.f[0] = 0.25f;
            case_ok = add(fused, g, "hc fused silu f16");
        }
        case_ok = case_ok && execute(split, stream, event, 0) &&
            execute(fused, stream, event, 0);
        std::vector<uint16_t> want(size_t(rows * n_out)), got(size_t(rows * n_out));
        case_ok = case_ok && download_vec(ref_h, want) && download_vec(new_h, got);
        if (case_ok && std::memcmp(want.data(), got.data(), want.size() * 2) != 0) {
            std::fprintf(stderr, "HC fused F16 differs from split route at %lld rows\n",
                         static_cast<long long>(rows));
            case_ok = false;
        }
        std::printf("W8A8 HC SILU_F16 M=%lld: %s\n", static_cast<long long>(rows),
                    case_ok ? "ok" : "FAILED");
        ok = ok && case_ok;
        if (fused != nullptr) yuuka_plan_destroy(fused);
        if (split != nullptr) yuuka_plan_destroy(split);
        release(new_h); release(ref_h); release(low_h); release(low_f);
        release(tiled); release(ds); release(qs); release(xb); release(wb);
    }
    {
        const int64_t rank = 256, hidden = 512, streams = 4, rows = 128;
        std::vector<uint8_t> w = pack_weights(YUUKA_DTYPE_Q8_0, rng, rank, streams * hidden);
        std::vector<float> x(size_t(rows * rank)), residual(size_t(rows * streams * hidden)),
            scales(size_t(rows * streams)), norm(size_t(streams * hidden));
        for (float & v : x) v = dist(rng);
        for (float & v : residual) v = dist(rng);
        for (float & v : scales) v = dist(rng);
        for (float & v : norm) v = dist(rng);
        std::vector<uint16_t> x16(x.size());
        for (size_t i = 0; i < x.size(); ++i) {
            const float v = x[i];
            // Use the device cast as the shared oracle below; this host copy is
            // only a placeholder that is overwritten by CAST_F16 in the plan.
            uint32_t bits = 0;
            std::memcpy(&bits, &v, 4);
            x16[i] = uint16_t(bits >> 16);
        }
        Buffer wb, xb, xf, residual_b, scales_b, norm_b, out_f, out_h;
        bool case_ok = alloc(device, wb, w.size()) && alloc(device, xb, x.size() * 4) &&
            alloc(device, xf, x16.size() * 2) &&
            alloc(device, residual_b, residual.size() * 4) &&
            alloc(device, scales_b, scales.size() * 4) &&
            alloc(device, norm_b, norm.size() * 4) &&
            alloc(device, out_f, size_t(rows * hidden) * 4) &&
            alloc(device, out_h, size_t(rows * hidden) * 4) &&
            upload(wb, w.data(), w.size()) && upload_vec(xb, x) &&
            upload_vec(residual_b, residual) && upload_vec(scales_b, scales) &&
            upload_vec(norm_b, norm);
        yuuka_plan * plan = nullptr;
        if (case_ok) case_ok = check_status(yuuka_plan_create(device, &plan), "up plan");
        auto add = [&](const yuuka_op & op, const char * what) {
            return check_status(yuuka_plan_add(plan, &op), what);
        };
        if (case_ok) {
            yuuka_op c{};
            c.code = YUUKA_OP_CAST_F16;
            c.buf[0] = xb.buf; c.buf[1] = xf.buf; c.n[0] = uint64_t(rows * rank);
            case_ok = add(c, "up cast f16");
        }
        auto up = [&](Buffer & out, Buffer & in, uint32_t flags, const char * what) {
            yuuka_op op{};
            op.code = YUUKA_OP_HC_UP_READ_MIX_Q8;
            op.flags = flags;
            op.buf[0] = out.buf; op.buf[1] = in.buf; op.buf[2] = wb.buf;
            op.buf[3] = residual_b.buf; op.buf[4] = scales_b.buf; op.buf[5] = norm_b.buf;
            op.n[0] = uint64_t(rank); op.n[1] = uint64_t(hidden);
            op.n[2] = uint64_t(streams); op.n[3] = uint64_t(rows);
            op.u[0] = YUUKA_DTYPE_Q8_0;
            return add(op, what);
        };
        if (case_ok) {
            case_ok = up(out_f, xb, 0, "up fp32") &&
                up(out_h, xf, YUUKA_OP_FLAG_HC_INPUT_F16, "up f16 input");
        }
        case_ok = case_ok && execute(plan, stream, event, 0);
        std::vector<float> want(size_t(rows * hidden)), got(size_t(rows * hidden));
        case_ok = case_ok && download_vec(out_f, want) && download_vec(out_h, got);
        if (case_ok && std::memcmp(want.data(), got.data(), want.size() * 4) != 0) {
            std::fprintf(stderr, "HC up F16 input differs from FP32 input\n");
            case_ok = false;
        }
        std::printf("HC up F16 input: %s\n", case_ok ? "ok" : "FAILED");
        ok = ok && case_ok;
        if (plan != nullptr) yuuka_plan_destroy(plan);
        release(out_h); release(out_f); release(norm_b); release(scales_b);
        release(residual_b); release(xf); release(xb); release(wb);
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
    std::mt19937 rng(4322);
    const struct {
        yuuka_dtype dtype;
        const char * name;
    } mmq_cases[] = {
        {YUUKA_DTYPE_Q4_K, "mmq Q4_K"},
        {YUUKA_DTYPE_Q5_K, "mmq Q5_K"},
        {YUUKA_DTYPE_Q6_K, "mmq Q6_K"},
    };
    const struct {
        int64_t n_in;
        int64_t n_out;
        int64_t rows;
    } mmq_shapes[] = {
        {512, 64, 128},
        {512, 128, 130},
        {768, 70, 129},
        {2560, 128, 128},
    };
    for (const auto & c : mmq_cases) {
        for (const auto & s : mmq_shapes) {
            ok = test_gemm_mmq(device, stream, event, c.dtype, c.name, s.n_in,
                               s.n_out, s.rows, rng) && ok;
        }
    }
    ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q4_K, "mmq Q4_K FFN",
                       2560, 9216, 512, rng, true, 64, true) && ok;
    ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q4_K, "mmq Q4_K direct K",
                       2560, 1024, 128, rng, true) && ok;
    ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q5_K, "mmq Q5_K direct SSM out",
                       4096, 2560, 128, rng, true) && ok;
    // The qwen35moe dense Q5_K cells selected at the release chunk. The first
    // call is the CPU/Q8_1 oracle for one selected cell; the rest compare the
    // complete 512-row matrix against the generic tile on 513 rows.
    ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q5_K,
                       "mmq Q5_K MoE QKV", 2048, 8192, 512, rng, true, 64, true) && ok;
    const struct {
        const char * name;
        int64_t n_in;
        int64_t n_out;
    } moe_dense_q5[] = {
        {"mmq Q5_K MoE QKV direct/generic", 2048, 8192},
        {"mmq Q5_K MoE gate direct/generic", 2048, 4096},
        {"mmq Q5_K MoE KV direct/generic", 2048, 512},
        {"mmq Q5_K MoE out direct/generic", 4096, 2048},
    };
    for (const auto & c : moe_dense_q5) {
        ok = test_gemm_mmq_direct_control(device, stream, event, YUUKA_DTYPE_Q5_K,
                                          c.name, c.n_in, c.n_out, rng) && ok;
    }
    // Dense IQ4 projections take the native direct WMMA route from 64 rows.
    for (int64_t rows : {64, 73, 96, 512}) {
        ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_IQ4_NL,
                           "mmq IQ4_NL down", 640, 2560, rows, rng, true) && ok;
    }
    for (int64_t rows : {64, 73, 512}) {
        ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_IQ4_XS,
                           "mmq IQ4_XS FFN", 2560, 6144, rows, rng, true) && ok;
    }
    // Short 64..127-row chunks must fill the masked direct tile exactly.
    for (int64_t rows : {64, 73, 96}) {
        ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q4_K,
                           "mmq Q4_K short tail", 2560, 9216, rows, rng, true, 64, true) && ok;
        ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q6_K,
                           "mmq Q6_K short tail", 9216, 2560, rows, rng, true) && ok;
    }
    // Q8_0 has no generic tile: every cell here is the direct int8 route,
    // and the 128-aligned widths fill the channel tile. Rows 73 and 129
    // exercise the masked token tile of a short final chunk.
    std::mt19937 q8_rng(9182);
    ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q8_0,
                       "mmq Q8_0 attn qkv gate", 2048, 12288, 512, q8_rng) && ok;
    ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q8_0,
                       "mmq Q8_0 shared gate", 2048, 512, 512, q8_rng) && ok;
    // The 8192->256 cell is the hyper-connection down projection and takes
    // the measured 32-token direct tile.
    ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q8_0,
                       "mmq Q8_0 hc down", 8192, 256, 512, q8_rng, true, 32) && ok;
    for (int64_t rows : {73, 129}) {
        ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q8_0,
                           "mmq Q8_0 masked rows", 2048, 512, rows, q8_rng) && ok;
    }
    std::mt19937 tail_rng(137);
    for (int64_t rows : {129, 192, 511}) {
        ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q4_K, "mmq Q4_K partial K",
                           2560, 1024, rows, tail_rng, true) && ok;
    }
    ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q4_K, "mmq Q4_K partial gate",
                       2560, 4096, 129, tail_rng, true) && ok;
    ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q5_K, "mmq Q5_K partial SSM out",
                       4096, 2560, 140, tail_rng, true) && ok;
    ok = test_gemm_mmq_row_tail(device, stream, event, YUUKA_DTYPE_Q4_K, 1024, 256, tail_rng,
                                2560, 129, true) && ok;
    ok = test_gemm_mmq_row_tail(device, stream, event, YUUKA_DTYPE_Q4_K, 9216, 512, tail_rng,
                                2560, 129, true, 64, true) && ok;
    ok = test_gemm_mmq_row_tail(device, stream, event, YUUKA_DTYPE_Q5_K, 8192, 512, tail_rng,
                                2048, 129, true, 64, true) && ok;
    std::mt19937 shared_rng(5151);
    ok = test_gemm_swiglu_q8_tiled(device, stream, event, 256, 128, 256, 64, shared_rng) && ok;
    ok = test_gemm_swiglu_q8_tiled(device, stream, event, 256, 128, 256, 129, shared_rng) && ok;
    ok = test_gemm_swiglu_q8_tiled(device, stream, event, 2048, 512, 2048, 129, shared_rng) && ok;
    ok = test_gemm_swiglu_q8_tiled(device, stream, event, 2048, 512, 2048, 512, shared_rng) && ok;
    std::mt19937 w8a8_rng(8311);
    ok = test_gemm_w8a8_q8_tiled(device, stream, event, w8a8_rng) && ok;

    std::mt19937 q6_rng(732);
    ok = test_direct_q6_mmq(device, stream, event, 9216, 2560, q6_rng) && ok;
    ok = test_direct_q6_mmq(device, stream, event, 2560, 1024, q6_rng) && ok;

    // All new Direct MMQ cells must write the exact same values at aligned
    // and masked row counts and leave the trailing rows untouched.
    constexpr int64_t qwen4_direct_shapes[][2] = {
        {2560, 6144}, {2560, 10240}, {2560, 12288}, {6144, 2560},
    };
    std::mt19937 qwen4_direct_rng(1501);
    for (auto dtype : {YUUKA_DTYPE_Q4_K, YUUKA_DTYPE_Q5_K, YUUKA_DTYPE_Q6_K}) {
        for (const auto & shape : qwen4_direct_shapes) {
            const bool swizzle = (dtype == YUUKA_DTYPE_Q4_K || dtype == YUUKA_DTYPE_Q5_K
                                  ? shape[1] >= 8192 && shape[1] % 1024 == 0
                                  : shape[0] == 2560 && (shape[1] == 10240 || shape[1] == 12288));
            ok = test_gemm_mmq_row_tail(device, stream, event, dtype, shape[1], 512,
                                       qwen4_direct_rng, shape[0], 347, true, 64, swizzle) && ok;
        }
    }
    for (int64_t rows : {347, 512}) {
        ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q4_K, "Qwen4 direct Q4_K gate",
                           2560, 6144, rows, qwen4_direct_rng, true) && ok;
        ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q5_K, "Qwen4 direct Q5_K output",
                           6144, 2560, rows, qwen4_direct_rng, true) && ok;
        ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q6_K, "Qwen4 swizzled Q6_K QKV",
                           2560, 10240, rows, qwen4_direct_rng, true, 64, true) && ok;
    }
    yuuka_event_destroy(event);
    yuuka_stream_destroy(stream);
    yuuka_device_close(device);
    return ok ? 0 : 1;
}
