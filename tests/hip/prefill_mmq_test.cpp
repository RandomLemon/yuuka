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
        ok = check_status(yuuka_quantize_q8_1(stream, qsb.buf, dsb.buf, xb.buf, n_in, rows,
                                       event), "control q8_1 direct") &&
             check_status(yuuka_event_wait(event), "control quantize direct wait") &&
             check_status(yuuka_gemm_mmq(stream, ob.buf, qsb.buf, dsb.buf, wb.buf, n_in,
                                  n_out, rows, dtype, event), "control mmq direct") &&
             check_status(yuuka_event_wait(event), "control direct wait") &&
             check_status(yuuka_quantize_q8_1(stream, qsb.buf, dsb.buf, xb.buf, n_in,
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
                            int64_t irregular_rows = 129) {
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
        return upload_vec(out, initial) &&
               check_status(yuuka_gemm_mmq(stream, out.buf, qs.buf, ds.buf, wb.buf, width,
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
        ok = verify(rows, "aligned", [&]() {
            return check_status(yuuka_gemm_mmq(stream, out.buf, qs.buf, ds.buf, wb.buf, width,
                                        channels, rows, YUUKA_DTYPE_Q6_K, event), "Q6_K MMQ") &&
                   check_status(yuuka_event_wait(event), "Q6_K MMQ wait");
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
            op.u[0] = YUUKA_DTYPE_Q6_K;
            op.u[1] = YUUKA_GEMM_PATH_MMQ;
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
                       2560, 9216, 512, rng) && ok;
    ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q4_K, "mmq Q4_K direct K",
                       2560, 1024, 128, rng) && ok;
    ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q5_K, "mmq Q5_K direct SSM out",
                       4096, 2560, 128, rng) && ok;
    // The qwen35moe dense Q5_K cells selected at the release chunk. The first
    // call is the CPU/Q8_1 oracle for one selected cell; the rest compare the
    // complete 512-row matrix against the generic tile on 513 rows.
    ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q5_K,
                       "mmq Q5_K MoE QKV", 2048, 8192, 512, rng) && ok;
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
                           "mmq IQ4_NL down", 640, 2560, rows, rng) && ok;
    }
    for (int64_t rows : {64, 73, 512}) {
        ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_IQ4_XS,
                           "mmq IQ4_XS FFN", 2560, 6144, rows, rng) && ok;
    }
    // Short 64..127-row chunks must fill the masked direct tile exactly.
    for (int64_t rows : {64, 73, 96}) {
        ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q4_K,
                           "mmq Q4_K short tail", 2560, 9216, rows, rng) && ok;
        ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q6_K,
                           "mmq Q6_K short tail", 9216, 2560, rows, rng) && ok;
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
                       "mmq Q8_0 hc down", 8192, 256, 512, q8_rng) && ok;
    for (int64_t rows : {73, 129}) {
        ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q8_0,
                           "mmq Q8_0 masked rows", 2048, 512, rows, q8_rng) && ok;
    }
    std::mt19937 tail_rng(137);
    for (int64_t rows : {129, 192, 511}) {
        ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q4_K, "mmq Q4_K partial K",
                           2560, 1024, rows, tail_rng) && ok;
    }
    ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q4_K, "mmq Q4_K partial gate",
                       2560, 4096, 129, tail_rng) && ok;
    ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q5_K, "mmq Q5_K partial SSM out",
                       4096, 2560, 140, tail_rng) && ok;
    ok = test_gemm_mmq_row_tail(device, stream, event, YUUKA_DTYPE_Q4_K, 1024, 256, tail_rng) && ok;
    ok = test_gemm_mmq_row_tail(device, stream, event, YUUKA_DTYPE_Q4_K, 9216, 512, tail_rng) && ok;
    ok = test_gemm_mmq_row_tail(device, stream, event, YUUKA_DTYPE_Q5_K, 8192, 512, tail_rng) && ok;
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
            ok = test_gemm_mmq_row_tail(device, stream, event, dtype, shape[1], 512,
                                       qwen4_direct_rng, shape[0], 347) && ok;
        }
    }
    for (int64_t rows : {347, 512}) {
        ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q4_K, "Qwen4 direct Q4_K gate",
                           2560, 6144, rows, qwen4_direct_rng) && ok;
        ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q5_K, "Qwen4 direct Q5_K output",
                           6144, 2560, rows, qwen4_direct_rng) && ok;
        ok = test_gemm_mmq(device, stream, event, YUUKA_DTYPE_Q6_K, "Qwen4 swizzled Q6_K QKV",
                           2560, 10240, rows, qwen4_direct_rng) && ok;
    }
    yuuka_event_destroy(event);
    yuuka_stream_destroy(stream);
    yuuka_device_close(device);
    return ok ? 0 : 1;
}
