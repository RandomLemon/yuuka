// Pins the fused gated delta-net input projection required by section 10 of the
// qwen4 Phase 7 plan: the four-tap depthwise convolution runs inside the wide
// F16 dense epilogue, the boundary pass patches each 32-token tile, and the
// recurrence consumes the result.
//
// The reference arm is the split route: the same wide F16 GEMM writing the raw
// rows, the standalone convolution inside RECURRENT_CHUNK, and the same
// recurrence. The fused arm submits YUUKA_OP_FLAG_SSM_CONV on the GEMM and
// YUUKA_OP_FLAG_SSM_CONV_APPLIED on RECURRENT_CHUNK. Every buffer the two arms
// share is initialized identically, and the comparison is a byte-for-byte
// memcmp of the convolution scratch, the recurrence output, and both carry
// states, over two consecutive chunks and full and partial row tiles.

#include "yuuka_hip.h"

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

struct buffer {
    yuuka_buffer * buf = nullptr;

    bool alloc(yuuka_device * device, uint64_t bytes) {
        return yuuka_buffer_alloc(device, bytes, &buf) == YUUKA_OK;
    }
    bool upload(const void * data, uint64_t bytes) {
        return yuuka_memcpy_h2d(buf, data, bytes) == YUUKA_OK;
    }
    bool download(void * data) const {
        return yuuka_memcpy_d2h(data, buf, yuuka_buffer_size(buf)) == YUUKA_OK;
    }
    uint64_t bytes() const { return yuuka_buffer_size(buf); }
    ~buffer() {
        if (buf != nullptr) yuuka_buffer_free(buf);
    }
};

std::vector<uint8_t> make_q8_0_weights(int64_t n_in, int64_t n_out, uint32_t seed) {
    const uint64_t row_bytes = uint64_t(n_in / 32) * 34;
    std::vector<uint8_t> weights(size_t(row_bytes * uint64_t(n_out)));
    std::mt19937 rng(seed);
    for (auto & value : weights) value = uint8_t(rng() & 0xFF);
    for (size_t off = 0; off < weights.size(); off += 34) {
        const uint16_t scale = float_to_half(0.002f);
        std::memcpy(weights.data() + off, &scale, 2);
    }
    return weights;
}

// make_random fills a span with deterministic finite values.
std::vector<float> make_random(size_t count, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::vector<float> values(count);
    for (auto & value : values) {
        value = scale * float(int(rng() % 200) - 100);
    }
    return values;
}

bool add_cast(yuuka_plan * plan, yuuka_buffer * src, yuuka_buffer * dst, uint64_t count) {
    yuuka_op op{};
    op.code = YUUKA_OP_CAST_F16;
    op.buf[0] = src;
    op.buf[1] = dst;
    op.n[0] = count;
    return yuuka_plan_add(plan, &op) == YUUKA_OK;
}

bool add_gemm(yuuka_plan * plan, yuuka_buffer * w, yuuka_buffer * x16,
              yuuka_buffer * out, yuuka_buffer * raw, yuuka_buffer * taps,
              int64_t n_in, int64_t n_out, int64_t rows, bool fused) {
    yuuka_op op{};
    op.code = YUUKA_OP_GEMM;
    op.flags = YUUKA_OP_FLAG_F16_ACT;
    op.buf[0] = w;
    op.buf[1] = x16;
    op.buf[2] = out;
    op.n[0] = uint64_t(n_in);
    op.n[1] = uint64_t(n_out);
    op.n[2] = uint64_t(rows);
    op.u[0] = YUUKA_DTYPE_Q8_0;
    op.u[1] = YUUKA_GEMM_PATH_F16_128;
    if (fused) {
        op.flags |= YUUKA_OP_FLAG_SSM_CONV;
        op.buf[3] = raw;
        op.buf[4] = taps;
    }
    return yuuka_plan_add(plan, &op) == YUUKA_OK;
}

bool add_recurrent(yuuka_plan * plan, yuuka_buffer * conv_state, yuuka_buffer * rec_state,
                   yuuka_buffer * qkv, yuuka_buffer * z, yuuka_buffer * alpha,
                   yuuka_buffer * beta, yuuka_buffer * conv_w, yuuka_buffer * dt,
                   yuuka_buffer * a, yuuka_buffer * norm, yuuka_buffer * out,
                   yuuka_buffer * conv, yuuka_buffer * prepared, int64_t rows,
                   int64_t groups, int64_t heads, int64_t state, int64_t conv_dim,
                   int64_t inner, bool fused) {
    yuuka_op op{};
    op.code = YUUKA_OP_RECURRENT_CHUNK;
    if (fused) {
        op.flags |= YUUKA_OP_FLAG_SSM_CONV_APPLIED;
    }
    op.buf[0] = conv_state;
    op.buf[1] = rec_state;
    op.buf[2] = qkv;
    op.buf[3] = z;
    op.buf[4] = alpha;
    op.buf[5] = beta;
    op.buf[6] = conv_w;
    op.buf[7] = dt;
    op.buf[8] = a;
    op.buf[9] = norm;
    op.buf[10] = out;
    op.buf[11] = conv;
    op.buf[13] = prepared;
    op.n[0] = uint64_t(rows);
    op.n[1] = uint64_t(groups);
    op.n[2] = uint64_t(heads);
    op.n[3] = uint64_t(state);
    op.n[4] = uint64_t(conv_dim);
    op.n[5] = uint64_t(inner);
    op.u[0] = 4;
    op.u[1] = YUUKA_GATE_SIGMOID;
    op.f[0] = 1e-6f;
    op.f[1] = 1.0f / std::sqrt(float(state));
    return yuuka_plan_add(plan, &op) == YUUKA_OK;
}

struct geometry {
    int64_t groups, heads, state, inner, conv_dim, hidden;
};

// compare_round checks one executed round of both arms. It returns the number
// of mismatching buffers reported.
int compare_round(context & ctx, const geometry & g, int64_t rows, int round,
                  buffer & out_ref, buffer & out_fused, buffer & conv_ref,
                  buffer & conv_out, buffer & conv_state_ref, buffer & conv_state_fused,
                  buffer & rec_state_ref, buffer & rec_state_fused, buffer & qkv_ref,
                  buffer & raw) {
    const size_t out_floats = size_t(g.inner) * size_t(rows);
    const size_t rows_floats = size_t(g.conv_dim) * size_t(rows);
    const size_t state_floats = size_t(g.heads) * size_t(g.state) * size_t(g.state);
    std::vector<float> ref_out(out_floats), fused_out(out_floats);
    std::vector<float> ref_conv(rows_floats), fused_conv(rows_floats);
    std::vector<float> qkv(rows_floats), raw_rows(rows_floats);
    std::vector<float> ref_cs(3 * size_t(g.conv_dim)), fused_cs(3 * size_t(g.conv_dim));
    std::vector<float> ref_rs(state_floats), fused_rs(state_floats);
    if (!out_ref.download(ref_out.data()) || !out_fused.download(fused_out.data()) ||
        !conv_ref.download(ref_conv.data()) || !conv_out.download(fused_conv.data()) ||
        !qkv_ref.download(qkv.data()) || !raw.download(raw_rows.data()) ||
        !conv_state_ref.download(ref_cs.data()) || !conv_state_fused.download(fused_cs.data()) ||
        !rec_state_ref.download(ref_rs.data()) || !rec_state_fused.download(fused_rs.data())) {
        std::fprintf(stderr, "round %d download failed\n", round);
        return 1;
    }
    int failures = 0;
    // The raw rows the boundary pass and the carry state read must be the plain
    // projection's output at those positions.
    for (int64_t t = 0; t < rows; ++t) {
        const int64_t local = t % 32;
        if (local < 3 || local >= 29 || t + 3 >= rows) {
            if (std::memcmp(qkv.data() + t * g.conv_dim, raw_rows.data() + t * g.conv_dim,
                            size_t(g.conv_dim) * 4) != 0) {
                std::fprintf(stderr, "round %d raw boundary row %lld mismatch\n", round,
                             static_cast<long long>(t));
                ++failures;
                break;
            }
        }
    }
    if (std::memcmp(ref_conv.data(), fused_conv.data(), rows_floats * 4) != 0) {
        for (size_t i = 0; i < rows_floats; ++i) {
            if (std::memcmp(&ref_conv[i], &fused_conv[i], sizeof(float)) != 0) {
                std::fprintf(stderr,
                             "round %d convolution scratch mismatch at row %zu col %zu: %.9g vs %.9g\n",
                             round, i / size_t(g.conv_dim), i % size_t(g.conv_dim),
                             ref_conv[i], fused_conv[i]);
                break;
            }
        }
        ++failures;
    }
    if (std::memcmp(ref_out.data(), fused_out.data(), out_floats * 4) != 0) {
        std::fprintf(stderr, "round %d recurrence output mismatch\n", round);
        ++failures;
    }
    if (std::memcmp(ref_cs.data(), fused_cs.data(), ref_cs.size() * 4) != 0) {
        std::fprintf(stderr, "round %d convolution state mismatch\n", round);
        ++failures;
    }
    if (std::memcmp(ref_rs.data(), fused_rs.data(), ref_rs.size() * 4) != 0) {
        std::fprintf(stderr, "round %d recurrence state mismatch\n", round);
        ++failures;
    }
    if (failures == 0) {
        std::printf("ssm conv fused projection rows=%lld channels=%lld round=%d: exact\n",
                    static_cast<long long>(rows), static_cast<long long>(g.conv_dim), round);
    }
    return failures;
}

// run_case submits both arms with identical inputs over two chunks so the
// second chunk's boundary rows read the first chunk's carry state.
int run_case(context & ctx, const geometry & g, int64_t rows, uint32_t seed) {
    const int64_t key_dim = g.groups * g.state;
    CHECK(2 * key_dim + g.inner == g.conv_dim);
    CHECK(g.inner == g.heads * g.state);
    CHECK(rows >= 128);
    const size_t n_out = size_t(g.conv_dim);
    const size_t n_in = size_t(g.hidden);

    const std::vector<uint8_t> weights = make_q8_0_weights(g.hidden, g.conv_dim, seed);
    const std::vector<float> x = make_random(n_in * size_t(rows), seed + 1, 0.01f);
    const std::vector<float> taps = make_random(n_out * 4, seed + 2, 0.25f);
    const std::vector<float> z = make_random(size_t(g.inner) * size_t(rows), seed + 3, 0.02f);
    // Positive beta keeps the delta rule away from the singular case.
    std::vector<float> beta = make_random(size_t(g.heads) * size_t(rows), seed + 4, 0.01f);
    const std::vector<float> alpha = make_random(size_t(g.heads) * size_t(rows), seed + 5, 0.01f);
    for (auto & value : beta) value = 0.5f + std::fabs(value);
    const std::vector<float> dt = make_random(size_t(g.heads), seed + 6, 0.05f);
    const std::vector<float> a = make_random(size_t(g.heads), seed + 7, -0.1f);
    const std::vector<float> norm = make_random(size_t(g.state), seed + 8, 0.05f);
    const std::vector<float> conv_state0 = make_random(size_t(3) * n_out, seed + 9, 0.03f);
    const std::vector<float> rec_state0 = make_random(
        size_t(g.heads) * size_t(g.state) * size_t(g.state), seed + 10, 0.01f);
    const size_t prepared_width = size_t(g.conv_dim - g.inner) + size_t(2 * g.heads);

    buffer w, xb, x16, tapsb, zb, betab, alphab, dtb, ab, normb, convwb;
    buffer conv_state[2], rec_state[2], prepared[2];
    buffer raw, conv_out, qkv_ref, conv_ref, out_ref, out_fused;
    const uint64_t x_bytes = uint64_t(n_in * size_t(rows)) * 4;
    const uint64_t rows_bytes = uint64_t(n_out * size_t(rows)) * 4;
    const uint64_t out_bytes = uint64_t(size_t(g.inner) * size_t(rows)) * 4;
    const uint64_t conv_state_bytes = uint64_t(3 * n_out) * 4;
    const uint64_t rec_state_bytes =
        uint64_t(size_t(g.heads) * size_t(g.state) * size_t(g.state)) * 4;
    bool ok =
        w.alloc(ctx.device, uint64_t(weights.size())) &&
        xb.alloc(ctx.device, x_bytes) && x16.alloc(ctx.device, x_bytes / 2) &&
        tapsb.alloc(ctx.device, uint64_t(n_out * 4) * 4) &&
        zb.alloc(ctx.device, uint64_t(size_t(g.inner) * size_t(rows)) * 4) &&
        betab.alloc(ctx.device, uint64_t(size_t(g.heads) * size_t(rows)) * 4) &&
        alphab.alloc(ctx.device, uint64_t(size_t(g.heads) * size_t(rows)) * 4) &&
        dtb.alloc(ctx.device, uint64_t(g.heads) * 4) &&
        ab.alloc(ctx.device, uint64_t(g.heads) * 4) &&
        normb.alloc(ctx.device, uint64_t(g.state) * 4) &&
        convwb.alloc(ctx.device, uint64_t(n_out * 4) * 4) &&
        raw.alloc(ctx.device, rows_bytes) && conv_out.alloc(ctx.device, rows_bytes) &&
        qkv_ref.alloc(ctx.device, rows_bytes) && conv_ref.alloc(ctx.device, rows_bytes) &&
        out_ref.alloc(ctx.device, out_bytes) && out_fused.alloc(ctx.device, out_bytes);
    for (int arm = 0; arm < 2 && ok; ++arm) {
        ok = conv_state[arm].alloc(ctx.device, conv_state_bytes) &&
             rec_state[arm].alloc(ctx.device, rec_state_bytes) &&
             prepared[arm].alloc(ctx.device, uint64_t(prepared_width * size_t(rows)) * 4);
    }
    CHECK(ok);
    CHECK(w.upload(weights.data(), weights.size()));
    CHECK(xb.upload(x.data(), x_bytes));
    CHECK(tapsb.upload(taps.data(), uint64_t(n_out * 4) * 4));
    CHECK(zb.upload(z.data(), z.size() * 4));
    CHECK(betab.upload(beta.data(), beta.size() * 4));
    CHECK(alphab.upload(alpha.data(), alpha.size() * 4));
    CHECK(dtb.upload(dt.data(), dt.size() * 4));
    CHECK(ab.upload(a.data(), a.size() * 4));
    CHECK(normb.upload(norm.data(), norm.size() * 4));
    CHECK(convwb.upload(taps.data(), uint64_t(n_out * 4) * 4));
    for (int arm = 0; arm < 2; ++arm) {
        CHECK(conv_state[arm].upload(conv_state0.data(), conv_state0.size() * 4));
        CHECK(rec_state[arm].upload(rec_state0.data(), rec_state0.size() * 4));
    }

    yuuka_plan * split = nullptr;
    yuuka_plan * fused = nullptr;
    CHECK_STATUS(yuuka_plan_create(ctx.device, &split));
    CHECK_STATUS(yuuka_plan_create(ctx.device, &fused));
    ok = add_cast(split, xb.buf, x16.buf, uint64_t(n_in) * uint64_t(rows)) &&
         add_gemm(split, w.buf, x16.buf, qkv_ref.buf, nullptr, nullptr, g.hidden,
                  g.conv_dim, rows, false) &&
         add_recurrent(split, conv_state[0].buf, rec_state[0].buf, qkv_ref.buf, zb.buf,
                       alphab.buf, betab.buf, convwb.buf, dtb.buf, ab.buf, normb.buf,
                       out_ref.buf, conv_ref.buf, prepared[0].buf, rows, g.groups, g.heads,
                       g.state, g.conv_dim, g.inner, false);
    ok = ok && add_cast(fused, xb.buf, x16.buf, uint64_t(n_in) * uint64_t(rows)) &&
         add_gemm(fused, w.buf, x16.buf, conv_out.buf, raw.buf, tapsb.buf, g.hidden,
                  g.conv_dim, rows, true) &&
         add_recurrent(fused, conv_state[1].buf, rec_state[1].buf, raw.buf, zb.buf,
                       alphab.buf, betab.buf, convwb.buf, dtb.buf, ab.buf, normb.buf,
                       out_fused.buf, conv_out.buf, prepared[1].buf, rows, g.groups, g.heads,
                       g.state, g.conv_dim, g.inner, true);
    if (!ok) {
        std::fprintf(stderr, "plan_add failed: %s\n", yuuka_last_error());
        yuuka_plan_destroy(split);
        yuuka_plan_destroy(fused);
        return 1;
    }
    int status = 0;
    for (int round = 0; round < 2 && status == 0; ++round) {
        if (yuuka_plan_execute(split, ctx.stream, 0, 0, 1, nullptr) != YUUKA_OK ||
            yuuka_plan_execute(fused, ctx.stream, 0, 0, 1, nullptr) != YUUKA_OK) {
            std::fprintf(stderr, "round %d execute failed: %s\n", round, yuuka_last_error());
            status = 1;
            break;
        }
        CHECK_STATUS(yuuka_stream_synchronize(ctx.stream));
        status = compare_round(ctx, g, rows, round, out_ref, out_fused, conv_ref, conv_out,
                               conv_state[0], conv_state[1], rec_state[0], rec_state[1],
                               qkv_ref, raw);
    }
    yuuka_plan_destroy(split);
    yuuka_plan_destroy(fused);
    return status;
}

} // namespace

int main() {
    context ctx;
    const int rc = setup(ctx);
    if (rc != 0) {
        return rc;
    }
    // The qwen4 geometry scaled down: a 128-state recurrence, two key heads,
    // and a 256-value inner width over a 768-wide projection.
    const geometry g{2, 2, 128, 256, 768, 512};
    int status = 0;
    if (status == 0) status = run_case(ctx, g, 128, 11);
    if (status == 0) status = run_case(ctx, g, 129, 12);
    if (status == 0) status = run_case(ctx, g, 161, 13);
    if (status == 0) status = run_case(ctx, g, 512, 14);

    teardown(ctx);
    if (status == 0) {
        std::printf("fused SSM convolution projection: all cases pass\n");
    }
    return status;
}
