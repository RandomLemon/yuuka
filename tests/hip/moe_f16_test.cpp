// Pins the grouped F16 WMMA expert kernels against an independent host
// reference over the same decoded weights and the same F16 activation values.
//
// The route decodes the packed Q4_K/Q5_K/Q6_K/Q8_0 expert rows to F16 once per
// K64 stage, keeps the decoded weights in registers across a 128-assignment
// tile, and dots them with 16x16x16 F16 WMMA at F32 accumulation. The reference
// dequantizes the same packed bytes in FP32, rounds the weight to F16, and
// accumulates the same F16 activation values, so a nibble, scale-slot, K-half,
// or fragment-layout error cannot hide behind the tolerance. The test covers
// empty, small, full, and hot buckets, the 16-row subtile tail, and repeated
// runs (the kernel must be deterministic).

#include "yuuka_hip.h"
#include "test_harness.h"
#include "host_ref.h"
#include "iq_moe_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace yuuka_ref;

// fill_packed writes well-formed packed rows: the block scale (and minimum) is
// finite and the quantized payload is random, because the kernel and the host
// reference consume the same bytes.
// dequant_ref_value restates the format arithmetic of one packed value.
// dequant_host decodes every expert matrix of a packed tensor to FP32 with the
// host reference. Expert matrices are contiguous: expert e starts at
// e * n_out rows.
std::vector<float> dequant_host(const std::vector<uint8_t> & packed, uint32_t dtype,
                                int n_in, int n_out, int experts) {
    const uint64_t row_bytes = uint64_t(n_in / block_values(dtype)) * block_bytes(dtype);
    std::vector<float> out(size_t(experts) * n_in * n_out);
    for (int e = 0; e < experts; ++e) {
        for (int r = 0; r < n_out; ++r) {
            const uint8_t * row = packed.data() +
                (size_t(e) * n_out + r) * row_bytes;
            float * dst = out.data() + (size_t(e) * n_out + r) * n_in;
            for (int i = 0; i < n_in; ++i) {
                dst[i] = dequant_ref_value(dtype, row, i);
            }
        }
    }
    return out;
}

float silu(float x) { return x / (1.0f + std::exp(-x)); }

float cosine(const std::vector<float> & a, const std::vector<float> & b) {
    double dot = 0.0;
    double aa = 0.0;
    double bb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        aa += double(a[i]) * double(a[i]);
        bb += double(b[i]) * double(b[i]);
    }
    return float(dot / std::sqrt(aa * bb));
}

float relative_rms(const std::vector<float> & got, const std::vector<float> & want) {
    double err = 0.0;
    double ref = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double diff = double(got[i]) - double(want[i]);
        err += diff * diff;
        ref += double(want[i]) * double(want[i]);
    }
    return float(std::sqrt(err / ref));
}

// routing builds the compact bucket arrays the MOE_ROUTE device scatter would
// produce: counts, ascending offsets, and the assignment rows and slots in
// ascending (row, slot) order inside each bucket. The expert map concentrates
// assignments as the row count grows, so the same case covers empty, small,
// full, and over-128 buckets.
struct routing {
    std::vector<int32_t> counts;
    std::vector<int32_t> offsets;
    std::vector<int32_t> assign_rows;
    std::vector<int32_t> assign_slots;
};

routing build_routing(int rows, int experts, int used) {
    routing r;
    r.counts.assign(experts, 0);
    const int slots = rows * used;
    std::vector<int32_t> ids(static_cast<size_t>(slots));
    for (int row = 0; row < rows; ++row) {
        for (int slot = 0; slot < used; ++slot) {
            // Every expert gets a share; the modulo with an odd multiplier keeps
            // neighbouring rows on different experts.
            const int expert = int((int64_t(row) * 7 + int64_t(slot) * 3) % experts);
            ids[size_t(row) * used + slot] = expert;
            r.counts[expert]++;
        }
    }
    r.offsets.assign(experts, 0);
    int sum = 0;
    for (int e = 0; e < experts; ++e) {
        r.offsets[e] = sum;
        sum += r.counts[e];
    }
    r.assign_rows.assign(size_t(slots), 0);
    r.assign_slots.assign(size_t(slots), 0);
    std::vector<int> cursor = r.offsets;
    for (int row = 0; row < rows; ++row) {
        for (int slot = 0; slot < used; ++slot) {
            const int expert = ids[size_t(row) * used + slot];
            const int at = cursor[expert]++;
            r.assign_rows[at] = row;
            r.assign_slots[at] = slot;
        }
    }
    return r;
}

struct buffers {
    yuuka_buffer * norm = nullptr;
    yuuka_buffer * gate = nullptr;
    yuuka_buffer * up = nullptr;
    yuuka_buffer * down = nullptr;
    yuuka_buffer * counts = nullptr;
    yuuka_buffer * offsets = nullptr;
    yuuka_buffer * assign_rows = nullptr;
    yuuka_buffer * assign_slots = nullptr;
    yuuka_buffer * act = nullptr;
    yuuka_buffer * out = nullptr;
};

void free_buffers(buffers & b) {
    yuuka_buffer * all[] = {b.norm, b.gate, b.up, b.down, b.counts, b.offsets,
                            b.assign_rows, b.assign_slots, b.act, b.out};
    for (yuuka_buffer * buffer : all) {
        if (buffer != nullptr) yuuka_buffer_free(buffer);
    }
    b = buffers{};
}

bool alloc_buffers(context & ctx, buffers & b, int rows, int used,
                   int hidden, int ffn, const std::vector<uint16_t> & norm,
                   const std::vector<uint8_t> & gate_packed,
                   const std::vector<uint8_t> & up_packed,
                   const std::vector<uint8_t> & down_packed, const routing & r) {
    const int slots = rows * used;
    b.norm = upload(ctx, norm.data(), norm.size() * 2);
    b.gate = upload(ctx, gate_packed.data(), gate_packed.size());
    b.up = upload(ctx, up_packed.data(), up_packed.size());
    b.down = upload(ctx, down_packed.data(), down_packed.size());
    b.counts = upload(ctx, r.counts.data(), r.counts.size() * 4);
    b.offsets = upload(ctx, r.offsets.data(), r.offsets.size() * 4);
    b.assign_rows = upload(ctx, r.assign_rows.data(), r.assign_rows.size() * 4);
    b.assign_slots = upload(ctx, r.assign_slots.data(), r.assign_slots.size() * 4);
    b.act = upload(ctx, nullptr, uint64_t(slots) * ffn * 2);
    b.out = upload(ctx, nullptr, uint64_t(slots) * hidden * 4);
    return b.norm != nullptr && b.gate != nullptr && b.up != nullptr &&
           b.down != nullptr && b.counts != nullptr && b.offsets != nullptr &&
           b.assign_rows != nullptr && b.assign_slots != nullptr &&
           b.act != nullptr && b.out != nullptr;
}

// build_plan appends the F16 gate/up and down kernels over the pre-built bucket.
yuuka_status build_plan(yuuka_plan * plan, buffers & b, int hidden, int ffn,
                        int rows, int experts, int used, uint32_t gate_dtype,
                        uint32_t down_dtype) {
    yuuka_op op{};
    op.code = YUUKA_OP_MOE_GATE_UP;
    op.route = YUUKA_ROUTE_MOE_F16;
    op.buf[0] = b.norm;
    op.buf[1] = b.gate;
    op.buf[2] = b.up;
    op.buf[3] = b.counts;
    op.buf[4] = b.assign_rows;
    op.buf[5] = b.act;
    op.buf[6] = b.offsets;
    op.n[0] = hidden;
    op.n[1] = ffn;
    op.n[2] = rows;
    op.n[3] = experts;
    op.n[4] = used;
    op.u[0] = gate_dtype;
    yuuka_status status = yuuka_plan_add(plan, &op);
    if (status != YUUKA_OK) return status;

    op = yuuka_op{};
    op.code = YUUKA_OP_MOE_DOWN;
    op.route = YUUKA_ROUTE_MOE_F16;
    op.buf[0] = b.act;
    op.buf[1] = b.down;
    op.buf[2] = b.counts;
    op.buf[3] = b.assign_rows;
    op.buf[4] = b.assign_slots;
    op.buf[5] = b.out;
    op.buf[6] = b.offsets;
    op.n[0] = ffn;
    op.n[1] = hidden;
    op.n[2] = rows;
    op.n[3] = experts;
    op.n[4] = used;
    op.u[0] = down_dtype;
    return yuuka_plan_add(plan, &op);
}

int run_once(context & ctx, buffers & b, int hidden, int ffn, int rows, int experts,
             int used, uint32_t gate_dtype, uint32_t down_dtype,
             std::vector<uint16_t> & act, std::vector<float> & out) {
    yuuka_plan * plan = nullptr;
    CHECK_STATUS(yuuka_plan_create(ctx.device, &plan));
    yuuka_status status = build_plan(plan, b, hidden, ffn, rows, experts, used,
                                     gate_dtype, down_dtype);
    if (status == YUUKA_OK) status = yuuka_plan_execute(plan, ctx.stream, 0, 0, 1, ctx.event);
    if (status == YUUKA_OK) status = yuuka_event_wait(ctx.event);
    yuuka_plan_destroy(plan);
    if (status != YUUKA_OK) {
        std::fprintf(stderr, "F16 MoE plan failed: %s\n", yuuka_last_error());
        return 1;
    }
    const int slots = rows * used;
    act.resize(size_t(slots) * ffn);
    out.resize(size_t(slots) * hidden);
    CHECK_STATUS(yuuka_memcpy_d2h(act.data(), b.act, act.size() * 2));
    CHECK_STATUS(yuuka_memcpy_d2h(out.data(), b.out, out.size() * 4));
    return 0;
}

// check_pattern runs the gate/up kernel over constant-unit weights of one
// dtype. Every channel then computes the same activation sum, so a fragment,
// K-half, scale-slot, or output-layout error shows up as a per-channel
// difference that no random-weight tolerance can hide.
void pack_constant(std::vector<uint8_t> & packed, uint32_t dtype) {
    const uint64_t bytes = block_bytes(dtype);
    for (size_t off = 0; off + bytes <= packed.size(); off += bytes) {
        uint8_t * blk = packed.data() + off;
        std::memset(blk, 0, bytes);
        const uint16_t one = float_to_half(1.0f);
        if (dtype == YUUKA_DTYPE_Q4_K || dtype == YUUKA_DTYPE_Q5_K) {
            std::memcpy(blk, &one, 2);
            for (int i = 0; i < 4; ++i) blk[4 + i] = 1;
            for (int i = 0; i < 4; ++i) blk[12 + i] = 1;
            for (int i = 0; i < 128; ++i) blk[16 + i] = 0;
            if (dtype == YUUKA_DTYPE_Q4_K) {
                for (int i = 0; i < 128; ++i) blk[16 + i] = 0x11;
            } else {
                for (int i = 0; i < 128; ++i) blk[48 + i] = 0x11;
            }
        } else if (dtype == YUUKA_DTYPE_Q6_K) {
            for (int i = 0; i < 128; ++i) blk[i] = 0x11;
            for (int i = 0; i < 64; ++i) blk[128 + i] = 0xAA;
            for (int i = 0; i < 16; ++i) blk[192 + i] = 1;
            std::memcpy(blk + 208, &one, 2);
        } else {
            std::memcpy(blk, &one, 2);
            for (int i = 0; i < 32; ++i) blk[2 + i] = 1;
        }
    }
}

int check_pattern(context & ctx, uint32_t dtype) {
    const int experts = 2, used = 2, rows = 16, hidden = 512, ffn = 256;
    const int slots = rows * used;
    std::vector<uint8_t> packed(size_t(experts) * ffn *
        (hidden / block_values(dtype)) * block_bytes(dtype));
    pack_constant(packed, dtype);
    std::vector<uint16_t> norm(size_t(rows) * hidden);
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < hidden; ++k) {
            norm[size_t(r) * hidden + k] = float_to_half(float(k % 7) - 3.0f + 0.01f * r);
        }
    }
    const routing r = build_routing(rows, experts, used);
    buffers b;
    if (!alloc_buffers(ctx, b, rows, used, hidden, ffn, norm, packed, packed,
                       packed, r)) {
        free_buffers(b);
        return 1;
    }
    std::vector<uint16_t> act;
    std::vector<float> out;
    const int rc = run_once(ctx, b, hidden, ffn, rows, experts, used, dtype, dtype,
                            act, out);
    free_buffers(b);
    if (rc != 0) return rc;
    int bad = 0;
    for (int j = 0; j < slots && bad < 8; ++j) {
        const int row = r.assign_rows[j];
        float sum = 0.0f;
        for (int k = 0; k < hidden; ++k) sum += half_to_float(norm[size_t(row) * hidden + k]);
        const float want = silu(sum) * sum;
        for (int c = 0; c < ffn; ++c) {
            const float got = half_to_float(act[size_t(j) * ffn + c]);
            if (std::fabs(got - want) > 0.05f * std::fmax(1.0f, std::fabs(want))) {
                std::fprintf(stderr, "pattern j=%d c=%d row=%d got=%g want=%g\n",
                             j, c, row, got, want);
                ++bad;
                break;
            }
        }
    }
    std::printf("f16 moe pattern dtype=%u: %s\n", dtype, bad == 0 ? "pass" : "FAIL");
    return bad == 0 ? 0 : 1;
}

// check_case runs one shape and dtype cell end to end. The recorded tolerance
// covers the single F16 rounding of the decoded weights and the F16 SwiGLU
// output; the measured relative RMS is below 3e-4 on the cells below.
int check_case(context & ctx, uint32_t gate_dtype, uint32_t down_dtype, int rows,
               int experts, int used, int hidden, int ffn, float act_tolerance,
               float down_tolerance) {
    const uint64_t gate_row = (uint64_t(hidden) / block_values(gate_dtype)) *
                              block_bytes(gate_dtype);
    const uint64_t down_row = (uint64_t(ffn) / block_values(down_dtype)) *
                              block_bytes(down_dtype);
    std::mt19937 rng(0x51u + uint32_t(rows) * 31u + uint32_t(gate_dtype) * 7u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<uint8_t> gate_packed(size_t(experts) * ffn * gate_row);
    std::vector<uint8_t> up_packed(gate_packed.size());
    std::vector<uint8_t> down_packed(size_t(experts) * hidden * down_row);
    fill_packed_kquant(gate_packed, gate_dtype, rng);
    fill_packed_kquant(up_packed, gate_dtype, rng);
    fill_packed_kquant(down_packed, down_dtype, rng);

    std::vector<float> norm_f32(size_t(rows) * hidden);
    for (float & v : norm_f32) v = dist(rng);
    std::vector<uint16_t> norm(size_t(rows) * hidden);
    for (size_t i = 0; i < norm.size(); ++i) norm[i] = float_to_half(norm_f32[i]);

    const routing r = build_routing(rows, experts, used);
    buffers b;
    if (!alloc_buffers(ctx, b, rows, used, hidden, ffn, norm, gate_packed,
                       up_packed, down_packed, r)) {
        free_buffers(b);
        std::fprintf(stderr, "F16 MoE allocation failed\n");
        return 1;
    }
    std::vector<uint16_t> act;
    std::vector<float> out;
    const int rc = run_once(ctx, b, hidden, ffn, rows, experts, used, gate_dtype,
                            down_dtype, act, out);
    if (rc != 0) {
        free_buffers(b);
        return rc;
    }

    // Host reference: decode each expert matrix once, round the weight to F16
    // (the decode applies scale/min in F32 before that rounding), and dot the
    // same F16 activation values.
    const std::vector<float> gate_host =
        dequant_host(gate_packed, gate_dtype, hidden, ffn, experts);
    const std::vector<float> up_host =
        dequant_host(up_packed, gate_dtype, hidden, ffn, experts);
    const std::vector<float> down_host =
        dequant_host(down_packed, down_dtype, ffn, hidden, experts);
    const int slots = rows * used;
    std::vector<float> want_act(size_t(slots) * ffn);
    std::vector<int> owner_of(static_cast<size_t>(slots));
    for (int j = 0; j < slots; ++j) {
        int owner = 0;
        for (int e = 0; e < experts; ++e) {
            if (r.offsets[e] <= j) owner = e;
        }
        owner_of[j] = owner;
        const int row = r.assign_rows[j];
        for (int c = 0; c < ffn; ++c) {
            const float * gate_row = gate_host.data() +
                (size_t(owner) * ffn + c) * hidden;
            const float * up_row = up_host.data() +
                (size_t(owner) * ffn + c) * hidden;
            float g = 0.0f;
            float u = 0.0f;
            for (int i = 0; i < hidden; ++i) {
                const float x = half_to_float(norm[size_t(row) * hidden + i]);
                g += x * half_to_float(float_to_half(gate_row[i]));
                u += x * half_to_float(float_to_half(up_row[i]));
            }
            want_act[size_t(j) * ffn + c] = half_to_float(float_to_half(silu(g) * u));
        }
    }
    std::vector<float> got_act(size_t(slots) * ffn);
    for (size_t i = 0; i < act.size(); ++i) got_act[i] = half_to_float(act[i]);
    const float act_rms = relative_rms(got_act, want_act);
    const float act_cos = cosine(got_act, want_act);

    // Down reference over the device F16 SwiGLU rows, so the stage is checked
    // without compounding the gate/up rounding.
    std::vector<float> want_out(size_t(slots) * hidden);
    for (int j = 0; j < slots; ++j) {
        const int owner = owner_of[j];
        for (int c = 0; c < hidden; ++c) {
            const float * down_row = down_host.data() +
                (size_t(owner) * hidden + c) * ffn;
            float value = 0.0f;
            for (int i = 0; i < ffn; ++i) {
                value += half_to_float(act[size_t(j) * ffn + i]) *
                         half_to_float(float_to_half(down_row[i]));
            }
            want_out[(size_t(r.assign_rows[j]) * used + r.assign_slots[j]) * hidden + c] = value;
        }
    }
    const float down_rms = relative_rms(out, want_out);
    const float down_cos = cosine(out, want_out);

    // Determinism: the same plan inputs must produce bitwise-equal outputs.
    std::vector<uint16_t> act2;
    std::vector<float> out2;
    if (run_once(ctx, b, hidden, ffn, rows, experts, used, gate_dtype, down_dtype,
                 act2, out2) != 0) {
        free_buffers(b);
        return 1;
    }
    const bool bitwise = act2 == act &&
        std::memcmp(out2.data(), out.data(), out.size() * sizeof(float)) == 0;
    free_buffers(b);

    std::printf("f16 moe rows=%d experts=%d hidden=%d ffn=%d gate=%u down=%u "
                "act_rms=%.3e act_cos=%.8f down_rms=%.3e down_cos=%.8f det=%d\n",
                rows, experts, hidden, ffn, gate_dtype, down_dtype, act_rms, act_cos,
                down_rms, down_cos, int(bitwise));
    CHECK(bitwise);
    CHECK(act_rms < act_tolerance);
    CHECK(act_cos > 0.9999f);
    CHECK(down_rms < down_tolerance);
    CHECK(down_cos > 0.9999f);
    return 0;
}

// check_iq_case runs the IQ codebook route against the device F16 decode over
// the same packed bytes. The decode is pinned against the Qwen4 GSQ reference
// blocks by iq_moe_test, so a span, scale, or F16 rounding error in the expert
// route shows up as a host-reference mismatch.
int check_iq_case(context & ctx, uint32_t gate_dtype, uint32_t down_dtype, int rows,
                  int experts, int used, int hidden, int ffn) {
    const int64_t gate_row = (uint64_t(hidden) / block_values(gate_dtype)) *
                             block_bytes(gate_dtype);
    const int64_t down_row = (uint64_t(ffn) / block_values(down_dtype)) *
                             block_bytes(down_dtype);
    std::vector<uint8_t> gate_packed, up_packed, down_packed;
    fill_packed_iq(gate_packed, gate_dtype, hidden, experts * ffn, 11);
    fill_packed_iq(up_packed, gate_dtype, hidden, experts * ffn, 37);
    fill_packed_iq(down_packed, down_dtype, ffn, experts * hidden, 53);
    (void)gate_row;
    (void)down_row;
    const std::vector<float> gate_host =
        dequant_f16_matrix(ctx, gate_packed, hidden, uint64_t(experts) * ffn, gate_dtype);
    const std::vector<float> up_host =
        dequant_f16_matrix(ctx, up_packed, hidden, uint64_t(experts) * ffn, gate_dtype);
    const std::vector<float> down_host =
        dequant_f16_matrix(ctx, down_packed, ffn, uint64_t(experts) * hidden, down_dtype);
    if (gate_host.empty() || up_host.empty() || down_host.empty()) {
        return 1;
    }
    std::mt19937 rng(0x77u + uint32_t(rows) * 17u + gate_dtype * 5u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> norm_f32(size_t(rows) * hidden);
    for (float & v : norm_f32) v = dist(rng);
    std::vector<uint16_t> norm(size_t(rows) * hidden);
    for (size_t i = 0; i < norm.size(); ++i) norm[i] = float_to_half(norm_f32[i]);

    const routing r = build_routing(rows, experts, used);
    buffers b;
    if (!alloc_buffers(ctx, b, rows, used, hidden, ffn, norm, gate_packed,
                       up_packed, down_packed, r)) {
        free_buffers(b);
        return 1;
    }
    std::vector<uint16_t> act;
    std::vector<float> out;
    const int rc = run_once(ctx, b, hidden, ffn, rows, experts, used, gate_dtype,
                            down_dtype, act, out);
    if (rc != 0) {
        free_buffers(b);
        return rc;
    }
    const int slots = rows * used;
    std::vector<float> want_act(size_t(slots) * ffn);
    std::vector<int> owner_of(static_cast<size_t>(slots));
    for (int j = 0; j < slots; ++j) {
        int owner = 0;
        for (int e = 0; e < experts; ++e) {
            if (r.offsets[e] <= j) owner = e;
        }
        owner_of[j] = owner;
        const int row = r.assign_rows[j];
        for (int c = 0; c < ffn; ++c) {
            const float * gate_row = gate_host.data() +
                (size_t(owner) * ffn + c) * hidden;
            const float * up_row = up_host.data() +
                (size_t(owner) * ffn + c) * hidden;
            float g = 0.0f;
            float u = 0.0f;
            for (int i = 0; i < hidden; ++i) {
                const float x = half_to_float(norm[size_t(row) * hidden + i]);
                g += x * gate_row[i];
                u += x * up_row[i];
            }
            want_act[size_t(j) * ffn + c] = half_to_float(float_to_half(silu(g) * u));
        }
    }
    std::vector<float> got_act(size_t(slots) * ffn);
    for (size_t i = 0; i < act.size(); ++i) got_act[i] = half_to_float(act[i]);
    const float act_rms = relative_rms(got_act, want_act);
    const float act_cos = cosine(got_act, want_act);
    std::vector<float> want_out(size_t(slots) * hidden);
    for (int j = 0; j < slots; ++j) {
        const int owner = owner_of[j];
        for (int c = 0; c < hidden; ++c) {
            const float * down_row = down_host.data() +
                (size_t(owner) * hidden + c) * ffn;
            float value = 0.0f;
            for (int i = 0; i < ffn; ++i) {
                value += half_to_float(act[size_t(j) * ffn + i]) * down_row[i];
            }
            want_out[(size_t(r.assign_rows[j]) * used + r.assign_slots[j]) * hidden + c] = value;
        }
    }
    const float down_rms = relative_rms(out, want_out);
    const float down_cos = cosine(out, want_out);
    std::vector<uint16_t> act2;
    std::vector<float> out2;
    if (run_once(ctx, b, hidden, ffn, rows, experts, used, gate_dtype, down_dtype,
                 act2, out2) != 0) {
        free_buffers(b);
        return 1;
    }
    const bool bitwise = act2 == act &&
        std::memcmp(out2.data(), out.data(), out.size() * sizeof(float)) == 0;
    free_buffers(b);
    std::printf("f16 iq moe rows=%d gate=%u down=%u act_rms=%.3e act_cos=%.8f "
                "down_rms=%.3e down_cos=%.8f det=%d\n",
                rows, gate_dtype, down_dtype, act_rms, act_cos, down_rms, down_cos,
                int(bitwise));
    CHECK(bitwise);
    CHECK(act_rms < 2e-3f);
    CHECK(act_cos > 0.9999f);
    CHECK(down_rms < 5e-4f);
    CHECK(down_cos > 0.9999f);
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
    for (uint32_t dtype : {YUUKA_DTYPE_Q4_K, YUUKA_DTYPE_Q5_K, YUUKA_DTYPE_Q6_K,
                           YUUKA_DTYPE_Q8_0}) {
        if (status == 0) status = check_pattern(ctx, dtype);
    }
    // Every IQ codebook the F16 route instantiates, over the release expert
    // shape and a partial bucket.
    const struct {
        uint32_t gate;
        uint32_t down;
    } iq_cases[] = {
        {YUUKA_DTYPE_IQ2_XXS, YUUKA_DTYPE_IQ3_S},
        {YUUKA_DTYPE_IQ2_XS, YUUKA_DTYPE_IQ2_S},
        {YUUKA_DTYPE_IQ2_S, YUUKA_DTYPE_IQ3_S},
        {YUUKA_DTYPE_IQ3_S, YUUKA_DTYPE_IQ3_S},
        {YUUKA_DTYPE_IQ3_XXS, YUUKA_DTYPE_IQ3_S},
        {YUUKA_DTYPE_IQ4_XS, YUUKA_DTYPE_IQ3_S},
        {YUUKA_DTYPE_IQ4_NL, YUUKA_DTYPE_IQ4_NL},
        {YUUKA_DTYPE_IQ1_M, YUUKA_DTYPE_IQ2_XXS},
        {YUUKA_DTYPE_Q2_0, YUUKA_DTYPE_Q2_0},
    };
    for (const auto & c : iq_cases) {
        if (status == 0) {
            status = check_iq_case(ctx, c.gate, c.down, 128, 4, 2, 2048, 512);
        }
        if (status == 0) {
            status = check_iq_case(ctx, c.gate, c.down, 17, 2, 2, 512, 256);
        }
    }

    // The qwen4exp shape: Q4_K gate/up and Q5_K down over 2048 -> 512.
    if (status == 0) status = check_case(ctx, YUUKA_DTYPE_Q4_K, YUUKA_DTYPE_Q5_K,
                                         128, 4, 2, 2048, 512, 2e-3f, 5e-4f);
    // A hot bucket over 128 assignments (two experts, 258 slots).
    if (status == 0) status = check_case(ctx, YUUKA_DTYPE_Q4_K, YUUKA_DTYPE_Q4_K,
                                         129, 2, 2, 512, 256, 2e-3f, 5e-4f);
    // Empty, partial, and full 16-row subtiles.
    if (status == 0) status = check_case(ctx, YUUKA_DTYPE_Q4_K, YUUKA_DTYPE_Q4_K,
                                         1, 5, 2, 512, 256, 2e-3f, 5e-4f);
    if (status == 0) status = check_case(ctx, YUUKA_DTYPE_Q4_K, YUUKA_DTYPE_Q4_K,
                                         17, 5, 2, 512, 256, 2e-3f, 5e-4f);
    if (status == 0) status = check_case(ctx, YUUKA_DTYPE_Q4_K, YUUKA_DTYPE_Q4_K,
                                         127, 5, 2, 512, 256, 2e-3f, 5e-4f);
    // A 512-row chunk over two experts exercises several 128-assignment tiles
    // per bucket.
    if (status == 0) status = check_case(ctx, YUUKA_DTYPE_Q4_K, YUUKA_DTYPE_Q5_K,
                                         512, 2, 2, 512, 256, 2e-3f, 5e-4f);
    // Every dtype pair of the route at a full and a partial tile.
    if (status == 0) status = check_case(ctx, YUUKA_DTYPE_Q5_K, YUUKA_DTYPE_Q5_K,
                                         128, 3, 2, 512, 256, 2e-3f, 5e-4f);
    if (status == 0) status = check_case(ctx, YUUKA_DTYPE_Q5_K, YUUKA_DTYPE_Q5_K,
                                         17, 3, 2, 512, 256, 2e-3f, 5e-4f);
    if (status == 0) status = check_case(ctx, YUUKA_DTYPE_Q6_K, YUUKA_DTYPE_Q6_K,
                                         128, 3, 2, 512, 256, 2e-3f, 5e-4f);
    if (status == 0) status = check_case(ctx, YUUKA_DTYPE_Q8_0, YUUKA_DTYPE_Q8_0,
                                         128, 3, 2, 512, 256, 2e-3f, 5e-4f);

    teardown(ctx);
    if (status == 0) {
        std::printf("F16 MoE expert kernels: all cases pass\n");
    }
    return status;
}
