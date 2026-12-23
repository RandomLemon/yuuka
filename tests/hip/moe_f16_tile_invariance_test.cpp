// Pins the register-resident F16 expert route against the LDS weight-block
// reference route bit for bit.
//
// Section 4.2 of the qwen4 Phase 7 plan requires every routed-expert output row
// to be identical across the assignment tile and the bucket shape. This test
// runs both routes over the same packed weights, the same F16 activation tile,
// and the same compact bucket, then compares the F16 SwiGLU rows and the FP32
// down rows byte for byte. It covers bucket sizes of 1, 7, 9, 16, 17, 33, 48,
// 95, 96, 127, 128, 129, and 512 assignments, empty buckets, a hot bucket, and
// every dtype pair the route decodes.
//
// It also checks the F16 down output: the flag must produce exactly the
// round-to-nearest image of the FP32 rows the same route writes without it.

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

// float_to_half is the round-to-nearest-even conversion the device's
// __float2half performs, so the F16 down output can be checked against the FP32
// rows the same route writes.
// fill_packed writes well-formed packed rows: the block scale (and minimum) is
// finite and the quantized payload is random.
// routing is an explicit compact bucket: the counts are given, so a cell can
// place empty, short, tile-boundary, and over-tile buckets side by side.
struct routing {
    std::vector<int32_t> counts;
    std::vector<int32_t> offsets;
    std::vector<int32_t> assign_rows;
    std::vector<int32_t> assign_slots;
    int rows = 0;
};

routing build_routing(const std::vector<int> & counts, int used) {
    routing r;
    r.counts.assign(counts.begin(), counts.end());
    r.offsets.assign(counts.size(), 0);
    int sum = 0;
    for (size_t e = 0; e < counts.size(); ++e) {
        r.offsets[e] = sum;
        sum += counts[e];
    }
    r.rows = (sum + used - 1) / used;
    const int slots = r.rows * used;
    r.assign_rows.assign(size_t(slots), 0);
    r.assign_slots.assign(size_t(slots), 0);
    // Assignments are handed out in (row, slot) order so every pair is unique
    // and every row index is in range.
    int next = 0;
    for (int j = 0; j < sum; ++j) {
        r.assign_rows[size_t(j)] = next / used;
        r.assign_slots[size_t(j)] = next % used;
        ++next;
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
    yuuka_buffer * out_f16 = nullptr;
};

void free_buffers(buffers & b) {
    yuuka_buffer * all[] = {b.norm, b.gate, b.up, b.down, b.counts, b.offsets,
                            b.assign_rows, b.assign_slots, b.act, b.out, b.out_f16};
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
    b.out_f16 = upload(ctx, nullptr, uint64_t(slots) * hidden * 2);
    return b.norm != nullptr && b.gate != nullptr && b.up != nullptr &&
           b.down != nullptr && b.counts != nullptr && b.offsets != nullptr &&
           b.assign_rows != nullptr && b.assign_slots != nullptr &&
           b.act != nullptr && b.out != nullptr && b.out_f16 != nullptr;
}

// run_route executes the gate/up and down kernels with the given flags and
// returns the F16 SwiGLU tile and the down rows.
int run_route(context & ctx, buffers & b, int hidden, int ffn, int rows, int experts,
              int used, uint32_t gate_dtype, uint32_t down_dtype, uint32_t gate_flags,
              uint32_t down_flags, std::vector<uint16_t> & act, std::vector<float> & out,
              std::vector<uint16_t> * out_f16) {
    yuuka_plan * plan = nullptr;
    CHECK_STATUS(yuuka_plan_create(ctx.device, &plan));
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
    op.flags = gate_flags;
    yuuka_status status = yuuka_plan_add(plan, &op);

    op = yuuka_op{};
    op.code = YUUKA_OP_MOE_DOWN;
    op.route = YUUKA_ROUTE_MOE_F16;
    op.buf[0] = b.act;
    op.buf[1] = b.down;
    op.buf[2] = b.counts;
    op.buf[3] = b.assign_rows;
    op.buf[4] = b.assign_slots;
    op.buf[5] = (down_flags & YUUKA_OP_FLAG_MOE_OUT_F16) != 0 ? b.out_f16 : b.out;
    op.buf[6] = b.offsets;
    op.n[0] = ffn;
    op.n[1] = hidden;
    op.n[2] = rows;
    op.n[3] = experts;
    op.n[4] = used;
    op.u[0] = down_dtype;
    op.flags = down_flags;
    if (status == YUUKA_OK) status = yuuka_plan_add(plan, &op);
    if (status == YUUKA_OK) {
        status = yuuka_plan_execute(plan, ctx.stream, 0, 0, 1, ctx.event);
    }
    if (status == YUUKA_OK) status = yuuka_event_wait(ctx.event);
    yuuka_plan_destroy(plan);
    if (status != YUUKA_OK) {
        std::fprintf(stderr, "F16 MoE plan failed: %s\n", yuuka_last_error());
        return 1;
    }
    const int slots = rows * used;
    act.resize(size_t(slots) * ffn);
    CHECK_STATUS(yuuka_memcpy_d2h(act.data(), b.act, act.size() * 2));
    if ((down_flags & YUUKA_OP_FLAG_MOE_OUT_F16) != 0) {
        if (out_f16 == nullptr) {
            return 1;
        }
        out_f16->resize(size_t(slots) * hidden);
        CHECK_STATUS(yuuka_memcpy_d2h(out_f16->data(), b.out_f16, out_f16->size() * 2));
    } else {
        out.resize(size_t(slots) * hidden);
        CHECK_STATUS(yuuka_memcpy_d2h(out.data(), b.out, out.size() * 4));
    }
    return 0;
}

struct tiled_buffers {
    yuuka_buffer * offsets = nullptr;
    yuuka_buffer * assign_rows = nullptr;
    yuuka_buffer * assign_slots = nullptr;
    yuuka_buffer * tiles = nullptr;
    yuuka_buffer * act = nullptr;
};

void free_tiled_buffers(tiled_buffers & b) {
    yuuka_buffer * all[] = {b.offsets, b.assign_rows, b.assign_slots, b.tiles, b.act};
    for (yuuka_buffer * buffer : all) {
        if (buffer != nullptr) yuuka_buffer_free(buffer);
    }
    b = tiled_buffers{};
}

// run_tiled_route builds the 16-row-padded buckets and F16 work-tile
// descriptors the MOE_ROUTE F16-tiles path emits, then executes the tiled
// gate/up and down kernels over the same assigned rows.
int run_tiled_route(context & ctx, buffers & b, const routing & r, int rows,
                    int experts, int used, int hidden, int ffn,
                    uint32_t gate_dtype, uint32_t down_dtype,
                    std::vector<uint16_t> & act, std::vector<float> & out,
                    std::vector<int32_t> * padded_offsets = nullptr,
                    std::vector<int32_t> * padded_rows_out = nullptr,
                    uint32_t extra_flags = 0) {
    uint64_t padded_rows = 0;
    yuuka_moe_f16_tiles_layout layout{};
    if (!yuuka_moe_padded_rows(rows, experts, used, &padded_rows) ||
        !yuuka_moe_f16_tiles_compute_layout(rows, experts, used, &layout)) {
        return 1;
    }
    std::vector<int32_t> p_offsets(experts, 0);
    std::vector<int32_t> p_rows(size_t(padded_rows), -1);
    std::vector<int32_t> p_slots(size_t(padded_rows), -1);
    std::vector<uint8_t> tile_bytes(size_t(layout.total_bytes), 0);
    auto * tile_header = reinterpret_cast<int32_t *>(tile_bytes.data());
    auto * tiles = reinterpret_cast<yuuka_moe_work_tile *>(tile_bytes.data() + layout.off_tiles);
    int running = 0;
    int tile_count = 0;
    for (int e = 0; e < experts; ++e) {
        const int count = r.counts[size_t(e)];
        p_offsets[size_t(e)] = running;
        for (int j = 0; j < count; ++j) {
            p_rows[size_t(running + j)] = r.assign_rows[size_t(r.offsets[size_t(e)] + j)];
            p_slots[size_t(running + j)] = r.assign_slots[size_t(r.offsets[size_t(e)] + j)];
        }
        const int padded = (count + 15) / 16 * 16;
        for (int first = 0; first < padded; first += 128) {
            const int take = padded - first < 128 ? padded - first : 128;
            tiles[tile_count++] = yuuka_moe_work_tile{e, first, take};
        }
        running += padded;
    }
    tile_header[0] = tile_count;

    tiled_buffers tb;
    tb.offsets = upload(ctx, p_offsets.data(), p_offsets.size() * 4);
    tb.assign_rows = upload(ctx, p_rows.data(), p_rows.size() * 4);
    tb.assign_slots = upload(ctx, p_slots.data(), p_slots.size() * 4);
    tb.tiles = upload(ctx, tile_bytes.data(), tile_bytes.size());
    tb.act = upload(ctx, nullptr, uint64_t(padded_rows) * ffn * 2);
    if (tb.offsets == nullptr || tb.assign_rows == nullptr || tb.assign_slots == nullptr ||
        tb.tiles == nullptr || tb.act == nullptr) {
        free_tiled_buffers(tb);
        return 1;
    }
    yuuka_plan * plan = nullptr;
    CHECK_STATUS(yuuka_plan_create(ctx.device, &plan));
    yuuka_op op{};
    op.code = YUUKA_OP_MOE_GATE_UP;
    op.route = YUUKA_ROUTE_MOE_F16;
    op.flags = YUUKA_OP_FLAG_MOE_F16_TILES | extra_flags;
    op.buf[0] = b.norm;
    op.buf[1] = b.gate;
    op.buf[2] = b.up;
    op.buf[3] = b.counts;
    op.buf[4] = tb.assign_rows;
    op.buf[5] = tb.act;
    op.buf[6] = tb.offsets;
    op.buf[7] = tb.tiles;
    op.n[0] = hidden;
    op.n[1] = ffn;
    op.n[2] = rows;
    op.n[3] = experts;
    op.n[4] = used;
    op.u[0] = gate_dtype;
    yuuka_status status = yuuka_plan_add(plan, &op);
    op = yuuka_op{};
    op.code = YUUKA_OP_MOE_DOWN;
    op.route = YUUKA_ROUTE_MOE_F16;
    op.flags = YUUKA_OP_FLAG_MOE_F16_TILES | extra_flags;
    op.buf[0] = tb.act;
    op.buf[1] = b.down;
    op.buf[2] = b.counts;
    op.buf[3] = tb.assign_rows;
    op.buf[4] = tb.assign_slots;
    op.buf[5] = b.out;
    op.buf[6] = tb.offsets;
    op.buf[7] = tb.tiles;
    op.n[0] = ffn;
    op.n[1] = hidden;
    op.n[2] = rows;
    op.n[3] = experts;
    op.n[4] = used;
    op.u[0] = down_dtype;
    if (status == YUUKA_OK) status = yuuka_plan_add(plan, &op);
    if (status == YUUKA_OK) status = yuuka_plan_execute(plan, ctx.stream, 0, 0, 1, ctx.event);
    if (status == YUUKA_OK) status = yuuka_event_wait(ctx.event);
    yuuka_plan_destroy(plan);
    if (status != YUUKA_OK) {
        std::fprintf(stderr, "F16 tiled MoE plan failed: %s\n", yuuka_last_error());
        free_tiled_buffers(tb);
        return 1;
    }
    act.resize(size_t(padded_rows) * ffn);
    out.resize(size_t(rows) * used * hidden);
    CHECK_STATUS(yuuka_memcpy_d2h(act.data(), tb.act, act.size() * 2));
    CHECK_STATUS(yuuka_memcpy_d2h(out.data(), b.out, out.size() * 4));
    if (padded_offsets != nullptr) *padded_offsets = p_offsets;
    if (padded_rows_out != nullptr) *padded_rows_out = p_rows;
    free_tiled_buffers(tb);
    return 0;
}

// check_invariance runs one bucket shape and dtype pair on both routes and
// requires byte-identical results.
int check_invariance(context & ctx, const char * label, const std::vector<int> & counts,
                     int used, int hidden, int ffn, uint32_t gate_dtype,
                     uint32_t down_dtype) {
    const int experts = int(counts.size());
    const routing r = build_routing(counts, used);
    const int rows = r.rows;
    const int slots = rows * used;

    std::mt19937 rng(0x9e37u + uint32_t(rows) * 31u + uint32_t(gate_dtype) * 7u +
                     uint32_t(hidden) * 13u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    const uint64_t gate_row = (uint64_t(hidden) / block_values(gate_dtype)) *
                              block_bytes(gate_dtype);
    const uint64_t down_row = (uint64_t(ffn) / block_values(down_dtype)) *
                              block_bytes(down_dtype);
    std::vector<uint8_t> gate_packed(size_t(experts) * ffn * gate_row);
    std::vector<uint8_t> up_packed(gate_packed.size());
    std::vector<uint8_t> down_packed(size_t(experts) * hidden * down_row);
    if (is_iq_dtype(gate_dtype)) {
        fill_packed_iq(gate_packed, gate_dtype, hidden, experts * ffn, 11);
    } else {
        fill_packed_kquant(gate_packed, gate_dtype, rng);
    }
    if (is_iq_dtype(gate_dtype)) {
        fill_packed_iq(up_packed, gate_dtype, hidden, experts * ffn, 37);
    } else {
        fill_packed_kquant(up_packed, gate_dtype, rng);
    }
    if (is_iq_dtype(down_dtype)) {
        fill_packed_iq(down_packed, down_dtype, ffn, experts * hidden, 53);
    } else {
        fill_packed_kquant(down_packed, down_dtype, rng);
    }

    std::vector<uint16_t> norm(size_t(rows) * hidden);
    for (size_t i = 0; i < norm.size(); ++i) norm[i] = float_to_half(dist(rng));

    buffers b;
    if (!alloc_buffers(ctx, b, rows, used, hidden, ffn, norm, gate_packed,
                       up_packed, down_packed, r)) {
        free_buffers(b);
        std::fprintf(stderr, "tile invariance: allocation failed\n");
        return 1;
    }

    std::vector<uint16_t> ref_act;
    std::vector<float> ref_out;
    std::vector<uint16_t> new_act;
    std::vector<float> new_out;
    int rc = run_route(ctx, b, hidden, ffn, rows, experts, used, gate_dtype, down_dtype,
                       YUUKA_OP_FLAG_MOE_F16_REFERENCE, YUUKA_OP_FLAG_MOE_F16_REFERENCE,
                       ref_act, ref_out, nullptr);
    if (rc == 0) {
        rc = run_route(ctx, b, hidden, ffn, rows, experts, used, gate_dtype, down_dtype,
                       0, 0, new_act, new_out, nullptr);
    }
    if (rc != 0) {
        free_buffers(b);
        return rc;
    }

    // Only assigned slots are written: a bucket count sum that does not fill
    // the rounded row count leaves trailing (row, slot) entries untouched.
    int assignments = 0;
    for (int count : counts) assignments += count;
    std::vector<uint8_t> written(size_t(slots), 0);
    for (int j = 0; j < assignments; ++j) {
        written[size_t(r.assign_rows[size_t(j)]) * used +
                size_t(r.assign_slots[size_t(j)])] = 1;
    }
    const bool act_equal = std::equal(ref_act.begin(), ref_act.begin() + size_t(assignments) * ffn,
                                      new_act.begin());
    bool out_equal = ref_out.size() == new_out.size();
    for (int slot = 0; slot < slots && out_equal; ++slot) {
        if (!written[size_t(slot)]) continue;
        const size_t base = size_t(slot) * hidden;
        out_equal = std::memcmp(ref_out.data() + base, new_out.data() + base,
                                size_t(hidden) * sizeof(float)) == 0;
    }

    // The F16 down output must be the round-to-nearest image of the FP32 rows.
    std::vector<uint16_t> ref_f16;
    std::vector<uint16_t> new_f16;
    std::vector<float> unused_out;
    std::vector<uint16_t> unused_act;
    rc = run_route(ctx, b, hidden, ffn, rows, experts, used, gate_dtype, down_dtype,
                   YUUKA_OP_FLAG_MOE_F16_REFERENCE,
                   YUUKA_OP_FLAG_MOE_F16_REFERENCE | YUUKA_OP_FLAG_MOE_OUT_F16,
                   unused_act, unused_out, &ref_f16);
    if (rc == 0) {
        rc = run_route(ctx, b, hidden, ffn, rows, experts, used, gate_dtype, down_dtype,
                       0, YUUKA_OP_FLAG_MOE_OUT_F16, unused_act, unused_out, &new_f16);
    }
    if (rc != 0) {
        free_buffers(b);
        return rc;
    }

    // The production tiled route consumes 16-row-padded buckets and the
    // occupied (expert, token-tile) descriptors. Every assigned row must be
    // byte-identical to the unpadded LDS reference route.
    std::vector<uint16_t> tiled_act;
    std::vector<float> tiled_out;
    std::vector<int32_t> padded_offsets;
    std::vector<int32_t> padded_rows_values;
    if (rc == 0) {
        rc = run_tiled_route(ctx, b, r, rows, experts, used, hidden, ffn,
                             gate_dtype, down_dtype, tiled_act, tiled_out,
                             &padded_offsets, &padded_rows_values);
    }
    if (rc != 0) {
        free_buffers(b);
        return rc;
    }
    bool tiled_act_equal = true;
    for (int e = 0; e < experts && tiled_act_equal; ++e) {
        const int count = r.counts[size_t(e)];
        for (int j = 0; j < count && tiled_act_equal; ++j) {
            const int32_t row = padded_rows_values[size_t(padded_offsets[size_t(e)] + j)];
            if (row < 0) {
                tiled_act_equal = false;
                break;
            }
            const uint16_t * ref = ref_act.data() +
                size_t(r.offsets[size_t(e)] + j) * ffn;
            const uint16_t * got = tiled_act.data() +
                size_t(padded_offsets[size_t(e)] + j) * ffn;
            tiled_act_equal = std::memcmp(ref, got, size_t(ffn) * sizeof(uint16_t)) == 0;
        }
    }
    bool tiled_out_equal = ref_out.size() == tiled_out.size();
    for (int slot = 0; slot < slots && tiled_out_equal; ++slot) {
        if (!written[size_t(slot)]) continue;
        const size_t base = size_t(slot) * hidden;
        tiled_out_equal = std::memcmp(ref_out.data() + base, tiled_out.data() + base,
                                      size_t(hidden) * sizeof(float)) == 0;
    }
    std::vector<uint16_t> wide_act;
    std::vector<float> wide_out;
    std::vector<int32_t> wide_offsets;
    std::vector<int32_t> wide_rows_values;
    int wide_rc = run_tiled_route(ctx, b, r, rows, experts, used, hidden, ffn,
                                  gate_dtype, down_dtype, wide_act, wide_out,
                                  &wide_offsets, &wide_rows_values,
                                  YUUKA_OP_FLAG_MOE_F16_WIDE);
    bool wide_act_equal = wide_rc == 0;
    for (int e = 0; e < experts && wide_act_equal; ++e) {
        const int count = r.counts[size_t(e)];
        for (int j = 0; j < count && wide_act_equal; ++j) {
            const int32_t row = wide_rows_values[size_t(wide_offsets[size_t(e)] + j)];
            if (row < 0) {
                wide_act_equal = false;
                break;
            }
            const uint16_t * ref = ref_act.data() +
                size_t(r.offsets[size_t(e)] + j) * ffn;
            const uint16_t * got = wide_act.data() +
                size_t(wide_offsets[size_t(e)] + j) * ffn;
            wide_act_equal = std::memcmp(ref, got, size_t(ffn) * sizeof(uint16_t)) == 0;
        }
    }
    free_buffers(b);
    bool wide_out_equal = wide_rc == 0 && ref_out.size() == wide_out.size();
    for (int slot = 0; slot < slots && wide_out_equal; ++slot) {
        if (!written[size_t(slot)]) continue;
        const size_t base = size_t(slot) * hidden;
        wide_out_equal = std::memcmp(ref_out.data() + base, wide_out.data() + base,
                                     size_t(hidden) * sizeof(float)) == 0;
    }
    bool f16_matches = ref_f16.size() == new_f16.size();

    for (size_t i = 0; i < ref_f16.size() && f16_matches; ++i) {
        const int slot = int(i / hidden);
        if (!written[size_t(slot)]) continue;
        if (new_f16[i] != ref_f16[i] ||
            ref_f16[i] != float_to_half(ref_out[i])) {
            f16_matches = false;
            std::fprintf(stderr,
                         "f16 down row %zu: %04x/%04x vs round= %04x value=%.9g\n", i,
                         unsigned(new_f16[i]), unsigned(ref_f16[i]),
                         unsigned(float_to_half(ref_out[i])), ref_out[i]);
        }
    }

    std::printf("tile invariance %-28s rows=%4d slots=%4d gate=%u down=%u "
                "act_bitwise=%d out_bitwise=%d f16_rounding=%d tiled_bitwise=%d "
                "wide_bitwise=%d\n",
                label, rows, slots, gate_dtype, down_dtype, int(act_equal),
                int(out_equal), int(f16_matches), int(tiled_act_equal && tiled_out_equal),
                int(wide_act_equal && wide_out_equal));
    CHECK(act_equal);
    CHECK(out_equal);
    CHECK(f16_matches);
    CHECK(tiled_act_equal);
    CHECK(tiled_out_equal);
    CHECK(wide_act_equal);
    CHECK(wide_out_equal);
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

    // The bucket-size sweep of the plan: empty buckets, the 16-row subtile
    // tail, the 128-assignment tile boundary, and a bucket that spans five
    // tiles.
    const std::vector<int> sweep = {1, 7, 9, 16, 17, 33, 48, 95, 96,
                                    127, 128, 129, 512, 0, 0, 3};
    if (status == 0) {
        status = check_invariance(ctx, "bucket sweep", sweep, 2, 512, 256,
                                  YUUKA_DTYPE_Q4_K, YUUKA_DTYPE_Q5_K);
    }
    if (status == 0) {
        status = check_invariance(ctx, "bucket sweep q8_0", sweep, 2, 512, 256,
                                  YUUKA_DTYPE_Q8_0, YUUKA_DTYPE_Q8_0);
    }
    if (status == 0) {
        status = check_invariance(ctx, "bucket sweep q6_k", sweep, 2, 512, 256,
                                  YUUKA_DTYPE_Q6_K, YUUKA_DTYPE_Q6_K);
    }
    if (status == 0) {
        status = check_invariance(ctx, "bucket sweep q5_k", sweep, 2, 512, 256,
                                  YUUKA_DTYPE_Q5_K, YUUKA_DTYPE_Q5_K);
    }

    // One hot bucket that owns every assignment and a set of empty experts.
    if (status == 0) {
        status = check_invariance(ctx, "hot bucket", {512, 0, 0, 0, 0, 0, 0, 0}, 2,
                                  512, 256, YUUKA_DTYPE_Q4_K, YUUKA_DTYPE_Q5_K);
    }
    // A single assignment per expert, so every bucket is one 16-row subtile
    // with fifteen dead rows.
    if (status == 0) {
        status = check_invariance(ctx, "one row per expert",
                                  {1, 1, 1, 1, 1, 1, 1, 1}, 1, 512, 256,
                                  YUUKA_DTYPE_Q4_K, YUUKA_DTYPE_Q4_K);
    }
    // The qwen4exp expert shape at a full 128-assignment tile and at 129.
    if (status == 0) {
        status = check_invariance(ctx, "qwen4 shape tile 128",
                                  {128, 128, 0, 0, 0, 0, 0, 0}, 8, 2048, 512,
                                  YUUKA_DTYPE_Q4_K, YUUKA_DTYPE_Q5_K);
    }
    if (status == 0) {
        status = check_invariance(ctx, "qwen4 shape tile 129",
                                  {129, 127, 0, 0, 0, 0, 0, 0}, 8, 2048, 512,
                                  YUUKA_DTYPE_Q4_K, YUUKA_DTYPE_Q5_K);
    }
    // Every IQ codebook the route instantiates must be bit-identical between
    // the register-resident route and the LDS reference route.
    const struct {
        uint32_t gate;
        uint32_t down;
    } iq_tile_cases[] = {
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
    for (const auto & c : iq_tile_cases) {
        if (status == 0) {
            status = check_invariance(ctx, "iq codebook sweep", {17, 129, 7}, 2,
                                      512, 256, c.gate, c.down);
        }
    }

    teardown(ctx);
    if (status == 0) {
        std::printf("F16 MoE tile invariance: all cases pass\n");
    }
    return status;
}
