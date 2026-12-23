#include "yuuka_hip.h"
#include "test_harness.h"

#include <algorithm>
#include "operator_fixture.h"

#include <limits>
#include <utility>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

void topk(const std::vector<float> & logits, int used, std::vector<int> & ids,
          std::vector<float> & weights) {
    ids.assign(used, 0);
    weights.assign(used, 0.0f);
    for (int slot = 0; slot < used; ++slot) {
        int best = -1;
        for (int e = 0; e < int(logits.size()); ++e) {
            bool taken = false;
            for (int prior = 0; prior < slot; ++prior) {
                if (ids[prior] == e) taken = true;
            }
            if (!taken && (best < 0 || logits[e] > logits[best])) best = e;
        }
        ids[slot] = best;
    }
    const float max = logits[ids[0]];
    float total = 0;
    for (int slot = 0; slot < used; ++slot) {
        weights[slot] = std::exp(logits[ids[slot]] - max);
        total += weights[slot];
    }
    for (float & weight : weights) weight /= total;
}

float silu(float x) { return x / (1.0f + std::exp(-x)); }

// selected_route_case compares the one-wave selected router against the binned
// router on a 256-expert row. The logits include tied winners that span lanes,
// the lowest and highest expert ids, and negative values, so both the
// descending tie-break and the normalization reduction are exercised.
int selected_route_case(context & ctx) {
    const int experts = 256, used = 8;
    std::vector<float> logits(experts);
    for (int e = 0; e < experts; ++e) {
        logits[e] = -1.0f - 0.001f * float(e);
    }
    logits[100] = 3.0f;
    logits[0] = 2.0f;
    logits[255] = 2.0f;
    logits[32] = 1.5f;
    logits[64] = 1.5f;
    logits[128] = 1.0f;
    logits[200] = 0.5f;
    logits[33] = 0.25f;
    std::vector<int> want_ids;
    std::vector<float> want_weights;
    topk(logits, used, want_ids, want_weights);

    yuuka_buffer * logits_buf = upload(ctx, logits.data(), logits.size() * 4);
    yuuka_buffer * ids_binned = upload(ctx, nullptr, used * 4);
    yuuka_buffer * weights_binned = upload(ctx, nullptr, used * 4);
    yuuka_buffer * ids_selected = upload(ctx, nullptr, used * 4);
    yuuka_buffer * weights_selected = upload(ctx, nullptr, used * 4);
    yuuka_buffer * counts = upload(ctx, nullptr, experts * 4);
    yuuka_buffer * assign_rows = upload(ctx, nullptr, experts * used * 4);
    yuuka_buffer * assign_slots = upload(ctx, nullptr, experts * used * 4);
    yuuka_buffer * assign_weights = upload(ctx, nullptr, experts * used * 4);
    CHECK(logits_buf && ids_binned && weights_binned && ids_selected &&
          weights_selected && counts && assign_rows && assign_slots && assign_weights);

    yuuka_plan * plan = nullptr;
    CHECK_STATUS(yuuka_plan_create(ctx.device, &plan));
    yuuka_op op{};
    op.code = YUUKA_OP_MOE_ROUTE;
    op.buf[0] = logits_buf;
    op.buf[1] = ids_binned;
    op.buf[2] = weights_binned;
    op.buf[3] = counts;
    op.buf[4] = assign_rows;
    op.buf[5] = assign_slots;
    op.buf[6] = assign_weights;
    op.n[0] = 1;
    op.n[1] = experts;
    op.n[2] = used;
    CHECK_STATUS(yuuka_plan_add(plan, &op));

    op = yuuka_op{};
    op.code = YUUKA_OP_MOE_ROUTE;
    op.route = YUUKA_ROUTE_MOE_ROUTE_SELECTED;
    op.buf[0] = logits_buf;
    op.buf[1] = ids_selected;
    op.buf[2] = weights_selected;
    op.n[0] = 1;
    op.n[1] = experts;
    op.n[2] = used;
    CHECK_STATUS(yuuka_plan_add(plan, &op));

    std::vector<int32_t> binned_ids(used), selected_ids(used), replay_ids(used);
    std::vector<float> binned_weights(used), selected_weights(used), replay_weights(used);
    for (int pass = 0; pass < 2; ++pass) {
        CHECK_STATUS(yuuka_plan_execute(plan, ctx.stream, 0, 0, 1, ctx.event));
        CHECK_STATUS(yuuka_event_wait(ctx.event));
        CHECK_STATUS(yuuka_memcpy_d2h(binned_ids.data(), ids_binned, used * 4));
        CHECK_STATUS(yuuka_memcpy_d2h(binned_weights.data(), weights_binned, used * 4));
        CHECK_STATUS(yuuka_memcpy_d2h(selected_ids.data(), ids_selected, used * 4));
        CHECK_STATUS(yuuka_memcpy_d2h(selected_weights.data(), weights_selected,
                                      used * 4));
        for (int slot = 0; slot < used; ++slot) {
            CHECK(binned_ids[slot] == want_ids[slot]);
            CHECK(selected_ids[slot] == want_ids[slot]);
            CHECK(std::fabs(binned_weights[slot] - want_weights[slot]) < 1e-6f);
            CHECK(std::memcmp(&selected_weights[slot], &binned_weights[slot],
                              sizeof(float)) == 0);
        }
        if (pass == 0) {
            replay_ids = binned_ids;
            replay_weights = binned_weights;
        } else {
            CHECK(std::memcmp(binned_ids.data(), replay_ids.data(), used * 4) == 0);
            CHECK(std::memcmp(binned_weights.data(), replay_weights.data(),
                              used * 4) == 0);
            CHECK(std::memcmp(selected_ids.data(), replay_ids.data(), used * 4) == 0);
            CHECK(std::memcmp(selected_weights.data(), replay_weights.data(),
                              used * 4) == 0);
        }
    }
    std::printf("selected route: ids match, weights bitwise, replay deterministic\n");

    for (yuuka_buffer * buffer : {logits_buf, ids_binned, weights_binned, ids_selected,
                                  weights_selected, counts, assign_rows, assign_slots,
                                  assign_weights}) {
        yuuka_buffer_free(buffer);
    }
    yuuka_plan_destroy(plan);
    return 0;
}

// multi_row_selected_route_case checks the multi-row selected router used by
// the small speculative-verify blocks: every row's ids and normalized weights
// match the host top-k while the binned route is not submitted.
int multi_row_selected_route_case(context & ctx) {
    const int rows = 4, experts = 256, used = 8;
    std::vector<float> logits(rows * experts);
    std::vector<std::vector<int>> want_ids(rows);
    std::vector<std::vector<float>> want_weights(rows);
    for (int row = 0; row < rows; ++row) {
        std::vector<float> row_logits(experts);
        for (int e = 0; e < experts; ++e) {
            row_logits[e] = -1.0f - 0.001f * float(e) + 0.02f * float(row);
        }
        row_logits[(37 * row + 11) % experts] = 3.0f + 0.25f * float(row);
        row_logits[(97 * row + 5) % experts] = 2.0f + 0.125f * float(row);
        row_logits[(201 * row + 17) % experts] = 1.5f;
        std::copy(row_logits.begin(), row_logits.end(),
                  logits.begin() + size_t(row) * experts);
        topk(row_logits, used, want_ids[row], want_weights[row]);
    }
    yuuka_buffer * logits_buf = upload(ctx, logits.data(), logits.size() * 4);
    yuuka_buffer * ids_buf = upload(ctx, nullptr, rows * used * 4);
    yuuka_buffer * weights_buf = upload(ctx, nullptr, rows * used * 4);
    CHECK(logits_buf && ids_buf && weights_buf);
    yuuka_plan * plan = nullptr;
    CHECK_STATUS(yuuka_plan_create(ctx.device, &plan));
    yuuka_op op{};
    op.code = YUUKA_OP_MOE_ROUTE;
    op.route = YUUKA_ROUTE_MOE_ROUTE_SELECTED;
    op.buf[0] = logits_buf;
    op.buf[1] = ids_buf;
    op.buf[2] = weights_buf;
    op.n[0] = rows;
    op.n[1] = experts;
    op.n[2] = used;
    CHECK_STATUS(yuuka_plan_add(plan, &op));
    CHECK_STATUS(yuuka_plan_execute(plan, ctx.stream, 0, 0, 1, ctx.event));
    CHECK_STATUS(yuuka_event_wait(ctx.event));
    std::vector<int32_t> got_ids(rows * used);
    std::vector<float> got_weights(rows * used);
    CHECK_STATUS(yuuka_memcpy_d2h(got_ids.data(), ids_buf, got_ids.size() * 4));
    CHECK_STATUS(yuuka_memcpy_d2h(got_weights.data(), weights_buf, got_weights.size() * 4));
    for (int row = 0; row < rows; ++row) {
        for (int slot = 0; slot < used; ++slot) {
            CHECK(got_ids[row * used + slot] == want_ids[row][slot]);
            CHECK(std::fabs(got_weights[row * used + slot] -
                            want_weights[row][slot]) < 1e-5f);
        }
    }
    std::printf("multi-row selected route: rows=%d ids and weights match host\n", rows);
    yuuka_plan_destroy(plan);
    yuuka_buffer_free(weights_buf);
    yuuka_buffer_free(ids_buf);
    yuuka_buffer_free(logits_buf);
    return 0;
}

// grouped_one_row_case keeps the binned route and the grouped expert kernels on
// a one-row prefill tail, where the assignment bins are live.
int grouped_one_row_case(context & ctx) {
    const int experts = 4, used = 2, hidden = 16, ffn = 8;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> norm(hidden), logits(experts);
    std::vector<float> gate(experts * ffn * hidden), up(experts * ffn * hidden);
    std::vector<float> down(experts * hidden * ffn);
    for (float & v : norm) v = dist(rng);
    for (float & v : logits) v = dist(rng);
    for (float & v : gate) v = dist(rng);
    for (float & v : up) v = dist(rng);
    for (float & v : down) v = dist(rng);
    std::vector<int> ids;
    std::vector<float> weights;
    topk(logits, used, ids, weights);
    std::vector<float> want(hidden, 0.0f);
    for (int slot = 0; slot < used; ++slot) {
        const int e = ids[slot];
        std::vector<float> act(ffn);
        for (int j = 0; j < ffn; ++j) {
            float g = 0, u = 0;
            for (int i = 0; i < hidden; ++i) {
                g += norm[i] * gate[(e * ffn + j) * hidden + i];
                u += norm[i] * up[(e * ffn + j) * hidden + i];
            }
            act[j] = silu(g) * u;
        }
        for (int r = 0; r < hidden; ++r) {
            float value = 0;
            for (int j = 0; j < ffn; ++j) {
                value += act[j] * down[(e * hidden + r) * ffn + j];
            }
            want[r] += weights[slot] * value;
        }
    }

    yuuka_buffer * norm_buf = upload(ctx, norm.data(), norm.size() * 4);
    yuuka_buffer * logits_buf = upload(ctx, logits.data(), logits.size() * 4);
    yuuka_buffer * gate_buf = upload(ctx, gate.data(), gate.size() * 4);
    yuuka_buffer * up_buf = upload(ctx, up.data(), up.size() * 4);
    yuuka_buffer * down_buf = upload(ctx, down.data(), down.size() * 4);
    yuuka_buffer * ids_buf = upload(ctx, nullptr, used * 4);
    yuuka_buffer * weights_buf = upload(ctx, nullptr, used * 4);
    yuuka_buffer * counts = upload(ctx, nullptr, experts * 4);
    yuuka_buffer * assign_rows = upload(ctx, nullptr, experts * used * 4);
    yuuka_buffer * assign_slots = upload(ctx, nullptr, experts * used * 4);
    yuuka_buffer * assign_weights = upload(ctx, nullptr, experts * used * 4);
    yuuka_buffer * gate_out = upload(ctx, nullptr, used * ffn * 4);
    yuuka_buffer * up_out = upload(ctx, nullptr, used * ffn * 4);
    yuuka_buffer * act_out = upload(ctx, nullptr, used * ffn * 4);
    yuuka_buffer * expert_out = upload(ctx, nullptr, used * hidden * 4);
    yuuka_buffer * x_buf = upload(ctx, nullptr, hidden * 4);
    CHECK(norm_buf && logits_buf && gate_buf && up_buf && down_buf && ids_buf &&
          weights_buf && counts && assign_rows && assign_slots && assign_weights &&
          gate_out && up_out && act_out && expert_out && x_buf);

    yuuka_plan * plan = nullptr;
    CHECK_STATUS(yuuka_plan_create(ctx.device, &plan));
    yuuka_op op{};
    op.code = YUUKA_OP_MOE_ROUTE;
    op.buf[0] = logits_buf;
    op.buf[1] = ids_buf;
    op.buf[2] = weights_buf;
    op.buf[3] = counts;
    op.buf[4] = assign_rows;
    op.buf[5] = assign_slots;
    op.buf[6] = assign_weights;
    op.n[0] = 1;
    op.n[1] = experts;
    op.n[2] = used;
    CHECK_STATUS(yuuka_plan_add(plan, &op));

    op = yuuka_op{};
    op.code = YUUKA_OP_MOE_GATE_UP;
    op.buf[0] = norm_buf;
    op.buf[1] = gate_buf;
    op.buf[2] = up_buf;
    op.buf[3] = counts;
    op.buf[4] = assign_rows;
    op.buf[5] = assign_slots;
    op.buf[6] = gate_out;
    op.buf[7] = up_out;
    op.n[0] = hidden;
    op.n[1] = ffn;
    op.n[2] = 1;
    op.n[3] = experts;
    op.n[4] = used;
    op.u[0] = YUUKA_DTYPE_F32;
    CHECK_STATUS(yuuka_plan_add(plan, &op));

    op = yuuka_op{};
    op.code = YUUKA_OP_SILU_MUL;
    op.buf[0] = gate_out;
    op.buf[1] = up_out;
    op.buf[2] = act_out;
    op.n[0] = used * ffn;
    CHECK_STATUS(yuuka_plan_add(plan, &op));

    op = yuuka_op{};
    op.code = YUUKA_OP_MOE_DOWN;
    op.buf[0] = act_out;
    op.buf[1] = down_buf;
    op.buf[2] = counts;
    op.buf[3] = assign_rows;
    op.buf[4] = assign_slots;
    op.buf[5] = expert_out;
    op.n[0] = ffn;
    op.n[1] = hidden;
    op.n[2] = 1;
    op.n[3] = experts;
    op.n[4] = used;
    op.u[0] = YUUKA_DTYPE_F32;
    CHECK_STATUS(yuuka_plan_add(plan, &op));

    op = yuuka_op{};
    op.code = YUUKA_OP_MOE_REDUCE_ADD;
    op.buf[0] = x_buf;
    op.buf[1] = expert_out;
    op.buf[2] = weights_buf;
    op.n[0] = hidden;
    op.n[1] = 1;
    op.n[2] = used;
    CHECK_STATUS(yuuka_plan_add(plan, &op));

    std::vector<float> zero(hidden, 0.0f);
    CHECK_STATUS(yuuka_memcpy_h2d(x_buf, zero.data(), zero.size() * 4));
    CHECK_STATUS(yuuka_plan_execute(plan, ctx.stream, 0, 0, 1, ctx.event));
    CHECK_STATUS(yuuka_event_wait(ctx.event));
    std::vector<float> got(hidden);
    CHECK_STATUS(yuuka_memcpy_d2h(got.data(), x_buf, got.size() * 4));
    float max_diff = 0;
    for (int i = 0; i < hidden; ++i) {
        max_diff = std::fmax(max_diff, std::fabs(got[i] - want[i]));
    }
    std::printf("grouped one-row bins: max abs diff %.6g\n", max_diff);
    CHECK(max_diff < 2e-4f);

    for (yuuka_buffer * buffer : {norm_buf, logits_buf, gate_buf, up_buf, down_buf,
                                  ids_buf, weights_buf, counts, assign_rows, assign_slots,
                                  assign_weights, gate_out, up_out, act_out, expert_out,
                                  x_buf}) {
        yuuka_buffer_free(buffer);
    }
    yuuka_plan_destroy(plan);
    return 0;
}

// reduce_specialization_case runs the 2048-column one-row reduction and the
// generic block reduction over the same per-column data. The generic form needs
// a different width to be selected, so its extra final column is ignored; the
// first 2048 residual values must match bitwise.
int reduce_specialization_case(context & ctx) {
    const int used = 8, hidden = 2048;
    std::vector<float> weights(used);
    std::vector<float> x_new(hidden), x_old(hidden + 1);
    std::vector<float> out_new(used * hidden), out_old(used * (hidden + 1));
    for (int slot = 0; slot < used; ++slot) {
        weights[slot] = 0.05f + 0.125f * float(slot + 1);
    }
    for (int i = 0; i < hidden + 1; ++i) {
        x_old[i] = 0.25f + 0.001f * float(i);
        if (i < hidden) x_new[i] = x_old[i];
    }
    for (int slot = 0; slot < used; ++slot) {
        for (int i = 0; i < hidden + 1; ++i) {
            const float value = 0.5f * std::sin(float(slot * 37 + i)) +
                                0.001f * float(i) - 0.125f * float(slot);
            out_old[slot * (hidden + 1) + i] = value;
            if (i < hidden) out_new[slot * hidden + i] = value;
        }
    }
    yuuka_buffer * x_new_buf = upload(ctx, x_new.data(), x_new.size() * 4);
    yuuka_buffer * x_old_buf = upload(ctx, x_old.data(), x_old.size() * 4);
    yuuka_buffer * out_new_buf = upload(ctx, out_new.data(), out_new.size() * 4);
    yuuka_buffer * out_old_buf = upload(ctx, out_old.data(), out_old.size() * 4);
    yuuka_buffer * weights_buf = upload(ctx, weights.data(), weights.size() * 4);
    CHECK(x_new_buf && x_old_buf && out_new_buf && out_old_buf && weights_buf);

    yuuka_plan * plan = nullptr;
    CHECK_STATUS(yuuka_plan_create(ctx.device, &plan));
    yuuka_op op{};
    op.code = YUUKA_OP_MOE_REDUCE_ADD;
    op.buf[0] = x_new_buf;
    op.buf[1] = out_new_buf;
    op.buf[2] = weights_buf;
    op.n[0] = hidden;
    op.n[1] = 1;
    op.n[2] = used;
    CHECK_STATUS(yuuka_plan_add(plan, &op));

    op = yuuka_op{};
    op.code = YUUKA_OP_MOE_REDUCE_ADD;
    op.buf[0] = x_old_buf;
    op.buf[1] = out_old_buf;
    op.buf[2] = weights_buf;
    op.n[0] = hidden + 1;
    op.n[1] = 1;
    op.n[2] = used;
    CHECK_STATUS(yuuka_plan_add(plan, &op));

    CHECK_STATUS(yuuka_plan_execute(plan, ctx.stream, 0, 0, 1, ctx.event));
    CHECK_STATUS(yuuka_event_wait(ctx.event));
    std::vector<float> got_new(hidden), got_old(hidden + 1);
    CHECK_STATUS(yuuka_memcpy_d2h(got_new.data(), x_new_buf, got_new.size() * 4));
    CHECK_STATUS(yuuka_memcpy_d2h(got_old.data(), x_old_buf, got_old.size() * 4));
    CHECK(std::memcmp(got_new.data(), got_old.data(), hidden * sizeof(float)) == 0);
    std::printf("reduce specialization: first %d columns bitwise equal\n", hidden);

    for (yuuka_buffer * buffer : {x_new_buf, x_old_buf, out_new_buf, out_old_buf,
                                  weights_buf}) {
        yuuka_buffer_free(buffer);
    }
    yuuka_plan_destroy(plan);
    return 0;
}

} // namespace

int test_legacy_moe() {
    context ctx;
    if (setup(ctx) != 0) {
        std::fprintf(stderr, "SKIP: no HIP device\n");
        return 77;
    }
    const int rows = 3, experts = 4, used = 2, hidden = 16, ffn = 8;
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> norm(rows * hidden), logits(rows * experts);
    std::vector<float> gate(experts * ffn * hidden), up(experts * ffn * hidden);
    std::vector<float> down(experts * hidden * ffn);
    for (float & v : norm) v = dist(rng);
    for (float & v : logits) v = dist(rng);
    for (float & v : gate) v = dist(rng);
    for (float & v : up) v = dist(rng);
    for (float & v : down) v = dist(rng);

    std::vector<float> want(rows * hidden, 0.0f);
    for (int row = 0; row < rows; ++row) {
        std::vector<float> row_logits(logits.begin() + row * experts,
                                      logits.begin() + (row + 1) * experts);
        std::vector<int> ids;
        std::vector<float> weights;
        topk(row_logits, used, ids, weights);
        for (int slot = 0; slot < used; ++slot) {
            const int e = ids[slot];
            for (int r = 0; r < hidden; ++r) {
                std::vector<float> act(ffn);
                for (int j = 0; j < ffn; ++j) {
                    float g = 0, u = 0;
                    for (int i = 0; i < hidden; ++i) {
                        const float x = norm[row * hidden + i];
                        g += x * gate[(e * ffn + j) * hidden + i];
                        u += x * up[(e * ffn + j) * hidden + i];
                    }
                    act[j] = silu(g) * u;
                }
                float value = 0;
                for (int j = 0; j < ffn; ++j) {
                    value += act[j] * down[(e * hidden + r) * ffn + j];
                }
                want[row * hidden + r] += weights[slot] * value;
            }
        }
    }

    yuuka_buffer * norm_buf = upload(ctx, norm.data(), norm.size() * 4);
    yuuka_buffer * logits_buf = upload(ctx, logits.data(), logits.size() * 4);
    yuuka_buffer * gate_buf = upload(ctx, gate.data(), gate.size() * 4);
    yuuka_buffer * up_buf = upload(ctx, up.data(), up.size() * 4);
    yuuka_buffer * down_buf = upload(ctx, down.data(), down.size() * 4);
    yuuka_buffer * ids_buf = upload(ctx, nullptr, rows * used * 4);
    yuuka_buffer * weights_buf = upload(ctx, nullptr, rows * used * 4);
    yuuka_buffer * counts_buf = upload(ctx, nullptr, experts * 4);
    yuuka_buffer * assign_rows = upload(ctx, nullptr, experts * rows * used * 4);
    yuuka_buffer * assign_slots = upload(ctx, nullptr, experts * rows * used * 4);
    yuuka_buffer * assign_weights = upload(ctx, nullptr, experts * rows * used * 4);
    yuuka_buffer * gate_out = upload(ctx, nullptr, rows * used * ffn * 4);
    yuuka_buffer * up_out = upload(ctx, nullptr, rows * used * ffn * 4);
    yuuka_buffer * act_out = upload(ctx, nullptr, rows * used * ffn * 4);
    yuuka_buffer * expert_out = upload(ctx, nullptr, rows * used * hidden * 4);
    yuuka_buffer * x_buf = upload(ctx, nullptr, rows * hidden * 4);
    CHECK(norm_buf && logits_buf && gate_buf && up_buf && down_buf && ids_buf &&
          weights_buf && counts_buf && assign_rows && assign_slots && assign_weights &&
          gate_out && up_out && act_out && expert_out && x_buf);

    yuuka_plan * plan = nullptr;
    CHECK_STATUS(yuuka_plan_create(ctx.device, &plan));
    yuuka_op op{};
    op.code = YUUKA_OP_MOE_ROUTE;
    op.buf[0] = logits_buf;
    op.buf[1] = ids_buf;
    op.buf[2] = weights_buf;
    op.buf[3] = counts_buf;
    op.buf[4] = assign_rows;
    op.buf[5] = assign_slots;
    op.buf[6] = assign_weights;
    op.n[0] = rows;
    op.n[1] = experts;
    op.n[2] = used;
    CHECK_STATUS(yuuka_plan_add(plan, &op));

    op = yuuka_op{};
    op.code = YUUKA_OP_MOE_GATE_UP;
    op.buf[0] = norm_buf;
    op.buf[1] = gate_buf;
    op.buf[2] = up_buf;
    op.buf[3] = counts_buf;
    op.buf[4] = assign_rows;
    op.buf[5] = assign_slots;
    op.buf[6] = gate_out;
    op.buf[7] = up_out;
    op.n[0] = hidden;
    op.n[1] = ffn;
    op.n[2] = rows;
    op.n[3] = experts;
    op.n[4] = used;
    op.u[0] = YUUKA_DTYPE_F32;
    CHECK_STATUS(yuuka_plan_add(plan, &op));

    op = yuuka_op{};
    op.code = YUUKA_OP_SILU_MUL;
    op.buf[0] = gate_out;
    op.buf[1] = up_out;
    op.buf[2] = act_out;
    op.n[0] = rows * used * ffn;
    CHECK_STATUS(yuuka_plan_add(plan, &op));

    op = yuuka_op{};
    op.code = YUUKA_OP_MOE_DOWN;
    op.buf[0] = act_out;
    op.buf[1] = down_buf;
    op.buf[2] = counts_buf;
    op.buf[3] = assign_rows;
    op.buf[4] = assign_slots;
    op.buf[5] = expert_out;
    op.n[0] = ffn;
    op.n[1] = hidden;
    op.n[2] = rows;
    op.n[3] = experts;
    op.n[4] = used;
    op.u[0] = YUUKA_DTYPE_F32;
    CHECK_STATUS(yuuka_plan_add(plan, &op));

    op = yuuka_op{};
    op.code = YUUKA_OP_MOE_REDUCE_ADD;
    op.buf[0] = x_buf;
    op.buf[1] = expert_out;
    op.buf[2] = weights_buf;
    op.n[0] = hidden;
    op.n[1] = rows;
    op.n[2] = used;
    CHECK_STATUS(yuuka_plan_add(plan, &op));

    std::vector<float> zero(rows * hidden, 0.0f);
    CHECK_STATUS(yuuka_memcpy_h2d(x_buf, zero.data(), zero.size() * 4));
    CHECK_STATUS(yuuka_plan_execute(plan, ctx.stream, 0, 0, 1, ctx.event));
    CHECK_STATUS(yuuka_event_wait(ctx.event));

    std::vector<float> got(rows * hidden);
    CHECK_STATUS(yuuka_memcpy_d2h(got.data(), x_buf, got.size() * 4));

    float max_diff = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        max_diff = std::fmax(max_diff, std::fabs(got[i] - want[i]));
    }
    std::printf("moe grouped expert path: max abs diff %.6g\n", max_diff);
    CHECK(max_diff < 2e-4f);

    std::vector<int32_t> host_ids(rows * used);
    std::vector<float> host_weights(rows * used);
    CHECK_STATUS(yuuka_memcpy_d2h(host_ids.data(), ids_buf, host_ids.size() * 4));
    CHECK_STATUS(yuuka_memcpy_d2h(host_weights.data(), weights_buf, host_weights.size() * 4));
    for (int row = 0; row < rows; ++row) {
        std::vector<float> row_logits(logits.begin() + row * experts,
                                      logits.begin() + (row + 1) * experts);
        std::vector<int> want_ids;
        std::vector<float> want_weights;
        topk(row_logits, used, want_ids, want_weights);
        for (int slot = 0; slot < used; ++slot) {
            CHECK(host_ids[row * used + slot] == want_ids[slot]);
            CHECK(std::fabs(host_weights[row * used + slot] -
                            want_weights[slot]) < 1e-6f);
        }
    }

    if (selected_route_case(ctx) != 0 || multi_row_selected_route_case(ctx) != 0 ||
        grouped_one_row_case(ctx) != 0 ||
        reduce_specialization_case(ctx) != 0) {
        return 1;
    }

    for (yuuka_buffer * buffer : {norm_buf, logits_buf, gate_buf, up_buf, down_buf,
                                  ids_buf, weights_buf, counts_buf, assign_rows,
                                  assign_slots, assign_weights, gate_out, up_out,
                                  act_out, expert_out, x_buf}) {
        yuuka_buffer_free(buffer);
    }
    yuuka_plan_destroy(plan);
    teardown(ctx);
    return 0;
}

namespace {

std::vector<float> test_moe_epilogues(yuuka_test::Fixture & f, int rows, int hidden, bool unaligned = false) {
    using yuuka_test::check;
    using yuuka_test::compare;
    constexpr int used = 10;
    const int offset = unaligned ? 1 : 0;
    const auto with_offset = [offset](std::vector<float> values) {
        if (offset != 0) values.insert(values.begin(), 0.0f);
        return values;
    };
    std::vector<float> expert(rows * used * hidden), weights(rows * used);
    std::vector<float> norm(rows * hidden), shared(rows * hidden);
    std::vector<float> gate(hidden), expected(rows * hidden);
    std::vector<uint16_t> gate_bf16(hidden);
    for (int i = 0; i < hidden; ++i) {
        gate[i] = float(i % 61 - 30) / 512;
        uint32_t bits;
        std::memcpy(&bits, &gate[i], sizeof(bits));
        gate_bf16[i] = uint16_t(bits >> 16);
    }
    for (size_t i = 0; i < expert.size(); ++i) expert[i] = float(int(i % 53) - 26) / 128;
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = float(i % 11 + 1) / 64;
    for (size_t i = 0; i < norm.size(); ++i) {
        norm[i] = float(int((i * 11) % 71) - 35) / 256;
        shared[i] = float(int(i % 29) - 14) / 32;
    }
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < hidden; ++c) {
            for (int s = 0; s < used; ++s) {
                expected[r * hidden + c] += weights[r * used + s] *
                    expert[(r * used + s) * hidden + c];
            }
        }
    }

    auto * dest = f.upload(std::vector<float>(expected.size() + offset,
                                             std::numeric_limits<float>::quiet_NaN()));
    const auto download = [&] {
        auto values = f.download<float>(dest, expected.size() + offset);
        if (offset != 0) values.erase(values.begin());
        return values;
    };
    auto * reduce = f.plan();
    yuuka_op op{};
    op.code = YUUKA_OP_MOE_REDUCE_ADD;
    op.buf[0] = dest;
    op.buf[1] = f.upload(with_offset(expert));
    op.buf[2] = f.upload(weights);
    op.off[0] = op.off[1] = offset * sizeof(float);
    op.n[0] = hidden;
    op.n[1] = rows;
    op.n[2] = used;
    op.u[0] = 1;
    check(yuuka_plan_add(reduce, &op), "add MoE overwrite");
    f.execute(reduce);
    compare("MoE overwrite", download(), expected, 1e-6f);

    op = yuuka_op{};
    op.code = YUUKA_OP_MOE_SHARED_ADD;
    op.buf[0] = dest;
    op.buf[1] = f.upload(with_offset(shared));
    op.buf[2] = f.upload(gate_bf16);
    op.buf[3] = f.upload(norm);
    op.off[0] = op.off[1] = offset * sizeof(float);
    op.n[0] = hidden;
    op.n[1] = rows;
    op.u[0] = YUUKA_DTYPE_BF16;
    auto * add = f.plan();
    check(yuuka_plan_add(add, &op), "add BF16 shared gate");
    f.execute(add);
    for (int r = 0; r < rows; ++r) {
        double dot = 0.0;
        for (int c = 0; c < hidden; ++c) dot += double(norm[r * hidden + c]) * gate[c];
        const float scale = float(1.0 / (1.0 + std::exp(-dot)));
        for (int c = 0; c < hidden; ++c) {
            expected[r * hidden + c] += scale * shared[r * hidden + c];
        }
    }
    const auto actual = download();
    compare("MoE shared gate BF16", actual, expected, 1e-5f);
    return actual;
}

void test_moe_compact(yuuka_test::Fixture & f) {
    using yuuka_test::check;
    using yuuka_test::compare;
    constexpr int rows = 64, experts = 512, used = 10, slots = rows * used;
    constexpr int width = 256, bytes = 66, tile = 16;
    constexpr uint32_t dtype = YUUKA_DTYPE_IQ2_XXS;
    std::vector<float> logits(rows * experts), norm(rows * width), act(slots * width);
    std::vector<int32_t> expected_ids(slots), expected_counts(experts);
    std::vector<float> expected_weights(slots);
    for (int r = 0; r < rows; ++r) {
        std::vector<float> row(experts);
        for (int e = 0; e < experts; ++e) {
            row[e] = float((e * 29 + r * 19) % 101) / 32;
            logits[r * experts + e] = row[e];
        }
        std::vector<int> ids;
        std::vector<float> weights;
        topk(row, used, ids, weights);
        for (int s = 0; s < used; ++s) {
            expected_ids[r * used + s] = ids[s];
            expected_weights[r * used + s] = weights[s];
            ++expected_counts[ids[s]];
        }
    }
    for (size_t i = 0; i < norm.size(); ++i) norm[i] = float(int((i * 13 + i / 73) % 43) - 21) / 128;
    for (size_t i = 0; i < act.size(); ++i) act[i] = float(int((i * 19 + i / 113) % 47) - 23) / 128;
    auto * logits_buf = f.upload(logits);
    auto * norm_buf = f.upload(norm);
    auto * act_buf = f.upload(act);
    auto * norm_q = f.alloc(norm.size() + 16);
    auto * norm_ds = f.alloc(norm.size() / 32 * 8 + 8);
    auto * act_q = f.alloc(act.size());
    auto * act_ds = f.alloc(act.size() / 32 * 8);
    auto * quantize = f.plan();
    for (auto mode : {false, true}) {
        yuuka_op op{};
        op.code = YUUKA_OP_QUANT_Q8_1;
        op.buf[0] = mode ? act_buf : norm_buf;
        op.buf[1] = mode ? act_q : norm_q;
        op.buf[2] = mode ? act_ds : norm_ds;
        op.n[0] = width;
        op.n[1] = mode ? slots : rows;
        check(yuuka_plan_add(quantize, &op), "add MoE Q8_1 activation");
    }
    f.execute(quantize);
    const auto matrix = [&](int salt) {
        std::vector<uint8_t> data(experts * width * bytes);
        std::mt19937 rng(salt);
        for (size_t off = 0; off < data.size(); off += bytes) {
            data[off + 1] = 0x08; // Small FP16 scale.
            for (int i = 2; i < bytes; ++i) data[off + i] = uint8_t(rng());
        }
        return f.upload(data);
    };
    auto * gate = matrix(19);
    auto * up = matrix(21);
    auto * down = matrix(23);
    auto * ids = f.alloc(slots * 4);
    auto * weights = f.alloc(slots * 4);
    auto * counts = f.alloc(experts * 4);
    struct Buckets {
        yuuka_buffer * rows;
        yuuka_buffer * slots;
        yuuka_buffer * weights;
        yuuka_buffer * offsets;
    };
    const Buckets sparse{f.alloc(experts * slots * 4), f.alloc(experts * slots * 4),
                         f.alloc(experts * slots * 4), nullptr};
    const Buckets compact{f.alloc(slots * 4), f.alloc(slots * 4), f.alloc(slots * 4),
                          f.alloc(experts * 4)};
    const auto route = [&](const Buckets & bucket) {
        yuuka_op op{};
        op.code = YUUKA_OP_MOE_ROUTE;
        op.buf[0] = logits_buf;
        op.buf[1] = ids;
        op.buf[2] = weights;
        op.buf[3] = counts;
        op.buf[4] = bucket.rows;
        op.buf[5] = bucket.slots;
        op.buf[6] = bucket.weights;
        op.buf[7] = bucket.offsets;
        op.n[0] = rows;
        op.n[1] = experts;
        op.n[2] = used;
        auto * plan = f.plan();
        if (bucket.offsets != nullptr) {
            yuuka_op bad = op;
            bad.off[7] = 4;
            if (yuuka_plan_add(plan, &bad) != YUUKA_ERR_INVALID_ARGUMENT) {
                throw std::runtime_error("short compact offsets accepted");
            }
            bad = op;
            bad.buf[7] = counts;
            if (yuuka_plan_add(plan, &bad) != YUUKA_ERR_INVALID_ARGUMENT) {
                throw std::runtime_error("aliased compact offsets accepted");
            }
        }
        check(yuuka_plan_add(plan, &op), "add MoE route");
        f.execute(plan);
    };
    const auto project = [&](const Buckets & bucket, uint32_t gate_code, uint32_t down_code,
                             uint32_t route) {
        const bool q8 = route != YUUKA_ROUTE_MOE_GROUPED;
        const std::vector<float> poison(slots * width, std::numeric_limits<float>::quiet_NaN());
        auto * gate_out = f.upload(poison);
        auto * up_out = f.upload(poison);
        auto * down_out = f.upload(poison);
        auto * plan = f.plan();
        yuuka_op op{};
        op.code = gate_code;
        op.route = route;
        op.buf[0] = q8 ? norm_q : norm_buf;
        if (q8) op.buf[1] = norm_ds;
        op.buf[q8 + 1] = gate;
        op.buf[q8 + 2] = up;
        op.buf[q8 + 3] = counts;
        op.buf[q8 + 4] = bucket.rows;
        op.buf[q8 + 5] = bucket.slots;
        op.buf[q8 + 6] = gate_out;
        op.buf[q8 + 7] = up_out;
        op.buf[q8 + 8] = bucket.offsets;
        op.n[0] = op.n[1] = width;
        op.n[2] = rows;
        op.n[3] = experts;
        op.n[4] = used;
        op.n[5] = tile;
        op.u[0] = dtype;
        if (q8) {
            for (int slot : {0, 1}) {
                yuuka_op bad = op;
                bad.off[slot] = 4;
                if (yuuka_plan_add(plan, &bad) != YUUKA_ERR_INVALID_ARGUMENT) {
                    throw std::runtime_error("unaligned Q8_1 tile accepted");
                }
            }
        }
        check(yuuka_plan_add(plan, &op), "add MoE gate/up");

        op.code = down_code;
        op.route = route;
        op.buf[0] = q8 ? act_q : act_buf;
        if (q8) op.buf[1] = act_ds;
        op.buf[q8 + 1] = down;
        op.buf[q8 + 2] = counts;
        op.buf[q8 + 3] = bucket.rows;
        op.buf[q8 + 4] = bucket.slots;
        op.buf[q8 + 5] = down_out;
        op.buf[q8 + 6] = bucket.offsets;
        op.buf[q8 + 7] = op.buf[q8 + 8] = nullptr;
        check(yuuka_plan_add(plan, &op), "add MoE down");
        f.execute(plan);

        return std::vector<std::vector<float>>{
            f.download<float>(gate_out, poison.size()), f.download<float>(up_out, poison.size()),
            f.download<float>(down_out, poison.size())};
    };

    route(compact);
    const auto compact_ids = f.download<int32_t>(ids, slots);
    const auto compact_weights = f.download<float>(weights, slots);
    const auto compact_counts = f.download<int32_t>(counts, experts);
    const auto offsets = f.download<int32_t>(compact.offsets, experts);
    const auto assign_rows = f.download<int32_t>(compact.rows, slots);
    const auto assign_slots = f.download<int32_t>(compact.slots, slots);
    const auto assign_weights = f.download<float>(compact.weights, slots);
    if (compact_ids != expected_ids || compact_counts != expected_counts) {
        throw std::runtime_error("compact route ids or counts differ from reference");
    }
    compare("compact router weights", compact_weights, expected_weights, 1e-6f);
    std::vector<bool> seen(slots);
    int start = 0;
    for (int e = 0; e < experts; ++e) {
        if (offsets[e] != start) throw std::runtime_error("compact buckets are not contiguous");
        int last_index = -1;
        for (int j = start; j < start + compact_counts[e]; ++j) {
            const int r = assign_rows[j];
            const int s = assign_slots[j];
            if (r < 0 || r >= rows || s < 0 || s >= used) {
                throw std::runtime_error("compact assignment is out of range");
            }
            const int index = r * used + s;
            if (seen[index] || expected_ids[index] != e || assign_weights[j] != compact_weights[index]) {
                throw std::runtime_error("compact assignment does not match top-k route");
            }
            // The deterministic scatter emits each bucket in ascending slot
            // order so repeated runs keep the same compact layout.
            if (index <= last_index) {
                throw std::runtime_error("compact assignment order is not ascending");
            }
            last_index = index;
            seen[index] = true;
        }
        start += compact_counts[e];
    }
    if (start != slots) throw std::runtime_error("compact route omitted assignments");
    route(compact);
    const auto replay_rows = f.download<int32_t>(compact.rows, slots);
    const auto replay_slots = f.download<int32_t>(compact.slots, slots);
    const auto replay_weights = f.download<float>(compact.weights, slots);
    if (replay_rows != assign_rows || replay_slots != assign_slots ||
        replay_weights != assign_weights) {
        throw std::runtime_error("compact route assignment order is not deterministic");
    }

    struct GateDownRoute { uint32_t gate, down, route; };
    const GateDownRoute route_pairs[] = {
        {YUUKA_OP_MOE_GATE_UP, YUUKA_OP_MOE_DOWN, YUUKA_ROUTE_MOE_GROUPED},
        {YUUKA_OP_MOE_GATE_UP, YUUKA_OP_MOE_DOWN, YUUKA_ROUTE_MOE_Q8},
        {YUUKA_OP_MOE_GATE_UP, YUUKA_OP_MOE_DOWN, YUUKA_ROUTE_MOE_MMQ},
    };
    for (const auto & codes : route_pairs) {
        route(sparse);
        const auto expected = project(sparse, codes.gate, codes.down, codes.route);
        route(compact);
        const auto got = project(compact, codes.gate, codes.down, codes.route);
        for (size_t i = 0; i < got.size(); ++i) {
            compare("compact and sparse projection", got[i], expected[i], 1e-6f);
        }
    }
    std::printf("512-expert compact route and grouped projections: pass\n");
}

void test_moe_route_f16_tiles(yuuka_test::Fixture & f) {
    using yuuka_test::check;
    constexpr int rows = 193, experts = 16, used = 4, slots = rows * used;
    std::vector<float> logits(rows * experts);
    std::vector<int32_t> expected_ids(slots), expected_counts(experts, 0);
    std::vector<float> expected_weights(slots);
    for (int r = 0; r < rows; ++r) {
        std::vector<float> row(experts);
        for (int e = 0; e < experts; ++e) {
            row[e] = e == 0 ? 4.0f : float((e * 29 + r * 17) % 101) / 64.0f;
            logits[size_t(r) * experts + e] = row[e];
        }
        std::vector<int> ids;
        std::vector<float> weights;
        topk(row, used, ids, weights);
        for (int s = 0; s < used; ++s) {
            expected_ids[size_t(r) * used + s] = ids[size_t(s)];
            expected_weights[size_t(r) * used + s] = weights[size_t(s)];
            ++expected_counts[size_t(ids[size_t(s)])];
        }
    }
    uint64_t padded_rows = 0;
    yuuka_moe_f16_tiles_layout layout{};
    if (!yuuka_moe_padded_rows(rows, experts, used, &padded_rows) ||
        !yuuka_moe_f16_tiles_compute_layout(rows, experts, used, &layout)) {
        throw std::runtime_error("F16 MoE tile layout failed");
    }
    auto * logits_buf = f.upload(logits);
    auto * ids = f.alloc(size_t(slots) * 4);
    auto * weights = f.alloc(size_t(slots) * 4);
    auto * counts = f.alloc(size_t(experts) * 4);
    auto * offsets = f.alloc(size_t(experts) * 4);
    auto * assign_rows = f.alloc(padded_rows * 4);
    auto * assign_slots = f.alloc(padded_rows * 4);
    auto * assign_weights = f.alloc(padded_rows * 4);
    auto * tiles = f.alloc(layout.total_bytes);

    auto make_route = [&](uint32_t flags, bool with_offsets, bool with_tiles,
                          yuuka_buffer * extra_buf8) {
        yuuka_op op{};
        op.code = YUUKA_OP_MOE_ROUTE;
        op.flags = flags;
        op.buf[0] = logits_buf;
        op.buf[1] = ids;
        op.buf[2] = weights;
        op.buf[3] = counts;
        op.buf[4] = assign_rows;
        op.buf[5] = assign_slots;
        op.buf[6] = assign_weights;
        op.buf[7] = with_offsets ? offsets : nullptr;
        op.buf[8] = extra_buf8;
        op.buf[9] = with_tiles ? tiles : nullptr;
        op.n[0] = rows;
        op.n[1] = experts;
        op.n[2] = used;
        return op;
    };
    auto * validation = f.plan();
    yuuka_op bad = make_route(YUUKA_OP_FLAG_MOE_F16_TILES, true, false, nullptr);
    if (yuuka_plan_add(validation, &bad) != YUUKA_ERR_INVALID_ARGUMENT) {
        throw std::runtime_error("F16 tile route without descriptor buffer accepted");
    }
    bad = make_route(YUUKA_OP_FLAG_MOE_F16_TILES, false, true, nullptr);
    if (yuuka_plan_add(validation, &bad) != YUUKA_ERR_INVALID_ARGUMENT) {
        throw std::runtime_error("F16 tile route without compact offsets accepted");
    }
    bad = make_route(YUUKA_OP_FLAG_MOE_F16_TILES, true, true, tiles);
    if (yuuka_plan_add(validation, &bad) != YUUKA_ERR_INVALID_ARGUMENT) {
        throw std::runtime_error("F16 tile route with MMQ descriptor slot accepted");
    }
    bad = make_route(0x400000u, true, false, nullptr);
    if (yuuka_plan_add(validation, &bad) != YUUKA_ERR_UNSUPPORTED) {
        throw std::runtime_error("unknown route flag accepted");
    }

    auto run_route = [&](yuuka_op op) {
        auto * plan = f.plan();
        check(yuuka_plan_add(plan, &op), "add F16 tile route");
        f.execute(plan);
        return plan;
    };
    auto * tiled_plan = run_route(make_route(YUUKA_OP_FLAG_MOE_F16_TILES, true, true, nullptr));
    const auto counts_got = f.download<int32_t>(counts, experts);
    const auto offsets_got = f.download<int32_t>(offsets, experts);
    const auto rows_got = f.download<int32_t>(assign_rows, padded_rows);
    const auto slots_got = f.download<int32_t>(assign_slots, padded_rows);
    const auto weights_got = f.download<float>(assign_weights, padded_rows);
    const auto tile_bytes = f.download<uint8_t>(tiles, layout.total_bytes);
    if (counts_got != expected_counts) {
        throw std::runtime_error("padded route counts differ from the top-k reference");
    }
    int running = 0;
    for (int e = 0; e < experts; ++e) {
        const int count = expected_counts[size_t(e)];
        const int padded = (count + 15) / 16 * 16;
        if (offsets_got[size_t(e)] != running) {
            throw std::runtime_error("padded bucket offset is not 16-row aligned");
        }
        int last_index = -1;
        for (int j = 0; j < count; ++j) {
            const size_t at = size_t(running + j);
            const int r = rows_got[at];
            const int s = slots_got[at];
            if (r < 0 || r >= rows || s < 0 || s >= used) {
                throw std::runtime_error("padded assignment is out of range");
            }
            const int index = r * used + s;
            if (index <= last_index || expected_ids[size_t(index)] != e ||
                std::fabs(weights_got[at] - expected_weights[size_t(index)]) > 1e-6f) {
                throw std::runtime_error("padded assignment order or value differs");
            }
            last_index = index;
        }
        for (int j = count; j < padded; ++j) {
            const size_t at = size_t(running + j);
            if (rows_got[at] != -1 || slots_got[at] != -1 || weights_got[at] != 0.0f) {
                throw std::runtime_error("padding row is not marked -1/0");
            }
        }
        running += padded;
    }
    if (running > int(padded_rows)) {
        throw std::runtime_error("padded bucket total exceeds MoEPaddedRows");
    }
    int32_t descriptor_count = 0;
    std::memcpy(&descriptor_count, tile_bytes.data(), sizeof(descriptor_count));
    int expected_tiles = 0;
    for (int e = 0; e < experts; ++e) {
        const int padded = (expected_counts[size_t(e)] + 15) / 16 * 16;
        expected_tiles += (padded + 127) / 128;
    }
    if (descriptor_count != expected_tiles) {
        throw std::runtime_error("F16 tile descriptor count differs from occupied tiles");
    }
    int descriptor_index = 0;
    for (int e = 0; e < experts; ++e) {
        const int padded = (expected_counts[size_t(e)] + 15) / 16 * 16;
        for (int first = 0; first < padded; first += 128) {
            yuuka_moe_work_tile tile{};
            std::memcpy(&tile,
                        tile_bytes.data() + layout.off_tiles +
                            sizeof(yuuka_moe_work_tile) * size_t(descriptor_index++),
                        sizeof(tile));
            const int want_take = padded - first < 128 ? padded - first : 128;
            if (tile.expert != e || tile.first != first || tile.take != want_take) {
                throw std::runtime_error("F16 tile descriptor differs from the padded bucket");
            }
        }
    }
    // Replaying the same plan must produce the same padded layout and tiles.
    f.execute(tiled_plan);
    if (f.download<int32_t>(assign_rows, padded_rows) != rows_got ||
        f.download<int32_t>(assign_slots, padded_rows) != slots_got ||
        f.download<uint8_t>(tiles, layout.total_bytes) != tile_bytes) {
        throw std::runtime_error("F16 tile route is not replay deterministic");
    }
    // The A/B switch changes the scatter kernel but keeps the padded layout.
    run_route(make_route(YUUKA_OP_FLAG_MOE_F16_TILES | YUUKA_OP_FLAG_MOE_LEGACY_SCATTER,
                         true, true, nullptr));
    if (f.download<int32_t>(assign_rows, padded_rows) != rows_got ||
        f.download<int32_t>(assign_slots, padded_rows) != slots_got ||
        f.download<float>(assign_weights, padded_rows) != weights_got ||
        f.download<uint8_t>(tiles, layout.total_bytes) != tile_bytes) {
        throw std::runtime_error("legacy scatter differs from the ordered scatter");
    }
    // The unpadded compact layout also matches across the two scatter kernels.
    run_route(make_route(0, true, false, nullptr));
    const auto compact_rows = f.download<int32_t>(assign_rows, slots);
    const auto compact_slots = f.download<int32_t>(assign_slots, slots);
    const auto compact_weights = f.download<float>(assign_weights, slots);
    run_route(make_route(YUUKA_OP_FLAG_MOE_LEGACY_SCATTER, true, false, nullptr));
    if (f.download<int32_t>(assign_rows, slots) != compact_rows ||
        f.download<int32_t>(assign_slots, slots) != compact_slots ||
        f.download<float>(assign_weights, slots) != compact_weights) {
        throw std::runtime_error("unpadded legacy scatter differs from the ordered scatter");
    }
    std::printf("F16 route padded buckets and occupied work tiles: pass\n");
}

void test_moe_work_tile_descriptors(yuuka_test::Fixture & f) {
    using yuuka_test::check;
    constexpr int experts = 512;
    constexpr int used = 10;

    auto verify_case = [&](int rows, const std::vector<float> & logits, const char * label) {
        const size_t slots = size_t(rows) * used;
        yuuka_moe_tiles_layout layout{};
        if (!yuuka_moe_tiles_compute_layout(uint64_t(rows), uint64_t(experts), uint64_t(used), &layout)) {
            throw std::runtime_error("yuuka_moe_tiles_compute_layout failed");
        }
        auto * logits_buf = f.upload(logits);
        auto * ids = f.alloc(slots * sizeof(int32_t));
        auto * weights = f.alloc(slots * sizeof(float));
        auto * counts = f.alloc(experts * sizeof(int32_t));
        auto * a_rows = f.alloc(slots * sizeof(int32_t));
        auto * a_slots = f.alloc(slots * sizeof(int32_t));
        auto * a_weights = f.alloc(slots * sizeof(float));
        auto * offsets = f.alloc(experts * sizeof(int32_t));
        auto * tiles = f.alloc(layout.total_bytes);

        auto * plan = f.plan();
        yuuka_op op{};
        op.code = YUUKA_OP_MOE_ROUTE;
        op.buf[0] = logits_buf;
        op.buf[1] = ids;
        op.buf[2] = weights;
        op.buf[3] = counts;
        op.buf[4] = a_rows;
        op.buf[5] = a_slots;
        op.buf[6] = a_weights;
        op.buf[7] = offsets;
        op.buf[8] = tiles;
        op.n[0] = rows;
        op.n[1] = experts;
        op.n[2] = used;

        // Negative validation checks on the first case.
        if (rows == 512) {
            yuuka_op bad = op;
            bad.buf[7] = nullptr;
            if (yuuka_plan_add(plan, &bad) != YUUKA_ERR_INVALID_ARGUMENT) {
                throw std::runtime_error("work-tile route without compact offsets accepted");
            }
            bad = op;
            bad.off[8] = 16;
            if (yuuka_plan_add(plan, &bad) != YUUKA_ERR_INVALID_ARGUMENT) {
                throw std::runtime_error("undersized work-tile buffer accepted");
            }
            bad = op;
            bad.off[8] = 4;
            if (yuuka_plan_add(plan, &bad) != YUUKA_ERR_INVALID_ARGUMENT) {
                throw std::runtime_error("unaligned work-tile buffer accepted");
            }
            bad = op;
            bad.buf[8] = a_weights;
            if (yuuka_plan_add(plan, &bad) != YUUKA_ERR_INVALID_ARGUMENT) {
                throw std::runtime_error("aliased work-tile buffer accepted");
            }
            // Reject unsupported flags and malformed fused shared args on MOE_REDUCE_ADD.
            auto * red_x = f.alloc(size_t(rows) * 128 * sizeof(float));
            auto * red_exp = f.alloc(slots * 128 * sizeof(float));
            auto * red_sh = f.alloc(size_t(rows) * 128 * sizeof(float));
            auto * red_gate = f.alloc(128 * sizeof(float));
            auto * red_norm = f.alloc(size_t(rows) * 128 * sizeof(float));
            for (uint32_t bad_flag : {uint32_t(YUUKA_OP_FLAG_MOE_COMPACT_ACT), 0x100u}) {
                yuuka_op red{};
                red.code = YUUKA_OP_MOE_REDUCE_ADD;
                red.flags = bad_flag;
                red.buf[0] = red_x;
                red.buf[1] = red_exp;
                red.buf[2] = weights;
                red.n[0] = 128;
                red.n[1] = rows;
                red.n[2] = used;
                if (yuuka_plan_add(plan, &red) != YUUKA_ERR_UNSUPPORTED) {
                    throw std::runtime_error("unsupported MoE reduce flag accepted");
                }
            }
            {
                yuuka_op red{};
                red.code = YUUKA_OP_MOE_REDUCE_ADD;
                red.buf[0] = red_x;
                red.buf[1] = red_exp;
                red.buf[2] = weights;
                red.buf[3] = red_sh;
                red.n[0] = 128;
                red.n[1] = rows;
                red.n[2] = used;
                red.u[1] = YUUKA_DTYPE_F32;
                if (yuuka_plan_add(plan, &red) != YUUKA_ERR_INVALID_ARGUMENT) {
                    throw std::runtime_error("partial fused MoE reduce+shared buffers accepted");
                }
                red.buf[4] = red_gate;
                red.buf[5] = red_norm;
                red.u[1] = YUUKA_DTYPE_F16;
                if (yuuka_plan_add(plan, &red) != YUUKA_ERR_UNSUPPORTED) {
                    throw std::runtime_error("unsupported fused MoE shared gate dtype accepted");
                }
                red.u[1] = YUUKA_DTYPE_F32;
                red.buf[3] = red_x;
                if (yuuka_plan_add(plan, &red) != YUUKA_ERR_INVALID_ARGUMENT) {
                    throw std::runtime_error("aliased fused MoE reduce+shared output accepted");
                }
            }
        }
        check(yuuka_plan_add(plan, &op), "add descriptor MoE route");
        f.execute(plan);

        const auto h_counts = f.download<int32_t>(counts, experts);
        const auto h_offsets = f.download<int32_t>(offsets, experts);
        const auto h_rows = f.download<int32_t>(a_rows, slots);
        const auto h_slots = f.download<int32_t>(a_slots, slots);
        const auto raw = f.download<uint8_t>(tiles, layout.total_bytes);
        int32_t header[4]{};
        std::memcpy(header, raw.data(), sizeof(header));
        if (header[3] != 0 ||
            uint64_t(header[0]) > layout.cap_small16 ||
            uint64_t(header[1]) > layout.cap_large32 ||
            uint64_t(header[2]) > layout.cap_large64) {
            throw std::runtime_error(std::string(label) + ": descriptor header out of range");
        }

        auto check_pair = [&](int large_idx, uint64_t large_off, int large_j, const char * mode_name) {
            std::vector<int> seen_slot(slots, 0);
            int total_covered = 0;
            auto consume = [&](int n_tiles, uint64_t off, int min_cnt, int max_cnt, int tile_j) {
                const auto * arr = reinterpret_cast<const yuuka_moe_work_tile *>(raw.data() + off);
                int prev_e = -1, prev_first = -1;
                for (int i = 0; i < n_tiles; ++i) {
                    const auto & t = arr[i];
                    if (t.expert < 0 || t.expert >= experts || t.first < 0 ||
                        t.take <= 0 || t.take > tile_j || t.first + t.take > h_counts[t.expert]) {
                        throw std::runtime_error(std::string(label) + "/" + mode_name + ": invalid tile");
                    }
                    if (h_counts[t.expert] < min_cnt || h_counts[t.expert] > max_cnt) {
                        throw std::runtime_error(std::string(label) + "/" + mode_name + ": bucket mismatch");
                    }
                    if (t.expert < prev_e || (t.expert == prev_e && t.first <= prev_first)) {
                        throw std::runtime_error(std::string(label) + "/" + mode_name + ": non-ascending order");
                    }
                    prev_e = t.expert;
                    prev_first = t.first;
                    const int bucket = h_offsets[t.expert];
                    for (int k = 0; k < t.take; ++k) {
                        const int j = bucket + t.first + k;
                        const int r = h_rows[j];
                        const int s = h_slots[j];
                        const int flat_idx = r * used + s;
                        if (flat_idx < 0 || size_t(flat_idx) >= slots || seen_slot[flat_idx] != 0) {
                            throw std::runtime_error(std::string(label) + "/" + mode_name + ": duplicate or bad slot");
                        }
                        seen_slot[flat_idx] = 1;
                        ++total_covered;
                    }
                }
            };
            consume(header[0], layout.off_small16, 1, 16, 16);
            consume(header[large_idx], large_off, 17, int(slots), large_j);
            if (size_t(total_covered) != slots) {
                throw std::runtime_error(std::string(label) + "/" + mode_name + ": incomplete slot coverage");
            }
        };
        check_pair(1, layout.off_large32, 32, "s16+l32");
        check_pair(2, layout.off_large64, 64, "s16+l64");
    };

    // Case 1: 512 rows with explicit 0, 1, 16, 17, 32, 33, 64, 65, and 420-assignment super-expert.
    {
        constexpr int rows = 512;
        std::vector<float> logits(size_t(rows) * experts, -10.0f);
        // Deterministic per-row top-10 experts hitting every boundary count.
        const int targets[][2] = {{0, 420}, {7, 65}, {11, 64}, {19, 33}, {23, 32}, {31, 17}, {37, 16}, {41, 1}};
        std::vector<std::vector<int>> row_picks(rows);
        int cursor = 0;
        for (const auto & tc : targets) {
            for (int k = 0; k < tc[1]; ++k) {
                row_picks[(cursor + k) % rows].push_back(tc[0]);
            }
            cursor = (cursor + tc[1]) % rows;
        }
        int next_e = 64;
        for (int r = 0; r < rows; ++r) {
            while (int(row_picks[r].size()) < used) {
                const int e = 64 + ((next_e++) % (experts - 64));
                if (std::find(row_picks[r].begin(), row_picks[r].end(), e) == row_picks[r].end()) {
                    row_picks[r].push_back(e);
                }
            }
            for (int s = 0; s < used; ++s) {
                logits[size_t(r) * experts + row_picks[r][s]] = 10.0f - 0.1f * float(s);
            }
        }
        verify_case(rows, logits, "skewed_512");
    }

    // Irregular row counts with mixed empty/small/large buckets.
    for (int rows : {73, 347, 513}) {
        std::vector<float> logits(size_t(rows) * experts, -5.0f);
        for (int r = 0; r < rows; ++r) {
            // Super-expert 3 gets every row; remaining 9 slots spread across experts.
            logits[size_t(r) * experts + 3] = 20.0f;
            for (int s = 1; s < used; ++s) {
                const int e = (s == 1 && r < 16) ? 10 :
                              (s == 2 && r < 17) ? 20 :
                              (s == 3 && r < 33) ? 30 :
                              (s == 4 && r < 65) ? 40 :
                              50 + ((r * 7 + s * 13) % (experts - 50));
                logits[size_t(r) * experts + e] = 10.0f - 0.1f * float(s);
            }
        }
        verify_case(rows, logits, ("irregular_" + std::to_string(rows)).c_str());
    }
    std::printf("512-expert work-tile descriptor coverage (s16+l32 and s16+l64): pass\n");
}

uint16_t host_bf16_rne(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return uint16_t((bits >> 16) | 0x0040u);
    }
    return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

float host_bf16_to_f32(uint16_t bits) {
    const uint32_t u = uint32_t(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

void test_moe_reduce_bf16_and_fused_shared(yuuka_test::Fixture & f) {
    using yuuka_test::check;
    using yuuka_test::compare;
    for (int rows : {1, 16}) {
        for (int hidden : {2560, 2562}) {
            constexpr int used = 10;
            const size_t x_count = size_t(rows) * hidden;
            const size_t exp_count = size_t(rows) * used * hidden;
            std::vector<float> init_x(x_count), exp_f32(exp_count), weights(size_t(rows) * used);
            std::vector<float> shared_out(x_count), norm(x_count), gate_f32(hidden);
            std::vector<uint16_t> exp_bf16(exp_count), gate_bf16(hidden);
            std::vector<float> exp_bf16_promoted(exp_count);
            for (size_t i = 0; i < x_count; ++i) {
                init_x[i] = 0.25f * std::sin(float(i) * 0.07f);
                shared_out[i] = 0.3f * std::cos(float(i) * 0.05f);
                norm[i] = 0.15f * std::sin(float(i) * 0.03f + 0.4f);
            }
            for (size_t i = 0; i < weights.size(); ++i) {
                weights[i] = 0.05f + 0.02f * float(i % used);
            }
            for (size_t i = 0; i < exp_count; ++i) {
                exp_f32[i] = 0.4f * std::sin(float(i) * 0.11f - 0.3f);
                exp_bf16[i] = host_bf16_rne(exp_f32[i]);
                exp_bf16_promoted[i] = host_bf16_to_f32(exp_bf16[i]);
            }
            for (int i = 0; i < hidden; ++i) {
                gate_f32[i] = 0.1f * std::cos(float(i) * 0.09f);
                gate_bf16[i] = host_bf16_rne(gate_f32[i]);
            }
            auto * d_exp_f32 = f.upload(exp_f32);
            auto * d_exp_bf16_prom = f.upload(exp_bf16_promoted);
            auto * d_exp_bf16 = f.upload(exp_bf16);
            auto * d_weights = f.upload(weights);
            auto * d_shared = f.upload(shared_out);
            auto * d_norm = f.upload(norm);
            auto * d_gate_f32 = f.upload(gate_f32);
            auto * d_gate_bf16 = f.upload(gate_bf16);

            for (uint32_t overwrite : {0u, 1u}) {
                for (bool use_bf16_exp : {false, true}) {
                    for (uint32_t gate_dtype : {uint32_t(YUUKA_DTYPE_F32), uint32_t(YUUKA_DTYPE_BF16)}) {
                        auto * d_ref = f.upload(init_x);
                        auto * d_fused = f.upload(init_x);
                        auto * plan = f.plan();
                        // Reference: separate MOE_REDUCE_ADD (over FP32/promoted) + MOE_SHARED_ADD.
                        yuuka_op ref_red{};
                        ref_red.code = YUUKA_OP_MOE_REDUCE_ADD;
                        ref_red.buf[0] = d_ref;
                        ref_red.buf[1] = use_bf16_exp ? d_exp_bf16_prom : d_exp_f32;
                        ref_red.buf[2] = d_weights;
                        ref_red.n[0] = hidden;
                        ref_red.n[1] = rows;
                        ref_red.n[2] = used;
                        ref_red.u[0] = overwrite;
                        check(yuuka_plan_add(plan, &ref_red), "add ref reduce");

                        yuuka_op ref_sh{};
                        ref_sh.code = YUUKA_OP_MOE_SHARED_ADD;
                        ref_sh.buf[0] = d_ref;
                        ref_sh.buf[1] = d_shared;
                        ref_sh.buf[2] = gate_dtype == YUUKA_DTYPE_BF16 ? d_gate_bf16 : d_gate_f32;
                        ref_sh.buf[3] = d_norm;
                        ref_sh.n[0] = hidden;
                        ref_sh.n[1] = rows;
                        ref_sh.u[0] = gate_dtype;
                        check(yuuka_plan_add(plan, &ref_sh), "add ref shared");

                        // Fused: single MOE_REDUCE_ADD with optional BF16 expert_out + shared buffers.
                        yuuka_op fused{};
                        fused.code = YUUKA_OP_MOE_REDUCE_ADD;
                        fused.flags = use_bf16_exp ? YUUKA_OP_FLAG_MOE_OUT_BF16 : 0u;
                        fused.buf[0] = d_fused;
                        fused.buf[1] = use_bf16_exp ? d_exp_bf16 : d_exp_f32;
                        fused.buf[2] = d_weights;
                        fused.buf[3] = d_shared;
                        fused.buf[4] = gate_dtype == YUUKA_DTYPE_BF16 ? d_gate_bf16 : d_gate_f32;
                        fused.buf[5] = d_norm;
                        fused.n[0] = hidden;
                        fused.n[1] = rows;
                        fused.n[2] = used;
                        fused.u[0] = overwrite;
                        fused.u[1] = gate_dtype;
                        check(yuuka_plan_add(plan, &fused), "add fused reduce+shared");

                        f.execute(plan);
                        const auto got_ref = f.download<float>(d_ref, x_count);
                        const auto got_fused = f.download<float>(d_fused, x_count);
                        compare("fused reduce+shared", got_fused, got_ref, 1e-6f);
                    }
                }
            }
        }
    }
    std::printf("MoE BF16 reduce and fused reduce+shared: pass\n");
}

} // namespace

int main() {
    const int legacy = test_legacy_moe();
    if (legacy != 0) return legacy;
    yuuka_device * device = nullptr;
    if (yuuka_device_open(0, &device) != YUUKA_OK) {
        std::fprintf(stderr, "Open HIP device: %s\n", yuuka_last_error());
        return 1;
    }
    try {
        yuuka_test::Fixture fixture(device);
        fixture.init();
        test_moe_epilogues(fixture, 1, 2560);
        test_moe_epilogues(fixture, 16, 2560);
        const auto aligned = test_moe_epilogues(fixture, 16, 2564);
        const auto unaligned = test_moe_epilogues(fixture, 16, 2564, true);
        yuuka_test::compare("vector and scalar MoE epilogues", aligned, unaligned, 0.0f);
        test_moe_compact(fixture);
        test_moe_route_f16_tiles(fixture);
        test_moe_work_tile_descriptors(fixture);
        test_moe_reduce_bf16_and_fused_shared(fixture);
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    return 0;
}
