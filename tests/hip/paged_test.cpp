#include "yuuka_hip.h"
#include "test_harness.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr int kHeads = 2;
constexpr int kKVHeads = 1;
constexpr int kHeadDim = 4;
constexpr int kKVDim = kKVHeads * kHeadDim;
constexpr int kBlockSize = 4;
constexpr int kCapacity = 16;
constexpr int kBlocks = kCapacity / kBlockSize;
constexpr int kRows = 9;

bool download(context & ctx, yuuka_buffer * buffer, void * out, uint64_t bytes) {
    (void)ctx;
    return yuuka_memcpy_d2h(out, buffer, bytes) == YUUKA_OK;
}

int physical_row(const int32_t * table, int pos) {
    return table[pos / kBlockSize] * kBlockSize + pos % kBlockSize;
}

void reference_attention_dims(const std::vector<float> & q,
                              const std::vector<float> & k,
                              const std::vector<float> & v, int start_pos, int rows,
                              int heads, int kv_heads, int head_dim,
                              std::vector<float> & out) {
    const int kv_dim = kv_heads * head_dim;
    out.assign(size_t(rows) * heads * head_dim, 0.0f);
    for (int row = 0; row < rows; ++row) {
        const int position = start_pos + row;
        for (int head = 0; head < heads; ++head) {
            const int kvh = head / (heads / kv_heads);
            std::vector<float> scores(size_t(position) + 1);
            float max = -INFINITY;
            const float * qrow = q.data() + size_t(row) * heads * 2 * head_dim;
            for (int p = 0; p <= position; ++p) {
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    dot += qrow[head * 2 * head_dim + d] * k[size_t(p) * kv_dim + kvh * head_dim + d];
                }
                scores[size_t(p)] = dot / std::sqrt(float(head_dim));
                max = std::fmax(max, scores[size_t(p)]);
            }
            float total = 0.0f;
            for (float & score : scores) {
                score = std::exp(score - max);
                total += score;
            }
            for (int d = 0; d < head_dim; ++d) {
                float value = 0.0f;
                for (int p = 0; p <= position; ++p) {
                    value += (scores[size_t(p)] / total) *
                             v[size_t(p) * kv_dim + kvh * head_dim + d];
                }
                const float gate = qrow[head * 2 * head_dim + head_dim + d];
                out[size_t(row) * heads * head_dim + head * head_dim + d] =
                    value / (1.0f + std::exp(-gate));
            }
        }
    }
}

void reference_attention(const std::vector<float> & q, const std::vector<float> & k,
                         const std::vector<float> & v, const int32_t * table,
                         int start_pos, int rows, std::vector<float> & out) {
    (void)table; // The pool maps logical positions; contents come from the same row.
    reference_attention_dims(q, k, v, start_pos, rows, kHeads, kKVHeads, kHeadDim, out);
}

float max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float worst = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        worst = std::fmax(worst, std::fabs(a[i] - b[i]));
    }
    return worst;
}

int expect_graph_rejected(context & ctx, yuuka_plan * plan, yuuka_buffer * dynamic) {
    yuuka_graph * graph = nullptr;
    const yuuka_status status = yuuka_graph_create(plan, ctx.stream, dynamic, 1, &graph);
    CHECK(status == YUUKA_ERR_UNSUPPORTED);
    CHECK(graph == nullptr);
    CHECK(std::strstr(yuuka_last_error(), "position-dependent") != nullptr);
    return 0;
}

// test_gqa_attention_group4 checks a prefill attention dispatch where four
// query heads share one KV head. The launcher gives head_dim 4 to the tiled
// per-head kernel and head_dim 64 at a long position to the FP16 MMA kernel.
// The pool is filled through the paged write op with an identity block table,
// so the reference attention sweep over the same host arrays is a direct
// comparison.
int test_gqa_attention_group4(context & ctx, int head_dim, int position, int rows,
                              int block_size, int capacity, bool blas = false,
                              int displacement = 0) {
    const int heads = 4, kv_heads = 1, kv_dim = kv_heads * head_dim;
    const int blocks = capacity / block_size;
    std::vector<int32_t> table(static_cast<size_t>(blocks));
    for (int i = 0; i < blocks; ++i) table[size_t(i)] = i;
    std::vector<float> host_k(size_t(capacity) * kv_dim);
    std::vector<float> host_v(size_t(capacity) * kv_dim);
    for (size_t i = 0; i < host_k.size(); ++i) {
        host_k[i] = std::sin(0.11f * float(i)) + 0.2f * float(i % 5);
        host_v[i] = std::cos(0.09f * float(i)) - 0.15f * float(i % 3);
    }
    std::vector<float> q(size_t(rows) * heads * 2 * head_dim);
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = std::sin(0.19f * float(i) + 0.2f);
    }
    yuuka_buffer * k_src = upload(ctx, host_k.data(), host_k.size() * sizeof(float));
    yuuka_buffer * v_src = upload(ctx, host_v.data(), host_v.size() * sizeof(float));
    yuuka_buffer * k_pool = upload(ctx, nullptr, host_k.size() * (blas ? 2 : 4));
    yuuka_buffer * v_pool = upload(ctx, nullptr, host_v.size() * (blas ? 2 : 4));
    yuuka_buffer * table_buf = upload(ctx, table.data(), table.size() * sizeof(int32_t));
    yuuka_buffer * q_buf = upload(ctx, q.data(), q.size() * sizeof(float));
    yuuka_buffer * out = upload(ctx, nullptr, size_t(rows) * heads * head_dim * sizeof(float));
    CHECK(k_src && v_src && k_pool && v_pool && table_buf && q_buf && out);
    yuuka_buffer * scratch = blas ? upload(ctx, nullptr,
        (6ULL*heads*rows*head_dim + 4ULL*kv_heads*capacity*head_dim +
         6ULL*heads*rows*capacity)) : nullptr;
    CHECK(!blas || scratch);
    // The pool is filled at position 0 and the attention runs at position 2048,
    // so the two ops live in separate plans: the execute position applies to
    // every position-dependent op in the plan.
    yuuka_plan * fill = nullptr;
    CHECK_STATUS(yuuka_plan_create(ctx.device, &fill));
    if (!blas) {
        yuuka_op op{};
        op.code = YUUKA_OP_KV_WRITE;
        op.route = YUUKA_ROUTE_KV_WRITE_PAGED_BATCH;
        op.buf[0] = k_src;
        op.buf[1] = v_src;
        op.buf[2] = k_pool;
        op.buf[3] = v_pool;
        op.buf[4] = table_buf;
        op.n[0] = kv_dim;
        op.n[1] = capacity;
        op.u[0] = block_size;
        op.u[1] = capacity;
        CHECK_STATUS(yuuka_plan_add(fill, &op));
    }
    if (blas) {
        CHECK_STATUS(yuuka_cast_f32_to_f16(ctx.stream, k_pool, k_src, host_k.size(), ctx.event));
        CHECK_STATUS(yuuka_cast_f32_to_f16(ctx.stream, v_pool, v_src, host_v.size(), ctx.event));
        CHECK_STATUS(yuuka_event_wait(ctx.event));
    } else {
        CHECK_STATUS(yuuka_plan_execute(fill, ctx.stream, 0, 0, 1, ctx.event));
        CHECK_STATUS(yuuka_event_wait(ctx.event));
    }
    yuuka_plan * plan = nullptr;
    CHECK_STATUS(yuuka_plan_create(ctx.device, &plan));
    {
        yuuka_op op{};
        op.code = YUUKA_OP_ATTENTION_PREFILL;
        op.route = YUUKA_ROUTE_ATTENTION_PREFILL_PAGED;
        op.buf[0] = q_buf;
        op.buf[1] = k_pool;
        op.buf[2] = v_pool;
        op.buf[3] = out;
        op.buf[4] = table_buf;
        op.buf[5] = scratch;
        // head_dim 4 has no FP16 MMA kernel, so the plan requests the tiled
        // route explicitly; head_dim 64 at ratio 4 keeps the WMMA request.
        // The thresholds are the ones the planner writes into the plan.
        const bool wmma_geometry = head_dim == 64 || head_dim == 128 || head_dim == 256;
        op.flags = blas ? (YUUKA_OP_FLAG_PREFILL_BLAS | YUUKA_OP_FLAG_PREFILL_ATTENTION_TILED)
                        : (wmma_geometry ? 0u : YUUKA_OP_FLAG_PREFILL_ATTENTION_TILED);
        op.n[0] = kv_heads;
        op.n[1] = heads;
        op.n[2] = head_dim;
        op.n[3] = kv_dim;
        op.n[4] = rows;
        op.n[5] = displacement;
        op.u[0] = block_size;
        op.u[1] = capacity;
        op.u[2] = blas ? YUUKA_DTYPE_F16 : YUUKA_DTYPE_F32;
        op.f[0] = 1.0f / std::sqrt(float(head_dim));
        op.f[1] = 64.0f;
        op.f[2] = blas ? 2048.0f : 256.0f;
        op.f[3] = 512.0f;
        if (displacement > 0) {
            yuuka_op invalid = op;
            invalid.n[5] = capacity;
            CHECK(yuuka_plan_add(plan, &invalid) == YUUKA_ERR_INVALID_ARGUMENT);
            CHECK(position + displacement + rows == capacity);
        }
        CHECK_STATUS(yuuka_plan_add(plan, &op));
    }
    CHECK_STATUS(yuuka_plan_execute(plan, ctx.stream, 0, uint32_t(position), 1, ctx.event));
    CHECK_STATUS(yuuka_event_wait(ctx.event));
    std::vector<float> got(size_t(rows) * heads * head_dim);
    CHECK(download(ctx, out, got.data(), got.size() * sizeof(float)));
    std::vector<float> want;
    reference_attention_dims(q, host_k, host_v, position + displacement, rows, heads, kv_heads,
                             head_dim, want);
    const float diff = max_diff(got, want);
    if (diff >= 2e-4f) {
        std::fprintf(stderr, "gqa attention max diff %g\n", diff);
        for (int i = 0; i < 8; ++i) {
            std::fprintf(stderr, "  [%d] got %.6f want %.6f\n", i, got[size_t(i)],
                         want[size_t(i)]);
        }
    }
    CHECK(diff < 2e-4f);
    if (displacement > 0) {
        CHECK(yuuka_plan_execute(plan, ctx.stream, 0, uint32_t(position + 1), 1, ctx.event) ==
              YUUKA_ERR_INVALID_ARGUMENT);
    }
    yuuka_plan_destroy(fill);
    yuuka_plan_destroy(plan);
    yuuka_buffer_free(k_src);
    yuuka_buffer_free(v_src);
    yuuka_buffer_free(k_pool);
    yuuka_buffer_free(v_pool);
    yuuka_buffer_free(table_buf);
    yuuka_buffer_free(q_buf);
    yuuka_buffer_free(out);
    if (scratch) yuuka_buffer_free(scratch);
    std::printf("gqa attention group4 head_dim=%d position=%d displacement=%d blas=%d: ok (max diff %.3g)\n",
                head_dim, position, displacement, blas ? 1 : 0, diff);
    return 0;
}

// test_flash_decode_long checks the split-key decode attention at a context
// longer than one tile, including the graph replay path. Four query heads share
// one KV head, the block table is the identity, and the scratch is sized the way
// the launcher expects: heads * ntiles * (head_dim + 2) floats.
int test_flash_decode_long(context & ctx, int head_dim, int position, int capacity,
                           uint32_t dtype, bool use_graph) {
    const int heads = 4, kv_heads = 1, kv_dim = kv_heads * head_dim;
    const int block_size = 16;
    const int blocks = capacity / block_size;
    const int tile = capacity > 1024 ? 64 : 32;
    const int ntiles = (capacity + tile - 1) / tile;
    std::vector<int32_t> table(static_cast<size_t>(blocks));
    for (int i = 0; i < blocks; ++i) table[size_t(i)] = i;
    std::vector<float> host_k(size_t(capacity) * kv_dim);
    std::vector<float> host_v(size_t(capacity) * kv_dim);
    for (size_t i = 0; i < host_k.size(); ++i) {
        host_k[i] = std::sin(0.11f * float(i)) + 0.2f * float(i % 5);
        host_v[i] = std::cos(0.09f * float(i)) - 0.15f * float(i % 3);
    }
    std::vector<float> q(size_t(heads) * 2 * head_dim);
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = std::sin(0.19f * float(i) + 0.2f);
    }
    const uint64_t element = dtype == YUUKA_DTYPE_F16 ? 2 : 4;
    // An F16 pool stores the half-precision form of the FP32 reference rows, so
    // its comparison carries the storage rounding.
    const float tolerance = dtype == YUUKA_DTYPE_F16 ? 1e-3f : 2e-4f;
    yuuka_buffer * k_pool = upload(ctx, nullptr, host_k.size() * element);
    yuuka_buffer * v_pool = upload(ctx, nullptr, host_v.size() * element);
    yuuka_buffer * table_buf = upload(ctx, table.data(), table.size() * sizeof(int32_t));
    yuuka_buffer * q_buf = upload(ctx, q.data(), q.size() * sizeof(float));
    yuuka_buffer * out = upload(ctx, nullptr, size_t(heads) * head_dim * sizeof(float));
    yuuka_buffer * scores = upload(ctx, nullptr,
        size_t(heads) * size_t(ntiles) * size_t(head_dim + 2) * sizeof(float));
    CHECK(k_pool && v_pool && table_buf && q_buf && out && scores);
    if (dtype == YUUKA_DTYPE_F16) {
        yuuka_buffer * k_src = upload(ctx, host_k.data(), host_k.size() * sizeof(float));
        yuuka_buffer * v_src = upload(ctx, host_v.data(), host_v.size() * sizeof(float));
        CHECK(k_src && v_src);
        CHECK_STATUS(yuuka_cast_f32_to_f16(ctx.stream, k_pool, k_src, host_k.size(), ctx.event));
        CHECK_STATUS(yuuka_cast_f32_to_f16(ctx.stream, v_pool, v_src, host_v.size(), ctx.event));
        CHECK_STATUS(yuuka_event_wait(ctx.event));
        yuuka_buffer_free(k_src);
        yuuka_buffer_free(v_src);
    } else {
        CHECK(yuuka_memcpy_h2d(k_pool, host_k.data(), host_k.size() * sizeof(float)) == YUUKA_OK);
        CHECK(yuuka_memcpy_h2d(v_pool, host_v.data(), host_v.size() * sizeof(float)) == YUUKA_OK);
    }
    yuuka_plan * plan = nullptr;
    CHECK_STATUS(yuuka_plan_create(ctx.device, &plan));
    yuuka_op op{};
    op.code = YUUKA_OP_ATTENTION;
    op.route = YUUKA_ROUTE_ATTENTION_PAGED;
    op.buf[0] = q_buf;
    op.buf[1] = k_pool;
    op.buf[2] = v_pool;
    op.buf[3] = out;
    op.buf[4] = scores;
    op.buf[5] = table_buf;
    op.n[0] = kv_heads;
    op.n[1] = heads;
    op.n[2] = head_dim;
    op.n[3] = kv_dim;
    op.n[4] = capacity;
    op.u[0] = block_size;
    op.u[1] = capacity;
    op.u[2] = dtype;
    op.f[0] = 1.0f / std::sqrt(float(head_dim));
    CHECK_STATUS(yuuka_plan_add(plan, &op));
    CHECK_STATUS(yuuka_plan_execute(plan, ctx.stream, 0, position, 1, ctx.event));
    CHECK_STATUS(yuuka_event_wait(ctx.event));
    std::vector<float> got(size_t(heads) * head_dim);
    CHECK(download(ctx, out, got.data(), got.size() * sizeof(float)));
    std::vector<float> want;
    reference_attention_dims(q, host_k, host_v, position, 1, heads, kv_heads, head_dim, want);
    const float diff = max_diff(got, want);
    if (diff >= 2e-4f) {
        std::fprintf(stderr, "flash decode head_dim=%d position=%d dtype=%u max diff %g\n",
                     head_dim, position, dtype, diff);
        return 1;
    }
    if (use_graph) {
        yuuka_buffer * dynamic = upload(ctx, nullptr, 2 * sizeof(int32_t));
        CHECK(dynamic != nullptr);
        yuuka_graph * graph = nullptr;
        CHECK_STATUS(yuuka_graph_create(plan, ctx.stream, dynamic, 1, &graph));
        for (int replay : {1, position / 2, position}) {
            CHECK_STATUS(yuuka_dynamic_set(ctx.stream, dynamic, 0, uint32_t(replay)));
            CHECK_STATUS(yuuka_graph_replay(graph, ctx.stream, ctx.event));
            CHECK_STATUS(yuuka_event_wait(ctx.event));
            std::vector<float> replayed(size_t(heads) * head_dim);
            CHECK(download(ctx, out, replayed.data(), replayed.size() * sizeof(float)));
            std::vector<float> expected;
            reference_attention_dims(q, host_k, host_v, replay, 1, heads, kv_heads,
                                     head_dim, expected);
            CHECK(max_diff(replayed, expected) < tolerance);
        }
        yuuka_graph_destroy(graph);
        yuuka_buffer_free(dynamic);
    }
    yuuka_plan_destroy(plan);
    yuuka_buffer_free(k_pool);
    yuuka_buffer_free(v_pool);
    yuuka_buffer_free(table_buf);
    yuuka_buffer_free(q_buf);
    yuuka_buffer_free(out);
    yuuka_buffer_free(scores);
    std::printf("flash decode head_dim=%d position=%d dtype=%u graph=%d: ok (max diff %.3g)\n",
                head_dim, position, dtype, int(use_graph), diff);
    return 0;
}

} // namespace

int main() {
    context ctx;
    const int init = setup(ctx);
    if (init == 77) {
        std::fprintf(stderr, "SKIP: no HIP device\n");
        return 77;
    }
    if (init != 0) {
        teardown(ctx);
        return init;
    }

    const int32_t table[kBlocks] = {2, 0, 3, 1};
    std::vector<float> host_k(size_t(kCapacity) * kKVDim);
    std::vector<float> host_v(size_t(kCapacity) * kKVDim);
    for (size_t i = 0; i < host_k.size(); ++i) {
        host_k[i] = std::sin(0.13f * float(i)) + 0.25f * float(i % 7);
        host_v[i] = std::cos(0.07f * float(i)) - 0.1f * float(i % 5);
    }
    std::vector<float> q(size_t(kRows) * kHeads * 2 * kHeadDim);
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = std::sin(0.21f * float(i) + 0.3f);
    }

    yuuka_buffer * k_src = upload(ctx, host_k.data(), host_k.size() * sizeof(float));
    yuuka_buffer * v_src = upload(ctx, host_v.data(), host_v.size() * sizeof(float));
    yuuka_buffer * k_pool = upload(ctx, nullptr, host_k.size() * sizeof(float));
    yuuka_buffer * v_pool = upload(ctx, nullptr, host_v.size() * sizeof(float));
    yuuka_buffer * table_buf = upload(ctx, table, sizeof(table));
    yuuka_buffer * q_buf = upload(ctx, q.data(), q.size() * sizeof(float));
    yuuka_buffer * out = upload(ctx, nullptr, size_t(kRows) * kHeads * kHeadDim * sizeof(float));
    yuuka_buffer * scores = upload(ctx, nullptr, size_t(kHeads) * kCapacity * sizeof(float));
    CHECK(k_src && v_src && k_pool && v_pool && table_buf && q_buf && out && scores);

    // Paged prefill: write all rows through a permuted block table, then run
    // causal attention for every query row.
    yuuka_plan * prefill = nullptr;
    CHECK_STATUS(yuuka_plan_create(ctx.device, &prefill));
    {
        yuuka_op op{};
        op.code = YUUKA_OP_KV_WRITE;
        op.route = YUUKA_ROUTE_KV_WRITE_PAGED_BATCH;
        op.buf[0] = k_src;
        op.buf[1] = v_src;
        op.buf[2] = k_pool;
        op.buf[3] = v_pool;
        op.buf[4] = table_buf;
        op.n[0] = kKVDim;
        op.n[1] = kRows;
        op.u[0] = kBlockSize;
        op.u[1] = kCapacity;
        CHECK_STATUS(yuuka_plan_add(prefill, &op));
    }
    {
        yuuka_op op{};
        op.code = YUUKA_OP_ATTENTION_PREFILL;
        op.route = YUUKA_ROUTE_ATTENTION_PREFILL_PAGED;
        op.buf[0] = q_buf;
        op.buf[1] = k_pool;
        op.buf[2] = v_pool;
        op.buf[3] = out;
        op.buf[4] = table_buf;
        op.n[0] = kKVHeads;
        op.n[1] = kHeads;
        op.n[2] = kHeadDim;
        op.n[3] = kKVDim;
        op.n[4] = kRows;
        op.u[0] = kBlockSize;
        op.u[1] = kCapacity;
        op.f[0] = 1.0f / std::sqrt(float(kHeadDim));
        // The fixture geometry has no FP16 MMA kernel, so the plan requests the
        // tiled route explicitly instead of relying on a silent fallback.
        op.flags = YUUKA_OP_FLAG_PREFILL_ATTENTION_TILED;
        CHECK_STATUS(yuuka_plan_add(prefill, &op));
    }
    CHECK_STATUS(yuuka_plan_execute(prefill, ctx.stream, 0, 0, 1, ctx.event));
    CHECK_STATUS(yuuka_event_wait(ctx.event));
    std::vector<float> got(size_t(kRows) * kHeads * kHeadDim);
    CHECK(download(ctx, out, got.data(), got.size() * sizeof(float)));
    std::vector<float> want;
    reference_attention(q, host_k, host_v, table, 0, kRows, want);
    {
        const float diff = max_diff(got, want);
        if (diff >= 2e-4f) {
            std::fprintf(stderr, "prefill max diff %g\n", diff);
            for (int i = 0; i < 8; ++i) {
                std::fprintf(stderr, "  [%d] got %.6f want %.6f\n", i, got[size_t(i)], want[size_t(i)]);
            }
        }
        CHECK(diff < 2e-4f);
    }

    // Decode attention at position 7 against the same paged cache.
    const int decode_position = 7;
    {
        std::vector<float> decode_q(size_t(kHeads) * 2 * kHeadDim);
        for (size_t i = 0; i < decode_q.size(); ++i) {
            decode_q[i] = std::cos(0.17f * float(i) + 0.1f);
        }
        CHECK(yuuka_memcpy_h2d(q_buf, decode_q.data(), decode_q.size() * sizeof(float)) == YUUKA_OK);
        yuuka_plan * decode = nullptr;
        CHECK_STATUS(yuuka_plan_create(ctx.device, &decode));
        yuuka_op op{};
        op.code = YUUKA_OP_ATTENTION;
        op.route = YUUKA_ROUTE_ATTENTION_PAGED;
        op.buf[0] = q_buf;
        op.buf[1] = k_pool;
        op.buf[2] = v_pool;
        op.buf[3] = out;
        op.buf[4] = scores;
        op.buf[5] = table_buf;
        op.n[0] = kKVHeads;
        op.n[1] = kHeads;
        op.n[2] = kHeadDim;
        op.n[3] = kKVDim;
        op.n[4] = kCapacity;
        op.u[0] = kBlockSize;
        op.u[1] = kCapacity;
        op.f[0] = 1.0f / std::sqrt(float(kHeadDim));
        CHECK_STATUS(yuuka_plan_add(decode, &op));
        CHECK_STATUS(yuuka_plan_execute(decode, ctx.stream, 0, decode_position, 1, ctx.event));
        CHECK_STATUS(yuuka_event_wait(ctx.event));
        std::vector<float> decode_got(size_t(kHeads) * kHeadDim);
        CHECK(download(ctx, out, decode_got.data(), decode_got.size() * sizeof(float)));
        std::vector<float> decode_want;
        reference_attention(decode_q, host_k, host_v, table, decode_position, 1, decode_want);
        CHECK(max_diff(decode_got, decode_want) < 2e-4f);

        // Graph capture and replay with device-resident position updates.
        yuuka_buffer * dynamic = upload(ctx, nullptr, 2 * sizeof(int32_t));
        CHECK(dynamic != nullptr);
        yuuka_graph * graph = nullptr;
        CHECK_STATUS(yuuka_graph_create(decode, ctx.stream, dynamic, 1, &graph));
        for (int position : {1, 3, decode_position}) {
            CHECK_STATUS(yuuka_dynamic_set(ctx.stream, dynamic, 0, uint32_t(position)));
            CHECK_STATUS(yuuka_graph_replay(graph, ctx.stream, ctx.event));
            CHECK_STATUS(yuuka_event_wait(ctx.event));
            std::vector<float> replay(size_t(kHeads) * kHeadDim);
            CHECK(download(ctx, out, replay.data(), replay.size() * sizeof(float)));
            std::vector<float> expected;
            reference_attention(decode_q, host_k, host_v, table, position, 1, expected);
            CHECK(max_diff(replay, expected) < 2e-4f);
        }
        yuuka_graph_destroy(graph);
        yuuka_buffer_free(dynamic);
        yuuka_plan_destroy(decode);
    }

    // Legacy position-dependent ops cannot be captured; the ABI must report it
    // so the runtime can fall back.
    {
        yuuka_plan * legacy = nullptr;
        CHECK_STATUS(yuuka_plan_create(ctx.device, &legacy));
        yuuka_op op{};
        op.code = YUUKA_OP_ATTENTION;
        op.buf[0] = q_buf;
        op.buf[1] = k_pool;
        op.buf[2] = v_pool;
        op.buf[3] = out;
        op.buf[4] = scores;
        op.n[0] = kKVHeads;
        op.n[1] = kHeads;
        op.n[2] = kHeadDim;
        op.n[3] = kKVDim;
        op.u[0] = kCapacity;
        op.f[0] = 1.0f / std::sqrt(float(kHeadDim));
        CHECK_STATUS(yuuka_plan_add(legacy, &op));
        yuuka_buffer * dynamic = upload(ctx, nullptr, 2 * sizeof(int32_t));
        CHECK(dynamic != nullptr);
        yuuka_graph * graph = nullptr;
        const yuuka_status status = yuuka_graph_create(legacy, ctx.stream, dynamic, 1, &graph);
        CHECK(status == YUUKA_ERR_UNSUPPORTED);
        CHECK(graph == nullptr);
        yuuka_buffer_free(dynamic);
        yuuka_plan_destroy(legacy);
    }

    // Batch and prefill ops that read the host position must also be rejected,
    // not captured with a pinned position.
    {
        yuuka_buffer * dynamic = upload(ctx, nullptr, 2 * sizeof(int32_t));
        CHECK(dynamic != nullptr);
        CHECK(expect_graph_rejected(ctx, prefill, dynamic) == 0);

        yuuka_plan * rope = nullptr;
        CHECK_STATUS(yuuka_plan_create(ctx.device, &rope));
        {
            yuuka_op op{};
            op.code = YUUKA_OP_ROPE;
            op.route = YUUKA_ROUTE_ROPE_BATCH;
            op.buf[0] = q_buf;
            op.n[0] = kHeads;
            op.n[1] = 2 * kHeadDim;
            op.n[2] = kHeadDim;
            op.n[3] = kHeadDim;
            op.n[4] = kRows;
            op.n[5] = kHeads * 2 * kHeadDim;
            op.f[0] = 10000.0f;
            CHECK_STATUS(yuuka_plan_add(rope, &op));
        }
        CHECK(expect_graph_rejected(ctx, rope, dynamic) == 0);

        yuuka_plan * kv_write = nullptr;
        CHECK_STATUS(yuuka_plan_create(ctx.device, &kv_write));
        {
            yuuka_op op{};
            op.code = YUUKA_OP_KV_WRITE;
            op.route = YUUKA_ROUTE_KV_WRITE_BATCH;
            op.buf[0] = k_src;
            op.buf[1] = v_src;
            op.buf[2] = k_pool;
            op.buf[3] = v_pool;
            op.n[0] = kKVDim;
            op.n[1] = kRows;
            op.u[0] = kCapacity;
            CHECK_STATUS(yuuka_plan_add(kv_write, &op));
        }
        CHECK(expect_graph_rejected(ctx, kv_write, dynamic) == 0);

        yuuka_plan * attention = nullptr;
        CHECK_STATUS(yuuka_plan_create(ctx.device, &attention));
        {
            yuuka_op op{};
            op.code = YUUKA_OP_ATTENTION_PREFILL;
            op.buf[0] = q_buf;
            op.buf[1] = k_pool;
            op.buf[2] = v_pool;
            op.buf[3] = out;
            op.buf[4] = scores;
            op.n[0] = kKVHeads;
            op.n[1] = kHeads;
            op.n[2] = kHeadDim;
            op.n[3] = kKVDim;
            op.n[4] = kRows;
            op.u[0] = kCapacity;
            op.f[0] = 1.0f / std::sqrt(float(kHeadDim));
            CHECK_STATUS(yuuka_plan_add(attention, &op));
        }
        CHECK(expect_graph_rejected(ctx, attention, dynamic) == 0);

        yuuka_plan_destroy(attention);
        yuuka_plan_destroy(kv_write);
        yuuka_plan_destroy(rope);
        yuuka_buffer_free(dynamic);
    }

    // Device-to-device copy used for private prefix blocks.
    {
        std::vector<float> src(16), dst(16, -1.0f);
        for (size_t i = 0; i < src.size(); ++i) {
            src[i] = float(i) * 0.5f;
        }
        yuuka_buffer * a = upload(ctx, src.data(), src.size() * sizeof(float));
        yuuka_buffer * b = upload(ctx, dst.data(), dst.size() * sizeof(float));
        CHECK(a && b);
        CHECK_STATUS(yuuka_buffer_copy(ctx.stream, b, 4 * sizeof(float), a, 8 * sizeof(float),
                                       4 * sizeof(float), ctx.event));
        CHECK_STATUS(yuuka_event_wait(ctx.event));
        CHECK(download(ctx, b, dst.data(), dst.size() * sizeof(float)));
        for (int i = 0; i < 4; ++i) {
            CHECK(dst[size_t(4 + i)] == src[size_t(8 + i)]);
        }
        yuuka_buffer_free(a);
        yuuka_buffer_free(b);
    }

    // Non-sequential table correctness: write a single row through the table
    // and verify only the mapped physical row changed.
    {
        std::vector<float> k_check(size_t(kCapacity) * kKVDim);
        CHECK(download(ctx, k_pool, k_check.data(), k_check.size() * sizeof(float)));
        for (int p = 0; p < kRows; ++p) {
            const int r = physical_row(table, p);
            CHECK(k_check[size_t(r) * kKVDim] == host_k[size_t(p) * kKVDim]);
        }
    }

    if (test_gqa_attention_group4(ctx, 4, 2048, 16, 16, 2048 + 16) != 0) {
        teardown(ctx);
        return 1;
    }
    if (test_gqa_attention_group4(ctx, 64, 2048, 16, 16, 2048 + 16) != 0) {
        teardown(ctx);
        return 1;
    }
    if (test_gqa_attention_group4(ctx, 64, 2048, 16, 16, 2048 + 16, true) != 0) {
        teardown(ctx);
        return 1;
    }
    if (test_gqa_attention_group4(ctx, 4, 10, 1, 4, 16, false, 5) != 0) {
        teardown(ctx);
        return 1;
    }
    if (test_flash_decode_long(ctx, 64, 300, 320, YUUKA_DTYPE_F32, true) != 0) {
        teardown(ctx);
        return 1;
    }
    if (test_flash_decode_long(ctx, 256, 700, 704, YUUKA_DTYPE_F32, false) != 0) {
        teardown(ctx);
        return 1;
    }
    if (test_flash_decode_long(ctx, 256, 600, 640, YUUKA_DTYPE_F16, true) != 0) {
        teardown(ctx);
        return 1;
    }

    yuuka_plan_destroy(prefill);
    yuuka_buffer_free(k_src);
    yuuka_buffer_free(v_src);
    yuuka_buffer_free(k_pool);
    yuuka_buffer_free(v_pool);
    yuuka_buffer_free(table_buf);
    yuuka_buffer_free(q_buf);
    yuuka_buffer_free(out);
    yuuka_buffer_free(scores);
    teardown(ctx);
    std::printf("paged and graph tests passed\n");
    return 0;
}
