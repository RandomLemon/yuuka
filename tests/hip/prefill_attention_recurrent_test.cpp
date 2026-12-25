// Prefill attention and the recurrent path: norms, RoPE, embedding, paged
// KV, the dense and 8:1 sparse attention tiles, and the chunked recurrence.

#include "prefill_fixture.h"

namespace {



float silu(float x) { return x / (1.0f + std::exp(-x)); }


bool test_norm_and_rope(yuuka_device * device, yuuka_stream * stream, yuuka_event * event,
                        std::mt19937 & rng) {
    const int rows = 7, cols = 64, heads = 4, head_dim = 16, stride = 2 * head_dim;
    const int rot = 16;
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> src(rows * cols), weight(cols), dst(rows * cols);
    std::vector<float> hsrc(rows * heads * stride), hweight(head_dim);
    std::vector<float> hdst(rows * heads * stride);
    for (float & v : src) v = dist(rng);
    for (float & v : weight) v = dist(rng);
    for (float & v : hsrc) v = dist(rng);
    for (float & v : hweight) v = dist(rng);
    Buffer sb, wb, db, hsb, hwb, hdb;
    bool ok = alloc(device, sb, src.size() * 4) && alloc(device, wb, weight.size() * 4) &&
              alloc(device, db, dst.size() * 4) && alloc(device, hsb, hsrc.size() * 4) &&
              alloc(device, hwb, hweight.size() * 4) && alloc(device, hdb, hdst.size() * 4) &&
              upload_vec(sb, src) && upload_vec(wb, weight) &&
              upload_vec(hsb, hsrc) && upload_vec(hwb, hweight);
    yuuka_plan * plan = nullptr;
    const float eps = 1e-6f;
    if (ok) {
        ok = check_status(yuuka_plan_create(device, &plan), "plan create");
    }
    if (ok) {
        yuuka_op op{};
        op.code = YUUKA_OP_RMSNORM;
        op.route = YUUKA_ROUTE_RMSNORM_BATCH;
        op.buf[0] = sb.buf;
        op.buf[1] = wb.buf;
        op.buf[2] = db.buf;
        op.n[0] = cols;
        op.n[1] = rows;
        op.n[2] = cols;
        op.n[3] = cols;
        op.f[0] = eps;
        ok = check_status(yuuka_plan_add(plan, &op), "add rmsnorm batch");
    }
    if (ok) {
        yuuka_op op{};
        op.code = YUUKA_OP_RMSNORM_HEADS;
        op.route = YUUKA_ROUTE_RMSNORM_HEADS_BATCH;
        op.buf[0] = hsb.buf;
        op.buf[1] = hwb.buf;
        op.buf[2] = hdb.buf;
        op.n[0] = head_dim;
        op.n[1] = heads;
        op.n[2] = stride;
        op.n[3] = rows;
        op.f[0] = eps;
        ok = check_status(yuuka_plan_add(plan, &op), "add head norm batch");
    }
    if (ok) {
        yuuka_op op{};
        op.code = YUUKA_OP_ROPE;
        op.route = YUUKA_ROUTE_ROPE_BATCH;
        op.buf[0] = hdb.buf;
        op.n[0] = heads;
        op.n[1] = stride;
        op.n[2] = head_dim;
        op.n[3] = rot;
        op.n[4] = rows;
        op.n[5] = heads * stride;
        op.f[0] = 10000.0f;
        ok = check_status(yuuka_plan_add(plan, &op), "add rope batch");
    }
    if (ok) {
        ok = execute(plan, stream, event, 3);
    }
    ok = ok && download_vec(db, dst) && download_vec(hdb, hdst);
    if (ok) {
        for (int r = 0; r < rows; ++r) {
            float sum = 0;
            for (int i = 0; i < cols; ++i) sum += src[r * cols + i] * src[r * cols + i];
            const float scale = 1.0f / std::sqrt(sum / cols + eps);
            for (int i = 0; i < cols; ++i) {
                const float expected = src[r * cols + i] * scale * weight[i];
                if (std::fabs(dst[r * cols + i] - expected) > 1e-5f) {
                    std::fprintf(stderr, "rmsnorm batch mismatch\n");
                    ok = false;
                }
            }
        }
    }
    if (ok) {
        for (int r = 0; r < rows; ++r) {
            for (int h = 0; h < heads; ++h) {
                const int base = r * heads * stride + h * stride;
                float sum = 0;
                for (int i = 0; i < head_dim; ++i) sum += hsrc[base + i] * hsrc[base + i];
                const float nscale = 1.0f / std::sqrt(sum / head_dim + eps);
                for (int i = 0; i < head_dim; ++i) {
                    hdst[base + i] = hsrc[base + i] * nscale * hweight[i];
                }
                const float theta_base = float(3 + r);
                for (int i = 0; i < rot / 2; ++i) {
                    const float theta = theta_base * std::pow(10000.0f, -2.0f * i / rot);
                    const float c = std::cos(theta), s = std::sin(theta);
                    const float x0 = hdst[base + i];
                    const float x1 = hdst[base + i + rot / 2];
                    hdst[base + i] = x0 * c - x1 * s;
                    hdst[base + i + rot / 2] = x0 * s + x1 * c;
                }
            }
        }
        std::vector<float> got(rows * heads * stride);
        ok = download_vec(hdb, got);
        double max_abs = 0;
        if (ok) {
            for (size_t i = 0; i < got.size(); ++i) {
                max_abs = std::max(max_abs, double(std::fabs(got[i] - hdst[i])));
                if (std::fabs(got[i] - hdst[i]) > 1e-4f * (1.0f + std::fabs(hdst[i]))) {
                    ok = false;
                    break;
                }
            }
        }
        std::printf("batch norm + RoPE: %s (max abs %.3g)\n", ok ? "ok" : "FAILED", max_abs);
    }
    if (plan != nullptr) yuuka_plan_destroy(plan);
    release(hdb);
    release(hwb);
    release(hsb);
    release(db);
    release(wb);
    release(sb);
    return ok;
}


bool test_embedding_and_kv(yuuka_device * device, yuuka_stream * stream, yuuka_event * event,
                           std::mt19937 & rng) {
    const int rows = 5, cols = 64, vocab = 8, capacity = 12, kv_dim = 32;
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> table(size_t(vocab * cols));
    for (float & v : table) v = dist(rng);
    std::vector<int32_t> tokens = {3, 0, 7, 1, 3};
    std::vector<float> k(size_t(rows * kv_dim)), v(size_t(rows * kv_dim));
    for (float & x : k) x = dist(rng);
    for (float & x : v) x = dist(rng);
    Buffer tb, tk, ob, kb, vb, kc, vc;
    bool ok = alloc(device, tb, table.size() * 4) && alloc(device, tk, tokens.size() * 4) &&
              alloc(device, ob, size_t(rows * cols) * 4) && alloc(device, kb, k.size() * 4) &&
              alloc(device, vb, v.size() * 4) && alloc(device, kc, size_t(capacity * kv_dim) * 4) &&
              alloc(device, vc, size_t(capacity * kv_dim) * 4) && upload_vec(tb, table) &&
              upload_vec(tk, tokens) && upload_vec(kb, k) && upload_vec(vb, v);
    yuuka_plan * plan = nullptr;
    if (ok) ok = check_status(yuuka_plan_create(device, &plan), "plan create");
    if (ok) {
        yuuka_op op{};
        op.code = YUUKA_OP_EMBEDDING;
        op.route = YUUKA_ROUTE_EMBEDDING_BATCH;
        op.buf[0] = tb.buf;
        op.buf[1] = ob.buf;
        op.buf[2] = tk.buf;
        op.n[0] = cols;
        op.n[1] = rows;
        op.n[2] = cols * 4;
        op.n[3] = vocab;
        op.u[0] = YUUKA_DTYPE_F32;
        ok = check_status(yuuka_plan_add(plan, &op), "add embedding batch");
    }
    if (ok) {
        yuuka_op op{};
        op.code = YUUKA_OP_KV_WRITE;
        op.route = YUUKA_ROUTE_KV_WRITE_BATCH;
        op.buf[0] = kb.buf;
        op.buf[1] = vb.buf;
        op.buf[2] = kc.buf;
        op.buf[3] = vc.buf;
        op.n[0] = kv_dim;
        op.n[1] = rows;
        op.u[0] = capacity;
        ok = check_status(yuuka_plan_add(plan, &op), "add kv batch");
    }
    if (ok) ok = execute(plan, stream, event, 4);
    std::vector<float> got_emb(size_t(rows * cols)), got_k(size_t(capacity * kv_dim)),
        got_v(size_t(capacity * kv_dim));
    ok = ok && download_vec(ob, got_emb) && download_vec(kc, got_k) && download_vec(vc, got_v);
    if (ok) {
        for (int r = 0; r < rows && ok; ++r) {
            for (int i = 0; i < cols; ++i) {
                if (got_emb[size_t(r * cols + i)] != table[size_t(tokens[r] * cols + i)]) {
                    std::fprintf(stderr, "embedding batch mismatch\n");
                    ok = false;
                    break;
                }
            }
        }
        for (int r = 0; r < rows && ok; ++r) {
            for (int i = 0; i < kv_dim; ++i) {
                if (got_k[size_t((4 + r) * kv_dim + i)] != k[size_t(r * kv_dim + i)] ||
                    got_v[size_t((4 + r) * kv_dim + i)] != v[size_t(r * kv_dim + i)]) {
                    std::fprintf(stderr, "kv batch mismatch\n");
                    ok = false;
                    break;
                }
            }
        }
        std::printf("batch embedding + KV write: %s\n", ok ? "ok" : "FAILED");
    }
    if (plan != nullptr) yuuka_plan_destroy(plan);
    release(vc);
    release(kc);
    release(vb);
    release(kb);
    release(ob);
    release(tk);
    release(tb);
    return ok;
}


bool test_attention_prefill(yuuka_device * device, yuuka_stream * stream,
                            yuuka_event * event, std::mt19937 & rng) {
    const int heads = 4, kv_heads = 2, head_dim = 16, kv_dim = kv_heads * head_dim;
    const int capacity = 24, position = 5, rows = 9;
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> q(size_t(rows * heads * 2 * head_dim));
    std::vector<float> kc(size_t(capacity * kv_dim)), vc(size_t(capacity * kv_dim));
    for (float & v : q) v = dist(rng);
    for (float & v : kc) v = dist(rng);
    for (float & v : vc) v = dist(rng);
    const float scale = 1.0f / std::sqrt(float(head_dim));
    Buffer qb, kb, vb, ob;
    bool ok = alloc(device, qb, q.size() * 4) && alloc(device, kb, kc.size() * 4) &&
              alloc(device, vb, vc.size() * 4) && alloc(device, ob, size_t(rows * heads * head_dim) * 4) &&
              upload_vec(qb, q) && upload_vec(kb, kc) && upload_vec(vb, vc);
    yuuka_plan * plan = nullptr;
    if (ok) ok = check_status(yuuka_plan_create(device, &plan), "plan create");
    if (ok) {
        yuuka_op op{};
        op.code = YUUKA_OP_ATTENTION_PREFILL;
        op.buf[0] = qb.buf;
        op.buf[1] = kb.buf;
        op.buf[2] = vb.buf;
        op.buf[3] = ob.buf;
        op.n[0] = kv_heads;
        op.n[1] = heads;
        op.n[2] = head_dim;
        op.n[3] = kv_dim;
        op.n[4] = rows;
        op.u[0] = capacity;
        op.f[0] = scale;
        ok = check_status(yuuka_plan_add(plan, &op), "add attention prefill");
    }
    if (ok) ok = execute(plan, stream, event, position);
    std::vector<float> got(size_t(rows * heads * head_dim));
    ok = ok && download_vec(ob, got);
    if (ok) {
        double max_abs = 0;
        for (int r = 0; r < rows && ok; ++r) {
            const int pos = position + r;
            for (int h = 0; h < heads; ++h) {
                const int kvh = h / (heads / kv_heads);
                const float * qp = q.data() + size_t(r * heads + h) * 2 * head_dim;
                std::vector<float> scores(pos + 1);
                float max_s = -INFINITY;
                for (int p = 0; p <= pos; ++p) {
                    float dot = 0;
                    for (int d = 0; d < head_dim; ++d) {
                        dot += qp[d] * kc[size_t(p * kv_dim + kvh * head_dim + d)];
                    }
                    scores[p] = dot * scale;
                    max_s = std::max(max_s, scores[p]);
                }
                float total = 0;
                for (float & s : scores) {
                    s = std::exp(s - max_s);
                    total += s;
                }
                for (int d = 0; d < head_dim; ++d) {
                    float value = 0;
                    for (int p = 0; p <= pos; ++p) {
                        value += scores[p] / total * vc[size_t(p * kv_dim + kvh * head_dim + d)];
                    }
                    const float gate = qp[head_dim + d];
                    value *= 1.0f / (1.0f + std::exp(-gate));
                    const float actual = got[size_t((r * heads + h) * head_dim + d)];
                    max_abs = std::max(max_abs, double(std::fabs(actual - value)));
                    if (std::fabs(actual - value) > 2e-4f * (1.0f + std::fabs(value))) {
                        std::fprintf(stderr, "attention prefill mismatch [%d,%d,%d]: %.6f vs %.6f\n",
                                     r, h, d, actual, value);
                        ok = false;
                        break;
                    }
                }
                if (!ok) break;
            }
        }
        std::printf("flash attention prefill: %s (max abs %.3g)\n", ok ? "ok" : "FAILED", max_abs);
    }
    if (plan != nullptr) yuuka_plan_destroy(plan);
    release(ob);
    release(vb);
    release(kb);
    release(qb);
    return ok;
}


// Compare tiled and WMMA attention to a CPU oracle over the same stored KV.
bool test_attention_prefill_mma(yuuka_device * device, yuuka_stream * stream,
                                yuuka_event * event, std::mt19937 & rng,
                                yuuka_dtype dtype = YUUKA_DTYPE_F32, int head_dim = 256,
                                bool dense = false, int position = 0, int rows = 64) {
    const int heads = 16, kv_heads = 4, block_size = 16;
    const int kv_dim = kv_heads * head_dim;
    const int query_width = dense ? head_dim : 2 * head_dim;
    const int blocks = (position + rows + block_size - 1) / block_size + 1;
    const int capacity = blocks * block_size;
    const bool packed = dtype == YUUKA_DTYPE_Q8_0;
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> q(size_t(rows) * heads * query_width);
    std::vector<float> kc(size_t(capacity) * kv_dim), vc(size_t(capacity) * kv_dim);
    for (float & x : q) x = dist(rng);
    for (float & x : kc) x = dist(rng);
    for (float & x : vc) x = dist(rng);
    const float scale = 1.0f / std::sqrt(float(head_dim));
    // Permute the block order so a kernel that ignores the table disagrees.
    std::vector<int32_t> block_table(static_cast<size_t>(blocks), 0);
    for (int i = 0; i < blocks; ++i) block_table[size_t(i)] = blocks - 1 - i;
    std::vector<float> pk(kc.size()), pv(vc.size());
    std::vector<uint8_t> q8k, q8v;
    if (packed) {
        q8k = pack_weights(dtype, rng, kv_dim, capacity);
        q8v = pack_weights(dtype, rng, kv_dim, capacity);
    }
    const auto decode_pool_row = [kv_dim](uint8_t * source, float * decoded) {
        for (int c = 0; c < kv_dim; c += 32) {
            uint8_t * block = source + (c / 32) * 34;
            put_half(block, 0.002f * float(1 + c / 32 % 5));
            const float d = half_to_float(uint16_t(block[0] | block[1] << 8));
            for (int j = 0; j < 32; ++j) decoded[c + j] = d * int8_t(block[2 + j]);
        }
    };
    for (int r = 0; r < capacity; ++r) {
        const size_t dst = size_t(block_table[r / block_size]) * block_size + r % block_size;
        if (packed) {
            const size_t offset = dst * row_bytes(dtype, kv_dim);
            decode_pool_row(q8k.data() + offset, kc.data() + size_t(r) * kv_dim);
            decode_pool_row(q8v.data() + offset, vc.data() + size_t(r) * kv_dim);
        } else {
            std::memcpy(pk.data() + dst * kv_dim, kc.data() + size_t(r) * kv_dim, size_t(kv_dim) * 4);
            std::memcpy(pv.data() + dst * kv_dim, vc.data() + size_t(r) * kv_dim, size_t(kv_dim) * 4);
        }
    }
    const size_t pool_bytes = capacity * row_bytes(dtype, kv_dim);
    const void * key_data = packed ? static_cast<const void *>(q8k.data()) : pk.data();
    const void * value_data = packed ? static_cast<const void *>(q8v.data()) : pv.data();
    Buffer qb, kb, vb, ob, tb, ot;
    bool ok = alloc(device, qb, q.size() * 4) && alloc(device, kb, pool_bytes) &&
              alloc(device, vb, pool_bytes) &&
              alloc(device, ob, size_t(rows) * heads * head_dim * 4) &&
              alloc(device, ot, size_t(rows) * heads * head_dim * 4) &&
              alloc(device, tb, block_table.size() * 4) && upload_vec(qb, q) &&
              check_status(yuuka_memcpy_h2d(kb.buf, key_data, pool_bytes), "upload attention keys") &&
              check_status(yuuka_memcpy_h2d(vb.buf, value_data, pool_bytes), "upload attention values") &&
              upload_vec(tb, block_table);
    std::vector<float> got(size_t(rows) * heads * head_dim);
    std::vector<float> got_tiled(size_t(rows) * heads * head_dim);
    std::vector<float> again(size_t(rows) * heads * head_dim);
    for (int pass = 0; pass < 2 && ok; ++pass) {
        yuuka_plan * plan = nullptr;
        ok = check_status(yuuka_plan_create(device, &plan), "plan create");
        if (ok) {
            yuuka_op op{};
            op.code = YUUKA_OP_ATTENTION_PREFILL;
            op.route = YUUKA_ROUTE_ATTENTION_PREFILL_PAGED;
            op.buf[0] = qb.buf;
            op.buf[1] = kb.buf;
            op.buf[2] = vb.buf;
            op.buf[3] = ob.buf;
            op.buf[4] = tb.buf;
            op.n[0] = kv_heads;
            op.n[1] = heads;
            op.n[2] = head_dim;
            op.n[3] = kv_dim;
            op.n[4] = rows;
            op.u[0] = block_size;
            op.u[1] = capacity;
            op.u[2] = dtype;
            op.u[3] = dense;
            op.f[0] = scale;
            ok = check_status(yuuka_plan_add(plan, &op), "add attention prefill mma");
            if (ok) {
                op.buf[3] = ot.buf;
                op.flags = YUUKA_OP_FLAG_PREFILL_ATTENTION_TILED;
                ok = check_status(yuuka_plan_add(plan, &op), "add attention prefill tiled");
            }
        }
        if (ok) ok = execute(plan, stream, event, position);
        if (ok) {
            ok = download_vec(ob, pass == 0 ? got : again) && download_vec(ot, got_tiled);
        }
        if (plan != nullptr) yuuka_plan_destroy(plan);
    }
    if (ok) {
        double max_abs = 0.0;
        double max_tiled = 0.0;
        for (int r = 0; r < rows && ok; ++r) {
            const int pos = position + r;
            for (int h = 0; h < heads && ok; ++h) {
                const int kvh = h / (heads / kv_heads);
                const float * qp = q.data() + size_t(r * heads + h) * query_width;
                std::vector<float> scores(size_t(pos + 1));
                float max_s = -INFINITY;
                for (int p = 0; p <= pos; ++p) {
                    float dot = 0;
                    for (int d = 0; d < head_dim; ++d) {
                        dot += qp[d] * kc[size_t(p * kv_dim + kvh * head_dim + d)];
                    }
                    scores[size_t(p)] = dot * scale;
                    max_s = std::max(max_s, scores[size_t(p)]);
                }
                float total = 0;
                for (float & x : scores) {
                    x = std::exp(x - max_s);
                    total += x;
                }
                for (int d = 0; d < head_dim; ++d) {
                    float value = 0;
                    for (int p = 0; p <= pos; ++p) {
                        value += scores[size_t(p)] / total * vc[size_t(p * kv_dim + kvh * head_dim + d)];
                    }
                    if (!dense) value /= 1.0f + std::exp(-qp[head_dim + d]);
                    const size_t idx = size_t(r * heads + h) * head_dim + d;
                    max_abs = std::max(max_abs, double(std::fabs(got[idx] - value)));
                    max_tiled = std::max(max_tiled, double(std::fabs(got[idx] - got_tiled[idx])));
                    const float tolerance = 5e-3f * (1.0f + std::fabs(value));
                    if (!std::isfinite(got[idx]) || !std::isfinite(got_tiled[idx]) ||
                        std::fabs(got[idx] - value) > tolerance ||
                        std::fabs(got[idx] - got_tiled[idx]) > tolerance) {
                        std::fprintf(stderr, "attention mma mismatch [%d,%d,%d]: %.6f vs %.6f\n",
                                     r, h, d, got[idx], value);
                        ok = false;
                        break;
                    }
                    if (got[idx] != again[idx]) {
                        std::fprintf(stderr, "attention mma not reproducible [%d,%d,%d]\n", r, h, d);
                        ok = false;
                        break;
                    }
                }
            }
        }
        std::printf("mma attention dtype=%u width=%d dense=%d rows=%d position=%d: %s "
                    "(max abs vs CPU %.3g, vs tiled %.3g)\n",
                    dtype, head_dim, dense, rows, position, ok ? "ok" : "FAILED", max_abs, max_tiled);
    }
    release(tb);
    release(ot);
    release(ob);
    release(vb);
    release(kb);
    release(qb);
    return ok;
}


// test_attention_prefill_mma_gqa exercises the 8:1 grouped-head WMMA path on
// the qwen35moe geometry: 16 query heads, 2 physical KV heads, width 256, F16
// pool. The query chunk is not a multiple of the 16-row tile and starts at a
// nonzero position. A second op reads the last query row through the crop
// displacement the final chunk uses. K and V are rounded to half once, and the
// CPU reference reads exactly those stored values.
bool test_attention_prefill_mma_gqa(yuuka_device * device, yuuka_stream * stream,
                                    yuuka_event * event, std::mt19937 & rng) {
    constexpr int heads = 16, kv_heads = 2, head_dim = 256;
    constexpr int kv_dim = kv_heads * head_dim;
    constexpr int block_size = 16, capacity = 288, position = 220, rows = 37;
    const int blocks = (capacity + block_size - 1) / block_size;
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> q(size_t(rows) * heads * 2 * head_dim);
    for (float & x : q) x = dist(rng);
    std::vector<uint16_t> key(size_t(capacity) * kv_dim), value(key.size());
    for (uint16_t & x : key) x = float_to_half(dist(rng));
    for (uint16_t & x : value) x = float_to_half(dist(rng));
    const float scale = 1.0f / std::sqrt(float(head_dim));
    std::vector<int32_t> block_table(static_cast<size_t>(blocks), 0);
    for (int i = 0; i < blocks; ++i) block_table[size_t(i)] = blocks - 1 - i;
    std::vector<uint16_t> pk(key.size()), pv(value.size());
    for (int r = 0; r < capacity; ++r) {
        const int64_t dst = int64_t(block_table[size_t(r / block_size)]) * block_size +
                            (r % block_size);
        std::memcpy(&pk[size_t(dst) * kv_dim], &key[size_t(r) * kv_dim],
                    size_t(kv_dim) * sizeof(uint16_t));
        std::memcpy(&pv[size_t(dst) * kv_dim], &value[size_t(r) * kv_dim],
                    size_t(kv_dim) * sizeof(uint16_t));
    }
    Buffer qb, kb, vb, ob, tb, ot;
    bool ok = alloc(device, qb, q.size() * 4) && alloc(device, kb, pk.size() * 2) &&
              alloc(device, vb, pv.size() * 2) &&
              alloc(device, ob, size_t(rows) * heads * head_dim * 4) &&
              alloc(device, ot, size_t(heads) * head_dim * 4) &&
              alloc(device, tb, block_table.size() * 4) && upload_vec(qb, q) &&
              upload_vec(kb, pk) && upload_vec(vb, pv) && upload_vec(tb, block_table);
    std::vector<float> got(size_t(rows) * heads * head_dim);
    std::vector<float> again(got.size());
    std::vector<float> got_last(size_t(heads) * head_dim);
    std::vector<float> again_last(got_last.size());
    for (int pass = 0; pass < 2 && ok; ++pass) {
        yuuka_plan * plan = nullptr;
        ok = check_status(yuuka_plan_create(device, &plan), "gqa attention plan create");
        if (ok) {
            yuuka_op op{};
            op.code = YUUKA_OP_ATTENTION_PREFILL;
            op.route = YUUKA_ROUTE_ATTENTION_PREFILL_PAGED;
            op.buf[0] = qb.buf;
            op.buf[1] = kb.buf;
            op.buf[2] = vb.buf;
            op.buf[3] = ob.buf;
            op.buf[4] = tb.buf;
            op.n[0] = kv_heads;
            op.n[1] = heads;
            op.n[2] = head_dim;
            op.n[3] = kv_dim;
            op.n[4] = rows;
            op.u[0] = block_size;
            op.u[1] = capacity;
            op.u[2] = YUUKA_DTYPE_F16;
            op.f[0] = scale;
            ok = check_status(yuuka_plan_add(plan, &op), "add gqa attention prefill mma");
            if (ok) {
                op.buf[3] = ot.buf;
                op.off[0] = uint64_t(rows - 1) * uint64_t(heads) * 2 *
                            uint64_t(head_dim) * sizeof(float);
                op.n[4] = 1;
                op.n[5] = rows - 1;
                ok = check_status(yuuka_plan_add(plan, &op), "add displaced gqa attention");
            }
        }
        if (ok) ok = execute(plan, stream, event, position);
        if (ok) {
            ok = download_vec(ob, pass == 0 ? got : again) &&
                 download_vec(ot, pass == 0 ? got_last : again_last);
        }
        if (plan != nullptr) yuuka_plan_destroy(plan);
    }
    if (ok) {
        std::vector<float> scores(size_t(position + rows));
        auto check_row = [&](int r, const float * out, size_t out_base,
                             const char * what) {
            const int pos = position + r;
            for (int h = 0; h < heads && ok; ++h) {
                const int kvh = h / (heads / kv_heads);
                const float * qp = q.data() + size_t(r * heads + h) * 2 * head_dim;
                float max_s = -INFINITY;
                for (int p = 0; p <= pos; ++p) {
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; ++d) {
                        dot += qp[d] * half_to_float(
                            key[size_t(p * kv_dim + kvh * head_dim + d)]);
                    }
                    scores[size_t(p)] = dot * scale;
                    max_s = std::max(max_s, scores[size_t(p)]);
                }
                float total = 0.0f;
                for (int p = 0; p <= pos; ++p) {
                    scores[size_t(p)] = std::exp(scores[size_t(p)] - max_s);
                    total += scores[size_t(p)];
                }
                for (int d = 0; d < head_dim; ++d) {
                    float want = 0.0f;
                    for (int p = 0; p <= pos; ++p) {
                        want += scores[size_t(p)] / total *
                                half_to_float(value[size_t(p * kv_dim +
                                                            kvh * head_dim + d)]);
                    }
                    want *= 1.0f / (1.0f + std::exp(-qp[head_dim + d]));
                    const float have = out[out_base + size_t(h * head_dim + d)];
                    if (!std::isfinite(have) ||
                        std::fabs(have - want) > 5e-3f * (1.0f + std::fabs(want))) {
                        std::fprintf(stderr,
                                     "gqa mma %s mismatch row %d head %d dim %d: %.6f vs %.6f\n",
                                     what, r, h, d, have, want);
                        ok = false;
                        break;
                    }
                }
            }
        };
        for (int r = 0; r < rows && ok; ++r) {
            check_row(r, got.data(), size_t(r * heads) * head_dim, "chunk");
        }
        check_row(rows - 1, got_last.data(), 0, "displaced");
        if (got != again || got_last != again_last) {
            std::fprintf(stderr, "gqa mma attention is not reproducible\n");
            ok = false;
        }
    }
    std::printf("gqa 8:1 mma attention prefill: %s\n", ok ? "ok" : "FAILED");
    release(tb);
    release(ot);
    release(ob);
    release(vb);
    release(kb);
    release(qb);
    return ok;
}


bool test_attention_prefill_split(yuuka_device * device, yuuka_stream * stream,
                                  yuuka_event * event, std::mt19937 & rng,
                                  int position, int rows = 17, int auto_splits = -1,
                                  yuuka_dtype dtype = YUUKA_DTYPE_F16) {
    constexpr int heads = 16, kv_heads = 4, head_dim = 256;
    constexpr int kv_dim = kv_heads * head_dim, block_size = 16;
    const int capacity = position + rows;
    const int blocks = (capacity + block_size - 1) / block_size;
    const size_t outputs = rows * heads * head_dim;
    const size_t scratch_bytes = rows * heads * (4 * (head_dim + 2) + 1) * sizeof(float);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> query(2 * outputs);
    for (float & x : query) x = dist(rng);
    const int pool_rows = blocks * block_size;
    const size_t pool_bytes = pool_rows * row_bytes(dtype, kv_dim);
    std::vector<uint8_t> key(pool_bytes), value(pool_bytes);
    if (dtype == YUUKA_DTYPE_F16) {
        for (size_t i = 0; i < pool_bytes; i += 2) put_half(key.data() + i, dist(rng));
        for (size_t i = 0; i < pool_bytes; i += 2) put_half(value.data() + i, dist(rng));
    } else {
        key = pack_weights(dtype, rng, kv_dim, pool_rows);
        value = pack_weights(dtype, rng, kv_dim, pool_rows);
    }
    std::vector<int32_t> table(static_cast<size_t>(blocks));
    for (int i = 0; i < blocks; ++i) table[i] = blocks - i - 1;
    Buffer qb, kb, vb, ob, tb, sb, short_scratch;
    bool ok = alloc(device, qb, query.size() * sizeof(float)) &&
              alloc(device, kb, key.size()) &&
              alloc(device, vb, value.size()) &&
              alloc(device, ob, outputs * sizeof(float)) &&
              alloc(device, tb, table.size() * sizeof(int32_t)) &&
              alloc(device, sb, scratch_bytes) &&
              alloc(device, short_scratch, scratch_bytes - 1) &&
              upload_vec(qb, query) && upload_vec(kb, key) && upload_vec(vb, value) &&
              upload_vec(tb, table);
    const auto run = [&](uint32_t flag, std::vector<float> & out, bool bind_auto = false) {
        yuuka_plan * plan = nullptr;
        if (!check_status(yuuka_plan_create(device, &plan), "split attention plan")) return false;
        yuuka_op op{};
        op.code = YUUKA_OP_ATTENTION_PREFILL;
        op.route = YUUKA_ROUTE_ATTENTION_PREFILL_PAGED;
        op.flags = flag;
        op.buf[0] = qb.buf;
        op.buf[1] = kb.buf;
        op.buf[2] = vb.buf;
        op.buf[3] = ob.buf;
        op.buf[4] = tb.buf;
        op.n[0] = kv_heads;
        op.n[1] = heads;
        op.n[2] = head_dim;
        op.n[3] = kv_dim;
        op.n[4] = rows;
        op.u[0] = block_size;
        op.u[1] = capacity;
        op.u[2] = dtype;
        op.f[0] = 1.0f / std::sqrt(float(head_dim));
        bool success = true;
        if (flag != 0) {
            success = yuuka_plan_add(plan, &op) == YUUKA_ERR_INVALID_ARGUMENT;
            op.buf[6] = short_scratch.buf;
            success = success && yuuka_plan_add(plan, &op) == YUUKA_ERR_INVALID_ARGUMENT;
            op.buf[6] = sb.buf;
            op.off[6] = 1;
            success = success && yuuka_plan_add(plan, &op) == YUUKA_ERR_INVALID_ARGUMENT;
            op.off[6] = 0;
        } else if (bind_auto) {
            op.buf[6] = sb.buf;
        }
        success = success && check_status(yuuka_plan_add(plan, &op), "add split attention") &&
            execute(plan, stream, event, position) && download_vec(ob, out);
        if (success && flag == YUUKA_OP_FLAG_PREFILL_SPLIT_4 && position == 0) {
            float empty[head_dim + 2] = {};
            success = check_status(yuuka_memcpy_d2h(empty, sb.buf, sizeof(empty)), "empty attention partial") &&
                empty[0] == -INFINITY;
            for (int i = 1; i < head_dim + 2; ++i) success = success && empty[i] == 0.0f;
        }
        yuuka_plan_destroy(plan);
        return success;
    };
    std::vector<float> control(outputs), got(outputs);
    if (auto_splits >= 0) {
        // ABI 54 requires the plan op to carry the explicit split flag; zero is
        // the single-pass route, not an automatic policy lookup.
        const uint32_t flag = auto_splits == 4 ? YUUKA_OP_FLAG_PREFILL_SPLIT_4 : 0;
        ok = ok && run(flag, control) && run(flag, got, true) && got == control;
        std::printf("explicit split attention dtype=%u rows=%d position=%d splits=%d: %s\n",
                    dtype, rows, position, auto_splits, ok ? "ok" : "FAILED");
    } else {
        std::vector<float> repeated(outputs);
        ok = ok && run(0, control);
        int splits = 1;
        for (uint32_t flag : {YUUKA_OP_FLAG_PREFILL_SPLIT_1, YUUKA_OP_FLAG_PREFILL_SPLIT_2,
                              YUUKA_OP_FLAG_PREFILL_SPLIT_4}) {
            if (!ok) break;
            ok = run(flag, got) && run(flag, repeated) && got == repeated;
            double max_abs = 0.0;
            for (size_t i = 0; i < outputs && ok; ++i) {
                const double diff = std::fabs(double(got[i]) - control[i]);
                ok = std::isfinite(diff) && diff <= 5e-3 * (1.0 + std::fabs(control[i]));
                max_abs = std::max(diff, max_abs);
            }
            std::printf("split attention dtype=%u position=%d splits=%d: %s (max abs %.3g)\n",
                        dtype, position, splits, ok ? "ok" : "FAILED", max_abs);
            splits *= 2;
        }
    }
    for (Buffer * buf : {&qb, &kb, &vb, &ob, &tb, &sb, &short_scratch}) release(*buf);
    return ok;
}


// test_recurrent_rowsplit_exact compares the P5.4 fused row-split route
// against the prepared split-register route bitwise over full and partial
// windows, gate modes, and non-zero carried state.
bool test_recurrent_rowsplit_exact(yuuka_device * device, yuuka_stream * stream,
                                   yuuka_event * event, std::mt19937 & rng,
                                   int rows, int groups, int heads, int state,
                                   uint32_t gate_mode) {
    const int kernel = 4;
    const int inner = heads * state;
    const int key_dim = groups * state;
    const int conv_dim = 2 * key_dim + inner;
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> qkv(size_t(rows * conv_dim)), z(size_t(rows * inner));
    std::vector<float> alpha(size_t(rows * heads)), beta(size_t(rows * heads));
    std::vector<float> conv_w(size_t(conv_dim * kernel)), dt(heads), a(heads), norm(state);
    for (float & v : qkv) v = dist(rng);
    for (float & v : z) v = dist(rng);
    for (float & v : alpha) v = dist(rng);
    for (float & v : beta) v = dist(rng);
    for (float & v : conv_w) v = dist(rng);
    for (float & v : dt) v = dist(rng) * 0.1f;
    for (float & v : a) v = -std::fabs(dist(rng)) - 0.05f;
    for (float & v : norm) v = dist(rng);
    std::vector<float> conv_state0(size_t(conv_dim * (kernel - 1)));
    std::vector<float> rec_state0(size_t(heads * state * state));
    for (float & v : conv_state0) v = dist(rng);
    for (float & v : rec_state0) v = dist(rng);

    Buffer qb, zb, ab, bb, cwb, dtb, avb, nb;
    bool ok = alloc(device, qb, qkv.size() * 4) && alloc(device, zb, z.size() * 4) &&
              alloc(device, ab, alpha.size() * 4) && alloc(device, bb, beta.size() * 4) &&
              alloc(device, cwb, conv_w.size() * 4) && alloc(device, dtb, dt.size() * 4) &&
              alloc(device, avb, a.size() * 4) && alloc(device, nb, norm.size() * 4) &&
              upload_vec(qb, qkv) && upload_vec(zb, z) && upload_vec(ab, alpha) &&
              upload_vec(bb, beta) && upload_vec(cwb, conv_w) && upload_vec(dtb, dt) &&
              upload_vec(avb, a) && upload_vec(nb, norm);

    const auto run_arm = [&](bool rowsplit, std::vector<float> & out_values,
                             std::vector<float> & conv_values,
                             std::vector<float> & conv_state_values,
                             std::vector<float> & rec_state_values) {
        Buffer csb, rsb, convb, ob, pb;
        const size_t prepared_width = size_t(conv_dim - inner + 2 * heads);
        bool arm_ok = alloc(device, csb, conv_state0.size() * 4) &&
                      alloc(device, rsb, rec_state0.size() * 4) &&
                      alloc(device, convb, qkv.size() * 4) &&
                      alloc(device, ob, z.size() * 4) &&
                      (rowsplit || alloc(device, pb, size_t(rows) * prepared_width * 4)) &&
                      upload_vec(csb, conv_state0) && upload_vec(rsb, rec_state0);
        yuuka_plan * plan = nullptr;
        if (arm_ok) {
            arm_ok = check_status(yuuka_plan_create(device, &plan), "plan create");
        }
        if (arm_ok) {
            yuuka_op op{};
            op.code = YUUKA_OP_RECURRENT_CHUNK;
            op.buf[0] = csb.buf;
            op.buf[1] = rsb.buf;
            op.buf[2] = qb.buf;
            op.buf[3] = zb.buf;
            op.buf[4] = ab.buf;
            op.buf[5] = bb.buf;
            op.buf[6] = cwb.buf;
            op.buf[7] = dtb.buf;
            op.buf[8] = avb.buf;
            op.buf[9] = nb.buf;
            op.buf[10] = ob.buf;
            op.buf[11] = convb.buf;
            op.n[0] = rows;
            op.n[1] = groups;
            op.n[2] = heads;
            op.n[3] = state;
            op.n[4] = conv_dim;
            op.n[5] = inner;
            op.u[0] = kernel;
            op.u[1] = gate_mode;
            op.f[0] = 1e-6f;
            op.f[1] = 1.0f / std::sqrt(float(state));
            if (rowsplit) {
                op.route = YUUKA_ROUTE_GDN_ROWSPLIT;
            } else {
                op.buf[13] = pb.buf;
            }
            arm_ok = check_status(yuuka_plan_add(plan, &op), "add recurrent row-split");
        }
        if (arm_ok) {
            arm_ok = execute(plan, stream, event, 0) &&
                     download_vec(ob, out_values) &&
                     download_vec(convb, conv_values) &&
                     download_vec(csb, conv_state_values) &&
                     download_vec(rsb, rec_state_values);
            if (arm_ok && rowsplit) {
                std::vector<float> repeat_out(out_values.size());
                std::vector<float> repeat_conv(conv_values.size());
                std::vector<float> repeat_cs(conv_state_values.size());
                std::vector<float> repeat_rs(rec_state_values.size());
                arm_ok = upload_vec(csb, conv_state0) && upload_vec(rsb, rec_state0) &&
                         execute(plan, stream, event, 0) &&
                         download_vec(ob, repeat_out) && download_vec(convb, repeat_conv) &&
                         download_vec(csb, repeat_cs) && download_vec(rsb, repeat_rs);
                if (arm_ok) {
                    arm_ok = std::memcmp(out_values.data(), repeat_out.data(),
                                         out_values.size() * sizeof(float)) == 0 &&
                             std::memcmp(conv_values.data(), repeat_conv.data(),
                                         conv_values.size() * sizeof(float)) == 0 &&
                             std::memcmp(conv_state_values.data(), repeat_cs.data(),
                                         conv_state_values.size() * sizeof(float)) == 0 &&
                             std::memcmp(rec_state_values.data(), repeat_rs.data(),
                                         rec_state_values.size() * sizeof(float)) == 0;
                }
            }
        }
        if (plan != nullptr) yuuka_plan_destroy(plan);
        release(pb);
        release(ob);
        release(convb);
        release(rsb);
        release(csb);
        return arm_ok;
    };

    std::vector<float> ref_out(size_t(rows * inner)), ref_conv(qkv.size());
    std::vector<float> ref_cs(conv_state0.size()), ref_rs(rec_state0.size());
    std::vector<float> got_out(size_t(rows * inner)), got_conv(qkv.size());
    std::vector<float> got_cs(conv_state0.size()), got_rs(rec_state0.size());
    ok = ok && run_arm(false, ref_out, ref_conv, ref_cs, ref_rs) &&
         run_arm(true, got_out, got_conv, got_cs, got_rs);
    auto exact = [&](const std::vector<float> & want, const std::vector<float> & got,
                     const char * name) {
        if (std::memcmp(want.data(), got.data(), want.size() * sizeof(float)) == 0) {
            return true;
        }
        double max_diff = 0.0;
        size_t first = 0;
        for (size_t i = 0; i < want.size(); ++i) {
            const double diff = std::fabs(double(want[i]) - double(got[i]));
            if (diff > max_diff) {
                max_diff = diff;
                first = i;
            }
        }
        std::fprintf(stderr,
                     "recurrent row-split %s mismatch rows=%d state=%d gate=%u: "
                     "max %.6g at %zu (want %.9g got %.9g)\n",
                     name, rows, state, gate_mode, max_diff, first,
                     want[first], got[first]);
        return false;
    };
    if (ok) {
        const bool out_ok = exact(ref_out, got_out, "output");
        const bool conv_ok = exact(ref_conv, got_conv, "conv");
        const bool cs_ok = exact(ref_cs, got_cs, "conv state");
        const bool rs_ok = exact(ref_rs, got_rs, "recurrence state");
        ok = out_ok && conv_ok && cs_ok && rs_ok;
        std::printf("recurrent row-split exact rows=%d heads=%d gate=%u: %s\n",
                    rows, heads, gate_mode, ok ? "ok" : "FAILED");
    }
    release(nb);
    release(avb);
    release(dtb);
    release(cwb);
    release(bb);
    release(ab);
    release(zb);
    release(qb);
    return ok;
}

enum class RecurrentPath { PerToken, Chunkwise, Prepared };


bool test_recurrent_chunk(yuuka_device * device, yuuka_stream * stream,
                          yuuka_event * event, std::mt19937 & rng, int state,
                          RecurrentPath path, uint32_t gate_mode = YUUKA_GATE_SILU) {
    const bool chunked = path == RecurrentPath::Chunkwise;
    const bool prepared = path == RecurrentPath::Prepared;
    const bool sigmoid_gate = gate_mode == YUUKA_GATE_SIGMOID;
    const bool row_pair_case = prepared && sigmoid_gate && state == 128;
    const int rows = sigmoid_gate ? 37 : 128;
    const int groups = 16, heads = sigmoid_gate ? 48 : 32, kernel = 4;
    const int inner = heads * state, conv_dim = 2 * groups * state + inner;
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> qkv(size_t(rows * conv_dim)), z(size_t(rows * inner));
    std::vector<float> alpha(size_t(rows * heads)), beta(size_t(rows * heads));
    std::vector<float> conv_w(size_t(conv_dim * kernel)), dt(heads), a(heads), norm(state);
    for (float & v : qkv) v = dist(rng);
    for (float & v : z) v = dist(rng);
    for (float & v : alpha) v = dist(rng);
    for (float & v : beta) v = dist(rng);
    for (float & v : conv_w) v = dist(rng);
    for (float & v : dt) v = dist(rng) * 0.1f;
    // Negative a keeps the gated delta-net decay below one so a 128-row
    // reference run stays well-conditioned.
    for (float & v : a) v = -std::fabs(dist(rng)) - 0.05f;
    for (float & v : norm) v = dist(rng);
    std::vector<float> conv_state(size_t(conv_dim * (kernel - 1))), rec_state(size_t(heads * state * state));
    for (float & v : conv_state) v = dist(rng);
    for (float & v : rec_state) v = dist(rng);
    const std::vector<float> conv_state0 = conv_state;
    const std::vector<float> rec_state0 = rec_state;

    // The chunked path keeps two chunk x chunk matrices per chunk and head.
    const size_t chunks = size_t((rows + 31) / 32);
    constexpr size_t scratch_offset = 16;
    const size_t prepared_width = 2 * groups * state + 2 * heads;
    const size_t scratch_bytes = chunked ? chunks * heads * 2 * 32 * 32 * sizeof(float)
        : prepared ? scratch_offset + rows * prepared_width * sizeof(float) : 0;
    Buffer qb, zb, ab, bb, cwb, dtb, avb, nb, csb, rsb, convb, ob, scb;
    bool ok = alloc(device, qb, qkv.size() * 4) && alloc(device, zb, z.size() * 4) &&
              alloc(device, ab, alpha.size() * 4) && alloc(device, bb, beta.size() * 4) &&
              alloc(device, cwb, conv_w.size() * 4) && alloc(device, dtb, dt.size() * 4) &&
              alloc(device, avb, a.size() * 4) && alloc(device, nb, norm.size() * 4) &&
              alloc(device, csb, conv_state.size() * 4) && alloc(device, rsb, rec_state.size() * 4) &&
              alloc(device, convb, qkv.size() * 4) && alloc(device, ob, z.size() * 4) &&
              (scratch_bytes == 0 || alloc(device, scb, scratch_bytes)) &&
              upload_vec(qb, qkv) && upload_vec(zb, z) && upload_vec(ab, alpha) &&
              upload_vec(bb, beta) && upload_vec(cwb, conv_w) && upload_vec(dtb, dt) &&
              upload_vec(avb, a) && upload_vec(nb, norm) && upload_vec(csb, conv_state) &&
              upload_vec(rsb, rec_state);
    yuuka_plan * plan = nullptr;
    if (ok) ok = check_status(yuuka_plan_create(device, &plan), "plan create");
    const auto add_chunk = [&](yuuka_plan * target, int start, int count, uint32_t mode) {
        yuuka_op op{};
        op.code = YUUKA_OP_RECURRENT_CHUNK;
        op.buf[0] = csb.buf;
        op.buf[1] = rsb.buf;
        op.buf[2] = qb.buf;
        op.buf[3] = zb.buf;
        op.buf[4] = ab.buf;
        op.buf[5] = bb.buf;
        op.buf[6] = cwb.buf;
        op.buf[7] = dtb.buf;
        op.buf[8] = avb.buf;
        op.buf[9] = nb.buf;
        op.buf[10] = ob.buf;
        op.buf[11] = convb.buf;
        if (chunked) {
            op.buf[12] = scb.buf;
        }
        if (prepared) {
            op.buf[13] = scb.buf;
            op.off[13] = scratch_offset;
        }
        op.off[2] = size_t(start) * conv_dim * sizeof(float);
        op.off[3] = size_t(start) * inner * sizeof(float);
        op.off[4] = size_t(start) * heads * sizeof(float);
        op.off[5] = op.off[4];
        op.off[10] = op.off[3];
        op.off[11] = op.off[2];
        op.n[0] = count;
        op.n[1] = groups;
        op.n[2] = heads;
        op.n[3] = state;
        op.n[4] = conv_dim;
        op.n[5] = inner;
        op.u[0] = kernel;
        op.u[1] = mode;
        op.f[0] = 1e-6f;
        op.f[1] = 1.0f / std::sqrt(float(state));
        if (target == plan && prepared && start == 0) {
            yuuka_op invalid = op;
            invalid.off[13] = scratch_bytes;
            if (yuuka_plan_add(plan, &invalid) != YUUKA_ERR_INVALID_ARGUMENT) return false;
            invalid = op;
            ++invalid.off[13];
            if (yuuka_plan_add(plan, &invalid) != YUUKA_ERR_INVALID_ARGUMENT) return false;
            invalid = op;
            invalid.buf[12] = scb.buf;
            if (yuuka_plan_add(plan, &invalid) != YUUKA_ERR_INVALID_ARGUMENT) return false;
            invalid = op;
            invalid.buf[13] = convb.buf;
            if (yuuka_plan_add(plan, &invalid) != YUUKA_ERR_INVALID_ARGUMENT) return false;
            invalid = op;
            invalid.n[1] += uint64_t(1) << 56;
            if (yuuka_plan_add(plan, &invalid) != YUUKA_ERR_INVALID_ARGUMENT) return false;
        }
        if (target == plan && sigmoid_gate && start == 0) {
            yuuka_op invalid = op;
            invalid.u[1] = 2;
            if (yuuka_plan_add(plan, &invalid) != YUUKA_ERR_INVALID_ARGUMENT) return false;
        }
        return check_status(yuuka_plan_add(target, &op), "add recurrent chunk");
    };
    const auto add_row_pair_chunks = [&](yuuka_plan * target, uint32_t mode) {
        int start = 0;
        // Start with two rows to retain one pre-existing history value. Keep
        // the one-row fallback, the row-2 history crossing and odd endings.
        for (int count : {2, 1, 3, 4, 5, 7, 15}) {
            if (!add_chunk(target, start, count, mode)) return false;
            start += count;
        }
        return true;
    };
    if (ok) {
        if (row_pair_case) {
            ok = add_row_pair_chunks(plan, gate_mode);
        } else if (prepared) {
            const int first_chunk = sigmoid_gate ? 2 : 57;
            ok = add_chunk(plan, 0, first_chunk, gate_mode) &&
                 add_chunk(plan, first_chunk, rows - first_chunk, gate_mode);
        } else {
            ok = add_chunk(plan, 0, rows, gate_mode);
        }
    }
    if (ok) ok = execute(plan, stream, event, 0);
    std::vector<float> got(size_t(rows * inner));
    std::vector<float> got_conv_state(conv_state.size()), got_rec_state(rec_state.size());
    std::vector<float> got_conv(size_t(rows * conv_dim));
    ok = ok && download_vec(ob, got) && download_vec(csb, got_conv_state) &&
         download_vec(rsb, got_rec_state) && download_vec(convb, got_conv);
    if (ok) {
        std::vector<float> conv(size_t(rows * conv_dim));
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < conv_dim; ++c) {
                const float * w = conv_w.data() + c * kernel;
                float * s = conv_state.data() + c * (kernel - 1);
                float sum = 0;
                for (int t = 0; t < kernel - 1; ++t) sum += w[t] * s[t];
                sum += w[kernel - 1] * qkv[size_t(r * conv_dim + c)];
                conv[size_t(r * conv_dim + c)] = sum / (1.0f + std::exp(-sum));
                for (int t = 0; t < kernel - 2; ++t) s[t] = s[t + 1];
                s[kernel - 2] = qkv[size_t(r * conv_dim + c)];
            }
        }
        const std::vector<float> raw_conv = conv;
        std::vector<float> expected(size_t(rows * inner));
        const int key_dim = groups * state;
        for (int r = 0; r < rows; ++r) {
            for (int g = 0; g < groups; ++g) {
                float qsum = 0, ksum = 0;
                for (int d = 0; d < state; ++d) {
                    const float qv = conv[size_t(r * conv_dim + g * state + d)];
                    const float kv = conv[size_t(r * conv_dim + key_dim + g * state + d)];
                    qsum += qv * qv;
                    ksum += kv * kv;
                }
                const float qscale = (1.0f / std::sqrt(float(state))) / std::sqrt(qsum + 1e-6f);
                const float kscale = 1.0f / std::sqrt(ksum + 1e-6f);
                for (int d = 0; d < state; ++d) {
                    conv[size_t(r * conv_dim + g * state + d)] *= qscale;
                    conv[size_t(r * conv_dim + key_dim + g * state + d)] *= kscale;
                }
            }
            for (int h = 0; h < heads; ++h) {
                const int kh = h % groups;
                float * matrix = rec_state.data() + h * state * state;
                const float * q = conv.data() + r * conv_dim + kh * state;
                const float * k = conv.data() + r * conv_dim + key_dim + kh * state;
                const float * v = conv.data() + r * conv_dim + 2 * key_dim + h * state;
                const float raw = alpha[size_t(r * heads + h)] + dt[h];
                const float softplus = raw > 20.0f ? raw : std::log1p(std::exp(raw));
                const float decay = std::exp(softplus * a[h]);
                const float b = 1.0f / (1.0f + std::exp(-beta[size_t(r * heads + h)]));
                for (int i = 0; i < state * state; ++i) matrix[i] *= decay;
                std::vector<float> sk(state, 0.0f), d(state, 0.0f);
                for (int i = 0; i < state; ++i) {
                    for (int j = 0; j < state; ++j) sk[j] += matrix[i * state + j] * k[i];
                }
                for (int j = 0; j < state; ++j) d[j] = (v[j] - sk[j]) * b;
                for (int i = 0; i < state; ++i) {
                    for (int j = 0; j < state; ++j) matrix[i * state + j] += k[i] * d[j];
                }
                std::vector<float> out(state, 0.0f);
                for (int i = 0; i < state; ++i) {
                    for (int j = 0; j < state; ++j) out[j] += matrix[i * state + j] * q[i];
                }
                float rsum = 0;
                for (float x : out) rsum += x * x;
                const float nscale = 1.0f / std::sqrt(rsum / state + 1e-6f);
                for (int j = 0; j < state; ++j) {
                    const float gate = z[size_t(r * inner + h * state + j)];
                    expected[size_t(r * inner + h * state + j)] =
                        out[j] * nscale * norm[j] *
                        (sigmoid_gate ? 1.0f / (1.0f + std::exp(-gate)) : silu(gate));
                }
            }
        }
        double max_abs = 0;
        for (int rr = 0; rr < rows; ++rr) {
            double row_max = 0;
            for (int j = 0; j < inner; ++j) {
                const size_t i = size_t(rr * inner + j);
                const double diff = std::fabs(double(got[i]) - double(expected[i]));
                if (!std::isfinite(diff)) {
                    std::fprintf(stderr, "nonfinite recurrent output at index %zu\n", i);
                    ok = false;
                    break;
                }
                row_max = std::max(row_max, diff);
            }
            max_abs = std::max(max_abs, row_max);
            const double bound = sigmoid_gate ? 1e-4 :
                2e-4 * (1.0 + std::fabs(double(expected[size_t(rr * inner)])));
            if (row_max > bound) {
                std::fprintf(stderr, "recurrent chunk output mismatch at row %d: %.6g\n",
                             rr, row_max);
                ok = false;
                break;
            }
        }
        // The conv scratch holds the silu'd convolution; the chunked path also
        // normalizes the q and k segments in place, which `conv` already holds.
        double conv_max = 0;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < conv_dim; ++c) {
                const size_t i = size_t(r * conv_dim + c);
                const float want = chunked ? conv[i] : raw_conv[i];
                conv_max = std::max(conv_max, double(std::fabs(got_conv[i] - want)));
            }
        }
        if (conv_max > 1e-5) {
            std::fprintf(stderr, "recurrent conv scratch mismatch: %.3g\n", conv_max);
            ok = false;
        }
        for (size_t i = 0; i < conv_state.size() && ok; ++i) {
            if (std::fabs(got_conv_state[i] - conv_state[i]) > 1e-5f) {
                std::fprintf(stderr, "recurrent conv state mismatch\n");
                ok = false;
            }
        }
        for (size_t i = 0; i < rec_state.size(); ++i) {
            const double diff = std::fabs(double(got_rec_state[i]) - double(rec_state[i]));
            if (!std::isfinite(diff) || diff > 2e-4 * (1.0 + std::fabs(double(rec_state[i])))) {
                std::fprintf(stderr, "recurrent matrix state mismatch at %zu\n", i);
                ok = false;
                break;
            }
        }
        if (ok && sigmoid_gate && state == 128 && chunked) {
            // Use the CPU reference's normalized q/k and convolved v to
            // exercise the fused decode kernel on the same 37-step recurrence.
            Buffer decoded_conv, decoded_out;
            yuuka_plan * decode = nullptr;
            ok = alloc(device, decoded_conv, conv.size() * 4) &&
                 alloc(device, decoded_out, got.size() * 4) &&
                 upload_vec(decoded_conv, conv) && upload_vec(rsb, rec_state0) &&
                 upload_vec(ab, alpha) && upload_vec(bb, beta) &&
                 check_status(yuuka_plan_create(device, &decode), "create recurrent token loop");
            for (int r = 0; r < rows && ok; ++r) {
                yuuka_op op{};
                op.code = YUUKA_OP_RECURRENT_TOKEN;
                op.buf[0] = rsb.buf;
                op.buf[1] = op.buf[2] = op.buf[3] = decoded_conv.buf;
                op.buf[4] = ab.buf;
                op.buf[5] = bb.buf;
                op.buf[6] = dtb.buf;
                op.buf[7] = avb.buf;
                op.buf[8] = decoded_out.buf;
                op.buf[9] = nb.buf;
                op.buf[10] = zb.buf;
                for (int part = 1; part <= 3; ++part) {
                    op.off[part] = size_t(r * conv_dim + (part - 1) * key_dim) * sizeof(float);
                }
                op.off[4] = op.off[5] = size_t(r * heads) * sizeof(float);
                op.off[8] = op.off[10] = size_t(r * inner) * sizeof(float);
                op.n[0] = groups;
                op.n[1] = heads;
                op.n[2] = state;
                op.u[0] = YUUKA_GATE_SIGMOID;
                op.f[0] = 1e-6f;
                ok = check_status(yuuka_plan_add(decode, &op), "add recurrent token with sigmoid");
            }
            std::vector<float> decoded(got.size());
            ok = ok && execute(decode, stream, event, 0) && download_vec(decoded_out, decoded);
            double token_max = 0.0;
            for (size_t i = 0; i < decoded.size() && ok; ++i) {
                const double against_chunk = std::fabs(double(decoded[i]) - got[i]);
                const double against_host = std::fabs(double(decoded[i]) - expected[i]);
                ok = against_chunk <= 1e-4 && against_host <= 1e-4;
                token_max = std::max(token_max, std::max(against_chunk, against_host));
            }
            std::printf("sigmoid token and chunk comparison: %s (max abs %.3g)\n",
                        ok ? "ok" : "FAILED", token_max);
            yuuka_plan_destroy(decode);
            release(decoded_out);
            release(decoded_conv);
        }
        if (ok && row_pair_case) {
            // The SiLU output gate takes the original convolution path on the
            // same prepared geometry. It runs after the convolution and
            // recurrent state update, so those tensors must agree bitwise.
            yuuka_plan * staged = nullptr;
            std::vector<float> conv_ref(got_conv.size()), history_ref(got_conv_state.size());
            std::vector<float> rec_ref(got_rec_state.size());
            ok = check_status(yuuka_plan_create(device, &staged), "create original convolution plan") &&
                add_row_pair_chunks(staged, YUUKA_GATE_SILU) &&
                upload_vec(csb, conv_state0) && upload_vec(rsb, rec_state0) &&
                execute(staged, stream, event, 0) && download_vec(convb, conv_ref) &&
                download_vec(csb, history_ref) && download_vec(rsb, rec_ref);
            const auto exact = [](const std::vector<float> & reference, const std::vector<float> & actual) {
                return std::all_of(reference.begin(), reference.end(), [](float x) { return std::isfinite(x); }) &&
                    std::memcmp(reference.data(), actual.data(), reference.size() * sizeof(float)) == 0;
            };
            ok = ok && exact(conv_ref, got_conv) && exact(history_ref, got_conv_state) &&
                exact(rec_ref, got_rec_state);
            if (staged != nullptr) yuuka_plan_destroy(staged);
            if (!ok) std::fprintf(stderr, "prepared K4 row-pair convolution or carried state differs\n");
        }
        // Second execution with the original state must be bitwise identical.
        // The chunked path consumes alpha and beta in place, so restore them.
        bool deterministic = false;
        if (upload_vec(csb, conv_state0) && upload_vec(rsb, rec_state0) &&
            upload_vec(ab, alpha) && upload_vec(bb, beta) &&
            execute(plan, stream, event, 0)) {
            std::vector<float> again(size_t(rows * inner));
            std::vector<float> conv_again(size_t(rows * conv_dim));
            std::vector<float> state_again(rec_state.size()), history_again(conv_state.size());
            deterministic = download_vec(ob, again) && download_vec(convb, conv_again) &&
                download_vec(rsb, state_again) && download_vec(csb, history_again) &&
                again == got && conv_again == got_conv && state_again == got_rec_state &&
                history_again == got_conv_state;
        }
        if (!deterministic) std::fprintf(stderr, "recurrent chunk repeatability failed\n");
        ok = ok && deterministic;
        std::printf("recurrent chunk state=%d gate=%u %s: %s (max abs %.3g)\n", state, gate_mode,
                    prepared ? "prepared" : chunked ? "chunked" : "per-token",
                    ok ? "ok" : "FAILED", max_abs);
    }
    if (plan != nullptr) yuuka_plan_destroy(plan);
    release(scb);
    release(ob);
    release(convb);
    release(rsb);
    release(csb);
    release(nb);
    release(avb);
    release(dtb);
    release(cwb);
    release(bb);
    release(ab);
    release(zb);
    release(qb);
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
    std::mt19937 rng(4324);
    ok = test_norm_and_rope(device, stream, event, rng) && ok;
    ok = test_embedding_and_kv(device, stream, event, rng) && ok;
    ok = test_attention_prefill(device, stream, event, rng) && ok;
    ok = test_attention_prefill_mma(device, stream, event, rng) && ok;
    ok = test_attention_prefill_mma_gqa(device, stream, event, rng) && ok;
    for (int width : {64, 128, 256}) {
        ok = test_attention_prefill_mma(device, stream, event, rng,
                                       YUUKA_DTYPE_Q8_0, width, false, 512) && ok;
        ok = test_attention_prefill_mma(device, stream, event, rng,
                                       YUUKA_DTYPE_Q8_0, width, true, 527, 19) && ok;
    }
    ok = test_attention_prefill_split(device, stream, event, rng, 0) && ok;
    ok = test_attention_prefill_split(device, stream, event, rng, 270) && ok;
    ok = test_attention_prefill_split(device, stream, event, rng, 6143, 512, 0) && ok;
    ok = test_attention_prefill_split(device, stream, event, rng, 6144, 512, 4) && ok;
    ok = test_attention_prefill_split(device, stream, event, rng, 14336, 512, 4) && ok;
    ok = test_attention_prefill_split(device, stream, event, rng, 14337, 512, 0) && ok;
    ok = test_attention_prefill_split(device, stream, event, rng, 7679, 64, 0) && ok;
    ok = test_attention_prefill_split(device, stream, event, rng, 7680, 64, 4) && ok;
    ok = test_attention_prefill_split(device, stream, event, rng, 14336, 511, 0) && ok;
    ok = test_attention_prefill_split(device, stream, event, rng, 7679, 513, 0) && ok;
    ok = test_attention_prefill_split(device, stream, event, rng, 7680, 513, 4) && ok;
    for (yuuka_dtype dtype : {YUUKA_DTYPE_F32, YUUKA_DTYPE_Q8_0}) {
        ok = test_attention_prefill_split(device, stream, event, rng, 0, 17, -1, dtype) && ok;
        ok = test_attention_prefill_split(device, stream, event, rng, 527, 17, -1, dtype) && ok;
        const int start = dtype == YUUKA_DTYPE_Q8_0 ? 8192 : 6144;
        ok = test_attention_prefill_split(device, stream, event, rng, start - 1, 512, 0, dtype) && ok;
        ok = test_attention_prefill_split(device, stream, event, rng, start, 512, 4, dtype) && ok;
    }
    ok = test_recurrent_chunk(device, stream, event, rng, 128, RecurrentPath::PerToken) && ok;
    ok = test_recurrent_chunk(device, stream, event, rng, 128, RecurrentPath::Chunkwise) && ok;
    ok = test_recurrent_chunk(device, stream, event, rng, 64, RecurrentPath::PerToken) && ok;
    ok = test_recurrent_chunk(device, stream, event, rng, 128, RecurrentPath::Prepared) && ok;
    for (auto path : {RecurrentPath::PerToken, RecurrentPath::Chunkwise, RecurrentPath::Prepared}) {
        ok = test_recurrent_chunk(device, stream, event, rng, 128, path, YUUKA_GATE_SIGMOID) && ok;
    }
    ok = test_recurrent_chunk(device, stream, event, rng, 64,
                              RecurrentPath::PerToken, YUUKA_GATE_SIGMOID) && ok;
    for (int rows : {1, 2, 3, 4, 5, 7, 13, 37, 128}) {
        ok = test_recurrent_rowsplit_exact(device, stream, event, rng, rows, 16, 32, 128,
                                           YUUKA_GATE_SIGMOID) && ok;
    }
    ok = test_recurrent_rowsplit_exact(device, stream, event, rng, 37, 16, 48, 128,
                                       YUUKA_GATE_SIGMOID) && ok;
    ok = test_recurrent_rowsplit_exact(device, stream, event, rng, 37, 16, 32, 128,
                                       YUUKA_GATE_SILU) && ok;
    yuuka_event_destroy(event);
    yuuka_stream_destroy(stream);
    yuuka_device_close(device);
    return ok ? 0 : 1;
}
