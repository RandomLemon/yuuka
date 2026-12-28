#include "operator_fixture.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>

namespace {

using yuuka_test::check;
using yuuka_test::compare;
using yuuka_test::Fixture;

constexpr int ratio = 4, block_size = 16, budget = 512;
constexpr int idx_dim = 128, idx_heads = 4;
constexpr float rope_base = 1e7f, eps = 1e-6f;
constexpr int last_visible = 2053, capacity = 2064;

// The packed input fixtures use exact binary16 values. The indexer writes
// arbitrary normalized values, so its readback handles subnormals too.
uint16_t pack_half(float value) {
    if (value == 0.0f) return 0;
    int exponent;
    const float fraction = std::frexp(std::fabs(value), &exponent);
    const int sign = value < 0.0f ? 0x8000 : 0;
    if (exponent <= -14) return uint16_t(sign | int(std::ldexp(std::fabs(value), 24)));
    return uint16_t(sign | ((exponent + 14) << 10) | int((fraction * 2 - 1) * 1024));
}

float unpack_half(uint16_t bits) {
    const int exponent = (bits >> 10) & 31;
    const int mantissa = bits & 1023;
    const float value = exponent == 0 ? std::ldexp(float(mantissa), -24)
                                     : std::ldexp(float(1024 + mantissa), exponent - 25);
    return (bits & 0x8000) != 0 ? -value : value;
}

std::vector<int32_t> reversed_table(int length) {
    std::vector<int32_t> table(length / block_size);
    for (size_t i = 0; i < table.size(); ++i) table[i] = int32_t(table.size() - 1 - i);
    return table;
}

int physical(const std::vector<int32_t> & table, int row, int page_width) {
    return table[row / page_width] * page_width + row % page_width;
}

void indexer_write(Fixture & f, uint32_t dtype) {
    constexpr int tokens = 23, limit = 32, rot = 64, displacement = 1;
    const auto table = reversed_table(limit);
    auto * table_dev = f.upload(table);
    const auto pool = [&](int width, int rows) {
        return dtype == YUUKA_DTYPE_F32 ? f.upload(std::vector<float>(rows * width))
                                      : f.upload(std::vector<uint16_t>(rows * width));
    };
    const auto read_pool = [&](yuuka_buffer * src) {
        if (dtype == YUUKA_DTYPE_F32) return f.download<float>(src, limit / ratio * idx_dim);
        const auto packed = f.download<uint16_t>(src, limit / ratio * idx_dim);
        std::vector<float> values(packed.size());
        std::transform(packed.begin(), packed.end(), values.begin(), unpack_half);
        return values;
    };
    std::vector<float> raw(tokens * idx_dim), norm(idx_dim);
    for (size_t i = 0; i < raw.size(); ++i) {
        raw[i] = float(int((i * 13 + i / idx_dim * 17) % 107) - 53) / 128;
    }
    for (int d = 0; d < idx_dim; ++d) norm[d] = 0.7f + (d % 23) * 0.015f;
    std::vector<float> expected(limit / ratio * idx_dim);
    for (int block = 0; block < tokens / ratio; ++block) {
        std::vector<double> mean(idx_dim);
        double ss = 0;
        for (int d = 0; d < idx_dim; ++d) {
            for (int t = 0; t < ratio; ++t) mean[d] += raw[(block * ratio + t) * idx_dim + d];
            mean[d] /= ratio;
            ss += mean[d] * mean[d];
        }
        const double inv = 1.0 / std::sqrt(ss / idx_dim + eps);
        for (int d = 0; d < idx_dim; ++d) mean[d] *= inv * norm[d];
        for (int d = 0; d < rot / 2; ++d) {
            const double theta = (block * ratio) * std::pow(rope_base, -2.0 * d / rot);
            const double first = mean[d], second = mean[d + rot / 2];
            mean[d] = first * std::cos(theta) - second * std::sin(theta);
            mean[d + rot / 2] = first * std::sin(theta) + second * std::cos(theta);
        }
        const int row = physical(table, block, block_size / ratio);
        for (int d = 0; d < idx_dim; ++d) expected[row * idx_dim + d] = float(mean[d]);
    }
    auto * raw_dev = f.upload(raw);
    auto * norm_dev = f.upload(norm);
    auto * tail_dev = f.upload(std::vector<float>((ratio - 1) * idx_dim));
    auto * pool_dev = pool(idx_dim, limit / ratio);
    const auto op_for = [&](int count, int offset, int position_offset) {
        yuuka_op op{};
        op.code = YUUKA_OP_QSA_INDEXER_WRITE;
        op.buf[0] = raw_dev;
        op.buf[1] = norm_dev;
        op.buf[2] = tail_dev;
        op.buf[3] = pool_dev;
        op.buf[4] = table_dev;
        op.off[0] = uint64_t(offset) * idx_dim * sizeof(float);
        op.n[0] = idx_dim;
        op.n[1] = rot;
        op.n[2] = ratio;
        op.n[3] = count;
        op.n[4] = position_offset;
        op.u[0] = block_size;
        op.u[1] = limit;
        op.u[2] = dtype;
        op.f[0] = eps;
        op.f[1] = rope_base;
        return op;
    };
    int p = 0;
    for (int chunk : {1, 2, 1, 3, 5, 4, 7}) {
        auto * plan = f.plan();
        const int offset = p == 0 ? 0 : displacement;
        const auto op = op_for(chunk, p, offset);
        check(yuuka_plan_add(plan, &op), "add indexer writing chunk");
        f.execute(plan, uint32_t(p - offset));
        p += chunk;
    }
    const auto chunked = read_pool(pool_dev);
    const float tolerance = dtype == YUUKA_DTYPE_F32 ? 2e-5f : 2e-3f;
    compare("indexer chunked mean, norm, and RoPE", chunked, expected, tolerance);
    const std::vector<float> want_tail(raw.end() - (tokens % ratio) * idx_dim, raw.end());
    compare("indexer chunked tail", f.download<float>(tail_dev, want_tail.size()), want_tail, 0.0f);

    auto * decode_input = f.alloc(idx_dim * sizeof(float));
    auto * decode_tail = f.upload(std::vector<float>((ratio - 1) * idx_dim));
    auto * decode_pool = pool(idx_dim, limit / ratio);
    auto * dynamic = f.alloc(8);
    yuuka_op op = op_for(1, 0, 0);
    op.buf[0] = decode_input;
    op.buf[2] = decode_tail;
    op.buf[3] = decode_pool;
    auto * direct = f.plan();
    check(yuuka_plan_add(direct, &op), "add first decode indexer");
    check(yuuka_memcpy_h2d(decode_input, raw.data(), idx_dim * sizeof(float)), "stage first indexer input");
    f.execute(direct, 0);
    op.n[4] = displacement;
    auto * graph_plan = f.plan();
    check(yuuka_plan_add(graph_plan, &op), "add indexer graph op");
    auto * graph = f.capture(graph_plan, dynamic);
    for (int t = 1; t < tokens; ++t) {
        check(yuuka_memcpy_h2d(decode_input, raw.data() + t * idx_dim, idx_dim * sizeof(float)),
              "stage indexer input");
        check(yuuka_dynamic_set(f.stream, dynamic, 0, uint32_t(t - displacement)), "set indexer position");
        f.replay(graph);
    }
    compare("indexer graph", read_pool(decode_pool), expected, tolerance);
    compare("indexer graph and chunks", read_pool(decode_pool), chunked, tolerance);
    compare("indexer graph tail", f.download<float>(decode_tail, want_tail.size()), want_tail, 0.0f);

    auto * invalid = f.plan();
    op = op_for(2, 0, 0);
    check(yuuka_plan_add(invalid, &op), "add two-row indexer");
    yuuka_graph * rejected = nullptr;
    if (yuuka_graph_create(invalid, f.stream, dynamic, 1, &rejected) != YUUKA_ERR_UNSUPPORTED) {
        yuuka_graph_destroy(rejected);
        throw std::runtime_error("multi-row indexer graph accepted");
    }
    if (yuuka_plan_execute(invalid, f.stream, 0, limit - 1, 1, f.event) != YUUKA_ERR_INVALID_ARGUMENT) {
        throw std::runtime_error("indexer accepted position outside the capacity");
    }
    std::printf("indexer dtype=%u: chunk and graph across pages pass\n", dtype);
}

struct AttentionFixture {
    const int heads;
    const int kv_heads;
    const int dim;
    const uint32_t dtype;
    const int cap;
    const std::vector<int32_t> table;
    std::vector<float> keys;
    std::vector<float> values;
    std::vector<float> index_keys;
    yuuka_buffer * k_pool = nullptr;
    yuuka_buffer * v_pool = nullptr;
    yuuka_buffer * index_pool = nullptr;
    yuuka_buffer * pages = nullptr;

    AttentionFixture(Fixture & f, int heads, int kv_heads, int dim, uint32_t dtype, int cap = capacity)
        : heads(heads), kv_heads(kv_heads), dim(dim), dtype(dtype), cap(cap),
          table(reversed_table(cap)), keys(cap * kv_heads * dim), values(keys.size()),
          index_keys(cap / ratio * idx_dim) {
        const int width = kv_heads * dim;
        for (int p = 0; p < cap; ++p) {
            for (int d = 0; d < width; ++d) {
                keys[p * width + d] = float((p * 53 + 17 * d + p * (d % 13)) % 127 - 63) / 64;
                values[p * width + d] = float((p * 31 + 47 * d + p * (d % 7)) % 199 - 99) / 128;
            }
        }
        for (int b = 0; b < cap / ratio; ++b) {
            index_keys[b * idx_dim] = float(b + 1) / 1024;
            index_keys[b * idx_dim + 1] = 0.25f;
            index_keys[b * idx_dim + 11] = float(b + 3) / 1024;
            index_keys[b * idx_dim + 2] = b == 0 ? 1.0f : b == budget ? 0.0f : 0.125f;
            index_keys[b * idx_dim + 3] = b == 0 ? -1.0f : b == budget ? 0.0f : 0.125f;
            index_keys[b * idx_dim + 4] = b == 0 || b == budget ? 0x1p-24f : 0.125f;
        }
        pages = f.upload(table);
        k_pool = upload_paged(f, keys, width, block_size, dtype, 1.0f / 64);
        v_pool = upload_paged(f, values, width, block_size, dtype, 1.0f / 128);
        index_pool = upload_paged(f, index_keys, idx_dim, block_size / ratio, index_dtype(), 0);
    }

    uint32_t index_dtype() const {
        return dtype == YUUKA_DTYPE_F16 ? YUUKA_DTYPE_F16 : YUUKA_DTYPE_F32;
    }

    yuuka_buffer * upload_paged(Fixture & f, const std::vector<float> & data,
                                int width, int page_width, uint32_t format, float scale) const {
        const int rows = int(data.size() / width);
        std::vector<float> paged(data.size());
        for (int r = 0; r < rows; ++r) {
            std::copy_n(data.data() + r * width, width,
                        paged.data() + physical(table, r, page_width) * width);
        }
        if (format == YUUKA_DTYPE_F32) return f.upload(paged);
        if (format == YUUKA_DTYPE_F16) {
            std::vector<uint16_t> halves(paged.size());
            std::transform(paged.begin(), paged.end(), halves.begin(), pack_half);
            return f.upload(halves);
        }
        const uint16_t half = pack_half(scale);
        std::vector<uint8_t> packed(size_t(rows) * width / 32 * 34);
        for (size_t i = 0; i < paged.size(); i += 32) {
            uint8_t * block = packed.data() + i / 32 * 34;
            block[0] = uint8_t(half);
            block[1] = uint8_t(half >> 8);
            for (int j = 0; j < 32; ++j) block[2 + j] = uint8_t(int8_t(paged[i + j] / scale));
        }
        return f.upload(packed);
    }

    std::vector<float> index_query(int mode) const {
        std::vector<float> q(idx_heads * idx_dim, 0.0f);
        if (mode == 0) {
            q[0] = 1.0f;
            q[idx_dim] = -2.0f; // Its dot is rectified, so it cannot reverse the ranking.
            q[2 * idx_dim + 11] = 0.5f;
        } else if (mode == 1) {
            q[1] = 1.5f;
            q[idx_dim + 1] = 0.5f;
        } else if (mode == 3) {
            q[2] = q[3] = q[4] = 1.0f;
        }
        return q;
    }

    std::vector<float> query(int visible) const {
        std::vector<float> q(heads * 2 * dim, 0.0f);
        for (int h = 0; h < heads; ++h) {
            q[2 * h * dim + (h * 17 + visible) % dim] = 2.5f;
            q[2 * h * dim + (h * 17 + visible + 73) % dim] = -1.5f;
            for (int d = 0; d < dim; ++d) {
                q[(2 * h + 1) * dim + d] = float((h * 11 + d * 7 + visible) % 23 - 11) / 8;
            }
        }
        return q;
    }

    std::vector<int32_t> select_ref(int visible, const std::vector<float> & q) const {
        const int blocks = visible / ratio;
        std::vector<int32_t> ids(blocks);
        std::iota(ids.begin(), ids.end(), 0);
        if (blocks <= budget) return ids;
        std::vector<float> scores(blocks);
        for (int b = 0; b < blocks; ++b) {
            for (int h = 0; h < idx_heads; ++h) {
                float score = 0.0f;
                for (int d = 0; d < idx_dim; ++d) {
                    score += q[h * idx_dim + d] * index_keys[b * idx_dim + d];
                }
                scores[b] += std::max(0.0f, score);
            }
        }
        std::sort(ids.begin(), ids.end(), [&](int32_t a, int32_t b) {
            return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
        });
        ids.resize(budget);
        std::sort(ids.begin(), ids.end());
        return ids;
    }

    std::vector<float> attention_ref(int visible, const std::vector<float> & q,
                                     const std::vector<int32_t> & selected) const {
        std::vector<int> positions;
        for (int32_t block : selected) {
            for (int d = 0; d < ratio; ++d) positions.push_back(block * ratio + d);
        }
        for (int p = visible - visible % ratio; p < visible; ++p) positions.push_back(p);
        std::vector<float> out(heads * dim);
        std::vector<double> scores(positions.size()), accum(dim);
        const double scale = 1.0 / std::sqrt(double(dim));
        for (int h = 0; h < heads; ++h) {
            const float * query = q.data() + h * 2 * dim;
            const int kv = h / (heads / kv_heads);
            std::vector<int> nonzero;
            for (int d = 0; d < dim; ++d) {
                if (query[d] != 0.0f) nonzero.push_back(d);
            }
            for (size_t i = 0; i < positions.size(); ++i) {
                const float * key = keys.data() + (positions[i] * kv_heads + kv) * dim;
                double dot = 0;
                for (int d : nonzero) dot += double(query[d]) * key[d];
                scores[i] = dot * scale;
            }
            const double maximum = *std::max_element(scores.begin(), scores.end());
            double total = 0;
            std::fill(accum.begin(), accum.end(), 0.0);
            for (size_t i = 0; i < positions.size(); ++i) {
                const double weight = std::exp(scores[i] - maximum);
                total += weight;
                const float * value = values.data() + (positions[i] * kv_heads + kv) * dim;
                for (int j = 0; j < dim; ++j) accum[j] += weight * value[j];
            }
            for (int d = 0; d < dim; ++d) {
                out[h * dim + d] = float(accum[d] / total / (1.0 + std::exp(-double(query[dim + d]))));
            }
        }
        return out;
    }

    yuuka_op select_op(yuuka_buffer * query, yuuka_buffer * selected,
                       yuuka_buffer * scores, int rows, int strip, int displacement) const {
        yuuka_op op{};
        op.code = YUUKA_OP_QSA_SELECT;
        op.buf[0] = query;
        op.buf[1] = index_pool;
        op.buf[2] = pages;
        op.buf[3] = selected;
        op.buf[4] = scores;
        op.n[0] = idx_heads;
        op.n[1] = idx_dim;
        op.n[2] = ratio;
        op.n[3] = budget;
        op.n[4] = rows;
        op.n[5] = displacement;
        op.u[0] = block_size;
        op.u[1] = cap;
        op.u[2] = index_dtype();
        op.u[3] = strip;
        return op;
    }

    yuuka_op attention_op(yuuka_buffer * query, yuuka_buffer * out, yuuka_buffer * selected,
                          yuuka_buffer * scratch, int rows, int displacement) const {
        yuuka_op op{};
        op.code = YUUKA_OP_QSA_ATTENTION;
        op.buf[0] = query;
        op.buf[1] = k_pool;
        op.buf[2] = v_pool;
        op.buf[3] = out;
        op.buf[4] = pages;
        op.buf[5] = selected;
        op.buf[6] = scratch;
        op.n[0] = kv_heads;
        op.n[1] = heads;
        op.n[2] = dim;
        op.n[3] = ratio;
        op.n[4] = budget;
        op.n[5] = rows;
        op.u[0] = block_size;
        op.u[1] = cap;
        op.u[2] = dtype;
        op.u[3] = displacement;
        op.f[0] = 1.0f / std::sqrt(float(dim));
        return op;
    }
};

void check_ids(const std::vector<int32_t> & actual, const std::vector<int32_t> & want, int visible) {
    for (size_t i = 0; i < want.size(); ++i) {
        if (actual[i] != want[i]) {
            std::fprintf(stderr, "visible %d ID %zu: got %d, expected %d\n", visible, i, actual[i], want[i]);
            throw std::runtime_error("QSA selected blocks differ");
        }
    }
}

void decode(Fixture & f, const AttentionFixture & a, const std::vector<int> & boundaries) {
    constexpr int displacement = 1;
    auto * idx_q = f.alloc(idx_dim * idx_heads * sizeof(float));
    auto * query = f.alloc(2 * a.heads * a.dim * sizeof(float));
    auto * selected = f.alloc(budget * sizeof(int32_t));
    auto * scores = f.alloc(a.cap / ratio * sizeof(float));
    auto * out = f.alloc(a.heads * a.dim * sizeof(float));
    auto * scratch = f.alloc(YUUKA_QSA_DECODE_SPLITS * a.heads * (a.dim + 2) * sizeof(float));
    auto * dynamic = f.alloc(8);
    auto * direct = f.plan();
    auto * split = f.plan();
    const auto select = a.select_op(idx_q, selected, scores, 1, 1, displacement);
    const auto attend = a.attention_op(query, out, selected, nullptr, 1, displacement);
    const auto attend_split = a.attention_op(query, out, selected, scratch, 1, displacement);
    check(yuuka_plan_add(direct, &select), "add decode selection");
    check(yuuka_plan_add(direct, &attend), "add direct sparse attention");
    check(yuuka_plan_add(split, &select), "add split selection");
    check(yuuka_plan_add(split, &attend_split), "add split sparse attention");
    auto * direct_graph = f.capture(direct, dynamic);
    auto * split_graph = f.capture(split, dynamic);
    const std::vector<int32_t> poison_ids(budget, -1);
    const std::vector<float> poison(a.heads * a.dim, std::numeric_limits<float>::quiet_NaN());
    for (int visible : boundaries) {
        const uint32_t pos = uint32_t(visible - 1 - displacement);
        const auto q = a.query(visible);
        check(yuuka_memcpy_h2d(query, q.data(), q.size() * sizeof(float)), "upload gated Q");
        const int modes = visible == 2052 ? 4 : 1;
        for (int mode = 0; mode < modes; ++mode) {
            const auto iq = a.index_query(mode);
            const auto ids = a.select_ref(visible, iq);
            if (visible == 2052 && ((mode == 0 && ids.front() != 1) ||
                                    (mode != 0 && ids.back() != budget - 1))) {
                throw std::runtime_error("boundary fixture lost its eviction or tie");
            }
            const auto want = a.attention_ref(visible, q, ids);
            check(yuuka_memcpy_h2d(idx_q, iq.data(), iq.size() * sizeof(float)), "upload indexer query");
            for (int path = 0; path < 4; ++path) {
                check(yuuka_memcpy_h2d(selected, poison_ids.data(), poison_ids.size() * sizeof(int32_t)),
                      "reset selected IDs");
                check(yuuka_memcpy_h2d(out, poison.data(), poison.size() * sizeof(float)), "poison attention output");
                if (path < 2) {
                    f.execute(path == 0 ? direct : split, pos);
                } else {
                    check(yuuka_dynamic_set(f.stream, dynamic, 0, pos), "set QSA position");
                    f.replay(path == 2 ? direct_graph : split_graph);
                }
                check_ids(f.download<int32_t>(selected, budget), ids, visible);
                compare("decode sparse attention", f.download<float>(out, want.size()), want,
                        a.dtype == YUUKA_DTYPE_F32 ? 1e-4f : 1e-3f);
            }
        }
    }
}

void prefill(Fixture & f, const AttentionFixture & a) {
    constexpr int rows = 37, strip = 8, displacement = 3;
    constexpr int first_visible = last_visible - rows + 1;
    std::vector<float> queries, index_queries, expected;
    std::vector<std::vector<int32_t>> ids;
    for (int r = 0; r < rows; ++r) {
        const int visible = first_visible + r;
        const auto q = a.query(visible);
        const auto iq = a.index_query(visible == last_visible ? 2 : visible == 2052 ? 3 : 0);
        queries.insert(queries.end(), q.begin(), q.end());
        index_queries.insert(index_queries.end(), iq.begin(), iq.end());
        ids.push_back(a.select_ref(visible, iq));
        const auto ref = a.attention_ref(visible, q, ids.back());
        expected.insert(expected.end(), ref.begin(), ref.end());
    }
    auto * idx_q = f.upload(index_queries);
    auto * query = f.upload(queries);
    auto * selected = f.alloc(rows * budget * sizeof(int32_t));
    auto * scores = f.alloc(strip * a.cap / ratio * sizeof(float));
    auto * out = f.upload(std::vector<float>(expected.size(), std::numeric_limits<float>::quiet_NaN()));
    auto * plan = f.plan();
    const auto select = a.select_op(idx_q, selected, scores, rows, strip, displacement);
    const auto attend = a.attention_op(query, out, selected, nullptr, rows, displacement);
    check(yuuka_plan_add(plan, &select), "add QSA prefill selection");
    check(yuuka_plan_add(plan, &attend), "add QSA prefill attention");
    f.execute(plan, first_visible - 1 - displacement);
    const auto actual = f.download<int32_t>(selected, rows * budget);
    for (int r = 0; r < rows; ++r) {
        const auto first = actual.begin() + r * budget;
        check_ids(std::vector<int32_t>(first, first + budget), ids[r], first_visible + r);
    }
    compare("chunk sparse attention", f.download<float>(out, expected.size()), expected,
            a.dtype == YUUKA_DTYPE_F32 ? 1e-4f : 1e-3f);

    auto * dynamic = f.alloc(8);
    for (const auto & op : {select, attend}) {
        auto * single = f.plan();
        check(yuuka_plan_add(single, &op), "add multi-row QSA op");
        yuuka_graph * rejected = nullptr;
        if (yuuka_graph_create(single, f.stream, dynamic, 1, &rejected) != YUUKA_ERR_UNSUPPORTED) {
            yuuka_graph_destroy(rejected);
            throw std::runtime_error("multi-row QSA graph accepted");
        }
        if (yuuka_plan_execute(single, f.stream, 0, a.cap, 1, f.event) != YUUKA_ERR_INVALID_ARGUMENT) {
            throw std::runtime_error("QSA accepted position outside the capacity");
        }
    }

    yuuka_op bad = select;
    bad.u[0] = 15;
    if (yuuka_plan_add(plan, &bad) != YUUKA_ERR_INVALID_ARGUMENT) {
        throw std::runtime_error("indexer accepted block size indivisible by ratio");
    }
    bad = select;
    bad.off[4] = sizeof(float);
    if (yuuka_plan_add(plan, &bad) != YUUKA_ERR_INVALID_ARGUMENT) {
        throw std::runtime_error("indexer accepted undersized strip scratch");
    }
    bad = attend;
    bad.buf[6] = f.alloc(YUUKA_QSA_DECODE_SPLITS * a.heads * (a.dim + 2) * sizeof(float));
    if (yuuka_plan_add(plan, &bad) != YUUKA_ERR_INVALID_ARGUMENT) {
        throw std::runtime_error("attention accepted split scratch for multiple rows");
    }
    std::printf("QSA dtype=%u: decode, split, graphs and %d-row strips pass\n", a.dtype, rows);
}

void prefill_dense_wmma(Fixture & f, const AttentionFixture & a, int position,
                        int rows, bool use_wmma, bool shift_pool = false) {
    constexpr int displacement = 3, strip = 8;
    const size_t output_row = size_t(a.heads) * a.dim;
    const int end_visible = position + displacement + rows;
    const auto iq = a.index_query(0);
    std::vector<float> queries, index_queries, expected;
    std::vector<std::vector<int32_t>> ids;
    for (int r = 0; r < rows; ++r) {
        const int visible = position + displacement + r + 1;
        const auto q = a.query(visible);
        queries.insert(queries.end(), q.begin(), q.end());
        index_queries.insert(index_queries.end(), iq.begin(), iq.end());
        ids.push_back(a.select_ref(visible, iq));
        const auto ref = a.attention_ref(visible, q, ids.back());
        expected.insert(expected.end(), ref.begin(), ref.end());
    }
    if (end_visible == 2052 && (ids.back().front() != 1 || ids.back().back() != budget)) {
        throw std::runtime_error("first eviction fixture must exclude block zero");
    }
    auto * query = f.upload(queries);
    auto * selected = f.alloc(rows * budget * sizeof(int32_t));
    auto * out = f.upload(std::vector<float>(expected.size(), std::numeric_limits<float>::quiet_NaN()));
    auto * plan = f.plan();
    const auto select = a.select_op(f.upload(index_queries), selected,
                                    f.alloc(strip * a.cap / ratio * sizeof(float)),
                                    rows, strip, displacement);
    auto attend = a.attention_op(query, out, selected, nullptr, rows, displacement);
    if (shift_pool) {
        // Shift F32 keys and F16 values independently. Both offsets still
        // satisfy QSA's scalar alignment contract.
        const int slot = a.dtype == YUUKA_DTYPE_F32 ? 1 : 2;
        const size_t offset = a.dtype == YUUKA_DTYPE_F32 ? sizeof(float) : sizeof(uint16_t);
        auto * pool = attend.buf[slot];
        const size_t bytes = yuuka_buffer_size(pool);
        std::vector<uint8_t> shifted(bytes + offset);
        check(yuuka_memcpy_d2h(shifted.data() + offset, pool, bytes), "download QSA pool to shift");
        attend.buf[slot] = f.upload(shifted);
        attend.off[slot] = offset;
    }
    check(yuuka_plan_add(plan, &select), "add dense-window selection");
    check(yuuka_plan_add(plan, &attend), "add dense-window QSA attention");
    f.execute(plan, position);
    const auto actual_ids = f.download<int32_t>(selected, rows * budget);
    for (int r = 0; r < rows; ++r) {
        const auto first = actual_ids.begin() + r * budget;
        check_ids(std::vector<int32_t>(first, first + budget), ids[r],
                  position + displacement + r + 1);
    }
    const auto actual = f.download<float>(out, expected.size());
    compare("QSA attention vs CPU", actual, expected, a.dtype == YUUKA_DTYPE_Q8_0 ? 5e-3f : 2e-3f);

    // Check which route ran as well as the numerical bound. In the dense
    // window a 4:1 gated operation with repeated KV heads provides a control
    // for the 12:1 WMMA grouping.
    // The fallback's last row matches a separate single-row scalar call.
    auto * control_plan = f.plan();
    auto control = attend;
    const size_t control_size = use_wmma ? expected.size() : output_row;
    control.buf[3] = f.alloc(control_size * sizeof(float));
    if (use_wmma) {
        const int control_kv_heads = a.heads / 4;
        const int groups = control_kv_heads / a.kv_heads;
        const int width = control_kv_heads * a.dim;
        const auto repeated_pool = [&](const std::vector<float> & source, float scale) {
            std::vector<float> repeated(size_t(a.cap) * width);
            for (int row = 0; row < a.cap; ++row) {
                for (int h = 0; h < control_kv_heads; ++h) {
                    std::copy_n(source.data() + (row * a.kv_heads + h / groups) * a.dim,
                                a.dim, repeated.data() + (row * control_kv_heads + h) * a.dim);
                }
            }
            return a.upload_paged(f, repeated, width, block_size, a.dtype, scale);
        };
        control.code = YUUKA_OP_ATTENTION_PREFILL;
        control.route = YUUKA_ROUTE_ATTENTION_PREFILL_PAGED;
        control.buf[1] = repeated_pool(a.keys, 1.0f / 64);
        control.buf[2] = repeated_pool(a.values, 1.0f / 128);
        control.buf[5] = nullptr;
        control.n[0] = control_kv_heads;
        control.n[3] = width;
        control.n[4] = rows;
        control.n[5] = displacement;
        control.u[3] = 0;
    } else {
        control.off[0] = (rows - 1) * output_row * 2 * sizeof(float);
        control.off[5] = (rows - 1) * budget * sizeof(int32_t);
        control.n[5] = 1;
        control.u[3] += rows - 1;
    }
    check(yuuka_plan_add(control_plan, &control), "add attention dispatch control");
    f.execute(control_plan, position);
    const auto control_out = f.download<float>(control.buf[3], control_size);
    compare("QSA attention route", std::vector<float>(actual.end() - control_size, actual.end()),
            control_out, 0.0f);

    float max_abs = 0.0f;
    for (size_t i = 0; i < actual.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(actual[i] - expected[i]));
    }
    std::printf("QSA dtype=%u rows=%d visible=%d route=%s%s max abs %.9g\n", a.dtype, rows,
                end_visible, use_wmma ? "WMMA" : "scalar", shift_pool ? " shifted pool" : "",
                max_abs);
}

void prefill_sparse_wmma(Fixture & f, const AttentionFixture & a, int rows) {
    constexpr int position = 2048, displacement = 3, strip = 8;
    std::vector<float> queries, index_queries, expected;
    std::vector<std::vector<int32_t>> ids;
    for (int r = 0; r < rows; ++r) {
        const int visible = position + displacement + r + 1;
        const auto q = a.query(visible);
        const auto iq = a.index_query(r % 4);
        queries.insert(queries.end(), q.begin(), q.end());
        index_queries.insert(index_queries.end(), iq.begin(), iq.end());
        ids.push_back(a.select_ref(visible, iq));
        const auto ref = a.attention_ref(visible, q, ids.back());
        expected.insert(expected.end(), ref.begin(), ref.end());
    }
    auto * selected = f.alloc(rows * budget * sizeof(int32_t));
    const auto select = a.select_op(f.upload(index_queries), selected,
                                    f.alloc(strip * a.cap / ratio * sizeof(float)),
                                    rows, strip, displacement);
    auto * plan = f.plan();
    auto * out = f.upload(std::vector<float>(expected.size(), std::numeric_limits<float>::quiet_NaN()));
    auto attend = a.attention_op(f.upload(queries), out, selected, nullptr, rows, displacement);
    check(yuuka_plan_add(plan, &select), "add long-context selection");
    check(yuuka_plan_add(plan, &attend), "add long-context attention");
    f.execute(plan, position);
    const auto actual_ids = f.download<int32_t>(selected, rows * budget);
    for (int r = 0; r < rows; ++r) {
        const auto first = actual_ids.begin() + r * budget;
        check_ids(std::vector<int32_t>(first, first + budget), ids[r], position + displacement + r + 1);
    }
    const float scalar_tol = a.dtype == YUUKA_DTYPE_F32 ? 1e-4f : 1e-3f;
    const float wmma_tol = a.dtype == YUUKA_DTYPE_Q8_0 ? 5e-3f : 2e-3f;
    const auto actual = f.download<float>(out, expected.size());
    compare("long-context QSA", actual, expected, rows < 64 ? scalar_tol : wmma_tol);

    if (rows == 64) {
        // The shift keeps scalar loads aligned and disqualifies sparse WMMA.
        const int slot = a.dtype == YUUKA_DTYPE_F32 ? 1 : a.dtype == YUUKA_DTYPE_F16 ? 2 : 0;
        const size_t offset = slot == 2 ? sizeof(uint16_t) : sizeof(float);
        const size_t bytes = yuuka_buffer_size(attend.buf[slot]);
        std::vector<uint8_t> shifted(bytes + offset);
        check(yuuka_memcpy_d2h(shifted.data() + offset, attend.buf[slot], bytes), "download QSA operand");
        attend.buf[slot] = f.upload(shifted);
        attend.off[slot] = offset;
        auto * fallback = f.plan();
        check(yuuka_plan_add(fallback, &attend), "add shifted long-context attention");
        f.execute(fallback, position);
        const auto scalar = f.download<float>(out, expected.size());
        compare("shifted long-context QSA", scalar, expected, scalar_tol);
        if (scalar == actual) throw std::runtime_error("sparse WMMA case took the scalar route");
    }
}

void select_tiled_f16(Fixture & f, int rows) {
    constexpr int cap = 8192, displacement = 3;
    auto * pages = f.upload(reversed_table(cap));
    std::vector<uint16_t> keys(cap / ratio * idx_dim);
    for (size_t i = 0; i < keys.size(); ++i) {
        keys[i] = pack_half(float(int((i * 31 + i / 17) % 113) - 56) / 32.0f);
    }
    auto * pool = f.upload(keys);
    std::vector<float> query(size_t(rows) * idx_heads * idx_dim);
    for (size_t i = 0; i < query.size(); ++i) {
        query[i] = float(int((i * 13 + i / 11) % 251) - 125) * 0.0083f;
    }
    std::fill_n(query.begin(), idx_heads * idx_dim, 0.0f);
    auto * aligned = f.upload(query);
    query.insert(query.begin(), 999.0f);
    auto * shifted = f.upload(query);
    const size_t score_count = size_t(rows) * (cap / ratio);
    auto * selected = f.alloc(size_t(rows) * budget * sizeof(int32_t));
    auto * scores = f.alloc(score_count * sizeof(float));
    const std::vector<float> poison(score_count, -999.0f);
    const std::vector<int32_t> poison_ids(size_t(rows) * budget, -1);
    const auto make_plan = [&](yuuka_buffer * q, uint64_t offset) {
        auto * plan = f.plan();
        yuuka_op op{};
        op.code = YUUKA_OP_QSA_SELECT;
        op.buf[0] = q; op.buf[1] = pool; op.buf[2] = pages; op.buf[3] = selected; op.buf[4] = scores;
        op.off[0] = offset;
        op.n[0] = idx_heads; op.n[1] = idx_dim; op.n[2] = ratio;
        op.n[3] = budget; op.n[4] = rows; op.n[5] = displacement;
        op.u[0] = block_size; op.u[1] = cap; op.u[2] = YUUKA_DTYPE_F16; op.u[3] = rows;
        check(yuuka_plan_add(plan, &op), "add tiled selector");
        return plan;
    };
    auto * scalar = make_plan(shifted, sizeof(float));
    auto * tiled = make_plan(aligned, 0);
    for (int visible : {4096, 8192}) {
        const int position = visible - rows - displacement;
        auto run = [&](yuuka_plan * plan) {
            check(yuuka_memcpy_h2d(scores, poison.data(), score_count * sizeof(float)), "reset scores");
            check(yuuka_memcpy_h2d(selected, poison_ids.data(), poison_ids.size() * sizeof(int32_t)),
                  "reset tiled selection IDs");
            f.execute(plan, position);
        };
        run(scalar);
        const auto expected_scores = f.download<float>(scores, score_count);
        const auto expected_ids = f.download<int32_t>(selected, size_t(rows) * budget);
        run(tiled);
        const auto actual_scores = f.download<float>(scores, score_count);
        if (std::memcmp(expected_scores.data(), actual_scores.data(), score_count * sizeof(float)) != 0 ||
            f.download<int32_t>(selected, size_t(rows) * budget) != expected_ids) {
            throw std::runtime_error("tiled F16 QSA changed scores or selected block IDs");
        }
    }
}

// Attention projection epilogue test: the fused wide-F16 attention epilogue
// must match the split projection + RMSNorm-heads + RoPE + paged KV write
// sequence bit for bit over full and partial row tiles and nonzero positions.
void attention_projection_epilogues(Fixture & f) {
    constexpr int n_in = 128, n_out = 512, rows = 129;
    constexpr int head_dim = 256, rot_dim = 64, block = 16, capacity = 512;
    constexpr float eps = 1e-6f, rope_base = 1e7f;
    auto weights = [&](uint32_t seed) {
        std::mt19937 r(seed);
        std::vector<uint16_t> w(size_t(n_in) * n_out);
        for (auto & value : w) {
            value = uint16_t(0x3E00u | (r() & 0x1FFu));  // finite exact BF16 around 0.125..0.25
        }
        return f.upload(w);
    };
    auto activation = [&]() {
        std::vector<uint16_t> x(size_t(rows) * n_in);
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = pack_half(float(int((i * 37 + i / 13) % 101) - 50) / 128.0f);
        }
        return f.upload(x);
    };
    auto norm_weight = [&](int width) {
        std::vector<float> nw(width);
        for (int i = 0; i < width; ++i) nw[i] = 0.75f + float(i % 29) * 0.015f;
        return f.upload(nw);
    };
    auto add_gemm = [&](yuuka_plan * plan, yuuka_buffer * w, yuuka_buffer * x,
                        yuuka_buffer * out, uint32_t flags = YUUKA_OP_FLAG_F16_ACT) {
        yuuka_op op{};
        op.code = YUUKA_OP_GEMM;
        op.flags = flags;
        op.buf[0] = w;
        op.buf[1] = x;
        op.buf[2] = out;
        op.n[0] = n_in;
        op.n[1] = n_out;
        op.n[2] = rows;
        op.u[0] = YUUKA_DTYPE_BF16;
        op.u[1] = YUUKA_GEMM_PATH_F16_128;
        // The plain F16-activation form names the measured tile and wave layout.
        op.u[2] = n_out % 256 == 0 ? 256u : 128u;
        op.u[3] = op.u[2] == 256u ? 512u : 256u;
        check(yuuka_plan_add(plan, &op), "add split attention GEMM");
    };
    auto add_head_prep = [&](yuuka_plan * plan, yuuka_buffer * buf,
                             yuuka_buffer * norm, int size, int stride, int heads) {
        yuuka_op norm_op{};
        norm_op.code = YUUKA_OP_RMSNORM_HEADS;
        norm_op.route = YUUKA_ROUTE_RMSNORM_HEADS_BATCH;
        norm_op.buf[0] = buf;
        norm_op.buf[1] = norm;
        norm_op.buf[2] = buf;
        norm_op.n[0] = size;
        norm_op.n[1] = heads;
        norm_op.n[2] = stride;
        norm_op.n[3] = rows;
        norm_op.f[0] = eps;
        check(yuuka_plan_add(plan, &norm_op), "add split head norm");
        yuuka_op rope_op{};
        rope_op.code = YUUKA_OP_ROPE;
        rope_op.route = YUUKA_ROUTE_ROPE_BATCH;
        rope_op.buf[0] = buf;
        rope_op.n[0] = heads;
        rope_op.n[1] = stride;
        rope_op.n[2] = size;
        rope_op.n[3] = rot_dim;
        rope_op.n[4] = rows;
        rope_op.n[5] = stride * heads;
        rope_op.f[0] = rope_base;
        check(yuuka_plan_add(plan, &rope_op), "add split head RoPE");
    };
    auto compare_floats = [&](const char * name, yuuka_buffer * a, yuuka_buffer * b) {
        const auto left = f.download<float>(a, size_t(rows) * n_out);
        const auto right = f.download<float>(b, size_t(rows) * n_out);
        if (std::memcmp(left.data(), right.data(), left.size() * sizeof(float)) != 0) {
            for (size_t i = 0; i < left.size(); ++i) {
                if (std::memcmp(&left[i], &right[i], sizeof(float)) != 0) {
                    std::fprintf(stderr, "%s differs at %zu: %.9g vs %.9g\n", name, i,
                                 left[i], right[i]);
                    break;
                }
            }
            throw std::runtime_error(std::string(name) + " differs from split route");
        }
    };
    auto compare_bytes = [&](const char * name, yuuka_buffer * a, yuuka_buffer * b, size_t bytes) {
        const auto left = f.download<uint8_t>(a, bytes);
        const auto right = f.download<uint8_t>(b, bytes);
        if (std::memcmp(left.data(), right.data(), bytes) != 0) {
            for (size_t i = 0; i < bytes; ++i) {
                if (left[i] != right[i]) {
                    std::fprintf(stderr, "%s differs at byte %zu: %u vs %u\n", name, i,
                                 unsigned(left[i]), unsigned(right[i]));
                    break;
                }
            }
            throw std::runtime_error(std::string(name) + " differs from split route");
        }
    };

    // Query (gated stride 512: one active tile plus one raw gate tile) and
    // indexer query (two 128-wide heads per tile).
    struct query_case {
        int size, stride, heads;
    };
    for (const auto & tc : {query_case{256, 512, 1}, query_case{128, 128, 4}}) {
        auto * w = weights(0x100u + tc.size);
        auto * x = activation();
        auto * nw = norm_weight(tc.size);
        auto * split_out = f.alloc(size_t(rows) * n_out * sizeof(float));
        auto * fused_out = f.alloc(size_t(rows) * n_out * sizeof(float));
        auto * split_plan = f.plan();
        add_gemm(split_plan, w, x, split_out);
        add_head_prep(split_plan, split_out, nw, tc.size, tc.stride, tc.heads);
        auto * fused_plan = f.plan();
        yuuka_op op{};
        op.code = YUUKA_OP_GEMM;
        // The indexer query case runs through the pre-P5.1 legacy route and
        // the query case through the production prefetched route; both must
        // match the split epilogue bit for bit.
        op.route = tc.size == 128 ? YUUKA_ROUTE_GEMM_F16_LEGACY : YUUKA_ROUTE_DEFAULT;
        op.flags = YUUKA_OP_FLAG_F16_ACT | YUUKA_OP_FLAG_ATTN_NORM_ROPE;
        op.buf[0] = w;
        op.buf[1] = x;
        op.buf[2] = fused_out;
        op.buf[3] = nw;
        op.n[0] = n_in;
        op.n[1] = n_out;
        op.n[2] = rows;
        op.n[3] = tc.size;
        op.n[4] = tc.stride;
        op.n[5] = rot_dim;
        op.u[0] = YUUKA_DTYPE_BF16;
        op.u[1] = YUUKA_GEMM_PATH_F16_128;
        op.f[0] = eps;
        op.f[1] = rope_base;
        check(yuuka_plan_add(fused_plan, &op), "add fused query attention projection");
        for (uint32_t pos : {0u, 37u, 191u}) {
            f.execute(split_plan, pos);
            f.execute(fused_plan, pos);
            compare_floats(tc.size == 256 ? "query projection epilogue" : "indexer query projection epilogue",
                           split_out, fused_out);
        }
    }

    // Key + value projections: norm + RoPE + paged KV store for K and direct
    // paged store for V, compared as whole pool bytes for every KV format.
    for (uint32_t pool_dtype : {YUUKA_DTYPE_F32, YUUKA_DTYPE_F16, YUUKA_DTYPE_Q8_0}) {
        auto * wk = weights(0x200u);
        auto * wv = weights(0x300u);
        auto * x = activation();
        auto * nw = norm_weight(head_dim);
        const auto table_data = reversed_table(capacity);
        auto * table = f.upload(table_data);
        const uint64_t row_bytes = ((n_out + 31) / 32) * 34;
        const size_t pool_bytes = size_t(capacity) * (pool_dtype == YUUKA_DTYPE_F32 ? n_out * 4 :
            pool_dtype == YUUKA_DTYPE_F16 ? n_out * 2 : row_bytes);
        std::vector<uint8_t> initial(pool_bytes);
        for (size_t i = 0; i < initial.size(); ++i) initial[i] = uint8_t((i * 29 + 7) & 0xFF);
        auto * split_k = f.alloc(pool_bytes);
        auto * split_v = f.alloc(pool_bytes);
        auto * fused_k = f.alloc(pool_bytes);
        auto * fused_v = f.alloc(pool_bytes);
        check(yuuka_memcpy_h2d(split_k, initial.data(), pool_bytes), "init split K pool");
        check(yuuka_memcpy_h2d(split_v, initial.data(), pool_bytes), "init split V pool");
        check(yuuka_memcpy_h2d(fused_k, initial.data(), pool_bytes), "init fused K pool");
        check(yuuka_memcpy_h2d(fused_v, initial.data(), pool_bytes), "init fused V pool");
        auto * split_plan = f.plan();
        auto * k_mid = f.alloc(size_t(rows) * n_out * sizeof(float));
        auto * v_mid = f.alloc(size_t(rows) * n_out * sizeof(float));
        add_gemm(split_plan, wk, x, k_mid);
        add_gemm(split_plan, wv, x, v_mid);
        add_head_prep(split_plan, k_mid, nw, head_dim, head_dim, 2);
        yuuka_op kv{};
        kv.code = YUUKA_OP_KV_WRITE;
        kv.route = YUUKA_ROUTE_KV_WRITE_PAGED_BATCH;
        kv.buf[0] = k_mid;
        kv.buf[1] = v_mid;
        kv.buf[2] = split_k;
        kv.buf[3] = split_v;
        kv.buf[4] = table;
        kv.n[0] = n_out;
        kv.n[1] = rows;
        kv.u[0] = block;
        kv.u[1] = capacity;
        kv.u[2] = pool_dtype;
        check(yuuka_plan_add(split_plan, &kv), "add split paged KV write");
        auto * fused_plan = f.plan();
        for (int kind = 0; kind < 2; ++kind) {
            yuuka_op op{};
            op.code = YUUKA_OP_GEMM;
            op.route = pool_dtype == YUUKA_DTYPE_F16 ? YUUKA_ROUTE_GEMM_F16_LEGACY
                                                     : YUUKA_ROUTE_DEFAULT;
            op.flags = YUUKA_OP_FLAG_F16_ACT | YUUKA_OP_FLAG_ATTN_KV_STORE |
                       (kind == 0 ? YUUKA_OP_FLAG_ATTN_NORM_ROPE : 0);
            op.buf[0] = kind == 0 ? wk : wv;
            op.buf[1] = x;
            op.buf[2] = kind == 0 ? fused_k : fused_v;
            op.buf[3] = table;
            if (kind == 0) op.buf[4] = nw;
            op.n[0] = n_in;
            op.n[1] = n_out;
            op.n[2] = rows;
            op.n[3] = kind == 0 ? head_dim : 0;
            op.n[4] = kind == 0 ? rot_dim : 0;
            op.n[5] = block;
            op.u[0] = YUUKA_DTYPE_BF16;
            op.u[1] = YUUKA_GEMM_PATH_F16_128;
            op.u[2] = capacity;
            op.u[3] = pool_dtype;
            op.f[0] = eps;
            op.f[1] = rope_base;
            check(yuuka_plan_add(fused_plan, &op), "add fused KV attention projection");
        }
        for (uint32_t pos : {37u, 200u}) {
            f.execute(split_plan, pos);
            f.execute(fused_plan, pos);
            compare_bytes("key projection epilogue", split_k, fused_k, pool_bytes);
            compare_bytes("value projection epilogue", split_v, fused_v, pool_bytes);
        }
    }
    std::printf("attention projection epilogues pass\n");
}

} // namespace

int main() {
    yuuka_device * device = nullptr;
    if (yuuka_device_open(0, &device) != YUUKA_OK) {
        std::fprintf(stderr, "SKIP: no HIP device: %s\n", yuuka_last_error());
        return 77;
    }
    try {
        Fixture f(device);
        f.init();
        for (uint32_t dtype : {YUUKA_DTYPE_F32, YUUKA_DTYPE_F16}) indexer_write(f, dtype);
        for (uint32_t dtype : {YUUKA_DTYPE_F32, YUUKA_DTYPE_F16, YUUKA_DTYPE_Q8_0}) {
            const AttentionFixture a(f, 24, 2, 256, dtype);
            decode(f, a, {2, 3, 4, 2047, 2048, 2049, 2051, 2052, 2053});
            prefill(f, a);
            prefill_dense_wmma(f, a, 0, 79, dtype != YUUKA_DTYPE_Q8_0);
            prefill_dense_wmma(f, a, 1920, 128, true);
            prefill_dense_wmma(f, a, 1985, 64, false);
            if (dtype != YUUKA_DTYPE_Q8_0) prefill_dense_wmma(f, a, 0, 79, false, true);
            const AttentionFixture sparse(f, 24, 2, 256, dtype, 2688);
            decode(f, sparse, {2052, 2053, 2054, 2055});
            for (int rows : {17, 64, 128, 512}) prefill_sparse_wmma(f, sparse, rows);
        }
        for (int rows : {2, 3, 4, 16, 73, 512}) select_tiled_f16(f, rows);
        // A different head count and width exercise the residual head tile and
        // the second K/output tile without relying on the default model shape.
        const AttentionFixture wide(f, 13, 1, 320, YUUKA_DTYPE_F32);
        decode(f, wide, {11});
        // Aligned pool bases do not align the physical rows of an odd stride.
        const AttentionFixture odd_stride(f, 13, 1, 257, YUUKA_DTYPE_F16);
        decode(f, odd_stride, {11});
        attention_projection_epilogues(f);
        // The Qwen4 target groups 16 query heads over 2 KV heads at the same
        // width, so the sparse and dense-window routes see an 8:1 ratio.
        for (uint32_t dtype : {YUUKA_DTYPE_F32, YUUKA_DTYPE_F16}) {
            const AttentionFixture target(f, 16, 2, 256, dtype);
            // An 8:1 group at head_dim 256 is a WMMA shape only for F16.
            const bool wmma = dtype == YUUKA_DTYPE_F16;
            prefill_dense_wmma(f, target, 0, 79, wmma);
            prefill_dense_wmma(f, target, 1920, 128, wmma);
        }
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    return 0;
}
