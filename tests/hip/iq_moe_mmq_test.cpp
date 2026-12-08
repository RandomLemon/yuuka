// Pins the IQ2_XXS, IQ2_S, and IQ3_S expert path of the grouped int8 WMMA (MMQ)
// route against the Q8_1 dp4a route and against a host reference over the same
// decoded weights.
//
// The route stages IQ expert rows through the dot8 decoders of
// kernels/hip/iq_decode.cuh and applies the codebook scale of a 16-value or a
// 32-value group inside the int8 WMMA tile. The tests below pin the three
// properties that decoder relies on:
//   - the staged digits and the scale slot of every codebook, by comparing the
//     MMQ projections element by element against the dp4a route at the same
//     slot positions (both consume the same Q8_1 digits, so only a decode or a
//     scale-granularity error separates them);
//   - the per-16 scale of IQ2_S, by building its scale bytes with the two
//     nibbles of one 32-value group far apart: applying the group scale per 32
//     values instead of per 16 would move the projection by more than the
//     tolerance;
//   - the whole pipeline against a host computation over the weights decoded by
//     yuuka_dequant_f16 and the host reproduction of the device Q8_1 pass.
//
// The routing arrays are written by the host so the bucket sizes are exact: a
// bucket of 1, J-1, J, J+1, or 3J+5 assignments cannot come from one top-k chunk
// because an expert that owns more than half of the assignments cannot be paired
// with a distinct expert in every row. moe_route itself is pinned by
// tests/hip/iq_moe_test.cpp and tests/hip/moe_test.cpp.

#include "yuuka_hip.h"

#include "iq_fixture.h"

#include <algorithm>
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
    yuuka_event * event = nullptr;
};

int setup(context & ctx) {
    if (yuuka_device_open(0, &ctx.device) != YUUKA_OK) {
        return 77;
    }
    CHECK_STATUS(yuuka_stream_create(ctx.device, &ctx.stream));
    CHECK_STATUS(yuuka_event_create(ctx.device, &ctx.event));
    return 0;
}

void teardown(context & ctx) {
    if (ctx.event != nullptr) yuuka_event_destroy(ctx.event);
    if (ctx.stream != nullptr) yuuka_stream_destroy(ctx.stream);
    if (ctx.device != nullptr) yuuka_device_close(ctx.device);
}

yuuka_buffer * upload(context & ctx, const void * data, uint64_t bytes) {
    yuuka_buffer * buffer = nullptr;
    if (yuuka_buffer_alloc(ctx.device, bytes, &buffer) != YUUKA_OK) {
        return nullptr;
    }
    if (data != nullptr && yuuka_memcpy_h2d(buffer, data, bytes) != YUUKA_OK) {
        yuuka_buffer_free(buffer);
        return nullptr;
    }
    return buffer;
}

float half_to_float(uint16_t h) {
    const bool negative = (h & 0x8000u) != 0;
    const int exponent = (h >> 10) & 0x1F;
    const int mantissa = h & 0x3FF;
    if (exponent == 0x1F) {
        return negative ? -INFINITY : INFINITY;
    }
    const double value = exponent == 0 ? std::ldexp(double(mantissa), -24)
                                      : std::ldexp(double(mantissa | 0x400), exponent - 25);
    return float(negative ? -value : value);
}

std::vector<uint8_t> from_hex(const char * text) {
    auto nibble = [](char c) -> uint8_t {
        if (c >= '0' && c <= '9') return uint8_t(c - '0');
        return uint8_t((c | 0x20) - 'a' + 10);
    };
    std::vector<uint8_t> out;
    for (const char * p = text; p[0] != '\0' && p[1] != '\0'; p += 2) {
        out.push_back(uint8_t((nibble(p[0]) << 4) | nibble(p[1])));
    }
    return out;
}

uint64_t block_bytes(uint32_t dtype) {
    return dtype == YUUKA_DTYPE_IQ2_XXS ? 66u
         : dtype == YUUKA_DTYPE_IQ2_S   ? 82u
                                        : 110u;
}

// ref_block returns the first block of each codebook from
// Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf, the same fixtures tests/hip/iq_moe_test.cpp
// and tensor/quant_test.go pin against ggml.
std::vector<uint8_t> ref_block(uint32_t dtype) {
    if (dtype == YUUKA_DTYPE_IQ2_XXS) {
        return from_hex(iq_reference_block("IQ2_XXS"));
    }
    if (dtype == YUUKA_DTYPE_IQ3_S) {
        return from_hex(iq_reference_block("IQ3_S"));
    }
    return from_hex(iq_reference_block("IQ2_S"));
}

// packed_row returns one expert weight row: the codebook fixture with its FP16
// block scale nudged per row, so neighbouring rows decode different values. For
// IQ2_S the eight group scale bytes are replaced by 0x0F, whose low and high
// nibble are the extreme scale indices of the 32-value group: the first sixteen
// values then decode against a scale that is 31 times smaller than the second
// sixteen, which is what makes a per-32 scale application visible.
std::vector<uint8_t> packed_row(uint32_t dtype, const std::vector<uint8_t> & block,
                                int row) {
    std::vector<uint8_t> out = block;
    out[0] = uint8_t((out[0] + 7 * row) & 0xFF);
    if (dtype == YUUKA_DTYPE_IQ2_S) {
        for (int i = 0; i < 8; ++i) {
            out[74 + i] = 0x0F;
        }
    }
    return out;
}

void fill_matrix(std::vector<uint8_t> & packed, uint32_t dtype,
                 const std::vector<uint8_t> & block, int rows) {
    const uint64_t bytes = block_bytes(dtype);
    packed.resize(size_t(rows) * bytes);
    for (int row = 0; row < rows; ++row) {
        const std::vector<uint8_t> value = packed_row(dtype, block, row);
        std::memcpy(packed.data() + size_t(row) * bytes, value.data(), bytes);
    }
}

// fill_matrix_wide builds a packed matrix whose rows span n_in values and whose
// 256-value block scales change across K blocks. The codebook fixture supplies
// the digits; only the FP16 scale mantissa and the IQ2_S group-scale bytes are
// varied, so every block stays finite and valid.
void fill_matrix_wide(std::vector<uint8_t> & packed, uint32_t dtype,
                      const std::vector<uint8_t> & block, int rows, int n_in,
                      int salt) {
    const int blocks = n_in / 256;
    const uint64_t bytes = block_bytes(dtype);
    packed.resize(size_t(rows) * size_t(blocks) * bytes);
    for (int row = 0; row < rows; ++row) {
        for (int b = 0; b < blocks; ++b) {
            std::vector<uint8_t> value = packed_row(dtype, block, row + salt + 5 * b);
            value[0] = uint8_t((value[0] + 17 * b + salt) & 0xFF);
            if (dtype == YUUKA_DTYPE_IQ2_S) {
                for (int i = 0; i < 8; ++i) {
                    value[74 + i] = 0x0F;
                }
            }
            std::memcpy(packed.data() + (size_t(row) * blocks + b) * bytes,
                        value.data(), bytes);
        }
    }
}

// dequant runs yuuka_dequant_f16 over one packed matrix and returns the decoded
// values as FP32. An empty result means the call failed.
std::vector<float> dequant(context & ctx, const std::vector<uint8_t> & packed,
                           uint64_t n_in, uint64_t n_out, uint32_t dtype) {
    const uint64_t elements = n_in * n_out;
    std::vector<float> out;
    yuuka_buffer * src = upload(ctx, packed.data(), packed.size());
    yuuka_buffer * dst = upload(ctx, nullptr, elements * 2);
    if (src == nullptr || dst == nullptr) {
        if (src != nullptr) yuuka_buffer_free(src);
        if (dst != nullptr) yuuka_buffer_free(dst);
        return out;
    }
    yuuka_status status =
        yuuka_dequant_f16(ctx.stream, dst, src, n_in, n_out, dtype, ctx.event);
    if (status == YUUKA_OK) {
        status = yuuka_event_wait(ctx.event);
    }
    if (status == YUUKA_OK) {
        std::vector<uint16_t> halves(elements);
        status = yuuka_memcpy_d2h(halves.data(), dst, elements * 2);
        if (status == YUUKA_OK) {
            out.resize(elements);
            for (uint64_t i = 0; i < elements; ++i) {
                out[i] = half_to_float(halves[i]);
            }
        }
    }
    if (status != YUUKA_OK) {
        std::fprintf(stderr, "dequant dtype %u failed: %s\n", dtype, yuuka_last_error());
        out.clear();
    }
    yuuka_buffer_free(src);
    yuuka_buffer_free(dst);
    return out;
}

// quantize_q8_1_host reproduces the device Q8_1 quantizer for a matrix of whole
// 32-value blocks: the scale is amax/127 and each value becomes digit * scale.
// That is the value both routes see; the IQ codebooks do not use the block sum
// that the K-quant minimum term reads.
std::vector<float> quantize_q8_1_host(const std::vector<float> & x) {
    std::vector<float> out(x.size());
    for (size_t base = 0; base + 32 <= x.size(); base += 32) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            amax = std::fmax(amax, std::fabs(x[base + i]));
        }
        const float scale = amax / 127.0f;
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float digit =
                std::fmax(-127.0f, std::fmin(127.0f, std::rint(x[base + i] * inv)));
            out[base + i] = digit * scale;
        }
    }
    return out;
}

struct buffers {
    yuuka_buffer * norm = nullptr;
    yuuka_buffer * norm_q8 = nullptr;
    yuuka_buffer * norm_ds = nullptr;
    yuuka_buffer * weights = nullptr;
    yuuka_buffer * counts = nullptr;
    yuuka_buffer * assign_rows = nullptr;
    yuuka_buffer * assign_slots = nullptr;
    yuuka_buffer * offsets = nullptr;
    yuuka_buffer * gate_w = nullptr;
    yuuka_buffer * up_w = nullptr;
    yuuka_buffer * down_w = nullptr;
    yuuka_buffer * gate_out = nullptr;
    yuuka_buffer * up_out = nullptr;
    yuuka_buffer * act_q8 = nullptr;
    yuuka_buffer * act_ds = nullptr;
    yuuka_buffer * expert_out = nullptr;
    yuuka_buffer * x = nullptr;
};

void free_buffers(buffers & b) {
    yuuka_buffer * all[] = {b.norm, b.norm_q8, b.norm_ds, b.weights, b.counts,
                            b.assign_rows, b.assign_slots, b.offsets, b.gate_w, b.up_w, b.down_w,
                            b.gate_out, b.up_out, b.act_q8, b.act_ds, b.expert_out,
                            b.x};
    for (yuuka_buffer * buffer : all) {
        if (buffer != nullptr) yuuka_buffer_free(buffer);
    }
    b = buffers{};
}

bool alloc_buffers(context & ctx, buffers & b, int rows, int experts, int used,
                   int hidden, int ffn, const std::vector<uint8_t> & gate_packed,
                   const std::vector<uint8_t> & up_packed,
                   const std::vector<uint8_t> & down_packed,
                   const std::vector<float> & norm, const std::vector<float> & weights,
                   const std::vector<int32_t> & counts,
                   const std::vector<int32_t> & assign_rows,
                   const std::vector<int32_t> & assign_slots) {
    const int slots = rows * used;
    b.norm = upload(ctx, norm.data(), norm.size() * 4);
    b.norm_q8 = upload(ctx, nullptr, uint64_t(rows) * hidden);
    b.norm_ds = upload(ctx, nullptr, uint64_t(rows) * (hidden / 32) * 8);
    b.weights = upload(ctx, weights.data(), weights.size() * 4);
    b.counts = upload(ctx, counts.data(), counts.size() * 4);
    b.assign_rows = upload(ctx, assign_rows.data(), assign_rows.size() * 4);
    b.assign_slots = upload(ctx, assign_slots.data(), assign_slots.size() * 4);
    b.gate_w = upload(ctx, gate_packed.data(), gate_packed.size());
    b.up_w = upload(ctx, up_packed.data(), up_packed.size());
    b.down_w = upload(ctx, down_packed.data(), down_packed.size());
    b.gate_out = upload(ctx, nullptr, uint64_t(slots) * ffn * 4);
    b.up_out = upload(ctx, nullptr, uint64_t(slots) * ffn * 4);
    b.act_q8 = upload(ctx, nullptr, uint64_t(slots) * ffn);
    b.act_ds = upload(ctx, nullptr, uint64_t(slots) * (ffn / 32) * 8);
    b.expert_out = upload(ctx, nullptr, uint64_t(slots) * hidden * 4);
    b.x = upload(ctx, nullptr, uint64_t(rows) * hidden * 4);
    return b.norm != nullptr && b.norm_q8 != nullptr && b.norm_ds != nullptr &&
           b.weights != nullptr && b.counts != nullptr && b.assign_rows != nullptr &&
           b.assign_slots != nullptr && b.gate_w != nullptr && b.up_w != nullptr &&
           b.down_w != nullptr && b.gate_out != nullptr && b.up_out != nullptr &&
           b.act_q8 != nullptr && b.act_ds != nullptr && b.expert_out != nullptr &&
           b.x != nullptr;
}

// route selects the expert projections the plan runs: the int8 WMMA route or the
// Q8_1 dp4a route the former replaces. Both consume the same Q8_1 activation
// tile and the same routing arrays.
enum route { kRouteMMQ, kRouteQ8, kRouteFusedMMQ };

yuuka_status add_op(yuuka_plan * plan, yuuka_op & op) {
    const yuuka_status status = yuuka_plan_add(plan, &op);
    op = yuuka_op{};
    return status;
}

// run_route executes the routed-expert pipeline over a zero residual row and
// returns the weighted expert output, plus the gate and up tiles when gate_up is
// set. With gate_up false only the down projection runs, over whatever Q8_1
// SwiGLU tile is already in the buffers, which is how the two down kernels are
// compared over identical activation digits.
int run_route(context & ctx, route kind, buffers & b, int rows, int experts, int used,
              int hidden, int ffn, int tile_j, uint32_t dtype, uint32_t down_dtype,
              bool gate_up, std::vector<float> & gate, std::vector<float> & up,
              std::vector<float> & out) {
    const int slots = rows * used;
    yuuka_plan * plan = nullptr;
    CHECK_STATUS(yuuka_plan_create(ctx.device, &plan));
    // Every op of the pipeline is added in order; the first rejection is
    // reported instead of executing a partial plan.
    yuuka_status add_status = YUUKA_OK;
    auto add = [&](yuuka_op & op) {
        if (add_status == YUUKA_OK) {
            add_status = add_op(plan, op);
        }
    };
    yuuka_op op{};
    const bool fused = kind == kRouteFusedMMQ;
    if (gate_up) {
        op.code = YUUKA_OP_QUANT_Q8_1;
        op.buf[0] = b.norm;
        op.buf[1] = b.norm_q8;
        op.buf[2] = b.norm_ds;
        op.n[0] = hidden;
        op.n[1] = rows;
        add(op);

        if (kind != kRouteQ8) {
            op.code = YUUKA_OP_MOE_GATE_UP_MMQ;
            op.n[5] = tile_j;
        } else {
            op.code = YUUKA_OP_MOE_GATE_UP_Q8;
        }
        op.buf[0] = b.norm_q8;
        op.buf[1] = b.norm_ds;
        op.buf[2] = b.gate_w;
        op.buf[3] = b.up_w;
        op.buf[4] = b.counts;
        op.buf[5] = b.assign_rows;
        op.buf[6] = b.assign_slots;
        op.buf[7] = fused ? b.act_q8 : b.gate_out;
        op.buf[8] = fused ? b.act_ds : b.up_out;
        op.buf[9] = b.offsets;
        op.n[0] = hidden;
        op.n[1] = ffn;
        op.n[2] = rows;
        op.n[3] = experts;
        op.n[4] = used;
        op.u[0] = dtype;
        if (fused) {
            op.u[1] = 2;
            CHECK(yuuka_plan_add(plan, &op) == YUUKA_ERR_UNSUPPORTED);
            op.u[1] = YUUKA_MOE_GATE_UP_MMQ_SWIGLU_Q8;
            yuuka_op invalid = op;
            invalid.buf[8] = b.act_q8;
            CHECK(yuuka_plan_add(plan, &invalid) == YUUKA_ERR_INVALID_ARGUMENT);
            invalid = op;
            invalid.buf[8] = b.offsets;
            CHECK(yuuka_plan_add(plan, &invalid) == YUUKA_ERR_INVALID_ARGUMENT);
            invalid.buf[8] = invalid.buf[9] = b.up_out;
            CHECK(yuuka_plan_add(plan, &invalid) == YUUKA_ERR_INVALID_ARGUMENT);
            invalid = op;
            invalid.buf[7] = b.gate_out;
            invalid.off[7] = 4;
            CHECK(yuuka_plan_add(plan, &invalid) == YUUKA_ERR_INVALID_ARGUMENT);
        }
        add(op);

        if (!fused) {
            op.code = YUUKA_OP_SILU_MUL_QUANT_Q8_1;
            op.buf[0] = b.gate_out;
            op.buf[1] = b.up_out;
            op.buf[2] = b.act_q8;
            op.buf[3] = b.act_ds;
            op.n[0] = ffn;
            op.n[1] = slots;
            add(op);
        }
    }

    if (kind != kRouteQ8) {
        op.code = YUUKA_OP_MOE_DOWN_MMQ;
        op.n[5] = tile_j;
    } else {
        op.code = YUUKA_OP_MOE_DOWN_Q8;
    }
    op.buf[0] = b.act_q8;
    op.buf[1] = b.act_ds;
    op.buf[2] = b.down_w;
    op.buf[3] = b.counts;
    op.buf[4] = b.assign_rows;
    op.buf[5] = b.assign_slots;
    op.buf[6] = b.expert_out;
    op.buf[7] = b.offsets;
    op.n[0] = ffn;
    op.n[1] = hidden;
    op.n[2] = rows;
    op.n[3] = experts;
    op.n[4] = used;
    op.u[0] = down_dtype;
    add(op);

    op.code = YUUKA_OP_MOE_REDUCE_ADD;
    op.buf[0] = b.x;
    op.buf[1] = b.expert_out;
    op.buf[2] = b.weights;
    op.n[0] = hidden;
    op.n[1] = rows;
    op.n[2] = used;
    add(op);

    if (add_status != YUUKA_OK) {
        std::fprintf(stderr, "plan build failed: %s\n", yuuka_last_error());
        yuuka_plan_destroy(plan);
        return 1;
    }
    std::vector<float> zero(size_t(rows) * hidden, 0.0f);
    CHECK_STATUS(yuuka_memcpy_h2d(b.x, zero.data(), zero.size() * 4));
    yuuka_status status = yuuka_plan_execute(plan, ctx.stream, 0, 0, 1, ctx.event);
    if (status == YUUKA_OK) status = yuuka_event_wait(ctx.event);
    yuuka_plan_destroy(plan);
    if (status != YUUKA_OK) {
        std::fprintf(stderr, "plan execute failed: %s\n", yuuka_last_error());
        return 1;
    }
    if (gate_up && !fused) {
        gate.resize(size_t(slots) * ffn);
        up.resize(size_t(slots) * ffn);
        CHECK_STATUS(yuuka_memcpy_d2h(gate.data(), b.gate_out, gate.size() * 4));
        CHECK_STATUS(yuuka_memcpy_d2h(up.data(), b.up_out, up.size() * 4));
    }
    out.resize(size_t(slots) * hidden);
    CHECK_STATUS(yuuka_memcpy_d2h(out.data(), b.expert_out, out.size() * 4));
    return 0;
}

// worst_diff returns the largest absolute difference and the largest reference
// magnitude, so a failure reports the scale the tolerance acts on.
void worst_diff(const std::vector<float> & got, const std::vector<float> & want,
                float & worst, float & magnitude) {
    worst = 0.0f;
    magnitude = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        worst = std::fmax(worst, std::fabs(got[i] - want[i]));
        magnitude = std::fmax(magnitude, std::fabs(want[i]));
    }
}

struct fused_format {
    uint32_t dtype;
    int elements;
    int bytes;
};

std::vector<uint8_t> fused_weights(fused_format format, int rows, int width, std::mt19937 & rng) {
    const size_t blocks = size_t(rows) * (width / format.elements);
    std::vector<uint8_t> packed(blocks * format.bytes);
    for (size_t off = 0; off < packed.size(); off += format.bytes) {
        uint8_t * block = packed.data() + off;
        for (int i = 0; i < format.bytes; ++i) block[i] = uint8_t(rng());
        // Fix the FP16 exponent and vary the mantissa between blocks.
        block[1] = 0x1c;
        if (format.dtype == YUUKA_DTYPE_Q4_K) {
            block[3] = 0x18;
        }
    }
    return packed;
}

int check_fused_case(context & ctx, fused_format format, int tile_j,
                     int flat_rows = 0, int flat_experts = 512) {
    constexpr int hidden = 256, ffn = 256, used = 2;
    std::vector<int32_t> counts{1, tile_j - 1, tile_j, 0, tile_j + 1, 2 * tile_j + 3};
    const int rows = flat_rows != 0 ? flat_rows : (5 * tile_j + 4) / used;
    const int slots = rows * used;
    if (flat_rows != 0) {
        counts.assign(flat_experts, 0);
        int remaining = slots;
        int e = 5;
        for (int count : {1, 16, 17, 32, 33, 64, 65, 300}) {
            if (count <= remaining && count <= rows) {
                counts[e] = count;
                remaining -= count;
            }
            e += 5;
        }
        for (e = 88; remaining > 0; e += 2) {
            counts[e] = std::min(8, remaining);
            remaining -= counts[e];
        }
    }
    const int experts = int(counts.size());
    std::vector<int32_t> offsets(experts), rr(slots), ss(slots), order(slots);
    for (int e = 1; e < experts; ++e) offsets[e] = offsets[e - 1] + counts[e - 1];
    CHECK(offsets.back() + counts.back() == slots);
    std::mt19937 rng(407u + format.dtype);
    for (int j = 0; j < slots; ++j) order[j] = j;
    if (flat_rows == 0) std::shuffle(order.begin(), order.end(), rng);
    for (int j = 0; j < slots; ++j) {
        rr[j] = flat_rows != 0 ? order[j] % rows : order[j] / used;
        ss[j] = flat_rows != 0 ? order[j] / rows : order[j] % used;
    }
    std::vector<float> norm(rows * hidden), weights(slots, 0.5f);
    std::uniform_real_distribution<float> values(-0.25f, 0.25f);
    for (auto & v : norm) v = values(rng);
    std::fill_n(norm.begin(), hidden, 0.0f);
    auto gate_w = fused_weights(format, experts * ffn, hidden, rng);
    auto up_w = fused_weights(format, experts * ffn, hidden, rng);
    auto down_w = fused_weights(format, experts * hidden, ffn, rng);
    buffers b;
    struct cleanup {
        buffers & value;
        ~cleanup() { free_buffers(value); }
    } guard{b};
    CHECK(alloc_buffers(ctx, b, rows, experts, used, hidden, ffn, gate_w, up_w,
                        down_w, norm, weights, counts, rr, ss));
    b.offsets = upload(ctx, offsets.data(), offsets.size() * sizeof(int32_t));
    CHECK(b.offsets != nullptr);
    std::vector<float> gate, up, split, fused;
    CHECK(run_route(ctx, kRouteMMQ, b, rows, experts, used, hidden, ffn, tile_j,
                    format.dtype, format.dtype, true, gate, up, split) == 0);
    std::vector<int8_t> split_q(slots * ffn), fused_q(split_q.size(), -128);
    std::vector<float> split_ds(slots * (ffn / 32) * 2), fused_ds(split_ds.size(), NAN);
    const size_t scale_bytes = split_ds.size() * sizeof(float);
    CHECK_STATUS(yuuka_memcpy_d2h(split_q.data(), b.act_q8, split_q.size()));
    CHECK_STATUS(yuuka_memcpy_d2h(split_ds.data(), b.act_ds, scale_bytes));
    CHECK_STATUS(yuuka_memcpy_h2d(b.act_q8, fused_q.data(), fused_q.size()));
    CHECK_STATUS(yuuka_memcpy_h2d(b.act_ds, fused_ds.data(), scale_bytes));
    fused.assign(split.size(), NAN);
    CHECK_STATUS(yuuka_memcpy_h2d(b.expert_out, fused.data(), fused.size() * sizeof(float)));
    CHECK(run_route(ctx, kRouteFusedMMQ, b, rows, experts, used, hidden, ffn, tile_j,
                    format.dtype, format.dtype, true, gate, up, fused) == 0);
    CHECK_STATUS(yuuka_memcpy_d2h(fused_q.data(), b.act_q8, fused_q.size()));
    CHECK_STATUS(yuuka_memcpy_d2h(fused_ds.data(), b.act_ds, scale_bytes));

    for (size_t i = 0; i < split_q.size(); ++i) {
        CHECK(fused_q[i] != -128 && std::abs(int(split_q[i]) - int(fused_q[i])) <= 1);
    }
    for (size_t i = 0; i < split_ds.size(); i += 2) {
        CHECK(std::fabs(fused_ds[i] - split_ds[i]) <= 1e-5f * std::fabs(split_ds[i]));
        const size_t offset = (i / 2) * 32;
        int sum = 0;
        for (size_t j = offset; j < offset + 32; ++j) sum += fused_q[j];
        CHECK(fused_ds[i + 1] == fused_ds[i] * float(sum));
    }
    for (size_t i = 0; i < split.size(); ++i) {
        CHECK(std::fabs(fused[i] - split[i]) <= 2e-3f);
    }
    // Reconstruct the exact Q8_1 inputs and independently dot them against
    // dequantized weights. Sample both sides of each WMMA fragment boundary.
    const auto check_projection = [&](const auto & packed, const auto & qs, const auto & ds,
                                      const auto & got, int width, int channels, bool by_slot) {
        const int columns[] = {0, 15, 16, 63, 64, 127, 128, channels - 1};
        constexpr int samples = std::size(columns);
        const int stride = width / format.elements * format.bytes;
        std::vector<uint8_t> sample_weights;
        for (int e = 0; e < experts; ++e) {
            if (counts[e] == 0) continue;
            for (int col : columns) {
                const auto first = packed.begin() + (size_t(e) * channels + col) * stride;
                sample_weights.insert(sample_weights.end(), first, first + stride);
            }
        }
        const auto weights = dequant(ctx, sample_weights, width,
                                     int(sample_weights.size() / stride), format.dtype);
        CHECK(!weights.empty());
        size_t row_offset = 0;
        for (int e = 0; e < experts; ++e) {
            if (counts[e] == 0) continue;
            for (int j = offsets[e]; j < offsets[e] + counts[e]; ++j) {
                const int slot = rr[j] * used + ss[j];
                const int act = by_slot ? slot : rr[j];
                for (int c = 0; c < samples; ++c) {
                    const float * weight = &weights[(row_offset + c) * width];
                    double expected = 0.0, magnitude = 0.0;
                    for (int k = 0; k < width; ++k) {
                        const float scale = ds[2 * (act * (width / 32) + k / 32)];
                        const double product = double(weight[k]) * scale * qs[act * width + k];
                        expected += product;
                        magnitude += std::fabs(product);
                    }
                    // The dequantizer rounds the reference weights to binary16.
                    CHECK(std::fabs(got[slot * channels + columns[c]] - expected) <=
                          1e-3 * (1.0 + magnitude));
                }
            }
            row_offset += samples;
        }
        return 0;
    };
    CHECK(check_projection(down_w, split_q, split_ds, split, ffn, hidden, true) == 0);
    if (flat_rows != 0) {
        std::vector<int8_t> norm_q(rows * hidden);
        std::vector<float> norm_ds(rows * (hidden / 32) * 2);
        CHECK_STATUS(yuuka_memcpy_d2h(norm_q.data(), b.norm_q8, norm_q.size()));
        CHECK_STATUS(yuuka_memcpy_d2h(norm_ds.data(), b.norm_ds, norm_ds.size() * sizeof(float)));
        CHECK(check_projection(gate_w, norm_q, norm_ds, gate, hidden, ffn, false) == 0);
        CHECK(check_projection(up_w, norm_q, norm_ds, up, hidden, ffn, false) == 0);
    }
    std::printf("  fused gate/up dtype=%u J=%d: %d assignments from %d experts\n",
                format.dtype, tile_j, slots, experts);
    return 0;
}

// check_case runs one (dtype, tile_j) cell end to end.
int check_case(context & ctx, uint32_t dtype, int tile_j) {
    const int experts = 6, used = 1, hidden = 256, ffn = 256;
    // One bucket per size, plus an empty bucket: every planned launch includes
    // experts that received no assignment at all, so their blocks must return
    // without staging or writing anything.
    const int counts_host[6] = {1, tile_j - 1, tile_j, tile_j + 1, 3 * tile_j + 5, 0};
    int rows = 0;
    for (int e = 0; e < experts; ++e) {
        rows += counts_host[e];
    }
    const int slots = rows * used;
    const uint64_t block = block_bytes(dtype);
    const std::vector<uint8_t> fixture = ref_block(dtype);
    CHECK(uint64_t(fixture.size()) == block);

    std::vector<std::vector<uint8_t>> packed(3);
    fill_matrix(packed[0], dtype, fixture, experts * ffn);
    fill_matrix(packed[1], dtype, fixture, experts * ffn);
    fill_matrix(packed[2], dtype, fixture, experts * hidden);

    const std::vector<float> gate_host = dequant(ctx, packed[0], hidden, experts * ffn,
                                                dtype);
    const std::vector<float> up_host = dequant(ctx, packed[1], hidden, experts * ffn,
                                              dtype);
    const std::vector<float> down_host = dequant(ctx, packed[2], ffn, experts * hidden,
                                                dtype);
    CHECK(!gate_host.empty() && !up_host.empty() && !down_host.empty());

    std::mt19937 rng(4242u + uint32_t(dtype) * 31u + uint32_t(tile_j));
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> norm(size_t(rows) * hidden);
    for (float & v : norm) v = dist(rng);

    // The routing arrays: bucket e holds counts[e] assignments whose activation
    // rows are a shuffled permutation of the chunk, so the gather is not a
    // contiguous walk and no two assignments share an activation row (which
    // would make two slots collide).
    std::vector<int32_t> tile_rows(rows);
    for (int i = 0; i < rows; ++i) tile_rows[i] = i;
    std::shuffle(tile_rows.begin(), tile_rows.end(), rng);
    std::vector<int32_t> counts(experts, 0), assign_rows(size_t(experts) * slots, 0),
        assign_slots(size_t(experts) * slots, 0);
    int next_row = 0;
    for (int e = 0; e < experts; ++e) {
        counts[e] = counts_host[e];
        for (int k = 0; k < counts_host[e]; ++k) {
            const int64_t j = int64_t(e) * rows * used + k;
            assign_rows[j] = tile_rows[next_row++];
        }
    }
    CHECK(next_row == rows);
    std::vector<float> weights(size_t(rows) * used, 1.0f);

    buffers b;
    if (!alloc_buffers(ctx, b, rows, experts, used, hidden, ffn, packed[0], packed[1],
                       packed[2], norm, weights, counts, assign_rows, assign_slots)) {
        std::fprintf(stderr, "buffer allocation failed\n");
        free_buffers(b);
        return 1;
    }

    // The dp4a pipeline runs first, so both routes read the same Q8_1 activation
    // tile; the WMMA run then leaves its own SwiGLU Q8_1 tile in the buffers for
    // the down comparison. The dp4a pipeline's own expert output is not
    // compared: it reads the SwiGLU tile that pipeline requantized from slightly
    // different gate/up sums, so its last stage is not the same input problem.
    std::vector<float> gate_mmq, up_mmq, out_mmq, gate_q8, up_q8, out_q8_pipeline;
    if (run_route(ctx, kRouteQ8, b, rows, experts, used, hidden, ffn, tile_j, dtype,
                  dtype, true, gate_q8, up_q8, out_q8_pipeline) != 0 ||
        run_route(ctx, kRouteMMQ, b, rows, experts, used, hidden, ffn, tile_j, dtype,
                  dtype, true, gate_mmq, up_mmq, out_mmq) != 0) {
        free_buffers(b);
        return 1;
    }

    // The dp4a route and the WMMA route decode the same digits and consume the
    // same Q8_1 values, so an element-by-element comparison at the same slot
    // positions pins the staged digits, the scale slot, and the scatter.
    std::printf("  cell dtype %u rows %d tile_j %d\n", dtype, rows, tile_j);
    std::fflush(stdout);
    float gate_route = 0.0f, gate_scale = 1.0f, up_route = 0.0f, up_scale = 1.0f;
    worst_diff(gate_mmq, gate_q8, gate_route, gate_scale);
    worst_diff(up_mmq, up_q8, up_route, up_scale);
    std::printf("  gate q8 %.4g/%.4g up q8 %.4g/%.4g\n", gate_route, gate_scale,
                up_route, up_scale);
    std::fflush(stdout);
    CHECK(gate_route <= 1e-5f * gate_scale);
    CHECK(up_route <= 1e-5f * up_scale);

    // Host reference over the decoded weights and the host Q8_1 values. The
    // reference weights are the F16 decode of the same blocks, which is the
    // documented 2e-2 bound of the Q8_1 expert route.
    std::vector<float> gate_ref(size_t(slots) * ffn, 0.0f);
    std::vector<float> up_ref(size_t(slots) * ffn, 0.0f);
    for (int e = 0; e < experts; ++e) {
        for (int k = 0; k < counts[e]; ++k) {
            const int64_t j = int64_t(e) * rows * used + k;
            const int slot = assign_rows[j] * used + assign_slots[j];
            const std::vector<float> x = quantize_q8_1_host(
                std::vector<float>(norm.begin() + int64_t(assign_rows[j]) * hidden,
                                   norm.begin() + int64_t(assign_rows[j] + 1) * hidden));
            for (int n = 0; n < ffn; ++n) {
                const float * gate_row = &gate_host[(int64_t(e) * ffn + n) * hidden];
                const float * up_row = &up_host[(int64_t(e) * ffn + n) * hidden];
                float g = 0.0f;
                float u = 0.0f;
                for (int i = 0; i < hidden; ++i) {
                    g += gate_row[i] * x[i];
                    u += up_row[i] * x[i];
                }
                gate_ref[int64_t(slot) * ffn + n] = g;
                up_ref[int64_t(slot) * ffn + n] = u;
            }
        }
    }
    float gate_ref_diff = 0.0f, gate_ref_scale = 1.0f, up_ref_diff = 0.0f,
          up_ref_scale = 1.0f;
    worst_diff(gate_mmq, gate_ref, gate_ref_diff, gate_ref_scale);
    worst_diff(up_mmq, up_ref, up_ref_diff, up_ref_scale);
    CHECK(gate_ref_diff <= 2e-2f * gate_ref_scale);
    CHECK(up_ref_diff <= 2e-2f * up_ref_scale);

    // The down projection is compared over the Q8_1 SwiGLU tile the WMMA run
    // produced: the dp4a down kernel is run again over that tile, so both kernels
    // consume identical activation digits and the comparison covers the down
    // staging and the slot activation read without the requantization step in
    // between.
    std::vector<int8_t> act_q8(size_t(slots) * ffn);
    std::vector<float> act_ds(size_t(slots) * (ffn / 32) * 2);
    CHECK_STATUS(yuuka_memcpy_d2h(act_q8.data(), b.act_q8, act_q8.size()));
    CHECK_STATUS(yuuka_memcpy_d2h(act_ds.data(), b.act_ds, act_ds.size() * 4));
    std::vector<float> down_q8;
    if (run_route(ctx, kRouteQ8, b, rows, experts, used, hidden, ffn, tile_j, dtype,
                  dtype, false, gate_q8, up_q8, down_q8) != 0) {
        free_buffers(b);
        return 1;
    }
    float down_route = 0.0f, down_scale = 1.0f;
    worst_diff(out_mmq, down_q8, down_route, down_scale);
    CHECK(down_route <= 1e-5f * down_scale);

    std::vector<float> out_ref(size_t(slots) * hidden, 0.0f);
    for (int e = 0; e < experts; ++e) {
        for (int k = 0; k < counts[e]; ++k) {
            const int64_t j = int64_t(e) * rows * used + k;
            const int slot = assign_rows[j] * used + assign_slots[j];
            for (int n = 0; n < hidden; ++n) {
                const float * row = &down_host[(int64_t(e) * hidden + n) * ffn];
                float value = 0.0f;
                for (int i = 0; i < ffn; ++i) {
                    value += float(act_q8[int64_t(slot) * ffn + i]) *
                             act_ds[int64_t(slot) * (ffn / 32) * 2 + (i / 32) * 2] *
                             row[i];
                }
                out_ref[int64_t(slot) * hidden + n] = value;
            }
        }
    }
    float down_ref_diff = 0.0f, down_ref_scale = 1.0f;
    worst_diff(out_mmq, out_ref, down_ref_diff, down_ref_scale);
    free_buffers(b);
    CHECK(down_ref_diff <= 2e-2f * down_ref_scale);

    std::printf("  dtype %u rows %d tile_j %d buckets %d/%d/%d/%d/%d: "
                "gate q8 %.3g/%.3g ref %.3g/%.3g up q8 %.3g/%.3g ref %.3g/%.3g "
                "down q8 %.3g/%.3g ref %.3g/%.3g\n",
                dtype, rows, tile_j, counts_host[0], counts_host[1], counts_host[2],
                counts_host[3], counts_host[4], gate_route, gate_scale, gate_ref_diff,
                gate_ref_scale, up_route, up_scale, up_ref_diff, up_ref_scale,
                down_route, down_scale, down_ref_diff, down_ref_scale);
    std::fflush(stdout);
    return 0;
}

// check_direct_case runs the measured qwen35moe gate/up cell through the direct
// IQ2_XXS layout: 512 tokens, 17 experts, top-8, hidden 2048, expert FFN 512,
// and 32-assignment tiles. Expert 16 is empty; the replaced slots make bucket
// sizes 1, 15, 31, 32, 33, 63, 97, and 127, which covers exact tile boundaries,
// tails, and multi-tile buckets. Every bucket is shuffled with a fixed seed.
// All slots are compared with dp4a on the same Q8_1 digits, and sampled
// channels are compared with the independent host arithmetic over the decoded
// weights.
int check_direct_case(context & ctx, uint32_t down_dtype) {
    constexpr int experts = 17, used = 8, hidden = 2048, ffn = 512, rows = 512;
    constexpr int tile_j = 32;
    const uint32_t gate_dtype = YUUKA_DTYPE_IQ2_XXS;
    const int slots = rows * used;
    CHECK(down_dtype == YUUKA_DTYPE_IQ2_S || down_dtype == YUUKA_DTYPE_IQ3_S);

    std::vector<std::vector<uint8_t>> packed(3);
    fill_matrix_wide(packed[0], gate_dtype, ref_block(gate_dtype), experts * ffn,
                     hidden, 11);
    fill_matrix_wide(packed[1], gate_dtype, ref_block(gate_dtype), experts * ffn,
                     hidden, 23);
    fill_matrix_wide(packed[2], down_dtype, ref_block(down_dtype), experts * hidden,
                     ffn, 37);

    const std::vector<float> gate_host =
        dequant(ctx, packed[0], hidden, experts * ffn, gate_dtype);
    const std::vector<float> up_host =
        dequant(ctx, packed[1], hidden, experts * ffn, gate_dtype);
    const std::vector<float> down_host =
        dequant(ctx, packed[2], ffn, experts * hidden, down_dtype);
    CHECK(!gate_host.empty() && !up_host.empty() && !down_host.empty());

    std::mt19937 rng(9001u + uint32_t(down_dtype));
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> norm(size_t(rows) * hidden);
    for (float & v : norm) v = dist(rng);

    const int replace_after[used] = {1, 15, 31, 32, 33, 63, 97, 127};
    std::vector<int32_t> counts(experts, 0);
    std::vector<int32_t> assign_rows(size_t(experts) * slots, 0);
    std::vector<int32_t> assign_slots(size_t(experts) * slots, 0);
    for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < used; ++s) {
            int e = (r + s) % 8;
            if (r < replace_after[s]) e = 8 + s;
            const int64_t j = int64_t(e) * slots + counts[e]++;
            assign_rows[j] = r;
            assign_slots[j] = s;
        }
    }
    CHECK(counts[16] == 0);
    for (int e = 0; e < experts; ++e) {
        std::vector<std::pair<int32_t, int32_t>> entries;
        entries.reserve(counts[e]);
        for (int k = 0; k < counts[e]; ++k) {
            const int64_t j = int64_t(e) * slots + k;
            entries.emplace_back(assign_rows[j], assign_slots[j]);
        }
        std::shuffle(entries.begin(), entries.end(), rng);
        for (int k = 0; k < counts[e]; ++k) {
            const int64_t j = int64_t(e) * slots + k;
            assign_rows[j] = entries[k].first;
            assign_slots[j] = entries[k].second;
        }
    }
    std::vector<float> weights(size_t(rows) * used, 1.0f);

    buffers b;
    if (!alloc_buffers(ctx, b, rows, experts, used, hidden, ffn, packed[0], packed[1],
                       packed[2], norm, weights, counts, assign_rows, assign_slots)) {
        std::fprintf(stderr, "direct IQ2 buffer allocation failed\n");
        free_buffers(b);
        return 1;
    }

    std::vector<float> gate_mmq, up_mmq, out_mmq, gate_q8, up_q8, out_q8_pipeline;
    if (run_route(ctx, kRouteQ8, b, rows, experts, used, hidden, ffn, tile_j,
                  gate_dtype, down_dtype, true, gate_q8, up_q8, out_q8_pipeline) != 0 ||
        run_route(ctx, kRouteMMQ, b, rows, experts, used, hidden, ffn, tile_j,
                  gate_dtype, down_dtype, true, gate_mmq, up_mmq, out_mmq) != 0) {
        free_buffers(b);
        return 1;
    }
    float gate_route = 0.0f, gate_scale = 1.0f, up_route = 0.0f, up_scale = 1.0f;
    worst_diff(gate_mmq, gate_q8, gate_route, gate_scale);
    worst_diff(up_mmq, up_q8, up_route, up_scale);
    CHECK(gate_route <= 1e-5f * gate_scale);
    CHECK(up_route <= 1e-5f * up_scale);

    std::vector<int8_t> act_q8(size_t(slots) * ffn);
    std::vector<float> act_ds(size_t(slots) * (ffn / 32) * 2);
    CHECK_STATUS(yuuka_memcpy_d2h(act_q8.data(), b.act_q8, act_q8.size()));
    CHECK_STATUS(yuuka_memcpy_d2h(act_ds.data(), b.act_ds, act_ds.size() * 4));
    std::vector<float> down_q8;
    if (run_route(ctx, kRouteQ8, b, rows, experts, used, hidden, ffn, tile_j,
                  gate_dtype, down_dtype, false, gate_q8, up_q8, down_q8) != 0) {
        free_buffers(b);
        return 1;
    }
    float down_route = 0.0f, down_scale = 1.0f;
    worst_diff(out_mmq, down_q8, down_route, down_scale);
    CHECK(down_route <= 1e-5f * down_scale);

    // Sample the first, middle, and last assignment of every nonempty bucket
    // and check four output channels against the independent host product.
    const int gate_channels[4] = {0, 1, 7, ffn - 1};
    const int down_channels[4] = {0, 1, 7, hidden - 1};
    int sampled = 0;
    for (int e = 0; e < experts; ++e) {
        if (counts[e] == 0) {
            continue;
        }
        const int picks[3] = {0, counts[e] / 2, counts[e] - 1};
        for (int pick : picks) {
            const int64_t j = int64_t(e) * slots + pick;
            const int row = assign_rows[j];
            const int slot = row * used + assign_slots[j];
            const std::vector<float> x = quantize_q8_1_host(
                std::vector<float>(norm.begin() + int64_t(row) * hidden,
                                   norm.begin() + int64_t(row + 1) * hidden));
            for (int c : gate_channels) {
                const float * grow = &gate_host[(int64_t(e) * ffn + c) * hidden];
                const float * urow = &up_host[(int64_t(e) * ffn + c) * hidden];
                float g = 0.0f;
                float u = 0.0f;
                for (int i = 0; i < hidden; ++i) {
                    g += grow[i] * x[i];
                    u += urow[i] * x[i];
                }
                CHECK(std::fabs(gate_mmq[int64_t(slot) * ffn + c] - g) <=
                      2e-2f * (1.0f + std::fabs(g)));
                CHECK(std::fabs(up_mmq[int64_t(slot) * ffn + c] - u) <=
                      2e-2f * (1.0f + std::fabs(u)));
            }
            for (int c : down_channels) {
                const float * drow = &down_host[(int64_t(e) * hidden + c) * ffn];
                float value = 0.0f;
                for (int i = 0; i < ffn; ++i) {
                    value += float(act_q8[int64_t(slot) * ffn + i]) *
                             act_ds[int64_t(slot) * (ffn / 32) * 2 + (i / 32) * 2] *
                             drow[i];
                }
                CHECK(std::fabs(out_mmq[int64_t(slot) * hidden + c] - value) <=
                      2e-2f * (1.0f + std::fabs(value)));
            }
            ++sampled;
        }
    }
    free_buffers(b);
    std::printf("  direct IQ2_XXS gate/up, %s down, M=%d buckets "
                "1/15/31/32/33/63/97/127 empty=16, %d sampled: "
                "gate q8 %.3g up %.3g down q8 %.3g\n",
                down_dtype == YUUKA_DTYPE_IQ2_S ? "IQ2_S" : "IQ3_S", rows, sampled,
                gate_route, up_route, down_route);
    std::fflush(stdout);
    return 0;
}

// Verifies IQ2_S direct split gate/up with maximally contrasting per-16 scales
// (low nibble = 0 -> scale 1, high nibble = 15 -> scale 31) and pre-built
// work-tile descriptors across irregular row counts and large/small buckets.
int check_iq2s_direct_split_and_descriptors(context & ctx) {
    constexpr int hidden = 256, ffn = 256, experts = 64, used = 4;
    for (int rows : {73, 347}) {
        const int slots = rows * used;
        yuuka_moe_tiles_layout layout{};
        CHECK(yuuka_moe_tiles_compute_layout(uint64_t(rows), uint64_t(experts), uint64_t(used), &layout));

        // Build deterministic router logits so experts hit 0, small (<=16), and large (>64).
        std::vector<float> logits(size_t(rows) * experts, -8.0f);
        for (int r = 0; r < rows; ++r) {
            logits[size_t(r) * experts + 2] = 12.0f; // super-expert: all rows
            logits[size_t(r) * experts + 5] = 11.0f; // super-expert: all rows
            logits[size_t(r) * experts + (r < 16 ? 9 : 10 + (r % 20))] = 10.0f;
            logits[size_t(r) * experts + (32 + (r % 30))] = 9.0f;
        }
        std::mt19937 rng(9001u + uint32_t(rows));
        std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
        std::vector<float> norm(size_t(rows) * hidden);
        for (auto & v : norm) v = dist(rng);

        // IQ2_S block (82 bytes / 256 values): [0..1]=f16 d, [2..65]=qs+signs, [66..73]=qh, [74..81]=scales.
        // Alternate scale byte 0xF0 (lo=0, hi=15) and 0x0F (lo=15, hi=0) so per-16 scale bugs explode.
        auto make_iq2s_contrasting = [&](int total_rows) {
            const size_t blocks = size_t(total_rows) * (hidden / 256);
            std::vector<uint8_t> packed(blocks * 82);
            for (size_t b = 0; b < blocks; ++b) {
                uint8_t * blk = packed.data() + b * 82;
                for (int i = 2; i < 74; ++i) blk[i] = uint8_t(rng());
                blk[0] = 0x00;
                blk[1] = 0x2c; // finite positive f16 scale
                for (int s = 0; s < 8; ++s) {
                    blk[74 + s] = ((b + s) & 1) ? 0xF0u : 0x0Fu;
                }
            }
            return packed;
        };
        auto gate_w = make_iq2s_contrasting(experts * ffn);
        auto up_w = make_iq2s_contrasting(experts * ffn);
        auto down_w = fused_weights(fused_format{YUUKA_DTYPE_IQ4_NL, 32, 18}, experts * hidden, ffn, rng);

        auto alloc_dev = [&](size_t bytes) -> yuuka_buffer * {
            yuuka_buffer * b = nullptr;
            if (yuuka_buffer_alloc(ctx.device, bytes, &b) != YUUKA_OK) return nullptr;
            return b;
        };
        auto * d_logits = upload(ctx, logits.data(), logits.size() * sizeof(float));
        auto * d_norm = upload(ctx, norm.data(), norm.size() * sizeof(float));
        auto * d_gate_w = upload(ctx, gate_w.data(), gate_w.size());
        auto * d_up_w = upload(ctx, up_w.data(), up_w.size());
        auto * d_down_w = upload(ctx, down_w.data(), down_w.size());
        auto * d_ids = alloc_dev(size_t(slots) * sizeof(int32_t));
        auto * d_w = alloc_dev(size_t(slots) * sizeof(float));
        auto * d_counts = alloc_dev(size_t(experts) * sizeof(int32_t));
        auto * d_ar = alloc_dev(size_t(slots) * sizeof(int32_t));
        auto * d_as = alloc_dev(size_t(slots) * sizeof(int32_t));
        auto * d_aw = alloc_dev(size_t(slots) * sizeof(float));
        auto * d_offsets = alloc_dev(size_t(experts) * sizeof(int32_t));
        auto * d_tiles = alloc_dev(layout.total_bytes);
        auto * d_norm_q8 = alloc_dev(size_t(rows) * hidden);
        auto * d_norm_ds = alloc_dev(size_t(rows) * (hidden / 32) * 8);
        auto * d_gate_out = alloc_dev(size_t(slots) * ffn * sizeof(float));
        auto * d_up_out = alloc_dev(size_t(slots) * ffn * sizeof(float));
        auto * d_act_q8 = alloc_dev(size_t(slots) * ffn);
        auto * d_act_ds = alloc_dev(size_t(slots) * (ffn / 32) * 8);
        auto * d_down_desc = alloc_dev(size_t(slots) * hidden * sizeof(float));
        auto * d_down_ref = alloc_dev(size_t(slots) * hidden * sizeof(float));
        auto free_all = [&]() {
            for (yuuka_buffer * p : {d_logits, d_norm, d_gate_w, d_up_w, d_down_w, d_ids, d_w,
                                     d_counts, d_ar, d_as, d_aw, d_offsets, d_tiles, d_norm_q8,
                                     d_norm_ds, d_gate_out, d_up_out, d_act_q8, d_act_ds,
                                     d_down_desc, d_down_ref}) {
                yuuka_buffer_free(p);
            }
        };
        if (!d_logits || !d_norm || !d_gate_w || !d_up_w || !d_down_w || !d_ids || !d_w ||
            !d_counts || !d_ar || !d_as || !d_aw || !d_offsets || !d_tiles || !d_norm_q8 ||
            !d_norm_ds || !d_gate_out || !d_up_out || !d_act_q8 || !d_act_ds ||
            !d_down_desc || !d_down_ref) {
            free_all();
            return 1;
        }

        yuuka_plan * plan = nullptr;
        CHECK_STATUS(yuuka_plan_create(ctx.device, &plan));
        // 1. Route with descriptors
        yuuka_op route{};
        route.code = YUUKA_OP_MOE_ROUTE;
        route.buf[0] = d_logits; route.buf[1] = d_ids; route.buf[2] = d_w;
        route.buf[3] = d_counts; route.buf[4] = d_ar; route.buf[5] = d_as;
        route.buf[6] = d_aw; route.buf[7] = d_offsets; route.buf[8] = d_tiles;
        route.n[0] = rows; route.n[1] = experts; route.n[2] = used;
        CHECK_STATUS(yuuka_plan_add(plan, &route));
        // 2. Quantize norm
        yuuka_op qop{};
        qop.code = YUUKA_OP_QUANT_Q8_1;
        qop.buf[0] = d_norm; qop.buf[1] = d_norm_q8; qop.buf[2] = d_norm_ds;
        qop.n[0] = hidden; qop.n[1] = rows;
        CHECK_STATUS(yuuka_plan_add(plan, &qop));
        // 3. IQ2_S direct split gate/up with descriptors
        yuuka_op gu{};
        gu.code = YUUKA_OP_MOE_GATE_UP_MMQ;
        gu.buf[0] = d_norm_q8; gu.buf[1] = d_norm_ds; gu.buf[2] = d_gate_w; gu.buf[3] = d_up_w;
        gu.buf[4] = d_counts; gu.buf[5] = d_ar; gu.buf[6] = d_as;
        gu.buf[7] = d_gate_out; gu.buf[8] = d_up_out; gu.buf[9] = d_offsets; gu.buf[10] = d_tiles;
        gu.n[0] = hidden; gu.n[1] = ffn; gu.n[2] = rows; gu.n[3] = experts; gu.n[4] = used; gu.n[5] = 16;
        gu.u[0] = YUUKA_DTYPE_IQ2_S; gu.u[1] = YUUKA_MOE_GATE_UP_MMQ_SPLIT;
        // Negative validation checks for ABI 18 flags and consumer descriptor buffers.
        if (rows == 73) {
            for (uint32_t bad_flag : {uint32_t(YUUKA_OP_FLAG_MOE_OUT_BF16), 0x100u}) {
                yuuka_op bad_gu = gu;
                bad_gu.flags = bad_flag;
                CHECK(yuuka_plan_add(plan, &bad_gu) == YUUKA_ERR_UNSUPPORTED);
            }
            {
                yuuka_op bad_gu = gu;
                bad_gu.buf[9] = nullptr;
                CHECK(yuuka_plan_add(plan, &bad_gu) == YUUKA_ERR_INVALID_ARGUMENT);
                bad_gu = gu;
                bad_gu.buf[9] = nullptr;
                bad_gu.buf[10] = nullptr;
                bad_gu.flags = YUUKA_OP_FLAG_MOE_COMPACT_ACT;
                CHECK(yuuka_plan_add(plan, &bad_gu) == YUUKA_ERR_INVALID_ARGUMENT);
                bad_gu = gu;
                bad_gu.off[10] = 4;
                CHECK(yuuka_plan_add(plan, &bad_gu) == YUUKA_ERR_INVALID_ARGUMENT);
                bad_gu = gu;
                bad_gu.off[10] = 16;
                CHECK(yuuka_plan_add(plan, &bad_gu) == YUUKA_ERR_INVALID_ARGUMENT);
            }
        }
        CHECK_STATUS(yuuka_plan_add(plan, &gu));
        // 4. SiLU+mul+quant
        yuuka_op smq{};
        smq.code = YUUKA_OP_SILU_MUL_QUANT_Q8_1;
        smq.buf[0] = d_gate_out; smq.buf[1] = d_up_out; smq.buf[2] = d_act_q8; smq.buf[3] = d_act_ds;
        smq.n[0] = ffn; smq.n[1] = slots;
        CHECK_STATUS(yuuka_plan_add(plan, &smq));
        // 5. IQ4_NL down with descriptors vs without descriptors
        yuuka_op dn{};
        dn.code = YUUKA_OP_MOE_DOWN_MMQ;
        dn.buf[0] = d_act_q8; dn.buf[1] = d_act_ds; dn.buf[2] = d_down_w;
        dn.buf[3] = d_counts; dn.buf[4] = d_ar; dn.buf[5] = d_as;
        dn.buf[6] = d_down_desc; dn.buf[7] = d_offsets; dn.buf[8] = d_tiles;
        dn.n[0] = ffn; dn.n[1] = hidden; dn.n[2] = rows; dn.n[3] = experts; dn.n[4] = used; dn.n[5] = 16;
        dn.u[0] = YUUKA_DTYPE_IQ4_NL;
        if (rows == 73) {
            {
                yuuka_op bad_dn = dn;
                bad_dn.flags = 0x100u;
                CHECK(yuuka_plan_add(plan, &bad_dn) == YUUKA_ERR_UNSUPPORTED);
            }
            {
                yuuka_op bad_dn = dn;
                bad_dn.buf[7] = nullptr;
                CHECK(yuuka_plan_add(plan, &bad_dn) == YUUKA_ERR_INVALID_ARGUMENT);
                bad_dn = dn;
                bad_dn.buf[7] = nullptr;
                bad_dn.buf[8] = nullptr;
                bad_dn.flags = YUUKA_OP_FLAG_MOE_COMPACT_ACT;
                CHECK(yuuka_plan_add(plan, &bad_dn) == YUUKA_ERR_INVALID_ARGUMENT);
                bad_dn = dn;
                bad_dn.off[8] = 4;
                CHECK(yuuka_plan_add(plan, &bad_dn) == YUUKA_ERR_INVALID_ARGUMENT);
                bad_dn = dn;
                bad_dn.off[8] = 16;
                CHECK(yuuka_plan_add(plan, &bad_dn) == YUUKA_ERR_INVALID_ARGUMENT);
            }
        }
        CHECK_STATUS(yuuka_plan_add(plan, &dn));
        dn.buf[6] = d_down_ref; dn.buf[8] = nullptr;
        CHECK_STATUS(yuuka_plan_add(plan, &dn));

        CHECK_STATUS(yuuka_plan_execute(plan, ctx.stream, 0, 0, 1, ctx.event));
        CHECK_STATUS(yuuka_event_wait(ctx.event));
        yuuka_plan_destroy(plan);

        std::vector<int32_t> h_counts(experts), h_offsets(experts), h_ar(slots), h_as(slots);
        std::vector<int8_t> h_norm_q8(size_t(rows) * hidden);
        std::vector<float> h_norm_ds(size_t(rows) * (hidden / 32) * 2);
        std::vector<float> h_gate(size_t(slots) * ffn), h_up(size_t(slots) * ffn);
        std::vector<float> h_down_desc(size_t(slots) * hidden), h_down_ref(size_t(slots) * hidden);
        CHECK_STATUS(yuuka_memcpy_d2h(h_counts.data(), d_counts, h_counts.size() * sizeof(int32_t)));
        CHECK_STATUS(yuuka_memcpy_d2h(h_offsets.data(), d_offsets, h_offsets.size() * sizeof(int32_t)));
        CHECK_STATUS(yuuka_memcpy_d2h(h_ar.data(), d_ar, h_ar.size() * sizeof(int32_t)));
        CHECK_STATUS(yuuka_memcpy_d2h(h_as.data(), d_as, h_as.size() * sizeof(int32_t)));
        CHECK_STATUS(yuuka_memcpy_d2h(h_norm_q8.data(), d_norm_q8, h_norm_q8.size()));
        CHECK_STATUS(yuuka_memcpy_d2h(h_norm_ds.data(), d_norm_ds, h_norm_ds.size() * sizeof(float)));
        CHECK_STATUS(yuuka_memcpy_d2h(h_gate.data(), d_gate_out, h_gate.size() * sizeof(float)));
        CHECK_STATUS(yuuka_memcpy_d2h(h_up.data(), d_up_out, h_up.size() * sizeof(float)));
        CHECK_STATUS(yuuka_memcpy_d2h(h_down_desc.data(), d_down_desc, h_down_desc.size() * sizeof(float)));
        CHECK_STATUS(yuuka_memcpy_d2h(h_down_ref.data(), d_down_ref, h_down_ref.size() * sizeof(float)));

        // Verify descriptor down matches non-descriptor down bit-for-bit.
        float max_down_diff = 0.0f;
        for (size_t i = 0; i < h_down_desc.size(); ++i) {
            max_down_diff = std::fmax(max_down_diff, std::fabs(h_down_desc[i] - h_down_ref[i]));
        }
        if (!(max_down_diff <= 1e-5f)) {
            std::fprintf(stderr, "descriptor down mismatch rows=%d max_diff=%.6g\n", rows, max_down_diff);
            free_all();
            return 1;
        }

        // Verify IQ2_S contrasting per-16 scales on both gate and up against CPU dequant dot.
        const int sample_cols[] = {0, 15, 16, 63, 127, 255};
        std::vector<uint8_t> sample_gate, sample_up;
        for (int e = 0; e < experts; ++e) {
            if (h_counts[e] == 0) continue;
            for (int col : sample_cols) {
                const auto gfirst = gate_w.begin() + (size_t(e) * ffn + col) * 82;
                sample_gate.insert(sample_gate.end(), gfirst, gfirst + 82);
                const auto ufirst = up_w.begin() + (size_t(e) * ffn + col) * 82;
                sample_up.insert(sample_up.end(), ufirst, ufirst + 82);
            }
        }
        const auto deq_g = dequant(ctx, sample_gate, hidden, int(sample_gate.size() / 82), YUUKA_DTYPE_IQ2_S);
        const auto deq_u = dequant(ctx, sample_up, hidden, int(sample_up.size() / 82), YUUKA_DTYPE_IQ2_S);
        CHECK(!deq_g.empty() && !deq_u.empty());
        float max_iq2s_err = 0.0f;
        size_t wrow = 0;
        for (int e = 0; e < experts; ++e) {
            if (h_counts[e] == 0) continue;
            for (int j = h_offsets[e]; j < h_offsets[e] + h_counts[e]; ++j) {
                const int r = h_ar[j], s = h_as[j];
                const int slot = r * used + s;
                for (size_t ci = 0; ci < std::size(sample_cols); ++ci) {
                    const int col = sample_cols[ci];
                    double acc_g = 0.0, acc_u = 0.0;
                    const float * wg = deq_g.data() + (wrow + ci) * hidden;
                    const float * wu = deq_u.data() + (wrow + ci) * hidden;
                    for (int k = 0; k < hidden; ++k) {
                        const float xq = float(h_norm_q8[size_t(r) * hidden + k]) *
                                         h_norm_ds[(size_t(r) * (hidden / 32) + k / 32) * 2];
                        acc_g += double(wg[k]) * double(xq);
                        acc_u += double(wu[k]) * double(xq);
                    }
                    max_iq2s_err = std::fmax(max_iq2s_err, std::fabs(h_gate[size_t(slot) * ffn + col] - float(acc_g)));
                    max_iq2s_err = std::fmax(max_iq2s_err, std::fabs(h_up[size_t(slot) * ffn + col] - float(acc_u)));
                }
            }
            wrow += std::size(sample_cols);
        }
        free_all();
        if (!(max_iq2s_err <= 1e-4f)) {
            std::fprintf(stderr, "IQ2_S direct split per-16 scale error rows=%d max_abs=%.6g\n",
                         rows, max_iq2s_err);
            return 1;
        }
        std::printf("  iq2_s direct split + descriptors rows=%d max_abs=%.3g down_diff=%.3g\n",
                    rows, max_iq2s_err, max_down_diff);
    }
    return 0;
}

uint16_t bf16_rne_host(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return uint16_t((bits >> 16) | 0x0040u);
    }
    return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

// check_compact_act_and_bf16_down verifies descriptor-scheduled fused K=128
// gate/up (including IQ2_S contrasting per-16 scales) against an
// independent non-descriptor split + silu_mul_quant reference, verifies
// YUUKA_OP_FLAG_MOE_COMPACT_ACT for both split and fused pipelines, and
// verifies YUUKA_OP_FLAG_MOE_OUT_BF16 bit-exact BF16 rounding against FP32.
// The slot-ordered fused result is also the exact gate/up reference for the
// compact activation path, including small and partly filled J=16 buckets.
int check_compact_act_and_bf16_down(context & ctx) {
    constexpr int experts = 24, used = 6, hidden = 256, ffn = 256;
    for (int rows : {2, 73, 347}) {
        const int slots = rows * used;
        constexpr int scale_stride = ffn / 32 * 2;
        constexpr int padding = 16;
        constexpr int8_t digit_marker = -128;
        constexpr float scale_marker = -123.0f;
        const size_t digit_count = size_t(slots + padding) * ffn;
        const size_t scale_count = size_t(slots + padding) * scale_stride;
        yuuka_moe_tiles_layout layout{};
        CHECK(yuuka_moe_tiles_compute_layout(uint64_t(rows), uint64_t(experts), uint64_t(used), &layout));

        std::mt19937 rng(7171u + uint32_t(rows));
        std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
        std::vector<float> norm(size_t(rows) * hidden);
        for (float & v : norm) v = dist(rng);
        std::vector<float> logits(size_t(rows) * experts, -5.0f);
        for (int r = 0; r < rows; ++r) {
            logits[size_t(r) * experts + 0] = 20.0f;
            for (int s = 1; s < used; ++s) {
                const int e = (s == 1 && r < 16) ? 1 :
                              (s == 2 && r < 33) ? 2 :
                              (s == 3 && r < 65) ? 3 :
                              4 + ((r * 5 + s * 7) % (experts - 4));
                logits[size_t(r) * experts + e] = 10.0f - 0.1f * float(s);
            }
        }
        std::vector<uint8_t> iq2s_gate, iq2s_up, iq3s_gate, iq3s_up;
        fill_matrix_wide(iq2s_gate, YUUKA_DTYPE_IQ2_S, ref_block(YUUKA_DTYPE_IQ2_S), experts * ffn, hidden, 13);
        fill_matrix_wide(iq2s_up, YUUKA_DTYPE_IQ2_S, ref_block(YUUKA_DTYPE_IQ2_S), experts * ffn, hidden, 17);
        // Set maximally contrasting per-16 scale nibbles on IQ2_S so any
        // kStepK=128 dual-scale indexing defect is immediately exposed.
        for (std::vector<uint8_t> * mat : {&iq2s_gate, &iq2s_up}) {
            const size_t blocks = mat->size() / 82;
            for (size_t b = 0; b < blocks; ++b) {
                uint8_t * blk = mat->data() + b * 82;
                for (int s = 0; s < 8; ++s) {
                    blk[74 + s] = ((b + s) & 1) ? 0xF0u : 0x0Fu;
                }
            }
        }
        fill_matrix_wide(iq3s_gate, YUUKA_DTYPE_IQ3_S, ref_block(YUUKA_DTYPE_IQ3_S), experts * ffn, hidden, 19);
        fill_matrix_wide(iq3s_up, YUUKA_DTYPE_IQ3_S, ref_block(YUUKA_DTYPE_IQ3_S), experts * ffn, hidden, 23);
        constexpr fused_format iq3xxs{YUUKA_DTYPE_IQ3_XXS, 256, 98};
        auto iq3xxs_gate = fused_weights(iq3xxs, experts * ffn, hidden, rng);
        auto iq3xxs_up = fused_weights(iq3xxs, experts * ffn, hidden, rng);
        for (size_t i = 1; i < iq3xxs_gate.size(); i += iq3xxs.bytes) {
            iq3xxs_gate[i] = iq3xxs_up[i] = 0x0c;
        }
        std::vector<uint8_t> iq4nl_down(size_t(experts) * hidden * (ffn / 32) * 18);
        for (size_t blk = 0; blk < size_t(experts) * hidden * (ffn / 32); ++blk) {
            uint8_t * dst = iq4nl_down.data() + blk * 18;
            const uint16_t d = uint16_t(0x2c00u + ((blk * 13u) & 0x3ffu));
            dst[0] = uint8_t(d & 0xffu);
            dst[1] = uint8_t(d >> 8);
            for (int b = 0; b < 16; ++b) {
                dst[2 + b] = uint8_t(((blk * 7u + b * 17u) & 0xffu));
            }
        }

        yuuka_buffer *d_logits = nullptr, *d_norm = nullptr, *d_norm_q8 = nullptr, *d_norm_ds = nullptr;
        yuuka_buffer *d_ids = nullptr, *d_weights = nullptr, *d_counts = nullptr, *d_offsets = nullptr;
        yuuka_buffer *d_ar = nullptr, *d_as = nullptr, *d_aw = nullptr, *d_tiles = nullptr;
        yuuka_buffer *d_iq2s_g = nullptr, *d_iq2s_u = nullptr, *d_iq3s_g = nullptr, *d_iq3s_u = nullptr, *d_down_w = nullptr;
        yuuka_buffer *d_iq3xxs_g = nullptr, *d_iq3xxs_u = nullptr;
        yuuka_buffer *d_g = nullptr, *d_u = nullptr, *d_q8 = nullptr, *d_ds = nullptr;
        yuuka_buffer *d_slot_q8 = nullptr, *d_slot_ds = nullptr;
        yuuka_buffer *d_ref = nullptr, *d_cmp0 = nullptr, *d_cmp = nullptr, *d_bf16 = nullptr;
        auto free_all = [&]() {
            for (yuuka_buffer * b : {d_logits, d_norm, d_norm_q8, d_norm_ds, d_ids, d_weights, d_counts,
                                     d_offsets, d_ar, d_as, d_aw, d_tiles, d_iq2s_g, d_iq2s_u, d_iq3s_g,
                                     d_iq3s_u, d_iq3xxs_g, d_iq3xxs_u, d_down_w, d_g, d_u, d_q8,
                                     d_ds, d_slot_q8, d_slot_ds, d_ref, d_cmp0, d_cmp, d_bf16}) {
                if (b != nullptr) yuuka_buffer_free(b);
            }
        };
        auto alloc_up = [&](yuuka_buffer *& dst, const void * src, size_t bytes) -> bool {
            if (yuuka_buffer_alloc(ctx.device, bytes, &dst) != YUUKA_OK) return false;
            return src == nullptr || yuuka_memcpy_h2d(dst, src, bytes) == YUUKA_OK;
        };
        if (!alloc_up(d_logits, logits.data(), logits.size() * 4) ||
            !alloc_up(d_norm, norm.data(), norm.size() * 4) ||
            !alloc_up(d_norm_q8, nullptr, size_t(rows) * hidden) ||
            !alloc_up(d_norm_ds, nullptr, size_t(rows) * (hidden / 32) * 8) ||
            !alloc_up(d_ids, nullptr, size_t(slots) * 4) ||
            !alloc_up(d_weights, nullptr, size_t(slots) * 4) ||
            !alloc_up(d_counts, nullptr, size_t(experts) * 4) ||
            !alloc_up(d_offsets, nullptr, size_t(experts) * 4) ||
            !alloc_up(d_ar, nullptr, size_t(slots) * 4) ||
            !alloc_up(d_as, nullptr, size_t(slots) * 4) ||
            !alloc_up(d_aw, nullptr, size_t(slots) * 4) ||
            !alloc_up(d_tiles, nullptr, layout.total_bytes) ||
            !alloc_up(d_iq2s_g, iq2s_gate.data(), iq2s_gate.size()) ||
            !alloc_up(d_iq2s_u, iq2s_up.data(), iq2s_up.size()) ||
            !alloc_up(d_iq3s_g, iq3s_gate.data(), iq3s_gate.size()) ||
            !alloc_up(d_iq3s_u, iq3s_up.data(), iq3s_up.size()) ||
            !alloc_up(d_iq3xxs_g, iq3xxs_gate.data(), iq3xxs_gate.size()) ||
            !alloc_up(d_iq3xxs_u, iq3xxs_up.data(), iq3xxs_up.size()) ||
            !alloc_up(d_down_w, iq4nl_down.data(), iq4nl_down.size()) ||
            !alloc_up(d_g, nullptr, size_t(slots) * ffn * 4) ||
            !alloc_up(d_u, nullptr, size_t(slots) * ffn * 4) ||
            !alloc_up(d_q8, nullptr, digit_count) ||
            !alloc_up(d_ds, nullptr, scale_count * sizeof(float)) ||
            !alloc_up(d_slot_q8, nullptr, digit_count) ||
            !alloc_up(d_slot_ds, nullptr, scale_count * sizeof(float)) ||
            !alloc_up(d_ref, nullptr, size_t(slots) * hidden * 4) ||
            !alloc_up(d_cmp0, nullptr, size_t(slots) * hidden * 4) ||
            !alloc_up(d_cmp, nullptr, size_t(slots) * hidden * 4) ||
            !alloc_up(d_bf16, nullptr, size_t(slots) * hidden * 2)) {
            free_all();
            return 1;
        }

        struct gate_up_weights {
            uint32_t dtype;
            yuuka_buffer * gate;
            yuuka_buffer * up;
        };
        for (const auto & weights : {gate_up_weights{YUUKA_DTYPE_IQ2_S, d_iq2s_g, d_iq2s_u},
                                     gate_up_weights{YUUKA_DTYPE_IQ3_S, d_iq3s_g, d_iq3s_u},
                                     gate_up_weights{YUUKA_DTYPE_IQ3_XXS, d_iq3xxs_g, d_iq3xxs_u}}) {
            const uint32_t gate_dtype = weights.dtype;
            for (int down_tile : {16, 64}) {
                for (bool fused : {false, true}) {
                    const bool compare_digits = fused && down_tile == 16;
                    std::vector<int8_t> compact_q8, slot_q8;
                    std::vector<float> compact_ds, slot_ds;
                    if (compare_digits) {
                        compact_q8.assign(digit_count, digit_marker);
                        compact_ds.assign(scale_count, scale_marker);
                        CHECK_STATUS(yuuka_memcpy_h2d(d_q8, compact_q8.data(), digit_count));
                        CHECK_STATUS(yuuka_memcpy_h2d(d_slot_q8, compact_q8.data(), digit_count));
                        CHECK_STATUS(yuuka_memcpy_h2d(d_ds, compact_ds.data(), scale_count * sizeof(float)));
                        CHECK_STATUS(yuuka_memcpy_h2d(d_slot_ds, compact_ds.data(), scale_count * sizeof(float)));
                    }
                    yuuka_plan * plan = nullptr;
                    CHECK_STATUS(yuuka_plan_create(ctx.device, &plan));
                    yuuka_op rt{};
                    rt.code = YUUKA_OP_MOE_ROUTE;
                    rt.buf[0] = d_logits; rt.buf[1] = d_ids; rt.buf[2] = d_weights;
                    rt.buf[3] = d_counts; rt.buf[4] = d_ar; rt.buf[5] = d_as;
                    rt.buf[6] = d_aw; rt.buf[7] = d_offsets; rt.buf[8] = d_tiles;
                    rt.n[0] = rows; rt.n[1] = experts; rt.n[2] = used;
                    CHECK_STATUS(yuuka_plan_add(plan, &rt));

                    yuuka_op qn{};
                    qn.code = YUUKA_OP_QUANT_Q8_1;
                    qn.buf[0] = d_norm; qn.buf[1] = d_norm_q8; qn.buf[2] = d_norm_ds;
                    qn.n[0] = hidden; qn.n[1] = rows;
                    CHECK_STATUS(yuuka_plan_add(plan, &qn));

                    auto add_pipeline = [&](bool use_fused, yuuka_buffer * tiles_buf, uint32_t act_flag,
                                            yuuka_buffer * out_buf, uint32_t out_flag) {
                        const bool slot_order = use_fused && act_flag == 0u;
                        auto * q8 = slot_order ? d_slot_q8 : d_q8;
                        auto * ds = slot_order ? d_slot_ds : d_ds;
                        yuuka_op gu{};
                        gu.code = YUUKA_OP_MOE_GATE_UP_MMQ;
                        gu.flags = act_flag;
                        gu.buf[0] = d_norm_q8; gu.buf[1] = d_norm_ds;
                        gu.buf[2] = weights.gate; gu.buf[3] = weights.up;
                        gu.buf[4] = d_counts; gu.buf[5] = d_ar; gu.buf[6] = d_as;
                        gu.buf[7] = use_fused ? q8 : d_g;
                        gu.buf[8] = use_fused ? ds : d_u;
                        gu.buf[9] = d_offsets; gu.buf[10] = tiles_buf;
                        gu.n[0] = hidden; gu.n[1] = ffn; gu.n[2] = rows;
                        gu.n[3] = experts; gu.n[4] = used; gu.n[5] = rows < 128 ? 16 : 32;
                        gu.u[0] = gate_dtype;
                        gu.u[1] = use_fused ? YUUKA_MOE_GATE_UP_MMQ_SWIGLU_Q8 : YUUKA_MOE_GATE_UP_MMQ_SPLIT;
                        if (yuuka_plan_add(plan, &gu) != YUUKA_OK) return false;
                        if (!use_fused) {
                            yuuka_op smq{};
                            smq.code = YUUKA_OP_SILU_MUL_QUANT_Q8_1;
                            smq.buf[0] = d_g; smq.buf[1] = d_u; smq.buf[2] = d_q8; smq.buf[3] = d_ds;
                            smq.n[0] = ffn; smq.n[1] = slots;
                            if (yuuka_plan_add(plan, &smq) != YUUKA_OK) return false;
                        }
                        yuuka_op dn{};
                        dn.code = YUUKA_OP_MOE_DOWN_MMQ;
                        dn.flags = act_flag | out_flag;
                        dn.buf[0] = q8; dn.buf[1] = ds; dn.buf[2] = d_down_w;
                        dn.buf[3] = d_counts; dn.buf[4] = d_ar; dn.buf[5] = d_as;
                        dn.buf[6] = out_buf; dn.buf[7] = d_offsets; dn.buf[8] = tiles_buf;
                        dn.n[0] = ffn; dn.n[1] = hidden; dn.n[2] = rows;
                        dn.n[3] = experts; dn.n[4] = used; dn.n[5] = down_tile;
                        dn.u[0] = YUUKA_DTYPE_IQ4_NL;
                        return yuuka_plan_add(plan, &dn) == YUUKA_OK;
                    };
                    // Independent non-descriptor split + silu_mul_quant oracle.
                    CHECK(add_pipeline(false, nullptr, 0u, d_ref, 0u));
                    // Descriptor path without COMPACT_ACT (exercises descriptor fused K=128 vs split oracle).
                    CHECK(add_pipeline(fused, d_tiles, 0u, d_cmp0, 0u));
                    // Descriptor path with COMPACT_ACT (FP32 and BF16 down outputs).
                    CHECK(add_pipeline(fused, d_tiles, YUUKA_OP_FLAG_MOE_COMPACT_ACT, d_cmp, 0u));
                    CHECK(add_pipeline(fused, d_tiles, YUUKA_OP_FLAG_MOE_COMPACT_ACT, d_bf16, YUUKA_OP_FLAG_MOE_OUT_BF16));

                    CHECK_STATUS(yuuka_plan_execute(plan, ctx.stream, 0, 0, 1, ctx.event));
                    CHECK_STATUS(yuuka_event_wait(ctx.event));
                    yuuka_plan_destroy(plan);

                    if (compare_digits) {
                        slot_q8.resize(digit_count);
                        slot_ds.resize(scale_count);
                        std::vector<int32_t> assign_rows(slots), assign_slots(slots);
                        CHECK_STATUS(yuuka_memcpy_d2h(assign_rows.data(), d_ar, size_t(slots) * sizeof(int32_t)));
                        CHECK_STATUS(yuuka_memcpy_d2h(assign_slots.data(), d_as, size_t(slots) * sizeof(int32_t)));
                        CHECK_STATUS(yuuka_memcpy_d2h(compact_q8.data(), d_q8, digit_count));
                        CHECK_STATUS(yuuka_memcpy_d2h(slot_q8.data(), d_slot_q8, digit_count));
                        CHECK_STATUS(yuuka_memcpy_d2h(compact_ds.data(), d_ds, scale_count * sizeof(float)));
                        CHECK_STATUS(yuuka_memcpy_d2h(slot_ds.data(), d_slot_ds, scale_count * sizeof(float)));
                        for (int a = 0; a < slots; ++a) {
                            const int row = assign_rows[a] * used + assign_slots[a];
                            CHECK(row >= 0 && row < slots);
                            const auto * digits = compact_q8.data() + size_t(a) * ffn;
                            const auto * scales = compact_ds.data() + size_t(a) * scale_stride;
                            if (std::memcmp(digits, slot_q8.data() + size_t(row) * ffn, ffn) != 0 ||
                                std::memcmp(scales, slot_ds.data() + size_t(row) * scale_stride,
                                            scale_stride * sizeof(float)) != 0) {
                                std::fprintf(stderr, "compact Q8 mismatch rows=%d dtype=%u assignment=%d\n",
                                             rows, gate_dtype, a);
                                free_all();
                                return 1;
                            }
                            for (int b = 0; b < ffn / 32; ++b) {
                                int sum = 0;
                                for (int i = b * 32; i < (b + 1) * 32; ++i) {
                                    CHECK(digits[i] != digit_marker);
                                    sum += digits[i];
                                }
                                CHECK(scales[2 * b] >= 0.0f && std::isfinite(scales[2 * b]));
                                CHECK(scales[2 * b + 1] == scales[2 * b] * float(sum));
                            }
                        }
                        CHECK(std::all_of(compact_q8.begin() + size_t(slots) * ffn, compact_q8.end(),
                                          [&](int8_t v) { return v == digit_marker; }));
                        CHECK(std::all_of(compact_ds.begin() + size_t(slots) * scale_stride, compact_ds.end(),
                                          [&](float v) { return v == scale_marker; }));
                    }

                    std::vector<float> h_ref(size_t(slots) * hidden);
                    std::vector<float> h_cmp0(size_t(slots) * hidden);
                    std::vector<float> h_cmp(size_t(slots) * hidden);
                    std::vector<uint16_t> h_bf16(size_t(slots) * hidden);
                    CHECK_STATUS(yuuka_memcpy_d2h(h_ref.data(), d_ref, h_ref.size() * 4));
                    CHECK_STATUS(yuuka_memcpy_d2h(h_cmp0.data(), d_cmp0, h_cmp0.size() * 4));
                    CHECK_STATUS(yuuka_memcpy_d2h(h_cmp.data(), d_cmp, h_cmp.size() * 4));
                    CHECK_STATUS(yuuka_memcpy_d2h(h_bf16.data(), d_bf16, h_bf16.size() * 2));

                    float max_diff0 = 0.0f;
                    float max_diff = 0.0f;
                    float max_compact = 0.0f;
                    size_t bf16_mismatches = 0;
                    for (size_t i = 0; i < h_ref.size(); ++i) {
                        max_diff0 = std::fmax(max_diff0, std::fabs(h_cmp0[i] - h_ref[i]));
                        max_diff = std::fmax(max_diff, std::fabs(h_cmp[i] - h_ref[i]));
                        max_compact = std::fmax(max_compact, std::fabs(h_cmp[i] - h_cmp0[i]));
                        if (h_bf16[i] != bf16_rne_host(h_cmp[i])) {
                            ++bf16_mismatches;
                        }
                    }
                    const float ref_tol = fused ? 1e-4f : 1e-5f;
                    if (!(max_diff0 <= ref_tol) || !(max_diff <= ref_tol) ||
                        !(max_compact <= 1e-5f) || bf16_mismatches != 0) {
                        std::fprintf(stderr,
                            "compact_act/bf16_down mismatch rows=%d dtype=%u fused=%d tile=%d "
                            "diff0=%.6g diff=%.6g compact=%.6g bf16_bad=%zu\n",
                            rows, gate_dtype, int(fused), down_tile,
                            max_diff0, max_diff, max_compact, bf16_mismatches);
                        free_all();
                        return 1;
                    }
                }
            }
        }
        free_all();
        std::printf("  compact fused K=128 (IQ2_S/IQ3_S/IQ3_XXS) Q8 and FP32/BF16 down rows=%d: pass\n", rows);
    }
    return 0;
}

} // namespace

int main() {
    context ctx;
    if (setup(ctx) != 0) {
        std::fprintf(stderr, "SKIP: no HIP device\n");
        return 77;
    }

    std::printf("iq moe MMQ grouped expert route\n");
    if (check_iq2s_direct_split_and_descriptors(ctx) != 0 ||
        check_compact_act_and_bf16_down(ctx) != 0) {
        teardown(ctx);
        return 1;
    }
    for (uint32_t dtype : {uint32_t(YUUKA_DTYPE_IQ2_XXS), uint32_t(YUUKA_DTYPE_IQ2_S),
                           uint32_t(YUUKA_DTYPE_IQ3_S)}) {
        for (int tile_j : {16, 32, 64, 128}) {
            if (check_case(ctx, dtype, tile_j) != 0) {
                teardown(ctx);
                return 1;
            }
        }
    }
    for (uint32_t down_dtype :
         {uint32_t(YUUKA_DTYPE_IQ2_S), uint32_t(YUUKA_DTYPE_IQ3_S)}) {
        if (check_direct_case(ctx, down_dtype) != 0) {
            teardown(ctx);
            return 1;
        }
    }
    for (const auto & format : {fused_format{YUUKA_DTYPE_IQ2_S, 256, 82},
                                fused_format{YUUKA_DTYPE_IQ3_S, 256, 110},
                                fused_format{YUUKA_DTYPE_IQ3_XXS, 256, 98},
                                fused_format{YUUKA_DTYPE_IQ4_XS, 256, 136},
                                fused_format{YUUKA_DTYPE_IQ4_NL, 32, 18},
                                fused_format{YUUKA_DTYPE_Q2_0, 64, 18},
                                fused_format{YUUKA_DTYPE_Q4_K, 256, 144}}) {
        for (int tile_j : {16, 32, 64, 128}) {
            if (check_fused_case(ctx, format, tile_j) != 0) {
                teardown(ctx);
                return 1;
            }
        }
        if (format.dtype != YUUKA_DTYPE_Q4_K) {
            for (int rows : {73, 347, 512}) {
                if (check_fused_case(ctx, format, 16, rows) != 0) {
                    teardown(ctx);
                    return 1;
                }
            }
        }
        if (format.dtype == YUUKA_DTYPE_IQ3_S && check_fused_case(ctx, format, 16, 73, 256) != 0) {
            teardown(ctx);
            return 1;
        }
    }
    teardown(ctx);
    std::printf("iq moe MMQ grouped expert route: pass\n");
    return 0;
}
