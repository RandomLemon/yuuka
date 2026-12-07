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

// float_to_half is the round-to-nearest-even conversion the device's
// __float2half performs, so the F16 down output can be checked against the FP32
// rows the same route writes.
uint16_t float_to_half(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t magnitude = bits & 0x7FFFFFFFu;
    if (magnitude >= 0x7F800000u) {
        return uint16_t(sign | 0x7C00u | (magnitude > 0x7F800000u ? 0x200u : 0u));
    }
    int32_t exponent = int32_t((bits >> 23) & 0xFF) - 127;
    const uint32_t mantissa = bits & 0x7FFFFFu;
    if (exponent > 15) {
        return uint16_t(sign | 0x7C00u);
    }
    if (exponent < -25) {
        return uint16_t(sign);
    }
    if (exponent < -14) {
        const uint32_t shift = uint32_t(-exponent - 14) + 13;
        const uint32_t full = mantissa | 0x800000u;
        uint32_t q = full >> shift;
        const uint32_t rem = full & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (q & 1u) != 0)) ++q;
        return uint16_t(sign | q);
    }
    uint32_t q = mantissa >> 13;
    const uint32_t rem = mantissa & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u) != 0)) ++q;
    if (q == 0x400u) {
        q = 0;
        ++exponent;
    }
    return exponent > 15 ? uint16_t(sign | 0x7C00u)
                         : uint16_t(sign | (uint32_t(exponent + 15) << 10) | q);
}

uint64_t block_bytes(uint32_t dtype) {
    return dtype == YUUKA_DTYPE_Q4_K ? 144u
         : dtype == YUUKA_DTYPE_Q5_K ? 176u
         : dtype == YUUKA_DTYPE_Q6_K ? 210u
         : dtype == YUUKA_DTYPE_Q8_0 ? 34u
                                     : 0u;
}

int64_t block_values(uint32_t dtype) {
    return dtype == YUUKA_DTYPE_Q8_0 ? 32 : 256;
}

// fill_packed writes well-formed packed rows: the block scale (and minimum) is
// finite and the quantized payload is random.
void fill_packed(std::vector<uint8_t> & data, uint32_t dtype, std::mt19937 & rng) {
    const uint64_t bytes = block_bytes(dtype);
    for (uint64_t off = 0; off + bytes <= data.size(); off += bytes) {
        uint8_t * blk = data.data() + off;
        for (uint64_t i = 0; i < bytes; ++i) blk[i] = uint8_t(rng() & 0xFF);
        if (dtype == YUUKA_DTYPE_Q4_K || dtype == YUUKA_DTYPE_Q5_K) {
            const uint16_t d = float_to_half(0.0002f);
            const uint16_t m = float_to_half(0.0001f);
            std::memcpy(blk, &d, 2);
            std::memcpy(blk + 2, &m, 2);
        } else if (dtype == YUUKA_DTYPE_Q6_K) {
            for (int i = 0; i < 16; ++i) blk[192 + i] = uint8_t(rng() & 0x0F);
            const uint16_t d = float_to_half(0.0002f);
            std::memcpy(blk + 208, &d, 2);
        } else {
            const uint16_t d = float_to_half(0.0005f);
            std::memcpy(blk, &d, 2);
        }
    }
}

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

bool alloc_buffers(context & ctx, buffers & b, int rows, int experts, int used,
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
    op.code = YUUKA_OP_MOE_GATE_UP_F16;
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
    op.code = YUUKA_OP_MOE_DOWN_F16;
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
    fill_packed(gate_packed, gate_dtype, rng);
    fill_packed(up_packed, gate_dtype, rng);
    fill_packed(down_packed, down_dtype, rng);

    std::vector<uint16_t> norm(size_t(rows) * hidden);
    for (size_t i = 0; i < norm.size(); ++i) norm[i] = float_to_half(dist(rng));

    buffers b;
    if (!alloc_buffers(ctx, b, rows, experts, used, hidden, ffn, norm, gate_packed,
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

    const bool act_equal = ref_act == new_act;
    const bool out_equal = ref_out.size() == new_out.size() &&
                           std::memcmp(ref_out.data(), new_out.data(),
                                       ref_out.size() * sizeof(float)) == 0;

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
    free_buffers(b);

    bool f16_matches = ref_f16.size() == new_f16.size() && ref_f16 == new_f16;
    for (size_t i = 0; i < ref_f16.size() && f16_matches; ++i) {
        if (ref_f16[i] != float_to_half(ref_out[i])) {
            f16_matches = false;
            if (i < 4) {
                std::fprintf(stderr,
                             "f16 down row %zu: %04x vs round(%08x)=%04x\n", i,
                             unsigned(ref_f16[i]), 0u,
                             unsigned(float_to_half(ref_out[i])));
            }
        }
    }

    std::printf("tile invariance %-28s rows=%4d slots=%4d gate=%u down=%u "
                "act_bitwise=%d out_bitwise=%d f16_rounding=%d\n",
                label, rows, slots, gate_dtype, down_dtype, int(act_equal),
                int(out_equal), int(f16_matches));
    CHECK(act_equal);
    CHECK(out_equal);
    CHECK(f16_matches);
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

    teardown(ctx);
    if (status == 0) {
        std::printf("F16 MoE tile invariance: all cases pass\n");
    }
    return status;
}
