// Bitwise parity of the typed grouped expert kernels.
//
// For every dtype the MoE kernels serve and every tested assignment histogram,
// the typed grouped ops must produce exactly the bytes that the grouped ops
// produce for the same assignments. The two differ only in how the span is
// decoded, so any difference is a decode or accumulation-order regression.

#include "operator_fixture.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using yuuka_test::check;
using yuuka_test::Fixture;

uint64_t row_bytes(yuuka_dtype dtype, int64_t n_in) {
    switch (dtype) {
    case YUUKA_DTYPE_F32:
        return 4 * uint64_t(n_in);
    case YUUKA_DTYPE_F16:
    case YUUKA_DTYPE_BF16:
        return 2 * uint64_t(n_in);
    case YUUKA_DTYPE_Q4_0:
    case YUUKA_DTYPE_IQ4_NL:
        return 18 * uint64_t(n_in / 32);
    case YUUKA_DTYPE_Q5_0:
        return 22 * uint64_t(n_in / 32);
    case YUUKA_DTYPE_Q8_0:
        return 34 * uint64_t(n_in / 32);
    case YUUKA_DTYPE_Q4_K:
        return 144 * uint64_t(n_in / 256);
    case YUUKA_DTYPE_Q5_K:
        return 176 * uint64_t(n_in / 256);
    case YUUKA_DTYPE_Q6_K:
        return 210 * uint64_t(n_in / 256);
    case YUUKA_DTYPE_IQ4_XS:
        return 136 * uint64_t(n_in / 256);
    default:
        throw std::runtime_error("unsupported test dtype");
    }
}

void put_half(uint8_t * dst, float value) {
    const _Float16 half = static_cast<_Float16>(value);
    std::memcpy(dst, &half, 2);
}

void put_bf16(uint8_t * dst, float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, 4);
    const uint16_t truncated = uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
    std::memcpy(dst, &truncated, 2);
}

std::vector<uint8_t> pack_weights(yuuka_dtype dtype, std::mt19937 & rng, int64_t n_in,
                                  int64_t n_out) {
    std::vector<uint8_t> packed(row_bytes(dtype, n_in) * uint64_t(n_out));
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    for (int64_t row = 0; row < n_out; ++row) {
        uint8_t * dst = packed.data() + row * row_bytes(dtype, n_in);
        switch (dtype) {
        case YUUKA_DTYPE_BF16:
            for (int64_t i = 0; i < n_in; ++i) put_bf16(dst + i * 2, dist(rng));
            break;
        case YUUKA_DTYPE_IQ4_NL:
            for (int64_t b = 0; b < n_in / 32; ++b) {
                put_half(dst + b * 18, 0.0005f + 0.0002f * float(rng() % 7));
                for (int i = 0; i < 16; ++i) dst[b * 18 + 2 + i] = uint8_t(rng() & 0xff);
            }
            break;
        case YUUKA_DTYPE_Q8_0:
            for (int64_t b = 0; b < n_in / 32; ++b) {
                put_half(dst + b * 34, 0.01f);
                for (int i = 0; i < 32; ++i) {
                    dst[b * 34 + 2 + i] = uint8_t(int8_t(
                        std::uniform_int_distribution<int>(-127, 127)(rng)));
                }
            }
            break;
        case YUUKA_DTYPE_Q4_K:
            for (int64_t b = 0; b < n_in / 256; ++b) {
                uint8_t * blk = dst + b * 144;
                put_half(blk, 0.002f);
                put_half(blk + 2, 0.001f);
                for (int i = 0; i < 12; ++i) blk[4 + i] = uint8_t(rng() & 0xff);
                for (int i = 0; i < 128; ++i) blk[16 + i] = uint8_t(rng() & 0xff);
            }
            break;
        case YUUKA_DTYPE_Q5_K:
            for (int64_t b = 0; b < n_in / 256; ++b) {
                uint8_t * blk = dst + b * 176;
                put_half(blk, 0.002f);
                put_half(blk + 2, 0.001f);
                for (int i = 0; i < 12; ++i) blk[4 + i] = uint8_t(rng() & 0xff);
                for (int i = 0; i < 160; ++i) blk[16 + i] = uint8_t(rng() & 0xff);
            }
            break;
        case YUUKA_DTYPE_Q6_K:
            for (int64_t b = 0; b < n_in / 256; ++b) {
                uint8_t * blk = dst + b * 210;
                for (int i = 0; i < 192; ++i) blk[i] = uint8_t(rng() & 0xff);
                for (int i = 0; i < 16; ++i) {
                    blk[192 + i] = uint8_t(int8_t(
                        std::uniform_int_distribution<int>(-10, 10)(rng)));
                }
                put_half(blk + 208, 0.002f);
            }
            break;
        case YUUKA_DTYPE_IQ4_XS:
            for (int64_t b = 0; b < n_in / 256; ++b) {
                uint8_t * blk = dst + b * 136;
                put_half(blk, 0.00005f + 0.00002f * float(rng() % 7));
                for (int i = 2; i < 136; ++i) blk[i] = uint8_t(rng() & 0xff);
            }
            break;
        default:
            throw std::runtime_error("unsupported test dtype");
        }
    }
    return packed;
}

// build_assignments fills a compact assignment list whose per-expert counts
// cover the small, medium, and multi-tile cases, including a bucket wider than
// the assignment tile.
void build_assignments(int rows, int experts, int used, std::vector<int32_t> & counts,
                       std::vector<int32_t> & offsets, std::vector<int32_t> & assign_rows,
                       std::vector<int32_t> & assign_slots) {
    const int total = rows * used;
    counts.assign(size_t(experts), 0);
    const int wanted[] = {1, 4, 8, 16, 33};
    int assigned = 0;
    for (int e = 0; e < experts && assigned < total; ++e) {
        int take = e < 5 ? wanted[e] : 0;
        take = take < total - assigned ? take : total - assigned;
        counts[size_t(e)] = take;
        assigned += take;
    }
    for (int e = 0; assigned < total; ++e) {
        const int room = rows - counts[size_t(e % experts)];
        const int take = room < total - assigned ? room : total - assigned;
        if (take <= 0) {
            continue;
        }
        counts[size_t(e % experts)] += take;
        assigned += take;
    }
    offsets.assign(size_t(experts), 0);
    int prefix = 0;
    for (int e = 0; e < experts; ++e) {
        offsets[size_t(e)] = prefix;
        prefix += counts[size_t(e)];
    }
    assign_rows.assign(size_t(total), 0);
    assign_slots.assign(size_t(total), 0);
    std::vector<int> row_slots(size_t(rows), 0);
    for (int e = 0; e < experts; ++e) {
        for (int j = 0; j < counts[size_t(e)]; ++j) {
            // Spread the bucket over the rows that still have a free slot.
            int row = (j * 7 + e * 3) % rows;
            while (row_slots[size_t(row)] >= used) {
                row = (row + 1) % rows;
            }
            const size_t at = size_t(offsets[size_t(e)] + j);
            assign_rows[at] = row;
            assign_slots[at] = row_slots[size_t(row)]++;
        }
    }
}

void compare_bytes(const char * name, yuuka_dtype dtype, int rows,
                   const std::vector<float> & got, const std::vector<float> & want) {
    for (size_t i = 0; i < want.size(); ++i) {
        if (std::memcmp(&got[i], &want[i], sizeof(float)) != 0) {
            uint32_t got_bits = 0;
            uint32_t want_bits = 0;
            std::memcpy(&got_bits, &got[i], 4);
            std::memcpy(&want_bits, &want[i], 4);
            std::fprintf(stderr,
                         "%s dtype=%u rows=%d [%zu]: got %.9g (%08x), want %.9g (%08x)\n",
                         name, unsigned(dtype), rows, i, double(got[i]), got_bits,
                         double(want[i]), want_bits);
            throw std::runtime_error("typed grouped kernel differs from the grouped kernel");
        }
    }
}

void run_case(Fixture & f, yuuka_dtype dtype, const char * name, int rows,
              std::mt19937 & rng) {
    const int experts = 8;
    const int used = 2;
    const int hidden = 512;
    const int ffn = 256;
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<int32_t> counts, offsets, assign_rows, assign_slots;
    build_assignments(rows, experts, used, counts, offsets, assign_rows, assign_slots);

    std::vector<float> norm(size_t(rows) * hidden);
    for (float & v : norm) v = dist(rng);
    std::vector<float> act(size_t(rows) * used * ffn);
    for (float & v : act) v = dist(rng);

    const std::vector<uint8_t> gate = pack_weights(dtype, rng, hidden, int64_t(experts) * ffn);
    const std::vector<uint8_t> up = pack_weights(dtype, rng, hidden, int64_t(experts) * ffn);
    const std::vector<uint8_t> down = pack_weights(dtype, rng, ffn, int64_t(experts) * hidden);

    auto * d_norm = f.upload(norm);
    auto * d_act = f.upload(act);
    auto * d_gate = f.upload(gate);
    auto * d_up = f.upload(up);
    auto * d_down = f.upload(down);
    auto * d_counts = f.upload(counts);
    auto * d_offsets = f.upload(offsets);
    auto * d_rows = f.upload(assign_rows);
    auto * d_slots = f.upload(assign_slots);
    const size_t gate_elems = size_t(rows) * used * ffn;
    const size_t down_elems = size_t(rows) * used * hidden;
    auto * d_gate_ref = f.alloc(gate_elems * sizeof(float));
    auto * d_up_ref = f.alloc(gate_elems * sizeof(float));
    auto * d_gate_ws = f.alloc(gate_elems * sizeof(float));
    auto * d_up_ws = f.alloc(gate_elems * sizeof(float));
    auto * d_down_ref = f.alloc(down_elems * sizeof(float));
    auto * d_down_ws = f.alloc(down_elems * sizeof(float));

    auto add_gate_up = [&](yuuka_plan * plan, yuuka_buffer * out_gate, yuuka_buffer * out_up,
                           uint32_t code) {
        yuuka_op op{};
        op.code = code;
        op.buf[0] = d_norm;
        op.buf[1] = d_gate;
        op.buf[2] = d_up;
        op.buf[3] = d_counts;
        op.buf[4] = d_rows;
        op.buf[5] = d_slots;
        op.buf[6] = out_gate;
        op.buf[7] = out_up;
        op.buf[8] = d_offsets;
        op.n[0] = uint64_t(hidden);
        op.n[1] = uint64_t(ffn);
        op.n[2] = uint64_t(rows);
        op.n[3] = uint64_t(experts);
        op.n[4] = uint64_t(used);
        op.u[0] = dtype;
        check(yuuka_plan_add(plan, &op), "add grouped gate/up op");
    };
    auto add_down = [&](yuuka_plan * plan, yuuka_buffer * out, uint32_t code) {
        yuuka_op op{};
        op.code = code;
        op.buf[0] = d_act;
        op.buf[1] = d_down;
        op.buf[2] = d_counts;
        op.buf[3] = d_rows;
        op.buf[4] = d_slots;
        op.buf[5] = out;
        op.buf[6] = d_offsets;
        op.n[0] = uint64_t(ffn);
        op.n[1] = uint64_t(hidden);
        op.n[2] = uint64_t(rows);
        op.n[3] = uint64_t(experts);
        op.n[4] = uint64_t(used);
        op.u[0] = dtype;
        check(yuuka_plan_add(plan, &op), "add grouped down op");
    };

    auto * ref_plan = f.plan();
    add_gate_up(ref_plan, d_gate_ref, d_up_ref, YUUKA_OP_MOE_GATE_UP);
    add_down(ref_plan, d_down_ref, YUUKA_OP_MOE_DOWN);
    f.execute(ref_plan);

    auto * ws_plan = f.plan();
    add_gate_up(ws_plan, d_gate_ws, d_up_ws, YUUKA_OP_MOE_GATE_UP_GROUPED_WS);
    add_down(ws_plan, d_down_ws, YUUKA_OP_MOE_DOWN_GROUPED_WS);
    f.execute(ws_plan);

    compare_bytes("gate", dtype, rows, f.download<float>(d_gate_ws, gate_elems),
                  f.download<float>(d_gate_ref, gate_elems));
    compare_bytes("up", dtype, rows, f.download<float>(d_up_ws, gate_elems),
                  f.download<float>(d_up_ref, gate_elems));
    compare_bytes("down", dtype, rows, f.download<float>(d_down_ws, down_elems),
                  f.download<float>(d_down_ref, down_elems));
    std::printf("%s rows=%d: pass\n", name, rows);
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
        std::mt19937 rng(4321);
        const struct {
            yuuka_dtype dtype;
            const char * name;
        } dtypes[] = {
            {YUUKA_DTYPE_Q8_0, "Q8_0"},   {YUUKA_DTYPE_Q4_K, "Q4_K"},
            {YUUKA_DTYPE_Q5_K, "Q5_K"},   {YUUKA_DTYPE_Q6_K, "Q6_K"},
            {YUUKA_DTYPE_IQ4_XS, "IQ4_XS"}, {YUUKA_DTYPE_IQ4_NL, "IQ4_NL"},
            {YUUKA_DTYPE_BF16, "BF16"},
        };
        for (const auto & d : dtypes) {
            for (int rows : {16, 64, 512}) {
                run_case(f, d.dtype, d.name, rows, rng);
            }
        }
        std::printf("typed grouped MoE bitwise parity: pass\n");
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    return 0;
}
