// Pins the device IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S, and IQ1_M block decoding and the selected and
// grouped MoE expert pipelines against the host reference.
//
// The three packed blocks are the first block of each type from
// Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf, the same fixtures that
// tensor/quant_test.go:TestDequantizeIQReference pins against ggml. The MoE
// pipeline then dequantizes the same packed expert matrices with
// yuuka_dequant_f16 and compares the grouped and selected kernels with a host
// computation over those decoded values.

#include "yuuka_hip.h"
#include "test_harness.h"
#include "host_ref.h"

#include "iq_fixture.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace yuuka_ref;

// dequant runs yuuka_dequant_f16 over one packed matrix and returns the decoded
// values as FP32. An empty result means the call failed.
// variant_block copies one 256-value block and replaces the low byte of its
// FP16 scale so every row of a test matrix decodes different values while the
// host reference and the kernel read the same bytes.
std::vector<uint8_t> variant_block(const std::vector<uint8_t> & block, int row) {
    std::vector<uint8_t> out = block;
    out[0] = uint8_t((out[0] + 7 * row) & 0xFF);
    return out;
}

// repeat_row appends count copies of one block, which is one packed row.
void append_block(std::vector<uint8_t> & packed, const std::vector<uint8_t> & block,
                  int row) {
    const std::vector<uint8_t> variant = variant_block(block, row);
    packed.insert(packed.end(), variant.begin(), variant.end());
}

float silu(float x) { return x / (1.0f + std::exp(-x)); }

float dot(const float * a, const float * b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

// quantize_q8_1_host reproduces the device Q8_1 quantizer: for each 32-value
// block the scale is amax/127 and each digit is the clamped, rounded quotient,
// so the value the expert dots see is digit * scale. The block sum the kernel
// also stores is only read by the K-quant minimum term, which the IQ codebooks
// do not use.
struct moe_buffers {
    yuuka_buffer * norm = nullptr;
    yuuka_buffer * ids = nullptr;
    yuuka_buffer * weights = nullptr;
    yuuka_buffer * counts = nullptr;
    yuuka_buffer * assign_rows = nullptr;
    yuuka_buffer * assign_slots = nullptr;
    yuuka_buffer * assign_weights = nullptr;
    yuuka_buffer * gate = nullptr;
    yuuka_buffer * up = nullptr;
    yuuka_buffer * down = nullptr;
    yuuka_buffer * gate_out = nullptr;
    yuuka_buffer * up_out = nullptr;
    yuuka_buffer * slot_act = nullptr;
    yuuka_buffer * expert_out = nullptr;
    yuuka_buffer * x = nullptr;
    yuuka_buffer * logits = nullptr;
    // Q8_1 route: the normalized tile, and the SwiGLU tile the down projection
    // reads.
    yuuka_buffer * norm_q8 = nullptr;
    yuuka_buffer * norm_ds = nullptr;
    yuuka_buffer * act_q8 = nullptr;
    yuuka_buffer * act_ds = nullptr;
};

bool alloc_buffers(context & ctx, moe_buffers & b, int rows, int experts, int used,
                   int hidden, int ffn, const std::vector<uint8_t> & gate_packed,
                   const std::vector<uint8_t> & up_packed,
                   const std::vector<uint8_t> & down_packed,
                   const std::vector<float> & norm, const std::vector<float> & logits) {
    const int slots = rows * used;
    b.norm = upload(ctx, norm.data(), norm.size() * 4);
    b.logits = upload(ctx, logits.data(), logits.size() * 4);
    b.ids = upload(ctx, nullptr, slots * 4);
    b.weights = upload(ctx, nullptr, slots * 4);
    b.counts = upload(ctx, nullptr, experts * 4);
    b.assign_rows = upload(ctx, nullptr, experts * slots * 4);
    b.assign_slots = upload(ctx, nullptr, experts * slots * 4);
    b.assign_weights = upload(ctx, nullptr, experts * slots * 4);
    b.gate = upload(ctx, gate_packed.data(), gate_packed.size());
    b.up = upload(ctx, up_packed.data(), up_packed.size());
    b.down = upload(ctx, down_packed.data(), down_packed.size());
    b.gate_out = upload(ctx, nullptr, slots * ffn * 4);
    b.up_out = upload(ctx, nullptr, slots * ffn * 4);
    b.slot_act = upload(ctx, nullptr, slots * ffn * 4);
    b.expert_out = upload(ctx, nullptr, slots * hidden * 4);
    b.x = upload(ctx, nullptr, rows * hidden * 4);
    b.norm_q8 = upload(ctx, nullptr, uint64_t(rows) * hidden);
    b.norm_ds = upload(ctx, nullptr, uint64_t(rows) * (hidden / 32) * 8);
    b.act_q8 = upload(ctx, nullptr, uint64_t(slots) * ffn);
    b.act_ds = upload(ctx, nullptr, uint64_t(slots) * (ffn / 32) * 8);
    return b.norm != nullptr && b.logits != nullptr && b.ids != nullptr &&
           b.weights != nullptr && b.counts != nullptr && b.assign_rows != nullptr &&
           b.assign_slots != nullptr && b.assign_weights != nullptr &&
           b.gate != nullptr && b.up != nullptr && b.down != nullptr &&
           b.gate_out != nullptr && b.up_out != nullptr && b.slot_act != nullptr &&
           b.expert_out != nullptr && b.x != nullptr && b.norm_q8 != nullptr &&
           b.norm_ds != nullptr && b.act_q8 != nullptr && b.act_ds != nullptr;
}

void free_buffers(moe_buffers & b) {
    yuuka_buffer * all[] = {b.norm, b.ids, b.weights, b.counts, b.assign_rows,
                            b.assign_slots, b.assign_weights, b.gate, b.up, b.down,
                            b.gate_out, b.up_out, b.slot_act, b.expert_out, b.x,
                            b.logits, b.norm_q8, b.norm_ds, b.act_q8, b.act_ds};
    for (yuuka_buffer * buffer : all) {
        if (buffer != nullptr) yuuka_buffer_free(buffer);
    }
    b = moe_buffers{};
}

yuuka_status add_route(yuuka_plan * plan, moe_buffers & b, int rows, int experts,
                       int used) {
    yuuka_op op{};
    op.code = YUUKA_OP_MOE_ROUTE;
    op.buf[0] = b.logits;
    op.buf[1] = b.ids;
    op.buf[2] = b.weights;
    op.buf[3] = b.counts;
    op.buf[4] = b.assign_rows;
    op.buf[5] = b.assign_slots;
    op.buf[6] = b.assign_weights;
    op.n[0] = rows;
    op.n[1] = experts;
    op.n[2] = used;
    return yuuka_plan_add(plan, &op);
}

yuuka_status add_reduce(yuuka_plan * plan, moe_buffers & b, int hidden, int rows,
                        int used) {
    yuuka_op op{};
    op.code = YUUKA_OP_MOE_REDUCE_ADD;
    op.buf[0] = b.x;
    op.buf[1] = b.expert_out;
    op.buf[2] = b.weights;
    op.n[0] = hidden;
    op.n[1] = rows;
    op.n[2] = used;
    return yuuka_plan_add(plan, &op);
}

yuuka_status add_grouped(yuuka_plan * plan, moe_buffers & b, int hidden, int ffn,
                         int rows, int experts, int used, uint32_t gate_dtype,
                         uint32_t down_dtype) {
    yuuka_op op{};
    op.code = YUUKA_OP_MOE_GATE_UP;
    op.buf[0] = b.norm;
    op.buf[1] = b.gate;
    op.buf[2] = b.up;
    op.buf[3] = b.counts;
    op.buf[4] = b.assign_rows;
    op.buf[5] = b.assign_slots;
    op.buf[6] = b.gate_out;
    op.buf[7] = b.up_out;
    op.n[0] = hidden;
    op.n[1] = ffn;
    op.n[2] = rows;
    op.n[3] = experts;
    op.n[4] = used;
    op.u[0] = gate_dtype;
    yuuka_status status = yuuka_plan_add(plan, &op);
    if (status != YUUKA_OK) return status;

    op = yuuka_op{};
    op.code = YUUKA_OP_SILU_MUL;
    op.buf[0] = b.gate_out;
    op.buf[1] = b.up_out;
    op.buf[2] = b.slot_act;
    op.n[0] = rows * used * ffn;
    status = yuuka_plan_add(plan, &op);
    if (status != YUUKA_OK) return status;

    op = yuuka_op{};
    op.code = YUUKA_OP_MOE_DOWN;
    op.buf[0] = b.slot_act;
    op.buf[1] = b.down;
    op.buf[2] = b.counts;
    op.buf[3] = b.assign_rows;
    op.buf[4] = b.assign_slots;
    op.buf[5] = b.expert_out;
    op.n[0] = ffn;
    op.n[1] = hidden;
    op.n[2] = rows;
    op.n[3] = experts;
    op.n[4] = used;
    op.u[0] = down_dtype;
    return yuuka_plan_add(plan, &op);
}

// add_grouped_q8 is the Q8_1 form of add_grouped: the normalized tile is
// quantized once, both expert projections run over the int8 digits, and the
// SwiGLU product is quantized for the down projection.
yuuka_status add_grouped_q8(yuuka_plan * plan, moe_buffers & b, int hidden, int ffn,
                            int rows, int experts, int used, uint32_t gate_dtype,
                            uint32_t down_dtype) {
    yuuka_op op{};
    op.code = YUUKA_OP_QUANT_Q8_1;
    op.buf[0] = b.norm;
    op.buf[1] = b.norm_q8;
    op.buf[2] = b.norm_ds;
    op.n[0] = hidden;
    op.n[1] = rows;
    yuuka_status status = yuuka_plan_add(plan, &op);
    if (status != YUUKA_OK) return status;

    op = yuuka_op{};
    op.code = YUUKA_OP_MOE_GATE_UP;
    op.route = YUUKA_ROUTE_MOE_Q8;
    op.buf[0] = b.norm_q8;
    op.buf[1] = b.norm_ds;
    op.buf[2] = b.gate;
    op.buf[3] = b.up;
    op.buf[4] = b.counts;
    op.buf[5] = b.assign_rows;
    op.buf[6] = b.assign_slots;
    op.buf[7] = b.gate_out;
    op.buf[8] = b.up_out;
    op.n[0] = hidden;
    op.n[1] = ffn;
    op.n[2] = rows;
    op.n[3] = experts;
    op.n[4] = used;
    op.u[0] = gate_dtype;
    status = yuuka_plan_add(plan, &op);
    if (status != YUUKA_OK) return status;

    op = yuuka_op{};
    op.code = YUUKA_OP_SILU_MUL_QUANT_Q8_1;
    op.buf[0] = b.gate_out;
    op.buf[1] = b.up_out;
    op.buf[2] = b.act_q8;
    op.buf[3] = b.act_ds;
    op.n[0] = ffn;
    op.n[1] = rows * used;
    status = yuuka_plan_add(plan, &op);
    if (status != YUUKA_OK) return status;

    op = yuuka_op{};
    op.code = YUUKA_OP_MOE_DOWN;
    op.route = YUUKA_ROUTE_MOE_Q8;
    op.buf[0] = b.act_q8;
    op.buf[1] = b.act_ds;
    op.buf[2] = b.down;
    op.buf[3] = b.counts;
    op.buf[4] = b.assign_rows;
    op.buf[5] = b.assign_slots;
    op.buf[6] = b.expert_out;
    op.n[0] = ffn;
    op.n[1] = hidden;
    op.n[2] = rows;
    op.n[3] = experts;
    op.n[4] = used;
    op.u[0] = down_dtype;
    return yuuka_plan_add(plan, &op);
}

yuuka_status add_selected(yuuka_plan * plan, moe_buffers & b, int hidden, int ffn,
                          int rows, int experts, int used, uint32_t gate_dtype,
                          uint32_t down_dtype) {
    yuuka_op op{};
    op.code = YUUKA_OP_MOE_GATE_UP;
    op.route = YUUKA_ROUTE_MOE_SELECTED;
    op.buf[0] = b.norm;
    op.buf[1] = b.ids;
    op.buf[2] = b.gate;
    op.buf[3] = b.up;
    op.buf[4] = b.slot_act;
    op.n[0] = hidden;
    op.n[1] = ffn;
    op.n[2] = rows;
    op.n[3] = used;
    op.n[4] = experts;
    op.u[0] = gate_dtype;
    yuuka_status status = yuuka_plan_add(plan, &op);
    if (status != YUUKA_OK) return status;

    op = yuuka_op{};
    op.code = YUUKA_OP_MOE_DOWN;
    op.route = YUUKA_ROUTE_MOE_SELECTED;
    op.buf[0] = b.slot_act;
    op.buf[1] = b.ids;
    op.buf[2] = b.down;
    op.buf[3] = b.expert_out;
    op.n[0] = ffn;
    op.n[1] = hidden;
    op.n[2] = rows;
    op.n[3] = used;
    op.n[4] = experts;
    op.u[0] = down_dtype;
    return yuuka_plan_add(plan, &op);
}

// run_pipeline executes one MoE plan over a zero residual row and returns the
// result plus the routing the device selected. mode selects the grouped FP32
// path (0), the selected FP32 path (1), or the grouped Q8_1 path (2).
int run_pipeline(context & ctx, moe_buffers & b, int mode, int hidden, int ffn,
                 int rows, int experts, int used, uint32_t gate_dtype,
                 uint32_t down_dtype, std::vector<float> & out,
                 std::vector<int32_t> & ids, std::vector<float> & weights) {
    yuuka_plan * plan = nullptr;
    CHECK_STATUS(yuuka_plan_create(ctx.device, &plan));
    yuuka_status status = add_route(plan, b, rows, experts, used);
    if (status == YUUKA_OK) {
        status = mode == 2 ? add_grouped_q8(plan, b, hidden, ffn, rows, experts, used,
                                            gate_dtype, down_dtype)
                           : mode == 1
                                 ? add_selected(plan, b, hidden, ffn, rows, experts,
                                                used, gate_dtype, down_dtype)
                                 : add_grouped(plan, b, hidden, ffn, rows, experts,
                                               used, gate_dtype, down_dtype);
    }
    if (status == YUUKA_OK) {
        status = add_reduce(plan, b, hidden, rows, used);
    }
    if (status != YUUKA_OK) {
        std::fprintf(stderr, "plan build failed: %s\n", yuuka_last_error());
        yuuka_plan_destroy(plan);
        return 1;
    }
    std::vector<float> zero(rows * hidden, 0.0f);
    CHECK_STATUS(yuuka_memcpy_h2d(b.x, zero.data(), zero.size() * 4));
    status = yuuka_plan_execute(plan, ctx.stream, 0, 0, 1, ctx.event);
    if (status == YUUKA_OK) status = yuuka_event_wait(ctx.event);
    if (status != YUUKA_OK) {
        std::fprintf(stderr, "plan execute failed: %s\n", yuuka_last_error());
        yuuka_plan_destroy(plan);
        return 1;
    }
    yuuka_plan_destroy(plan);
    out.resize(rows * hidden);
    ids.resize(rows * used);
    weights.resize(rows * used);
    CHECK_STATUS(yuuka_memcpy_d2h(out.data(), b.x, out.size() * 4));
    CHECK_STATUS(yuuka_memcpy_d2h(ids.data(), b.ids, ids.size() * 4));
    CHECK_STATUS(yuuka_memcpy_d2h(weights.data(), b.weights, weights.size() * 4));
    return 0;
}

} // namespace

int main() {
    context ctx;
    if (setup(ctx) != 0) {
        std::fprintf(stderr, "SKIP: no HIP device\n");
        return 77;
    }

    // The three reference blocks and the first eight decoded values plus the
    // block sum are the fixtures pinned by the CPU dequantization test.
    struct block_case {
        const char * name;
        uint32_t dtype;
        const char * hex;
        float first[8];
        float sum;
    };
    const block_case blocks[] = {
        {"IQ2_XXS", YUUKA_DTYPE_IQ2_XXS, iq_reference_block("IQ2_XXS"),
         {0.005362272262573242f, 0.005362272262573242f, 0.028822213411331177f,
          0.005362272262573242f, -0.005362272262573242f, 0.005362272262573242f,
          -0.005362272262573242f, 0.005362272262573242f},
         -0.09559527039527893f},
        {"IQ3_S", YUUKA_DTYPE_IQ3_S, iq_reference_block("IQ3_S"),
         {-0.0057495832443237305f, 0.013415694236755371f, 0.0019165277481079102f,
          0.013415694236755371f, 0.0019165277481079102f, -0.028747916221618652f,
          0.0019165277481079102f, 0.00958263874053955f},
         -0.0661618709564209f},
        {"IQ2_S", YUUKA_DTYPE_IQ2_S, iq_reference_block("IQ2_S"),
         {0.016642197966575623f, 0.0030962228775024414f, 0.0030962228775024414f,
          -0.0030962228775024414f, 0.0030962228775024414f, 0.016642197966575623f,
          -0.0030962228775024414f, 0.0030962228775024414f},
         -0.14647985994815826f},
    };
    std::vector<uint8_t> ref_blocks[3];
    for (int i = 0; i < 3; ++i) {
        ref_blocks[i] = from_hex(blocks[i].hex);
        CHECK(ref_blocks[i].size() == (i == 0 ? 66u : (i == 1 ? 110u : 82u)));
        const std::vector<float> got =
            dequant_f16_matrix(ctx, ref_blocks[i], 256, 1, blocks[i].dtype);
        CHECK(!got.empty());
        float first_diff = 0.0f;
        for (int j = 0; j < 8; ++j) {
            first_diff = std::fmax(first_diff, std::fabs(got[j] - blocks[i].first[j]));
        }
        float sum = 0.0f;
        for (float value : got) sum += value;
        const float sum_diff = std::fabs(sum - blocks[i].sum);
        std::printf("dequant %s: first8 max abs diff %.3g, block sum diff %.3g\n",
                    blocks[i].name, first_diff, sum_diff);
        CHECK(first_diff <= 2e-5f);
        CHECK(sum_diff <= 5e-3f);
    }

    // Two blocks per row exercise the 18- and 98-byte strides as well as
    // both halves of nonlinear blocks and all two-bit codes.
    for (uint32_t dtype : {YUUKA_DTYPE_IQ3_XXS, YUUKA_DTYPE_IQ4_NL,
                           YUUKA_DTYPE_IQ4_XS, YUUKA_DTYPE_Q2_0}) {
        const int elements = dtype == YUUKA_DTYPE_IQ4_NL ? 32 :
                             dtype == YUUKA_DTYPE_Q2_0 ? 64 : 256;
        const int bytes = dtype == YUUKA_DTYPE_IQ3_XXS ? 98 :
                          dtype == YUUKA_DTYPE_IQ4_XS ? 136 : 18;
        std::vector<uint8_t> packed(4 * bytes, 0);
        std::vector<float> ref(4 * elements);
        for (int b = 0; b < 4; ++b) {
            auto * block = packed.data() + b * bytes;
            block[1] = uint8_t(0x30 + 4 * b); // FP16 scales 1/8, 1/4, 1/2, 1.
            const float d = std::ldexp(1.0f, b - 3);
            if (dtype == YUUKA_DTYPE_IQ3_XXS) {
                for (int group = 0; group < 8; ++group) {
                    block[66 + group * 4 + 3] = uint8_t(group << 4);
                }
            } else if (dtype == YUUKA_DTYPE_IQ4_XS) {
                block[2] = block[3] = 0xAA; // High scale bits 2 for all groups.
                for (int i = 4; i < 8; ++i) block[i] = 0x11;
                for (int i = 8; i < bytes; ++i) block[i] = 0xF0;
            } else {
                for (int i = 2; i < bytes; ++i) {
                    block[i] = dtype == YUUKA_DTYPE_Q2_0 ? 0xE4 : 0xF0;
                }
            }
            for (int i = 0; i < elements; ++i) {
                float value;
                if (dtype == YUUKA_DTYPE_IQ3_XXS) {
                    value = 2.0f * (i / 32 + 0.5f);
                } else if (dtype == YUUKA_DTYPE_Q2_0) {
                    value = float(i % 4 - 1);
                } else {
                    value = i % 32 < 16 ? -127.0f : 113.0f;
                }
                ref[b * elements + i] = d * value;
            }
        }
        const auto got = dequant_f16_matrix(ctx, packed, 2 * elements, 2, dtype);
        CHECK(got == ref);
        std::printf("dequant added dtype %u: exact reference match\n", dtype);
    }

    // New codebooks added for mixed quantization checkpoints: IQ2_XS and
    // IQ1_M have their own block layouts and reference fixtures. The
    // yuuka_dequant_f16 decode must match the pinned first values and sum.
    {
        struct new_block_case {
            const char * name;
            uint32_t dtype;
            const char * hex;
            size_t bytes;
            float first[8];
            float sum;
        };
        const new_block_case new_blocks[] = {
            {"IQ2_XS", YUUKA_DTYPE_IQ2_XS, iq_reference_block("IQ2_XS"), 74,
             {-0.023497641086578369f, -0.0075192451477050781f,
              -0.0075192451477050781f, 0.0075192451477050781f,
              -0.0075192451477050781f, -0.0075192451477050781f,
              -0.023497641086578369f, 0.0075192451477050781f},
             -0.2341811f},
            {"IQ1_M", YUUKA_DTYPE_IQ1_M, iq_reference_block("IQ1_M"), 56,
             {-0.0059213638305664062f, 0.041449546813964844f,
              -0.0059213638305664062f, -0.0059213638305664062f,
              0.041449546813964844f, -0.0059213638305664062f,
              -0.053292274475097656f, 0.041449546813964844f},
             0.23008728f},
        };
        for (const auto & tc : new_blocks) {
            const std::vector<uint8_t> raw = from_hex(tc.hex);
            CHECK(raw.size() == tc.bytes);
            const std::vector<float> got =
                dequant_f16_matrix(ctx, raw, 256, 1, tc.dtype);
            CHECK(!got.empty());
            float first_diff = 0.0f;
            for (int j = 0; j < 8; ++j) {
                first_diff = std::fmax(first_diff, std::fabs(got[j] - tc.first[j]));
            }
            float sum = 0.0f;
            for (float value : got) sum += value;
            const float sum_diff = std::fabs(sum - tc.sum);
            std::printf("dequant %s: first8 max abs diff %.3g, block sum diff %.3g\n",
                        tc.name, first_diff, sum_diff);
            CHECK(first_diff <= 2e-5f);
            CHECK(sum_diff <= 5e-3f);
        }
    }

    // The MoE pipeline needs 256-value blocks in every expert row, so the
    // expert FFN width and the hidden width are both one block.
    const int hidden = 256, ffn = 256, experts = 2, used = 1, rows = 1;
    const int slots = rows * used;
    std::mt19937 rng(20260306);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> norm(hidden), logits(experts);
    for (float & value : norm) value = dist(rng);
    logits[0] = 0.5f;
    logits[1] = 0.1f;

    std::vector<uint8_t> gate_packed, up_packed;
    for (int row = 0; row < experts * ffn; ++row) {
        append_block(gate_packed, ref_blocks[0], row);
        append_block(up_packed, ref_blocks[0], row + 1);
    }
    const std::vector<float> gate_host =
        dequant_f16_matrix(ctx, gate_packed, hidden, uint64_t(experts) * ffn, YUUKA_DTYPE_IQ2_XXS);
    const std::vector<float> up_host =
        dequant_f16_matrix(ctx, up_packed, hidden, uint64_t(experts) * ffn, YUUKA_DTYPE_IQ2_XXS);
    CHECK(gate_host.size() == uint64_t(hidden) * experts * ffn);
    CHECK(up_host.size() == uint64_t(hidden) * experts * ffn);

    const uint32_t down_dtypes[2] = {YUUKA_DTYPE_IQ2_S, YUUKA_DTYPE_IQ3_S};
    const std::vector<uint8_t> & down_block_iq2s = ref_blocks[2];
    const std::vector<uint8_t> & down_block_iq3s = ref_blocks[1];
    for (int variant = 0; variant < 2; ++variant) {
        const uint32_t down_dtype = down_dtypes[variant];
        const std::vector<uint8_t> & down_block =
            down_dtype == YUUKA_DTYPE_IQ3_S ? down_block_iq3s : down_block_iq2s;
        std::vector<uint8_t> down_packed;
        for (int row = 0; row < experts * hidden; ++row) {
            append_block(down_packed, down_block, row);
        }
        const std::vector<float> down_host = dequant_f16_matrix(
            ctx, down_packed, ffn, uint64_t(experts) * hidden, down_dtype);
        CHECK(!down_host.empty());

        for (int selected = 0; selected < 2; ++selected) {
            for (int pipe_rows : {1, 4}) {
                std::vector<float> norm_rows(pipe_rows * hidden);
                for (int row = 0; row < pipe_rows; ++row) {
                    std::copy(norm.begin(), norm.end(), norm_rows.begin() + row * hidden);
                }
                std::vector<float> logits_rows(pipe_rows * experts);
                for (int row = 0; row < pipe_rows; ++row) {
                    std::copy(logits.begin(), logits.end(),
                              logits_rows.begin() + row * experts);
                }
                const int pipe_slots = pipe_rows * used;
                moe_buffers b;
                CHECK(alloc_buffers(ctx, b, pipe_rows, experts, used, hidden, ffn,
                                    gate_packed, up_packed, down_packed, norm_rows,
                                    logits_rows));
                std::vector<float> got, weights;
                std::vector<int32_t> ids;
                if (run_pipeline(ctx, b, selected, hidden, ffn, pipe_rows, experts, used,
                                 YUUKA_DTYPE_IQ2_XXS, down_dtype, got, ids, weights) != 0) {
                    free_buffers(b);
                    teardown(ctx);
                    return 1;
                }
                free_buffers(b);
                CHECK(ids.size() == size_t(pipe_slots));
                for (int slot = 0; slot < pipe_slots; ++slot) {
                    CHECK(ids[slot] == 0);
                }

                // Host reference over the decoded weights and the device routing.
                std::vector<float> want(pipe_rows * hidden, 0.0f);
                for (int row = 0; row < pipe_rows; ++row) {
                    for (int slot = 0; slot < used; ++slot) {
                        const int expert = ids[row * used + slot];
                        CHECK(expert >= 0 && expert < experts);
                        std::vector<float> act(ffn);
                        for (int j = 0; j < ffn; ++j) {
                            const float * gate_row =
                                &gate_host[(uint64_t(expert) * ffn + j) * hidden];
                            const float * up_row =
                                &up_host[(uint64_t(expert) * ffn + j) * hidden];
                            const float * x = &norm[uint64_t(row) * hidden];
                            act[j] = silu(dot(gate_row, x, hidden)) *
                                     dot(up_row, x, hidden);
                        }
                        for (int i = 0; i < hidden; ++i) {
                            const float * down_row =
                                &down_host[(uint64_t(expert) * hidden + i) * ffn];
                            want[uint64_t(row) * hidden + i] +=
                                weights[row * used + slot] * dot(down_row, act.data(), ffn);
                        }
                    }
                }
                float worst = 0.0f;
                for (size_t i = 0; i < got.size(); ++i) {
                    worst = std::fmax(worst, std::fabs(got[i] - want[i]));
                }
                std::printf("moe %s path, down dtype %u, rows %d: max abs diff %.3g\n",
                            selected != 0 ? "selected" : "grouped", down_dtype, pipe_rows,
                            worst);
                CHECK(worst <= 1e-2f);
            }
        }
    }

    // Mixed expert codebooks: IQ2_XS and IQ1_M run through the FP32 grouped
    // and selected decode paths and are compared with the host over the same
    // decoded weights and routing.
    for (uint32_t dtype : {YUUKA_DTYPE_IQ2_XS, YUUKA_DTYPE_IQ1_M}) {
        const char * name = dtype == YUUKA_DTYPE_IQ2_XS ? "IQ2_XS" : "IQ1_M";
        const std::vector<uint8_t> block = from_hex(iq_reference_block(name));
        auto append_mixed = [&](std::vector<uint8_t> & packed, int row) {
            std::vector<uint8_t> out = block;
            out[4] = uint8_t((out[4] + 11 * row) & 0xFF);
            packed.insert(packed.end(), out.begin(), out.end());
        };
        std::vector<uint8_t> mixed_gate, mixed_up, mixed_down;
        for (int row = 0; row < experts * ffn; ++row) {
            append_mixed(mixed_gate, row);
            append_mixed(mixed_up, row + 1);
        }
        for (int row = 0; row < experts * hidden; ++row) {
            append_mixed(mixed_down, row + 2);
        }
        const std::vector<float> mixed_gate_host =
            dequant_f16_matrix(ctx, mixed_gate, hidden, uint64_t(experts) * ffn, dtype);
        const std::vector<float> mixed_up_host =
            dequant_f16_matrix(ctx, mixed_up, hidden, uint64_t(experts) * ffn, dtype);
        const std::vector<float> mixed_down_host =
            dequant_f16_matrix(ctx, mixed_down, ffn, uint64_t(experts) * hidden, dtype);
        CHECK(!mixed_gate_host.empty() && !mixed_up_host.empty() && !mixed_down_host.empty());
        for (int selected = 0; selected < 2; ++selected) {
            moe_buffers b;
            CHECK(alloc_buffers(ctx, b, rows, experts, used, hidden, ffn, mixed_gate,
                                mixed_up, mixed_down, norm, logits));
            std::vector<float> got, weights;
            std::vector<int32_t> ids;
            if (run_pipeline(ctx, b, selected, hidden, ffn, rows, experts, used,
                             dtype, dtype, got, ids, weights) != 0) {
                free_buffers(b);
                teardown(ctx);
                return 1;
            }
            free_buffers(b);
            CHECK(ids.size() == size_t(slots));
            CHECK(ids[0] == 0);
            std::vector<float> want(rows * hidden, 0.0f);
            for (int row = 0; row < rows; ++row) {
                for (int slot = 0; slot < used; ++slot) {
                    const int expert = ids[row * used + slot];
                    CHECK(expert >= 0 && expert < experts);
                    std::vector<float> act(ffn);
                    for (int j = 0; j < ffn; ++j) {
                        const float * gate_row =
                            &mixed_gate_host[(uint64_t(expert) * ffn + j) * hidden];
                        const float * up_row =
                            &mixed_up_host[(uint64_t(expert) * ffn + j) * hidden];
                        const float * x = &norm[uint64_t(row) * hidden];
                        act[j] = silu(dot(gate_row, x, hidden)) *
                                 dot(up_row, x, hidden);
                    }
                    for (int i = 0; i < hidden; ++i) {
                        const float * down_row =
                            &mixed_down_host[(uint64_t(expert) * hidden + i) * ffn];
                        want[uint64_t(row) * hidden + i] +=
                            weights[row * used + slot] * dot(down_row, act.data(), ffn);
                    }
                }
            }
            float worst = 0.0f;
            for (size_t i = 0; i < got.size(); ++i) {
                worst = std::fmax(worst, std::fabs(got[i] - want[i]));
            }
            std::printf("moe %s %s path: max abs diff %.3g\n", name,
                        selected != 0 ? "selected" : "grouped", worst);
            CHECK(worst <= 1e-2f);
        }
        if (dtype == YUUKA_DTYPE_IQ2_XS) {
            moe_buffers q8_buffers;
            CHECK(alloc_buffers(ctx, q8_buffers, rows, experts, used, hidden, ffn,
                                mixed_gate, mixed_up, mixed_down, norm, logits));
            std::vector<float> q8_out, q8_weights;
            std::vector<int32_t> q8_ids;
            if (run_pipeline(ctx, q8_buffers, 2, hidden, ffn, rows, experts, used,
                             dtype, dtype, q8_out, q8_ids, q8_weights) != 0) {
                free_buffers(q8_buffers);
                teardown(ctx);
                return 1;
            }
            free_buffers(q8_buffers);
            CHECK(q8_ids.size() == size_t(slots));
            CHECK(q8_ids[0] == 0);
            std::vector<float> want(rows * hidden, 0.0f);
            for (int row = 0; row < rows; ++row) {
                const auto begin = norm.begin() + uint64_t(row) * hidden;
                const std::vector<float> x =
                    quantize_q8_1_host(std::vector<float>(begin, begin + hidden));
                const int expert = q8_ids[row * used];
                std::vector<float> act(ffn);
                for (int j = 0; j < ffn; ++j) {
                    const float * gate_row =
                        &mixed_gate_host[(uint64_t(expert) * ffn + j) * hidden];
                    const float * up_row =
                        &mixed_up_host[(uint64_t(expert) * ffn + j) * hidden];
                    act[j] = silu(dot(gate_row, x.data(), hidden)) *
                             dot(up_row, x.data(), hidden);
                }
                const std::vector<float> q_act = quantize_q8_1_host(act);
                for (int i = 0; i < hidden; ++i) {
                    const float * down_row =
                        &mixed_down_host[(uint64_t(expert) * hidden + i) * ffn];
                    want[uint64_t(row) * hidden + i] =
                        q8_weights[row * used] * dot(down_row, q_act.data(), ffn);
                }
            }
            float worst = 0.0f;
            for (size_t i = 0; i < q8_out.size(); ++i) {
                worst = std::fmax(worst, std::fabs(q8_out[i] - want[i]));
            }
            std::printf("moe %s q8 grouped path: max abs diff %.3g\n", name, worst);
            CHECK(worst <= 2e-2f);
        }
    }

    // The release qwen35moe shapes: hidden 2048 and expert FFN 512, eight
    // selected slots. These are the dimensions of the selected-expert
    // specialization, so the grouped and selected paths are both checked
    // against the host over eight distinct expert ids.
    {
        const int big_hidden = 2048, big_ffn = 512, big_experts = 8, big_used = 8;
        const int big_rows = 1;
        std::vector<float> big_norm(big_hidden), big_logits(big_experts);
        for (float & value : big_norm) value = dist(rng);
        for (int e = 0; e < big_experts; ++e) {
            big_logits[e] = -0.5f + 0.125f * float(e);
        }
        std::vector<uint8_t> big_gate, big_up;
        for (int row = 0; row < big_experts * big_ffn; ++row) {
            for (int block = 0; block < big_hidden / 256; ++block) {
                append_block(big_gate, ref_blocks[0], row * 8 + block);
                append_block(big_up, ref_blocks[0], row * 8 + block + 3);
            }
        }
        const std::vector<float> big_gate_host = dequant_f16_matrix(
            ctx, big_gate, big_hidden, uint64_t(big_experts) * big_ffn,
            YUUKA_DTYPE_IQ2_XXS);
        const std::vector<float> big_up_host = dequant_f16_matrix(
            ctx, big_up, big_hidden, uint64_t(big_experts) * big_ffn,
            YUUKA_DTYPE_IQ2_XXS);
        CHECK(!big_gate_host.empty() && !big_up_host.empty());

        for (int variant = 0; variant < 2; ++variant) {
            const uint32_t down_dtype = down_dtypes[variant];
            const std::vector<uint8_t> & down_block =
                down_dtype == YUUKA_DTYPE_IQ3_S ? down_block_iq3s : down_block_iq2s;
            std::vector<uint8_t> big_down;
            for (int row = 0; row < big_experts * big_hidden; ++row) {
                for (int block = 0; block < big_ffn / 256; ++block) {
                    append_block(big_down, down_block, row * 2 + block);
                }
            }
            const std::vector<float> big_down_host = dequant_f16_matrix(
                ctx, big_down, big_ffn, uint64_t(big_experts) * big_hidden,
                down_dtype);
            CHECK(!big_down_host.empty());

            for (int selected = 0; selected < 2; ++selected) {
                moe_buffers b;
                CHECK(alloc_buffers(ctx, b, big_rows, big_experts, big_used,
                                    big_hidden, big_ffn, big_gate, big_up, big_down,
                                    big_norm, big_logits));
                std::vector<float> got, weights;
                std::vector<int32_t> ids;
                if (run_pipeline(ctx, b, selected, big_hidden, big_ffn, big_rows,
                                 big_experts, big_used, YUUKA_DTYPE_IQ2_XXS,
                                 down_dtype, got, ids, weights) != 0) {
                    free_buffers(b);
                    teardown(ctx);
                    return 1;
                }
                free_buffers(b);
                CHECK(ids.size() == size_t(big_used));
                for (int slot = 0; slot < big_used; ++slot) {
                    CHECK(ids[slot] >= 0 && ids[slot] < big_experts);
                    for (int prior = 0; prior < slot; ++prior) {
                        CHECK(ids[prior] != ids[slot]);
                    }
                }
                std::vector<float> want(big_hidden, 0.0f);
                for (int slot = 0; slot < big_used; ++slot) {
                    const int expert = ids[slot];
                    std::vector<float> act(big_ffn);
                    for (int j = 0; j < big_ffn; ++j) {
                        const float * gate_row =
                            &big_gate_host[(uint64_t(expert) * big_ffn + j) * big_hidden];
                        const float * up_row =
                            &big_up_host[(uint64_t(expert) * big_ffn + j) * big_hidden];
                        act[j] = silu(dot(gate_row, big_norm.data(), big_hidden)) *
                                 dot(up_row, big_norm.data(), big_hidden);
                    }
                    for (int i = 0; i < big_hidden; ++i) {
                        const float * down_row =
                            &big_down_host[(uint64_t(expert) * big_hidden + i) * big_ffn];
                        want[i] += weights[slot] * dot(down_row, act.data(), big_ffn);
                    }
                }
                float worst = 0.0f;
                for (int i = 0; i < big_hidden; ++i) {
                    worst = std::fmax(worst, std::fabs(got[i] - want[i]));
                }
                std::printf("moe 2048/512 %s path, down dtype %u: max abs diff %.3g\n",
                            selected != 0 ? "selected" : "grouped", down_dtype, worst);
                CHECK(worst <= 1e-2f);
            }
        }
    }

    // Q8_1 expert route. The assignment tile is sixteen, so a 32-row chunk with
    // one slot per row and logits that alternate the winner fills the tile for
    // both experts. The reference reprocesses the same device routing over the
    // decoded weights and the dequantized Q8_1 activations, which is the numeric
    // contract of the int8 route.
    {
        const int q_rows = 32;
        const int q_hidden = hidden, q_ffn = ffn;
        const int q_experts = experts, q_used = used;
        std::vector<float> q_norm(uint64_t(q_rows) * q_hidden);
        for (float & value : q_norm) value = dist(rng);
        std::vector<float> q_logits(uint64_t(q_rows) * q_experts);
        for (int row = 0; row < q_rows; ++row) {
            q_logits[row * q_experts + 0] = (row % 2 == 0) ? 0.6f : 0.2f;
            q_logits[row * q_experts + 1] = (row % 2 == 0) ? 0.2f : 0.6f;
        }
        std::vector<uint8_t> q_down_packed;
        for (int row = 0; row < q_experts * q_hidden; ++row) {
            append_block(q_down_packed, ref_blocks[2], row);
        }
        const std::vector<float> q_down_host = dequant_f16_matrix(
            ctx, q_down_packed, q_ffn, uint64_t(q_experts) * q_hidden,
            YUUKA_DTYPE_IQ2_S);
        CHECK(!q_down_host.empty());

        moe_buffers b;
        CHECK(alloc_buffers(ctx, b, q_rows, q_experts, q_used, q_hidden, q_ffn,
                            gate_packed, up_packed, q_down_packed, q_norm, q_logits));
        std::vector<float> fp32_out, fp32_weights, q8_out, q8_weights;
        std::vector<int32_t> fp32_ids, q8_ids;
        if (run_pipeline(ctx, b, 0, q_hidden, q_ffn, q_rows, q_experts, q_used,
                         YUUKA_DTYPE_IQ2_XXS, YUUKA_DTYPE_IQ2_S, fp32_out, fp32_ids,
                         fp32_weights) != 0) {
            free_buffers(b);
            teardown(ctx);
            return 1;
        }
        if (run_pipeline(ctx, b, 2, q_hidden, q_ffn, q_rows, q_experts, q_used,
                         YUUKA_DTYPE_IQ2_XXS, YUUKA_DTYPE_IQ2_S, q8_out, q8_ids,
                         q8_weights) != 0) {
            free_buffers(b);
            teardown(ctx);
            return 1;
        }
        free_buffers(b);
        CHECK(q8_ids == fp32_ids);
        int per_expert[4] = {0, 0, 0, 0};
        for (int32_t expert : q8_ids) {
            CHECK(expert >= 0 && expert < q_experts);
            per_expert[expert]++;
        }
        CHECK(per_expert[0] == q_rows / 2 && per_expert[1] == q_rows / 2);

        std::vector<float> want(uint64_t(q_rows) * q_hidden, 0.0f);
        for (int row = 0; row < q_rows; ++row) {
            const auto begin = q_norm.begin() + uint64_t(row) * q_hidden;
            const std::vector<float> x =
                quantize_q8_1_host(std::vector<float>(begin, begin + q_hidden));
            const int expert = q8_ids[row * q_used];
            std::vector<float> act(q_ffn);
            for (int j = 0; j < q_ffn; ++j) {
                const float * gate_row =
                    &gate_host[(uint64_t(expert) * q_ffn + j) * q_hidden];
                const float * up_row =
                    &up_host[(uint64_t(expert) * q_ffn + j) * q_hidden];
                act[j] = silu(dot(gate_row, x.data(), q_hidden)) *
                         dot(up_row, x.data(), q_hidden);
            }
            const std::vector<float> q_act = quantize_q8_1_host(act);
            for (int i = 0; i < q_hidden; ++i) {
                const float * down_row =
                    &q_down_host[(uint64_t(expert) * q_hidden + i) * q_ffn];
                want[uint64_t(row) * q_hidden + i] =
                    q8_weights[row * q_used] * dot(down_row, q_act.data(), q_ffn);
            }
        }
        float worst = 0.0f;
        for (size_t i = 0; i < q8_out.size(); ++i) {
            worst = std::fmax(worst, std::fabs(q8_out[i] - want[i]));
        }
        std::printf("moe q8 grouped path, down dtype %u: max abs diff %.3g\n",
                    uint32_t(YUUKA_DTYPE_IQ2_S), worst);
        CHECK(worst <= 2e-2f);
    }

    // Shared expert: x += sigmoid(dot(gate, norm[row])) * src[row].
    {
        const int rows2 = 2;
        std::vector<float> x(rows2 * hidden), src(rows2 * hidden), gate(hidden);
        std::vector<float> norm2(rows2 * hidden);
        for (float & value : x) value = dist(rng);
        for (float & value : src) value = dist(rng);
        for (float & value : gate) value = dist(rng);
        for (float & value : norm2) value = dist(rng);
        std::vector<float> want = x;
        for (int row = 0; row < rows2; ++row) {
            const float weight =
                1.0f / (1.0f + std::exp(-dot(gate.data(), &norm2[row * hidden], hidden)));
            for (int i = 0; i < hidden; ++i) {
                const uint64_t index = uint64_t(row) * hidden + i;
                want[index] += weight * src[index];
            }
        }
        yuuka_buffer * x_buf = upload(ctx, x.data(), x.size() * 4);
        yuuka_buffer * src_buf = upload(ctx, src.data(), src.size() * 4);
        yuuka_buffer * gate_buf = upload(ctx, gate.data(), gate.size() * 4);
        yuuka_buffer * norm_buf = upload(ctx, norm2.data(), norm2.size() * 4);
        CHECK(x_buf && src_buf && gate_buf && norm_buf);
        yuuka_plan * plan = nullptr;
        CHECK_STATUS(yuuka_plan_create(ctx.device, &plan));
        yuuka_op op{};
        op.code = YUUKA_OP_MOE_SHARED_ADD;
        op.buf[0] = x_buf;
        op.buf[1] = src_buf;
        op.buf[2] = gate_buf;
        op.buf[3] = norm_buf;
        op.n[0] = hidden;
        op.n[1] = rows2;
        CHECK_STATUS(yuuka_plan_add(plan, &op));
        CHECK_STATUS(yuuka_plan_execute(plan, ctx.stream, 0, 0, 1, ctx.event));
        CHECK_STATUS(yuuka_event_wait(ctx.event));
        yuuka_plan_destroy(plan);
        std::vector<float> got(x.size());
        CHECK_STATUS(yuuka_memcpy_d2h(got.data(), x_buf, got.size() * 4));
        yuuka_buffer_free(x_buf);
        yuuka_buffer_free(src_buf);
        yuuka_buffer_free(gate_buf);
        yuuka_buffer_free(norm_buf);
        float worst = 0.0f;
        for (size_t i = 0; i < got.size(); ++i) {
            worst = std::fmax(worst, std::fabs(got[i] - want[i]));
        }
        std::printf("moe shared add: max abs diff %.3g\n", worst);
        CHECK(worst <= 1e-5f);
    }

    teardown(ctx);
    std::printf("iq moe correctness: pass\n");
    return 0;
}
