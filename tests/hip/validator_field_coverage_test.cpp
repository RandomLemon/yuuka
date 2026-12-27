// Plan-validation coverage for the op fields a dispatcher reads.
//
// Two defects are pinned here. First, L2NORM dispatched n[2] as the row stride
// while the validator sized the span as heads*size, so a stride larger than
// the row width passed validation and the kernel then addressed past the
// validated span. Second, eleven opcodes passed f[] fields to kernels with no
// finiteness check, so a NaN or an infinity reached the device silently.
//
// Every case has a control with a valid field, so a rejection cannot pass for
// the wrong reason.

#include "yuuka_hip.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

namespace {

bool expect(yuuka_status got, yuuka_status want, const char * name) {
    if (got == want) {
        std::printf("%s: %s\n", name, got == YUUKA_OK ? "accepted" : "rejected");
        return true;
    }
    std::fprintf(stderr, "%s: status %d, want %d (%s)\n", name, int(got), int(want),
                 yuuka_last_error());
    return false;
}

// l2norm_stride covers the span a stride larger than the row width needs.
bool l2norm_stride(yuuka_plan * plan, yuuka_buffer * exact, yuuka_buffer * roomy) {
    bool ok = true;
    const uint64_t heads = 4;
    const uint64_t size = 8;
    const float eps = 1e-6f;

    yuuka_op tight{};
    tight.code = YUUKA_OP_L2NORM;
    tight.buf[0] = exact;
    tight.buf[2] = exact;
    tight.n[0] = heads;
    tight.n[1] = size;
    tight.n[2] = size;
    tight.f[0] = eps;
    tight.f[1] = 1.0f;
    ok = expect(yuuka_plan_add(plan, &tight), YUUKA_OK, "l2norm stride == width") && ok;

    yuuka_op wide{};
    wide.code = YUUKA_OP_L2NORM;
    wide.buf[0] = exact;
    wide.buf[2] = exact;
    wide.n[0] = heads;
    wide.n[1] = size;
    wide.n[2] = 2 * size;
    wide.f[0] = eps;
    wide.f[1] = 1.0f;
    ok = expect(yuuka_plan_add(plan, &wide), YUUKA_ERR_INVALID_ARGUMENT,
                "l2norm stride > width in a heads*size buffer") && ok;

    yuuka_op wide_roomy = wide;
    wide_roomy.buf[0] = roomy;
    wide_roomy.buf[2] = roomy;
    ok = expect(yuuka_plan_add(plan, &wide_roomy), YUUKA_OK,
                "l2norm stride > width in a stride-sized buffer") && ok;

    yuuka_op nan_eps = tight;
    nan_eps.f[0] = std::numeric_limits<float>::quiet_NaN();
    ok = expect(yuuka_plan_add(plan, &nan_eps), YUUKA_ERR_INVALID_ARGUMENT,
                "l2norm NaN epsilon") && ok;

    yuuka_op inf_scale = tight;
    inf_scale.f[1] = std::numeric_limits<float>::infinity();
    ok = expect(yuuka_plan_add(plan, &inf_scale), YUUKA_ERR_INVALID_ARGUMENT,
                "l2norm infinite extra scale") && ok;
    return ok;
}

// rmsnorm_eps covers the epsilon a norm op passes to its kernel.
bool rmsnorm_eps(yuuka_plan * plan, yuuka_buffer * roomy) {
    bool ok = true;
    yuuka_op op{};
    op.code = YUUKA_OP_RMSNORM;
    op.buf[0] = roomy;
    op.buf[1] = roomy;
    op.buf[2] = roomy;
    op.n[0] = 8;
    op.f[0] = 1e-6f;
    ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "rmsnorm finite epsilon") && ok;

    yuuka_op nan_eps = op;
    nan_eps.f[0] = std::numeric_limits<float>::quiet_NaN();
    ok = expect(yuuka_plan_add(plan, &nan_eps), YUUKA_ERR_INVALID_ARGUMENT,
                "rmsnorm NaN epsilon") && ok;

    yuuka_op inf_eps = op;
    inf_eps.f[0] = std::numeric_limits<float>::infinity();
    ok = expect(yuuka_plan_add(plan, &inf_eps), YUUKA_ERR_INVALID_ARGUMENT,
                "rmsnorm infinite epsilon") && ok;
    return ok;
}

// rope_base covers the RoPE base a rope op passes to its kernel.
bool rope_base(yuuka_plan * plan, yuuka_buffer * roomy) {
    bool ok = true;
    yuuka_op op{};
    op.code = YUUKA_OP_ROPE;
    op.buf[0] = roomy;
    op.n[0] = 2;
    op.n[1] = 64;
    op.n[2] = 32;
    op.n[3] = 32;
    op.f[0] = 10000.0f;
    ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "rope finite base") && ok;

    yuuka_op nan_base = op;
    nan_base.f[0] = std::numeric_limits<float>::quiet_NaN();
    ok = expect(yuuka_plan_add(plan, &nan_base), YUUKA_ERR_INVALID_ARGUMENT,
                "rope NaN base") && ok;
    return ok;
}

// attention_scale covers the scale an attention op passes to its kernel. Only
// finiteness is enforced: the value's range is a planning decision, and a range
// check here would preempt the more specific validation a caller needs to see.
bool attention_scale(yuuka_plan * plan, yuuka_buffer * roomy) {
    bool ok = true;
    yuuka_op op{};
    op.code = YUUKA_OP_ATTENTION;
    for (int slot = 0; slot < 6; ++slot) {
        op.buf[slot] = roomy;
    }
    op.n[0] = 2;
    op.n[1] = 4;
    op.n[2] = 32;
    op.n[3] = 64;
    op.u[0] = 128;
    op.f[0] = 0.1767767f;
    ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "attention positive scale") && ok;

    yuuka_op zero_scale = op;
    zero_scale.f[0] = 0.0f;
    ok = expect(yuuka_plan_add(plan, &zero_scale), YUUKA_OK,
                "attention zero scale stays a planning decision") && ok;

    yuuka_op nan_scale = op;
    nan_scale.f[0] = std::numeric_limits<float>::quiet_NaN();
    ok = expect(yuuka_plan_add(plan, &nan_scale), YUUKA_ERR_INVALID_ARGUMENT,
                "attention NaN scale") && ok;
    return ok;
}

// scale_field covers the scale op, whose value may be any finite number.
bool scale_field(yuuka_plan * plan, yuuka_buffer * roomy) {
    bool ok = true;
    yuuka_op op{};
    op.code = YUUKA_OP_SCALE;
    op.buf[0] = roomy;
    op.n[0] = 16;
    op.f[0] = -2.0f;
    ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "scale negative finite value") && ok;

    yuuka_op nan_scale = op;
    nan_scale.f[0] = std::numeric_limits<float>::quiet_NaN();
    ok = expect(yuuka_plan_add(plan, &nan_scale), YUUKA_ERR_INVALID_ARGUMENT,
                "scale NaN value") && ok;
    return ok;
}

// mmq_direct_alignment covers the direct int8 layout, which reads its weight
// and activation spans with 16-byte vector loads. The planner resolves the
// route for aligned spans only; the validator makes that a precondition.
bool mmq_direct_alignment(yuuka_plan * plan, yuuka_buffer * roomy) {
    bool ok = true;
    yuuka_op op{};
    op.code = YUUKA_OP_GEMM;
    op.buf[0] = roomy;
    op.buf[1] = roomy;
    op.buf[2] = roomy;
    op.buf[3] = roomy;
    // 256 -> 256 at 64 rows keeps every span inside the shared 8 MiB buffer;
    // the alignment precondition does not depend on the measured shape table.
    op.n[0] = 256;
    op.n[1] = 256;
    op.n[2] = 64;
    op.n[3] = 1;
    op.u[0] = YUUKA_DTYPE_Q4_K;
    op.u[1] = YUUKA_GEMM_PATH_MMQ;
    op.u[2] = 32;
    op.u[3] = 0;
    ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "mmq direct aligned spans") && ok;

    yuuka_op unaligned_weight = op;
    unaligned_weight.off[0] = 4;
    ok = expect(yuuka_plan_add(plan, &unaligned_weight), YUUKA_ERR_INVALID_ARGUMENT,
                "mmq direct unaligned weight span") && ok;

    yuuka_op unaligned_activation = op;
    unaligned_activation.off[1] = 8;
    ok = expect(yuuka_plan_add(plan, &unaligned_activation), YUUKA_ERR_INVALID_ARGUMENT,
                "mmq direct unaligned activation span") && ok;

    yuuka_op generic = op;
    generic.n[3] = 0;
    generic.off[1] = 8;
    ok = expect(yuuka_plan_add(plan, &generic), YUUKA_OK,
                "mmq generic tile with an unaligned activation span") && ok;
    return ok;
}

} // namespace

int main() {
    yuuka_device * device = nullptr;
    if (yuuka_device_open(0, &device) != YUUKA_OK) {
        std::fprintf(stderr, "SKIP: no usable HIP device: %s\n", yuuka_last_error());
        return 77;
    }
    yuuka_buffer * exact = nullptr;
    yuuka_buffer * roomy = nullptr;
    yuuka_plan * plan = nullptr;
    bool ok = yuuka_buffer_alloc(device, 4 * 8 * sizeof(float), &exact) == YUUKA_OK &&
              yuuka_buffer_alloc(device, 8u << 20, &roomy) == YUUKA_OK &&
              yuuka_plan_create(device, &plan) == YUUKA_OK;
    if (!ok) {
        std::fprintf(stderr, "setup failed: %s\n", yuuka_last_error());
        return 1;
    }
    ok = l2norm_stride(plan, exact, roomy) && ok;
    ok = rmsnorm_eps(plan, roomy) && ok;
    ok = rope_base(plan, roomy) && ok;
    ok = attention_scale(plan, roomy) && ok;
    ok = scale_field(plan, roomy) && ok;
    ok = mmq_direct_alignment(plan, roomy) && ok;

    yuuka_plan_destroy(plan);
    yuuka_buffer_free(roomy);
    yuuka_buffer_free(exact);
    yuuka_device_close(device);
    if (ok) {
        std::printf("validator field coverage: pass\n");
    }
    return ok ? 0 : 1;
}
