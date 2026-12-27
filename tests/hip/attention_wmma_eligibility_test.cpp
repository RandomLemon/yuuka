// Native side of the paged prefill attention route contract.
//
// A plan that leaves the tiled flag clear requests the FP16 MMA route, so the
// bridge requires a geometry the kernel covers; a plan that sets the flag may
// use any geometry. The eligibility table mirrors
// backend/hip/attention_prefill_route_test.go, and the thresholds the dispatch
// compares against the execution position must be exact non-negative integers.

#include "yuuka_hip.h"

#include <cstdio>

namespace {

bool expect(yuuka_status got, yuuka_status want, const char * name) {
    if (got == want) {
        return true;
    }
    std::fprintf(stderr, "%s: status %d, want %d (%s)\n", name, int(got), int(want),
                 yuuka_last_error());
    return false;
}

struct Geometry {
    const char * name;
    int kv_heads;
    int heads;
    int head_dim;
    uint32_t dtype;
    bool eligible;
};

yuuka_op make_op(yuuka_buffer * roomy, const Geometry & g) {
    yuuka_op op{};
    op.code = YUUKA_OP_ATTENTION_PREFILL;
    op.route = YUUKA_ROUTE_ATTENTION_PREFILL_PAGED;
    for (int slot = 0; slot < 5; ++slot) {
        op.buf[slot] = roomy;
    }
    op.n[0] = uint64_t(g.kv_heads);
    op.n[1] = uint64_t(g.heads);
    op.n[2] = uint64_t(g.head_dim);
    op.n[3] = uint64_t(g.kv_heads * g.head_dim);
    op.n[4] = 64;
    op.n[5] = 0;
    op.u[0] = 16;
    op.u[1] = 256;
    op.u[2] = g.dtype;
    op.f[0] = 0.125f;
    op.f[1] = 64.0f;
    op.f[2] = 256.0f;
    op.f[3] = 512.0f;
    return op;
}

} // namespace

int main() {
    yuuka_device * device = nullptr;
    if (yuuka_device_open(0, &device) != YUUKA_OK) {
        std::fprintf(stderr, "SKIP: no usable HIP device: %s\n", yuuka_last_error());
        return 77;
    }
    yuuka_buffer * roomy = nullptr;
    yuuka_buffer * out_buf = nullptr;
    yuuka_buffer * scratch_buf = nullptr;
    yuuka_plan * plan = nullptr;
    if (yuuka_buffer_alloc(device, 32u << 20, &roomy) != YUUKA_OK ||
        yuuka_buffer_alloc(device, 32u << 20, &out_buf) != YUUKA_OK ||
        yuuka_buffer_alloc(device, 32u << 20, &scratch_buf) != YUUKA_OK ||
        yuuka_plan_create(device, &plan) != YUUKA_OK) {
        std::fprintf(stderr, "setup failed: %s\n", yuuka_last_error());
        return 1;
    }

    const Geometry table[] = {
        {"ratio 4 width 64 F32", 4, 16, 64, YUUKA_DTYPE_F32, true},
        {"ratio 4 width 128 F16", 4, 16, 128, YUUKA_DTYPE_F16, true},
        {"ratio 4 width 256 Q8_0", 4, 16, 256, YUUKA_DTYPE_Q8_0, true},
        {"ratio 8 width 256 F16", 4, 32, 256, YUUKA_DTYPE_F16, true},
        {"ratio 8 width 256 F32", 4, 32, 256, YUUKA_DTYPE_F32, false},
        {"ratio 12 width 256 F32", 4, 48, 256, YUUKA_DTYPE_F32, false},
        {"width 96 F16", 4, 16, 96, YUUKA_DTYPE_F16, false},
    };

    bool ok = true;
    for (const Geometry & g : table) {
        yuuka_op wmma = make_op(roomy, g);
        ok = expect(yuuka_plan_add(plan, &wmma),
                    g.eligible ? YUUKA_OK : YUUKA_ERR_UNSUPPORTED, g.name) && ok;

        yuuka_op tiled = make_op(roomy, g);
        tiled.flags = YUUKA_OP_FLAG_PREFILL_ATTENTION_TILED;
        ok = expect(yuuka_plan_add(plan, &tiled), YUUKA_OK, "tiled route") && ok;
    }

    // A BLAS plan declares both routes: rocBLAS when the prefix threshold in
    // f[2] is met and the tiled route otherwise.
    yuuka_op blas = make_op(roomy, table[0]);
    blas.buf[3] = out_buf;      // writable output
    blas.buf[5] = scratch_buf;  // writable BLAS scratch
    blas.u[2] = YUUKA_DTYPE_F16;
    blas.u[3] = 0;
    blas.flags = YUUKA_OP_FLAG_PREFILL_BLAS;
    ok = expect(yuuka_plan_add(plan, &blas), YUUKA_ERR_INVALID_ARGUMENT,
                "blas plan without the declared tiled fallback") && ok;

    yuuka_op blas_declared = blas;
    blas_declared.flags = YUUKA_OP_FLAG_PREFILL_BLAS | YUUKA_OP_FLAG_PREFILL_ATTENTION_TILED;
    blas_declared.f[2] = 2048.0f;
    ok = expect(yuuka_plan_add(plan, &blas_declared), YUUKA_OK,
                "blas plan with the declared fallback and threshold") && ok;

    yuuka_op blas_fractional = blas_declared;
    blas_fractional.f[2] = 2048.5f;
    ok = expect(yuuka_plan_add(plan, &blas_fractional), YUUKA_ERR_INVALID_ARGUMENT,
                "blas plan with a fractional prefix threshold") && ok;

    yuuka_op fractional = make_op(roomy, table[0]);
    fractional.f[1] = 1.5f;
    ok = expect(yuuka_plan_add(plan, &fractional), YUUKA_ERR_INVALID_ARGUMENT,
                "fractional row threshold") && ok;

    yuuka_op negative = make_op(roomy, table[0]);
    negative.f[2] = -1.0f;
    ok = expect(yuuka_plan_add(plan, &negative), YUUKA_ERR_INVALID_ARGUMENT,
                "negative prefix threshold") && ok;

    yuuka_plan_destroy(plan);
    yuuka_buffer_free(scratch_buf);
    yuuka_buffer_free(out_buf);
    yuuka_buffer_free(roomy);
    yuuka_device_close(device);
    if (ok) {
        std::printf("paged prefill attention route eligibility: pass\n");
    }
    return ok ? 0 : 1;
}
