// Per-field encoding attributes: the declared rules, the row resolution, and
// the yuuka_plan_add wiring.
//
// The rules live in op_field_attrs.h, so the unit cases exercise every rule on
// a synthetic descriptor without depending on which rows ops.def declares
// today, and the plan cases pin the wiring through the public ABI. Every
// rejection has a control with an accepted value, so a rejection cannot pass
// for the wrong reason.

#include "op_field_attrs.h"
#include "slot_schema.h"
#include "yuuka_hip.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <string>

namespace {

using yuuka::OpFieldAttrDesc;
using yuuka::OpFieldAttrViolation;

bool expect(yuuka_status got, yuuka_status want, const char * name) {
    if (got == want) {
        std::printf("%s: %s\n", name, got == YUUKA_OK ? "accepted" : "rejected");
        return true;
    }
    std::fprintf(stderr, "%s: status %d, want %d (%s)\n", name, int(got), int(want),
                 yuuka_last_error());
    return false;
}

bool expect_violation(OpFieldAttrViolation got, OpFieldAttrViolation want, const char * name) {
    if (got == want) {
        std::printf("%s: %s\n", name,
                    got == OpFieldAttrViolation::None ? "accepted" : "rejected");
        return true;
    }
    std::fprintf(stderr, "%s: violation %d, want %d\n", name, int(got), int(want));
    return false;
}

OpFieldAttrDesc integral_attr(uint8_t block, uint8_t index, uint8_t flags, const char * name,
                              uint64_t min_u, uint64_t max_u, uint64_t sentinel_u) {
    OpFieldAttrDesc attr{};
    attr.code = YUUKA_OP_RMSNORM;
    attr.route = 0;
    attr.block = block;
    attr.index = index;
    attr.flags = flags;
    attr.name = name;
    attr.min_u = min_u;
    attr.max_u = max_u;
    attr.sentinel_u = sentinel_u;
    return attr;
}

OpFieldAttrDesc float_attr(uint8_t index, uint8_t flags, const char * name, float min_f,
                           float max_f, float sentinel_f) {
    OpFieldAttrDesc attr{};
    attr.code = YUUKA_OP_RMSNORM;
    attr.route = 0;
    attr.block = 2;
    attr.index = index;
    attr.flags = flags;
    attr.name = name;
    attr.min_f = min_f;
    attr.max_f = max_f;
    attr.sentinel_f = sentinel_f;
    return attr;
}

// fill_valid sets every annotated field of the row that serves op to a value
// that satisfies its declared attributes, so a case can vary one field without
// another field of the same row masking the result.
void fill_valid(yuuka_op & op) {
    for (size_t i = 0; i < yuuka::kOpFieldAttrCount; ++i) {
        const OpFieldAttrDesc & attr = yuuka::kOpFieldAttrs[i];
        if (!yuuka::op_field_attr_row_applies(op.code, op.route, attr)) {
            continue;
        }
        const bool has_min = (attr.flags & 1u) != 0u;
        const bool has_max = (attr.flags & 2u) != 0u;
        const bool has_sentinel = (attr.flags & 4u) != 0u;
        const bool required = (attr.flags & 8u) != 0u;
        if (attr.block == 2u) {
            float value = has_min ? attr.min_f : (has_max ? attr.max_f : 0.0f);
            if (has_sentinel && required && value == attr.sentinel_f) {
                value = attr.sentinel_f + 1.0f;
            }
            op.f[attr.index] = value;
        } else {
            uint64_t value = has_min ? attr.min_u : (has_max ? attr.max_u : 1ull);
            if (has_sentinel && required && value == attr.sentinel_u) {
                value = attr.sentinel_u + 1ull;
            }
            if (attr.block == 0u) {
                op.n[attr.index] = value;
            } else {
                op.u[attr.index] = static_cast<uint32_t>(value);
            }
        }
    }
}

// checker_cases pins every attribute kind on a synthetic descriptor.
bool checker_cases() {
    bool ok = true;
    yuuka_op op{};
    op.code = YUUKA_OP_RMSNORM;
    op.route = YUUKA_ROUTE_DEFAULT;

    const OpFieldAttrDesc min_attr = integral_attr(0, 0, 1u, "count", 4, 0, 0);
    op.n[0] = 4;
    ok = expect_violation(yuuka::op_field_attr_violation(op, min_attr),
                          OpFieldAttrViolation::None, "min accepts its bound") && ok;
    op.n[0] = 3;
    ok = expect_violation(yuuka::op_field_attr_violation(op, min_attr),
                          OpFieldAttrViolation::BelowMin, "min rejects a value below it") && ok;

    const OpFieldAttrDesc max_attr = integral_attr(0, 0, 2u, "count", 0, 8, 0);
    op.n[0] = 8;
    ok = expect_violation(yuuka::op_field_attr_violation(op, max_attr),
                          OpFieldAttrViolation::None, "max accepts its bound") && ok;
    op.n[0] = 9;
    ok = expect_violation(yuuka::op_field_attr_violation(op, max_attr),
                          OpFieldAttrViolation::AboveMax, "max rejects a value above it") && ok;

    // A sentinel exempts its value from the bounds unless the field is required.
    const OpFieldAttrDesc sentinel_attr = integral_attr(0, 0, 1u | 2u | 4u, "count", 4, 8, 0);
    op.n[0] = 0;
    ok = expect_violation(yuuka::op_field_attr_violation(op, sentinel_attr),
                          OpFieldAttrViolation::None, "an unset sentinel skips the bounds") && ok;
    op.n[0] = 2;
    ok = expect_violation(yuuka::op_field_attr_violation(op, sentinel_attr),
                          OpFieldAttrViolation::BelowMin,
                          "a set value still obeys the bounds") && ok;

    const OpFieldAttrDesc required_attr = integral_attr(0, 0, 1u | 4u | 8u, "count", 4, 0, 0);
    op.n[0] = 0;
    ok = expect_violation(yuuka::op_field_attr_violation(op, required_attr),
                          OpFieldAttrViolation::RequiredSentinel,
                          "a required field may not carry its sentinel") && ok;
    op.n[0] = 4;
    ok = expect_violation(yuuka::op_field_attr_violation(op, required_attr),
                          OpFieldAttrViolation::None, "a required field accepts a set value") && ok;

    const OpFieldAttrDesc float_min = float_attr(0, 1u, "eps", 0.0f, 0.0f, 0.0f);
    op.f[0] = 0.0f;
    ok = expect_violation(yuuka::op_field_attr_violation(op, float_min),
                          OpFieldAttrViolation::None, "float min accepts its bound") && ok;
    op.f[0] = -1.0f;
    ok = expect_violation(yuuka::op_field_attr_violation(op, float_min),
                          OpFieldAttrViolation::BelowMin,
                          "float min rejects a value below it") && ok;
    op.f[0] = std::numeric_limits<float>::quiet_NaN();
    ok = expect_violation(yuuka::op_field_attr_violation(op, float_min),
                          OpFieldAttrViolation::NotFinite,
                          "a bounded float field rejects NaN") && ok;
    op.f[0] = std::numeric_limits<float>::infinity();
    ok = expect_violation(yuuka::op_field_attr_violation(op, float_min),
                          OpFieldAttrViolation::NotFinite,
                          "a bounded float field rejects an infinity") && ok;

    // A u[] field reads op.u, not op.n.
    const OpFieldAttrDesc u_attr = integral_attr(1, 1, 2u, "capacity", 0, 16, 0);
    op.u[1] = 16;
    ok = expect_violation(yuuka::op_field_attr_violation(op, u_attr),
                          OpFieldAttrViolation::None, "u[] max accepts its bound") && ok;
    op.u[1] = 17;
    ok = expect_violation(yuuka::op_field_attr_violation(op, u_attr),
                          OpFieldAttrViolation::AboveMax,
                          "u[] max rejects a value above it") && ok;
    return ok;
}

// row_cases pins which row serves an operation: the base row serves route 0,
// and a route with its own field row replaces the base attributes instead of
// inheriting them.
bool row_cases() {
    bool ok = true;
    yuuka_op op{};
    op.code = YUUKA_OP_ATTENTION;
    op.route = YUUKA_ROUTE_DEFAULT;
    fill_valid(op);
    op.u[0] = 0;
    ok = expect_violation(yuuka::op_field_attrs_violation(op, nullptr),
                          OpFieldAttrViolation::RequiredSentinel,
                          "the dense attention row requires a capacity") && ok;
    op.u[0] = 4;
    ok = expect_violation(yuuka::op_field_attrs_violation(op, nullptr),
                          OpFieldAttrViolation::None,
                          "the dense attention row accepts a set capacity") && ok;

    op.route = YUUKA_ROUTE_ATTENTION_PAGED;
    fill_valid(op);
    op.u[0] = 16;
    op.u[1] = 0;
    ok = expect_violation(yuuka::op_field_attrs_violation(op, nullptr),
                          OpFieldAttrViolation::None,
                          "a route with its own field row does not inherit the base attributes") && ok;

    op.code = YUUKA_OP_RMSNORM;
    op.route = YUUKA_ROUTE_DEFAULT;
    fill_valid(op);
    op.f[0] = -1.0f;
    ok = expect_violation(yuuka::op_field_attrs_violation(op, nullptr),
                          OpFieldAttrViolation::BelowMin,
                          "the rmsnorm row rejects a negative epsilon") && ok;
    op.f[0] = 0.0f;
    ok = expect_violation(yuuka::op_field_attrs_violation(op, nullptr),
                          OpFieldAttrViolation::None,
                          "the rmsnorm row accepts a zero epsilon") && ok;
    op.route = YUUKA_ROUTE_RMSNORM_BATCH;
    fill_valid(op);
    op.f[0] = -1.0f;
    ok = expect_violation(yuuka::op_field_attrs_violation(op, nullptr),
                          OpFieldAttrViolation::BelowMin,
                          "the rmsnorm batch row declares the same epsilon rule") && ok;

    // The attribute that reports a violation is the one the message names.
    op.route = YUUKA_ROUTE_DEFAULT;
    fill_valid(op);
    op.f[0] = -1.0f;
    const OpFieldAttrDesc * which = nullptr;
    const OpFieldAttrViolation violation = yuuka::op_field_attrs_violation(op, &which);
    if (violation == OpFieldAttrViolation::None || which == nullptr ||
        which->name == nullptr || std::string(which->name) != "eps") {
        std::fprintf(stderr, "the reported attribute does not name eps\n");
        ok = false;
    }
    return ok;
}

// plan_cases pins the wiring: yuuka_plan_add applies the attributes after the
// validator ran, so a field the validator leaves unconstrained is rejected.
bool plan_cases(yuuka_plan * plan, yuuka_buffer * roomy) {
    bool ok = true;
    yuuka_op op{};
    op.code = YUUKA_OP_RMSNORM;
    op.route = YUUKA_ROUTE_DEFAULT;
    bind_declared_slots(op, roomy);
    op.n[0] = 16;
    op.f[0] = 1e-6f;
    ok = expect(yuuka_plan_add(plan, &op), YUUKA_OK, "rmsnorm with a positive epsilon") && ok;

    yuuka_op negative = op;
    negative.f[0] = -1.0f;
    ok = expect(yuuka_plan_add(plan, &negative), YUUKA_ERR_INVALID_ARGUMENT,
                "rmsnorm with a negative epsilon") && ok;
    return ok;
}

} // namespace

int main() {
    bool ok = checker_cases() && row_cases();
    if (!ok) {
        return 1;
    }
    yuuka_device * device = nullptr;
    if (yuuka_device_open(0, &device) != YUUKA_OK) {
        std::fprintf(stderr, "SKIP: no HIP device: %s\n", yuuka_last_error());
        return 77;
    }
    yuuka_buffer * roomy = nullptr;
    yuuka_plan * plan = nullptr;
    if (yuuka_buffer_alloc(device, 4096, &roomy) != YUUKA_OK ||
        yuuka_plan_create(device, &plan) != YUUKA_OK) {
        std::fprintf(stderr, "setup: %s\n", yuuka_last_error());
        return 1;
    }
    ok = plan_cases(plan, roomy);
    yuuka_plan_destroy(plan);
    yuuka_buffer_free(roomy);
    yuuka_device_close(device);
    return ok ? 0 : 1;
}
