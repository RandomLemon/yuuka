// Per-field encoding attribute rules.
//
// ops.def declares the attributes of a row's fields, gen_opinfo.py emits them
// into op_schema_gen.h, and this header applies them. The rules are inline so
// the plan validator and the native tests share one definition without the
// library exporting an internal symbol: the validator maps a violation to a
// status and a message, and the tests can exercise every rule on a synthetic
// descriptor.
#ifndef YUUKA_OP_FIELD_ATTRS_H
#define YUUKA_OP_FIELD_ATTRS_H

#include "op_schema_gen.h"
#include "yuuka_hip.h"
#include "yuuka_types.h"

#include <cmath>
#include <cstdint>

namespace yuuka {

// OpFieldAttrViolation names the declared rule an operation breaks.
enum class OpFieldAttrViolation {
    None,
    // A required field carries the value that means it is not set.
    RequiredSentinel,
    // A bounded f[] field holds a NaN or an infinity.
    NotFinite,
    BelowMin,
    AboveMax,
};

// op_field_attr_u_value reads an n[] or u[] field.
inline uint64_t op_field_attr_u_value(const yuuka_op & op, const OpFieldAttrDesc & attr) {
    return attr.block == 0u ? op.n[attr.index] : op.u[attr.index];
}

// op_field_attr_f_value reads an f[] field.
inline float op_field_attr_f_value(const yuuka_op & op, const OpFieldAttrDesc & attr) {
    return op.f[attr.index];
}

// op_field_attr_violation reports which declared rule op breaks for one field.
// An unset sentinel is exempt from the bounds and is rejected only when the
// field is required.
inline OpFieldAttrViolation op_field_attr_violation(const yuuka_op & op,
                                                    const OpFieldAttrDesc & attr) {
    const bool has_min = (attr.flags & 1u) != 0u;
    const bool has_max = (attr.flags & 2u) != 0u;
    const bool has_sentinel = (attr.flags & 4u) != 0u;
    const bool required = (attr.flags & 8u) != 0u;
    if (attr.block == 2u) {
        const float value = op_field_attr_f_value(op, attr);
        if (has_sentinel && value == attr.sentinel_f) {
            return required ? OpFieldAttrViolation::RequiredSentinel
                            : OpFieldAttrViolation::None;
        }
        if ((has_min || has_max) && !std::isfinite(value)) {
            return OpFieldAttrViolation::NotFinite;
        }
        if (has_min && value < attr.min_f) {
            return OpFieldAttrViolation::BelowMin;
        }
        if (has_max && value > attr.max_f) {
            return OpFieldAttrViolation::AboveMax;
        }
        return OpFieldAttrViolation::None;
    }
    const uint64_t value = op_field_attr_u_value(op, attr);
    if (has_sentinel && value == attr.sentinel_u) {
        return required ? OpFieldAttrViolation::RequiredSentinel
                        : OpFieldAttrViolation::None;
    }
    if (has_min && value < attr.min_u) {
        return OpFieldAttrViolation::BelowMin;
    }
    if (has_max && value > attr.max_u) {
        return OpFieldAttrViolation::AboveMax;
    }
    return OpFieldAttrViolation::None;
}

// op_field_attr_row_applies reports whether attr serves (code, route). A route
// with its own field row replaces the base row, exactly as it replaces the
// base fields, so it never inherits the base attributes.
inline bool op_field_attr_row_applies(uint32_t code, uint32_t route,
                                      const OpFieldAttrDesc & attr) {
    const uint32_t row_route = op_field_row_declared(code, route) ? route : 0u;
    return attr.code == code && attr.route == row_route;
}

// op_field_attr_row returns the index row whose attributes serve (code, route):
// the row itself when it declares its own field schema, the base row otherwise,
// and nullptr for an unknown pair.
inline const OpRowIndex * op_field_attr_row(uint32_t code, uint32_t route) {
    const OpRowIndex * row = op_row_find(code, route);
    if (row == nullptr) {
        return nullptr;
    }
    if (row->fields < 0) {
        const OpRowIndex * base = op_row_find(code, 0u);
        return base != nullptr ? base : row;
    }
    return row;
}

// op_field_attrs_violation reports the first declared rule the operation
// breaks, with the attribute that declares it. Only the row's own attributes
// are read, so the cost does not grow with the size of the schema.
inline OpFieldAttrViolation op_field_attrs_violation(const yuuka_op & op,
                                                     const OpFieldAttrDesc ** which) {
    const OpRowIndex * row = op_field_attr_row(op.code, op.route);
    if (row == nullptr) {
        return OpFieldAttrViolation::None;
    }
    for (int32_t i = 0; i < row->attr_count; ++i) {
        const OpFieldAttrDesc & attr = kOpFieldAttrs[row->attr_begin + i];
        const OpFieldAttrViolation violation = op_field_attr_violation(op, attr);
        if (violation != OpFieldAttrViolation::None) {
            if (which != nullptr) {
                *which = &attr;
            }
            return violation;
        }
    }
    return OpFieldAttrViolation::None;
}

} // namespace yuuka

#endif // YUUKA_OP_FIELD_ATTRS_H
