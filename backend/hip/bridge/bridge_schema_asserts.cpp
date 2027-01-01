#include "bridge_internal.h"

#include "op_schema_gen.h"

#include <cstddef>
#include <cstdint>

// 64-bit public ABI layout assertions (lp64 Linux x86_64 / AArch64).
static_assert(sizeof(void *) == 8, "yuuka ABI layout assertions require 64-bit pointers");
static_assert(sizeof(yuuka_op) == 352 &&
                  offsetof(yuuka_op, code) == 0 && offsetof(yuuka_op, flags) == 4 &&
                  offsetof(yuuka_op, route) == 8 && offsetof(yuuka_op, reserved) == 12 &&
                  offsetof(yuuka_op, buf) == 16 && offsetof(yuuka_op, off) == 144 &&
                  offsetof(yuuka_op, n) == 272 && offsetof(yuuka_op, u) == 320 &&
                  offsetof(yuuka_op, f) == 336,
              "yuuka_op 64-bit layout mismatch");
static_assert(sizeof(yuuka_device_info) == 416 &&
                  offsetof(yuuka_device_info, name) == 0 &&
                  offsetof(yuuka_device_info, gcn_arch) == 256 &&
                  offsetof(yuuka_device_info, hip_version) == 320 &&
                  offsetof(yuuka_device_info, total_memory) == 384 &&
                  offsetof(yuuka_device_info, compute_units) == 392 &&
                  offsetof(yuuka_device_info, packed_hc_down_bf16) == 412,
              "yuuka_device_info 64-bit layout mismatch");

// kOpDesc is generated from ops.def (the single source shared with Go
// backend/hip/opinfo/opinfo_gen.go via scripts/gen_opinfo.py). Retired holes expand to
// YUUKA_OP_HOLE rows with null validate/dispatch and are never renumbered.
constexpr OpDesc kOpDesc[YUUKA_OP_GEMM_SWIGLU_Q8_TILED + 1] = {
#define YUUKA_OP_HOLE(NUM) {uint32_t(NUM), "hole", nullptr, nullptr, CapturePolicy::Replay},
#define YUUKA_OP_DESC(NUM, C_ENUM, GO_NAME, BASE_NAME, VALIDATE, DISPATCH, CAPTURE, ...) \
    {uint32_t(NUM), BASE_NAME, VALIDATE, DISPATCH, CapturePolicy::CAPTURE},
#define YUUKA_ROUTE_CONST(C_ENUM, GO_NAME)
#define YUUKA_ROUTE_OP(...)
#define YUUKA_OP_FIELDS(...)
#define YUUKA_ROUTE_FIELDS(...)
#define YUUKA_OP_FLAGS(...)
#define YUUKA_ROUTE_FLAGS(...)
#define YUUKA_OP_SLOTS(...)
#define YUUKA_ROUTE_SLOTS(...)
#define YUUKA_OP_FIELD_ATTRS(...)
#define YUUKA_ROUTE_FIELD_ATTRS(...)
#include "ops.def"
#undef YUUKA_OP_HOLE
#undef YUUKA_OP_DESC
#undef YUUKA_ROUTE_CONST
#undef YUUKA_ROUTE_OP
#undef YUUKA_OP_FIELDS
#undef YUUKA_ROUTE_FIELDS
#undef YUUKA_OP_FLAGS
#undef YUUKA_ROUTE_FLAGS
#undef YUUKA_OP_SLOTS
#undef YUUKA_ROUTE_SLOTS
};

constexpr bool op_desc_index_and_pointer_checks() {
    constexpr size_t count = sizeof(kOpDesc) / sizeof(kOpDesc[0]);
    if (count != YUUKA_OP_GEMM_SWIGLU_Q8_TILED + 1) {
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        if (kOpDesc[i].code != uint32_t(i)) {
            return false;
        }
        if ((kOpDesc[i].validate == nullptr) != (kOpDesc[i].dispatch == nullptr)) {
            return false;
        }
    }
    return kOpDesc[0].validate == nullptr;
}
static_assert(op_desc_index_and_pointer_checks(),
              "kOpDesc entries must match ops.def slot indices and carry paired validate/dispatch");

// op_field_schema_checks verifies the generated field-schema descriptors that
// scripts/gen_opinfo.py emits from ops.def. Every active opcode has exactly one
// base schema, retired holes have none, route overrides are unique, and every
// count fits the yuuka_op n[]/u[]/f[] storage.
constexpr uint8_t schema_field_count(const char * spec) {
    if (spec == nullptr || *spec == '\0') {
        return 0;
    }
    uint8_t count = 1;
    for (const char * p = spec; *p != '\0'; ++p) {
        if (*p == ';') {
            ++count;
        }
    }
    return count;
}

constexpr bool op_field_schema_checks() {
    uint8_t base_seen[YUUKA_OP_GEMM_SWIGLU_Q8_TILED + 1] = {};
    for (size_t i = 0; i < yuuka::kOpFieldSchemaCount; ++i) {
        const yuuka::OpFieldSchemaDesc & schema = yuuka::kOpFieldSchemas[i];
        if (schema.code == 0 || schema.code > YUUKA_OP_GEMM_SWIGLU_Q8_TILED) {
            return false;
        }
        if (schema.n_count > 6 || schema.u_count > 4 || schema.f_count > 4) {
            return false;
        }
        if (schema.n_count != schema_field_count(schema.n_spec) ||
            schema.u_count != schema_field_count(schema.u_spec) ||
            schema.f_count != schema_field_count(schema.f_spec)) {
            return false;
        }
        if (schema.route == 0) {
            if (base_seen[schema.code] != 0) {
                return false;
            }
            base_seen[schema.code] = 1;
            continue;
        }
        for (size_t j = 0; j < i; ++j) {
            const yuuka::OpFieldSchemaDesc & prev = yuuka::kOpFieldSchemas[j];
            if (prev.code == schema.code && prev.route == schema.route) {
                return false;
            }
        }
    }
    for (uint32_t code = 0; code <= YUUKA_OP_GEMM_SWIGLU_Q8_TILED; ++code) {
        const bool active = kOpDesc[code].validate != nullptr;
        if (active != (base_seen[code] == 1)) {
            return false;
        }
    }
    return true;
}
static_assert(op_field_schema_checks(),
              "generated op field schemas must cover ops.def active rows and fit yuuka_op slots");

// op_flag_mask_checks verifies the generated flag declarations: every active
// opcode has exactly one base mask, and no retired hole has one.
constexpr bool op_flag_mask_checks() {
    for (uint32_t code = 1; code <= YUUKA_OP_GEMM_SWIGLU_Q8_TILED; ++code) {
        const bool active = kOpDesc[code].validate != nullptr;
        size_t base_rows = 0;
        for (size_t i = 0; i < yuuka::kOpFlagMaskCount; ++i) {
            if (yuuka::kOpFlagMasks[i].code == code && yuuka::kOpFlagMasks[i].route == 0u) {
                ++base_rows;
            }
        }
        if (active != (base_rows == 1)) {
            return false;
        }
    }
    return true;
}
static_assert(op_flag_mask_checks(),
              "generated op flag masks must cover ops.def active rows exactly once");

// op_slot_access_checks verifies the generated slot declarations: every row
// keeps read-only and written slots disjoint and inside yuuka_op storage, and
// every active opcode has exactly one base row.
constexpr bool op_slot_access_checks() {
    for (size_t i = 0; i < yuuka::kOpSlotAccessCount; ++i) {
        const yuuka::OpSlotAccessDesc & row = yuuka::kOpSlotAccess[i];
        if ((row.ro_mask & row.rw_mask) != 0u) {
            return false;
        }
        if (((row.ro_mask | row.rw_mask) >> YUUKA_OP_BUF_SLOTS) != 0u) {
            return false;
        }
    }
    for (uint32_t code = 1; code <= YUUKA_OP_GEMM_SWIGLU_Q8_TILED; ++code) {
        const bool active = kOpDesc[code].validate != nullptr;
        size_t base_rows = 0;
        for (size_t i = 0; i < yuuka::kOpSlotAccessCount; ++i) {
            if (yuuka::kOpSlotAccess[i].code == code && yuuka::kOpSlotAccess[i].route == 0u) {
                ++base_rows;
            }
        }
        if (active != (base_rows == 1)) {
            return false;
        }
    }
    return true;
}
static_assert(op_slot_access_checks(),
              "generated op slot declarations must cover ops.def active rows exactly once");

// op_desc returns the descriptor row for an active op code.
const OpDesc & op_desc(uint32_t code) noexcept {
    return kOpDesc[code];
}
