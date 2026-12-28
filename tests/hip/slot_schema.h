// Declared-slot helpers for plan fixtures.
//
// A plan operation may only bind the buffer slots ops.def declares for its
// (opcode, route) pair, and yuuka_plan_add rejects any other binding. Fixtures
// that used to fill every slot now bind exactly the declared ones, so a fixture
// cannot hide a slot the schema does not have.
#ifndef YUUKA_TEST_SLOT_SCHEMA_H
#define YUUKA_TEST_SLOT_SCHEMA_H

#include "op_schema_gen.h"
#include "yuuka_hip.h"

// declared_slot_mask returns the slots ops.def declares for (code, route).
inline uint32_t declared_slot_mask(uint32_t code, uint32_t route) {
    const yuuka::OpSlotAccess access = yuuka::op_slot_access(code, route);
    return access.ro | access.rw;
}

// declared_slot reports whether ops.def declares one slot for (code, route).
inline bool declared_slot(uint32_t code, uint32_t route, int slot) {
    return ((declared_slot_mask(code, route) >> slot) & 1u) != 0u;
}

// bind_declared_slots fills every declared slot with buffer and leaves the rest
// null.
inline void bind_declared_slots(yuuka_op & op, yuuka_buffer * buffer) {
    const uint32_t mask = declared_slot_mask(op.code, op.route);
    for (int i = 0; i < YUUKA_OP_BUF_SLOTS; ++i) {
        op.buf[i] = ((mask >> i) & 1u) ? buffer : nullptr;
    }
}

#endif // YUUKA_TEST_SLOT_SCHEMA_H
