// Pins the base-opcode route contract after ABI 51 retired the variant opcodes:
// unknown or cross-family routes fail at plan-add and the reserved word must be
// zero. Base+route execution is exercised directly across the gemv, paged,
// prefill attention/recurrent, LM head, and MoE native suites.
#include "operator_fixture.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace {

using yuuka_test::Fixture;
using yuuka_test::check;

yuuka_op op_of(uint32_t code, uint32_t route = 0) {
    yuuka_op op{};
    op.code = code;
    op.route = route;
    return op;
}

void set_bufs(yuuka_op & op, std::initializer_list<yuuka_buffer *> bufs) {
    int slot = 0;
    for (yuuka_buffer * buf : bufs) {
        op.buf[slot++] = buf;
    }
}

void test_rejections(Fixture & f) {
    struct route_probe {
        const char * name;
        uint32_t code;
        uint32_t route;
    };
    const route_probe probes[] = {
        {"GEMV", YUUKA_OP_GEMV, 0xFFFFFFFFu},
        {"GEMV cross-family", YUUKA_OP_GEMV, 2u},
        {"RMSNORM", YUUKA_OP_RMSNORM, 0xFFFFFFFFu},
        {"RMSNORM_HEADS", YUUKA_OP_RMSNORM_HEADS, 0xFFFFFFFFu},
        {"ROPE", YUUKA_OP_ROPE, 0xFFFFFFFFu},
        {"EMBEDDING", YUUKA_OP_EMBEDDING, 0xFFFFFFFFu},
        {"KV_WRITE", YUUKA_OP_KV_WRITE, 0xFFFFFFFFu},
        {"ATTENTION", YUUKA_OP_ATTENTION, 0xFFFFFFFFu},
        {"ATTENTION_PREFILL", YUUKA_OP_ATTENTION_PREFILL, 0xFFFFFFFFu},
        {"MOE_ROUTE", YUUKA_OP_MOE_ROUTE, 0xFFFFFFFFu},
    };
    for (const route_probe & probe : probes) {
        yuuka_plan * plan = f.plan();
        yuuka_op op = op_of(probe.code, probe.route);
        if (yuuka_plan_add(plan, &op) != YUUKA_ERR_UNSUPPORTED) {
            throw std::runtime_error(std::string(probe.name) + " accepted an unknown route");
        }
        const char * message = yuuka_last_error();
        if (message == nullptr || std::strstr(message, "route") == nullptr) {
            throw std::runtime_error(std::string(probe.name) +
                                     " rejected the route without naming it");
        }
        std::printf("%s unknown route: rejected\n", probe.name);
    }

    yuuka_buffer * buf = f.alloc(256);
    yuuka_op op = op_of(YUUKA_OP_RMSNORM);
    set_bufs(op, {buf, buf, buf});
    op.n[0] = 8;
    op.f[0] = 1e-6f;
    yuuka_plan * plan = f.plan();
    check(yuuka_plan_add(plan, &op), "RMSNORM with a zero reserved word");
    op.reserved = 1;
    if (yuuka_plan_add(plan, &op) != YUUKA_ERR_INVALID_ARGUMENT) {
        throw std::runtime_error("plan-add accepted a nonzero reserved word");
    }
    std::printf("nonzero reserved word: rejected\n");
}

} // namespace

int main() {
    yuuka_device * device = nullptr;
    if (yuuka_device_open(0, &device) != YUUKA_OK) {
        std::fprintf(stderr, "SKIP: no HIP device: %s\n", yuuka_last_error());
        return 77;
    }
    try {
        Fixture fixture(device);
        fixture.init();
        test_rejections(fixture);
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    std::printf("route admission contract: pass\n");
    return 0;
}
