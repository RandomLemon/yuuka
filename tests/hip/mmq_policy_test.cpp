// Host-only tests for MMQ host dispatch policy tables and explicit overrides.
// No environment variable may influence these functions.
#include "mmq_policy.h"

#include <cstdio>

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__, #cond); \
            return 1;                                                          \
        }                                                                      \
    } while (0)

int main() {
    using yuuka::mmq_direct_q8_tile_j;
    using yuuka::mmq_direct_swizzle;

    // Direct Q8_0 tile J measured table and explicit overrides.
    CHECK(mmq_direct_q8_tile_j(8192, 256, 0) == 32);
    CHECK(mmq_direct_q8_tile_j(8192, 512, 0) == 64);
    CHECK(mmq_direct_q8_tile_j(4096, 256, 0) == 64);
    CHECK(mmq_direct_q8_tile_j(8192, 512, 32) == 32);
    CHECK(mmq_direct_q8_tile_j(8192, 256, 64) == 64);

    // Swizzle measured table boundaries.
    CHECK(mmq_direct_swizzle(YUUKA_DTYPE_Q4_K, 2048, 8192, 512, 0));
    CHECK(mmq_direct_swizzle(YUUKA_DTYPE_Q5_K, 2048, 8192, 4096, 0));
    CHECK(!mmq_direct_swizzle(YUUKA_DTYPE_Q4_K, 2048, 8192, 4097, 0));
    CHECK(!mmq_direct_swizzle(YUUKA_DTYPE_Q4_K, 2048, 8192 - 128, 512, 0));
    CHECK(!mmq_direct_swizzle(YUUKA_DTYPE_Q4_K, 2048, 9000, 512, 0));
    CHECK(!mmq_direct_swizzle(YUUKA_DTYPE_Q6_K, 2048, 8192, 512, 0));
    CHECK(mmq_direct_swizzle(YUUKA_DTYPE_Q6_K, 2560, 10240, 512, 0));
    CHECK(mmq_direct_swizzle(YUUKA_DTYPE_Q6_K, 2560, 12288, 512, 0));
    CHECK(!mmq_direct_swizzle(YUUKA_DTYPE_Q6_K, 2560, 8192, 512, 0));

    // Overrides win over table in both directions.
    CHECK(mmq_direct_swizzle(YUUKA_DTYPE_Q4_K, 2048, 4096, 512, 1));
    CHECK(!mmq_direct_swizzle(YUUKA_DTYPE_Q6_K, 2560, 10240, 512, 2));
    CHECK(mmq_direct_swizzle(YUUKA_DTYPE_Q4_K, 2048, 8192, 512, 99) == mmq_direct_swizzle(YUUKA_DTYPE_Q4_K, 2048, 8192, 512, 0));

    std::printf("mmq policy table and override tests: pass\n");
    return 0;
}
