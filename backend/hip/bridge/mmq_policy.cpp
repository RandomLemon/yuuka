// Measured-shape table for the int8 MMQ prefill route.
//
// The route shapes below were measured on gfx1151 (Radeon 8060S) with ROCm
// 10.1.0 / HIP 7.16.26385. docs/benchmarks.md holds the per-cell results and
// docs/kernels.md section 5.2 states the selection contract. A change here is a
// dispatch change and must carry a fresh measurement with the environment
// recorded; the kernel TU must not grow a shape branch.
#include "mmq_policy.h"

#include "yuuka_types.h"

#include <cstdlib>

namespace {

constexpr int64_t kStepK = 128;        // K values staged per step
constexpr int64_t kDirectTileI = 128;  // output channels of the direct layout
constexpr int64_t kDirectTileJ = 64;   // tokens of the direct layout

} // namespace

namespace yuuka {

// The vectorized direct path was measured for these model projections on
// gfx1151. All cells fill the channel tile; partial token tiles are masked.
bool mmq_measured_direct_shape(uint32_t dtype, int64_t n_in, int64_t n_out, int64_t rows) {
    if (rows < 64) {
        return false;
    }
    // Q8_0 exists only in the direct layout, which serves every shape that
    // fills a channel tile and a 128-value K step. Rows below the tile height
    // stay on the WMMA route, where the activation tile is amortized better.
    if (dtype == YUUKA_DTYPE_Q8_0) {
        return n_in % kStepK == 0 && n_out % kDirectTileI == 0;
    }
    // Qwen4 attention and GDN projections screened at 128, 347, 512, and
    // 1024 rows on gfx1151. All three K-quant types fill the channel tiles.
    if (rows <= 1024 &&
        (dtype == YUUKA_DTYPE_Q4_K || dtype == YUUKA_DTYPE_Q5_K || dtype == YUUKA_DTYPE_Q6_K) &&
        ((n_in == 2560 && (n_out == 6144 || n_out == 10240 || n_out == 12288)) ||
         (n_in == 6144 && n_out == 2560))) {
        return true;
    }
    if (dtype == YUUKA_DTYPE_Q4_K) {
        if (n_in == 2560) {
            return n_out == 1024 || n_out == 4096 || n_out == 8192 || n_out == 9216;
        }
        return n_out == 2560 && (n_in == 4096 || n_in == 9216);
    }
    if (dtype == YUUKA_DTYPE_Q6_K) {
        return (n_in == 9216 && n_out == 2560) || (n_in == 2560 && n_out == 1024);
    }
    if (dtype == YUUKA_DTYPE_Q5_K) {
        // The qwen35moe prompt GEMMs, screened at the release chunk size:
        // Q/QKV and the recurrent gate, K/V plus the shared expert gate/up,
        // and the attention output. Other row counts keep the generic tile.
        if (rows == 512) {
            if (n_in == 2048 && (n_out == 8192 || n_out == 4096 || n_out == 512)) {
                return true;
            }
            if (n_in == 4096 && n_out == 2048) {
                return true;
            }
        }
        return (n_in == 2560 && n_out == 8192) || (n_in == 4096 && n_out == 2560);
    }
    // Dense Qwen4 FFN projections screened at the release chunk sizes. IQ4_NL
    // stages one 32-value group per thread and IQ4_XS one 256-value group.
    if (dtype == YUUKA_DTYPE_IQ4_NL) {
        return n_in == 640 && n_out == 2560;
    }
    if (dtype == YUUKA_DTYPE_IQ4_XS) {
        return n_in == 2560 &&
               (n_out == 640 || n_out == 6144 || n_out == 10240 || n_out == 12288);
    }
    return false;
}

// direct_q8_tile_j selects the token tile of a direct Q8_0 GEMM. The measured
// 8192->256 cell (the hyper-connection down projection) is 1.47x faster with
// the 32-token tile at 512 rows; every other measured direct cell keeps the
// 64-token tile. YUUKA_MMQ_DIRECT_J overrides the choice for A/B runs.
int mmq_direct_q8_tile_j(int64_t n_in, int64_t n_out) {
    static const int override = [] {
        const char * value = std::getenv("YUUKA_MMQ_DIRECT_J");
        if (value == nullptr) {
            return 0;
        }
        const int tile_j = std::atoi(value);
        return tile_j == 32 || tile_j == 64 ? tile_j : 0;
    }();
    if (override != 0) {
        return override;
    }
    if (n_in >= 8192 && n_out <= 256) {
        return 32;
    }
    return static_cast<int>(kDirectTileJ);
}

bool mmq_direct_serves(uint32_t dtype, uint64_t n_in, uint64_t n_out, uint64_t batch) {
    if (dtype != YUUKA_DTYPE_Q8_0) {
        return true;
    }
    return n_in % kStepK == 0 && mmq_measured_direct_shape(
        dtype, static_cast<int64_t>(n_in), static_cast<int64_t>(n_out),
        static_cast<int64_t>(batch));
}

} // namespace yuuka
