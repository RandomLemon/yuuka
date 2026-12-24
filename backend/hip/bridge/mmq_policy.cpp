// Measured-shape table for the int8 MMQ prefill route.
//
// The route cells below were measured on gfx1151 (Radeon 8060S) with ROCm
// 10.1.0 / HIP 7.16.26385. docs/benchmarks.md holds the per-cell results and
// docs/kernels.md section 5.2 states the selection contract. A change here is a
// dispatch change and must carry a fresh measurement with the environment
// recorded; the kernel TU keeps only the generic tile selection. Every shape
// outside the measured cells falls back to the portable generic tile.
#include "mmq_policy.h"

#include "yuuka_types.h"

#include <cstdlib>

namespace {

constexpr int64_t kStepK = 128;        // K values staged per step
constexpr int64_t kDirectTileI = 128;  // output channels of the direct layout
constexpr int64_t kDirectTileJ = 64;   // tokens of the direct layout

// One measured (device, op class, dtype, shape, rows) cell. Zero max_rows is
// unbounded. The direct Q8_0 layout is a portable shape rule rather than a
// measured cell, so it stays in the fallback selector below.
struct MmqDirectCell {
    uint32_t dtype;
    int64_t n_in;
    int64_t n_out;
    int64_t min_rows;
    int64_t max_rows;
};

constexpr MmqDirectCell kDirectCells[] = {
    // Qwen4 attention and GDN projections at 64..1024 rows. All three K-quant
    // types fill the channel tiles.
    {YUUKA_DTYPE_Q4_K, 2560, 6144, 64, 1024},
    {YUUKA_DTYPE_Q4_K, 2560, 10240, 64, 1024},
    {YUUKA_DTYPE_Q4_K, 2560, 12288, 64, 1024},
    {YUUKA_DTYPE_Q4_K, 6144, 2560, 64, 1024},
    {YUUKA_DTYPE_Q5_K, 2560, 6144, 64, 1024},
    {YUUKA_DTYPE_Q5_K, 2560, 10240, 64, 1024},
    {YUUKA_DTYPE_Q5_K, 2560, 12288, 64, 1024},
    {YUUKA_DTYPE_Q5_K, 6144, 2560, 64, 1024},
    {YUUKA_DTYPE_Q6_K, 2560, 6144, 64, 1024},
    {YUUKA_DTYPE_Q6_K, 2560, 10240, 64, 1024},
    {YUUKA_DTYPE_Q6_K, 2560, 12288, 64, 1024},
    {YUUKA_DTYPE_Q6_K, 6144, 2560, 64, 1024},
    // Q4_K measured Qwen4 projections.
    {YUUKA_DTYPE_Q4_K, 2560, 1024, 64, 0},
    {YUUKA_DTYPE_Q4_K, 2560, 4096, 64, 0},
    {YUUKA_DTYPE_Q4_K, 2560, 8192, 64, 0},
    {YUUKA_DTYPE_Q4_K, 2560, 9216, 64, 0},
    {YUUKA_DTYPE_Q4_K, 4096, 2560, 64, 0},
    {YUUKA_DTYPE_Q4_K, 9216, 2560, 64, 0},
    // Q6_K measured Qwen4 projections.
    {YUUKA_DTYPE_Q6_K, 9216, 2560, 64, 0},
    {YUUKA_DTYPE_Q6_K, 2560, 1024, 64, 0},
    // Q5_K prompt GEMMs at the release chunk size.
    {YUUKA_DTYPE_Q5_K, 2048, 8192, 512, 512},
    {YUUKA_DTYPE_Q5_K, 2048, 4096, 512, 512},
    {YUUKA_DTYPE_Q5_K, 2048, 512, 512, 512},
    {YUUKA_DTYPE_Q5_K, 4096, 2048, 512, 512},
    {YUUKA_DTYPE_Q5_K, 2560, 8192, 64, 0},
    {YUUKA_DTYPE_Q5_K, 4096, 2560, 64, 0},
    // Dense Qwen4 FFN projections.
    {YUUKA_DTYPE_IQ4_NL, 640, 2560, 64, 0},
    {YUUKA_DTYPE_IQ4_XS, 2560, 640, 64, 0},
    {YUUKA_DTYPE_IQ4_XS, 2560, 6144, 64, 0},
    {YUUKA_DTYPE_IQ4_XS, 2560, 10240, 64, 0},
    {YUUKA_DTYPE_IQ4_XS, 2560, 12288, 64, 0},
};

} // namespace

namespace yuuka {

// The vectorized direct path is delegated to the measured cells above or, for
// Q8_0, the portable direct layout. Every other shape keeps the generic tile.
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
    for (const MmqDirectCell & cell : kDirectCells) {
        if (cell.dtype != dtype || cell.n_in != n_in || cell.n_out != n_out) {
            continue;
        }
        if (rows < cell.min_rows || (cell.max_rows != 0 && rows > cell.max_rows)) {
            continue;
        }
        return true;
    }
    return false;
}

// mmq_direct_q8_tile_j selects the token tile of a direct Q8_0 GEMM. The measured
// 8192->256 cell (the hyper-connection down projection) is 1.47x faster with
// the 32-token tile at 512 rows; every other measured direct cell keeps the
// 64-token tile. The override comes from the plan op field (validated at
// yuuka_plan_add); environment variables are never read here.
int mmq_direct_q8_tile_j(int64_t n_in, int64_t n_out, uint32_t override_j) {
    if (override_j == 32 || override_j == 64) {
        return static_cast<int>(override_j);
    }
    if (n_in >= 8192 && n_out <= 256) {
        return 32;
    }
    return static_cast<int>(kDirectTileJ);
}

bool mmq_direct_swizzle(uint32_t dtype, int64_t n_in, int64_t n_out, int64_t rows,
                        uint32_t override_mode) {
    if (override_mode == 1) {
        return true;
    }
    if (override_mode == 2) {
        return false;
    }
    if (dtype == YUUKA_DTYPE_Q4_K || dtype == YUUKA_DTYPE_Q5_K) {
        // Measured wide direct Q4_K/Q5_K cells: N >= 8192 aligned to the
        // 8x128 = 1024 channel group and rows <= 4096.
        return n_out >= 8192 && n_out % 1024 == 0 && rows <= 4096;
    }
    if (dtype == YUUKA_DTYPE_Q6_K) {
        return n_in == 2560 && (n_out == 10240 || n_out == 12288);
    }
    return false;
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
