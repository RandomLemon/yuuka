// Measured-shape policy for the int8 MMQ prefill route.
//
// The table in mmq_policy.cpp was measured on gfx1151 (Radeon 8060S) with
// ROCm 10.1.0 / HIP 7.16.26385. The per-cell attribution lives in
// docs/benchmarks.md and the route contract in docs/kernels.md; a change to the
// table is a dispatch change and must carry fresh measurements with the
// environment recorded (AGENTS.md 11.2). Keeping it in a host translation unit
// keeps model-specific shape branches out of the kernel sources (AGENTS.md
// 10.2). The kernel TU keeps only the generic tile selection.
#ifndef YUUKA_MMQ_POLICY_H
#define YUUKA_MMQ_POLICY_H

#include <stdint.h>

namespace yuuka {

// mmq_measured_direct_shape reports whether the measured direct int8 tile
// serves a prefill GEMM shape. It is the admission rule for the direct route;
// every other shape keeps the generic MMQ tile or another route entirely.
bool mmq_measured_direct_shape(uint32_t dtype, int64_t n_in, int64_t n_out, int64_t rows);

// mmq_direct_q8_tile_j selects the token tile of a direct Q8_0 GEMM. The
// measured 8192->256 cell (the hyper-connection down projection) is faster with
// the 32-token tile at 512 rows; every other measured cell keeps 64.
int mmq_direct_q8_tile_j(int64_t n_in, int64_t n_out);

// mmq_direct_serves reports whether the int8 MMQ route serves one weight dtype
// and shape. Every dtype except Q8_0 has a generic tile; Q8_0 is limited to the
// measured direct layout, so the bridge must reject the shapes this rejects.
bool mmq_direct_serves(uint32_t dtype, uint64_t n_in, uint64_t n_out, uint64_t batch);

} // namespace yuuka

#endif // YUUKA_MMQ_POLICY_H
