# Qwen4exp prefill Q8-activation route plan

Status: **P0 complete; no package implemented.** Sections 1 to 9 are the plan as
proposed. Sections 10 to 13 are measurements taken on 2026-12-26 that test the
plan's premises, and they invalidate the premise of section 3 and the targets of
section 5. No route in this document is implemented, and no code change from it
is in the tree. It does not change runtime behavior by itself. The current
route, fusion, and numerical contracts are owned by
[kernels.md](../kernels.md); the measured baseline and protocol are owned by the
[GSQ-RCO benchmark](../benchmarks/qwen4_35b_a3b_gsq_rco_iq3_xxs.md); the
optimization program this plan extends is
[qwen4exp-prefill-performance.md](qwen4exp-prefill-performance.md).

Read sections 10 to 13 before acting on sections 1 to 9. Section 0 below states
the current disposition.

Number legend used throughout:

- **measured** — recorded in a model report under the protocol in
  [testing.md](../testing.md) §6; every such figure links to its owning report
  and commit.
- **derived** — computed here from kernel template constants, dtype block
  sizes, and the measured device ceilings. Derived figures are arithmetic, not
  observations, and carry no performance claim.

## 0. Current status and disposition

Four optimization candidates were investigated on 2026-12-26. **None produced a
detectable gain, and none is in the tree.**

| Candidate | Bucket | Outcome | Where |
| --- | --- | --- | --- |
| Q8 activation / int8 route for the wide dense, gate/up, and down classes | dense 271.9 ms, gate/up 120.3 ms, down 65.4 ms | Premise invalid: the activation traffic is cache-served and DRAM is at 16 % of its ceiling | §10.2, §10.3 |
| Vectorized IQ4 span decode in the wide dense route | dense | Compiler already hoisted it; -9 % instructions, no throughput change; reverted | §11 |
| Reducing the dense instruction count | dense | A 9 % reduction is inside the noise band; sensitivity is about 0.2 % duration per 1 % instructions | §11.3 |
| `float4` LDS reads in the gated delta-net row-split kernel | `recurrent_chunk` 68.9 ms | Compiler already emits 48 `ds_load_b128`; only 12 scalar loads remain | §13 |
| Deeper A-operand prefetch in the wide dense route | dense | Every cell 8–29 % slower; occupancy loss beats the latency overlap | §14 |
| Trading tile size for occupancy (128-channel tile, 10 waves/SIMD) | dense | Every cell 1–30 % slower; operand reuse beats the extra waves | §15 |
| Removing the 27.8 % operand lane-order fixup | dense | Not source-addressable: five operand constructions give identical code | §16 |

Measured resource utilization of the wide dense cell (Q4_K, 2048 to 8192,
2048 rows, prefetch, 512 threads):

| Resource | Utilization |
| --- | ---: |
| Matrix unit | **56 %** of the 55.06 TFLOPS calibrated ceiling |
| Issue slots | 25 % |
| DRAM read bandwidth | 16 % of 241.78 GB/s |
| LDS read bandwidth | 1.4 % of 6,588 GB/s, zero bank conflicts |
| Stalled wave-cycles | **47 %**, of which 72 % wait on VALU instructions |
| Registers | 192 VGPR, which is exactly the 8 waves/SIMD boundary |

**The wide dense route is at a measured local optimum for its tile and register
budget.** The matrix unit is the busiest resource at 56 %, the limiter is
latency rather than any throughput resource, and the two ways to hide more
latency are both closed by the register budget: 192 VGPR is exactly the
8 waves/SIMD boundary, so any addition drops to 7 waves/SIMD, and 8 accumulator
chains per wave already use 64 VGPR, so a 16-chain tile would need 128.

The three levers that remain, and what each costs:

1. **Change occupancy.** Requires a tile variant with a different VGPR and LDS
   footprint, that is a tile redesign with a fresh measurement cycle and a
   tile-invariance oracle. No single-parameter variant is left to try: the
   256x256 StepK32, 1024-thread, and forced `__launch_bounds__(512)` forms were
   all measured slower.
2. **Cut instructions by 30 % or more.** The only component large enough is the
   27.8 % WMMA operand lane-order fixup in §12. It is inserted by the compiler,
   so removing it means changing the LDS tile layout; a wrong layout corrupts
   results silently instead of failing.
3. **Shorten LDS operand latency.** Deeper operand prefetch is the one cheap test
   left, but it crosses the 192 VGPR boundary.

**The wide dense route is a measured local optimum along both the occupancy and
the tile-size axis.**

- §14 moves occupancy **down**: prefetching the A operand one token fragment
  earlier costs eight VGPR, drops the kernel from 8 to 7 waves per SIMD, and
  makes every measured cell 8 % to 29 % slower.
- §15 moves occupancy **up**: the 128-channel tile keeps 32,768 B of LDS and
  136 VGPR for 10 waves per SIMD, and is 1 % to 30 % slower on every measured
  cell.

Neither direction pays. Occupancy is not a lever by itself; the 256-channel by
128-token tile with 8 waves per SIMD is the measured optimum, and the operand
reuse of that tile is worth more than the waves a smaller tile would add.

Disposition: **no further speculative change should be submitted.** Five
candidates have now been measured or checked and none produced a gain. The next
step needs a decision on which of the three levers above to fund, not another
attempt at the ones already closed.

## 1. Objective and scope

Objective: raise the arithmetic intensity of the three largest `qwen4exp`
prefill GEMM classes by replacing their **F16 activation operand with a Q8
activation operand**, moving them from the F16 WMMA route to the int8 WMMA
route.

The three classes are the wide F16 dense projections, the routed-expert gate/up
projection, and the routed-expert down projection. In all three, the activation
operand is 48–69 % of the bytes a workgroup requests per K step (derived, §3),
so halving its width raises the bytes-per-FLOP ratio in the same direction the
device balance point requires.

Scope:

- In scope: a wide W8A8 tile for the five wide dense shapes, a tiled-Q8 gather
  for the routed-expert gate/up kernel, a tiled-Q8 activation for the
  routed-expert down kernel, and the planner route that selects them.
- In scope: the two prerequisite measurements in P0, which decide whether P2
  and P3 are worth landing at all.
- Out of scope: the Q8 prefill weight re-encode copy. This plan decodes packed
  weights to int8 digits inside the kernel and adds no resident weight copy.
- Out of scope: decode routes, KV formats, speculative decoding, serving
  concurrency, and every shape that P3 of the prefill plan already measured as
  slower with a W8A8 operand.
- Out of scope: changing a numerical tolerance or weakening a gate.

Non-goals: this plan does not claim the 3000 token/s target, does not replace
the tier-1 exact route, and does not modify any owning document's contract
until the corresponding code lands.

## 2. Measured baseline

All figures below are **measured** in
[qwen4_35b_a3b_gsq_rco_iq3_xxs.md](../benchmarks/qwen4_35b_a3b_gsq_rco_iq3_xxs.md)
at commit `ac9af32a0ad35473a1a7f8c15efb6f50f9b21b42` (2026-12-19), on the
`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` checkpoint with its auxiliary Q8_0 PLE shard,
gfx1151, F16 KV, greedy, single request, one warmup and three timed
repetitions. That report's environment table is the authority for the model
hashes, ROCm version, and power state.

Prompt 2048, chunk 2048, `yuuka bench` p50: `0.705 s` (`2905.03 token/s`).

Whole-submission attribution at 2048 rows, device event time (diagnostic, not a
release cell):

| Bucket | Event ms |
| --- | ---: |
| `dense_gemm` | 271.9075 |
| `moe_gate_up_f16` | 120.3264 |
| `moe_down_f16` | 65.3882 |
| `moe_reduce_hc_combine_q8` | 52.4108 |
| `hc_up_read_mix_q8` | 46.8961 |
| all other HC ops | 41.9080 |
| `recurrent_chunk` | 68.9234 |
| `qsa_attention` | 35.3088 |
| `qsa_select` | 0.5422 |
| `cast_f16` | 14.7702 |
| `prefill_q8_0_pair` | 8.3100 |
| Whole prefill event sum | 762.6294 |
| Whole prefill wall | 737.7751 |

Two properties of this baseline matter for the targets in §5.

1. The event sum exceeds the wall because it includes side-stream work that
   overlaps in wall time. Wall p50 is the performance metric; the event sum is
   a diagnostic.
2. **The benchmark cells use a chunk override.** `core.DefaultPrefillChunk` is
   512 (`engine/gpu/core/options.go`), the CLI default is
   `modelload.DefaultPrefillChunk` (`cmd/yuuka/main.go`), the server default is
   the same constant (`cmd/yuuka-server/main.go`), and
   `modelload.RecommendedPrefillChunk` returns its 1024 heuristic only for a
   `qwen35` geometry, so `qwen4exp` falls back to 512.
   `qwen4FastPrefillRowCap = 2048` (`engine/gpu/qwen4exp/qwen4_model.go`) is a
   ceiling on `SetPrefillChunk`, not the chunk. The 2048-row cells above
   therefore require an explicit override, which the report's reproduction
   commands supply. The owning report records the same default
   ([qwen4_35b_a3b.md](../benchmarks/qwen4_35b_a3b.md), Route section).

Measured device ceilings, re-measured with the calibrator recorded in
[qwen4_35b_a3b.md](../benchmarks/qwen4_35b_a3b.md):

| Calibration path | Rate |
| --- | ---: |
| F16 WMMA issue | 55.06 TFLOPS |
| int8 WMMA issue | 57.12 TOPS |
| VALU FP32 FMA | 23.87 TFLOPS |
| LDS read | 6,588 GB/s |
| DRAM read | 241.78 GB/s |

## 3. Why this route: derived traffic accounting

> **Premise invalidated by §10.2.** This section's arithmetic assumes no cache
> service. §10.2 measures an L2 hit rate of 74.5 % to 78.3 % and DRAM traffic at
> 16 % to 28 % of the read ceiling, so the DRAM-sustained caps derived here are
> not the binding limit for any measured cell. The accounting is kept because it
> is what the plan was built on and because it is still the correct way to
> compute a request volume; it is not a prediction of throughput.

All figures in this section are **derived**. They are computed from the kernel
template constants and the dtype block sizes listed below, against the measured
DRAM read ceiling. They assume no L2 service, which makes them a conservative
upper bound on what the bandwidth can sustain. At the time the plan was written
the repository recorded no L2 bandwidth or hit-rate figure for these kernels;
§10.2 now records both.

Operand widths used: F16 activation `2 B/value`; Q8_1 activation `34 B/32
values = 1.0625 B/value`; Q8_0 weight `34 B/32 = 1.0625`; Q4_K `144 B/256 =
0.5625`; Q5_K `176 B/256 = 0.6875`; Q6_K `210 B/256 = 0.8203`; IQ3_XXS
`98 B/256 = 0.3828`.

### 3.1 Wide F16 dense tile

Production instantiation: 256 output channels by 128 tokens, 512 threads, K
step 64, F16 activation (`kernels/hip/gemm/wmma_gemm.hip`). Per workgroup per K
step: `2 * 128 * 256 * 64 = 4,194,304 FLOP` against `256 * 64 * weight bytes`
plus `128 * 64 * activation bytes`.

| Weight dtype | Activation | Weight B | Activation B | Total B | Intensity | DRAM-sustained cap |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | F16 | 17,408 | 16,384 | 33,792 | 124.1 FLOP/B | 30.0 TFLOPS |
| Q8_0 | Q8 | 17,408 | 8,704 | 26,112 | 160.6 FLOP/B | 38.8 TOPS |
| Q6_K | F16 | 13,435 | 16,384 | 29,819 | 140.7 FLOP/B | 34.0 TFLOPS |
| Q6_K | Q8 | 13,435 | 8,704 | 22,139 | 189.5 FLOP/B | 45.8 TOPS |
| Q5_K | F16 | 11,264 | 16,384 | 27,648 | 151.7 FLOP/B | 36.7 TFLOPS |
| Q5_K | Q8 | 11,264 | 8,704 | 19,968 | 210.1 FLOP/B | 50.8 TOPS |
| Q4_K | F16 | 9,216 | 16,384 | 25,600 | 163.8 FLOP/B | 39.6 TFLOPS |
| Q4_K | Q8 | 9,216 | 8,704 | 17,920 | 234.1 FLOP/B | 56.6 TOPS |

The device balance point is `55.06 TFLOPS / 241.78 GB/s = 228 FLOP/byte`. With
an F16 activation the Q8_0 form sits at 54 % of the F16 issue ceiling; with a Q8
activation the Q4_K form reaches the balance point. The GSQ checkpoint's dense
attention and recurrent weights are Q4_K, Q5_K, Q6_K, IQ4_XS, and BF16, so the
applicable gain is 1.35–1.43×, not the 1.29× of the Q8_0 form.

Reaching 55.06 TFLOPS at DRAM bandwidth with an F16 activation would require
about 1094 tokens per workgroup; the tile is 128. The measured 256×256 StepK32
512-thread tile was slower on every measured shape, so the register and LDS
budget on this device does not admit the tiles that would make the F16 form
compute-bound. Changing the activation width is the remaining lever that raises
intensity without changing the tile.

### 3.2 Routed-expert wide tiles

Production instantiation: gate/up covers 128 gate plus 128 up channels per
workgroup with K = 2048; down covers 256 hidden channels with K = 512; both use
512 threads and 128-row assignment tiles (`kernels/hip/moe/moe_f16.hip`).

| CTA | Activation | FLOP | Weight B | Activation B | Output B | Total B | Intensity | DRAM-sustained cap | Activation share |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gate/up | F16 | 134.2 M | 200,697 | 524,288 | 32,768 | 757,753 | 177.1 FLOP/B | 42.8 TFLOPS | 69 % |
| gate/up | Q8 | 134.2 M | 200,697 | 278,528 | 32,768 | 511,993 | 262.1 FLOP/B | 63.4 TOPS | 54 % |
| down | F16 | 33.55 M | 50,174 | 131,072 | 65,536 | 246,782 | 136.0 FLOP/B | 32.9 TOPS | 53 % |
| down | Q8 | 33.55 M | 50,174 | 69,632 | 65,536 | 185,342 | 181.0 FLOP/B | 43.8 TOPS | 38 % |

The down row assumes the F16 expert-row output that the fast route already
selects (`YUUKA_OP_FLAG_MOE_OUT_F16`); with FP32 rows the F16-activation form
drops to 107 FLOP/byte.

### 3.3 What this route does not fix

- The non-GEMM buckets in §2 (`moe_reduce_hc_combine_q8`, the HC ops, the gated
  delta-net recurrence, QSA attention, `cast_f16`, `prefill_q8_0_pair`) have no
  matrix-unit path and are untouched. They are 305 ms of the 762.6 ms event sum.
- The routed-expert decode cost per matrix instruction is unchanged in
  structure. int8 digits remove the per-value float conversion, scale
  multiplication, and half packing, but the codebook and scale handling stays
  inside the K loop.
- The 16-row bucket padding and the fixed 128-row assignment tile are unchanged.

## 4. Work packages

Each package lands behind an A/B option following the existing tuning-option
pattern, keeps the tier-1 exact path unchanged, and records its attribution
delta before the next package builds on it.

### P0. Prerequisite measurements (no code change)

**P0 status: complete, measured 2026-12-26.** Both measurements are recorded in
section 10 with their tool versions and kernel resource output. Their outcome
revises the premises of section 3 and the targets of section 5, and it closes
P2 on its stated rationale.

- **P0.1 L2 service of the gathered activation tile.** Measure the L2 hit rate
  and DRAM traffic of the routed-expert gate/up kernel with `rocprofv3`. The
  gate/up workgroup re-reads the same gathered 128-row activation tile once per
  output-channel workgroup, and the four channel workgroups of one token tile
  are adjacent in dispatch order. If L2 already serves most of that traffic,
  the 177 FLOP/byte figure in §3.2 is pessimistic and P2's expected gain shrinks
  accordingly. The repository records no L2 figure for these kernels.
- **P0.2 Occupancy of the wide F16 dense tile.** Resolve the contradiction
  between the record that the wide dense route is "limited by one workgroup per
  CU (48 KiB of LDS)"
  ([qwen4_35b_a3b.md](../benchmarks/qwen4_35b_a3b.md), Known limits), the
  record that the QSA pipeline runs 3 blocks per CU with 34,612 B of static LDS
  ([kernels.md](../kernels.md) §5.10), and the 64 KiB LDS gate in
  `kernels/hip/prefill/attention_wmma.hip`. Three blocks of 34,612 B is 103,836
  B, which does not fit 64 KiB. Run
  `hipOccupancyMaxActiveBlocksPerMultiprocessor` and `hipFuncGetAttributes` for
  both kernels. If two wide dense workgroups are resident per unit, the
  stage/compute serialization the report names is partly hidden, and the dense
  ceiling in §3.1 is not the binding limit.

Acceptance: both measurements recorded with the tool version and the kernel
resource output. No route change. **Met; see section 10.**

### P1. Wide W8A8 tile for the five wide dense shapes

> **Not started; rationale changed.** The bandwidth rationale is invalid
> (§10.3). The only remaining rationale is instruction count, and §11 shows a
> 9 % instruction reduction is inside the noise band while §12 shows the weight
> decode is 21.3 % of the loop and the operand fixup 27.8 %. P1 must not be
> implemented on the §3 argument. It needs the attribution described in §12.4
> first, and the geometry requirement in §10.5.3 still holds: an int8 route only
> pays off with the wide 256-channel by 128-token tile and 8 accumulator
> fragments per wave.

- Add a 256-channel by 128-token, 512-thread int8 WMMA tile for the five wide
  dense shapes (`attn_qkv`, `attn_q`, `attn_gate`, `ssm_out`, `attn_output`),
  decoding packed Q4_K, Q5_K, Q6_K, IQ4_XS, and Q8_0 weights to int8 digits
  inside the kernel. It must not create a resident Q8 weight copy.
- Consume the 576-byte tiled Q8 activation layout the existing producers
  already write (`QUANT_Q8_1`, `SILU_MUL_QUANT_Q8_1`, `HC_NORM_QUANT_Q8`,
  `HC_WRITE_NORM_QUANT_Q8`, `MOE_REDUCE_HC_COMBINE_Q8`).
- Keep the fused epilogue contracts of the F16 route available: the SSM
  convolution epilogue and the attention norm/RoPE/KV-store epilogues either
  move to the new tile or keep the F16 route selected for those shapes. Do not
  silently drop a fusion.
- Respect the 48 KiB static LDS budget and record VGPR, SGPR, scratch, spills,
  and waves per SIMD for the new tile before keeping it.
- Files: `kernels/hip/gemm/mmq_gemm.hip`, `kernels/hip/gemm/wmma_gemm.hip`,
  `backend/hip/bridge/bridge_gemm.cpp`, `backend/hip/dispatch.go`,
  `backend/hip/route_policy.go`, `engine/gpu/qwen4exp/plan_qwen4exp_prefill.go`.
- Acceptance: native correctness against the F16 route for every dense dtype at
  128, 131, and 512 rows, tile-invariance coverage for the new tile, and a
  recorded 2048-row attribution delta. The expected saving is derived in §5.

### P2. Routed-expert gate/up tiled-Q8 gather

> **Closed.** §10.2 measures the gathered activation re-reads as cache-served
> (74.5 % L2 hit) with DRAM at 28 % of the read ceiling, so a narrower
> activation operand buys no bandwidth. The package is closed on its stated
> rationale; only a separate issue-side measurement could reopen it.

- Change the gate/up gather to produce the tiled Q8 layout for the assigned
  rows instead of gathering F16 rows, and run the projection on the int8 WMMA
  route.
- The gather is indirect through `assign_rows`, so the per-32-value block scales
  must be gathered with the digits. Measure the added gather cost separately
  from the projection; it is the main risk to the derived gain.
- The 16-row bucket padding, the `-1` padding mask, the deterministic
  assignment order, and the per-row ascending-K accumulation order must be
  preserved. Row-placement sensitivity forbids any reordering.
- Files: `kernels/hip/moe/moe_f16.hip`, `kernels/hip/moe/moe_mmq.hip`,
  `backend/hip/hip_plan_moe.go`, `backend/hip/route_policy.go`,
  `engine/gpu/qwen4exp/plan_qwen4exp_prefill_ffn.go`.
- Acceptance: `hip_moe_f16_tile_invariance` and `hip_iq_moe_mmq_correctness`
  pass with the new route, real 128/512/2048-token fast logits compared against
  the F16 arm, and a recorded attribution delta. Land only if P0.1 shows the
  activation traffic is not already L2-served.

### P3. Routed-expert down tiled-Q8 activation

> **Not started; rationale changed.** Same finding as P1: the down bucket is
> already at 64 % of its derived cap and the cap is not binding, because DRAM is
> at 28 % of the ceiling (§10.2). The derived saving in §5 is not a target.

- Feed the down projection from a Q8 activation produced by the gate/up
  epilogue, keeping the F16 expert-row output that the fused reduce consumes.
- The down bucket is already at 64 % of its derived cap with an F16 activation,
  and the report records it as bound by output writes and activation reads
  rather than decode instructions, so this package has the smallest derived gain
  of the three.
- Files: `kernels/hip/moe/moe_f16.hip`, `kernels/hip/moe/moe_mmq.hip`,
  `backend/hip/hip_plan_moe.go`.
- Acceptance: native correctness at 64, 129, and 512 rows, unchanged fused
  reduce behavior, and a recorded attribution delta.

### P4. Planner route and measured-cell selection

> **Not applicable yet.** P4 selects routes for P1 to P3. With P2 closed and P1
> and P3 not started, there is nothing to select.

- Select the new routes from the same measured-cell pattern the existing route
  policy uses, with an A/B option per package.
- Do not enable a W8A8 operand on shapes where the prefill plan already measured
  it slower. That plan records the fused shared-expert down at 9.06 ms against
  6.9–7.0 ms for the direct and legacy consumers, and the split shared block at
  23.1 ms against 20.1 ms.
- Record every selected and rejected cell in the owning model report, not in
  this plan.

## 5. Acceptance targets

> **Superseded.** The targets in this section are derived from §3, and §10.3
> records that §3's premise does not hold: the kernels are not DRAM-bound, so
> the derived ratios do not describe an achievable saving. The table is kept
> because it is the arithmetic the plan was built on, not because it is a
> target. **Do not gate any package on the numbers below.** A new package needs
> a target derived from the latency finding in §10.5.1 and §12, measured as
> `SQ_WAIT_ANY`, `SQ_WAIT_INST_LDS`, and wall p50 together.

These are **derived** targets from §3, not claims. They assume each class keeps
its current fraction of its new ceiling, which is the assumption P0 and the
landing measurements must test.

| Package | Bucket today | Derived ratio | Derived bucket after | Derived saving |
| --- | ---: | ---: | ---: | ---: |
| P1 | 191.15 ms (five wide shapes, measured on the UD-Q4_K_M checkpoint) | 1.35–1.43× | 133.7 ms | ~57 ms |
| P2 | 120.3264 ms | 1.48× | 81.3 ms | ~39 ms |
| P3 | 65.3882 ms | 1.33× | 49.2 ms | ~16 ms |
| Total | | | | ~112 ms |

The P1 baseline is the sum of the five wide F16 per-shape cells at 2048 rows
recorded for the **UD-Q4_K_M** checkpoint in
[qwen4_35b_a3b.md](../benchmarks/qwen4_35b_a3b.md); the GSQ report has no
per-shape split, so the P1 row is a proxy and must be replaced by a measured
GSQ per-shape split before it is used as a gate.

If the event sum falls by the derived total and the wall tracks it, the
attribution wall moves from 737.8 ms to about 625 ms, which corresponds to
roughly 3,270 token/s at 2048 tokens. That figure is arithmetic on a diagnostic
event sum; the acceptance gate for each package is a measured wall p50 under
the protocol in §6, not this number.

First gate: a measured wall p50 at prompt 2048, chunk 2048, at or below
`0.63 s`, with no regression at prompt 128 and 512 and no regression at prompt
8192. Stretch gate: `0.60 s`. **Both gates are withdrawn**, because no package
in this plan has a mechanism that would reach them; see §0.

## 6. Validation protocol

Follow [testing.md](../testing.md) §6 and the package protocol in
[qwen4exp-prefill-performance.md](qwen4exp-prefill-performance.md) §5. For every
package:

1. `gofmt`, `go build ./...`, `go build -tags hip ./...`, `go vet ./...`,
   `go vet -tags hip ./...`.
2. Native tests for the touched families, then the full
   `ctest --test-dir build --output-on-failure`. At minimum
   `hip_gemm_f16_tile_invariance`, `hip_moe_f16_tile_invariance`,
   `hip_iq_moe_mmq_correctness`, `hip_moe_mmq_correctness`, `hip_hc_correctness`,
   `hip_qsa_correctness`, and `hip_plan_validation`.
3. `go test ./...`, `go test -race ./...`, and
   `go test -tags hip -short ./engine/gpu/... ./backend/hip`.
4. The real-model gates with `YUUKA_TEST_QWEN4_MODEL` and
   `YUUKA_TEST_QWEN4_SHARD`: `TestRealQwen4ExpGSQCPUPrefill`,
   `TestRealQwen4ExpGPUPrefillFastNumerics`, repeated prefill determinism on the
   same prompt, and `TestRealQwen4MTPMatchesGreedy` when routing or MoE changes.
5. The 2048-row attribution and the real wall cell, using the commands in the
   GSQ-RCO report's Reproduction section.
6. One GPU process, a fixed power profile, recorded starting clock and thermal
   state, and alternating baseline/candidate repetitions. The recorded
   run-to-run spread at prompt 2048 is already 0.705–0.721 s, about 2 %.
7. Keep every existing tolerance and gate. A new fast route may keep the
   recorded unmet 0.999 cosine criterion only with the same top-10, greedy
   continuation, and teacher-forced PPL evidence, and must not reduce those
   results. Update [kernels.md](../kernels.md), the owning model report, and the
   route metadata in the same change.

## 7. Risks and open questions

- **Numerical gate is the primary risk.** int8 activations change results. The
  fast route's 0.999 logit-cosine criterion is already recorded as unmet at
  0.988144–0.997384 while top-10, greedy continuation, and teacher-forced PPL
  pass. Q8_1 activations are already inside the fast route's budget for
  `hc_down`, the shared expert, and the int8 expert layers, so this is not a new
  class of risk, but a Q8 activation on the five wide dense shapes and the
  routed experts may move the cosine outside the recorded band. If it does, the
  route does not land; the criterion is not relaxed to admit it.
- **Closed: L2 service of the gathered activation tile.** Measured at 74.5 %
  for gate/up and 75.2 % for down, with DRAM at 28 % of its ceiling. P2 is
  closed on its stated rationale. See §10.2 and §10.3.
- **Closed: resident workgroups per unit for the wide dense tile.** Measured:
  shared memory is 131,072 B per workgroup processor against a 65,536 B
  per-block cap, so the 49,152 B wide dense kernel admits two resident blocks,
  not one. The "one workgroup per CU" record in the owning report is wrong about
  the mechanism. See §10.1.
- **Open: what the 47 % stalled wave-cycles wait on.** `SQ_WAIT_INST_VALU` is
  72 % of waits, but the WMMA accumulator chain, the operand fixup, and the
  decode chain are all VALU-class and cannot be separated with the counters this
  device exposes. This is the question that decides which of the three levers in
  §0 is worth funding.
- **Open: whether a 30 % instruction reduction is achievable at all.** The
  measured sensitivity is about 0.2 % duration per 1 % instructions, so a 9 %
  reduction is inside the noise band. Only the 27.8 % operand lane-order fixup
  in §12 is large enough to test, and removing it needs an LDS layout change.
- **Open: per-shape dense split on the GSQ checkpoint.** The P1 baseline in §5
  is a UD-Q4_K_M proxy. Measure the GSQ per-shape split before using it as a
  gate.
- **Open: gather cost of the tiled Q8 layout.** The gate/up gather is indirect
  and must carry per-block scales. The added cost is not derived here.
- **Open: whether the fused dense epilogues can move to an int8 tile** without
  exceeding the LDS or register budget. If they cannot, the shapes that carry
  them keep the F16 route and P1's gain shrinks to the shapes without them.
- **Resource limits.** A 512-thread int8 tile must fit the device VGPR and LDS
  limits without spilling. Record `hipFuncGetAttributes` and the kernel resource
  output before keeping a tile. The 1024-thread and forced
  `__launch_bounds__(512)` variants of the F16 expert route were measured slower
  and must not be reintroduced.
- **Measurement scope.** One checkpoint, one device, single-request prefill.
  Clocks, power, and thermals are not pinned in the baseline report, so the
  cells carry the machine's run-to-run spread.

## 8. Rejected or out of scope

Do not repeat these; each is recorded with its measurement in
[qwen4exp-prefill-performance.md](qwen4exp-prefill-performance.md) or the
owning report.

- A resident Q8 prefill weight copy for the whole model. The plan records about
  30 GiB of extra residency and 2.5× weight traffic, and the 128-token cell was
  slower. P1 decodes packed weights to int8 digits instead.
- A blanket W8A8 operand on every shape. The shared-expert cells measured slower
  with a W8A8 operand.
- The F16 `hc_down` projection reading an F16 norm: measured 18 % slower by the
  reference implementation, and the existing route is already int8.
- Treating IQ codebooks as int8-only or unsupported: measured about 30 % slower
  at prompt 2048 without a paired IQ WMMA kernel.
- A 256×256 StepK32 512-thread dense tile, a 1024-thread routed-expert CTA,
  forced `__launch_bounds__(512)`, and an LDS-transpose dense epilogue: each
  measured slower.
- A nondeterministic atomic assignment scatter: forbidden until a
  row-placement-invariance test exists. The existing tile-invariance test
  compares routes at the same row order and does not permute rows.
- Raising `qwen4FastPrefillRowCap` above 2048: larger chunks measured slower
  per token at depth 8192 and 32768.
- **A vectorized IQ4 span decode in the wide dense route.** Implemented and
  measured: the compiler had already hoisted the scale and vectorized the byte
  loads, so the change produced identical instruction counts in one cell and
  -9 % in two others with no throughput change. Reverted. See §11.
- **`float4` LDS reads in the gated delta-net row-split kernel.** The compiler
  already emits 48 `ds_load_b128` for the 96 scalar source reads, leaving 12
  scalar loads in the whole kernel. Closed before any edit. See §13.
- **A source-level instruction-count argument for any dense route change.**
  Two source loops that read as scalar turned out to be already vectorized by
  the compiler, and a measured 9 % reduction fell inside the noise band. Check
  the generated code before proposing an instruction-count optimization. See
  §11.3, §12, and §13.

## 9. Reproduction references

- Baseline, model hashes, environment, and the attribution and CLI commands:
  [qwen4_35b_a3b_gsq_rco_iq3_xxs.md](../benchmarks/qwen4_35b_a3b_gsq_rco_iq3_xxs.md).
- Per-shape dense cells, routed-expert cells, and the measured device ceilings:
  [qwen4_35b_a3b.md](../benchmarks/qwen4_35b_a3b.md).
- Route, fusion, numerical, and resource contracts, including the selected
  gfx1151 route resource table:
  [kernels.md](../kernels.md).
- Optimization program, package protocol, and rejected routes:
  [qwen4exp-prefill-performance.md](qwen4exp-prefill-performance.md).
- Benchmark protocol and required metadata:
  [testing.md](../testing.md) and [benchmarks.md](../benchmarks.md).

## 10. P0 measured results (2026-12-26)

Environment: `gfx1151`, ROCm core 10.1.0, `hipcc` AMD clang 24.0.0git,
`rocprofv3` 1.4.1, tree at `a46e572ab2fc5e4c35f658245f53058026905b51`, library
rebuilt from that tree with `cmake --build build`. One GPU process at a time;
clocks and power not pinned. Model file hashes re-verified against the owning
report: main `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033`,
PLE `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e`.

### 10.1 P0.2 device and occupancy facts (measured)

`hipGetDeviceProperties` on device 0:

| Property | Value |
| --- | ---: |
| `multiProcessorCount` | 20 |
| `warpSize` | 32 |
| `maxThreadsPerMultiProcessor` | 2048 |
| `regsPerMultiprocessor` | 196,608 |
| `sharedMemPerBlock` / `sharedMemPerBlockOptin` | 65,536 |
| `sharedMemPerMultiprocessor` | **131,072** |
| `l2CacheSize` | 2,097,152 |

Compiler resource report (`-Rpass-analysis=kernel-resource-usage`, same
definitions as `scripts/kernel_resources.sh`):

| Kernel | VGPR | waves/SIMD | static LDS | spill |
| --- | ---: | ---: | ---: | ---: |
| `gemm_wmma_wide_kernel` 256ch/512thr, prefetch | 184 | 8 | 49,152 | 0 |
| `gemm_wmma_wide_kernel` 256ch/512thr, legacy | 159 | 8 | 49,152 | 0 |
| `gemm_wmma_wide_kernel` 128ch/512thr, prefetch | 136 | 10 | 32,768 | 0 |
| `w8a8_blocked_kernel<128,128,2,4,2>` | 176 | 8 | dynamic | 0 |
| `w8a8_blocked_kernel<64,128,4,2,4>` | 157 | 9 | dynamic | 0 |
| `moe_gate_up_pair_f16_wide_tiles_kernel` (IQ3_XXS) | 192 | 8 | 20,736 | 12 |
| `attention_wmma_pipe_f16<true>` (sparse) | 187 | 6 | 34,612 | 0 |
| `attention_wmma_pipe_f16<false>` (dense) | 182 | 8 | 26,368 | 0 |

Findings:

1. HIP's `multiProcessorCount` counts workgroup processors. Shared memory is
   **131,072 B per processor**, while a single block is capped at 65,536 B.
   The 64 KiB gate in `kernels/hip/prefill/attention_wmma.hip` is therefore a
   per-block limit, not a residency limit.
2. The wide dense F16 kernel's 49,152 B allows **two resident blocks per
   processor** (2 × 49,152 = 98,304 ≤ 131,072), and its 8 waves/SIMD × 4 SIMD
   = 32 waves matches two 16-wave blocks. The record that this route is
   "limited by one workgroup per CU (48 KiB of LDS)" in
   [qwen4_35b_a3b.md](../benchmarks/qwen4_35b_a3b.md) is therefore wrong about
   the mechanism and must be corrected there.
3. The QSA sparse tile's documented 3 blocks/CU is consistent
   (3 × 34,612 = 103,836 ≤ 131,072, 6 waves/SIMD × 4 = 24 waves = 3 blocks).
   The dense tile admits 4 blocks (4 × 26,368 = 105,472; 8 × 4 = 32 waves).

### 10.2 P0.1 L2 and DRAM counters (measured)

Counter groups, each validated with `rocprofv3-avail pmc-check`:

- A: `L2CacheHit GL2C_READ GRBM_UTCL2_BUSY MemUnitBusy`
- B: `GCEA_RDRAM_SIZE_REQ_sum GCEA_WDRAM_SIZE_REQ_sum GL2C_EA_RDREQ_DRAM_sum GL2C_EA_WRREQ_DRAM_sum`

`L2CacheHit` and `MemUnitBusy` are reported as percentages.
`GCEA_RDRAM_SIZE_REQ_sum / GL2C_EA_RDREQ_DRAM_sum` is 4.0 and
`GCEA_WDRAM_SIZE_REQ_sum / GL2C_EA_WRREQ_DRAM_sum` is 2.0 on every measured
dispatch, so the size counters are consistent with 16-byte units over 64-byte
read requests and 32-byte write requests. The byte figures below use that
reading and are therefore **derived from measured counts**.

Routed-expert F16 wide tiles, 2048 rows, `--diverse-skew`, IQ3_XXS, 256
experts top-8, hidden 2048, FFN 512, isolated sweep:

| Kernel | Median duration | L2 hit | MemUnitBusy | DRAM read | DRAM write |
| --- | ---: | ---: | ---: | ---: | ---: |
| `moe_gate_up_pair_f16_wide_tiles_kernel` | 2,627 µs | **74.5 %** | 45.3 % | 180.9 MB | 10.1 MB |
| `moe_down_f16_wide_tiles_kernel` | 1,704 µs | **75.2 %** | 56.1 % | 42.6 MB | 68.4 MB |

Wide dense F16 tile, Q4_K, K=2048 N=8192 M=2048 (`attn q/qkv` shape), isolated
sweep:

| Kernel | Median duration | L2 hit | MemUnitBusy | DRAM read | DRAM write |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gemm_wmma_wide_kernel` prefetch | 2,194 µs | **78.3 %** | 40.2 % | 49.5 MB | 32.8 MB |

Requested bytes for that dense dispatch, derived from the launch grid
(16 row tiles × 32 channel tiles): weights 16 × 8192 × 1,152 B = 151.0 MB,
activations 32 × 2048 × 2048 × 2 B = 268.4 MB, FP32 output 67.1 MB, total
486.5 MB. Measured DRAM traffic is 82.3 MB, **17 % of the requested bytes**.

Findings:

1. **The per-projection weight matrix fits the shared memory hierarchy.** For
   Q4_K at 2048→8192 the weight matrix is 8192 × 1,152 B = 9.44 MB, well inside
   the 32 MiB last-level cache the prefill plan records. The 16 row tiles
   therefore re-read it from cache, not from DRAM. The 151.0 MB of derived
   weight traffic is not DRAM traffic.
2. **The routed-expert gate/up kernel's activation re-reads are almost entirely
   cache-served.** Its expert weight set is 256 × 803,224 B = 205.6 MB, far
   larger than the last-level cache, so weights reach DRAM on every tile; that
   accounts for the measured 180.9 MB. The 419 MB of derived activation
   re-reads contribute little DRAM traffic.
3. **Neither kernel is DRAM-bandwidth bound at 2048 rows.** The gate/up kernel
   moves 180.9 MB in 2,627 µs, which is 68.9 GB/s, or 28 % of the measured
   241.78 GB/s read ceiling. The dense kernel moves 82.3 MB in 2,194 µs, which
   is 37.5 GB/s, or 16 %.
4. Both kernels reach 41–57 % of the F16 WMMA issue ceiling with no bandwidth
   limit in reach. The isolated sweep records 29.9 TF/s for the Q4_K
   2048→8192 dense cell against 55.06 TFLOPS.

### 10.3 Consequences for this plan

Section 3's traffic accounting assumed no cache service, which made it a
conservative upper bound on what DRAM can sustain. P0.1 shows that bound is not
binding for either measured kernel, so the plan's derived targets in section 5
do not hold as stated.

- **P2 does not land on its stated rationale.** Its premise was that the
  gate/up activation operand is 69 % of the workgroup's requested bytes and
  therefore limits throughput. The activation traffic is cache-served and the
  kernel is at 28 % of the DRAM ceiling, so a narrower activation operand buys
  no bandwidth. P2 is closed unless a separate issue-side measurement
  justifies it.
- **P1's rationale changes from bandwidth to instruction issue.** A Q8
  activation would halve the LDS bytes of the activation operand and an int8
  digit decode would drop the per-value float conversion, scale multiply, and
  half packing that the F16 route pays inside the K loop. It would not relieve
  a DRAM limit, because there is none at this shape. Its gain must be measured
  as an instruction-count and LDS-traffic reduction, and the derived ~57 ms in
  section 5 must not be treated as a target.
- **P3's rationale changes the same way**, and its derived ~16 ms is likewise
  not a target.
- The dense kernel's real limiter is now an open question that this plan does
  not answer: 8 waves/SIMD with two resident blocks, 1.5 `ds_read_b128` per
  WMMA, and the in-loop weight decode. A next measurement should attribute the
  dense cell with instruction counters (`SQ_INSTS_SMEM`, `SQ_WAVE32_INSTS`,
  `SQ_WAIT_INST_VMEM`, `LDSBankConflict`) before any tile change is proposed.

### 10.4 Reproduction of P0

```bash
cmake --build build -j"$(nproc)"

# P0.2 device properties and compiler resource report.
scripts/kernel_resources.sh                       # per-source VGPR/LDS/occupancy
hipcc --offload-arch=gfx1151 -O2 /tmp/devprops.hip -o /tmp/devprops && /tmp/devprops

# P0.1 counters. Counter names must be validated first:
rocprofv3-avail pmc-check L2CacheHit GL2C_READ GRBM_UTCL2_BUSY MemUnitBusy
rocprofv3-avail pmc-check GCEA_RDRAM_SIZE_REQ_sum GCEA_WDRAM_SIZE_REQ_sum \
    GL2C_EA_RDREQ_DRAM_sum GL2C_EA_WRREQ_DRAM_sum

SWEEP="./build/yuuka_moe_sweep --route f16 --f16-tiles --f16-wide --compact \
    --diverse-skew --dtype iq3xxs --rows 2048 --experts 256 --used 8 \
    --hidden 2048 --ffn 512"
LD_LIBRARY_PATH=$PWD/build rocprofv3 --pmc L2CacheHit GL2C_READ \
    GRBM_UTCL2_BUSY MemUnitBusy --kernel-trace -o p0A -d OUT --output-format csv -- $SWEEP
LD_LIBRARY_PATH=$PWD/build rocprofv3 --pmc GCEA_RDRAM_SIZE_REQ_sum \
    GCEA_WDRAM_SIZE_REQ_sum GL2C_EA_RDREQ_DRAM_sum GL2C_EA_WRREQ_DRAM_sum \
    --kernel-trace -o p0B -d OUT --output-format csv -- $SWEEP

LD_LIBRARY_PATH=$PWD/build rocprofv3 --pmc L2CacheHit GL2C_READ \
    GRBM_UTCL2_BUSY MemUnitBusy --kernel-trace -o p0D -d OUT --output-format csv \
    -- ./build/yuuka_prefill_sweep --wide-f16
LD_LIBRARY_PATH=$PWD/build rocprofv3 --pmc GCEA_RDRAM_SIZE_REQ_sum \
    GCEA_WDRAM_SIZE_REQ_sum GL2C_EA_RDREQ_DRAM_sum GL2C_EA_WRREQ_DRAM_sum \
    --kernel-trace -o p0E -d OUT --output-format csv -- ./build/yuuka_prefill_sweep --wide-f16
```

`rocprofv3` reports `Grid_Size_X` as blocks multiplied by the workgroup size, so
the block count is `Grid_Size_X / Workgroup_Size_X`. The gate/up dispatch grid
of (2048, 384) is therefore (4, 384) blocks and the down dispatch grid of
(4096, 384) is (8, 384) blocks, matching
`grid(ffn / kWideOutChannels, layout.capacity)` and
`grid(hidden / kWideDownChannels, layout.capacity)`.

### 10.5 Instruction-side attribution of the wide dense cell (measured)

Follow-up to P0.1, same environment and tree. Counter groups, each validated with
`rocprofv3-avail pmc-check`:

- F: `SQ_WAVE32_INSTS SQ_INSTS_SMEM SQ_INST_LEVEL_LDS SQ_INST_LEVEL_SMEM`
- G: `SQ_WAIT_ANY SQ_WAIT_INST_VALU SQ_WAIT_INST_VMEM SQ_WAIT_INST_LDS`
- H: `LDSBankConflict SQC_LDS_BANK_CONFLICT OccupancyPercent MeanOccupancyPerCU`
- I: `SQ_VMEM_BUS_ACTIVE SQ_VMEM_BUS_STALL SQ_WAVES SQ_INSTS_SENDMSG`
- J: `SQ_INSTS_SALU_sum SQ_INSTS_SMEM_sum SQ_ITEMS SQ_INSTS_TEX`

`SQ_INST_LEVEL_LDS`, `SQ_INST_LEVEL_SMEM`, `LDSBankConflict`, and
`SQC_LDS_BANK_CONFLICT` report 0 on this device for every measured dispatch, so
the LDS and scalar-memory instruction classes cannot be separated from VALU with
these counters. `SQ_WAVE32_VALU` is not a valid counter name on gfx1151.

#### 10.5.1 The dense cell is latency bound, not memory or issue bound

Production cell, `gemm_wmma_wide_kernel` Q4_K K=2048 N=8192 M=2048, prefetch,
512 threads, 16×32 blocks:

| Quantity | Value |
| --- | ---: |
| Duration | 2,224 µs |
| Achieved | 30.90 TF/s (56.1 % of 55.06) |
| Useful 16×16×16 WMMA instructions | 8,388,608 |
| `SQ_WAVE32_INSTS` | 125,403,136 |
| Wave instructions per WMMA | **14.95** |
| Waves | 8,192 |
| `SQ_WAIT_ANY` | 1,863,031,390 |
| `SQ_WAIT_INST_VALU` | 1,334,835,121 (**71.6 %** of waits) |
| `SQ_WAIT_INST_VMEM` | 106,544,613 (5.7 %) |
| `SQ_WAIT_INST_LDS` | 67,791,066 (3.6 %) |
| `MeanOccupancyPerCU` | 15.5 waves |
| `OccupancyPercent` | 48.5 |
| LDS bank conflicts | 0 |

Elimination, with the arithmetic:

1. **Not DRAM.** 82.3 MB in 2,194 µs is 37.5 GB/s, 16 % of the measured
   241.78 GB/s read ceiling, and the L2 hit rate is 78.3 % (section 10.2).
2. **Not issue slots.** 20 workgroup processors × 4 SIMD × 2.9 GHz × 2.224 ms is
   516 M SIMD-cycles, so the 125.4 M wave instructions fill **24.3 %** of the
   issue slots. Per wave, 15,308 instructions over 32 K steps is 478 per K step,
   of which 32 are WMMA.
3. **Not LDS bandwidth.** 1.5 `ds_read_b128` per WMMA is 24 B per WMMA; at
   30.90 TF/s that is 3.82e9 WMMA/s × 24 B = 92 GB/s against the measured
   6,588 GB/s LDS read ceiling, and the bank-conflict counters read 0.
4. **Latency.** With `MeanOccupancyPerCU` 15.5, the resident wave-cycles over
   the dispatch are about 4.0e9, so `SQ_WAIT_ANY` is **about 47 %** of all
   wave-cycles and `SQ_WAIT_INST_VALU` alone is about 33 %. A wave issues an
   instruction on only about 3 % of its cycles.

The prefetch A/B isolates the mechanism. Prefetch off is 2,909 µs at 23.62 TF/s
with `SQ_WAIT_ANY` 2.914e9 and `SQ_WAIT_INST_VALU` 1.594e9; prefetch on is
2,224 µs at 30.90 TF/s with `SQ_WAIT_ANY` 1.863e9 and `SQ_WAIT_INST_VALU`
1.335e9. Prefetch cuts total waits by 36 % and VALU waits by 16 % while raising
VMEM waits by 40 % and LDS waits by 170 %, which is the signature of trading
dependency stalls for overlappable memory latency.

#### 10.5.2 The measured cells, with exact shapes

Wide dense F16 kernel, prefetch, 512 threads, 256-channel tile, M=2048. Every
shape below is taken from the sweep's own shape list, so the K column is the
sweep's K and not an inference from the launch grid:

| Weight dtype | N | K | µs | TF/s | % of 55.06 | inst/WMMA | VALU | VMEM | LDS | inst/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 512 | 2048 | 144 | 29.86 | 54.2 | 13.23 | 37.9 % | 3.2 % | 2.7 % | 4.82e10 |
| BF16 | 8192 | 2048 | 3,481 | 19.74 | **35.9** | 13.30 | **12.8 %** | 4.7 % | 1.1 % | 3.21e10 |
| IQ4_XS | 2048 | 4096 | 1,213 | 28.32 | 51.4 | 17.30 | 64.0 % | 6.8 % | 3.6 % | 5.98e10 |
| IQ4_XS | 8192 | 2048 | 2,335 | 29.42 | 53.4 | 17.86 | 66.7 % | 7.8 % | 3.5 % | 6.42e10 |
| Q4_K | 8192 | 2048 | 2,224 | 30.90 | **56.1** | 14.95 | 71.6 % | 5.7 % | 3.6 % | 5.64e10 |
| Q5_K | 2048 | 4096 | 1,321 | 26.01 | 47.2 | 21.67 | 69.1 % | 3.8 % | 1.8 % | 6.88e10 |
| Q5_K | 4096 | 2048 | 1,219 | 28.18 | 51.2 | 22.19 | 85.0 % | 6.4 % | 2.0 % | 7.63e10 |
| Q5_K | 8192 | 2048 | 2,456 | 27.98 | 50.8 | 22.19 | 81.3 % | 5.2 % | 2.0 % | 7.58e10 |
| Q6_K | 2048 | 4096 | 1,216 | 28.25 | 51.3 | 19.09 | 73.8 % | 5.3 % | 1.2 % | 6.58e10 |

Observations:

1. Every cell except BF16 N=8192 sits between 47 % and 56 % of the calibrated
   ceiling, with 13.2 to 22.2 wave instructions per WMMA and 3.2e10 to 7.6e10
   wave instructions per second, that is 14–33 % of the 2.32e11 SIMD issue
   capacity. **No cell exceeds the calibrated ceiling**, so the 55.06 TFLOPS
   figure holds as an upper bound on this kernel at these shapes.
2. The instruction count per WMMA correlates with throughput across dtypes, but
   section 10.6 shows that correlation does not survive a controlled experiment.
3. BF16 N=8192 is the outlier, and its cause is capacity, not latency: its
   weight matrix is `8192 * 2048 * 2 B = 33,554,432 B`, exactly 32 MiB, so it
   fills the last-level cache the prefill plan records and leaves no room for the
   activation tile. It is the only cell whose dominant stall class is not VALU
   (12.8 %) and the only one below 4e10 instructions per second.

#### 10.5.3 The existing int8 MMQ geometry is more instruction heavy per WMMA

`gemm_mmq_kernel`, non-direct tile, measured with group F:

| Weight dtype | Grid | K | µs | inst/wave | WMMA/wave | inst/WMMA |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K | 16×1 | 2560 | 62 | 22,941 | 640 | **35.8** |
| Q4_K | 40×1 | 9216 | 293 | 58,605 | 2,304 | **25.4** |
| Q5_K | 40×1 | 9216 | 146 | 39,051 | 2,304 | **16.9** |
| IQ4_XS | 16×1 | 2560 | 77 | 36,762 | 640 | **57.4** |

The non-direct MMQ wave owns 16 rows by 64 channels, which is 4 accumulator
fragments; the wide F16 wave owns 64 tokens by 32 channels, which is 8. Each
operand fetch is therefore amortized over half as many WMMAs, and the measured
instructions per WMMA are 17–57 against the wide F16 route's 14.95.

**This decides the shape of P1.** An int8 route only pays off if it keeps the
wide 256-channel by 128-token tile with 8 accumulator fragments per wave. Porting
the current MMQ staging into a wide tile is the experiment; the current MMQ
geometry is not a candidate, and no int8 route should be adopted on the argument
that int8 is cheaper per instruction.

#### 10.5.4 Open items this attribution leaves

- The LDS and scalar-memory instruction classes cannot be separated from VALU
  on this device, so the split between decode instructions, operand-fetch
  instructions, and compiler-generated address arithmetic inside the 478
  wave-instructions per K step is not measured. A source-level estimate for the
  Q4_K decode was about 165 instructions per 32 values; the measured Q4_K to
  Q5_K difference of 7.24 inst/WMMA is 232 wave-instructions per K step, which
  that estimate does not explain.
- `SQ_WAIT_ANY` minus the three collected wait classes leaves 28–94 % of waits
  unclassified depending on the cell. Barrier waits are the likely remainder
  and are not directly countable here.
- The remaining latency candidates are the WMMA accumulator chain, the LDS
  operand-read latency, and the two full-CTA barriers per K step. None of the
  three can be isolated with the counters this device exposes, and section 10.6
  shows that reducing the instruction count does not move them.

## 11. Controlled experiment: instruction count is not the limiter

Section 10.5.2 shows a correlation between wave instructions per WMMA and
throughput across dtypes. That correlation is confounded, because dtypes differ
in bytes per value, block structure, and LDS staging at the same time. This
section records the controlled test that separates instruction count from
everything else, and its result.

### 11.1 The change under test

The wide F16 dense route decoded IQ4_NL and IQ4_XS through a per-value scalar
loop in `decode_span`, while Q4_K and Q5_K already had vectorized paths. A
vectorized half-output decoder was added that hoists the block base and the
codebook scale out of the per-value loop and reads the 16 packed codebook bytes
of one 32-value segment with four 32-bit loads, behind a `YUUKA_IQ4_SPAN_VECTOR`
build option. The per-value arithmetic, operand order, and single rounding are
the scalar decoder's, so the produced halves are bit-identical by construction.

The change is contained in `kernels/hip/quant.cuh` and the IQ4 branch of
`decode_span` in `kernels/hip/gemm/wmma_gemm.hip`. It touches no route, no
tile, no launch geometry, and no other dtype.

### 11.2 Result (measured)

Counters collected with group F and group G on the same tree, same sweep, same
shapes, before and after the change:

| Cell | Metric | Before | After | Delta |
| --- | --- | ---: | ---: | ---: |
| IQ4_XS N=2048 K=4096 | `SQ_WAVE32_INSTS` | 72,562,688 | 65,869,824 | **−9.22 %** |
| IQ4_XS N=2048 K=4096 | inst/WMMA | 17.30 | 15.70 | −9.2 % |
| IQ4_XS N=2048 K=4096 | duration | 1,213 µs | 1,239 µs | +2.10 % |
| IQ4_XS N=8192 K=2048 | `SQ_WAVE32_INSTS` | 149,831,680 | 136,429,568 | **−8.94 %** |
| IQ4_XS N=8192 K=2048 | inst/WMMA | 17.86 | 16.26 | −9.0 % |
| IQ4_XS N=8192 K=2048 | duration | 2,335 µs | 2,321 µs | −0.61 % |
| Q4_K N=8192 (control) | inst/WMMA | 14.95 | 14.95 | 0.00 % |

The nine native tests that cover the wide dense route, the MMQ routes, and the
IQ MoE routes all passed with the option enabled:
`hip_gemm_f16_correctness`, `hip_gemm_f16_tile_invariance`, `hip_prefill_wmma`,
`hip_prefill_mmq`, `hip_prefill_blas_bf16`, `hip_iq_moe_correctness`,
`hip_moe_f16_correctness`, `hip_moe_f16_tile_invariance`, and
`hip_iq_moe_mmq_correctness`.

**A 9 % reduction in total wave instructions produced no throughput change.** The
two duration deltas have opposite signs and are inside the run-to-run spread of
this machine. The control cell is unchanged, as expected, because it does not
take the IQ4 path.

### 11.3 Conclusion and disposition

1. **A 9 % instruction reduction is below this machine's noise floor, so the
   experiment does not establish a sensitivity.** The two IQ4 cells measured
   +2.10 % and -0.61 % in duration, which is inside the run-to-run spread. The
   cross-dtype comparison in section 10.5.2 gives a rough sensitivity of about
   0.2 % duration per 1 % instructions (Q4_K 14.95 inst/WMMA at 2,224 us against
   Q5_K 22.19 at 2,456 us, that is +48 % instructions for +10 % duration), and
   that comparison is confounded by the dtypes' different byte layouts. A 9 %
   reduction should therefore have produced about 2 %, which is what the noise
   band already contains. The correct statement is that instruction count is a
   weak lever here, not that it is absent: testing it needs a reduction of 30 %
   or more, or a tighter measurement, not a 9 % change.
2. **The remaining candidates are latency chains, not throughput limits**: the
   WMMA accumulator chain with 8 independent chains per wave, the LDS
   operand-read latency behind 48 `ds_read_b128` per K step, and the two
   full-CTA barriers per K step. Reducing instructions does not shorten any of
   them.
3. **The change was reverted.** It is bit-identical and it does reduce the
   instruction count, but it has no measurable benefit at this magnitude, and
   this plan does not ship a change whose A/B shows no delta. The kernel, the
   decoder, the build option, and the resource-script define are back to their
   previous state; the tree builds clean and the same nine native tests pass.
   A follow-up that wants to test the instruction lever should target a 30 % or
   larger reduction, for example the operand lane-order fixup in section 12.

### 11.4 Consequence for P1

P1's remaining rationale is now weaker than section 10.3 states. A wide int8
tile would still be expected to lower the instruction count, but this experiment
shows that lowering the instruction count is not by itself worth a numerically
risky route. Before P1 is implemented, the plan needs a measurement that
attributes the 47 % stalled wave-cycles to a specific chain. Until that exists,
the honest position is that the wide dense route's 47–56 % of the calibrated
ceiling has no identified single cause, and no route change should be justified
by instruction count or bandwidth alone.

## 12. Disassembly: where the K-loop instructions actually go

Section 11 showed that reducing the instruction count does not raise throughput.
This section answers the remaining question, which is what the instructions are.
It is a static analysis of the generated code, not a runtime measurement.

### 12.1 Method

```bash
hipcc --offload-arch=gfx1151 -O3 -std=c++17 \
    -Ibackend/hip/bridge -Ikernels/hip -DYUUKA_DIRECT_FP16_WMMA \
    --offload-device-only -S kernels/hip/gemm/wmma_gemm.hip -o wmma.s
```

The instantiation analyzed is the production Q4_K cell:
`gemm_wmma_wide_kernel<12, 256, 2, 512, 64, true, false, false, 128, false,
false, true>`, that is Q4_K, 256 channels, 2 channel fragments, 512 threads,
K step 64, F16 activation, no transpose, no convolution epilogue, 128-token
tile, no attention epilogue, prefetch on. The loop blocks are identified from
the compiler's own `in Loop: Header=BB46_19 Depth=1` annotations, so the extent
is the compiler's, not an estimate.

### 12.2 Result

The K-loop body is **461 static instructions**, which is **14.41 per WMMA**
against the 14.95 per WMMA measured dynamically at runtime. The two agree to
within the prologue and epilogue amortized over the 32 K steps of this shape.

| Component | Instructions | Share of the K loop |
| --- | ---: | ---: |
| **WMMA operand lane-order fixup** (`v_lshrrev_b32_e32` 64 + `v_mov_b16_e64` 64) | **128** | **27.8 %** |
| **Q4_K weight decode** (`v_cvt_f32_ubyte0_e32` 34 + `v_bfe_u32` 32 + `v_fma_mixlo/hi_f16` 32) | **98** | **21.3 %** |
| LDS operand loads (`ds_load_b128`) | 48 | 10.4 % |
| Waits (`s_waitcnt`) | 42 | 9.1 % |
| Other VALU (addresses, control) | 38 | 8.2 % |
| SALU | 33 | 7.2 % |
| **WMMA (`v_wmma_f32_16x16x16_f16`)** | **32** | **6.9 %** |
| Scheduling hints (`s_delay_alu`) | 14 | 3.0 % |
| Branches | 12 | 2.6 % |
| VMEM loads (weights and activations) | 10 | 2.2 % |
| LDS stores (`ds_store_b128`) | 6 | 1.3 % |

**Only 6.9 % of the K-loop instructions are the matrix math.** The two largest
components are the operand lane-order fixup at 27.8 % and the weight decode at
21.3 %.

### 12.3 What the two large components are

**Operand lane-order fixup, 128 instructions.** The source
`direct_operand` is a plain concatenation of two `ds_load_b128` results into
eight words, with no rearrangement. The generated code nevertheless extracts the
upper 16-bit half of seven words with `v_lshrrev_b32_e32` and reinserts them
into the upper halves of the same words with `v_mov_b16_e64`, once per operand
group. This is the lane-order fixup the WMMA lowering inserts to satisfy the
gfx1151 operand contract recorded in [kernels.md](../kernels.md): the A operand
of row `r` is read from one lane only, lane `r` for even `r` and lane `r + 16`
for odd `r`, with element `k` at operand index `k` for even rows and
`(k + 8) % 16` for odd ones. It is data movement inside the register file, it is
not address arithmetic, and it cannot be hoisted because it depends on the loaded
values.

**Q4_K weight decode, 98 instructions.** `v_bfe_u32` extracts the nibbles,
`v_cvt_f32_ubyte0_e32` converts them to FP32, and `v_fma_mixlo_f16` /
`v_fma_mixhi_f16` apply the F16 scale and minimum. This is the decode work that
the int8 route would replace with int8 digits and an accumulator-side scale.

### 12.4 What this changes in the plan

1. **The weight decode is 21.3 % of the loop, not the dominant term.** The
   earlier source-level estimate of about 165 instructions per 32 values
   over-predicted it, and the measured Q4_K to Q5_K difference of 232
   wave-instructions per K step remains unexplained. Both are now bounded by a
   measured instruction mix instead of an estimate.
2. **The largest single component is a compiler-inserted operand fixup.** It is
   addressable only by changing the LDS tile layout so that a `ds_load_b128`
   already yields the per-lane WMMA operand order, or by changing the operand
   reuse shape. Both are kernel redesigns that need the tile-invariance oracle,
   and a wrong layout silently corrupts results rather than failing.
3. **Section 11's negative result is now explained.** The decode is 21.3 % of
   the loop and the operand fixup is 27.8 %; a 9 % total instruction reduction
   removes work that is not on the critical path. With 42 `s_waitcnt` per K step
   and 47 % of wave-cycles stalled, the critical path is LDS operand latency,
   and shortening it needs deeper operand prefetch or more independent
   accumulator chains per wave, not fewer instructions.
4. **No route change is justified by this analysis alone.** It identifies where
   the instructions are; it does not identify a change that shortens the
   critical path. Any P1 implementation must measure `SQ_WAIT_INST_LDS` and
   `SQ_WAIT_ANY` alongside the wall clock, and must not be accepted on an
   instruction-count argument.

### 12.5 Limits of this analysis

- It is static. It counts instructions in the loop body; it does not weight them
  by execution frequency inside divergent paths, and the loop contains
  `s_cbranch_execz` guards whose taken rate is not measured.
- Only the Q4_K production instantiation was analyzed. The Q5_K, Q6_K, IQ4_XS,
  and BF16 instantiations have different decode shapes and were not disassembled.
- The `s_waitcnt` count is a static count of wait instructions, not a measure of
  how long each waits.

## 13. Gated delta-net: the LDS reads are already vectorized

The gated delta-net prefill kernel was the next candidate, because it has no
matrix-unit path at all and its row-split route reads 96 scalar LDS values per
token per lane in the source. This section records the check that had to come
before any change.

### 13.1 Method

```bash
hipcc --offload-arch=gfx1151 -O3 -std=c++17 \
    -Ibackend/hip/bridge -Ikernels/hip -DYUUKA_GDN_K4_ROW_TILE \
    --offload-device-only -S kernels/hip/prefill/gdn_rowsplit.hip -o gdn.s
```

The kernel analyzed is `gdn_rowsplit_f32_kernel`, the production route. Loop
blocks are taken from the compiler's own loop annotations.

### 13.2 Result

LDS mnemonics in the whole kernel:

| Mnemonic | Count |
| --- | ---: |
| `ds_bpermute_b32` (cross-lane permute, not a memory access) | 231 |
| `ds_load_b128` | **48** |
| `ds_store_2addr_b32` | 32 |
| `ds_load_b32` | 12 |
| `ds_store_b64` | 7 |
| `ds_load_b64` | 6 |
| `ds_store_b32` | 1 |

**The 96 scalar LDS reads in the source are already emitted as 48 `ds_load_b128`
vector loads.** Only 12 scalar `ds_load_b32` remain in the whole kernel. A
hand-written `float4` version of the same loop would therefore not change the
generated code, and the candidate is closed before any edit. This is the second
case in this plan where a source-level reading of a loop predicted an
optimization the compiler had already performed; the first was the IQ4 decode in
section 11.

### 13.3 What the GDN loop actually spends

Instructions inside the kernel's loop blocks, 4,205 in total:

| Component | Count | Share |
| --- | ---: | ---: |
| FP arithmetic (`v_fmac_f32_e32` 581, `v_mul_f32_e32` 310, `v_add_f32_e32` 214, `v_sub_f32_e32` 105, `v_fma_f32` 60) | ~1,270 | 30 % |
| Scalar control and moves (`s_delay_alu` 562, `s_mov_b32` 389, `s_cmp_eq_u32` 186, `s_cbranch_scc0` 168) | ~1,305 | 31 % |
| Waits (`s_waitcnt`) | 242 | 6 % |
| Cross-lane permutes (`ds_bpermute_b32`, the `__shfl_xor_sync` reductions) | 183 | 4 % |
| LDS loads (48 `ds_load_b128`, 12 `ds_load_b32`, 6 `ds_load_b64`) | 66 | 2 % |
| Global loads | 60 | 1 % |

The scalar control and scheduling instructions are as numerous as the
floating-point work, and they are compiler-generated loop control and register
moves rather than source-level cost. The LDS access width is not a cost centre
at all.

### 13.4 Disposition

No change was made to the gated delta-net kernel. Its remaining structural cost
is the one recorded in section 10: 32 blocks for 20 workgroup processors with
two block slots each, which is 1.6 blocks per processor and about 3.2 waves per
SIMD, on a recurrence that is serial along the token axis. Neither the LDS
access width nor the source-level decode offers a lever, and the block-count
geometry is a launch-shape question rather than a kernel-internal one.

## 14. Occupancy beats operand prefetch: the direct test

Section 10.5.1 left the limiter as latency with 47 % stalled wave-cycles, and
section 7 left open which chain the stalls wait on. This section records the
direct test of the LDS operand latency hypothesis.

### 14.1 The change under test

In the prefetched wide dense route, the generated code issues the next token
fragment's A operand **after** the two WMMAs that consume the current one, so
the LDS read latency follows the matrix work instead of overlapping it. The
change moved that load **before** the WMMA chain, keeping two A operands live
instead of one. The operands, their order, and the accumulation order are
unchanged, so the result is bit-identical; only the issue point of the load
moves. It was gated behind a `YUUKA_WIDE_A_PREFETCH` build option.

Compiler resource report for the production Q4_K instantiation:

| Build | VGPR | waves/SIMD | VGPR spill |
| --- | ---: | ---: | ---: |
| Baseline | 185 | 8 | 0 |
| A-operand prefetch | 193 | **7** | 0 |

### 14.2 Result (measured)

`yuuka_prefill_sweep --wide-f16`, default arm, five samples per cell, median,
same tree, alternating builds:

| Cell | Baseline | A-prefetch | Delta |
| --- | ---: | ---: | ---: |
| Q5_K 2048→8192 | 2.395 ms (28.7 TF/s) | 3.080 ms (22.3 TF/s) | **+28.6 %** |
| Q4_K 2048→8192 | 2.222 ms (30.9 TF/s) | 2.715 ms (25.3 TF/s) | **+22.2 %** |
| IQ4_XS 2048→8192 | 2.345 ms (29.3 TF/s) | 2.784 ms (24.7 TF/s) | **+18.7 %** |
| Q6_K 4096→2048 | 1.302 ms (26.4 TF/s) | 1.569 ms (21.9 TF/s) | +20.5 % |
| BF16 2048→512 | 0.167 ms (25.7 TF/s) | 0.200 ms (21.4 TF/s) | +19.8 % |
| Q5_K 4096→2048 | 1.377 ms (25.0 TF/s) | 1.608 ms (21.4 TF/s) | +16.8 % |
| Q5_K 2048→4096 | 1.279 ms (26.9 TF/s) | 1.447 ms (23.7 TF/s) | +13.1 % |
| BF16 2048→8192 | 3.619 ms (19.0 TF/s) | 4.082 ms (16.8 TF/s) | +12.8 % |
| IQ4_XS 4096→2048 | 1.295 ms (26.5 TF/s) | 1.393 ms (24.7 TF/s) | +7.6 % |

**Every cell is slower, by 7.6 % to 28.6 %.** The change was reverted; the
kernel, the build option, and the CMake entry are back to their previous state.

### 14.3 What this establishes

1. **LDS operand latency is not attackable by prefetching at this occupancy.**
   Eight VGPR and one wave per SIMD cost more than the latency overlap returns,
   on every dtype and every measured shape.
2. **Occupancy is the binding constraint.** This is the first measurement in this
   plan that moved a cell by more than the noise band, and it moved it the wrong
   way, which is direct evidence that resident waves per SIMD are what limits the
   kernel.
3. **The remaining work is register reduction, not latency hiding.** Reaching
   9 waves per SIMD needs 170 VGPR or fewer and 10 needs 153 or fewer, against
   185 today. The approximate budget is 64 accumulator VGPR, 24 operand VGPR,
   16 weight-prefetch VGPR, 8 input-prefetch VGPR, and about 73 for addresses and
   temporaries. The weight and input prefetch registers and the operand fixup
   temporaries are the candidates; the accumulators are fixed by the tile.
4. **Lever 3 is closed in both directions.** Deeper prefetch loses (§14) and a
   smaller tile with more waves loses (§15). What remains is the LDS layout
   change of lever 2, which would remove the 27.8 % operand fixup and its
   temporaries at once, and which carries the silent-corruption risk recorded
   there.

## 15. Trading tile size for occupancy: also a loss

Section 14 moved occupancy down and lost. This section moves it up, which is the
other half of the test.

### 15.1 The change under test

The wide dense route takes a channel tile of 256 by default and 128 when the
caller asks for it. The two tiles have different resource footprints for the
same 128-token tile and 512 threads:

| Tile | LDS | VGPR | waves/SIMD |
| --- | ---: | ---: | ---: |
| 256 channels (production) | 49,152 B | 185 | 8 |
| 128 channels | 32,768 B | 136 | **10** |

The 128-channel tile therefore has 25 % more resident waves per SIMD, at the
cost of half the channel tile, which doubles the weight and activation requests
per output element. Both are cache-served on these shapes (§10.2), so the test
is close to a pure occupancy-versus-reuse trade. A `tile128` arm was added to
`bench/hip/prefill_sweep.cpp` so the comparison is reproducible; it is a bench
arm, not a production route.

### 15.2 Result (measured)

`yuuka_prefill_sweep --wide-f16`, five samples per cell, median, same tree:

| Cell | 256 channels (8 waves) | 128 channels (10 waves) | Delta |
| --- | ---: | ---: | ---: |
| IQ4_XS 2048→8192 | 2.396 ms (28.7 TF/s) | 3.121 ms (22.0 TF/s) | **+30.3 %** |
| Q5_K 2048→8192 | 2.461 ms (27.9 TF/s) | 2.616 ms (26.3 TF/s) | +6.3 % |
| Q4_K 2048→8192 | 2.246 ms (30.6 TF/s) | 2.375 ms (28.9 TF/s) | +5.7 % |
| Q5_K 4096→2048 | 1.377 ms (25.0 TF/s) | 1.396 ms (24.6 TF/s) | +1.4 % |

**The 128-channel tile is slower on every cell**, by 1.4 % to 30.3 %. The
production tile stays the default.

### 15.3 What this establishes

1. **Occupancy alone is not a lever.** 25 % more waves per SIMD does not
   compensate for half the channel tile, even though the extra weight and
   activation requests are cache-served on these shapes.
2. **The wide dense route is a local optimum along both axes.** Section 14 lost
   by moving occupancy down and this section loses by moving it up. The
   256-channel by 128-token tile at 8 waves per SIMD is the measured optimum of
   the two axes that were testable without a redesign.
3. **The operand reuse of the production tile is worth more than waves.** That
   is consistent with section 12: the 128 fixup instructions per K step are
   per operand fetch, so a tile that halves operand reuse pays the fixup twice
   as often per output element.
4. **Lever 2 is not feasible.** §16 compiles five different source
   constructions of the WMMA operand and all five produce an identical 461
   instruction loop body, so the 27.8 % operand fixup is emitted after the
   source has built the operand and is not source-addressable. Even if it were,
   the measured 0.2 % duration per 1 % instructions predicts about 5.6 %, which
   is below the noise floor that §11 already established.

## 16. Feasibility of lever 2: the operand fixup is not source-addressable

Section 12 identified the WMMA operand lane-order fixup as the largest single
component of the dense K loop at 27.8 %, and section 0 left it as the one
remaining lever. This section records the feasibility analysis.

### 16.1 Method

Five source-level constructions of the `DirectOperand` value were compiled for
the production Q4_K instantiation, and the K-loop body was counted from the
compiler's own loop annotations. `DirectOperand` is
`_Float16 __attribute__((ext_vector_type(16)))` and `DirectWords` is
`uint32_t __attribute__((ext_vector_type(8)))`, both 256 bits, so the baseline
`__builtin_bit_cast` is size-matched and is not a size error.

| Variant | Construction |
| --- | --- |
| V1 | baseline `__builtin_bit_cast(DirectOperand, DirectWords{...})` |
| V2 | 16 explicit `__ushort_as_half` element initializers |
| V3 | `__builtin_memcpy` from a `uint32_t[8]` array |
| V4 | `bit_cast` through a `uint4[2]` pair |
| V5 | two 128-bit `__builtin_memcpy` halves into the operand |

### 16.2 Result

**All five variants produce an identical K-loop body.**

| Variant | Loop instructions | per WMMA | `v_lshrrev_b32_e32` | `v_mov_b16_e64` | `ds_load_b128` | WMMA | `s_waitcnt` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V1 | 461 | 14.41 | 64 | 64 | 48 | 32 | 42 |
| V2 | 461 | 14.41 | 64 | 64 | 48 | 32 | 42 |
| V3 | 461 | 14.41 | 64 | 64 | 48 | 32 | 42 |
| V4 | 461 | 14.41 | 64 | 64 | 48 | 32 | 42 |
| V5 | 461 | 14.41 | 64 | 64 | 48 | 32 | 42 |

The 128 fixup instructions per K step are **insensitive to how the operand is
built**. They are emitted after the source has produced the operand, by the WMMA
operand path, so no source-level restructuring of `direct_operand` removes them.
An LDS layout change would change which data the fixup operates on, not whether
the compiler emits it.

### 16.3 Feasibility verdict

**Lever 2 is not feasible within this plan.**

1. The 27.8 % component is not source-addressable. Five constructions give
   identical code, so the removal path is a compiler flag, a backend change, or a
   different WMMA intrinsic arrangement, none of which is in scope here.
2. Even if it were removable, the measured instruction-count sensitivity in
   section 11.3 is about 0.2 % duration per 1 % instructions. Removing all 128
   instructions would predict about 5.6 %, and section 11 measured a 9 %
   reduction at no detectable gain. A kernel redesign cannot be justified by a
   predicted gain below the noise floor.
3. The other three levers are already closed: occupancy down loses (§14),
   occupancy up loses (§15), and bandwidth is not binding (§10.2).

### 16.4 Disposition of the dense path

The wide dense F16 route is at a measured optimum for this plan. Every lever was
tested and every one is closed:

| Lever | Test | Outcome |
| --- | --- | --- |
| Bandwidth (Q8 activation) | §10.2 | DRAM at 16 %, L2 hit 78 %; not binding |
| Instruction count, 9 % | §11 | Inside the noise band |
| Operand fixup, 27.8 % | §16 | Not source-addressable |
| Occupancy down | §14 | Every cell 8–29 % slower |
| Occupancy up | §15 | Every cell 1–30 % slower |
| Weight decode, 21.3 % | §11, §13 | Compiler already vectorized where it can |

**No further work on the wide dense route is justified by the measurements in
this plan.** A future attempt needs a different measurement, not a different
tile: the open question is what the 47 % stalled wave-cycles wait on, and the
counters this device exposes cannot separate the WMMA accumulator chain from the
operand fixup and the decode chain. That question is worth answering before any
new kernel work, and it needs counter support that gfx1151 does not currently
provide through `rocprofv3`.

## 16.5 The wait attribution gap was a counter-enumeration gap

The 28 % to 94 % of `SQ_WAIT_ANY` that sections 10.5 and 12 could not classify
was not a device limitation. `rocprofv3-avail list --pmc` exposes **469
counters** on gfx1151 and this plan had used about 30 of them. The classes that
close the gap all exist and are collectable together:

```bash
rocprofv3-avail pmc-check SQ_WAIT_ANY SQ_WAIT_BARRIER SQ_WAIT_DELAY_ALU SQ_WAIT_IFETCH
rocprofv3-avail pmc-check SQ_WAIT_CNT_ANY SQ_WAIT_CNT_LGKM SQ_WAIT_CNT_VMVS SQ_WAIT_INST_ANY
rocprofv3-avail pmc-check ALUStalledByLDS SQ_LDS_UNALIGNED_STALL SQ_WAIT_INST_LDS SQ_WAIT_INST_VALU
rocprofv3-avail pmc-check SPI_RA_WVLIM_STALL_CSN SPI_RA_RES_STALL_CSN SPI_RA_TMP_STALL_CSN SQ_WAVE32_INSTS
```

Measured on the production Q4_K 2048-to-8192 cell, 2048 rows, prefetch,
512 threads:

| Counter | Value | Share of `SQ_WAIT_ANY` |
| --- | ---: | ---: |
| `SQ_WAIT_ANY` | 1,884,403,956 | 100.0 % |
| `SQ_WAIT_INST_ANY` | 1,455,848,442 | 77.3 % |
| `SQ_WAIT_INST_VALU` | 1,330,987,362 | **70.6 %** |
| `SQ_WAIT_INST_LDS` | 67,185,482 | 3.6 % |
| `SQ_WAIT_CNT_ANY` | 588,362,931 | 31.2 % |
| `SQ_WAIT_CNT_VMVS` (vector memory) | 366,695,035 | **19.5 %** |
| `SQ_WAIT_CNT_LGKM` (LDS/GDS) | 221,597,012 | **11.8 %** |
| `SQ_WAIT_BARRIER` | 429,422,196 | **22.8 %** |
| `SQ_WAIT_DELAY_ALU` | 44,061,745 | 2.3 % |
| `SQ_WAIT_IFETCH` | 3,896,861 | 0.2 % |
| `ALUStalledByLDS` | 1 | ~0 % |
| `SQ_LDS_UNALIGNED_STALL` | 0 | 0 % |
| `SPI_RA_WVLIM_STALL_CSN` | 0 | 0 % |

The sub-counters overlap, because a wave can be waiting on more than one thing,
so they sum past 100 %. What they establish:

1. **Barrier waits are 22.8 % of all waits**, the second-largest single class.
   Sections 10.5 and 12 had guessed this as the unclassified remainder; it is
   now measured. The two `__syncthreads()` per K step are a first-order cost.
2. **Vector-memory waits are 19.5 %**, larger than LDS waits at 11.8 %. The
   global prefetch of the next stage's weights and activations is not fully
   hidden by 8 waves per SIMD. This is a new finding: the earlier analysis
   attributed the memory component to LDS.
3. **`ALUStalledByLDS` is zero**, so the 70.6 % VALU waits are not caused by LDS
   throughput or bank conflicts.
4. **`SPI_RA_WVLIM_STALL_CSN` is zero**, so the kernel is not stalled on wave
   slots. Occupancy is not limiting dispatch, which is consistent with section
   15's finding that more waves do not help.

The remaining gap is inside `SQ_WAIT_INST_VALU` at 70.6 %: the WMMA accumulator
chain, the operand lane-order fixup, and the weight decode are all VALU-class and
no counter separates them. Closing that needs ablation variants, which section
16.6 describes.

## 16.6 PC sampling is not available on gfx1151

The one measurement that could separate the WMMA accumulator chain, the operand
fixup, and the decode chain inside the 72 % VALU share of the dense route's
stalls is instruction-level sampling. It is not available on this device:

```
$ rocprofv3-avail list --pc-sampling
Agents supporting PC Sampling
                          # empty

$ rocprofv3 --pc-sampling-beta-enabled --pc-sampling-method stochastic \
    --pc-sampling-unit instructions --pc-sampling-interval 1000 --kernel-trace ...
E tool.cpp:2508] Given PC sampling configuration is not supported on any of the
  agents. See supported configurations with 'rocprofv3-avail info --pc-sampling'
```

**The stall attribution in section 7 cannot be answered with the tooling this
device exposes.** `SQ_WAIT_INST_VALU`, `SQ_WAIT_INST_VMEM`, and
`SQ_WAIT_INST_LDS` are the only wait classes available, `SQ_INST_LEVEL_LDS` and
`SQ_INST_LEVEL_SMEM` report zero, `LDSBankConflict` reports zero, and
`SQ_WAVE32_VALU` is not a valid counter name. Any further work on the dense
route needs a different measurement capability, not a different tile.

## 17. QSA union ratio: the four-row packing is optimal

Section 12 left the sparse QSA union ratio unmeasured, with an efficiency bound
of 25 % to 100 %. This section records the measurement.

### 17.1 Method

```bash
MODEL=.../Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
PLE=.../Qwen4-35B-A3B-ngram-Q8_0.gguf
YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
YUUKA_QWEN4_PROFILE_ROWS=2048 YUUKA_QWEN4_PROFILE_PREFIX=2048,4096,8192 \
LD_LIBRARY_PATH=$PWD/build go test -tags hip,profile -run '^$' \
  -bench BenchmarkRealQwen4QSAUnion -benchtime=1x -v ./engine/gpu/qwen4exp
```

The benchmark reports `|union(rows)| / (R * budget)` per group of R consecutive
rows. Model metadata confirms `indexer.top_k = 2048` and `compress_ratios = 4`
on the ten QSA layers, so **budget = 512 blocks**, which matches the record in
[kernels.md](../kernels.md). The benchmark requires `prefix >= rows`; a prefix
below the row count panics on a negative slice.

### 17.2 Result (measured)

| prefix | rows | union4 mean | p10 | p50 | p90 | union2 mean |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 2048 | 0.125 | 0.025 | 0.125 | 0.225 | 0.250 |
| 4096 | 2048 | 0.318 | 0.268 | 0.315 | 0.372 | 0.558 |
| 8192 | 2048 | 0.429 | 0.343 | 0.438 | 0.501 | 0.639 |

Per-layer union4 at prefix 8192 ranges from 0.336 (layer 19) to 0.493
(layer 3) across the ten QSA layers.

### 17.3 What this establishes

Executed block passes for four rows, with budget 512:

| Packing | prefix 2048 | prefix 4096 | prefix 8192 |
| --- | ---: | ---: | ---: |
| 4 rows (current) | 256 | 1,302 | **879** |
| 2 rows | 512 | 2,288 | 1,308 |
| 1 row | 1,024 | 2,048 | 2,048 |

**The current four-row packing executes the fewest block passes at every
measured depth**, so no packing change is justified. The 58 % efficiency figure
at prefix 8192 is the price of sharing, not waste: one-row packing is 100 %
efficient but executes 2.3 times more passes.

This closes the open question in section 12 and confirms the current route.

## 18. Gated delta-net: block-count limited, and the fix is blocked

### 18.1 Measured counters

`yuuka_prefill_sweep --gdn`, row-split route, M=2048, under `rocprofv3`:

| Quantity | Value |
| --- | ---: |
| Grid | 32 blocks x 256 threads |
| VGPR | 176 |
| Static LDS | 24,576 B |
| `MeanOccupancyPerCU` | **6.1** |
| `OccupancyPercent` | 19.0 |
| `SQ_WAVES` | 256 |
| `SQ_WAIT_ANY` | 248,067,931 |
| VALU share of waits | **8.1 %** |
| `L2CacheHit` | **26.5 %** |
| `MemUnitBusy` | 44.7 % |

**The kernel runs at about 3.05 waves per SIMD against the 8.7 its 176 VGPR
allow.** The limit is the block count, not registers or LDS: 32 blocks over 20
workgroup processors is 1.6 blocks each, which is 1.6 x 8 waves over 4 SIMDs.
LDS would allow 5.3 blocks per processor and registers 8.7 waves per SIMD, so
both are far from binding. `SQ_WAIT_ANY` is about 73 % of resident wave-cycles,
and unlike the dense route only 8.1 % of those waits are VALU; the L2 hit rate is
26.5 % against the dense route's 78.3 %.

The gated delta-net is therefore the most latency-exposed kernel measured in
this plan, and the only one whose limit is visible in the launch geometry.

### 18.2 The column split is blocked by the gated RMSNorm

The obvious fix is to split each value head's 128 columns across two blocks,
which would give 64 blocks, about 6.1 waves per SIMD, and would halve the
per-block LDS from 24,576 B to about 16,960 B. Columns are independent in the
recurrence, so the recurrence arithmetic would be bit-identical.

**The epilogue prevents it.** The gated RMSNorm sums over the full state width
inside the block:

```cpp
for (int d = lane; d < state; d += 32) sum += orow[d] * orow[d];
sum = warp_reduce_sum(sum);
const float scale = rsqrtf(sum / static_cast<float>(state) + eps);
for (int d = lane; d < state; d += 32)
    out[base + d] = orow[d] * (scale * s_norm[d] * gate_activation(zrow[d], mode));
```

A block that owns 64 of the 128 columns cannot compute `sum`. The split would
need a second pass for the normalization, which adds a global round trip of the
un-normalized rows, doubles the q/k reads, adds a launch per layer, and moves
the normalization to a different kernel where the current warp reduction order
over 128 columns would have to be reproduced bit for bit.

### 18.3 Disposition

Estimated gross gain from doubling the waves is 19 ms to 24 ms of the 68.9 ms
bucket. The two-pass cost is about 2 GB of extra q/k reads and about 1 GB of
extra round trip, which is 8 ms to 12 ms at the measured read ceiling, plus a
per-layer launch and a numerical-equivalence risk on the normalization order.
The net is 7 ms to 12 ms, which is 1 % to 1.5 % of prefill, for a two-kernel
redesign. **Not attempted.**

## 19. Applied: the qwen4exp default prefill chunk

This is the one change from this plan that landed, because it is a measured
default rather than a kernel change.

### 19.1 Measurement (GSQ checkpoint)

`yuuka bench`, one warmup and three timed repetitions, alternating chunk values:

| Prompt | Chunk 512 p50 | Chunk 2048 p50 | Delta |
| ---: | ---: | ---: | ---: |
| 2048 | 0.809 s / 0.813 s | 0.714 s / 0.717 s | **-11.8 %** |
| 8192 | 3.533 s | 3.144 s | **-11.0 %** |

### 19.2 Change

`modelload.RecommendedQwen4ExpPrefillChunk` selects 2048 on `gfx1151` from 1024
prompt tokens upward, and `modelload.NewHIPRuntime` applies it to the `qwen4exp`
HIP runtime when `--chunk-size` is not explicit. Below 1024 tokens the fallback
is kept, because a submission is `min(chunk, remaining prompt)` and the larger
value would only reserve a 2048-row workspace.

Verified on the same tree: the default at prompt 2048 moved from `0.814 s`
(2515 tok/s) to `0.715 s` (2863 tok/s), prompt 128 and 512 are unchanged at
`0.103 s` and `0.215 s`, and an explicit `--chunk-size 512` still selects the
512-row route at `0.815 s`. `go build ./...`, `go build -tags hip ./...`,
`go vet`, and `go test ./internal/modelload/... ./cmd/yuuka/...` pass.

### 19.3 Defect found while wiring it

`NewHIPRuntime` passed `l.Arch` to `RecommendedPrefillChunk`, but `l.Arch` is
the GGUF `general.architecture` string, not a GPU architecture. The `gfx1151`
test in that function therefore never matched on the CLI path, so the measured
1024-row `qwen35` rule was inert there. The new `qwen4exp` branch uses
`runtime.DeviceArchitecture()`, which is the device `GCNArch`. The `qwen35`
branch is left unchanged: correcting it would change that model's default chunk
and needs its own measurement. Recorded in [serving.md](../serving.md).

## 20. Real MoE routing histograms: the tile economy measured

Section 12 derived the `100/live` decode law from the source but had no measured
`live` distribution. `BenchmarkRealQwen4MoECounts` captures the checkpoint's real
per-layer routing histograms, so the distribution is now measured.

### 20.1 Method

```bash
YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
YUUKA_QWEN4_COUNTS_DIR=/tmp/opencode/moe-counts \
LD_LIBRARY_PATH=$PWD/build go test -tags hip,profile -run '^$' \
  -bench BenchmarkRealQwen4MoECounts -benchtime=1x -v ./engine/gpu/qwen4exp
```

For each expert count `c`, the padded bucket is `ceil(c/16)*16`, the tile count is
`ceil(padded/128)`, and a tile's `live` is `ceil(take/16)` for its `take` padded
rows. The decode cost per WMMA is `100/live`.

### 20.2 Result (measured, 40 layers)

| Quantity | 128 rows | 512 rows | 2048 rows |
| --- | ---: | ---: | ---: |
| Active experts per layer (mean / max) | 78.8 / 111 | 91.7 / 127 | 99.5 / 146 |
| Work tiles per layer (mean / max) | 78.8 / 111 | 104.1 / 138 | 199.1 / 240 |
| Real assignments per layer | 998 | 3,994 | 15,974 |
| Padded rows per layer | 1,837 | 4,918 | 16,931 |
| **Padding waste** | **84.0 %** | **23.2 %** | **6.0 %** |
| Tiles at `live = 1` | **76.6 %** | 51.2 % | 25.9 % |
| Tiles at `live = 8` | 0.5 % | 14.3 % | 52.2 % |
| **Tile-weighted mean decode cost** | **85.8 VALU/WMMA** | 64.0 | **39.0** |

The 2048-row active-expert range matches the 64 to 145 recorded in the owning
report.

### 20.3 What this establishes

1. **The padding waste is a short-prompt problem.** At 2048 rows it is 6.0 %, at
   512 rows 23.2 %, and at 128 rows **84.0 %**: the routed-expert path executes
   1,837 padded rows per layer to serve 998 real assignments. Half the active
   experts hold one or two assignments and each still costs a 16-row subtile.
2. **The `100/live` law is real and steep.** The tile-weighted mean decode cost
   is 85.8 VALU per WMMA at 128 rows against 39.0 at 2048 rows, so a short
   prompt pays 2.2 times the decode cost per matrix instruction. This is a
   measured explanation for the 128-token cell's lower rate.
3. **The 2048-row long tail is inherent, not wasteful.** 25.9 % of the tiles come
   from experts with at most 16 assignments, but those experts hold only about
   2.6 % of the assignments. Each still costs one full 1.2 MB weight decode,
   because there is no cross-tile weight reuse. That is a property of top-8 of
   256 routing with a 128-row tile, not something a tile change removes.

### 20.4 Disposition

The 2048-row cell, which is this plan's target, has 6.0 % padding waste and
52.2 % full tiles, so no tile change is justified there. The short-prompt cells
have a measured 23 % to 84 % padding waste, and a route with a smaller bucket
granularity than the 16-row WMMA subtile would address it. That is outside this
plan's 2048-token scope and would need its own measurement, because the
128-token cell is also weight-read bound.

## 21. Hyper-connection block rows: the first A/B of a documented bound

The 512-row hyper-connection block is documented as a cache-residency choice and
had no A/B measurement. This section adds the override, measures it, and leaves
the default in place.

### 21.1 The override

`HCTuning.ReduceBlock` already capped the fused reduce/combine block, but
`qwen4HCMixTile` had no override, and neither could be set from a harness after
the measurement environment variables were retired. Added:

- `HCTuning.MixTileRows`, validated non-negative, honouring zero as the default
  tile, following the `ReduceBlock` pattern.
- `qwen4HCMixTileRows(rows, limit)` as the shared splitter and
  `(*Qwen4Model).qwen4MixTile` as the override-aware entry point, used by both
  `qwen4ReduceCombineTile` and `addQwen4PrefillHCMixAfterUpdate`.
- `YUUKA_QWEN4_HC_MIX_TILE_ROWS` in the test-only harness parser, classified in
  `internal/config` as a test-only variable.

A defect was introduced and fixed during this change: an edit replaced the
`return qwen4HCMixTile(rows)` at the end of the new `qwen4MixTile` instead of
the one in `qwen4ReduceCombineTile`, so the default path recursed into itself
and the baseline run died with a stack overflow. The non-zero override paths
were unaffected, which is why the first two A/B runs appeared to succeed. The
corrected tree passes `go test ./...`, `go vet ./...`,
`go vet -tags hip ./...`, and `go test -tags hip -short ./engine/gpu/...
./backend/hip ./internal/modelload ./internal/config`.

### 21.2 Result (measured, 2048 rows, two alternating rounds per configuration)

`BenchmarkRealQwen4GPUAttribution`, `YUUKA_QWEN4_PROFILE_ROWS=2048`, fast route.

| Configuration | Plan ops | Wall ms (round 1 / 2) | `hc` ms | `hc_up_read_mix_q8` ms | `moe_reduce_hc_combine_q8` ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 / 512 (default) | 1617 | 722.72 / 726.29 | 41.8 | **45.2** | 51.8 |
| 256 / 256 | 2541 | 751.48 / 752.35 | 44.6 | 47.1 | 56.0 |
| 1024 / 1024 | 1155 | 729.77 / 735.13 | 36.6 | 76.3 | 44.4 |
| **2048 / 2048** | 924 | **713.81 / 714.81** | 38.6 | 63.2 | 45.2 |
| mix 512 / reduce 2048 | 1275 | 719.98 / 724.56 | 41.7 | 54.3 | 45.2 |
| mix 512 / reduce 1024 | 1389 | 726.32 / 729.49 | 41.8 | 60.2 | 44.2 |
| mix 1024 / reduce 512 | 1383 | 739.75 / 739.87 | 36.4 | 61.9 | 51.8 |

The default plan-op count of 1617 matches the count recorded in
[qwen4exp-prefill-performance.md](qwen4exp-prefill-performance.md).

Findings:

1. **The two loops move in opposite directions.** A larger block helps `hc`
   (41.8 to 38.6 ms) and `moe_reduce_hc_combine_q8` (51.8 to 45.2 ms) but hurts
   `hc_up_read_mix_q8` (45.2 to 63.2 ms, +40 %). No single block size wins every
   bucket.
2. **The best configuration is 2048 / 2048 at about -1.6 % wall** against the
   five baseline runs, whose mean is 725.8 ms. The two 2048 runs agree to 1.0 ms
   while the baseline runs span 722.7 to 731.6 ms, so the delta is about 1.3
   times the baseline spread.
3. **A mixed configuration does not recover the best of both.** Keeping the mix
   tile at 512 and raising only the reduce block gives -0.85 %, less than the
   uniform 2048 configuration.

### 21.3 Disposition

**The default stays at 512.** The measured gain is 1.6 % at one row count, it is
only 1.3 times the baseline spread, the largest hyper-connection bucket
regresses 40 % under the winning configuration, and the 512 bound is a
documented cache-residency decision whose rationale the measurement does not
refute at other row counts. Overturning it needs a measurement across the row
counts a raised row cap would reach, not one cell.

The override stays in the tree as a measurement option, which is what made this
A/B possible at all.

## 22. Hyper-connection residual in F16: measured, not worth the numerical cost

The 4-stream residual is 32 KiB per row in FP32 and is read and written once
per sublayer, so storing it in F16 would halve the largest hyper-connection
traffic term. This section measures what that would actually buy.

### 22.1 Method

The residual's DRAM cost cannot be measured on the Go attribution benchmark,
because `rocprofv3` does not flush its database for a Go process. The isolated
`yuuka_prefill_sweep --hc-mix` harness measures the same kernel:

```bash
LD_LIBRARY_PATH=$PWD/build rocprofv3 \
  --pmc GCEA_RDRAM_SIZE_REQ_sum GCEA_WDRAM_SIZE_REQ_sum \
        GL2C_EA_RDREQ_DRAM_sum GL2C_EA_WRREQ_DRAM_sum L2CacheHit \
  --kernel-trace -o hcmix -d OUT --output-format csv \
  -- ./build/yuuka_prefill_sweep --hc-mix
```

### 22.2 Result (measured)

`hc_up_read_mix_q8` at 2048 rows:

| Quantity | Value |
| --- | ---: |
| Duration | 816 µs |
| DRAM read | **59.0 MB** |
| DRAM write | 8.2 MB |
| `L2CacheHit` | 51.3 % |
| Read rate | 72.3 GB/s, **30 % of the 241.78 GB/s ceiling** |

The requested volume from the traffic model is about 85 MB, of which the FP32
residual read is 67.1 MB. The measured 59.0 MB says the residual read is almost
entirely DRAM traffic **in the isolated harness**, where nothing keeps the
residual warm.

In the real pipeline the same kernel costs 45.2 ms for 80 calls, which is
0.565 ms per call against 0.816 ms isolated. The real pipeline is 31 % faster,
so cache serves roughly 18 MB of the residual and the real DRAM read is about
40.9 MB per call. That is consistent with section 21, where a 2048-row block
(residual block 67 MB, far past the 32 MiB last-level cache) made this bucket
40 % slower.

### 22.3 Why the change is not worth making

1. **The kernel is not bandwidth bound.** 72.3 GB/s is 30 % of the measured read
   ceiling. Halving the DRAM traffic does not halve the time, so the realistic
   gain is a fraction of the 22.6 ms that a pure bandwidth model would predict,
   which is roughly 5 ms to 9 ms, or 0.7 % to 1.2 % of prefill.
2. **The numerical cost is large and structural.** The residual is the highway
   that carries state across all 80 sublayer updates. Storing it in F16 puts 80
   sequential round-to-nearest steps on that highway. With an 11-bit mantissa the
   per-step relative error is about 2.4e-4, and a random walk over 80 steps
   gives about 2.2e-3. The fast route's logit cosine is already recorded as
   0.988144 to 0.997384 against an unmet 0.999 criterion, so a change of that
   size is likely to move the band rather than close it.
3. **No cheaper variant exists.** Storing the residual in FP32 and giving the mix
   an F16 copy adds a write and does not reduce traffic; BF16 has a shorter
   mantissa than F16 and is worse.

### 22.4 Disposition

**Not implemented.** A 0.7 % to 1.2 % predicted gain does not justify 80
sequential reduced-precision roundings on the residual highway while the
fast-route cosine criterion is already unmet. The measurement is recorded so a
future attempt starts from the measured 59.0 MB isolated and 40.9 MB in-pipeline
residual read rather than from the 85 MB request model.

## 23. Ablation A4: the vector-memory waits are not a transaction-count problem

Section 16.5 measured 19.5 % of the dense route's waits on the vector-memory
counter, larger than the 11.8 % on the LDS counter. This section tests whether
that is a transaction-count problem.

### 23.1 What the disassembly shows

Global loads in the production Q4_K K loop, by position relative to the 32 WMMA
instructions:

| Position | Loads |
| --- | --- |
| Before the WMMA block | 2 x `global_load_b128` (the activation prefetch, `kPer = 2`) |
| After the WMMA block | 2 x `global_load_b128` (weight `qs`), 1 x `global_load_b32`, 3 x `global_load_d16_u8` / `global_load_d16_hi_u8` (the Q4_K header) |

Two observations. First, **the whole weight prefetch is issued after the WMMA
chain**, so the `sched_barrier(0)` did not keep it ahead; this is exactly the
failure mode the source comment warns about. Second, the Q4_K header decode
costs five narrow transactions per span: two f16 reads plus up to three
single-byte reads for the 6-bit scale and minimum.

### 23.2 The change under test

`decode_span`'s Q4_K branch was rewritten to load the 4-byte header as one
dword and the 12-byte scale area as three dwords, extracting the 6-bit scale and
minimum from registers. The 144-byte block and every row stride are multiples of
four, so the loads are aligned, and the existing `uint4` load of `qs` already
assumes stronger alignment. The extracted bytes are the same, so the decoded
halves are unchanged.

Generated code: `global_load_d16_u8` and `global_load_d16_hi_u8` drop from 3 to
0, the loop body from 461 to 455 instructions, and the total vector-memory
transactions from about 10 to 5. All six relevant native tests pass
(`hip_gemm_f16_correctness`, `hip_gemm_f16_tile_invariance`, `hip_prefill_wmma`,
`hip_prefill_mmq`, `hip_prefill_blas_bf16`, `hip_iq_moe_mmq_correctness`).

### 23.3 Result (measured)

| Quantity | Before | After |
| --- | ---: | ---: |
| Duration, Q4_K 2048 to 8192 | 2,160 µs | 2,180 µs |
| Sweep median, same cell | 2.222 to 2.294 ms | 2.248 ms |
| `SQ_WAIT_ANY` | 1,884,403,956 | 1,892,236,343 |
| `SQ_WAIT_CNT_VMVS` | 366,695,035 (19.5 %) | 365,935,221 (**19.3 %**) |
| `SQ_WAIT_CNT_LGKM` | 221,597,012 (11.8 %) | 222,914,502 (11.8 %) |
| `SQ_WAIT_BARRIER` | 429,422,196 (22.8 %) | 431,789,636 (22.8 %) |

**Halving the vector-memory transactions changed nothing.** The 19.3 % wait
share is unchanged and the duration is inside the run-to-run spread. The change
was reverted.

### 23.4 What this establishes

1. **The vector-memory wait is a latency-placement problem, not a
   transaction-count problem.** Five narrow loads removed and the wait share
   moved by 0.2 percentage points.
2. **The placement is the remaining lever, and it is register-bound.** The
   weight prefetch sits after the WMMA chain because the prefetch registers hold
   one stage: moving the loads earlier would need a second prefetch buffer,
   which is 24 more VGPR on a kernel that is already at the 192 VGPR boundary
   for 8 waves per SIMD. Sections 14 and 15 already measured that crossing the
   boundary loses.
3. **Ablation works as a method.** It separated a transaction-count hypothesis
   from a latency hypothesis in one build-and-measure cycle, which no counter
   on this device can do. The remaining ablations in section 16.5's list are
   worth running for the same reason: a constant-weight decode isolates the
   decode chain, and a broken accumulator dependency isolates the WMMA chain,
   both inside the 70.6 % VALU share that no counter separates.

## 24. Ablations A1 to A3: the waits overlap, so no single wait source is the limiter

Section 16.5 left the 70.6 % `SQ_WAIT_INST_VALU` share unsplit between the WMMA
accumulator chain, the operand lane-order fixup, and the weight decode. No
counter separates them, so this section separates them by ablation. Each variant
is a temporary kernel copy, measured with `yuuka_prefill_sweep --wide-f16`, and
reverted; no production code changed.

### 24.1 A1a: decode arithmetic removed, every load kept

`decode_span`'s Q4_K branch was rewritten to consume the header loads and the
`qs` loads but replace the nibble extract, int-to-float, scale multiply, minimum
subtract, and half pack with a trivial XOR pass-through. Memory traffic is
unchanged; only the decode chain is removed.

| Quantity | Baseline | A1a |
| --- | ---: | ---: |
| K-loop instructions | 461 | **363** (-21.3 %) |
| `v_cvt_f32_ubyte0_e32` | 34 | 0 |
| `v_bfe_u32` | 32 | 0 |
| `v_fma_mixlo/hi_f16` | 32 | 0 |
| Duration, profiled | 2,160 µs | **2,005 µs** (-7.2 %) |
| Sweep median | 2.25 ms | **1.994 ms** (-11.4 %) |
| `SQ_WAIT_ANY` | 1,884,403,956 | 1,887,585,341 (+0.2 %) |
| `SQ_WAIT_INST_VALU` | 1,330,987,362 | 1,206,322,404 (**-9.4 %**) |
| `SQ_WAIT_BARRIER` | 429,422,196 | 327,818,645 (**-23.7 %**) |
| `SQ_WAIT_CNT_VMVS` | 366,695,035 | 466,463,493 (**+27.2 %**) |

**The decode chain is worth 7 % to 11 % of the Q4_K cell.** The 98 removed
instructions are exactly the decode instructions counted in section 12.

### 24.2 A2: the WMMA accumulator chain is excluded arithmetically

The wave owns 8 accumulator chains and each takes 4 sequential WMMAs per K step.
With 512 CTAs over 40 resident slots, a CTA's K step has about 15,293 cycles at
2.9 GHz. A 4-deep chain at a 60-cycle WMMA latency needs about 240 cycles. The
margin is **64x**, so the accumulator chain cannot be the limiter and no build
was spent on it.

### 24.3 A3: one of the two barriers removed

The trailing `__syncthreads()` of the K loop was removed. The output is a data
race and is wrong; the measurement is the timing cost of the barrier.

| Quantity | Baseline | A3 |
| --- | ---: | ---: |
| Duration, profiled | 2,160 µs | **2,107 µs** (-2.5 %) |
| Sweep median | 2.25 ms | 2.200 ms (-2.2 %) |
| `SQ_WAIT_ANY` | 1,884,403,956 | 1,642,892,277 (-12.8 %) |
| `SQ_WAIT_BARRIER` | 429,422,196 | 279,691,979 (**-35.0 %**) |
| `SQ_WAIT_INST_VALU` | 1,330,987,362 | 1,512,608,078 (**+13.6 %**) |

**Halving the barriers removed 35 % of the barrier waits and bought 2.5 % of the
time.**

### 24.4 The unifying result

| Ablation | Removed | Time gained | Share of the removed wait |
| --- | --- | ---: | ---: |
| A1a | decode chain, 21.3 % of instructions | 7 % to 11 % | about half |
| A3 | half the barriers, 35 % of barrier waits | 2.5 % | about one fourteenth |

**The wait sources overlap.** Removing one exposes the next: A1a cut the VALU
and barrier waits but raised the vector-memory waits by 27 %, and A3 cut the
barrier waits but raised the VALU waits by 14 %. `SQ_WAIT_ANY` is nearly
unchanged in A1a even though the duration fell 7 %.

That is the explanation for every negative result in this plan:

- Section 11 removed 9 % of the instructions and measured no gain, because the
  removed work was not on the critical path.
- Section 23 halved the vector-memory transactions and measured no gain, because
  the wait is latency placement, not transaction count.
- Section 14 lost by deepening the prefetch, because the occupancy cost of eight
  VGPR outweighed the latency it hid.
- Section 21 gained 1.6 % from a block-size change for the same reason.

### 24.5 What this means for further work

A single-source fix cannot pay. Removing the decode chain, the largest
instruction component after the operand fixup, is worth 7 % to 11 % and it is
not a change this plan can make: the decode is required for correctness, and
section 11 showed a source-level rewrite of it changes nothing.

The only lever that attacks several wait sources at once is **latency-hiding
capacity**, that is resident waves, and that is register-bound at 192 VGPR for
8 waves per SIMD with the measured 8.3-wave VGPR limit and 10.7-wave LDS limit.
Sections 14 and 15 measured both directions of that trade and both lost.

**The wide dense route's 47 % to 56 % of the calibrated ceiling is therefore
accounted for, and no remaining change in this plan can close it.** Further
progress needs a tile whose register footprint is small enough to reach 12 waves
per SIMD, which is 128 VGPR, against the 64 accumulator and 24 operand registers
the current tile needs.
