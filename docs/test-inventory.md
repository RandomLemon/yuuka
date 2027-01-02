# Test Inventory (Historical Changelog)

This document preserves the per-test inventory previously embedded in
[testing.md](testing.md). It is a maintenance changelog for test coverage and
fixture evidence, not a correctness contract; the current correctness strategy,
tolerance policy, benchmark protocol, and regression gates live in
[testing.md](testing.md).

### 3.4 Model and execution tests

Real-model tests are opt-in and cover:

- GGUF loading and tokenizer golden IDs;
- greedy golden token sequences and determinism;
- logits tolerance against a llama.cpp CPU reference;
- layer-by-layer hidden-state comparison between CPU and HIP;
- the paged HIP executor, the KV formats, and long-context split-key attention;
- speculative decoding against the plain greedy path, including the real-model
  MTP loop at draft depths 2 and 3, a diverse-prompt partial-acceptance depth
  2/3/4 sweep plus adaptive diverse prompt, and the adaptive depth controller
  (`TestRealQwen4MTPMatchesGreedy`, production fast prefill by default and the
  tier-1 arm with `YUUKA_QWEN4_FAST_NUMERICS=0`), and the opt-in real serving
  MTP comparison covering a fresh prompt, an exact prefix hit, and a suffix
  prompt sharing the cached prefix (`TestRealQwen4MTPGPUServingMatchesPlain`);
  the tiny fixtures
  cover the batched MTP
  draft-KV prefill at chunk and one-row tails
  (`TestQwen4MTPPrefillChunksMatchCPU`), plain-prefill logit parity of the MTP
  prompt target plan (`TestQwen4MTPPrefillLogitsMatchPlain`), the device
  draft token chain against the synchronous draft path
  (`TestQwen4MTPDraftChainMatchesSync`), the captured draft-step graph with
  device token/position chaining and its upload-failure fallback
  (`TestQwen4MTPDraftGraphMatchesDirect`, `TestQwen4MTPDraftGraphFallback`),
  the incremental serving prefill/cycle contract
  (`TestQwen4MTPIncrementalCycleMatchesDecode`) and the expected-anchor
  cross-validation and restore behavior
  (`TestQwen4MTPCycleAnchorValidation`), the cycle-path adaptive depth
  controller and ceiling semantics
  (`TestQwen4MTPIncrementalCycleAdaptiveDepth`), the model/session MTP byte
  accounting agreement (`TestQwen4MTPByteAccountingMatchesSession`), the
  post-cycle draft state
  against a fresh CPU replay (`TestQwen4MTPCycleStateMatchesCPU`), and the
  prompt-boundary MTP prefix snapshot readiness/restore checks
  (`TestQwen4MTPPrefixSnapshotReadiness`), while the
  native `hip_hc_correctness` suite checks the `HC_CONCAT` layout and validation
  and `hip_plan_validation` plus `TestGraphDynamicAdvance` cover the ABI 36
  `DYNAMIC_ADVANCE` op. The small-batch verify
  route is pinned by `TestSelectVerifyStreamingPath`,
  `TestSelectQwen4VerifyRoutePath`, and `TestQwen4MTPVerifyRouteTable` (which
  also checks the eight-row verify plan keeps the pair fusion); the
  native small-row cases cover the multi-row packed-span LM head
  (`hip_prefill_blas_bf16`), the multi-row selected MoE route and four-row down
  tile (`hip_moe_correctness`, `hip_iq_moe_correctness`,
  `hip_plan_validation`), the multi-row pair bitwise equality and row-block
  validation (`TestDenseFormats` `pair_rows`, `TestDenseFormatsVerifyRows` for
  rows 5/6/10/11/16 pair forms, `hip_plan_validation` allowing rows 1..16 and
  rejecting 17), and the
  small-row fused hyper-connection norm/inject (`hip_hc_correctness`). The
  adaptive controller's acceptance gate, depth-4 probe hold, context-gated
  depth-2 probe, and measured cycle-rate comparison are pinned by
  `TestQwen4MTPDepthController`. The engine MTP path is covered by the scripted
  `TestSpeculativeMTPEmitsAndStops`,
  `TestSpeculativeDisableMTPFallsBackToLookup`, and
  `TestSpeculativeMTPCapacityLimits` tests and the tiny-GPU
  `TestQwen4MTPEngineMatchesGreedy`; serving MTP is covered by the fake-backend
  manager/task tests (`TestServingMTPMatchesPlain`,
  `TestServingMTPPrefixSuffix`,
  `TestServingMTPInterleavedAndSmallBudget`,
  `TestServingMTPValidationAndCancellation`, draft/accept result and aggregate
  metrics assertions) and the HIP tiny-fixture tests
  (`TestQwen4MTPGPUServingMatchesPlain`,
  `TestQwen4MTPGPUServingPrefixAndBudget`,
  `TestQwen4MTPGPUServingPrefixReuse`,
  `TestQwen4MTPGPUServingCancellationAndSampler`), plus the real-checkpoint
  prefix/suffix parity in `TestRealQwen4MTPGPUServingMatchesPlain`; the compact
  MoE router's ascending, replay-identical assignment order is pinned by
  `hip_moe_correctness`, which also covers the 16-row-padded buckets, padding
  rows marked -1/0, the occupied F16 work-tile descriptor list, and the legacy
  scatter A/B arm;
- chunked prefill, including partial final chunks and decode after prefill;
- the `qwen35moe` CPU reference and HIP decoder, including the routed and shared
  expert paths and the IQ codebooks;
- the tiny fixtures on both CPU and HIP paths, which run without a model file.

Real-model chunked prefill is gated on behavior: the CPU top-1 token and a
documented logit bound, not a tight logit equality. The device prefill path and
the CPU reference use different arithmetic, and the MoE router is sensitive to
hidden-state drift.

Set `YUUKA_TEST_QWEN4_MODEL` to the first Flash-Next GGUF shard and run
`go test -v -run '^TestRealQwen4ExpCPUAlignment$' ./model/qwen4exp` for the
CPU reference check. The test-only oracle uses a built `strix-llama.cpp`
checkout at `~/strix-llama.cpp` or `YUUKA_TEST_LLAMA_ROOT`. It compares raw
token IDs with F16 KV, reports native GGML error, and checks logits and every
layer residual under matched FP32 activation precision. The matched run uses
GGML's row decoders and graph with FP32 products for packed weights.

For the HIP runtime, run `go test -v -tags hip ./engine/gpu/qwen4exp -run '^TestQwen4'`
on gfx1151 for synthetic layer traces, graph replay, snapshots, copy-on-write,
and the first sparse-attention eviction. With the same GGUF and oracle
environment, run `TestRealQwen4ExpGPUDecode` to check FP16 KV traces, UMA
residency, 16 raw-token greedy matches, and bitwise graph replay. The synthetic
prefill matrix checks chunk boundaries, all-row logits, and workspace resizing.
Run `TestRealQwen4ExpGPUPrefill` with the same GGUF for real-model chunk
consistency, final-layer cropping, and the first sparse eviction. The wide F16
dense route is covered by the native `hip_gemm_f16_correctness` test for the
128-channel reference tile and by the native `hip_gemm_f16_tile_invariance`
test for the Phase 7 forms: the 256-channel tile at 256 and 512 threads, the
F16 activation copy, and the magic Q8_0 decode must reproduce the pre-Phase-3
128-channel FP32-activation kernel byte for byte. It covers Q8_0, BF16, and F16
weights at K widths of 256, 320, 2048, and 4096, N widths of 256, 512, 2048,
and 8192, exact and partial 128-row tiles, and a 512-row submission. The Go
`TestGemmF16WideRoute` and `TestGemmF16ActRoute` plan tests pin the public paths
and their rejections, `TestQwen4DenseF16ShapeEligible` pins the measured
selection table, and `TestRealQwen4ExpGPUPrefillFastNumerics` remains the
cosine/top-10/greedy/PPL gate for the fast route. The `hip_prefill_wmma` suite
covers the WMMA tiles and the fused SwiGLU epilogue for F32, F16, IQ4_NL,
IQ4_XS, Q8_0, Q4_K, Q5_K, and Q6_K, using the F16-rounded operand oracle for
the quantized entries. The native
`hip_hc_correctness` suite covers the Phase 3 Q8_0 hyper-connection fusions: the
fused norm/inject/Q8_1 quantize must reproduce the split norm plus quantize's
digits and block scales bit for bit at 64, 128, 512, and 73 rows, and the fused
Q8_0 up/read-mix must match the split WMMA projection plus read-mix at 128, 130,
512, and 128 rows of the 2560-wide checkpoint.

The shared quantization descriptor is covered by `tensor` trait tests,
`tests/opbindings`' field-for-field comparison against
`backend/hip/bridge/quant_traits.def`, and the route-policy tests in
`engine/gpu/route`: every supported `(dtype, operator class)` has a candidate route
with a portable fallback, the measured wide F16 dense and int8 MMQ direct tables
live behind explicit rules, the checkpoint-fingerprint cells are pinned, the
decode streaming route covers every mixed dense dtype, and the row-dependent IQ
F16 expert promotion is pinned.

The Phase 1 routed-expert F16 route is covered by the native
`hip_moe_f16_correctness` test: Q4_K/Q5_K/Q6_K/Q8_0 weights at 1/16/17/127/128/
129 rows, empty, small, and hot compact buckets, deterministic reruns, and a
relative RMS below 3e-4 against an independent host decoder and F16 reference.
It also covers every IQ codebook instantiated by the route (IQ2_XXS, IQ2_XS,
IQ2_S, IQ3_S, IQ3_XXS, IQ4_XS, IQ4_NL, IQ1_M, Q2_0) against the device F16
decode over the same packed bytes, and the tile-invariance test covers the same
codebook pairs between the register-resident and LDS reference routes.
`TestSelectMoEPrefillPath` and `TestSelectMoEPrefillPathForced` pin the route
selection and the forced-route rejection rules; forced `f16` accepts IQ4_XS as
an A/B capability while Auto promotes the remaining IQ codebooks only from 512
rows (`TestMoEF16AutoPolicy`). The qwen4 route A/B uses
`YUUKA_QWEN4_EXPERT_ROUTE=auto|mmq|q8|f32|f16` for a forced route and
`YUUKA_QWEN4_DISABLE_MOE_F16=1` to keep int8 on Auto dispatch.

The narrow paired prefill projection is covered by the native
`hip_prefill_blas_bf16` test for Q8_0, BF16, F16, F32, Q4_K, Q5_K, Q6_K, and IQ4_XS
against the separate WMMA projections bit for bit. Its ABI 50 cases compare
route 1 (`YUUKA_ROUTE_PREFILL_PAIR_WIDE`) with route 0 bit for bit for Q8_0 at
128/131/512/2048 rows and for BF16/F16/F32/Q4_K/Q5_K/Q6_K/IQ4_XS at 128/131 rows
(including partial row tiles and sentinel rows outside the valid output); `hip_plan_validation` pins route 7 rejection, wide rank-16
rejection, Q8_0 rank-32 acceptance, and generic-dtype wide acceptance.
`hip.TestPrefillPairVariantPlan` pins the Go variant wrapper, plan route
marshalling, wide Q8_0 bitwise equality, BF16 plan acceptance, and rank-16 or
unknown-variant rejection; `qwen4exp.TestQwen4PrefillPairVariant` and
`TestQwen4PrefillMoEOutF16Option` pin the planner selectors.
`TestRealQwen4ExpPrefillPairWideBitwise` requires route-1 and route-0 logits to
match bit for bit at 128/512/2048 rows and repeated wide prefill, and records
30 wide and 30 route-0 pair ops per cell. The qwen4 fast route also
covers the paired beta/alpha decode form behind `Qwen4ExpOptions.PrefillFastNumerics`:
`TestQwen4DecodePairAndStreamingRoutes` pins the fast-route gate and the
descriptor's streaming rule for every decode matvec. The non-Q8_0
hyper-connection outlier layer is covered by the native `hip_hc_correctness`
Q4_K/Q5_K/Q6_K injection and up/read-mix cases and by
`TestQwen4HCFusionKQuantOutlier`; `TestQwen4PrefillHCMixedInject` keeps the
mixed-dtype fallback.

The opt-in GSQ mixed-quantization gate is
`TestRealQwen4ExpGSQCPUPrefill`: with `YUUKA_TEST_QWEN4_MODEL` and
`YUUKA_TEST_QWEN4_SHARD` set it compares tier-1 GPU logits and short greedy
continuations against the pure-Go CPU reference on three short prompts and
asserts the CPU parity anchor. `TestRealQwen4ExpGPUPrefillFastNumerics` remains
the cosine/top-10/greedy/PPL gate for the fast route; on the GSQ checkpoint the
0.999 cosine criterion is recorded as unmet (0.988-0.997; 0.988144-0.997384
with the P6 fast-route defaults) while top-10, greedy-continuation, and
teacher-forced PPL criteria pass. The P3 bit-exactness
gate `TestRealQwen4ExpPrefillW8A8Bitwise` compares the default fast route with
`Qwen4ExpOptions.Tuning.Prefill.DisableW8A8` at 128, 512, and 2048 prompt rows and requires every logit
to match bit for bit. The P4 bit-exactness gate
`TestRealQwen4ExpPrefillMoEWideBitwise` compares the default fast route with
`Qwen4ExpOptions.Tuning.MoE.DisableF16Wide` at the same three prompt rows, requires zero differing
logits, and requires a repeated default prefill to reproduce every logit. The
P5.1 bit-exactness gate `TestRealQwen4ExpPrefillDensePrefetchBitwise` compares
the default wide F16 dense route with `Qwen4ExpOptions.Tuning.Prefill.DisableDensePrefetch` at the same
three prompt rows, requires zero differing logits, and requires a repeated
default prefill to reproduce every logit. The P5.2 bit-exactness gate
`TestRealQwen4ExpPrefillHCMixRetileBitwise` compares the default staged HC
up/read-mix epilogue with `Qwen4ExpOptions.Tuning.HC.DisableMixRetile` at the same three prompt
rows, requires zero differing logits, and requires a repeated default prefill
to reproduce every logit; `TestRealQwen4ExpPrefillW8A8Bitwise` also covers the
folded scaled-SiLU input stage against the split P2.4 arm. The P5.5
large-chunk gate `TestRealQwen4ExpPrefillLargeChunk` compares a single
4096-row submission against two 2048-row chunks at a 4096-token prompt:
repeated large prefills and the pre-P5.5 dense raster arm must match bit for
bit, the unsplit QSA route must match the dense split bit for bit, and the
chunk-size comparison holds cosine, argmax, and the 16-token greedy
continuation while recording that the existing F16 expert row-placement
sensitivity makes the two chunk sizes differ (P5.5 recorded cosine 0.996806;
the P6 default F16 expert rows record 0.998677 with equal argmax and greedy,
and repeated/raster/split zero differences).

The P5.5 long-chunk admission and long-context routes are covered by
`qwen4exp.TestQwen4PrefillResizeAdmission`, which pins the incremental UMA growth
budget after the capped reserve, shrink behavior, and the device-total bound;
`qwen4exp.TestQwen4PrefillLargeChunkAdmissionAndPlanCache`, which admits the
16384-row measurement ceiling with its full workspace charge, clamps oversized
requests, reuses cached slot/tail plans, rebuilds them after resize, keeps the
workspace and plans when a resize is denied, and releases the multi-row
workspace at one row; `qwen4exp.TestQwen4PrefillQSADenseSplitPlan`, which pins the
route-0 default and route-2 opt-out; `config.TestParseProductionRuntimeEnv` and
`config.TestParseRuntimeEnvIgnoresRetiredMeasurementEnv` in `internal/config`
pin production env truth rules and retirement, while
`qwen4exp.TestApplyTuningEnvPrecedenceAndValidate` pins the test-only tuning env
helper used by harnesses. Natively,
`hip_qsa_sparse_f16_exact` checks the pre-budget dense split against separate
dense and sparse launches and repeated launches bit for bit at 64/64 and
128/64 rows with budgets 16/32, `hip_gemm_f16_tile_invariance` compares the
6200-row Q5_K large-activation all-channel raster against
the plain wide F16 `n[3]` raster override (`Qwen4ExpOptions.Tuning.Prefill.DisableDenseLargeRaster`,
set directly or through the test-only harness env `YUUKA_QWEN4_NO_DENSE_LARGE_RASTER=1`) bit for bit, and `hip_plan_validation`
pins ABI 48 route 2 acceptance and unknown-route rejection.

The P5.6 shared-expert side-stream overlap is covered natively by
`hip_plan_parallel`, which registers two ranges plus a trailing tail operation
and requires serial and parallel execution to match bit for bit (with the tail
run and skipped), profiled parallel timings to stay in plan order, serial and
parallel graph capture/replay to reproduce the same values, and empty, inverted,
overlapping, out-of-range, tail-containing, and unordered ranges plus null,
shared, and mismatched streams to be rejected. `hip.TestPlanParallelSchedule`
pins the Go `AddParallel`/`ExecuteParallel`/`ExecuteProfiledParallel`/
`CaptureGraphParallel`/`ParallelRanges` wrapper and the same rejections.
`qwen4exp.TestQwen4PrefillSharedOverlapEligibleAndPlan` pins the Q8_0 pair admission
(option opt-out, missing side stream, shared-fusion opt-out, non-Q8 gate or
down), the hoisted quantize plus gate/up-and-down side range `[1,3)`, the
identical serial/overlap operation sequence, and the explicit error when
overlap is requested for a non-Q8 pair. `TestRealQwen4ExpPrefillSharedOverlapBitwise`
requires 128/512/2048 prompt logits identical to the serial arm and to a
repeated overlap prefill, identical 886/924/1617-operation sequences, 39 side
ranges on the overlap arm (one per full-FFN layer; the cropped last layer has a
one-row FFN), and zero ranges on the serial arm; the existing P5.1-P5.5
bitwise gates and the fast-numerics cells are unchanged with overlap enabled.
`Qwen4ExpOptions.Tuning.MoE.DisableSharedExpertOverlap` (or its test-only
harness env `YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP=1`) selects the serial arm in
the attribution benchmark and the real-model gate;
the profiled side-stream path times each side operation on its own stream, so
overlapping side op times sum above the plan wall while the wall measurement
remains authoritative.

The P6 wide beta/alpha pair and F16 expert-row reduce are covered at the native,
Go, and real-model layers. Natively, `hip_prefill_blas_bf16` holds the ABI 50
route-1 pair to route 0 and the single-matrix WMMA reference bit for bit over
Q8_0 at 128/131/512/2048 rows and over BF16, F16, F32, Q4_K, Q5_K, Q6_K, and IQ4_XS
at 128/131 rows,
and `hip_plan_validation` rejects unknown pair routes and wide rank-16 shapes
while accepting Q8_0 and generic wide shapes. `hip_hc_correctness` runs the
`MOE_REDUCE_HC_COMBINE_Q8` F16 expert-row cases against the split sequence byte
for byte (the production 16-byte-aligned shapes take the vectorized
eight-column half-read path and an 8-byte-aligned base at 64 rows exercises the
four-column fallback), covering rows 64/129/512 with row offsets 0, 7, 512,
and 1024 and the BF16 shared gate and K-quant injection cases. Go tests
`hip.TestPrefillPairVariantPlan`, `qwen4exp.TestQwen4PrefillPairVariant`, and
`qwen4exp.TestQwen4PrefillMoEOutF16Option` pin plan marshalling, the wide-route
selector (32-aligned rank, Q8_0 rows below 1024 keep route 0, opt-out), and the
F16-row selector; `config.TestParseProductionRuntimeEnv` in `internal/config`
pins the remaining production env truth rule, and retired measurement envs are
catalogued test-only and no longer parsed by CLI/server model Open. On the real model,
`TestRealQwen4ExpPrefillPairWideBitwise` requires eight bit-identical logits at
128/512/2048 rows and repeated wide prefill with 30 pair ops per cell, and
`TestRealQwen4ExpPrefillMoEOutF16Numerics` compares the default F16 rows with
`Qwen4ExpOptions.Tuning.MoE.DisableMoEOutF16` at 128/512/2048 rows: repeated default prefill has
zero differing logits, the default arm records 1/38/152 F16 reduce flags
against 0 for the opt-out, both arms share argmax and the 16-token greedy
continuation, top-10 overlap is 10/10, 9/10, and 10/10, and cosine is
0.997313, 0.996669, and 0.996919 (threshold 0.99) with max absolute logit
differences 1.2456553, 1.6003186, and 2.255832. The subsequent fast-route
gate runs with the P6 defaults enabled record the unchanged GSQ CPU parity
maxima, exact MTP greedy tokens, and the P5.1-P5.6 bitwise/numerics gates
passing.

The P5.2 HC up/read-mix route is covered natively by `hip_hc_correctness`, whose
`check_up_mix_q8_routes` compares staged and legacy routes for FP32, F16, and
scaled-SiLU inputs, partial row tiles, and a misaligned scales fallback bit for
bit across Q8_0/Q4_K/Q5_K/Q6_K at 128/130/512 rows and a 2560/320 geometry, and
checks the fused scaled-SiLU mode against the split `HC_SCALE_SILU` +
up/read-mix reference bit for bit; `hip_plan_validation` pins route,
input-mode, F16+scaled-SiLU, and non-finite-scale rejections; and
`hip.TestHCMixRetilePlan` pins Go plan route/mode fields and client-side
rejections. `yuuka_prefill_sweep --hc-mix` compares the staged/legacy arms with
ready and scaled-SiLU inputs on the GSQ shapes.

The P5.1 wide F16 dense kernel is covered by the native
`hip_gemm_f16_tile_invariance` test, which now runs both the production
register-prefetched route with the grouped wide-output raster order and the
ABI 44 `YUUKA_ROUTE_GEMM_F16_LEGACY` route against its 128-channel
FP32-activation oracle bit for bit across Q8_0/BF16/F16/F32/Q4_K/Q5_K/Q6_K/IQ4_XS,
128/256/2048/4096 output widths, and full and partial row tiles; the 4096-wide
case covers the four-channel-block raster at a partial row tile.
`hip_ssm_conv_f16_exact` runs one fused-convolution case through the legacy
route and the others through the default route, `hip_qsa_correctness` exercises
the legacy indexer-query and F16-pool KV epilogue cases, and `hip_plan_validation`
pins route acceptance on the F16_128 path together with unknown-route and
non-wide-route rejections. `hip.TestGemmF16ActRoute` checks default vs legacy
FP32 output bytes, Go plan route recording, and variant rejection;
`qwen4exp.TestQwen4PrefillSSMConvPlan` checks that `Qwen4ExpOptions.Tuning.Prefill.DisableDensePrefetch`
records the legacy route. `yuuka_prefill_sweep --wide-f16` compares the
default, legacy, and 256-thread transpose arms on the GSQ shape table.

The P3 W8A8 route is covered natively by three suites. `hip_prefill_mmq_test`
compares every tiled `QUANT_Q8_1` digit, token scale, and untouched scale
buffer with the row-major producer and checks blocked, legacy tiled, and direct
FP32 outputs byte for byte over 64/95/129/143/512 rows for `256 -> 128` and
129/512 rows for `256 -> 640`, exercising the `n_out <= 512` and `n_out > 512`
tiles, the below-96-row tile, and the short-tail kernel; it also compares the
fused HC `MMQ_SILU_F16` output with `HC_SCALE_SILU` + `CAST_F16` at
128/512/1152 rows and the F16-input `HC_UP_READ_MIX_Q8` with the FP32-input
route. `hip_hc_correctness` compares tiled `HC_NORM_QUANT_Q8`,
`HC_WRITE_NORM_QUANT_Q8`, and `MOE_REDUCE_HC_COMBINE_Q8` with the split
row-major producers bit for bit at rows 64/129/512, 129, and 64/129
respectively, including a nonzero row offset of 7. `hip_plan_validation` sweeps
the ABI 42 tiled quantizer descriptors, W8A8 flag combinations, alignment, and
span rejections.
Go tests pin plan marshalling and rejections (`hip.TestP3TiledFormatPlan`),
planner eligibility and recorded ops for the HC and generic Q8_0 routes
(`qwen4exp.TestQwen4PrefillHCW8A8`, `qwen4exp.TestQwen4PrefillGenericW8A8Plan`), and the
shared-expert legacy tiled down selection (`qwen4exp.TestQwen4PrefillSharedExpertPlan`).

The `hip_hc_correctness` suite also covers the mixed K-quant outlier layer:
`HC_UP_READ_MIX_Q8` and `HC_NORM_QUANT_Q8` accept Q4_K/Q5_K/Q6_K up and
injection weights and reproduce the split WMMA reference within the injected
tolerance at 128 and 512 rows. `MOE_REDUCE_HC_COMBINE_Q8` now accepts the same
Q8_0/Q4_K/Q5_K/Q6_K injection layouts and compares bit-identically against the
`MOE_REDUCE_ADD` + `HC_WRITE_COMBINE` + `HC_NORM_QUANT_Q8` sequence at 64 and
129 rows, including a nonzero row offset, so the mixed outlier layer keeps the
fused reduce/combine, norm/quant, and up/read-mix path.

The opt-in load-time Q8_0 prefill copy is covered at three layers:
`cpu.TestQuantizeQ8_0Row` checks the block scale and digit encoding against
`DequantizeRow` and rejects invalid widths and non-finite inputs;
`TestQwen4PrefillReencodeAdmission` pins the resident `PrefillReencodeBytes`
charge and its failure when a required copy does not fit; and
`TestQwen4PrefillReencodeEligibility` pins which dense, expert, router, HC,
embedding, and loose-parameter weights are eligible. `TestQwen4PrefillReencodeQ8`
opens the four-layer fixture with `ReencodePrefillQ8`, checks the admission
delta equals the reported copy bytes, checks the original and copy buffer
identities and dtypes, verifies the prefill plan reads the re-encoded buffers
while the decode plan reads no re-encoded buffer, and compares the prefill
logits and top-1 token against the fast baseline.

The Phase 7 register-resident expert route is covered by the native
`hip_moe_f16_tile_invariance` test, which runs the production route and the
`YUUKA_OP_FLAG_MOE_F16_REFERENCE` LDS weight-block route on identical packed
weights, activation tiles, and compact buckets and requires byte-identical F16
SwiGLU rows and FP32 down rows. Every case also runs the tiled
`YUUKA_OP_FLAG_MOE_F16_TILES` production route and the ABI 43
`YUUKA_OP_FLAG_MOE_F16_WIDE` 512-thread wide route over the same assignments in
16-row-padded buckets with the occupied work-tile descriptors and requires the
assigned rows to match the unpadded reference bit for bit. It covers bucket
sizes of 1, 7, 9, 16, 17, 33, 48, 95, 96, 127, 128, 129, and 512 assignments,
empty buckets, a single hot bucket, one assignment per expert, and the qwen4exp
2048-to-512 shape at 128 and 129 assignments, for every dtype pair the route
decodes. The same test checks that the `YUUKA_OP_FLAG_MOE_OUT_F16` down output
is exactly the round-to-nearest-even image of the FP32 rows the same route
writes without it. `hip_plan_validation` pins the wide flag's requirement for
the tiled non-reference route and, on the down projection, a 256-aligned hidden
width; `hip.TestMoEF16TileLayout` pins the Go plan flags and client-side
rejections. `YUUKA_QWEN4_MOE_F16_REFERENCE=1` selects the reference route in the
model attribution benchmark, `YUUKA_QWEN4_NO_MOE_F16_WIDE=1` selects the
256-thread narrow tiled P4 A/B arm, and `YUUKA_QWEN4_NO_MOE_TILES=1` restores
the legacy scatter and unpadded F16 loop for the P1.1 A/B attribution.

The Phase 7 fused reduce/combine is covered by the native
`hip_hc_correctness` suite: `MOE_REDUCE_HC_COMBINE_Q8` runs against the
`MOE_REDUCE_ADD` + `HC_WRITE_COMBINE` + `HC_NORM_QUANT_Q8` sequence on identical
inputs and requires byte-identical residual, injection gates, per-(row,stream)
scales, Q8_1 digits, and Q8_1 block scales. It covers 1, 7, 64, 129, and 512
rows, the 2560-wide checkpoint with a four-slot expert count, a single-slot
count, F16 expert rows, a BF16 shared gate, Q4_K/Q5_K/Q6_K injection weights,
and row blocks that start at row 7, 512, and 1024 so the per-row spans of the
fused op are compared against the split ops at the same offsets. A
non-four-stream shape and an unsupported injection dtype must be rejected by
plan validation. `YUUKA_QWEN4_DISABLE_REDUCE_COMBINE=1` keeps the three-pass route in
the model attribution benchmark and in
`TestRealQwen4ExpGPUPrefillFastNumerics`, and
`YUUKA_QWEN4_NO_MOE_OUT_F16=1` (or `Qwen4ExpOptions.Tuning.MoE.DisableMoEOutF16`) keeps
FP32 expert rows for the A/B; F16 expert rows are the fast-route default when
the fused reduce is active.

The Phase 7 fused SSM convolution is covered by the native
`hip_ssm_conv_f16_exact` test. The fused arm submits the wide F16 GEMM with
`YUUKA_OP_FLAG_SSM_CONV` and `RECURRENT_CHUNK` with
`YUUKA_OP_FLAG_SSM_CONV_APPLIED`; the reference arm submits the same GEMM
without the flag, the standalone convolution inside `RECURRENT_CHUNK`, and the
same recurrence. On identical packed weights, activations, taps, and initial
carry and recurrent states it requires byte-identical convolution scratch,
recurrence output, convolution carry state, and recurrent state over two
consecutive chunks, at 128, 129, 161, and 512 rows. The raw rows that the
boundary pass and the carry state read must equal the plain projection's output
at every 32-token tile boundary and at the chunk's last three rows.
`hip_plan_validation` rejects the fused GEMM without the F16 activation copy,
the production 256-channel/512-thread tile, the raw-row or tap slots, a
non-256-aligned width, a misaligned output, and the convolved recurrent chunk
without the four-tap kernel, with misaligned spans, or with unknown flags.
`TestQwen4PrefillSSMConvEligible` pins the planner admission and
`TestQwen4PrefillSSMConvPlan` pins the recorded operation;
`YUUKA_QWEN4_DISABLE_SSM_CONV=1` keeps the split route in the attribution
benchmark and `-disable-ssm-conv` does the same in `yuuka-compare`.

The Phase 7 plan's bit-exactness gates and the tests that enforce them:

| Gate | Test | Coverage |
| --- | --- | --- |
| Router tile invariance | `hip_gemm_correctness` | wide 104x256 and legacy 64x64 FP32 router tiles are byte-identical to the scalar kernel at full and partial row counts through 2048 rows, with top-8 sets identical |
| Expert tile invariance | `hip_moe_f16_tile_invariance`, `hip_plan_validation`, `hip.TestMoEF16TileLayout`, `TestRealQwen4ExpPrefillMoEWideBitwise` | production register route, the narrow and wide tiled 16-row-padded routes, and the LDS reference route at 1/7/9/16/17/33/48/95/96/127/128/129/512 assignments, empty and hot buckets, and every decoded dtype pair including every IQ codebook; the F16 down output is the RNE image of FP32; ABI 43 wide flag rejections, Go plan marshalling, and real 128/512/2048 logits bit-identical to the narrow arm and repeated prefill |
| Kernel policy boundary and op schema (ABI 54) | `hip_plan_span_validation`, `hip_ssm_conv_f16_exact`, `hip_gemm_f16_tile_invariance`, `hip.TestKernelPolicy*`, `hip.TestMMQDirectPolicyTableAndOverrides`, `hip.TestAttentionPrefillSplitPolicy`, `hip.TestOpParamSchemaCoverage`, `tests/opbindings`, `tests/kernelpolicy`, `internal/config` | zero `getenv` in `.hip` and bridge production sources; Go-only measured MMQ and attention split tables with explicit `n[3]`/`u[2]`/`u[3]` and split flags; native `yuuka_plan_add` rejects the retired auto values and validates explicit fields; `ops.def` field schemas generate Go metadata and C++ static schema descriptors; F32 router grid order arms, wide F16 raster arms (`raster_different=0` at 4096 real-model rows), and GDN row-pair `u[2]` arms bit-identical on GPU |
| Dense tile invariance | `hip_gemm_f16_tile_invariance`, `hip_ssm_conv_f16_exact`, `hip_qsa_correctness`, `hip_plan_validation`, `hip.TestGemmF16ActRoute`, `qwen4exp.TestQwen4PrefillSSMConvPlan`, `TestRealQwen4ExpPrefillDensePrefetchBitwise` | 128- and 256-channel tiles, the 256- and 512-thread layouts, the F16 activation copy, and the magic Q8_0 decode are byte-identical to the 128-channel FP32-activation kernel; the ABI 44 prefetched/grouped-raster default and legacy routes are byte-identical across all dtypes, 128/256/2048/4096 widths and partial tiles, including fused SSM convolution and attention epilogues; ABI 44 route rejections and Go plan route recording; real 128/512/2048 logits bit-identical to the legacy arm and repeated prefill |
| HC up/read-mix retile | `hip_hc_correctness`, `hip_plan_validation`, `hip.TestHCMixRetilePlan`, `qwen4exp.TestQwen4PrefillHCW8A8`, `TestRealQwen4ExpPrefillHCMixRetileBitwise` | staged vectorized epilogue vs legacy lane-shuffle epilogue, F16/FP32 and scaled-SiLU inputs, aligned and misaligned scales, full and partial row tiles, Q8_0/Q4_K/Q5_K/Q6_K bit-identical routes and scaled-SiLU byte-identical to the split reference; ABI 45 route/input-mode/flag/scale rejections and Go plan fields; planner route selection and legacy A/B plan; real 128/512/2048 logits bit-identical to the legacy arm and repeated prefill |
| QSA tile invariance | `hip_qsa_sparse_f16_exact`, `hip_plan_validation`, `hip.TestQSAVariantPlan`, `qwen4exp.TestQwen4PrefillQSAVariant`, `TestRealQwen4ExpPrefillQSAVariantNumerics` | P5.3 dense pipeline vs legacy and host at 64/79/128 rows and positions 0/1920/1985, sparse pipeline vs legacy and host at 2/3/4/5/64 rows and budgets 16/32, repeated-prefill equality, legacy packed vs single-row at 1/64/65 rows; ABI 46 route selector/rejections and Go plan fields; real 128/512/2048 and depth-2048 chunk-512 top-10/cosine/argmax/greedy/determinism gates |
| GDN row-split recurrence | `hip_prefill_attention_recurrent`, `hip_plan_validation`, `hip.TestGDNRowSplitPlan`, `qwen4exp.TestQwen4PrefillGDNRowSplit`, `TestRealQwen4ExpPrefillGDNRowSplitBitwise` | fused per-value-head row-split route bit-identical to prepared on output, convolution scratch, convolution state, and recurrence state at rows 1/2/3/4/5/7/13/37/128, 32/48 heads, sigmoid/SiLU gates, and repeated prefill; ABI 47 route accept/rejections and Go plan fields; planner fast-route admission/opt-out; real 128/512/2048 and depth-2048 chunk-512 bit-identical logits, routes, and repeated prefill |
| Long-chunk admission, QSA dense split, and large-activation dense raster | `hip_qsa_sparse_f16_exact`, `hip_gemm_f16_tile_invariance`, `hip_plan_validation`, `qwen4exp.TestQwen4PrefillResizeAdmission`, `qwen4exp.TestQwen4PrefillLargeChunkAdmissionAndPlanCache`, `qwen4exp.TestQwen4PrefillQSADenseSplitPlan`, `config.TestClassifyEnvAndLists`, `TestRealQwen4ExpPrefillLargeChunk` | incremental UMA resize admission with a capped reserve, shrink and device-total checks, 16384-row workspace charge and clamp, slot/tail plan reuse and resize invalidation, denied-resize retention, and one-row release; QSA pre-budget dense split bit-identical to separate dense and sparse launches and repeated launches at 64/64 and 128/64 rows, budgets 16/32; ABI 48 route 2 acceptance/rejection and planner wiring; large-activation 6200-row Q5_K raster bit-identical to the four-block arm; row-limit env parser accept/reject; real 4096-token chunk-2048 vs chunk-4096 cosine/argmax/greedy gate with repeated, raster, and split/unsplit bitwise arms |
| Shared-expert side-stream overlap | `hip_plan_parallel`, `hip.TestPlanParallelSchedule`, `qwen4exp.TestQwen4PrefillSharedOverlapEligibleAndPlan`, `TestRealQwen4ExpPrefillSharedOverlapBitwise`, `config.TestParseProductionRuntimeEnv` | ABI 49 ordered side ranges and per-range plan-owned fork/join events; serial vs parallel bitwise output with tail run/skipped, profiled plan-order timings, serial and parallel graph capture/replay, range/tail/stream rejections; Go plan wrapper and planner eligibility/hoisted-quantize side range; env parser tests; real 128/512/2048 logits bit-identical to serial and repeated overlap, identical plan op sequence, 39 side ranges on overlap and 0 serial |
| Wide beta/alpha pair | `hip_prefill_blas_bf16`, `hip_plan_validation`, `hip.TestPrefillPairVariantPlan`, `qwen4exp.TestQwen4PrefillPairVariant`, `config.TestParseProductionRuntimeEnv`, `TestRealQwen4ExpPrefillPairWideBitwise` | ABI 50 route 1 (64 outputs, shared activation, panel-local accumulator arrays, direct operand layout) bit-identical to route 0 and single-matrix WMMA for Q8_0 at 128/131/512/2048 rows and BF16/F16/F32/Q4_K/Q5_K/Q6_K/IQ4_XS at 128/131 rows; route/rank/dtype rejections; Go variant and selector tests; env parser tests; real 128/512/2048 bitwise and repeated prefill with 30 wide and 30 route-0 ops per cell |
| F16 expert rows with vectorized half-read reduce | `hip_hc_correctness`, `hip_plan_validation`, `qwen4exp.TestQwen4PrefillMoEOutF16Option`, `config.TestParseProductionRuntimeEnv`, `TestRealQwen4ExpPrefillMoEOutF16Numerics` | F16 `MOE_REDUCE_HC_COMBINE_Q8` reads eight columns per lane via 16-byte nontemporal load, exercises the four-column fallback with an 8-byte-aligned base, and matches the split sequence bit for bit at 64/129/512 rows and offsets 0/7/512/1024; default/opt-out selector and env parser tests; real 128/512/2048 repeated-determinism, top-10/cosine/argmax/greedy gate, and 1/38/152 F16 reduce flags against 0 on the FP32 arm |
| Fast final tail (16..127 rows) | `qwen4exp.TestQwen4FastTailPrefillRoutes`, `TestRealQwen4ExpPrefillFastTailNumerics`, `config.TestParseProductionRuntimeEnv` | standalone short prompts stay tier 1, the tail gate admits only a final tail of 16..127 rows after a fast prefix at position >=128 rows and with `PrefillFastNumerics` on and the opt-out off; the 128-row floors stay on wide F16 dense/MoE and fused HC/SSM/attention routes; real prefix-2048 tails at 32/65/127 rows gate top-10 >=8/10, identical 16-token greedy continuations, cosine >=0.98, and repeated-prefill determinism; env parser opt-outs |
| Fused SSM convolution | `hip_ssm_conv_f16_exact` | fused projection + recurrent chunk vs split projection + convolution over two chunks at 128/129/161/512 rows |
| Fused reduce/combine | `hip_hc_correctness` | fused op vs the three-op sequence at 1/7/64/129/512 rows and row offsets 0/7/512/1024 |
| Fused HC write/norm/quant | `hip_hc_correctness` | `HC_WRITE_NORM_QUANT_Q8` vs the split `HC_WRITE_COMBINE` + `HC_NORM_QUANT_Q8` pair at 1/64/129/512 rows, row offsets 7/512, stage and restage modes, aliased injection input/output, and Q8_0/Q4_K/Q5_K/Q6_K injection weights; every output bit-identical |
| Fused attention projection epilogues | `hip_qsa_correctness`, `hip_plan_validation`, `hip.TestAttentionProjectionEpiloguePlan`, `qwen4exp.TestQwen4PrefillAttentionEpilogueEligible/Plan` | query/indexer query norm+RoPE and key/value paged KV epilogues vs the split projection + norm + RoPE + KV write over 128/129 rows and positions 0/37/191/200, F32/F16/Q8_0 pools, descriptor and field rejections, Go plan marshalling, and planner eligibility/A-B switches |
| Fused shared-expert format output | `hip_prefill_mmq_test`, `hip_prefill_wmma_test`, `hip_plan_validation`, `hip.TestSharedExpertFormatPlan`, `qwen4exp.TestQwen4PrefillSharedExpertEligible/Plan` | fused Q8_0 pair tiled digits/scales and tiled MMQ down output byte-identical to the split route at 64/129/512 rows; F16 SwiGLU/SILU outputs byte-identical to FP32 + `CAST_F16` across all SwiGLU dtypes; descriptor/flag/field/span rejections; planner eligibility, recorded ops, and A/B opt-outs |
| Tiled Q8 producers and W8A8 GEMM | `hip_prefill_mmq_test`, `hip_hc_correctness`, `hip_plan_validation`, `hip.TestP3TiledFormatPlan`, `qwen4exp.TestQwen4PrefillHCW8A8/GenericW8A8Plan`, `TestRealQwen4ExpPrefillW8A8Bitwise` | tiled quantizer digits/scales and untouched scale buffer; blocked/legacy/direct FP32 outputs byte-identical at 64/95/129/143/512 rows for both output-width routes and 128/512/1152-row F16 HC branches; HC `MMQ_SILU_F16` byte-identical to `HC_SCALE_SILU` + `CAST_F16`; F16 up/read-mix input byte-identical to FP32; tiled HC/MoE producers byte-identical with row offset 7; ABI 42 descriptor/flag/span rejections; Go plan marshalling, planner eligibility/ops, and `Qwen4ExpOptions.Tuning.Prefill.DisableW8A8`; real 128/512/2048 logits bit-identical to the P2.4 arm |
| Fused HC plan and admission | `hip_plan_validation`, `hip.TestHCWriteNormQuantPlan` | opcode 78 descriptor/rejection sweep and Go plan marshalling of the nine buffers, offsets, dtype, and stage selector |
| Dense, QSA, expert, HC, SSM plan admission | `hip_plan_validation` | the Phase 7 flags and their rejected combinations |
| Quantization descriptor and routes | `route.TestQuantTraits*`, `opbindings.TestQuantTraitsMatchNativeAndGenerated`, `route.TestRouteCandidateCoverage` | one descriptor across Go/HIP, every supported `(dtype, class)` has a candidate with fallback, measured tables pin their cells |
| Load-time Q8 prefill copy | `cpu.TestQuantizeQ8_0Row`, `qwen4exp.TestQwen4PrefillReencode*` | encoder round-trip and rejections, eligibility, admission cost, prefill/decode buffer separation and correctness |

For the P5.1 A/B measurement, the test-only harness env
`YUUKA_QWEN4_NO_DENSE_PREFETCH=1` selects the legacy wide F16 dense route in the
attribution benchmark and real-model gates; `YUUKA_QWEN4_DENSE_THREADS=256`
keeps the 256-thread transpose epilogue for the comparison sweep. For P5.2, `YUUKA_QWEN4_NO_HC_MIX_RETILE=1` (or
`Qwen4ExpOptions.Tuning.HC.DisableMixRetile`) selects the legacy lane-shuffle epilogue
and standalone scaled-SiLU pass for the same gates; `yuuka_prefill_sweep
--hc-mix` compares the staged/legacy arms. For P5.4,
`YUUKA_QWEN4_NO_GDN_ROWSPLIT=1` (or `Qwen4ExpOptions.Tuning.Prefill.DisableGDNRowSplit`)
selects ABI 47 route 0, keeping the prepared split-register recurrence and its
separate preparation and gated RMSNorm passes for the attribution A/B and the
bitwise real-model gate; `yuuka_prefill_sweep --gdn` compares the prepared
legacy, fused row-split default, and chunkwise WY fallback arms at 128, 512,
and 2048 rows. For P5.5, `YUUKA_QWEN4_NO_QSA_DENSE_SPLIT=1` (or
`Qwen4ExpOptions.Tuning.Attention.DisableDenseSplit`) selects ABI 48 route 2, keeping the
whole-window QSA choice for the attribution A/B and the real-model large-chunk
gate, `Qwen4ExpOptions.Tuning.Prefill.DisableDenseLargeRaster` (from the
test-only harness env `YUUKA_QWEN4_NO_DENSE_LARGE_RASTER=1`, or plain wide F16
`n[3]` directly in native tests)
restores the four-block wide dense raster order for A/B comparison,
`Qwen4ExpOptions.Tuning.MoE.DisableSharedExpertOverlap` (or its test-only
harness env `YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP=1`) keeps the Q8_0 shared
expert serial on the main stream for the attribution A/B and the bitwise
real-model gate; the overlap schedule is the gfx1151 fast-route default.

The Phase 5 chunk policy adds these gates.
`hip_gemm_correctness` runs both the wide 104x256 and legacy 64x64 FP32 router
tiles against the scalar kernel at 512, 1024, and 2048 rows and at partial 65,
255, 256, 1000, 1055, and 2047-row submissions; every leading row must be
byte-equal and every top-8 set identical. The legacy A/B arm is exercised
through `YUUKA_OP_FLAG_F32_ROUTER_LEGACY`, and `hip_plan_validation` plus
`TestRouterTileFlag` reject that flag outside the F32 2048->256 AUTO/WMMA
1..4096-row cell.
`TestRealQwen4ExpGPUPrefill` runs the tier-1 real-model chunks through 2048 rows
on the 2060-token prompt and keeps the greedy tokens identical to the 256-row
reference. `TestRealQwen4ExpGPUPrefillFastNumerics` keeps the fast-route
cosine/top-10/greedy/PPL gate at the raised row cap; the production default
cap stays 2048, while `Qwen4ExpOptions.Tuning.Prefill.RowLimit` (or its
test-only harness env `YUUKA_QWEN4_PREFILL_ROW_LIMIT`) admits the 16384-row
measurement ceiling.
`BenchmarkRealQwen4QSAUnion` reports both the two-row and four-row selection
union ratios at the configured prefix; the four-row ratio is what the packed
sparse QSA tile consumes. The two-row sparse attention tile it screened was
measured slower and stays recorded as rejected. The native
`hip_qsa_sparse_f16_exact` suite holds the pre-P5.3 four-query packed tile to
the single-row tile: on a dense window at 1/64/65 query rows the two schedules
agree bit for bit at one row and within 8e-9 at 64/65; with a truncated sparse
selection the legacy packed output is within 2e-6 of the single-row tile and
within 3e-6 of the host reference. It also holds the P5.3 dense pipeline to the
legacy dense route and host at 64/79/128 rows and positions 0/1920/1985, and
the sparse pipeline to the legacy packed route and host at 2/3/4/5/64 rows and
budgets 16/32, with repeated-prefill equality; ABI 46 route rejections and Go
plan fields are pinned by `hip_plan_validation` and `hip.TestQSAVariantPlan`.
Its P5.5 dense-split cases compare the route-0 split against separate dense
and sparse launches bit for bit at 64/64 and 128/64 rows with budgets 16/32,
and ABI 48 route 2 is pinned by `hip_plan_validation`,
`hip.TestQSAVariantPlan`, and `qwen4exp.TestQwen4PrefillQSADenseSplitPlan`.
The native `hip_prefill_attention_recurrent` suite also holds the P5.4 fused
row-split recurrence to the prepared route bit for bit on output, convolution
scratch, and both carried states over rows 1/2/3/4/5/7/13/37/128, 32/48 heads,
and both gate modes, with repeated-prefill equality; ABI 47 route rejections
and Go plan fields are pinned by `hip_plan_validation` and
`hip.TestGDNRowSplitPlan`. The native `hip_qsa_correctness` selector case also
compares two-, three-, four-, 16-, 73-, and 512-row strips against the scalar
scorer byte for byte, covering the two-row tiled selection path used by the
depth-2/3 verify rows.

### 3.5 Serving tests

Serving tests are split by layer:

- **memory:** allocator reference counting, double-release rejection, table
  mapping and rollback, aligned and partial prefix splits with copy-on-write,
  longest-prefix lookup, exact-key comparison, LRU eviction, state-byte budget
  rejection/eviction and transactional rejection, and allocation unblocking.
  These run with `-race`.
- **scheduler:** queue limits, admission rejection, queue and request timeouts,
  cancellation, build-failure slot release, decode-priority interleaving,
  explicit batch composition, shutdown drain, and latency summaries.
- **serving:** concurrent requests versus isolated runs, full and partial prefix
  reuse versus a fresh run, cancellation and injected decode-failure cleanup
  with balanced allocator counters, and repeated cycles with zero residual
  blocks. The MTP serving contract adds greedy-only rejection, aggregate
  checkpoint budget admission (`serving.ErrMTPCapacity`) and reservation
  release, interleaved requests, MTP prefix snapshot reuse (exact prompt and
  suffix, with plain-only miss and full-block copy-on-hit), plain envelope
  restore, cancellation cleanup, the backend-declared prefix sharing policy
  (`TestMTPPrefixSharingPolicyFollowsBackendCapability`), and a
  real-checkpoint parity gate on the HIP backend. `TestPrefixStateBytesPassThrough` covers `Options.PrefixStateBytes`
  pass-through to the cache stats and rejection path.
- **HTTP API:** streaming, errors, stop handling, cancellation, and request
  limits, using the deterministic tiny fixture so the tests do not depend on a
  real model. `TestMTPObservabilityInChatAndMetrics` covers the chat response
  MTP draft/accept fields and the `/metrics` counters.

`TestQwen4CPUServing` and `TestQwen4GPUServing` exercise interleaving,
exact and extended prefix reuse, partial-page copies, cancellation, and
repeated allocations. `TestQwen4ServerChatCompletionsAndStream` covers model
metadata, chat completions, SSE, and both default stop tokens through the API.

### 3.6 End-to-end tests

- Fixed prompt, greedy sampling, fixed seed where applicable.
- Compare token IDs with the reference for a bounded number of tokens.
- Verify EOS and stop conditions.
- Verify chat template application and multi-turn context.
- Verify streaming deltas reconstruct the non-streaming response.
- Verify cancellation stops generation and releases resources.
- Verify concurrent requests do not affect each other's output.
- Verify prefix-cache reuse produces identical tokens and text, including a
  longer prompt that reuses a shorter cached prefix.
- Verify a fully cached prompt takes the cached-prefix path.
- Verify graph replay and fallback produce the same token sequence as a plain
  session, including an intentionally invalidated dynamic parameter buffer.
- Verify chunked prefill matches unchunked CPU logits and the greedy top-1
  token, and that one decode step after chunked prefill matches the CPU state
  produced by a single unchunked prefill.
- Verify invalid and oversized chunk sizes are rejected or clamped explicitly.
