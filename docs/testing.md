# Testing and Benchmarking

## 1. Principles

1. **Correctness before performance.** A fast kernel with incorrect logits is a
   regression, not an optimization.
2. **Reproducibility.** Every benchmark records the model file, quantization,
   ROCm and driver versions, sampling settings, warmup, and thermal conditions.
3. **Separate latency from throughput.** Single-request token/s and
   multi-request aggregate throughput are different metrics.
4. **Compare like with like.** Cross-framework comparisons use the same GGUF,
   prompt set, context length, sampling parameters, and hardware conditions.
5. **Test the seams.** The GGUF reader, tokenizer, planner, kernels, scheduler,
   and API each need independent tests in addition to end-to-end tests.

## 2. Correctness strategy

Correctness is established in layers, from format parsing to generated tokens:

```text
GGUF parsing and validation
        |
Tokenizer and chat template (token IDs)
        |
Tensor-level operator comparison vs CPU reference
        |
Logits comparison (tolerance)
        |
Greedy token sequence and stop behavior
        |
End-to-end chat and streaming behavior
```

A failure at any layer blocks the layers above it. Do not compensate for a
tokenizer mismatch by loosening logits tolerances.

### 2.1 Reference implementations

- **CPU reference:** straightforward, readable implementations prioritized for
  clarity, with documented accumulation precision. They are the primary oracle
  for tensor and operator tests.
- **Independent framework:** llama.cpp using the same GGUF is the primary
  external comparison for logits and token sequences. It is a reference, not an
  execution dependency.
- **Mathematical checks:** small hand-computed cases for normalization, RoPE,
  softmax, and quantization decode.

Reference code must not share the optimized kernel's implementation strategy;
otherwise a shared bug can pass both sides.

### 2.2 Tolerance policy

Tolerance is defined per stage, not only for final logits:

| Stage | Comparison | Policy |
| --- | --- | --- |
| Quantized weight decode | Reconstructed values vs exact reference | Exact for integer unpacking; documented tolerance for float scale application |
| GEMV / GEMM | Output tensor vs CPU reference | Absolute and relative tolerance per dtype |
| RMSNorm / RoPE | Output tensor vs CPU reference | Tight tolerance; test extreme values |
| Attention | Output vs CPU reference | Tolerance plus causal-mask and GQA-specific cases |
| Logits | Top-k values and ordering | Tolerance for values; exact top-1 for greedy tests |
| Tokens | Greedy sequence | Exact token IDs on the golden set |

The concrete numeric threshold for each stage is recorded with the test that
enforces it in the single shared table `tests/tolerances/tolerances.go` (which
documents the rationale for every constant) rather than as scattered literals.
It must be tight enough to catch a wrong quantization scale or a missing mask,
and loose enough to accommodate legitimate floating-point reassociation.
Per-operator tolerances do not bound network-level drift; a route change must
also clear the end-to-end chunk gate.

## 3. Test layers

### 3.1 GGUF reader tests

Checked-in rejection tests use synthetic and real fixtures to cover:

- valid single-file and split-file models;
- bad magic, unsupported version, truncated header, unknown metadata type;
- duplicate metadata keys and tensor names, zero dimensions, rank overflow;
- offsets that overlap, exceed the data section, or violate alignment;
- incomplete shards and tensors assigned to multiple shards;
- quantization block sizes that do not divide the tensor dimensions;
- missing required tensors, and inconsistent head/KV-head/head-dimension or RoPE
  section metadata;
- special-token ID range checks and non-Qwen chat-template rejection at render
  time.

Every rejection test asserts the error class and that the failed file is not
left mapped.

### 3.2 Tokenizer tests

Token IDs are the contract. Golden tests must cover:

- English and Chinese text;
- whitespace, newlines, punctuation, and emoji;
- special tokens and role-marker fragments;
- BOS/EOS insertion and suppression.

Multi-turn chat rendering and stop-string behavior are checked at the rendered
text level. Every golden token-ID case compares against hardcoded reference IDs,
and decoded text is checked as a secondary test.

### 3.3 Operator tests

For every operator and quantization type:

- random shapes, including non-aligned `M`, `N`, and `K`;
- small hand-checkable shapes;
- boundary values and extreme magnitudes;
- tensors with a single row or column;
- NaN/Inf behavior where defined;
- deterministic comparisons;
- CPU reference, GPU kernel, and library fallback where available.

Tests must cover the actual packed layouts used by GGUF, not only dense FP16
inputs.

Plan submission is also tested: unsupported dtypes, widths that violate the
block layout, batches above the measured limit, null buffers, and undersized
buffers must be rejected when the operation is added, not ignored at execution
time. `tests/hip/plan_validation_test.cpp` sweeps the whole `yuuka_op_code`
range: a null buffer set, a four-byte buffer set, and an out-of-range dtype
value must each be rejected for every opcode. The opcodes whose validators
never read a dtype field are listed explicitly in the test and their
out-of-range probe is accepted, so an opcode that starts reading the field
fails the test until the list is updated.

The route selector has native admission coverage in `tests/hip/route_test.cpp`
(rejects unknown or cross-family routes and a nonzero reserved word at plan-add)
and execution coverage across the native GEMV, paged, prefill
attention/recurrent, LM head, and MoE suites, which submit base opcodes plus
routes. `tests/hip/plan_validation_test.cpp` additionally requires every one of
the 22 numeric codes retired by ABI 51 to fail `yuuka_plan_add` with
`YUUKA_ERR_UNSUPPORTED` and an `unknown op code` message.

Each stage compares against an independent implementation and records its
tolerance in the test.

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

## 4. Cross-framework comparison

For llama.cpp comparisons:

- use the identical GGUF file and quantization;
- use the same prompt tokens, context length, and sampling parameters;
- compare logits at selected positions with a documented tolerance;
- compare greedy token sequences;
- run on the same device, power profile, and ROCm/driver version;
- record the llama.cpp build/commit and backend (HIP or Vulkan).

Differences in tokenizer or chat template must be resolved before comparing
model output. A text-only comparison is insufficient.

## 5. Test matrix

### 5.1 Correctness matrix

| Dimension | Values |
| --- | --- |
| Model | Qwen3.5-4B hybrid, Qwen3.6-35B-A3B MoE, Qwen3.8-Flash-Next, Qwen4-35B-A3B with a 40-layer text trunk plus one unexecuted MTP draft block, and tiny `qwen35`, `qwen35moe`, and `qwen4exp` fixtures |
| Quantization | F16, BF16, Q8_0, Q6_K, Q5_K, Q4_K, Q5_0, Q4_0, Q2_0, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_M, IQ4_NL, IQ4_XS |
| KV format | F32, F16, Q8_0 |
| Context | short, medium, maximum supported |
| Prompt language | English, Chinese, mixed |
| Batch | 1, small batch, continuous batch |
| Concurrency | 1, 2, 4 |
| Features | no cache, prefix cache, chunked prefill, graph replay, cancellation, speculative decoding including partial-accept rollback, routed and shared MoE experts, selected and grouped MoE kernels, IQ codebook experts |
| Backends | CPU reference, HIP GPU, library fallback |

`qwen35moe` runs on the CPU reference and the HIP executor; the HIP planner
rejects an expert dtype the MoE kernels cannot decode and any expert tensor
whose row width violates the block layout. The `qwen4exp` HIP
runtime has its own synthetic and real-model tests in section 3. The loader
rejects architectures outside the support table in [gguf.md](gguf.md).

NPU support is a future task and is not part of acceptance. The `npu-probe`
command remains a diagnostic check only.

### 5.2 Performance matrix

| Dimension | Values |
| --- | --- |
| Prefill length | 128 / 512 / 2048 / 8192 / 32768 tokens |
| Decode length | 128 / 256 tokens |
| Concurrency | 1 / 2 / 4 / 8 / 16 requests |
| Quantization | FP16, Q8_0, Q6_K, Q4_K, Q5_0, Q4_0 |
| Modes | latency and throughput |
| Comparison | llama.cpp HIP, llama.cpp Vulkan (same GGUF) |

Not every combination needs to run on every commit. The release gate is the
subset recorded in the model reports indexed by [benchmarks.md](benchmarks.md);
the remaining concurrency and quantization rows are tracked performance work for
the features they cover. A smaller tracked subset runs regularly. The longest
verified prompt and every unmeasured row are listed in each report's Known
limits.

## 6. Benchmark protocol

### 6.1 Required metadata

The required report metadata, including the model file name and hash,
environment, versions, build, and protocol fields, is defined in
[benchmarks.md](benchmarks.md#model-identity-and-environment). Every benchmark
run records those fields; a result without them is an anecdote, not a result.

### 6.2 Procedure

1. Start from a clean process and load the model.
2. Record load time and initial memory.
3. Run warmup iterations and discard them from performance results.
4. Measure steady-state prefill and decode separately.
5. Repeat each configuration enough times to report P50/P95/P99, not a single
   run.
6. Interleave configurations where practical to reduce thermal and clock bias.
7. Record clock, power, and throttling indicators if available.
8. Stop on thermal or power throttling and mark the result accordingly.

Do not compare results collected under different power profiles, clock states,
or background load without labeling the difference.

The HIP comparison driver uses the automatic packed HC down selection for
`qwen4exp` by default. Pass `-no-packed-hc-down` for the original-layout control
or `-packed-hc-down` to require the packed route. Pass `-disable-dense-f16` to
keep the int8/rocBLAS dense routes, `-disable-hc-q8` to keep the split
hyper-connection up projection and read-mix, and `-no-pair-fusion` to keep the
separate beta/alpha projections, so the qwen4exp Phase 2 and Phase 3 routes can
be compared on the same binary. The driver records model open time and resident
packed bytes on stderr. For the GPU attribution
benchmark, set `YUUKA_QWEN4_PACKED_HC_DOWN` to `0` for the control or `1` to
require the packed route, `YUUKA_QWEN4_DISABLE_HC_Q8=1` to keep the split
hyper-connection route, and `YUUKA_QWEN4_EXPERT_ROUTE=auto|mmq|q8|f32|f16` or
`YUUKA_QWEN4_DISABLE_MOE_F16=1` to fix the routed-expert route for A/B.
`YUUKA_QWEN4_NO_MOE_TILES=1` selects the legacy scatter and unpadded/flat MoE
work schedule for the attribution A/B, `YUUKA_QWEN4_NO_ROUTER_TILE=1`
selects the legacy 64x64 FP32 router tile for the P1.2 attribution A/B,
`YUUKA_QWEN4_NO_HC_COMBINE_NORM=1` keeps the split `HC_WRITE_COMBINE` and
`HC_NORM_QUANT_Q8` passes for the P2.2 attribution A/B, and
`YUUKA_QWEN4_NO_ATTENTION_FUSION=1` keeps the split QSA projection
norm/RoPE and paged KV write passes for the P2.3 attribution A/B, and
`YUUKA_QWEN4_NO_SHARED_EXPERT_FUSION=1` keeps the split shared-expert
gate/up, SwiGLU, and downstream-format passes for the P2.4 attribution A/B, and
`YUUKA_QWEN4_NO_W8A8=1` keeps the P2.4 row-major Q8_1 producers and legacy
direct Q8_0 tiles instead of the ABI 42 tiled/W8A8 route for the P3 A/B.
`YUUKA_QWEN4_HC_COMBINE_NORM_RESTAGE=1` selects the re-read operand of the
fused HC write/norm/quant kernel for the stage A/B measurement.
`YUUKA_QWEN4_NO_QSA_PIPELINE=1` (or `Qwen4ExpOptions.Tuning.Attention.DisablePipeline`)
selects ABI 46 `YUUKA_ROUTE_QSA_LEGACY`, keeping the pre-P5.3 dense WMMA route
and four-query sparse tile for the P5.3 attribution A/B, and
`yuuka_prefill_sweep --qsa-attn` compares the dense 128/512/2048 and sparse
depth-2048/8192 cells.
`YUUKA_QWEN4_NO_GDN_ROWSPLIT=1` (or `Qwen4ExpOptions.Tuning.Prefill.DisableGDNRowSplit`)
selects the prepared split-register recurrent route for the P5.4 attribution
A/B, and `yuuka_prefill_sweep --gdn` compares the prepared, fused row-split,
and chunkwise WY recurrent arms at 128/512/2048 rows.
`YUUKA_QWEN4_NO_QSA_DENSE_SPLIT=1` (or `Qwen4ExpOptions.Tuning.Attention.DisableDenseSplit`)
selects ABI 48 route 2 for the P5.5 QSA dense-split attribution A/B (or
`YUUKA_QWEN4_NO_QSA_PIPELINE=1` for the P5.3 legacy route), and
`YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP=1` (or
`Qwen4ExpOptions.Tuning.MoE.DisableSharedExpertOverlap`) keeps the P5.6 Q8_0 shared expert
serial on the main stream for the attribution A/B; the profiled parallel path
records each side operation's duration on its own stream, so side op times
overlap in wall time. For P6,
`YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE=1` (or
`Qwen4ExpOptions.Tuning.Prefill.DisablePairWide`) keeps the route-0 16-channel beta/alpha pair
for the attribution A/B and real-model gate, and
`YUUKA_QWEN4_NO_MOE_OUT_F16=1` (or `Qwen4ExpOptions.Tuning.MoE.DisableMoEOutF16`) keeps FP32
routed-expert down rows for the attribution A/B, real-model gate, and the
`yuuka`/`yuuka-server` HIP backends; both wide pair and F16 expert rows are the
gfx1151 fast-route defaults with those opt-outs. For the fast final tail,
`YUUKA_QWEN4_NO_PREFILL_TAIL_FAST=1` (or `Qwen4ExpOptions.Tuning.Prefill.DisableTailFast`)
keeps the tier-1 route for a 16..127-row final tail after a fast prefix, and
`-no-prefill-tail-fast` selects the same arm in `yuuka-compare`.

#### Persistent `-serve` mode and AB/BA round interleaving

For large models (such as 35B MoE weights on a 128 GiB UMA host), reloading
both engines per `(round, corpus, length)` dominates wall time while exceeding
UMA capacity if both engines stay resident concurrently. Both
`bench/prefill-compare` (`yuuka-compare -serve`) and
`bench/prefill-compare/llama` (`strix-compare --serve`) support a shared
line-delimited persistent mode driven by `bench/prefill-compare/interleave.py`:

- Keep at most one engine resident at a time: each round runs one engine across
  all requested `(corpus, length)` cases, exits it to release UMA memory, and
  then runs the other engine, alternating `yuuka`-first / `strix`-first (AB/BA)
  across rounds (10 model loads for 5 rounds instead of 90).
- `-decode-once` (`greedy-once` / `fixed-once`) keeps all warmup and timed
  prefill repetitions intact while running the 64-token continuation decode and
  greedy parity check only on the final timed repetition (`rep == reps - 1`),
  reducing decode steps when prefill throughput is the gate metric.
- **Cold-vs-serve calibration rule**: before adopting `-serve` numbers as an
  official baseline or phase record, run a matched 1-round comparison using
  `interleave.py --mode serve` vs `--mode cold` on the same host and confirm
  any tok/s delta stays within normal round-to-round spread. If the offset
  exceeds run-to-run noise, keep `--mode serve` for fast iteration and use
  `--mode cold` for official baseline records.

### 6.3 Test inputs must expose the failure

Choose test inputs that make the mistake under test visible, and say so in the
test. A kernel that applies a gate with the wrong exponent can agree with a
correct kernel at one input and differ by more than the tolerance at another.
The rules:

- For every decay, gate, scale, or mask the kernel applies, pick at least one
  test value where applying it and not applying it differ by far more than the
  tolerance.
- Compare against an independent implementation, not only against the path being
  replaced: the two device paths can share a mistake, and one of them is usually
  the reference the other is compared against.
- State the input choice in the test so the reason survives the next edit.

### 6.4 What to measure separately

- model load and first-use warmup;
- tokenizer and prompt preparation;
- queue wait and admission;
- pure prefill GPU time;
- pure decode GPU time;
- sampling and detokenization;
- kernel launch and host scheduling overhead;
- KV-cache read cost;
- end-to-end request latency;
- model size and batch-size effects.

Isolated kernel benchmarks are necessary but not sufficient. A kernel that wins
in isolation can lose end-to-end because of launch overhead or occupancy.

Per-operation attribution is a diagnostic step, not a benchmark result. Use it
to rank work, then confirm any accepted change with the protocol above and
record it in the model's benchmark report. Attribution instrumentation adds a
submission gap per operation, so its totals exceed a release run. In
`BenchmarkRealQwen4GPUAttribution`, `YUUKA_QWEN4_PROFILE_PREFIX` accepts a
comma-separated list (for example `0,2048,4096,7680`) to profile multiple
context prefixes in a single model load.

## 7. Metric definitions

| Metric | Definition |
| --- | --- |
| **TTFT** | Time from request arrival to the first streamed token, including queueing and prefill. Report queue wait separately if possible. |
| **TPOT** | Mean time per output token after the first token, measured over the decode phase. |
| **Inter-token latency** | Distribution of individual gaps between output tokens; report percentiles. |
| **Prefill tok/s** | Prompt tokens divided by prefill duration, excluding queue wait. |
| **Decode tok/s** | Generated tokens divided by decode duration. For batches, report aggregate and per-request values. |
| **Aggregate throughput** | Total output tokens per second across concurrent requests. |
| **Effective weight bandwidth** | Weight bytes read per second implied by decode throughput; label it as an effective estimate, not a hardware counter. |
| **Peak RAM / device memory** | Maximum resident memory during the run, including KV and workspace. |
| **Occupancy / LDS / VGPR** | Profiler-reported kernel resource usage, recorded per tracked kernel. |

## 8. Reporting template

The report layout, section order, and per-table fields are defined in
[benchmarks.md](benchmarks.md#report-structure). Every model report records the
model identity block and the protocol row for each table. A benchmark result
without that metadata is an anecdote, not a result.

## 9. Regression gates

### 9.1 Correctness gates

- Golden token sequences must match exactly for greedy decoding.
- Logits must remain within the documented tolerance.
- Tokenizer golden tests must pass exactly.
- No test may be skipped or loosened to accommodate a kernel change without an
  explicit review decision.

### 9.2 Resource gates

- Repeated request cycles must not grow KV or scratch usage without bound.
- Cancellation and error paths must return all blocks and buffers.
- Graph replay must not retain per-request resources after completion.
- A model reload must not leak device memory.

### 9.3 Performance gates

Performance gates are defined after the first stable baseline, using measured
run-to-run variance. A change is blocked if it causes a statistically
significant regression on a tracked shape outside the accepted noise band.
Thresholds must be recorded with the baseline; do not invent a universal
percentage before measurement.

## 10. CI and test execution

| Tier | Environment | Contents |
| --- | --- | --- |
| **Unit** | Any Linux machine | GGUF parser, tokenizer, metadata mapping, CPU reference, paged KV allocator/prefix cache, scheduler and serving state machines |
| **GPU correctness** | gfx1151 runner | Kernel tests, end-to-end generation, logits comparison |
| **GPU performance** | gfx1151 runner, controlled power profile | Tracked benchmark subset, nightly or per-release |
| **Compatibility** | gfx1151 runner | llama.cpp HIP/Vulkan comparison on the same GGUF |

The canonical build, test, and formatting commands are defined in
[AGENTS.md](../AGENTS.md) section 11 and must stay working. They are executed by
one script, `scripts/check_clean_build.sh`, which is the single source of the
gate: the CI workflows call it and the command list below mirrors it. The `hip`
build tag is required for the HIP executor and its Go binding; the default build
does not require the native shared library.

```bash
scripts/check_clean_build.sh                   # Go/CPU tiers (workspace snapshot)
scripts/check_clean_build.sh --hip             # + CMake build, CTest, HIP Go tier
scripts/check_clean_build.sh --hip --quick     # fast CTest subset (-LE slow), no real-model run
scripts/check_clean_build.sh --head [--hip]    # test HEAD archive instead
```

By default the script snapshots the working tree (all tracked files plus
untracked, non-ignored files) into a temporary directory so uncommitted edits
and newly added files are verified, and `gofmt -l` covers that snapshot's Go
files. Pass `--head` (alias `--committed`) to export `HEAD` with `git archive`
instead; CI runs on a clean checkout, so both modes check the same tree there.

The CPU tier runs `gofmt -l` over the snapshot's Go files, `go vet ./...`,
`go vet -tags hip ./...`, `go vet -tags 'hip profile' ./...`, `go build ./...`,
`go test -race ./...`, the standard-library-only unit tests for the
`interleave.py` harness via `python3 -B -m unittest discover -s
bench/prefill-compare -p '*_test.py'`, both generator consistency gates
(`python3 scripts/gen_opinfo.py --check` and `python3
scripts/gen_quant_traits.py --check`), the documentation consistency check
(`python3 scripts/check_doc_consistency.py`: ABI version parity, `yuuka_op`
field order, `ops.def` active opcode table, retired-comment scan, AGENTS.md §3
bounds, doc index and relative links), and explicit
`go test -run . ./tests/opbindings ./tests/kernelpolicy` (pure Go, no cgo, so
route/trait/ABI parity and layer/env/LDFLAGS safety gates run on CPU-only PRs).
The `--hip` tier builds the native library and C tests first, runs CTest, then
sources `scripts/hip_env.sh` for the snapshot `build` directory (setting
`CGO_LDFLAGS` so cgo links and loads the just-built `.so`, never a stale one)
before `go build -tags hip ./...` and `go test -race -short -tags hip ./...`.
When `YUUKA_TEST_QWEN4_MODEL` is set and `--quick` is not passed it also runs
`go test -race -tags hip ./engine/gpu/qwen4exp -run 'TestRealQwen4ExpGPU'`. `--hip
--quick` runs `ctest -LE slow` (27 fast tests excluding the 7 `slow`-labeled
kernel suites; full CTest has 34 tests) and skips the real-model run.

Negative and concurrency coverage in the native suite includes
`hip_plan_span_validation` (offset/span/overlap and launcher parameter negative
cases), `hip_plan_lifetime` (buffer release/retain and close-status contract),
`hip_plan_parallel` (side-stream range submission and failure joins), and
`hip_plan_validation` (route/flag/range rejections); Go concurrency tests run
under `go test -race` and `go test -race -short -tags hip` in the gates. Native
CMake targets do not currently wire AddressSanitizer by default; native memory
safety evidence comes from bounds validators, negative CTest suites, C++
`-Wall -Wextra -Werror`, and buffer/plan lifetime tests rather than a claimed
ASan CI job.

Real-model tests that compare greedy decode against the llama.cpp-derived
reference (`TestRealQwen4ExpGPUDecode`) require a prebuilt `strix-llama.cpp`
tree with `build/bin/libllama.so` and `libggml-base.so`; by default they look in
`$HOME/strix-llama.cpp`, or in `YUUKA_TEST_LLAMA_ROOT` when set. Tier-2 real-model
gates are explicitly opt-in via `YUUKA_TEST_QWEN4_FAST_NUMERICS=1` and
`YUUKA_TEST_QWEN4_PACKED_HC_DOWN=1` alongside `YUUKA_TEST_QWEN4_MODEL`.

Tests that require a real model or a GPU are opt-in. They skip with a clear
message when the prerequisite is absent and must never silently pass. Large
model files are not committed to the repository; deterministic tiny GGUF
fixtures are generated at test time.

Profiling, attribution, and real-model benchmark harnesses live in the same
package as the correctness tests so they can reach unexported internals, but
they are gated behind the `profile` build tag and are not compiled into the
correctness binary. Run them explicitly:

```bash
go test -tags 'hip profile' -run TestGPUProfile -v ./engine/gpu/qwen35
go test -tags 'hip profile' -run '^$' -bench BenchmarkRealQwen4 ./engine/gpu/qwen4exp
```

### 10.1 Linking `libyuuka_hip` from Go and build-directory overrides

Go cgo link directives are centralized in exactly one file,
`backend/hip/hip_link.go` (`#cgo LDFLAGS: -L${SRCDIR}/../../build -lyuuka_hip
-Wl,-rpath,${SRCDIR}/../../build`); other `backend/hip/*.go` files carry only
`#cgo CFLAGS` include paths (enforced by
`tests/kernelpolicy.TestSingleCgoLinkDirectiveFile`). That single default
fallback supports `cmake -S . -B build && cmake --build build` followed by
plain `go test -tags hip ./...` with no environment variables.

Because cgo evaluates external `CGO_LDFLAGS` **before** `#cgo LDFLAGS`, an
override `-L<dir>` and `-Wl,-rpath,<dir>` precede the default paths at link time
and in ELF `RUNPATH`. To guarantee tests link and load the `.so` you just built
after editing C++ code, use one of these supported flows:

1. Recommended script (CMake build + CTest + HIP Go tests against fresh `.so`):

   ```bash
   scripts/build_and_test_hip.sh                                # build/ default
   scripts/build_and_test_hip.sh --build-dir out --arch native  # custom -B dir, native arch
   scripts/build_and_test_hip.sh --skip-ctest -- -run TestFoo ./backend/hip/
   ```

2. Manual environment override for an existing build tree or install prefix:

   ```bash
   source scripts/hip_env.sh build          # or an absolute out/ dir, or install prefix
   go test -tags hip ./backend/hip/
   ```

   `hip_env.sh` exports `CGO_LDFLAGS="-L<abs_lib> -lyuuka_hip
   -Wl,-rpath,<abs_lib>"`, `YUUKA_HIP_LIB_DIR`, and prepends `pkgconfig` to
   `PKG_CONFIG_PATH`. `CGO_LDFLAGS` can also be passed directly for one-off
   builds.

3. pkg-config (`yuuka_hip.pc` is generated by CMake both in the build tree at
   `build/pkgconfig/yuuka_hip.pc` and for installation): set
   `PKG_CONFIG_PATH` to that directory and use `#cgo pkg-config: yuuka_hip`.
   Installed headers live in `<prefix>/include/yuuka/` and the install `.pc`
   exports both `-I${includedir}` (`#include <yuuka/yuuka_hip.h>`) and
   `-I${includedir}/yuuka` (`#include "yuuka_hip.h"`).

4. `cmake --install` distribution without source-tree paths: install headers
   to `${CMAKE_INSTALL_INCLUDEDIR}/yuuka/` and library to
   `${CMAKE_INSTALL_LIBDIR}` (`cmake --install build --prefix /path/prefix`).
   The installed library carries no source/build `RUNPATH`, and the install
   `.pc` uses `prefix=${pcfiledir}/../..` so relocating the prefix works. For a
   self-contained binary directory layout `bin/app` + `lib/libyuuka_hip.so`
   build with literal `$ORIGIN` single-quoted:
   `CGO_LDFLAGS='-Wl,-rpath,$ORIGIN/../lib' PKG_CONFIG_PATH=/path/prefix/lib/pkgconfig go build ...`
   (`$ORIGIN` must not be expanded by the shell). By default installed `.pc`
   `Libs` omits rpath so the packager or runtime environment controls library
   search; setting rpath explicitly is shown above.

`CMAKE_HIP_ARCHITECTURES` may be `gfx1151`, `native`, unset, or a semicolon list
such as `gfx1151;...`. For `native`/unset the feature gate resolves host agents
with `rocm_agent_enumerator` so gfx1151-only feature macros are enabled iff a
gfx1151 agent is present (the list string `gfx1151` works identically); those
feature macros live on the `yuuka_gfx1151_features` interface target via
`target_compile_definitions` linked by the library and any direct-source
targets (no source-file `COMPILE_DEFINITIONS` overwrites).

Configuring a HIP build whose resolved architectures do not contain `gfx1151`
fails, because the measured feature paths would be compiled out and the native
suite would then validate the portable kernels instead of the ones the
reference part ships. `-DYUUKA_ALLOW_PORTABLE_HIP=ON` is the explicit opt-out
and downgrades that failure to a warning.
`scripts/check_clean_build.sh --hip` passes
`-DCMAKE_HIP_ARCHITECTURES=gfx1151`, so the gate always builds the reference
part. The native ABI smoke test derives its capability expectation from the
architecture the library reports for the opened device rather than from a build
definition, so a build that compiled the measured paths out cannot pass on a
gfx1151 device.

Verified locally on gfx1151 (ROCm 10.1 / HIP 7.16): source `build/` default
link; custom build dir with `CMAKE_HIP_ARCHITECTURES=native` (gfx1151 features
enabled with no compiled-out warning) linked via `hip_env.sh` (`ldd` showed
that custom directory's `libyuuka_hip.so`); `cmake --install` to a temporary
prefix compiled a `#cgo pkg-config: yuuka_hip` program reporting `abi=54` and a
relocated copy ran from `/tmp` via `$ORIGIN/../lib` rpath; and
`scripts/build_and_test_hip.sh` rebuilt and relinked `libyuuka_hip.so` after
touching a bridge source before running Go tests.

### 10.2 PR CI gates, fork safety, and required checks

`ci.yml` runs on every PR and push to `main` on hosted `ubuntu-latest` (pure CPU,
no ROCm): it executes `scripts/check_clean_build.sh` (CPU tiers above,
including `go vet -tags hip`). Limitation: hosted CPU runners cannot link
`libyuuka_hip.so` or run CTest without installing ROCm; native compilation and
ABI linking are covered by `hip.yml` on the self-hosted gfx1151 host.

`hip.yml` (`gfx1151 native and HIP tests`) triggers on `workflow_dispatch`
(optional `quick` boolean and reviewed `pr_ref`), nightly `schedule`, and
`pull_request` (`opened`, `synchronize`, `reopened`, `labeled`). Safety rules:

- Job-level `if` allows `pull_request` events onto the self-hosted runner only
  when `head.repo.full_name == github.repository` (same-repo branch PRs), or
  for a `labeled` event whose label is `run-hip`. Fork PR open/synchronize
  events never start a runner job (`permissions: contents: read` only).
- Same-repo automatic PR runs execute `check_clean_build.sh --hip --quick`
  (fast CTest subset + `go test -race -short -tags hip`, no secrets, no long
  benchmarks or real-model runs). A job-level timeout of 90 minutes and a
  `concurrency` group (`cancel-in-progress: false`) serialize GPU access on
  the shared runner. Long benchmarks stay in separate benchmark workflows and
  never block PRs.
- Fork PRs require a maintainer to review the diff and either add the
  `run-hip` label or run `workflow_dispatch` with a reviewed `pr_ref`. Fork
  label runs execute the full native CTest and HIP Go suites **without any
  repository secrets** (`YUUKA_TEST_*` explicitly empty so the real-model run
  skips with an explicit message). Secrets are passed only as `env` on the
  full-tier step restricted to non-PR or same-repo-PR events and are never
  echoed by scripts. `pull_request_target` is deliberately not used because
  checking out untrusted fork code in that context risks token/secrets
  exposure. `tests/kernelpolicy.TestHIPWorkflowForkSafety` pins these workflow
  invariants.
- On failure the workflow uploads `build/Testing/Temporary/` logs for 7 days
  and prints local reproduction commands (`scripts/check_clean_build.sh
  --hip` and `scripts/build_and_test_hip.sh`).

Making the GPU gate required is a repository setting (not expressible in
workflow YAML): in GitHub go to **Settings -> Rules -> Rulesets** (or
**Settings -> Branches -> Add branch protection rule**) for `main`, enable
**Require status checks to pass before merging**, search and add the exact job
check name `gfx1151 native and HIP tests`, and save. Note that a required GPU
check on a fork PR stays pending until a maintainer applies `run-hip` or
dispatches the workflow after review; branch admins may merge reviewed fork
PRs with override if policy allows. `tests/opbindings`, `tests/kernelpolicy`,
generator `--check`, and `go vet -tags hip` all run in the PR-blocking CPU
`ci.yml` gate without GPU hardware.

### 10.3 Execution tiers and `-short` scope

To keep iterative feedback fast without weakening correctness coverage, run
checks in three tiers:

1. **Fast development loop** (after each kernel or runtime edit):
   - Targeted Go package tests (`go test ./<pkg>/...`),
   - Parallel CTest (`ctest --test-dir build -j4 --output-on-failure`, or `-R hip_prefill` to target the four split prefill suites `hip_prefill_wmma`, `hip_prefill_mmq`, `hip_prefill_blas_bf16`, and `hip_prefill_attention_recurrent`),
   - Fast race check: `go test -race -short ./...` (and `-tags hip` on ROCm hosts).
   Under `-short`, only the opt-in full-weight real-model forward tests
   (`TestRealQwen4ExpCPUAlignment`, `TestRealQwen4ExpGPUDecode`, and
   `TestRealQwen4ExpGPUPrefill`) are skipped; all unit, synthetic GPU, metadata,
   and concurrency tests still run under `-race`.
   **Coverage limit:** at the architecture-audit baseline, 52,385 of 85,849 Go
   lines are behind `//go:build hip && linux`, so the default `go test ./...`
   commands do not compile or exercise that range at all, and the HIP Go tier
   runs with `-short`. This is intentional; run the full `--hip` gate (CMake,
   CTest, `go test -race -short -tags hip ./...`, and the real-model test) for
   any change under the HIP build constraint.
2. **Phase-end gate** (before closing an optimization slice or PR):
   - Full parallel CTest (`ctest --test-dir build -j4 --output-on-failure`),
   - `go test -race -short -tags hip ./...`,
   - Real-model GPU decode and prefill tests (`go test -tags hip -v ./engine/gpu/qwen4exp -run 'TestRealQwen4ExpGPU'`), which share a single lazy-loaded `Qwen4Model` across both tests via `TestMain` cleanup while keeping isolated per-test page tables and sessions.
3. **Full release / milestone gate** (before phase sign-off or release):
   - Full `go test -race ./...` (and `-tags hip`) **without** `-short`,
   - Interleaved acceptance benchmark (`interleave.py --mode serve`, calibrated against `--mode cold` per section 6.2).

## 11. Milestone acceptance

This document defines how phase acceptance is measured: the correctness layers
above, the benchmark protocol, and the reporting metadata. A phase is not
complete because code merged; it is complete when its acceptance evidence is
recorded and reproducible. The phase gates are listed in
[AGENTS.md](../AGENTS.md) section 8.
