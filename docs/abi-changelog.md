# ABI Changelog (Historical Reference)

This file is the archive of per-ABI feature history. It is **not** the current
contract: for the current ABI version, `yuuka_op` layout, plan validation, and
active opcode/route table see [architecture.md](architecture.md#61-abi-rules)
and the single-source tables `backend/hip/bridge/ops.def` and
`backend/hip/bridge/quant_traits.def`. Entries are ordered by the ABI version
where they were introduced; later entries (especially ABI 51 removing the 22
variant opcodes and ABI 53 removing C-side `getenv` and launcher shape branches)
supersede earlier variant names and parameter mechanisms. Kernel performance
measurements and register/LDS figures belong to `benchmarks/` and
`plans/` reports rather than this file.

- ABI 21 reports packed BF16 HC down support for the opened device and native
  build through `yuuka_device_info`.

- ABI 22 adds the packed HC activation flag to the existing packed HC down GEMM.
  The plan validates and marks its preceding norm when the GEMM is appended.

- ABI 23 adds the F16 WMMA routed-expert prefill ops `MOE_GATE_UP_F16` and
  `MOE_DOWN_F16` with their compact-assignment argument layouts.

- ABI 24 adds the wide F16 dense GEMM path `YUUKA_GEMM_PATH_F16_128` to the
  existing `GEMM` opcode. It takes Q8_0, BF16, F16, Q4_K, Q5_K, Q6_K, or IQ4_XS weights with FP32
  activations at 128 or more rows.

- ABI 25 adds the Qwen4 Q8_0 `HC_NORM_QUANT_Q8` and `HC_UP_READ_MIX_Q8` prefill
  hyper-connection ops. The chunk-policy and QSA
  work above it is plan-level selection and reuses existing opcodes.

- ABI 27 adds the two flags of the Phase 7 register-resident routed-expert
  route on the existing `MOE_GATE_UP_F16` / `MOE_DOWN_F16` opcodes:
  `YUUKA_OP_FLAG_MOE_F16_REFERENCE` selects the LDS weight-block reference
  route and `YUUKA_OP_FLAG_MOE_OUT_F16` writes the down rows as F16. No opcode
  was added.

- ABI 28 adds `MOE_REDUCE_HC_COMBINE_Q8`, the Phase 7 fusion of the
  routed-expert reduce, the hyper-connection residual update, and the next
  mixer's norm, Q8_1 quantization, and injection into one pass over the expert
  rows. It reuses `YUUKA_OP_FLAG_MOE_OUT_F16` for F16 expert rows, carries
  the norm-operand selection in `u[1]`, and selects the injection weight layout
  (Q8_0 default, or Q4_K/Q5_K/Q6_K) in `u[2]`.

- ABI 29 adds `YUUKA_OP_FLAG_F16_ACT` to the wide F16 dense GEMM path: buf1 is
  a pre-converted F16 activation copy, and `u[2]`/`u[3]` select the 128- or
  256-channel tile and the 256- or 512-thread wave layout. The F16 copy is the
  round-to-nearest image of the FP32 activations, so the route stays
  bit-identical to the FP32-activation form.

- ABI 30 adds `YUUKA_OP_FLAG_QSA_SINGLE_ROW` to `QSA_ATTENTION`: the 8:1 group
  keeps the single-row sparse WMMA tile instead of the four-query packed tile.
  No opcode was added.

- ABI 31 adds the fused SSM convolution. `YUUKA_OP_FLAG_SSM_CONV` lets the wide
  F16 dense GEMM epilogue apply the four-tap depthwise convolution and write the
  raw tile-boundary rows and the FP32 taps through the extra buffer slots;
  `YUUKA_OP_FLAG_SSM_CONV_APPLIED` lets `RECURRENT_CHUNK` patch that projection's
  boundary rows and skip the standalone convolution. No opcode was added.

- ABI 32 removes `yuuka_gemm_mmq_packed`, the benchmark-only predecoded Q6_K
  entry point. Its packed tile layout had no production producer or consumer;
  the `yuuka_q6k_prepack` benchmark prototype and the packed sweep cells were
  removed with it. No opcode was added or removed.

- ABI 33 adds the `route` selector to `yuuka_op` (with a reserved alignment
  word) and expresses the MoE expert and LM head variants as routes on their
  base opcodes: `MOE_GATE_UP`/`MOE_DOWN` take `YUUKA_ROUTE_MOE_{GROUPED,
  GROUPED_WS,Q8,MMQ,F16,SELECTED}`, and `LM_HEAD` takes
  `YUUKA_ROUTE_LM_HEAD_{STREAMING,WIDE}`. The eleven variant opcodes
  (`MOE_GATE_UP_*`, `MOE_DOWN_*`, `LM_HEAD_WS`) are deprecated but still
  dispatch through the same validators for the compatibility window; the Go
  planner emits the base opcode plus the route, so a new route no longer adds
  an opcode. ABI 51 later removed the deprecated values.

- ABI 34 routes the remaining variant families: `GEMV`, `RMSNORM`,
  `RMSNORM_HEADS`, `ROPE`, and `EMBEDDING` take their `*_BATCH` route,
  `KV_WRITE` takes `YUUKA_ROUTE_KV_WRITE_{BATCH,PAGED,PAGED_BATCH}`,
  `ATTENTION` and `ATTENTION_PREFILL` take their `PAGED` route, and
  `MOE_ROUTE` takes `YUUKA_ROUTE_MOE_ROUTE_SELECTED`. The eleven variant
  opcodes they replace (`GEMV_BATCH`, `RMSNORM_BATCH`, `RMSNORM_HEADS_BATCH`,
  `ROPE_BATCH`, `KV_WRITE_BATCH`, `EMBEDDING_BATCH`, `KV_WRITE_PAGED`,
  `KV_WRITE_BATCH_PAGED`, `ATTENTION_PAGED`, `ATTENTION_PREFILL_PAGED`,
  `MOE_ROUTE_SELECTED`) stay declared and dispatch unchanged for the ABI 34
  compatibility window (removed in ABI 51). Plan-add also rejects a nonzero reserved word, which
  ABI 33 documented as required. The graph-capture policy is per route for the
  three opcodes whose dense and paged forms differ.

- ABI 35 adds `HC_CONCAT`, the batched FP32 interleave that builds the MTP
  draft block's `[rows*streams, 2*hidden]` input from `[rows,hidden]`
  normalized token embeddings and shifted `[rows,streams,hidden]` target
  hidden rows. It lets MTP prefill write draft KV in row blocks instead of one
  full draft-block step per prompt token.

- ABI 36 adds `DYNAMIC_ADVANCE`, the graph-only device update of the dynamic
  position slot by `n[0]` with no buffer slots. The MTP draft-step graph uses it
  to chain position updates without host scalar arguments; direct execution
  without the graph parameter buffer is rejected.

- ABI 37 adds the padded-bucket F16 routed-expert schedule.
  `YUUKA_OP_FLAG_MOE_F16_TILES` makes `MOE_ROUTE` write 16-row-padded compact
  buckets (padding rows are -1 with zero weights) and an occupied
  `(expert, token-tile)` descriptor list into `buf[9]`, using the new
  `yuuka_moe_f16_tiles_layout` helper; `MOE_GATE_UP_F16` and `MOE_DOWN_F16`
  consume the padded buckets and the `buf[7]` descriptor list, one workgroup per
  `(expert, token tile, channel tile)`. `YUUKA_OP_FLAG_MOE_LEGACY_SCATTER`
  restores the one-thread-per-expert ordered scatter for A/B measurement, and
  `yuuka_moe_padded_rows` gives the padded assignment-buffer bound. No opcode
  was added and the unpadded route remains the bit-exactness oracle.

- ABI 38 adds `YUUKA_OP_FLAG_F32_ROUTER_LEGACY` on the F32 2048->256 GEMM on
  path AUTO or WMMA for 1..4096 rows. It keeps the legacy 64x64 FP32 router
  tile instead of the wide 104x256 tile selected from 256 rows. Both tiles keep
  one ascending-K FP32 accumulator per output and are bit-identical; the flag is
  an A/B measurement switch and adds no opcode.

- ABI 39 adds `HC_WRITE_NORM_QUANT_Q8` (opcode 78), the prefill-only fusion of
  `HC_WRITE_COMBINE` and `HC_NORM_QUANT_Q8`: one workgroup updates a
  four-stream residual row, stages it in LDS, reduces the per-stream norm
  scales, and emits the Q8_1 digits, block scales, and next-mixer injection
  gates with the split kernels' arithmetic and reduction order. The updated
  residual and every output are bit-identical to the split pair. The injection
  input and output may share a buffer range; every other writable overlap is
  rejected. `Options.DisablePrefillHCCombineNorm` selects the split pair for
  A/B measurement.

- ABI 40 adds `YUUKA_OP_FLAG_ATTN_NORM_ROPE` and
  `YUUKA_OP_FLAG_ATTN_KV_STORE` to the wide F16 dense GEMM. The first fuses
  per-head RMSNorm and RoPE into the query and indexer query projection
  epilogues; the second fuses the paged KV store, alone for the value
  projection and with the norm/RoPE mode for the key projection. The epilogues
  reproduce the split reduction order and RoPE arithmetic bit for bit, write
  F32/F16 KV rows as 16-byte vectors or Q8_0 rows through the split per-block
  quantization, and read the execution position so they are excluded from
  graph capture. `Options.DisablePrefillAttentionFusion` selects the split
  passes for A/B measurement. The 128-wide indexer key projection and its block
  pooling remain split.
ABI 17 lets a prefill HC norm write a packed BF16 copy alongside its FP32
output. ABI 19 lets both HC norm forms accumulate the four-channel injection
gate from the exact FP32 normalized registers into a caller-owned ping-pong
buffer, and lets the norm omit its FP32 copy when that fused injection is
active. The planner alternates the two injection buffers so a single plan
operation reads one and writes the other. The fused up/mix operation writes the
mixed row into the existing plan buffer. Compact MoE tiling and native sparse
QSA reuse device-local LDS within their existing operations. The operator and
dispatch details are described in the
[kernel contracts](kernels.md#57-hyper-connections).

- ABI 41 adds `GEMM_SWIGLU_Q8_TILED` (opcode 79), the fused Q8_0 shared-expert
  gate/up MMQ pair writing `silu(gate*x)*up` directly in the 576-byte tiled Q8
  activation layout (16 tokens x 32 values: two 256-byte WMMA-fragment halves
  plus 16 FP32 scales), and `YUUKA_OP_FLAG_MMQ_TILED_ACT` on the Q8_0 MMQ GEMM
  to consume that layout without a row-major Q8_1 pass. The pair's quantized
  tile and the tiled consumer's FP32 output are bit-identical to the split
  MMQ pair, `SILU_MUL`, `QUANT_Q8_1`, and row-major MMQ route. The same ABI
  adds `YUUKA_OP_FLAG_SWIGLU_OUT_F16` and `YUUKA_OP_FLAG_SILU_OUT_F16` so the
  shared-expert SwiGLU producer can write the down projection's F16 activation
  directly, matching `CAST_F16` byte for byte.
  `Options.DisablePrefillSharedExpertFusion` selects the split route for A/B
  measurement.

- ABI 42 adds the W8A8 blocked Q8_0 WMMA GEMM and short-tail kernel for tiled
  Q8 activations, plus `YUUKA_OP_FLAG_MMQ_TILED_LEGACY`,
  `YUUKA_OP_FLAG_MMQ_SILU_F16`, `YUUKA_OP_FLAG_Q8_TILED_OUT`, and
  `YUUKA_OP_FLAG_HC_INPUT_F16`. With `MMQ_TILED_ACT`, `GEMM` path MMQ with
  Q8_0 weights now dispatches the blocked kernel by default; the legacy flag
  keeps the direct tiled tile for A/B, the SILU flag fuses the HC scaled-SiLU
  F16 epilogue, and the HC flag makes `HC_UP_READ_MIX_Q8` read F16 low-rank
  rows. The tiled-output flag extends `QUANT_Q8_1`, `SILU_MUL_QUANT_Q8_1`,
  `HC_NORM_QUANT_Q8`, `HC_WRITE_NORM_QUANT_Q8`, and
  `MOE_REDUCE_HC_COMBINE_Q8` to write the 576-byte tiled layout directly while
  leaving the validated row-major scale buffer unwritten. Every native W8A8,
  tiled-producer, and F16 consumer output is bit-identical to the split route,
  and `Options.DisablePrefillW8A8` selects the P2.4 route for A/B.

- ABI 43 adds `YUUKA_OP_FLAG_MOE_F16_WIDE` for the 512-thread wide-output
  F16 routed-expert tile on the tiled route: gate/up covers 128 gate plus 128
  up channels and down covers 256 hidden channels, sharing one activation
  stage across twice the output rows while keeping the per-wave accumulator
  tile and K order. The wide path prefetches one activation and packed IQ
  weight stage ahead, hoists the block scale, stages the IQ2/IQ3 codebook and
  sign-mask tables in LDS, and shares the 16-value IQ span decode between both
  half-waves; the result is bit-identical to the 256-thread tiled arm.
  `Options.DisableMoEF16Wide` / `YUUKA_QWEN4_NO_MOE_F16_WIDE=1` restores the
  narrow tiled route for A/B.

- ABI 44 adds `YUUKA_ROUTE_GEMM_F16_LEGACY` on the wide F16 dense GEMM
  path. The default route runs the register-prefetched wide kernel: the next
  K64 activation tile and decoded weight spans are loaded/decoded into
  registers while the current stage's WMMA chain runs, with a `sched_barrier`
  before the matrix work and a commit at the stage boundary. Wide outputs with
  at least 16 256-channel blocks group four channel blocks per token tile in
  block order, while narrower outputs keep the weight-fastest order. The legacy
  route keeps the pre-P5.1 loop and launch order; both are bit-identical.
  `Options.DisablePrefillDensePrefetch` / `YUUKA_QWEN4_NO_DENSE_PREFETCH=1`
  selects the legacy route for A/B.

- ABI 45 adds `YUUKA_ROUTE_HC_MIX_LEGACY` on `HC_UP_READ_MIX_Q8` and
  `YUUKA_HC_MIX_INPUT_SCALED_SILU` as its `u[1]` input selector. Route 0 stages
  16-token chunks of sigmoid gates and residual rows in the reused 32 KiB LDS
  and computes each 32-channel row with coalesced float4 loads/stores in the
  legacy four-stream reduction order; route 1 keeps the pre-P5.2 lane-shuffle
  epilogue, and `u[1]=1` folds `hc_scaled_silu(value, f[0])` into the FP32 input
  stage. Both routes and both input modes are bit-identical; the production
  route falls back to the legacy epilogue for a non-16-byte-aligned scales
  pointer. `Options.DisablePrefillHCMixRetile` /
  `YUUKA_QWEN4_NO_HC_MIX_RETILE=1` restore the legacy epilogue and standalone
  `HC_SCALE_SILU` pass for A/B.

- ABI 46 adds `YUUKA_ROUTE_QSA_LEGACY` on `QSA_ATTENTION`. Route 0 runs the
  P5.3 software-pipelined packed F16 tiles on the fast 8:1 256-wide prefill
  route: dense windows use 16 query rows by two heads per block and sparse
  windows pack four query rows over their selected-block union, with 16-key
  tiles, transposed V in LDS, next K/V registers prefetched one tile ahead,
  S(next) overlapped with PV(cur), softmax(next) overlapped with staging
  V(next)/K(next+1), and LDS-only barriers. Route 1 keeps the pre-P5.3 dense
  WMMA route and four-query sparse tile for A/B measurement; the two routes have
  different rounding. Unknown QSA routes and a nonzero route on the selector or
  indexer ops are rejected at plan-add time. `Options.DisablePrefillQSAPipeline`
  / `YUUKA_QWEN4_NO_QSA_PIPELINE=1` select the legacy route.

- ABI 47 adds `YUUKA_ROUTE_GDN_ROWSPLIT` on `RECURRENT_CHUNK`. Route 1 runs
  the fused per-value-head row-split recurrence with one 256-thread block per
  value head, two value columns per lane over four 32-row key slices, four-token
  windows staged in LDS with three windows prefetched in registers, fused q/k
  L2 normalization and gate activations, and the fused gated RMSNorm epilogue.
  Its arithmetic is bit-identical to the prepared split-register route. Route 1
  requires state=128, an 8-byte aligned state offset, and no chunk/prepared
  scratch slots; route 0 keeps the existing chunkwise, prepared, and
  split-register selection. `Options.DisablePrefillGDNRowSplit` /
  `YUUKA_QWEN4_NO_GDN_ROWSPLIT=1` keep the prepared route 0 for A/B, and the
  chunkwise WY route remains selectable through buf12.

- ABI 48 adds `YUUKA_ROUTE_QSA_PIPE_UNSPLIT` (route 2) on `QSA_ATTENTION`.
  It keeps the P5.3 software-pipelined dense and sparse packed tiles but runs
  a window that crosses the selection budget through one whole-window dense or
  sparse launch. Route 0 now splits the pre-budget rows of such a window (when
  both sides have at least 64 rows) into a dense pipeline launch and the
  remaining rows into a sparse packed launch, which is bit-identical to the
  separate launches. `Options.DisablePrefillQSADenseSplit` /
  `YUUKA_QWEN4_NO_QSA_DENSE_SPLIT=1` select route 2 for A/B measurement.

- ABI 49 adds optional side-stream plan ranges. `yuuka_plan_add_parallel(plan,
  begin, end, join)` registers ordered, non-overlapping operation ranges whose
  ops run on a caller-owned side stream between plan-owned fork/join events;
  the main stream waits for the range's join event before operation `join`.
  Ranges must contain no tail operations and the join operation must not be
  tail; join and end must be within the current plan. The plan owns the
  per-range events and the caller owns both streams;
  `yuuka_plan_execute_parallel`, `yuuka_plan_execute_profiled_parallel`, and
  `yuuka_graph_create_parallel` execute or capture the schedule, while the
  plain `yuuka_plan_execute` and `yuuka_graph_create` entries run every op
  serially in plan order as a bit-identical fallback. The Go wrapper exposes
  `Plan.AddParallel`, `ExecuteParallel`, `ExecuteProfiledParallel`,
  `CaptureGraphParallel`, and `ParallelRanges`. The qwen4exp fast route uses
  one range per layer to overlap the Q8_0 shared expert gate/up and down
  projections with the routed experts;
  `Options.DisablePrefillSharedExpertOverlap` /
  `YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP=1` keep the serial schedule for A/B.

- ABI 50 adds `YUUKA_ROUTE_PREFILL_PAIR_WIDE` (route 1) on the existing
  `PREFILL_Q8_0_PAIR` opcode. Route 1 computes 32 channels of both beta and
  alpha matrices per wave (64 outputs), shares one activation operand across
  four WMMA accumulators, uses panel-local accumulator arrays, and packs
  generic decoded weight spans directly into the WMMA operand layout; it
  requires a rank divisible by 32 and supports every dense dtype the op
  accepts. Route 0 keeps the 16-channel-per-matrix paired kernel; both routes
  are bit-identical. `Options.DisablePrefillPairWide` /
  `YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE=1` keep route 0 for A/B. The same release
  makes the fast-route fused-reduce F16 expert rows (existing
  `YUUKA_OP_FLAG_MOE_OUT_F16`) the default with a vectorized half-read reduce;
  `Options.DisablePrefillMoEOutF16` / `YUUKA_QWEN4_NO_MOE_OUT_F16=1` keep FP32
  expert rows for A/B. No new opcode is added.

- ABI 51 removes all 22 variant opcodes deprecated in ABI 33 and ABI 34
  (`GEMV_BATCH`, `RMSNORM_BATCH`, `RMSNORM_HEADS_BATCH`, `ROPE_BATCH`,
  `KV_WRITE_BATCH`, `EMBEDDING_BATCH`, `KV_WRITE_PAGED`, `ATTENTION_PAGED`,
  `KV_WRITE_BATCH_PAGED`, `ATTENTION_PREFILL_PAGED`, `MOE_ROUTE_SELECTED`,
  `MOE_GATE_UP_SELECTED`, `MOE_DOWN_SELECTED`, `MOE_GATE_UP_Q8`,
  `MOE_DOWN_Q8`, `MOE_GATE_UP_MMQ`, `MOE_DOWN_MMQ`, `LM_HEAD_WS`,
  `MOE_GATE_UP_GROUPED_WS`, `MOE_DOWN_GROUPED_WS`, `MOE_GATE_UP_F16`, and
  `MOE_DOWN_F16`). Their numeric values `17..21`, `24`, `26..29`, `44..45`,
  `47..51`, `67..69`, and `71..72` are permanently retired and must never be
  reused; surviving opcode numbers are not renumbered. Callers must submit the
  base opcode plus its route selector. `kOpDesc` keeps null placeholder rows at
  the retired indices and `yuuka_plan_add` rejects each retired code with
  `YUUKA_ERR_UNSUPPORTED` and an `unknown op code` message. Go's `opinfo` maps
  the holes to `unknown` and zero buffer roles. The direct C entry points
  `yuuka_gemv_batch` and `yuuka_lm_head_ws` remain available and construct the
  base opcode plus route internally.

- ABI 52 changed `yuuka_buffer_free`, `yuuka_device_close`, `yuuka_stream_destroy`,
  `yuuka_event_destroy`, `yuuka_graph_destroy`, and `yuuka_plan_destroy` to
  return `yuuka_status` and introduced caller-reference release semantics
  (buffers stay alive until last plan/graph reference drops), plus scalar
  `yuuka_dynamic_set` device write kernels replacing per-stream pinned host
  staging. Current lifetime and `dynamic_set` contracts are stated in
  `architecture.md` §6.2.

- ABI 53 removed all remaining C-side `getenv` calls and launcher-embedded
  model-coordinate / position variant branches, moving overrides to validated
  plan fields (`u[2]`/`u[3]`/`n[3]`) and measured host policy tables
  (`SelectMoEMMQDirectAll` in Go, `mmq_policy.cpp`, bridge
  `attention_prefill_measured_splits`).

- ABI 54 made planner ownership complete: the measured MMQ direct-shape,
  tile-J, and swizzle tables moved to Go `backend/hip/route_policy.go`, and
  paged prefill attention split selection moved there as
  `AttentionPrefillSplitCount`. C++ dispatch no longer consults policy tables.
  MMQ `GEMM` now requires explicit `n[3]` direct (0/1), `u[2]` tile-J (32/64),
  and `u[3]` swizzle (0/1); the former `0 = automatic policy` and `u[3] = 2`
  override encodings are rejected. Paged prefill attention requires the
  concrete `PREFILL_SPLIT_*` flag word, with `0` meaning the explicit
  single-pass route rather than an automatic lookup. The direct
  `yuuka_gemm_mmq` entry point uses the 64-token direct Q8_0 layout and the
  portable generic tile for other dtypes; measured direct routes require a
  plan op. `ops.def` now carries per-op field schema declarations
  (`YUUKA_OP_FIELDS`/`YUUKA_ROUTE_FIELDS`) that generate Go field-index/schema
  metadata and the native `op_schema_gen.h` descriptor checked by static
  assertions. Current field contracts are stated in `architecture.md` §6.1
  and `docs/kernels.md`.

- ABI 55 requires the `GEMM` plan op to name its implementation: `u[1]` may no
  longer be `YUUKA_GEMM_PATH_AUTO`, which `yuuka_plan_add` now rejects. The
  host resolves the path before the op is appended (`SelectGemmPath` in Go):
  `YUUKA_GEMM_PATH_F32` (6) is the native FP32 kernel for FP32 weights,
  `YUUKA_GEMM_PATH_BF16` (7) the native BF16 kernel for BF16 weights, and
  `YUUKA_GEMM_PATH_WMMA` every other dtype. The legacy FP32 router flag now
  requires the F32 path, because that is the only implementation that reads it.

- ABI 56 makes the F32 `GEMM` kernel form an explicit plan field: `u[2]` is
  `YUUKA_F32_SCHEDULE_SCALAR` (1), `YUUKA_F32_SCHEDULE_TILE64_ROW_FIRST` (2),
  `YUUKA_F32_SCHEDULE_TILE64_COLUMN_FIRST` (3), or
  `YUUKA_F32_SCHEDULE_WIDE104` (4), and `0` - the former "measured default" - is
  rejected. The host resolves the form through `SelectF32RouterSchedule`;
  `yuuka_plan_add` enforces the 2048->256 router cell, its 1..16384 row bounds,
  the 256-row floor of the wide tile, and the 16-byte alignment of the tile
  forms, so the launcher no longer falls back to the scalar kernel behind the
  plan's back. A path that does not read `u[2]`/`u[3]` now requires them to be
  zero.

- ABI 57 makes the wide F16 dense `GEMM` channel tile and wave layout explicit
  plan fields: `u[2]` is 128 or 256 and `u[3]` is 256 or 512 on the plain
  F16-activation form, the FP32-activation reference form requires exactly
  128/256, the fused SSM convolution requires 256/512, the attention norm/RoPE
  epilogue requires 0/0, and the attention KV-store epilogue keeps its own
  `u[2]`=capacity and `u[3]`=pool dtype. `0` - the former "measured default" - is
  rejected; the host resolves a zero request through `SelectWideF16Tile` and
  `SelectWideF16Threads` before the op is appended, so the launcher executes the
  named tile instead of defaulting one.
