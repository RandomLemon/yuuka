# ABI Changelog (Historical Reference)

This file is the archive of per-ABI feature history. It is **not** the current
contract: for the current ABI version, `yuuka_op` layout, plan validation, and
active opcode/route table see [architecture.md](architecture.md#61-abi-rules)
and the single-source tables `backend/hip/bridge/ops.def` and
`backend/hip/bridge/quant_traits.def`. Entries are ordered by the ABI version
where they were introduced; later entries (especially ABI 51 removing the 22
variant opcodes and ABI 53 removing C-side `getenv` and launcher shape branches)
supersede earlier variant names and parameter mechanisms. Kernel performance
measurements and register/LDS figures belong to `benchmarks/` reports rather
than this file.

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

## Archived kernel ABI notes

These detailed kernel notes were moved from `docs/kernels.md` so that the
current kernel design document states algorithms and contracts without
repeating per-ABI history. The ABI entries above remain the summary index.

ABI 24 adds the wide F16 dense GEMM path `YUUKA_GEMM_PATH_F16_128` to the
`GEMM` opcode; the buffer slots and output contract are the same as
`YUUKA_GEMM_PATH_WMMA`. The route is gfx1151-only, takes Q8_0, BF16, F16,
Q4_K, Q5_K, Q6_K, or IQ4_XS weights, and requires at least 128 rows with K%64
and N%128 == 0.
ABI 29 adds `YUUKA_OP_FLAG_F16_ACT` to that path: buf1 becomes the pre-converted
F16 activation copy of `n[2] * n[0]` halves. It also assigns `u[2]` to the
channel tile (0, 128, or 256) and `u[3]` to the wave layout (0, 256, or 512).
No opcode was added.
ABI 23 adds the F16 WMMA routed-expert prefill ops (`MOE_GATE_UP_F16` and
`MOE_DOWN_F16`, expressed since ABI 33 as `MOE_GATE_UP`/`MOE_DOWN` with
`YUUKA_ROUTE_MOE_F16`).
ABI 17 adds optional BF16 output to HC norm and two fused prefill operators.
ABI 19 adds an optional fused four-channel injection to both HC norm forms and
a BF16 norm source for the up/mix read. The fused injection decodes BF16
weights, or Q8_0 weights when `YUUKA_OP_FLAG_HC_INJECT_Q8` is set; the Q8_0 form
lets the Qwen4 checkpoint fuse its inject matrix into the norm on the fast
prefill route while the HC down/up projections keep the unfused Q8_0 route. The
one-row decode norm keeps the standalone projection because the fused dot moved
a greedy token in the real-model prefill gate. The four-stream prefill norm
runs one
workgroup per token row: each stream keeps the 64-thread vector RMS reduction,
so the FP32 norm and BF16 rounding are unchanged. The write/norm form stores
the updated residual with a non-temporal hint and accumulates the injection
from the exact FP32 normalized registers; the norm of a sublayer writes the
next sublayer's injection into the inactive ping-pong buffer, so the read and
write spans never alias. When the fusion is active the norm may omit the FP32
copy and keep only the BF16 view, and the up/mix operation then reads that BF16
norm. The mixed-dtype case keeps the standalone projection on the FP32 norm.
The producer can also drop the norm matrix itself: with the scale flag it stores
one FP32 scale per (row, stream) next to the BF16 view, and the up/mix consumer
reconstructs each lane as `(residual * scale) * norm_weight`, which reproduces
the materialized FP32 norm bit for bit. The reconstruction is only valid while
nothing modifies the residual between the producer and the consumer; the Qwen4
prefill planner therefore selects it for adjacent sublayer pairs only, and the
layer-boundary producer whose norm is consumed after the next layer's PLE add
keeps the FP32 matrix. The BF16-norm option and any mixed-dtype injection also
keep the materialized FP32 norm.
The up/mix operation stages each BF16 input tile and rank slice once per
stream, holds one stream's accumulators at a time, and blends the norm in
stream order. Its native kernel leaves the gate scratch untouched.
Unsupported shapes or offsets use the existing split operations or the
portable packed-BF16 projection and read-mix.

ABI 25 adds the Qwen4 Q8_0 prefill hyper-connection pair. `HC_NORM_QUANT_Q8`
fuses the sublayer norm, the four-channel injection, and the Q8_1 activation
quantization for the int8 down projection. One workgroup owns one token row:
the first pass reproduces the split norm's FP32 RMS reduction per stream, and
the second pass reproduces the standalone Q8_1 quantize's 32-value block
arithmetic (eight lanes per block) while folding the four injection dots. Its
digits and block scales are bit-equal to that split norm plus quantize, so the
int8 down output is unchanged; the FP32 normalized matrix is never
materialized, and the kernel records the per-(row,stream) scales for the up/mix.
`HC_UP_READ_MIX_Q8` runs the Q8_0/Q6_K up projection and the read-mix in one
kernel and reconstructs each stream lane as `(residual * scale) * norm_weight`.
Each CTA owns 32 hidden channels for all four streams of 128 tokens, so the
streams of a channel occupy four adjacent columns of one 16-wide WMMA fragment
and the decoded weight tile serves the whole row block exactly like the wide
dense tile. The ABI 45 production route stages 16-token chunks of sigmoid gates
and residual rows through the reused 32 KiB stage LDS (coalesced float4 loads
from the residual stream rows, transposed into `[row][channel][stream]`) and
computes one full 32-channel row per warp with float4 gate/residual loads and
coalesced FP32 row stores. It keeps the legacy four-stream reduction order
`(v0 + v1) + (v2 + v3)` and per-row arithmetic exactly; an explicit rounding
barrier prevents the compiler from contracting a stream product into the
reduction add. The ABI 45 `YUUKA_ROUTE_HC_MIX_LEGACY` route keeps the pre-P5.2
lane-shuffle epilogue, where two half-wave shuffles reduce the four stream lanes
and only the first lane writes the averaged row. The two routes are
bit-identical; `Qwen4ExpOptions.Tuning.HC.DisableMixRetile` /
`YUUKA_QWEN4_NO_HC_MIX_RETILE=1` select the legacy route for A/B. The FP32 input
stage accepts `u[1]=YUUKA_HC_MIX_INPUT_SCALED_SILU` with `f[0]` as the scale
and applies `hc_scaled_silu` to each raw row before the F16 conversion, removing
the standalone `HC_SCALE_SILU` pass on the non-tiled path; the planner uses it
for the K-quant/outlier path and `Qwen4ExpOptions.Tuning.Prefill.DisableW8A8`, while the W8A8 route
stays fused in the MMQ F16 down epilogue. This supersedes the earlier rejected
`HC_UP_MIX_Q8` prototype, which kept four separate accumulator sets and extra
stage buffers; the current kernel keeps one accumulator set and one decoded
weight tile. The plan selects the pair on gfx1151 for the Qwen4 fast prefill at
128 rows or more when the down, injection, and up weights are Q8_0/Q4_K/Q5_K/
Q6_K and the widths meet the 32- or 256-value block alignment; the Q4_K
outlier layer uses the same fused norm/quant, up/read-mix, and reduce/combine
path as Q8_0. On the residual update that precedes the next mixer, the planner
pairs `HC_NORM_QUANT_Q8` with `HC_WRITE_COMBINE` through the ABI 39
`HC_WRITE_NORM_QUANT_Q8` op; `Qwen4ExpOptions.Tuning.HC.DisableCombineNorm` keeps the
split pair. `Qwen4ExpOptions.Tuning.HC.DisableQ8` and
`--prefill-exact` keep the split route, and other dtypes or shapes fall back
to the split projection and read-mix.

`HC_WRITE_NORM_QUANT_Q8` (ABI 39) fuses the hyper-connection residual update
(`HC_WRITE_COMBINE`) with the next mixer's norm, Q8_1 quantization, and
injection (`HC_NORM_QUANT_Q8`). One workgroup owns one token row: it forms the
updated four-stream residual row, stages it in LDS for the default path, and
runs the same per-stream RMS reduction tree, 128-value quantization chunks,
and four-channel injection dot accumulation as `HC_NORM_QUANT_Q8`. The update
uses the same `r + gate * sub_out` expression as `HC_WRITE_COMBINE`, and the
injection input and output may be the same buffer range because the gates are
read before the new injection is written. Every output (updated residual,
scales, Q8_1 digits and block scales, injection) is bit-identical to the split
sequence. The planner uses it for the attention residual update and the next
FFN mixer when the fused Q8 hyper-connection route applies; the single-block
and 512-row-block loops both take it. `Qwen4ExpOptions.Tuning.HC.DisableCombineNorm` and
`YUUKA_QWEN4_NO_HC_COMBINE_NORM=1` keep the split ops for A/B measurement, and
`YUUKA_QWEN4_HC_COMBINE_NORM_RESTAGE=1` selects the re-read operand for the
norm stage. `hip_hc_correctness` compares the fused and split routes at
1/64/129/512 rows, row offsets 7/512, stage and restage modes, aliased
injection ranges, and Q8_0/Q4_K/Q5_K/Q6_K injection weights.

On the fast gfx1151 route, an eligible Q8_0 hyper-connection layer at the fast
row floor (128 rows or more) uses the ABI 42 W8A8 sequence: the norm/quant
producer writes tiled Q8 (`YUUKA_OP_FLAG_Q8_TILED_OUT`), the down projection
runs `MMQ_SILU_F16` with scale `1/streams` and writes F16 low-rank rows, and
`HC_UP_READ_MIX_Q8` reads those rows with `YUUKA_OP_FLAG_HC_INPUT_F16` inside
its existing up/read-mix kernel. The independent `HC_SCALE_SILU` pass is
removed; the fused down epilogue rounds its `hc_scaled_silu` result once to
F16, so the final sublayer output is bit-identical to the P2.4 route.
`qwen4PrefillHCW8A8Eligible` requires Q8_0 down/up/inject weights, 128-aligned
width and rank, at least the fast row floor, and sufficient tiled Q8 and
low-rank scratch at the block row offset; the 512-row block loop is unchanged.
K-quant outlier layers, short plans, and `Qwen4ExpOptions.Tuning.Prefill.DisableW8A8` /
`YUUKA_QWEN4_NO_W8A8=1` keep the P2.4 FP32 low-rank path and row-major
producers. Native `hip_prefill_mmq_test` compares the fused F16 down output
and F16-input up/read-mix bit for bit with the split route, and
`hip_hc_correctness` compares the tiled HC/MoE producers with the row-major
route including a nonzero row offset.

ABI 28 adds `MOE_REDUCE_HC_COMBINE_Q8`, the Phase 7 fusion of the routed-expert
reduce, the hyper-connection residual update, and the next mixer's norm, Q8_1
quantization, and injection into one pass over the expert rows. One workgroup
owns one token row. It first reduces the shared-expert gate with the reduce
kernel's block reduction, then forms each column of the sublayer output with the
reduce's ascending-slot FP32 sum plus the gated shared expert, applies it to all
four residual streams with the write-combine's `r + gate * sub_out` form, and
runs the `HC_NORM_QUANT_Q8` stage over the same row. The sublayer output is
never materialized and the norm pass takes its operand from the LDS stage
instead of re-reading the residual, so the pass removes the sublayer-output
write and read and the residual re-read; `u[1]=1` selects the re-read operand
for A/B measurement. The injection weights in buf8 use the layout selected by
`u[2]` (`0` selects Q8_0; Q4_K, Q5_K, and Q6_K are also accepted, with the
K-quant shapes requiring `(hidden * streams) % 256 == 0`), sharing the
`decode_span4` arithmetic of `HC_NORM_QUANT_Q8`. Every stage keeps the
arithmetic of the op it replaces, so the residual, the injection, the
per-(row,stream) scales, and the Q8_1 digits and block scales are bit-identical
to the three-op sequence; `hip_hc_correctness` compares them at 1/7/64/129/512
rows, at row offsets 0/7/512/1024, for F16 expert rows, a BF16 shared gate, and
Q8_0/Q4_K/Q5_K/Q6_K injection weights. The expert rows may be read as F16 with
`YUUKA_OP_FLAG_MOE_OUT_F16`, which is the round-to-nearest image of the FP32
rows and therefore not bit-identical to the FP32 form. The F16 path reads eight
columns per lane per iteration with a 16-byte nontemporal vector load unpacked
into two float4 accumulators (using the four-column path when the row is not
16-byte aligned); each column keeps the same ascending-slot sum, shared-expert
term, residual update, and per-column arithmetic as the four-column path and
the split sequence, so the native F16 cases remain byte-identical; an
8-byte-aligned F16 base exercises the four-column fallback in the same test. On the
gfx1151 fast route the planner now defaults to F16 expert rows when the fused
reduce is active (`Qwen4ExpOptions.Tuning.MoE.DisableMoEOutF16` /
`YUUKA_QWEN4_NO_MOE_OUT_F16=1` keep FP32 rows for A/B) because the vectorized
half-read reduce moved the 2048-row median down 72.16 -> 65.01 ms, reduce
64.22 -> 52.36 ms, and whole-plan wall -18.04 ms (median pairwise); the fast-route
top-10, greedy, and teacher-forced PPL gates pass and the cosine range stays
recorded as 0.988-0.997. The op requires four streams, `hidden % 4 == 0`,
`(hidden * streams) % 128 == 0`, and a row that fits the 56 KiB LDS stage.

ABI 50 added `YUUKA_ROUTE_PREFILL_PAIR_WIDE` (route 1)
on `PREFILL_Q8_0_PAIR`: the 64-output paired kernel computes 32 channels of both
beta and alpha matrices per wave, shares one activation operand across four
WMMA accumulators, uses panel-local accumulator arrays, and supports every dense
dtype of the op with a 32-aligned rank; route 0 keeps the 16-channel kernel and
both routes are bit-identical. `hip_prefill_blas_bf16` checks route 1 against
route 0 and the single-matrix WMMA reference for Q8_0, BF16, F16, Q4_K, Q5_K,
Q6_K, and IQ4_XS, including partial tiles; `hip_plan_validation` pins the route,
rank, and dtype rejections, and `hip.TestPrefillPairVariantPlan` pins the Go
variant wrapper. The same release defaults the fast-route fused-reduce F16
expert rows to `YUUKA_OP_FLAG_MOE_OUT_F16` with the vectorized half-read reduce
described above; `Qwen4ExpOptions.Tuning.MoE.DisableMoEOutF16` /
`YUUKA_QWEN4_NO_MOE_OUT_F16=1` keep FP32 rows.

ABI 49 adds optional side-stream plan ranges:
`yuuka_plan_add_parallel(plan, begin, end, join)` registers ordered,
non-overlapping `[begin, end)` ranges that execute on a caller-owned side
stream between plan-owned fork/join events, with the main stream waiting for
the join event before operation `join`. Ranges and the join operation must not
be tail operations, and the join must index an existing plan operation. The
plain `yuuka_plan_execute`, `yuuka_plan_execute_profiled`, and
`yuuka_graph_create` entries keep running every operation serially in plan
order, while `yuuka_plan_execute_parallel`,
`yuuka_plan_execute_profiled_parallel`, and `yuuka_graph_create_parallel`
schedule or capture the ranges; profiled timings are recorded on each
operation's own stream, so concurrent side operations overlap in wall time
while remaining in plan order. `hip_plan_parallel` covers two ranges plus a
tail op, serial and parallel bitwise equality, profiled plan order, serial
and parallel graph capture/replay, range rejection, tail rejection, and shared
or null side streams; `hip.TestPlanParallelSchedule` pins the Go wrapper. On
the qwen4exp fast gfx1151 route, one side range per layer overlaps the Q8_0
shared-expert gate/up and down projections with the routed experts; the subIn
quantization stays on the main stream so routed int8 plans reuse its staging,
and the reduce waits on the join. `Qwen4ExpOptions.Tuning.MoE.DisableSharedExpertOverlap` /
`YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP=1` restore the serial schedule for A/B;
both schedules are bit-identical.

ABI 48 adds `YUUKA_ROUTE_QSA_PIPE_UNSPLIT` (route 2)
on `QSA_ATTENTION`; route 2 keeps the P5.3 software-pipelined tiles but runs a
window that crosses the selection budget through one whole-window dense or
sparse choice. Route 0 splits the pre-budget rows of such a window, when both
sides have at least 64 rows, into a dense pipeline launch and a sparse packed
launch; the split output matches separate dense and sparse launches bit for
bit. `Qwen4ExpOptions.Tuning.Attention.DisableDenseSplit` /
`YUUKA_QWEN4_NO_QSA_DENSE_SPLIT=1` select route 2 for A/B.
`hip_qsa_sparse_f16_exact` covers the split at 64/64 and 128/64 rows with
budgets 16/32 against separate launches and repeated launches;
`hip_plan_validation` and `hip.TestQSAVariantPlan` pin route 2;
`qwen4exp.TestQwen4PrefillQSADenseSplitPlan` pins planner wiring; and
`TestRealQwen4ExpPrefillLargeChunk` records bit-identical split and unsplit
logits at a 4096-row prompt. The same ABI raises the wide F16 mixed-quant
dense table and the router, GDN row-pair, and packed HC GEMM row ceilings to
16384, and `hip_gemm_f16_tile_invariance` checks the large-activation
all-channel raster bit for bit at 6200 rows.

ABI 47 adds `YUUKA_ROUTE_GDN_ROWSPLIT` (route 1) on
`RECURRENT_CHUNK`; route 0 keeps the existing chunkwise, prepared, and
split-register selection. Route 1 is the fused per-value-head row-split kernel
and is bit-identical to the prepared route. It requires a 128-wide state, an
8-byte aligned state offset, and rejects the buf12/buf13 chunk and prepared
slots; unknown routes and a non-128 state are rejected at plan-add time.
`Qwen4ExpOptions.Tuning.Prefill.DisableGDNRowSplit` / `YUUKA_QWEN4_NO_GDN_ROWSPLIT=1` keep
route 0 for A/B. `hip_prefill_attention_recurrent` compares row-split against
prepared bit for bit on output, convolution scratch, and both carried states
over rows 1/2/3/4/5/7/13/37/128 with both gate modes and 32/48 heads, plus
repeated-row determinism; `hip_plan_validation` and `hip.TestGDNRowSplitPlan`
pin the route and rejections; `qwen4exp.TestQwen4PrefillGDNRowSplit` pins the planner
admission; and `TestRealQwen4ExpPrefillGDNRowSplitBitwise` records the
bit-identical real-model 128/512/2048 and depth-2048 chunk-512 gate.

ABI 46 adds `YUUKA_ROUTE_QSA_LEGACY` (route 1) on
`QSA_ATTENTION`; route 0 is the P5.3 software-pipelined dense and sparse packed
F16 route, and route 1 keeps the pre-P5.3 dense WMMA route and four-query sparse
tile for A/B measurement. Unknown QSA routes and a nonzero route on the selector
or indexer ops are rejected at plan-add time; the fast-route variants have
different rounding. `Qwen4ExpOptions.Tuning.Attention.DisablePipeline` /
`YUUKA_QWEN4_NO_QSA_PIPELINE=1` select the legacy route. `hip_qsa_sparse_f16_exact`
covers the dense pipeline at 64/79 rows and positions 0/1920/1985 and the sparse
pipeline at 2/3/4/5/64 rows and budget 16/32 against the legacy routes and the
host reference, including repeated-prefill equality; `hip_plan_validation` and
`hip.TestQSAVariantPlan` pin the route selector and rejections; and
`TestRealQwen4ExpPrefillQSAVariantNumerics` records the real-model 128/512/2048
and depth-2048 chunk-512 drift and determinism gates.

ABI 45 adds `YUUKA_ROUTE_HC_MIX_LEGACY` (route 1)
on `HC_UP_READ_MIX_Q8` and the `u[1]=YUUKA_HC_MIX_INPUT_SCALED_SILU` input
selector. Route 0 is the staged vectorized epilogue preserving the legacy
four-stream reduction order, route 1 keeps the pre-P5.2 lane-shuffle epilogue,
and `u[1]=1` applies `hc_scaled_silu(value, f[0])` to raw FP32 low-rank rows in
the input stage before F16 conversion (`u[1]=1` and `HC_INPUT_F16` are mutually
exclusive). Unknown routes, unknown input modes, and non-finite scales are
rejected at plan-add time; the two routes and input modes are bit-identical.
The staged route needs 16-byte-aligned scales rows and falls back to the legacy
epilogue for a misaligned pointer. `Qwen4ExpOptions.Tuning.HC.DisableMixRetile` /
`YUUKA_QWEN4_NO_HC_MIX_RETILE=1` select the legacy route and the standalone
`HC_SCALE_SILU` pass for A/B. `hip_hc_correctness` compares both routes, F16
and FP32 inputs, partial row tiles, and the scaled-SiLU input mode against the
split reference bit for bit across Q8_0/Q4_K/Q5_K/Q6_K; `hip_plan_validation`
pins route/mode/scale/flag rejections; `qwen4exp.TestQwen4PrefillHCW8A8` and
`hip.TestHCMixRetilePlan` pin planner eligibility and plan fields; and
`TestRealQwen4ExpPrefillHCMixRetileBitwise` requires zero differing logits at
128/512/2048 rows and repeated-prefill determinism (the W8A8 gate also covers
the folded scaled-SiLU path against the split arm).

ABI 44 adds `YUUKA_ROUTE_GEMM_F16_LEGACY` (route 1)
to the F16_128 GEMM path; route 0 is the register-prefetched kernel with the
adaptive wide-output raster order, and the legacy route keeps the pre-P5.1
one-stage loop and weight-fastest launch order for A/B measurement. Unknown
GEMM routes are rejected at plan-add time. The two forms are bit-identical;
`hip_gemm_f16_tile_invariance`, `hip_ssm_conv_f16_exact`, and
`hip_qsa_correctness` exercise both routes, `hip_plan_validation` pins the
route rejections, and `TestRealQwen4ExpPrefillDensePrefetchBitwise` requires
zero differing logits at 128/512/2048 rows and repeated-prefill determinism.

ABI 43 adds `YUUKA_OP_FLAG_MOE_F16_WIDE` (0x80000000)
for the 512-thread wide-output F16 MoE tile on the tiled route. The gate/up
workgroup covers 128 gate plus 128 up channels and the down workgroup covers
256 hidden channels, sharing one 128-token activation stage across twice the
output rows; the per-wave accumulator tile, ascending-K WMMA chain, and epilogue
arithmetic are unchanged, so the wide route is bit-identical to the 256-thread
tiled route. The wide production path keeps each lane's packed IQ metadata
prefetched one K64 stage ahead, hoists the 256-value block scale, stages the
IQ codebook grid and sign-mask tables in LDS for the five IQ2/IQ3 codebooks,
and decodes 16 values per block with word-wise byte negation before one
round-to-nearest F16 pack. `Qwen4ExpOptions.Tuning.MoE.DisableF16Wide` /
`YUUKA_QWEN4_NO_MOE_F16_WIDE=1` restores the 256-thread tiled route for A/B;
`YUUKA_OP_FLAG_MOE_F16_REFERENCE` remains the unpadded bit-exactness oracle.
`hip_moe_f16_tile_invariance` now also runs the wide flag over its dtype and
bucket sweep and `hip_plan_validation` pins the wide flag rejections; the real
`TestRealQwen4ExpPrefillMoEWideBitwise` gate requires zero differing logits at
128/512/2048 rows and repeated-prefill determinism.

ABI 42 adds the W8A8 blocked Q8_0 GEMM and its
short-tail kernel for tiled Q8 activations, the flags
`YUUKA_OP_FLAG_MMQ_TILED_LEGACY` (0x8000000),
`YUUKA_OP_FLAG_MMQ_SILU_F16` (0x10000000),
`YUUKA_OP_FLAG_Q8_TILED_OUT` (0x20000000), and
`YUUKA_OP_FLAG_HC_INPUT_F16` (0x40000000), and the tiled-output extension of
`QUANT_Q8_1`, `SILU_MUL_QUANT_Q8_1`, `HC_NORM_QUANT_Q8`,
`HC_WRITE_NORM_QUANT_Q8`, and `MOE_REDUCE_HC_COMBINE_Q8`. With
`MMQ_TILED_ACT`, `GEMM` path MMQ Q8_0 now selects W8A8 by default;
`MMQ_TILED_LEGACY` keeps the ABI 41 direct tiled tile, `MMQ_SILU_F16` requires
at least 96 rows, a 16-byte-aligned output, and a positive finite `f[0]`, and
`HC_INPUT_F16` reads `buf[1]` of `HC_UP_READ_MIX_Q8` as `rows*rank` halves
instead of floats. The tiled quantizer destination needs 16-byte alignment,
`yuuka_q8_tiled_bytes` bytes, and a 128-aligned width, while its row-major
scale buffer remains required and validated but is not written. Every native
W8A8, tiled-producer, and F16 consumer output is bit-identical to the split
route (`hip_prefill_mmq_test`, `hip_hc_correctness`); `hip_plan_validation`
sweeps the descriptor, field, alignment, and flag rejections; Go tests pin the
plan marshalling, planner eligibility, and opt-outs; and real 128/512/2048-token
fast logits match the P2.4 A/B arm. `Qwen4ExpOptions.Tuning.Prefill.DisableW8A8` /
`YUUKA_QWEN4_NO_W8A8=1` restores the P2.4 route.

ABI 41 adds `GEMM_SWIGLU_Q8_TILED` (opcode 79),
`YUUKA_OP_FLAG_MMQ_TILED_ACT` on the Q8_0 MMQ GEMM, and the F16 output flags
`YUUKA_OP_FLAG_SWIGLU_OUT_F16` (on `GEMM_SWIGLU`) and
`YUUKA_OP_FLAG_SILU_OUT_F16` (on `SILU_MUL`), plus the shared tiled Q8 layout
helpers `YUUKA_Q8_TILED_TOKENS`, `YUUKA_Q8_TILED_BYTES`,
`YUUKA_Q8_TILED_SCALE_OFFSET`, and `yuuka_q8_tiled_bytes`.
`GEMM_SWIGLU_Q8_TILED` takes gate/up Q8_0 weights, Q8_1 activation digits and
block scales, and a tiled Q8 output buffer in `buf[0..4]`, with
`n={n_in,n_out,rows}`, `u[0]=Q8_0`, `n_in%128==0`, `n_out%64==0`, `rows>=64`,
and gfx1151; its quantized output is bit-identical to the split MMQ pair plus
`SILU_MUL_QUANT_Q8_1`. The tiled MMQ consumer reads `buf[1]` in the 576-byte
tile layout with `buf[3]` null and produces the same FP32 bytes as the
row-major Q8_0 MMQ path. The F16 flags write the round-to-nearest F16 image of
the FP32 SwiGLU result, matching `CAST_F16`. Native tests in
`hip_prefill_mmq_test` compare every valid tiled digit, scale, and down output
byte with the split route over 64/129/512 rows and both widths;
`hip_prefill_wmma_test` compares the F16 SwiGLU and `SILU_MUL` outputs with
FP32 + `CAST_F16`; `hip_plan_validation` sweeps the new descriptor, field,
alignment, overlap, and flag rejections; Go tests pin the plan marshalling,
planner eligibility, and A/B opt-outs.

ABI 40 adds `YUUKA_OP_FLAG_ATTN_NORM_ROPE` and
`YUUKA_OP_FLAG_ATTN_KV_STORE` to the wide F16 dense GEMM, described in the
wide F16 dense route section above. With `ATTN_NORM_ROPE` the op adds `buf3`
for the FP32 head norm weights, `n[3]=head_dim`, `n[4]=head_stride`,
`n[5]=rot_dim`, `f[0]=eps`, `f[1]=rope_base`, and the exact integer token
displacement in `f[2]`; the output is `buf2` and `u[2]=u[3]=0`. With
`ATTN_KV_STORE` `buf2` is the paged KV pool and `buf3` the block table; the
key form also sets `ATTN_NORM_ROPE`, uses `buf4` for norm weights,
`n[3]=head_dim`, `n[4]=rot_dim`, and sets `n[5]=block_size`,
`u[2]=capacity`, `u[3]=pool dtype` in both forms. The value form requires
`n[3]=n[4]=0`. The epilogues are bit-identical to the split operators, and
`hip_qsa_correctness` compares every output and pool byte over rows 128/129,
positions 0/37/191/200, query and indexer head layouts, and F32/F16/Q8_0 KV
pools; `hip_plan_validation` sweeps the field and span rejections.

ABI 39 adds `HC_WRITE_NORM_QUANT_Q8` (opcode 78),
the prefill-only fusion of `HC_WRITE_COMBINE` and `HC_NORM_QUANT_Q8` described
above. `n={hidden,streams,rows}`, `f[0]=eps`, `u[0]` selects Q8_0 or the
K-quant injection layout, and `u[1]` selects the LDS stage (`0`) or the re-read
A/B mode (`1`). It takes the nine buffers in order: FP32 residual in place,
FP32 sublayer output, FP32 injection gates, FP32 norm weights, packed injection
weights, FP32 injection output, FP32 scales, int8 Q8_1 digits, and float2 Q8_1
block scales. The injection input and output may share the same buffer range;
every other writable overlap is rejected. Its native correctness test compares
every output bit for bit with the two split ops.

ABI 38 adds `YUUKA_OP_FLAG_F32_ROUTER_LEGACY` on the F32 2048->256 GEMM on path
AUTO or WMMA for 1..4096 rows: the op keeps the legacy 64x64 FP32 router tile
instead of the wide 104x256 tile selected from 256 rows. Both tiles are
bit-identical; the flag is an A/B measurement switch and adds no opcode.

ABI 37 adds the padded-bucket F16 routed-expert schedule: `MOE_ROUTE` writes
16-row-padded buckets and a `buf[9]` F16 work-tile descriptor list, and the F16
expert ops consume them with one workgroup per `(expert, token tile, channel
tile)`; `YUUKA_OP_FLAG_MOE_LEGACY_SCATTER` restores the legacy scatter.

ABI 36 adds `DYNAMIC_ADVANCE` (n[0] is the position increment, no buffer
slots): the graph-only `launch_dynamic_advance_f32` kernel
adds the increment to `dynamic[1]` and leaves `dynamic[0]` (the token) alone.
Direct plan execution without the captured graph's parameter buffer is rejected,
and the operation is only meaningful inside replay. The qwen4exp MTP draft-step
graph appends it after the argmax so each replay advances the draft position
for the next token in the chain.

ABI 35 adds `HC_CONCAT` (n={hidden,streams,rows}):
buf0 is the FP32 `[rows,hidden]` normalized embedding, buf1 the FP32
`[rows,streams,hidden]` normalized target hidden states, and buf2 the FP32
`[rows*streams,2*hidden]` output whose row `r*streams+s` is `en[r]` followed by
`hn[r,s]`. The kernel is a vectorized copy when widths permit and a scalar
fallback otherwise; it is graph-replayable and validates the three contiguous
FP32 spans. The batched MTP draft-KV prefill plan uses it before `eh_proj` so
the draft block's key/value/indexer writes run once per prompt row block
instead of one full draft step per token.

ABI 34 routed the remaining batch, paged, and
selected variant opcodes (see the route selector list above) and kept ABI 33's
MoE expert and LM head variants as deprecated opcodes during their compatibility
window; ABI 51 removed all 22 deprecated opcodes. It also rejects a nonzero
reserved word at plan-add. ABI 32 removed the benchmark-only
`yuuka_gemm_mmq_packed` entry point; the opcode set was unchanged. The changes
between ABI 25 and ABI 31 — the chunk-policy raise, the router partial-block
tile, the hyper-connection block scheduling, the two routed-expert flags of ABI
27, and the fused-convolution flags below — are plan-level selections or flags
over existing opcodes.

ABI 31 adds the fused SSM convolution. `YUUKA_OP_FLAG_SSM_CONV` on the
`YUUKA_GEMM_PATH_F16_128` GEMM makes the epilogue apply the four-tap depthwise
convolution: buf2 receives the convolved rows, buf3 the raw rows of each
32-token tile's boundary tokens, and buf4 the `n[1] * 4` FP32 taps. It requires
the F16 activation copy, the 256-channel/512-thread tile, `n[1] % 256 == 0`,
`n[1] % 4 == 0`, and 16-byte aligned output, raw, and tap offsets.
`YUUKA_OP_FLAG_SSM_CONV_APPLIED` on `RECURRENT_CHUNK` marks buf2 as that
projection's output: the op skips the standalone convolution, patches the first
three rows of every 32-token tile from buf2 and the carry state, updates the
state from the raw rows, and runs the recurrence. It requires `u[0] == 4`, a
4-aligned convolution width, and 16-byte aligned buf0/buf2/buf6/buf11 offsets.
The convolution arithmetic is the standalone kernel's `ssm_conv4_value`, so the
fused route is bit-identical.
