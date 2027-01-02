# GPU Kernels

## 1. Scope

This document is the contract for device-side execution on gfx1151: the prefill
and decode operator families, the supported weight and KV dtypes, the rules that
select between them, the fused operators, and the numerical requirements.

Related contracts: [architecture.md](architecture.md) owns the Go/HIP boundary,
buffer ownership, and plan submission; [gguf.md](gguf.md) owns the packed row
layouts; [serving.md](serving.md) owns scheduling, KV index construction, and the
API.

Measured evidence—per-shape timings, resource figures, and rejected
alternatives—is recorded in the [Qwen3.5-4B](benchmarks/qwen3.5_4b.md) and
[Qwen3.6-35B-A3B](benchmarks/qwen3.6_35b_a3b.md) reports. This document states
what the runtime does, not how a kernel is written.

Plan operations are a versioned C ABI. Renumbering or removing an opcode
requires an ABI version bump.

## 2. Design rules

1. **Prefill and decode are separate operator families.** They share layouts and
   helper primitives but not a single GEMM: decode never routes through a
   large-`M` tile path by default, and prefill never routes through one block per
   output row.
2. **Quantized weights stay packed.** Dequantization is fused into the consuming
   operator, and no stage materializes a dequantized copy of a model matrix. The
   rocBLAS route is the one exception by construction: it reads weights already
   stored as `F16`, so it never substitutes for a quantized matrix.
3. **Accumulate in FP32.** FP16 and int8 operand products accumulate in FP32,
   and quantized scales and minimums are applied before the final rounding, so no
   output is double-rounded by the unpack step.
4. **Selection happens at plan build time.** Go selectors and the native
   launchers decide the route from dtype, shape, and the KV format; there is no
   runtime autotuner and no per-tensor dispatch inside a token step.
5. **Unsupported work fails explicitly.** A dtype or shape with no kernel is a
   plan-construction error. Silent numerical substitution, silent truncation,
   and silent fallback are forbidden.
6. **Operators are deterministic.** A repeated submission of the same plan
   produces bitwise identical outputs.
7. **Thresholds are gfx1151 measurements.** Occupancy, bandwidth, and tuning
   facts from other RDNA parts or from CDNA are not accepted as evidence. A new
   device requires re-running the sweeps and updating the selectors and tests.
8. **One request per plan.** Kernel arguments are fixed at plan construction, and
   token and position for a captured graph are read from a device parameter
   buffer, so replay never rewrites arguments.

## 3. Supported dtypes

Weight dtypes match the GGUF `ggml_type` values. "Streaming" is the decode
matvec family of section 4.

| DType | Decode matvec | Prefill matmul | MoE experts | KV pool | Embedding |
| --- | --- | --- | --- | --- | --- |
| `F32` | per-row, streaming | rocWMMA, batched matvec | grouped | yes | yes |
| `F16` | per-row, streaming | rocWMMA, rocBLAS, batched matvec | grouped | yes (default) | yes |
| `Q4_0`, `Q5_0` | per-row, streaming | rocWMMA, batched matvec | grouped | no | yes |
| `Q8_0` | per-row, streaming, int8 (opt-in) | rocWMMA, batched matvec | grouped, F16 WMMA | yes | yes |
| `Q4_K`, `Q5_K`, `Q6_K` | per-row, streaming, int8 (opt-in) | rocWMMA, int8 MMQ, batched matvec | grouped, Q8_1 `dp4a`, int8 WMMA, F16 WMMA | no | yes |
| `BF16` | per-row, streaming | rocWMMA, rocBLAS, FP32-activation AUTO, batched matvec | grouped | no | yes |
| `IQ4_NL` | per-row, streaming | rocWMMA, int8 MMQ, batched matvec | grouped, int8 WMMA, F16 WMMA | no | yes |
| `IQ4_XS` | per-row, streaming | rocWMMA, int8 MMQ, batched matvec | grouped, int8 WMMA, F16 WMMA | no | yes |
| `IQ3_XXS`, `Q2_0` | no | no | grouped, int8 WMMA, F16 WMMA | no | no |
| `IQ2_XXS`, `IQ2_S`, `IQ3_S` | no | no | grouped, Q8_1 `dp4a`, int8 WMMA, F16 WMMA | no | no |
| `IQ2_XS` | no | no | grouped, Q8_1 `dp4a`, int8 WMMA, F16 WMMA | no | no |
| `IQ1_M` | no | no | grouped, F16 WMMA | no | no |

The block dequantization operation expands packed K-quants, IQ codebooks, and
`Q2_0` to FP16 for tests and tooling. Dense weight operators reject the
expert-only types `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_S`, `IQ3_XXS`, `IQ1_M`,
and `Q2_0`.
The int8 WMMA expert path accepts input widths divisible by 128 for
`IQ4_NL` and `Q2_0`, and by 256 for the other supported types.

Quantization route capabilities and alignment/floor constraints for HIP are
described by `route.QuantTraits` in `backend/hip/route` (`DTypeTraits` single
query entry, `AllQuantTraits`). Their single source of truth is the native
`backend/hip/bridge/quant_traits.def` table consumed by `quant_traits.cpp`;
`python3 scripts/gen_quant_traits.py` generates
`backend/hip/route/quant_traits_gen.go` from it (and `--check` verifies
freshness).
Pure GGML block layouts remain in `tensor` (`BlockLayout`/`RowBytes`) and CPU
scalar decoder support in `tensor/quant` (`quant.Supported`). The Go and native
validators, the expert-route policy, and the prefill/decode selectors read
those descriptors instead of repeating dtype switches. Pure-Go
`tests/opbindings.TestQuantTraitsMatchNativeAndGenerated` checks the `.def`
rows field for field against the generated Go literals, `tensor.BlockLayout`,
and `quant.Supported` without requiring cgo, and the route-policy tests assert
that every supported `(dtype, operator class)` has at least one candidate route
with an explicit portable fallback. The measured wide F16 dense cells and the int8 MMQ
direct-shape cells are route tables keyed by device, dtype, shape, and row
bucket; unmeasured cells report the portable fallback.

One active plan opcode is intentionally native-only and has no Go binding:
`YUUKA_OP_DEQUANT_F16`, the device decoder used by operator tests and benchmark
fixtures. Every other opcode declared by the ABI 51 header has a Go binding
because the Go planner emits base opcodes with route selectors; ABI 51 removed
the 22 deprecated variant opcodes from the enum. `tests/opbindings` fails when
an active opcode loses its Go binding or when a `nativeOnly` entry is stale.

`Q4_1`, `Q5_1`, `Q2_K`, `Q3_K`, `Q8_K`, and `IQ1_S` have no device kernel.

### 3.1 KV formats

The paged KV family accepts the pool formats below. The same block table and pool
geometry are used for all three; only the row size differs, and prefix-cache keys
include the format so blocks are never reused across formats.

| Format | Row layout |
| --- | --- |
| `F32` | `kv_dim` FP32 values |
| `F16` | `kv_dim` FP16 values (default) |
| `Q8_0` | `ceil(kv_dim/32)` groups of one FP16 scale plus 32 int8 values |

## 4. Operator inventory

| Family | Stage | Contract |
| --- | --- | --- |
| Quantized matvec | Decode | `out[n] = W[n,k] · x[k]` over packed weights; per-row and streaming forms, with an opt-in int8 arithmetic |
| Batched matvec | Prefill, small row blocks | Reuses each decoded weight element across the row block |
| rocWMMA GEMM | Prefill | FP16 operands, FP32 accumulate, every matvec weight dtype |
| BLAS GEMM route | Prefill, `F16` or `BF16` weights | Matching 16-bit activations and FP32 compute. F16 uses rocBLAS and a cast. BF16 can use gfx1151 native WMMA, or rocBLAS where the native shape and alignment guards fail |
| Int8 MMQ GEMM | Prefill | Q8_1 or tiled Q8 activations, exact int32 products, FP32 weight scales. Supports K-quants, Q8_0, IQ4_NL, and IQ4_XS, including the W8A8 blocked tile and its fused HC F16 epilogue |
| Embedding | Both | Row gather of packed weights into FP32 |
| Norm, RoPE, elementwise | Both | RMSNorm, head RMSNorm, L2 norm, gated RMSNorm, RoPE, SiLU·mul, add, copy, scale, row argmax |
| Prefill attention | Prefill | Causal GQA with online softmax; tiled, FP16 MMA, and long-prefix split-key forms |
| Decode attention | Decode | Paged block table; split-key and serial per-head forms |
| KV write | Both | Single row, chunk, paged, and device-position variants |
| Recurrent decode | Decode | Fused convolution + L2 norm, then the per-token state update with gated RMSNorm |
| Recurrent prefill | Prefill | Chunk convolution, the chunk recurrence, and gated RMSNorm |
| MoE routing | Both | Top-k selection with normalized weights; binned and selected multi-row forms |
| MoE experts | Both | Grouped kernels over binned assignments; selected kernels for decode and small verify blocks |
| MoE combine | Both | Weighted reduce-add into the residual stream, and the sigmoid-gated shared expert |
| Dequantize, cast | Both | Block dequantization for K-quants and IQ codebooks; F32↔F16 and F32↔BF16 casts for rocBLAS |

rocBLAS handles are stream-owned for all three BLAS routes: F16 GEMM
(`blas_f16`), BF16 GEMM (`bf16_blas`), and prefill BLAS attention (`attn_blas`)
each live on `yuuka_stream`, are created once per stream with that stream bound
at creation (`rocblas_set_stream` is never called unlocked on a shared handle
per launch), and are accessed under their own per-stream mutex. Destroying a
stream synchronizes the stream once if any BLAS handle exists and destroys each
handle under its mutex, reporting cleanup errors through `yuuka_status`.
rocBLAS GEMM (`GEMM` path `YUUKA_GEMM_PATH_BLAS`, F16 or BF16) has stream-owned
workspace/handle state and is explicitly excluded from graph capture
(`yuuka_graph_create` returns `YUUKA_ERR_UNSUPPORTED` with context); prefill
BLAS attention is likewise non-capturable (`ATTENTION_PREFILL` capture policy
`Never`). `yuuka_event` and `yuuka_graph` record `device_index` and reject
cross-device use with a stream (`yuuka_graph_replay` checks graph vs stream,
and plan/direct/copy/graph entry points check a non-null completion event's
device against the stream before submission). Go `Stream`, `Event`, and
`Graph` track their owning `*Device` and fail with `ErrInvalidArgument` on
cross-device wrappers or on a non-nil closed `*Event` (never treating a closed
event as a nil event).

### 4.1 Kernel file ownership

`kernels/hip/` is split by owning operator family. The split is an ownership
convention for readers and reviewers, **not** a build or dependency boundary:
every translation unit includes the shared headers, and `yuuka_kernels.h` is the
single cross-family launcher interface that the bridge translation units call. That header is
deliberately not split per directory.

| File | Owner | What it owns |
| --- | --- | --- |
| `common.cuh` | shared | FP16/BF16 loads, BF16 round-to-nearest, warp reduce, the SSM four-tap convolution value |
| `quant.cuh` | shared | Packed-block decoders, host/device scale rules, int8 packing |
| `iq_decode.cuh` | shared | IQ2/IQ3/IQ4 codebooks and the per-codebook span/dot decoders |
| `kv.cuh` | shared | KV row byte layout and format helpers |
| `gemv/gemv_quant.hip` | quantized matvec | Per-dtype decode GEMV and the batched form |
| `gemv/gemv_row.hip` | quantized matvec | Row-oriented forms, pairs, and the int8 row entry points |
| `gemv/gemv_i8.hip` | int8 matvec | `dp4a` decode forms and the fused quantize-inside-block variant |
| `gemm/gemm.hip` | dense GEMM | F32/F16/BF16 rocBLAS GEMM |
| `gemm/gemm_blas.hip` | BLAS GEMM | F16/BF16 BLAS GEMM and the F32↔F16/BF16 casts |
| `gemm/wmma_gemm.hip` | FP16 WMMA prefill | Wide and clustered tiles, SwiGLU epilogue (FP32 or F16), SSM-convolution fusion, paired narrow beta/alpha (route 0/1) |
| `gemm/gemm_bf16_wmma.hip` | BF16 WMMA prefill | Direct BF16 WMMA and the packed-input form |
| `gemm/mmq_gemm.hip` | int8 MMQ | Generic, direct, and W8A8 blocked/tail tiles, tiled Q8 activations, row-major and tiled Q8_1 quantizers, the SwiGLU+Q8_1 and Q8_0 pair+tiled-Q8 fusions |
| `gemm/mmq_tile.cuh` | int8 MMQ | Fragment layout and the `stage_weights_with` hook |
| `gemm/lm_head.hip` | LM head | Streaming row-block head over every weight dtype |
| `gemm/lm_head_ws.hip` | LM head | The 512-row wide-streaming form |
| `gemm/dequant.hip` | dequantize | `yuuka_dequant_f16` device decode for K-quants and IQ codebooks |
| `embedding/embedding.hip` | embedding | Token-row gather, single-row, dynamic and batched |
| `embedding/embedding_row.cuh` | embedding | Shared packed-row expansion |
| `attention/attention.hip` | decode attention | Dense and paged KV row writers, per-head and paged decode attention, flash forms |
| `attention/qsa.hip` | sparse QSA | Indexer write, block select, sparse/scalar/packed attention, the P5.3 software-pipelined dense/sparse packed tile, `gfx1151` compile-time guards |
| `prefill/attention_wmma.hip` | prefill attention | Dense and 8:1 sparse MMA tiles, split-key passes |
| `prefill/attention_blas.hip` | prefill attention | Long-prefix rocBLAS attention |
| `prefill/prefill.hip` | prefill support | Batch norm/RoPE, dense attention prefill, and the chunked recurrence entry points |
| `prefill/gdn_chunk.hip` | recurrent prefill | The chunked gated delta-net recurrence |
| `prefill/gdn_rowsplit.hip` | recurrent prefill | The fused per-value-head row-split gated delta-net recurrence |
| `ssm/deltanet.hip` | recurrent decode | Fused convolution+L2 norm and the per-token state update |
| `ssm/ssm.hip` | SSM | `CONV1D` and `GDN` operators |
| `ops/norm.hip` | norm | RMSNorm, head RMSNorm, L2 norm, gated RMSNorm, copy, scale, SiLU·mul (FP32 or F16 output) |
| `ops/rope.hip` | RoPE | Single-row and dynamic-position forms |
| `ops/elementwise.hip` | elementwise | `ADD` and row `ARGMAX` |
| `ops/hc.hip` | hyper-connections | Replicate, concat, norm, norm-quant, scale-SILU, read-mix, write-combine/norm, up-read-mix |
| `ops/ple.hip` | PLE | Dequant, gate-mul, and convolution-add |
| `moe/moe.hip` | MoE | Route, grouped/selected experts, reduce-add, shared add, and the fused reduce + hyper-connection combine |
| `moe/moe_mmq.hip` | MoE | Grouped int8 WMMA experts and the fused gate/up+Q8_1 tile |
| `moe/moe_f16.hip` | MoE | Register-resident F16 experts and their reference route |

Remaining ownership exceptions:

- The hyper-connection up-read-mix launchers stay in the GEMM family
  (`launch_hc_up_read_mix_q8` in `gemm/wmma_gemm.hip`; `launch_hc_up_read_mix`
  and `launch_hc_down_bf16_packed` in `gemm/gemm_bf16_wmma.hip`). Their kernels
  are built directly on those files' WMMA/BF16 tile templates and packed-weight
  loader, so a move would first have to extract that tile machinery into a
  shared header. They are recorded as staying with the GEMM family, not as a
  pending move.
- The GDN chunk kernels in `prefill/prefill.hip` are not consolidated with
  `prefill/gdn_chunk.hip`: the recurrent-chunk entry also owns the SSM
  convolution, the state update, and the gated norm pass, and splitting those
  from the recurrence would need a new internal interface. Until then, the file
  that defines a launcher is the authoritative owner, not the directory name.

### 4.2 Launcher return types

`yuuka_kernels.h` keeps one return-type convention, documented at the top of the
header:

- `void` means the bridge has already validated the shape, dtype and buffer
  spans; the only remaining failure is a launch-configuration error, which the
  bridge reads with `hipGetLastError()` after the dispatch. A void launcher does
  not perform its own validation and does not return early.
- `hipError_t` marks the routes that select their tile or handle inside the
  launcher (QSA, hyper-connection, PLE, prefill attention, and the graph-only
  dynamic position advance). The bridge maps the code through `hip_error()`.
  Launchers must never return `hipSuccess` for rejected parameters:
  `launch_attention_prefill_paged_f32` returns `hipErrorInvalidValue` when
  dimensions are non-positive so the bridge surfaces an explicit
  `YUUKA_ERR_DEVICE` failure instead of silently skipping the operation.
  Native tests in `hip_plan_span_validation` cover non-zero `off[i]` acceptance
  and rejection, overlap rejection, and `int` narrowing overflow; the silent
  launcher case is tested by mutating an already-validated plan row count to
  zero and asserting non-OK execution.
- `int` carries a `yuuka_status` value on the MoE routes and a rocBLAS status on
  the BLAS routes. The bridge reports those in their own status domain; they are
  not converted to `hipError_t` because the conversion would erase the reason.
- `bool` launchers validate a route and may submit device work. `false` means the
  route was not attempted and the caller may fall back; `true` means it was
  attempted and the caller must observe `hipGetLastError()` after the dispatch.
  A `bool` launcher must not return `false` after a launch and must leave the
  sticky launch error for its caller.
- `scripts/check_launch_status.py` enforces the launcher contract for every
  non-void launcher that launches a kernel. A status-returning launcher must
  call `hipGetLastError()` before returning success; `hipPeekAtLastError()` is
  not sufficient because it does not clear the sticky error and a later
  operation could misattribute a stale failure.

Span, offset, and overlap rules at plan-add and direct-entry validation:
validators check each required/optional slot's byte range and alignment at
`off[i]` via `aligned_op_range` / `validate_op_spans` (`bridge_common.cpp`),
matching the `op_ptr` address arithmetic used by launchers. Slots that a legacy
validator checked at offset `0` (`RMSNORM` weight, paged block table and pools,
batch norm weights, selected MoE buffers, BLAS prefill scratch) now check
`off[i]`. `validate_op_spans` resolves byte ranges (so disjoint slices of one
buffer are allowed), rejects overlap with any writable span by default, and
allows explicit in-place exceptions (`RMSNORM` exact same-buffer/same-offset
`src`/`dst` or `weight`/`out` only; `RECURRENT_CHUNK` marks `conv_state`,
`matrix_state`, `alpha`, `beta`, `out`, `conv`, and `buf12`/`buf13` scratch as
writable — `alpha`/`beta` are overwritten by the triangular path — while
`qkv`, `z`, and weights remain read-only). Dimensions passed to launchers as
`int` (`RECURRENT_CHUNK` on both routes, selected MoE, `ARGMAX` vocab/rows,
batch norms/RoPE, paged geometry, QSA `block_size`) must fit `INT32_MAX`, and
products such as `RECURRENT_CHUNK`'s `expected_inner`/`expected_conv` use
checked arithmetic. QSA `block_size` still may exceed `capacity` because one
physical page can cover a shorter logical span (`paged_row` indexes page 0).

A plan operation also carries a `route` selector (`YUUKA_ROUTE_*`). It is
meaningful only on the opcode whose documentation names its routes; `0` is
always the opcode's generic route and an unknown route is rejected at plan-add
time. The selector covers the expert, LM head, batch, paged, and selected
families (the MoE expert and LM head families since ABI 33, the rest since
ABI 34):

- `MOE_GATE_UP` / `MOE_DOWN`: `YUUKA_ROUTE_MOE_{GROUPED,GROUPED_WS,Q8,MMQ,F16,
  SELECTED}` choose the expert form.
- `LM_HEAD`: `YUUKA_ROUTE_LM_HEAD_{STREAMING,WIDE}`.
- `GEMV`, `RMSNORM`, `RMSNORM_HEADS`, `ROPE`, `EMBEDDING`: the `*_BATCH` route
  is the chunked row form of the one-token opcode.
- `KV_WRITE`: `YUUKA_ROUTE_KV_WRITE_{BATCH,PAGED,PAGED_BATCH}` covers the dense
  row block and both paged forms.
- `ATTENTION` and `ATTENTION_PREFILL`: the `PAGED` route addresses the pool
  through the block table.
- `MOE_ROUTE`: the `SELECTED` route skips the assignment bins and serves the
  one-row decode and the small multi-row verify router with one warp per row.

ABI 51 removed all 22 former variant opcodes (`GEMV_BATCH` through the ABI 33
MoE expert, LM head, and grouped-expert variants) and permanently reserved their
numeric values. The Go planner and native tests emit only the base opcode plus
the route; `tests/hip/plan_validation_test.cpp` pins that every retired numeric
code is rejected at plan-add with `YUUKA_ERR_UNSUPPORTED`.

## 5. Selection rules

### 5.1 Decode matvec

The decode selector decides the family from dtype, row count, and output width:

The tier-1 decode path keeps the 512-output floor for F32 and the 256-output
floor for the other dtypes. A two-to-sixteen-row all-logits speculative-verify
block on the `qwen4exp` production fast route takes the packed-span multi-row
matvec for every dense projection whose input width satisfies the streaming
alignment (`Qwen4ExpOptions.Tuning.Prefill.DisableVerifyStreaming` restores the tier-1 routes for A/B
measurement). The multi-row kernel accepts any whole number of sixteen-value
lane spans and clamps a partial final K step, so a 256-value hyper-connection up
projection and other narrow shapes share the packed-span mapping; the single-row
decode kernel keeps its 512-value K-step requirement and output-width floor. The
verify output head and router use the same streaming head, and the
hyper-connection norm fuses its Q8_0/BF16 injection into one kernel for the
verify rows.

1. A shape in the matvec dtype set, with a K width aligned to the block layout
   and a row block of at most 16 rows, uses the **streaming** family at or above
   the measured output-width crossover. One-row decode uses a 512-output floor
   for `F32` and a 256-output floor for the other matvec dtypes; the 1-16-row
   prefill tail keeps its own 512-output (K-quant) and 1024-output (other
   dtypes) crossover.
2. Inside that family a one-row block with a suitable K width uses the
   **remapped one-row** form; every other row count and K width uses the
   **channel-parallel** form.
3. Anything else uses the **per-row** matvec. The narrow recurrent projections
   (the 32-output `beta` and `alpha` shapes) and the 256-output `F32` MoE router
   fall here on purpose: the streaming kernel cannot fill the device at 32
   outputs, and expert selection is sensitive to the reduction order at the
   router. The 256-output `Q8_0` hyper-connection down projection is above the
   non-`F32` floor and takes the streaming route.
4. The **int8** matvec replaces the FP32 route only when the corresponding
   planner option is set. It stays off by default because the measured route is
   slower end to end; the model report records the comparison.

The exact prefill route is the exception: its final decode step uses the
512-output floor for every dtype, so tier-1 last-row logits stay bitwise
reproducible. The lower non-F32 floor applies to the default and fast routes.

The one-row decode sweep measures the streaming form ahead from 256 outputs; the
F32 router keeps the 512 floor so its reduction stays exact. The vocabulary
output is wide enough for either predicate, so both tails select the streaming
form there. The measured crossovers are recorded in the model reports.

### 5.2 Prefill matmul

The prefill selector returns the route for a dtype and shape; the native
launcher may then upgrade a generic decision to a device-specific tile.

| # | Condition | Route |
| --- | --- | --- |
| 1 | K-quant, aligned K, small row block, wide output | streaming matvec |
| 2 | `F16`, tall-skinny (`K > N`), small row block | rocBLAS |
| 3 | `F16`, tall-skinny (`K > N`), larger row block | rocWMMA |
| 4 | `F16`, wide (`K ≤ N`), very small row block | batched matvec |
| 5 | `F16`, wide (`K ≤ N`), medium row block | rocWMMA |
| 6 | `F16`, wide (`K ≤ N`), large row block | rocBLAS |
| 7 | K-quant, aligned K and output, large row block | int8 MMQ |
| 8 | `M < 4`, or `K > N` with a very small row block | batched matvec |
| 9 | otherwise | rocWMMA |

The Go planner may select a wider device-specific tile for aligned K-quant
shapes on gfx1151, including a Direct FP16 form for short chunks and a Direct
MMQ form for measured cells. Every other cell keeps the generic tile. The
measured cell set is recorded in the model reports and encoded in Go
`engine/gpu/route` (`MMQDirectShape`, `SelectMMQDirectTileJ`,
`SelectMMQDirectSwizzle`): the kernel TU keeps only the
generic tile selection and receives the resolved direct flag, Q8_0 token tile,
and swizzle as explicit launcher arguments written into the plan op. The table
was measured on gfx1151 (Radeon 8060S) with ROCm 10.1.0 / HIP 7.16.26385;
changing it is a dispatch change and needs fresh measurements with that
environment recorded.

On gfx1151, Q4_K, Q5_K, and Q6_K use Direct MMQ for the measured attention
and recurrent projections `2560 → 6144/10240/12288` and `6144 → 2560`
at 64–1024 rows. The 10240- and 12288-output Q6_K cells use channel
swizzling. Partial row tiles are masked.

The `qwen4exp` prefill planner submits at most `qwen4FastPrefillRowCap` rows
per chunk, which is 2048 on gfx1151, and takes the fast route described below
for every plan with at least `qwen4FastPrefillMinRows` rows (128). Standalone
plans below that floor keep the 16-row arithmetic of tier 1. A final tail of
`qwen4FastTailMinRows` (16) through 127 rows that follows a fast prefix in the
same session (or a prefix-cache-resumed session at a position of at least 128
rows) takes the lower-row fast tail route (`prefillTailLogit`) instead: dense
projections use the lower-row quantized portable selector (int8 MMQ/WMMA/BLAS,
no wide F16 GEMM below 128 rows), the routed experts take the quantized
grouped routes from the 16-row `MoEPrefillMinRows` floor, the recurrent
delta-net layers use the fused row-split route, the shared Q8_0 pair takes
the fused tiled form from 64 rows, and the packed QSA tile is used from 64
rows. The 128-row floors stay in force for the wide F16 dense GEMM, the F16
WMMA routed-expert route, the Q8_0 hyper-connection up/read-mix and fused
reduce/combine, the SSM convolution epilogue, the attention projection
epilogues, the shared-expert side-stream overlap, and the paired beta/alpha WMMA
route. The fast tail drifts from tier 1 and is accepted by the fast-route
gates; `Qwen4ExpOptions.Tuning.Prefill.DisableTailFast` (or its test-only harness
env) keeps the tier-1 tail for A/B, and `--prefill-exact` keeps tier 1 for the whole prefill. The cap
was raised from 512 after the 1024-row chunk measured below
twice the 512-row wall and the 2048-row chunk below four times it, with the
router's partial 64-row block and the adjacent hyper-connection update/mix
blocks in place. The P5.5 evaluation kept the default at 2048 because 4096,
8192, and 14208-row submissions measured slower per token at depth 8192 and
32768; `qwen4MaxPrefillChunk` (16384) is the measurement ceiling admitted
through `Qwen4ExpOptions.Tuning.Prefill.RowLimit` (measurement harnesses may
set the test-only harness env for the same option). A resize
clamps to that ceiling, charges the incremental prefill workspace against
available UMA after a reserve capped at 2 GiB, and advances the prefill
generation so cached slot and tail plans are rebuilt and reused. Two tiers sit
above the 16-row streaming matvec family:

- **Tier 1** (`Qwen4ExpOptions.PrefillFastNumerics` off, a standalone plan below the
  row floor, or the `Qwen4ExpOptions.Tuning.Prefill.DisableTailFast` final-tail opt-out) keeps the
  arithmetic of the 16-row submission. Dense projections take the
  weight-staged multi-row streaming form (`LM_HEAD` with
  `YUUKA_ROUTE_LM_HEAD_WIDE`, bitwise equal
  to `ceil(rows/16)` submissions of the 16-row form) where the measured sweep
  puts it ahead, and the row-blocked streaming or batched GEMV route otherwise.
  The shared expert stays on separate gate/up and down projections, the router
  always takes the row-blocked GEMV, and the routed experts take the typed
  grouped kernels (`MOE_GATE_UP`/`MOE_DOWN` with
  `YUUKA_ROUTE_MOE_GROUPED_WS`), which decode the same digits as the grouped
  kernels and are bitwise equal to them. The hyper-connection fusion stays off
  because it stages BF16 operands. Its row cap stays at `qwen4PrefillRowCap`,
  which is 128.
- **The fast route (default)** takes the quantized multi-row routes: int8 WMMA
  MMQ for the packed projections including most Q8_0 dense weights, the wide
  F16 WMMA dense GEMM (`YUUKA_GEMM_PATH_F16_128`) for the measured Q8_0 and
  BF16 projection classes, the paired narrow beta/alpha projection (Q8_0,
  BF16, F16, Q4_K, Q5_K, Q6_K, IQ4_XS), BF16 rocBLAS for the remaining BF16
  weights, the fused shared-expert Q8_0 gate/up MMQ pair writing the tiled Q8
  activation consumed by its down projection, the ABI 42 W8A8 blocked Q8_0
  tile (with tiled Q8 producers and the fused HC scaled-SiLU F16 epilogue),
  the fused SwiGLU gate/up pair when the shared-expert projection class selects
  WMMA (with the F16 output form when the shared down projection takes the wide
  F16 route), the fused hyper-connection mix (including the mixed
  checkpoint's Q4_K down/inject/up outlier layer), the F16 WMMA assignment
  tiles for Q4_K/Q5_K/Q6_K/Q8_0 routed experts, and the int8 WMMA assignment
  tiles for the remaining IQ4_XS and IQ experts. On the GSQ expert geometry the
  F16 WMMA expert route is selected for IQ1_M at every fast row count and for
  the other IQ codebooks from 512 rows, where it beat the int8 WMMA route on
  every measured pair (see the GSQ report); below that floor they keep the
  measured int8 WMMA or Q8_1 `dp4a` fallback. Those routes drift from the
  FP32 reference on the qwen4exp checkpoints: measured relative logit RMS is
  0.12-0.17 against 2e-5 at or below 16 rows, which can move greedy tokens.
  They are accepted only by the diverse-criteria gate, never by the tier-1
  parity gate.

`Qwen4ExpOptions.ReencodePrefillQ8` (`--prefill-reencode-q8` on the CLI and server)
opts into a load-time Q8_0 copy of every packed non-Q8_0 dense prefill
projection and routed-expert matrix, while decode keeps reading the original
weights. The copy is built row by row through the pure-Go dequantizer and
`tensor/quant.QuantizeQ8_0Row` (`quant.QuantizeQ8_0Row`) into a resident device buffer; hyper-connection
weights, the router, embeddings, and the output head keep their original
layouts. Prefill planners resolve the copy through `prefillWeight` and select
their routes with the Q8_0 dtype, so a future codebook with a decode kernel but
no bespoke prefill kernel can take the Q8_0 WMMA/MMQ routes without a new
kernel. The extra bytes are reported as `PrefillReencodeBytes` and charged to
UMA admission; an opted-in open fails rather than silently dropping the copy
when it does not fit. The option is off by default and creates no copy when
false.

The wide F16 dense route is a prefill-only GEMM. Its production tile covers 256
output channels by 128 tokens with a 512-thread block: sixteen waves split into
eight channel waves and two token waves, each wave holding two 16-channel
fragments by four 16-token fragments. One decoded weight stage (32 KiB) and one
activation stage (16 KiB) fill the 48 KiB workgroup LDS; the Q8_0, BF16, F16,
Q4_K, Q5_K, Q6_K, and IQ4_XS weights and the F16 activation use a 64-value K
step and are consumed as four dependent K16 WMMA steps. The default kernel
prefetches the next K64 stage's activation tile and decoded weight spans into
registers while the current stage's WMMA chain runs, with a `sched_barrier`
before the matrix work and a commit to LDS at the stage boundary; the decoded
values, per-wave accumulator tile, and ascending-K order are unchanged, so the
prefetched and legacy forms are bit-identical. For outputs with at least 16
256-channel blocks (4096 channels) the launch maps four channel blocks per
token tile in block order so they share the activation stage while the group's
weight stage stays resident across the row sweep; narrower outputs keep the
original weight-fastest order. When the cached F16 activation of a wide
submission exceeds 24 MiB, the launch groups every channel block so each row
tile is shared across the full output width instead; this is a launch-order
change only and `Qwen4ExpOptions.Tuning.Prefill.DisableDenseLargeRaster`
(test-only harness env `YUUKA_QWEN4_NO_DENSE_LARGE_RASTER=1`, never a launcher
`getenv`) passed in `n[3]` restores the four-block
rule for A/B and the bitwise comparison.
`YUUKA_ROUTE_GEMM_F16_LEGACY` on the F16_128 op
and `Qwen4ExpOptions.Tuning.Prefill.DisableDensePrefetch` (or its test-only
harness env `YUUKA_QWEN4_NO_DENSE_PREFETCH=1`) selects the pre-P5.1 one-stage
blocking kernel and order for A/B measurement.
Direct fragment stores write the FP32 output. A 128-channel by 128-token
reference tile with a 256-thread block and 32 KiB of LDS stays available
through `u[2] = 128` for the tile-invariance test and the A/B measurement, and
a 256-thread form of the 256-channel tile uses an LDS transpose epilogue with
a 48-float stride (two 32-channel slabs per pass) for the same measurement; the
direct-store form measured faster (the transpose form measured about 1.4-1.8x
slower on the checked-in sweep cells), so it is the production selection.
With `YUUKA_OP_FLAG_SSM_CONV` the same production tile stages each 32-token
window of the full 256-channel row block through the stage LDS after the K loop
and applies the four-tap depthwise convolution in the epilogue; the gated
delta-net section owns that path.
With `YUUKA_OP_FLAG_ATTN_NORM_ROPE` the same 32-token epilogue window applies
per-head RMSNorm and RoPE to the active head segments of the QSA query and
indexer query projections before the FP32 store; `YUUKA_OP_FLAG_ATTN_KV_STORE`
writes the tile directly into the paged KV pool through the block table, alone
for the value projection and with `ATTN_NORM_ROPE` for the key projection.
One warp owns one `(row, head segment)` and loads the eight tree lanes per
thread; its reduction reproduces `block_reduce_sum<256>` and the RoPE uses the
split kernel's `powf`/`cosf`/`sinf` expressions, so every output and pool byte
is bit-identical to the split `RMSNORM_HEADS` + `ROPE` + `KV_WRITE` sequence.
The key/value epilogue stores F32/F16 rows as 16-byte vectors and Q8_0 rows
with the split per-32-block quantization. The projection epilogue requires the
production 256-channel/512-thread tile, `n_out % 256 == 0`, at least 128 rows,
a rotation dimension of at most 64, and a head layout that tiles the 256-column
output. It reads the execution position (plus the `f[2]` displacement) and is
therefore not graph-capturable. The planner fuses the query, indexer query, key,
and value projections on the fast gfx1151 route from 128 rows;
`Qwen4ExpOptions.Tuning.Attention.DisableFusion` and
`YUUKA_QWEN4_NO_ATTENTION_FUSION=1` keep the split passes for A/B measurement.
The 128-wide `indexer.k_proj` (rocBLAS BF16) and its `QSA_INDEXER_WRITE` block
pooling stay split: the pooling combines ratio-4 rows across arbitrary chunk
starts and projection-tile boundaries.

Shared-expert SwiGLU format output (ABI 41). On the `qwen4exp` fast gfx1151
route, a Q8_0 shared-expert gate/up pair takes `GEMM_SWIGLU_Q8_TILED`
(opcode 79). A 256-thread CTA owns 64 gate channels and the matching 64 up
channels for 64 tokens: four waves compute the gate rows and four compute the
up rows against one shared activation stage, keeping the same 30,720-byte LDS
budget and two-block occupancy as the split direct Q8_0 projections. Each
warp's K order and FP32 scale expression match the split direct MMQ kernels,
and the epilogue publishes gate results in LDS, computes `silu(gate)*up` in
place, and quantizes each 32-channel block with the same absmax, scale, and
`rintf` arithmetic as `SILU_MUL_QUANT_Q8_1`. The output is the tiled Q8 layout
shared with the ABI 42 W8A8 kernel: one 576-byte tile per `(token tile of 16,
32-value K block)`,
holding two 256-byte WMMA-fragment halves for the 16 tokens followed by 16 FP32
token scales, token-tile-major then K-block-major. The fused path writes the
result directly there and the down projection reads it with `GEMM` path MMQ
plus `YUUKA_OP_FLAG_MMQ_TILED_ACT` and the legacy direct tiled flag; the direct
Q8_0 tile stages the two 16-byte halves and scale with no row-major
intermediate, and the Q8_0 output is bit-identical to the split pair plus
separate `SILU_MUL`/`QUANT_Q8_1` and row-major Q8_0 MMQ consumer. At 2048 rows
the shared block's plan drops from five ops per layer to three (input Q8_1
quantize, fused pair, tiled down), and real 128/512/2048-token fast logits are
bit-identical to the split arm. At P2.4 the tiled down staging measured 0.55 ms
slower than the row-major direct tile at 2048 rows; ABI 42 adds the W8A8
blocked consumer for the same layout, but on the shared down shape the W8A8
kernel measured 9.06 ms against 6.9-7.0 ms for the direct tiled consumer, so
the shared Q8 pair keeps `YUUKA_OP_FLAG_MMQ_TILED_LEGACY` and the W8A8 kernel
serves the HC down and eligible generic Q8_0 projections instead.

The F16 counterpart is available for shared-expert routes whose down
projection takes the wide F16 route: `YUUKA_OP_FLAG_SWIGLU_OUT_F16` on
`GEMM_SWIGLU` and `YUUKA_OP_FLAG_SILU_OUT_F16` on `SILU_MUL` write the
round-to-nearest F16 image (matching `CAST_F16`) directly into the down
projection's F16 activation buffer, skipping the FP32 SwiGLU intermediate and
separate cast. The FP32 and F16 SwiGLU epilogues call one out-of-line device
helper so inlined `expf` contraction cannot round the two forms one ULP apart;
`hip_prefill_wmma_test` compares every F16 byte against the FP32 route plus
`CAST_F16` for all SwiGLU dtypes and both tile forms, and repeats the
`SILU_MUL` comparison over 65,537 values. `Qwen4ExpOptions.Tuning.MoE.DisableSharedExpertFusion`
and `YUUKA_QWEN4_NO_SHARED_EXPERT_FUSION=1` keep the split shared-expert
gate/up, SwiGLU, and downstream-format passes for A/B measurement;
`Options.NoPairFusion` additionally keeps the split Q8 pair/projection pair.

Shared-expert side-stream overlap (ABI 49, P5.6). On the gfx1151 fast qwen4exp
route, the Q8_0 shared expert's gate/up and down operations run as one
side-stream plan range per layer while the routed experts run on the main
stream. The subIn quantization stays on the main stream before the fork so the
shared gate/up reads the same staging the routed MMQ plans may reuse, and the
fused or split reduce is the join operation, so it waits for the shared output
before reading it; sharedQ8/sharedDS/sharedOut are disjoint from the routed
xQ8/xF16/moe buffers. The plan owns one fork event and one join event per
range, the model owns the side stream, and no Go pointer or buffer lifetime
changes. The serial execution order is unchanged, so the overlapped and serial
logits are bit-identical at every measured prompt and repeated prefill. The
serial shared-expert cell (`GEMM_SWIGLU_Q8_TILED` plus the shared down Q8_0
MMQ) is 20.4 ms at 2048 rows and 70.9 ms at 8192 rows; overlap slows the
concurrent routed gate/up (+17.7 ms at 2048, +64.4 ms at 8192) and the shared
cells under UMA contention, leaving measured wall gains of about 1-14 ms
depending on row count. `Qwen4ExpOptions.Tuning.MoE.DisableSharedExpertOverlap` /
`YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP=1` keep the serial schedule for A/B.

Q8_0 weights are decoded with the 1024 magic construction instead of per-code
conversion: the sign-bit flip carries `q + 128` as an unsigned byte, the 1024
magic makes it the mantissa of a `1024 + code` F16, subtracting 1152 recovers
the signed code, and one packed FMA rounds `d * q` once. The result is the
bit-identical image of the scalar decoder. The F16 activation form is a
separate `CAST_F16` pass (`YUUKA_OP_FLAG_F16_ACT` on the GEMM) that converts
`rows * n_in` values once per projection group and is keyed on the group's
source span and shape; it is bit-identical to the in-tile FP32 conversion. The
planner selects the F16 route per measured shape: the 2048 -> 4096/8192 query
projections at every fast-route row count, the 4096 -> 2048 output projections
from 256 rows up (the int8 route's own Q8_1 pass makes the group total higher
even where its GEMM is 1.2 ms faster), the 256 -> 8192 hyper-connection up
projection, the BF16 PLE and indexer projections at 512 outputs or more, and
the mixed-quantization checkpoint's Q4_K/Q5_K/Q6_K/IQ4_XS attention and
recurrent projections at up to 16384 rows ([Qwen4 GSQ-RCO report](benchmarks/qwen4_35b_a3b_gsq_rco_iq3_xxs.md)).
The per-shape cells at 512 and 2048 rows are in
[docs/benchmarks/qwen4_35b_a3b.md](benchmarks/qwen4_35b_a3b.md). The 512-wide
outputs and the 8192 -> 256 hyper-connection down keep their int8 routes.
`MoEPrefillF16` is unrelated: it is the grouped routed-expert route.

The paired narrow beta/alpha projection replaces the two 32-output WMMA
projections of one GDN layer with one launch that writes both rank-32 rows from
a shared activation tile. On gfx1151 at 128 rows or more it accepts equal-shaped
Q8_0, BF16, F16, F32, Q4_K, Q5_K, Q6_K, or IQ4_XS recurrent weights when the
hidden width meets the dtype's K alignment and the rank is 16-aligned; every
generic path decodes the same F16 operands and keeps the single-matrix WMMA
accumulation order. ABI 50 added route 1
(`YUUKA_ROUTE_PREFILL_PAIR_WIDE`, `Qwen4ExpOptions.Tuning.Prefill.DisablePairWide` /
`YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE=1` opt-out): one warp computes 32 channels of
both matrices (64 outputs) per 16-row panel, sharing one activation operand
across four WMMA accumulators and keeping separate accumulator arrays per
panel so the compiler schedules all four weight operands ahead of the WMMA
group. Q8_0 uses the pinned magic decode; generic dtypes decode each weight
span to F16 once and `narrow_span_operand` bit-copies the half words directly
into the WMMA operand layout, replacing route 0's FP32/half2 conversion
round-trip. Route 1 requires a rank divisible by 32 and is bit-identical to
route 0 (bitwise native and real-model gates at 128/512/2048 rows and repeated
prefill). The planner schedules the pair before the other GDN projections and
selects route 1 for every 32-aligned rank except Q8_0 arms below 1024 rows,
where route 0 is measured faster; route 0 stays the rank-16 and opt-out arm.
On the GSQ checkpoint at 2048 rows the 30 paired ops move from 14.61-15.67 ms
to 8.38-8.58 ms (P6 target <= 8-9 ms met). The decode counterpart uses the same
streaming pair kernel over the 512-value K step for equal-dtype narrow
beta/alpha matrices and is gated behind `Qwen4ExpOptions.PrefillFastNumerics` (and
`NoPairFusion`/`ForceDecodeGemv` for A/B) so the tier-1 exact-output contract
keeps its per-row matvecs.

The small verify row block (rows 2..5) extends the packed-span multi-row
matvec to a two-matrix form: one warp owns an output row, decodes both weight
matrices' spans with `decode_span16`, and reuses each activation span across
both matrices and all verify rows. For rows 6..16 the pair uses
`lm_head_pair_rows_kernel`, a two-matrix form of the multi-row streaming tile:
it stages the same activation block in shared memory, walks the same 256-value
K steps and 128-value halves, and accumulates and reduces each channel in the
same order with two channels per warp so the two matrices fit the register
budget. Both ranges are bitwise equal to the separate `AddLMHeadAt`
submissions, including the fused SwiGLU epilogue; `TestDenseFormats` pins the
five-row forms and `TestDenseFormatsVerifyRows` pins rows 5, 6, 10, 11, and 16
against the CPU dot product and bitwise against the separate `LM_HEAD`
submissions. The verify planner uses the SwiGLU pair for the shared-expert
gate/up and the two-output pair for `ssm_beta`/`ssm_alpha` for every verify row
block when `NoPairFusion` is off. The operation is the `GEMV_PAIR` record with
the row block in `n[3]` (zero or one for the single-row decode form) and is
validated to rows 1..16.

The FP32 MoE router takes the wide 104-row by 256-channel tiled GEMM for fast
submissions of at least 256 rows, and the legacy 64-row by 64-channel tile for
smaller submissions of at least 64 rows; the final partial row block of either
tile pads the input rows with clamped row loads instead of falling back to the
row-blocked GEMV. Both tiles keep one ascending-K FP32 accumulator per output,
so they are bitwise equal to the scalar router on the same rows and to each
other. The qwen4 planner uses them up to the largest submission (16384 rows);
the legacy router flag keeps its 1..4096-row validation bound.
The wide tile runs one 32x13-thread block (416 threads) per 104-row block with
an 8x8 thread output tile and stages one 32-K stage of both operands in LDS
with a padded stride; each thread prefetches the next stage's 16-byte vectors
into registers while the current stage's compute loop runs. At 2048 rows its
20 blocks fill the 20 multiprocessors, halve the legacy tile's DRAM traffic,
and overlap the next stage's global fetch with the FMAs. On the legacy tile the
block raster order picks which operand stays resident: submissions of up to
512 rows run the row blocks of one channel block back to back so the 2 MiB
weight matrix is reused while resident, and larger submissions run the channel
blocks of one row block together so the multi-megabyte activation is. The order
changes only the block schedule, not any output value. `Qwen4ExpOptions.Tuning.MoE.DisableRouterTile`
(and the `YUUKA_OP_FLAG_F32_ROUTER_LEGACY` op flag) restores the legacy 64x64
tile at every row count for A/B measurement.

Above 512 rows the fused Q8_0 hyper-connection mix submits the pending residual
update (attention or MoE output) and the norm/quant, down, and up/read-mix that
consume it as adjacent 512-row blocks. The block keeps the updated residual in
the shared cache between producer and consumer; the arithmetic and row order are
unchanged, so it is bitwise equal to one launch over the whole chunk. Tiling
only the consumer without the producer was measured slower and is not used.

The fast-route cells and the row cap are measured in
[docs/benchmarks/qwen4_35b_a3b.md](benchmarks/qwen4_35b_a3b.md). The Q8_0 dense
weights use the int8 MMQ tile family. Q8_0 has no generic K-quant MMQ tile, so
the ABI admits only its 128-aligned shapes at 64 or more rows and every other
Q8_0 shape stays on the FP16 WMMA route. The legacy direct Q8_0 tile uses a
32-token tile for the measured `8192 → 256` hyper-connection down cell (which
doubles the CTA count at 512 rows), and a 64-token tile for the other measured
Q8_0 cells. Q8_0 and the IQ4 codebooks carry one scale per 32 values and no
minimum, so the direct and generic epilogues skip the second scale slot, its
LDS read, and the extra FMA that the Q4_K/Q5_K minimum or the Q6_K second
16-value scale needs; the Q8_0 weight stage also no longer writes the unused
zero slot. The skipped term is `fmaf(0, ds, sum)`, which adds no rounding, so
the output matches the two-term form bit for bit except that an exactly
negative-zero partial sum would become positive zero.

ABI 42 adds the W8A8 blocked Q8_0 GEMM on gfx1151. `w8a8_blocked_kernel` is a
256-thread, eight-wave int8 WMMA CTA over the 576-byte tiled Q8 activation
layout. It prefetches the next stage's packed weights and activation tiles into
registers while the current stage's WMMA work runs, stages the weight scales
in swizzled LDS slots so a lane's eight scales load as two `float4`s, and
applies the same ascending 32-value-block FP32 scale FMA order as the direct
Q8_0 tile. Its grouped 2D block raster keeps a 4096-token window per group
unless the HC F16 route selects a rows-fastest grid. The epilogue reuses the
staging LDS to transpose wave output and writes contiguous 128-byte FP32 lines
(or 64-byte F16 lines for the fused HC output). `w8a8_tail_kernel` handles a
1..16-row tail after a 128-row tile for K up to 10240 by replaying the same
ascending-block FMA order, so blocked, tail, legacy direct, and row-major direct
outputs are bit-identical. The launcher selects:

- FP32 output at 96 or more rows: `BM=64 BN=128 BK=4` with `WM=2 WN=4` when
  `n_out <= 512`, and `BM=128 BN=128 BK=2` with `WM=4 WN=2` otherwise; below
  96 rows it uses `BM=128 BN=64 BK=4` with `WM=4 WN=2`.
- F16 scaled-SiLU output (`YUUKA_OP_FLAG_MMQ_SILU_F16`, scale in `f[0]`):
  `BM=32 BN=128 BK=8` with `WM=1 WN=8` and a rows-fastest grid for 96..1024
  rows when `n_in % 256 == 0`, and `BM=64 BN=128 BK=4` with `WM=2 WN=4`
  otherwise. It requires Q8_0 weights, `n_in % 128 == 0`, `n_out % 128 == 0`,
  at least 96 rows, and a 16-byte-aligned output. Its epilogue applies the
  shared `hc_scaled_silu` expression (the `HC_SCALE_SILU` arithmetic) and
  rounds once to F16, matching `HC_SCALE_SILU` followed by `CAST_F16` bit for
  bit. `YUUKA_OP_FLAG_MMQ_TILED_LEGACY` selects the direct tiled consumer for
  A/B and is mutually exclusive with `MMQ_SILU_F16`.

`YUUKA_OP_FLAG_MMQ_TILED_ACT` on `GEMM` path MMQ with Q8_0 weights reads
`buf[1]` in the tiled layout with `buf[3]` null. Without
`YUUKA_OP_FLAG_MMQ_TILED_LEGACY` it dispatches the W8A8 blocked kernel; with
that flag the ABI 41 direct Q8_0 tile stages the two 16-byte halves and token
scale and leaves the per-output K accumulation order and scale application
unchanged. Both produce the same FP32 bytes as the row-major Q8_1 direct route,
and `MMQ_SILU_F16` produces the same F16 bytes as `HC_SCALE_SILU` +
`CAST_F16`.

The ABI 42 flag `YUUKA_OP_FLAG_Q8_TILED_OUT` makes `QUANT_Q8_1`,
`SILU_MUL_QUANT_Q8_1`, `HC_NORM_QUANT_Q8`, `HC_WRITE_NORM_QUANT_Q8`, and
`MOE_REDUCE_HC_COMBINE_Q8` write the 576-byte tiles directly into their digit
destination. The destination must be 16-byte aligned and hold
`yuuka_q8_tiled_bytes(rows, width)` bytes with a 128-aligned width; the
row-major scale buffer stays required and validated but is not written. The
producers keep their existing absmax/scale/`rintf` arithmetic and route only
the finished word and block scale through `store_q8_tiled_lane`, so tiled
digits and scales match the row-major producer bit for bit.

The narrow FP32-activation BF16 GEMM tile keeps aligned outputs
between 8 and 60 channels divisible by four reusing each activation vector
across four channels. The wave evaluates four rows at a time and preserves the
per-output FP32 accumulation and reduction order. Four-channel HC inject uses
its dedicated projection for the aligned full-row shape.
On gfx1151 the BF16 prefill GEMM uses native BF16 WMMA when K and N are
multiples of 64 and both operands are 16-byte aligned. Narrow outputs can split
a deep K from 128 rows and reduce the FP32 partials in fixed order. This uses
only the writable scratch span declared by the plan. Qwen4 reserves
its existing BLAS scratch buffer for this purpose. Projections of the
same input and dtype share one activation cast. The MoE router keeps FP32
activations. Dense IQ4_NL and IQ4_XS use MMQ from 64 rows when `N >= 64`
and K is a multiple of 128 and 256, respectively. From 64 rows the measured
shapes take the int8 WMMA direct layout with masked token tiles. Small
batches retain decode activation precision.

For 17–31 rows, the aligned gfx1151 FP32-input WMMA path for the
10240-by-320 HC down projection uses one wave per 16-by-16 output tile.
It loads the original BF16 weights, converts the inputs and weights to FP16
with round-to-nearest-even, and retains the original sequence of K16 WMMA
accumulations into FP32. Misaligned inputs or weights use the staged WMMA
tile. The qwen4exp row cap above keeps prefill below this row count, so the
route stays unselected there and serves the other architectures.

The native gfx1151 packed HC-down route uses the existing GEMM descriptor with
the `BF16_HC_PACKED` path. The path takes its `n_in`, `n_out`, and `batch`
geometry from the plan fields (`op.n[0..2]`) and once more supplies decoded
coordinates and hidden/stream/row launch parameters to the kernels instead of
entering with hard-coded `10240` and `320` arguments. Supported geometry is an
explicit capability declaration: `kHCPackedDownCapabilities` in
`kernels/hip/yuuka_kernels.h` (native validator) and
`route.PackedHCDownCapabilities` (Go planner) declare the single
2560-hidden, 4-stream, 320-low-rank, 512-packed-input-row cell. A plan whose
`op.n[]` geometry does not match a capability entry is rejected by
`yuuka_plan_add` with an explicit unsupported capability error, and the
qwen4exp engine fails model planning before allocation when its
hidden/streams/low-rank is outside the table. The path accepts BF16 weights,
32–16384 input rows, a declared scratch span, and aligned weights, activation
and scratch buffers. Its channel tile and split-K selection, accumulation order
and FP32 reduction match the original native BF16 path with the same scratch
reservation.

At the capability's packed-input row cell (512 rows for the table cell),
Qwen4 prefill can also write the BF16 activation in `[row/16][K/8][16][8]`
order. The packed-weight GEMM opts in and the plan marks the immediately
preceding HC norm (`norm.n[0..2]` hidden/streams/rows) only after validating
their matching activation span, capability geometry, and tail flags. The norm
still emits fused injection and either the FP32 norm or the reconstruction
scales. The GEMM loads both BF16 operands directly and retains the K16
accumulation and two-split FP32 reduction. Only this GEMM consumes the packed
activation before the span is reused. Explicit injection and BF16 up/mix keep
the row-major BF16 activation. Both input layouts use the same device buffers
and scratch reservation.

`qwen4exp` selects this route at model open when it can use BF16 HC fusion
on a native gfx1151 build, its prefill capacity is at least 32 rows, and the
UMA admission budget fits one packed copy of every eligible down weight plus
the upload staging span. The row cap keeps the capacity below that minimum, so
the route is currently never selected and `Qwen4ExpOptions.PackedHCDown` fails with the
missing-capacity diagnostic instead of enabling it. If the packed budget fails,
the default selection checks admission with the original weights. Allocation
and transfer errors are returned. The packing layout is
`[output/64][input/16][2][64][8]` in little-endian BF16. The original weights
serve decode, prefill below 32 rows, and projections outside the packed shape.

`Qwen4ExpOptions.DisablePackedHCDown` keeps the original layout at model open.
`Qwen4ExpOptions.PackedHCDown` requires the packed route and errors if eligibility or
admission fails. `SetPackedHCDown` switches subsequent prefill plans when both
layouts are resident, and is a benchmark-only model-global override rejected
with an error while more than one session is active on the shared model
(serving callers use `Options` at `Open`). Model close releases both layouts.

The prefill output tail is an `N >> M` shape with a small row block. It uses the
streaming matvec whenever the row count, dtype, K alignment, and the output
width predicate hold, and one per-row matvec per row otherwise.

### 5.3 Prefill attention

The selector mirrors the native kernel choice:

1. **Split-key MMA** for long prefixes on covered KV formats, head width, and
   query-head geometry, when the plan binds the split scratch and the Go
   planner resolves the position range into the explicit split-count flag.
2. **Unsplit FP16 MMA** when the query heads are a multiple of the KV heads for
   any supported pool format, or the 8:1 grouped-head geometry on an `F16` pool
   at the supported width; head width is 64, 128, or 256, and either the chunk is
   large enough or the absolute position has reached the measured threshold.
3. **Tiled scalar attention** otherwise, including head widths outside the MMA
   set. Head widths above 256 are rejected as an unsupported capability.

The query layout is the gated Qwen3.5 layout: the second head-sized half of each
query vector gates the output through a sigmoid. The ABI also carries a dense
variant without the gate; no supported model selects it. The rocBLAS `F16` route
is opt-in and serves only as a comparison point.

The FP16 MMA tile gathers K and V through the block table with one thread per
key vector run: the thread that stages a key resolves its paged row once and
reuses it for every vector of that key, so the page-table division leaves the
per-vector path. The staged values, LDS layout, and causal zero fill are
unchanged, so the tile arithmetic is unchanged (the isolated F16 output is
bit-identical to the per-vector form). In the
Qwen4 prefill the QSA attention at the 2048-row chunk with no prefix fell from
51.7 to 44.1 ms; with a 2048-token prefix, where the staged pool reads set the
rate, the class was unchanged.

### 5.4 Decode attention and KV index

The split-key decode kernel serves a KV head group of 1, 2, 4, or 8 query heads
with a head width that is a multiple of four; every other shape keeps the serial
per-head kernel. The split tile and the partials workspace are sized at plan
construction, and a captured graph keeps its recorded tile extent. Positions
past the live length are skipped before any K/V read.

Every position maps through the int32 block table
(`block_table[p / block_size] * block_size + p % block_size`), and the table and
pools are device buffers.

### 5.5 MoE

The plan builds routing, gate/up, down, and reduce-add steps per MoE sub-layer,
plus a shared-expert add. One token with a bounded expert count and routing-slot
count uses the selected-expert form, which reads only the selected ids and
weights; other shapes use the binned form whose assignment arrays are sized from
the expert, row, and routing-slot counts. A plan that would overflow a bucket is
rejected at construction.

The `qwen4exp` production fast route also uses the selected-expert form for the
two-to-eight-row speculative-verify block. Its selected router (`MOE_ROUTE` route
`SELECTED`) runs one warp per row and writes row-major ids and weights without
the count memset, prefix scan, or scatter of the binned route. The multi-row
selected gate/up kernel keeps one output row per warp; the down kernel tiles
four output rows per warp and shares each activation span across them (a
two-row/one-row comparison is in the mixed-quantization benchmark record). The
grouped work-tile prefill route remains available through
`Qwen4ExpOptions.Tuning.MoE.DisableVerifySelected` for A/B measurement, and
`Qwen4ExpOptions.Tuning.MoE.VerifySelected` forces the selected route on the tier-1 path.

One-token decode takes the compile-time typed span decoder for Q4_K, Q5_K, and
Q6_K experts. It restates the per-value arithmetic of the generic
`packed_value` decoder, so the two routes are bitwise equal; the generic arm
stays reachable through `YUUKA_OP_FLAG_MOE_SELECTED_FP32` for A/B measurement
and is pinned by `hip_moe_mmq_correctness`. IQ codebooks keep their
codebook-specific span decoders.

Routed-expert prefill route for chunks of at least sixteen rows:

| Condition | Route |
| --- | --- |
| Q4_K/Q5_K/Q6_K/Q8_0 expert dtype, at least 128 rows, aligned K and output width, gfx1151 | F16 WMMA grouped |
| IQ1_M expert dtype, at least 128 rows, aligned K and output width, gfx1151 | F16 WMMA grouped |
| IQ codebook expert dtype other than IQ1_M, at least 512 rows, aligned K and output width, gfx1151 | F16 WMMA grouped |
| K-quant or IQ expert dtype except IQ1_M, aligned K and output width | int8 WMMA grouped |
| IQ expert dtype, aligned K and a wider output alignment | Q8_1 `dp4a` grouped |
| every other dtype and shape | FP32 grouped |

The int8 assignment tile is selected per row class from the measured table
recorded in the Qwen3.6 report; the `dp4a` route stays reachable through a
planner option for A/B measurement. The F16 route walks each compact bucket in
128-assignment tiles. It is the `qwen4exp` gfx1151 default: the K-quant/Q8_0
pair from 128 rows, IQ1_M from 128 rows because its FP32 grouped fallback is
2-7x slower, and the remaining IQ codebooks from 512 rows, where the GSQ sweep
measured the F16 pair faster on every gate/down pair (for example IQ2_XXS/IQ3_S
at 512 rows: 3.03 vs 4.50 ms; IQ3_S/IQ3_S: 3.34 vs 3.97 ms). At 128 and 256
rows the remaining IQ codebooks keep the int8 WMMA or Q8_1 `dp4a` route. Q6_K
expert matrices are decoded directly to F16; no load-time Q6_K-to-Q8_0 copy is
materialized. A layer whose gate/up is IQ4_XS can now take either the F16 route
when both sides qualify or the int8 route end to end; mixed-quantization
checkpoints choose the gate/up and down routes independently, use compact
intermediate activations only when both sides are int8 WMMA, and keep the FP32
grouped fallback for an unaligned side. IQ1_M uses the 56-byte block decoder on
the FP32 grouped tier-1 path and its span decoder in the F16 WMMA route. The
earlier shared-expert Q8_0 fused WMMA gate/up pair was measured slower than the
two MMQ projections at 2048->512 (0.286 ms fused WMMA against 0.134 ms split
pair at 512 rows), so that WMMA form stays rejected. ABI 41 instead adds a
fused Q8_0 **MMQ** gate/up pair that writes the SwiGLU product directly in the
tiled Q8 layout consumed by the shared down projection; the Q8_0 shared expert
takes it on the fast gfx1151 route (bit-identical to the split MMQ pair with
one shared Q8_1 staging tile), while the earlier fused WMMA pair stays on the
dtypes whose selected route is WMMA and now has an F16 output mode for wide
F16 shared down projections. Details and measurements are in the
[GSQ-RCO benchmark](benchmarks/qwen4_35b_a3b_gsq_rco_iq3_xxs.md).

The `qwen4exp` planner also exposes `Qwen4ExpOptions.Tuning.MoE.ExpertRoute` for
measurement: `Auto` keeps the measured dispatch, while `MMQ`, `Q8`, `F32`, and
`F16` force one route and fail plan construction when the dtype or shape does
not support it. `Qwen4ExpOptions.Tuning.MoE.DisablePrefillF16` keeps the int8 route where the
F16 route would otherwise be selected, so the two routes can be compared on
identical plan inputs. The F16 route needs both the gate/up and down matrices
to be dtypes it decodes, because the gate/up kernel writes the F16 SwiGLU tile
the down kernel consumes; the forced route accepts every instantiated IQ
codebook for A/B measurement even where Auto keeps an int8 route at short
chunks. Production sessions leave the option at `Auto`; the Qwen4 report owns
the A/B workflow.

The router projection is deliberately not on the quantized prefill dispatch
table: an `F32` router runs the measured FP32 tiled GEMM (wide from 256 rows,
legacy below it), because both tiles keep one ascending-K FP32 accumulator per
output and an FP16-staged tile can flip near-tie expert selections. Shorter
plans and tier 1 keep the row-blocked FP32 GEMV, and decode runs the router as
a per-row matvec.

### 5.6 Gated delta-net

The recurrence is

```text
S_r = gamma_r (I - beta_r k_r k_r^T) S_{r-1} + beta_r k_r v_r^T
o_r = q_r S_r        (then the gated RMSNorm of the head)
```

`beta_r` is the sigmoid-gated write strength and `gamma_r` the per-step decay
from the alpha projection. The state is stored row-major per head and shared by
the decode and prefill paths. Gated RMSNorm uses SiLU by default and accepts a
sigmoid output gate through the standalone, token, and chunk plan operators.

- **Decode** fuses the short convolution and the q/k L2 normalizations into one
  operator and the state update plus gated RMSNorm into a second, when the
  geometry is inside the compiled set. Other geometries keep the five separate
  operators.
- **Prefill** runs a preparation pass plus the chunk recurrence when the model
  runs on gfx1151 with the supported state width, at least two rows, and a
  preparation span that binds in an existing scratch buffer; gated RMSNorm then
  runs as a separate row kernel. Without that span the fallback chunk kernel
  computes the same recurrence, and other state sizes use the fused per-column
  kernel.
  On gfx1151, the prepared sigmoid path with a 128-wide state, a four-tap
  convolution and a 256-aligned input width uses a two-row tile from 2 through
  512 rows. Each thread reuses three raw inputs and four coefficients for its
  channel, and the launch passes the channel count, so the qwen3.6
  10,240-channel cell and the qwen4 8,192-channel cell share the kernel. The
  tile preserves the FP32 tap order and the same history update kernel,
  including short chunks.
- **Fused convolution.** A gated delta-net input projection can carry the
  four-tap depthwise convolution in its wide F16 dense epilogue instead of the
  separate convolution pass (ABI 31, `YUUKA_OP_FLAG_SSM_CONV`). The CTA stages
  each 32-token window of its 256-channel by 128-token row tile through the
  stage LDS after the K loop, so a wave's 32 channels over 32 tokens are
  CTA-local; tokens 3..31 of a window are convolved from that window and the
  first three (plus the chunk's last three) stay raw in the second output. The
  recurrent op's `YUUKA_OP_FLAG_SSM_CONV_APPLIED` form patches the first three
  convolutions of every 32-token tile from the raw rows and the previous chunk's
  carry state, then updates the state from the raw rows. Every route calls
  `ssm_conv4_value`, so the fused output is bit-identical to the standalone
  convolution and the 128-token tile is unchanged; the native
  `hip_ssm_conv_f16_exact` test compares the two arms over two chunks and
  full/partial row tiles. The fused route is selected on gfx1151 for the fast
  route's wide F16 shape table when the prepared 128-state, four-tap geometry
  holds; `Qwen4ExpOptions.Tuning.Prefill.DisableSSMConv` and the channel-tile/thread-layout
  measurement overrides keep the split route.
- **Fused row-split prefill.** On the fast gfx1151 qwen4exp route, `RECURRENT_CHUNK`
  route `YUUKA_ROUTE_GDN_ROWSPLIT` (ABI 47) runs the fused per-value-head
  recurrence. One 256-thread block owns one value head; its eight waves split
  the 128 value columns into sixteen columns per wave, and each lane holds two
  adjacent value columns and one of four contiguous 32-row key slices, so the
  shared `[key][value]` state layout is read with `float2` pairs and 64 state
  floats per lane. Four tokens per window are staged in LDS by waves 0..3
  (normalized q/k, stride-36 padded per key slice) and waves 4..7 (value, gate
  row, and decay/beta), with three windows of global loads prefetched in
  registers ahead of the recurrence. The q/k squares reproduce the prepared
  route's FMA-contracted warp tree and broadcast lane 0's partial per slice;
  the state walk keeps the prepared column, slice, and reduction order, and the
  gated RMSNorm epilogue runs per token in the other wave group after each
  window. The route uses 172 VGPR, 54 SGPR, 24,128 B static LDS, zero spills,
  and is bit-identical to the prepared route on full and partial windows, both
  gate modes, and the real model. It is selected for fast plans at the fast row
  floor; `Qwen4ExpOptions.Tuning.Prefill.DisableGDNRowSplit` / `YUUKA_QWEN4_NO_GDN_ROWSPLIT=1`
  keep route 0. Route 1 requires state=128, an 8-byte aligned state offset, and
  no chunk/prepared scratch slots; unknown routes and a non-128 state are
  rejected at plan-add time.
- The chunkwise WY (triangular-inverse) form of the same recurrence is
  implemented and validated, but it is not the selected path; it remains
  available as the buf12 scratch fallback and measures 14.90 ms at 2048 rows in
  the isolated sweep.
- The prepared prefill recurrence (route 0) keeps four row parts per column, a
  contiguous row block per part, and the state slice in registers; that split
  and the separate convolution and preparation kernels remain the route-0
  fallback and the A/B arm. Two or sixteen row parts, one part with the whole
  column in registers, two state columns per thread, wider row loads, and four
  partial folds all measure neutral or slower in that split. Folding the q/k
  convolution into the preparation pass removes a scratch write and read but
  leaves the following recurrence in a colder cache, which costs more than the
  pass it replaces; the value-segment convolution either costs four times its
  standalone form inside the serial row loop or, shared through LDS with one
  barrier per row, exactly the write and read it saves. The fused projection
  epilogue removes the raw qkv read and the convolved-row write without touching
  the recurrence; the decomposition's remaining scratch round trip is not
  recoverable inside the recurrence. A side-stream overlap of the gate
  projection with the convolution and recurrence needs a second plan stream and
  a norm split first. The numbers behind these decisions, and the deferred
  work, are in the Qwen4 model report.

### 5.7 Hyper-connections

Hyper-connection operators replicate one row across residual streams, normalize
each stream with its own RMSNorm weights, scale and apply SiLU in place, mix
streams after sigmoid gating, and inject sublayer output into the residual.
The FP32 layout is `[rows, streams, hidden]`. The plan accepts byte offsets
aligned to four bytes and captures the same operations for HIP Graph replay.
Replicate, norm, scale-SiLU, read-mix, and write-combine use 16-byte vector
loads and stores when their widths and vector operands are aligned. Other
layouts use the scalar kernels. Write-combine reads a scalar injection gate
per stream, so its injection buffer only requires four-byte alignment.
The vector RMSNorm maps four adjacent scalar lanes to one vector lane and
keeps the scalar accumulation and reduction order. For the four-stream,
2560-wide prefill shape from 128 rows, read-mix assigns one wave per stream
and blends the streams in order.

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

### 5.8 Routed and shared experts

The grouped MoE router can write compact assignment arrays. Three stream-ordered
passes count hits, compute exclusive bucket offsets, and scatter assignments.
The scatter pass gives one warp to each expert and scans the routing slots in
coalesced 32-slot ballots; each lane's popcount below its own lane gives its
rank, so that expert's assignments are emitted in ascending routing-slot order
while the work is spread across waves and the id array is read coalesced instead
of scanned by one thread per expert. `YUUKA_OP_FLAG_MOE_LEGACY_SCATTER` restores
the one-thread-per-expert ordered scan for A/B measurement. The F16 WMMA expert
route is not bit-invariant to row placement inside a tile (the same values can
differ in the last FP32 unit), so an atomic scatter order could change greedy
tokens between runs; the ordered scatter removes that source of variation and
the native route test pins the ascending order and replay equality. All grouped
expert variants can consume the resulting counts and offsets.
The shared-expert gate accepts F32 or BF16 weights and accumulates the gate
dot product in FP32. The weighted expert reduction can overwrite its destination
or accumulate into an existing residual.

The `qwen4exp` prefill plan uses compact binning and keeps 512-expert
assignment storage proportional to the row count times top-k. Compact IQ2_S,
IQ3_S, IQ3_XXS, IQ4_XS, IQ4_NL, and Q2_0 buckets with up to 512 experts can
map each assignment tile to its own workgroup. A work-tile descriptor gives
the workgroup its expert and assignment range. The flattened path without
descriptors scans the expert counts in LDS. Below 128 rows it uses
16-token tiles. Larger batches use 16-token tiles for buckets of up to
16 assignments and 32- or 64-token tiles for the larger buckets. Sparse
assignments and other formats retain their existing schedules. The sweep
is recorded in the
[Qwen3.8-Flash-Next benchmark](benchmarks/qwen3.8_flash_next_iq3_s.md#assignment-tile).
The compact int8 work-tile descriptors are the selected schedule;
`Qwen4ExpOptions.Tuning.MoE.DisableTiles` builds the legacy flat int8 schedule for A/B
measurement, and the qwen4 512-row attribution measured both at the same wall
time. The F16 expert schedule on the same switch is covered in the next
paragraph.

The F16 WMMA expert route has its own padded schedule reached with
`YUUKA_OP_FLAG_MOE_F16_TILES`. `MOE_ROUTE` then pads every non-empty expert
bucket to a multiple of 16 assignment rows (padding entries are -1 with zero
weight) and writes a compact list of occupied `(expert, token-tile)`
descriptors into `buf[9]`: a 16-byte header holding the count followed by
`yuuka_moe_work_tile` entries whose `first` is a multiple of 128 and whose
`take` counts the padded rows of that 128-row tile. The layout holds at most
`experts + rows*used/128` descriptors, and `MoEPaddedRows` bounds the assignment
buffers at `rows*used + 15*min(experts, rows*used)` entries.
`MOE_GATE_UP_F16` and `MOE_DOWN_F16` consume the padded buckets and the
descriptor buffer in `buf[7]`, launching one workgroup per `(expert, token
tile, output-channel tile)` with the channel tile as the fast grid dimension so
the channel blocks of one token tile share its gathered activation tile through
L2; no workgroup loops over the expert's tiles and padding rows are masked
through their -1 entries. The per-row decode arithmetic and ascending-K WMMA
chain are unchanged, so the tiled route is bit-identical to the unpadded route
on every dtype and bucket shape covered by `hip_moe_f16_tile_invariance`.
`Qwen4ExpOptions.Tuning.MoE.DisableTiles` (and `YUUKA_QWEN4_NO_MOE_TILES=1` in the attribution
benchmark) restores the legacy scatter and the unpadded F16 loop for A/B
measurement; `Qwen4ExpOptions.Tuning.MoE.F16ReferenceRoute` keeps the LDS weight-block reference oracle.
On the tiled route the 512-thread wide output tile is the measured default:
`YUUKA_OP_FLAG_MOE_F16_WIDE` (ABI 43) assigns 16 waves to one expert token
tile, covering 128 gate plus 128 up channels or 256 down channels per CTA. It
halves the workgroup count and activation gathers of the 256-thread tile while
keeping the per-wave 8x8 accumulator fragments and K order, so its outputs are
bit-identical. The activation gather precomputes row offsets and swizzled LDS
slots once per token tile, prefetches the next K64 activation stage into
registers one stage ahead, and stores it at the next stage boundary. On the fast
IQ codebooks the packed weight metadata is likewise loaded one K64 stage ahead
and the per-256-value block scale is hoisted; IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S,
and IQ3_XXS stage their grid and sign-mask tables in LDS (at most 10 KiB) and
decode sixteen values at a time with the int8 route's word-wise byte negation
before widening the signed bytes to F32, multiplying by the block scale, and
packing F16 once. This matches the reference per-value decode bit for bit
because IEEE negation commutes with multiplication; IQ1_M, IQ4, Q2_0, and the
K-quants keep the existing decoders. `Qwen4ExpOptions.Tuning.MoE.DisableF16Wide` and
`YUUKA_QWEN4_NO_MOE_F16_WIDE=1` select the 256-thread narrow tiled arm for A/B.
The wide path was measured with `rocprofv3` counters: its remaining time is
dominated by memory-unit occupancy (about 58-62% `MemUnitBusy`, 64-69% L2 hit
in the isolated sweep), so the down-projection output writes and activation
reads, not decode instructions, bound that bucket.
On 16- and 32-assignment tiles, the `qwen4exp` int8 WMMA gate/up operation
stages the input once and quantizes the SwiGLU product directly to Q8_1
for the down projection. Descriptor launches use 128-value K steps, and
the other fused launches use 64. On gfx1151, IQ2_S, IQ3_XXS and IQ3_S
small-bucket descriptors with compact activations can split the work for
64 output channels between four gate waves and four up waves. This
requires a complete 128-value K step and a complete channel tile. Each
projection accumulates in FP32 and the two share the activation tile.
Packed IQ and Q2_0
operands can use native gfx1151 int8 WMMA for down projections. The
descriptor-based IQ4_NL down path with FP32 output decodes the unchanged
codebook with lane-local byte permutations and retains the existing LDS
operand staging. Dense IQ4, IQ4_XS and the other MoE paths keep their
existing decoders. The lane-permutation LUT decode is always selected for
these IQ4_NL down tiles on gfx1151.
Wider planner-selected assignment tiles use split gate/up projections and a
standalone quantization pass. Aligned multi-row expert reduction and
shared-expert output use `float4` accesses. The gate/up opcode uses
mode 0 for two FP32 outputs and mode 1 for the Q8_1 digits and scale pairs.
The multi-row BF16 router uses a single AUTO GEMM with FP32 activations and
ascending-K FP32 accumulation. Its aligned 64-by-64 tile vector-loads packed
weights and activations. Other shapes and offsets use bounds-checked loads.
Chunks up to 16 rows keep full-precision dense and grouped-expert activations
for all-row verification.

`moe_gate_up_pair_f16` and `moe_down_f16` are the F16 WMMA prefill route for
Q4_K/Q5_K/Q6_K/Q8_0 and IQ codebook experts. A 256-thread CTA owns one expert
and either 64 gate plus 64 up channels (gate/up) or 128 hidden channels (down),
and on the tiled route consumes the 16-row-padded bucket descriptor in one
128-assignment tile; the unpadded A/B arm walks the whole bucket in
128-assignment tiles. The 16-row subtiles past the live bucket rows are skipped
and padding rows marked -1 are masked by the descriptor path. Each wave packs
eight gate and eight up channels
into one 16-row B fragment, so one 16x16x16 F16 WMMA multiplies both
projections; the gate and up lanes of a channel exchange their eight F32
accumulators and evaluate `silu(gate) * up`, which is rounded to F16 once and
written in compact assignment order. The down kernel consumes those F16 rows
and writes FP32 in `(row, slot)` order for the existing reduce-add. Weights are
decoded to F16 with one FP32 scale/min application per 32-value group (Q6_K and
Q8_0 per 16 or 32 values) and the two half-waves exchange their decoded words
with `shfl_xor(16)`. The route is `MOE_GATE_UP`/`MOE_DOWN` with
`YUUKA_ROUTE_MOE_F16`, and the plan requires the compact `MOE_ROUTE` offsets.

#### Phase 7 route: packed codes in registers, single-buffered activations

The measured default keeps each wave's sixteen output rows' **packed** codes in
registers and stages only the activation tile in LDS. Per K32 block a lane loads
the sixteen packed bytes of one row, decodes one K16 half, and exchanges eight
dwords with its partner lane, so every weight is decoded exactly once per wave
and the eight-dword exchange is the only cross-lane traffic of the weight path.
The stage is 64 K (two K32 blocks, four K16 slices) and the activation tile is a
single-buffered 128-row by 64-K LDS span with two barriers per stage, which
keeps the LDS footprint at 18,688 B (gate/up) and 24,832 B (down) against the
37,120-47,360 B of the LDS weight-block form. The figures are the
compiler-reported resources from `scripts/kernel_resources.sh`.

The operand contract this route depends on was measured on gfx1151, not assumed:

- the A operand of row `r` is read from **one** lane only - lane `r` for even
  `r` and lane `r + 16` for odd `r` - with element `k` at operand index `k` for
  even rows and `(k + 8) % 16` for odd ones;
- the B operand of row `n` is read from lane `n` for even `k` and from lane
  `16 + n` for odd `k`, so each lane supplies exactly eight of its row's
  sixteen values and the upper half-wave's operand is the same eight dwords
  rotated by four;
- the two operand roles are **not** interchangeable: the same product with the
  weights as the A operand instead of the B operand differs in the last FP32
  unit on 94 of 256 outputs, so the route keeps activations as A and weights as
  B and cannot adopt a weights-as-A tile.

The route is bit-identical to the previous LDS weight-block form on every bucket
shape the native tile-invariance test covers, because it keeps the same
per-value decode arithmetic, the same ascending-K chain of K16 WMMAs, and the
same epilogue. The compact router emits assignments in ascending routing-slot
order so row placement inside a tile is fixed across runs and repeated prefill
calls produce the same logits. Three flags expose the alternatives:

- `YUUKA_OP_FLAG_MOE_F16_REFERENCE` runs the LDS weight-block reference route.
  It is the bit-exactness oracle of `hip_moe_f16_tile_invariance` and the A/B arm
  of the Phase 7 measurement; no production session sets it.
- `YUUKA_OP_FLAG_MOE_OUT_F16` writes the down rows as F16, which is the
  round-to-nearest image of the FP32 rows. It feeds the fused reduce; on the
  gfx1151 fast route the vectorized half-read reduce is the measured default
  (`Qwen4ExpOptions.Tuning.MoE.DisableMoEOutF16` / `YUUKA_QWEN4_NO_MOE_OUT_F16=1` keep FP32
  rows for A/B), moving the 2048-row median down 72.16 -> 65.01 ms, reduce
  64.22 -> 52.36 ms, and wall -18.04 ms (median pairwise) while the fast-route top-10, greedy,
  and PPL gates pass and the cosine range stays recorded as 0.988-0.997.
- `YUUKA_OP_FLAG_MOE_F16_TILES` selects the 16-row-padded bucket and occupied
  work-tile schedule described in section 5.8. It is the production gfx1151
  schedule; the reference route and the tiles flag are exclusive.

All flags are validated in `yuuka_hip.h` and rejected by the native plan
validator when an unsupported bit is set or when the reference and tiled routes
are combined.

### 5.9 Per-layer embedding and sparse attention

The PLE operators unpack staged rows to FP32 (`PLE_DEQUANT` accepts `IQ4_NL`,
`Q8_0`, `BF16`, `F16`, or `F32`), gate the shared values per stream
with the signed square root of the scaled query/key dot product, and add the
gated values and dilated depthwise convolution to the residual. The convolution
weights accept `F32`, `F16`, or `BF16`. The convolution
history is time-major and retained across chunks. Multi-row execution updates
history after all rows have read it.

QSA indexes completed groups of tokens in a compressed pool that shares the
main KV block table. Each completed key is the mean of the raw keys followed
by RMSNorm and RoPE at the first position of the block. The selector scores
visible blocks in scratch strips and emits ascending block IDs, breaking equal
scores by lowest block ID. Attention consumes those selected blocks and the
open tail, uses online softmax, and applies the sigmoid output gate. The indexer
pool accepts FP32 or FP16 values, while the main KV pool also accepts Q8_0.
Aligned multi-row F16 selection at four 128-wide indexer heads stages
compressed keys in LDS and keeps each head's FP32 dot order; two or more rows
in a strip already share the staged key tile (covering the depth-2 and depth-3
verify row blocks as well as larger chunks). On gfx1151, four-token compression
groups and strips of at least 32 rows use each wave's 32 lanes for 32 keys. The wave reuses those keys across four
query rows and masks each row at its own causal boundary. Parallel
radix histograms select the same score cutoff and ascending block IDs.
On gfx1151 this F16 shape can use strips of up to 128 query rows when the
session can exceed the completed-key budget. The model reserves at most 8 MiB
beyond the ordinary 16-row score scratch. For each layer, the plan chooses the
largest fitting limit of 128, 64, or 16 rows using the session's page table
span and compression ratio. Other cases keep the 16-row limit. Score
arithmetic, causal key ranges, and tie order are independent of strip size.

Multi-row QSA can use the gated paged WMMA prefill kernel when the last
query sees at most the selection budget of complete blocks. The dispatch
uses the WMMA KV alignment and size requirements. With a
4-token group and a 512-block budget, 2051 visible tokens are still dense.
A chunk reaching 2052 visible tokens runs sparse QSA throughout. The sparse
path serves the truncated selection for both head groups the checkpoints use:
the 256-wide 12:1 shape, where three four-head workgroups map to each KV head,
and the 16:2 8:1 shape, where two do. One block covers every query head of one
KV head for a single row, and the probability tile is 16 head rows wide, so the
rows past the group stay zero. With four-token groups, width 256, and at least
64 rows, the aligned F16, F32, and Q8_0 sparse paths process 16 keys at a time
across the whole group; the packed F16 8:1 tile below additionally serves the
two-to-sixteen-row verify block on the fast route once the visible window is
past the selection budget, with the same opt-out. gfx1151 uses native FP16 WMMA
with FP32 accumulators and paired-key V staging in LDS. Its F16 path loads packed
K from the resolved physical KV rows. Each wave converts its four FP32
query fragments to FP16 once and keeps them in registers across key tiles.
Masked key and query lanes supply zero operands. The F32 and Q8_0 paths
on gfx1151 stage XOR-swizzled queries and keys in LDS. Other supported
targets use the staged rocWMMA path.

On gfx1151 the fast 8:1 F16 QSA route (ABI 46, `QSA_ATTENTION` route 0) uses
software-pipelined packed tiles. A 256-thread block owns a 32-row panel pair
and a 16-key tile: dense windows map each panel to 16 query rows of one query
head and cover two heads of the KV group per block, while sparse windows map
each panel to two query rows by eight query heads for one KV head. The sparse
key sweep runs over the union of the four selections, built once per block from
the ascending block lists with a block-wide bitmap, an integer scan, and compact
emission in LDS; each entry carries the block index and a four-bit membership
mask, and the partial block of every row is appended after the selected blocks.
The bitmap and scan reuse the K/V stage LDS before the first tile is staged, and
the union list is read directly by the tile predicates instead of being copied
into per-thread descriptors. A row's membership bit and its causal bound are
applied inside the online softmax, so a key the row did not select contributes
a zero probability and every row's key order stays ascending.

All eight waves compute one 64-value K quarter of the QK product each; the
softmax sums the four partial score planes in order, then runs a sixteen-lane
maximum and sixteen-lane probability sum per query/head row, writing the
probabilities, per-row rescale, and running sums to LDS. All eight waves then
compute two 16-wide PV output strips for both panels. K is staged XOR-swizzled
in LDS and V is staged transposed in paired-key words. The next tile's K and V
are loaded into registers one tile ahead, with the paged-row division performed
by lane 0 and broadcast across the wave. Phase A overlaps the next tile's S
product with the current tile's PV; phase B overlaps the next tile's softmax
with staging V(next) and K(next+1), then prefetches K(next+2) and V(next+1).
The barriers wait only for LDS traffic (`s_waitcnt lgkmcnt(0)` plus
`s_barrier`), so they do not drain the outstanding global prefetch. The dense
tile uses 182 VGPRs, 26,368 B of static LDS, zero spills, and 3 blocks/CU; the
sparse tile uses 187 VGPRs, 34,612 B of static LDS, zero spills, and 3
blocks/CU. `__launch_bounds__(256, 2)` annotates both.

When a window crosses the selection budget, route 0 splits it at the token
budget boundary (`budget * ratio`): the pre-budget rows run through the dense
pipeline tile and the remaining rows run through the sparse packed tile when
both sides have at least 64 rows. The split is bit-identical to the separate
dense and sparse launches and keeps each row's rounding independent of the
chunk boundaries; route 2 (`YUUKA_ROUTE_QSA_PIPE_UNSPLIT`,
`Qwen4ExpOptions.Tuning.Attention.DisableDenseSplit`, `YUUKA_QWEN4_NO_QSA_DENSE_SPLIT=1`)
keeps the P5.3 whole-window choice for A/B. The pre-P5.3 route (ABI 46
route `YUUKA_ROUTE_QSA_LEGACY`,
`Qwen4ExpOptions.Tuning.Attention.DisablePipeline`, `YUUKA_QWEN4_NO_QSA_PIPELINE=1`) keeps the
dense 16-query by four-head rocWMMA tile and the four-query sparse packed tile.
The sparse legacy tile packs four consecutive query rows into one workgroup with
four waves covering each panel's 64-value QK quarter and 64-wide PV strip; its
four-partial softmax keeps the single-row tile's arithmetic, uses 198 VGPRs and
30,152 B of LDS, and stays the legacy A/B arm. The dense legacy tile keeps the
16-query by four-head rocWMMA kernel (251 VGPRs, 51,200 B dynamic LDS). The
single-row tile remains the fallback for every shape outside the packed contract
and the A/B arm (`Qwen4ExpOptions.Tuning.Attention.DisablePacked`, `-qsa-single-row`). On a dense
window the legacy packed and single-row outputs agree bit for bit at one query
row and within 8e-9 at 64/65 rows; the P5.3 dense pipeline matches the legacy
dense route within 1.8e-8 and the host reference within 6.9e-6 over full and
partial query tiles at positions 0, 1920, and 1985. On the sparse union the
pipeline matches the legacy packed tile within 1.1e-8 and the host reference
within 4.0e-6 for rows 2, 3, 4, 5, and 64; the native selector test covers two-
and three-row tiled selection as bit-identical to the scalar scorer. The
two-row packed attention tile measured earlier was slower and stays recorded as
rejected, and a wider than four-query packed attention tile is not implemented:
the legacy four-query kernel already uses 198 VGPRs and 30,152 B of LDS, so
doubling the query panels would exceed the register budget. The P5.3 pipeline
replaces the legacy packed route on the fast tier and only runs when the caller
sets the fast flag and the 8:1 F16 256-wide ratio-four shape, 16-byte-aligned Q
and KV pools, and (for dense) at least 64 rows, or (for sparse) a budget of at
most 512 blocks and a union block count below 2^28. Tier-1 and the exactness
routes keep the legacy arithmetic.
A chunk whose last row is the first to evict keeps the scalar route, and so
does any shape outside those two groups. The scalar QSA kernel tiles keys but
not query rows, so every row re-reads its selected window: before the
sixteen-key tile, Qwen4 at a 4096-token prompt measured 234.6 ms per chunk on
it against 31.0 ms on the 8:1 sparse path. The scalar route now stages sixteen
keys per shared-memory round; the per-key online-softmax update order does not
depend on the tile width.

The PLE gate and QSA indexer scores preserve ordered FP32 dot products.
Cancellation can change the sign of the PLE clamp or move a block across the
QSA selection cutoff.

All PLE operations support graph replay. QSA replay is limited to one row and
reads the device position from the graph parameters. Single-row QSA attention
can also merge sixteen split-key softmax partials. The aligned F16 scalar
path reads packed groups of four values while retaining its scalar dot and
softmax arithmetic. The graph-only `DYNAMIC_ADVANCE` operation increments the
device position slot inside a captured graph and leaves the token slot
unchanged, allowing the qwen4exp MTP draft step graph to replay a draft chain
without host position updates.

For last-logit prefill, the final QSA layer writes main KV and compressed
indexer keys for the whole chunk. A non-final chunk ends there. A final
chunk evaluates only the last query, applies its selected-expert decode
path and output HC, and projects its logit row. The all-logits plan evaluates
every row.

### 5.10 Selected gfx1151 route resources and numerics

The figures below are `hipFuncGetAttributes` / `-Rpass-analysis=kernel-resource-usage`
values for the selected gfx1151 routes (`-O3`, HIP 7.16.26385). Dynamic LDS is
the launcher's shared-memory request; static LDS is the kernel's own
declaration. The per-shape cells and the achieved rate of each route are in
[docs/benchmarks/qwen4_35b_a3b.md](benchmarks/qwen4_35b_a3b.md).

| Route | Dtypes / shapes | ABI | VGPR | LDS | Numerics |
| --- | --- | --- | ---: | ---: | --- |
| Routed expert gate/up, register codes | Q4_K/Q5_K (Q6_K/Q8_0 variants) | `MOE_GATE_UP` route `MOE_F16` (+ `MOE_F16_REFERENCE`, `MOE_F16_TILES`, `MOE_F16_WIDE`) | 183-192 | 18,688 narrow / 20,736-30,976 wide static | Bit-identical to the LDS reference route; wide 512-thread tile has 8 waves/SIMD and 0-12 VGPR spills |
| Routed expert down, register codes | Q4_K/Q5_K (Q6_K/Q8_0 variants) | `MOE_DOWN` route `MOE_F16` (+ `MOE_F16_REFERENCE`, `MOE_F16_TILES`, `MOE_F16_WIDE`, `MOE_OUT_F16`) | 182-192 | 24,832 narrow / 24,832-43,264 wide static | Bit-identical to the LDS reference route; wide 512-thread tile has 8 waves/SIMD and 0-16 VGPR spills |
| Wide F16 dense, 256ch x 128tok, 512 threads | Q8_0/BF16/F16/Q4_K/Q5_K/Q6_K/IQ4_XS | `GEMM` path `F16_128` (+ `F16_ACT`, route `YUUKA_ROUTE_GEMM_F16_LEGACY`) | 184-191 prefetched (F16 239) / 158-179 legacy | 49,152 static | Bit-identical across tile widths, launch routes, and to the in-tile F16 conversion; prefetched K-quant/Q8/BF16/IQ4 forms stay at 8 waves/SIMD and the F16 form drops to 6 |
| Fused SSM convolution epilogue | Q8_0/BF16/F16/Q4_K/Q5_K/Q6_K/IQ4_XS, N%256 == 0 | `GEMM` path `F16_128` + `SSM_CONV` | 186-190 prefetched (F16 241) / 158-179 legacy | 49,152 static | Bit-identical to the split projection plus standalone convolution; prefetched K-quant/Q8/BF16/IQ4 forms stay at 8 waves/SIMD and the F16 form drops to 5 |
| Fused attention projection epilogues | Q8_0/BF16/F16/Q4_K/Q5_K/Q6_K/IQ4_XS, N%256 == 0 | `GEMM` path `F16_128` + `F16_ACT` + `ATTN_NORM_ROPE` / `ATTN_KV_STORE` | 243-248 query/key, 187-192 value | 49,152 static | Bit-identical to the split norm/RoPE/KV sequence; the query/key epilogue runs at 5 waves/SIMD and the value epilogue at 8 |
| GDN fused row-split recurrence | FP32, 128-wide state, sigmoid/SiLU gate | `RECURRENT_CHUNK` route `YUUKA_ROUTE_GDN_ROWSPLIT` | 172 (54 SGPR) | 24,128 static | Bit-identical to the prepared route on output, convolution scratch, and carried states at rows 1/2/3/4/5/7/13/37/128, 32/48 heads, both gates, and repeated prefill; 0 spills |
| Shared-expert side-stream overlap | Q8_0 shared expert, fast route 128+ rows | ABI 49 plan side range | existing kernels | existing kernels | Bit-identical to the serial plan order; quantize stays on the main stream, side range covers gate/up plus down, join before reduce; 39 ranges per 128/512/2048-row plan |
| SSM convolution boundary pass | FP32, four taps | `RECURRENT_CHUNK` + `SSM_CONV_APPLIED` | 66 | 0 | Same `ssm_conv4_value` order as every convolution route |
| HC up/read-mix Q8 | Q8_0/Q4_K/Q5_K/Q6_K, rank 256, hidden 2048 | `HC_UP_READ_MIX_Q8` (+ `YUUKA_ROUTE_HC_MIX_LEGACY`, `YUUKA_HC_MIX_INPUT_SCALED_SILU`) | 179-191 staged (Q8_0 181-184) / 178-192 legacy with 1-8 spills on some modes | 32,768 static | Bit-identical across routes, F16/FP32 and scaled-SiLU inputs, and partial row tiles; both routes run at 8 waves/SIMD; staged uses zero spills |
| Packed QSA pipeline, 8:1 | F16 KV, 256-wide heads | `QSA_ATTENTION` route 0 (+ `QSA_SINGLE_ROW`) | 182 dense / 187 sparse | 26,368 dense / 34,612 sparse static | Dense within 6.9e-6 of host and 1.8e-8 of legacy at 64/79/128 rows and positions 0/1920/1985; sparse within 4.0e-6 of host and 1.0e-8 of legacy at 2/3/4/5/64 rows; pre-budget dense split bit-identical to separate launches at 64/64 and 128/64 rows |
| Legacy packed four-query QSA tile, 8:1 | F16 KV, 256-wide heads | `QSA_ATTENTION` route `YUUKA_ROUTE_QSA_LEGACY` (+ `QSA_SINGLE_ROW`) | 198 sparse / 251 dense | 30,152 sparse static / 51,200 dense dynamic | 0 at one row, 7.45e-9 at 64/65; 2.93e-6 sparse vs host; legacy A/B arm |
| Fused MoE reduce + HC combine | FP32 or F16 expert rows, four streams | `MOE_REDUCE_HC_COMBINE_Q8` (F16 path vectorized half-read) | 42-59 (F16 46-59) | 5,264 static + 32,768 dynamic | Bit-identical to reduce + write-combine + norm/quant; F16 expert rows are the RNE image of FP32 rows and the fast-route fused default |
| Paired narrow beta/alpha | Q8_0/BF16/F16/F32/Q4_K/Q5_K/Q6_K/IQ4_XS, N%16==0 | `PREFILL_Q8_0_PAIR` route `YUUKA_ROUTE_PREFILL_PAIR_WIDE` | 102-138 route 1 (Q8_0 127; Q6_K 192 with 40 B scratch) | 0 | Bit-identical to route 0 and the single-matrix WMMA reference; route 1 shares one activation operand across four WMMA accumulators and packs generic spans directly into the operand layout |
| Cached F16 activation cast | FP32 -> F16, 16-byte spans | `CAST_F16` | 14 (vector) / 7 (scalar) | 0 | Bit-identical to the GEMM's in-tile conversion |

All selected routes have zero scratch except the two register-expert kernels,
whose Q5_K forms use 44 B (gate/up) and 60 B (down) and whose Q4_K forms use
none; the legacy HC up/read-mix forms report up to 28 B scratch with 1-8 VGPR
spills on Q8_0/Q6_K/Q4_K scalar/FP32 modes, while the staged production forms
have zero spills.

The SSM convolution's 186-190 prefetched VGPRs are the production wide tile's
own count: the 32-token staging window and the convolution reuse the stage LDS
and add little above the register-prefetched accumulator set, while the legacy
form spans 158-179 VGPR. The boundary pass has no LDS because it reads the raw
rows and the channel-major carry state directly.

## 6. Fusion

Fused operators reduce launch count or intermediate traffic where the measured
dispatch benefits.

| Stage | Fused form |
| --- | --- |
| Decode projection | Matvec plus residual add |
| Decode pair | Two matvecs over one activation row, either two outputs or the SwiGLU product; the narrow recurrent pair uses the same form and is fast-route gated in qwen4exp; the rows 2..16 verify block takes the multi-row pair (packed-span for 2..5 rows, streaming-tile pair for 6..16) for shared-expert SwiGLU and beta/alpha |
| Prefill FFN | gate + up + SwiGLU in one kernel, including the short-chunk form |
| Prefill FFN, MMQ | SwiGLU plus Q8_1 quantization of the product; the qwen4exp shared Q8_0 pair writes the tiled Q8 activation directly and the wide F16 case writes F16 directly |
| Qwen4 routed experts, MMQ | Grouped gate/up, SwiGLU, and Q8_1 output for eligible 16- and 32-assignment tiles |
| Qwen4 routed experts, F16 | Grouped gate/up pair and the F16 SwiGLU product for the F16 down kernel |
| Qwen4 hyper-connections | Residual update plus norm, BF16 conversion, and the next sublayer's four-channel injection; BF16 up projection plus read-mix; Q8_0/Q4_K/Q5_K/Q6_K norm/inject/Q8_1 quantize and up projection plus read-mix on the fast prefill; the Q8_0 W8A8 route writes tiled Q8, fuses scaled-SiLU into the F16 down epilogue, and feeds F16 low-rank rows to the up/read-mix |
| Q8_0 W8A8 prefill | Tiled Q8 producers feed the blocked int8 WMMA GEMM, its short-tail kernel, and the optional fused HC scaled-SiLU F16 output; the legacy direct tiled tile stays behind the A/B flag |
| Prefill pair | Two equal-shaped narrow projections over one activation tile; Q8_0, BF16, F16, Q4_K, Q5_K, Q6_K, IQ4_XS |
| Prefill Q8_1 reuse | One activation quantization per projection group; the shared-expert pair reuses the routed experts' tile |
| Prefill norms and RoPE | Row/head batching of RMSNorm, head RMSNorm, and RoPE over a chunk |
| Prefill KV | Batched KV writes for a chunk |
| Prefill attention | Online softmax, value reduction, and the attention gate |
| Gated delta-net | Convolution state, q/k L2 norm, chunk recurrence, and gated RMSNorm |
| MoE | Expert routing, expert FFN, and the weighted reduce-add; sigmoid-gated shared expert add |

Each fusion must be evaluated on launch count, register and occupancy cost,
shared memory, traffic, and end-to-end latency, never on isolated kernel time
alone. The unfused and alternative routes stay reachable through opt-in planner
options so the comparison is reproducible.

## 7. Numerical requirements

| Stage | Comparison |
| --- | --- |
| Matvec | Host dot product over dequantized weights |
| Prefill GEMM | Float reference built from the exact packed weights; a tighter bound when the reference itself is FP16 |
| Prefill F16 dense GEMM | Host reference built from the exact packed weights with F16 operands; relative RMS at most 6e-6 on the measured cells |
| Prefill attention | FP32 reference; a looser bound for an `F16` pool |
| Chunked prefill | Identical top-1 token and logits inside a documented bound against the unchunked CPU reference |
| MoE experts | Exact-arithmetic comparison on identical Q8_1 inputs; the int8 pipeline against a host computation over the dequantized weights |
| Routed-expert F16 WMMA | Independent host decode and F16 reference; relative RMS at most 3e-4 at 1-512 rows |
| Dequantization and gated delta-net | Independent host implementation of the documented order of operations |

The exact tolerance of each stage is documented and enforced by the test that
covers it; recorded end-to-end deltas are in the model reports.

Rules that apply to every stage:

- Use stable softmax (max subtraction) and stable normalization.
- Apply quantization scales and minimums before the final rounding; do not double
  round between unpack and accumulate.
- Do not enable fast-math or unsafe FP contraction unless a numerical test shows
  the stage stays inside its gate.
- Handle non-aligned dimensions, zero-length edge cases, and extreme values, and
  check reduction accumulators for NaN/Inf and overflow.
- Compare against the CPU reference and, for critical operators, one independent
  implementation as well.
- Do not tune a kernel against a single prompt or a single shape. Changing a
  documented tolerance requires evidence and review.

## 8. Limitations and open questions

- No fused mixed prefill/decode batch: each step belongs to one request plan, and
  continuous batching interleaves per-request plans at the scheduler level.
- Block-table entries are immutable for a request; all blocks are allocated at
  admission, so replay and kernels never observe a changing table.
- No device sampler: the decode step downloads the FP32 logits row and the Go
  generation loop samples it.
- `Q8_0` KV reduces cache memory at a measured cost recorded in the Qwen3.5
  report.
- Speculative decoding is exact for greedy sampling only, and reuses the chunked
  prefill graph with a multi-row output tail.
- Prefill does not fuse query/key/value projections or RMSNorm into a projection
  kernel.
- The fast prefill route does not meet the 0.999 logit-cosine criterion on the
  Qwen4 checkpoint; the measured cells are 0.990-0.997. The top-10, greedy, and
  teacher-forced PPL gates pass, so the route stays the default under the
  diverse-criteria precedent. The Qwen4 report owns the per-cell record.
- The load-time re-encode path is opt-in (`Qwen4ExpOptions.ReencodePrefillQ8`) and
  targets packed non-Q8_0 dense prefill and routed-expert matrices with a HIP
  execution route; it does not make an otherwise unsupported decode dtype
  loadable, and Q6_K and the IQ codebooks already decode directly such that the
  default route needs no copy. The copy is built on the host at model open, so
  the option trades load time and resident bytes (`PrefillReencodeBytes`) for a
  Q8_0 prefill route on a future codebook without a bespoke prefill kernel.
- The IQ1_M FP32 grouped layer was not changed in isolation: the measured
  F16 WMMA expert route replaces it on the fast prefill path (gate/up and down
  together), while the FP32 grouped kernel remains the tier-1/forced-fallback
  path chosen for the exact contract. The typed grouped-WS IQ1_M form measures
  the same as the grouped codebook form because both use the same span decoder.
- Device-specific tiles exist only on gfx1151 builds; other targets keep the
  generic tiles.
- Dense int8 MMQ accepts Q4_K, Q5_K, Q6_K, IQ4_NL, and IQ4_XS. IQ4_NL uses
  32-value blocks and IQ4_XS 256-value blocks, both with one scale; K must be
  divisible by 128 for IQ4_NL and by 256 for IQ4_XS. The direct gfx1151 layout
  starts at 64 rows for the measured shapes.
- Attention head widths above 256, and the ungated query layout, are outside the
  supported set.

## 9. Acceptance criteria

A kernel is not complete until:

- [ ] It matches the CPU reference on representative shapes and buffer-boundary
      cases, including randomized and non-aligned shapes.
- [ ] Its numerical tolerance is documented in section 7 and enforced by a test.
- [ ] Its shape classes are covered by a benchmark or profile in the benchmark
      records.
- [ ] Its resource figures (VGPR, LDS, scratch, occupancy) are recorded for the
      selected device.
- [ ] The planner selects it, and each quantized family has a measured fallback.
- [ ] It is integrated into an end-to-end model run.
- [ ] It does not regress a previously accepted shape class.


### Plan cache identity and prefill workspace resize atomicity

`Qwen4Session` caches production prefill plans in one
`map[prefillPlanKey]*hip.Plan` where `prefillPlanKey` is `{Mode, Slot, Rows, MTP}`:
output mode (`prefillLastLogit`, `prefillAllLogits`, `prefillTailLogit`,
`prefillLastLogitFullFFN`), staging slot (slot 0 vs slot 1 bind different
token/PLE buffers), exact row count, and whether the plan is the MTP draft
prefill graph. `prefillPlan` and `mtpPrefillPlan` reconcile `model.prefillGen`
(synchronizing cached plans via `syncPrefillPlans`) before consulting the cache,
so no path can fetch a plan built against a previous workspace or route option.
`prefillPlanKey` entries never depend on an ambient build-mode field: helpers
that choose routes by output mode or diagnostic dump/count switches receive an
explicit `*qwen4PlanBuildContext` (`Mode`, `Slot`, `Rows`, `Diag`) parameter
threaded from the builder, replacing the former temporary `model.planMode`
field (now removed).

Diagnostic/measurement builds (`model.moeDiag != nil` with dump-layer or routing
counts destinations) are cached in a separate session `diagPlans` map keyed by
`diagPlanKey` (including dump layer/flag and counts buffer identity), never in
production `prefillPlans`. `model.prefillGen` advances only when shared prefill
workspace or model route options actually change (successful `SetPrefillChunk`,
or `SetPackedHCDown`/`SetMoEVerifySelected` value changes; `SetMTPAdaptiveDepth`
does not touch prefill plans and does not bump it).

Prefill workspace resize is atomic on both HIP model families: `qwen35`
`Model.configurePrefill` and `qwen4exp` `SetPrefillChunk` allocate the complete
new workspace into local temporaries first (a failed allocation closes only
those temporaries and leaves old buffers, `prefillRows`, `prefillGen`, `usage`,
and session plan caches untouched and executable), synchronize the model stream
before releasing old buffers, then swap the new workspace/usage and bump
`prefillGen` once before closing old buffers. Old-buffer close failures after a
committed swap are joined into the returned error. Benchmark-only route setters
(`SetPackedHCDown`, `SetMoEVerifySelected`, `SetMTPAdaptiveDepth`) reject calls
made while more than one session is active on the model (`m.active > 1`) so
concurrent multi-session serving never races model-global route switches.


Current ABI version is **57** (`YUUKA_HIP_ABI_VERSION`): the authoritative
current opcode/route/validation table is in `architecture.md` §6.1 and
`ops.def`, and historical per-ABI notes are archived in `abi-changelog.md`.

The `GEMM` plan op names its implementation. `u[1]` may not be
`YUUKA_GEMM_PATH_AUTO`, which `yuuka_plan_add` rejects; the planner resolves the
path before the op is appended (`SelectGemmPath` in `engine/gpu/route`):
`YUUKA_GEMM_PATH_F32` for F32 weights, `YUUKA_GEMM_PATH_BF16` for BF16
weights, and `YUUKA_GEMM_PATH_WMMA` for every other dtype. The dispatch
executes the named implementation and no longer resolves a dtype default, and
the legacy FP32 router flag requires the F32 path because that is the only
implementation that reads it.

The F32 path's `u[2]` names the kernel form, and 0 is rejected: the scalar
kernel, the 64x64 router tile with the row-major or column-major grid, or the
wide 104x256 tile. The planner resolves it through `SelectF32RouterSchedule` in
`engine/gpu/route` with the measured rules - the scalar kernel outside the
2048->256 cell, the wide tile from 256 rows, the 64x64 tile below it with the
row-major grid up to 512 rows and the column-major grid above, and the legacy
flag keeping the 64x64 tile for the whole range - and the backend keeps only
the structural 16-byte alignment fallback. `yuuka_plan_add` enforces the cell,
the row bounds, and the alignment of the tile forms, so the launcher executes
the named form instead of choosing one, and a path that does not read
`u[2]`/`u[3]` requires them to be zero.

The wide F16 dense GEMM names its channel tile in `u[2]` and its wave layout in
`u[3]`, and neither may be 0. The planner resolves the pair through
`SelectWideF16Tile` and `SelectWideF16Threads` in `engine/gpu/route`: the plain
F16-activation form takes 128 or 256 channels (256 needs `n_out % 256 == 0`)
with 512 or 256 threads, and the FP32-activation reference form is the fixed
128-channel, 256-thread tile. The fused SSM convolution pins 256/512, the attention norm/RoPE
epilogue requires 0/0, and the attention KV-store epilogue keeps its own
`u[2]`=capacity and `u[3]`=pool dtype. `yuuka_plan_add` rejects every other
value, so the launcher executes the named tile instead of defaulting one.

Native plan validators enforce explicit buffer/span/alignment/overlap rules at
`off[i]` (`architecture.md` §6.1 lists which rules belong to `yuuka_plan_add`
versus route validators; `ops.def` `Roles` are exported Go planner metadata).
rocBLAS handles are stream-owned: `yuuka_stream` holds one handle per BLAS
workspace (`blas_f16`, `bf16_blas`, `attn_blas`) created lazily with
`rocblas_set_stream` bound once at creation, so concurrent streams never race
on `rocblas_set_stream` or share handle state; destroy status is checked on
stream destruction. The rocBLAS `GEMM` route (`op.u[1] == YUUKA_GEMM_PATH_BLAS`)
is excluded from graph capture by `op_is_graph_capturable`, so replay never
depends on BLAS library capture support.

### Kernel policy boundaries (ABI 54)

Kernel and bridge launchers read no environment variables (ABI 54). All former
C-side A/B variables (`YUUKA_F32_ROUTER_ROWMAJOR`, `YUUKA_GDN_ROW_PAIR`,
`YUUKA_MMQ_DIRECT_J`, `YUUKA_QWEN4_NO_DENSE_LARGE_RASTER`) are retired to
test-only harness inputs that populate grouped `Qwen4TuningOptions` fields
(production `OpenQwen4` does not read them from env); the resolved values are
passed as explicit plan fields (`u[2]`, `u[3]`, `n[3]` documented in
`architecture.md` ABI 54). Launchers in `.hip` files contain no
model-coordinate special cases: MoE MMQ direct-all schedule is selected by Go
`SelectMoEMMQDirectAll` (`engine/gpu/route`) and passed in
`MOE_GATE_UP` `u[2]`; the direct MMQ shape, tile, and swizzle values are
resolved by Go `ResolveMMQDirectDecision` and written as `n[3]`/`u[2]`/`u[3]`,
and every direct launcher branch in `mmq_gemm.hip` passes that explicit
`swizzle` flag to the direct tile. Paged prefill attention split counts are
resolved by Go `AttentionPrefillSplitCount` (same measured thresholds as before:
4 splits for rows 512 or F16 1024/2048 and F16 64/513 tail at `position >=
7680`, within `[min_position, 14336]` where `min_position` is 8192 for Q8_0 and
6144 otherwise, and only when split scratch `buf[6]` is present) and written as
the explicit `PREFILL_SPLIT_*` flag word; flag value `0` is the explicit
single-pass route. The native dispatch executes only those concrete values.
`position` in the `.hip` attention launcher is used only for KV window
addressing, never for kernel variant choice, and `ATTENTION_PREFILL` is never
HIP-Graph captured.

Measured value of the relocated MoE MMQ direct-all schedule (gfx1151, AMD
Radeon 8060S / Ryzen AI Max+ 395 UMA, ROCm 10.1 / HIP 7.16, random synthetic
packed IQ2_XXS weights seeded deterministically, 32-token assignment tile,
512x2048x512 cell, back-to-back plan submissions on one stream, 20 warmup +
7 rounds x 200 launches, median): direct-all schedule is faster than the flat
schedule by ~7.5%–9.6% across (experts, used) = (64,4), (64,8), (256,8), (128,8)
(flat 1323.46 / 1802.86 / 1889.31 / 1847.96 us vs direct-all 1196.23 / 1668.09 /
1712.81 / 1692.00 us) and outputs are **bit-identical** in all four cases, so
the schedule is retained in the measured Go policy table and no model-specific
branch remains in the kernel.
