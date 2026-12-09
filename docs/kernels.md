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
| `IQ4_NL` | per-row, streaming | rocWMMA, int8 MMQ, batched matvec | grouped, int8 WMMA | no | yes |
| `IQ4_XS` | per-row, streaming | rocWMMA, int8 MMQ, batched matvec | grouped, int8 WMMA | no | yes |
| `IQ3_XXS`, `Q2_0` | no | no | grouped, int8 WMMA | no | no |
| `IQ2_XXS`, `IQ2_S`, `IQ3_S` | no | no | grouped, Q8_1 `dp4a`, int8 WMMA | no | no |

The block dequantization operation expands packed K-quants, IQ codebooks, and
`Q2_0` to FP16 for tests and tooling. Dense weight operators reject the
expert-only types `IQ2_XXS`, `IQ2_S`, `IQ3_S`, `IQ3_XXS`, and `Q2_0`.
The int8 WMMA expert path accepts input widths divisible by 128 for
`IQ4_NL` and `Q2_0`, and by 256 for the other supported types.

Three plan opcodes are intentionally native-only and have no Go binding:
`YUUKA_OP_DEQUANT_F16`, the device decoder used by operator tests and benchmark
fixtures; and the dense `YUUKA_OP_KV_WRITE` and `YUUKA_OP_KV_WRITE_BATCH`
writes, which the native tests exercise while the Go runtime writes only paged
caches. `tests/opbindings` fails when any other opcode loses its Go binding or
when one of these entries is stale.

`Q4_1`, `Q5_1`, `Q2_K`, `Q3_K`, `Q8_K`, `IQ1_S`, and `IQ2_XS` have no device kernel.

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
| Int8 MMQ GEMM | Prefill | Q8_1 activations, exact int32 products, FP32 weight scales. Supports K-quants, IQ4_NL, and IQ4_XS |
| Embedding | Both | Row gather of packed weights into FP32 |
| Norm, RoPE, elementwise | Both | RMSNorm, head RMSNorm, L2 norm, gated RMSNorm, RoPE, SiLU·mul, add, copy, scale, row argmax |
| Prefill attention | Prefill | Causal GQA with online softmax; tiled, FP16 MMA, and long-prefix split-key forms |
| Decode attention | Decode | Paged block table; split-key and serial per-head forms |
| KV write | Both | Single row, chunk, paged, and device-position variants |
| Recurrent decode | Decode | Fused convolution + L2 norm, then the per-token state update with gated RMSNorm |
| Recurrent prefill | Prefill | Chunk convolution, the chunk recurrence, and gated RMSNorm |
| MoE routing | Both | Top-k selection with normalized weights; binned and one-row selected forms |
| MoE experts | Both | Grouped kernels over binned assignments; selected kernels for one token |
| MoE combine | Both | Weighted reduce-add into the residual stream, and the sigmoid-gated shared expert |
| Dequantize, cast | Both | Block dequantization for K-quants and IQ codebooks; F32↔F16 and F32↔BF16 casts for rocBLAS |

BF16 rocBLAS prefill caches its handle on the submitting stream. A BF16 BLAS
operation has stream-owned workspace and is excluded from graph capture.

### 4.1 Kernel file ownership

`kernels/hip/` is split by owning operator family. The split is an ownership
convention for readers and reviewers, **not** a build or dependency boundary:
every translation unit includes the shared headers, and `yuuka_kernels.h` is the
single cross-family launcher interface that `bridge.cpp` calls. That header is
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
| `gemm/wmma_gemm.hip` | FP16 WMMA prefill | Wide and clustered tiles, SwiGLU epilogue, SSM-convolution fusion, Q8_0 pair |
| `gemm/gemm_bf16_wmma.hip` | BF16 WMMA prefill | Direct BF16 WMMA and the packed-input form |
| `gemm/mmq_gemm.hip` | int8 MMQ | Generic and direct tiles, the Q8_1 quantizer, the SwiGLU+Q8_1 fusion |
| `gemm/mmq_tile.cuh` | int8 MMQ | Fragment layout and the `stage_weights_with` hook |
| `gemm/lm_head.hip` | LM head | Streaming row-block head over every weight dtype |
| `gemm/lm_head_ws.hip` | LM head | The 512-row wide-streaming form |
| `gemm/dequant.hip` | dequantize | `yuuka_dequant_f16` device decode for K-quants and IQ codebooks |
| `embedding/embedding.hip` | embedding | Token-row gather, single-row, dynamic and batched |
| `embedding/embedding_row.cuh` | embedding | Shared packed-row expansion |
| `attention/attention.hip` | decode attention | Dense and paged KV row writers, per-head and paged decode attention, flash forms |
| `attention/qsa.hip` | sparse QSA | Indexer write, block select, sparse/scalar/packed attention, `gfx1151` compile-time guards |
| `prefill/attention_wmma.hip` | prefill attention | Dense and 8:1 sparse MMA tiles, split-key passes |
| `prefill/attention_blas.hip` | prefill attention | Long-prefix rocBLAS attention |
| `prefill/prefill.hip` | prefill support | Batch norm/RoPE, dense attention prefill, and the chunked recurrence entry points |
| `prefill/gdn_chunk.hip` | recurrent prefill | The chunked gated delta-net recurrence |
| `ssm/deltanet.hip` | recurrent decode | Fused convolution+L2 norm and the per-token state update |
| `ssm/ssm.hip` | SSM | `CONV1D` and `GDN` operators |
| `ops/norm.hip` | norm | RMSNorm, head RMSNorm, L2 norm, gated RMSNorm, copy, scale, SiLU·mul |
| `ops/rope.hip` | RoPE | Single-row and dynamic-position forms |
| `ops/elementwise.hip` | elementwise | `ADD` and row `ARGMAX` |
| `ops/hc.hip` | hyper-connections | Replicate, norm, norm-quant, scale-SILU, read-mix, write-combine/norm, up-read-mix |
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
  launcher (QSA, hyper-connection, PLE, prefill attention). The bridge maps the
  code through `hip_error()`.
- `int` carries a `yuuka_status` value on the MoE routes and a rocBLAS status on
  the BLAS routes. The bridge reports those in their own status domain; they are
  not converted to `hipError_t` because the conversion would erase the reason.
- `bool` launchers are availability queries and perform no device work.

A plan operation also carries a `route` selector (`YUUKA_ROUTE_*`). It is
meaningful only on the opcode whose documentation names its routes: the MoE
gate/up and down expert forms and the LM head streaming forms select their
launcher through it. An unknown route is rejected at plan-add time; `0` is
always the opcode's generic route.

## 5. Selection rules

### 5.1 Decode matvec

The decode selector decides the family from dtype, row count, and output width:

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

The native launcher may select a wider device-specific tile for aligned K-quant
shapes on gfx1151, including a Direct FP16 form for short chunks and a Direct
MMQ form for measured cells. Every other cell keeps the generic tile. The
measured cell set is recorded in the model reports and encoded in
`backend/hip/bridge/mmq_policy.cpp`, a host dispatch translation unit: the
kernel TU keeps only the generic tile selection and receives the direct flag and
the Q8_0 token tile as launcher arguments. The table was measured on gfx1151
(Radeon 8060S) with ROCm 10.1.0 / HIP 7.16.26385; changing it is a dispatch
change and needs fresh measurements with that environment recorded.

On gfx1151, Q4_K, Q5_K, and Q6_K use Direct MMQ for the measured attention
and recurrent projections `2560 → 6144/10240/12288` and `6144 → 2560`
at 64–1024 rows. The 10240- and 12288-output Q6_K cells use channel
swizzling. Partial row tiles are masked.

The `qwen4exp` prefill planner submits at most `qwen4FastPrefillRowCap` rows
per chunk, which is 2048 on gfx1151, and takes the fast route described below
for every plan with at least `qwen4FastPrefillMinRows` rows (128). Plans below
that floor keep the 16-row arithmetic of tier 1, so a short final chunk is
exact. The cap was raised from 512 after the 1024-row chunk measured below
twice the 512-row wall and the 2048-row chunk below four times it, with the
router's partial 64-row block and the adjacent hyper-connection update/mix
blocks in place. Two tiers sit above the 16-row streaming matvec family:

- **Tier 1** (`Options.PrefillFastNumerics` off, or a plan below the row floor)
  keeps the arithmetic of the 16-row submission. Dense projections take the
  weight-staged multi-row streaming form (`LM_HEAD` with
  `YUUKA_ROUTE_LM_HEAD_WIDE`; the deprecated `YUUKA_OP_LM_HEAD_WS` opcode is
  the same route; bitwise equal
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
  BF16 projection classes, the paired Q8_0 beta/alpha projection, BF16
  rocBLAS for the remaining BF16 weights, the fused SwiGLU gate/up pair for
  the shared expert, the fused hyper-connection mix, the F16 WMMA assignment
  tiles for Q4_K/Q5_K/Q6_K/Q8_0 routed experts, and the int8 WMMA assignment
  tiles for the remaining IQ4_XS and IQ experts. Those routes drift from the
  FP32 reference on the qwen4exp checkpoints: measured relative logit RMS is
  0.12-0.17 against 2e-5 at or below 16 rows, which can move greedy tokens.
  They are accepted only by the diverse-criteria gate, never by the tier-1
  parity gate.

The wide F16 dense route is a prefill-only GEMM. Its production tile covers 256
output channels by 128 tokens with a 512-thread block: sixteen waves split into
eight channel waves and two token waves, each wave holding two 16-channel
fragments by four 16-token fragments. One decoded weight stage (32 KiB) and one
activation stage (16 KiB) fill the 48 KiB workgroup LDS, so the CTA runs at one
workgroup per CU; the Q8_0/BF16/F16 weights and the F16 activation are staged
with a 64-value K step and consumed as four dependent K16 WMMA steps. Direct
fragment stores write the FP32 output. A 128-channel by 128-token reference tile
with a 256-thread block and 32 KiB of LDS stays available through
`u[2] = 128` for the tile-invariance test and the A/B measurement, and a
256-thread form of the 256-channel tile uses an LDS transpose epilogue with a
48-float stride (two 32-channel slabs per pass) for the same measurement; the
direct-store form measured equal or faster, so it is the production selection.
With `YUUKA_OP_FLAG_SSM_CONV` the same production tile stages each 32-token
window of the full 256-channel row block through the stage LDS after the K loop
and applies the four-tap depthwise convolution in the epilogue; the gated
delta-net section owns that path.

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
projection, and the BF16 PLE and indexer projections at 512 outputs or more.
The per-shape cells at 512 and 2048 rows are in
[docs/benchmarks/qwen4_35b_a3b.md](benchmarks/qwen4_35b_a3b.md). The 512-wide
outputs and the 8192 -> 256 hyper-connection down keep their int8 routes.
`MoEPrefillF16` is unrelated: it is the grouped routed-expert route.

The paired Q8_0 beta/alpha projection replaces the two 32-output WMMA
projections of one GDN layer with one launch that writes both rank-32 rows from
a shared activation tile. It is selected on gfx1151 at 128 rows or more when
both recurrent weights are Q8_0 and the hidden width is 128-aligned.

The FP32 MoE router takes the 64-row by 64-channel tiled GEMM for every fast
submission of at least 64 rows; its final partial 64-row block pads the input
rows with zeros instead of falling back to the row-blocked GEMV. The tile keeps
one ascending-K FP32 accumulator per output, so it is bitwise equal to the
scalar router on the same rows. The qwen4 planner uses it up to the largest
submission (4096 rows). The block raster order picks which operand stays
resident: submissions of up to 512 rows run the row blocks of one channel
block back to back so the 2 MiB weight matrix is reused while resident, and
larger submissions run the channel blocks of one row block together so the
multi-megabyte activation is. The order changes only the block schedule, not
any output value.

Above 512 rows the fused Q8_0 hyper-connection mix submits the pending residual
update (attention or MoE output) and the norm/quant, down, and up/read-mix that
consume it as adjacent 512-row blocks. The block keeps the updated residual in
the shared cache between producer and consumer; the arithmetic and row order are
unchanged, so it is bitwise equal to one launch over the whole chunk. Tiling
only the consumer without the producer was measured slower and is not used.

The fast-route cells and the row cap are measured in
[docs/benchmarks/qwen4_35b_a3b.md](benchmarks/qwen4_35b_a3b.md). The Q8_0 dense
weights use the same direct int8 tile as the K-quants. Q8_0 has no generic MMQ
tile, so the ABI admits only its 128-aligned shapes at 64 or more rows and
every other Q8_0 shape stays on the FP16 WMMA route. The measured
`8192 → 256` hyper-connection down cell uses a 32-token direct tile, which
doubles the CTA count at 512 rows; every other measured Q8_0 cell keeps the
64-token tile. Q8_0 and the IQ4 codebooks carry one scale per 32 values and no
minimum, so the direct and generic epilogues skip the second scale slot, its
LDS read, and the extra FMA that the Q4_K/Q5_K minimum or the Q6_K second
16-value scale needs; the Q8_0 weight stage also no longer writes the unused
zero slot. The skipped term is `fmaf(0, ds, sum)`, which adds no rounding, so
the output matches the two-term form bit for bit except that an exactly
negative-zero partial sum would become positive zero.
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
the `BF16_HC_PACKED` path. The path accepts BF16 weights for the 10240-by-320
projection, 32–4096 input rows, a declared scratch span, and aligned weights,
activation and scratch buffers. Its channel tile and split-K selection,
accumulation order and FP32 reduction match the original native BF16 path
with the same scratch reservation.

At 512 rows, Qwen4 prefill can also write the BF16 activation in
`[row/16][K/8][16][8]` order. The packed-weight GEMM opts in and the plan
marks the immediately preceding HC norm only after validating their matching
activation span and tail flags. The norm still emits fused injection and
either the FP32 norm or the reconstruction scales. The GEMM loads both BF16
operands directly and retains the K16 accumulation and two-split FP32
reduction. Only this GEMM consumes the packed activation before the span is reused.
Explicit injection and BF16 up/mix keep the row-major BF16 activation.
Both input layouts use the same device buffers and scratch reservation.

`qwen4exp` selects this route at model open when it can use BF16 HC fusion
on a native gfx1151 build, its prefill capacity is at least 32 rows, and the
UMA admission budget fits one packed copy of every eligible down weight plus
the upload staging span. The row cap keeps the capacity below that minimum, so
the route is currently never selected and `Options.PackedHCDown` fails with the
missing-capacity diagnostic instead of enabling it. If the packed budget fails,
the default selection checks admission with the original weights. Allocation
and transfer errors are returned. The packing layout is
`[output/64][input/16][2][64][8]` in little-endian BF16. The original weights
serve decode, prefill below 32 rows, and projections outside the packed shape.

`Options.DisablePackedHCDown` keeps the original layout at model open.
`Options.PackedHCDown` requires the packed route and errors if eligibility or
admission fails. `SetPackedHCDown` switches subsequent prefill plans when both
layouts are resident. Model close releases both layouts.

The prefill output tail is an `N >> M` shape with a small row block. It uses the
streaming matvec whenever the row count, dtype, K alignment, and the output
width predicate hold, and one per-row matvec per row otherwise.

### 5.3 Prefill attention

The selector mirrors the native kernel choice:

1. **Split-key MMA** for long prefixes on covered KV formats, head width, and
   query-head geometry, when the plan binds the split scratch and the position
   falls in a measured range.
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
| K-quant or IQ expert dtype, aligned K and output width | int8 WMMA grouped |
| IQ expert dtype, aligned K and a wider output alignment | Q8_1 `dp4a` grouped |
| every other dtype and shape | FP32 grouped |

The int8 assignment tile is selected per row class from the measured table
recorded in the Qwen3.6 report; the `dp4a` route stays reachable through a
planner option for A/B measurement. The F16 route walks each compact bucket in
128-assignment tiles. It is the `qwen4exp` gfx1151 default at 128 rows or more. Q6_K expert matrices are decoded directly to F16; no load-time
Q6_K-to-Q8_0 copy is materialized. A layer whose gate/up is IQ4_XS keeps the
int8 route end to end because the down kernel consumes the F16 SwiGLU tile the
gate/up kernel writes.

The `qwen4exp` planner also exposes `Options.PrefillExpertRoute` for
measurement: `Auto` keeps the measured dispatch, while `MMQ`, `Q8`, `F32`, and
`F16` force one route and fail plan construction when the dtype or shape does
not support it. `Options.DisableMoEPrefillF16` keeps the int8 route where the
F16 route would otherwise be selected, so the two routes
can be compared on identical plan inputs. The F16 route needs both the gate/up
and down matrices to be dtypes it decodes, because the gate/up kernel writes
the F16 SwiGLU tile the down kernel consumes; a layer with an IQ gate/up keeps
the int8 route end to end. Production sessions leave the option at `Auto`; the
Qwen4 report owns the A/B workflow.

The router projection is deliberately not on the quantized prefill dispatch
table: an `F32` router runs the measured FP32 tiled GEMM for whole 64-row blocks
of the fast route, because the tiled kernel keeps one ascending-K FP32
accumulator per output and an FP16-staged tile can flip near-tie expert
selections. Shorter plans and tier 1 keep the row-blocked FP32 GEMV, and decode
runs the router as a per-row matvec.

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
  holds; `Options.DisablePrefillSSMConv` and the channel-tile/thread-layout
  measurement overrides keep the split route.
- The chunkwise WY (triangular-inverse) form of the same recurrence is
  implemented and validated, but it is not the selected path.
- The prepared prefill recurrence keeps four row parts per column, a contiguous
  row block per part, and the state slice in registers; that split and the
  separate convolution and preparation kernels are the measured optimum for the
  qwen4 geometry at 512 rows. Two or sixteen row parts, one part with the whole
  column in registers, two state columns per thread, wider row loads, and four
  partial folds all measure neutral or slower. Folding the q/k convolution into
  the preparation pass removes a scratch write and read but leaves the following
  recurrence in a colder cache, which costs more than the pass it replaces; the
  value-segment convolution either costs four times its standalone form inside
  the serial row loop or, shared through LDS with one barrier per row, exactly
  the write and read it saves. The fused projection epilogue removes the raw
  qkv read and the convolved-row write without touching the recurrence; the
  decomposition's remaining scratch round trip is not recoverable inside the
  recurrence. A side-stream overlap of the gate projection with the convolution
  and recurrence needs a second plan stream and a norm split first. The numbers
  behind these decisions, and the deferred work, are in the Qwen4 model report.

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
`YUUKA_GEMM_PATH_WMMA`. The route is gfx1151-only, takes Q8_0, BF16, or F16
weights, and requires at least 128 rows with K%64 and N%128 == 0.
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
dense tile. Two half-wave shuffles reduce the four stream lanes and only the
first lane writes the averaged row. This supersedes the earlier rejected
`HC_UP_MIX_Q8` prototype, which kept four separate accumulator sets and extra
stage buffers; the current kernel keeps one accumulator set and one decoded
weight tile. The plan selects the pair on gfx1151 for the Qwen4 fast prefill at
128 rows or more when the down and injection are Q8_0 and the up is Q8_0 or
Q6_K; `Options.DisablePrefillHCQ8` and `--prefill-exact` keep the split route,
and other dtypes or shapes fall back to the split projection and read-mix.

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
for A/B measurement. Every stage keeps the arithmetic of the op it replaces, so
the residual, the injection, the per-(row,stream) scales, and the Q8_1 digits
and block scales are bit-identical to the three-op sequence; `hip_hc_correctness`
compares them at 1/7/64/129/512 rows, at row offsets 0/7/512/1024, and for F16
expert rows and a BF16 shared gate. The expert rows may be read as F16 with
`YUUKA_OP_FLAG_MOE_OUT_F16`, which is the round-to-nearest image of the FP32
rows and therefore not bit-identical to the FP32 form; the planner keeps FP32
(`Options.PrefillMoEOutF16` selects F16) because the fused reduce measured no
faster on F16 rows and the flag moves the fast-route cosine. The op requires
four streams, `hidden % 4 == 0`, `(hidden * streams) % 128 == 0`, and a row that
fits the 56 KiB LDS stage.

ABI 32 is the current version. It removes the benchmark-only
`yuuka_gemm_mmq_packed` entry point; the opcode set is unchanged. The changes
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
All grouped expert variants can consume the resulting counts and offsets.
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
The compact work-tile descriptors are the selected schedule;
`Options.DisableMoETiles` builds the legacy flat schedule for A/B measurement,
and the qwen4 512-row attribution measured both at the same wall time.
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
existing decoders. The frozen replay can build the plain (non-LUT) decode
with `-DYUUKA_MOE_MMQ_IQ4_LUT_OFF=ON`, which defines
`YUUKA_MOE_MMQ_IQ4_LUT_OFF` for the prototype gate only; the library never
sets it.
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
Q4_K/Q5_K/Q6_K/Q8_0 experts. A 256-thread CTA owns one expert and either 64
gate plus 64 up channels (gate/up) or 128 hidden channels (down), and walks the
compact assignment bucket in 128-assignment tiles; the 16-row subtiles past the
live bucket rows are skipped. Each wave packs eight gate and eight up channels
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
same epilogue. Two flags expose the alternatives:

- `YUUKA_OP_FLAG_MOE_F16_REFERENCE` runs the LDS weight-block reference route.
  It is the bit-exactness oracle of `hip_moe_f16_tile_invariance` and the A/B arm
  of the Phase 7 measurement; no production session sets it.
- `YUUKA_OP_FLAG_MOE_OUT_F16` writes the down rows as F16, which is the
  round-to-nearest image of the FP32 rows. It exists for the fused reduce of the
  next phase; the model path keeps FP32, because a separate F16 reduce is
  measured neutral and would move the fast-route cosine.

Both flags are validated in `yuuka_hip.h` and rejected by the native plan
validator when they are combined with anything else.

### 5.9 Per-layer embedding and sparse attention

The PLE operators unpack staged rows to FP32, gate the shared values per stream
with the signed square root of the scaled query/key dot product, and add the
gated values and dilated depthwise convolution to the residual. The convolution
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
compressed keys in LDS and keeps each head's FP32 dot order. On gfx1151,
four-token compression groups and strips of at least 32 rows use each
wave's 32 lanes for 32 keys. The wave reuses those keys across four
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
64 rows, the aligned F16, F32, and Q8_0 sparse paths process 16 keys at a
time across the whole group. gfx1151 uses native FP16 WMMA with FP32
accumulators and paired-key V staging in LDS. Its F16 path loads packed
K from the resolved physical KV rows. Each wave converts its four FP32
query fragments to FP16 once and keeps them in registers across key tiles.
Masked key and query lanes supply zero operands. The F32 and Q8_0 paths
on gfx1151 stage XOR-swizzled queries and keys in LDS. Other supported
targets use the staged rocWMMA path.

On gfx1151 the F16 8:1 sparse path packs four consecutive query rows into one
workgroup: the 32 (query, head) rows fill exactly two 16-row WMMA panels, and
one 256-thread block serves the whole eight-head group of one KV head. The key
sweep runs over the union of the four selections, built once per block from the
ascending block lists with a block-wide bitmap, an integer scan, and compact
emission; each entry carries the block index and a four-bit membership mask,
and the partial block of every row is appended after the selected blocks. A
row's membership bit and its causal bound are applied inside the online
softmax, so a key the row did not select contributes a zero probability and
every row's key order stays ascending. Four of the eight waves cover one panel:
a 64-value quarter of the 256-wide QK product and a 64-wide strip of the PV
output. The softmax keeps the single-row tile's four-partial score sum,
sixteen-lane maximum, and sixteen-lane probability sum. The kernel uses 198
VGPRs and 30,152 B of LDS. The single-row tile remains the fallback for every
shape outside the packed contract and the A/B arm
(`Options.DisableQSAPacked`, `-qsa-single-row`). On a dense window the packed
and single-row outputs agree bit for bit at one query row and within 8e-9 at
64/65 rows; on the sparse union the packed tile is within 2e-6 of the
single-row tile and within 3e-6 of the host reference. The two-row packed tile
measured earlier was slower and stays recorded as rejected.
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
softmax arithmetic.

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
| Routed expert gate/up, register codes | Q4_K/Q5_K (Q6_K/Q8_0 variants) | `MOE_GATE_UP` route `MOE_F16` (+ `MOE_F16_REFERENCE`) | 192 | 18,688 static | Bit-identical to the LDS reference route |
| Routed expert down, register codes | Q4_K/Q5_K (Q6_K/Q8_0 variants) | `MOE_DOWN` route `MOE_F16` (+ `MOE_F16_REFERENCE`, `MOE_OUT_F16`) | 192 | 24,832 static | Bit-identical to the LDS reference route |
| Wide F16 dense, 256ch x 128tok, 512 threads | Q8_0/BF16/F16 | `GEMM` path `F16_128` (+ `F16_ACT`) | 158-159 | 49,152 static | Bit-identical across tile widths and to the in-tile F16 conversion |
| Fused SSM convolution epilogue | Q8_0/BF16/F16, N%256 == 0 | `GEMM` path `F16_128` + `SSM_CONV` | 158-159 | 49,152 static | Bit-identical to the split projection plus standalone convolution |
| SSM convolution boundary pass | FP32, four taps | `RECURRENT_CHUNK` + `SSM_CONV_APPLIED` | 66 | 0 | Same `ssm_conv4_value` order as every convolution route |
| Packed four-query QSA tile, 8:1 | F16 KV, 256-wide heads | `QSA_ATTENTION` (+ `QSA_SINGLE_ROW`) | 198 | 30,152 static | 0 at one row, 7.45e-9 at 64/65; 2.93e-6 sparse vs host |
| Fused MoE reduce + HC combine | FP32 or F16 expert rows, four streams | `MOE_REDUCE_HC_COMBINE_Q8` | 42 (LDS stage) / 46 (re-read) | 5,264 static + 32,768 dynamic | Bit-identical to reduce + write-combine + norm/quant |
| Cached F16 activation cast | FP32 -> F16, 16-byte spans | `CAST_F16` | 14 (vector) / 7 (scalar) | 0 | Bit-identical to the GEMM's in-tile conversion |

All selected routes have zero scratch except the two register-expert kernels,
whose Q5_K forms use 44 B (gate/up) and 60 B (down) and whose Q4_K forms use
none.

The SSM convolution's 159 VGPRs are the production wide tile's own count: the
32-token staging window and the convolution reuse the stage LDS and add no
registers to the live accumulator set. The boundary pass has no LDS because it
reads the raw rows and the channel-major carry state directly.

## 6. Fusion

Fused operators reduce launch count or intermediate traffic where the measured
dispatch benefits.

| Stage | Fused form |
| --- | --- |
| Decode projection | Matvec plus residual add |
| Decode pair | Two matvecs over one activation row, either two outputs or the SwiGLU product; the narrow recurrent pair uses the same form |
| Prefill FFN | gate + up + SwiGLU in one kernel, including the short-chunk form |
| Prefill FFN, MMQ | SwiGLU plus Q8_1 quantization of the product |
| Qwen4 routed experts, MMQ | Grouped gate/up, SwiGLU, and Q8_1 output for eligible 16- and 32-assignment tiles |
| Qwen4 routed experts, F16 | Grouped gate/up pair and the F16 SwiGLU product for the F16 down kernel |
| Qwen4 hyper-connections | Residual update plus norm, BF16 conversion, and the next sublayer's four-channel injection; BF16 up projection plus read-mix; Q8_0 norm/inject/Q8_1 quantize and Q8_0/Q6_K up projection plus read-mix on the fast prefill |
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
- The explicit Q6_K-to-Q8_0 load-time prefill re-encode is not implemented. The
  Q6_K expert down and dense Q6_K matrices decode directly, the original weights
  serve both prefill and decode, and no materialized F16 model copy exists. The
  optional conversion and its approximately 2.3 GiB prefill copy remain a
  candidate only if the direct Q6_K path becomes a bottleneck.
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
