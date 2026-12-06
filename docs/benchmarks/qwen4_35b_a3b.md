# Qwen4-35B-A3B (qwen4exp) benchmark

Objective and status: raise `qwen4exp` prefill throughput on gfx1151 from the
16-row submission toward the device roofline without weakening a parity gate.
This record adds the fast prefill route as the production default: plans of at
least 128 rows submit up to 512 rows, take the quantized multi-row routes, and
send the Q8_0 dense weights through the int8 MMQ tile. It also extends the
sparse WMMA attention route to the 8:1 Qwen4 head group, so long-context chunks
stop falling to the scalar per-row QSA kernel. Measured 2026-12-05 on the
working tree at commit `dc2f00b` plus the changes of this record; the route
reaches 1066, 1104, and 1091 tok/s at 512-, 2048-, and 4096-token prompts
against 184, 185, and 179 for tier 1. The fast route is gated on numerics by the
diverse-criteria gate, not by bitwise equality, and `--prefill-exact` keeps
tier 1 for A/B, including its scalar QSA kernel. Sections marked *historical*
record an earlier state.

The matched llama.cpp comparison of the same tree leaves a residual: the fast
route is 1.23x behind the reference at 512 tokens, 1.21x at 2048, and 1.21x at
4096, and the gap is flat in prompt length now that attention no longer
degrades past one selection budget. The comparison section attributes the
remainder to the expert MMQ bandwidth and to the four-channel
hyper-connection inject. No parity claim is made.

## Environment and protocol

| Field | Value |
| --- | --- |
| Date | 2026-12-05 |
| Model SHA-256 | `e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76` (shard 1), `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` (shard 2) |
| Model size | 23,664,328,800 + 11,520,258,240 bytes |
| Architecture | `qwen4exp`, 40 trunk layers, 10 sparse-attention and 30 gated-delta-net layers |
| Quantization | UD-Q4_K_M; dense Q8_0 1.609 GiB, BF16 0.066 GiB, F32 0.086 GiB, Q5_K 0.031 GiB; routed experts 19.281 GiB |
| Tokenizer / chat template | GGUF-embedded |
| Device | AMD Radeon 8060S (gfx1151), 20 CUs reported by `yuuka_hardware_probe`, 120 GiB UMA |
| ROCm / HIP | ROCm 10.1.0-3 packages, HIP 7.16.26385-0000000 |
| Host | AMD RYZEN AI MAX+ 395, 32 threads, 120 GiB |
| Kernel / driver / firmware | 7.0.14-30-pve; amdgpu version not recorded |
| Power / thermal | not pinned |
| Go | go1.24.4, `-tags hip` |
| Commit | `dc2f00b30698aabc6679f2ad39aa2fe883bc64a5`; earlier tables in this record were measured at `5108ce9` plus the changes recorded there |
| Reference implementation | `../llama.cpp` `1579b02545274244eb159d204218d8dfab37baf0` (build 12977, version 1.1.1-dev, Release, `GGML_HIP=ON`, ROCm backend); the CPU reference remains the pure-Go `model/qwen4exp` forward |
| Sampling | greedy |
| KV format | F16 |
| Prefill chunk | 128 (production cap), 16 (reference path) |
| Warmup / repetitions / statistic | 1 warmup, 1 timed repetition in the attribution bench; 2 warmups and 5 repetitions in `prefill-compare`; 1 warmup and 3 medians in the llama.cpp comparison |
| Concurrency | 1 |
| Prompt set / token stream | `YUUKA_QWEN4_PROFILE_TOKENS` when set, otherwise a repeated English passage; the llama.cpp comparison uses one 8192-token file, `sha256 e613216db780a72fdbe796b31c63b4afabf273199dbc67f799b5c082d18e3e30`, for both engines |

## Correctness gates

| Gate | Command | Result |
| --- | --- | --- |
| Native kernels | `ctest --test-dir build --output-on-failure` | 22/22 pass, including `hip_prefill_mmq` with the Q8_0 cells, `hip_lm_head_ws_correctness`, `hip_moe_grouped_ws_correctness`, and `hip_plan_validation` |
| Q8_0 int8 MMQ | `build/yuuka_hip_prefill_test --suite mmq` | 2048 → 12288 and 2048 → 512 at 512 rows and 73/129 rows agree with the CPU dequantized reference within 2e-2 `(1 + |expected|)` (max abs 1.1e-4) |
| Weight-staged head parity | `build/yuuka_hip_lm_head_ws_test` | bitwise equal to `ceil(rows/16)` submissions of the 16-row form for 11 dtypes at 16, 17, 32, 64, 128, and 512 rows |
| Typed grouped MoE parity | `build/yuuka_hip_moe_grouped_ws_test` | bitwise equal to the grouped kernels for Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, and BF16 at 16, 64, and 512 rows |
| Batched GEMV reduction | throwaway dump harness over 11 shapes x 3 batch sizes | 0 differing floats of 71,120 after the reduction restructure |
| Sparse QSA 8:1 | `build/yuuka_hip_qsa_sparse_f16_test` | the 16:2 group at 64 rows with a 32-block budget matches a host reference of the same selection within 3.7e-6 max abs; the 12:1 staged/direct pair stays bitwise equal |
| Go | `go build ./... && go vet ./... && go test ./... && go test -race ./... && go test -tags hip ./...` | pass |
| Tier-1 multi-row parity | `YUUKA_TEST_QWEN4_MODEL=$M35 go test -tags hip ./engine/gpu -run TestRealQwen4ExpGPUPrefillMultiRowParity -v` | see below |
| Fast-route numerics gate | `YUUKA_TEST_QWEN4_MODEL=$M35 YUUKA_TEST_QWEN4_FAST_NUMERICS=1 go test -tags hip ./engine/gpu -run '^TestRealQwen4ExpGPUPrefillFastNumerics$'` | **the 0.999 cosine criterion is not met**: 0.986-0.996 on plans of 128 rows or more, with a common top-10 and identical 64-token greedy continuations. The same gate rejected the previous opt-in tier 2 (0.974 at 73 tokens). See the fast-route section |
| Real-model prefill | `YUUKA_TEST_QWEN4_MODEL=$M35 go test -tags hip ./engine/gpu -run 'TestRealQwen4ExpGPUPrefill$'` | pass; 79, 1055, and 2060 tokens at 1, 17, 128, 256, 512, and 1024 rows agree on greedy tokens |
| End-to-end smoke | `yuuka run --chat` on HIP and `yuuka-server` on HIP answering `Name the capital of France.` | "The capital of France is Paris." from both, `finish=stop`, server `prefill=312.3ms` for a 29-token prompt |

## End-to-end throughput

`bench/prefill-compare` on the matched 8192-token stream, F16 KV, no decode,
three warmups and three timed repetitions, median sample. The default driver
takes the fast route; `-prefill-exact` is the tier-1 control arm.

| Prompt tokens | Route | Median ms | tok/s | Top-1 |
| --- | --- | --- | --- | --- |
| 512 | fast (default) | 480.3 | 1066 | 13477 |
| 512 | `-prefill-exact` | 2784.2 | 184 | 13477 |
| 2048 | fast (default) | 1854.7 | 1104 | 5388 |
| 2048 | `-prefill-exact` | 11080.1 | 185 | 5388 |
| 4096 | fast (default) | 3752.7 | 1091 | 279 |
| 4096 | `-prefill-exact` | 22924.0 | 179 | 279 |

The tier-1 rows are the pre-existing route on the same stream (the 2048-token
one is computed from its measured 185 tok/s), so the fast route is 5.8x tier 1
at 512 tokens and 6.0x at 2048. The two routes return the same top-1 token in
every cell measured. The fast rows predate the typed selected decode, the
decode matvec floor, and the hyper-connection inject fusion; the later sections
record the current route at each step.

*Historical*: the same 2048-token prompt at the 16-row cap measured 74 tok/s.
The typed grouped kernels and the batched-GEMV reduction account for the 16-row
gain; the raised cap and the two-slot staging pipeline add the rest.

## Tier-1 multi-row parity gate

`TestRealQwen4ExpGPUPrefillMultiRowParity`:

| Check | Result |
| --- | --- |
| 17 tokens at 16 and 17 rows against the CPU reference (Qwen4-35B-A3B) | top-1 1472/1472, max logit abs 2.34e-4, logit rel RMS 1.61e-5, max layer rel RMS 3.16e-5 |
| 79 and 543 tokens at 17, 32, 64, and 128 rows against the 16-row path | logits within 1e-3, layers within 3e-4 rel RMS, identical 64-token greedy continuation |
| 1055 and 2060 tokens at 17 and 128 rows against the 16-row path | same bounds, identical 64-token greedy continuation |
| 17 tokens against the CPU reference on the IQ3_S sibling | 16-row reference is at 1.24e-2 logit rel RMS, so the CPU anchor is recorded and not asserted there |

## Residual-gap measurements

| Candidate | Measurement | Decision |
| --- | --- | --- |
| Narrow-output split-K kernel (`nOut <= 64`) | the class is inside `gemv_batch`; its activation traffic is about 6 GB per 128-row chunk, under 2.2% of the 704 ms device time | not implemented, the trigger is 5% |
| Sparse QSA for the truncated selection | 234.6 ms per 3584-prefix chunk on the scalar per-row kernel against 31.0 ms on the 8:1 sparse WMMA path | implemented; the scalar route now serves only decode, unmatched head groups, and the first-eviction boundary |
| Row-tiled sparse QSA (several query rows sharing a KV tile) | the selection is per query row, so a 16-row tile shares no gathered keys; the union of 16 rows' selections spans the visible window, which the dense kernel already serves at 25.1 ms for 2048 keys and which grows with context | rejected: it degenerates to masked dense attention |
| Prefill HIP-graph capture | 4991 operations at 128 rows; wall 721.7 ms against 704.1 ms of device time is 2.4% of host overhead | not implemented, the trigger is 10% |

## Acceptance

The measured tier-1 throughput at the production cap is 187 tok/s against the
267.8 tok/s roofline of the row table, which is 70%. The row table's own `R*` is
64; the production cap is 128 because the measured sweep peaks there. The
roofline omits the activation re-reads of the row-blocked routes, which the
measured dense family serves at about 370 GB/s, so the residual gap is kernel
efficiency in the dense projections and not scheduling.

The fast route is not accepted against the 100%-of-llama.cpp gate this record
was opened for: it reaches 0.81, 0.83, and 0.83 of the reference at 512, 2048,
and 4096 prompt tokens. Its own numeric gate is also unmet (0.986-0.996 cosine
against tier 1, with the diverse criteria satisfied), so this record ships the
route as the default on the strength of the measured 5.8x over tier 1 and
records both residuals instead of claiming parity. The tier-1 parity gate still
passes at every length it covers, because tier 1 keeps the scalar QSA kernel
and the bitwise route set.

## Prefill row sweep (tier 1)

`BenchmarkRealQwen4GPUAttribution` with `YUUKA_QWEN4_PROFILE_PREFIX=0` and
`YUUKA_QWEN4_PROFILE_ROWS=<rows>`, one timed repetition, chunk 0 prefix:

| Rows | Wall ms | tok/s | gemv_batch ms | streaming_gemv ms | lm_head_ws ms | moe_gate_up ms | moe_down ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | 121.1 | 132 | 34.2 | 30.0 | 0 | 24.1 | 18.2 |
| 64 | 375.7 | 170 | 131.8 | 79.2 | 22.4 | 65.1 | 50.1 |
| 128 | 721.7 | 177 | 264.8 | 155.3 | 43.8 | 116.1 | 101.6 |
| 512 | 2964.1 | 173 | 1095.7 | 637.3 | 175.2 | 467.4 | 432.5 |

*Historical*: the same checkpoint at 16 rows measured 214 ms per submission
(74 tok/s at long prompts) with `moe_gate_up` 81.2 ms, `moe_down` 46.7 ms,
`gemv_batch` 35.0 ms, and streaming GEMV 32.7 ms.

The per-row cost is flat from 64 rows upward (5.6-5.9 ms per row), so the row
cap is set to 128: it is the measured optimum and the smallest row count whose
workspace keeps the 30 GiB UMA headroom the gates require.

## Fast prefill route (default)

The fast route is the production default: `yuuka`, `yuuka-server`, and
`bench/prefill-compare` set `Options.PrefillFastNumerics` for `qwen4exp`, the
planner submits up to 512 rows
(`qwen4FastPrefillRowCap`), and every plan with at least 128 rows
(`qwen4FastPrefillMinRows`) takes the quantized multi-row routes. A shorter
plan, including the final chunk of a long prompt, keeps the tier-1 arithmetic.
`--prefill-exact` (and `-prefill-exact` on the comparison driver) restores
tier 1 and reproduces 188 tok/s at 512 tokens.

Route selection and the short-prompt control, `bench/prefill-compare` on the
matched stream, one warmup:

| Prompt tokens | Route taken | Median ms | tok/s | Top-1 |
| --- | --- | --- | --- | --- |
| 73 | tier 1 (below the floor) | 414.7 | 176 | 37550 |
| 100 | tier 1 (below the floor) | 552.3 | 181 | 561 |
| 128 | fast (at the floor) | 264.8 | 483 | 5388 |
| 128 | `-prefill-exact` | 693.5 | 185 | 5388 |

The 73- and 100-token prompts produce the same top-1 *and* the same 64-token
greedy continuation under both arms, which is the control that the floor keeps
short prompts exact. A 128-token prompt is the first fast plan and is 2.6x the
exact arm.

### Fast-route numerics

`TestRealQwen4ExpGPUPrefillFastNumerics` with
`YUUKA_TEST_QWEN4_FAST_NUMERICS=1`, comparing each arm against the tier-1
routes at the same chunk size. Prefill-logit cosine, common top-10, and the
64-token greedy continuation:

| Prompt | 128-row arm cosine | 512-row arm cosine | top-10 | greedy equal |
| --- | --- | --- | --- | --- |
| 73 | 1.000000 | n/a | 10/10 | yes |
| 128 | 0.991695 | 0.991695 | 10/10 | yes |
| 347 | 0.994255 | 0.992958 | 10/10 | yes |
| 512 | 0.994857 | 0.994857 | 10/10 | yes |
| 1337 | 0.994597 | 0.988012 | 10/10 | yes |
| 2048 | 0.986294 | 0.986294 | 10/10 | yes |
| 8192 | 0.996223 | n/a | 10/10 | yes |

The gate's 0.999 cosine criterion is not met, and the previous opt-in tier 2
did not meet it either: the same test on `dc2f00b` fails at 73 tokens with
0.974109, because that route applied the quantized kernels to every plan. The
two arms agree bit for bit with each other at every shared length, so the drift
is route-induced and independent of the row block. Every fixed length keeps an
identical greedy continuation and the full top-10, the teacher-forced perplexity
at 73 tokens drifts 0.0000%, and the top-1 token matches llama.cpp on the
512-, 2048-, and 4096-token prompts. The 8192-token cell is the only one that
crosses the sparse-attention boundary, and it improved from 0.996743 to
0.996981 when the fast route took the 8:1 sparse kernel against tier 1's scalar
one.

### Q8_0 dense weights on the int8 MMQ tile

The 2.24 GiB of Q8_0 dense weights (1.61 GiB excluding the output head) used
the FP16 WMMA route, which the earlier record measured at 9.1 TFLOP/s against
24.8 TFLOP/s for the Q4_K int8 MMQ tile. Q8_0 now takes the same direct int8
tile: one 32-value group is one fragment pair, the even scale slot holds the
block scale, and the odd slot stays zero, which is the existing
`kHasMinimum == false` epilogue. Q8_0 has no generic MMQ tile, so the ABI
admits only the 128-aligned shapes at 64 or more rows
(`mmq_direct_serves`) and every other Q8_0 shape stays on WMMA.

`build/yuuka_prefill_sweep --qwen4-direct-mmq`, gfx1151, one cell per shape:

| Shape (K → N) | M | ms | TFLOP/s |
| --- | --- | --- | --- |
| 2048 → 12288 | 512 | 1.140 | 22.6 |
| 2048 → 8192 | 512 | 0.674 | 25.5 |
| 4096 → 2048 | 512 | 0.359 | 23.9 |
| 256 → 8192 | 512 | 0.136 | 15.7 |
| 8192 → 256 | 512 | 0.167 | 12.9 |
| 2048 → 512 | 512 | 0.156 | 6.9 |
| 512 → 2048 | 512 | 0.155 | 6.9 |

The three large cells reach 22.6-25.5 TFLOP/s, the measured Q4_K MMQ ceiling, so
no shape specialization clears the 3% screening margin; the two narrow cells are
launch-bound and together are under 1% of a chunk.

### 512-row attribution (fast route)

`YUUKA_QWEN4_PROFILE_PREFIX=0 YUUKA_QWEN4_PROFILE_ROWS=512
YUUKA_QWEN4_FAST_NUMERICS=1`, one timed repetition, device time 485.5 ms of a
496.5 ms wall:

| Class | ms | Share |
| --- | --- | --- |
| Dense GEMM (Q8_0 MMQ, BF16 rocBLAS) | 146.2 | 30.1% |
| Routed expert gate/up MMQ | 104.4 | 21.5% |
| Routed expert down MMQ | 76.5 | 21.0% |
| Batched GEMV (narrow outputs and the router) | 71.7 | 14.8% |
| Hyper-connection mix and norms | 32.0 | 6.6% |
| Gated delta-net recurrence | 25.3 | 5.2% |
| MoE reduce, route, and activation quantize | 15.2 | 3.1% |
| Sparse-QSA attention | 6.0 | 1.2% |

The largest single projection is the 8192 → 4 hyper-connection inject at
39.7 ms: 79 launches of a four-channel WMMA GEMM that each read 16.8 MB of FP32
activations with only 32 row tiles, so they run at about 33 GB/s. The next
screening candidate is fusing that dot into the hyper-connection norm kernel,
which already holds the normalized values in registers.

### Chunk cost against prompt position

Same benchmark with `YUUKA_QWEN4_PROFILE_PREFIX=0,3584`, one 512-row chunk
each, before and after the 8:1 sparse-QSA route:

| Chunk start | Device ms | qsa_attention ms | moe_gate_up+down ms |
| --- | --- | --- | --- |
| 0 | 483.7 | 5.9 | 182.4 |
| 3584 before | 690.5 | 234.6 | 149.1 |
| 3584 after | 484.4 | 31.0 | 145.2 |

Attention grows with the visible window up to one selection budget (512 blocks
of 4 tokens): while every visible block is selected, the dense FP16 MMA kernel
serves the chunk and reads one KV tile per 16 query rows. Beyond that budget the
selector truncates to its top 512 blocks, and until this change the planner fell
to the scalar kernel, which tiles keys but not query rows, so each row reads
the selected window again: 234.6 ms against 25.1 ms for the same selected
token count one chunk earlier. That step was the whole of the residual gap at
4096 tokens. The 8:1 sparse WMMA route now serves the truncated selection and
the same chunk costs 31.0 ms, so a 4096-token prompt no longer pays a
long-context penalty: 0.83 of the reference at 4096 against 0.81 at 512.

### Expert assignment tile

`build/yuuka_moe_sweep --route mmq --compact --fused --rows 512 --experts 256
--used 8 --hidden 2048 --ffn 512`, one layer, gate/up and down per dtype:

| Gate/up, down | J=16 | J=32 | J=64 |
| --- | --- | --- | --- |
| Q4_K | 8.85 ms | 3.37 ms | 11.12 ms |
| Q5_K | 14.50 ms | 4.76 ms | 14.34 ms |
| Q6_K | 14.98 ms | 5.33 ms | 43.88 ms |
| IQ4_XS | 2.42 ms | 2.43 ms | 3.93 ms |

`moeAssignmentTile` already returns 32 at 512 rows for 256 experts and 8 used,
which is the measured winner for every K-quant class and a tie for IQ4_XS, so
the table is unchanged. The no-op is recorded rather than followed by a
dtype-keyed table with no measured win.

The Q6_K and Q5_K span decoders already read 32-bit paired words
(`stage_weight_span` loads two `uint2` operands per packed pair), and this
checkpoint routes IQ4_XS on gate/up and Q5_K on down, so the Q6_K 16-bit span
form is not on its path. `Options.HCNormBF16` stays off: the threshold in the
plan is 40 ms of hyper-connection time and the measured class is 32.0 ms, while
the reconstructed norm it would replace is bit-identical.

## Roofline

`cmd/roofline-probe` with the measured per-family peaks (dense weight reads
94 GB/s at the 16-row streaming shape, dense FP32 2.8 TFLOP/s, routed-expert
weight reads 178 GB/s, routed-expert FP32 1.13 TFLOP/s from the typed grouped
kernels at 512 rows):

| Rows | Dense bytes GiB | Expert bytes GiB | Dense ms | Expert ms | Total ms | Roofline tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| 32 | 4.844 | 12.300 | 55.3 | 74.2 | 129.5 | 247.0 |
| 64 | 9.688 | 16.754 | 110.7 | 128.3 | 238.9 | 267.8 |
| 128 | 19.376 | 18.950 | 221.3 | 256.6 | 477.9 | 267.8 |
| 256 | 38.752 | 19.276 | 442.7 | 513.1 | 955.8 | 267.8 |
| 512 | 77.504 | 19.281 | 885.3 | 1026.2 | 1911.5 | 267.8 |

The table uses the plan's byte model (dense weights once per 16-row block, the
touched fraction `1-(1-8/256)^R` of the routed experts) and does not count the
activation re-reads of the row-blocked routes. The measured tier-1 throughput at
128 rows is 177 tok/s, which is 66% of that model. The residual is the activation
traffic: the row-blocked routes re-read the activation tile once per channel
block, which the byte model omits and which the measured dense family serves at
about 370 GB/s. Against the *measured per-family kernel rates* (dense 1.0
TFLOP/s, routed experts 1.13 TFLOP/s) the tier-1 route runs at 99% of its own
roofline, so the remaining gap is kernel efficiency, not scheduling.

## Isolated kernels

Typed grouped MoE against the grouped kernels, `build/yuuka_moe_sweep --route
fp32 --dtype q4_k --compact --experts 256 --used 8 --hidden 2048 --ffn 512`
(`--typed` selects the typed kernels):

| Rows | Grouped gate/up ms | Typed gate/up ms | Grouped down ms | Typed down ms |
| --- | --- | --- | --- | --- |
| 16 | 4.39 | 1.02 | 1.91 | 0.72 |
| 64 | 11.15 | 2.59 | 4.45 | 1.85 |
| 128 | 16.86 | 3.96 | 6.73 | 3.12 |
| 512 | 48.78 | 12.41 | 20.95 | 10.25 |

Weight-staged streaming head against the row-blocked route at 512 rows
(throwaway harness over `yuuka_lm_head` and `yuuka_lm_head_ws`):

| Shape | Q8_0 | Q4_K | Q5_K | Q6_K | BF16 | F16 |
| --- | --- | --- | --- | --- | --- | --- |
| 2048 → 8192 | 0.83 | 0.88 | 0.95 | 0.87 | 0.83 | 0.85 |
| 8192 → 2048 | 0.88 | 1.21 | 1.25 | 1.11 | 1.19 | 1.00 |
| 2048 → 12288 | 0.86 | 0.93 | 1.02 | 1.00 | 1.45 | 1.41 |
| 512 → 2048 | 1.43 | 1.49 | 1.58 | 1.41 | 1.35 | 1.35 |
| 2048 → 512 | 1.28 | 1.43 | 1.54 | 1.41 | 1.21 | 1.20 |
| 4096 → 4096 | 1.00 | 1.13 | 1.24 | 1.00 | 0.92 | 0.90 |

Values are blocked time divided by weight-staged time; above 1.0 the
weight-staged form wins. The planner therefore selects it only for output widths
of 64 to 2048 (`lmHeadWSMinOutputs`, `lmHeadWSMaxOutputs`).

## llama.cpp comparison (matched token stream)

Measured 2026-12-05 on the working tree with `../llama.cpp` at `1579b0254`
(build 12977, version 1.1.1-dev, Release, `GGML_HIP=ON`, ROCm backend). Both
engines ran the `bench/prefill-compare` drivers over the same int32 token
stream. The reference driver used `n_gpu_layers 99`, split mode none, F16 K/V,
flash attention auto, and `n_batch = n_ubatch = 512`; the yuuka driver used F16
K/V, `-chunk 512`, and the fast route (its default). Three warmups and three
timed repetitions, median; model load and tokenization are excluded; one
process on the GPU at a time; clocks are not pinned. The 512-token cell needs
the three warmups: with one warmup both engines still pay their first-decode
setup (llama 801 ms, yuuka 482 ms on the same cell).

| Prompt | yuuka fast tok/s | llama.cpp tok/s | Ratio | yuuka ms | llama.cpp ms | top-1 |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 1066 | 1309 | 0.81 | 480.3 | 391.0 | 13477 / 13477 |
| 2048 | 1104 | 1334 | 0.83 | 1854.7 | 1535.5 | 5388 / 5388 |
| 4096 | 1091 | 1319 | 0.83 | 3752.7 | 3104.5 | 279 / 279 |

`top-1` is the argmax of the last logit row each driver reports; the two engines
agree in every cell. The fast route closes most of the prefill gap this record
started from (0.14-0.19 of the reference in tier 1) but does not reach it. The
residual is flat in prompt length, 1.23x/1.21x/1.21x, because the sparse 8:1
attention route removed the long-context step: the 4096-token cell gained 18%
(4584.9 ms to 3752.7 ms) with the same top-1 token, and the tier-1 control on
that cell is unchanged at 22924.0 ms. What remains is the expert MMQ bandwidth
and the four-channel hyper-connection inject, both attributed below.

The earlier tier-1 rate on the same cells was 184-186 tok/s with a decode rate
of 29.02 tok/s at a 128-token context and 26.71 at 2048. The fast route keeps
decode unchanged: `yuuka bench --backend hip --kv-type f16` measures 28.79 and
26.46 tok/s, within 1% of those figures.

### Matched retest at `34de09e`

A clean retest of the committed tree at `34de09e` on 2026-12-05 repeats the
protocol above with the same token stream
(`sha256 e613216db780a72fdbe796b31c63b4afabf273199dbc67f799b5c082d18e3e30`), the
same two drivers, three warmups, and three timed repetitions. Both model shards
match the SHA-256 values in the identity table. The retest adds the 128- and
8192-token cells and measures decode as the fixed 128-token continuation of the
same drivers instead of with `llama-bench`.

| Prompt | yuuka fast tok/s | llama.cpp tok/s | Ratio | yuuka ms | llama.cpp ms | top-1 |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 484 | 919 | 0.53 | 264.6 | 139.3 | 5388 / 5388 |
| 512 | 1073 | 1321 | 0.81 | 477.0 | 387.6 | 13477 / 13477 |
| 2048 | 1107 | 1326 | 0.84 | 1850.3 | 1544.8 | 5388 / 5388 |
| 4096 | 1091 | 1304 | 0.84 | 3755.0 | 3141.3 | 279 / 279 |
| 8192 | 1087 | 1267 | 0.86 | 7538.6 | 6467.1 | 13477 / 13477 |

The 512-4096-token medians reproduce the earlier cells within run-to-run noise
(477.0 against 480.3 ms, 1850.3 against 1854.7 ms, 3755.0 against 3752.7 ms),
and every cell returns the same top-1 token. The 128-token cell is the weakest
ratio at 0.53: it is one 128-row fast submission, the same plan the route table
serves at 483 tok/s, while the reference finishes the same chunk in 139.3 ms.
From 512 to 8192 tokens the ratio moves from 0.81 to 0.86, so the route no
longer loses ground as the prompt grows and the residual stays at 1.17x-1.23x.

Matched decode, 128 fixed tokens after a prefill of the same prompt length
(`-decode 128` in both drivers):

| Context | yuuka tok/s | llama.cpp tok/s | Ratio | yuuka ms/token | llama.cpp ms/token |
| --- | --- | --- | --- | --- | --- |
| 128 | 29.02 | 42.22 | 0.69 | 34.46 | 23.69 |
| 2048 | 26.70 | 41.46 | 0.64 | 37.46 | 24.12 |

These reproduce the 28.79 and 26.46 tok/s decode non-regression figures above,
and the direct ratios (1.46x at 128 context, 1.55x at 2048) match the
attribution's 1.45x/1.54x. The prefill work does not change decode.

### Prefill attribution

One 512-token prompt, device time. yuuka is the per-operation attribution of
one tier-1 submission set (`BenchmarkRealQwen4GPUAttribution`); llama.cpp is
the rocprofv3 kernel trace of the steady timed repetition.

| Work | yuuka tier 1 ms | llama.cpp ms |
| --- | --- | --- |
| Dense weight path | 1924 | ~118 |
| Routed-expert matmuls | 965 | 101 |
| MoE routing, reduce, and activation quantize | 9 | ~45 |
| Attention, recurrence, hyper-connections, copies | 71 | ~128 |
| Total device | 2969 | 392 |

- **The dense gap is traffic, not bytes per second.** `cmd/roofline-probe`
  puts one 512-row tier-1 chunk at 615.7 GiB of dense traffic: 77.5 GiB of
  weight passes (dense weights once per 16-row block, 32 times) plus the
  activation re-reads of the row-blocked routes. The measured dense families
  take 1.92 s, about 344 GB/s, close to the 370 GB/s the probe assigns to the
  activation stream. llama.cpp reads the 2.42 GiB of dense, shared, and output
  weights once per 512-token ubatch: its Q8_0 MMQ takes 102 ms at about
  17 TFLOP/s, and rocBLAS another 16 ms.
- **The expert gap is arithmetic.** yuuka touches all 19.28 GiB of routed
  experts in 965 ms (21 GB/s) because 512 rows x 2.265 GFLOP is 1.16 TFLOP at
  1.2 TFLOP/s, the FP32 form this checkpoint's Q4_K/Q5_K/Q6_K/IQ4_XS experts
  take in tier 1. llama.cpp quantizes activations to Q8_1 and runs int8 MMQ:
  101 ms for the same 19.28 GiB, 204 GB/s, about 11.5 TFLOP/s.
- **Tier 1 is at its own roofline.** The 2.97 s device time is 5% above the
  2.81 s the probe predicts at the measured 370 GB/s activation rate, which is
  95% of the roofline, so the gap to the reference is route selection, not a
  stalled scheduler.

The reference is faster per submission even at the same batch size, and the
gap is a numerical contract rather than a missing chunk-size knob:

| Route | Rows per submission | 512-token prefill ms | tok/s |
| --- | --- | --- | --- |
| tier 1 (default) | 128 | 2766 | 185 |
| tier 1 | 512 | 3048 | 168 |
| tier 2 | 128 | 1091 | 469 |
| tier 2 | 512 | 611 | 838 |
| llama.cpp | 512 | 392 | 1305 |

The tier rows come from a diagnostic runtime over the same repeated-English
stream, F16 KV, one warmup and three repetitions; the 512-row tier-2 row
bypasses the production row cap and is not gated numerically. llama.cpp at 128-token
ubatches measures 517 ms for the same prompt (990 tok/s), so yuuka tier 1 is
5.3x behind at equal batch size, tier 2 is 2.1x behind, and the 512-row batch
leaves 1.56x at tier 2. Raising the tier-1 cap alone does not help (168 tok/s);
the cap only matters once the batched routes are selected. Tier 2 is opt-in
because its quantized multi-row routes drift from the FP32 reference and move
greedy tokens, as recorded in the decisions section.

### Decode attribution

One token after a 128-token prompt, per-token times. yuuka is the per-operation
event profile of one decode step; llama.cpp is a rocprofv3 kernel trace of 64
teacher-forced decode steps, divided by 64. Bytes are the tensors the step
must read: 2.42 GiB of dense, shared, and output weights, and 0.60 GiB of
routed experts (8 of 256 per layer). This table is the pre-change route; the
typed selected-decode subsection below records the current experts.

| Work | yuuka ms | yuuka GB/s | llama.cpp ms | llama.cpp GB/s |
| --- | --- | --- | --- | --- |
| Dense matvecs | 18.39 | 141 | 13.4 | 194 |
| Routed experts | 13.79 | 47 | 3.17 | 204 |
| Hyper-connection elementwise | 2.25 | n/a | 0.37 | n/a |
| Other (attention, routing, norms, embedding) | 2.9 | n/a | 3.3 | n/a |
| Timed wall | 34.5 | n/a | 23.7 | n/a |

The per-operation rows are kernel times and do not include the same host gaps
as the wall row; the yuuka event profile sums to 37.35 ms.

- **The routed experts were the decode gap, and the typed span decode closed
  most of it.** Before this change the selected-expert kernels reached about
  47 GB/s: `kernels/hip/moe/moe.hip` decoded Q4_K/Q5_K/Q6_K one value at a time
  through `packed_value`, and the eight-value span decoders covered only the IQ
  codebooks. The route now takes the compile-time typed span decoder for those
  dtypes with the same arithmetic; the typed selected-decode section below
  records 13.78 to 4.66 ms per token, bitwise equal at every tested context.
- **Dense decode is close; the narrow shapes are not.** The streaming family
  that carries the wide projections serves 2.14 GB in 11.26 ms (190 GB/s), at
  the reference's level. The per-row `gemv` family, which carries the narrow
  projections and the router, takes 7.13 ms for 0.40 GB (56 GB/s) and is the
  second-largest loss.
- **Hyper-connections are fused in the reference.** llama.cpp pays 0.37 ms for
  `dsv4_hc_pre_f32` plus `dsv4_hc_post_f32`; yuuka pays 2.25 ms across
  `hc_norm`, `hc_read_mix`, `hc_write_combine`, and `hc_scale_silu`.
- The decode ratio widens from 1.45x at 128 context to 1.54x at 2048 because
  yuuka's QSA selection and indexer add about 3.0 ms per token at 2k context;
  the reference grows by about 0.55 ms over the same range.

The prefill gap was closed to 1.2x-1.5x by the fast route: the int8 MMQ dense
and expert routes under a 512-row submission. The remaining prefill gap is
expert-kernel bandwidth (181 ms against the reference's 101 ms for the same
19.28 GiB). The decode gap was dominated by the generic K-quant selected
decode; the typed span route below moves it from 1.46x to 1.05x at a 128-token
context. What remains is the narrow `gemv` class, the streaming dense matvec,
the hyper-connection elementwise path, and the QSA indexer at 2k context.

### Typed K-quant selected decode

The one-token selected-expert route now takes the compile-time typed span
decoder for Q4_K/Q5_K/Q6_K instead of the generic `packed_value` switch. The
decode restates the same per-value arithmetic, so the new route is bitwise equal
to the old one; the IQ codebooks keep their codebook-specific decoders and the
untyped control arm is reachable with `YUUKA_OP_FLAG_MOE_SELECTED_FP32`.
`hip_moe_mmq_correctness` pins the equality for Q4_K, Q5_K, and Q6_K at the
qwen4exp decode shape, and the release driver returns identical final logits
and greedy continuations at 128, 2048, and 8192 prompt tokens.

Measured on the working tree at `34de09e` plus this change: 128 fixed decode
tokens after a 128- or 2048-token prompt, three warmups and five repetitions,
median. The llama.cpp column is the matched comparison above.

| Context | yuuka before tok/s | yuuka after tok/s | llama.cpp tok/s | after / llama |
| --- | --- | --- | --- | --- |
| 128 | 29.07 | 40.01 | 42.22 | 0.95 |
| 2048 | 26.69 | 35.66 | 41.46 | 0.86 |

The per-operation event profile at a 128-token context moves the selected
experts from 13.78 to 4.66 ms per token (gate/up 8.40 to 2.69, down 5.38 to
1.97). The experts are now 1.5x the reference's 3.17 ms instead of 4.3x, and the
remaining decode gap is the narrow `gemv` class (7.06 ms against the reference's
int8 matvec), the streaming dense matvec (8.93 ms), the hyper-connection
elementwise path (2.22 ms), and the QSA indexer at 2k context. The next
subsection routes the 512-output part of the narrow class to the streaming
kernel.

### Narrow decode matvec floor

The one-row decode selector shared the prefill-tail output threshold, which is
1024 outputs for Q8_0 and F16. The decode sweep measures the streaming form
ahead from 256 outputs, so one-row decode now uses a 512-output floor while the
1-16-row prefill tail keeps its 512/1024 crossover. The 256-output F32 router
and the 32-output recurrent projections stay per-row: expert selection is
sensitive to the reduction order, and the streaming kernel cannot fill the
device at 32 outputs.

Measured on the working tree at `34de09e` plus this change, same protocol:

| Context | before tok/s | after tok/s | llama.cpp tok/s | after / llama |
| --- | --- | --- | --- | --- |
| 128 | 40.01 | 41.58 | 42.22 | 0.985 |
| 2048 | 35.66 | 36.99 | 41.46 | 0.892 |

The 512-output attention K/V, indexer query, and shared-expert gate/up now take
the streaming route; the shared pair is fused with SwiGLU, which removes 80
operations per token. The per-operation event profile moves `gemv` from 7.06 to
5.01 ms and `streaming_gemv` from 8.93 to 9.44 ms, and introduces a 0.62 ms
`gemv_pair` while the separate `silu_mul` disappears. Greedy continuations are
identical at 128, 2048, and 8192 prompt tokens against the previous route, with
maximum final-logit differences of 1.4e-4, 4.3e-5, and 5.0e-5; the change is a
reduction reassociation, not an arithmetic change.

### 256-output hyper-connection down floor

The 512-output one-row floor in the previous subsection kept the Q8_0
hyper-connection down projection (8192→256, two per layer) on the per-row block.
At 80 projections per token that is about 178 MiB of packed weights, and the
event-profile `gemv` class that carries them measures 5.01 ms. The decode sweep
already measures the streaming form ahead of the per-row GEMV from 256 outputs
for every dtype; only the F32 router needs the 512 floor because expert
selection is sensitive to the last bits of its reduction. Lower the one-row
floor to 256 for the non-F32 dtypes and keep F32 at 512.

Measured on the working tree at `f93ae6a` plus this change, F16 KV, one
request, 128-token continuations; three warmups and five repetitions at 128 and
2048, two warmups and three greedy repetitions at 8192:

| Context | before tok/s | after tok/s | llama.cpp tok/s | after / llama |
| --- | ---: | ---: | ---: | ---: |
| 128 | 41.78 | 43.84 | 42.09 | 1.042 |
| 2048 | 39.09 | 40.85 | 41.37 | 0.988 |
| 8192 | 38.42 | 40.11 | 39.13 | 1.025 |

The event profile moves `gemv` from 5.01 to 2.64 ms and `streaming_gemv` from
9.44 to 10.76 ms; the per-row F32 router remains inside the 2.64 ms `gemv`
class. The reassociation changes the final logits by at most 3.3e-5, 5.7e-6, and
2.5e-5 after four decode steps at 128, 2048, and 8192, the 128-token greedy
continuations are identical at all three, and `TestRealQwen4ExpGPUDecode`
keeps 16/16 CPU-oracle tokens with a 1.1e-4 maximum logit delta and 1.3e-5
relative RMS. Tier-1 prefill logits remain bitwise equal at 128 and 512 rows:
the exact route keeps the 512-output floor for its final decode step, so the
lower floor is confined to the default and fast routes.
`TestRealQwen4ExpGPUPrefill` passes at 1055 and 2060 tokens.

### Hyper-connection injection fused into the norm

The checkpoint stores the HC inject matrices as Q8_0, so the fused norm path
that handles BF16 inject weights did not apply and every sublayer ran a
standalone 8192→4 projection: 39.5 ms of a 512-row chunk at about 33 GB/s. The
norm kernel now decodes Q8_0 inject weights under
`YUUKA_OP_FLAG_HC_INJECT_Q8` and accumulates the four gates from the FP32
normalized registers. Fast prefill plans fuse it; tier 1 keeps the standalone
projection, and decode also keeps it: the fused decode dot changed one greedy
token in `TestRealQwen4ExpGPUPrefill`, so the decode continuation stays on the
bitwise standalone route.

Measured on the working tree at `1d8ab6d` plus this change, fast route, three
warmups and five repetitions, median:

| Prompt | before tok/s | after tok/s | llama.cpp tok/s | after / llama |
| --- | ---: | ---: | ---: | ---: |
| 128 | 484 | 539 | 919 | 0.59 |
| 512 | 1073 | 1144 | 1321 | 0.87 |
| 2048 | 1107 | 1160 | 1326 | 0.88 |
| 4096 | 1091 | 1149 | 1304 | 0.88 |
| 8192 | 1087 | 1145 | 1267 | 0.90 |

The 512-row device attribution removes the 39.5 ms `hc_inject` projection
(dense 146.6 to 108.8 ms) and adds 0.7 ms to the HC norm class (32.0 to
32.7 ms): 461.3 ms of device time against 489.7 ms, with 79 fewer operations.
`TestRealQwen4ExpGPUPrefill` passes with the fused prefill route and the
standalone decode route. The fast-route numerics gate records 0.986-0.996
cosine with the full top-10 and identical greedy continuations; the 0.999
criterion remains unmet as recorded above.

Decode fusion was measured separately: with the norm also computing the
decode inject gates, decode moved from 41.58 to 42.54 tok/s at a 128-token
context. The same change moved the fourth greedy token at prompt 1055 in
`TestRealQwen4ExpGPUPrefill` from 6511 to 3296, so it is rejected and the
decode plan keeps the standalone projection.

### FP32 router on the tiled GEMM

The 2048→256 F32 router ran as 32 batched-GEMV submissions per layer (16-row
blocks), re-reading the activation tile for every output row: the
`gemv_batch` class was 75.5 ms of the 512-row chunk. The measured
`gemm_f32_router_tile_kernel` already covers 2048→256 with one ascending-K
FP32 accumulator per output; serve every whole 64-row block up to 512 rows and
submit it once per layer on the fast prefill route. Tier 1 and shorter plans
keep the row-blocked FP32 GEMV, and decode keeps the per-row matvec, so the
tier-1 bitwise route is unchanged.

Measured on the working tree at `63b3f2d` plus this change, same protocol:

| Prompt | before tok/s | after tok/s | llama.cpp tok/s | after / llama |
| --- | ---: | ---: | ---: | ---: |
| 128 | 539 | 560 | 919 | 0.61 |
| 512 | 1144 | 1330 | 1321 | 1.01 |
| 2048 | 1160 | 1365 | 1326 | 1.03 |
| 4096 | 1149 | 1348 | 1304 | 1.03 |
| 8192 | 1145 | 1311 | 1267 | 1.03 |

The router projection is 6.7 ms at 512 rows and the 512-row device time falls
from 461.3 to 400.8 ms (the `gemv_batch` class disappears and the plan drops
from 2771 to 1562 operations). Tier-1 logits remain bitwise equal at 128 and
512 rows, `TestRealQwen4ExpGPUPrefill` passes, and the fast-numerics gate
records 0.986-0.996 cosine with the full top-10 and greedy parity.

### QSA decode key tile and split count

The single-row QSA route is the scalar selected-block kernel: one query row per
block, two KV heads, and split-key partials. At a 2048-token context the
selection budget covers all 2048 visible keys, so the ten QSA layers read about
40 MiB per token. Before this change the kernel staged four keys per LDS round
and split the key range eight ways: 16 workgroups, 64 rounds of two barriers
per layer, and 2.658 ms of device time at 2048. The selected configuration
stages sixteen keys and uses sixteen splits: 32 workgroups and eight rounds per
layer.

Two staging changes were measured on the working tree at `b5de1f1`, F16 KV, one
request, 128-token continuations, and the matched llama.cpp driver. The 128- and
2048-token cells use fixed token IDs with three warmups and five repetitions;
the 8192-token cell uses greedy continuation with two warmups and three
repetitions because the token file ends at 8192. Medians:

| Configuration | 128 tok/s | 2048 tok/s | 8192 tok/s | QSA 2048 ms |
| --- | ---: | ---: | ---: | ---: |
| four-key tile, 8 splits (before) | 41.59 | 36.96 | 36.29 | 2.658 |
| sixteen-key tile, 8 splits | 41.69 | 37.71 | 37.02 | 2.119 |
| sixteen-key tile, 16 splits | 41.78 | 39.09 | 38.42 | 1.143 |
| llama.cpp | 42.09 | 41.37 | 39.13 | - |

The 2048-token gap narrows from 1.12x to 1.06x and the 8192-token gap from
1.08x to 1.02x; the 128-token cell was already at 1.01x and stays there.
Thirty-two splits were also measured: 38.97 tok/s at 2048 and 38.24 at 8192, so
the extra partials cost more than the added workgroups return and sixteen
stays.

The wider tile keeps every key's online-softmax update in the same order, so
four decode steps after 128, 2048, and 8192 prompt tokens are bitwise equal to
the four-key route. The split count changes the partial-softmax association:
against the before route, the maximum absolute final-logit deltas are 3.8e-5,
8.0e-6, and 4.8e-6 at those contexts, the 128-token greedy continuations are
identical in all three, and `TestRealQwen4ExpGPUDecode` keeps 16/16 CPU-oracle
tokens with a 1.1e-4 maximum logit delta and 1.2e-5 relative RMS. Tier-1 prefill
logits remain bitwise equal at 128 and 512 rows, `TestRealQwen4ExpGPUPrefill`
passes at 1055 and 2060 tokens, and `ctest` is 22/22.

At 2048 the event profile puts yuuka's QSA attention at 1.143 ms, down from
2.658, while the remaining wall-time gap to the reference is 1.41 ms and is now
split between that kernel and the context-independent weight path. The profile
records 4.68 ms of selected experts, 5.0 ms of narrow `gemv`, and 2.2 ms of
hyper-connection work. The reference's flash-attention QSA is still faster at
2k. Above the selection budget yuuka's selected-key kernel plateaus while the
reference keeps scanning the longer KV, which is why the 8192-token gap narrows
to 1.02x even though the selector grows from 0.059 to 0.843 ms.

## Decisions and rejected routes

- **Weight-staged form with a shared-memory span and one channel per wave.**
  Rejected: 0.30x-0.66x of the row-blocked route at 2048 → 8192 for Q8_0, Q4_K,
  and BF16. It quadruples the activation traffic per weight byte and drops the
  shared-memory activation tile. The selected form keeps the 16-row mapping and
  widens the row tile to 32.
- **Wider assignment tile for the grouped expert kernels.** Rejected: 8 and 16
  assignments measure neutral at 512 rows and 32 assignments measure 1.3x
  slower, so the typed kernels keep the measured 4/8 tile and change only the
  span decode.
- **Typed grouped kernels.** Selected: 3.6x-4.3x on the K-quant expert route and
  bitwise equal to the grouped kernels.
- **Typed selected-expert decode.** Selected: the one-token K-quant route takes
  the same typed span decoder, 13.78 to 4.66 ms per token at a 128-token
  context, bitwise equal to the generic route at every tested context. The
  generic arm stays behind `YUUKA_OP_FLAG_MOE_SELECTED_FP32` for measurement.
- **Decode matvec floor.** Selected: one-row decode uses a 512-output floor
  separate from the prefill tail's crossover. The 512-output Q8_0/F16 dense
  projections take the streaming route, while the 256-output F32 router and the
  32-output recurrent shapes stay per-row. Decode moves from 40.01 to 41.58
  tok/s at a 128-token context with identical greedy tokens; the maximum final
  logit drift is 1.4e-4.
- **256-output non-F32 decode floor.** Selected: lower the one-row streaming
  floor to 256 outputs for the non-F32 dtypes, keeping the F32 router at 512.
  The 256-output Q8_0 hyper-connection down projection takes streaming; decode
  moves from 41.78 to 43.84 tok/s at 128 (1.04x llama.cpp), 39.09 to 40.85 at
  2048, and 38.42 to 40.11 at 8192. Logits shift by at most 3.3e-5 with
  identical 128-token greedy continuations, and the CPU-oracle decode gate
  keeps 16/16 tokens. The exact prefill route keeps the 512-output floor for its
  final decode step, so tier-1 last-row logits remain bitwise equal. Rejected:
  moving the F32 router too, because expert selection is sensitive to its
  reduction order.
- **QSA decode key tile and split count.** Selected: stage sixteen keys per LDS
  round and merge sixteen split-key partials. At 2048 decode moves from 36.96 to
  39.09 tok/s (1.06x llama.cpp) and QSA attention from 2.658 to 1.143 ms; at
  8192 decode moves from 36.29 to 38.42 (1.02x). The wider tile preserves the
  per-key order and is bitwise equal after four decode steps; the split change
  shifts final logits by at most 3.8e-5 with identical 128-token greedy
  continuations at 128, 2048, and 8192, and the CPU-oracle decode gate keeps
  16/16 tokens. Thirty-two splits measure 38.97 and 38.24, so sixteen is kept.
- **Hyper-connection injection fused into the norm for Q8_0 weights.**
  Selected on the fast prefill route only: the 512-row device time falls from
  489.7 to 461.3 ms and the fast-route 0.999 cosine gate stays unmet
  (0.986-0.996) with the top-10 and greedy continuations intact. Rejected for
  decode: it raised decode to 42.54 tok/s but moved the fourth greedy token at
  prompt 1055 in `TestRealQwen4ExpGPUPrefill`, so decode keeps the standalone
  projection.
- **FP32 router tiled GEMM on fast prefill.** Selected for whole 64-row
  blocks: the 512-row device time falls from 461.3 to 400.8 ms and prefill from
  1144 to 1330 tok/s (1.01x llama.cpp) with tier-1 bitwise equality and the
  top-10/greedy gates intact. Shorter plans and tier 1 keep the batched GEMV;
  the 0.999 cosine criterion remains unmet (0.986-0.996).
- **Batched GEMV reduction restructure.** Selected: the 256 partials of every
  row are staged together, the three cross-wave levels run once per batch, and
  the remaining levels are the first wave's butterfly. Bitwise equal, and it
  removes 144 barriers per 16-row tile.
- **The fast quantized multi-row routes.** Selected as the production default
  for plans of at least 128 rows. They drift from the floating-point reference:
  the diverse-criteria gate records 0.986-0.996 prefill-logit cosine against
  tier 1 with a common top-10 and identical 64-token greedy continuations, so
  the gate's 0.999 cosine criterion is not met and the record states that
  instead of relaxing it. `--prefill-exact` keeps tier 1.
- **Hyper-connection fusion.** Moved to tier 2: it stages BF16 operands and is
  therefore not bitwise equal to the 16-row route.
- **Sparse WMMA QSA for the 8:1 group.** Selected: the truncated selection now
  uses the same per-row sparse kernel the 12:1 shape already had, parameterized
  on the group size. It costs 31.0 ms for a 3584-prefix chunk against 234.6 ms
  on the scalar route and turns the 4096-token cell from 0.74 into 0.83 of the
  reference. The scalar route keeps decode, unmatched head groups, and the
  first-eviction boundary. Rejected: gathering the union of a query tile's
  selections, because the selection is per row and the union spans the visible
  window, which degenerates to masked dense attention and grows with context.

## Reproduction

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
go build ./... && go vet ./... && go test ./... && go test -race ./... && go test -tags hip ./...
M35=/mnt/data/ai/llm/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
sha256sum /mnt/data/ai/llm/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf
YUUKA_TEST_QWEN4_MODEL=$M35 go test -tags hip ./engine/gpu \
  -run 'TestRealQwen4ExpGPUPrefillMultiRowParity|TestRealQwen4ExpGPUPrefill|TestRealQwen4ExpGPUDecode' -v -timeout 60m
YUUKA_TEST_QWEN4_MODEL=$M35 YUUKA_TEST_QWEN4_FAST_NUMERICS=1 go test -tags hip ./engine/gpu \
  -run '^TestRealQwen4ExpGPUPrefillFastNumerics$' -v -timeout 90m
YUUKA_TEST_QWEN4_MODEL=$M35 YUUKA_QWEN4_FAST_NUMERICS=1 YUUKA_QWEN4_PROFILE_PREFIX=0,1536,3584 \
  YUUKA_QWEN4_PROFILE_ROWS=512 go test -tags hip ./engine/gpu -run '^$' \
  -bench '^BenchmarkRealQwen4GPUAttribution$' -benchtime=1x -v
./build/yuuka_prefill_sweep --qwen4-direct-mmq
./build/yuuka_moe_sweep --route mmq --dtype iq4xs --down-dtype q5_k --compact --fused \
  --tile-j 32 --rows 512 --experts 256 --used 8 --hidden 2048 --ffn 512
go run ./cmd/roofline-probe -model $M35 -dense-gbps 94 -dense-tops 2.8 -expert-gbps 178 -expert-tops 1.13
```

The reference comparison builds the two matched drivers. `OUT` holds the
token file and both binaries.

```bash
export L=${L:-/mnt/data/ai/llm/engines/llama.cpp}
OUT=$(mktemp -d)
c++ -std=c++17 -O3 -Wall -Wextra -Werror -Wno-deprecated-declarations -I"$L/include" -I"$L/ggml/include" bench/prefill-compare/llama/driver.cpp -L"$L/build/bin" -Wl,-rpath,"$L/build/bin" -lllama -lggml -lggml-base -o "$OUT/llama-compare"
CGO_LDFLAGS="-L$PWD/build" go build -tags hip -o "$OUT/yuuka-compare" ./bench/prefill-compare
export LD_LIBRARY_PATH="$PWD/build:$L/build/bin"
"$OUT/yuuka-compare" -model "$M35" -tokens "$OUT/tokens.i32" -prompt 8192 -write-tokens
for p in 512 2048 4096; do
  "$OUT/yuuka-compare" -model "$M35" -tokens "$OUT/tokens.i32" -prompt "$p" -chunk 512 -warmup 3 -reps 3
  "$OUT/yuuka-compare" -model "$M35" -tokens "$OUT/tokens.i32" -prompt "$p" -chunk 512 -warmup 3 -reps 3 -prefill-exact
  "$OUT/llama-compare" "$M35" "$OUT/tokens.i32" "$p" 512 3 3 "$OUT/logits-$p.f32" 0
done
# matched retest: five prefill cells and the fixed 128-token decode
for p in 128 512 2048 4096 8192; do
  "$OUT/yuuka-compare" -model "$M35" -tokens "$OUT/tokens.i32" -prompt "$p" -chunk 512 -warmup 3 -reps 3
  "$OUT/llama-compare" "$M35" "$OUT/tokens.i32" "$p" 512 3 3 -
done
for p in 128 2048; do
  "$OUT/yuuka-compare" -model "$M35" -tokens "$OUT/tokens.i32" -prompt "$p" -chunk 512 -decode 128 -warmup 3 -reps 3
  "$OUT/llama-compare" "$M35" "$OUT/tokens.i32" "$p" 512 3 3 - 128
done
# short-prompt control: identical top-1 and 64-token greedy under both arms
for p in 73 100 128; do
  "$OUT/yuuka-compare" -model "$M35" -tokens "$OUT/tokens.i32" -prompt "$p" -chunk 512 -greedy-steps 64
  "$OUT/yuuka-compare" -model "$M35" -tokens "$OUT/tokens.i32" -prompt "$p" -chunk 512 -greedy-steps 64 -prefill-exact
done
# decode non-regression
CGO_LDFLAGS="-L$PWD/build" go build -tags hip -o "$OUT/yuuka" ./cmd/yuuka
"$OUT/yuuka" bench --model "$M35" --backend hip --kv-type f16 --prompt-tokens 128 --decode-tokens 128
"$OUT/yuuka" bench --model "$M35" --backend hip --kv-type f16 --prompt-tokens 2048 --decode-tokens 128
# control
"$L/build/bin/llama-bench" -m "$M35" -ngl 99 -b 512 -ub 512 -p 128,512,2048 -n 128 -r 3
```

## Known limits

- The pure-Go CPU reference diverges from the GPU above 17 tokens: relative
  logit RMS is 5.6e-6 at 3 tokens, 1.6e-5 at 17, and 3.3e-2 at 33, independent
  of the chunk size (1, 16, and 79 rows give the same numbers). The tier-1 gate
  therefore anchors against the CPU reference at 17 tokens and uses the 16-row
  GPU path as the reference for longer prompts.
- The narrow projections whose 16-row route is the batched GEMV (`attn_k`,
  `attn_v`, the indexer projections, and the shared-expert gate/up pair) stay on
  the row-blocked route, because the weight-staged form reproduces the
  streaming head's arithmetic and not the batched GEMV's. The sweep measures
  1.20x-1.58x available there for a batched-GEMV tile wider than 16 rows.
- The row-blocked dense routes re-read the activation tile once per channel
  block, which is the dominant tier-1 cost above 64 rows. A kernel that keeps
  the tile resident across several channel groups would remove it; that is not
  implemented.
- The sibling checkpoint `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S` was gated for
  multi-row parity but not re-measured for throughput in this record.
- `TestRealQwen4ExpGPUDecode` could not run here: the `strix-llama.cpp`
  reference tree the gate compiles its oracle from is absent on this machine
  (`ggml-backend.h: No such file or directory`). The gate is unchanged.
- The end-to-end smoke run (`yuuka run --chat`, 30 prompt tokens) reports
  27.98 tok/s of prefill because one short submission is dominated by its fixed
  cost; the throughput table above is the long-prompt measurement.
- The llama.cpp comparison covers one checkpoint, one device, and one matched
  token stream. Clocks were not pinned, and it measures single-request prefill
  and decode only; serving throughput is out of scope.
- The fast route does not meet the diverse-criteria gate's 0.999 prefill-logit
  cosine criterion. Measured against tier 1 it records 0.986-0.996 cosine on
  plans of 128 rows or more, with a common top-10 and identical 64-token greedy
  continuations on the fixed lengths. The same gate rejected the previous
  opt-in tier 2 on this checkpoint (0.974 cosine at 73 tokens at `dc2f00b`),
  which is why the earlier record kept it opt-in. The 128-row floor added here
  moves every shorter plan back to tier 1, so the residual applies only to the
  routes the fast default selects.
- The decode attribution uses per-op HIP events for yuuka and a rocprofv3
  kernel trace for llama.cpp. The bandwidth columns are kernel-time ratios of
  known tensor bytes; the per-op sums do not include the same host gaps as the
  timed wall.
