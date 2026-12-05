# Qwen4-35B-A3B (qwen4exp) benchmark

Objective and status: raise `qwen4exp` prefill throughput on gfx1151 from the
16-row submission toward the device roofline without weakening a parity gate.
Measured 2026-12-05 on the working tree at commit `5108ce9` plus the changes of
this record. Tier 1 (the default) keeps the arithmetic of the 16-row submission
at every row count and reaches 177 tok/s at 128 rows against 74 tok/s before the
change; tier 2 (`Options.PrefillFastNumerics`) is opt-in and gated separately.
Sections marked *historical* record the pre-change state.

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
| Commit | `5108ce92ffe2a8d12b447e6189e947cc0e418389` plus the uncommitted changes of this record |
| Reference implementation | none in this record; the CPU reference is the pure-Go `model/qwen4exp` forward |
| Sampling | greedy |
| KV format | F16 |
| Prefill chunk | 128 (production cap), 16 (reference path) |
| Warmup / repetitions / statistic | 1 warmup, 1 timed repetition in the attribution bench; 2 warmups and 5 repetitions in `prefill-compare` |
| Concurrency | 1 |
| Prompt set / token stream | `YUUKA_QWEN4_PROFILE_TOKENS` when set, otherwise a repeated English passage |

## Correctness gates

| Gate | Command | Result |
| --- | --- | --- |
| Native kernels | `ctest --test-dir build --output-on-failure` | 22/22 pass, including `hip_lm_head_ws_correctness` and `hip_moe_grouped_ws_correctness` |
| Weight-staged head parity | `build/yuuka_hip_lm_head_ws_test` | bitwise equal to `ceil(rows/16)` submissions of the 16-row form for 11 dtypes at 16, 17, 32, 64, 128, and 512 rows |
| Typed grouped MoE parity | `build/yuuka_hip_moe_grouped_ws_test` | bitwise equal to the grouped kernels for Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, and BF16 at 16, 64, and 512 rows |
| Batched GEMV reduction | throwaway dump harness over 11 shapes x 3 batch sizes | 0 differing floats of 71,120 after the reduction restructure |
| Go | `go build ./... && go vet ./... && go test ./... && go test -tags hip ./...` | pass |
| Tier-1 multi-row parity | `YUUKA_TEST_QWEN4_MODEL=$M35 go test -tags hip ./engine/gpu -run TestRealQwen4ExpGPUPrefillMultiRowParity -v` | see below |
| Tier-2 gate | `YUUKA_TEST_QWEN4_FAST_NUMERICS=1` | opt-in, not run in this record |
| Real-model prefill | `YUUKA_TEST_QWEN4_MODEL=$M35 go test -tags hip ./engine/gpu -run 'TestRealQwen4ExpGPUPrefill$'` | pass; 79, 1055, and 2060 tokens at 1, 17, 128, 256, 512, and 1024 rows agree on greedy tokens |
| End-to-end smoke | `/tmp/yuuka run --model $M35 --chat --prompt "用一句话说明法国的首都。" --ctx 1024 --backend hip --max-tokens 32 --temperature 0` | coherent answer, `finish=stop` |

## End-to-end throughput

`bench/prefill-compare` on a 2048-token prompt, F16 KV, no decode, warmup 2,
repetitions 5 (3 at 16 rows), median sample:

| Chunk | Median ms | tok/s | Top-1 |
| --- | --- | --- | --- |
| 16 | 13533.8 | 151 | 5388 |
| 128 | 10941.4 | 187 | 5388 |

*Historical*: the same prompt at the 16-row cap measured 74 tok/s. The typed
grouped kernels and the batched-GEMV reduction account for the 16-row gain; the
raised cap and the two-slot staging pipeline add the rest.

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
| Two-row sparse-QSA union | `union4_ratio` mean 0.219 (p10 0.194, p90 0.244) at prefix 2048 and 512 rows; `qsa_attention` is 0.25% of chunk device time, so a union kernel saves under 0.1% | not implemented |
| Prefill HIP-graph capture | 4991 operations at 128 rows; wall 721.7 ms against 704.1 ms of device time is 2.4% of host overhead | not implemented, the trigger is 10% |

## Acceptance

The measured tier-1 throughput at the production cap is 187 tok/s against the
267.8 tok/s roofline of the row table, which is 70%. The row table's own `R*` is
64; the production cap is 128 because the measured sweep peaks there. The
roofline omits the activation re-reads of the row-blocked routes, which the
measured dense family serves at about 370 GB/s, so the residual gap is kernel
efficiency in the dense projections and not scheduling.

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
- **Batched GEMV reduction restructure.** Selected: the 256 partials of every
  row are staged together, the three cross-wave levels run once per batch, and
  the remaining levels are the first wave's butterfly. Bitwise equal, and it
  removes 144 barriers per 16-row tile.
- **Tier-2 quantized multi-row routes.** Not selected as the default: they drift
  from the FP32 reference. They stay reachable through
  `Options.PrefillFastNumerics`.
- **Hyper-connection fusion.** Moved to tier 2: it stages BF16 operands and is
  therefore not bitwise equal to the 16-row route.

## Reproduction

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
go build ./... && go vet ./... && go test ./... && go test -tags hip ./...
M35=/mnt/data/ai/llm/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
YUUKA_TEST_QWEN4_MODEL=$M35 go test -tags hip ./engine/gpu \
  -run 'TestRealQwen4ExpGPUPrefillMultiRowParity|TestRealQwen4ExpGPUPrefill|TestRealQwen4ExpGPUDecode' -v -timeout 60m
YUUKA_TEST_QWEN4_MODEL=$M35 YUUKA_QWEN4_PROFILE_PREFIX=0 YUUKA_QWEN4_PROFILE_ROWS=128 \
  go test -tags hip ./engine/gpu -run '^$' -bench '^BenchmarkRealQwen4GPUAttribution$' -benchtime=1x -v
go run ./cmd/roofline-probe -model $M35 -dense-gbps 94 -dense-tops 2.8 -expert-gbps 178 -expert-tops 1.13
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
