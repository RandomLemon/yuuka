# Prefill optimization follow-up

[Back to the benchmark release record](../../qwen3.8_flash_next_iq3_s.md#prefill-optimization-follow-up), which owns the shared environment and protocol.

The 2026-11-30 follow-up used the same two model shards, raw token stream,
gfx1151 container, ROCm 10.1.0, HIP 7.16.26385, Linux
`7.0.14-28-pve`, Go 1.24.4, and strix commit listed above.
The optimized runtime was
`282b6f0424d7c832997e89425df9ef53b47e9122`, and the release
control is recorded in `f4c0d046ffc271df4ddc603fb32d6e5b51428644`.
GPU DPM was `auto` and the CPU governor was `performance`.
The timed requests used F16 main KV, a 512-row chunk cap, one warmup, and the
median of three repetitions. Each repetition resets the request and times 64
greedy decode submissions separately from prefill. Only one benchmark process
used the GPU at a time.

### Matched prompt throughput

The strix runs at 128, 512, 2048, and 8192 tokens were repeated for this
report. The six irregular lengths reuse the prior reference runs on the
same token IDs and strix revision. The optimized runtime matches all 64
greedy output IDs and the final argmax against both strix and the P3
control at all ten lengths.

| Prompt tokens | P3 prefill, tok/s | Optimized prefill, tok/s | Strix prefill, tok/s | Optimized decode, tok/s | Strix decode, tok/s | Optimized TTFT, ms | Strix TTFT, ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 73 | 268.42 | 282.82 | 287.97 | 23.87 | 25.71 | 258.33 | 253.55 |
| 128 | 418.01 | 464.28 | 414.00 | 23.82 | 25.91 | 275.91 | 309.24 |
| 347 | 514.64 | 573.50 | 689.85 | 23.68 | 25.79 | 605.27 | 503.07 |
| 512 | 581.24 | 633.08 | 806.95 | 23.54 | 25.87 | 808.96 | 634.55 |
| 513 | 540.61 | 578.93 | 768.99 | 23.52 | 25.87 | 886.34 | 667.16 |
| 1337 | 552.85 | 588.70 | 774.15 | 22.82 | 25.72 | 2271.31 | 1727.12 |
| 2048 | 558.36 | 599.10 | 773.57 | 21.89 | 24.20 | 3418.70 | 2647.53 |
| 2113 | 540.25 | 573.62 | 724.09 | 21.87 | 24.34 | 3683.80 | 2918.19 |
| 4127 | 524.54 | 551.79 | 728.13 | 21.69 | 24.03 | 7479.50 | 5668.01 |
| 8192 | 516.88 | 562.44 | 693.91 | 21.67 | 24.17 | 14565.37 | 11805.67 |

The optimized prefill is 8.9% faster at 512 tokens and 8.8% faster at
8192 tokens than the P3 control. The observed rates of 633 and 562 tok/s
remain below the projected ranges of 680–800 and 640–740 tok/s,
respectively.

The graph runs matched the direct greedy IDs and final argmax. At 512 and
8192 tokens, graph prefill measured 632.56 and 542.69 tok/s, and graph
decode measured 23.50 and 21.70 tok/s, respectively.

### Device attribution

The benchmarks profile a warmed 512-row chunk with a HIP event around each
operation. The historical release profile appears first. The sparse QSA
control is `b73ccbd097b55821cf7d69a8394fdf1959af97a5`, which precedes
the HC and expert fusion changes.

| 512-row metric | Release baseline | Sparse QSA control | HC and fused MoE |
| --- | ---: | ---: | ---: |
| Profiled operations | 3216 | 2015 | 1968 |
| Dense GEMM, ms | 533.29 | 242.17 | 245.26 |
| Batched GEMV, ms | 196.43 | 0 | 0 |
| Routed gate/up MMQ, ms | 297.38 | 293.68 | 268.81 |
| Standalone SwiGLU Q8_1, ms | — | 5.73 | 0 |
| Routed down MMQ, ms | 159.87 | 139.28 | 156.06 |
| QSA attention at position zero, ms | 60.70 | 8.85 | 9.60 |
| Hyper-connections, ms | 65.84 | 69.47 | 55.31 |
| Sum of device intervals, ms | 1399.22 | 841.35 | 822.70 |
| Profiled wall, ms | 1412.61 | 849.21 | 831.15 |

At an 8192-token context, the final 512-row chunk spends 56.24 ms in QSA
attention. The fused plan removes 47 standalone SwiGLU quantizations.
The summed gate/up and quantization interval falls
10.2% against the sparse QSA control. The separate uninstrumented crop
median on the attribution prompt was 841.54 ms against 831.89 ms in the
control. The matched prompt throughput section uses a different prompt corpus.

HC time falls 20.4% against the sparse QSA control but remains 20.31 ms
above the 35 ms target. The first vector RMSNorm tree changed greedy output
on the 73-token prompt. The retained tree preserves the scalar evaluation
order. A bulk fast-exponential read-mix and a row-wide write-combine were
also tested. Neither produced a sufficient gain, so the final kernels use
the original gate arithmetic.

### Fused expert dispatch

The sweep uses the compact 512-expert, top-10 shape with 2560 hidden
channels and a 640-channel routed FFN. `gate_up_ms` now includes the
standalone SwiGLU Q8_1 pass when present. The total is the median of 20
submissions after three warmups.

| Gate/up and down dtypes | J | 512 rows, split / fused ms | 1024 rows, split / fused ms | 2048 rows, split / fused ms |
| --- | ---: | ---: | ---: | ---: |
| IQ2_S / IQ4_NL | 32 | 13.55 / 25.18 | 16.15 / 28.32 | 30.34 / 51.99 |
| IQ3_XXS / IQ4_NL | 16 | 11.19 / 9.83 | 19.21 / 16.82 | 33.47 / 29.03 |
| IQ3_XXS / IQ4_NL | 32 | 12.66 / 11.87 | 14.93 / 14.09 | 28.17 / 26.32 |
| IQ3_XXS / IQ4_NL | 64 | 19.09 / 25.48 | 19.98 / 27.47 | 24.82 / 31.66 |
| IQ4_XS / Q2_0 | 16 | 10.81 / 9.91 | 19.62 / 17.39 | 34.73 / 29.88 |
| IQ4_XS / Q2_0 | 32 | 13.01 / 13.09 | 15.18 / 14.85 | 29.28 / 28.35 |
| IQ4_XS / Q2_0 | 64 | 18.66 / 29.28 | 19.89 / 31.27 | 24.77 / 36.48 |

The native gfx1151 WMMA operand layout reduced gate/up time for the
16-assignment variants compared with the initial fused implementation.
After auditing the real model, the same layout was applied to IQ3_S and
IQ2_S alongside IQ3_XXS. All 47 layers use fusion and 16-assignment tiles
in the 512-row profile. The 32-assignment IQ2_S/IQ4_NL synthetic cell at
1024 rows took 28.32 ms fused versus 16.15 ms split, so it uses split.
The emitted gfx1151 code objects report 175–224 VGPR spills for fused
J=64 gate/up on IQ3_XXS, IQ4_XS, IQ4_NL, and Q2_0, versus zero in the
corresponding split projections. The J=32 IQ2_S variant reports 135
spills. The planner keeps split at J=64 and larger.

### Serving prefix-cache TTFT

The same 576-token prompt protocol uses a 512-token prefix hit, 16 generated
tokens, graph replay, and one untimed plus three timed trials.
Each row reports the metrics from the trial with median TTFT.

| Mode | TTFT, ms | Queue, ms | Prefill, ms | Decode, ms | Peak / retained KV pages |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold | 1102.644 | 0.001883 | 1092.162 | 641.945 | 37 / 36 |
| Prefix hit | 260.179 | 0.002014 | 249.359 | 642.718 | 37 / 36 |

### Verification

The clean gfx1151 Release build produced no warnings and all 16 CTests
passed. The Qwen4 real-model decode gate matched 220/220 CPU argmax
results, reproduced the 16 reference greedy tokens, and produced bitwise
equal direct and graph logits. The prefill gate matched the tested chunk
sizes, including the 1024-row case, and the final-layer crop logit delta
was zero.

Go build, vet, and uncached race tests passed with and without HIP. The
fixture-backed Qwen3.5 and Qwen3.6 checks passed two CPU and 23 GPU tests
and subtests with zero skips. The HIP CLI smoke with `--chat --graph`
returned `4` and ended with a stop token.

