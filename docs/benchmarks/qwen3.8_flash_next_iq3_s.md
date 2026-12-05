# Qwen3.8-Flash-Next (qwen4exp) benchmark

This report measures `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`
and `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf` on gfx1151.
The release run on 2026-11-30 used runtime commit
`c093fe509ff513c9962ab79126d70f9820829dbe` and passed the native, CPU
alignment, GPU decode, chunked prefill, and serving gates. The comparison and
attributions use the runners shipped with this report and the same runtime.
The assignment table records the calibration run that selected the dispatch
used in the release run.

> The throughput numbers below predate the `qwen4exp` prefill row cap. Chunked
> prefill now submits at most 16 rows per call because the quantized multi-row
> routes drift from the FP32 reference on both qwen4exp checkpoints; see
> [kernels.md](../kernels.md). Prefill throughput and TTFT from this report are
> therefore not comparable with the current runtime.

In the [December 5 full prefill run](#single-yuuka-round-against-the-historical-strix-baseline),
`ff6e5f2` reached 1.10× historical strix throughput on all four diverse
prompts below 8192 tokens and 1.15× on six of nine at or above 8192.
The median ratio across the nine long prompts was 1.1579×. All four
lengths from 32768 through 65536 cleared 1.15×, including both partial
chunks. A [three-length experimental retest](#experimental-prefill-wait-on-the-three-long-prompts-below-target)
cleared two of the three remaining lengths.

## Environment and protocol

| Field | Value |
| --- | --- |
| Date | 2026-11-30, Asia/Shanghai |
| Model | `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` and `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf` |
| Model SHA-256 | Shard 1 `4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3` and shard 2 `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113` |
| Model size | 54,817,524,224 and 28,800,138,432 bytes (83,617,662,656 bytes total, 77.88 GiB), 176.94 B parameters reported by strix-llama.cpp |
| Architecture | `qwen4exp` with 48 layers (36 GDN, 12 QSA), 4 HC streams, PLE at layer 1, 512 routed experts at top-10, routed and shared FFN width 640 |
| Quantization | GSQ-RCO-IQ3_S with BF16 HC, router and indexer projections, IQ4_XS token embedding, IQ4_NL PLE, Q6_K output. Tensor counts are F32 292, F16 1, BF16 484, Q8_0 1, Q4_K 47, Q5_K 35, Q6_K 129, IQ2_S 40, IQ3_XXS 34, IQ3_S 20, IQ4_NL 87, IQ4_XS 45, Q2_0 9 |
| Tokenizer / chat template | GGUF-embedded Qwen BPE and chat template, raw token inputs in the release comparison |
| Device | AMD Radeon 8060S Graphics, gfx1151, 40 CUs, 122,880 MiB reported VRAM |
| ROCm / HIP | ROCm 10.1.0, HIP 7.16.26385, AMD Clang 24.0.0git, rocBLAS 5.7, rocWMMA 2.2.1 |
| Host | AI container, AMD Ryzen AI MAX+ 395 with Radeon 8060S, 32 threads, 122,880,000 KiB Linux MemTotal |
| Kernel / driver / firmware | Linux `7.0.14-28-pve`, amdgpu. Firmware revision unavailable in the container |
| Power / thermal | GPU DPM `auto`, CPU governor `performance`, 52 °C at session start. Clocks left at host defaults |
| Go | go1.24.4, `-tags hip` |
| Commit | `c093fe509ff513c9962ab79126d70f9820829dbe` |
| Reference implementation | `strix-llama.cpp` `ee30b949e8bf9827b06cc4de925c040b91045c56`, Release, `GGML_HIP=ON`, `GGML_HIP_GRAPHS=ON`, `GPU_TARGETS=gfx1151`. The driver sets 99 GPU layers and 512 logical and physical batch rows |
| Sampling | Argmax, temperature zero, 64 timed single-token decode submissions per request |
| KV format | F16 main KV on both engines |
| Prefill chunk | Cap of 512 rows. The last chunk uses the remainder |
| Warmup / repetitions / statistic | One warmup and three timed repetitions per engine and length, reported as medians |
| Concurrency | One request, one active GPU process, cache and profiling disabled in the release timing |
| Prompt token stream | Leading 128, 512, 2048, or 8192 tokens of the fixed English corpus in `bench/prefill-compare`. The full little-endian stream hashes to `e613216db780a72fdbe796b31c63b4afabf273199dbc67f799b5c082d18e3e30` |

The comparison includes host-visible logits. TTFT is the time from the start
of prefill to the first host argmax. The decode interval starts after that
argmax and covers 64 single-token submissions and the intervening samples.
Yuuka checks sampled logit rows for finite values during argmax. The reference
driver uses its C++ argmax and checks the final logit row for finite values.
The logical capacities are 192, 576, 2112, and 8256 positions. Yuuka allocates
those capacities in 16-token pages. Strix aligns its physical contexts to
256, 768, 2304, and 8448 positions, respectively. In the 128-token case,
strix caps both batch settings at 192 and executes the same 128 prompt rows.
Each repetition resets the request state. The graph series requires actual
HIP Graph activation. The peak RSS is Linux `ru_maxrss` (the process
`VmHWM` high-water mark). Container `MemAvailable` is sampled every 250 ms
from process launch through cleanup.

## Correctness gates

| Check | Observed result |
| --- | --- |
| Release gfx1151 CMake build and `ctest --test-dir build --output-on-failure` | No compiler warnings. 16/16 passed |
| `go build ./...` and `go build -tags hip ./...` | Passed |
| `go vet ./...` and `go vet -tags hip ./...` | Passed |
| `go test ./...`, `go test -race ./...` and `go test -race -tags hip ./...` with default fixture settings | Passed |
| `TestRealQwen4ExpCPUAlignment`, native CPU oracle | Top-1 220/220, max logit delta 2.55269, logit relative RMS 0.159966, max layer relative RMS 0.369113 |
| `TestRealQwen4ExpCPUAlignment`, FP32-product CPU oracle | Top-1 220/220, max logit delta 0.000283241, logit relative RMS 1.66055e-05, max layer relative RMS 4.2483e-05 |
| `TestRealQwen4ExpGPUDecode` | Top-1 220/220, max logit delta 0.000458241, logit relative RMS 2.72291e-05, max layer relative RMS 6.24981e-05, 16/16 exact native-oracle greedy tokens and bitwise direct/graph logits |
| `TestRealQwen4ExpGPUPrefill` | Identical greedy continuation at 79 tokens across chunks 1/17/128/512, at 1055 across 1/512/1024, and at 2060 across 256/512 after sparse eviction. Precision-matched crop logit delta 0. Final MemAvailable 111.14 GiB |
| `TestQwen4CPUServing`, `TestQwen4GPUServing` and `TestQwen4ServerChatCompletionsAndStream` | Interleaving, prefix forks, cancellation and repeated allocations passed. Health, chat, both model stop IDs, custom stop ID and SSE passed |
| Fixture-enabled HIP regression with the Phase 4 controls | 280 tests and subtests passed across the five packages in Reproduction. Zero failures and skips |
| Fixture-enabled HIP race regression with the Phase 4 controls | 477 unique tests and subtests passed across the initial and resumed invocations. Zero skips and no unresolved failures |
| Qwen3.6-35B-A3B fixture-backed controls | CPU and HIP golden generation passed. HIP chunked prefill, long prefill continuation, MMQ/Q8, and the frozen Phase 4 decode rows at 512, 2048, and 8192 positions passed |
| Qwen3.5-4B narrow Q8 at 128/129/511/512/1024/2048 rows, Phase 4 control | Maximum logit difference 0 in all six cases, with matching greedy continuations |

The CPU and GPU traces use raw IDs `[248044, 9707, 1917]`. The native CPU
oracle uses GGML's packed products. The second CPU oracle evaluates the
same graph with FP32 products. The prefill comparison exercises EOT tokens
and incomplete QSA groups across chunks. Its crop control uses identical
one-row query and FFN operators for every row.

The initial fixture-enabled race invocation reached its 45-minute package
timeout in `TestGPUShortFP16PrefillMatchesCPU/17`. All other packages finished
successfully. A second invocation used the same fixtures and a 90-minute
timeout for the remaining 36 GPU tests. The combined passing results cover
every test and subtest from the fixture-enabled HIP regression.

The historical narrow Q8 control at `ba37822` reports maximum logit
differences of `4.41074e-06` through `5.24521e-06` against both the
accepted Phase 4 tree and the measured runtime. That historical comparison
fails its zero bound in both trees. The regression against the accepted
Phase 4 runtime uses the same zero bound.

## Matched release comparison

### Prefill and time to first token

| Prompt tokens | yuuka direct, tok/s | yuuka graph, tok/s | strix, tok/s | Direct / strix | yuuka direct TTFT, ms | yuuka graph TTFT, ms | strix TTFT, ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 243.77 | 243.91 | 415.32 | 0.587 | 525.28 | 524.98 | 308.26 |
| 512 | 376.81 | 368.77 | 811.49 | 0.464 | 1358.98 | 1388.63 | 631.00 |
| 2048 | 331.15 | 326.99 | 810.01 | 0.409 | 6184.65 | 6263.48 | 2528.43 |
| 8192 | 285.23 | 281.09 | 732.15 | 0.390 | 28721.19 | 29143.64 | 11189.03 |

### Decode and process memory

| Prompt tokens | yuuka direct, tok/s | yuuka graph, tok/s | strix, tok/s | Direct / strix | Graph / strix |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 23.940 | 23.893 | 25.916 | 0.924 | 0.922 |
| 512 | 23.471 | 23.432 | 25.802 | 0.910 | 0.908 |
| 2048 | 21.350 | 21.329 | 24.263 | 0.880 | 0.879 |
| 8192 | 21.283 | 21.262 | 24.196 | 0.880 | 0.879 |

| Prompt tokens | yuuka direct VmHWM / min available, GiB | yuuka graph VmHWM / min available, GiB | strix VmHWM / min available, GiB |
| ---: | ---: | ---: | ---: |
| 128 | 50.05 / 106.33 | 49.67 / 110.60 | 27.79 / 84.04 |
| 512 | 50.56 / 106.75 | 50.67 / 110.80 | 27.83 / 84.00 |
| 2048 | 50.78 / 106.90 | 49.72 / 109.19 | 27.89 / 83.94 |
| 8192 | 50.95 / 105.92 | 49.73 / 110.50 | 27.90 / 83.94 |

The last reported greedy stream matches all 64 IDs across both yuuka routes
and strix at every prompt length. In this workload strix also leads throughput
at every length. The graph variant changes yuuka decode throughput by less
than 0.3% in the warm series.

The reference loader reports 49/49 offloaded layers including the output
layer and a 51,945.51 MiB ROCm0 model buffer. It places
`per_layer_token_embd.weight` in the 27,465.95 MiB CPU model buffer because
its preferred ROCm_Host buffer cannot serve this IQ4_NL tensor. A separate
322.07 MiB model buffer uses ROCm_Host memory. Yuuka keeps PLE in the
GGUF's host mapping and stages its selected packed rows to the device.
The RSS and `MemAvailable` columns capture these allocation and mapping
differences during load and inference.

## Prefill attribution

One final chunk at position zero after warmup, with a HIP event around each
operation. Shares are relative to the summed operation times, including the
operations outside this table. Dense GEMM includes the fused SwiGLU GEMM.
The timings diagnose device work under instrumentation.

| Operator group | 128 rows, ms | Share | 512 rows, ms | Share |
| --- | ---: | ---: | ---: | ---: |
| Dense GEMM | 278.1820 | 51.50% | 533.2945 | 38.11% |
| Batched GEMV | 46.2418 | 8.56% | 196.4346 | 14.04% |
| `moe_gate_up_mmq` | 120.5689 | 22.32% | 297.3846 | 21.25% |
| `moe_down_mmq` | 54.3100 | 10.05% | 159.8741 | 11.43% |
| `recurrent_chunk` | 10.1658 | 1.88% | 45.9931 | 3.29% |
| `qsa_select` | 0.2491 | 0.05% | 0.9193 | 0.07% |
| `qsa_attention` | 4.1700 | 0.77% | 60.7014 | 4.34% |
| Hyper-connections | 11.9853 | 2.22% | 65.8384 | 4.71% |
| PLE | 0.4370 | 0.08% | 1.9425 | 0.14% |
| Vocabulary projection | 2.2378 | 0.41% | 2.2266 | 0.16% |
| Profiled operation total | 540.1863 | 100% | 1399.2247 | 100% |
| Profiled wall | 548.8915 | | 1412.6126 | |

The plans executed 2,088 and 3,216 operations, respectively. Dense GEMM and
the two routed expert projections together account for 83.9% of profiled
time at 128 rows and 70.8% at 512. The batched GEMV category includes the
BF16 router's FP32-activation products.

## Decode attribution

One step following the 512-row prompt. The plan executed 1,586 operations
in 55.5652 ms of profiled wall time. The vocabulary projection is shown
separately from the streaming GEMV operations that use the same opcode.

| Operator group | ms | Share |
| --- | ---: | ---: |
| Streaming GEMV | 15.9199 | 32.54% |
| GEMV | 13.2906 | 27.17% |
| `moe_gate_up_selected` | 4.3255 | 8.84% |
| `moe_down_selected` | 3.4712 | 7.10% |
| Hyper-connections | 2.8004 | 5.72% |
| Vocabulary projection | 2.2285 | 4.56% |
| `qsa_select` | 0.0668 | 0.14% |
| `qsa_attention` | 1.2675 | 2.59% |
| `recurrent_token` | 0.9733 | 1.99% |
| PLE | 0.0944 | 0.19% |
| Profiled operation total | 48.9192 | 100% |

## Assignment tile

The compact MMQ sweep uses 512 experts, top-10 routing, hidden width 2560,
and routed FFN width 640. Each cell is the median wall time of 20 submissions
after three warmups. It includes compact routing, activation staging, both
expert projections, and the reduction. A separately profiled submission
provides the per-stage output in the sweep tool. The synthetic weights and
router scores use a fixed RNG seed.

| Rows | IQ3_XXS/IQ4_NL J=16, ms | J=32, ms | J=64, ms | IQ4_XS/Q2_0 J=16, ms | J=32, ms | J=64, ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 2.6294 | 3.2104 | 4.9348 | 2.5547 | 3.1850 | 4.9611 |
| 64 | 6.9624 | 8.4778 | 13.3520 | 6.5222 | 8.1464 | 12.8894 |
| 128 | 9.1095 | 11.0821 | 17.3285 | 8.4349 | 10.3473 | 16.1583 |
| 256 | 9.8750 | 11.9384 | 18.2984 | 9.5222 | 11.6270 | 17.8187 |
| 512 | 11.2165 | 12.8102 | 19.0693 | 10.8676 | 12.4648 | 18.5847 |
| 1024 | 18.8347 | 14.8185 | 19.6970 | 18.9645 | 15.0105 | 19.6661 |
| 2048 | 33.2632 | 27.8280 | 24.6756 | 33.5820 | 28.8296 | 24.3815 |

Both pairs favor J=16 through 512, J=32 at 1024, and J=64 at 2048. The
dispatch thresholds use those measured crossover rows for 512 experts
at top-10. The 256-expert models continue to use their measured table.

## Serving prefix-cache TTFT

In-process `serving.Manager` with the HIP backend, graph enabled, 640 context
positions, and a 128-page pool with 16 positions per page. The client sends one
576-token prompt and requests 16 generated tokens per trial. The cached run
primes the first 512 tokens and then prefills the remaining 64 tokens.
Each mode has one untimed trial and three
timed trials. Times below are the trial with median TTFT.

| Mode | TTFT, ms | Queue, ms | Prefill, ms | Decode, ms | Peak KV pages | Retained KV pages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold | 1802.564 | 0.002154 | 1793.235 | 643.868 | 37 | 36 |
| Prefix hit | 410.510 | 0.002084 | 399.728 | 644.323 | 37 | 36 |

The cached request reaches the first token **4.39 times as fast**. The peak
counts observed at emitted tokens include the active request and retained cache
entries. The process reaches 50.14 GiB peak RSS and 110.73 GiB minimum
`MemAvailable`. Shared model residency is 51.46 GiB including both cache
tracks and the prefill workspace.

## Decisions and rejected routes

- Keep 51.04 GiB of model backbone allocations on the device and the 26.82 GiB
  PLE table in the host mapping. The model packs and uploads 1,440 bytes of
  PLE rows per token. A 512-row workspace at 2080-token capacity accounts for
  374.72 MiB including all-row logits.
- Bound startup weight transfers to 16 MiB. The temporary device span is
  included in admission and released after the upload.
- Use compact routing counts, prefix-sum offsets, and a single packed
  assignment list. At 1024 rows and top-10, the three assignment arrays occupy
  120 KiB with compact routing. Dense per-expert reservation would use 60 MiB
  for these arrays.
- Crop the last QSA layer after writing the full chunk's main KV and compressed
  indexer keys. At 512 rows the warmed median is 1391.865 ms with cropping
  and 1766.986 ms for the full-row reference, a 21.23% reduction. The control
  evaluates every row using the same single-row query and expert operators
  as the cropped path. It isolates row elimination at matched arithmetic.
- Use the measured assignment tile rule above for the 512-expert, top-10
  shape. The 512-row tile-16 cells beat tile 32 for both weight pairs.
- Keep HIP Graph opt-in. All four warm decode comparisons differ by less than
  0.3%, with the same reported token IDs. The earlier 16-step correctness run
  at `39f92b3` recorded 14.389 direct and 23.097 graph tok/s after a
  three-token prompt. The release table uses one warmup and 64 decode steps.

## Prefill optimization follow-up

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

## HC, MoE and sparse QSA follow-up

The December 1, 2026 measurements use the runtime in the commit that adds
this section. They use the same model shard hashes, strix revision,
gfx1151 AI container, ROCm 10.1.0, and Go 1.24.4 as the release comparison.
The CPU governor was `performance` and GPU DPM was `auto`. Each timed
comparison runs one request with F16 KV, one warmup, three measured
repetitions, and 64 greedy decode steps. Prefill and TTFT include return
to the host. The principal comparison sets both engines' chunk or batch
cap to 512.

The fixed raw-ID stream hashes to
`e613216db780a72fdbe796b31c63b4afabf273199dbc67f799b5c082d18e3e30`.
The diverse stream uses `docs/architecture.md`, `docs/kernels.md`,
`docs/gguf.md`, `docs/serving.md`, `docs/testing.md`, and `AGENTS.md`
from commit `c95d916` in that order. Join the file bytes with one LF
separator. The text SHA-256 is
`362d81a9a8e79f5bca875434a6faac0f45500e5bff23be7c02fc92465f74dd0f`.
Use the GGUF tokenizer's raw `Encode` and serialize its first 8192 IDs
as little-endian int32. The resulting `diverse.i32` SHA-256 is
`2670a440755edcf5b0a2c2cb187ac2995ff177428d416646f1d2e9397f8bb417`.

The HC inject trial with BF16 activations diverged from the preceding
runtime on diverse text. The retained FP32 path restored the same
greedy output at 347, 512, and 1337 tokens. The flattened MoE schedule
kept the dual buckets. The uniform J=16 schedule measured 575.19 tok/s
on the fixed 512-token input versus 647.37 tok/s for the retained
schedule. On diverse 1337-token input it measured 547.73 versus
586.62 tok/s. IQ2_S gate/up remains split because the skewed sweep
measured 5.77 ms split versus 6.75 ms fused including quantization.

A trial using a 16-byte LDS IQ4 lookup lowered the J=16 down kernel
from 159 to 87 VGPRs and the fused gate/up kernel from 118 to 112.
Both used zero VGPR spills and zero global byte loads. The skewed
512-row IQ4_XS/IQ4_NL sweep fell from 10.96 to 10.00 ms and the
native IQ MoE CTest passed. The 512-token end-to-end trial diverged
from the register path at the first generated token on both corpora,
with 0/64 fixed and 1/64 diverse matching positions and a different
final argmax in both cases. The measured 770.86 and 712.63 tok/s
are diagnostic for that rejected trial. The shipped kernel uses the
verified register lookup.

The native sparse kernel uses 20,144 bytes of static LDS in the gfx1151
code-object metadata. A second 8,192-byte KV tile would raise that to
28,336 bytes and lower the LDS residency limit from three workgroups to
two, so sparse QSA keeps one KV tile. The prepared GDN kernel remains selected.
The 20-run device median at 512 rows was 41.15 ms over 36 prepared
layers versus 154.44 ms for chunkwise WY on the same 48-head shape.
The down-projection trial with 32-row tiles used 101.28 ms at 512 rows
versus 64.96 ms for 64-row tiles in the same model profile. Four Split-K
slices with 64-row tiles took 72.79 ms. The retained path keeps the
64-row tiles and prior split policy.

### P6b HC, dense IQ4 and short-tail trial

The P6b runtime fuses the four-channel HC injection into the norm kernel,
stores the residual with a non-temporal hint, reads the up/mix norm as BF16
when the opt-in `HCNormBF16` option is set, stages dense IQ4 weights for the
direct int8 WMMA path, and lowers the dense direct-MMQ row gate from 128 to 64
rows. All numbers below use the 512-row prefill, position 0, chunk 512, F16
KV, and the same prompt IDs.

Uninstrumented prefill (two warmups, five timed repetitions):

| Build | Median, ms | Tokens/s |
| --- | ---: | ---: |
| P6a baseline | 671.5 | 762.5 |
| P6b default | 656.1 | 780.3 |
| P6b with `HCNormBF16` | 599.9 | 853.5 |

At 73 rows the same harness measured 340.5 tokens/s (214.4 ms).

Device attribution over the 95 HC sublayers:

| Norm source | Norm and combine, ms | `hc_up_read_mix`, ms | `hc_down`, ms |
| --- | ---: | ---: | ---: |
| FP32 (default) | 34.74 | 31.94 | 63.79 |
| BF16 | 25.25 | 22.68 | 50.43 |

The fused injection removes the standalone 21.0 ms projection. A separate
3-way isolation run measured `hc_write_norm` 31.1 ms, `hc_inject` 21.0 ms,
`hc_up_read_mix` 20.9 ms, and `hc_down` 61.0 ms; the non-temporal residual
store changed the chain by less than 1 ms, so the residual store policy alone
does not explain the in-chain `hc_down` cost.

Dense IQ4 dropped from 24.7 to 20.0 ms at 512 rows. The direct row gate at
64 / 73 / 96 / 127 rows measured:

| Cell | 64 | 73 | 96 | 127 |
| --- | ---: | ---: | ---: | ---: |
| Q6_K 2560 -> 10240, ms | 0.393 -> 0.172 | 0.405 -> 0.337 | 0.416 -> 0.315 | 0.431 -> 0.328 |
| IQ4_XS 2560 -> 12288, ms | 0.400 -> 0.219 | 0.406 -> 0.369 | 0.428 -> 0.353 | 0.445 -> 0.364 |
| IQ4_NL 640 -> 2560, ms | 0.0388 -> 0.0197 | 0.0417 -> 0.0250 | 0.0457 -> 0.0268 | 0.0514 -> 0.0338 |

Two changes were rejected by measurement and reverted: a one-stream-at-a-time
`hc_up_read_mix` loop (165 VGPRs but 20.6 -> 27.6 ms in the isolation chain
and 22.7 -> 39.1 ms in the model attribution) and aligned four-byte Q6_K span
loads (1-5% slower at 512 rows). The retained four-stream mix kernel uses 187
VGPRs with zero spills. Dense direct IQ4 kernels use 96-114 VGPRs with zero
spills and zero `global_load_u8`. `HCNormBF16` remains off by default. Its
three-prompt prefill output and 512-row top-1 match the FP32 norm, and the
P6c parity run verified the fixed ten-length and diverse eight-length gates:
fixed is exact, diverse forks at seven of eight lengths.

Reproduction: build the HIP library with `-DCMAKE_HIP_ARCHITECTURES=gfx1151`,
then run the attribution with
`go test -tags hip ./engine/gpu -run '^$' -bench '^BenchmarkRealQwen4GPUAttribution$' -benchtime=1x -v`
and `YUUKA_TEST_QWEN4_MODEL` plus `YUUKA_QWEN4_PROFILE_ROWS=512`, and the
throughput harness with
`go run -tags hip ./bench/prefill-compare -model "$MODEL" -tokens "$TOKENS" -prompt 512 -chunk 512 -warmup 2 -reps 5`.

### Fixed corpus, matched chunk 512

All ten lengths match strix and the P5a control at 64/64 greedy output
tokens and the same final argmax.

| Prompt tokens | Yuuka prefill, tok/s | Strix prefill, tok/s | Yuuka decode, tok/s | Strix decode, tok/s | Yuuka TTFT, ms | Strix TTFT, ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 73 | 268.25 | 278.85 | 23.83 | 25.83 | 272.34 | 261.85 |
| 128 | 458.72 | 417.24 | 23.78 | 25.82 | 279.24 | 306.84 |
| 347 | 605.32 | 711.58 | 23.59 | 25.86 | 573.46 | 487.71 |
| 512 | 629.57 | 791.58 | 23.46 | 25.83 | 813.47 | 646.87 |
| 513 | 636.66 | 741.32 | 23.49 | 25.99 | 805.98 | 692.07 |
| 1337 | 638.81 | 740.02 | 22.86 | 25.92 | 2093.16 | 1806.75 |
| 2048 | 641.95 | 778.05 | 21.86 | 24.33 | 3190.52 | 2632.29 |
| 2113 | 602.03 | 729.66 | 21.86 | 24.40 | 3510.01 | 2895.92 |
| 4127 | 602.08 | 711.43 | 21.89 | 24.27 | 6854.74 | 5801.07 |
| 8192 | 637.11 | 728.63 | 21.80 | 24.02 | 12858.34 | 11243.01 |

The four canonical prompts remain below the 460, 820, 780, and 720 tok/s
targets. Yuuka leads strix at 128 tokens. The 8192-token result is
1.2% higher than the 512-token result.

A separate paired replay alternated P5a and P5b on the same inputs and
preserved both 64-token continuations and final argmaxes. At 512 tokens it
measured 653.05 versus 654.78 tok/s, and at 8192 it measured 623.94 versus
634.24 tok/s. This replay compares runtime versions. The matched strix
comparison uses the measurements in the table.

### Diverse corpus, matched chunk 512

All eight lengths match the P5a and P4b continuations at 64/64 positions
and the same final argmax. Strix measurements use the same recorded IDs
and the reference runs from the P5a verification. The last two columns
compare generated token positions against strix. The final argmax differs
from strix at each of these lengths.

| Prompt tokens | P5a prefill, tok/s | P5b prefill, tok/s | Strix prefill, tok/s | Matching output positions | First differing output position |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 73 | 240.61 | 246.27 | 260.63 | 19/64 | 20 |
| 347 | 553.37 | 551.91 | 607.90 | 62/64 | 63 |
| 512 | 614.79 | 624.66 | 752.72 | 30/64 | 31 |
| 1337 | 586.62 | 607.77 | 701.41 | 17/64 | 17 |
| 2048 | 623.06 | 622.49 | 724.24 | 4/64 | 5 |
| 2113 | 571.15 | 595.53 | 711.99 | 1/64 | 2 |
| 4127 | 584.44 | 560.51 | 670.15 | 15/64 | 16 |
| 8192 | 563.39 | 579.51 | 662.57 | 41/64 | 38 |

The diverse throughput and reference parity gates remain open.

### Graph replay, chunk 512

Both graph runs activated replay and matched direct execution at all 64
generated positions and the final argmax.

| Prompt tokens | Graph prefill, tok/s | Graph decode, tok/s | Graph TTFT, ms |
| ---: | ---: | ---: | ---: |
| 512 | 651.85 | 23.14 | 785.67 |
| 8192 | 605.72 | 21.60 | 13524.74 |

### Service mode, fixed corpus

This Yuuka-only comparison uses direct execution with F16 KV. All three
1024-row chunk runs match the corresponding 512-row runs at 64/64 output
tokens and the final argmax.

| Prompt tokens | Chunk 512 prefill, tok/s | Chunk 1024 prefill, tok/s | Chunk 512 TTFT, ms | Chunk 1024 TTFT, ms |
| ---: | ---: | ---: | ---: | ---: |
| 2048 | 641.95 | 665.71 | 3190.52 | 3076.64 |
| 4127 | 602.08 | 626.93 | 6854.74 | 6583.09 |
| 8192 | 637.11 | 636.40 | 12858.34 | 12872.61 |

The prefix-cache benchmark used 512 shared tokens, a 64-token suffix, and
16 outputs. Median TTFT was 1148.05 ms cold and 326.03 ms on a prefix hit.
Both modes peaked at 37 KV pages and retained 36 after the request. The
CLI graph chat smoke generated eight tokens and reached its stop condition.

### Device attribution

| Operation group | Profile condition | P5a, ms | P5b, ms |
| --- | --- | ---: | ---: |
| HC down | 512 rows, position 0 | 63.36 | 63.98 |
| SSM alpha and beta | 512 rows, position 0 | 11.27 | 4.73 |
| Sparse QSA | 512 rows, position 7680 | 56.56 | 60.32 |
| QSA selection | 512 rows, position 7680 | 7.25 | 7.68 |

The SSM projection sum meets the 6.5 ms limit. HC down and sparse
attention remain above 26 ms and 42 ms, respectively.

### P6c acceptance trial

The December 2, 2026 acceptance, on runtime commit `8e7cbec`, runs five
interleaved `yuuka` / `strix` rounds over the fixed and diverse streams with
`chunk = 512`, F16 KV, one warmup and three measured prefill repetitions per
engine per round, plus 64 greedy decode steps. Each value is the median
`tok/s` of the five round medians; the ratio is `yuuka / strix`.

| Corpus & length | Yuuka tok/s | Strix tok/s | Ratio | 1.10x gate |
| --- | ---: | ---: | ---: | --- |
| Fixed 73 | 348.0 | 288.7 | 1.205 | pass |
| Fixed 128 | 539.4 | 403.0 | 1.338 | pass |
| Fixed 512 | 768.6 | 774.9 | 0.992 | fail |
| Fixed 2048 | 758.9 | 769.8 | 0.986 | fail |
| Fixed 8192 | 738.1 | 693.3 | 1.065 | fail |
| Diverse 347 | 660.5 | 603.6 | 1.094 | fail |
| Diverse 512 | 727.6 | 719.5 | 1.011 | fail |
| Diverse 1337 | 696.8 | 677.4 | 1.029 | fail |
| Diverse 8192 | 705.4 | 681.4 | 1.035 | fail |

Greedy output matches `strix` at `64/64` in every round for the five fixed
lengths, and at `64/64` for all ten in the P6c.0 parity run. On the diverse
stream the counts are stable at `33/30/29/42` of 64 for 347/512/1337/8192
tokens, matching the corpus's recorded `strix` disagreement.

`HCNormBF16` stays off: fixed text is exact under it, but the diverse
continuation forks at seven of eight lengths. The HC register-cache A/B
measured no net wall gain and was reverted. The side-stream step was not
opened: the measured shared-expert share is 16.1..17.5 ms, a net overlap bound
of about 16 ms. The 4-row sparse QSA step was opened later, when the union
ratio was measured instead of assumed, and was refuted on timing (see the
P7.3/P7.4 trials below). No runtime changes remain from this phase; the
only code change is the attribution benchmark printing its rows to stdout,
because Go trims benchmark logs after ten newlines.

### P7.2C acceptance trial

The December 2, 2026 P7.2C trial, on the build with the reconstructed
hyper-connection norm, uses the same interleaved protocol (five AB/BA rounds,
`chunk = 512`, F16 KV, one warmup, three measured prefills, 64 greedy decode
steps).

| Corpus & length | Yuuka tok/s | Strix tok/s | Ratio | 1.10x gate |
| --- | ---: | ---: | ---: | --- |
| Fixed 73 | 346.1 | 290.6 | 1.191 | pass |
| Fixed 128 | 550.0 | 403.5 | 1.363 | pass |
| Fixed 512 | 806.9 | 805.6 | 1.002 | fail |
| Fixed 2048 | 813.2 | 806.8 | 1.008 | fail |
| Fixed 8192 | 750.9 | 702.2 | 1.069 | fail |
| Diverse 347 | 676.5 | 610.3 | 1.109 | pass |
| Diverse 512 | 755.1 | 724.7 | 1.042 | fail |
| Diverse 1337 | 728.2 | 683.2 | 1.066 | fail |
| Diverse 8192 | 734.5 | 670.4 | 1.096 | fail |

Greedy agreement with `strix` is unchanged: `64/64` on every fixed length in
every round, and `33/34/29/42` of 64 on the diverse stream. The same-day host
drift is the size of the reported movement at 8192, so the two long cells are
not attributed to the change: yuuka fixed 8192 improved 341 ms while strix
stayed within 6 ms, and strix diverse 8192 itself moved 382 ms slower than its
P6c median.

### P7.3 and P7.4 trials

Three further trials ran on top of the P7.2C build. None changed the runtime,
and each closed a measured candidate rather than a hypothesis:

| Trial | Measured | Outcome |
| --- | --- | --- |
| `hc_down` row tile 128 / split 4 / split 1 | down projection `52.1 / 47.4 / 99.9 ms` against `39.9 ms` for tile 64, split 2 | refuted, no dispatch change |
| Routed-expert assignment tile `J=64` | gate/up `3.09 ms` for IQ3_S but `3.45` for IQ2_S and `2.98` for IQ3_XXS against `3.32 / 2.87` at `J=32` | refuted, table unchanged |
| Four-row QSA union ratio | `0.201` at chunk end 2048, `0.307..0.331` at 4096, `0.351..0.400` at 7680 | measured, kernel attempted |
| Four-row union attention kernel | `187.7 / 189.6 ms` against `56.6 / 60.3 ms` at chunk end 7680 | refuted, reverted |

The union kernel failed on staging arithmetic rather than on correctness: it
merges the four rows' selections but still runs one row pass after another, so
it stages `4 x |union| = 5.6` row-lists where the per-row kernel stages `4`.
Its output stays within `6.6e-4` of the per-row kernel and the scalar reference,
and the native suite passes 19/19, but the attention bin grows from 8.2% to
21.7% of the chunk. A variant that pays would have to keep four rows' online
softmax state resident, about four times the 99 VGPRs of the current 12-head
kernel.

After these trials the hard-cell state is the P7.2C table above: three of nine
cells clear 1.10x and the deficits concentrate in dense GEMM (`56.9 ms` at fixed
512) and the routed-expert gate/up (`165 ms`).

## Long-context prefill baseline, December 4

The baseline runtime was `1a74f26abacdb8802b12a9fcc3b3d7f0b2f441eb`.
The two IQ3_S GGUF shard hashes and the strix revision and HIP build options
matched the environment table. This run used Go 1.27.4, Linux 7.0.14-28-pve,
HIP 7.16.26385 and the same gfx1151 device. GPU DPM was `auto` and the CPU
governor was `performance`. GPU temperature was 47 °C at the start and
67 °C at the end. The fixed stream had its original SHA-256. The diverse
stream retained its original 8192-token prefix and extended it with repository
code, documents and questions. Its 16879 little-endian int32 IDs hashed to
`175f1ebe5dfb195ef7d68c26825bc0e2c157d4035b8617bbe9f7d39bc75c5e05`.

Both engines ran with one request, F16 KV, chunk 512, no prefix hits and the
same 16943-position logical capacity. Each process handled the five inputs in
table order. There was one warmup and one measured prefill per input, with 64
greedy decode steps on the measured repetition. The Yuuka process exited
before strix ran. These numbers are a single-round screen. The 1.20× release
gate uses the median of paired ratios across rounds.

| Corpus | Prompt tokens | Yuuka tok/s | Strix tok/s | Ratio | Time to save for 1.20×, s | Equal continuation positions / 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | 512 | 828.9 | 751.7 | 1.103 | 0.050 | 64 |
| Diverse | 4127 | 709.9 | 655.1 | 1.084 | 0.563 | 9 |
| Diverse | 8223 | 690.0 | 657.8 | 1.049 | 1.500 | 33 |
| Diverse | 12497 | 670.4 | 636.1 | 1.054 | 2.271 | 43 |
| Diverse | 16879 | 678.5 | 634.1 | 1.070 | 2.695 | 24 |

Independent instrumented runs timed 512-row chunks of that same diverse
stream. After 15872 prefix tokens, dense GEMM consumed 233.1 ms, routed
gate/up 210.2 ms, expert down 110.0 ms, sparse attention 61.5 ms and key
selection 14.3 ms of a 782.9 ms wall time. After 8192 prefix tokens the
31-row tail took 300.4 ms, including 171.7 ms of dense GEMM. The 209-row
tail after 12288 tokens took 435.9 ms and the 495-row tail after 16384
tokens took 764.5 ms. Each profile includes HIP event instrumentation.

The screen uses the generated token files and drivers in the
[long-context protocol](../qwen3.8flash/prefill-optimization/README.md#5-long-context-acceptance-against-strix)
with the following arguments.

```bash
python3 bench/prefill-compare/interleave.py --model "$MODEL" \
  --yuuka-bin "$YUUKA_COMPARE" --strix-bin "$STRIX_COMPARE" \
  --fixed-tokens "$RUN/corpora/prompt.i32" --diverse-tokens "$RUN/corpora/diverse-long.i32" \
  --output-dir "$RUN/long-screen" --mode serve --chunk 512 --kv-type f16 \
  --cases fixed:512,diverse:4127,diverse:8223,diverse:12497,diverse:16879 \
  --rounds 1 --warmup 1 --reps 1 --decode 64 --decode-once
export YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_QWEN4_PROFILE_TOKENS="$RUN/corpora/diverse-long.i32"
for pair in 0,4096,8192,12288,15872:512 8192:31 12288:209 16384:495; do
  YUUKA_QWEN4_PROFILE_PREFIX="${pair%:*}" YUUKA_QWEN4_PROFILE_ROWS="${pair#*:}" \
    go test -tags hip ./engine/gpu -run '^$' -bench '^BenchmarkRealQwen4GPUAttribution$' -benchtime=1x -v
done
```

### Routed IQ4_NL and packed HC down

The December 4 candidate combined the gfx1151 IQ4_NL down change
(`8c01a2f`) with the opt-in packed BF16 HC down path (`987836a`).
The following screen used the same two model shards, strix build,
five prompts, request capacity and single-repetition protocol as the
long-context baseline above. Both processes ran sequentially. The GPU
temperature was 52 °C at the start and 67 °C at the end. The Yuuka
binary SHA-256 was
`223f7fa99e37679bef346a1d1557d620266a06fd5b50844251cc8ea982eb4a8f`
and its HIP library SHA-256 was
`de406c04c7e5ecf8fc6354bba1a151a1dee420482ac0afbc6e0ead3b7ac518dd`.
Add `--yuuka-flag=-packed-hc-down --save-logits` to the baseline screen
command to select the candidate and save the final decoded logit rows.

| Corpus | Tokens | Yuuka tok/s | Strix tok/s | Paired ratio | Yuuka time above the 1.20× target |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 512 | 831.2 | 793.1 | 1.048 | 78 ms |
| Diverse | 4127 | 723.6 | 680.5 | 1.063 | 649 ms |
| Diverse | 8223 | 733.6 | 688.4 | 1.066 | 1256 ms |
| Diverse | 12497 | 737.5 | 650.9 | 1.133 | 946 ms |
| Diverse | 16879 | 729.0 | 642.5 | 1.135 | 1262 ms |

The 64 greedy continuation IDs and final argmax matched the preceding
Yuuka baseline on all five prompts. Relative to strix, the common greedy
prefix lengths were 64, 6, 31, 43 and 24 respectively. The throughput
measurement ends when prefill returns its last-token logits. All five
single-round ratios were below 1.20.

A separate run compared the complete prefill logit row against the
frozen baseline using all 13 canonical inputs. Both arms returned
finite FP32 values and identical bytes for every vocabulary logit at
every prompt length, including the 31-, 209- and 495-row tails above
8192 tokens. This run used zero decode steps so the saved rows were
the direct results of prefill.

The isolated IQ4_NL experiment replayed the full down projection with
the frozen routes from layers 7 and 17 on both 512-token streams. Over
three paired rounds of 25 repetitions after three warmups, the median
candidate/control duration ranged from 0.935 to 0.947. The FP32 outputs
were bitwise identical. In five separate whole-model pairs with seven
timed prefills per arm, the median time saved was 8.7 ms at fixed 512
and 5.1 ms at diverse 512. One pair overlapped a build and favored the
control on both streams.

The HC-only comparison used the same executable and library on both
arms, with original IQ4 decoding. Each arm loaded once per round and ran
fixed 512, diverse 512 and diverse 12497 with one warmup and two timed
prefills per case. Across three alternating rounds, the median paired
speedups were 1.005, 1.002 and 1.025 respectively. At 12497 the time
saved in round order was 528, −148 and 447 ms. All paired prefill logit
rows were bitwise identical. The 95 packed weights added 622,592,000
resident device bytes. Median model load times were 20.58 s with the
original weights and 20.04 s with the additional packed weights.

### Default prefill path across all 13 lengths

Runtime `6f6ebd8` selected 622,592,000 packed HC bytes on gfx1151. A
single resident model with both layouts also ran five alternating pairs at
seven lengths, with three timed prefills per arm. The median paired speedups
at fixed 73, 128, 512 and 2048 were 1.047, 1.010, 1.018 and 1.019. At
diverse 347, 512 and 1337 they were 1.014, 1.019 and 1.016. Both layouts
produced the same prefill logit bytes at each length.

The following screen used the two shard hashes above, strix
`ee30b949e8bf`, F16 KV, chunk cap 512 and a 16943-position capacity.
The Yuuka binary and library SHA-256 values were
`0d37f214c84cfd51656d510d647cfb11433859da3e4165da6c9e943f5ca8728c` and
`b30b7439c30c05260dc3e9440ffec83d0b2359ca7987fea24091cfbc9072fb81`.
The strix driver SHA-256 was
`2adef84e003ae9ea29e35347d862804893c4f7be4baa680426272b6005e71055`.
GPU temperature went from 46 to 68 °C. Run the December 4 screen command
above with `--suite long-acceptance` in place of `--cases` and omit the
Yuuka override. Each engine ran all 13 cases in one process, with Yuuka
first, one warmup, one timed prefill and 64 greedy decode steps after the
timed prefill. The last column counts consecutive matching continuation IDs.

| Corpus | Tokens | Yuuka tok/s | Strix tok/s | Paired ratio | Greedy prefix / 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 73 | 371.5 | 254.8 | 1.458 | 64 |
| Fixed | 128 | 576.7 | 363.4 | 1.587 | 64 |
| Fixed | 512 | 859.1 | 767.9 | 1.119 | 64 |
| Fixed | 2048 | 823.4 | 775.3 | 1.062 | 64 |
| Fixed | 8192 | 776.1 | 704.0 | 1.102 | 64 |
| Diverse | 347 | 689.9 | 584.5 | 1.180 | 16 |
| Diverse | 512 | 783.7 | 708.3 | 1.106 | 30 |
| Diverse | 1337 | 748.2 | 678.4 | 1.103 | 5 |
| Diverse | 4127 | 718.2 | 649.5 | 1.106 | 6 |
| Diverse | 8192 | 727.8 | 667.7 | 1.090 | 42 |
| Diverse | 8223 | 711.3 | 650.9 | 1.093 | 31 |
| Diverse | 12497 | 705.2 | 666.6 | 1.058 | 43 |
| Diverse | 16879 | 703.1 | 669.3 | 1.051 | 24 |

At 8223, 12497 and 16879 tokens, the respective latency reductions required
for 1.20× in this round were 1.03, 2.10 and 2.99 seconds. For 16879 this
is 91 ms per chunk averaged over 32 full chunks and the 495-token tail.
Two of the 13 cells exceeded 1.20× in this screen. The release criterion
uses five paired rounds, with a minimum of 1.20× for each diverse input
and 1.15× for each fixed input.

The same binaries and inputs ran three additional paired rounds on the
AI container with no Yuuka flags. Each arm loaded once per round and ran
fixed 512 followed by the three long diverse inputs. The first engine
alternated Yuuka, strix, Yuuka. Each case used one warmup, two timed
prefills and one 64-step greedy continuation. GPU temperature was 51 °C
at the start and 68 °C at the end. Experimental builds on the same APU
overlapped part of the series. In particular, the wide spread at fixed 512
limits what can be inferred from an individual round.

| Corpus | Tokens | Yuuka tok/s | Strix tok/s | Ratios in round order | Median paired ratio | Median time to save for 1.20× |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Fixed | 512 | 842.5 | 776.6 | 1.087, 0.886, 1.069 | 1.069 | 66 ms |
| Diverse | 8223 | 708.3 | 650.4 | 1.087, 1.089, 1.097 | 1.089 | 1.075 s |
| Diverse | 12497 | 715.9 | 638.7 | 1.093, 1.187, 1.102 | 1.102 | 1.399 s |
| Diverse | 16879 | 717.3 | 648.6 | 1.068, 1.145, 1.098 | 1.098 | 1.988 s |

The last column takes the median of `yuuka_seconds - strix_seconds / 1.20`
across matched rounds. Spread over each prompt's chunks, the long cases
need approximately 63, 56 and 60 ms per chunk. Their common greedy
prefixes with strix were 31, 43 and 24 out of 64 in every round.

With 8192 diverse tokens already in the KV cache, a separate instrumented
512-row chunk spent 220.7 ms in dense projections, 217.7 ms in routed
gate/up, 105.7 ms in routed down and 60.7 ms in sparse attention. The
209-row tail after 12288 tokens took 110.6, 146.7, 69.4 and 28.5 ms
in those operations. At layer 2, the full chunk routed to 378 distinct
experts and the tail to 350. Only 41% as many rows still touched 93% as
many experts in that layer. This motivates replaying both routing
distributions when screening a change to expert weight access.

### Long-prompt candidate screens

The following December 4 experiments used the same AI container, model
shards, diverse token stream, F16 KV and 512-row chunk cap as the screen
above. Each ratio compares the previous Yuuka path with the candidate on
the same input. The strix acceptance ratios are reported separately above.

| Candidate | Measurement | Median paired speedup |
| --- | --- | ---: |
| Lossless IQ3_S gate/up weight packing | Whole prefill, fixed 512, diverse 1337, 8223 and 16879 | 1.0105, 0.9909, 1.0074, 1.0082 |
| Reconstruct the next HC norm across eligible layer boundaries | Whole prefill, fixed 512 and 2048, diverse 1337, 8223 and 16879 | 0.9791, 0.9996, 1.0071, 1.0053, 1.0147 |
| Route IQ3_XXS descriptors with at most four assignments to cooperative integer dot products | Layer 7 gate/up, diverse 512 rows at position 8192 and 209 rows at position 12288 | 0.7590, 0.6966 |

Both whole-prefill experiments used one resident model, three alternating
pairs, one warmup and two timed repetitions per arm, with no decode. Each
arm produced identical final prefill logit bytes. Packing IQ3_S required
8,781,824,000 additional resident bytes. On the same private KV pages,
seven alternating pairs replayed just the suffix after restoring recurrent,
PLE and indexer state. IQ3_S packing gave 1.0134 at 8192+512 and 1.0011
at 12288+209. Cross-layer HC reconstruction gave 1.0046 and 1.0109.
Neither candidate entered the default configuration.

The layer 7 experiment used the real expert weights, activations and
assignment lists. The measured candidate included GPU descriptor
partitioning and produced bitwise-identical Q8 digits and scale pairs.
The original mixed WMMA schedule was faster on all four replays,
including fixed and diverse 512-row inputs at position zero.

### HC down on short final chunks

On gfx1151 the 17–31-row FP32-input, BF16-weight HC projection uses 40
one-wave workgroups across its 320 output channels and two 16-row tiles.
The staged implementation used five workgroups. A replay over all 95 HC
matrices used the original GGUF BF16 weights and seeded FP32 activations.
After two warmups, nine alternating pairs gave the following device times.
All valid FP32 outputs matched bitwise, including the incomplete row tile.

| Rows | Staged, ms | One-wave tile, ms | Median paired speedup |
| ---: | ---: | ---: | ---: |
| 17 | 86.95 | 24.76 | 3.511 |
| 23 | 89.69 | 25.52 | 3.513 |
| 31 | 95.15 | 27.87 | 3.415 |

The full model used the same F16 KV and chunk cap of 512. Both arms
included the direct F16 QSA key read and the two-row GDN convolution.
With the same resident weights, page table and restored prefix state,
seven alternating pairs timed the last 31 rows of each diverse prompt.
Each arm ran one warmup and one measured suffix per pair. The 4096-token
prefix gave 280.54 to 211.81 ms (1.323×). The 8192-token prefix gave
279.80 to 211.49 ms (1.323×). Every suffix reproduced the complete
finite FP32 logit row from an ordinary prefill from position zero.

A separate run timed each complete prompt from position zero with one
warmup and two repetitions per arm, three alternating pairs and no decode.
The paired speedups at 4127 tokens were 1.0102, 1.0297 and 1.0210,
with median 1.0210. At 8223 they were 1.0149, 1.0151 and 1.0061, with
median 1.0149. A production build with all three changes matched the
frozen Yuuka prefill logits byte for byte at all 13 canonical inputs.

### Direct QSA keys, paired-row GDN and short HC tails against strix

This December 4 single-round screen combined all three kernels. It used
the AI container, the two model shard hashes, both token streams and the
strix binary recorded above. The Yuuka comparison binary SHA-256 was
`ed1d93899df36b89c9a6e6e836419bfaccdaa1c4f33622a44a7cedc110752375`
and the HIP library SHA-256 was
`ad01d8fe567fd3548fc0e0c002385c823d822f11d37006d1fb54a98cd43f62a3`.
Each engine served the 13 cases in one process, with one request, F16 KV,
chunk cap 512, one warmup, one measured prefill, no prefix reuse, and a
64-step greedy continuation. Yuuka ran first. The GPU temperature was
67 °C at the start and 66 °C at the end. The latency gap compares each
Yuuka prefill time with the time allowed by its corpus target. A dash
indicates that the measured ratio exceeded the target in this round.

| Corpus | Tokens | Yuuka tok/s | Strix tok/s | Paired ratio | Latency gap, ms | Common greedy prefix / 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | 73 | 364.2 | 257.9 | 1.413 | — | 64 |
| Fixed | 128 | 557.1 | 380.0 | 1.466 | — | 64 |
| Fixed | 512 | 824.0 | 787.9 | 1.046 | 56 | 64 |
| Fixed | 2048 | 811.9 | 791.3 | 1.026 | 272 | 64 |
| Fixed | 8192 | 782.1 | 723.8 | 1.081 | 632 | 64 |
| Diverse | 347 | 699.7 | 609.0 | 1.149 | 21 | 16 |
| Diverse | 512 | 784.3 | 728.0 | 1.077 | 67 | 30 |
| Diverse | 1337 | 747.1 | 696.5 | 1.073 | 190 | 5 |
| Diverse | 4127 | 719.5 | 673.7 | 1.068 | 631 | 6 |
| Diverse | 8192 | 736.4 | 686.2 | 1.073 | 1177 | 42 |
| Diverse | 8223 | 754.5 | 669.0 | 1.128 | 655 | 31 |
| Diverse | 12497 | 742.5 | 664.2 | 1.118 | 1152 | 43 |
| Diverse | 16879 | 736.5 | 661.2 | 1.114 | 1645 | 24 |

All 13 continuation-prefix lengths matched the previous default screen.
The three prompts above 8192 still needed 39, 46 and 50 ms per chunk on
average to reach 1.20× in this round.

The same production binaries then ran three alternating rounds on the five
cases below. Each engine loaded once per round, warmed each prompt once,
timed two prefills, and decoded 64 greedy tokens on the last repetition.
The GPU lock covered both engines and excluded experimental builds. The
throughputs are the medians of each engine's round medians. The ratio and
time gap use the paired times within each round.

| Corpus | Tokens | Yuuka tok/s | Strix tok/s | Ratios in round order | Median paired ratio | Median time to save for corpus target |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Fixed | 512 | 823.2 | 757.4 | 1.152, 1.137, 1.032 | 1.137 | 7 ms |
| Diverse | 512 | 815.9 | 756.4 | 1.079, 1.054, 1.029 | 1.054 | 76 ms |
| Diverse | 8223 | 752.8 | 674.2 | 1.117, 1.107, 1.117 | 1.117 | 759 ms |
| Diverse | 12497 | 733.4 | 660.9 | 1.073, 1.100, 1.110 | 1.100 | 1408 ms |
| Diverse | 16879 | 728.7 | 655.1 | 1.085, 1.093, 1.112 | 1.093 | 2054 ms |

All three rounds reproduced the common greedy prefixes from the 13-case
screen. The long prompts require about 45, 56 and 62 ms less per chunk
on average for the 1.20× target. Across these five cases only fixed 512
reached its corpus target in an individual round.

The same HIP build served an independent request through
`/v1/chat/completions` on the AI container. The user message included
source and documentation excerpts followed by a question. The server ran
at concurrency one, F16 KV, chunk 512, context capacity 32768, prefix
caching disabled and graph off. It returned HTTP 200 with 16330 prompt
tokens and two completion tokens. The server recorded 32.503 s prefill on
this first request. This single cold request exercises the HTTP path and
has a different token stream from the paired throughput cases above.

The F16 direct-key path was also timed independently. A 512-row sparse
attention replay used selected block IDs from layer 3 of the diverse
prompt, permuted physical pages and seeded Q/K/V. Each of the 3,145,728
FP32 outputs matched the staged implementation bit for bit. The median
paired speedups at positions 7680 and 15872 were 1.1162 and 1.1088,
with median device times of 5.336 to 4.789 ms and 5.463 to 4.939 ms.
In the full model, seven pairs toggled only the F16 key path and restored
the same diverse prefix state before each arm. A 512-row continuation
at position 8192 gave 1.0067 and a 209-row continuation at position
12288 gave 1.0052. Every final logit row matched a full prefill from zero.

The GDN convolution was also toggled independently on the same real
prefixes. Seven alternating pairs gave 1.0156 at 8192+512 and 0.9882
at 12288+209. The new path won two of seven pairs on the latter suffix.
In a seeded single-layer replay of the production geometry, 15 alternating
pairs timed the full prepared recurrent operator, including convolution,
preparation, scan and output normalization. The candidate gave 1.0977 at
31 rows, 1.2560 at 209, 1.1563 at 347, 1.1408 at 495 and 1.1280 at
512. In the 209-row case the device convolution fell from 0.142 to
0.058 ms. That isolated saving did not carry over to the complete model
suffix in the seven-pair measurement.

Complete requests also toggled only the GDN convolution in one resident
model with the direct QSA key path. With one warmup and one measured
prefill per arm, five alternating pairs gave 1.0104 at fixed 512, 1.0100
at diverse 347 and 1.0083 at diverse 12497. A three-pair run at diverse
16879 gave 1.0092, 0.9848 and 0.9143. The slower third pair took 25.68 s
on the candidate and 23.48 s on the control. A subsequent seven-pair
run at 16879 kept the new 512-row HC input layout active on both arms.
The ratios in round order were 0.9938, 1.0235, 1.0020, 1.0077, 1.0065,
1.0103 and 0.9919. The median was 1.0065, saving 145 ms, with the same
finite prefill logit bytes in every arm. The normal prepared sigmoid
path retains the two-row convolution for this model geometry.

A separate single-model comparison toggled the QSA key and GDN convolution
changes together. Both arms used the same packed HC weights, original HC
tail kernel, KV pages and session. Each complete prompt began at position
zero after a reset. There was one warmup and two timed prefills per arm
in each of three alternating pairs, with no decode. All 248,320 finite
FP32 logits from every timed request matched the frozen control byte for
byte. Times saved are the medians of the matched time differences.

| Corpus | Tokens | Control / candidate in round order | Median paired speedup | Time saved |
| --- | ---: | --- | ---: | ---: |
| Fixed | 512 | 1.0009, 1.0125, 1.0069 | 1.0069 | 4 ms |
| Diverse | 1337 | 1.0093, 1.0229, 1.0071 | 1.0093 | 16 ms |
| Diverse | 8223 | 0.9978, 1.0064, 1.0124 | 1.0064 | 72 ms |
| Diverse | 12497 | 1.0186, 0.9927, 1.0076 | 1.0076 | 130 ms |
| Diverse | 16879 | 1.0170, 0.9767, 1.0148 | 1.0148 | 340 ms |

### HC norm writes the packed input for 512-row projections

The December 4–5 gfx1151 experiment kept the 95 original BF16 HC down
matrices in the packed weight layout on both arms. At 512 rows the norm
producer can write its BF16 activation in groups of 16 rows for the next
WMMA projection. Both arms used the same 10 MiB activation span, 64-row
output tile, split-K of two, FP32 accumulation and post-mix operations.
The replay used the real down weights and deterministic synthetic residuals,
sublayer outputs and other HC weights. After three warmups, nine alternating
pairs timed all 95 norm, down and post-mix operations, including the cost of
writing the new input layout. The FP32 boundary tensors matched bitwise.

| Activation row group | Original chain, ms | Packed-input chain, ms | Median paired speedup |
| ---: | ---: | ---: | ---: |
| 16 | 103.607 | 77.520 | 1.3364 |
| 32 | 103.665 | 87.485 | 1.1881 |

The 16-row layout increased norm time from 26.26 to 29.62 ms and reduced
the down projections from 45.19 to 17.34 ms in a separately instrumented
pass. Only the 16-row layout entered the planner.

In a single resident model with the same packed weights and F16 KV pages,
seven alternating pairs toggled only the input layout. Each arm restored
the same real diverse prefix and ran one warmup before timing the next
512 tokens. At positions 8192 and 15872 the median times were 738.17 to
722.80 ms and 729.84 to 715.77 ms. The medians of the paired ratios were
1.02065 and 1.01947. All logits matched a full prefill from zero.
The combined production validation included the paired-row GDN convolution.
It passed all 20 native tests, the real GPU prefill and decode fixtures,
and byte comparisons of all 248,320 finite FP32 logits at the 13 canonical
inputs. The comparison binary SHA-256 was
`b9cd5516ac45856050efbcf83cb7c46fc72fa028dfe38fb09a88073527034105`
and the matching HIP library SHA-256 was
`834526d360bceacd653ae7cc37150eede0e5363f8a3d5df9c82e63345876a2da`.

The same build ran all 13 canonical cases against strix on December 5.
This was one serve round, Yuuka first, chunk 512, F16 KV, one warmup,
one measured prefill, and 64 greedy decode steps. GPU temperature was
66 °C at the beginning and 68 °C at the end. Each case had the same
common greedy prefix with strix as in the preceding 13-case table.

| Corpus | Tokens | Yuuka tok/s | Strix tok/s | Paired ratio | Time to save for corpus target |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 73 | 359.0 | 265.0 | 1.355 | — |
| Fixed | 128 | 559.6 | 385.3 | 1.452 | — |
| Fixed | 512 | 845.1 | 780.8 | 1.082 | 36 ms |
| Fixed | 2048 | 864.9 | 800.2 | 1.081 | 142 ms |
| Fixed | 8192 | 817.9 | 730.4 | 1.120 | 263 ms |
| Diverse | 347 | 716.6 | 610.8 | 1.173 | 11 ms |
| Diverse | 512 | 755.5 | 744.3 | 1.015 | 104 ms |
| Diverse | 1337 | 678.8 | 697.6 | 0.973 | 373 ms |
| Diverse | 4127 | 722.4 | 673.8 | 1.072 | 609 ms |
| Diverse | 8192 | 785.0 | 691.9 | 1.135 | 569 ms |
| Diverse | 8223 | 775.9 | 682.5 | 1.137 | 558 ms |
| Diverse | 12497 | 761.8 | 666.7 | 1.143 | 785 ms |
| Diverse | 16879 | 759.5 | 669.6 | 1.134 | 1218 ms |

On the three prompts above 8192 tokens, the remaining time to save in
this screen averaged 33, 31 and 37 ms per chunk. Different runs of
the two engines give different ratios. The frozen-prefix A/B above
isolates the input-layout effect.

Five more alternating pairs toggled only the HC input layout in complete
requests starting at position zero. Both arms used the same model, HIP
library, KV pages and 512-row limit. Each arm rebuilt its plan before
one warmup and two timed prefills. All 248,320 finite logits matched the
frozen control in every repetition.

| Corpus | Tokens | Median paired speedup | Median prefill time saved |
| --- | ---: | ---: | ---: |
| Fixed | 512 | 1.0298 | 17 ms |
| Diverse | 512 | 1.0336 | 20 ms |
| Diverse | 1337 | 1.0235 | 39 ms |
| Diverse | 4127 | 1.0259 | 138 ms |

Two experiments extended the packed input to partial chunks while keeping
the production split-K count for each shape and the same activation capacity.
One stored the last incomplete group of 16 in row-major order. The other
transposed that group at its actual width and computed its base and stride
outside the WMMA K loop. The same 95-weight HC chain compared each layout
with a row-major input, including norm, down and post-mix. All replays
passed their finite bitwise checks. The table gives the medians of
the eight alternating paired ratios after three warmups.

| Rows | Row-major last group | Compact last group | Compact time saved |
| ---: | ---: | ---: | ---: |
| 73 | 0.733 | 0.853 | −4.6 ms |
| 128 | 0.968 | 0.951 | −0.8 ms |
| 209 | 0.858 | 0.953 | −1.4 ms |
| 313 | 0.870 | 0.972 | −1.2 ms |
| 347 | 0.887 | 0.992 | −0.4 ms |
| 495 | 1.113 | 1.268 | 20.3 ms |

The compact layout improved the 495-row tail of the 16879-token input in
isolation. That tail occurs once in the 33-chunk request. Its isolated
20.3 ms saving covers about 2% of the 1218 ms gap in the single-round
screen. Both variants slowed the 209-row tail of the 12497-token input.
Production continues to select packed inputs at 512 rows.

On the production build, an instrumented 512-row chunk at diverse
position 8192 took 697.6 ms. Routed gate/up, dense GEMM and routed down
took 210.5, 188.3 and 102.1 ms. At position 15872 the three took
217.3, 205.9 and 104.0 ms of 743.0 ms. Sparse attention accounted for
52.1 and 55.6 ms, respectively. A separate layer-3 replay moved physical
key-row mapping from workgroup shared memory to each wave. With seeded
Q/K/V and the actual selected IDs, F16 append plus attention matched
bitwise. Across 16 alternating pairs it improved by 1.0096× and 1.0139×
at positions 7680 and 15872, saving about 0.05–0.07 ms per replay.

The independent 16330-token chat request was repeated with this build
using the same HTTP settings and source excerpts. With the model already
loaded and prefix caching off, the first and second requests recorded
31.800 s and 21.622 s of server prefill, respectively. Both returned
HTTP 200 and two completion tokens. The second prefill reached 755.3 tok/s.
The exact rendered and encoded chat IDs had SHA-256
`7e71637e2e7725d4518e0011c170edc0c9fb4c0afc6816e6786e1f25ae0047ca`.
One matched serve round fed these IDs to both comparison drivers, using
one warmup, two timed prefills, 64 greedy steps and the same 512-row cap.
Yuuka reached 757.0 tok/s and strix 660.6 tok/s (1.146×). All 64 greedy
continuation IDs matched. This additional request falls outside the
canonical 13-case suite.

### Three-round comparison at all 13 lengths

Runtime `9a43221` and strix `ee30b949e8bf` ran the full
`long-acceptance` suite in the AI container with the binary, library,
model and input hashes recorded above. Both engines used one request,
F16 KV, a 512-row cap, 16943 positions, graph off and a reset before
each prefill. Each process handled all 13 cases, with one warmup, two
timed prefills and 64 greedy steps on the last repetition per case.
Engine order was Yuuka/strix, strix/Yuuka, Yuuka/strix. The GPU lock
excluded other experiments and builds across all three pairs. GPU
temperature was 63 °C at the start and 67 °C at the end.

Rates below are medians of each engine's round throughputs. The ratios
use the two engines' median prefill times **within the same round**.
The gap is the median time Yuuka would need to save to reach 1.15×
on fixed or 1.20× on diverse. A dash marks a case above its target.

| Corpus | Tokens | Yuuka tok/s | Strix tok/s | Three paired ratios | Median paired ratio | Gap, ms |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Fixed | 73 | 334.1 | 277.2 | 1.201, 2.109, 1.278 | 1.278 | — |
| Fixed | 128 | 562.8 | 382.4 | 1.472, 1.500, 1.400 | 1.472 | — |
| Fixed | 512 | 853.0 | 796.4 | 1.071, 1.092, 1.104 | 1.092 | 30 |
| Fixed | 2048 | 846.4 | 790.7 | 1.065, 1.084, 1.107 | 1.084 | 140 |
| Fixed | 8192 | 807.5 | 726.5 | 1.117, 1.097, 1.150 | 1.117 | 288 |
| Diverse | 347 | 702.6 | 621.7 | 1.119, 1.133, 1.168 | 1.133 | 28 |
| Diverse | 512 | 803.1 | 743.9 | 1.097, 1.074, 1.128 | 1.097 | 55 |
| Diverse | 1337 | 765.5 | 695.8 | 1.098, 1.113, 1.145 | 1.113 | 127 |
| Diverse | 4127 | 747.5 | 681.2 | 1.104, 1.092, 1.128 | 1.104 | 441 |
| Diverse | 8192 | 756.3 | 689.2 | 1.101, 1.087, 1.125 | 1.101 | 897 |
| Diverse | 8223 | 744.1 | 676.0 | 1.101, 1.138, 1.142 | 1.138 | 571 |
| Diverse | 12497 | 731.9 | 661.3 | 1.107, 1.141, 1.147 | 1.141 | 839 |
| Diverse | 16879 | 756.4 | 648.8 | 1.171, 1.171, 1.142 | 1.171 | 550 |

All eight diverse medians fell below 1.20×. Two of the five fixed
medians exceeded 1.15×. The three prompts above 8192 tokens required
34, 34 and 17 ms less per chunk on average, respectively. All five
fixed cases matched all 64 greedy IDs in every round. The diverse
common greedy prefixes in table order were 16, 30, 5, 6, 42, 31, 43
and 24 IDs in every round. This three-round serve screen precedes the
five- or seven-round acceptance protocol.

A separate comparison ran the branch starting runtime `1a74f26` and
`9a43221` directly against each other. Both arms used the same GPU lock,
three alternating pairs, one model per process, F16 KV, capacity 16943,
chunk 512, one warmup and one timed prefill from zero. Each request
returned its full last-token logit row, with zero decode steps. The
hashes matched across all arms and rounds.

| Corpus | Tokens | Starting runtime / retained runtime in round order | Median paired speedup | Median time saved |
| --- | ---: | --- | ---: | ---: |
| Fixed | 512 | 1.110, 1.096, 1.003 | 1.096 | 56 ms |
| Diverse | 1337 | 1.092, 1.059, 0.996 | 1.059 | 102 ms |
| Diverse | 16879 | 1.064, 1.108, 1.043 | 1.064 | 1404 ms |

### Expert weight traffic on consecutive diverse chunks

Two instrumented 512-row submissions at positions 7680 and 11776 took
201.66 and 232.86 ms in the 47 routed gate/up projections and 97.41 and
112.03 ms in routed down. Counting each active expert's GGUF weights once
per layer gives 15.44 and 19.97 GB for gate/up and 10.69 and 13.83 GB for
down. These counts describe the selected weights. A DRAM traffic measurement
would also have to account for repeated loads and cache hits.

A frozen replay compared two successive 512-row submissions from positions
7680 and 8192 with one merged expert dispatch on the same 1024 rows. Thirteen
alternating pairs timed the GPU routing merge, both projections and the
scatter back into the original slot order. Both paths produced identical
Q8 activation digits, scale pairs and FP32 down outputs.

| Layer | Gate/up type | Experts in both chunks | Gate/up speedup | Gate/up + down speedup | Gate/up + down saved per original chunk |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2 | IQ2_S | 302 | 1.339 | 1.340 | 2.006 ms |
| 7 | IQ3_XXS | 254 | 1.298 | 1.305 | 1.492 ms |
| 17 | IQ3_S | 197 | 1.267 | 1.260 | 1.236 ms |

These are single-layer measurements. The merged dispatch consumes 1024
prompt rows in one submission, above the 512-row limit for all 13 release
cases. No merged replay contributes to the release ratios.

For comparison, both production engines ran their existing 1024-row paths
on the three long prompts. This independent serve screen used one warmup,
one timed prefill and 64 greedy tokens, with Yuuka first. Strix set both
its logical and physical batch sizes to 1024. At 8223, 12497 and 16879,
Yuuka reached 795.8, 800.7 and 797.4 tok/s, while strix reached 823.2,
790.8 and 820.4 tok/s. The paired ratios were 0.967, 1.013 and 0.972.
The larger chunk improved Yuuka's throughput but also accelerated strix.

Several alternatives stayed within the 512-row cap. Each row below compares
the original path to the candidate on the same input in the AI container.

| Candidate | Timed operation and input | Median paired speedup |
| --- | --- | ---: |
| Cooperative raw IQ3_XXS loads | Layer 7 gate/up, 347 and 512 rows at position 0 and 512 at position 8192 | 0.951, 0.947, 0.948 |
| Load each IQ2_S K256 superblock once for J16 | Layer 2 gate/up, 512 rows at position 8192 and 209 rows at position 12288 | 0.916, 0.873 |
| Combine adjacent J32 descriptors within one expert with at least 33 assignments | Layers 2, 7 and 17 gate/up, 512 rows at position 8192 and 209 at position 12288 | 1.010–1.023 and 0.958–0.992 |
| Reduce each 512-channel IQ4_NL down stripe immediately | Layers 2, 7 and 17, complete down, routed reduction and shared contribution, same full chunk and tail | 0.930–0.957 and 0.891–0.923 |
| Interleave four F16 value-cache rows | Append and sparse attention with direct K on both arms, seeded Q/K/V and the real selected IDs and page table at 7680 and 15872 | 0.904, 0.888 |
| Stage gate and up together for J16, leaving J32 alone | Layers 2, 7 and 17 mixed gate/up at 8192+512 and 12288+209, K64 then K128 | K64 0.807–0.858 and 0.759–0.799, K128 0.859–0.879 and 0.775–0.796 |

Striping reduced the 512-row FP32 expert-output workspace from 50 to 10 MiB
and reproduced the FP32 result bit for bit. The full-width path took three
launches and the striped path took sixteen. The original layouts and
single-chunk dispatch remain in use.

Repacking IQ4_NL down into contiguous 16-channel × K32 tiles let each
wave read compressed weights directly. At layers 2, 7 and 17 the mixed
J16/J32 dispatch reproduced the frozen FP32 slot outputs bit for bit.
Sixteen alternating pairs measured 1.071, 1.063 and 1.075 at 8192+512
and 1.088, 1.089 and 1.099 at 12288+209. Each packed layer occupied
the original 471,859,200 bytes. Keeping both layouts for the 38
eligible layers would require 16.70 GiB more resident memory. The
512-row IQ4_NL down projections accounted for 80.04 ms at position
7680 and 92.59 ms at position 11776. The remaining nine routed layers
used Q2_0. The packed IQ4_NL down layout is a replay experiment.
In a separate three-arm replay, a third kernel read the original GGUF
blocks directly into WMMA registers. Each arm matched the frozen FP32
outputs. Across the same layers and two suffixes, direct reads from the
original layout gave 0.877–0.901 relative to staging. The three-arm run
used all six orders over 18 repetitions.

### Long-chunk expert reads and dense activation staging

At `9a43221`, the production gate/up kernel replayed the real weights,
Q8 activations and routing from layers 2, 7 and 17 at 8192+512 and
12288+209. Both Q8 output arrays matched their frozen references.
Separate rocprofv3 runs collected `FETCH_SIZE`, `L2CacheHit` and
`MemUnitBusy` after one warmup, using the median of three launches of
the mixed J16/J32 schedule. J16 contains experts with 1–16 assignments.
The selected-weight column counts both GGUF matrices once per expert in
that bucket. `FETCH_SIZE` counts read requests leaving the GPU L2 by
transaction size and includes all inputs. The APU also has a system-level
cache between L2 and DRAM.

| Layer and gate/up dtype | Prefix + rows | J16 experts | J16 selected weights, MiB | J16 L2 external reads, MiB | L2 hit | Memory unit busy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2, IQ2_S | 8192+512 | 286 | 286.3 | 1441.8 | 1.8% | 84.8% |
| 2, IQ2_S | 12288+209 | 330 | 330.3 | 1667.0 | 1.6% | 86.2% |
| 7, IQ3_XXS | 8192+512 | 254 | 303.9 | 1336.3 | 2.2% | 86.6% |
| 7, IQ3_XXS | 12288+209 | 268 | 320.6 | 1418.9 | 1.6% | 88.2% |
| 17, IQ3_S | 8192+512 | 199 | 267.2 | 1147.7 | 5.0% | 93.8% |
| 17, IQ3_S | 12288+209 | 192 | 257.8 | 1095.5 | 6.4% | 95.8% |

In layer 2, arranging the IQ2_S block fields of neighboring channels
together kept the weight byte count constant. In the two-arm counter run
the J16 reads fell from 1442.3 to 358.2 MiB at 8192+512 and from
1667.3 to 412.5 MiB at 12288+209. In separate event timing without
counter collection, 15 alternating pairs after three warmups gave
1.1256× and 1.1216× for J16. The complete mixed gate/up replay gave
1.0612× and 1.1058×. J32 gave 0.9789× and 0.9936×. Both layouts
produced identical Q8 digits and scales.

Two other candidates used the original GGUF weights. Both passed their
finite bitwise checks and used 16 alternating pairs after five warmups.

- Exchanging the WMMA operands in fused gate/up let each lane reuse one
  channel scale across its token results. Including the SwiGLU output
  transpose and Q8 quantization, layers 2, 7 and 17 reached
  1.015, 0.947 and 0.932× at 8192+512, and 1.016, 0.952 and 0.944×
  at 12288+209.
- Writing dense Q8 activations directly into a 64-row WMMA layout
  reduced workgroup scratch from 30 to 20 KiB. Each shape rotated five
  real Q6_K matrices with nonuniform FP32 input. Including quantization,
  the QKV, gate and SSM output projections reached 1.010, 1.008 and
  0.887× at 512 rows, 1.003, 0.971 and 1.085× at 347, and
  0.945, 0.937 and 0.878× at 209. The Q8 digits, both scale fields,
  padded rows and complete FP32 outputs were checked for each shape.

### Resident expert layouts and complete long requests

An isolated build based on `9a43221` kept three prefill layouts alongside
the original routed weights. The IQ2_S and IQ3_S gate/up matrices added
10,747,904,000 and 8,781,824,000 bytes. IQ4_NL down added
17,930,649,600 bytes. At a capacity of 16943 tokens the device allocations
grew from 56,277,038,848 to 93,737,416,448 bytes. Both processes also
mapped the 28,800,138,240-byte host PLE table. This experiment used ABI 23.
The production library above uses ABI 22.

Each pair restored the same diverse prefix in a single resident model and
switched only the prefill weight layout. The median of seven alternating
pairs after one warmup was 1.0301× at 8192+512, 1.0414× at 12288+209
and 1.0093× at 15872+512. All 248,320 finite last-token FP32 logits
matched the reference from position zero. With both layouts resident,
the initial from-zero prefills on the original layout took 61.32, 79.15
and 104.31 seconds for those three inputs.

A separate whole-request trial reset the session, warmed each arm and
timed a full 12497-token prefill using the additional layouts. It took
77.89 seconds. At interruption the process had read 761.71 GB and accrued
207,141 major faults since startup, including model loading and earlier
requests. The following request-level measurements exclude model load.

Each arm opened a new compare process on the same locked AI device. It
ran the same 12497-token diverse prefix twice from zero, at capacity
16943, chunk 512, F16 KV, with zero warmups, one timed prefill per
request and zero decode steps. All twelve results reproduced the frozen
last-token logit hash. Filesystem caches followed their ordinary lifecycle.
The counters are deltas from `/proc/PID/io` and `/proc/PID/stat`
around each complete request. Read volume is process-wide in decimal GB.

| Expert weights | Host PLE gather | First / repeat prefill, s | First / repeat reads, GB | First / repeat major faults |
| --- | --- | ---: | ---: | ---: |
| Production | Serial | 27.00 / 16.84 | 28.704 / 0.00007 | 9,505 / 0 |
| Additional layouts | Serial | 82.23 / 79.95 | 236.825 / 233.288 | 67,119 / 66,356 |
| Production | Serial, random access advice | 23.42 / 16.12 | 0.547 / 0 | 128,468 / 0 |
| Additional layouts | Serial, random access advice | 24.15 / 15.97 | 0.563 / 0 | 128,302 / 0 |
| Production | Eight parallel spans, random access advice | 17.72 / 16.18 | 0.546 / 0 | 128,971 / 0 |
| Additional layouts | Eight parallel spans, random access advice | 17.84 / 16.18 | 0.563 / 0 | 128,798 / 0 |

The advice covered the 28,800,131,072 bytes of complete 4096-byte
pages inside the hash-indexed PLE table. Limiting speculative reads
there allowed the second request to reuse its pages even with both
expert layouts resident. Concurrent gathers then overlapped first-touch
latency. The repeats with zero major faults took 15.97–16.18 seconds
across the four advised arms. These single-process observations measure
first-request and repeat I/O behavior. The formal throughput gate uses
paired engine rounds after warmup.

With random access advice and serial PLE gathering, the experimental
dual-layout build ran one matched serve round against strix
`ee30b949e8bf`. It used F16 KV, the same 16943-position capacity and
512-row cap, one warmup, two measured prefills and 64 greedy tokens on
the final repetition. The paired ratios for fixed 512 and diverse
512, 1337, 8223, 12497 and 16879 were 1.047, 1.131, 1.161, 1.321,
1.171 and 1.167×. The common greedy prefixes were 64, 30, 5, 31, 43
and 24 IDs. At diverse 8223, Yuuka and strix reached 792.0 and
599.6 tok/s. Strix's three-round median at this length in the earlier
production screen was 676.0 tok/s.

A separate three-pair test isolated the expert layouts with random
access advice active on both arms. Each arm used the same resident
model, switched its prefill layout, reset the session, warmed once
and timed one full prefill from position zero with zero decode steps.
The FP32 logits matched the frozen result in all 36 timed requests.

| Corpus | Tokens | Original / packed times, in pair order | Median paired speedup | Median time saved |
| --- | ---: | --- | ---: | ---: |
| Fixed | 512 | 1.6322, 1.0092, 1.0061 | 1.0092 | 5 ms |
| Diverse | 512 | 1.0012, 1.0120, 1.0005 | 1.0012 | 1 ms |
| Diverse | 1337 | 0.9784, 0.9901, 1.0072 | 0.9901 | −17 ms |
| Diverse | 8223 | 1.0085, 1.0020, 0.9981 | 1.0020 | 21 ms |
| Diverse | 12497 | 1.0169, 1.0091, 1.0148 | 1.0148 | 249 ms |
| Diverse | 16879 | 1.0099, 1.0067, 1.0082 | 1.0082 | 188 ms |

The three long-request savings covered 4%, 30% and 34% of the
earlier production gaps of 571, 839 and 550 ms. The comparison keeps
the same 34.89 GiB of extra weights resident in both arms to isolate
the use of the layout. Production retains the original expert weights.

### Host PLE gathering on the normal prefill path

Runtime `4de81da` applies random access advice on its first PLE prefill
chunk of at least 128 rows, then gathers each eligible chunk in eight
disjoint token spans. A 12497-token request gathers 16 packed 90-byte
rows per token, or 17,995,680 logical bytes across the request. Linux
reads whole pages containing those rows. The request-level counters
above also include any filesystem readahead and other process reads.
Single-token decode and short prefill chunks gather serially.

The production compare and server SHA-256 hashes were
`9b19fde5ead10d4e76ee5a4e2ed89df6907be479e20b4cd3140b8ad9326ebfa5` and
`c913127247561a965e94cd18f326e407ffff07651cf0feb610684a422b031008`.
They used the same ABI 22 HIP library as `9a43221`. The two real GPU
fixtures passed, as did the mapped-page and segment-boundary race
tests. All 13 frozen prefill logit rows matched byte for byte.

One matched serve round compared this runtime with strix `ee30b949e8bf`
at all 13 canonical lengths. Each engine ran alone, Yuuka first, at
capacity 16943, F16 KV, chunk 512, one warmup, two timed prefills per
case and 64 greedy steps on the final repetition. GPU temperature was
65 °C at the start and 68 °C at the end. The time gap is the saving
needed at the measured strix rate for that corpus's threshold.

| Corpus | Tokens | Yuuka tok/s | Strix tok/s | Paired ratio | Gap, ms | Common greedy prefix / 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | 73 | 362.0 | 264.8 | 1.367 | — | 64 |
| Fixed | 128 | 555.4 | 359.0 | 1.547 | — | 64 |
| Fixed | 512 | 838.4 | 776.5 | 1.080 | 37 | 64 |
| Fixed | 2048 | 824.5 | 771.5 | 1.069 | 176 | 64 |
| Fixed | 8192 | 793.9 | 702.4 | 1.130 | 177 | 64 |
| Diverse | 347 | 694.1 | 602.1 | 1.153 | 20 | 16 |
| Diverse | 512 | 793.0 | 720.9 | 1.100 | 54 | 30 |
| Diverse | 1337 | 754.2 | 669.5 | 1.127 | 109 | 5 |
| Diverse | 4127 | 737.7 | 659.3 | 1.119 | 378 | 6 |
| Diverse | 8192 | 758.1 | 665.9 | 1.139 | 554 | 42 |
| Diverse | 8223 | 769.7 | 648.4 | 1.187 | 116 | 31 |
| Diverse | 12497 | 754.8 | 641.6 | 1.176 | 326 | 43 |
| Diverse | 16879 | 744.4 | 639.7 | 1.164 | 688 | 24 |

Every diverse case fell below 1.20× in this round. Fixed 73 and 128
exceeded 1.15×. The previous runtime's complete three-round screen
also cleared zero diverse and two fixed cases. All 13 common greedy
prefix lengths agreed with those earlier rounds.

Three pairs then compared the actual `/v1/chat/completions` path of
`9a43221` and `4de81da`. Each arm started a fresh server, loaded the
model, and handled the same 16330-token chat request twice, with two
completion tokens, F16 KV, context 32768, concurrency one and prefix
caching off. The input was reconstructed from the original source
excerpts and checked against the archived token IDs with SHA-256
`7e71637e2e7725d4518e0011c170edc0c9fb4c0afc6816e6786e1f25ae0047ca`.
Server order was old/new, new/old, old/new. Every response returned
HTTP 200 and every server log reported a prefix miss. Timings are server
prefill after model load. The page cache was left in its ordinary state.

| Request within a fresh server | Old prefill, s, in pair order | New prefill, s, in pair order | Median paired speedup | Median paired saving |
| --- | --- | --- | ---: | ---: |
| First | 33.129, 35.418, 34.840 | 24.500, 24.688, 23.711 | 1.435× | 10.730 s |
| Repeat | 22.757, 22.862, 21.782 | 22.581, 22.741, 21.610 | 1.008× | 0.172 s |

### GPU dispatch overlap after 8192 diverse tokens

Separate rocprofv3 kernel traces recorded a 12497-token prefill in each
engine, using one warmup, one timed request, no decode, F16 KV and chunk
512. The Yuuka trace driver used `4de81da` and exited through libc so
rocprofv3 could flush its CSV at process exit. On the second request,
the PLE convolution launch provided one common boundary per full chunk.
The table averages the seven intervals between boundaries at positions
8192 through 11776. Each interval covers 512 tokens' worth of layer
work across two successive chunks. Durations are device dispatch
timestamps in milliseconds.

| Mean per interval, ms | Yuuka | Strix |
| --- | ---: | ---: |
| Elapsed time between boundaries | 749.0 | 845.5 |
| Sum of routed gate/up kernel times | 226.1 | 249.4 |
| Sum of dense quantized matrix kernel times | 157.3 | 210.7 |
| Sum of routed down kernel times | 109.1 | 207.9 |
| Time with at least one routed down kernel active | 109.1 | 107.0 |
| Time with two routed down kernels active | 0.0 | 100.9 |
| Time with both routed gate/up and dense quantized kernels active | 0.0 | 29.7 |
| Time with any two GPU kernels active | 0.0 | 188.6 |

Yuuka's groups cover `moe_gemm_mmq_kernel` in its gate/up and down
forms and the dense `gemm_mmq_kernel`. Strix's corresponding groups
cover `mmb_routed_glu_kernel`, `mmb_routed_kernel`, and
`mul_mat_q` plus `mmb_dense_kernel`. Strix dispatched two down
projections on different streams. Their overlap accounts for the
difference between the 207.9 ms sum and the 107.0 ms union of those
intervals. The uninstrumented paired rates above measure end-to-end
throughput.

The IQ4_NL down replay then compared the existing serial J16/J32
launch with the same two kernels on independent nonblocking streams.
The timed span included the stream fork, join and final event. Each arm
replaced a poisoned output with the frozen FP32 slot results, checked
byte for byte. The compact assignments covered each output slot once.
No extra weight layout was required.

| Diverse prefix + rows | Layer 2 serial / two streams | Layer 7 | Layer 17 |
| --- | ---: | ---: | ---: |
| 8192 + 512 | 1.045 | 1.040 | 0.981 |
| 12288 + 209 | 1.033 | 1.045 | 1.062 |

These are median paired speedups over 16 alternating pairs after five
warmups. At 8192+512, layer 2's median fell from 2.383 to 2.277 ms.
A separate trace of that cell showed 1.91–2.05 ms of actual overlap
per two-stream launch. The small elapsed-time saving despite overlapping
dispatches limits what this split alone can contribute to a full chunk.

Another replay ran the shared FFN alongside the routed input quantizer
and mixed gate/up kernels. It loaded the three real shared matrices for
each layer and the frozen inputs and outputs from one request. The
serial control reused Q8 scratch as in production. A second serial arm
and the two-stream candidate used separate scratch. Each arm reproduced
the shared FP32 output and the routed Q8 digits and scales byte for
byte. Eighteen triplets rotated all six orders after five warmups.

| Diverse prefix + rows | Layer 2 production-order / two streams | Layer 7 | Layer 17 |
| --- | ---: | ---: | ---: |
| 0 + 512 | 1.019 | 1.032 | 1.015 |
| 8192 + 512 | 1.016 | 1.019 | 1.018 |
| 12288 + 209 | 1.027 | 1.026 | 1.052 |

At 8192+512 the median paired savings were 0.094, 0.088 and 0.083 ms
per tested layer. In the complete Yuuka trace, the shared FFNs across
all 47 routed layers took an average of 18.63 ms per full chunk after
8192 tokens. This includes their quantization, projections and SiLU.
The three representative layers recovered only a fraction of that
work through concurrency.

A GDN replay overlapped the gate projection with convolution, state
preparation and scan. The timed interval began after QKV and the
quantized input were ready and ended after the joined normalization.
The gate projection used model weights for each of the four gate
types. The remaining weights, inputs and initial states used a fixed
seed. Both schedules reproduced the production wrapper's gate output,
normalized output, convolution output and two final states bit for bit,
with finite values in all 12 cases.

| Gate weight type | Layers | 512 rows | 347 rows | 209 rows |
| --- | ---: | ---: | ---: | ---: |
| Q4_K | 10 | 1.074 | 1.101 | 1.122 |
| Q5_K | 4 | 1.078 | 1.096 | 1.124 |
| Q6_K | 14 | 1.031 | 1.043 | 1.057 |
| IQ4_XS | 8 | 1.136 | 1.062 | 1.193 |

The table gives median paired speedups over 16 alternating pairs.
Weighting each type's median time saving by its layer count gives
estimated savings of 4.67, 3.25 and 3.18 ms per model chunk at 512,
347 and 209 rows. These estimates use isolated GDN replays. The
production trace measured 30.04 ms of gate projections per full chunk
across the 36 GDN layers.

### Diverse prompts through 65536 tokens

On December 5, runtime `4de81da` and strix `ee30b949e8bf` ran all 16
cases on the AI container and gfx1151 described above. The 65536-token
stream from benchmark revision `022dfc1` retains the original 16879
token IDs and appends technical questions, documentation and source
code. All 128 consecutive 512-token blocks are distinct. Its SHA-256 is
`7cef83227786f1f25354a6ba5c7caf8a48e0ea9061a41ae7bccc316c54049828`.
The fixed stream retained its original bytes.

One serve round ran Yuuka first and strix second, with a single model
and request on the device, 65600 logical positions, F16 KV, chunk 512,
one warmup, two measured prefills and 64 greedy tokens on the last
repetition. Yuuka ran with graph replay off. Strix reported 65792
physical context positions. GPU temperature was 67 °C at both endpoints,
DPM was `auto` and the CPU governor was `performance`. Yuuka reported
57,511,003,664 device bytes after model load. The prefill samples
exclude decode. The final column gives the common greedy prefix.

| Corpus | Tokens | Yuuka tok/s | Strix tok/s | Paired ratio | Common / 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Diverse | 347 | 735.2 | 620.3 | 1.1853 | 16 |
| Diverse | 512 | 831.8 | 738.7 | 1.1260 | 30 |
| Diverse | 1337 | 786.2 | 679.9 | 1.1562 | 5 |
| Diverse | 4127 | 773.8 | 677.9 | 1.1415 | 6 |
| Diverse | 8192 | 748.1 | 680.9 | 1.0987 | 42 |
| Diverse | 8223 | 772.3 | 670.1 | 1.1526 | 31 |
| Diverse | 12497 | 761.7 | 657.7 | 1.1581 | 43 |
| Diverse | 16384 | 754.4 | 657.0 | 1.1483 | 0 |
| Diverse | 16879 | 757.7 | 657.0 | 1.1533 | 24 |
| Diverse | 32768 | 733.4 | 639.4 | 1.1470 | 46 |
| Diverse | 65536 | 711.4 | 625.4 | 1.1375 | 5 |
| Fixed | 73 | 369.7 | 278.2 | 1.3289 | 64 |
| Fixed | 128 | 572.9 | 395.6 | 1.4480 | 64 |
| Fixed | 512 | 874.3 | 789.5 | 1.1075 | 64 |
| Fixed | 2048 | 868.7 | 791.6 | 1.0974 | 64 |
| Fixed | 8192 | 829.8 | 718.3 | 1.1552 | 64 |

Four of four diverse inputs below 8192 cleared 1.10× in this screen.
All seven diverse inputs from 8192 onward fell below 1.20×. At the
observed reference rates, 8192, 16384, 32768 and 65536 needed savings
of 0.924, 0.937, 1.972 and 4.797 seconds respectively. An independent
single cold-mode pair, with one new process per engine and case, used
the same warmup and repetition settings and sized capacity per request.
The 8192 and 16384 pairs gave 1.199× and 1.144× there. These screens
leave the multi-round comparison open.

One additional direct pair compared the branch start (`1a74f26`) with
the retained runtime (`4de81da`) on the diverse 8192-token prefix.
Each ran in its own process at capacity 65600, with F16 KV, chunk 512,
one warmup, one timed prefill and zero decode steps. In start/retained
order, prefill took 11.197 and 10.289 s (1.0882×, saving 0.908 s).
Both reproduced the full frozen start logit row. This pair compares
the two Yuuka revisions and has no reversed-order repetition.

### Long-context logits and GPU time at matching positions

Each engine returned the complete 248,320-element FP32 logit row after
prefill on the four power-of-two diverse prompts, with zero decode
steps. A separate pass ran the branch starting binary and its HIP
library from `1a74f26` on the same token IDs, at capacity 65600 with
F16 KV and chunk 512. All four finite rows from `4de81da` matched
the starting binary byte for byte.

| Tokens | Yuuka / strix first token | Prefill cosine | Common top 10 | Common greedy prefix / 64 |
| ---: | ---: | ---: | ---: | ---: |
| 8192 | 494 / 494 | 0.9986565 | 10 | 42 |
| 16384 | 548 / 82 | 0.9864968 | 9 | 0 |
| 32768 | 248046 / 248046 | 0.9710741 | 9 | 46 |
| 65536 | 14208 / 14208 | 0.9969883 | 9 | 5 |

At 16384 tokens both engines ranked the same two candidates highest.
Yuuka scored token 548 at 19.99656 and token 82 at 19.17190.
Strix scored them at 19.29720 and 20.02224 respectively. The greedy
prefix column uses the separate 64-step run in the preceding table.

Separate rocprofv3 traces of the two engines recorded one warmup and
one measured 65536-token prefill, with zero decode steps. For each
position below, the second prefill provides seven consecutive
512-token intervals between PLE convolution launches. The elapsed
columns use the first and last device timestamps. Yuuka's two indexer
columns sum dispatch time for scoring the visible compressed keys and
for selecting the highest-scoring keys, respectively. All entries are
milliseconds per interval.

| Starting position | Yuuka elapsed | Strix elapsed | Yuuka indexer scores | Yuuka indexer selection |
| ---: | ---: | ---: | ---: | ---: |
| 4096 | 715.68 | 791.15 | 2.72 | 3.11 |
| 8192 | 747.60 | 825.12 | 4.00 | 5.82 |
| 16384 | 757.93 | 830.11 | 6.45 | 8.31 |
| 32768 | 756.86 | 844.39 | 12.52 | 12.80 |
| 61440 | 766.51 | 838.55 | 21.58 | 22.89 |

At position 61440 strix spent 6.80 ms in its indexer score kernel and
2.81 ms in its workgroup top-k kernel. In a separate Yuuka operator
profile, the final block of the 65536-token request took 783.82 ms.
Routed gate/up used 224.18 ms, dense projections 192.94 ms, routed
down 110.46 ms, sparse attention 65.87 ms, and QSA selection including
its score pass 48.30 ms. QSA selection took 14.12 and 24.49 ms on the
final blocks at 16384 and 32768. These measurements locate costs
inside the prompt. The throughput table uses complete unprofiled
requests.

The same traces also give cumulative indexer cost. Starting at the
first PLE marker of the measured request, sum all score and selection
dispatch durations through the indicated number of 512-token intervals.
The last row includes the final interval through request completion.
Strix's separate expansion of compressed IDs is listed independently.

| Tokens covered | Yuuka score + select, s | Strix score + select, s | Strix expand, s | Score + select difference, s | Unprofiled gap to 1.20×, s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8192 | 0.0675 | 0.0099 | 0.0130 | 0.0576 | 0.9242 |
| 16384 | 0.2462 | 0.0540 | 0.0309 | 0.1922 | 0.9365 |
| 32768 | 0.8935 | 0.1966 | 0.0690 | 0.6969 | 1.9720 |
| 65536 | 3.0972 | 0.6698 | 0.1544 | 2.4274 | 4.7967 |

At 65536 the indexer difference amounts to about half the unprofiled
request gap. At 8192 it accounts for about 6%. The dispatch sums
measure work in each engine's trace. Only a complete unprofiled pair
measures how much of that difference a change recovers.

The same trace also identifies work that scales with every 512-token
chunk. The routed gate/up, routed down and dense quantized matrix kernels
occupied the following cumulative device time. The combined columns
count time covered by at least one of these kernels once, including when
two strix kernels run concurrently. The spans use the same first PLE
marker and end boundaries as the indexer table.

| Tokens covered | Yuuka gate/up, s | Yuuka down, s | Yuuka dense quantized, s | Yuuka combined / span, s | Strix combined / span, s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8192 | 3.252 | 1.584 | 2.527 | 7.363 / 11.201 | 7.617 / 12.234 |
| 16384 | 6.845 | 3.325 | 5.062 | 15.231 / 23.184 | 15.810 / 25.371 |
| 32768 | 14.231 | 6.921 | 10.137 | 31.289 / 48.242 | 32.730 / 52.366 |
| 65536 | 28.534 | 13.952 | 19.832 | 62.317 / 97.074 | 66.982 / 107.157 |

These kernels occupied 64–66% of the profiled Yuuka spans. At 65536
tokens the largest Yuuka weight type in each family was IQ2_S gate/up
(12.853 s), IQ4_NL down (11.525 s) and Q6_K dense (11.744 s). At the
same length the three strix dispatch sums totaled 81.248 s, with 66.982 s
of combined coverage. Comparing the sums alone overstates the time
strix spent on this work. The unprofiled paired runs below determine
the actual request throughput.

### QSA score strip width on long diverse requests

An isolated build of `4de81da` reused the existing HIP library and
changed the number of query rows submitted together to QSA scoring
and top-k selection. All arms shared one loaded model, a 65600-position
page pool, F16 KV, a 512-token chunk cap and sufficient score scratch
for 128 rows. At a compression ratio of four the additional score
scratch over 16 rows is 7,347,200 bytes. The ordinary throughput screen
above used a 16-row strip.

Six orders rotated the 16-, 64- and 128-row strips on the last 512
tokens of each prompt. Each arm restored the same model state, ran one
warmup and timed one block. The output of every replay matched the
entire finite FP32 logit row of the unmodified strip.

| Full prompt | 16-row strip, ms | 64-row strip, ms | 128-row strip, ms | Paired 16 / 64 | Paired 16 / 128 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16384 | 680.84 | 678.39 | 683.10 | 1.0090 | 0.9941 |
| 32768 | 722.44 | 720.89 | 710.44 | 1.0083 | 1.0156 |
| 65536 | 765.21 | 748.06 | 739.47 | 1.0249 | 1.0355 |

A separate experiment reset the session to position zero and ran
three alternating pairs of complete prefills. Each arm ran one warmup
and one timed request per pair. All 48 warmup and timed requests
matched the strip-16 logit row at their respective prompt length.
The last column is the median of the three time differences.

| Tokens | 16-row median, s | 128-row median, s | 16 / 128 in pair order | Median paired speedup | Median saving, s |
| ---: | ---: | ---: | --- | ---: | ---: |
| 8192 | 10.922 | 10.892 | 1.00585, 1.00344, 1.00254 | 1.00344 | 0.038 |
| 16384 | 21.900 | 21.429 | 1.00510, 1.02149, 1.03021 | 1.02149 | 0.461 |
| 32768 | 46.560 | 46.202 | 1.00714, 1.01745, 0.96022 | 1.00714 | 0.330 |
| 65536 | 91.743 | 90.714 | 1.01076, 1.00125, 1.01285 | 1.01076 | 0.976 |

The 128-row experimental compare executable had SHA-256
`4389f8acd833da046eb3bee0f1925e6484dff4b8f934110c7bfef25524526167`
and loaded the production HIP library
`834526d360bceacd653ae7cc37150eede0e5363f8a3d5df9c82e63345876a2da`.
It reproduced all 16 finite prefill logit rows, every 64-step greedy
continuation and all 16 post-decode logit rows from the 16-row build.
The real-model GPU decode, prefill and QSA first-eviction tests also
passed with the experimental strip. The final-layer crop in the
prefill test had a maximum logit difference of zero.

The production planner selects a 16-, 64- or 128-row strip within an
8 MiB additional score-scratch budget on gfx1151. Its compare binary
(`6fa5e0e8beccfe4ecccfb8ff0469f4fa1dc54058837a7e2ef2db5134c2bdab7a`)
matched the reference on 19 fixed, diverse and independent chat prompts,
including the 32901- and 65473-token tails. All 1216 greedy continuation
IDs and all 19 final argmaxes matched. Each final row of 248320 finite
FP32 logits was byte-identical. The real-model decode, prefill and QSA
first-eviction tests passed, with zero final-layer crop logit difference.

A second replay on the last 512 rows at 65536 rotated four strip widths
through four orders. Widths 16, 128, 256 and 512 took 767.48, 743.95,
747.33 and 753.57 ms at the median. All arms returned the same finite
logits. Width 128 gave a paired 1.0301× over width 16. Increasing it to
256 or 512 gave 0.9942× and 0.9893× relative to 128.

At a common 128-row strip, a separate build tested an earlier exit from
the radix selection passes and grouped histogram updates. With synthetic
scores, twelve paired measurements at positions 8192, 32256 and 65024
gave 1.171×, 1.210× and 1.211× for selection alone. Seven alternating
pairs on the full model's last 512 tokens at positions 32256 and 65024
gave 1.0048× and 1.0055×. Both arms reproduced the same finite logit row
on both real prefixes.

### Five matched rounds through 65536 tokens

The experimental 128-row QSA executable above and strix `ee30b949e8bf`
ran the 16-case `long-context` suite from `022dfc1` in the AI LXC on
December 5. The strix
driver SHA-256 was
`2adef84e003ae9ea29e35347d862804893c4f7be4baa680426272b6005e71055`.
Each round alternated which engine went first. One engine and one request
ran at a time, with logical capacity 65600, F16 KV, chunk 512 and graph
replay off in Yuuka. Every case ran one warmup and three timed prefills
from a reset session. Each repetition also ran a 64-token greedy
continuation. Only prefill time enters throughput. The series took
12,437 s. GPU endpoint temperatures were 64 and 68 °C.

The two throughput columns each summarize that engine's five round
medians. Each ratio divides strix time by Yuuka time within one round.
The final column is the median of Yuuka time minus strix time divided by
the applicable ratio target, in seconds. The targets are 1.20× at 8192
tokens and above, 1.10× for shorter diverse inputs and 1.15× for the
separately reported fixed reference.

| Corpus | Tokens | Yuuka tok/s | Strix tok/s | Paired median | Ratios in round order | Median gap, s |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Diverse | 8192 | 756.4 | 687.6 | 1.1010 | 1.0835, 1.0947, 1.2000, 1.1402, 1.1010 | +0.893 |
| Diverse | 8223 | 774.0 | 680.2 | 1.1379 | 1.0859, 1.1379, 1.2140, 1.1383, 1.1371 | +0.550 |
| Diverse | 12497 | 766.1 | 665.6 | 1.1497 | 1.1125, 1.1534, 1.2230, 1.1497, 1.1015 | +0.683 |
| Diverse | 16384 | 768.4 | 663.1 | 1.1517 | 1.1082, 1.1523, 1.2206, 1.1517, 1.0908 | +0.857 |
| Diverse | 16879 | 765.1 | 659.8 | 1.1552 | 1.0981, 1.1502, 1.1619, 1.1649, 1.1552 | +0.822 |
| Diverse | 32768 | 711.1 | 642.0 | 1.1509 | 1.1033, 1.1509, 1.1593, 1.0937, 1.1559 | +1.796 |
| Diverse | 65536 | 695.2 | 624.4 | 1.1426 | 1.1232, 1.1426, 1.1585, 1.1027, 1.1464 | +4.330 |
| Diverse | 347 | 731.3 | 620.1 | 1.1720 | 1.1189, 1.1720, 1.2132, 1.2269, 1.1249 | -0.031 |
| Diverse | 512 | 836.2 | 749.2 | 1.1122 | 1.0671, 1.1122, 1.1759, 1.1248, 1.0789 | -0.007 |
| Diverse | 1337 | 795.6 | 705.5 | 1.1200 | 1.0675, 1.1200, 1.1887, 1.1256, 1.0855 | -0.031 |
| Diverse | 4127 | 746.0 | 690.2 | 1.0827 | 1.0827, 1.0734, 1.1776, 1.1319, 1.0670 | +0.087 |
| Fixed | 73 | 371.2 | 287.4 | 1.2659 | 1.2539, 1.2659, 1.3109, 1.3276, 1.2603 | -0.020 |
| Fixed | 128 | 587.2 | 403.1 | 1.4110 | 1.3265, 1.4110, 1.4675, 1.4565, 1.3758 | -0.049 |
| Fixed | 512 | 885.3 | 780.9 | 1.1042 | 1.0467, 1.1042, 1.1376, 1.1512, 1.0834 | +0.023 |
| Fixed | 2048 | 874.5 | 797.4 | 1.1046 | 1.0376, 1.1046, 1.1409, 1.1350, 1.0477 | +0.092 |
| Fixed | 8192 | 830.7 | 721.2 | 1.1458 | 1.1093, 1.1458, 1.1877, 1.1839, 1.1291 | +0.036 |

Three of four short diverse lengths met 1.10×. All seven long diverse
medians fell below 1.20×. In the third round alone the 8223-, 12497- and
16384-token pairs exceeded 1.20×. The 8192-token pair in that round
was 1.19999725× before rounding. Two of the five fixed medians cleared
1.15×. All 160 reported greedy continuations and all 160 post-decode
FP32 logit files matched the corresponding engine and input from the
single-round screen.

A read-only process sample during the second round covered 241 s
inside Yuuka's three timed 65536-token repetitions and their continuations.
Its disk read-byte and major-fault counters were constant across all nine
observations. On the earlier independent 16330-token HTTP request, the
host PLE change primarily improved the first request after model load.

### Partial chunks near 32768 and 65536 tokens

The same 128-row build and strix driver ran the 32901- and 65473-token
prefixes of the frozen diverse stream. Each engine served both lengths
from a resident model, with logical capacity 65537, F16 KV and chunk 512.
Two rounds reversed engine order. Each case used one warmup, two measured
prefills and 64 greedy steps after the final repetition. The gap is the
median saving in Yuuka prefill time needed to reach 1.20× in each pair.

| Tokens | Final chunk | Yuuka tok/s | Strix tok/s | Paired ratios | Paired median | Gap, s |
| ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 32901 | 133 | 711.5 | 645.5 | 1.0909, 1.1139 | 1.1024 | 3.762 |
| 65473 | 449 | 692.8 | 629.3 | 1.0963, 1.1058 | 1.1011 | 7.790 |

The two engines shared the first 6 and 8 greedy continuation IDs at
32901 and 65473 respectively in both rounds. At both lengths the 128-row
Yuuka build matched the 16-row production build on every greedy ID,
final argmax and byte of the finite post-decode FP32 logit row. These runs
used a different case order, number of repetitions and capacity from
the five-round suite. They measure the complete prompts. Isolating the
time spent on their final chunks requires a matched prefix replay.

### An independent 16330-token chat prompt

Three alternating engine pairs fed the exact rendered IDs from the
16330-token HTTP request above to the same two comparison executables.
Each process used F16 KV, chunk 512, logical capacity 16394, one warmup,
two measured prefills and 64 greedy steps after the final repetition.
Yuuka reached 724.7 tok/s and strix reached 631.1 tok/s. The paired ratios
were 1.1378, 1.1728 and 1.1477×, with a median of 1.1477× and a median
gap of 0.981 s to 1.20×. The two engines produced the same 64 greedy
IDs in every round and repeated the earlier chat continuation. Each
engine's post-decode FP32 logits were finite and byte-identical across
its three rounds. This measures warmed prefill through the comparison
drivers. The HTTP table above measures the first and repeated requests
after server startup.

### December 5 comparison against the revised diverse-prompt targets

The revised target is 1.15× strix from 8192 tokens and 1.10× below
8192. The following figures use the existing 128-row QSA measurements
above. Each pair divides strix prefill time by Yuuka prefill time in the
same round. The last column gives the median of
`yuuka_seconds - strix_seconds / target` across those pairs. A positive
value is the additional saving needed in Yuuka. All thresholds use the
unrounded ratios.

| Diverse tokens | Pairs | Median ratio | Gap, s |
| ---: | ---: | ---: | ---: |
| 8192 | 5 | 1.1010 | +0.461 |
| 8223 | 5 | 1.1379 | +0.112 |
| 12497 | 5 | 1.1497 | +0.004 |
| 16384 | 5 | 1.1517 | −0.032 |
| 16879 | 5 | 1.1552 | −0.099 |
| 32768 | 5 | 1.1509 | −0.035 |
| 32901 | 2 | 1.1024 | +1.916 |
| 65473 | 2 | 1.1011 | +4.020 |
| 65536 | 5 | 1.1426 | +0.584 |

Three of the seven long lengths in the five-round run reached 1.15×.
The two partial-chunk supplements each missed in both engine orders.
The independent 16330-token chat reached 1.1477× in three pairs, a
44 ms gap. Below 8192, diverse 347, 512 and 1337 cleared 1.10×.
Diverse 4127 reached 1.0827×, an 87 ms gap. The five fixed references
retain the results and conditions in the five-round table.

### Sparse QSA and routed gate/up on the adaptive strip build

Three rounds on the same AI container rotated the adaptive-strip control
(`2594b2c`), split gate/up waves on J16, and register-resident queries
in F16 sparse attention. Every arm used a fresh process for the two complete
diverse prompts in order, with a 65600-position logical capacity, chunk 512,
F16 KV, one warmup, one timed prefill and a 64-token greedy continuation.
All 18 requests reproduced their frozen Yuuka continuation, final argmax and
248320 finite FP32 logits byte for byte. The ratios below divide control
time by candidate time within each round.

| Tokens | J16 split waves, three paired ratios | Median | Register queries, three paired ratios | Median |
| ---: | --- | ---: | --- | ---: |
| 8192 | 0.9936, 1.0150, 0.9621 | 0.9936 | 0.9981, 0.9376, 0.9571 | 0.9571 |
| 32901 | 0.9928, 1.0161, 1.0095 | 1.0095 | 0.9517, 0.9705, 1.0072 | 0.9705 |

In isolated append-plus-attention replays, register queries reached
1.1772×, 1.1666× and 1.1703× on 512 rows at positions 3584, 7680 and
15872. These used captured selections and physical page tables with
seeded Q/K/V. The 133- and 449-row tails at 32768 and 65024 used
deterministic selections and shuffled pages, reaching 1.3434× and
1.2110×. All outputs matched bitwise. The complete requests above
show the cost of enabling this kernel across the model.

An independent score-and-select replay used 512 rows in 128-row
strips, synthetic inputs and the same F16, four-head, 128-dimension
indexer. Assigning each wave four query rows and 32 key lanes gave
1.1775×, 1.3516× and 1.4288× at positions 7680, 32256 and 65024.
The candidate matched scalar scores, selected IDs and padding in the
boundary checks. Separately, an early-exit radix selector with
wave-ballot output reached 1.1564×, 1.1892× and 1.1727× for selection
alone at 8192, 32256 and 65024. Its CPU oracle and reversed-page-table
checks passed.

For the router, FP32 SGEMM with pre-expanded real BF16 weights selected
the frozen top-ten expert IDs at layers 2, 7 and 17. Maximum absolute
logit error against the native kernel was 0.0000372. On the 512-row
activation at position 8192 the paired speedups were 0.457–0.461×,
and on the 209-row tail at 12288 they were 0.975–0.978×. These
figures exclude the one-time weight expansion.

### Two engine orders with four-row QSA scoring

Both experimental libraries used four query rows per wave for indexer
scoring and kept the sparse attention query fragments in registers. One
also split J16 routed gate/up across waves. They ran with the adaptive
strip planner and the same compare executable as the control above.
Each engine served the diverse prefixes in the order 8192, 32901,
65473 and 4127. The first round ran QSA, QSA with split J16, then strix.
The second round reversed the three engines. Both used F16 KV, chunk
512, logical capacity 65600, one warmup, one timed prefill per prompt
and 64 greedy steps. Strix reported 65792 physical positions.

| Tokens | QSA / strix, rounds 1 and 2 | Median | QSA with split J16 / strix, rounds 1 and 2 | Median |
| ---: | --- | ---: | --- | ---: |
| 8192 | 1.1475, 1.1535 | 1.1505 | 1.1744, 1.1444 | 1.1594 |
| 32901 | 1.2312, 1.1882 | 1.2097 | 1.2352, 1.1766 | 1.2059 |
| 65473 | 1.2304, 1.1710 | 1.2007 | 1.2305, 1.1660 | 1.1983 |
| 4127 | 1.2291, 1.1470 | 1.1880 | 1.2077, 1.1457 | 1.1767 |

Each entry divides strix prefill time by the candidate's time in the
same round. At 8192, strix took 12.367 and 12.332 s and each candidate
fell below 1.15× in one order. At 65473, strix took 109.577 and
109.474 s. The earlier two-pair supplement measured 629.3 tok/s for
strix at this length, versus 597.8 tok/s here. The four-case medians
meet the revised thresholds. Measuring the gain over production requires
running the production Yuuka path in the same rounds.

All 24 continuations, final argmaxes and 248320-element FP32 logit rows
matched their respective engine's frozen outputs. Both libraries passed
the batched-versus-single-row score and selected-ID check. The QSA
library SHA-256 was
`1f14acec62b0725ee90a9e760617767be3231b586feea45418e8a3a1e7dc5fb3`.
The library with split J16 was
`1961820c066330edcc7669d98b8f93fdcc66e29ee18a6e1175a7632db03bec5d`.

To isolate the indexer, a separate run kept the production sparse
attention and expert kernels on all three arms. A single resident model
rotated the production indexer, four-row scoring alone, and four-row
scoring with the early-exit ballot selector. For each diverse length,
each arm warmed once in the first round and timed one full prefill from
position zero in each of three rounds. The ballot selector switches
at strip position 8192, so both experimental arms execute the same
selection code throughout an 8192-token request. All 27 requests
reproduced the frozen 64 greedy IDs, final argmax and FP32 logit bytes.

| Tokens | Production time / four-row time | Production time / four-row + ballot time | Four-row time / four-row + ballot time |
| ---: | ---: | ---: | ---: |
| 8192 | 0.9955 | 0.9963 | 1.0008 |
| 32901 | 1.0058 | 1.0020 | 1.0006 |
| 65473 | 0.9981 | 1.0090 | 1.0108 |

The entries are medians of within-round ratios. At 65473 the three
speedups of the combined indexer over production were 1.00895, 1.00469
and 1.00931×.
Four-row scoring alone had mixed results across lengths. This run used
the same chunk cap, logical capacity, F16 KV and greedy continuation as
the two-order screen. The compare and HIP library SHA-256 digests were
`e029f5d4143e6f7c2f78442f832be75a6b2ee481183e948b593c8b39b913b3fc` and
`d6cf429521dddc3e0ce391d419bf05c921f7537a1e4b4e7ad78f17b443d56320`.

### Three engine orders at the long-context boundary

Three rounds rotated the adaptive-strip production control, the combined
four-row QSA, register-query and split-J16 candidate, and strix. Each
engine ran first, second and third once. All three served the lengths
below in table order at logical capacity 65600, F16 KV and chunk 512.
Each length received one warmup, one timed prefill and 64 greedy steps.
All 72 continuations, final argmaxes and complete FP32 logit rows matched
the frozen result for the respective engine. The candidate and reference
executables and libraries were the ones identified in the two-order screen.

| Diverse tokens | Production / strix | Candidate / strix | Production time / candidate time |
| ---: | ---: | ---: | ---: |
| 8192 | 1.1417× | 1.1615× | 1.0131× |
| 8223 | 1.1597× | 1.1810× | 1.0183× |
| 12497 | 1.1425× | 1.1694× | 1.0294× |
| 65536 | 1.1533× | 1.1725× | 1.0141× |
| 347 | 1.2272× | 1.2042× | 0.9552× |
| 512 | 1.1738× | 1.1524× | 0.9684× |
| 1337 | 1.1552× | 1.1448× | 0.9662× |
| 4127 | 1.1832× | 1.1157× | 0.9652× |

Each column is a median of ratios computed within the same round. The
first two compare prefill throughput. At 8192 the candidate reached
1.1532, 1.1658 and 1.1615× strix. At 65536 it reached 1.1726, 1.1088
and 1.1725×. The first and second 65536-token candidate prefills took
88.956 and 93.573 seconds. Five-second device readings during their
approximate timed windows had median clocks of 2490 and 2347 MHz at
about 120 W in both. The short prompts all followed the longest case
in this screen and ran slower on the candidate than on production by
the paired medians. All eight candidate medians cleared their respective
targets. The full suite also covers five further diverse lengths and
the original five fixed cases.

### Single Yuuka round against the historical strix baseline

The retained build at `ff6e5f2` served all 18 cases in the AI LXC on
December 5. It used one warmup, three measured repetitions, F16 KV, chunk
512, logical capacity 65600 and a 64-token greedy continuation after every
prefill. Its process finished in 1724.6 seconds including model loading.
All 18 reported continuations, final argmaxes and full FP32 logit rows
matched the corresponding frozen Yuuka outputs.

For each row, divide Yuuka throughput from the median of the three prefill
times by the historical median strix throughput at that length. The strix
revision was `ee30b949e8bf`. Sixteen rows use the five-round baseline
above with the same repetitions, capacity, decode policy, model and input
IDs. The 32901- and 65473-token rows use the two-round partial-chunk
baseline at logical capacity 65537 with two timed repetitions and decode
on the final repetition. These cross-run figures use clocks observed at
different times.

| Corpus | Tokens | Yuuka tok/s | Historical strix tok/s | Throughput ratio |
| --- | ---: | ---: | ---: | ---: |
| Diverse | 8192 | 796.1 | 687.6 | 1.1579× |
| Diverse | 8223 | 781.3 | 680.2 | 1.1485× |
| Diverse | 12497 | 772.5 | 665.6 | 1.1605× |
| Diverse | 16384 | 756.3 | 663.1 | 1.1406× |
| Diverse | 16879 | 736.8 | 659.8 | 1.1166× |
| Diverse | 32768 | 751.9 | 642.0 | 1.1712× |
| Diverse | 32901 | 744.1 | 645.5 | 1.1527× |
| Diverse | 65473 | 731.5 | 629.3 | 1.1625× |
| Diverse | 65536 | 733.1 | 624.4 | 1.1741× |
| Diverse | 347 | 736.2 | 620.1 | 1.1872× |
| Diverse | 512 | 840.3 | 749.2 | 1.1215× |
| Diverse | 1337 | 796.9 | 705.5 | 1.1296× |
| Diverse | 4127 | 782.6 | 690.2 | 1.1339× |
| Fixed | 73 | 380.8 | 287.4 | 1.3246× |
| Fixed | 128 | 586.9 | 403.1 | 1.4559× |
| Fixed | 512 | 868.5 | 780.9 | 1.1121× |
| Fixed | 2048 | 872.0 | 797.4 | 1.0936× |
| Fixed | 8192 | 834.3 | 721.2 | 1.1568× |

All four short diverse cases reached 1.10×. Six of the nine long diverse
cases reached 1.15×. Relative to that target, Yuuka needed to save 13 ms at
8223, 177 ms at 16384 and 665 ms at 16879. The two same-round strix
timings retained before the run stopped were 664.2 tok/s at 12497 and
662.5 tok/s at 16384, giving 1.1630× and 1.1416× respectively.

### Experimental prefill wait on the three long prompts below target

On December 5, a separate gfx1151 build used the retained QSA and MoE
kernels with the [experimental prefill event wait](#host-cpu-time-while-waiting-for-prefill).
It ran the three diverse lengths below 1.15× in the full run. Each length
had one warmup, three timed prefills and a 64-token greedy continuation
after each prefill, with F16 KV and chunk 512. The comparison uses the
same five-round historical strix throughput at each length as the full run.
The measured Yuuka time is the median of the three prefills.

| Diverse tokens | Yuuka prefill, s | Yuuka tok/s | Historical strix tok/s | Retained / strix | Trial / strix |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8223 | 10.376 | 792.5 | 680.2 | 1.1485× | 1.1651× |
| 16384 | 21.604 | 758.4 | 663.1 | 1.1406× | 1.1437× |
| 16879 | 22.010 | 766.9 | 659.8 | 1.1166× | 1.1622× |

At 16384 tokens the trial needed to save another 119 ms to reach 1.15×.
All three continuations, final argmaxes and full FP32 logit rows matched
the retained Yuuka results. Coverage of this build is limited to these
three lengths. The comparison driver SHA-256 was
`e55fd110120a4a72f3ac337031c47924831fce402ed8b29ae66f14a01fd607d6`
and the trial HIP library SHA-256 was
`e7a1e4d6ee20213a75e9e821e72cb3454d3e383e0396b9ee2b05b0fc686e170f`.

### Two complete technical chats through 85281 tokens

The `long-chats` suite renders two Chinese multi-turn chats with the model's
chat template. The user messages include repository documents and source
files. One asks about request handling and the other asks for a prefill
performance handoff. Each request ends at the generation prompt. The input
definitions and frozen token hashes are in
[the chat generator](../../bench/prefill-compare/corpus/chats.go).

The adaptive-strip control at `2594b2c` and strix served both complete inputs
with logical capacity 85345, F16 KV, chunk 512, one warmup, one measured
prefill and 64 greedy steps. Yuuka ran first in the first round and strix
ran first in the second. Both engines reproduced their own 64 IDs, final
argmax and final FP32 logit bytes across the two orders.

| Tokens | Yuuka prefill, s | Strix prefill, s | Yuuka / strix, paired median | Yuuka / strix, tok/s |
| ---: | --- | --- | ---: | --- |
| 39150 | 54.724, 54.704 | 66.254, 66.266 | 1.2110× | 715.5 / 590.9 |
| 85281 | 119.001, 118.200 | 141.274, 141.008 | 1.1901× | 719.1 / 604.2 |

The retained build at `ff6e5f2` also completed these two inputs. With
one warmup and one measured prefill per chat, it took 55.046 s
(711.2 tok/s) at 39150 tokens and 117.413 s (726.3 tok/s) at 85281.
The paired strix ratios above apply to the earlier `2594b2c` run.

The first generated tokens differed across engines on both prompts. A
separate zero-decode pass at the same capacity compared the entire first
248320-element FP32 logit row. The adaptive-strip and prior 16-row Yuuka
executables produced byte-identical rows on both prompts when linked to
the same production HIP library. Its SHA-256 was
`834526d360bceacd653ae7cc37150eede0e5363f8a3d5df9c82e63345876a2da`.

| Tokens | Yuuka top two IDs | Strix top two IDs | Yuuka / strix top-two logit margins | Cosine | Shared top 10 |
| ---: | --- | --- | --- | ---: | ---: |
| 39150 | 104575, 103715 | 103715, 104575 | 0.04926 / 0.11523 | 0.9977683 | 10 |
| 85281 | 103715, 97149 | 97149, 103715 | 0.11258 / 0.06079 | 0.9964730 | 10 |

### Q6_K weight staging at full and partial chunk sizes

On December 5, a gfx1151 replay assigned eight adjacent lanes to the
packed words of each Q6_K channel. Each lane read the low and high bits
once for four regions of a 128-value half block. Both arms used the same
GGUF bytes, quantized activation and WMMA accumulation order. Each event
interval covered five different real weight matrices of one shape. All
75 matrix and row-count combinations produced identical finite FP32
outputs for the nonuniform synthetic activation.

| Rows | QKV, 2560 → 10240 | Gate, 2560 → 6144 | SSM output, 6144 → 2560 |
| ---: | ---: | ---: | ---: |
| 133 | 1.0454× | 1.0620× | 1.0104× |
| 209 | 1.0681× | 1.0444× | 1.0105× |
| 347 | 1.0537× | 1.0429× | 0.9044× |
| 449 | 1.0673× | 1.0626× | 1.0429× |
| 512 | 1.0515× | 1.0462× | 1.0231× |

Five warmup pairs preceded 19 alternating timed pairs. Each entry is the
median of production time divided by candidate time. At 512 rows the
five QKV projections took 7.648 and 7.277 ms and
the gate projections took 4.837 and 4.624 ms. The irregular lengths
32901 and 65473 leave final chunks of 133 and 449 rows. The SSM output
regressed at 347 rows, so the complete-request trial selects only the
two 2560-input projections. The replay executable SHA-256 was
`e58cf5faae35e18eba5671f33f5dec2489c740592989c16b9ba4281f8f27387b`.

A single resident model then switched weight staging only on those two
projections for 128–512 rows. Each arm warmed once per length. Three
pairs timed a complete diverse prefill from position zero at capacity
65600 with F16 KV, chunk 512 and a 64-step greedy continuation. All
18 results reproduced the frozen token IDs, final argmax and FP32 logit
bytes.

| Tokens | Production time / grouped time, three pairs | Paired median | Median time saved |
| ---: | --- | ---: | ---: |
| 8192 | 0.9961, 1.0078, 1.0087 | 1.0078× | 80 ms |
| 32901 | 0.9986, 0.9972, 0.9981 | 0.9981× | −83 ms |
| 65473 | 1.0001, 0.9579, 1.0053 | 1.0001× | 7 ms |

The 32901-token request slowed in all three pairs and the 65473-token
median saved 7 ms over roughly 90 seconds.
Production keeps the original Q6_K staging. The experimental comparison
executable and library SHA-256 values were
`eafb4912773e922d3fd873dc57cfb546635b6398941faa6200d722bef15c091d` and
`2613f34b620787d19ccb6d3577da4674ed5c67de7d016bc87f456141501e42bf`.

### Host CPU time while waiting for prefill

A December 5 trial on the same gfx1151 AI container used the adaptive-strip
planner and the QSA and MoE kernels from `2594b2c`. Both arms ran in one
resident process with F16 KV, capacity 65600, chunk 512 and zero decode
steps. For chunks of at least 128 rows, the experimental arm queried the
completion event and slept for 500 µs between queries. On completion it
called the same event wait as the control. Each length ran one warmup per
arm and four measured pairs from position zero, alternating arm order.

| Diverse tokens | Control / polling prefill, s | Control / polling process CPU, s | Paired speedup |
| ---: | ---: | ---: | ---: |
| 8192 | 10.804 / 10.801 | 10.855 / 0.130 | 0.9982× |
| 32901 | 45.355 / 44.473 | 45.205 / 0.505 | 1.0218× |
| 65473 | 93.541 / 91.130 | 93.485 / 1.015 | 1.0108× |

The time columns give the median for each arm. Process CPU seconds cover
all threads from request submission through the response, as measured by
`/proc/PID/stat`. The speedup uses the median control-to-polling prefill
time ratio within pairs. Each of the 30 requests returned the frozen
first token for its length. All ten prefill logit rows at each length
matched byte for byte. The comparison binary and trial library SHA-256
digests were `e55fd110120a4a72f3ac337031c47924831fce402ed8b29ae66f14a01fd607d6`
and `0fe146248f038d53d950014a5c1c75f977ad9d099c5ddd15bba8467922eb05a9`.
The candidate at `ff6e5f2` uses the original event wait.

### Other replays on long diverse prefixes

A separate five-arm experiment measured overlap among shared and routed
expert work, GDN gates and QSA projections. Each arm replayed the same
final 512 tokens after restoring one resident model's recurrent state and
page table. The schedule starting independent work earliest and overlapping
all three groups gave median paired speedups of 1.0118×, 1.0181× and
1.0174× over serial at prompt lengths 8192, 32768 and 65536. All five
rotations matched the serial last-token logits at each length.

A whole-request A/B used the 16-row QSA strip in both arms and switched
only the experimental schedule, from serial to `early-both-qsa`. Each
arm opened a fresh process with capacity 65600 and F16 KV, then served
the 16384- and 65536-token diverse prefixes in that order, from position
zero. Each request ran one warmup, one timed prefill, chunk 512 and zero
decode steps. Three pairs alternated which arm ran first. Every timed
request reproduced its independent production FP32 logit row byte for
byte. The experimental compare and HIP library SHA-256 digests were
`a98307853219a8689798bed0fc5c8ac29be9d99bdcdfd9a459562656bd8ca8f1`
and `7bbddc2f4378434f57feafa741db3e29f06b783045169cc9cc282d67bb12d62c`.

| Tokens | Serial median, s | Overlap median, s | Serial / overlap in pair order | Paired median | Median saving, s |
| ---: | ---: | ---: | --- | ---: | ---: |
| 16384 | 21.519 | 21.779 | 1.0733, 0.9646, 0.9822 | 0.9822 | −0.387 |
| 65536 | 93.129 | 91.659 | 1.0394, 0.9938, 1.0376 | 1.0376 | 3.451 |

At 65536 tokens two of three pairs saved over three seconds. At 16384
tokens two pairs regressed. The global schedule remains experimental.
A separate 65536-token comparison then ran the overlap arm directly
against strix, once in each engine order. Each engine used a fresh
process with one warmup, one timed prefill, zero decode steps and the
same logical capacity and KV format. Yuuka took 93.307 and 90.372 s.
Strix took 103.289 and 103.993 s. The two paired throughput ratios were
1.1070 and 1.1507×, with a median of 1.1288× (713.8 and 632.3 tok/s).
The median gap to 1.20× was 5.472 s. Both engines matched their own
independent finite FP32 prefill logits byte for byte in both pairs.
Combining overlap with the 128-row QSA strip remains unmeasured.

Splitting the gate and up work between waves in the J16 expert kernel
gave the following mixed J16/J32 launch times relative to production.
The benchmark replayed the model's frozen Q8 activations, selected
experts and GGUF weights. Both Q8 activation arrays matched. Each entry
is the median speedup over sixteen alternating pairs.

| Diverse prefix + rows | Layer 2, IQ2_S | Layer 7, IQ3_XXS | Layer 17, IQ3_S |
| --- | ---: | ---: | ---: |
| 8192 + 512 | 1.0304 | 1.0154 | 1.0177 |
| 12288 + 209 | 1.0307 | 1.0151 | 1.0408 |

In a separate layer-2 replay at 8192+512, sending experts with at most
two or four assignments to a dedicated small kernel reproduced the Q8
results. The complete launches, including partitioning, reached 0.7811×
and 0.8817×. The original mixed launch was faster at both cutoffs.

Packing the 95 BF16 HC up matrices added 622,592,000 resident bytes in
an isolated replay with actual model weights and seeded activations.
Three warmups preceded nine alternating pairs. With reconstructed norms
and packed down weights on both arms, the 95-layer chain at 512 rows
took 79.63 and 75.94 ms (1.0488× paired). At 209 rows it took 23.68
and 21.38 ms (1.1083×). The FP32 intermediates checked by the replay
matched at each layer. These figures cover the HC chain only.

## Reproduction

Build from the commit containing this report and its benchmark runners.
The recorded runtime commit identifies the inference implementation under
measurement. Use
`MODEL_1` and `MODEL_2` for the absolute shard paths, `STRIX_ROOT` for
the reference checkout at the recorded commit, `DIVERSE_TOKENS` for the
diverse token stream described above, and `RESULTS` for a writable output
directory. The reference build must contain the HIP-enabled shared
libraries in `build/bin`.

```bash
mkdir -p "$RESULTS"
sha256sum "$MODEL_1" "$MODEL_2"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_ARCHITECTURES=gfx1151
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
go build ./...
go build -tags hip ./...
go vet ./...
go vet -tags hip ./...
go test ./...
go test -race ./...
go test -race -tags hip ./...

export YUUKA_TEST_QWEN4_MODEL="$MODEL_1"
export YUUKA_TEST_LLAMA_ROOT="$STRIX_ROOT"
go test -count=1 -v -timeout 20m ./model/qwen4exp -run '^TestRealQwen4ExpCPUAlignment$'
go test -count=1 -v -timeout 20m -tags hip ./engine/gpu -run '^TestRealQwen4ExpGPU(Decode|Prefill)$'
go test -count=1 -tags hip -race ./serving ./cmd/yuuka-server -run '^TestQwen4'

go build -tags hip -o "$RESULTS/yuuka-compare" ./bench/prefill-compare
lib="$STRIX_ROOT/build/bin"
c++ -std=c++17 -O3 -Wall -Wextra -Werror -I"$STRIX_ROOT/include" \
  -I"$STRIX_ROOT/ggml/include" bench/prefill-compare/llama/driver.cpp \
  -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml -o "$RESULTS/strix-compare"
"$RESULTS/yuuka-compare" -model "$MODEL_1" -tokens "$RESULTS/prompt.i32" \
  -prompt 8192 -write-tokens
sha256sum "$RESULTS/prompt.i32"
measure=bench/prefill-compare/measure.py
for n in 73 128 347 512 513 1337 2048 2113 4127 8192; do
  python3 "$measure" "$RESULTS" "strix-$n" "$RESULTS/strix-compare" \
    "$MODEL_1" "$RESULTS/prompt.i32" "$n" 512 1 3 "$RESULTS/strix-$n.f32" 64 greedy
  python3 "$measure" "$RESULTS" "yuuka-direct-$n" "$RESULTS/yuuka-compare" \
    -model "$MODEL_1" -tokens "$RESULTS/prompt.i32" -prompt "$n" -chunk 512 \
    -warmup 1 -reps 3 -decode 64 -decode-greedy
  if [ "$n" = 512 ] || [ "$n" = 8192 ]; then
    python3 "$measure" "$RESULTS" "yuuka-graph-$n" "$RESULTS/yuuka-compare" \
      -model "$MODEL_1" -tokens "$RESULTS/prompt.i32" -prompt "$n" -chunk 512 \
      -warmup 1 -reps 3 -decode 64 -decode-greedy -graph
  fi
done

for n in 73 347 512 1337 2048 2113 4127 8192; do
  python3 "$measure" "$RESULTS" "strix-diverse-$n" "$RESULTS/strix-compare" \
    "$MODEL_1" "$DIVERSE_TOKENS" "$n" 512 1 3 "$RESULTS/strix-diverse-$n.f32" 64 greedy
  python3 "$measure" "$RESULTS" "yuuka-diverse-$n" "$RESULTS/yuuka-compare" \
    -model "$MODEL_1" -tokens "$DIVERSE_TOKENS" -prompt "$n" -chunk 512 \
    -warmup 1 -reps 3 -decode 64 -decode-greedy
done

for n in 2048 4127 8192; do
  python3 "$measure" "$RESULTS" "yuuka-service-1024-$n" "$RESULTS/yuuka-compare" \
    -model "$MODEL_1" -tokens "$RESULTS/prompt.i32" -prompt "$n" -chunk 1024 \
    -warmup 1 -reps 3 -decode 64 -decode-greedy
done

go test -c -tags hip -o "$RESULTS/qwen4-gpu.test" ./engine/gpu
go test -c -tags hip -o "$RESULTS/qwen4-serving.test" ./serving
python3 "$measure" "$RESULTS" attribution "$RESULTS/qwen4-gpu.test" \
  -test.v -test.run '^$' -test.bench '^BenchmarkRealQwen4GPUAttribution$' -test.benchtime 1x
python3 "$measure" "$RESULTS" prefix-ttft "$RESULTS/qwen4-serving.test" \
  -test.v -test.run '^$' -test.bench '^BenchmarkRealQwen4GPUPrefixTTFT$' -test.benchtime 1x
YUUKA_QWEN4_PROFILE_PREFIX=7680 "$RESULTS/qwen4-gpu.test" \
  -test.v -test.run '^$' -test.bench '^BenchmarkRealQwen4GPUAttribution$' -test.benchtime 1x
go build -tags hip -o "$RESULTS/yuuka" ./cmd/yuuka
"$RESULTS/yuuka" run --model "$MODEL_1" --backend hip --graph --chat \
  --prompt 'What is the capital of France?' --temperature 0 --max-tokens 16 --chunk-size 512
# Screen the current flattened schedules. Policy 0 uses dual buckets.
for policy in 0 16 32; do
  variant="$RESULTS/flat-$policy"
  cmake -S . -B "$variant" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
    -DCMAKE_HIP_FLAGS="-DYUUKA_MOE_FLAT_POLICY=$policy"
  cmake --build "$variant" --target yuuka_moe_sweep -j"$(nproc)"
  for mode in split fused; do
    flags=()
    if [ "$mode" = fused ]; then flags+=(--fused); fi
    for pair in iq2s:iq4nl iq3s:q2_0; do
      "$variant/yuuka_moe_sweep" --compact --route mmq --diverse-skew "${flags[@]}" \
        --dtype "${pair%:*}" --down-dtype "${pair#*:}" \
        --experts 512 --used 10 --hidden 2560 --ffn 640 \
        --rows 347,512 --tile-j 16
    done
  done
  for n in 347 512 1337; do
    LD_LIBRARY_PATH="$variant:${LD_LIBRARY_PATH:-}" "$RESULTS/yuuka-compare" \
      -model "$MODEL_1" -tokens "$DIVERSE_TOKENS" -prompt "$n" -chunk 512 \
      -warmup 1 -reps 3 -decode 64 -decode-greedy
  done
  LD_LIBRARY_PATH="$variant:${LD_LIBRARY_PATH:-}" "$RESULTS/yuuka-compare" \
    -model "$MODEL_1" -tokens "$RESULTS/prompt.i32" -prompt 512 -chunk 512 \
    -warmup 1 -reps 3 -decode 64 -decode-greedy
done
```

The historical per-expert tile sweep belongs to its recorded runtime.
To repeat its `--tile-j 16|32|64` comparison, use the earlier checkout
from the relevant table. In the current compact route that flag
supplies the planner tile width and the build policy selects the
flattened schedule used in the commands above.

Divide prompt length and 64 by the medians of `samples_ns` and
`decode_samples_ns` in seconds, respectively. Use the median of
`ttft_samples_ns` for TTFT. The measurements are in `.out` and
`.memory.json` files named by the supplied label.

The fixture-enabled GPU regression uses the Qwen3.5-4B Q4_K_M and
Qwen3.6-35B-A3B UD-IQ2_XXS fixtures from their model reports. The short-tail
and FP16 controls use GPU runners at `260094f` and `ac659b7`. Each runner
links to its own HIP library. The `260094f` runner uses the greedy-reporting
driver from `ac659b7`. Build the narrow Q8 runner and record the MoE decode
rows from the accepted Phase 4 tree at `39f92b3`. Give the runners absolute
paths and the MoE recording an empty directory.

```bash
(
  cd "$PHASE4_SOURCE"
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_ARCHITECTURES=gfx1151
  cmake --build build -j"$(nproc)"
  go build -tags hip -o "$NARROW_Q8_CONTROL" ./bench/prefill-compare
  YUUKA_TEST_MOE_MODEL="$MOE_MODEL" YUUKA_TEST_MOE_DECODE_RECORD=1 \
    YUUKA_TEST_MOE_DECODE_CONTROL_DIR="$MOE_CONTROL_DIR" \
    go test -count=1 -tags hip ./engine/gpu -run '^TestGPUMoEDecodeMatchesControl$'
)

export YUUKA_TEST_MODEL="$QWEN35_MODEL" YUUKA_TEST_MOE_MODEL="$MOE_MODEL"
export YUUKA_TEST_MOE_DECODE_CONTROL_DIR="$MOE_CONTROL_DIR"
export YUUKA_TEST_PREFILL_CONTROL="$SHORT_TAIL_CONTROL"
export YUUKA_TEST_PREFILL_FP16_CONTROL="$FP16_CONTROL"
export YUUKA_TEST_PREFILL_NARROW_CONTROL="$NARROW_Q8_CONTROL" YUUKA_TEST_KV=f16
go test -count=1 -v ./model/qwen35 -run '^TestQwen35MoEGoldenGeneration$'
go test -p 1 -count=1 -tags hip -timeout 35m \
  ./engine/gpu ./backend/hip ./serving ./cmd/yuuka ./cmd/yuuka-server
export YUUKA_TEST_SPM_VOCAB="$STRIX_ROOT/models/ggml-vocab-llama-spm.gguf"
go test -p 1 -count=1 -race -tags hip -timeout 90m ./...
```

`HISTORICAL_NARROW_Q8_CONTROL` is built at `ba37822` against its own HIP
library. It reproduces the historical zero-bound failure described above.

```bash
YUUKA_TEST_MODEL="$QWEN35_MODEL" YUUKA_TEST_PREFILL_NARROW_CONTROL="$HISTORICAL_NARROW_Q8_CONTROL" \
  go test -count=1 -tags hip ./engine/gpu -run '^TestGPUNarrowQ8PairMatchesControl$'
```

## Known limits

- One model quantization and one gfx1151 device. The P7 release comparison
  covered up to 8192 tokens. The December 5 three-round screen covered
  diverse prompts up to 16879 tokens. The 65536-token section covers a
  production screen and five paired rounds with an experimental QSA strip.
  The 32901- and 65473-token supplements have two pairs each, and the
  independent 16330-token chat prompt has three. Two complete technical
  chats at 39150 and 85281 tokens have two engine orders on the adaptive-strip
  control. The combined prefill kernel screen has three orders at eight
  diverse lengths.
- Release comparison uses one fixed text stream, one request, F16 main KV,
  and chunk size capped at 512. The serving TTFT result uses an exact
  512-token prefix and one active request.
- The CPU/GPU and direct/graph correctness thresholds are documented in
  [testing.md](../testing.md) and enforced by the tests. The release comparison
  compares reported greedy token IDs. Attribution uses device events and
  the per-operation times include their measurement effects.
