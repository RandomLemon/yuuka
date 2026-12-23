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
- Keep int8 MMQ for IQ4_NL expert down and keep the current expert prefill
  route table recorded in the prefill attribution instead of a tile-dequant
  BF16 WMMA routed-expert kernel. On
  three frozen IQ4_NL down (640 -> 2560) snapshots at 512 rows (`layer_02` on
  the fixed prompt and diverse stream, `layer_15` on the diverse stream, 30
  timed repetitions, conversion-inclusive GPU time including activation cast
  or quantization, commit `8f92895`), BF16 WMMA took `1.7479 / 2.7829 / 2.0784 ms`
  against int8 MMQ at `1.5831 / 2.4050 / 1.8338 ms`, slower on every snapshot
  despite lower RMSE (`3.88e-5` to `9.30e-5` vs `1.60e-4` to `3.76e-4`). The
  BF16 IQ4_XS/Q4_K/Q5_K gate/up prototype likewise lost to int8 on Q5_K/IQ4_XS
  (`-7%` / `-22%` in commit `3ab4cd7`); its later Q4_K G2 repack variant reached
  only `2.78` vs `2.93 ms` at cosine `0.99998` (commit `ffdc9a4`), below the
  promotion gate, and K-quant gate/up prefill now uses the F16 WMMA route recorded in the
  prefill attribution. The standalone prototype sources and their LUT A/B
  compile option were removed once their decisions were recorded here.
- Keep HIP Graph opt-in. All four warm decode comparisons differ by less than
  0.3%, with the same reported token IDs. The earlier 16-step correctness run
  at `39f92b3` recorded 14.389 direct and 23.097 graph tok/s after a
  three-token prompt. The release table uses one warmup and 64 decode steps.

## Follow-up trial records

The chronological follow-up measurements that were formerly part of this report
now live in the [trials/](qwen3.8_flash_next_iq3_s/trials/) tree. Every
measurement, environment field, and decision is preserved verbatim there. The
headings below are pointers so prose links keep resolving.

## Prefill optimization follow-up

[Moved to the trial log](qwen3.8_flash_next_iq3_s/trials/prefill-optimization-follow-up.md).

## HC, MoE and sparse QSA follow-up

[Moved to the trial log](qwen3.8_flash_next_iq3_s/trials/hc-moe-sparse-qsa-follow-up.md).

## Long-context prefill baseline, December 4

[Moved to the trial log](qwen3.8_flash_next_iq3_s/trials/long-context-prefill-baseline.md).

### Single Yuuka round against the historical strix baseline

[Moved to the December 5 trial record](qwen3.8_flash_next_iq3_s/trials/long-context-prefill-baseline.md#single-yuuka-round-against-the-historical-strix-baseline).

### Experimental prefill wait on the three long prompts below target

[Moved to the experimental prefill wait record](qwen3.8_flash_next_iq3_s/trials/long-context-prefill-baseline.md#experimental-prefill-wait-on-the-three-long-prompts-below-target).

## Reproduction

Build from the commit containing this report and its benchmark runners.
The recorded runtime commit identifies the inference implementation under
measurement. Use
`MODEL_1` and `MODEL_2` for the absolute shard paths, `STRIX_ROOT` for
the reference checkout at the recorded commit, `DIVERSE_TOKENS` for the
diverse token stream described in the [HC, MoE and sparse QSA follow-up
record](qwen3.8_flash_next_iq3_s/trials/hc-moe-sparse-qsa-follow-up.md#hc-moe-and-sparse-qsa-follow-up), and `RESULTS` for a writable output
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
  covered up to 8192 tokens. The [December 5 three-round screen](qwen3.8_flash_next_iq3_s/trials/long-context-prefill-baseline.md#three-round-comparison-at-all-13-lengths)
  covered diverse prompts up to 16879 tokens. The [65536-token section](qwen3.8_flash_next_iq3_s/trials/long-context-prefill-baseline.md#diverse-prompts-through-65536-tokens)
  covers a production screen and five paired rounds with an experimental QSA
  strip. The [32901- and 65473-token supplements](qwen3.8_flash_next_iq3_s/trials/long-context-prefill-baseline.md#partial-chunks-near-32768-and-65536-tokens)
  have two pairs each, and the [independent 16330-token chat prompt](qwen3.8_flash_next_iq3_s/trials/long-context-prefill-baseline.md#an-independent-16330-token-chat-prompt)
  has three. [Two complete technical chats](qwen3.8_flash_next_iq3_s/trials/long-context-prefill-baseline.md#two-complete-technical-chats-through-85281-tokens)
  at 39150 and 85281 tokens have two engine orders on the adaptive-strip
  control. The combined prefill kernel screen has three orders at eight
  diverse lengths.
- Release comparison uses one fixed text stream, one request, F16 main KV,
  and chunk size capped at 512. The serving TTFT result uses an exact
  512-token prefix and one active request.
- The CPU/GPU and direct/graph correctness thresholds are documented in
  [testing.md](../testing.md) and enforced by the tests. The release comparison
  compares reported greedy token IDs. Attribution uses device events and
  the per-operation times include their measurement effects.
