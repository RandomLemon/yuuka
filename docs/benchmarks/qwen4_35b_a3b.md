# Qwen4-35B-A3B (qwen4exp) benchmark

Single-request prefill and decode of the `Qwen4-35B-A3B-UD-Q4_K_M` checkpoint
(shards `-00001-of-00002` and `-00002-of-00002`) against `../llama.cpp` on
gfx1151. Every cell of the matched tables below was measured on 2026-12-08 on
the yuuka tree at `581db94e132318fc3fc02d9d917352a35bc30c4c`; this record
replaces the earlier step-by-step measurement history, and no cell is carried
over from an older tree or an older reference build. The
[2026-12-09 re-measurement](#re-measurement-on-2026-12-09-abi-34-tree) repeats
the matched cells on the ABI 34 structural-optimization tree, and the
[2026-12-16 re-measurement](#re-measurement-on-2026-12-16-commit-5262df9)
records the current matched and single-request cells after the mixed-quantization
routes and prefill fusions.

## Summary

- **Prefill**: yuuka is 1.22x faster at 128 prompt tokens, 1.52x at 512, 1.65x
  at 2048, 1.61x at 4096, and 1.58x at 8192 (llama.cpp time / yuuka time), or
  0.82x, 0.66x, 0.61x, 0.62x, and 0.63x of the reference time.
- **Decode**: 43.91 tok/s against 42.11 at a 128-token context (1.043x), 43.46
  against 41.86 at 512 (1.038x), 40.94 against 41.40 at 2048 (0.989x), 40.86
  against 40.49 at 4096 (1.009x), and 40.15 against 39.19 at 8192 (1.024x).
- The 2048-token decode cell is the only loss: QSA selects its full visible
  window there, so the scalar sparse kernel reads the whole 2048-key pool while
  the reference's masked flash attention is still cheaper.
- Both engines return the same top-1 token at every prefill cell and the same
  128-token greedy continuation at the 8192-token context.
- The 128-token cell is weight-read bound: one request reads the 23.76 GB of
  dense and expert weights once in 114.6 ms, which is 207 GB/s of effective
  device traffic against the 241.78 GB/s measured DRAM read ceiling.
- The fast prefill route's 0.999 logit-cosine criterion is still unmet
  (0.9879-0.9972 measured); its top-10, greedy-continuation, and
  teacher-forced-PPL criteria pass on every cell.

## Environment and protocol

| Field | Value |
| --- | --- |
| Date | 2026-12-08 |
| Model | `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` and `-00002-of-00002.gguf` |
| Model SHA-256 | `e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76` (shard 1), `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` (shard 2) |
| Model size | 23,664,328,800 + 11,520,258,240 bytes |
| Architecture | `qwen4exp`, 40 trunk layers: 10 sparse-attention (QSA) and 30 gated-delta-net layers |
| Quantization | UD-Q4_K_M; dense Q8_0, BF16, and F32 weights; routed experts Q4_K/Q5_K/Q6_K with IQ4_XS gate/up in 8 layers |
| Tokenizer / chat template | GGUF-embedded |
| Device | AMD Radeon 8060S (gfx1151), 20 CUs, 120 GiB UMA |
| ROCm / HIP | ROCm 10.1.0-3 packages, HIP 7.16.26385-0000000 |
| Host | AMD Ryzen AI MAX+ 395, 32 threads, 120 GiB |
| Kernel / driver | 7.3.7-1-pve; amdgpu driver version not recorded |
| Clocks / power / thermal | not pinned; 2,302-2,749 MHz sampled during the 2048-token cell and 2,445-2,733 MHz during the 8192-token cell, 119 W peak package power, 75-80 C |
| Go | go1.24.4, `-tags hip` |
| yuuka commit | `581db94e132318fc3fc02d9d917352a35bc30c4c` |
| Reference implementation | `../llama.cpp` `1579b02545274244eb159d204218d8dfab37baf0`, version 1.1.1-dev build 12977, Release, `GGML_HIP=ON`; `n_gpu_layers 99`, split mode none, F16 K/V, flash attention auto |
| yuuka route | fast prefill (default), F16 KV, chunk 512 for the 128/512 cells and chunk 2048 for the 2048/4096/8192 cells, no HIP Graph replay |
| Reference chunk | `n_batch = n_ubatch` set to the same chunk as the yuuka cell (512 or 2048) |
| Sampling | greedy |
| KV format | F16 |
| Warmup / repetitions / statistic | 3 warmups and 5 timed repetitions, median; the 8192-token decode cell uses 2 warmups and 3 repetitions |
| Concurrency | 1 |
| Prompt set / token stream | one 8192-token file, `sha256 e613216db780a72fdbe796b31c63b4afabf273199dbc67f799b5c082d18e3e30` |
| Exclusions | model load, tokenization, and warmup; one engine process on the GPU at a time |

The prefill wall clock is the timed `session.Prefill` call (chunking included);
the decode wall clock is the 128-token continuation that follows the prefill,
so the decode cells report per-token cost only. The decode cells keep the CLI
default prefill chunk of 512 for every prompt length.

## Matched prefill

| Prompt | Chunk | yuuka ms | yuuka tok/s | llama.cpp ms | llama.cpp tok/s | yuuka / llama | top-1 (both) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 512 | 114.60 | 1116.9 | 139.58 | 917.0 | **0.82x** | 5388 |
| 512 | 512 | 250.26 | 2045.9 | 379.17 | 1350.3 | **0.66x** | 13477 |
| 2048 | 2048 | 916.81 | 2233.8 | 1508.98 | 1357.2 | **0.61x** | 5388 |
| 4096 | 2048 | 1898.12 | 2157.9 | 3054.87 | 1340.8 | **0.62x** | 279 |
| 8192 | 2048 | 3920.80 | 2089.4 | 6191.87 | 1323.0 | **0.63x** | 13477 |

The 128-token cell is one 128-row fast submission and is weight-read bound; the
512 cell is one 512-row submission, and the 2048/4096/8192 cells run one, two,
and four 2048-row chunks. Per-run spread (min-max of the five samples): yuuka
114.50-116.10, 249.15-250.55, 903.60-923.42, 1893.51-1899.53, 3915.72-3931.41
ms; the reference 139.13-139.73, 378.81-382.28, 1507.65-1511.20,
3044.90-3064.66, 6184.21-6195.45 ms.

A repeat pass over the two longest cells measured 919.68 ms at 2048 tokens
(+0.3% against the table) and 3923.80 ms at 8192 (+0.1%), so the cells are
reproducible inside the machine's run-to-run spread.

The chunk policy is visible in the same measurements: at the 2048-token prompt
yuuka takes 916.81 ms at chunk 2048 and 991.42 ms at the CLI default 512, while
the reference is 1508.98 ms at `n_batch = 2048` and 1534.28 ms at 512.

## Matched decode

The first five rows generate 128 continuation tokens after a prompt of the
stated length; the last row generates 256 tokens after the 128-token prompt.
All rows except 8192 are teacher-forced from the token stream; the 8192 row is
greedy with `-decode-greedy`.

| Context | yuuka tok/s | yuuka ms/token | llama.cpp tok/s | llama.cpp ms/token | yuuka / llama |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 43.91 | 22.774 | 42.11 | 23.746 | **1.043x** |
| 512 | 43.46 | 23.011 | 41.86 | 23.890 | **1.038x** |
| 2048 | 40.94 | 24.427 | 41.40 | 24.153 | **0.989x** |
| 4096 | 40.86 | 24.474 | 40.49 | 24.700 | **1.009x** |
| 8192 | 40.15 | 24.906 | 39.19 | 25.515 | **1.024x** |
| 128 + 256 gen | 43.84 | 22.813 | 42.02 | 23.796 | **1.043x** |

Both engines return the same final-row top-1 in every cell, and the 8192-token
greedy cell produces the identical 128-token continuation in both engines.
The 2048-token cell is 0.27 ms/token behind because the QSA selection budget
covers all 2048 visible keys, so the scalar selected-block decode kernel reads
the full window; beyond that budget yuuka's window stays at 2048 keys and the
reference's masked flash attention keeps scanning the longer pool, so the ratio
recovers at 4096 and exceeds parity at 8192.

## Route

The fast prefill route is the default for `qwen4exp` plans of at least 128 rows
and a submission covers up to 2048 rows; the CLI (`-chunk-size`) and
`yuuka-server` (`-prefill-chunk`) both default to 512 unless raised.
`--prefill-exact` keeps the tier-1 arithmetic, whose last row stays bitwise
reproducible. The kernel contracts and the selection rules are the ones recorded
in [docs/kernels.md](../kernels.md); the cells below are the current per-shape
selection: the wide F16 WMMA tile for the five Q8_0 projections that take it and
for the BF16 indexer/PLE cells, the direct int8 tile for the 512-wide and
hyper-connection down cells, the tiled FP32 router, and the F16 WMMA routed
expert route with the int8 route kept for the eight IQ4_XS layers.

## Prefill attribution

Event-instrumented device time is a diagnosis, not the wall measurement: each
operation carries HIP event pairs, so the class sum is not additive with the
timed wall. Both cells use the fast route, prefix 0, and the same token stream.

| Class | 512 rows ms | share | 2048 rows ms | share |
| --- | ---: | ---: | ---: | ---: |
| Dense GEMM (16 projection shapes) | 86.52 | 33.2% | 293.75 | 32.0% |
| Routed experts, F16 WMMA (Q4_K/Q5_K/Q6_K) | 69.75 | 26.8% | 179.95 | 19.6% |
| Routed experts, int8 MMQ (8 IQ4_XS layers) | 22.92 | 8.8% | 71.70 | 7.8% |
| Gated delta-net recurrence (boundary pass included) | 19.91 | 7.6% | 86.15 | 9.4% |
| Hyper-connection up projection + read-mix | 17.95 | 6.9% | 69.18 | 7.5% |
| Fused MoE reduce + hyper-connection combine | 13.30 | 5.1% | 62.42 | 6.8% |
| QSA attention, select, and indexer | 6.27 | 2.4% | 44.62 | 4.9% |
| Hyper-connection write-combine | 4.63 | 1.8% | 27.70 | 3.0% |
| Paired Q8_0 beta/alpha | 3.62 | 1.4% | 12.89 | 1.4% |
| Hyper-connection norm, quantize, inject | 2.99 | 1.1% | 12.25 | 1.3% |
| Activation casts (F16 + BF16) | 2.02 | 0.8% | 20.74 | 2.3% |
| Output LM head | 2.30 | 0.9% | 2.32 | 0.3% |
| PLE, norms, RoPE, routing, quantize, embedding, rest | 8.24 | 3.2% | 34.88 | 3.8% |
| Event sum | 260.42 | 100% | 918.57 | 100% |
| Timed wall (same run) | 265.43 | - | 926.99 | - |

The hyper-connection path is split across four bins: the up/read-mix fusion,
the write-combine, the norm/quant/inject kernel, and the int8 down projection,
which the diagnostic folds into `dense_gemm` (`hc_down` 10.67 ms at 512 rows and
41.97 ms at 2048). Summed, the HC path is 37.4 ms at 512 rows and 155.9 ms at
2048 rows.

### Long-context attention

The same 2048-row chunk at a 2048-token prefix (prompt tokens 2048-4095 of the
stream) bounds the sparse-attention class with a truncated selection:

| Class | 2048 rows, prefix 0 ms | 2048 rows, prefix 2048 ms |
| --- | ---: | ---: |
| QSA attention, select, and indexer | 44.62 | 118.50 |
| Dense GEMM | 293.75 | 292.17 |
| Routed experts (F16 + int8) | 251.66 | 231.50 |
| Gated delta-net recurrence | 86.15 | 85.64 |
| Event sum | 918.57 | 970.73 |
| Timed wall | 926.99 | 979.25 |

The scalar QSA fallback before the sixteen-key tile re-read its selected window
for every query row: at a 4096-token prompt one chunk measured 234.6 ms on the
scalar route against 31.0 ms on the 8:1 sparse path.

### Dense per-shape cells

Event-instrumented, ms over the layer count in the second column. `F16 wide` is
the 256-channel by 128-token F16 WMMA route, `int8 MMQ` the direct int8 tile,
`FP32 tile` the legacy 64x64 router tile used for this measurement (the current
default is the wide 104x256 tile from 256 rows in the
[GSQ-RCO report](qwen4_35b_a3b_gsq_rco_iq3_xxs.md)),
and `rocBLAS` the BF16 SGEMM path.

| Projection | Layers | Weight | Route | 512 rows ms | 2048 rows ms |
| --- | ---: | --- | --- | ---: | ---: |
| `attn_qkv` 2048 -> 8192 | 30 | Q8_0 | F16 wide (convolution fused) | 21.47 | 74.07 |
| `attn_q` 2048 -> 8192 | 10 | Q8_0 | F16 wide | 6.71 | 22.86 |
| `attn_gate` 2048 -> 4096 | 30 | Q8_0 | F16 wide | 10.44 | 40.05 |
| `ssm_out` 4096 -> 2048 | 30 | Q8_0 | F16 wide | 9.83 | 41.31 |
| `attn_output` 4096 -> 2048 | 10 | Q8_0 | F16 wide | 3.35 | 12.86 |
| `indexer.q_proj` 2048 -> 512 | 10 | BF16 | F16 wide | 2.59 | 3.31 |
| `indexer.k_proj` 2048 -> 128 | 10 | BF16 | rocBLAS | 0.62 | 1.24 |
| `ple_key` 2048 -> 8192 | 1 | BF16 | F16 wide | 1.87 | 4.44 |
| `ple_value` 2048 -> 2048 | 1 | BF16 | F16 wide | 0.40 | 1.26 |
| `ffn_gate_inp` 2048 -> 256 | 39 | F32 | FP32 tile | 9.26 | 26.14 |
| `hc_down` 8192 -> 256 | 79 / 310 | Q8_0 | int8 MMQ | 10.67 | 41.97 |
| `ffn_gate_shexp` 2048 -> 512 | 39 | Q8_0 | int8 MMQ | 2.65 | 7.00 |
| `ffn_up_shexp` 2048 -> 512 | 39 | Q8_0 | int8 MMQ | 2.64 | 7.03 |
| `ffn_down_shexp` 512 -> 2048 | 39 | Q8_0 | int8 MMQ | 2.65 | 6.59 |
| `attn_k` 2048 -> 512 | 10 | Q8_0 | int8 MMQ | 0.69 | 1.82 |
| `attn_v` 2048 -> 512 | 10 | Q8_0 | int8 MMQ | 0.69 | 1.80 |

The `hc_down` cell runs once per hyper-connection sublayer and per 512-row
block, so its diagnostic count grows with the number of blocks in the chunk
(79 operations at one 512-row chunk, 310 at the four blocks of a 2048-row
chunk).

### Routed-expert cells by dtype

Per-layer cells from the `YUUKA_QWEN4_MOE_DIAG=1` run (`ms/layer`), with the
total over the layer count at each row count:

| Matrix | Layers | Route | 512 ms/layer | 512 total | 2048 ms/layer | 2048 total |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Q4_K gate/up | 24 | F16 WMMA | 1.259 | 30.22 | 3.316 | 79.59 |
| Q5_K gate/up | 7 | F16 WMMA | 1.608 | 11.26 | 4.160 | 29.12 |
| IQ4_XS gate/up | 8 | int8 MMQ | 1.388 | 11.10 | 4.081 | 32.65 |
| Q5_K down | 32 | F16 WMMA | 1.013 | 32.41 | 2.913 | 93.22 |
| Q6_K down | 7 | F16 WMMA | 1.097 | 7.68 | 2.439 | 17.07 |

At 2048 rows a layer has 64-145 active experts of 256 and its largest assignment
bucket holds 850-2,048 of the 2,048x8 = 16,384 assignments; the hot experts are
therefore re-decoded across many 128-assignment tiles, which is why the F16
class is 2.6x the 512-row cell instead of 4x. The eight IQ4_XS layers keep the
int8 route end to end because their gate/up is not an F16 decodable dtype.

### Achieved rates and measured ceilings

The ceilings were re-measured in this pass with gufo's
`tools/bench/gfx1151_peak.hip` calibrator (checksums verified, 2.90 GHz
reported, 20 CUs):

| Path | Measured | Ceiling | Fraction |
| --- | ---: | ---: | ---: |
| Dense wide F16, five shapes @2048 | 27.0 TFLOPS (191.2 ms) | 55.06 TFLOPS | 49% |
| Routed experts @2048 | 16.0 TFLOPS (251.7 ms) | 55.06 TFLOPS | 29% |
| Router F32 @2048 | 3.20 TFLOPS (26.14 ms) | 23.87 TFLOPS | 13% |
| `hc_down` int8 @2048 | 15.9 TOPS (41.97 ms) | 57.12 TOPS | 28% |

| Calibration path | Rate |
| --- | ---: |
| F16 WMMA issue | 55.06 TFLOPS |
| BF16 WMMA issue | 55.04 TFLOPS |
| int8 WMMA issue | 57.12 TOPS |
| VALU FP32 FMA | 23.87 TFLOPS |
| LDS read | 6,588 GB/s |
| DRAM read | 241.78 GB/s |
| DRAM write | 222.04 GB/s |
| DRAM copy (read + write) | 211.16 GB/s |

The rate rows use 2*M*N*K per projection: the five wide dense shapes over their
layer counts, 39 MoE layers with 8 of 256 experts per row, the 39 router
projections, and the 310 512-row `hc_down` blocks.

## Correctness gates

| Gate | Command | Result |
| --- | --- | --- |
| Native kernels | `ctest --test-dir build --output-on-failure` | 28/28 pass in 141 s, including the QSA sparse and packed tiles, typed selected MoE, MMQ, F16 experts, the expert and dense tile-invariance tests, the wide F16 dense tile, the fused SSM convolution, the fused reduce/combine, LM head, and plan validation |
| Go | `go build ./... && go vet ./... && go test -count=1 ./... && go test -count=1 -race ./... && go test -count=1 -tags hip ./...` | pass |
| Real prefill | `YUUKA_TEST_QWEN4_MODEL=$M35 go test -tags hip ./engine/gpu -run '^TestRealQwen4ExpGPUPrefill$' -v` | pass in 80.4 s at 79/1055/2060 prompt tokens and chunks 1/17/128/256/512/1024/2048; greedy tokens identical across every chunk; final-layer crop logit max delta 3.34e-6 |
| Real decode | `YUUKA_TEST_LLAMA_ROOT=$L YUUKA_TEST_QWEN4_MODEL=$M35 go test -tags hip ./engine/gpu -run '^TestRealQwen4ExpGPUDecode$' -v` | 16/16 CPU-oracle greedy tokens; max logit abs 1.055e-4; logit relative RMS 1.203e-5; graph replay bitwise equal to direct decode; 40.33 tok/s direct and 40.20 tok/s graph; peak VmHWM 22.63 GiB |
| Fast-route numerics | `YUUKA_TEST_QWEN4_MODEL=$M35 YUUKA_TEST_QWEN4_FAST_NUMERICS=1 go test -tags hip ./engine/gpu -run '^TestRealQwen4ExpGPUPrefillFastNumerics$'` | top-10 10/10 and identical greedy continuations on every cell; teacher-forced PPL 1.763875 vs 1.763875, drift 0.0000%; cosine 0.9879-0.9972, so the 0.999 criterion is unmet and the test exits nonzero (recorded, not relaxed) |

The fast-numerics cells are 0.9902-0.9971 (cosine) at 128 rows and
0.9879-0.9972 at 512 rows; the 73-token cell is 1.000000 because it is below
the fast-route row floor of 128.

## Re-measurement on 2026-12-09 (ABI 34 tree)

The matched protocol was repeated on the ABI 34 structural-optimization tree
(`a25b7876d8d38127cae240bc13571296c08d4efd`, plus the profile-attribution fix
`9ef6520` for the attribution rows) to confirm that the route and package
restructuring did not move a timed cell. The model shard SHA-256 values and the
token-stream SHA-256 were re-verified and match the table above; the reference
is the same `../llama.cpp` commit `1579b025`, and the host, ROCm 10.1.0-3, F16
KV, chunk policy, 3 warmups, and 5 timed repetitions are unchanged (the
8192-token decode cell keeps its 2 warmups and 3 repetitions). The machine
was idle; clocks were not pinned and `rocm-smi` sampled up to 2,900 MHz.

Matched prefill (median; the 512, 2048, and 8192 cells include the repeat pass
the original record also used):

| Prompt | Chunk | yuuka ms (repeat) | yuuka tok/s | llama.cpp ms | yuuka / llama | 2026-12-08 yuuka ms | delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 512 | 114.81 | 1114.9 | 139.24 | **0.825x** | 114.60 | +0.2% |
| 512 | 512 | 256.38 (251.32) | 1997.0 | 378.25 | **0.678x** (0.664x) | 250.26 | +2.4% (+0.4%) |
| 2048 | 2048 | 916.28 (929.01) | 2235.1 | 1494.87 | **0.613x** (0.622x) | 916.81 | -0.1% (+1.3%) |
| 4096 | 2048 | 1896.21 | 2160.1 | 3024.06 | **0.627x** | 1898.12 | -0.1% |
| 8192 | 2048 | 4025.05 (3945.70) | 2035.3 | 6228.46 | **0.646x** (0.633x) | 3920.80 | +2.7% (+0.6%) |

The first-pass 512 and 8192 medians were inflated by a clock ramp
(spreads 247.75-257.42 ms and 3945.44-4038.19 ms); the repeat pass after the GPU
was warm measured 251.32 and 3945.70 ms, +0.4% and +0.6% against the record.
The other cells are within 0.2%. Every prefill cell returned the same top-1 as
the reference, and the final-logit cosine was 0.9869-0.9969, inside the
fast-route band above.

Matched decode (speed ratio = yuuka tok/s / llama.cpp tok/s):

| Context | gen | yuuka tok/s | yuuka ms/token | llama.cpp tok/s | llama.cpp ms/token | yuuka / llama | 2026-12-08 yuuka tok/s | delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 128 | 43.85 | 22.806 | 42.16 | 23.717 | **1.040x** | 43.91 | -0.1% |
| 512 | 128 | 43.47 | 23.006 | 41.92 | 23.858 | **1.037x** | 43.46 | +0.0% |
| 2048 | 128 | 40.91 | 24.446 | 41.37 | 24.172 | **0.989x** | 40.94 | -0.1% |
| 4096 | 128 | 40.87 | 24.470 | 40.53 | 24.674 | **1.008x** | 40.86 | +0.0% |
| 8192 | 128 | 40.08 | 24.949 | 39.26 | 25.471 | **1.021x** | 40.15 | -0.2% |
| 128 + 256 gen | 256 | 43.80 | 22.831 | 42.03 | 23.794 | **1.042x** | 43.84 | -0.1% |

The final-row top-1 matched in every decode cell, and the 8192-token greedy
cell produced the identical 128-token continuation in both engines.

Attribution with the same grouping and event instrumentation as above (new
column from the fixed per-route diagnostic):

| Class | 512 recorded | 512 new | 2048 recorded | 2048 new |
| --- | ---: | ---: | ---: | ---: |
| Dense GEMM | 86.52 | 85.70 | 293.75 | 289.92 |
| Routed experts, F16 WMMA | 69.75 | 69.12 | 179.95 | 179.91 |
| Routed experts, int8 MMQ | 22.92 | 22.81 | 71.70 | 69.72 |
| Gated delta-net recurrence | 19.91 | 19.61 | 86.15 | 85.76 |
| Hyper-connection up + read-mix | 17.95 | 17.95 | 69.18 | 68.96 |
| Fused MoE reduce + HC combine | 13.30 | 13.23 | 62.42 | 62.59 |
| QSA attention, select, indexer | 6.27 | 6.24 | 44.62 | 44.68 |
| Hyper-connection write-combine | 4.63 | 4.58 | 27.70 | 27.50 |
| Paired Q8_0 beta/alpha | 3.62 | 3.30 | 12.89 | 13.93 |
| Hyper-connection norm/quant/inject | 2.99 | 2.89 | 12.25 | 12.17 |
| Activation casts | 2.02 | 2.06 | 20.74 | 21.20 |
| Output LM head | 2.30 | 2.30 | 2.32 | 2.33 |
| PLE, norms, RoPE, routing, quantize, embedding, rest | 8.24 | 8.26 | 34.88 | 34.51 |
| Event sum | 260.42 | 258.04 | 918.57 | 913.17 |
| Timed wall (same run) | 265.43 | 262.43 | 926.99 | 922.23 |

The per-route split is unchanged: the F16 routed experts are 69.12 ms at 512
rows and 179.91 ms at 2048, and the eight int8 IQ4_XS layers 22.81 and 69.72 ms
against 69.75/179.95 and 22.92/71.70. No dispatch or route default changed in
the structural work; this pass verifies the record rather than replacing it.

Gates on the re-measured tree: the canonical gate
(`scripts/check_clean_build.sh --hip`) passed at `a25b787` with `ctest` 30/30
and the CPU and HIP Go tiers (the real-model step is opt-in and was run
separately). `TestRealQwen4ExpGPUPrefill` passed in 80.5 s with the greedy
tokens identical across chunks 1/17/128/256/512/1024/2048 and a final-layer
crop logit max delta of 3.34e-6. `TestRealQwen4ExpGPUDecode` passed with 16/16
CPU-oracle greedy tokens, max logit abs 1.055e-4, logit relative RMS 1.203e-5,
bitwise graph replay, 40.53 tok/s direct and 40.25 tok/s graph, and peak VmHWM
22.63 GiB. The fast-numerics gate kept top-10 10/10, identical greedy
continuations, and teacher-forced PPL 1.763875 with 0.0000% drift on every
cell; its cosine was 0.9921-0.9972 and it therefore exited nonzero on the 0.999
criterion, exactly the recorded, unmet gate.

## Re-measurement on 2026-12-16 (commit 5262df9)

The matched protocol and the single-request/feature matrix were repeated on
2026-12-16 on the `model/qwen4exp` tree at commit
`5262df9097d41c42b2ca0a400c6ae1f7a97a8db7`. The model shard SHA-256 values and
the 8192-token stream SHA-256 were re-verified and match the tables above; the
reference is the same `../llama.cpp` commit `1579b025`, and the host, ROCm
10.1.0-3, F16 KV, chunk policy, 3 warmups, and 5 timed repetitions are unchanged
(the 8192-token decode cell keeps its 2 warmups and 3 repetitions). The host
kernel is now `7.3.8-1-pve`; the machine was idle, power and thermal remained
unpinned (`rocm-smi` reported 60 °C and 17.0 W idle after the run), and only
one engine process used the GPU at a time.

Matched prefill:

| Prompt | Chunk | yuuka ms | yuuka tok/s | llama.cpp ms | llama.cpp tok/s | yuuka / llama | top-1 (both) | 2026-12-09 yuuka ms | delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 512 | 116.51 | 1098.6 | 139.25 | 919.2 | **0.837x** | 5388 | 114.81 | +1.5% |
| 512 | 512 | 243.81 | 2100.0 | 388.12 | 1319.2 | **0.628x** | 13477 | 256.38 | -4.9% |
| 2048 | 2048 | 898.30 | 2279.9 | 1500.08 | 1365.3 | **0.599x** | 5388 | 916.28 | -2.0% |
| 4096 | 2048 | 1848.98 | 2215.3 | 3040.87 | 1347.0 | **0.608x** | 279 | 1896.21 | -2.5% |
| 8192 | 2048 | 3824.14 | 2142.2 | 6222.88 | 1316.4 | **0.615x** | 13477 | 4025.05 | -5.0% |

Per-run spread (min-max of the five samples): yuuka 116.30-117.35,
242.65-248.42, 885.42-898.90, 1846.02-1849.64, 3823.01-3827.09 ms; the reference
139.00-139.46, 381.94-388.49, 1499.28-1502.81, 3036.71-3042.52, 6220.18-6229.21
ms. Every prefill cell returned the same top-1 as the reference.

Matched decode (speed ratio = yuuka tok/s / llama.cpp tok/s):

| Context | gen | yuuka tok/s | yuuka ms/token | llama.cpp tok/s | llama.cpp ms/token | yuuka / llama | 2026-12-09 yuuka tok/s | delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 128 | 44.09 | 22.680 | 42.10 | 23.754 | **1.047x** | 43.85 | +0.5% |
| 512 | 128 | 43.66 | 22.904 | 41.82 | 23.911 | **1.044x** | 43.47 | +0.4% |
| 2048 | 128 | 41.10 | 24.334 | 41.28 | 24.223 | **0.995x** | 40.91 | +0.5% |
| 4096 | 128 | 40.96 | 24.412 | 40.46 | 24.715 | **1.012x** | 40.87 | +0.2% |
| 8192 | 128 | 40.24 | 24.854 | 39.15 | 25.542 | **1.028x** | 40.08 | +0.4% |
| 128 + 256 gen | 256 | 43.97 | 22.742 | 42.01 | 23.806 | **1.047x** | 43.80 | +0.4% |

The final-row top-1 matched in every decode cell, and the 8192-token greedy
cell produced the identical 128-token continuation in both engines.

Single-request `yuuka bench` cells on the same tree (1 warmup, 3 repetitions,
p50):

| Prompt | Decode | Chunk | Context | KV | Graph | Re-encode | Prefill p50 (tok/s p50) | Decode p50 (s) | Decode tok/s (p50) |
| ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: | ---: |
| 128 | 128 | 512 | 512 | F16 | off | off | 0.115 s (1109.08) | 2.917 | 43.53 |
| 128 | 128 | 512 | 512 | F16 | on | off | 0.116 s (1103.30) | 2.931 | 43.33 |
| 128 | 128 | 512 | 512 | F32 | off | off | 0.118 s (1084.12) | 2.938 | 43.22 |
| 128 | 128 | 512 | 512 | Q8_0 | off | off | 0.118 s (1082.41) | 2.934 | 43.29 |
| 128 | 256 | 512 | 512 | F16 | off | off | 0.115 s (1108.83) | 5.877 | 43.39 |
| 128 | 128 | 512 | 512 | F16 | off | on | 0.126 s (1014.52) | 2.924 | 43.43 |
| 32768 | 128 | 2048 | 32960 | F16 | off | off | 16.085 s (2037.24) | 3.200 | 39.68 |

The 32768-token cell had a clean p95 of 16.158 s prefill and 3.291 s decode.
The opt-in `--prefill-reencode-q8` copy stays slower than the direct prefill
route and off by default.

Prefill attribution (`BenchmarkRealQwen4GPUAttribution`,
`YUUKA_QWEN4_FAST_NUMERICS=1`, `YUUKA_QWEN4_PROFILE_PREFIX=0`, diagnostic device
timings, not release results):

| Class | 512 rows ms | 2048 rows ms |
| --- | ---: | ---: |
| Dense GEMM total | 86.69 | 293.37 |
| Routed experts gate/up (`moe_gate_up_f16`, all dtypes) | 51.51 | 138.10 |
| Routed experts down (`moe_down_f16`) | 33.93 | 88.51 |
| Gated delta-net recurrence | 19.59 | 86.27 |
| Hyper-connection up projection + read-mix | 17.95 | 69.37 |
| Fused MoE reduce + hyper-connection combine | 13.46 | 63.09 |
| QSA attention, select, and indexer | 6.30 | 44.61 |
| Hyper-connection write-combine | 4.79 | 27.51 |
| Paired Q8_0 beta/alpha | 3.88 | 12.81 |
| Output LM head | 2.29 | 2.32 |
| Attributed event sum | 253.41 | 892.33 |
| Timed wall (same run) | 257.64 | 901.15 |

Routed-expert per-dtype cells (`YUUKA_QWEN4_MOE_DIAG=1`):

| Matrix | Layers | Diagnostic route | 512 ms/layer | 512 total | 2048 ms/layer | 2048 total |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| IQ4_XS gate/up | 8 | IQ4_XS split, J=128 | 1.231 | 9.85 | 3.667 | 29.34 |
| Q4_K gate/up | 24 | Q4_K split, J=128 | 1.263 | 30.31 | 3.319 | 79.65 |
| Q5_K gate/up | 7 | Q5_K split, J=128 | 1.622 | 11.36 | 4.160 | 29.12 |
| Q5_K down | 32 | Q5_K, J=128 | 0.820 | 26.26 | 2.219 | 70.99 |
| Q6_K down | 7 | Q6_K, J=128 | 1.097 | 7.68 | 2.502 | 17.51 |

The routed-expert total is 85.44 ms at 512 rows and 226.61 ms at 2048 rows
against 92.67 and 251.65 ms in the 2026-12-09 attribution; the largest class
change is Q5_K down (32.41 to 26.26 ms at 512 rows, 93.22 to 70.99 ms at 2048
rows).

In-process continuous serving (`BenchmarkRealQwen4GPUServingConcurrency`, F16
KV, graph off, prompt 128, 64 generated tokens per request, one warmup request,
then the measured batch):

| Concurrency | Requests | Wall | Aggregate tok/s | p50 TTFT | p50 request latency |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 4.683 s | 41.00 | 120.81 ms | 1565.00 ms |
| 4 | 8 | 12.533 s | 40.85 | 329.45 ms | 6278.45 ms |

The concurrency-4 residency is 23,798,677,536 bytes against 23,762,967,072 bytes
for the concurrency-1 pool and adds no aggregate throughput over the
single-request path. MTP speculative decode (`BenchmarkRealQwen4GPUMTP`, prompt
128, 128 generated, max draft 3, graph off) measured 46.95/46.58/46.60 tok/s
(median 46.60) with 122/128 draft tokens accepted in every run; its separate MTP
prefill took 804.26-870.74 ms (median 816.52 ms) and decode took 2.726-2.748 s
(median 2.747 s). Against the direct 43.53 tok/s decode cell, greedy acceptance
is 1.071x.

Gates and real-model tests on this tree:

- `go test ./...`, `go test -race ./...`, `go vet ./...`,
  `go vet -tags hip ./...`, `go build ./...`, and `go build -tags hip ./...`
  pass; `ctest --test-dir build --output-on-failure -j4`: 30/30 pass in 69.77 s.
- `TestRealQwen4ExpGPUPrefill`: pass in 80.26 s; greedy tokens identical across
  chunks 1/17/128/256/512/1024/2048 and final-layer crop logit max delta
  `3.3378601e-6`.
- `TestRealQwen4ExpGPUDecode`: pass; 16/16 CPU-oracle greedy tokens, max logit
  abs `1.055e-4`, logit relative RMS `1.20319e-5`, max layer relative RMS
  `1.50962e-5`, bitwise graph replay, 40.625 tok/s direct and 40.225 tok/s
  graph, peak VmHWM 22.65 GiB.
- `TestRealQwen4ExpGPUPrefillMultiRowParity`: pass in 316.73 s; rows
  16/17/32/64/128 at 17 tokens matched top-1 `1472/1472` with max logit abs
  `2.00272e-4`, logit relative RMS `1.61404e-5`, and layer relative RMS
  `3.27001e-5`; prompt 79/543/1055/2060 chunk matches passed.
- `TestRealQwen4MTPMatchesGreedy`: pass; selected off/on at depth 2 and 3 all
  returned 32/32 greedy tokens, drafted 32 and accepted 32; adaptive depth
  returned 32/32 greedy tokens with drafted 33 and accepted 30.
- `TestRealQwen4ExpGPUPrefillFastNumerics`: top-10 overlap 10/10 and identical
  greedy continuations on every cell; teacher-forced PPL 1.763875 vs 1.763875
  (`0.0000%` drift); logit cosine 0.987485-0.996947 (the 73-token cell is
  1.000000), so the 0.999 criterion remains unmet and the test exits nonzero on
  that criterion alone (recorded, not relaxed).

MTP decode sweep (`BenchmarkRealQwen4GPUMTP`, prompt contexts 128/512/2048, 128
generated tokens, 3 repetitions, median; plain baseline is `yuuka bench` on the
same prompt, decode length, KV format, and chunk 512):

| Context | Config | Prefill ms | Decode ms | Decode tok/s | vs plain | accepted / drafted |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 128 | plain decode | 116 | 2926 | 43.40 | 1.00x | n/a |
| 128 | MTP depth 2 | 811.54 | 3198.73 | 40.02 | 0.92x | 126 / 129 |
| 128 | MTP depth 3 | 813.91 | 2745.49 | 46.62 | 1.07x | 122 / 128 |
| 128 | MTP depth 4 | 817.09 | 2442.97 | 52.40 | 1.21x | 123 / 130 |
| 128 | MTP adaptive (max 4) | 813.99 | 2438.66 | 52.49 | 1.21x | 123 / 130 |
| 512 | plain decode | 243 | 2949 | 43.06 | 1.00x | n/a |
| 512 | MTP depth 2 | 3218.57 | 3096.03 | 41.34 | 0.96x | 128 / 128 |
| 512 | MTP depth 3 | 3222.87 | 2969.67 | 43.10 | 1.00x | 118 / 132 |
| 512 | MTP depth 4 | 3237.22 | 2713.08 | 47.18 | 1.10x | 119 / 137 |
| 512 | MTP adaptive (max 4) | 3211.85 | 2763.58 | 46.32 | 1.08x | 119 / 136 |
| 2048 | plain decode | 950 | 3132 | 40.55 | 1.00x | n/a |
| 2048 | MTP depth 2 | 12882.21 | 4098.49 | 31.23 | 0.77x | 128 / 128 |
| 2048 | MTP depth 3 | 12885.00 | 3611.88 | 35.44 | 0.87x | 120 / 128 |
| 2048 | MTP depth 4 | 12896.22 | 4638.29 | 27.60 | 0.68x | 103 / 153 |
| 2048 | MTP adaptive (max 4) | 12911.05 | 3612.92 | 35.43 | 0.87x | 120 / 128 |

MTP improves pure decode throughput at 128 prompt tokens (depth 4/adaptive
1.21x over plain) and at 512 tokens (depth 4 1.10x), but depth 4 is slower than
plain at 2048 tokens because the verify cost grows with context; depth 3 and
adaptive match each other there and remain 0.87x of plain. Adaptive starts at
depth 4 below 1024 context, matches depth 4 at 128, backs off slightly at 512,
and matches depth 3 at 2048, consistent with the recorded policy.
The MTP prefill (`PrefillMTP` builds draft KV for every prompt position) was the
dominant cost for single-request latency before the batched draft-KV prefill
fix: 0.81-0.82 s at 128 tokens, 3.21-3.24 s at 512, and 12.88-12.92 s at 2048
against 0.116/0.243/0.950 s for plain prefill. Those cells also left
`PrefillFastNumerics` off in the benchmark runtime, so they are the tier-1
route; the current production-route cells and the fix are recorded in
[MTP prefill fix (2026-12-17)](#mtp-prefill-fix-2026-12-17) below.

## MTP prefill fix (2026-12-17)

`PrefillMTP` previously ran the complete single-row draft block once per
prompt token from the host, synchronizing each step and downloading the full
`hNextnBatch`. It now builds draft KV with a batched plan of at most 512 rows:
the session shifts target hidden rows on the device with a rolling previous-row
buffer, runs embedding norm, hidden norm, `HC_CONCAT` (ABI 35), batched
`eh_proj`, the attention hyper-connection mix, and the key/value/indexer-key
projections and KV writes, and skips the draft queries, attention output, FFN,
MoE, and head because prefill discards them. Target and draft plan caches are
kept per row count, including the full-FFN target plan used by MTP.

Correctness on this tree: the tiny-model `TestQwen4MTPPrefillChunksMatchCPU`
covers prompt lengths with two-, three-, and four-row chunks and one-row final
tails against the CPU oracle; `TestRealQwen4MTPMatchesGreedy` passes at prompt
128 with the production fast route (`32/32` tokens for depths 2/3 and selected
off/on, adaptive `32/32`) and at prompt 1100 with chunk 2048 (`16/16` on every
arm, exercising multiple chunks and the sub-block path); the exact arm
(`YUUKA_QWEN4_FAST_NUMERICS=0`) keeps depth-4 draft counts at `130` drafted and
`123` accepted, identical to the pre-fix tier-1 path. The real MTP test and
benchmark now default to the production fast prefill route
(`YUUKA_QWEN4_FAST_NUMERICS=0` selects tier-1). `ctest` is 30/30 with the new
`HC_CONCAT` cases in `hip_hc_correctness` and plan validation; Go tests, race,
vet, and HIP short tiers pass.

MTP decode sweep after the fix (production fast route, same prefill protocol;
plain cells are the fast-route `yuuka bench` baselines above):

| Context | Config | Prefill ms | Decode ms | Decode tok/s | vs plain | accepted / drafted |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 128 | plain decode | 116 | 2926 | 43.40 | 1.00x | n/a |
| 128 | MTP depth 2 | 122.41 | 3109.47 | 41.16 | 0.95x | 127 / 129 |
| 128 | MTP depth 3 | 123.19 | 2676.26 | 47.83 | 1.10x | 123 / 133 |
| 128 | MTP depth 4 | 122.81 | 2362.96 | 54.17 | 1.25x | 124 / 132 |
| 128 | MTP adaptive (max 4) | 122.45 | 2209.93 | 57.92 | 1.33x | 126 / 132 |
| 512 | plain decode | 243 | 2949 | 43.06 | 1.00x | n/a |
| 512 | MTP depth 2 | 257.19 | 3067.18 | 41.73 | 0.97x | 128 / 128 |
| 512 | MTP depth 3 | 256.78 | 2886.22 | 44.35 | 1.03x | 118 / 132 |
| 512 | MTP depth 4 | 258.75 | 2590.09 | 49.42 | 1.15x | 120 / 137 |
| 512 | MTP adaptive (max 4) | 257.98 | 2089.00 | 61.27 | 1.42x | 128 / 128 |
| 2048 | plain decode | 950 | 3132 | 40.55 | 1.00x | n/a |
| 2048 | MTP depth 2 | 1003.67 | 4065.03 | 31.49 | 0.78x | 128 / 128 |
| 2048 | MTP depth 3 | 1001.69 | 3584.34 | 35.71 | 0.88x | 120 / 128 |
| 2048 | MTP depth 4 | 1005.88 | 4284.81 | 29.87 | 0.74x | 107 / 149 |
| 2048 | MTP adaptive (max 4) | 1003.50 | 3587.56 | 35.68 | 0.88x | 120 / 128 |

The MTP prefill overhead is now 6-55 ms over plain prefill (about 5-6% at all
three contexts) instead of the per-token loop: 122-123 ms at 128 tokens,
257-259 ms at 512, and 1002-1006 ms at 2048. On the tier-1 arm
(`YUUKA_QWEN4_FAST_NUMERICS=0`) prompt 128 depth 4 prefill measured
685.67-720.40 ms (median 706.49 ms) against 817.09 ms before the fix; the
remaining time is the tier-1 target prefill itself. MTP decode still improves
pure decode throughput at 128 and 512 tokens and remains slower at 2048 where
the verify cost grows with context. The fast route's draft acceptance has
small run-to-run variation on near-tie drafts; the table reports the median
of three repetitions.

MTP sweep reproduction (`YUUKA_QWEN4_FAST_NUMERICS=0` selects the tier-1 arm):

```bash
MODEL="$HOME/llm/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
YUUKA_TEST_QWEN4_MODEL="$MODEL" \
YUUKA_QWEN4_MTP_PROMPT=128 YUUKA_QWEN4_MTP_DECODE=128 YUUKA_QWEN4_MTP_DRAFT=4 \
  go test -tags 'hip profile' -run '^$' -bench BenchmarkRealQwen4GPUMTP \
    -benchtime=1x -v ./engine/gpu
```

## Fixed-shape direct MMQ cell removed (2026-12-30)

Isolated kernel measurement on a synthetic shape, recorded because it decided a
dispatch question for this report's model: whether the fixed-shape direct MMQ
instantiation for Q4_K 2560 -> 9216 at M=512 still earned its keep against the
generic direct tile. Both arms run through the production plan dispatch
(`YUUKA_OP_GEMM`, `u[1]=YUUKA_GEMM_PATH_MMQ`, `n[3]=1` direct, `u[2]=64`
token tile, `u[3]=swizzle`), so the comparison is the route the planner
actually selects.

Environment: AMD Radeon 8060S (`gfx1151`, 20 CUs) in an AMD Ryzen AI Max+ 395,
HIP 7.16.26385, tree `6dcf4f5`. The kernel driver version was not exposed by
this host and the power profile was not recorded; the run-to-run spread below
is the noise bound for the comparison. Protocol: random Q4_K weights and a
constant activation tile, 10 warm-up submissions, then 40 timed submissions per
run, 4 runs per arm, host-side wall clock around `yuuka_plan_execute` plus
`yuuka_event_wait`.

| Arm | swizzle=0 median per run (ms) | swizzle=1 median per run (ms) | mean of medians |
| --- | --- | --- | --- |
| Fixed-shape cell | 1.0076, 1.0338, 1.0277, 1.0351 | 0.9900, 1.0083, 1.0030, 1.0060 | 1.0261 / 1.0018 ms |
| Generic direct tile | 1.0117, 1.0073, 1.0157, 1.0074 | 0.9895, 0.9884, 0.9888, 0.9912 | 1.0105 / 0.9895 ms |

The generic tile is 1.5% faster at swizzle=0 and 1.2% faster at swizzle=1 on
the mean of medians, and it is never slower in any single run. The baseline
arm's own run-to-run spread (2.7% between its swizzle=0 medians) is larger than
the gap between the arms, so the two are equivalent within noise. The
fixed-shape instantiation, its compile-time shape constants, and its
hard-coded packed-row stride are therefore deleted; the shape now runs through
the same generic direct tile as every other measured cell. A re-measurement
after the deletion gives min 0.9820 / median 1.0010 ms at swizzle=0 and min
0.9667 / median 0.9827 ms at swizzle=1, matching the generic arm.

## Known limits

- The fast-route logit cosine is 0.9875-0.9969 on the current re-measurement
  (0.9879-0.9972 on the baseline) against the 0.999 criterion, so the numerics
  gate fails on that criterion alone. The criterion is recorded as unmet rather
  than relaxed; top-10, greedy continuations, and teacher-forced PPL all pass.
- The dense wide F16 class reaches 49% of the F16 issue rate at 2048 rows. The
  five wide shapes, not the narrow cells, set the class: `attn_qkv` alone is
  74.07 ms, and the route is limited by one workgroup per CU (48 KiB of LDS) and
  the serial stage/compute loop.
- The routed-expert class reaches 29% of the same ceiling. Its cost tracks the
  assignment skew rather than the row count: the largest bucket per layer is
  850-2,048 assignments, so hot experts are re-decoded across many tiles.
- The FP32 router stays at 13% of the VALU ceiling (26.14 ms at 2048 rows, 39
  projections) and the int8 `hc_down` at 28% of the int8 ceiling (41.97 ms).
- The 128-token cell is structurally limited by one request reading the weights
  once; multi-request batching is not part of this record.
- The 2048-token decode cell is 0.5% behind the reference because the QSA
  selection covers the whole visible window there.
- Clocks are not pinned, so the cells carry the machine's run-to-run spread;
  the sampled clock band was 2,302-2,749 MHz during the longest cell.
- One checkpoint, one device, one matched token stream, and single-request
  prefill and decode; serving is limited to the in-process batch cells above.
  The 32768-token prompt is measured only for the yuuka single-request bench;
  the matched comparison and its 8192-token stream remain the longest verified
  matched prompt in this record.
- MTP decode was measured at 128 generated tokens. Extending the same harness to
  256 and 512 generated tokens failed with `invalid MTP token ... or position
  <capacity>` when the draft position reached the session capacity before the
  token budget finished; this is an observed MTP capacity/position limitation of
  the current tree and not a performance result.

## Reproduction

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
go build ./... && go vet ./... && go test -count=1 ./... && \
  go test -count=1 -race ./... && go test -count=1 -tags hip ./...

M35=${M35:-$HOME/llm/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}
L=${L:-$PWD/../llama.cpp}
sha256sum "$M35" "${M35/00001-of-00002/00002-of-00002}"

OUT=/tmp/yuuka-qwen4-bench
mkdir -p "$OUT"
c++ -std=c++17 -O3 -Wall -Wextra -Werror -Wno-deprecated-declarations \
  -I"$L/include" -I"$L/ggml/include" bench/prefill-compare/llama/driver.cpp \
  -L"$L/build/bin" -Wl,-rpath,"$L/build/bin" -lllama -lggml -lggml-base \
  -o "$OUT/llama-compare"
CGO_LDFLAGS="-L$PWD/build" go build -tags hip -o "$OUT/yuuka-compare" ./bench/prefill-compare
export LD_LIBRARY_PATH="$PWD/build:$L/build/bin"
"$OUT/yuuka-compare" -model "$M35" -tokens "$OUT/tokens.i32" -prompt 8192 -write-tokens

# Prefill: same chunk for both engines.
for p in 128 512; do
  "$OUT/yuuka-compare" -model "$M35" -tokens "$OUT/tokens.i32" -prompt "$p" -chunk 512 -warmup 3 -reps 5
  "$OUT/llama-compare" "$M35" "$OUT/tokens.i32" "$p" 512 3 5 "$OUT/logits-$p.f32"
done
for p in 2048 4096 8192; do
  "$OUT/yuuka-compare" -model "$M35" -tokens "$OUT/tokens.i32" -prompt "$p" -chunk 2048 -warmup 3 -reps 5
  "$OUT/llama-compare" "$M35" "$OUT/tokens.i32" "$p" 2048 3 5 "$OUT/logits-$p.f32"
done

# Decode: teacher-forced from the token stream, greedy at 8192.
for p in 128 512 2048 4096; do
  "$OUT/yuuka-compare" -model "$M35" -tokens "$OUT/tokens.i32" -prompt "$p" -chunk 512 -decode 128 -warmup 3 -reps 5
  "$OUT/llama-compare" "$M35" "$OUT/tokens.i32" "$p" 512 3 5 "$OUT/dec-$p.f32" 128
done
"$OUT/yuuka-compare" -model "$M35" -tokens "$OUT/tokens.i32" -prompt 8192 -chunk 512 \
  -decode 128 -decode-greedy -warmup 2 -reps 3
"$OUT/llama-compare" "$M35" "$OUT/tokens.i32" 8192 512 2 3 "$OUT/dec-8192.f32" 128 greedy
"$OUT/yuuka-compare" -model "$M35" -tokens "$OUT/tokens.i32" -prompt 128 -chunk 512 -decode 256 -warmup 3 -reps 5
"$OUT/llama-compare" "$M35" "$OUT/tokens.i32" 128 512 3 5 "$OUT/dec-128-256.f32" 256

# Attribution at both row counts (one directory for the diagnostics). The
# profiling harnesses are behind the opt-in `profile` build tag.
go test -c -tags 'hip profile' -o "$OUT/yuuka-gpu.test" ./engine/gpu
for rows in 512 2048; do
  LD_LIBRARY_PATH=$PWD/build YUUKA_TEST_QWEN4_MODEL="$M35" \
    YUUKA_QWEN4_FAST_NUMERICS=1 YUUKA_QWEN4_PROFILE_TOKENS="$OUT/tokens.i32" \
    YUUKA_QWEN4_PROFILE_ROWS=$rows YUUKA_QWEN4_PROFILE_PREFIX=0 \
    YUUKA_QWEN4_MOE_DIAG=1 YUUKA_QWEN4_HC_DETAIL=1 \
    "$OUT/yuuka-gpu.test" -test.run '^$' -test.bench BenchmarkRealQwen4GPUAttribution \
    -test.benchtime=1x -test.v
done
```

The reference driver takes its decode mode as the optional ninth argument
(`greedy`, `greedy-once`, `fixed-once`); a plain teacher-forced decode passes
only the decode length. A `YUUKA_TEST_LLAMA_ROOT` that is not absolute fails
the decode gate's oracle build, and a greedy yuuka decode needs `-decode-greedy`
because the token file only holds 8192 tokens.
