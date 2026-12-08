# Qwen4-35B-A3B (qwen4exp) benchmark

Single-request prefill and decode of the `Qwen4-35B-A3B-UD-Q4_K_M` checkpoint
(shards `-00001-of-00002` and `-00002-of-00002`) against `../llama.cpp` on
gfx1151. Every cell below was measured on 2026-12-08 on the yuuka tree at
`581db94e132318fc3fc02d9d917352a35bc30c4c`; this record replaces the earlier
step-by-step measurement history, and no cell is carried over from an older
tree or an older reference build.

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

### Dense per-shape cells

Event-instrumented, ms over the layer count in the second column. `F16 wide` is
the 256-channel by 128-token F16 WMMA route, `int8 MMQ` the direct int8 tile,
`FP32 tile` the 64x64 router tile, and `rocBLAS` the BF16 SGEMM path.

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

## Known limits

- The fast-route logit cosine is 0.9879-0.9972 against the 0.999 criterion, so
  the numerics gate fails on that criterion alone. The criterion is recorded as
  unmet rather than relaxed; top-10, greedy continuations, and teacher-forced
  PPL all pass.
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
- The 2048-token decode cell is 1.1% behind the reference because the QSA
  selection covers the whole visible window there.
- Clocks are not pinned, so the cells carry the machine's run-to-run spread;
  the sampled clock band was 2,302-2,749 MHz during the longest cell.
- One checkpoint, one device, one matched token stream, and single-request
  prefill and decode only; serving throughput is out of scope. No 32768-token
  prompt was measured; the 8192-token stream is the longest verified prompt in
  this record.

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

# Attribution at both row counts (one directory for the diagnostics).
go test -c -tags hip -o "$OUT/yuuka-gpu.test" ./engine/gpu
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
