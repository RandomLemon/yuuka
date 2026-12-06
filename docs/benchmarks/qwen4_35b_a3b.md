# Qwen4-35B-A3B (qwen4exp) benchmark

Current single-request comparison of the `Qwen4-35B-A3B-UD-Q4_K_M`
checkpoint (shards `-00001-of-00002` and `-00002-of-00002`) against
`../llama.cpp` on gfx1151. Measured 2026-12-06 on the tree at
`845e303747c1ed3263e94eb5ff64b4f0541d4cbd`; this document update changes no
code. This record keeps only the latest measurement; the earlier step-by-step
tables were removed. The fast quantized prefill route is the default for plans
of at least 128 rows, and `--prefill-exact` keeps the tier-1 arithmetic.
Correctness gates are recorded below.

Latest matched results:

- **Prefill**: 0.62x the reference at 128 prompt tokens, 0.995x at 512, and
  1.026x-1.060x from 2048 through 8192.
- **Decode**: 1.043x at a 128-token context, 1.037x at 512, 0.988x at 2048,
  1.006x at 4096, and 1.024x at 8192.
- The remaining loss is the 2048-token decode cell, where the QSA selection
  budget covers the whole visible window and the reference's flash-attention
  path is still faster.
- The fast-route 0.999 prefill-logit cosine criterion is not met; the top-10,
  greedy continuations, and teacher-forced perplexity criteria are met.

## Environment and protocol

| Field | Value |
| --- | --- |
| Date | 2026-12-06 |
| Model | `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` and `Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` |
| Commit | `845e303747c1ed3263e94eb5ff64b4f0541d4cbd`; this record adds only documentation |
| Model SHA-256 | `e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76` (shard 1), `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` (shard 2) |
| Model size | 23,664,328,800 + 11,520,258,240 bytes |
| Architecture | `qwen4exp`, 40 trunk layers: 10 sparse-attention (QSA) and 30 gated-delta-net layers |
| Quantization | UD-Q4_K_M; dense Q8_0 1.609 GiB, BF16 0.066 GiB, F32 0.086 GiB, Q5_K 0.031 GiB; routed experts 19.281 GiB |
| Tokenizer / chat template | GGUF-embedded |
| Device | AMD Radeon 8060S (gfx1151), 20 CUs reported by `yuuka_hardware_probe`, 120 GiB UMA |
| ROCm / HIP | ROCm 10.1.0-3 packages, HIP 7.16.26385-0000000 |
| Host | AMD Ryzen AI MAX+ 395, 32 threads, 120 GiB |
| Kernel / driver / firmware | 7.0.14-30-pve; amdgpu version not recorded |
| Power / thermal | not pinned |
| Go | go1.24.4, `-tags hip` |
| Reference implementation | `../llama.cpp` `1579b02545274244eb159d204218d8dfab37baf0` (build 12977, version 1.1.1-dev, Release, `GGML_HIP=ON`, ROCm backend), `n_gpu_layers 99`, split mode none, F16 K/V, flash attention auto, `n_batch = n_ubatch = 512` |
| yuuka route | fast prefill (default), F16 KV, chunk 512, no HIP Graph replay |
| Sampling | greedy |
| KV format | F16 |
| Prefill chunk | 512 (the fast route caps a submission at 512 rows; a 128-token prompt is one 128-row submission) |
| Warmup / repetitions / statistic | 3 warmups and 5 timed repetitions, median; the 8192-token decode cell uses greedy continuation with 2 warmups and 3 repetitions |
| Concurrency | 1 |
| Prompt set / token stream | one 8192-token file, `sha256 e613216db780a72fdbe796b31c63b4afabf273199dbc67f799b5c082d18e3e30` |
| Exclusions | model load, tokenization, and warmup are excluded; one process on the GPU at a time; clocks are not pinned |

## Correctness gates

Commands use `$M35` and `$L` as defined in Reproduction.

| Gate | Command | Result |
| --- | --- | --- |
| Native kernels | `ctest --test-dir build --output-on-failure` | 22/22 pass, including QSA, typed selected MoE, MMQ, LM-head, and plan validation |
| Go | `go build ./... && go vet ./... && go test ./... && go test -race ./... && go test -tags hip ./...` | pass |
| Real decode | `YUUKA_TEST_LLAMA_ROOT=$L YUUKA_TEST_QWEN4_MODEL=$M35 go test -tags hip ./engine/gpu -run '^TestRealQwen4ExpGPUDecode$' -v` | 16/16 CPU-oracle greedy tokens; max logit abs 1.12e-4; logit relative RMS 1.28e-5; graph replay bitwise equal to direct decode |
| Real prefill | `YUUKA_TEST_QWEN4_MODEL=$M35 go test -tags hip ./engine/gpu -run '^TestRealQwen4ExpGPUPrefill$' -v` | pass at 79/1055/2060 prompt tokens and chunks 1/512/1024 |
| Tier-1 exact | `yuuka-compare -prefill-exact` logits compared with `cmp` at 128 and 512 rows | bitwise equal; the exact route keeps the 512-output decode floor for its final row |
| Typed selected MoE | `build/yuuka_hip_moe_mmq_test` | bitwise equal to the generic selected route for Q4_K, Q5_K, and Q6_K at the qwen4exp decode shape |
| Sparse QSA 8:1 | `build/yuuka_hip_qsa_sparse_f16_test` | pass; the 16:2 group at 64 rows with a 32-block budget matches the host reference |
| Fast-route numerics | `YUUKA_TEST_QWEN4_MODEL=$M35 YUUKA_TEST_QWEN4_FAST_NUMERICS=1 go test -tags hip ./engine/gpu -run '^TestRealQwen4ExpGPUPrefillFastNumerics$'` | 0.986-0.996 cosine; top-10, greedy, and PPL pass; the 0.999 criterion is unmet |

The fast-route gate records 0.986-0.996 cosine on plans of 128 or more rows
(1.000 at 73), a common top-10 on every cell, identical 64-token greedy
continuations, and 0.0000% teacher-forced PPL drift at 73 tokens. The 0.999
cosine criterion is not met, so the test exits nonzero; the record keeps the
measured criterion rather than relaxing it.

## Matched comparison with llama.cpp

Both engines consume the same token stream. Model load and tokenization are
excluded. The top-1 token agrees in every cell.

### Prefill

| Prompt | yuuka ms | yuuka tok/s | llama.cpp ms | llama.cpp tok/s | yuuka / llama |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 226.5 | 565.2 | 139.3 | 918.7 | **0.62x** |
| 512 | 385.4 | 1328.6 | 383.4 | 1335.4 | **0.995x** |
| 2048 | 1484.5 | 1379.5 | 1523.1 | 1344.6 | **1.026x** |
| 4096 | 3066.8 | 1335.6 | 3161.4 | 1295.6 | **1.031x** |
| 8192 | 6165.4 | 1328.7 | 6537.2 | 1253.1 | **1.060x** |

The 128-token cell is one 128-row fast submission and remains weight-read
bound: a single request reads the dense and expert weights once without another
request to amortize them. At 512 tokens the two engines are level; from 2048
upward the fast quantized routes are ahead.

### Decode

The first five rows generate 128 continuation tokens after a prompt of the
stated length; the last row generates 256 tokens after the 128-token prompt.

| Context | yuuka tok/s | yuuka ms/token | llama.cpp tok/s | llama.cpp ms/token | yuuka / llama |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 43.88 | 22.79 | 42.07 | 23.77 | **1.043x** |
| 512 | 43.46 | 23.01 | 41.92 | 23.86 | **1.037x** |
| 2048 | 40.88 | 24.46 | 41.37 | 24.17 | **0.988x** |
| 4096 | 40.87 | 24.47 | 40.61 | 24.62 | **1.006x** |
| 8192 | 40.12 | 24.92 | 39.18 | 25.52 | **1.024x** |
| 128 + 256 gen | 43.76 | 22.85 | 42.13 | 23.73 | **1.038x** |

All cells return the same top-1. The 8192-token cell also returns identical
128-token greedy continuations in both engines. The 2048-token cell is the only
loss: its selection budget covers all 2048 visible keys, so the scalar QSA
decode kernel reads the full window. Beyond that budget yuuka's selected-key
window stays at 2048 and the kernel plateaus, while the reference's masked
flash attention keeps scanning the longer KV, so the ratio recovers at 4096 and
exceeds parity at 8192.

### MTP speculative decode

The checkpoint carries one MTP draft block. llama.cpp runs it with
`--spec-type draft-mtp`; yuuka builds the draft KV from the target hidden
states, proposes with the MTP head, and verifies the proposals against the
target. Both engines generate 128 autoregressive greedy tokens after the
stated prompt from the same token stream. The plain columns are the same
autoregressive greedy decode without speculation.

| Context | yuuka plain | yuuka MTP | llama.cpp plain | llama.cpp MTP | llama MTP / yuuka MTP |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 43.06 | 37.6 | 40.23 | 74.42 | 1.98x |
| 512 | 42.77 | 43.1 | 36.81 | 67.44 | 1.56x |
| 2048 | 40.22 | 30.1 | 36.67 | 66.02 | 2.19x |

Draft acceptance is 72.8% at 128, 92.4% at 512, and 85.3% at 2048, close to the
reference. yuuka's loop is nevertheless slower than its own plain decode: the
small-batch target verify costs about 2.2x a single-row forward on the
mixture-of-experts layers, and the per-block state snapshot and the sequential
draft steps add about 6 ms per token. Reusing the first draft step's KV in the
rebuild removed one redundant draft step per block and lifted the 128-token
cell from 32.0 to 33.7 tok/s, and sizing the LM head register tile to the actual
verify row block (two, four, or eight rows instead of always sixteen) cut the
output head from 18.9 to 16.3 ms and lifted the cells a further ~4% to 35.2 and
39.4 tok/s, and a multi-activation-row gemv-row head then cut it to 11.8 ms and
reached 37.6, 43.1, and 30.1 tok/s. The 512-token cell now matches plain
decode. At 128 tokens, draft depths 2, 3, and 4 all land near
35 tok/s while depth 1 drops to about 29 tok/s, so the verify cost scales with
the number of rows instead of amortizing.

Per-operation profiling of a three-row verify puts the output LM head at about
11.8 ms (26%), the dense batched GEMVs at about 12.3 ms (27%), and the routed
experts at about 14.6 ms (32%). The small-row LM head now reuses each decoded
weight span across the verify rows; the routed experts are the next target.

The router assignment explains most of that scaling. A 3-row verify batch has a
mean expert union of 0.635 of its 24 row-expert slots, about 15 distinct experts
against 8 for a single row, so the grouped verify reads roughly 1.9x the expert
bytes of a single-row forward. The remaining gap is small-batch grouped-kernel
overhead plus the per-block state snapshot and sequential draft round trips.
The reference's optimized small-batch expert path, device-side draft loop, and
cheap rollback are the difference.

The MTP path is not the production decode route. It is recorded because it is
the measured reference gap: a faster small-batch verify route (decode-style
selected experts instead of the grouped prefill path), a device-resident draft
loop, and a smaller rollback would all have to improve before MTP beats plain
decode. The 4096- and 8192-token MTP cells were not measured; the MTP prompt
draft KV is built one token at a time, so the longer prompts were out of scope
for this record.

## Current attribution

Event-instrumented device time is a diagnosis, not the wall measurement; the
per-operation events add host gaps.

### Prefill 512 rows, fast route

`YUUKA_QWEN4_FAST_NUMERICS=1 YUUKA_QWEN4_PROFILE_PREFIX=0
YUUKA_QWEN4_PROFILE_ROWS=512`, one timed repetition:

| Class | ms | Share |
| --- | ---: | ---: |
| Dense GEMM (Q8_0 int8 MMQ, BF16 rocBLAS, router, HC projections) | 116.46 | 29.1% |
| Expert gate/up MMQ | 112.39 | 28.1% |
| Expert down MMQ | 79.65 | 19.9% |
| Hyper-connection elementwise | 32.45 | 8.1% |
| Gated delta-net recurrence | 25.95 | 6.5% |
| Activation quantize, MoE reduce, and route | 19.44 | 4.9% |
| QSA attention, indexer, and select | 7.12 | 1.8% |
| LM head, PLE, norms, RoPE, and copies | 7.04 | 1.8% |
| Device total | 400.50 | 100% |

Event instrumentation inflates the per-operation intervals: the timed wall for
the same cell is 385.4 ms, while the profile sums to 400.5 ms. Use the class
shares, not the absolute total.

### Decode

One token after the stated prompt; same event profile:

| Class | 128 | 2048 | 8192 |
| --- | ---: | ---: | ---: |
| QSA attention, indexer, and select | 0.31 | 1.29 | 2.11 |
| Selected experts (gate/up and down) | 4.68 | 4.75 | 4.73 |
| Streaming dense matvec | 10.74 | 10.89 | 10.88 |
| Narrow gemv and gemv pair | 3.29 | 3.34 | 3.34 |
| Output LM head | 2.28 | 2.28 | 2.28 |
| Hyper-connection | 2.22 | 2.29 | 2.29 |
| Embedding, recurrence, routing, norms | 3.15 | 3.57 | 3.57 |
| Profiled total | 26.68 | 28.40 | 29.20 |

The corresponding timed decode wall is 22.79, 24.46, and 24.92 ms/token at the
128, 2048, and 8192 contexts. The event profile's absolute total is higher
because each operation carries instrumentation; the class shares are the
diagnosis.

## Current route

- **Fast prefill is the default** for `qwen4exp` plans of at least 128 rows;
  submissions cover up to 512 rows. Shorter chunks and every plan under
  `--prefill-exact` keep the tier-1 arithmetic. The fast route uses int8 MMQ for
  Q8_0 dense weights, grouped expert MMQ, the tiled FP32 router for whole
  64-row blocks, the BF16 hyper-connection up/read-mix fusion, and the 8:1
  sparse WMMA QSA kernel beyond the selection budget.
- **Tier-1 exact** keeps the 16-row arithmetic, the per-row FP32 router, the
  standalone Q8_0 HC inject projection, and the 512-output decode floor for its
  final row, so its last-row logits stay bitwise reproducible.
- **Decode selected experts** use the compile-time typed K-quant span decoders
  for Q4_K, Q5_K, and Q6_K; the IQ codebooks use their own span decoders. The
  typed route is bitwise equal to the generic selected route.
- **Decode matvecs** use the one-row streaming family with a 512-output floor
  for F32 and a 256-output floor for the other dtypes. The F32 router and the
  32-output recurrent projections stay per-row; the 256-output Q8_0 HC down
  projection takes streaming.
- **QSA decode** uses the scalar selected-block kernel with a 16-key LDS tile
  and sixteen split-key partials. Prefill uses the sparse WMMA kernel for the
  8:1 head group once the selection truncates.
- **Hyper-connection inject** is fused into the norm on the fast prefill route
  only; decode keeps the standalone projection.

## Decisions and rejected routes

- **Fast prefill default with an unmet 0.999 cosine gate.** The fast route is
  the production default because it is several times faster than tier 1 at 512
  rows; its own numeric gate records 0.986-0.996 cosine with a common top-10,
  identical 64-token greedy continuations, and 0.0000% teacher-forced PPL
  drift. The 0.999 criterion is recorded as unmet rather than relaxed.
- **Hyper-connection inject fused into the decode norm.** Rejected: it moved
  the fourth greedy token at prompt 1055, so decode keeps the standalone
  projection.
- **QSA decode tile and splits.** Selected: a 16-key LDS tile and sixteen
  split-key partials. Thirty-two splits measured slower.
- **Selected-expert row and warp tiling.** Rejected: two rows per warp and eight
  warps per block both measured slower than the one-row, four-warp form.
- **F32 GEMV warp-tail reduction.** Bitwise equal but timing-neutral, so it was
  not kept.
- **K-quant eight-value span decoder.** The decoder matched the four-value form
  in isolation, but replacing it in the selected kernel changed the dot
  accumulation enough to fail the bitwise selected-MoE gate, so it was
  rejected.

## Known limits

- The pure-Go CPU reference diverges from the GPU above 17 tokens: relative
  logit RMS is 5.6e-6 at 3 tokens, 1.6e-5 at 17, and 3.3e-2 at 33, independent
  of chunk size. The tier-1 gate anchors against the CPU reference at 17 tokens
  and uses the 16-row GPU path for longer prompts.
- The 128-token prefill cell is structurally limited by one request reading the
  weights once. Multi-request batching is not part of this record.
- The 2048-token decode cell is 1.2% behind the reference because QSA selects
  the full dense window there. The remaining cost is split between that QSA
  kernel and the weight path: selected experts, the F32 router, and the
  hyper-connection elementwise path.
- The fast route does not meet the 0.999 prefill-logit cosine criterion; the
  top-10 and greedy criteria pass.
- The decode CPU-oracle gate needs `YUUKA_TEST_LLAMA_ROOT`. This run used the
  main `../llama.cpp` tree; the older `strix-llama.cpp` tree predates the qwen4
  tokenizer and cannot load this checkpoint.
- The comparison covers one checkpoint, one device, and one matched token
  stream. Clocks are not pinned, and only single-request prefill and decode are
  measured; serving throughput is out of scope.
- No 32768-token prompt was measured; the 8192-token stream is the longest
  verified prompt in this record.
- The decode attribution uses per-operation HIP events. Instrumentation inflates
  the per-operation intervals, so its absolute total is higher than the timed
  wall; the class shares are the diagnosis.

## Reproduction

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
go build ./... && go vet ./... && go test ./... && go test -race ./... && go test -tags hip ./...

M35=/mnt/data/ai/llm/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
L=/mnt/data/ai/llm/engines/llama.cpp
sha256sum "$M35" "${M35/00001-of-00002/00002-of-00002}"
YUUKA_TEST_LLAMA_ROOT=$L YUUKA_TEST_QWEN4_MODEL=$M35 go test -tags hip ./engine/gpu \
  -run '^TestRealQwen4ExpGPUDecode$' -v -timeout 45m
YUUKA_TEST_QWEN4_MODEL=$M35 go test -tags hip ./engine/gpu \
  -run '^TestRealQwen4ExpGPUPrefill$' -v -timeout 60m
YUUKA_TEST_QWEN4_MODEL=$M35 YUUKA_TEST_QWEN4_FAST_NUMERICS=1 go test -tags hip ./engine/gpu \
  -run '^TestRealQwen4ExpGPUPrefillFastNumerics$' -v -timeout 90m

OUT=/tmp/yuuka-qwen4-bench
mkdir -p "$OUT"
c++ -std=c++17 -O3 -Wall -Wextra -Werror -Wno-deprecated-declarations \
  -I"$L/include" -I"$L/ggml/include" bench/prefill-compare/llama/driver.cpp \
  -L"$L/build/bin" -Wl,-rpath,"$L/build/bin" -lllama -lggml -lggml-base \
  -o "$OUT/llama-compare"
CGO_LDFLAGS="-L$PWD/build" go build -tags hip -o "$OUT/yuuka-compare" ./bench/prefill-compare
export LD_LIBRARY_PATH="$PWD/build:$L/build/bin"
"$OUT/yuuka-compare" -model "$M35" -tokens "$OUT/tokens.i32" -prompt 8192 -write-tokens

for p in 128 512 2048 4096 8192; do
  "$OUT/yuuka-compare" -model "$M35" -tokens "$OUT/tokens.i32" -prompt "$p" -chunk 512 -warmup 3 -reps 5
  "$OUT/llama-compare" "$M35" "$OUT/tokens.i32" "$p" 512 3 5 "$OUT/logits-$p.f32"
done
for p in 128 512 2048 4096; do
  "$OUT/yuuka-compare" -model "$M35" -tokens "$OUT/tokens.i32" -prompt "$p" -chunk 512 -decode 128 -warmup 3 -reps 5
  "$OUT/llama-compare" "$M35" "$OUT/tokens.i32" "$p" 512 3 5 "$OUT/dec-$p.f32" 128
done
"$OUT/yuuka-compare" -model "$M35" -tokens "$OUT/tokens.i32" -prompt 8192 -chunk 512 -decode 128 -decode-greedy -warmup 2 -reps 3
"$OUT/llama-compare" "$M35" "$OUT/tokens.i32" 8192 512 2 3 "$OUT/dec-8192.f32" 128 greedy
"$OUT/yuuka-compare" -model "$M35" -tokens "$OUT/tokens.i32" -prompt 128 -chunk 512 -decode 256 -warmup 3 -reps 5
"$OUT/llama-compare" "$M35" "$OUT/tokens.i32" 128 512 3 5 "$OUT/dec-128-256.f32" 256
```
