# Qwen4-35B-A3B (qwen4exp) benchmark

Current single-request comparison of the `Qwen4-35B-A3B-UD-Q4_K_M`
checkpoint (shards `-00001-of-00002` and `-00002-of-00002`) against
`../llama.cpp` and, in [Matched comparison with
strix-llama.cpp](#matched-comparison-with-strix-llamacpp), against
`../strix-llama.cpp` on gfx1151. The `../llama.cpp` tables were re-measured
2026-12-07 against the reference build at
`1579b02545274244eb159d204218d8dfab37baf0`; the yuuka implementation tree for
the Phase 6 release record is
`c93c7693d37dfd5da28b7a771143640b262e54e7`, and the Phase 7 release tree is
`c3554060465a96e656dba3c6fa959f37599ef780` (2026-12-08). The
`../strix-llama.cpp` section remains the 2026-12-06 record at
`95b2b262856823ea9a6910327779e991c12c1fc2`; the device-resident MTP cycle was
measured on the tree at `ba89de57ca20e384afabca2eabdd00d039f41f11`, and the
adaptive draft depth on the tree at
`10c014749c6a4ff2668ace8f715ecdeb7e64fc45`. This is the latest measurement
record; the earlier step-by-step tables were removed. The fast quantized prefill
route is the default for plans of at least 128 rows, and `--prefill-exact`
keeps the tier-1 arithmetic. The
[Phase 7 release record](#phase-7-release-record-2026-12-08) records the final
acceptance cells. Correctness gates are recorded below.

Latest matched results:

- **Prefill**: 0.91x the reference time at 128 prompt tokens, 0.72x at 512,
  and 0.64x-0.65x from 2048 through 8192 (yuuka / llama.cpp time).
- **Decode**: 1.043x at a 128-token context, 1.037x at 512, 0.988x at 2048,
  1.006x at 4096, and 1.024x at 8192 (yuuka / llama.cpp tokens per second).
- The remaining decode loss is the 2048-token cell, where the QSA selection
  budget covers the whole visible window and the reference's flash-attention
  path is still faster.
- The fast-route 0.999 prefill-logit cosine criterion is not met; the top-10,
  greedy continuations, and teacher-forced perplexity criteria are met.
- The matched tables below are the 2026-12-07 run. The yuuka 128/512 cells use
  chunk 512 and the 2048/4096/8192 cells use chunk 2048; the reference uses
  `n_batch = n_ubatch = 512`. The
  [Phase 7 release record](#phase-7-release-record-2026-12-08) has the current
  release-tree acceptance cells, and the
  [post-release re-screen](#post-release-2048-dense-re-screen-2026-12-07) has
  the 2026-12-07 dense re-screen.

Latest matched results against `../strix-llama.cpp` `1bbb0aa` (a different,
qwen4-optimized reference; see the added section), re-measured on the tree at
`95b2b26`:

- **Prefill**: 1.63x the strix time at 128 prompt tokens, 1.60x at 512, 1.66x
  at 2048, 1.29x at 4096, and 1.16x at 8192 (yuuka / strix) on the `95b2b26`
  tree. With the post-release yuuka cells the ratios are 0.90, 1.16, 1.12,
  0.89, and 0.81; the strix cells were not re-run and the chunk differs, so
  that comparison is directional.
- **Decode**: 0.86x at a 128-token context, 0.85x at 512, and 0.90x from 2048
  through 8192.
- The gap is structural: strix's grouped qwen4 expert kernels, its
  weight-prefetch side stream, and its smaller HC and embedding kernels.

## Environment and protocol

| Field | Value |
| --- | --- |
| Date | 2026-12-08 for the Phase 7 release cells; 2026-12-07 for the `../llama.cpp` and Phase 6 cells; 2026-12-06 for the `../strix-llama.cpp`, decode, and MTP cells |
| Model | `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` and `Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` |
| Commit | `c3554060465a96e656dba3c6fa959f37599ef780` for the Phase 7 release cells; `c93c7693d37dfd5da28b7a771143640b262e54e7` for the Phase 6 yuuka cells; `1579b02545274244eb159d204218d8dfab37baf0` for the `../llama.cpp` reference; `95b2b262856823ea9a6910327779e991c12c1fc2` for the `../strix-llama.cpp` section; `ba89de57ca20e384afabca2eabdd00d039f41f11` for the device-resident MTP cycle; `10c014749c6a4ff2668ace8f715ecdeb7e64fc45` for the adaptive draft depth |
| Model SHA-256 | `e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76` (shard 1), `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` (shard 2) |
| Model size | 23,664,328,800 + 11,520,258,240 bytes |
| Architecture | `qwen4exp`, 40 trunk layers: 10 sparse-attention (QSA) and 30 gated-delta-net layers |
| Quantization | UD-Q4_K_M; dense Q8_0 1.609 GiB, BF16 0.066 GiB, F32 0.086 GiB, Q5_K 0.031 GiB; routed experts 19.281 GiB |
| Tokenizer / chat template | GGUF-embedded |
| Device | AMD Radeon 8060S (gfx1151), 20 CUs reported by `yuuka_hardware_probe`, 120 GiB UMA |
| ROCm / HIP | ROCm 10.1.0-3 packages, HIP 7.16.26385-0000000 |
| Host | AMD Ryzen AI MAX+ 395, 32 threads, 120 GiB |
| Kernel / driver / firmware | 7.3.7-1-pve for the Phase 6 and `../llama.cpp` cells; 7.0.14-30-pve for the 2026-12-06 cells; amdgpu version not recorded |
| Power / thermal | not pinned; CPU governor `performance`, GPU 78 C and 2636 MHz (of 2900 MHz) at the start of the Phase 6 run; the Phase 7 release cells sampled 2,432-2,746 MHz with a 119.8 W peak package power |
| Go | go1.24.4, `-tags hip` |
| Reference implementation | `../llama.cpp` `1579b02545274244eb159d204218d8dfab37baf0` (build 12977, version 1.1.1-dev, Release, `GGML_HIP=ON`, ROCm backend), `n_gpu_layers 99`, split mode none, F16 K/V, flash attention auto, `n_batch = n_ubatch = 512` |
| yuuka route | fast prefill (default), F16 KV, chunk 512 or 2048 as selected per cell, no HIP Graph replay |
| Sampling | greedy |
| KV format | F16 |
| Prefill chunk | 512 for the 128/512-token cells and the `../llama.cpp` comparison; 2048 for the 2048/4096/8192 Phase 6 and Phase 7 release cells (the fast cap); the CLI/server default stays 512 |
| Warmup / repetitions / statistic | 3 warmups and 5 timed repetitions, median; the `../strix-llama.cpp` section uses serve mode with 1 warmup, 3 repetitions, and 5 AB/BA rounds; the 8192-token decode cell uses greedy continuation with 2 warmups and 3 repetitions |
| Concurrency | 1 |
| Prompt set / token stream | one 8192-token file, `sha256 e613216db780a72fdbe796b31c63b4afabf273199dbc67f799b5c082d18e3e30` |
| Exclusions | model load, tokenization, and warmup are excluded; one process on the GPU at a time; clocks are not pinned |

## Correctness gates

Commands use `$M35` and `$L` as defined in Reproduction.

| Gate | Command | Result |
| --- | --- | --- |
| Native kernels | `ctest --test-dir build --output-on-failure` | 28/28 pass, including QSA, typed selected MoE, MMQ, F16 experts, the expert and dense tile-invariance tests, the wide F16 dense tile, the fused SSM convolution, LM-head, the fused reduce/combine, and plan validation |
| Go | `go build ./... && go vet ./... && go test ./... && go test -race ./... && go test -tags hip ./...` | pass |
| Real decode | `YUUKA_TEST_LLAMA_ROOT=$L YUUKA_TEST_QWEN4_MODEL=$M35 go test -tags hip ./engine/gpu -run '^TestRealQwen4ExpGPUDecode$' -v` | 16/16 CPU-oracle greedy tokens; max logit abs 1.06e-4; logit relative RMS 1.20e-5; graph replay bitwise equal to direct decode; peak VmHWM 22.63 GiB |
| Real prefill | `YUUKA_TEST_QWEN4_MODEL=$M35 go test -tags hip ./engine/gpu -run '^TestRealQwen4ExpGPUPrefill$' -v` | pass at 79/1055/2060 prompt tokens and chunks 1/17/128/256/512/1024/2048; greedy tokens identical |
| Tier-1 exact | `yuuka-compare -prefill-exact` logits compared with `cmp` at 128 and 512 rows | bitwise equal; the exact route keeps the 512-output decode floor for its final row |
| Dense tile invariance | `build/yuuka_hip_gemm_f16_tile_invariance_test` | byte-identical output across the 128- and 256-channel tiles, the 256- and 512-thread layouts, the F16 activation copy, and the magic Q8_0 decode |
| Typed selected MoE | `build/yuuka_hip_moe_mmq_test` | bitwise equal to the generic selected route for Q4_K, Q5_K, and Q6_K at the qwen4exp decode shape |
| Sparse QSA 8:1 | `build/yuuka_hip_qsa_sparse_f16_test` | pass; the 16:2 group at 64 rows with a 32-block budget matches the host reference, and the four-query packed tile matches the single-row tile within 7.45e-9 on a dense window at 1/64/65 rows and within 2.93e-6 on a truncated selection |
| Fused reduce/combine | `build/yuuka_hip_hc_test` | the fused op is byte-identical to the reduce + write-combine + norm/quant sequence at 1/7/64/129/512 rows, row offsets 0/7/512/1024, F16 expert rows, and a BF16 shared gate |
| Fused SSM convolution | `build/yuuka_hip_ssm_conv_f16_test` | the fused projection plus convolved recurrent chunk is byte-identical to the split projection plus standalone convolution at 128/129/161/512 rows over two chunks, including the raw tile-boundary rows and both carry states |
| Fast-route numerics | `YUUKA_TEST_QWEN4_MODEL=$M35 YUUKA_TEST_QWEN4_FAST_NUMERICS=1 go test -tags hip ./engine/gpu -run '^TestRealQwen4ExpGPUPrefillFastNumerics$'` | 0.9884-0.9971 cosine across the fused and split arms (repeated runs differ by ~0.002 through the atomic expert compaction); top-10 10/10, greedy equal, and PPL 0.0000% pass; the 0.999 criterion is unmet |

The fast-route gate records 0.9891-0.9969 cosine on plans of 128 or more rows
(1.000000 at 73, below the fast row floor), a common top-10 on every cell,
identical 64-token greedy continuations, and 0.0000% teacher-forced PPL drift at
73 tokens. The 0.999 cosine criterion is not met, so the test exits nonzero; the
record keeps the measured criterion rather than relaxing it.

## Phase 7 release record (2026-12-08)

This is the release record for the Qwen4 prefill Phase 7 plan (Phases 1-6 are
recorded in [Current attribution](#current-attribution)). The release tree is
`c3554060465a96e656dba3c6fa959f37599ef780`: the register-resident routed
experts, the fused MoE reduce and hyper-connection combine, the 256-channel
wide F16 dense tile with the cached F16 activation, the router and
hyper-connection screening, the packed four-query QSA tile, and the fused SSM
convolution. The plan's projected outcome was not reached; the phase gates and
the remaining gap are recorded below.

**Corrected ceilings.** gufo's `gfx1151_peak.hip` calibrator was rebuilt and
re-run on this host on 2026-12-08 (2.90 GHz reported, checksums verified). The
plan's 2026-12-07 values are shown for comparison:

| Path | 2026-12-08 | Plan record |
| --- | ---: | ---: |
| F16 WMMA issue rate | 55.04 TFLOPS | 55.06 |
| BF16 WMMA issue rate | 55.05 TFLOPS | - |
| int8 WMMA issue rate | 57.10 TOPS | 57.11 |
| VALU FP32 FMA | 24.08 TFLOPS | 24.12 |
| LDS read | 6,752 GB/s | 6,739 |
| DRAM read | 242.11 GB/s | 241.73 |
| DRAM write | 222.44 GB/s | - |
| DRAM copy (read+write) | 211.08 GB/s | - |

The production-attainable WMMA rate fed from LDS fragments is 47-52 TFLOPS
(the plan's microbenchmark; not re-run). The in-situ production clock during
the release runs was 2,432-2,746 MHz, which scales the issue rate down by about
8% from the calibrator's 2.90 GHz.

**Final attribution at 2048 rows** (fast route, fused SSM convolution, prefix
0, event-instrumented; profiled wall 918.87 ms, event sum 910.33 ms):

| Class | ms | Share |
| --- | ---: | ---: |
| Dense GEMM (including the 25.95 ms FP32 router) | 289.24 | 31.8% |
| Routed experts (F16 + int8) | 248.65 | 27.3% |
| Hyper-connection trio (fused reduce/combine + write-combine + norm/quant) | 101.95 | 11.2% |
| Gated delta-net recurrence + SSM boundary pass | 85.59 | 9.4% |
| HC up/read-mix Q8 | 69.08 | 7.6% |
| QSA attention + selection | 44.02 | 4.8% |
| Activation casts (F16 + BF16) | 21.12 | 2.3% |
| Beta/alpha pair, quantization, norms, RoPE, LM head, PLE, embedding, rest | 50.68 | 5.6% |
| Event sum | 910.33 | 100% |

The event sum is 85.8 ms below the plan's 2026-12-07 baseline of 996.1 ms
(-8.6%), not the 240.9 ms the plan projected. The plan allocated 110.1 ms to
the routed experts, 43.0 to the HC trio, 32.2 to the dense tile, 28.3 to the
router and `hc_down`, 13.5 to QSA, and 13.8 to the SSM convolution; the
measured class reductions are 36.3, 6.0, 9.4 (wide dense, including the fused
convolution's +4.5 ms), 2.9, 2.1, and 14.0 ms. `hc_up_read_mix_q8` (69.1 ms,
7.6%) has no phase in the plan and is unchanged.

**Efficiency against the corrected ceilings** (release classes at 2048 rows;
the rates use 2·M·N·K per projection, 39 MoE layers with 8 of 256 experts per
row, and the 512-row hyper-connection down blocks):

| Path | Release measured | Ceiling | Fraction |
| --- | ---: | ---: | ---: |
| Dense wide F16 GEMM @2048 (five shapes, fused conv included) | 27.5 TFLOPS (187.7 ms) | 47-52 TFLOPS | 53-58% |
| Routed experts @2048 | 16.2 TFLOPS (248.7 ms) | 47-52 TFLOPS | 31-34% |
| Routed experts weight read @2048 | 83.2 GB/s (20.70 GB) | 242.1 GB/s | 34% |
| Router F32 @2048 | 3.23 TFLOPS (25.95 ms) | 24.08 TFLOPS | 13% |
| `hc_down` int8 @2048 | 16.1 TOPS (41.45 ms) | 57.10 TOPS | 28% |
| `indexer.q_proj` BF16 @2048 | 13.6 TFLOPS (3.17 ms) | 47-52 TFLOPS | 26-29% |

The dense and expert cells move up from the plan's 26.1 and 14.5 TFLOPS (50-55%
and 28-31%); the router stays at the plan's 13% of the VALU ceiling and
`hc_down` is 28% of the int8 ceiling. The remaining class gaps are recorded in
[Known limits](#known-limits).

**Release wall cells** (`yuuka-compare`, 3 warmups and 5 repetitions,
interleaved fused/split A/B/BA around the Phase 6 change, median of medians,
one process on the GPU):

| Prompt | Chunk | Baseline 2026-12-07 | Phase 7 target | Release | Stretch | Gufo |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 512 | 127.3 ms / 1005 tok/s | <= 115 ms | 116.1 ms / 1103 tok/s | <= 100 ms | not measured |
| 512 | 512 | 284.6-295.9 ms / 1796 tok/s | <= 250 ms | 253.4 ms / 2020 tok/s | <= 225 ms | not measured |
| 2048 | 2048 | 979.3-1005.8 ms / 2036 tok/s | <= 800 ms | 928.2 ms / 2206 tok/s | <= 760 ms | 619 ms / 3306 tok/s |
| 8192 | 2048 | 4150.0 ms / 1974 tok/s | <= 3400 ms | 3948 ms / 2075 tok/s | <= 3200 ms | not measured |

None of the four throughput targets is met. The 128-row cell is 1.1 ms over,
512 rows 3.4 ms over, 2048 rows 128.2 ms over, and 8192 rows 548 ms over.
Relative to the recorded baseline the release gains 8.8%, 12.7% (midpoint),
6.5% (midpoint), and 4.9%; the plan projected about 31% at 2048 rows. The 2048
cell is 2206 tok/s against the plan's 2560 tok/s target, the 2695 tok/s stretch,
and gufo's 3306 tok/s.

**Phase gates against the plan:**

| Phase | Gate | Target | Release | Result |
| --- | --- | ---: | ---: | --- |
| 1 | Routed-expert F16 subtotal @2048 | <= 175 ms | 178.8 ms (179.1 recorded) | missed; the eight IQ4_XS layers stay on int8 at 69.9 ms, so the all-expert class is 248.7 ms |
| 2 | HC trio @2048 | <= 65 ms | 101.95 ms | missed |
| 3 | Dense wide @2048 | <= 165 ms | 187.7 ms | missed |
| 4 | Router @2048 | <= 12 ms | 25.95 ms | missed, recorded bounded |
| 4 | `hc_down` @2048 | <= 30 ms | 41.45 ms | missed |
| 5 | QSA @2048, prefix 2048 | <= 100 ms | 111.3 ms | missed |
| 5 | QSA @2048, prefix 0 | <= 32 ms | 43.43 ms (plus 0.59 ms selection) | missed; the dense paged route runs there |
| 6 | GDN class @2048 | <= 95 ms | 85.59 ms | met |
| 6 | GDN class @512 | <= 19 ms | 20.15 ms | missed by 1.15 ms |
| 4/5/6 | Expert, dense, QSA, SSM, HC bit-exactness | bit-identical | native tests pass | met |
| 4 | Decode and real prefill | no regression | 16/16 decode, identical prefill tokens | met |
| 4 | Fast numerics | top-10/greedy/PPL pass | 10/10, equal, 0.0000% | met |
| 4 | Fast numerics cosine | 0.999 | 0.9884-0.9971 | recorded unmet, not relaxed |

The environment is in family with the plan's record (same checkpoint, device,
chunk policy, and warmup/repetition protocol), and the class cells come from
HIP events in the same process; the misses are the class limits the phase
sections record: the expert weight read at 83 GB/s, the 512-row
hyper-connection blocking, the serial dense stage loop, the router's occupancy
bound, the int8 WMMA loop family, the QSA one-workgroup-per-CU bound, and the
SSM boundary pass.

**Release metadata.**

| Field | Value |
| --- | --- |
| Tree | `c3554060465a96e656dba3c6fa959f37599ef780` |
| Model | `Qwen4-35B-A3B-UD-Q4_K_M`, shard SHA-256 `e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76` / `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| Build | CMake Release, `-tags hip`; HIP 7.16.26385-0000000, ROCm 10.1.0-3 packages |
| Device | AMD Radeon 8060S (gfx1151), 20 CUs, 120 GiB UMA |
| Kernel / driver | 7.3.7-1-pve; power and clocks not pinned |
| Clock / power | 2,432-2,746 MHz sampled during the compare runs, peak package power 119.8 W; calibrator reports 2.90 GHz |
| KV / sampling / concurrency | F16, greedy, one request |
| Chunk | 512 at 128/512 prompt tokens, 2048 at 2048/8192 |
| Warmup / repetitions / statistic | 3 warmups, 5 timed repetitions, median of medians, interleaved A/B/BA |
| Prompt token stream | `sha256 e613216db780a72fdbe796b31c63b4afabf273199dbc67f799b5c082d18e3e30` |
| Exclusions | model load, tokenization, and warmup |

The per-phase attribution, A/B cells, and rejected routes stay in their phase
sections above: the register-resident expert route (G2 repack, non-temporal
codes, BF16 down output, double-buffered stages), the fused reduce/combine
(fused write+norm, F16 HC down operand), the wide dense tile (256-thread
transpose form, one fragment per wave, `StepK = 32`, 1024-thread blocks, the
register prefetch), the narrow dense cells (vectorized LDS reads, 32x32 and
64x128 router tiles, split-K), the packed QSA tile (packed two-row tile, halved
union words), and the fused SSM convolution (wave-private 256-thread window).

## Matched comparison with llama.cpp

Both engines consume the same token stream. Model load and tokenization are
excluded. The top-1 token agrees in every cell.

### Prefill

The last column is yuuka time divided by llama.cpp time, so a value below 1
means yuuka is faster. The yuuka 128/512 cells use chunk 512 and the
2048/4096/8192 cells use chunk 2048; the reference uses its recorded
`n_batch = n_ubatch = 512`.

| Prompt | yuuka ms | yuuka tok/s | llama.cpp ms | llama.cpp tok/s | yuuka / llama.cpp |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 127.3 | 1005.2 | 139.3 | 919.1 | **0.91x** |
| 512 | 277.8 | 1843.1 | 386.5 | 1324.6 | **0.72x** |
| 2048 | 986.7 | 2075.6 | 1551.5 | 1320.0 | **0.64x** |
| 4096 | 2033.7 | 2014.0 | 3127.6 | 1309.7 | **0.65x** |
| 8192 | 4150.0 | 1974.0 | 6461.9 | 1267.8 | **0.64x** |

The 128-token cell is one 128-row fast submission and remains weight-read
bound: a single request reads the dense and expert weights once without another
request to amortize them. yuuka is 1.09x faster at 128 tokens, 1.39x at 512,
1.57x at 2048, 1.54x at 4096, and 1.56x at 8192. All cells return the same
top-1 token as the reference. The 2048-8192 cells include the post-release dense
re-screen; the Phase 6 section records the release-tree cells before it.

### Decode

The decode cells are the 2026-12-06 matched record; the Phase 1-6 changes are
prefill-only, so decode is unchanged. The fresh Phase 6 oracle check is in the
Correctness gates table.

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

The legacy loop, recorded 2026-12-06 on the tree at `95b2b26`, kept the target
checkpoint and the draft hidden chain on the host:

| Context | yuuka plain | yuuka MTP | llama.cpp plain | llama.cpp MTP | llama MTP / yuuka MTP |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 43.06 | 37.6 | 40.23 | 74.42 | 1.98x |
| 512 | 42.77 | 43.1 | 36.81 | 67.44 | 1.56x |
| 2048 | 40.22 | 30.1 | 36.67 | 66.02 | 2.19x |

Draft acceptance there was 72.8% at 128, 92.4% at 512, and 85.3% at 2048. The
loop was slower than plain decode because the small-batch verify cost about
2.2x a single-row forward on the mixture-of-experts layers, and the per-block
state snapshot plus the sequential draft steps added about 6 ms per token. The
step reductions that preceded this record - reusing the first draft step's KV,
sizing the LM head tile to the verify rows, and a multi-activation-row
gemv-row head - took the cells to 37.6, 43.1, and 30.1 tok/s.

#### Device-resident cycle

The cycle now keeps its state on the device
(`ba89de57ca20e384afabca2eabdd00d039f41f11`):

- the target's non-paged sequence state is copied into a per-session device
  checkpoint (about 93 MiB for the 30 recurrent layers) instead of the ~93 MiB
  host round trip; `target_snap` falls to about 0.1 ms per cycle;
- the draft hidden chain is a device-to-device copy per step, and the draft
  head returns one int32 argmax instead of a full logit row;
- the verify head is followed by a device argmax, so only `rows*4` bytes cross
  to the host;
- the rebuild reads the verify or replay `hNextnBatch` rows directly.

| Context | yuuka plain | MTP depth 3 | MTP depth 4 | llama.cpp MTP |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 43.06 | 47.33 | 52.55 | 74.42 |
| 512 | 42.77 | 42.50 | 46.63 | 67.44 |
| 2048 | 40.22 | 35.47 | 27.72 | 66.02 |

Draft depth sweep at 128: depth 2 is 40.13, depth 3 47.33, depth 4 52.55, and
depth 5 51.07 tok/s. At 2048, deeper chains lose acceptance (depth 3 accepts
120 of 128 drafts; depth 4 accepts 103 of 153) and depth 4 is worse, so the
caller keeps the depth instead of a single global default.

Per-cycle profile at 128 with depth 3 and a three-row verify: the target
checkpoint is about 0.1 ms, drafting about 10.6 ms, verify 47.5 ms, rebuild
about 2.6 ms, and restore below 0.01 ms. The verify's operations are dense
batched GEMV at 12.66 ms (26.6%), the LM head at 12.02 ms (25.3%), the grouped
gate/up at 7.98 ms (16.8%), and the grouped down at 7.20 ms (15.1%).

#### Selected-expert verify A/B

`Options.MoEVerifySelected` routes the verify through the selected-expert
kernels with rows greater than one. It is token-identical to the grouped route
on the real checkpoint, but slower: 37.83 vs 51.48 tok/s at 128 and depth 3,
with the same direction at 512 and 2048. The selected route reads `rows*used`
expert slices, while the grouped route reads the smaller union (about 15 of 24
row-expert slots at three rows). The route is rejected: the grouped work-tile
verify remains the default and the flag stays an A/B toggle.

#### Adaptive draft depth

`Options.MTPAdaptiveDepth` chooses the draft length from a measured context
prior and the recent acceptance. Below 1024 prompt tokens it starts at depth 4;
at or above it starts at depth 3. It keeps depth 4 only while the recent
accepted/drafted ratio stays at or above 0.75, backs off to depth 3 below that,
and probes depth 4 again after 64 depth-3 cycles. The all-logits verify plan is
cached per row count so a depth change does not rebuild it.

| Context | fixed depth 3 | fixed depth 4 | adaptive (`maxDraft` 4) |
| ---: | ---: | ---: | ---: |
| 128 | 47.33 | 52.55 | 52.45 |
| 512 | 42.50 | 46.63 | 45.70 |
| 2048 | 35.47 | 27.72 | 35.43 |

The adaptive row matches the better fixed cell at every context; the 512 cell
is 2% below fixed depth 4, within the run-to-run spread. The context prior is
the measured decision in [Decisions and rejected
routes](#decisions-and-rejected-routes); the gate and probe interval are the
constants in `engine/gpu/qwen4_mtp_policy.go`. The flag stays opt-in until the
caller asks for a maximum draft of at least four.

#### Remaining gap

MTP now beats plain decode at 128 (depth 3 and 4) and 512 (depth 4), and
remains behind at 2048. The remaining cycle is the three-row verify. Its routed
experts are about 32% and the grouped union is why the verify costs about 2x a
single-row forward. The 4096- and 8192-token MTP cells were not measured; the
prompt draft KV is still built one token at a time, so the device change removed
the host round trips there but not the sequential pass.

## Matched comparison with strix-llama.cpp

The llama.cpp tables above use `../llama.cpp` `1579b02`. `../strix-llama.cpp`
is a different reference: it gained qwen4 model support and a qwen4-specific
decode and prefill series after that tree was measured, so the two references
are not interchangeable. This section records a matched run against
`../strix-llama.cpp` `1bbb0aa4922d82c71935de2a2cae79b6260adc85`, re-measured
2026-12-06 on the same machine, checkpoint, token stream, driver, chunk, and KV
format as the tree at `95b2b262856823ea9a6910327779e991c12c1fc2`.

| Field | Value |
| --- | --- |
| Reference implementation | `../strix-llama.cpp` `1bbb0aa49`, Release, `GGML_HIP=ON`, `GGML_HIP_GRAPHS=ON`, `GGML_CUDA_FA=ON`, `GPU_TARGETS=gfx1151` |
| Measured tree | yuuka `95b2b262856823ea9a6910327779e991c12c1fc2`; `libyuuka_hip.so` rebuilt from HEAD, `yuuka-compare` built with `-tags hip` |
| Driver | `bench/prefill-compare/llama/driver.cpp`, `n_gpu_layers 99`, split mode none, F16 K/V, flash attention auto, `n_batch = n_ubatch = 512` |
| yuuka route | fast prefill (default), F16 KV, chunk 512, no HIP Graph replay |
| Warmup / repetitions / statistic | serve mode, 1 warmup and 3 repetitions per case, 5 AB/BA rounds, median of the 5 round medians |
| Decode stream | 64 greedy continuation tokens per case (all five rounds match yuuka at 64/64) |

The run used `bench/prefill-compare/interleave.py --mode serve` with cases
`fixed:128,fixed:512,fixed:2048,fixed:4096,fixed:8192`, five AB/BA rounds, and
greedy continuations that match yuuka at 64/64 on every case in every round.

### Prefill

| Prompt | yuuka ms | yuuka tok/s | strix ms | strix tok/s | yuuka / strix |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 229.4 | 558.0 | 140.8 | 908.8 | **1.63x** |
| 512 | 381.2 | 1343.0 | 238.6 | 2145.5 | **1.60x** |
| 2048 | 1465.5 | 1397.5 | 884.4 | 2315.6 | **1.66x** |
| 4096 | 2959.4 | 1384.1 | 2295.0 | 1784.7 | **1.29x** |
| 8192 | 5934.0 | 1380.5 | 5134.9 | 1595.4 | **1.16x** |

The last column is yuuka time divided by strix time. yuuka is 1.60x-1.66x
behind at 128-2048 tokens, 1.29x behind at 4096, and 1.16x behind at 8192 on
this tree. The cell set is the same as the llama.cpp table, so the difference is
the reference: strix's prefill path is ahead of both yuuka and `../llama.cpp`
on this checkpoint. Relative to the earlier strix run, yuuka is 3%-5% faster at
every length of 512 or more on this tree, consistent with the 64-assignment
prefill tile, while strix is unchanged within the round-to-round spread.

The Phase 6 final yuuka cells (127.3, 276.1, 1002.4, 2066.7, and 4211.9 ms at
chunk 2048 for the last three) are 0.90x, 1.16x, 1.13x, 0.90x, and 0.82x the
recorded strix times. The strix cells were not re-run on this tree and the chunk
differs, so that comparison is directional; the table above remains the matched
record.

### Decode

The first five rows generate 64 greedy tokens over a prompt of the stated
length, averaged over the five rounds.

| Context | yuuka tok/s | yuuka ms/token | strix tok/s | strix ms/token | yuuka / strix |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 43.51 | 22.98 | 50.58 | 19.77 | **0.86x** |
| 512 | 42.73 | 23.40 | 50.43 | 19.83 | **0.85x** |
| 2048 | 40.28 | 24.83 | 44.66 | 22.39 | **0.90x** |
| 4096 | 40.20 | 24.88 | 44.85 | 22.30 | **0.90x** |
| 8192 | 40.11 | 24.93 | 44.80 | 22.32 | **0.90x** |

The 128-token-context decode gap is 3.2 ms/token; it falls to 2.4-2.6 ms/token
at 2048 and above. Every cell generates from the same token stream, and the
greedy continuation matches the reference at 64/64 in all five rounds.

### Attribution

Event-instrumented yuuka time is a diagnosis, not the wall measurement; strix
kernel time from `rocprofv3` is also inflated and overlaps, so compare class
shares and signs, not absolute totals.

Prefill 512 rows (yuuka fast route, `YUUKA_QWEN4_FAST_NUMERICS=1`,
`YUUKA_QWEN4_PROFILE_ROWS=512`); strix kernel time is the prefill window of one
`rocprofv3` trace after excluding model-load repacking:

| Class | yuuka ms | strix ms | Delta |
| --- | ---: | ---: | ---: |
| Dense GEMM (`dense_gemm` / `mmb_tq8_dense` + `mmb_dense` + `mmb_g2_glu`) | 113.4 | ~114 | parity |
| Routed experts (`moe_gate_up_mmq` + `moe_down_mmq` / `mmb_routed*`) | 188.4 | ~109 | -79 |
| Hyper-connection (elementwise + up/down) | 32.6 | ~28 | -5 |
| Gated delta-net recurrence (`recurrent_chunk` / `gdn_*`) | 25.3 | ~12 | -13 |
| Activation quantize (`quant_q8_1`) | 11.3 | folded into the mmb path | -11 |
| MoE reduce (`moe_reduce_add` / `moe_weighted_reduction`) | 7.7 | 7.0 | parity |
| QSA attention | 6.0 | ~4.2 | parity |
| Device total / wall | 393.1 / 399.2 | ~290 / 230 | -163 wall |

The grouped routed-expert GEMM is the largest single prefill loss, and the
expert dtype mix controls where it sits. The checkpoint uses IQ4_XS gate/up in
8 trunk layers, Q4_K in 24, and Q5_K in 8 (the MTP layer is Q5_K; every down
projection is Q5_K except Q6_K in layers 32-39). The expert sweep at the qwen4
shape measures gate/up at 1.68 ms per IQ4_XS layer, 2.88 ms per Q4_K layer, and
4.04 ms per Q5_K layer; weighted by the layer counts that is 115 ms, matching
the 110 ms attribution. strix runs the 24 Q4_K layers through its in-place G2
repack and `mmb_g2_glu_kernel` (24 calls, 0.92 ms per layer), which is the
3.1x Q4_K gap; its non-Q4_K routed GLU kernels are about 2.0 ms per layer. A
naive BF16 decode+WMMA prototype without the repack measured 43% slower than
the int8 route at the real 4096-assignment scale, so the repack, not the
arithmetic switch, is the missing piece. Dense GEMM, HC, MoE reduce, and QSA
are at parity; the rest of the gap is the recurrence and the unfused Q8_1
quantize plus scheduling.

Decode, one token at 128 context; yuuka classes are event-instrumented, strix
classes are the kernel-time delta of a trace with and without one decode step:

| Class | yuuka ms | strix ms | Delta |
| --- | ---: | ---: | ---: |
| Dense and grouped matvec (`streaming_gemv` + `gemv` + `gemv_pair` / `mul_mat_vec_*`) | 14.0 | ~14.7 | parity |
| Selected experts (`moe_gate_up_selected` + `moe_down_selected` / `mul_mat_vec_q` + `topk_moe`) | 4.7 | ~2.5 | -2.2 |
| Output LM head | 2.3 | ~2.3 | parity |
| Hyper-connection elementwise (`hc` / `hc_*`) | 2.2 | ~0.9 | -1.3 |
| Embedding | 1.0 | ~0.15 | -0.8 |
| Recurrent, conv, routing, norms | ~1.5 | ~1.2 | -0.3 |
| Weight prefetch (side stream) | none | 4.0 | overlapped |

The dense matvec main-stream time is at parity, but strix hides about 4.0 ms of
weight-prefetch kernel time on a side stream, and its selected-expert, HC, and
embedding kernels are each smaller. The isolated prefetch A/B (patch
`set_prefetch_fn` to false, rebuild, same driver) measured 51.47 -> 49.05 tok/s
at 128 context and 45.75 -> 44.41 tok/s at 2048, so the prefetch is worth about
1.0 ms/token at short context and 0.7 ms/token at 2048.

### Decisions

- **The `../llama.cpp` tables are kept; this section is a second reference.**
  The older tree remains the record for the pre-strix comparison. The strix
  numbers must not be substituted into the llama.cpp tables.
- **The prefill priority is the Q4_K gate/up.** The 24 Q4_K layers cost
  2.88 ms each against strix's 0.92 ms G2 path, about 47 ms of the 512-row
  gap; the IQ4_XS and Q5_K layers add a smaller per-layer loss. Dense GEMM,
  HC, MoE reduce, and QSA are already at strix parity.
- **The decode priority is the selected-expert, HC, and embedding kernels.**
  The dense matvec is at parity on the main stream; the remaining structural
  loss is strix's overlapped weight prefetch and its smaller small-op kernels.

## Current attribution

Event-instrumented device time is a diagnosis, not the wall measurement; the
per-operation events add host gaps.

### Phase 0 harness baseline (2026-12-07)

This subsection records the pre-optimization harness baseline. It does not
change a dispatch default. The 512-row class shares match the table below
within run-to-run spread; the wall number is the timed replay.

| Prompt | Wall ms | tok/s | Largest classes |
| ---: | ---: | ---: | --- |
| 128 | 233.0 | 549 | Expert gate/up 105.2 ms (46.1%), down 46.4 (20.3%), dense 54.5 (23.9%) |
| 512 | 380.2 | 1347 | Dense 109.2 ms (29.1%), expert gate/up 107.7 (28.7%), down 67.3 (18.0%) |
| 1024, one chunk | 845.1 | 1212 | Dense 173.7 (20.9%), expert gate/up 158.3 (19.1%), down 103.1 (12.4%), HC 102.5 (12.4%) |

The 1024-row cell is a measurement-only one-chunk submission through
`Options.PrefillRowLimit`; it is not a production default. It is slower per
token than 512 because HC rises from 32.7 to 102.5 ms and GDN from 22.1 to
55.7 ms while the GEMMs amortize. Keep the 512 cap until the HC and GDN paths
are fixed.

The 128-token cell is weight-decode bound: expert gate/up and down cost 151.6
ms, almost the same as at 512 rows, and dense costs 54.5 ms. The per-dtype
split at 512 rows is Q4_K gate/up 2.90 ms/layer, Q5_K 4.20, IQ4_XS 1.40; down
Q5_K 1.68, Q6_K 1.95.

Measurement-only harness:

- `YUUKA_QWEN4_EXPERT_ROUTE=auto|mmq|q8|f32|f16` forces the qwen4
  routed-expert prefill route. `f16` selects the F16 WMMA route and fails
  explicitly on a dtype or shape it does not decode.
- `YUUKA_QWEN4_DISABLE_MOE_F16=1` keeps the int8 WMMA route for the routed
  experts on Auto dispatch, so the F16 and int8 routes run on identical plan
  inputs without forcing a route that the two-row gate plans do not support.
- `YUUKA_QWEN4_DISABLE_DENSE_F16=1` keeps the int8 MMQ and rocBLAS routes for
  the dense projections, so the wide F16 dense route and the previous routes run
  on identical plan inputs.
- `YUUKA_QWEN4_COUNTS_DIR` makes `BenchmarkRealQwen4MoECounts` write the real
  per-layer histograms at 128, 512, and 2048 rows.
- `YUUKA_F32_ROUTER_ROWMAJOR=0|1` forces the channel-block-first or
  row-block-first router raster order; the default selects row-block-first up
  to 512 rows.
- `build/yuuka_moe_sweep --counts <path> ...` runs the synthetic expert sweep
  with a captured histogram.

```bash
YUUKA_TEST_QWEN4_MODEL=$HOME/llm/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
YUUKA_QWEN4_COUNTS_DIR=/tmp/opencode/yuuka-moe-counts \
go test -tags hip ./engine/gpu -run '^$' \
  -bench BenchmarkRealQwen4MoECounts -benchtime=1x -v
build/yuuka_moe_sweep --counts /tmp/opencode/yuuka-moe-counts/rows512_layer08.counts \
  --dtype q4_k --down-dtype q5_k --rows 512 --experts 256 --used 8 \
  --hidden 2048 --ffn 512 --route mmq --tile-j 64 --compact
```

A temporary J=128 change to `qwen4MoEPrefillTile` measured 380.2 -> 440.3 ms
(gate/up 107.7 -> 132.3, down 67.3 -> 105.1) because the int8 `Tile<128>`
halves `kTileI` and the K step. The counts-driven layer-8 sweep reproduces the
same direction: J=64 4.42 ms (gate/up 2.70, down 1.56) against J=128 5.78 ms
(gate/up 3.06, down 2.52). The experiment was reverted; the int8 route keeps J=64. The Phase 1 F16 route
uses 128-assignment tiles and supersedes this note for the K-quant experts.

### Phase 1 F16 expert route (2026-12-07)

The routed K-quant experts now take the prefill-only F16 WMMA route
(`MOE_GATE_UP_F16` / `MOE_DOWN_F16`, `kernels/hip/moe/moe_f16.hip`). A CTA owns
one expert and 64 gate + 64 up channels (or 128 down channels), walks the
compact bucket in 128-assignment tiles, and skips the 16-row subtiles past the
live rows. Q4_K/Q5_K weights are read from a 256-value, 128-channel LDS block
with coalesced 16-byte loads; Q6_K/Q8_0 keep direct row reads. The activation
tile is double-buffered so the next K32 stage overlaps the current WMMA. The
gate/up pair writes the F16 SwiGLU rows directly; the down kernel consumes them
and writes FP32 for the existing reduce-add. Layers whose gate/up is IQ4_XS
keep the int8 route end to end, because the F16 down kernel needs the F16 tile.

Matched wall, `yuuka-compare` with chunk 512, one warmup and three timed
repetitions, same token stream and checkpoint as the Phase 0 baseline:

| Prompt | Phase 0 ms | F16 route ms | Target ms | Result |
| ---: | ---: | ---: | ---: | --- |
| 128 | 233.0 replay | 147.1 replay | 180 | met (secondary) |
| 512 | 380.2 replay / 385.4 compare | 311-314 replay / 303.4 compare | 310 | met |
| 2048 | 1484.5 compare | 1186.9 compare | 1200 | met |
| 8192 | 6165.4 compare | 4856.7 compare | no regression | met |

The replay cells use the same attribution harness as the Phase 0 baseline, so
the wall numbers are directly comparable. The compare cells use
`yuuka-compare` with chunk 512 and one warmup; the F16 samples were 304.8 /
303.4 / 302.7 ms at 512, 1182.5 / 1186.9 / 1197.6 at 2048, and 4832.6 / 4856.7
/ 4900.8 at 8192. The 128-token cell is the single 128-row fast submission; the
2048 and 8192 cells are the production four and sixteen 512-row chunks. The
2048 cell is within 1% of its target, so it is recorded as met but has little
margin.

Attribution at 512 rows (`YUUKA_QWEN4_FAST_NUMERICS=1`,
`YUUKA_QWEN4_PROFILE_ROWS=512`), event-instrumented device time; the wall is
the timed replay and the totals are not additive with the wall:

| Class | Phase 0 ms | F16 route ms |
| --- | ---: | ---: |
| Dense GEMM | 109.2 | 109.0 |
| Expert gate/up (F16 + remaining int8) | 107.7 | 61.4 (50.4 + 11.0) |
| Expert down (F16 + remaining int8) | 67.3 | 46.7 (35.0 + 11.7) |
| Hyper-connection | 32.7 | 32.3 |
| Gated delta-net recurrence | 22.1 | 22.4 |
| Activation quantize | 10.0 | 9.5 |
| MoE reduce | 7.7 | 7.9 |
| QSA | 7.0 | 7.1 |
| Wall | 380.2 | 311-314 replay, 303.4 compare |

The routed-expert total falls from 175.0 to 108.1 ms, which is below the
120 ms gate. The 128-row expert total is 65.7 ms (gate/up 31.3, down 22.0,
remaining int8 12.3), below the 70 ms gate, and its wall is 147.1 ms, below
the 180 ms secondary target.

Per-dtype prefill at 512 rows:

| Matrix | Phase 0 ms/layer | F16 route ms/layer | Gate ms/layer |
| --- | ---: | ---: | ---: |
| Q4_K gate/up | 2.90 | 1.57 | 1.2 (not met) |
| Q5_K gate/up | 4.20 | 1.82 | 2.0 (met) |
| Q5_K down | 1.68 | 1.21 | 1.5 (met) |
| Q6_K down | 1.95 | 1.15 | 1.3 (met) |
| IQ4_XS gate/up (int8) | 1.40 | 1.40 | unchanged |

The Q4_K gate/up per-layer gate (1.2 ms) is not met at 1.57 ms, while the
aggregate expert gate is met. The synthetic layer-8 sweep with the captured
routing measures 1.34 ms gate/up and 0.98 ms down for Q4_K/Q5_K after the LDS
block cache, against 1.88/1.13 for the same kernel without it; the real layers
with 100-138 active experts measure 1.5-1.8 ms.

Accuracy: the fast-route 0.999 prefill-logit cosine criterion is still not met.
The F16 route records 0.9858-0.9964 cosine at the 128-row cells and
0.9884-0.9951 at the 512-row cells, with a common top-10, identical 64-token
greedy continuations, and 0.0000% teacher-forced PPL drift at 73 tokens. The
int8 arm on the same cells (`YUUKA_QWEN4_DISABLE_MOE_F16=1`) records
0.9863-0.9962 at 128 rows and 0.9863-0.9949 at 512 rows; F16 is equal or better
on four of the five 512-row cells (up to +0.0060) and equal within noise at 128,
so the expert route is not what keeps the route below 0.999. The criterion is
recorded as unmet rather than relaxed; the remaining error is in the dense,
hyper-connection, and recurrent stages.

Verification: `hip_moe_f16_correctness` covers Q4_K/Q5_K/Q6_K/Q8_0, 1/16/17/
127/128/129 rows, empty/small/hot buckets, and deterministic reruns against an
independent host decoder and F16 reference; the relative RMS is below 3e-4.
`TestRealQwen4ExpGPUPrefill` passes at 79/1055/2060 tokens and chunks
1/512/1024, and the fast numerics gate keeps its top-10, greedy, and PPL
criteria.

### Phase 7 routed-expert register route (2026-12-07)

The routed-expert F16 route now keeps each wave's sixteen output rows' packed
codes in registers and stages only the activation tile in LDS
(`kernels/hip/moe/moe_f16.hip`). The previous LDS weight-block form stays
reachable as `YUUKA_OP_FLAG_MOE_F16_REFERENCE` and is the A/B arm below.

**Measured operand contract (gfx1151).** A probe kernel that fills one operand
with `lane * 16 + element` and the other with an identity selector shows:

- the A operand of row `r` is read from one lane only - lane `r` for even `r`,
  lane `r + 16` for odd `r` - at element `k` for even rows and `(k + 8) % 16`
  for odd ones;
- the B operand of row `n` is read from lane `n` for even `k` and from lane
  `16 + n` for odd `k`;
- swapping the roles is **not** bit-safe: the same four-slice product with the
  weights as A differs in the last FP32 unit on 94 of 256 outputs, so the route
  keeps activations as A and weights as B.

The B contract is what makes the single-decode form work: a lane decodes the
K16 half of its row that its half-wave owns and exchanges eight dwords with
`__shfl_xor(x, 16)`, which the backend lowers to `v_permlanex16_b32` in
isolation and to `ds_bpermute_b32` inside this kernel. The upper half-wave's
operand is the same eight dwords rotated by four, which is a register rename.

**Per-kernel resources** (`hipFuncGetAttributes`, `-O3`, gfx1151):

| Kernel | VGPR | LDS | Scratch |
| --- | ---: | ---: | ---: |
| gate/up Q4_K register route | 192 | 18,688 | 0 |
| gate/up Q5_K register route | 192 | 18,688 | 44 |
| down Q4_K register route | 192 | 24,832 | 0 |
| down Q5_K register route | 192 | 24,832 | 60 |
| gate/up Q4_K reference route | 169 | 37,120 | 0 |
| gate/up Q5_K reference route | 169 | 41,216 | 0 |
| down Q4_K reference route | 172 | 43,264 | 0 |
| down Q5_K reference route | 168 | 47,360 | 0 |

**Model-context A/B**, `BenchmarkRealQwen4GPUAttribution`, prefix 0,
`YUUKA_QWEN4_FAST_NUMERICS=1`, interleaved register/reference/register/
reference, one process on the GPU, same checkpoint
(`Qwen4-35B-A3B-UD-Q4_K_M`), F16 KV, chunk 2048 for the 2048-row cell and chunk
512 for the 512-row cell:

| Rows | Class | Reference ms | Register route ms | Delta |
| ---: | --- | ---: | ---: | ---: |
| 2048 | `moe_gate_up_f16` | 125.35 / 125.46 | 107.96 / 108.61 | -13.5% |
| 2048 | `moe_down_f16` | 80.10 / 80.99 | 71.06 / 71.31 | -11.6% |
| 2048 | wall | 980.4 / 982.8 | 948.9 / 954.6 | -3.0% |
| 512 | `moe_gate_up_f16` | 51.76 / 51.17 | 42.19 / 41.95 | -18.4% |
| 512 | `moe_down_f16` | 35.58 / 35.23 | 28.53 / 28.49 | -19.6% |
| 512 | wall | 289.6 / 288.1 | 277.3 / 273.0 | -4.7% |

The F16 expert classes are 179.1 ms at 2048 rows and 70.5 ms at 512 rows against
the reference route's 205.5 ms and 86.4 ms. The plan's Phase 1 targets (175 ms
at 2048 rows, 60 ms at 512 rows) are not met; the class moves 13-20% and the
remaining gap is in the expert weight read, which is still far from the 241 GB/s
DRAM ceiling.

The isolated `yuuka_moe_sweep --route f16 --diverse-skew --compact` cell agrees
(gate/up 3.41-3.42 ms against 3.91-3.97 ms, down 2.35-2.38 ms against
2.70-2.83 ms), but the acceptance gates are the model-context rows above.

**Bit-exactness.** `hip_moe_f16_tile_invariance` compares the two routes on
identical inputs and requires byte-identical F16 SwiGLU rows and FP32 down rows
at bucket sizes of 1, 7, 9, 16, 17, 33, 48, 95, 96, 127, 128, 129, and 512
assignments, with empty buckets, one hot bucket, one assignment per expert, and
the qwen4exp 2048-to-512 shape at 128 and 129 assignments, for every dtype pair.
That test is the bit-exactness evidence, because the model-context
`TestRealQwen4ExpGPUPrefillFastNumerics` gate is not reproducible to the last
digit on this host: two runs of the *same* route differ by up to 0.0035 cosine
(1337-token prompt at 128 rows, 0.991330 vs 0.994782), which is the same order as
the difference between the two routes (up to 0.0068, 1337-token prompt at 512
rows, 0.993642 register vs 0.986868 reference). Both routes stay inside the
recorded 0.989-0.997 band on most cells, keep top-10 at 10/10 on every cell, and
keep the teacher-forced PPL drift at 0.0000%. The 0.999 criterion stays recorded
as unmet, not relaxed.

**Rejected inside this phase** (all measured on the sweep cell, 2048 rows,
Q4_K gate/up and Q5_K down):

- *Staging the packed codes in LDS* (the previous form's coalesced block load)
  with 64-K stages and double-buffered activations: gate/up 5.18 ms against
  3.41 ms. The 53-64 KiB LDS footprint and the extra weight-block barriers cost
  more than the coalesced loads save.
- *Skipping the activation LDS read on the lanes the A operand is not read
  from*: 3.95 -> 4.13 ms on the reference route. The select forces a
  materialized zero operand and breaks the load scheduling.
- *A 64-K stage with the previous double-buffered activation tile*: the
  reference route at `kStepK = 64` measures 6.82 ms against 3.95 ms at 32,
  because `op[2][4]` doubles the weight operand registers.
- *A per-stage register prefetch of the weight codes*: it needs two stages of
  codes live, which pushed the kernel to 192 VGPRs with 140-196 B of scratch
  and measured 4.21 ms against 3.41 ms without it. The activation tile is
  staged directly from global with two barriers per stage instead.
- *A dynamic `int8` index into the hoisted Q6_K scale bytes*: the compiler
  allocated 20,480 B of extra LDS for the Q6_K gate/up kernel (39,168 B total).
  Reading the scale byte from the packed row removed it.

The plan's task 5 (F16 down output) is implemented and verified by the native
test, but the model path keeps FP32: the plan records that a separate F16 reduce
is measured neutral and that the output only pays once the reduce is fused, and
flipping it now would move the fast-route cosine that Phase 1 is required to
leave untouched.

### Phase 7 fused MoE reduce + hyper-connection combine (2026-12-07)

`MOE_REDUCE_HC_COMBINE_Q8` (ABI 28) fuses the three passes that follow the
routed-expert down projection into one kernel over the expert rows: the
weighted sum of the routed expert rows plus the gated shared expert, the
hyper-connection residual update, and the next mixer's norm, Q8_1 quantization,
and four Q8_0 injection dots. One workgroup owns one token row and stages the
updated `[4, hidden]` residual row in LDS, so the sublayer output is never
materialized and the norm pass does not re-read the residual. Each stage keeps
the arithmetic of the op it replaces: the reduce's ascending-slot FP32 sum and
block-reduced shared gate, the write-combine's `r + gate * sub_out`, and
`hc_norm_quant_q8`'s per-stream reduction tree, warp-to-chunk assignment, and
injection accumulation order.

**Per-kernel resources** (`hipFuncGetAttributes`, `-O3`, gfx1151, `hidden` 2048):

| Kernel | VGPR | LDS static | LDS dynamic | Scratch |
| --- | ---: | ---: | ---: | ---: |
| fused reduce/combine, FP32 rows, LDS stage | 42 | 5,264 | 32,768 | 0 |
| fused reduce/combine, FP32 rows, re-read operand | 46 | 5,264 | 0 | 0 |
| fused reduce/combine, F16 rows, LDS stage | 42 | 5,264 | 32,768 | 0 |
| fused reduce/combine, F16 rows, re-read operand | 46 | 5,264 | 0 | 0 |
| `hc_norm_quant_q8` (split route) | 44 | 4,240 | 0 | 0 |

**Model-context A/B**, `BenchmarkRealQwen4GPUAttribution`, prefix 0,
`YUUKA_QWEN4_FAST_NUMERICS=1`, `YUUKA_QWEN4_HC_DETAIL=1`, one process on the GPU,
same checkpoint (`Qwen4-35B-A3B-UD-Q4_K_M`), F16 KV, chunk 2048 for the 2048-row
cell and chunk 512 for the 512-row cell. Three alternating rounds per arm; the
per-class spread is below 1%:

| Rows | Class | Split ms | Fused ms | Note |
| ---: | --- | ---: | ---: | --- |
| 2048 | `moe_reduce_add` | 33.04 | 0.77 | only the cropped one-row layer |
| 2048 | `moe_reduce_hc_combine_q8` | - | 62.21 | replaces reduce + update + norm/quant of the MoE path |
| 2048 | `hc_write_combine` | 51.89 | 27.22 | the attention-to-FFN half stays split |
| 2048 | `hc_norm_quant_q8` | 23.46 | 12.41 | the attention-mix half stays split |
| 2048 | **three bins** | **108.42** | **102.62** | |
| 512 | `moe_reduce_add` | 8.08 | 0.21 | |
| 512 | `moe_reduce_hc_combine_q8` | - | 13.38 | |
| 512 | `hc_write_combine` | 7.83 | 4.64 | |
| 512 | `hc_norm_quant_q8` | 5.68 | 3.02 | |
| 512 | **three bins** | **21.59** | **21.25** | |

The fused class replaces 70.7 ms of the three split ops at 2048 rows
(33.04 reduce, half of `hc_write_combine`, half of `hc_norm_quant_q8`) with
62.21 ms, a 12% reduction of the fused portion; the traffic it removes is the
sublayer-output write and read and the residual re-read, 48 KiB of the 201 KiB
per row the three passes move. The fused kernel sustains about 151 GB/s of
device traffic against the 160-200 GB/s of the three ops it replaces, so the
class sum falls by 5.8 ms rather than by the 24% the traffic ratio suggests.
`dense_gemm`, `hc_up_read_mix_q8`, and the expert kernels are unchanged within
1% across the two arms.

**Wall**, `yuuka-compare`, 3 warmups, 7 repetitions, three interleaved
A/B/B/A rounds, median of medians, same checkpoint:

| Prompt | Chunk | Split ms | Fused ms | Delta |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 128 | 116.7 | 116.8 | +0.1 |
| 512 | 512 | 264.6 | 263.5 | -1.1 |
| 2048 | 2048 | 961.6 | 954.0 | -7.6 |

The same-arm spread at 2048 rows is 5-10 ms within a run and the split arm
produced two runs with a 985-990 ms cluster, so the -7.6 ms delta is read as the
class-sum delta rather than as a larger wall effect. The top-1 tokens are
identical in every cell (5388 at 128 and 2048, 13477 at 512).

**Rejected inside this phase**, all measured in the model context:

- *A single whole-chunk fused launch* instead of the 512-row producer/consumer
  blocks (`YUUKA_QWEN4_REDUCE_COMBINE_BLOCK=2048`): the fused class falls from
  62.11 to 57.23 ms, but the interleaved wall is 957.3 against 952.4 ms for the
  blocked form, so the blocking stays (Phase 7 task 3).
- *Re-reading the updated residual instead of the LDS stage* (`u[1]=1`): the
  fused class is 63.74 ms against 62.11 ms, so the stage stays even though it
  costs one workgroup per CU.
- *F16 expert rows* (`Options.PrefillMoEOutF16`): `moe_down_f16` falls from
  72.08 to 61.73 ms because it writes half the bytes, but the fused class rises
  from 62.11 to 63.62 ms, and the wall moves 959.6 -> 949.7 ms on a single
  replay. The route is not bit-identical to the FP32 form, so production keeps
  FP32 and the option stays off.

**Bit-exactness.** `hip_hc_correctness` runs the fused op against the
`MOE_REDUCE_ADD` + `HC_WRITE_COMBINE` + `HC_NORM_QUANT_Q8` sequence on identical
inputs and requires byte-identical residual, injection, per-(row,stream) scales,
Q8_1 digits, and Q8_1 block scales at 1/7/64/129/512 rows, at row offsets
0/7/512/1024, with F16 expert rows, and with a BF16 shared gate. The
model-context logits of the two routes differ by 0.84 at most on a 512-token
prompt, which is inside the 0.95 spread of two runs of the *same* route on this
host, so the logits comparison is not a gate here; the native test is.

**Fast-numerics cells.** Two fused and two split runs of
`TestRealQwen4ExpGPUPrefillFastNumerics` on this tree: every cell keeps top-10
10/10, identical 64-token greedy continuations, and 0.0000% teacher-forced PPL
drift. The cosine cells are 0.9876-0.9971 (fused) and 0.9867-0.9969 (split); the
same route differs by up to 0.0057 between two runs, so the two arms are not
distinguishable at this resolution. The 0.999 criterion stays recorded as unmet
and the gate exits nonzero on it, as since Phase 1.

**Acceptance against the plan.**

| Gate | Target | Measured | Result |
| --- | --- | ---: | --- |
| Fused class @2048 | <= 65 ms | 62.21 ms | met |
| Fused class @512 | <= 22 ms | 13.38 ms | met |
| Three bins @512 | <= 22 ms | 21.25 ms | met |
| Three bins @2048 | <= 65 ms | 102.62 ms | not met |
| Greedy tokens | identical | identical | met |
| Fast numerics cosine | unchanged band | 0.9876-0.9971 vs 0.9867-0.9969 | met (within run spread) |

The 2048-row three-bin gate is not met and is not reachable by this phase's
task list: 39.6 ms of the 102.6 ms is the attention-to-FFN half of
`hc_write_combine` and `hc_norm_quant_q8`, which has no routed-expert reduce to
fuse. Fusing that half as well is a separate measurement; the previous plan
recorded a loss for a fused write-combine plus norm on a different operand set
(22.1 ms against 8.5 + 7.7 ms at 512 rows), so it is left for a re-measurement
rather than assumed.

### Phase 7 Phase 3 wide dense tile (2026-12-08)

The wide F16 dense route moved from the 128-channel by 128-token tile to a
256-channel by 128-token tile with a 512-thread block: eight channel waves by
two token waves, each wave holding two 16-channel fragments and four 16-token
fragments, a 64-value K stage, 48 KiB of LDS, and direct fragment stores. The
CTA grid runs row tiles first so a channel block's weight stage is reused while
it is resident. Q8_0 weights use the 1024 magic decode, and the activation is a
cached F16 copy produced by one `CAST_F16` per projection group. The
128-channel by 128-token tile and its 512-thread form stay behind
`PrefillDenseTile`/`PrefillDenseThreads` for the tile A/B and the invariance
test; the 256-thread form of the 256-channel tile uses the LDS transpose
epilogue. `Options.DisablePrefillDenseF16` keeps the previous int8/rocBLAS
routes.

**Tile A/B at 2048 rows** (event-instrumented, one run per arm; the event sums
are not additive with the wall):

| Projection | 128ch/256thr | 256ch/512thr | 256ch/256thr transpose |
| --- | ---: | ---: | ---: |
| `attn_qkv` 2048 -> 8192 | 68.96 | 68.04 | 82.20 |
| `attn_gate` 2048 -> 4096 | 38.91 | 38.66 | 46.53 |
| `ssm_out` 4096 -> 2048 | 39.83 | 40.65 | 46.51 |
| `attn_q` 2048 -> 8192 | 23.11 | 22.85 | 27.35 |
| `attn_output` 4096 -> 2048 | 12.78 | 12.65 | 14.18 |
| Dense class | 287.75 | 286.86 | 321.37 |
| Profile wall | 927.7 | 927.3 | 960.5 |

The 256-channel tile is only about 1% ahead of the 128-channel tile in the
model; the 256-thread transpose form is 12% slower and its 256 VGPRs spill
(8-40 B of scratch). The grid runs row tiles first: the same one-fragment
512-thread form measured `indexer.q_proj` 10.31 ms with channel-first order
against 3.65 ms with row-first (`attn_qkv` 70.81 against 74.90), and the
selected two-fragment layout with row-first order measures 3.32 and 68.04 ms.

**Per-shape re-screen** (event-instrumented, ms; the previous routes are the
int8 MMQ/direct and rocBLAS selections):

| Projection | Rows | Previous | F16 tile | Selected |
| --- | ---: | ---: | ---: | --- |
| `attn_qkv` 2048 -> 8192 | 2048 | 74.88 | 67.96 | F16 |
| `attn_gate` 2048 -> 4096 | 2048 | 40.31 | 38.81 | F16 |
| `attn_q` 2048 -> 8192 | 2048 | 24.40 | 22.30 | F16 |
| `ssm_out` 4096 -> 2048 | 2048 | 39.82 | 40.47 | F16 |
| `attn_output` 4096 -> 2048 | 2048 | 12.15 | 12.60 | F16 |
| `attn_qkv` 2048 -> 8192 | 512 | 21.88 | 19.70 | F16 |
| `attn_gate` 2048 -> 4096 | 512 | 11.39 | 10.31 | F16 |
| `ssm_out` 4096 -> 2048 | 512 | 11.40 | 9.83 | F16 |
| `attn_q` 2048 -> 8192 | 512 | 7.53 | 6.53 | F16 |
| `attn_output` 4096 -> 2048 | 512 | 3.87 | 3.27 | F16 |
| `attn_qkv` 2048 -> 8192 | 128 | 6.87 | 5.19 | F16 |
| `attn_gate` 2048 -> 4096 | 128 | 3.42 | 3.63 | F16 (paired with qkv) |
| `ssm_out` 4096 -> 2048 | 128 | 3.89 | 6.51 | int8 |
| `attn_output` 4096 -> 2048 | 128 | 1.33 | 2.19 | int8 |
| `attn_q` 2048 -> 8192 | 128 | 2.29 | 1.73 | F16 |
| `ple_key` 2048 -> 8192 BF16 | 128 | 1.27 | 0.78 | F16 |
| `ple_value` 2048 -> 2048 BF16 | 128 | 0.23 | 0.28 | F16 |

The 4096 -> 2048 output projections take the F16 route from 256 rows up even
though the int8 tile is 1.2 ms faster at 2048 rows: the int8 route also runs
its own Q8_1 quantize for each of those groups, and the combined pass cost is
about 8.8 ms higher. At 128 rows the int8 tile wins both the GEMM and the
group total, so those two cells keep it. The 2048 -> 4096/8192 query
projections now take the F16 route at every fast-route row count, which is the
change from the Phase 2 table. At 128 rows the `attn_gate` cell alone is 0.2 ms
slower on the F16 tile, but its activation cast is shared with `attn_qkv` and
the pair improves from 10.29 to 8.82 ms, so the group keeps it.

**Model-context A/B** (`yuuka-compare`, 3 warmups and 5 repetitions, 3
interleaved rounds per prompt for 128/512 and 2 rounds for the longer cells,
median of medians; the same binary, the disabled arm adds
`-disable-dense-f16`). Checkpoint `Qwen4-35B-A3B-UD-Q4_K_M` (sha256
`e726deb2...` / `419b9385...`), gfx1151, HIP 7.16.26385, base commit `63eee17`
plus this change, F16 KV, chunk 512 for the 128/512 cells and chunk 2048 for
the 2048/4096/8192 cells; the sampled clock/power during the run was
2,476 MHz / 107.5 W.

| Prompt | Chunk | F16 tile ms | Previous routes ms | Delta |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 512 | 118.2 | 120.7 | -2.5 |
| 512 | 512 | 258.5 | 270.7 | -12.2 |
| 2048 | 2048 | 937.2 | 962.9 | -25.6 |
| 4096 | 2048 | 1978.6 | 1995.8 | -17.2 |
| 8192 | 2048 | 4037.8 | 4083.4 | -45.7 |

The per-prompt medians combine rounds with 5-10 ms same-arm spread at the
2048 cell and more at 8192, so the 4096 delta is read against that spread.
Attribution sums for the same arms: at 2048 rows the selected dense mix is
286.8 ms of event time with the cast class at 20.0 ms and the Q8_1 quantize at
3.7 ms, against 313.4 + 5.2 + 16.6 ms for the previous routes. At 512 rows the
dense class is 86.3 against 96.0 ms and the cast 1.9 against 0.5 ms. The cast
is a real cost: it converts every projection-group activation once, and the
vectorized 16-byte form is used for aligned spans.

**Rejected inside this phase**, all measured in the model context:

- *The 256-thread 256-channel tile.* It needs 256 VGPRs and spills 8-40 B
  (`attn_qkv` 82.20 vs 68.04 ms). The transpose epilogue form is kept as the
  A/B arm rather than production.
- *One channel fragment per wave at 512 threads.* `attn_qkv` 74.90-75.19 ms
  against 68.04 for two channel fragments by two token waves.
- *`StepK = 32` (`BK = 1`).* 24 KiB of LDS, but `attn_qkv` 76.22 ms; the extra
  stage barriers outweigh the occupancy the smaller stage could allow.
- *Four channel fragments per wave on the 128-channel tile.* 73.69 ms for
  `attn_qkv` against 68.96 for one fragment: the extra weight reads cost more
  than the removed activation reads save.
- *A 256-token row tile with `StepK = 32`.* 101.68 ms; the larger accumulator
  footprint does not fit the register budget.
- *1024-thread blocks.* 102.18 ms for `attn_qkv`.
- *A register prefetch one stage ahead.* Decoding inside the prefetch stalled
  the wave on the global load (82.76 ms). Holding the raw bytes and decoding at
  the next stage's commit removed the stall but still measured 72.49 ms, so the
  serial stage and compute loop stays.
- *A 128-channel tile with 512 threads.* 76.76 ms for `attn_qkv`.
- *Transpose epilogue for the production layout.* The selected 512-thread form
  has two token waves, so a 32-channel slab is not owned by one wave; the
  128-channel and 256-thread forms that can use it measured equal or slower
  than direct stores.
- *Non-vectorized cast.* The wide cast is 1.9 ms at 512 rows and 20.0 ms at
  2048 rows with the 16-byte form; the scalar form measured 3.3 ms on the
  512-row class in the preceding run. The vectorized form is selected.

**Acceptance against the plan.**

| Gate | Target | Measured | Result |
| --- | ---: | ---: | --- |
| Dense wide @2048 | <= 165 ms (31.2 TFLOPS) | 182.1 ms (28.3 TFLOPS) | not met |
| Dense wide @512 | <= 45 ms | 49.6 ms | not met |
| Per-shape re-screen | every shape keeps or improves | table above; 4096 -> 2048 keeps int8 only at 128 rows | met |
| `Options.DisablePrefillDenseF16` A/B | both arms recorded | attribution and wall tables above | met |
| Dense tile invariance | bit-identical across tile widths | native `hip_gemm_f16_tile_invariance` passes | met |
| Decode | no regression | 16/16 CPU-oracle tokens, graph replay bitwise equal | met |
| Real prefill greedy tokens | identical | identical at 79/1055/2060 tokens and chunks 1/17/128/256/512/1024/2048 | met |
| Fast numerics cosine | unchanged band (0.989-0.997) | 0.9891-0.9969; top-10 10/10, greedy equal, PPL 0.0000% | met; 0.999 still recorded unmet |

Verification on this tree: `ctest` 27/27, including the new
`hip_gemm_f16_tile_invariance`; `go build`, `go vet`, `go test`, `go test
-race`, and `go test -tags hip` pass; the real decode and prefill gates pass
with identical greedy tokens; the tier-1 `-prefill-exact` logits are bitwise
equal across runs at 128 and 512 rows; `TestRealQwen4ExpGPUPrefillFastNumerics`
keeps its top-10, greedy, and PPL criteria and exits nonzero only on the
recorded 0.999 cosine criterion.

The two throughput gates are not met: the selected mix is 10.4% above the
plan's dense target at 2048 rows and the 512-row class is 10.2% above its
target. The tile does lower the dense class and the wall, but the 256-channel
form is limited by one workgroup per CU (48 KiB LDS) and the serial
stage/compute loop; the measured gain over the 128-channel tile is about 1%,
not the 16% the target assumed. The remaining levers are the producer-side F16
writes (the cast costs 20 ms at 2048 rows) and a larger channel tile with a
different accumulator layout; neither is part of this phase.

### Phase 7 Phase 4 narrow dense shapes (2026-12-08)

The phase targets the two narrow dense cells: the FP32 MoE router
(`ffn_gate_inp`, 2048 -> 256, 39 operations) and the int8 hyper-connection
down (`8192 -> 256`, 310 operations at the 2048-row chunk and 79 at the
512-row chunk). The measured starting cells on this tree were 26.2-26.4 ms for
the router and 42.7 ms for the down at 2048 rows, and 10.0-10.6 ms and
10.8-11.0 ms at 512 rows.

**Router.** The 64-row by 64-channel tile stays. Five alternative tiles were
implemented and measured with the same ascending-K FP32 accumulator, so all of
them are byte-equal to the scalar router and were admitted by
`hip_gemm_correctness` at 512/1024/2048 and 65/1000/1055/2047 rows. Every one
lost the model-context cell:

| Router artifact at 2048 rows (39 ops) | Shape / threads | ms | Isolated TF/s |
| --- | --- | ---: | ---: |
| Selected 64x64 4x4 tile | 64 rows, 64 ch, 256 thr | **25.7-26.4** | 5.7 |
| Wider per-thread tile | 64x64, 8x4, 128 thr | 29.1-30.2 | 6.9 |
| Wider per-thread tile | 64x64, 8x8, 64 thr | not run | 4.5 |
| Wide block | 128x128, 4x4, 1024 thr | 38.5 | 4.4 |
| Wide block | 128x128, 4x8, 512 thr | 49.1 | 4.4 |
| Wide block | 256x128, 4x8, 1024 thr | 53.5 | 5.1 |

The isolated numbers are batched submissions of one 2 MiB weight matrix, so
they keep it resident; the model-context cell is about twice that time because
each layer's weight matrix is cold when the router runs. The wider blocks
halve or quarter the operand re-reads (the 64-row tile moves 128 MiB per
projection at 2048 rows, the 256-row tile 48 MiB) but lose 30-100% of their
throughput: the 8x4/8x8 forms cut the resident warps by 2-4x and the
128/256-row blocks drop to one block per CU. The cell is recorded as bounded at
3.2 TFLOPS against the 24.12 TFLOPS VALU ceiling; the 12 ms gate is not met.

The one change that survived is the block raster order. Up to and including a
512-row submission the router runs the row blocks of one channel block back to
back, which reuses the cold 2 MiB weight matrix while it is resident; larger
submissions keep the channel blocks of one row block together, which reuses
the 4-16 MiB activation. The order changes no output value. Model-context A/B
(`YUUKA_QWEN4_FAST_NUMERICS=1`, prefix 0, two alternating runs per arm):

| Rows | Channel-block-first (ms) | Row-block-first (ms) |
| ---: | ---: | ---: |
| 512 | 9.84 / 10.16 | **8.69 / 8.85** |
| 2048 | **25.71 / 25.99** | 30.55 / 30.92 |

The 512-row wall moves 266.1-266.5 -> 262.7-265.5 ms. The 512-row gate (<= 7
ms) is still not met.

**`hc_down`.** The direct int8 epilogue now specializes the dtypes without a
minimum (Q8_0, IQ4_NL, IQ4_XS) and without Q6_K's second 16-value scale: it
skips the odd scale-slot load and the `fmaf(0, ds, sum)` term, and the Q8_0
weight stage stops storing the unused zero slot. The skipped term is exactly
zero in FP32, so the output is unchanged (verified by `hip_prefill_mmq` and
`hip_hc_correctness`). Measured in the model (event-instrumented):

| Cell | Two-term epilogue | Single-scale epilogue |
| --- | ---: | ---: |
| `hc_down` @512 (79 ops) | 10.82-11.04 ms | 10.28-10.74 ms |
| `hc_down` @2048 (310 ops) | 42.72 ms | 41.30-41.58 ms |

Isolated (batched, one weight matrix): 0.1257 ms at 512 rows (17.1 TOPS),
0.2082 at 1024 (20.6), and 0.4425 at 2048 (19.4), against 0.1427, 0.2293, and
0.4402 before the change. Two further experiments were rejected:

- *A 64-channel by 64-token direct tile* (the same 32 blocks and work per
  block at 512 rows, 32 MiB instead of 40 MiB of operand traffic): neutral in
  the model at 128, 512, and 2048 rows (41.20 vs 41.34 ms at 2048), so the
  extra layout was removed.
- *A 1024-row hyper-connection block* (`YUUKA_QWEN4_HC_BLOCK=1024`): the down
  falls 41.30 -> 40.31 ms but `hc_norm_quant_q8` rises 12.17 -> 34.98 ms and
  the wall is 931.6 against 925.6 ms, so the 512-row blocking stays.

A staging-only and a compute-only run of the down kernel time the same as the
full kernel at every row count, so the cell is not operand-bandwidth bound;
the int8 WMMA loop family tops out at about 20.5 TOPS against the 57.11 TOPS
ceiling. Gufo's 32-channel by 128-token W8A8 tile reads its pre-tiled
activation directly from global, prefetches one 256-value weight stage, and
reaches 26.4 TOPS; that structure is the remaining lever and is not part of
this phase.

**Acceptance against the plan.**

| Gate | Target | Measured | Result |
| --- | ---: | ---: | --- |
| Router @2048 | <= 12 ms (7.0 TFLOPS) | 25.7-26.4 ms (3.2) | not met, recorded bounded |
| Router @512 | <= 7 ms | 8.69-8.85 ms | not met |
| `hc_down` @2048 | <= 30 ms (22.2 TOPS) | 41.30-41.58 ms (15.6) | not met |
| `hc_down` @512 | <= 7.5 ms | 10.28-10.74 ms (16.0) | not met |
| Greedy tokens | identical | identical at 79/1055/2060 tokens and chunks 1-2048 | met |
| Fast numerics cosine | unchanged band | 0.9923-0.9968 | met |

Verification on this tree: `ctest` 27/27, including `hip_gemm_correctness`
(the router byte-equality cells) and `hip_prefill_mmq` (the Q8_0 down cell
against the CPU oracle); `go build`, `go vet`, `go test`, `go test -race`, and
`go test -tags hip` pass; the real prefill gate returns identical greedy
tokens; the fast-numerics gate keeps top-10 10/10, identical 64-token greedy
continuations, and 0.0000% teacher-forced PPL drift, with the recorded 0.999
cosine criterion still unmet.

Wall, `yuuka-compare`, 3 warmups and 5 repetitions, one process on the GPU,
chunk 512 for the 128/512 cells and chunk 2048 for the 2048/8192 cells; the
sampled clock was 2,600-2,739 MHz and the peak package power 119.7 W during
the run. The same checkpoint as the Phase 6 record
(`Qwen4-35B-A3B-UD-Q4_K_M`, shard sha256 `e726deb2...` / `419b9385...`), base
commit `29505bf` plus this change, gfx1151, HIP 7.16.26385-0000000:

| Prompt | Chunk | Median ms | tok/s | Top-1 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 512 | 116.9 | 1095 | 5388 |
| 512 | 512 | 251.9 | 2033 | 13477 |
| 2048 | 2048 | 928.9 | 2205 | 5388 |
| 8192 | 2048 | 3963.5 | 2067 | 13477 |

The Phase 3 record measured 118.2, 258.5, 937.2, and 4037.8 ms on the same
cells, so the wall change is inside the run-to-run spread; the per-class
attribution above is the phase's evidence. The `hc_down` and router cells are
small shares of the wall at these prompts, so a wall delta was not expected.

### Phase 7 Phase 5 packed four-query QSA tile (2026-12-08)

The 8:1 Qwen4 sparse QSA route now packs four consecutive query rows into one
256-thread workgroup. The 32 (query, head) rows fill exactly two 16-row WMMA
panels, so no matrix row is padding, and one block serves the whole eight-head
group of one KV head. The key sweep covers the union of the four selections:
the union is built once per block from the ascending block lists with a
block-wide bitmap, an integer scan, and compact emission, and each entry
carries the block index plus a four-bit membership mask. Each row's mask bit
and causal bound are applied inside the online softmax. Four of the eight waves
cover one panel: a 64-value quarter of the QK product and a 64-wide strip of
the PV output. The softmax keeps the single-row tile's four-partial score sum
and sixteen-lane butterfly. The kernel uses 198 VGPRs and 30,152 B of LDS; the
single-row tile stays the fallback for every other shape and the A/B arm
(`Options.DisableQSAPacked`, `-qsa-single-row`, ABI 30
`YUUKA_OP_FLAG_QSA_SINGLE_ROW`).

Native tile coverage: `hip_qsa_sparse_f16_exact` runs the packed and single-row
tiles on a dense window at 1/64/65 query rows and compares them directly. One
row is bit-identical; 64/65 agree within 7.45e-9 (about 1-2 ULP), which is
recorded rather than rounded to zero. With a truncated sparse selection the
packed output is within 2.93e-6 of the host reference and 1.54e-6 of the
single-row tile.

Class A/B (event-instrumented, 2048 rows, `YUUKA_QWEN4_PROFILE_PREFIX=2048`,
fast numerics, two alternating pairs):

| Arm | `qsa_attention` ms |
| --- | ---: |
| Packed four-query tile | 112.74 / 109.76 |
| Single-row tile | 128.34 / 129.24 |

The class moves 128.8 -> 111.3 ms, a 13.6% reduction, and the plan's <= 100 ms
gate is missed by about 11 ms. The 2048-row chunk at prefix 0 keeps the dense
paged WMMA route and measures 44.14 ms, unchanged by this phase; the dense
window stages one K/V window per 16-row, four-head workgroup, so the packed
tile would stage twice the K/V bytes there. The prefix-0 wall cells (930-940
ms at 2048 tokens) are unchanged.

Wall, `yuuka-compare`, chunk 2048, 3 warmups and 5 repetitions, alternating
arms, one process on the GPU; the sampled clock was 2,600-2,720 MHz (median
2,708) and the peak package power 119.7 W during the 8192 run:

| Prompt | Packed ms | Single-row ms |
| ---: | ---: | ---: |
| 2048 | 938.6 / 935.5 | 936.3 / 939.3 |
| 4096 | 1922.9-1978.5 | 1946.7-1955.4 |
| 8192 | 3974.5 / 3963.0 | 3964.0 / 3973.2 |

The wall cells are inside the machine's 2-3% run-to-run spread; the ~17 ms
class saving per sparse chunk is below it. Top-1 matches at every cell.

Acceptance against the plan:

| Gate | Target | Measured | Result |
| --- | ---: | ---: | --- |
| QSA attention @2048, prefix 0 | <= 32 ms | 44.14 ms (dense route) | not met; unchanged |
| QSA attention @2048, prefix 2048 | <= 100 ms | 111.3 ms | not met by 11 ms |
| Bit-identical at 1/64/65 rows | required | 0 / 7.45e-9 | one row met; 64/65 recorded |
| Greedy tokens | identical | identical at every gate cell | met |

Verification on this tree: `ctest` 27/27, `go build`, `go vet`, `go test`,
`go test -race`, and `go test -tags hip` pass; real decode returns 16/16 exact
tokens with bitwise graph replay; real prefill keeps identical greedy tokens at
79/1055/2060 and chunks 1-2048; the fast-numerics gate keeps top-10 10/10,
identical 64-token greedy continuations, and 0.0000% teacher-forced PPL drift,
with cosine 0.9899-0.9973 and the 0.999 criterion still unmet.

Measured and rejected while selecting the schedule:

- *`__launch_bounds__(256, 2)` and `(256, 3)`*: the compiler keeps 198 VGPRs
  and the class does not move (112.6 ms), so the declaration stays at one
  minimum block.
- *Software-pipelined double-buffered sweep*: two tiles with the next K/V in
  registers one step ahead needs 249 VGPRs and 38,616 B of LDS, and the class
  rises to 120.5 ms because the occupancy falls; reverted.
- *Mask resolution per four softmax lanes (`kPerLane == ratio`)*: the 16-lane
  softmax keeps the single-row butterfly and resolves each key's membership bit
  from its LDS entry instead.

### Phase 7 Phase 6 fused SSM convolution (2026-12-08)

The gated delta-net four-tap depthwise convolution now runs in the epilogue of
the wide F16 input projection (`attn_qkv`, 2048 -> 8192, Q8_0). The production
256-channel by 128-token/512-thread tile keeps its K loop and FP32
accumulators; after the last stage it stages each 32-token window of the full
256-channel row block through the stage LDS, convolves tokens 3..31 from the
window, and writes the convolved rows to the projection output. The first three
rows of every window and the chunk's last three stay raw in the second output.
The recurrent op's applied form patches those rows from the raw span and the
previous chunk's carry state, then updates the state from the raw rows. Every
route calls the shared `ssm_conv4_value`, so the fused output is bit-identical
to the split projection plus convolution. The fused kernel keeps the production
tile's 159 VGPRs, zero scratch, and 49,152 B of LDS (one CTA per CU); the
boundary pass uses 66 VGPRs and no LDS. `Options.DisablePrefillSSMConv`,
`-disable-ssm-conv`, and `YUUKA_QWEN4_DISABLE_SSM_CONV=1` keep the split route;
the fused form requires the 256-channel/512-thread tile, so the channel-tile and
thread-layout measurement overrides also fall back to it.

**Event-instrumented A/B** (fast numerics, prefix 0, one run per arm; the event
sums are not additive with the wall):

| Rows | Class | Split ms | Fused ms | Delta |
| ---: | --- | ---: | ---: | ---: |
| 2048 | `recurrent_chunk` | 99.63 | 85.59 | -14.04 |
| 2048 | `dense_gemm` | 286.50 | 289.24 | +2.74 |
| 2048 | `attn_qkv` | 68.35 | 72.81 | +4.46 |
| 2048 | event sum | 924.01 | 910.33 | -13.67 |
| 512 | `recurrent_chunk` | 23.31 | 20.15 | -3.16 |
| 512 | `dense_gemm` | 84.70 | 86.73 | +2.03 |
| 512 | `attn_qkv` | 19.89 | 21.54 | +1.65 |
| 512 | event sum | 260.99 | 260.37 | -0.61 |

The fused route removes 14.04 ms from the recurrent class at 2048 rows
(the standalone convolution minus the boundary pass) and 3.16 ms at 512 rows.
Most of it reappears in `attn_qkv` (+4.46 and +1.65 ms); the net event sum is
13.67 ms lower at 2048 rows and 0.61 ms lower at 512.

**Wall A/B** (`yuuka-compare`, 3 warmups and 5 repetitions, interleaved
A/B/BA, median of medians, one process on the GPU; the sampled clock was
2,432-2,746 MHz and the peak package power 119.8 W):

| Prompt | Chunk | Fused ms | Split ms | Delta |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 512 | 116.1 | 116.9 | -0.8 |
| 512 | 512 | 253.4 | 255.3 | -1.9 |
| 2048 | 2048 | 928.2 | 947.0 | -18.8 |
| 8192 | 2048 | 3948 | 4001 | -53 |

Top-1 matches at every cell (5388 at 128/512/2048 and 13477 at 8192). The short
cells carry one or four chunks, so the per-chunk saving is below their run
spread; the 2048 and 8192 cells reduce by about the convolution's class time.

Acceptance against the plan:

| Gate | Target | Measured | Result |
| --- | ---: | ---: | --- |
| GDN class @2048 | <= 95 ms | 85.59 ms | met |
| GDN class @512 | <= 19 ms | 20.15 ms | missed by 1.15 ms; 13.6% below the same-tree 23.31 ms split arm |
| Fused vs split convolution | bit-identical | byte-identical at 128/129/161/512 rows over two chunks | met |
| Greedy tokens | identical | identical at every real-prefill gate cell | met |

The 512-row target is 0.858 of the plan's recorded 22.14 ms baseline; on this
tree the split arm measures 23.31 ms and the fused arm 0.864 of it. The
absolute miss is the boundary pass over 3/32 of the convolution rows on that
higher baseline, not a regression against the target ratio.

Verification on this tree: `ctest` 28/28; `go build`, `go vet`, `go test`,
`go test -race`, and `go test -tags hip` pass; real decode returns 16/16 exact
tokens with bitwise graph replay; real prefill keeps identical greedy tokens at
79/1055/2060 and chunks 1-2048; the fast-numerics gate keeps top-10 10/10,
identical 64-token greedy continuations, and 0.0000% teacher-forced PPL drift.
The fused and split fast-numerics runs span 0.9884-0.9971 and 0.9892-0.9970
cosine, and repeated runs of either arm differ by up to about 0.002 because the
expert compaction's slot order is atomic; cross-process cosine cells are
therefore not comparable, and the operator-level
`hip_ssm_conv_f16_exact` comparison is the bit-identity gate. The 0.999 cosine
criterion stays recorded as unmet.

Measured and rejected while selecting the form:

- *A wave-private 32-token window on the 256-thread transpose tile.* The Phase 3
  tile already measured 12% slower (`attn_qkv` 82.20 against 68.04 ms) and is
  256 VGPRs with spills, so the convolution uses the production 512-thread
  tile's shared window instead.
- *The 19 ms 512-row class gate.* The standalone convolution is 4.4 ms at 512
  rows (Phase 4 decomposition) and the fused class reduction is 3.16 ms, so the
  boundary pass accounts for about 1.2 ms and the reachable class is 20.15 ms on
  this tree. Recorded, not relaxed.

### Phase 2 wide F16 dense route and paired beta/alpha (2026-12-07)

The fast route adds two prefill-only gfx1151 selections:

- the wide F16 WMMA dense GEMM (`YUUKA_GEMM_PATH_F16_128`): 128 output
  channels by 128 tokens per CTA, Q8_0/BF16/F16 weights decoded to F16 in
  shared memory, FP32 activations and output. One weight stage serves twice the
  rows of the 64-token int8 direct tile, and the route skips the Q8_1 activation
  pass for the projections it serves;
- the paired Q8_0 beta/alpha projection (`PREFILL_Q8_0_PAIR`), which writes
  both rank-32 GDN rows from one shared activation tile instead of two
  32-output WMMA launches.

The wide route is selected per measured shape. The 2048 -> 4096/8192
projections keep int8 MMQ at the full 512-row chunk, the 512-wide outputs keep
int8 MMQ at every row count, and the 8192 -> 256 hyper-connection down keeps the
32-token int8 tile. The 4096 -> 2048 cells (SSM output and attention output),
the 256 -> 8192 hyper-connection up, and the 2048-wide BF16 indexer/PLE classes
take the F16 route. `Options.DisablePrefillDenseF16` restores the previous dense
routes for A/B; `Options.NoPairFusion` restores the separate beta/alpha
projections.

Matched wall, `yuuka-compare` with chunk 512, 3 warmups and 5 repetitions,
interleaved A/B/B/A with the previous dense routes (`-disable-dense-f16
-no-pair-fusion`), median of the interleaved runs per arm (2-8 runs):

| Prompt | Previous routes | Phase 2 | Phase 2 target | Result |
| ---: | ---: | ---: | ---: | --- |
| 128 | 139.3 compare | 129.4 compare | 160 | met (secondary) |
| 512 | 301.8 compare | 291.8 compare | 280 | 12 ms short |
| 2048 | 1177.0 compare | 1140.4 compare | 1050 | 90 ms short |
| 8192 | 4851.8 compare | 4696.3 compare | no regression | met |

The `-disable-dense-f16` arm keeps the int8 MMQ and rocBLAS dense routes and
`-no-pair-fusion` keeps the separate beta/alpha projections, so the two columns
run on the same binary and thermal state. The Phase 2 samples at 512 were
291.3-292.7 ms and the previous-route samples 301.4-302.2 ms; at 2048 the Phase
2 samples were 1139.5-1157.8 and the previous 1173.6-1183.1; at 8192 the Phase
2 samples were 4683.2-4709.5 and the previous 4834.1-4869.6; at 128 the Phase 2
samples were 129.2-129.7 and the previous 139.3-139.6. The same-arm spread is
about 1-6 ms, so the single-run cells recorded during development (288.0 /
1119.0 / 4651.0) are not used. The strix cells recorded earlier in this report
were not re-run on this tree; as a directional wall-time ratio (yuuka / strix)
the Phase 2 cells are 0.92 at 128, 1.22 at 512, 1.29 at 2048, and 0.91 at 8192,
against 1.63/1.60/1.66/1.16 for the Phase 0 tree. The 8192 cell now measures
below the recorded strix wall; that comparison remains directional because the
reference was not rerun.

Attribution at 512 rows (`YUUKA_QWEN4_FAST_NUMERICS=1`,
`YUUKA_QWEN4_PROFILE_ROWS=512`), event-instrumented; the wall is the timed
replay and the totals are not additive with it. The values are one repetition;
the replay wall repeated at 301.7 ms and the dense class at 99.1 ms on a second
run, so the differences below are read against that spread:

| Class | Phase 1 ms | Phase 2 ms |
| --- | ---: | ---: |
| Dense GEMM | 109.0 | 97.7 |
| Expert gate/up (F16 + remaining int8) | 61.4 | 60.9 |
| Expert down (F16 + remaining int8) | 46.7 | 46.1 |
| Hyper-connection | 32.3 | 31.6 |
| Gated delta-net recurrence | 22.4 | 21.7 |
| Activation quantize | 9.5 | 9.0 |
| MoE reduce | 7.9 | 8.0 |
| QSA | 7.1 | 6.9 |
| Wall | 311-314 replay | 299.8 replay, 291.8 compare |

Per-projection dense cells at 512 rows (ms, event-instrumented over the layer
count in the first column):

| Projection | Phase 1 | Phase 2 | Selected route |
| --- | ---: | ---: | --- |
| attn_qkv 2048->8192 (30) | 20.62 | 20.47 | int8 MMQ |
| attn_q 2048->8192 (10) | 6.93 | 6.88 | int8 MMQ |
| attn_gate 2048->4096 (30) | 10.91 | 10.87 | int8 MMQ |
| attn k/v 2048->512 (20) | 1.35 | 1.33 | int8 MMQ |
| SSM output 4096->2048 (30) | 10.78 | 9.72 | F16 wide |
| attention output 4096->2048 (10) | 3.54 | 3.31 | F16 wide |
| HC up 256->8192 (79) | 11.73 | 11.33 | F16 wide |
| indexer query BF16 2048->512 (10) | 6.16 | 5.01 | F16 wide |
| PLE key/value BF16 (2) | 3.24 | 3.05 | F16 wide |
| shared expert Q8_0 (117) | 7.64 | 7.85 | int8 MMQ |
| beta/alpha 2048->32 (60) | 7.96 | 3.01 | paired Q8_0 |
| HC down 8192->256 (79) | 10.55 | 10.61 | 32-token int8 |
| router F32 2048->256 (39) | 6.52 | 6.72 | FP32 tile |

The synthetic Q8_0 screening behind the shape table measured the F16 route at
23.1-27.1 TFLOP/s against 21.5-25.3 for the int8 direct tile: it wins on the
4096 -> 2048 cells and the 256 -> 8192 cell, ties on 512 -> 2048, and loses on
the 2048 -> 4096/8192 cells at 512 rows and on 512-wide outputs. The beta/alpha
pair uses the existing paired Q8_0 kernel (one 128-row wave tile per output
group) and is selected at 128 rows or more when both recurrent weights are
Q8_0. The 128-row dense class falls from 53.9 to 44.9 ms: the pair drops
beta/alpha from about 7.1 to 1.4 ms, the 2048 -> 4096/8192 cells at that row
count take the F16 route, and the activation quantize pass falls from 2.5 to
1.9 ms. The 128-row dense 54.5 -> 35 ms sub-gate is therefore still unmet, but
the production 128-token wall is below its 160 ms gate.

Accuracy: the fast-route gate records top-10 10/10 and identical 64-token
greedy continuations on every 128-row and 512-row cell, with 0.0000%
teacher-forced PPL drift at 73 tokens. The cosine cells are 0.9886-0.9974 at
128 rows and 0.9870-0.9956 at 512 rows, so the 0.999 criterion remains unmet
and the test exits nonzero on it, exactly as recorded for Phase 1. The Phase 2
routes are equal to or better than the Phase 1 range at 128 rows and within
noise at 512 rows; the remaining error is still in the dense,
hyper-connection, and recurrent stages.

Verification: `hip_gemm_f16_correctness` covers Q8_0 at K=64/128/256/2048 and
N=128/256/512 with 128/129/512 rows, BF16 and F16 at K=256/2048, a partial row
tile, and a deterministic rerun; the relative RMS against the F16-operand host
reference is 2e-7 to 6e-6. `TestGemmF16WideRoute` exercises the Go plan path and
its rejections, and `TestQwen4DenseF16ShapeEligible` pins the shape table.
Native CTest is 25/25.

### Phase 3 Q8_0 hyper-connection fusion (2026-12-07)

The Qwen4 checkpoint stores the hyper-connection tensors as Q8_0, so the BF16
`usePrefillHCFusion` route never selected and each sublayer ran the split norm,
injection, down, scale-SiLU, up, and read-mix. Two gfx1151 prefill kernels now
fuse that chain, `HC_NORM_QUANT_Q8` and `HC_UP_READ_MIX_Q8` (ABI 25), selected
for the fast prefill at 128 rows or more when the down and injection are Q8_0
and the up is Q8_0 or Q6_K. `Options.DisablePrefillHCQ8`,
`-disable-hc-q8`, and `YUUKA_QWEN4_DISABLE_HC_Q8=1` keep the split route for A/B.

The down fusion reproduces the split norm's FP32 RMS reduction per stream and
the standalone Q8_1 quantize's 32-value block arithmetic exactly, so the int8
down digits and block scales are bit-equal to the split path; it also writes the
injection gates and the per-stream scales and never materializes the FP32
normalized matrix. The up fusion runs the Q8_0/Q6_K up projection and the
read-mix in one wide WMMA tile that owns 32 hidden channels for all four streams
of 128 tokens; the streams of a channel occupy adjacent columns of one 16-wide
fragment, so two half-wave shuffles reduce them and one decoded weight tile
serves the row block. This replaces the older `HC_UP_MIX_Q8` prototype, which
measured 66.8 ms because it kept four accumulator sets.

Attribution at 512 rows, fast route, `YUUKA_QWEN4_HC_DETAIL=1`:

| Operator | Phase 2 split | Phase 3 fused |
| --- | ---: | ---: |
| HC norm + quantize + injection | 7.92 norm + ~2 quantize | 5.61 `hc_norm_quant_q8` |
| HC down (int8 MMQ) | 10.68 | 10.68 |
| HC up + read-mix | 11.49 up + 15.35 read-mix | 17.15 `hc_up_read_mix_q8` |
| HC write-combine | 7.62 | 7.61 |
| HC scale-SiLU | 0.52 | 0.49 |
| HC elementwise total (`hc` class) | 32.45 | 14.43 |
| HC path (elementwise + up + down) | 53.6 | 42.3 |

The elementwise gate (32.7 -> <= 25) is met at 14.4 ms. The HC path gate
(55 -> <= 40) is ~2.3 ms short; the remaining cost is the int8 down (10.68), the
write-combine (7.61), and the up/mix's reconstruction and sigmoid epilogue
(17.15 against 11.49 + 15.35 split). The event-sum device total falls from
294.3 to 282.2 ms and the timed wall from 299.2 to 287.4 ms on the replay
harness.

Matched wall, `yuuka-compare` with chunk 512, 3 warmups and 5 repetitions,
interleaved on/off/off/on/on/off on one process (medians; the second `off` run
in each pair drifted upward with thermal state, so the two closest arms are
quoted):

| Prompt | Split HC (`-disable-hc-q8`) | Fused HC | Change |
| ---: | ---: | ---: | ---: |
| 512 | 291.0-291.4 | 275.4-277.2 | ~15 ms |
| 2048 | 113.5-114.4 | 107.8-110.9 | ~6 ms |
| 8192 | 4671-4734 | 4506-4606 | ~150 ms |

Accuracy: the fast-route gate keeps top-10 10/10, identical 64-token greedy
continuations, and 0.0000% teacher-forced PPL drift at 73 tokens; the cosine
cells are 0.9897-0.9964, so the 0.999 criterion remains unmet exactly as
recorded for Phases 1 and 2. `TestRealQwen4ExpGPUPrefill` keeps the same greedy
tokens at every chunk from 1 to 1024 with a 3.3e-6 final-layer crop delta.
Verification: native `hip_hc_correctness` checks that the fused norm/quantize
digits and block scales are bit-equal to the split norm plus quantize at 64,
128, 512, and 73 rows and that the fused up/read-mix matches the split WMMA
projection plus read-mix at 128, 130, 512, and 128 rows of the 2560-wide
checkpoint; Go, `-tags hip`, and `-race` suites pass; CTest is 25/25.

Deferred: the write-combine plus norm fusion measured slower in the earlier
BF16 experiment and stays split; the up/mix epilogue still reads the residual
with a stream-strided pattern, and the int8 down keeps its 32-token tile. These
are recorded rather than relaxed, and the HC path gate remains unmet.

### Phase 4 GDN and quantization (2026-12-07)

The phase targets a gated delta-net class of 15 ms or less and an activation
quantization class of 6 ms or less at 512 rows, and a 260 ms wall. This pass
measured the class split, swept the recurrence shape, and tried every
round-trip removal the phase lists. No kernel change met the acceptance bar, so
the tree is unchanged by this phase and both the GDN and the wall targets are
recorded as unmet.

Fresh same-tree baseline, `yuuka-compare` with chunk 512, 3 warmups and 5
repetitions:

| Prompt | Earlier recorded | Phase 4 baseline | Gate |
| ---: | ---: | ---: | ---: |
| 128 | 129.4 compare | 126.6 (126.0-127.6) | 160 |
| 512 | 275.4-277.2 compare | 276.7 (276.3-284.4) | 260 |
| 2048 | 107.8-110.9 compare | 1067.4 (1052.1-1084.9) | 1050 |

Gated delta-net decomposition at 512 rows. A temporary HIP-event pair around
each kernel of `launch_recurrent_chunk_f32` (gfx1151, prepared path, 30 layers,
one 512-row chunk) splits the 22.2 ms event class as follows; the standalone op
times 0.744 ms per layer and the per-kernel sum is 0.762, so the sub-rows carry
the expected launch gaps:

| Stage | Per layer ms | 30 layers ms |
| --- | ---: | ---: |
| Four-tap convolution + sigmoid, 8,192 channels | 0.147 | 4.4 |
| Convolution carry state | 0.005 | 0.2 |
| q/k L2 normalization + decay/write gates | 0.077 | 2.3 |
| Recurrence, 4 lanes with the state in registers | 0.449 | 13.5 |
| Gated RMSNorm + sigmoid gate | 0.084 | 2.5 |
| Op total (event class) | 0.744 | 22.2 |

The recurrence carries 61% of the class. It moves 1.6 GFLOP per layer (three
state-sized products per row) in 0.449 ms, which is 3.6 TFLOP/s; the 512-row
fold is serial in the row dimension and holds the state of a column in registers.
The convolution streams its 33.6 MB at 229 GB/s effective and the gated RMSNorm
its 25.2 MB at 300 GB/s, so both are at the rate this device sustains for
kernels this small.

Activation quantization at the same chunk:

| Class | 512 rows ms | 128 rows ms |
| --- | ---: | ---: |
| `quant_q8_1` | 1.44 | 0.92 |
| `silu_mul_quant_q8_1` | 0.42 | 0.25 |
| Total | 1.86 | 1.17 |

That is already inside the 6 ms gate and is 5-7x below the Phase 0 number the
target was written against. The wide F16 dense route (Phase 2) and the Q8_0
hyper-connection pair (Phase 3) are what removed the passes: the F16 route
quantizes nothing, and `HC_NORM_QUANT_Q8` folds the normalized-row Q8_1 into the
norm kernel. Consequently the remaining producer fusions are not worth a new
ABI: the shared-expert SwiGLU plus Q8_1 form was implemented and measured, and it
moves 0.22 ms from `quant_q8_1` into `silu_mul_quant_q8_1` while adding 0.33 ms
to it at the 512-wide shared expert, for a net wall of 282.49 -> 282.39 ms,
inside one run's spread. It was reverted rather than kept as unmeasured churn.

Rejected and neutral variants. Each row is the standalone op at 512 rows, median
of the last ten of twelve repetitions on one process, so a 0.01 ms row is inside
the spread:

| Variant | ms/layer |
| --- | ---: |
| Current prepared path | 0.746-0.753 |
| Four partial folds per reference and a hoisted value row | 0.778 |
| Two / eight / sixteen row parts per column | 0.878 / 0.750 / 1.013 |
| One row part (whole column in registers, no shuffles) | 5.80 |
| `float4` q/k row loads | 0.771 |
| Two state columns per thread | 0.811 |
| `__launch_bounds__(128, 8)` | 0.749 |
| `float4` convolution, four channels per thread | 0.754 |
| Fused conv + L2-normalize kernel for q/k replacing the preparation pass | 1.032 |
| Same, with 16-row blocks and the convolution narrowed to q/k | 0.945 |
| Convolution narrowed to q/k + value convolution in the recurrence | 0.758 |
| Convolution narrowed to q/k + value convolution shared through LDS | 0.748 |

The two conv/normalize fusions are the only structural ones. Both keep the
convolution arithmetic and the reduction order, and both lose about 0.2 ms per
layer in the recurrence that follows: with the preparation pass replaced, the
512-row fold reads its 8.4 MB of q/k from a colder cache than the pass it
replaced left behind. A timing-only probe in which the recurrence reads the raw
value row and no convolution writes that segment measures 0.653 ms per layer,
which is the ceiling those fusions could reach; the value convolution costs the
same 0.1 ms again when it is moved into the serial row loop, and sharing its
result through LDS with one barrier per row brings the total back to 0.748. The
convolution scratch round trip is therefore not recoverable inside this
decomposition.

Deferred rather than dropped:

- **Z/gate projection on a side stream.** `attn_gate` (2,048 -> 4,096) costs
  10.9 ms at 512 rows, and the convolution plus recurrence window is about
  0.65 ms per layer, so a real overlap is worth up to ~7 ms. It needs a
  plan-level second stream and a fork/join around the norm, because the norm
  consumes the gated projection inside the recurrent op; the plan list, the
  executor, the C ABI and HIP Graph capture rules all have to grow that concept
  first. Recorded as the next step rather than approximated.
- **Convolution inside the SSM input projection.** The four-tap window is
  row-local and the int8 tile's epilogue owns a token tile per CTA, so the
  convolution cannot be fused into the projection without a cross-CTA barrier.
- **Alpha/beta inside the GDN launch.** The paired Q8_0 projection already runs
  both rank-32 rows from one activation tile (3.01 ms at 512). Moving it into
  the recurrent op would relabel dense time as gated-delta-net time without
  removing work, so the GDN gate is read on the current class boundary.
- **Chunkwise WY recurrence.** The implemented form measures 3.06 ms per layer
  at 512 rows against 0.744, so it is not selected; its state passes are not
  fewer, only batched, and the triangular preparation dominates.

### Phase 5 chunk policy and long-context QSA (2026-12-07)

The fast prefill row cap rises from 512 to 2048. The gate was the chunk wall:
the 1024-row chunk had to stay below twice the 512-row wall and the 2048-row
chunk below four times it, with the hyper-connection and gated delta-net classes
scaling. The cap was raised only after those cells were measured on the final
kernels.

`yuuka-compare`, chunk 2048 for the 2048- and 4096-token prompts, three warmups
and five repetitions, one process on the GPU, median of the five samples; the
2048 cell was repeated three times:

| Prompt | Phase 4 | Phase 5 | Gate | Result |
| ---: | ---: | ---: | ---: | --- |
| 128 | 129.4 compare | 127.8 compare | - | unchanged |
| 512 | 276.3-284.4 compare | 277.3 compare | - | unchanged |
| 1055 | 679.4 (cap 1024) | 533.4 (one chunk) | - | improved |
| 2048 | 1067.4 (1052.1-1084.9) | 1002.1-1023.6; 1002.7 median | 950 | 53 ms short |
| 4096 | not recorded | 2057.7 | - | - |
| 8192 | 4506-4606 (Phase 3) / 4374 replay | 4229.5 (4185.6-4247.2) | 5200 | met |

The 1055 cell previously ran one 1024-row chunk plus a 31-row tier-1 tail; the
one 1055-row chunk now uses the fast route and the router tile's partial block,
so that tail no longer falls back to the row-blocked GEMV. The 512 and 8192
cells keep the same token stream and top-1 tokens as the previous routes.

One-chunk attribution at the 2048-row cell (`YUUKA_QWEN4_FAST_NUMERICS=1`,
`YUUKA_QWEN4_PROFILE_ROWS=2048`, event-instrumented; the wall is the timed
replay):

| Class | 1024 rows | 2048 rows |
| --- | ---: | ---: |
| Dense GEMM + router | 162.0 | 333.9 |
| Expert gate/up (F16 + int8) | 77.2 + 18.0 | 126.4 + 32.6 |
| Expert down (F16 + int8) | 50.9 + 21.0 | 82.0 + 40.2 |
| Hyper-connection (norm/quant, down, up/mix, write) | 64.5 + 34.6 | 123.9 + 65.1 |
| Gated delta-net | 48.1 | 107.8 |
| QSA attention and select | 17.2 + 1.7 | 51.1 + 0.6 |
| MoE reduce | 15.8 | 32.8 |
| Profile wall | 508.6 | 996.3 |

The 1024 wall is 1.78x the 512 wall (286.0) and the 2048 profile wall is 3.48x,
so both chunk gates pass. The phase needed two fixes before the cap could move:

- **Router partial blocks.** `gemm_f32_router_tile_kernel` now serves every fast
  submission of at least 64 rows, with the final partial 64-row block padded
  with zeros, instead of keeping the row-blocked GEMV for chunks that are not a
  multiple of 64. The tile keeps the scalar kernel's ascending-K FP32
  accumulator and is byte-equal on the same rows (the native test covers 512,
  1024, 2048, 65, 1000, 1055, and 2047 rows). The 1024-row router bin falls
  from 146.0 to 14.2 ms, which was the largest single cell blocking the raise.
- **Hyper-connection producer/consumer blocks.** Above 512 rows the fused Q8_0
  mix submits the pending residual update and the norm/quant, down, and
  up/read-mix that consume it as adjacent 512-row blocks. The residual block
  stays in the shared cache between producer and consumer. At 2048 rows the
  norm/quant bin falls from 53.7 to 22.5 ms and the replay wall from 1059 to
  996 ms at bit-identical arithmetic. Tiling only the consumer without the
  producer measured 40.4 ms at 1024 rows and 69.3 ms at 2048 (against 11.7 and
  22.5), because the producer's whole-chunk stream leaves the consumer's block
  cold; that variant was reverted.

Long-context QSA. `BenchmarkRealQwen4QSAUnion` now reports both the two-row and
four-row selection unions: at the 8192-token prefix the two-row union is 0.643
of the combined selections and the four-row union is 0.432 (0.438 and 0.219 at
2048). A packed two-row sparse tile was implemented with the union scanned on
device and keys masked after the QK product. It reduced the key tiles by about
36 percent, but measured 39.7 ms per chunk with one block per KV head and
41.4 ms with one block per pair looping the KV heads, against 33.6-36.2 ms for
the single-row tile at the same prefix; the larger accumulator/shared-memory
footprint and the serial KV-head loop outweighed the reduction. The pair was
reverted. The single-row sparse 8:1 tile stays, so the QSA share is not reduced:
at the 7680 prefix it is 36.2 ms attention plus 3.0 ms select out of a 308 ms
chunk.

The 2048-row target is 53 ms short. The remaining levers are the deferred Phase
2 F16 MoE down output/reduce and a dense 8-head QSA tile; neither is implemented
here. The 8192 target is met by the larger chunk alone: 4229.5 against 5200.

The fast numerics gate at the raised cap keeps 10/10 top-10 and identical
64-token greedy continuations at every cell and 0.0000% teacher-forced PPL
drift. The cosine cells are 0.9888-0.9965, so the 0.999 criterion remains
unmet and the test exits nonzero on it, as recorded since Phase 1.

### Phase 6 release record (2026-12-07)

This is the release record for the Qwen4 prefill optimization plan. Phases 1-5
changed kernels and planner selection; Phase 6 is documentation and
verification, so the measured implementation tree is
`c93c7693d37dfd5da28b7a771143640b262e54e7` and the documentation change follows
it. No opcode was added after ABI 25: the chunk-policy, router partial-block,
and hyper-connection block-scheduling changes are plan-level selections over
existing opcodes. The ABI therefore stays at 25, and the C ABI smoke test
continues to pin it; a forced bump would reject compatible libraries without a
contract change. The Q6_K-to-Q8_0 load-time conversion also stays unimplemented
for the reason recorded in Phase 1: direct Q6_K F16 decode is inside its gate,
and the original weights serve both prefill and decode.

Final acceptance against the plan targets. `yuuka-compare`, F16 KV, greedy,
three warmups and five repetitions, median of five samples, one process on the
GPU; chunk 512 for the 128/512 cells and chunk 2048 for the 2048/4096/8192
cells:

| Prompt | Phase 0 ms | Final ms | Final tok/s | Plan target ms | Result |
| ---: | ---: | ---: | ---: | ---: | --- |
| 128 | 233.0 | 127.3 | 1005.2 | 150 | met |
| 512 | 380.2 | 276.1 | 1854.4 | 255 | 21 ms short |
| 2048 | 1484.5 | 1002.4 | 2043.2 | 950 | 52 ms short |
| 4096 | not recorded | 2066.7 | 1981.9 | - | - |
| 8192 | 6165.4 | 4211.9 | 1945.0 | 5200 | met |

The 2048-token prompt at the default chunk 512 measures 1087.7 ms (1883.0
tok/s). The repeat pass after the reference run measured 281.3 ms at 512 and
1011.1 ms at 2048, within 2% and 1% of the quoted cells. The top-1 tokens are
5388 at 128, 13477 at 512, 5388 at 2048, 279 at 4096, and 13477 at 8192.

The fresh matched table in
[Matched comparison with llama.cpp](#matched-comparison-with-llamacpp) is the
same tree and protocol: yuuka is 1.09x faster at 128 tokens, 1.40x at 512, and
1.51x-1.55x from 2048 through 8192. The reference cells are 0-2% from the
2026-12-06 run, so the fresh comparison is used without reusing the old yuuka
cells. The post-release dense re-screen below lowers the 2048-8192 cells to
986.7, 2033.7, and 4150.0 ms; this table remains the release-tree record.

Final attribution at 512 rows (`YUUKA_QWEN4_FAST_NUMERICS=1`,
`YUUKA_QWEN4_PROFILE_ROWS=512`), event-instrumented; the wall is the timed
replay and the totals are not additive with it:

| Class | ms | Share |
| --- | ---: | ---: |
| Dense GEMM | 94.22 | 32.4% |
| Expert gate/up (F16 + remaining int8) | 64.44 (52.78 + 11.65) | 22.2% |
| Expert down (F16 + remaining int8) | 48.01 (35.84 + 12.17) | 16.5% |
| Hyper-connection path (elementwise + down + up/mix) | 43.24 | 14.9% |
| Gated delta-net recurrence | 22.70 | 7.8% |
| MoE reduce | 8.05 | 2.8% |
| QSA attention, indexer, and select | 7.14 | 2.5% |
| Activation quantize | 1.52 | 0.5% |
| Wall | 295.1 | - |

The routed-expert total is 112.4 ms against the 120 ms Phase 1 gate. The
per-dtype split at 512 rows from `YUUKA_QWEN4_MOE_DIAG=1`:

| Matrix | Layers | Route | ms/layer | Total ms |
| --- | ---: | --- | ---: | ---: |
| IQ4_XS gate/up | 8 | int8 WMMA | 1.512 | 12.10 |
| Q4_K gate/up | 24 | F16 WMMA | 1.639 | 39.34 |
| Q5_K gate/up | 7 | F16 WMMA | 1.921 | 13.45 |
| Q5_K down | 32 | F16 WMMA | 1.239 | 39.66 |
| Q6_K down | 7 | F16 WMMA | 1.193 | 8.35 |

The Q4_K gate/up cell (1.64 ms) still misses its 1.2 ms sub-gate while the
aggregate expert gate is met; the Phase 1 record explains the measured cause and
the deferred repack. The Phase 6 per-layer cells are about 4% above the Phase 1
record (1.57 ms Q4_K), consistent with the run-to-run and thermal spread; the
aggregate expert total stays below its gate. The hyper-connection elementwise
total is 14.5 ms, inside the Phase 3 25 ms gate, and the full HC path is 43.2 ms
against the 40 ms gate, also as recorded.

Release verification uses the commands and observed results in the
[Correctness gates](#correctness-gates) table. CTest passed 25/25 in 69.5 s; the
Go suites passed with and without `-tags hip`, including `-race`; the real decode
gate returned 16/16 CPU-oracle greedy tokens with bitwise graph replay; the real
prefill gate returned identical greedy tokens across its chunks; and the
fast-numerics gate kept its top-10, greedy, and PPL criteria. The final cosine
cells are 0.9896-0.9973 at 128 rows and 0.9931-0.9956 at 512 rows; the
73-token cell is 1.000000 because it is below the fast row floor. Every cell has
top-10 10/10 and identical greedy continuations, and the teacher-forced PPL
drift is 0.0000%. The 0.999 cosine criterion still fails, so the gate exits
nonzero exactly as recorded since Phase 1.

### Post-release 2048 dense re-screen (2026-12-07)

The Phase 2 wide-F16 shape table was screened at 512 rows. The Phase 5 row cap
raised the common submission to 2048, so the 4096 -> 2048 output projections
were re-screened at 1024 and 2048 rows. The direct int8 tile wins there: at
2048 rows `ssm_out` falls from 62.6 to 41.0 ms and `attn_output` from 17.0 to
11.9 ms, while the F16 route's skipped Q8_1 pass adds 8.9 ms back. The net
profile wall is 1005.7 -> 1000.4 ms and the compare wall is 1002.4 -> 986.7 ms.
The 512-row cells keep the F16 route and are unchanged.

| Cell at 2048 rows | F16 wide | int8 direct |
| --- | ---: | ---: |
| `ssm_out` 4096 -> 2048 | 62.6 | 41.0 |
| `attn_output` 4096 -> 2048 | 17.0 | 11.9 |
| Q8_1 quantization at the same chunk | skipped | 8.9 |

`yuuka-compare`, chunk 2048, 3 warmups and 5 repetitions, median:

| Prompt | Before | After | Change |
| ---: | ---: | ---: | --- |
| 1055 | 533.4 | 537.7 | +4.3 (within spread) |
| 2048 | 1002.4 | 986.7 | -15.7 |
| 4096 | 2066.7 | 2033.7 | -33.0 |
| 8192 | 4211.9 | 4150.0 | -61.9 |

The 512 and 128 cells are unchanged; their selected routes do not change. The
1055 cell moved by 0.8%, inside the run-to-run spread. The 4096 cell uses a
rerun because the first post-change run had a thermal tail.

Accuracy: the fast-numerics gate with the new shape table records 0.9892-0.9967
at 128 rows and 0.9912-0.9963 at 512 rows, top-10 10/10, identical greedy
continuations, and 0.0000% PPL drift; the 0.999 criterion remains unmet.

Rejected: a 64x128 F32 router tile for submissions of 1024 rows or more. It was
byte-equal to the scalar router but measured 77.1 ms against 25.2 ms for the 39
router cells at 2048 rows (profile wall 1000.4 -> 1033.9), so the 64x64 tile
stays. Also rejected: forcing the 8:1 sparse QSA tile over the full 2048-key
dense window. It measured 66.7 ms against 51.7 ms for the dense WMMA path
(profile wall 1009.7 vs 1000.4); the dense route stays, and a dedicated dense
8-head tile remains the lever. A BF16 routed-expert down output for the fused
reduce was also rejected: it saved about 4 ms in the down kernel at 2048 rows
but left the reduce class unchanged, and the interleaved 2048 wall was
980.8/982.4 vs 981.2 ms while the 512 arm stayed inside the spread. The FP32
output stays. A shared F16 activation cast for the wide dense route was also
measured and not kept: it saved about 1.1 ms in the existing F16 dense cells at
512 rows, but the added cast ops offset it and the profile wall moved 286.8 ->
285.4 ms, inside the run spread. Forcing the F16 route for the
2048 -> 4096/8192 cells with the shared cast also stayed within noise, so the
new GEMM path and its ABI 26 surface were reverted. A GDN side stream was also
implemented and measured: the gate projection ran on a plan-owned second stream
while qkv, beta/alpha, and the raw recurrence ran on the caller stream, with a
split batched gated RMSNorm after the join. Top-1 was identical, but the
five-run 512 median of medians was 279.0 vs 279.2 ms and the 2048 cells were
985-989 vs 982-988 ms. The gate did not reduce the wall because the main stream
is compute-bound; the multi-stream plan, the ABI 26 side markers, and the split
norm were reverted.

#### Dense prefill attention staging (2026-12-07)

The plan's remaining dense-QSA lever was a dedicated 8-head tile. The dense
paged WMMA kernel serves four query heads per workgroup and 16 query rows, so an
8:1 QSA group uses two workgroups per row tile and stages the same K/V twice.
An 8-head by 16-row tile cannot fit: the resident transposed Q tile alone is
8 x 16 x 256 x 2 = 64 KiB against the 64 KiB per-workgroup LDS limit, and K, V,
and the probability tile need another 20 KiB. An 8-head by 8-row tile fits but
covers 64 query-head pairs, exactly the current tile's coverage, so the staged
bytes per pair do not change. At the 2048-row chunk the dense QSA attention
costs 51.7 ms, of which about 1.0 ms is WMMA, 1.6 ms is operand reads from LDS,
0.75 ms is K/V staging, and 0.15 ms is softmax; the staging loop was the
reachable lever.

`stage_kv_tile` now assigns a fixed run of threads to one key and resolves that
key's paged row once instead of running the block-table division per staged
vector. The staged values, LDS layout, and causal zero fill are unchanged, and
the isolated F16 output is bit-identical to the previous form. The isolated
kernel is unchanged at either end of the range (2048 rows at prefix 0: 4.14 ms
both; at a 6144-token prefix: 22.5 ms both), but the model-context class falls
from 51.87/51.60 to 44.37/43.93 ms at the 2048-row chunk, where each QSA layer
reads the pool after the projection kernels. With a 2048-token prefix the class
is unchanged (128.6/135.3 before, 128.6/129.0 after).

`yuuka-compare`, F16 KV, chunk 2048, 3 warmups and 5 repetitions, two
alternating sessions with three arms each:

| Arm | 2048-row medians (ms) |
| --- | --- |
| Before | 992.4, 990.1, 992.4, 980.3, 986.8, 991.4 |
| After | 981.1, 981.1, 982.4, 976.1, 972.5, 976.2 |

The pooled medians are 990.8 and 978.7 ms, so the 2048 cell moves 986.7 to about
979 ms and stays about 29 ms above the 950 ms gate. The 128, 512, 4096, and
8192 cells were re-measured and their alternating arms overlapped the machine's
run spread; only prefix-0 chunks take the measured class gain, so the longer
cells do not have a resolved delta. Top-1 was identical at every cell.

Rejected while measuring: 16-byte staging loads (4.63 vs 4.44 ms in the
isolated kernel), resolving the tile rows in shared memory behind a barrier
(4.61), splitting the QK product over two accumulators (4.78), dropping the
end-of-tile barrier (4.42, unchanged), and 32-key tiles that reuse one Q
fragment across two key panels (256 VGPRs plus 276 bytes of scratch, 9.43 ms).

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

The aggregate hyper-connection row hides the per-operator split. At 512 rows on
the current fast route, `YUUKA_QWEN4_HC_DETAIL=1` reports `hc_read_mix` 15.5,
`hc_write_combine` 8.5, `hc_norm` 7.7, `hc_scale_silu` 0.5, `hc_down` 10.4, and
`hc_up` 11.7 ms. The elementwise bins are close to the measured device memory
rate; they are traffic bound, not instruction bound.

The routed-expert diagnostic (`YUUKA_QWEN4_MOE_DIAG=1`) splits the same cell by
expert dtype and layer: gate/up Q4_K 69.7 ms over 24 layers (2.91 ms/layer),
Q5_K 29.4 ms over 7 layers (4.20 ms/layer), and IQ4_XS 11.3 ms over 8 layers
(1.42 ms/layer); down is Q5_K 53.7 ms over 32 layers (1.68 ms/layer) and Q6_K
13.5 ms over 7 layers (1.93 ms/layer). Active experts range from 58 to 139 of
256 and the largest assignment bucket from 236 to 511. Q4_K gate/up is the
largest single expert cost.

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
  submissions cover up to 2048 rows. Shorter chunks and every plan under
  `--prefill-exact` keep the tier-1 arithmetic. The fast route uses the wide
  F16 WMMA dense GEMM for the measured Q8_0/BF16 projection classes (the
  256-channel by 128-token tile with a cached F16 activation;
  `Options.DisablePrefillDenseF16` keeps the previous dense routes for A/B and
  `Options.PrefillDenseTile`/`PrefillDenseThreads` select the reference and A/B
  tiles), the paired Q8_0 beta/alpha projection, int8 MMQ for the remaining
  Q8_0 dense
  weights, the F16 WMMA route for Q4_K/Q5_K/Q6_K/Q8_0 routed experts
  (`Options.DisableMoEPrefillF16` keeps int8 for A/B), int8 MMQ for IQ4_XS
  experts, the tiled FP32 router for every 64-row-and-larger submission
  including a partial final block, the BF16 hyper-connection up/read-mix fusion
  for BF16 checkpoints, the Q8_0 norm/inject/Q8_1 fusion and Q8_0/Q6_K
  up/read-mix fusion for the Q8_0 checkpoint (`Options.DisablePrefillHCQ8`
  keeps the split route for A/B), the adjacent update/mix hyper-connection
  blocks above 512 rows, and the 8:1 sparse WMMA QSA kernel beyond the
  selection budget.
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
  and sixteen split-key partials. Prefill uses the single-row sparse WMMA
  kernel for the 8:1 head group once the selection truncates; the packed
  two-row tile was measured slower and is not selected.
- **Hyper-connection inject** is fused into the norm on the fast prefill route
  only; decode keeps the standalone projection.
- **Direct Q8_0 token tile** stays at 64 except the measured `8192 → 256` HC
  down cell, which uses 32; the four-tap GDN convolution uses the two-row tile
  for every 256-aligned conv width on the prepared 128-state path.

## Decisions and rejected routes

- **Fast prefill default with an unmet 0.999 cosine gate.** The fast route is
  the production default because it is several times faster than tier 1 at 512
  rows; its own numeric gate records 0.986-0.996 cosine with a common top-10,
  identical 64-token greedy continuations, and 0.0000% teacher-forced PPL
  drift. The 0.999 criterion is recorded as unmet rather than relaxed.
- **32-token direct tile for the Q8_0 HC down.** Selected. At 512 rows the
  `8192 → 256` cell runs 15.66 → 10.50 ms over 79 operations; the interleaved
  wall is 381.4 → 372.4 ms over six AB/BA pairs. Other narrow cells measured
  slower with 32 and keep 64.
- **Four-tap GDN row-pair convolution for every aligned width.** Selected. The
  qwen4 `8192`-channel cell drops `recurrent_chunk` from 25.43 to 22.13 ms; the
  interleaved wall is 379.3 → 370.7 ms over three pairs. The kernel keeps the
  FP32 tap order and is bitwise equal to the scalar convolution.
- **Fused qwen4exp hyper-connection write and norm.** Rejected. The fused
  `hc_write_norm` measured 22.1 ms against `hc_write_combine` 8.5 plus
  `hc_norm` 7.7 ms on the same 512-row cell, with or without the fused
  four-channel injection. The separate kernels keep their latency hiding, so
  the plan retains both operators.
- **Fused Q8_0 hyper-connection up projection and mix, four-accumulator form.**
  Rejected, then superseded. The first `HC_UP_MIX_Q8` kernel computed 64 hidden
  channels x 64 tokens x four streams per block and kept four accumulator sets
  in registers. It was bitwise equal to the split path on native product tests
  but measured 66.8 ms at 512 rows against `hc_up` 11.7 plus `hc_read_mix`
  15.5 ms, because holding four stream gates in one block multiplied the
  accumulator and cost occupancy. The shipped Phase 3 `HC_UP_READ_MIX_Q8` uses
  one accumulator set: 32 hidden channels for all four streams of 128 tokens per
  wide WMMA tile, with the four stream columns of a channel adjacent inside one
  fragment and a two-shuffle reduction. It measures 17.15 ms at 512 rows and is
  the current default.
- **J=64 large bucket for gate/up.** Neutral. `YUUKA_MOE_DESC_LARGE_J64=2`
  moves the non-fused gate/up large bucket from J=32 to J=64; Q4_K gate/up
  measured 69.76 vs 69.73 ms and the expert total did not move. The descriptor
  schedule keeps J=32 for gate/up and J=64 for down.
- **Predecoded Q4_K packed expert gate/up.** Not promoted. A bench-only
  prototype repacked each 128-channel x 128-value Q4_K tile into the exact LDS
  byte layout (16 KiB digits plus 4 KiB scale/min planes) and ran the existing
  int8 WMMA grouped gate/up with a byte-copy staging path. On a synthetic
  24-active-expert 512-row cell it measured 1.83 ms against 1.66 ms for the
  GGUF decode path, and the packed output did not reproduce the GGUF output
  bitwise. The buffer would be 640 MiB per layer of gate/up, 15.4 GiB over the
  24 Q4_K layers. The 2.2x bytes and the open layout mismatch make this a no-go
  without a dedicated correctness and schedule study; the GGUF descriptor route
  stays.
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
- **Prefill expert schedule: descriptor and legacy flat are neutral.** On the
  qwen4 shape at 512 rows both measured 400.4 ms wall and 188 ms in the two
  expert kernels, so the compact work-tile descriptors are not the cause of the
  strix gap.
- **Fused J=64 gate/up with split token groups.** Rejected: at J=64 the gate/up
  still measured slower than J=32 (1.81 vs 1.61 ms per layer at 512 rows), while
  only the Q5_K down gained; the fused gate/up stays on J=32.
- **Expert tile and K-step sweep.** The 256-expert, top-8 IQ4_XS/Q5_K sweep puts
  J=32 fused at 4.20 ms per layer at 512 rows, ahead of J=16 (4.67) and J=64
  (5.19), and the legacy K=64 and descriptor K=128 schedules time the same on
  the real model. The remaining gap is the expert weight decode, not the
  schedule.
- **Naive BF16 expert gate/up without a weight repack.** Rejected: the BF16
  decode+WMMA prototype measured 43% slower on Q4_K, 7% slower on Q5_K, and
  22% slower on IQ4_XS than the int8 route at the real 4096-assignment scale.
  The in-place G2 repack is the enabling change, not BF16 alone.
- **Q4_K G2 repack and vectorized decode.** The in-place G2 repack round-trips
  exactly (20000 sampled values, max_abs 0), and the vectorized BF16 decode at
  a 64x32 tile closes the naive deficit to parity with int8 (3.74 vs 3.74 ms
  at 4096 assignments). On the real layer-8 Q4_K weights and real skewed
  routing at 512 rows the int8 gate/up is 2.93 ms and the G2 BF16 route is
  2.79 ms (64x32) and 2.78 ms (128x64), a 5% gain at cosine 0.99998. The
  remaining gap to strix's 0.92 ms per Q4_K layer is its large-tile schedule,
  not the decode layout.
- **G2 PMC comparison (layer 8, 512 rows).** strix's
  `mmb_g2_glu_kernel<2048,4,8>` executes 10,272 waves and 39.8M VALU per Q4_K
  layer at 184 VGPR and 18 KiB LDS. yuuka's G2 128x64 runs 8,192 waves and
  117M VALU at 176 VGPR and 40 KiB LDS; the 64x32 runs 16,384 waves and 167M
  VALU. LDS bank conflicts stay at or below 1.5% on both. The 3x timing gap is
  therefore decode VALU per wave, not occupancy or shared-memory pressure.
- **qwen4 64-assignment prefill tile.** Selected. The real routing leaves 168
  experts empty and concentrates 22 experts at 64 or more assignments (max
  460), so the inherited 256-expert J=32 table re-decodes the hot experts. The
  qwen4 planner now passes J=64: the split gate/up keeps J=32 and the down runs
  J=64. The 512-row wall falls from 400.4 to 384.8 ms and the real prefill gate
  keeps its greedy tokens. A fused J=64 gate/up measured 147 ms and stays off.
- **Device-resident MTP cycle.** Selected. The target checkpoint, draft hidden
  chain, and verify argmax stay on the device. The 128-token MTP cell rises from
  37.6 to 47.33 tok/s at depth 3 and 52.55 at depth 4; the checkpoint costs
  about 93 MiB per session.
- **Selected-expert MTP verify.** Rejected. It is token-identical but slower
  than the grouped work-tile verify at every measured context because it reads
  `rows*used` expert slices instead of the grouped union. The flag stays an A/B
  toggle.
- **Adaptive MTP draft depth.** Selected. A context prior (depth 4 below 1024
  tokens, depth 3 above) plus an accepted/drafted gate keeps the better fixed
  cell at 128, 512, and 2048. The all-logits verify plan is cached per row count
  so a depth change does not rebuild it.

- **F16 WMMA routed-expert prefill route.** Selected. It supersedes the int8
  MMQ route for Q4_K/Q5_K/Q6_K/Q8_0 experts on gfx1151 chunks of at least 128
  rows. The 512-row expert total falls from 175.0 to 108.1 ms and the matched
  wall from 380.2 to 303.4 ms; the 2048 prompt falls from 1484.5 to 1186.9 ms.
  The Q4_K gate/up per-layer diagnostic (1.57 ms) still misses its 1.2 ms
  target, and the fast-route 0.999 cosine criterion remains unmet, so both are
  recorded rather than relaxed. The first on-the-fly version measured 1.88 ms
  per Q4_K gate/up layer at the captured layer-8 routing because the strided
  8-byte row loads reached about 70 GB/s; caching a 256-value, 128-channel
  weight block in LDS with coalesced 16-byte loads and double-buffering the
  activation tile took the same cell to 1.34 ms. Q6_K/Q8_0 keep direct row
  reads because their block strides are not 16-byte aligned.
- **Q6_K-to-Q8_0 prefill re-encode.** Not implemented in this phase. The F16
  down kernel decodes Q6_K directly at about 0.97 ms per layer on the captured
  routing, inside the 1.3 ms gate, so the explicit load-time conversion and its
  ~2.3 GiB prefill copy were not needed to meet the Phase 1 gates. The direct
  decode keeps the original Q6_K weights for both prefill and decode; a later
  phase can add the conversion as an opt-in if the Q6_K path becomes a
  bottleneck. The planned `MoEQ6KToQ8` option is therefore not implemented and
  has no CLI or server flag to promote.
- **No ABI bump after 25, until Phase 7.** Selected for Phases 4-6: they add
  plan-level selection and documentation only. Phase 7 adds two op flags on the
  existing `MOE_GATE_UP_F16` / `MOE_DOWN_F16` opcodes
  (`YUUKA_OP_FLAG_MOE_F16_REFERENCE`, `YUUKA_OP_FLAG_MOE_OUT_F16`) and bumps
  `YUUKA_HIP_ABI_VERSION` to 27 (26 was used by a reverted experiment); no
  opcode was added. The version stays a
  compatibility contract rather than a release counter.
- **Wide F16 WMMA dense route.** Selected per measured shape. The 128-channel by
  128-token tile halves the weight stages of the 64-token int8 direct tile and
  skips the Q8_1 activation pass for the cells it serves. The activation tile is
  converted from FP32 to F16 in shared memory per CTA instead of materializing a
  shared F16 activation copy; the screening times include that conversion, and
  the route still beats the cast-plus-rocBLAS BF16 path. It is the fast-route
  default for the 256 -> 8192 hyper-connection up and the 2048-wide BF16
  indexer/PLE classes. The 4096 -> 2048 output projections take it at 256-512
  rows; the post-release re-screen selects int8 MMQ at 1024 rows and above,
  where the 64-token tile is faster (62.6 -> 41.0 ms for ssm_out at 2048 rows).
  The 2048 -> 4096/8192 cells, the 512-wide outputs, and the 8192 -> 256
  hyper-connection down keep int8 MMQ. The dense class at 512 rows falls from
  109.0 to 97.7 ms and the interleaved 512 wall from 301.8 to 291.8 ms.
  `Options.DisablePrefillDenseF16` keeps the previous routes for A/B.
- **Paired Q8_0 beta/alpha projection.** Selected. The existing paired kernel
  writes both rank-32 GDN rows from one activation tile; the cell falls from
  7.96 to 3.01 ms at 512 rows.
- **Fused WMMA SwiGLU for the Q8_0 shared expert.** Rejected. Routing the shared
  gate/up pair through the existing fused WMMA SwiGLU op measured 11.73 ms
  against 5.2 ms for the two int8 MMQ GEMMs (plus the shared SwiGLU pass) at 512
  rows. The separate int8 gate/up and down projections stay.
- **rocBLAS Sgemm for the F32 router.** Rejected. The router-shaped Sgemm
  (2048 -> 256 at 512 rows) measured 0.228 ms per projection against 0.164 ms
  for the tiled FP32 kernel, and a 32x32 tile measured 0.173 ms. The tiled
  64x64 FP32 router stays, and the 6.5 -> 2 ms item is not implemented.
- **Remaining Phase 2 items not implemented.** The QSA norm/RoPE/KV-write
  epilogue fusion, the shared-expert int8 pair, the GDN convolution/side-stream
  overlap, and the F16 MoE reduce are not in this change. The measured gaps
  against the Phase 2 acceptance are 12 ms at 512 rows (291.8 vs 280) and 90 ms
  at 2048 (1140.4 vs 1050); they are recorded rather than relaxed.
- **Fast prefill row cap 2048.** Selected after the chunk gates. The 1024-row
  wall is 1.78x the 512 wall, the 2048-row wall is 3.48x, and the router/HC
  fixes below removed the two class regressions that blocked the raise. The
  2048-token prompt falls from 1067.4 to 1002.7 ms at chunk 2048 (53 ms above
  the 950 target) and 8192 falls from 4374 to 4229.5 ms (below the 5200 target).
  The 512 prompt and its one-chunk route are unchanged, and the top-1 token
  matches at every measured prompt.
- **Partial 64-row router block.** Selected. The FP32 router tile now pads the
  final partial 64-row block instead of falling back to the row-blocked GEMV.
  It is byte-equal to the scalar kernel at 512/1024/2048 and 65/1000/1055/2047
  rows. The 1024-row router cell falls from 146.0 to 14.2 ms; the 1055-token
  prompt falls from 679.4 ms (two 512 chunks and a tier-1 tail) to 533.4 ms
  (one fast chunk).
- **Adjacent hyper-connection update/mix blocks.** Selected above 512 rows. The
  pending residual update and the norm/quant/down/up-read-mix that consumes it
  run as one 512-row block, bit-identical to the single launch. At 2048 rows the
  norm/quant bin falls from 53.7 to 22.5 ms and the replay wall from 1059 to
  996. Tiling only the consumer raised the same bin to 69.3 ms because the
  producer's whole-chunk stream left the block cold; reverted.
- **Packed two-row sparse QSA tile.** Rejected. The union scan and masking were
  exact against the single-row route, and the measured two-row union is 0.643
  of the combined selections at the 8192-token prefix (0.438 at 2048), a 36%
  key-tile reduction. It nevertheless measured 39.7 ms per chunk with one block
  per KV head and 41.4 ms with one block per pair looping the KV heads, against
  33.6-36.2 ms for the single-row tile, because the larger accumulator and
  shared-memory footprint and the serial KV-head loop outweighed the reduction.
  The one-row sparse 8:1 tile stays; the union2/union4 probe remains in
  `BenchmarkRealQwen4QSAUnion`.
- **Four-query packed QSA tile.** Selected for the truncated 8:1 sparse route.
  The 32 (query, head) rows fill two 16-row WMMA panels with no padding, and
  one workgroup serves the whole eight-head group of one KV head over the union
  of the four selections. The 2048-row/2048-prefix attention class moves 128.8
  -> 111.3 ms (13.6%) and the single-row tile stays the fallback and the A/B
  arm. The 100 ms class gate is missed by 11 ms and the 32 ms prefix-0 gate is
  not reachable with this geometry because the dense window stages twice the
  K/V bytes; both are recorded. The measured pipelined form, the register
  sweep, and the four-lane mask variant are in the Phase 5 section.

## Known limits

- The Phase 7 plan's throughput targets are not met: the release tree measures
  116.1 ms at 128 prompt tokens (target 115), 253.4 at 512 (250), 928.2 at 2048
  (800), and 3948 at 8192 (3400). The 2048 cell is 2206 tok/s against the
  2560 tok/s target and gufo's 3306. Only the Phase 6 GDN class at 2048 rows
  met its class gate; the other phase gates are recorded as missed in the
  release record and their phase sections. The largest unphased class is
  `hc_up_read_mix_q8` (69.1 ms at 2048 rows, 7.6%), which the plan deferred
  until after the dense tile landed. The router and `hc_down` stay bounded at
  13% of the VALU and 28% of the int8 ceilings, and the expert weight read is
  34% of the DRAM read ceiling.
- The fast-route cosine cells are not repeatable across processes: the compacted
  expert-slot order is assigned with atomics, so repeated runs of the same arm
  move the cosine by up to about 0.002. The operator-level bit-identity tests
  are the Phase 7 comparison contract, and the 0.999 logit criterion stays
  unmet.
- The Phase 1-6 plan's final targets are met at 128 tokens (127.3 vs 150 ms) and
  8192 (4150.0 vs 5200 ms), and missed at 512 (277.8 vs 255, 22.8 ms short) and
  2048 (986.7 vs 950, 36.7 ms short). The post-release dense re-screen reduced
  the 2048 gap from 52 to 36.7 ms. The fast-route logit cosine remains
  0.9892-0.9967 against the 0.999 target; the top-10, greedy, and PPL gates
  pass. Both misses and the cosine target are recorded rather than relaxed.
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
- The Phase 2 wall targets are not met: 291.8 against 280 ms at 512 rows and
  1140.4 against 1050 ms at 2048. After the Phase 3 hyper-connection fusion the
  measured 512 wall is 275-277 ms (within the 280 ms Phase 2 gate) and the 2048
  wall is 1078-1111 ms at chunk 512. The remaining Phase 2 work (router tiled
  GEMM, shared-expert int8 pair, QSA norm/RoPE/KV-write fusion, GDN
  convolution/side-stream overlap, and the F16 MoE reduce) is listed in
  Decisions and rejected routes; the measured alternatives that were tried are
  recorded as rejected. The Phase 3 hyper-connection path gate is also unmet:
  about 42 ms against 40 ms, split between the int8 down, the write-combine, and
  the up/mix epilogue.
- The Phase 5 2048-token target is not met: 1002.7 ms against 950 at chunk 2048,
  53 ms short (the best of three runs was 983.1 ms and the other medians were
  1002.1 and 1023.6, so clocks and thermal state move the cell by about 4%).
  The 8192 target is met at 4229.5 ms against 5200. The row cap is a maximum:
  the `yuuka-server` and `yuuka` default prefill chunk stays 512 unless
  `-prefill-chunk` is raised, so a default run keeps the 4x512 chunking and the
  ~1.06 s 2048 cell.
- The Phase 7 Phase 5 QSA gates are not met. The packed four-query tile moves
  the 2048-row/2048-prefix attention class from 128.8 to 111.3 ms against the
  100 ms target, and the prefix-0 dense cell stays 44.14 ms against 32. The
  class is latency-bound at one workgroup per CU with 198 VGPRs; the measured
  double-buffered pipeline raised VGPRs to 249 and the class to 120.5 ms, and
  the wall cells stay inside the 2-3% run-to-run spread.
- The Phase 7 Phase 4 narrow-dense gates are not met. The router is 25.7-26.2
  ms at 2048 rows against the 12 ms target and 8.69-8.85 ms at 512 against 7;
  five alternative tiles measured slower in the model, so the cell is recorded
  as bounded at 3.2 TFLOPS against the 24.12 TFLOPS VALU ceiling. The int8
  `8192 -> 256` down is 41.30-41.34 ms at 2048 rows against 30 and 10.28-10.46
  ms at 512 against 7.5; its epilogue now skips the absent Q8_0 minimum, which
  is the 2-3% it moved, and the remaining gap is the int8 WMMA loop's 20.5 TOPS
  ceiling. The 64-channel by 64-token tile and the 1024-row hyper-connection
  block were measured and rejected.
- The decode CPU-oracle gate needs `YUUKA_TEST_LLAMA_ROOT`. The gates in this
  record used the main `../llama.cpp` tree. `../strix-llama.cpp` `1bbb0aa` now
  loads this checkpoint and is measured in the strix section; the older strix
  revisions before the qwen4 port cannot load it.
- The strix attribution uses `rocprofv3` kernel time from single traces. It is
  a diagnostic; the kernel sums are inflated and overlap, so the class deltas
  are directional and the wall tables are the result.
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

M35=${M35:-$HOME/llm/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}
L=${L:-../llama.cpp}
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

for p in 128 512; do
  "$OUT/yuuka-compare" -model "$M35" -tokens "$OUT/tokens.i32" -prompt "$p" -chunk 512 -warmup 3 -reps 5
  "$OUT/llama-compare" "$M35" "$OUT/tokens.i32" "$p" 512 3 5 "$OUT/logits-$p.f32"
done
for p in 2048 4096 8192; do
  "$OUT/yuuka-compare" -model "$M35" -tokens "$OUT/tokens.i32" -prompt "$p" -chunk 2048 -warmup 3 -reps 5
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

# Phase 6 final attribution and routed-expert dtype split
go test -c -tags hip -o "$OUT/yuuka-gpu.test" ./engine/gpu
LD_LIBRARY_PATH=$PWD/build YUUKA_TEST_QWEN4_MODEL="$M35" YUUKA_QWEN4_FAST_NUMERICS=1 \
  YUUKA_QWEN4_PROFILE_ROWS=512 YUUKA_QWEN4_PROFILE_PREFIX=0 YUUKA_QWEN4_MOE_DIAG=1 \
  YUUKA_QWEN4_HC_DETAIL=1 \
  "$OUT/yuuka-gpu.test" -test.run '^$' -test.bench BenchmarkRealQwen4GPUAttribution \
  -test.benchtime=1x -test.v
```
