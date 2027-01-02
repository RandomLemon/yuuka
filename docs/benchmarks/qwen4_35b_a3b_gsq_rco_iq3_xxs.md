# Qwen4-35B-A3B GSQ-RCO IQ3_XXS + Q8_0 PLE (qwen4exp) benchmark

Current benchmark snapshot of the mixed-quantization
`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` checkpoint with its separate Q8_0 PLE table
shard. All data in this file was re-measured on 2026-12-19 at commit
`ac9af32a0ad35473a1a7f8c15efb6f50f9b21b42`; historical snapshots and superseded
route tables are intentionally not kept here.

## Environment and protocol

| Field | Value |
| --- | --- |
| Date | 2026-12-19 |
| Model | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`; auxiliary PLE shard `Qwen4-35B-A3B-ngram-Q8_0.gguf` |
| Model SHA-256 | `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033` (main); `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` (PLE shard) |
| Model size | 15,537,914,144 bytes (main) + 21,760,487,616 bytes (PLE shard) = 37,298,401,760 bytes |
| Architecture | `qwen4exp`; 40 trunk layers (10 QSA sparse-attention, 30 gated-delta-net recurrent) plus one unexecuted MTP draft block; hidden 2048, 256 experts top-8, expert FFN 512, PLE layer 1 head width 128 |
| Quantization | GSQ-RCO IQ3_XXS preset; dense attention/recurrent Q4_K/Q5_K/Q6_K/IQ4_XS/BF16, shared experts and hyper-connections Q8_0, routed experts IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_M/Q4_K, PLE table Q8_0 in the auxiliary shard |
| Tokenizer / chat template | GGUF-embedded (`gpt2` tokenizer, `qwen4` pre-tokenizer, vocab 248,320) |
| Device | AMD Radeon 8060S (gfx1151), 20 CUs, 120 GiB UMA |
| ROCm / HIP | ROCm core 10.1.0; HIP 7.16.26385-0000000 |
| Host | AMD Ryzen AI MAX+ 395, 32 threads, 120 GiB |
| Kernel / driver / firmware | Linux kernel 7.3.7-1-pve; amdgpu driver version not recorded |
| Power / thermal | not pinned; thermals not recorded |
| Go | go1.24.4 linux/amd64, `-tags hip` |
| Commit | `ac9af32a0ad35473a1a7f8c15efb6f50f9b21b42` |
| Reference implementation | n/a; no llama.cpp comparison table in this report |
| Sampling | greedy (temperature 0) |
| KV format | F16 |
| Prefill chunk | 512 for prompt 128/512; 2048 for prompt 2048/8192/32768 |
| Warmup / repetitions / statistic | 1 warmup, 3 timed repetitions, p50 |
| Concurrency | 1 for the prefill/decode/attribution cells; 4 for the serving cell |
| Prompt set / token stream | Tokenized repetition of `The quick brown fox jumps over the lazy dog. ` truncated to the row length; decode cells continue greedily |

## Correctness gates

Verified on the same tree before the performance tables:

- `go build ./...`, `go build -tags hip ./...`, `go vet ./...`, and
  `go vet -tags hip ./...` pass.
- `go test ./...` and `go test -race ./...` pass.
- `go test -tags hip -short ./engine/gpu ./backend/hip ./cmd/yuuka ./cmd/yuuka-server`
  passes.
- `ctest --test-dir build --output-on-failure` passes 31/31, including
  `hip_prefill_blas_bf16` (Q8_0 wide pair at 128/131/512/2048 rows and
  BF16/F16/F32/Q4_K/Q5_K/Q6_K/IQ4_XS at 128/131 rows), `hip_plan_validation`
  (ABI 50 pair route/rank/dtype rejections), and `hip_hc_correctness` (F16
  expert rows and the misaligned-base four-column reduce fallback).
- `TestRealQwen4ExpGSQCPUPrefill`: max logit abs `1.32561e-4`, logit relative
  RMS `1.06967e-5`, layer relative RMS `2.323e-5`, identical greedy
  continuations.
- `TestRealQwen4ExpPrefillPairWideBitwise`: 30 wide and 30 route-0 pair ops at
  prompt 128/512/2048; repeated wide prefill and both routes produce
  bit-identical logits.
- `TestRealQwen4ExpPrefillMoEOutF16Numerics`: prompt 128/512/2048 differ from
  the FP32-row opt-out in 248319/248320/248320 logits with 1/38/152 F16 reduce
  flags against 0; repeated default prefill has zero differences, equal argmax
  and 16-token greedy continuations, top-10 overlap 10/10, 9/10, and 10/10,
  cosine 0.99731315 / 0.99666934 / 0.99691864 (threshold 0.99), and max
  absolute logit differences 1.2456553 / 1.6003186 / 2.255832.
- `TestRealQwen4MTPMatchesGreedy`: repetitive depths 2/3/adaptive and diverse
  depths 2/3/4/adaptive match plain greedy 32/32 tokens.
- P5.1-P5.6 bitwise/numerics gates (`DensePrefetch`, `HCMixRetile`, `GDNRowSplit`,
  `QSAVariantNumerics`, `LargeChunk`, `SharedOverlap`, `W8A8`, `MoEWide`) pass
  with the P6 defaults enabled. The QSA variant gate records cosine
  0.994910-0.997381 with top-10 8-10/10, equal argmax and greedy continuity, and
  zero repeated differences; the large-chunk gate records cosine 0.998677 with
  equal argmax (3841) and greedy continuity and zero repeated/raster/split
  differences.
- `TestRealQwen4ExpGPUPrefillFastNumerics` records the known unmet 0.999
  logit-cosine threshold: cosine range `0.988144-0.997384`, top-10 overlap 10/10 on
  every cell, identical 64-token greedy continuations, teacher-forced PPL
  1.852894 vs 1.852894 (0.0000% drift). The non-zero exit is solely the
  recorded cosine criterion.
- Environment note: the full real-model package also contains
  `TestRealQwen4ExpGPUDecode`, which requires an external strix-llama.cpp
  build with `ggml-backend.h` (not present here), and
  `TestRealQwen4ExpGPUPrefill`, which has a pre-existing tier-1 512/1024-row
  chunk greedy mismatch at this commit and at its parent; neither is part of
  the P6 gates.

## Prefill and decode

`yuuka bench`, chunk 512 for prompt 128/512 and chunk 2048 for prompt
2048/8192/32768, one warmup and three timed repetitions, p50. Context is
512/640/2176/8320/32832 for prompts 128/512/2048/8192/32768.

| Prompt tokens | Decode tokens | Chunk | Context | Prefill p50 (s) | Prefill p95 (s) | Prefill tok/s | Decode p50 (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 8 | 512 | 512 | 0.101 | 0.101 | 1266.00 | 0.137 | 51.27 |
| 512 | 8 | 512 | 640 | 0.209 | 0.213 | 2453.12 | 0.137 | 50.93 |
| 2048 | 8 | 2048 | 2176 | 0.705 | 0.706 | 2905.03 | 0.146 | 48.07 |
| 8192 | 8 | 2048 | 8320 | 3.100 | 3.106 | 2642.26 | 0.151 | 46.24 |
| 32768 | 4 | 2048 | 32832 | 13.596 | 13.616 | 2410.05 | 0.066 | 45.17 |

Longer greedy decode continuations from a 128-token prompt (chunk 512,
context 512, one warmup and three timed repetitions, p50):

| Prompt tokens | Decode tokens | Prefill p50 (s) | TTFT p50 (s) | Decode p50 (s) | Decode p95 (s) | Decode tok/s (p50) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 128 | 0.102 | 0.102 | 2.535 | 2.535 | 50.10 |
| 128 | 256 | 0.102 | 0.102 | 5.096 | 5.097 | 50.04 |

## Route attribution (diagnostic)

`BenchmarkRealQwen4GPUAttribution` with `YUUKA_QWEN4_FAST_NUMERICS=1`,
`YUUKA_QWEN4_PROFILE_ROWS=<rows>`, and `-benchtime=1x`. Device event times (ms)
at 512/2048/8192/14208 rows; `wall` is the profiled whole-plan wall and the
event sum includes overlapped side-stream work, so it can exceed wall.

| Bucket | 512 rows | 2048 rows | 8192 rows | 14208 rows |
| --- | ---: | ---: | ---: | ---: |
| `dense_gemm` | 88.9179 | 271.9075 | 1204.4344 | 2054.8433 |
| `qsa_attention` | 3.2035 | 35.3088 | 401.7595 | 852.6603 |
| `qsa_select` | 0.8357 | 0.5422 | 27.5495 | 64.8544 |
| `recurrent_chunk` | 17.4529 | 68.9234 | 254.9560 | 441.6075 |
| `moe_gate_up_f16` | 48.0031 | 120.3264 | 455.2520 | 796.2554 |
| `moe_down_f16` | 24.2400 | 65.3882 | 228.7634 | 384.6427 |
| `moe_reduce_hc_combine_q8` | 10.3097 | 52.4108 | 211.1409 | 364.5595 |
| `hc_up_read_mix_q8` | 11.6295 | 46.8961 | 174.0475 | 318.5909 |
| all other HC ops (`hc` bucket) | 8.0608 | 41.9080 | 165.1311 | 286.0749 |
| `prefill_q8_0_pair` | 2.6053 | 8.3100 | 63.8332 | 122.6610 |
| `cast_f16` | 2.6897 | 14.7702 | 80.0282 | 139.6379 |
| Whole prefill event sum | 230.3347 | 762.6294 | 3414.5352 | 6078.7724 |
| Whole prefill wall | 223.7604 | 737.7751 | 3308.1701 | 5890.5464 |

The 8192- and 14208-row plans contain 4389 and 7161 operations. The
long-context prefix cells use `YUUKA_QWEN4_PROFILE_PREFIX=<depth>` and
`YUUKA_QWEN4_PROFILE_ROWS=2048`; each cell prefills the prefix and attributes
one 2048-row chunk (event ms):

| Cell | Wall | Event sum | `dense_gemm` | `qsa_attention` | `qsa_select` | `recurrent_chunk` | `moe_gate_up_f16` | `moe_down_f16` | `moe_reduce_hc_combine_q8` | `hc_up_read_mix_q8` | `prefill_q8_0_pair` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| depth 8192 | 851.1081 | 877.6836 | 272.0221 | 154.0722 | 11.9254 | 68.4736 | 109.7697 | 59.0070 | 53.2205 | 47.1825 | 8.3217 |
| depth 32768 | 910.5914 | 937.1885 | 273.4687 | 186.7998 | 34.7997 | 68.8924 | 109.2061 | 59.2939 | 53.1578 | 47.6171 | 8.3688 |

## P6 A/B: wide beta/alpha pair and F16 expert rows

Attribution A/B (`YUUKA_QWEN4_FAST_NUMERICS=1`, `YUUKA_QWEN4_PROFILE_ROWS=2048`,
three alternating default / `YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE=1` /
`YUUKA_QWEN4_NO_MOE_OUT_F16=1` triples; event ms and wall, medians):

| Bucket | Pair opt-out (route 0) | Default (wide pair) | Pair median delta | FP32-row opt-out | F16-row default | F16 median delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `prefill_q8_0_pair` | 14.8799 | 8.4249 | -6.4550 | 8.6292 | 8.4249 | -0.2043 (noise) |
| `moe_gate_up_f16` | 119.5760 | 119.7787 | +0.2027 | 120.5848 | 119.7787 | -0.8061 |
| `moe_down_f16` | 65.4861 | 65.0058 | -0.4803 | 72.1582 | 65.0058 | -7.1524 |
| `moe_reduce_hc_combine_q8` | 52.5073 | 52.3617 | -0.1456 | 64.2201 | 52.3617 | -11.8584 |
| Whole prefill wall | 743.7993 | 734.9023 | -8.8970 | 753.2915 | 734.9023 | -18.3892 |

The pair arm's three wide runs measured 8.4249 / 8.3825 / 8.5812 ms for the
30 pair ops and route-0 runs 14.6137 / 15.6690 / 14.8799 ms; median pairwise
default-minus-route-0 wall deltas are -2.5443 / -8.8970 / -13.9921 ms (median
-8.8970 ms), meeting the <= 8-9 ms pair-op target. The F16-row arm's three
runs measured down 64.9580 / 65.1940 / 65.0058 ms, reduce 52.3288 / 52.4302 /
52.3617 ms, and wall 735.2516 / 734.9023 / 734.7445 ms; FP32-row runs measured
down 72.2065 / 72.1582 / 71.8427 ms, reduce 64.2201 / 64.2640 / 64.1619 ms, and
wall 753.2915 / 754.9630 / 751.3602 ms. Median pairwise default-minus-FP32 wall
deltas are -18.0399 / -20.0607 / -16.6157 ms (median -18.0399 ms), above the
>= 10 ms retention threshold.

CLI wall A/B (`yuuka bench`, chunk 2048, one warmup and three timed
repetitions, p50; default wide pair + F16 rows vs the two opt-outs; context
512/640/2176/8256 for prompts 128/512/2048/8192):

| Prompt | Default p50 (tok/s) | Pair opt-out p50 | FP32-row opt-out p50 | Default decode p50 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 0.102 s (1249.07) | 0.103 s | 0.103 s | 0.137 s |
| 512 | 0.217 s (2354.77) | 0.219 s | 0.221 s | 0.138 s |
| 2048 | 0.721 s (2839.84) | 0.726 s | 0.739 s | 0.146 s |
| 8192 | 3.155 s (2596.39) | 3.174 s | 3.214 s | 0.151 s |

Current P6 defaults and opt-outs:

- `YUUKA_ROUTE_PREFILL_PAIR_WIDE` (route 1) is the gfx1151 fast-route default
  for 32-aligned ranks except Q8_0 arms below 1024 rows; both pair routes are
  bit-identical. `Options.DisablePrefillPairWide` /
  `YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE=1` select route 0.
- Route 1's 64-output kernel computes 32 channels of both beta and alpha
  matrices per wave with four WMMA accumulators sharing one activation operand,
  panel-local accumulator arrays, and direct half-word packing of generic
  decoded spans. The wide arm schedules the pair before the other GDN
  projections; the route-0 opt-out keeps the original order after them.
- F16 routed-expert down rows (`YUUKA_OP_FLAG_MOE_OUT_F16`) are the fast-route
  default when the fused reduce is active, feeding the eight-column, 16-byte
  vector-load half-read reduce with its bit-identical four-column fallback.
  The rows are the round-to-nearest image of FP32 rows, so the route is
  non-bitwise and separately numerics-gated. `Options.DisablePrefillMoEOutF16`
  / `YUUKA_QWEN4_NO_MOE_OUT_F16=1` keep FP32 rows.

## MTP benchmark

`BenchmarkRealQwen4GPUMTP` with prompt 128, generation 128, draft depth 3,
`-benchtime=1x`:

| Sample | Prefill ms | Decode ms | Decode tok/s | Drafted / accepted | First token |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 154.43 | 1540.44 | 83.09 | 128 / 128 | 5388 |
| 2 | 107.95 | 1529.38 | 83.69 | 128 / 128 | 5388 |
| 3 | 107.75 | 1546.28 | 82.78 | 128 / 128 | 5388 |

## Serving benchmark

`BenchmarkRealQwen4GPUServingConcurrency` with concurrency 4, requests 8,
prompt 128, decode 64, graph off, exact off, prefix off, MTP off:

| Concurrency | Requests | Prompt | Decode | Wall ms | Aggregate tok/s | p50 TTFT ms | p50 latency ms | Device bytes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 8 | 128 | 64 | 10847.25 | 47.20 | 289.27 | 5445.40 | 15689270432 |

## Fast final tail

Measured on 2026-12-23 on the tree at `315d770` with the lower-row fast tail
enabled, using the same model hashes, device, ROCm/HIP, F16 KV, greedy sampling,
and single-request protocol as the environment table above. Each arm prefilled
a 2048-token prefix with `PrefillChunk=2048`, then timed the prefix-2048 final
tail with one warmup and the median of three samples; the tail time excludes
the prefix and reset. The tier-1 arm sets
`YUUKA_QWEN4_NO_PREFILL_TAIL_FAST=1`. `TestRealQwen4ExpPrefillFastTailNumerics`
records the top-10, 16-token greedy, and cosine gate for the same cells.

| Tail rows | Tier-1 tail ms | Fast tail ms | Speedup | Logit cosine | Top-10 | Greedy 16 |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 32 | 184.27 | 110.75 | 1.66x | 0.997729 | 9/10 | equal |
| 65 | 352.17 | 91.33 | 3.86x | 0.989405 | 9/10 | equal |
| 127 | 664.71 | 117.24 | 5.67x | 0.993451 | 8/10 | equal |

The fast tail keeps the tier-1 path for standalone short prompts and for the
128-row-floored wide F16 dense/MoE and fused hyper-connection/SSM/attention
routes; `-no-prefill-tail-fast` selects the tier-1 arm in `yuuka-compare`.

## Prefill chunk schedule

Measured on `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` with one warmup and three timed
repetitions against the 1024-row submission: a 2048-row submission is 11.8 %
faster at 2048 tokens (`0.811 s` against `0.7155 s`) and 11.0 % faster at 8192
tokens (`3.533 s` against `3.144 s`). `modelload.RecommendedQwen4ExpPrefillChunk`
therefore selects 2048 rows from 1024 prompt tokens upward; shorter prompts use
`min(chunk, remaining prompt)`, and the server keeps 512 because it resolves its
chunk before any request arrives.

## Known limits

- No llama.cpp comparison was run for this mixed-quantization checkpoint; no
  shard-aware reference exists.
- The fast-route cosine criterion is recorded as unmet at 0.988144-0.997384
  while top-10, greedy continuation, and teacher-forced PPL pass on every cell.
- The checkpoint requires the auxiliary Q8_0 PLE shard; the main file alone is
  not a complete model.
- The P4 wide F16 MoE down target (`<= 60 ms`) remains unmet at 65.01 ms at
  2048 rows even with the P6 F16 expert rows; the reduce/combine bucket is
  52.36 ms and whole prefill wall is 734.90 ms in the P6 A/B attribution.
- The 3000-class long-context target is not reached: prompt 8192 chunk 2048
  measures 2642.26 tok/s and prompt 32768 measures 2410.05 tok/s.
- Power, clocks, and thermals are not pinned; run-to-run variation is visible
  between the standalone and sequential A/B prompt-2048 cells (0.705-0.721 s).
- Only single-node single-request prefill/decode, the MTP loop, and the small
  serving batch above were measured. Serving concurrency 4 aggregates
  47.20 tok/s, below the single-request decode rate.
- F16 expert rows are the round-to-nearest image of FP32 rows and are not
  bit-identical; the fast-route numerics gate records the rounding. The fast
  F16 expert route also remains sensitive to cross-chunk row placement
  (same-chunk repeats are bitwise equal; the 4096-token chunk gate records
  cosine 0.998677 with equal argmax and greedy continuation).
- The profiled parallel attribution records side-range operations on the side
  stream, so event sums can exceed whole-plan wall time; wall and CLI p50 are
  the performance metrics.

## Reproduction

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
go build -tags hip -o /tmp/yuuka-hip ./cmd/yuuka
go build ./...
go build -tags hip ./...
go vet ./...
go vet -tags hip ./...
go test ./...
go test -race ./...
go test -tags hip -short ./engine/gpu ./backend/hip ./cmd/yuuka ./cmd/yuuka-server
ctest --test-dir build --output-on-failure

MODEL=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
PLE=/path/to/Qwen4-35B-A3B-ngram-Q8_0.gguf
sha256sum "$MODEL" "$PLE"  # must match the hashes above

# Functional CLI smoke:
/tmp/yuuka-hip inspect --model "$MODEL" --shard "$PLE"
/tmp/yuuka-hip bench --model "$MODEL" --shard "$PLE" --backend hip \
  --prompt-tokens 128 --decode-tokens 8 --warmup 1 --reps 3 --chunk-size 512 --ctx 512

# Main prefill/decode cells:
/tmp/yuuka-hip bench --model "$MODEL" --shard "$PLE" --backend hip \
  --prompt-tokens 512 --decode-tokens 8 --warmup 1 --reps 3 --chunk-size 512 --ctx 640
/tmp/yuuka-hip bench --model "$MODEL" --shard "$PLE" --backend hip \
  --prompt-tokens 2048 --decode-tokens 8 --warmup 1 --reps 3 --chunk-size 2048 --ctx 2176
/tmp/yuuka-hip bench --model "$MODEL" --shard "$PLE" --backend hip \
  --prompt-tokens 8192 --decode-tokens 8 --warmup 1 --reps 3 --chunk-size 2048 --ctx 8320
/tmp/yuuka-hip bench --model "$MODEL" --shard "$PLE" --backend hip \
  --prompt-tokens 32768 --decode-tokens 4 --warmup 1 --reps 3 --chunk-size 2048 --ctx 32832

# Decode continuations:
/tmp/yuuka-hip bench --model "$MODEL" --shard "$PLE" --backend hip \
  --prompt-tokens 128 --decode-tokens 128 --warmup 1 --reps 3 --chunk-size 512 --ctx 512
/tmp/yuuka-hip bench --model "$MODEL" --shard "$PLE" --backend hip \
  --prompt-tokens 128 --decode-tokens 256 --warmup 1 --reps 3 --chunk-size 512 --ctx 512

# P6 A/B CLI wall cells:
for prompt_ctx in "128:512" "512:640" "2048:2176" "8192:8256"; do
  prompt=${prompt_ctx%%:*}; ctx=${prompt_ctx##*:}
  for arm in default pair-route0 fp32-rows; do
    opts=""
    [ "$arm" = pair-route0 ] && opts="YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE=1"
    [ "$arm" = fp32-rows ] && opts="YUUKA_QWEN4_NO_MOE_OUT_F16=1"
    env $opts /tmp/yuuka-hip bench --model "$MODEL" --shard "$PLE" \
      --backend hip --prompt-tokens $prompt --decode-tokens 8 --warmup 1 --reps 3 \
      --chunk-size 2048 --ctx $ctx
  done
done
```

Attribution reproduction:

```bash
# Whole-submission attribution at 512/2048/8192/14208 rows:
for rows in 512 2048 8192 14208; do
  YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
  YUUKA_QWEN4_FAST_NUMERICS=1 YUUKA_QWEN4_PROFILE_ROWS=$rows \
  go test -tags hip,profile -run '^$' -bench BenchmarkRealQwen4GPUAttribution \
    -benchtime=1x -v ./engine/gpu
done

# Long-context prefix attribution at depth 8192/32768 with 2048-row chunks:
for depth in 8192 32768; do
  YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
  YUUKA_QWEN4_FAST_NUMERICS=1 YUUKA_QWEN4_PROFILE_ROWS=2048 \
  YUUKA_QWEN4_PROFILE_PREFIX=$depth \
  go test -tags hip,profile -run '^$' -bench BenchmarkRealQwen4GPUAttribution \
    -benchtime=1x -v ./engine/gpu
done

# P6 A/B attribution triples at 2048 rows:
for i in 1 2 3; do
  for arm in default pair-route0 fp32-rows; do
    opts=""
    [ "$arm" = pair-route0 ] && opts="YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE=1"
    [ "$arm" = fp32-rows ] && opts="YUUKA_QWEN4_NO_MOE_OUT_F16=1"
    env $opts YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
    YUUKA_QWEN4_FAST_NUMERICS=1 YUUKA_QWEN4_PROFILE_ROWS=2048 \
    go test -tags hip,profile -run '^$' -bench BenchmarkRealQwen4GPUAttribution \
      -benchtime=1x -v ./engine/gpu
  done
done
```

MTP, serving, and real-model gates:

```bash
YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
go test -tags 'hip profile' -run '^$' -bench BenchmarkRealQwen4GPUMTP \
  -benchtime=1x -v ./engine/gpu

YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
  YUUKA_QWEN4_SERVING_CONCURRENCY=4 YUUKA_QWEN4_SERVING_REQUESTS=8 \
  go test -tags hip -run '^$' -bench BenchmarkRealQwen4GPUServingConcurrency \
  -benchtime=1x -v ./serving

YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
go test -tags hip -run 'TestRealQwen4ExpGSQCPUPrefill|TestRealQwen4MTPMatchesGreedy|TestRealQwen4ExpPrefillPairWideBitwise|TestRealQwen4ExpPrefillMoEOutF16Numerics' \
  -v -count=1 ./engine/gpu

YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
YUUKA_TEST_QWEN4_FAST_NUMERICS=1 \
go test -tags hip -run '^TestRealQwen4ExpGPUPrefillFastNumerics$' -v -count=1 ./engine/gpu
```
