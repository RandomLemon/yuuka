# Qwen3.8-Flash-Next GSQ-RCO abliterated IQ3_S (qwen4exp) benchmark

Focused gfx1151 verification record for the packed BF16 hyper-connection
HC-down capability-path cleanup (Plan 3.1). The measured tree is
`4c48445ee778999b65571b3744618d8844e9bbb7`; the benchmark and parity commands
below were run on 2027-01-02. This report records the packed-vs-original
HC-down A/B and the correctness gate, not a full release matrix (see
[Known limits](#known-limits)).

## Environment and protocol

| Field | Value |
| --- | --- |
| Date | 2027-01-02 |
| Model | `Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf` and `Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00002-of-00002.gguf` |
| Model SHA-256 | `40f369eca301ec6ea318dbb671b3132c26a2f0b89aa5458a7051b33215ee296c` (shard 1); `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113` (shard 2) |
| Model size | 55,063,448,064 + 28,800,138,432 bytes (83,863,586,496 bytes total) |
| Architecture | `qwen4exp`; 48 layers (36 gated-delta-net, 12 QSA sparse-attention), 4 hyper-connection streams, PLE at layer 1, 512 routed experts at top-10, routed and shared FFN width 640 |
| Quantization | GSQ-RCO-IQ3_S preset (`file_type=26`); BF16 hyper-connection, router, and indexer projections; IQ4_XS token embedding; IQ4_NL PLE; Q6_K output |
| Tokenizer / chat template | GGUF-embedded |
| Device | AMD Radeon 8060S Graphics, `gfx1151`; `rocminfo` reports 32 compute units; `rocm-smi` reports a 512 MiB VRAM slice in this container; 120 GiB UMA host |
| ROCm / HIP | ROCm core 10.1.0; HIP 7.16.26385-0000000 |
| Host | AMD RYZEN AI MAX+ 395 w/ Radeon 8060S, 32 threads, 120 GiB |
| Kernel / driver / firmware | Linux 7.3.8-1-pve; amdgpu driver and firmware revisions not recorded |
| Power / thermal | Not pinned; GPU DPM `auto`, CPU governor `performance`; `rocm-smi` idle sample before the run was 46.0 °C and 11.58 W; no mid-run sample |
| Go | go1.24.4 linux/amd64; `-tags hip` and `-tags 'hip profile'` for the attribution harness |
| Commit | `4c48445ee778999b65571b3744618d8844e9bbb7` |
| Reference implementation | n/a; focused route verification, no llama.cpp comparison table |
| Sampling | Greedy (temperature 0) for the benchmark harness; tokenized prompt for prefill |
| KV format | F16 |
| Prefill chunk | 512 rows for the 512-row cells; 2048 rows for the 2048-row cells |
| Warmup / repetitions / statistic | Attribution: one warmup pass, then one profiled `-benchtime=1x` repetition (diagnostic). `yuuka bench`: one warmup and three timed repetitions, p50 (p95 shown in text) |
| Concurrency | 1; one engine process on the GPU at a time |
| Prompt set / token stream | Prompt lengths 512 and 2048 generated in-process by tokenizing a repetition of `The quick brown fox jumps over the lazy dog. ` and truncating to the row count |

## Correctness gates

- Packed HC-down parity:
  `YUUKA_TEST_QWEN4_MODEL=$MODEL YUUKA_TEST_QWEN4_PACKED_HC_DOWN=1 go test -tags hip -run '^TestRealQwen4ExpGPUPackedHCDown$' -v -count=1 ./engine/gpu/qwen4exp`
  passed in 14.92 s. The model opened with 95 packed weights and 622,592,000
  packed bytes. Final logits were bitwise identical between the packed and
  original layouts at 73, 128, 543, 721, and 1007 tokens. Plans below the
  128-row fast-route floor never read a packed buffer, eligible plans did, and
  switching the route left persistent residency and allocation counts unchanged.
- Native HC and prefill-BF16 gates: `./build/yuuka_hip_hc_test` passed; the
  packed HC-down cases and the `./build/yuuka_hip_prefill_blas_bf16_test`
  matrix passed.

## Packed HC-down attribution A/B

`BenchmarkRealQwen4GPUAttribution` with `YUUKA_QWEN4_FAST_NUMERICS=1`,
`YUUKA_QWEN4_PROFILE_ROWS=<rows>`, `YUUKA_QWEN4_PROFILE_PREFIX=0`, and
`YUUKA_QWEN4_PACKED_HC_DOWN=<0|1>`; one warmup and one profiled submission.
Event times are diagnostic, include per-operation instrumentation, and are not
release latency claims. The packed route selects `gemm` route 4 for the 95
`10240 -> 320` HC-down projections; the original layout selects route 1 for
the same 95 projections.

| Rows | Chunk | Arm | Prefill wall ms | Attributed event sum ms | `hc_down` ms | `hc_down` share |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 512 | 512 | packed HC down | 590.3897 | 583.7655 | 18.5986 | 3.19% |
| 512 | 512 | original HC down | 622.8142 | 616.0353 | 57.9574 | 9.41% |
| 2048 | 2048 | packed HC down | 2128.4673 | 2121.9700 | 236.5250 | 11.15% |
| 2048 | 2048 | original HC down | 2151.1590 | 2144.2131 | 260.0745 | 12.13% |

The packed arm reduced profiled prefill wall by 5.2% at 512 rows and 1.1% at
2048 rows; the `hc_down` event time fell by 67.9% and 9.1%, respectively.
`hc_up_read_mix` was unchanged within noise (30.9298 vs 31.8754 ms at 512;
83.2180 vs 82.8825 ms at 2048). The attribution also recorded single-step
decode event walls of 51.8041 ms vs 52.2004 ms at the 512-token context and
51.7326 ms vs 51.6610 ms at the 2048-token context; decode reads the original
weights and was not a throughput cell in this report.

## Single-request prefill

`yuuka bench` with `--backend hip --kv-type f16 --decode-tokens 1`, one warmup,
and three timed repetitions; p50 and p95 are over the three prefill samples.
The one-token decode keeps the cell focused on prefill and is not a decode
throughput measurement.

| Prompt | Chunk | Arm | Prefill p50 ms | Prefill p50 tok/s | Prefill p95 ms |
| ---: | ---: | --- | ---: | ---: | ---: |
| 512 | 512 | packed HC down | 584 | 876.72 | 902 |
| 512 | 512 | original HC down | 617 | 830.32 | 618 |
| 2048 | 2048 | packed HC down | 2124 | 964.41 | 2124 |
| 2048 | 2048 | original HC down | 2171 | 943.44 | 2176 |

The non-instrumented prefill run agrees with the attribution direction: the
packed route is 5.3% faster at 512 rows and 2.2% faster at 2048 rows on this
single-request stream.

## Decisions and rejected routes

- Keep the packed BF16 HC-down route selected by default when its capability
  cell matches and the fused BF16 HC path is eligible.
- Keep the capability table as the single geometry owner and leave all other
  prefill routes at their existing defaults; the A/B shows no regression and a
  clear reduction on the HC-down projection.

## Reproduction

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"

export MODEL=/path/to/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf
sha256sum "$MODEL" "${MODEL/00001-of-00002/00002-of-00002}"

export YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_PACKED_HC_DOWN=1
go test -tags hip -run '^TestRealQwen4ExpGPUPackedHCDown$' -v -count=1 ./engine/gpu/qwen4exp

for arm in 1 0; do
  for rows in 512 2048; do
    if [ "$arm" = 1 ]; then label=packed; else label=control; fi
    export YUUKA_QWEN4_FAST_NUMERICS=1
    export YUUKA_QWEN4_PROFILE_ROWS=$rows YUUKA_QWEN4_PROFILE_PREFIX=0
    export YUUKA_QWEN4_PACKED_HC_DOWN=$arm YUUKA_QWEN4_HC_DETAIL=1
    go test -tags 'hip profile' -run '^$' \
      -bench '^BenchmarkRealQwen4GPUAttribution$' -benchtime=1x -v ./engine/gpu/qwen4exp
    go build -tags hip -o /tmp/yuuka ./cmd/yuuka
    flag=""
    if [ "$arm" = 0 ]; then flag=--no-packed-hc-down; fi
    /tmp/yuuka bench --model "$MODEL" --backend hip --kv-type f16 \
      --prompt-tokens $rows --decode-tokens 1 --chunk-size $rows \
      --warmup 1 --reps 3 $flag
  done
done
```

## Known limits

- This is a focused Plan 3.1 packed HC-down verification record, not a full
  model release report. The 128-, 8192-, and 32768-token prefill coverage rows,
  sustained decode, serving concurrency, learned feature matrices, and a
  llama.cpp reference comparison were not measured here; link to the release
  reports for those rows.
- The attribution cells are instrumented diagnostic event timings with one
  warmup and one profiled repetition; the non-instrumented prefill cells use
  three repetitions, so p95 is a small-sample indicator.
- Clocks and power limits were not pinned, and no mid-run power or thermal
  sample was recorded. The A/B ran sequentially on one host, not interleaved.
- This report uses the abliterated checkpoint variant; its shard 1 hash differs
  from the release `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S` report and the two must
  not be combined.
