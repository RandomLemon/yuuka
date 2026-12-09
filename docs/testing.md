# Testing and Benchmarking

## 1. Principles

1. **Correctness before performance.** A fast kernel with incorrect logits is a
   regression, not an optimization.
2. **Reproducibility.** Every benchmark records the model file, quantization,
   ROCm and driver versions, sampling settings, warmup, and thermal conditions.
3. **Separate latency from throughput.** Single-request token/s and
   multi-request aggregate throughput are different metrics.
4. **Compare like with like.** Cross-framework comparisons use the same GGUF,
   prompt set, context length, sampling parameters, and hardware conditions.
5. **Test the seams.** The GGUF reader, tokenizer, planner, kernels, scheduler,
   and API each need independent tests in addition to end-to-end tests.

## 2. Correctness strategy

Correctness is established in layers, from format parsing to generated tokens:

```text
GGUF parsing and validation
        |
Tokenizer and chat template (token IDs)
        |
Tensor-level operator comparison vs CPU reference
        |
Logits comparison (tolerance)
        |
Greedy token sequence and stop behavior
        |
End-to-end chat and streaming behavior
```

A failure at any layer blocks the layers above it. Do not compensate for a
tokenizer mismatch by loosening logits tolerances.

### 2.1 Reference implementations

- **CPU reference:** straightforward, readable implementations prioritized for
  clarity, with documented accumulation precision. They are the primary oracle
  for tensor and operator tests.
- **Independent framework:** llama.cpp using the same GGUF is the primary
  external comparison for logits and token sequences. It is a reference, not an
  execution dependency.
- **Mathematical checks:** small hand-computed cases for normalization, RoPE,
  softmax, and quantization decode.

Reference code must not share the optimized kernel's implementation strategy;
otherwise a shared bug can pass both sides.

### 2.2 Tolerance policy

Tolerance is defined per stage, not only for final logits:

| Stage | Comparison | Policy |
| --- | --- | --- |
| Quantized weight decode | Reconstructed values vs exact reference | Exact for integer unpacking; documented tolerance for float scale application |
| GEMV / GEMM | Output tensor vs CPU reference | Absolute and relative tolerance per dtype |
| RMSNorm / RoPE | Output tensor vs CPU reference | Tight tolerance; test extreme values |
| Attention | Output vs CPU reference | Tolerance plus causal-mask and GQA-specific cases |
| Logits | Top-k values and ordering | Tolerance for values; exact top-1 for greedy tests |
| Tokens | Greedy sequence | Exact token IDs on the golden set |

The concrete numeric threshold for each stage is recorded with the test that
enforces it. It must be tight enough to catch a wrong quantization scale or a
missing mask, and loose enough to accommodate legitimate floating-point
reassociation. Per-operator tolerances do not bound network-level drift; a
route change must also clear the end-to-end chunk gate.

## 3. Test layers

### 3.1 GGUF reader tests

Checked-in rejection tests use synthetic and real fixtures to cover:

- valid single-file and split-file models;
- bad magic, unsupported version, truncated header, unknown metadata type;
- duplicate metadata keys and tensor names, zero dimensions, rank overflow;
- offsets that overlap, exceed the data section, or violate alignment;
- incomplete shards and tensors assigned to multiple shards;
- quantization block sizes that do not divide the tensor dimensions;
- missing required tensors, and inconsistent head/KV-head/head-dimension or RoPE
  section metadata;
- special-token ID range checks and non-Qwen chat-template rejection at render
  time.

Every rejection test asserts the error class and that the failed file is not
left mapped.

### 3.2 Tokenizer tests

Token IDs are the contract. Golden tests must cover:

- English and Chinese text;
- whitespace, newlines, punctuation, and emoji;
- special tokens and role-marker fragments;
- BOS/EOS insertion and suppression.

Multi-turn chat rendering and stop-string behavior are checked at the rendered
text level. Every golden token-ID case compares against hardcoded reference IDs,
and decoded text is checked as a secondary test.

### 3.3 Operator tests

For every operator and quantization type:

- random shapes, including non-aligned `M`, `N`, and `K`;
- small hand-checkable shapes;
- boundary values and extreme magnitudes;
- tensors with a single row or column;
- NaN/Inf behavior where defined;
- deterministic comparisons;
- CPU reference, GPU kernel, and library fallback where available.

Tests must cover the actual packed layouts used by GGUF, not only dense FP16
inputs.

Plan submission is also tested: unsupported dtypes, widths that violate the
block layout, batches above the measured limit, null buffers, and undersized
buffers must be rejected when the operation is added, not ignored at execution
time. `tests/hip/plan_validation_test.cpp` sweeps the whole `yuuka_op_code`
range: a null buffer set, a four-byte buffer set, and an out-of-range dtype
value must each be rejected for every opcode. The opcodes whose validators
never read a dtype field are listed explicitly in the test and their
out-of-range probe is accepted, so an opcode that starts reading the field
fails the test until the list is updated.

Each stage compares against an independent implementation and records its
tolerance in the test.

### 3.4 Model and execution tests

Real-model tests are opt-in and cover:

- GGUF loading and tokenizer golden IDs;
- greedy golden token sequences and determinism;
- logits tolerance against a llama.cpp CPU reference;
- layer-by-layer hidden-state comparison between CPU and HIP;
- the paged HIP executor, the KV formats, and long-context split-key attention;
- speculative decoding against the plain greedy path, including the real-model
  MTP loop at draft depths 2 and 3 and with the adaptive depth controller
  (`TestRealQwen4MTPMatchesGreedy`);
- chunked prefill, including partial final chunks and decode after prefill;
- the `qwen35moe` CPU reference and HIP decoder, including the routed and shared
  expert paths and the IQ codebooks;
- the tiny fixtures on both CPU and HIP paths, which run without a model file.

Real-model chunked prefill is gated on behavior: the CPU top-1 token and a
documented logit bound, not a tight logit equality. The device prefill path and
the CPU reference use different arithmetic, and the MoE router is sensitive to
hidden-state drift.

Set `YUUKA_TEST_QWEN4_MODEL` to the first Flash-Next GGUF shard and run
`go test -v -run '^TestRealQwen4ExpCPUAlignment$' ./model/qwen4exp` for the
CPU reference check. The test-only oracle uses a built `strix-llama.cpp`
checkout at `~/strix-llama.cpp` or `YUUKA_TEST_LLAMA_ROOT`. It compares raw
token IDs with F16 KV, reports native GGML error, and checks logits and every
layer residual under matched FP32 activation precision. The matched run uses
GGML's row decoders and graph with FP32 products for packed weights.

For the HIP runtime, run `go test -v -tags hip ./engine/gpu -run '^TestQwen4'`
on gfx1151 for synthetic layer traces, graph replay, snapshots, copy-on-write,
and the first sparse-attention eviction. With the same GGUF and oracle
environment, run `TestRealQwen4ExpGPUDecode` to check FP16 KV traces, UMA
residency, 16 raw-token greedy matches, and bitwise graph replay. The synthetic
prefill matrix checks chunk boundaries, all-row logits, and workspace resizing.
Run `TestRealQwen4ExpGPUPrefill` with the same GGUF for real-model chunk
consistency, final-layer cropping, and the first sparse eviction. The wide F16
dense route is covered by the native `hip_gemm_f16_correctness` test for the
128-channel reference tile and by the native `hip_gemm_f16_tile_invariance`
test for the Phase 7 forms: the 256-channel tile at 256 and 512 threads, the
F16 activation copy, and the magic Q8_0 decode must reproduce the pre-Phase-3
128-channel FP32-activation kernel byte for byte. It covers Q8_0, BF16, and F16
weights at K widths of 256, 320, 2048, and 4096, N widths of 256, 512, 2048,
and 8192, exact and partial 128-row tiles, and a 512-row submission. The Go
`TestGemmF16WideRoute` and `TestGemmF16ActRoute` plan tests pin the public paths
and their rejections, `TestQwen4DenseF16ShapeEligible` pins the measured
selection table, and `TestRealQwen4ExpGPUPrefillFastNumerics` remains the
cosine/top-10/greedy/PPL gate for the fast route. The native
`hip_hc_correctness` suite covers the Phase 3 Q8_0 hyper-connection fusions: the
fused norm/inject/Q8_1 quantize must reproduce the split norm plus quantize's
digits and block scales bit for bit at 64, 128, 512, and 73 rows, and the fused
Q8_0 up/read-mix must match the split WMMA projection plus read-mix at 128, 130,
512, and 128 rows of the 2560-wide checkpoint.

The Phase 1 routed-expert F16 route is covered by the native
`hip_moe_f16_correctness` test: Q4_K/Q5_K/Q6_K/Q8_0 weights at 1/16/17/127/128/
129 rows, empty, small, and hot compact buckets, deterministic reruns, and a
relative RMS below 3e-4 against an independent host decoder and F16 reference.
`TestSelectMoEPrefillPath` and `TestSelectMoEPrefillPathForced` pin the route
selection and the forced-route rejection rules. The qwen4 route A/B uses
`YUUKA_QWEN4_EXPERT_ROUTE=auto|mmq|q8|f32|f16` for a forced route and
`YUUKA_QWEN4_DISABLE_MOE_F16=1` to keep int8 on Auto dispatch.

The Phase 7 register-resident expert route is covered by the native
`hip_moe_f16_tile_invariance` test, which runs the production route and the
`YUUKA_OP_FLAG_MOE_F16_REFERENCE` LDS weight-block route on identical packed
weights, activation tiles, and compact buckets and requires byte-identical F16
SwiGLU rows and FP32 down rows. It covers bucket sizes of 1, 7, 9, 16, 17, 33,
48, 95, 96, 127, 128, 129, and 512 assignments, empty buckets, a single hot
bucket, one assignment per expert, and the qwen4exp 2048-to-512 shape at 128 and
129 assignments, for every dtype pair the route decodes. The same test checks
that the `YUUKA_OP_FLAG_MOE_OUT_F16` down output is exactly the
round-to-nearest-even image of the FP32 rows the same route writes without it.
`YUUKA_QWEN4_MOE_F16_REFERENCE=1` selects the reference route in the model
attribution benchmark.

The Phase 7 fused reduce/combine is covered by the native
`hip_hc_correctness` suite: `MOE_REDUCE_HC_COMBINE_Q8` runs against the
`MOE_REDUCE_ADD` + `HC_WRITE_COMBINE` + `HC_NORM_QUANT_Q8` sequence on identical
inputs and requires byte-identical residual, injection gates, per-(row,stream)
scales, Q8_1 digits, and Q8_1 block scales. It covers 1, 7, 64, 129, and 512
rows, the 2560-wide checkpoint with a four-slot expert count, a single-slot
count, F16 expert rows, a BF16 shared gate, and row blocks that start at row 7,
512, and 1024 so the per-row spans of the fused op are compared against the
split ops at the same offsets. A non-four-stream shape must be rejected by plan
validation. `YUUKA_QWEN4_DISABLE_REDUCE_COMBINE=1` keeps the three-pass route in
the model attribution benchmark and in
`TestRealQwen4ExpGPUPrefillFastNumerics`, and `YUUKA_QWEN4_MOE_OUT_F16=1`
selects F16 expert rows for the A/B.

The Phase 7 fused SSM convolution is covered by the native
`hip_ssm_conv_f16_exact` test. The fused arm submits the wide F16 GEMM with
`YUUKA_OP_FLAG_SSM_CONV` and `RECURRENT_CHUNK` with
`YUUKA_OP_FLAG_SSM_CONV_APPLIED`; the reference arm submits the same GEMM
without the flag, the standalone convolution inside `RECURRENT_CHUNK`, and the
same recurrence. On identical packed weights, activations, taps, and initial
carry and recurrent states it requires byte-identical convolution scratch,
recurrence output, convolution carry state, and recurrent state over two
consecutive chunks, at 128, 129, 161, and 512 rows. The raw rows that the
boundary pass and the carry state read must equal the plain projection's output
at every 32-token tile boundary and at the chunk's last three rows.
`hip_plan_validation` rejects the fused GEMM without the F16 activation copy,
the production 256-channel/512-thread tile, the raw-row or tap slots, a
non-256-aligned width, a misaligned output, and the convolved recurrent chunk
without the four-tap kernel, with misaligned spans, or with unknown flags.
`TestQwen4PrefillSSMConvEligible` pins the planner admission and
`TestQwen4PrefillSSMConvPlan` pins the recorded operation;
`YUUKA_QWEN4_DISABLE_SSM_CONV=1` keeps the split route in the attribution
benchmark and `-disable-ssm-conv` does the same in `yuuka-compare`.

The Phase 7 plan's bit-exactness gates and the tests that enforce them:

| Gate | Test | Coverage |
| --- | --- | --- |
| Expert tile invariance | `hip_moe_f16_tile_invariance` | production register route vs the LDS reference route at 1/7/9/16/17/33/48/95/96/127/128/129/512 assignments, empty and hot buckets, and every decoded dtype pair; the F16 down output is the RNE image of FP32 |
| Dense tile invariance | `hip_gemm_f16_tile_invariance` | 128- and 256-channel tiles, the 256- and 512-thread layouts, the F16 activation copy, and the magic Q8_0 decode are byte-identical to the 128-channel FP32-activation kernel |
| QSA tile invariance | `hip_qsa_sparse_f16_exact` | packed four-query tile vs single-row tile at 1/64/65 query rows, dense and truncated sparse |
| Fused SSM convolution | `hip_ssm_conv_f16_exact` | fused projection + recurrent chunk vs split projection + convolution over two chunks at 128/129/161/512 rows |
| Fused reduce/combine | `hip_hc_correctness` | fused op vs the three-op sequence at 1/7/64/129/512 rows and row offsets 0/7/512/1024 |
| Dense, QSA, expert, HC, SSM plan admission | `hip_plan_validation` | the Phase 7 flags and their rejected combinations |

The Phase 5 chunk policy adds these gates.
`hip_gemm_correctness` runs the FP32 router tile against the scalar kernel at
512, 1024, and 2048 rows and at partial 65, 1000, 1055, and 2047-row
submissions; every leading row must be byte-equal and every top-8 set identical.
`TestRealQwen4ExpGPUPrefill` runs the tier-1 real-model chunks through 2048 rows
on the 2060-token prompt and keeps the greedy tokens identical to the 256-row
reference. `TestRealQwen4ExpGPUPrefillFastNumerics` keeps the fast-route
cosine/top-10/greedy/PPL gate at the raised row cap.
`BenchmarkRealQwen4QSAUnion` reports both the two-row and four-row selection
union ratios at the configured prefix; the four-row ratio is what the packed
sparse QSA tile consumes. The two-row sparse tile it screened was measured
slower and stays recorded as rejected. The native
`hip_qsa_sparse_f16_exact` suite holds the four-query packed tile to the
single-row tile: on a dense window at 1/64/65 query rows the two schedules
agree bit for bit at one row and within 8e-9 at 64/65; with a truncated sparse
selection the packed output is within 2e-6 of the single-row tile and within
3e-6 of the host reference.

### 3.5 Serving tests

Serving tests are split by layer:

- **memory:** allocator reference counting, double-release rejection, table
  mapping and rollback, aligned and partial prefix splits with copy-on-write,
  longest-prefix lookup, exact-key comparison, LRU eviction, and allocation
  unblocking. These run with `-race`.
- **scheduler:** queue limits, admission rejection, queue and request timeouts,
  cancellation, build-failure slot release, decode-priority interleaving,
  explicit batch composition, shutdown drain, and latency summaries.
- **serving:** concurrent requests versus isolated runs, full and partial prefix
  reuse versus a fresh run, cancellation and injected decode-failure cleanup
  with balanced allocator counters, and repeated cycles with zero residual
  blocks.
- **HTTP API:** streaming, errors, stop handling, cancellation, and request
  limits, using the deterministic tiny fixture so the tests do not depend on a
  real model.

`TestQwen4CPUServing` and `TestQwen4GPUServing` exercise interleaving,
exact and extended prefix reuse, partial-page copies, cancellation, and
repeated allocations. `TestQwen4ServerChatCompletionsAndStream` covers model
metadata, chat completions, SSE, and both default stop tokens through the API.

### 3.6 End-to-end tests

- Fixed prompt, greedy sampling, fixed seed where applicable.
- Compare token IDs with the reference for a bounded number of tokens.
- Verify EOS and stop conditions.
- Verify chat template application and multi-turn context.
- Verify streaming deltas reconstruct the non-streaming response.
- Verify cancellation stops generation and releases resources.
- Verify concurrent requests do not affect each other's output.
- Verify prefix-cache reuse produces identical tokens and text, including a
  longer prompt that reuses a shorter cached prefix.
- Verify a fully cached prompt takes the cached-prefix path.
- Verify graph replay and fallback produce the same token sequence as a plain
  session, including an intentionally invalidated dynamic parameter buffer.
- Verify chunked prefill matches unchunked CPU logits and the greedy top-1
  token, and that one decode step after chunked prefill matches the CPU state
  produced by a single unchunked prefill.
- Verify invalid and oversized chunk sizes are rejected or clamped explicitly.

## 4. Cross-framework comparison

For llama.cpp comparisons:

- use the identical GGUF file and quantization;
- use the same prompt tokens, context length, and sampling parameters;
- compare logits at selected positions with a documented tolerance;
- compare greedy token sequences;
- run on the same device, power profile, and ROCm/driver version;
- record the llama.cpp build/commit and backend (HIP or Vulkan).

Differences in tokenizer or chat template must be resolved before comparing
model output. A text-only comparison is insufficient.

## 5. Test matrix

### 5.1 Correctness matrix

| Dimension | Values |
| --- | --- |
| Model | Qwen3.5-4B hybrid, Qwen3.6-35B-A3B MoE, Qwen3.8-Flash-Next, Qwen4-35B-A3B with a 40-layer text trunk plus one unexecuted MTP draft block, and tiny `qwen35`, `qwen35moe`, and `qwen4exp` fixtures |
| Quantization | F16, BF16, Q8_0, Q6_K, Q5_K, Q4_K, Q5_0, Q4_0, Q2_0, IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS |
| KV format | F32, F16, Q8_0 |
| Context | short, medium, maximum supported |
| Prompt language | English, Chinese, mixed |
| Batch | 1, small batch, continuous batch |
| Concurrency | 1, 2, 4 |
| Features | no cache, prefix cache, chunked prefill, graph replay, cancellation, speculative decoding including partial-accept rollback, routed and shared MoE experts, selected and grouped MoE kernels, IQ codebook experts |
| Backends | CPU reference, HIP GPU, library fallback |

`qwen35moe` runs on the CPU reference and the HIP executor; the HIP planner
rejects an expert dtype the MoE kernels cannot decode and any expert tensor
whose row width violates the block layout. The `qwen4exp` HIP
runtime has its own synthetic and real-model tests in section 3. The loader
rejects architectures outside the support table in [gguf.md](gguf.md).

NPU support is a future task and is not part of acceptance. The `npu-probe`
command remains a diagnostic check only.

### 5.2 Performance matrix

| Dimension | Values |
| --- | --- |
| Prefill length | 128 / 512 / 2048 / 8192 / 32768 tokens |
| Decode length | 128 / 256 tokens |
| Concurrency | 1 / 2 / 4 / 8 / 16 requests |
| Quantization | FP16, Q8_0, Q6_K, Q4_K, Q5_0, Q4_0 |
| Modes | latency and throughput |
| Comparison | llama.cpp HIP, llama.cpp Vulkan (same GGUF) |

Not every combination needs to run on every commit. The release gate is the
subset recorded in the model reports indexed by [benchmarks.md](benchmarks.md);
the remaining concurrency and quantization rows are tracked performance work for
the features they cover. A smaller tracked subset runs regularly. The longest
verified prompt and every unmeasured row are listed in each report's Known
limits.

## 6. Benchmark protocol

### 6.1 Required metadata

The required report metadata, including the model file name and hash,
environment, versions, build, and protocol fields, is defined in
[benchmarks.md](benchmarks.md#model-identity-and-environment). Every benchmark
run records those fields; a result without them is an anecdote, not a result.

### 6.2 Procedure

1. Start from a clean process and load the model.
2. Record load time and initial memory.
3. Run warmup iterations and discard them from performance results.
4. Measure steady-state prefill and decode separately.
5. Repeat each configuration enough times to report P50/P95/P99, not a single
   run.
6. Interleave configurations where practical to reduce thermal and clock bias.
7. Record clock, power, and throttling indicators if available.
8. Stop on thermal or power throttling and mark the result accordingly.

Do not compare results collected under different power profiles, clock states,
or background load without labeling the difference.

The HIP comparison driver uses the automatic packed HC down selection for
`qwen4exp` by default. Pass `-no-packed-hc-down` for the original-layout control
or `-packed-hc-down` to require the packed route. Pass `-disable-dense-f16` to
keep the int8/rocBLAS dense routes, `-disable-hc-q8` to keep the split
hyper-connection up projection and read-mix, and `-no-pair-fusion` to keep the
separate beta/alpha projections, so the qwen4exp Phase 2 and Phase 3 routes can
be compared on the same binary. The driver records model open time and resident
packed bytes on stderr. For the GPU attribution
benchmark, set `YUUKA_QWEN4_PACKED_HC_DOWN` to `0` for the control or `1` to
require the packed route, `YUUKA_QWEN4_DISABLE_HC_Q8=1` to keep the split
hyper-connection route, and `YUUKA_QWEN4_EXPERT_ROUTE=auto|mmq|q8|f32|f16` or
`YUUKA_QWEN4_DISABLE_MOE_F16=1` to fix the routed-expert route for A/B.

#### Persistent `-serve` mode and AB/BA round interleaving

For large models (such as 35B MoE weights on a 128 GiB UMA host), reloading
both engines per `(round, corpus, length)` dominates wall time while exceeding
UMA capacity if both engines stay resident concurrently. Both
`bench/prefill-compare` (`yuuka-compare -serve`) and
`bench/prefill-compare/llama` (`strix-compare --serve`) support a shared
line-delimited persistent mode driven by `bench/prefill-compare/interleave.py`:

- Keep at most one engine resident at a time: each round runs one engine across
  all requested `(corpus, length)` cases, exits it to release UMA memory, and
  then runs the other engine, alternating `yuuka`-first / `strix`-first (AB/BA)
  across rounds (10 model loads for 5 rounds instead of 90).
- `-decode-once` (`greedy-once` / `fixed-once`) keeps all warmup and timed
  prefill repetitions intact while running the 64-token continuation decode and
  greedy parity check only on the final timed repetition (`rep == reps - 1`),
  reducing decode steps when prefill throughput is the gate metric.
- **Cold-vs-serve calibration rule**: before adopting `-serve` numbers as an
  official baseline or phase record, run a matched 1-round comparison using
  `interleave.py --mode serve` vs `--mode cold` on the same host and confirm
  any tok/s delta stays within normal round-to-round spread. If the offset
  exceeds run-to-run noise, keep `--mode serve` for fast iteration and use
  `--mode cold` for official baseline records.

### 6.3 Test inputs must expose the failure

Choose test inputs that make the mistake under test visible, and say so in the
test. A kernel that applies a gate with the wrong exponent can agree with a
correct kernel at one input and differ by more than the tolerance at another.
The rules:

- For every decay, gate, scale, or mask the kernel applies, pick at least one
  test value where applying it and not applying it differ by far more than the
  tolerance.
- Compare against an independent implementation, not only against the path being
  replaced: the two device paths can share a mistake, and one of them is usually
  the reference the other is compared against.
- State the input choice in the test so the reason survives the next edit.

### 6.4 What to measure separately

- model load and first-use warmup;
- tokenizer and prompt preparation;
- queue wait and admission;
- pure prefill GPU time;
- pure decode GPU time;
- sampling and detokenization;
- kernel launch and host scheduling overhead;
- KV-cache read cost;
- end-to-end request latency;
- model size and batch-size effects.

Isolated kernel benchmarks are necessary but not sufficient. A kernel that wins
in isolation can lose end-to-end because of launch overhead or occupancy.

Per-operation attribution is a diagnostic step, not a benchmark result. Use it
to rank work, then confirm any accepted change with the protocol above and
record it in the model's benchmark report. Attribution instrumentation adds a
submission gap per operation, so its totals exceed a release run. In
`BenchmarkRealQwen4GPUAttribution`, `YUUKA_QWEN4_PROFILE_PREFIX` accepts a
comma-separated list (for example `0,2048,4096,7680`) to profile multiple
context prefixes in a single model load.

## 7. Metric definitions

| Metric | Definition |
| --- | --- |
| **TTFT** | Time from request arrival to the first streamed token, including queueing and prefill. Report queue wait separately if possible. |
| **TPOT** | Mean time per output token after the first token, measured over the decode phase. |
| **Inter-token latency** | Distribution of individual gaps between output tokens; report percentiles. |
| **Prefill tok/s** | Prompt tokens divided by prefill duration, excluding queue wait. |
| **Decode tok/s** | Generated tokens divided by decode duration. For batches, report aggregate and per-request values. |
| **Aggregate throughput** | Total output tokens per second across concurrent requests. |
| **Effective weight bandwidth** | Weight bytes read per second implied by decode throughput; label it as an effective estimate, not a hardware counter. |
| **Peak RAM / device memory** | Maximum resident memory during the run, including KV and workspace. |
| **Occupancy / LDS / VGPR** | Profiler-reported kernel resource usage, recorded per tracked kernel. |

## 8. Reporting template

The report layout, section order, and per-table fields are defined in
[benchmarks.md](benchmarks.md#report-structure). Every model report records the
model identity block and the protocol row for each table. A benchmark result
without that metadata is an anecdote, not a result.

## 9. Regression gates

### 9.1 Correctness gates

- Golden token sequences must match exactly for greedy decoding.
- Logits must remain within the documented tolerance.
- Tokenizer golden tests must pass exactly.
- No test may be skipped or loosened to accommodate a kernel change without an
  explicit review decision.

### 9.2 Resource gates

- Repeated request cycles must not grow KV or scratch usage without bound.
- Cancellation and error paths must return all blocks and buffers.
- Graph replay must not retain per-request resources after completion.
- A model reload must not leak device memory.

### 9.3 Performance gates

Performance gates are defined after the first stable baseline, using measured
run-to-run variance. A change is blocked if it causes a statistically
significant regression on a tracked shape outside the accepted noise band.
Thresholds must be recorded with the baseline; do not invent a universal
percentage before measurement.

## 10. CI and test execution

| Tier | Environment | Contents |
| --- | --- | --- |
| **Unit** | Any Linux machine | GGUF parser, tokenizer, metadata mapping, CPU reference, paged KV allocator/prefix cache, scheduler and serving state machines |
| **GPU correctness** | gfx1151 runner | Kernel tests, end-to-end generation, logits comparison |
| **GPU performance** | gfx1151 runner, controlled power profile | Tracked benchmark subset, nightly or per-release |
| **Compatibility** | gfx1151 runner | llama.cpp HIP/Vulkan comparison on the same GGUF |

The canonical build, test, and formatting commands are defined in
[AGENTS.md](../AGENTS.md) section 11 and must stay working. They are executed by
one script, `scripts/check_clean_build.sh`, which is the single source of the
gate: the CI workflows call it and the command list below mirrors it. The `hip`
build tag is required for the HIP executor and its Go binding; the default build
does not require the native shared library.

```bash
scripts/check_clean_build.sh          # Go/CPU tiers
scripts/check_clean_build.sh --hip    # + CMake build, CTest, HIP Go tier
```

The CPU tier runs `gofmt -l` over the tracked Go files, `go vet ./...`,
`go vet -tags hip ./...`, `go build ./...`, and `go test -race ./...`. The
`--hip` tier additionally runs `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release`,
`cmake --build build -j"$(nproc)"`, `ctest --test-dir build -j4
--output-on-failure`, `go build -tags hip ./...`, `go test -race -short -tags
hip ./...`, and, when `YUUKA_TEST_QWEN4_MODEL` is set, `go test -race -tags hip
./engine/gpu -run 'TestRealQwen4ExpGPU'`.

Tests that require a real model or a GPU are opt-in. They skip with a clear
message when the prerequisite is absent and must never silently pass. Large
model files are not committed to the repository; deterministic tiny GGUF
fixtures are generated at test time.

Profiling, attribution, and real-model benchmark harnesses live in the same
package as the correctness tests so they can reach unexported internals, but
they are gated behind the `profile` build tag and are not compiled into the
correctness binary. Run them explicitly:

```bash
go test -tags 'hip profile' -run TestGPUProfile -v ./engine/gpu
go test -tags 'hip profile' -run '^$' -bench BenchmarkRealQwen4 ./engine/gpu
```

### 10.1 Execution tiers and `-short` scope

To keep iterative feedback fast without weakening correctness coverage, run
checks in three tiers:

1. **Fast development loop** (after each kernel or runtime edit):
   - Targeted Go package tests (`go test ./<pkg>/...`),
   - Parallel CTest (`ctest --test-dir build -j4 --output-on-failure`, or `-R hip_prefill` to target the four split prefill suites `hip_prefill_wmma`, `hip_prefill_mmq`, `hip_prefill_blas_bf16`, and `hip_prefill_attention_recurrent`),
   - Fast race check: `go test -race -short ./...` (and `-tags hip` on ROCm hosts).
   Under `-short`, only the opt-in full-weight real-model forward tests
   (`TestRealQwen4ExpCPUAlignment`, `TestRealQwen4ExpGPUDecode`, and
   `TestRealQwen4ExpGPUPrefill`) are skipped; all unit, synthetic GPU, metadata,
   and concurrency tests still run under `-race`.
2. **Phase-end gate** (before closing an optimization slice or PR):
   - Full parallel CTest (`ctest --test-dir build -j4 --output-on-failure`),
   - `go test -race -short -tags hip ./...`,
   - Real-model GPU decode and prefill tests (`go test -tags hip -v ./engine/gpu -run 'TestRealQwen4ExpGPU'`), which share a single lazy-loaded `Qwen4Model` across both tests via `TestMain` cleanup while keeping isolated per-test page tables and sessions.
3. **Full release / milestone gate** (before phase sign-off or release):
   - Full `go test -race ./...` (and `-tags hip`) **without** `-short`,
   - Interleaved acceptance benchmark (`interleave.py --mode serve`, calibrated against `--mode cold` per section 6.2).

## 11. Milestone acceptance

This document defines how phase acceptance is measured: the correctness layers
above, the benchmark protocol, and the reporting metadata. A phase is not
complete because code merged; it is complete when its acceptance evidence is
recorded and reproducible. The phase gates are listed in
[AGENTS.md](../AGENTS.md) section 8.
