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
enforces it in the single shared table `tests/tolerances/tolerances.go` (which
documents the rationale for every constant) rather than as scattered literals.
It must be tight enough to catch a wrong quantization scale or a missing mask,
and loose enough to accommodate legitimate floating-point reassociation.
Per-operator tolerances do not bound network-level drift; a route change must
also clear the end-to-end chunk gate.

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

The route selector has native admission coverage in `tests/hip/route_test.cpp`
(rejects unknown or cross-family routes and a nonzero reserved word at plan-add)
and execution coverage across the native GEMV, paged, prefill
attention/recurrent, LM head, and MoE suites, which submit base opcodes plus
routes. `tests/hip/plan_validation_test.cpp` additionally requires every one of
the 22 numeric codes retired by ABI 51 to fail `yuuka_plan_add` with
`YUUKA_ERR_UNSUPPORTED` and an `unknown op code` message.

Each stage compares against an independent implementation and records its
tolerance in the test.

### 3.4 Model, execution, serving, and end-to-end coverage

The detailed per-test inventory and real-model fixture notes are maintained as a
historical changelog in [test-inventory.md](test-inventory.md). The current
strategy is:

- real-model tests are opt-in, skip explicitly when their model or GPU is
  absent, and never pass silently; tiny fixtures exercise the same paths on CPU
  and HIP;
- chunked prefill is gated on the greedy top-1 token and a documented logit
  bound against the CPU reference, including partial final chunks and a decode
  step after prefill;
- memory, scheduler, serving, and HTTP tests cover reference-counted teardown,
  cancellation cleanup with balanced allocator counters, prefix reuse, MTP
  admission/shutdown, and streaming; CPU-side concurrency runs with `-race`;
- end-to-end tests pin fixed-prompt greedy tokens, EOS/stop handling, chat
  template and multi-turn context, streaming reconstruction, cancellation,
  concurrent-request isolation, prefix-cache reuse, graph replay/fallback, and
  chunk-size validation.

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
| Quantization | F16, BF16, Q8_0, Q6_K, Q5_K, Q4_K, Q5_0, Q4_0, Q2_0, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_M, IQ4_NL, IQ4_XS |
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
`YUUKA_QWEN4_NO_MOE_TILES=1` selects the legacy scatter and unpadded/flat MoE
work schedule for the attribution A/B, `YUUKA_QWEN4_NO_ROUTER_TILE=1`
selects the legacy 64x64 FP32 router tile for the P1.2 attribution A/B,
`YUUKA_QWEN4_NO_HC_COMBINE_NORM=1` keeps the split `HC_WRITE_COMBINE` and
`HC_NORM_QUANT_Q8` passes for the P2.2 attribution A/B, and
`YUUKA_QWEN4_NO_ATTENTION_FUSION=1` keeps the split QSA projection
norm/RoPE and paged KV write passes for the P2.3 attribution A/B, and
`YUUKA_QWEN4_NO_SHARED_EXPERT_FUSION=1` keeps the split shared-expert
gate/up, SwiGLU, and downstream-format passes for the P2.4 attribution A/B, and
`YUUKA_QWEN4_NO_W8A8=1` keeps the P2.4 row-major Q8_1 producers and legacy
direct Q8_0 tiles instead of the ABI 42 tiled/W8A8 route for the P3 A/B.
`YUUKA_QWEN4_HC_COMBINE_NORM_RESTAGE=1` selects the re-read operand of the
fused HC write/norm/quant kernel for the stage A/B measurement.
`YUUKA_QWEN4_NO_QSA_PIPELINE=1` (or `Qwen4ExpOptions.Tuning.Attention.DisablePipeline`)
selects ABI 46 `YUUKA_ROUTE_QSA_LEGACY`, keeping the pre-P5.3 dense WMMA route
and four-query sparse tile for the P5.3 attribution A/B, and
`yuuka_prefill_sweep --qsa-attn` compares the dense 128/512/2048 and sparse
depth-2048/8192 cells.
`YUUKA_QWEN4_NO_GDN_ROWSPLIT=1` (or `Qwen4ExpOptions.Tuning.Prefill.DisableGDNRowSplit`)
selects the prepared split-register recurrent route for the P5.4 attribution
A/B, and `yuuka_prefill_sweep --gdn` compares the prepared, fused row-split,
and chunkwise WY recurrent arms at 128/512/2048 rows.
`YUUKA_QWEN4_NO_QSA_DENSE_SPLIT=1` (or `Qwen4ExpOptions.Tuning.Attention.DisableDenseSplit`)
selects ABI 48 route 2 for the P5.5 QSA dense-split attribution A/B (or
`YUUKA_QWEN4_NO_QSA_PIPELINE=1` for the P5.3 legacy route), and
`YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP=1` (or
`Qwen4ExpOptions.Tuning.MoE.DisableSharedExpertOverlap`) keeps the P5.6 Q8_0 shared expert
serial on the main stream for the attribution A/B; the profiled parallel path
records each side operation's duration on its own stream, so side op times
overlap in wall time. For P6,
`YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE=1` (or
`Qwen4ExpOptions.Tuning.Prefill.DisablePairWide`) keeps the route-0 16-channel beta/alpha pair
for the attribution A/B and real-model gate, and
`YUUKA_QWEN4_NO_MOE_OUT_F16=1` (or `Qwen4ExpOptions.Tuning.MoE.DisableMoEOutF16`) keeps FP32
routed-expert down rows for the attribution A/B, real-model gate, and the
`yuuka`/`yuuka-server` HIP backends; both wide pair and F16 expert rows are the
gfx1151 fast-route defaults with those opt-outs. For the fast final tail,
`YUUKA_QWEN4_NO_PREFILL_TAIL_FAST=1` (or `Qwen4ExpOptions.Tuning.Prefill.DisableTailFast`)
keeps the tier-1 route for a 16..127-row final tail after a fast prefix, and
`-no-prefill-tail-fast` selects the same arm in `yuuka-compare`.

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
scripts/check_clean_build.sh                   # Go/CPU tiers (workspace snapshot)
scripts/check_clean_build.sh --hip             # + CMake build, CTest, HIP Go tier
scripts/check_clean_build.sh --hip --quick     # fast CTest subset (-LE slow), no real-model run
scripts/check_clean_build.sh --head [--hip]    # test HEAD archive instead
```

By default the script snapshots the working tree (all tracked files plus
untracked, non-ignored files) into a temporary directory so uncommitted edits
and newly added files are verified, and `gofmt -l` covers that snapshot's Go
files. Pass `--head` (alias `--committed`) to export `HEAD` with `git archive`
instead; CI runs on a clean checkout, so both modes check the same tree there.

The CPU tier runs `gofmt -l` over the snapshot's Go files, `go vet ./...`,
`go vet -tags hip ./...`, `go vet -tags 'hip profile' ./...`, `go build ./...`,
`go test -race ./...`, the standard-library-only unit tests for the
`interleave.py` harness via `python3 -B -m unittest discover -s
bench/prefill-compare -p '*_test.py'`, both generator consistency gates
(`python3 scripts/gen_opinfo.py --check` and `python3
scripts/gen_quant_traits.py --check`), the documentation consistency check
(`python3 scripts/check_doc_consistency.py`: ABI version parity, `yuuka_op`
field order, the §6.1 link to generated opinfo metadata, retired-comment scan, AGENTS.md §3
bounds, doc index and relative links), and explicit
`go test -run . ./tests/opbindings ./tests/kernelpolicy` (pure Go, no cgo, so
route/trait/ABI parity and layer/env/LDFLAGS safety gates run on CPU-only PRs).
The `--hip` tier builds the native library and C tests first, runs CTest, then
sources `scripts/hip_env.sh` for the snapshot `build` directory (setting
`CGO_LDFLAGS` so cgo links and loads the just-built `.so`, never a stale one)
before `go build -tags hip ./...` and `go test -race -short -tags hip ./...`.
When `YUUKA_TEST_QWEN4_MODEL` is set and `--quick` is not passed it also runs
`go test -race -tags hip ./engine/gpu/qwen4exp -run 'TestRealQwen4ExpGPU'`. `--hip
--quick` runs `ctest -LE slow` (27 fast tests excluding the 7 `slow`-labeled
kernel suites; full CTest has 34 tests) and skips the real-model run.

Negative and concurrency coverage in the native suite includes
`hip_plan_span_validation` (offset/span/overlap and launcher parameter negative
cases), `hip_plan_lifetime` (buffer release/retain and close-status contract),
`hip_plan_parallel` (side-stream range submission and failure joins), and
`hip_plan_validation` (route/flag/range rejections); Go concurrency tests run
under `go test -race` and `go test -race -short -tags hip` in the gates. Native
CMake targets do not currently wire AddressSanitizer by default; native memory
safety evidence comes from bounds validators, negative CTest suites, C++
`-Wall -Wextra -Werror`, and buffer/plan lifetime tests rather than a claimed
ASan CI job.

Real-model tests that compare greedy decode against the llama.cpp-derived
reference (`TestRealQwen4ExpGPUDecode`) require a prebuilt `strix-llama.cpp`
tree with `build/bin/libllama.so` and `libggml-base.so`; by default they look in
`$HOME/strix-llama.cpp`, or in `YUUKA_TEST_LLAMA_ROOT` when set. Tier-2 real-model
gates are explicitly opt-in via `YUUKA_TEST_QWEN4_FAST_NUMERICS=1` and
`YUUKA_TEST_QWEN4_PACKED_HC_DOWN=1` alongside `YUUKA_TEST_QWEN4_MODEL`.

Tests that require a real model or a GPU are opt-in. They skip with a clear
message when the prerequisite is absent and must never silently pass. Large
model files are not committed to the repository; deterministic tiny GGUF
fixtures are generated at test time.

Profiling, attribution, and real-model benchmark harnesses live in the same
package as the correctness tests so they can reach unexported internals, but
they are gated behind the `profile` build tag and are not compiled into the
correctness binary. Run them explicitly:

```bash
go test -tags 'hip profile' -run TestGPUProfile -v ./engine/gpu/qwen35
go test -tags 'hip profile' -run '^$' -bench BenchmarkRealQwen4 ./engine/gpu/qwen4exp
```

### 10.1 Linking `libyuuka_hip` from Go and build-directory overrides

Go cgo link directives are centralized in exactly one file,
`backend/hip/hip_link.go` (`#cgo LDFLAGS: -L${SRCDIR}/../../build -lyuuka_hip
-Wl,-rpath,${SRCDIR}/../../build`); other `backend/hip/*.go` files carry only
`#cgo CFLAGS` include paths (enforced by
`tests/kernelpolicy.TestSingleCgoLinkDirectiveFile`). That single default
fallback supports `cmake -S . -B build && cmake --build build` followed by
plain `go test -tags hip ./...` with no environment variables.

Because cgo evaluates external `CGO_LDFLAGS` **before** `#cgo LDFLAGS`, an
override `-L<dir>` and `-Wl,-rpath,<dir>` precede the default paths at link time
and in ELF `RUNPATH`. To guarantee tests link and load the `.so` you just built
after editing C++ code, use one of these supported flows:

1. Recommended script (CMake build + CTest + HIP Go tests against fresh `.so`):

   ```bash
   scripts/build_and_test_hip.sh                                # build/ default
   scripts/build_and_test_hip.sh --build-dir out --arch native  # custom -B dir, native arch
   scripts/build_and_test_hip.sh --skip-ctest -- -run TestFoo ./backend/hip/
   ```

2. Manual environment override for an existing build tree or install prefix:

   ```bash
   source scripts/hip_env.sh build          # or an absolute out/ dir, or install prefix
   go test -tags hip ./backend/hip/
   ```

   `hip_env.sh` exports `CGO_LDFLAGS="-L<abs_lib> -lyuuka_hip
   -Wl,-rpath,<abs_lib>"`, `YUUKA_HIP_LIB_DIR`, and prepends `pkgconfig` to
   `PKG_CONFIG_PATH`. `CGO_LDFLAGS` can also be passed directly for one-off
   builds.

3. pkg-config (`yuuka_hip.pc` is generated by CMake both in the build tree at
   `build/pkgconfig/yuuka_hip.pc` and for installation): set
   `PKG_CONFIG_PATH` to that directory and use `#cgo pkg-config: yuuka_hip`.
   Installed headers live in `<prefix>/include/yuuka/` and the install `.pc`
   exports both `-I${includedir}` (`#include <yuuka/yuuka_hip.h>`) and
   `-I${includedir}/yuuka` (`#include "yuuka_hip.h"`).

4. `cmake --install` distribution without source-tree paths: install headers
   to `${CMAKE_INSTALL_INCLUDEDIR}/yuuka/` and library to
   `${CMAKE_INSTALL_LIBDIR}` (`cmake --install build --prefix /path/prefix`).
   The installed library carries no source/build `RUNPATH`, and the install
   `.pc` uses `prefix=${pcfiledir}/../..` so relocating the prefix works. For a
   self-contained binary directory layout `bin/app` + `lib/libyuuka_hip.so`
   build with literal `$ORIGIN` single-quoted:
   `CGO_LDFLAGS='-Wl,-rpath,$ORIGIN/../lib' PKG_CONFIG_PATH=/path/prefix/lib/pkgconfig go build ...`
   (`$ORIGIN` must not be expanded by the shell). By default installed `.pc`
   `Libs` omits rpath so the packager or runtime environment controls library
   search; setting rpath explicitly is shown above.

`CMAKE_HIP_ARCHITECTURES` may be `gfx1151`, `native`, unset, or a semicolon list
such as `gfx1151;...`. For `native`/unset the feature gate resolves host agents
with `rocm_agent_enumerator` so gfx1151-only feature macros are enabled iff a
gfx1151 agent is present (the list string `gfx1151` works identically); those
feature macros live on the `yuuka_gfx1151_features` interface target via
`target_compile_definitions` linked by the library and any direct-source
targets (no source-file `COMPILE_DEFINITIONS` overwrites).

Configuring a HIP build whose resolved architectures do not contain `gfx1151`
fails, because the measured feature paths would be compiled out and the native
suite would then validate the portable kernels instead of the ones the
reference part ships. `-DYUUKA_ALLOW_PORTABLE_HIP=ON` is the explicit opt-out
and downgrades that failure to a warning.
`scripts/check_clean_build.sh --hip` passes
`-DCMAKE_HIP_ARCHITECTURES=gfx1151`, so the gate always builds the reference
part. The native ABI smoke test derives its capability expectation from the
architecture the library reports for the opened device rather than from a build
definition, so a build that compiled the measured paths out cannot pass on a
gfx1151 device.

Verified locally on gfx1151 (ROCm 10.1 / HIP 7.16): source `build/` default
link; custom build dir with `CMAKE_HIP_ARCHITECTURES=native` (gfx1151 features
enabled with no compiled-out warning) linked via `hip_env.sh` (`ldd` showed
that custom directory's `libyuuka_hip.so`); `cmake --install` to a temporary
prefix compiled a `#cgo pkg-config: yuuka_hip` program reporting `abi=54` and a
relocated copy ran from `/tmp` via `$ORIGIN/../lib` rpath; and
`scripts/build_and_test_hip.sh` rebuilt and relinked `libyuuka_hip.so` after
touching a bridge source before running Go tests.

### 10.2 PR CI gates, fork safety, and required checks

`ci.yml` runs on every PR and push to `main` on hosted `ubuntu-latest` (pure CPU,
no ROCm): it executes `scripts/check_clean_build.sh` (CPU tiers above,
including `go vet -tags hip`). Limitation: hosted CPU runners cannot link
`libyuuka_hip.so` or run CTest without installing ROCm; native compilation and
ABI linking are covered by `hip.yml` on the self-hosted gfx1151 host.

`hip.yml` (`gfx1151 native and HIP tests`) triggers on `workflow_dispatch`
(optional `quick` boolean and reviewed `pr_ref`), nightly `schedule`, and
`pull_request` (`opened`, `synchronize`, `reopened`, `labeled`). Safety rules:

- Job-level `if` allows `pull_request` events onto the self-hosted runner only
  when `head.repo.full_name == github.repository` (same-repo branch PRs), or
  for a `labeled` event whose label is `run-hip`. Fork PR open/synchronize
  events never start a runner job (`permissions: contents: read` only).
- Same-repo automatic PR runs execute `check_clean_build.sh --hip --quick`
  (fast CTest subset + `go test -race -short -tags hip`, no secrets, no long
  benchmarks or real-model runs). A job-level timeout of 90 minutes and a
  `concurrency` group (`cancel-in-progress: false`) serialize GPU access on
  the shared runner. Long benchmarks stay in separate benchmark workflows and
  never block PRs.
- Fork PRs require a maintainer to review the diff and either add the
  `run-hip` label or run `workflow_dispatch` with a reviewed `pr_ref`. Fork
  label runs execute the full native CTest and HIP Go suites **without any
  repository secrets** (`YUUKA_TEST_*` explicitly empty so the real-model run
  skips with an explicit message). Secrets are passed only as `env` on the
  full-tier step restricted to non-PR or same-repo-PR events and are never
  echoed by scripts. `pull_request_target` is deliberately not used because
  checking out untrusted fork code in that context risks token/secrets
  exposure. `tests/kernelpolicy.TestHIPWorkflowForkSafety` pins these workflow
  invariants.
- On failure the workflow uploads `build/Testing/Temporary/` logs for 7 days
  and prints local reproduction commands (`scripts/check_clean_build.sh
  --hip` and `scripts/build_and_test_hip.sh`).

Making the GPU gate required is a repository setting (not expressible in
workflow YAML): in GitHub go to **Settings -> Rules -> Rulesets** (or
**Settings -> Branches -> Add branch protection rule**) for `main`, enable
**Require status checks to pass before merging**, search and add the exact job
check name `gfx1151 native and HIP tests`, and save. Note that a required GPU
check on a fork PR stays pending until a maintainer applies `run-hip` or
dispatches the workflow after review; branch admins may merge reviewed fork
PRs with override if policy allows. `tests/opbindings`, `tests/kernelpolicy`,
generator `--check`, and `go vet -tags hip` all run in the PR-blocking CPU
`ci.yml` gate without GPU hardware.

### 10.3 Execution tiers and `-short` scope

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
   **Coverage limit:** at the architecture-audit baseline, 52,385 of 85,849 Go
   lines are behind `//go:build hip && linux`, so the default `go test ./...`
   commands do not compile or exercise that range at all, and the HIP Go tier
   runs with `-short`. This is intentional; run the full `--hip` gate (CMake,
   CTest, `go test -race -short -tags hip ./...`, and the real-model test) for
   any change under the HIP build constraint.
2. **Phase-end gate** (before closing an optimization slice or PR):
   - Full parallel CTest (`ctest --test-dir build -j4 --output-on-failure`),
   - `go test -race -short -tags hip ./...`,
   - Real-model GPU decode and prefill tests (`go test -tags hip -v ./engine/gpu/qwen4exp -run 'TestRealQwen4ExpGPU'`), which share a single lazy-loaded `Qwen4Model` across both tests via `TestMain` cleanup while keeping isolated per-test page tables and sessions.
3. **Full release / milestone gate** (before phase sign-off or release):
   - Full `go test -race ./...` (and `-tags hip`) **without** `-short`,
   - Interleaved acceptance benchmark (`interleave.py --mode serve`, calibrated against `--mode cold` per section 6.2).

## 11. Milestone acceptance

This document defines how phase acceptance is measured: the correctness layers
above, the benchmark protocol, and the reporting metadata. A phase is not
complete because code merged; it is complete when its acceptance evidence is
recorded and reproducible. The phase gates are listed in
[AGENTS.md](../AGENTS.md) section 8.
