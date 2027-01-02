# Architecture

## 1. Purpose and scope

This document describes the intended structure of `yuuka`: a GGUF inference
framework with a Go runtime and HIP device kernels, targeting a single AMD
gfx1151 APU. It covers the layer boundaries, the core interfaces, the Go/HIP
seam, memory ownership, backend selection, and the rules that keep the layers
independent.

It specifies design intent and the contracts each layer must satisfy, not
current implementation state. Release scope and status are summarized in
[README.md](README.md); kernel algorithms are specified in
[kernels.md](kernels.md); request scheduling and serving are specified in
[serving.md](serving.md); format handling is specified in
[gguf.md](gguf.md).

## 2. Target hardware and constraints

The primary target is **gfx1151** (RDNA 3.5), using Ryzen AI Max+ 395 /
Radeon 8060S as the reference configuration.

| Hardware feature | Architectural consequence |
| --- | --- |
| 40 CUs in the reference configuration | Keep enough tiles and waves in flight to occupy the GPU; avoid designs that only fill a fraction of CUs. |
| Wave32-friendly execution | Optimize for Wave32 first. |
| RDNA WMMA | Use matrix instructions for prefill GEMM. Do not port CDNA MFMA kernels unchanged. |
| LDS / VGPR / occupancy limits | Control tile size and fusion depth; avoid register spills and occupancy collapse. |
| Shared CPU/GPU physical memory (UMA APU) | Measure HIP and host allocation strategies per workload; do not assume zero-copy is always fastest. |
| LPDDR5x system-memory bandwidth | Single-request decode is often limited by weight-read bandwidth, not arithmetic throughput. |
| XDNA 2 NPU | Treat as an optional separate backend; the GPU path must not depend on it. See [npu.md](npu.md). |

Hardware specifications and ROCm support must be verified on the actual device,
kernel, and driver versions. GPU-visible memory, mappable host memory,
rocWMMA availability, and NPU Linux runtime support are measured facts, not
assumptions.

### 2.1 Prefill and decode asymmetry

Prefill computes a matrix multiplication with a relatively large `M`:

```text
Y[M, N] = X[M, K] * W[K, N]
```

Throughput depends on effective matrix throughput, weight reuse, attention I/O,
and tile scheduling. Decode uses `M = 1` or a small batch, so the critical path
becomes quantized GEMV, weight-read bandwidth, KV-cache reads, and kernel launch
overhead. The two paths therefore have separate operator families, tiling
strategies, and dispatch rules. See [kernels.md](kernels.md).

## 3. Layered architecture

```text
HTTP / CLI / Streaming / OpenAI-compatible API
                   |
Tokenizer / Chat Template / Sampling / Model Manager (Go)
                   |
Request Scheduler / Admission / Iteration-level Continuous Scheduling (Go)
                   |
Model Executor / Prefill / Decode / Paged KV (Go)
                   |
Execution Planner / Operator Dispatch / Allocation (Go)
                   |
             Backend Interface
           /         |          \
      HIP GPU     CPU Ref.     XDNA NPU (future)
           |
   HIP Streams / Events / Graph / Allocators
           |
   Quant GEMV | Quant GEMM | Flash/Paged Attention
   Norm | RoPE | Activation | Fusion
```

### 3.1 Layer responsibilities

| Layer | Owns | Must not own |
| --- | --- | --- |
| API and serving | HTTP/CLI, request parsing, SSE streaming, health and metrics | Model semantics, device memory layout |
| Model and tokenizer | GGUF metadata interpretation, tokenizer, chat template, sampling policy | HIP calls, request scheduling |
| Scheduler | Admission, batching, token/KV budgets, cancellation | Kernel selection, weight layout |
| Executor | Prefill/decode orchestration, KV block tables, sampling loop | Format parsing, transport concerns |
| Planner | Planned operator sequence, all measured route, tile, split, and order selection, scratch sizing, concrete plan fields and kernel signatures | Device-specific kernel internals |
| Backend | Device allocation, streams, events, structural plan validation, explicit-parameter kernel launch, graph capture | GGUF parsing, model architecture decisions, measured route-policy tables consulted during dispatch |
| Kernels | Device-side computation | Model metadata, request lifecycle |

Measured route selection lives in the cgo-free `engine/gpu/route` package, and
the quantization capability traits, structural plan-field vocabulary, and
packed-HC capability table live in the cgo-free `backend/hip/route` subpackage,
which `engine/gpu/route` re-exports for planners. Operator metadata and query
tables live in the cgo-free `backend/hip/opinfo` subpackage. These packages
have no cgo and no device handles, and every file requires `-tags hip && linux`,
so `go list ./...` omits them. The cgo core `backend/hip` owns the device,
buffer, and plan bindings, evaluates only structural plan validation and
explicit plan fields, and never imports the measured route policy package.

**Dependency rule:** higher layers depend on interfaces, not on HIP. A
replacement kernel or backend must not require changes to the GGUF reader or
model definitions.

## 4. Core interfaces

The implementation has four concrete seams. They are a design shape, not a
frozen API: names and packaging may change as long as the contracts in section
4.1 hold. There is no generic device interface shared by every backend; device
allocation, streams, and events are expressed by the HIP ABI below.

**Generation runtime (`engine.Runtime`).** The generation loop drives one
loaded model through this interface:

```go
type Runtime interface {
    Reset() error
    Forward(tokens []int32) ([]float32, error)
    Step(token int32) ([]float32, error)
    Capacity() int
    VocabSize() int
    Close() error
}
```

`Reset` returns an error on a closed runtime or a failed device state reset;
`engine.Generate` and `generateSpeculative` wrap and return a non-nil `Reset`
error before calling `Forward`, never continuing with unreset state.
`engine` owns this interface; `engine/cpu` (the CPU reference runtime) and the
HIP runtime implement it, and `engine.SpeculativeRuntime` extends it with
per-position logits plus snapshot/restore for exact greedy speculative
decoding. Single-request engine loops and `serving.generationTask` share
`engine.TokenEmitter` (`engine.TokenFilter` for serving's stop-string filter)
for stop-token checks, token decoding, `stream.Decoder` output, callback
`ErrStop`/error/cancellation classification, and final flush. The accepted-token
delivery loop is `engine.TokenDelivery`: it applies one checkpoint-before-emit,
stop-token, callback-stop, budget, and cancellation order across the engine MTP
path, the speculative-emission path, the serving MTP decode cycle, and the HIP
`Qwen4Session` callback bridge. `engine.MTPRuntime` is the optional built-in draft surface:
`HasMTP` reports whether the runtime loaded a draft block and `GenerateMTP`
resets, prefills, and runs the greedy MTP loop while delivering accepted tokens
to a callback with per-cycle stop and cancellation checks; `Qwen4Runtime`
implements it, and `engine.Generate` falls back to `SpeculativeRuntime`
prompt-lookup drafting when the block is absent or `SpeculativeOptions.DisableMTP`
is set. The runtime owns model execution state; the engine owns sampling, stop
handling, timings, and text streaming.

**Cancellation and lifecycle error contract.** All `Engine.Generate` paths
(plain decode, prompt-lookup `generateSpeculative`, and MTP `generateMTP`)
return a non-nil error matching `context.Canceled` or `context.DeadlineExceeded`
via `errors.Is` whenever the request `ctx` is cancelled — never `nil` with only
`FinishReason: "cancelled"`. When tokens were already produced, the partial
result (with `FinishReason: "cancelled"` and updated `Text`/`OutputTokens`/timing
stats) is returned alongside `ctx.Err()`; cancellation before prefill returns
`(nil, ctx.Err())`. Callback `ErrStop` only selects a clean `"stop"` finish when
`ctx.Err() == nil`. `cmd/yuuka run` uses `signal.NotifyContext` and maps
`context.Canceled` to an explicit `generation cancelled by user` error so the
process exits non-zero rather than reporting a normal completion.

Scheduler and manager lifecycle (`scheduler.Scheduler`, `serving.Manager`):

- `Scheduler.Run` may be called at most once (later calls return immediately).
  `Scheduler.Close` is idempotent and safe before `Run`: it stops admission,
  finishes queued handles with `ErrClosed`, and closes `Done()` exactly once via
  `doneOnce` (never deadlocking on an unstarted loop).
- `Scheduler.Shutdown(ctx)` cancels queued requests immediately and drains active
  ones until `ctx` expires. On expiry it cancels active request contexts
  non-blockingly (`stopAccepting`) and returns `ctx.Err()` promptly without
  calling blocking `Close`; the `Run` goroutine still runs `finishRun` (task
  `Close`, KV release) in the background and closes `Done()` when finished.
  `Close` after a timed-out `Shutdown` joins that drain.
- `Manager.Start` after `Manager.Close` returns an explicit `"manager is closed"`
  error. `Manager.Close` is safe before `Start` and after a timed-out `Shutdown`,
  and joins `errors.Join` of scheduler and backend close errors.
- `yuuka-server` shuts down `http.Server` and `serving.Manager` concurrently
  under one shared `--shutdown-timeout` budget (default 15s), calls
  `httpServer.Close()` unconditionally as a backstop after `Shutdown` returns,
  joins `serveErr` with bounded fallback, and logs shutdown errors while keeping
  non-signal `ListenAndServe` failures fatal (non-zero exit).

**Serving contracts (`serving.Backend`, `serving.Sequence`).** `serving`
defines the contracts its scheduler consumes:

```go
type Sequence interface {
    Prefill(tokens []int32, final bool) ([]float32, error)
    Decode(token int32) ([]float32, error)
    Snapshot() ([]byte, error)
    Close() error
}

type Backend interface {
    ModelKey() string
    VocabSize() int
    BlockSize() int
    Allocator() *memory.Allocator
    NewSession(table *memory.Table, capacity, position int, state []byte) (Sequence, error)
    CopyBlock(dst, src int) error
    Close() error
}
```

The interfaces are consumer-defined: `serving` owns them, the CPU and HIP
backend adapters implement them, and the scheduler sees no device detail. A
`Sequence` observes cancellation between calls; the manager owns block tables
and prefix-cache references, and `Sequence.Close` releases only per-request
execution resources.

`serving.MTPSequence` is the optional greedy speculative extension:
`MTPAvailable`, incremental `PrefillMTPStep(tokens, final)`, one-cycle
`MTPDecodeCycle(ctx, anchor, limit)`, and `SnapshotMTP()` for the
prompt-boundary draft state (draft position, last prompt token, and pending
target hidden rows) wrapped around the YQ4S session snapshot.
`serving.MTPBackend` reports `MTPAvailable`, `MTPSessionBytes` (the per-session
checkpoint/draft-state device bytes), `MTPPrefixReady(state)` to mark
MTP-carrying prefix entries, and `MTPResumeMutatesLastBlock()` to declare
whether resuming from a cached prefix may write into the last cached position;
`serving.Request.MTP` opts a request in, and
`serving.Options.MTPCheckpointBudgetBytes` bounds the aggregate reserved bytes
before scheduler admission. Non-greedy requests, non-MTP backends, and zero
budgets fail explicitly. MTP prefix lookup accepts only MTP-ready entries,
copies the last cached block when the backend reports that resume mutates it
before writing at position-1, resumes exact and suffix prompts, and misses to
a fresh prefill when the cached entry has no draft sidecar; plain requests
restore the embedded YQ4S state from an MTP entry and ignore the draft fields.

**HIP plan and operator contract.** The Go/HIP seam is the C ABI in
`backend/hip/bridge/yuuka_hip.h`, wrapped by
`backend/hip`. It exports opaque `yuuka_device`, `yuuka_buffer`, `yuuka_stream`,
`yuuka_event`, `yuuka_plan`, and `yuuka_graph` handles, explicit status codes,
and one fixed operator record. The ABI constants the device code also needs
(status codes, dtypes, gate modes, operator flags) live in
`backend/hip/bridge/yuuka_types.h`, which `yuuka_hip.h` includes and the kernel
translation units include instead of the full ABI header:

```c
typedef struct yuuka_op {
    uint32_t code;
    uint32_t flags;
    /* YUUKA_ROUTE_* selector for opcodes whose launch strategy is shared. */
    uint32_t route;
    /* Reserved for pointer alignment; must be zero. */
    uint32_t reserved;
    yuuka_buffer * buf[YUUKA_OP_BUF_SLOTS];
    uint64_t off[YUUKA_OP_BUF_SLOTS];
    uint64_t n[6];
    uint32_t u[4];
    float f[4];
} yuuka_op;
```

Here `YUUKA_OP_BUF_SLOTS = 16`; `sizeof(yuuka_op)` is 352 bytes on 64-bit with
`route` at offset 8 and `reserved` required to be zero at `yuuka_plan_add`. The
definition in `backend/hip/bridge/yuuka_hip.h` is the authoritative source.

The planner appends validated operations to a cached plan and submits the plan
or a step of it; Go never sees C++ objects, and a rejected operation is not
appended. Buffers and events are caller-owned opaque handles with explicit
release; a plan retains every bound buffer slot from `yuuka_plan_add` until
`yuuka_plan_destroy`, and a graph retains every captured slot plus the
`dynamic` buffer until `yuuka_graph_destroy`. A plan's optional side-stream
ranges own only their per-range fork and join events, and the caller supplies
the side stream to the parallel execute and graph-capture calls. The Go wrapper
maps each status to an error and keeps the ABI version check at device open
(`RequiredABI` is bound to `C.YUUKA_HIP_ABI_VERSION`).

**Model and tensor contract.** The model layer exposes typed weight structs
built from GGUF tensor descriptors;
`tensor.DType` and `tensor.Matrix` describe the dtype, block geometry, and byte
range. That is the only tensor metadata the planner and kernels consume. The
model layer must not expose raw packed bytes upward, and device code must not
inspect model metadata.

### 4.1 Interface contracts

These contracts must be explicit in every implementation:

- **Buffer ownership.** Every `Buffer` has one owner. Transfer of ownership and
  the point of release are part of the API, not an implementation detail.
- **Event lifetime.** An event signals completion of work submitted on a
  stream; public completion events may be re-recorded for a new submission and
  plan-owned fork/join events are re-recorded per side-range execution. A
  buffer or scratch region may be reused only after the corresponding event has
  completed. `Wait` is idempotent after completion and may be called more than
  once.
- **Error propagation.** Device errors are returned as Go errors with enough
  context to identify the stage, kernel, and shape. `backend/hip` classifies
  native `yuuka_status` codes into `errors.Is`-compatible sentinels via
  `statusError`/`statusErrorCode`: `YUUKA_ERR_INVALID_ARGUMENT` →
  `hip.ErrInvalidArgument`, `YUUKA_ERR_UNSUPPORTED` → `hip.ErrUnsupported`,
  `YUUKA_ERR_DEVICE` → `hip.ErrDevice`, `YUUKA_ERR_ALLOCATION` →
  `hip.ErrAllocation`, and `YUUKA_ERR_INTERNAL` (or an unknown status) →
  `hip.ErrInternal`, while retaining the operation name, numeric status code,
  and native `yuuka_last_error` text. Go capability prechecks wrap
  `ErrUnsupported` (and malformed shape prechecks wrap `ErrInvalidArgument`)
  instead of returning untyped strings, and dtype capability sets derive from
  shared quant traits or C++ `yuuka_plan_add` rather than hand-written Go
  dtype switches (for example Q8_1 expert prefill checks `MoEDP4A` traits, so
  `IQ2_XS` is accepted alongside `IQ2_XXS`/`IQ2_S`/`IQ3_S`). Allocation failure
  classification (`ErrAllocation`) lets callers distinguish memory pressure
  from device faults when handling eviction or retry. Errors must not cross the C
  ABI as panics or C++ exceptions. HIP `Session` and `Qwen4Session` record a
  sticky `failed` error on submission/completion/transfer failures and join a
  model-stream `Synchronize` so in-flight device work has finished before any
  reuse or close; subsequent public operations return that failure until
  `Reset` (or a successful `Restore` on `Session`) clears it. `Reset` is
  allowed on a failed session, returns an error on a closed session, and
  returns its error through `engine.Runtime.Reset() error` to
  `engine.Generate`/`generateSpeculative`. `Session.Close` holds the model
  lock (`stepMu`), synchronizes the model stream before closing graphs, plans,
  and state buffers, and returns joined close errors; it does not release KV
  block table references (those belong to the serving manager). Position,
  `GraphActive`, and `QSASelection` reads also run under the model lock.
- **qwen4exp session concurrency, PLE gather, and graph state contracts.**
  - `stepMu` remains the model execution/workspace lock (shared activations and
    model stream across sessions are intentionally not half-split). User
    callbacks are never invoked while holding `stepMu`: `MTPDecodeEmit`'s
    `mtpDecodeRunLocked` releases `stepMu` around each `onToken` call (re-locking
    in a `defer` even if the callback panics). On re-lock it checks `s.closed`,
    `s.failed`, and a monotonic `s.stateSeq` (incremented on reset, restore, and
    close) plus `s.position`: read-only reentrant calls (`Position`,
    `SnapshotState`) and even `Close` are safe and never deadlock; a callback
    that resets, restores, or moves the session aborts the loop with an explicit
    error and clears `mtpReady` without setting `s.failed` for a user reset.
  - MTP target checkpoint initialization (`ensureMTPTargetCheckpointLocked`)
    builds the buffer, save plan, and restore plan into local variables and
    commits to `s.mtpCkpt`/`s.mtpSavePlan`/`s.mtpRestorePlan` only when all
    succeed. The completeness check requires all three non-nil; any failure
    closes and untracks partial plans/buffer with `errors.Join` cleanup errors,
    leaving session fields nil so a subsequent call retries cleanly.
  - PLE hashing uses one lazily created bounded worker pool of
    `qwen4PLEWorkers` (8) persistent goroutines owned by each `Qwen4Model`
    (per-model pool, zero per-chunk goroutine spawns, `WaitGroup` barrier before
    returning results so error returns still observe all segment writes). Each
    gather acquires the pool for the model and releases it when done;
    `Qwen4Model.Close` marks the pool closing, waits for every in-flight gather
    reference, closes the task channel, and joins all workers, so no goroutine
    outlives the model and a gather racing close fails explicitly. A worker
    panic is recovered into the batch error slot and the wait group is always
    completed. `Qwen4Session.Prefill`
    runs multi-token PLE CPU gather (`gatherPLEHostPure`) OUTSIDE `stepMu` on
    local history snapshots and caller-local scratch (never mutating
    `s.plePrev`, `s.pleGatherScratch`, or `s.pleRowIDs`); `m.pleReadAdvice` is
    applied under `stepMu`. Upload, submit, event wait/commit, and logit
    download run under `stepMu` with `finishChunk` completing before the lock
    is released again, so model-shared prefill staging buffers are never
    modified by another session while a chunk kernel is still in flight. `Close`
    can acquire `stepMu` during CPU gather and `Prefill` observes `s.closed` on
    re-lock and exits cleanly.
  - Decode graph capture follows `core.GraphPolicy` (`engine/gpu/core/graph.go`):
    `ShouldCapture(decodeSteps)` admits a capture attempt after the minimum
    step count while capture is enabled, unretired, and no graph is installed;
    `NoteCapture(g, err)` installs a successful graph and retires further
    capture, retires immediately on `hip.ErrUnsupported`, or keeps capture
    possible and counts transient failures up to `maxRetries` before retiring
    with the attempt count in the reason; `Retire()` transfers graph ownership
    to the caller for closing; `NoteReplayFailure(err)` retires capture and
    records the fallback reason; `Disable(reason)` drops capture explicitly;
    `Reset()` re-arms capture with a fresh retry budget only when no graph is
    live and `rearmOnReset` is set. `Diagnostics()` reports `Active`,
    `Retired`, `DisabledReason`, `LastErr`, and `Retries`, surfaced by
    `Qwen4Session.GraphDiagnostics()`. The session owns the plan, stream,
    dynamic buffer, graph handle lifetime, and replay; the policy owns only
    the state machine and is serialized by the model lock.
- **Device selection.** The target device is chosen when the backend is
  constructed, not implicitly per operator.
- **Replay validity.** Graph replay must validate buffer addresses, shapes, and
  block-table parameters before reuse, or fall back to normal submission.
- **Idempotent cleanup.** `Close` on a runtime, session, plan, graph, buffer,
  stream, or event destroys native handles at most once. In Go, the first `Close`
  returns any cleanup error from the native destructor and marks the handle
  closed; subsequent `Close` calls return `nil`. Native destructors return
  `YUUKA_OK` or the first cleanup status (preserving its context message) and
  return `YUUKA_OK` for a null handle. Callers must synchronize the relevant
  stream before closing handles whose GPU work may still be pending; closing
  does not implicitly run a full-device synchronization.

### 4.2 Planning model

Planning inspects the model configuration, backend capabilities, quantization
types, and expected batch shapes before any device allocation. It produces a
plan containing:

- weight buffer bindings and device residency;
- kernel choices and their shape signatures;
- scratch and workspace sizes;
- stream and event structure;
- graph-capture candidates, if supported;
- fallback choices for unsupported operations.

Planning happens at load time and whenever a new shape class requires a new
kernel configuration. It must not perform a cgo call per tensor per token. Chunk
geometry is part of the plan identity: a session caches one prefill plan per
distinct chunk length, the final partial chunk has its own plan, and a change in
chunk geometry invalidates the cached plans.

### 4.3 Runtime environment and option policy

`internal/config` is the single pure-Go (no HIP/cgo) parser for production
runtime environment overrides and environment-variable classification.
`config.ParseRuntimeEnv(getenv)` takes an injectable `EnvGetter`
(`os.LookupEnv` signature) so tests supply a map lookup without mutating
process-global state. `OpenQwen4` calls `ParseRuntimeEnv` exactly once at model
`Open` (before any device allocation) and merges the parsed production override
into `Qwen4ExpOptions`; both `yuuka` and `yuuka-server` share the same parser.
Production files under `engine/gpu/core`, `engine/gpu/qwen35`, and
`engine/gpu/qwen4exp` never call `os.Getenv` or `os.LookupEnv` (asserted by
`config.TestEnvClassificationConsistencyAndDocsWhitelist`).

`Qwen4ExpOptions` carries the stable production surface (`PackedHCDown`,
`ReencodePrefillQ8`, `DisablePackedHCDown`, `PrefillFastNumerics`, and
`MTPAdaptiveDepth`) plus a grouped `Tuning Qwen4TuningOptions` section
(`Prefill`, `MoE`, `HC`, `Attention`, and `MTP`). Measurement, A/B comparison,
and diagnostic route overrides live in those tuning groups as programmatic
options; production `OpenQwen4` does not read them from process environment.
Benchmark and diagnostic harnesses set tuning fields directly, or read their
harness-only variables through a test-only helper so production binaries never
consult those variables. `config.ClassifyEnv(name)` maps each recognized
variable to exactly one class (`production`, `test-only`, or `c-side`);
`RuntimeEnvNames`, `TestOnlyEnvNames`, and `CEnvNames` are sorted and disjoint.

`Qwen4ExpOptions.Validate(opts)` runs after the production env merge and calls
the per-group `Validate` methods. It rejects conflicting combinations
explicitly rather than letting one boolean win implicitly: `ExpertRoute`
non-Auto with `ForceMoEQ8`/`ForceF32Grouped`, `PackedHCDown` with
`DisablePackedHCDown`, `VerifySelected` with `DisableVerifySelected`, invalid
`DenseTile`/`DenseThreads` values, negative `RowLimit`, and out-of-range
router-order, MMQ, or MoE schedule selectors.

Truth and merge rules:

- The remaining production boolean switch (`YUUKA_QWEN4_MTP_ADAPTIVE`) enables
  only on exact `"1"` (never `!= ""`, `"true"`, or `"2"`).
- Merge precedence: production boolean overrides OR with programmatic options
  (environment never clears a programmatic `true`).

Production runtime env whitelist (1 variable, parsed at `OpenQwen4` and working
in `yuuka` and `yuuka-server` binaries):

| Env variable | Target setting / meaning |
| --- | --- |
| `YUUKA_QWEN4_MTP_ADAPTIVE` | `Qwen4ExpOptions.MTPAdaptiveDepth` (exact `"1"`); effective on the CLI/engine loop and the server serving cycle path, where the request `MaxDraft` is a ceiling |

The former measurement/A-B runtime variables (the previous 38-variable
whitelist) are retired from production parsing. The complete test-only catalog
(66 entries) is owned by `internal/config/config.go` and returned by
`config.TestOnlyEnvNames()`; it contains the retired measurement variables
(for example `YUUKA_QWEN4_MOE_DIAG`) and the diagnostic switches,
and `_test.go` benchmark/diagnostic harnesses read it only through test-only
helpers. All `YUUKA_TEST_*` variables are test-only by convention
(`config.IsTestOnlyEnvName`). The meta-test in `internal/config` verifies every
quoted `YUUKA_QWEN4_*`/`YUUKA_TEST_*` token in `_test.go` and every full token
in this document, `AGENTS.md`, and kernels/serving/testing docs is classified
in exactly one class, and that lists are sorted and disjoint.

All four former C-side `getenv` variables are retired from native code
(`CEnvNames()` returns empty), and C++/HIP kernel and bridge production sources
contain **zero** `getenv` calls (enforced by
`tests/kernelpolicy.TestNoGetenvInKernelOrBridgeProduction`). Their override
values are now `Qwen4ExpOptions.Tuning` fields:
`Qwen4ExpOptions.Tuning.Prefill.DisableGDNRowPair`,
`Qwen4ExpOptions.Tuning.Prefill.DisableDenseLargeRaster`,
`Qwen4ExpOptions.Tuning.MoE.RouterOrder`, and
`Qwen4ExpOptions.Tuning.Prefill.MMQDirectTileJ`.

## 5. Execution model

```text
Open and validate GGUF
        |
Build tokenizer, model config, weight descriptors
        |
Build plan (kernel selection, scratch, residency)
        |
Allocate weights, activation scratch, KV pool, recurrent state
        |
Prefill: prompt chunks -> attention + GEMM -> KV writes
        |
Decode loop: quantized GEMV + paged attention -> logits -> host sampling
        |
Stream tokens / finish / release request resources
```

Key rules:

1. GGUF data is validated before any device allocation.
2. Backbone weights are uploaded once and stay resident for the model lifetime.
3. Prefill and decode share the KV cache but use different operator families:
   prefill runs chunked batched plans, decode runs single-token quantized GEMV
   with per-head attention. Sampling runs on the host over the logits each step
   returns.
4. Sampling policy is a property of the request, not of the device path. A
   future device sampling kernel must fit behind the same interface.
5. Request cancellation releases KV blocks and scratch through the scheduler and
   memory manager, not through ad hoc frees in the API layer. Each request table
   is released exactly once, whether the request completed, was cancelled, or
   failed.
6. The CPU reference path is deliberately simple: it walks the prompt one token
   at a time through the same operators, KV cache, and recurrent-state
   interfaces, so it stays an independent correctness oracle rather than a
   second optimized implementation.

The `qwen4exp` HIP runtime has separate chunked prefill and single-token
decode plans. A last-logit prefill can stop after the final layer writes its
paged keys and values, then run the rest of that layer only for the final
token when logits are requested. Prefill stages packed PLE rows for each
chunk, and decode stages one token before direct submission or graph replay.
The session commits token history and position after device completion.
Replay waits on the stream, so a rejected graph launch can retry through the
direct plan and a failure after submission requires state recovery.

The `qwen4exp` adapter executes the text trunk and binds the trailing MTP
draft head. When `qwen4exp.nextn_predict_layers` is nonzero the adapter binds
the draft block's layer, the `nextn` projections, and the head
hyper-connection, but the text runtime does not execute them: they contribute
no layer state, no KV pages, and no planned operations on the text path, and
the reported topology and memory budget cover the trunk. The HIP runtime
uploads the draft block and exposes a single-row MTP draft step with its own
KV and indexer track for speculative decode. Prompt-side draft KV is built by a
batched prefill plan (`HC_CONCAT` interleaves the normalized token embedding
and shifted target hidden rows, then `eh_proj`, the attention hyper-connection
mix, and the K/V/indexer-key writes run per row block); the draft queries,
attention output, FFN, MoE, and head are skipped because prefill discards them.
The runtime also runs an MTP speculative decode loop used by the engine and
benchmark. `Qwen4Runtime` implements `engine.MTPRuntime`, so single-request
`engine.Generate` with `GenerateOptions.Speculative` drafts with the MTP block
and falls back to prompt-lookup drafting only when the block is absent or
`SpeculativeOptions.DisableMTP` is set. The verify block pairs the shared-expert
SwiGLU and beta/alpha projections with the packed-span multi-row pair, and
`Qwen4ExpOptions.MTPAdaptiveDepth` chooses the draft depth from the acceptance history
and measured cycle wall time, probing depth 2 at long contexts with low
depth-3 acceptance. With `Options.EnableGraph`, the draft step is captured as a
second per-session graph that reads the device token/position slots and runs the
ABI 36 `DYNAMIC_ADVANCE` op after its argmax, so a draft chain of any depth
replays without host position arguments; capture or first-launch failure retires
the graph and falls back to the plain draft plans. The post-verification draft
state matches a fresh prompt replay (position `base.pos + len(emit) - 1` and the
preceding target hidden row). The serving manager/backend expose the opt-in
per-request MTP contract and checkpoint budget described above, so the
continuous scheduler runs one verification band per decode opportunity for
greedy MTP requests while interleaving other sequences; non-MTP requests keep
one-token decode. The `mmproj` vision projector remains outside the runtime.

One `qwen4exp` prefill submission covers at most `qwen4FastPrefillRowCap`
rows, which is 2048 on gfx1151. Any plan with at least
`qwen4FastPrefillMinRows` rows (128) takes the fast route, the quantized
multi-row routes that the diverse-criteria gate accepts; standalone shorter
plans, including a standalone short prompt, keep the arithmetic of the 16-row
submission, whose row cap stays at `qwen4PrefillRowCap` (128). A final tail of
16..127 rows after a fast prefix takes the lower-row fast tail route unless
`Qwen4ExpOptions.Tuning.Prefill.DisableTailFast` (or its test-only harness
env) selects the tier-1 tail. The fast route drifts from
the FP32 reference on the checkpoints measured so far, so it is gated on
numerics rather than on bitwise equality, and `--prefill-exact` (or
`Qwen4ExpOptions.PrefillFastNumerics` left false) keeps the tier-1 route for A/B and
parity runs. Within the fast route, ABI 42's W8A8 blocked Q8_0 WMMA kernel
consumes tiled Q8 activations from the HC, SwiGLU, and quantize producers for
eligible Q8_0 dense projections, with a fused scaled-SiLU F16 epilogue for the
hyper-connection down projection and an F16-input up/read-mix; the shared Q8_0
pair keeps the legacy direct tiled down consumer because W8A8 measured slower
on that shape. `Qwen4ExpOptions.Tuning.Prefill.DisableW8A8` keeps the P2.4
row-major/direct route for A/B measurement.
`Qwen4ExpOptions.Tuning.Prefill.RowLimit` overrides the cap for measurement,
with `qwen4MaxPrefillChunk` (16384) as the qwen4exp ceiling; measurement plans
set it programmatically rather than through production env. On gfx1151 the fast route also overlaps the
Q8_0 shared-expert gate/up and down projections with the routed experts of the
same layer on a model-owned side stream (ABI 49 plan ranges, joined before the
reduce), while the subIn quantization stays on the main stream; the schedule
is bit-identical to the serial plan and
`Qwen4ExpOptions.Tuning.MoE.DisableSharedExpertOverlap` restores the serial
order. On the
gfx1151 fast route the beta/alpha paired projection also defaults to ABI 50's
`YUUKA_ROUTE_PREFILL_PAIR_WIDE` (route 1): the 64-output wide kernel computes
32 channels of both matrices per wave, shares one activation operand across
four WMMA accumulators, keeps panel-local accumulators, and packs generic
decoded weight spans directly into the WMMA operand layout; route 0 remains
the short-Q8_0 and A/B arm, and
`Qwen4ExpOptions.Tuning.Prefill.DisablePairWide` selects it. Both routes are bit-identical.
When the fused routed-expert reduce is active, the down rows default to F16
(`YUUKA_OP_FLAG_MOE_OUT_F16`) so the reduce's vectorized half-read path reads
eight columns per lane through a 16-byte nontemporal load; the F16 rows are
the round-to-nearest image of the FP32 rows, so this route is not bit-identical
but repeated prefill is exact and the fast-route numerics gate records the
rounding; `Qwen4ExpOptions.Tuning.MoE.DisableMoEOutF16` keeps FP32 rows for A/B. The
production prefill row default stays at 2048 because 4096, 8192, and
14208-row submissions measured slower per token at depth 8192 and 32768.
Growing a chunk clamps to the ceiling and checks the incremental
UMA budget at resize (available memory minus a reserve capped at 2 GiB, and
device total); shrinking is allowed down to the single-row release, and every
resize advances the prefill generation so the session rebuilds and reuses its
cached slot and tail plans. The final layer of the last chunk still crops its
feed-forward network to the single row that can reach the returned logits,
while its sequence mixer runs over the whole chunk. Chunk `i` runs on staging
slot `i%2`: the next chunk's per-layer embedding rows and tokens are gathered
and uploaded into the other slot while the device executes chunk `i`, and the
wait for chunk `i` happens before the next submission.

## 6. Go and HIP boundary

Go must not make a fine-grained cgo call for every tensor operation. The
boundary is designed around planned, batched submission:

```text
Go builds/caches the plan
        |
Go submits a batch or decode step
        |
C ABI shim -> HIP stream/graph -> GPU kernels
        |
Event -> Go completion -> sampling/streaming
```

### 6.1 ABI rules

Current ABI version is **57** (`YUUKA_HIP_ABI_VERSION` in
`backend/hip/bridge/yuuka_hip.h`). Historical ABI changes from earlier
versions (including the retired ABI 51 variant opcodes and per-version feature
introductions) are archived in [abi-changelog.md](abi-changelog.md); the rules
and table below describe only the current contract.

A plan names every measured decision: `GEMM` `u[1]` carries the implementation
(`YUUKA_GEMM_PATH_F32` for F32 weights, `YUUKA_GEMM_PATH_BF16` for BF16
weights, `YUUKA_GEMM_PATH_WMMA` otherwise) and `yuuka_plan_add` rejects
`YUUKA_GEMM_PATH_AUTO`; the planner resolves it in `engine/gpu/route`
(`SelectGemmPath`) and passes the concrete path to the backend builder. On the
F32 path `u[2]` carries the kernel form (`YUUKA_F32_SCHEDULE_SCALAR`, the two
64x64 tile grid orders, or the wide 104x256 tile) and 0 is rejected; the
planner resolves it through `SelectF32RouterSchedule` (with the backend keeping
only the structural 16-byte alignment fallback), and `yuuka_plan_add` enforces
the router cell, its row bounds, and the alignment of the tile forms. On the
wide F16 path `u[2]` is the channel tile and `u[3]` the wave layout, both
explicit; the planner resolves them through `SelectWideF16Tile` and
`SelectWideF16Threads` and the backend requires both values. A path that does
not read `u[2]`/`u[3]` requires them to be zero.

**C boundary, layout, and metadata single source:**

- Compile HIP/C++ into a standalone shared library with a stable C ABI.
- Expose opaque handles and explicit status codes. Do not expose C++ objects,
  templates, or STL types to Go. `libyuuka_hip.so` exports only `yuuka_*` entry
  points: hidden visibility on all target sources plus the linker version
  script `backend/hip/bridge/yuuka_hip.map` hides C++ launchers and HIP-emitted
  kernel-handle and registration data objects.
- Version the ABI and reject incompatible libraries at startup. Go
  `RequiredABI` is `uint32(C.YUUKA_HIP_ABI_VERSION)` (never a hand-written
  literal). Fallible C entry points return `yuuka_status` with error detail via
  `yuuka_last_error()` (simple query getters return their scalar values per
  header); no C++ exception crosses the boundary.

- `yuuka_op` has fixed 64-bit layout: `sizeof(yuuka_op)` is **352 bytes**,
  `route` at offset **8**, `YUUKA_OP_BUF_SLOTS = 16`, and fields `code`,
  `flags`, `route`, `reserved`, `buf[16]`, `off[16]`, `n[6]`, `u[4]`, `f[4]`
  (compile-time `static_assert` on `sizeof`/`offsetof` in
  `bridge_schema_asserts.cpp`). The
  struct definition in §4 and header comments are descriptive; the header is
  authoritative.
- Opcode, route, short-name, base buffer-role, and capture metadata live in one
  source file, `backend/hip/bridge/ops.def`. C++ expands it with X-macros into
  `constexpr OpDesc kOpDesc[]` (`bridge_schema_asserts.cpp`), which carries
  `code` and is
  checked at compile time by `static_assert` (slot index == `code` for every
  row, null `validate`/`dispatch` pairs for unassigned slot 0 and retired holes,
  paired non-null pointers for active rows). Per-op parameter schemas are
  declared in the same file with `YUUKA_OP_FIELDS` and `YUUKA_ROUTE_FIELDS`
  (named `n[]`/`u[]`/`f[]` descriptors and route overrides); `ops.def` is the
  single source for opcode numbers, roles, capture policies, and field
  schemas. Go constants, route constants, `OpFlagTail`, name tables, role
  tables, field-index constants, and base/route parameter schema tables are
  generated into the cgo-free `backend/hip/opinfo/opinfo_gen.go` (requires
  `-tags hip`) by
  `scripts/gen_opinfo.py` (`--check` verifies freshness) with numeric opcode
  and route constants emitted from `ops.def`/`yuuka_hip.h` and retired holes
  mapped to `unknown` with zero roles. The same generator emits the typed op
  specs into `backend/hip/op_spec_gen.go`, C enum bindings with compile-time
  parity assertions against `opinfo` into `backend/hip/opinfo_cgo_gen.go`, and
  the native schema descriptor header
  `backend/hip/bridge/op_schema_gen.h`; `bridge_schema_asserts.cpp` includes the
  header and runs compile-time `op_field_schema_checks` (slot bounds, schema
  counts, active-row coverage, unique route overrides) beside the `kOpDesc`
  assertions.
  Quantization route traits live separately in `quant_traits.def` ->
  `backend/hip/route/quant_traits_gen.go` (`gen_quant_traits.py`). The pure-Go
  `tests/opbindings` parity tests cross-check `ops.def`, `quant_traits.def`,
  header enums, generated Go tables and schema constants, and C++ static
  assertions without requiring cgo; `backend/hip` tests exercise the compiled
  Go schema metadata against the active opcode set.

**Plan construction and validation contract (`yuuka_plan_add`):**

- `yuuka_plan_add` rejects a null plan or op and non-zero `op.reserved` with
  `YUUKA_ERR_INVALID_ARGUMENT`; it rejects unknown, unassigned, or retired hole
  codes (`desc.validate == nullptr`) with `YUUKA_ERR_UNSUPPORTED` and an
  `unknown op code` message. `YUUKA_OP_FLAG_HC_PACKED_INPUT` is accepted only
  on `GEMM`. A rejected operation is **never appended** to the plan.
- Non-zero `op.route` selects a route belonging to the base `code` (base
  `route == 0` selects the base route; a route id that is not valid for that
  base opcode fails its route validator with an explicit error). Validators
  (`kOpDesc[code].validate(op, gfx1151)`) check required buffer handles,
  dimensions, dtype/quantization alignment, `off[i]` byte spans against buffer
  sizes (overflow-checked), alignment, and slot overlap/in-place rules.
  Buffer `Roles` in `ops.def` (`R0..R2` per base and per route) are exported to
  Go `OpInfo.Roles` as planner metadata; native validators enforce the actual
  per-slot pointer/span/writability preconditions rather than trusting a label.
- Valid kernel launch parameters and device pointers stay inside the backend;
  Go sees only opaque handles, validated plan records, and typed builders.
- Wide fused Go plan builders take typed `Args` structs rather than positional
  buffer and `offsets [N]uint64` arrays: `HCWriteNormQuantArgs`
  (`AddHCWriteNormQuantQ8`), `HCUpReadMixArgs` (`AddHCUpReadMixQ8`), and
  `MoEReduceHCCombineArgs` (`AddMoEReduceHCCombineQ8`) pair every operand as a
  named `hip.BufferSlot{Buf, Off}` and select variants with enums
  (`Q8ActivationLayout`, `HCRestageMode`, `HCUpReadMixInput`,
  `MoEExpertRowFormat`, and `HCMixVariant` routes).
- Plan shadow consistency and field bounds: when `yuuka_plan_add` backfills
  `YUUKA_OP_FLAG_HC_PACKED_INPUT` onto the preceding producer op, Go `Plan.add`
  mirrors that flag into `p.ops[n-2].Flags` after a successful append so
  `Plan.Ops()` matches the flags the native plan executes; `Plan.Close` clears
  `p.ops` and parallel-range shadow state. Field bounds come from the schema
  instead of a length check: a generated op spec writes only the `n`/`u`/`f`
  positions its row declares, so the positional slice helpers (`setOpFields`,
  `addBufferSlots`, `addWithBuffers`) and their length check are retired.
- Kernel launcher policy boundary: `.hip` kernels and bridge production
  sources read **zero** environment variables (`tests/kernelpolicy` static
  gate), and every launch receives explicit variant, tile, split-count, and
  order parameters. Former C-side overrides and measured schedules are
  validated by `yuuka_plan_add` in explicit plan fields:
  F32 `GEMM` `u[2]` explicit kernel form (`1` scalar, `2` 64x64 row-major,
  `3` 64x64 column-major, `4` wide 104x256; the planner resolves the measured
  row cutoff and any diagnostic order override into that form before planning;
  `u[3]=0`); plain
  non-epilogue wide F16 `GEMM` `n[3]` dense large-raster opt-out (`0` or `1`,
  and `0` on fused SSM conv and other paths); MMQ `GEMM` `n[3]` explicit direct
  layout (`0` or `1`), `u[2]` explicit direct tile-J (`32` or `64`), and `u[3]`
  explicit channel-group swizzle (`0` or `1`); `RECURRENT_CHUNK` `u[2]` GDN K4
  row-pair opt-out (`0` allow, `1` disable; `u[3]=0`); non-fused MMQ
  `MOE_GATE_UP` `u[2]` direct-all schedule (`0` flat, `1` direct-all; `u[3]=0`,
  ignored on fused `SWIGLU_Q8` which always passes `0`). Paged prefill
  attention split counts are written as explicit `PREFILL_SPLIT_*` flags where
  flag value `0` is the single-pass route, not an automatic policy lookup.
  Measured shape tables and route predicates live only in Go
  `engine/gpu/route` (`SelectPrefillPath`, `SelectGemmPath`,
  `SelectDecodeGemvPath`, `SelectLMHeadPath`, `SelectWideF16Tile`,
  `SelectF32RouterSchedule`, `SelectMoEPrefillPath*`, `SelectMoEMMQDirectAll`,
  `MMQDirectShape`, `SelectMMQDirectTileJ`, `SelectMMQDirectSwizzle`,
  `DenseF16ShapeEligible`, `MoEF16AutoEligible`, `AttentionPrefillSplitCount`,
  and the WMMA/BLAS attention predicates); `backend/hip/route` keeps only the
  dtype capability traits, structural plan-field vocabulary, and packed-HC
  capability table. C++ dispatch never evaluates a measured table. `position`
  in the `.hip` attention launcher is used only for KV window addressing, never
  for kernel variant choice.

**Graph capture eligibility (evaluated by `op_is_graph_capturable` in `bridge_graph.cpp`):**

- The `CapturePolicy` column in `ops.def` is the base capture policy:
  `Replay` allows graph capture; `Never` never captures; `QSARow1` captures
  only when query rows == 1; `Route` delegates to
  `route_is_graph_capturable(op)` for the selected route. Even for `Replay`
  base rows, `GEMM` is non-capturable when it carries
  `YUUKA_OP_FLAG_ATTN_NORM_ROPE` or `YUUKA_OP_FLAG_ATTN_KV_STORE` (epilogues read
  the execution position without a dynamic-parameter kernel form) or uses the
  rocBLAS route (`op.u[1] == YUUKA_GEMM_PATH_BLAS`); attention epilogues and
  other position-dependent ops therefore run via non-captured execution or
  dedicated device position ops such as `DYNAMIC_ADVANCE` (§6.2).

**Active base opcodes and base buffer roles (generated from `ops.def`; verified by `scripts/check_doc_consistency.py`):**

Route 0 is always the base opcode's default route. Non-zero routes are listed
with their `op.route` numeric value and `ops.def` short name; full C route
constant names (`YUUKA_ROUTE_*`) are defined in `yuuka_hip.h` and mirrored as
`Route*` Go constants.

| Code | Base opcode | Non-zero routes (`route` value: short name) | Capture policy | Base `buf[0..2]` roles |
| ---: | --- | --- | --- | --- |
| 1 | `"gemv"` (`YUUKA_OP_GEMV`) | 1: `gemv_batch` | `Replay` | weight, activation, output |
| 2 | `"rmsnorm"` (`YUUKA_OP_RMSNORM`) | 1: `rmsnorm_batch` | `Replay` | activation, weight, output |
| 3 | `"l2norm"` (`YUUKA_OP_L2NORM`) | — (route 0 only) | `Replay` | activation, none, output |
| 4 | `"gated_rmsnorm"` (`YUUKA_OP_GATED_RMSNORM`) | — (route 0 only) | `Replay` | activation, weight, activation |
| 5 | `"rope"` (`YUUKA_OP_ROPE`) | 1: `rope_batch` | `Route` | accumulator, none, none |
| 6 | `"attention"` (`YUUKA_OP_ATTENTION`) | 1: `attention_paged` | `Route` | activation, activation, activation |
| 7 | `"conv1d"` (`YUUKA_OP_CONV1D`) | — (route 0 only) | `Replay` | state, weight, activation |
| 8 | `"gdn"` (`YUUKA_OP_GDN`) | — (route 0 only) | `Replay` | state, activation, activation |
| 9 | `"silu_mul"` (`YUUKA_OP_SILU_MUL`) | — (route 0 only) | `Replay` | activation, activation, output |
| 10 | `"add"` (`YUUKA_OP_ADD`) | — (route 0 only) | `Replay` | accumulator, activation, none |
| 11 | `"copy"` (`YUUKA_OP_COPY`) | — (route 0 only) | `Replay` | output, activation, none |
| 12 | `"scale"` (`YUUKA_OP_SCALE`) | — (route 0 only) | `Replay` | accumulator, none, none |
| 13 | `"embedding"` (`YUUKA_OP_EMBEDDING`) | 1: `embedding_batch` | `Replay` | weight, output, none |
| 14 | `"kv_write"` (`YUUKA_OP_KV_WRITE`) | 1: `kv_write_batch`<br>2: `kv_write_paged`<br>3: `kv_write_batch_paged` | `Route` | activation, activation, pool |
| 15 | `"rmsnorm_heads"` (`YUUKA_OP_RMSNORM_HEADS`) | 1: `rmsnorm_heads_batch` | `Replay` | activation, weight, output |
| 16 | `"gemm"` (`YUUKA_OP_GEMM`) | 1: `gemm_f16_legacy` | `Replay` | weight, activation, output |
| 22 | `"attention_prefill"` (`YUUKA_OP_ATTENTION_PREFILL`) | 1: `attention_prefill_paged` | `Never` | activation, pool, pool |
| 23 | `"recurrent_chunk"` (`YUUKA_OP_RECURRENT_CHUNK`) | 1: `recurrent_chunk_rowsplit` | `Replay` | state, state, activation |
| 25 | `"cast_f16"` (`YUUKA_OP_CAST_F16`) | — (route 0 only) | `Replay` | activation, output, none |
| 30 | `"moe_route"` (`YUUKA_OP_MOE_ROUTE`) | 1: `moe_route_selected` | `Replay` | activation, control, output |
| 31 | `"moe_gate_up"` (`YUUKA_OP_MOE_GATE_UP`) | 1: `moe_gate_up_grouped_ws`<br>2: `moe_gate_up_q8`<br>3: `moe_gate_up_mmq`<br>4: `moe_gate_up_f16`<br>5: `moe_gate_up_selected` | `Replay` | activation, weight, weight |
| 32 | `"moe_down"` (`YUUKA_OP_MOE_DOWN`) | 1: `moe_down_grouped_ws`<br>2: `moe_down_q8`<br>3: `moe_down_mmq`<br>4: `moe_down_f16`<br>5: `moe_down_selected` | `Replay` | activation, weight, control |
| 33 | `"moe_reduce_add"` (`YUUKA_OP_MOE_REDUCE_ADD`) | — (route 0 only) | `Replay` | accumulator, output, weight |
| 34 | `"gemm_swiglu"` (`YUUKA_OP_GEMM_SWIGLU`) | — (route 0 only) | `Replay` | weight, weight, activation |
| 35 | `"dequant_f16"` (`YUUKA_OP_DEQUANT_F16`) | — (route 0 only) | `Replay` | activation, output, none |
| 36 | `"quant_q8_1"` (`YUUKA_OP_QUANT_Q8_1`) | — (route 0 only) | `Replay` | activation, output, output |
| 37 | `"lm_head"` (`YUUKA_OP_LM_HEAD`) | 1: `lm_head_ws` | `Replay` | weight, activation, output |
| 38 | `"gemv_q8_1"` (`YUUKA_OP_GEMV_Q8_1`) | — (route 0 only) | `Replay` | weight, activation, scratch |
| 39 | `"recurrent_token"` (`YUUKA_OP_RECURRENT_TOKEN`) | — (route 0 only) | `Replay` | state, activation, activation |
| 40 | `"conv_l2norm"` (`YUUKA_OP_CONV_L2NORM`) | — (route 0 only) | `Replay` | state, weight, activation |
| 41 | `"gemv_residual"` (`YUUKA_OP_GEMV_RESIDUAL`) | — (route 0 only) | `Replay` | weight, activation, output |
| 42 | `"gemv_pair"` (`YUUKA_OP_GEMV_PAIR`) | — (route 0 only) | `Replay` | weight, weight, activation |
| 43 | `"silu_mul_quant_q8_1"` (`YUUKA_OP_SILU_MUL_QUANT_Q8_1`) | — (route 0 only) | `Replay` | activation, activation, output |
| 46 | `"moe_shared_add"` (`YUUKA_OP_MOE_SHARED_ADD`) | — (route 0 only) | `Replay` | accumulator, activation, weight |
| 52 | `"prefill_q8_0_pair"` (`YUUKA_OP_PREFILL_Q8_0_PAIR`) | 1: `prefill_q8_0_pair_wide` | `Replay` | weight, weight, activation |
| 53 | `"hc_replicate"` (`YUUKA_OP_HC_REPLICATE`) | — (route 0 only) | `Replay` | activation, output, none |
| 54 | `"hc_norm"` (`YUUKA_OP_HC_NORM`) | — (route 0 only) | `Replay` | activation, weight, output |
| 55 | `"hc_scale_silu"` (`YUUKA_OP_HC_SCALE_SILU`) | — (route 0 only) | `Replay` | accumulator, none, none |
| 56 | `"hc_read_mix"` (`YUUKA_OP_HC_READ_MIX`) | — (route 0 only) | `Replay` | activation, activation, output |
| 57 | `"hc_write_combine"` (`YUUKA_OP_HC_WRITE_COMBINE`) | — (route 0 only) | `Replay` | accumulator, activation, activation |
| 58 | `"ple_dequant"` (`YUUKA_OP_PLE_DEQUANT`) | — (route 0 only) | `Replay` | weight, output, none |
| 59 | `"ple_gate_mul"` (`YUUKA_OP_PLE_GATE_MUL`) | — (route 0 only) | `Replay` | activation, activation, activation |
| 60 | `"ple_conv_add"` (`YUUKA_OP_PLE_CONV_ADD`) | — (route 0 only) | `Replay` | accumulator, activation, activation |
| 61 | `"qsa_indexer_write"` (`YUUKA_OP_QSA_INDEXER_WRITE`) | — (route 0 only) | `QSARow1` | activation, weight, state |
| 62 | `"qsa_select"` (`YUUKA_OP_QSA_SELECT`) | — (route 0 only) | `QSARow1` | activation, pool, table |
| 63 | `"qsa_attention"` (`YUUKA_OP_QSA_ATTENTION`) | 1: `qsa_attention_legacy`<br>2: `qsa_attention_pipe_unsplit` | `QSARow1` | activation, pool, pool |
| 64 | `"cast_bf16"` (`YUUKA_OP_CAST_BF16`) | — (route 0 only) | `Replay` | activation, output, none |
| 65 | `"hc_write_norm"` (`YUUKA_OP_HC_WRITE_NORM`) | — (route 0 only) | `Replay` | accumulator, activation, activation |
| 66 | `"hc_up_read_mix"` (`YUUKA_OP_HC_UP_READ_MIX`) | — (route 0 only) | `Replay` | weight, activation, activation |
| 70 | `"argmax"` (`YUUKA_OP_ARGMAX`) | — (route 0 only) | `Replay` | activation, output, output |
| 73 | `"hc_up_read_mix_q8"` (`YUUKA_OP_HC_UP_READ_MIX_Q8`) | 1: `hc_up_read_mix_q8_legacy` | `Replay` | output, activation, weight |
| 74 | `"hc_norm_quant_q8"` (`YUUKA_OP_HC_NORM_QUANT_Q8`) | — (route 0 only) | `Replay` | activation, weight, weight |
| 75 | `"moe_reduce_hc_combine_q8"` (`YUUKA_OP_MOE_REDUCE_HC_COMBINE_Q8`) | — (route 0 only) | `Replay` | accumulator, activation, control |
| 76 | `"hc_concat"` (`YUUKA_OP_HC_CONCAT`) | — (route 0 only) | `Replay` | activation, activation, output |
| 77 | `"dynamic_advance"` (`YUUKA_OP_DYNAMIC_ADVANCE`) | — (route 0 only) | `Replay` | none, none, none |
| 78 | `"hc_write_norm_quant_q8"` (`YUUKA_OP_HC_WRITE_NORM_QUANT_Q8`) | — (route 0 only) | `Replay` | accumulator, activation, activation |
| 79 | `"gemm_swiglu_q8_tiled"` (`YUUKA_OP_GEMM_SWIGLU_Q8_TILED`) | — (route 0 only) | `Replay` | weight, weight, activation |

**Op parameter schema (generated from `ops.def`; verified by
`scripts/check_doc_consistency.py`):**

Base schema rows list the used `n[]`, `u[]`, and `f[]` positions in order as
`name:type` descriptors. Route overrides replace the base row for that
`(opcode, route)` pair; routes without an override use the base schema. The
`Declared flags` column lists the `YUUKA_OP_FLAG_*` names the row accepts, as
declared in `ops.def`; `yuuka_plan_add` rejects every other bit once the
validator ran, and a route without its own flag row inherits the base row.
The `Declared slots` column lists the buffer slots the row's dispatcher path
touches as `slot:mode`, where `mode` is `ro` (read only) or `rw` (read and
written); a slot the pair does not touch is omitted. The declaration is the
authority for which slots exist and how they are accessed, and
`scripts/check_slot_coverage.py` fails when it disagrees with the dispatcher
path. `yuuka_plan_add` rejects a buffer bound in a slot the row does not
declare, so a binding nothing reads can no longer enter a plan; a declared slot
may stay unbound, because ops.def does not declare which slots are optional.
`scripts/check_builder_fields.py` applies the same rule to the Go builders.
`yuuka_plan_add` rejects a route the row set does not declare for the opcode, so
a route row on another opcode cannot make the route legal here, and the builder
gate fails a builder that names a route constant without a declared row. Slot
roles stay on the first three slots (`buf[0..2]` roles above).

A row may also declare per-field encoding attributes for the fields it declares:
`min`, `max`, `sentinel`, and `required`. `min` and `max` are inclusive bounds
on the field value, `sentinel` is the value that means the field is not set and
is exempt from the bounds, and `required` rejects that sentinel. A field without
attributes stays unconstrained, and a route row replaces the base attributes
exactly as it replaces the base fields. The rules live in
`backend/hip/bridge/op_field_attrs.h`, and `yuuka_plan_add` applies them after
the validator ran, so a validator keeps its own status and message while a
field it reads and never constrains can no longer carry a value outside the
declared range. A bounded `f[]` field also rejects a NaN and an infinity. Most
declared bounds are backstops derived from a guard the validator already
enforces; a bound that is conjoined with another condition, or that sits inside
a branch, constrains one shape rather than the field and is deliberately not
declared. `scripts/check_field_attrs.py` keeps the declaration honest: it reads
the same validator guards and fails when a field the validator rejects for a
value carries no attribute that rejects that value, so a new guard cannot land
without its schema bound.

Every builder constructs its operation through the generated op spec of its
`(opcode, route)` row plus `Plan.AddOp`, the single adder: the spec carries the
schema fields by name, the slots as `BufferSlot` values, and the flag bits.
`AddOp` rejects a spec that sets a flag bit its row does not declare or binds a
buffer to a slot the row does not declare, so a typed caller cannot plan an
operation the schema does not describe; pointer, span, alignment, and shape
checks stay in the native validator. Every base row and every declared route
row has a spec, and no builder in `backend/hip` assembles a positional op
record; `scripts/check_builder_fields.py` stays in the gate set as a regression
guard for a future hand-written builder.

| Code | Base opcode | `n[]` fields | `u[]` fields | `f[]` fields | Declared flags | Declared slots |
| ---: | --- | --- | --- | --- | --- | --- |
| 1 | `gemv` | `n_in:u64`, `n_out:u64` | `dtype:dtype` | — | `TAIL` | `0:ro`, `1:ro`, `2:rw` |
| 2 | `rmsnorm` | `cols:u64` | — | `eps:f32` | `TAIL` | `0:ro`, `1:ro`, `2:rw` |
| 3 | `l2norm` | `heads:u64`, `size:u64`, `stride:u64` | — | `eps:f32`, `extra_scale:f32` | `TAIL` | `0:ro`, `2:rw` |
| 4 | `gated_rmsnorm` | `size:u64`, `heads:u64`, `stride:u64` | `gate_mode:u32` | `eps:f32` | `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:rw` |
| 5 | `rope` | `heads:u64`, `stride:u64`, `head_dim:u64`, `rot_dim:u64` | — | `rope_base:f32` | `TAIL` | `0:rw` |
| 6 | `attention` | `kv_heads:u64`, `heads:u64`, `head_dim:u64`, `kv_dim:u64` | `capacity:u32` | `scale:f32` | `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:rw`, `4:rw` |
| 7 | `conv1d` | `channels:u64`, `kernel:u64` | — | — | `TAIL` | `0:rw`, `1:ro`, `2:ro`, `3:rw` |
| 8 | `gdn` | `groups:u64`, `heads:u64`, `state_size:u64` | — | — | `TAIL` | `0:rw`, `1:ro`, `2:ro`, `3:ro`, `4:ro`, `5:ro`, `6:ro`, `7:ro`, `8:rw` |
| 9 | `silu_mul` | `elements:u64` | — | — | `SILU_OUT_F16`, `TAIL` | `0:ro`, `1:ro`, `2:rw` |
| 10 | `add` | `elements:u64` | — | — | `TAIL` | `0:rw`, `1:ro` |
| 11 | `copy` | `elements:u64` | — | — | `TAIL` | `0:rw`, `1:ro` |
| 12 | `scale` | `elements:u64` | — | `scale:f32` | `TAIL` | `0:rw` |
| 13 | `embedding` | `cols:u64`, `row_bytes:u64` | `dtype:dtype` | — | `TAIL` | `0:ro`, `1:rw` |
| 14 | `kv_write` | `kv_dim:u64` | — | — | `TAIL` | `0:ro`, `1:ro`, `2:rw`, `3:rw` |
| 15 | `rmsnorm_heads` | `size:u64`, `heads:u64`, `stride:u64` | — | `eps:f32` | `TAIL` | `0:ro`, `1:ro`, `2:rw` |
| 16 | `gemm` | `n_in:u64`, `n_out:u64`, `rows:u64`, `layout_or_scratch:u64`, `head_stride:u64`, `rot_dim_or_block:u64` | `dtype:dtype`, `path:u32`, `tile_or_schedule:u32`, `threads_or_pool:u32` | `scale_or_eps:f32`, `rope_base:f32`, `token_displacement:f32` | `ATTN_KV_STORE`, `ATTN_NORM_ROPE`, `BF16_SCRATCH`, `F16_ACT`, `F32_ROUTER_LEGACY`, `HC_PACKED_INPUT`, `MMQ_SILU_F16`, `MMQ_TILED_ACT`, `MMQ_TILED_LEGACY`, `SSM_CONV`, `TAIL` | `0:ro`, `1:ro`, `2:rw`, `3:rw`, `4:ro` |
| 22 | `attention_prefill` | `kv_heads:u64`, `heads:u64`, `head_dim:u64`, `kv_dim:u64`, `rows:u64` | `capacity:u32` | `scale:f32` | `PREFILL_ATTENTION_TILED`, `PREFILL_BLAS`, `PREFILL_SPLIT_4`, `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:rw` |
| 23 | `recurrent_chunk` | `rows:u64`, `groups:u64`, `heads:u64`, `state_size:u64`, `conv_dim:u64`, `inner:u64` | `kernel_size:u32`, `gate_mode:u32`, `disable_row_pair:bool`, `reserved:u32` | `eps:f32`, `q_scale:f32` | `SSM_CONV_APPLIED`, `TAIL` | `0:rw`, `1:rw`, `2:ro`, `3:ro`, `4:rw`, `5:rw`, `6:ro`, `7:ro`, `8:ro`, `9:ro`, `10:rw`, `11:rw`, `12:rw`, `13:rw` |
| 25 | `cast_f16` | `elements:u64` | — | — | `TAIL` | `0:ro`, `1:rw` |
| 30 | `moe_route` | `rows:u64`, `experts:u64`, `used:u64` | — | — | `MOE_F16_TILES`, `MOE_LEGACY_SCATTER`, `TAIL` | `0:ro`, `1:rw`, `2:rw`, `3:rw`, `4:rw`, `5:rw`, `6:rw`, `7:rw`, `8:rw`, `9:rw` |
| 31 | `moe_gate_up` | `hidden:u64`, `ffn:u64`, `rows:u64`, `experts:u64`, `used:u64` | `dtype:dtype` | — | `MOE_COMPACT_ACT`, `MOE_F16_REFERENCE`, `MOE_F16_TILES`, `MOE_F16_WIDE`, `MOE_SELECTED_FP32`, `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:ro`, `4:ro`, `5:ro`, `6:rw`, `7:rw`, `8:ro` |
| 32 | `moe_down` | `ffn:u64`, `hidden:u64`, `rows:u64`, `experts:u64`, `used:u64` | `dtype:dtype` | — | `MOE_COMPACT_ACT`, `MOE_F16_REFERENCE`, `MOE_F16_TILES`, `MOE_F16_WIDE`, `MOE_OUT_BF16`, `MOE_OUT_F16`, `MOE_SELECTED_FP32`, `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:ro`, `4:ro`, `5:rw`, `6:ro` |
| 33 | `moe_reduce_add` | `hidden:u64`, `rows:u64`, `used:u64` | `mode:u32`, `shared_gate_dtype:dtype` | — | `MOE_OUT_BF16`, `TAIL` | `0:rw`, `1:ro`, `2:ro`, `3:ro`, `4:ro`, `5:ro` |
| 34 | `gemm_swiglu` | `n_in:u64`, `n_out:u64`, `rows:u64` | `dtype:dtype` | — | `SWIGLU_OUT_F16`, `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:rw` |
| 35 | `dequant_f16` | `n_in:u64`, `n_out:u64` | `dtype:dtype` | — | `TAIL` | `0:ro`, `1:rw` |
| 36 | `quant_q8_1` | `width:u64`, `rows:u64` | — | — | `Q8_TILED_OUT`, `TAIL` | `0:ro`, `1:rw`, `2:rw` |
| 37 | `lm_head` | `n_in:u64`, `n_out:u64`, `rows:u64` | `dtype:dtype` | — | `TAIL` | `0:ro`, `1:ro`, `2:rw` |
| 38 | `gemv_q8_1` | `n_in:u64`, `n_out:u64` | `dtype:dtype`, `activation_source:u32` | — | `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:rw` |
| 39 | `recurrent_token` | `groups:u64`, `heads:u64`, `state_size:u64` | `gate_mode:u32` | `eps:f32` | `TAIL` | `0:rw`, `1:ro`, `2:ro`, `3:ro`, `4:ro`, `5:ro`, `6:ro`, `7:ro`, `8:rw`, `9:ro`, `10:ro` |
| 40 | `conv_l2norm` | `channels:u64`, `kernel:u64`, `qk_channels:u64`, `q_channels:u64`, `state_size:u64` | — | `eps:f32`, `q_scale:f32` | `TAIL` | `0:rw`, `1:ro`, `2:ro`, `3:rw` |
| 41 | `gemv_residual` | `n_in:u64`, `n_out:u64`, `rows:u64` | `dtype:dtype` | — | `TAIL` | `0:ro`, `1:ro`, `2:rw`, `3:ro` |
| 42 | `gemv_pair` | `n_in:u64`, `n_out_a:u64`, `n_out_b:u64`, `rows:u64` | `dtype:dtype`, `dtype_b:dtype`, `epilogue:u32` | — | `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:rw`, `4:rw` |
| 43 | `silu_mul_quant_q8_1` | `width:u64`, `rows:u64` | — | — | `Q8_TILED_OUT`, `TAIL` | `0:ro`, `1:ro`, `2:rw`, `3:rw` |
| 46 | `moe_shared_add` | `hidden:u64`, `rows:u64` | `gate_dtype:dtype` | — | `TAIL` | `0:rw`, `1:ro`, `2:ro`, `3:ro` |
| 52 | `prefill_q8_0_pair` | `n_in:u64`, `n_out:u64`, `rows:u64` | `dtype_a:dtype`, `dtype_b:dtype` | — | `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:rw`, `4:rw` |
| 53 | `hc_replicate` | `hidden:u64`, `streams:u64`, `rows:u64` | — | — | `HC_INJECT_Q8`, `HC_INPUT_F16`, `HC_NORM_BF16`, `HC_NORM_SCALES`, `MOE_OUT_F16`, `Q8_TILED_OUT`, `TAIL` | `0:ro`, `1:rw` |
| 54 | `hc_norm` | `hidden:u64`, `streams:u64`, `rows:u64` | — | `eps:f32` | `HC_INJECT_Q8`, `HC_INPUT_F16`, `HC_NORM_BF16`, `HC_NORM_SCALES`, `HC_PACKED_INPUT`, `MOE_OUT_F16`, `Q8_TILED_OUT`, `TAIL` | `0:rw`, `1:ro`, `2:rw`, `3:rw`, `4:ro`, `5:rw`, `8:rw` |
| 55 | `hc_scale_silu` | `hidden:u64`, `streams:u64`, `rows:u64` | — | `scale:f32` | `HC_INJECT_Q8`, `HC_INPUT_F16`, `HC_NORM_BF16`, `HC_NORM_SCALES`, `MOE_OUT_F16`, `Q8_TILED_OUT`, `TAIL` | `0:rw` |
| 56 | `hc_read_mix` | `hidden:u64`, `streams:u64`, `rows:u64` | — | — | `HC_INJECT_Q8`, `HC_INPUT_F16`, `HC_NORM_BF16`, `HC_NORM_SCALES`, `MOE_OUT_F16`, `Q8_TILED_OUT`, `TAIL` | `0:ro`, `1:ro`, `2:rw` |
| 57 | `hc_write_combine` | `hidden:u64`, `streams:u64`, `rows:u64` | — | — | `HC_INJECT_Q8`, `HC_INPUT_F16`, `HC_NORM_BF16`, `HC_NORM_SCALES`, `MOE_OUT_F16`, `Q8_TILED_OUT`, `TAIL` | `0:rw`, `1:ro`, `2:ro` |
| 58 | `ple_dequant` | `cols:u64`, `rows:u64` | `dtype:dtype` | — | `TAIL` | `0:ro`, `1:rw` |
| 59 | `ple_gate_mul` | `hidden:u64`, `streams:u64`, `rows:u64` | — | — | `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:rw` |
| 60 | `ple_conv_add` | `width:u64`, `rows:u64`, `kernel:u64`, `dilation:u64` | `weight_dtype:dtype` | — | `TAIL` | `0:rw`, `1:ro`, `2:ro`, `3:rw`, `4:ro` |
| 61 | `qsa_indexer_write` | `idx_dim:u64`, `rot_dim:u64`, `ratio:u64`, `rows:u64`, `displacement:u64` | `block_size:u32`, `capacity:u32`, `pool_dtype:dtype` | `eps:f32`, `rope_base:f32` | `TAIL` | `0:ro`, `1:ro`, `2:rw`, `3:rw`, `4:ro` |
| 62 | `qsa_select` | `idx_heads:u64`, `idx_dim:u64`, `ratio:u64`, `budget:u64`, `rows:u64`, `displacement:u64` | `block_size:u32`, `capacity:u32`, `pool_dtype:dtype`, `strip_rows:u32` | — | `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:rw`, `4:rw` |
| 63 | `qsa_attention` | `kv_heads:u64`, `heads:u64`, `head_dim:u64`, `ratio:u64`, `budget:u64`, `rows:u64` | `block_size:u32`, `capacity:u32`, `pool_dtype:dtype`, `displacement:u32` | `scale:f32`, `fast_flag:f32` | `QSA_SINGLE_ROW`, `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:rw`, `4:ro`, `5:ro`, `6:rw` |
| 64 | `cast_bf16` | `elements:u64` | — | — | `TAIL` | `0:ro`, `1:rw` |
| 65 | `hc_write_norm` | `hidden:u64`, `streams:u64`, `rows:u64` | — | `eps:f32` | `HC_INJECT_Q8`, `HC_INPUT_F16`, `HC_NORM_BF16`, `HC_NORM_SCALES`, `HC_PACKED_INPUT`, `MOE_OUT_F16`, `Q8_TILED_OUT`, `TAIL` | `0:rw`, `1:ro`, `2:ro`, `3:ro`, `4:rw`, `5:rw`, `6:ro`, `7:rw`, `8:rw` |
| 66 | `hc_up_read_mix` | `rank:u64`, `width:u64`, `mixes:u64`, `rows:u64` | — | — | `HC_INJECT_Q8`, `HC_INPUT_F16`, `HC_NORM_BF16`, `HC_NORM_SCALES`, `MOE_OUT_F16`, `Q8_TILED_OUT`, `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:rw`, `4:rw`, `5:ro`, `6:ro`, `7:ro` |
| 70 | `argmax` | `rows:u64`, `vocab:u64` | — | — | `TAIL` | `0:ro`, `1:rw`, `2:rw` |
| 73 | `hc_up_read_mix_q8` | `rank:u64`, `width:u64`, `mixes:u64`, `rows:u64` | `weight_dtype:dtype`, `input_mode:u32` | `scale:f32` | `HC_INJECT_Q8`, `HC_INPUT_F16`, `HC_NORM_BF16`, `HC_NORM_SCALES`, `MOE_OUT_F16`, `Q8_TILED_OUT`, `TAIL` | `0:rw`, `1:ro`, `2:ro`, `3:ro`, `4:ro`, `5:ro` |
| 74 | `hc_norm_quant_q8` | `hidden:u64`, `streams:u64`, `rows:u64` | `inject_dtype:dtype` | `eps:f32` | `HC_INJECT_Q8`, `HC_INPUT_F16`, `HC_NORM_BF16`, `HC_NORM_SCALES`, `MOE_OUT_F16`, `Q8_TILED_OUT`, `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:rw`, `4:rw`, `5:rw`, `6:rw` |
| 75 | `moe_reduce_hc_combine_q8` | `hidden:u64`, `streams:u64`, `rows:u64`, `used:u64` | `shared_gate_dtype:dtype`, `restage_mode:u32`, `inject_dtype:dtype` | `eps:f32` | `HC_INJECT_Q8`, `HC_INPUT_F16`, `HC_NORM_BF16`, `HC_NORM_SCALES`, `MOE_OUT_F16`, `Q8_TILED_OUT`, `TAIL` | `0:rw`, `1:ro`, `2:ro`, `3:ro`, `4:ro`, `5:ro`, `6:ro`, `7:ro`, `8:ro`, `9:rw`, `10:rw`, `11:rw`, `12:rw` |
| 76 | `hc_concat` | `hidden:u64`, `streams:u64`, `rows:u64` | — | — | `HC_INJECT_Q8`, `HC_INPUT_F16`, `HC_NORM_BF16`, `HC_NORM_SCALES`, `MOE_OUT_F16`, `Q8_TILED_OUT`, `TAIL` | `0:ro`, `1:ro`, `2:rw` |
| 77 | `dynamic_advance` | `delta:u64` | — | — | `TAIL` | — |
| 78 | `hc_write_norm_quant_q8` | `hidden:u64`, `streams:u64`, `rows:u64` | `inject_dtype:dtype`, `restage_mode:u32` | `eps:f32` | `HC_INJECT_Q8`, `HC_INPUT_F16`, `HC_NORM_BF16`, `HC_NORM_SCALES`, `MOE_OUT_F16`, `Q8_TILED_OUT`, `TAIL` | `0:rw`, `1:ro`, `2:ro`, `3:ro`, `4:ro`, `5:rw`, `6:rw`, `7:rw`, `8:rw` |
| 79 | `gemm_swiglu_q8_tiled` | `n_in:u64`, `n_out:u64`, `rows:u64` | `dtype:dtype` | — | `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:ro`, `4:rw` |

Route-specific overrides:

| Code | Route | Short name | `n[]` fields | `u[]` fields | `f[]` fields | Declared flags | Declared slots |
| ---: | ---: | --- | --- | --- | --- | --- | --- |
| 1 | 1 | `gemv_batch` | `n_in:u64`, `n_out:u64`, `batch:u64` | `dtype:dtype` | — | `TAIL` | `0:ro`, `1:ro`, `2:rw` |
| 2 | 1 | `rmsnorm_batch` | `cols:u64`, `rows:u64`, `src_stride:u64`, `dst_stride:u64` | — | `eps:f32` | `TAIL` | `0:ro`, `1:ro`, `2:rw` |
| 5 | 1 | `rope_batch` | `heads:u64`, `stride:u64`, `head_dim:u64`, `rot_dim:u64`, `rows:u64`, `row_stride:u64` | `displacement:u32` | `rope_base:f32` | `TAIL` | `0:rw` |
| 6 | 1 | `attention_paged` | `kv_heads:u64`, `heads:u64`, `head_dim:u64`, `kv_dim:u64`, `score_stride:u64` | `block_size:u32`, `capacity:u32`, `pool_dtype:dtype`, `dense_layout:bool` | `scale:f32` | `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:rw`, `4:rw`, `5:ro` |
| 13 | 1 | `embedding_batch` | `cols:u64`, `rows:u64`, `row_bytes:u64`, `vocab:u64` | `dtype:dtype` | — | `TAIL` | `0:ro`, `1:rw`, `2:ro` |
| 14 | 1 | `kv_write_batch` | `kv_dim:u64`, `rows:u64` | `capacity:u32` | — | `TAIL` | `0:ro`, `1:ro`, `2:rw`, `3:rw` |
| 14 | 2 | `kv_write_paged` | `kv_dim:u64` | `block_size:u32`, `capacity:u32`, `pool_dtype:dtype` | — | `TAIL` | `0:ro`, `1:ro`, `2:rw`, `3:rw`, `4:ro` |
| 14 | 3 | `kv_write_batch_paged` | `kv_dim:u64`, `rows:u64` | `block_size:u32`, `capacity:u32`, `pool_dtype:dtype` | — | `TAIL` | `0:ro`, `1:ro`, `2:rw`, `3:rw`, `4:ro` |
| 15 | 1 | `rmsnorm_heads_batch` | `size:u64`, `heads:u64`, `stride:u64`, `rows:u64` | — | `eps:f32` | `TAIL` | `0:ro`, `1:ro`, `2:rw` |
| 16 | 1 | `gemm_f16_legacy` | `n_in:u64`, `n_out:u64`, `rows:u64`, `layout_or_scratch:u64`, `head_stride:u64`, `rot_dim_or_block:u64` | `dtype:dtype`, `path:u32`, `tile_or_schedule:u32`, `threads_or_pool:u32` | `scale_or_eps:f32`, `rope_base:f32`, `token_displacement:f32` | `ATTN_KV_STORE`, `ATTN_NORM_ROPE`, `BF16_SCRATCH`, `F16_ACT`, `F32_ROUTER_LEGACY`, `HC_PACKED_INPUT`, `MMQ_SILU_F16`, `MMQ_TILED_ACT`, `MMQ_TILED_LEGACY`, `SSM_CONV`, `TAIL` | `0:ro`, `1:ro`, `2:rw`, `3:rw`, `4:ro` |
| 22 | 1 | `attention_prefill_paged` | `kv_heads:u64`, `heads:u64`, `head_dim:u64`, `kv_dim:u64`, `rows:u64`, `displacement:u64` | `block_size:u32`, `capacity:u32`, `pool_dtype:dtype`, `dense_layout:bool` | `scale:f32`, `wmma_min_rows:f32`, `route_min_prefix:f32`, `wmma_q8_min_position:f32` | `PREFILL_ATTENTION_TILED`, `PREFILL_BLAS`, `PREFILL_SPLIT_4`, `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:rw`, `4:ro`, `5:rw`, `6:rw` |
| 23 | 1 | `recurrent_chunk_rowsplit` | `rows:u64`, `groups:u64`, `heads:u64`, `state_size:u64`, `conv_dim:u64`, `inner:u64` | `kernel_size:u32`, `gate_mode:u32`, `disable_row_pair:bool`, `reserved:u32` | `eps:f32`, `q_scale:f32` | `SSM_CONV_APPLIED`, `TAIL` | `0:rw`, `1:rw`, `2:ro`, `3:ro`, `4:rw`, `5:rw`, `6:ro`, `7:ro`, `8:ro`, `9:ro`, `10:rw`, `11:rw`, `12:rw`, `13:rw` |
| 30 | 1 | `moe_route_selected` | `rows:u64`, `experts:u64`, `used:u64` | — | — | `MOE_LEGACY_SCATTER`, `TAIL` | `0:ro`, `1:rw`, `2:rw` |
| 31 | 1 | `moe_gate_up_grouped_ws` | `hidden:u64`, `ffn:u64`, `rows:u64`, `experts:u64`, `used:u64` | `dtype:dtype` | — | `MOE_COMPACT_ACT`, `MOE_F16_REFERENCE`, `MOE_F16_TILES`, `MOE_F16_WIDE`, `MOE_SELECTED_FP32`, `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:ro`, `4:ro`, `5:ro`, `6:rw`, `7:rw`, `8:ro` |
| 31 | 2 | `moe_gate_up_q8` | `hidden:u64`, `ffn:u64`, `rows:u64`, `experts:u64`, `used:u64` | `dtype:dtype` | — | `MOE_COMPACT_ACT`, `MOE_F16_REFERENCE`, `MOE_F16_TILES`, `MOE_F16_WIDE`, `MOE_SELECTED_FP32`, `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:ro`, `4:ro`, `5:ro`, `6:ro`, `7:rw`, `8:rw`, `9:ro` |
| 31 | 3 | `moe_gate_up_mmq` | `hidden:u64`, `ffn:u64`, `rows:u64`, `experts:u64`, `used:u64`, `tile_j:u64` | `dtype:dtype`, `gate_up_mode:u32`, `direct_all:bool` | — | `MOE_COMPACT_ACT`, `MOE_F16_REFERENCE`, `MOE_F16_TILES`, `MOE_F16_WIDE`, `MOE_SELECTED_FP32`, `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:ro`, `4:ro`, `5:ro`, `6:ro`, `7:rw`, `8:rw`, `9:ro`, `10:ro` |
| 31 | 4 | `moe_gate_up_f16` | `hidden:u64`, `ffn:u64`, `rows:u64`, `experts:u64`, `used:u64` | `dtype:dtype` | — | `MOE_COMPACT_ACT`, `MOE_F16_REFERENCE`, `MOE_F16_TILES`, `MOE_F16_WIDE`, `MOE_SELECTED_FP32`, `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:ro`, `4:ro`, `5:rw`, `6:ro`, `7:ro` |
| 31 | 5 | `moe_gate_up_selected` | `hidden:u64`, `ffn:u64`, `rows:u64`, `used:u64`, `experts:u64` | `dtype:dtype` | — | `MOE_COMPACT_ACT`, `MOE_F16_REFERENCE`, `MOE_F16_TILES`, `MOE_F16_WIDE`, `MOE_SELECTED_FP32`, `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:ro`, `4:rw` |
| 32 | 1 | `moe_down_grouped_ws` | `ffn:u64`, `hidden:u64`, `rows:u64`, `experts:u64`, `used:u64` | `dtype:dtype` | — | `MOE_COMPACT_ACT`, `MOE_F16_REFERENCE`, `MOE_F16_TILES`, `MOE_F16_WIDE`, `MOE_OUT_BF16`, `MOE_OUT_F16`, `MOE_SELECTED_FP32`, `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:ro`, `4:ro`, `5:rw`, `6:ro` |
| 32 | 2 | `moe_down_q8` | `ffn:u64`, `hidden:u64`, `rows:u64`, `experts:u64`, `used:u64` | `dtype:dtype` | — | `MOE_COMPACT_ACT`, `MOE_F16_REFERENCE`, `MOE_F16_TILES`, `MOE_F16_WIDE`, `MOE_OUT_BF16`, `MOE_OUT_F16`, `MOE_SELECTED_FP32`, `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:ro`, `4:ro`, `5:ro`, `6:rw`, `7:ro` |
| 32 | 3 | `moe_down_mmq` | `ffn:u64`, `hidden:u64`, `rows:u64`, `experts:u64`, `used:u64`, `tile_j:u64` | `dtype:dtype` | — | `MOE_COMPACT_ACT`, `MOE_F16_REFERENCE`, `MOE_F16_TILES`, `MOE_F16_WIDE`, `MOE_OUT_BF16`, `MOE_OUT_F16`, `MOE_SELECTED_FP32`, `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:ro`, `4:ro`, `5:ro`, `6:rw`, `7:ro`, `8:ro` |
| 32 | 4 | `moe_down_f16` | `ffn:u64`, `hidden:u64`, `rows:u64`, `experts:u64`, `used:u64` | `dtype:dtype` | — | `MOE_COMPACT_ACT`, `MOE_F16_REFERENCE`, `MOE_F16_TILES`, `MOE_F16_WIDE`, `MOE_OUT_BF16`, `MOE_OUT_F16`, `MOE_SELECTED_FP32`, `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:ro`, `4:ro`, `5:rw`, `6:ro`, `7:ro` |
| 32 | 5 | `moe_down_selected` | `ffn:u64`, `hidden:u64`, `rows:u64`, `used:u64`, `experts:u64` | `dtype:dtype` | — | `MOE_COMPACT_ACT`, `MOE_F16_REFERENCE`, `MOE_F16_TILES`, `MOE_F16_WIDE`, `MOE_OUT_BF16`, `MOE_OUT_F16`, `MOE_SELECTED_FP32`, `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:rw` |
| 37 | 1 | `lm_head_ws` | `n_in:u64`, `n_out:u64`, `rows:u64` | `dtype:dtype` | — | `TAIL` | `0:ro`, `1:ro`, `2:rw` |
| 52 | 1 | `prefill_q8_0_pair_wide` | `n_in:u64`, `n_out:u64`, `rows:u64` | `dtype_a:dtype`, `dtype_b:dtype` | — | `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:rw`, `4:rw` |
| 63 | 1 | `qsa_attention_legacy` | `kv_heads:u64`, `heads:u64`, `head_dim:u64`, `ratio:u64`, `budget:u64`, `rows:u64` | `block_size:u32`, `capacity:u32`, `pool_dtype:dtype`, `displacement:u32` | `scale:f32`, `fast_flag:f32` | `QSA_SINGLE_ROW`, `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:rw`, `4:ro`, `5:ro`, `6:rw` |
| 63 | 2 | `qsa_attention_pipe_unsplit` | `kv_heads:u64`, `heads:u64`, `head_dim:u64`, `ratio:u64`, `budget:u64`, `rows:u64` | `block_size:u32`, `capacity:u32`, `pool_dtype:dtype`, `displacement:u32` | `scale:f32`, `fast_flag:f32` | `QSA_SINGLE_ROW`, `TAIL` | `0:ro`, `1:ro`, `2:ro`, `3:rw`, `4:ro`, `5:ro`, `6:rw` |
| 73 | 1 | `hc_up_read_mix_q8_legacy` | `rank:u64`, `width:u64`, `mixes:u64`, `rows:u64` | `weight_dtype:dtype`, `input_mode:u32` | `scale:f32` | `HC_INJECT_Q8`, `HC_INPUT_F16`, `HC_NORM_BF16`, `HC_NORM_SCALES`, `MOE_OUT_F16`, `Q8_TILED_OUT`, `TAIL` | `0:rw`, `1:ro`, `2:ro`, `3:ro`, `4:ro`, `5:ro` |

Per-kernel dtype support, alignment floors, route-specific flag semantics, and
fusion contracts are owned by [kernels.md](kernels.md) and must not be
duplicated as separate numbers here; §6.1 lists only which flag bits each
opcode and route declares. Plan execution, side-stream parallel ranges
(`yuuka_plan_add_parallel` / `yuuka_plan_execute_parallel*`), submission error
cleanup, `yuuka_dynamic_set`, and handle/buffer lifetime rules are specified in
§6.2 below.

### 6.2 Memory safety rules

- GPU asynchronous work must not hold raw pointers into Go-managed memory unless
  the memory is pinned and its lifetime is guaranteed for the entire operation.
- Prefer persistent data in backend-managed buffers, with events coordinating
  reuse and release.
- Host/device transfers must have a defined completion point. A host buffer may
  only be reused once the transfer that reads it has completed.
- Every path that can fail after partial allocation must have a cleanup path
  that releases all acquired buffers and streams.
- Parallel and graph-capture failure closure: if a side-stream range was
  forked but not yet joined at the main stream when an error occurs, the error
  path joins it before returning (recording a plan-owned error event on the
  side stream and having the main stream wait on it, with a side-stream-only
  `hipStreamSynchronize` fallback if event recording fails; never a
  full-device sync). Plain, parallel, and profiled `yuuka_plan_execute*`
  calls that fail after any work may have been submitted still record the
  caller's `completion` event on the main stream (when non-NULL) after that
  side join; pre-submission validation failures leave `completion`
  untouched. Callers check the non-OK status and must wait on `completion`
  (or synchronize the stream) before reusing or freeing buffers of the failed
  submission. On graph-capture failure the bridge ends capture on both the
  main and side streams (destroying any partial `hipGraph_t` handles and
  reporting `EndCapture`/`hipGraphDestroy` failures with context), leaving
  both streams out of capture and subsequent execute/capture usable.
- `yuuka_dynamic_set` (ABI 52) launches a small device kernel with by-value
  `(token, position)` arguments instead of writing per-stream pinned host
  staging followed by `hipMemcpyAsync`. The write is stream-ordered on the
  supplied stream: subsequent `yuuka_graph_replay` or kernels on the same
  stream observe it; replay on a different stream requires caller event/wait
  synchronization. Removing the per-stream pinned staging eliminates both the
  back-to-back host-staging overwrite race and the `hipHostFree` implicit
  device synchronization previously triggered by `yuuka_stream_destroy`.


- ABI 52 lifetime contract: `yuuka_buffer_free`, `yuuka_device_close`,
  `yuuka_stream_destroy`, `yuuka_event_destroy`, `yuuka_graph_destroy`, and
  `yuuka_plan_destroy` return `yuuka_status`. `yuuka_buffer_free` marks the
  buffer `released` and drops only the caller's reference; device memory is
  freed when the last plan/graph reference releases it. Executing, profiling,
  capturing, or replaying against a buffer after its caller freed it fails
  with `YUUKA_ERR_INVALID_ARGUMENT` without dereferencing freed host memory or
  touching the allocation; graphs also reject replay after the caller frees
  `dynamic`. `hipFree`, buffer/stream/event/plan creation, and destruction
  restore the thread's previous current HIP device on exit.
- Go handle lifetime: `Device`, `Stream`, and `Event` guard their native
  handle with an in-flight gate (`handleGate` in `backend/hip/hip_device.go`).
  No device wait and no device allocation runs while the handle lock is held:
  `Stream.Synchronize`, `Event.Wait`, and `Device.Alloc` admit an in-flight
  call, release the lock, call the device, and end the call. `Close` marks the
  handle closed first, so a call that starts later fails with the same explicit
  error as before, then waits for the in-flight calls to end without holding
  the lock, and only then destroys the native handle; a second `Close` waits
  for the first destroy and reports nil. Handle creation (`NewStream`,
  `NewEvent`, `NewPlan`) still runs under the handle lock because it does not
  wait on device work, so `Close` cannot overlap it. Only buffers are
  reference-counted natively, so this gate is what keeps a concurrent `Close`
  from freeing a stream or event underneath an admitted call.
  The submission paths (`Memset`, `CopyBuffer`, `SetDynamic`, `Plan.Execute*`,
  `Plan.executeProfiled`, `CaptureGraph*`, `Graph.Replay`) admit the stream and
  event handles they dereference the same way, with the lock order plan or
  graph lock, then stream gate, then event gate. The gate lock is a leaf: it is
  never held while another lock is taken, so a submission that starts after
  `Close` fails with the same closed-handle error as before instead of blocking
  behind the drain. `backend/hip` enforces the rule with a source check
  (`TestSubmissionPathsAdmitHandlesBeforeDereference`): a function that
  dereferences a stream or event handle must admit it, except the destroy paths
  inside `Close`. Buffer handles keep their native reference count and
  `released` flag, so they are validated rather than gated.
  The gate protects the handle, not work already queued on it: HIP completes a
  destroyed stream's queued work asynchronously, so a buffer that work
  references must stay alive until completion is observed through the
  submission's completion event.

### 6.3 Target abstractions

| Abstraction | Purpose | Design constraint |
| --- | --- | --- |
| `Device`, `Stream`, `Event` | Execution and synchronization | Explicit streams only; no reliance on a default stream; one event per submission |
| `DeviceBuffer` | Device allocation with explicit lifetime | Single owner, explicit release, no reuse before completion |
| `HostPinnedBuffer`, `MappedBuffer` | Allocation classes with different performance and lifetime rules | Used only where a measurement justifies the class, with lifetime guaranteed for the operation |
| `GraphExecutable`, `GraphReplay` | Cached launch graphs for stable shapes | Validate addresses, shapes, and block tables before replay; fall back on mismatch |
| Weight, activation, and KV allocators | Per-class allocation policies | Sized during planning, not per launch; KV policy is paged |
| Shape signature and dispatch selectors | Dispatch and tuning lookup | Keyed by dtype, shape class, and row class; values come from measured tables for the target device |
| Backend capabilities | Capability negotiation and unsupported-operation fallback | Consulted during planning; unsupported combinations fail explicitly |

## 7. Memory model

### 7.1 UMA is not a free pass

The APU shares physical memory between CPU and GPU, but allocation paths are not
equivalent. The implementation must measure, for the target system:

- device allocations;
- host pinned allocations;
- mapped/host-visible allocations;
- any available unified-memory mechanisms;
- bandwidth, prefetch behavior, page migration, and synchronization cost.

The allocation policy per buffer class is chosen from those measurements, not
from the assumption that zero-copy access is optimal.

### 7.2 Pools

| Pool | Contents | Lifetime | Policy requirement |
| --- | --- | --- | --- |
| **Weights** | Quantized weights, embedding tables, output head | Model lifetime | Device-resident and uploaded once; addresses stay stable while the model is loaded |
| **Activation** | Layer scratch, attention workspace, logits | Per step or per batch | Reused across layers and sized from the plan; no per-kernel allocation in the hot path |
| **KV cache** | Key/value blocks | Request lifetime, with prefix-cache sharing | Paged block allocator with F32, F16, or Q8_0 rows, addressed through a block table; see [serving.md](serving.md) |
| **Staging** | Host/device transfer buffers | Transient | Reused with explicit synchronization; the class of each staging buffer follows section 7.1 |
| **Graph workspace** | Stable-address buffers for replay | Session lifetime | Address stability is required while a captured graph is installed |

### 7.3 KV cache summary

The KV cache is a paged pool addressed by allocator block ID. A request owns a
block table covering its prompt plus output budget; the model code sees only the
logical position, never the physical block layout. Positions are resolved
through the block table by attention and by KV writes. Recurrent convolution and
matrix state are the exception: they stay contiguous per session and are
snapshotted when a prefix is shared.

The `qwen4exp` runtime keeps the PLE embedding table in the reader's host
mapping, whether it comes from the main file or an auxiliary `--shard` GGUF,
and uploads only the selected packed rows into a reusable staging
buffer. For HIP prefill chunks of at least 128 tokens, the host gathers rows
in eight independent segments with the preceding tokens for each segment.
The first such chunk applies Linux `MADV_RANDOM` to the mapping pages wholly
inside the PLE tensor (through the model-owned `Model.PLEAdviseRandom` closure,
not a direct GGUF reader call in the GPU package). Single-token decode and smaller chunks gather serially.
The device budget includes the packed backbone, main KV, compressed indexer
pools, and activations. When `Qwen4ExpOptions.ReencodePrefillQ8` is enabled,
the resident Q8_0 prefill copies are reported as `PrefillReencodeBytes` and
charged to the same admission budget; an opted-in open fails if they do not
fit, while the default leaves the copies absent. Open checks the budget against
device memory and Linux `MemAvailable`, retaining an OS/runtime reserve.
Startup copies packed weights through bounded reusable staging, with the
temporary device span included in admission and released before sessions
open. Keep the reader open through model close.

Model-owned weight bindings (`Model.Bindings()`, elements of
`model/binding.Binding`) are built at `Load` and are the only weight source for
`engine/gpu/qwen35.Open(model, opts, route)` and
`engine/gpu/qwen4exp.OpenQwen4(model, opts, q4)` (and their
`New*`/`NewQwen4Runtime*` helpers), where `opts` is the shared `core.Options`
value. Those constructors take no
`*gguf.Reader` parameter: `qwen35` populates `m.weights` from the binding list
(keys are the GGUF names referenced during `Load`, so unreferenced GGUF tensors
are never uploaded), and `qwen4exp` derives `qwen4WeightSpec` entries by
cross-checking every logical key, dtype, shape, packed byte-slice view, and
decoded `Floats` slice against `model.Bindings()` (fused parents contribute
explicit logical view names such as `blk.0.attn_qkv.weight` backed by their view
byte slices). Vector bindings retain both raw `Packed`/`DType` GGUF bytes and the
CPU-decoded `Floats` values; GPU kernels that consume packed vectors use `Packed`
while F32-vector kernels use `Floats`. Production sources in `engine/gpu/core`
and both architecture packages import neither `gguf` nor `reader`. Models
without bindings or with tampered byte views fail explicitly. `qwen35` GPU `Model.outputName` is set at `Open` from
`model.OutputTied()` and used by decode and prefill plan builders
(`lmHeadWeightName`) rather than probing `m.weights["output.weight"]`; `qwen4exp`
likewise sets `outputName` from `model.OutputTied()`. For MoE prefill tile
selection, `SelectMoEPrefillPathTile` / `SelectMoEPrefillPathForcedTile` accept an
explicit planner `tileJ` (with `0` preserving the measured policy table for
callers that pass none), so the qwen4exp planner passes `qwen4MoEPrefillTile(rows)`
directly into route selection instead of overriding a policy-returned tile.

The main KV and compressed indexer pools share the page table. Copying a page
copies both tracks. A `YQ4S` v1 snapshot contains the non-paged PLE, recurrent,
and incomplete indexer state. Restore requires the matching pages and
absolute position.

The storage format is a per-run choice among F32, F16, and Q8_0, using the same
block table and the same kernel entry points. The block size is configurable.
Block allocation, reference counting, prefix sharing, cancellation, and eviction
are specified in [serving.md](serving.md).

## 8. Backends and fallback

| Backend | Role | Requirement |
| --- | --- | --- |
| HIP GPU | Primary execution path | Implements the full prefill and decode graph for every supported architecture; device errors are reported, never suppressed |
| CPU reference | Correctness oracle and required fallback | Implements the same operators and the same KV and recurrent-state interfaces, and is the default when no device path is selected |
| XDNA NPU | Optional heterogeneous acceleration | May report capabilities and fall back to the GPU; must never be a dependency of the GPU-only path; see [npu.md](npu.md) |

Planning validates supported dtypes, quantization types, batch limits, graph
eligibility, and buffer shapes per operation, consulting the backend capability
description. If a kernel or dtype is unsupported, the planner either selects a
measured dispatch path or fails during planning with a precise diagnostic.
Silent numerical substitution is not allowed, and a rejected operation is never
appended to a plan.

Reserved for future extension:

- `Subgraph` and `DeviceAffinity` for multi-device partitioning;
- `Transfer` and `Event` for cross-device dependencies;
- NPU-specific weight formats and model copies.

These interfaces must remain optional so the GPU-only release does not depend on
NPU toolchain availability.

## 9. Key decisions

| Question | Decision |
| --- | --- |
| GPU kernels in pure Go? | No. Go owns the runtime; HIP/C++ owns device computation. |
| Depend on GGML? | No GGML inference engine. Use GGUF documentation and reference implementations only for format and result validation. |
| rocBLAS/rocWMMA? | Initial baseline and fallback; replace hot paths with purpose-built kernels incrementally. |
| General graph compiler? | No in the first release. A lightweight, cached execution plan is sufficient. |
| Develop CPU, GPU, and NPU simultaneously? | GPU first, CPU reference for correctness, NPU later. |
| First model? | Qwen3.5-4B hybrid (`qwen35`), Q4_K_M GGUF. |
| Optimization order | End-to-end loop → quantized GEMV → WMMA quantized GEMM → attention → scheduler. |
| NPU scheduling in the first release? | No. Reserve backend and event abstractions only. |
| When to add HIP Graph? | After the plain stream path is stable and profiling shows launch overhead is significant. |

## 10. Open design questions

These require implementation experiments or explicit decisions. The current
decision is recorded with each question; reopening one requires new
measurements or a scope change recorded in the same change.

1. **Buffer and event ownership syntax.** Buffers are caller-owned opaque C
   handles with explicit release; the Go wrapper makes `Close` idempotent. An
   event represents one submission, and `Wait` may be called more than once;
   implementations must make it idempotent after completion. Plans and graphs
   retain bound buffers (reference-counted handle lifetime, not ownership
   transfer) so their device addresses stay allocated, and reject execution or
   replay once a caller frees a bound handle; the design does not require an
   arena allocator.
2. **Allocation policy per class.** Weights, activations, KV, and recurrent
   state are device allocations; mapped host memory is measured but is not a
   default path. Upload strategy follows the measurements required by section
   7.1. Revisit only with a measured prefetch or migration win.
3. **Graph replay mutation.** Capture is per session for the decode shape.
   Token and position reach the device through a device-resident dynamic
   buffer; replay validates the session, position, and block-table coverage and
   falls back to stream submission on any failure. Replay is opt-in: it is
   enabled only when profiling shows launch overhead is material.
4. **Dispatch decisions.** Measured thresholds are encoded in explicit Go
   selectors keyed by dtype, shape class, and row class, derived from the
   checked-in sweep harness and recorded in the benchmark reports. There is no
   runtime autotuner and no device table registry; adding a device means
   re-running the sweeps and updating the selectors and their tests. Values
   measured on another RDNA part are not accepted.
5. **Fallback semantics.** Unsupported dtype/shape combinations fail during
   planning with a capability error; silent numerical substitution is
   forbidden. A library GEMM may be selected for prefill only through a measured
   decision. Decode stays on fused quantized GEMV.
6. **Prefix-cache eviction.** LRU, with reference-counted blocks: an entry
   releases only its own reference while request-held references keep shared
   blocks alive. Entry and block caps are configurable, and allocator pressure
   invokes the cache before allocation fails.
7. **Mixed-shape batching.** The scheduler interleaves per-request plans on one
   stream. Fusing several decode requests, or prefill plus decode, into one
   kernel batch is not part of the first release: it needs per-lane block tables
   and sequence lengths.
8. **NPU integration boundary.** Future task; not scheduled. The NPU backend
   reports capabilities and a fallback decision only. Execution, graph
   compilation, and subgraph splitting are out of scope until the activation
   criteria in [npu.md](npu.md) are met on the reference host.

## 11. Extensibility rules

Core `serving` holds only scheduling/serving protocol contracts and manager/task
logic plus `BaseBackend`; concrete CPU adapters live in `serving/cpu` and HIP
adapters in `serving/hipbackend` (`//go:build hip && linux`). Core `serving`
directly imports none of `gguf`, `model/*`, `tensor`, or `engine/gpu`, and its
transitive dependency closure contains no `runtime/cgo` or project HIP/cgo
package under both default and `-tags hip` builds (`gguf` and `tensor` can
appear transitively through `tokenizer`, so the boundary is the direct-import
rule plus the cgo-free closure, enforced by AST and `go list -deps` checks in
`tests/kernelpolicy`). Root `engine` directly imports no backend or model
packages and has the same cgo-free transitive closure. Both directions are
pinned by `tests/kernelpolicy`.

The HIP Go engine is split into `engine/gpu/core`, `engine/gpu/route`,
`engine/gpu/qwen35`, and `engine/gpu/qwen4exp`, all constrained to
`//go:build hip && linux`. `route` owns measured route and tuning selection and
re-exports the capability vocabulary from `backend/hip/route`; it has no cgo
and no device handles. `core` owns the scaffolding both architectures share:

- `Options`, `SessionOptions`, graph-mode resolution, the speculative row
  constant, and the shared default prefill chunk (`prefill.DefaultChunk`);
- the session gate: the closed state plus the sticky-failure contract (record
  the failure, synchronize through an injected function, report the recovery
  message, clear only on reset or restore);
- the decode-graph policy: the capture decision, the retry budget, the permanent
  disable for an unsupported capture, the re-arm rule, and the diagnostics;
- page-table binding: allocator identity, page coverage, range, uniqueness,
  id-buffer allocation, and upload;
- allocation-with-rollback over a `BufferSpec` list and the atomic workspace
  swap (synchronize, install and advance the plan generation, then close the
  replaced set);
- memory admission (host-available reader, reserve policy, footprint check) and
  the bounded weight uploader (a reusable host chunk plus an optional device
  staging buffer);
- the plan cache: a caller-keyed cache with generation-based invalidation,
  close-all, and an isolated diagnostic cache;
- buffer/plan cleanup, stream synchronization, dense/MoE matrix capability
  checks, and the profile leaf name.

Both architectures expose the same session surface: `Position`, `Capacity`,
`GraphActive`, `GraphDiagnostics`, and an error - never a panic - from every
public entry point on a nil receiver. `qwen35` owns `Model`, `Session`,
`Runtime`, `Qwen35Options`, and the dense/hybrid plan builders. `qwen4exp` owns
`Qwen4Model`, `Qwen4Session`, `Qwen4Runtime`, `Qwen4ExpOptions`, MTP/snapshot
policy, and the qwen4exp plan builders. The dependency direction is architecture
package -> `core`/`route` -> `backend/hip`; the architecture packages do not
import each other, `serving`, `internal/modelload`, `gguf`, `backend/cpu`,
`backend/npu`, or the other architecture's root model package. The backend
imports no measured route policy and consumes explicit plan values only.
`tests/kernelpolicy` pins these imports, the build constraints, the no-`Getenv`
rule, the route-policy boundary, and the single owner of the sticky-failure
state across the engine/gpu packages.

Deliberately not shared, because the architectures differ there rather than
duplicate:

- the prefill chunk ceiling: `qwen35` clamps at 4096 rows, `qwen4exp` at its own
  measured 16384 (`qwen4MaxPrefillChunk`);
- the MTP draft graph: it owns a graph and a plan as one unit, so it keeps its
  own single-attempt state and reads the shared policy's enable flag;
- `qwen4exp`'s memory accounting: its usage breakdown, its optional packed
  HC-down and prefill re-encode copies, and its incremental resize admission
  stay in the package and call the shared policy;
- the plan keys and the spec tables: each architecture keys its plans by the
  inputs that select its own topologies, and each builds its own weight,
  activation, pool, and workspace spec tables;
- the test-helper names: both packages keep their `*OK` and `*RequireHIP` names
  as one-line delegations to `engine/gpu/internal/gputest`, which owns the probe,
  the fatal assertion, the benchmark stream, and the comparison helpers.

The root `engine` package depends only on stdlib, `tokenizer`, and stop/sampling
types — `go list -deps ./engine` contains no `model/*`, `engine/cpu`, or
`backend/*` packages. It keeps the `Runtime`/`SpeculativeRuntime`/`MTPRuntime`
interfaces, `Engine` (`NewWithRuntime`), generation loop, sampling, and stop
policy. CPU-specific `engine.Engine` constructors
(`engine/cpu.NewEngine`, `NewEngineWithKVFormat`, `NewQwen4ExpEngine`,
`NewQwen4ExpEngineWithKVFormat`) and the `engine.Runtime` compile-time interface
assertions live in `engine/cpu` (`engine/cpu -> engine` is the legal
implementation direction, never `engine -> engine/cpu`).

Assembly is owned by `internal/modelload` rather than duplicated in the CLI
and server. `modelload.Open(path, shards)` / `modelload.Load(reader)` return a
`modelload.Loaded` holding `Reader`, `Tokenizer`, `Arch`, and the loaded model
(exactly one of `Qwen35`/`Qwen4` non-nil); that single loader switch is the only
architecture switch in assembly. `Loaded` exposes `ContextLength()`,
`VocabSize()`, `DefaultStopTokens()`, `QuantizationLabel()`,
`ParseKVFormat` (delegating to `memory.ParseKVFormat`), and `NewCPUEngine`.
`modelload.NewServingBackend` and `modelload.NewHIPRuntime` assemble CPU or HIP
backends/runtimes through explicit parameter structs; the HIP factories live in
`//go:build hip && linux` files and non-HIP builds compile pure-Go stubs
returning `"HIP backend is not built; use 'go build -tags hip'"` (default
`go list -deps ./internal/modelload` contains no HIP/GPU packages). Both
`cmd/yuuka` and `cmd/yuuka-server` reference `prefill.DefaultChunk`
(512, from the pure-Go `internal/prefill` package that `internal/modelload` and
`engine/gpu/core` also read, so the default is defined once) for their default
prefill chunk flags and `memory.ParseKVFormat` for KV format parsing (so defaults stay unchanged and identical, with existing
`--chunk-size`/`--prefill-chunk` overrides preserved), and contain no model
union structs or `switch arch` blocks. The server HTTP surface lives in
`internal/httpserver`; it depends on `serving`, `scheduler`, `tokenizer`, and
the root `engine` package (sampling types) but not on model loaders, GGUF,
`model/*`, or execution backends, and `cmd/yuuka-server/main.go` remains flag
parsing, model/backend wiring, pprof, and shutdown lifecycle.

Model-specific default stop tokens are exposed via the optional
`DefaultStopTokens() []int32` provider interfaces (`engine.DefaultStopTokenProvider`
on `Runtime` implementations and `serving.DefaultStopTokenProvider` on
`Backend` implementations), with `qwen4exp.Config.DefaultStopTokens()` as the
single source of the PLE EOS token. `engine` (`Generate` and all speculative
paths via `Engine.stopSet`) and `serving` task construction merge those tokens
into the explicit stop set alongside tokenizer EOS unless `IgnoreEOS` is set
(caller stop slices are cloned, never mutated). CLI and server no longer patch
stop lists themselves; tests exercise direct `engine.NewWithRuntime` and
`serving.NewManager` generation (`TestEngineMergesRuntimeDefaultStopTokens`,
`TestServingMergesBackendDefaultStopTokens`) and real CPU qwen4 forward
(`TestQwen4StopsOnBothIDs`).

CPU reference execution state ownership is separated from model definitions.
Root packages `model/qwen35` and `model/qwen4exp` hold only `Config`, loader and
weight structs/types, logical weight bindings, `KVFormat`, and (for qwen4exp)
`SnapshotCodec` plus the `(*Config).KVPageGeometry` method. `SnapshotCodec` intentionally stays in the
root package because CPU and HIP share the YQ4S snapshot format and the codec
operates on byte layouts without importing `State` (so there is no cycle).
Per-request CPU `State`, `KVPool`, reference `Forward`/`Step`/`Prefill`/
`PrefillLogits`/`ForwardTrace`/`MTPForward` functions (the former `Model`
methods), and CPU reference tests live in `model/qwen35/ref` and
`model/qwen4exp/ref` (`package ref`). `ref` imports its root model package, never
the reverse (enforced by `tests/kernelpolicy` alongside `go list` rules).
`engine/cpu` and the serving CPU backends both construct `ref` states and pools
through these shared `ref` constructors; their prefill and decode logits and
nonpaged snapshots are verified bit-identical in
`engine/cpu/consistency_test.go`.

Package responsibilities for tensor formats and backend kernels are strictly
layered: `tensor` holds backend-independent GGUF dtype and block-layout
descriptors (`BlockLayout`/`RowBytes`), `Matrix` byte views (`Validate()` checks
block layout and byte length only), half/BF16 bit conversions, and I-quant
codebook tables. `tensor/quant` holds the pure-Go scalar dtype codecs
(`quant.Supported`, `quant.DequantizeRow`, `quant.DequantizeBlock`,
`quant.QuantizeQ8_0Row`) and imports no backend or model package. `backend/cpu`
holds reference matrix multiplication and numeric operators (`cpu.MatVec(m,
dst, x)`, `cpu.MatMul(m, dst, x, batch)`) and uses `tensor/quant` for packed
block decoding. Model loaders, the `engine/gpu` packages, and the root model
packages use `tensor/quant` directly for dtype capability and scalar encoding,
so the model layer has no dependency on `backend/cpu`. HIP quantization traits (`QuantTraits`,
`DecodeKind`, `DTypeTraits`, `AllQuantTraits`) live in the cgo-free
`backend/hip/route` package (requires `-tags hip`) and are generated into
`backend/hip/route/quant_traits_gen.go` by `python3 scripts/gen_quant_traits.py`
from the single native `quant_traits.def` table (CPU column excluded from HIP
traits). Static gates in
`tests/kernelpolicy` pin `tensor` and `tensor/quant` importing no backend/model
packages, root `model/*` production files importing no backend packages, and
`backend/cpu` importing neither HIP nor model/GGUF packages.

- **New architecture:** add a metadata adapter and a model builder. Do not add
  architecture-specific branches to the GGUF reader or to the HIP runtime.
- **New quantization type:** add reader support, a dtype descriptor, dequant,
  GEMV and GEMM kernels, and planner entries. The model layer must not inspect
  raw packed bytes.
- **New backend:** implement `engine.Runtime` and, when serving, the
  `serving.Backend`/`serving.Sequence` contracts; bind device resources through
  the HIP ABI or an equivalent wrapper. Do not modify the scheduler.
- **New kernel:** add its shape validation to plan construction, its dispatch
  rule to the selectors, correctness tests, and a performance baseline. The
  planner selects it only when its preconditions hold.
- **New API surface:** add it in the transport layer and map it to scheduler
  requests. Do not bypass admission or KV budgeting.


