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
| Planner | Planned operator sequence, operator selection, scratch sizing, kernel signatures | Device-specific kernel internals |
| Backend | Device allocation, streams, events, kernel launch, graph capture | GGUF parsing, model architecture decisions |
| Kernels | Device-side computation | Model metadata, request lifecycle |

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
`ErrStop`/error/cancellation classification, and final flush. `engine.MTPRuntime` is the optional built-in draft surface:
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
checkpoint/draft-state device bytes), and `MTPPrefixReady(state)` to mark
MTP-carrying prefix entries; `serving.Request.MTP` opts a request in, and
`serving.Options.MTPCheckpointBudgetBytes` bounds the aggregate reserved bytes
before scheduler admission. Non-greedy requests, non-MTP backends, and zero
budgets fail explicitly. MTP prefix lookup accepts only MTP-ready entries,
copies the last cached block before writing draft KV at position-1, resumes
exact and suffix prompts, and misses to a fresh prefill when the cached entry
has no draft sidecar; plain requests restore the embedded YQ4S state from an
MTP entry and ignore the draft fields.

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
  - PLE hashing uses one lazily created process-wide bounded worker pool of
    `qwen4PLEWorkers` (8) persistent goroutines (process-lifetime pool, zero
    per-chunk goroutine spawns, `WaitGroup` barrier before returning results so
    error returns still observe all segment writes). `Qwen4Session.Prefill`
    runs multi-token PLE CPU gather (`gatherPLEHostPure`) OUTSIDE `stepMu` on
    local history snapshots and caller-local scratch (never mutating
    `s.plePrev`, `s.pleGatherScratch`, or `s.pleRowIDs`); `m.pleReadAdvice` is
    applied under `stepMu`. Upload, submit, event wait/commit, and logit
    download run under `stepMu` with `finishChunk` completing before the lock
    is released again, so model-shared prefill staging buffers are never
    modified by another session while a chunk kernel is still in flight. `Close`
    can acquire `stepMu` during CPU gather and `Prefill` observes `s.closed` on
    re-lock and exits cleanly.
  - Decode graph capture follows an explicit state machine in
    `noteGraphCaptureLocked`: success installs the graph and sets `graphTried`;
    `errors.Is(err, hip.ErrUnsupported)` disables capture permanently on the
    first attempt; other (possibly transient) capture errors keep `graphTried`
    false and retry up to `qwen4GraphMaxCaptureRetries` (1) before setting
    `graphTried` permanently. `graphTried` is therefore only set when capture
    will not be retried. Replay failure retires the graph via
    `noteGraphReplayFailureLocked` (sets `graphTried`, records reason, runs
    direct plans without recapture). `Session.Reset` with no live graph resets
    the capture budget. `graphLastErr` and `graphDisabledReason` are exposed via
    `Qwen4Session.GraphDiagnostics() (active, tried bool, disabledReason string,
    lastErr error)`.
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

`internal/config` is the single pure-Go (no HIP/cgo) parser for runtime
`YUUKA_QWEN4_*` environment overrides. `config.ParseRuntimeEnv(getenv)` takes an
injectable `EnvGetter` (`os.LookupEnv` signature) so tests supply a map lookup
without mutating process-global state. `OpenQwen4` calls `ParseRuntimeEnv` exactly
once at model `Open` (before any device allocation) and merges it into
`Options`/`Qwen4ExpOptions`; both `yuuka` and `yuuka-server` therefore share the
same parser and fail startup with a named error when an env value is invalid. The
legacy `cmd/internal/qwen4env` package was removed and its test cases moved into
`internal/config`. Production `engine/gpu` files never call `os.Getenv` or
`os.LookupEnv` (asserted by
`config.TestEnvClassificationConsistencyAndDocsWhitelist`). Planner functions
read `m.runtimeEnv` fields stored on `Qwen4Model` instead of reading process env
during plan construction, and the MTP profile flag uses `m.runtimeEnv.MTPProfile`
instead of `os.Getenv`.

Truth and precedence rules:

- Boolean opt-out switches enable **only** on exact `"1"` (never `!= ""`, `"true"`,
  or `"2"`). The one default-on flag `YUUKA_QWEN4_HC_RECON` accepts `"0"` (disable),
  `"1"`/`""` (enable), and returns an error on any other non-empty value.
- Numeric env values are validated strictly: `PREFILL_ROW_LIMIT` and
  `REDUCE_COMBINE_BLOCK` require positive integers (`0`, negatives, whitespace,
  and non-integers are errors — `REDUCE_COMBINE_BLOCK` no longer silently falls
  back on bad input); `DENSE_TILE` accepts `0`/`128`/`256` and `DENSE_THREADS`
  accepts `0`/`256`/`512` (`0` = model default).
- Merge precedence: boolean overrides OR with programmatic options (env never
  clears a programmatic `true`), numeric overrides apply only when the
  programmatic field is `0` (explicit programmatic value wins).

`Qwen4ExpOptions.Validate(opts)` runs after the env merge and rejects conflicting
combinations explicitly rather than letting one boolean win implicitly:
`PrefillExpertRoute` non-Auto with `ForceMoEQ8`/`ForceMoEF32Grouped`,
`PackedHCDown` with `DisablePackedHCDown`, `MoEVerifySelected` with
`DisableMoEVerifySelected`, invalid `PrefillDenseTile`/`PrefillDenseThreads`
values, and negative `PrefillRowLimit`. Flat `Qwen4ExpOptions` A/B fields are
retained (rather than mass-renamed into a nested struct) with `Validate` to keep
reviews readable per the plan's compatibility allowance.

`SessionOptions` graph policy is tri-state via `SessionOptions.GraphMode`:
`GraphModeInherit` (0, default) resolves `EnableGraph || model.EnableGraph`
(preserving legacy `EnableGraph` callers), `GraphModeForceOn` forces capture on,
and `GraphModeForceOff` forces capture off even when the model was opened with
`Options.EnableGraph = true` (previously impossible because `EnableGraph` was
OR-ed). `NewSession` returns an error on an out-of-range `GraphMode`.

Runtime env whitelist (38 variables, all parsed at `OpenQwen4` and working in
production `yuuka` and `yuuka-server` binaries, not just test binaries):

| Env variable | Target setting / meaning |
| --- | --- |
| `YUUKA_QWEN4_PREFILL_ROW_LIMIT` | `Qwen4ExpOptions.PrefillRowLimit` (positive int) |
| `YUUKA_QWEN4_DENSE_TILE` / `YUUKA_QWEN4_DENSE_THREADS` | `PrefillDenseTile` / `PrefillDenseThreads` |
| `YUUKA_QWEN4_HC_COMBINE_NORM_RESTAGE` / `YUUKA_QWEN4_REDUCE_COMBINE_RESTAGE` | `m.runtimeEnv.HCCombineNormReRead` / `ReduceCombineRestage` (`HCReReadRow` stage mode) |
| `YUUKA_QWEN4_REDUCE_COMBINE_BLOCK` | `m.runtimeEnv.ReduceCombineBlock` fused reduce/combine row block cap |
| `YUUKA_QWEN4_HC_RECON` | `m.runtimeEnv.HCRestageRecon` HC norm reconstruction (default on, `"0"` disables) |
| `YUUKA_QWEN4_MTP_PROFILE` | `m.runtimeEnv.MTPProfile` per-phase MTP profile print (exact `"1"`) |
| `YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP` | `DisablePrefillSharedExpertOverlap` |
| `YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE` | `DisablePrefillPairWide` |
| `YUUKA_QWEN4_NO_MOE_OUT_F16` | `DisablePrefillMoEOutF16` |
| `YUUKA_QWEN4_NO_PREFILL_TAIL_FAST` | `DisablePrefillTailFast` |
| `YUUKA_QWEN4_NO_QSA_PIPELINE` / `YUUKA_QWEN4_NO_QSA_DENSE_SPLIT` | `DisablePrefillQSAPipeline` / `DisablePrefillQSADenseSplit` |
| `YUUKA_QWEN4_NO_GDN_ROWSPLIT` | `DisablePrefillGDNRowSplit` |
| `YUUKA_QWEN4_NO_HC_MIX_RETILE` | `DisablePrefillHCMixRetile` |
| `YUUKA_QWEN4_NO_DENSE_PREFETCH` | `DisablePrefillDensePrefetch` |
| `YUUKA_QWEN4_NO_MOE_F16_WIDE` | `DisableMoEF16Wide` |
| `YUUKA_QWEN4_NO_HC_COMBINE_NORM` | `DisablePrefillHCCombineNorm` |
| `YUUKA_QWEN4_NO_W8A8` | `DisablePrefillW8A8` |
| `YUUKA_QWEN4_NO_ATTENTION_FUSION` | `DisablePrefillAttentionFusion` |
| `YUUKA_QWEN4_NO_SHARED_EXPERT_FUSION` | `DisablePrefillSharedExpertFusion` |
| `YUUKA_QWEN4_NO_MOE_TILES` | `DisableMoETiles` |
| `YUUKA_QWEN4_NO_ROUTER_TILE` | `DisableRouterTile` |
| `YUUKA_QWEN4_DISABLE_HC_Q8` | `DisablePrefillHCQ8` |
| `YUUKA_QWEN4_DISABLE_DENSE_F16` | `DisablePrefillDenseF16` |
| `YUUKA_QWEN4_DISABLE_MOE_F16` | `DisableMoEPrefillF16` |
| `YUUKA_QWEN4_DISABLE_SSM_CONV` | `DisablePrefillSSMConv` |
| `YUUKA_QWEN4_DISABLE_REDUCE_COMBINE` | `DisablePrefillReduceCombine` |
| `YUUKA_QWEN4_DISABLE_QSA_PACKED` | `DisableQSAPacked` |
| `YUUKA_QWEN4_DISABLE_VERIFY_STREAMING` | `DisableVerifyStreaming` |
| `YUUKA_QWEN4_MOE_F16_REFERENCE` | `MoEF16ReferenceRoute` |
| `YUUKA_QWEN4_HC_NORM_BF16` | `HCNormBF16` (measurement-only numerics toggle) |
| `YUUKA_QWEN4_MTP_ADAPTIVE` | `MTPAdaptiveDepth` |
| `YUUKA_QWEN4_NO_DENSE_LARGE_RASTER` | `DisableDenseLargeRaster` (`n[3]` plain wide F16 raster override) |
| `YUUKA_GDN_ROW_PAIR` | `DisableGDNRowPair` (`"0"` disables row pair; `RECURRENT_CHUNK` `u[2]`) |
| `YUUKA_F32_ROUTER_ROWMAJOR` | `F32RouterOrder` (`"1"` row-major `u[2]=1`, `"0"` col-major `u[2]=2`) |
| `YUUKA_MMQ_DIRECT_J` | `MMQDirectTileJ` (`"32"`/`"64"` direct MMQ tile override `u[2]`) |

Harness-only `YUUKA_QWEN4_*` variables (read ONLY by `_test.go` benchmark/diagnostic
harnesses, never by model `Open`; catalogued in `config.TestOnlyEnvNames()` and
disjoint from runtime envs): `YUUKA_QWEN4_MOE_DIAG`, `YUUKA_QWEN4_COUNTS_DIR`,
`YUUKA_QWEN4_DUMP_DENSE_TENSOR`, `YUUKA_QWEN4_DUMP_DIR`, `YUUKA_QWEN4_DUMP_MOE_LAYER`,
`YUUKA_QWEN4_HC_DETAIL`, `YUUKA_QWEN4_MOE_VERIFY_SELECTED` (tri-state `"0"`/`"1"` in
harness), `YUUKA_QWEN4_EXPERT_ROUTE`, `YUUKA_QWEN4_FAST_NUMERICS` (harness
attribution toggle), `YUUKA_QWEN4_PACKED_HC_DOWN`, `YUUKA_QWEN4_NO_PAIR_FUSION`,
`YUUKA_QWEN4_ENABLE_GRAPH` (harness struct literal), `YUUKA_QWEN4_PROFILE_PREFIX`,
`YUUKA_QWEN4_PROFILE_ROWS`, `YUUKA_QWEN4_PROFILE_TOKENS`, `YUUKA_QWEN4_MTP_PROMPT`,
`YUUKA_QWEN4_MTP_TOKENS`, `YUUKA_QWEN4_MTP_CHUNK`, `YUUKA_QWEN4_MTP_DECODE`,
`YUUKA_QWEN4_MTP_DRAFT`, `YUUKA_QWEN4_SERVING_CONCURRENCY`, `YUUKA_QWEN4_SERVING_DECODE`,
`YUUKA_QWEN4_SERVING_EXACT`, `YUUKA_QWEN4_SERVING_GRAPH`, `YUUKA_QWEN4_SERVING_MTP`,
`YUUKA_QWEN4_SERVING_PREFIX`, `YUUKA_QWEN4_SERVING_PROMPT`, `YUUKA_QWEN4_SERVING_REQUESTS`.
All `YUUKA_TEST_*` variables are test-only by convention
(`config.IsTestOnlyEnvName`). The meta-test in `internal/config` verifies every
quoted `YUUKA_QWEN4_*`/`YUUKA_TEST_*` token in `_test.go` and every full token in
this document, `AGENTS.md`, and kernels/serving/testing docs is classified in
exactly one of runtime, C-side, or harness-only, and that lists are sorted and
disjoint. The same test enforces that no production `engine/gpu` file calls
`os.Getenv`/`os.LookupEnv`.

All four former C-side `getenv` variables have been migrated into the Go
`internal/config` runtime parser (`CEnvNames()` returns empty), and C++/HIP
kernel and bridge production sources contain **zero** `getenv` calls (enforced
by `tests/kernelpolicy.TestNoGetenvInKernelOrBridgeProduction`):
`YUUKA_F32_ROUTER_ROWMAJOR`, `YUUKA_GDN_ROW_PAIR`, `YUUKA_MMQ_DIRECT_J`, and
`YUUKA_QWEN4_NO_DENSE_LARGE_RASTER` are all parsed once at `OpenQwen4` into
`Qwen4ExpOptions` and emitted as plan fields.## 5. Execution model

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
`Options.MTPAdaptiveDepth` chooses the draft depth from the acceptance history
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
`Options.DisablePrefillTailFast` or `YUUKA_QWEN4_NO_PREFILL_TAIL_FAST=1`
selects the tier-1 tail. The fast route drifts from
the FP32 reference on the checkpoints measured so far, so it is gated on
numerics rather than on bitwise equality, and `--prefill-exact` (or
`Options.PrefillFastNumerics` left false) keeps the tier-1 route for A/B and
parity runs. Within the fast route, ABI 42's W8A8 blocked Q8_0 WMMA kernel
consumes tiled Q8 activations from the HC, SwiGLU, and quantize producers for
eligible Q8_0 dense projections, with a fused scaled-SiLU F16 epilogue for the
hyper-connection down projection and an F16-input up/read-mix; the shared Q8_0
pair keeps the legacy direct tiled down consumer because W8A8 measured slower
on that shape. `Options.DisablePrefillW8A8` (and `YUUKA_QWEN4_NO_W8A8=1`, parsed at model Open)
keeps the P2.4 row-major/direct route for A/B
measurement. `Options.PrefillRowLimit` overrides the cap for measurement, with
`qwen4MaxPrefillChunk` (16384) as the qwen4exp ceiling; the `yuuka` and
`yuuka-server` HIP backends read the same override from
`YUUKA_QWEN4_PREFILL_ROW_LIMIT`. On gfx1151 the fast route also overlaps the
Q8_0 shared-expert gate/up and down projections with the routed experts of the
same layer on a model-owned side stream (ABI 49 plan ranges, joined before the
reduce), while the subIn quantization stays on the main stream; the schedule
is bit-identical to the serial plan and
`Options.DisablePrefillSharedExpertOverlap` /
`YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP=1` restore the serial order. On the
gfx1151 fast route the beta/alpha paired projection also defaults to ABI 50's
`YUUKA_ROUTE_PREFILL_PAIR_WIDE` (route 1): the 64-output wide kernel computes
32 channels of both matrices per wave, shares one activation operand across
four WMMA accumulators, keeps panel-local accumulators, and packs generic
decoded weight spans directly into the WMMA operand layout; route 0 remains
the short-Q8_0 and A/B arm, and
`Options.DisablePrefillPairWide` /
`YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE=1` select it. Both routes are bit-identical.
When the fused routed-expert reduce is active, the down rows default to F16
(`YUUKA_OP_FLAG_MOE_OUT_F16`) so the reduce's vectorized half-read path reads
eight columns per lane through a 16-byte nontemporal load; the F16 rows are
the round-to-nearest image of the FP32 rows, so this route is not bit-identical
but repeated prefill is exact and the fast-route numerics gate records the
rounding; `Options.DisablePrefillMoEOutF16` /
`YUUKA_QWEN4_NO_MOE_OUT_F16=1` keep FP32 rows for A/B. The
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

Current ABI version is **53** (`YUUKA_HIP_ABI_VERSION` in
`backend/hip/bridge/yuuka_hip.h`). Historical ABI changes from earlier
versions (including the retired ABI 51 variant opcodes and per-version feature
introductions) are archived in [abi-changelog.md](abi-changelog.md); the rules
and table below describe only the current contract.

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
  (compile-time `static_assert` on `sizeof`/`offsetof` in `bridge.cpp`). The
  struct definition in §4 and header comments are descriptive; the header is
  authoritative.
- Opcode, route, short-name, base buffer-role, and capture metadata live in one
  source file, `backend/hip/bridge/ops.def`. C++ expands it with X-macros into
  `constexpr OpDesc kOpDesc[]` (`bridge.cpp`), which carries `code` and is
  checked at compile time by `static_assert` (slot index == `code` for every
  row, null `validate`/`dispatch` pairs for unassigned slot 0 and retired holes,
  paired non-null pointers for active rows). Go constants, route constants,
  `opFlagTail`, name tables, and role tables are generated into
  `backend/hip/opinfo_gen.go` by `scripts/gen_opinfo.py` (`go generate` in
  `backend/hip` or direct; `--check` verifies freshness) with `Op*`/`Route*`/
  `opFlagTail` bound directly to `C.YUUKA_*` constants and retired holes mapped
  to `unknown` with zero roles. Quantization route traits live separately in
  `quant_traits.def` -> `backend/hip/quant_traits_gen.go` (`gen_quant_traits.py`).
  The pure-Go `tests/opbindings` parity tests cross-check `ops.def`,
  `quant_traits.def`, header enums, generated Go tables, and C++ static
  assertions without requiring cgo.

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
  `p.ops` and parallel-range shadow state. `setOpFields` returns an
  `ErrInvalidArgument` error instead of panicking on over-length `n`/`u`/`f`/
  `off` slices.
- Kernel launcher policy boundary: `.hip` kernels and bridge production
  sources read **zero** environment variables (`tests/kernelpolicy` static
  gate), and every launch receives explicit variant, tile, split-count, and
  order parameters. Former C-side overrides and measured schedules are
  validated by `yuuka_plan_add` in explicit plan fields:
  F32 `GEMM` `u[2]` router grid order (`0` measured row/column cutoff at 512
  rows, `1` force row-major, `2` force column-major; `u[3]=0`); plain
  non-epilogue wide F16 `GEMM` `n[3]` dense large-raster opt-out (`0` or `1`,
  and `0` on fused SSM conv and other paths); MMQ `GEMM` `u[2]` direct Q8
  tile-J override (`0`/`32`/`64`) and `u[3]` swizzle override (`0` auto policy
  table, `1` force on, `2` force off); `RECURRENT_CHUNK` `u[2]` GDN K4 row-pair
  opt-out (`0` allow, `1` disable; `u[3]=0`); non-fused MMQ `MOE_GATE_UP` `u[2]`
  direct-all schedule (`0` flat, `1` direct-all; `u[3]=0`, ignored on fused
  `SWIGLU_Q8` which always passes `0`).
  Measured shape tables live in Go `SelectMoEMMQDirectAll`
  (`backend/hip/route_policy.go`) and host `mmq_policy.cpp`
  (`mmq_direct_q8_tile_j`/`mmq_direct_swizzle`); paged prefill attention split
  counts come from host `attention_prefill_measured_splits` (or explicit
  `PREFILL_SPLIT_*` flags). `position` in the `.hip` attention launcher is
  used only for KV window addressing, never for kernel variant choice.

**Graph capture eligibility (evaluated by `op_is_graph_capturable` in `bridge.cpp`):**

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
| 16 | `"gemm"` (`YUUKA_OP_GEMM`) | — (route 0 only) | `Replay` | weight, activation, output |
| 22 | `"attention_prefill"` (`YUUKA_OP_ATTENTION_PREFILL`) | 1: `attention_prefill_paged` | `Never` | activation, pool, pool |
| 23 | `"recurrent_chunk"` (`YUUKA_OP_RECURRENT_CHUNK`) | — (route 0 only) | `Replay` | state, state, activation |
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
| 52 | `"prefill_q8_0_pair"` (`YUUKA_OP_PREFILL_Q8_0_PAIR`) | — (route 0 only) | `Replay` | weight, weight, activation |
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
| 63 | `"qsa_attention"` (`YUUKA_OP_QSA_ATTENTION`) | — (route 0 only) | `QSARow1` | activation, pool, pool |
| 64 | `"cast_bf16"` (`YUUKA_OP_CAST_BF16`) | — (route 0 only) | `Replay` | activation, output, none |
| 65 | `"hc_write_norm"` (`YUUKA_OP_HC_WRITE_NORM`) | — (route 0 only) | `Replay` | accumulator, activation, activation |
| 66 | `"hc_up_read_mix"` (`YUUKA_OP_HC_UP_READ_MIX`) | — (route 0 only) | `Replay` | weight, activation, activation |
| 70 | `"argmax"` (`YUUKA_OP_ARGMAX`) | — (route 0 only) | `Replay` | activation, output, output |
| 73 | `"hc_up_read_mix_q8"` (`YUUKA_OP_HC_UP_READ_MIX_Q8`) | — (route 0 only) | `Replay` | output, activation, weight |
| 74 | `"hc_norm_quant_q8"` (`YUUKA_OP_HC_NORM_QUANT_Q8`) | — (route 0 only) | `Replay` | activation, weight, weight |
| 75 | `"moe_reduce_hc_combine_q8"` (`YUUKA_OP_MOE_REDUCE_HC_COMBINE_Q8`) | — (route 0 only) | `Replay` | accumulator, activation, control |
| 76 | `"hc_concat"` (`YUUKA_OP_HC_CONCAT`) | — (route 0 only) | `Replay` | activation, activation, output |
| 77 | `"dynamic_advance"` (`YUUKA_OP_DYNAMIC_ADVANCE`) | — (route 0 only) | `Replay` | none, none, none |
| 78 | `"hc_write_norm_quant_q8"` (`YUUKA_OP_HC_WRITE_NORM_QUANT_Q8`) | — (route 0 only) | `Replay` | accumulator, activation, activation |
| 79 | `"gemm_swiglu_q8_tiled"` (`YUUKA_OP_GEMM_SWIGLU_Q8_TILED`) | — (route 0 only) | `Replay` | weight, weight, activation |

Per-kernel dtype support, alignment floors, route-specific flags, and fusion
contracts are owned by [kernels.md](kernels.md) and must not be duplicated as
separate numbers here. Plan execution, side-stream parallel ranges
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
`engine/gpu.Open(model, opts, route)` and `engine/gpu.OpenQwen4(model, opts, q4)`
(and their `New*`/`NewQwen4Runtime*` helpers). Those constructors take no
`*gguf.Reader` parameter: `qwen35` populates `m.weights` from the binding list
(keys are the GGUF names referenced during `Load`, so unreferenced GGUF tensors
are never uploaded), and `qwen4exp` derives `qwen4WeightSpec` entries by
cross-checking every logical key, dtype, shape, packed byte-slice view, and
decoded `Floats` slice against `model.Bindings()` (fused parents contribute
explicit logical view names such as `blk.0.attn_qkv.weight` backed by their view
byte slices). Vector bindings retain both raw `Packed`/`DType` GGUF bytes and the
CPU-decoded `Floats` values; GPU kernels that consume packed vectors use `Packed`
while F32-vector kernels use `Floats`. `engine/gpu` production sources import
neither `gguf` nor `reader`. Models without bindings or with tampered byte views
fail explicitly. `qwen35` GPU `Model.outputName` is set at `Open` from
`model.OutputTied()` and used by decode and prefill plan builders
(`lmHeadWeightName`) rather than probing `m.weights["output.weight"]`; `qwen4exp`
likewise sets `outputName` from `model.OutputTied()`. For MoE prefill tile
selection, `SelectMoEPrefillPathTile` / `SelectMoEPrefillPathForcedTile` accept an
explicit planner `tileJ` (with `0` preserving the measured backend table for
callers that pass none), so the qwen4exp planner passes `qwen4MoEPrefillTile(rows)`
directly into route selection instead of overriding a backend-returned tile.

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
adapters in `serving/hipbackend` (`//go:build hip && linux`). Core `serving` has
no `gguf`, `model/*`, `tensor`, or `engine/gpu` imports and no cgo transitive
dependency under `-tags hip` (enforced by static gates and `go list`). Root
`engine` similarly imports no backend or model packages. Both directions are
pinned by `tests/kernelpolicy`.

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
`cmd/yuuka` and `cmd/yuuka-server` reference `modelload.DefaultPrefillChunk`
(512) for their default prefill chunk flags and `memory.ParseKVFormat` for KV
format parsing (so defaults stay unchanged and identical, with existing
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
`SnapshotCodec` plus `KVPageGeometry`. `SnapshotCodec` intentionally stays in the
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
block decoding. Model loaders, `engine/gpu`, and the root model packages use
`tensor/quant` directly for dtype capability and scalar encoding, so the model
layer has no dependency on `backend/cpu`. HIP quantization traits (`QuantTraits`,
`DecodeKind`, `DTypeTraits`, `AllQuantTraits`) live in `backend/hip` and are
generated into `backend/hip/quant_traits_gen.go` by
`python3 scripts/gen_quant_traits.py` from the single native
`quant_traits.def` table (CPU column excluded from HIP traits). Static gates in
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


