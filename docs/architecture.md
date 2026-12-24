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
decoding. `engine.MTPRuntime` is the optional built-in draft surface:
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
    yuuka_buffer * buf[16];
    uint64_t off[16];
    uint64_t n[6];
    uint32_t u[4];
    float f[4];
} yuuka_op;
```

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

- Compile HIP/C++ into a standalone shared library with a stable C ABI.
- Expose opaque handles and explicit status codes. Do not expose C++ objects,
  templates, or STL types to Go. `libyuuka_hip.so` exports only `yuuka_*` entry
  points: hidden visibility on all target sources plus the linker version
  script `backend/hip/bridge/yuuka_hip.map` hides C++ launchers and HIP-emitted
  kernel-handle and registration data objects.
- Version the ABI and reject incompatible libraries at startup. Go
  `RequiredABI` is `uint32(C.YUUKA_HIP_ABI_VERSION)` (never a hand-written
  literal).
- Opcode, route, short-name, base buffer-role, and capture metadata live in one
  source file, `backend/hip/bridge/ops.def`. C++ expands it with X-macros into
  `constexpr OpDesc kOpDesc[]` (`bridge.cpp`), which carries `code` and is
  checked at compile time by `static_assert` (slot index == `code` for every
  row, null `validate`/`dispatch` pairs for unassigned slots 0 and retired ABI
  51 holes, paired non-null pointers for active rows, and fixed `sizeof`/
  `offsetof` layout for `yuuka_op` (352 bytes on 64-bit with `route` at 8) and
  `yuuka_device_info` (416 bytes)). Go constants, route constants,
  `opFlagTail`, name tables, and role tables are generated into
  `backend/hip/opinfo_gen.go` by `scripts/gen_opinfo.py` (run via
  `go generate` from `backend/hip` or directly; `--check` verifies freshness)
  with `Op*`/`Route*`/`opFlagTail` bound directly to `C.YUUKA_*` constants and
  retired holes left as `unknown` with zero roles. `MOE_ROUTE` buffer roles
  reflect its actual first three slots (`logits`, selected expert `ids` as
  `RoleControl`, routing `weights` output) on both default and selected routes.
  The pure-Go `tests/opbindings` parity test cross-checks `ops.def`, header
  enums, generated Go constants/tables, C++ static assertions, and
  `gen_opinfo.py --check`.
- Wide fused Go plan builders take typed `Args` structs rather than positional
  buffer and `offsets [N]uint64` arrays: `HCWriteNormQuantArgs`
  (`AddHCWriteNormQuantQ8`), `HCUpReadMixArgs` (`AddHCUpReadMixQ8`), and
  `MoEReduceHCCombineArgs` (`AddMoEReduceHCCombineQ8`) pair every operand as a
  named `hip.BufferSlot{Buf, Off}` and select variants with enums
  (`Q8ActivationLayout`, `HCRestageMode`, `HCUpReadMixInput`,
  `MoEExpertRowFormat`, and `HCMixVariant` routes). The former wide `Mode`,
  `TiledMode`, and positional-offset overloads are removed; callers build
  `BufferSlot` fields directly without assembling offset arrays.
- Plan shadow consistency and field bounds: when `yuuka_plan_add` backfills
  `YUUKA_OP_FLAG_HC_PACKED_INPUT` onto the preceding producer op, Go `Plan.add`
  mirrors that flag into `p.ops[n-2].Flags` after a successful append so
  `Plan.Ops()` matches the flags the native plan executes; `Plan.Close` clears
  `p.ops` and parallel-range shadow state. `setOpFields` returns an
  `ErrInvalidArgument` error instead of panicking on over-length `n`/`u`/`f`/
  buffer slices (limits 6/4/4/16) or an `offsets` slice shorter than the buffer
  list.
- Keep kernel launch parameters and device pointers inside the backend; Go sees
  handles, sizes, and status values.
- ABI 21 reports packed BF16 HC down support for the opened device and native
  build through `yuuka_device_info`.
- ABI 22 adds the packed HC activation flag to the existing packed HC down GEMM.
  The plan validates and marks its preceding norm when the GEMM is appended.
- ABI 23 adds the F16 WMMA routed-expert prefill ops `MOE_GATE_UP_F16` and
  `MOE_DOWN_F16` with their compact-assignment argument layouts.
- ABI 24 adds the wide F16 dense GEMM path `YUUKA_GEMM_PATH_F16_128` to the
  existing `GEMM` opcode. It takes Q8_0, BF16, F16, Q4_K, Q5_K, Q6_K, or IQ4_XS weights with FP32
  activations at 128 or more rows.
- ABI 27 adds the two flags of the Phase 7 register-resident routed-expert
  route on the existing `MOE_GATE_UP_F16` / `MOE_DOWN_F16` opcodes:
  `YUUKA_OP_FLAG_MOE_F16_REFERENCE` selects the LDS weight-block reference
  route and `YUUKA_OP_FLAG_MOE_OUT_F16` writes the down rows as F16. No opcode
  was added.
- ABI 28 adds `MOE_REDUCE_HC_COMBINE_Q8`, the Phase 7 fusion of the
  routed-expert reduce, the hyper-connection residual update, and the next
  mixer's norm, Q8_1 quantization, and injection into one pass over the expert
  rows. It reuses `YUUKA_OP_FLAG_MOE_OUT_F16` for F16 expert rows, carries
  the norm-operand selection in `u[1]`, and selects the injection weight layout
  (Q8_0 default, or Q4_K/Q5_K/Q6_K) in `u[2]`.
- ABI 29 adds `YUUKA_OP_FLAG_F16_ACT` to the wide F16 dense GEMM path: buf1 is
  a pre-converted F16 activation copy, and `u[2]`/`u[3]` select the 128- or
  256-channel tile and the 256- or 512-thread wave layout. The F16 copy is the
  round-to-nearest image of the FP32 activations, so the route stays
  bit-identical to the FP32-activation form.
- ABI 30 adds `YUUKA_OP_FLAG_QSA_SINGLE_ROW` to `QSA_ATTENTION`: the 8:1 group
  keeps the single-row sparse WMMA tile instead of the four-query packed tile.
  No opcode was added.
- ABI 31 adds the fused SSM convolution. `YUUKA_OP_FLAG_SSM_CONV` lets the wide
  F16 dense GEMM epilogue apply the four-tap depthwise convolution and write the
  raw tile-boundary rows and the FP32 taps through the extra buffer slots;
  `YUUKA_OP_FLAG_SSM_CONV_APPLIED` lets `RECURRENT_CHUNK` patch that projection's
  boundary rows and skip the standalone convolution. No opcode was added.
- ABI 32 removes `yuuka_gemm_mmq_packed`, the benchmark-only predecoded Q6_K
  entry point. Its packed tile layout had no production producer or consumer;
  the `yuuka_q6k_prepack` benchmark prototype and the packed sweep cells were
  removed with it. No opcode was added or removed.
- ABI 25 adds the Qwen4 Q8_0 `HC_NORM_QUANT_Q8` and `HC_UP_READ_MIX_Q8` prefill
  hyper-connection ops. The chunk-policy and QSA
  work above it is plan-level selection and reuses existing opcodes.
- ABI 33 adds the `route` selector to `yuuka_op` (with a reserved alignment
  word) and expresses the MoE expert and LM head variants as routes on their
  base opcodes: `MOE_GATE_UP`/`MOE_DOWN` take `YUUKA_ROUTE_MOE_{GROUPED,
  GROUPED_WS,Q8,MMQ,F16,SELECTED}`, and `LM_HEAD` takes
  `YUUKA_ROUTE_LM_HEAD_{STREAMING,WIDE}`. The eleven variant opcodes
  (`MOE_GATE_UP_*`, `MOE_DOWN_*`, `LM_HEAD_WS`) are deprecated but still
  dispatch through the same validators for the compatibility window; the Go
  planner emits the base opcode plus the route, so a new route no longer adds
  an opcode. ABI 51 later removed the deprecated values.
- ABI 34 routes the remaining variant families: `GEMV`, `RMSNORM`,
  `RMSNORM_HEADS`, `ROPE`, and `EMBEDDING` take their `*_BATCH` route,
  `KV_WRITE` takes `YUUKA_ROUTE_KV_WRITE_{BATCH,PAGED,PAGED_BATCH}`,
  `ATTENTION` and `ATTENTION_PREFILL` take their `PAGED` route, and
  `MOE_ROUTE` takes `YUUKA_ROUTE_MOE_ROUTE_SELECTED`. The eleven variant
  opcodes they replace (`GEMV_BATCH`, `RMSNORM_BATCH`, `RMSNORM_HEADS_BATCH`,
  `ROPE_BATCH`, `KV_WRITE_BATCH`, `EMBEDDING_BATCH`, `KV_WRITE_PAGED`,
  `KV_WRITE_BATCH_PAGED`, `ATTENTION_PAGED`, `ATTENTION_PREFILL_PAGED`,
  `MOE_ROUTE_SELECTED`) stay declared and dispatch unchanged for the ABI 34
  compatibility window (removed in ABI 51). Plan-add also rejects a nonzero reserved word, which
  ABI 33 documented as required. The graph-capture policy is per route for the
  three opcodes whose dense and paged forms differ.

- ABI 35 adds `HC_CONCAT`, the batched FP32 interleave that builds the MTP
  draft block's `[rows*streams, 2*hidden]` input from `[rows,hidden]`
  normalized token embeddings and shifted `[rows,streams,hidden]` target
  hidden rows. It lets MTP prefill write draft KV in row blocks instead of one
  full draft-block step per prompt token.
- ABI 36 adds `DYNAMIC_ADVANCE`, the graph-only device update of the dynamic
  position slot by `n[0]` with no buffer slots. The MTP draft-step graph uses it
  to chain position updates without host scalar arguments; direct execution
  without the graph parameter buffer is rejected.
- ABI 37 adds the padded-bucket F16 routed-expert schedule.
  `YUUKA_OP_FLAG_MOE_F16_TILES` makes `MOE_ROUTE` write 16-row-padded compact
  buckets (padding rows are -1 with zero weights) and an occupied
  `(expert, token-tile)` descriptor list into `buf[9]`, using the new
  `yuuka_moe_f16_tiles_layout` helper; `MOE_GATE_UP_F16` and `MOE_DOWN_F16`
  consume the padded buckets and the `buf[7]` descriptor list, one workgroup per
  `(expert, token tile, channel tile)`. `YUUKA_OP_FLAG_MOE_LEGACY_SCATTER`
  restores the one-thread-per-expert ordered scatter for A/B measurement, and
  `yuuka_moe_padded_rows` gives the padded assignment-buffer bound. No opcode
  was added and the unpadded route remains the bit-exactness oracle.
- ABI 38 adds `YUUKA_OP_FLAG_F32_ROUTER_LEGACY` on the F32 2048->256 GEMM on
  path AUTO or WMMA for 1..4096 rows. It keeps the legacy 64x64 FP32 router
  tile instead of the wide 104x256 tile selected from 256 rows. Both tiles keep
  one ascending-K FP32 accumulator per output and are bit-identical; the flag is
  an A/B measurement switch and adds no opcode.
- ABI 39 adds `HC_WRITE_NORM_QUANT_Q8` (opcode 78), the prefill-only fusion of
  `HC_WRITE_COMBINE` and `HC_NORM_QUANT_Q8`: one workgroup updates a
  four-stream residual row, stages it in LDS, reduces the per-stream norm
  scales, and emits the Q8_1 digits, block scales, and next-mixer injection
  gates with the split kernels' arithmetic and reduction order. The updated
  residual and every output are bit-identical to the split pair. The injection
  input and output may share a buffer range; every other writable overlap is
  rejected. `Options.DisablePrefillHCCombineNorm` selects the split pair for
  A/B measurement.
- ABI 51 removes all 22 variant opcodes deprecated in ABI 33 and ABI 34
  (`GEMV_BATCH`, `RMSNORM_BATCH`, `RMSNORM_HEADS_BATCH`, `ROPE_BATCH`,
  `KV_WRITE_BATCH`, `EMBEDDING_BATCH`, `KV_WRITE_PAGED`, `ATTENTION_PAGED`,
  `KV_WRITE_BATCH_PAGED`, `ATTENTION_PREFILL_PAGED`, `MOE_ROUTE_SELECTED`,
  `MOE_GATE_UP_SELECTED`, `MOE_DOWN_SELECTED`, `MOE_GATE_UP_Q8`,
  `MOE_DOWN_Q8`, `MOE_GATE_UP_MMQ`, `MOE_DOWN_MMQ`, `LM_HEAD_WS`,
  `MOE_GATE_UP_GROUPED_WS`, `MOE_DOWN_GROUPED_WS`, `MOE_GATE_UP_F16`, and
  `MOE_DOWN_F16`). Their numeric values `17..21`, `24`, `26..29`, `44..45`,
  `47..51`, `67..69`, and `71..72` are permanently retired and must never be
  reused; surviving opcode numbers are not renumbered. Callers must submit the
  base opcode plus its route selector. `kOpDesc` keeps null placeholder rows at
  the retired indices and `yuuka_plan_add` rejects each retired code with
  `YUUKA_ERR_UNSUPPORTED` and an `unknown op code` message. Go's `opinfo` maps
  the holes to `unknown` and zero buffer roles. The direct C entry points
  `yuuka_gemv_batch` and `yuuka_lm_head_ws` remain available and construct the
  base opcode plus route internally.
- ABI 50 adds `YUUKA_ROUTE_PREFILL_PAIR_WIDE` (route 1) on the existing
  `PREFILL_Q8_0_PAIR` opcode. Route 1 computes 32 channels of both beta and
  alpha matrices per wave (64 outputs), shares one activation operand across
  four WMMA accumulators, uses panel-local accumulator arrays, and packs
  generic decoded weight spans directly into the WMMA operand layout; it
  requires a rank divisible by 32 and supports every dense dtype the op
  accepts. Route 0 keeps the 16-channel-per-matrix paired kernel; both routes
  are bit-identical. `Options.DisablePrefillPairWide` /
  `YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE=1` keep route 0 for A/B. The same release
  makes the fast-route fused-reduce F16 expert rows (existing
  `YUUKA_OP_FLAG_MOE_OUT_F16`) the default with a vectorized half-read reduce;
  `Options.DisablePrefillMoEOutF16` / `YUUKA_QWEN4_NO_MOE_OUT_F16=1` keep FP32
  expert rows for A/B. No new opcode is added.
- ABI 49 adds optional side-stream plan ranges. `yuuka_plan_add_parallel(plan,
  begin, end, join)` registers ordered, non-overlapping operation ranges whose
  ops run on a caller-owned side stream between plan-owned fork/join events;
  the main stream waits for the range's join event before operation `join`.
  Ranges must contain no tail operations and the join operation must not be
  tail; join and end must be within the current plan. The plan owns the
  per-range events and the caller owns both streams;
  `yuuka_plan_execute_parallel`, `yuuka_plan_execute_profiled_parallel`, and
  `yuuka_graph_create_parallel` execute or capture the schedule, while the
  plain `yuuka_plan_execute` and `yuuka_graph_create` entries run every op
  serially in plan order as a bit-identical fallback. The Go wrapper exposes
  `Plan.AddParallel`, `ExecuteParallel`, `ExecuteProfiledParallel`,
  `CaptureGraphParallel`, and `ParallelRanges`. The qwen4exp fast route uses
  one range per layer to overlap the Q8_0 shared expert gate/up and down
  projections with the routed experts;
  `Options.DisablePrefillSharedExpertOverlap` /
  `YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP=1` keep the serial schedule for A/B.
- ABI 48 adds `YUUKA_ROUTE_QSA_PIPE_UNSPLIT` (route 2) on `QSA_ATTENTION`.
  It keeps the P5.3 software-pipelined dense and sparse packed tiles but runs
  a window that crosses the selection budget through one whole-window dense or
  sparse launch. Route 0 now splits the pre-budget rows of such a window (when
  both sides have at least 64 rows) into a dense pipeline launch and the
  remaining rows into a sparse packed launch, which is bit-identical to the
  separate launches. `Options.DisablePrefillQSADenseSplit` /
  `YUUKA_QWEN4_NO_QSA_DENSE_SPLIT=1` select route 2 for A/B measurement.
- ABI 47 adds `YUUKA_ROUTE_GDN_ROWSPLIT` on `RECURRENT_CHUNK`. Route 1 runs
  the fused per-value-head row-split recurrence with one 256-thread block per
  value head, two value columns per lane over four 32-row key slices, four-token
  windows staged in LDS with three windows prefetched in registers, fused q/k
  L2 normalization and gate activations, and the fused gated RMSNorm epilogue.
  Its arithmetic is bit-identical to the prepared split-register route. Route 1
  requires state=128, an 8-byte aligned state offset, and no chunk/prepared
  scratch slots; route 0 keeps the existing chunkwise, prepared, and
  split-register selection. `Options.DisablePrefillGDNRowSplit` /
  `YUUKA_QWEN4_NO_GDN_ROWSPLIT=1` keep the prepared route 0 for A/B, and the
  chunkwise WY route remains selectable through buf12.
- ABI 46 adds `YUUKA_ROUTE_QSA_LEGACY` on `QSA_ATTENTION`. Route 0 runs the
  P5.3 software-pipelined packed F16 tiles on the fast 8:1 256-wide prefill
  route: dense windows use 16 query rows by two heads per block and sparse
  windows pack four query rows over their selected-block union, with 16-key
  tiles, transposed V in LDS, next K/V registers prefetched one tile ahead,
  S(next) overlapped with PV(cur), softmax(next) overlapped with staging
  V(next)/K(next+1), and LDS-only barriers. Route 1 keeps the pre-P5.3 dense
  WMMA route and four-query sparse tile for A/B measurement; the two routes have
  different rounding. Unknown QSA routes and a nonzero route on the selector or
  indexer ops are rejected at plan-add time. `Options.DisablePrefillQSAPipeline`
  / `YUUKA_QWEN4_NO_QSA_PIPELINE=1` select the legacy route.
- ABI 45 adds `YUUKA_ROUTE_HC_MIX_LEGACY` on `HC_UP_READ_MIX_Q8` and
  `YUUKA_HC_MIX_INPUT_SCALED_SILU` as its `u[1]` input selector. Route 0 stages
  16-token chunks of sigmoid gates and residual rows in the reused 32 KiB LDS
  and computes each 32-channel row with coalesced float4 loads/stores in the
  legacy four-stream reduction order; route 1 keeps the pre-P5.2 lane-shuffle
  epilogue, and `u[1]=1` folds `hc_scaled_silu(value, f[0])` into the FP32 input
  stage. Both routes and both input modes are bit-identical; the production
  route falls back to the legacy epilogue for a non-16-byte-aligned scales
  pointer. `Options.DisablePrefillHCMixRetile` /
  `YUUKA_QWEN4_NO_HC_MIX_RETILE=1` restore the legacy epilogue and standalone
  `HC_SCALE_SILU` pass for A/B.
- ABI 44 adds `YUUKA_ROUTE_GEMM_F16_LEGACY` on the wide F16 dense GEMM
  path. The default route runs the register-prefetched wide kernel: the next
  K64 activation tile and decoded weight spans are loaded/decoded into
  registers while the current stage's WMMA chain runs, with a `sched_barrier`
  before the matrix work and a commit at the stage boundary. Wide outputs with
  at least 16 256-channel blocks group four channel blocks per token tile in
  block order, while narrower outputs keep the weight-fastest order. The legacy
  route keeps the pre-P5.1 loop and launch order; both are bit-identical.
  `Options.DisablePrefillDensePrefetch` / `YUUKA_QWEN4_NO_DENSE_PREFETCH=1`
  selects the legacy route for A/B.
- ABI 43 adds `YUUKA_OP_FLAG_MOE_F16_WIDE` for the 512-thread wide-output
  F16 routed-expert tile on the tiled route: gate/up covers 128 gate plus 128
  up channels and down covers 256 hidden channels, sharing one activation
  stage across twice the output rows while keeping the per-wave accumulator
  tile and K order. The wide path prefetches one activation and packed IQ
  weight stage ahead, hoists the block scale, stages the IQ2/IQ3 codebook and
  sign-mask tables in LDS, and shares the 16-value IQ span decode between both
  half-waves; the result is bit-identical to the 256-thread tiled arm.
  `Options.DisableMoEF16Wide` / `YUUKA_QWEN4_NO_MOE_F16_WIDE=1` restores the
  narrow tiled route for A/B.
- ABI 42 adds the W8A8 blocked Q8_0 WMMA GEMM and short-tail kernel for tiled
  Q8 activations, plus `YUUKA_OP_FLAG_MMQ_TILED_LEGACY`,
  `YUUKA_OP_FLAG_MMQ_SILU_F16`, `YUUKA_OP_FLAG_Q8_TILED_OUT`, and
  `YUUKA_OP_FLAG_HC_INPUT_F16`. With `MMQ_TILED_ACT`, `GEMM` path MMQ with
  Q8_0 weights now dispatches the blocked kernel by default; the legacy flag
  keeps the direct tiled tile for A/B, the SILU flag fuses the HC scaled-SiLU
  F16 epilogue, and the HC flag makes `HC_UP_READ_MIX_Q8` read F16 low-rank
  rows. The tiled-output flag extends `QUANT_Q8_1`, `SILU_MUL_QUANT_Q8_1`,
  `HC_NORM_QUANT_Q8`, `HC_WRITE_NORM_QUANT_Q8`, and
  `MOE_REDUCE_HC_COMBINE_Q8` to write the 576-byte tiled layout directly while
  leaving the validated row-major scale buffer unwritten. Every native W8A8,
  tiled-producer, and F16 consumer output is bit-identical to the split route,
  and `Options.DisablePrefillW8A8` selects the P2.4 route for A/B.
- ABI 41 adds `GEMM_SWIGLU_Q8_TILED` (opcode 79), the fused Q8_0 shared-expert
  gate/up MMQ pair writing `silu(gate*x)*up` directly in the 576-byte tiled Q8
  activation layout (16 tokens x 32 values: two 256-byte WMMA-fragment halves
  plus 16 FP32 scales), and `YUUKA_OP_FLAG_MMQ_TILED_ACT` on the Q8_0 MMQ GEMM
  to consume that layout without a row-major Q8_1 pass. The pair's quantized
  tile and the tiled consumer's FP32 output are bit-identical to the split
  MMQ pair, `SILU_MUL`, `QUANT_Q8_1`, and row-major MMQ route. The same ABI
  adds `YUUKA_OP_FLAG_SWIGLU_OUT_F16` and `YUUKA_OP_FLAG_SILU_OUT_F16` so the
  shared-expert SwiGLU producer can write the down projection's F16 activation
  directly, matching `CAST_F16` byte for byte.
  `Options.DisablePrefillSharedExpertFusion` selects the split route for A/B
  measurement.
- ABI 40 adds `YUUKA_OP_FLAG_ATTN_NORM_ROPE` and
  `YUUKA_OP_FLAG_ATTN_KV_STORE` to the wide F16 dense GEMM. The first fuses
  per-head RMSNorm and RoPE into the query and indexer query projection
  epilogues; the second fuses the paged KV store, alone for the value
  projection and with the norm/RoPE mode for the key projection. The epilogues
  reproduce the split reduction order and RoPE arithmetic bit for bit, write
  F32/F16 KV rows as 16-byte vectors or Q8_0 rows through the split per-block
  quantization, and read the execution position so they are excluded from
  graph capture. `Options.DisablePrefillAttentionFusion` selects the split
  passes for A/B measurement. The 128-wide indexer key projection and its block
  pooling remain split.
ABI 17 lets a prefill HC norm write a packed BF16 copy alongside its FP32
output. ABI 19 lets both HC norm forms accumulate the four-channel injection
gate from the exact FP32 normalized registers into a caller-owned ping-pong
buffer, and lets the norm omit its FP32 copy when that fused injection is
active. The planner alternates the two injection buffers so a single plan
operation reads one and writes the other. The fused up/mix operation writes the
mixed row into the existing plan buffer. Compact MoE tiling and native sparse
QSA reuse device-local LDS within their existing operations. The operator and
dispatch details are described in the
[kernel contracts](kernels.md#57-hyper-connections).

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
- ABI 53 removes every remaining C-side environment read and launcher-embedded
  model-coordinate / position branches without changing `yuuka_op` layout
  (`sizeof(yuuka_op)` stays 352 bytes, `route` at offset 8). Explicit plan
  fields carry the former overrides and schedule variants, validated by
  `yuuka_plan_add`: F32 `GEMM` `u[2]` router grid order (0 measured row/column
  cutoff at 512 rows, 1 force row-major, 2 force column-major; `u[3]=0`); plain
  non-epilogue wide F16 `GEMM` `n[3]` dense large-raster opt-out (`0` or `1`, and
  must be `0` on fused SSM conv and other paths); MMQ `GEMM` `u[2]` direct Q8
  tile-J override (`0`/`32`/`64`) and `u[3]` swizzle override (`0` auto policy
  table, `1` force on, `2` force off); `RECURRENT_CHUNK` `u[2]` GDN K4 row-pair
  opt-out (`0` allow, `1` disable; `u[3]=0`); MMQ `MOE_GATE_UP` `u[2]` direct-all
  schedule (`0` flat schedule, `1` direct-all on non-fused SPLIT only, `u[3]=0`).
  Kernel launchers now only execute the passed variant/tile/split/order params.
  The IQ2_XXS `2048->512`, `rows=512`, `tile_j=32` direct-all schedule special
  case moved out of `moe_mmq.hip` into Go `SelectMoEMMQDirectAll`
  (`backend/hip/route_policy.go`) emitting `u[2]=1`; the Q4_K/Q5_K and Q6_K
  swizzle tables moved into `mmq_policy.cpp` `mmq_direct_swizzle` (pure host
  policy, override via `u[3]`). Paged prefill attention split count is computed
  by host dispatch policy `attention_prefill_measured_splits` (or explicit
  `PREFILL_SPLIT_*` flags) and passed to `launch_attention_prefill_paged_f32` as
  a plain split count, so the `.hip` launcher has no position-dependent variant
  choice. Paged prefill attention is non-capturable (`Never` capture policy), so
  HIP Graph replay is unaffected and behavior remains bit-identical for every
  position and explicit `PREFILL_SPLIT_*` flag.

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
union structs or `switch arch` blocks.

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
codebook tables. CPU decoding, Q8_0 encoding, reference matrix multiplication,
and `Supported(dtype)` live in `backend/cpu` (`cpu.DequantizeRow`,
`cpu.QuantizeQ8_0Row`, `cpu.MatVec(m, dst, x)`, `cpu.MatMul(m, dst, x, batch)`);
model CPU forward and loader code call `backend/cpu` directly with no
deprecated forwarders on `tensor` (Go forbids the import cycle
`tensor -> backend/cpu -> tensor`). HIP quantization traits (`QuantTraits`,
`DecodeKind`, `DTypeTraits`, `AllQuantTraits`) live in `backend/hip` and are
generated into `backend/hip/quant_traits_gen.go` by
`python3 scripts/gen_quant_traits.py` from the single native
`quant_traits.def` table (CPU column excluded from HIP traits). Static gates in
`tests/kernelpolicy` pin `tensor` importing no backend/model packages and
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


