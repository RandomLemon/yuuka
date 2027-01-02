# Serving and Scheduling

## 1. Scope

This document covers the request path above the model executor: admission,
batching, paged KV cache, HIP Graph replay, APIs, and observability. It assumes
the single-request GPU path is already correct and measurable.

The serving design provides:

- one loaded model served by a continuous scheduler with configurable active
  request, queue, batch, chunk, timeout, and concurrency limits;
- a reference-counted paged KV cache with per-request immutable block tables,
  shared prefix blocks, and explicit release on cancellation and failure;
- a prefix cache keyed by model identity, block size, KV format, and exact token
  prefix, with longest-prefix reuse and LRU eviction;
- iteration-level continuous scheduling, where prefill and decode steps are
  interleaved between requests;
- opt-in HIP Graph capture and replay for decode, with fallback to the plain
  stream path;
- an OpenAI-compatible chat API with SSE streaming, health, metrics, and
  profiling endpoints;
- request cancellation, request and queue timeouts, queue-depth backpressure,
  and graceful shutdown.

The scheduler does not compose one mixed-shape kernel batch across requests.
Aggregate decode throughput therefore stays close to the single-request rate;
concurrency improves admission and TTFT fairness rather than token throughput.

## 2. Serving architecture

```text
Request queue
      |
Admission and KV budget
      |
Continuous scheduler
   /            \
Chunked prefill  Decode
   \            /
GPU execution (prefill or decode plan)
      |
Sampling + streaming
      |
Response / cancellation / cleanup
```

The scheduler owns admission and batch composition. The executor owns the
model-specific prefill/decode loop. The memory manager owns KV blocks and
scratch. No layer may bypass admission to allocate KV blocks directly.

A queue-full rejection must be returnable as an HTTP error before the first SSE
event, so streaming starts only after the request has been queued.

Concrete adapters live in subpackages: `serving/cpu` provides the CPU reference
`Qwen35Backend` and `Qwen4ExpBackend` (`NewQwen35Backend[WithFormat]`,
`NewQwen4ExpBackend[WithFormat]`), and `serving/hipbackend` (built with
`-tags hip`) provides `Qwen35GPUBackend` and `Qwen4ExpGPUBackend` (constructors
take the loaded model and options, not a GGUF reader). The root `serving` package
holds only manager, task, stream, text, and contract types plus the
`BaseBackend`/`NewBaseBackend` adapter base and `stateSequence` stays in
`serving/cpu`; core `serving` directly imports none of `gguf`, `model/*`,
`tensor`, `engine/gpu`, or `engine/cpu`, and its transitive dependency closure
contains no `runtime/cgo` or project HIP/cgo package under both default and
`-tags hip` builds (`gguf` and `tensor` can appear transitively through
`tokenizer`; the boundary is the direct-import rule plus the cgo-free closure,
pinned by AST and `go list -deps` checks in `tests/kernelpolicy`). GPU sessions are returned directly as
`serving.Sequence` / `serving.MTPSequence` (`*gpu.Session` and
`*gpu.Qwen4Session` satisfy the method sets natively; the former pure-forwarding
wrappers and `GPUModel()` test escape hatch are removed). `Manager` also exposes
`Done()` and `PurgePrefixCache()` for lifecycle/cache observation.

## 3. Request lifecycle

| State | Meaning | Exit conditions |
| --- | --- | --- |
| **Queued** | Accepted but not yet admitted | Admitted, rejected, timed out, client cancelled |
| **Prefill** | Prompt chunks are being processed | Prefill complete, cancelled, failed |
| **Decode** | Tokens are being generated | Stop condition, max tokens, cancelled, failed |
| **Finishing** | Stream flush and prefix insertion | Response completed |
| **Closed** | Resources released | Terminal state |

Each request carries a stable ID used by logs, metrics, cancellation, and
cleanup. A request that fails or is cancelled releases its block table, task, and
stream state exactly once. Cancellation is observed between model steps; a
prefill chunk or decode step already submitted to the device completes first.

## 4. Admission and budgets

Admission prevents overcommit and keeps latency predictable. It accounts for:

- **Token budget:** prompt plus requested output tokens, bounded by the
  configured context length.
- **KV budget:** blocks required for prompt plus output positions, checked
  against the configured context before queueing. The context is clamped to the
  allocator capacity when the manager is constructed, so requests that fit the
  context fit the pool in isolation. A prefix hit can reduce the actual
  allocation but does not reduce the conservative estimate.
- **Concurrency limit:** active requests and queue depth.

Scratch and graph workspace are allocated per session after admission; their
sizes are bounded by the model geometry and configured chunk size, not by a
separate admission budget.

Admission policy:

- A request whose prompt alone consumes the whole context is rejected with
  `context_length_exceeded`.
- A request whose block table cannot be allocated, including a pool exhausted by
  concurrent requests or retained prefix entries, is rejected with
  `insufficient_capacity`.
- A full queue is rejected with `server_overloaded` and `Retry-After: 1`.
  Streaming requests receive the HTTP error when rejection happens before the
  first SSE event; errors after streaming starts use an SSE error event.
- Output tokens are clamped to the remaining context; a request is not rejected
  solely because the requested output budget exceeds the remaining positions.
- A request that fails allocation fails alone; the schedule keeps running and the
  slot is released.

### 4.1 Server limits

| Flag | Default | Meaning |
| --- | --- | --- |
| `--ctx` | 4096 | Maximum prompt plus output positions per request |
| `--block-size` | 16 | KV block size in tokens |
| `--kv-blocks` | derived | Total KV blocks; the default includes headroom per request for prefix copies and cache entries |
| `--max-concurrency` | 4 | Maximum active requests |
| `--max-queue` | 64 | Maximum pending requests |
| `--prefill-chunk` | 512 (`prefill.DefaultChunk`) | Prompt tokens per prefill opportunity (`0` selects shared `modelload.RecommendedPrefillChunk`; negative rejected) |
| `--prefill-exact` | false | Keep the tier-1 bitwise `qwen4exp` prefill route instead of the fast default |
| `--no-packed-hc-down` | false | Keep the original HC down projections for `qwen4exp` HIP prefill |
| `--request-timeout` | 5m | Per-request deadline, including queue wait |
| `--queue-timeout` | 30s | Maximum time a request may remain queued |
| `--prefix-cache` | true | Enable prompt prefix caching |
| `--prefix-entries` | 64 | Maximum cached prompt prefixes |
| `--prefix-blocks` | 0 (pool bound) | Maximum blocks held by the prefix cache |
| `--prefix-state-mb` | 0 (unlimited) | Maximum host MiB retained by cached prefix snapshot state and logits (`0` unlimited; negative rejected) |
| `--graph` | false | Enable HIP Graph capture/replay with fallback, including the qwen4exp draft step |
| `--mtp-draft` | 0 | Greedy qwen4exp MTP draft tokens per request (0 disables) |
| `--mtp-checkpoint-mb` | 512 | Aggregate per-session MTP checkpoint and draft-state budget in MiB |
| `--kv-type` | f16 | Main KV storage format, one of f16, f32, and q8_0 |
| `--model-key` | file SHA-256 | Override the prefix-cache model identity |
| `--read-header-timeout` | 10s | HTTP header read timeout |
| `--read-timeout` | 30s | HTTP header+body read timeout |
| `--idle-timeout` | 60s | HTTP keep-alive idle timeout |
| `--stream-write-timeout` | 10s | Per-write SSE deadline (`0` disables) |
| `--shutdown-timeout` | 15s | Shared HTTP + scheduler graceful shutdown budget (must be positive) |
| `--pprof-addr` | empty (off) | Separate listener address for `/debug/pprof/*` |

The HTTP request body limit is 8 MiB; larger bodies return HTTP 413 with
`request_too_large`. The decoder accepts exactly one JSON value, so trailing
data after the request object is rejected with `invalid_request`. Effective
limits are reported in the `limits` object of `/healthz` and as `yuuka_*` gauges
on `/metrics`. Rejected requests include an opaque request ID.

`Request.StopTokens` and explicit `StopStrings` combine with tokenizer EOS
unless `IgnoreEOS` is set. Backends may also implement the optional
`DefaultStopTokens() []int32` provider interface (`serving.DefaultStopTokenProvider`):
task construction merges those model-specific stop tokens (for `qwen4exp` the
PLE EOS from `Config.DefaultStopTokens()`, implemented by both `serving/cpu` and
`serving/hipbackend` qwen4 backends) into the stop set when `IgnoreEOS` is false.
CLI and server no longer patch PLE EOS into `StopTokens` themselves; direct
`engine.NewWithRuntime` and `serving.NewManager` callers get the same stop set.

`/healthz` also includes `effective_config` (merged `Manager.EffectiveConfig()`
plus `server_backend`, `mtp_draft`, and `configured_graph`): `engine_backend`,
`abi` (HIP ABI version on HIP backends), `graph`/`configured_graph`, `mtp_draft`,
`prefill_chunk_rows` (when reported by backend), `prefill_row_limit`,
`prefill_fast`, `reencode_prefill_q8`, `packed_hc_down`, `kv_format`,
`indexer_kv_format` (HIP `qwen4exp`), `env_overrides` (sorted names only of applied
runtime env vars — never values), `context_size`, `block_size`, `kv_blocks`, and
queue/cache flags. `/metrics` exposes a constant gauge
`yuuka_effective_config_info{backend=...,graph=...,kv_format=...,prefill_mode=...} 1`
and startup logs `effective config: ...` once. Only production qwen4exp runtime
overrides are parsed once in `OpenQwen4` via `internal/config`; measurement/A-B
variables are test-only harness inputs (see `architecture.md` 4.3).
CLI and server share `modelload.RecommendedPrefillChunk` for automatic prefill
chunk choice: both use `512` by default, the CLI applies the measured 1024-row
`gfx1151` Qwen3.5 `Q4_K_M` F16-KV geometry rule when `--chunk-size` is not
explicitly set, and an explicit positive `--prefill-chunk` (server) or
`--chunk-size` (CLI) always overrides auto selection.

`modelload.NewHIPRuntime` applies `modelload.RecommendedQwen4ExpPrefillChunk` to
the `qwen4exp` HIP runtime, using `runtime.DeviceArchitecture()` for the `gfx1151`
test and the caller's prompt length. From 1024 prompt tokens upward it selects a
2048-row submission. Measured on `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` with one warmup
and three timed repetitions, a 2048-row submission is 11.8 % faster at 2048
tokens (`0.811 s` against `0.7155 s`) and 11.0 % faster at 8192 tokens
(`3.533 s` against `3.144 s`); below 1024 tokens a submission is
`min(chunk, remaining prompt)`, so the fallback keeps a short prompt from
reserving a 2048-row workspace. The server resolves its chunk before any request
arrives and therefore keeps 512.

Known defect: the `qwen35` branch of `NewHIPRuntime` passes `l.Arch`, which is
the GGUF `general.architecture` string, to `RecommendedPrefillChunk`, whose
`gfx1151` test therefore never matches on that path. The measured 1024-row
`qwen35` rule is consequently inert in the CLI. The `qwen4exp` branch uses the
device architecture and is unaffected. Correcting the `qwen35` branch changes
that model's default chunk and needs its own measurement first.

## 5. Scheduling modes

| Mode | Goal | Batch policy |
| --- | --- | --- |
| **Latency** | Minimize TTFT and TPOT for one user | Small batches; prioritize the active request; avoid unnecessary prefill interleaving |
| **Throughput** | Maximize aggregate tokens/s | Iteration-level interleaving; interleave prefill and decode within budget. Fused multi-request batching is deferred. |

A mode must not change model semantics or numerical results. The implemented
mode is decode-priority continuous scheduling; a separate latency/throughput
switch is not exposed.

### 5.1 Scheduling policy

- Decode steps have priority over new prefill work to protect TPOT.
- Prefill is split into chunks; a long prompt cannot occupy the GPU for an
  unbounded period while other requests are decoding.
- A newly admitted request receives a bounded prefill opportunity, then yields
  to pending decode work.
- Ready decode requests are rotated so every request gets a step.
- Metrics and per-request results record queue wait, prefill, decode, and
  sampling separately.

## 6. Iteration-level continuous scheduling and chunked prefill

Iteration-level continuous scheduling admits new requests between decode steps
rather than waiting for the entire batch to finish. The active set is recomposed
as requests arrive, complete, or cancel.

Requirements:

- Batch composition is explicit and observable.
- Per-request sequence lengths and block tables are passed to the kernels.
- There is no padded lane because requests are not fused into one kernel batch;
  each request's plan sees only its own table and positions.
- A request removal does not invalidate the KV blocks of other requests.
- Chunked prefill uses the same causal attention semantics as full prefill; the
  paged prefill kernel enforces the causal limit across chunk boundaries.
- Prefill and decode alternate rather than sharing a mixed-shape step. Fused
  mixed prefill/decode batching is out of scope.
- Prefill and decode are submitted to the same explicit model stream, so ordering
  is deterministic.

## 7. Paged KV cache

### 7.1 Configuration

- `F16` keys and values by default. `--kv-type f32` and `--kv-type q8_0` select
  opt-in `F32` and `Q8_0` pools on CPU and HIP. The prefix-cache model key
  includes the format, and the `F32` path remains the numerical baseline.
- HIP paged prefill attention selects the FP16 MMA kernel, a long-prefix
  split-key form, or the tiled fallback according to [kernels.md](kernels.md);
  all forms read the same paged KV layout.
- Configurable block size; the server and benchmark default to 16 tokens.
- One allocator per model with a fixed block count derived from context and
  concurrency, or set explicitly.
- Per-request block table mapping logical positions to physical blocks.
- The model and kernels address KV only through the block table; model code
  never sees physical block placement.

The `qwen4exp` CPU and HIP serving backends store main KV and compressed
QSA indexer keys under the same page IDs. Indexer keys use F16 with F16 or
Q8_0 main KV and F32 with F32 main KV. Page size must be divisible by every
QSA compression ratio, including ratio 4 for Qwen3.8-Flash-Next.

### 7.2 Components

| Component | Responsibility |
| --- | --- |
| **Block allocator** | Allocate, free, and reuse fixed-size blocks; track free capacity |
| **Request block table** | Map logical positions to physical blocks for each layer |
| **Reference counting** | Share blocks for prefix caching; free only at the last release |
| **Prefix cache** | Identify and reuse common prompt prefixes |
| **Cancellation cleanup** | Release all blocks owned by a cancelled or failed request |
| **Eviction** | Reclaim cached blocks under memory pressure |

### 7.3 Invariants

- A block is freed exactly once; double release is an error.
- A block is not returned to the free list while any request or cache entry
  still references it.
- Kernel reads never cross a block boundary without the block table; the paged
  attention and KV-write kernels resolve every position through the table.
- The block table is fixed for the duration of a request. All required blocks
  are allocated at admission, so a submitted step never reallocates the table.
- KV writes for a token occur before any later decode step reads that token;
  both run on the same explicit stream.
- A request cannot observe blocks belonging to another request. Blocks shared
  with the prefix cache are read-only; a partially shared last block is copied
  before the request writes past the cached prefix.

### 7.4 Prefix cache

A prefix-cache entry represents one complete prompt processed by an earlier
request.

- **Key and capability tag:** the map key pairs a digest (over a cache version
  tag, model identity supplied by the server (by default GGUF file SHA-256 plus
  KV format), block size, token count, and every token) with a snapshot
  capability tag: `""` (untagged, plain snapshots) or `"mtp"` (MTP draft
  envelopes, via `InsertTagged("mtp", ...)`). Plain and MTP entries for the exact
  same token sequence therefore coexist in the map and never overwrite one
  another. `Lookup(prompt)` searches all tags for the longest token match (ties
  prefer untagged entries deterministically) and compares the full token slice,
  so a hash collision cannot produce incorrect reuse. `LookupFiltered(prompt,
  accept)` returns the longest match whose `accept(state)` predicate passes.
- **Payload:** block references covering the prompt, the recurrent
  convolution/matrix state snapshot at the prompt boundary, and the logits for
  the last prompt token. The logits let a full-prompt hit sample immediately.
- **Split and partial final block (`Table.SplitPrefix`):** `SplitPrefix(positions,
  copyBlock)` returns `ceil(positions/blockSize)` independently owned block
  references for the caller (for `cache.Insert` or direct `Release`) while
  leaving `t.blocks` at its original length and absolute indices so `Map(pos)`
  stays valid for every position the table maps (including `pos >= positions`
  and after further `Cover`/`Grow`). Full prefix blocks are shared with the
  cache via `Retain` (they are read-only). For a non-aligned prefix, `copyBlock`
  copies the partial block into a fresh block `newID`, `t.blocks[need-1]` is
  replaced in place with `newID` (kept by the table for its own writes), and the
  original partial block's reference transfers to the cache. Subsequent decode
  writes into the table never touch the cached partial block. `table.Release()`
  releases only the table's own references and aggregates any block release
  failure instead of dropping it; every caller must release its returned slice
  (or insert it into a cache). Serving's `finalize` inserts and releases the
  table, and on insert rejection releases every returned block reference.
- **Teardown observability:** a double release or allocator invariant violation
  is returned by `Table.Release`, `Match.Release`, cache `Purge`, and rollback
  paths. The scheduler counts task `Close` failures in `Metrics.TeardownErrors`
  and logs them with the request ID; the serving manager aggregates its own
  release failures, prefix-cache `release_errors`, and the scheduler counter
  into `serving.Metrics.TeardownErrors`. Teardown is best-effort: request
  results and `finish_reason` are unchanged, but `/healthz` reports
  `status: "degraded"` with HTTP 503 and a `teardown_errors` count once a
  teardown error has been observed.
- **Eviction:** least-recently-used. When the allocator has no free block it
  invokes `EvictBlocks` under `evictMu` without holding `a.mu`. `EvictBlocks`
  skips entries with no immediately releasable block (no block at `Refs == 1`,
  e.g. all blocks are also held by active requests) and evicts other LRU entries
  until enough **actual** blocks reach reference count zero. It returns the real
  number of blocks freed to the free list, not `len(entry.blocks)` of shared
  entries. `Allocator.Acquire` runs the evictor at most once per attempt and
  verifies an actual free-list block appeared; if no block was freed it returns
  `ErrOutOfBlocks` rather than cascade-evicting unrelated cached entries. Shared
  entries that could not be freed remain in the cache.
- **Transactional insertion:** `Insert` / `InsertTagged` check hard capacity
  limits and simulate LRU victims (excluding an existing entry with the same
  key+tag) before removing anything. Commit happens only when the new entry is
  guaranteed to fit `MaxEntries`, `MaxBlocks`, and `MaxStateBytes`; a rejected
  insert (`ErrCacheFull` or argument validation failure) leaves existing cache
  entries, LRU order, and caller block references untouched.
- **Host state-byte budget:** `PrefixConfig.MaxStateBytes` caps the aggregate
  `len(state)+len(logits)` bytes retained by cached entries (`0` is unlimited
  for compatibility). It is exposed on `serving.Options.PrefixStateBytes` and
  the server `--prefix-state-mb` flag (default `0`). Without a bound, cached
  MTP envelopes can pin multiple GiB of host RAM (each embeds a full YQ4S
  snapshot, about 93 MiB class for the 35B model, and dual plain/MTP tags can
  double the entry count per prompt); deployments enabling MTP traffic should
  set a conservative bound.

Hit rate and cache occupancy are reported by `/metrics`. `CacheStats` reports
`StateBytes` and `MaxStateBytes` alongside entry and block occupancy.

**Open question: plain→MTP prefix upgrade (mixed greedy/non-greedy traffic).**
Plain requests can restore MTP-tagged entries, but an MTP request accepts only
MTP-ready entries. For the same prompt cached only as a plain entry, the MTP
request misses and fully re-prefills the target even though the target KV
blocks are reusable; the draft sidecar and draft KV rows are missing. Under
`--mtp-draft`, mixed greedy/non-greedy traffic caches the same prompt under
both tags, and "plain first, MTP second" sequences lose all prefix benefit.
This is the documented current limitation (option C). Options considered:

- **A (candidate experiment):** when the model has an MTP block, plain prefill
  also builds draft KV so every cached entry is MTP-ready. Plain requests pay
  the draft-KV overhead; it must be measured before adoption.
- **B (rejected as uneconomical):** rebuild draft KV from plain cached blocks.
  The draft KV needs every target hidden row, which requires re-running the
  trunk; expected to cost as much as a fresh re-prefill without the benefit.
  Record the rejection rationale and do not implement without new evidence.
- **C (current default):** keep the status quo and document that MTP requests
  fully re-prefill after plain-only cached prefixes in mixed traffic.

Decision gate: measure option A's prefill overhead against its prefix-hit
benefit on gfx1151 with recorded model hash, quantization, ROCm/driver version,
warmup, and repetitions before changing behavior. Option A remains a follow-up
experiment; this round lands only option C's documentation.

For `qwen4exp`, page copy-on-write copies both main KV and compressed indexer
keys. The versioned YQ4S snapshot also carries PLE token and convolution
history and the raw indexer keys of each incomplete QSA block. Restore
validates the snapshot against the absolute prefix position.

## 8. HIP Graph

The plain HIP stream path is the default and remains correct without graph
capture. Replay is opt-in and is introduced only after the decode host path is
measured.

Behavior:

- The decode plan is captured at its first eligible decode step and instantiated
  once per session.
- The captured graph addresses weights, activations, KV pools, the session block
  table, and the dynamic parameter buffer, all of which have stable addresses
  for the session lifetime.
- Kernel arguments do not change between replays. A small device buffer supplies
  the current token and position; it is uploaded on the same stream before the
  graph launch. The qwen4exp MTP draft step is a second captured graph on a
  `qwen4exp` session: its embedding reads the device token slot, and its
  trailing `DYNAMIC_ADVANCE` op increments the device position slot after each
  replay (ABI 36), so a draft chain of any depth replays graph nodes without a
  per-token host update. A parameter-upload or first-launch failure retires the
  draft graph and falls back to the plain draft plans.
- Before replay the runtime verifies that the session is open, the position is
  inside capacity, the block table covers the next position, and the dynamic
  buffer is valid.
- If capture, parameter upload, or launch fails before submission, the
  session can retry the step through the plain plan after cleanup completes.
  The runtime synchronizes the stream after a successful launch. A completion
  failure requires state recovery before any further execution.
- Prefill plans are not captured; the decode shape is the stable replay class.
- Graph resources are released with the session before the model.

Replay is not a default because the measured benefit depends on the context and
the host launch path; the model reports record the current measurements.

## 9. API surface

### 9.1 CLI

The CLI supports loading a GGUF model, single-prompt generation (including
stdin input), inspection, benchmark, and a diagnostic NPU-probe mode.
`yuuka run` and `yuuka bench` accept `--backend`, `--kv-type`, `--graph`,
`--speculative`, and the chunk and sampling controls. `--graph` opts into HIP
decode replay. `--speculative` requires a greedy sampler and a runtime with
all-row logit verification and state rollback. `--npu` records the NPU
capability result and falls back to the selected backend; it is diagnostic only,
and NPU support is a future task. Serving uses `yuuka-server`, which also
accepts `--kv-type` and `--npu`.

`yuuka inspect` accepts `qwen4exp` GGUF shards and reports the model topology,
packed weight sizes, and F16 cache budgets. `yuuka run`, `yuuka bench`, and
`yuuka-server` support `qwen4exp` on CPU and HIP. The CLI and server stop
generation on the tokenizer EOS or the PLE reset token. Benchmarks ignore both
stops to measure a fixed decode length. All three entry points select the
[packed HC down route](kernels.md#52-prefill-matmul) when eligible.
`--no-packed-hc-down` selects the original HC path for comparison. `yuuka run`,
`yuuka bench`, and `yuuka-server` take the `qwen4exp` fast prefill route for
plans of at least 128 rows by default, and accept `--prefill-exact` to keep the
tier-1 bitwise route for A/B and parity runs. Standalone shorter prompts keep
tier 1; a final tail of 16..127 rows after a fast chunk uses the lower-row fast
tail route by default, and `Qwen4ExpOptions.Tuning.Prefill.DisableTailFast`
(or its test-only harness env) keeps the tier-1 tail for A/B. The fast route accepts up to 2048 rows per submission, while the default
`--prefill-chunk` of the CLI and server stays 512, so a caller must raise the
option to use the larger chunk. The flag changes nothing for the other
architectures, whose prefill planner is unchanged.

#### 9.1.1 MTP speculative decode (qwen4exp)

`qwen4exp` models with a trailing MTP draft block expose a greedy speculative
loop. A cycle proposes up to `maxDraft` tokens with the draft head, verifies
them against the target, and emits the accepted prefix plus the target's
correction token. The emitted tokens are exactly the plain greedy continuation;
a draft error only costs speed.

The cycle keeps its state on the device. The target's non-paged sequence state
is copied into a per-session device checkpoint (about 93 MiB for the 30
recurrent layers) instead of the former host round trip, the draft indexer-tail
checkpoint is also kept on device, and the draft hidden chain is a
device-to-device copy per step. The draft head and verify return one int32
argmax per row instead of a full logit row. Draft tokens also chain on the
device: each step's argmax is copied on the stream into the next step's token
slot and into a per-step token array, consecutive draft steps queue without a
host wait or download, and one completion event plus one int32 download finish
the whole chain. With `Options.EnableGraph` the draft step also captures into a
HIP Graph that reads the device token and position slots and runs a trailing
`DYNAMIC_ADVANCE` position update, so a chain of any depth replays the captured
step per token; capture, parameter-upload, or first-launch failure falls back
to the plain draft plans. After verification the draft KV for the emitted rows
is rebuilt by one batched key/value/indexer-key submission of the MTP prefill
plan instead of a full draft-block run per emitted token. The rebuilt state
keeps the next draft position at `base.pos + len(emit) - 1` and the pending
hidden row at the target row before the last emitted token (the old
`targetPending` for a one-token band), matching a fresh prompt replay; a partial
acceptance restores the device checkpoint and replays only the accepted
prefix. The checkpoint is a measured trade: it beats the host snapshot at every
measured context, but it is per-session storage and grows with the recurrent
state.

The compact MoE router emits each expert's assignments in ascending routing-slot
order, so repeated prefill runs of a prompt are deterministic; the MTP prompt
target plan produces the same last-token logits as plain prefill by running the
last layer's full FFN for the draft hidden rows and replaying the final row
through the plain-prefill cropped single-row path. The emitted tokens are
therefore exactly the plain greedy continuation on the production fast route as
well as tier 1.

The small-batch verify plan (rows 2..`maxSpecDraft`) takes a dedicated route
that does not depend on the 128-row fast-prefill floor. Every dense projection
with a streaming-aligned input uses the packed-span multi-row matvec, including
the narrow hyper-connection, router, shared-expert, and narrow recurrent
projections that otherwise take the scalar batched GEMV; the all-logits output
head uses the same streaming head; and the hyper-connection norm fuses the
Q8_0/BF16 injection. The rows 2..16 shared-expert gate/up and beta/alpha pairs
use the multi-row pair form (packed-span for rows 2..5, multi-row streaming
tile pair for rows 6..16), which is bitwise equal to the separate streaming
matvecs (the shared pair also fuses the SwiGLU product); `Options.NoPairFusion`
restores the split launches. `Qwen4ExpOptions.Tuning.Prefill.DisableVerifyStreaming`
restores the tier-1 dense routes for A/B measurement. The routed experts take
the selected-expert multi-row route with a multi-row selected router on the
production fast route; `Qwen4ExpOptions.Tuning.MoE.DisableVerifySelected` restores the grouped
work-tile route and `Qwen4ExpOptions.Tuning.MoE.VerifySelected` forces the selected route on
the tier-1 path. The verify profile (`Qwen4ExpOptions.Tuning.MTP.Profile`, or its test-only
harness env) reports
separate verify, draft, and rebuild timings split by opcode, route, shape, row
count, and projection.

`Qwen4ExpOptions.MTPAdaptiveDepth` chooses the draft length from the recent
accepted/drafted ratio and the measured cycle wall time and emitted tokens for
each depth. The production route starts at depth 4 at every recorded context
(128..8192 prompt tokens) and backs off to depth 3 when the acceptance gate
falls, probing depth 4 again after a bounded hold. At contexts of at least 1024
tokens with persistently low depth-3 acceptance it probes depth 2 for four
cycles and keeps depth 2 only when its measured emitted-token rate beats depth
3 by the recorded margin, so the choice follows the verify-row attention cost
at the current context and the sequence's acceptance history. It needs a
caller `maxDraft` of at least four to reach the deeper chain, and the caller's
`maxDraft` (or `MTPDecodeCycle` `limit`) is always a ceiling rather than the
chosen depth. The controller lives on the session and is shared by the
built-in loop and the serving cycle API, so `YUUKA_QWEN4_MTP_ADAPTIVE=1` takes
effect on the server MTP path as well as the CLI and engine loop; it is reset
at prompt boundaries, reset, and restore. The all-logits verify plan is cached
per row count, so a depth change does not rebuild it.

MTP prefill builds prompt-side draft KV in batched submissions of at most 512
rows. The target hidden rows are shifted on the device (row 0 uses the previous
chunk's last target hidden, later rows use the preceding target row) and the
draft plan stops after the key, value, and indexer-key writes; the draft
queries, attention output, FFN, MoE, and head are skipped because prefill
discards them. The rolling target hidden row and pending draft rows stay in
device buffers, so a chunked prompt runs with one synchronization per draft-KV
block instead of one synchronization and full draft-block step per token.

`engine.MTPRuntime` is the optional engine surface for the built-in loop:
`HasMTP` reports whether the runtime loaded a draft block and `GenerateMTP`
resets, prefills, and runs the greedy MTP loop while delivering accepted tokens
to a callback. `Qwen4Runtime` implements it, so `engine.Generate` with
`GenerateOptions.Speculative` uses the MTP loop instead of prompt-lookup n-gram
drafting when the block is present. `SpeculativeOptions.DisableMTP` keeps the
lookup path for A/B measurement, and runtimes without an MTP block keep the
existing `SpeculativeRuntime` fallback. Emitted tokens are streamed to the
engine callback after each verification cycle; stop tokens, callback `ErrStop`,
and cancellation are checked per token/cycle, a callback error aborts the
request, and cancellation leaves session state consistent for reset or fresh
MTP prefill. The engine validates prompt capacity and clips the output budget
to the remaining context before entering the MTP loop; a cancelled request does
not start the prefill. `MTPDecodeEmit` exposes the same context/callback contract
on a session, with precise lock and cancellation semantics:

- `onToken` callbacks run WITHOUT holding `m.stepMu`, so reentrant `Position()`
  or `SnapshotState()` calls never deadlock. After re-locking, the session checks
  `s.closed`, `s.failed`, and `stateSeq`/`position`; if the callback closed,
  reset, or restored the session, `MTPDecodeEmit` aborts with an explicit error
  rather than continuing on moved state.
- Cancellation is observed at safe points: before prefill/cycles, after draft
  chain and before target verify (clearing `mtpReady` so uncommitted draft KV
  cannot be resumed without fresh prompt preparation), and after a cycle's
  verify/restore/rebuild sequence commits to a consistent boundary (before
  further cycles or callbacks). Pure context cancellation returns `ctx.Err()`
  (wrapped or direct) and does not set sticky `s.failed`, so a subsequent fresh
  `MTPDecodeEmit` (which resets the session first) runs cleanly.

The serving layer exposes an opt-in per-request speculative contract for
`qwen4exp`:
- `serving.MTPSequence` adds `MTPAvailable`, incremental `PrefillMTPStep`, and
  one-cycle `MTPDecodeCycle` methods. `MTPBackend` reports draft-block
  availability and `MTPSessionBytes`, the per-session checkpoint and
  draft-state byte requirement. The qwen4exp HIP backend and sequence implement
  both. Model admission budgeting and session checkpoint allocation share one
  `qwen4MTPStateBytes` computation, locked by
  `TestQwen4MTPByteAccountingMatchesSession`.
- `serving.Request.MTP` with `MTPOptions.MaxDraft` requests greedy MTP for one
  request. A non-greedy sampler, a backend without an MTP draft block, or a
  zero/unconfigured checkpoint budget fails explicitly. `MTPBackend` bytes are
  reserved before scheduler admission against
  `Options.MTPCheckpointBudgetBytes` and released when the request completes;
  exceeding the aggregate budget returns `serving.ErrMTPCapacity` (HTTP 503
  `insufficient_capacity` on the server).
- `PrefillMTPStep` processes scheduler prefill chunks in order and builds the
  draft KV for each chunk; `MTPDecodeCycle` runs one verification band per
  scheduler decode opportunity, so other sequences interleave between bands and
  one cycle's emitted tokens are delivered in order with stop handling applied
  per token. Cancellation is checked before the cycle and per emitted token;
  stopping mid-band closes the session and releases its KV blocks and
  checkpoint budget.
- `MTPDecodeCycle` cross-validates the supplied anchor against the session's
  expected next anchor. A completed MTP prompt records `engine.Argmax` of its
  last-token logits, each committed cycle records the returned `nextAnchor`,
  and a mismatched anchor fails explicitly before any state changes. The
  expected anchor is cleared by reset, restore, and the plain prefill/decode
  surface; an MTP prefix snapshot (YQ4M v1) carries no anchor, so the first
  cycle after restoring one skips validation and records `nextAnchor` after it
  commits.
- MTP prefix reuse is explicit and self-describing. `MTPSequence.SnapshotMTP`
  wraps the prompt-boundary YQ4S state with the draft position, last prompt
  token, and the two pending target hidden rows; `MTPBackend.MTPPrefixReady`
  identifies entries carrying that sidecar via an O(1), zero-allocation
  header/bounds check (`MTPPrefixSnapshotReady` checks magic, version, YQ4S
  length/offset bounds, embedded `YQ4S` magic, position/token bounds, and sidecar
  byte alignment without decoding or copying pending hidden rows). On an MTP
  lookup the manager uses `LookupFiltered` with `MTPBackend.MTPPrefixReady` so
  it selects the longest MTP-ready prefix even if a longer plain-only prefix is
  cached (no acceptable match causes a fresh prefill),
  copies the last cached block when the backend reports
  `MTPResumeMutatesLastBlock` (the qwen4exp draft KV row written at position-1
  must be private), and resumes the session: an exact full-prompt hit
  starts decode from the cached anchor, and a shorter prefix resumes the draft
  boundary and prefills only the suffix. The resulting MTP prompt snapshot is
  inserted under the `"mtp"` capability tag; a plain request may restore the
  MTP envelope (its embedded YQ4S state) or a plain entry, and its own snapshot
  is inserted under the untagged (`""`) plain key so it never overwrites an
  MTP-ready entry for the same tokens.
- `serving.Result` reports `DraftTokens` and `AcceptedDraft` (matching
  `engine.GenerateResult`) for the request's completed verification cycles, and
  `serving.Metrics.MTP` aggregates both counters over finished requests.
  Counters are recorded when a task closes, so completed cycles of cancelled
  or failed requests are included.
  `/metrics` exports `yuuka_mtp_draft_tokens_total` and
  `yuuka_mtp_accepted_draft_tokens_total`, and non-streaming chat responses
  include `draft_tokens` and `accepted_draft` in the `yuuka` object.
- `yuuka-server --mtp-draft N` attaches `Request.MTP` to greedy requests when
  the loaded HIP `qwen4exp` model has an MTP block; non-greedy server requests
  keep the plain decode path. `--mtp-checkpoint-mb` must be positive when MTP
  is enabled and defaults to 512 MiB, which admits five sessions of the
  measured ~93 MiB checkpoint state before accounting overhead. The server
  rejects startup with `--mtp-draft` when the backend or model lacks an MTP
  block.
- MTP is available through `yuuka-server`, the single-request engine, and the
  CLI paths. The continuous scheduler still uses one-token decode for requests
  without MTP (including non-greedy requests); fused mixed-shape multi-request
  batching remains outside the first release.

### 9.2 HTTP

The server targets an OpenAI-compatible subset and rejects unknown JSON fields:

| Surface | Purpose |
| --- | --- |
| `POST /v1/chat/completions` | Chat generation, streaming or non-streaming |
| `GET /v1/models` | Loaded model metadata and capabilities |
| `GET /healthz` | Liveness, model metadata, queue/active counts, KV occupancy |
| `GET /metrics` | Prometheus text metrics |
| `GET /debug/pprof/*` (separate listener only) | Go runtime profiling endpoints; disabled by default, never mounted on `--addr` |

Supported chat parameters: `model`, string or text-part `messages`,
`max_tokens`, `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `seed`,
`stream`, `stop` (string or array), `stop_token_ids`, `enable_thinking`,
`chat_template_kwargs.enable_thinking`, and `user` (ignored). Unknown JSON
fields are rejected. `n != 1`, nonzero penalties, `logprobs: true`,
`response_format`, `tools`, and `stream_options` are rejected explicitly rather
than ignored. `logprobs: false` is accepted because it requests no logprobs.
`stop: null` and empty stop strings are rejected.

For `qwen4exp`, the tokenizer EOS (`<|im_end|>`) and the PLE end token
(`<|endoftext|>`) are both generation stops. Client-supplied
`stop_token_ids` add to these defaults.

Streaming uses server-sent events with an initial assistant role chunk,
incremental content deltas, a terminal chunk with `finish_reason`, and
`data: [DONE]`. A cancelled client context stops generation, releases the
request, and is reported in cancellation metrics.

Streaming transport is decoupled from the scheduler goroutine: each streaming
request has a bounded outbound queue (`serving.StreamQueue`, 64 events for the
HTTP server) and a dedicated writer goroutine. The generation task's sink only
pushes deltas into that queue (`select` on queue space or request context
cancellation); it never touches `http.ResponseWriter`. Only the producer side
closes the queue (task `Close` on terminal release, with an idempotent caller
backstop after `Generate` returns for rejections before task creation). The
writer goroutine writes role and delta frames, and the handler joins it before
writing the terminal `finish_reason`/`[DONE]` or SSE error frame, so no
goroutine outlives `handleChat` and no two goroutines write the response
concurrently.

HTTP timeouts and profiling isolation:

- `http.Server` uses `ReadHeaderTimeout` (`--read-header-timeout`, default 10s),
  `ReadTimeout` (`--read-timeout`, default 30s, header+body only), and
  `IdleTimeout` (`--idle-timeout`, default 60s). Global `WriteTimeout` stays
  `0` so long healthy SSE streams are never cut off mid-response.
- SSE writes use a per-write deadline (`--stream-write-timeout`, default 10s,
  `0` disables) set via `http.NewResponseController(w).SetWriteDeadline` before
  every `Write` and `Flush`. A write error or write timeout cancels the request
  context (which calls `handle.Cancel()` on the scheduler request), closes the
  TCP connection (`Hijack` + close, best effort), and lets the handler join the
  writer goroutine and return.
- HTTP streaming disables full `Result.Text`/`Result.Tokens` accumulation by
  default (`serving.Request.CollectText` is `false` for streaming HTTP and
  `true`/always-on for non-streaming `Sink == nil` calls). Output token counts,
  TTFT, TPOT, and finish reasons are still tracked and reported. Go callers
  supplying `Sink` that also want `Result` text can set `CollectText: true`.
- `Manager.Generate` cancellation waits for scheduler cleanup (which releases
  KV blocks, sequence state, and the stream queue before `Handle.Done` closes)
  up to `Options.CancelGrace` (default 5s). If an in-flight model step exceeds
  that grace, `Generate` returns a `context.Canceled`/`DeadlineExceeded`-wrapped
  error immediately without touching task state; the scheduler still completes
  and releases the task, and any MTP checkpoint budget reservation is held until
  that release happens.
- `/debug/pprof/*` is served only on a separate listener when `--pprof-addr`
  (e.g. `127.0.0.1:6060`) is explicitly set. It is disabled by default and
  never mounted on `--addr`, so binding the API to `0.0.0.0` does not expose
  unauthenticated profiles.
- On SIGINT/SIGTERM the server drains `http.Server` and `Manager.Shutdown`
  concurrently under one shared `--shutdown-timeout` budget (default 15s), then
  calls `httpServer.Close()` as a backstop, joins `serveErr` with a bounded wait,
  and runs `Manager.CloseContext` under the remaining budget. `Manager.Close`
  and `Scheduler.Close` delegate to their context-bounded variants; a budget
  expiry leaves teardown draining in the background and returns the deadline
  error instead of blocking. Any shutdown or close error (including budget
  expiry) is logged and the server exits non-zero; unexpected listener errors
  also exit non-zero.

### 9.3 Error model

Errors are JSON objects containing `message`, `type`, `code`, `request_id`, and
`retryable`. Streaming errors after the SSE stream has started use the same payload inside
a `data:` event followed by `[DONE]`.

Before the SSE stream starts, the server returns a real HTTP status code with a
JSON error body (never a 200 `text/event-stream` response). HTTP streaming uses
`serving.Request.Submitted`, which now runs only after scheduler admission and
successful `Manager.build` (KV block table allocated via `table.Cover` and model
session created), on the scheduler goroutine before the first model step.
Consequently these failures occur before SSE headers are committed and are
returned as HTTP JSON errors:

- invalid prompt/context or `ErrContextLength` -> `400 context_length_exceeded`;
- `scheduler.ErrQueueFull` -> `429 server_overloaded`;
- `scheduler.ErrCapacity` (KV reservation ledger full or block allocation
  failure inside `Build`) -> `503 insufficient_capacity`;
- `scheduler.ErrQueueTimeout` (expired in queue before `Build`) -> `503 queue_timeout`;
- `scheduler.ErrClosed` (closed/shutting-down manager or scheduler) -> `503 server_shutting_down`;
- `serving.ErrMTPUnsupported` (MTP requested on a non-MTP backend/session or with
  MTP budget unconfigured) -> `400 unsupported_parameter` (distinct from
  `ErrMTPCapacity` budget exhaustion, which stays `503 insufficient_capacity`).

HTTP 429 and 503 responses all carry `Retry-After: 1` and `"retryable": true` in
the JSON error object. Only after `Submitted` has fired (or content deltas have
been written) does an error become an SSE `data:` error event plus `[DONE]`.
`Submitted` is never called for a rejected or queue-timed-out request. TTFT is
unchanged: it is still measured from request arrival to first emitted token and
includes queue wait and prefill.

| Code | Status | Meaning |
| --- | --- | --- |
| `invalid_request` | 400 | Malformed JSON, trailing data, empty messages, invalid content, or rejected chat rendering |
| `unsupported_parameter` | 400 | A known OpenAI parameter outside the supported subset |
| `request_too_large` | 413 | Request body exceeds the 8 MiB limit |
| `context_length_exceeded` | 400 | Prompt alone exceeds the configured context |
| `model_not_found` | 404 | Requested model identifier is not loaded |
| `method_not_allowed` | 405 | An endpoint was called with the wrong HTTP method |
| `server_overloaded` | 429 | Queue depth limit (`--max-queue`) reached; retryable |
| `insufficient_capacity` | 503 | KV pool reservation ledger is full (`ErrCapacity`) or MTP checkpoint budget exhausted (`ErrMTPCapacity`); retryable |
| `queue_timeout` | 503 | Request waited longer than `--queue-timeout` before admission (`ErrQueueTimeout`); retryable |
| `server_shutting_down` | 503 | Scheduler/server is closed or shutting down (`scheduler.ErrClosed`) and rejects new submissions; retryable |
| `request_timeout` | 504 | Per-request deadline expired (`context.DeadlineExceeded` after admission or on request context) |
| `client_closed` | 499 | Client cancelled the request |
| `generation_error` | 500 | Model, device, or streaming failure |
| `tokenizer_error` | 500 | Tokenization failed while preparing the prompt; rejected chat rendering uses `invalid_request` |

## 10. Observability

The scheduler records:

- queue depth, active requests, last and maximum batch size, maximum active;
- queue wait, prefill, decode, and sampling totals;
- TTFT and TPOT percentiles and maximum over a bounded sample window. TTFT is
  measured from request arrival and includes queue wait and prefill; queue wait
  is also reported separately. Sampling time is reported separately and is not
  included in prefill or decode time;
- prompt and generated token totals;
- submissions, admissions, completions, failures, cancellations, timeouts,
  queue-full rejections, capacity rejections, and teardown errors.

The KV allocator reports total, used, free, shared, and block size. The prefix
cache reports entries, blocks, hits, misses, insertions, evictions, and
`release_errors`. The serving manager aggregates MTP `draft_tokens` and
`accepted_draft` counters over finished requests, recorded at task close
(completed cycles of cancelled or failed requests are included), and exposes a
top-level `teardown_errors` aggregate combining scheduler task-close failures,
manager release failures, and prefix-cache release errors. `/metrics` exposes
the aggregate as `yuuka_teardown_errors_total`. `/healthz` returns HTTP 503 with
`status: "degraded"` once any teardown error has been observed; responses and
`finish_reason` semantics do not change.

`/metrics` exposes these as `yuuka_*` Prometheus counters and gauges. Logging
includes the request ID, finish reason, token counts, phase timings, and prefix
hit; prompt contents are not logged.

## 11. Backpressure and failure handling

- Queue-depth and concurrency limits are enforced before task construction.
- **Conservative KV reservation ledger.** `serving.Manager` implements
  `scheduler.ReservingBudget` (`ReserveAdmission`) in addition to non-mutating
  `CheckAdmission`. Every `Submit` atomically reserves `ceil((prompt +
  maxTokens) / blockSize)` blocks against the total KV block pool, counting all
  already-queued and active reservations. A reservation is held from `Submit`
  until the request leaves the scheduler (normal finish, Build failure, queue
  expiry/cancel, queue-full/stopping rejection after reservation, or
  `Close` before `Run`), is released exactly once (`sync.Once`), and is released
  before `Handle.Done` closes so callers unblocked by completion immediately see
  the freed budget. Concurrent admissions cannot oversell the pool; excess
  requests are rejected at `Submit` with `scheduler.ErrCapacity` (HTTP 503
  `insufficient_capacity`) and may be retried once running requests release.
  Prefix-cache hits never reduce the reservation (prefix blocks are shared and
  reclaimed via allocator eviction under memory pressure). Per-session MTP
  checkpoint reservations remain separate under `MTPCheckpointBudgetBytes`.
- **Explicit zero and negative configuration semantics.** `scheduler.Config`
  and the server flags no longer rewrite zero `MaxQueue`/`RequestTimeout` to
  defaults:
  - `--max-queue 0` (or `Config.MaxQueue = 0`) disables queueing beyond
    `--max-concurrency` (`MaxActive`) concurrent requests: once `MaxActive`
    requests are active or already queued, additional `Submit` calls fail with
    `ErrQueueFull`. Values `> 0` set the pending queue length; `< 0` is rejected
    at startup / `scheduler.New`.
  - `--request-timeout 0` (`Config.RequestTimeout = 0`) disables the per-request
    deadline (only the caller's context can cancel); `> 0` sets the deadline;
    `< 0` is rejected.
  - `--queue-timeout 0` (`Config.QueueTimeout = 0`) disables queue-wait
    expiry; `> 0` sets it; `< 0` is rejected.
- Block-table allocation failure inside `Build` fails one request and releases
  its blocks and task before `Submitted` fires.
- The model stream is explicit; a device error fails the active request and is
  surfaced as `generation_error`. The server keeps running while the device
  remains usable.
- On shutdown, HTTP stops accepting connections while the scheduler stops
  admission; active requests drain under one deadline before cancellation.
- A cancelled or failed request always releases its task, block table, and
  graph resources. The server never returns success for a failed generation.

### 11.1 MTP cycle granularity and scheduler cost model (open measurement)

One MTP cycle is one scheduler decode opportunity, but the cycle contains the
draft chain, target checkpoint save, verification, optional restore/replay, and
draft-KV rebuild, all under the model-wide `stepMu`. `DecodePerCycle` and
`MaxBatch` count steps, not work or wall time. In mixed MTP/plain traffic a
long-context MTP cycle can amplify inter-step latency jitter for plain
requests, and cancellation is only observed at cycle boundaries, so a long
cycle can exceed the 5 s `CancelGrace` and exercise the background-release
path (the request is still cleaned up; only the caller unblocks earlier with a
wrapped cancellation error). The scheduler has no written cost model or
time-budgeted quota for this yet.

No mixed MTP/plain gfx1151 measurement has been recorded for this cost model.
The required measurement before any scheduler design change is:

1. Run mixed MTP/plain concurrency with a real `qwen4exp` checkpoint and the
   `bench/` harnesses or `yuuka-server`, recording model hash, quantization,
   ROCm/driver version, device, power profile, sampling settings, warmup,
   repetitions, and concurrency.
2. Record inter-step latency jitter for plain requests alongside MTP
   acceptance counters (`yuuka_mtp_draft_tokens_total`,
   `yuuka_mtp_accepted_draft_tokens_total`) and `CancelGrace` expiry frequency
   (cancellation error path versus background release).
3. Only if the data supports it, open a separate scheduler design change for
   time-budgeted (rather than step-counted) decode quotas. Do not mix that
   change into the MTP architecture work.

## 12. Deferred: multiple models

Model unload and multi-model management are deferred. The server loads exactly
one model for its lifetime and uses the model identity in every prefix-cache key
so a future multi-model server cannot mix cache entries.
