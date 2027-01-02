# Architecture Improvement Plan

Status: partially executed on branch `arch/improvement-plan`.

Completed:

- Phase 0 (0.1, 0.2) and Phase 1 (1.1, 1.2).
- Phase 2: 2.1, 2.2, 2.4, 2.5. (2.3 waits for 3.6.)
- Phase 3: 3.0, 3.1, 3.2, 3.3, 3.4, 3.5, 3.7.
- Phase 4: 4.6 (shared tolerance table), 4.7 (unused ABI shim labels).

Remaining:

- Phase 3.6 measured-route move (D2): explicit-parameter backend entry points,
  engine-side route selection, and the route-policy boundary documentation
  (2.3).
- Phase 4: 4.1 shared model/runtime/session base, 4.2 shared prefill/decode
  drivers, 4.3 shared MTP token-delivery wrapper, 4.4 GGUF tensor-name
  vocabulary, 4.5 shared CPU reference scaffolding, 4.8 design-document trim.

Every step below cites the evidence that motivated it; the evidence was
verified against the working tree at the time of writing.

Scope: the eleven main problems found by the architecture audit, plus eight
maintainability items. This plan does not change the ABI version, the exception
guard, the op-descriptor dispatch table, the cgo batching, or the export
filtering — the audit found those to be the strongest parts of the design.

## 0. Decisions recorded

| ID | Decision | Consequence |
| --- | --- | --- |
| D1 | Teardown failures become **observable only** (metrics counter, structured log, `/healthz` degradation). Response semantics do not change. `memory.Table.Release` gains an `error` return and callers aggregate it. | Phase 1.1 |
| D2 | Measured route selection moves **up into `engine/gpu/*`**. `backend/hip` keeps structural plan validation only, plus dtype capability traits. | Phase 3.6 (largest item) |
| D3 | PLE worker pool: add `defer` + `recover` first (Phase 0.2), then convert to a per-`Qwen4Model` pool closed by `Model.Close` (Phase 3.7). | Phase 0.2, Phase 3.7 |
| D4 | Phase 4 includes all eight maintainability items. | Phase 4 |
| D5 | This document lives at `docs/plans/architecture-improvement-plan.md` and is indexed in the `docs/README.md` document map (AGENTS.md section 12). | Housekeeping |

## 1. Baseline

Verified on the reference host (Linux, ROCm with `/opt/rocm/{core,core-10,core-10.1}`,
`/dev/kfd` present):

- `go build ./...`, `go vet ./...`, `go test ./...`, `go test -race -count=1 ./...` — all pass.
- `go build -tags hip ./...` — passes.
- Zero `TODO`/`FIXME`/`HACK`/`XXX` in Go and C++ sources.
- Test LOC 43.7k vs production LOC 42.1k.
- `go list -deps -tags hip ./...` resolves: no import cycles.
- `nm -D --defined-only build/libyuuka_hip.so` returns exactly 45 `yuuka_*` symbols.

Not run: the HIP tiers of `scripts/check_clean_build.sh --hip` (CMake build,
CTest, `-tags hip` race tests, real-model run). Every Phase 3 step requires them.

## 2. Phase 0 — stop the bleeding

Two defects cause silent memory overcommit and an unkillable process. Both are
small, independent, and should land before anything else.

### 0.1 MTP checkpoint budget is released while the session is still alive

Root cause: `serving/manager.go:283-286` guards the release with a `sync.Once`;
`:298` registers `defer releaseMTPReservation()`; the cancel-grace-expiry branch
at `:339-346` spawns a goroutine that waits for `handle.Done()` and then
returns. The `return` fires the deferred call, which consumes the `Once`, so the
goroutine is dead code and the budget is released while the task still runs.
The inline comment at `:337-338` and `docs/serving.md:692-693` both state the
opposite.

Consequence: `Options.MTPCheckpointBudgetBytes` (`serving/types.go:205-208`) is
the only admission gate for per-session device checkpoint memory (about 93 MiB
each, `docs/serving.md:471-473`). The ledger under-counts live MTP sessions, so
concurrent MTP admission can exceed the budget and overcommit device/UMA memory.
The only grace test, `serving/stream_test.go:153-229`, uses a non-MTP backend and
never asserts `mtpReservedBytes`.

Steps:

1. Replace the `sync.Once` closure with a small release holder that carries a
   `deferToDone` flag. The grace-expiry branch sets the flag before spawning the
   goroutine; the deferred call becomes a no-op when the flag is set.
2. Delete the now-dead goroutine path or make it the sole owner, whichever the
   holder design implies.
3. Preferred follow-up (may land in the same change or in Phase 1.1): move budget
   release onto the task lifecycle, next to KV release, so that "budget
   lifetime == KV lifetime" holds by construction rather than by two
   independent paths.
4. Add a test: an MTP request whose step outlives `CancelGrace` keeps
   `mtpReservedBytes` non-zero until `handle.Done()`, and returns to zero after.

Acceptance: `go test -race ./serving/...` green; new test fails on the old code.

### 0.2 A worker panic wedges the model and the process cannot exit

Three independent defects chain together:

- `engine/gpu/qwen4exp/qwen4_session_prefill.go:44-74` starts a process-wide pool
  of 8 goroutines. `item.wg.Done()` at `:67` is not deferred and there is no
  `recover`. `gatherPLERange` (`:150-159`) slices `dst[row*rowSize:(row+1)*rowSize]`
  and `m.pleTable.Data[src:src+stride]` (`qwen4_session.go:363`). A panic kills
  the worker without completing the wait group, so `run`'s `wg.Wait()` (`:87`)
  never returns.
- `gatherPLEBatch` is documented as requiring the model lock (`:161-162`), so the
  hang happens while `stepMu` is held and wedges every session of that model.
- `Scheduler.Close` (`scheduler/scheduler.go:380-401`) ends in an unbounded
  `<-s.done` (`:399`); `Manager.Close` (`serving/manager.go:168`) calls it
  unconditionally; `cmd/yuuka-server/main.go:232` registers `defer manager.Close()`
  after `shutdownServers(..., *shutdownTimeout)` (`:273`, `:289`) has already
  spent its budget. `--shutdown-timeout` therefore bounds only one of two
  teardown paths.

Steps (three commits):

1. Worker containment: `defer item.wg.Done()` plus a `defer recover()` that
   writes the panic into `*item.errSlot`, so a worker failure becomes a batch
   error instead of a hang. This is the critical fix.
2. Bounded close: add `Scheduler.CloseContext(ctx) error` and
   `Manager.CloseContext(ctx) error`; have `Close()` delegate with a background
   context for existing callers; change `cmd/yuuka-server/main.go:232` to use the
   remaining shutdown budget. On budget expiry, log and exit non-zero — never
   fall back silently (AGENTS.md section 5.8).
3. (Phase 3.7) Convert the pool to per-model ownership. See 3.7.

Acceptance: an injected panic in `gatherPLERange` surfaces as a `Prefill` error
rather than a hang; a fake backend whose step never returns plus an expired
`Shutdown` budget exits within the budget with a non-zero code.

## 3. Phase 1 — restore the safety net

Later refactors are only safe if errors are visible. Phase 1 makes teardown
failures observable and closes the gate holes.

### 1.1 Teardown failures become observable (D1)

- `scheduler/scheduler.go:843` is `_ = run.task.Close()`. `Task.Close` is the
  sole release path for the GPU session, the KV block table, prefix-cache
  insertion, and the stream queue (`serving/manager.go:612-621` →
  `serving/task.go:520-533` → `memory/memory.go:376-385`).
- Block release errors are dropped at `memory/memory.go:381` (`Table.Release`),
  `memory/memory.go:253,335,352,362,365` (rollback in `Grow`/`SplitPrefix`),
  `memory/prefix.go:158,205,404`, and `serving/manager.go:481,496,501,503,518,523,529,647`.
  `Allocator.releaseBlock` does detect the violation (`memory/memory.go:163-165`,
  "Release of free block %d"); no caller observes it.
- `docs/serving.md:275-276` declares "A block is freed exactly once; double
  release is an error." The invariant is currently unenforced at every boundary.

Steps:

1. Change `memory.Table.Release()` to return `error` (or add an error-collecting
   variant) and aggregate at each call site.
2. In `scheduler.finishRun`, capture the `Task.Close` error; increment a new
   metrics counter and emit a structured log. Do **not** change `finish_reason`
   (D1).
3. Expose the counters on `scheduler.Metrics` and `serving.Metrics`; degrade
   `/healthz` when a teardown error has been observed.
4. Update `docs/serving.md` to state that teardown is best-effort but observable,
   and record the counters in the metrics contract.

Acceptance: a double-release unit test moves the counter; `go test -race ./...`
stays green; no response semantics change.

### 1.2 Close the gate holes

1. `scripts/check_launch_status.py:63` skips everything that is not
   `hipError_t`, so `int`/`yuuka_status`/`bool` launchers are never scanned even
   though `kernels/hip/yuuka_kernels.h:15-21` and `docs/kernels.md:218-240`
   assign them a status contract. Extend the scan, and decide whether
   `hipPeekAtLastError` satisfies the rule — it does not clear the sticky error,
   which weakens the invariant `backend/hip/bridge/bridge_plan.cpp:88-97`
   relies on. Known sites: `kernels/hip/moe/moe.hip:2091` (six launches, then
   `return YUUKA_OK` at `:2129` with no error observation),
   `kernels/hip/moe/moe_f16.hip:1816,1867`, `kernels/hip/gemm/gemm_bf16_wmma.hip:235`,
   `kernels/hip/moe/moe_mmq.hip:1528`.
2. `bool` launcher contract: `kernels/hip/yuuka_kernels.h:26-27` and
   `docs/kernels.md:239-240` say bool launchers "perform no device work", but six
   of eleven submit kernels (`kernels/hip/gemm/wmma_gemm.hip:2696,2821,2965`,
   `kernels/hip/gemm/gemm_bf16_wmma.hip:293,300,320`), and
   `backend/hip/bridge/bridge_gemm.cpp:698-706` treats `false` as "fall back to
   rocBLAS". Today every `false` is returned before submission, so the fallback
   is safe; nothing enforces that. Recommended: correct the contract text to
   "may submit; `false` means not attempted" and add a gate assertion that no
   `false` return follows a launch.
3. Architecture gates: `tests/kernelpolicy` matches source text and AST patterns
   (for example `sticky_failure_gate_test.go` uses `\b\w+\.failed\s*=[^=]`;
   `native_policy_gate_test.go` checks one identifier string) and inspects direct
   imports only (`policy_gate_test.go:166-208`, `parser.ImportsOnly`). Add
   `go list -deps`-based checks for the properties the documents actually claim.
   Note that `go list -deps ./serving` **does** contain `gguf` and `tensor`
   (through `tokenizer`), so `docs/architecture.md:1223-1226` and
   `docs/serving.md:62-64` must be restated as direct-import rules (Phase 2.1)
   or the transitive property that matters — no cgo/HIP under `-tags hip` — must
   be the one that is gated.
4. GPU coverage: 52,385 of 85,849 Go lines are behind `//go:build hip && linux`,
   and the HIP Go tier runs with `-short`. Do not change this; document the
   uncovered range explicitly in `docs/testing.md`.

## 4. Phase 2 — repair the contract and reproducibility

### 2.1 Stale facts in the design documents

Each of these misleads a reader who follows the document.

| Location | Correction |
| --- | --- |
| `docs/architecture.md:331-342` | Describes `noteGraphCaptureLocked`, `noteGraphReplayFailureLocked`, `graphTried`, `graphLastErr`, `graphDisabledReason`. None exist (zero hits in Go sources); they were replaced by `core.GraphPolicy` (`engine/gpu/core/graph.go`). The same document already says `core` owns the decode-graph policy at `:1238-1239`, so the section contradicts itself. Rewrite against `GraphPolicy` or delete and link. |
| `docs/serving.md:191-196` | "Known defect: the `qwen35` branch of `NewHIPRuntime` passes `l.Arch`" is fixed: `internal/modelload/hip.go:50` passes `runtime.DeviceArchitecture()`. Delete the paragraph. |
| `docs/serving.md:65-66` | `*gpu.Session` / `*gpu.Qwen4Session` do not exist. Real types: `*qwen35.Session`, `*qwen4exp.Qwen4Session`. |
| `docs/testing.md:552-556` | Five references to `config.TestParseRuntimeEnvRowLimitAndNumericValidation` and `config.TestParseRuntimeEnvDefaultsAndTruthRules`, neither of which exists. |
| `docs/testing.md:565` | `tensor.TestQuantTraits*`, `opbindings.TestQuantTraitsMatchNative`, `hip.TestRouteCandidateCoverage` are wrong package or wrong name. |
| `docs/README.md:108` | Calls `plans/mtp-architecture.md` "plan only, not implemented"; the file says "Status: executed". |
| `docs/testing.md:1012` and `:1142` | Two `### 10.1` headings, the second after `### 10.2`. `scripts/check_clean_build.sh:17` cites "docs/testing.md section 10.1". |
| `AGENTS.md:152-153`, `docs/architecture.md:87-90` | `backend/hip/{opinfo,route}` are labelled "pure-Go"; every file is behind `//go:build hip && linux`, so `go list ./...` does not list them. Reword to "cgo-free, requires `-tags hip`". |
| `docs/architecture.md:450-452` | Malformed option paths (`Prefill.Qwen4ExpOptions.Tuning.Prefill.*`). |
| `docs/architecture.md:422-439` | Presents 28 of the 66 entries in `internal/config/config.go:77-144` as the catalog. |
| `docs/serving.md:119-145` | Flag table omits `--prefill-reencode-q8` (`cmd/yuuka-server/main.go:50`). |
| `docs/architecture.md:1331` | `KVPageGeometry` is a method on `*Config` (`model/qwen4exp/config.go:386`), not a type. |

### 2.2 AGENTS.md section 7 layout

Add the 18 undocumented packages and directories: `serving/`, `serving/cpu`,
`serving/hipbackend`, `internal/{config,httpserver,modelload,prefill}`,
`model/binding`, `model/qwen4exp`, `model/{qwen35,qwen4exp}/ref`, `engine/cpu`,
`engine/gpu/{core,qwen35,qwen4exp}`, `engine/gpu/internal/gputest`,
`tensor/quant`, `tokenizer/stream`, `backend/hip/bridge`, and the `tests/*` and
`bench/*` subdirectories. Relabel `engine/` — the planner lives in `engine/gpu/*`;
the root `engine` package owns the generation loop, sampling, and stop policy.

### 2.3 `docs/architecture.md:84` versus `:87-90`

The layer table says the Backend "must not own … measured route-policy tables
consulted during dispatch" while the next paragraph says those tables live in
`backend/hip/route`. After Phase 3.6 the table cell becomes true; until then it
is false. Update both places in the same change as 3.6, and keep
`docs/architecture.md:83` ("Planner owns all measured route, tile, split, and
order selection") as the target statement.

### 2.4 Pin the ROCm/HIP version in the build

`CMakeLists.txt:19-21` globs `/opt/rocm/*/lib/cmake/{hip,rocblas,rocwmma}` and
`:22-24` calls `find_package(hip|rocblas|rocwmma REQUIRED)` with no version
constraint. The reference host has three ROCm installs (`core`, `core-10`,
`core-10.1`), so which one wins depends on glob order, while the numerics and
performance claims are bound to ROCm 10.1 / HIP 7.16.26385
(`docs/hardware.md:20`). AGENTS.md sections 6 and 10.4 require a pinned version.

Steps: drop the glob and rely on `ROCM_PATH`/`CMAKE_PREFIX_PATH`; read the
resolved `hip_VERSION` (or `HIP_VERSION`) and `FATAL_ERROR` below the documented
minimum, with a message that names the required version.

### 2.5 Extend the document gate

`scripts/check_doc_consistency.py:319-323` only checks that `docs/README.md`
links every top-level `docs/*.md`. Add: heading-number uniqueness, and index
coverage for `docs/benchmarks/**`, `docs/plans/**`, `docs/issues/**` (three
`trials/*.md` files, about 111 KB, are currently unindexed).

## 5. Phase 3 — converge the boundaries

### 3.0 Prerequisite: a plan-digest differential harness

Phases 3.1 and 3.6 change what a plan contains. Before touching either, add a
Go-side test that builds plans for a fixed matrix of (architecture, dtype, rows,
shape) inputs and compares a digest of the resulting op records (code, flags,
route, buffer slots, offsets, `n[]`, `u[]`, `f[]`) against a checked-in golden.
This is the safety net that makes "bit-identical plans" checkable; without it,
3.6 is an unverifiable refactor of about 3,000 lines.

### 3.1 Collapse the qwen4exp hyper-connection geometry

The packed HC down path's geometry — hidden 2560, 4 streams, 512 rows, weights
10240x320 — is hard-coded in four layers with no single owner:

| Layer | Evidence |
| --- | --- |
| Go backend | `backend/hip/hip_plan_hc.go:52-65` — `AddPackedHCDownBF16(w, x16, scratch, out, batch)` has no `n_in`/`n_out` parameters and passes literals `10240, 320`; `...FromNorm` also hard-codes `512` |
| C++ bridge | `backend/hip/bridge/bridge_plan.cpp:12-18` (`norm.n[0] != 2560 \|\| norm.n[1] != 4 \|\| norm.n[2] != 512`); `bridge_gemm.cpp:356-369` (`n_in != 10240 \|\| n_out != 320`, `batch != 512`) |
| Kernels | `kernels/hip/ops/hc.hip:11` (`kHCMixWidth = 2560 / 4`) and `:732-736` (rejects every other shape); `kernels/hip/gemm/gemm_bf16_wmma.hip:320-329`; `kernels/hip/gemm/wmma_gemm.hip:913-914` |
| Engine | `engine/gpu/qwen4exp/qwen4_model.go:63-66` and `:250-253` (same constants, plus an up-front check) |

This violates AGENTS.md section 7 (backend must not contain model architecture
branches) and section 10.2 (kernels must be free of model-specific branches;
shape specialization belongs in dispatch).

Steps:

1. Give the two `Add*` entry points explicit `nIn`, `nOut`, `batch` parameters and
   write them into `op.n[]`.
2. Make the bridge validator read the geometry from `op.n[]` and check it against
   a capability table instead of literals.
3. Make the kernels take `hidden`, `streams`, and `rows` from launch parameters;
   express "only 4x640 / 512 rows" as an explicit capability declaration (or keep
   the specialized kernel with a generic fallback) instead of returning
   `hipErrorNotSupported` for every other shape.
4. Add one capability entry in `backend/hip/route` (or `opinfo`) that the engine
   consults, so planning fails explicitly for unsupported geometry.

Acceptance: a fixture with non-2560/4 geometry fails at planning with an explicit
capability error; existing HC differential tests and benchmarks show no
regression on gfx1151. Requires the full HIP gate plus a benchmark record
(AGENTS.md section 11.2).

### 3.2 One predicate for the measured target device

Fifteen non-test sites compare against `"gfx1151"` in three incompatible forms:

- Nine use `strings.Cut(..., ":")` first: `engine/gpu/qwen4exp/plan_qwen4exp_prefill.go:229,764`,
  `plan_qwen4exp_prefill_ffn.go:241,299`, `plan_qwen4exp_prefill_hc.go:19,40,99`,
  `qwen4_model.go:376`, `qwen4_prefill.go:47`; `engine/gpu/qwen35/model.go:720`,
  `plan_prefill.go:330`.
- Two do not: `engine/gpu/qwen4exp/plan_qwen4exp_prefill.go:129` and `:828`
  compare `m.DeviceArchitecture()` directly, and
  `Qwen4Model.DeviceArchitecture` returns the raw `GCNArch`
  (`qwen4_capabilities.go:104` ← `backend/hip/hip_device.go:212`).
- One hard-codes the device: `engine/gpu/qwen4exp/plan_qwen4exp_prefill.go:220`
  calls `route.DenseF16ShapeEligible("gfx1151", ...)`, so the gfx1151-measured
  table applies on any device.

The reference host reports a bare `gfx1151`, so nothing is misclassified today;
the inconsistency is a portability defect and a violation of
`docs/architecture.md` section 10.4 ("adding a device means re-running the
sweeps and updating the selectors").

Steps: add `core.BaseArch(string) string` (or a `Model.IsMeasuredTarget()` helper),
route all fifteen sites through it, and pass the real device to
`DenseF16ShapeEligible`. Acceptance: a test with a `gfx1151:xnack-` device string
asserts every predicate agrees.

### 3.3 Share the speculative verify/rollback/replay kernel

The greedy accept loop exists twice, near-verbatim, with different rollback
primitives and no shared test:

- `engine/speculative.go:199-231` — host prompt-lookup path, rollback via
  `rt.RestoreState(snapshot, position)` then `rt.Forward(replay)`.
- `engine/gpu/qwen4exp/qwen4_mtp.go:1059-1088` — device MTP path, rollback via
  `s.restoreMTPTargetCheckpointLocked()` then `s.prefillLogitsNextnLocked(replay, false)`.

This is the only place in the tree where a correctness-critical algorithm is
duplicated with divergent failure handling.

Steps: add a build-tag-free package (the root `engine` package cannot import
`engine/gpu/core`) exposing something like
`Accept(drafts []int32, want func(i int) int32) (accepted int, correction int32)`
plus a driver parameterized by `rollback func() error` and
`replay func([]int32) (int32, error)`. Migrate both call sites. Acceptance: one
shared table test (all accepted, rejected at 0, rejected at k, empty draft,
single draft) that both paths must pass.

### 3.4 Gate the hand-mirrored constants

The op schema, opcode/route enums, and quantization traits have a real single
source of truth (`backend/hip/bridge/ops.def`, `quant_traits.def`) with
generators, `--check` gates, and a cross-language parity test. These two do not:

| Go | C++ / kernel | Drift consequence |
| --- | --- | --- |
| `engine/gpu/qwen35/model.go:420-424` (`decodeAttentionWideContext=1024`, `Tile=32`, `WideTile=64`; comment "must match flash_tile") | `kernels/hip/attention/attention.hip:208-215` (`kFlashMaxTile=64`, `kFlashWideContext=1024`, `flash_tile()`; comment "must match decodeAttentionTile") | The Go side sizes scratch as `heads * ntiles * (headDim+2)` with `ntiles = ceil(capacity/tile)`. A mismatch is an undersized device buffer — an out-of-bounds device write, not a clean error. |
| `backend/hip/route/paths.go:26-32` (`F32RouterMaxRows=16384`, `WideMinRows=256`, `OrderRows=512`, `Align=16`; comment "mirror YUUKA_F32_ROUTER_*") | `backend/hip/bridge/yuuka_types.h:146-152` | The plan field disagrees with the native validator. |

Values currently agree. Add a `tests/opbindings` test that parses the C++ sources
and compares them to the Go constants, following the existing
`ops_def_test.go` / `quant_traits_test.go` pattern. Long term, move the values
into a `.def` file and generate both sides.

### 3.5 One predicate for the split-attention measured cells

Three hand-maintained copies disagree:

| Site | Row set | Position gate |
| --- | --- | --- |
| `engine/gpu/qwen35/model.go:721-726` (scratch allocation) | `{512}` plus `{1024, 2048 if F16}` | `capacity >= splitMinPosition+512` |
| `engine/gpu/qwen35/plan_prefill.go:259-260` (plan emission) | adds `{64, 513 if F16}` | none |
| `backend/hip/route/route_policy.go:301-309` (route policy) | `{512}` plus `{1024, 2048 if F16}` plus tail `{64, 513 if F16 and first >= 7680}` | `first` in `[minPosition, 14336]` |

The emitter plans a split op for rows 64 and 513 that the allocator never
allocates scratch for, and the policy's upper bound is invisible to the
allocator. Replace all three with one function in `backend/hip/route` that
returns both "needs scratch" and "select split route" from the same inputs, and
add an enumeration test that pins the row sets.

### 3.6 Move measured route selection into the engine (D2)

`docs/architecture.md:83` assigns "all measured route, tile, split, and order
selection" to the Planner, and `:84` forbids the Backend from owning route-policy
tables consulted during dispatch. In the implementation both layers consult
`backend/hip/route`: about 34 non-test call sites in `backend/hip`
(`hip_plan_gemv.go:72,99,106,219,281,284,800,867`, `hip_plan_moe.go:462`,
`hip_plan_attention.go:310,346,400,404`) and the `engine/gpu/*` packages.

Scope split — this distinction matters for doing the move correctly:

- **Moves up** (measured policy): `SelectPrefillPath`, `SelectGemmPath`,
  `SelectDecodeGemvPath(WithFloor)`, `SelectWideF16Tile`, `SelectWideF16Threads`,
  `SelectF32RouterSchedule`, `SelectLMHeadPath`, `SelectLMHeadWSPath`,
  `SelectVerifyStreamingPath`, `SelectMoEPrefillPath*`, `SelectMoEMMQDirectAll`,
  `ResolveMMQDirectDecision`, `SelectMMQDirectTileJ`, `SelectMMQDirectSwizzle`,
  `AttentionPrefillSplitCount`, `AttentionPrefillWMMA*`, `AttentionPrefillBLAS*`,
  `DenseF16ShapeEligible`, `MoEF16Auto*`, `MoEMMQ*`, `IsInt8DecodeDType`.
- **Stays** (dtype capability, not measured policy): `QuantTraits`,
  `DTypeTraits`, `AllQuantTraits`, `DecodeKind`, and the `HIPDense`/`HIPMoE`
  capability flags. These are generated from `quant_traits.def` and are consumed
  by `engine/gpu/core/validate.go` and the backend's own capability prechecks.
  Document this explicitly so the boundary is not re-litigated.

Steps:

1. Land 3.0 (plan-digest harness) first.
2. Add explicit-parameter entry points in `backend/hip` that take the resolved
   route, tile, split, and swizzle values instead of computing them, and remove
   the `hiproute` policy calls from the plan builders. `op_spec_gen.go` already
   provides typed `Spec` structs, so this is a signature change on the `Add*`
   surface, not a new mechanism.
3. Migrate `engine/gpu/qwen35` first (3,258 production lines) and verify
   bit-identical plan digests.
4. Migrate `engine/gpu/qwen4exp` (8,844 production lines) and verify the same.
5. Decide the status of the checkpoint-fingerprint cells in the route tables —
   `route_policy.go:124-127` (`IQ2XXS && tileJ==32 && rows==512 && hidden==2048 && ffn==512`),
   `dispatch.go:379-389` (`experts == 512 && used == 10`),
   `route_policy.go:249-259` (`nIn == 2560 && nOut in {10240, 12288}`). Default:
   keep them in `route`, label them as measured checkpoint fingerprints, and pin
   them with a test. Moving them to a per-model capability declaration is an
   acceptable alternative.
6. Update `docs/architecture.md:84`, `:87-90`, and section 11 in the same change.

Risk: the largest item in this plan. It touches `hip_plan_gemv.go` (1,047 lines),
`hip_plan_moe.go` (856), `hip_plan_attention.go` (576), `hip_plan_hc.go` (506),
`hip_plan_norm.go` (264), `hip_plan_ple_qsa.go` (220). It must not change plan
field order, op codes, or dispatch behaviour; the digest harness is what proves
that. Requires the full HIP gate.

### 3.7 Per-model PLE worker pool (D3)

`engine/gpu/qwen4exp/qwen4_session_prefill.go:44-74` lazily starts a
process-wide pool (`sync.Once`, 8 workers) whose goroutines "live until process
exit", and whose work items carry a `*Qwen4Model` pointer, so the pool is shared
across models and sessions. That violates AGENTS.md section 9.3 (no goroutine
without a defined exit condition) and section 9.1 (avoid hidden initialization
and global registries). Note that two callers exist: `gatherPLEBatch` (`:165`,
documented as requiring the model lock) and `gatherPLEHostPure` (`:230-276`,
documented as running outside it).

Steps: move pool ownership onto `Qwen4Model`, close the task channel in
`Model.Close`, and join the workers there. Handle the teardown race where a
gather is in flight while the model closes; if a reference-counted
acquire/release is needed, prefer it over a bare channel close. Keep the Phase
0.2 `defer` + `recover` containment.

## 6. Phase 4 — maintainability (D4: all eight)

Ordered by how much they reduce "fixed in one place, missed in the other".

1. **`SessionBase` / `RuntimeBase` / `ModelBase` in `engine/gpu/core`.**
   About 330 duplicated lines per side. `core` already owns `SessionGate`,
   `GraphPolicy`, `PlanCache`, `BindPageTable`, `Uploader`, `AllocSpecs`,
   `WorkspaceSwap`, `CheckFootprint`. The verbatim duplicates are
   `Position`/`Capacity`/`GraphActive`/`GraphDiagnostics`/`syncFailure`
   (`qwen35/session.go:177-217` vs `qwen4exp/qwen4_session.go:264-308,470-478`),
   `isClosed` and the eleven delegating runtime methods
   (`qwen35/runtime.go:29-36,118-230` vs `qwen4exp/qwen4_runtime.go:31-38,118-237`),
   and the `weight` struct, uploader loop, spec tables, `Close`, `CopyBlock`
   (`qwen35/model.go:19-22,348-410,472-602,604-754,778-855` vs
   `qwen4exp/qwen4_model.go:21-24,186-466`, `qwen4_weights.go:21-78,268-367`,
   `qwen4_prefill.go:84-367`, `qwen4_capabilities.go:173-198`).
   **The two sides have already diverged**: qwen35's `release` closes
   `traceBufs`/`conv`/`recState`/`tableBuf`/`dyn` explicitly while qwen4exp
   closes a flat `s.buffers` list and bumps `stateSeq`. The longer this waits,
   the larger the behavioural gap.
2. **Shared prefill and decode drivers.** The chunked prefill loop
   (`qwen35/session.go:221-277`, 57 lines vs
   `qwen4exp/qwen4_session_prefill.go:377-498`, 122 lines) and the decode step
   (`qwen35/session.go:376-485`, 102 lines vs `qwen4exp/qwen4_session.go:370-460`,
   87 lines) each implement the same position/commit invariant and the same
   "a submitted token is never executed again through the direct plan" rule.
   Extract one driver with hooks for pre-upload CPU work outside the lock, slot
   alternation, and tail-mode selection.
3. **One MTP token-delivery wrapper.** Three implementations of "emit accepted
   tokens, honour stop, checkpoint ctx, record TTFT":
   `engine/speculative.go:295-380`, `engine/gpu/qwen4exp/qwen4_mtp.go:1161-1259`,
   `serving/task.go:356-433` — with three different cancellation-point policies.
4. **Converge the GGUF tensor-name vocabulary.** Literals such as
   `"blk.%d.attn_q.weight"` appear at about ten sites (qwen35:
   `model/qwen35/load.go:131-235`, `engine/gpu/qwen35/plan_decode.go:86-112`,
   `plan_prefill.go:150-177,281-320,400-417,496-530`, `validate.go:26-88`;
   qwen4exp: `model/qwen4exp/bindings.go:101-180`,
   `engine/gpu/qwen4exp/qwen4_validate.go:225-312`, `plan_qwen4exp.go:204-334`).
   A rename is a ten-site edit whose failure mode is a runtime "missing device
   weight" error. Generate a names package or add typed accessors.
5. **Share the CPU reference scaffolding.** The attention inner loop
   (`model/qwen35/ref/forward.go:177-206` vs `model/qwen4exp/ref/qsa.go:182-206`),
   `toCPUGDNWeights`/`toCPUMoEWeights` (near-verbatim field mapping), the host
   `KVPool` pair, and the GGUF metadata parsing (`loadExpertFFNSize` in
   `model/qwen35/config.go:197-228` and `uniformExpertWidth` in
   `model/qwen4exp/config.go:259-280` are the same function written twice).
   A reference bug currently has to be fixed twice.
6. **Centralize the numeric tolerances.** `2e-3` appears 18 times across 7 files
   on the qwen35 side; qwen4exp uses `1e-3`/`3e-4`/`5e-3` and never `2e-3`.
   There is no shared table and no recorded rationale. AGENTS.md section 10.3
   requires tolerances to be documented per stage in the test that enforces
   them; a single table makes them reviewable and consistent.
7. **Label or isolate the unused ABI entry points.** 14 of the 45 exported
   symbols have no Go call site: twelve per-op direct entry points
   (`yuuka_gemv`, `yuuka_gemm`, `yuuka_gemm_wmma`, `yuuka_gemm_mmq`,
   `yuuka_gemm_blas`, `yuuka_quantize_q8_1`, `yuuka_lm_head`, `yuuka_lm_head_ws`,
   `yuuka_dequant_f16`, `yuuka_cast_f32_to_f16`, `yuuka_gemv_batch`,
   `yuuka_add_f32`) plus `yuuka_buffer_size` and `yuuka_buffer_ptr`. Only
   `yuuka_add_f32` is labelled test-only (`backend/hip/bridge/yuuka_hip.h:108`);
   the other eleven carry production-style doc comments. They are thin shims over
   the same validator and dispatcher, so this is ABI-surface cost, not a
   correctness problem.
8. **Trim the design documents.** Move the 31 `ABI <n> adds/removes` blocks in
   `docs/kernels.md` (and 6 in `docs/architecture.md`) into
   `docs/abi-changelog.md`; move the orphan measurements
   (`docs/kernels.md:2008-2017`, `docs/kernels.md:1727-1728`,
   `docs/serving.md:183-189`) into `docs/benchmarks/` reports — these violate
   `docs/README.md:157-158` and `docs/benchmarks.md:23-24`; replace the
   generated opcode/schema tables at `docs/architecture.md:748-951` with a link
   to `backend/hip/opinfo/opinfo_gen.go`; and treat `docs/testing.md:139-633`
   (a per-test inventory, about 495 lines) as a changelog rather than a
   correctness strategy.

## 7. Sequencing

```text
Phase 0 (0.1, 0.2)                     independent, land first
    |
Phase 1 (1.1, 1.2)                     needs 0.2 for the bounded-close metrics
    |
Phase 2 (2.1 - 2.5)                    independent of 0/1; 2.3 lands with 3.6
    |
Phase 3.0 plan-digest harness          prerequisite for 3.1 and 3.6
    |
    +-- 3.2 gfx1151 predicate          cheap, independent
    +-- 3.4 constant-mirror gates      cheap, independent
    +-- 3.5 split-cell predicate       cheap, independent
    +-- 3.3 spec verify kernel         independent
    +-- 3.1 HC geometry                needs 3.0
    +-- 3.6 route move (D2)            needs 3.0; largest item
    +-- 3.7 per-model PLE pool         after 0.2
    |
Phase 4 (1 - 8)                        any order; 1 first while the gap is small
```

## 8. Verification per phase

| Phase | Required checks |
| --- | --- |
| 0 | `go test -race ./serving/... ./scheduler/... ./engine/...`; new regression tests fail on the old code; a shutdown-budget test for 0.2 |
| 1 | `go build ./...`, `go vet ./...`, `go test -race ./...`; the extended `check_launch_status.py` reports zero violations after the fixes; `tests/kernelpolicy` still passes |
| 2 | `python3 scripts/check_doc_consistency.py` (extended); `go list -deps` checks for the restated boundary claims; a CMake configure on a host with multiple ROCm installs picks the pinned one |
| 3 | `scripts/check_clean_build.sh --hip` in full (CMake, CTest, `-tags hip` race tests, real-model run); plan-digest equality for 3.1 and 3.6; a benchmark record for anything that touches kernels (AGENTS.md section 11.2) |
| 4 | `go build ./...`, `go vet ./...`, `go test -race ./...`; for item 1, a behavioural test that both architectures still satisfy the shared base contract |

## 9. Global constraints

- One logical change per commit; English, imperative subject; state which checks
  ran (AGENTS.md sections 13 and 14).
- Update the owning design document in the same change as any contract change
  (section 12). Do not duplicate a contract across documents.
- Never weaken, delete, or re-pin a test to accommodate a regression
  (section 11.1).
- Unsupported cases must fail explicitly; no silent fallback (section 5.8).
- Do not touch: the ABI version constant and its check, the `guard()` exception
  containment, the `ops.def`-driven op-descriptor dispatch table, the cgo
  batching (5 cgo calls per token under graph replay), or the symbol export
  filtering. The audit found these to be correct.

## 10. Open items

- Whether the checkpoint-fingerprint cells in `backend/hip/route` should stay in
  the route tables or move to a per-model capability declaration (3.6 step 5).
  Default: stay, labelled, pinned by a test.
- Whether `docs/testing.md` should keep a per-test inventory at all, or replace
  it with a pointer to `go test -list` output (4.8).
- Whether the 12 unused per-op ABI entry points should be gated behind a
  test-only build flag or merely labelled (4.7). Gating reduces the permanent
  compatibility obligation; labelling is cheaper.
