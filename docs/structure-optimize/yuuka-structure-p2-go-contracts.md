# Phase 2 — Go restructuring with contract-level effects (S8-S15)

Status: **complete on 2026-12-08.** Split from
`yuuka-structure-optimization.md` (revision 4) on 2026-12-08. Landed in commits
`a485c6d` (S8), `24bca47` (S9), `ff7c435` (S10), `63d08d5` (S11), `1e40c97`
(S12), `5aadfef` (S13), `65f20e8` (S14), and `df65c93`, `4f10254`, `5eb38d4`,
`1403068`, `bd9de93`, `a7753d8`, `3d15db7` (S15 items 1-7).
Target tree: this repository at `7189871`.

Read the index file first for the execution protocol (section 3), the canonical
verification block (section 4) and the guardrails (section 6). This file is
self-contained for the steps it owns.

## 1. Character and prerequisites

| Item | Value |
| --- | --- |
| Steps | S8, S9, S10, S11, S12, S13, S14, S15 |
| GPU | Not required to implement. Needed to *verify* S8, S10, S11 and S14. |
| Runtime behavior change | **Yes, deliberately, in S8, S11, S12 and S14.** Each needs its own commit, its own test and a recorded decision. |
| Rough effort | ~7-10 days |
| Prerequisites | P1 S3 (the deleted `backend` package must be gone before anything can import it). |
| Blocking questions | Q2 (S8), Q4 (S10), Q5 (S12), Q8 (S15.6) — see index section 8. |

Ordering inside the phase:

- **S8 first.** It defines the option seam that P6 S30 depends on.
- **S10 before S11.** Both touch state lifecycle; review them together.
- **S13 before S12** if the structural option is chosen (moving the weight
  structs changes what the CPU runtime owns).
- **S14 last**, and never in the same window as P5 S23 — both change dispatch
  selection.

## 2. Guardrails for this phase

- **S8 must not change any default, any `if` condition, or any selected route.**
  The diff may contain only field moves, qualified accesses, and the new
  rejections. Review the diff against that checklist.
- **S10 must not change the wire format.** Two encoders become one; the bytes
  must stay identical. The round-trip test is the proof.
- **S11 changes error reporting only.** No numerical path may be touched.
- **S14 must not change which shapes are admitted.** A mismatch is a silent
  performance regression, so the measured shape tables must be re-run.
- Do not touch the intrinsically divergent pairs in index section 6. In
  particular, S15's cleanups must not grow into a `plan.go` /
  `plan_qwen4exp*.go` unification.
- `backend/cpu` must keep its "no GGUF, no architecture branches" property
  (verified today: it imports only `tensor` and `math`).

## 3. Evidence for this phase

| Fact | Evidence |
| --- | --- |
| `engine/gpu.Options` has 38 fields; ~28 are A/B or measurement-only; 4-11 non-test touch points each (~100 total) | `engine/gpu/model.go:108-291` + per-field grep |
| The qwen35 path reads 19 of 38 fields and **silently ignores 21**; the qwen4exp path reads 35 and ignores 5; `Open()` (`model.go:353`) reads 15 and rejects exactly one (`PackedHCDown`, `model.go:354-356`) — AGENTS.md 5.8 forbids silent fallback | field-usage audit |
| `newRuntime` (`engine/gpu/runtime.go:67-84`) hand-copies 16 fields, so `gpu.NewWithOptions(r, m, cap, Options{DisableMoETiles: true})` is a **silent no-op**; `Qwen4Runtime` passes `opts` through whole (`qwen4_runtime.go:81`) | file read |
| `serving` has four backend adapters at 0.85-0.89 similarity; `gpuSequence` (`backend_hip.go:81-95`) and `qwen4GPUSequence` (`backend_qwen4exp_hip.go:89-103`) are byte-identical modulo the field type; real differences are `graphMinSteps` (`backend_qwen4exp_hip.go:19,52,72` vs hardcoded `1` at `backend_hip.go:37,64`) and CPU state-restore semantics | normalized diff |
| The four `Backend`/`Sequence` contract assertions already exist at `backend_qwen35.go:100-103`, `backend_qwen4exp.go:96-99`, `backend_hip.go:97-100`, `backend_qwen4exp_hip.go:105-108` | file read |
| Two **independent YQ4S snapshot encoders** for one wire format: `model/qwen4exp/state.go:225-254` (append-based) and `engine/gpu/qwen4_session.go:714-747` (offset-based); decoders at `state.go:271-320` and `qwen4_session.go:764-799`; magic + version duplicated at `state.go:12-13` and `qwen4_session.go:693-694` | file read |
| qwen35 cleanup swallows every error: `Model.Close` (`model.go:922-945`) and `Session.Close` (`session.go:626-668`) use `_ =` on every `Close()` and `return nil`, take no `stepMu`, and have no `active` counter; the qwen4exp equivalents take `stepMu`, `errors.Join`, and reject close with open sessions — AGENTS.md 9.2 | file read |
| The CPU reference **runtime** is `cpuRuntime` and `qwen4CPURuntime` (`engine/engine.go:78-137`, ~30 lines each, referenced only from `engine/engine.go:159,179`), while `backend/cpu` holds only stateless operators (776 lines) — the inverse of AGENTS.md section 7 | file read; `wc -l backend/cpu/*.go` |
| `model/*` converts weight structs with struct-conversion syntax (`cpu.GDNWeights(*rec)` at `model/qwen35/forward.go:234`, `cpu.MoEWeights(*moe)` at `:274`), which requires identical field names, types and order; `qwen4exp.Recurrent` has `Alpha`/`Beta` swapped, so `model/qwen4exp/forward.go:142-145` builds field-by-field | `model/qwen35/load.go:23-33`, `model/qwen4exp/load.go:29-32`, `backend/cpu/gdn.go:372-379` |
| `backend/hip/dispatch.go` hardcodes model-shape policy: `PrefillAttentionMMA` (`:581-605`) uses `headDim == 256 && heads == 8*kvHeads` with the comment "the shape qwen35moe uses"; `SelectDecodeGemvExactPath` (`:531-544`) is documented as "used by the exact qwen4exp prefill route" | file read |
| `model/qwen35/kv_format.go:24-30` discards the underlying parse error; `engine/gpu/model.go:717-775` spells the same anonymous struct 9× while `qwen4_model.go:74-77` already defines `qwen4BufferSpec`; the `engine/gpu` package doc (`runtime.go:3-7`) describes only Qwen3.5 although ~7,800 of 8,510 lines are qwen4exp | file read |
| `backend/cpu` exports `L2NormHead` (`math.go:33`) and `Softplus` (`math.go:116`) with zero callers outside the package | call-site counts |
| `model/qwen35` still uses the pre-`tensorLoader` style (~170 lines of repetitive error checks in `config.go:81-150` and `load.go:109-213`) while `model/qwen4exp` has `readMetadata[T]` (`config.go:257-268`) and a sticky-error loader (`load.go:273-423`); the policies differ deliberately (qwen35 requires `tensor.F32`; qwen4exp accepts F32/F16/BF16 and adds a `LookupSupported` check) | file read |
| `allRatios`/`qwen4Ratios` duplicated (`model/qwen4exp/config.go:62-70`, `engine/gpu/qwen4_validate.go:30-39`); LCM block alignment duplicated (`model/qwen4exp/state.go:83-99`, `engine/gpu/qwen4_runtime.go:44-63`) | grep |
| IQ codebooks exist twice (`tensor/iq_tables.go`, `kernels/hip/iq_decode.cuh`) with no generator; the cross-language pin is 3 blocks × first 8 values + block sum; the same three hex fixtures are copy-pasted into `tensor/quant_test.go:251-265`, `tests/hip/iq_moe_test.cpp:496-511`, `tests/hip/iq_moe_mmq_test.cpp:125-135` | file read |

## 4. Steps

### S8 — Split `Options` and eliminate the silent field drops (behavior-adjacent)

- **Goal:** make "this option does not apply to this model" a compile error
  instead of a silent no-op, and stop the A/B toggles from accumulating in one
  struct.
- **Why the real defect is not the field count:** the qwen35 path silently
  ignores 21 of 38 fields, the qwen4exp path ignores 5, `Open()` rejects exactly
  one, and `newRuntime` hand-copies 16 fields so
  `gpu.NewWithOptions(r, m, cap, Options{DisableMoETiles: true})` is a silent
  no-op. AGENTS.md section 5 rule 8 forbids silent fallback; section 9.2 requires
  explicit errors.
- **Changes:**
  1. Split into `Options` (geometry, KV, graph — the fields both paths read),
     `qwen35Options`, and `qwen4expOptions`. `Open` takes
     `(Options, qwen35Options)`; `OpenQwen4` takes `(Options, qwen4expOptions)`.
  2. Group the measurement-only toggles into a nested struct (for example
     `AB`/`RouteOverrides`), keeping every field name and every default.
  3. Make `newRuntime` pass `opts` through whole, like `qwen4_runtime.go:81`.
  4. As an interim measure if step 1 is deferred: make `Open` reject every field
     it does not read.
- **Decision required first (Q2):** turning 26 silently-ignored fields into hard
  errors will break any caller that sets them on the wrong path.
- **Acceptance:** no default, `if` condition, or selected route changes — the
  diff contains only field moves, qualified accesses, and the new rejections;
  `go vet -tags hip ./...`, `go build -tags hip ./...` and the full HIP suite
  pass; a new test asserts that a qwen35-only option passed to `OpenQwen4` (and
  vice versa) fails at compile time or with an explicit error.
- **Risk:** medium-high (~100 touch points plus error semantics).
  **Effort:** 1-2 days. **GPU:** yes.
- **Commit subject:** `gpu: split model options and reject fields the path ignores`

### S9 — Collapse the four `serving` backend adapters with two generics

- **Goal:** remove ~80 of ~200 lines of near-identical adapter code.
- **Changes:** a `sessionSequence[S]` generic over
  `Prefill([]int32, bool) ([]float32, error)` / `Decode(int32) ([]float32, error)` /
  `Snapshot() ([]byte, error)` / `Close() error`, and a `modelStateSequence[M, S]`
  for the CPU pair. Keep the four exported backend types as thin constructors so
  `serving/manager.go` and `cmd/*` are untouched.
- **Acceptance:** `go test -race ./serving ./cmd/yuuka-server` passes unchanged;
  the four `Backend`/`Sequence` assertions still compile; no exported symbol
  disappears.
- **Risk:** low-medium. **Effort:** half a day. **GPU:** no.
- **Commit subject:** `serving: share the backend adapters through two generics`

### S10 — Single-source the YQ4S snapshot codec

- **Goal:** one encoder and one decoder for the snapshot wire format.
- **Why:** two independent encoders for one format is a correctness hazard, not a
  style issue — a bug in one would not be caught by the other.
- **Changes:** export the codec from `model/qwen4exp` (or move it to `memory`,
  which both sides already import) and have `engine/gpu` call it; delete the
  duplicate magic/version constants.
- **Acceptance:** a new round-trip test encodes with the CPU path and decodes
  with the GPU path (and the reverse) for every state component; existing
  snapshot and graph-replay tests pass unchanged.
- **Blocking question (Q4):** which package owns the format.
- **Risk:** medium — a mistake here is a correctness regression.
  **Effort:** one day. **GPU:** yes.
- **Commit subject:** `qwen4exp: single-source the YQ4S snapshot codec`

### S11 — Make qwen35 cleanup match qwen4exp (behavior-adjacent)

- **Goal:** stop swallowing cleanup errors on the qwen35 path.
- **Why:** AGENTS.md 9.2 — "Never ignore an error from allocation, submission,
  synchronization, or cleanup" and "Cleanup errors must not hide the primary
  failure; join or report both."
- **Changes:** port `Qwen4Model.Close`'s (`qwen4_model.go:735-776`) and
  `Qwen4Session.release`'s (`qwen4_session.go:655-691`) shape to the qwen35
  types: take `stepMu`, add an `active` session counter so "sessions must be
  closed first" (`model.go:920-921`) is enforced rather than documented, and
  `errors.Join` every close error.
- **Acceptance:** new tests for (a) close with an open session, (b) a failing
  buffer close surfacing through `errors.Join`; no numerical path touched; no
  existing test changed.
- **Risk:** medium (error-reporting behavior changes). **Effort:** half a day.
  **GPU:** yes.
- **Commit subject:** `gpu: join cleanup errors and track open sessions on qwen35`

### S12 — Move the CPU reference runtime into `backend/cpu` (behavior-adjacent)

- **Goal:** make the layout match AGENTS.md section 7, which documents
  `backend/cpu/  # Reference backend`.
- **Why:** `engine` is documented as "Planner, executor, sampling" but is
  simultaneously the sampling loop, the CPU backend and the speculative decoder.
- **Changes:** move `cpuRuntime` and `qwen4CPURuntime` into `backend/cpu` (or a
  new `engine/cpu`) as exported `Runtime`/`Qwen4Runtime` satisfying
  `engine.Runtime`; `engine.New` and `engine.NewQwen4Exp` construct them. Both
  types are unexported and referenced only from `engine/engine.go:159,179`.
- **Acceptance:** `go test -race ./...` passes; `docs/architecture.md`'s layer
  table is updated if the ownership statement changes.
- **Blocking question (Q5):** `backend/cpu` versus a new `engine/cpu`.
- **Risk:** medium (package boundary change). **Effort:** one day. **GPU:** no.
- **Commit subject:** `cpu: move the reference runtime out of the engine package`

### S13 — Make the `model` → `backend/cpu` weight conversion explicit

- **Goal:** turn an invisible layout coupling into a compile-time contract.
- **Changes (pick one, do not do both):**
  - **Minimal:** add compile-time assertions next to each conversion, e.g.
    `var _ = cpu.GDNWeights(qwen35.Recurrent{})`, so a layout change fails at the
    conversion site rather than somewhere confusing.
  - **Structural:** move the `*Weights`/`*Config`/`*Scratch` types to the model
    layer and leave `backend/cpu` with pure kernels over explicit slices
    (`GDNPerTokenScan`, `GDNChunkedScan`, `GDNNormGate`, `MoEStep`).
- **Acceptance:** a deliberate field reorder in a scratch branch produces a clear
  compile error at the assertion (verify, then revert); `go test -race ./...`
  passes.
- **Risk:** low (minimal) / medium (structural). **Effort:** half a day / 1-2
  days. **GPU:** no.
- **Commit subject:** `cpu: assert the model weight layouts at the conversion sites`

### S14 — Move model-shape policy out of `backend/hip/dispatch.go` (behavior-adjacent)

- **Goal:** keep `backend/*` free of model-shaped magic constants.
- **Why:** these are shape predicates rather than architecture branches, so the
  letter of AGENTS.md section 7 holds today, but the constants belong in the
  planner.
- **Changes:** have the planner pass the geometry it wants (for example
  `PrefillAttentionMMA(heads, kvHeads, headDim, rows, position, dtype, allowRatio8 bool)`)
  and let `engine/gpu` decide `allowRatio8`.
- **Acceptance:** identical route selection on every shape covered by the
  existing dispatch tests and by the measured shape tables in `docs/kernels.md`;
  `go test -tags hip ./backend/hip ./engine/gpu` passes.
- **Risk:** medium — a mismatch is a silent performance regression, so the shape
  tables must be re-run and the comparison recorded.
  **Effort:** one day. **GPU:** yes.
- **Commit subject:** `hip: let the planner pass attention geometry to dispatch`

### S15 — Leaf Go cleanups (one commit each)

- **Items:**
  1. `model/qwen35/kv_format.go:24-30` — either drop the alias shim (have
     `cmd/*` call `memory.ParseKVFormat`) or wrap the underlying error with `%w`.
     Today it discards it.
  2. `engine/gpu/model.go:717-775` — promote one named `bufferSpec` type to
     package scope (reuse `qwen4_model.go:74-77`'s `qwen4BufferSpec` shape) and
     delete the 9 anonymous struct literals.
  3. `engine/gpu` — move the package doc out of `runtime.go:3-7` into `doc.go`
     and describe both architectures.
  4. `backend/cpu` — unexport or delete `L2NormHead` (`math.go:33`) and
     `Softplus` (`math.go:116`), which have no callers outside the package.
  5. IQ consistency — a Go test that parses the table literals in
     `kernels/hip/iq_decode.cuh` and compares them element-by-element with
     `tensor/iq_tables.go`; move the three hex fixtures into one shared location
     consumed by `tensor/quant_test.go`, `tests/hip/iq_moe_test.cpp` and
     `tests/hip/iq_moe_mmq_test.cpp`. Only if that proves insufficient, add a
     generator for the `iq_decode.cuh` table block, preserving the MIT
     attribution header (AGENTS.md section 14 on upstream code).
  6. `model/qwen35` loader mechanism — move `readMetadata[T]`
     (`model/qwen4exp/config.go:257-268`) into `gguf` and use it in both config
     loaders. Unify the **mechanism**, not the **policy**.
  7. `allRatios`/`qwen4Ratios` and the LCM block-alignment loop — export from
     `model/qwen4exp` and delete the `engine/gpu` copies
     (`qwen4_validate.go:30-39`, `qwen4_runtime.go:44-63`).
- **Acceptance:** each item is its own commit with `go test -race ./...` (and
  `-tags hip` where relevant) passing; item 5's new test must fail when one table
  entry is perturbed (verify, then revert).
- **Blocking question (Q8):** item 6 — is unifying the loader mechanism worth the
  cross-package dependency on `gguf`?
- **Risk:** low per item. **Effort:** half a day to two days total.
  **GPU:** only item 5's C++ half.
- **Commit subject:** one per item, e.g.
  `model: wrap the qwen35 KV format parse error`

## 5. Phase verification

```bash
gofmt -l $(git ls-files '*.go')          # must print nothing
go vet ./...
go build ./...
go test -race ./...
go vet -tags hip ./...

# GPU host, required to accept S8, S10, S11 and S14:
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build -j4 --output-on-failure
go build -tags hip ./...
go test -race -short -tags hip ./...

# S14 additionally requires re-running the measured shape tables in
# docs/kernels.md and recording the before/after comparison.
```

## 6. Phase definition of done

- [x] S8-S15 each landed as its own commit with an English imperative subject.
- [x] No `Options` field is silently ignored on either model path; `newRuntime`
      forwards `opts` whole; a test proves a wrong-path option fails.
- [x] S8's diff contains no default change, no `if` condition change and no route
      change — verified against the checklist in section 2.
- [x] One YQ4S encoder and one decoder exist, with a CPU↔GPU round-trip test.
- [x] qwen35 `Close` joins errors, takes `stepMu`, and tracks open sessions.
- [x] The CPU reference runtime lives outside the `engine` package.
- [x] The model → `backend/cpu` layout coupling is a compile-time assertion (or
      the weight structs moved), proven by a deliberate reorder in a scratch
      branch.
- [x] `backend/hip/dispatch.go` contains no model-named shape constant, and the
      measured shape tables show identical route selection.
- [x] No test was deleted, weakened, or re-pinned.
- [x] Each behavior-adjacent step (S8, S11, S12, S14) records its decision and
      its new test in the commit body.
