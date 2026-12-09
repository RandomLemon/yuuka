# Phase 6 — verification gate and optional contract-level changes (S28-S30)

Status: **S28 landed; S29 landed (ABI 33 route selector, variant opcodes
deprecated); S30 deferred by decision.** Split from
`yuuka-structure-optimization.md` (revision 4) on 2026-12-08.
Target tree: this repository at `7189871`.

Read the index file first for the execution protocol (section 3), the canonical
verification block (section 4) and the guardrails (section 6). This file is
self-contained for the steps it owns.

## 1. Character and prerequisites

| Item | Value |
| --- | --- |
| Steps | S28, S29, S30 |
| GPU | **Required** — S28 validates the HIP tier, S29 and S30 need the full HIP suite. |
| Runtime behavior change | S28: none (gate plumbing). **S29: ABI change.** S30: none (package boundary, no ABI impact). |
| Rough effort | ~1 week+ |
| Prerequisites | P1 S2 for S28 (the new vet step should already be proven). **P2 S8 for S30** (the option seam must be explicit before the package split). |
| Blocking questions | Q3 (S29) — see index section 8. |

S28 can land as soon as P1 S2 has. S29 and S30 are optional and should each be
started only after an explicit decision; they are the two largest changes in the
whole plan.

## 2. Guardrails for this phase

- **S28 must not lower any gate.** `docs/testing.md:538-549` already documents a
  stronger HIP tier than `hip.yml` runs; the change aligns the code to the
  document, never the reverse.
- **S29 is the only step in the whole plan that changes an external contract.**
  Do not start it without an explicit decision to accept an ABI bump. If the
  answer is no, S29 stays out of scope and the opcode count keeps growing with
  each fused route — that is an acceptable, documented outcome.
- **S30 has no ABI impact**: the C ABI lives entirely in
  `backend/hip/bridge/`, and the Go facade re-exports with type aliases so
  `serving/backend_hip.go` and `cmd/*` need no edits.
- S30 must not reintroduce a model-architecture branch into a shared layer
  (AGENTS.md section 7 dependency direction).
- Do not touch the intrinsically divergent pairs in index section 6 while doing
  S30. The sub-package split is about file and package boundaries, not about
  unifying `plan.go` with `plan_qwen4exp*.go`.

## 3. Evidence for this phase

| Fact | Evidence |
| --- | --- |
| The verification gate is defined in three places: `docs/testing.md:538-549`, `.github/workflows/ci.yml` + `.github/workflows/hip.yml`, and `scripts/check_clean_build.sh` | file read |
| `hip.yml` runs `go test -tags hip -count=1 ./backend/hip ./engine/gpu ./serving ./cmd/yuuka-server` — four packages, no `-race` — while `docs/testing.md` documents `ctest --test-dir build -j4`, `go test -race -short -tags hip ./...`, and the opt-in real-model run | file read |
| `scripts/check_clean_build.sh` mirrors the CI commands verbatim, including the same four-package HIP test list, so the two can drift | file read |
| 75 `YUUKA_OP_*` enum assignments and `YUUKA_HIP_ABI_VERSION 31`; the variant families are `MOE_GATE_UP_{Q8,MMQ,F16,SELECTED,GROUPED_WS}`, `MOE_DOWN_*`, `ATTENTION_*_PAGED`, `*_BATCH` | `yuuka_hip.h` |
| Adding one opcode currently requires coordinated edits in five tables (validator, `execute_op`, `op_is_graph_capturable`, Go `OpName`, Go `opRoles`) — see Phase 3 | grep counts |
| `engine/gpu` is 16 non-test files / 8,510 lines containing two complete model implementations (qwen35: `model.go` 945, `plan.go` 1,275, `session.go` 668, `runtime.go` 238, `validate.go` 112; qwen4exp: `qwen4_model.go` 776, `plan_qwen4exp_prefill.go` 1,539, `qwen4_session.go` 831, `qwen4_mtp.go` 522, `qwen4_session_prefill.go` 356, `qwen4_prefill.go` 293, `plan_qwen4exp.go` 283, `qwen4_validate.go` 281, `qwen4_runtime.go` 193, `qwen4_mtp_policy.go` 104, `plan_qwen4exp_mtp.go` 94) | `wc -l` |
| They share exactly these primitives: `weight` (`model.go:21`), `prefillOutput` (`plan.go:677`), `SessionOptions` (`session.go:14`), `Options` (`model.go:108`), `stepMu`, `prefillGen`, and the `defaultPrefillChunk`/`maxPrefillChunk`/`maxSpecDraft` constants (`model.go:440-443`) | grep |
| Test lines (8,738) exceed production lines (8,510) in `engine/gpu` | `wc -l` |

## 4. Steps

### S28 — Single-source the verification gate and align the HIP tier

- **Goal:** one definition of the gate instead of three, and a HIP tier that
  matches what `docs/testing.md` already documents.
- **Changes:**
  - `.github/workflows/ci.yml` and `.github/workflows/hip.yml` call
    `scripts/check_clean_build.sh` (and `--hip` respectively) instead of
    repeating the command list.
  - `scripts/check_clean_build.sh --hip` runs the documented gate:
    `ctest --test-dir build -j4 --output-on-failure`, `go build -tags hip ./...`,
    `go test -race -short -tags hip ./...`, plus the opt-in real-model run on the
    GPU host.
  - `docs/testing.md` matches the script exactly.
- **Acceptance:** the three sources contain the same command set; a full `--hip`
  run passes on the gfx1151 host with `YUUKA_TEST_MODEL` set; no gate is lowered.
- **Risk:** medium. **Effort:** half a day. **GPU:** yes.
- **Commit subject:** `ci: single-source the verification gate in check_clean_build.sh`

**Outcome (2026-12-09):** landed as `ci: single-source the verification gate in
check_clean_build.sh`. The script now is the only place the command list lives:

- CPU tier: `gofmt -l`, `go vet ./...`, `go vet -tags hip ./...`,
  `go build ./...`, `go test -race ./...` (the HIP-tagged vet that used to live
  only in `ci.yml` moved into the script).
- `--hip` tier: CMake configure and build, `ctest --test-dir build -j4
  --output-on-failure`, `go build -tags hip ./...`, `go test -race -short -tags
  hip ./...`, and `go test -race -tags hip ./engine/gpu -run
  'TestRealQwen4ExpGPU'` when `YUUKA_TEST_MODEL` is set (otherwise it prints the
  skip).
- `ci.yml` and `hip.yml` are now one step each that calls the script;
  `docs/testing.md` quotes the same list and points at the script as the single
  source.
- Verified: the CPU tier and the `--hip` tier both run to completion on the
  gfx1151 host in this session (`clean build checks passed`). The `-short` HIP Go
  tier replaced the old four-package `go test -tags hip` list, so the gate is
  wider, not narrower; the real-model step is unchanged in intent and still
  opt-in, and it keys on `YUUKA_TEST_QWEN4_MODEL` (the variable the real-model
  tests actually read), not on the older `YUUKA_TEST_MODEL`.
- Not verified here: the real-model step itself. This host has no qwen4exp GGUF
  (the Flash-Next test model is a different architecture and its first unsupported
  tensor stops the loader) and no built `strix-llama.cpp` oracle, so the run
  either skips or fails in test setup, not in the gate. It stays part of the CI
  GPU job with the secret-provided model and oracle.

### S29 — Route enums instead of variant opcodes (ABI change, optional)

- **Goal:** stop ABI growth for "same math, different route" variants.
- **Why:** every fused route currently appends an opcode and bumps the ABI
  version; 75 opcodes and ABI 31 already.
- **Changes:**
  - Introduce a route enum plus a parameter descriptor for the variant families.
  - Deprecate the variant opcodes; bump `YUUKA_HIP_ABI_VERSION`.
  - Update `backend/hip/hip.go`, `opinfo.go`, `dispatch.go`, the planner and the
    native tests.
- **Blocking question (Q3):** is an ABI bump acceptable? **Resolved
  2026-12-09: yes; execute S29 with an explicit ABI bump and changelog.**
- **Acceptance:** a documented ABI transition in `docs/kernels.md` and
  `docs/architecture.md` section 6.1; old opcodes either removed with a version
  bump or kept behind an explicit deprecation; `ctest` and the HIP Go tests pass.
- **Risk:** high — the only external-contract change in the plan.
  **Effort:** multi-day. **GPU:** yes.
- **Commit subject:** `bridge: replace variant opcodes with route enums`

**Outcome (2026-12-09):** landed as `bridge: add the route selector and
deprecate the MoE and LM head variant opcodes`. ABI 33 adds `yuuka_op.route`
(plus a reserved alignment word) and the `YUUKA_ROUTE_*` selector. The MoE
gate/up and down families and `LM_HEAD_WS` are expressed as routes on their
base opcodes: the Go planner emits `MOE_GATE_UP`/`MOE_DOWN` with
`YUUKA_ROUTE_MOE_{GROUPED,GROUPED_WS,Q8,MMQ,F16,SELECTED}` and `LM_HEAD` with
`YUUKA_ROUTE_LM_HEAD_WIDE`. Route wrappers in the bridge dispatch to the same
validators and launchers the variant opcodes used, so native callers keep
working. The eleven variant opcodes are kept for the ABI 33 compatibility
window and documented as deprecated; the op-binding test records each
replacement, and a later bump removes them. `RequiredABI` and the startup check
were bumped to 33.

Decisions and limitations recorded:

- The other variant families named in the evidence (attention paged forms, the
  `*_BATCH` forms, `GEMV_BATCH`, `MOE_ROUTE_SELECTED`) still have their own
  opcodes. Converting them is the same route-wrapper pattern and is left for a
  follow-up slice; deprecating them now without a Go consumer would only move
  the compatibility surface around.
- The route is a plain `uint32_t` on the op rather than a separate parameter
  descriptor array. The per-op documentation already owns the meaning of each
  route and its fields; a descriptor array would duplicate it across the C and
  Go boundaries.
- Verified: `cmake --build`; `ctest -j4` (29/29, including the native tests that
  still use the deprecated opcodes); `go build/vet -tags hip ./...`; `go test
  -race -short -count=1 -tags hip ./backend/hip/ ./engine/gpu/ ./serving/
  ./cmd/yuuka-server/`; `go test ./tests/opbindings/`.

### S30 — Split `engine/gpu` into `qwen35` / `qwen4exp` sub-packages (optional, last)

- **Goal:** stop two complete model implementations from sharing one package.
- **Prerequisite:** Phase 2 S8 must land first so the option seam is explicit.
- **Changes:**
  - `engine/gpu` becomes a facade (shared `Options`, `SessionOptions`, `weight`,
    `prefillOutput`, constants, `argmaxFloat32`) plus `engine/gpu/qwen35`,
    `engine/gpu/qwen4exp`, and `engine/gpu/internal/gpuopts` to break the
    parent/child import cycle.
  - Re-export with type aliases (`type Model = qwen35.Model`,
    `var Open = qwen35.Open`) so `serving/backend_hip.go` and `cmd/*` need no
    edits.
- **Acceptance:** `go build -tags hip ./...`, `go vet -tags hip ./...` and the
  full HIP suite pass; no exported symbol disappears from `engine/gpu`; the
  facade file is the only place that knows both sub-packages; no
  model-architecture branch appears in a shared layer.
- **Risk:** high — the largest change in the plan. Do it last, alone, and only if
  S8 plus Phase 4 S25 did not already make the package navigable.
  **Effort:** 2-3 days. **GPU:** yes.
- **Commit subject:** `gpu: split the qwen35 and qwen4exp runtimes into sub-packages`

## 5. Phase verification

```bash
# S28: run the script itself, both tiers.
scripts/check_clean_build.sh
scripts/check_clean_build.sh --hip        # GPU host, with YUUKA_TEST_MODEL set

# S29 and S30: full native + HIP tier.
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build -j4 --output-on-failure
go build -tags hip ./...
go vet -tags hip ./...
go test -race -short -tags hip ./...

# S29 additionally: confirm the Go startup ABI check (hip.go:50-57) matches the
# bumped YUUKA_HIP_ABI_VERSION, and that docs/architecture.md's ABI changelog
# lists the new version in order.
```

## 6. Phase definition of done

- [ ] S28, S29 and S30 each landed as its own commit with an English imperative
      subject.
- [ ] `docs/testing.md`, the two workflows and `scripts/check_clean_build.sh`
      contain the same command set; the HIP tier runs `-race -short` over
      `./...`.
- [ ] No gate was lowered to make S28 pass.
- [ ] S29: the ABI version is bumped, the Go startup check matches it, the
      changelog is in order, and the variant families are expressed as routes.
      **Or** S29 was explicitly declined and the decision is recorded.
- [ ] S30: `engine/gpu` is a facade over two sub-packages; no exported symbol
      disappeared; no model-architecture branch entered a shared layer.
      **Or** S30 was explicitly declined and the decision is recorded.
- [ ] No test was deleted, weakened, or re-pinned; no kernel, route, tolerance or
      measured value changed.
