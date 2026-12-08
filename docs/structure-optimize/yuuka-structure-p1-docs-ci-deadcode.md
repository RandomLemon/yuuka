# Phase 1 — documentation, CI, dead code, and leaf extraction (S1-S7)

Status: **complete on 2026-12-08.** Split from
`yuuka-structure-optimization.md` (revision 4) on 2026-12-08. Landed in commits
`7d5585f` (S1), `09bbdee` (S2), `c3b8175` (S3), `a5482a0` (S4), `da387e3` (S5),
`f383646` (S6), and `4976261` (S7).
Target tree: this repository at `7189871`.

Read the index file first for the execution protocol (section 3), the canonical
verification block (section 4) and the guardrails (section 6). This file is
self-contained for the steps it owns.

## 1. Character and prerequisites

| Item | Value |
| --- | --- |
| Steps | S1, S2, S3, S4, S5, S6, S7 |
| GPU | Not required to implement. Needed to *run* the HIP tests that verify S4 and S5. |
| Runtime behavior change | None. S7 changes documentation layout only. |
| Rough effort | ~3 days |
| Prerequisites | None. This phase can start immediately. |
| Blocking questions | Q1 (S3), Q6 (S5), Q7 (S6) — see index section 8. |

Every step here is independently revertable and safe to land in any order,
except: land S1 before S7 (S7 edits anchors that S1's index links point at), and
land S3 before any step that could add an importer of the deleted `backend`
package.

## 2. Guardrails for this phase

- Do not touch the intrinsically divergent pairs listed in index section 6
  (`plan.go` ↔ `plan_qwen4exp*.go`, `speculative.go` ↔ `qwen4_mtp.go`, and the
  rest). This phase's extractions are leaf-level only.
- Do not unify the three generation loops in S4 — their similarity is 0.17 and
  the difference is intrinsic (serving is chunk-budget-driven and interleaves
  scheduler `StepStats`).
- Do not change any default, route, or tolerance in S4's extractions.
- S5 changes test *placement* only. Test gating is already correct: all 26
  `engine/gpu` and 4 `serving` GPU test files are build-tagged and heavy tests
  are env- or `Short`-gated. Do not "improve" the gating.

## 3. Evidence for this phase

| Fact | Evidence |
| --- | --- |
| `docs/prefill-optimization/` (40 files, 6,853 lines) and `docs/qwen3.8flash/` (22 files, 7,861 lines) are ~68% of all docs and are linked from no top-level index | `find docs`; grep in `docs/README.md`, `README.md`, `AGENTS.md` |
| `docs/benchmarks/qwen3.8_flash_next_iq3_s.md` is 2,433 lines, mixing the release record with a chronological trial log (`P6b ... trial`, `P7.2C acceptance trial`, `Long-context prefill baseline, December 4`) | heading inventory |
| 25,827 of 48,043 Go lines (54%) are behind `//go:build hip`; `ci.yml` never compiles or vets them | line counts; `.github/workflows/ci.yml` |
| `go vet -tags hip ./...` exits 0 on this host | run 2026-12-08 |
| `backend/backend.go` (108 lines) has **zero importers**, added in the first scaffold commit `cf4d74c` (2026-11-11) | `grep -rn 'yuuka-ai/yuuka/backend"'`; `git log --follow` |
| `docs/architecture.md:91-168` documents `Backend`/`Executable`/`ExecutionPlan`/`Op` as the intended seams; `*hip.Device` does not satisfy `backend.Backend` (no `Compile`, no `Capabilities()`) | file read |
| The real seams are `engine.Runtime` (`engine/engine.go:57-76`) and `serving.Backend`/`serving.Sequence` (`serving/types.go:16-45`) | file read |
| `argmax` over `[]float32` exists 3× byte-identical: `engine/speculative.go:266-274`, `engine/gpu/qwen4_mtp.go:115-123`, `engine/gpu/runtime_test.go:173-180` | grep |
| UTF-8 incremental decoder exists 2× at 0.91 similarity: `engine/text.go:15-45`, `serving/text.go:14-40` (`textStream` only adds a `strings.Builder` accumulator) | normalized diff |
| Stop-token-set construction exists 3× identically: `engine/engine.go:243-249`, `engine/speculative.go:109-115`, `serving/task.go:79-85` | grep |
| Profiling harnesses are `Test*` in the unit-test package: `decode_profile_test.go` 697, `moe_profile_test.go` 582, `prefill_profile_test.go` 168, `qwen4_bench_test.go` 1,133 = 2,580 of 8,738 test lines; they reach unexported internals (`s.prefillPlan`, `rt.session`, `newRuntime`, `m.prefill`, `qwen4OK`, `parseProfilePrefixes`) | `wc -l`; file read |
| `TestMain` and `sharedQwen4Real` live in `qwen4_real_test.go:121-150`, so all 26 test files depend on a qwen4exp file for their harness | file read |
| The tiny-fixture preamble is inlined 3× in `engine/gpu/fixture_test.go` (`:18-36`, `:84-102`, `:158-176`) while `model/qwen35/fixture_test.go:14-34` already has an `openTinyFixture(t)` helper | file read |
| 15 exported `Plan.Add*` methods are never called from any Go code (including tests); `AddMoEReduceHCCombineQ8At` (`hip.go:3336`) is a 4-line wrapper over the `Mode` variant | call-site counts |
| The header declares 96 `YUUKA_OP_*` symbols; `hip.go` references 90; **`YUUKA_OP_DEQUANT_F16` has no Go binding** although AGENTS.md section 3 names `yuuka_dequant_f16` as a device decoder | symbol diff |

## 4. Steps

### S1 — Link the two orphan documentation trees from the index

- **Goal:** make `docs/README.md` a complete index, as AGENTS.md section 12
  requires.
- **Changes:** add `docs/prefill-optimization/` and `docs/qwen3.8flash/` to
  "Module indexes", one bullet each, linking their own `README.md`. Optionally
  mirror in `README.md` without duplicating content.
- **Acceptance:** `grep -n "prefill-optimization\|qwen3.8flash" docs/README.md`
  returns both entries; documentation-only diff.
- **Risk:** none. **Effort:** minutes. **GPU:** no.
- **Commit subject:** `docs: index the prefill-optimization and qwen3.8flash trees`

### S2 — Type-check the HIP-tagged Go surface in PR CI

- **Goal:** stop shipping 54% of the Go code without a PR-time compile check.
- **Changes:** `.github/workflows/ci.yml` — add `go vet -tags hip ./...` after
  the "Vet" step.
- **Acceptance:** the new step passes on `ubuntu-latest`. Verified exit 0 on the
  development host; `go vet` does not link `libyuuka_hip.so`, and the cgo
  preamble includes only the in-repo `bridge/yuuka_hip.h` plus stdlib, so a
  stock runner with a C compiler should suffice.
- **Fallback if the runner's cgo fails:** do not weaken the gate. Vet only the
  non-cgo HIP packages
  (`go vet -tags hip ./engine/gpu ./serving ./cmd/yuuka ./cmd/yuuka-server`),
  record the limitation in `docs/testing.md`, and keep the full check in
  `hip.yml`.
- **Risk:** low (CI only). **Effort:** minutes. **GPU:** no.
- **Commit subject:** `ci: vet the hip-tagged Go packages on pull requests`

### S3 — Remove the dead `backend` seam and document the real seams

- **Goal:** delete an abstraction nobody implements and stop the design document
  from presenting it as the contract.
- **Why:** 108 lines with zero importers since the first scaffold commit, plus a
  document section that describes it as the seam. The real seams are
  `engine.Runtime` and `serving.Backend`/`Sequence`.
- **Changes:**
  - Delete `backend/backend.go`.
  - Rewrite `docs/architecture.md` section 4 around the seams that exist —
    `engine.Runtime` (CPU and HIP), `serving.Backend`/`Sequence`
    (consumer-defined), the HIP plan/op contract in
    `backend/hip/bridge/yuuka_hip.h`, and the buffer/event ownership rules that
    already live in `backend/hip`. Keep sections 4.1 and 6 substantively
    unchanged.
- **Acceptance:** `go build ./...`, `go vet ./...`, `go test -race ./...` pass;
  `grep -rn 'yuuka-ai/yuuka/backend"'` returns nothing; no document references
  `backend.Backend`, `backend.ExecutionPlan`, or `backend.Executable`.
- **Blocking question:** Q1 — confirm no external consumer imports the package
  before deleting.
- **Risk:** low, but it edits a contract document and needs a reviewer.
  **Effort:** half a day. **GPU:** no.
- **Commit subject:** `backend: drop the unused execution seam and document the real one`

### S4 — Extract three leaf helpers that exist in duplicate

- **Goal:** remove byte-identical duplication with no behavior change.
- **Changes (three small commits, or one if the reviewer prefers):**
  1. `argmax` over `[]float32` → one implementation (in `tensor` or `engine`),
     replacing `engine/speculative.go:266-274`,
     `engine/gpu/qwen4_mtp.go:115-123`, and the test copy at
     `engine/gpu/runtime_test.go:173-180`.
  2. UTF-8 incremental decoder → one implementation (for example
     `tokenizer/stream` or `internal/textstream`), replacing `engine/text.go:15-45`
     and `serving/text.go:14-40`.
  3. Stop-token-set construction → one exported helper in `engine`, replacing
     `engine/engine.go:243-249`, `engine/speculative.go:109-115`,
     `serving/task.go:79-85`.
- **Explicitly out of scope:** unifying the three generation loops.
- **Acceptance:** `go test -race ./...` and `go test -race -short -tags hip ./...`
  pass; the extracted helpers have direct unit tests, including invalid-byte
  handling for the UTF-8 stream.
- **Risk:** low. **Effort:** half a day. **GPU:** needed to run the HIP tests.
- **Commit subject:** `engine: share the argmax, utf-8 stream, and stop-set helpers`

### S5 — Take the profiling harnesses out of the unit-test binary

- **Goal:** stop compiling ~2,580 lines of profiling/benchmark harness into the
  normal HIP test binary, and stop a "real model" file from owning `TestMain`.
- **Why the build tag and not `bench/`:** the harnesses must stay in
  `package gpu` because they reach unexported internals; an external
  `package gpu_test` cannot see any of that.
- **Changes:**
  - Add `//go:build hip && linux && profile` to `decode_profile_test.go`,
    `moe_profile_test.go`, `prefill_profile_test.go`, `qwen4_bench_test.go`.
  - Move `TestMain` and `sharedQwen4Real` from `qwen4_real_test.go:121-150` into
    a new `engine/gpu/main_test.go`.
  - Optionally add a per-package tiny-fixture helper and delete the three inlined
    copies in `engine/gpu/fixture_test.go`. Note this increases `tests/fixture`
    coupling (`gguf`, `tokenizer`, `model/qwen35`, `testing`); a 20-line helper
    per test package is an acceptable alternative.
  - Document the profiling invocation in `docs/testing.md`:
    `go test -tags 'hip profile' -run TestGPUProfile -v ./engine/gpu`.
- **Acceptance:** `go test -tags hip ./engine/gpu` compiles and runs only
  correctness tests; `go test -tags 'hip profile' ./engine/gpu` still compiles
  the harnesses; no gate in `docs/testing.md` is weakened.
- **Blocking question:** Q6 — tag versus `bench/`.
- **Risk:** low (test-only). **Effort:** half a day. **GPU:** yes, to run them.
- **Commit subject:** `gpu: gate the profiling harnesses behind a profile build tag`

### S6 — Delete the dead Go plan wrappers and guard opcode binding coverage

- **Goal:** remove 15 exported `Plan.Add*` methods no Go code calls, and add a
  check that every opcode has a Go binding.
- **Why:** the C++ opcodes remain reachable from `tests/hip/*.cpp`, so deleting
  the Go wrappers orphans no kernel. The coverage check would have caught
  `YUUKA_OP_DEQUANT_F16`, which has no Go binding although AGENTS.md section 3
  names `yuuka_dequant_f16` as a device decoder.
- **Changes:**
  - Delete (or explicitly document as "reserved for a planned caller") the 15
    methods listed in section 3.
  - Add a small Go test (or a script wired into
    `scripts/check_clean_build.sh`) that parses
    `backend/hip/bridge/yuuka_hip.h` and asserts every `YUUKA_OP_*` opcode is
    referenced by `backend/hip`, with an explicit allow-list for intentionally
    native-only opcodes.
- **Acceptance:** `go vet -tags hip ./...` and `go build -tags hip ./...` pass;
  the new check fails when a binding is removed (verify with a temporary local
  edit, then revert); `YUUKA_OP_DEQUANT_F16` is either bound or allow-listed with
  a reason in `docs/kernels.md`.
- **Blocking question:** Q7 — is `YUUKA_OP_DEQUANT_F16` intentionally
  native-only?
- **Risk:** low. **Effort:** half a day. **GPU:** no.
- **Commit subject:** `hip: drop the uncalled plan wrappers and check opcode binding coverage`

### S7 — Split the Qwen3.8 benchmark report into record plus trial log

- **Goal:** keep `docs/benchmarks/qwen3.8_flash_next_iq3_s.md` a stable release
  record and move the chronological trial log out of it.
- **Changes:**
  - Move the trial sections into a `trials/` subtree (pick one location —
    `docs/benchmarks/qwen3.8_flash_next_iq3_s/trials/` or
    `docs/qwen3.8flash/trials/` — and record the choice in the report),
    preserving every measurement and its metadata verbatim.
  - Leave a short pointer section per moved trial with the original heading text
    so existing prose links keep resolving.
  - Update `docs/benchmarks.md` and every intra-doc anchor
    (`grep -rn "qwen3.8_flash_next_iq3_s.md#"`).
- **Acceptance:** no measured value, environment field, or decision is lost —
  verify by diffing concatenated old and new content with headings normalized;
  every anchor resolves.
- **Risk:** medium (documentation integrity). **Effort:** half a day.
  **GPU:** no.
- **Commit subject:** `docs: split the qwen3.8 trial log out of the benchmark report`

## 5. Phase verification

```bash
# Everything here is verifiable without a GPU except the S4/S5 HIP runs.
gofmt -l $(git ls-files '*.go')          # must print nothing
go vet ./...
go build ./...
go test -race ./...
go vet -tags hip ./...

# GPU host only, for S4 and S5:
go build -tags hip ./...
go test -race -short -tags hip ./...
go test -tags 'hip profile' -run TestGPUProfile -v ./engine/gpu   # S5 harness still compiles
```

## 6. Phase definition of done

- [x] S1-S7 each landed as its own commit with an English imperative subject.
- [x] `docs/README.md` indexes every documentation tree; the Qwen3.8 report has
      no lost measurement and no broken anchor.
- [x] `ci.yml` type-checks the HIP-tagged Go packages on pull requests.
- [x] `github.com/yuuka-ai/yuuka/backend` no longer exists and
      `docs/architecture.md` section 4 describes the real seams.
- [x] `argmax`, the UTF-8 stream and the stop-set builder each have one
      implementation with a direct unit test.
- [x] `go test -tags hip ./engine/gpu` no longer compiles the profiling
      harnesses; `TestMain` lives in `main_test.go`.
- [x] The uncalled `Plan.Add*` methods are gone or documented, and the opcode
      binding check fails when a binding is removed. The fresh sweep found 16
      dead methods (the 15 from the plan plus `AddKVWriteAt`, which became dead
      when its only caller was removed); all 16 were deleted, and
      `YUUKA_OP_DEQUANT_F16` plus the two dense KV-write opcodes are
      allow-listed with reasons in `docs/kernels.md`.
- [x] No test was deleted, weakened, or re-pinned; no default route, tolerance or
      measured value changed.
- [x] Each commit body records which commands ran and which were skipped, with
      the reason.
