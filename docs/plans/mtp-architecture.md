# MTP Architecture Review and Execution Plan

Status: executed. Steps 0–6 are implemented and verified (CPU tests with
`-race`; HIP tiny-fixture tests on gfx1151; real-checkpoint gates skipped with
`YUUKA_TEST_QWEN4_MODEL` unset). Steps 7–8 landed as documentation and
measurement plans only. Open decisions applied: `--prefix-state-mb` defaults to
0 (unlimited), and the deferred `CycleResult` struct refactor remains
deferred. This document records an architecture-level review of the greedy
MTP speculative-decoding path (`serving` → `scheduler` → `engine` →
`engine/gpu/qwen4exp`) and the executed stepwise plan. Behavioral contracts
remain owned by [serving.md](../serving.md) and
[architecture.md](../architecture.md); each step updates the owning document in
the same change (AGENTS.md §12).

## 1. Review findings

The layering skeleton is sound: consumer-defined optional interfaces
(`serving.MTPSequence`, `serving.MTPBackend`), explicit capability/capacity
errors, transactional tagged prefix-cache inserts, device-resident
checkpoints, and documented cancellation safe points. The findings below are
ordered by severity.

### F1. Three speculative loops with diverged policy (high)

Three drivers exist:

| Loop | Location | Adaptive depth | Profile | Draft/accept stats |
| --- | --- | --- | --- | --- |
| Prompt-lookup host loop | `engine/speculative.go` `generateSpeculative` | — | — | yes |
| Device monolithic loop | `engine/gpu/qwen4exp/qwen4_mtp.go` `mtpDecodeRunLocked` | yes | yes | yes |
| Serving per-cycle driver | `serving/task.go` `decodeMTPOnce` | no | no | dropped |

`MTPAdaptiveDepth` and `Tuning.MTP.Profile` only take effect inside
`mtpDecodeRunLocked`. The serving path calls
`MTPDecodeCycle → mtpCycleLocked(ctx, anchor, limit, nil)` and bypasses the
depth controller (`newQwen4MTPDepth`) entirely. Consequences:

- The production env switch `YUUKA_QWEN4_MTP_ADAPTIVE` is silently inert on
  the server MTP path, which conflicts with the explicit-failure principle
  (AGENTS.md §5.8).
- Depth policy is embedded in one driver instead of being a reusable
  component above the cycle API; CLI and server MTP behavior diverge, and
  every future policy change must be made twice.

### F2. Serving discards drafted/accepted (high)

`serving/task.go` `decodeMTPOnce` drops the `drafted`/`accepted` return
values of `MTPDecodeCycle`. Neither `serving.Result` nor `Metrics` nor
`/metrics` exposes acceptance, while `engine.GenerateResult` carries
`DraftTokens`/`AcceptedDraft`. The only production entry point for MTP (the
server) cannot measure its benefit, which conflicts with the Phase 5
acceptance rule "opt-in features with measured benefit" (AGENTS.md §8,
§11.2).

### F3. Cycle state ownership split without cross-validation (high)

The serving task owns `mtpAnchor`/`mtpHasAnchor`; the session owns
`mtpPos`/`mtpLastToken`/pending hidden rows; `nextAnchor` is passed between
layers each cycle. The session does not retain the expected anchor, so a
caller supplying a wrong anchor is not rejected: verification compares
against the wrong token and silently emits a wrong correction, breaking the
core guarantee that emitted tokens equal the plain greedy continuation.

### F4. Backend-specific KV layout knowledge in generic serving (medium)

`serving/manager.go` `build` hardcodes `copyLast=true` for MTP prefix hits
because "MTP resume writes the draft KV row at position-1". That is one
backend's resume write pattern encoded as generic serving policy.
`MTPSequence` doc comments likewise describe model-specific draft-KV and
pending-hidden-row semantics. A second MTP backend with a different resume
pattern would silently get the wrong sharing policy.

### F5. Asymmetric prefix-cache capability reuse (medium)

Plain requests can restore MTP-tagged entries (cross-tag `Lookup`, YQ4M
unwrap in `restore`), but MTP requests accept only MTP-ready entries
(`LookupFiltered` + `MTPPrefixReady`). A plain entry for the identical prompt
forces a full target re-prefill even though the target KV blocks are
reusable; only the draft sidecar and draft KV rows are missing. In mixed
greedy/non-greedy traffic under `--mtp-draft`, the same prompt is cached
under two tags and "plain first, MTP second" sequences lose all prefix
benefit. This is documented behavior today, but the expensive full re-prefill
is the default fallback and deserves an explicit open question.

### F6. Memory budgeting blind spots (medium)

- `Options.MTPCheckpointBudgetBytes` covers only active-session device
  bytes. Host-side YQ4M envelopes in the prefix cache embed a full YQ4S
  snapshot (~93 MiB class for the 35B model); `memory.PrefixCache` bounds
  only entry count (server default 64) and blocks, never state bytes.
  Cached MTP envelopes can therefore pin multiple GiB of host RAM, and dual
  tags double the entry count per prompt.
- `Qwen4Model.MTPSessionBytes()` (computed from `codec.Parts()`) and
  `ensureMTPTargetCheckpointLocked` (computed from `stateParts`) are two
  independent accountings of the same budget. They agree today but can
  drift when a state part is added, causing admission to under-reserve.

### F7. Scheduler granularity vs cycle cost mismatch (documented trade-off)

One MTP cycle is one `DecodeOnce` opportunity, but it contains the draft
chain, checkpoint save, verify, optional restore/replay, and rebuild, all
under the model-wide `stepMu`. `DecodePerCycle`/`MaxBatch` count steps, not
work or time. Mixed MTP/plain traffic amplifies inter-step latency jitter
for plain requests, and cancellation is only observed at cycle boundaries,
so a long-context cycle can exceed the 5 s `CancelGrace` and exercise the
background-release path. The scheduler's fairness assumptions and the real
cycle cost have no written contract.

### F8. Interface hygiene (low)

- `MaxDraft` normalization (≤0 → 4, >16 → 16) is duplicated in
  `serving.Manager.Generate`, `serving.Manager.build`, and
  `engine.SpeculativeOptions.normalize`.
- `MTPAvailable` appears on both `MTPBackend` and `MTPSequence`.
- `MTPSequence` embeds `Sequence`, giving one object two prefill/decode
  families. qwen4exp invalidates draft state via `clearMTPPromptLocked()` at
  every plain entry point, but mode exclusivity is a convention, not part of
  the interface contract; a new backend can miss one entry point and cause
  silent state pollution.
- `MTPDecodeCycle` returns five bare values; a `CycleResult` struct would
  be a more stable contract (optional, deferred).

## 2. Execution plan

Each step is one atomic, independently verifiable change (AGENTS.md §14).
Steps touching `engine/gpu/qwen4exp` require `-tags hip`, a built
`libyuuka_hip.so`, and gfx1151 hardware; when unavailable, skip with an
explicit reason and never report a silent pass (AGENTS.md §11.1).

### Step 0 — Baseline (no code change)

1. Run `go build ./...`, `go vet ./...`, `go test ./...`; record the green
   baseline.
2. Verify GPU availability (`rocminfo`, `libyuuka_hip.so`, CMake build) and
   list which hip-tagged tests can run on this machine.
3. Confirm the fixture/env gates for the MTP tests in
   [testing.md](../testing.md) (tiny fixture vs real checkpoint).

Output: a local verification matrix referenced by every later step.

### Step 1 — P0: MTP observability in serving (F2, part of F8)

Changes:
- `serving/task.go`: accumulate `drafted`/`accepted` in `decodeMTPOnce`.
- `serving/types.go`: add `DraftTokens`/`AcceptedDraft` to `Result`, named
  consistently with `engine.GenerateResult`.
- `serving/manager.go`: populate them in `result()`; add aggregate counters
  (atomic) exposed through `Metrics()`.
- `internal/httpserver`: export the counters on `/metrics`; surface the
  `Result` fields where applicable.
- Fold the duplicated `MaxDraft` normalization into one helper.

Tests: extend the fake-backend assertions in `serving/mtp_test.go`; add an
httpserver metrics test.
Docs: `docs/serving.md` §9.1.1, `docs/testing.md` test list.
Verify: `go test ./serving/... ./internal/httpserver/...`, plus `-race`.
Commit: `serving: report MTP draft and acceptance counts`.

### Step 2 — P0: anchor cross-validation (F3)

Design decision (proposed): the session retains the expected next anchor;
`MTPDecodeCycle` validates the supplied anchor and fails explicitly on
mismatch. No silent resync.

Changes:
- `qwen4_session.go`: add `mtpExpectedAnchor` plus a validity flag; clear it
  in `reset`, `restore`, and `clearMTPPromptLocked`.
- `qwen4_mtp.go`:
  - after the final prompt chunk, set the expected anchor from
    `engine.Argmax(s.logits)` (MTP is greedy-only, so this matches the
    serving-side sample);
  - update it to `nextAnchor` after each committed cycle;
  - validate the incoming anchor in `MTPDecodeCycle` when the flag is set.
  - A restored MTP prefix snapshot carries no anchor (YQ4M version is not
    changed), so the first cycle after a restore skips validation.

Tests: tiny-fixture GPU test rejecting a wrong anchor with an explicit
error; correct-path and reset/restore behavior unchanged.
Docs: `docs/serving.md` `MTPDecodeCycle` contract.
Commit: `gpu/qwen4exp: validate MTP cycle anchor against session state`.

### Step 3 — P1: unify adaptive depth policy (F1)

Design decision (proposed): move the depth controller to session-level
state. `MTPDecodeCycle`'s `limit` becomes a ceiling; when
`opts.MTPAdaptiveDepth` is set, the session chooses the depth internally.
Serving needs no change, CLI and server converge, and
`YUUKA_QWEN4_MTP_ADAPTIVE` becomes effective on the server.

Changes:
- `qwen4_mtp.go`: promote the `newQwen4MTPDepth` instance from a
  `mtpDecodeRunLocked` local to a session field; share the controller and
  the `observeCycle` sampling logic (truncated-chain rule, cycle wall time)
  between `MTPDecodeCycle` and `mtpDecodeRunLocked`.
- Reset the controller at prompt boundaries, reset, and restore.
- Deferred sub-step (separate change, not this round by default): collapse
  the five `MTPDecodeCycle` return values into a `CycleResult` struct
  (touches serving, hipbackend, and tests).

Tests: extend `TestQwen4MTPDepthController`; add a cycle-path adaptive
tiny-fixture test; existing parity gates
(`TestQwen4MTPIncrementalCycleMatchesDecode`, etc.) must not regress.
Docs: `docs/serving.md` (MaxDraft is a ceiling under adaptive mode),
`docs/architecture.md` env table semantics, `docs/testing.md`.
Verify: hip-tagged tests plus `go test -race ./serving/...`.
Commit: `gpu/qwen4exp: share adaptive MTP depth across cycle and loop paths`.

### Step 4 — P1: prefix-cache host memory budget (F6, first half)

Changes:
- `memory/prefix.go`: add `PrefixConfig.MaxStateBytes`; track
  `len(state)+len(logits)` per entry; extend the simulate-then-commit phases
  of `InsertTagged` with the byte dimension (keeping rejection
  transactional); add `StateBytes`/`MaxStateBytes` to `CacheStats`. Zero
  means unlimited (backward compatible).
- `serving/types.go`, `serving/manager.go`: pass through
  `Options.PrefixStateBytes`.
- `cmd/yuuka-server`: add `--prefix-state-mb`.

Open decision: default value. Proposed: 0 (unlimited) for compatibility,
with the risk documented; alternatively a conservative default such as
2048 MiB.
Tests: byte-dimension rejection/eviction/transactionality in
`memory/prefix_test.go`; serving pass-through test.
Docs: `docs/serving.md` prefix-cache section and server flag table.
Commit: `memory: bound prefix cache by snapshot state bytes`.

### Step 5 — P1: single-source MTP byte accounting (F6, second half)

Changes: converge `MTPSessionBytes()` (codec-derived) and
`ensureMTPTargetCheckpointLocked` (stateParts-derived) onto one shared
computation; at minimum, add a test asserting the two agree so drift is
locked out.
Commit: `gpu/qwen4exp: single-source MTP session byte accounting`.

### Step 6 — P2: backend-declared prefix sharing policy (F4)

Changes:
- `serving/types.go`: add a capability query to `MTPBackend` (working name
  `MTPResumeMutatesLastBlock() bool`); describe the contract in
  backend-neutral terms.
- `serving/manager.go`: derive `copyLast` from that capability; remove the
  hardcoded position-1 rationale.
- `serving/hipbackend/backend_qwen4exp.go`: return true.
- Rewrite `MTPSequence` doc comments in neutral language ("resume may write
  into the last cached position").

Tests: fake-backend coverage for both capability values in
`serving/prefix_mtp_test.go`.
Docs: `docs/architecture.md` serving-contract section, `docs/serving.md`.
Commit: `serving: take MTP prefix sharing policy from the backend`.

### Step 7 — P2: plain→MTP prefix upgrade (F5, design first)

This step changes documentation only until a measured decision is made.
Record an open question in `docs/serving.md` with the options:

- **A**: when the model has an MTP block, plain prefill also builds draft
  KV so every entry is MTP-ready. Plain requests pay the draft-KV overhead;
  measure it before adopting.
- **B**: rebuild draft KV from plain blocks. Requires all target hidden
  rows, i.e. re-running the trunk; expected to be uneconomical. Record the
  rejection rationale.
- **C**: keep the status quo and document "MTP requests fully re-prefill
  after plain-only cached prefixes in mixed traffic" as an explicit
  limitation.

Decision gate: measure option A's prefill overhead vs hit benefit on
gfx1151. Default for this round: land C's documentation; keep A as a
follow-up experiment.

### Step 8 — P3: scheduler cost model (F7, measure first)

1. Benchmark mixed MTP/plain concurrency with the `bench/` harnesses:
   inter-step latency jitter and `CancelGrace` expiry frequency.
2. Write the conclusions into `docs/serving.md` limitations.
3. Only if the data supports it, open a separate scheduler design change
   for time-budgeted (rather than step-counted) decode quotas. Do not mix
   it into this round.

## 3. Summary and dependencies

| Step | Content | Risk | Depends on |
| --- | --- | --- | --- |
| 0 | Baseline + GPU availability | none | — |
| 1 | Draft/accept observability | low | 0 |
| 2 | Anchor validation | low | 0 |
| 3 | Unified adaptive depth | medium (GPU parity) | 1, 2 |
| 4 | Prefix-cache byte budget | medium | 0 |
| 5 | Single-source byte accounting | low | parallel with 4 |
| 6 | Sharing-policy inversion | low | after 3 |
| 7 | plain→MTP upgrade | design first | measurement |
| 8 | Scheduler cost model | measure first | 1 (metrics needed) |

Per-step close-out: `gofmt` → `go vet ./...` → `go build ./...` → relevant
`go test` (CPU-side with `-race`) → hip-tagged tests when available →
owning-document updates in the same change → one atomic English commit.

## 4. Open decisions

1. Scope: Steps 0–6 as code changes this round; Steps 7–8 land as
   documentation and measurement plans only. (Proposed default.)
2. `--prefix-state-mb` default: 0 (unlimited, compatibility first) vs a
   conservative bounded default.
3. `CycleResult` struct refactor in Step 3: include this round or defer.
   (Proposed: defer.)