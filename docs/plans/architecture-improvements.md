# Architecture improvement plan

Status: working plan for structural improvements to the layer boundaries,
configuration surface, planner ownership, and Go/HIP package layout. It does
not change runtime behavior or claim implementation status. The controlling
contracts remain [architecture.md](../architecture.md),
[kernels.md](../kernels.md), [serving.md](../serving.md), and
[testing.md](../testing.md).

The plan is ordered so that each step is independently mergeable and
revertible, keeps numerical and planning behavior unchanged unless explicitly
stated, and updates the owning document with the code that changes the
contract.

## 1. Goals and non-goals

Goals:

- Remove the `model -> backend` dependency inversion for pure-Go scalar
  quantization helpers.
- Reduce `cmd/yuuka-server/main.go` to flag parsing and lifecycle assembly by
  moving the HTTP surface into an internal package.
- Consolidate the duplicated generation, stop, cancellation, and streaming
  logic into one shared component.
- Split production options from measurement/A-B tuning switches and retire
  measurement-only runtime environment variables.
- Make the planner the single owner of route and launch-parameter decisions:
  Go resolves concrete parameters and the HIP bridge executes them explicitly.
- Bring the execution plan ABI to 54 with explicit launch semantics and a
  declarative per-op field schema generated from `ops.def`.
- Split the monolithic `engine/gpu` package into shared core and per-
  architecture packages.

Non-goals:

- Kernel performance optimization, new fusion routes, or changes to numerical
  tolerances.
- Narrowing `serving.Backend.Allocator() *memory.Allocator` (deferred; see
  section 8).
- New model architectures, NPU execution, multi-model serving, or distributed
  inference.
- Device-side sampling or mixed-shape batching.

## 2. Confirmed decisions

| Topic | Decision |
| --- | --- |
| Measurement runtime env vars | Retire measurement/A-B/diagnostic `YUUKA_QWEN4_*` runtime variables. Production keeps only deployment or functional knobs that survive the classification in phase 4. Measurement route knobs move to explicit tuning options used by benchmarks and diagnostic harnesses, not read from process env at model open. |
| Planner ownership | Go resolves routes, tiles, splits, and ordering parameters and writes concrete values into opaque plan fields. C++ dispatch executes explicit parameters and no longer resolves measured tables at launch time. |
| ABI handling | Upgrade the ABI to 54 when `0 = auto policy table` semantics are replaced by explicit parameters. Update the header, architecture contract, changelog, generated files, and tests in the same change. |
| `engine/gpu` split | Split into `engine/gpu/core`, `engine/gpu/qwen35`, and `engine/gpu/qwen4exp`. |
| `serving.Backend.Allocator()` | Defer narrowing the concrete allocator return type. |

## 3. Cross-cutting rules

- Correctness before structure: every phase starts by preserving the current
  behavior with existing tests and adds characterization tests where the
  behavior is subtle.
- Keep plans, op fields, and numeric results identical when a phase is
  structural. A deliberate contract change (such as ABI 54) is called out and
  tested explicitly.
- Update the owning design document in the same change as any interface,
  ownership, configuration, or acceptance-contract change. Keep
  `docs/README.md` as the document index.
- All code comments, documentation, identifiers, error messages, and commit
  messages are in English. Commit messages are imperative and atomic.
- Run the canonical checks for each change: `gofmt`, `go build ./...`,
  `go vet ./...`, `go test ./...`, and `go test -race ./...`. When a change
  touches HIP code, also run the CMake build, `ctest --test-dir build
  --output-on-failure`, `go build -tags hip ./...`, and relevant
  `go test -tags hip ./...` targets. A GPU test that cannot run on the current
  host is reported as skipped with the reason; it does not count as passed.
- Preserve the static gates in `tests/kernelpolicy`, `tests/opbindings`, and
  `internal/config`, and extend them when a new boundary is established.

## 4. Phase 0: Baseline and coverage inventory

This phase is read-only and produces the reference for later phases.

- Record the current results of the canonical CPU commands and, when
  available, the CMake/HIP commands, including which tests were skipped and
  why.
- Record the current package dependency snapshots for `./model/...`,
  `./engine/gpu`, and `./serving`.
- Confirm the current status of `tests/kernelpolicy`,
  `tests/opbindings`, the `internal/config` documentation-whitelist test, and
  `scripts/check_doc_consistency.py`.
- List existing cancellation, stop, streaming, and MTP test coverage in
  `engine` and `serving`; identify gaps to fill before phase 3's refactor.

Exit criteria: a baseline and test-gap checklist exists in the working notes
or pull-request description. No generated binaries, logs, or benchmark
artifacts are committed.

## 5. Phase 1: Neutral scalar quantization and capability package

Purpose: remove the dependency from model loaders and the GPU backend on
`backend/cpu` for pure-Go scalar dtype helpers.

Current state: `model/qwen35/load.go` and `model/qwen4exp/load.go` import
`backend/cpu` for `cpu.Supported`, while `engine/gpu/qwen4_model.go` imports
it for load-time scalar dequantization/quantization. `tensor/matrix.go`
directs callers to `cpu.Supported` for capability checks. The model layer
should not depend on a concrete execution backend for dtype metadata or scalar
conversion.

Work items:

1. Create a pure-Go neutral package, recommended as `tensor/quant`, that owns
   scalar dequantization, row quantization helpers such as Q8 encoding, and
   dtype decode-capability queries currently in `backend/cpu/quant.go` and
   `backend/cpu/supported.go`. The package imports only `tensor` and the Go
   standard library.
2. Keep `backend/cpu` behavior unchanged by forwarding to or reusing the
   neutral helpers. CPU reference outputs must remain bit-identical.
3. Update call sites in `model/qwen35/load.go`, `model/qwen4exp/load.go`,
   `engine/gpu/qwen4_model.go`, and any `model/*/ref` code that uses the same
   helpers for consistency.
4. Extend `tests/kernelpolicy/policy_gate_test.go` with static gates:
   - production files under `model/qwen35` and `model/qwen4exp` must not
     import any `backend/*` package;
   - production files under `engine/gpu` must not import `backend/cpu`.
5. Update the tensor/quantization ownership note in
   `docs/architecture.md` and any references that say to query
   `cpu.Supported`.

Verification:

- `go test ./tensor/... ./backend/cpu/... ./model/... ./engine/cpu/...
  ./serving/cpu/...`
- `go test ./tests/kernelpolicy`
- Existing CPU/serving state consistency tests must pass unchanged.
- When available, compile and test the HIP-tagged packages that call the
  moved helpers.

Exit criteria: no `model/* -> backend/*` import remains; `engine/gpu` does
not import `backend/cpu`; CPU reference results are bit-identical; the new
import gates pass.

Risks: low. Keep the neutral package free of backend imports and avoid
renaming exported helper signatures more than necessary to limit mechanical
changes.

## 6. Phase 2: Split the server HTTP API out of `main`

Purpose: reduce `cmd/yuuka-server/main.go` (currently over 1000 lines) to
flag parsing, model/backend assembly, lifecycle, and process shutdown, while
moving the HTTP API into a testable internal package.

Work items:

1. Create `internal/httpserver` containing the server type, routes, request
   and response types, chat completion handlers, SSE writer integration,
   metrics/health/models responses, request validation, error classification,
   and logging fields.
2. Keep in `cmd/yuuka-server/main.go`: flag definitions and validation, GGUF
   and model loading, serving backend construction, pprof listener setup,
   signal handling, and concurrent HTTP/manager shutdown.
3. Move the HTTP-focused tests (`main_test.go`, `stream_test.go`,
   `admission_http_test.go`, `effective_config_test.go`, and related helpers
   as appropriate) into the new package. Keep a small process-level test for
   flag parsing and shutdown if it needs package `main`.
4. Preserve the public HTTP contract exactly: endpoints, status codes, JSON
   and SSE shapes, error codes, request limits, and timeouts.

Verification:

- `go test ./cmd/yuuka-server ./internal/httpserver`
- `go test -race ./cmd/yuuka-server ./internal/httpserver`
- Handler tests cover streaming, client cancellation, queue-full rejection,
  error mapping, and the effective-config summary.
- `go build ./...` and `go vet ./...`.

Exit criteria: HTTP behavior and test coverage are unchanged, `main.go`
contains no route handlers or API formatting logic, and the new package is
independently testable without starting the process.

Risks: low. Keep `internal/httpserver` free of direct model-loading or
`backend/hip` imports so it stays reusable by future front ends.

## 7. Phase 3: Unified generation, stop, cancellation, and streaming state

Purpose: remove the four duplicated implementations of sampling-loop stop,
callback, cancellation, stream-decoder, and finish-reason handling across
`engine.Generate`, `engine.generateSpeculative`, `engine.generateMTP`, and
`serving.generationTask`.

Work items:

1. Add characterization tests before refactoring:
   - stop token on the first and later tokens, including merged EOS and
     default stop tokens;
   - `MaxTokens` boundary and exactly-at-limit termination;
   - cancellation before prefill, during decode, and after tokens were
     produced, including the required partial result and `errors.Is`
     behavior;
   - `OnToken` returning `engine.ErrStop`, an ordinary error, and racing with
     context cancellation;
   - MTP verification blocks containing a stop token or cancellation;
   - serving stop strings split across token deltas, flush behavior, and sink
     errors while the stream queue is blocked.
2. Extract a shared component in `engine` (working name:
   `TokenEmitter` or `generationState`) that owns:
   - stop-set checks, token decoding, `stream.Decoder` feeding, delta
     emission, `OnToken` invocation, `ErrStop` handling, cancellation
     classification, `FinishReason`, and final flush;
   - a clear API for emitting one token or a batch of verified/draft tokens,
     returning whether generation reached a terminal state and any error.
3. Migrate paths one at a time, verifying after each commit or PR slice:
   1. plain `engine.Generate`;
   2. `engine.generateSpeculative`;
   3. `engine.generateMTP`;
   4. `serving.generationTask`, keeping serving-specific stop-string
      filtering, statistics, prefix capture, and stream-queue integration as
      wrappers around the shared component.
4. Keep existing behavior for streamed text, partial results, and timing
   statistics. Update the cancellation contract documentation only if the
   refactor intentionally fixes a documented inconsistency; otherwise the
   existing contract in `docs/architecture.md` remains the acceptance target.

Verification:

- `go test -race ./engine/... ./serving/...`
- All existing cancellation, stop, speculative, and MTP tests pass without
  weakening or deleting assertions.
- New table-driven tests cover every case listed in work item 1.
- A CPU CLIsmoke run with a fixture model exercises normal generation and a
  cancelled generation.

Exit criteria: stop/cancellation/finish classification has one implementation,
all engine and serving paths use it, and behavior matches the existing
documented contract.

Risks: medium due to subtle cancellation and callback precedence rules.
Mitigate by landing the characterization tests first and migrating one path
per commit.

## 8. Phase 4: Retire measurement options and runtime env vars

Purpose: separate stable production configuration from measurement/A-B route
overrides and diagnostic toggles. This follows the confirmed decision to
retire measurement runtime environment variables.

Current state: `Qwen4ExpOptions` in `engine/gpu/model.go` has about 45 fields,
many documented as measurement-only, A/B arms, or legacy comparison switches.
`internal/config` parses a runtime `YUUKA_QWEN4_*` whitelist at model open,
merges it into options, and maintains a separate harness-only catalog. Every
new route currently adds fields across options, env parsing, validation,
documentation whitelist tests, and plan fields.

Work items:

1. Inventory and classify:
   - every `Qwen4ExpOptions` field;
   - every runtime environment variable in `internal/config`;
   - every harness-only variable and its consumers.
   Classify each item as `production`, `tuning`, or `test-only`. Production
   knobs are those needed for deployment or functional behavior (for example
   KV format, graph mode, MTP enablement/budget-related settings, prefill
   exact/fast selection, packed HC down selection, and re-encode opt-in).
   A/B route arms, measured table overrides, and diagnostic printing are
   tuning or test-only.
2. Introduce grouped tuning structures in `engine/gpu` (for example
   `PrefillTuning`, `MoETuning`, `HCTuning`, `AttentionTuning`, and
   `MTPTuning`) and keep only production fields in `Qwen4ExpOptions`. Move
   validation into per-group `Validate` methods and update
   `Qwen4ExpOptions.Validate` to validate the combined configuration.
3. Move tuning knobs out of production model-open environment parsing.
   Benchmark and diagnostic harnesses pass tuning options explicitly (or read
   their existing harness-only variables through a test-only entry point).
   Retain only the surviving production env variables in
   `internal/config.ParseRuntimeEnv`; retire measurement/A-B/diagnostic
   runtime variables from the production whitelist and update the related
   scripts and tests that set them.
4. Extend environment metadata with the classification so tests can verify
   that every variable belongs to exactly one class and that the runtime
   whitelist matches the implementation. Update
   `TestEnvClassificationConsistencyAndDocsWhitelist` and regenerate or
   update the `docs/architecture.md` section 4.3 table.
5. Update references in `docs/kernels.md`, `docs/serving.md`,
   `engine/gpu/env_options_test.go`, option tests, and benchmark scripts.
6. Verify that default production options produce the same plan keys and op
   fields as before the change. If a default dispatch decision moved, keep its
   measured default value in production logic, not in a tuning default.

Verification:

- `go test ./internal/config`
- `go test -tags hip ./engine/gpu -run 'Test.*(Options|Env|Plan)'` when the
  native library is available.
- `python3 scripts/check_doc_consistency.py`
- Default-plan comparison or plan-key/op-field snapshot tests for `qwen4exp`
  prefill and decode.
- On gfx1151, run one prefill and one decode smoke comparison against the
  pre-change default to confirm numerical and performance expectations are
  unchanged.

Exit criteria: production options and runtime env vars contain no
measurement-only or A/B switches; tuning options remain available to
benchmarks; documentation whitelist and consistency tests pass; default plans
are unchanged.

Risks: medium from API churn across tests and harnesses. Split into smaller
PRs if needed: classification metadata, option grouping per subsystem, then
environment-variable retirement.

## 9. Phase 5: Planner ownership, ABI 54, and op field schemas

Purpose: make Go the single owner of route and launch-parameter decisions, as
required by `docs/architecture.md` section 6.1 (“every launch receives explicit
variant, tile, split-count, and order parameters”). Remove cross-language
measured policy tables and reduce duplicated validator bookkeeping.

Current state:

- `backend/hip/bridge/mmq_policy.cpp` resolves measured direct-shape,
  tile-J, and swizzle choices and is called from `bridge_gemm.cpp` dispatch.
- `backend/hip/bridge/bridge_attention.cpp` resolves
  `attention_prefill_measured_splits` during dispatch.
- Go-side `backend/hip/dispatch.go` and `backend/hip/route_policy.go` also
  contain measured selection logic.
- Go plan builders pre-validate shapes and dtypes with comments such as
  “mirrors the C ABI validation”, while C++ validators check the same
  constraints again.
- Plan records encode op parameters in positional `n[]`, `u[]`, and `f[]`
  slots that are understood only through hand-written Go builders, C++
  validators, and documentation.

Work items:

1. Record the confirmed ownership decision in `docs/architecture.md` section
   3.1 and section 6.1: Go planner resolves all measured route, tile, split,
   and order parameters and writes their concrete values; C++ dispatch is an
   explicit-parameter executor.
2. Move the C++ measured policy tables into a Go policy source (for example a
   single Go policy file or a generated table under `backend/hip`):
   - `mmq_measured_direct_shape`, `mmq_direct_q8_tile_j`, and
     `mmq_direct_swizzle` from `mmq_policy.cpp`;
   - `attention_prefill_measured_splits` from `bridge_attention.cpp`.
   Go plan builders resolve these values and write the concrete op
   fields/flags before `yuuka_plan_add`.
3. Upgrade the ABI to 54:
   - bump `YUUKA_HIP_ABI_VERSION` in `backend/hip/bridge/yuuka_hip.h`;
   - remove runtime measured-policy resolution for the migrated fields from
     C++ dispatch; require explicit values in `yuuka_plan_add` validation and
     reject values that no longer have meaning for that field;
   - regenerate Go op metadata (`backend/hip/opinfo_gen.go` and related files)
     and update static assertions;
   - update `docs/architecture.md` section 6.1, `docs/abi-changelog.md`, and
     `backend/hip/opinfo_gen.go`/policy tests.
4. Extend `backend/hip/bridge/ops.def` with a per-op field schema describing
   the meaning and type of each `n[]`, `u[]`, and `f[]` position (and keep
   route-specific fields documented where applicable). Extend
   `scripts/gen_opinfo.py` to generate:
   - Go schema/field-index metadata used by builders and tests;
   - C++ descriptor/static checks for the same schema;
   - the opcode parameter table used by documentation checks.
   Migrate op families in batches: GEMV/GEMM, attention/QSA, MoE, HC/PLE, and
   remaining ops.
5. Keep Go pre-checks for early, contextual errors, but derive dtype and
   shape capability sets from shared traits or generated schema metadata
   rather than new hand-written switches. C++ validators remain authoritative
   for pointer, offset, span, alignment, and writability checks.
6. Add parity tests that compare Go-built op fields with the previous policy
   outputs for representative shapes and routes.

Verification:

- `go test ./tests/opbindings ./tests/kernelpolicy`
- `go test ./backend/hip/...` and HIP-tagged plan tests when available.
- CMake build and `ctest --test-dir build --output-on-failure`, especially
  `tests/hip/plan_validation_test.cpp`.
- `python3 scripts/check_doc_consistency.py`.
- On gfx1151, run numerical and timing checks for the affected GEMM and
  attention-prefill shapes to confirm the explicit parameters reproduce the
  previous measured dispatch.

Exit criteria: measured route tables exist in one language/source; C++ no
longer consults policy tables during dispatch; ABI 54 is documented and
validated; `ops.def` is the single source for op parameter schema and the
parity/doc tests pass.

Risks: medium-high because the change crosses Go builders, C++ validators,
dispatch, generated metadata, and ABI documentation. Mitigate by migrating
policy tables first with explicit compatibility tests, bumping ABI only in
the commit that removes the old semantics, and verifying per op family on
gfx1151 before declaring completion.

## 10. Phase 6: Split `engine/gpu` into core and architecture packages

Purpose: separate shared execution scaffolding from the two model
implementations and remove the cross-architecture namespace in package `gpu`.

Target layout:

```text
engine/gpu/core/       # shared device/model context, plan cache, session error/graph/snapshot scaffolding
engine/gpu/qwen35/     # Model, Session, Runtime, plan builders, Qwen35Options
engine/gpu/qwen4exp/   # Qwen4Model, Qwen4Session, Runtime, MTP, plan builders, Qwen4ExpOptions
```

All three packages keep the `//go:build hip && linux` constraint. Dependency
direction is architecture package -> `core` -> `backend/hip`; architecture
packages must not import each other, `serving`, or `internal/modelload`.

Work items:

1. Preconditions: phase 4 has moved tuning options and phase 5 has settled
   planner/policy ownership, so the move does not conflict with active
   option/policy work.
2. Create `engine/gpu/core` with genuinely shared helpers: device/stream/
   buffer helpers, sticky session failure handling, shared graph capture
   state, plan-cache helpers, and snapshot/release scaffolding. Do not force
   qwen4-specific MTP state or architecture-specific plan logic into `core`.
3. Move the qwen35 files and tests into `engine/gpu/qwen35`; update imports in
   `serving/hipbackend/backend_qwen35.go`, `internal/modelload`, Go
   benchmarks, and tests. Compile both CPU and HIP builds after each
   mechanical batch.
4. Move the qwen4exp files and tests (including `qwen4_mtp*.go`) into
   `engine/gpu/qwen4exp`; update `serving/hipbackend/backend_qwen4exp.go`,
   `internal/modelload`, and tests.
5. Remove the old top-level model files from `engine/gpu`. If a temporary
   forwarding facade is needed to stage the move, keep it minimal and delete
   it in the same phase; do not make aliases a permanent API layer.
6. Extend `tests/kernelpolicy` to check the new package paths: model packages
   still do not import backends, architecture packages do not import each
   other or serving, and `engine/gpu` production code still does not parse
   GGUF.
7. Update `docs/architecture.md` and related documents that name concrete
   `engine/gpu` package paths.

Verification:

- `go build ./...`, `go vet ./...`, `go test ./...`, `go test -race ./...`
- When available: CMake build, `ctest --test-dir build --output-on-failure`,
  `go build -tags hip ./...`, `go test -tags hip ./...`.
- CPU CLI smoke: `yuuka inspect` and `yuuka run` on the tiny fixture or a test
  model.
- On gfx1151: one short prefill and decode smoke run; compare plan op fields
  or hashes before/after to confirm behavior is unchanged. No performance
  claim is required because no kernel or plan logic changes.

Exit criteria: `engine/gpu/core`, `engine/gpu/qwen35`, and
`engine/gpu/qwen4exp` compile and pass their tests; architecture packages are
mutually independent; import gates cover the new layout; `go list -deps`
confirms the intended dependency graph.

Risks: high mechanical churn but low semantic risk. Do the move in reviewable
commits (core extraction, qwen35 move, qwen4exp move, cleanup/gates) and avoid
mixing behavior changes into the same commits.

## 11. Milestones and PR sequence

| Milestone | Phases | Suggested PRs | Exit gate |
| --- | --- | --- | --- |
| M1 | Phase 1 and phase 2 | Separate PRs for neutral quantization helpers/gates and server split | Dependency gates pass; CPU reference bit-identical; server tests and race tests pass. |
| M2 | Phase 3 | Test-first PR plus incremental emitter migration commits | All existing cancellation/stop tests pass unchanged; new characterization tests pass under `-race`. |
| M3 | Phase 4 | Classification metadata PR, option grouping PRs, environment retirement PR | Production options/env contain no measurement switches; docs whitelist and consistency tests pass; default plan unchanged. |
| M4 | Phase 5 | Policy migration PR, ABI 54 PR, op schema generation batches | Single policy source; ABI 54 headers/docs/changelog/tests aligned; C++ and Go plan validation pass; gfx1151 check recorded. |
| M5 | Phase 6 | Core extraction, qwen35 move, qwen4exp move, gate cleanup | Three packages compile/test; import graph verified; HIP/ctest verification recorded or explicitly skipped with reason. |

## 12. Risks and rollback

- Every phase lands as independent commits that preserve behavior. Reverting
  one phase must not require reverting later phases, except phase 5's ABI
  change, which is isolated in its own commit and mirrored in documentation
  and generated files.
- Structural moves preserve existing tests; do not weaken, delete, or re-pin
  tests to accommodate a refactor.
- No kernel or launch-decision changes are combined with the pure package
  moves in phase 6.
- When the current host lacks ROCm or gfx1151, HIP/CMake checks are reported
  as skipped with the exact reason. Phase completion claims that depend on
  gfx1151 numerical or performance verification require running those checks
  on the reference hardware.

## 13. Deferred items

- Narrowing `serving.Backend.Allocator() *memory.Allocator` to a smaller
  interface: deferred until a concrete multi-backend or memory-management
  requirement justifies the contract and `PrefixCache` coupling changes.
- Kernel performance work and route selection policy changes beyond moving
  the ownership of existing measured tables: owned by
  [kernels.md](../kernels.md) and the prefill performance plan.
- Mixed prefill/decode batching, device sampling, multi-model serving, and
  NPU execution remain out of scope for this plan.
