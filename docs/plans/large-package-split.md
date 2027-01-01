# Large-package split plan

Status: working plan for reducing package size and maintenance cost in
`backend/hip`, the C++ bridge, and `engine/gpu/qwen4exp`. It does not change
runtime behavior, the C ABI, or any numerical result, and it does not claim
implementation status. The controlling contracts remain
[architecture.md](../architecture.md), [kernels.md](../kernels.md),
[serving.md](../serving.md), and [testing.md](../testing.md).

The plan is ordered so that each phase is independently mergeable and
revertible. Every phase updates the owning documents in the same change and
passes the full verification matrix before it is declared done.

Baseline: sizes and coupling facts below were audited at commit `1f6e5bd`.

## 1. audited inventory

| Package / file | Source lines | Structure | Split difficulty |
| --- | --- | --- | --- |
| `backend/hip` | ~10.1k (incl. ~3.5k generated) + ~11k test | Single cgo package. `dispatch.go`, `route_policy.go`, `quant_traits*.go` (~1.6k) are pure Go importing only `tensor`. `opinfo.go`/`opinfo_gen.go`/`op_spec.go` (~3.5k) are operator metadata; the generated files bind C enum constants through cgo. | Medium |
| `engine/gpu/qwen4exp` | ~8.7k + ~12k test | MTP (~2k) and prefill plan builders (~2.4k) are private methods on `*Qwen4Session` / `*Qwen4Model`, sharing lock discipline (`*Locked` methods) and private fields. | High |
| `engine/gpu/qwen35` | ~3.3k | Same shape, acceptable size. Out of scope. | — |
| `backend/hip/bridge/bridge.cpp` | 2252 | Clear internal seams: lifecycle API, plan validation/execution, graph capture, schema `static_assert` groups. | Low |
| `serving`, `engine` root | ~1.6k / ~0.9k | Not large packages once subpackages and tests are excluded. Out of scope. | — |

Two structural constraints drive the design:

1. Go methods cannot cross package boundaries. Forcing the `qwen4exp` MTP or
   prefill-plan method clusters into subpackages would require exporting
   session internals or redesigning interfaces around the existing lock
   discipline. The risk outweighs the benefit; this plan takes the
   file-reorganization path instead (phase 5).
2. `opinfo_gen.go` and `op_spec.go` contain cgo (C enum bindings), so the
   metadata layer cannot move as-is into a pure-Go subpackage. The generator
   must emit two outputs (phase 3).

## 2. Goals and non-goals

Goals:

- Split `backend/hip` into a cgo core plus pure-Go `route` and `opinfo`
  subpackages, separating code that changes with benchmark measurements from
  code that changes with the ABI. Target: ~10.1k → ~5k source lines in the
  cgo package.
- Split `bridge.cpp` along its existing internal seams without touching the
  exported ABI.
- Reduce file-level complexity in `engine/gpu/qwen4exp` without changing its
  package boundary or lock discipline.

Non-goals:

- Any C ABI change, opcode/route change, or behavioral change.
- Kernel performance work, new routes, or tolerance changes.
- Splitting `engine/gpu/qwen35`, `serving`, or the `engine` root package.
- Extracting a `qwen4exp/mtp` subpackage behind a narrow interface (deferred;
  see section 8).
- Splitting large kernel translation units such as `gemm/wmma_gemm.hip`
  (deferred; see section 8).

## 3. Confirmed decisions

| Topic | Decision |
| --- | --- |
| `qwen4exp` handling | Path A: file-level reorganization only; no package split. Move model-independent mechanisms to `engine/gpu/core` only when the audit confirms they are architecture-neutral. |
| Scope | Phases 0–5 below. Kernel-file splitting and the MTP subpackage extraction are explicitly out of this round. |
| API compatibility | `backend/hip` keeps type aliases and function forwards during migration; callers switch to the new packages directly, then the forwards are removed. No external API signature changes. |
| Generated code | `ops.def` and `quant_traits.def` remain the single sources. Generators emit into the new package paths; `--check` modes and the consistency scripts are updated in the same change. |
| ABI | Unchanged. No `abi-changelog.md` entry is required; the generator-contract change is documented in the owning architecture section instead. |

## 4. Cross-cutting invariants

Every phase must satisfy all of these:

- The C ABI, plan semantics, and numerical results are unchanged.
- No test is weakened, deleted, or re-pinned; tests move with the code they
  cover.
- cgo stays confined to `backend/hip` (the new subpackages are pure Go).
- Dependency direction is preserved: subpackages must not import
  `backend/hip`; `gguf`, `tokenizer`, `tensor`, and model packages still do
  not import HIP.
- Owning documents (`architecture.md` layer/layout sections, `AGENTS.md`
  section 7 layout, `docs/README.md` index) are updated in the same change.
- One logical change per commit; each phase commit is independently
  revertible.

Verification matrix (run per phase, report exactly what ran and what was
skipped with reasons):

```bash
gofmt -l $(find . -name '*.go' -not -path './vendor/*' -not -path './build/*')
go vet ./...
go build ./...
go test ./...
go test -race ./...
go build -tags hip ./...
go test -tags hip ./...        # requires libyuuka_hip.so; GPU tests skip explicitly without a device
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
python3 scripts/check_doc_consistency.py
python3 scripts/gen_opinfo.py --check
python3 scripts/gen_quant_traits.py --check
```

## 5. Phases

### Phase 0 — Baseline and coupling audit (prerequisite)

1. Record the passing state of the full verification matrix at the starting
   commit, including which GPU-dependent tests skip and why.
2. Produce the symbol-reference inventory for the extraction seams:
   `PrefillPath`, `MoEPrefillPath`, `MoEPrefillRoute`, `QSAVariant`,
   `GDNVariant`, `GemmF16Variant`, `QuantTraits`, `OpInfo`, and the
   `Select*`/`Op*` query functions — every use in `hip_plan_*.go`,
   `hip_device.go`, `engine/gpu/*`, `serving/*`, and tests.
3. From that inventory, fix the exact alias/forward list for phases 1–2 and
   the test-file migration list.

Exit: the inventory is checked into the phase-1 commit message or a working
note; no code moves yet.

### Phase 1 — Extract `backend/hip/route` (pure-Go policy layer)

Move `dispatch.go`, `route_policy.go`, `quant_traits.go`,
`quant_traits_gen.go` and their tests (`dispatch_test.go`,
`dispatch_tile_test.go`, `route_policy_test.go`, `router_tile_test.go`,
`quant_traits_test.go`, and any others fixed by the phase-0 inventory) into
`backend/hip/route`. These files import only `tensor` and standard library.

Steps:

1. Create the subpackage with a package doc stating ownership: measured
   route-selection policy and quantization traits, no device handles, no cgo.
2. Keep type aliases and function forwards in `backend/hip` so existing
   callers compile unchanged.
3. Update `scripts/gen_quant_traits.py` output path and any path references
   in `scripts/check_doc_consistency.py` and related checks.
4. Switch the direct callers (`engine/gpu/qwen35/plan_matmul.go`,
   `plan_prefill.go`, `engine/gpu/qwen4exp/plan_qwen4exp_prefill.go`,
   `qwen4_mtp_profile.go`, plus tests) to the new package, then remove the
   forwards in a follow-up commit.
5. Update `architecture.md` (layer table and package layout) and `AGENTS.md`
   section 7.

Commits: `backend/hip: extract route policy into backend/hip/route` (move +
aliases + generator + scripts + docs), then
`engine/gpu: consume backend/hip/route directly` (caller switch + forward
removal).

Risk: low. Mechanical move; the alias layer keeps the seam stable.

### Phase 2 — Extract `backend/hip/opinfo` (metadata layer, generator change)

Move the operator metadata tables and query functions (~3k lines) into
`backend/hip/opinfo`, keeping cgo bindings in `backend/hip`.

Steps:

1. Split `scripts/gen_opinfo.py` into two outputs:
   - a small cgo file in `backend/hip` binding the `yuuka_op_code` /
     `yuuka_route` C enum constants;
   - a pure-Go file in `backend/hip/opinfo` with the name, slot-access,
     flag-mask, role, and parameter-schema tables. Opcode numeric constants
     are emitted directly from `ops.def` (already the single source; the
     consistency script checks parity with the C header), so the subpackage
     needs no cgo.
2. Split `opinfo.go`: pure query functions (`OpName`, `OpRouteName`,
   `OpSlotAccess`, `OpSlotCount`, `OpFlagMask`, `OpParamSchemaFor`,
   `OpFieldIndex`, `OpInfo` methods) move; `opShadow.info` stays in
   `backend/hip` because it reads Plan-internal shadow state.
3. Split `op_spec.go`: pure-Go validation helpers move; cgo-dependent
   structural checks stay.
4. Keep `Plan.Ops() []OpInfo` and every exported signature unchanged via
   aliases during migration; remove forwards after callers switch.
5. Update `check_doc_consistency.py`, `check_field_attrs.py`,
   `check_slot_coverage.py`, and `check_validator_coverage.py` path
   references; update `architecture.md` generator-contract text.

Hard gates: `gen_opinfo.py --check`, all `check_*.py` scripts, and the full
test matrix pass. If the dual output introduces any constant double-source
that the checks cannot pin, revert this phase and fall back to moving only
the handwritten pure-Go parts.

Risk: medium — the only phase that changes a generator contract.

### Phase 3 — Split `bridge.cpp` (C++ internal, zero ABI change)

Split `backend/hip/bridge/bridge.cpp` (2252 lines) along its existing seams:

- `bridge_lifecycle.cpp`: exported device/buffer/stream/event/memory API.
- `bridge_plan.cpp`: buffer retention, plan validation, `execute_op`,
  direct submission, and `run_plan_ops`.
- `bridge_graph.cpp`: graph capturability queries and `graph_create_impl`.
- `bridge_schema_asserts.cpp`: the ABI layout and op-schema `static_assert`
  groups.

Steps:

1. Move code without editing logic; extend `bridge_internal.h` with the
   internal declarations the new files need.
2. Do not touch `yuuka_hip.h`, `yuuka_hip.map`, or any exported symbol.
3. Update the CMake source list; keep warnings clean.

Gate: `cmake --build` and `ctest` pass; HIP Go tests pass or skip explicitly.

Risk: low. Internal reorganization only.

### Phase 4 — Verification consolidation

After phases 1–3, re-run the full matrix on both tag sets, confirm
`backend/hip` source size is ~5k lines, and confirm no alias/forward
scaffolding remains. Record the before/after package sizes in the commit
body of the final cleanup change (structural counts, not performance
claims).

### Phase 5 — `engine/gpu/qwen4exp` file reorganization (path A)

No package split. Steps:

1. Split `qwen4_model.go` (988 lines) into weight-loading and
   capability-query files along the existing method groups.
2. Audit for genuinely model-independent mechanisms; move only confirmed
   cases into `engine/gpu/core` with its package doc updated. Anything
   ambiguous stays.
3. Pure file moves and minimal visibility adjustments; zero behavior change;
   tests are not modified.

Gate: full matrix; `qwen4exp` package boundary, exported API, and lock
discipline unchanged.

## 6. Expected outcome

- `backend/hip`: ~10.1k → ~5k source lines; measured policy tables, operator
  metadata, and cgo bindings separated by change frequency.
- `bridge.cpp`: 2252 lines → four focused translation units behind an
  unchanged ABI.
- `engine/gpu/qwen4exp`: unchanged boundary, improved file granularity.
- Generators and consistency scripts pin the new layout, so the split cannot
  silently drift.

## 7. Risk and rollback

| Phase | Main risk | Mitigation / rollback |
| --- | --- | --- |
| 1 | Missed caller in the alias inventory | Aliases keep compilation green; revert the single move commit. |
| 2 | Constant double-source between C enum and generated Go tables | `--check` + consistency scripts are hard gates; revert the phase and fall back to handwritten-only extraction. |
| 3 | Internal declaration drift across C++ files | ctest + HIP tests; revert the single commit. |
| 5 | Accidental behavior change during file moves | Tests untouched; any failure blocks the commit. |

## 8. Deferred items

- **`qwen4exp/mtp` subpackage (path B).** Requires a coupling audit and a
  narrow interface with explicit lock-semantics contracts (draft-state
  accessors plus plan submission). Revisit only if the MTP cluster grows
  further or a second architecture needs the same draft machinery.
- **Kernel translation-unit splits** (`gemm/wmma_gemm.hip` 3335 lines,
  `moe/moe.hip` 2823, `attention/qsa.hip` 2254). Feasible along route
  variants, but carries template-sharing, build-time, and bitwise-parity
  verification costs. Worst benefit/risk ratio in the current inventory;
  leave for a later round gated on parity tests.
- **`serving` / `engine` root packages.** Not large packages; no action.
## 9. Completion record

All phases were implemented on `structure/package-split` with one logical
commit per phase (route extraction, caller switch, opinfo extraction and
generator split, caller switch, bridge split, qwen4exp file reorganization).

Structural counts (source lines, excluding tests):

| Area | Baseline (`1f6e5bd`) | After split |
| --- | --- | --- |
| `backend/hip` cgo package | 10,087 | 7,402 (5,111 handwritten + 2,102 generated typed specs `op_spec_gen.go` + 189 generated C enum bindings `opinfo_cgo_gen.go`) |
| `backend/hip/route` | — | 1,651 (incl. 390 generated quant traits) |
| `backend/hip/opinfo` | — | 1,288 (incl. 1,002 generated metadata tables) |
| `backend/hip/bridge/bridge.cpp` | 2,252 | four units: `bridge_lifecycle.cpp` 418, `bridge_plan.cpp` 1,160, `bridge_graph.cpp` 370, `bridge_schema_asserts.cpp` 184; `bridge_internal.h` grew from 410 to 562 |
| `engine/gpu/qwen4exp/qwen4_model.go` | 988 | `qwen4_model.go` 466, `qwen4_weights.go` 367, `qwen4_capabilities.go` 180 |

The ~5k `backend/hip` target was not reached once the generated metadata was
split: the 2,102-line generated op-spec file implements the sealed `OpSpec`
interface and encodes `hip.BufferSlot` bindings, so it cannot move into the
pure-Go `opinfo` package under the dependency-direction invariant. The
handwritten cgo core is 5,111 lines; the remaining generated binding/spec
files stay with the cgo core. The `qwen4exp` audit found no additional
architecture-neutral mechanism to move into `engine/gpu/core`; the remaining
helpers depend on qwen4exp weights, options, or memory breakdowns.

Verification after the final change (gfx1151 host with a HIP device present):

- `gofmt -l` clean, `go vet ./...`, `go build ./...`, `go build -tags hip ./...`
- `go test ./...`, `go test -race ./...`, `go test -tags hip ./...` (no skips
  caused by missing GPU)
- `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release`, `cmake --build build`, and
  `ctest --test-dir build --output-on-failure` (37/37 passed)
- `python3 scripts/check_doc_consistency.py`,
  `python3 scripts/gen_opinfo.py --check`,
  `python3 scripts/gen_quant_traits.py --check`, and all `scripts/check_*.py`
  gates passed
