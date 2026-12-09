# Phase 3 — native plan path: guards, opcode table, direct ABI entry points (S16-S18)

Status: **complete on 2026-12-09.** Split from
`yuuka-structure-optimization.md` (revision 4) on 2026-12-08. Landed in commits
`1c5ddc5` (S16), `6a10b1b` (S17), and `8cb8058` (S18).
Target tree: this repository at `7189871`.

Read the index file first for the execution protocol (section 3), the canonical
verification block (section 4) and the guardrails (section 6). This file is
self-contained for the steps it owns.

## 1. Character and prerequisites

| Item | Value |
| --- | --- |
| Steps | S16, S17, S18 |
| GPU | **Required** — every step here touches the plan interpreter and must be validated with `ctest` on the gfx1151 host. |
| Runtime behavior change | S16.2 changes rejection behavior for unknown opcodes (intended). S18 is ABI-affecting depending on the option chosen. |
| Rough effort | ~4-6 days |
| Prerequisites | None. This phase should land before Phase 4's `bridge.cpp` split. |
| Blocking questions | Q9 (S18) — see index section 8. |

Ordering inside the phase is strict: **S16 → S17 → S18**. S16 is two one-line
guards that should not wait for the table refactor, and S17 must land before
S18, P4 S24 and P4 S25 so those diffs do not collide on `bridge.cpp`.

## 2. Guardrails for this phase

- **Do not bump `YUUKA_HIP_ABI_VERSION` in S16 or S17.** S16's change is an enum
  constant (not a struct field) and S17 is internal to `bridge.cpp`. Only S18's
  delete option is an ABI break.
- **Do not split `yuuka_kernels.h`.** It is a coherent cross-family internal
  interface (117 launchers, 9 called only from other kernel TUs); splitting it
  per directory is churn. See index section 6.
- **Do not touch the `guard()` exception boundary** (`bridge.cpp:3403-3414`).
  It correctly wraps all 32 status-returning exports; the 10 without it are
  non-throwing accessors and destructors.
- **Do not weaken the header's rejection contract.** `yuuka_hip.h:630-631`
  promises a rejected operation is not appended; S16 makes the code match it.
- The plan interpreter's dispatch path is performance-relevant. Measure before
  and after S17 and record the result; if a function-pointer table costs
  measurable time, generate a `switch` from the table instead.

## 3. Evidence for this phase

| Fact | Evidence |
| --- | --- |
| **`yuuka_plan_add` accepts unknown opcodes with zero validation.** The range check (`bridge.cpp:5754`) admits any value in `[YUUKA_OP_GEMV, YUUKA_OP_MOE_REDUCE_HC_COMBINE_Q8]`, the validator switch ends in `default: break` (`:5972-5973`), and the op is then appended (`:5985`). This contradicts `yuuka_hip.h:630-631` and AGENTS.md 5.8. `execute_op` correctly rejects at `:4575` | file read |
| **Buffer-slot pre-check is off by four.** `yuuka_op` declares `buf[16]` (`yuuka_hip.h:447`) and documents slots 12/13 (`yuuka_hip.h:423`, `:657-658`), but both execute paths loop `i < 12` (`bridge.cpp:6034` in `yuuka_plan_execute_profiled`, `:6109` in `yuuka_plan_execute`) while slots 12/13 are dereferenced today (`:3833` `YUUKA_OP_RECURRENT_CHUNK`, `:3983` `YUUKA_OP_MOE_REDUCE_HC_COMBINE_Q8`). `op_ptr` (`:3418-3424`) tolerates a null `yuuka_buffer *`, so the practical impact today is the `buf[i]->ptr == nullptr` case | file read |
| Five parallel opcode tables must be edited together, with no compile-time or test-time enforcement: validator (`bridge.cpp:5762-5974`, 75 cases), `execute_op` (`:3713-4576`, 871 lines, 75 cases), `op_is_graph_capturable` (`:4582-4606`, 14 cases + `default: return true`), and the Go shadows `OpName` and `opRoles` (`backend/hip/opinfo.go`, 75 each) | grep counts |
| 75 `YUUKA_OP_*` enum assignments; `YUUKA_HIP_ABI_VERSION 31` | `yuuka_hip.h` |
| 14 of 42 exported functions (33%) are unreachable from Go: `yuuka_add_f32`, `yuuka_buffer_ptr`, `yuuka_cast_f32_to_f16`, `yuuka_dequant_f16`, `yuuka_gemm`, `yuuka_gemm_blas`, `yuuka_gemm_mmq`, `yuuka_gemm_mmq_packed`, `yuuka_gemm_wmma`, `yuuka_gemv`, `yuuka_gemv_batch`, `yuuka_lm_head`, `yuuka_lm_head_ws`, `yuuka_quantize_q8_1`. Thirteen are used only by `tests/hip` and `bench/hip`; `yuuka_buffer_ptr` is used by nothing | call-site counts |
| `yuuka_gemv` (`bridge.cpp:5152-5244`) inlines an 11-arm dtype switch **byte-identical** to `launch_gemv_dispatch` (`:3629-3669`); `bridge.cpp:5015-5620` is ~605 lines of parallel validation + dispatch | file read |
| `yuuka_gemm_mmq_packed` (`yuuka_hip.h:529-540`) is a production ABI entry whose only producer is a bench prototype (`bench/hip/q6k_prepack.hip:1` "Benchmark-only Q6_K prepack prototype"); consumers are `bench/hip/prefill_sweep.cpp:496,521,616,634` only. Its 20,480-byte tile layout is prose in the public header (`:533-539`) and re-derived in `mmq_gemm.hip:329`, `prefill_sweep.cpp:471,575` and `q6k_prepack.hip:53` | file read |
| `tests/hip/plan_validation_test.cpp` covers 32 of 75 opcodes (57 opcode references); the 43 uncovered include every MoE expert op, most HC ops, both PLE ops, QSA, paged KV, batch norms, casts, `GEMM_SWIGLU`, `GEMV_Q8_1`, `LM_HEAD_WS`, `ARGMAX` — against `docs/testing.md:118-121` | grep |

## 4. Steps

### S16 — Close the two latent plan-path guards (do this first)

- **Goal:** remove two defects that are latent today but grow with every new
  opcode and every new buffer slot.
- **Changes:**
  1. `bridge.cpp:6034` and `:6109` — loop to a named constant
     (`enum { kOpBufSlots = 16 }` declared next to `buf[kOpBufSlots]` in
     `yuuka_hip.h`) instead of the magic `12`, so slots 12/13 (dereferenced at
     `:3833` and `:3983`) are covered. No ABI impact: an enum constant, not a
     struct field.
  2. `bridge.cpp:5972-5973` — replace `default: break` with an explicit
     `YUUKA_ERR_UNSUPPORTED` rejection, **after auditing** that all 75 opcodes
     currently have a validator case (the sweep reports 75 cases, so the default
     arm should be unreachable today). This makes the header's own promise
     (`yuuka_hip.h:630-631`) true and satisfies AGENTS.md 5.8.
- **Acceptance:** a new native test asserts (a) an unknown opcode is rejected by
  `yuuka_plan_add` and never appended, and (b) a null buffer in slot 12 or 13 is
  caught before execution; `ctest` passes; `git diff` on `yuuka_hip.h` shows only
  the enum constant.
- **Risk:** low — but step 2 changes rejection behavior for any opcode that
  currently relies on the fallthrough, which is why the audit comes first.
  **Effort:** half a day. **GPU:** yes.
- **Commit subject:** `bridge: reject unknown plan ops and check every buffer slot`

### S17 — Collapse the opcode switches behind an op-descriptor table

- **Goal:** one registration point per opcode instead of five hand-maintained
  tables.
- **Why:** the validator, `execute_op`, `op_is_graph_capturable` and the two Go
  shadows must all be edited together with no enforcement, and the validator's
  `default: break` is the hole S16 closes.
- **Changes:**
  - Add an internal descriptor table in `bridge.cpp` keyed by opcode:
    ```cpp
    struct OpDesc {
        yuuka_status (*validate)(const yuuka_op &);
        yuuka_status (*dispatch)(const yuuka_op &, int32_t, uint32_t,
                                 yuuka_stream *, const int32_t *);
        bool (*capturable)(const yuuka_op &);   // nullptr => true
    };
    static const OpDesc kOpDesc[] = { /* one row per opcode */ };
    ```
  - `yuuka_plan_add` and `execute_op` index it and default to
    `YUUKA_ERR_UNSUPPORTED`.
  - Optionally an X-macro list in `yuuka_hip.h` that generates both the enum and
    the table, so the Go `OpName`/`opRoles` shadows become derivable rather than
    hand-maintained. If adopted, keep the generated header semantically identical
    and do **not** bump the ABI version.
- **Acceptance:** `ctest` passes; `tests/hip/plan_validation_test.cpp` passes
  unchanged; a new native test asserts every enum value has a descriptor entry,
  so a future opcode cannot be half-registered; the dispatch path is measured
  before and after and the result recorded.
- **Risk:** medium — this is the plan interpreter's dispatch path.
  **Effort:** 1-2 days. **GPU:** yes.
- **Commit subject:** `bridge: dispatch plan ops through one descriptor table`

### S18 — Collapse or fence the 14 unused direct ABI entry points (decision required)

- **Goal:** remove ~605 lines of duplicated validation + dispatch
  (`bridge.cpp:5015-5620`) that shadow the plan path.
- **Why:** 14 of 42 exports are unreachable from Go, 13 exist only for
  `tests/hip` and `bench/hip`, and `yuuka_buffer_ptr` is used by nothing.
  `yuuka_gemv` inlines a dtype switch byte-identical to `launch_gemv_dispatch`.
- **Options (decide one — Q9):**
  - **(a) Default, no ABI change:** reimplement each direct entry point as a thin
    wrapper that builds a `yuuka_op`, calls the same `validate_*` and
    `launch_*_dispatch` the plan path uses, and records the completion event.
    `yuuka_gemv` becomes ~15 lines.
  - **(b) Fence:** move the direct-call surface to a separate non-installed
    header or behind `YUUKA_HIP_DIRECT_API`. Tests and bench must then be built
    with it, which changes how they link against the shared library.
  - **(c) Delete:** an ABI break; only with an explicit version bump.
- **Also decide `yuuka_gemm_mmq_packed`:** either delete it (with
  `launch_gemm_mmq_packed_f32out` at `mmq_gemm.hip:1006` and `packed_q6k_shape`
  at `mmq_gemm.hip:769-774`) and let the bench keep its own copy, or mark it
  bench-only in the header and give the 20,480-byte tile layout one shared
  `constexpr` owner instead of four prose/magic copies.
- **Acceptance:** `ctest` passes; `bench/hip` and `tests/hip` still build and
  run; no duplicated dtype switch remains between the direct and plan paths; if
  option (c) is chosen, the ABI version is bumped and
  `docs/architecture.md`'s ABI changelog is updated.
- **Risk:** medium-high — the direct entry points are the native test and bench
  surface. **Effort:** 2-3 days. **GPU:** yes.
- **Commit subject:** `bridge: route the direct entry points through the plan validators`

## 5. Phase verification

```bash
# GPU host required for all three steps.
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build -j4 --output-on-failure
go build -tags hip ./...
go vet -tags hip ./...
go test -race -short -tags hip ./...

# S17 additionally requires a before/after dispatch measurement, recorded in
# the commit body. S18 additionally requires the bench targets to build:
cmake --build build -j"$(nproc)" --target yuuka_gemv_decode_sweep yuuka_prefill_sweep
```

## 6. Phase definition of done

- [x] S16, S17 and S18 each landed as its own commit, in that order.
- [x] `yuuka_plan_add` rejects an unknown opcode and never appends it; a native
      test proves it.
- [x] Both execute paths check all `kOpBufSlots` buffer slots; a native test
      proves a null slot 12/13 is caught.
- [x] Every opcode has one descriptor row; a native test fails if a new enum
      value lacks one.
- [x] No duplicated dtype switch remains between the direct entry points and the
      plan path; `yuuka_buffer_ptr` is either used or gone.
- [x] `yuuka_gemm_mmq_packed` is either deleted or explicitly marked bench-only
      with a single owner for its tile layout.
- [x] `YUUKA_HIP_ABI_VERSION` is unchanged unless option (c) was chosen, in which
      case the bump and the changelog entry are in the same commit.
- [x] S17's dispatch measurement (before/after) is recorded.
- [x] No test was deleted, weakened, or re-pinned; no kernel or route changed.
