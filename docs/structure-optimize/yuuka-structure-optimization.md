# yuuka structural optimization — index and shared reference

Status: **Phases 1-5 complete; phase 6 S28 and S29 landed, S30 deferred by
decision. S29's remaining variant families are recorded for a follow-up
slice.** Revision 4,
split from the single-file revision 3 plan on 2026-12-08. Phase 1 landed on
2026-12-08 in commits `7d5585f`..`4976261`; phase 2 landed on 2026-12-08 in
commits `a485c6d`..`3d15db7`; phase 3 landed on 2026-12-09 in commits
`1c5ddc5`..`8cb8058`; phase 4 S19-S21 landed on 2026-12-09 and their outcome notes correct
three measured claims (the IQ tables are 16,384 bytes per TU and stay per-TU
without `-fgpu-rdc`; `float_to_half` had three variants, not two); phase 4 S25,
S26, S27 landed on 2026-12-09 (S27 item 3 documents the launcher convention and
declines the return-type normalization, see the phase file); phase 5 S22 landed
on 2026-12-09 in `fdbb513`; phase 5 S23 landed on 2026-12-09 in `dbcb800`; phase 6 S29 landed on
2026-12-09 and bumps the ABI to 33.
Scope: repository structure only — layering, abstraction boundaries, file and
document organization, build and CI gates, and cross-language duplication.
Target tree: this repository at `7189871`.

This file is the entry point and the shared reference. The work is split into
six phase files; each is independently executable and independently verifiable,
and each carries its own steps, evidence, acceptance criteria and definition of
done. Nothing in a phase file needs to be read from another phase file, except
the guardrails in section 6 below.

**Non-goals (explicit):** no kernel or dispatch change, no performance work, no
default-route change, no tolerance change, no test weakening. Most steps must be
verifiable as "same behavior, better structure". The steps that are
deliberately behavior-adjacent or ABI-affecting are marked in their phase file
and need an explicit decision before they start. If a step cannot be completed
without changing behavior beyond its stated scope, stop and re-plan that step.

## 1. Phase index

| Phase | File | Steps | Character | GPU | Rough effort | Prerequisites |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `yuuka-structure-p1-docs-ci-deadcode.md` | S1-S7 | Documentation, CI, dead code, leaf extraction, test placement, report split | Not required to implement; needed to *run* the HIP tests for S4/S5 | ~3 days | none |
| 2 | `yuuka-structure-p2-go-contracts.md` | S8-S15 | Go restructuring with contract-level effects | Needed to verify S8, S10, S11, S14 | ~7-10 days | P1 S3 (delete the `backend` package before anything can import it) |
| 3 | `yuuka-structure-p3-native-plan-path.md` | S16-S18 | Plan-path guards, opcode descriptor table, direct ABI entry points | Required | ~4-6 days | none |
| 4 | `yuuka-structure-p4-native-hygiene.md` | S19-S21, S24-S27 | Header hygiene, warnings, host reference, prefill split, file splits, CMake, small fixes | Required | ~6-9 days | P3 (S17/S18 before S25's `bridge.cpp` split); S21 before S24 |
| 5 | `yuuka-structure-p5-kernel-policy.md` | S22-S23 | Kernel ownership table and moves; measured-shape policy relocation | Required | ~3 days | P4 S25 preferred; do not overlap with P2 S14 |
| 6 | `yuuka-structure-p6-gates-optional.md` | S28-S30 | Gate single-sourcing, route enums (ABI), `engine/gpu` sub-packages | Required | ~1 week+ | P1 S2 for S28; P2 S8 for S30 |

All 30 steps of revision 3 are preserved, one per phase, in the distribution
above (7 + 8 + 3 + 7 + 2 + 3 = 30).

## 2. Dependency graph

```text
P1 (S1-S7) ──────────────────────────────┬──────────────┐
   S3 must precede anything importing    │              │
   the deleted backend package           │              │
                                         ▼              ▼
P2 (S8-S15) ── S8 ──────────────────► P6 S30      P6 S28 ◄── P1 S2
   S10 before S11 (state lifecycle)
   S13 before S12 (if structural option)
   S14 = dispatch semantics ──┐
                              │ do not land in the same window
P3 (S16-S18) ── S17 ──┬──► P4 S24 (table-driven rejection coverage)
   S16 first          ├──► P4 S25 (bridge.cpp split)
   (one-liners)       └──► P4 S18 is in P3 itself
                      │
P4 (S19-S21,S24-S27) ─┴──► S21 before S24 (shared fixture)
                              │
P5 (S22-S23) ─────────────────┘  S22 doc commit before its move commit;
                                 S23 last (dispatch semantics)
```

Rules that cut across phases:

- Never interleave two steps that touch the same file family: S8 and S30
  (`engine/gpu`), S17/S18/S24/S25 (`bridge.cpp` and the opcode tables), S14 and
  S23 (dispatch selection).
- Land the cheap guard before the big refactor: S16 before S17; S2 before S28.
- Land documentation before the code motion it justifies: S22's ownership table
  before its moves; S1's index links before S7's report split touches anchors.

## 3. Execution protocol

1. One step = one atomic commit (AGENTS.md section 14). Never mix a
   restructuring with a behavior change; behavior-adjacent and ABI-affecting
   steps must be their own commit with their own test.
2. All commit subjects and bodies are English, imperative, and reference the
   affected document or area (AGENTS.md sections 13 and 14). Suggested subjects
   are given per step.
3. Run the verification block for the affected tier before committing, and
   record exactly what ran in the commit body or handoff (AGENTS.md 11.1).
4. Never delete, weaken, or re-pin a test to make a step pass (AGENTS.md 11.1,
   16). If a step breaks a test, the step is wrong.
5. Steps needing the gfx1151 host are marked `GPU`. Everything else must be
   completable and verifiable on a plain Linux host.
6. Numbers attributed to a read-only sweep were not all re-verified by hand.
   Each step's acceptance block says what to re-check first.
7. Do not start a step whose blocking question (section 8) is unanswered.

## 4. Canonical verification

```bash
# Go / CPU tier (no GPU, no ROCm)
gofmt -l $(git ls-files '*.go')          # must print nothing
go vet ./...
go build ./...
go test -race ./...

# HIP-tagged Go tier (type check only; no linking of libyuuka_hip.so)
go vet -tags hip ./...

# Native + HIP tier (GPU: gfx1151 host with ROCm, rocBLAS, rocWMMA)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build -j4 --output-on-failure
go build -tags hip ./...
go test -race -short -tags hip ./...
```

## 5. Verified baseline

### 5.1 Hand-verified in this session

| Fact | Evidence |
| --- | --- |
| No import cycles; `backend/hip` imports only `tensor`; `scheduler` imports no internal package | `go list -tags hip ./...`, `go list -f '{{join .Imports "\n"}}'` |
| cgo is confined to `backend/hip` | `grep -rl 'import "C"'` → `backend/hip/hip.go`, `backend/hip/opinfo.go` |
| Zero third-party Go dependencies; zero `TODO`/`FIXME`/`XXX`/`HACK` in Go and HIP sources | `go.mod`; repo-wide grep |
| `tests/fixture` is shared by 20 test files; build outputs are not tracked | `grep -rl "tests/fixture"`; `.gitignore` + `git ls-files` |
| `backend/backend.go` (108 lines) has **zero importers**, added in the first scaffold commit `cf4d74c` (2026-11-11) | `grep -rn 'yuuka-ai/yuuka/backend"'`, `git log --follow` |
| `docs/architecture.md:91-168` still documents `Backend`/`Executable`/`ExecutionPlan`/`Op` as the intended seams | file read |
| 25,827 of 48,043 Go lines (54%) are behind `//go:build hip`; `ci.yml` never compiles or vets them | line counts; `.github/workflows/ci.yml` |
| `go vet -tags hip ./...` exits 0 on this host | run 2026-12-08 |
| `hip.yml` runs `go test -tags hip -count=1` on 4 packages without `-race`; `docs/testing.md:538-549` documents a stronger gate | file read |
| The gate is defined in three places: `docs/testing.md`, the two workflows, `scripts/check_clean_build.sh` | file read |
| `engine/gpu.Options` has 38 fields; ~28 are A/B or measurement-only; 4-11 non-test touch points each (~100 total) | `engine/gpu/model.go:108-291` + per-field grep |
| 75 `YUUKA_OP_*` enum assignments; `YUUKA_HIP_ABI_VERSION 31` | `backend/hip/bridge/yuuka_hip.h` |
| `bridge.cpp` has 178 `case YUUKA_OP_` arms across 8 `switch (op.code)` statements (lines 1694, 1747, 1772, 2086, 3681, 3713, 4582, 5762) | grep |
| Largest files: `bridge.cpp` 6,133; `hip.go` 3,695 (198 funcs, 184 methods, 5 exported funcs, 766 `C.*` sites); `plan_qwen4exp_prefill.go` 1,539; `plan.go` 1,275; `model.go` 945 | `wc -l`, `grep -c '^func'` |
| IQ codebooks exist twice (`tensor/iq_tables.go`, `kernels/hip/iq_decode.cuh`) with no generator; the cross-language pin is 3 blocks × first 8 values + block sum | `tests/hip/iq_moe_test.cpp:485-537` |
| The same three hex fixtures are copy-pasted into three test files | `tensor/quant_test.go:251-265`, `tests/hip/iq_moe_test.cpp:496-511`, `tests/hip/iq_moe_mmq_test.cpp:125-135` |
| `docs/prefill-optimization/` (40 files, 6,853 lines) and `docs/qwen3.8flash/` (22 files, 7,861 lines) are ~68% of all docs and are linked from no top-level index | `find docs`, grep in the three index files |
| `docs/benchmarks/qwen3.8_flash_next_iq3_s.md` is 2,433 lines, mixing the release record with a chronological trial log | heading inventory |
| `AGENTS.md` section 7 layout omits `engine/gpu`, `model/qwen4exp`, `backend/hip/bridge`, `tests/hip`, `tests/fixture`, `bench/hip`, `cmd/roofline-probe` | layout block vs `find -maxdepth 2 -type d` |

### 5.2 Reported by the Go-side sweep (re-verify before acting)

| Fact | Evidence to re-check |
| --- | --- |
| `engine/gpu` is 16 non-test files / 8,510 lines; test lines (8,738) exceed production lines | `wc -l engine/gpu/*.go` |
| The qwen35 path reads 19 of 38 `Options` fields and **silently ignores 21**; the qwen4exp path ignores 5; `Open()` (`model.go:353`) reads 15 and rejects exactly one (`PackedHCDown`, `model.go:354-356`) | field-usage audit |
| `newRuntime` (`engine/gpu/runtime.go:67-84`) hand-copies 16 fields, so `gpu.NewWithOptions(r, m, cap, Options{DisableMoETiles: true})` is a **silent no-op**; `Qwen4Runtime` passes `opts` through whole (`qwen4_runtime.go:81`) | file read |
| `*hip.Device` does not satisfy `backend.Backend`; the real seams are `engine.Runtime` (`engine/engine.go:57-76`) and `serving.Backend`/`serving.Sequence` (`serving/types.go:16-45`) | file read |
| The CPU reference **runtime** is two unexported types in the generation-loop package (`cpuRuntime`, `qwen4CPURuntime`, `engine/engine.go:78-137`), while `backend/cpu` holds only stateless operators (776 lines) — the inverse of AGENTS.md section 7 | file read |
| `backend/hip/hip.go`: `*Plan` has **158 methods** across 10 families; HC uses `addWithBuffers` (12) and `addHC`/`addHCOptional` (10), MoE (43 methods) uses them **zero** times; hand-filled `op.buf[` 296, `op.n[` 230, `op.off[` 93, `op.u[` 74 | grep counts, `hip.go:3491-3521` |
| 15 exported `Plan.Add*` methods are never called from any Go code; `YUUKA_OP_DEQUANT_F16` has **no Go binding** | call-site counts, symbol diff |
| `model/*` converts weight structs with struct-conversion syntax (`cpu.GDNWeights(*rec)` at `model/qwen35/forward.go:234`), requiring identical field order; `qwen4exp.Recurrent` has `Alpha`/`Beta` swapped, so `model/qwen4exp/forward.go:142-145` builds field-by-field | `model/qwen35/load.go:23-33`, `model/qwen4exp/load.go:29-32`, `backend/cpu/gdn.go:372-379` |
| Two **independent YQ4S snapshot encoders** for one wire format (`model/qwen4exp/state.go:225-254` append-based, `engine/gpu/qwen4_session.go:714-747` offset-based), two decoders, duplicated magic/version | file read |
| Other duplication: `argmax` ×3 byte-identical; UTF-8 decoder ×2 (0.91); stop-set ×3; `allRatios`/`qwen4Ratios` ×2; LCM alignment ×2; `rope.scaling.type` accept-list ×2 and **already diverged**; uniform expert width ×2; row view ×2; `cpuGDN`/`cpuMoE` ×2; draft cap `16` ×3 | grep pairs |
| `serving` has four backend adapters at 0.85-0.89 similarity; `gpuSequence` and `qwen4GPUSequence` are byte-identical modulo the field type | normalized diff |
| qwen35 cleanup swallows every error (`_ =` + `return nil`, no `stepMu`, no `active` counter) while qwen4exp takes `stepMu`, `errors.Join`, and rejects close with open sessions — AGENTS.md 9.2 | `model.go:922-945`, `session.go:626-668` vs `qwen4_model.go:735-776`, `qwen4_session.go:655-691` |
| Profiling harnesses are `Test*` in the unit-test package (2,580 of 8,738 test lines); `TestMain` lives in `qwen4_real_test.go:121`; the tiny-fixture preamble is inlined 3× in `engine/gpu/fixture_test.go` | `wc -l`, file read |
| The `engine/gpu` package doc (`runtime.go:3-7`) describes only Qwen3.5 although ~7,800 of 8,510 lines are qwen4exp | file read |
| `model/qwen35/kv_format.go:24-30` discards the underlying parse error; `engine/gpu/model.go:717-775` spells the same anonymous struct 9× while `qwen4_model.go:74-77` already has `qwen4BufferSpec` | file read |
| `backend/hip/dispatch.go` hardcodes model-shape policy (`PrefillAttentionMMA` `:581-605` "the shape qwen35moe uses"; `SelectDecodeGemvExactPath` `:531-544`) | file read |
| `backend/cpu` exports `L2NormHead` and `Softplus` with zero external callers; `model/qwen35` still uses the pre-`tensorLoader` style while `model/qwen4exp` has `readMetadata[T]` and a sticky-error loader (mechanism unifiable, policy deliberately different) | file read |

### 5.3 Reported by the native-side sweep (re-verify before acting)

| Fact | Evidence to re-check |
| --- | --- |
| **`yuuka_plan_add` accepts unknown opcodes with zero validation.** The range check (`bridge.cpp:5754`) admits any value in `[GEMV, MOE_REDUCE_HC_COMBINE_Q8]`, the validator switch ends in `default: break` (`:5972-5973`), and the op is then appended (`:5985`). This contradicts the header's own promise (`yuuka_hip.h:630-631`) and AGENTS.md 5.8. `execute_op` correctly rejects at `:4575` | file read |
| **Buffer-slot pre-check is off by four.** `yuuka_op` declares `buf[16]` (`yuuka_hip.h:447`) and documents slots 12/13, but both execute paths loop `i < 12` (`bridge.cpp:6034`, `:6109`) while slots 12/13 are dereferenced today (`:3833` `RECURRENT_CHUNK`, `:3983` `MOE_REDUCE_HC_COMBINE_Q8`) | file read |
| Five parallel opcode tables must be edited together: validator (`:5762-5974`, 75 cases), `execute_op` (`:3713-4576`, 871 lines, 75 cases), `op_is_graph_capturable` (`:4582-4606`, 14 cases + `default: return true`), and the Go shadows `OpName`/`opRoles` (`backend/hip/opinfo.go`, 75 each) | grep counts |
| 14 of 42 exported functions (33%) are unreachable from Go; 13 are used only by `tests/hip` and `bench/hip`, `yuuka_buffer_ptr` by nothing. `yuuka_gemv` (`:5152-5244`) inlines an 11-arm dtype switch **byte-identical** to `launch_gemv_dispatch` (`:3629-3669`); `bridge.cpp:5015-5620` is ~605 lines of parallel validation + dispatch | call-site counts |
| `yuuka_gemm_mmq_packed` is a production ABI entry whose only producer is a bench prototype (`bench/hip/q6k_prepack.hip:1` "Benchmark-only"); its 20,480-byte tile layout is prose in the public header (`yuuka_hip.h:533-539`) and re-derived in four places | file read |
| Model-specific shape constants live in kernel TUs: `mmq_gemm.hip:47,744-750,769-774,778-829,831-834`; `hc.hip:11,753`; `wmma_gemm.hip:772-773`; `gemm_bf16_wmma.hip:325,328`. `measured_direct_shape` is exported as `mmq_direct_serves` and consumed by `bridge.cpp:717`. `launch_hc_norm_packed_input` (`yuuka_kernels.h:291-294`) takes **no shape arguments** | file read |
| `kernels/hip/iq_decode.cuh:10` opens an anonymous namespace and never closes it, so four TUs each get their own copy of ~13 KB of `__constant__` tables | file read |
| The `kernels/hip/` family split is not a dependency boundary and is documented nowhere: HC kernels in `gemm/wmma_gemm.hip:777,1401`; a MoE kernel in `ops/hc.hip:469`; Q8_1 quantization in `gemm/mmq_gemm.hip:382`; 21 mixed kernels in `prefill/prefill.hip`. `docs/kernels.md` names **zero** files under `kernels/hip/` | file read, grep |
| 24 of 25 test targets compile with no warning flags; only five targets get `-Wall -Wextra -Werror` (`CMakeLists.txt:79,133,148,163,312`) — AGENTS.md 10.4 | generated `flags.make` |
| `tests/hip` has 608 lines of exact-duplicate helpers across 21 groups; only 6 of 25 test files use `tests/hip/operator_fixture.h`. Two **semantically different** `half_to_float` oracles exist: an 11-line variant mapping NaN → ±Inf (5 files) and a 26-line variant preserving NaN (4 files) | normalized-body hashing |
| `tests/hip/prefill_test.cpp` is 3,408 lines with one anonymous namespace spanning `:11-3074`; four suites behind a `--suite` string compare (`:3077-3092`) registered as four CTest entries on one binary | file read |
| `tests/hip/plan_validation_test.cpp` covers **32 of 75** opcodes, against `docs/testing.md:118-121` | grep |
| `tests/hip` and `bench/hip` share reference code verbatim; `bench/hip` duplicates internally, including a `__global__` `cast_f32_to_bf16_vec4_proto` that is a **third** F32→BF16 cast alongside `prefill/prefill.hip:697` and `common.cuh:52` | normalized-body hashing |
| Device headers include the public C ABI header (`common.cuh:7`, `quant.cuh:5`, `kv.cuh:4` redundantly, `embedding/embedding.hip:3`), so every ABI edit recompiles all kernel TUs and the host-only layout algorithm at `yuuka_hip.h:280-325` is compiled into device TUs | file read |
| `yuuka_plan_execute_profiled` (`:6003-6070`) duplicates the execute loop and **drops** the trailing `hipGetLastError()` the non-profiled path has at `:6119`; five destructors assign `g_last_error` directly, bypassing `guard()` (`:4711,4761,4763,4769,4775`) | file read |
| `bench/hip` prototypes do **not** diverge from production kernels (same sources; directory-scoped `set_source_files_properties`, verified in generated `flags.make`), but they build by default and recompile production sources twice more; `YUUKA_BENCH_IQ4_LDS_CONTROL` (`CMakeLists.txt:11`, applied `:149-150`) changes how production `moe_mmq.hip:850` compiles | `CMakeLists.txt`, `flags.make` |
| All five arch/feature gates use `STREQUAL "gfx1151"` (`CMakeLists.txt:31,134,149,170,215,289,300`) and fail silently together; `hip.yml` does not pass `-DCMAKE_HIP_ARCHITECTURES` | file read |
| CMake: 26 test blocks repeat an identical 4-line pattern (~100 lines); `install()` installs the `.so` but not `yuuka_hip.h`; `bridge.cpp` is compiled with `LANGUAGE HIP` (`CMakeLists.txt:30`) with no explanation | file read |
| `yuuka_kernels.h` return types are inconsistent (~90 `void`, plus `int`, `bool`, `hipError_t`); `mmq_tile.cuh:58` `pack4` is byte-identical to `quant.cuh:353` `pack4_i8`; the Q6_K slice ladder appears 5× | grep |

## 6. Verified non-problems — do not refactor these

These guardrails apply to every phase. Similarity is normalized (identifiers →
`ID`, numbers → `N`, comments stripped).

| Area | Verdict |
| --- | --- |
| `engine/gpu/plan.go` ↔ `plan_qwen4exp*.go` (0.08 / 0.14) | **Intrinsic.** Dense GQA + gated delta-net versus hyper-connections + PLE + 8:1 sparse QSA + MTP. Unifying is a rewrite. |
| `engine/speculative.go` ↔ `engine/gpu/qwen4_mtp.go` (0.09) | **Intrinsic.** Prompt-lookup drafting with host snapshot/restore versus an MTP draft head with device checkpoints. |
| `session.go` ↔ `qwen4_session.go` (0.16) | Mostly intrinsic. Extractable: the plan cache and the 5× inlined token validation. |
| `forward.go` pair (0.30), `runtime.go` ↔ `qwen4_runtime.go` (0.37), `kv_pool.go` pair (0.40) | Genuine differences; marginal or risky to share. |
| `plan_qwen4exp.go` ↔ `plan_qwen4exp_mtp.go` (0.30) | Already well-factored. |
| `backend/hip/hip.go` boilerplate | Thin wrappers are 74/194 funcs but only 290/2,963 lines (10%). Split it; do not "simplify" it. |
| Test gating | All 26 `engine/gpu` and 4 `serving` GPU test files are build-tagged; heavy tests are env- or `Short`-gated. The problem is placement (P1 S5), not gating. |
| `tests/fixture`, build-tag stub pairs, `scheduler`, `serving/manager.go`, backend GGUF isolation | Correct as-is. |
| Exception safety in `bridge.cpp` | `guard()` (`bridge.cpp:3403-3414`) wraps all 32 status-returning exports; the 10 without it are non-throwing accessors/destructors. Correct. |
| ABI versioning | `YUUKA_HIP_ABI_VERSION 31`, `yuuka_abi_version()`, Go `RequiredABI = 31` with a startup equality check (`hip.go:50-57`), and a per-version changelog. Only nit: the changelog lists ABI 25 after ABI 31 (`docs/architecture.md:305`). |
| `yuuka_moe_tiles_compute_layout` | One shared `static inline` consumed by Go (via cgo), `bridge.cpp`, two kernel TUs, three tests and one bench — a model cross-language contract with no duplication. Keep. |
| `mmq_tile.cuh` | Properly factored, with an explicit "the layout itself must not diverge" contract and a `stage_weights_with` hook. Keep. |
| `common.cuh` `ssm_conv4_value` / `kSsmConvTileTokens` | Correctly shared between `prefill/prefill.hip` and `gemm/wmma_gemm.hip`; this is what makes the fused and split SSM-convolution routes bit-identical. Keep. |
| `yuuka_kernels.h` | Coherent, not a grab-bag: 117 launchers, 9 called only from other kernel TUs. **Do not split per directory** — cross-family calls make that churn. |
| `quant.cuh` four decoder families | Deliberately restated and documented as such, with tests pinning the equivalences. **Do not unify.** |
| `qsa.hip` `__gfx1151__` guards | Compile-time arch selection is the correct mechanism; 14 guards in one file is dense but not wrong. |
| Op coverage | 74 of 75 opcodes are emitted by `hip.go`; 135 of 150 `Add*` methods have call sites; no dead launchers in `yuuka_kernels.h`. |

## 7. Duplication ledger

| Duplicated unit | Copies | Similarity | Resolved by |
| --- | --- | --- | --- |
| `argmax` over `[]float32` | 3 | byte-identical | P1 S4 |
| UTF-8 incremental decoder | 2 | 0.91 | P1 S4 |
| Stop-token-set construction | 3 | identical | P1 S4 |
| YQ4S encoder / decoder / magic | 2 + 2 + 2 | independent implementations | **P2 S10 (highest value)** |
| `allRatios` / `qwen4Ratios`, LCM alignment | 2 + 2 | identical logic | P2 S15.7 |
| `rope.scaling.type` accept-list | 2 | **already diverged** | P2 S15 (optional) |
| Uniform expert width, row view, `cpuGDN`/`cpuMoE`, draft cap `16` | 2-3 each | near-identical | P2 S15 (optional) |
| `serving` backend adapters | 4 | 0.85-0.89 | P2 S9 |
| `Options` A/B toggles | 1 struct, 38 fields | — | P2 S8 |
| MoE op-struct marshalling in `hip.go` | 43 methods, 0 helper uses | — | P4 S25 |
| Opcode tables (validator, dispatch, capturable, `OpName`, `opRoles`) | 5 | must stay in sync | **P3 S17** |
| Direct-entry-point validation + dispatch | 14 exports, ~605 lines | byte-identical dtype switch in one case | **P3 S18** |
| `tests/hip` host helpers | 21 groups, 608 lines | two **incompatible** FP16 oracles | **P4 S21** |
| `tests/hip` ↔ `bench/hip` reference code | 2 helpers × 6 files | verbatim | P4 S21 |
| `bench/hip` internal duplication (incl. a `__global__` bf16 cast) | 2-3 each | verbatim | P4 S21 |
| IQ codebooks (Go ↔ C++) | 2 | — | P2 S15.5 |
| IQ reference block fixtures | 3 | identical hex | P2 S15.5 |
| IQ `__constant__` tables per TU | 4 TUs | identical | P4 S19 |
| Measured shape constants in kernel TUs | 6+ files | — | P5 S23 |
| Anonymous `bufferSpec` struct literal | 9 + 1 named | identical | P2 S15.2 |
| `pack4` / Q6_K slice ladder | 2 / 5 | byte-identical / same ladder | P4 S27.4 |

Explicitly **not** in this ledger, because the divergence is intrinsic or the
sharing is deliberate: `plan.go` ↔ `plan_qwen4exp*.go`, `speculative.go` ↔
`qwen4_mtp.go`, `session.go` ↔ `qwen4_session.go` (mostly), the `forward.go`
pair, `runtime.go` ↔ `qwen4_runtime.go`, the `kv_pool.go` pair, the four
`quant.cuh` decoder families, and `yuuka_kernels.h`'s cross-family launchers.

## 8. Open questions (decide before the affected step)

| # | Question | Blocks |
| --- | --- | --- |
| 1 | Does any external consumer import `github.com/yuuka-ai/yuuka/backend`? The plan assumes no. **Resolved 2026-12-08: no external consumer; the package was deleted in S3.** | P1 S3 |
| 2 | Is turning 26 silently-ignored `Options` fields into hard errors acceptable? It will break callers that set a qwen4exp-only option on the qwen35 path or pass options through `newRuntime`. **Resolved 2026-12-08: yes; take the full split with compile-time rejection.** | P2 S8 |
| 3 | Is an ABI bump acceptable? **Resolved 2026-12-09: yes; ABI 33 landed in S29.** | P6 S29 |
| 4 | Which package owns the YQ4S format: `model/qwen4exp` or `memory`? **Resolved 2026-12-08: `model/qwen4exp`; the GPU path already imports that package and the format encodes its state.** | P2 S10 |
| 5 | Should the CPU reference runtime live in `backend/cpu` (matching AGENTS.md section 7) or in a new `engine/cpu`? **Resolved 2026-12-08: `engine/cpu`. A direct placement in `backend/cpu` would import the model packages while `model/qwen35` and `model/qwen4exp` already import `backend/cpu`, forming an import cycle.** | P2 S12 |
| 6 | Build tag (`profile`, proposed) or move the profiling harnesses to `bench/`? `bench/` cannot see `engine/gpu`'s unexported internals, so a tag is the only option that preserves them. **Resolved 2026-12-08: `profile` build tag, landed in S5.** | P1 S5 |
| 7 | Is `YUUKA_OP_DEQUANT_F16` intentionally native-only? If yes, allow-list it with a reason in `docs/kernels.md`; if no, add the binding. **Resolved 2026-12-08: native-only, allow-listed in S6.** | P1 S6 |
| 8 | Is unifying the loader mechanism worth the cross-package dependency on `gguf`, given the two loaders deliberately differ in policy? **Resolved 2026-12-08: yes; both model packages already import `gguf`, and the narrow `readMetadata` move preserves each loader's policy.** | P2 S15.6 |
| 9 | Collapse the 14 direct entry points onto the plan path (no ABI change), fence them behind a define, or delete them (ABI break)? And is `yuuka_gemm_mmq_packed` deleted or marked bench-only? | P3 S18 |
| 10 | Is the `half_to_float` NaN divergence intentional? If yes, keep both under distinct names with a pinning test; if no, pick one. **Resolved 2026-12-09: not intentional; unify on the NaN-preserving oracle and pin its behavior with a test.** | P4 S21 |
| 11 | Should the measured-shape table live in a host-side C++ TU or in the Go planner? **Resolved 2026-12-09: host-side C++ TU.** The bridge passes the decision to the launcher, so the cgo boundary and the ABI stay unchanged; landed in S23. | P5 S23 |

## 9. Global definition of done

- [ ] Every step is its own commit with an English imperative subject.
- [ ] `gofmt`, `go vet ./...`, `go build ./...`, `go test -race ./...` pass.
- [ ] `go vet -tags hip ./...` passes, in CI and locally.
- [ ] On the gfx1151 host: `cmake --build`, `ctest -j4`,
      `go test -race -short -tags hip ./...` pass.
- [ ] No test was deleted, weakened, or re-pinned.
- [ ] No default route, tolerance, or measured value changed, except in the
      steps explicitly marked behavior-adjacent or ABI-affecting (P2 S8, S11,
      S12, S14; P3 S16.2, S18; P5 S23; P6 S29), each with its own test and its
      own recorded decision.
- [ ] `docs/README.md` indexes every document tree; `AGENTS.md` section 7
      matches the real layout; `docs/kernels.md` names the kernel files it owns.
- [ ] Each step's commit body or handoff records exactly which commands ran and
      which were skipped, with the reason.
