# Phase 4 — native hygiene: headers, warnings, host reference, splits, CMake (S19-S21, S24-S27)

Status: **S19-S21 and S24-S27 landed.** S25 includes the Go splits, the
`bridge.cpp` split into nine translation units plus the internal header, and
the MoE marshalling helper with its differential test. S27 item 3 documents the
launcher return-type convention and records the return-type normalization as
deliberately declined. Split from
`yuuka-structure-optimization.md` (revision 4) on 2026-12-08. Q10 was resolved
on 2026-12-09 in favor of the NaN-preserving `half_to_float` oracle. S19 landed
on 2026-12-09; its outcome notes record two measured corrections to the plan.
Target tree: this repository at `7189871`.

Read the index file first for the execution protocol (section 3), the canonical
verification block (section 4) and the guardrails (section 6). This file is
self-contained for the steps it owns.

## 1. Character and prerequisites

| Item | Value |
| --- | --- |
| Steps | S19, S20, S21, S24, S25, S26, S27 |
| GPU | **Required** — every step touches native build or test sources. |
| Runtime behavior change | None intended. S21 is the highest-risk step here because the host reference is what the kernels are validated against; it must be a pure de-duplication. |
| Rough effort | ~6-9 days |
| Prerequisites | **Phase 3** must land first: S17 and S18 before S25's `bridge.cpp` split, and S17 before S24's table-driven rejection test. |
| Blocking questions | Q10 (S21) — see index section 8. |

Ordering inside the phase: **S21 before S24** (the prefill split should consume
the shared fixture); **S25 after Phase 3**; S19, S20, S26 and S27 are
independent and can land in any order.

## 2. Guardrails for this phase

- **Do not split `yuuka_kernels.h`.** 117 launchers, 9 of them called only from
  other kernel TUs — it is a coherent cross-family internal interface, and
  splitting it per directory is churn. S27 only normalizes its return types and
  documents the `void` convention.
- **Do not unify the four `quant.cuh` decoder families.** They are deliberately
  restated, documented as such (`quant.cuh:174-176`, `:364-368`, `:496-505`),
  and pinned by equivalence tests. S27.4 touches only `pack4` and the Q6_K
  ladder.
- **Do not move the `__gfx1151__` guards out of `qsa.hip`.** Compile-time arch
  selection is the correct mechanism.
- **`bench/hip` prototypes do not diverge from production kernels** — they
  compile the same sources, and directory-scoped `set_source_files_properties`
  means there is no flag drift (verified in generated `flags.make`). S26 gates
  them; it does not "fix" a divergence that does not exist.
- Keep `mmq_tile.cuh`'s explicit "the layout itself must not diverge" contract
  and its `stage_weights_with` hook intact.
- Keep `common.cuh`'s shared `ssm_conv4_value` / `kSsmConvTileTokens` intact —
  that sharing is what makes the fused and split SSM-convolution routes
  bit-identical.

## 3. Evidence for this phase

| Fact | Evidence |
| --- | --- |
| `kernels/hip/iq_decode.cuh:10` opens an anonymous namespace and never closes it (closes at the last line). Four TUs include it — `gemm/dequant.hip:2`, `gemm/mmq_gemm.hip:2`, `moe/moe.hip:2`, `moe/moe_mmq.hip:2` — so each gets its own copy of `k_iq2xxs_grid[256]` (2 KiB), `k_iq2s_grid[1024]` (8 KiB), `k_iq3s_grid[512]` (2 KiB), `k_iq3xxs_grid[256]` (1 KiB) and `k_sign_masks` | file read |
| Device headers include the public C ABI header: `common.cuh:7`, `quant.cuh:5`, `kv.cuh:4` (redundant), `embedding/embedding.hip:3`. Consequence: any ABI enum/flag edit recompiles every kernel TU, and the host-only `static inline` layout algorithm at `yuuka_hip.h:280-325` is compiled into every device TU as dead code | file read |
| 24 of 25 test targets compile with no warning flags; only five targets get `-Wall -Wextra -Werror` (`CMakeLists.txt:79,133,148,163,312`). Confirmed in generated flags: `build/CMakeFiles/yuuka_hip_prefill_test.dir/flags.make` has `CXX_FLAGS = -O3 -DNDEBUG -std=c++17` | `CMakeLists.txt`, `flags.make` |
| `tests/hip` has 608 wasted lines across 21 exact-duplicate helper groups: `half_to_float` 4+5 (two variants), `float_to_half` 4+3, `upload` 8, `setup`/`teardown` 7/6, `struct context` 10, `CHECK`/`CHECK_STATUS` 12, `get_scale_min_k4` 4, `quantize_q8_1_host` 3, per-dtype dot references 2 each, plus `row_bytes`, `dequant`, `fill_packed`, `put_bf16`, `unpack_bf16`, `from_hex`, `worst_diff` | normalized-body hashing |
| Two **semantically different** `half_to_float` oracles: an 11-line variant mapping NaN → ±Inf (5 files: `gemm_f16_test.cpp`, `iq_moe_mmq_test.cpp`, `iq_moe_test.cpp`, `moe_f16_test.cpp`, `moe_mmq_test.cpp`) and a 26-line variant preserving NaN (4 files: `gemm_test.cpp`, `gemv_test.cpp`, `ops_test.cpp`, `prefill_test.cpp`) | file read |
| Only 6 of 25 test files use the existing shared helper `tests/hip/operator_fixture.h` (99 lines): `hc_test`, `lm_head_ws_test`, `moe_grouped_ws_test`, `moe_test`, `ple_test`, `qsa_test` | grep |
| `tests/hip` and `bench/hip` share reference code verbatim: `float_to_half` (22 lines) in 3 tests + 3 bench sweeps; `check` (5 lines) in 4 tests + 3 bench sweeps. Within `bench/hip`: `pread_tensor`, `resolve_shard_path`, `load_bf16_operand`, `cast_f32_to_bf16_vec4_proto`, `launch_cast_f32_to_bf16_proto`, `pack_bf16x8` ×2 each; `float_to_half` ×3; `row_bytes` ×2 | normalized-body hashing |
| `cast_f32_to_bf16_vec4_proto` is a `__global__` kernel duplicated between two prototypes, and is a **third** F32→BF16 cast alongside `prefill/prefill.hip:697` and `common.cuh:52` (`bf16_rne`) | file read |
| `tests/hip/prefill_test.cpp` is 3,408 lines (19% of `tests/hip`, the largest file in the repository) with one anonymous namespace spanning `:11-3074`; four suites (`wmma`, `mmq`, `blas_bf16`, `attention_recurrent`) are selected by a `--suite` string compare (`:3077-3092`) and registered as four CTest entries on one binary (`CMakeLists.txt:218-228`) | file read |
| `tests/hip/plan_validation_test.cpp` covers 32 of 75 opcodes; `docs/testing.md:118-121` requires rejection at add time for unsupported dtypes, block-layout violations, oversized batches, null buffers and undersized buffers | grep |
| `backend/hip/hip.go` is 3,695 lines with `*Plan` carrying 158 methods across 10 families; HC uses `addWithBuffers` (12 uses) and `addHC`/`addHCOptional` (10 uses), MoE (43 methods) uses them **zero** times; hand-filled `op.buf[` 296, `op.n[` 230, `op.off[` 93, `op.u[` 74 | grep counts, `hip.go:3491-3521` |
| `bridge.cpp` is 6,133 lines (4,560 in the anonymous namespace, 523 in `extern "C"`); `plan_qwen4exp_prefill.go` 1,539; `plan.go` 1,275 | `wc -l` |
| The three `.hip` prototypes are one-shot measurement gates by their own headers (`moe_bf16_gateup_proto.hip:11-12` "This file is not part of the runtime"; `q6k_prepack.hip:1` "Benchmark-only") yet build by default (`YUUKA_BUILD_BENCH=ON`), so the documented `cmake -S . -B build` compiles 11 bench targets and recompiles production kernel sources twice more | `CMakeLists.txt`, file read |
| `YUUKA_BENCH_IQ4_LDS_CONTROL` (`CMakeLists.txt:11`, applied `:149-150`) is a bench option that changes how production `kernels/hip/moe/moe_mmq.hip:850` compiles, and controls whether `moe_bf16_proto_gate.hip:12` includes `iq_decode.cuh` at all | file read |
| All five arch/feature gates use `STREQUAL "gfx1151"` (`CMakeLists.txt:31,134,149,170,215,289,300`). If `CMAKE_HIP_ARCHITECTURES` is a list, an environment override, or unset, six feature paths switch off at once with no diagnostic: packed HC down, direct FP16 WMMA, direct BF16 WMMA, the QSA packed tile, the GDN K4 row tile, and the MoE J16 split waves. `.github/workflows/hip.yml` does not pass `-DCMAKE_HIP_ARCHITECTURES` | file read |
| CMake: 26 test blocks repeat an identical 4-line pattern (~100 lines); `install(TARGETS yuuka_hip LIBRARY DESTINATION lib)` (`:84`) installs the `.so` but not `yuuka_hip.h`; `set_source_files_properties(backend/hip/bridge/bridge.cpp PROPERTIES LANGUAGE HIP)` (`:30`) compiles the host-side shim with the device compiler with no explanation | file read |
| `yuuka_plan_execute_profiled` (`bridge.cpp:6003-6070`) re-implements the tail-skip + null-buffer-check + `execute_op` loop of `yuuka_plan_execute` (`:6105-6118`) and has **no** `hipGetLastError()` after the loop, which the non-profiled path has at `:6119` | file read |
| Five destructors assign `g_last_error` directly, bypassing `guard()` (`bridge.cpp:4711,4761,4763,4769,4775`) — the only place a `std::string` allocation can escape the C boundary | file read |
| `yuuka_kernels.h` return types are inconsistent: ~90 `void`, plus `int` (rocBLAS status at `:109,118`; `YUUKA_OK` at `:531,538,609,626,647,654`), `bool` (shape admission at `:84,97,121,126,131`) and `hipError_t` (14 sites). `mmq_tile.cuh:58` `pack4` is byte-identical to `quant.cuh:353` `pack4_i8`; the Q6_K slice ladder appears 5× (`quant.cuh:69`, `:410`, `mmq_tile.cuh:76`, `:186`, `gemv_quant.hip:159`) | grep |

## 4. Steps

### S19 — Kernel header hygiene: named IQ namespace and a device-side types header

- **Changes:**
  1. `kernels/hip/iq_decode.cuh:10` — change the never-closed `namespace {` to a
     named namespace (`namespace yuuka_iq`) and qualify the call sites in the
     consumers (`dequant.hip`, `mmq_gemm.hip`, `moe.hip`, `moe_mmq.hip`,
     `bench/hip/moe_bf16_proto_gate.hip`). The tables stay internally linked, so
     the generated device code is unchanged; the symbols are now readable and
     nameable instead of one anonymous `k_iq2xxs_grid` per TU.
  2. Add `backend/hip/bridge/yuuka_types.h` holding the `yuuka_status`,
     `YUUKA_DTYPE_*`, `YUUKA_GATE_*` and op-flag constants the kernels need;
     have `yuuka_hip.h` include it; drop the `#include "yuuka_hip.h"` from
     `common.cuh:7`, `quant.cuh:5`, `kv.cuh:4` (redundant) and
     `embedding/embedding.hip:3`. `moe.hip` and `moe_mmq.hip` keep an explicit
     ABI include because they use the host-side work-tile layout helper.
- **Acceptance:** identical generated device code for the affected TUs
  (spot-check one MoE TU and compare the symbol table); `ctest` passes; `git diff`
  shows includes and namespace only.
- **Risk:** low. **Effort:** half a day. **GPU:** yes.
- **Commit subject:** `kernels: give the IQ tables a named namespace and a device types header`

**Outcome (2026-12-09):** landed as `kernels: give the IQ tables a named
namespace and a device types header`. Two plan corrections are recorded here
rather than claimed in the commit:

1. **The named namespace does not remove the per-TU table copies.** This build
   uses `--offload-arch=gfx1151` without `-fgpu-rdc`, so every translation unit
   is its own device code object and no device symbol is shared across them. The
   five tables total 16,384 bytes of `.rodata` (not ~13 KB) and are emitted in
   each of the four consuming TUs. Giving them external linkage only shifted the
   code-object layout by 256 bytes and left the copies in place, so the tables
   are kept `static` and the `.text`/`.rodata` section hashes of the `moe.hip`
   code object are byte-identical before and after (541,636 instruction lines
   equal after immediate normalization). Sharing them needs `-fgpu-rdc` plus one
   owning TU, which is a build-policy and performance change outside this
   step's scope.
2. **`yuuka_types.h` lives next to the ABI header, not in `kernels/hip/`.**
   `yuuka_hip.h` must include it, and the cgo build of `backend/hip` only has
   `backend/hip/bridge` on its include path; a copy under `kernels/hip/` would
   make the public header non-self-contained.

### S20 — Enable warnings on every test and bench target

- **Why:** 24 of 25 test targets and 8 of 11 bench TUs compile with no warning
  flags, against AGENTS.md 10.4 ("Enable compiler warnings and treat new
  warnings in touched code as defects").
- **Changes:** one `add_compile_options(-Wall -Wextra -Werror)` inside the
  `if(YUUKA_ENABLE_HIP)` block, or a shared `INTERFACE` target linked by all test
  and bench targets. Expect a one-time warning cleanup — do it in the same
  commit, and do not silence warnings in production kernel code to make it pass.
- **Acceptance:** a clean `-Wall -Wextra -Werror` build of every test and bench
  target; the CI HIP tier still passes.
- **Risk:** low-medium (the cleanup can touch many files).
  **Effort:** one day. **GPU:** yes.
- **Commit subject:** `cmake: build every test and bench target with warnings as errors`

**Outcome (2026-12-09):** landed as `cmake: build every test and bench target
with warnings as errors`. One `add_compile_options(-Wall -Wextra -Werror)` at
directory scope inside `if(YUUKA_ENABLE_HIP)` replaced the five per-target
copies. The one-time cleanup fixed seven warnings in six test/bench files with
no suppression and no production-kernel change:

| File | Warning | Fix |
| --- | --- | --- |
| `tests/hip/hc_test.cpp:537` | unused `expert_size` local | removed the dead local |
| `tests/hip/ssm_conv_f16_test.cpp:203` | unused `ctx` parameter | dropped it from `compare_round` and its one call |
| `tests/hip/moe_f16_tile_invariance_test.cpp:209` | unused `experts` parameter | dropped it from `alloc_buffers` and its call |
| `tests/hip/iq_moe_mmq_test.cpp:277` | unused `experts` parameter | same, three calls |
| `tests/hip/moe_f16_test.cpp:333` | unused `experts` parameter | same, two calls |
| `tests/hip/moe_mmq_test.cpp:219` | unused `silu` helper | removed the dead helper |
| `bench/hip/gemv_decode_sweep.cpp:321` | unused `make_elementwise` helper | removed the dead helper |

Every current test and bench target now carries the flags (verified in the
generated `flags.make` of all 34 targets; the three targets without them are
stale build directories from an older configuration, not current targets).
`ctest -j4` still passes 28/28.

### S21 — Single-source the native host reference helpers

- **Goal:** one host oracle, not 21 duplicate helper groups and two incompatible
  FP16 decoders.
- **Why:** the "same" host reference decodes NaN differently depending on which
  test runs. That does not bite today (weights and scales are finite) but it means
  the oracle is not one oracle.
- **Changes:**
  - Extend `tests/hip/operator_fixture.h` (used by 6 of 25 tests today) or add
    `tests/hip/host_ref.h` with: `half_to_float` / `float_to_half` / bf16
    conversions, `get_scale_min_k4`, the per-dtype host dequant and dot
    references, and the `context` / `upload` / `download` / `CHECK` /
    `CHECK_STATUS` helpers. Have all 25 tests include it.
  - Add `bench/hip/bench_common.h` with the tensor reader, bf16 helpers and FP16
    conversion; both prototypes include it.
  - If the NaN divergence is intentional, keep both under distinct names
    (`half_to_float_ieee` / `half_to_float_finite`) and pin the difference with an
    explicit test; if not, pick one. **Decide Q10 first.**
- **Acceptance:** every test and bench TU includes the shared header; a test pins
  the chosen NaN behavior; `ctest` passes with **no numeric change in any
  assertion**.
- **Risk:** medium — the host oracle is what the kernels are validated against.
  **Effort:** 1-2 days. **GPU:** yes.
- **Commit subject:** `tests: single-source the native host reference helpers`

**Outcome (2026-12-09):** landed as `tests: single-source the native host
reference helpers`. Two headers now hold the shared code:

- `tests/hip/host_ref.h` (namespace `yuuka_ref`): `half_to_float`,
  `float_to_half`, `put_half`, `put_bf16`, `unpack_bf16`, `get_scale_min_k4`,
  `block_bytes`, `block_values`, `row_bytes`, `dequant_ref_value`,
  `quantize_q8_1_host`, `fill_packed_kquant`, the seven per-dtype dot
  references, `from_hex` and `worst_diff`. The dtype layout helpers are a strict
  superset of the per-test subsets (the F16 MoE, K-quant, IQ and benchmark
  shapes all keep their existing values).
- `tests/hip/test_harness.h` (global scope, like the copies it replaces):
  `CHECK`, `CHECK_STATUS`, `context`, `setup`, `teardown`, `upload`, plus the
  `add_op` and `dequant_f16_matrix` helpers that were duplicated between the
  two IQ MoE tests. The raw-ABI failure helper is named `check_status` so it
  cannot collide with the throwing `yuuka_test::check` that
  `operator_fixture.h` provides; the 125+ call sites in the plan tests were
  renamed mechanically.
- `bench/hip/bench_common.h`: `bf16_tile_offset`, `load_bf16_operand`, the
  `BF16Operand`/`BF16Accum`/`BF16Words` types, `pack_bf16x8`,
  `cast_f32_to_bf16_vec4_proto`, `launch_cast_f32_to_bf16_proto`,
  `resolve_shard_path` and `pread_tensor`, shared by the two BF16 prototype
  gates.

Measured corrections to the plan:

1. **`float_to_half` had three variants, not two.** Besides the 22-line and
   26-line forms (both of which round ties away from zero), the F16 MoE tile
   invariance test carried a round-half-even, NaN-preserving conversion. Unifying
   on the 22/26-line form broke that test immediately: it compares the kernel's
   `__float2half` output against the host conversion of the FP32 rows, and the
   device rounds ties to even. The shared header now uses the IEEE round-half-even
   form; the other nine tests still pass because their inputs do not hit a tie,
   and their assertions were not touched.
2. **The NaN decision (Q10) is pinned by a new host-only test**,
   `tests/hip/host_ref_test.cpp` (`hip_host_ref` in CTest). It also round-trips
   all 65,536 FP16 patterns, checks the BF16 round trip, and checks that the
   layout helpers agree.
3. Seven test files still include neither header because they never carried a
   host reference (`abi_smoke`, `argmax_test`, `hc_test`, `plan_validation_test`,
   `ple_test`, `qsa_test`, `qsa_sparse_f16_test.hip`); `hc_test` and `qsa_test`
   keep purpose-built normal-range/truncating FP16 helpers that are not the
   shared oracle. The three bench `.hip` probes keep their exit-on-error
   `check(hipError_t, const char *)`, which is a device-runtime helper, not a
   plan-status one.
4. `tests/hip` and `bench/hip` were added to the include path for the test and
   benchmark targets.

### S24 — Split `prefill_test.cpp` and drive rejection coverage from the table

- **Changes:**
  1. Split `tests/hip/prefill_test.cpp` into `prefill_wmma_test.cpp`,
     `prefill_mmq_test.cpp`, `prefill_blas_bf16_test.cpp` and
     `prefill_attention_recurrent_test.cpp` over a shared `prefill_fixture.h`;
     keep `--suite all` as a compatibility shim or drop it; register one CTest
     entry per binary with no dispatch indirection.
  2. Replace the 32-of-75 opcode coverage in `plan_validation_test.cpp` with a
     table-driven rejection test generated from the `OpDesc` table (Phase 3
     S17), so every opcode automatically contributes a null-buffer, an
     undersized-buffer and a bad-dtype case. This is what
     `docs/testing.md:118-121` already requires.
- **Acceptance:** four independent CTest entries; the rejection test covers all
  75 opcodes; `ctest -j4` passes.
- **Risk:** low-medium. **Effort:** 1-2 days. **GPU:** yes.
- **Commit subject:** `tests: split the prefill suites and cover every opcode rejection`

**Outcome (2026-12-09):** landed as `tests: split the prefill suites and cover
every opcode rejection`.

- `tests/hip/prefill_test.cpp` is gone. It is now `prefill_fixture.h` (416
  lines: the buffer helpers, weight generator, the shared GEMM and MMQ cases,
  and the Q8_1 checker) plus `prefill_wmma_test.cpp` (231),
  `prefill_mmq_test.cpp` (407), `prefill_blas_bf16_test.cpp` (1,025) and
  `prefill_attention_recurrent_test.cpp` (1,144). Each file has its own `main`,
  and CMake registers one test per binary; the `--suite` string dispatch and
  the `YUUKA_DIRECT_BF16_WMMA` define move to the one binary whose cases read
  it.
- `plan_validation_test` now sweeps all 75 opcodes: 75 rejected the null-buffer
  probe, 75 rejected the four-byte probe, and 65 rejected the out-of-range
  dtype probe. The 10 opcodes whose validators never read `u[0..2]` (RMSNORM,
  GDN, SILU_MUL, ADD, COPY, SCALE, KV_WRITE, CAST_F16, HC_SCALE_SILU,
  CAST_BF16) are listed in the test and are asserted to accept it, so a
  validator that starts reading the dtype field fails the test.
- Limitation recorded: the generic probe cannot carry a valid shape for every
  opcode, so for most opcodes the bad-dtype case proves "never accepted with an
  unknown dtype" rather than isolating the dtype check. The detailed
  per-validator cases stay in the same test and cover the acceptance side.

### S25 — Mechanically split the oversized files and close the MoE helper gap

- **Changes (one commit per file):**
  - `backend/hip/hip.go` (3,695 lines, `*Plan` with 158 methods) → per-family
    files: `hip_device.go`, `hip_plan.go`, `hip_plan_gemv.go`,
    `hip_plan_norm.go`, `hip_plan_attention.go`, `hip_plan_moe.go`,
    `hip_plan_hc.go`, `hip_plan_ple_qsa.go` — same package, no symbol renames.
  - `backend/hip/bridge/bridge.cpp` (6,133 lines) → per-family translation
    units; update the `CMakeLists.txt` source list. **Land after Phase 3 S17 and
    S18** so those diffs do not collide.
  - `engine/gpu/plan_qwen4exp_prefill.go` (1,539) and `plan.go` (1,275) → split
    by layer/stage, same package.
  - Separately: generalize `addWithBuffers` (12 uses) / `addHC` (10 uses) to the
    MoE family's 43 methods, which currently use neither; `addHCOptional`
    (`hip.go:3503-3521`) already proves nil slots work. Expected saving is on the
    order of 250 lines, not a rewrite.
- **Acceptance:** `git diff -M --stat` shows moves only for the splits; no
  identifier renamed; `gofmt`, `go vet -tags hip ./...`, `cmake --build`, `ctest`
  and the HIP Go tests pass. The MoE helper change is its own commit with a
  differential test against the hand-filled form.
- **Risk:** low per split commit, medium for the MoE helper.
  **Effort:** 1-2 days. **GPU:** yes.
- **Commit subject:** `hip: split the bridge bindings by operator family` (one
  subject per file)

**Partial outcome (2026-12-09):** three of the five splits landed, each as its
own commit:

- `backend/hip/hip.go` (3,554 lines) → `hip_device.go`, `hip_plan.go`,
  `hip_plan_gemv.go`, `hip_plan_norm.go`, `hip_plan_attention.go`,
  `hip_plan_moe.go`, `hip_plan_hc.go`, `hip_plan_ple_qsa.go`. The package and
  every body are unchanged; a line-multiset check of the old file against the
  new ones reports no missing line, and `tests/opbindings` was updated to scan
  the package instead of the one file.
- `engine/gpu/plan.go` (1,278) → `plan_matmul.go`, `plan_decode.go`,
  `plan_prefill.go`.
- `engine/gpu/plan_qwen4exp_prefill.go` (1,539) → itself (core, 641) plus
  `plan_qwen4exp_prefill_hc.go` (447) and `plan_qwen4exp_prefill_ffn.go` (474).
  The same line-multiset check reports no missing line.

Follow-up (2026-12-09): both remaining pieces landed.

- `bridge.cpp` is now nine translation units: `bridge.cpp` keeps the opcode
  table, the execute loop, the graph path and the device/buffer/stream/event/
  plan/direct C ABI; `bridge_common.cpp` holds the error helpers and the shared
  range checks; `bridge_{gemv,gemm,batch,ops,attention,moe,hc}.cpp` hold the
  per-family validators and dispatchers. `bridge_internal.h` declares the handle
  structs, the shared helpers and the validator/dispatcher table entries. The
  function bodies are unchanged and no identifier was renamed; the
  table-referenced entry points lost `static` so the table can reference them
  across translation units. The bridge sources now compile with
  `-fvisibility=hidden`, because the HIP language compile ignores
  `CXX_VISIBILITY_PRESET` and the anonymous namespace had been providing the
  internal linkage; the exported symbols remain the 41 `yuuka_*` C functions.
- The MoE methods now marshal through `setOpFields` (also used by
  `addWithBuffers`, `addHC` and `addHCOptional`). `hip_plan_moe.go` loses 308
  lines. `OpInfo` gained `Slots` and `Offsets` so the differential test can
  compare the full `buf[16]`/`off[16]` block against the hand-filled form for
  the Q8 gate/up, MMQ down with offsets and tiles, and F16 gate/up with a flag.

### S26 — CMake hygiene

- **Changes:**
  1. Gate the three one-shot `.hip` prototypes behind a new
     `YUUKA_BUILD_PROTOTYPES` option defaulting OFF, so the documented
     `cmake -S . -B build` stops compiling 11 bench targets and recompiling
     production kernel sources twice more.
  2. Rename `YUUKA_BENCH_IQ4_LDS_CONTROL` or move its effect out of
     `moe_mmq.hip:850` — a bench option must not change how a production kernel
     compiles.
  3. Replace the five `STREQUAL "gfx1151"` gates with `MATCHES`/`IN_LIST` and add
     a `message(WARNING ...)` naming each feature path that was compiled out.
  4. Add a `yuuka_add_hip_test(<name> <src>)` function collapsing the 26 repeated
     4-line blocks.
  5. `install(FILES backend/hip/bridge/yuuka_hip.h DESTINATION include)`.
  6. Comment why `bridge.cpp` is compiled with `LANGUAGE HIP`
     (`CMakeLists.txt:30`) even though it contains no `__host__`/`__device__`
     code.
  7. Add a comment at `CMakeLists.txt:31` stating the directory-scope intent of
     the per-file defines, since that is what keeps library and bench/test TUs in
     sync.
- **Acceptance:** a default configure no longer builds the prototypes; a
  `gfx1151;gfx1150` architecture list produces warnings instead of silent feature
  loss; `ctest` passes; the CI HIP tier still passes.
- **Risk:** low-medium (option defaults change what CI builds).
  **Effort:** one day. **GPU:** yes.
- **Commit subject:** `cmake: gate the bench prototypes and warn on disabled feature paths`

**Outcome (2026-12-09):** landed as `cmake: gate the bench prototypes and warn
on disabled feature paths`, with these measured notes:

- `YUUKA_BUILD_PROTOTYPES` (default OFF) gates the two BF16 prototype gates that
  compile production kernel sources again; the tree has two such gates, not
  three (the third, `q6k_prepack.hip`, no longer exists). A default configure now
  builds 22 library/test/bench targets instead of compiling those prototypes.
- `YUUKA_BENCH_IQ4_LDS_CONTROL` is now `YUUKA_MOE_MMQ_IQ4_LUT_OFF`: the option
  and the kernel macro describe the kernel's A/B arm instead of a bench flag, and
  the comment in `moe_mmq.hip` says the library never sets it. The gate always
  compiled that kernel with the macro; the default library build still does not.
- The five gfx1151 source-file gates now test list membership
  (`(^|;)gfx1151(;|$)`) and emit one warning naming every compiled-out feature
  path. Verified with `-DCMAKE_HIP_ARCHITECTURES=gfx1150`: the warning lists the
  packed HC down, direct FP16/BF16 WMMA, the QSA packed tile, the GDN K4 row
  tile, and the MoE J16 split waves; a `gfx1151;gfx1150` list keeps the paths on
  and prints no warning.
- `yuuka_add_hip_test(<target> <test> <source>...)` replaced 27 repeated blocks;
  the two targets with a gfx1151 compile definition keep it at the call site.
- `install(FILES yuuka_hip.h yuuka_types.h DESTINATION include)`; verified with
  `cmake --install --prefix /tmp/...` that both headers and the library land.
- Comments added for the `LANGUAGE HIP` compile of `bridge.cpp` and for the
  directory scope of the per-file definitions.

### S27 — Bridge and kernel-header small fixes (as capacity allows)

- **Items (one commit each):**
  1. `yuuka_plan_execute_profiled` (`bridge.cpp:6003-6070`) — factor the shared
     loop into one helper taking an optional per-op event-recording callback, and
     add the trailing `hipGetLastError()` that the non-profiled path has at
     `:6119`, so a launch-configuration error is reported the same way by both
     entry points.
  2. The five destructors that assign `g_last_error` directly
     (`:4711,4761,4763,4769,4775`) — route through a `set_error(const char *)`
     helper inside a try/catch, or document that they are `noexcept` by
     construction.
  3. `yuuka_kernels.h` — normalize every launcher that can fail to `hipError_t`,
     and add a header comment stating that `void` means the bridge already
     validated the shape. **Do not split the header.**
  4. `mmq_tile.cuh:58` `pack4` — fold into `quant.cuh:353` `pack4_i8`; factor the
     Q6_K slice ladder (5 copies) into one
     `q6k_slice(int l, int &qlbase, int &qhbase, int &shift, int &sidx)`.
     **Leave the four `quant.cuh` decoder families alone.**
- **Acceptance:** each item is its own commit; `ctest` passes; no numeric change.
- **Risk:** low. **Effort:** one day total. **GPU:** yes.
- **Commit subject:** one per item, e.g.
  `bridge: check launch errors on the profiled execute path`

**Partial outcome (2026-12-09):**

- Item 1 landed as `bridge: run the plain and profiled execute paths through one
  loop`: one `run_plan_ops` helper with before/after hooks, used by both entry
  points, plus the missing trailing `hipGetLastError()` on the profiled path.
- Item 2 landed as `bridge: keep destructor error stores from throwing`: a
  `noexcept set_error` that formats into a fixed buffer and drops the message if
  the assignment fails; the five destructors use it.
- Item 4's `pack4` fold landed as `kernels: share one int8 pack helper`. The
  Q6_K slice ladder is **not** done: the five sites want different outputs (a
  value and a scale index, a base-pointer and shift tuple, a scale index only),
  and folding them would touch the hot PREFILL and GEMV decode loops for no
  measured gain. It is recorded as deliberately deferred, not done.
- Item 3 landed as `kernels: document the launcher return-type convention`
  (2026-12-09): the header now states that `void` means the bridge already
  validated the shape and that a void launcher returns no early error, that
  `hipError_t` marks the launchers which select a tile or handle internally,
  that `int` carries the MoE `yuuka_status` or the rocBLAS status, and that
  `bool` is an availability query. `docs/kernels.md` section 4.2 restates the
  same contract. The return types themselves are **deliberately not
  normalized**: the three status domains encode different failures (the bridge
  reports the MoE status code and the rocBLAS status verbatim), so converting
  them to `hipError_t` would change error reporting, which this structural step
  must not do.

## 5. Phase verification

```bash
# GPU host required for every step in this phase.
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build -j4 --output-on-failure
go build -tags hip ./...
go vet -tags hip ./...
go test -race -short -tags hip ./...

# S25 additionally: git diff -M --stat must show moves only.
# S26 additionally: configure with -DCMAKE_HIP_ARCHITECTURES="gfx1151;gfx1150"
# and confirm warnings name the compiled-out feature paths.
```

## 6. Phase definition of done

- [ ] S19-S21 and S24-S27 each landed as its own commit with an English
      imperative subject.
- [ ] `iq_decode.cuh` has a named namespace; no device header includes
      `yuuka_hip.h`.
- [ ] Every test and bench target builds with `-Wall -Wextra -Werror`.
- [ ] One host reference header is included by all 25 test files; the NaN
      behavior is pinned by a test; no assertion's numeric expectation changed.
- [ ] `prefill_test.cpp` is four independent CTest binaries; the rejection test
      covers all 75 opcodes.
- [ ] `hip.go`, `bridge.cpp` and the two `plan*.go` files are split with
      `git diff -M` showing moves only; the MoE family uses the shared
      `addWithBuffers` helper with a differential test.
- [ ] A default configure does not build the bench prototypes; the arch gates
      warn instead of failing silently; `yuuka_hip.h` is installed.
- [ ] The profiled execute path checks launch errors; no destructor can leak a
      `std::string` allocation across the C boundary.
- [ ] No test was deleted, weakened, or re-pinned; no kernel or route changed.
