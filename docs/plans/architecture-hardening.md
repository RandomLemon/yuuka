# Architecture hardening and boundary consolidation plan

Status: working plan for the structural work that remains after
[architecture-improvements.md](architecture-improvements.md) (all six phases
merged). It does not change runtime behavior by itself and claims no
implementation status and no performance result. The controlling contracts
remain [architecture.md](../architecture.md),
[kernels.md](../kernels.md), [serving.md](../serving.md), and
[testing.md](../testing.md).

The findings below come from a read-only architecture review of commit
`8f179ea`. Every `file:line` reference was read at that commit; because line
numbers drift, phase 0 re-verifies each reference before any phase starts. A
finding that phase 0 cannot reproduce is dropped from the plan rather than
carried forward.

The plan is ordered so that each phase is independently mergeable and
revertible, preserves numerical and planning behavior unless a work item says
otherwise, and updates the owning document in the same change as the code.

## 1. Purpose and scope

The previous plan moved code into the right packages and made `ops.def` and
`quant_traits.def` the sources for opcode, route, role, and quantization
metadata. It did not finish the two things that make those boundaries real:

- **Ownership of decisions.** Four measured dispatch decisions still resolve in
  C++ or in a `.hip` launcher, the generated op-field schema is not consumed by
  the builders that write the fields, and Go and C++ both encode the same
  validation rules.
- **Sharing of scaffolding.** `engine/gpu/core` owns options and a few cleanup
  helpers, but the session scaffolding the previous plan assigned to it
  (sticky failure, graph-capture state, plan cache, snapshot/release) is still
  implemented twice, with diverging behavior.

It also leaves a set of defects that hide failures rather than cause them:
silent fallbacks in device code, a validator hole, GPU tests that skip on any
model-open error, and a build gate that can pass with the measured fast paths
compiled out.

In scope:

- Device and bridge behavior that silently substitutes or ignores a planner
  decision, and validation holes in the authoritative C++ validators.
- Test-integrity and CI-gate gaps that can turn a regression into a green run.
- The shared GPU core, planner/schema ownership, and the Go/HIP builder surface.
- The exported ABI surface and its versioning semantics.
- Device-side single sources for packed-weight layout and codebooks.
- Serving, scheduler, and configuration duplication and contract mismatches.
- Independence of the CPU reference oracle and parity of the two model layers.
- Documentation and static gates that currently describe more than the code
  does.

Out of scope (see section 17): kernel performance work, new fusion routes,
numerical tolerance changes, mixed-shape batching, device-side sampling,
multi-model serving, NPU execution, and any new model architecture.

## 2. Goals and non-goals

Goals:

- No device or bridge path may silently substitute, downgrade, or ignore an
  explicit planner decision; unsupported or ineligible combinations fail with a
  precise diagnostic (AGENTS.md section 5.8).
- The C++ validators are the single authority for pointer, offset, span,
  alignment, and writability, and they validate every op field a dispatcher
  reads.
- A GPU test skips only when no usable device is present, never on a model-open,
  allocation, upload, or ABI failure (AGENTS.md section 11.1).
- The verification gate cannot pass with the gfx1151 measured feature paths
  compiled out.
- `engine/gpu/core` owns the session scaffolding both architectures share, and
  the two architecture packages differ only where the architectures differ.
- Go resolves every measured route, tile, split, order, and kernel-variant
  parameter and writes it into the plan; C++ dispatch executes explicit
  parameters only.
- `ops.def` is the authority for op parameter meaning, buffer-slot roles, and
  per-op flags, and the generated metadata is consumed by the builders and the
  validators rather than only by tests and documentation.
- Additive ABI changes do not require an ABI version bump, and the exported
  surface contains only entry points production uses.
- Device-side packed-weight layout and codebook tables are generated from, or
  statically checked against, the single sources that already exist.
- Serving exposes one configuration truth, one finish-reason and cancellation
  implementation, and one cancellation contract across plain and MTP paths.
- The CPU reference is an oracle with a defined, gated share surface, and the
  `qwen35` model layer has the validation, fixture, and snapshot coverage
  `qwen4exp` already has.

Non-goals:

- Changing any measured dispatch default, kernel algorithm, or tolerance.
- Reorganizing packages that already satisfy their dependency rules.
- Narrowing `serving.Backend.Allocator() *memory.Allocator` (still deferred).
- Adding opcodes, routes, or flags; this plan removes ambiguity about the ones
  that exist.

## 3. Findings inventory

Severity: **P0** hides a failure or produces silent wrong behavior, **P1** is
structural debt that keeps producing divergence, **P2** is efficiency,
maintainability, or governance.

### 3.1 Silent behavior, validation holes, and test integrity (P0)

| ID | Finding | Evidence at `8f179ea` | Phase |
| --- | --- | --- | --- |
| A1 | The MMQ `direct` plan field is silently disabled when the activation or weight pointer is not 16-byte aligned, so the planner's measured decision is not authoritative and performance varies with allocation. | `kernels/hip/gemm/mmq_gemm.hip:1821-1823`; the K-quant MMQ validator branch performs no alignment check and falls through to `YUUKA_OK` (`backend/hip/bridge/bridge_gemm.cpp:360-380`, `:436`) | 1 |
| A2 | `YUUKA_OP_FLAG_PREFILL_BLAS` is accepted at any prefix length and silently ignored below a hard-coded threshold, after the planner allocated the scratch span. | `backend/hip/bridge/bridge_attention.cpp:665`; validator accepts the flag unconditionally (`:210-246`) | 1 |
| A3 | `packed_value` and `decode_span4_i8` return zeros for a dtype they do not decode, and the grouped MoE path reaches the first through its default branch. | `kernels/hip/quant.cuh:363-364`, `:499-503`; `kernels/hip/moe/moe.hip:57-58` | 1 |
| A4 | Paged prefill attention still selects its kernel variant in C++ from `position`, and Go carries a second, differently-parameterized copy of the same rule. | `backend/hip/bridge/bridge_attention.cpp:688`; `kernels/hip/prefill/attention_wmma.hip:585`; `backend/hip/dispatch.go:583-616` | 1, 3 |
| A5 | `L2NORM` validates `heads*size` spans but never validates `n[2]`, which the dispatcher and kernel use as the row stride, so a non-Go ABI client can address outside the validated span. | `backend/hip/bridge/bridge_ops.cpp:128-147` vs `:300-308`; `kernels/hip/ops/norm.hip:115-128`; `ops.def` names the field `stride` | 1 |
| A6 | Most dispatch families never check `hipGetLastError`, so a mid-plan launch failure is reported without op identity after the remaining ops were submitted; two launchers discard a HIP return value. | zero `hipGetLastError` in `bridge_attention.cpp`, `bridge_batch.cpp`, `bridge_gemv.cpp`, `bridge_hc.cpp`, `bridge_ops.cpp`; only `bridge.cpp`, `bridge_gemm.cpp`, `bridge_moe.cpp` check; `kernels/hip/gemm/mmq_gemm.hip:785-790`, `kernels/hip/moe/moe_mmq.hip:1166-1173` | 1 |
| A7 | About 20 opcodes pass `f[]` values (`eps`, `scale`, `rope_base`, `q_scale`) to kernels with no finiteness or range check in either language. | only three validators read `op.f[]` (`bridge_hc.cpp`, `bridge_gemm.cpp`) | 1 |
| A8 | `qwen35` GPU tests skip on any model-open error, so a weight-upload, allocation, dtype, or ABI regression becomes a green skip. | 35 `t.Skipf("HIP runtime unavailable: %v", err)` sites in `engine/gpu/qwen35/*_test.go` (for example `engine/gpu/qwen35/fixture_test.go:52`) against 2 uses of the device probe; `qwen4exp` fails with `qwen4OK` | 1 |
| A9 | The build gate can pass with all six gfx1151 feature macros compiled out: CMake warns instead of failing, the gate does not pin the architecture, and the smoke test derives its expectation from a compile definition set from the same CMake variable plus the reported architecture string. | `CMakeLists.txt:58-95`; `scripts/check_clean_build.sh:82`; `tests/hip/abi_smoke.cpp:42-52` | 1 |
| A10 | `qwen35` accepts a block table from a foreign allocator, repeated page ids, and `position > 0` with no snapshot; `qwen4exp` rejects all three. | `engine/gpu/qwen35/session.go:52-125` vs `engine/gpu/qwen4exp/qwen4_session.go:100`, `:107-110`, `:131-140` | 1 |
| A11 | `qwen4exp` records sticky session failures in 88 inline assignments that disagree on what to synchronize (main stream only vs both streams), while `qwen35` centralizes the same contract in one helper. | `engine/gpu/qwen4exp/qwen4_mtp.go` (53 sites), `qwen4_session.go`, `qwen4_mtp_snapshot.go`, `qwen4_session_prefill.go`; `engine/gpu/qwen35/session.go:207-237` | 1, 2 |
| A12 | The server reports two different context sizes in one `/healthz` body because `NewManager` silently clamps the requested size to the pool capacity while the HTTP layer keeps the raw flag. | `serving/manager.go:83-86`; `internal/httpserver/server.go:48`, `:140`, `:150` | 1 |
| A13 | The `qwen35` HIP path passes the GGUF architecture name to a helper that tests for `gfx1151`, so its measured prefill recommendation never applies; the server hard-codes `gfx1151` for any HIP device. | `internal/modelload/hip.go:50` with `internal/modelload/prefill_chunk.go:66`; `cmd/yuuka-server/main.go:163-174` | 1 |

### 3.2 Shared GPU core and cross-architecture divergence (P1)

| ID | Finding | Evidence at `8f179ea` | Phase |
| --- | --- | --- | --- |
| B1 | `engine/gpu/core` holds 226 lines in four files; the previous plan assigned sticky failure handling, graph-capture state, plan-cache helpers, and snapshot/release scaffolding to it, and none of that landed, while `docs/architecture.md:1114-1126` describes the package as if it had. | `engine/gpu/core/*.go`; `docs/plans/architecture-improvements.md:411-414`; `engine/gpu/qwen35` 3168 and `engine/gpu/qwen4exp` 8791 production lines | 2 |
| B2 | The two architecture packages implement the same session scaffolding in about 17 areas (session lifecycle, state gate, graph capture and replay, snapshot/restore, prefill resize, prefill chunk loop, weight binding and validation, activation and pool sizing, prefill buffer specs, MoE prefill and decode plumbing, page copy, block-table bind, plan cache, runtime wrapper). | `engine/gpu/qwen35/{session,model,runtime,validate,plan_*}.go` and `engine/gpu/qwen4exp/{qwen4_session,qwen4_session_prefill,qwen4_prefill,qwen4_model,qwen4_validate,qwen4_runtime,plan_qwen4exp*}.go` | 2 |
| B3 | Graph policy diverges: `qwen35` disables capture permanently after one failure and exposes no diagnostics; `qwen4exp` has a retry budget, an `ErrUnsupported` permanent-disable path, re-arm on reset, and `GraphDiagnostics`. | `engine/gpu/qwen35/session.go:428-506` vs `engine/gpu/qwen4exp/qwen4_session.go:330-475` | 2 |
| B4 | Plan caches diverge: `qwen35` keys by rows only and keeps a second single-slot cache for all-logits plans; `qwen4exp` uses a `{Mode, Slot, Rows, MTP}` key plus an isolated diagnostic map. | `engine/gpu/qwen35/session.go:32-35`, `:381-406` vs `engine/gpu/qwen4exp/qwen4_plan_key.go`, `engine/gpu/qwen4exp/qwen4_session_prefill.go:91-177` | 2 |
| B5 | `qwen35` has no device-memory admission and uploads each weight with one unbounded copy, while `qwen4exp` gates the footprint before allocation and uploads through a bounded staging buffer. | `engine/gpu/qwen35/model.go:300-316` vs `engine/gpu/qwen4exp/qwen4_model.go:505-527`, `:601-618`, `:646-710` | 2 |
| B6 | `qwen35` keeps plan-build state on the shared model (`int8Act`, `int8ActWidth`) instead of threading a build context, the pattern `qwen4exp` already replaced for its own plan mode. | `engine/gpu/qwen35/model.go:185-190`, `engine/gpu/qwen35/plan_matmul.go:64`, `:159-178` vs `engine/gpu/qwen4exp/qwen4_plan_key.go:45-55` | 2 |
| B7 | `qwen35`'s runtime asserts only `engine.Runtime` although it implements `SpeculativeRuntime`; a signature drift would silently degrade to prompt-lookup drafting. | `engine/gpu/qwen35/runtime.go:238` vs `engine/gpu/qwen4exp/qwen4_runtime.go:48-51`; `engine/speculative.go:77` | 1 |
| B8 | Test helpers are duplicated across the two packages, including a `qwen4`-prefixed production function copied verbatim into a `qwen35` test file. | `engine/gpu/qwen35/decode_profile_test.go:282` and `engine/gpu/qwen4exp/qwen4_mtp_profile.go:49`; `test_helpers_test.go` in both packages | 2 |
| B9 | `core` leaks an architecture-specific constant, and the default prefill chunk is defined twice. | `engine/gpu/core/options.go:18-23`; `internal/modelload/prefill_chunk.go:14` | 2 |
| B10 | `qwen35` runtime state is partly dead and partly unsynchronized: `Runtime.prefillRows` is written and never read, and its write reads the model field outside the model lock. | `engine/gpu/qwen35/runtime.go:26`, `:104`, `:127`; `engine/gpu/qwen35/model.go:532` | 2 |

### 3.3 Planner ownership, schema authority, and the builder surface (P1)

| ID | Finding | Evidence at `8f179ea` | Phase |
| --- | --- | --- | --- |
| C1 | Three further dispatch decisions resolve in C++: `GEMM` path `AUTO`, the FP32 router tile and grid order (`u[2] == 0` means "measured"), and the wide-F16 channel-tile and thread defaults (`0` means "default"). | `backend/hip/bridge/bridge_gemm.cpp:568-571`, `:655-673`; `kernels/hip/gemm/gemm.hip:46`, `:132`, `:455-459`; `kernels/hip/gemm/wmma_gemm.hip:1663`, `:1672` | 3 |
| C2 | A model-coordinate special case is compiled into a launcher (2560x9216 at exactly 512 rows, with a hard-coded Q4_K stride) and disagrees with the Go measured table, which does not bound rows. | `kernels/hip/gemm/mmq_gemm.hip:42-55`, `:1827` vs `backend/hip/route_policy.go:176` | 3 |
| C3 | The generated field schema is descriptive: 244 generated field-index constants exist and 21 are referenced outside the generated file; `OpParamSchemaFor` is used only by tests; 23 route rows have 15 field-schema rows, and a route without one silently inherits the base schema. | `backend/hip/opinfo_gen.go`; `backend/hip/opinfo.go:177-214`; `backend/hip/bridge/ops.def`; `tests/opbindings/ops_def_test.go:300-341` | 3 |
| C4 | Buffer slots beyond the first three and the per-op flag bits have no schema at all, although builders pass fixed-size offset arrays with `nil` placeholders to reach them. | `backend/hip/opinfo.go:70`; `engine/gpu/qwen35` and `engine/gpu/qwen4exp` builders using `offsets [6..9]uint64`; `backend/hip/bridge/yuuka_types.h:57-196` | 3 |
| C5 | The plan-builder API encodes variants in function names: 142 exported `Add*` methods, up to 20 positional parameters, 23 one-line `*At` wrappers, 10 typed `Args` builders, and 6 builders that still take `offsets [N]uint64`. | `backend/hip/hip_plan*.go` (`hip_plan_gemv.go` 40, `hip_plan_moe.go` 37, `hip_plan_norm.go` 21, `hip_plan_hc.go` 18, `hip_plan_attention.go` 18, `hip_plan_ple_qsa.go` 6) | 3 |
| C6 | Shape, span, dtype, and layout rules are written twice, in Go pre-checks and C++ validators, including the tiled-Q8 layout constants, KV row bytes, the wide-F16 dtype set, GEMM shape rules, and row caps. | `backend/hip/q8_tiled.go:13-33` vs `backend/hip/bridge/yuuka_types.h:203-224`; `backend/hip/hip_plan_attention.go:170-184` vs `backend/hip/bridge/bridge_common.cpp:106-122`; `backend/hip/hip_plan_gemv.go:271-375` vs `backend/hip/bridge/bridge_gemm.cpp:145-250` | 3 |
| C7 | Every submission validates bound buffers on both sides, and the Go plan keeps a per-op shadow record larger than the native op for diagnostics only. | `backend/hip/hip_plan.go:99-123`, `:160-167`, `:306`; `backend/hip/bridge/bridge.cpp:199-213` | 3 |
| C8 | Handle locks are held across device waits in `Stream.Synchronize`, `Event.Wait`, and `Device.Alloc`. | `backend/hip/hip_device.go:183-197`, `:429-439`, `:488-498` | 3 |
| C9 | `route_policy.go` mixes a table with full measurement provenance and bare threshold predicates with none. | `backend/hip/route_policy.go:145-148` vs `:226-305` | 5 |
| C10 | The shared hyper-connection builder writes the full `(hidden, streams, rows)` triple for every HC opcode, so `HC_SCALE_SILU` carries two `n[]` slots its schema does not declare. The dispatcher never reads them and no check detects the mismatch. | `backend/hip/hip_plan_hc.go:437-466`; `backend/hip/bridge/ops.def:97`; `backend/hip/bridge/bridge_hc.cpp:779-781`; pinned by `engine/gpu/qwen4exp/plan_schema_test.go` | 3 |
| C11 | Submission paths dereference stream and event handles with no lifetime guard, so a `Close` concurrent with a submission can free the native handle underneath it; only buffers are reference-counted natively. | `backend/hip/hip_device.go` (`Memset`, `CopyBuffer`, `SetDynamic`); `backend/hip/hip_plan.go` (`Execute`, `ExecuteParallel`, `executeProfiled`, `CaptureGraph`, `Graph.Replay`); `backend/hip/bridge/bridge_internal.h:43-60` | 3 |
| C12 | Six ABI routes have no `YUUKA_ROUTE_OP` row, so they silently inherit the base field schema, base roles, and base flags; their validators handle them with `if (op.route == ...)` inside a shared function. | `backend/hip/bridge/yuuka_hip.h` (`YUUKA_ROUTE_GEMM_F16_LEGACY`, `YUUKA_ROUTE_GDN_ROWSPLIT`, `YUUKA_ROUTE_HC_MIX_LEGACY`, `YUUKA_ROUTE_PREFILL_PAIR_WIDE`, `YUUKA_ROUTE_QSA_LEGACY`, `YUUKA_ROUTE_QSA_PIPE_UNSPLIT`); `backend/hip/bridge/bridge_batch.cpp:165-200`, `bridge_hc.cpp:97`; `ops.def` has 22 route rows | 3, 4 |

### 3.4 ABI surface and versioning (P1, P2)

| ID | Finding | Evidence at `8f179ea` | Phase |
| --- | --- | --- | --- |
| D1 | The ABI version is used as a feature version: the changelog records 35 versions (17 to 54) and 107 commits touched the header, many for additive flag, route, or opcode changes that a startup version check then rejects. | `backend/hip/bridge/yuuka_hip.h:15`; `docs/abi-changelog.md`; `git log -- backend/hip/bridge/yuuka_hip.h` | 4 |
| D2 | Twelve exported single-op entry points have no Go caller; they bypass the plan path, hard-code policy values, and are exercised only by native tests and sweeps. | `backend/hip/bridge/bridge.cpp:1461-1753`; no `C.yuuka_gemv`/`yuuka_gemm`/`yuuka_lm_head`/... reference in any `.go` file | 4 |
| D3 | Native tests therefore validate a different execution path than production for several opcodes, and no native test covers some plan opcodes and flags. | `tests/hip/*.cpp` use the direct entry points; `tests/opbindings/opbindings_test.go` covers one opcode exception | 4 |
| D4 | Only `yuuka_buffer` tracks a released state natively; device, stream, event, plan, and graph destructors delete the handle with no double-close detection, and two buffer getters read the flag without synchronization. | `backend/hip/bridge/bridge.cpp:1045-1050`, `:1118-1130`, `:1154-1198`, `:1235-1248`, `:1809-1829`, `:1853-1882` | 4 |
| D5 | Four `static inline` layout helpers live in the public header, so Go and the library compile independent copies with no version signal. | `backend/hip/bridge/yuuka_hip.h:335-444`; `backend/hip/hip_plan_moe.go:56-85` | 4 |
| D6 | `Plan.check` inserts buffers into the plan's bound set before native validation, so a rejected op still binds them. | `backend/hip/hip_plan.go:150-155` | 4 |
| D7 | An integer is smuggled through `f[2]` and a split count through flag bits because the op record has no spare integer slot. | `backend/hip/bridge/bridge_gemm.cpp:40-54`; `backend/hip/bridge/bridge_attention.cpp:693-694` | 4 |
| D8 | The bridge has unreachable returns and machine-edit indentation artifacts that the warning set does not catch. | `backend/hip/bridge/bridge_hc.cpp:698-699`; `CMakeLists.txt:37` | 4, 8 |

### 3.5 Device-side single sources and kernel duplication (P1, P2)

| ID | Finding | Evidence at `8f179ea` | Phase |
| --- | --- | --- | --- |
| E1 | At least six hand-written packed-row byte tables exist on the device side, none generated from or checked against `quant_traits.def`, while the host validator uses the trait table to accept spans. | `kernels/hip/quant.cuh:509-531`; `kernels/hip/gemm/dequant.hip:13-41`; `kernels/hip/gemv/gemv_quant.hip:208-221`; `kernels/hip/gemm/mmq_tile.cuh:115-125`; `kernels/hip/gemm/mmq_gemm.hip:53`; `kernels/hip/moe/moe.hip:39-60`; `kernels/hip/moe/moe_mmq.hip:93-100` | 5 |
| E2 | K-quant and IQ span decoding is reimplemented across seven files, including a function whose own comment states it restates a shared helper. | `kernels/hip/moe/moe_f16.hip:1107-1123` vs `kernels/hip/quant.cuh:5-14`; `gemv/gemv_quant.hip`, `gemm/wmma_gemm.hip`, `gemm/dequant.hip`, `gemm/mmq_tile.cuh`, `gemm/mmq_gemm.hip`, `moe/moe_f16.hip`, `moe/moe_mmq.hip` | 5 |
| E3 | The IQ codebook tables are compiled into every including translation unit, and a third copy lives in the native test oracle outside the parity test's coverage. | `kernels/hip/iq_decode.cuh` included by five `.hip` files; `tests/hip/host_ref.h:226`; `tensor/iq_device_tables_test.go:106-157` | 5 |
| E4 | `tensor/iq_tables.go` declares itself generated but the repository contains no generator, no `--check` mode, and no upstream commit pin. | `tensor/iq_tables.go:1-7`; `scripts/` contains only `gen_opinfo.py` and `gen_quant_traits.py` | 5 |
| E5 | The native oracle is fragmented: 17 of 32 test translation units do not include `host_ref.h`, and three independent IQ4 reference dot products exist. | `tests/hip/*.cpp`; `tests/hip/prefill_fixture.h:32`; `tests/hip/gemv_test.cpp:30`; `tests/hip/host_ref.h` | 5 |
| E6 | The native sweeps print a hard-coded device name and record no device, driver, or clock metadata, although their output feeds the measured tables. | `bench/hip/moe_sweep.cpp:399`; no `yuuka_device_info_get` call in `bench/hip/*.cpp` | 5 |

### 3.6 Serving, scheduler, and configuration (P1, P2)

| ID | Finding | Evidence at `8f179ea` | Phase |
| --- | --- | --- | --- |
| F1 | Token emission is unified, but finish classification, cancellation, TTFT, and partial-result assembly still exist in four generation loops, with three finish-reason vocabularies, and the manager overwrites a finish reason the task already produced. | `engine/engine.go:215-292`; `engine/speculative.go:127-370`; `serving/task.go:138-495`; `serving/manager.go:352`; `scheduler/scheduler.go:492`, `:638` | 6 |
| F2 | `serving.Sequence.Prefill` and `Decode` take no context while `MTPDecodeCycle` does, so cancellation is observed only between steps and the contract is inconsistent inside one interface family. | `serving/types.go:32-43`, `:63` | 6 |
| F3 | The prefix cache scans every entry linearly on lookup and uses its hash index only on insert. | `memory/prefix.go:169-211`; `entryKey` map at `:43-46`, `:68` | 6 |
| F4 | The allocator's evictor is a single, silently replaceable callback that cannot be cleared, and its doc comment describes a return value the function does not have. | `memory/memory.go:79-83`; `memory/prefix.go:91` | 6 |
| F5 | The admission ledger reserves against the total pool and ignores blocks held by the prefix cache, so admission succeeds and the block table fails later. | `serving/manager.go:364-388`, `:424-429` | 6 |
| F6 | Every prefix hit serializes and deserializes the full logit vector, and one of the two serializations is dead because its task can never report a cacheable prefix. | `serving/task.go:142-148`, `:299-310`, `:534-563`; `serving/manager.go:470` | 6 |
| F7 | `Scheduler.Metrics` sorts two latency buffers while holding the scheduler lock, and both health and metrics endpoints call it. | `scheduler/metrics.go:99-152`; `internal/httpserver/server.go:134`, `:161` | 6 |
| F8 | The scheduler hot loop takes the mutex several times per task step and builds a step record no production caller consumes. | `scheduler/scheduler.go:674-756`; `OnStep` set only in tests | 6 |
| F9 | `serving.Backend` exposes block size twice (its own method and the allocator's), and the manager mixes both in one computation. | `serving/types.go:88-101`; `serving/manager.go:79-83`, `:237`, `:471` | 6 |
| F10 | The HTTP layer interprets a backend-specific effective-config key to build a metrics label. | `internal/httpserver/server.go:100-108`; producer `engine/gpu/qwen4exp/env_options.go:42` | 6 |
| F11 | `internal/config`'s classification surface has no production caller, one class is permanently empty, and one dead parameter remains. | `internal/config/config.go:20-70`, `:146-216`; `engine/gpu/qwen4exp/env_options.go:26` | 6 |
| F12 | The CLI and the server duplicate flags, file hashing, shard parsing, NPU probing, and context validation, and the chunk flag is spelled differently. | `cmd/yuuka/main.go:89-117`, `:235-284`, `:376-394` vs `cmd/yuuka-server/main.go:36-66`, `:75-79`, `:122-127`, `:359-370`; `cmd/yuuka-server/backend.go:12-36` | 6 |
| F13 | A doc comment is attached to the wrong declaration, leaving one exported interface undocumented. | `serving/types.go:15-26` | 6 |

### 3.7 Oracle independence and model-layer parity (P1)

| ID | Finding | Evidence at `8f179ea` | Phase |
| --- | --- | --- | --- |
| G1 | The CPU reference shares the loader, the scalar dequantizer, and the CPU math with production, and `model/*/ref` is the CPU production path, so a loader or math bug produces identical wrong numbers on both sides of every comparison. | `model/qwen35/ref/*.go`, `model/qwen4exp/ref/*.go`; `engine/cpu/runtime.go`; `serving/cpu/*.go`; `tensor/quant` | 7 |
| G2 | No gate or document defines which shared helpers an oracle may use; the boundary gate does not cover `model/*/ref`. | `tests/kernelpolicy/policy_gate_test.go:93-275` | 7 |
| G3 | `qwen35`, the declared first target, has no default-on numeric oracle: its default tests assert finiteness and reset determinism only, and its numeric checks are environment-gated with a loose tolerance. | `model/qwen35/ref/fixture_test.go:56-79`; `model/qwen35/ref/integration_test.go:78-137` | 7 |
| G4 | The `qwen35` fixture is F32-only, so the quantized load path, the quantized CPU matmul, and every dtype-dependent GPU route are untested for that architecture. | `tests/fixture/fixture.go:215`, `:228`, `:250` | 7 |
| G5 | `qwen35` snapshot encoding exists twice (CPU state and GPU session) with no magic, version, component table, or cross-path test, while `qwen4exp` has a shared codec. | `model/qwen35/ref/state.go:173-225`; `engine/gpu/qwen35/session.go:509-587`; `model/qwen4exp/snapshot.go:12-127` | 7 |
| G6 | `qwen35` load validation is weaker than `qwen4exp`: `loadF32` checks dtype and byte count but not shape, vectors must be F32, and duplicate binding names are skipped silently. | `model/qwen35/load.go:235-241`, `:354-374` vs `model/qwen4exp/load.go:326`, `:430-455`, `model/qwen4exp/bindings.go:27-44` | 7 |
| G7 | The GGUF reader contains a model-specific auxiliary-shard policy for one named tensor, and the model layer duplicates the name. | `gguf/reader.go:545-549`, `:703-781`; `model/qwen4exp/load.go:14` | 7 |
| G8 | Reader-owned byte views stay valid-looking after `Close` unmaps them; the ownership rule is prose only. | `gguf/reader.go:817-830`; `internal/modelload/model.go:24-26`, `:81-85` | 7 |
| G9 | The vocabulary array is materialized three times per model open and counted by full copy in both loaders. | `gguf/metadata.go:63-72`; `tokenizer/bpe.go:89`, `:131`; `model/qwen35/config.go:165-172`; `model/qwen4exp/config.go:236-241` | 7 |
| G10 | Config parsing diverges between the two architectures on shared metadata (RoPE scaling normalization, RoPE sections, integer range policy, expert-width uniformity). | `model/qwen35/config.go:65-273` vs `model/qwen4exp/config.go:89-341` | 7 |
| G11 | The BPE merge path has no default-on coverage because every fixture vocabulary has an empty merge table, and the stream decoder's two replacement paths disagree on replacement counts. | `tests/fixture/fixture.go:365`; `tokenizer/bpe.go:389-419`; `tokenizer/stream/stream.go:22-54` | 7 |

### 3.8 Documentation, gates, and build hygiene (P2)

| ID | Finding | Evidence at `8f179ea` | Phase |
| --- | --- | --- | --- |
| H1 | The completed improvement plan is still indexed as an active plan, and no plan carries a status field. | `docs/README.md` module indexes; `docs/plans/architecture-improvements.md` | 8 |
| H2 | `docs/architecture.md` describes `core` ownership in a way that hides the gap against the previous plan's requirement. | `docs/architecture.md:1114-1126` vs `docs/plans/architecture-improvements.md:411-414` | 8 |
| H3 | `docs/kernels.md` states that launchers contain no model-coordinate special cases and that `position` never selects a kernel variant; both statements are false at `8f179ea`. | `docs/kernels.md` ABI-54 ownership section vs `kernels/hip/gemm/mmq_gemm.hip:42-55` and `backend/hip/bridge/bridge_attention.cpp:688` | 8 (after 1 and 3) |
| H4 | The static boundary gate covers `engine`, `serving`, `internal/httpserver`, and the GPU packages, but not `scheduler`, `memory`, `internal/modelload`, `cmd`, or `model/*/ref`, and the `serving` forbidden set omits `backend/`. | `tests/kernelpolicy/policy_gate_test.go:195-207` | 8 |
| H5 | The policy gate that guards planner ownership is a name denylist of removed helpers, so a renamed or new native policy table passes. | `tests/kernelpolicy/policy_gate_test.go:354-392` | 8 |
| H6 | The library is one shared target, so a change to a widely included header recompiles most of it, and the gate has no unreachable-code check. | `CMakeLists.txt:96-127`; `quant.cuh` is included by 18 files under `kernels/hip` | 8 |
| H7 | Two test-only native targets compile kernel sources outside the library, so they validate a differently compiled copy. | `CMakeLists.txt:218-223`, `:314-328` | 8 |

## 4. Cross-cutting rules

- Correctness before structure. Every phase starts by pinning current behavior
  with existing tests and adds characterization tests where behavior is subtle.
- Keep plans, op fields, and numeric results identical unless a work item says
  otherwise. A deliberate contract change (an ABI change, a new explicit plan
  field, a rejected combination that used to fall back) is called out in the
  work item and covered by a test.
- A device or bridge path must never keep a silent fallback to make a test pass.
  If a fallback is temporarily retained, it must be visible in the plan fields
  and reported by an error or a diagnostic, not hidden in a launcher.
- Update the owning design document in the same change as any interface,
  ownership, validation, configuration, or acceptance-contract change. Keep
  `docs/README.md` as the document index.
- All code comments, documentation, identifiers, error messages, and commit
  messages are in English. Commits are atomic and imperative.
- Run the canonical gate for every change: `scripts/check_clean_build.sh` for
  the Go and CPU tiers, and `scripts/check_clean_build.sh --hip` (or `--hip
  --quick` for a fast subset) when the change touches HIP code. That script is
  the single source of the command list; do not weaken it.
- Preserve and extend the static gates in `tests/kernelpolicy`,
  `tests/opbindings`, and `internal/config`, and the generator `--check` modes.
- A GPU test that cannot run on the current host is reported as skipped with
  the exact reason and does not count as passed. A claim that depends on
  gfx1151 numerical or timing verification requires running it on the
  reference hardware.
- No performance claim is made by this plan. Where a phase removes a silent
  downgrade, the change is verified for correctness and for plan-field parity,
  not for speed.

## 5. Phase 0: Baseline, re-verification, and characterization

Purpose: turn the review into a checked inventory before any code moves, and
capture the behavior that later phases must preserve.

Work items:

1. Re-verify every `file:line` reference in section 3 at the current HEAD.
   Record the ones that no longer reproduce, with the reason, and remove them
   from the plan in the same change. Qualify every reference that resolves only
   through a bare file name, so each one opens without guessing the package.
   Record the verification counts (references checked, resolved, qualified) in
   the working notes.
2. Record the current results of `scripts/check_clean_build.sh` and, when
   available, `scripts/check_clean_build.sh --hip`, including which tests
   skipped and why.
3. Record the package dependency snapshots for `./model/...`, `./engine/...`,
   `./backend/...`, `./serving/...`, `./scheduler`, `./memory`, and
   `./internal/...` with and without `-tags hip`.
4. Record the current exported ABI surface (entry-point names and their Go
   callers), the `ops.def` route and field-schema row counts, and the generated
   constant usage count, so phases 3 and 4 can be measured.
5. Add characterization tests for the behavior later phases must preserve, and
   only where no test exists today:
   - the plan fields each `qwen35` and `qwen4exp` builder writes for a
     representative shape, compared against the generated schema;
   - sticky-failure semantics: which operations clear it, which stream
     synchronization each failure path performs, and the error text;
   - graph capture and replay decisions for both architectures, including the
     retry and permanent-disable paths;
   - the admission and prefix-cache outcomes for a pool that the cache
     partially holds;
   - `engine` and `serving` finish reasons, cancellation, partial results, and
     timings for stop-on-first-token, stop-on-later-token, max-token boundary,
     cancellation before prefill, during decode, and after tokens were
     produced.
6. Add the missing default-on tests that later phases depend on and that can
   pass on the unmodified tree: a native plan-op test for at least one opcode
   that today has only direct-entry coverage (D3). The `qwen35`
   session-validation test for the three rejected combinations in A10 cannot
   pass before phase 1 item 9 adds the checks, so it is added there together
   with the checks instead of here.

Exit criteria: a checked inventory exists in the working notes or the pull
request description; the characterization tests pass on the unmodified tree; no
generated binaries, logs, or benchmark artifacts are committed.

Risks: low. This phase is read-only apart from new tests.

## 6. Phase 1: Silent behavior, validation holes, and test integrity

Purpose: remove the paths that hide failures, without changing any measured
default or any numeric result on the supported paths.

Work items:

1. **A1, MMQ direct alignment (Q1 decided).** Include the actual activation and
   weight offsets in the Go `direct` decision so the planner never requests
   `direct` for an unaligned span, make 16-byte alignment a precondition of
   `direct` in `yuuka_plan_add`, and delete the launcher's runtime alignment
   test so the plan field decides the route. Add a plan-validation test for the
   precondition and a parity test that the planner's decision is what executes.
2. **A2, prefill BLAS flag (Q2 decided).** Write the prefix threshold that
   selects the BLAS route into an explicit plan field from Go, compare against
   that field in the dispatcher instead of the hard-coded 2048, and expose the
   route a submission actually took through the existing diagnostics. No
   accepted flag may be ignored without the plan declaring the condition.
3. **A3, zero fallbacks (Q3 decided).** Close the templated decode paths with
   `static_assert` and replace the runtime-dtype default branches with a device
   trap. Close the accepted dtype set on the host from `quant_traits.def` in
   `yuuka_plan_add`. Add a native test that an unsupported dtype fails instead
   of producing zeros.
4. **A4, attention variant.** The planner resolves the paged-prefill WMMA
   route in `backend/hip/route_policy.go`: the geometry gate becomes the
   existing tiled flag, and the measured position thresholds travel in `f[1..3]`
   because the choice depends on the execution position while prefill plans are
   cached per chunk geometry. The validator reads the thresholds and requires a
   geometry the kernel covers whenever the flag is clear, dispatch compares the
   explicit fields against the execution position, and the launcher no longer
   falls back silently. Delete the duplicated Go predicate in `dispatch.go` and
   keep the route-policy helpers as the single Go source. Keep the decision
   identical for every shape the current rule accepts.
5. **A5, validator completeness.** Fix `L2NORM` to validate the stride it
   dispatches and to size the span the kernel actually addresses, and add a
   mechanical check that every `n[]`, `u[]`, and `f[]` slot a dispatcher reads
   is read by the validator for the same opcode and route. Apply a shared
   finiteness check to every `f[]` slot a dispatcher passes to a kernel (A7).
   The check deliberately does not constrain a value's range: epsilons and RoPE
   bases come from model metadata and may legitimately be zero, and a range
   check on a derived scale would preempt the more specific validation a caller
   needs to see. Existing native tests that built an op without a stride are
   updated to build a valid op.
6. **A6, launch status.** Observe the launch status once per operation, in the
   single place every execution path dispatches through, and name the failing
   operation from the `ops.def` base name plus its code and route. That covers
   the serial, parallel, profiled, graph-capture, and direct entry paths and
   stops the plan at the operation that could not launch instead of submitting
   the rest against an invalid state. Fix the prefill launcher that launched a
   kernel and then returned a constant success. Add
   `scripts/check_launch_status.py`, which reports a `hipError_t` launcher that
   returns success after a launch without observing `hipGetLastError()`. The
   discarded `hipFuncSetAttribute` results stay: a rejected attribute makes the
   following launch fail, and that failure is now attributed to its operation;
   converting those launchers to a status return is a separate refactor.
   Preserve the existing failure-closure behavior for parallel ranges and graph
   capture.
7. **A8, GPU test integrity.** Replace every skip-on-error site in
   `engine/gpu/qwen35` with a device probe before the call and a fatal
   assertion after it, matching the `qwen4exp` pattern. Add a static gate that
   rejects `t.Skip` on a model-open, allocation, or upload error in GPU
   packages.
8. **A9, architecture gate.** Make the CMake architecture check a hard error
   when the HIP target is enabled and `gfx1151` is absent, with an explicit
   opt-out for portable builds; have `scripts/check_clean_build.sh --hip` pass
   `-DCMAKE_HIP_ARCHITECTURES=gfx1151`; add a native test that asserts a
   feature-gated kernel is present without deriving the expectation from the
   CMake variable.
9. **A10, session validation parity.** Add the allocator-identity, page-range,
   page-uniqueness, and `position > 0` requires-state checks to `qwen35`
   `NewSession`, with a default-on test that asserts each rejected combination
   (the test phase 0 could not add). Keep the accepted inputs unchanged.
10. **A11, sticky failure.** Introduce one package-local helper in `qwen4exp`
    that records a sticky failure and always synchronizes both the main and the
    side stream, migrate all 88 sites, and normalize the guard messages. Add a
    test that a failure with side-stream work in flight leaves no in-flight
    work before the error returns.
11. **A12, one configuration truth (Q4 decided).** Make the HTTP layer read
    context size, vocabulary size, backend, and graph mode from the manager,
    and make `NewManager` return an error when an explicitly requested context
    size exceeds the pool capacity while keeping `<= 0` as "use the pool
    capacity". Add a test with a pool smaller than the requested context.
12. **A13, device architecture.** Pass the opened runtime's device architecture
    to the `qwen35` recommendation helper, and have the server resolve the
    architecture from the device the backend will open (a probe before backend
    construction, because the chunk must be known before the backend exists)
    instead of a literal. Add a test that the recommendation applies on a
    `gfx1151` string and not on a GGUF architecture name.
13. **B7, interface assertion.** Add the missing compile-time
    `engine.SpeculativeRuntime` assertion to the `qwen35` runtime.

Verification:

- `scripts/check_clean_build.sh`
- `scripts/check_clean_build.sh --hip --quick`, and the full `--hip` tier when
  the reference host is available
- Targeted: `go test ./backend/hip/... ./engine/... ./serving/... ./internal/...`
  and `ctest --test-dir build --output-on-failure`
- `python3 scripts/check_doc_consistency.py`

Exit criteria: no device or bridge path silently substitutes, downgrades, or
ignores a planner decision; the validators check every field the dispatchers
read; no GPU test skips on a model-open, allocation, or upload failure; the gate
cannot pass with the measured feature paths compiled out; the two
architectures enforce the same session preconditions; `/healthz` reports one
context size.

Risks: medium. Items 1 to 4 can turn a previously accepted plan into a
rejected one, and item 6 changes error text and timing on failure paths. Land
them as separate commits with the characterization tests from phase 0, and
record any newly rejected combination in the owning document.

## 7. Phase 2: Finish the shared GPU core

Purpose: make `engine/gpu/core` own the scaffolding both architectures share, so
that the two packages differ only where the architectures differ.

Current state: `core` holds options, buffer and plan cleanup helpers, stream
synchronization, and matrix capability checks (B1). Everything else in B2 to
B10 is implemented twice.

Work items:

1. Move the sticky-failure contract into `core` as one small type that records
   a failure with an injected synchronization function, exposes the ready and
   open checks, and clears on reset or restore. Migrate `qwen35` and
   `qwen4exp` to it; delete the phase-1 package-local helper.
   Landed as `core.SessionGate`, which owns the closed state as well, so the
   ready and open checks are one type's methods. Both package-local helpers are
   gone; `qwen4exp` records every failure through `Fail`, which synchronizes
   both streams, and `qwen35` uses `Record` only where its own cleanup already
   synchronized. The static gate now covers both packages: a local sticky field,
   a direct assignment, a package-local recording helper, or - for `qwen4exp` -
   a recording without synchronization fails the build.
2. Move the graph capture and replay state machine into `core` as a policy
   value with a retry budget, a permanent-disable path for
   `hip.ErrUnsupported`, a re-arm rule, and diagnostics (B3). `qwen35` keeps its
   current behavior by configuration (no retries) and gains the diagnostics
   accessor; `qwen4exp` keeps its current budget.
   Landed as `core.GraphPolicy`: it owns the capture decision, the capture and
   replay transitions, the retry budget, the permanent disable for
   `hip.ErrUnsupported`, the re-arm rule, and the diagnostics, while the
   sessions keep the plan, the streams, the dynamic buffer, and the replay
   itself. `qwen35` configures one attempt and no re-arm and gains
   `GraphDiagnostics`; `qwen4exp` keeps its one-retry budget and re-arm. Two
   deliberate exceptions: the `qwen4exp` MTP draft graph keeps its own
   single-attempt state because it owns a graph and a plan as one unit (it reads
   the policy's enable flag), and `ShouldCapture` additionally requires that no
   graph is installed, a condition the previous predicate implied through
   `graphTried`.
3. Move the plan cache into `core` as a generic cache keyed by a caller type,
   with generation-based invalidation, close-all, and an isolated diagnostic
   variant (B4). `qwen35` adopts the structured key.
   Landed as `core.PlanCache[K]` plus `core.PlanCacheSet[K, D]`: generation-based
   invalidation, close-all, get-or-build, and an isolated diagnostic cache under
   the same generation. `qwen35` adopts the structured key `{Mode, Rows}`, so
   its all-logits plan is an ordinary cache entry instead of a second
   single-slot cache and plans for several speculative row counts coexist until
   the generation advances or the session closes; `qwen4exp` keeps its
   `{Mode, Slot, Rows, MTP}` key and its diagnostic key. The first `Sync` adopts
   the generation and drops anything cached before the cache had a baseline,
   which no session path can reach because every build syncs first. The op
   fields of every plan are unchanged; only `qwen35`'s cache key changed.
4. Add one `core` helper that binds a page table: it validates allocator
   identity, page range, and uniqueness, allocates the id buffer, and uploads
   it. Both `NewSession` implementations call it.
   Landed as `core.BindPageTable` plus `core.PageBlocksForCapacity`. The helper
   owns the id buffer until it returns without error and closes it on any
   failure, so no caller releases a partial binding. Three consequences:
   `qwen4exp` now rejects a table that maps fewer pages than the capacity needs
   instead of indexing past its block list, the two architectures report the
   same rejection text for a foreign allocator or a repeated page, and the
   allocator check now runs after each package's own capacity and position
   checks, so a doubly invalid request reports the capacity error.
5. Add `core` helpers for allocation-with-rollback over a `BufferSpec` list and
   for the atomic resize sequence (allocate, synchronize, swap, bump the
   generation, close the old set). Migrate both prefill workspaces.
   Landed as `core.AllocSpecs` and `core.WorkspaceSwap`. `AllocSpecs` allocates
   in spec order, releases everything it allocated on the first failure, and
   clears the targets it wrote, so a partial workspace can never be mistaken
   for a live one. `WorkspaceSwap` fixes the sequence - synchronize, install
   (which makes the new set live and advances the plan generation), then close
   the replaced set - and reports a close failure after a successful swap as a
   committed resize with a cleanup error, because the new workspace is already
   live. `qwen4exp`'s separate logits buffer rides along as an extra buffer;
   its usage accounting and resize admission stay in the architecture package.
6. Add `core` memory admission and bounded upload: a host-available reader, a
   budget check with the existing reserve policy, and a chunked upload through
   a reusable staging buffer (B5). `qwen35` opts in; `qwen4exp` keeps its richer
   accounting on top.
   Landed as `core.HostMemAvailable`, `core.ReserveBytes`, `core.CheckFootprint`,
   and `core.Uploader`. `qwen4exp` keeps its usage breakdown and its incremental
   resize admission, and formats its own rejection from the shared check, so its
   admission messages are unchanged. `qwen35` opts in: its activation, pool, and
   prefill sizes became pure spec tables that admission sums before any
   allocation, and its weights upload through the bounded uploader, so an
   oversized pool now fails with its budget instead of an allocation error after
   the upload. The `qwen35`-level staged-upload test moved with the chunk loop:
   the loop itself is covered in `core`, and the package test pins the
   model-level property.
7. Replace `qwen35`'s mutable plan-build fields with an explicit build context
   threaded through the plan builders, as `qwen4exp` already does (B6).
   Landed as `qwen35.planBuildContext`, created once per decode plan build and
   threaded through the layer helpers and the decode matmul builders; the two
   mutable model fields are gone. A new default-on test pins that a second build
   starts clean, that a matvec on an unprepared row still fails, and that a
   different row in the same build is not mistaken for the prepared one.
8. Create one internal GPU test-helper package owning the device probe, the
   fatal assertion, and the shared comparison and benchmark-text helpers (B8);
   shrink both packages' local helpers to architecture-specific fixtures.
   Landed as `engine/gpu/internal/gputest` (`RequireHIP`, `OK`, `BenchmarkText`,
   `MaxDiff`, `Top1`, `Argmax`) plus `core.ProfileLeafName`, which replaces the
   production helper that had been copied verbatim into a `qwen35` test file.
   Two consequences: `qwen4exp`'s probe now runs once per process instead of
   opening a device per test, and both packages keep their existing
   `*OK`/`*RequireHIP` names as one-line delegations so their ~700 call sites
   stay stable - the implementations, not the names, were the duplication.
9. Fix the small divergences (B9, B10): remove the architecture-specific
   constant from `core`, define the default prefill chunk once, remove the dead
   `qwen35` runtime field and take the model field under its lock, align the
   decode-step accounting that gates graph capture, and align nil-receiver
   guards.
   Landed: the `qwen35` chunk cap left `core` (`qwen4exp`'s test compares
   against the literal 4096 with a comment, because the two packages may not
   import each other); the default chunk is defined once in the new pure-Go
   `internal/prefill` package, which the loader helpers, the CLI, the server,
   and `core` all read; `qwen35`'s dead `Runtime.prefillRows` field and its
   unsynchronized model read are gone, replaced by a locked
   `Model.PrefillChunk()`; a `qwen35` decode step counts only after it advanced,
   as in `qwen4exp`; and `qwen4exp`'s public entry points reject a nil receiver
   with an error instead of panicking, which a new test pins on both
   architectures.
10. Update `docs/architecture.md` section 11 to describe what `core` owns after
    this phase, and record any item that is deliberately not shared.
    Done: section 11 now lists the shared components as one list, states the
    common session surface (including the nil-receiver contract), and records
    the five items that stay architecture-specific with the reason for each.

Verification:

- `scripts/check_clean_build.sh`, then `scripts/check_clean_build.sh --hip`
- Plan-parity check: for representative shapes, the op fields and plan keys
  produced before and after the phase are identical (snapshot from phase 0)
- `go test -race -tags hip ./engine/gpu/...` on the reference host

Exit criteria: `core` owns sticky failure, graph policy, plan cache, page-table
binding, allocation rollback, atomic resize, and memory admission; neither
architecture package re-implements them; plan fields and numeric results are
unchanged; the two architectures expose the same session and diagnostics
surface.

Risks: medium-high mechanical churn with low semantic risk. Land per component
(helper, then `qwen35` migration, then `qwen4exp` migration) and keep behavior
changes out of the move commits.

## 8. Phase 3: Planner ownership and schema authority

Purpose: make Go the only resolver of measured decisions and make the generated
schema the contract the builders and validators use.

Work items:

1. **C1, remaining dispatch decisions.** Resolve the `GEMM` path, the FP32
   router tile and grid order, and the wide-F16 channel tile and thread count in
   Go, write them as explicit fields, and reject the "auto" and "default"
   sentinels in `yuuka_plan_add` for the migrated fields. Keep the resolved
   values identical to today's behavior for every shape the planners emit.
   The `GEMM` path landed as ABI 55: `u[1]` may no longer be
   `YUUKA_GEMM_PATH_AUTO`, `yuuka_plan_add` rejects it, and the host resolves
   the path through `SelectGemmPath` (native F32 for F32 weights, native BF16
   for BF16 weights, WMMA otherwise) into the new explicit
   `YUUKA_GEMM_PATH_F32`/`YUUKA_GEMM_PATH_BF16` values. The dispatch executes
   the named implementation instead of resolving a dtype default, and the
   legacy FP32 router flag now requires the F32 path, which is the only
   implementation that reads it.
   The FP32 router kernel form landed as ABI 56: `u[2]` is the explicit scalar,
   64x64 row-first, 64x64 column-first, or wide-104 form, `yuuka_plan_add`
   rejects 0 and enforces the router cell, its row bounds, and the 16-byte
   alignment of the tile forms, and the host resolves the form through
   `SelectF32RouterSchedule`. A path that does not read `u[2]`/`u[3]` now
   requires them to be zero.
   The wide-F16 channel tile and thread count landed as ABI 57: `u[2]` and
   `u[3]` are explicit per variant - 128 or 256 channels with 512 or 256 threads
   on the plain F16-activation form, exactly 128/256 on the FP32-activation
   reference form, 256/512 on the fused SSM convolution, 0/0 on the attention
   norm/RoPE epilogue, and capacity/pool dtype on the attention KV-store
   epilogue - `yuuka_plan_add` rejects every other value, and the host resolves
   a zero request through `SelectWideF16Tile` and `SelectWideF16Threads`. All
   three C1 decisions are now explicit plan fields.
2. **C2, model coordinates in a launcher.** Move the fixed-shape eligibility
   predicate for the direct MMQ cell into `route_policy.go` and pass it as an
   explicit plan field, or delete the fixed-shape instantiation if the generic
   direct tile is within measurement noise (section 16, Q5). Remove the
   hard-coded stride with the table from work item E1.
   Landed by deletion. The predicate was already resolved by Go and passed as
   `n[3]`/`u[2]`/`u[3]`, so no launcher kept a model coordinate; the Q5
   measurement on gfx1151 (2026-12-30, tree `6dcf4f5`, Q4_K 2560->9216 at M=512
   through the plan direct route) put the generic direct tile within run-to-run
   noise of the fixed-shape cell and never slower, so the instantiation, its
   compile-time shape constants, and the hard-coded packed-row stride
   (`kDirectWeightStride`, an E1 site) are gone. The numbers are recorded in
   `docs/benchmarks/qwen4_35b_a3b.md`.
3. **C3, schema completeness.** Require a field-schema row for every route row
   and extend the `tests/opbindings` check to both directions. Extend the
   schema with per-field encoding attributes (sentinel values, required flags,
   minimum and maximum) and generate a C++ accessor or assertion helper that
   the validators use, so a validator that ignores a declared field fails a
   static check.
   The route half landed: the eight routes that silently inherited the base
   schema (`moe_route_selected`, the grouped-WS, Q8, and F16 forms of
   `moe_gate_up` and `moe_down`, and `lm_head_ws`) now declare their own fields,
   `tests/opbindings` rejects a route row without a field row, and the
   architecture table carries the same rows.
   The declared-field static check landed as well: `scripts/check_validator_coverage.py`
   now also reports every field the schema declares that the validator serving
   that opcode or route never reads, and every route row whose route has no
   validator arm, so a field can no longer sit in the contract unconstrained.
   Its function index now follows every helper that takes the op record, so a
   struct-returning helper such as `qsa_dimensions` is no longer invisible.
   The builder side is covered too: `scripts/check_builder_fields.py` fails when
   a hand-written builder writes an n[], u[], or f[] position, binds a buffer
   slot, or sets a flag bit that no row it targets declares, resolving the
   slice-binding helpers from their call sites. It found four drift sites, all
   fixed here: `hc_scale_silu` wrote `n[1]` and `n[2]` that only its validator
   read (now declared, which retires C10), and the replicate, read-mix, and
   write-combine hyper-connection builders wrote an `f[0]` their rows do not
   declare (now written by a value-less helper).
   The per-field encoding attributes landed with the schema-enforced option: a
   row may declare `min`, `max`, `sentinel`, and `required` for the fields it
   declares, `gen_opinfo.py` validates the rows against the field schema and
   emits a C++ attribute table plus `op_field_row_declared`, and
   `op_field_attrs.h` holds the rules as inline functions so the plan validator
   and the native tests share one definition without exporting an internal
   symbol. `yuuka_plan_add` applies the attributes of the row that serves the
   operation after the validator ran, so a validator keeps its own status and
   message while a field it reads and never constrains can no longer carry a
   value outside the declared range. A route row replaces the base attributes
   exactly as it replaces the base fields. The first rows are mostly backstops
   for rules validators already enforce; the RMSNorm epsilon minimum and the
   dense-attention capacity maximum are the two that tighten the contract.
   `tests/hip/op_field_attr_test.cpp` pins every rule on a synthetic descriptor,
   the row resolution, and the `yuuka_plan_add` wiring; a probe without the
   wiring and a probe without the epsilon rows both fail it.
   The annotation then expanded to 179 more fields across 66 rows, all derived
   from the validator chain that serves each row: a field whose top-level
   rejection guard carries a standalone `field == 0` disjunct gets `min=1`, and
   one with a standalone `field > INT32_MAX` disjunct gets
   `max=2147483647`. The first derivation pass also matched bounds inside a
   conjunction and declared `min=1` for the GEMV pair `epilogue`, whose zero
   value is legal; the pass now requires a standalone disjunct and the
   conjunction class is excluded. A probe that raises one derived bound to an
   impossible value rejects a valid plan, so the derived rows are enforced.
   The derivation is now a gate: `scripts/check_field_attrs.py` reads the same
   validator guards and fails when a field the validator rejects for a value
   carries no attribute that rejects that value, so a new guard cannot land
   without its schema bound. It also reports, without failing, the declared
   attributes no derived guard justifies, which is where the hand-written
   tightenings stay visible. Removing one derived row makes the gate report the
   two uncovered bounds with their validator evidence.
4. **C4, slots and flags.** Extend the schema to every buffer slot (role,
   optional, writable) and to the per-op flag bits, generate both sides, and
   replace the fixed-size offset arrays in the builders with a slot list.
   The flag half landed: `ops.def` declares the accepted `YUUKA_OP_FLAG_*` bits
   for every active opcode and every route row, `scripts/gen_opinfo.py`
   generates the Go and C++ mask tables, and `yuuka_plan_add` rejects every
   undeclared bit *after* the validator ran, so a validator's own status and
   message stay authoritative while a validator that checks no flags can no
   longer accept an arbitrary bit. 45 of the 79 (opcode, route) pairs had a
   validator with no allowed mask and now accept `TAIL` only.
   `scripts/check_flag_coverage.py` keeps the declaration honest in both
   directions: a validator mask may not allow an undeclared bit, a declared bit
   must be mentioned on the row's validator or dispatcher path, and no
   `YUUKA_OP_FLAG_*` constant may stay undeclared. `tests/opbindings` checks row
   completeness, names, and that no constant is left undeclared. No ABI change.
   The slot half landed as well: `ops.def` declares, per opcode and per
   (opcode, route), which buffer slots exist and whether the pair reads (`ro`)
   or writes (`rw`) them; `scripts/gen_opinfo.py` generates the Go and C++
   access masks, and `scripts/check_slot_coverage.py` fails when the declared
   set or the access mode disagrees with the dispatcher path
   (`op_ptr<const T>` versus `op_ptr<T>` / `op.buf[i]` through the call graph).
   396 slot entries across 79 rows, 179 of them past slot 2, which had no schema
   at all before; no dispatcher path indexes a slot with a non-literal
   expression, so every row is checked. `tests/opbindings` checks row
   completeness and syntax, and `docs/architecture.md` section 6.1 carries the
   declarations.
   The flag and slot gates are code-aware as well, so a shared dispatcher no
   longer contributes another opcode's slots or flags. That tightened the QSA
   rows: QSA_INDEXER_WRITE and QSA_SELECT declare `TAIL` only, their validators
   reject the attention-only single-row flag they previously accepted and
   ignored, and their slot sets are per-code exact (five slots each) instead of
   the union of the three QSA opcodes.
   `yuuka_plan_add` now rejects a buffer bound in a slot the row does not
   declare; a declared slot may stay unbound, because ops.def does not declare
   which slots are optional. The producer audit that made it safe is the builder
   gate: it reports no violation and no manual-review entry, and item 5 left it
   with 0 units because every hand-written builder now builds a generated spec;
   it stays in the gate set as a regression guard for a future hand-written
   builder. The native plan fixtures bind
   only declared slots through `tests/hip/slot_schema.h`, and
   `tests/hip/plan_validation_test.cpp` pins the rejection.
   Finding C12 is resolved: the six ABI routes that had no row
   (`gemm_f16_legacy`, `recurrent_chunk_rowsplit`, `prefill_q8_0_pair_wide`,
   `qsa_attention_legacy`, `qsa_attention_pipe_unsplit`,
   `hc_up_read_mix_q8_legacy`) now declare their roles, fields, flags, slots,
   and short names, so they no longer inherit the base row. A function with no
   route switch serves every declared route of its opcode, which is what the
   field gate now assumes for a route its validator handles inline. Their specs
   are generated like every other route row, so the attention, HC, GEMV, and
   QSA-attention migrations are unblocked.
   `yuuka_plan_add` rejects a route ops.def does not declare for the opcode, and
   the builder gate fails a builder that names a route constant without a
   declared row, so a route row on the wrong opcode can no longer pass silently:
   the first C12 attempt declared the HC mix legacy route on `hc_up_read_mix`
   instead of `hc_up_read_mix_q8`, and only the native rejection made that
   visible.
   Still open in this item: slot roles past the first three, optional slots, and
   slot names. Roles
   need a per-family classification of 179 slots that no gate can verify;
   optional is decided inside validators and cannot be derived statically;
   rejection needs a producer audit because validators read slots through
   helpers and loops and a shared validator validates slots other opcodes own.
   The `offsets [N]uint64` builder parameters stay until item 5 consumes the
   slot schema.
   A 2026-12-31 attempt to derive the optional declaration from the validator
   signal alone over-classified: an explicit null guard in a row's validator
   chain marked 299 of the 436 declared slots required, and enforcing that in
   `yuuka_plan_add` rejected real plans that leave `YUUKA_OP_GEMM` slot 3 and
   opcode 54 slot 3 unbound on the paths where those guards do not apply. The
   declaration was reverted. A slot is required only when no builder may leave
   it unbound, which the validator signal alone cannot prove, so the producer
   audit this item already names is the prerequisite for the enforcement half.
5. **C5, builder surface.** Generate one typed field struct per opcode and
   route from the schema, plus one generic adder, and migrate the builders
   family by family (GEMV and GEMM, attention and QSA, MoE, HC and PLE, then
   the rest). Retire the `*At` wrapper pairs and the name-encoded variants as
   each family migrates. Keep the old methods only until their last caller
   migrates, then delete them. C10 is already resolved: `hc_scale_silu` declares
   the `streams` and `rows` its validator reads, the value-less hyper-connection
   opcodes no longer write an undeclared `f[0]`, and the `knownSchemaGaps`
   allowlist in the qwen4exp characterization test is deleted.
   First slice landed: `scripts/gen_opinfo.py` generates one typed op spec per
   base schema row (field names and types from the field schema, a slot array
   sized to the declared slot count, and the flag bits), `Plan.AddOp` is the
   single adder and rejects an undeclared flag bit or a buffer bound to an
   undeclared slot before the native validator runs, and the PLE and QSA
   builders for codes 58 to 62 construct their ops through specs.
   `backend/hip/op_spec_test.go` checks the generated specs against the schema,
   pins the encoder name-to-position mapping, and covers both rejections.
   The PLE half of the family is finished: its seven call sites construct specs
   directly and `AddPLEDequantAt`, `AddPLEGateMulAt`, `AddPLEConvAddAt`, and the
   hand-written `PLEConvArgs` are gone, so the dimension checks those wrappers
   duplicated now come from `validate_ple_plan_op`, which already rejected the
   same conditions. `tests/opbindings` scans `engine/gpu` as well, because a
   migrated family plans its operations from the architecture packages.
   The norm family migrated too: its 21 methods build generated specs and call
   `Plan.AddOp`, including the four batch builders through the new route specs
   (`RMSNormBatchSpec`, `RMSNormHeadsBatchSpec`, `RoPEBatchSpec`,
   `EmbeddingBatchSpec`). The generator now emits one spec per declared route
   row, and `backend/hip/op_spec_test.go` checks all 85 rows (57 base and 28
   route). The Go pre-checks
   those builders duplicated are gone: the native validators already reject the
   same zero dimensions, dtypes, and row layouts; only `AddCopyAt` keeps its
   offset-alignment and overlap checks, which no native check covers.
   The attention family migrated too: its 18 methods build generated specs
   (`AttentionSpec`, `AttentionPagedSpec`, `AttentionPrefillSpec`,
   `AttentionPrefillPagedSpec`, `Conv1DSpec`, `ConvL2NormSpec`, `GDNSpec`,
   `RecurrentTokenSpec`, `KVWritePagedSpec`, `KVWriteBatchPagedSpec`, and the
   two `RecurrentChunk` rows the GDN variant selects) and call `Plan.AddOp`.
   Only the prefill dimension rules moved to the native validator, which already
   enforces them; the head-width capability check stays in Go because
   `TestAttentionHeadDimUnsupported` pins it as a builder-level rejection, and
   the paged, BLAS, and recurrent-chunk pre-checks stay because they encode
   rules no native validator covers (block size against capacity, scratch
   sizing, variant rules). `tests/opbindings` now counts route specs as
   bindings as well.
   The HC family migrated as well: its 18 methods build generated specs
   (`HCReplicateSpec`, `HCNormSpec`, `HCScaleSiLUSpec`, `HCReadMixSpec`,
   `HCWriteCombineSpec`, `HCConcatSpec`, `HCWriteNormSpec`, `HCUpReadMixSpec`,
   `HCUpReadMixQ8Spec` and its legacy route row, `HCNormQuantQ8Spec`,
   `HCWriteNormQuantQ8Spec`) and call `Plan.AddOp`; the shared `addHC`,
   `addHCNoValue`, and `addHCOptional` helpers are gone, and the three builders
   that bound slots through a loop now bind explicit slot arrays, so the builder
   gate has no manual-review entry left. The dimension rule the helpers applied
   stays as `checkHCDims`, and every other pre-check stays because no native
   validator covers the inject dtype sets, the tiled buffer sizing, or the
   variant and input rules. `AddPackedHCDownBF16*` still delegate to the GEMV
   helper they share.
   The MoE family migrated too: its 17 builders build generated specs
   (`MoERouteSpec`, `MoERouteSelectedSpec`, `MoEGateUpSpec`,
   `MoEGateUpGroupedWSSpec`, `MoEGateUpQ8Spec`, `MoEGateUpMMQSpec`,
   `MoEGateUpF16Spec`, `MoEGateUpSelectedSpec`, `MoEDownSpec`,
   `MoEDownGroupedWSSpec`, `MoEDownQ8Spec`, `MoEDownMMQSpec`,
   `MoEDownF16Spec`, `MoEDownSelectedSpec`, `MoEReduceAddSpec`,
   `MoESharedAddSpec`, `MoEReduceHCCombineQ8Spec`) and call `Plan.AddOp`, so
   the file no longer assembles a positional op record and `moeBoolU32` is gone
   because the MMQ gate-up spec carries a bool field. Every pre-check stays:
   the expert dtype capability checks, the MMQ tile and direct rules, the
   shared-buffer triple rule, and the tiled-Q8 sizing encode rules no native
   validator covers. A mechanical comparison of the pre-migration positional
   writes against the spec encodings found no field index and no slot operand
   changed.
   The two loose builders migrated as well: `AddQSAAttention` selects the base
   spec or one of its two route specs from the variant, and `AddDynamicAdvance`
   uses `DynamicAdvanceSpec`, so no builder outside the GEMV family assembles a
   positional op record. That retired their last callers, so `setOpFields`,
   `addBufferSlots`, `addWithBuffers`, and `checkOpFieldSliceLens` with its test
   are deleted; `Plan.AddOp` already checks every bound buffer, and field bounds
   now come from the schema instead of a slice-length check.
   The GEMV family's static-route builders migrated as well: 20 of its 24
   hand-written records now build generated specs (`GemvSpec`, `GemvBatchSpec`,
   `GemvResidualSpec`, `GemvPairSpec`, `GemmSpec`, `LMHeadSpec`, `LMHeadWSSpec`,
   `QuantQ8_1Spec`, `SiluMulQuantQ8_1Spec`, `SiluMulSpec`,
   `GemmSwigluQ8TiledSpec`, `GemmSwigluSpec`, `GemvQ8_1Spec`) and call
   `Plan.AddOp`. A mechanical comparison of the pre-migration positional writes
   against the spec encodings, in both directions, found no field index and no
   slot operand changed, including the writes inside `if` and `switch` blocks.
   The two derived values it reports keep their condition: the int8 GEMV
   activation source is 1 only on the fused route, and the fused SwiGLU output
   flag is set only after the same alignment and size checks as before.
   The four GEMV builders whose route comes from a variant migrated with them:
   `AddGemmF16ActRasterAt`, `AddGemmF16ActSSMConvAt`, and `AddGemmF16AttnAt`
   select `GemmSpec` or `GemmF16LegacySpec`, and
   `AddPrefillNarrowPairVariantAt` selects `PrefillQ8PairSpec` or
   `PrefillQ8PairWideSpec`. The fused attention projection keeps its mode
   switch and every inline check; only its op writes became local values and
   slot assignments. The same two-direction comparison covers all eight spec
   sites and reports no difference, so no builder in `backend/hip` assembles a
   positional op record any more.
   Still open in this item: the `*At` retirement of the migrated families (13
   attention, 15 hyper-connection, 11 norm, and 37 GEMV wrappers). The QSA
   builders keep their Args-struct wrappers because they carry derived values
   (the default strip rows) that a spec does not express.
6. **C6, one rule set.** Derive the Go capability and shape checks from the
   shared traits or generated metadata instead of hand-written switches, or
   drop the duplicated Go pre-checks and let `yuuka_plan_add` be the single
   gate with better messages. Add parity tests for the tiled-Q8 layout bytes
   and the KV row bytes.
   The parity half landed: `backend/hip/layout_parity_test.go` pins
   `Q8TiledLayoutBytes` against the native `yuuka_q8_tiled_bytes` and
   `KVRowBytes` against the native `kv_row_bytes` at the boundary, because
   neither value crosses the C ABI. Every case plans its operation from the
   generated spec, so no Go pre-check can reject it first, and asserts that a
   destination sized exactly by the Go formula is accepted while one byte less
   is rejected by the native span check; each case also compares the Go value
   with an independently written expectation.
   The convergence half landed for the GEMV family's streaming, quantizer,
   fused-SwiGLU, int8, and paired-projection builders:
   `backend/hip/native_gate_test.go` drives 172 invalid operations through the
   family and requires every one to be rejected by `yuuka_plan_add` itself, so
   the Go pre-checks that used to reject them first are gone. Two rules the
   native validator did not enforce are enforced there now:
   `check_gemv_shapes` rejects a zero input width for a block-aligned dtype, and
   `validate_gemv_i8_plan_op` requires a 16-byte aligned weight offset. Two rules
   stay in Go because the native validator cannot see them: the multi-row pair
   builder's two-row lower bound, and the variant-to-route mapping that would
   otherwise turn an unknown prefill pair variant into the base route.
   The GEMM builders followed, and so did the fused attention projection: the
   path, wide F16, fused SSM convolution, rocBLAS, MMQ, tiled MMQ, and
   attention-projection builders now build their specs with no Go shape, dtype,
   span, alignment, tile, or flag check, and `checkGemvDType` is gone with its
   last caller. The table carries 201 native cases and 13 go-only ones; the
   go-only rules are the planner resolutions (the F32 router order and the MMQ
   direct decision), the variant-to-route and mode-to-flag mappings, the F32/F16
   convenience contract of `AddGemmAt`, the multi-row pair lower bound, the
   16-byte activation span of the fused SSM convolution, the operands a mode
   never binds (a block table on the query projection, norm weights on the value
   projection), the head layout the value projection zeroes before submission,
   and the buffer presence the Go side dereferences.
   The PLE and QSA builders followed: `AddQSASelect` and `AddQSAAttention` no
   longer check their dimensions, and `AddQSAIndexerWrite` keeps only the
   zero-width check the native spans accept. The table now carries 215 native
   cases and 17 go-only ones, including the norm family's two remaining checks
   (`AddCopyAt` offset alignment and range overlap), which the native elementwise
   validator does not compare.
   The hyper-connection quant and mix builders followed: `AddHCUpReadMixQ8`,
   `AddHCWriteNormQuantQ8`, and the fused norm/quant builders no longer check
   their dimensions, inject dtype, K alignment, scale finiteness, or tiled
   destination, and the table carries 240 native cases and 20 go-only ones. The
   go-only rules there are the mix variant, the input-mode enum, and the layout
   enum, which the native validator cannot see.
   The paged KV write and paged attention builders followed: their dimension,
   dtype, and scale checks now belong to `yuuka_plan_add`, and only the block
   size relation to a positive capacity stays in Go, because the native paged
   validators bound the block size by int32 alone. The head-width capability
   check stays as well: `TestAttentionHeadDimUnsupported` pins it on a
   zero-value plan, which never reaches the native validator. The table carries
   254 native cases and 23 go-only ones.
   The BLAS prefill attention, the prefill-paged dtype, and the split scratch
   checks followed: the native validator computes the same `6q + 4kv + 6score`
   BLAS scratch size and requires the split scratch, so those Go checks are
   gone, and only the block-size relation to a positive capacity stays. The
   table carries 265 native cases and 24 go-only ones.
   The recurrent chunk rules followed: the native validator applies the same
   dimension relations, the same four-tap and 4-aligned convolution rule, a
   superset of the 16-byte span offsets, and the same chunk-matrix scratch size,
   so those Go checks are gone and only the variant-to-route mapping stays. The
   table carries 280 native cases and 26 go-only ones, and each case now releases
   its buffers when it ends instead of at the end of the table.
   The hyper-connection dimension family followed: `checkHCDims` and its nine
   call sites are gone, and so are the concat, up/read-mix, and reconstructed
   norm guards, because `validate_hc_plan_op` rejects those dimensions and
   requires those operands before it looks at a span. The HC file keeps only its
   three enum-to-field mappings. The table carries 321 native cases and 26
   go-only ones.
   The grouped MoE gate/up and down builders followed: their dimension and
   expert-dtype checks belong to `validate_moe_gate_up_plan_op` and
   `validate_moe_down_plan_op`, which the base and weight-staged routes share.
   The table carries 349 native cases and 26 go-only ones.
   The Q8 expert route followed: the dimension and activation-tile checks now
   belong to `validate_moe_gate_up_q8_plan_op` and
   `validate_moe_down_q8_plan_op`.
   The MMQ expert route followed: `check_moe_mmq_dtype` and `check_moe_mmq_tile`
   apply the same dtype, K-alignment, and tile-width rules as the Go helpers, and
   the two MMQ validators reject the dimensions and size the activation tiles, so
   `checkMoEMMQWeight` and `checkMoEMMQOutput` are gone with their last callers.
   Only the schedule enum stays, because the builder resolves it into the
   direct-all field. The table carries 389 native cases and 29 go-only ones.
   The selected route, the reduce/shared pair, and the shared add followed:
   `validate_moe_route_selected_plan_op`, `validate_moe_reduce_plan_op`, and the
   two selected expert validators own their dimensions, the expert dtype, and
   the shared triple, so `checkMoEDType` is gone with its last callers and the
   reduce builder's device check now covers only the bound shared operands. The
   table carries 412 native cases and 29 go-only ones.
   The F16 expert route followed: the two F16 validators own the dimensions, the
   256 and 128 alignments, the expert dtype, the tile and reference exclusivity,
   the wide-route preconditions including the 256-aligned hidden width, the
   tile-descriptor presence rule, and the norm, activation, and output tile
   spans, so all 20 Go checks on this route are gone and the tile wrappers no
   longer device-check an unbound descriptor.
   The fused MoE reduce + hyper-connection combine closed the convergence half:
   the native branch owns the dimensions, the shared gate and injection dtypes,
   the restage mode, and the tiled destination span, so only the expert-format
   and layout enum mappings stay in Go.
   The Q8 width classification follow-up then landed: `check_moe_iq_dtype`
   conflated an undecodable dtype with a misaligned width and reported both as
   unsupported, so the Go `checkMoEQ8DType` had to stay to answer
   `ErrInvalidArgument`. `moe_iq_dtype_status` now separates the two, the two Q8
   validators check the dtype before the width and return an invalid argument
   for a misaligned width, and the last Go check on this route is gone. The table
   carries 459 native cases and 29 go-only ones, and every remaining Go
   pre-check in `backend/hip` is a mapping the native validator cannot see.
7. **C7, submission validation.** Keep one authority for bound-buffer
   validation: either a buffer generation counter checked in Go in constant
   time, or a native validated stamp on the plan. Trim the per-op shadow record
   to what diagnostics use and rebuild the rest lazily.
   The bound-buffer half landed with the Go generation counter: every buffer
   close bumps a device close epoch, a plan snapshots that epoch when it
   validates its bound buffers, and a submission whose epoch is unchanged skips
   the scan in constant time. A new binding clears the snapshot, so the first
   submission after a build still scans, and a close during or after a scan
   invalidates the snapshot because the epoch is read before the scan.
   `plan_epoch_test.go` pins it: a plan that already submitted twice still
   rejects after one of its buffers is closed, and a probe without the epoch
   bump shows the fast path would otherwise let the submission through to the
   native `plan_execute` rejection.
   The shadow-record half landed as a storage-shape change: the audit found no
   field of `OpInfo` without a reader, so nothing could be dropped, but three of
   the ten are derivable. `Index` has no production reader and is the record
   position, `Bufs` duplicates the first three entries of `Slots`, and `Roles`
   is a pure function of `(code, route)`. A plan now stores an `opShadow` with
   the opcode, flags, route, `n[]`, `u[]`, and the bound slot prefix in two
   plan-wide identity and offset arrays, and `Plan.Ops` materializes the
   unchanged `OpInfo` view from it. `Slots` and `Offsets` stay stored because
   the differential check compares every slot and offset a builder wrote and no
   test may be weakened to save memory. A record costs 96 bytes plus 16 per
   bound slot against the 416 bytes `OpInfo` cost, so a two-slot operation
   stores 128 bytes and a nine-slot MoE operation 240. `op_shadow_test.go` pins
   the derivation, the prefix and contiguity invariants, the stability of a
   repeated materialization, and that a rejected operation leaves the shadow
   untouched; a probe without the unbound-slot guard fails the derivation case.
8. **C8, locks across device waits.** Snapshot the handle under the lock,
   release it, then call the device, for stream synchronize, event wait, and
   device allocation. Preserve the closed-handle error behavior.
   Landed as a Go-side in-flight gate (`handleGate` in
   `backend/hip/hip_device.go`): `Stream.Synchronize`, `Event.Wait`, and
   `Device.Alloc` admit an in-flight call, release the handle lock, call the
   device, and end the call, while `Close` marks the handle closed, waits for
   the in-flight count to drain without holding the lock, and only then
   destroys the native handle. Streams and events have no native reference
   count, so the gate is also what keeps a concurrent `Close` from freeing a
   handle underneath an admitted call. No ABI change: the closed-handle errors
   are unchanged, and a second `Close` still waits for the first destroy and
   reports nil.
   The follow-up landed as well (finding C11, section 16, Q11): `Memset`,
   `CopyBuffer`, `SetDynamic`, `Plan.Execute*`, `Plan.executeProfiled`,
   `CaptureGraph*`, and `Graph.Replay` now admit the stream and event handles
   they dereference, with the lock order plan or graph lock, then stream gate,
   then event gate, and `TestSubmissionPathsAdmitHandlesBeforeDereference` fails
   when a submission path skips the gate. The gate protects the handle, not
   work already queued on a stream that is then destroyed: that work completes
   asynchronously, so its buffers must stay alive until the submission's
   completion event is observed.
9. Update `docs/architecture.md` section 6.1 and `docs/kernels.md` for every
   field that becomes explicit, and `docs/abi-changelog.md` if the ABI changes.

Verification:

- `go test ./tests/opbindings ./tests/kernelpolicy`
- `go test ./backend/hip/...` and the HIP-tagged plan tests
- `scripts/check_clean_build.sh --hip`, including
  `tests/hip/plan_validation_test.cpp`
- Parity tests that compare the new explicit fields with the previous policy
  outputs for representative shapes and routes
- `python3 scripts/gen_opinfo.py --check` and
  `python3 scripts/check_doc_consistency.py`

Exit criteria: no measured decision resolves in C++ or in a `.hip` launcher;
every route has a field schema and the builders write fields through generated
metadata; the exported builder surface no longer encodes variants in function
names; validation rules exist in one place; a submission validates bound
buffers once; `knownSchemaGaps` in the qwen4exp characterization test is empty.

Risks: high. This phase crosses Go builders, generated metadata, C++
validators, dispatch, and the ABI. Migrate one decision and one op family at a
time, keep a parity test per migrated decision, and verify each family on
gfx1151 before declaring it done.

## 9. Phase 4: ABI surface, versioning, and bridge structure

Purpose: make the exported surface match what production uses, and stop using
the ABI version as a feature version.

Work items:

1. **D1, capability negotiation.** Add a capability query (per opcode, route,
   and flag) and a required-feature set that the planner asks for at open, so
   additive changes do not require a version bump. Keep the layout version for
   structural changes only. Document the policy in `docs/architecture.md`
   section 6.1 and `docs/abi-changelog.md`.
2. **D2, direct entry points.** Move the twelve single-op entry points out of
   the public header and the export map into a test-and-benchmark surface, or
   prefix and version them separately (section 16, Q6). Update the native tests
   and sweeps, and add native plan-op coverage for the opcodes and flags that
   today are only reachable through the direct path (D3).
3. **D4, handle hygiene.** Add double-close detection or explicit rejection to
   the device, stream, event, plan, and graph destructors, and synchronize the
   two buffer getters with the release path. Keep the Go wrapper's idempotent
   `Close` behavior.
4. **D5, header helpers.** Turn the four inline layout helpers into exported,
   versioned functions, or generate them from one source that both languages
   include, so a stale library cannot disagree with a fresh header.
5. **D6, rejected ops.** Bind buffers into the plan's set only after native
   validation accepts the op.
6. **D7, integer slots.** Decide whether to add an integer slot array at the
   next layout change or to keep the documented encodings and add a type check
   to the generated schema (section 16, Q7).
7. **Structure.** Split `bridge.cpp` into handle, plan, graph, and execution
   units; split the two largest validators per path or opcode so `ops.def` can
   name them; move the fused MoE-and-HC opcode out of the HC unit. Rename and
   split the Go plan files by op family. Delete the unreachable returns (D8).

Verification:

- `scripts/check_clean_build.sh --hip`, including
  `tests/hip/plan_lifetime_test.cpp`, `plan_span_validation_test.cpp`, and
  `abi_smoke.cpp`
- `go test ./backend/hip/... ./tests/opbindings`
- An export-surface test that lists the entry points in the map and asserts
  each has a Go caller or is in the documented test surface

Exit criteria: additive changes do not bump the ABI version; every exported
entry point has a production caller or is in a separate test surface; native
tests cover the plan path for every active opcode; handle destruction is
idempotent or explicitly rejecting.

Risks: medium-high. The capability change touches device open and the planner;
land it with a compatibility test against the previous library before removing
any entry point.

## 10. Phase 5: Device-side single sources and kernel duplication

Purpose: remove the device-side copies of layout and codebook data that can
drift from the host sources, and record measurement provenance.

Work items:

1. **E1, stride tables.** Generate one device-side packed-row layout table from
   `quant_traits.def` (extend `scripts/gen_quant_traits.py`), include it from
   one header, and `static_assert` every remaining literal in the six current
   copies against it, or replace the copies with calls to the generated table.
   Add a host test that compares the device table with the trait table for
   every dtype.
2. **E2, decode duplication.** Factor digit extraction and the affine
   scale-and-bias step into `quant.cuh` as one template parameterized on the
   output form (FP32 span, int8 packed with affine, half words) and express
   the per-family decoders as thin wrappers. Delete the restated helper.
3. **E3, codebooks.** Move the IQ codebook tables into one translation unit with
   external declarations, or generate them, so they are compiled once. Extend
   the Go-to-device parity test to cover the native test oracle's copy.
4. **E4, generated header.** Add a generator with a `--check` mode and an
   upstream commit pin for `tensor/iq_tables.go`, or remove the "generated"
   claim and record provenance.
5. **E5, native oracle.** Consolidate host decode helpers, including the row
   byte table and the IQ4 reference dot products, into `host_ref.h`, and make
   the remaining test translation units include it or state why they do not.
6. **E6, sweep metadata.** Have each native sweep query device information and
   print device name, architecture, HIP and ROCm versions, compute units, and
   clock before its CSV header. Add a gate check that the printed architecture
   matches the runner label.
7. **C9, provenance.** Express the remaining bare thresholds in
   `route_policy.go` as cells in the measured table structure, each with its
   measurement record reference.

Verification:

- `scripts/check_clean_build.sh --hip`, and the full CTest suite
- `python3 scripts/gen_quant_traits.py --check`
- `go test ./tensor/... ./tests/opbindings`
- A native test that fails when a device stride literal disagrees with the
  generated table

Exit criteria: no hand-written packed-row layout table remains outside the
generated header; codebooks exist once per binary and are covered by a parity
test; the native oracle has one implementation per format; every measured
threshold in the Go policy carries its provenance.

Risks: medium. Kernel edits are numerical-risk edits: change one family at a
time, keep bit-identical results on the covered shapes, and verify on gfx1151.

## 11. Phase 6: Serving, scheduler, and configuration consolidation

Purpose: one finish-reason and cancellation implementation, one configuration
truth, and bounded work on the request path.

Work items:

1. **F1, generation state.** Move finish classification, cancellation
   classification, TTFT and TPOT accounting, and partial-result assembly into
   one `engine` component that extends the existing emitter, and migrate the
   four loops one at a time. Replace the string finish reasons with a typed
   value that the scheduler and the HTTP layer map once. Delete the manager's
   overwrite of the task's finish reason.
2. **F2, cancellation contract.** Add a context to `Sequence.Prefill` and
   `Sequence.Decode` and to `engine.Runtime.Forward` and `Step`, or document a
   hard per-step bound and size the cancellation grace from it (section 16,
   Q8). Keep the existing "cancellation returns a partial result and a
   context error" contract.
3. **F3, prefix lookup.** Index cached prefixes so lookup does not scan every
   entry, and keep the deterministic tie-break and the filtered-lookup
   semantics.
4. **F4, evictor lifecycle.** Make evictor installation reject replacement and
   add a way to clear it; have the manager clear it on close. Fix the doc
   comment.
5. **F5, admission ledger.** Reserve against the pool minus blocks the prefix
   cache holds, or bound the cache below the pool, so admission and block-table
   allocation agree. Add a test for a cache that holds most of the pool.
6. **F6, logit serialization.** Delete the dead serialization and store cached
   logits in a form that does not re-serialize per request.
7. **F7, metrics.** Snapshot scheduler counters under the lock and summarize
   latencies after releasing it.
8. **F8, hot loop.** Accumulate step statistics locally, take the scheduler
   lock once per iteration, and build the step record only when a consumer is
   installed.
9. **F9, block size.** Use one source for block size in the backend contract
   and the manager, and assert agreement at construction.
10. **F10, metrics label.** Have backends report a normalized prefill-mode
    value and have the HTTP layer read only that.
11. **F11, config surface.** Remove the classification API with no production
    caller, the permanently empty class, and the dead parameter; decide whether
    the remaining production variable stays (section 16, Q9).
12. **F12, shared front-end helpers.** Move the duplicated flags, file hashing,
    shard parsing, NPU probing, and context validation into one internal
    package, and delete the duplicated backend config struct.
13. **F13, doc comment.** Fix the misplaced interface documentation.

Verification:

- `go test -race ./engine/... ./serving/... ./scheduler/... ./memory/... ./internal/... ./cmd/...`
- `scripts/check_clean_build.sh`
- Existing cancellation, stop, streaming, prefix-cache, and admission tests
  must pass without weakening or deleting assertions
- A CPU CLI and server smoke run with a fixture model, including a cancelled
  request

Exit criteria: finish classification, cancellation, and timings have one
implementation; the HTTP layer reports the manager's configuration; admission
and allocation agree; no request-path allocation exists that no caller reads.

Risks: medium. Cancellation and callback precedence are subtle; land the
characterization tests from phase 0 first and migrate one loop per commit.

## 12. Phase 7: Oracle independence and model-layer parity

Purpose: make the CPU reference a defensible oracle and give `qwen35` the
validation, fixture, and snapshot coverage `qwen4exp` already has.

Work items:

1. **G1, G2, oracle boundary.** Define an explicit allow-list for `model/*/ref`
   (tensor, tensor/quant, memory, its own model package, and a frozen
   `backend/cpu`), enforce it in `tests/kernelpolicy`, and document it in
   `docs/testing.md`. Add a loader invariant test that reconstructs each bound
   matrix's expected shape, dtype, and byte range from an independent
   declaration and compares it with the loader output; this is the only place a
   shared loader bug can be caught.
2. **G3, default-on oracle.** Add a default-on golden logit vector for `qwen35`
   (dense and MoE) with a tight tolerance, generated once and pinned, and port
   the per-layer trace comparison against the reference implementation that
   `qwen4exp` already has.
3. **G4, quantized fixture.** Add a mixed-dtype `qwen35` fixture (dense and
   MoE) that exercises the quantized load path, the quantized CPU matmul, and
   the dtype-dependent GPU routes, with a test that asserts the dtype set.
   Share the packed-weight filler between the two fixture builders.
4. **G5, snapshot codec.** Extract one `qwen35` snapshot codec in the model
   package with a magic, version, and component table, use it from both the CPU
   state and the GPU session, and add a cross-path round-trip test.
5. **G6, load validation parity.** Validate shape in the `qwen35` F32 loader,
   accept F16 and BF16 vectors, and make duplicate binding names a hard error in
   both architectures.
6. **G7, shard policy.** Move the auxiliary-shard policy out of the GGUF reader
   into the model layer through a generic attach that takes an allowed-tensor
   predicate, and delete the duplicated tensor name.
7. **G8, view lifetime.** Give the reader an explicit retain and release, or
   make a closed reader's views fail with an error, and add a test that a load,
   close, and bind sequence fails cleanly instead of faulting.
8. **G9, vocabulary.** Add an array length accessor so vocabulary size does not
   copy the token array, and materialize the vocabulary once per open.
9. **G10, config parity.** Extract the shared metadata parsing and validation
   into one internal package used by both architectures, or add parity tests
   that pin the same behavior for the shared keys.
10. **G11, tokenizer coverage.** Add a default-on pre-tokenizer and merge test
    with a non-empty merge table, and make the stream decoder's two replacement
    paths agree, with a test for a multi-byte invalid run.

Verification:

- `go test ./model/... ./gguf/... ./tokenizer/... ./tensor/... ./backend/cpu/... ./engine/cpu/... ./serving/cpu/...`
- `go test ./tests/kernelpolicy`
- CPU reference results must remain bit-identical unless a work item states
  otherwise
- `scripts/check_clean_build.sh`

Exit criteria: the oracle's share surface is gated and documented; a loader
bug is detectable by a default-on test; `qwen35` has default-on numeric,
quantized, and snapshot coverage; the GGUF reader contains no architecture
policy.

Risks: medium. Fixture and golden additions can churn; keep them additive and
do not re-pin existing expectations.

## 13. Phase 8: Documentation, gates, and build hygiene

Purpose: make the documents and gates describe the code, and keep them that
way.

Work items:

1. **H1, plan lifecycle.** Add a status field to every plan in `docs/plans/`,
   mark the completed plan as completed, and add the status to the index in
   `docs/README.md`. Extend `scripts/check_doc_consistency.py` to check that
   every plan is indexed with a status.
2. **H2, core ownership.** Correct `docs/architecture.md` section 11 to match
   the phase-2 result, and record anything deliberately not shared.
3. **H3, ownership claims.** After phases 1 and 3, correct the `docs/kernels.md`
   statements about launcher special cases and position-based variant
   selection, or keep them and record the exception explicitly.
4. **H4, gate coverage.** Extend the boundary gate to `scheduler`, `memory`,
   `internal/modelload`, `cmd`, and `model/*/ref`, and add `backend/` to the
   `serving` forbidden set.
5. **H5, ownership gate.** Replace the removed-helper denylist with a positive
   check that no native dispatch or launcher resolves a measured policy: no
   model-coordinate literals, no threshold constants, and no position-based
   variant selection reachable from `bridge_*.cpp`.
6. **H6, build.** Split the library into per-family object libraries linked
   into one shared target, and add an unreachable-code warning to the gate.
7. **H7, test targets.** Either expose the test hooks from the shipped library
   or document that the two targets validate a differently compiled copy.

Verification:

- `python3 scripts/check_doc_consistency.py`
- `go test ./tests/kernelpolicy ./tests/opbindings ./internal/config`
- `scripts/check_clean_build.sh`, and `--hip` for the build changes

Exit criteria: every plan carries a status; the documents match the code;
the static gates cover the packages that carry boundary rules; a native policy
table cannot reappear without failing a gate.

Risks: low.

## 14. Milestones and PR sequence

| Milestone | Phases | Suggested pull requests | Exit gate |
| --- | --- | --- | --- |
| M1 | 0 and 1 | Inventory and characterization; then one commit per silent-behavior item, one for test integrity, one for the architecture gate, one for configuration truth | Gate passes; no silent substitution remains; no GPU test skips on an open error; plan fields unchanged on supported paths |
| M2 | 2 | One component per commit (sticky failure, graph policy, plan cache, page table, allocation and resize, admission and upload), each followed by both architectures' migrations | Plan-field and plan-key parity; `core` owns the shared scaffolding; HIP tier recorded or explicitly skipped with the reason |
| M3 | 3 | One decision per commit, then schema completeness, slots and flags, and builder migration per op family | No measured decision in native code; every route has a schema; builder surface no longer name-encoded; parity tests pass |
| M4 | 4 and 5 | Capability negotiation; direct-entry removal; handle hygiene; then layout and codebook generation per family | Additive changes need no version bump; exported surface matches production; device tables are generated or statically checked; gfx1151 verification recorded |
| M5 | 6 and 7 | One generation loop per commit; then prefix, admission, and metrics; then oracle boundary, fixtures, codec, and reader lifetime | One finish and cancellation implementation; admission and allocation agree; oracle boundary gated; `qwen35` coverage added |
| M6 | 8 | Plan status, document corrections, gate coverage, build split | Documents match the code; gates cover the boundary rules |

## 15. Risks and rollback

- Every phase lands as independent commits that preserve behavior except where
  a work item states otherwise. Reverting one phase must not require reverting a
  later phase, except the layout change in phase 4, which is isolated in its own
  commit and mirrored in the header, the generated files, and the documents.
- Structural moves preserve existing tests. Do not weaken, delete, or re-pin a
  test to accommodate a refactor; fix the implementation or explain why the
  expected behavior changed.
- Phase 1 turns some previously accepted plans into rejected ones by design.
  Each such change must be listed in the owning document with the shapes it
  affects.
- Phase 3 is the highest-risk phase because it crosses languages and the ABI.
  Migrate one decision and one op family at a time and keep a parity test for
  each.
- When the host lacks ROCm or gfx1151, HIP and CMake checks are reported as
  skipped with the exact reason. Completion claims that depend on gfx1151
  numerical verification require running those checks on the reference
  hardware.
- No kernel, launch-decision, or numerical change is combined with a pure
  package move.

## 16. Decisions and open questions

A decision is recorded here and in the owning document with the change it
unblocks. Questions 1 to 4 and 11 are decided; the rest remain open and block
the named work item until decided. Question numbers are stable identifiers and
do not follow the list positions.

### Decided

1. **Q1 (phase 1, item 1): MMQ direct alignment — planner owns the condition.**
   The Go planner includes the actual buffer offsets in the `direct` decision
   and does not request `direct` when they are not 16-byte aligned;
   `yuuka_plan_add` makes 16-byte alignment a precondition of `direct`; the
   launcher drops its runtime alignment test. Recorded because the measured
   direct cells include dtypes whose row bytes are not multiples of 16 (Q6_K
   at 210 bytes per 256 values, IQ4_NL at 18 bytes per 32 values), so a plain
   rejection without the planner-side predicate could fail plans that run
   today.
2. **Q2 (phase 1, item 2): prefill BLAS — threshold in the plan, route
   observable.** The plan carries the prefix threshold that selects the BLAS
   route, the dispatcher compares against that field instead of the hard-coded
   2048, and the route a submission actually took is visible through the
   existing diagnostics. The eligibility still depends on the execution
   position, so "requested but not taken this time" becomes a declared,
   observable outcome instead of a silent substitution.
3. **Q3 (phase 1, item 3): unsupported dtype in device decode — compile-time
   closure plus device trap.** The templated decode paths (`decode_span4_i8`,
   `packed_value<DType>`) close their dtype set with `static_assert`; the
   runtime-dtype paths (PLE, embedding, dequant, and the generic MoE paths)
   trap instead of returning zeros. The host side closes the accepted dtype
   set from `quant_traits.def` in `yuuka_plan_add`, and phase 1 item 5 adds the
   mechanical check that a validator reads every field its dispatcher reads.
4. **Q4 (phase 1, item 11): context size — reject an oversized explicit
   request.** `NewManager` returns an error when an explicitly requested
   context size exceeds the pool capacity and keeps `<= 0` as "use the pool
   capacity". The HTTP layer stops carrying its own context, vocabulary,
   backend, and graph values and reads them from the manager. The default
   server configuration derives the pool from the context, so only an
   explicitly under-provisioned pool is affected.

5. **Q11 (phase 3, follow-up to item 8): submission-path handle lifetime — the
   gate is extended to the submission paths.** `Memset`, `CopyBuffer`,
   `SetDynamic`, `Plan.Execute*`, `Plan.executeProfiled`, `CaptureGraph*`, and
   `Graph.Replay` admit the stream and event handles before they dereference
   them, with the lock order plan or graph lock, then stream gate, then event
   gate. Recorded because streams and events have no native reference count, so
   a `Close` concurrent with a submission could otherwise free the handle
   underneath it, and because the alternative — a documented "close only after
   submission" contract — relies on every caller.

### Open

5. **Q5 (phase 3, item 2): fixed-shape direct cell.** Move the predicate into a
   plan field, or delete the instantiation if the generic direct tile measures
   the same? Deleting requires a measurement on gfx1151 before the decision.
   Resolved by measurement on 2026-12-30: the generic direct tile is within
   noise and never slower, so the instantiation is deleted (item 2).
6. **Q6 (phase 4, item 2): direct entry points.** Move them into a separate
   test-and-benchmark library, or keep them exported under a distinct prefix
   with their own version? The first shrinks the surface; the second keeps
   external benchmarking possible.
7. **Q7 (phase 4, item 6): integer slots.** Add an integer slot array at the
   next layout change, or keep the documented encodings and add a schema type
   check? The first is cleaner; the second avoids a layout change.
8. **Q8 (phase 6, item 2): cancellation contract.** Add a context to the plain
   sequence and runtime methods, or document a hard per-step bound and size the
   grace from it? Adding a context changes every implementation; a bound is
   weaker but cheaper.
9. **Q9 (phase 6, item 11): remaining production variable.** Keep
   `YUUKA_QWEN4_MTP_ADAPTIVE` as a production variable, promote it to a
   documented flag, or move it into the tuning group?
10. **Q10 (phase 7, item 1): oracle allow-list.** Is a frozen `backend/cpu`
    acceptable inside the oracle boundary, or must the oracle own a private
    copy of the numeric kernels? A private copy costs maintenance and risks
    divergence; a shared copy keeps the oracle and the CPU fallback identical.

## 17. Deferred items

- Kernel performance work, new fusion routes, and route-selection changes
  beyond moving ownership of the decisions that already exist: owned by
  [kernels.md](../kernels.md) and the prefill performance plans.
- Narrowing `serving.Backend.Allocator() *memory.Allocator` to a smaller
  interface: still deferred until a concrete requirement justifies it.
- Mixed prefill and decode batching, device-side sampling, multi-model
  serving, distributed inference, and NPU execution remain out of scope.
- Replacing the `n[]`/`u[]`/`f[]` positional op record with a self-describing
  record: not proposed here; phase 3 makes the existing record authoritative
  through the schema instead.
