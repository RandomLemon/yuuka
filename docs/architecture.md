# Architecture

## 1. Purpose and scope

This document describes the intended structure of `yuuka`: a GGUF inference
framework with a Go runtime and HIP device kernels, targeting a single AMD
gfx1151 APU. It covers the layer boundaries, the core interfaces, the Go/HIP
seam, memory ownership, backend selection, and the rules that keep the layers
independent.

It specifies design intent and the contracts each layer must satisfy, not
current implementation state. Release scope and status are summarized in
[README.md](README.md); kernel algorithms are specified in
[kernels.md](kernels.md); request scheduling and serving are specified in
[serving.md](serving.md); format handling is specified in
[gguf.md](gguf.md).

## 2. Target hardware and constraints

The primary target is **gfx1151** (RDNA 3.5), using Ryzen AI Max+ 395 /
Radeon 8060S as the reference configuration.

| Hardware feature | Architectural consequence |
| --- | --- |
| 40 CUs in the reference configuration | Keep enough tiles and waves in flight to occupy the GPU; avoid designs that only fill a fraction of CUs. |
| Wave32-friendly execution | Optimize for Wave32 first. |
| RDNA WMMA | Use matrix instructions for prefill GEMM. Do not port CDNA MFMA kernels unchanged. |
| LDS / VGPR / occupancy limits | Control tile size and fusion depth; avoid register spills and occupancy collapse. |
| Shared CPU/GPU physical memory (UMA APU) | Measure HIP and host allocation strategies per workload; do not assume zero-copy is always fastest. |
| LPDDR5x system-memory bandwidth | Single-request decode is often limited by weight-read bandwidth, not arithmetic throughput. |
| XDNA 2 NPU | Treat as an optional separate backend; the GPU path must not depend on it. See [npu.md](npu.md). |

Hardware specifications and ROCm support must be verified on the actual device,
kernel, and driver versions. GPU-visible memory, mappable host memory,
rocWMMA availability, and NPU Linux runtime support are measured facts, not
assumptions.

### 2.1 Prefill and decode asymmetry

Prefill computes a matrix multiplication with a relatively large `M`:

```text
Y[M, N] = X[M, K] * W[K, N]
```

Throughput depends on effective matrix throughput, weight reuse, attention I/O,
and tile scheduling. Decode uses `M = 1` or a small batch, so the critical path
becomes quantized GEMV, weight-read bandwidth, KV-cache reads, and kernel launch
overhead. The two paths therefore have separate operator families, tiling
strategies, and dispatch rules. See [kernels.md](kernels.md).

## 3. Layered architecture

```text
HTTP / CLI / Streaming / OpenAI-compatible API
                   |
Tokenizer / Chat Template / Sampling / Model Manager (Go)
                   |
Request Scheduler / Admission / Iteration-level Continuous Scheduling (Go)
                   |
Model Executor / Prefill / Decode / Paged KV (Go)
                   |
Execution Planner / Operator Dispatch / Allocation (Go)
                   |
             Backend Interface
           /         |          \
      HIP GPU     CPU Ref.     XDNA NPU (future)
           |
   HIP Streams / Events / Graph / Allocators
           |
   Quant GEMV | Quant GEMM | Flash/Paged Attention
   Norm | RoPE | Activation | Fusion
```

### 3.1 Layer responsibilities

| Layer | Owns | Must not own |
| --- | --- | --- |
| API and serving | HTTP/CLI, request parsing, SSE streaming, health and metrics | Model semantics, device memory layout |
| Model and tokenizer | GGUF metadata interpretation, tokenizer, chat template, sampling policy | HIP calls, request scheduling |
| Scheduler | Admission, batching, token/KV budgets, cancellation | Kernel selection, weight layout |
| Executor | Prefill/decode orchestration, KV block tables, sampling loop | Format parsing, transport concerns |
| Planner | Planned operator sequence, operator selection, scratch sizing, kernel signatures | Device-specific kernel internals |
| Backend | Device allocation, streams, events, kernel launch, graph capture | GGUF parsing, model architecture decisions |
| Kernels | Device-side computation | Model metadata, request lifecycle |

**Dependency rule:** higher layers depend on interfaces, not on HIP. A
replacement kernel or backend must not require changes to the GGUF reader or
model definitions.

## 4. Core interfaces

The implementation has four concrete seams. They are a design shape, not a
frozen API: names and packaging may change as long as the contracts in section
4.1 hold. There is no generic device interface shared by every backend; device
allocation, streams, and events are expressed by the HIP ABI below.

**Generation runtime (`engine.Runtime`).** The generation loop drives one
loaded model through this interface:

```go
type Runtime interface {
    Reset()
    Forward(tokens []int32) ([]float32, error)
    Step(token int32) ([]float32, error)
    Capacity() int
    VocabSize() int
    Close() error
}
```

`engine` owns this interface; `engine/cpu` (the CPU reference runtime) and the
HIP runtime implement it, and `engine.SpeculativeRuntime` extends it with
per-position logits plus snapshot/restore for exact greedy speculative
decoding. The runtime owns model execution state; the engine owns sampling,
stop handling, timings, and text streaming.

**Serving contracts (`serving.Backend`, `serving.Sequence`).** `serving`
defines the contracts its scheduler consumes:

```go
type Sequence interface {
    Prefill(tokens []int32, final bool) ([]float32, error)
    Decode(token int32) ([]float32, error)
    Snapshot() ([]byte, error)
    Close() error
}

type Backend interface {
    ModelKey() string
    VocabSize() int
    BlockSize() int
    Allocator() *memory.Allocator
    NewSession(table *memory.Table, capacity, position int, state []byte) (Sequence, error)
    CopyBlock(dst, src int) error
    Close() error
}
```

The interfaces are consumer-defined: `serving` owns them, the CPU and HIP
backend adapters implement them, and the scheduler sees no device detail. A
`Sequence` observes cancellation between calls; the manager owns block tables
and prefix-cache references, and `Sequence.Close` releases only per-request
execution resources.

**HIP plan and operator contract.** The Go/HIP seam is the C ABI in
`backend/hip/bridge/yuuka_hip.h`, wrapped by
`backend/hip`. It exports opaque `yuuka_device`, `yuuka_buffer`, `yuuka_stream`,
`yuuka_event`, `yuuka_plan`, and `yuuka_graph` handles, explicit status codes,
and one fixed operator record. The ABI constants the device code also needs
(status codes, dtypes, gate modes, operator flags) live in
`backend/hip/bridge/yuuka_types.h`, which `yuuka_hip.h` includes and the kernel
translation units include instead of the full ABI header:

```c
typedef struct yuuka_op {
    uint32_t code;
    uint32_t flags;
    yuuka_buffer * buf[16];
    uint64_t off[16];
    uint64_t n[6];
    uint32_t u[4];
    float f[4];
} yuuka_op;
```

The planner appends validated operations to a cached plan and submits the plan
or a step of it; Go never sees C++ objects, and a rejected operation is not
appended. Buffers and events are caller-owned opaque handles with explicit
release; the Go wrapper maps each status to an error and keeps the ABI version
check at device open.

**Model and tensor contract.** The model layer exposes typed weight structs
built from GGUF tensor descriptors;
`tensor.DType` and `tensor.Matrix` describe the dtype, block geometry, and byte
range. That is the only tensor metadata the planner and kernels consume. The
model layer must not expose raw packed bytes upward, and device code must not
inspect model metadata.

### 4.1 Interface contracts

These contracts must be explicit in every implementation:

- **Buffer ownership.** Every `Buffer` has one owner. Transfer of ownership and
  the point of release are part of the API, not an implementation detail.
- **Event lifetime.** An event represents completion of one submission. A
  buffer or scratch region may be reused only after the corresponding event has
  completed. `Wait` is idempotent after completion and may be called more than
  once.
- **Error propagation.** Device errors are returned as Go errors with enough
  context to identify the stage, kernel, and shape. Errors must not cross the C
  ABI as panics or C++ exceptions.
- **Device selection.** The target device is chosen when the backend is
  constructed, not implicitly per operator.
- **Replay validity.** Graph replay must validate buffer addresses, shapes, and
  block-table parameters before reuse, or fall back to normal submission.
- **Idempotent cleanup.** `Close` on a runtime, session, or plan must release its
  resources exactly once, including partially initialized plans.

### 4.2 Planning model

Planning inspects the model configuration, backend capabilities, quantization
types, and expected batch shapes before any device allocation. It produces a
plan containing:

- weight buffer bindings and device residency;
- kernel choices and their shape signatures;
- scratch and workspace sizes;
- stream and event structure;
- graph-capture candidates, if supported;
- fallback choices for unsupported operations.

Planning happens at load time and whenever a new shape class requires a new
kernel configuration. It must not perform a cgo call per tensor per token. Chunk
geometry is part of the plan identity: a session caches one prefill plan per
distinct chunk length, the final partial chunk has its own plan, and a change in
chunk geometry invalidates the cached plans.

## 5. Execution model

```text
Open and validate GGUF
        |
Build tokenizer, model config, weight descriptors
        |
Build plan (kernel selection, scratch, residency)
        |
Allocate weights, activation scratch, KV pool, recurrent state
        |
Prefill: prompt chunks -> attention + GEMM -> KV writes
        |
Decode loop: quantized GEMV + paged attention -> logits -> host sampling
        |
Stream tokens / finish / release request resources
```

Key rules:

1. GGUF data is validated before any device allocation.
2. Backbone weights are uploaded once and stay resident for the model lifetime.
3. Prefill and decode share the KV cache but use different operator families:
   prefill runs chunked batched plans, decode runs single-token quantized GEMV
   with per-head attention. Sampling runs on the host over the logits each step
   returns.
4. Sampling policy is a property of the request, not of the device path. A
   future device sampling kernel must fit behind the same interface.
5. Request cancellation releases KV blocks and scratch through the scheduler and
   memory manager, not through ad hoc frees in the API layer. Each request table
   is released exactly once, whether the request completed, was cancelled, or
   failed.
6. The CPU reference path is deliberately simple: it walks the prompt one token
   at a time through the same operators, KV cache, and recurrent-state
   interfaces, so it stays an independent correctness oracle rather than a
   second optimized implementation.

The `qwen4exp` HIP runtime has separate chunked prefill and single-token
decode plans. A last-logit prefill can stop after the final layer writes its
paged keys and values, then run the rest of that layer only for the final
token when logits are requested. Prefill stages packed PLE rows for each
chunk, and decode stages one token before direct submission or graph replay.
The session commits token history and position after device completion.
Replay waits on the stream, so a rejected graph launch can retry through the
direct plan and a failure after submission requires state recovery.

The `qwen4exp` adapter executes the text trunk and binds the trailing MTP
draft head. When `qwen4exp.nextn_predict_layers` is nonzero the adapter binds
the draft block's layer, the `nextn` projections, and the head
hyper-connection, but the text runtime does not execute them: they contribute
no layer state, no KV pages, and no planned operations on the text path, and
the reported topology and memory budget cover the trunk. The HIP runtime
uploads the draft block, exposes a single-row MTP draft step with its own KV
and indexer track, and runs an MTP speculative decode loop used by the
benchmark. The engine's text path still drafts with n-gram lookup rather than
MTP; the `mmproj` vision projector remains outside the runtime.

One `qwen4exp` prefill submission covers at most `qwen4FastPrefillRowCap`
rows, which is 2048 on gfx1151. Any plan with at least
`qwen4FastPrefillMinRows` rows (128) takes the fast route, the quantized
multi-row routes that the diverse-criteria gate accepts; shorter plans,
including a short final chunk, keep the arithmetic of the 16-row submission,
whose row cap stays at `qwen4PrefillRowCap` (128). The fast route drifts from
the FP32 reference on the checkpoints measured so far, so it is gated on
numerics rather than on bitwise equality, and `--prefill-exact` (or
`Options.PrefillFastNumerics` left false) keeps the tier-1 route for A/B and
parity runs. `Options.PrefillRowLimit` overrides the cap for measurement only.
The final layer of the last chunk still crops its
feed-forward network to the single row that can reach the returned logits,
while its sequence mixer runs over the whole chunk. Chunk `i` runs on staging
slot `i%2`: the next chunk's per-layer embedding rows and tokens are gathered
and uploaded into the other slot while the device executes chunk `i`, and the
wait for chunk `i` happens before the next submission.

## 6. Go and HIP boundary

Go must not make a fine-grained cgo call for every tensor operation. The
boundary is designed around planned, batched submission:

```text
Go builds/caches the plan
        |
Go submits a batch or decode step
        |
C ABI shim -> HIP stream/graph -> GPU kernels
        |
Event -> Go completion -> sampling/streaming
```

### 6.1 ABI rules

- Compile HIP/C++ into a standalone shared library with a stable C ABI.
- Expose opaque handles and explicit status codes. Do not expose C++ objects,
  templates, or STL types to Go.
- Version the ABI and reject incompatible libraries at startup.
- Keep kernel launch parameters and device pointers inside the backend; Go sees
  handles, sizes, and status values.
- ABI 21 reports packed BF16 HC down support for the opened device and native
  build through `yuuka_device_info`.
- ABI 22 adds the packed HC activation flag to the existing packed HC down GEMM.
  The plan validates and marks its preceding norm when the GEMM is appended.
- ABI 23 adds the F16 WMMA routed-expert prefill ops `MOE_GATE_UP_F16` and
  `MOE_DOWN_F16` with their compact-assignment argument layouts.
- ABI 24 adds the wide F16 dense GEMM path `YUUKA_GEMM_PATH_F16_128` to the
  existing `GEMM` opcode. It takes Q8_0, BF16, or F16 weights with FP32
  activations at 128 or more rows.
- ABI 27 adds the two flags of the Phase 7 register-resident routed-expert
  route on the existing `MOE_GATE_UP_F16` / `MOE_DOWN_F16` opcodes:
  `YUUKA_OP_FLAG_MOE_F16_REFERENCE` selects the LDS weight-block reference
  route and `YUUKA_OP_FLAG_MOE_OUT_F16` writes the down rows as F16. No opcode
  was added.
- ABI 28 adds `MOE_REDUCE_HC_COMBINE_Q8`, the Phase 7 fusion of the
  routed-expert reduce, the hyper-connection residual update, and the next
  mixer's norm, Q8_1 quantization, and injection into one pass over the expert
  rows. It reuses `YUUKA_OP_FLAG_MOE_OUT_F16` for F16 expert rows and carries
  the norm-operand selection in `u[1]`.
- ABI 29 adds `YUUKA_OP_FLAG_F16_ACT` to the wide F16 dense GEMM path: buf1 is
  a pre-converted F16 activation copy, and `u[2]`/`u[3]` select the 128- or
  256-channel tile and the 256- or 512-thread wave layout. The F16 copy is the
  round-to-nearest image of the FP32 activations, so the route stays
  bit-identical to the FP32-activation form.
- ABI 30 adds `YUUKA_OP_FLAG_QSA_SINGLE_ROW` to `QSA_ATTENTION`: the 8:1 group
  keeps the single-row sparse WMMA tile instead of the four-query packed tile.
  No opcode was added.
- ABI 31 adds the fused SSM convolution. `YUUKA_OP_FLAG_SSM_CONV` lets the wide
  F16 dense GEMM epilogue apply the four-tap depthwise convolution and write the
  raw tile-boundary rows and the FP32 taps through the extra buffer slots;
  `YUUKA_OP_FLAG_SSM_CONV_APPLIED` lets `RECURRENT_CHUNK` patch that projection's
  boundary rows and skip the standalone convolution. No opcode was added.
- ABI 32 removes `yuuka_gemm_mmq_packed`, the benchmark-only predecoded Q6_K
  entry point. Its packed tile layout had no production producer or consumer;
  the `yuuka_q6k_prepack` benchmark prototype and the packed sweep cells were
  removed with it. No opcode was added or removed.
- ABI 25 adds the Qwen4 Q8_0 `HC_NORM_QUANT_Q8` and `HC_UP_READ_MIX_Q8` prefill
  hyper-connection ops. The chunk-policy and QSA
  work above it is plan-level selection and reuses existing opcodes.
- ABI 33 adds the `route` selector to `yuuka_op` (with a reserved alignment
  word) and expresses the MoE expert and LM head variants as routes on their
  base opcodes: `MOE_GATE_UP`/`MOE_DOWN` take `YUUKA_ROUTE_MOE_{GROUPED,
  GROUPED_WS,Q8,MMQ,F16,SELECTED}`, and `LM_HEAD` takes
  `YUUKA_ROUTE_LM_HEAD_{STREAMING,WIDE}`. The eleven variant opcodes
  (`MOE_GATE_UP_*`, `MOE_DOWN_*`, `LM_HEAD_WS`) are deprecated but still
  dispatch through the same validators for the compatibility window; the Go
  planner emits the base opcode plus the route, so a new route no longer adds
  an opcode. A later bump removes the deprecated values.

ABI 17 lets a prefill HC norm write a packed BF16 copy alongside its FP32
output. ABI 19 lets both HC norm forms accumulate the four-channel injection
gate from the exact FP32 normalized registers into a caller-owned ping-pong
buffer, and lets the norm omit its FP32 copy when that fused injection is
active. The planner alternates the two injection buffers so a single plan
operation reads one and writes the other. The fused up/mix operation writes the
mixed row into the existing plan buffer. Compact MoE tiling and native sparse
QSA reuse device-local LDS within their existing operations. The operator and
dispatch details are described in the
[kernel contracts](kernels.md#57-hyper-connections).

### 6.2 Memory safety rules

- GPU asynchronous work must not hold raw pointers into Go-managed memory unless
  the memory is pinned and its lifetime is guaranteed for the entire operation.
- Prefer persistent data in backend-managed buffers, with events coordinating
  reuse and release.
- Host/device transfers must have a defined completion point. A host buffer may
  only be reused once the transfer that reads it has completed.
- Every path that can fail after partial allocation must have a cleanup path
  that releases all acquired buffers and streams.

### 6.3 Target abstractions

| Abstraction | Purpose | Design constraint |
| --- | --- | --- |
| `Device`, `Stream`, `Event` | Execution and synchronization | Explicit streams only; no reliance on a default stream; one event per submission |
| `DeviceBuffer` | Device allocation with explicit lifetime | Single owner, explicit release, no reuse before completion |
| `HostPinnedBuffer`, `MappedBuffer` | Allocation classes with different performance and lifetime rules | Used only where a measurement justifies the class, with lifetime guaranteed for the operation |
| `GraphExecutable`, `GraphReplay` | Cached launch graphs for stable shapes | Validate addresses, shapes, and block tables before replay; fall back on mismatch |
| Weight, activation, and KV allocators | Per-class allocation policies | Sized during planning, not per launch; KV policy is paged |
| Shape signature and dispatch selectors | Dispatch and tuning lookup | Keyed by dtype, shape class, and row class; values come from measured tables for the target device |
| Backend capabilities | Capability negotiation and unsupported-operation fallback | Consulted during planning; unsupported combinations fail explicitly |

## 7. Memory model

### 7.1 UMA is not a free pass

The APU shares physical memory between CPU and GPU, but allocation paths are not
equivalent. The implementation must measure, for the target system:

- device allocations;
- host pinned allocations;
- mapped/host-visible allocations;
- any available unified-memory mechanisms;
- bandwidth, prefetch behavior, page migration, and synchronization cost.

The allocation policy per buffer class is chosen from those measurements, not
from the assumption that zero-copy access is optimal.

### 7.2 Pools

| Pool | Contents | Lifetime | Policy requirement |
| --- | --- | --- | --- |
| **Weights** | Quantized weights, embedding tables, output head | Model lifetime | Device-resident and uploaded once; addresses stay stable while the model is loaded |
| **Activation** | Layer scratch, attention workspace, logits | Per step or per batch | Reused across layers and sized from the plan; no per-kernel allocation in the hot path |
| **KV cache** | Key/value blocks | Request lifetime, with prefix-cache sharing | Paged block allocator with F32, F16, or Q8_0 rows, addressed through a block table; see [serving.md](serving.md) |
| **Staging** | Host/device transfer buffers | Transient | Reused with explicit synchronization; the class of each staging buffer follows section 7.1 |
| **Graph workspace** | Stable-address buffers for replay | Session lifetime | Address stability is required while a captured graph is installed |

### 7.3 KV cache summary

The KV cache is a paged pool addressed by allocator block ID. A request owns a
block table covering its prompt plus output budget; the model code sees only the
logical position, never the physical block layout. Positions are resolved
through the block table by attention and by KV writes. Recurrent convolution and
matrix state are the exception: they stay contiguous per session and are
snapshotted when a prefix is shared.

The `qwen4exp` runtime keeps the PLE embedding table in the reader's host
mapping and uploads only the selected packed rows into a reusable staging
buffer. For HIP prefill chunks of at least 128 tokens, the host gathers rows
in eight independent segments with the preceding tokens for each segment.
The first such chunk applies Linux `MADV_RANDOM` to the mapping pages wholly
inside the PLE tensor. Single-token decode and smaller chunks gather serially.
The device budget includes the packed backbone, main KV, compressed indexer
pools, and activations. Open checks the budget against device memory and Linux
`MemAvailable`, retaining an OS/runtime reserve. Startup copies packed weights
through bounded reusable staging, with the temporary device span included in
admission and released before sessions open. Keep the reader open through
model close.

The main KV and compressed indexer pools share the page table. Copying a page
copies both tracks. A `YQ4S` v1 snapshot contains the non-paged PLE, recurrent,
and incomplete indexer state. Restore requires the matching pages and
absolute position.

The storage format is a per-run choice among F32, F16, and Q8_0, using the same
block table and the same kernel entry points. The block size is configurable.
Block allocation, reference counting, prefix sharing, cancellation, and eviction
are specified in [serving.md](serving.md).

## 8. Backends and fallback

| Backend | Role | Requirement |
| --- | --- | --- |
| HIP GPU | Primary execution path | Implements the full prefill and decode graph for every supported architecture; device errors are reported, never suppressed |
| CPU reference | Correctness oracle and required fallback | Implements the same operators and the same KV and recurrent-state interfaces, and is the default when no device path is selected |
| XDNA NPU | Optional heterogeneous acceleration | May report capabilities and fall back to the GPU; must never be a dependency of the GPU-only path; see [npu.md](npu.md) |

Planning validates supported dtypes, quantization types, batch limits, graph
eligibility, and buffer shapes per operation, consulting the backend capability
description. If a kernel or dtype is unsupported, the planner either selects a
measured dispatch path or fails during planning with a precise diagnostic.
Silent numerical substitution is not allowed, and a rejected operation is never
appended to a plan.

Reserved for future extension:

- `Subgraph` and `DeviceAffinity` for multi-device partitioning;
- `Transfer` and `Event` for cross-device dependencies;
- NPU-specific weight formats and model copies.

These interfaces must remain optional so the GPU-only release does not depend on
NPU toolchain availability.

## 9. Key decisions

| Question | Decision |
| --- | --- |
| GPU kernels in pure Go? | No. Go owns the runtime; HIP/C++ owns device computation. |
| Depend on GGML? | No GGML inference engine. Use GGUF documentation and reference implementations only for format and result validation. |
| rocBLAS/rocWMMA? | Initial baseline and fallback; replace hot paths with purpose-built kernels incrementally. |
| General graph compiler? | No in the first release. A lightweight, cached execution plan is sufficient. |
| Develop CPU, GPU, and NPU simultaneously? | GPU first, CPU reference for correctness, NPU later. |
| First model? | Qwen3.5-4B hybrid (`qwen35`), Q4_K_M GGUF. |
| Optimization order | End-to-end loop → quantized GEMV → WMMA quantized GEMM → attention → scheduler. |
| NPU scheduling in the first release? | No. Reserve backend and event abstractions only. |
| When to add HIP Graph? | After the plain stream path is stable and profiling shows launch overhead is significant. |

## 10. Open design questions

These require implementation experiments or explicit decisions. The current
decision is recorded with each question; reopening one requires new
measurements or a scope change recorded in the same change.

1. **Buffer and event ownership syntax.** Buffers are caller-owned opaque C
   handles with explicit release; the Go wrapper makes `Close` idempotent. An
   event represents one submission, and `Wait` may be called more than once;
   implementations must make it idempotent after completion. Plans do not own
   bound buffers, and the design does not require an arena allocator.
2. **Allocation policy per class.** Weights, activations, KV, and recurrent
   state are device allocations; mapped host memory is measured but is not a
   default path. Upload strategy follows the measurements required by section
   7.1. Revisit only with a measured prefetch or migration win.
3. **Graph replay mutation.** Capture is per session for the decode shape.
   Token and position reach the device through a device-resident dynamic
   buffer; replay validates the session, position, and block-table coverage and
   falls back to stream submission on any failure. Replay is opt-in: it is
   enabled only when profiling shows launch overhead is material.
4. **Dispatch decisions.** Measured thresholds are encoded in explicit Go
   selectors keyed by dtype, shape class, and row class, derived from the
   checked-in sweep harness and recorded in the benchmark reports. There is no
   runtime autotuner and no device table registry; adding a device means
   re-running the sweeps and updating the selectors and their tests. Values
   measured on another RDNA part are not accepted.
5. **Fallback semantics.** Unsupported dtype/shape combinations fail during
   planning with a capability error; silent numerical substitution is
   forbidden. A library GEMM may be selected for prefill only through a measured
   decision. Decode stays on fused quantized GEMV.
6. **Prefix-cache eviction.** LRU, with reference-counted blocks: an entry
   releases only its own reference while request-held references keep shared
   blocks alive. Entry and block caps are configurable, and allocator pressure
   invokes the cache before allocation fails.
7. **Mixed-shape batching.** The scheduler interleaves per-request plans on one
   stream. Fusing several decode requests, or prefill plus decode, into one
   kernel batch is not part of the first release: it needs per-lane block tables
   and sequence lengths.
8. **NPU integration boundary.** Future task; not scheduled. The NPU backend
   reports capabilities and a fallback decision only. Execution, graph
   compilation, and subgraph splitting are out of scope until the activation
   criteria in [npu.md](npu.md) are met on the reference host.

## 11. Extensibility rules

- **New architecture:** add a metadata adapter and a model builder. Do not add
  architecture-specific branches to the GGUF reader or to the HIP runtime.
- **New quantization type:** add reader support, a dtype descriptor, dequant,
  GEMV and GEMM kernels, and planner entries. The model layer must not inspect
  raw packed bytes.
- **New backend:** implement `engine.Runtime` and, when serving, the
  `serving.Backend`/`serving.Sequence` contracts; bind device resources through
  the HIP ABI or an equivalent wrapper. Do not modify the scheduler.
- **New kernel:** add its shape validation to plan construction, its dispatch
  rule to the selectors, correctness tests, and a performance baseline. The
  planner selects it only when its preconditions hold.
- **New API surface:** add it in the transport layer and map it to scheduler
  requests. Do not bypass admission or KV budgeting.
