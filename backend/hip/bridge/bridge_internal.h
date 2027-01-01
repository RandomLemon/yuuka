// Internal contract between the bridge translation units.
//
// The public boundary is yuuka_hip.h. Everything declared here has internal
// linkage in practice: the library is built with hidden visibility, so these
// symbols never leave libyuuka_hip.so. The header exists because the plan
// validator/dispatcher table lives in bridge.cpp while the per-family
// validators and launchers live in the bridge_*.cpp translation units.
#ifndef YUUKA_BRIDGE_INTERNAL_H
#define YUUKA_BRIDGE_INTERNAL_H

#include "op_schema_gen.h"
#include "yuuka_hip.h"

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <vector>

struct yuuka_device {
    hipDeviceProp_t prop;
    int index;
};

// A buffer handle is retained once per plan/graph slot that references it.
// yuuka_buffer_free marks released and drops the caller's reference; device
// memory is freed only when the last reference is released. While refs > 0,
// ptr and the struct stay alive even after the caller freed its handle.
struct yuuka_buffer {
    void * ptr;
    uint64_t bytes;
    int device_index = -1;
    std::atomic<int> refs{1};
    std::atomic<bool> released{false};
};

struct yuuka_stream {
    hipStream_t stream;
    int device_index = -1;
    void * bf16_blas = nullptr;
    std::mutex bf16_blas_mutex{};
    // Per-stream F16 GEMM and prefill BLAS attention rocBLAS handles. Each is
    // created with its stream set and accessed under its own mutex, then
    // destroyed in yuuka_stream_destroy.
    void * blas_f16 = nullptr;
    std::mutex blas_f16_mutex{};
    void * attn_blas = nullptr;
    std::mutex attn_blas_mutex{};
};

struct yuuka_event {
    hipEvent_t event;
    int device_index = -1;
};

// One side-stream schedule range. [begin, end) executes on the side stream
// between the fork event recorded on the main stream and the join event
// recorded on the side stream; the main stream waits for the join event before
// operation join. The plan owns both events.
struct parallel_range {
    size_t begin = 0;
    size_t end = 0;
    size_t join = 0;
    hipEvent_t fork_event = nullptr;
    hipEvent_t join_event = nullptr;
};

struct yuuka_plan {
    std::vector<yuuka_op> ops;
    bool gfx1151 = false;
    int device_index = -1;
    std::vector<parallel_range> parallel;
    // Dedicated plan-owned event for error-path side-to-main synchronization,
    // so a failed range join_event can never leave main racing side work.
    hipEvent_t error_event = nullptr;
};

struct yuuka_graph {
    hipGraph_t graph;
    hipGraphExec_t exec;
    int device_index = -1;
    // One reference per captured slot buffer plus the dynamic buffer, so
    // device addresses baked into exec stay allocated until graph destroy.
    std::vector<yuuka_buffer *> bound_buffers;
};

extern thread_local std::string g_last_error;

yuuka_status fail(yuuka_status status, const char * format, ...) noexcept;
void set_error(const char * format, ...) noexcept;

template <typename Fn>
yuuka_status guard(Fn && fn) noexcept {
    try {
        return fn();
    } catch (const std::bad_alloc &) {
        return fail(YUUKA_ERR_INTERNAL, "host allocation failed");
    } catch (const std::exception & e) {
        return fail(YUUKA_ERR_INTERNAL, "unexpected exception: %s", e.what());
    } catch (...) {
        return fail(YUUKA_ERR_INTERNAL, "unexpected non-standard exception");
    }
}

// DeviceGuard switches to device_index for its lifetime and restores the
// caller's previous current device on scope exit, including error returns.
class DeviceGuard {
public:
    explicit DeviceGuard(int device_index) noexcept {
        if (device_index < 0) {
            return;
        }
        if (hipGetDevice(&prev_) != hipSuccess) {
            return;
        }
        if (prev_ != device_index &&
            hipSetDevice(device_index) == hipSuccess) {
            restore_ = true;
        }
    }
    ~DeviceGuard() noexcept {
        if (restore_) {
            (void)hipSetDevice(prev_);
        }
    }
    DeviceGuard(const DeviceGuard &) = delete;
    DeviceGuard & operator=(const DeviceGuard &) = delete;

private:
    int prev_ = -1;
    bool restore_ = false;
};
const char * hip_error(hipError_t err);
bool is_gfx1151(const char * arch);

// Scope guards for HIP handles acquired before host ownership is committed.
// Each releases only while handle != nullptr; release() relinquishes ownership
// after the owning object has been constructed and published.
struct DevicePtrGuard {
    void * ptr = nullptr;
    ~DevicePtrGuard() {
        if (ptr != nullptr) {
            (void)hipFree(ptr);
        }
    }
    void release() noexcept { ptr = nullptr; }
    DevicePtrGuard() = default;
    DevicePtrGuard(const DevicePtrGuard &) = delete;
    DevicePtrGuard & operator=(const DevicePtrGuard &) = delete;
};

struct StreamGuard {
    hipStream_t stream = nullptr;
    ~StreamGuard() {
        if (stream != nullptr) {
            (void)hipStreamDestroy(stream);
        }
    }
    void release() noexcept { stream = nullptr; }
    StreamGuard() = default;
    StreamGuard(const StreamGuard &) = delete;
    StreamGuard & operator=(const StreamGuard &) = delete;
};

struct EventGuard {
    hipEvent_t event = nullptr;
    ~EventGuard() {
        if (event != nullptr) {
            (void)hipEventDestroy(event);
        }
    }
    void release() noexcept { event = nullptr; }
    EventGuard() = default;
    EventGuard(const EventGuard &) = delete;
    EventGuard & operator=(const EventGuard &) = delete;
};

struct GraphGuard {
    hipGraph_t graph = nullptr;
    ~GraphGuard() {
        if (graph != nullptr) {
            (void)hipGraphDestroy(graph);
        }
    }
    void release() noexcept { graph = nullptr; }
    GraphGuard() = default;
    GraphGuard(const GraphGuard &) = delete;
    GraphGuard & operator=(const GraphGuard &) = delete;
};

struct GraphExecGuard {
    hipGraphExec_t exec = nullptr;
    ~GraphExecGuard() {
        if (exec != nullptr) {
            (void)hipGraphExecDestroy(exec);
        }
    }
    void release() noexcept { exec = nullptr; }
    GraphExecGuard() = default;
    GraphExecGuard(const GraphExecGuard &) = delete;
    GraphExecGuard & operator=(const GraphExecGuard &) = delete;
};

// Buffer retention helpers shared by the lifecycle, plan, and graph units.
void retain_buffer(yuuka_buffer * buf);
yuuka_status release_buffer(yuuka_buffer * buf);

// CleanupErrors remembers the first failing cleanup status and its message so
// later failures in a multi-resource destructor cannot overwrite the cause
// reported to the caller.
struct CleanupErrors {
    yuuka_status first = YUUKA_OK;
    char msg[512] = {};

    void record(yuuka_status st) {
        if (st != YUUKA_OK && first == YUUKA_OK) {
            first = st;
            std::snprintf(msg, sizeof(msg), "%s", yuuka_last_error());
        }
    }
    void hip(hipError_t err, const char * what) {
        if (err != hipSuccess) {
            fail(YUUKA_ERR_DEVICE, "%s: %s", what, hip_error(err));
            record(YUUKA_ERR_DEVICE);
        }
    }
    yuuka_status finish() const {
        if (first != YUUKA_OK) {
            return fail(first, "%s", msg);
        }
        return YUUKA_OK;
    }
};

// BufferRefList accumulates buffer references with strong exception safety:
// each entry is pushed before its ref is retained, so an allocation failure
// releases only the refs already committed. release_all() is also used at
// graph destruction.
struct BufferRefList {
    std::vector<yuuka_buffer *> refs;

    void add(yuuka_buffer * buf) {
        if (buf == nullptr || buf->ptr == nullptr) {
            return;
        }
        refs.push_back(buf);
        retain_buffer(buf);
    }
    void release_all() noexcept {
        for (yuuka_buffer * buf : refs) {
            (void)release_buffer(buf);
        }
        refs.clear();
    }
    ~BufferRefList() { release_all(); }
    BufferRefList() = default;
    BufferRefList(const BufferRefList &) = delete;
    BufferRefList & operator=(const BufferRefList &) = delete;
};

yuuka_status check_plan_buffers(const yuuka_plan * plan);
bool same_device(const yuuka_stream * left, const yuuka_stream * right);
yuuka_status check_plan_streams(const yuuka_plan * plan, const yuuka_stream * stream,
                                const yuuka_stream * side_stream);
yuuka_status execute_op(yuuka_op const & op, int32_t token, uint32_t position,
                        yuuka_stream * owner, const int32_t * dynamic = nullptr);

struct plan_span {
    uint64_t bytes;
    uint64_t alignment;
    bool writable = false;
    bool optional = false;
};

// span_spec describes one slot-indexed span requirement. Slot i is checked
// against op.off[i] for range and alignment; overlap checks compare the
// resolved byte ranges so disjoint slices of one buffer are allowed.
struct span_spec {
    int slot;
    uint64_t bytes;
    uint64_t alignment;
    bool writable = false;
    bool optional = false;
};

struct slot_pair {
    int a;
    int b;
};

// checked arithmetic helpers for dimensions that later narrow to int.
bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t * out) noexcept;
bool checked_add_u64(uint64_t a, uint64_t b, uint64_t * out) noexcept;
inline bool fits_i32(uint64_t v) { return v <= uint64_t(INT32_MAX); }

struct qsa_extent {
    uint64_t rows;
    uint64_t ratio;
    uint64_t displacement;
};

// One descriptor row per opcode. The validator, dispatch, and graph-capture
// policy are registered together so a new opcode cannot be half-wired.
struct OpContext {
    int32_t token;
    uint32_t position;
    yuuka_stream * owner;
    const int32_t * dynamic;
};

enum class CapturePolicy { Replay, Never, QSARow1, Route };

struct OpDesc {
    uint32_t code; // numeric opcode for static index parity checks
    // name is the ops.def base short name, used to attribute a launch failure
    // to the operation that could not launch.
    const char * name;
    yuuka_status (*validate)(const yuuka_op *, bool gfx1151);
    yuuka_status (*dispatch)(const yuuka_op &, const OpContext &);
    CapturePolicy capture;
};

// op_desc returns the descriptor row for an active op code. Callers validate
// the code range before indexing, matching the kOpDesc definition unit.
const OpDesc & op_desc(uint32_t code) noexcept;

// op_ptr resolves a slot of the op to a device pointer. Optional slots that the
// op leaves null resolve to null so a launcher can select a fallback path.
template <typename T>
T * op_ptr(yuuka_op const & op, int index) {
    if (op.buf[index] == nullptr) {
        return nullptr;
    }
    return reinterpret_cast<T *>(static_cast<uint8_t *>(op.buf[index]->ptr) + op.off[index]);
}

// Shared shape and range checks used by more than one family.
bool check_gemv_shapes(uint64_t n_in, uint32_t dtype);
// check_op_field_attr applies one declared per-field encoding attribute to op.
// An unset sentinel is exempt from the bounds and is rejected only when the
// field is required; a value outside the declared bounds is an invalid
// argument, and so is a NaN or an infinity in a bounded f[] field.
yuuka_status check_op_field_attr(const yuuka_op & op, const yuuka::OpFieldAttrDesc & attr);
// check_op_field_attrs applies every declared attribute of the row that serves
// op. A route with its own field row replaces the base row, exactly as it
// replaces the base fields, so it never inherits the base attributes.
yuuka_status check_op_field_attrs(const yuuka_op & op);
bool checked_row_bytes(uint64_t n_in, uint32_t dtype, uint64_t * out);
// MoeIqStatus classifies the Q8_1 expert route's dtype and width rule for one
// width: a dtype the route cannot decode is unsupported, while a decodable
// dtype whose width violates its block alignment is an invalid argument.
enum class MoeIqStatus { Ok, Unsupported, Misaligned };
MoeIqStatus moe_iq_dtype_status(uint64_t n_in, uint32_t dtype);
bool check_moe_dtype(uint64_t n_in, uint32_t dtype);
bool moe_row_bytes(uint64_t n_in, uint32_t dtype, uint64_t * out);
bool kv_dtype_ok(uint32_t dtype);
bool kv_row_bytes(uint32_t dtype, uint64_t kv_dim, uint64_t * out);
bool kv_pool_bytes(uint32_t dtype, uint64_t blocks, uint64_t block_size,
                   uint64_t kv_dim, uint64_t * out);
bool checked_float_bytes(uint64_t elements, uint64_t * out);
bool buffer_range_ok(const yuuka_buffer * buf, uint64_t offset, uint64_t bytes);
yuuka_status check_event_stream(const yuuka_event * ev, const yuuka_stream * stream);
bool aligned_op_range(const yuuka_op & op, int slot, uint64_t bytes, uint64_t alignment);
yuuka_status check_q8_1_layout(uint64_t n, uint64_t batch, const yuuka_buffer * qs,
                               uint64_t qs_offset, const yuuka_buffer * ds,
                               uint64_t ds_offset);
bool range_elements(const yuuka_buffer * buf, uint64_t offset, uint64_t rows,
                    uint64_t stride, uint64_t width);
// float_exact_uint reads a non-negative integer stored in an FP32 op field, the
// form the ABI uses for integer parameters that have no integer slot left.
bool float_exact_uint(float value, uint64_t * out);
// float_finite reports whether a float op field is finite, the precondition for
// a field whose sign and magnitude are both meaningful, such as a scale.
bool float_finite(float value);
uint64_t paged_blocks(uint64_t capacity, uint64_t block_size);
yuuka_status validate_plan_spans(const yuuka_op & op, std::initializer_list<plan_span> spans);
yuuka_status validate_op_spans(const yuuka_op & op, const span_spec * specs, size_t count,
                               const slot_pair * allowed_aliases, size_t allowed_count);
yuuka_status validate_op_spans(const yuuka_op & op, const span_spec * specs, size_t count,
                               std::initializer_list<slot_pair> allowed_aliases = {});
yuuka_status validate_op_spans(const yuuka_op & op, std::initializer_list<span_spec> specs,
                               std::initializer_list<slot_pair> allowed_aliases = {});
qsa_extent qsa_dimensions(const yuuka_op & op);

// Validators and dispatchers referenced by the opcode table in bridge.cpp; entries may be shared across opcodes.
yuuka_status dispatch_add(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_argmax(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_attention(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_attention_paged(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_attention_prefill(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_attention_prefill_paged(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_cast_bf16(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_cast_f16(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_conv1d(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_conv_l2norm(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_copy(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_dequant_f16(const yuuka_op & op, const OpContext & ctx);
yuuka_status validate_dynamic_advance(const yuuka_op * op, bool gfx1151);
yuuka_status dispatch_dynamic_advance(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_embedding(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_embedding_batch(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_gated_rmsnorm(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_gdn(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_gemm(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_gemm_swiglu(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_gemm_swiglu_q8_tiled(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_gemv(const yuuka_op & op, const OpContext & ctx);
yuuka_status validate_lm_head_route(const yuuka_op * op, bool gfx1151);
yuuka_status dispatch_lm_head_route(const yuuka_op & op, const OpContext & ctx);
yuuka_status validate_moe_gate_up_route(const yuuka_op * op, bool gfx1151);
yuuka_status dispatch_moe_gate_up_route(const yuuka_op & op, const OpContext & ctx);
yuuka_status validate_moe_down_route(const yuuka_op * op, bool gfx1151);
yuuka_status dispatch_moe_down_route(const yuuka_op & op, const OpContext & ctx);
// Route switches select the base opcode's validator and launcher by route.
yuuka_status validate_gemv_route(const yuuka_op * op, bool gfx1151);
yuuka_status dispatch_gemv_route(const yuuka_op & op, const OpContext & ctx);
yuuka_status validate_rmsnorm_route(const yuuka_op * op, bool gfx1151);
yuuka_status dispatch_rmsnorm_route(const yuuka_op & op, const OpContext & ctx);
yuuka_status validate_rmsnorm_heads_route(const yuuka_op * op, bool gfx1151);
yuuka_status dispatch_rmsnorm_heads_route(const yuuka_op & op, const OpContext & ctx);
yuuka_status validate_rope_route(const yuuka_op * op, bool gfx1151);
yuuka_status dispatch_rope_route(const yuuka_op & op, const OpContext & ctx);
yuuka_status validate_embedding_route(const yuuka_op * op, bool gfx1151);
yuuka_status dispatch_embedding_route(const yuuka_op & op, const OpContext & ctx);
yuuka_status validate_kv_write_route(const yuuka_op * op, bool gfx1151);
yuuka_status dispatch_kv_write_route(const yuuka_op & op, const OpContext & ctx);
yuuka_status validate_attention_route(const yuuka_op * op, bool gfx1151);
yuuka_status dispatch_attention_route(const yuuka_op & op, const OpContext & ctx);
yuuka_status validate_attention_prefill_route(const yuuka_op * op, bool gfx1151);
yuuka_status dispatch_attention_prefill_route(const yuuka_op & op, const OpContext & ctx);
yuuka_status validate_moe_route_route(const yuuka_op * op, bool gfx1151);
yuuka_status dispatch_moe_route_route(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_gemv_batch(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_gemv_pair(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_gemv_q8_1(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_gemv_residual(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_hc_concat(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_hc_write_norm_quant_q8(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_hc_norm(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_hc_norm_quant_q8(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_hc_read_mix(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_hc_replicate(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_hc_scale_silu(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_hc_up_read_mix(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_hc_up_read_mix_q8(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_hc_write_combine(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_hc_write_norm(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_kv_write(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_kv_write_batch(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_l2norm(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_lm_head(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_lm_head_ws(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_moe_down(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_moe_down_f16(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_moe_down_grouped_ws(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_moe_down_mmq(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_moe_down_q8(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_moe_down_selected(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_moe_gate_up(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_moe_gate_up_f16(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_moe_gate_up_grouped_ws(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_moe_gate_up_mmq(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_moe_gate_up_q8(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_moe_gate_up_selected(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_moe_reduce_add(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_moe_reduce_hc_combine_q8(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_moe_route(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_moe_route_selected(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_moe_shared_add(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_ple_conv_add(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_ple_dequant(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_ple_gate_mul(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_prefill_q8_0_pair(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_qsa_indexer_write(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_quant_q8_1(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_recurrent_chunk(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_recurrent_token(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_rmsnorm(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_rmsnorm_batch(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_rmsnorm_heads(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_rmsnorm_heads_batch(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_rope(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_rope_batch(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_scale(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_silu_mul(const yuuka_op & op, const OpContext & ctx);
yuuka_status dispatch_silu_mul_quant_q8_1(const yuuka_op & op, const OpContext & ctx);
yuuka_status validate_add(const yuuka_op * op, bool gfx1151);
yuuka_status validate_argmax(const yuuka_op * op, bool gfx1151);
yuuka_status validate_attention(const yuuka_op * op, bool gfx1151);
yuuka_status validate_attention_paged(const yuuka_op * op, bool gfx1151);
yuuka_status validate_attention_prefill(const yuuka_op * op, bool gfx1151);
yuuka_status validate_attention_prefill_paged(const yuuka_op * op, bool gfx1151);
yuuka_status validate_cast_bf16(const yuuka_op * op, bool gfx1151);
yuuka_status validate_cast_f16(const yuuka_op * op, bool gfx1151);
yuuka_status validate_conv1d(const yuuka_op * op, bool gfx1151);
yuuka_status validate_conv_l2norm(const yuuka_op * op, bool gfx1151);
yuuka_status validate_dequant_f16(const yuuka_op * op, bool gfx1151);
yuuka_status validate_embedding(const yuuka_op * op, bool gfx1151);
yuuka_status validate_embedding_batch(const yuuka_op * op, bool gfx1151);
yuuka_status validate_gated_rmsnorm(const yuuka_op * op, bool gfx1151);
yuuka_status validate_gdn(const yuuka_op * op, bool gfx1151);
yuuka_status validate_gemm(const yuuka_op * op, bool gfx1151);
yuuka_status validate_gemm_swiglu(const yuuka_op * op, bool gfx1151);
yuuka_status validate_gemm_swiglu_q8_tiled(const yuuka_op * op, bool gfx1151);
yuuka_status validate_gemv(const yuuka_op * op, bool gfx1151);
yuuka_status validate_gemv_batch(const yuuka_op * op, bool gfx1151);
yuuka_status validate_gemv_pair(const yuuka_op * op, bool gfx1151);
yuuka_status validate_gemv_q8_1(const yuuka_op * op, bool gfx1151);
yuuka_status validate_gemv_residual(const yuuka_op * op, bool gfx1151);
yuuka_status validate_hc_concat(const yuuka_op * op, bool gfx1151);
yuuka_status validate_hc_replicate(const yuuka_op * op, bool gfx1151);
yuuka_status validate_kv_write(const yuuka_op * op, bool gfx1151);
yuuka_status validate_kv_write_batch(const yuuka_op * op, bool gfx1151);
yuuka_status validate_kv_write_batch_paged(const yuuka_op * op, bool gfx1151);
yuuka_status validate_kv_write_paged(const yuuka_op * op, bool gfx1151);
yuuka_status validate_l2norm(const yuuka_op * op, bool gfx1151);
yuuka_status validate_lm_head(const yuuka_op * op, bool gfx1151);
yuuka_status validate_lm_head_ws(const yuuka_op * op, bool gfx1151);
yuuka_status validate_moe_down(const yuuka_op * op, bool gfx1151);
yuuka_status validate_moe_down_f16(const yuuka_op * op, bool gfx1151);
yuuka_status validate_moe_down_grouped_ws(const yuuka_op * op, bool gfx1151);
yuuka_status validate_moe_down_mmq(const yuuka_op * op, bool gfx1151);
yuuka_status validate_moe_down_q8(const yuuka_op * op, bool gfx1151);
yuuka_status validate_moe_down_selected(const yuuka_op * op, bool gfx1151);
yuuka_status validate_moe_gate_up(const yuuka_op * op, bool gfx1151);
yuuka_status validate_moe_gate_up_f16(const yuuka_op * op, bool gfx1151);
yuuka_status validate_moe_gate_up_grouped_ws(const yuuka_op * op, bool gfx1151);
yuuka_status validate_moe_gate_up_mmq(const yuuka_op * op, bool gfx1151);
yuuka_status validate_moe_gate_up_q8(const yuuka_op * op, bool gfx1151);
yuuka_status validate_moe_gate_up_selected(const yuuka_op * op, bool gfx1151);
yuuka_status validate_moe_reduce_add(const yuuka_op * op, bool gfx1151);
yuuka_status validate_moe_reduce_hc_combine_q8(const yuuka_op * op, bool gfx1151);
yuuka_status validate_moe_route(const yuuka_op * op, bool gfx1151);
yuuka_status validate_moe_route_selected(const yuuka_op * op, bool gfx1151);
yuuka_status validate_moe_shared_add(const yuuka_op * op, bool gfx1151);
yuuka_status validate_ple_dequant(const yuuka_op * op, bool gfx1151);
yuuka_status validate_prefill_q8_0_pair(const yuuka_op * op, bool gfx1151);
yuuka_status validate_qsa_indexer_write(const yuuka_op * op, bool gfx1151);
yuuka_status validate_quant_q8_1(const yuuka_op * op, bool gfx1151);
yuuka_status validate_recurrent_chunk(const yuuka_op * op, bool gfx1151);
yuuka_status validate_recurrent_token(const yuuka_op * op, bool gfx1151);
yuuka_status validate_rmsnorm(const yuuka_op * op, bool gfx1151);
yuuka_status validate_rmsnorm_batch(const yuuka_op * op, bool gfx1151);
yuuka_status validate_rmsnorm_heads(const yuuka_op * op, bool gfx1151);
yuuka_status validate_rmsnorm_heads_batch(const yuuka_op * op, bool gfx1151);
yuuka_status validate_rope(const yuuka_op * op, bool gfx1151);
yuuka_status validate_rope_batch(const yuuka_op * op, bool gfx1151);
yuuka_status validate_scale(const yuuka_op * op, bool gfx1151);
yuuka_status validate_silu_mul(const yuuka_op * op, bool gfx1151);
yuuka_status validate_silu_mul_quant_q8_1(const yuuka_op * op, bool gfx1151);

#endif // YUUKA_BRIDGE_INTERNAL_H
