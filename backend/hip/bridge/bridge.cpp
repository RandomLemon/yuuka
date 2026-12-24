#include "bridge_internal.h"

#include "yuuka_kernels.h"

#include <memory>
#include <vector>

// A packed HC input is local to a pair of adjacent ops. Both must be
// executed or skipped together and agree on the exact BF16 activation span.
yuuka_status validate_hc_packed_input_producer(const yuuka_op & norm, const yuuka_op & gemm) {
    const bool write = norm.code == YUUKA_OP_HC_WRITE_NORM;
    if ((!write && norm.code != YUUKA_OP_HC_NORM) ||
        norm.n[0] != 2560 || norm.n[1] != 4 || norm.n[2] != 512 ||
        ((norm.flags ^ gemm.flags) & YUUKA_OP_FLAG_TAIL) != 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "packed HC input requires a matching preceding HC norm");
    }
    const int dst = write ? 4 : 2;
    const int bf16 = write ? 5 : 3;
    const int inject_w = write ? 6 : 4;
    const int weight = write ? 3 : 1;
    const bool scales = (norm.flags & YUUKA_OP_FLAG_HC_NORM_SCALES) != 0;
    if (norm.buf[bf16] != gemm.buf[1] || norm.off[bf16] != gemm.off[1] ||
        norm.buf[inject_w] == nullptr || (!scales && (norm.buf[dst] == nullptr || norm.buf[8] != nullptr))) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "packed HC input needs the norm BF16 span and fused FP32 mix inputs");
    }
    if (norm.off[0] % 16 != 0 || norm.off[weight] % 16 != 0 ||
        (norm.buf[dst] != nullptr && norm.off[dst] % 16 != 0) ||
        norm.off[inject_w] % 8 != 0 ||
        (write && (norm.off[1] % 16 != 0 || norm.off[2] % 16 != 0))) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "packed HC norm buffer offset is misaligned");
    }
    return YUUKA_OK;
}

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

namespace {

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

struct HostPtrGuard {
    void * ptr = nullptr;
    ~HostPtrGuard() {
        if (ptr != nullptr) {
            (void)hipHostFree(ptr);
        }
    }
    void release() noexcept { ptr = nullptr; }
    HostPtrGuard() = default;
    HostPtrGuard(const HostPtrGuard &) = delete;
    HostPtrGuard & operator=(const HostPtrGuard &) = delete;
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

void retain_buffer(yuuka_buffer * buf) {
    buf->refs.fetch_add(1, std::memory_order_relaxed);
}

yuuka_status release_buffer(yuuka_buffer * buf) {
    if (buf == nullptr) {
        return YUUKA_OK;
    }
    if (buf->refs.fetch_sub(1, std::memory_order_acq_rel) != 1) {
        return YUUKA_OK;
    }
    DeviceGuard device_guard(buf->device_index);
    yuuka_status result = YUUKA_OK;
    if (buf->ptr != nullptr) {
        const hipError_t err = hipFree(buf->ptr);
        if (err != hipSuccess) {
            result = fail(YUUKA_ERR_DEVICE, "hipFree: %s", hip_error(err));
        }
        buf->ptr = nullptr;
    }
    delete buf;
    return result;
}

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

yuuka_status check_plan_buffers(const yuuka_plan * plan) {
    for (const yuuka_op & op : plan->ops) {
        for (int i = 0; i < YUUKA_OP_BUF_SLOTS; ++i) {
            if (op.buf[i] != nullptr && op.buf[i]->ptr == nullptr) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT, "plan op %u has a null buffer", op.code);
            }
            if (op.buf[i] != nullptr &&
                op.buf[i]->released.load(std::memory_order_acquire)) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "plan op %u references a released buffer", op.code);
            }
        }
    }
    return YUUKA_OK;
}

} // namespace

static const OpDesc kOpDesc[YUUKA_OP_GEMM_SWIGLU_Q8_TILED + 1] = {
    {nullptr, nullptr, CapturePolicy::Replay},
    {validate_gemv_route, dispatch_gemv_route, CapturePolicy::Replay}, // 1 GEMV
    {validate_rmsnorm_route, dispatch_rmsnorm_route, CapturePolicy::Replay}, // 2 RMSNORM
    {validate_l2norm, dispatch_l2norm, CapturePolicy::Replay}, // 3 L2NORM
    {validate_gated_rmsnorm, dispatch_gated_rmsnorm, CapturePolicy::Replay}, // 4 GATED_RMSNORM
    {validate_rope_route, dispatch_rope_route, CapturePolicy::Route}, // 5 ROPE
    {validate_attention_route, dispatch_attention_route, CapturePolicy::Route}, // 6 ATTENTION
    {validate_conv1d, dispatch_conv1d, CapturePolicy::Replay}, // 7 CONV1D
    {validate_gdn, dispatch_gdn, CapturePolicy::Replay}, // 8 GDN
    {validate_silu_mul, dispatch_silu_mul, CapturePolicy::Replay}, // 9 SILU_MUL
    {validate_add, dispatch_add, CapturePolicy::Replay}, // 10 ADD
    {validate_add, dispatch_copy, CapturePolicy::Replay}, // 11 COPY
    {validate_scale, dispatch_scale, CapturePolicy::Replay}, // 12 SCALE
    {validate_embedding_route, dispatch_embedding_route, CapturePolicy::Replay}, // 13 EMBEDDING
    {validate_kv_write_route, dispatch_kv_write_route, CapturePolicy::Route}, // 14 KV_WRITE
    {validate_rmsnorm_heads_route, dispatch_rmsnorm_heads_route, CapturePolicy::Replay}, // 15 RMSNORM_HEADS
    {validate_gemm, dispatch_gemm, CapturePolicy::Replay}, // 16 GEMM
    {nullptr, nullptr, CapturePolicy::Replay}, // 17 retired in ABI 51
    {nullptr, nullptr, CapturePolicy::Replay}, // 18 retired in ABI 51
    {nullptr, nullptr, CapturePolicy::Replay}, // 19 retired in ABI 51
    {nullptr, nullptr, CapturePolicy::Replay}, // 20 retired in ABI 51
    {nullptr, nullptr, CapturePolicy::Replay}, // 21 retired in ABI 51
    {validate_attention_prefill_route, dispatch_attention_prefill_route, CapturePolicy::Never}, // 22 ATTENTION_PREFILL
    {validate_recurrent_chunk, dispatch_recurrent_chunk, CapturePolicy::Replay}, // 23 RECURRENT_CHUNK
    {nullptr, nullptr, CapturePolicy::Replay}, // 24 retired in ABI 51
    {validate_cast_f16, dispatch_cast_f16, CapturePolicy::Replay}, // 25 CAST_F16
    {nullptr, nullptr, CapturePolicy::Replay}, // 26 retired in ABI 51
    {nullptr, nullptr, CapturePolicy::Replay}, // 27 retired in ABI 51
    {nullptr, nullptr, CapturePolicy::Replay}, // 28 retired in ABI 51
    {nullptr, nullptr, CapturePolicy::Replay}, // 29 retired in ABI 51
    {validate_moe_route_route, dispatch_moe_route_route, CapturePolicy::Replay}, // 30 MOE_ROUTE
    {validate_moe_gate_up_route, dispatch_moe_gate_up_route, CapturePolicy::Replay}, // 31 MOE_GATE_UP
    {validate_moe_down_route, dispatch_moe_down_route, CapturePolicy::Replay}, // 32 MOE_DOWN
    {validate_moe_reduce_add, dispatch_moe_reduce_add, CapturePolicy::Replay}, // 33 MOE_REDUCE_ADD
    {validate_gemm_swiglu, dispatch_gemm_swiglu, CapturePolicy::Replay}, // 34 GEMM_SWIGLU
    {validate_dequant_f16, dispatch_dequant_f16, CapturePolicy::Replay}, // 35 DEQUANT_F16
    {validate_quant_q8_1, dispatch_quant_q8_1, CapturePolicy::Replay}, // 36 QUANT_Q8_1
    {validate_lm_head_route, dispatch_lm_head_route, CapturePolicy::Replay}, // 37 LM_HEAD
    {validate_gemv_q8_1, dispatch_gemv_q8_1, CapturePolicy::Replay}, // 38 GEMV_Q8_1
    {validate_recurrent_token, dispatch_recurrent_token, CapturePolicy::Replay}, // 39 RECURRENT_TOKEN
    {validate_conv_l2norm, dispatch_conv_l2norm, CapturePolicy::Replay}, // 40 CONV_L2NORM
    {validate_gemv_residual, dispatch_gemv_residual, CapturePolicy::Replay}, // 41 GEMV_RESIDUAL
    {validate_gemv_pair, dispatch_gemv_pair, CapturePolicy::Replay}, // 42 GEMV_PAIR
    {validate_silu_mul_quant_q8_1, dispatch_silu_mul_quant_q8_1, CapturePolicy::Replay}, // 43 SILU_MUL_QUANT_Q8_1
    {nullptr, nullptr, CapturePolicy::Replay}, // 44 retired in ABI 51
    {nullptr, nullptr, CapturePolicy::Replay}, // 45 retired in ABI 51
    {validate_moe_shared_add, dispatch_moe_shared_add, CapturePolicy::Replay}, // 46 MOE_SHARED_ADD
    {nullptr, nullptr, CapturePolicy::Replay}, // 47 retired in ABI 51
    {nullptr, nullptr, CapturePolicy::Replay}, // 48 retired in ABI 51
    {nullptr, nullptr, CapturePolicy::Replay}, // 49 retired in ABI 51
    {nullptr, nullptr, CapturePolicy::Replay}, // 50 retired in ABI 51
    {nullptr, nullptr, CapturePolicy::Replay}, // 51 retired in ABI 51
    {validate_prefill_q8_0_pair, dispatch_prefill_q8_0_pair, CapturePolicy::Replay}, // 52 PREFILL_Q8_0_PAIR
    {validate_hc_replicate, dispatch_hc_replicate, CapturePolicy::Replay}, // 53 HC_REPLICATE
    {validate_hc_replicate, dispatch_hc_norm, CapturePolicy::Replay}, // 54 HC_NORM
    {validate_hc_replicate, dispatch_hc_scale_silu, CapturePolicy::Replay}, // 55 HC_SCALE_SILU
    {validate_hc_replicate, dispatch_hc_read_mix, CapturePolicy::Replay}, // 56 HC_READ_MIX
    {validate_hc_replicate, dispatch_hc_write_combine, CapturePolicy::Replay}, // 57 HC_WRITE_COMBINE
    {validate_ple_dequant, dispatch_ple_dequant, CapturePolicy::Replay}, // 58 PLE_DEQUANT
    {validate_ple_dequant, dispatch_ple_gate_mul, CapturePolicy::Replay}, // 59 PLE_GATE_MUL
    {validate_ple_dequant, dispatch_ple_conv_add, CapturePolicy::Replay}, // 60 PLE_CONV_ADD
    {validate_qsa_indexer_write, dispatch_qsa_indexer_write, CapturePolicy::QSARow1}, // 61 QSA_INDEXER_WRITE
    {validate_qsa_indexer_write, dispatch_qsa_indexer_write, CapturePolicy::QSARow1}, // 62 QSA_SELECT
    {validate_qsa_indexer_write, dispatch_qsa_indexer_write, CapturePolicy::QSARow1}, // 63 QSA_ATTENTION
    {validate_cast_bf16, dispatch_cast_bf16, CapturePolicy::Replay}, // 64 CAST_BF16
    {validate_hc_replicate, dispatch_hc_write_norm, CapturePolicy::Replay}, // 65 HC_WRITE_NORM
    {validate_hc_replicate, dispatch_hc_up_read_mix, CapturePolicy::Replay}, // 66 HC_UP_READ_MIX
    {nullptr, nullptr, CapturePolicy::Replay}, // 67 retired in ABI 51
    {nullptr, nullptr, CapturePolicy::Replay}, // 68 retired in ABI 51
    {nullptr, nullptr, CapturePolicy::Replay}, // 69 retired in ABI 51
    {validate_argmax, dispatch_argmax, CapturePolicy::Replay}, // 70 ARGMAX
    {nullptr, nullptr, CapturePolicy::Replay}, // 71 retired in ABI 51
    {nullptr, nullptr, CapturePolicy::Replay}, // 72 retired in ABI 51
    {validate_hc_replicate, dispatch_hc_up_read_mix_q8, CapturePolicy::Replay}, // 73 HC_UP_READ_MIX_Q8
    {validate_hc_replicate, dispatch_hc_norm_quant_q8, CapturePolicy::Replay}, // 74 HC_NORM_QUANT_Q8
    {validate_moe_reduce_hc_combine_q8, dispatch_moe_reduce_hc_combine_q8, CapturePolicy::Replay}, // 75 MOE_REDUCE_HC_COMBINE_Q8
    {validate_hc_concat, dispatch_hc_concat, CapturePolicy::Replay}, // 76 HC_CONCAT
    {validate_dynamic_advance, dispatch_dynamic_advance, CapturePolicy::Replay}, // 77 DYNAMIC_ADVANCE
    {validate_hc_replicate, dispatch_hc_write_norm_quant_q8, CapturePolicy::Replay}, // 78 HC_WRITE_NORM_QUANT_Q8
    {validate_gemm_swiglu_q8_tiled, dispatch_gemm_swiglu_q8_tiled, CapturePolicy::Replay}, // 79 GEMM_SWIGLU_Q8_TILED
};
static_assert(sizeof(kOpDesc) / sizeof(kOpDesc[0]) == YUUKA_OP_GEMM_SWIGLU_Q8_TILED + 1,
              "descriptor table must cover every opcode");

// op_is_graph_capturable consults the per-opcode capture policy. Ops whose
// kernel reads the position from device parameters can be replayed; the rest
// either never capture or, for QSA, capture only the single-row kernel.
// Route-aware ops can differ by form: a paged op reads the position from the
// dynamic device parameter and replays, while its dense form bakes the position
// into the launch.
static bool route_is_graph_capturable(const yuuka_op & op) {
    switch (op.code) {
        case YUUKA_OP_ATTENTION:
            return op.route == YUUKA_ROUTE_ATTENTION_PAGED;
        case YUUKA_OP_ROPE:
            return op.route == YUUKA_ROUTE_DEFAULT;
        case YUUKA_OP_KV_WRITE:
            return op.route == YUUKA_ROUTE_KV_WRITE_PAGED ||
                   op.route == YUUKA_ROUTE_KV_WRITE_PAGED_BATCH;
        default:
            return false;
    }
}

bool op_is_graph_capturable(const yuuka_op & op) {
    if (op.code < YUUKA_OP_GEMV || op.code > YUUKA_OP_GEMM_SWIGLU_Q8_TILED) {
        return false;
    }
    // The attention projection epilogues read the execution position (RoPE and
    // the paged KV row); the GEMM kernel does not have a dynamic-parameter
    // variant, so keep them out of captured graphs.
    if (op.code == YUUKA_OP_GEMM &&
        (op.flags & (YUUKA_OP_FLAG_ATTN_NORM_ROPE | YUUKA_OP_FLAG_ATTN_KV_STORE)) != 0) {
        return false;
    }
    switch (kOpDesc[op.code].capture) {
        case CapturePolicy::Never:
            return false;
        case CapturePolicy::QSARow1:
            return qsa_dimensions(op).rows == 1;
        case CapturePolicy::Route:
            return route_is_graph_capturable(op);
        default:
            return true;
    }
}

yuuka_status execute_op(yuuka_op const & op, int32_t token, uint32_t position,
                        yuuka_stream * owner, const int32_t * dynamic = nullptr) {
    if (op.code < YUUKA_OP_GEMV || op.code > YUUKA_OP_GEMM_SWIGLU_Q8_TILED) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unknown plan op %u", op.code);
    }
    const OpDesc & desc = kOpDesc[op.code];
    if (desc.dispatch == nullptr) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unknown plan op %u", op.code);
    }
    const OpContext ctx{token, position, owner, dynamic};
    return desc.dispatch(op, ctx);
}

// Direct entry points build one plan operation, run the same validator and
// dispatcher the plan path uses, and record the completion event.
yuuka_status validate_direct_op(const yuuka_op & op) {
    if (op.code < YUUKA_OP_GEMV || op.code > YUUKA_OP_GEMM_SWIGLU_Q8_TILED) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unknown op code %u", op.code);
    }
    const OpDesc & desc = kOpDesc[op.code];
    if (desc.validate == nullptr) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unknown op code %u", op.code);
    }
    return desc.validate(&op, false);
}

yuuka_status finish_direct(yuuka_stream * stream, yuuka_event * completion) {
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return fail(YUUKA_ERR_DEVICE, "direct launch: %s", hip_error(err));
    }
    if (completion != nullptr) {
        err = hipEventRecord(completion->event, stream->stream);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "hipEventRecord: %s", hip_error(err));
        }
    }
    return YUUKA_OK;
}

yuuka_status submit_direct(const yuuka_op & op, yuuka_stream * stream,
                           yuuka_event * completion) {
    const yuuka_status status = validate_direct_op(op);
    if (status != YUUKA_OK) {
        return status;
    }
    const yuuka_status executed = execute_op(op, 0, 0, stream, nullptr);
    if (executed != YUUKA_OK) {
        return executed;
    }
    return finish_direct(stream, completion);
}


// run_plan_ops_schedule walks the plan in order, skipping tail operations when
// run_tail is zero, rejecting an operation whose buffer was already released,
// and dispatching the rest. With parallel set, each registered range runs on
// side_stream between a fork event recorded on the main stream and a join
// event on the side stream; the main stream waits for the join event before
// operation join. before/after bracket one operation on the stream that owns
// it and both return a status; the profiled entry point records HIP events
// there and the plain one passes no-ops, so the paths share the skip, check,
// and dispatch rules.
template <typename Before, typename After>
yuuka_status run_plan_ops_impl(yuuka_plan * plan, yuuka_stream * stream,
                               yuuka_stream * side_stream, int32_t token,
                               uint32_t position, int run_tail, bool parallel,
                               Before before, After after,
                               bool * may_have_submitted = nullptr) {
    if (may_have_submitted != nullptr) {
        *may_have_submitted = false;
    }
    // side_active tracks a side range that has been forked onto side_stream
    // and whose work main stream has not yet been ordered after via join_event.
    const parallel_range * active_side = nullptr;
    bool side_active = false;
    auto join_side_for_error = [&]() -> yuuka_status {
        if (!side_active || active_side == nullptr) {
            return YUUKA_OK;
        }
        side_active = false;
        hipError_t err = hipEventRecord(plan->error_event, side_stream->stream);
        if (err == hipSuccess) {
            err = hipStreamWaitEvent(stream->stream, plan->error_event, 0);
        }
        if (err != hipSuccess) {
            (void)hipGetLastError();
            // Fallback if the join event itself failed (e.g. broken event):
            // host-synchronizing only the side stream still guarantees that all
            // side work submitted so far completed before any main-stream
            // completion event recorded by the caller. Never a device sync.
            err = hipStreamSynchronize(side_stream->stream);
        }
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "parallel error-path side join: %s",
                        hip_error(err));
        }
        return YUUKA_OK;
    };
    auto abort_loop = [&](yuuka_status st) -> yuuka_status {
        char orig_msg[512] = {};
        if (st != YUUKA_OK) {
            std::snprintf(orig_msg, sizeof(orig_msg), "%s", yuuka_last_error());
        }
        const yuuka_status sync_st = join_side_for_error();
        if (sync_st != YUUKA_OK) {
            if (st != YUUKA_OK) {
                char sync_msg[512] = {};
                std::snprintf(sync_msg, sizeof(sync_msg), "%s", yuuka_last_error());
                return fail(st, "%s; side-stream join failed: %s", orig_msg, sync_msg);
            }
            return sync_st;
        }
        if (st != YUUKA_OK) {
            return fail(st, "%s", orig_msg);
        }
        return YUUKA_OK;
    };

    size_t range_index = 0;
    for (size_t index = 0; index < plan->ops.size(); ++index) {
        const yuuka_op & op = plan->ops[index];
        const parallel_range * range = nullptr;
        if (parallel) {
            while (range_index < plan->parallel.size() &&
                   index > plan->parallel[range_index].join) {
                ++range_index;
            }
            if (range_index < plan->parallel.size()) {
                const parallel_range & candidate = plan->parallel[range_index];
                if (index >= candidate.begin && index <= candidate.join) {
                    range = &candidate;
                }
            }
            if (range != nullptr && index == range->begin) {
                hipError_t err = hipEventRecord(range->fork_event, stream->stream);
                if (err != hipSuccess) {
                    (void)hipGetLastError();
                    return abort_loop(fail(YUUKA_ERR_DEVICE, "parallel fork record: %s",
                                           hip_error(err)));
                }
                err = hipStreamWaitEvent(side_stream->stream, range->fork_event, 0);
                if (err != hipSuccess) {
                    (void)hipGetLastError();
                    return abort_loop(fail(YUUKA_ERR_DEVICE, "parallel fork wait: %s",
                                           hip_error(err)));
                }
                if (may_have_submitted != nullptr) {
                    *may_have_submitted = true;
                }
                active_side = range;
                side_active = true;
            }
            if (range != nullptr && index == range->join) {
                hipError_t err = hipStreamWaitEvent(stream->stream, range->join_event, 0);
                if (err != hipSuccess) {
                    (void)hipGetLastError();
                    return abort_loop(fail(YUUKA_ERR_DEVICE, "parallel join wait: %s",
                                           hip_error(err)));
                }
                if (active_side == range) {
                    side_active = false;
                    active_side = nullptr;
                }
            }
        }
        if ((op.flags & YUUKA_OP_FLAG_TAIL) != 0 && run_tail == 0) {
            continue;
        }
        yuuka_stream * owner = stream;
        if (range != nullptr && index >= range->begin && index < range->end) {
            owner = side_stream;
        }
        if (may_have_submitted != nullptr) {
            *may_have_submitted = true;
        }
        const yuuka_status before_status = before(op, owner);
        if (before_status != YUUKA_OK) {
            return abort_loop(before_status);
        }
        const yuuka_status executed = execute_op(op, token, position, owner);
        if (executed != YUUKA_OK) {
            return abort_loop(executed);
        }
        const yuuka_status after_status = after(op, owner);
        if (after_status != YUUKA_OK) {
            return abort_loop(after_status);
        }
        if (parallel && range != nullptr && index + 1 == range->end) {
            hipError_t err = hipEventRecord(range->join_event, side_stream->stream);
            if (err != hipSuccess) {
                (void)hipGetLastError();
                return abort_loop(fail(YUUKA_ERR_DEVICE, "parallel join record: %s",
                                       hip_error(err)));
            }
        }
    }
    return YUUKA_OK;
}

// On non-OK returns after work may have been submitted, still record the
// caller's completion event on the main stream so the caller can safely wait
// before reusing or freeing buffers. The main stream has already been ordered
// after any active side range by run_plan_ops_impl. Pre-submission validation
// failures do not call this helper and leave completion unrecorded.
yuuka_status finish_error_completion(yuuka_stream * stream, yuuka_event * completion,
                                     bool may_have_submitted, yuuka_status status) {
    if (status == YUUKA_OK || !may_have_submitted || completion == nullptr) {
        return status;
    }
    char orig_msg[512] = {};
    std::snprintf(orig_msg, sizeof(orig_msg), "%s", yuuka_last_error());
    (void)hipGetLastError();
    const hipError_t err = hipEventRecord(completion->event, stream->stream);
    if (err != hipSuccess) {
        (void)hipGetLastError();
        return fail(status, "%s; error completion record: %s", orig_msg, hip_error(err));
    }
    return fail(status, "%s", orig_msg);
}

template <typename Before, typename After>
yuuka_status run_plan_ops(yuuka_plan * plan, yuuka_stream * stream, int32_t token,
                          uint32_t position, int run_tail, Before before, After after,
                          bool * may_have_submitted = nullptr) {
    auto serial_before = [&](const yuuka_op & op, yuuka_stream *) { return before(op); };
    auto serial_after = [&](const yuuka_op & op, yuuka_stream *) { return after(op); };
    return run_plan_ops_impl(plan, stream, nullptr, token, position, run_tail, false,
                             serial_before, serial_after, may_have_submitted);
}

bool same_device(const yuuka_stream * left, const yuuka_stream * right) {
    return left->device_index < 0 || right->device_index < 0 ||
           left->device_index == right->device_index;
}

yuuka_status check_plan_streams(const yuuka_plan * plan, const yuuka_stream * stream,
                                const yuuka_stream * side_stream) {
    if (plan->device_index >= 0 && stream->device_index >= 0 &&
        plan->device_index != stream->device_index) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "plan and stream belong to different devices");
    }
    if (side_stream != nullptr) {
        if (!same_device(stream, side_stream) ||
            (plan->device_index >= 0 && side_stream->device_index >= 0 &&
             plan->device_index != side_stream->device_index)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "side stream belongs to a different device");
        }
    }
    return YUUKA_OK;
}

yuuka_status execute_profiled_impl(
    yuuka_plan * plan, yuuka_stream * stream, yuuka_stream * side_stream,
    int32_t token, uint32_t position, int run_tail, bool parallel,
    uint32_t * op_codes, uint64_t * op_times_ns, uint64_t capacity,
    uint64_t * op_count, yuuka_event * completion) {
    if (plan == nullptr || stream == nullptr || op_count == nullptr) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "plan, stream, or op_count is null");
    }
    if (parallel && (side_stream == nullptr || side_stream == stream)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "parallel profiling needs a distinct side stream");
    }
    uint64_t executed = 0;
    for (const yuuka_op & op : plan->ops) {
        if ((op.flags & YUUKA_OP_FLAG_TAIL) != 0 && run_tail == 0) {
            continue;
        }
        executed++;
    }
    if (capacity < executed || (executed != 0 && (op_codes == nullptr || op_times_ns == nullptr))) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "profile output capacity %llu is too small for %llu ops",
                    static_cast<unsigned long long>(capacity),
                    static_cast<unsigned long long>(executed));
    }
    if (yuuka_status bstatus = check_plan_buffers(plan); bstatus != YUUKA_OK) {
        return bstatus;
    }
    if (yuuka_status sstatus = check_plan_streams(plan, stream,
                                                  parallel ? side_stream : nullptr);
        sstatus != YUUKA_OK) {
        return sstatus;
    }
    std::vector<hipEvent_t> starts;
    std::vector<hipEvent_t> stops;
    std::vector<const yuuka_op *> ops;
    starts.reserve(executed);
    stops.reserve(executed);
    ops.reserve(executed);
    auto cleanup = [&]() {
        for (hipEvent_t ev : starts) {
            hipError_t cleanup_err = hipEventDestroy(ev);
            (void)cleanup_err;
        }
        for (hipEvent_t ev : stops) {
            hipError_t cleanup_err = hipEventDestroy(ev);
            (void)cleanup_err;
        }
    };
    auto before = [&](const yuuka_op & op, yuuka_stream * owner) -> yuuka_status {
        hipEvent_t start_event = nullptr;
        hipEvent_t stop_event = nullptr;
        hipError_t err = hipEventCreate(&start_event);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "profile event create: %s", hip_error(err));
        }
        starts.push_back(start_event);
        err = hipEventCreate(&stop_event);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "profile event create: %s", hip_error(err));
        }
        stops.push_back(stop_event);
        ops.push_back(&op);
        err = hipEventRecord(start_event, owner->stream);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "profile event record: %s", hip_error(err));
        }
        return YUUKA_OK;
    };
    auto after = [&](const yuuka_op &, yuuka_stream * owner) -> yuuka_status {
        const hipError_t err = hipEventRecord(stops.back(), owner->stream);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "profile event record: %s", hip_error(err));
        }
        return YUUKA_OK;
    };
    bool may_have_submitted = false;
    const yuuka_status loop_status =
        run_plan_ops_impl(plan, stream, side_stream, token, position, run_tail,
                          parallel, before, after, &may_have_submitted);
    if (loop_status != YUUKA_OK) {
        (void)finish_error_completion(stream, completion, may_have_submitted, loop_status);
        cleanup();
        // finish_error_completion already stored the final error message; if
        // cleanup touched nothing else it remains intact.
        return loop_status;
    }
    // The plain path reports a launch-configuration error here; do the same
    // before waiting on the events so both entry points fail identically.
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        const yuuka_status st = finish_error_completion(
            stream, completion, true, fail(YUUKA_ERR_DEVICE, "plan execute: %s", hip_error(err)));
        cleanup();
        return st;
    }
    err = hipStreamSynchronize(stream->stream);
    if (err != hipSuccess) {
        cleanup();
        return fail(YUUKA_ERR_DEVICE, "profile synchronize: %s", hip_error(err));
    }
    if (parallel && side_stream != nullptr) {
        err = hipStreamSynchronize(side_stream->stream);
        if (err != hipSuccess) {
            cleanup();
            return fail(YUUKA_ERR_DEVICE, "profile side synchronize: %s", hip_error(err));
        }
    }
    for (size_t i = 0; i < ops.size(); ++i) {
        float milliseconds = 0.0f;
        err = hipEventElapsedTime(&milliseconds, starts[i], stops[i]);
        if (err != hipSuccess) {
            cleanup();
            return fail(YUUKA_ERR_DEVICE, "profile elapsed time: %s", hip_error(err));
        }
        op_codes[i] = ops[i]->code;
        op_times_ns[i] = static_cast<uint64_t>(milliseconds * 1000000.0f);
    }
    *op_count = executed;
    cleanup();
    if (completion != nullptr) {
        err = hipEventRecord(completion->event, stream->stream);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "hipEventRecord: %s", hip_error(err));
        }
    }
    return YUUKA_OK;
}

yuuka_status graph_create_impl(yuuka_plan * plan, yuuka_stream * stream,
                               yuuka_stream * side_stream, yuuka_buffer * dynamic,
                               int run_tail, bool parallel, yuuka_graph ** out) {
    if (plan == nullptr || stream == nullptr || dynamic == nullptr || out == nullptr) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "graph arguments are null");
    }
    if (parallel && (side_stream == nullptr || side_stream == stream)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "parallel graph capture needs a distinct side stream");
    }
    if (dynamic->released.load(std::memory_order_acquire)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "dynamic buffer is released");
    }
    if (dynamic->bytes < 2 * sizeof(int32_t)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "dynamic buffer must hold two int32 values");
    }
    yuuka_status stream_status = check_plan_streams(plan, stream, parallel ? side_stream : nullptr);
    if (stream_status != YUUKA_OK) {
        return stream_status;
    }
    if (yuuka_status bstatus = check_plan_buffers(plan); bstatus != YUUKA_OK) {
        return bstatus;
    }
    *out = nullptr;
    for (const yuuka_op & op : plan->ops) {
        if ((op.flags & YUUKA_OP_FLAG_TAIL) != 0 && run_tail == 0) {
            continue;
        }
        if (op.code == YUUKA_OP_GEMM && op.u[0] == YUUKA_DTYPE_BF16 &&
            op.u[1] == YUUKA_GEMM_PATH_BLAS) {
            return fail(YUUKA_ERR_UNSUPPORTED, "BF16 rocBLAS workspace is stream-owned");
        }
        if (!op_is_graph_capturable(op)) {
            return fail(YUUKA_ERR_UNSUPPORTED,
                        "plan op %u is position-dependent and has no "
                        "dynamic-parameter kernel", op.code);
        }
    }
    hipError_t err = hipStreamSynchronize(stream->stream);
    if (err != hipSuccess) {
        return fail(YUUKA_ERR_DEVICE, "graph capture synchronize: %s", hip_error(err));
    }
    if (parallel) {
        err = hipStreamSynchronize(side_stream->stream);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "graph capture side synchronize: %s", hip_error(err));
        }
    }
    err = hipStreamBeginCapture(stream->stream, hipStreamCaptureModeThreadLocal);
    if (err != hipSuccess) {
        return fail(YUUKA_ERR_UNSUPPORTED, "graph capture begin: %s", hip_error(err));
    }
    // Capture cleanup uses only fixed buffers and non-throwing calls so no
    // allocation failure can abort teardown halfway. side_capturing is true
    // from fork until main's wait on the range join_event joins side capture
    // back into main capture.
    bool side_capturing = false;
    auto abandon = [&](char * cleanup_msg, size_t cleanup_cap) noexcept {
        cleanup_msg[0] = '\0';
        auto append_err = [&](const char * label, hipError_t e) {
            if (e == hipSuccess) {
                return;
            }
            const size_t used = std::strlen(cleanup_msg);
            if (used + 4 < cleanup_cap) {
                std::snprintf(cleanup_msg + used, cleanup_cap - used, "%s%s: %s",
                              used > 0 ? "; " : "", label, hip_error(e));
            }
        };
        // If side capture has not joined back to main yet, try to close that
        // dependency edge using the plan-owned error event. Ignore capture-
        // invalidated errors here because capture may already be invalidated.
        if (parallel && side_capturing && side_stream != nullptr) {
            if (plan->error_event != nullptr) {
                (void)hipEventRecord(plan->error_event, side_stream->stream);
                (void)hipStreamWaitEvent(stream->stream, plan->error_event, 0);
            }
            (void)hipGetLastError();
        }
        hipGraph_t abandoned = nullptr;
        const hipError_t main_end = hipStreamEndCapture(stream->stream, &abandoned);
        (void)hipGetLastError();
        // An invalidated capture returns hipErrorStreamCaptureInvalidated from
        // EndCapture; that expected invalidation is already part of the primary
        // failure context and is not reported as a cleanup failure.
        if (main_end != hipSuccess && main_end != hipErrorStreamCaptureInvalidated) {
            append_err("main EndCapture", main_end);
        }
        if (abandoned != nullptr) {
            append_err("main graph destroy", hipGraphDestroy(abandoned));
            (void)hipGetLastError();
        }
        if (parallel && side_stream != nullptr) {
            hipStreamCaptureStatus side_cap = hipStreamCaptureStatusNone;
            if (hipStreamIsCapturing(side_stream->stream, &side_cap) == hipSuccess &&
                side_cap != hipStreamCaptureStatusNone) {
                hipGraph_t side_graph = nullptr;
                const hipError_t side_end = hipStreamEndCapture(side_stream->stream, &side_graph);
                (void)hipGetLastError();
                if (side_end != hipSuccess &&
                    side_end != hipErrorStreamCaptureInvalidated) {
                    append_err("side EndCapture", side_end);
                }
                if (side_graph != nullptr) {
                    append_err("side graph destroy", hipGraphDestroy(side_graph));
                    (void)hipGetLastError();
                }
            } else {
                (void)hipGetLastError();
            }
        }
        side_capturing = false;
    };
    auto fail_after_abandon = [&](yuuka_status st, const char * what) -> yuuka_status {
        char orig_msg[512] = {};
        std::snprintf(orig_msg, sizeof(orig_msg), "%s: %s", what, yuuka_last_error());
        char cleanup_msg[1024] = {};
        abandon(cleanup_msg, sizeof(cleanup_msg));
        if (cleanup_msg[0] != '\0') {
            return fail(st, "%s; capture cleanup: %s", orig_msg, cleanup_msg);
        }
        return fail(st, "%s", orig_msg);
    };
    size_t range_index = 0;
    const int32_t * dynamic_ptr = reinterpret_cast<const int32_t *>(dynamic->ptr);
    for (size_t index = 0; index < plan->ops.size(); ++index) {
        const yuuka_op & op = plan->ops[index];
        const parallel_range * range = nullptr;
        if (parallel) {
            while (range_index < plan->parallel.size() &&
                   index > plan->parallel[range_index].join) {
                ++range_index;
            }
            if (range_index < plan->parallel.size()) {
                const parallel_range & candidate = plan->parallel[range_index];
                if (index >= candidate.begin && index <= candidate.join) {
                    range = &candidate;
                }
            }
            if (range != nullptr && index == range->begin) {
                err = hipEventRecord(range->fork_event, stream->stream);
                if (err != hipSuccess) {
                    (void)hipGetLastError();
                    fail(YUUKA_ERR_DEVICE, "%s", hip_error(err));
                    return fail_after_abandon(YUUKA_ERR_DEVICE,
                                              "parallel capture fork record");
                }
                err = hipStreamWaitEvent(side_stream->stream, range->fork_event, 0);
                if (err != hipSuccess) {
                    (void)hipGetLastError();
                    fail(YUUKA_ERR_DEVICE, "%s", hip_error(err));
                    return fail_after_abandon(YUUKA_ERR_DEVICE,
                                              "parallel capture fork wait");
                }
                side_capturing = true;
            }
            if (range != nullptr && index == range->join) {
                err = hipStreamWaitEvent(stream->stream, range->join_event, 0);
                if (err != hipSuccess) {
                    (void)hipGetLastError();
                    fail(YUUKA_ERR_DEVICE, "%s", hip_error(err));
                    return fail_after_abandon(YUUKA_ERR_DEVICE,
                                              "parallel capture join wait");
                }
                side_capturing = false;
            }
        }
        if ((op.flags & YUUKA_OP_FLAG_TAIL) != 0 && run_tail == 0) {
            continue;
        }
        yuuka_stream * owner = stream;
        if (range != nullptr && index >= range->begin && index < range->end) {
            owner = side_stream;
        }
        const yuuka_status status = execute_op(op, 0, 0, owner, dynamic_ptr);
        if (status != YUUKA_OK) {
            // Preserve the execute_op message before EndCapture calls.
            char exec_msg[512] = {};
            std::snprintf(exec_msg, sizeof(exec_msg), "%s", yuuka_last_error());
            char cleanup_msg[1024] = {};
            abandon(cleanup_msg, sizeof(cleanup_msg));
            if (cleanup_msg[0] != '\0') {
                return fail(status, "%s; capture cleanup: %s", exec_msg, cleanup_msg);
            }
            return fail(status, "%s", exec_msg);
        }
        if (parallel && range != nullptr && index + 1 == range->end) {
            err = hipEventRecord(range->join_event, side_stream->stream);
            if (err != hipSuccess) {
                (void)hipGetLastError();
                fail(YUUKA_ERR_DEVICE, "%s", hip_error(err));
                return fail_after_abandon(YUUKA_ERR_DEVICE,
                                          "parallel capture join record");
            }
        }
    }
    hipGraph_t captured = nullptr;
    err = hipStreamEndCapture(stream->stream, &captured);
    if (err != hipSuccess) {
        char msg[512] = {};
        std::snprintf(msg, sizeof(msg), "%s", hip_error(err));
        (void)hipGetLastError();
        char cleanup_msg[1024] = {};
        abandon(cleanup_msg, sizeof(cleanup_msg));
        if (captured != nullptr) {
            (void)hipGraphDestroy(captured);
            (void)hipGetLastError();
        }
        if (cleanup_msg[0] != '\0') {
            return fail(YUUKA_ERR_UNSUPPORTED, "graph capture end: %s; capture cleanup: %s",
                        msg, cleanup_msg);
        }
        return fail(YUUKA_ERR_UNSUPPORTED, "graph capture end: %s", msg);
    }
    GraphGuard captured_guard{captured};
    hipGraphExec_t executable = nullptr;
    err = hipGraphInstantiate(&executable, captured, nullptr, nullptr, 0);
    if (err != hipSuccess) {
        return fail(YUUKA_ERR_UNSUPPORTED, "graph instantiate: %s", hip_error(err));
    }
    GraphExecGuard exec_guard{executable};
    BufferRefList bound;
    for (const yuuka_op & op : plan->ops) {
        if ((op.flags & YUUKA_OP_FLAG_TAIL) != 0 && run_tail == 0) {
            continue;
        }
        for (int i = 0; i < YUUKA_OP_BUF_SLOTS; ++i) {
            bound.add(op.buf[i]);
        }
    }
    bound.add(dynamic);
    auto graph = std::make_unique<yuuka_graph>();
    graph->graph = captured;
    graph->exec = executable;
    graph->bound_buffers = std::move(bound.refs);
    bound.refs.clear();
    *out = graph.release();
    captured_guard.release();
    exec_guard.release();
    return YUUKA_OK;
}

extern "C" {

YUUKA_API uint32_t yuuka_abi_version(void) {
    return YUUKA_HIP_ABI_VERSION;
}

YUUKA_API const char * yuuka_last_error(void) {
    return g_last_error.c_str();
}

YUUKA_API yuuka_status yuuka_device_open(int32_t index, yuuka_device ** out) {
    return guard([&]() -> yuuka_status {
        if (out == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "device output handle is null");
        }
        *out = nullptr;
        int count = 0;
        hipError_t err = hipGetDeviceCount(&count);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "hipGetDeviceCount: %s", hip_error(err));
        }
        if (index < 0 || index >= count) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "device index %d out of range (count=%d)", index, count);
        }
        auto dev = std::make_unique<yuuka_device>();
        err = hipGetDeviceProperties(&dev->prop, index);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "hipGetDeviceProperties(%d): %s",
                        index, hip_error(err));
        }
        dev->index = index;
        *out = dev.release();
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_device_close(yuuka_device * dev) {
    return guard([&]() -> yuuka_status {
        delete dev;
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_device_info_get(const yuuka_device * dev,
                                             yuuka_device_info * info) {
    return guard([&]() -> yuuka_status {
        if (dev == nullptr || info == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "device or info is null");
        }
        std::memset(info, 0, sizeof(*info));
        std::snprintf(info->name, sizeof(info->name), "%s", dev->prop.name);
        std::snprintf(info->gcn_arch, sizeof(info->gcn_arch), "%s", dev->prop.gcnArchName);
        int version = 0;
        if (hipRuntimeGetVersion(&version) == hipSuccess) {
            std::snprintf(info->hip_version, sizeof(info->hip_version), "%d.%d",
                          version / 10000000, (version / 100000) % 100);
        }
        info->total_memory = dev->prop.totalGlobalMem;
        info->compute_units = dev->prop.multiProcessorCount;
        info->clock_mhz = dev->prop.clockRate / 1000;
        info->pci_domain = dev->prop.pciDomainID;
        info->pci_bus = dev->prop.pciBusID;
        info->pci_device = dev->prop.pciDeviceID;
        info->packed_hc_down_bf16 =
            is_gfx1151(dev->prop.gcnArchName) && yuuka::has_packed_hc_down_bf16();
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_buffer_alloc(yuuka_device * dev, uint64_t bytes,
                                          yuuka_buffer ** out) {
    return guard([&]() -> yuuka_status {
        if (dev == nullptr || out == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "device or buffer handle is null");
        }
        if (bytes == 0) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "cannot allocate a zero-byte buffer");
        }
        *out = nullptr;
        DeviceGuard device_guard(dev->index);
        void * ptr = nullptr;
        const hipError_t err = hipMalloc(&ptr, bytes);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_ALLOCATION, "hipMalloc(%llu): %s",
                        static_cast<unsigned long long>(bytes), hip_error(err));
        }
        DevicePtrGuard ptr_guard{ptr};
        auto created = std::make_unique<yuuka_buffer>();
        created->ptr = ptr;
        created->bytes = bytes;
        created->device_index = dev->index;
        *out = created.release();
        ptr_guard.release();
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_buffer_free(yuuka_buffer * buf) {
    return guard([&]() -> yuuka_status {
        if (buf == nullptr) {
            return YUUKA_OK;
        }
        if (buf->released.exchange(true, std::memory_order_acq_rel)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "buffer is already released");
        }
        return release_buffer(buf);
    });
}

YUUKA_API uint64_t yuuka_buffer_size(const yuuka_buffer * buf) {
    if (buf == nullptr || buf->released.load(std::memory_order_acquire)) {
        return 0;
    }
    return buf->bytes;
}

YUUKA_API void * yuuka_buffer_ptr(const yuuka_buffer * buf) {
    if (buf == nullptr || buf->released.load(std::memory_order_acquire)) {
        return nullptr;
    }
    return buf->ptr;
}

YUUKA_API yuuka_status yuuka_stream_create(yuuka_device * dev, yuuka_stream ** out) {
    return guard([&]() -> yuuka_status {
        if (dev == nullptr || out == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "device or stream handle is null");
        }
        *out = nullptr;
        DeviceGuard device_guard(dev->index);
        hipStream_t stream = nullptr;
        hipError_t err = hipStreamCreateWithFlags(&stream, hipStreamNonBlocking);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "hipStreamCreateWithFlags: %s", hip_error(err));
        }
        StreamGuard stream_guard{stream};
        int32_t * dynamic_staging = nullptr;
        err = hipHostMalloc(reinterpret_cast<void **>(&dynamic_staging),
                            2 * sizeof(int32_t), hipHostMallocPortable);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_ALLOCATION, "hipHostMalloc dynamic staging: %s",
                        hip_error(err));
        }
        HostPtrGuard staging_guard{dynamic_staging};
        auto created = std::make_unique<yuuka_stream>();
        created->stream = stream;
        created->device_index = dev->index;
        created->dynamic_staging = dynamic_staging;
        *out = created.release();
        stream_guard.release();
        staging_guard.release();
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_stream_destroy(yuuka_stream * stream) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr) {
            return YUUKA_OK;
        }
        DeviceGuard device_guard(stream->device_index);
        CleanupErrors cleanup;
        if (stream->bf16_blas != nullptr) {
            cleanup.hip(hipStreamSynchronize(stream->stream), "BF16 rocBLAS stream synchronize");
            const int status = yuuka::destroy_gemm_blas_handle(stream->bf16_blas);
            if (status != 0) {
                cleanup.record(fail(YUUKA_ERR_DEVICE,
                                    "BF16 rocBLAS handle destruction failed with status %d", status));
            }
        }
        if (stream->stream != nullptr) {
            cleanup.hip(hipStreamDestroy(stream->stream), "hipStreamDestroy");
        }
        if (stream->dynamic_staging != nullptr) {
            cleanup.hip(hipHostFree(stream->dynamic_staging), "hipHostFree");
        }
        delete stream;
        return cleanup.finish();
    });
}

YUUKA_API yuuka_status yuuka_stream_synchronize(yuuka_stream * stream) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "stream is null");
        }
        hipError_t err = hipStreamSynchronize(stream->stream);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "hipStreamSynchronize: %s", hip_error(err));
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_event_create(yuuka_device * dev, yuuka_event ** out) {
    return guard([&]() -> yuuka_status {
        if (dev == nullptr || out == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "device or event handle is null");
        }
        *out = nullptr;
        DeviceGuard device_guard(dev->index);
        hipEvent_t event = nullptr;
        const hipError_t err = hipEventCreateWithFlags(&event, hipEventDisableTiming);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "hipEventCreateWithFlags: %s", hip_error(err));
        }
        EventGuard event_guard{event};
        auto created = std::make_unique<yuuka_event>();
        created->event = event;
        *out = created.release();
        event_guard.release();
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_event_destroy(yuuka_event * event) {
    return guard([&]() -> yuuka_status {
        if (event == nullptr) {
            return YUUKA_OK;
        }
        CleanupErrors cleanup;
        if (event->event != nullptr) {
            cleanup.hip(hipEventDestroy(event->event), "hipEventDestroy");
        }
        delete event;
        return cleanup.finish();
    });
}

YUUKA_API yuuka_status yuuka_event_wait(yuuka_event * event) {
    return guard([&]() -> yuuka_status {
        if (event == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "event is null");
        }
        hipError_t err = hipEventSynchronize(event->event);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "hipEventSynchronize: %s", hip_error(err));
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_memcpy_h2d(yuuka_buffer * dst, const void * src,
                                        uint64_t bytes) {
    return guard([&]() -> yuuka_status {
        if (dst == nullptr || src == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "destination or source is null");
        }
        if (dst->released.load(std::memory_order_acquire)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "destination buffer is released");
        }
        if (bytes > dst->bytes) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "host-to-device copy of %llu bytes exceeds buffer of %llu bytes",
                        static_cast<unsigned long long>(bytes),
                        static_cast<unsigned long long>(dst->bytes));
        }
        hipError_t err = hipMemcpy(dst->ptr, src, bytes, hipMemcpyHostToDevice);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "hipMemcpy host-to-device: %s", hip_error(err));
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_memcpy_d2h(void * dst, const yuuka_buffer * src,
                                        uint64_t bytes) {
    return guard([&]() -> yuuka_status {
        if (dst == nullptr || src == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "destination or source is null");
        }
        if (src->released.load(std::memory_order_acquire)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "source buffer is released");
        }
        if (bytes > src->bytes) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "device-to-host copy of %llu bytes exceeds buffer of %llu bytes",
                        static_cast<unsigned long long>(bytes),
                        static_cast<unsigned long long>(src->bytes));
        }
        hipError_t err = hipMemcpy(dst, src->ptr, bytes, hipMemcpyDeviceToHost);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "hipMemcpy device-to-host: %s", hip_error(err));
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_memcpy_d2h_at(void * dst, const yuuka_buffer * src,
                                           uint64_t offset, uint64_t bytes) {
    return guard([&]() -> yuuka_status {
        if (dst == nullptr || src == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "destination or source is null");
        }
        if (!buffer_range_ok(src, offset, bytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "device-to-host range [%llu,%llu) exceeds buffer of %llu bytes",
                        static_cast<unsigned long long>(offset),
                        static_cast<unsigned long long>(offset + bytes),
                        static_cast<unsigned long long>(src->bytes));
        }
        hipError_t err = hipMemcpy(dst, static_cast<const uint8_t *>(src->ptr) + offset,
                                   bytes, hipMemcpyDeviceToHost);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "hipMemcpy device-to-host: %s", hip_error(err));
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_memset(yuuka_stream * stream, yuuka_buffer * dst,
                                    int value, uint64_t bytes) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr || dst == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "stream or destination is null");
        }
        if (dst->released.load(std::memory_order_acquire)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "destination buffer is released");
        }
        if (bytes > dst->bytes) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "memset of %llu bytes exceeds buffer of %llu bytes",
                        static_cast<unsigned long long>(bytes),
                        static_cast<unsigned long long>(dst->bytes));
        }
        hipError_t err = hipMemsetAsync(dst->ptr, value, bytes, stream->stream);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "hipMemsetAsync: %s", hip_error(err));
        }
        return YUUKA_OK;
    });
}


YUUKA_API yuuka_status yuuka_buffer_copy(yuuka_stream * stream,
                                         yuuka_buffer * dst, uint64_t dst_offset,
                                         const yuuka_buffer * src, uint64_t src_offset,
                                         uint64_t bytes, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr || dst == nullptr || src == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "stream or buffer is null");
        }
        if (!buffer_range_ok(dst, dst_offset, bytes) ||
            !buffer_range_ok(src, src_offset, bytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "buffer copy range is out of bounds");
        }
        if (bytes == 0) {
            return YUUKA_OK;
        }
        hipError_t err = hipMemcpyAsync(
            static_cast<uint8_t *>(dst->ptr) + dst_offset,
            static_cast<const uint8_t *>(src->ptr) + src_offset,
            bytes, hipMemcpyDeviceToDevice, stream->stream);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "buffer copy: %s", hip_error(err));
        }
        if (completion != nullptr) {
            err = hipEventRecord(completion->event, stream->stream);
            if (err != hipSuccess) {
                return fail(YUUKA_ERR_DEVICE, "hipEventRecord: %s", hip_error(err));
            }
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_dynamic_set(yuuka_stream * stream, yuuka_buffer * dynamic,
                                         int32_t token, uint32_t position) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr || dynamic == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "stream or dynamic buffer is null");
        }
        if (dynamic->released.load(std::memory_order_acquire)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "dynamic buffer is released");
        }
        if (dynamic->bytes < 2 * sizeof(int32_t)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "dynamic buffer must hold two int32 values");
        }
        if (stream->dynamic_staging == nullptr) {
            return fail(YUUKA_ERR_DEVICE, "stream has no pinned dynamic staging buffer");
        }
        stream->dynamic_staging[0] = token;
        stream->dynamic_staging[1] = static_cast<int32_t>(position);
        hipError_t err = hipMemcpyAsync(dynamic->ptr, stream->dynamic_staging,
                                        2 * sizeof(int32_t),
                                        hipMemcpyHostToDevice, stream->stream);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "dynamic parameter upload: %s", hip_error(err));
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_add_f32(yuuka_stream * stream, yuuka_buffer * dst,
                                     const yuuka_buffer * a, const yuuka_buffer * b,
                                     uint64_t n, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr || dst == nullptr || a == nullptr || b == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null stream or buffer");
        }
        const uint64_t bytes = n * sizeof(float);
        if (n == 0) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "element count is zero");
        }
        if (bytes / sizeof(float) != n) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "element count overflows");
        }
        if (dst->bytes < bytes || a->bytes < bytes || b->bytes < bytes) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "add_f32 requires %llu bytes per buffer",
                        static_cast<unsigned long long>(bytes));
        }
        yuuka::launch_add_f32(static_cast<float *>(dst->ptr),
                              static_cast<const float *>(a->ptr),
                              static_cast<const float *>(b->ptr), n, stream->stream);
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "add_f32 launch: %s", hip_error(err));
        }
        if (completion != nullptr) {
            err = hipEventRecord(completion->event, stream->stream);
            if (err != hipSuccess) {
                return fail(YUUKA_ERR_DEVICE, "hipEventRecord: %s", hip_error(err));
            }
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_gemv_batch(yuuka_stream * stream, yuuka_buffer * out,
                        const yuuka_buffer * x, const yuuka_buffer * w,
                        uint64_t n_in, uint64_t n_out, uint64_t batch,
                        uint32_t dtype, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null stream");
        }
        if (out == nullptr || x == nullptr || w == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null buffer");
        }
        yuuka_op op{};
        op.code = YUUKA_OP_GEMV;
        op.route = YUUKA_ROUTE_GEMV_BATCH;
        op.buf[0] = const_cast<yuuka_buffer *>(w);
        op.buf[1] = const_cast<yuuka_buffer *>(x);
        op.buf[2] = out;
        op.n[0] = n_in;
        op.n[1] = n_out;
        op.n[2] = batch;
        op.u[0] = dtype;
        return submit_direct(op, stream, completion);
    });
}


YUUKA_API yuuka_status yuuka_gemm(yuuka_stream * stream, yuuka_buffer * out,
                        const yuuka_buffer * x, const yuuka_buffer * w,
                        uint64_t n_in, uint64_t n_out, uint64_t batch,
                        uint32_t dtype, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null stream");
        }
        if (out == nullptr || x == nullptr || w == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null buffer");
        }
        if (dtype != YUUKA_DTYPE_F32 && dtype != YUUKA_DTYPE_F16 &&
            dtype != YUUKA_DTYPE_BF16) {
            return fail(YUUKA_ERR_UNSUPPORTED, "unsupported gemm dtype %u", dtype);
        }
        yuuka_op op{};
        op.code = YUUKA_OP_GEMM;
        op.buf[0] = const_cast<yuuka_buffer *>(w);
        op.buf[1] = const_cast<yuuka_buffer *>(x);
        op.buf[2] = out;
        op.n[0] = n_in;
        op.n[1] = n_out;
        op.n[2] = batch;
        op.u[0] = dtype;
        op.u[1] = YUUKA_GEMM_PATH_AUTO;
        if (dtype == YUUKA_DTYPE_F16) {
            // Keep the legacy dense F16 kernel this entry point has always used;
            // the plan's AUTO path would select the wide WMMA kernel instead.
            const yuuka_status status = validate_direct_op(op);
            if (status != YUUKA_OK) {
                return status;
            }
            yuuka::launch_gemm_f16(static_cast<float *>(out->ptr),
                                   static_cast<const float *>(x->ptr), w->ptr,
                                   n_in, n_out, batch, stream->stream);
            return finish_direct(stream, completion);
        }
        return submit_direct(op, stream, completion);
    });
}


YUUKA_API yuuka_status yuuka_gemv(yuuka_stream * stream, yuuka_buffer * out,
                        const yuuka_buffer * x, const yuuka_buffer * w,
                        uint64_t n_in, uint64_t n_out, uint32_t dtype,
                        yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null stream");
        }
        if (out == nullptr || x == nullptr || w == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null buffer");
        }
        yuuka_op op{};
        op.code = YUUKA_OP_GEMV;
        op.buf[0] = const_cast<yuuka_buffer *>(w);
        op.buf[1] = const_cast<yuuka_buffer *>(x);
        op.buf[2] = out;
        op.n[0] = n_in;
        op.n[1] = n_out;

        op.u[0] = dtype;
        return submit_direct(op, stream, completion);
    });
}


YUUKA_API yuuka_status yuuka_gemm_wmma(yuuka_stream * stream, yuuka_buffer * out,
                        const yuuka_buffer * x, const yuuka_buffer * w,
                        uint64_t n_in, uint64_t n_out, uint64_t batch,
                        uint32_t dtype, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null stream");
        }
        if (out == nullptr || x == nullptr || w == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null buffer");
        }
        yuuka_op op{};
        op.code = YUUKA_OP_GEMM;
        op.buf[0] = const_cast<yuuka_buffer *>(w);
        op.buf[1] = const_cast<yuuka_buffer *>(x);
        op.buf[2] = out;
        op.n[0] = n_in;
        op.n[1] = n_out;
        op.n[2] = batch;
        op.u[1] = YUUKA_GEMM_PATH_WMMA;
        op.u[0] = dtype;
        return submit_direct(op, stream, completion);
    });
}


YUUKA_API yuuka_status yuuka_quantize_q8_1(yuuka_stream * stream, yuuka_buffer * qs,
                        yuuka_buffer * ds, const yuuka_buffer * x,
                        uint64_t n, uint64_t batch, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null stream");
        }
        if (qs == nullptr || ds == nullptr || x == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null buffer");
        }
        yuuka_op op{};
        op.code = YUUKA_OP_QUANT_Q8_1;
        op.buf[0] = const_cast<yuuka_buffer *>(x);
        op.buf[1] = qs;
        op.buf[2] = ds;
        op.n[0] = n;
        op.n[1] = batch;
        return submit_direct(op, stream, completion);
    });
}


YUUKA_API yuuka_status yuuka_gemm_mmq(yuuka_stream * stream, yuuka_buffer * out,
                        const yuuka_buffer * qs, const yuuka_buffer * ds,
                        const yuuka_buffer * w, uint64_t n_in, uint64_t n_out,
                        uint64_t batch, uint32_t dtype, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null stream");
        }
        if (out == nullptr || qs == nullptr || ds == nullptr || w == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null buffer");
        }
        yuuka_op op{};
        op.code = YUUKA_OP_GEMM;
        op.buf[0] = const_cast<yuuka_buffer *>(w);
        op.buf[1] = const_cast<yuuka_buffer *>(qs);
        op.buf[2] = out;
        op.buf[3] = const_cast<yuuka_buffer *>(ds);
        op.n[0] = n_in;
        op.n[1] = n_out;
        op.n[2] = batch;
        op.u[0] = dtype;
        op.u[1] = YUUKA_GEMM_PATH_MMQ;
        return submit_direct(op, stream, completion);
    });
}




YUUKA_API yuuka_status yuuka_gemm_blas(yuuka_stream * stream, yuuka_buffer * out,
                        yuuka_buffer * out16, const yuuka_buffer * x16,
                        const yuuka_buffer * w, uint64_t n_in, uint64_t n_out,
                        uint64_t batch, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null stream");
        }
        if (out == nullptr || out16 == nullptr || x16 == nullptr || w == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null buffer");
        }
        yuuka_op op{};
        op.code = YUUKA_OP_GEMM;
        op.buf[0] = const_cast<yuuka_buffer *>(w);
        op.buf[1] = const_cast<yuuka_buffer *>(x16);
        op.buf[2] = out;
        op.buf[3] = out16;
        op.n[0] = n_in;
        op.n[1] = n_out;
        op.n[2] = batch;
        op.u[0] = YUUKA_DTYPE_F16;
        op.u[1] = YUUKA_GEMM_PATH_BLAS;
        return submit_direct(op, stream, completion);
    });
}


YUUKA_API yuuka_status yuuka_lm_head(yuuka_stream * stream, yuuka_buffer * out,
                        const yuuka_buffer * x, const yuuka_buffer * w,
                        uint64_t n_in, uint64_t n_out, uint64_t rows,
                        uint32_t dtype, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null stream");
        }
        if (out == nullptr || x == nullptr || w == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null buffer");
        }
        yuuka_op op{};
        op.code = YUUKA_OP_LM_HEAD;
        op.buf[0] = const_cast<yuuka_buffer *>(w);
        op.buf[1] = const_cast<yuuka_buffer *>(x);
        op.buf[2] = out;
        op.n[0] = n_in;
        op.n[1] = n_out;
        op.n[2] = rows;
        op.u[0] = dtype;
        return submit_direct(op, stream, completion);
    });
}


YUUKA_API yuuka_status yuuka_lm_head_ws(yuuka_stream * stream, yuuka_buffer * out,
                        const yuuka_buffer * x, const yuuka_buffer * w,
                        uint64_t n_in, uint64_t n_out, uint64_t rows,
                        uint32_t dtype, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null stream");
        }
        if (out == nullptr || x == nullptr || w == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null buffer");
        }
        yuuka_op op{};
        op.code = YUUKA_OP_LM_HEAD;
        op.route = YUUKA_ROUTE_LM_HEAD_WIDE;
        op.buf[0] = const_cast<yuuka_buffer *>(w);
        op.buf[1] = const_cast<yuuka_buffer *>(x);
        op.buf[2] = out;
        op.n[0] = n_in;
        op.n[1] = n_out;
        op.n[2] = rows;
        op.u[0] = dtype;
        return submit_direct(op, stream, completion);
    });
}


YUUKA_API yuuka_status yuuka_cast_f32_to_f16(yuuka_stream * stream, yuuka_buffer * dst,
                        const yuuka_buffer * src, uint64_t n, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null stream");
        }
        if (dst == nullptr || src == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null buffer");
        }
        yuuka_op op{};
        op.code = YUUKA_OP_CAST_F16;
        op.buf[0] = const_cast<yuuka_buffer *>(src);
        op.buf[1] = dst;
        op.n[0] = n;
        return submit_direct(op, stream, completion);
    });
}


YUUKA_API yuuka_status yuuka_dequant_f16(yuuka_stream * stream, yuuka_buffer * dst,
                        const yuuka_buffer * src, uint64_t n_in, uint64_t n_out,
                        uint32_t dtype, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (stream == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null stream");
        }
        if (dst == nullptr || src == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "null buffer");
        }
        yuuka_op op{};
        op.code = YUUKA_OP_DEQUANT_F16;
        op.buf[0] = const_cast<yuuka_buffer *>(src);
        op.buf[1] = dst;
        op.n[0] = n_in;
        op.n[1] = n_out;
        op.u[0] = dtype;
        return submit_direct(op, stream, completion);
    });
}



YUUKA_API yuuka_status yuuka_graph_create(yuuka_plan * plan, yuuka_stream * stream,
                                          yuuka_buffer * dynamic, int run_tail,
                                          yuuka_graph ** out) {
    return guard([&]() -> yuuka_status {
        return graph_create_impl(plan, stream, nullptr, dynamic, run_tail, false, out);
    });
}

YUUKA_API yuuka_status yuuka_graph_create_parallel(
    yuuka_plan * plan, yuuka_stream * stream, yuuka_stream * side_stream,
    yuuka_buffer * dynamic, int run_tail, yuuka_graph ** out) {
    return guard([&]() -> yuuka_status {
        return graph_create_impl(plan, stream, side_stream, dynamic, run_tail, true, out);
    });
}

YUUKA_API yuuka_status yuuka_graph_replay(yuuka_graph * graph, yuuka_stream * stream,
                                          yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (graph == nullptr || graph->exec == nullptr || stream == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "graph or stream is null");
        }
        for (yuuka_buffer * buf : graph->bound_buffers) {
            if (buf->released.load(std::memory_order_acquire)) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "graph references a released buffer");
            }
        }
        hipError_t err = hipGraphLaunch(graph->exec, stream->stream);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "graph launch: %s", hip_error(err));
        }
        if (completion != nullptr) {
            err = hipEventRecord(completion->event, stream->stream);
            if (err != hipSuccess) {
                return fail(YUUKA_ERR_DEVICE, "hipEventRecord: %s", hip_error(err));
            }
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_graph_destroy(yuuka_graph * graph) {
    return guard([&]() -> yuuka_status {
        if (graph == nullptr) {
            return YUUKA_OK;
        }
        CleanupErrors cleanup;
        if (graph->exec != nullptr) {
            cleanup.hip(hipGraphExecDestroy(graph->exec), "hipGraphExecDestroy");
        }
        if (graph->graph != nullptr) {
            cleanup.hip(hipGraphDestroy(graph->graph), "hipGraphDestroy");
        }
        for (yuuka_buffer * buf : graph->bound_buffers) {
            cleanup.record(release_buffer(buf));
        }
        graph->bound_buffers.clear();
        delete graph;
        return cleanup.finish();
    });
}

YUUKA_API yuuka_status yuuka_plan_create(yuuka_device * dev, yuuka_plan ** out) {
    return guard([&]() -> yuuka_status {
        if (out == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "plan output handle is null");
        }
        *out = nullptr;
        if (dev == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "device handle is null");
        }
        DeviceGuard device_guard(dev->index);
        auto plan = std::make_unique<yuuka_plan>();
        plan->gfx1151 = is_gfx1151(dev->prop.gcnArchName);
        plan->device_index = dev->index;
        const hipError_t err = hipEventCreateWithFlags(&plan->error_event, hipEventDisableTiming);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "plan error event create: %s", hip_error(err));
        }
        *out = plan.release();
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_plan_destroy(yuuka_plan * plan) {
    return guard([&]() -> yuuka_status {
        if (plan == nullptr) {
            return YUUKA_OK;
        }
        DeviceGuard device_guard(plan->device_index);
        CleanupErrors cleanup;
        if (plan->error_event != nullptr) {
            cleanup.hip(hipEventDestroy(plan->error_event), "plan error event destroy");
        }
        for (const parallel_range & range : plan->parallel) {
            if (range.fork_event != nullptr) {
                cleanup.hip(hipEventDestroy(range.fork_event), "parallel fork event destroy");
            }
            if (range.join_event != nullptr) {
                cleanup.hip(hipEventDestroy(range.join_event), "parallel join event destroy");
            }
        }
        for (const yuuka_op & op : plan->ops) {
            for (int i = 0; i < YUUKA_OP_BUF_SLOTS; ++i) {
                if (op.buf[i] != nullptr && op.buf[i]->ptr != nullptr) {
                    cleanup.record(release_buffer(op.buf[i]));
                }
            }
        }
        plan->ops.clear();
        delete plan;
        return cleanup.finish();
    });
}

YUUKA_API yuuka_status yuuka_plan_add_parallel(yuuka_plan * plan, uint64_t begin,
                                               uint64_t end, uint64_t join) {
    return guard([&]() -> yuuka_status {
        if (plan == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "plan is null");
        }
        const uint64_t count = plan->ops.size();
        if (begin >= end || end > join || join >= count) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "parallel range %llu..%llu..%llu is out of range for %llu ops",
                        static_cast<unsigned long long>(begin),
                        static_cast<unsigned long long>(end),
                        static_cast<unsigned long long>(join),
                        static_cast<unsigned long long>(count));
        }
        if (!plan->parallel.empty() && begin <= plan->parallel.back().join) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "parallel ranges must be ordered after the previous join");
        }
        for (uint64_t i = begin; i < end; ++i) {
            if ((plan->ops[i].flags & YUUKA_OP_FLAG_TAIL) != 0) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "parallel range cannot contain a tail operation");
            }
        }
        if ((plan->ops[join].flags & YUUKA_OP_FLAG_TAIL) != 0) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "parallel join operation cannot be tail");
        }
        DeviceGuard device_guard(plan->device_index);
        parallel_range range{};
        range.begin = size_t(begin);
        range.end = size_t(end);
        range.join = size_t(join);
        hipError_t err = hipEventCreateWithFlags(&range.fork_event, hipEventDisableTiming);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "parallel fork event create: %s", hip_error(err));
        }
        EventGuard fork_guard{range.fork_event};
        err = hipEventCreateWithFlags(&range.join_event, hipEventDisableTiming);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "parallel join event create: %s", hip_error(err));
        }
        EventGuard join_guard{range.join_event};
        plan->parallel.push_back(range);
        fork_guard.release();
        join_guard.release();
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_plan_add(yuuka_plan * plan, const yuuka_op * op) {
    return guard([&]() -> yuuka_status {
        if (plan == nullptr || op == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "plan or op is null");
        }
        if (op->code < YUUKA_OP_GEMV || op->code > YUUKA_OP_GEMM_SWIGLU_Q8_TILED) {
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown op code %u", op->code);
        }
        if (op->reserved != 0) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "reserved field must be zero");
        }
        const bool packed_input = (op->flags & YUUKA_OP_FLAG_HC_PACKED_INPUT) != 0;
        if (packed_input && op->code != YUUKA_OP_GEMM) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "only GEMM may request a packed HC input");
        }
        const OpDesc & desc = kOpDesc[op->code];
        if (desc.validate == nullptr) {
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown op code %u", op->code);
        }
        for (int i = 0; i < YUUKA_OP_BUF_SLOTS; ++i) {
            if (op->buf[i] == nullptr || op->buf[i]->ptr == nullptr) {
                continue;
            }
            if (op->buf[i]->released.load(std::memory_order_acquire)) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "op %u buffer %d is released", op->code, i);
            }
            if (plan->device_index >= 0 && op->buf[i]->device_index >= 0 &&
                op->buf[i]->device_index != plan->device_index) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "op %u buffer %d belongs to a different device", op->code, i);
            }
        }
        yuuka_status status = desc.validate(op, plan->gfx1151);
        if (status != YUUKA_OK) {
            return status;
        }
        if (packed_input) {
            if (plan->ops.empty()) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT, "packed HC input has no preceding norm");
            }
            status = validate_hc_packed_input_producer(plan->ops.back(), *op);
            if (status != YUUKA_OK) return status;
        }
        plan->ops.push_back(*op);
        for (int i = 0; i < YUUKA_OP_BUF_SLOTS; ++i) {
            if (op->buf[i] != nullptr && op->buf[i]->ptr != nullptr) {
                retain_buffer(op->buf[i]);
            }
        }
        if (packed_input) {
            // A rejected append never changes the producer's output layout.
            plan->ops[plan->ops.size() - 2].flags |= YUUKA_OP_FLAG_HC_PACKED_INPUT;
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_plan_execute_profiled(
    yuuka_plan * plan, yuuka_stream * stream, int32_t token, uint32_t position,
    int run_tail, uint32_t * op_codes, uint64_t * op_times_ns,
    uint64_t capacity, uint64_t * op_count, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        return execute_profiled_impl(plan, stream, nullptr, token, position, run_tail,
                                     false, op_codes, op_times_ns, capacity, op_count,
                                     completion);
    });
}

YUUKA_API yuuka_status yuuka_plan_execute_profiled_parallel(
    yuuka_plan * plan, yuuka_stream * stream, yuuka_stream * side_stream,
    int32_t token, uint32_t position, int run_tail, uint32_t * op_codes,
    uint64_t * op_times_ns, uint64_t capacity, uint64_t * op_count,
    yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (plan == nullptr || stream == nullptr || side_stream == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "plan, stream, or side stream is null");
        }
        if (side_stream == stream) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "side stream must differ from the main stream");
        }
        const yuuka_status stream_status = check_plan_streams(plan, stream, side_stream);
        if (stream_status != YUUKA_OK) {
            return stream_status;
        }
        return execute_profiled_impl(plan, stream, side_stream, token, position, run_tail,
                                     true, op_codes, op_times_ns, capacity, op_count,
                                     completion);
    });
}

YUUKA_API yuuka_status yuuka_plan_execute(yuuka_plan * plan, yuuka_stream * stream,
                                          int32_t token, uint32_t position,
                                          int run_tail, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (plan == nullptr || stream == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "plan or stream is null");
        }
        if (const yuuka_status sstatus = check_plan_streams(plan, stream, nullptr);
            sstatus != YUUKA_OK) {
            return sstatus;
        }
        if (const yuuka_status bstatus = check_plan_buffers(plan);
            bstatus != YUUKA_OK) {
            return bstatus;
        }
        const auto noop = [](const yuuka_op &) { return YUUKA_OK; };
        bool may_have_submitted = false;
        const yuuka_status loop_status =
            run_plan_ops(plan, stream, token, position, run_tail, noop, noop,
                         &may_have_submitted);
        if (loop_status != YUUKA_OK) {
            return finish_error_completion(stream, completion, may_have_submitted,
                                           loop_status);
        }
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return finish_error_completion(
                stream, completion, true,
                fail(YUUKA_ERR_DEVICE, "plan execute: %s", hip_error(err)));
        }
        if (completion != nullptr) {
            err = hipEventRecord(completion->event, stream->stream);
            if (err != hipSuccess) {
                return fail(YUUKA_ERR_DEVICE, "hipEventRecord: %s", hip_error(err));
            }
        }
        return YUUKA_OK;
    });
}

YUUKA_API yuuka_status yuuka_plan_execute_parallel(
    yuuka_plan * plan, yuuka_stream * stream, yuuka_stream * side_stream,
    int32_t token, uint32_t position, int run_tail, yuuka_event * completion) {
    return guard([&]() -> yuuka_status {
        if (plan == nullptr || stream == nullptr || side_stream == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "plan, stream, or side stream is null");
        }
        if (side_stream == stream) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "side stream must differ from the main stream");
        }
        const yuuka_status stream_status = check_plan_streams(plan, stream, side_stream);
        if (stream_status != YUUKA_OK) {
            return stream_status;
        }
        if (const yuuka_status bstatus = check_plan_buffers(plan);
            bstatus != YUUKA_OK) {
            return bstatus;
        }
        const auto noop = [](const yuuka_op &, yuuka_stream *) { return YUUKA_OK; };
        bool may_have_submitted = false;
        const yuuka_status loop_status =
            run_plan_ops_impl(plan, stream, side_stream, token, position, run_tail,
                              true, noop, noop, &may_have_submitted);
        if (loop_status != YUUKA_OK) {
            return finish_error_completion(stream, completion, may_have_submitted,
                                           loop_status);
        }
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return finish_error_completion(
                stream, completion, true,
                fail(YUUKA_ERR_DEVICE, "plan execute: %s", hip_error(err)));
        }
        if (completion != nullptr) {
            err = hipEventRecord(completion->event, stream->stream);
            if (err != hipSuccess) {
                return fail(YUUKA_ERR_DEVICE, "hipEventRecord: %s", hip_error(err));
            }
        }
        return YUUKA_OK;
    });
}

} // extern "C"
