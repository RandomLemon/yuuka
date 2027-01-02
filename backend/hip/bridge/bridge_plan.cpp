#include "bridge_internal.h"

#include "yuuka_kernels.h"

#include <memory>
#include <string>
#include <vector>

// A packed HC input is local to a pair of adjacent ops. Both must be
// executed or skipped together and agree on the exact BF16 activation span.
yuuka_status validate_hc_packed_input_producer(const yuuka_op & norm, const yuuka_op & gemm) {
    const bool write = norm.code == YUUKA_OP_HC_WRITE_NORM;
    if ((!write && norm.code != YUUKA_OP_HC_NORM) ||
        ((norm.flags ^ gemm.flags) & YUUKA_OP_FLAG_TAIL) != 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "packed HC input requires a matching preceding HC norm");
    }
    if (!yuuka::hc_packed_down_producer_supported(norm.n[0], norm.n[1], norm.n[2],
                                                  gemm.n[0], gemm.n[1], gemm.n[2])) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "packed HC input requires a supported HC geometry producer pair (hidden=%llu streams=%llu rows=%llu n_in=%llu n_out=%llu batch=%llu)",
                    static_cast<unsigned long long>(norm.n[0]),
                    static_cast<unsigned long long>(norm.n[1]),
                    static_cast<unsigned long long>(norm.n[2]),
                    static_cast<unsigned long long>(gemm.n[0]),
                    static_cast<unsigned long long>(gemm.n[1]),
                    static_cast<unsigned long long>(gemm.n[2]));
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

yuuka_status execute_op(yuuka_op const & op, int32_t token, uint32_t position,
                        yuuka_stream * owner, const int32_t * dynamic) {
    if (op.code < YUUKA_OP_GEMV || op.code > YUUKA_OP_GEMM_SWIGLU_Q8_TILED) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unknown plan op %u", op.code);
    }
    const OpDesc & desc = op_desc(op.code);
    if (desc.dispatch == nullptr) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unknown plan op %u", op.code);
    }
    const OpContext ctx{token, position, owner, dynamic};
    const yuuka_status status = desc.dispatch(op, ctx);
    if (status != YUUKA_OK) {
        return status;
    }
    // A void launcher reports a launch-configuration failure only through the
    // sticky HIP error, so observe it here, per operation: the failure names
    // the operation that could not launch, the caller stops instead of
    // submitting the remaining operations against an invalid state, and a
    // stale error from an earlier call cannot be attributed to a later one.
    const hipError_t launch_error = hipGetLastError();
    if (launch_error != hipSuccess) {
        return fail(YUUKA_ERR_DEVICE, "%s (op %u route %u) launch failed: %s",
                    desc.name, op.code, op.route, hip_error(launch_error));
    }
    return YUUKA_OK;
}

// Direct entry points build one plan operation, run the same validator and

yuuka_status validate_direct_op(const yuuka_op & op) {
    if (op.code < YUUKA_OP_GEMV || op.code > YUUKA_OP_GEMM_SWIGLU_Q8_TILED) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unknown op code %u", op.code);
    }
    const OpDesc & desc = op_desc(op.code);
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
    if (const yuuka_status estatus = check_event_stream(completion, stream);
        estatus != YUUKA_OK) {
        return estatus;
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
    if (yuuka_status estatus = check_event_stream(completion, stream); estatus != YUUKA_OK) {
        return estatus;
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

extern "C" {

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
        if (const yuuka_status estatus = check_event_stream(completion, stream);
            estatus != YUUKA_OK) {
            return estatus;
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
        // The plan path is explicit everywhere; this direct entry point
        // resolves it the way the host planner does.
        op.u[1] = dtype == YUUKA_DTYPE_F32 ? YUUKA_GEMM_PATH_F32
                : (dtype == YUUKA_DTYPE_BF16 ? YUUKA_GEMM_PATH_BF16
                                             : YUUKA_GEMM_PATH_WMMA);
        if (dtype == YUUKA_DTYPE_F32) {
            // Same resolution as SelectF32RouterSchedule in Go, including the
            // alignment rule: a misaligned span keeps the scalar kernel.
            const bool cell = n_in == 2048 && n_out == 256 && batch > 0 &&
                              batch <= YUUKA_F32_ROUTER_MAX_ROWS &&
                              reinterpret_cast<uintptr_t>(x->ptr) % 16 == 0 &&
                              reinterpret_cast<uintptr_t>(w->ptr) % 16 == 0;
            op.u[2] = !cell ? YUUKA_F32_SCHEDULE_SCALAR
                   : (batch >= YUUKA_F32_ROUTER_WIDE_MIN_ROWS
                          ? YUUKA_F32_SCHEDULE_WIDE104
                          : (batch <= YUUKA_F32_ROUTER_ORDER_ROWS
                                 ? YUUKA_F32_SCHEDULE_TILE64_ROW_FIRST
                                 : YUUKA_F32_SCHEDULE_TILE64_COLUMN_FIRST));
        }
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
        // The direct entry point has no policy fields: Q8_0 uses the direct
        // layout with the default 64-token tile, while other dtypes use the
        // portable generic tile. Measured direct routes require a plan op.
        op.n[3] = dtype == YUUKA_DTYPE_Q8_0 ? 1u : 0u;
        op.u[0] = dtype;
        op.u[1] = YUUKA_GEMM_PATH_MMQ;
        op.u[2] = 64;
        op.u[3] = 0;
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
        const OpDesc & desc = op_desc(op->code);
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
        // The declared flag mask is the outer contract: a validator that checks
        // flags keeps its own status and message, and a validator that does not
        // check them can no longer accept a bit ops.def does not declare.
        // The declared route set is the outer contract for routes: a route row on
        // another opcode does not make the route legal here, so an operation that
        // uses an undeclared route fails instead of running a path nothing
        // declared.
        if (!yuuka::op_route_declared(op->code, op->route)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "op %u route %u is not declared by ops.def", op->code, op->route);
        }
        const uint32_t declared_flags = yuuka::op_flag_mask(op->code, op->route);
        if ((op->flags & ~declared_flags) != 0u) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "op %u route %u sets flag bits %#x that ops.def does not declare (declared %#x)",
                        op->code, op->route, op->flags & ~declared_flags, declared_flags);
        }
        // The declared field attributes are the outer contract for values: a
        // validator keeps its own status and message, and a field it never
        // constrains can no longer carry a value outside the declared range.
        status = check_op_field_attrs(*op);
        if (status != YUUKA_OK) {
            return status;
        }
        // The declared slot mask is the outer contract for bindings: a buffer in
        // a slot the row does not declare is a binding nothing reads. A declared
        // slot may stay unbound, because ops.def does not declare which slots
        // are optional.
        const yuuka::OpSlotAccess declared_slots = yuuka::op_slot_access(op->code, op->route);
        const uint32_t declared_mask = declared_slots.ro | declared_slots.rw;
        for (int i = 0; i < YUUKA_OP_BUF_SLOTS; ++i) {
            if (op->buf[i] == nullptr || op->buf[i]->ptr == nullptr) {
                continue;
            }
            if (((declared_mask >> i) & 1u) == 0u) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "op %u route %u binds slot %d, which ops.def does not declare (declared %#x)",
                            op->code, op->route, i, declared_mask);
            }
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
        if (const yuuka_status estatus = check_event_stream(completion, stream);
            estatus != YUUKA_OK) {
            return estatus;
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
        if (const yuuka_status estatus = check_event_stream(completion, stream);
            estatus != YUUKA_OK) {
            return estatus;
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
