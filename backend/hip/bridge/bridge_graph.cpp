#include "bridge_internal.h"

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
        (((op.flags & (YUUKA_OP_FLAG_ATTN_NORM_ROPE | YUUKA_OP_FLAG_ATTN_KV_STORE)) != 0) ||
         op.u[1] == YUUKA_GEMM_PATH_BLAS)) {
        return false;
    }
    switch (op_desc(op.code).capture) {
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
    if (stream->device_index >= 0 && dynamic->device_index >= 0 &&
        dynamic->device_index != stream->device_index) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "dynamic buffer and stream belong to different devices");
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
        if (op.code == YUUKA_OP_GEMM && op.u[1] == YUUKA_GEMM_PATH_BLAS) {
            return fail(YUUKA_ERR_UNSUPPORTED,
                        "rocBLAS GEMM uses stream-owned handles and is not graph-capturable");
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
    graph->device_index = stream->device_index;
    graph->bound_buffers = std::move(bound.refs);
    bound.refs.clear();
    *out = graph.release();
    captured_guard.release();
    exec_guard.release();
    return YUUKA_OK;
}

extern "C" {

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
        if (graph->device_index >= 0 && stream->device_index >= 0 &&
            graph->device_index != stream->device_index) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "graph and stream belong to different devices");
        }
        if (const yuuka_status estatus = check_event_stream(completion, stream);
            estatus != YUUKA_OK) {
            return estatus;
        }
        for (yuuka_buffer * buf : graph->bound_buffers) {
            if (buf->released.load(std::memory_order_acquire)) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "graph references a released buffer");
            }
        }
        DeviceGuard device_guard(stream->device_index);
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
        DeviceGuard device_guard(graph->device_index);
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

} // extern "C"
