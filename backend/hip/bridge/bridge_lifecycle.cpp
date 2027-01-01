#include "bridge_internal.h"

#include "yuuka_kernels.h"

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
        auto created = std::make_unique<yuuka_stream>();
        created->stream = stream;
        created->device_index = dev->index;
        *out = created.release();
        stream_guard.release();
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
        if (stream->bf16_blas != nullptr || stream->blas_f16 != nullptr ||
            stream->attn_blas != nullptr) {
            cleanup.hip(hipStreamSynchronize(stream->stream), "rocBLAS stream synchronize");
        }
        if (stream->bf16_blas != nullptr) {
            const std::lock_guard<std::mutex> lock(stream->bf16_blas_mutex);
            const int status = yuuka::destroy_gemm_blas_handle(stream->bf16_blas);
            if (status != 0) {
                cleanup.record(fail(YUUKA_ERR_DEVICE,
                                    "BF16 rocBLAS handle destruction failed with status %d", status));
            }
            stream->bf16_blas = nullptr;
        }
        if (stream->blas_f16 != nullptr) {
            const std::lock_guard<std::mutex> lock(stream->blas_f16_mutex);
            const int status = yuuka::destroy_gemm_blas_handle(stream->blas_f16);
            if (status != 0) {
                cleanup.record(fail(YUUKA_ERR_DEVICE,
                                    "F16 rocBLAS handle destruction failed with status %d", status));
            }
            stream->blas_f16 = nullptr;
        }
        if (stream->attn_blas != nullptr) {
            const std::lock_guard<std::mutex> lock(stream->attn_blas_mutex);
            const int status = yuuka::destroy_gemm_blas_handle(stream->attn_blas);
            if (status != 0) {
                cleanup.record(fail(YUUKA_ERR_DEVICE,
                                    "attention rocBLAS handle destruction failed with status %d", status));
            }
            stream->attn_blas = nullptr;
        }
        if (stream->stream != nullptr) {
            cleanup.hip(hipStreamDestroy(stream->stream), "hipStreamDestroy");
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
        created->device_index = dev->index;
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
        DeviceGuard device_guard(event->device_index);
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
        DeviceGuard device_guard(event->device_index);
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
        if (const yuuka_status estatus = check_event_stream(completion, stream);
            estatus != YUUKA_OK) {
            return estatus;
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
        if (dynamic->released.load(std::memory_order_acquire) ||
            dynamic->ptr == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "dynamic buffer is released");
        }
        if (dynamic->bytes < 2 * sizeof(int32_t)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "dynamic buffer must hold two int32 values");
        }
        if (stream->device_index >= 0 && dynamic->device_index >= 0 &&
            stream->device_index != dynamic->device_index) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "dynamic buffer and stream belong to different devices");
        }
        DeviceGuard device_guard(stream->device_index);
        const hipError_t err = yuuka::launch_dynamic_set(
            static_cast<int32_t *>(dynamic->ptr), token, position, stream->stream);
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "dynamic parameter set launch: %s",
                        hip_error(err));
        }
        return YUUKA_OK;
    });
}

} // extern "C"
