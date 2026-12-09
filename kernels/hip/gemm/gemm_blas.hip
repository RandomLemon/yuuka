#include "yuuka_kernels.h"

#include "../common.cuh"

#include <rocblas/rocblas.h>

#include <mutex>

namespace {

// Process-lifetime handle for the existing F16 route.
rocblas_handle cached_handle() {
    static rocblas_handle handle = nullptr;
    static std::once_flag once;
    std::call_once(once, []() {
        if (rocblas_create_handle(&handle) != rocblas_status_success) {
            handle = nullptr;
        }
    });
    return handle;
}

} // namespace


// Activation casts shared by the rocBLAS paths and the dense routes.
namespace {

constexpr int kThreads = 256;

__global__ void cast_f32_to_f16_kernel(__half * dst, const float * src, int64_t n) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        dst[i] = __float2half(src[i]);
    }
}

// cast_f32_to_f16_vec_kernel converts eight values per thread with 16-byte
// loads and stores. The cached activation cast of the wide dense route moves
// rows*n_in elements per projection group, so the wide form is the measured
// path; the scalar kernel stays for unaligned offsets and tails.
__global__ void cast_f32_to_f16_vec_kernel(__half2 * dst, const float4 * src,
                                           int64_t groups) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < groups; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float4 lo = src[2 * i];
        const float4 hi = src[2 * i + 1];
        uint4 packed;
        packed.x = __builtin_bit_cast(uint32_t, __floats2half2_rn(lo.x, lo.y));
        packed.y = __builtin_bit_cast(uint32_t, __floats2half2_rn(lo.z, lo.w));
        packed.z = __builtin_bit_cast(uint32_t, __floats2half2_rn(hi.x, hi.y));
        packed.w = __builtin_bit_cast(uint32_t, __floats2half2_rn(hi.z, hi.w));
        reinterpret_cast<uint4 *>(dst)[i] = packed;
    }
}

__global__ void cast_f16_to_f32_kernel(float * dst, const __half * src, int64_t n) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        dst[i] = __half2float(src[i]);
    }
}

template <bool Vectorized>
__global__ void cast_f32_to_bf16_kernel(uint16_t * dst, const float * src, uint64_t count) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += uint64_t(gridDim.x) * blockDim.x) {
        if constexpr (Vectorized) {
            const float4 v = reinterpret_cast<const float4 *>(src)[i];
            reinterpret_cast<uint2 *>(dst)[i] = pack_bf16x4(v);
        } else {
            dst[i] = bf16_rne(src[i]);
        }
    }
}

__global__ void cast_bf16_to_f32_kernel(float * dst, const uint16_t * src, uint64_t n) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = __uint_as_float(uint32_t(src[i]) << 16);
    }
}

} // namespace

namespace yuuka {

int launch_gemm_blas_f16(float * out, void * out16, const void * x16,
                         const void * w, uint64_t n_in, uint64_t n_out,
                         uint64_t batch, hipStream_t stream) {
    rocblas_handle handle = cached_handle();
    if (handle == nullptr) {
        return -1;
    }
    rocblas_status stream_status = rocblas_set_stream(handle, stream);
    if (stream_status != rocblas_status_success) {
        return static_cast<int>(stream_status);
    }
    // The alpha and beta scalars match the compute type.
    const float alpha = 1.0f;
    const float beta = 0.0f;
    // out is row-major [batch, n_out], which is column-major [n_out, batch]
    // with leading dimension n_out. W is [n_out, n_in] row-major, so it is the
    // transposed operand of a column-major [n_in, n_out] matrix.
    //
    // FP32 compute with an FP16 destination keeps the FP32 accumulator, so
    // rocBLAS rounds each output once instead of rounding the running sum after
    // every K step. That FP16 form of the result lands in the caller-owned
    // out16 scratch, and one cast kernel converts it to the FP32 result. FP16
    // compute measured 1.6x faster and is rejected: it moved the prefill logits
    // by 0.305 against the 0.05 gate (docs/benchmarks.md).
    rocblas_status status = rocblas_gemm_ex(
        handle, rocblas_operation_transpose, rocblas_operation_none,
        static_cast<rocblas_int>(n_out), static_cast<rocblas_int>(batch),
        static_cast<rocblas_int>(n_in), &alpha,
        w, rocblas_datatype_f16_r, static_cast<rocblas_int>(n_in),
        x16, rocblas_datatype_f16_r, static_cast<rocblas_int>(n_in), &beta,
        out16, rocblas_datatype_f16_r, static_cast<rocblas_int>(n_out),
        out16, rocblas_datatype_f16_r, static_cast<rocblas_int>(n_out),
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    if (status != rocblas_status_success) {
        return static_cast<int>(status);
    }
    launch_cast_f16_to_f32(out, out16, n_out * batch, stream);
    return 0;
}

int create_gemm_blas_handle(hipStream_t stream, void ** out) {
    rocblas_handle handle = nullptr;
    rocblas_status status = rocblas_create_handle(&handle);
    if (status == rocblas_status_success) {
        status = rocblas_set_stream(handle, stream);
        if (status != rocblas_status_success) {
            const rocblas_status cleanup = rocblas_destroy_handle(handle);
            if (cleanup != rocblas_status_success) return static_cast<int>(cleanup);
        } else {
            *out = handle;
        }
    }
    return static_cast<int>(status);
}

int destroy_gemm_blas_handle(void * handle) {
    return static_cast<int>(rocblas_destroy_handle(static_cast<rocblas_handle>(handle)));
}

int launch_gemm_blas_bf16(void * opaque, float * out, void * scratch, const void * x,
                          const void * w, uint64_t n_in, uint64_t n_out, uint64_t batch,
                          hipStream_t stream) {
    const auto handle = static_cast<rocblas_handle>(opaque);

    const float alpha = 1.0f, beta = 0.0f;
    const auto m = static_cast<rocblas_int>(n_out);
    const auto n = static_cast<rocblas_int>(batch);
    const auto k = static_cast<rocblas_int>(n_in);
    const auto submit = [&](void * dst, rocblas_datatype type) {
        return rocblas_gemm_ex(handle, rocblas_operation_transpose, rocblas_operation_none,
            m, n, k, &alpha, w, rocblas_datatype_bf16_r, k, x, rocblas_datatype_bf16_r, k,
            &beta, dst, type, m, dst, type, m, rocblas_datatype_f32_r,
            rocblas_gemm_algo_standard, 0, 0);
    };
    rocblas_status status = submit(out, rocblas_datatype_f32_r);
    if (status == rocblas_status_not_implemented) {
        status = submit(scratch, rocblas_datatype_bf16_r);
        if (status == rocblas_status_success) {
            launch_cast_bf16_to_f32(out, scratch, n_out * batch, stream);
        }
    }
    return static_cast<int>(status);
}


void launch_cast_f32_to_f16(void * dst, const float * src, uint64_t n,
                            hipStream_t stream) {
    if (n == 0) {
        return;
    }
    const bool vectorized = n % 8 == 0 &&
                            reinterpret_cast<uintptr_t>(dst) % 16 == 0 &&
                            reinterpret_cast<uintptr_t>(src) % 16 == 0;
    if (vectorized) {
        const uint64_t groups = n / 8;
        const int blocks = static_cast<int>((groups + kThreads - 1) / kThreads);
        cast_f32_to_f16_vec_kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<__half2 *>(dst), reinterpret_cast<const float4 *>(src),
            static_cast<int64_t>(groups));
        return;
    }
    const int blocks = static_cast<int>((n + kThreads - 1) / kThreads);
    cast_f32_to_f16_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<__half *>(dst), src, static_cast<int64_t>(n));
}

void launch_cast_f16_to_f32(void * dst, const void * src, uint64_t n,
                            hipStream_t stream) {
    if (n == 0) {
        return;
    }
    const int blocks = static_cast<int>((n + kThreads - 1) / kThreads);
    cast_f16_to_f32_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<float *>(dst), static_cast<const __half *>(src),
        static_cast<int64_t>(n));
}

void launch_cast_f32_to_bf16(void * dst, const float * src, uint64_t n, hipStream_t stream) {
    if (n == 0) return;
    const bool vectorized = n % 4 == 0 && reinterpret_cast<uintptr_t>(src) % alignof(float4) == 0 &&
                            reinterpret_cast<uintptr_t>(dst) % alignof(uint2) == 0;
    const uint64_t count = vectorized ? n / 4 : n;
    const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>((count - 1) / kThreads + 1, 65535));
    auto * packed = static_cast<uint16_t *>(dst);
    if (vectorized) {
        cast_f32_to_bf16_kernel<true><<<blocks, kThreads, 0, stream>>>(packed, src, count);
    } else {
        cast_f32_to_bf16_kernel<false><<<blocks, kThreads, 0, stream>>>(packed, src, count);
    }
}

void launch_cast_bf16_to_f32(float * dst, const void * src, uint64_t n, hipStream_t stream) {
    if (n == 0) return;
    const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>((n - 1) / kThreads + 1, 65535));
    cast_bf16_to_f32_kernel<<<blocks, kThreads, 0, stream>>>(
        dst, static_cast<const uint16_t *>(src), n);
}

} // namespace yuuka
