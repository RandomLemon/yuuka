#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "yuuka_types.h"

__device__ __forceinline__ float gate_activation(float value, uint32_t mode) {
    return (mode == YUUKA_GATE_SIGMOID ? 1.0f : value) / (1.0f + expf(-value));
}

// kSsmConvTileTokens is the depthwise-convolution tile of the fused gated
// delta-net input projection. The projection epilogue convolves tokens
// 3..31 of every tile from its LDS window and leaves the first three raw for
// the boundary pass, which reads the previous tile's last three raw rows (or
// the previous chunk's carry state at a chunk boundary).
constexpr int kSsmConvTileTokens = 32;

// ssm_conv4_value evaluates one channel's four-tap causal convolution and its
// sigmoid gate in the single pinned FP32 order. The batch convolution, the
// row-pair kernel, the fused projection epilogue, and the boundary pass all
// call it, so a token's convolution does not depend on the pass width.
__device__ __forceinline__ float ssm_conv4_value(float4 taps, float x0, float x1,
                                                 float x2, float x3) {
    float sum = 0.0f;
    sum += taps.x * x0;
    sum += taps.y * x1;
    sum += taps.z * x2;
    sum += taps.w * x3;
    return sum / (1.0f + expf(-sum));
}

__device__ __forceinline__ float load_f16_device(const void * ptr) {
    return __half2float(*reinterpret_cast<const __half *>(ptr));
}

__device__ __forceinline__ float load_bf16_device(const void * ptr) {
    uint16_t bits;
    __builtin_memcpy(&bits, ptr, sizeof(bits));
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint16_t bf16_rne(float value) {
    uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return uint16_t((bits >> 16) | 0x0040u);
    }
    return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ uint2 pack_bf16x4(float4 v) {
    return make_uint2(uint32_t(bf16_rne(v.x)) | (uint32_t(bf16_rne(v.y)) << 16),
                      uint32_t(bf16_rne(v.z)) | (uint32_t(bf16_rne(v.w)) << 16));
}

// warp_reduce_sum reduces a value across a full 32-lane wave. Every lane
// receives the total, so callers can use the result without a block barrier.
__device__ __forceinline__ float warp_reduce_sum(float value) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffffffffffull, value, offset);
    }
    return value;
}

// One 16-byte span of the packed HC activation in
// [row group of 16][K span of 8][row in group][BF16 digit] order.
__host__ __device__ constexpr int64_t hc_packed_input_index(int64_t row, int64_t k, int64_t width) {
    return (row / 16 * (width / 8) + k / 8) * 16 + row % 16;
}

// aligned16 reports whether a pointer is aligned for a 16-byte vector load or
// store. Host launchers and device kernels use the same test.
__host__ __device__ __forceinline__ bool aligned16(const void * ptr) {
    return reinterpret_cast<uintptr_t>(ptr) % alignof(float4) == 0;
}

template <int kThreads>
__device__ __forceinline__ float block_reduce_sum(float value, float * scratch) {
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (static_cast<int>(threadIdx.x) < stride) {
            scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        }
        __syncthreads();
    }
    return scratch[0];
}
