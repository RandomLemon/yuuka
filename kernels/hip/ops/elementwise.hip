#include "../yuuka_kernels.h"

namespace {

__global__ void add_f32_kernel(float * dst, const float * a, const float * b, uint64_t n) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = a[i] + b[i];
    }
}

__global__ void dynamic_advance_kernel(int32_t * dynamic, uint32_t delta) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        reinterpret_cast<uint32_t *>(dynamic)[1] += delta;
    }
}

// argmax_f32_kernel picks the lowest-index maximum of one logit row. The
// reduction replaces a candidate only on a strictly greater value, with a
// lowest-index tie-break, so it matches a serial ascending scan: a tie keeps
// the first index and a NaN never replaces a finite best.
__global__ void argmax_f32_kernel(const float * logits, int32_t * tokens,
                                  float * values, int vocab) {
    const int row = blockIdx.x;
    const float * v = logits + static_cast<size_t>(row) * static_cast<size_t>(vocab);
    // A serial ascending scan keeps index 0 when v[0] is NaN, because no NaN
    // satisfies "strictly greater". Otherwise a NaN never becomes the best, so
    // the reduction ignores NaNs and the final write restores the v[0] case.
    const bool first_nan = isnan(v[0]);
    float best = -INFINITY;
    int best_index = 0x7fffffff;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float x = v[i];
        if (isnan(x)) {
            continue;
        }
        if (x > best || (x == best && i < best_index)) {
            best = x;
            best_index = i;
        }
    }
    __shared__ float warp_best[32];
    __shared__ int warp_index[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_down_sync(0xffffffffffffffffull, best, offset);
        const int other_index = __shfl_down_sync(0xffffffffffffffffull, best_index, offset);
        if (other > best || (other == best && other_index < best_index)) {
            best = other;
            best_index = other_index;
        }
    }
    if (lane == 0) {
        warp_best[warp] = best;
        warp_index[warp] = best_index;
    }
    __syncthreads();
    if (warp == 0) {
        const int warps = (blockDim.x + 31) / 32;
        best = lane < warps ? warp_best[lane] : -INFINITY;
        best_index = lane < warps ? warp_index[lane] : 0x7fffffff;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other = __shfl_down_sync(0xffffffffffffffffull, best, offset);
            const int other_index = __shfl_down_sync(0xffffffffffffffffull, best_index, offset);
            if (other > best || (other == best && other_index < best_index)) {
                best = other;
                best_index = other_index;
            }
        }
        if (lane == 0) {
            if (first_nan) {
                tokens[row] = 0;
                if (values != nullptr) {
                    values[row] = v[0];
                }
            } else {
                tokens[row] = best_index;
                if (values != nullptr) {
                    values[row] = best;
                }
            }
        }
    }
}

} // namespace

namespace yuuka {

void launch_add_f32(float * dst, const float * a, const float * b, uint64_t n,
                    hipStream_t stream) {
    if (n == 0) {
        return;
    }
    constexpr unsigned threads = 256;
    const unsigned blocks = static_cast<unsigned>((n + threads - 1) / threads);
    add_f32_kernel<<<blocks, threads, 0, stream>>>(dst, a, b, n);
}

hipError_t launch_dynamic_advance_f32(int32_t * dynamic, uint32_t delta,
                                      hipStream_t stream) {
    if (dynamic == nullptr) {
        return hipErrorInvalidValue;
    }
    dynamic_advance_kernel<<<1, 1, 0, stream>>>(dynamic, delta);
    return hipGetLastError();
}

namespace {

__global__ void dynamic_set_kernel(int32_t * dynamic, int32_t token,
                                   uint32_t position) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        dynamic[0] = token;
        reinterpret_cast<uint32_t *>(dynamic)[1] = position;
    }
}

} // namespace

hipError_t launch_dynamic_set(int32_t * dynamic, int32_t token,
                              uint32_t position, hipStream_t stream) {
    if (dynamic == nullptr) {
        return hipErrorInvalidValue;
    }
    dynamic_set_kernel<<<1, 1, 0, stream>>>(dynamic, token, position);
    return hipGetLastError();
}

void launch_argmax_f32(const float * logits, int32_t * tokens, float * values,
                       int rows, int vocab, hipStream_t stream) {
    if (logits == nullptr || tokens == nullptr || rows <= 0 || vocab <= 0) {
        return;
    }
    // A single block owns one row; widening it to 1024 threads spreads the
    // 248k-row draft head's logit scan over four times as many lanes while the
    // associative (value, lowest-index) reduction keeps the exact tie rule.
    const unsigned threads = vocab >= 4096 ? 1024 : 256;
    argmax_f32_kernel<<<static_cast<unsigned>(rows), threads, 0, stream>>>(
        logits, tokens, values, vocab);
}

} // namespace yuuka
