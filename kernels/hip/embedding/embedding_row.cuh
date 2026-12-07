#pragma once

#include "../quant.cuh"

// Shared row expansion for the token-embedding gather kernels. The four-value
// form hoists the block header and K-quant scale/min out of four neighbouring
// values; the scalar tail covers widths that are not a multiple of four and
// the codebooks decode_span4 does not serve.
namespace yuuka_embedding {

template <uint32_t DType>
__device__ __forceinline__ void copy_row_vec4(float * out, const uint8_t * row,
                                              int64_t cols, uint32_t dtype) {
    int64_t i = int64_t(threadIdx.x) * 4;
    for (; i + 3 < cols; i += int64_t(blockDim.x) * 4) {
        float w[4];
        decode_span4<DType>(row, i, w);
        *reinterpret_cast<float4 *>(out + i) = make_float4(w[0], w[1], w[2], w[3]);
    }
    const int64_t tail = (cols / 4) * 4;
    for (int64_t j = tail + threadIdx.x; j < cols; j += blockDim.x) {
        out[j] = packed_value(dtype, row, j);
    }
}

template <uint32_t DType>
__device__ __forceinline__ void copy_row(float * out, const uint8_t * row,
                                         int64_t cols, uint32_t dtype) {
    if (cols % 4 == 0) {
        copy_row_vec4<DType>(out, row, cols, dtype);
        return;
    }
    for (int64_t i = threadIdx.x; i < cols; i += blockDim.x) {
        out[i] = packed_value(dtype, row, i);
    }
}

__device__ __forceinline__ void copy_row_dispatch(float * out, const uint8_t * row,
                                                  int64_t cols, uint32_t dtype) {
    switch (dtype) {
        case YUUKA_DTYPE_F32: copy_row<YUUKA_DTYPE_F32>(out, row, cols, dtype); break;
        case YUUKA_DTYPE_F16: copy_row<YUUKA_DTYPE_F16>(out, row, cols, dtype); break;
        case YUUKA_DTYPE_BF16: copy_row<YUUKA_DTYPE_BF16>(out, row, cols, dtype); break;
        case YUUKA_DTYPE_Q4_0: copy_row<YUUKA_DTYPE_Q4_0>(out, row, cols, dtype); break;
        case YUUKA_DTYPE_Q5_0: copy_row<YUUKA_DTYPE_Q5_0>(out, row, cols, dtype); break;
        case YUUKA_DTYPE_Q8_0: copy_row<YUUKA_DTYPE_Q8_0>(out, row, cols, dtype); break;
        case YUUKA_DTYPE_Q4_K: copy_row<YUUKA_DTYPE_Q4_K>(out, row, cols, dtype); break;
        case YUUKA_DTYPE_Q5_K: copy_row<YUUKA_DTYPE_Q5_K>(out, row, cols, dtype); break;
        case YUUKA_DTYPE_Q6_K: copy_row<YUUKA_DTYPE_Q6_K>(out, row, cols, dtype); break;
        case YUUKA_DTYPE_IQ4_NL: copy_row<YUUKA_DTYPE_IQ4_NL>(out, row, cols, dtype); break;
        case YUUKA_DTYPE_IQ4_XS: copy_row<YUUKA_DTYPE_IQ4_XS>(out, row, cols, dtype); break;
        default:
            for (int64_t i = threadIdx.x; i < cols; i += blockDim.x) {
                out[i] = packed_value(dtype, row, i);
            }
            break;
    }
}

} // namespace yuuka_embedding
