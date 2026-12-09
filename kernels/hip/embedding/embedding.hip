#include "../common.cuh"
#include "../quant.cuh"
#include "../yuuka_kernels.h"
#include "embedding_row.cuh"

namespace {

constexpr int kThreads = 256;

__global__ void embedding_f32_kernel(float * out, const uint8_t * weights, int32_t token,
                                     uint64_t row_bytes, int64_t cols, uint32_t dtype) {
    const uint8_t * row = weights + static_cast<uint64_t>(token) * row_bytes;
    yuuka_embedding::copy_row_dispatch(out, row, cols, dtype);
}

__global__ void embedding_dynamic_f32_kernel(float * out, const uint8_t * weights,
                                             const int32_t * dynamic,
                                             uint64_t row_bytes, int64_t cols,
                                             uint32_t dtype) {
    const int32_t token = dynamic[0];
    const uint8_t * row = weights + static_cast<uint64_t>(token) * row_bytes;
    yuuka_embedding::copy_row_dispatch(out, row, cols, dtype);
}


__global__ void embedding_batch_f32_kernel(float * out, const uint8_t * weights,
                                           const int32_t * tokens, int rows,
                                           uint64_t row_bytes, int64_t cols,
                                           uint32_t dtype) {
    (void)rows;
    const int row = blockIdx.x;
    const int32_t token = tokens[row];
    const uint8_t * src = weights + static_cast<uint64_t>(token) * row_bytes;
    float * dst = out + static_cast<int64_t>(row) * cols;
    yuuka_embedding::copy_row_dispatch(dst, src, cols, dtype);
}

} // namespace

namespace yuuka {

void launch_embedding_f32(float * out, const void * weights, int32_t token,
                          uint64_t row_bytes, int64_t cols, uint32_t dtype,
                          hipStream_t stream) {
    embedding_f32_kernel<<<1, kThreads, 0, stream>>>(
        out, static_cast<const uint8_t *>(weights), token, row_bytes, cols, dtype);
}

void launch_embedding_dynamic_f32(float * out, const void * weights,
                                  const int32_t * dynamic, uint64_t row_bytes,
                                  int64_t cols, uint32_t dtype, hipStream_t stream) {
    embedding_dynamic_f32_kernel<<<1, kThreads, 0, stream>>>(
        out, static_cast<const uint8_t *>(weights), dynamic, row_bytes, cols, dtype);
}


void launch_embedding_batch_f32(float * out, const void * weights,
                                const int32_t * tokens, int rows, uint64_t row_bytes,
                                int64_t cols, uint32_t dtype, hipStream_t stream) {
    if (rows <= 0 || cols <= 0) {
        return;
    }
    embedding_batch_f32_kernel<<<rows, kThreads, 0, stream>>>(
        out, static_cast<const uint8_t *>(weights), tokens, rows, row_bytes, cols, dtype);
}

} // namespace yuuka
