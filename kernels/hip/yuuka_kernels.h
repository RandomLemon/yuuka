#ifndef YUUKA_KERNELS_H
#define YUUKA_KERNELS_H

#include <hip/hip_runtime.h>
#include <stdint.h>

// Launch-status convention.
//
// A launcher that returns void has already had its shape, dtype and buffer
// spans validated by the bridge; its only remaining failure is a
// launch-configuration error, which the bridge observes with hipGetLastError()
// right after the dispatch, once per operation, so the failure names the
// operation that could not launch. Do not add a silent early return to a void
// launcher: reject the shape in the bridge, where the caller can act on it.
//
// A launcher that returns hipError_t (the QSA, hyper-connection, PLE and
// prefill-attention routes) or int (the MoE routes return yuuka_status values,
// the rocBLAS routes return the rocBLAS status) selects its tile or handle
// inside the launcher, so the caller inspects the return code. Those codes are
// reported in their own status domain and are not interchangeable with
// hipError_t. Any launcher that returns a status code and launches a kernel
// must observe hipGetLastError() before returning success;
// hipPeekAtLastError() does not clear the sticky HIP error, so a later
// operation's check could misattribute a stale failure. scripts/check_launch_status.py
// enforces that.
//
// bool launchers validate a route and may submit device work. false means the
// route was not attempted (the caller may fall back); true means it was
// attempted and the caller must observe hipGetLastError() after the dispatch.
// A bool launcher must not return false after a launch and must leave the
// sticky launch error for its caller to observe.

// Packed HC BF16 down capability table: each entry is one
// (hidden, streams, low rank, packed-input rows) cell the kernels serve. The
// bridge validates plan geometry against this table, and the Go route package
// carries the same declaration for planning.
namespace yuuka {

struct HCPackedDownCapability {
    uint64_t hidden;
    uint64_t streams;
    uint64_t low_rank;
    uint64_t packed_input_rows;
};

constexpr HCPackedDownCapability kHCPackedDownCapabilities[] = {
    {2560u, 4u, 320u, 512u},
};

inline bool hc_packed_down_shape_supported(uint64_t n_in, uint64_t n_out) {
    for (const auto & cap : kHCPackedDownCapabilities) {
        if (cap.hidden * cap.streams == n_in && cap.low_rank == n_out) {
            return true;
        }
    }
    return false;
}

inline bool hc_packed_down_packed_input_supported(uint64_t n_in, uint64_t n_out,
                                                   uint64_t rows) {
    for (const auto & cap : kHCPackedDownCapabilities) {
        if (cap.hidden * cap.streams == n_in && cap.low_rank == n_out &&
            cap.packed_input_rows == rows) {
            return true;
        }
    }
    return false;
}

inline bool hc_packed_down_producer_supported(uint64_t hidden, uint64_t streams,
                                              uint64_t rows, uint64_t n_in,
                                              uint64_t n_out, uint64_t batch) {
    for (const auto & cap : kHCPackedDownCapabilities) {
        if (cap.hidden == hidden && cap.streams == streams && cap.low_rank == n_out &&
            cap.hidden * cap.streams == n_in && cap.packed_input_rows == rows &&
            batch == rows) {
            return true;
        }
    }
    return false;
}

} // namespace yuuka

namespace yuuka {

void launch_add_f32(float * dst, const float * a, const float * b, uint64_t n,
                    hipStream_t stream);

void launch_gemv_bf16_iq4(float * out, const float * x, const void * w,
                           uint64_t n_in, uint64_t n_out, uint64_t batch,
                           uint32_t dtype, hipStream_t stream);
void launch_gemv_f32(float * out, const float * x, const float * w,
                     uint64_t n_in, uint64_t n_out, hipStream_t stream);
void launch_gemv_f16(float * out, const float * x, const void * w,
                     uint64_t n_in, uint64_t n_out, hipStream_t stream);
void launch_gemv_q4_0(float * out, const float * x, const void * w,
                      uint64_t n_in, uint64_t n_out, hipStream_t stream);
void launch_gemv_q5_0(float * out, const float * x, const void * w,
                      uint64_t n_in, uint64_t n_out, hipStream_t stream);
void launch_gemv_q8_0(float * out, const float * x, const void * w,
                      uint64_t n_in, uint64_t n_out, hipStream_t stream);
void launch_gemv_q4_k(float * out, const float * x, const void * w,
                      uint64_t n_in, uint64_t n_out, hipStream_t stream);
void launch_gemv_q5_k(float * out, const float * x, const void * w,
                      uint64_t n_in, uint64_t n_out, hipStream_t stream);
void launch_gemv_q6_k(float * out, const float * x, const void * w,
                      uint64_t n_in, uint64_t n_out, hipStream_t stream);

void launch_gemv_batch_f32(float * out, const float * x, const float * w,
                           uint64_t n_in, uint64_t n_out, uint64_t batch,
                           hipStream_t stream);
void launch_gemv_batch_f16(float * out, const float * x, const void * w,
                           uint64_t n_in, uint64_t n_out, uint64_t batch,
                           hipStream_t stream);
void launch_gemv_batch_q4_0(float * out, const float * x, const void * w,
                            uint64_t n_in, uint64_t n_out, uint64_t batch,
                            hipStream_t stream);
void launch_gemv_batch_q5_0(float * out, const float * x, const void * w,
                            uint64_t n_in, uint64_t n_out, uint64_t batch,
                            hipStream_t stream);
void launch_gemv_batch_q8_0(float * out, const float * x, const void * w,
                            uint64_t n_in, uint64_t n_out, uint64_t batch,
                            hipStream_t stream);
void launch_gemv_batch_q4_k(float * out, const float * x, const void * w,
                            uint64_t n_in, uint64_t n_out, uint64_t batch,
                            hipStream_t stream);
void launch_gemv_batch_q5_k(float * out, const float * x, const void * w,
                            uint64_t n_in, uint64_t n_out, uint64_t batch,
                            hipStream_t stream);
void launch_gemv_batch_q6_k(float * out, const float * x, const void * w,
                            uint64_t n_in, uint64_t n_out, uint64_t batch,
                            hipStream_t stream);

void launch_gemm_f32(float * out, const float * x, const float * w,
                     uint64_t n_in, uint64_t n_out, uint64_t batch,
                     uint32_t schedule, hipStream_t stream);
void launch_gemm_f16(float * out, const float * x, const void * w,
                     uint64_t n_in, uint64_t n_out, uint64_t batch,
                     hipStream_t stream);
void launch_gemm_bf16(float * out, const float * x, const void * w,
                      uint64_t n_in, uint64_t n_out, uint64_t batch,
                      hipStream_t stream);

/* Prefill GEMM family. launch_gemm_wmma_f32out accepts every supported weight
 * dtype and FP32 activations. launch_gemm_blas_f16 is the rocBLAS route: FP16
 * weights, FP16 activations, FP32 compute, and an FP16 output scratch that this
 * call casts to the FP32 result. rocBLAS therefore accumulates in FP32 and
 * rounds only the result. It returns 0 on success or a rocBLAS status. */
void launch_gemm_wmma_f32out(float * out, const float * x, const void * w,
                             uint64_t n_in, uint64_t n_out, uint64_t batch,
                             uint32_t dtype, hipStream_t stream);

/* Wide F16 WMMA prefill GEMM over a 128-token row tile. Accepts Q8_0, BF16,
 * F16, Q4_K, Q5_K, Q6_K, and IQ4_XS weights and writes FP32. channel_tile selects 128 or 256 output
 * channels per CTA (0 picks 256 when n_out is 256-aligned); threads selects the
 * 256- or 512-thread wave layout (0 picks the measured 512-thread form). With
 * flags & YUUKA_OP_FLAG_F16_ACT the activation operand is an F16 copy of
 * batch * n_in halves; otherwise it is FP32 and the route keeps the measured
 * 128-channel reference kernel. legacy selects the pre-P5.1 one-stage loop and
 * weight-fastest launch order instead of the register-prefetched kernel with
 * the adaptive wide-output raster order; both are bit-identical. It returns
 * false when the dtype or shape is outside the tile; the caller must not launch
 * then. */
bool launch_gemm_f16_wide(float * out, const void * x, const void * w,
                          uint64_t n_in, uint64_t n_out, uint64_t batch,
                          uint32_t dtype, uint32_t flags, uint32_t channel_tile,
                          uint32_t threads, bool legacy, bool disable_large_raster,
                          hipStream_t stream);

/* Fused attention projection epilogues on the wide F16 dense tile. With
 * norm_rope the epilogue applies per-head RMSNorm and RoPE to the active head
 * segments of the 256-column output tile; with kv_store it writes the finished
 * rows directly into the paged KV pool through block_table (norm_rope plus
 * kv_store is the key projection, kv_store alone the value projection). legacy
 * selects the pre-P5.1 dense kernel form for A/B measurement. It returns false
 * for shapes or modes outside the production tile. */
bool launch_gemm_f16_attn(
    void * out, const void * x, const void * w, const float * norm_weight,
    const int32_t * block_table, uint64_t n_in, uint64_t n_out, uint64_t batch,
    uint32_t dtype, bool norm_rope, bool kv_store, int head_dim, int head_stride,
    int rot_dim, float eps, float rope_base, int block_size, uint64_t capacity,
    uint32_t pool_dtype, uint32_t displacement, uint32_t position, bool legacy,
    hipStream_t stream);

/* Fused gated delta-net input projection. The wide F16 GEMM's epilogue applies
 * the four-tap depthwise convolution to every row except the first three of
 * each 32-token tile and the chunk's last three: conv_out receives the
 * convolved rows and raw_out the raw rows the boundary pass and the carry
 * state consume. conv_w holds n_out*4 FP32 taps in [channel][tap] order. The
 * convolution uses the standalone kernel's arithmetic, so the outputs are bit
 * identical. legacy selects the pre-P5.1 dense kernel form for A/B
 * measurement. Needs 128-token-aligned shapes (batch >= 128, K%64 == 0,
 * N%256 == 0) and returns false otherwise. */
bool launch_gemm_f16_ssm_conv(float * conv_out, float * raw_out, const void * x,
                              const void * w, const float * conv_w, uint64_t n_in,
                              uint64_t n_out, uint64_t batch, uint32_t dtype,
                              bool legacy, hipStream_t stream);

/* Fused gate/up WMMA GEMM. Both weights have the same shape and dtype and the
 * kernel computes out = silu(W_gate * x) * (W_up * x) without writing the two
 * GEMM intermediates. */
void launch_gemm_wmma_swiglu_f32out(float * out, const float * x,
                                    const void * w_gate, const void * w_up,
                                    uint64_t n_in, uint64_t n_out, uint64_t batch,
                                    uint32_t dtype, hipStream_t stream);
void launch_gemm_wmma_swiglu_f16out(void * out, const float * x,
                                    const void * w_gate, const void * w_up,
                                    uint64_t n_in, uint64_t n_out, uint64_t batch,
                                    uint32_t dtype, hipStream_t stream);
int launch_gemm_blas_f16(void * handle, float * out, void * out16,
                         const void * x16, const void * w, uint64_t n_in,
                         uint64_t n_out, uint64_t batch, hipStream_t stream);
void launch_cast_f32_to_f16(void * dst, const float * src, uint64_t n,
                            hipStream_t stream);
void launch_cast_f16_to_f32(void * dst, const void * src, uint64_t n,
                            hipStream_t stream);
int create_gemm_blas_handle(hipStream_t stream, void ** out);
int destroy_gemm_blas_handle(void * handle);
int launch_gemm_blas_bf16(void * handle, float * out, void * scratch, const void * x,
                          const void * w, uint64_t n_in, uint64_t n_out, uint64_t batch,
                          hipStream_t stream);
bool launch_gemm_bf16_wmma_direct(float * out, void * scratch, uint64_t scratch_bytes,
                                 const void * x, const void * w, uint64_t n_in,
                                 uint64_t n_out, uint64_t batch, hipStream_t stream);
/* tilem and splits override the direct path's row tile and K split count; 0 keeps
 * the shape-based default. */
bool launch_gemm_bf16_wmma_direct_tilem(float * out, void * scratch, uint64_t scratch_bytes,
                                       const void * x, const void * w, uint64_t n_in,
                                       uint64_t n_out, uint64_t batch, uint64_t tile_m,
                                       uint64_t splits, hipStream_t stream);
bool has_packed_hc_down_bf16();
bool launch_hc_down_bf16_packed(float * out, void * scratch, uint64_t scratch_bytes,
                               const void * x, const void * packed, uint64_t n_in,
                               uint64_t n_out, uint64_t rows, hipStream_t stream,
                               bool packed_input = false);
void launch_cast_f32_to_bf16(void * dst, const float * src, uint64_t n, hipStream_t stream);
void launch_cast_bf16_to_f32(float * dst, const void * src, uint64_t n, hipStream_t stream);

/* Int8 MMQ prefill family.
 *
 * launch_quantize_q8_1 converts FP32 activations into Q8_1: qs holds batch*n
 * int8 values in [batch][n] row-major order, ds holds batch*(n/32) float2
 * entries where x is the 32-value block scale and y is the scale times the
 * integer block sum. n must be a multiple of 128.
 *
 * launch_gemm_mmq_f32out computes out[batch, n_out] = W[n_out, n_in] * x with
 * the Q8_1 activations above, int8-decoded Q4_K/Q5_K/Q6_K/Q8_0 weights, exact
 * int32 WMMA accumulation, and FP32 scale application. n_in must be a multiple
 * of 256 for the K-quant row layouts and of 128 for Q8_0. Q8_0 has no generic
 * tile; the Go planner resolves the measured direct-shape policy and passes
 * explicit direct/tile_j/swizzle parameters through the plan op. */
void launch_quantize_q8_1(void * qs, void * ds, const float * x, uint64_t n,
                          uint64_t batch, hipStream_t stream);
void launch_silu_mul_quantize_q8_1(void * qs, void * ds, const float * gate,
                                  const float * up, uint64_t n, uint64_t batch,
                                  hipStream_t stream);
void launch_gemm_swiglu_q8_tiled(void * out_tiled, const void * qs, const void * ds,
                                 const void * gate_w, const void * up_w,
                                 uint64_t n_in, uint64_t n_out, uint64_t batch,
                                 hipStream_t stream);
void launch_gemm_mmq_f32out(float * out, const void * qs, const void * ds,
                            const void * w, uint64_t n_in, uint64_t n_out,
                            uint64_t batch, uint32_t dtype, bool direct, int tile_j,
                            bool tiled_act, bool swizzle, hipStream_t stream);
void launch_quantize_q8_1_tiled(void * out_tiled, const float * x, uint64_t n,
                                uint64_t batch, hipStream_t stream);
void launch_silu_mul_quantize_q8_1_tiled(void * out_tiled, const float * gate,
                                         const float * up, uint64_t n, uint64_t batch,
                                         hipStream_t stream);
/* launch_w8a8_q8_f32out runs the W8A8 blocked Q8_0 GEMM over tiled Q8
 * activations and writes FP32 rows bit-identical to the direct Q8_0 tile.
 * launch_w8a8_q8_silu_f16 writes the round-to-nearest F16 image of
 * silu(v*scale) into out and requires at least 96 rows. Both need n_in and
 * n_out multiples of 128 and at least 64 rows (96 for the F16 form). */
void launch_w8a8_q8_f32out(float * out, const void * x_tiled, const void * w,
                           uint64_t n_in, uint64_t n_out, uint64_t batch,
                           hipStream_t stream);
void launch_w8a8_q8_silu_f16(void * out, const void * x_tiled, const void * w,
                             uint64_t n_in, uint64_t n_out, uint64_t batch,
                             float scale, hipStream_t stream);

/* Streaming LM head for the prefill graph.
 *
 * out[rows, n_out] = W[n_out, n_in] * x[rows, n_in], with x and out row major
 * and rows in [1, 16]. Each packed weight row is read exactly once and dotted
 * against every activation row, so the operator runs at the streaming weight
 * bandwidth instead of one GEMV per row. Every dtype in yuuka_dtype is
 * supported. n_in must be a multiple of 256 and rows must be at most 16; an
 * out-of-range shape or an unknown dtype launches nothing. */
// launch_lm_head_residual_f32out is the streaming single-row-block matvec with
// the residual epilogue: out = W x + res, where res may alias out.
// Passing a null res gives the plain form.
void launch_lm_head_residual_f32out(float * out, const float * x, const void * w,
                                    const float * res, uint64_t n_in, uint64_t n_out,
                                    uint64_t rows, uint32_t dtype, hipStream_t stream);
// launch_lm_head_pair_f32out runs two single-row matvecs over one activation row
// in one launch. Both matrices share the packed dtype but may differ in width. A
// runtime dtype dispatch inside the span loop costs 60% of the achieved bandwidth
// on gfx1151, so the pair is templated and the caller must not mix dtypes. With
// swiglu
// the two dots are combined as silu(a) * b into out0 and out1 is unused;
// otherwise both rows are written. It is the decode counterpart of GEMM_SWIGLU
// and the narrow-projection merge of the decode plan.
void launch_lm_head_pair_f32out(float * out0, float * out1, const float * x,
                                const void * w0, const void * w1, uint64_t n_in,
                                uint64_t n_out0, uint64_t n_out1, uint32_t dtype,
                                int swiglu, hipStream_t stream);
// launch_lm_head_pair_rows_f32out runs the multi-row pair over rows in 2..16
// activation rows, sharing activation loads across both matrices and keeping
// the per-matrix accumulation order of the separate single-matrix path. Rows
// 2..5 use the packed-span pair; rows 6..16 use the multi-row streaming tile
// arithmetic so they stay bitwise equal to separate AddLMHeadAt submissions.
void launch_lm_head_pair_rows_f32out(float * out0, float * out1, const float * x,
                                     const void * w0, const void * w1, uint64_t n_in,
                                     uint64_t n_out0, uint64_t n_out1, uint64_t rows,
                                     uint32_t dtype, int swiglu, hipStream_t stream);
// launch_prefill_narrow_pair runs the paired narrow beta/alpha projection in
// one launch over a shared activation tile. Route 0 is the 16-channel-per-matrix
// kernel; route 1 computes 32 channels of both matrices per wave with panel-local
// accumulators and generic spans packed directly into the WMMA operand layout.
// Both routes keep the K16 accumulation order and are bit-identical.
void launch_prefill_narrow_pair(float * out0, float * out1, const float * x,
                                const void * w0, const void * w1, uint64_t n_in,
                                uint64_t n_out, uint64_t rows, uint32_t dtype,
                                uint32_t route, hipStream_t stream);
void launch_lm_head_f32out(float * out, const float * x, const void * w,
                           uint64_t n_in, uint64_t n_out, uint64_t rows,
                           uint32_t dtype, hipStream_t stream);

/* Weight-staged multi-row streaming GEMV.
 *
 * out[rows, n_out] = W[n_out, n_in] * x[rows, n_in] with rows in [1, 512] and
 * the same dtypes, K alignment, and arithmetic as launch_lm_head_f32out: each
 * 16-row group reproduces the bytes of one 16-row streaming submission, but
 * every K step of a wave's four channels is decoded once for the whole chunk.
 * An out-of-range shape or an unknown dtype launches nothing. */
void launch_lm_head_ws_f32out(float * out, const float * x, const void * w,
                              uint64_t n_in, uint64_t n_out, uint64_t rows,
                              uint32_t dtype, hipStream_t stream);

/* Int8 decode matvec.
 *
 * out[n_out] = W[n_out, n_in] * x, with x quantized to Q8_1 by
 * launch_quantize_q8_1 (qs holds n_in int8 digits, ds its float2 block scales,
 * which this kernel does not need because it sums the digits per sub-block
 * itself). Q4_K, Q5_K, Q6_K, and Q8_0 weights are decoded straight to int8 and
 * dotted with one v_dot4 per four weights. One row only; n_in must be a multiple
 * of 256. An unknown dtype or a width outside that rule launches nothing, which
 * leaves the caller on the FP32 streaming or per-row route. */
void launch_gemv_i8_f32out(float * out, const void * qs, const void * ds,
                           const void * w, uint64_t n_in, uint64_t n_out,
                           uint32_t dtype, hipStream_t stream);

/* Fused int8 decode matvec: the same product as launch_gemv_i8_f32out, but the
 * activation row is quantized inside the block from the FP32 row instead of
 * reading a separately quantized copy. Q4_K, Q5_K, Q6_K, and Q8_0 weights, one
 * row, n_in a multiple of 256. */
void launch_gemv_i8_fused_f32out(float * out, const float * x, const void * w,
                                 uint64_t n_in, uint64_t n_out, uint32_t dtype,
                                 hipStream_t stream);

/* Dequantizes a packed quantized weight matrix into FP16.
 *
 * dst holds n_in*n_out FP16 elements. src holds the packed [n_out, n_in] matrix
 * with the dtype's row stride. The supported dtypes are Q4_K, Q5_K, Q6_K,
 * IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS, IQ1_M, and Q2_0; an
 * unsupported dtype writes nothing. */
void launch_dequant_f16(void * dst, const void * w, uint64_t n_in, uint64_t n_out,
                        uint32_t dtype, hipStream_t stream);

void launch_rmsnorm_f32(float * dst, const float * src, const float * weight,
                        int64_t n, float eps, hipStream_t stream);
void launch_rmsnorm_heads_f32(float * dst, const float * src, const float * weight,
                              int heads, int64_t n, int64_t stride, float eps,
                              hipStream_t stream);
void launch_l2norm_heads_f32(float * dst, const float * src, int heads, int64_t n,
                             int64_t stride, float eps, float extra_scale,
                             hipStream_t stream);
void launch_ple_dequant(float * dst, const void * src, uint64_t cols, uint64_t rows,
                         uint64_t row_bytes, uint32_t dtype, hipStream_t stream);
void launch_ple_gate_mul(float * dst, const float * keys, const float * queries,
                          const float * values, uint64_t hidden, uint64_t streams,
                          uint64_t rows, hipStream_t stream);
hipError_t launch_ple_conv_add(float * residual, const float * gated, const float * input,
                               float * history, const void * weights, uint64_t width,
                               uint64_t rows, uint64_t kernel, uint64_t dilation,
                               uint32_t dtype, hipStream_t stream);

struct QSAWindow {
    int rows;
    int ratio;
    int block_size;
    int capacity;
    uint32_t dtype;
    uint32_t position;
    uint32_t displacement;
    const int32_t * dynamic;
};

hipError_t launch_qsa_indexer_write(const float * raw, const float * weight, float * tail,
                                     void * pool, const int32_t * table, int dim, int rot,
                                     float eps, float rope_base, QSAWindow window,
                                     hipStream_t stream);
hipError_t launch_qsa_select(const float * queries, const void * pool, const int32_t * table,
                              int32_t * selected, float * scratch, int heads, int dim,
                              int budget, int strip_rows, QSAWindow window, hipStream_t stream);
/* allow_sparse selects the measured sparse WMMA prefill tile for the head
 * groups it serves. That tile is the numerically drifting route, so the bitwise
 * reference configuration leaves it off and keeps the scalar kernel.
 * prefer_packed selects the four-query packed tile for the 8:1 group where it
 * is supported; false keeps the single-row tile for A/B. */
hipError_t launch_qsa_attention(const float * q, const void * keys, const void * values,
                                float * out, const int32_t * table, const int32_t * selected,
                                float * scratch, int heads, int kv_heads, int dim, int budget,
                                float scale, QSAWindow window, hipStream_t stream,
                                bool allow_sparse = false, bool prefer_packed = true,
                                bool legacy = false, bool dense_split = true);

void launch_hc_replicate(float * dst, const float * src, uint64_t hidden,
                          uint64_t streams, uint64_t rows, hipStream_t stream);
hipError_t launch_hc_concat(float * out, const float * en, const float * hn,
                            uint64_t hidden, uint64_t streams, uint64_t rows, hipStream_t stream);
hipError_t launch_hc_norm_packed_input(float * residual, const float * sub_out, const float * inject,
    const float * weight, float * dst, uint16_t * bf16, const uint16_t * inject_w,
    float * inject_out, float * scales, uint64_t hidden, uint64_t streams, uint64_t rows,
    float eps, hipStream_t stream, bool inject_q8 = false);
hipError_t launch_hc_norm(float * dst, const float * src, const float * weight,
                          uint64_t hidden, uint64_t streams, uint64_t rows, float eps,
                          hipStream_t stream, uint16_t * bf16 = nullptr,
                          const uint16_t * inject_w = nullptr, float * inject_out = nullptr,
                          float * scales = nullptr, bool inject_q8 = false);
hipError_t launch_hc_write_norm(float * residual, const float * sub_out, const float * inject,
    const float * weight, float * dst, uint16_t * bf16, uint64_t hidden, uint64_t streams,
    uint64_t rows, float eps, hipStream_t stream,
    const uint16_t * inject_w = nullptr, float * inject_out = nullptr,
    float * scales = nullptr, bool inject_q8 = false);
/* launch_hc_norm_quant_q8 fuses the int8 down projection's activation
 * preparation. For each row it computes one RMS scale per stream, writes the
 * Q8_1 digits and block scales of the normalized row for the int8 GEMM, records
 * the scales for the reconstructed up/mix, and folds the four injection dots
 * over the same normalized values. dtype selects Q8_0 or the K-quant inject
 * weight layout. It matches the split norm + quantize + inject arithmetic. */
hipError_t launch_hc_norm_quant_q8(float * inject_out, float * scales, void * qs, void * ds,
    const float * residual, const float * norm_w, const void * inject_w,
    uint64_t hidden, uint64_t streams, uint64_t rows, float eps, uint32_t dtype,
    bool tiled_out, hipStream_t stream);
/* launch_hc_write_norm_quant_q8 fuses the hyper-connection residual update
 * (HC_WRITE_COMBINE) with the next mixer's norm, Q8_1 quantization, and
 * injection dots (HC_NORM_QUANT_Q8). residual is the [rows,streams,hidden]
 * FP32 residual updated in place, sub_out is the [rows,hidden] sublayer output,
 * inject is the [rows,streams] gate of the sublayer being added, norm_w is the
 * next [streams,hidden] norm weight, and inject_w is the next
 * [streams,streams*hidden] injection weight in dtype (Q8_0, Q4_K, Q5_K, or
 * Q6_K). It writes inject_out [rows,streams], scales [rows,streams], Q8_1
 * digits qs [rows,streams*hidden], and block scales ds
 * [rows,streams*hidden/32]. stage_row keeps the updated residual row in LDS
 * for the norm pass; without it the norm re-reads the row. Every output is
 * bit-identical to the two split kernels. Requires streams == 4, hidden
 * divisible by 4, streams*hidden divisible by 128 (and by 256 for K-quant
 * injection), and streams*hidden*4 <= 56 KiB when staging. */
hipError_t launch_hc_write_norm_quant_q8(
    float * residual, const float * sub_out, const float * inject, const float * norm_w,
    const void * inject_w, float * inject_out, float * scales, void * qs, void * ds,
    uint64_t hidden, uint64_t streams, uint64_t rows, float eps, uint32_t dtype,
    bool stage_row, bool tiled_out, hipStream_t stream);
/* launch_moe_reduce_hc_combine_q8 fuses the routed-expert reduce, the gated
 * shared expert, the hyper-connection residual update, and the next mixer's
 * norm, Q8_1 quantization, and Q8_0/K-quant injection dots into one pass over
 * the expert rows. expert_out is [rows*used, hidden] in FP32, or F16 when
 * expert_f16 is set; weights is [rows, used]; shared_out and shared_norm are
 * [rows, hidden]; shared_gate is [hidden] in FP32 or BF16 (shared_gate_dtype);
 * inject is the [rows, streams] gate of the sublayer whose output is being
 * added; norm_w is [streams, hidden] and inject_w the [streams,
 * streams*hidden] injection weights of the next mixer in inject_dtype (Q8_0,
 * Q4_K, Q5_K, or Q6_K). It writes the updated residual in place plus the next
 * mixer's inject_out [rows, streams], scales [rows, streams], Q8_1 digits qs
 * [rows, streams*hidden], and block scales ds [rows, streams*hidden/32]. It
 * requires streams == 4 and hidden divisible by 4 with streams*hidden divisible
 * by 128 (and by 256 for K-quant injection). stage_row keeps the updated
 * residual row in LDS for the norm pass, which needs a row that fits the LDS
 * budget; without it the norm pass re-reads the row the same workgroup just
 * wrote. */
hipError_t launch_moe_reduce_hc_combine_q8(
    float * residual, const void * expert_out, const float * weights,
    const float * shared_out, const void * shared_gate, const float * shared_norm,
    const float * inject, const float * norm_w, const void * inject_w,
    float * inject_out, float * scales, void * qs, void * ds,
    uint64_t hidden, uint64_t streams, uint64_t rows, uint64_t used, float eps,
    hipStream_t stream, bool expert_f16, uint32_t shared_gate_dtype,
    uint32_t inject_dtype, bool stage_row = true, bool tiled_out = false);
hipError_t launch_hc_up_read_mix(float * out, const uint16_t * x, const uint16_t * w,
    const void * normed, float * scratch, uint64_t rank, uint64_t hidden,
    uint64_t streams, uint64_t rows, hipStream_t stream, bool norm_bf16 = false,
    const float * residual = nullptr, const float * scales = nullptr,
    const float * norm_w = nullptr);
/* launch_hc_up_read_mix_q8 runs the Q8_0/Q6_K/Q4_K/Q5_K up projection and the
 * read-mix in one kernel for the prefill route. It takes a reconstructed norm:
 * the kernel rebuilds each stream lane from residual * scales[row*streams+stream] *
 * norm_w[stream*hidden+column], so no FP32 normalized matrix is materialized.
 * The weight layout is [streams*hidden, rank] with stream-major rows. It needs
 * streams == 4, rank divisible by 64, hidden divisible by 32, and at least 128
 * rows. legacy selects the pre-P5.2 lane-shuffle epilogue instead of the
 * production staged vectorized epilogue for A/B measurement; both keep the
 * same tile and are bit-identical. scale_silu applies
 * hc_scaled_silu(value, input_scale) to raw FP32 rows in the input stage
 * before the F16 conversion. The staged route needs 16-byte-aligned scales
 * rows and falls back to the legacy epilogue for a misaligned pointer.
 * Unsupported shapes return hipErrorNotSupported or hipErrorInvalidValue so
 * the caller keeps the split projection and read-mix. */
hipError_t launch_hc_up_read_mix_q8(float * out, const float * x, const void * w,
    const float * residual, const float * scales, const float * norm_w,
    uint64_t rank, uint64_t hidden, uint64_t streams, uint64_t rows,
    uint32_t dtype, hipStream_t stream, bool input_f16 = false,
    bool legacy = false, bool scale_silu = false, float input_scale = 0.0f);
void launch_hc_scale_silu(float * x, uint64_t elements, float scale, hipStream_t stream);
void launch_hc_read_mix(float * out, const float * normed, const float * gate,
                         uint64_t hidden, uint64_t streams, uint64_t rows, hipStream_t stream);
void launch_hc_write_combine(float * residual, const float * sub_out, const float * inject,
                              uint64_t hidden, uint64_t streams, uint64_t rows, hipStream_t stream);

void launch_gated_rmsnorm_heads_f32(float * dst, const float * src, const float * weight,
                                    const float * gate, int heads, int64_t n,
                                    int64_t stride, float eps, uint32_t mode, hipStream_t stream);
void launch_silu_mul_f32(float * out, const float * gate, const float * up,
                         int64_t n, hipStream_t stream);
void launch_silu_mul_f16(void * out, const float * gate, const float * up,
                         int64_t n, hipStream_t stream);
void launch_add_f32_buffers(float * x, const float * delta, int64_t n, hipStream_t stream);
void launch_copy_f32(float * dst, const float * src, int64_t n, hipStream_t stream);
void launch_scale_f32(float * x, int64_t n, float scale, hipStream_t stream);

// launch_argmax_f32 selects the lowest-index maximum of each of rows logit rows
// of vocab values. It writes one int32 token per row and, when values is not
// null, the maximum value. The reduction keeps the serial "replace only on a
// strictly greater value" rule, so a tie keeps the lowest index and a NaN never
// replaces a finite best.
void launch_argmax_f32(const float * logits, int32_t * tokens, float * values,
                       int rows, int vocab, hipStream_t stream);
// launch_dynamic_advance_f32 adds delta to the position slot dynamic[1] on the
// device. The token slot dynamic[0] is unchanged. It is used inside captured
// graphs to advance a fixed-shape draft chain without a host round trip.
hipError_t launch_dynamic_advance_f32(int32_t * dynamic, uint32_t delta,
                                      hipStream_t stream);
// launch_dynamic_set writes token and position into dynamic[0..1] on stream
// from by-value kernel arguments, so back-to-back calls never share host
// staging memory and stream order alone orders updates with later replays.
hipError_t launch_dynamic_set(int32_t * dynamic, int32_t token,
                              uint32_t position, hipStream_t stream);
void launch_rope_f32(float * data, int heads, int stride, int head_dim, int rot_dim,
                     int pos, float base, hipStream_t stream);
void launch_rope_dynamic_f32(float * data, int heads, int stride, int head_dim,
                             int rot_dim, const int32_t * dynamic, float base,
                             hipStream_t stream);
void launch_attention_f32(float * out, const float * q, const float * k_cache,
                          const float * v_cache, float * scores,
                          int kv_heads, int heads, int head_dim, int kv_dim,
                          int position, int capacity, float scale, hipStream_t stream);
/* launch_attention_paged_f32 runs single-token paged attention. The tiled path
 * (one block per KV head and key tile, split-key online softmax) writes its
 * partials into scores, which must hold
 * heads * ceil(score_stride / tile) * (head_dim + 2) floats for the tile the
 * launcher chooses; the serial fallback needs heads * score_stride floats. */
void launch_attention_paged_f32(float * out, const float * q, const void * k_pool,
                                const void * v_pool, float * scores,
                                const int32_t * block_table, int block_size,
                                int kv_heads, int heads, int head_dim, int kv_dim,
                                int position, int score_stride, float scale,
                                uint32_t dtype, int dense, hipStream_t stream);
void launch_attention_paged_dynamic_f32(float * out, const float * q,
                                        const void * k_pool, const void * v_pool,
                                        float * scores, const int32_t * block_table,
                                        const int32_t * dynamic, int block_size,
                                        int kv_heads, int heads, int head_dim,
                                        int kv_dim, int score_stride, float scale,
                                        uint32_t dtype, int dense, hipStream_t stream);
void launch_conv1d_f32(float * state, const float * weights, const float * qkv,
                       float * out, int channels, int kernel, hipStream_t stream);
void launch_gdn_f32(float * state, const float * q, const float * k, const float * v,
                    const float * alpha, const float * beta, const float * dt,
                    const float * a, float * out, int groups, int heads,
                    int state_size, hipStream_t stream);
// launch_recurrent_token_f32 runs one token of a gated delta-net layer with the
// head's state held in registers: decay, both S^T products, and the rank-1
// update are one pass, and the gated RMSNorm of the head is folded in, so out
// receives the normalized head row rather than the raw delta-net result. The
// state_width is fixed at 128 (kernels/hip/ssm/deltanet.hip).
void launch_recurrent_token_f32(float * state, const float * q, const float * k,
                                const float * v, const float * alpha, const float * beta,
                                const float * dt, const float * a, float * out,
                                const float * norm_weight, const float * gate,
                                int groups, int heads, float eps, uint32_t mode,
                                hipStream_t stream);
// launch_conv_l2norm_f32 applies the short convolution to every channel and then
// the L2 norm to the first qk_channels channels, q_channels of which use
// q_scale and the rest unity. channels and qk_channels must be multiples of 256
// and the norm group width is fixed at 128.
void launch_conv_l2norm_f32(float * conv_state, const float * weights, const float * qkv,
                            float * out, int channels, int kernel, int qk_channels,
                            int q_channels, float eps, float q_scale, hipStream_t stream);
void launch_embedding_f32(float * out, const void * weights, int32_t token,
                          uint64_t row_bytes, int64_t cols, uint32_t dtype,
                          hipStream_t stream);
void launch_embedding_dynamic_f32(float * out, const void * weights,
                                  const int32_t * dynamic, uint64_t row_bytes,
                                  int64_t cols, uint32_t dtype, hipStream_t stream);

/* Remapped decode matvec: one wave per output row, sixteen K values per lane,
 * no shared-memory staging and no barrier inside K. gemv_row_available reports
 * whether the shape is covered (a 512-value K step and a supported dtype);
 * the launchers are only valid when it returns true and rows is one. */
bool gemv_row_available(uint32_t dtype, uint64_t n_in);
// gemv_row_multi_available reports whether the packed-span multi-row form
// (rows 2..5) serves a dtype and width. It shares the dtype set above and
// accepts any width that is a whole number of 16-value lane spans, so a small
// verify batch keeps the packed-span mapping on 256-value projections.
bool gemv_row_multi_available(uint32_t dtype, uint64_t n_in);
void launch_gemv_row_f32out(float * out, const float * x, const void * w,
                            const float * res, uint64_t n_in, uint64_t n_out,
                            uint32_t dtype, hipStream_t stream);
void launch_gemv_row_pair_f32out(float * out0, float * out1, const float * x,
                                 const void * w0, const void * w1, uint64_t n_in,
                                 uint64_t n_out0, uint64_t n_out1, uint32_t dtype,
                                 int swiglu, hipStream_t stream);
/* The same remapped mapping over a Q8_1 activation row: qs holds one int8 digit
 * per activation value and ds one float2 block scale per 32 values. Only the
 * dtypes whose per-value form is an integer plus an affine block scale are
 * covered. */
void launch_gemv_row_i8_f32out(float * out, const void * qs, const void * ds,
                               const void * w, uint64_t n_in, uint64_t n_out,
                               uint32_t dtype, hipStream_t stream);

/* Chunked prefill operators. Every row-pointer argument is a contiguous
 * [rows, width] buffer in row-major order. position is the token position of
 * row zero. */
void launch_rmsnorm_batch_f32(float * dst, const float * src, const float * weight,
                              int rows, int cols, int src_stride, int dst_stride,
                              float eps, hipStream_t stream);
void launch_rmsnorm_heads_batch_f32(float * dst, const float * src,
                                    const float * weight, int rows, int heads,
                                    int size, int stride, float eps,
                                    hipStream_t stream);
void launch_rope_batch_f32(float * data, int rows, int heads, int stride,
                           int head_dim, int rot_dim, int pos, float base,
                           int row_stride, hipStream_t stream);
void launch_kv_write_batch_f32(float * k_cache, float * v_cache, const float * k,
                               const float * v, int rows, int kv_dim, int position,
                               hipStream_t stream);
void launch_kv_write_paged_f32(void * k_pool, void * v_pool, const float * k,
                               const float * v, int rows, int kv_dim,
                               const int32_t * block_table, int block_size,
                               int position, uint32_t dtype, hipStream_t stream);
void launch_kv_write_paged_dynamic_f32(void * k_pool, void * v_pool,
                                       const float * k, const float * v,
                                       int rows, int kv_dim,
                                       const int32_t * block_table,
                                       const int32_t * dynamic, int block_size,
                                       uint32_t dtype, hipStream_t stream);
void launch_embedding_batch_f32(float * out, const void * weights,
                                const int32_t * tokens, int rows, uint64_t row_bytes,
                                int64_t cols, uint32_t dtype, hipStream_t stream);
void launch_attention_prefill_f32(float * out, const float * q,
                                  const float * k_cache, const float * v_cache,
                                  int kv_heads, int heads, int head_dim, int kv_dim,
                                  int rows, int position, int capacity, float scale,
                                  hipStream_t stream);
// attention_wmma_shared_bytes reports the dynamic shared memory the FP16 MMA
// prefill attention kernel needs for a head width.
size_t attention_wmma_shared_bytes(int head_dim);

// attention_wmma_preferred reports whether the FP16 MMA prefill attention kernel
// beats the tiled kernel at a chunk length and context position.
bool attention_wmma_preferred(int rows, int position, uint32_t dtype);

// attention_wmma_supported reports whether the FP16 MMA prefill attention kernel
// covers a shape and KV format. QSA opts into 256-wide 12:1 GQA.
bool attention_wmma_supported(int heads, int kv_heads, int head_dim,
                              int block_size, uint32_t dtype, bool allow_ratio12 = false);

hipError_t launch_attention_prefill_paged_wmma_f32(
    float * out, const float * q, const void * k_pool, const void * v_pool,
    const int32_t * block_table, int block_size, int kv_heads, int heads,
    int head_dim, int kv_dim, int rows, int position, float scale,
    uint32_t dtype, int dense, hipStream_t stream, bool allow_ratio12 = false);

hipError_t launch_attention_prefill_paged_f32(float * out, const float * q,
                                        const void * k_pool, const void * v_pool,
                                        const int32_t * block_table, int block_size,
                                        int kv_heads, int heads, int head_dim,
                                        int kv_dim, int rows, int position,
                                        float scale, uint32_t dtype, int dense,
                                        bool prefer_wmma, float * partial, int forced_splits,
                                        hipStream_t stream);

hipError_t launch_attention_prefill_paged_split(float * out, const float * q,
        const void * k_pool, const void * v_pool, const int32_t * block_table,
        int block_size, int kv_heads, int heads, int kv_dim, int rows,
        int position, float scale, float * partial, int splits, uint32_t dtype,
        hipStream_t stream);
// Experimental GEMM-based attention with gathered FP16 KV, batched QK/PV
// matrix multiplication, causal softmax, and gated final FP32 output.
int launch_attention_prefill_paged_blas_f16(
    void * handle, float * out, const float * q, const void * k_pool,
    const void * v_pool, const int32_t * table, int block_size, int kvheads,
    int heads, int head_dim, int rows, int position, float scale,
    void * workspace, hipStream_t stream);

/* MoE routing and grouped expert kernels. ids/weights are [rows, used], counts
 * and assignment buckets are [experts], and each bucket holds up to rows*used
 * assignments. f16_tiles selects 16-row-padded buckets and receives the F16
 * work-tile descriptors; flags may carry YUUKA_OP_FLAG_MOE_LEGACY_SCATTER. */
int launch_moe_route(const float * logits, int rows, int experts, int used,
                     int bucket_capacity, int32_t * ids, float * weights,
                     int32_t * counts, int32_t * assign_rows,
                     int32_t * assign_slots, float * assign_weights,
                     int32_t * offsets, hipStream_t stream, void * tiles = nullptr,
                     void * f16_tiles = nullptr, uint32_t flags = 0);
/* Selected routing: one wave computes the top-k ids and normalized weights of
 * one row without the count memset or the assignment-bin atomics. rows selects
 * the number of rows; one warp owns each row. */
int launch_moe_route_selected(const float * logits, int rows, int experts, int used,
                              int32_t * ids, float * weights,
                              hipStream_t stream);
void launch_moe_gate_up_grouped(const float * norm, const void * gate_exps,
                                const void * up_exps, const int32_t * counts,
                                const int32_t * assign_rows,
                                const int32_t * assign_slots, float * gate_out,
                                float * up_out, int rows, int experts, int used,
                                int hidden, int ffn, uint64_t hidden_row_bytes,
                                uint32_t dtype, const int32_t * offsets, hipStream_t stream);
void launch_moe_down_grouped(const float * act, const void * down_exps,
                             const int32_t * counts, const int32_t * assign_rows,
                             const int32_t * assign_slots, float * out, int rows,
                             int experts, int used, int hidden, int ffn,
                             uint64_t ffn_row_bytes, uint32_t dtype,
                             const int32_t * offsets, hipStream_t stream);
/* Typed grouped expert kernels: the same arguments, mapping, and assignment
 * tile as the grouped kernels above, with the span decode instantiated for the
 * launch dtype. The outputs are bitwise equal to the grouped kernels for the
 * same assignments. */
void launch_moe_gate_up_grouped_ws(const float * norm, const void * gate_exps,
                                   const void * up_exps, const int32_t * counts,
                                   const int32_t * assign_rows,
                                   const int32_t * assign_slots, float * gate_out,
                                   float * up_out, int rows, int experts, int used,
                                   int hidden, int ffn, uint64_t hidden_row_bytes,
                                   uint32_t dtype, const int32_t * offsets,
                                   hipStream_t stream);
void launch_moe_down_grouped_ws(const float * act, const void * down_exps,
                                const int32_t * counts, const int32_t * assign_rows,
                                const int32_t * assign_slots, float * out, int rows,
                                int experts, int used, int hidden, int ffn,
                                uint64_t ffn_row_bytes, uint32_t dtype,
                                const int32_t * offsets, hipStream_t stream);
void launch_moe_reduce_add(float * x, const void * expert_out,
                           const float * weights, int rows, int used, int hidden,
                           bool overwrite, hipStream_t stream,
                           bool expert_bf16 = false,
                           const float * shared_out = nullptr,
                           const void * shared_gate = nullptr,
                           const float * shared_norm = nullptr,
                           uint32_t shared_gate_dtype = 0);

/* Q8_1 expert kernels. The activation tile is quantized to int8 with one FP32
 * scale per 32 values in norm_qs/norm_ds (gate and up) and act_qs/act_ds (down);
 * the packed IQ weight digits are decoded to int8 and dotted with dp4a. Both
 * require the K width and the output width to be multiples of 256 and serve only
 * IQ2_XXS, IQ2_XS, IQ2_S, and IQ3_S. */
void launch_moe_gate_up_grouped_q8(const int8_t * norm_qs,
                                   const float2 * norm_ds, const void * gate_exps,
                                   const void * up_exps, const int32_t * counts,
                                   const int32_t * assign_rows,
                                   const int32_t * assign_slots, float * gate_out,
                                   float * up_out, int rows, int experts, int used,
                                   int hidden, int ffn, uint64_t hidden_row_bytes,
                                   uint32_t dtype, const int32_t * offsets, hipStream_t stream);
void launch_moe_down_grouped_q8(const int8_t * act_qs, const float2 * act_ds,
                                const void * down_exps, const int32_t * counts,
                                const int32_t * assign_rows,
                                const int32_t * assign_slots, float * out, int rows,
                                int experts, int used, int hidden, int ffn,
                                uint64_t ffn_row_bytes, uint32_t dtype,
                                const int32_t * offsets, hipStream_t stream);

/* Int8 WMMA (MMQ) expert kernels. Same Q8_1 activation tile and assignment
 * bucket as the dp4a family, but the expert rows are dotted by 16x16x16 int8
 * WMMA over an assignment tile of tile_j rows (16, 32, 64, or 128), so one
 * decoded weight tile serves the whole assignment tile. They serve the K-quant
 * expert dtypes and require hidden/ffn to be multiples of 128. Both return
 * YUUKA_OK or an error; an unsupported dtype/tile combination is an error, not
 * a silent fallback. */
int launch_moe_gate_up_mmq(const int8_t * norm_qs, const float2 * norm_ds,
                           const void * gate_exps, const void * up_exps,
                           const int32_t * counts, const int32_t * assign_rows,
                           const int32_t * assign_slots, float * gate_out,
                           float * up_out, int rows, int experts, int used,
                           int hidden, int ffn, uint64_t hidden_row_bytes,
                           uint32_t dtype, int tile_j, const int32_t * offsets,
                           hipStream_t stream, const void * tiles = nullptr,
                           uint32_t flags = 0, bool direct_all = false);
int launch_moe_gate_up_swiglu_q8_mmq(
    const int8_t * norm_qs, const float2 * norm_ds, const void * gate_exps,
    const void * up_exps, const int32_t * counts, const int32_t * assign_rows,
    const int32_t * assign_slots, int8_t * act_qs, float2 * act_ds, int rows,
    int experts, int used, int hidden, int ffn, uint64_t hidden_row_bytes,
    uint32_t dtype, int tile_j, const int32_t * offsets, hipStream_t stream,
    const void * tiles = nullptr, uint32_t flags = 0);

int launch_moe_down_mmq(const int8_t * act_qs, const float2 * act_ds,
                        const void * down_exps, const int32_t * counts,
                        const int32_t * assign_rows,
                        const int32_t * assign_slots, void * out, int rows,
                        int experts, int used, int hidden, int ffn,
                        uint64_t ffn_row_bytes, uint32_t dtype, int tile_j,
                        const int32_t * offsets, hipStream_t stream,
                        const void * tiles = nullptr, uint32_t flags = 0);

/* F16 WMMA expert kernels. The gate/up kernel consumes an F16 copy of the
 * layer input and writes the F16 SwiGLU rows in compact assignment order; the
 * down kernel consumes those rows and writes FP32 to the (row, slot) order the
 * existing reduce-add expects. The unpadded route walks one expert's compact
 * bucket in 128-assignment tiles and decodes the packed K-quant or Q8_0 weights
 * to F16 once per K64 stage. With YUUKA_OP_FLAG_MOE_F16_TILES the buckets are
 * 16-row padded and tiles points at the descriptor list from MOE_ROUTE: one
 * CTA runs one (expert, token-tile, channel-tile) work item. They return
 * YUUKA_OK or an explicit error.
 *
 * flags selects the route and the down output dtype:
 *   YUUKA_OP_FLAG_MOE_F16_REFERENCE  run the LDS weight-block reference route
 *                                    (bit-exactness oracle and A/B arm);
 *   YUUKA_OP_FLAG_MOE_F16_TILES      consume 16-row-padded buckets and the
 *                                    work-tile descriptors in tiles;
 *   YUUKA_OP_FLAG_MOE_F16_WIDE       run the 512-thread wide-output tile
 *                                    (128+128 gate/up channels or 256 down
 *                                    channels) with the tiled route;
 *   YUUKA_OP_FLAG_MOE_OUT_F16        write the down rows as F16 instead of
 *                                    FP32. Any other flag bit is rejected. */
int launch_moe_gate_up_f16(const uint16_t * norm, const void * gate_exps,
                           const void * up_exps, const int32_t * counts,
                           const int32_t * assign_rows, uint16_t * out,
                           int rows, int experts, int used, int hidden, int ffn,
                           uint64_t hidden_row_bytes, uint32_t dtype,
                           const int32_t * offsets, const void * tiles,
                           hipStream_t stream, uint32_t flags = 0);
int launch_moe_down_f16(const uint16_t * act, const void * down_exps,
                        const int32_t * counts, const int32_t * assign_rows,
                        const int32_t * assign_slots, void * out, int rows,
                        int experts, int used, int hidden, int ffn,
                        uint64_t ffn_row_bytes, uint32_t dtype,
                        const int32_t * offsets, const void * tiles,
                        hipStream_t stream, uint32_t flags = 0);

/* Selected-expert MoE kernels. The decode path reads the routing ids and
 * launches one grid over the rows*used selected slots, so an expert row is only
 * scheduled for a token that selected it. */
void launch_moe_gate_up_selected(const float * norm, const int32_t * ids,
                                 const void * gate_exps, const void * up_exps,
                                 float * act, int rows, int used, int hidden,
                                 int ffn, uint64_t hidden_row_bytes,
                                 uint32_t dtype, bool force_fp32,
                                 hipStream_t stream);
void launch_moe_down_selected(const float * act, const int32_t * ids,
                              const void * down_exps, float * out, int rows,
                              int used, int hidden, int ffn,
                              uint64_t ffn_row_bytes, uint32_t dtype,
                              bool force_fp32, hipStream_t stream);
void launch_moe_shared_add(float * x, const float * src, const void * gate,
                           const float * norm, int rows, int hidden,
                           uint32_t dtype, hipStream_t stream);

// launch_gdn_chunked_f32 runs the chunkwise gated delta rule, normalization,
// and gate activations of one recurrent layer. scratch holds two 32x32
// matrices per 32-token chunk and time-step head.
void launch_gdn_chunked_f32(float * rec, float * conv, float * alpha,
                            float * beta, const float * dt, const float * a,
                            float * out, float * scratch, int rows, int groups,
                            int heads, int state, int conv_dim, int inner,
                            float eps, float q_scale, hipStream_t stream);

// launch_gdn_rowsplit_f32 runs the fused per-value-head row-split recurrence
// of one recurrent layer: q/k L2 normalization, gate activations, the 128-wide
// state walk with its windowed LDS prefetch, and the gated RMSNorm epilogue.
// The state layout is [head][key][value] like every other recurrent route.
void launch_gdn_rowsplit_f32(float * rec, const float * conv, const float * z,
                             const float * alpha, const float * beta,
                             const float * dt, const float * a,
                             const float * norm, float * out, int rows,
                             int groups, int heads, int state, int conv_dim,
                             int inner, float eps, float q_scale,
                             uint32_t mode, hipStream_t stream);

// launch_recurrent_chunk_f32 runs the convolution, the gated delta-net
// recurrence, and the gated RMSNorm of one recurrent layer chunk. alpha and
// beta are overwritten only on the triangular path selected by scratch.
// A separate prepared span can hold normalized Q/K and activated gates for
// the register path. State sizes other than 128 use the generic kernel.
// conv_applied means the fused input projection already convolved every row
// except the first three of each 32-token tile, which it left raw in qkv; the
// launcher then patches those tiles instead of running the standalone
// convolution. The carry state is always updated from the raw qkv rows.
// row_split replaces the prepared recurrence and its standalone normalization
// epilogue with the fused per-value-head route; it requires a 128-wide state
// and does not use the prepared scratch buffer.
void launch_recurrent_chunk_f32(float * conv_state, float * rec_state,
                                const float * qkv, const float * z,
                                float * alpha, float * beta,
                                const float * conv_weights, const float * dt,
                                const float * a, const float * norm, float * conv,
                                float * out, float * scratch, float * prepared, int rows,
                                int groups, int heads, int state_size,
                                int conv_dim, int inner, int conv_kernel,
                                float eps, float q_scale, uint32_t mode,
                                bool conv_applied, bool row_split,
                                bool row_pair_enabled, hipStream_t stream);

} // namespace yuuka

#endif
