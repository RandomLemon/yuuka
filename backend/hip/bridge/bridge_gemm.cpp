// Dense prefill GEMM family: rocBLAS, WMMA, MMQ, and the SwiGLU epilogue.
#include "bridge_internal.h"

#include "mmq_policy.h"

#include "yuuka_kernels.h"

// check_mmq_weights admits the int8 MMQ weight dtypes. Q8_0 has no generic tile:
// the direct layout is its only form, so its shape must also be one the direct
// layout serves, and every other Q8_0 shape has to stay on the WMMA route.
yuuka_status check_mmq_weights(uint64_t n_in, uint64_t n_out, uint64_t batch,
                               uint32_t dtype) {
    switch (dtype) {
        case YUUKA_DTYPE_Q4_K:
        case YUUKA_DTYPE_Q5_K:
        case YUUKA_DTYPE_Q6_K:
        case YUUKA_DTYPE_IQ4_NL:
        case YUUKA_DTYPE_IQ4_XS:
            return YUUKA_OK;
        case YUUKA_DTYPE_Q8_0:
            if (yuuka::mmq_direct_serves(dtype, n_in, n_out, batch)) {
                return YUUKA_OK;
            }
            return fail(YUUKA_ERR_UNSUPPORTED,
                        "Q8_0 mmq requires 128-aligned input and output widths and at "
                        "least 64 rows, got %llu -> %llu at %llu rows",
                        static_cast<unsigned long long>(n_in),
                        static_cast<unsigned long long>(n_out),
                        static_cast<unsigned long long>(batch));
        default:
            return fail(YUUKA_ERR_UNSUPPORTED,
                        "mmq weights must be Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL, or IQ4_XS, got %u",
                        dtype);
    }
}

// validate_gemm_plan_op checks a prefill GEMM operation. Path AUTO and WMMA
// read FP32 activations and accept every supported weight dtype. Path BLAS is
// the rocBLAS FP16 baseline and therefore requires FP16 activations.
// MMQ requires the Q8_1 activation pair and one of the int8 weight dtypes.
yuuka_status validate_gemm_plan_op(const yuuka_op & op) {
    for (int i = 0; i < 3; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm op buffer %d is null", i);
        }
    }
    const uint64_t n_in = op.n[0];
    const uint64_t n_out = op.n[1];
    const uint64_t batch = op.n[2];
    const uint32_t dtype = op.u[0];
    const uint32_t path = op.u[1];
    const bool packed_hc = path == YUUKA_GEMM_PATH_BF16_HC_PACKED;
    const bool wide_f16 = path == YUUKA_GEMM_PATH_F16_128;
    const bool wide_f16_act = wide_f16 && (op.flags & YUUKA_OP_FLAG_F16_ACT) != 0;
    const bool ssm_conv = wide_f16 && (op.flags & YUUKA_OP_FLAG_SSM_CONV) != 0;
    const bool input_16bit = path == YUUKA_GEMM_PATH_BLAS || packed_hc;
    if ((op.flags & YUUKA_OP_FLAG_F16_ACT) != 0 && !wide_f16) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "F16 activation flag requires the wide F16 path");
    }
    if ((op.flags & YUUKA_OP_FLAG_SSM_CONV) != 0 && !wide_f16) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "SSM convolution flag requires the wide F16 path");
    }
    if (ssm_conv && !wide_f16_act) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "fused SSM convolution requires the F16 activation flag");
    }
    if (!check_gemv_shapes(n_in, dtype)) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "unsupported gemm dtype %u or input width %llu",
                    dtype, static_cast<unsigned long long>(n_in));
    }
    if (path != YUUKA_GEMM_PATH_AUTO && path != YUUKA_GEMM_PATH_BLAS &&
        path != YUUKA_GEMM_PATH_WMMA && path != YUUKA_GEMM_PATH_MMQ &&
        !packed_hc && !wide_f16) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unknown gemm path %u", path);
    }
    if (wide_f16 && (dtype != YUUKA_DTYPE_Q8_0 && dtype != YUUKA_DTYPE_BF16 &&
                     dtype != YUUKA_DTYPE_F16)) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "wide F16 GEMM requires Q8_0, BF16, or F16 weights, got %u", dtype);
    }
    if (wide_f16 && (n_in % 64 != 0 || n_out % 128 != 0 || batch < 128)) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "wide F16 GEMM needs K%%64 and N%%128 == 0 and at least 128 rows");
    }
    if (wide_f16) {
        const uint32_t channel_tile = op.u[2];
        const uint32_t threads = op.u[3];
        if (channel_tile != 0 && channel_tile != 128 && channel_tile != 256) {
            return fail(YUUKA_ERR_UNSUPPORTED, "wide F16 GEMM channel tile must be 0, 128, or 256");
        }
        if (threads != 0 && threads != 256 && threads != 512) {
            return fail(YUUKA_ERR_UNSUPPORTED, "wide F16 GEMM thread count must be 0, 256, or 512");
        }
        if (channel_tile == 256 && n_out % 256 != 0) {
            return fail(YUUKA_ERR_UNSUPPORTED, "the 256-channel F16 tile needs N%%256 == 0");
        }
        if (ssm_conv) {
            if (n_out % 256 != 0 || n_out % 4 != 0) {
                return fail(YUUKA_ERR_UNSUPPORTED,
                            "the fused SSM convolution needs N%%256 and N%%4 == 0");
            }
            if ((channel_tile != 0 && channel_tile != 256) ||
                (threads != 0 && threads != 512)) {
                return fail(YUUKA_ERR_UNSUPPORTED,
                            "the fused SSM convolution needs the 256-channel, 512-thread tile");
            }
            if (op.buf[3] == nullptr || op.buf[4] == nullptr) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "the fused SSM convolution needs the raw-row and tap buffers");
            }
        }
    }
    if (packed_hc && (dtype != YUUKA_DTYPE_BF16 || n_in != 10240 || n_out != 320 ||
                      batch < 32 || batch > 4096)) {
        return fail(YUUKA_ERR_UNSUPPORTED, "packed HC BF16 GEMM requires 10240 x 320 and 32..4096 rows");
    }
    if (packed_hc && ((op.flags & YUUKA_OP_FLAG_BF16_SCRATCH) == 0 ||
                      (op.flags & ~(YUUKA_OP_FLAG_BF16_SCRATCH | YUUKA_OP_FLAG_TAIL |
                                    YUUKA_OP_FLAG_HC_PACKED_INPUT)) != 0)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "packed HC BF16 GEMM requires a declared scratch span");
    }
    if ((op.flags & YUUKA_OP_FLAG_HC_PACKED_INPUT) != 0) {
        if (!packed_hc || batch != 512) {
            return fail(YUUKA_ERR_UNSUPPORTED, "packed HC input requires packed weights and 512 rows");
        }
        if (op.n[3] < batch * n_out * 2 * sizeof(float)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "packed HC input requires two FP32 split-K slices");
        }
    }
    if (path == YUUKA_GEMM_PATH_MMQ) {
        const yuuka_status weights = check_mmq_weights(n_in, n_out, batch, dtype);
        if (weights != YUUKA_OK) {
            return weights;
        }
        if (op.buf[3] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "mmq route requires the Q8_1 scale buffer");
        }
    }
    if (input_16bit) {
        if (dtype != YUUKA_DTYPE_F16 && dtype != YUUKA_DTYPE_BF16) {
            return fail(YUUKA_ERR_UNSUPPORTED,
                        "rocBLAS route requires F16 or BF16 weights, got %u", dtype);
        }
        if (n_in > 0x7fffffffULL || n_out > 0x7fffffffULL || batch > 0x7fffffffULL) {
            return fail(YUUKA_ERR_UNSUPPORTED, "rocBLAS dimensions exceed int32");
        }
        if (op.buf[3] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "rocBLAS route requires a 16-bit scratch buffer");
        }
    }
    if (n_in == 0 || n_out == 0 || batch == 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm dimensions must be positive");
    }
    uint64_t weight_bytes = 0;
    uint64_t weight_row_bytes = 0;
    uint64_t input_elements = 0;
    uint64_t output_elements = 0;
    if (!checked_row_bytes(n_in, dtype, &weight_row_bytes) ||
        __builtin_mul_overflow(weight_row_bytes, n_out, &weight_bytes) ||
        __builtin_mul_overflow(n_in, batch, &input_elements) ||
        __builtin_mul_overflow(n_out, batch, &output_elements)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm dimensions overflow");
    }
    uint64_t input_bytes = 0;
    uint64_t output_bytes = 0;
    const uint64_t input_element_bytes =
        (input_16bit || wide_f16_act) ? uint64_t(2)
        : path == YUUKA_GEMM_PATH_MMQ ? uint64_t(1)
                                     : uint64_t(sizeof(float));
    if (__builtin_mul_overflow(input_elements, input_element_bytes, &input_bytes) ||
        __builtin_mul_overflow(output_elements, uint64_t(sizeof(float)), &output_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm dimensions overflow");
    }
    if (!buffer_range_ok(op.buf[0], op.off[0], weight_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm weight buffer is too small");
    }
    if (!buffer_range_ok(op.buf[1], op.off[1], input_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm input buffer is too small");
    }
    if (!buffer_range_ok(op.buf[2], op.off[2], output_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm output buffer is too small");
    }
    if (input_16bit) {
        uint64_t scratch_bytes = 0;
        if (__builtin_mul_overflow(output_elements, uint64_t(2), &scratch_bytes) ||
            !buffer_range_ok(op.buf[3], op.off[3], scratch_bytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "rocBLAS 16-bit scratch buffer is too small");
        }
        if (dtype == YUUKA_DTYPE_BF16) {
            if ((op.flags & YUUKA_OP_FLAG_BF16_SCRATCH) != 0) {
                if (op.n[3] < scratch_bytes) {
                    return fail(YUUKA_ERR_INVALID_ARGUMENT, "BF16 GEMM scratch reservation is too small");
                }
                scratch_bytes = op.n[3];
            }
            const uint64_t alignment = packed_hc ? 16 : 2;
            return validate_plan_spans(op, {{weight_bytes, alignment}, {input_bytes, alignment},
                {output_bytes, 4, true}, {scratch_bytes, alignment, true}});
        }
    }
    if (path == YUUKA_GEMM_PATH_MMQ) {
        yuuka_status status = check_q8_1_layout(n_in, batch, op.buf[1], op.off[1],
                                                op.buf[3], op.off[3]);
        if (status != YUUKA_OK) {
            return status;
        }
        if (dtype == YUUKA_DTYPE_IQ4_NL || dtype == YUUKA_DTYPE_IQ4_XS) {
            const uint64_t scale_bytes = (n_in / 32) * batch * sizeof(float2);
            return validate_plan_spans(op, {{weight_bytes, 2}, {input_bytes, 8},
                {output_bytes, 4, true}, {scale_bytes, 8}});
        }
    }
    if (ssm_conv) {
        uint64_t tap_elements = 0;
        if (__builtin_mul_overflow(n_out, uint64_t(4), &tap_elements)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "fused SSM convolution taps overflow");
        }
        if (!aligned_op_range(op, 2, output_bytes, 16) ||
            !aligned_op_range(op, 3, output_bytes, 16) ||
            !aligned_op_range(op, 4, tap_elements * sizeof(float), 16)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "fused SSM convolution buffer is too small or misaligned");
        }
        if (op.buf[2] == op.buf[3] &&
            op.off[2] < op.off[3] + output_bytes &&
            op.off[3] < op.off[2] + output_bytes) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "fused SSM convolution outputs overlap");
        }
    }
    return YUUKA_OK;
}

// validate_gemm_swiglu_plan_op checks a fused gate/up GEMM. Both weight
// matrices must use the same dtype and shape, activations are FP32, and the
// output is one FP32 SwiGLU result per output element.
yuuka_status validate_gemm_swiglu_plan_op(const yuuka_op & op) {
    for (int i = 0; i < 4; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm_swiglu op buffer %d is null", i);
        }
    }
    const uint64_t n_in = op.n[0];
    const uint64_t n_out = op.n[1];
    const uint64_t batch = op.n[2];
    const uint32_t dtype = op.u[0];
    if (!check_gemv_shapes(n_in, dtype)) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "unsupported gemm_swiglu dtype %u or input width %llu",
                    dtype, static_cast<unsigned long long>(n_in));
    }
    if (n_in == 0 || n_out == 0 || batch == 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "gemm_swiglu dimensions must be positive");
    }
    uint64_t weight_row_bytes = 0;
    uint64_t weight_bytes = 0;
    uint64_t input_elements = 0;
    uint64_t output_elements = 0;
    if (!checked_row_bytes(n_in, dtype, &weight_row_bytes) ||
        __builtin_mul_overflow(weight_row_bytes, n_out, &weight_bytes) ||
        __builtin_mul_overflow(n_in, batch, &input_elements) ||
        __builtin_mul_overflow(n_out, batch, &output_elements)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm_swiglu dimensions overflow");
    }
    uint64_t input_bytes = 0;
    uint64_t output_bytes = 0;
    if (__builtin_mul_overflow(input_elements, uint64_t(sizeof(float)), &input_bytes) ||
        __builtin_mul_overflow(output_elements, uint64_t(sizeof(float)), &output_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm_swiglu dimensions overflow");
    }
    if (!buffer_range_ok(op.buf[0], op.off[0], weight_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm_swiglu gate buffer is too small");
    }
    if (!buffer_range_ok(op.buf[1], op.off[1], weight_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm_swiglu up buffer is too small");
    }
    if (!buffer_range_ok(op.buf[2], op.off[2], input_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm_swiglu input buffer is too small");
    }
    if (!buffer_range_ok(op.buf[3], op.off[3], output_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm_swiglu output buffer is too small");
    }
    return YUUKA_OK;
}

yuuka_status launch_gemm_dispatch(yuuka_op const & op, yuuka_stream * owner) {
    const hipStream_t stream = owner->stream;
    auto * out = op_ptr<float>(op, 2);
    const void * w = op_ptr<const void>(op, 0);
    const uint64_t n_in = op.n[0];
    const uint64_t n_out = op.n[1];
    const uint64_t batch = op.n[2];
    const uint32_t dtype = op.u[0];
    const uint32_t path = op.u[1];
    if (path == YUUKA_GEMM_PATH_BF16_HC_PACKED) {
        if (!yuuka::launch_hc_down_bf16_packed(out, op_ptr<void>(op, 3), op.n[3],
                                               op_ptr<const void>(op, 1), w, batch, stream,
                                               (op.flags & YUUKA_OP_FLAG_HC_PACKED_INPUT) != 0)) {
            return fail(YUUKA_ERR_UNSUPPORTED, "packed HC BF16 GEMM requires native gfx1151 WMMA");
        }
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "packed HC BF16 WMMA launch: %s", hip_error(err));
        }
        return YUUKA_OK;
    }
    if (path == YUUKA_GEMM_PATH_F16_128) {
        bool launched;
        if ((op.flags & YUUKA_OP_FLAG_SSM_CONV) != 0) {
            launched = yuuka::launch_gemm_f16_ssm_conv(
                out, op_ptr<float>(op, 3), op_ptr<const void>(op, 1), w,
                op_ptr<const float>(op, 4), n_in, n_out, batch, dtype, stream);
        } else {
            launched = yuuka::launch_gemm_f16_wide(
                out, op_ptr<const void>(op, 1), w, n_in, n_out, batch, dtype,
                op.flags, op.u[2], op.u[3], stream);
        }
        if (!launched) {
            return fail(YUUKA_ERR_UNSUPPORTED,
                        "wide F16 GEMM requires native gfx1151 WMMA and a supported tile");
        }
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return fail(YUUKA_ERR_DEVICE, "wide F16 WMMA launch: %s", hip_error(err));
        }
        return YUUKA_OK;
    }
    if (path == YUUKA_GEMM_PATH_BLAS) {
        const void * x16 = op_ptr<const void>(op, 1);
        void * out16 = op_ptr<void>(op, 3);
        int status;
        if (dtype == YUUKA_DTYPE_BF16) {
            // The plan may reserve more than the legacy 16-bit scratch span.
            const uint64_t scratch_bytes = (op.flags & YUUKA_OP_FLAG_BF16_SCRATCH) != 0
                ? op.n[3] : n_out * batch * 2;
            if (yuuka::launch_gemm_bf16_wmma_direct(out, out16, scratch_bytes, x16, w,
                                                    n_in, n_out, batch, stream)) {
                const hipError_t err = hipGetLastError();
                if (err != hipSuccess) {
                    return fail(YUUKA_ERR_DEVICE, "BF16 WMMA launch: %s", hip_error(err));
                }
                return YUUKA_OK;
            }
            const std::lock_guard<std::mutex> lock(owner->bf16_blas_mutex);
            if (owner->bf16_blas == nullptr) {
                status = yuuka::create_gemm_blas_handle(stream, &owner->bf16_blas);
                if (status != 0) {
                    return fail(YUUKA_ERR_DEVICE, "rocBLAS handle creation failed with status %d", status);
                }
            }
            status = yuuka::launch_gemm_blas_bf16(owner->bf16_blas, out, out16, x16, w,
                                                  n_in, n_out, batch, stream);
        } else {
            status = yuuka::launch_gemm_blas_f16(out, out16, x16, w, n_in, n_out, batch, stream);
        }
        if (status != 0) {
            return fail(YUUKA_ERR_DEVICE, "rocBLAS gemm failed with status %d", status);
        }
        return YUUKA_OK;
    }
    if (path == YUUKA_GEMM_PATH_MMQ) {
        const bool direct = yuuka::mmq_measured_direct_shape(
            dtype, static_cast<int64_t>(n_in), static_cast<int64_t>(n_out),
            static_cast<int64_t>(batch));
        const int tile_j = yuuka::mmq_direct_q8_tile_j(
            static_cast<int64_t>(n_in), static_cast<int64_t>(n_out));
        yuuka::launch_gemm_mmq_f32out(out, op_ptr<const void>(op, 1),
                                      op_ptr<const void>(op, 3), w, n_in, n_out,
                                      batch, dtype, direct, tile_j, stream);
        return YUUKA_OK;
    }
    if (path == YUUKA_GEMM_PATH_WMMA ||
        (path == YUUKA_GEMM_PATH_AUTO && dtype != YUUKA_DTYPE_F32 &&
         dtype != YUUKA_DTYPE_BF16)) {
        yuuka::launch_gemm_wmma_f32out(out, op_ptr<const float>(op, 1), w,
                                       n_in, n_out, batch, dtype, stream);
        return YUUKA_OK;
    }
    if (dtype == YUUKA_DTYPE_BF16) {
        yuuka::launch_gemm_bf16(out, op_ptr<const float>(op, 1), w,
                                n_in, n_out, batch, stream);
        return YUUKA_OK;
    }
    if (dtype != YUUKA_DTYPE_F32) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unsupported gemm dtype %u", dtype);
    }
    yuuka::launch_gemm_f32(out, op_ptr<const float>(op, 1),
                           static_cast<const float *>(w), n_in, n_out, batch, stream);
    return YUUKA_OK;
}

yuuka_status launch_gemm_swiglu_dispatch(yuuka_op const & op, hipStream_t stream) {    auto * out = op_ptr<float>(op, 3);
    const auto * x = op_ptr<const float>(op, 2);
    const void * gate = op_ptr<const void>(op, 0);
    const void * up = op_ptr<const void>(op, 1);
    yuuka::launch_gemm_wmma_swiglu_f32out(out, x, gate, up, op.n[0], op.n[1],
                                          op.n[2], op.u[0], stream);
    return YUUKA_OK;
}

yuuka_status dispatch_gemm(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka_status status = launch_gemm_dispatch(op, owner);
    if (status != YUUKA_OK) {
        return status;
    }
    return YUUKA_OK;
}

yuuka_status dispatch_gemm_swiglu(const yuuka_op & op, const OpContext & ctx) {
    const hipStream_t stream = ctx.owner->stream;
    yuuka_stream * owner = ctx.owner;
    const int32_t token = ctx.token;
    const uint32_t position = ctx.position;
    const int32_t * dynamic = ctx.dynamic;
    (void)stream;
    (void)owner;
    (void)token;
    (void)position;
    (void)dynamic;
    (void)op;
    yuuka_status status = launch_gemm_swiglu_dispatch(op, stream);
    if (status != YUUKA_OK) {
        return status;
    }
    return YUUKA_OK;
}

yuuka_status validate_gemm(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    if (op->u[1] == YUUKA_GEMM_PATH_BF16_HC_PACKED &&
                        (!gfx1151 || !yuuka::has_packed_hc_down_bf16())) {
                        return fail(YUUKA_ERR_UNSUPPORTED, "packed HC BF16 GEMM requires a native gfx1151 build and device");
                    }
                    status = validate_gemm_plan_op(*op);
                    return status;
}

yuuka_status validate_gemm_swiglu(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    (void)gfx1151;
    (void)status;
    (void)op;
    status = validate_gemm_swiglu_plan_op(*op);
                    return status;
}

