// Dense prefill GEMM family: rocBLAS, WMMA, MMQ, and the SwiGLU epilogue.
#include "bridge_internal.h"

#include "quant_traits.h"

#include "yuuka_kernels.h"

#include <cmath>

// check_mmq_weights admits the int8 MMQ weight dtypes. Q8_0 has no generic tile:
// the explicit direct field must be set and the shape must fill the channel and
// K tiles. The measured direct-shape selection is a Go planner decision.
yuuka_status check_mmq_weights(uint64_t n_in, uint64_t n_out, uint64_t batch,
                               uint32_t dtype, bool direct) {
    const yuuka::QuantTrait * trait = yuuka::quant_trait(dtype);
    if (trait != nullptr && trait->int8_digits) {
        if (dtype == YUUKA_DTYPE_Q8_0) {
            const bool aligned = trait->mmq_k_align > 0 && trait->mmq_n_align > 0 &&
                n_in % static_cast<uint64_t>(trait->mmq_k_align) == 0 &&
                n_out % static_cast<uint64_t>(trait->mmq_n_align) == 0;
            if (direct && aligned && batch >= 64) {
                return YUUKA_OK;
            }
            return fail(YUUKA_ERR_UNSUPPORTED,
                        "Q8_0 mmq requires explicit direct layout, %lld-aligned input, "
                        "%lld-aligned output, and at least 64 rows, got %llu -> %llu at %llu rows",
                        static_cast<long long>(trait->mmq_k_align),
                        static_cast<long long>(trait->mmq_n_align),
                        static_cast<unsigned long long>(n_in),
                        static_cast<unsigned long long>(n_out),
                        static_cast<unsigned long long>(batch));
        }
        return YUUKA_OK;
    }
    return fail(YUUKA_ERR_UNSUPPORTED,
                "mmq weights must be Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL, or IQ4_XS, got %u",
                dtype);
}

// float_exact_uint reads a non-negative integer stored in an FP32 op field.
// Attention epilogue token displacements use this form so the ABI can keep the
// displacement in f[2] without another scalar slot; values above 2^24 lose
// integer precision and are rejected.
bool float_exact_uint(float value, uint64_t * out) {
    if (!(value >= 0.0f) || value > 16777216.0f) {
        return false;
    }
    const uint32_t n = static_cast<uint32_t>(value);
    if (static_cast<float>(n) != value) {
        return false;
    }
    *out = n;
    return true;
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
    const bool attn_norm_rope = (op.flags & YUUKA_OP_FLAG_ATTN_NORM_ROPE) != 0;
    const bool attn_kv_store = (op.flags & YUUKA_OP_FLAG_ATTN_KV_STORE) != 0;
    const bool attn_epi = attn_norm_rope || attn_kv_store;
    const bool router_legacy = (op.flags & YUUKA_OP_FLAG_F32_ROUTER_LEGACY) != 0;
    const bool mmq_tiled = (op.flags & YUUKA_OP_FLAG_MMQ_TILED_ACT) != 0;
    const bool mmq_tiled_legacy = (op.flags & YUUKA_OP_FLAG_MMQ_TILED_LEGACY) != 0;
    const bool mmq_silu_f16 = (op.flags & YUUKA_OP_FLAG_MMQ_SILU_F16) != 0;
    const bool input_16bit = path == YUUKA_GEMM_PATH_BLAS || packed_hc;
    // u[2] and u[3] carry a decision only on the paths that read them: the MMQ
    // tile and swizzle, the wide F16 tile and wave layout, and the F32 kernel
    // form. Every other path must leave them zero so a stale field cannot be
    // mistaken for a decision.
    if (path == YUUKA_GEMM_PATH_F32) {
        const uint32_t schedule = op.u[2];
        if (schedule < YUUKA_F32_SCHEDULE_SCALAR || schedule > YUUKA_F32_SCHEDULE_WIDE104) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "F32 gemm kernel form u[2] must be an explicit value 1..4, got %u",
                        schedule);
        }
        if (op.u[3] != 0) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "F32 gemm u[3] must be zero");
        }
        if (schedule != YUUKA_F32_SCHEDULE_SCALAR) {
            if (n_in != 2048 || n_out != 256 || batch == 0 ||
                batch > YUUKA_F32_ROUTER_MAX_ROWS) {
                return fail(YUUKA_ERR_UNSUPPORTED,
                            "the F32 router tile forms require the 2048->256 cell with 1..%u rows",
                            YUUKA_F32_ROUTER_MAX_ROWS);
            }
            // The tile forms read the weight and activation spans with 16-byte
            // vector loads. The planner requests one only for aligned spans;
            // reject anything else here instead of letting the launcher fall
            // back to the scalar kernel behind the plan's back.
            for (int slot : {0, 1}) {
                const void * address = op_ptr<const void>(op, slot);
                if (address == nullptr ||
                    reinterpret_cast<uintptr_t>(address) % 16 != 0) {
                    return fail(YUUKA_ERR_INVALID_ARGUMENT,
                                "the F32 router tile forms require a 16-byte aligned buffer %d address",
                                slot);
                }
            }
            if (schedule == YUUKA_F32_SCHEDULE_WIDE104) {
                if (router_legacy) {
                    return fail(YUUKA_ERR_INVALID_ARGUMENT,
                                "the legacy F32 router flag keeps the 64x64 tile and cannot select the wide tile");
                }
                if (batch < YUUKA_F32_ROUTER_WIDE_MIN_ROWS) {
                    return fail(YUUKA_ERR_INVALID_ARGUMENT,
                                "the wide F32 router tile requires at least %u rows",
                                YUUKA_F32_ROUTER_WIDE_MIN_ROWS);
                }
            }
        }
    } else if (path != YUUKA_GEMM_PATH_MMQ && !wide_f16 && (op.u[2] != 0 || op.u[3] != 0)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "gemm path %u does not read u[2]/u[3], which must be zero", path);
    }
    if (path == YUUKA_GEMM_PATH_MMQ) {
        if (op.u[2] != 32 && op.u[2] != 64) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "MMQ direct tile u[2] must be the explicit value 32 or 64");
        }
        if (op.u[3] > 1) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "MMQ swizzle u[3] must be the explicit value 0 or 1");
        }
        if (op.n[3] > 1) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "MMQ direct n[3] must be the explicit value 0 or 1");
        }
    }
    if (wide_f16 && !attn_epi && (op.n[3] > 1 || (ssm_conv && op.n[3] != 0))) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "plain wide F16 dense large-raster flag n[3] must be 0 or 1 (and 0 on SSM conv)");
    }
    if (wide_f16) {
        if (op.route != YUUKA_ROUTE_DEFAULT &&
            op.route != YUUKA_ROUTE_GEMM_F16_LEGACY) {
            return fail(YUUKA_ERR_UNSUPPORTED, "unknown F16_128 GEMM route %u", op.route);
        }
        // u[2] and u[3] name the channel tile and the wave layout of the plain
        // form, and the fused and epilogue variants pin or repurpose them. None
        // of them is a sentinel.
        if (ssm_conv) {
            if (op.u[2] != 256 || op.u[3] != 512) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "the fused SSM convolution requires the 256-channel, 512-thread tile");
            }
        } else if (attn_kv_store) {
            // u[2] is the KV capacity and u[3] the pool dtype; the epilogue
            // rules below own them.
        } else if (attn_norm_rope) {
            if (op.u[2] != 0 || op.u[3] != 0) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "the attention norm/RoPE epilogue does not read u[2]/u[3], which must be zero");
            }
        } else if (wide_f16_act) {
            if (op.u[2] != 128 && op.u[2] != 256) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "wide F16 channel tile u[2] must be 128 or 256, got %u", op.u[2]);
            }
            if (op.u[3] != 256 && op.u[3] != 512) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "wide F16 wave layout u[3] must be 256 or 512, got %u", op.u[3]);
            }
            if (op.u[2] == 256 && n_out % 256 != 0) {
                return fail(YUUKA_ERR_UNSUPPORTED,
                            "the 256-channel wide F16 tile needs n_out %% 256 == 0, got %llu",
                            static_cast<unsigned long long>(n_out));
            }
        } else if (op.u[2] != 128 || op.u[3] != 256) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "the FP32-activation wide F16 reference form requires u[2]=128 and u[3]=256");
        }
    } else if (op.route != YUUKA_ROUTE_DEFAULT) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unknown GEMM route %u", op.route);
    }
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
    if ((attn_norm_rope || attn_kv_store) && !wide_f16) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "attention projection epilogue flags require the wide F16 path");
    }
    if (attn_epi && !wide_f16_act) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "attention projection epilogue requires the F16 activation flag");
    }
    if (attn_epi && ssm_conv) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "attention projection epilogue and SSM convolution are mutually exclusive");
    }
    if (!check_gemv_shapes(n_in, dtype)) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "unsupported gemm dtype %u or input width %llu",
                    dtype, static_cast<unsigned long long>(n_in));
    }
    if (path == YUUKA_GEMM_PATH_AUTO) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT,
                    "gemm path must be explicit; AUTO is rejected");
    }
    if (path != YUUKA_GEMM_PATH_BLAS && path != YUUKA_GEMM_PATH_WMMA &&
        path != YUUKA_GEMM_PATH_MMQ && path != YUUKA_GEMM_PATH_F32 &&
        path != YUUKA_GEMM_PATH_BF16 && !packed_hc && !wide_f16) {
        return fail(YUUKA_ERR_UNSUPPORTED, "unknown gemm path %u", path);
    }
    if (path == YUUKA_GEMM_PATH_F32 && dtype != YUUKA_DTYPE_F32) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "the F32 gemm path requires F32 weights, got %u", dtype);
    }
    if (path == YUUKA_GEMM_PATH_BF16 && dtype != YUUKA_DTYPE_BF16) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "the BF16 gemm path requires BF16 weights, got %u", dtype);
    }
    if (router_legacy &&
        (dtype != YUUKA_DTYPE_F32 || path != YUUKA_GEMM_PATH_F32 ||
         n_in != 2048 || n_out != 256 || batch == 0 || batch > 4096)) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "legacy FP32 router tile requires F32 2048->256 with 1..4096 rows on the F32 path");
    }
    if ((mmq_tiled_legacy || mmq_silu_f16) && !mmq_tiled) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "tiled Q8 MMQ output flags require YUUKA_OP_FLAG_MMQ_TILED_ACT");
    }
    if (mmq_tiled_legacy && mmq_silu_f16) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "tiled Q8 MMQ cannot combine the legacy tile and SILU_F16 output");
    }
    if (mmq_tiled) {
        if (path != YUUKA_GEMM_PATH_MMQ || dtype != YUUKA_DTYPE_Q8_0 ||
            (op.flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_MMQ_TILED_ACT |
                          YUUKA_OP_FLAG_MMQ_TILED_LEGACY |
                          YUUKA_OP_FLAG_MMQ_SILU_F16)) != 0) {
            return fail(YUUKA_ERR_UNSUPPORTED,
                        "tiled Q8 activations require the Q8_0 MMQ route and no other flags");
        }
        if (op.buf[3] != nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "tiled Q8 MMQ requires the Q8_1 scale buffer to be null");
        }
        if (mmq_silu_f16) {
            if (batch < 96 || op.off[2] % 16 != 0 ||
                !(op.f[0] > 0.0f && std::isfinite(op.f[0]))) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "tiled Q8 SILU_F16 needs at least 96 rows, a 16-byte aligned output, and a positive finite scale");
            }
        }
    }
    const yuuka::QuantTrait * dtype_trait = yuuka::quant_trait(dtype);
    const bool wide_f16_dtype = dtype_trait != nullptr && dtype_trait->f16_dense;
    if (wide_f16 && !wide_f16_dtype) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "wide F16 GEMM requires Q8_0, BF16, F16, Q4_K, Q5_K, Q6_K, or IQ4_XS weights, got %u", dtype);
    }
    if (wide_f16 && (n_in % 64 != 0 || n_out % 128 != 0 || batch < 128)) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "wide F16 GEMM needs K%%64 and N%%128 == 0 and at least 128 rows");
    }
    if (wide_f16) {
        if (attn_epi) {
            if (n_out % 256 != 0 || batch > INT32_MAX) {
                return fail(YUUKA_ERR_UNSUPPORTED,
                            "attention projection epilogue needs N%%256 == 0 and at most INT32_MAX rows");
            }
            if (attn_norm_rope) {
                const uint64_t head_dim = op.n[3];
                const uint64_t rot_dim = attn_kv_store ? op.n[4] : op.n[5];
                const uint64_t head_stride = attn_kv_store ? head_dim : op.n[4];
                if (head_dim == 0 || head_dim > 256 || 256 % head_dim != 0 ||
                    rot_dim == 0 || rot_dim % 2 != 0 || rot_dim > head_dim ||
                    rot_dim / 2 > 32 || head_stride < head_dim ||
                    (head_stride != head_dim &&
                     (head_dim != 256 || head_stride % 256 != 0)) ||
                    (attn_kv_store && (head_stride != head_dim || n_out % head_dim != 0)) ||
                    (!attn_kv_store && n_out % head_stride != 0)) {
                    return fail(YUUKA_ERR_UNSUPPORTED,
                                "attention head norm/RoPE layout does not fit the 256-channel tile");
                }
                if (!(op.f[0] > 0.0f && std::isfinite(op.f[0])) ||
                    !(op.f[1] > 0.0f && std::isfinite(op.f[1]))) {
                    return fail(YUUKA_ERR_INVALID_ARGUMENT,
                                "attention head norm/RoPE needs positive finite eps and rope base");
                }
            }
            uint64_t displacement = 0;
            if (!float_exact_uint(op.f[2], &displacement) || displacement > INT32_MAX) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "attention projection token displacement must be an exact non-negative integer");
            }
            if (attn_kv_store) {
                if (op.n[5] == 0 || op.n[5] > INT32_MAX ||
                    op.u[2] == 0 || op.u[2] < batch ||
                    (attn_norm_rope && (op.n[3] == 0 || op.n[4] == 0)) ||
                    (!attn_norm_rope && (op.n[3] != 0 || op.n[4] != 0))) {
                    return fail(YUUKA_ERR_INVALID_ARGUMENT,
                                "invalid attention KV store block size, capacity, or layout fields");
                }
            } else if (op.u[2] != 0 || op.u[3] != 0) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "attention projection norm/RoPE leaves u[2] and u[3] zero");
            }
            if (ssm_conv) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "attention projection epilogue and SSM convolution are mutually exclusive");
            }
        } else {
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
    }
    if (packed_hc && (dtype != YUUKA_DTYPE_BF16 ||
                      !yuuka::hc_packed_down_shape_supported(n_in, n_out) ||
                      batch < 32 || batch > 16384)) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "packed HC BF16 GEMM requires a supported packed HC geometry and 32..16384 rows");
    }
    if (packed_hc && ((op.flags & YUUKA_OP_FLAG_BF16_SCRATCH) == 0 ||
                      (op.flags & ~(YUUKA_OP_FLAG_BF16_SCRATCH | YUUKA_OP_FLAG_TAIL |
                                    YUUKA_OP_FLAG_HC_PACKED_INPUT)) != 0)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "packed HC BF16 GEMM requires a declared scratch span");
    }
    if ((op.flags & YUUKA_OP_FLAG_HC_PACKED_INPUT) != 0) {
        if (!packed_hc ||
            !yuuka::hc_packed_down_packed_input_supported(n_in, n_out, batch)) {
            return fail(YUUKA_ERR_UNSUPPORTED,
                        "packed HC input requires packed weights and a supported packed-input row cell");
        }
        if (op.n[3] < batch * n_out * 2 * sizeof(float)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "packed HC input requires two FP32 split-K slices");
        }
    }
    if (path == YUUKA_GEMM_PATH_MMQ) {
        const yuuka_status weights = check_mmq_weights(n_in, n_out, batch, dtype, op.n[3] != 0);
        if (weights != YUUKA_OK) {
            return weights;
        }
        if (!mmq_tiled && op.buf[3] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT,
                        "mmq route requires the Q8_1 scale buffer");
        }
        if (!mmq_tiled && op.n[3] != 0) {
            // The direct layout reads its weight and activation spans with
            // 16-byte vector loads. The planner requests it only for aligned
            // spans; reject anything else here instead of letting the launcher
            // fall back to the generic tile behind the plan's back.
            for (int slot : {0, 1}) {
                const void * address = op_ptr<const void>(op, slot);
                if (address == nullptr ||
                    reinterpret_cast<uintptr_t>(address) % 16 != 0) {
                    return fail(YUUKA_ERR_INVALID_ARGUMENT,
                                "mmq direct route requires a 16-byte aligned buffer %d address",
                                slot);
                }
            }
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
    const uint64_t output_element_bytes = mmq_silu_f16 ? uint64_t(sizeof(uint16_t))
                                                       : uint64_t(sizeof(float));
    if (__builtin_mul_overflow(input_elements, input_element_bytes, &input_bytes) ||
        __builtin_mul_overflow(output_elements, output_element_bytes, &output_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm dimensions overflow");
    }
    if (!buffer_range_ok(op.buf[0], op.off[0], weight_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm weight buffer is too small");
    }
    if (!buffer_range_ok(op.buf[1], op.off[1], input_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm input buffer is too small");
    }
    if (!attn_kv_store && !buffer_range_ok(op.buf[2], op.off[2], output_bytes)) {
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
        return validate_plan_spans(op, {{weight_bytes, 2}, {input_bytes, 2},
            {output_bytes, 4, true}, {scratch_bytes, 2, true}});
    }
    if (path == YUUKA_GEMM_PATH_MMQ) {
        if (mmq_tiled) {
            uint64_t tiled_bytes = 0;
            if (!yuuka_q8_tiled_bytes(batch, n_in, &tiled_bytes)) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "tiled Q8 activation layout overflows");
            }
            return validate_plan_spans(op, {{weight_bytes, 16}, {tiled_bytes, 16},
                {output_bytes, mmq_silu_f16 ? uint64_t(16) : uint64_t(4), true}});
        }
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
        uint64_t tap_bytes = 0;
        if (__builtin_mul_overflow(n_out, uint64_t(4), &tap_elements) ||
            !checked_mul_u64(tap_elements, uint64_t(sizeof(float)), &tap_bytes)) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "fused SSM convolution taps overflow");
        }
        // buf2 (convolved rows) and buf3 (boundary rows) are written; weights,
        // activations, and taps (buf4) are read-only. All use off[i].
        return validate_op_spans(op, {{0, weight_bytes, 2, false},
                                      {1, input_bytes, 2, false},
                                      {2, output_bytes, 16, true},
                                      {3, output_bytes, 16, true},
                                      {4, tap_bytes, 16, false}});
    }
    if (attn_epi) {
        if (attn_kv_store) {
            const uint64_t block_size = op.n[5];
            const uint64_t capacity = op.u[2];
            const uint32_t pool_dtype = op.u[3];
            uint64_t pool_bytes = 0;
            uint64_t table_bytes = 0;
            const uint64_t blocks = paged_blocks(capacity, block_size);
            if (!kv_dtype_ok(pool_dtype) ||
                !kv_pool_bytes(pool_dtype, blocks, block_size, n_out, &pool_bytes) ||
                __builtin_mul_overflow(blocks, uint64_t(sizeof(int32_t)), &table_bytes)) {
                return fail(YUUKA_ERR_UNSUPPORTED,
                            "attention KV store needs a supported pool dtype and paged geometry");
            }
            uint64_t norm_bytes = 0;
            if (attn_norm_rope &&
                __builtin_mul_overflow(op.n[3], uint64_t(sizeof(float)), &norm_bytes)) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT, "attention KV norm weights overflow");
            }
            const uint64_t pool_alignment =
                pool_dtype == YUUKA_DTYPE_F32 ? 4 : pool_dtype == YUUKA_DTYPE_F16 ? 2 : 1;
            plan_span norm_span{norm_bytes, 4, false, !attn_norm_rope};
            yuuka_status status = validate_plan_spans(op, {{weight_bytes, 2},
                {input_bytes, 2}, {pool_bytes, pool_alignment, true},
                {table_bytes, 4}, norm_span});
            if (status != YUUKA_OK) {
                return status;
            }
        } else {
            uint64_t norm_bytes = 0;
            if (__builtin_mul_overflow(op.n[3], uint64_t(sizeof(float)), &norm_bytes)) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT, "attention norm weights overflow");
            }
            yuuka_status status = validate_plan_spans(op, {{weight_bytes, 2},
                {input_bytes, 2}, {output_bytes, 16, true}, {norm_bytes, 4}});
            if (status != YUUKA_OK) {
                return status;
            }
        }
    }
    return YUUKA_OK;
}

// validate_gemm_swiglu_plan_op checks a fused gate/up GEMM. Both weight
// matrices must use the same dtype and shape, activations are FP32, and the
// output is one FP32 SwiGLU result per output element.
yuuka_status validate_gemm_swiglu_plan_op(const yuuka_op & op) {
    const bool out_f16 = (op.flags & YUUKA_OP_FLAG_SWIGLU_OUT_F16) != 0;
    if ((op.flags & ~(YUUKA_OP_FLAG_TAIL | YUUKA_OP_FLAG_SWIGLU_OUT_F16)) != 0) {
        return fail(YUUKA_ERR_UNSUPPORTED, "gemm_swiglu plan flags are not supported");
    }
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
    const uint64_t output_element_bytes = out_f16 ? uint64_t(sizeof(uint16_t))
                                                  : uint64_t(sizeof(float));
    if (__builtin_mul_overflow(input_elements, uint64_t(sizeof(float)), &input_bytes) ||
        __builtin_mul_overflow(output_elements, output_element_bytes, &output_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm_swiglu dimensions overflow");
    }
    if (out_f16 && op.off[3] % 2 != 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm_swiglu F16 output offset is unaligned");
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

yuuka_status launch_gemm_dispatch(yuuka_op const & op, yuuka_stream * owner,
                                  uint32_t position) {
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
                                               op_ptr<const void>(op, 1), w, n_in, n_out,
                                               batch, stream,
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
        const bool attn_norm_rope = (op.flags & YUUKA_OP_FLAG_ATTN_NORM_ROPE) != 0;
        const bool attn_kv_store = (op.flags & YUUKA_OP_FLAG_ATTN_KV_STORE) != 0;
        bool launched;
        if (attn_norm_rope || attn_kv_store) {
            uint64_t displacement = 0;
            if (!float_exact_uint(op.f[2], &displacement)) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "attention projection token displacement is invalid");
            }
            const uint64_t first = uint64_t(position) + displacement;
            if (attn_kv_store) {
                const uint64_t capacity = op.u[2];
                if (first > INT32_MAX || first + batch > capacity) {
                    return fail(YUUKA_ERR_INVALID_ARGUMENT,
                                "attention KV store at %u exceeds capacity %llu",
                                position, static_cast<unsigned long long>(capacity));
                }
            } else if (first > INT32_MAX || uint64_t(batch) - 1 > uint64_t(INT32_MAX) - first) {
                return fail(YUUKA_ERR_INVALID_ARGUMENT,
                            "attention RoPE position range exceeds int32");
            }
            const float * norm_weight =
                attn_norm_rope ? op_ptr<const float>(op, attn_kv_store ? 4 : 3) : nullptr;
            const int32_t * table = attn_kv_store ? op_ptr<const int32_t>(op, 3) : nullptr;
            const int head_dim = attn_norm_rope ? static_cast<int>(op.n[3]) : 0;
            const int head_stride = attn_norm_rope
                ? (attn_kv_store ? static_cast<int>(op.n[3]) : static_cast<int>(op.n[4]))
                : 0;
            const int rot_dim = attn_norm_rope
                ? static_cast<int>(attn_kv_store ? op.n[4] : op.n[5]) : 0;
            launched = yuuka::launch_gemm_f16_attn(
                op_ptr<void>(op, 2), op_ptr<const void>(op, 1), w, norm_weight, table,
                n_in, n_out, batch, dtype, attn_norm_rope, attn_kv_store, head_dim,
                head_stride, rot_dim, op.f[0], op.f[1],
                attn_kv_store ? static_cast<int>(op.n[5]) : 0,
                attn_kv_store ? op.u[2] : 0, attn_kv_store ? op.u[3] : 0,
                static_cast<uint32_t>(displacement), position,
                op.route == YUUKA_ROUTE_GEMM_F16_LEGACY, stream);
        } else if ((op.flags & YUUKA_OP_FLAG_SSM_CONV) != 0) {
            launched = yuuka::launch_gemm_f16_ssm_conv(
                out, op_ptr<float>(op, 3), op_ptr<const void>(op, 1), w,
                op_ptr<const float>(op, 4), n_in, n_out, batch, dtype,
                op.route == YUUKA_ROUTE_GEMM_F16_LEGACY, stream);
        } else {
            launched = yuuka::launch_gemm_f16_wide(
                out, op_ptr<const void>(op, 1), w, n_in, n_out, batch, dtype,
                op.flags, op.u[2], op.u[3], op.route == YUUKA_ROUTE_GEMM_F16_LEGACY,
                op.n[3] != 0, stream);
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
            const std::lock_guard<std::mutex> lock(owner->blas_f16_mutex);
            if (owner->blas_f16 == nullptr) {
                status = yuuka::create_gemm_blas_handle(stream, &owner->blas_f16);
                if (status != 0) {
                    return fail(YUUKA_ERR_DEVICE,
                                "F16 rocBLAS handle creation failed with status %d", status);
                }
            }
            status = yuuka::launch_gemm_blas_f16(owner->blas_f16, out, out16, x16, w,
                                                 n_in, n_out, batch, stream);
        }
        if (status != 0) {
            return fail(YUUKA_ERR_DEVICE, "rocBLAS gemm failed with status %d", status);
        }
        return YUUKA_OK;
    }
    if (path == YUUKA_GEMM_PATH_MMQ) {
        const bool tiled_act = (op.flags & YUUKA_OP_FLAG_MMQ_TILED_ACT) != 0;
        if (tiled_act && (op.flags & YUUKA_OP_FLAG_MMQ_SILU_F16) != 0) {
            yuuka::launch_w8a8_q8_silu_f16(
                op_ptr<void>(op, 2), op_ptr<const void>(op, 1), w, n_in, n_out,
                batch, op.f[0], stream);
            const hipError_t err = hipGetLastError();
            if (err != hipSuccess) {
                return fail(YUUKA_ERR_DEVICE, "W8A8 SILU_F16 launch: %s", hip_error(err));
            }
            return YUUKA_OK;
        }
        if (tiled_act && (op.flags & YUUKA_OP_FLAG_MMQ_TILED_LEGACY) == 0) {
            yuuka::launch_w8a8_q8_f32out(
                out, op_ptr<const void>(op, 1), w, n_in, n_out, batch, stream);
            const hipError_t err = hipGetLastError();
            if (err != hipSuccess) {
                return fail(YUUKA_ERR_DEVICE, "W8A8 Q8 launch: %s", hip_error(err));
            }
            return YUUKA_OK;
        }
        const bool direct = op.n[3] != 0;
        const int tile_j = static_cast<int>(op.u[2]);
        const bool swizzle = op.u[3] != 0;
        yuuka::launch_gemm_mmq_f32out(out, op_ptr<const void>(op, 1),
                                      op_ptr<const void>(op, 3), w, n_in, n_out,
                                      batch, dtype, direct, tile_j, tiled_act,
                                      swizzle, stream);
        return YUUKA_OK;
    }
    // The plan named the implementation; the dispatch only executes it.
    if (path == YUUKA_GEMM_PATH_WMMA) {
        yuuka::launch_gemm_wmma_f32out(out, op_ptr<const float>(op, 1), w,
                                       n_in, n_out, batch, dtype, stream);
        return YUUKA_OK;
    }
    if (path == YUUKA_GEMM_PATH_BF16) {
        yuuka::launch_gemm_bf16(out, op_ptr<const float>(op, 1), w,
                                n_in, n_out, batch, stream);
        return YUUKA_OK;
    }
    if (path == YUUKA_GEMM_PATH_F32) {
        yuuka::launch_gemm_f32(out, op_ptr<const float>(op, 1),
                               static_cast<const float *>(w), n_in, n_out, batch,
                               op.u[2], stream);
        return YUUKA_OK;
    }
    return fail(YUUKA_ERR_UNSUPPORTED, "unhandled gemm path %u", path);
}

yuuka_status launch_gemm_swiglu_dispatch(yuuka_op const & op, hipStream_t stream) {
    const auto * x = op_ptr<const float>(op, 2);
    const void * gate = op_ptr<const void>(op, 0);
    const void * up = op_ptr<const void>(op, 1);
    if ((op.flags & YUUKA_OP_FLAG_SWIGLU_OUT_F16) != 0) {
        yuuka::launch_gemm_wmma_swiglu_f16out(op_ptr<void>(op, 3), x, gate, up,
                                              op.n[0], op.n[1], op.n[2], op.u[0],
                                              stream);
    } else {
        yuuka::launch_gemm_wmma_swiglu_f32out(op_ptr<float>(op, 3), x, gate, up,
                                              op.n[0], op.n[1], op.n[2], op.u[0],
                                              stream);
    }
    return YUUKA_OK;
}

// validate_gemm_swiglu_q8_tiled_plan_op admits the fused Q8_0 gate/up pair
// writing the tiled Q8 layout: two packed weight matrices, the Q8_1 activation
// pair, and one tiled output buffer.
yuuka_status validate_gemm_swiglu_q8_tiled_plan_op(const yuuka_op & op) {
    if ((op.flags & ~YUUKA_OP_FLAG_TAIL) != 0) {
        return fail(YUUKA_ERR_UNSUPPORTED, "gemm_swiglu_q8_tiled flags are not supported");
    }
    if (op.u[0] != YUUKA_DTYPE_Q8_0) {
        return fail(YUUKA_ERR_UNSUPPORTED, "gemm_swiglu_q8_tiled needs Q8_0 weights");
    }
    const uint64_t n_in = op.n[0];
    const uint64_t n_out = op.n[1];
    const uint64_t rows = op.n[2];
    if (n_in == 0 || n_out == 0 || rows == 0) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm_swiglu_q8_tiled dimensions must be positive");
    }
    if (n_in % 128 != 0 || n_out % 64 != 0 || rows < 64) {
        return fail(YUUKA_ERR_UNSUPPORTED,
                    "gemm_swiglu_q8_tiled needs K%128==0, N%64==0, and at least 64 rows");
    }
    for (int i = 0; i < 5; ++i) {
        if (op.buf[i] == nullptr) {
            return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm_swiglu_q8_tiled buffer %d is null", i);
        }
    }
    uint64_t row_bytes = 0;
    uint64_t weight_bytes = 0;
    uint64_t digits_bytes = 0;
    uint64_t scale_bytes = 0;
    uint64_t tiled_bytes = 0;
    if (!checked_row_bytes(n_in, YUUKA_DTYPE_Q8_0, &row_bytes) ||
        __builtin_mul_overflow(row_bytes, n_out, &weight_bytes) ||
        __builtin_mul_overflow(n_in, rows, &digits_bytes) ||
        __builtin_mul_overflow((n_in / 32) * uint64_t(sizeof(float2)), rows, &scale_bytes) ||
        !yuuka_q8_tiled_bytes(rows, n_out, &tiled_bytes)) {
        return fail(YUUKA_ERR_INVALID_ARGUMENT, "gemm_swiglu_q8_tiled dimensions overflow");
    }
    return validate_plan_spans(op, {{weight_bytes, 2}, {weight_bytes, 2},
        {digits_bytes, 16}, {scale_bytes, 8}, {tiled_bytes, 16, true}});
}

yuuka_status validate_gemm_swiglu_q8_tiled(const yuuka_op * op, bool gfx1151) {
    if (!gfx1151) {
        return fail(YUUKA_ERR_UNSUPPORTED, "gemm_swiglu_q8_tiled requires gfx1151");
    }
    return validate_gemm_swiglu_q8_tiled_plan_op(*op);
}

yuuka_status dispatch_gemm_swiglu_q8_tiled(const yuuka_op & op, const OpContext & ctx) {
    yuuka::launch_gemm_swiglu_q8_tiled(
        op_ptr<void>(op, 4), op_ptr<const void>(op, 2), op_ptr<const void>(op, 3),
        op_ptr<const void>(op, 0), op_ptr<const void>(op, 1),
        op.n[0], op.n[1], op.n[2], ctx.owner->stream);
    return YUUKA_OK;
}

yuuka_status dispatch_gemm(const yuuka_op & op, const OpContext & ctx) {
    return launch_gemm_dispatch(op, ctx.owner, ctx.position);
}

yuuka_status dispatch_gemm_swiglu(const yuuka_op & op, const OpContext & ctx) {
    return launch_gemm_swiglu_dispatch(op, ctx.owner->stream);
}

yuuka_status validate_gemm(const yuuka_op * op, bool gfx1151) {
    yuuka_status status = YUUKA_OK;
    if (op->u[1] == YUUKA_GEMM_PATH_BF16_HC_PACKED &&
                        (!gfx1151 || !yuuka::has_packed_hc_down_bf16())) {
                        return fail(YUUKA_ERR_UNSUPPORTED, "packed HC BF16 GEMM requires a native gfx1151 build and device");
                    }
                    if ((op->flags & YUUKA_OP_FLAG_MMQ_TILED_ACT) != 0 && !gfx1151) {
                        return fail(YUUKA_ERR_UNSUPPORTED,
                                    "tiled Q8 MMQ activations require gfx1151");
                    }
                    status = validate_gemm_plan_op(*op);
                    return status;
}

yuuka_status validate_gemm_swiglu(const yuuka_op * op, bool /*gfx1151*/) {
    return validate_gemm_swiglu_plan_op(*op);
}

