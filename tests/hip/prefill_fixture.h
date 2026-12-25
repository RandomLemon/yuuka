// Shared fixture for the four prefill test binaries.
//
// The suites were one 3,408-line file behind a --suite string switch. The
// helpers that more than one suite uses live here; the suite files hold their
// own cases and one main each, so CTest runs them as independent binaries again.

#include "yuuka_hip.h"
#include "test_harness.h"
#include "host_ref.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace yuuka_ref;



// dequant_ref_value decodes one element of a packed K-quant row. It restates
// the format arithmetic of the dot_* reference decoders, so the dequant kernel
// has an independent oracle for every value it writes.
using DotFn = float (*)(const uint8_t *, const float *, int64_t);


template <yuuka_dtype DType>
inline float dot_iq4(const uint8_t * row, const float * x, int64_t n) {
    constexpr int codebook[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                  1, 13, 25, 38, 53, 69, 89, 113};
    double sum = 0.0;
    for (int64_t base = 0; base < n; base += 32) {
        constexpr bool xs = DType == YUUKA_DTYPE_IQ4_XS;
        const uint8_t * block = row + (xs ? (base / 256) * 136 : (base / 32) * 18);
        const uint8_t * digits = block + 2;
        float scale = half_to_float(uint16_t(block[0] | (block[1] << 8)));
        if constexpr (xs) {
            const int sub = (base / 32) % 8;
            const uint16_t hi = uint16_t(block[2] | (block[3] << 8));
            const int lo = (block[4 + sub / 2] >> (4 * (sub % 2))) & 15;
            scale *= float((((hi >> (2 * sub)) & 3) * 16 + lo) - 32);
            digits = block + 8 + sub * 16;
        }
        for (int i = 0; i < 16; ++i) {
            sum += double(x[base + i]) * scale * codebook[digits[i] & 15];
            sum += double(x[base + 16 + i]) * scale * codebook[digits[i] >> 4];
        }
    }
    return static_cast<float>(sum);
}


DotFn dot_for(yuuka_dtype dtype) {
    switch (dtype) {
        case YUUKA_DTYPE_F32: return dot_f32;
        case YUUKA_DTYPE_F16: return dot_f16;
        case YUUKA_DTYPE_BF16: return [](const uint8_t * row, const float * x, int64_t n) {
            double sum = 0.0;
            for (int64_t i = 0; i < n; ++i) {
                const uint32_t bits = (uint32_t(row[2 * i]) << 16) |
                                      (uint32_t(row[2 * i + 1]) << 24);
                float value;
                std::memcpy(&value, &bits, sizeof(value));
                sum += double(x[i]) * value;
            }
            return static_cast<float>(sum);
        };
        case YUUKA_DTYPE_Q4_0: return dot_q4_0;
        case YUUKA_DTYPE_IQ4_NL: return dot_iq4<YUUKA_DTYPE_IQ4_NL>;
        case YUUKA_DTYPE_IQ4_XS: return dot_iq4<YUUKA_DTYPE_IQ4_XS>;
        case YUUKA_DTYPE_Q5_0: return dot_q5_0;
        case YUUKA_DTYPE_Q8_0: return dot_q8_0;
        case YUUKA_DTYPE_Q4_K: return dot_q4_k;
        case YUUKA_DTYPE_Q5_K: return dot_q5_k;
        case YUUKA_DTYPE_Q6_K: return dot_q6_k;
        default: return nullptr;
    }
}


struct Buffer {
    yuuka_buffer * buf = nullptr;
    uint64_t bytes = 0;
};


inline bool alloc(yuuka_device * device, Buffer & out, uint64_t bytes) {
    out.bytes = bytes;
    return check_status(yuuka_buffer_alloc(device, bytes, &out.buf), "buffer alloc");
}


inline void release(Buffer & b) {
    if (b.buf != nullptr) {
        yuuka_buffer_free(b.buf);
        b.buf = nullptr;
    }
}


inline bool upload(const Buffer & b, const void * data, uint64_t bytes) {
    return check_status(yuuka_memcpy_h2d(b.buf, data, bytes), "h2d");
}


inline bool download(const Buffer & b, void * data, uint64_t bytes) {
    return check_status(yuuka_memcpy_d2h(data, b.buf, bytes), "d2h");
}


template <typename T>
inline bool upload_vec(const Buffer & b, const std::vector<T> & data) {
    return upload(b, data.data(), data.size() * sizeof(T));
}


template <typename T>
inline bool download_vec(const Buffer & b, std::vector<T> & data) {
    return download(b, data.data(), data.size() * sizeof(T));
}


inline bool execute(yuuka_plan * plan, yuuka_stream * stream, yuuka_event * event,
             uint32_t position) {
    if (!check_status(yuuka_plan_execute(plan, stream, 0, position, 1, event), "plan execute")) {
        return false;
    }
    return check_status(yuuka_event_wait(event), "event wait");
}


inline std::vector<uint8_t> pack_weights(yuuka_dtype dtype, std::mt19937 & rng, int64_t n_in,
                                  int64_t n_out) {
    std::vector<uint8_t> packed(row_bytes(dtype, n_in) * uint64_t(n_out));
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    for (int64_t row = 0; row < n_out; ++row) {
        uint8_t * dst = packed.data() + row * row_bytes(dtype, n_in);
        if (dtype == YUUKA_DTYPE_F32) {
            for (int64_t i = 0; i < n_in; ++i) {
                const float v = dist(rng);
                std::memcpy(dst + i * 4, &v, 4);
            }
        } else if (dtype == YUUKA_DTYPE_F16) {
            for (int64_t i = 0; i < n_in; ++i) {
                put_half(dst + i * 2, dist(rng));
            }
        } else if (dtype == YUUKA_DTYPE_BF16) {
            for (int64_t i = 0; i < n_in; ++i) {
                put_bf16(dst + i * 2, dist(rng));
            }
        } else if (dtype == YUUKA_DTYPE_Q4_0) {
            for (int64_t b = 0; b < n_in / 32; ++b) {
                put_half(dst + b * 18, 0.01f);
                for (int i = 0; i < 16; ++i) dst[b * 18 + 2 + i] = uint8_t(rng() & 0xff);
            }
        } else if (dtype == YUUKA_DTYPE_IQ4_NL) {
            for (int64_t b = 0; b < n_in / 32; ++b) {
                put_half(dst + b * 18, 0.0005f + 0.0002f * (rng() % 7));
                for (int i = 0; i < 16; ++i) dst[b * 18 + 2 + i] = uint8_t(rng() & 0xff);
            }
        } else if (dtype == YUUKA_DTYPE_IQ4_XS) {
            for (int64_t b = 0; b < n_in / 256; ++b) {
                uint8_t * block = dst + b * 136;
                put_half(block, 0.00005f + 0.00002f * (rng() % 7));
                for (int i = 2; i < 136; ++i) block[i] = uint8_t(rng() & 0xff);
            }
        } else if (dtype == YUUKA_DTYPE_Q5_0) {
            for (int64_t b = 0; b < n_in / 32; ++b) {
                put_half(dst + b * 22, 0.01f);
                for (int i = 0; i < 20; ++i) dst[b * 22 + 2 + i] = uint8_t(rng() & 0xff);
            }
        } else if (dtype == YUUKA_DTYPE_Q8_0) {
            for (int64_t b = 0; b < n_in / 32; ++b) {
                put_half(dst + b * 34, 0.01f);
                for (int i = 0; i < 32; ++i) {
                    dst[b * 34 + 2 + i] = uint8_t(int8_t(std::uniform_int_distribution<int>(-127, 127)(rng)));
                }
            }
        } else if (dtype == YUUKA_DTYPE_Q4_K) {
            for (int64_t b = 0; b < n_in / 256; ++b) {
                uint8_t * blk = dst + b * 144;
                put_half(blk, 0.002f);
                put_half(blk + 2, 0.001f);
                for (int i = 0; i < 12; ++i) blk[4 + i] = uint8_t(rng() & 0xff);
                for (int i = 0; i < 128; ++i) blk[16 + i] = uint8_t(rng() & 0xff);
            }
        } else if (dtype == YUUKA_DTYPE_Q5_K) {
            for (int64_t b = 0; b < n_in / 256; ++b) {
                uint8_t * blk = dst + b * 176;
                put_half(blk, 0.002f);
                put_half(blk + 2, 0.001f);
                for (int i = 0; i < 12; ++i) blk[4 + i] = uint8_t(rng() & 0xff);
                for (int i = 0; i < 160; ++i) blk[16 + i] = uint8_t(rng() & 0xff);
            }
        } else if (dtype == YUUKA_DTYPE_Q6_K) {
            for (int64_t b = 0; b < n_in / 256; ++b) {
                uint8_t * blk = dst + b * 210;
                for (int i = 0; i < 192; ++i) blk[i] = uint8_t(rng() & 0xff);
                for (int i = 0; i < 16; ++i) blk[192 + i] = uint8_t(int8_t(std::uniform_int_distribution<int>(-10, 10)(rng)));
                put_half(blk + 208, 0.002f);
            }
        }
    }
    return packed;
}


// The short K-quant WMMA path rounds both operands to FP16 before
// accumulation. The rounded oracle isolates the kernel from the expected
// FP16 approximation, which the SwiGLU product can amplify.
inline float dot_rounded_kquant(yuuka_dtype dtype, const uint8_t * row, const float * x,
                          int64_t n_in) {
    double sum = 0.0;
    for (int64_t k = 0; k < n_in; ++k) {
        const float w = static_cast<float>(static_cast<_Float16>(dequant_ref_value(dtype, row, k)));
        const float a = static_cast<float>(static_cast<_Float16>(x[k]));
        sum += double(a) * w;
    }
    return static_cast<float>(sum);
}


// compare_gemm checks a GEMM result against the CPU dot-product reference at
// the documented tolerance.
inline bool compare_gemm(const char * name, const std::vector<uint8_t> & packed,
                  const std::vector<float> & x, const std::vector<float> & got,
                  yuuka_dtype dtype, int64_t n_in, int64_t n_out, int64_t rows,
                  bool fp16_oracle = false) {
    const DotFn dot = dot_for(dtype);
    if (dot == nullptr) {
        return true;
    }
    const uint64_t rb = row_bytes(dtype, n_in);
    double max_abs = 0.0;
    bool ok = true;
    const double tolerance = fp16_oracle ? 1e-3 : dtype == YUUKA_DTYPE_IQ4_NL ? 2e-3 : 2e-2;
    for (int64_t row = 0; row < rows && ok; ++row) {
        for (int64_t col = 0; col < n_out; ++col) {
            const uint8_t * wrow = packed.data() + col * rb;
            const float * xrow = x.data() + row * n_in;
            const float expected = fp16_oracle ? dot_rounded_kquant(dtype, wrow, xrow, n_in)
                                               : dot(wrow, xrow, n_in);
            const float value = got[size_t(row * n_out + col)];
            const double diff = std::fabs(double(value) - double(expected));
            max_abs = std::max(max_abs, diff);
            const double limit = dtype == YUUKA_DTYPE_IQ4_XS
                ? 2e-3 : tolerance * (1.0 + std::fabs(double(expected)));
            if (!std::isfinite(diff) || diff > limit) {
                std::fprintf(stderr, "%s [%lld,%lld]: got %.6f expected %.6f\n",
                             name, static_cast<long long>(row),
                             static_cast<long long>(col), value, expected);
                ok = false;
                break;
            }
        }
    }
    std::printf("%s: %s (max abs %.3g)\n", name, ok ? "ok" : "FAILED", max_abs);
    return ok;
}


constexpr float kGemmSentinel = -12345.0f;


template <typename Launch>
inline bool check_gemm_partial_output(Buffer & out, size_t valid,
                               std::vector<float> & got, Launch launch) {
    const std::vector<float> initial(got.size(), kGemmSentinel);
    std::vector<float> repeated(got.size());
    if (!upload_vec(out, initial) || !launch() || !download_vec(out, got) ||
        !upload_vec(out, initial) || !launch() || !download_vec(out, repeated)) {
        return false;
    }
    if (std::memcmp(got.data(), repeated.data(), got.size() * sizeof(float)) != 0 ||
        !std::all_of(got.begin() + valid, got.end(), [](float v) { return v == kGemmSentinel; })) {
        std::fprintf(stderr, "WMMA output changed between runs or wrote past the last row\n");
        return false;
    }
    return true;
}


inline bool test_gemm(yuuka_device * device, yuuka_stream * stream, yuuka_event * event,
               yuuka_dtype dtype, const char * name, int64_t n_in, int64_t n_out,
               int64_t rows, std::mt19937 & rng, bool fp16_oracle = false) {
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> x(size_t(n_in * rows));
    for (float & v : x) v = dist(rng);
    std::vector<uint8_t> packed = pack_weights(dtype, rng, n_in, n_out);
    std::vector<float> got(size_t(n_out * (rows + 64)));
    Buffer wb, xb, ob;
    bool ok = alloc(device, wb, packed.size()) && alloc(device, xb, x.size() * 4) &&
              alloc(device, ob, got.size() * sizeof(float)) &&
              upload(wb, packed.data(), packed.size()) && upload_vec(xb, x);
    ok = ok && check_gemm_partial_output(ob, size_t(n_out * rows), got, [&]() {
        return check_status(yuuka_gemm_wmma(stream, ob.buf, xb.buf, wb.buf, n_in, n_out, rows,
                                    dtype, event), "gemm wmma") &&
               check_status(yuuka_event_wait(event), "gemm wait");
    });
    if (ok) {
        ok = compare_gemm(name, packed, x, got, dtype, n_in, n_out, rows, fp16_oracle);
    }
    release(ob);
    release(xb);
    release(wb);
    return ok;
}


// check_q8_1 re-derives the Q8_1 quantization on the host and compares it with
// the device output. Q8_1 activations are lossy by design, so the GEMM below is
// checked against the dequantized activations rather than the FP32 source; this
// function is what pins the quantization rule itself, digit for digit.
inline bool check_q8_1(const char * name, const std::vector<float> & x,
                const std::vector<int8_t> & qs, const std::vector<float> & ds,
                int64_t n_in, int64_t rows) {
    bool ok = true;
    int64_t mismatched = 0;
    double max_scale_diff = 0.0;
    double max_sum_diff = 0.0;
    for (int64_t row = 0; row < rows; ++row) {
        for (int64_t block = 0; block < n_in / 32; ++block) {
            const float * src = x.data() + row * n_in + block * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[i]));
            const float d = amax / 127.0f;
            const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
            int sum = 0;
            for (int i = 0; i < 32; ++i) {
                // nearbyint matches the device rintf rounding mode: ties to even.
                const int q = int(std::max(-127.0f,
                                           std::min(127.0f, std::nearbyint(src[i] * inv))));
                sum += q;
                const int8_t got = qs[size_t(row * n_in + block * 32 + i)];
                if (got != int8_t(q)) {
                    ++mismatched;
                }
            }
            const float ds_block = ds[size_t((row * (n_in / 32) + block) * 2)];
            const float ds_sum = ds[size_t((row * (n_in / 32) + block) * 2 + 1)];
            max_scale_diff = std::max(max_scale_diff, double(std::fabs(ds_block - d)));
            max_sum_diff =
                std::max(max_sum_diff, double(std::fabs(ds_sum - d * float(sum))));
        }
    }
    if (mismatched != 0) {
        std::fprintf(stderr, "%s: %lld quantized values differ from the host rule\n",
                     name, static_cast<long long>(mismatched));
        ok = false;
    }
    if (max_scale_diff > 1e-7 || max_sum_diff > 1e-4) {
        std::fprintf(stderr, "%s: q8_1 scale diff %.3g sum diff %.3g\n", name,
                     max_scale_diff, max_sum_diff);
        ok = false;
    }
    return ok;
}


// test_gemm_mmq runs the int8 MMQ route: Q8_1 activation quantization followed
// by the int8 WMMA GEMM. The quantizer is checked exactly, then the GEMM is
// checked against the CPU dot product over the dequantized Q8_1 activations at
// the documented GEMM tolerance.
inline bool test_gemm_mmq(yuuka_device * device, yuuka_stream * stream, yuuka_event * event,
                   yuuka_dtype dtype, const char * name, int64_t n_in, int64_t n_out,
                   int64_t rows, std::mt19937 & rng,
                   bool direct = false, uint32_t tile_j = 64, bool swizzle = false) {
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> x(size_t(n_in * rows));
    for (float & v : x) v = dist(rng);
    std::vector<uint8_t> packed = pack_weights(dtype, rng, n_in, n_out);
    const uint64_t quant_bytes = uint64_t(n_in) * uint64_t(rows);
    const uint64_t scale_bytes = uint64_t(rows) * uint64_t(n_in / 32) * 8;
    Buffer wb, xb, qsb, dsb, ob;
    bool ok = alloc(device, wb, packed.size()) && alloc(device, xb, x.size() * 4) &&
              alloc(device, qsb, quant_bytes) && alloc(device, dsb, scale_bytes) &&
              alloc(device, ob, size_t(n_out * rows) * 4) &&
              upload(wb, packed.data(), packed.size()) && upload_vec(xb, x);
    if (ok) {
        ok = check_status(yuuka_quantize_q8_1(stream, qsb.buf, dsb.buf, xb.buf, n_in, rows,
                                       event), "q8_1 quantize") &&
             check_status(yuuka_event_wait(event), "quantize wait");
    }
    if (ok && (direct || dtype == YUUKA_DTYPE_Q8_0)) {
        yuuka_plan * plan = nullptr;
        ok = check_status(yuuka_plan_create(device, &plan), "mmq policy plan create");
        if (ok) {
            yuuka_op op{};
            op.code = YUUKA_OP_GEMM;
            op.buf[0] = wb.buf;
            op.buf[1] = qsb.buf;
            op.buf[2] = ob.buf;
            op.buf[3] = dsb.buf;
            op.n[0] = n_in;
            op.n[1] = n_out;
            op.n[2] = rows;
            op.n[3] = 1;
            op.u[0] = dtype;
            op.u[1] = YUUKA_GEMM_PATH_MMQ;
            op.u[2] = tile_j;
            op.u[3] = swizzle ? 1 : 0;
            ok = check_status(yuuka_plan_add(plan, &op), "mmq policy plan add") &&
                 execute(plan, stream, event, 0);
        }
        if (plan != nullptr) yuuka_plan_destroy(plan);
    } else if (ok) {
        ok = check_status(yuuka_gemm_mmq(stream, ob.buf, qsb.buf, dsb.buf, wb.buf, n_in,
                                  n_out, rows, dtype, event), "gemm mmq") &&
             check_status(yuuka_event_wait(event), "mmq wait");
    }
    std::vector<float> got(size_t(n_out * rows));
    std::vector<int8_t> qs(static_cast<size_t>(quant_bytes));
    std::vector<float> ds(static_cast<size_t>(scale_bytes / 4));
    ok = ok && download_vec(ob, got) && download_vec(qsb, qs) &&
         download_vec(dsb, ds);
    if (ok && (dtype == YUUKA_DTYPE_IQ4_NL || dtype == YUUKA_DTYPE_IQ4_XS)) {
        yuuka_plan * plan = nullptr;
        yuuka_op op{};
        op.code = YUUKA_OP_GEMM;
        op.buf[0] = wb.buf;
        op.buf[1] = qsb.buf;
        op.buf[2] = ob.buf;
        op.buf[3] = dsb.buf;
        op.n[0] = n_in;
        op.n[1] = n_out;
        op.n[2] = rows;
        op.n[3] = 0;
        op.u[0] = dtype;
        op.u[1] = YUUKA_GEMM_PATH_MMQ;
        op.u[2] = 64;
        op.u[3] = 0;
        std::vector<float> planned(got.size(), -12345.0f);
        ok = check_status(yuuka_plan_create(device, &plan), "create IQ4 MMQ plan") &&
             check_status(yuuka_plan_add(plan, &op), "add IQ4 MMQ") &&
             upload_vec(ob, planned) && execute(plan, stream, event, 0) &&
             download_vec(ob, planned) && planned == got;
        if (!ok) std::fprintf(stderr, "%s plan and direct results differ\n", name);
        yuuka_plan_destroy(plan);
    }
    if (ok) {
        ok = check_q8_1(name, x, qs, ds, n_in, rows);
    }
    if (ok) {
        // Dequantize the activations exactly as the kernel reads them.
        std::vector<float> xq(x.size());
        for (int64_t row = 0; row < rows; ++row) {
            for (int64_t block = 0; block < n_in / 32; ++block) {
                const float d = ds[size_t((row * (n_in / 32) + block) * 2)];
                for (int i = 0; i < 32; ++i) {
                    const int64_t index = row * n_in + block * 32 + i;
                    xq[size_t(index)] = d * float(qs[size_t(index)]);
                }
            }
        }
        ok = compare_gemm(name, packed, xq, got, dtype, n_in, n_out, rows);
    }
    release(ob);
    release(dsb);
    release(qsb);
    release(xb);
    release(wb);
    return ok;
}


inline uint16_t bf16_bits(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

} // namespace
