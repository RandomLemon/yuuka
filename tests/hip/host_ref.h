#pragma once

/* Host reference helpers shared by the native tests and benchmarks.
 *
 * Everything here is a CPU re-statement of a device format or of a kernel
 * rule; it is the oracle the GPU results are validated against. The
 * implementations are the ones the tests already carried, so moving them here
 * changes no expected value.
 *
 * The functions are written against the ABI dtype numbering rather than the
 * `yuuka_dtype` enum so a call site can pass either the enum or a `uint32_t`
 * plan dtype without a cast.
 */

#include "yuuka_hip.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace yuuka_ref {

// half_to_float decodes one IEEE binary16 value and preserves NaN: an exponent
// of all ones with a nonzero mantissa becomes a float NaN, not an infinity.
// This is the pinned oracle for the native tests (see host_ref_test.cpp); the
// tests used to carry a second variant that mapped NaN to +-Inf.
inline float half_to_float(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x03ff;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3ff;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 0x1f) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// float_to_half rounds to nearest even, includes the FP16 range, subnormal and
// NaN cases, and saturates to infinity above the largest finite value. This is
// the IEEE behavior the device's __float2half applies, so a test can compare a
// kernel's F16 output against the FP32 rows it was rounded from.
inline uint16_t float_to_half(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t magnitude = bits & 0x7FFFFFFFu;
    if (magnitude >= 0x7F800000u) {
        return uint16_t(sign | 0x7C00u | (magnitude > 0x7F800000u ? 0x200u : 0u));
    }
    int32_t exponent = int32_t((bits >> 23) & 0xFF) - 127;
    const uint32_t mantissa = bits & 0x7FFFFFu;
    if (exponent > 15) {
        return uint16_t(sign | 0x7C00u);
    }
    if (exponent < -25) {
        return uint16_t(sign);
    }
    if (exponent < -14) {
        const uint32_t shift = uint32_t(-exponent - 14) + 13;
        const uint32_t full = mantissa | 0x800000u;
        uint32_t q = full >> shift;
        const uint32_t rem = full & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (q & 1u) != 0)) ++q;
        return uint16_t(sign | q);
    }
    uint32_t q = mantissa >> 13;
    const uint32_t rem = mantissa & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u) != 0)) ++q;
    if (q == 0x400u) {
        q = 0;
        ++exponent;
    }
    return exponent > 15 ? uint16_t(sign | 0x7C00u)
                         : uint16_t(sign | (uint32_t(exponent + 15) << 10) | q);
}

// put_half stores one FP16 value in the little-endian byte order the packed
// weight and activation buffers use.
inline void put_half(uint8_t * dst, float value) {
    const uint16_t half = float_to_half(value);
    dst[0] = uint8_t(half & 0xff);
    dst[1] = uint8_t(half >> 8);
}

// put_bf16 stores the round-to-nearest-even BF16 image of one FP32 value.
inline void put_bf16(uint8_t * dst, float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, 4);
    const uint16_t truncated = uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
    std::memcpy(dst, &truncated, 2);
}

inline float unpack_bf16(uint16_t packed) {
    const uint32_t bits = uint32_t(packed) << 16;
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = uint8_t((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = uint8_t((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// block_bytes returns the packed byte size of one codebook block. Unknown
// dtypes, including the dtypes that are not packed in fixed blocks, return 0.
inline uint64_t block_bytes(uint32_t dtype) {
    switch (dtype) {
    case YUUKA_DTYPE_Q4_0:
    case YUUKA_DTYPE_IQ4_NL:
        return 18;
    case YUUKA_DTYPE_Q5_0:
        return 22;
    case YUUKA_DTYPE_Q8_0:
        return 34;
    case YUUKA_DTYPE_Q4_K:
        return 144;
    case YUUKA_DTYPE_Q5_K:
        return 176;
    case YUUKA_DTYPE_Q6_K:
        return 210;
    case YUUKA_DTYPE_IQ4_XS:
        return 136;
    case YUUKA_DTYPE_IQ2_XXS:
        return 66;
    case YUUKA_DTYPE_IQ2_S:
        return 82;
    case YUUKA_DTYPE_IQ3_S:
        return 110;
    case YUUKA_DTYPE_IQ3_XXS:
        return 98;
    case YUUKA_DTYPE_Q2_0:
        return 18;
    default:
        return 0;
    }
}

// block_values returns the number of values one codebook block holds.
inline int64_t block_values(uint32_t dtype) {
    switch (dtype) {
    case YUUKA_DTYPE_Q4_0:
    case YUUKA_DTYPE_Q5_0:
    case YUUKA_DTYPE_Q8_0:
    case YUUKA_DTYPE_IQ4_NL:
        return 32;
    case YUUKA_DTYPE_Q2_0:
        return 64;
    default:
        return 256;
    }
}

// row_bytes returns the packed byte stride of one weight row. Unknown dtypes
// return 0, which the benchmark shapes use to skip an unsupported cell.
inline uint64_t row_bytes(uint32_t dtype, int64_t n_in) {
    switch (dtype) {
    case YUUKA_DTYPE_F32:
        return uint64_t(n_in) * 4;
    case YUUKA_DTYPE_F16:
    case YUUKA_DTYPE_BF16:
        return uint64_t(n_in) * 2;
    case YUUKA_DTYPE_Q4_0:
    case YUUKA_DTYPE_IQ4_NL:
        return uint64_t(n_in / 32) * 18;
    case YUUKA_DTYPE_Q5_0:
        return uint64_t(n_in / 32) * 22;
    case YUUKA_DTYPE_Q8_0:
        return uint64_t(n_in / 32) * 34;
    case YUUKA_DTYPE_Q4_K:
        return uint64_t(n_in / 256) * 144;
    case YUUKA_DTYPE_Q5_K:
        return uint64_t(n_in / 256) * 176;
    case YUUKA_DTYPE_Q6_K:
        return uint64_t(n_in / 256) * 210;
    case YUUKA_DTYPE_IQ4_XS:
        return uint64_t(n_in / 256) * 136;
    case YUUKA_DTYPE_IQ2_XXS:
        return uint64_t(n_in / 256) * 66;
    case YUUKA_DTYPE_IQ2_S:
        return uint64_t(n_in / 256) * 82;
    case YUUKA_DTYPE_IQ3_S:
        return uint64_t(n_in / 256) * 110;
    case YUUKA_DTYPE_IQ3_XXS:
        return uint64_t(n_in / 256) * 98;
    case YUUKA_DTYPE_Q2_0:
        return uint64_t(n_in / 64) * 18;
    default:
        return 0;
    }
}

// dequant_ref_value restates the format arithmetic of one packed value. The
// K-quant and Q8_0 layouts are the ones the MoE and dequant tests generate.
inline float dequant_ref_value(uint32_t dtype, const uint8_t * row, int64_t index) {
    if (dtype == YUUKA_DTYPE_Q4_K) {
        const uint8_t * blk = row + (index / 256) * 144;
        const float d = half_to_float(uint16_t(blk[0] | (blk[1] << 8)));
        const float dm = half_to_float(uint16_t(blk[2] | (blk[3] << 8)));
        const int sub = int((index % 256) / 32);
        const int within = int(index & 31);
        uint8_t sc = 0;
        uint8_t m = 0;
        get_scale_min_k4(sub, blk + 4, sc, m);
        const uint8_t qs = blk[16 + (sub / 2) * 32 + within];
        const int q = (sub & 1) ? (qs >> 4) : (qs & 0xF);
        return d * float(sc) * float(q) - dm * float(m);
    }
    if (dtype == YUUKA_DTYPE_Q5_K) {
        const uint8_t * blk = row + (index / 256) * 176;
        const float d = half_to_float(uint16_t(blk[0] | (blk[1] << 8)));
        const float dm = half_to_float(uint16_t(blk[2] | (blk[3] << 8)));
        const int sub = int((index % 256) / 32);
        const int within = int(index & 31);
        uint8_t sc = 0;
        uint8_t m = 0;
        get_scale_min_k4(sub, blk + 4, sc, m);
        const uint8_t ql = blk[48 + (sub / 2) * 32 + within];
        int q = (sub & 1) ? (ql >> 4) : (ql & 0xF);
        if (blk[16 + within] & (1u << sub)) q += 16;
        return d * float(sc) * float(q) - dm * float(m);
    }
    if (dtype == YUUKA_DTYPE_Q6_K) {
        const uint8_t * blk = row + (index / 256) * 210;
        const int n = int((index % 256) / 128);
        const int l = int(index & 127);
        const uint8_t * ql = blk + n * 64;
        const uint8_t * qh = blk + 128 + n * 32;
        const int8_t * scales = reinterpret_cast<const int8_t *>(blk + 192);
        const float d = half_to_float(uint16_t(blk[208] | (blk[209] << 8)));
        int q = 0;
        int sidx = 0;
        if (l < 32) {
            q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
            sidx = l / 16;
        } else if (l < 64) {
            q = (ql[l] & 0xF) | (((qh[l - 32] >> 2) & 3) << 4);
            sidx = (l - 32) / 16 + 2;
        } else if (l < 96) {
            q = (ql[l - 64] >> 4) | (((qh[l - 64] >> 4) & 3) << 4);
            sidx = (l - 64) / 16 + 4;
        } else {
            q = (ql[l - 64] >> 4) | (((qh[l - 96] >> 6) & 3) << 4);
            sidx = (l - 96) / 16 + 6;
        }
        return d * float(scales[n * 8 + sidx]) * float(q - 32);
    }
    const uint8_t * blk = row + (index / 32) * 34;
    const float d = half_to_float(uint16_t(blk[0] | (blk[1] << 8)));
    return d * float(int8_t(blk[2 + (index & 31)]));
}

// quantize_q8_1_host reproduces the device Q8_1 quantizer for a matrix of whole
// 32-value blocks: the scale is amax/127 and each value becomes digit * scale.
inline std::vector<float> quantize_q8_1_host(const std::vector<float> & x) {
    std::vector<float> out(x.size());
    for (size_t base = 0; base + 32 <= x.size(); base += 32) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            amax = std::fmax(amax, std::fabs(x[base + i]));
        }
        const float scale = amax / 127.0f;
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float digit =
                std::fmax(-127.0f, std::fmin(127.0f, std::rint(x[base + i] * inv)));
            out[base + i] = digit * scale;
        }
    }
    return out;
}

// fill_packed_kquant fills a packed K-quant or Q8_0 matrix with random digits
// and the fixed per-block scale the F16 MoE tests decode against.
inline void fill_packed_kquant(std::vector<uint8_t> & data, uint32_t dtype,
                               std::mt19937 & rng) {
    const uint64_t bytes = block_bytes(dtype);
    for (uint64_t off = 0; off + bytes <= data.size(); off += bytes) {
        uint8_t * blk = data.data() + off;
        for (uint64_t i = 0; i < bytes; ++i) blk[i] = uint8_t(rng() & 0xFF);
        if (dtype == YUUKA_DTYPE_Q4_K || dtype == YUUKA_DTYPE_Q5_K) {
            put_half(blk, 0.0002f);
            put_half(blk + 2, 0.0001f);
        } else if (dtype == YUUKA_DTYPE_Q6_K) {
            for (int i = 0; i < 16; ++i) blk[192 + i] = uint8_t(rng() & 0x0F);
            put_half(blk + 208, 0.0002f);
        } else {
            put_half(blk, 0.0005f);
        }
    }
}

inline float dot_f32(const uint8_t * row, const float * x, int64_t n) {
    const float * w = reinterpret_cast<const float *>(row);
    float sum = 0;
    for (int64_t i = 0; i < n; ++i) {
        sum += x[i] * w[i];
    }
    return sum;
}

inline float dot_f16(const uint8_t * row, const float * x, int64_t n) {
    float sum = 0;
    for (int64_t i = 0; i < n; ++i) {
        sum += x[i] * half_to_float(uint16_t(row[i * 2] | (row[i * 2 + 1] << 8)));
    }
    return sum;
}

inline float dot_q4_0(const uint8_t * row, const float * x, int64_t n) {
    float sum = 0;
    for (int64_t block = 0; block < n / 32; ++block) {
        const uint8_t * blk = row + block * 18;
        const float d = half_to_float(uint16_t(blk[0] | (blk[1] << 8)));
        for (int l = 0; l < 16; ++l) {
            sum += x[block * 32 + l] * d * float((blk[2 + l] & 0xF) - 8);
            sum += x[block * 32 + l + 16] * d * float((blk[2 + l] >> 4) - 8);
        }
    }
    return sum;
}

inline float dot_q5_0(const uint8_t * row, const float * x, int64_t n) {
    float sum = 0;
    for (int64_t block = 0; block < n / 32; ++block) {
        const uint8_t * blk = row + block * 22;
        const float d = half_to_float(uint16_t(blk[0] | (blk[1] << 8)));
        const uint32_t qh = uint32_t(blk[2]) | (uint32_t(blk[3]) << 8) |
                            (uint32_t(blk[4]) << 16) | (uint32_t(blk[5]) << 24);
        for (int l = 0; l < 16; ++l) {
            const int xh0 = int(((qh >> l) << 4) & 0x10);
            const int xh1 = int((qh >> (l + 12)) & 0x10);
            const int q0 = int(blk[6 + l] & 0xF) | xh0;
            const int q1 = int(blk[6 + l] >> 4) | xh1;
            sum += x[block * 32 + l] * d * float(q0 - 16);
            sum += x[block * 32 + l + 16] * d * float(q1 - 16);
        }
    }
    return sum;
}

inline float dot_q8_0(const uint8_t * row, const float * x, int64_t n) {
    float sum = 0;
    for (int64_t block = 0; block < n / 32; ++block) {
        const uint8_t * blk = row + block * 34;
        const float d = half_to_float(uint16_t(blk[0] | (blk[1] << 8)));
        for (int l = 0; l < 32; ++l) {
            sum += x[block * 32 + l] * d * int8_t(blk[2 + l]);
        }
    }
    return sum;
}

inline float dot_q4_k(const uint8_t * row, const float * x, int64_t n) {
    float sum = 0;
    for (int64_t block = 0; block < n / 256; ++block) {
        const uint8_t * blk = row + block * 144;
        const float d = half_to_float(uint16_t(blk[0] | (blk[1] << 8)));
        const float dm = half_to_float(uint16_t(blk[2] | (blk[3] << 8)));
        const uint8_t * scales = blk + 4;
        const uint8_t * qs = blk + 16;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t s0, m0, s1, m1;
            get_scale_min_k4(is, scales, s0, m0);
            get_scale_min_k4(is + 1, scales, s1, m1);
            const float d1 = d * s0, min1 = dm * m0;
            const float d2 = d * s1, min2 = dm * m1;
            for (int l = 0; l < 32; ++l) {
                sum += x[block * 256 + j + l] * (d1 * (qs[l] & 0xF) - min1);
                sum += x[block * 256 + j + 32 + l] * (d2 * (qs[l] >> 4) - min2);
            }
            qs += 32;
            is += 2;
        }
    }
    return sum;
}

inline float dot_q5_k(const uint8_t * row, const float * x, int64_t n) {
    float sum = 0;
    for (int64_t block = 0; block < n / 256; ++block) {
        const uint8_t * blk = row + block * 176;
        const float d = half_to_float(uint16_t(blk[0] | (blk[1] << 8)));
        const float dm = half_to_float(uint16_t(blk[2] | (blk[3] << 8)));
        const uint8_t * scales = blk + 4;
        const uint8_t * qh = blk + 16;
        const uint8_t * ql = blk + 48;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t s0, m0, s1, m1;
            get_scale_min_k4(is, scales, s0, m0);
            get_scale_min_k4(is + 1, scales, s1, m1);
            const float d1 = d * s0, min1 = dm * m0;
            const float d2 = d * s1, min2 = dm * m1;
            const int g = j / 64;
            for (int l = 0; l < 32; ++l) {
                int q0 = ql[l] & 0xF;
                if (qh[l] & (1u << (2 * g))) q0 += 16;
                int q1 = ql[l] >> 4;
                if (qh[l] & (1u << (2 * g + 1))) q1 += 16;
                sum += x[block * 256 + j + l] * (d1 * q0 - min1);
                sum += x[block * 256 + j + 32 + l] * (d2 * q1 - min2);
            }
            ql += 32;
            is += 2;
        }
    }
    return sum;
}

inline float dot_q6_k(const uint8_t * row, const float * x, int64_t n) {
    float sum = 0;
    for (int64_t block = 0; block < n / 256; ++block) {
        const uint8_t * blk = row + block * 210;
        const uint8_t * ql = blk;
        const uint8_t * qh = blk + 128;
        const int8_t * sc = reinterpret_cast<const int8_t *>(blk + 192);
        const float d = half_to_float(uint16_t(blk[208] | (blk[209] << 8)));
        for (int half = 0; half < 2; ++half) {
            const uint8_t * qlN = ql + half * 64;
            const uint8_t * qhN = qh + half * 32;
            const int8_t * scN = sc + half * 8;
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = int8_t((qlN[l] & 0xF) | (((qhN[l] >> 0) & 3) << 4)) - 32;
                const int q2 = int8_t((qlN[l + 32] & 0xF) | (((qhN[l] >> 2) & 3) << 4)) - 32;
                const int q3 = int8_t((qlN[l] >> 4) | (((qhN[l] >> 4) & 3) << 4)) - 32;
                const int q4 = int8_t((qlN[l + 32] >> 4) | (((qhN[l] >> 6) & 3) << 4)) - 32;
                sum += x[block * 256 + half * 128 + l] * d * scN[is + 0] * q1;
                sum += x[block * 256 + half * 128 + l + 32] * d * scN[is + 2] * q2;
                sum += x[block * 256 + half * 128 + l + 64] * d * scN[is + 4] * q3;
                sum += x[block * 256 + half * 128 + l + 96] * d * scN[is + 6] * q4;
            }
        }
    }
    return sum;
}

// from_hex parses the hex-pinned IQ reference blocks the tests carry.
inline std::vector<uint8_t> from_hex(const char * text) {
    auto nibble = [](char c) -> uint8_t {
        if (c >= '0' && c <= '9') return uint8_t(c - '0');
        return uint8_t((c | 0x20) - 'a' + 10);
    };
    std::vector<uint8_t> out;
    for (const char * p = text; p[0] != '\0' && p[1] != '\0'; p += 2) {
        out.push_back(uint8_t((nibble(p[0]) << 4) | nibble(p[1])));
    }
    return out;
}

// worst_diff returns the largest absolute difference and the largest reference
// magnitude, so a failure reports the scale the tolerance acts on.
inline void worst_diff(const std::vector<float> & got, const std::vector<float> & want,
                       float & worst, float & magnitude) {
    worst = 0.0f;
    magnitude = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        worst = std::fmax(worst, std::fabs(got[i] - want[i]));
        magnitude = std::fmax(magnitude, std::fabs(want[i]));
    }
}

} // namespace yuuka_ref
