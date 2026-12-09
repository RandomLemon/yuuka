// Pins the host reference helpers the other native tests use as their oracle.
//
// The FP16 decoder used to exist in two variants: one mapped a NaN payload to
// an infinity and one preserved it. The tests now share the NaN-preserving
// form (open question 10 of the structural optimization plan), so this test
// states that behavior explicitly instead of leaving it implicit in nine
// copies.

#include "host_ref.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace yuuka_ref;

namespace {

int check(bool condition, const char * what, int line) {
    if (!condition) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, what);
        return 1;
    }
    return 0;
}

} // namespace

int main() {
    // A NaN payload decodes to a float NaN and keeps the sign. This is the
    // behavior the tests now share; the old variant returned -Inf/+Inf here.
    for (uint16_t bits : {uint16_t(0x7C01), uint16_t(0x7E00), uint16_t(0x7FFF),
                          uint16_t(0xFC01), uint16_t(0xFE00)}) {
        const float value = half_to_float(bits);
        if (check(std::isnan(value), "half_to_float preserves NaN", __LINE__) != 0) {
            return 1;
        }
        if (check(std::signbit(value) == ((bits & 0x8000u) != 0),
                  "half_to_float keeps the NaN sign", __LINE__) != 0) {
            return 1;
        }
    }
    if (check(std::isinf(half_to_float(0x7C00)) && half_to_float(0x7C00) > 0.0f,
              "half_to_float keeps +Inf", __LINE__) != 0) {
        return 1;
    }
    if (check(std::isinf(half_to_float(0xFC00)) && half_to_float(0xFC00) < 0.0f,
              "half_to_float keeps -Inf", __LINE__) != 0) {
        return 1;
    }

    // Every non-NaN bit pattern round-trips exactly, including subnormals and
    // both zeros. The encoder saturates a NaN to the matching infinity, which
    // is the FP16 range rule it already applied to every out-of-range value, and
    // a NaN is written back as the quiet NaN of the same sign.
    for (uint32_t raw = 0; raw <= 0xFFFFu; ++raw) {
        const uint16_t bits = uint16_t(raw);
        const uint16_t back = float_to_half(half_to_float(bits));
        if ((bits & 0x7C00u) == 0x7C00u && (bits & 0x03FFu) != 0) {
            // The encoder quiets a NaN instead of preserving its payload.
            const uint16_t expected = uint16_t((bits & 0x8000u) | 0x7E00u);
            if (back != expected) {
                std::fprintf(stderr, "NaN 0x%04x encoded to 0x%04x\n", bits, back);
                return 1;
            }
            continue;
        }
        if (back != bits) {
            std::fprintf(stderr, "0x%04x round-tripped to 0x%04x\n", bits, back);
            return 1;
        }
    }

    // put_half writes the little-endian image of float_to_half.
    for (float value : {0.0f, -0.0f, 1.0f, -2.5f, 65504.0f, 1.0e-5f, 3.0e-8f}) {
        uint8_t bytes[2] = {0xAA, 0xAA};
        put_half(bytes, value);
        const uint16_t expected = float_to_half(value);
        if (check(bytes[0] == uint8_t(expected & 0xFF) && bytes[1] == uint8_t(expected >> 8),
                  "put_half stores the little-endian half", __LINE__) != 0) {
            return 1;
        }
        if (check(half_to_float(uint16_t(bytes[0] | (bytes[1] << 8))) ==
                      half_to_float(expected),
                  "put_half matches the shared conversion", __LINE__) != 0) {
            return 1;
        }
    }

    // put_bf16 and unpack_bf16 are inverses.
    for (float value : {0.0f, -0.0f, 1.0f, -2.5f, 12345.0f, 1.0e-30f}) {
        uint8_t bytes[2] = {0, 0};
        put_bf16(bytes, value);
        const uint16_t packed = uint16_t(bytes[0] | (bytes[1] << 8));
        uint32_t bits = 0;
        std::memcpy(&bits, &value, 4);
        const uint16_t truncated = uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
        const uint32_t wide = uint32_t(truncated) << 16;
        float expect = 0.0f;
        std::memcpy(&expect, &wide, 4);
        if (check(unpack_bf16(packed) == expect, "BF16 round-trip", __LINE__) != 0) {
            return 1;
        }
    }

    // The layout helpers agree: one row is exactly its whole blocks.
    if (check(row_bytes(YUUKA_DTYPE_Q4_K, 256) == block_bytes(YUUKA_DTYPE_Q4_K),
              "Q4_K row of one block", __LINE__) != 0 ||
        check(row_bytes(YUUKA_DTYPE_Q5_K, 256) == block_bytes(YUUKA_DTYPE_Q5_K),
              "Q5_K row of one block", __LINE__) != 0 ||
        check(row_bytes(YUUKA_DTYPE_Q6_K, 256) == block_bytes(YUUKA_DTYPE_Q6_K),
              "Q6_K row of one block", __LINE__) != 0 ||
        check(row_bytes(YUUKA_DTYPE_Q8_0, 32) == block_bytes(YUUKA_DTYPE_Q8_0),
              "Q8_0 row of one block", __LINE__) != 0 ||
        check(row_bytes(YUUKA_DTYPE_F16, 100) == 200, "F16 row bytes", __LINE__) != 0 ||
        check(row_bytes(YUUKA_DTYPE_F32, 100) == 400, "F32 row bytes", __LINE__) != 0 ||
        check(row_bytes(YUUKA_DTYPE_IQ2_XXS, 256) == block_bytes(YUUKA_DTYPE_IQ2_XXS),
              "IQ2_XXS row of one block", __LINE__) != 0 ||
        check(block_values(YUUKA_DTYPE_Q8_0) == 32 && block_values(YUUKA_DTYPE_Q4_K) == 256,
              "block values", __LINE__) != 0) {
        return 1;
    }
    if (check(row_bytes(YUUKA_DTYPE_Q2_0, 64) == 18, "Q2_0 row of one block", __LINE__) != 0) {
        return 1;
    }

    // The Q8_1 host quantizer is exact on a constant block: amax/127 digits.
    const std::vector<float> constant(32, 3.0f);
    const std::vector<float> quantized = quantize_q8_1_host(constant);
    if (check(quantized.size() == 32, "quantize size", __LINE__) != 0 ||
        check(quantized[0] == 3.0f, "quantize constant block", __LINE__) != 0) {
        return 1;
    }

    std::printf("host reference: NaN behavior and layout helpers pinned: pass\n");
    return 0;
}
