// Shared reference blocks for the IQ dequantization and MoE tests.
//
// These are the first IQ2_XXS, IQ3_S, and IQ2_S blocks of
// Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf, pinned against ggml by
// tensor/quant_test.go. The native IQ tests decode the same bytes, and the Go
// test reads this header, so all three copies cannot drift.

#pragma once

#include <cstring>

struct IQReferenceBlock {
    const char * name;
    const char * hex;
};

inline constexpr IQReferenceBlock kIQReferenceBlocks[] = {
    {"IQ2_XXS",
     "2f0c070067cad0a4b8adba52aa0456f20f7b013a0c004f7332f58f6651311d43d68b23eba5d2"
     "ece74da21c8c5623474cc08e59d71e0d6377b69c22ec15786a8338bb"},
    {"IQ3_S",
     "76051fd85942b4e46e38b10d380fbc2ca7c5c61373867fed8a59c099a3df55e617fe8e574dd8"
     "282e7e8d3f9c002844e737e27987199ddc6f21c6d1f4a1213f94106899a002a7dd78845721b9"
     "846cec02ee3f5e044832ff7cabb771788225979696dd19b7214cf9b6a9638b8a999f"},
    {"IQ2_S",
     "57099f38722503000d3a00c3f51de39e4c4a0e193e06d87f1b3f001d4f7f4900b602489e7a4b"
     "8a3a5ea690784a9e256b50e3007be615268e7d57c371164b0f34398a00c024c1000d70b0999b"
     "a959fb9c8ee7"},
};

// iq_reference_block returns the hex-encoded reference block for name, or
// nullptr when the name is not part of the shared fixture.
inline const char * iq_reference_block(const char * name) {
    for (const auto & block : kIQReferenceBlocks) {
        if (std::strcmp(block.name, name) == 0) {
            return block.hex;
        }
    }
    return nullptr;
}
