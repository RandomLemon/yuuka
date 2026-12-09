#pragma once

/* Host and device helpers shared by the one-shot BF16 prototype gates.
 *
 * These are the bounded prototype binaries that compare a candidate route
 * against a frozen real layer; they are not part of the runtime. Both gates
 * need the same tensor reader and the same BF16 staging helpers, so they live
 * here instead of being copied into each file.
 */

#include "common.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>

// Thread count of the prototype activation-cast kernel.
constexpr int kBenchCastThreads = 256;

// bf16_tile_offset maps a (row, span) pair to the 16-byte-grouped BF16 tile
// layout the prototype WMMA tiles use.
template <int TileRows>
__device__ __forceinline__ int bf16_tile_offset(int row, int span) {
    return span * TileRows + (row ^ span);
}

__device__ __forceinline__ uint4 pack_bf16x8(float4 lo, float4 hi) {
    const uint2 a = pack_bf16x4(lo);
    const uint2 b = pack_bf16x4(hi);
    return make_uint4(a.x, a.y, b.x, b.y);
}

#if defined(__gfx1151__)
using BF16Operand = short __attribute__((ext_vector_type(16)));
using BF16Accum = float __attribute__((ext_vector_type(8)));
using BF16Words = uint32_t __attribute__((ext_vector_type(8)));

// load_bf16_operand loads one WMMA B operand row pair from the 16-byte-grouped
// BF16 activation tile.
template <int TileRows>
__device__ __forceinline__ BF16Operand load_bf16_operand(
    const uint4 * tile, int row, int k16, int half_wave) {
    const uint4 a = tile[bf16_tile_offset<TileRows>(row, 2 * k16 + half_wave)];
    const uint4 b = tile[bf16_tile_offset<TileRows>(row, 2 * k16 + (half_wave ^ 1))];
    const BF16Words words{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(BF16Operand, words);
}
#endif

// cast_f32_to_bf16_vec4_proto converts whole vectors of FP32 activations to
// BF16 through the same round-to-nearest pack the production cast uses.
__global__ void cast_f32_to_bf16_vec4_proto(uint2 * dst, const float4 * src, uint64_t n4) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n4; i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = pack_bf16x4(src[i]);
    }
}

inline void launch_cast_f32_to_bf16_proto(void * dst, const float * src, uint64_t n,
                                          hipStream_t stream) {
    const uint64_t n4 = n / 4;
    const unsigned blocks = static_cast<unsigned>(
        std::min<uint64_t>((n4 + kBenchCastThreads - 1) / kBenchCastThreads, 65535));
    cast_f32_to_bf16_vec4_proto<<<blocks, kBenchCastThreads, 0, stream>>>(
        static_cast<uint2 *>(dst), reinterpret_cast<const float4 *>(src), n4);
}

// resolve_shard_path turns the first shard of a GGUF split into the requested
// shard name.
inline std::string resolve_shard_path(const std::string & first_shard, int shard_idx) {
    if (shard_idx == 0) return first_shard;
    const size_t pos = first_shard.find("-00001-of-");
    if (pos == std::string::npos) {
        std::fprintf(stderr, "cannot resolve shard %d from %s\n", shard_idx, first_shard.c_str());
        std::exit(1);
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "-%05d-of-", shard_idx + 1);
    return first_shard.substr(0, pos) + buf + first_shard.substr(pos + 10);
}

// pread_tensor reads a byte range of one GGUF shard.
inline std::vector<uint8_t> pread_tensor(const std::string & path, uint64_t offset,
                                         uint64_t bytes) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::fprintf(stderr, "cannot open GGUF shard %s\n", path.c_str());
        std::exit(1);
    }
    std::vector<uint8_t> out(bytes);
    uint64_t done = 0;
    while (done < bytes) {
        const ssize_t n =
            ::pread(fd, out.data() + done, bytes - done, static_cast<off_t>(offset + done));
        if (n <= 0) {
            std::fprintf(stderr, "pread failed on %s at %llu\n", path.c_str(),
                         static_cast<unsigned long long>(offset + done));
            ::close(fd);
            std::exit(1);
        }
        done += uint64_t(n);
    }
    ::close(fd);
    return out;
}
