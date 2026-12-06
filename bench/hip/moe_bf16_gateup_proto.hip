// Bench-only prototype gate for the qwen4 IQ4_XS routed gate/up.
//
// Compares the production int8 MMQ gate/up (Q8_1 activations, IQ4_XS weight
// decode, int8 WMMA) with a BF16 variant that decodes IQ4_XS to BF16 with the
// per-32 scale folded in and runs gfx1151 BF16 WMMA. Both sides use the same
// synthetic packed weights, activations, and 16-expert / 32-assignment routing,
// and both include their activation conversion (Q8_1 quantize vs F32 -> BF16
// cast). The kernel time and the agreement of the two outputs decide whether a
// production BF16 route is worth implementing.
//
// This file is not part of the runtime. It links the production launchers from
// moe_mmq.hip and mmq_gemm.hip directly.

#include "common.cuh"
#include "quant.cuh"
#include "yuuka_kernels.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <iterator>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

#define HIP_CHECK(call)                                                          \
    do {                                                                         \
        const hipError_t err__ = (call);                                         \
        if (err__ != hipSuccess) {                                               \
            std::fprintf(stderr, "HIP %s:%d: %s\n", __FILE__, __LINE__,          \
                         hipGetErrorString(err__));                              \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

namespace {

constexpr int kThreads = 256;
[[maybe_unused]] constexpr int kWarps = kThreads / 32;

[[maybe_unused]] constexpr int kG2TileDevice = 16 * 144;

#if defined(__gfx1151__)
// Decodes eight consecutive Q4_K values of row r from a G2 16-row tile. The
// header is loaded once and the eight packed bytes are a contiguous 8-byte
// span inside one 16-byte chunk, so the byte permutation is two v_perm ops.
__device__ __forceinline__ void g2_decode8(
    const uint8_t * tile, int r, int within, float * out) {
    const uint8_t * hdr = tile + r * 16;
    const float d = load_f16_device(hdr);
    const float dm = load_f16_device(hdr + 2);
    uint8_t sc = 0, m = 0;
    get_scale_min_k4(within / 32, hdr + 4, sc, m);
    const int byte0 = (within / 64) * 32 + (within % 32);
    const int c = byte0 / 16;
    const int b = byte0 % 16;
    const uint8_t * src = tile + 256 + c * 256 + r * 16 + b;
    uint32_t w0 = 0, w1 = 0;
    __builtin_memcpy(&w0, src, 4);
    __builtin_memcpy(&w1, src + 4, 4);
    w0 = __builtin_amdgcn_perm(w0, w0, 0x03010200u);
    w1 = __builtin_amdgcn_perm(w1, w1, 0x03010200u);
    const bool high = (within % 64) >= 32;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t w = i < 4 ? w0 : w1;
        const int byte = (w >> (8 * (i & 3))) & 0xFF;
        const int q = high ? (byte >> 4) : (byte & 0xF);
        out[i] = d * sc * q - dm * m;
    }
}

using BF16Operand = short __attribute__((ext_vector_type(16)));
using BF16Accum = float __attribute__((ext_vector_type(8)));
using BF16Words = uint32_t __attribute__((ext_vector_type(8)));

template <int TileRows>
__device__ __forceinline__ int bf16_tile_offset(int row, int span) {
    return span * TileRows + (row ^ span);
}

template <int TileRows>
__device__ __forceinline__ BF16Operand load_bf16_operand(
    const uint4 * tile, int row, int k16, int half_wave) {
    const uint4 a = tile[bf16_tile_offset<TileRows>(row, 2 * k16 + half_wave)];
    const uint4 b = tile[bf16_tile_offset<TileRows>(row, 2 * k16 + (half_wave ^ 1))];
    const BF16Words words{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(BF16Operand, words);
}

__device__ __forceinline__ uint4 pack_bf16x8(float4 lo, float4 hi) {
    const uint2 a = pack_bf16x4(lo);
    const uint2 b = pack_bf16x4(hi);
    return make_uint4(a.x, a.y, b.x, b.y);
}
#endif

// BF16 IQ4_XS gate/up. kTileI output channels, kTileJ assignments, kStepK K
// values per stage. Eight waves cover the tile as kTileI/16 row groups by two
// token groups; each wave holds one accumulator fragment per projection.
template <int kDType>
__device__ __forceinline__ float decode_weight_value(const uint8_t * blk, int j) {
    if constexpr (kDType == YUUKA_DTYPE_IQ4_XS) {
        return iq4xs_value(blk, j);
    } else if constexpr (kDType == YUUKA_DTYPE_Q4_K) {
        return q4k_value(blk, j);
    } else {
        return q5k_value(blk, j);
    }
}

constexpr int dtype_block_bytes(int dtype) {
    return dtype == YUUKA_DTYPE_IQ4_XS ? 136
         : dtype == YUUKA_DTYPE_Q4_K ? 144
         : 176;
}

template <int kDType, int kTileI, int kTileJ, int kStepK, int kWT, bool kG2 = false>
__global__ void moe_gateup_bf16_kernel(
    float * gate_out, float * up_out, const uint4 * act_bf16,
    const uint8_t * gate_w, const uint8_t * up_w, uint64_t row_bytes,
    const int32_t * counts, const int32_t * offsets,
    const int32_t * assign_rows, const int32_t * assign_slots,
    int used, int n_in, int n_out) {
#if defined(__gfx1151__)
    constexpr int kSpans = kStepK / 8;
    constexpr int kRowGroups = kTileI / (16 * kWT);
    static_assert(kRowGroups * 2 == kWarps, "wave mapping expects eight warps");
    constexpr int kTokenPerGroup = kTileJ / 2;
    constexpr int kTokenTiles = kTokenPerGroup / 16;
    constexpr int kWeightBytes = 2 * kTileI * kSpans * sizeof(uint4);
    constexpr int kActBytes = kTileJ * kSpans * sizeof(uint4);
    constexpr int kStageStride = kTileI + 4;
    constexpr int kStageBytes = kTileJ * kStageStride * sizeof(float);
    constexpr int kTotalSmem = (kWeightBytes + kActBytes) > kStageBytes
        ? (kWeightBytes + kActBytes)
        : kStageBytes;
    __shared__ __align__(16) unsigned char smem[kTotalSmem];

    const int expert = blockIdx.y;
    const int64_t bucket = offsets[expert];
    const int take = counts[expert];
    const int64_t n0 = int64_t(blockIdx.x) * kTileI;
    const uint8_t * gw = gate_w + int64_t(expert) * n_out * row_bytes;
    const uint8_t * uw = up_w + int64_t(expert) * n_out * row_bytes;

    auto * gate_tile = reinterpret_cast<uint4 *>(smem);
    auto * up_tile = reinterpret_cast<uint4 *>(smem + kTileI * kSpans * sizeof(uint4));
    auto * act_tile = reinterpret_cast<uint4 *>(smem + kWeightBytes);

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int half_wave = lane >> 4;
    const int wm = warp % kRowGroups;
    const int wn = warp / kRowGroups;
    const int row_base = wm * 16 * kWT;
    const int tok_base = wn * kTokenPerGroup;

    for (int a0 = 0; a0 < take; a0 += kTileJ) {
        const int cnt = take - a0 < kTileJ ? take - a0 : kTileJ;
        BF16Accum gacc[kWT][kTokenTiles]{};
        BF16Accum uacc[kWT][kTokenTiles]{};

        for (int k0 = 0; k0 < n_in; k0 += kStepK) {
            for (int idx = threadIdx.x; idx < kTileI * kSpans; idx += kThreads) {
                const int row = idx / kSpans;
                const int span = idx % kSpans;
                const int64_t gn = n0 + row;
                uint4 gv{};
                uint4 uv{};
                if (gn < n_out) {
                    float gv8[8];
                    float uv8[8];
                    const int k = k0 + span * 8;
                    if constexpr (kG2) {
                        const int s = k / 256;
                        const int within = k % 256;
                        const int64_t tile_off =
                            (int64_t(gn / 16) * (n_in / 256) + s) * kG2TileDevice;
                        g2_decode8(gw + tile_off, int(gn % 16), within, gv8);
                        g2_decode8(uw + tile_off, int(gn % 16), within, uv8);
                    } else {
                        constexpr int kBlockBytes = dtype_block_bytes(kDType);
                        const int64_t off = gn * row_bytes + (k / 256) * kBlockBytes;
                        const int within = k % 256;
                        const uint8_t * gb = gw + off;
                        const uint8_t * ub = uw + off;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            gv8[i] = decode_weight_value<kDType>(gb, within + i);
                            uv8[i] = decode_weight_value<kDType>(ub, within + i);
                        }
                    }
                    gv = pack_bf16x8(make_float4(gv8[0], gv8[1], gv8[2], gv8[3]),
                                     make_float4(gv8[4], gv8[5], gv8[6], gv8[7]));
                    uv = pack_bf16x8(make_float4(uv8[0], uv8[1], uv8[2], uv8[3]),
                                     make_float4(uv8[4], uv8[5], uv8[6], uv8[7]));
                }
                gate_tile[bf16_tile_offset<kTileI>(row, span)] = gv;
                up_tile[bf16_tile_offset<kTileI>(row, span)] = uv;
            }
            for (int idx = threadIdx.x; idx < kTileJ * kSpans; idx += kThreads) {
                const int tok = idx / kSpans;
                const int span = idx % kSpans;
                uint4 v{};
                if (tok < cnt) {
                    const int64_t j = bucket + a0 + tok;
                    const int64_t row = assign_rows[j];
                    v = act_bf16[row * (n_in / 8) + k0 / 8 + span];
                }
                act_tile[bf16_tile_offset<kTileJ>(tok, span)] = v;
            }
            __syncthreads();

            #pragma unroll
            for (int k16 = 0; k16 < kStepK / 16; ++k16) {
                #pragma unroll
                for (int rw = 0; rw < kWT; ++rw) {
                    const BF16Operand a = load_bf16_operand<kTileI>(
                        gate_tile, row_base + rw * 16 + (lane & 15), k16, half_wave);
                    const BF16Operand u = load_bf16_operand<kTileI>(
                        up_tile, row_base + rw * 16 + (lane & 15), k16, half_wave);
                    #pragma unroll
                    for (int t = 0; t < kTokenTiles; ++t) {
                        const BF16Operand x = load_bf16_operand<kTileJ>(
                            act_tile, tok_base + t * 16 + (lane & 15), k16, half_wave);
                        gacc[rw][t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, x, gacc[rw][t]);
                        uacc[rw][t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(u, x, uacc[rw][t]);
                    }
                }
            }
            __syncthreads();
        }

        auto * stage = reinterpret_cast<float *>(smem);
        const int token_in_frag = lane & 15;
        #pragma unroll
        for (int rw = 0; rw < kWT; ++rw) {
            #pragma unroll
            for (int t = 0; t < kTokenTiles; ++t) {
                float * row_stage = stage +
                    (tok_base + t * 16 + token_in_frag) * kStageStride + row_base + rw * 16;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    row_stage[2 * e + half_wave] = gacc[rw][t][e];
                }
            }
        }
        __syncthreads();
        for (int half = 0; half < kTileJ / 16; ++half) {
            for (int idx = threadIdx.x; idx < 16 * (kTileI / 4); idx += kThreads) {
                const int tok = idx / (kTileI / 4);
                const int col4 = idx % (kTileI / 4);
                const int token = half * 16 + tok;
                if (token < cnt) {
                    const int64_t j = bucket + a0 + token;
                    const int64_t dst_row = int64_t(assign_rows[j]) * used + assign_slots[j];
                    reinterpret_cast<float4 *>(gate_out + dst_row * n_out + n0)[col4] =
                        reinterpret_cast<const float4 *>(stage + token * kStageStride)[col4];
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int rw = 0; rw < kWT; ++rw) {
            #pragma unroll
            for (int t = 0; t < kTokenTiles; ++t) {
                float * row_stage = stage +
                    (tok_base + t * 16 + token_in_frag) * kStageStride + row_base + rw * 16;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    row_stage[2 * e + half_wave] = uacc[rw][t][e];
                }
            }
        }
        __syncthreads();
        for (int half = 0; half < kTileJ / 16; ++half) {
            for (int idx = threadIdx.x; idx < 16 * (kTileI / 4); idx += kThreads) {
                const int tok = idx / (kTileI / 4);
                const int col4 = idx % (kTileI / 4);
                const int token = half * 16 + tok;
                if (token < cnt) {
                    const int64_t j = bucket + a0 + token;
                    const int64_t dst_row = int64_t(assign_rows[j]) * used + assign_slots[j];
                    reinterpret_cast<float4 *>(up_out + dst_row * n_out + n0)[col4] =
                        reinterpret_cast<const float4 *>(stage + token * kStageStride)[col4];
                }
            }
        }
        __syncthreads();
    }
#else
    (void)gate_out; (void)up_out; (void)act_bf16; (void)gate_w; (void)up_w;
    (void)row_bytes; (void)counts; (void)offsets; (void)assign_rows;
    (void)assign_slots; (void)used; (void)n_in; (void)n_out;
#endif
}

__global__ void cast_f32_to_bf16_vec4_proto(uint2 * dst, const float4 * src, uint64_t n4) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n4; i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = pack_bf16x4(src[i]);
    }
}

void launch_cast_f32_to_bf16_proto(void * dst, const float * src, uint64_t n, hipStream_t stream) {
    const uint64_t n4 = n / 4;
    const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>((n4 + kThreads - 1) / kThreads, 65535));
    cast_f32_to_bf16_vec4_proto<<<blocks, kThreads, 0, stream>>>(
        static_cast<uint2 *>(dst), reinterpret_cast<const float4 *>(src), n4);
}

// Host mirror of get_scale_min_k4 (kernels/hip/quant.cuh).
void host_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

float host_f16(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant) {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            bits = sign | (uint32_t(e + 127) << 23) | ((m & 0x3ffu) << 13);
        } else {
            bits = sign;
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

float host_q4k_value(const uint8_t * blk, int j) {
    uint16_t db = 0, mb = 0;
    std::memcpy(&db, blk, 2);
    std::memcpy(&mb, blk + 2, 2);
    const float d = host_f16(db), dm = host_f16(mb);
    const int group = j / 64;
    const int within = j % 64;
    const int sub = group * 2 + (within >= 32 ? 1 : 0);
    uint8_t sc = 0, m = 0;
    host_scale_min_k4(sub, blk + 4, sc, m);
    const int lane = within % 32;
    const uint8_t q = within < 32 ? (blk[16 + group * 32 + lane] & 0xF)
                                  : (blk[16 + group * 32 + lane] >> 4);
    return d * sc * q - dm * m;
}

// In-place-compatible Q4_K G2 layout: 16-row tiles of 2304 bytes. The header
// (16 bytes per row) is transposed first, then the eight 16-byte quant chunks
// of every row are transposed and byte-permuted {0,2,1,3} to match strix's
// mmb_g2_repack_kernel.
constexpr int kG2Tile = 16 * 144;

std::vector<uint8_t> g2_repack_q4k(const std::vector<uint8_t> & src, int experts, int M, int K) {
    const int NSB = K / 256;
    const int perm[4] = {0, 2, 1, 3};
    std::vector<uint8_t> dst(src.size());
    for (int e = 0; e < experts; ++e) {
        for (int row = 0; row < M; ++row) {
            for (int s = 0; s < NSB; ++s) {
                const uint8_t * p = src.data() +
                    (size_t(e) * M + row) * NSB * 144 + size_t(s) * 144;
                uint8_t * tile = dst.data() +
                    size_t(e) * M * NSB * 144 + (size_t(row / 16) * NSB + s) * kG2Tile;
                std::memcpy(tile + (row % 16) * 16, p, 16);
                for (int c = 0; c < 8; ++c) {
                    const uint8_t * q = p + 16 + c * 16;
                    uint8_t * d = tile + 256 + c * 256 + (row % 16) * 16;
                    for (int k = 0; k < 16; ++k) {
                        d[k] = q[(k & ~3) + perm[k & 3]];
                    }
                }
            }
        }
    }
    return dst;
}

float g2_q4k_value(const std::vector<uint8_t> & g2, int experts, int M, int K,
                   int e, int row, int j) {
    (void)experts;
    const int NSB = K / 256;
    const int s = j / 256, within = j % 256;
    const uint8_t * tile = g2.data() +
        size_t(e) * M * NSB * 144 + (size_t(row / 16) * NSB + s) * kG2Tile;
    const uint8_t * hdr = tile + (row % 16) * 16;
    uint16_t db = 0, mb = 0;
    std::memcpy(&db, hdr, 2);
    std::memcpy(&mb, hdr + 2, 2);
    const float d = host_f16(db), dm = host_f16(mb);
    uint8_t sc = 0, m = 0;
    host_scale_min_k4(within / 32, hdr + 4, sc, m);
    // Q4_K packs 64 values per 32-byte group: bytes 0..31 hold the low nibbles
    // of values 0..31 and the high nibbles of values 32..63, and so on.
    const int byte = (within / 64) * 32 + (within % 32);
    const int c = byte / 16;
    const int b = byte % 16;
    const int perm[4] = {0, 2, 1, 3};
    const uint8_t qb = tile[256 + c * 256 + (row % 16) * 16 + ((b & ~3) + perm[b & 3])];
    const int q = ((within % 64) >= 32) ? ((qb >> 4) & 0xF) : (qb & 0xF);
    return d * sc * q - dm * m;
}

template <typename T>
std::vector<T> read_bin_file(const std::string & path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        std::exit(1);
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0 || size_t(sz) % sizeof(T) != 0) {
        std::fprintf(stderr, "invalid size %lld for %s\n", static_cast<long long>(sz), path.c_str());
        std::exit(1);
    }
    ifs.seekg(0);
    std::vector<T> data(size_t(sz) / sizeof(T));
    if (!ifs.read(reinterpret_cast<char *>(data.data()), sz)) {
        std::fprintf(stderr, "failed reading %s\n", path.c_str());
        std::exit(1);
    }
    return data;
}

std::string read_text(const std::string & path) {
    std::ifstream ifs(path);
    if (!ifs) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        std::exit(1);
    }
    return std::string(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
}

std::string resolve_shard_path(const std::string & first_shard, int shard_idx) {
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

std::vector<uint8_t> pread_tensor(const std::string & path, uint64_t offset, uint64_t bytes) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::fprintf(stderr, "cannot open GGUF shard %s\n", path.c_str());
        std::exit(1);
    }
    std::vector<uint8_t> out(bytes);
    uint64_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, out.data() + done, bytes - done,
                                  static_cast<off_t>(offset + done));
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

uint64_t json_number(const std::string & doc, const std::string & key) {
    const std::string needle = "\"" + key + "\"";
    size_t p = doc.find(needle);
    if (p == std::string::npos) {
        std::fprintf(stderr, "meta.json is missing %s\n", key.c_str());
        std::exit(1);
    }
    p = doc.find(':', p);
    if (p == std::string::npos) std::exit(1);
    return std::strtoull(doc.c_str() + p + 1, nullptr, 10);
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

} // namespace

int main(int argc, char ** argv) {
    int rows = 512;
    int experts = 16;
    int used = 1;
    int hidden = 2048;
    int ffn = 512;
    int reps = 20;
    int dtype = YUUKA_DTYPE_Q4_K;
    bool use_g2 = false;
    std::string dump_dir, model_path;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--g2")) { use_g2 = true; continue; }
        if (!std::strcmp(argv[i], "--dump-dir") && i + 1 < argc) { dump_dir = argv[++i]; continue; }
        if (!std::strcmp(argv[i], "--model") && i + 1 < argc) { model_path = argv[++i]; continue; }
        if (!std::strcmp(argv[i], "--rows") && i + 1 < argc) rows = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--experts") && i + 1 < argc) experts = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--used") && i + 1 < argc) used = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--hidden") && i + 1 < argc) hidden = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--ffn") && i + 1 < argc) ffn = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--dtype") && i + 1 < argc) {
            const char * name = argv[++i];
            if (!std::strcmp(name, "iq4xs")) dtype = YUUKA_DTYPE_IQ4_XS;
            else if (!std::strcmp(name, "q4_k")) dtype = YUUKA_DTYPE_Q4_K;
            else if (!std::strcmp(name, "q5_k")) dtype = YUUKA_DTYPE_Q5_K;
            else {
                std::fprintf(stderr, "unsupported dtype %s\n", name);
                return 2;
            }
        }
    }
    if (rows <= 0 || experts <= 0 || hidden % 256 != 0 || ffn % 128 != 0 || rows % experts != 0) {
        std::fprintf(stderr, "usage: %s [--rows 512] [--experts 16] [--hidden 2048] [--ffn 512] [--reps 20] [--dtype iq4xs|q4_k|q5_k] [--g2]\n", argv[0]);
        return 2;
    }
    const int per_expert = rows / experts;
    const int block_bytes = dtype_block_bytes(dtype);
    const uint64_t row_bytes = uint64_t(hidden / 256) * block_bytes;
    const uint64_t weight_bytes = uint64_t(experts) * ffn * row_bytes;

    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<uint8_t> host_gate, host_up;
    std::vector<float> host_x;
    std::vector<int32_t> host_counts, host_offsets, host_assign_rows, host_assign_slots;
    if (!dump_dir.empty()) {
        if (model_path.empty()) {
            std::fprintf(stderr, "--dump-dir requires --model\n");
            return 2;
        }
        const std::string meta = read_text(dump_dir + "/meta.json");
        const uint64_t gate_abs = json_number(meta, "gate_absolute");
        const uint64_t gate_bytes = json_number(meta, "gate_bytes");
        const uint64_t up_abs = json_number(meta, "up_absolute");
        const uint64_t up_bytes = json_number(meta, "up_bytes");
        const int gate_shard = int(json_number(meta, "gate_shard"));
        const int up_shard = int(json_number(meta, "up_shard"));
        host_gate = pread_tensor(resolve_shard_path(model_path, gate_shard), gate_abs, gate_bytes);
        host_up = pread_tensor(resolve_shard_path(model_path, up_shard), up_abs, up_bytes);
        host_x = read_bin_file<float>(dump_dir + "/sub_in.f32");
        host_counts = read_bin_file<int32_t>(dump_dir + "/moe_counts.i32");
        host_offsets = read_bin_file<int32_t>(dump_dir + "/moe_offsets.i32");
        host_assign_rows = read_bin_file<int32_t>(dump_dir + "/assign_rows.i32");
        host_assign_slots = read_bin_file<int32_t>(dump_dir + "/assign_slots.i32");
        if (host_gate.size() != weight_bytes || host_up.size() != weight_bytes ||
            host_x.size() != uint64_t(rows) * hidden ||
            int(host_counts.size()) != experts || int(host_offsets.size()) < experts ||
            host_assign_rows.size() != uint64_t(rows) * used ||
            host_assign_slots.size() != uint64_t(rows) * used) {
            std::fprintf(stderr, "dump sizes do not match the requested shape\n");
            return 2;
        }
        std::printf("dump=%s layer=%llu real weights and routing used=%d\n",
                    dump_dir.c_str(), (unsigned long long)json_number(meta, "layer_idx"), used);
    } else {
        host_gate.assign(weight_bytes, 0);
        host_up.assign(weight_bytes, 0);
        auto fill_weights = [&](std::vector<uint8_t> & w) {
            const __half d = __float2half(0.01f);
            for (uint64_t row = 0; row < uint64_t(experts) * ffn; ++row) {
                for (uint64_t blk = 0; blk < uint64_t(hidden / 256); ++blk) {
                    uint8_t * b = w.data() + row * row_bytes + blk * block_bytes;
                    if (dtype == YUUKA_DTYPE_IQ4_XS) {
                        std::memcpy(b, &d, sizeof(d));
                        const uint16_t hi = 0xAAAA;
                        std::memcpy(b + 2, &hi, sizeof(hi));
                        b[4] = b[5] = b[6] = b[7] = 0x11;
                        for (int i = 8; i < 136; ++i) b[i] = static_cast<uint8_t>(rng() & 0xffu);
                    } else {
                        std::memcpy(b, &d, sizeof(d));
                        std::memcpy(b + 2, &d, sizeof(d));
                        // sc = 1, min = 0 for every 32-value sub-block
                        b[4] = b[5] = b[6] = b[7] = 1;
                        b[8] = b[9] = b[10] = b[11] = 0;
                        b[12] = b[13] = b[14] = b[15] = 1;
                        if (dtype == YUUKA_DTYPE_Q4_K) {
                            for (int i = 16; i < 144; ++i) b[i] = static_cast<uint8_t>(rng() & 0xffu);
                        } else {
                            for (int i = 16; i < 48; ++i) b[i] = 0;
                            for (int i = 48; i < 176; ++i) b[i] = static_cast<uint8_t>(rng() & 0xffu);
                        }
                    }
                }
            }
        };
        fill_weights(host_gate);
        fill_weights(host_up);
        host_x.assign(uint64_t(rows) * hidden, 0);
        for (auto & v : host_x) v = dist(rng);
        host_counts.assign(experts, per_expert);
        host_offsets.assign(experts + 1, 0);
        for (int e = 0; e < experts; ++e) host_offsets[e] = e * per_expert;
        host_offsets[experts] = rows;
        host_assign_rows.assign(rows, 0);
        host_assign_slots.assign(rows, 0);
        for (int i = 0; i < rows; ++i) host_assign_rows[i] = i;
    }

    std::vector<uint8_t> host_gate_g2, host_up_g2;
    if (dtype == YUUKA_DTYPE_Q4_K && use_g2) {
        host_gate_g2 = g2_repack_q4k(host_gate, experts, ffn, hidden);
        host_up_g2 = g2_repack_q4k(host_up, experts, ffn, hidden);
        std::mt19937 r2(99);
        std::uniform_int_distribution<int> re(0, experts - 1), rr(0, ffn - 1), rj(0, hidden - 1);
        double maxabs = 0;
        for (int t = 0; t < 20000; ++t) {
            const int e = re(r2), row = rr(r2), j = rj(r2);
            const uint8_t * p = host_gate.data() +
                ((size_t(e) * ffn + row) * (hidden / 256) + j / 256) * 144;
            const float a = host_q4k_value(p, j % 256);
            const float b = g2_q4k_value(host_gate_g2, experts, ffn, hidden, e, row, j);
            maxabs = std::max(maxabs, std::fabs(double(a) - b));
        }
        std::printf("g2_repack q4_k checked=20000 max_abs=%.6g size_match=%d\n",
                    maxabs, int(host_gate_g2.size() == host_gate.size()));
    }

    uint8_t * d_gate = nullptr;
    uint8_t * d_up = nullptr;
    uint8_t * d_gate_g2 = nullptr;
    uint8_t * d_up_g2 = nullptr;
    float * d_x = nullptr;
    int8_t * d_qs = nullptr;
    float2 * d_ds = nullptr;
    void * d_xbf = nullptr;
    float * d_int8_gate = nullptr;
    float * d_int8_up = nullptr;
    float * d_bf16_gate = nullptr;
    float * d_bf16_up = nullptr;
    int32_t * d_counts = nullptr;
    int32_t * d_offsets = nullptr;
    int32_t * d_rows = nullptr;
    int32_t * d_slots = nullptr;
    HIP_CHECK(hipMalloc(&d_gate, weight_bytes));
    HIP_CHECK(hipMalloc(&d_up, weight_bytes));
    if (dtype == YUUKA_DTYPE_Q4_K && use_g2) {
        HIP_CHECK(hipMalloc(&d_gate_g2, weight_bytes));
        HIP_CHECK(hipMalloc(&d_up_g2, weight_bytes));
    }
    HIP_CHECK(hipMalloc(&d_x, uint64_t(rows) * hidden * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_qs, uint64_t(rows) * hidden));
    HIP_CHECK(hipMalloc(&d_ds, uint64_t(rows) * (hidden / 32) * sizeof(float2)));
    HIP_CHECK(hipMalloc(&d_xbf, uint64_t(rows) * hidden * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_int8_gate, uint64_t(rows) * used * ffn * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_int8_up, uint64_t(rows) * used * ffn * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_bf16_gate, uint64_t(rows) * used * ffn * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_bf16_up, uint64_t(rows) * used * ffn * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_counts, experts * sizeof(int32_t)));
    const uint64_t assignments = uint64_t(rows) * used;
    HIP_CHECK(hipMalloc(&d_offsets, (experts + 1) * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_rows, assignments * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_slots, assignments * sizeof(int32_t)));
    HIP_CHECK(hipMemcpy(d_gate, host_gate.data(), weight_bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_up, host_up.data(), weight_bytes, hipMemcpyHostToDevice));
    if (dtype == YUUKA_DTYPE_Q4_K && use_g2) {
        HIP_CHECK(hipMemcpy(d_gate_g2, host_gate_g2.data(), weight_bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_up_g2, host_up_g2.data(), weight_bytes, hipMemcpyHostToDevice));
    }
    HIP_CHECK(hipMemcpy(d_x, host_x.data(), uint64_t(rows) * hidden * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_counts, host_counts.data(), experts * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_offsets, host_offsets.data(), uint64_t(host_offsets.size()) * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_rows, host_assign_rows.data(), assignments * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_slots, host_assign_slots.data(), assignments * sizeof(int32_t), hipMemcpyHostToDevice));

    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));
    hipEvent_t ev0 = nullptr;
    hipEvent_t ev1 = nullptr;
    hipEvent_t ev2 = nullptr;
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));
    HIP_CHECK(hipEventCreate(&ev2));

    const auto int8_once = [&]() -> int {
        yuuka::launch_quantize_q8_1(d_qs, d_ds, d_x, hidden, rows, stream);
        return yuuka::launch_moe_gate_up_mmq(d_qs, d_ds, d_gate, d_up, d_counts, d_rows, d_slots,
            d_int8_gate, d_int8_up, rows, experts, used, hidden, ffn, row_bytes,
            dtype, 32, d_offsets, stream, nullptr, 0);
    };
    const dim3 gs((ffn + 63) / 64, experts);
    const dim3 gl((ffn + 127) / 128, experts);
    const auto cast = [&]() {
        launch_cast_f32_to_bf16_proto(d_xbf, d_x, uint64_t(rows) * hidden, stream);
    };
    std::function<void()> bf16_small;
    std::function<void()> bf16_large;
    #define YUUKA_BF16_CASE(DT) \
        case DT: \
            bf16_small = [&]() { cast(); \
                moe_gateup_bf16_kernel<DT, 64, 32, 64, 1><<<gs, kThreads, 0, stream>>>( \
                    d_bf16_gate, d_bf16_up, static_cast<const uint4 *>(d_xbf), d_gate, d_up, \
                    row_bytes, d_counts, d_offsets, d_rows, d_slots, used, hidden, ffn); }; \
            bf16_large = [&]() { cast(); \
                moe_gateup_bf16_kernel<DT, 128, 64, 64, 2><<<gl, kThreads, 0, stream>>>( \
                    d_bf16_gate, d_bf16_up, static_cast<const uint4 *>(d_xbf), d_gate, d_up, \
                    row_bytes, d_counts, d_offsets, d_rows, d_slots, used, hidden, ffn); }; \
            break;
    if (use_g2 && dtype == YUUKA_DTYPE_Q4_K) {
        bf16_small = [&]() { cast();
            moe_gateup_bf16_kernel<YUUKA_DTYPE_Q4_K, 64, 32, 64, 1, true><<<gs, kThreads, 0, stream>>>(
                d_bf16_gate, d_bf16_up, static_cast<const uint4 *>(d_xbf), d_gate_g2, d_up_g2,
                row_bytes, d_counts, d_offsets, d_rows, d_slots, used, hidden, ffn); };
        bf16_large = [&]() { cast();
            moe_gateup_bf16_kernel<YUUKA_DTYPE_Q4_K, 128, 64, 64, 2, true><<<gl, kThreads, 0, stream>>>(
                d_bf16_gate, d_bf16_up, static_cast<const uint4 *>(d_xbf), d_gate_g2, d_up_g2,
                row_bytes, d_counts, d_offsets, d_rows, d_slots, used, hidden, ffn); };
    } else {
        switch (dtype) {
            YUUKA_BF16_CASE(YUUKA_DTYPE_IQ4_XS)
            YUUKA_BF16_CASE(YUUKA_DTYPE_Q4_K)
            YUUKA_BF16_CASE(YUUKA_DTYPE_Q5_K)
            default:
                return 2;
        }
    }
    #undef YUUKA_BF16_CASE

    const int int8_status = int8_once();
    if (int8_status != YUUKA_OK) {
        std::fprintf(stderr, "int8 launcher returned %d\n", int8_status);
        return 1;
    }
    bf16_small();
    HIP_CHECK(hipStreamSynchronize(stream));
    std::vector<float> int8_gate(uint64_t(rows) * used * ffn);
    std::vector<float> int8_up(uint64_t(rows) * used * ffn);
    std::vector<float> small_gate(uint64_t(rows) * used * ffn);
    std::vector<float> small_up(uint64_t(rows) * used * ffn);
    HIP_CHECK(hipMemcpy(int8_gate.data(), d_int8_gate, int8_gate.size() * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(int8_up.data(), d_int8_up, int8_up.size() * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(small_gate.data(), d_bf16_gate, small_gate.size() * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(small_up.data(), d_bf16_up, small_up.size() * 4, hipMemcpyDeviceToHost));

    bf16_large();
    HIP_CHECK(hipStreamSynchronize(stream));
    std::vector<float> large_gate(uint64_t(rows) * used * ffn);
    std::vector<float> large_up(uint64_t(rows) * used * ffn);
    HIP_CHECK(hipMemcpy(large_gate.data(), d_bf16_gate, large_gate.size() * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(large_up.data(), d_bf16_up, large_up.size() * 4, hipMemcpyDeviceToHost));

    auto compare = [&](const std::vector<float> & a, const std::vector<float> & b) {
        double dot = 0, na = 0, nb = 0, maxabs = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            dot += double(a[i]) * b[i];
            na += double(a[i]) * a[i];
            nb += double(b[i]) * b[i];
            maxabs = std::max(maxabs, std::fabs(double(a[i]) - b[i]));
        }
        return std::make_pair(dot / std::sqrt(na * nb), maxabs);
    };
    const auto cgs = compare(int8_gate, small_gate);
    const auto cus = compare(int8_up, small_up);
    const auto cgl = compare(int8_gate, large_gate);
    const auto cul = compare(int8_up, large_up);

    std::vector<double> int8_t, small_t, large_t;
    hipEvent_t ev3 = nullptr;
    HIP_CHECK(hipEventCreate(&ev3));
    for (int r = 0; r < reps; ++r) {
        HIP_CHECK(hipEventRecord(ev0, stream));
        int8_once();
        HIP_CHECK(hipEventRecord(ev1, stream));
        bf16_small();
        HIP_CHECK(hipEventRecord(ev2, stream));
        bf16_large();
        HIP_CHECK(hipEventRecord(ev3, stream));
        HIP_CHECK(hipEventSynchronize(ev3));
        float t1 = 0, t2 = 0, t3 = 0;
        HIP_CHECK(hipEventElapsedTime(&t1, ev0, ev1));
        HIP_CHECK(hipEventElapsedTime(&t2, ev1, ev2));
        HIP_CHECK(hipEventElapsedTime(&t3, ev2, ev3));
        int8_t.push_back(t1);
        small_t.push_back(t2);
        large_t.push_back(t3);
    }
    const double i8 = median(int8_t);
    const double bs = median(small_t);
    std::printf("gateup_proto rows=%d experts=%d per_expert=%d hidden=%d ffn=%d\n",
                rows, experts, per_expert, hidden, ffn);
    std::printf("int8  64x32 total=%.4f ms  (q8_1 + gate/up, production launcher)\n", i8);
    std::printf("bf16  64x32 total=%.4f ms  gain=%+.2f%%\n", bs, (i8 - bs) / i8 * 100.0);
    std::printf("bf16 128x64 total=%.4f ms  gain=%+.2f%%\n", median(large_t),
                (i8 - median(large_t)) / i8 * 100.0);
    std::printf("agreement 64x32 gate cos=%.7f max=%.5g  up cos=%.7f max=%.5g\n",
                cgs.first, cgs.second, cus.first, cus.second);
    std::printf("agreement 128x64 gate cos=%.7f max=%.5g  up cos=%.7f max=%.5g\n",
                cgl.first, cgl.second, cul.first, cul.second);
    const bool ok = bs < i8 * 0.85 && cgs.first > 0.999 && cus.first > 0.999;
    std::printf("gate_decision: %s\n", ok ? "PROMOTE_BF16" : "KEEP_INT8");

    HIP_CHECK(hipEventDestroy(ev0));
    HIP_CHECK(hipEventDestroy(ev1));
    HIP_CHECK(hipEventDestroy(ev2));
    HIP_CHECK(hipEventDestroy(ev3));
    HIP_CHECK(hipStreamDestroy(stream));
    HIP_CHECK(hipFree(d_gate));
    HIP_CHECK(hipFree(d_up));
    if (d_gate_g2) HIP_CHECK(hipFree(d_gate_g2));
    if (d_up_g2) HIP_CHECK(hipFree(d_up_g2));
    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_qs));
    HIP_CHECK(hipFree(d_ds));
    HIP_CHECK(hipFree(d_xbf));
    HIP_CHECK(hipFree(d_int8_gate));
    HIP_CHECK(hipFree(d_int8_up));
    HIP_CHECK(hipFree(d_bf16_gate));
    HIP_CHECK(hipFree(d_bf16_up));
    HIP_CHECK(hipFree(d_counts));
    HIP_CHECK(hipFree(d_offsets));
    HIP_CHECK(hipFree(d_rows));
    HIP_CHECK(hipFree(d_slots));
    return 0;
}
