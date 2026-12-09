// Bounded single-layer BF16 routed WMMA prototype gate (Phase P6a.3).
//
// Compares production Int8 MMQ (compact Q8 + work-tile descriptors + coalesced
// epilogue + LDS IQ4 LUT) against a native gfx1151 tile-dequant BF16 WMMA
// prototype on a frozen real IQ4_NL down layer (640 -> 2560) starting from the
// identical pre-quantization FP32 SwiGLU activations and including activation
// conversion overhead (quantize_q8_1 vs cast_f32_to_bf16). Reports end-to-end
// GPU latency and tensor accuracy (max_abs, RMSE, cosine) against an
// independent CPU FP32 reference over the real GGUF weights.

#include "common.cuh"
#if !defined(YUUKA_BENCH_IQ4_LDS_CONTROL)
#include "iq_decode.cuh"
#endif
#include "quant.cuh"
#include "yuuka_hip.h"
#include "yuuka_kernels.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

#define HIP_CHECK(call)                                                           \
    do {                                                                          \
        const hipError_t err__ = (call);                                          \
        if (err__ != hipSuccess) {                                                \
            std::fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__,     \
                         hipGetErrorString(err__));                               \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

constexpr int kThreads = 256;
constexpr int kTileI = 128;

#if defined(__gfx1151__)
constexpr int kWarps = kThreads / 32;
constexpr int kStepK = 64;
constexpr int kSpans = kStepK / 8;
#endif

constexpr int8_t kIQ4NLHost[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

float fp16_to_f32_host(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3ffu;
            bits = sign | (uint32_t(e + 127) << 23) | (m << 13);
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

#if defined(__gfx1151__)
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

__device__ __forceinline__ uint32_t load_u32_unaligned(const uint8_t * ptr) {
    uint32_t v;
    __builtin_memcpy(&v, ptr, sizeof(v));
    return v;
}
#endif

// Prototype tile-dequant BF16 WMMA kernel for IQ4_NL down (kTileI = 128,
// kStepK = 64, compact BF16 activations, work-tile descriptors, coalesced
// smem-transposed FP32 or BF16 output).
template <int kTileJ, bool kOutBF16>
__global__ void moe_down_iq4nl_bf16_wmma_kernel(
    void * out, const uint4 * act_bf16, const uint8_t * w, uint64_t row_bytes,
    const int32_t * assign_rows, const int32_t * assign_slots,
    const int32_t * offsets, int used, int n_in, int n_out,
    const void * tiles, int table_idx, uint64_t table_byte_off) {
#if defined(__gfx1151__)
    const auto * header = static_cast<const int32_t *>(tiles);
    if (int(blockIdx.y) >= header[table_idx]) return;
    const auto * desc = reinterpret_cast<const yuuka_moe_work_tile *>(
        static_cast<const uint8_t *>(tiles) + table_byte_off);
    const yuuka_moe_work_tile work = desc[blockIdx.y];
    const int expert = work.expert;
    const int a0 = work.first;
    const int take = work.take;

    constexpr int kTokenTiles = kTileJ / 16;
    constexpr int kWeightTileBytes = kTileI * kSpans * sizeof(uint4);
    constexpr int kActTileBytes = kTileJ * kSpans * sizeof(uint4);
    constexpr int kStageF32Bytes = 16 * (kTileI + 4) * sizeof(float);
    constexpr int kTotalSmem = (kWeightTileBytes + kActTileBytes) > kStageF32Bytes
                                   ? (kWeightTileBytes + kActTileBytes)
                                   : kStageF32Bytes;
    __shared__ __align__(16) unsigned char smem[kTotalSmem];
    __shared__ float iq4_f32_lut[16];
    if (threadIdx.x < 16) {
        constexpr int8_t tbl[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10,
               1,   13,  25,  38,  53,  69,  89, 113,
        };
        iq4_f32_lut[threadIdx.x] = static_cast<float>(tbl[threadIdx.x]);
    }
    __syncthreads();

    auto * weight_tile = reinterpret_cast<uint4 *>(smem);
    auto * act_tile = reinterpret_cast<uint4 *>(smem + kWeightTileBytes);

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int half_wave = lane >> 4;
    const int row_base = warp * 16;
    const int64_t n0 = int64_t(blockIdx.x) * kTileI;
    const int64_t bucket = offsets[expert];
    const uint8_t * weights = w + int64_t(expert) * n_out * row_bytes;

    BF16Accum acc[kTokenTiles]{};

    const int w_row = threadIdx.x / 2;
    const int w_blk = threadIdx.x & 1;
    const uint8_t * w_row_ptr = weights + (n0 + w_row) * row_bytes;

    for (int k0 = 0; k0 < n_in; k0 += kStepK) {
        // Stage 128 x 64 IQ4_NL weight tile -> BF16 (256 threads = 128 rows x 2 blocks of 32).
        {
            const uint8_t * blk = w_row_ptr + ((k0 / 32) + w_blk) * 18;
            const float d = load_f16_device(blk);
            const uint8_t * qs = blk + 2;
            const uint32_t p0 = load_u32_unaligned(qs);
            const uint32_t p1 = load_u32_unaligned(qs + 4);
            const uint32_t p2 = load_u32_unaligned(qs + 8);
            const uint32_t p3 = load_u32_unaligned(qs + 12);
            auto decode4_lo = [&](uint32_t p) -> float4 {
                return make_float4(
                    d * iq4_f32_lut[p & 15u],
                    d * iq4_f32_lut[(p >> 8) & 15u],
                    d * iq4_f32_lut[(p >> 16) & 15u],
                    d * iq4_f32_lut[(p >> 24) & 15u]);
            };
            auto decode4_hi = [&](uint32_t p) -> float4 {
                return make_float4(
                    d * iq4_f32_lut[(p >> 4) & 15u],
                    d * iq4_f32_lut[(p >> 12) & 15u],
                    d * iq4_f32_lut[(p >> 20) & 15u],
                    d * iq4_f32_lut[(p >> 28) & 15u]);
            };
            const int base_span = w_blk * 4;
            weight_tile[bf16_tile_offset<kTileI>(w_row, base_span + 0)] =
                pack_bf16x8(decode4_lo(p0), decode4_lo(p1));
            weight_tile[bf16_tile_offset<kTileI>(w_row, base_span + 1)] =
                pack_bf16x8(decode4_lo(p2), decode4_lo(p3));
            weight_tile[bf16_tile_offset<kTileI>(w_row, base_span + 2)] =
                pack_bf16x8(decode4_hi(p0), decode4_hi(p1));
            weight_tile[bf16_tile_offset<kTileI>(w_row, base_span + 3)] =
                pack_bf16x8(decode4_hi(p2), decode4_hi(p3));
        }

        // Stage compact BF16 activation tile [kTileJ x 64] directly with zero gather.
        for (int idx = threadIdx.x; idx < kTileJ * kSpans; idx += kThreads) {
            const int tok = idx / kSpans;
            const int sp = idx % kSpans;
            uint4 val{};
            if (tok < take) {
                const int64_t j = bucket + a0 + tok;
                val = act_bf16[j * (n_in / 8) + (k0 / 8) + sp];
            }
            act_tile[bf16_tile_offset<kTileJ>(tok, sp)] = val;
        }
        __syncthreads();

        #pragma unroll
        for (int k16 = 0; k16 < kStepK / 16; ++k16) {
            const BF16Operand a =
                load_bf16_operand<kTileI>(weight_tile, row_base + (lane & 15), k16, half_wave);
            #pragma unroll
            for (int t = 0; t < kTokenTiles; ++t) {
                const BF16Operand b =
                    load_bf16_operand<kTileJ>(act_tile, t * 16 + (lane & 15), k16, half_wave);
                acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc[t]);
            }
        }
        __syncthreads();
    }

    // Coalesced smem-transposed epilogue matching production store_tile_coalesced.
    const int token_in_frag = lane & 15;
    if constexpr (kOutBF16) {
        constexpr int kStageStride = kTileI + 8;
        auto * stage = reinterpret_cast<uint16_t *>(smem);
        auto * dst_base = static_cast<uint16_t *>(out);
        const int sub_id = threadIdx.x / (kTileI / 8);
        const int col8 = threadIdx.x % (kTileI / 8);
        #pragma unroll
        for (int t = 0; t < kTokenTiles; ++t) {
            uint16_t * row_stage = stage + token_in_frag * kStageStride + row_base;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                row_stage[2 * e + half_wave] = bf16_rne(acc[t][e]);
            }
            __syncthreads();
            const int token = t * 16 + sub_id;
            if (token < take) {
                const int64_t j = bucket + a0 + token;
                const int64_t dst_row = int64_t(assign_rows[j]) * used + assign_slots[j];
                const uint4 v = reinterpret_cast<const uint4 *>(stage + sub_id * kStageStride)[col8];
                reinterpret_cast<uint4 *>(dst_base + dst_row * n_out + n0)[col8] = v;
            }
            if (t + 1 < kTokenTiles) __syncthreads();
        }
    } else {
        constexpr int kStageStride = kTileI + 4;
        auto * stage = reinterpret_cast<float *>(smem);
        auto * dst_base = static_cast<float *>(out);
        #pragma unroll
        for (int t = 0; t < kTokenTiles; ++t) {
            float * row_stage = stage + token_in_frag * kStageStride + row_base;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                row_stage[2 * e + half_wave] = acc[t][e];
            }
            __syncthreads();
            #pragma unroll
            for (int r = warp; r < 16; r += kWarps) {
                const int token = t * 16 + r;
                if (token < take) {
                    const int64_t j = bucket + a0 + token;
                    const int64_t dst_row = int64_t(assign_rows[j]) * used + assign_slots[j];
                    const float4 v = reinterpret_cast<const float4 *>(stage + r * kStageStride)[lane];
                    reinterpret_cast<float4 *>(dst_base + dst_row * n_out + n0)[lane] = v;
                }
            }
            if (t + 1 < kTokenTiles) __syncthreads();
        }
    }
#else
    (void)out; (void)act_bf16; (void)w; (void)row_bytes; (void)assign_rows;
    (void)assign_slots; (void)offsets; (void)used; (void)n_in; (void)n_out;
    (void)tiles; (void)table_idx; (void)table_byte_off;
#endif
}

template <bool kOutBF16>
void launch_bf16_down_proto(
    void * out, const void * act_bf16, const uint8_t * w, uint64_t row_bytes,
    const int32_t * assign_rows, const int32_t * assign_slots,
    const int32_t * offsets, int rows, int experts, int used,
    int n_in, int n_out, const void * tiles, const yuuka_moe_tiles_layout & layout,
    hipStream_t stream) {
    const unsigned ch_blocks = static_cast<unsigned>(n_out / kTileI);
    const uint64_t assignments = uint64_t(rows) * used;
    const uint64_t max_s16 = std::min(uint64_t(experts), assignments);
    const uint64_t cap_l32 = uint64_t(experts) + assignments / 32u;
    const uint64_t max_l32 = std::min((2u * assignments) / 33u, cap_l32);
    moe_down_iq4nl_bf16_wmma_kernel<16, kOutBF16>
        <<<dim3(ch_blocks, unsigned(max_s16)), kThreads, 0, stream>>>(
            out, static_cast<const uint4 *>(act_bf16), w, row_bytes,
            assign_rows, assign_slots, offsets, used, n_in, n_out,
            tiles, 0, layout.off_small16);
    if (max_l32 > 0) {
        moe_down_iq4nl_bf16_wmma_kernel<32, kOutBF16>
            <<<dim3(ch_blocks, unsigned(max_l32)), kThreads, 0, stream>>>(
                out, static_cast<const uint4 *>(act_bf16), w, row_bytes,
                assign_rows, assign_slots, offsets, used, n_in, n_out,
                tiles, 1, layout.off_large32);
    }
}

struct SnapshotMeta {
    std::string model_path;
    std::string tokens_path;
    std::string down_dtype;
    std::string assignment_layout;
    std::string gate_dtype;
    std::string up_dtype;
    int layer_idx = 0;
    int rows = 0;
    int hidden_size = 0;
    int expert_ffn_size = 0;
    int expert_count = 0;
    int expert_used_count = 0;
    int down_shard = 0;
    uint64_t down_absolute = 0;
    uint64_t down_bytes = 0;
    uint32_t gate_dtype_id = 0;
    uint32_t up_dtype_id = 0;
    int gate_shard = 0;
    uint64_t gate_absolute = 0;
    uint64_t gate_bytes = 0;
    int up_shard = 0;
    uint64_t up_absolute = 0;
    uint64_t up_bytes = 0;
    bool gate_fused = false;
    int gate_tile_j = 0;
    int down_tile_j = 0;
};


bool parse_json_str(const std::string & doc, const char * key, std::string & out) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t pos = doc.find(pat);
    if (pos == std::string::npos) return false;
    const size_t colon = doc.find(':', pos + pat.size());
    if (colon == std::string::npos) return false;
    const size_t q0 = doc.find('"', colon + 1);
    if (q0 == std::string::npos) return false;
    const size_t q1 = doc.find('"', q0 + 1);
    if (q1 == std::string::npos) return false;
    out = doc.substr(q0 + 1, q1 - q0 - 1);
    return true;
}

bool parse_json_u64(const std::string & doc, const char * key, uint64_t & out) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t pos = doc.find(pat);
    if (pos == std::string::npos) return false;
    const size_t colon = doc.find(':', pos + pat.size());
    if (colon == std::string::npos) return false;
    char * end = nullptr;
    out = std::strtoull(doc.c_str() + colon + 1, &end, 10);
    return end != doc.c_str() + colon + 1;
}

bool parse_json_bool(const std::string & doc, const char * key, bool & out) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t pos = doc.find(pat);
    if (pos == std::string::npos) return false;
    const size_t colon = doc.find(':', pos + pat.size());
    if (colon == std::string::npos) return false;
    const size_t value = doc.find_first_not_of(" \t\r\n", colon + 1);
    if (value == std::string::npos) return false;
    if (doc.compare(value, 4, "true") == 0) {
        out = true;
        return true;
    }
    if (doc.compare(value, 5, "false") == 0) {
        out = false;
        return true;
    }
    return false;
}

template <typename T>
std::vector<T> read_bin_file(const std::string & path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        std::exit(1);
    }
    const std::streamsize sz = ifs.tellg();
    if (sz < 0 || size_t(sz) % sizeof(T) != 0) {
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
        const ssize_t n = ::pread(fd, out.data() + done, bytes - done, static_cast<off_t>(offset + done));
        if (n <= 0) {
            std::fprintf(stderr, "pread failed on %s at %llu\n",
                         path.c_str(), static_cast<unsigned long long>(offset + done));
            ::close(fd);
            std::exit(1);
        }
        done += uint64_t(n);
    }
    ::close(fd);
    return out;
}

struct ErrorMetrics {
    double max_abs = 0.0;
    double rmse = 0.0;
    double cosine = 0.0;
};

ErrorMetrics compare_vs_ref(const std::vector<float> & got,
                            const std::vector<float> & ref,
                            const std::vector<int> & sample_slots,
                            int hidden) {
    double sum_sq_err = 0.0;
    double dot = 0.0, norm_g = 0.0, norm_r = 0.0;
    double max_abs = 0.0;
    uint64_t count = 0;
    for (size_t si = 0; si < sample_slots.size(); ++si) {
        const int slot = sample_slots[si];
        const float * g = got.data() + size_t(slot) * hidden;
        const float * r = ref.data() + si * hidden;
        for (int c = 0; c < hidden; ++c) {
            const double gv = g[c];
            const double rv = r[c];
            const double diff = std::fabs(gv - rv);
            if (diff > max_abs) max_abs = diff;
            sum_sq_err += diff * diff;
            dot += gv * rv;
            norm_g += gv * gv;
            norm_r += rv * rv;
            ++count;
        }
    }
    ErrorMetrics m{};
    m.max_abs = max_abs;
    m.rmse = std::sqrt(sum_sq_err / double(count));
    m.cosine = dot / (std::sqrt(norm_g) * std::sqrt(norm_r));
    return m;
}

uint64_t moe_row_bytes(uint32_t dtype_id, int n) {
    switch (dtype_id) {
        case YUUKA_DTYPE_IQ2_XXS: return uint64_t(n / 256) * 66;
        case YUUKA_DTYPE_IQ2_S:   return uint64_t(n / 256) * 82;
        case YUUKA_DTYPE_IQ3_XXS: return uint64_t(n / 256) * 98;
        case YUUKA_DTYPE_IQ3_S:   return uint64_t(n / 256) * 110;
        case YUUKA_DTYPE_IQ4_XS:  return uint64_t(n / 256) * 136;
        case YUUKA_DTYPE_IQ4_NL:  return uint64_t(n / 32) * 18;
        case YUUKA_DTYPE_Q2_0:    return uint64_t(n / 64) * 18;
        case YUUKA_DTYPE_Q4_K:    return uint64_t(n / 256) * 144;
        case YUUKA_DTYPE_Q5_K:    return uint64_t(n / 256) * 176;
        case YUUKA_DTYPE_Q6_K:    return uint64_t(n / 256) * 210;
        case YUUKA_DTYPE_Q8_0:    return uint64_t(n / 32) * 34;
        case YUUKA_DTYPE_F16:     return uint64_t(n) * 2;
        case YUUKA_DTYPE_BF16:    return uint64_t(n) * 2;
        case YUUKA_DTYPE_F32:     return uint64_t(n) * 4;
        default: return 0;
    }
}

struct GateUpTiles {
    std::vector<uint8_t> prod;
    int n_s16 = 0;
    int n_l32 = 0;
    int n_l64 = 0;
};

// Mirrors moe_route_build_tiles_kernel: deterministic ascending
// (expert, first, take) descriptors plus the int32[4] bucket header.
GateUpTiles build_gate_up_tiles(const std::vector<int32_t> & counts, int experts,
                                int rows, int used) {
    yuuka_moe_tiles_layout layout{};
    if (!yuuka_moe_tiles_compute_layout(uint64_t(rows), uint64_t(experts), uint64_t(used), &layout)) {
        std::fprintf(stderr, "tile layout overflow\n");
        std::exit(1);
    }
    GateUpTiles out;
    out.prod.assign(layout.total_bytes, 0);
    auto * s16 = reinterpret_cast<yuuka_moe_work_tile *>(out.prod.data() + layout.off_small16);
    auto * l32 = reinterpret_cast<yuuka_moe_work_tile *>(out.prod.data() + layout.off_large32);
    auto * l64 = reinterpret_cast<yuuka_moe_work_tile *>(out.prod.data() + layout.off_large64);
    for (int e = 0; e < experts; ++e) {
        const int c = counts[e];
        if (c <= 0) continue;
        if (c <= 16) {
            s16[out.n_s16++] = {e, 0, c};
        } else {
            for (int f = 0; f < c; f += 32) l32[out.n_l32++] = {e, f, std::min(32, c - f)};
            for (int f = 0; f < c; f += 64) l64[out.n_l64++] = {e, f, std::min(64, c - f)};
        }
    }
    const int32_t header[4] = {out.n_s16, out.n_l32, out.n_l64, 0};
    std::memcpy(out.prod.data(), header, sizeof(header));
    return out;
}

bool bytes_equal(const void * a, const void * b, size_t n, size_t * first) {
    const auto * pa = static_cast<const uint8_t *>(a);
    const auto * pb = static_cast<const uint8_t *>(b);
    for (size_t i = 0; i < n; ++i) {
        if (pa[i] != pb[i]) {
            if (first != nullptr) *first = i;
            return false;
        }
    }
    return true;
}

#if !defined(YUUKA_BENCH_IQ4_LDS_CONTROL)
__global__ void check_iq4_perm_lookup(int * failures) {
#if defined(__gfx1151__)
    const uint32_t byte = threadIdx.x;
    const uint32_t packed = byte | (((byte + 59) & 255u) << 8) |
        (((byte + 117) & 255u) << 16) | (((byte + 201) & 255u) << 24);
    uint32_t refs[2]{};
    for (int i = 0; i < 4; ++i) {
        refs[0] |= uint32_t(uint8_t(k_values_iq4nl[(packed >> (8 * i)) & 15u])) << (8 * i);
        refs[1] |= uint32_t(uint8_t(k_values_iq4nl[(packed >> (8 * i + 4)) & 15u])) << (8 * i);
    }
    failures[byte] = yuuka_iq::iq4nl_perm_lookup4(packed) != refs[0] ||
                     yuuka_iq::iq4nl_perm_lookup4(packed >> 4) != refs[1];
#else
    failures[threadIdx.x] = 1;
#endif
}

bool verify_iq4_perm_lookup(hipStream_t stream) {
    std::array<int, 256> failures{};
    int * device_failures = nullptr;
    HIP_CHECK(hipMalloc(&device_failures, sizeof(failures)));
    check_iq4_perm_lookup<<<1, failures.size(), 0, stream>>>(device_failures);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipMemcpy(failures.data(), device_failures, sizeof(failures), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(device_failures));
    const auto mismatch = std::find(failures.begin(), failures.end(), 1);
    if (mismatch != failures.end()) {
        std::fprintf(stderr, "IQ4_NL perm LUT differs for packed byte pattern %td\n", mismatch - failures.begin());
        return false;
    }
    std::printf("iq4_perm_lookup=exact patterns=%zu\n", failures.size());
    return true;
}
#endif

template <typename T>
T * upload_replay_buffer(const std::vector<T> & data) {
    T * dev = nullptr;
    const size_t bytes = data.size() * sizeof(T);
    HIP_CHECK(hipMalloc(&dev, bytes));
    HIP_CHECK(hipMemcpy(dev, data.data(), bytes, hipMemcpyHostToDevice));
    return dev;
}

int run_iq4_down(const std::string & dump_dir, const SnapshotMeta & meta, int warmup, int reps) {
    if (meta.assignment_layout != "compact_routing_compact_act") {
        std::fprintf(stderr, "IQ4_NL down replay needs compact_routing_compact_act\n");
        return 1;
    }
    const int ffn = meta.expert_ffn_size;
    const int hidden = meta.hidden_size;
    const int experts = meta.expert_count;
    const size_t slots = size_t(meta.rows) * meta.expert_used_count;
    const uint64_t row_bytes = uint64_t(ffn / 32) * 18;
    const auto q8 = read_bin_file<int8_t>(dump_dir + "/moe_q8.i8");
    const auto ds = read_bin_file<float2>(dump_dir + "/moe_ds.f32x2");
    const auto reference = read_bin_file<float>(dump_dir + "/moe_out_ref.f32");
    const auto counts = read_bin_file<int32_t>(dump_dir + "/moe_counts.i32");
    const auto offsets = read_bin_file<int32_t>(dump_dir + "/moe_offsets.i32");
    const auto assign_rows = read_bin_file<int32_t>(dump_dir + "/assign_rows.i32");
    const auto assign_slots = read_bin_file<int32_t>(dump_dir + "/assign_slots.i32");
    if (q8.size() != slots * ffn || ds.size() != slots * (ffn / 32) ||
        reference.size() != slots * hidden || counts.size() != size_t(experts) ||
        offsets.size() != size_t(experts) || assign_rows.size() != slots || assign_slots.size() != slots ||
        meta.down_bytes != uint64_t(experts) * hidden * row_bytes) {
        std::fprintf(stderr, "invalid IQ4_NL down snapshot buffer sizes\n");
        return 1;
    }
    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));
#if !defined(YUUKA_BENCH_IQ4_LDS_CONTROL)
    constexpr const char * variant = "perm";
    if (!verify_iq4_perm_lookup(stream)) {
        HIP_CHECK(hipStreamDestroy(stream));
        return 1;
    }
#else
    constexpr const char * variant = "lds";
#endif
    const auto weights = pread_tensor(resolve_shard_path(meta.model_path, meta.down_shard),
                                      meta.down_absolute, meta.down_bytes);
    const GateUpTiles tiles = build_gate_up_tiles(counts, experts, meta.rows, meta.expert_used_count);
    auto * d_q8 = upload_replay_buffer(q8);
    auto * d_ds = upload_replay_buffer(ds);
    auto * d_weights = upload_replay_buffer(weights);
    auto * d_counts = upload_replay_buffer(counts);
    auto * d_offsets = upload_replay_buffer(offsets);
    auto * d_rows = upload_replay_buffer(assign_rows);
    auto * d_slots = upload_replay_buffer(assign_slots);
    auto * d_tiles = upload_replay_buffer(tiles.prod);
    float * d_out = nullptr;
    const size_t output_bytes = reference.size() * sizeof(float);
    HIP_CHECK(hipMalloc(&d_out, output_bytes));
    const auto launch = [&]() {
        const int st = yuuka::launch_moe_down_mmq(
            d_q8, d_ds, d_weights, d_counts, d_rows, d_slots, d_out, meta.rows, experts,
            meta.expert_used_count, hidden, ffn, row_bytes, YUUKA_DTYPE_IQ4_NL, meta.down_tile_j,
            d_offsets, stream, d_tiles, YUUKA_OP_FLAG_MOE_COMPACT_ACT);
        if (st != YUUKA_OK) {
            std::fprintf(stderr, "IQ4_NL down replay launch rejected: %d\n", st);
            std::exit(2);
        }
        HIP_CHECK(hipGetLastError());
    };

    HIP_CHECK(hipMemsetAsync(d_out, 0xa5, output_bytes, stream));
    launch();
    HIP_CHECK(hipStreamSynchronize(stream));
    std::vector<float> out(reference.size());
    HIP_CHECK(hipMemcpy(out.data(), d_out, output_bytes, hipMemcpyDeviceToHost));
    size_t first = 0;
    const bool exact = bytes_equal(out.data(), reference.data(), output_bytes, &first);
    std::printf("iq4_down variant=%s layer=%d rows=%d tile_j=%d s16=%d l32=%d l64=%d\n",
                variant, meta.layer_idx, meta.rows, meta.down_tile_j,
                tiles.n_s16, tiles.n_l32, tiles.n_l64);
    if (exact) {
        hipEvent_t begin = nullptr, end = nullptr;
        HIP_CHECK(hipEventCreate(&begin));
        HIP_CHECK(hipEventCreate(&end));
        for (int w = 0; w < warmup; ++w) launch();
        HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> samples(reps);
        for (float & sample : samples) {
            HIP_CHECK(hipEventRecord(begin, stream));
            launch();
            HIP_CHECK(hipEventRecord(end, stream));
            HIP_CHECK(hipEventSynchronize(end));
            HIP_CHECK(hipEventElapsedTime(&sample, begin, end));
        }
        std::sort(samples.begin(), samples.end());
        std::printf("iq4_down_reference=exact median_ms=%.4f reps=%d\n", samples[reps / 2], reps);
        HIP_CHECK(hipEventDestroy(begin));
        HIP_CHECK(hipEventDestroy(end));
    } else {
        std::fprintf(stderr, "IQ4_NL down replay differs from production at byte %zu\n", first);
    }

    HIP_CHECK(hipStreamDestroy(stream));
    void * buffers[] = {d_q8, d_ds, d_weights, d_counts, d_offsets, d_rows, d_slots, d_tiles, d_out};
    for (void * buf : buffers) HIP_CHECK(hipFree(buf));
    return exact ? 0 : 1;
}

// Replays the production fused gate/up SwiGLU Q8 MMQ launch from a frozen
// snapshot and checks moe_q8.i8 / moe_ds.f32x2 bit for bit before timing the
// J=16 bucket, the J=32 bucket, and the production mixed launch.
int run_gate_up(const std::string & dump_dir, int warmup, int reps) {
    std::ifstream mfs(dump_dir + "/meta.json");
    if (!mfs) {
        std::fprintf(stderr, "cannot open %s/meta.json\n", dump_dir.c_str());
        return 1;
    }
    std::stringstream ss;
    ss << mfs.rdbuf();
    const std::string doc = ss.str();

    SnapshotMeta meta{};
    uint64_t tmp = 0;
    auto parse_int = [&](const char * key, int & dst) -> bool {
        uint64_t v = 0;
        if (!parse_json_u64(doc, key, v)) return false;
        dst = int(v);
        return true;
    };
    auto parse_u32 = [&](const char * key, uint32_t & dst) -> bool {
        uint64_t v = 0;
        if (!parse_json_u64(doc, key, v)) return false;
        dst = uint32_t(v);
        return true;
    };
    if (!parse_json_str(doc, "model_path", meta.model_path) ||
        !parse_json_str(doc, "assignment_layout", meta.assignment_layout) ||
        !parse_json_str(doc, "gate_dtype", meta.gate_dtype) ||
        !parse_json_str(doc, "up_dtype", meta.up_dtype) ||
        !parse_json_u64(doc, "layer_idx", tmp) ||
        !parse_int("rows", meta.rows) ||
        !parse_int("hidden_size", meta.hidden_size) ||
        !parse_int("expert_ffn_size", meta.expert_ffn_size) ||
        !parse_int("expert_count", meta.expert_count) ||
        !parse_int("expert_used_count", meta.expert_used_count) ||
        !parse_u32("gate_dtype_id", meta.gate_dtype_id) ||
        !parse_u32("up_dtype_id", meta.up_dtype_id) ||
        !parse_int("gate_shard", meta.gate_shard) ||
        !parse_json_u64(doc, "gate_absolute", meta.gate_absolute) ||
        !parse_json_u64(doc, "gate_bytes", meta.gate_bytes) ||
        !parse_int("up_shard", meta.up_shard) ||
        !parse_json_u64(doc, "up_absolute", meta.up_absolute) ||
        !parse_json_u64(doc, "up_bytes", meta.up_bytes) ||
        !parse_json_bool(doc, "gate_fused", meta.gate_fused) ||
        !parse_int("gate_tile_j", meta.gate_tile_j)) {
        std::fprintf(stderr, "failed parsing gate/up fields in meta.json\n");
        return 1;
    }
    meta.layer_idx = int(tmp);

    if (meta.assignment_layout != "compact_routing_compact_act") {
        std::fprintf(stderr, "gate/up replay needs compact_routing_compact_act, got %s\n",
                     meta.assignment_layout.c_str());
        return 1;
    }
    if (!meta.gate_fused || (meta.gate_tile_j != 16 && meta.gate_tile_j != 32)) {
        std::fprintf(stderr, "snapshot is not a fused J=16/J=32 gate/up launch (fused=%d tile_j=%d)\n",
                     int(meta.gate_fused), meta.gate_tile_j);
        return 1;
    }
    if (meta.gate_dtype_id != meta.up_dtype_id) {
        std::fprintf(stderr, "gate/up dtypes differ: %u vs %u\n",
                     meta.gate_dtype_id, meta.up_dtype_id);
        return 1;
    }

    const int rows = meta.rows;
    const int hidden = meta.hidden_size;
    const int ffn = meta.expert_ffn_size;
    const int experts = meta.expert_count;
    const int used = meta.expert_used_count;
    const int64_t slots = int64_t(rows) * used;
    const uint64_t row_bytes = moe_row_bytes(meta.gate_dtype_id, hidden);
    const uint64_t tensor_bytes = uint64_t(experts) * uint64_t(ffn) * row_bytes;
    if (row_bytes == 0 || hidden % 32 != 0 || meta.gate_bytes != tensor_bytes ||
        meta.up_bytes != tensor_bytes) {
        std::fprintf(stderr,
                     "gate/up tensor size mismatch: row_bytes=%llu gate=%llu up=%llu expected=%llu\n",
                     static_cast<unsigned long long>(row_bytes),
                     static_cast<unsigned long long>(meta.gate_bytes),
                     static_cast<unsigned long long>(meta.up_bytes),
                     static_cast<unsigned long long>(tensor_bytes));
        return 1;
    }

    const auto x_q8 = read_bin_file<int8_t>(dump_dir + "/x_q8.i8");
    const auto x_ds = read_bin_file<float2>(dump_dir + "/x_ds.f32x2");
    const auto snap_q8 = read_bin_file<int8_t>(dump_dir + "/moe_q8.i8");
    const auto snap_ds = read_bin_file<float2>(dump_dir + "/moe_ds.f32x2");
    const auto counts = read_bin_file<int32_t>(dump_dir + "/moe_counts.i32");
    const auto offsets = read_bin_file<int32_t>(dump_dir + "/moe_offsets.i32");
    const auto assign_rows = read_bin_file<int32_t>(dump_dir + "/assign_rows.i32");
    const auto assign_slots = read_bin_file<int32_t>(dump_dir + "/assign_slots.i32");
    auto expect_size = [&](const char * what, size_t got, size_t want) {
        if (got != want) {
            std::fprintf(stderr, "%s: size %zu != %zu\n", what, got, want);
            std::exit(1);
        }
    };
    expect_size("x_q8", x_q8.size(), size_t(rows) * hidden);
    expect_size("x_ds", x_ds.size(), size_t(rows) * (hidden / 32));
    expect_size("moe_q8", snap_q8.size(), size_t(slots) * ffn);
    expect_size("moe_ds", snap_ds.size(), size_t(slots) * (ffn / 32));
    expect_size("moe_counts", counts.size(), size_t(experts));
    expect_size("moe_offsets", offsets.size(), size_t(experts));
    expect_size("assign_rows", assign_rows.size(), size_t(slots));
    expect_size("assign_slots", assign_slots.size(), size_t(slots));

    const std::string gate_path = resolve_shard_path(meta.model_path, meta.gate_shard);
    const std::string up_path = resolve_shard_path(meta.model_path, meta.up_shard);
    const auto gate_w = pread_tensor(gate_path, meta.gate_absolute, meta.gate_bytes);
    const auto up_w = pread_tensor(up_path, meta.up_absolute, meta.up_bytes);

    const GateUpTiles tiles = build_gate_up_tiles(counts, experts, rows, used);

    int8_t * d_xq8 = nullptr;
    float2 * d_xds = nullptr;
    uint8_t * d_gw = nullptr;
    uint8_t * d_uw = nullptr;
    int32_t * d_counts = nullptr;
    int32_t * d_offsets = nullptr;
    int32_t * d_ar = nullptr;
    int32_t * d_as = nullptr;
    void * d_tiles = nullptr;
    int8_t * d_act_q8 = nullptr;
    float2 * d_act_ds = nullptr;
    HIP_CHECK(hipMalloc(&d_xq8, x_q8.size()));
    HIP_CHECK(hipMalloc(&d_xds, x_ds.size() * sizeof(float2)));
    HIP_CHECK(hipMalloc(&d_gw, gate_w.size()));
    HIP_CHECK(hipMalloc(&d_uw, up_w.size()));
    HIP_CHECK(hipMalloc(&d_counts, counts.size() * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_offsets, offsets.size() * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_ar, assign_rows.size() * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_as, assign_slots.size() * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_tiles, tiles.prod.size()));
    HIP_CHECK(hipMalloc(&d_act_q8, size_t(slots) * ffn));
    HIP_CHECK(hipMalloc(&d_act_ds, size_t(slots) * (ffn / 32) * sizeof(float2)));
    HIP_CHECK(hipMemcpy(d_xq8, x_q8.data(), x_q8.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_xds, x_ds.data(), x_ds.size() * sizeof(float2), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_gw, gate_w.data(), gate_w.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_uw, up_w.data(), up_w.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_counts, counts.data(), counts.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_offsets, offsets.data(), offsets.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_ar, assign_rows.data(), assign_rows.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_as, assign_slots.data(), assign_slots.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_tiles, tiles.prod.data(), tiles.prod.size(), hipMemcpyHostToDevice));

    hipStream_t stream = nullptr;
    hipEvent_t ev0 = nullptr, ev1 = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));

    auto set_header = [&](int32_t h0, int32_t h1, int32_t h2) {
        const int32_t header[4] = {h0, h1, h2, 0};
        HIP_CHECK(hipMemcpy(d_tiles, header, sizeof(header), hipMemcpyHostToDevice));
    };
    auto launch = [&]() {
        const int st = yuuka::launch_moe_gate_up_swiglu_q8_mmq(
            d_xq8, d_xds, d_gw, d_uw, d_counts, d_ar, d_as, d_act_q8, d_act_ds,
            rows, experts, used, hidden, ffn, row_bytes, meta.gate_dtype_id,
            meta.gate_tile_j, d_offsets, stream, d_tiles,
            YUUKA_OP_FLAG_MOE_COMPACT_ACT);
        if (st != YUUKA_OK) {
            std::fprintf(stderr, "launch_moe_gate_up_swiglu_q8_mmq failed: %d\n", st);
            std::exit(1);
        }
        HIP_CHECK(hipGetLastError());
    };

    // Replay the production launch and require bitwise agreement with the
    // snapshot before any timing.
    set_header(tiles.n_s16, tiles.n_l32, tiles.n_l64);
    launch();
    HIP_CHECK(hipStreamSynchronize(stream));
    std::vector<int8_t> got_q8(size_t(slots) * ffn);
    std::vector<float2> got_ds(size_t(slots) * (ffn / 32));
    HIP_CHECK(hipMemcpy(got_q8.data(), d_act_q8, got_q8.size(), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(got_ds.data(), d_act_ds, got_ds.size() * sizeof(float2), hipMemcpyDeviceToHost));
    size_t q8_diff = 0, ds_diff = 0;
    const bool q8_ok = bytes_equal(got_q8.data(), snap_q8.data(), got_q8.size(), &q8_diff);
    const bool ds_ok = bytes_equal(got_ds.data(), snap_ds.data(), got_ds.size() * sizeof(float2), &ds_diff);

    auto measure = [&](int32_t h0, int32_t h1, int32_t h2) -> double {
        set_header(h0, h1, h2);
        for (int w = 0; w < warmup; ++w) launch();
        HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> ms;
        ms.reserve(reps);
        for (int r = 0; r < reps; ++r) {
            HIP_CHECK(hipEventRecord(ev0, stream));
            launch();
            HIP_CHECK(hipEventRecord(ev1, stream));
            HIP_CHECK(hipEventSynchronize(ev1));
            float elapsed = 0.0f;
            HIP_CHECK(hipEventElapsedTime(&elapsed, ev0, ev1));
            ms.push_back(elapsed);
        }
        std::sort(ms.begin(), ms.end());
        return double(ms[reps / 2]);
    };

    const double t_prod = measure(tiles.n_s16, tiles.n_l32, tiles.n_l64);
    const double t_j16 = measure(tiles.n_s16, 0, 0);
    const double t_j32 = tiles.n_l32 > 0 ? measure(0, tiles.n_l32, 0) : 0.0;

    std::printf("gate_up layer=%d gate=%s up=%s tile_j=%d rows=%d slots=%lld\n",
                meta.layer_idx, meta.gate_dtype.c_str(), meta.up_dtype.c_str(),
                meta.gate_tile_j, rows, static_cast<long long>(slots));
    std::printf("tiles s16=%d l32=%d l64=%d\n", tiles.n_s16, tiles.n_l32, tiles.n_l64);
    if (q8_ok) {
        std::printf("replay moe_q8=OK\n");
    } else {
        std::printf("replay moe_q8=MISMATCH offset=%zu\n", q8_diff);
    }
    if (ds_ok) {
        std::printf("replay moe_ds=OK\n");
    } else {
        std::printf("replay moe_ds=MISMATCH offset=%zu\n", ds_diff);
    }
    if (tiles.n_l32 > 0) {
        std::printf("latency(median of %d): J16=%.4f J32=%.4f production=%.4f ms\n",
                    reps, t_j16, t_j32, t_prod);
    } else {
        std::printf("latency(median of %d): J16=%.4f J32=n/a production=%.4f ms\n",
                    reps, t_j16, t_prod);
    }

    HIP_CHECK(hipEventDestroy(ev0));
    HIP_CHECK(hipEventDestroy(ev1));
    HIP_CHECK(hipStreamDestroy(stream));
    HIP_CHECK(hipFree(d_xq8));
    HIP_CHECK(hipFree(d_xds));
    HIP_CHECK(hipFree(d_gw));
    HIP_CHECK(hipFree(d_uw));
    HIP_CHECK(hipFree(d_counts));
    HIP_CHECK(hipFree(d_offsets));
    HIP_CHECK(hipFree(d_ar));
    HIP_CHECK(hipFree(d_as));
    HIP_CHECK(hipFree(d_tiles));
    HIP_CHECK(hipFree(d_act_q8));
    HIP_CHECK(hipFree(d_act_ds));
    return (q8_ok && ds_ok) ? 0 : 1;
}

} // namespace

int main(int argc, char ** argv) {
    std::string dump_dir;
    int warmup = 5;
    int reps = 30;
    int ref_slots_limit = 256;
    bool gate_up = false;
    bool replay_down = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dump-dir") == 0 && i + 1 < argc) {
            dump_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            warmup = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc) {
            reps = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--ref-slots") == 0 && i + 1 < argc) {
            ref_slots_limit = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--gate-up") == 0) {
            gate_up = true;
        } else if (std::strcmp(argv[i], "--replay-down") == 0) {
            replay_down = true;
        } else {
            std::fprintf(stderr,
                         "Usage: %s --dump-dir <dir> [--gate-up|--replay-down] [--warmup N] [--reps N] [--ref-slots N]\n",
                         argv[0]);
            return 2;
        }
    }
    if (dump_dir.empty() || warmup < 0 || reps <= 0 || ref_slots_limit <= 0 || (gate_up && replay_down)) {
        std::fprintf(stderr,
                     "Usage: %s --dump-dir <dir> [--gate-up|--replay-down] [--warmup N] [--reps N] [--ref-slots N]\n",
                     argv[0]);
        return 2;
    }
    if (gate_up) {
        return run_gate_up(dump_dir, warmup, reps);
    }
    std::ifstream mfs(dump_dir + "/meta.json");
    if (!mfs) {
        std::fprintf(stderr, "cannot open %s/meta.json\n", dump_dir.c_str());
        return 1;
    }
    std::stringstream ss;
    ss << mfs.rdbuf();
    const std::string doc = ss.str();

    SnapshotMeta meta{};
    uint64_t tmp = 0;
    if (!parse_json_str(doc, "model_path", meta.model_path) ||
        !parse_json_str(doc, "down_dtype", meta.down_dtype) ||
        !parse_json_str(doc, "assignment_layout", meta.assignment_layout) ||
        !parse_json_u64(doc, "layer_idx", tmp)) {
        std::fprintf(stderr, "failed parsing meta.json\n");
        return 1;
    }
    meta.layer_idx = int(tmp);
    parse_json_str(doc, "tokens_path", meta.tokens_path);
    auto parse_int = [&](const char * key, int & dst) -> bool {
        uint64_t v = 0;
        if (!parse_json_u64(doc, key, v)) return false;
        dst = int(v);
        return true;
    };
    if (!parse_int("rows", meta.rows) ||
        !parse_int("hidden_size", meta.hidden_size) ||
        !parse_int("expert_ffn_size", meta.expert_ffn_size) ||
        !parse_int("expert_count", meta.expert_count) ||
        !parse_int("expert_used_count", meta.expert_used_count) ||
        !parse_int("down_shard", meta.down_shard) ||
        !parse_json_u64(doc, "down_absolute", meta.down_absolute) ||
        !parse_json_u64(doc, "down_bytes", meta.down_bytes)) {
        std::fprintf(stderr, "failed parsing numeric fields in meta.json\n");
        return 1;
    }

    if (meta.down_dtype != "IQ4_NL") {
        std::fprintf(stderr, "prototype gate expects IQ4_NL down layer, got %s\n", meta.down_dtype.c_str());
        return 1;
    }
    if (meta.rows <= 0 || meta.hidden_size <= 0 || meta.expert_ffn_size <= 0 ||
        meta.expert_count <= 0 || meta.expert_used_count <= 0 ||
        meta.hidden_size % 128 != 0 || meta.expert_ffn_size % 64 != 0) {
        std::fprintf(stderr, "unsupported prototype gate dimensions rows=%d hidden=%d ffn=%d experts=%d used=%d\n",
                     meta.rows, meta.hidden_size, meta.expert_ffn_size,
                     meta.expert_count, meta.expert_used_count);
        return 1;
    }
    if (replay_down) {
        if (!parse_int("down_tile_j", meta.down_tile_j)) {
            std::fprintf(stderr, "missing down_tile_j in IQ4_NL down metadata\n");
            return 1;
        }
        return run_iq4_down(dump_dir, meta, warmup, reps);
    }

    const int rows = meta.rows;
    const int hidden = meta.hidden_size;
    const int ffn = meta.expert_ffn_size;
    const int experts = meta.expert_count;
    const int used = meta.expert_used_count;
    const int slots = rows * used;
    const uint64_t ffn_row_bytes = uint64_t(ffn / 32) * 18u;

    const auto swiglu_raw = read_bin_file<float>(dump_dir + "/swiglu_fp32.f32");
    const auto counts = read_bin_file<int32_t>(dump_dir + "/moe_counts.i32");
    const auto offsets = read_bin_file<int32_t>(dump_dir + "/moe_offsets.i32");
    const auto assign_rows = read_bin_file<int32_t>(dump_dir + "/assign_rows.i32");
    const auto assign_slots = read_bin_file<int32_t>(dump_dir + "/assign_slots.i32");
    const std::string shard_path = resolve_shard_path(meta.model_path, meta.down_shard);
    const auto down_weights = pread_tensor(shard_path, meta.down_absolute, meta.down_bytes);

    // Arrange SwiGLU FP32 activations in compact assignment order so both paths
    // start from identical pre-quantization FP32 inputs.
    std::vector<float> compact_swiglu(size_t(slots) * ffn);
    if (meta.assignment_layout == "compact_routing_compact_act") {
        compact_swiglu = swiglu_raw;
    } else {
        for (int j = 0; j < slots; ++j) {
            const int slot = assign_rows[j] * used + assign_slots[j];
            std::memcpy(compact_swiglu.data() + size_t(j) * ffn,
                        swiglu_raw.data() + size_t(slot) * ffn,
                        size_t(ffn) * sizeof(float));
        }
    }

    // Build work-tile descriptors (identical to moe_route_build_tiles_kernel).
    yuuka_moe_tiles_layout layout{};
    if (!yuuka_moe_tiles_compute_layout(uint64_t(rows), uint64_t(experts), uint64_t(used), &layout)) {
        std::fprintf(stderr, "tile layout overflow\n");
        return 1;
    }
    std::vector<uint8_t> host_tiles(layout.total_bytes, 0);
    int32_t n_s16 = 0, n_l32 = 0, n_l64 = 0;
    auto * s16 = reinterpret_cast<yuuka_moe_work_tile *>(host_tiles.data() + layout.off_small16);
    auto * l32 = reinterpret_cast<yuuka_moe_work_tile *>(host_tiles.data() + layout.off_large32);
    auto * l64 = reinterpret_cast<yuuka_moe_work_tile *>(host_tiles.data() + layout.off_large64);
    for (int e = 0; e < experts; ++e) {
        const int c = counts[e];
        if (c <= 0) continue;
        if (c <= 16) {
            s16[n_s16++] = {e, 0, c};
        } else {
            for (int f = 0; f < c; f += 32) l32[n_l32++] = {e, f, std::min(32, c - f)};
            for (int f = 0; f < c; f += 64) l64[n_l64++] = {e, f, std::min(64, c - f)};
        }
    }
    int32_t header[4] = {n_s16, n_l32, n_l64, 0};
    std::memcpy(host_tiles.data(), header, sizeof(header));

    // Compute exact CPU FP32 reference on sampled compact assignments.
    const int n_sample = std::min(slots, ref_slots_limit);
    std::vector<int> sample_j(n_sample);
    std::vector<int> sample_slots(n_sample);
    std::vector<int> sample_expert(n_sample);
    std::vector<int> j_to_expert(slots, -1);
    for (int e = 0; e < experts; ++e) {
        for (int k = 0; k < counts[e]; ++k) {
            j_to_expert[offsets[e] + k] = e;
        }
    }
    for (int i = 0; i < n_sample; ++i) {
        const int j = int((uint64_t(i) * slots) / uint64_t(n_sample));
        sample_j[i] = j;
        sample_slots[i] = assign_rows[j] * used + assign_slots[j];
        sample_expert[i] = j_to_expert[j];
    }
    std::vector<float> cpu_ref(size_t(n_sample) * hidden, 0.0f);
    for (int si = 0; si < n_sample; ++si) {
        const int e = sample_expert[si];
        const float * x = compact_swiglu.data() + size_t(sample_j[si]) * ffn;
        const uint8_t * exp_w = down_weights.data() + size_t(e) * hidden * ffn_row_bytes;
        for (int ch = 0; ch < hidden; ++ch) {
            const uint8_t * wrow = exp_w + size_t(ch) * ffn_row_bytes;
            double acc = 0.0;
            for (int b = 0; b < ffn / 32; ++b) {
                const uint8_t * blk = wrow + b * 18;
                uint16_t dh = 0;
                std::memcpy(&dh, blk, 2);
                const double d = double(fp16_to_f32_host(dh));
                const uint8_t * qs = blk + 2;
                const float * xb = x + b * 32;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t byte = qs[i];
                    acc += d * double(kIQ4NLHost[byte & 15u]) * double(xb[i]);
                    acc += d * double(kIQ4NLHost[byte >> 4]) * double(xb[i + 16]);
                }
            }
            cpu_ref[size_t(si) * hidden + ch] = float(acc);
        }
    }

    // Allocate device buffers.
    float * d_swiglu = nullptr;
    int8_t * d_q8 = nullptr;
    float2 * d_ds = nullptr;
    uint16_t * d_bf16 = nullptr;
    uint8_t * d_down_w = nullptr;
    int32_t * d_counts = nullptr, * d_offsets = nullptr, * d_ar = nullptr, * d_as = nullptr;
    void * d_tiles = nullptr;
    float * d_out_mmq = nullptr, * d_out_bf16_proto = nullptr;
    uint16_t * d_out_mmq_bf16 = nullptr, * d_out_proto_bf16 = nullptr;

    HIP_CHECK(hipMalloc(&d_swiglu, compact_swiglu.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_q8, size_t(slots) * ffn));
    HIP_CHECK(hipMalloc(&d_ds, size_t(slots) * (ffn / 32) * sizeof(float2)));
    HIP_CHECK(hipMalloc(&d_bf16, size_t(slots) * ffn * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_down_w, down_weights.size()));
    HIP_CHECK(hipMalloc(&d_counts, counts.size() * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_offsets, offsets.size() * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_ar, assign_rows.size() * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_as, assign_slots.size() * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_tiles, host_tiles.size()));
    HIP_CHECK(hipMalloc(&d_out_mmq, size_t(slots) * hidden * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_out_bf16_proto, size_t(slots) * hidden * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_out_mmq_bf16, size_t(slots) * hidden * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_out_proto_bf16, size_t(slots) * hidden * sizeof(uint16_t)));

    HIP_CHECK(hipMemcpy(d_swiglu, compact_swiglu.data(), compact_swiglu.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_down_w, down_weights.data(), down_weights.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_counts, counts.data(), counts.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_offsets, offsets.data(), offsets.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_ar, assign_rows.data(), assign_rows.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_as, assign_slots.data(), assign_slots.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_tiles, host_tiles.data(), host_tiles.size(), hipMemcpyHostToDevice));

    hipStream_t stream = nullptr;
    hipEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));
    HIP_CHECK(hipEventCreate(&ev2));

    auto run_mmq = [&](bool out_bf16) {
        yuuka::launch_quantize_q8_1(d_q8, d_ds, d_swiglu, uint64_t(ffn), uint64_t(slots), stream);
        const uint32_t flags = YUUKA_OP_FLAG_MOE_COMPACT_ACT | (out_bf16 ? YUUKA_OP_FLAG_MOE_OUT_BF16 : 0u);
        const int st = yuuka::launch_moe_down_mmq(
            d_q8, d_ds, d_down_w, d_counts, d_ar, d_as,
            out_bf16 ? static_cast<void *>(d_out_mmq_bf16) : static_cast<void *>(d_out_mmq),
            rows, experts, used, hidden, ffn, ffn_row_bytes,
            YUUKA_DTYPE_IQ4_NL, 16, d_offsets, stream, d_tiles, flags);
        if (st != YUUKA_OK) {
            std::fprintf(stderr, "launch_moe_down_mmq failed: %d\n", st);
            std::exit(1);
        }
        HIP_CHECK(hipGetLastError());
    };

    auto run_proto = [&](bool out_bf16) {
        launch_cast_f32_to_bf16_proto(d_bf16, d_swiglu, uint64_t(slots) * ffn, stream);
        if (out_bf16) {
            launch_bf16_down_proto<true>(
                d_out_proto_bf16, d_bf16, d_down_w, ffn_row_bytes,
                d_ar, d_as, d_offsets, rows, experts, used, ffn, hidden,
                d_tiles, layout, stream);
        } else {
            launch_bf16_down_proto<false>(
                d_out_bf16_proto, d_bf16, d_down_w, ffn_row_bytes,
                d_ar, d_as, d_offsets, rows, experts, used, ffn, hidden,
                d_tiles, layout, stream);
        }
        HIP_CHECK(hipGetLastError());
    };

    // Correctness capture (FP32 output) before timing.
    run_mmq(false);
    run_proto(false);
    HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<float> h_mmq(size_t(slots) * hidden);
    std::vector<float> h_proto(size_t(slots) * hidden);
    HIP_CHECK(hipMemcpy(h_mmq.data(), d_out_mmq, h_mmq.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_proto.data(), d_out_bf16_proto, h_proto.size() * sizeof(float), hipMemcpyDeviceToHost));

    const ErrorMetrics err_mmq = compare_vs_ref(h_mmq, cpu_ref, sample_slots, hidden);
    const ErrorMetrics err_proto = compare_vs_ref(h_proto, cpu_ref, sample_slots, hidden);

    auto measure = [&](auto fn_conv, auto fn_kern) {
        for (int w = 0; w < warmup; ++w) {
            fn_conv();
            fn_kern();
        }
        HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> conv_ms, kern_ms, tot_ms;
        conv_ms.reserve(reps);
        kern_ms.reserve(reps);
        tot_ms.reserve(reps);
        for (int r = 0; r < reps; ++r) {
            HIP_CHECK(hipEventRecord(ev0, stream));
            fn_conv();
            HIP_CHECK(hipEventRecord(ev1, stream));
            fn_kern();
            HIP_CHECK(hipEventRecord(ev2, stream));
            HIP_CHECK(hipEventSynchronize(ev2));
            float c = 0.0f, k = 0.0f, t = 0.0f;
            HIP_CHECK(hipEventElapsedTime(&c, ev0, ev1));
            HIP_CHECK(hipEventElapsedTime(&k, ev1, ev2));
            HIP_CHECK(hipEventElapsedTime(&t, ev0, ev2));
            conv_ms.push_back(c);
            kern_ms.push_back(k);
            tot_ms.push_back(t);
        }
        std::sort(conv_ms.begin(), conv_ms.end());
        std::sort(kern_ms.begin(), kern_ms.end());
        std::sort(tot_ms.begin(), tot_ms.end());
        return std::array<float, 3>{conv_ms[reps / 2], kern_ms[reps / 2], tot_ms[reps / 2]};
    };

    const auto mmq_f32_t = measure(
        [&]() { yuuka::launch_quantize_q8_1(d_q8, d_ds, d_swiglu, uint64_t(ffn), uint64_t(slots), stream); },
        [&]() {
            yuuka::launch_moe_down_mmq(
                d_q8, d_ds, d_down_w, d_counts, d_ar, d_as, d_out_mmq,
                rows, experts, used, hidden, ffn, ffn_row_bytes,
                YUUKA_DTYPE_IQ4_NL, 16, d_offsets, stream, d_tiles,
                YUUKA_OP_FLAG_MOE_COMPACT_ACT);
        });
    const auto proto_f32_t = measure(
        [&]() { launch_cast_f32_to_bf16_proto(d_bf16, d_swiglu, uint64_t(slots) * ffn, stream); },
        [&]() {
            launch_bf16_down_proto<false>(
                d_out_bf16_proto, d_bf16, d_down_w, ffn_row_bytes,
                d_ar, d_as, d_offsets, rows, experts, used, ffn, hidden,
                d_tiles, layout, stream);
        });
    const auto mmq_bf16_t = measure(
        [&]() { yuuka::launch_quantize_q8_1(d_q8, d_ds, d_swiglu, uint64_t(ffn), uint64_t(slots), stream); },
        [&]() {
            yuuka::launch_moe_down_mmq(
                d_q8, d_ds, d_down_w, d_counts, d_ar, d_as, d_out_mmq_bf16,
                rows, experts, used, hidden, ffn, ffn_row_bytes,
                YUUKA_DTYPE_IQ4_NL, 16, d_offsets, stream, d_tiles,
                YUUKA_OP_FLAG_MOE_COMPACT_ACT | YUUKA_OP_FLAG_MOE_OUT_BF16);
        });
    const auto proto_bf16_t = measure(
        [&]() { launch_cast_f32_to_bf16_proto(d_bf16, d_swiglu, uint64_t(slots) * ffn, stream); },
        [&]() {
            launch_bf16_down_proto<true>(
                d_out_proto_bf16, d_bf16, d_down_w, ffn_row_bytes,
                d_ar, d_as, d_offsets, rows, experts, used, ffn, hidden,
                d_tiles, layout, stream);
        });

    const double gain_f32_pct = (double(mmq_f32_t[2]) - double(proto_f32_t[2])) / double(mmq_f32_t[2]) * 100.0;
    const double gain_bf16_pct = (double(mmq_bf16_t[2]) - double(proto_bf16_t[2])) / double(mmq_bf16_t[2]) * 100.0;
    const bool err_ok = (err_proto.rmse <= err_mmq.rmse) ||
                        (err_proto.rmse <= 1e-3 && err_proto.cosine >= 0.9999);
    const bool pass_gate = (gain_bf16_pct >= 15.0) && err_ok;

    std::printf("dump=%s layer=%d tokens=%s rows=%d tiles_s16=%d tiles_l32=%d\n",
                dump_dir.c_str(), meta.layer_idx, meta.tokens_path.c_str(), rows, n_s16, n_l32);
    std::printf("accuracy (vs CPU FP32, %d sampled slots x %d):\n", n_sample, hidden);
    std::printf("  Int8_MMQ   max_abs=%.6g rmse=%.6g cosine=%.8f\n",
                err_mmq.max_abs, err_mmq.rmse, err_mmq.cosine);
    std::printf("  BF16_WMMA  max_abs=%.6g rmse=%.6g cosine=%.8f\n",
                err_proto.max_abs, err_proto.rmse, err_proto.cosine);
    std::printf("latency FP32 out (median of %d reps, ms):\n", reps);
    std::printf("  Int8_MMQ   quant=%.4f kernel=%.4f total=%.4f\n",
                mmq_f32_t[0], mmq_f32_t[1], mmq_f32_t[2]);
    std::printf("  BF16_WMMA  cast=%.4f  kernel=%.4f total=%.4f  gain=%+.2f%%\n",
                proto_f32_t[0], proto_f32_t[1], proto_f32_t[2], gain_f32_pct);
    std::printf("latency BF16 out (median of %d reps, ms):\n", reps);
    std::printf("  Int8_MMQ   quant=%.4f kernel=%.4f total=%.4f\n",
                mmq_bf16_t[0], mmq_bf16_t[1], mmq_bf16_t[2]);
    std::printf("  BF16_WMMA  cast=%.4f  kernel=%.4f total=%.4f  gain=%+.2f%%\n",
                proto_bf16_t[0], proto_bf16_t[1], proto_bf16_t[2], gain_bf16_pct);
    std::printf("gate_decision (>=15%% end-to-end gain AND error<=Int8_MMQ or RMSE<=1e-3/cos>=0.9999): %s\n",
                pass_gate ? "PROMOTE_BF16_WMMA" : "LOCK_INT8_MMQ");

    HIP_CHECK(hipEventDestroy(ev0));
    HIP_CHECK(hipEventDestroy(ev1));
    HIP_CHECK(hipEventDestroy(ev2));
    HIP_CHECK(hipStreamDestroy(stream));
    HIP_CHECK(hipFree(d_swiglu));
    HIP_CHECK(hipFree(d_q8));
    HIP_CHECK(hipFree(d_ds));
    HIP_CHECK(hipFree(d_bf16));
    HIP_CHECK(hipFree(d_down_w));
    HIP_CHECK(hipFree(d_counts));
    HIP_CHECK(hipFree(d_offsets));
    HIP_CHECK(hipFree(d_ar));
    HIP_CHECK(hipFree(d_as));
    HIP_CHECK(hipFree(d_tiles));
    HIP_CHECK(hipFree(d_out_mmq));
    HIP_CHECK(hipFree(d_out_bf16_proto));
    HIP_CHECK(hipFree(d_out_mmq_bf16));
    HIP_CHECK(hipFree(d_out_proto_bf16));
    return 0;
}
