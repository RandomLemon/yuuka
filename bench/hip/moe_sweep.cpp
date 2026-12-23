// Measures the grouped MoE routing and expert pipeline at production-like
// shapes. The weights stay packed and are never dequantized on the host.
//
// --route selects the expert kernels: fp32 is the grouped FP32 pipeline, q8 is
// the grouped Q8_1 dp4a pipeline, and mmq is the grouped int8 WMMA pipeline over
// the Q8_1 activation tile. --dtype selects the synthetic expert codebook, so
// the same binary covers the K-quant and IQ expert routes. --down-dtype can
// select a different format for the down expert, and --compact packs routing
// buckets in one assignment list.
// --tile-j selects the MMQ assignment tile width and --rows overrides the row
// sweep, so the same binary covers the prompt-chunk attributions.
// --fused measures the inline SwiGLU and quantization for MMQ. gate_up_ms
// includes standalone SwiGLU quantization when the route uses it.
// --diverse-skew synthesizes the active-expert histogram of the diverse corpus.

#include "yuuka_hip.h"
#include "test_harness.h"
#include "host_ref.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <queue>
#include <string>
#include <string_view>
#include <random>
#include <vector>

namespace {

using namespace yuuka_ref;

struct PackedFormat {
    std::string_view name;
    uint32_t dtype;
    uint64_t elems;
    uint64_t bytes;
};

const PackedFormat * find_format(std::string_view name) {
    static constexpr PackedFormat formats[] = {
        {"q4_k", YUUKA_DTYPE_Q4_K, 256, 144},
        {"q5_k", YUUKA_DTYPE_Q5_K, 256, 176},
        {"q6_k", YUUKA_DTYPE_Q6_K, 256, 210},
        {"q8_0", YUUKA_DTYPE_Q8_0, 32, 34},
        {"iq2xxs", YUUKA_DTYPE_IQ2_XXS, 256, 66},
        {"iq2xs", YUUKA_DTYPE_IQ2_XS, 256, 74},
        {"iq2s", YUUKA_DTYPE_IQ2_S, 256, 82},
        {"iq3s", YUUKA_DTYPE_IQ3_S, 256, 110},
        {"iq3xxs", YUUKA_DTYPE_IQ3_XXS, 256, 98},
        {"iq4xs", YUUKA_DTYPE_IQ4_XS, 256, 136},
        {"iq4nl", YUUKA_DTYPE_IQ4_NL, 32, 18},
        {"iq1m", YUUKA_DTYPE_IQ1_M, 256, 56},
        {"q2_0", YUUKA_DTYPE_Q2_0, 64, 18},
    };
    for (const auto & format : formats) {
        if (format.name == name) return &format;
    }
    return nullptr;
}

uint64_t row_bytes(uint64_t width, const PackedFormat & format) {
    return (width / format.elems) * format.bytes;
}

// fill_packed writes well-formed blocks with a finite FP16 block scale, so the
// decode stays in range; the quantized payload is random because the measurement
// only needs the weight-read volume and the decode cost, and every codebook byte
// pattern is a valid entry. Q6_K and IQ3_S carry signed and ranged fields, so
// their scale bytes are clamped to the documented range.
void fill_packed(uint8_t * data, uint64_t bytes, const PackedFormat & format,
                 std::mt19937 & rng) {
    const auto dtype = format.name;
    const uint64_t block = format.bytes;
    for (uint64_t off = 0; off + block <= bytes; off += block) {
        uint8_t * blk = data + off;
        for (uint64_t i = 0; i < block; ++i) blk[i] = uint8_t(rng() & 0xff);
        if (dtype == "q4_k" || dtype == "q5_k") {
            put_half(blk, 0.02f);
            put_half(blk + 2, 0.01f);
        } else if (dtype == "q6_k") {
            for (int i = 0; i < 16; ++i) blk[192 + i] = uint8_t(rng() & 0x0F);
            put_half(blk + 208, 0.02f);
        } else {
            put_half(blk, 0.02f);
        }
    }
}

yuuka_buffer * alloc(yuuka_device * device, uint64_t bytes) {
    yuuka_buffer * buffer = nullptr;
    if (yuuka_buffer_alloc(device, bytes, &buffer) != YUUKA_OK) {
        return nullptr;
    }
    return buffer;
}

// Generate in bounded spans so large expert matrices do not require pinning
// an equally large host buffer at once.
int fill_device(yuuka_stream * stream, yuuka_buffer * dst, uint64_t bytes,
                yuuka_buffer * stage, std::vector<uint8_t> & host,
                const PackedFormat & format, std::mt19937 & rng) {
    const uint64_t span = host.size() / format.bytes * format.bytes;
    for (uint64_t off = 0; off < bytes;) {
        const uint64_t count = std::min(span, bytes - off);
        fill_packed(host.data(), count, format, rng);
        CHECK_STATUS(yuuka_memcpy_h2d(stage, host.data(), count));
        CHECK_STATUS(yuuka_buffer_copy(stream, dst, off, stage, 0, count, nullptr));
        CHECK_STATUS(yuuka_stream_synchronize(stream));
        off += count;
    }
    return 0;
}

// place_counts places exactly counts[e] assignments for every expert into the
// rows x used router slots. Each row receives used distinct experts and no
// expert receives more assignments than there are rows. The resulting logits
// make the route op reproduce the target histogram.
bool place_counts(std::vector<float> & logits, int rows, int experts, int used,
                  const std::vector<int> & counts) {
    if (int(counts.size()) != experts) return false;
    std::priority_queue<std::pair<int, int>> queue;
    for (int e = 0; e < experts; ++e) {
        if (counts[e] < 0 || counts[e] > rows) return false;
        if (counts[e] > 0) queue.emplace(counts[e], e);
    }
    std::vector<std::pair<int, int>> selected(used);
    for (int row = 0; row < rows; ++row) {
        for (int slot = 0; slot < used; ++slot) {
            if (queue.empty()) return false;
            selected[slot] = queue.top();
            queue.pop();
            logits[size_t(row) * experts + selected[slot].second] += 2.0f;
        }
        for (const auto & [left, expert] : selected) {
            if (left > 1) queue.emplace(left - 1, expert);
        }
    }
    return queue.empty();
}

void skew_logits(std::vector<float> & logits, int rows, int experts, int used) {
    const int active = std::max(used, (55 * experts + 99) / 100);
    const int small = std::min(37 * experts / 100, active - 1);
    std::vector<int> counts(experts, 0);
    int remaining = rows * used;
    counts[0] = std::max(1, rows * 413 / 512);
    remaining -= counts[0];
    for (int e = 1; e <= small && remaining > 0; ++e) {
        counts[e] = std::min({rows, remaining, 1 + (e - 1) % 16});
        remaining -= counts[e];
    }
    // Put the balance in the large buckets first, extending to the other
    // active experts only when a shape needs more per-expert capacity.
    for (int e = small + 1; e < active && remaining > 0; ++e) {
        const int share = (remaining + active - e - 1) / (active - e);
        counts[e] = std::min(rows, share);
        remaining -= counts[e];
    }
    for (int e = 0; e < active && remaining > 0; ++e) {
        const int add = std::min(rows - counts[e], remaining);
        counts[e] += add;
        remaining -= add;
    }
    if (remaining != 0 || !place_counts(logits, rows, experts, used, counts)) {
        std::fprintf(stderr, "internal error: synthetic routing histogram does not place\n");
        std::abort();
    }
}

bool read_counts(const char * path, int experts, std::vector<int> & counts) {
    std::ifstream in(path);
    if (!in) {
        std::fprintf(stderr, "cannot open counts file %s\n", path);
        return false;
    }
    int n = 0;
    if (!(in >> n) || n != experts) {
        std::fprintf(stderr, "counts file %s has %d experts, expected %d\n", path, n, experts);
        return false;
    }
    counts.assign(experts, 0);
    for (int e = 0; e < experts; ++e) {
        if (!(in >> counts[e])) {
            std::fprintf(stderr, "counts file %s ends at expert %d\n", path, e);
            return false;
        }
    }
    int extra = 0;
    if (in >> extra) {
        std::fprintf(stderr, "counts file %s has trailing values\n", path);
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    yuuka_device * device = nullptr;
    if (yuuka_device_open(0, &device) != YUUKA_OK) {
        std::fprintf(stderr, "SKIP: no HIP device: %s\n", yuuka_last_error());
        return 77;
    }
    yuuka_stream * stream = nullptr;
    yuuka_event * event = nullptr;
    if (yuuka_stream_create(device, &stream) != YUUKA_OK ||
        yuuka_event_create(device, &event) != YUUKA_OK) {
        std::fprintf(stderr, "stream or event creation failed\n");
        return 1;
    }
    const char * route = "fp32";
    bool typed = false;
    const char * dtype = "q4_k";
    const char * down_dtype = nullptr;
    bool compact = false;
    bool fused = false;
    bool diverse_skew = false;
    bool f16_reference = false;
    bool f16_tiles = false;
    bool f16_wide = false;
    const char * counts_path = nullptr;
    int tile_j = 16;
    int experts = 128, used = 8, hidden = 2048, ffn = 768;
    std::vector<int> row_sweep{1, 2, 4, 8, 16, 32};
    for (int arg = 1; arg < argc; ++arg) {
        const std::string_view flag(argv[arg]);
        if (flag == "--route" && arg + 1 < argc) {
            route = argv[++arg];
        } else if (flag == "--tile-j" && arg + 1 < argc) {
            tile_j = std::atoi(argv[++arg]);
        } else if (flag == "--experts" && arg + 1 < argc) {
            experts = std::atoi(argv[++arg]);
        } else if (flag == "--used" && arg + 1 < argc) {
            used = std::atoi(argv[++arg]);
        } else if (flag == "--hidden" && arg + 1 < argc) {
            hidden = std::atoi(argv[++arg]);
        } else if (flag == "--ffn" && arg + 1 < argc) {
            ffn = std::atoi(argv[++arg]);
        } else if (flag == "--dtype" && arg + 1 < argc) {
            dtype = argv[++arg];
        } else if (flag == "--down-dtype" && arg + 1 < argc) {
            down_dtype = argv[++arg];
        } else if (flag == "--compact") {
            compact = true;
        } else if (flag == "--typed") {
            typed = true;
        } else if (flag == "--fused") {
            fused = true;
        } else if (flag == "--diverse-skew") {
            diverse_skew = true;
        } else if (flag == "--f16-reference") {
            f16_reference = true;
        } else if (flag == "--f16-tiles") {
            f16_tiles = true;
        } else if (flag == "--f16-wide") {
            f16_wide = true;
        } else if (flag == "--counts" && arg + 1 < argc) {
            counts_path = argv[++arg];
        } else if (flag == "--rows" && arg + 1 < argc) {
            row_sweep.clear();
            std::string text(argv[++arg]);
            size_t start = 0;
            while (start <= text.size()) {
                const size_t comma = text.find(',', start);
                const std::string part = text.substr(start, comma == std::string::npos
                                                                ? std::string::npos
                                                                : comma - start);
                if (!part.empty()) {
                    row_sweep.push_back(std::atoi(part.c_str()));
                }
                if (comma == std::string::npos) {
                    break;
                }
                start = comma + 1;
            }
        } else {
            std::fprintf(stderr,
                         "usage: %s [--route fp32|q8|mmq|f16] [--f16-reference] [--f16-tiles] [--f16-wide] [--dtype q4_k|q5_k|q6_k|"
                         "q8_0|iq2xxs|iq2xs|iq2s|iq3s|iq3xxs|iq4xs|iq4nl|iq1m|q2_0] [--down-dtype DTYPE] "
                         "[--compact] [--fused] [--typed] [--diverse-skew] [--counts PATH] "
                         "[--tile-j 16|32|64|128] "
                         "[--rows 16,32,64] [--experts 256] [--used 8] "
                         "[--hidden 2048] [--ffn 512]\n",
                         argv[0]);
            return 2;
        }
    }
    const bool mmq = std::string_view(route) == "mmq";
    const bool q8 = std::string_view(route) == "q8";
    const bool f16 = std::string_view(route) == "f16";
    if (!mmq && !q8 && !f16 && std::string_view(route) != "fp32") {
        std::fprintf(stderr, "unsupported route %s\n", route);
        return 2;
    }
    if (fused && !mmq) {
        std::fprintf(stderr, "--fused requires --route mmq\n");
        return 2;
    }
    if ((f16_tiles || f16_wide) && !f16) {
        std::fprintf(stderr, "--f16-tiles/--f16-wide require --route f16\n");
        return 2;
    }
    if (f16_wide && !f16_tiles) {
        std::fprintf(stderr, "--f16-wide requires --f16-tiles\n");
        return 2;
    }
    if ((f16_tiles || f16_wide) && f16_reference) {
        std::fprintf(stderr, "--f16-tiles/--f16-wide are exclusive with --f16-reference\n");
        return 2;
    }
    if (down_dtype == nullptr) down_dtype = dtype;
    const PackedFormat * gate_format = find_format(dtype);
    const PackedFormat * down_format = find_format(down_dtype);
    if (gate_format == nullptr || down_format == nullptr) {
        std::fprintf(stderr, "unsupported dtype pair %s/%s\n", dtype, down_dtype);
        return 2;
    }
    if (f16) {
        const auto f16_dtype = [](const PackedFormat & format) {
            return format.dtype == YUUKA_DTYPE_Q4_K || format.dtype == YUUKA_DTYPE_Q5_K ||
                   format.dtype == YUUKA_DTYPE_Q6_K || format.dtype == YUUKA_DTYPE_Q8_0 ||
                   format.dtype == YUUKA_DTYPE_IQ2_XXS || format.dtype == YUUKA_DTYPE_IQ2_XS ||
                   format.dtype == YUUKA_DTYPE_IQ2_S || format.dtype == YUUKA_DTYPE_IQ3_S ||
                   format.dtype == YUUKA_DTYPE_IQ3_XXS || format.dtype == YUUKA_DTYPE_IQ4_NL ||
                   format.dtype == YUUKA_DTYPE_IQ4_XS || format.dtype == YUUKA_DTYPE_IQ1_M ||
                   format.dtype == YUUKA_DTYPE_Q2_0;
        };
        if (!gate_format || !down_format) {
            std::fprintf(stderr, "the f16 route needs a known dtype pair\n");
            return 2;
        }
        if (!f16_dtype(*gate_format) || !f16_dtype(*down_format) ||
            hidden % 256 != 0 || ffn % 256 != 0) {
            std::fprintf(stderr, "the f16 route needs Q4_K/Q5_K/Q6_K/Q8_0 or an IQ codebook and 256-aligned widths\n");
            return 2;
        }
    }
    const auto supports_q8 = [](const PackedFormat & format) {
        return format.dtype == YUUKA_DTYPE_IQ2_XXS || format.dtype == YUUKA_DTYPE_IQ2_S ||
               format.dtype == YUUKA_DTYPE_IQ3_S;
    };
    if (q8 && (!supports_q8(*gate_format) || !supports_q8(*down_format))) {
        std::fprintf(stderr, "the q8 route does not support dtype pair %s/%s\n", dtype, down_dtype);
        return 2;
    }
    if (experts <= 0 || used <= 0 || used > experts || hidden <= 0 || ffn <= 0 ||
        uint64_t(hidden) % gate_format->elems != 0 || uint64_t(ffn) % down_format->elems != 0 ||
        row_sweep.empty() || std::any_of(row_sweep.begin(), row_sweep.end(), [](int n) { return n <= 0; })) {
        std::fprintf(stderr, "invalid MoE shape or dtype block alignment\n");
        return 2;
    }
    std::vector<int> real_counts;
    if (counts_path != nullptr) {
        if (diverse_skew) {
            std::fprintf(stderr, "--counts and --diverse-skew are mutually exclusive\n");
            return 2;
        }
        if (row_sweep.size() != 1) {
            std::fprintf(stderr, "--counts requires exactly one --rows value\n");
            return 2;
        }
        if (!read_counts(counts_path, experts, real_counts)) {
            return 2;
        }
        const long long total = std::accumulate(real_counts.begin(), real_counts.end(), 0LL);
        if (total != static_cast<long long>(row_sweep[0]) * used) {
            std::fprintf(stderr, "counts sum %lld does not match rows*used %lld\n", total,
                         static_cast<long long>(row_sweep[0]) * used);
            return 2;
        }
    }
    const uint64_t gate_bytes = uint64_t(experts) * ffn * row_bytes(hidden, *gate_format);
    const uint64_t down_bytes = uint64_t(experts) * hidden * row_bytes(ffn, *down_format);
    std::mt19937 rng(7);
    const uint64_t stage_bytes = std::min(uint64_t(16) << 20, std::max(gate_bytes, down_bytes));
    std::vector<uint8_t> host(stage_bytes);
    yuuka_buffer * stage = alloc(device, stage_bytes);
    yuuka_buffer * gate_buf = alloc(device, gate_bytes);
    yuuka_buffer * up_buf = alloc(device, gate_bytes);
    yuuka_buffer * down_buf = alloc(device, down_bytes);
    if (stage == nullptr || gate_buf == nullptr || up_buf == nullptr || down_buf == nullptr) {
        std::fprintf(stderr, "weight allocation failed\n");
        return 1;
    }
    if (fill_device(stream, gate_buf, gate_bytes, stage, host, *gate_format, rng) != 0 ||
        fill_device(stream, up_buf, gate_bytes, stage, host, *gate_format, rng) != 0 ||
        fill_device(stream, down_buf, down_bytes, stage, host, *down_format, rng) != 0) {
        return 1;
    }
    yuuka_buffer_free(stage);

    std::printf("device: %s\n", "gfx1151");
    std::printf("shape: experts=%d used=%d hidden=%d ffn=%d dtype=%s down_dtype=%s route=%s compact=%d",
                experts, used, hidden, ffn, dtype, down_dtype, route, compact);
    if (mmq) {
        std::printf(" tile_j=%d fused=%d", tile_j, fused);
    }
    if (f16) {
        std::printf(" tile_j=128 tiles=%d wide=%d", f16_tiles ? 1 : 0, f16_wide ? 1 : 0);
    }
    std::printf(" routing=%s\n", counts_path != nullptr ? "counts" : (diverse_skew ? "diverse-skew" : "uniform"));
    std::printf("rows,route_ms,gate_up_ms,down_ms,reduce_ms,total_ms,tokens_per_s\n");

    for (int rows : row_sweep) {
        uint64_t padded_rows = uint64_t(rows) * used;
        yuuka_moe_f16_tiles_layout f16_layout{};
        if (f16_tiles) {
            if (!yuuka_moe_padded_rows(rows, experts, used, &padded_rows) ||
                !yuuka_moe_f16_tiles_compute_layout(rows, experts, used, &f16_layout)) {
                std::fprintf(stderr, "F16 MoE tile layout overflow\n");
                return 1;
            }
        }
        const uint64_t bucket = uint64_t(compact ? 1 : experts) * padded_rows * 4;
        yuuka_buffer * logits = alloc(device, uint64_t(rows) * experts * 4);
        yuuka_buffer * norm = alloc(device, uint64_t(rows) * hidden * 4);
        yuuka_buffer * ids = alloc(device, uint64_t(rows) * used * 4);
        yuuka_buffer * weights = alloc(device, uint64_t(rows) * used * 4);
        yuuka_buffer * counts = alloc(device, uint64_t(experts) * 4);
        yuuka_buffer * offsets = compact ? alloc(device, uint64_t(experts) * 4) : nullptr;
        yuuka_buffer * assign_rows = alloc(device, bucket);
        yuuka_buffer * assign_slots = alloc(device, bucket);
        yuuka_buffer * assign_weights = alloc(device, bucket);
        yuuka_buffer * f16_tiles_buf =
            f16_tiles ? alloc(device, f16_layout.total_bytes) : nullptr;
        yuuka_buffer * gate_out = alloc(device, uint64_t(rows) * used * ffn * 4);
        yuuka_buffer * up_out = alloc(device, uint64_t(rows) * used * ffn * 4);
        yuuka_buffer * act_out = alloc(device, uint64_t(rows) * used * ffn * 4);
        yuuka_buffer * expert_out = alloc(device, uint64_t(rows) * used * hidden * 4);
        yuuka_buffer * x = alloc(device, uint64_t(rows) * hidden * 4);
        const bool quantized = mmq || q8;
        yuuka_buffer * norm_q8 =
            quantized ? alloc(device, uint64_t(rows) * hidden) : nullptr;
        yuuka_buffer * norm_ds =
            quantized ? alloc(device, uint64_t(rows) * (hidden / 32) * 8) : nullptr;
        yuuka_buffer * act_q8 =
            quantized ? alloc(device, uint64_t(rows) * used * ffn) : nullptr;
        yuuka_buffer * act_ds =
            quantized ? alloc(device, uint64_t(rows) * used * (ffn / 32) * 8) : nullptr;
        yuuka_buffer * norm_f16 = f16 ? alloc(device, uint64_t(rows) * hidden * 2) : nullptr;
        yuuka_buffer * act_f16 = f16 ? alloc(device, padded_rows * ffn * 2) : nullptr;
        if (logits == nullptr || norm == nullptr || ids == nullptr || weights == nullptr ||
            counts == nullptr || (compact && offsets == nullptr) || assign_rows == nullptr || assign_slots == nullptr ||
            assign_weights == nullptr || gate_out == nullptr || up_out == nullptr ||
            act_out == nullptr || expert_out == nullptr || x == nullptr ||
            (quantized && (norm_q8 == nullptr || norm_ds == nullptr ||
                           act_q8 == nullptr || act_ds == nullptr)) ||
            (f16 && (norm_f16 == nullptr || act_f16 == nullptr)) ||
            (f16_tiles && f16_tiles_buf == nullptr)) {
            std::fprintf(stderr, "activation allocation failed\n");
            return 1;
        }
        std::vector<float> host_logits(uint64_t(rows) * experts);
        std::vector<float> host_norm(uint64_t(rows) * hidden);
        std::vector<float> host_x(uint64_t(rows) * hidden, 0.0f);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        for (float & v : host_logits) v = dist(rng);
        if (counts_path != nullptr) {
            if (!place_counts(host_logits, rows, experts, used, real_counts)) {
                std::fprintf(stderr, "counts file %s cannot place rows=%d used=%d\n", counts_path, rows, used);
                return 2;
            }
        } else if (diverse_skew) {
            skew_logits(host_logits, rows, experts, used);
        }
        for (float & v : host_norm) v = dist(rng);
        CHECK_STATUS(yuuka_memcpy_h2d(logits, host_logits.data(), host_logits.size() * 4));
        CHECK_STATUS(yuuka_memcpy_h2d(norm, host_norm.data(), host_norm.size() * 4));
        CHECK_STATUS(yuuka_memcpy_h2d(x, host_x.data(), host_x.size() * 4));

        yuuka_plan * plan = nullptr;
        CHECK_STATUS(yuuka_plan_create(device, &plan));
        yuuka_op op{};
        op.code = YUUKA_OP_MOE_ROUTE;
        op.buf[0] = logits;
        op.buf[1] = ids;
        op.buf[2] = weights;
        op.buf[3] = counts;
        op.buf[4] = assign_rows;
        op.buf[5] = assign_slots;
        op.buf[6] = assign_weights;
        op.buf[7] = offsets;
        if (f16_tiles) {
            op.buf[9] = f16_tiles_buf;
            op.flags = YUUKA_OP_FLAG_MOE_F16_TILES;
        }
        op.n[0] = rows;
        op.n[1] = experts;
        op.n[2] = used;
        CHECK_STATUS(yuuka_plan_add(plan, &op));

        if (f16) {
            op = yuuka_op{};
            op.code = YUUKA_OP_CAST_F16;
            op.buf[0] = norm;
            op.buf[1] = norm_f16;
            op.n[0] = uint64_t(rows) * hidden;
            CHECK_STATUS(yuuka_plan_add(plan, &op));

            const uint32_t f16_flags = (f16_reference ? YUUKA_OP_FLAG_MOE_F16_REFERENCE : 0u) |
                (f16_tiles ? YUUKA_OP_FLAG_MOE_F16_TILES : 0u) |
                (f16_wide ? YUUKA_OP_FLAG_MOE_F16_WIDE : 0u);
            op = yuuka_op{};
            op.code = YUUKA_OP_MOE_GATE_UP;
            op.route = YUUKA_ROUTE_MOE_F16;
            op.flags = f16_flags;
            op.buf[0] = norm_f16;
            op.buf[1] = gate_buf;
            op.buf[2] = up_buf;
            op.buf[3] = counts;
            op.buf[4] = assign_rows;
            op.buf[5] = act_f16;
            op.buf[6] = offsets;
            if (f16_tiles) op.buf[7] = f16_tiles_buf;
            op.n[0] = hidden;
            op.n[1] = ffn;
            op.n[2] = rows;
            op.n[3] = experts;
            op.n[4] = used;
            op.u[0] = gate_format->dtype;
            CHECK_STATUS(yuuka_plan_add(plan, &op));

            op = yuuka_op{};
            op.code = YUUKA_OP_MOE_DOWN;
            op.route = YUUKA_ROUTE_MOE_F16;
            op.flags = f16_flags;
            op.buf[0] = act_f16;
            op.buf[1] = down_buf;
            op.buf[2] = counts;
            op.buf[3] = assign_rows;
            op.buf[4] = assign_slots;
            op.buf[5] = expert_out;
            op.buf[6] = offsets;
            if (f16_tiles) op.buf[7] = f16_tiles_buf;
            op.n[0] = ffn;
            op.n[1] = hidden;
            op.n[2] = rows;
            op.n[3] = experts;
            op.n[4] = used;
            op.u[0] = down_format->dtype;
            CHECK_STATUS(yuuka_plan_add(plan, &op));
        } else if (quantized) {
            op = yuuka_op{};
            op.code = YUUKA_OP_QUANT_Q8_1;
            op.buf[0] = norm;
            op.buf[1] = norm_q8;
            op.buf[2] = norm_ds;
            op.n[0] = hidden;
            op.n[1] = rows;
            CHECK_STATUS(yuuka_plan_add(plan, &op));

            op = yuuka_op{};
            op.code = YUUKA_OP_MOE_GATE_UP;
            op.route = mmq ? YUUKA_ROUTE_MOE_MMQ : YUUKA_ROUTE_MOE_Q8;
            op.buf[0] = norm_q8;
            op.buf[1] = norm_ds;
            op.buf[2] = gate_buf;
            op.buf[3] = up_buf;
            op.buf[4] = counts;
            op.buf[5] = assign_rows;
            op.buf[6] = assign_slots;
            op.buf[7] = fused ? act_q8 : gate_out;
            op.buf[8] = fused ? act_ds : up_out;
            op.buf[9] = offsets;
            op.n[0] = hidden;
            op.n[1] = ffn;
            op.n[2] = rows;
            op.n[3] = experts;
            op.n[4] = used;
            if (mmq) {
                op.n[5] = tile_j;
                op.u[1] = fused ? YUUKA_MOE_GATE_UP_MMQ_SWIGLU_Q8 : YUUKA_MOE_GATE_UP_MMQ_SPLIT;
            }
            op.u[0] = gate_format->dtype;
            CHECK_STATUS(yuuka_plan_add(plan, &op));

            if (!fused) {
                op = yuuka_op{};
                op.code = YUUKA_OP_SILU_MUL_QUANT_Q8_1;
                op.buf[0] = gate_out;
                op.buf[1] = up_out;
                op.buf[2] = act_q8;
                op.buf[3] = act_ds;
                op.n[0] = ffn;
                op.n[1] = uint64_t(rows) * used;
                CHECK_STATUS(yuuka_plan_add(plan, &op));
            }

            op = yuuka_op{};
            op.code = YUUKA_OP_MOE_DOWN;
            op.route = mmq ? YUUKA_ROUTE_MOE_MMQ : YUUKA_ROUTE_MOE_Q8;
            op.buf[0] = act_q8;
            op.buf[1] = act_ds;
            op.buf[2] = down_buf;
            op.buf[3] = counts;
            op.buf[4] = assign_rows;
            op.buf[5] = assign_slots;
            op.buf[6] = expert_out;
            op.buf[7] = offsets;
            op.n[0] = ffn;
            op.n[1] = hidden;
            op.n[2] = rows;
            op.n[3] = experts;
            op.n[4] = used;
            if (mmq) {
                op.n[5] = tile_j;
            }
            op.u[0] = down_format->dtype;
            CHECK_STATUS(yuuka_plan_add(plan, &op));
        } else {
            op = yuuka_op{};
            op.code = YUUKA_OP_MOE_GATE_UP;
            op.route = typed ? YUUKA_ROUTE_MOE_GROUPED_WS : YUUKA_ROUTE_MOE_GROUPED;
            op.buf[0] = norm;
            op.buf[1] = gate_buf;
            op.buf[2] = up_buf;
            op.buf[3] = counts;
            op.buf[4] = assign_rows;
            op.buf[5] = assign_slots;
            op.buf[6] = gate_out;
            op.buf[7] = up_out;
            op.buf[8] = offsets;
            op.n[0] = hidden;
            op.n[1] = ffn;
            op.n[2] = rows;
            op.n[3] = experts;
            op.n[4] = used;
            op.u[0] = gate_format->dtype;
            CHECK_STATUS(yuuka_plan_add(plan, &op));

            op = yuuka_op{};
            op.code = YUUKA_OP_SILU_MUL;
            op.buf[0] = gate_out;
            op.buf[1] = up_out;
            op.buf[2] = act_out;
            op.n[0] = uint64_t(rows) * used * ffn;
            CHECK_STATUS(yuuka_plan_add(plan, &op));

            op = yuuka_op{};
            op.code = YUUKA_OP_MOE_DOWN;
            op.route = typed ? YUUKA_ROUTE_MOE_GROUPED_WS : YUUKA_ROUTE_MOE_GROUPED;
            op.buf[0] = act_out;
            op.buf[1] = down_buf;
            op.buf[2] = counts;
            op.buf[3] = assign_rows;
            op.buf[4] = assign_slots;
            op.buf[5] = expert_out;
            op.buf[6] = offsets;
            op.n[0] = ffn;
            op.n[1] = hidden;
            op.n[2] = rows;
            op.n[3] = experts;
            op.n[4] = used;
            op.u[0] = down_format->dtype;
            CHECK_STATUS(yuuka_plan_add(plan, &op));
        }

        op = yuuka_op{};
        op.code = YUUKA_OP_MOE_REDUCE_ADD;
        op.buf[0] = x;
        op.buf[1] = expert_out;
        op.buf[2] = weights;
        op.n[0] = hidden;
        op.n[1] = rows;
        op.n[2] = used;
        op.u[0] = compact ? 1 : 0;
        CHECK_STATUS(yuuka_plan_add(plan, &op));

        const int reps = 20;
        for (int i = 0; i < 3; ++i) {
            CHECK_STATUS(yuuka_plan_execute(plan, stream, 0, 0, 1, event));
            CHECK_STATUS(yuuka_event_wait(event));
        }
        uint32_t op_codes[16] = {};
        uint64_t op_times[16] = {};
        uint64_t op_count = 0;
        CHECK_STATUS(yuuka_plan_execute_profiled(plan, stream, 0, 0, 1, op_codes, op_times,
                                                 16, &op_count, event));
        CHECK_STATUS(yuuka_event_wait(event));
        double route_ns = 0, gate_ns = 0, down_ns = 0, reduce_ns = 0;
        for (uint64_t i = 0; i < op_count; ++i) {
            switch (op_codes[i]) {
                case YUUKA_OP_MOE_ROUTE: route_ns += double(op_times[i]); break;
                case YUUKA_OP_MOE_GATE_UP:
                case YUUKA_OP_SILU_MUL_QUANT_Q8_1:
                case YUUKA_OP_CAST_F16: gate_ns += double(op_times[i]); break;
                case YUUKA_OP_MOE_DOWN: down_ns += double(op_times[i]); break;
                case YUUKA_OP_MOE_REDUCE_ADD: reduce_ns += double(op_times[i]); break;
                default: break;
            }
        }
        std::vector<double> samples_ms;
        samples_ms.reserve(reps);
        for (int rep = 0; rep < reps; ++rep) {
            const auto start = std::chrono::steady_clock::now();
            CHECK_STATUS(yuuka_plan_execute(plan, stream, 0, 0, 1, event));
            CHECK_STATUS(yuuka_event_wait(event));
            const auto end = std::chrono::steady_clock::now();
            samples_ms.push_back(std::chrono::duration<double, std::milli>(end - start).count());
        }
        const double route_ms = route_ns / 1e6;
        const double gate_ms = gate_ns / 1e6;
        const double down_ms = down_ns / 1e6;
        const double reduce_ms = reduce_ns / 1e6;
        std::sort(samples_ms.begin(), samples_ms.end());
        const double total_ms = (samples_ms[(reps - 1) / 2] + samples_ms[reps / 2]) / 2;
        const double tokens_per_s = rows > 0 ? (rows * 1000.0) / total_ms : 0.0;
        std::printf("%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.1f\n", rows, route_ms, gate_ms,
                    down_ms, reduce_ms, total_ms, tokens_per_s);
        yuuka_plan_destroy(plan);
        for (yuuka_buffer * buffer : {logits, norm, ids, weights, counts, offsets, assign_rows,
                                      assign_slots, assign_weights, gate_out, up_out,
                                      act_out, expert_out, x, norm_q8, norm_ds, act_q8,
                                      act_ds, norm_f16, act_f16, f16_tiles_buf}) {
            yuuka_buffer_free(buffer);
        }
    }
    for (yuuka_buffer * buffer : {gate_buf, up_buf, down_buf}) yuuka_buffer_free(buffer);
    yuuka_event_destroy(event);
    yuuka_stream_destroy(stream);
    yuuka_device_close(device);
    return 0;
}
