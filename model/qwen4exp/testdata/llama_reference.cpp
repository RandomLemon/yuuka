// Test-only driver for the locally built strix-llama.cpp reference.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include <omp.h>

#include "ggml-backend.h"
#include "llama.h"

struct LayerTrace {
    std::vector<std::vector<float>> layers;
    size_t width;
    bool fp32_products;
};

// Leave the independent GGML graph intact. In the matched-precision control,
// overwrite only the matrix products that would round active operands to the
// weight type's dot-product format. GGML supplies the weight row decoders.
static bool has_packed_weights(const ggml_tensor *t) {
    if (t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    const auto *a = t->src[0];
    const auto *b = t->src[1];
    return a->type != GGML_TYPE_F32 && ggml_get_type_traits(a->type)->to_float &&
           (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_F16);
}

static char *cell(const ggml_tensor *t, int64_t i, int64_t j, int64_t k, int64_t l) {
    return static_cast<char *>(t->data) + i*t->nb[0] + j*t->nb[1] + k*t->nb[2] + l*t->nb[3];
}

static void fp32_product(ggml_tensor *dst) {
    const auto *a = dst->src[0];
    const auto *b = dst->src[1];
    const auto *ids = dst->src[2];
    const bool expert = dst->op == GGML_OP_MUL_MAT_ID;
    const auto decode_a = ggml_get_type_traits(a->type)->to_float;
    const auto decode_b = ggml_get_type_traits(b->type)->to_float;
    if (!a->data || !b->data || !dst->data || (expert && !ids->data) ||
        dst->type != GGML_TYPE_F32 || a->nb[0] != ggml_type_size(a->type) ||
        b->nb[0] != ggml_type_size(b->type)) {
        std::fprintf(stderr, "incompatible FP32 product %s\n", dst->name);
        std::abort();
    }

    #pragma omp parallel
    {
        std::vector<float> weights(a->ne[0]), activations(b->ne[0]);
        #pragma omp for
        for (int64_t i = 0; i < ggml_nelements(dst); i++) {
            const int64_t row = i % dst->ne[0];
            const int64_t col = i / dst->ne[0] % dst->ne[1];
            const int64_t batch = i / dst->ne[0] / dst->ne[1] % dst->ne[2];
            const int64_t group = i / dst->ne[0] / dst->ne[1] / dst->ne[2];
            const int64_t a_batch = expert ? *reinterpret_cast<int32_t *>(cell(ids, col, batch, 0, 0))
                                           : batch / (b->ne[2] / a->ne[2]);
            const int64_t a_group = expert ? 0 : group / (b->ne[3] / a->ne[3]);
            decode_a(cell(a, 0, row, a_batch, a_group), weights.data(), weights.size());
            const char *packed_input = cell(b, 0, expert ? col % b->ne[1] : col, batch, group);
            const float *input = reinterpret_cast<const float *>(packed_input);
            if (b->type == GGML_TYPE_F16) {
                decode_b(packed_input, activations.data(), activations.size());
                input = activations.data();
            }
            float sum = 0;
            for (size_t j = 0; j < weights.size(); j++) {
                sum += weights[j] * input[j];
            }
            *reinterpret_cast<float *>(cell(dst, row, col, batch, group)) = sum;
        }
    }
}

static bool trace_layer(ggml_tensor *tensor, bool ask, void *user_data) {
    auto &trace = *static_cast<LayerTrace *>(user_data);
    if (trace.fp32_products && has_packed_weights(tensor)) {
        if (!ask) {
            fp32_product(tensor);
        }
        return true;
    }
    static constexpr char prefix[] = "l_last-";
    if (std::strncmp(tensor->name, prefix, sizeof(prefix) - 1) != 0) {
        return !ask;
    }
    if (ask) {
        return true;
    }
    const auto layer = std::strtol(tensor->name + sizeof(prefix) - 1, nullptr, 10);
    if (layer < 0 || size_t(layer) >= trace.layers.size() ||
        tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor) ||
        size_t(ggml_nelements(tensor)) < trace.width || ggml_nelements(tensor) % trace.width != 0) {
        return false;
    }
    auto &out = trace.layers[layer];
    out.resize(trace.width);
    ggml_backend_tensor_get(tensor, out.data(), (ggml_nelements(tensor) - trace.width) * sizeof(float),
                            out.size() * sizeof(float));
    return true;
}

static bool write_floats(const float *values, size_t count) {
    const uint32_t n = count;
    return std::fwrite(&n, sizeof(n), 1, stdout) == 1 &&
           std::fwrite(values, sizeof(float), count, stdout) == count;
}

int main(int argc, char **argv) {
    if (argc < 6) {
        std::fprintf(stderr, "usage: llama_reference MODEL THREADS LAYER_WIDTH MODE TOKEN...\n");
        return 2;
    }
    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    model_params.use_extra_bufts = false;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], model_params), llama_model_free);
    if (!model) {
        return 1;
    }
    LayerTrace trace;
    trace.width = std::strtoul(argv[3], nullptr, 10);
    // greedy keeps the default GGML products; greedy-fp32 runs the same greedy
    // loop through the matched-precision control. Native products round every
    // packed operand to the weight dot-product format, so their greedy tokens
    // can leave the FP32 reference after a few steps of a quantized model.
    trace.fp32_products = std::strcmp(argv[4], "fp32") == 0 || std::strcmp(argv[4], "greedy-fp32") == 0;
    const bool greedy = std::strcmp(argv[4], "greedy") == 0 || std::strcmp(argv[4], "greedy-fp32") == 0;
    if (trace.width == 0 || (!greedy && !trace.fp32_products && std::strcmp(argv[4], "native") != 0)) {
        return 2;
    }
    trace.layers.resize(llama_model_n_layer(model.get()));
    auto params = llama_context_default_params();
    params.n_ctx = 64;
    params.n_batch = 64;
    params.n_ubatch = 64;
    params.n_threads = std::atoi(argv[2]);
    params.n_threads_batch = params.n_threads;
    omp_set_num_threads(params.n_threads);
    params.offload_kqv = false;
    params.op_offload = false;
    params.type_k = GGML_TYPE_F16;
    params.type_v = GGML_TYPE_F16;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (!greedy || trace.fp32_products) {
        params.cb_eval = trace_layer;
        params.cb_eval_user_data = &trace;
    }
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), params), llama_free);
    if (!ctx) {
        return 1;
    }
    std::vector<llama_token> tokens;
    for (int i = 5; i < argc; i++) {
        tokens.push_back(std::atoi(argv[i]));
    }
    if (llama_decode(ctx.get(), llama_batch_get_one(tokens.data(), tokens.size())) != 0) {
        return 1;
    }
    if (greedy) {
        constexpr int steps = 16;
        const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        for (int step = 0; step < steps; ++step) {
            const float *logits = llama_get_logits_ith(ctx.get(), -1);
            if (!logits) return 1;
            llama_token next = std::max_element(logits, logits + vocab) - logits;
            if (std::fwrite(&next, sizeof(next), 1, stdout) != 1) return 1;
            if (step + 1 < steps && llama_decode(ctx.get(), llama_batch_get_one(&next, 1)) != 0) {
                return 1;
            }
        }
        return 0;
    }
    const auto *logits = llama_get_logits_ith(ctx.get(), -1);
    if (!logits || !write_floats(logits, llama_vocab_n_tokens(llama_model_get_vocab(model.get())))) {
        return 1;
    }
    for (const auto &layer : trace.layers) {
        if (layer.empty() || !write_floats(layer.data(), layer.size())) {
            std::fprintf(stderr, "missing or invalid layer trace\n");
            return 1;
        }
    }
    return 0;
}
