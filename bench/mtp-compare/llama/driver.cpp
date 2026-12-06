// mtp-compare measures single-request greedy decode through the reference
// llama.cpp runtime, with and without the built-in multi-token prediction
// (MTP/NextN) draft head. The driver reads a little-endian int32 token file,
// prefills the requested prompt in chunks, then generates a fixed number of
// greedy tokens. With `--spec-type draft-mtp` it drafts with the model's own
// MTP block and verifies against the target; without it, it decodes one token
// at a time. Both modes share the same prefill and sampling path so the
// reported decode throughput is comparable.
//
// The knobs that are not part of common_params are read from the environment:
//   BENCH_TOKENS   path to the little-endian int32 token file (required)
//   BENCH_PROMPT   number of prompt tokens (required)
//   BENCH_CHUNK    prefill rows per submission (default 512)
//   BENCH_DECODE   greedy tokens to generate (default 128)
//   BENCH_WARMUP   untimed repetitions (default 1)
//   BENCH_REPS     timed repetitions (default 3)
//   BENCH_IDS      optional path for the generated token IDs, comma separated
//
// The rest of the command line is parsed by common_params_parse with the
// speculative example, e.g.:
//   mtp-compare -m model.gguf -ngl 99 --temp 0 --spec-draft-sampling greedy
//               --spec-draft-n-max 3 --spec-type draft-mtp

#include "arg.h"
#include "common.h"
#include "sampling.h"
#include "speculative.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <clocale>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

bool read_env_int(const char * name, int fallback, int & out) {
    const char * raw = std::getenv(name);
    if (raw == nullptr || *raw == '\0') {
        out = fallback;
        return true;
    }
    char * end = nullptr;
    const long value = std::strtol(raw, &end, 10);
    if (end == raw || *end != '\0' || value < 0 || value > (1 << 30)) {
        std::fprintf(stderr, "%s: invalid integer '%s'\n", name, raw);
        return false;
    }
    out = static_cast<int>(value);
    return true;
}

bool read_tokens(const char * path, std::vector<llama_token> & tokens) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        std::fprintf(stderr, "could not open token file '%s'\n", path);
        return false;
    }
    const std::streamsize bytes = input.tellg();
    if (bytes <= 0 || bytes % static_cast<std::streamsize>(sizeof(int32_t)) != 0) {
        std::fprintf(stderr, "token file '%s' is not int32 aligned\n", path);
        return false;
    }
    tokens.resize(static_cast<size_t>(bytes) / sizeof(int32_t));
    if (!input.seekg(0) ||
        !input.read(reinterpret_cast<char *>(tokens.data()), bytes)) {
        std::fprintf(stderr, "could not read token file '%s'\n", path);
        return false;
    }
    return true;
}

struct DecodeStats {
    long long decode_ns = 0;
    int generated = 0;
    int drafted = 0;
    int accepted = 0;
    std::vector<llama_token> ids;
};

// Greedy decode without a draft head: feed one token at a time and take the
// argmax of each returned row.
DecodeStats decode_plain(llama_context * ctx_tgt, llama_seq_id seq_id,
                         llama_token id_last, int n_past, int target, int vocab_size) {
    DecodeStats stats;
    stats.ids.reserve(static_cast<size_t>(target));
    common_batch batch_tgt(ctx_tgt);
    const auto start = std::chrono::steady_clock::now();
    while (stats.generated < target) {
        batch_tgt.clear();
        batch_tgt.add(id_last, n_past++, seq_id, true);
        if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get()) != 0) {
            std::fprintf(stderr, "target decode failed\n");
            break;
        }
        const float * logits = llama_get_logits_ith(ctx_tgt, -1);
        if (logits == nullptr) {
            std::fprintf(stderr, "missing decode logits\n");
            break;
        }
        llama_token id = 0;
        for (int i = 1; i < vocab_size; ++i) {
            if (logits[i] > logits[id]) id = i;
        }
        id_last = id;
        ++stats.generated;
        stats.ids.push_back(id);
    }
    stats.decode_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - start).count();
    return stats;
}

// Speculative decode driven by common_speculative (MTP). Mirrors the
// speculative-simple example: the caller prefills and runs the speculator's
// prompt hook, this loop drafts, verifies, handles partial acceptance with a
// checkpoint, and commits.
DecodeStats decode_speculative(llama_context * ctx_tgt, llama_context * ctx_dft,
                               common_sampler_ptr & smpl, struct common_speculative * spec,
                               llama_token id_last, int n_past,
                               llama_tokens prompt_tgt, int target, llama_seq_id seq_id) {
    DecodeStats stats;
    stats.ids.reserve(static_cast<size_t>(target));

    const bool use_ckpt_tgt = common_context_can_seq_rm(ctx_tgt) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
    const bool use_ckpt_dft = ctx_dft != nullptr &&
        common_context_can_seq_rm(ctx_dft) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

    common_prompt_checkpoint ckpt;
    llama_tokens draft;
    common_batch batch_tgt(ctx_tgt);

    const auto start = std::chrono::steady_clock::now();
    while (stats.generated < target) {
        if (draft.empty()) {
            ckpt.update_pos(
                prompt_tgt.size(),
                llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), seq_id),
                llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), seq_id));
            if (use_ckpt_dft) {
                ckpt.update_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            }
            int n_draft_max = static_cast<int>(llama_n_ctx(ctx_tgt)) - n_past - 2;
            n_draft_max = std::min(n_draft_max, target - stats.generated - 1);
            n_draft_max = std::max(n_draft_max, 0);
            common_speculative_get_draft_params(spec, seq_id) = {
                /* .drafting   = */ true,
                /* .n_max      = */ n_draft_max,
                /* .pos0       = */ n_past,
                /* .id_last    = */ id_last,
                /* .prompt     = */ &prompt_tgt,
                /* .result     = */ &draft,
            };
            common_speculative_draft(spec);
            if (!draft.empty() && use_ckpt_tgt) {
                ckpt.update_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            }
            if (ctx_dft) {
                if (use_ckpt_dft) {
                    ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);
            }
        }

        batch_tgt.clear();
        batch_tgt.add(id_last, n_past++, seq_id, true);
        for (size_t i = 0; i < draft.size(); ++i) {
            batch_tgt.add(draft[i], n_past + static_cast<int>(i), seq_id, true);
        }
        if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get()) != 0) {
            std::fprintf(stderr, "target verify failed\n");
            break;
        }
        if (!common_speculative_process(spec, batch_tgt)) {
            std::fprintf(stderr, "speculative process failed\n");
            break;
        }

        common_sampler_ptr smpl_save;
        if (use_ckpt_tgt) {
            smpl_save.reset(common_sampler_clone(smpl.get()));
        }
        const size_t n_draft = draft.size();
        auto ids = common_sampler_sample_and_accept_n(smpl.get(), ctx_tgt, draft);
        if (ids.empty()) {
            std::fprintf(stderr, "verification returned no tokens\n");
            break;
        }

        if (use_ckpt_tgt && ids.size() - 1 < n_draft) {
            draft = std::move(ids);
            ckpt.load_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, ckpt.pos_max + 1, -1);
            if (ctx_dft) {
                ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);
            }
            prompt_tgt.resize(ckpt.n_tokens);
            smpl = std::move(smpl_save);
            n_past = static_cast<int>(prompt_tgt.size());
            continue;
        }

        common_speculative_accept(spec, seq_id, static_cast<uint16_t>(ids.size() - 1));
        n_past += static_cast<int>(ids.size()) - 1;
        stats.drafted += static_cast<int>(n_draft);
        stats.accepted += static_cast<int>(ids.size() - 1);

        for (size_t i = 0; i < ids.size(); ++i) {
            prompt_tgt.push_back(id_last);
            id_last = ids[i];
            ++stats.generated;
            stats.ids.push_back(id_last);
            if (stats.generated >= target) {
                break;
            }
        }
        draft.clear();
        llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, n_past, -1);
        if (ctx_dft) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, n_past, -1);
        }
    }
    stats.decode_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - start).count();
    return stats;
}

} // namespace

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    params.sampling.n_probs = 128; // candidate probabilities for verification
    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SPECULATIVE)) {
        return 1;
    }

    // Greedy target sampling so the benchmark is deterministic and the draft
    // acceptance is exact argmax matching.
    params.sampling.temp = 0.0f;
    params.sampling.seed = LLAMA_DEFAULT_SEED;

    int prompt_tokens = 0, chunk = 512, decode_tokens = 128, warmups = 1, reps = 3;
    if (!read_env_int("BENCH_PROMPT", 0, prompt_tokens) ||
        !read_env_int("BENCH_CHUNK", 512, chunk) ||
        !read_env_int("BENCH_DECODE", 128, decode_tokens) ||
        !read_env_int("BENCH_WARMUP", 1, warmups) ||
        !read_env_int("BENCH_REPS", 3, reps)) {
        return 2;
    }
    const char * token_path = std::getenv("BENCH_TOKENS");
    if (token_path == nullptr || *token_path == '\0' || prompt_tokens <= 0 ||
        chunk <= 0 || decode_tokens <= 0 || reps <= 0) {
        std::fprintf(stderr,
                     "BENCH_TOKENS, BENCH_PROMPT, and positive BENCH_CHUNK/DECODE/REPS are required\n");
        return 2;
    }

    std::vector<llama_token> file_tokens;
    if (!read_tokens(token_path, file_tokens)) {
        return 2;
    }
    if (static_cast<int>(file_tokens.size()) < prompt_tokens) {
        std::fprintf(stderr, "token file has %zu tokens, need %d\n", file_tokens.size(), prompt_tokens);
        return 2;
    }
    file_tokens.resize(prompt_tokens);

    const bool mtp = std::find(params.speculative.types.begin(), params.speculative.types.end(),
                               COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    auto init = common_init_from_params(params);
    if (!init || init->model() == nullptr || init->context() == nullptr) {
        std::fprintf(stderr, "could not load the target model\n");
        return 1;
    }
    llama_model * model_tgt = init->model();
    llama_context * ctx_tgt = init->context();
    const llama_vocab * vocab = llama_model_get_vocab(model_tgt);
    const int vocab_size = llama_vocab_n_tokens(vocab);

    // Keep each submission within the context's batch and micro-batch limits.
    chunk = std::min(chunk, static_cast<int>(llama_n_batch(ctx_tgt)));
    chunk = std::min(chunk, static_cast<int>(llama_n_ubatch(ctx_tgt)));
    if (chunk <= 0) {
        std::fprintf(stderr, "invalid prefill chunk\n");
        return 2;
    }

    for (llama_token token : file_tokens) {
        if (token < 0 || token >= vocab_size) {
            std::fprintf(stderr, "token %d outside vocabulary\n", token);
            return 2;
        }
    }

    // Optional MTP draft context: shares the target weights. It must exist
    // before the prompt prefill so the speculator's prompt hook can build the
    // draft KV from the target hidden states.
    common_speculative_init_result_ptr spec_init;
    llama_context * ctx_dft = nullptr;
    common_speculative_ptr spec;
    if (mtp) {
        common_params params_dft = common_base_params_to_speculative(params);
        spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
        if (!spec_init || spec_init->context() == nullptr) {
            std::fprintf(stderr, "could not create the MTP draft context\n");
            return 1;
        }
        ctx_dft = spec_init->context();
        common_params params_spec = common_base_params_to_speculative(params);
        params_spec.speculative.draft.ctx_tgt = ctx_tgt;
        params_spec.speculative.draft.ctx_dft = ctx_dft;
        spec.reset(common_speculative_init(params_spec.speculative, 1));
        if (!spec) {
            std::fprintf(stderr, "could not initialize speculative decoding\n");
            return 1;
        }
    }

    const llama_seq_id seq_id = 0;
    std::vector<long long> decode_ns;
    std::vector<DecodeStats> runs;

    for (int rep = -warmups; rep < reps; ++rep) {
        llama_memory_clear(llama_get_memory(ctx_tgt), false);
        if (ctx_dft != nullptr) {
            llama_memory_clear(llama_get_memory(ctx_dft), false);
        }

        // Prefill every prompt token except the last one; the last token is fed
        // as the first decode step so both modes time the same span. The MTP
        // prompt hook runs per chunk so its device row buffer stays within the
        // target batch size.
        for (int i = 0; i + 1 < prompt_tokens; i += chunk) {
            const int n = std::min(chunk, prompt_tokens - 1 - i);
            common_batch chunk_batch(ctx_tgt);
            for (int j = 0; j < n; ++j) {
                chunk_batch.add(file_tokens[i + j], i + j, seq_id, false);
            }
            if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, chunk_batch.get()) != 0) {
                std::fprintf(stderr, "prompt prefill failed\n");
                return 1;
            }
            if (mtp && !common_speculative_process(spec.get(), chunk_batch)) {
                std::fprintf(stderr, "speculative prompt hook failed\n");
                return 1;
            }
        }

        llama_tokens prompt_tgt(file_tokens.begin(), file_tokens.end() - 1);
        prompt_tgt.reserve(static_cast<size_t>(prompt_tokens) + decode_tokens);
        const llama_token id_last = file_tokens.back();
        const int n_past = prompt_tokens - 1;

        common_sampler_ptr smpl(common_sampler_init(model_tgt, params.sampling));
        if (!smpl) {
            std::fprintf(stderr, "could not create the target sampler\n");
            return 1;
        }

        DecodeStats stats;
        if (!mtp) {
            stats = decode_plain(ctx_tgt, seq_id, id_last, n_past, decode_tokens, vocab_size);
        } else {
            common_speculative_begin(spec.get(), seq_id, prompt_tgt);
            stats = decode_speculative(ctx_tgt, ctx_dft, smpl, spec.get(),
                                       id_last, n_past, prompt_tgt, decode_tokens, seq_id);
        }

        if (rep >= 0) {
            decode_ns.push_back(stats.decode_ns);
            runs.push_back(stats);
        }
    }

    if (runs.empty()) {
        std::fprintf(stderr, "no timed repetitions completed\n");
        return 1;
    }

    const DecodeStats & last = runs.back();
    const char * ids_path = std::getenv("BENCH_IDS");
    if (ids_path != nullptr && *ids_path != '\0') {
        std::ofstream out(ids_path);
        for (size_t i = 0; i < last.ids.size(); ++i) {
            out << (i == 0 ? "" : ",") << last.ids[i];
        }
        out << "\n";
    }

    std::printf("{\"mode\":\"%s\",\"prompt\":%d,\"decode\":%d,\"chunk\":%d,"
                "\"samples_ns\":[", mtp ? "mtp" : "baseline", prompt_tokens,
                decode_tokens, chunk);
    for (size_t i = 0; i < decode_ns.size(); ++i) {
        std::printf("%s%lld", i == 0 ? "" : ",", decode_ns[i]);
    }
    std::printf("],\"generated\":[");
    for (size_t i = 0; i < runs.size(); ++i) {
        std::printf("%s%d", i == 0 ? "" : ",", runs[i].generated);
    }
    std::printf("],\"drafted\":[");
    for (size_t i = 0; i < runs.size(); ++i) {
        std::printf("%s%d", i == 0 ? "" : ",", runs[i].drafted);
    }
    std::printf("],\"accepted\":[");
    for (size_t i = 0; i < runs.size(); ++i) {
        std::printf("%s%d", i == 0 ? "" : ",", runs[i].accepted);
    }
    std::printf("]}");
    std::puts("");

    return 0;
}
