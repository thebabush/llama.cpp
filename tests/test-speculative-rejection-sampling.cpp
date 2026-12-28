#include "sampling.h"
#include "speculative.h"
#include "llama.h"
#include "common.h"
#include "arg.h"
#include "log.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <random>
#include <unordered_map>

// Tests that common_sampler_sample_and_accept_n_rejection preserves the target
// distribution regardless of what the draft distribution Q looks like.

// all nodes read the same logits, so with greedy sampling the target always picks the same token
static int test_speculative_accept_tree(const llama_model * model, llama_context * ctx) {
    common_params_sampling sampling;
    sampling.temp = 0.0f;

    common_sampler_ptr smpl(common_sampler_init(model, sampling));
    if (!smpl) {
        LOG_ERR("failed to initialize greedy sampler\n");
        return 1;
    }

    const llama_token id    = common_sampler_sample(smpl.get(), ctx, -1);
    const llama_token other = id == 0 ? 1 : 0;

    struct test_case {
        llama_tokens         draft;
        std::vector<int32_t> parents;
        std::vector<int32_t> path;
    };

    const std::vector<test_case> cases = {
        { { other, id, id, other, id, other }, { -1, -1, 0, 1, 1, 4 }, { 1, 4 } }, // node 2 matches but its parent is rejected
        { { id, id, other },                   { -1, 0, -1 },          { 0, 1 } }, // up to a leaf
        { { other },                           { -1 },                 {} },
    };

    for (size_t i = 0; i < cases.size(); ++i) {
        const auto & tc = cases[i];
        std::vector<int32_t> path;
        const auto result = common_sampler_sample_and_accept_tree(smpl.get(), ctx, std::vector<int>(tc.draft.size() + 1, -1), tc.draft, tc.parents, path);
        if (path != tc.path || result != llama_tokens(tc.path.size() + 1, id)) {
            LOG_ERR("accept tree case %zu: unexpected path\n", i);
            return 1;
        }
    }

    return 0;
}

// the draws with shared noise follow the target distribution, and the noise known before a draft predicts all of them
static int test_shared_noise(const llama_model * model, llama_context * ctx, int n_trials) {
    common_params_sampling sampling;
    sampling.seed         = 18;
    sampling.samplers     = { COMMON_SAMPLER_TYPE_TEMPERATURE };
    sampling.temp         = 0.7f;
    sampling.shared_noise = true;

    common_sampler_ptr smpl(common_sampler_init(model, sampling));
    if (!smpl) {
        LOG_ERR("failed to initialize shared noise sampler\n");
        return 1;
    }

    // like the server: a reset, and then the tokens of the prompt
    common_sampler_reset(smpl.get());
    for (const llama_token id : { 1, 2, 3 }) {
        common_sampler_accept(smpl.get(), id, false);
    }

    common_sampler_noise noise = common_sampler_get_noise(smpl.get());
    if (!noise.enabled || noise.seed != 18 || noise.pos != 3) {
        LOG_ERR("shared noise: unexpected state after the prompt\n");
        return 1;
    }

    std::unordered_map<llama_token, int>   counts;
    std::unordered_map<llama_token, float> probs;

    for (int i = 0; i < n_trials; ++i) {
        // the server verifies with copies of the sampler
        if (i % 100 == 0) {
            common_sampler_ptr copy(common_sampler_clone(smpl.get()));
            common_sampler_sample(smpl.get(), ctx, -1);
            common_sampler_accept(smpl.get(), 0, true);
            common_sampler_copy(copy.get(), smpl.get());
        }

        const llama_token id = common_sampler_sample(smpl.get(), ctx, -1);
        common_sampler_accept(smpl.get(), id, true);
        counts[id]++;

        const auto * cur_p = common_sampler_get_candidates(smpl.get(), false);
        llama_token predicted = LLAMA_TOKEN_NULL;
        float best = -INFINITY;
        for (size_t k = 0; k < cur_p->size; ++k) {
            const auto & cand = cur_p->data[k];
            probs[cand.id] = cand.p;
            const float score = cand.logit + noise.get(noise.pos, cand.id);
            if (score > best) {
                best      = score;
                predicted = cand.id;
            }
        }
        noise.accept(id);
        if (predicted != id) {
            LOG_ERR("shared noise: draw %d is %d, the noise predicts %d\n", i, id, predicted);
            return 1;
        }
    }

    for (const auto & [id, p] : probs) {
        const float p_e       = (float) counts[id] / n_trials;
        const float tolerance = 6.0f * std::sqrt(p * (1.0f - p) / n_trials);
        if (std::fabs(p - p_e) > tolerance) {
            LOG_ERR("shared noise: token %d: empirical probability %f too far from target %f\n", id, p_e, p);
            return 1;
        }
    }

    common_sampler_reset(smpl.get());
    auto reset = common_sampler_get_noise(smpl.get());
    if (reset.prefix || reset.pos || reset.seed != 18) {
        return 1;
    }
    auto constrained = sampling;
    constrained.grammar = { COMMON_GRAMMAR_TYPE_USER, "root ::= <[6]>+" };
    for (bool first : { false, true }) {
        common_sampler_ptr g(common_sampler_init(model, constrained));
        if (!g || common_sampler_sample(g.get(), ctx, -1, first) != 6) {
            LOG_ERR("shared noise: grammar did not constrain draw\n");
            return 1;
        }
    }

    // the default seed is resolved to a random one
    common_params_sampling sampling_rnd = sampling;
    sampling_rnd.seed = LLAMA_DEFAULT_SEED;
    common_sampler_ptr smpl_rnd(common_sampler_init(model, sampling_rnd));
    if (common_sampler_get_noise(smpl_rnd.get()).seed != common_sampler_get_seed(smpl_rnd.get()) ||
        common_sampler_get_noise(smpl_rnd.get()).seed == LLAMA_DEFAULT_SEED) {
        LOG_ERR("shared noise: the default seed is not resolved\n");
        return 1;
    }

    // samplers that do not end with `dist` keep their own draw
    std::vector<common_params_sampling> disabled(5, sampling);
    disabled[0].shared_noise     = false;
    disabled[1].temp             = 0.0f;
    disabled[2].mirostat         = 2;
    disabled[3].samplers         = { COMMON_SAMPLER_TYPE_ADAPTIVE_P };
    disabled[4].backend_sampling = true;
    for (size_t i = 0; i < disabled.size(); ++i) {
        common_sampler_ptr s(common_sampler_init(model, disabled[i]));
        if (common_sampler_get_noise(s.get()).enabled) {
            LOG_ERR("shared noise: case %zu must not use it\n", i);
            return 1;
        }
    }

    return 0;
}

static int test_speculative_rejection_sampling(common_params & params, int n_trials) {
    params.sampling.backend_sampling = false;
    auto llama_init = common_init_from_params(params);

    auto * model_tgt = llama_init->model();
    auto * ctx_tgt   = llama_init->context();
    if (!model_tgt || !ctx_tgt) {
        LOG_ERR("failed to initialize target model and context\n");
        return 1;
    }

    const llama_tokens prompt = { 1, 2, 3, 1, 2 };

    // Process the prompt with the target model to get its true distribution for
    // the position right after the prompt.
    common_batch batch = common_batch_get_one(ctx_tgt, prompt);
    if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        LOG_ERR("failed to decode the test prompt\n");
        return 1;
    }

    if (test_speculative_accept_tree(model_tgt, ctx_tgt) != 0) {
        return 1;
    }

    if (test_shared_noise(model_tgt, ctx_tgt, n_trials) != 0) {
        return 1;
    }

    common_params_sampling sampling;
    sampling.seed     = 18;
    sampling.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE };
    sampling.temp     = 1.0f;

    // Initialize the sampler for the target model.
    common_sampler_ptr smpl(common_sampler_init(model_tgt, sampling));
    if (!smpl) {
        LOG_ERR("failed to initialize target sampler\n");
        return 1;
    }

    // Sample once so the sampler chain runs and populates cur_p. We don't need
    // the returned token id itself so the return value is ignored.
    common_sampler_sample(smpl.get(), ctx_tgt, -1);

    // Get the target candidates distribution in sorted order.
    const llama_token_data_array * dist_tgt = common_sampler_get_candidates(smpl.get(), true);

    // Clone smpl before the trial loop starts. We need the dist_tgt pointer to stay valid.
    common_sampler_ptr smpl_verify(common_sampler_clone(smpl.get()));
    if (!smpl_verify) {
        LOG_ERR("failed to clone target sampler\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model_tgt);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::mt19937 rng(18);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::unordered_map<llama_token, int> token_counts;

    std::vector<llama_token_data> q(n_vocab);
    for (int i = 0; i < n_vocab; ++i) {
        q[i].id = i;
        q[i].logit = 0.0f;
    }

    for (int trial = 0; trial < n_trials; ++trial) {
        float q_sum = 0.0f;

        for (auto & td : q) {
            td.p = uni(rng);
            q_sum += td.p;
        }

        const float inv_sum = 1.0f / q_sum;
        for (auto & td : q) {
            td.p *= inv_sum;
        }

        float u = uni(rng);

        // Fallback to the last bucket to absorb residual probability from FP precision loss
        llama_token draft_tok = q.back().id;
        for (const auto & e : q) {
            u -= e.p;
            if (u <= 0.0f) {
                draft_tok = e.id;
                break;
            }
        }

        // Both indices reuse the prompt's last output logits. The second entry
        // is the bonus draw slot; it is always stale and its result is ignored.
        const llama_tokens draft = { draft_tok };
        const std::vector<std::vector<llama_token_data>> draft_q = { q };
        const std::vector<int> idxs = { -1, -1 };

        const std::vector<llama_token> result =
            common_sampler_sample_and_accept_n_rejection(smpl_verify.get(), ctx_tgt, idxs, draft, draft_q, false);

        token_counts[result[0]]++;
    }

    LOG("\n");
    LOG("Empirical vs target distribution after %d trials:\n", n_trials);

    bool   ok      = true;
    size_t covered = 0;

    auto get_count_for = [&](llama_token id) -> int {
        const auto it = token_counts.find(id);
        return it != token_counts.end() ? it->second : 0;
    };

    // Iterate over the target distribution
    for (size_t i = 0; i < dist_tgt->size; ++i) {
        const llama_token id  = dist_tgt->data[i].id;
        const float       p_t = dist_tgt->data[i].p;

        const int   count = get_count_for(id);
        const float p_e   = (float) count / n_trials;
        const float diff  = std::fabs(p_t - p_e);

        // We only deal with ids in dist_tgt, and if each trial result was one
        // of dist_tgt's candidates then covered ends up equal to the number of
        // trials. If not this inconsistency tells us how many trials produced
        // a token outside of the target's distribution.
        covered += count;

        const float standard_error = std::sqrt(p_t * (1.0f - p_t) / n_trials);
        const float tolerance      = 6.0f * standard_error;

        LOG("token %3d : target = %f, empirical = %f, diff = %f, tol = %f\n", id, p_t, p_e, diff, tolerance);

        if (diff > tolerance) {
            LOG_ERR("token %d: empirical probability %f too far from target %f (diff %f > tol %f)\n",
                    id, p_e, p_t, diff, tolerance);
            ok = false;
        }
    }

    if (covered != (size_t) n_trials) {
        LOG_ERR("%zu of %d trials produced a token outside dist_tgt's candidates\n",
                (size_t) n_trials - covered, n_trials);
        ok = false;
    }

    if (!ok) {
        return 1;
    }

    return 0;
}

static int test_tree_support() {
    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
    if (common_speculative_supports_tree(params)) {
        return 1;
    }

    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() / ("test-dflash-headers-" + std::to_string(std::random_device{}()));
    if (!fs::create_directory(dir)) {
        return 1;
    }
    ggml_context_ptr ctx(ggml_init({ 4096, nullptr, false }));
    auto file = [&](const char * name, const char * tensor, uint64_t draft_size = 0) {
        gguf_context_ptr meta(gguf_init_empty());
        gguf_set_val_str(meta.get(), "general.architecture", draft_size ? "muse-glimmer" : "dflash");
        if (draft_size) {
            gguf_set_val_u64(meta.get(), "llama.cpp.dflash2.size", draft_size);
        }
        auto * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        ggml_set_name(t, tensor);
        *static_cast<float *>(t->data) = 0.0f;
        gguf_add_tensor(meta.get(), t);
        const auto path = (dir / name).string();
        GGML_ASSERT(gguf_write_to_file(meta.get(), path.c_str(), false));
        return path;
    };
    params.draft.mparams.path = file("draft.gguf", "blk.0.attn_norm.weight");
    bool ok = !common_speculative_supports_tree(params);
    params.draft.mparams.shards = { file("selector.gguf", "selector_hidden.weight") };
    ok &= common_speculative_supports_tree(params);
    params.types = { COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE };
    ok &= !common_speculative_supports_tree(params);
    params.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 };
    ok &= common_speculative_supports_tree(params);
    params.draft.probabilistic = true;
    ok &= !common_speculative_supports_tree(params);
    params.draft.probabilistic = false;
    params.draft.mparams.shards.push_back(file("markov.gguf", "markov_w1.weight"));
    ok &= !common_speculative_supports_tree(params);

    const auto & selector = params.draft.mparams.shards.front();
    const auto bundle = file("bundle.gguf", "output.weight", fs::file_size(selector));
    const auto offset = fs::file_size(bundle);
    {
        std::ifstream in(selector, std::ios::binary);
        std::ofstream out(bundle, std::ios::binary | std::ios::app);
        out << in.rdbuf();
        GGML_ASSERT(out.good());
    }
    common_params bundled;
    bundled.model.path = bundle;
    common_speculative_resolve_embedded_draft(bundled);
    ok &= !bundled.speculative.has_dft(); // no speculation requested
    bundled.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 };
    auto & model = bundled.speculative.draft.mparams;
    model.path = selector;
    common_speculative_resolve_embedded_draft(bundled);
    ok &= model.path == selector && model.gguf_offset == 0; // external draft wins
    model = {};
    common_speculative_resolve_embedded_draft(bundled);
    ok &= model.path == bundle && model.gguf_offset == offset;
    ok &= common_speculative_supports_tree(bundled.speculative);
    model = {};
    fs::resize_file(bundle, fs::file_size(bundle) - 1);
    try {
        common_speculative_resolve_embedded_draft(bundled);
        ok = false;
    } catch (const std::invalid_argument &) {
        ok &= !bundled.speculative.has_dft();
    }
    fs::remove_all(dir);
    if (!ok) {
        LOG_ERR("unexpected draft tree support based on the sidecar headers\n");
        return 1;
    }
    return 0;
}

static int test_speculative_tree() {
    if (test_tree_support() != 0) {
        return 1;
    }

    // 2 positions, top_k = 2, one unused float at the end of each row
    // position 1: 10 (p = 0.6), 11 (0.4), position 2: 20 (0.9 after 10, 0.5 after 11), 21 (0.1 after 10, 0.5 after 11)
    const float t = 1.5f; // the temperature of the tree
    const std::vector<float> lattice = {
        10.0f, 11.0f, t*std::log(0.6f), t*std::log(0.4f), t*std::log(0.6f), t*std::log(0.4f), 0.0f,
        21.0f, 20.0f, t*std::log(0.1f), t*std::log(0.9f), t*std::log(0.5f), t*std::log(0.5f), 0.0f,
    };

    struct test_case {
        int32_t n_pos;
        int32_t n_nodes;
        float   p_min;
        llama_tokens         tokens;
        std::vector<int32_t> parents;
        int32_t max_leaves = 0;
    };

    const std::vector<test_case> cases = {
        { 2, 8, 0.0f, { 10, 20, 11, 20, 21, 21 }, { -1, 0, -1, 2, 2, 0 } }, // the whole lattice, the tie goes to the lower id
        { 2, 8, 0.0f, { 10, 20 },                 { -1, 0 }, 1 },
        { 2, 8, 0.0f, { 10, 20, 11, 20 },         { -1, 0, -1, 2 }, 2 },
        { 2, 8, 0.0f, { 10, 20, 11, 20, 21 },     { -1, 0, -1, 2, 2 }, 3 },
        { 2, 3, 0.0f, { 10, 20, 11 },             { -1, 0, -1 } },
        { 2, 8, 0.5f, { 10, 20 },                 { -1, 0 } },
        { 1, 8, 0.0f, { 10, 11 },                 { -1, -1 } },
        { 0, 8, 0.0f, {},                         {} },
    };

    for (size_t i = 0; i < cases.size(); ++i) {
        const auto & tc = cases[i];
        llama_tokens         tokens;
        std::vector<int32_t> parents;
        common_speculative_build_tree(lattice.data(), 7, tc.n_pos, 2, tc.n_nodes, tc.p_min, tokens, parents, {}, 1.0f, tc.max_leaves);
        if (tokens != tc.tokens || parents != tc.parents) {
            LOG_ERR("draft tree case %zu: unexpected tree\n", i);
            return 1;
        }
    }

    // Both roots outrank any child, but only one sequence is available.
    // The second root must not prevent an extension of the first.
    auto flat = lattice;
    flat[2] = flat[3] = 0.0f;
    llama_tokens tokens;
    std::vector<int32_t> parents;
    common_speculative_build_tree(flat.data(), 7, 2, 2, 4, 0, tokens, parents, {}, 1.0f, 1);
    if (tokens != llama_tokens{10, 20} || parents != std::vector<int32_t>{-1, 0}) {
        LOG_ERR("failed to grow a single leaf past an unaffordable sibling\n");
        return 1;
    }

    return 0;
}

static int test_noise() {
    // argmax of log(p) + noise is a sample of p, also for near seeds and positions
    const std::vector<float> p = { 0.5f, 0.3f, 0.15f, 0.05f };
    const int n = 100000;

    std::vector<int> counts(p.size());
    int n_same_pos  = 0; // the same token at the next position
    int n_same_seed = 0; // the same token with the next seed

    auto draw = [&](uint32_t seed, int64_t pos) {
        const common_sampler_noise noise = { true, seed, 0 };
        size_t best = 0;
        for (size_t k = 1; k < p.size(); ++k) {
            if (std::log(p[k]) + noise.get(pos, k) > std::log(p[best]) + noise.get(pos, best)) {
                best = k;
            }
        }
        return best;
    };

    for (int i = 0; i < n; ++i) {
        const size_t id = draw(42, i);
        counts[id]++;
        n_same_pos  += id == draw(42, i + 1);
        n_same_seed += id == draw(43, i);
    }

    auto check = [&](const char * name, int count, float expected) {
        const float tolerance = 6.0f * std::sqrt(expected * (1.0f - expected) / n);
        if (std::fabs((float) count / n - expected) > tolerance) {
            LOG_ERR("noise: %s: %f, expected %f\n", name, (float) count / n, expected);
            return false;
        }
        return true;
    };

    bool  ok     = true;
    float p_same = 0.0f; // probability that two independent draws are equal
    for (size_t k = 0; k < p.size(); ++k) {
        ok &= check("frequency", counts[k], p[k]);
        p_same += p[k] * p[k];
    }
    ok &= check("next position", n_same_pos,  p_same);
    ok &= check("next seed",     n_same_seed, p_same);

    return ok ? 0 : 1;
}

// Compare the prefix-conditioned ranking with an exhaustive two-level tree.
static int test_prefix_noise() {
    constexpr int k = 16, stride = k + k*k;
    std::vector<float> rows(2*stride, 0);
    for (int j = 0; j < k; ++j) {
        rows[j] = j;
        rows[stride+j] = k+j;
    }
    for (uint32_t seed = 0; seed < 32; ++seed) {
        common_sampler_noise root = { true, seed, 0 };
        root.accept(23);
        auto left = root, right = root;
        left.accept(1);
        right.accept(2);
        if (left.get(left.pos, 3) == right.get(right.pos, 3)) {
            return 1;
        }
        struct edge { double p; int parent; int id; };
        std::vector<edge> paths;
        auto expand = [&](common_sampler_noise state, double prob, int parent) {
            const double q = 1.0/k;
            const int start = parent < 0 ? 0 : k;
            auto weight = [&](double mass, int id) {
                return std::pow(mass, 1/0.8)*std::exp(double(state.get(state.pos, id)));
            };
            double z = 0;
            for (int j = start; j < start+k; ++j) {
                z += weight(q, j);
            }
            for (int j = start; j < start+k; ++j) {
                paths.push_back({ prob*0.5*(q + weight(q, j)/z), parent, j });
            }
        };
        expand(root, 1, -1);
        for (int j = 0; j < k; ++j) {
            auto child = root;
            child.accept(j);
            expand(child, paths[j].p, j);
        }
        std::sort(paths.begin(), paths.end(), [](edge a, edge b) { return a.p > b.p; });
        llama_tokens tokens;
        std::vector<int32_t> parents;
        common_speculative_build_tree(rows.data(), stride, 2, k, 24, 0, tokens, parents, root, 0.8f);
        if (tokens.size() != 24) {
            return 1;
        }
        for (int j = 0; j < 24; ++j) {
            const int parent = parents[j] < 0 ? -1 : tokens.at(parents[j]);
            if (paths[j].id != tokens[j] || paths[j].parent != parent) {
                LOG_ERR("prefix ranking mismatch at seed %u, node %d\n", seed, j);
                return 1;
            }
        }
    }
    return 0;
}

struct parsed_args {
    int n_trials;
    std::vector<char *> argv;
};

static std::optional<parsed_args> parse_n_trials_arg(int argc, char ** argv, int default_n_trials) {
    parsed_args result;
    result.n_trials = default_n_trials;
    result.argv.push_back(argv[0]);

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--n-trials") == 0) {
            if (i + 1 >= argc) {
                LOG_ERR("%s: --n-trials requires a number argument\n", __func__);
                return std::nullopt;
            }
            int value = std::atoi(argv[i + 1]);
            if (value <= 0) {
                LOG_ERR("%s: --n-trials requires a positive number argument\n", __func__);
                return std::nullopt;
            }
            result.n_trials = value;
            i++;
        } else {
            result.argv.push_back(argv[i]);
        }
    }
    result.argv.push_back(nullptr);

    return result;
}

int main(int argc, char ** argv) {
    if (argc == 2 && std::string(argv[1]) == "--tree-only") {
        return test_speculative_tree() || test_noise() || test_prefix_noise();
    }
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    params.n_ctx = 256;

    common_init();

    auto parsed = parse_n_trials_arg(argc, argv, 5000);
    if (!parsed) {
        return 1;
    }
    const int fargc = (int) parsed->argv.size() - 1;

    if (!common_params_parse(fargc, parsed->argv.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    if (test_speculative_tree() != 0 || test_noise() != 0 || test_prefix_noise() != 0) {
        return 1;
    }

    LOG("Using target model '%s'\n", params.model.path.c_str());

    llama_backend_init();

    const int result = test_speculative_rejection_sampling(params, parsed->n_trials);
    if (result == 0) {
        LOG("\nAll tests passed.\n");
    } else {
        LOG("\nSome tests failed.\n");
    }

    llama_backend_free();
    return result;
}
