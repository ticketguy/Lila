#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

static inline double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

struct ProcStat {
    unsigned long long steal = 0;
    unsigned long long iowait = 0;
    unsigned long long total = 0;
    double loadavg_1m = 0.0;
};

static ProcStat read_proc_stat() {
    ProcStat st;
    if (FILE *fp = fopen("/proc/stat", "r")) {
        char line[512];
        if (fgets(line, sizeof(line), fp)) {
            unsigned long long u=0, n=0, s=0, idle=0, io=0, irq=0, sirq=0, steal=0;
            int k = sscanf(line, "cpu %llu %llu %llu %llu %llu %llu %llu %llu",
                           &u, &n, &s, &idle, &io, &irq, &sirq, &steal);
            if (k >= 5) {
                st.iowait = io;
                st.steal = (k >= 8) ? steal : 0;
                st.total = u + n + s + idle + io + irq + sirq + st.steal;
            }
        }
        fclose(fp);
    }
    if (FILE *fp = fopen("/proc/loadavg", "r")) {
        if (fscanf(fp, "%lf", &st.loadavg_1m) != 1) st.loadavg_1m = 0.0;
        fclose(fp);
    }
    return st;
}

static const char *kSystemPrompt =
    "You are a tool-calling assistant. Respond ONLY with a single tool call in exact format:\n"
    "<tool_call>\n{\"name\": \"<tool>\", \"arguments\": {<args>}}\n</tool_call>\n"
    "Available tools:\n"
    "1. get_weather(city: string, units: \"celsius\"|\"fahrenheit\")\n"
    "2. search_notes(query: string, limit: int, case_sensitive: bool)\n"
    "3. read_file(path: string, line: int)\n"
    "4. calculate(expr: string, precision: float)\n"
    "5. set_alarm(label: string, minutes: int, repeat: bool)\n";

static const char *kPrompts[10] = {
    "What is the current weather in Tokyo in celsius?",
    "Check the weather in New York using fahrenheit.",
    "Search my notes for quarterly budget, return top 5 results, case insensitive.",
    "Find notes matching GPU kernel with limit 10 and case sensitive enabled.",
    "Read the file README.md starting at line 42.",
    "Open src/main.c at line 120.",
    "Calculate 128 * 45 with precision 0.01.",
    "Compute 355 / 113 to precision 0.001.",
    "Set a non-repeating alarm labeled standup in 15 minutes.",
    "Set a repeating alarm labeled stretch in 60 minutes."
};

static const char *kGbnfGrammar = R"(root ::= "<tool_call>\n{\"name\": " tool-body "}\n</tool_call>"
tool-body ::= "\"get_weather\", \"arguments\": {\"city\": " jstr ", \"units\": " units "}" | "\"search_notes\", \"arguments\": {\"query\": " jstr ", \"limit\": " jint ", \"case_sensitive\": " jbool "}" | "\"read_file\", \"arguments\": {\"path\": " jstr ", \"line\": " jint "}" | "\"calculate\", \"arguments\": {\"expr\": " jstr ", \"precision\": " jfloat "}" | "\"set_alarm\", \"arguments\": {\"label\": " jstr ", \"minutes\": " jint ", \"repeat\": " jbool "}"
jstr ::= "\"" [^"\\\x00-\x1f]{1,32} "\""
units ::= "\"celsius\"" | "\"fahrenheit\""
jint ::= "-"? [0-9]{1,5}
jfloat ::= "-"? [0-9]{1,4} ("." [0-9]{1,4})?
jbool ::= "true" | "false"
)";

static void json_escape_print(FILE *f, const std::string &s) {
    fputc('"', f);
    for (unsigned char c : s) {
        if (c == '"') fputs("\\\"", f);
        else if (c == '\\') fputs("\\\\", f);
        else if (c == '\n') fputs("\\n", f);
        else if (c == '\r') fputs("\\r", f);
        else if (c == '\t') fputs("\\t", f);
        else if (c < 0x20) fprintf(f, "\\u%04x", c);
        else fputc(c, f);
    }
    fputc('"', f);
}

enum BenchMode {
    MODE_NO_GRAMMAR = 0,
    MODE_GBNF_SAMPLE_FIRST = 1,
    MODE_GBNF_EAGER = 2,
};

struct PromptResult {
    int idx;
    int n_prompt;
    int n_gen;
    int fallback_tokens;
    double decode_ms;
    double sampler_ms;
    double total_ms;
    std::string text;
};

struct ModeSummary {
    const char *name;
    std::vector<PromptResult> prompts;
    int total_tokens = 0;
    int total_fallbacks = 0;
    double total_ms = 0.0;
    double decode_ms = 0.0;
    double sampler_ms = 0.0;
    unsigned long long steal_delta = 0;
    unsigned long long iowait_delta = 0;
    unsigned long long cpu_total_delta = 0;
    double load_before = 0.0;
    double load_after = 0.0;
};

static ModeSummary run_mode(BenchMode mode,
                            const char *mode_name,
                            llama_context *ctx,
                            const llama_vocab *vocab,
                            int n_vocab) {
    ModeSummary ms;
    ms.name = mode_name;
    const int max_gen = 96;
    std::vector<llama_token_data> cur_p_vec((size_t)n_vocab);

    ProcStat st0 = read_proc_stat();
    ms.load_before = st0.loadavg_1m;

    for (int p = 0; p < 10; ++p) {
        std::string full_prompt =
            std::string("<|im_start|>system\n") + kSystemPrompt + "<|im_end|>\n"
            + "<|im_start|>user\n" + kPrompts[p] + "<|im_end|>\n"
            + "<|im_start|>assistant\n<think>\n</think>\n";

        std::vector<llama_token> ptoks(1024);
        int n_ptoks = llama_tokenize(vocab, full_prompt.c_str(), (int)full_prompt.size(),
                                     ptoks.data(), (int)ptoks.size(), false, true);
        if (n_ptoks < 0) {
            fprintf(stderr, "ERROR: llama_tokenize failed on prompt %d\n", p);
            std::exit(1);
        }
        ptoks.resize((size_t)n_ptoks);

        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch batch = llama_batch_get_one(ptoks.data(), n_ptoks);
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "ERROR: prompt decode failed on prompt %d\n", p);
            std::exit(1);
        }

        llama_sampler *smpl = nullptr;
        llama_sampler *gram = nullptr;
        if (mode == MODE_NO_GRAMMAR) {
            llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
            smpl = llama_sampler_chain_init(sparams);
            llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
        } else if (mode == MODE_GBNF_SAMPLE_FIRST) {
            gram = llama_sampler_init_grammar(vocab, kGbnfGrammar, "root");
            if (!gram) {
                fprintf(stderr, "ERROR: llama_sampler_init_grammar failed\n");
                std::exit(1);
            }
        } else {
            llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
            smpl = llama_sampler_chain_init(sparams);
            gram = llama_sampler_init_grammar(vocab, kGbnfGrammar, "root");
            if (!gram) {
                fprintf(stderr, "ERROR: llama_sampler_init_grammar failed\n");
                std::exit(1);
            }
            llama_sampler_chain_add(smpl, gram);
            llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
        }

        std::string out_text;
        int n_gen = 0;
        int n_fallback = 0;
        double decode_ms = 0.0;
        double sampler_ms = 0.0;

        double t_tot0 = now_ms();
        for (int step = 0; step < max_gen; ++step) {
            double ts0 = now_ms();
            llama_token tok = 0;
            if (mode == MODE_GBNF_SAMPLE_FIRST) {
                /* Default sample-first GBNF path (grammar_first = false):
                 * 1. Pick unconstrained greedy candidate from logits
                 * 2. Check ONLY that 1 candidate against grammar
                 * 3. Fall back to full-vocab grammar scan ONLY if rejected */
                const float *logits = llama_get_logits_ith(ctx, -1);
                llama_token best_id = 0;
                float best_l = logits[0];
                for (int i = 1; i < n_vocab; ++i) {
                    if (logits[i] > best_l) {
                        best_l = logits[i];
                        best_id = i;
                    }
                }
                llama_token_data single = { best_id, best_l, 0.0f };
                llama_token_data_array sarr = { &single, 1, 0, false };
                llama_sampler_apply(gram, &sarr);
                if (std::isfinite(single.logit) && single.logit > -1e29f) {
                    tok = best_id;
                    llama_sampler_accept(gram, tok);
                } else {
                    n_fallback++;
                    for (int i = 0; i < n_vocab; ++i) {
                        cur_p_vec[(size_t)i] = { i, logits[i], 0.0f };
                    }
                    llama_token_data_array full_arr = {
                        cur_p_vec.data(), (size_t)n_vocab, -1, false
                    };
                    llama_sampler_apply(gram, &full_arr);
                    llama_token g_best = -1;
                    float g_l = -1e30f;
                    for (int i = 0; i < n_vocab; ++i) {
                        if (std::isfinite(cur_p_vec[(size_t)i].logit) &&
                            cur_p_vec[(size_t)i].logit > g_l) {
                            g_l = cur_p_vec[(size_t)i].logit;
                            g_best = cur_p_vec[(size_t)i].id;
                        }
                    }
                    if (g_best < 0) {
                        fprintf(stderr, "ERROR: no grammar token survived on prompt %d step %d\n", p, step);
                        std::exit(2);
                    }
                    tok = g_best;
                    llama_sampler_accept(gram, tok);
                }
            } else {
                tok = llama_sampler_sample(smpl, ctx, -1);
            }
            sampler_ms += (now_ms() - ts0);

            if (llama_vocab_is_eog(vocab, tok)) {
                break;
            }
            char piece[256];
            int plen = llama_token_to_piece(vocab, tok, piece, sizeof(piece), 0, true);
            if (plen > 0) {
                out_text.append(piece, (size_t)plen);
            }
            n_gen++;

            if (out_text.find("</tool_call>") != std::string::npos) {
                break;
            }

            double td0 = now_ms();
            llama_batch b1 = llama_batch_get_one(&tok, 1);
            if (llama_decode(ctx, b1) != 0) {
                fprintf(stderr, "ERROR: token decode failed prompt=%d step=%d\n", p, step);
                break;
            }
            decode_ms += (now_ms() - td0);
        }
        double t_tot_ms = now_ms() - t_tot0;

        if (smpl) llama_sampler_free(smpl);
        else if (gram) llama_sampler_free(gram);

        printf("[%s Prompt %2d] toks=%2d fb=%2d tot=%.1fms (dec=%.1fms smpl=%.1fms, %.2f ms/tok, %.2f tok/s) | %s\n",
               mode_name, p + 1, n_gen, n_fallback, t_tot_ms, decode_ms, sampler_ms,
               n_gen > 0 ? t_tot_ms / n_gen : 0.0,
               t_tot_ms > 0 ? (1000.0 * n_gen / t_tot_ms) : 0.0,
               out_text.c_str());
        fflush(stdout);

        ms.total_tokens += n_gen;
        ms.total_fallbacks += n_fallback;
        ms.total_ms += t_tot_ms;
        ms.decode_ms += decode_ms;
        ms.sampler_ms += sampler_ms;
        ms.prompts.push_back({p + 1, n_ptoks, n_gen, n_fallback, decode_ms, sampler_ms, t_tot_ms, out_text});
    }

    ProcStat st1 = read_proc_stat();
    ms.load_after = st1.loadavg_1m;
    ms.steal_delta = (st1.steal >= st0.steal) ? (st1.steal - st0.steal) : 0;
    ms.iowait_delta = (st1.iowait >= st0.iowait) ? (st1.iowait - st0.iowait) : 0;
    ms.cpu_total_delta = (st1.total >= st0.total) ? (st1.total - st0.total) : 0;
    return ms;
}

int main(int argc, char **argv) {
    const char *gguf_path = (argc > 1) ? argv[1]
        : "/home/ticket/workspaces/lila/models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf";
    const char *out_json = (argc > 2) ? argv[2] : "build/llama_gbnf_v2.json";
    int n_threads = (argc > 3) ? std::atoi(argv[3]) : 2;

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model *model = llama_model_load_from_file(gguf_path, mparams);
    if (!model) {
        fprintf(stderr, "ERROR: failed to load GGUF: %s\n", gguf_path);
        return 1;
    }
    const llama_vocab *vocab = llama_model_get_vocab(model);
    int n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 1024;
    cparams.n_batch = 512;
    cparams.n_ubatch = 512;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    llama_context *ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "ERROR: failed to init llama_context\n");
        llama_model_free(model);
        return 1;
    }

    ModeSummary no_gram = run_mode(MODE_NO_GRAMMAR, "llama_no_grammar", ctx, vocab, n_vocab);
    ModeSummary sf_gram = run_mode(MODE_GBNF_SAMPLE_FIRST, "llama_gbnf_sample_first", ctx, vocab, n_vocab);
    ModeSummary eg_gram = run_mode(MODE_GBNF_EAGER, "llama_gbnf_eager", ctx, vocab, n_vocab);

    int text_match_sf_vs_eager = 0;
    for (int i = 0; i < 10; ++i) {
        if (sf_gram.prompts[i].text == eg_gram.prompts[i].text) {
            text_match_sf_vs_eager++;
        }
    }
    printf("\n[Parity] llama_gbnf_sample_first vs llama_gbnf_eager exact text match: %d/10\n",
           text_match_sf_vs_eager);

    FILE *f = fopen(out_json, "w");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open %s\n", out_json);
        return 1;
    }
    ModeSummary *modes[3] = { &no_gram, &sf_gram, &eg_gram };
    fprintf(f, "{\n");
    fprintf(f, "  \"gguf_path\": \"%s\",\n", gguf_path);
    fprintf(f, "  \"n_threads\": %d,\n", n_threads);
    fprintf(f, "  \"n_vocab\": %d,\n", n_vocab);
    fprintf(f, "  \"sample_first_vs_eager_exact_text_matches\": %d,\n", text_match_sf_vs_eager);
    fprintf(f, "  \"modes\": {\n");
    for (int m = 0; m < 3; ++m) {
        ModeSummary *ms = modes[m];
        double ms_tok = ms->total_tokens > 0 ? ms->total_ms / ms->total_tokens : 0.0;
        double tok_s = ms->total_ms > 0 ? (1000.0 * ms->total_tokens / ms->total_ms) : 0.0;
        fprintf(f, "    \"%s\": {\n", ms->name);
        fprintf(f, "      \"total_tokens\": %d,\n", ms->total_tokens);
        fprintf(f, "      \"fallback_tokens\": %d,\n", ms->total_fallbacks);
        fprintf(f, "      \"fallback_rate_pct\": %.3f,\n",
                ms->total_tokens > 0 ? (100.0 * ms->total_fallbacks / ms->total_tokens) : 0.0);
        fprintf(f, "      \"total_ms\": %.3f,\n", ms->total_ms);
        fprintf(f, "      \"decode_ms\": %.3f,\n", ms->decode_ms);
        fprintf(f, "      \"sampler_ms\": %.3f,\n", ms->sampler_ms);
        fprintf(f, "      \"ms_per_tok\": %.3f,\n", ms_tok);
        fprintf(f, "      \"tok_per_s\": %.3f,\n", tok_s);
        fprintf(f, "      \"decode_ms_per_tok\": %.3f,\n",
                ms->total_tokens > 0 ? ms->decode_ms / ms->total_tokens : 0.0);
        fprintf(f, "      \"sampler_ms_per_tok\": %.3f,\n",
                ms->total_tokens > 0 ? ms->sampler_ms / ms->total_tokens : 0.0);
        fprintf(f, "      \"steal_delta\": %llu,\n", ms->steal_delta);
        fprintf(f, "      \"iowait_delta\": %llu,\n", ms->iowait_delta);
        fprintf(f, "      \"cpu_total_delta\": %llu,\n", ms->cpu_total_delta);
        fprintf(f, "      \"loadavg_before\": %.2f,\n", ms->load_before);
        fprintf(f, "      \"loadavg_after\": %.2f,\n", ms->load_after);
        fprintf(f, "      \"prompts\": [\n");
        for (size_t i = 0; i < ms->prompts.size(); ++i) {
            const auto &r = ms->prompts[i];
            fprintf(f, "        {\"idx\": %d, \"prompt_tokens\": %d, \"gen_tokens\": %d, "
                       "\"fallback_tokens\": %d, \"total_ms\": %.3f, \"decode_ms\": %.3f, "
                       "\"sampler_ms\": %.3f, \"ms_per_tok\": %.3f, \"tok_per_s\": %.3f, \"text\": ",
                    r.idx, r.n_prompt, r.n_gen, r.fallback_tokens, r.total_ms, r.decode_ms, r.sampler_ms,
                    r.n_gen > 0 ? r.total_ms / r.n_gen : 0.0,
                    r.total_ms > 0 ? (1000.0 * r.n_gen / r.total_ms) : 0.0);
            json_escape_print(f, r.text);
            fprintf(f, "}%s\n", (i + 1 < ms->prompts.size()) ? "," : "");
        }
        fprintf(f, "      ]\n");
        fprintf(f, "    }%s\n", (m + 1 < 3) ? "," : "");
    }
    fprintf(f, "  }\n}\n");
    fclose(f);

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
