#include "llama.h"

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

/* Exact matching GBNF grammar for the 5-tool schema in bench_qwen35_toolcall.c */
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

int main(int argc, char **argv) {
    const char *gguf_path = (argc > 1) ? argv[1]
        : "/home/ticket/workspaces/lila/models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf";
    const char *out_json = (argc > 2) ? argv[2] : "build/llama_gbnf.json";
    int n_threads = (argc > 3) ? std::atoi(argv[3]) : 2;
    int max_gen = 96;

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model *model = llama_model_load_from_file(gguf_path, mparams);
    if (!model) {
        fprintf(stderr, "ERROR: failed to load GGUF: %s\n", gguf_path);
        return 1;
    }
    const llama_vocab *vocab = llama_model_get_vocab(model);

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

    struct PromptResult {
        int idx;
        int n_prompt;
        int n_gen;
        double decode_ms;
        double sampler_ms;
        double total_ms;
        std::string text;
    };
    std::vector<PromptResult> results;

    for (int p = 0; p < 10; ++p) {
        std::string full_prompt =
            std::string("<|im_start|>system\n") + kSystemPrompt + "<|im_end|>\n"
            + "<|im_start|>user\n" + kPrompts[p] + "<|im_end|>\n"
            + "<|im_start|>assistant\n<think>\n</think>\n";

        std::vector<llama_token> ptoks(1024);
        int n_ptoks = llama_tokenize(vocab, full_prompt.c_str(), (int)full_prompt.size(),
                                     ptoks.data(), (int)ptoks.size(), false, true);
        if (n_ptoks < 0) {
            fprintf(stderr, "ERROR: tokenize failed on prompt %d\n", p);
            return 1;
        }
        ptoks.resize((size_t)n_ptoks);

        llama_memory_clear(llama_get_memory(ctx), true);

        /* Prefill prompt (not timed in decode) */
        llama_batch batch = llama_batch_get_one(ptoks.data(), n_ptoks);
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "ERROR: prompt decode failed on prompt %d\n", p);
            return 1;
        }

        /* Build fresh GBNF + greedy sampler chain */
        llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
        llama_sampler *smpl = llama_sampler_chain_init(sparams);
        llama_sampler *gram = llama_sampler_init_grammar(vocab, kGbnfGrammar, "root");
        if (!gram) {
            fprintf(stderr, "ERROR: llama_sampler_init_grammar failed!\n");
            return 1;
        }
        llama_sampler_chain_add(smpl, gram);
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

        std::string out_text;
        int n_gen = 0;
        double decode_ms = 0.0;
        double sampler_ms = 0.0;

        double t_tot0 = now_ms();
        for (int step = 0; step < max_gen; ++step) {
            double ts0 = now_ms();
            llama_token tok = llama_sampler_sample(smpl, ctx, -1);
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
                fprintf(stderr, "ERROR: token decode failed on prompt %d step %d\n", p, step);
                break;
            }
            decode_ms += (now_ms() - td0);
        }
        double t_tot_ms = now_ms() - t_tot0;
        llama_sampler_free(smpl);

        printf("[llama-GBNF Prompt %2d] toks=%2d tot=%.1fms (dec=%.1fms, smpl=%.1fms, %.2f ms/tok) | %s\n",
               p + 1, n_gen, t_tot_ms, decode_ms, sampler_ms,
               n_gen > 0 ? t_tot_ms / n_gen : 0.0,
               out_text.c_str());
        fflush(stdout);

        results.push_back({p + 1, n_ptoks, n_gen, decode_ms, sampler_ms, t_tot_ms, out_text});
    }

    FILE *f = fopen(out_json, "w");
    if (!f) {
        fprintf(stderr, "ERROR: cannot write %s\n", out_json);
        return 1;
    }
    int tot_toks = 0;
    double tot_ms = 0.0, tot_dec = 0.0, tot_smpl = 0.0;
    for (const auto &r : results) {
        tot_toks += r.n_gen;
        tot_ms += r.total_ms;
        tot_dec += r.decode_ms;
        tot_smpl += r.sampler_ms;
    }
    fprintf(f, "{\n");
    fprintf(f, "  \"gguf_path\": \"%s\",\n", gguf_path);
    fprintf(f, "  \"n_threads\": %d,\n", n_threads);
    fprintf(f, "  \"total_tokens\": %d,\n", tot_toks);
    fprintf(f, "  \"total_ms\": %.3f,\n", tot_ms);
    fprintf(f, "  \"decode_ms\": %.3f,\n", tot_dec);
    fprintf(f, "  \"sampler_ms\": %.3f,\n", tot_smpl);
    fprintf(f, "  \"ms_per_token\": %.3f,\n", tot_toks > 0 ? tot_ms / tot_toks : 0.0);
    fprintf(f, "  \"sampler_ms_per_token\": %.3f,\n", tot_toks > 0 ? tot_smpl / tot_toks : 0.0);
    fprintf(f, "  \"prompts\": [\n");
    for (size_t i = 0; i < results.size(); ++i) {
        const auto &r = results[i];
        fprintf(f, "    {\"idx\": %d, \"prompt_tokens\": %d, \"gen_tokens\": %d, "
                   "\"total_ms\": %.3f, \"decode_ms\": %.3f, \"sampler_ms\": %.3f, "
                   "\"ms_per_token\": %.3f, \"text\": ",
                r.idx, r.n_prompt, r.n_gen, r.total_ms, r.decode_ms, r.sampler_ms,
                r.n_gen > 0 ? r.total_ms / r.n_gen : 0.0);
        json_escape_print(f, r.text);
        fprintf(f, "}%s\n", (i + 1 < results.size()) ? "," : "");
    }
    fprintf(f, "  ]\n}\n");
    fclose(f);

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
