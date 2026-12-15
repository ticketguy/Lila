#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "asi_grammar_sparse.h"
#include "lila_asi.h"
#include "lila_lm_head_candidate.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

/* ============================================================================
 * Link-time --wrap=lila_lhc_forward_pool hook (ZERO changes to source/engine/asi/)
 * ============================================================================ */

extern int __real_lila_lhc_forward_pool(const LilaLhcIndex *index,
                                        LilaLhcWorkspace *ws,
                                        LilaLhcDispatchFn dispatch_fn,
                                        void *pool_opaque,
                                        const uint8_t *q6k_weights,
                                        const float *x_norm,
                                        float *out_logits,
                                        int fp32_ref);

typedef struct {
    int mode; /* 0 = unconstrained Sieve, 1 = E05 Grammar-Aware Sparse */
    int skip_lm_head; /* 1 = skip lm_head completely (0 ms, Case 1 forced-skip batch) */
    AsiGrammarEngine *grammar;
    uint32_t vocab_size;
    uint32_t hidden_size;

    uint64_t lm_head_calls;
    uint64_t sparse_calls;
    uint64_t sieve_calls;
    uint64_t sparse_rows_sum;
    double   lm_head_ms_sum;
    double   sparse_ms_sum;
    double   sieve_ms_sum;

    /* One-shot full Q6_K calibration */
    int      full_cal_remaining;
    double   full_cal_ms_sum;
    uint64_t full_cal_calls;
    float   *full_cal_tmp;
} LmHeadHookState;

static LmHeadHookState g_hook;

typedef struct {
    const LilaLhcIndex *index;
    LilaLhcWorkspace *ws;
    LilaLhcDispatchFn dispatch_fn;
    void *pool_opaque;
} SieveBridgeCtx;

static int sieve_bridge_cb(void *sieve_ctx,
                           const uint8_t *q6k_weights,
                           const float *x_norm,
                           float *out_logits,
                           int fp32_ref) {
    SieveBridgeCtx *b = (SieveBridgeCtx *)sieve_ctx;
    return __real_lila_lhc_forward_pool(b->index, b->ws, b->dispatch_fn, b->pool_opaque,
                                        q6k_weights, x_norm, out_logits, fp32_ref);
}

int __wrap_lila_lhc_forward_pool(const LilaLhcIndex *index,
                                 LilaLhcWorkspace *ws,
                                 LilaLhcDispatchFn dispatch_fn,
                                 void *pool_opaque,
                                 const uint8_t *q6k_weights,
                                 const float *x_norm,
                                 float *out_logits,
                                 int fp32_ref) {
    if (g_hook.skip_lm_head) {
        return 0;
    }

    /* Optional full exact Q6_K calibration on real Qwen3.5 hidden states */
    if (g_hook.full_cal_remaining > 0 && g_hook.full_cal_tmp) {
        double tf0 = now_ms();
        asi_grammar_full_lm_head_q6k(q6k_weights, g_hook.vocab_size, g_hook.hidden_size,
                                     x_norm, g_hook.full_cal_tmp, fp32_ref,
                                     dispatch_fn, pool_opaque);
        g_hook.full_cal_ms_sum += (now_ms() - tf0);
        g_hook.full_cal_calls++;
        g_hook.full_cal_remaining--;
    }

    double t0 = now_ms();
    int rc = 0;

    if (g_hook.mode == 1 && g_hook.grammar != NULL) {
        SieveBridgeCtx bctx = { index, ws, dispatch_fn, pool_opaque };
        AsiGrammarDispatchMode dmode = 0;
        const int32_t *legal_ids = NULL;
        uint32_t n_legal = 0u;
        asi_grammar_get_legal_ids(g_hook.grammar, &legal_ids, &n_legal);

        rc = asi_grammar_lm_head_forward_q6k(g_hook.grammar, q6k_weights,
                                             g_hook.vocab_size, g_hook.hidden_size,
                                             x_norm, out_logits, fp32_ref,
                                             dispatch_fn, pool_opaque,
                                             sieve_bridge_cb, &bctx, &dmode);
        double dt = now_ms() - t0;
        g_hook.lm_head_calls++;
        g_hook.lm_head_ms_sum += dt;
        if (dmode == ASI_DISPATCH_SPARSE_Q6K) {
            g_hook.sparse_calls++;
            g_hook.sparse_rows_sum += n_legal;
            g_hook.sparse_ms_sum += dt;
        } else {
            g_hook.sieve_calls++;
            g_hook.sieve_ms_sum += dt;
        }
    } else {
        rc = __real_lila_lhc_forward_pool(index, ws, dispatch_fn, pool_opaque,
                                          q6k_weights, x_norm, out_logits, fp32_ref);
        double dt = now_ms() - t0;
        g_hook.lm_head_calls++;
        g_hook.sieve_calls++;
        g_hook.lm_head_ms_sum += dt;
        g_hook.sieve_ms_sum += dt;
    }

    return rc;
}

static void hook_reset_counters(int mode, AsiGrammarEngine *g) {
    g_hook.mode = mode;
    g_hook.skip_lm_head = 0;
    g_hook.grammar = g;
    g_hook.lm_head_calls = 0;
    g_hook.sparse_calls = 0;
    g_hook.sieve_calls = 0;
    g_hook.sparse_rows_sum = 0;
    g_hook.lm_head_ms_sum = 0.0;
    g_hook.sparse_ms_sum = 0.0;
    g_hook.sieve_ms_sum = 0.0;
}

/* ============================================================================
 * Prompt Builder & Tool Schemas (10 real tool-calling prompts, 5 tools)
 * ============================================================================ */

static void build_bench_tools(AsiToolSchema tools[5]) {
    memset(tools, 0, 5 * sizeof(AsiToolSchema));

    tools[0].name = "get_weather";
    tools[0].n_args = 2;
    tools[0].args[0] = (AsiToolArgSchema){ .name = "city", .type = ASI_ARG_STRING, .max_len = 24 };
    tools[0].args[1] = (AsiToolArgSchema){
        .name = "units", .type = ASI_ARG_ENUM,
        .enum_values = {"celsius", "fahrenheit"}, .n_enum_values = 2
    };

    tools[1].name = "search_notes";
    tools[1].n_args = 3;
    tools[1].args[0] = (AsiToolArgSchema){ .name = "query", .type = ASI_ARG_STRING, .max_len = 24 };
    tools[1].args[1] = (AsiToolArgSchema){ .name = "limit", .type = ASI_ARG_INT, .max_digits = 4 };
    tools[1].args[2] = (AsiToolArgSchema){ .name = "case_sensitive", .type = ASI_ARG_BOOL };

    tools[2].name = "read_file";
    tools[2].n_args = 2;
    tools[2].args[0] = (AsiToolArgSchema){ .name = "path", .type = ASI_ARG_STRING, .max_len = 32 };
    tools[2].args[1] = (AsiToolArgSchema){ .name = "line", .type = ASI_ARG_INT, .max_digits = 5 };

    tools[3].name = "calculate";
    tools[3].n_args = 2;
    tools[3].args[0] = (AsiToolArgSchema){ .name = "expr", .type = ASI_ARG_STRING, .max_len = 24 };
    tools[3].args[1] = (AsiToolArgSchema){ .name = "precision", .type = ASI_ARG_FLOAT, .max_digits = 4 };

    tools[4].name = "set_alarm";
    tools[4].n_args = 3;
    tools[4].args[0] = (AsiToolArgSchema){ .name = "label", .type = ASI_ARG_STRING, .max_len = 20 };
    tools[4].args[1] = (AsiToolArgSchema){ .name = "minutes", .type = ASI_ARG_INT, .max_digits = 4 };
    tools[4].args[2] = (AsiToolArgSchema){ .name = "repeat", .type = ASI_ARG_BOOL };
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

static int build_chat_prompt_tokens(const AsiGrammarVocab *vocab,
                                    const char *sys_prompt,
                                    const char *user_prompt,
                                    int32_t *out_ids,
                                    uint32_t max_ids) {
    uint32_t n = 0u;
    if (vocab->im_start_id < 0 || vocab->im_end_id < 0) return -1;

    /* <|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n */
    out_ids[n++] = vocab->im_start_id;
    char seg1[1024];
    int l1 = snprintf(seg1, sizeof(seg1), "system\n%s", sys_prompt);
    int c1 = asi_grammar_vocab_greedy_encode(vocab, seg1, (size_t)l1, out_ids + n, max_ids - n);
    if (c1 < 0) return -1;
    n += (uint32_t)c1;

    out_ids[n++] = vocab->im_end_id;
    int c_nl = asi_grammar_vocab_greedy_encode(vocab, "\n", 1, out_ids + n, max_ids - n);
    if (c_nl < 0) return -1;
    n += (uint32_t)c_nl;

    out_ids[n++] = vocab->im_start_id;
    char seg2[512];
    int l2 = snprintf(seg2, sizeof(seg2), "user\n%s", user_prompt);
    int c2 = asi_grammar_vocab_greedy_encode(vocab, seg2, (size_t)l2, out_ids + n, max_ids - n);
    if (c2 < 0) return -1;
    n += (uint32_t)c2;

    out_ids[n++] = vocab->im_end_id;
    c_nl = asi_grammar_vocab_greedy_encode(vocab, "\n", 1, out_ids + n, max_ids - n);
    if (c_nl < 0) return -1;
    n += (uint32_t)c_nl;

    out_ids[n++] = vocab->im_start_id;
    const char *seg3 = "assistant\n<think>\n</think>\n";
    int c3 = asi_grammar_vocab_greedy_encode(vocab, seg3, strlen(seg3), out_ids + n, max_ids - n);
    if (c3 < 0) return -1;
    n += (uint32_t)c3;

    return (int)n;
}

static void decode_tokens(const AsiGrammarVocab *vocab, const int32_t *ids, uint32_t n,
                          char *out_buf, size_t out_cap) {
    size_t pos = 0u;
    for (uint32_t i = 0; i < n; ++i) {
        int32_t tid = ids[i];
        if (tid < 0 || (uint32_t)tid >= vocab->vocab_size) continue;
        const char *s = vocab->tokens[tid];
        uint32_t l = vocab->token_lens[tid];
        if (!s || l == 0u) continue;
        if (pos + l + 1u >= out_cap) break;
        memcpy(out_buf + pos, s, l);
        pos += l;
    }
    out_buf[pos] = '\0';
}

typedef struct {
    int prompt_idx;
    /* Unconstrained Sieve */
    int unc_valid;
    uint32_t unc_tokens;
    uint64_t unc_lm_calls;
    double unc_lm_ms;
    double unc_total_ms;
    char unc_text[512];
    /* Exp E05 Grammar-Aware Sparse + Fast-Forward */
    int e05_valid;
    uint32_t e05_tokens;
    uint64_t e05_ff_tokens;
    uint64_t e05_lm_calls;
    uint64_t e05_sparse_calls;
    uint64_t e05_sieve_calls;
    uint64_t e05_sparse_rows;
    double e05_lm_ms;
    double e05_sparse_ms;
    double e05_sieve_ms;
    double e05_total_ms;
    char e05_text[512];
} PromptResult;

static void json_escape(const char *src, char *dst, size_t cap) {
    size_t o = 0u;
    for (const char *p = src; *p && o + 6u < cap; ++p) {
        if (*p == '"') { dst[o++] = '\\'; dst[o++] = '"'; }
        else if (*p == '\\') { dst[o++] = '\\'; dst[o++] = '\\'; }
        else if (*p == '\n') { dst[o++] = '\\'; dst[o++] = 'n'; }
        else if (*p == '\r') { dst[o++] = '\\'; dst[o++] = 'r'; }
        else if (*p == '\t') { dst[o++] = '\\'; dst[o++] = 't'; }
        else if ((unsigned char)*p >= 0x20u) { dst[o++] = *p; }
    }
    dst[o] = '\0';
}

int main(int argc, char **argv) {
    const char *asi_path = (argc > 1) ? argv[1] : "/tmp/qwen35_0.8b.asi";
    const char *out_json = (argc > 2) ? argv[2] : "build/bench_qwen35_toolcall.json";
    const char *out_csv  = (argc > 3) ? argv[3] : "build/bench_qwen35_toolcall.csv";

    /* Ensure Sieve 1bit1024 K=2048 + prefill hook enabled, disable spec so every lm_head is exact */
    setenv("LILA_ASI_LMHEAD_MODE", "1bit1024", 1);
    setenv("LILA_ASI_LMHEAD_K", "2048", 1);
    setenv("LILA_ASI_LMHEAD_PREFILL", "1", 1);
    setenv("LILA_ASI_SPECULATIVE", "0", 1);

    char err[256] = {0};
    LilaAsiModel *model = lila_asi_open(asi_path, err, sizeof(err));
    if (!model) {
        fprintf(stderr, "ERROR: lila_asi_open(%s): %s\n", asi_path, err);
        return 1;
    }

    AsiV2ModelConfig mcfg;
    lila_asi_model_info(model, &mcfg);
    printf("Model: %s (vocab=%u, hidden=%u, layers=%u)\n",
           asi_path, mcfg.vocab_size, mcfg.hidden_size, mcfg.n_layers);

    const void *tok_sec = NULL;
    size_t tok_sec_sz = 0;
    if (lila_asi_get_section(model, ASI_SEC_TOKENIZER, &tok_sec, &tok_sec_sz) != 0) {
        fprintf(stderr, "ERROR: missing ASI_SEC_TOKENIZER\n");
        lila_asi_close(model);
        return 1;
    }

    double t_tok0 = now_ms();
    AsiGrammarVocab vocab;
    if (asi_grammar_vocab_from_asi_json(&vocab, tok_sec, tok_sec_sz) != 0) {
        fprintf(stderr, "ERROR: failed to parse ASI_SEC_TOKENIZER\n");
        lila_asi_close(model);
        return 1;
    }
    printf("Loaded ASI tokenizer in %.1f ms (vocab=%u, <tool_call>=%d, </tool_call>=%d)\n",
           now_ms() - t_tok0, vocab.vocab_size, vocab.tool_call_open_id, vocab.tool_call_close_id);

    AsiToolSchema tools[5];
    build_bench_tools(tools);
    AsiGrammarConfig gcfg = { .wrap_xml = 1, .default_max_str = 24, .default_max_digits = 5, .sparse_limit = 2048 };

    double t_g0 = now_ms();
    AsiGrammarEngine *grammar = asi_grammar_create(&vocab, tools, 5, &gcfg);
    if (!grammar) {
        fprintf(stderr, "ERROR: asi_grammar_create failed\n");
        asi_grammar_vocab_free(&vocab);
        lila_asi_close(model);
        return 1;
    }
    printf("Compiled 5-tool C11 DFA in %.2f ms (%u states, sparse_limit=%u)\n",
           now_ms() - t_g0, asi_grammar_num_states(grammar), asi_grammar_sparse_limit(grammar));

    LilaAsiSession *session = lila_asi_session_create(model, 512, 2, err, sizeof(err));
    if (!session) {
        fprintf(stderr, "ERROR: lila_asi_session_create: %s\n", err);
        asi_grammar_free(grammar);
        asi_grammar_vocab_free(&vocab);
        lila_asi_close(model);
        return 1;
    }

    float *logits = (float *)malloc((size_t)mcfg.vocab_size * sizeof(float));
    float *full_tmp = (float *)malloc((size_t)mcfg.vocab_size * sizeof(float));
    if (!logits || !full_tmp) {
        fprintf(stderr, "ERROR: OOM\n");
        return 1;
    }

    memset(&g_hook, 0, sizeof(g_hook));
    g_hook.vocab_size = mcfg.vocab_size;
    g_hook.hidden_size = mcfg.hidden_size;
    g_hook.full_cal_remaining = 5; /* Measure 5 real full exact Q6_K lm_head calls */
    g_hook.full_cal_tmp = full_tmp;

    PromptResult results[10];
    memset(results, 0, sizeof(results));
    const uint32_t max_gen = 64u;

    for (int p = 0; p < 10; ++p) {
        results[p].prompt_idx = p;
        int32_t prompt_ids[512];
        int n_prompt = build_chat_prompt_tokens(&vocab, kSystemPrompt, kPrompts[p], prompt_ids, 512);
        if (n_prompt <= 0) {
            fprintf(stderr, "ERROR: failed to encode prompt %d\n", p);
            return 1;
        }

        /* ---- Run A: Unconstrained ASI v2.4 with Sieve ---- */
        lila_asi_session_reset(session);
        hook_reset_counters(0, NULL);
        if (lila_asi_eval_batch(session, prompt_ids, (uint32_t)n_prompt, 0, logits) != 0) {
            fprintf(stderr, "ERROR: unconstrained prefill failed on prompt %d\n", p);
            return 1;
        }
        /* Reset lm_head counters after prefill so we measure tool-call decode cleanly */
        double prefill_lm_ms = g_hook.lm_head_ms_sum;
        uint64_t prefill_lm_calls = g_hook.lm_head_calls;
        hook_reset_counters(0, NULL);

        uint64_t rng = 42ULL + (uint64_t)p;
        int32_t unc_out[128];
        uint32_t n_unc = 0u;
        uint32_t pos = (uint32_t)n_prompt;

        double t_u0 = now_ms();
        while (n_unc < max_gen) {
            int32_t tok = lila_asi_sample(logits, mcfg.vocab_size, 0.0f, 0, 1.0f, &rng);
            if (tok == vocab.eos_token_id || tok == vocab.im_end_id) break;
            unc_out[n_unc++] = tok;
            if (tok == vocab.tool_call_close_id) {
                /* Feed closing token to match state parity, no logits needed */
                g_hook.skip_lm_head = 1;
                lila_asi_eval_batch(session, &tok, 1u, pos++, logits);
                g_hook.skip_lm_head = 0;
                break;
            }
            if (lila_asi_eval_token(session, tok, pos++, logits) != 0) break;
        }
        double t_u_ms = now_ms() - t_u0;

        decode_tokens(&vocab, unc_out, n_unc, results[p].unc_text, sizeof(results[p].unc_text));
        char verr[128] = {0};
        results[p].unc_valid = asi_grammar_validate_tool_call(results[p].unc_text, tools, 5, 1, verr, sizeof(verr));
        results[p].unc_tokens = n_unc;
        results[p].unc_lm_calls = g_hook.lm_head_calls + prefill_lm_calls;
        results[p].unc_lm_ms = g_hook.lm_head_ms_sum + prefill_lm_ms;
        results[p].unc_total_ms = t_u_ms + prefill_lm_ms;

        /* ---- Run B: Exp E05 Grammar-Aware Sparse lm_head + Forced-Token Fast-Forward ---- */
        lila_asi_session_reset(session);
        asi_grammar_reset(grammar);
        hook_reset_counters(1, grammar);

        /* Prefill skipping lm_head: first tokens (<tool_call>\n{"name": ") are forced! */
        g_hook.skip_lm_head = 1;
        if (lila_asi_eval_batch(session, prompt_ids, (uint32_t)n_prompt, 0, logits) != 0) {
            fprintf(stderr, "ERROR: E05 prefill failed on prompt %d\n", p);
            return 1;
        }
        g_hook.skip_lm_head = 0;

        int32_t e05_out[128];
        uint32_t n_e05 = 0u;
        int32_t pending[64];
        uint32_t n_pending = 0u;
        pos = (uint32_t)n_prompt;
        rng = 42ULL + (uint64_t)p;

        double t_e0 = now_ms();
        while (!asi_grammar_is_complete(grammar) && n_e05 < max_gen) {
            /* Case 1: Collect consecutive forced tokens */
            int32_t forced[64];
            AsiForcedReason reason = ASI_FORCED_NONE;
            int nf = asi_grammar_collect_forced_run(grammar, forced, 64, &reason);
            if (nf > 0) {
                for (int i = 0; i < nf && n_e05 < max_gen; ++i) {
                    e05_out[n_e05++] = forced[i];
                    if (n_pending < 64u) pending[n_pending++] = forced[i];
                }
                if (asi_grammar_is_complete(grammar)) {
                    /* Flush closing forced run skipping lm_head (0 lm_head!) */
                    if (n_pending > 0u) {
                        g_hook.skip_lm_head = 1;
                        lila_asi_eval_batch(session, pending, n_pending, pos, logits);
                        g_hook.skip_lm_head = 0;
                        pos += n_pending;
                        n_pending = 0u;
                    }
                    break;
                }
            }

            /* Choice point (n_legal > 1): flush pending tokens & compute grammar-aware lm_head ONCE */
            if (n_pending == 1u) {
                if (lila_asi_eval_token(session, pending[0], pos++, logits) != 0) break;
                n_pending = 0u;
            } else if (n_pending > 1u) {
                if (lila_asi_eval_batch(session, pending, n_pending, pos, logits) != 0) break;
                pos += n_pending;
                n_pending = 0u;
            } else {
                break;
            }

            int32_t tok = lila_asi_sample(logits, mcfg.vocab_size, 0.0f, 0, 1.0f, &rng);
            if (asi_grammar_accept_token(grammar, tok) != 0) {
                fprintf(stderr, "ERROR: grammar rejected sampled token %d on prompt %d\n", tok, p);
                break;
            }
            e05_out[n_e05++] = tok;
            pending[n_pending++] = tok;
        }
        double t_e_ms = now_ms() - t_e0;

        decode_tokens(&vocab, e05_out, n_e05, results[p].e05_text, sizeof(results[p].e05_text));
        AsiGrammarTelemetry tel;
        asi_grammar_get_telemetry(grammar, &tel);
        results[p].e05_valid = asi_grammar_validate_tool_call(results[p].e05_text, tools, 5, 1, verr, sizeof(verr));
        results[p].e05_tokens = n_e05;
        results[p].e05_ff_tokens = tel.fast_forwarded_tokens;
        results[p].e05_lm_calls = g_hook.lm_head_calls;
        results[p].e05_sparse_calls = g_hook.sparse_calls;
        results[p].e05_sieve_calls = g_hook.sieve_calls;
        results[p].e05_sparse_rows = g_hook.sparse_rows_sum;
        results[p].e05_lm_ms = g_hook.lm_head_ms_sum;
        results[p].e05_sparse_ms = g_hook.sparse_ms_sum;
        results[p].e05_sieve_ms = g_hook.sieve_ms_sum;
        results[p].e05_total_ms = t_e_ms;

        printf("[Prompt %2d] Unc: valid=%d toks=%2u lm=%.1fms tot=%.1fms | "
               "E05: valid=%d toks=%2u ff=%2llu (%.0f%%) lm=%.1fms (sp=%llu sv=%llu) tot=%.1fms (%.2fx)\n",
               p + 1,
               results[p].unc_valid, results[p].unc_tokens, results[p].unc_lm_ms, results[p].unc_total_ms,
               results[p].e05_valid, results[p].e05_tokens,
               (unsigned long long)results[p].e05_ff_tokens,
               results[p].e05_tokens ? 100.0 * (double)results[p].e05_ff_tokens / (double)results[p].e05_tokens : 0.0,
               results[p].e05_lm_ms,
               (unsigned long long)results[p].e05_sparse_calls,
               (unsigned long long)results[p].e05_sieve_calls,
               results[p].e05_total_ms,
               results[p].e05_total_ms > 0.0 ? results[p].unc_total_ms / results[p].e05_total_ms : 0.0);
        printf("   E05 out: %s\n", results[p].e05_text);
    }

    /* Aggregate metrics */
    int unc_valid_sum = 0, e05_valid_sum = 0;
    uint64_t unc_tok_sum = 0, unc_lm_calls_sum = 0;
    double unc_lm_ms_sum = 0.0, unc_tot_ms_sum = 0.0;

    uint64_t e05_tok_sum = 0, e05_ff_sum = 0, e05_lm_calls_sum = 0;
    uint64_t e05_sp_calls_sum = 0, e05_sv_calls_sum = 0, e05_sp_rows_sum = 0;
    double e05_lm_ms_sum = 0.0, e05_sp_ms_sum = 0.0, e05_sv_ms_sum = 0.0, e05_tot_ms_sum = 0.0;

    for (int p = 0; p < 10; ++p) {
        unc_valid_sum += results[p].unc_valid;
        unc_tok_sum += results[p].unc_tokens;
        unc_lm_calls_sum += results[p].unc_lm_calls;
        unc_lm_ms_sum += results[p].unc_lm_ms;
        unc_tot_ms_sum += results[p].unc_total_ms;

        e05_valid_sum += results[p].e05_valid;
        e05_tok_sum += results[p].e05_tokens;
        e05_ff_sum += results[p].e05_ff_tokens;
        e05_lm_calls_sum += results[p].e05_lm_calls;
        e05_sp_calls_sum += results[p].e05_sparse_calls;
        e05_sv_calls_sum += results[p].e05_sieve_calls;
        e05_sp_rows_sum += results[p].e05_sparse_rows;
        e05_lm_ms_sum += results[p].e05_lm_ms;
        e05_sp_ms_sum += results[p].e05_sparse_ms;
        e05_sv_ms_sum += results[p].e05_sieve_ms;
        e05_tot_ms_sum += results[p].e05_total_ms;
    }

    double full_q6k_ms = g_hook.full_cal_calls ? (g_hook.full_cal_ms_sum / (double)g_hook.full_cal_calls) : 0.0;
    double sieve_avg_ms = unc_lm_calls_sum ? (unc_lm_ms_sum / (double)unc_lm_calls_sum) : 0.0;
    double e05_sparse_avg_ms = e05_sp_calls_sum ? (e05_sp_ms_sum / (double)e05_sp_calls_sum) : 0.0;
    double e05_lm_per_tok_ms = e05_tok_sum ? (e05_lm_ms_sum / (double)e05_tok_sum) : 0.0;
    double unc_lm_per_tok_ms = unc_tok_sum ? (unc_lm_ms_sum / (double)unc_tok_sum) : 0.0;
    double ff_pct = e05_tok_sum ? (100.0 * (double)e05_ff_sum / (double)e05_tok_sum) : 0.0;
    double avg_sp_rows = e05_sp_calls_sum ? ((double)e05_sp_rows_sum / (double)e05_sp_calls_sum) : 0.0;
    double total_speedup = e05_tot_ms_sum > 0.0 ? (unc_tot_ms_sum / e05_tot_ms_sum) : 0.0;
    double e05_per_tok_ms = e05_tok_sum ? (e05_tot_ms_sum / (double)e05_tok_sum) : 0.0;
    double unc_per_tok_ms = unc_tok_sum ? (unc_tot_ms_sum / (double)unc_tok_sum) : 0.0;

    printf("\n================ EXP E05 REAL QWEN3.5-0.8B SUMMARY ================\n");
    printf("Full Exact Q6_K lm_head (measured):        %.2f ms / call\n", full_q6k_ms);
    printf("Unconstrained ASI v2.4 Sieve (1bit1024):   %d/10 (%.0f%%) valid | %.2f ms/call | %.2f ms/tok lm_head | %.1f ms total (%.1f ms/tok)\n",
           unc_valid_sum, unc_valid_sum * 10.0, sieve_avg_ms, unc_lm_per_tok_ms, unc_tot_ms_sum, unc_per_tok_ms);
    printf("Exp E05 Grammar-Aware Sparse + FF:         %d/10 (%.0f%%) valid | %.1f%% fast-forwarded (%llu/%llu toks)\n",
           e05_valid_sum, e05_valid_sum * 10.0, ff_pct,
           (unsigned long long)e05_ff_sum, (unsigned long long)e05_tok_sum);
    printf("  Case 2 Sparse Q6_K lm_head:              %.3f ms / call (avg %.1f legal rows across %llu calls)\n",
           e05_sparse_avg_ms, avg_sp_rows, (unsigned long long)e05_sp_calls_sum);
    printf("  Case 3 Sieve + Mask lm_head:             %.2f ms / call (%llu calls)\n",
           e05_sv_calls_sum ? (e05_sv_ms_sum / (double)e05_sv_calls_sum) : 0.0,
           (unsigned long long)e05_sv_calls_sum);
    printf("  Amortized lm_head inside <tool_call>:    %.3f ms / token (vs %.2f ms Sieve, %.2f ms Full Q6_K)\n",
           e05_lm_per_tok_ms, unc_lm_per_tok_ms, full_q6k_ms);
    printf("  Total tool-call latency (10 prompts):    %.1f ms vs %.1f ms -> %.2fx speedup (%.1f vs %.1f ms/tok)\n",
           e05_tot_ms_sum, unc_tot_ms_sum, total_speedup, e05_per_tok_ms, unc_per_tok_ms);
    printf("===================================================================\n");

    /* Write CSV */
    FILE *fcsv = fopen(out_csv, "w");
    if (fcsv) {
        fprintf(fcsv, "prompt_idx,unc_valid,unc_tokens,unc_lm_calls,unc_lm_ms,unc_total_ms,"
                      "e05_valid,e05_tokens,e05_ff_tokens,e05_ff_pct,e05_lm_calls,"
                      "e05_sparse_calls,e05_sieve_calls,e05_sparse_rows,e05_lm_ms,e05_sparse_ms,e05_total_ms,speedup\n");
        for (int p = 0; p < 10; ++p) {
            PromptResult *r = &results[p];
            double ffp = r->e05_tokens ? (100.0 * (double)r->e05_ff_tokens / (double)r->e05_tokens) : 0.0;
            double sp = r->e05_total_ms > 0.0 ? (r->unc_total_ms / r->e05_total_ms) : 0.0;
            fprintf(fcsv, "%d,%d,%u,%llu,%.3f,%.3f,%d,%u,%llu,%.2f,%llu,%llu,%llu,%llu,%.3f,%.3f,%.3f,%.3f\n",
                    r->prompt_idx + 1, r->unc_valid, r->unc_tokens, (unsigned long long)r->unc_lm_calls,
                    r->unc_lm_ms, r->unc_total_ms, r->e05_valid, r->e05_tokens,
                    (unsigned long long)r->e05_ff_tokens, ffp, (unsigned long long)r->e05_lm_calls,
                    (unsigned long long)r->e05_sparse_calls, (unsigned long long)r->e05_sieve_calls,
                    (unsigned long long)r->e05_sparse_rows, r->e05_lm_ms, r->e05_sparse_ms, r->e05_total_ms, sp);
        }
        fclose(fcsv);
    }

    /* Write JSON */
    FILE *fjs = fopen(out_json, "w");
    if (fjs) {
        fprintf(fjs, "{\n");
        fprintf(fjs, "  \"model\": \"%s\",\n", asi_path);
        fprintf(fjs, "  \"vocab_size\": %u,\n", mcfg.vocab_size);
        fprintf(fjs, "  \"hidden_size\": %u,\n", mcfg.hidden_size);
        fprintf(fjs, "  \"dfa_states\": %u,\n", asi_grammar_num_states(grammar));
        fprintf(fjs, "  \"sparse_limit\": %u,\n", asi_grammar_sparse_limit(grammar));
        fprintf(fjs, "  \"summary\": {\n");
        fprintf(fjs, "    \"full_exact_q6k_lm_head_ms\": %.3f,\n", full_q6k_ms);
        fprintf(fjs, "    \"unconstrained_valid_count\": %d,\n", unc_valid_sum);
        fprintf(fjs, "    \"unconstrained_valid_pct\": %.1f,\n", unc_valid_sum * 10.0);
        fprintf(fjs, "    \"unconstrained_total_tokens\": %llu,\n", (unsigned long long)unc_tok_sum);
        fprintf(fjs, "    \"unconstrained_lm_head_ms_per_call\": %.3f,\n", sieve_avg_ms);
        fprintf(fjs, "    \"unconstrained_lm_head_ms_per_token\": %.3f,\n", unc_lm_per_tok_ms);
        fprintf(fjs, "    \"unconstrained_total_ms\": %.3f,\n", unc_tot_ms_sum);
        fprintf(fjs, "    \"e05_valid_count\": %d,\n", e05_valid_sum);
        fprintf(fjs, "    \"e05_valid_pct\": %.1f,\n", e05_valid_sum * 10.0);
        fprintf(fjs, "    \"e05_total_tokens\": %llu,\n", (unsigned long long)e05_tok_sum);
        fprintf(fjs, "    \"e05_fast_forwarded_tokens\": %llu,\n", (unsigned long long)e05_ff_sum);
        fprintf(fjs, "    \"e05_fast_forward_pct\": %.2f,\n", ff_pct);
        fprintf(fjs, "    \"e05_sparse_calls\": %llu,\n", (unsigned long long)e05_sp_calls_sum);
        fprintf(fjs, "    \"e05_sieve_calls\": %llu,\n", (unsigned long long)e05_sv_calls_sum);
        fprintf(fjs, "    \"e05_sparse_avg_legal_rows\": %.2f,\n", avg_sp_rows);
        fprintf(fjs, "    \"e05_sparse_lm_head_ms_per_call\": %.4f,\n", e05_sparse_avg_ms);
        fprintf(fjs, "    \"e05_amortized_lm_head_ms_per_token\": %.4f,\n", e05_lm_per_tok_ms);
        fprintf(fjs, "    \"e05_total_ms\": %.3f,\n", e05_tot_ms_sum);
        fprintf(fjs, "    \"total_latency_speedup\": %.3f,\n", total_speedup);
        fprintf(fjs, "    \"e05_ms_per_token\": %.3f,\n", e05_per_tok_ms);
        fprintf(fjs, "    \"unconstrained_ms_per_token\": %.3f\n", unc_per_tok_ms);
        fprintf(fjs, "  },\n");
        fprintf(fjs, "  \"prompts\": [\n");
        for (int p = 0; p < 10; ++p) {
            PromptResult *r = &results[p];
            char esc_u[1024], esc_e[1024];
            json_escape(r->unc_text, esc_u, sizeof(esc_u));
            json_escape(r->e05_text, esc_e, sizeof(esc_e));
            fprintf(fjs, "    {\"idx\": %d, \"unc_valid\": %d, \"unc_tokens\": %u, \"unc_total_ms\": %.3f, "
                         "\"e05_valid\": %d, \"e05_tokens\": %u, \"e05_ff_tokens\": %llu, "
                         "\"e05_sparse_calls\": %llu, \"e05_sieve_calls\": %llu, "
                         "\"e05_lm_ms\": %.3f, \"e05_total_ms\": %.3f, "
                         "\"unc_text\": \"%s\", \"e05_text\": \"%s\"}%s\n",
                    p + 1, r->unc_valid, r->unc_tokens, r->unc_total_ms,
                    r->e05_valid, r->e05_tokens, (unsigned long long)r->e05_ff_tokens,
                    (unsigned long long)r->e05_sparse_calls, (unsigned long long)r->e05_sieve_calls,
                    r->e05_lm_ms, r->e05_total_ms, esc_u, esc_e, (p < 9) ? "," : "");
        }
        fprintf(fjs, "  ]\n}\n");
        fclose(fjs);
    }

    free(logits);
    free(full_tmp);
    lila_asi_session_free(session);
    asi_grammar_free(grammar);
    asi_grammar_vocab_free(&vocab);
    lila_asi_close(model);
    return 0;
}
