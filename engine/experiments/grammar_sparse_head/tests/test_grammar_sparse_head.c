#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "asi_grammar_sparse.h"
#include "q4k.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;

static uint64_t rng_next(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return x * 2685821657736338717ULL;
}

static float rng_float(float lo, float hi) {
    double u = (double)(rng_next() >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + (hi - lo) * u);
}

/* Fill a Q6_K matrix [V, H] with valid finite Q6_K blocks (finite fp16 d scale). */
static uint8_t *make_random_q6k(uint32_t V, uint32_t H) {
    int bpr = ((int)H + QK_K - 1) / QK_K;
    size_t rb = (size_t)bpr * Q6_K_BLOCK_SIZE;
    uint8_t *w = (uint8_t *)calloc(V, rb);
    assert(w != NULL);
    for (uint32_t r = 0; r < V; ++r) {
        for (int b = 0; b < bpr; ++b) {
            uint8_t *blk = w + (size_t)r * rb + (size_t)b * Q6_K_BLOCK_SIZE;
            /* ql[128], qh[64], scales[16], d[2] */
            for (int i = 0; i < 128 + 64; ++i) {
                blk[i] = (uint8_t)(rng_next() & 0xFFu);
            }
            for (int i = 0; i < 16; ++i) {
                int8_t sc = (int8_t)((int)(rng_next() % 31u) - 15);
                blk[192 + i] = (uint8_t)sc;
            }
            /* Finite positive fp16 scale around 0.005..0.05 (exp 7..10 -> 0x1C00..0x2800) */
            uint16_t d16 = (uint16_t)(0x1C00u + (rng_next() & 0x07FFu));
            blk[208] = (uint8_t)(d16 & 0xFFu);
            blk[209] = (uint8_t)((d16 >> 8) & 0xFFu);
        }
    }
    return w;
}

static void build_test_vocab(AsiGrammarVocab *out_vocab, uint32_t target_size) {
    static const char *kSubwords[] = {
        "<tool_call>", "</tool_call>", "<tool_call>\n", "\n</tool_call>",
        "{\"", "{\"name\": \"", "name", "\": \"", "\", \"",
        "\", \"arguments\": {", "arguments", "\": {", "\": ",
        "}}", "}}\n", "}}\n</tool_call>",
        "true", "false",
        "city", "units", "celsius", "fahrenheit", "kelvin",
        "query", "limit", "case_sensitive", "path", "line",
        "expr", "precision", "celsius",
        "get_weather", "search_notes", "read_file", "calculate", "set_alarm",
        "Tokyo", "Paris", "Berlin", "London", "notes", "budget", "plan", ".md",
        "10", "20", "42", "100", "-5", "3.14", "0.5",
        /* Adversarial / illegal tokens that must be masked out */
        "}}}", "unregistered_evil_tool", "DROP TABLE users;",
        "NaN", "undefined", "{\"broken\": [}", "\t\t", "\\n\\t",
    };
    uint32_t n_sub = (uint32_t)(sizeof(kSubwords) / sizeof(kSubwords[0]));

    char **toks = (char **)calloc(target_size, sizeof(char *));
    uint32_t *lens = (uint32_t *)calloc(target_size, sizeof(uint32_t));
    assert(toks && lens);

    uint32_t idx = 0u;
    for (uint32_t i = 0; i < n_sub && idx < target_size; ++i) {
        toks[idx] = strdup(kSubwords[i]);
        lens[idx] = (uint32_t)strlen(kSubwords[i]);
        ++idx;
    }
    /* All printable ASCII + newline as single-char fallbacks */
    char single[2] = {0, 0};
    for (int ch = 32; ch <= 126 && idx < target_size; ++ch) {
        single[0] = (char)ch;
        toks[idx] = strdup(single);
        lens[idx] = 1u;
        ++idx;
    }
    if (idx < target_size) {
        toks[idx] = strdup("\n");
        lens[idx] = 1u;
        ++idx;
    }
    /* Fill remaining vocab slots with synthetic tokens (including adversarial & multi-char) */
    char buf[32];
    while (idx < target_size) {
        if (idx % 7u == 0u) {
            snprintf(buf, sizeof(buf), "tok_%u", idx);
        } else if (idx % 7u == 1u) {
            snprintf(buf, sizeof(buf), "bad}}_%u", idx);
        } else if (idx % 7u == 2u) {
            snprintf(buf, sizeof(buf), "\"evil_%u\"", idx);
        } else if (idx % 7u == 3u) {
            snprintf(buf, sizeof(buf), "%u", idx % 997u);
        } else {
            snprintf(buf, sizeof(buf), "w%u", idx);
        }
        toks[idx] = strdup(buf);
        lens[idx] = (uint32_t)strlen(buf);
        ++idx;
    }

    int rc = asi_grammar_vocab_from_arrays(out_vocab, target_size,
                                           (const char *const *)toks, lens);
    assert(rc == 0);
    for (uint32_t i = 0; i < target_size; ++i) free(toks[i]);
    free(toks);
    free(lens);
}

static void build_test_tools(AsiToolSchema tools[5]) {
    memset(tools, 0, 5 * sizeof(AsiToolSchema));

    /* 1. get_weather(city: string, units: enum[celsius, fahrenheit, kelvin]) */
    tools[0].name = "get_weather";
    tools[0].n_args = 2;
    tools[0].args[0] = (AsiToolArgSchema){ .name = "city", .type = ASI_ARG_STRING, .max_len = 16 };
    tools[0].args[1] = (AsiToolArgSchema){
        .name = "units", .type = ASI_ARG_ENUM,
        .enum_values = {"celsius", "fahrenheit", "kelvin"}, .n_enum_values = 3
    };

    /* 2. search_notes(query: string, limit: int, case_sensitive: bool) */
    tools[1].name = "search_notes";
    tools[1].n_args = 3;
    tools[1].args[0] = (AsiToolArgSchema){ .name = "query", .type = ASI_ARG_STRING, .max_len = 16 };
    tools[1].args[1] = (AsiToolArgSchema){ .name = "limit", .type = ASI_ARG_INT, .max_digits = 4 };
    tools[1].args[2] = (AsiToolArgSchema){ .name = "case_sensitive", .type = ASI_ARG_BOOL };

    /* 3. read_file(path: string, line: int) */
    tools[2].name = "read_file";
    tools[2].n_args = 2;
    tools[2].args[0] = (AsiToolArgSchema){ .name = "path", .type = ASI_ARG_STRING, .max_len = 20 };
    tools[2].args[1] = (AsiToolArgSchema){ .name = "line", .type = ASI_ARG_INT, .max_digits = 5 };

    /* 4. calculate(expr: string, precision: float) */
    tools[3].name = "calculate";
    tools[3].n_args = 2;
    tools[3].args[0] = (AsiToolArgSchema){ .name = "expr", .type = ASI_ARG_STRING, .max_len = 16 };
    tools[3].args[1] = (AsiToolArgSchema){ .name = "precision", .type = ASI_ARG_FLOAT, .max_digits = 4 };

    /* 5. set_alarm(label: string, minutes: int, repeat: bool) */
    tools[4].name = "set_alarm";
    tools[4].n_args = 3;
    tools[4].args[0] = (AsiToolArgSchema){ .name = "label", .type = ASI_ARG_STRING, .max_len = 12 };
    tools[4].args[1] = (AsiToolArgSchema){ .name = "minutes", .type = ASI_ARG_INT, .max_digits = 3 };
    tools[4].args[2] = (AsiToolArgSchema){ .name = "repeat", .type = ASI_ARG_BOOL };
}

typedef struct {
    int called;
    int zero_overlap_mode;
    uint32_t vocab_size;
} MockSieveCtx;

static int mock_sieve_cb(void *sieve_ctx,
                         const uint8_t *q6k_weights,
                         const float *x_norm,
                         float *out_logits,
                         int fp32_ref) {
    (void)q6k_weights;
    (void)x_norm;
    (void)fp32_ref;
    MockSieveCtx *m = (MockSieveCtx *)sieve_ctx;
    m->called++;
    for (uint32_t i = 0; i < m->vocab_size; ++i) {
        out_logits[i] = m->zero_overlap_mode ? ASI_GRAMMAR_NEG_INF_FILL : (float)(i % 17u) * 0.1f;
    }
    return 0;
}

static void test_exact_math_parity(void) {
    printf("[TEST 1] Exact Mathematical Parity (Sparse Q6_K vs Full Q6_K)...\n");
    const uint32_t V = 4096u;
    const uint32_t H = 1024u;

    AsiGrammarVocab vocab;
    build_test_vocab(&vocab, V);
    AsiToolSchema tools[5];
    build_test_tools(tools);

    AsiGrammarConfig cfg = { .wrap_xml = 1, .default_max_str = 16, .default_max_digits = 5, .sparse_limit = 2048 };
    AsiGrammarEngine *g = asi_grammar_create(&vocab, tools, 5, &cfg);
    assert(g != NULL);

    uint8_t *w = make_random_q6k(V, H);
    float *x_norm = (float *)malloc(H * sizeof(float));
    float *full_logits = (float *)malloc(V * sizeof(float));
    float *sparse_logits = (float *)malloc(V * sizeof(float));
    assert(x_norm && full_logits && sparse_logits);

    for (uint32_t i = 0; i < H; ++i) x_norm[i] = rng_float(-1.5f, 1.5f);

    /* Fast-forward initial forced prefix '<tool_call>\n{"name": "' */
    int32_t forced[64];
    AsiForcedReason reason = ASI_FORCED_NONE;
    int nf = asi_grammar_collect_forced_run(g, forced, 64, &reason);
    assert(nf > 0);
    assert(reason == ASI_FORCED_PREFIX);

    const int32_t *legal_ids = NULL;
    uint32_t n_legal = 0u;
    assert(asi_grammar_get_legal_ids(g, &legal_ids, &n_legal) == 0);
    assert(n_legal > 1u && n_legal <= 2048u);
    /* Verify ascending order */
    for (uint32_t i = 1; i < n_legal; ++i) {
        assert(legal_ids[i] > legal_ids[i - 1]);
    }

    /* Check BOTH fp32_ref = 0 (SIMD Q8_K) and fp32_ref = 1 (FP32 ref) */
    for (int fp32_ref = 0; fp32_ref <= 1; ++fp32_ref) {
        assert(asi_grammar_full_lm_head_q6k(w, V, H, x_norm, full_logits, fp32_ref, NULL, NULL) == 0);

        MockSieveCtx mock_sieve = { .called = 0, .zero_overlap_mode = 0, .vocab_size = V };
        AsiGrammarDispatchMode mode = 0;
        assert(asi_grammar_lm_head_forward_q6k(g, w, V, H, x_norm, sparse_logits, fp32_ref,
                                               NULL, NULL, mock_sieve_cb, &mock_sieve, &mode) == 0);
        assert(mode == ASI_DISPATCH_SPARSE_Q6K);
        assert(mock_sieve.called == 0); /* Stage-1 Sieve MUST be skipped in Case 2! */

        uint8_t *is_legal = (uint8_t *)calloc(V, 1);
        assert(is_legal != NULL);
        for (uint32_t i = 0; i < n_legal; ++i) is_legal[legal_ids[i]] = 1u;

        double max_abs_diff = 0.0;
        uint32_t illegal_ok = 0u;
        for (uint32_t i = 0; i < V; ++i) {
            if (is_legal[i]) {
                double d = fabs((double)sparse_logits[i] - (double)full_logits[i]);
                if (d > max_abs_diff) max_abs_diff = d;
            } else {
                assert(sparse_logits[i] == ASI_GRAMMAR_NEG_INF_FILL);
                illegal_ok++;
            }
        }
        assert(max_abs_diff == 0.0);
        assert(illegal_ok == V - n_legal);
        printf("  fp32_ref=%d: n_legal=%u, max_abs_diff=%.1f, illegal_masked=%u/%u -> PASS\n",
               fp32_ref, n_legal, max_abs_diff, illegal_ok, V - n_legal);
        free(is_legal);
    }

    /* Also test Case 3 (force sparse_limit = 2 so n_legal > sparse_limit) */
    AsiGrammarConfig cfg_case3 = { .wrap_xml = 1, .default_max_str = 16, .default_max_digits = 5, .sparse_limit = 2 };
    AsiGrammarEngine *g3 = asi_grammar_create(&vocab, tools, 5, &cfg_case3);
    assert(g3 != NULL);
    assert(asi_grammar_collect_forced_run(g3, forced, 64, &reason) > 0);
    MockSieveCtx mock_zero = { .called = 0, .zero_overlap_mode = 1, .vocab_size = V };
    AsiGrammarDispatchMode mode3 = 0;
    assert(asi_grammar_lm_head_forward_q6k(g3, w, V, H, x_norm, sparse_logits, 0,
                                           NULL, NULL, mock_sieve_cb, &mock_zero, &mode3) == 0);
    assert(mode3 == ASI_DISPATCH_SIEVE_MASK);
    assert(mock_zero.called == 1);
    /* Verify zero-overlap fallback recovered valid finite legal logits */
    float best_v = ASI_GRAMMAR_NEG_INF_FILL;
    for (uint32_t i = 0; i < V; ++i) {
        if (sparse_logits[i] > best_v) best_v = sparse_logits[i];
    }
    assert(best_v > ASI_GRAMMAR_NEG_INF_FILL * 0.5f);
    printf("  Case 3 Sieve + zero-overlap sparse fallback -> PASS\n");

    asi_grammar_free(g3);
    asi_grammar_free(g);
    free(w);
    free(x_norm);
    free(full_logits);
    free(sparse_logits);
    asi_grammar_vocab_free(&vocab);
}

static void test_adversarial_50_of_50(void) {
    printf("[TEST 2] Adversarial Stress Test (50/50 random/adversarial hidden states)...\n");
    const uint32_t V = 2048u;
    const uint32_t H = 1024u;

    AsiGrammarVocab vocab;
    build_test_vocab(&vocab, V);
    AsiToolSchema tools[5];
    build_test_tools(tools);

    AsiGrammarConfig cfg = { .wrap_xml = 1, .default_max_str = 16, .default_max_digits = 5, .sparse_limit = 2048 };
    AsiGrammarEngine *g = asi_grammar_create(&vocab, tools, 5, &cfg);
    assert(g != NULL);
    printf("  Compiled 5-tool DFA: %u states\n", asi_grammar_num_states(g));

    uint8_t *w = make_random_q6k(V, H);
    float *x_norm = (float *)malloc(H * sizeof(float));
    float *logits = (float *)malloc(V * sizeof(float));
    assert(x_norm && logits);

    int valid_count = 0;
    uint64_t tot_toks = 0, tot_ff = 0, tot_sparse = 0, tot_lm = 0;

    for (int trial = 0; trial < 50; ++trial) {
        asi_grammar_reset(g);
        int32_t emitted[256];
        uint32_t n_emit = 0u;

        while (!asi_grammar_is_complete(g) && n_emit < 250u) {
            /* Case 1: Forced-Token Fast-Forward */
            int32_t forced[64];
            AsiForcedReason reason = ASI_FORCED_NONE;
            int nf = asi_grammar_collect_forced_run(g, forced, 64, &reason);
            assert(nf >= 0);
            if (nf > 0) {
                for (int i = 0; i < nf && n_emit < 250u; ++i) emitted[n_emit++] = forced[i];
                continue;
            }

            /* Random / adversarial hidden state */
            float scale = (trial % 3 == 0) ? 50.0f : ((trial % 3 == 1) ? 0.01f : 2.0f);
            for (uint32_t i = 0; i < H; ++i) x_norm[i] = rng_float(-scale, scale);

            AsiGrammarDispatchMode mode = 0;
            assert(asi_grammar_lm_head_forward_q6k(g, w, V, H, x_norm, logits, 0,
                                                   NULL, NULL, NULL, NULL, &mode) == 0);

            /* Argmax over masked logits */
            int32_t best_id = -1;
            float best_val = ASI_GRAMMAR_NEG_INF_FILL;
            for (uint32_t i = 0; i < V; ++i) {
                if (logits[i] > best_val) {
                    best_val = logits[i];
                    best_id = (int32_t)i;
                }
            }
            assert(best_id >= 0);
            assert(asi_grammar_accept_token(g, best_id) == 0);
            emitted[n_emit++] = best_id;
        }

        assert(asi_grammar_is_complete(g));

        /* Decode emitted token IDs into text */
        char text[2048];
        size_t pos = 0u;
        for (uint32_t i = 0; i < n_emit; ++i) {
            uint32_t l = vocab.token_lens[emitted[i]];
            assert(pos + l + 1u < sizeof(text));
            memcpy(text + pos, vocab.tokens[emitted[i]], l);
            pos += l;
        }
        text[pos] = '\0';

        char err[128] = {0};
        int ok = asi_grammar_validate_tool_call(text, tools, 5, 1, err, sizeof(err));
        if (!ok) {
            fprintf(stderr, "FAIL trial %d: %s\nText: %s\n", trial, err, text);
            assert(ok == 1);
        }
        valid_count++;

        AsiGrammarTelemetry tel;
        asi_grammar_get_telemetry(g, &tel);
        tot_toks += tel.total_tokens;
        tot_ff += tel.fast_forwarded_tokens;
        tot_sparse += tel.sparse_lm_head_calls;
        tot_lm += tel.lm_head_calls;

        if (trial < 3) {
            printf("  Sample #%d (ff=%llu/%llu): %s\n", trial + 1,
                   (unsigned long long)tel.fast_forwarded_tokens,
                   (unsigned long long)tel.total_tokens, text);
        }
    }

    assert(valid_count == 50);
    double ff_pct = 100.0 * (double)tot_ff / (double)tot_toks;
    printf("  Adversarial result: %d/50 (100.0%%) valid schema-compliant <tool_call> JSON\n", valid_count);
    printf("  Fast-forwarded: %llu/%llu tokens (%.1f%%), lm_head calls=%llu (sparse=%llu) -> PASS\n",
           (unsigned long long)tot_ff, (unsigned long long)tot_toks, ff_pct,
           (unsigned long long)tot_lm, (unsigned long long)tot_sparse);

    asi_grammar_free(g);
    free(w);
    free(x_norm);
    free(logits);
    asi_grammar_vocab_free(&vocab);
}

static void test_asi_tokenizer_json_parser(void) {
    printf("[TEST 3] Pure C11 ASI_SEC_TOKENIZER JSON Parser (GPT-2 BPE + special tokens)...\n");
    /* Ġ = \xC4\xA0 (space), Ċ = \xC4\x8A (newline) */
    const char *sample_json =
        "{\"model\":\"gpt2\",\"eos_token_id\":4,\"tokens\":["
        "\"\xC4\xA0hello\",\"\xC4\x8A\",\"<tool_call>\",\"</tool_call>\",\"<|im_end|>\",\"unused\""
        "],\"token_type\":[1,1,4,4,3,5]}";

    AsiGrammarVocab v;
    assert(asi_grammar_vocab_from_asi_json(&v, sample_json, strlen(sample_json)) == 0);
    assert(v.vocab_size == 6u);
    assert(v.eos_token_id == 4);
    assert(v.tool_call_open_id == 2);
    assert(v.tool_call_close_id == 3);
    assert(v.im_end_id == 4);
    assert(v.tokens[0] && strcmp(v.tokens[0], " hello") == 0);
    assert(v.tokens[1] && strcmp(v.tokens[1], "\n") == 0);
    assert(v.tokens[2] && strcmp(v.tokens[2], "<tool_call>") == 0);
    assert(v.tokens[3] && strcmp(v.tokens[3], "</tool_call>") == 0);
    assert(v.tokens[4] == NULL); /* control token disabled inside JSON */
    assert(v.tokens[5] == NULL); /* unused token disabled */
    asi_grammar_vocab_free(&v);
    printf("  GPT-2 BPE decoding + token_type filtering -> PASS\n");
}

int main(void) {
    printf("=== Exp E05: Grammar-Aware Sparse lm_head Unit & Sanitizer Suite ===\n");
    test_asi_tokenizer_json_parser();
    test_exact_math_parity();
    test_adversarial_50_of_50();
    printf("=== ALL TESTS PASSED (0 errors) ===\n");
    return 0;
}
