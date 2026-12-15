#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

#include "lila_asi.h"

typedef int (*EvalBranchesFn)(LilaAsiSession *, const int32_t *, uint32_t, uint32_t, float *);

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static double peak_rss_mib(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return (double)ru.ru_maxrss / 1024.0;
    }
    return 0.0;
}

static const char *PROMPT_PROSE =
    "In distributed systems, consensus protocols allow a set of unreliable nodes to agree on a shared "
    "sequence of state transitions even when individual machines crash or network packets are delayed "
    "and reordered. Explain how leader election, log replication, and safety invariants interact in "
    "practical implementations such as Raft and Multi-Paxos, and describe the trade-offs between "
    "tail latency, disk fsync batching, and read-lease optimizations under heavy write contention. "
    "Provide a clear technical analysis with concrete examples of split-brain prevention.";

static const char *PROMPT_CODE =
    "```c\n"
    "#include <stdint.h>\n"
    "#include <stddef.h>\n"
    "/* Lock-free ring buffer with power-of-two capacity and cache-line padding */\n"
    "typedef struct {\n"
    "    _Alignas(64) uint64_t head;\n"
    "    _Alignas(64) uint64_t tail;\n"
    "    uint32_t mask;\n"
    "    int32_t *buf;\n"
    "} RingBuf;\n"
    "```\n"
    "Write the C11 `ring_push` and `ring_pop` functions using `stdatomic.h` acquire/release memory "
    "ordering, and also show a Python ctypes wrapper that reads batches safely without data races.";

static const char *PROMPT_JSON =
    "Convert the following system telemetry snapshot into a strict JSON object with keys "
    "`host`, `cpu_topology`, `memory`, `benchmarks`, and `gates_passed`:\n"
    "- host: wsl2-x86_64-avx2\n"
    "- physical_cores: 2, logical_cpus: 4, l2_kb: 512, l3_mb: 16\n"
    "- dram_ceiling_gbps: 12.25, peak_rss_mib: 540.7\n"
    "- q6k_decode_tps: 8.02, q4r_dense_decode_tps: 9.76\n"
    "- parity_match: true, ppl_eval_tokens: 2048\n"
    "Respond with valid JSON only:\n{";

static const char *get_domain_prompt(const char *dom) {
    if (strcmp(dom, "prose") == 0) return PROMPT_PROSE;
    if (strcmp(dom, "code") == 0)  return PROMPT_CODE;
    if (strcmp(dom, "json") == 0)  return PROMPT_JSON;
    return PROMPT_PROSE;
}

static int32_t argmax_f32(const float *v, uint32_t n) {
    uint32_t best = 0;
    float bv = v[0];
    for (uint32_t i = 1; i < n; ++i) {
        if (v[i] > bv) {
            bv = v[i];
            best = i;
        }
    }
    return (int32_t)best;
}

static int build_prompt_tokens(LilaAsiTokenizer *tok, const char *domain, uint32_t target_len,
                               int32_t *out_ids, uint32_t max_cap) {
    /* Concatenate prose + code + json until target_len is reached if target_len > 0 */
    const char *sources[3] = {PROMPT_PROSE, PROMPT_CODE, PROMPT_JSON};
    int32_t tmp[512];
    if (target_len == 0) {
        const char *p = get_domain_prompt(domain);
        int32_t n = lila_asi_tok_encode(tok, p, strlen(p), LILA_ASI_TOK_ENCODE_RAW, out_ids, max_cap);
        return n;
    }
    uint32_t pos = 0;
    int sidx = 0;
    while (pos < target_len) {
        const char *p = sources[sidx % 3];
        int32_t n = lila_asi_tok_encode(tok, p, strlen(p), LILA_ASI_TOK_ENCODE_RAW, tmp, 512);
        if (n <= 0) return -1;
        for (int32_t i = 0; i < n && pos < target_len; ++i) {
            out_ids[pos++] = tmp[i];
        }
        sidx++;
    }
    return (int)pos;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <mode: decode|prefill|anchor> <model.asi> [opts...]\n", argv[0]);
        return 1;
    }
    const char *mode = argv[1];
    const char *model_path = argv[2];
    const char *domain = "prose";
    uint32_t n_threads = 2;
    uint32_t n_gen = 64;
    uint32_t n_prompt = 0;
    int print_tokens = 0;

    for (int i = 3; i < argc; ++i) {
        if (strcmp(argv[i], "--domain") == 0 && i + 1 < argc) domain = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) n_threads = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--n-gen") == 0 && i + 1 < argc) n_gen = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--n-prompt") == 0 && i + 1 < argc) n_prompt = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--print-tokens") == 0) print_tokens = 1;
    }

    char err[512] = {0};
    LilaAsiModel *model = lila_asi_open(model_path, err, sizeof(err));
    if (!model) {
        fprintf(stderr, "lila_asi_open failed: %s\n", err);
        return 2;
    }
    AsiV2ModelConfig cfg;
    if (lila_asi_model_info(model, &cfg) != 0) {
        fprintf(stderr, "lila_asi_model_info failed\n");
        lila_asi_close(model);
        return 2;
    }
    LilaAsiTokenizer *tok = lila_asi_tok_create(model);
    if (!tok) {
        fprintf(stderr, "lila_asi_tok_create failed\n");
        lila_asi_close(model);
        return 2;
    }
    LilaAsiSession *sess = lila_asi_session_create(model, 2048, n_threads, err, sizeof(err));
    if (!sess) {
        fprintf(stderr, "lila_asi_session_create failed: %s\n", err);
        lila_asi_tok_free(tok);
        lila_asi_close(model);
        return 2;
    }

    int32_t prompt_ids[1024];
    int p_len = build_prompt_tokens(tok, domain, n_prompt, prompt_ids, 1024);
    if (p_len <= 0) {
        fprintf(stderr, "failed to encode prompt\n");
        return 2;
    }
    float *logits = (float *)malloc((size_t)cfg.vocab_size * sizeof(float));
    if (!logits) return 2;

    if (strcmp(mode, "decode") == 0) {
        double t0 = now_ms();
        if (lila_asi_eval_batch(sess, prompt_ids, (uint32_t)p_len, 0, logits) != 0) {
            fprintf(stderr, "eval_batch failed\n");
            return 3;
        }
        double t1 = now_ms();
        int32_t next_tok = argmax_f32(logits, cfg.vocab_size);
        int32_t *gen_toks = (int32_t *)malloc((size_t)n_gen * sizeof(int32_t));
        uint32_t pos = (uint32_t)p_len;

        double td0 = now_ms();
        for (uint32_t g = 0; g < n_gen; ++g) {
            gen_toks[g] = next_tok;
            if (lila_asi_eval_token(sess, next_tok, pos, logits) != 0) {
                fprintf(stderr, "eval_token failed at %u\n", g);
                return 3;
            }
            pos++;
            next_tok = argmax_f32(logits, cfg.vocab_size);
        }
        double td1 = now_ms();
        double prefill_ms = t1 - t0;
        double decode_ms = td1 - td0;
        double prefill_tps = (double)p_len / (prefill_ms / 1000.0);
        double decode_tps = (double)n_gen / (decode_ms / 1000.0);
        double ms_per_tok = decode_ms / (double)n_gen;
        printf("RESULT mode=decode domain=%s p_len=%d n_gen=%u prefill_ms=%.3f prefill_tps=%.4f decode_ms=%.3f decode_tps=%.4f ms_per_tok=%.4f rss_mib=%.2f\n",
               domain, p_len, n_gen, prefill_ms, prefill_tps, decode_ms, decode_tps, ms_per_tok, peak_rss_mib());
        if (print_tokens) {
            printf("TOKENS");
            for (uint32_t g = 0; g < n_gen; ++g) printf(" %d", gen_toks[g]);
            printf("\n");
        }
        free(gen_toks);
    } else if (strcmp(mode, "prefill") == 0) {
        double t0 = now_ms();
        if (lila_asi_eval_batch(sess, prompt_ids, (uint32_t)p_len, 0, logits) != 0) {
            fprintf(stderr, "eval_batch failed\n");
            return 3;
        }
        double t1 = now_ms();
        double prefill_ms = t1 - t0;
        double prefill_tps = (double)p_len / (prefill_ms / 1000.0);
        printf("RESULT mode=prefill p_len=%d threads=%u prefill_ms=%.3f prefill_tps=%.4f rss_mib=%.2f\n",
               p_len, n_threads, prefill_ms, prefill_tps, peak_rss_mib());
    } else if (strcmp(mode, "anchor") == 0) {
        if (p_len < 32) {
            p_len = build_prompt_tokens(tok, domain, 32, prompt_ids, 1024);
        }
        if (lila_asi_eval_batch(sess, prompt_ids, (uint32_t)p_len, 0, logits) != 0) {
            fprintf(stderr, "eval_batch failed\n");
            return 3;
        }
        /* Pick 4 candidate branch tokens */
        int32_t branch_toks[4];
        branch_toks[0] = argmax_f32(logits, cfg.vocab_size);
        branch_toks[1] = (branch_toks[0] + 1) % (int32_t)cfg.vocab_size;
        branch_toks[2] = (branch_toks[0] + 2) % (int32_t)cfg.vocab_size;
        branch_toks[3] = (branch_toks[0] + 3) % (int32_t)cfg.vocab_size;

        if (lila_asi_session_save_prefix(sess, (uint32_t)p_len) != 0) {
            fprintf(stderr, "save_prefix failed\n");
            return 3;
        }
        float *seq_logits = (float *)malloc((size_t)4u * cfg.vocab_size * sizeof(float));
        float *par_logits = (float *)malloc((size_t)4u * cfg.vocab_size * sizeof(float));
        if (!seq_logits || !par_logits) return 2;

        /* 4 sequential B=1 Anchor passes */
        double ts0 = now_ms();
        for (int b = 0; b < 4; ++b) {
            uint32_t restored = 0;
            if (lila_asi_session_restore_prefix(sess, &restored) != 0) {
                fprintf(stderr, "restore_prefix failed\n");
                return 3;
            }
            if (lila_asi_eval_token(sess, branch_toks[b], (uint32_t)p_len, seq_logits + (size_t)b * cfg.vocab_size) != 0) {
                fprintf(stderr, "seq eval_token failed\n");
                return 3;
            }
        }
        double ts1 = now_ms();

        /* Restore prefix before parallel branch call */
        uint32_t restored = 0;
        if (lila_asi_session_restore_prefix(sess, &restored) != 0) return 3;

        EvalBranchesFn eval_branches = (EvalBranchesFn)dlsym(RTLD_DEFAULT, "lila_asi_eval_branches");
        double tp0 = 0.0, tp1 = 0.0;
        int top1_match = 0;
        double max_diff = 0.0;
        if (eval_branches) {
            tp0 = now_ms();
            if (eval_branches(sess, branch_toks, 4u, (uint32_t)p_len, par_logits) != 0) {
                fprintf(stderr, "lila_asi_eval_branches failed\n");
                return 3;
            }
            tp1 = now_ms();
            for (int b = 0; b < 4; ++b) {
                int32_t a0 = argmax_f32(seq_logits + (size_t)b * cfg.vocab_size, cfg.vocab_size);
                int32_t a1 = argmax_f32(par_logits + (size_t)b * cfg.vocab_size, cfg.vocab_size);
                if (a0 == a1) top1_match++;
                for (uint32_t v = 0; v < cfg.vocab_size; ++v) {
                    double d = fabs((double)seq_logits[(size_t)b * cfg.vocab_size + v] -
                                    (double)par_logits[(size_t)b * cfg.vocab_size + v]);
                    if (d > max_diff) max_diff = d;
                }
            }
        }
        double seq_ms = ts1 - ts0;
        double par_ms = eval_branches ? (tp1 - tp0) : 0.0;
        printf("RESULT mode=anchor p_len=%d seq_4x1_ms=%.3f par_b4_ms=%.3f speedup=%.4f top1_match=%d/4 max_diff=%.6f rss_mib=%.2f\n",
               p_len, seq_ms, par_ms, (par_ms > 0.0) ? (seq_ms / par_ms) : 0.0, top1_match, max_diff, peak_rss_mib());
        free(seq_logits);
        free(par_logits);
    }

    free(logits);
    lila_asi_session_free(sess);
    lila_asi_tok_free(tok);
    lila_asi_close(model);
    return 0;
}
