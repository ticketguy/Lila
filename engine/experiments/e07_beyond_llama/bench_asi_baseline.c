#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct LilaAsiModel LilaAsiModel;
typedef struct LilaAsiSession LilaAsiSession;

typedef struct {
    uint32_t arch_id, n_layers, hidden_size, intermediate_size;
    uint32_t n_heads, n_kv_heads, head_dim, vocab_size;
    uint32_t max_seq_len, rope_dim;
    float rope_theta, rms_norm_eps, embed_scale;
    uint32_t full_attention_interval, ssm_conv_kernel, ssm_state_size;
    uint32_t ssm_group_count, ssm_inner_size, ssm_time_step_rank, default_quant_type;
    uint32_t reserved[4];
} AsiV2ModelConfig;

typedef LilaAsiModel *(*fn_open)(const char *, char *, size_t);
typedef void (*fn_close)(LilaAsiModel *);
typedef int (*fn_info)(const LilaAsiModel *, AsiV2ModelConfig *);
typedef LilaAsiSession *(*fn_sess_create)(LilaAsiModel *, uint32_t, uint32_t, char *, size_t);
typedef void (*fn_sess_free)(LilaAsiSession *);
typedef void (*fn_sess_reset)(LilaAsiSession *);
typedef int (*fn_eval_batch)(LilaAsiSession *, const int32_t *, uint32_t, uint32_t, float *);
typedef int (*fn_eval_token)(LilaAsiSession *, int32_t, uint32_t, float *);
typedef int32_t (*fn_sample)(const float *, uint32_t, float, uint32_t, float, uint64_t *);

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static size_t get_rss_kb(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    size_t kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            kb = strtoull(line + 6, NULL, 10);
            break;
        }
    }
    fclose(f);
    return kb;
}

int main(int argc, char **argv) {
    const char *lib_path = "/home/ticket/workspaces/lila/source/engine/asi/liblila_asi.so";
    const char *model_path = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi";
    const char *mode = (argc > 1) ? argv[1] : "fast";
    int n_threads = (argc > 2) ? atoi(argv[2]) : 2;
    int spec = (argc > 3) ? atoi(argv[3]) : 1;

    setenv("LILA_ASI_MODE", mode, 1);
    setenv("LILA_ASI_SPECULATIVE", spec ? "1" : "0", 1);

    void *h = dlopen(lib_path, RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }

    fn_open p_open = (fn_open)dlsym(h, "lila_asi_open");
    fn_close p_close = (fn_close)dlsym(h, "lila_asi_close");
    fn_info p_info = (fn_info)dlsym(h, "lila_asi_model_info");
    fn_sess_create p_sc = (fn_sess_create)dlsym(h, "lila_asi_session_create");
    fn_sess_free p_sf = (fn_sess_free)dlsym(h, "lila_asi_session_free");
    fn_sess_reset p_sr = (fn_sess_reset)dlsym(h, "lila_asi_session_reset");
    fn_eval_batch p_eb = (fn_eval_batch)dlsym(h, "lila_asi_eval_batch");
    fn_eval_token p_et = (fn_eval_token)dlsym(h, "lila_asi_eval_token");
    fn_sample p_sm = (fn_sample)dlsym(h, "lila_asi_sample");

    char err[256] = {0};
    double t0 = now_ms();
    LilaAsiModel *m = p_open(model_path, err, sizeof(err));
    double open_ms = now_ms() - t0;
    if (!m) { fprintf(stderr, "open fail: %s\n", err); return 1; }

    AsiV2ModelConfig cfg;
    p_info(m, &cfg);

    double t1 = now_ms();
    LilaAsiSession *s = p_sc(m, 2048, (uint32_t)n_threads, err, sizeof(err));
    double sess_ms = now_ms() - t1;
    if (!s) { fprintf(stderr, "sess fail: %s\n", err); return 1; }

    float *logits = (float *)malloc((size_t)cfg.vocab_size * sizeof(float));

    // Realistic non-degenerate prompt tokens (standard ASCII/common English token IDs in Qwen vocab)
    int32_t prompt64[64];
    int32_t prompt256[256];
    const int32_t seed_toks[] = {
        785, 4588, 315, 9625, 374, 12095, 13, 358, 1079, 264, 10950, 17847, 13,
        576, 3974, 14198, 2249, 10950, 2299, 1899, 448, 3691, 2029, 323, 3535,
        15235, 13, 2585, 1558, 279, 4880, 1205, 315, 264, 5960, 1447, 11, 714,
        1697, 311, 1472, 1124, 304, 1378, 11136, 13, 2132, 374, 264, 4933, 304,
        3663, 476, 825, 315, 279, 1429, 448, 1205, 315, 1988, 13, 198, 198
    };
    for (int i = 0; i < 64; ++i) prompt64[i] = seed_toks[i % 64];
    for (int i = 0; i < 256; ++i) prompt256[i] = seed_toks[i % 64];

    // Warmup short eval
    p_eb(s, prompt64, 16, 0, logits);
    p_sr(s);

    // 1. Prefill 64 tokens
    double pf64_t0 = now_ms();
    p_eb(s, prompt64, 64, 0, logits);
    double pf64_ms = now_ms() - pf64_t0;

    // 2. Decode 64 tokens after 64-token prompt
    uint64_t rng = 42;
    int32_t tok = p_sm(logits, cfg.vocab_size, 0.0f, 64, 1.0f, &rng);
    double dec_t0 = now_ms();
    for (int i = 0; i < 64; ++i) {
        p_et(s, tok, (uint32_t)(64 + i), logits);
        tok = p_sm(logits, cfg.vocab_size, 0.0f, 64, 1.0f, &rng);
    }
    double dec_ms = now_ms() - dec_t0;

    // 3. Reset & Prefill 256 tokens
    p_sr(s);
    double pf256_t0 = now_ms();
    p_eb(s, prompt256, 256, 0, logits);
    double pf256_ms = now_ms() - pf256_t0;

    size_t rss_kb = get_rss_kb();
    printf("MODE=%-8s T=%d SPEC=%d | open=%6.2fms sess=%7.2fms ready=%7.2fms | pf64=%6.2f tok/s (%6.1fms) | pf256=%6.2f tok/s (%7.1fms) | dec64=%6.2f tok/s (%7.1fms) | rss=%.1f MiB\n",
           mode, n_threads, spec,
           open_ms, sess_ms, open_ms + sess_ms,
           64000.0 / pf64_ms, pf64_ms,
           256000.0 / pf256_ms, pf256_ms,
           64000.0 / dec_ms, dec_ms,
           (double)rss_kb / 1024.0);

    free(logits);
    p_sf(s);
    p_close(m);
    dlclose(h);
    return 0;
}
