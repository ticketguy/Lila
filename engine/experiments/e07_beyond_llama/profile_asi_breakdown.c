#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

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

int main(int argc, char **argv) {
    int nt = (argc > 1) ? atoi(argv[1]) : 2;
    setenv("LILA_ASI_MODE", "fast", 1);
    setenv("LILA_ASI_SPECULATIVE", "0", 1);
    setenv("LILA_ASI_PROFILE", "1", 1);
    setenv("LILA_ASI_LMHEAD_STATS", "1", 1);

    void *h = dlopen("/home/ticket/workspaces/lila/source/engine/asi/liblila_asi.so", RTLD_NOW);
    LilaAsiModel *(*p_open)(const char *, char *, size_t) = dlsym(h, "lila_asi_open");
    void (*p_close)(LilaAsiModel *) = dlsym(h, "lila_asi_close");
    int (*p_info)(const LilaAsiModel *, AsiV2ModelConfig *) = dlsym(h, "lila_asi_model_info");
    LilaAsiSession *(*p_sc)(LilaAsiModel *, uint32_t, uint32_t, char *, size_t) = dlsym(h, "lila_asi_session_create");
    void (*p_sf)(LilaAsiSession *) = dlsym(h, "lila_asi_session_free");
    int (*p_eb)(LilaAsiSession *, const int32_t *, uint32_t, uint32_t, float *) = dlsym(h, "lila_asi_eval_batch");
    int (*p_et)(LilaAsiSession *, int32_t, uint32_t, float *) = dlsym(h, "lila_asi_eval_token");
    int32_t (*p_sm)(const float *, uint32_t, float, uint32_t, float, uint64_t *) = dlsym(h, "lila_asi_sample");

    char err[256] = {0};
    LilaAsiModel *m = p_open("/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi", err, sizeof(err));
    AsiV2ModelConfig cfg; p_info(m, &cfg);
    LilaAsiSession *s = p_sc(m, 2048, (uint32_t)nt, err, sizeof(err));
    float *logits = malloc(cfg.vocab_size * sizeof(float));

    int32_t p256[256];
    for (int i = 0; i < 256; ++i) p256[i] = 100 + (i % 64);
    fprintf(stderr, "--- PREFILL 256 (T=%d) ---\n", nt);
    p_eb(s, p256, 256, 0, logits);
    uint64_t rng = 1;
    int32_t tok = p_sm(logits, cfg.vocab_size, 0.0f, 64, 1.0f, &rng);
    fprintf(stderr, "--- DECODE 8 TOKENS (T=%d) ---\n", nt);
    for (int i = 0; i < 8; ++i) {
        p_et(s, tok, 256 + i, logits);
        tok = p_sm(logits, cfg.vocab_size, 0.0f, 64, 1.0f, &rng);
    }
    free(logits);
    p_sf(s); p_close(m); dlclose(h);
    return 0;
}
