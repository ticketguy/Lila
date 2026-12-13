#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/resource.h>
#include "lila_asi.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static double peak_rss_mib(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) return (double)ru.ru_maxrss / 1024.0;
    return 0.0;
}

static int32_t argmax_f32(const float *v, uint32_t n) {
    int32_t best = 0;
    float bv = v[0];
    for (uint32_t i = 1; i < n; ++i) {
        if (v[i] > bv) { bv = v[i]; best = (int32_t)i; }
    }
    return best;
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *prompt_csv = "9707";
    uint32_t n_threads = 2;
    uint32_t n_gen = 64;
    uint32_t max_ctx = 512;
    int print_tokens = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--prompt-tokens") == 0 && i + 1 < argc) prompt_csv = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) n_threads = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--n-gen") == 0 && i + 1 < argc) n_gen = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) max_ctx = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--print-tokens") == 0) print_tokens = 1;
    }
    if (!model_path) { fprintf(stderr, "Usage: %s --model <path.asi> ...\n", argv[0]); return 1; }

    int32_t prompt[512];
    uint32_t p_len = 0;
    {
        char buf[4096];
        snprintf(buf, sizeof(buf), "%s", prompt_csv);
        char *tok = strtok(buf, ",");
        while (tok && p_len < 512) { prompt[p_len++] = (int32_t)atoi(tok); tok = strtok(NULL, ","); }
    }
    if (p_len == 0) { prompt[0] = 9707; p_len = 1; }

    double t_start = now_ms();
    char err[512] = {0};
    LilaAsiModel *model = lila_asi_open(model_path, err, sizeof(err));
    if (!model) { fprintf(stderr, "lila_asi_open failed: %s\n", err); return 2; }
    AsiV2ModelConfig cfg;
    if (lila_asi_model_info(model, &cfg) != 0) { lila_asi_close(model); return 2; }
    LilaAsiSession *sess = lila_asi_session_create(model, max_ctx, n_threads, err, sizeof(err));
    if (!sess) { fprintf(stderr, "session create failed: %s\n", err); lila_asi_close(model); return 2; }
    double t_load = now_ms();

    float *logits = (float *)malloc((size_t)cfg.vocab_size * sizeof(float));
    int32_t *gen_toks = (int32_t *)malloc((size_t)n_gen * sizeof(int32_t));
    if (!logits || !gen_toks) return 2;

    double tp0 = now_ms();
    if (lila_asi_eval_batch(sess, prompt, p_len, 0, logits) != 0) {
        fprintf(stderr, "eval_batch failed\n"); return 3;
    }
    double tp1 = now_ms();
    int32_t next_tok = argmax_f32(logits, cfg.vocab_size);

    uint32_t pos = p_len;
    double td0 = now_ms();
    for (uint32_t g = 0; g < n_gen; ++g) {
        gen_toks[g] = next_tok;
        if (lila_asi_eval_token(sess, next_tok, pos, logits) != 0) {
            fprintf(stderr, "eval_token failed at %u\n", g); return 3;
        }
        pos++;
        next_tok = argmax_f32(logits, cfg.vocab_size);
    }
    double td1 = now_ms();

    double load_s = (t_load - t_start) / 1000.0;
    double prefill_s = (tp1 - tp0) / 1000.0;
    double decode_s = (td1 - td0) / 1000.0;
    double total_s = (td1 - t_start) / 1000.0;
    double prefill_tps = (prefill_s > 0.0) ? ((double)p_len / prefill_s) : 0.0;
    double decode_tps = (decode_s > 0.0) ? ((double)n_gen / decode_s) : 0.0;
    printf("AB_RESULT p_len=%u n_gen=%u load_s=%.6f prefill_s=%.6f prefill_tps=%.6f decode_s=%.6f decode_tps=%.6f total_s=%.6f rss_mib=%.2f",
           p_len, n_gen, load_s, prefill_s, prefill_tps, decode_s, decode_tps, total_s, peak_rss_mib());
    if (print_tokens) {
        printf(" tokens=");
        for (uint32_t g = 0; g < n_gen; ++g) printf("%s%d", g ? "," : "", gen_toks[g]);
    }
    printf("\n");

    free(gen_toks);
    free(logits);
    lila_asi_session_free(sess);
    lila_asi_close(model);
    return 0;
}

