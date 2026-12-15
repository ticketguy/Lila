#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "../asi/lila_asi.h"
#include "../asi/asi_platform.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double now_ms(void)
{
    return (double)asi_monotonic_ns() * 1e-6;
}

static int run_bench(const char *path, int threads, int n_dec, const int32_t *spec_seed, int n_seed)
{
    char err[256] = {0};
    double t0 = now_ms();
    LilaAsiModel *m = lila_asi_open(path, err, sizeof(err));
    double t_open = now_ms() - t0;
    if (!m) { fprintf(stderr, "open fail %s: %s\n", path, err); return 1; }

    AsiV2ModelConfig cfg;
    lila_asi_model_info(m, &cfg);
    double t1 = now_ms();
    LilaAsiSession *s = lila_asi_session_create(m, 1024, (uint32_t)threads, err, sizeof(err));
    double t_sess = now_ms() - t1;
    if (!s) { fprintf(stderr, "sess fail\n"); lila_asi_close(m); return 1; }

    float *logits = (float *)malloc((size_t)cfg.vocab_size * sizeof(float));
    int32_t p64[64];
    for (int i = 0; i < 64; ++i) p64[i] = spec_seed ? spec_seed[i % n_seed] : (100 + (i * 31) % 5000);

    /* Warmup */
    lila_asi_eval_batch(s, p64, 16, 0, logits);
    lila_asi_session_reset(s);

    double tp0 = now_ms();
    lila_asi_eval_batch(s, p64, 64, 0, logits);
    double t_pf64 = now_ms() - tp0;

    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    uint32_t pos = 64;
    double td0 = now_ms();
    for (int step = 0; step < n_dec; ++step)
    {
        int32_t nid = lila_asi_sample(logits, cfg.vocab_size, 0.0f, 64, 1.0f, &rng);
        if (lila_asi_eval_token(s, nid, pos++, logits) != 0) break;
    }
    double t_dec = now_ms() - td0;

    /* Prefill 256 in fresh reset */
    lila_asi_session_reset(s);
    int32_t p256[256];
    for (int i = 0; i < 256; ++i) p256[i] = p64[i % 64];
    double tp256_0 = now_ms();
    lila_asi_eval_batch(s, p256, 256, 0, logits);
    double t_pf256 = now_ms() - tp256_0;

    printf("BENCH path=%s | T=%d | mode=%s | open=%.1fms sess=%.1fms | pf64=%.2fms (%.1f tok/s) | pf256=%.2fms (%.1f tok/s) | dec%d=%.2fms (%.2f ms/tok, %.2f tok/s)\n",
           path, threads, getenv("LILA_ASI_MODE") ? getenv("LILA_ASI_MODE") : "fast",
           t_open, t_sess,
           t_pf64, 64000.0 / (t_pf64 > 0 ? t_pf64 : 1.0),
           t_pf256, 256000.0 / (t_pf256 > 0 ? t_pf256 : 1.0),
           n_dec, t_dec, t_dec / n_dec, (double)n_dec * 1000.0 / (t_dec > 0 ? t_dec : 1.0));

    free(logits);
    lila_asi_session_free(s);
    lila_asi_close(m);
    return 0;
}

static int run_quality_256(const char *ref_path, const char *cand_path)
{
    char err[256] = {0};
    LilaAsiModel *mr = lila_asi_open(ref_path, err, sizeof(err));
    LilaAsiModel *mc = lila_asi_open(cand_path, err, sizeof(err));
    if (!mr || !mc) return 1;
    AsiV2ModelConfig cfg;
    lila_asi_model_info(mr, &cfg);

    LilaAsiSession *sr = lila_asi_session_create(mr, 512, 2, err, sizeof(err));
    LilaAsiSession *sc = lila_asi_session_create(mc, 512, 2, err, sizeof(err));
    float *lr = (float *)malloc((size_t)cfg.vocab_size * sizeof(float));
    float *lc = (float *)malloc((size_t)cfg.vocab_size * sizeof(float));

    const int32_t seed[32] = {
        151644, 872, 198, 3838, 374, 279, 6722, 315, 220, 17, 10, 17, 30, 151645, 198,
        151644, 77091, 198, 220, 17, 489, 220, 17, 284, 220, 19, 13, 151645, 198,
        151644, 872, 198
    };
    lila_asi_eval_batch(sr, seed, 32, 0, lr);
    lila_asi_eval_batch(sc, seed, 32, 0, lc);

    double cos_sum = 0.0, rel_sum = 0.0;
    int top1_match = 0;
    const int n_pos = 256;
    for (int p = 0; p < n_pos; ++p)
    {
        double ab = 0.0, aa = 0.0, bb = 0.0, dd = 0.0;
        for (uint32_t v = 0; v < cfg.vocab_size; ++v)
        {
            double a = lc[v], b = lr[v];
            if (a <= -1e20 || b <= -1e20) continue;
            ab += a * b; aa += a * a; bb += b * b;
            double d = a - b; dd += d * d;
        }
        cos_sum += ab / (sqrt(aa * bb) + 1e-30);
        rel_sum += sqrt(dd) / (sqrt(bb) + 1e-30);

        int32_t tr = lila_asi_sample(lr, cfg.vocab_size, 0.0f, 0, 1.0f, NULL);
        int32_t tc = lila_asi_sample(lc, cfg.vocab_size, 0.0f, 0, 1.0f, NULL);
        if (tr == tc) top1_match++;
        /* Advance both on reference teacher-forced greedy token for aligned logit comparison */
        lila_asi_eval_token(sr, tr, (uint32_t)(32 + p), lr);
        lila_asi_eval_token(sc, tr, (uint32_t)(32 + p), lc);
    }

    printf("QUALITY n_pos=%d ref=%s cand=%s | mean_cos=%.5f | mean_relL2=%.4f | top1=%d/%d (%.1f%%)\n",
           n_pos, ref_path, cand_path,
           cos_sum / n_pos, rel_sum / n_pos,
           top1_match, n_pos, 100.0 * top1_match / n_pos);

    free(lr); free(lc);
    lila_asi_session_free(sr); lila_asi_session_free(sc);
    lila_asi_close(mr); lila_asi_close(mc);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 2) return 1;
    if (strcmp(argv[1], "--quality") == 0 && argc >= 4)
    {
        return run_quality_256(argv[2], argv[3]);
    }
    int threads = (argc > 2) ? atoi(argv[2]) : 2;
    int n_dec = (argc > 3) ? atoi(argv[3]) : 64;
    const int32_t rep_seed[16] = {151644, 872, 198, 785, 220, 16, 17, 18, 19, 20, 151645, 198, 151644, 77091, 198, 785};
    int use_rep = (argc > 4 && strcmp(argv[4], "--rep") == 0);
    return run_bench(argv[1], threads, n_dec, use_rep ? rep_seed : NULL, 16);
}
