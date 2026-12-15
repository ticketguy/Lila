#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "../asi/lila_asi.h"
#include "../asi/asi_v2.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static long read_proc_vmrss_kib(void)
{
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    long kib = -1;
    while (fgets(line, sizeof(line), f))
    {
        if (strncmp(line, "VmRSS:", 6) == 0)
        {
            kib = strtol(line + 6, NULL, 10);
            break;
        }
    }
    fclose(f);
    return kib;
}

static float max_abs_diff_vec(const float *a, const float *b, uint32_t n)
{
    float mx = 0.0f;
    for (uint32_t i = 0; i < n; ++i)
    {
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static void assert_all_finite(const float *v, uint32_t n, const char *label)
{
    for (uint32_t i = 0; i < n; ++i)
    {
        if (!isfinite(v[i]))
        {
            fprintf(stderr, "FAIL [%s]: non-finite logit at idx=%u (%f)\n", label, i, v[i]);
            exit(1);
        }
    }
}

static uint32_t run_eval_get_logits(const char *model_path,
                                    const char *evict_val,
                                    const char *ram_budget_mb,
                                    const char *mode_val,
                                    const char *rope_mode,
                                    const char *rope_factor,
                                    const char *rope_orig_ctx,
                                    const int32_t *toks,
                                    uint32_t n_batch,
                                    int32_t next_tok,
                                    float *out_logits,
                                    uint32_t cap_vocab,
                                    long *out_rss_kib_end)
{
    if (evict_val) setenv("LILA_ASI_STREAM_EVICT", evict_val, 1);
    else unsetenv("LILA_ASI_STREAM_EVICT");

    if (ram_budget_mb) setenv("LILA_ASI_RAM_BUDGET_MB", ram_budget_mb, 1);
    else unsetenv("LILA_ASI_RAM_BUDGET_MB");

    if (mode_val) setenv("LILA_ASI_MODE", mode_val, 1);
    else unsetenv("LILA_ASI_MODE");

    if (rope_mode) setenv("LILA_ASI_ROPE_SCALE_MODE", rope_mode, 1);
    else unsetenv("LILA_ASI_ROPE_SCALE_MODE");

    if (rope_factor) setenv("LILA_ASI_ROPE_SCALE_FACTOR", rope_factor, 1);
    else unsetenv("LILA_ASI_ROPE_SCALE_FACTOR");

    if (rope_orig_ctx) setenv("LILA_ASI_ROPE_ORIG_CTX", rope_orig_ctx, 1);
    else unsetenv("LILA_ASI_ROPE_ORIG_CTX");

    char err[256] = {0};
    LilaAsiModel *m = lila_asi_open(model_path, err, sizeof(err));
    if (!m)
    {
        fprintf(stderr, "FAIL open %s: %s\n", model_path, err);
        exit(1);
    }
    AsiV2ModelConfig cfg;
    assert(lila_asi_model_info(m, &cfg) == 0);
    assert(cfg.vocab_size <= cap_vocab);

    LilaAsiSession *s = lila_asi_session_create(m, 256, 2, err, sizeof(err));
    if (!s)
    {
        fprintf(stderr, "FAIL session %s: %s\n", model_path, err);
        exit(1);
    }

    assert(lila_asi_eval_batch(s, toks, n_batch, 0, out_logits) == 0);
    if (next_tok >= 0)
        assert(lila_asi_eval_token(s, next_tok, n_batch, out_logits) == 0);

    if (out_rss_kib_end)
        *out_rss_kib_end = read_proc_vmrss_kib();

    lila_asi_session_free(s);
    lila_asi_close(m);
    return cfg.vocab_size;
}

static void test_qwen35_evict_parity(const char *qwen_path)
{
    printf("[test_e08] 1. Qwen3.5 real model EVICT=0 vs 1 & Smart Auto-RAM streaming...\n");
    const uint32_t max_v = 262144;
    float *l0 = (float *)malloc((size_t)max_v * sizeof(float));
    float *l1 = (float *)malloc((size_t)max_v * sizeof(float));
    float *l_auto_b = (float *)malloc((size_t)max_v * sizeof(float));
    float *l_auto_h = (float *)malloc((size_t)max_v * sizeof(float));
    assert(l0 && l1 && l_auto_b && l_auto_h);

    const int32_t prompt[6] = {151644, 872, 198, 3838, 374, 220};
    long rss1 = 0, rss_ab = 0, rss_ah = 0, rss0 = 0;

    /* Run EVICT=1 and tight-budget auto first so process VmRSS isn't already inflated by EVICT=0 PTEs */
    uint32_t v1 = run_eval_get_logits(qwen_path, "1", NULL, "exact", NULL, NULL, NULL, prompt, 6, 17, l1, max_v, &rss1);
    uint32_t vab = run_eval_get_logits(qwen_path, "auto", "256", "exact", NULL, NULL, NULL, prompt, 6, 17, l_auto_b, max_v, &rss_ab);
    uint32_t vah = run_eval_get_logits(qwen_path, "auto", NULL, "exact", NULL, NULL, NULL, prompt, 6, 17, l_auto_h, max_v, &rss_ah);
    uint32_t v0 = run_eval_get_logits(qwen_path, "0", NULL, "exact", NULL, NULL, NULL, prompt, 6, 17, l0, max_v, &rss0);
    assert(v0 == v1 && v0 == vab && v0 == vah);
    assert_all_finite(l0, v0, "qwen_evict0");
    assert_all_finite(l1, v1, "qwen_evict1");
    assert_all_finite(l_auto_b, vab, "qwen_auto_256m");
    assert_all_finite(l_auto_h, vah, "qwen_auto_host");

    float diff = max_abs_diff_vec(l0, l1, v0);
    float diff_ab = max_abs_diff_vec(l0, l_auto_b, v0);
    float diff_ah = max_abs_diff_vec(l0, l_auto_h, v0);
    printf("   qwen35 max_abs_diff(EVICT=0 vs 1)=%.9g, auto256=%.9g, auto_host=%.9g\n", diff, diff_ab, diff_ah);
    printf("   qwen35 VmRSS: evict1=%.1f MiB | auto(budget=256M)=%.1f MiB | auto(host)=%.1f MiB | evict0=%.1f MiB\n",
           (double)rss1 / 1024.0, (double)rss_ab / 1024.0, (double)rss_ah / 1024.0, (double)rss0 / 1024.0);
    assert(diff == 0.0f && diff_ab == 0.0f && diff_ah == 0.0f);
    assert(rss1 > 0 && rss0 > 0 && rss1 < rss0);
    assert(rss_ab < rss0 - 200L * 1024L); /* Budget 256M < 598M/0.7 -> auto-evict engaged */
    assert(rss_ah > rss1 + 200L * 1024L); /* Host ~5.7G -> auto stays resident (zero overhead) */

    free(l0);
    free(l1);
    free(l_auto_b);
    free(l_auto_h);
}

static void test_dense_64m_evict_and_rope(const char *dense_path)
{
    printf("[test_e08] 2. Synthetic ~68 MiB dense_llama EVICT=0 vs 1, Auto-RAM & batch/token parity...\n");
    const uint32_t max_v = 4096;
    float *l0 = (float *)malloc((size_t)max_v * sizeof(float));
    float *l1 = (float *)malloc((size_t)max_v * sizeof(float));
    float *l_auto = (float *)malloc((size_t)max_v * sizeof(float));
    float *ltok = (float *)malloc((size_t)max_v * sizeof(float));
    assert(l0 && l1 && l_auto && ltok);

    const int32_t prompt[6] = {12, 45, 78, 101, 134, 167};
    long rss1 = 0, rss_ab = 0, rss0 = 0;

    uint32_t v1 = run_eval_get_logits(dense_path, "1", NULL, NULL, NULL, NULL, NULL, prompt, 6, 199, l1, max_v, &rss1);
    uint32_t vab = run_eval_get_logits(dense_path, "auto", "32", NULL, NULL, NULL, NULL, prompt, 6, 199, l_auto, max_v, &rss_ab);
    uint32_t v0 = run_eval_get_logits(dense_path, "0", NULL, NULL, NULL, NULL, NULL, prompt, 6, 199, l0, max_v, &rss0);
    assert(v0 == v1 && v0 == vab);
    assert_all_finite(l0, v0, "dense_evict0");
    assert_all_finite(l1, v1, "dense_evict1");
    assert_all_finite(l_auto, vab, "dense_auto32");

    float ev_diff = max_abs_diff_vec(l0, l1, v0);
    float ab_diff = max_abs_diff_vec(l0, l_auto, v0);
    printf("   dense64m max_abs_diff(EVICT=0 vs 1)=%.9g, auto32=%.9g | VmRSS: evict1=%.1f MiB, auto32=%.1f MiB, evict0=%.1f MiB\n",
           ev_diff, ab_diff, (double)rss1 / 1024.0, (double)rss_ab / 1024.0, (double)rss0 / 1024.0);
    assert(ev_diff == 0.0f && ab_diff == 0.0f);
    assert(rss_ab < rss0 - 40L * 1024L);

    /* Batch vs sequential token check under EVICT=0 */
    unsetenv("LILA_ASI_RAM_BUDGET_MB");
    unsetenv("LILA_ASI_ROPE_SCALE_MODE");
    unsetenv("LILA_ASI_ROPE_SCALE_FACTOR");
    unsetenv("LILA_ASI_ROPE_ORIG_CTX");
    setenv("LILA_ASI_STREAM_EVICT", "0", 1);
    char err[256] = {0};
    LilaAsiModel *m = lila_asi_open(dense_path, err, sizeof(err));
    assert(m != NULL);
    LilaAsiSession *s = lila_asi_session_create(m, 256, 2, err, sizeof(err));
    assert(s != NULL);
    for (uint32_t p = 0; p < 6; ++p)
        assert(lila_asi_eval_token(s, prompt[p], p, ltok) == 0);
    assert(lila_asi_eval_token(s, 199, 6, ltok) == 0);
    float bt_diff = max_abs_diff_vec(l0, ltok, v0);
    printf("   dense64m max_abs_diff(batch vs sequential token)=%.9g\n", bt_diff);
    assert(bt_diff < 1e-4f);
    lila_asi_session_free(s);
    lila_asi_close(m);

    printf("[test_e08] 3. Unified RoPE scaling across all 5 modes (standard/linear/ntk/yarn/llama3)...\n");
    const int32_t long_prompt[16] = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63};
    const char *modes[5] = {"standard", "linear", "ntk", "yarn", "llama3"};
    float *m_logits[5];
    for (int i = 0; i < 5; ++i)
    {
        m_logits[i] = (float *)malloc((size_t)v0 * sizeof(float));
        assert(m_logits[i] != NULL);
    }

    float *std_unset = (float *)malloc((size_t)v0 * sizeof(float));
    assert(std_unset != NULL);
    run_eval_get_logits(dense_path, "0", NULL, NULL, NULL, NULL, NULL, long_prompt, 16, 71, std_unset, max_v, NULL);
    run_eval_get_logits(dense_path, "0", NULL, NULL, "standard", "1.0", "2048", long_prompt, 16, 71, m_logits[0], max_v, NULL);
    float std_diff = max_abs_diff_vec(std_unset, m_logits[0], v0);
    printf("   RoPE standard(1.0) vs unset diff=%.9g\n", std_diff);
    assert(std_diff == 0.0f);
    free(std_unset);

    for (int i = 1; i < 5; ++i)
    {
        run_eval_get_logits(dense_path, "0", NULL, NULL, modes[i], "4.0", "2048", long_prompt, 16, 71, m_logits[i], max_v, NULL);
        assert_all_finite(m_logits[i], v0, modes[i]);
        float d_vs_std = max_abs_diff_vec(m_logits[0], m_logits[i], v0);
        printf("   RoPE %-8s (factor=4.0, orig_ctx=2048) vs standard max_diff=%.6g\n", modes[i], d_vs_std);
        assert(d_vs_std > 1e-5f);
    }
    for (int i = 1; i < 5; ++i)
    {
        for (int j = i + 1; j < 5; ++j)
        {
            float d_pair = max_abs_diff_vec(m_logits[i], m_logits[j], v0);
            printf("   RoPE %-8s vs %-8s max_diff=%.6g\n", modes[i], modes[j], d_pair);
            assert(d_pair > 1e-6f);
        }
    }

    printf("[test_e08] 4. Dynamic & LongRoPE rulers (longrope/dynamic_ntk/dynamic_yarn/dynamic_llama3)...\n");
    const char *dyn_modes[4] = {"longrope", "dynamic_ntk", "dynamic_yarn", "dynamic_llama3"};
    float *dl_short = (float *)malloc((size_t)v0 * sizeof(float));
    float *dl_long  = (float *)malloc((size_t)v0 * sizeof(float));
    assert(dl_short && dl_long);
    for (int i = 0; i < 4; ++i)
    {
        /* max_ctx=256 <= orig_ctx=2048 -> dynamic_* MUST equal standard (0.0 diff), even with factor=4.0 */
        run_eval_get_logits(dense_path, "0", NULL, NULL, dyn_modes[i], "4.0", "2048", long_prompt, 16, 71, dl_short, max_v, NULL);
        assert_all_finite(dl_short, v0, dyn_modes[i]);
        float ds = max_abs_diff_vec(m_logits[0], dl_short, v0);
        /* max_ctx=256 > orig_ctx=64 -> ratio = 4.0 -> active scaled RoPE, distinct from standard */
        run_eval_get_logits(dense_path, "0", NULL, NULL, dyn_modes[i], "1.0", "64", long_prompt, 16, 71, dl_long, max_v, NULL);
        assert_all_finite(dl_long, v0, dyn_modes[i]);
        float dl = max_abs_diff_vec(m_logits[0], dl_long, v0);
        printf("   RoPE %-15s short_vs_std=%.6g | active4x_vs_std=%.6g\n", dyn_modes[i], ds, dl);
        if (i >= 1) assert(ds == 0.0f);
        else assert(ds > 1e-5f); /* static longrope uses factor=4.0 immediately */
        assert(dl > 1e-5f || i == 0); /* dynamic_* active when max_ctx=256 > orig_ctx=64 */
    }
    free(dl_short);
    free(dl_long);
    for (int i = 0; i < 5; ++i) free(m_logits[i]);
    free(l0);
    free(l1);
    free(l_auto);
    free(ltok);
}

int main(int argc, char **argv)
{
    const char *qwen_path = (argc > 1) ? argv[1] : "/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi";
    const char *dense_path = (argc > 2) ? argv[2] : "/tmp/test_e08_dense_64m.asi";

    test_qwen35_evict_parity(qwen_path);
    test_dense_64m_evict_and_rope(dense_path);
    printf("ALL E08 PHASE 1 LIVE ENGINE TESTS PASSED.\n");
    return 0;
}
