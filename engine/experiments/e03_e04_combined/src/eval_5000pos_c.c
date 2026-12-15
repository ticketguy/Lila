/*
 * Fast batched C evaluator for Item 3 (5,000+ position real-text per-position quality audit).
 *
 * Includes the combined E03+E04 asi_arch.c directly so it runs the exact same
 * Qwen3.5 forward pass, exact Q6_K lm_head, FP32-Ref lm_head, and E03 1bit1024
 * Stage-1/Stage-2 lm_head without modifying liblila_asi_combined.so.
 *
 * Usage:
 *   eval_5000pos_c <asi_path> <prompts.tsv> <out_rows.tsv> <n_threads> <lmhead_k>
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "../build/asi_arch.c"
#include "asi_dense.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void top1_top2_and_nll(const float *logits,
                              uint32_t V,
                              int32_t target_tok,
                              int32_t *out_top1,
                              float *out_margin,
                              double *out_nll)
{
    int32_t best_id = 0;
    float best1 = -1e38f;
    float best2 = -1e38f;
    for (uint32_t v = 0; v < V; ++v)
    {
        float x = logits[v];
        if (x > best1)
        {
            best2 = best1;
            best1 = x;
            best_id = (int32_t)v;
        }
        else if (x > best2)
        {
            best2 = x;
        }
    }
    double sum_exp = 0.0;
    for (uint32_t v = 0; v < V; ++v)
    {
        float x = logits[v];
        if (x > -1e20f)
        {
            sum_exp += exp((double)x - (double)best1);
        }
    }
    double lse = (double)best1 + log(sum_exp > 0.0 ? sum_exp : 1e-300);
    *out_top1 = best_id;
    *out_margin = best1 - best2;
    if (target_tok >= 0 && (uint32_t)target_tok < V && logits[target_tok] > -1e20f)
    {
        *out_nll = lse - (double)logits[target_tok];
    }
    else
    {
        *out_nll = -1.0; /* pruned / out-of-range sentinel */
    }
}

static uint32_t coarse_rank_of(const float *coarse_scores, uint32_t V, int32_t tok_id)
{
    float target_s = coarse_scores[tok_id];
    uint32_t rank = 0;
    for (uint32_t v = 0; v < V; ++v)
    {
        float s = coarse_scores[v];
        if (s > target_s || (s == target_s && (int32_t)v < tok_id))
        {
            rank++;
        }
    }
    return rank;
}

typedef struct {
    int32_t fp32_top1;
    float fp32_margin;
    double fp32_nll;
} Fp32PosResult;

int main(int argc, char **argv)
{
    if (argc < 6)
    {
        fprintf(stderr, "Usage: %s <asi_path> <prompts.tsv> <out_rows.tsv> <n_threads> <lmhead_k>\n", argv[0]);
        return 2;
    }
    const char *asi_path = argv[1];
    const char *in_path = argv[2];
    const char *out_path = argv[3];
    uint32_t n_threads = (uint32_t)atoi(argv[4]);
    uint32_t lmhead_k = (uint32_t)atoi(argv[5]);
    if (n_threads == 0) n_threads = 2;
    if (lmhead_k == 0) lmhead_k = 2048;

    /* Force LMHEAD_MODE=off for the base sessions; we run E03 explicitly on the exact same x_norm */
    setenv("LILA_ASI_LMHEAD_MODE", "off", 1);
    setenv("LILA_ASI_SPEC_DECODE", "0", 1);

    AsiV2Cartridge cart;
    char err[256] = {0};
    if (asi_v2_open(asi_path, &cart, err, sizeof(err)) != 0)
    {
        fprintf(stderr, "asi_v2_open failed: %s\n", err);
        return 1;
    }
    const AsiV2ModelConfig *cfg = &cart.config;
    uint32_t V = cfg->vocab_size;
    uint32_t H = cfg->hidden_size;
    uint32_t max_ctx = 1536;
    uint32_t chunk_b = 64;

    /* Session 1: Q8_K */
    setenv("LILA_ASI_FP32_REF", "0", 1);
    AsiArchSession *s_q8k = NULL;
    if (qwen35_init_session(&cart, max_ctx, n_threads, &s_q8k, err, sizeof(err)) != 0)
    {
        fprintf(stderr, "qwen35_init_session (Q8K) failed: %s\n", err);
        asi_v2_close(&cart);
        return 1;
    }

    /* Session 2: FP32-Ref */
    setenv("LILA_ASI_FP32_REF", "1", 1);
    AsiArchSession *s_fp32 = NULL;
    if (qwen35_init_session(&cart, max_ctx, n_threads, &s_fp32, err, sizeof(err)) != 0)
    {
        fprintf(stderr, "qwen35_init_session (FP32) failed: %s\n", err);
        qwen35_free_session(s_q8k);
        asi_v2_close(&cart);
        return 1;
    }
    s_fp32->fp32_ref = 1;

    const AsiV2TensorEntry *lm_head = s_q8k->output_weight ? s_q8k->output_weight : s_q8k->token_embd;
    const uint8_t *lm_head_w = tensor_data(&cart, lm_head);
    const float *on_w = (const float *)tensor_data(&cart, s_q8k->output_norm);
    int bpr_h = (int)(H / QK_K);

    /* Build E03 1bit1024 index and workspace */
    asi_pool_begin(s_q8k->pool);
    LilaLhcIndex *lhc_idx = lila_lhc_build_q6k_pool(
        LILA_LHC_MODE_1BIT_1024, lm_head_w, V, H, on_w, lhc_asi_dispatch, s_q8k->pool);
    asi_pool_end(s_q8k->pool);
    LilaLhcWorkspace *lhc_ws = lila_lhc_workspace_create(V, lmhead_k, n_threads, 1u);
    if (!lhc_idx || !lhc_ws)
    {
        fprintf(stderr, "Failed to build E03 1bit1024 index/workspace\n");
        return 1;
    }

    float *batch_exact_logits = (float *)malloc((size_t)chunk_b * V * sizeof(float));
    float *coarse_scores = (float *)malloc((size_t)V * sizeof(float));
    float *e03_logits = (float *)malloc((size_t)V * sizeof(float));
    float *fp32_logits = (float *)malloc((size_t)V * sizeof(float));
    int32_t *tokens = (int32_t *)malloc((size_t)(max_ctx + 16) * sizeof(int32_t));
    Fp32PosResult *fp32_res = (Fp32PosResult *)malloc((size_t)(max_ctx + 16) * sizeof(Fp32PosResult));
    if (!batch_exact_logits || !coarse_scores || !e03_logits || !fp32_logits || !tokens || !fp32_res)
    {
        fprintf(stderr, "OOM allocating evaluator buffers\n");
        return 1;
    }

    FILE *fin = fopen(in_path, "r");
    FILE *fout = fopen(out_path, "w");
    if (!fin || !fout)
    {
        fprintf(stderr, "Failed to open input/output files\n");
        return 1;
    }
    fprintf(fout,
            "prompt_id\tlanguage\tposition\ttarget_token\t"
            "fp32_ref_top1\tfp32_ref_margin\tasi_exact_top1\te03_top1\t"
            "in_stage1_exact\tin_stage1_fp32\tsketch_rank\tsketch_rank_fp32\t"
            "kl_vs_exact\tnll_exact\tnll_e03\tnll_fp32_ref\n");

    char *line = (char *)malloc(1024 * 1024);
    uint64_t total_pos = 0;
    double t_start = now_sec();

    while (fgets(line, 1024 * 1024, fin))
    {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (len == 0) continue;

        char *tab1 = strchr(line, '\t');
        if (!tab1) continue;
        *tab1 = '\0';
        char *tab2 = strchr(tab1 + 1, '\t');
        if (!tab2) continue;
        *tab2 = '\0';

        const char *prompt_id = line;
        const char *language = tab1 + 1;
        char *tok_str = tab2 + 1;

        uint32_t n_toks = 0;
        char *p = tok_str;
        while (*p && n_toks < max_ctx)
        {
            char *endp = NULL;
            long val = strtol(p, &endp, 10);
            if (endp == p) break;
            tokens[n_toks++] = (int32_t)val;
            p = endp;
            if (*p == ',') p++;
        }
        if (n_toks < 2) continue;
        uint32_t n_pos = n_toks - 1;
        double tp0 = now_sec();

        /* Pass A: FP32-Ref across all chunks */
        qwen35_reset_state(s_fp32);
        for (uint32_t pos = 0; pos < n_pos; pos += chunk_b)
        {
            uint32_t B = (pos + chunk_b <= n_pos) ? chunk_b : (n_pos - pos);
            if (qwen35_forward_chunk_ex(s_fp32, tokens + pos, B, pos, 0, 0, NULL, NULL) != 0)
            {
                fprintf(stderr, "FP32 forward_chunk failed at prompt=%s pos=%u\n", prompt_id, pos);
                return 1;
            }
            asi_pool_begin(s_fp32->pool);
            for (uint32_t b = 0; b < B; ++b)
            {
                rmsnorm(s_fp32->scratch.x_norm, s_fp32->scratch.xb + (size_t)b * H, on_w, H, cfg->rms_norm_eps);
                if (matvec_tensor_pool(s_fp32->pool, &cart, lm_head, fp32_logits, s_fp32->scratch.x_norm, 1) != 0)
                {
                    fprintf(stderr, "FP32 lm_head failed\n");
                    return 1;
                }
                int32_t t1 = 0;
                float margin = 0.0f;
                double nll = 0.0;
                top1_top2_and_nll(fp32_logits, V, tokens[pos + b + 1], &t1, &margin, &nll);
                fp32_res[pos + b].fp32_top1 = t1;
                fp32_res[pos + b].fp32_margin = margin;
                fp32_res[pos + b].fp32_nll = nll;
            }
            asi_pool_end(s_fp32->pool);
        }

        /* Pass B: Q8_K exact + E03 1bit1024 K=2048 + sketch_rank + KL */
        qwen35_reset_state(s_q8k);
        for (uint32_t pos = 0; pos < n_pos; pos += chunk_b)
        {
            uint32_t B = (pos + chunk_b <= n_pos) ? chunk_b : (n_pos - pos);
            if (qwen35_forward_chunk_ex(s_q8k, tokens + pos, B, pos, 0, 0, NULL, NULL) != 0)
            {
                fprintf(stderr, "Q8K forward_chunk failed at prompt=%s pos=%u\n", prompt_id, pos);
                return 1;
            }
            asi_pool_begin(s_q8k->pool);
            asi_norm_quant_pool(s_q8k->pool, s_q8k->scratch.xb, NULL,
                                s_q8k->scratch.xnb, s_q8k->scratch.qx_h,
                                on_w, B, H, cfg->rms_norm_eps, 0, 1, 1);
            if (matmul_batch_q8k_pool(s_q8k->pool, &cart, lm_head, batch_exact_logits,
                                      s_q8k->scratch.qx_h, (int)B, bpr_h) != 0)
            {
                fprintf(stderr, "Q8K batched lm_head failed\n");
                return 1;
            }
            for (uint32_t b = 0; b < B; ++b)
            {
                uint32_t p_idx = pos + b;
                int32_t target_tok = tokens[p_idx + 1];
                const float *x_norm_b = s_q8k->scratch.xnb + (size_t)b * H;
                const float *exact_b = batch_exact_logits + (size_t)b * V;

                if (lila_lhc_score_coarse_pool(lhc_idx, x_norm_b, coarse_scores,
                                               lhc_asi_dispatch, s_q8k->pool) != 0)
                {
                    fprintf(stderr, "lila_lhc_score_coarse_pool failed\n");
                    return 1;
                }
                if (lila_lhc_forward_pool(lhc_idx, lhc_ws, lhc_asi_dispatch, s_q8k->pool,
                                          lm_head_w, x_norm_b, e03_logits, 0) != 0)
                {
                    fprintf(stderr, "lila_lhc_forward_pool failed\n");
                    return 1;
                }

                int32_t exact_top1 = 0, e03_top1 = 0;
                float exact_margin = 0.0f, e03_margin = 0.0f;
                double nll_exact = 0.0, nll_e03 = 0.0;
                top1_top2_and_nll(exact_b, V, target_tok, &exact_top1, &exact_margin, &nll_exact);
                top1_top2_and_nll(e03_logits, V, target_tok, &e03_top1, &e03_margin, &nll_e03);

                LilaLhcEvalMetrics m;
                memset(&m, 0, sizeof(m));
                lila_lhc_evaluate_metrics(lhc_idx, exact_b, coarse_scores, lmhead_k, &m);

                int32_t fp32_t1 = fp32_res[p_idx].fp32_top1;
                int in_s1_exact = (e03_logits[exact_top1] > -1e20f) ? 1 : 0;
                int in_s1_fp32 = (e03_logits[fp32_t1] > -1e20f) ? 1 : 0;
                uint32_t srank_exact = m.true_top1_coarse_rank;
                uint32_t srank_fp32 = coarse_rank_of(coarse_scores, V, fp32_t1);

                fprintf(fout,
                        "%s\t%s\t%u\t%d\t%d\t%.6f\t%d\t%d\t%d\t%d\t%u\t%u\t%.8e\t%.6f\t%.6f\t%.6f\n",
                        prompt_id, language, p_idx, target_tok,
                        fp32_t1, fp32_res[p_idx].fp32_margin, exact_top1, e03_top1,
                        in_s1_exact, in_s1_fp32, srank_exact, srank_fp32,
                        m.kl_divergence, nll_exact, nll_e03, fp32_res[p_idx].fp32_nll);
                total_pos++;
            }
            asi_pool_end(s_q8k->pool);
        }

        fflush(fout);
        fprintf(stderr, "[eval_5000pos_c] prompt=%s lang=%s n_pos=%u elapsed=%.2fs total_pos=%llu\n",
                prompt_id, language, n_pos, now_sec() - tp0, (unsigned long long)total_pos);
    }

    fprintf(stderr, "[eval_5000pos_c] DONE total_pos=%llu total_elapsed=%.2fs\n",
            (unsigned long long)total_pos, now_sec() - t_start);

    fclose(fin);
    fclose(fout);
    free(line);
    free(fp32_res);
    free(tokens);
    free(fp32_logits);
    free(e03_logits);
    free(coarse_scores);
    free(batch_exact_logits);
    lila_lhc_workspace_free(lhc_ws);
    lila_lhc_free(lhc_idx);
    qwen35_free_session(s_fp32);
    qwen35_free_session(s_q8k);
    asi_v2_close(&cart);
    return 0;
}
