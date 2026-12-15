#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "../asi/lila_asi.h"
#include "../asi/asi_v2.h"
#include "../asi/asi_state_centric.h"
#include "../runtime/q4k.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void vec_metrics(const float *a, const float *b, size_t n, double *out_cos, double *out_rel_l2)
{
    double ab = 0.0, aa = 0.0, bb = 0.0, dd = 0.0;
    for (size_t i = 0; i < n; ++i)
    {
        double va = a[i], vb = b[i];
        ab += va * vb;
        aa += va * va;
        bb += vb * vb;
        double d = va - vb;
        dd += d * d;
    }
    *out_cos = ab / (sqrt(aa * bb) + 1e-30);
    *out_rel_l2 = sqrt(dd) / (sqrt(bb) + 1e-30);
}

static void test_q4_col_major_sparse(void)
{
    printf("[test_v26] 1. Q4_REPACK col-major dense/sparse/partial-row check...\n");
    const int rows = 1024, cols = 3584;
    float *w_f32 = (float *)malloc((size_t)rows * cols * sizeof(float));
    float *in = (float *)malloc((size_t)cols * sizeof(float));
    float *ref_out = (float *)malloc((size_t)rows * sizeof(float));
    float *cm_out = (float *)malloc((size_t)rows * sizeof(float));
    float *sp_out = (float *)malloc((size_t)rows * sizeof(float));
    assert(w_f32 && in && ref_out && cm_out && sp_out);

    uint32_t rng = 0x13572468u;
    for (size_t i = 0; i < (size_t)rows * cols; ++i)
    {
        rng = rng * 1664525u + 1013904223u;
        w_f32[i] = ((float)(int32_t)(rng >> 8) / 8388608.0f) * 0.25f;
    }
    /* Skewed post-SiLU-like input vector so top-50% preserves most energy */
    for (int c = 0; c < cols; ++c)
    {
        rng = rng * 1664525u + 1013904223u;
        float u = (float)(int32_t)(rng >> 8) / 8388608.0f;
        in[c] = (c % 5 == 0) ? (u * 2.5f) : (u * 0.04f);
    }

    int n_rm_blk = (cols + Q4_REPACK_GROUP_SIZE - 1) / Q4_REPACK_GROUP_SIZE;
    int n_cm_blk = (rows + Q4_REPACK_GROUP_SIZE - 1) / Q4_REPACK_GROUP_SIZE;
    uint8_t *w_rm = (uint8_t *)malloc((size_t)rows * n_rm_blk * Q4_REPACK_BLOCK_SIZE);
    uint8_t *w_cm = (uint8_t *)malloc((size_t)cols * n_cm_blk * Q4_REPACK_BLOCK_SIZE);
    LilaQ8_64Block *qx = (LilaQ8_64Block *)calloc((size_t)n_rm_blk, sizeof(LilaQ8_64Block));
    assert(w_rm && w_cm && qx);

    assert(lila_asi_requant_q4_repack(w_f32, rows, cols, 0, 8, w_rm) == 0);
    assert(lila_asi_requant_q4_repack(w_f32, rows, cols, 1, 8, w_cm) == 0);

    quantize_vec_q8_64(qx, in, cols);
    q4_repack_matvec_range(ref_out, w_rm, qx, 0, rows, n_rm_blk);
    q4_repack_col_major_matvec_range(cm_out, w_cm, in, 0, rows, rows, cols, NULL, 0);

    /* Exact FP32-dequant of w_cm reference */
    float *fp_ref = (float *)calloc((size_t)rows, sizeof(float));
    float *row_tmp = (float *)malloc((size_t)cols * sizeof(float));
    for (int r = 0; r < rows; ++r)
    {
        lila_dequant_row_at(row_tmp, w_cm, r, cols, rows, ASI_QUANT_Q4_REPACK, 0, 1);
        double acc = 0.0;
        for (int c = 0; c < cols; ++c) acc += (double)row_tmp[c] * (double)in[c];
        fp_ref[r] = (float)acc;
    }

    double cos_fp = 0.0, rel_fp = 0.0;
    vec_metrics(cm_out, fp_ref, (size_t)rows, &cos_fp, &rel_fp);
    printf("   col_major vs dequant_row_at: cos=%.7f relL2=%.3e\n", cos_fp, rel_fp);
    assert(cos_fp > 0.999999 && rel_fp < 1e-5);

    double cos_q8 = 0.0, rel_q8 = 0.0;
    vec_metrics(cm_out, ref_out, (size_t)rows, &cos_q8, &rel_q8);
    printf("   col_major(f32) vs row_major(q8): cos=%.6f relL2=%.3e\n", cos_q8, rel_q8);
    assert(cos_q8 > 0.998);

    uint32_t active[3584];
    int n_act = asi_select_topk_abs_cols(in, cols, 0.5f, active, cols);
    assert(n_act > 0 && n_act <= (cols + 1) / 2 + 1);
    q4_repack_col_major_matvec_range(sp_out, w_cm, in, 0, rows, rows, cols, active, n_act);
    double cos_sp = 0.0, rel_sp = 0.0;
    vec_metrics(sp_out, cm_out, (size_t)rows, &cos_sp, &rel_sp);
    printf("   sparse keep=0.5 (%d/%d cols): cos=%.6f relL2=%.3e\n", n_act, cols, cos_sp, rel_sp);
    assert(cos_sp > 0.99);

    /* Partial non-aligned bounds check */
    float *part_out = (float *)calloc((size_t)rows, sizeof(float));
    q4_repack_col_major_matvec_range(part_out, w_cm, in, 17, 143, rows, cols, NULL, 0);
    for (int r = 17; r < 143; ++r)
    {
        assert(fabsf(part_out[r] - cm_out[r]) < 1e-4f);
    }

    free(part_out); free(fp_ref); free(row_tmp);
    free(w_f32); free(in); free(ref_out); free(cm_out); free(sp_out);
    free(w_rm); free(w_cm); free(qx);
}

static void test_chunkwy_and_mrope_anchor(const char *qwen_asi_path)
{
    printf("[test_v26] 2. ChunkWY-32 parity, M-RoPE prefix/Anchor preservation on %s...\n", qwen_asi_path);
    char err[256] = {0};
    LilaAsiModel *m = lila_asi_open(qwen_asi_path, err, sizeof(err));
    assert(m != NULL);
    AsiV2ModelConfig cfg;
    assert(lila_asi_model_info(m, &cfg) == 0);
    float *log_wy = (float *)malloc((size_t)cfg.vocab_size * sizeof(float));
    float *log_seq = (float *)malloc((size_t)cfg.vocab_size * sizeof(float));
    assert(log_wy && log_seq);

    int32_t prompt[64];
    for (int i = 0; i < 64; ++i) prompt[i] = 1000 + (i * 137) % 8000;

    setenv("LILA_ASI_LMHEAD_MODE", "off", 1);

    /* 2a. Exact algebraic parity under LILA_ASI_FP32_REF=1 */
    setenv("LILA_ASI_FP32_REF", "1", 1);
    setenv("LILA_ASI_CHUNKWY", "1", 1);
    LilaAsiSession *s_fp_wy = lila_asi_session_create(m, 512, 2, err, sizeof(err));
    assert(s_fp_wy != NULL);
    assert(lila_asi_eval_batch(s_fp_wy, prompt, 64, 0, log_wy) == 0);

    setenv("LILA_ASI_CHUNKWY", "0", 1);
    LilaAsiSession *s_fp_seq = lila_asi_session_create(m, 512, 2, err, sizeof(err));
    assert(s_fp_seq != NULL);
    assert(lila_asi_eval_batch(s_fp_seq, prompt, 64, 0, log_seq) == 0);

    double cos_fp = 0.0, rel_fp = 0.0;
    vec_metrics(log_wy, log_seq, cfg.vocab_size, &cos_fp, &rel_fp);
    int32_t top_fp_wy = lila_asi_sample(log_wy, cfg.vocab_size, 0.0f, 0, 1.0f, NULL);
    int32_t top_fp_seq = lila_asi_sample(log_seq, cfg.vocab_size, 0.0f, 0, 1.0f, NULL);
    printf("   ChunkWY-32 vs seq (FP32_REF, B=64): cos=%.8f relL2=%.3e top1=(%d,%d)\n",
           cos_fp, rel_fp, top_fp_wy, top_fp_seq);
    fflush(stdout);
    assert(cos_fp > 0.99999 && rel_fp < 1e-3 && top_fp_wy == top_fp_seq);
    lila_asi_session_free(s_fp_wy);
    lila_asi_session_free(s_fp_seq);
    unsetenv("LILA_ASI_FP32_REF");

    /* 2b. Production Q8_K path */
    setenv("LILA_ASI_CHUNKWY", "1", 1);
    LilaAsiSession *s_wy = lila_asi_session_create(m, 512, 2, err, sizeof(err));
    assert(s_wy != NULL);
    assert(lila_asi_eval_batch(s_wy, prompt, 64, 0, log_wy) == 0);

    setenv("LILA_ASI_CHUNKWY", "0", 1);
    LilaAsiSession *s_seq = lila_asi_session_create(m, 512, 2, err, sizeof(err));
    assert(s_seq != NULL);
    assert(lila_asi_eval_batch(s_seq, prompt, 64, 0, log_seq) == 0);
    setenv("LILA_ASI_CHUNKWY", "1", 1);

    double cos_wy = 0.0, rel_wy = 0.0;
    vec_metrics(log_wy, log_seq, cfg.vocab_size, &cos_wy, &rel_wy);
    int32_t top_wy = lila_asi_sample(log_wy, cfg.vocab_size, 0.0f, 0, 1.0f, NULL);
    int32_t top_seq = lila_asi_sample(log_seq, cfg.vocab_size, 0.0f, 0, 1.0f, NULL);
    printf("   ChunkWY-32 vs seq (Q8_K, B=64): cos=%.8f relL2=%.3e top1=(%d,%d)\n",
           cos_wy, rel_wy, top_wy, top_seq);
    fflush(stdout);
    assert(cos_wy > 0.995 && top_wy == top_seq);

    /* M-RoPE delta preservation across prefix RAM + File + Anchor fork/restore */
    lila_asi_session_set_rope_delta(s_wy, 42);
    assert(lila_asi_session_get_rope_delta(s_wy) == 42);
    assert(lila_asi_session_save_prefix(s_wy, 64) == 0);
    uint8_t khash[32];
    memset(khash, 0xAB, sizeof(khash));
    assert(lila_asi_session_save_prefix_file(s_wy, khash, "/tmp/test_v26_mrope.asipfx") == 0);

    lila_asi_session_set_rope_delta(s_wy, 0);
    uint32_t rn = 0;
    assert(lila_asi_session_restore_prefix(s_wy, &rn) == 0 && rn == 64);
    assert(lila_asi_session_get_rope_delta(s_wy) == 42);

    lila_asi_session_set_rope_delta(s_wy, 0);
    assert(lila_asi_session_load_prefix_file(s_wy, khash, "/tmp/test_v26_mrope.asipfx", &rn) == 0 && rn == 64);
    assert(lila_asi_session_get_rope_delta(s_wy) == 42);
    remove("/tmp/test_v26_mrope.asipfx");

    /* Anchor CoW checkpoint M-RoPE preservation */
    uint32_t cp1 = 0;
    assert(lila_asi_cp_fork(s_wy, 64, 0x1234ULL, "mrope_test", &cp1) == 0);
    lila_asi_session_set_rope_delta(s_wy, -7);
    uint64_t rng_out = 0;
    assert(lila_asi_cp_restore(s_wy, cp1, &rn, &rng_out) == 0);
    assert(rn == 64 && rng_out == 0x1234ULL && lila_asi_session_get_rope_delta(s_wy) == 42);
    printf("   M-RoPE delta preserved cleanly across RAM prefix, ASIPFX02 file, and Anchor cp_restore.\n");

    free(log_wy);
    free(log_seq);
    lila_asi_session_free(s_wy);
    lila_asi_session_free(s_seq);
    lila_asi_close(m);
}

static void test_dense_anchor_fail_closed(const char *dense_asi_path)
{
    printf("[test_v26] 3. DenseSession Anchor fail-closed check (%s)...\n", dense_asi_path);
    char err[256] = {0};
    LilaAsiModel *m = lila_asi_open(dense_asi_path, err, sizeof(err));
    assert(m != NULL);
    LilaAsiSession *s = lila_asi_session_create(m, 128, 1, err, sizeof(err));
    assert(s != NULL);

    uint32_t cp_id = 0, rn = 0;
    uint64_t rng = 0;
    uint8_t sha[32] = {0};
    AsiCheckpointInfo info;
    AsiBranchProvenance prov;
    AsiCowStats stats;
    assert(lila_asi_cp_fork(s, 1, 0, "bad", &cp_id) == -1);
    assert(lila_asi_cp_restore(s, 1, &rn, &rng) == -1);
    assert(lila_asi_cp_delete(s, 1) == -1);
    assert(lila_asi_cp_get_info(s, 1, &info) == -1);
    assert(lila_asi_session_get_provenance(s, &prov) == -1);
    assert(lila_asi_cp_commit(s, 1) == -1);
    assert(lila_asi_cp_abandon(s, 1) == -1);
    assert(lila_asi_cp_cow_stats(s, &stats) == -1);
    assert(lila_asi_session_state_sha256(s, 1, sha) == -1);
    printf("   DenseSession E06 Anchor fail-closed returned -1 cleanly across all entry points.\n");

    lila_asi_session_free(s);
    lila_asi_close(m);
}

int main(int argc, char **argv)
{
    const char *qwen_path = (argc > 1) ? argv[1] : "/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi";
    test_q4_col_major_sparse();
    test_chunkwy_and_mrope_anchor(qwen_path);
    if (argc > 2)
    {
        test_dense_anchor_fail_closed(argv[2]);
    }
    printf("=== test_v26_torrent PASSED ===\n");
    return 0;
}
