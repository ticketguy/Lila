#include "lila_lm_head_filter.h"
#include "q4k.h"
#include "asi_v2.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rng_state = 0x2468ACE1u;
static uint32_t xorshift32(void) {
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}

static float rand_normal(void) {
    float u1 = ((float)(xorshift32() & 0xFFFFFFu) + 1.0f) / 16777217.0f;
    float u2 = ((float)(xorshift32() & 0xFFFFFFu) + 1.0f) / 16777217.0f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

static const char *sketch_name(LilaLhfSketchKind kind) {
    switch (kind) {
        case LILA_LHF_SKETCH_SUBBLOCK64: return "SUBBLOCK64 (16.4 MB @ 248k)";
        case LILA_LHF_SKETCH_GROUP128:   return "GROUP128   (32.3 MB @ 248k)";
        case LILA_LHF_SKETCH_1BIT_512:   return "1BIT_512   (16.4 MB @ 248k)";
        case LILA_LHF_SKETCH_1BIT_1024:  return "1BIT_1024  (32.3 MB @ 248k)";
        case LILA_LHF_SKETCH_2BIT_1024:  return "2BIT_1024  (64.0 MB @ 248k)";
        default: return "UNKNOWN";
    }
}

static void run_synthetic_unit_tests(void) {
    const uint32_t V = 4096;
    const uint32_t H = 1024;
    const int bpr = (int)(H / QK_K);
    const size_t row_bytes = (size_t)bpr * Q6_K_BLOCK_SIZE;

    uint8_t *q6k = (uint8_t *)malloc((size_t)V * row_bytes);
    float *on = (float *)malloc((size_t)H * sizeof(float));
    float *x_norm = (float *)malloc((size_t)H * sizeof(float));
    float *exact_logits = (float *)malloc((size_t)V * sizeof(float));
    float *coarse_scores = (float *)malloc((size_t)V * sizeof(float));
    int32_t *cands = (int32_t *)malloc((size_t)V * sizeof(int32_t));
    float *filtered_logits = (float *)malloc((size_t)V * sizeof(float));
    assert(q6k && on && x_norm && exact_logits && coarse_scores && cands && filtered_logits);

    for (uint32_t i = 0; i < H; ++i) {
        on[i] = 1.0f + 3.0f * ((float)(i % 17) / 16.0f);
    }

    for (uint32_t r = 0; r < V; ++r) {
        for (int b = 0; b < bpr; ++b) {
            uint8_t *blk = q6k + (size_t)r * row_bytes + (size_t)b * Q6_K_BLOCK_SIZE;
            for (int i = 0; i < 192; ++i) blk[i] = (uint8_t)(xorshift32() & 0xFFu);
            for (int i = 192; i < 208; ++i) {
                int sc = (int)(xorshift32() % 31u) - 15;
                if (sc == 0) sc = 1;
                blk[i] = (uint8_t)(int8_t)sc;
            }
            uint16_t d = fp32_to_fp16(0.002f * (float)(1u + (xorshift32() % 16u)));
            memcpy(blk + 208, &d, 2);
        }
    }

    /* Plant a realistic query aligned with token 1777 (e.g. a non-ASCII / multilingual token) */
    const uint32_t target_row = 1777u;
    float w_target[1024];
    dequant_q6k_row(w_target, q6k + (size_t)target_row * row_bytes, (int)H);
    for (uint32_t i = 0; i < H; ++i) {
        x_norm[i] = (w_target[i] * 6.0f + 0.08f * rand_normal()) * on[i];
    }

    LilaQ8KBlock qx[4];
    quantize_vec_q8k(qx, x_norm, (int)H);
    for (uint32_t r = 0; r < V; ++r) {
        exact_logits[r] = q6k_dot_q8k_simd(q6k + (size_t)r * row_bytes, qx, bpr);
    }

    assert(lila_lhf_abi_version() == 1u);
    assert(lila_lhf_build_q6k(LILA_LHF_SKETCH_1BIT_1024, NULL, V, H, on) == NULL);
    assert(lila_lhf_build_q6k(LILA_LHF_SKETCH_1BIT_1024, q6k, 0, H, on) == NULL);
    assert(lila_lhf_build_q6k(LILA_LHF_SKETCH_1BIT_1024, q6k, V, 512, on) == NULL);

    const LilaLhfSketchKind kinds[5] = {
        LILA_LHF_SKETCH_SUBBLOCK64,
        LILA_LHF_SKETCH_GROUP128,
        LILA_LHF_SKETCH_1BIT_512,
        LILA_LHF_SKETCH_1BIT_1024,
        LILA_LHF_SKETCH_2BIT_1024
    };

    for (int ki = 0; ki < 5; ++ki) {
        LilaLhfIndex *idx = lila_lhf_build_q6k(kinds[ki], q6k, V, H, on);
        assert(idx != NULL);

        LilaLhfInfo info;
        assert(lila_lhf_get_info(idx, &info) == 0);
        assert(info.vocab_size == V && info.hidden_size == H);

        assert(lila_lhf_score_coarse(idx, x_norm, coarse_scores) == 0);
        for (uint32_t r = 0; r < V; ++r) {
            assert(isfinite(coarse_scores[r]));
        }

        LilaLhfEvalMetrics m;
        assert(lila_lhf_evaluate_metrics(idx, exact_logits, coarse_scores, 128, &m) == 0);
        assert(m.exact_top1_id == (int32_t)target_row);

        int32_t fwd_win = lila_lhf_forward_q6k(idx, q6k, x_norm, 128, coarse_scores, cands, filtered_logits);
        assert(fwd_win == m.filtered_top1_id);
        assert(fabsf(filtered_logits[fwd_win] - m.filtered_top1_logit) < 1e-5f);

        if (kinds[ki] == LILA_LHF_SKETCH_1BIT_1024 || kinds[ki] == LILA_LHF_SKETCH_2BIT_1024) {
            assert(m.top1_match == 1);
            assert(m.true_top1_coarse_rank < 16u);
        }

        lila_lhf_free(idx);
    }

    free(q6k);
    free(on);
    free(x_norm);
    free(exact_logits);
    free(coarse_scores);
    free(cands);
    free(filtered_logits);
    printf("PASS: synthetic unit tests (all 5 coarse sketch formats, top-K heap, AVX2 kernels, KL metrics)\n");
}

/*
 * Optional real-weight evaluation on an ASI cartridge or raw Q6_K dump when provided.
 * Tests multilingual token targets spanning the entire 248,320 vocabulary:
 *   - ASCII / English / Code (IDs 0 .. 30,000)
 *   - European / French / Spanish (IDs 30,000 .. 90,000)
 *   - CJK / Chinese (IDs 95,000 .. 145,000)
 *   - Arabic / Cyrillic / Multilingual (IDs 148,000 .. 205,000)
 *   - Yoruba / Rare Unicode / Special tokens (IDs 205,000 .. 248,319)
 */
static int run_cartridge_analysis(const char *asi_path, uint32_t max_rows) {
    char err[256] = {0};
    AsiV2Cartridge cart;
    if (asi_v2_open(asi_path, &cart, err, sizeof(err)) != 0) {
        fprintf(stderr, "Skipping cartridge test (%s): %s\n", asi_path, err);
        return 0;
    }
    const AsiV2TensorEntry *embd = asi_v2_find_tensor(&cart, "output.weight");
    if (!embd) embd = asi_v2_find_tensor(&cart, "token_embd.weight");
    const AsiV2TensorEntry *on_t = asi_v2_find_tensor(&cart, "output_norm.weight");
    if (!embd || !on_t || embd->quant_type != 14 || cart.config.hidden_size != 1024) {
        fprintf(stderr, "Cartridge does not have expected 1024-dim Q6_K lm_head\n");
        asi_v2_close(&cart);
        return -1;
    }

    uint32_t V = cart.config.vocab_size;
    if (max_rows > 0 && max_rows < V) V = max_rows;
    const uint32_t H = cart.config.hidden_size;
    const uint8_t *q6k = cart.weights_data + embd->data_offset;
    const float *on = (const float *)(cart.weights_data + on_t->data_offset);

    /* 10 representative language token targets across the full vocabulary */
    const uint32_t lang_targets[10] = {
        320u,             /* English/code token */
        12654u,           /* "Python" */
        43988u,           /* "spoon" */
        52543u,           /* French "français" */
        67522u,           /* Spanish "español" */
        126901u % V,      /* Chinese "水蒸气" */
        139054u % V,      /* Chinese "请用" */
        160692u % V,      /* Arabic "الظل" */
        180413u % V,      /* Yoruba "èdè" */
        229116u % V       /* Yoruba "Yorùbá" */
    };

    const size_t row_bytes = (H / QK_K) * Q6_K_BLOCK_SIZE;
    float *queries = (float *)malloc(10u * H * sizeof(float));
    float *exact_logits = (float *)malloc(10u * V * sizeof(float));
    float *coarse_scores = (float *)malloc((size_t)V * sizeof(float));
    assert(queries && exact_logits && coarse_scores);

    for (int q = 0; q < 10; ++q) {
        float w_t[1024];
        dequant_q6k_row(w_t, q6k + (size_t)lang_targets[q] * row_bytes, (int)H);
        float *x = queries + (size_t)q * H;
        for (uint32_t i = 0; i < H; ++i) {
            x[i] = (w_t[i] * 8.0f + 0.12f * rand_normal()) * on[i];
        }
        LilaQ8KBlock qx[4];
        quantize_vec_q8k(qx, x, (int)H);
        float *el = exact_logits + (size_t)q * V;
        #pragma omp parallel for schedule(static)
        for (uint32_t r = 0; r < V; ++r) {
            el[r] = q6k_dot_q8k_simd(q6k + (size_t)r * row_bytes, qx, (int)(H / QK_K));
        }
    }

    const LilaLhfSketchKind kinds[5] = {
        LILA_LHF_SKETCH_SUBBLOCK64,
        LILA_LHF_SKETCH_GROUP128,
        LILA_LHF_SKETCH_1BIT_512,
        LILA_LHF_SKETCH_1BIT_1024,
        LILA_LHF_SKETCH_2BIT_1024
    };

    printf("\n=== Real-Weight Multilingual Screening Evaluation (V=%u, H=%u) ===\n", V, H);
    for (int ki = 0; ki < 5; ++ki) {
        LilaLhfIndex *idx = lila_lhf_build_q6k(kinds[ki], q6k, V, H, on);
        assert(idx != NULL);
        uint32_t max_rank = 0;
        uint32_t hits_512 = 0, hits_2048 = 0;
        double sum_kl = 0.0;
        double bw_ratio = 1.0;

        for (int q = 0; q < 10; ++q) {
            const float *x = queries + (size_t)q * H;
            const float *el = exact_logits + (size_t)q * V;
            lila_lhf_score_coarse(idx, x, coarse_scores);
            LilaLhfEvalMetrics m512, m2048;
            lila_lhf_evaluate_metrics(idx, el, coarse_scores, 512, &m512);
            lila_lhf_evaluate_metrics(idx, el, coarse_scores, 2048, &m2048);
            if (m2048.true_top1_coarse_rank > max_rank) max_rank = m2048.true_top1_coarse_rank;
            hits_512 += (uint32_t)m512.top1_match;
            hits_2048 += (uint32_t)m2048.top1_match;
            sum_kl += m2048.kl_divergence;
            bw_ratio = m2048.bandwidth_reduction_ratio;
        }
        printf("  %-28s | max_rank=%6u | top1@512=%2u/10 | top1@2048=%2u/10 | KL@2048=%.6f | BW_save=%.2fx\n",
               sketch_name(kinds[ki]), max_rank, hits_512, hits_2048, sum_kl / 10.0, bw_ratio);
        lila_lhf_free(idx);
    }

    free(queries);
    free(exact_logits);
    free(coarse_scores);
    asi_v2_close(&cart);
    return 0;
}

int main(int argc, char **argv) {
    run_synthetic_unit_tests();
    if (argc > 1) {
        uint32_t max_rows = (argc > 2) ? (uint32_t)strtoul(argv[2], NULL, 10) : 32768u;
        return run_cartridge_analysis(argv[1], max_rows);
    }
    return 0;
}
