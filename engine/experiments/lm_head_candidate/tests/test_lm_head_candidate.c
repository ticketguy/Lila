#define _POSIX_C_SOURCE 200809L
#include "lila_lm_head_candidate.h"
#include "asi_pool.h"
#include "asi_v2.h"
#include "lila_asi.h"
#include "q4k.h"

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

static void pool_dispatch(void *pool_opaque, LilaLhcTaskFn fn, void *ctx) {
    AsiThreadPool *pool = (AsiThreadPool *)pool_opaque;
    if (pool) asi_pool_run(pool, fn, ctx);
    else fn(0, 1, ctx);
}

static void fill_synthetic_q6k(uint8_t *q6k, uint32_t V, uint32_t H) {
    int bpr = (int)(H / QK_K);
    size_t row_bytes = (size_t)bpr * Q6_K_BLOCK_SIZE;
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
}

static void test_api_edge_cases(void) {
    assert(lila_lhc_abi_version() == 1u);
    assert(lila_lhc_parse_mode(NULL) == LILA_LHC_MODE_OFF);
    assert(lila_lhc_parse_mode("off") == LILA_LHC_MODE_OFF);
    assert(lila_lhc_parse_mode("1bit512") == LILA_LHC_MODE_1BIT_512);
    assert(lila_lhc_parse_mode("1BIT_1024") == LILA_LHC_MODE_1BIT_1024);
    assert(lila_lhc_parse_mode("2bit1024") == LILA_LHC_MODE_2BIT_1024);
    assert(lila_lhc_parse_mode("invalid") == LILA_LHC_MODE_OFF);

    uint8_t dummy[4 * Q6_K_BLOCK_SIZE] = {0};
    assert(lila_lhc_build_q6k(LILA_LHC_MODE_OFF, dummy, 1, 1024, NULL) == NULL);
    assert(lila_lhc_build_q6k(LILA_LHC_MODE_1BIT_1024, NULL, 1, 1024, NULL) == NULL);
    assert(lila_lhc_build_q6k(LILA_LHC_MODE_1BIT_1024, dummy, 0, 1024, NULL) == NULL);
    assert(lila_lhc_build_q6k(LILA_LHC_MODE_1BIT_1024, dummy, 1, 512, NULL) == NULL);
    assert(lila_lhc_workspace_create(0, 16, 1, 1) == NULL);
    assert(lila_lhc_workspace_create(16, 0, 1, 1) == NULL);
    printf("PASS: API & parse_mode edge cases\n");
}

static void test_modes_threads_and_shapes(void) {
    const uint32_t H = 1024u;
    const int bpr = (int)(H / QK_K);
    const size_t row_bytes = (size_t)bpr * Q6_K_BLOCK_SIZE;

    const uint32_t vocab_sizes[] = {63u, 64u, 65u, 511u, 512u, 513u, 2048u};
    const uint32_t ks[] = {17u, 128u, 256u};
    const LilaLhcMode modes[] = {
        LILA_LHC_MODE_1BIT_512,
        LILA_LHC_MODE_1BIT_1024,
        LILA_LHC_MODE_2BIT_1024
    };

    float on[1024];
    for (uint32_t i = 0; i < H; ++i) {
        on[i] = 0.25f + 5.75f * ((float)((i * 7u) % 23u) / 22.0f);
    }

    AsiThreadPool *pool2 = asi_pool_create(2);
    AsiThreadPool *pool4 = asi_pool_create(4);
    assert(pool2 && pool4);
    asi_pool_begin(pool2);
    asi_pool_begin(pool4);

    for (size_t vi = 0; vi < sizeof(vocab_sizes) / sizeof(vocab_sizes[0]); ++vi) {
        uint32_t V = vocab_sizes[vi];
        uint8_t *q6k = (uint8_t *)malloc((size_t)V * row_bytes);
        float *x_norm = (float *)malloc((size_t)H * sizeof(float));
        float *exact_q8k = (float *)malloc((size_t)V * sizeof(float));
        float *exact_fp32 = (float *)malloc((size_t)V * sizeof(float));
        float *coarse = (float *)malloc((size_t)V * sizeof(float));
        float *out_1t = (float *)malloc((size_t)V * sizeof(float));
        float *out_2t = (float *)malloc((size_t)V * sizeof(float));
        float *out_4t = (float *)malloc((size_t)V * sizeof(float));
        float *out_fp32 = (float *)malloc((size_t)V * sizeof(float));
        assert(q6k && x_norm && exact_q8k && exact_fp32 && coarse &&
               out_1t && out_2t && out_4t && out_fp32);

        fill_synthetic_q6k(q6k, V, H);
        uint32_t target = (V > 100u) ? (V - 19u) : (V / 2u);
        float w_target[1024];
        dequant_q6k_row(w_target, q6k + (size_t)target * row_bytes, (int)H);
        for (uint32_t i = 0; i < H; ++i) {
            x_norm[i] = (w_target[i] * 7.0f + 0.08f * rand_normal()) * on[i];
        }

        LilaQ8KBlock qx[4];
        quantize_vec_q8k(qx, x_norm, (int)H);
        for (uint32_t r = 0; r < V; ++r) {
            exact_q8k[r] = q6k_dot_q8k_simd(q6k + (size_t)r * row_bytes, qx, bpr);
            exact_fp32[r] = lila_quant_dot_fp32(q6k + (size_t)r * row_bytes, x_norm, (int)H, 14u, 0);
        }

        for (size_t mi = 0; mi < 3; ++mi) {
            LilaLhcIndex *idx1 = lila_lhc_build_q6k_pool(modes[mi], q6k, V, H, on, NULL, NULL);
            LilaLhcIndex *idx2 = lila_lhc_build_q6k_pool(modes[mi], q6k, V, H, on, pool_dispatch, pool2);
            assert(idx1 && idx2);

            LilaLhcInfo info1, info2;
            assert(lila_lhc_get_info(idx1, &info1) == 0);
            assert(lila_lhc_get_info(idx2, &info2) == 0);
            assert(info1.vocab_size == V && info1.n_tiles == info2.n_tiles);

            assert(lila_lhc_score_coarse(idx1, x_norm, coarse) == 0);
            float *coarse2 = (float *)malloc((size_t)V * sizeof(float));
            assert(coarse2);
            assert(lila_lhc_score_coarse_pool(idx2, x_norm, coarse2, pool_dispatch, pool2) == 0);
            assert(memcmp(coarse, coarse2, (size_t)V * sizeof(float)) == 0);
            free(coarse2);

            for (size_t ki = 0; ki < sizeof(ks) / sizeof(ks[0]); ++ki) {
                uint32_t K = ks[ki];
                uint32_t eff_K = (K > V) ? V : K;

                LilaLhcWorkspace *ws1 = lila_lhc_workspace_create(V, K, 1u, 1u);
                LilaLhcWorkspace *ws2 = lila_lhc_workspace_create(V, K, 2u, 1u);
                LilaLhcWorkspace *ws4 = lila_lhc_workspace_create(V, K, 4u, 1u);
                assert(ws1 && ws2 && ws4);

                assert(lila_lhc_forward_pool(idx1, ws1, NULL, NULL, q6k, x_norm, out_1t, 0) == 0);
                assert(lila_lhc_forward_pool(idx2, ws2, pool_dispatch, pool2, q6k, x_norm, out_2t, 0) == 0);
                assert(lila_lhc_forward_pool(idx2, ws4, pool_dispatch, pool4, q6k, x_norm, out_4t, 0) == 0);
                assert(lila_lhc_forward_pool(idx2, ws2, pool_dispatch, pool2, q6k, x_norm, out_fp32, 1) == 0);

                /* 1T, 2T, and 4T must be bit-for-bit identical! */
                assert(memcmp(out_1t, out_2t, (size_t)V * sizeof(float)) == 0);
                assert(memcmp(out_1t, out_4t, (size_t)V * sizeof(float)) == 0);

                /* Verify exact candidate logits vs -1e30f filler */
                int32_t *cands = (int32_t *)malloc((size_t)eff_K * sizeof(int32_t));
                assert(cands);
                assert(lila_lhc_select_topk(coarse, V, eff_K, cands) == 0);

                uint32_t exact_cnt = 0u, fill_cnt = 0u;
                uint32_t cpos = 0u;
                for (uint32_t r = 0; r < V; ++r) {
                    if (cpos < eff_K && cands[cpos] == (int32_t)r) {
                        assert(memcmp(&out_1t[r], &exact_q8k[r], sizeof(float)) == 0);
                        assert(memcmp(&out_fp32[r], &exact_fp32[r], sizeof(float)) == 0);
                        exact_cnt++;
                        cpos++;
                    } else {
                        assert(out_1t[r] == -1e30f);
                        assert(out_fp32[r] == -1e30f);
                        fill_cnt++;
                    }
                }
                assert(exact_cnt == eff_K);
                assert(fill_cnt == V - eff_K);
                free(cands);

                if (V >= 512u && eff_K >= 128u &&
                    (modes[mi] == LILA_LHC_MODE_1BIT_1024 || modes[mi] == LILA_LHC_MODE_2BIT_1024)) {
                    LilaLhfCheck: ;
                    LilaLhcEvalMetrics m;
                    assert(lila_lhc_evaluate_metrics(idx1, exact_q8k, coarse, eff_K, &m) == 0);
                    assert(m.top1_match == 1);
                    (void)&&LilaLhfCheck;
                }

                lila_lhc_workspace_free(ws1);
                lila_lhc_workspace_free(ws2);
                lila_lhc_workspace_free(ws4);
            }
            lila_lhc_free(idx1);
            lila_lhc_free(idx2);
        }

        free(q6k);
        free(x_norm);
        free(exact_q8k);
        free(exact_fp32);
        free(coarse);
        free(out_1t);
        free(out_2t);
        free(out_4t);
        free(out_fp32);
    }

    asi_pool_end(pool2);
    asi_pool_end(pool4);
    asi_pool_destroy(pool2);
    asi_pool_destroy(pool4);
    printf("PASS: 1T/2T/4T bit-exact determinism, shapes V=63..2048, K=17..256, Q8K & FP32-Ref\n");
}

static void test_spec_batch_and_sampling(void) {
    const uint32_t V = 1024u;
    const uint32_t H = 1024u;
    const uint32_t K = 256u;
    const int bpr = (int)(H / QK_K);
    const size_t row_bytes = (size_t)bpr * Q6_K_BLOCK_SIZE;

    uint8_t *q6k = (uint8_t *)malloc((size_t)V * row_bytes);
    float *on = (float *)malloc((size_t)H * sizeof(float));
    float *xnb = (float *)malloc(4u * H * sizeof(float));
    LilaQ8KBlock *qx_all = lila_q8k_alloc(4u * (size_t)bpr);
    float *out0 = (float *)malloc((size_t)V * sizeof(float));
    float *out_rest = (float *)malloc(3u * V * sizeof(float));
    float *single_ref = (float *)malloc((size_t)V * sizeof(float));
    assert(q6k && on && xnb && qx_all && out0 && out_rest && single_ref);

    for (uint32_t i = 0; i < H; ++i) on[i] = 1.0f + 4.0f * ((float)i / (float)H);
    fill_synthetic_q6k(q6k, V, H);

    const uint32_t targets[4] = {12u, 333u, 777u, 999u};
    for (uint32_t b = 0; b < 4u; ++b) {
        float w[1024];
        dequant_q6k_row(w, q6k + (size_t)targets[b] * row_bytes, (int)H);
        for (uint32_t i = 0; i < H; ++i) {
            xnb[b * H + i] = (w[i] * 7.0f + 0.1f * rand_normal()) * on[i];
        }
    }

    AsiThreadPool *pool2 = asi_pool_create(2);
    assert(pool2);
    asi_pool_begin(pool2);

    LilaLhcIndex *idx = lila_lhc_build_q6k_pool(LILA_LHC_MODE_2BIT_1024, q6k, V, H, on, pool_dispatch, pool2);
    LilaLhcWorkspace *ws1 = lila_lhc_workspace_create(V, K, 1u, 4u);
    LilaLhcWorkspace *ws2 = lila_lhc_workspace_create(V, K, 2u, 4u);
    assert(idx && ws1 && ws2);

    for (uint32_t B = 2u; B <= 4u; ++B) {
        for (uint32_t b = 0; b < B; ++b) {
            quantize_vec_q8k_strided(qx_all + b, (int)B, xnb + b * H, (int)H);
        }
        assert(lila_lhc_forward_spec_pool(idx, ws2, pool_dispatch, pool2,
                                          q6k, xnb, qx_all, B, out0, out_rest, 0) == 0);

        for (uint32_t b = 0; b < B; ++b) {
            assert(lila_lhc_forward_pool(idx, ws1, NULL, NULL,
                                         q6k, xnb + b * H, single_ref, 0) == 0);
            const float *lane_out = (b == 0u) ? out0 : (out_rest + (size_t)(b - 1u) * V);
            assert(memcmp(lane_out, single_ref, (size_t)V * sizeof(float)) == 0);

            /* Verify lila_asi_sample greedy & temperature sampling over -1e30f filler */
            uint64_t rng1 = 123456789ULL;
            int32_t greedy_tok = lila_asi_sample(lane_out, V, 0.0f, 40, 0.9f, &rng1);
            assert(greedy_tok == (int32_t)targets[b]);
            int32_t samp_tok = lila_asi_sample(lane_out, V, 0.7f, 40, 0.9f, &rng1);
            assert(samp_tok >= 0 && (uint32_t)samp_tok < V);
            assert(lane_out[samp_tok] > -1e29f);
        }

        /* Also test fp32_ref spec path */
        assert(lila_lhc_forward_spec_pool(idx, ws2, pool_dispatch, pool2,
                                          q6k, xnb, NULL, B, out0, out_rest, 1) == 0);
        for (uint32_t b = 0; b < B; ++b) {
            assert(lila_lhc_forward_pool(idx, ws1, NULL, NULL,
                                         q6k, xnb + b * H, single_ref, 1) == 0);
            const float *lane_out = (b == 0u) ? out0 : (out_rest + (size_t)(b - 1u) * V);
            assert(memcmp(lane_out, single_ref, (size_t)V * sizeof(float)) == 0);
        }
    }

    asi_pool_end(pool2);
    asi_pool_destroy(pool2);
    lila_lhc_workspace_free(ws1);
    lila_lhc_workspace_free(ws2);
    lila_lhc_free(idx);
    free(q6k);
    free(on);
    free(xnb);
    free(qx_all);
    free(out0);
    free(out_rest);
    free(single_ref);
    printf("PASS: multi-lane spec forward (B=2..4, Q8K & FP32-Ref) & lila_asi_sample checks\n");
}

static int run_cartridge_check(const char *asi_path) {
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
        fprintf(stderr, "Unexpected cartridge head tensor\n");
        asi_v2_close(&cart);
        return -1;
    }

    uint32_t V = cart.config.vocab_size;
    uint32_t H = cart.config.hidden_size;
    const uint8_t *q6k = cart.weights_data + embd->data_offset;
    const float *on = (const float *)(cart.weights_data + on_t->data_offset);

    AsiThreadPool *pool = asi_pool_create(2);
    assert(pool);
    asi_pool_begin(pool);

    const LilaLhcMode modes[3] = {
        LILA_LHC_MODE_1BIT_512,
        LILA_LHC_MODE_1BIT_1024,
        LILA_LHC_MODE_2BIT_1024
    };
    for (int m = 0; m < 3; ++m) {
        LilaLhcIndex *idx = lila_lhc_build_q6k_pool(modes[m], q6k, V, H, on, pool_dispatch, pool);
        assert(idx != NULL);
        LilaLhcInfo info;
        assert(lila_lhc_get_info(idx, &info) == 0);
        printf("Cartridge %-8s build: %.2f ms | sketch=%.2f MiB | extra_rss=%.2f MiB\n",
               lila_lhc_mode_name(modes[m]), info.build_ms,
               (double)info.total_sketch_bytes / (1024.0 * 1024.0),
               (double)info.extra_rss_bytes / (1024.0 * 1024.0));
        lila_lhc_free(idx);
    }

    asi_pool_end(pool);
    asi_pool_destroy(pool);
    asi_v2_close(&cart);
    return 0;
}

int main(int argc, char **argv) {
    test_api_edge_cases();
    test_modes_threads_and_shapes();
    test_spec_batch_and_sampling();
    if (argc > 1) {
        return run_cartridge_check(argv[1]);
    }
    return 0;
}
