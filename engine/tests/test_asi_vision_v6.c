#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "../asi/lila_asi.h"
#include "../asi/asi_v2.h"
#include "../runtime/q4k.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));  \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static float max_abs_diff(const float *a, const float *b, size_t n)
{
    float m = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

int main(int argc, char **argv)
{
    const char *asi_path = (argc > 1)
        ? argv[1]
        : "/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi";

    char err[256] = {0};
    AsiV2Cartridge cart;
    CHECK(asi_v2_open(asi_path, &cart, err, sizeof(err)) == 0, err[0] ? err : "asi_v2_open failed");
    const AsiV2TensorEntry *tok_embd = asi_v2_find_tensor(&cart, "token_embd.weight");
    CHECK(tok_embd != NULL, "missing token_embd.weight");

    uint32_t H = cart.config.hidden_size;
    uint32_t V = cart.config.vocab_size;
    int is_repacked = (tok_embd->layout_flags & ASI_TENSOR_LAYOUT_AVX2_REPACK) ? 1 : 0;
    size_t embd_rb = lila_quant_row_bytes(tok_embd->quant_type, (int)H, is_repacked);
    CHECK(embd_rb > 0u, "bad token_embd row bytes");

    const int32_t prompt_toks[7] = {248045, 872, 198, 9707, 11, 1879, 0};
    const int32_t next_tok = 198;
    float *prompt_embds = (float *)calloc(7u * H, sizeof(float));
    float *next_embd = (float *)calloc(H, sizeof(float));
    CHECK(prompt_embds && next_embd, "alloc embds");

    for (uint32_t i = 0; i < 7u; i++) {
        lila_dequant_row(prompt_embds + (size_t)i * H,
                         cart.weights_data + tok_embd->data_offset + (size_t)prompt_toks[i] * embd_rb,
                         (int)H, tok_embd->quant_type, is_repacked);
    }
    lila_dequant_row(next_embd,
                     cart.weights_data + tok_embd->data_offset + (size_t)next_tok * embd_rb,
                     (int)H, tok_embd->quant_type, is_repacked);
    asi_v2_close(&cart);

    LilaAsiModel *model = lila_asi_open(asi_path, err, sizeof(err));
    CHECK(model != NULL, err[0] ? err : "lila_asi_open failed");

    setenv("LILA_ASI_MODE", "exact", 1);
    LilaAsiSession *sessA = lila_asi_session_create(model, 512u, 1u, err, sizeof(err));
    LilaAsiSession *sessB = lila_asi_session_create(model, 512u, 1u, err, sizeof(err));
    LilaAsiSession *sessC = lila_asi_session_create(model, 512u, 1u, err, sizeof(err));
    LilaAsiSession *sessD = lila_asi_session_create(model, 512u, 1u, err, sizeof(err));
    CHECK(sessA && sessB && sessC && sessD, "session create failed");

    float *logitsA = (float *)calloc(V, sizeof(float));
    float *logitsB = (float *)calloc(V, sizeof(float));
    float *logitsC = (float *)calloc(V, sizeof(float));
    float *logitsD = (float *)calloc(V, sizeof(float));
    CHECK(logitsA && logitsB && logitsC && logitsD, "alloc logits");

    /* 1. Stage B identity parity (batch n=7): eval_batch vs eval_embd(mrope=NULL) */
    CHECK(lila_asi_eval_batch(sessA, prompt_toks, 7u, 0u, logitsA) == 0, "eval_batch sessA failed");
    CHECK(lila_asi_eval_embd(sessB, prompt_embds, 7u, 0u, NULL, NULL,
                             LILA_ASI_MROPE_INTERLEAVED, 0u, NULL, logitsB) == 0,
          "eval_embd NULL mrope sessB failed");
    float d_null = max_abs_diff(logitsA, logitsB, V);
    printf("PASS: Stage B batch parity (mrope=NULL) max_abs_diff = %.8e\n", d_null);
    CHECK(d_null <= 1e-5f, "Stage B batch parity (mrope=NULL) > 1e-5");

    /* 2. Uniform 3D M-RoPE {i, i, i} with INTERLEAVED and CHUNKED */
    uint32_t uni_pos[7 * 3];
    for (uint32_t i = 0; i < 7u; i++) {
        uni_pos[i * 3u + 0u] = i;
        uni_pos[i * 3u + 1u] = i;
        uni_pos[i * 3u + 2u] = i;
    }
    CHECK(lila_asi_eval_embd(sessC, prompt_embds, 7u, 0u, uni_pos, NULL,
                             LILA_ASI_MROPE_INTERLEAVED, 0u, NULL, logitsC) == 0,
          "eval_embd uniform interleaved failed");
    float d_uni_i = max_abs_diff(logitsA, logitsC, V);
    CHECK(lila_asi_eval_embd(sessD, prompt_embds, 7u, 0u, uni_pos, NULL,
                             LILA_ASI_MROPE_CHUNKED, 0u, NULL, logitsD) == 0,
          "eval_embd uniform chunked failed");
    float d_uni_c = max_abs_diff(logitsA, logitsD, V);
    printf("PASS: Uniform 3D M-RoPE parity interleaved=%.8e chunked=%.8e\n", d_uni_i, d_uni_c);
    CHECK(d_uni_i <= 1e-5f && d_uni_c <= 1e-5f, "Uniform 3D M-RoPE parity > 1e-5");

    /* 3. Stage B single-token continuation at pos=7 */
    CHECK(lila_asi_eval_token(sessA, next_tok, 7u, logitsA) == 0, "eval_token pos=7 failed");
    CHECK(lila_asi_eval_embd(sessB, next_embd, 1u, 7u, NULL, NULL,
                             LILA_ASI_MROPE_INTERLEAVED, 0u, NULL, logitsB) == 0,
          "eval_embd n=1 pos=7 failed");
    float d_tok1 = max_abs_diff(logitsA, logitsB, V);
    int32_t argA = lila_asi_sample(logitsA, V, 0.0f, 0u, 1.0f, NULL);
    int32_t argB = lila_asi_sample(logitsB, V, 0.0f, 0u, 1.0f, NULL);
    printf("PASS: Single-token n=1 parity max_abs_diff=%.8e argmax=%d/%d\n", d_tok1, argA, argB);
    CHECK(d_tok1 <= 1e-4f && argA == argB, "Single-token continuation parity failed");

    /* 4. 3D M-RoPE grid construction, delta tracking, spatial sensitivity, and reset */
    uint32_t grid_thw[3] = {1u, 7u, 7u};
    uint32_t pos3d[49 * 3];
    uint32_t next_p = lila_asi_build_mrope_grid(6u, grid_thw, pos3d, 49u * 3u);
    CHECK(next_p == 13u, "next_rope_pos for start=6, (1,7,7) must be 13");
    CHECK(pos3d[0] == 6u && pos3d[1] == 6u && pos3d[2] == 6u, "first 3D coord mismatch");
    CHECK(pos3d[48 * 3 + 0] == 6u && pos3d[48 * 3 + 1] == 12u && pos3d[48 * 3 + 2] == 12u,
          "last 3D coord mismatch");

    float *vis_embds = (float *)calloc(49u * H, sizeof(float));
    uint32_t uni_vis[49 * 3];
    CHECK(vis_embds != NULL, "alloc vis_embds");
    for (uint32_t i = 0; i < 49u; i++) {
        memcpy(vis_embds + (size_t)i * H, prompt_embds + (size_t)(i % 7u) * H, (size_t)H * sizeof(float));
        uni_vis[i * 3u + 0u] = 6u + i;
        uni_vis[i * 3u + 1u] = 6u + i;
        uni_vis[i * 3u + 2u] = 6u + i;
    }

    lila_asi_session_reset(sessA);
    lila_asi_session_reset(sessB);
    CHECK(lila_asi_eval_batch(sessA, prompt_toks, 6u, 0u, logitsA) == 0, "prefix A failed");
    CHECK(lila_asi_eval_batch(sessB, prompt_toks, 6u, 0u, logitsB) == 0, "prefix B failed");

    CHECK(lila_asi_eval_embd(sessA, vis_embds, 49u, 6u, pos3d, NULL,
                             LILA_ASI_MROPE_INTERLEAVED, next_p, NULL, NULL) == 0,
          "3D M-RoPE forward_embd failed");
    CHECK(lila_asi_session_get_rope_delta(sessA) == -42, "rope_pos_delta must be 13 - 55 = -42");

    CHECK(lila_asi_eval_embd(sessB, vis_embds, 49u, 6u, uni_vis, NULL,
                             LILA_ASI_MROPE_INTERLEAVED, 0u, NULL, NULL) == 0,
          "uniform 1D forward_embd failed");

    /* Compare subsequent text token logits at kv_pos=55 */
    CHECK(lila_asi_eval_token(sessA, next_tok, 55u, logitsA) == 0, "eval_token after M-RoPE failed");
    CHECK(lila_asi_eval_token(sessB, next_tok, 55u, logitsB) == 0, "eval_token after 1D failed");
    float d_spatial = max_abs_diff(logitsA, logitsB, V);
    printf("PASS: 3D M-RoPE spatial sensitivity max_abs_diff=%.8e delta=%lld\n",
           d_spatial, (long long)lila_asi_session_get_rope_delta(sessA));
    CHECK(d_spatial > 1e-4f, "3D M-RoPE produced identical logits to 1D RoPE (IMROPE inactive?)");

    lila_asi_session_reset(sessA);
    CHECK(lila_asi_session_get_rope_delta(sessA) == 0, "reset must clear rope_pos_delta to 0");

    /* 5. Fail-closed NaN, out-of-bounds, and cancellation checks */
    float nan_embd[1024];
    memcpy(nan_embd, next_embd, (size_t)H * sizeof(float));
    nan_embd[17] = NAN;
    CHECK(lila_asi_eval_embd(sessA, nan_embd, 1u, 0u, NULL, NULL,
                             LILA_ASI_MROPE_INTERLEAVED, 0u, NULL, logitsA) < 0,
          "NaN embedding must be rejected");
    CHECK(lila_asi_eval_embd(sessA, next_embd, 1u, 512u, NULL, NULL,
                             LILA_ASI_MROPE_INTERLEAVED, 0u, NULL, logitsA) < 0,
          "out-of-bounds kv_pos must be rejected");

    lila_asi_session_set_rope_delta(sessA, -7);
    volatile int cancel_now = 1;
    CHECK(lila_asi_eval_embd(sessA, prompt_embds, 2u, 0u, NULL, NULL,
                             LILA_ASI_MROPE_INTERLEAVED, 10u, &cancel_now, logitsA) == -2,
          "pre-cancelled eval_embd must return -2");
    CHECK(lila_asi_session_get_rope_delta(sessA) == -7,
          "cancelled eval_embd must not mutate rope_pos_delta");
    printf("PASS: fail-closed NaN, OOB, and cancellation checks passed\n");

    free(vis_embds);
    free(logitsD);
    free(logitsC);
    free(logitsB);
    free(logitsA);
    free(next_embd);
    free(prompt_embds);
    lila_asi_session_free(sessD);
    lila_asi_session_free(sessC);
    lila_asi_session_free(sessB);
    lila_asi_session_free(sessA);
    lila_asi_close(model);
    printf("ALL V6 C11 MULTIMODAL DECODER TESTS PASSED\n");
    return 0;
}
