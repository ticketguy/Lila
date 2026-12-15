#define _GNU_SOURCE
#include "asi_grammar_sparse.h"
#include "lila_lm_head_candidate.h"
#include "q4k.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t g_seed = 0x51E7E005u;

static uint32_t next_u32(void) {
    g_seed = g_seed * 1664525u + 1013904223u;
    return g_seed;
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return (uint16_t)(u >> 16);
}

static void fill_weights(uint32_t qtype, uint8_t *w, float *w_ref, uint32_t V, uint32_t H) {
    size_t rb = lila_quant_row_bytes(qtype, (int)H, 0);
    for (uint32_t r = 0; r < V; ++r) {
        uint8_t *rp = w + (size_t)r * rb;
        float *ref_p = w_ref + (size_t)r * (size_t)H;
        /* Boost row (r == 37) slightly so there is a strong deterministic top-1 winner. */
        float boost = (r == 37u) ? 2.5f : 1.0f;
        if (qtype == 0u) {
            for (uint32_t c = 0; c < H; ++c) {
                float val = boost * ((float)((int)(next_u32() % 21u) - 10) * 0.01f);
                if (r == 37u) val = (c % 2u == 0u) ? 0.08f : -0.08f;
                ref_p[c] = val;
            }
            memcpy(rp, ref_p, (size_t)H * sizeof(float));
        } else if (qtype == 1u) {
            for (uint32_t c = 0; c < H; ++c) {
                float val = boost * ((float)((int)(next_u32() % 21u) - 10) * 0.01f);
                if (r == 37u) val = (c % 2u == 0u) ? 0.08f : -0.08f;
                uint16_t h = fp32_to_fp16(val);
                memcpy(rp + (size_t)c * 2u, &h, 2u);
                ref_p[c] = fp16_to_fp32(h);
            }
        } else if (qtype == 30u) {
            for (uint32_t c = 0; c < H; ++c) {
                float val = boost * ((float)((int)(next_u32() % 21u) - 10) * 0.01f);
                if (r == 37u) val = (c % 2u == 0u) ? 0.08f : -0.08f;
                uint16_t b16 = f32_to_bf16(val);
                memcpy(rp + (size_t)c * 2u, &b16, 2u);
                ref_p[c] = bf16_to_fp32(b16);
            }
        } else if (qtype == 2u) {
            int nb = (int)H / 32;
            uint16_t d_raw = fp32_to_fp16(r == 37u ? 0.04f : 0.02f);
            for (int b = 0; b < nb; ++b) {
                uint8_t *blk = rp + (size_t)b * Q4_0_BLOCK_SIZE;
                memcpy(blk, &d_raw, 2u);
                for (int j = 0; j < 16; ++j) {
                    if (r == 37u) {
                        blk[2u + j] = (uint8_t)((15u) | (1u << 4));
                    } else {
                        blk[2u + j] = (uint8_t)((next_u32() & 0x0Fu) | ((next_u32() & 0x0Fu) << 4));
                    }
                }
            }
            lila_dequant_row(ref_p, rp, (int)H, qtype, 0);
        } else if (qtype == 8u) {
            int nb = (int)H / 32;
            uint16_t d_raw = fp32_to_fp16(0.01f);
            for (int b = 0; b < nb; ++b) {
                uint8_t *blk = rp + (size_t)b * Q8_0_BLOCK_SIZE;
                memcpy(blk, &d_raw, 2u);
                int8_t *qs = (int8_t *)(blk + 2u);
                for (int j = 0; j < 32; ++j) {
                    if (r == 37u) qs[j] = (int8_t)((j % 2 == 0) ? 16 : -16);
                    else qs[j] = (int8_t)(((int)(next_u32() % 21u)) - 10);
                }
            }
            lila_dequant_row(ref_p, rp, (int)H, qtype, 0);
        } else if (qtype == 12u) {
            int nb = (int)H / QK_K;
            uint16_t d_raw = fp32_to_fp16(0.01f);
            uint16_t m_raw = fp32_to_fp16(0.005f);
            for (int b = 0; b < nb; ++b) {
                uint8_t *blk = rp + (size_t)b * Q4_K_BLOCK_SIZE;
                memcpy(blk, &d_raw, 2u);
                memcpy(blk + 2u, &m_raw, 2u);
                for (int s = 0; s < 12; ++s) blk[4u + s] = (r == 37u) ? 4u : (uint8_t)((s + 1) & 3);
                for (int q = 0; q < 128; ++q) {
                    blk[16u + q] = (r == 37u) ? (uint8_t)(0xF0u) : (uint8_t)(next_u32() & 0xFFu);
                }
            }
            lila_dequant_row(ref_p, rp, (int)H, qtype, 0);
        } else if (qtype == 13u) {
            int nb = (int)H / QK_K;
            uint16_t d_raw = fp32_to_fp16(0.01f);
            uint16_t m_raw = fp32_to_fp16(0.005f);
            for (int b = 0; b < nb; ++b) {
                uint8_t *blk = rp + (size_t)b * Q5_K_BLOCK_SIZE;
                memcpy(blk, &d_raw, 2u);
                memcpy(blk + 2u, &m_raw, 2u);
                for (int s = 0; s < 12; ++s) blk[4u + s] = (r == 37u) ? 4u : (uint8_t)((s + 1) & 3);
                for (int q = 0; q < 32; ++q) blk[16u + q] = (r == 37u) ? 0xFFu : (uint8_t)(next_u32() & 0xFFu);
                for (int q = 0; q < 128; ++q) blk[48u + q] = (r == 37u) ? 0xF0u : (uint8_t)(next_u32() & 0xFFu);
            }
            lila_dequant_row(ref_p, rp, (int)H, qtype, 0);
        } else if (qtype == 14u) {
            int nb = (int)H / QK_K;
            uint16_t d_raw = fp32_to_fp16(0.01f);
            for (int b = 0; b < nb; ++b) {
                uint8_t *blk = rp + (size_t)b * Q6_K_BLOCK_SIZE;
                for (int q = 0; q < 128; ++q) blk[q] = (r == 37u) ? 0xAAu : (uint8_t)(next_u32() & 0xFFu);
                for (int q = 0; q < 64; ++q) blk[128u + q] = (r == 37u) ? 0x55u : (uint8_t)(next_u32() & 0xFFu);
                for (int s = 0; s < 16; ++s) ((int8_t *)(blk + 192u))[s] = (r == 37u) ? 4 : (int8_t)((s % 3) - 1);
                memcpy(blk + 208u, &d_raw, 2u);
            }
            lila_dequant_row(ref_p, rp, (int)H, qtype, 0);
        }
    }
}

static uint32_t argmax_f32(const float *v, uint32_t n) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < n; ++i) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

static int run_quant_case(uint32_t qtype, const char *name) {
    const uint32_t H = 1024u;
    const uint32_t V = 256u;
    const uint32_t K = 64u;
    size_t rb = lila_quant_row_bytes(qtype, (int)H, 0);
    if (rb == 0u) return 1;

    uint8_t *w = (uint8_t *)malloc((size_t)V * rb);
    float *w_ref = (float *)malloc((size_t)V * H * sizeof(float));
    float *out_norm = (float *)malloc(H * sizeof(float));
    float *x_spec = (float *)malloc(3u * H * sizeof(float));
    float *exact0 = (float *)malloc(V * sizeof(float));
    float *sieve0 = (float *)malloc(V * sizeof(float));
    float *spec_exact = (float *)malloc(3u * V * sizeof(float));
    float *spec_sieve = (float *)malloc(3u * V * sizeof(float));
    float *sparse_out = (float *)malloc(V * sizeof(float));

    fill_weights(qtype, w, w_ref, V, H);
    for (uint32_t i = 0; i < H; ++i) out_norm[i] = 1.0f;
    for (uint32_t b = 0; b < 3u; ++b) {
        for (uint32_t i = 0; i < H; ++i) {
            if (qtype == 2u) {
                /* Q4_0 pattern: lo (0..15) is positive +7, hi (16..31) is negative -7 */
                x_spec[b * H + i] = ((i % 32u) < 16u) ? 0.2f : -0.2f;
            } else {
                x_spec[b * H + i] = (i % 2u == 0u) ? (0.2f + 0.02f * b) : -(0.2f + 0.02f * b);
            }
        }
    }

    int fails = 0;
    if (asi_grammar_full_lm_head_quant(w, qtype, 0, V, H, x_spec, exact0, 1, NULL, NULL) != 0) {
        fprintf(stderr, "FAIL: %s full_lm_head_quant failed\n", name);
        fails++;
    }
    for (uint32_t b = 0; b < 3u; ++b) {
        if (asi_grammar_full_lm_head_quant(w, qtype, 0, V, H, x_spec + b * H, spec_exact + b * V, 1, NULL, NULL) != 0) {
            fails++;
        }
    }

    const LilaLhcMode modes[2] = { LILA_LHC_MODE_1BIT_1024, LILA_LHC_MODE_2BIT_1024 };
    for (int mi = 0; mi < 2; ++mi) {
        LilaLhcIndex *idx = lila_lhc_build_quant(modes[mi], w, qtype, 0, V, H, out_norm);
        if (!idx) {
            fprintf(stderr, "FAIL: %s lila_lhc_build_quant(%s) returned NULL\n", name, lila_lhc_mode_name(modes[mi]));
            fails++;
            continue;
        }
        if (lila_lhc_quant_type(idx) != qtype || lila_lhc_is_repacked(idx) != 0) {
            fprintf(stderr, "FAIL: %s accessor mismatch\n", name);
            fails++;
        }
        LilaLhcInfo info;
        if (lila_lhc_get_info(idx, &info) != 0 || info.exact_q6k_bytes != (size_t)V * rb) {
            fprintf(stderr, "FAIL: %s info bytes mismatch\n", name);
            fails++;
        }
        LilaLhcWorkspace *ws = lila_lhc_workspace_create(V, K, 1u, 3u);
        if (!ws) {
            lila_lhc_free(idx);
            fails++;
            continue;
        }

        if (lila_lhc_forward_pool(idx, ws, NULL, NULL, w, x_spec, sieve0, 0) != 0) {
            fprintf(stderr, "FAIL: %s lila_lhc_forward_pool failed\n", name);
            fails++;
        }
        uint32_t top_exact = argmax_f32(exact0, V);
        uint32_t top_sieve = argmax_f32(sieve0, V);
        if (top_exact != top_sieve) {
            fprintf(stderr, "FAIL: %s (%s) top1 mismatch exact=%u (%.4f) vs sieve=%u (%.4f)\n",
                    name, lila_lhc_mode_name(modes[mi]), top_exact, exact0[top_exact], top_sieve, sieve0[top_sieve]);
            fails++;
        }
        if (fabsf(sieve0[top_sieve] - exact0[top_sieve]) > 5e-2f) {
            fprintf(stderr, "FAIL: %s (%s) winner logit diff too large: %.5f vs %.5f\n",
                    name, lila_lhc_mode_name(modes[mi]), sieve0[top_sieve], exact0[top_sieve]);
            fails++;
        }

        /* Speculative 3-lane Sieve check */
        if (lila_lhc_forward_spec_pool(idx, ws, NULL, NULL, w, x_spec, NULL, 3u,
                                       spec_sieve, spec_sieve + V, 0) != 0) {
            fprintf(stderr, "FAIL: %s lila_lhc_forward_spec_pool failed\n", name);
            fails++;
        }
        for (uint32_t b = 0; b < 3u; ++b) {
            uint32_t te = argmax_f32(spec_exact + b * V, V);
            uint32_t ts = argmax_f32(spec_sieve + b * V, V);
            if (te != ts) {
                fprintf(stderr, "FAIL: %s (%s) spec lane %u top1 mismatch exact=%u vs sieve=%u\n",
                        name, lila_lhc_mode_name(modes[mi]), b, te, ts);
                fails++;
            }
        }

        lila_lhc_workspace_free(ws);
        lila_lhc_free(idx);
    }

    /* Grammar-aware sparse LM-head check */
    int32_t legal[16];
    for (int i = 0; i < 16; ++i) legal[i] = i * 16 + 5;
    legal[2] = 37;
    if (asi_grammar_sparse_lm_head_quant(w, qtype, 0, V, H, x_spec, legal, 16u, sparse_out, 0, NULL, NULL) != 0) {
        fprintf(stderr, "FAIL: %s sparse_lm_head_quant failed\n", name);
        fails++;
    }
    for (int i = 0; i < 16; ++i) {
        int id = legal[i];
        if (fabsf(sparse_out[id] - exact0[id]) > 5e-2f) {
            fprintf(stderr, "FAIL: %s sparse legal[%d] diff=%.5f vs exact=%.5f\n",
                    name, id, sparse_out[id], exact0[id]);
            fails++;
        }
    }
    if (sparse_out[0] > -1e20f || sparse_out[1] > -1e20f) {
        fprintf(stderr, "FAIL: %s illegal IDs not masked\n", name);
        fails++;
    }

    printf("  %-5s: Sieve(1bit+2bit), Spec(B=3), Sparse(E05) OK (top1=%u)\n", name, argmax_f32(exact0, V));

    free(w);
    free(w_ref);
    free(out_norm);
    free(x_spec);
    free(exact0);
    free(sieve0);
    free(spec_exact);
    free(spec_sieve);
    free(sparse_out);
    return fails;
}

int main(void) {
    const struct { uint32_t qt; const char *name; } types[] = {
        {0u, "F32"},
        {1u, "F16"},
        {2u, "Q4_0"},
        {8u, "Q8_0"},
        {12u, "Q4_K"},
        {13u, "Q5_K"},
        {14u, "Q6_K"},
        {30u, "BF16"},
    };
    int fails = 0;
    printf("Testing Universal Sieve + E05 Sparse LM-Head across all 8 quant types (H=1024, V=256)...\n");
    for (size_t i = 0; i < sizeof(types) / sizeof(types[0]); ++i) {
        fails += run_quant_case(types[i].qt, types[i].name);
    }
    printf("sieve_e05_multi_quant: %s\n", fails ? "FAILED" : "ALL PASSED");
    return fails ? 1 : 0;
}
