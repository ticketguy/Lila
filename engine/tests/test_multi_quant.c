#include "q4k.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t g_seed = 0x12345678u;

static uint32_t next_u32(void) {
    g_seed = g_seed * 1664525u + 1013904223u;
    return g_seed;
}

static float ref_dot(const float *a, const float *b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += (double)a[i] * (double)b[i];
    return (float)s;
}

static void fill_f32(float *dst, int n, float scale) {
    for (int i = 0; i < n; ++i) {
        int v = (int)(next_u32() % 201u) - 100;
        dst[i] = (float)v * scale;
    }
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return (uint16_t)(u >> 16);
}

static void encode_q4_0(uint8_t *dst, const float *src, int cols, float *deq_ref) {
    (void)src;
    int n_blocks = (cols + 31) / 32;
    for (int b = 0; b < n_blocks; ++b) {
        uint8_t *blk = dst + (size_t)b * Q4_0_BLOCK_SIZE;
        uint16_t d_raw = fp32_to_fp16(0.25f);
        memcpy(blk, &d_raw, 2);
        float d = fp16_to_fp32(d_raw);
        for (int j = 0; j < 16; ++j) {
            uint8_t lo = (uint8_t)((b * 3 + j) & 0x0F);
            uint8_t hi = (uint8_t)((b * 5 + j + 4) & 0x0F);
            blk[2 + j] = (uint8_t)(lo | (hi << 4));
            if (b * 32 + j < cols) deq_ref[b * 32 + j] = d * (float)((int)lo - 8);
            if (b * 32 + j + 16 < cols) deq_ref[b * 32 + j + 16] = d * (float)((int)hi - 8);
        }
    }
}

static void encode_q8_0(uint8_t *dst, const float *src, int cols, float *deq_ref) {
    (void)src;
    int n_blocks = (cols + 31) / 32;
    for (int b = 0; b < n_blocks; ++b) {
        uint8_t *blk = dst + (size_t)b * Q8_0_BLOCK_SIZE;
        uint16_t d_raw = fp32_to_fp16(0.125f);
        memcpy(blk, &d_raw, 2);
        float d = fp16_to_fp32(d_raw);
        int8_t *qs = (int8_t *)(blk + 2);
        for (int j = 0; j < 32; ++j) {
            int q = ((int)(next_u32() % 255u)) - 127;
            qs[j] = (int8_t)q;
            if (b * 32 + j < cols) deq_ref[b * 32 + j] = d * (float)q;
        }
    }
}

static void encode_q4_k(uint8_t *dst, int cols, float *deq_ref) {
    int n_blocks = (cols + 255) / 256;
    for (int b = 0; b < n_blocks; ++b) {
        uint8_t *blk = dst + (size_t)b * Q4_K_BLOCK_SIZE;
        uint16_t d_raw = fp32_to_fp16(0.03125f);
        uint16_t m_raw = fp32_to_fp16(0.015625f);
        memcpy(blk, &d_raw, 2);
        memcpy(blk + 2, &m_raw, 2);
        for (int s = 0; s < 12; ++s) blk[4 + s] = (uint8_t)((s * 7 + 3) & 0xFF);
        for (int q = 0; q < 128; ++q) blk[16 + q] = (uint8_t)((next_u32() ^ (uint32_t)q) & 0xFF);
        float tmp[QK_K];
        dequant_q4k_block(tmp, blk);
        int base = b * QK_K;
        int n = cols - base;
        if (n > QK_K) n = QK_K;
        memcpy(deq_ref + base, tmp, (size_t)n * sizeof(float));
    }
}

static void encode_q5_k_with_ref(uint8_t *dst, int cols, float *deq_ref) {
    int n_blocks = (cols + 255) / 256;
    for (int b = 0; b < n_blocks; ++b) {
        uint8_t *blk = dst + (size_t)b * Q5_K_BLOCK_SIZE;
        uint16_t d_raw = fp32_to_fp16(0.125f);
        uint16_t m_raw = fp32_to_fp16(0.0625f);
        memcpy(blk, &d_raw, 2);
        memcpy(blk + 2, &m_raw, 2);
        float d = fp16_to_fp32(d_raw);
        float dmin = fp16_to_fp32(m_raw);
        uint8_t *sc_p = blk + 4;
        uint8_t *qh = blk + 16;
        uint8_t *ql = blk + 48;
        for (int s = 0; s < 12; ++s) sc_p[s] = (uint8_t)((s * 13 + 5) & 0xFF);
        for (int q = 0; q < 32; ++q) qh[q] = (uint8_t)((q * 29 + b) & 0xFF); /* exercises all 8 bit planes */
        for (int q = 0; q < 128; ++q) ql[q] = (uint8_t)((next_u32() + (uint32_t)q) & 0xFF);

        /* Independent scalar reference decode */
        float tmp[QK_K];
        int is = 0;
        const uint8_t *ql_p = ql;
        uint8_t u1 = 1u, u2 = 2u;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc1, mn1, sc2, mn2;
            get_scale_min_k4(is + 0, sc_p, &sc1, &mn1);
            get_scale_min_k4(is + 1, sc_p, &sc2, &mn2);
            for (int l = 0; l < 32; ++l) {
                int v1 = (ql_p[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0);
                int v2 = (ql_p[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                tmp[j + l] = d * (float)sc1 * (float)v1 - dmin * (float)mn1;
                tmp[j + 32 + l] = d * (float)sc2 * (float)v2 - dmin * (float)mn2;
            }
            ql_p += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
        int base = b * QK_K;
        int n = cols - base;
        if (n > QK_K) n = QK_K;
        memcpy(deq_ref + base, tmp, (size_t)n * sizeof(float));
    }
}

static void encode_q6_k(uint8_t *dst, int cols, float *deq_ref) {
    int n_blocks = (cols + 255) / 256;
    for (int b = 0; b < n_blocks; ++b) {
        uint8_t *blk = dst + (size_t)b * Q6_K_BLOCK_SIZE;
        for (int q = 0; q < 128; ++q) blk[q] = (uint8_t)(next_u32() & 0xFF);
        for (int q = 0; q < 64; ++q) blk[128 + q] = (uint8_t)(next_u32() & 0xFF);
        for (int s = 0; s < 16; ++s) ((int8_t *)(blk + 192))[s] = (int8_t)((s % 15) - 7);
        uint16_t d_raw = fp32_to_fp16(0.0625f);
        memcpy(blk + 208, &d_raw, 2);
        float tmp[QK_K];
        dequant_q6k_block(tmp, blk);
        int base = b * QK_K;
        int n = cols - base;
        if (n > QK_K) n = QK_K;
        memcpy(deq_ref + base, tmp, (size_t)n * sizeof(float));
    }
}

static int test_quant_kind(uint32_t qtype, const char *name, int rows, int cols, int n_tokens) {
    if (!lila_quant_is_supported(qtype)) {
        fprintf(stderr, "FAIL: %s (%u) not reported supported\n", name, qtype);
        return 1;
    }
    size_t rb = lila_quant_row_bytes(qtype, cols, 0);
    if (rb == 0) {
        fprintf(stderr, "FAIL: %s row_bytes == 0\n", name);
        return 1;
    }

    uint8_t *w = (uint8_t *)malloc((size_t)rows * rb);
    float *w_ref = (float *)malloc((size_t)rows * (size_t)cols * sizeof(float));
    float *x_all = (float *)malloc((size_t)n_tokens * (size_t)cols * sizeof(float));
    float *deq_out = (float *)malloc((size_t)cols * sizeof(float));
    float *batch_out = (float *)calloc((size_t)n_tokens * (size_t)rows, sizeof(float));
    fill_f32(x_all, n_tokens * cols, 0.05f);

    for (int r = 0; r < rows; ++r) {
        uint8_t *row_p = w + (size_t)r * rb;
        float *ref_p = w_ref + (size_t)r * (size_t)cols;
        if (qtype == 0u) {
            fill_f32(ref_p, cols, 0.03f);
            memcpy(row_p, ref_p, (size_t)cols * sizeof(float));
        } else if (qtype == 1u) {
            fill_f32(ref_p, cols, 0.03f);
            for (int c = 0; c < cols; ++c) {
                uint16_t h = fp32_to_fp16(ref_p[c]);
                memcpy(row_p + (size_t)c * 2u, &h, 2u);
                ref_p[c] = fp16_to_fp32(h);
            }
        } else if (qtype == 30u) {
            fill_f32(ref_p, cols, 0.03f);
            for (int c = 0; c < cols; ++c) {
                uint16_t b16 = f32_to_bf16(ref_p[c]);
                memcpy(row_p + (size_t)c * 2u, &b16, 2u);
                ref_p[c] = bf16_to_fp32(b16);
            }
        } else if (qtype == 2u) {
            encode_q4_0(row_p, x_all, cols, ref_p);
        } else if (qtype == 8u) {
            encode_q8_0(row_p, x_all, cols, ref_p);
        } else if (qtype == 12u) {
            encode_q4_k(row_p, cols, ref_p);
        } else if (qtype == 13u) {
            encode_q5_k_with_ref(row_p, cols, ref_p);
        } else if (qtype == 14u) {
            encode_q6_k(row_p, cols, ref_p);
        }
    }

    float max_deq_err = 0.0f;
    float max_dot_err = 0.0f;
    float max_batch_err = 0.0f;

    lila_quant_matmul_batch_fp32_range(w, x_all, cols, batch_out, n_tokens, rows, 0, rows, cols, qtype, 0);

    for (int r = 0; r < rows; ++r) {
        const uint8_t *row_p = w + (size_t)r * rb;
        const float *ref_p = w_ref + (size_t)r * (size_t)cols;
        memset(deq_out, 0, (size_t)cols * sizeof(float));
        lila_dequant_row(deq_out, row_p, cols, qtype, 0);
        for (int c = 0; c < cols; ++c) {
            float err = fabsf(deq_out[c] - ref_p[c]);
            if (err > max_deq_err) max_deq_err = err;
        }
        for (int t = 0; t < n_tokens; ++t) {
            const float *xt = x_all + (size_t)t * (size_t)cols;
            float got_dot = lila_quant_dot_fp32(row_p, xt, cols, qtype, 0);
            float got_bat = batch_out[(size_t)t * (size_t)rows + (size_t)r];
            float expected = ref_dot(ref_p, xt, cols);
            float e1 = fabsf(got_dot - expected);
            float e2 = fabsf(got_bat - expected);
            if (e1 > max_dot_err) max_dot_err = e1;
            if (e2 > max_batch_err) max_batch_err = e2;
        }
    }

    free(w);
    free(w_ref);
    free(x_all);
    free(deq_out);
    free(batch_out);

    printf("  %-5s (cols=%3d): max_deq_err=%.2e max_dot_err=%.2e max_batch_err=%.2e\n",
           name, cols, max_deq_err, max_dot_err, max_batch_err);
    if (max_deq_err > 1e-5f || max_dot_err > 1e-3f || max_batch_err > 1e-3f) {
        fprintf(stderr, "FAIL: %s error exceeded tolerance\n", name);
        return 1;
    }
    return 0;
}

int main(void) {
    int fails = 0;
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
    printf("Testing all 8 ASI quantization types (rows=6, n_tokens=5)...\n");
    for (size_t i = 0; i < sizeof(types) / sizeof(types[0]); ++i) {
        fails += test_quant_kind(types[i].qt, types[i].name, 6, 256, 5);
        if (types[i].qt < 10u || types[i].qt == 30u) {
            fails += test_quant_kind(types[i].qt, types[i].name, 4, 96, 3);
        }
    }
    if (lila_quant_is_supported(99u) != 0) {
        fprintf(stderr, "FAIL: unsupported type 99 reported supported\n");
        fails++;
    }
    printf("multi_quant: %s\n", fails ? "FAILED" : "ALL PASSED");
    return fails ? 1 : 0;
}
