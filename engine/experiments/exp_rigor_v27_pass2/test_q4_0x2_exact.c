#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fix_08b/asi/asi_cpu.h"
#include "fix_08b/runtime/q4k.h"

static uint32_t xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static float randf(uint32_t *s, float scale) {
    uint32_t r = xorshift32(s);
    return ((float)(r & 0xFFFFu) / 32768.0f - 1.0f) * scale;
}

static uint16_t f32_to_f16_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

int main(void) {
    uint32_t seed = 0x12345678u;
    const int rows = 8;
    const int cols = 1024;
    const int n_blk = cols / 64;
    const int n_q40_blk = cols / 32;

    uint8_t *w_q40 = (uint8_t *)malloc((size_t)rows * (size_t)n_q40_blk * 18u);
    uint8_t *w_x2  = (uint8_t *)malloc((size_t)rows * (size_t)n_blk * Q4_0X2_BLOCK_SIZE);

    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < n_blk; ++b) {
            uint8_t *b0 = w_q40 + ((size_t)r * n_q40_blk + (size_t)(2 * b + 0)) * 18u;
            uint8_t *b1 = w_q40 + ((size_t)r * n_q40_blk + (size_t)(2 * b + 1)) * 18u;
            uint16_t d0 = f32_to_f16_bits(randf(&seed, 0.25f));
            uint16_t d1 = f32_to_f16_bits(randf(&seed, 0.25f));
            memcpy(b0, &d0, 2);
            memcpy(b1, &d1, 2);
            for (int j = 0; j < 16; ++j) {
                b0[2 + j] = (uint8_t)(xorshift32(&seed) & 0xFFu);
                b1[2 + j] = (uint8_t)(xorshift32(&seed) & 0xFFu);
            }
            uint8_t *dst = w_x2 + ((size_t)r * n_blk + (size_t)b) * Q4_0X2_BLOCK_SIZE;
            memcpy(dst + 0, b0, 2);
            memcpy(dst + 2, b1, 2);
            memcpy(dst + 4, b0 + 2, 16);
            memcpy(dst + 20, b1 + 2, 16);
        }
    }

    float max_dequant_diff = 0.0f;
    float f_q40[1024], f_x2[1024];
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < n_blk; ++b) {
            dequant_q4_0_block(f_q40 + b * 64 + 0,  w_q40 + ((size_t)r * n_q40_blk + 2 * b + 0) * 18u);
            dequant_q4_0_block(f_q40 + b * 64 + 32, w_q40 + ((size_t)r * n_q40_blk + 2 * b + 1) * 18u);
            dequant_q4_0x2_block(f_x2 + b * 64, w_x2 + ((size_t)r * n_blk + b) * Q4_0X2_BLOCK_SIZE);
        }
        for (int c = 0; c < cols; ++c) {
            float d = fabsf(f_q40[c] - f_x2[c]);
            if (d > max_dequant_diff) max_dequant_diff = d;
        }
    }

    float x[3][1024], nw[1024], x_norm[1024];
    for (int c = 0; c < cols; ++c) {
        nw[c] = 0.5f + fabsf(randf(&seed, 1.0f));
        for (int t = 0; t < 3; ++t) x[t][c] = randf(&seed, 2.0f);
    }

    /* Test fused RMSNorm + Q8_32x2 vs scalar rmsnorm + quantize_vec_q8_32x2 */
    LilaQ8_32x2Block *qx_fused = lila_q8_32x2_alloc((size_t)n_blk);
    LilaQ8_32x2Block *qx_ref   = lila_q8_32x2_alloc((size_t)n_blk);
    float inv = lila_rmsnorm_inv_rms(x[0], cols, 1e-6f);
    for (int c = 0; c < cols; ++c) x_norm[c] = x[0][c] * inv * nw[c];
    quantize_vec_q8_32x2(qx_ref, x_norm, cols);
    lila_rmsnorm_quantize_q8_32x2(qx_fused, x[0], nw, cols, 1e-6f);

    int max_q_diff = 0;
    for (int b = 0; b < n_blk; ++b) {
        for (int j = 0; j < 32; ++j) {
            int d0 = abs((int)qx_fused[b].qs_lo[j] - (int)qx_ref[b].qs_lo[j]);
            int d1 = abs((int)qx_fused[b].qs_hi[j] - (int)qx_ref[b].qs_hi[j]);
            if (d0 > max_q_diff) max_q_diff = d0;
            if (d1 > max_q_diff) max_q_diff = d1;
        }
    }

    /* Compare scalar, simd, dot2, and 1xB kernels */
    float out_matvec[8];
    q4_0x2_matvec_range(out_matvec, w_x2, qx_fused, 0, rows, n_blk);
    float max_dot_err = 0.0f;
    for (int r = 0; r < rows; ++r) {
        const uint8_t *rp = w_x2 + (size_t)r * (size_t)n_blk * Q4_0X2_BLOCK_SIZE;
        float s_sc = q4_0x2_dot_q8_32x2_scalar(rp, qx_fused, n_blk);
        float s_si = q4_0x2_dot_q8_32x2_simd(rp, qx_fused, n_blk);
        float e1 = fabsf(s_sc - s_si);
        float e2 = fabsf(s_sc - out_matvec[r]);
        if (e1 > max_dot_err) max_dot_err = e1;
        if (e2 > max_dot_err) max_dot_err = e2;
    }

    /* Compare 1xB batch (B=3) vs scalar per-token */
    LilaQ8_32x2Block *qx_all = lila_q8_32x2_alloc((size_t)n_blk * 3u);
    for (int t = 0; t < 3; ++t) {
        quantize_vec_q8_32x2_strided(qx_all + t, 3, x[t], cols);
    }
    float out_b[3 * 8];
    q4_0x2_matmul_batch_q8_range(out_b, w_x2, qx_all, 3, 0, rows, rows, n_blk);
    float max_batch_err = 0.0f;
    for (int t = 0; t < 3; ++t) {
        LilaQ8_32x2Block *qx_t = lila_q8_32x2_alloc((size_t)n_blk);
        quantize_vec_q8_32x2(qx_t, x[t], cols);
        for (int r = 0; r < rows; ++r) {
            const uint8_t *rp = w_x2 + (size_t)r * (size_t)n_blk * Q4_0X2_BLOCK_SIZE;
            float s_sc = q4_0x2_dot_q8_32x2_scalar(rp, qx_t, n_blk);
            float e = fabsf(s_sc - out_b[(size_t)t * rows + r]);
            if (e > max_batch_err) max_batch_err = e;
        }
        lila_q8_32x2_free(qx_t);
    }

    printf("TEST_Q4_0X2 max_dequant_diff=%.9f max_q_diff=%d max_dot_err=%.9f max_batch_err=%.9f\n",
           max_dequant_diff, max_q_diff, max_dot_err, max_batch_err);

    lila_q8_32x2_free(qx_fused);
    lila_q8_32x2_free(qx_ref);
    lila_q8_32x2_free(qx_all);
    free(w_q40);
    free(w_x2);

    if (max_dequant_diff != 0.0f || max_q_diff > 1 || max_dot_err > 1e-4f || max_batch_err > 1e-4f) {
        return 1;
    }
    return 0;
}
