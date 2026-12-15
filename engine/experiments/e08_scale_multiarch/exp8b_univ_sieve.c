#include "e08_common.h"

/*
 * Exp 8B: Arbitrary-Dimension Sieve (H % 64 == 0: 1024, 2048, 2560, 3072, 4096)
 *         + Multi-Threaded Dense Sieve (1-bit & 2-bit vpshufb LUT)
 *
 * Overcomes ASI v2.4-v2.6's hard `hidden_size == 1024` restriction and
 * single-threaded dense hook.
 *
 * Features:
 *   - Unified 64-row tile vpshufb LUT engine for BOTH 1-bit (4 dims/nibble)
 *     and 2-bit (2 dims/nibble) at ANY hidden_size H with H % 64 == 0.
 *   - Both Scalar C11 reference and AVX2+FMA+F16C paths (+ ARM NEON stub).
 *   - Multi-threaded Stage-1 (per-thread top-K min-heaps, zero O(V) score alloc)
 *     and Stage-2 (exact Q4_K / Q6_K / FP32 candidate scoring) on 2T & 4T.
 *   - Tested on real `token_embd.weight` + `output_norm.weight` from
 *     `lila_qwen35_08b_trained.asi` AND synthetic heavy-tailed norm-weighted
 *     embeddings across V = 32,000 / 128,256 / 256,000 and H = 1024..4096.
 */

#define SIEVE_TILE_ROWS 64u
#define SIEVE_BLK_DIM   64u
#define SIEVE_NEG_FILL  (-1e30f)

typedef enum {
    SIEVE_1BIT = 1,
    SIEVE_2BIT = 2,
} SieveMode;

typedef enum {
    WT_FP32 = 0,
    WT_Q4_K = 12,
    WT_Q6_K = 14,
} WeightQuant;

/* ─────────────────────────── Q4_K & Q6_K Formats ─────────────────────────── */

#define QK_K 256u
#define Q4K_BLOCK_BYTES 144u
#define Q6K_BLOCK_BYTES 210u

typedef struct {
    float   d;
    int8_t  qs[QK_K];
    int16_t bsums[QK_K / 16u];
} E08Q8KBlock;

static void quantize_vec_q8k(const float *x, uint32_t H, E08Q8KBlock *out) {
    uint32_t nb = H / QK_K;
    for (uint32_t b = 0u; b < nb; ++b) {
        const float *xb = x + (size_t)b * QK_K;
        float amax = 0.0f;
        for (uint32_t i = 0u; i < QK_K; ++i) {
            float av = fabsf(xb[i]);
            if (av > amax) amax = av;
        }
        float d = amax / 127.0f;
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        out[b].d = d;
        for (uint32_t sb = 0u; sb < 16u; ++sb) {
            int32_t sum = 0;
            for (uint32_t l = 0u; l < 16u; ++l) {
                uint32_t idx = sb * 16u + l;
                int q = (int)lrintf(xb[idx] * id);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                out[b].qs[idx] = (int8_t)q;
                sum += q;
            }
            out[b].bsums[sb] = (int16_t)sum;
        }
    }
}

static void dequant_row_q6k(float *dst, const uint8_t *src, uint32_t H) {
    uint32_t nb = H / QK_K;
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8_t *blk = src + (size_t)b * Q6K_BLOCK_BYTES;
        const uint8_t *ql = blk;
        const uint8_t *qh = blk + 128u;
        const int8_t  *sc = (const int8_t *)(blk + 192u);
        uint16_t d_raw;
        memcpy(&d_raw, blk + 208u, 2u);
        float d = e08_f16_to_f32(d_raw);
        float *y = dst + (size_t)b * QK_K;
        for (uint32_t n = 0u; n < QK_K; n += 128u) {
            for (uint32_t l = 0u; l < 32u; ++l) {
                uint32_t is = l / 16u;
                int8_t q1 = (int8_t)(((ql[l +  0u] & 0x0Fu) | (((qh[l] >> 0u) & 3u) << 4u)) - 32);
                int8_t q2 = (int8_t)(((ql[l + 32u] & 0x0Fu) | (((qh[l] >> 2u) & 3u) << 4u)) - 32);
                int8_t q3 = (int8_t)(((ql[l +  0u] >>   4u) | (((qh[l] >> 4u) & 3u) << 4u)) - 32);
                int8_t q4 = (int8_t)(((ql[l + 32u] >>   4u) | (((qh[l] >> 6u) & 3u) << 4u)) - 32);
                y[l +  0u] = d * (float)sc[is + 0u] * (float)q1;
                y[l + 32u] = d * (float)sc[is + 2u] * (float)q2;
                y[l + 64u] = d * (float)sc[is + 4u] * (float)q3;
                y[l + 96u] = d * (float)sc[is + 6u] * (float)q4;
            }
            y += 128u;
            ql += 64u;
            qh += 32u;
            sc += 8u;
        }
    }
}

static inline void unpack_q4k_scale_min(int j, const uint8_t *scales, uint8_t *d_out, uint8_t *m_out) {
    if (j < 4) {
        *d_out = scales[j] & 63u;
        *m_out = scales[j + 4] & 63u;
    } else {
        *d_out = (uint8_t)((scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6u) << 4u));
        *m_out = (uint8_t)((scales[j + 4] >>   4u) | ((scales[j - 0] >> 6u) << 4u));
    }
}

static void quantize_row_q4k(uint8_t *dst, const float *src, uint32_t H) {
    uint32_t nb = H / QK_K;
    for (uint32_t b = 0u; b < nb; ++b) {
        const float *xb = src + (size_t)b * QK_K;
        uint8_t *blk = dst + (size_t)b * Q4K_BLOCK_BYTES;

        float mins[8], scales[8];
        float max_scale = 0.0f, max_min = 0.0f;
        uint8_t qvals[256];

        for (int j = 0; j < 8; ++j) {
            const float *sub = xb + j * 32;
            float mn = sub[0], mx = sub[0];
            for (int l = 1; l < 32; ++l) {
                if (sub[l] < mn) mn = sub[l];
                if (sub[l] > mx) mx = sub[l];
            }
            if (mn > 0.0f) mn = 0.0f;
            float d = (mx - mn) / 15.0f;
            scales[j] = d;
            mins[j] = -mn;
            if (d > max_scale) max_scale = d;
            if (-mn > max_min) max_min = -mn;
        }

        float d_super = max_scale / 63.0f;
        float m_super = max_min / 63.0f;
        float inv_d_sup = (d_super > 0.0f) ? (1.0f / d_super) : 0.0f;
        float inv_m_sup = (m_super > 0.0f) ? (1.0f / m_super) : 0.0f;

        uint8_t sc_q[8], mn_q[8];
        for (int j = 0; j < 8; ++j) {
            int ls = (int)lrintf(scales[j] * inv_d_sup);
            int lm = (int)lrintf(mins[j] * inv_m_sup);
            if (ls > 63) ls = 63;
            if (ls < 0) ls = 0;
            if (lm > 63) lm = 63;
            if (lm < 0) lm = 0;
            sc_q[j] = (uint8_t)ls;
            mn_q[j] = (uint8_t)lm;

            float eff_d = d_super * (float)ls;
            float eff_m = m_super * (float)lm;
            float inv_eff_d = (eff_d > 0.0f) ? (1.0f / eff_d) : 0.0f;
            const float *sub = xb + j * 32;
            for (int l = 0; l < 32; ++l) {
                int q = (int)lrintf((sub[l] + eff_m) * inv_eff_d);
                if (q < 0) q = 0;
                if (q > 15) q = 15;
                qvals[j * 32 + l] = (uint8_t)q;
            }
        }

        uint16_t d16 = e08_f32_to_f16(d_super);
        uint16_t m16 = e08_f32_to_f16(m_super);
        memcpy(blk + 0, &d16, 2u);
        memcpy(blk + 2, &m16, 2u);

        uint8_t *sc_out = blk + 4;
        memset(sc_out, 0, 12u);
        for (int j = 0; j < 4; ++j) {
            sc_out[j]     = sc_q[j];
            sc_out[j + 4] = mn_q[j];
        }
        for (int j = 4; j < 8; ++j) {
            sc_out[j + 4]  = (uint8_t)((sc_q[j] & 0x0Fu) | ((mn_q[j] & 0x0Fu) << 4u));
            sc_out[j - 4] |= (uint8_t)((sc_q[j] >> 4u) << 6u);
            sc_out[j]     |= (uint8_t)((mn_q[j] >> 4u) << 6u);
        }

        uint8_t *qs_out = blk + 16;
        for (int j = 0; j < 4; ++j) {
            const uint8_t *q0 = qvals + (2 * j + 0) * 32;
            const uint8_t *q1 = qvals + (2 * j + 1) * 32;
            for (int l = 0; l < 32; ++l) {
                qs_out[j * 32 + l] = (uint8_t)((q0[l] & 0x0Fu) | ((q1[l] & 0x0Fu) << 4u));
            }
        }
    }
}

static void dequant_row_q4k(float *dst, const uint8_t *src, uint32_t H) {
    uint32_t nb = H / QK_K;
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8_t *blk = src + (size_t)b * Q4K_BLOCK_BYTES;
        uint16_t d16, m16;
        memcpy(&d16, blk + 0, 2u);
        memcpy(&m16, blk + 2, 2u);
        float d = e08_f16_to_f32(d16);
        float m = e08_f16_to_f32(m16);
        const uint8_t *sc = blk + 4;
        const uint8_t *qs = blk + 16;
        float *y = dst + (size_t)b * QK_K;
        int is = 0;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            unpack_q4k_scale_min(is + 0, sc, &sc0, &m0);
            unpack_q4k_scale_min(is + 1, sc, &sc1, &m1);
            float d0 = d * (float)sc0, mn0 = m * (float)m0;
            float d1 = d * (float)sc1, mn1 = m * (float)m1;
            const uint8_t *q = qs + j * 32;
            for (int l = 0; l < 32; ++l) {
                y[l]      = d0 * (float)(q[l] & 0x0Fu) - mn0;
                y[l + 32] = d1 * (float)(q[l] >> 4u)   - mn1;
            }
            y += 64;
            is += 2;
        }
    }
}

/* Scalar Q4_K x Q8_K and Q6_K x Q8_K dots */
static float q4k_dot_q8k_scalar(const uint8_t *w_row, const E08Q8KBlock *qx, uint32_t nb) {
    float sumf = 0.0f;
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8_t *blk = w_row + (size_t)b * Q4K_BLOCK_BYTES;
        uint16_t d16, m16;
        memcpy(&d16, blk + 0, 2u);
        memcpy(&m16, blk + 2, 2u);
        float d = e08_f16_to_f32_scalar(d16) * qx[b].d;
        float dm = e08_f16_to_f32_scalar(m16) * qx[b].d;
        const uint8_t *sc = blk + 4;
        const uint8_t *qs = blk + 16;
        int32_t isum = 0;
        int32_t msum = 0;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            unpack_q4k_scale_min(2 * j + 0, sc, &sc0, &m0);
            unpack_q4k_scale_min(2 * j + 1, sc, &sc1, &m1);
            const uint8_t *q = qs + j * 32;
            const int8_t *x0 = qx[b].qs + j * 64;
            const int8_t *x1 = x0 + 32;
            int32_t s0 = 0, s1 = 0;
            for (int l = 0; l < 32; ++l) {
                s0 += (int32_t)(q[l] & 0x0Fu) * (int32_t)x0[l];
                s1 += (int32_t)(q[l] >> 4u)   * (int32_t)x1[l];
            }
            isum += (int32_t)sc0 * s0 + (int32_t)sc1 * s1;
            msum += (int32_t)m0 * ((int32_t)qx[b].bsums[4 * j + 0] + (int32_t)qx[b].bsums[4 * j + 1])
                  + (int32_t)m1 * ((int32_t)qx[b].bsums[4 * j + 2] + (int32_t)qx[b].bsums[4 * j + 3]);
        }
        sumf += d * (float)isum - dm * (float)msum;
    }
    return sumf;
}

static float q6k_dot_q8k_scalar(const uint8_t *w_row, const E08Q8KBlock *qx, uint32_t nb) {
    float sumf = 0.0f;
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8_t *blk = w_row + (size_t)b * Q6K_BLOCK_BYTES;
        const uint8_t *ql = blk;
        const uint8_t *qh = blk + 128u;
        const int8_t  *sc = (const int8_t *)(blk + 192u);
        uint16_t d16;
        memcpy(&d16, blk + 208u, 2u);
        float d = e08_f16_to_f32_scalar(d16) * qx[b].d;
        int32_t isum = 0;
        for (int n = 0; n < 2; ++n) {
            const uint8_t *ql_n = ql + n * 64;
            const uint8_t *qh_n = qh + n * 32;
            const int8_t  *sc_n = sc + n * 8;
            const int8_t  *xq_n = qx[b].qs + n * 128;
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int32_t q1 = (int32_t)(((ql_n[l +  0] & 0x0F) | (((qh_n[l] >> 0) & 3) << 4)) - 32);
                int32_t q2 = (int32_t)(((ql_n[l + 32] & 0x0F) | (((qh_n[l] >> 2) & 3) << 4)) - 32);
                int32_t q3 = (int32_t)(((ql_n[l +  0] >>   4) | (((qh_n[l] >> 4) & 3) << 4)) - 32);
                int32_t q4 = (int32_t)(((ql_n[l + 32] >>   4) | (((qh_n[l] >> 6) & 3) << 4)) - 32);
                isum += sc_n[is + 0] * q1 * xq_n[l +  0];
                isum += sc_n[is + 2] * q2 * xq_n[l + 32];
                isum += sc_n[is + 4] * q3 * xq_n[l + 64];
                isum += sc_n[is + 6] * q4 * xq_n[l + 96];
            }
        }
        sumf += d * (float)isum;
    }
    return sumf;
}

#if E08_HAS_AVX2

static float q4k_dot_q8k_avx2(const uint8_t *w_row, const E08Q8KBlock *qx, uint32_t nb) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    float sumf = 0.0f;
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8_t *blk = w_row + (size_t)b * Q4K_BLOCK_BYTES;
        uint16_t d16, m16;
        memcpy(&d16, blk + 0, 2u);
        memcpy(&m16, blk + 2, 2u);
        float d = _cvtsh_ss(d16) * qx[b].d;
        float dm = _cvtsh_ss(m16) * qx[b].d;
        const uint8_t *sc = blk + 4;
        const uint8_t *qs = blk + 16;
        __m256i acc32 = _mm256_setzero_si256();
        int32_t msum = 0;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            unpack_q4k_scale_min(2 * j + 0, sc, &sc0, &m0);
            unpack_q4k_scale_min(2 * j + 1, sc, &sc1, &m1);
            __m256i qv = _mm256_loadu_si256((const __m256i *)(qs + j * 32));
            __m256i qlo = _mm256_and_si256(qv, m4);
            __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), m4);
            __m256i x0 = _mm256_loadu_si256((const __m256i *)(qx[b].qs + j * 64 + 0));
            __m256i x1 = _mm256_loadu_si256((const __m256i *)(qx[b].qs + j * 64 + 32));
            __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, x0), ones16);
            __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, x1), ones16);
            acc32 = _mm256_add_epi32(acc32, _mm256_mullo_epi32(p0, _mm256_set1_epi32(sc0)));
            acc32 = _mm256_add_epi32(acc32, _mm256_mullo_epi32(p1, _mm256_set1_epi32(sc1)));
            msum += (int32_t)m0 * ((int32_t)qx[b].bsums[4 * j + 0] + (int32_t)qx[b].bsums[4 * j + 1])
                  + (int32_t)m1 * ((int32_t)qx[b].bsums[4 * j + 2] + (int32_t)qx[b].bsums[4 * j + 3]);
        }
        int32_t tmp[8];
        _mm256_storeu_si256((__m256i *)tmp, acc32);
        int32_t isum = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
        sumf += d * (float)isum - dm * (float)msum;
    }
    return sumf;
}

static float q6k_dot_q8k_avx2(const uint8_t *w_row, const E08Q8KBlock *qx, uint32_t nb) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m2 = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    float sumf = 0.0f;
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8_t *blk = w_row + (size_t)b * Q6K_BLOCK_BYTES;
        const uint8_t *ql = blk;
        const uint8_t *qh = blk + 128u;
        const int8_t  *sc = (const int8_t *)(blk + 192u);
        uint16_t d16;
        memcpy(&d16, blk + 208u, 2u);
        float d = _cvtsh_ss(d16) * qx[b].d;
        __m256i acc32 = _mm256_setzero_si256();
        int32_t bcorr = 0;
        for (int n = 0; n < 2; ++n) {
            __m256i ql0 = _mm256_loadu_si256((const __m256i *)(ql + n * 64 + 0));
            __m256i ql1 = _mm256_loadu_si256((const __m256i *)(ql + n * 64 + 32));
            __m256i qhv = _mm256_loadu_si256((const __m256i *)(qh + n * 32));
            __m256i q0 = _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qhv, m2), 4));
            __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m2), 4));
            __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m2), 4));
            __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m2), 4));
            const int8_t *xb = qx[b].qs + n * 128;
            const int8_t *scb = sc + n * 8;
            __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, _mm256_loadu_si256((const __m256i *)(xb +  0))), ones16);
            __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256((const __m256i *)(xb + 32))), ones16);
            __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256((const __m256i *)(xb + 64))), ones16);
            __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256((const __m256i *)(xb + 96))), ones16);
            __m256i s0 = _mm256_set_epi32(scb[1],scb[1],scb[1],scb[1], scb[0],scb[0],scb[0],scb[0]);
            __m256i s1 = _mm256_set_epi32(scb[3],scb[3],scb[3],scb[3], scb[2],scb[2],scb[2],scb[2]);
            __m256i s2 = _mm256_set_epi32(scb[5],scb[5],scb[5],scb[5], scb[4],scb[4],scb[4],scb[4]);
            __m256i s3 = _mm256_set_epi32(scb[7],scb[7],scb[7],scb[7], scb[6],scb[6],scb[6],scb[6]);
            acc32 = _mm256_add_epi32(acc32, _mm256_mullo_epi32(p0, s0));
            acc32 = _mm256_add_epi32(acc32, _mm256_mullo_epi32(p1, s1));
            acc32 = _mm256_add_epi32(acc32, _mm256_mullo_epi32(p2, s2));
            acc32 = _mm256_add_epi32(acc32, _mm256_mullo_epi32(p3, s3));
            for (int k = 0; k < 8; ++k) bcorr += (int32_t)scb[k] * (int32_t)qx[b].bsums[n * 8 + k];
        }
        int32_t tmp[8];
        _mm256_storeu_si256((__m256i *)tmp, acc32);
        int32_t isum = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7] - 32 * bcorr;
        sumf += d * (float)isum;
    }
    return sumf;
}

#endif

/* ─────────────────────────── Arbitrary-H Sieve Index ─────────────────────────── */

typedef struct {
    SieveMode mode;
    WeightQuant qtype;
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t n_tiles;          /* ceil(V / 64) */
    uint32_t n_groups;         /* H / 4 for 1-bit, H / 2 for 2-bit */
    uint32_t n_blocks;         /* H / 64 */
    uint32_t groups_per_blk;   /* 16 for 1-bit, 32 for 2-bit */
    size_t   tile_bytes;       /* n_groups * 32 */
    size_t   row_bytes;
    size_t   sketch_bytes;
    uint8_t  *sketch_data;     /* [n_tiles * tile_bytes], 32B aligned */
    uint16_t *row_scales;      /* [n_tiles * 64], fp16 */
    double    build_ms;
} UnivSieveIndex;

typedef struct {
    int8_t *lut;     /* [n_groups * 16], 16B aligned */
    float  *b_scale; /* [n_blocks] */
} UnivQueryLut;

typedef struct {
    float score;
    int32_t id;
} SieveHeapNode;

typedef struct {
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t top_k;
    uint32_t n_threads;
    SieveHeapNode *heaps;      /* [n_threads * top_k] */
    uint32_t *heap_counts;     /* [n_threads] */
    int32_t *cands;            /* [top_k] */
    UnivQueryLut qlut;
    E08Q8KBlock *qx;           /* [H / 256] */
} UnivSieveWs;

static UnivSieveWs *univ_sieve_ws_create(uint32_t vocab_size,
                                         uint32_t hidden_size,
                                         uint32_t top_k,
                                         uint32_t n_threads) {
    UnivSieveWs *ws = (UnivSieveWs *)calloc(1, sizeof(UnivSieveWs));
    if (!ws) return NULL;
    if (top_k > vocab_size) top_k = vocab_size;
    if (n_threads == 0u) n_threads = 1u;
    ws->vocab_size = vocab_size;
    ws->hidden_size = hidden_size;
    ws->top_k = top_k;
    ws->n_threads = n_threads;
    ws->heaps = (SieveHeapNode *)e08_aligned_alloc(64u, (size_t)n_threads * top_k * sizeof(SieveHeapNode));
    ws->heap_counts = (uint32_t *)calloc(n_threads, sizeof(uint32_t));
    ws->cands = (int32_t *)e08_aligned_alloc(64u, (size_t)top_k * sizeof(int32_t));
    /* Max groups for 2-bit is H / 2 */
    ws->qlut.lut = (int8_t *)e08_aligned_alloc(32u, (size_t)(hidden_size / 2u) * 16u);
    ws->qlut.b_scale = (float *)e08_aligned_alloc(32u, (size_t)(hidden_size / SIEVE_BLK_DIM) * sizeof(float));
    uint32_t nb = (hidden_size >= QK_K) ? (hidden_size / QK_K) : 1u;
    ws->qx = (E08Q8KBlock *)e08_aligned_alloc(32u, (size_t)nb * sizeof(E08Q8KBlock));
    if (!ws->heaps || !ws->heap_counts || !ws->cands || !ws->qlut.lut || !ws->qlut.b_scale || !ws->qx) {
        e08_aligned_free(ws->heaps);
        free(ws->heap_counts);
        e08_aligned_free(ws->cands);
        e08_aligned_free(ws->qlut.lut);
        e08_aligned_free(ws->qlut.b_scale);
        e08_aligned_free(ws->qx);
        free(ws);
        return NULL;
    }
    return ws;
}

static void univ_sieve_ws_free(UnivSieveWs *ws) {
    if (!ws) return;
    e08_aligned_free(ws->heaps);
    free(ws->heap_counts);
    e08_aligned_free(ws->cands);
    e08_aligned_free(ws->qlut.lut);
    e08_aligned_free(ws->qlut.b_scale);
    e08_aligned_free(ws->qx);
    free(ws);
}

typedef struct {
    UnivSieveIndex *idx;
    const uint8_t *weights;
    const float *wt; /* output_norm[i]^2 or 1.0f, length H */
    _Alignas(64) atomic_uint next_tile;
} SieveBuildCtx;

static void build_tile_worker(int tid, int n_threads, void *vctx) {
    (void)tid;
    (void)n_threads;
    SieveBuildCtx *ctx = (SieveBuildCtx *)vctx;
    UnivSieveIndex *idx = ctx->idx;
    const uint32_t H = idx->hidden_size;
    const uint32_t V = idx->vocab_size;

    float wt_sum = 0.0f;
    for (uint32_t i = 0u; i < H; ++i) wt_sum += ctx->wt[i];
    float inv_wt_sum = (wt_sum > 0.0f) ? (1.0f / wt_sum) : 0.0f;

    float *w_row = (float *)malloc((size_t)H * sizeof(float));
    if (!w_row) return;

    for (;;) {
        uint32_t start = atomic_fetch_add_explicit(&ctx->next_tile, 8u, memory_order_relaxed);
        if (start >= idx->n_tiles) break;
        uint32_t end = start + 8u;
        if (end > idx->n_tiles) end = idx->n_tiles;

        for (uint32_t tile = start; tile < end; ++tile) {
            uint32_t row_base = tile * SIEVE_TILE_ROWS;
            uint32_t valid = (row_base + SIEVE_TILE_ROWS <= V) ? SIEVE_TILE_ROWS : (V - row_base);
            uint8_t *tp = idx->sketch_data + (size_t)tile * idx->tile_bytes;
            uint16_t *sp = idx->row_scales + (size_t)tile * SIEVE_TILE_ROWS;

            for (uint32_t lr = 0u; lr < valid; ++lr) {
                uint32_t r = row_base + lr;
                const uint8_t *src = ctx->weights + (size_t)r * idx->row_bytes;
                if (idx->qtype == WT_Q6_K) {
                    dequant_row_q6k(w_row, src, H);
                } else if (idx->qtype == WT_Q4_K) {
                    dequant_row_q4k(w_row, src, H);
                } else {
                    memcpy(w_row, src, (size_t)H * sizeof(float));
                }

                uint32_t byte_off = lr & 31u;
                uint32_t shift = (lr >= 32u) ? 4u : 0u;

                if (idx->mode == SIEVE_1BIT) {
                    float num = 0.0f;
                    for (uint32_t i = 0u; i < H; ++i) num += ctx->wt[i] * fabsf(w_row[i]);
                    sp[lr] = e08_f32_to_f16(num * inv_wt_sum);

                    for (uint32_t g = 0u; g < idx->n_groups; ++g) {
                        const float *wg = w_row + (size_t)g * 4u;
                        uint8_t nib = 0u;
                        if (wg[0] >= 0.0f) nib |= 1u;
                        if (wg[1] >= 0.0f) nib |= 2u;
                        if (wg[2] >= 0.0f) nib |= 4u;
                        if (wg[3] >= 0.0f) nib |= 8u;
                        tp[(size_t)g * 32u + byte_off] |= (uint8_t)(nib << shift);
                    }
                } else {
                    /* SIEVE_2BIT: Lloyd-Max symmetric levels {-1.5, -0.5, +0.5, +1.5} */
                    float ss = 0.0f;
                    for (uint32_t i = 0u; i < H; ++i) ss += ctx->wt[i] * w_row[i] * w_row[i];
                    float std_w = sqrtf(ss * inv_wt_sum);
                    float step = 0.9850f * std_w + 1e-12f;
                    float inv_step = 1.0f / step;
                    float num = 0.0f, den = 0.0f;

                    for (uint32_t g = 0u; g < idx->n_groups; ++g) {
                        const float *wg = w_row + (size_t)g * 2u;
                        int q0 = (int)floorf(wg[0] * inv_step + 2.0f);
                        int q1 = (int)floorf(wg[1] * inv_step + 2.0f);
                        if (q0 < 0) q0 = 0; else if (q0 > 3) q0 = 3;
                        if (q1 < 0) q1 = 0; else if (q1 > 3) q1 = 3;
                        uint8_t nib = (uint8_t)(q0 | (q1 << 2));
                        tp[(size_t)g * 32u + byte_off] |= (uint8_t)(nib << shift);

                        float lv0 = (float)q0 - 1.5f;
                        float lv1 = (float)q1 - 1.5f;
                        float wt0 = ctx->wt[g * 2u + 0u];
                        float wt1 = ctx->wt[g * 2u + 1u];
                        num += wt0 * wg[0] * lv0 + wt1 * wg[1] * lv1;
                        den += wt0 * lv0 * lv0 + wt1 * lv1 * lv1;
                    }
                    sp[lr] = e08_f32_to_f16((den > 0.0f) ? (num / den) : 0.0f);
                }
            }
        }
    }
    free(w_row);
}

static UnivSieveIndex *univ_sieve_build(E08Pool *pool,
                                        SieveMode mode,
                                        WeightQuant qtype,
                                        const uint8_t *weights,
                                        uint32_t vocab_size,
                                        uint32_t hidden_size,
                                        const float *output_norm) {
    if (!weights || vocab_size == 0u || hidden_size == 0u || (hidden_size % 64u) != 0u) {
        return NULL;
    }
    double t0 = e08_now_ms();
    UnivSieveIndex *idx = (UnivSieveIndex *)calloc(1, sizeof(UnivSieveIndex));
    if (!idx) return NULL;
    idx->mode = mode;
    idx->qtype = qtype;
    idx->vocab_size = vocab_size;
    idx->hidden_size = hidden_size;
    idx->n_tiles = (vocab_size + SIEVE_TILE_ROWS - 1u) / SIEVE_TILE_ROWS;
    idx->n_blocks = hidden_size / SIEVE_BLK_DIM;
    idx->n_groups = (mode == SIEVE_1BIT) ? (hidden_size / 4u) : (hidden_size / 2u);
    idx->groups_per_blk = (mode == SIEVE_1BIT) ? 16u : 32u;
    idx->tile_bytes = (size_t)idx->n_groups * 32u;
    if (qtype == WT_Q6_K)      idx->row_bytes = (size_t)(hidden_size / QK_K) * Q6K_BLOCK_BYTES;
    else if (qtype == WT_Q4_K) idx->row_bytes = (size_t)(hidden_size / QK_K) * Q4K_BLOCK_BYTES;
    else                       idx->row_bytes = (size_t)hidden_size * sizeof(float);

    size_t data_bytes = (size_t)idx->n_tiles * idx->tile_bytes;
    size_t scale_bytes = (size_t)idx->n_tiles * SIEVE_TILE_ROWS * sizeof(uint16_t);
    idx->sketch_bytes = data_bytes + scale_bytes;

    idx->sketch_data = (uint8_t *)e08_aligned_alloc(32u, data_bytes);
    idx->row_scales = (uint16_t *)e08_aligned_alloc(32u, scale_bytes);
    float *wt = (float *)malloc((size_t)hidden_size * sizeof(float));
    if (!idx->sketch_data || !idx->row_scales || !wt) {
        free(wt);
        e08_aligned_free(idx->sketch_data);
        e08_aligned_free(idx->row_scales);
        free(idx);
        return NULL;
    }
    memset(idx->sketch_data, 0, data_bytes);
    memset(idx->row_scales, 0, scale_bytes);
    e08_madvise_hugepage(idx->sketch_data, data_bytes);

    for (uint32_t i = 0u; i < hidden_size; ++i) {
        float ov = output_norm ? output_norm[i] : 1.0f;
        wt[i] = ov * ov;
    }

    SieveBuildCtx bctx;
    bctx.idx = idx;
    bctx.weights = weights;
    bctx.wt = wt;
    atomic_init(&bctx.next_tile, 0u);
    if (pool && pool->n_threads > 1u) {
        e08_pool_run(pool, build_tile_worker, &bctx);
    } else {
        build_tile_worker(0, 1, &bctx);
    }

    free(wt);
    idx->build_ms = e08_now_ms() - t0;
    return idx;
}

static void univ_sieve_free(UnivSieveIndex *idx) {
    if (!idx) return;
    e08_aligned_free(idx->sketch_data);
    e08_aligned_free(idx->row_scales);
    free(idx);
}

static inline int8_t sieve_clamp_i8(float v) {
    int q = (int)lrintf(v);
    if (q > 127) return 127;
    if (q < -127) return -127;
    return (int8_t)q;
}

static void build_query_lut(const UnivSieveIndex *idx, const float *x, UnivQueryLut *qlut) {
    const uint32_t nb = idx->n_blocks;
    const uint32_t gpb = idx->groups_per_blk;

    if (idx->mode == SIEVE_1BIT) {
        for (uint32_t b = 0u; b < nb; ++b) {
            uint32_t g0 = b * gpb;
            float smax = 0.0f;
            for (uint32_t g = 0u; g < gpb; ++g) {
                const float *xg = x + (size_t)(g0 + g) * 4u;
                float s = fabsf(xg[0]) + fabsf(xg[1]) + fabsf(xg[2]) + fabsf(xg[3]);
                if (s > smax) smax = s;
            }
            qlut->b_scale[b] = smax * (1.0f / 127.0f);
            float inv = (smax > 0.0f) ? (127.0f / smax) : 0.0f;
            for (uint32_t g = 0u; g < gpb; ++g) {
                const float *xg = x + (size_t)(g0 + g) * 4u;
                float x0 = xg[0], x1 = xg[1], x2 = xg[2], x3 = xg[3];
                int8_t *dst = qlut->lut + (size_t)(g0 + g) * 16u;
                for (int m = 0; m < 16; ++m) {
                    float d = ((m & 1) ? x0 : -x0) + ((m & 2) ? x1 : -x1)
                            + ((m & 4) ? x2 : -x2) + ((m & 8) ? x3 : -x3);
                    dst[m] = sieve_clamp_i8(d * inv);
                }
            }
        }
    } else {
        static const float q2[4] = {-1.5f, -0.5f, 0.5f, 1.5f};
        for (uint32_t b = 0u; b < nb; ++b) {
            uint32_t g0 = b * gpb;
            float smax = 0.0f;
            for (uint32_t g = 0u; g < gpb; ++g) {
                const float *xg = x + (size_t)(g0 + g) * 2u;
                float s = 1.5f * (fabsf(xg[0]) + fabsf(xg[1]));
                if (s > smax) smax = s;
            }
            qlut->b_scale[b] = smax * (1.0f / 127.0f);
            float inv = (smax > 0.0f) ? (127.0f / smax) : 0.0f;
            for (uint32_t g = 0u; g < gpb; ++g) {
                const float *xg = x + (size_t)(g0 + g) * 2u;
                float x0 = xg[0], x1 = xg[1];
                int8_t *dst = qlut->lut + (size_t)(g0 + g) * 16u;
                for (int m = 0; m < 16; ++m) {
                    float d = q2[m & 3] * x0 + q2[(m >> 2) & 3] * x1;
                    dst[m] = sieve_clamp_i8(d * inv);
                }
            }
        }
    }
}

/* ─────────────────────────── Stage-1 Tile Scoring (Scalar & AVX2) ─────────────────────────── */

static void score_tile_scalar(const UnivSieveIndex *idx,
                              const UnivQueryLut *qlut,
                              uint32_t tile,
                              uint32_t valid,
                              float out_scores[SIEVE_TILE_ROWS]) {
    const uint8_t *tp = idx->sketch_data + (size_t)tile * idx->tile_bytes;
    const uint16_t *sp = idx->row_scales + (size_t)tile * SIEVE_TILE_ROWS;
    for (uint32_t lr = 0u; lr < valid; ++lr) out_scores[lr] = 0.0f;

    for (uint32_t b = 0u; b < idx->n_blocks; ++b) {
        int32_t acc[SIEVE_TILE_ROWS] = {0};
        uint32_t g_base = b * idx->groups_per_blk;
        for (uint32_t g = 0u; g < idx->groups_per_blk; ++g) {
            const uint8_t *gp = tp + (size_t)(g_base + g) * 32u;
            const int8_t *lg = qlut->lut + (size_t)(g_base + g) * 16u;
            for (uint32_t lr = 0u; lr < valid; ++lr) {
                uint8_t byte = gp[lr & 31u];
                uint8_t nib = (lr >= 32u) ? (uint8_t)(byte >> 4u) : (uint8_t)(byte & 0x0Fu);
                acc[lr] += (int32_t)lg[nib];
            }
        }
        float bs = qlut->b_scale[b];
        for (uint32_t lr = 0u; lr < valid; ++lr) {
            out_scores[lr] += (float)acc[lr] * bs;
        }
    }
    for (uint32_t lr = 0u; lr < valid; ++lr) {
        out_scores[lr] *= e08_f16_to_f32_scalar(sp[lr]);
    }
}

#if E08_HAS_AVX2
static void score_tile_avx2(const UnivSieveIndex *idx,
                            const UnivQueryLut *qlut,
                            uint32_t tile,
                            __m256 out_f[8]) {
    const uint8_t *tp = idx->sketch_data + (size_t)tile * idx->tile_bytes;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const uint32_t nb = idx->n_blocks;
    const uint32_t gpb = idx->groups_per_blk;

    __m256 f0 = _mm256_setzero_ps(), f1 = _mm256_setzero_ps();
    __m256 f2 = _mm256_setzero_ps(), f3 = _mm256_setzero_ps();
    __m256 f4 = _mm256_setzero_ps(), f5 = _mm256_setzero_ps();
    __m256 f6 = _mm256_setzero_ps(), f7 = _mm256_setzero_ps();

    for (uint32_t b = 0u; b < nb; ++b) {
        __m256i acc_lo0 = _mm256_setzero_si256();
        __m256i acc_lo1 = _mm256_setzero_si256();
        __m256i acc_hi0 = _mm256_setzero_si256();
        __m256i acc_hi1 = _mm256_setzero_si256();
        uint32_t g_base = b * gpb;

        for (uint32_t g = 0u; g < gpb; ++g) {
            __m256i packed = _mm256_load_si256((const __m256i *)tp);
            tp += 32;
            __m256i lo_idx = _mm256_and_si256(packed, mask_0f);
            __m256i hi_idx = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask_0f);
            __m256i v_lut = _mm256_broadcastsi128_si256(
                _mm_load_si128((const __m128i *)(qlut->lut + (size_t)(g_base + g) * 16u)));
            __m256i s_lo = _mm256_shuffle_epi8(v_lut, lo_idx);
            __m256i s_hi = _mm256_shuffle_epi8(v_lut, hi_idx);

            acc_lo0 = _mm256_add_epi16(acc_lo0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(s_lo)));
            acc_lo1 = _mm256_add_epi16(acc_lo1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(s_lo, 1)));
            acc_hi0 = _mm256_add_epi16(acc_hi0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(s_hi)));
            acc_hi1 = _mm256_add_epi16(acc_hi1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(s_hi, 1)));
        }

        __m256 vbs = _mm256_set1_ps(qlut->b_scale[b]);
        f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_lo0))), vbs, f0);
        f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_lo0, 1))), vbs, f1);
        f2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_lo1))), vbs, f2);
        f3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_lo1, 1))), vbs, f3);
        f4 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_hi0))), vbs, f4);
        f5 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_hi0, 1))), vbs, f5);
        f6 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_hi1))), vbs, f6);
        f7 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_hi1, 1))), vbs, f7);
    }

    const uint16_t *sp = idx->row_scales + (size_t)tile * SIEVE_TILE_ROWS;
    out_f[0] = _mm256_mul_ps(f0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sp +  0))));
    out_f[1] = _mm256_mul_ps(f1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sp +  8))));
    out_f[2] = _mm256_mul_ps(f2, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sp + 16))));
    out_f[3] = _mm256_mul_ps(f3, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sp + 24))));
    out_f[4] = _mm256_mul_ps(f4, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sp + 32))));
    out_f[5] = _mm256_mul_ps(f5, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sp + 40))));
    out_f[6] = _mm256_mul_ps(f6, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sp + 48))));
    out_f[7] = _mm256_mul_ps(f7, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sp + 56))));
}
#endif

/* ─────────────────────────── Min-Heap & Top-K Selection ─────────────────────────── */

static inline int cand_better(float s1, int32_t id1, float s2, int32_t id2) {
    return (s1 > s2) || (s1 == s2 && id1 < id2);
}

static inline int heap_worse(SieveHeapNode a, SieveHeapNode b) {
    return (a.score < b.score) || (a.score == b.score && a.id > b.id);
}

static inline void heap_sift_down(SieveHeapNode *h, uint32_t k, uint32_t idx) {
    for (;;) {
        uint32_t l = 2u * idx + 1u, r = l + 1u, sm = idx;
        if (l < k && heap_worse(h[l], h[sm])) sm = l;
        if (r < k && heap_worse(h[r], h[sm])) sm = r;
        if (sm == idx) break;
        SieveHeapNode t = h[idx]; h[idx] = h[sm]; h[sm] = t;
        idx = sm;
    }
}

static inline void heap_push(SieveHeapNode *h, uint32_t *cnt, uint32_t top_k, float s, int32_t id) {
    uint32_t c = *cnt;
    if (c < top_k) {
        h[c].score = s;
        h[c].id = id;
        c++;
        *cnt = c;
        if (c == top_k) {
            for (int32_t i = (int32_t)(top_k / 2u) - 1; i >= 0; --i) heap_sift_down(h, top_k, (uint32_t)i);
        }
    } else if (cand_better(s, id, h[0].score, h[0].id)) {
        h[0].score = s;
        h[0].id = id;
        heap_sift_down(h, top_k, 0u);
    }
}

static int cmp_i32_asc(const void *a, const void *b) {
    int32_t ia = *(const int32_t *)a;
    int32_t ib = *(const int32_t *)b;
    return (ia > ib) - (ia < ib);
}

/* ─────────────────────────── Stage-1 & Stage-2 Workers ─────────────────────────── */

typedef struct {
    const UnivSieveIndex *idx;
    UnivSieveWs *ws;
    float *out_scores; /* non-NULL only when evaluating all coarse scores */
    int use_avx2;
    _Alignas(64) atomic_uint next_tile;
} Stage1Ctx;

static void stage1_worker(int tid, int n_threads, void *vctx) {
    (void)n_threads;
    Stage1Ctx *ctx = (Stage1Ctx *)vctx;
    const UnivSieveIndex *idx = ctx->idx;
    UnivSieveWs *ws = ctx->ws;
    uint32_t safe_tid = ((uint32_t)tid < ws->n_threads) ? (uint32_t)tid : 0u;
    SieveHeapNode *heap = ws->heaps + (size_t)safe_tid * ws->top_k;
    uint32_t *hcnt = &ws->heap_counts[safe_tid];
    uint32_t top_k = ws->top_k;

    for (;;) {
        uint32_t start = atomic_fetch_add_explicit(&ctx->next_tile, 8u, memory_order_relaxed);
        if (start >= idx->n_tiles) break;
        uint32_t end = start + 8u;
        if (end > idx->n_tiles) end = idx->n_tiles;

        for (uint32_t t = start; t < end; ++t) {
            if (t + 2u < idx->n_tiles) {
                const uint8_t *pf = idx->sketch_data + (size_t)(t + 2u) * idx->tile_bytes;
                E08_PREFETCH(pf);
                if (idx->tile_bytes >= 4096u) E08_PREFETCH(pf + 2048u);
            }
            uint32_t row_base = t * SIEVE_TILE_ROWS;
            uint32_t valid = (row_base + SIEVE_TILE_ROWS <= idx->vocab_size)
                                 ? SIEVE_TILE_ROWS
                                 : (idx->vocab_size - row_base);
            _Alignas(32) float scores[SIEVE_TILE_ROWS];

#if E08_HAS_AVX2
            if (ctx->use_avx2) {
                __m256 fv[8];
                score_tile_avx2(idx, &ws->qlut, t, fv);
                if (!ctx->out_scores && *hcnt >= top_k && valid == SIEVE_TILE_ROWS) {
                    __m256 vmin = _mm256_set1_ps(heap[0].score);
                    int m0 = _mm256_movemask_ps(_mm256_cmp_ps(fv[0], vmin, _CMP_GE_OQ));
                    int m1 = _mm256_movemask_ps(_mm256_cmp_ps(fv[1], vmin, _CMP_GE_OQ));
                    int m2 = _mm256_movemask_ps(_mm256_cmp_ps(fv[2], vmin, _CMP_GE_OQ));
                    int m3 = _mm256_movemask_ps(_mm256_cmp_ps(fv[3], vmin, _CMP_GE_OQ));
                    int m4 = _mm256_movemask_ps(_mm256_cmp_ps(fv[4], vmin, _CMP_GE_OQ));
                    int m5 = _mm256_movemask_ps(_mm256_cmp_ps(fv[5], vmin, _CMP_GE_OQ));
                    int m6 = _mm256_movemask_ps(_mm256_cmp_ps(fv[6], vmin, _CMP_GE_OQ));
                    int m7 = _mm256_movemask_ps(_mm256_cmp_ps(fv[7], vmin, _CMP_GE_OQ));
                    int masks[8] = {m0, m1, m2, m3, m4, m5, m6, m7};
                    if ((m0 | m1 | m2 | m3 | m4 | m5 | m6 | m7) == 0) continue;
                    for (int k = 0; k < 8; ++k) {
                        int mm = masks[k];
                        if (mm == 0) continue;
                        _mm256_store_ps(scores + k * 8, fv[k]);
                        while (mm) {
                            int bit = __builtin_ctz((unsigned)mm);
                            mm &= (mm - 1);
                            uint32_t lr = (uint32_t)(k * 8 + bit);
                            heap_push(heap, hcnt, top_k, scores[lr], (int32_t)(row_base + lr));
                        }
                    }
                    continue;
                }
                for (int k = 0; k < 8; ++k) _mm256_store_ps(scores + k * 8, fv[k]);
            } else {
                score_tile_scalar(idx, &ws->qlut, t, valid, scores);
            }
#else
            score_tile_scalar(idx, &ws->qlut, t, valid, scores);
#endif
            if (ctx->out_scores) {
                memcpy(ctx->out_scores + row_base, scores, (size_t)valid * sizeof(float));
            } else {
                for (uint32_t lr = 0u; lr < valid; ++lr) {
                    heap_push(heap, hcnt, top_k, scores[lr], (int32_t)(row_base + lr));
                }
            }
        }
    }
}

typedef struct {
    const uint8_t *weights;
    WeightQuant qtype;
    const E08Q8KBlock *qx;
    const float *x;
    const int32_t *cands; /* NULL = full dense evaluation */
    float *out_logits;
    uint32_t count;
    uint32_t H;
    size_t row_bytes;
    int use_avx2;
    _Alignas(64) atomic_uint next_idx;
} Stage2Ctx;

static void stage2_worker(int tid, int n_threads, void *vctx) {
    (void)tid;
    (void)n_threads;
    Stage2Ctx *ctx = (Stage2Ctx *)vctx;
    uint32_t nb = ctx->H / QK_K;
    uint32_t cnt = ctx->count;

    for (;;) {
        uint32_t start = atomic_fetch_add_explicit(&ctx->next_idx, 64u, memory_order_relaxed);
        if (start >= cnt) break;
        uint32_t end = start + 64u;
        if (end > cnt) end = cnt;

        for (uint32_t k = start; k < end; ++k) {
            int32_t id = ctx->cands ? ctx->cands[k] : (int32_t)k;
            const uint8_t *rp = ctx->weights + (size_t)id * ctx->row_bytes;
            if (k + 2u < end) {
                int32_t nid = ctx->cands ? ctx->cands[k + 2u] : (int32_t)(k + 2u);
                E08_PREFETCH(ctx->weights + (size_t)nid * ctx->row_bytes);
            }
            float val = 0.0f;
            if (ctx->qtype == WT_Q4_K) {
#if E08_HAS_AVX2
                val = ctx->use_avx2 ? q4k_dot_q8k_avx2(rp, ctx->qx, nb)
                                    : q4k_dot_q8k_scalar(rp, ctx->qx, nb);
#else
                val = q4k_dot_q8k_scalar(rp, ctx->qx, nb);
#endif
            } else if (ctx->qtype == WT_Q6_K) {
#if E08_HAS_AVX2
                val = ctx->use_avx2 ? q6k_dot_q8k_avx2(rp, ctx->qx, nb)
                                    : q6k_dot_q8k_scalar(rp, ctx->qx, nb);
#else
                val = q6k_dot_q8k_scalar(rp, ctx->qx, nb);
#endif
            } else {
                const float *fr = (const float *)rp;
                for (uint32_t i = 0u; i < ctx->H; ++i) val += fr[i] * ctx->x[i];
            }
            ctx->out_logits[id] = val;
        }
    }
}

static void run_full_exact_lm_head(E08Pool *pool,
                                   const uint8_t *weights,
                                   WeightQuant qtype,
                                   uint32_t V,
                                   uint32_t H,
                                   size_t row_bytes,
                                   const float *x,
                                   E08Q8KBlock *qx,
                                   int use_avx2,
                                   float *out_logits) {
    if (qtype != WT_FP32) quantize_vec_q8k(x, H, qx);
    Stage2Ctx ctx;
    ctx.weights = weights;
    ctx.qtype = qtype;
    ctx.qx = qx;
    ctx.x = x;
    ctx.cands = NULL;
    ctx.out_logits = out_logits;
    ctx.count = V;
    ctx.H = H;
    ctx.row_bytes = row_bytes;
    ctx.use_avx2 = use_avx2;
    atomic_init(&ctx.next_idx, 0u);
    if (pool && pool->n_threads > 1u) e08_pool_run(pool, stage2_worker, &ctx);
    else stage2_worker(0, 1, &ctx);
}

static void run_univ_sieve_forward(E08Pool *pool,
                                   const UnivSieveIndex *idx,
                                   UnivSieveWs *ws,
                                   const uint8_t *weights,
                                   const float *x,
                                   int use_avx2,
                                   float *out_logits,
                                   double *out_s1_ms,
                                   double *out_s2_ms) {
    double t0 = e08_now_ms();
    build_query_lut(idx, x, &ws->qlut);
    memset(ws->heap_counts, 0, (size_t)ws->n_threads * sizeof(uint32_t));

    Stage1Ctx s1;
    s1.idx = idx;
    s1.ws = ws;
    s1.out_scores = NULL;
    s1.use_avx2 = use_avx2;
    atomic_init(&s1.next_tile, 0u);
    if (pool && pool->n_threads > 1u) e08_pool_run(pool, stage1_worker, &s1);
    else stage1_worker(0, 1, &s1);

    uint32_t nt = (pool && pool->n_threads > 1u) ? pool->n_threads : 1u;
    uint32_t c0 = ws->heap_counts[0];
    SieveHeapNode *h0 = ws->heaps;
    for (uint32_t t = 1u; t < nt; ++t) {
        uint32_t ct = ws->heap_counts[t];
        const SieveHeapNode *ht = ws->heaps + (size_t)t * ws->top_k;
        for (uint32_t i = 0u; i < ct; ++i) {
            heap_push(h0, &c0, ws->top_k, ht[i].score, ht[i].id);
        }
    }
    for (uint32_t i = 0u; i < c0; ++i) ws->cands[i] = h0[i].id;
    qsort(ws->cands, c0, sizeof(int32_t), cmp_i32_asc);
    double t1 = e08_now_ms();

    for (uint32_t i = 0u; i < idx->vocab_size; ++i) out_logits[i] = SIEVE_NEG_FILL;
    if (idx->qtype != WT_FP32) quantize_vec_q8k(x, idx->hidden_size, ws->qx);

    Stage2Ctx s2;
    s2.weights = weights;
    s2.qtype = idx->qtype;
    s2.qx = ws->qx;
    s2.x = x;
    s2.cands = ws->cands;
    s2.out_logits = out_logits;
    s2.count = c0;
    s2.H = idx->hidden_size;
    s2.row_bytes = idx->row_bytes;
    s2.use_avx2 = use_avx2;
    atomic_init(&s2.next_idx, 0u);
    if (pool && pool->n_threads > 1u) e08_pool_run(pool, stage2_worker, &s2);
    else stage2_worker(0, 1, &s2);
    double t2 = e08_now_ms();

    if (out_s1_ms) *out_s1_ms = t1 - t0;
    if (out_s2_ms) *out_s2_ms = t2 - t1;
}

/* ─────────────────────────── Quality Evaluation ─────────────────────────── */

typedef struct {
    int top1_match;
    uint32_t top64_recall;
    double kl_div;
} SieveQual;

static SieveQual eval_sieve_quality(const float *exact_logits,
                                    const float *sieve_logits,
                                    const int32_t *cands,
                                    uint32_t top_k,
                                    uint32_t V) {
    SieveQual q = {0, 0u, 0.0};
    int32_t exact_top1 = 0;
    float exact_best = exact_logits[0];
    int32_t sieve_top1 = 0;
    float sieve_best = sieve_logits[0];
    for (uint32_t i = 1u; i < V; ++i) {
        if (exact_logits[i] > exact_best) { exact_best = exact_logits[i]; exact_top1 = (int32_t)i; }
        if (sieve_logits[i] > sieve_best) { sieve_best = sieve_logits[i]; sieve_top1 = (int32_t)i; }
    }
    q.top1_match = (exact_top1 == sieve_top1) ? 1 : 0;

    /* Top-64 exact IDs */
    SieveHeapNode top64[64];
    uint32_t tcnt = 0u;
    for (uint32_t i = 0u; i < V; ++i) heap_push(top64, &tcnt, 64u, exact_logits[i], (int32_t)i);
    for (uint32_t i = 0u; i < tcnt; ++i) {
        int32_t key = top64[i].id;
        if (bsearch(&key, cands, top_k, sizeof(int32_t), cmp_i32_asc) != NULL) q.top64_recall++;
    }

    /* KL(P_exact || P_sieve_kept) = -log(sum_{i in top_k} exp(z_i - max)) + log(sum_all exp(z_i - max)) */
    double sum_all = 0.0, sum_keep = 0.0;
    for (uint32_t i = 0u; i < V; ++i) sum_all += exp((double)exact_logits[i] - (double)exact_best);
    for (uint32_t k = 0u; k < top_k; ++k) {
        int32_t id = cands[k];
        sum_keep += exp((double)exact_logits[id] - (double)exact_best);
    }
    double ratio = (sum_all > 0.0) ? (sum_keep / sum_all) : 1.0;
    q.kl_div = (ratio <= 1e-15) ? 34.5 : (ratio >= 1.0 ? 0.0 : -log(ratio));
    return q;
}

/* ─────────────────────────── Synthetic & Real Generators ─────────────────────────── */

typedef struct {
    uint8_t *w_q4k;
    uint32_t V;
    uint32_t H;
    size_t row_bytes;
    const float *out_norm;
    _Alignas(64) atomic_uint next_row;
} SynthGenCtx;

static void synth_gen_worker(int tid, int n_threads, void *vctx) {
    (void)n_threads;
    SynthGenCtx *ctx = (SynthGenCtx *)vctx;
    uint32_t H = ctx->H;
    float *row = (float *)malloc((size_t)H * sizeof(float));
    if (!row) return;

    for (;;) {
        uint32_t start = atomic_fetch_add_explicit(&ctx->next_row, 256u, memory_order_relaxed);
        if (start >= ctx->V) break;
        uint32_t end = start + 256u;
        if (end > ctx->V) end = ctx->V;
        for (uint32_t r = start; r < end; ++r) {
            uint64_t rng = 0x517CC1B727220A95ULL ^ ((uint64_t)r * 0x9E3779B97F4A7C15ULL) ^ (uint64_t)tid;
            /* Heavy-tailed channel scaling + Zipf row norm variation like real LLM embeddings */
            float row_scale = 0.04f + 0.06f / powf((float)(r % 1024u) + 1.0f, 0.25f);
            for (uint32_t i = 0u; i < H; ++i) {
                float u = e08_rand_normal(&rng);
                float ch = (i % 32u == 5u) ? 2.8f : 1.0f;
                row[i] = u * row_scale * ch / ctx->out_norm[i];
            }
            quantize_row_q4k(ctx->w_q4k + (size_t)r * ctx->row_bytes, row, H);
        }
    }
    free(row);
}

/* Minimal ASI v2 reader for real `token_embd.weight` & `output_norm.weight` */
typedef struct { uint32_t magic, version, arch_id, flags, n_sections, reserved; uint64_t total_size, section_table_offset; uint8_t id[24]; } AsiHdr;
typedef struct { uint32_t type, flags; uint64_t offset, size, checksum; } AsiSec;
typedef struct { uint32_t n_tensors, flags; uint64_t data_offset; } AsiWHdr;
typedef struct { char name[40]; uint32_t quant_type, layout_flags; uint64_t shape[2], data_offset, data_size; } AsiTensor;

static void run_real_asi_test(E08Pool *pool2, E08Pool *pool4) {
    const char *path = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi";
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        printf("[WARN] Could not open %s; skipping real-weight test.\n", path);
        return;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return; }
    const uint8_t *base = (const uint8_t *)mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED) return;

    const AsiHdr *hdr = (const AsiHdr *)base;
    const AsiSec *secs = (const AsiSec *)(base + hdr->section_table_offset);
    const AsiSec *wsec = NULL;
    for (uint32_t i = 0u; i < hdr->n_sections; ++i) {
        if (secs[i].type == 0x02u) wsec = &secs[i];
    }
    if (!wsec) { munmap((void *)(uintptr_t)base, (size_t)st.st_size); return; }

    const AsiWHdr *wh = (const AsiWHdr *)(base + wsec->offset);
    const AsiTensor *ts = (const AsiTensor *)(base + wsec->offset + sizeof(AsiWHdr));
    const uint8_t *wdata = base + wsec->offset + wh->data_offset;
    const AsiTensor *t_emb = NULL, *t_norm = NULL;
    for (uint32_t i = 0u; i < wh->n_tensors; ++i) {
        if (strcmp(ts[i].name, "token_embd.weight") == 0) t_emb = &ts[i];
        if (strcmp(ts[i].name, "output_norm.weight") == 0) t_norm = &ts[i];
    }
    if (!t_emb || !t_norm) { munmap((void *)(uintptr_t)base, (size_t)st.st_size); return; }

    const uint32_t V = 248320u, H = 1024u, top_k = 2048u;
    const uint8_t *w_q6k = wdata + t_emb->data_offset;
    const float *out_norm = (const float *)(wdata + t_norm->data_offset);

    printf("\n--- 1. Real Qwen3.5-0.8B `token_embd.weight` (V=%u, H=%u, Q6_K=%.1f MiB, K=%u) ---\n",
           V, H, (double)t_emb->data_size / (1024.0 * 1024.0), top_k);

    UnivSieveIndex *idx1 = univ_sieve_build(pool4, SIEVE_1BIT, WT_Q6_K, w_q6k, V, H, out_norm);
    UnivSieveIndex *idx2 = univ_sieve_build(pool4, SIEVE_2BIT, WT_Q6_K, w_q6k, V, H, out_norm);
    UnivSieveWs *ws4 = univ_sieve_ws_create(V, H, top_k, 4u);
    UnivSieveWs *ws2 = univ_sieve_ws_create(V, H, top_k, 2u);

    float *logits_ref   = (float *)malloc((size_t)V * sizeof(float));
    float *logits_sieve = (float *)malloc((size_t)V * sizeof(float));
    float *scores_sc    = (float *)malloc((size_t)V * sizeof(float));
    float *scores_av    = (float *)malloc((size_t)V * sizeof(float));
    float *x_act        = (float *)malloc((size_t)H * sizeof(float));
    float *emb_tmp      = (float *)malloc((size_t)H * sizeof(float));

    /* Parity check Scalar vs AVX2 on coarse scores */
    for (uint32_t i = 0u; i < H; ++i) x_act[i] = out_norm[i] * ((i & 1u) ? 0.5f : -0.3f);
    build_query_lut(idx1, x_act, &ws4->qlut);
    Stage1Ctx pctx = {idx1, ws4, scores_sc, 0, 0};
    atomic_init(&pctx.next_tile, 0u);
    stage1_worker(0, 1, &pctx);
    pctx.out_scores = scores_av;
    pctx.use_avx2 = E08_HAS_AVX2;
    atomic_init(&pctx.next_tile, 0u);
    stage1_worker(0, 1, &pctx);
    printf("  Scalar vs AVX2 Coarse Parity (1-bit): relL2 = %.3e\n", e08_rel_l2(scores_sc, scores_av, V));

    build_query_lut(idx2, x_act, &ws4->qlut);
    pctx.idx = idx2;
    pctx.out_scores = scores_sc;
    pctx.use_avx2 = 0;
    atomic_init(&pctx.next_tile, 0u);
    stage1_worker(0, 1, &pctx);
    pctx.out_scores = scores_av;
    pctx.use_avx2 = E08_HAS_AVX2;
    atomic_init(&pctx.next_tile, 0u);
    stage1_worker(0, 1, &pctx);
    printf("  Scalar vs AVX2 Coarse Parity (2-bit): relL2 = %.3e\n", e08_rel_l2(scores_sc, scores_av, V));

    /* Evaluate over 16 realistic semantic-aligned norm-weighted hidden states */
    const int n_q = 16;
    printf("  %-8s | %6s | %8s | %9s | %7s | %8s | %8s | %8s | %8s\n",
           "Mode", "RAM", "Top1%", "Top64Rec%", "KL", "Exact4T", "2T (ms)", "4T (ms)", "Speedup");
    printf("  ---------+--------+----------+-----------+---------+----------+----------+----------+--------\n");

    double exact_2t_ms = 0.0, exact_4t_ms = 0.0;
    uint64_t rng = 0x1122334455667788ULL;
    /* Pre-measure exact lm_head 2T and 4T */
    dequant_row_q6k(emb_tmp, w_q6k + (size_t)1000u * idx1->row_bytes, H);
    for (uint32_t i = 0u; i < H; ++i) x_act[i] = emb_tmp[i] * out_norm[i] * 8.0f;
    double te0 = e08_now_ms();
    for (int r = 0; r < 5; ++r) run_full_exact_lm_head(pool2, w_q6k, WT_Q6_K, V, H, idx1->row_bytes, x_act, ws2->qx, E08_HAS_AVX2, logits_ref);
    exact_2t_ms = (e08_now_ms() - te0) / 5.0;
    te0 = e08_now_ms();
    for (int r = 0; r < 5; ++r) run_full_exact_lm_head(pool4, w_q6k, WT_Q6_K, V, H, idx1->row_bytes, x_act, ws4->qx, E08_HAS_AVX2, logits_ref);
    exact_4t_ms = (e08_now_ms() - te0) / 5.0;

    UnivSieveIndex *idxs[2] = {idx1, idx2};
    const char *mnames[2] = {"1-bit", "2-bit"};
    for (int mi = 0; mi < 2; ++mi) {
        int top1_ok = 0;
        double rec64_sum = 0.0, kl_sum = 0.0;
        double ms_2t = 0.0, ms_4t = 0.0;
        rng = 0xABCDEF0123456789ULL;
        for (int q = 0; q < n_q; ++q) {
            uint32_t target = (uint32_t)(e08_splitmix64(&rng) % V);
            dequant_row_q6k(emb_tmp, w_q6k + (size_t)target * idx1->row_bytes, H);
            /* Combine target direction + norm-weighted residual noise (realistic logit margin) */
            float nrm = 0.0f;
            for (uint32_t i = 0u; i < H; ++i) nrm += emb_tmp[i] * emb_tmp[i];
            float inv_n = 1.0f / (sqrtf(nrm) + 1e-12f);
            for (uint32_t i = 0u; i < H; ++i) {
                x_act[i] = out_norm[i] * (6.5f * emb_tmp[i] * inv_n + 0.18f * e08_rand_normal(&rng));
            }
            run_full_exact_lm_head(pool4, w_q6k, WT_Q6_K, V, H, idx1->row_bytes, x_act, ws4->qx, E08_HAS_AVX2, logits_ref);

            double s1_2 = 0.0, s2_2 = 0.0, s1_4 = 0.0, s2_4 = 0.0;
            run_univ_sieve_forward(pool2, idxs[mi], ws2, w_q6k, x_act, E08_HAS_AVX2, logits_sieve, &s1_2, &s2_2);
            run_univ_sieve_forward(pool4, idxs[mi], ws4, w_q6k, x_act, E08_HAS_AVX2, logits_sieve, &s1_4, &s2_4);
            ms_2t += (s1_2 + s2_2);
            ms_4t += (s1_4 + s2_4);

            SieveQual sq = eval_sieve_quality(logits_ref, logits_sieve, ws4->cands, top_k, V);
            top1_ok += sq.top1_match;
            rec64_sum += (double)sq.top64_recall / 64.0;
            kl_sum += sq.kl_div;
        }
        ms_2t /= n_q;
        ms_4t /= n_q;
        printf("  %-8s | %5.1fM | %7.1f%% | %8.2f%% | %7.4f | %6.2fms | %6.2fms | %6.2fms | %6.2fx\n",
               mnames[mi], (double)idxs[mi]->sketch_bytes / (1024.0 * 1024.0),
               100.0 * top1_ok / n_q, 100.0 * rec64_sum / n_q, kl_sum / n_q,
               exact_4t_ms, ms_2t, ms_4t, exact_4t_ms / ms_4t);
    }
    (void)exact_2t_ms;

    free(logits_ref); free(logits_sieve); free(scores_sc); free(scores_av);
    free(x_act); free(emb_tmp);
    univ_sieve_ws_free(ws2);
    univ_sieve_ws_free(ws4);
    univ_sieve_free(idx1);
    univ_sieve_free(idx2);
    munmap((void *)(uintptr_t)base, (size_t)st.st_size);
}

int main(void) {
    printf("=== Exp 8B: Arbitrary-Dimension Sieve (H=1024..4096) + Multi-Threaded Dense Sieve ===\n");
    printf("Build ISA: %s | Host AVX2+FMA+F16C: %s | Online CPUs: %u\n",
           e08_build_isa_name(),
           e08_host_has_avx2_fma_f16c() ? "yes" : "no",
           e08_online_cpus());

    E08Pool pool2, pool4;
    e08_pool_init(&pool2, 2u);
    e08_pool_init(&pool4, 4u);

    /* Part 1: Real Qwen3.5-0.8B token_embd.weight */
    run_real_asi_test(&pool2, &pool4);

    /* Part 2: Arbitrary-Dimension Matrix Sweep (H = 1024..4096, V = 32k / 128k / 256k, Q4_K lm_head) */
    typedef struct { const char *tag; uint32_t H; uint32_t V; uint32_t top_k; } SieveCase;
    const SieveCase cases[] = {
        {"Qwen3.5-0.8B", 1024u, 256000u, 2048u},
        {"Gemma2-2B",    2560u, 256000u, 2048u},
        {"Llama3.2-3B",  3072u, 128256u, 2048u},
        {"Mistral-7B",   4096u,  32000u, 1024u},
        {"Llama3-8B",    4096u, 128256u, 2048u},
        {"Scale-4K-256k",4096u, 256000u, 2048u},
        {"Mid-2K-128k",  2048u, 128256u, 2048u},
    };

    printf("\n--- 2. Arbitrary-Dimension Multi-Threaded Dense Sieve Sweep (Q4_K Exact lm_head) ---\n");
    printf("%-13s | %4s | %6s | %-5s | %6s | %6s | %6s | %7s | %6s | %7s | %7s | %7s | %6s\n",
           "Shape", "H", "V", "Mode", "WtMiB", "SvMiB", "Top1%", "Top64%", "KL", "Ex4T", "Sv2T", "Sv4T", "SpdUp");
    printf("--------------+------+--------+-------+--------+--------+--------+---------+--------+---------+---------+---------+-------\n");

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        uint32_t H = cases[ci].H;
        uint32_t V = cases[ci].V;
        uint32_t K = cases[ci].top_k;
        size_t row_bytes = (size_t)(H / QK_K) * Q4K_BLOCK_BYTES;
        size_t w_bytes = (size_t)V * row_bytes;

        uint8_t *w_q4k = (uint8_t *)e08_aligned_alloc(64u, w_bytes);
        e08_madvise_hugepage(w_q4k, w_bytes);
        float *out_norm = (float *)malloc((size_t)H * sizeof(float));
        float *x_act = (float *)malloc((size_t)H * sizeof(float));
        float *emb_tmp = (float *)malloc((size_t)H * sizeof(float));
        float *logits_ref = (float *)malloc((size_t)V * sizeof(float));
        float *logits_sv  = (float *)malloc((size_t)V * sizeof(float));
        if (!w_q4k || !out_norm || !x_act || !emb_tmp || !logits_ref || !logits_sv) {
            fprintf(stderr, "Alloc failed at H=%u V=%u\n", H, V);
            free(logits_sv); free(logits_ref); free(emb_tmp); free(x_act); free(out_norm); e08_aligned_free(w_q4k);
            continue;
        }

        uint64_t rng = 0x9988776655443322ULL + ci;
        for (uint32_t i = 0u; i < H; ++i) {
            out_norm[i] = 0.8f + 1.2f * e08_rand_u01(&rng);
            if (i % 16u == 7u) out_norm[i] *= 2.5f;
        }
        SynthGenCtx gctx = {w_q4k, V, H, row_bytes, out_norm, 0};
        atomic_init(&gctx.next_row, 0u);
        e08_pool_run(&pool4, synth_gen_worker, &gctx);

        UnivSieveWs *ws2 = univ_sieve_ws_create(V, H, K, 2u);
        UnivSieveWs *ws4 = univ_sieve_ws_create(V, H, K, 4u);

        /* Warmup & measure exact Q4_K lm_head at 4T */
        for (uint32_t i = 0u; i < H; ++i) x_act[i] = e08_rand_normal(&rng) * out_norm[i];
        run_full_exact_lm_head(&pool4, w_q4k, WT_Q4_K, V, H, row_bytes, x_act, ws4->qx, E08_HAS_AVX2, logits_ref);
        double te0 = e08_now_ms();
        const int ex_iters = (V >= 128000u && H >= 3072u) ? 3 : 5;
        for (int r = 0; r < ex_iters; ++r) {
            run_full_exact_lm_head(&pool4, w_q4k, WT_Q4_K, V, H, row_bytes, x_act, ws4->qx, E08_HAS_AVX2, logits_ref);
        }
        double exact_4t_ms = (e08_now_ms() - te0) / (double)ex_iters;

        SieveMode modes[2] = {SIEVE_1BIT, SIEVE_2BIT};
        for (int mi = 0; mi < 2; ++mi) {
            UnivSieveIndex *idx = univ_sieve_build(&pool4, modes[mi], WT_Q4_K, w_q4k, V, H, out_norm);
            const int n_q = 8;
            int top1_ok = 0;
            double rec64_sum = 0.0, kl_sum = 0.0;
            double ms_2t = 0.0, ms_4t = 0.0;

            for (int q = 0; q < n_q; ++q) {
                uint32_t tgt = (uint32_t)(e08_splitmix64(&rng) % V);
                dequant_row_q4k(emb_tmp, w_q4k + (size_t)tgt * row_bytes, H);
                float nrm = 0.0f;
                for (uint32_t i = 0u; i < H; ++i) nrm += emb_tmp[i] * emb_tmp[i];
                float inv_n = 1.0f / (sqrtf(nrm) + 1e-12f);
                for (uint32_t i = 0u; i < H; ++i) {
                    x_act[i] = out_norm[i] * (8.5f * emb_tmp[i] * inv_n + 0.16f * e08_rand_normal(&rng));
                }
                run_full_exact_lm_head(&pool4, w_q4k, WT_Q4_K, V, H, row_bytes, x_act, ws4->qx, E08_HAS_AVX2, logits_ref);

                double s1_2 = 0.0, s2_2 = 0.0, s1_4 = 0.0, s2_4 = 0.0;
                run_univ_sieve_forward(&pool2, idx, ws2, w_q4k, x_act, E08_HAS_AVX2, logits_sv, &s1_2, &s2_2);
                run_univ_sieve_forward(&pool4, idx, ws4, w_q4k, x_act, E08_HAS_AVX2, logits_sv, &s1_4, &s2_4);
                ms_2t += (s1_2 + s2_2);
                ms_4t += (s1_4 + s2_4);

                SieveQual sq = eval_sieve_quality(logits_ref, logits_sv, ws4->cands, K, V);
                top1_ok += sq.top1_match;
                rec64_sum += (double)sq.top64_recall / 64.0;
                kl_sum += sq.kl_div;
            }
            ms_2t /= n_q;
            ms_4t /= n_q;
            printf("%-13s | %4u | %6u | %-5s | %5.1fM | %5.1fM | %5.1f%% | %6.2f%% | %6.4f | %5.2fms | %5.2fms | %5.2fms | %5.2fx\n",
                   cases[ci].tag, H, V, (modes[mi] == SIEVE_1BIT) ? "1-bit" : "2-bit",
                   (double)w_bytes / (1024.0 * 1024.0),
                   (double)idx->sketch_bytes / (1024.0 * 1024.0),
                   100.0 * top1_ok / n_q, 100.0 * rec64_sum / n_q, kl_sum / n_q,
                   exact_4t_ms, ms_2t, ms_4t, exact_4t_ms / ms_4t);
            univ_sieve_free(idx);
        }

        univ_sieve_ws_free(ws2);
        univ_sieve_ws_free(ws4);
        free(logits_sv); free(logits_ref); free(emb_tmp); free(x_act); free(out_norm);
        e08_aligned_free(w_q4k);
    }

    e08_pool_destroy(&pool2);
    e08_pool_destroy(&pool4);
    return 0;
}
