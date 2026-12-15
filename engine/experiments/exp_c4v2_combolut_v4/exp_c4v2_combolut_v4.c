/*
 * exp_c4v2_combolut_v4.c — Exp C4-v2: Q3_COMBOLUT_V4 & Q2_COMBOLUT_V4
 *
 * Tests whether Block-64 FWHT pre-rotation + Lloyd-Max bit-plane weights +
 * activation-weighted least-squares scale refit (with 2-iter discrete code
 * refinement) fix 3.25-bit accuracy with zero inner-loop slowdown, and validates
 * end-to-end 24-layer teacher-forced perplexity on Qwen3.5-0.8B.
 *
 * Zero edits to source/engine/asi/ or source/engine/runtime/.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "asi_v2.h"
#include "asi_platform.h"
#include "asi_cpu.h"
#include "asi_pool.h"
#include "q4k.h"
#include "lila_asi.h"
#include "asi_tokenizer.h"
#include "lila_lm_head_candidate.h"

#include <immintrin.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline double now_ns_d(void) { return (double)asi_monotonic_ns(); }

static int cmp_double(const void *a, const void *b)
{
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static inline const uint8_t *tensor_data(const AsiV2Cartridge *cart, const AsiV2TensorEntry *t)
{
    return cart->weights_data + t->data_offset;
}

static const AsiV2TensorEntry *must_t(const AsiV2Cartridge *c, const char *name)
{
    const AsiV2TensorEntry *t = asi_v2_find_tensor(c, name);
    if (!t) { fprintf(stderr, "Missing tensor %s\n", name); exit(1); }
    return t;
}

static void lhc_asi_dispatch(void *pool_opaque, LilaLhcTaskFn fn, void *ctx)
{
    AsiThreadPool *pool = (AsiThreadPool *)pool_opaque;
    if (pool) asi_pool_run(pool, fn, ctx);
    else fn(0, 1, ctx);
}

/* ───────────────────── Fast Math & Layer Helpers ───────────────────── */

static inline __m256 c4v2_expf_avx2(__m256 x)
{
    x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.0f)), _mm256_set1_ps(-88.0f));
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    __m256 n = _mm256_floor_ps(_mm256_fmadd_ps(x, log2e, half));
    x = _mm256_fnmadd_ps(n, ln2_hi, x);
    x = _mm256_fnmadd_ps(n, ln2_lo, x);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), x);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));
    __m256i emm0 = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(emm0));
}

static inline float fast_silu(float x) { return x / (1.0f + expf(-x)); }
static inline float fast_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float fast_softplus(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

static inline void fast_silu_mul_vec(float *gate, const float *up, uint32_t n)
{
    uint32_t i = 0;
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg = _mm256_set1_ps(-0.0f);
    for (; i + 7 < n; i += 8) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 u = _mm256_loadu_ps(up + i);
        __m256 e = c4v2_expf_avx2(_mm256_xor_ps(g, neg));
        __m256 sig = _mm256_div_ps(g, _mm256_add_ps(one, e));
        _mm256_storeu_ps(gate + i, _mm256_mul_ps(sig, u));
    }
    for (; i < n; ++i) gate[i] = fast_silu(gate[i]) * up[i];
}

static inline void fast_silu_mul_out_vec(float *out, const float *gate, uint32_t n)
{
    uint32_t i = 0;
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg = _mm256_set1_ps(-0.0f);
    for (; i + 7 < n; i += 8) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 o = _mm256_loadu_ps(out + i);
        __m256 e = c4v2_expf_avx2(_mm256_xor_ps(g, neg));
        __m256 sig = _mm256_div_ps(g, _mm256_add_ps(one, e));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(o, sig));
    }
    for (; i < n; ++i) out[i] *= fast_silu(gate[i]);
}

static inline float asi_softmax_f32_inplace(float *scores, uint32_t len, float max_score)
{
    float sum_exp = 0.0f;
    uint32_t p = 0;
    __m256 vmax = _mm256_set1_ps(max_score);
    __m256 vsum = _mm256_setzero_ps();
    for (; p + 7 < len; p += 8) {
        __m256 e = c4v2_expf_avx2(_mm256_sub_ps(_mm256_loadu_ps(scores + p), vmax));
        _mm256_storeu_ps(scores + p, e);
        vsum = _mm256_add_ps(vsum, e);
    }
    sum_exp = lila_hsum_f32_avx2(vsum);
    for (; p < len; ++p) {
        float e = expf(scores[p] - max_score);
        scores[p] = e;
        sum_exp += e;
    }
    return 1.0f / sum_exp;
}

static inline void asi_mul_sigmoid_vec(float *oh, const float *gh, uint32_t n)
{
    uint32_t d = 0;
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg = _mm256_set1_ps(-0.0f);
    for (; d + 7 < n; d += 8) {
        __m256 gv = _mm256_loadu_ps(gh + d);
        __m256 ov = _mm256_loadu_ps(oh + d);
        __m256 e = c4v2_expf_avx2(_mm256_xor_ps(gv, neg));
        __m256 sig = _mm256_div_ps(one, _mm256_add_ps(one, e));
        _mm256_storeu_ps(oh + d, _mm256_mul_ps(ov, sig));
    }
    for (; d < n; ++d) oh[d] *= fast_sigmoid(gh[d]);
}

static void rmsnorm(float *out, const float *x, const float *w, uint32_t n, float eps)
{
    float ss = 0.0f;
    if ((n & 7u) == 0u) {
        __m256 vss = _mm256_setzero_ps();
        for (uint32_t i = 0; i < n; i += 8) {
            __m256 vx = _mm256_loadu_ps(x + i);
            vss = _mm256_fmadd_ps(vx, vx, vss);
        }
        ss = lila_hsum_f32_avx2(vss);
    } else {
        for (uint32_t i = 0; i < n; ++i) ss += x[i] * x[i];
    }
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    uint32_t i = 0;
    __m256 vinv = _mm256_set1_ps(inv);
    for (; i + 7 < n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vw = _mm256_loadu_ps(w + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
    }
    for (; i < n; ++i) out[i] = (x[i] * inv) * w[i];
}

static void apply_rope_neox_partial(float *vec, uint32_t rope_dim, uint32_t pos, const float *inv_freq)
{
    uint32_t half = rope_dim / 2;
    for (uint32_t i = 0; i < half; ++i) {
        float angle = (float)pos * inv_freq[i];
        float c = cosf(angle), s = sinf(angle);
        float x0 = vec[i], x1 = vec[i + half];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x0 * s + x1 * c;
    }
}

static double cosine_sim(const float *a, const float *b, size_t n)
{
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double da = a[i], db = b[i];
        dot += da * db;
        na += da * da;
        nb += db * db;
    }
    double denom = sqrt(na * nb);
    return (denom > 0.0) ? (dot / denom) : 0.0;
}

/* ───────────────────── Block-64 Orthonormal FWHT (1/8 * H_64) ───────────────────── */

static inline void fwht64_f32(float *v)
{
    /* Stages 1, 2, 4 */
    for (int i = 0; i < 64; i += 2) {
        float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
    for (int i = 0; i < 64; i += 4) {
        float a0 = v[i], b0 = v[i + 2]; v[i] = a0 + b0; v[i + 2] = a0 - b0;
        float a1 = v[i + 1], b1 = v[i + 3]; v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
    for (int i = 0; i < 64; i += 8) {
        for (int j = 0; j < 4; ++j) {
            float a = v[i + j], b = v[i + j + 4];
            v[i + j] = a + b; v[i + j + 4] = a - b;
        }
    }
    /* Stages 8, 16, 32 in AVX2 + scale by 1/8 = 0.125f */
    __m256 r0 = _mm256_loadu_ps(v +  0), r1 = _mm256_loadu_ps(v +  8);
    __m256 r2 = _mm256_loadu_ps(v + 16), r3 = _mm256_loadu_ps(v + 24);
    __m256 r4 = _mm256_loadu_ps(v + 32), r5 = _mm256_loadu_ps(v + 40);
    __m256 r6 = _mm256_loadu_ps(v + 48), r7 = _mm256_loadu_ps(v + 56);

    __m256 t0, t1;
    t0 = _mm256_add_ps(r0, r1); t1 = _mm256_sub_ps(r0, r1); r0 = t0; r1 = t1;
    t0 = _mm256_add_ps(r2, r3); t1 = _mm256_sub_ps(r2, r3); r2 = t0; r3 = t1;
    t0 = _mm256_add_ps(r4, r5); t1 = _mm256_sub_ps(r4, r5); r4 = t0; r5 = t1;
    t0 = _mm256_add_ps(r6, r7); t1 = _mm256_sub_ps(r6, r7); r6 = t0; r7 = t1;

    t0 = _mm256_add_ps(r0, r2); t1 = _mm256_sub_ps(r0, r2); r0 = t0; r2 = t1;
    t0 = _mm256_add_ps(r1, r3); t1 = _mm256_sub_ps(r1, r3); r1 = t0; r3 = t1;
    t0 = _mm256_add_ps(r4, r6); t1 = _mm256_sub_ps(r4, r6); r4 = t0; r6 = t1;
    t0 = _mm256_add_ps(r5, r7); t1 = _mm256_sub_ps(r5, r7); r5 = t0; r7 = t1;

    const __m256 sc = _mm256_set1_ps(0.125f);
    _mm256_storeu_ps(v +  0, _mm256_mul_ps(_mm256_add_ps(r0, r4), sc));
    _mm256_storeu_ps(v + 32, _mm256_mul_ps(_mm256_sub_ps(r0, r4), sc));
    _mm256_storeu_ps(v +  8, _mm256_mul_ps(_mm256_add_ps(r1, r5), sc));
    _mm256_storeu_ps(v + 40, _mm256_mul_ps(_mm256_sub_ps(r1, r5), sc));
    _mm256_storeu_ps(v + 16, _mm256_mul_ps(_mm256_add_ps(r2, r6), sc));
    _mm256_storeu_ps(v + 48, _mm256_mul_ps(_mm256_sub_ps(r2, r6), sc));
    _mm256_storeu_ps(v + 24, _mm256_mul_ps(_mm256_add_ps(r3, r7), sc));
    _mm256_storeu_ps(v + 56, _mm256_mul_ps(_mm256_sub_ps(r3, r7), sc));
}

/* ───────────────────── Fast Q4_REPACK Quantize (No Uncached CPUID) ───────────────────── */

static inline void quantize_vec_q8_64_fast_strided(LilaQ8_64Block *dst, int dst_stride, const float *vec, int cols)
{
    int n_blk = (cols + Q4_REPACK_GROUP_SIZE - 1) / Q4_REPACK_GROUP_SIZE;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m128i ones8 = _mm_set1_epi8(1);
    const __m128i ones16_128 = _mm_set1_epi16(1);

    for (int b = 0; b < n_blk; ++b) {
        LilaQ8_64Block *out_b = dst + (size_t)b * (size_t)dst_stride;
        int base = b * Q4_REPACK_GROUP_SIZE;
        int avail = cols - base;
        if (avail >= Q4_REPACK_GROUP_SIZE) {
            const float *vp = vec + base;
            __m256 vmax = _mm256_setzero_ps();
            for (int sb = 0; sb < 2; ++sb) {
                const float *sp = vp + sb * 32;
                __m256 m0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(sp + 0));
                __m256 m1 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(sp + 8));
                __m256 m2 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(sp + 16));
                __m256 m3 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(sp + 24));
                vmax = _mm256_max_ps(vmax, _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3)));
            }
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
            float amax = _mm_cvtss_f32(m128);
            float d = amax / 127.0f;
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            out_b->d = d;
            __m256 vid = _mm256_set1_ps(id);
            int32_t sum_q = 0;
            for (int sb = 0; sb < 2; ++sb) {
                const float *sp = vp + sb * 32;
                __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(sp + 0), vid));
                __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(sp + 8), vid));
                __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(sp + 16), vid));
                __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(sp + 24), vid));
                __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
                __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
                __m256i q8  = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
                _mm256_store_si256((__m256i *)(out_b->qs + sb * 32), q8);
                __m128i qlo = _mm256_castsi256_si128(q8);
                __m128i qhi = _mm256_extracti128_si256(q8, 1);
                __m128i h0 = _mm_madd_epi16(_mm_maddubs_epi16(ones8, qlo), ones16_128);
                __m128i h1 = _mm_madd_epi16(_mm_maddubs_epi16(ones8, qhi), ones16_128);
                __m128i ht = _mm_add_epi32(h0, h1);
                ht = _mm_hadd_epi32(ht, ht);
                ht = _mm_hadd_epi32(ht, ht);
                sum_q += _mm_cvtsi128_si32(ht);
            }
            out_b->bias = -8.0f * d * (float)sum_q;
        } else {
            float amax = 0.0f;
            for (int l = 0; l < avail; ++l) {
                float av = fabsf(vec[base + l]);
                if (av > amax) amax = av;
            }
            float d = amax / 127.0f;
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            out_b->d = d;
            int32_t sum_q = 0;
            for (int l = 0; l < avail; ++l) {
                int q = (int)lrintf(vec[base + l] * id);
                if (q > 127) q = 127; else if (q < -127) q = -127;
                out_b->qs[l] = (int8_t)q;
                sum_q += q;
            }
            for (int l = avail; l < Q4_REPACK_GROUP_SIZE; ++l) out_b->qs[l] = 0;
            out_b->bias = -8.0f * d * (float)sum_q;
        }
    }
}

static inline void quantize_vec_q8_64_fast(LilaQ8_64Block *dst, const float *vec, int cols)
{
    quantize_vec_q8_64_fast_strided(dst, 1, vec, cols);
}

/* ───────────────────── ComboLUT Layouts & Constants ───────────────────── */

#define Q3_V3_TILE_ROWS 64
#define Q3_V3_BLK_COLS  64
#define Q3_V3_BLK_BYTES 1664 /* 16 * 96 + 128 = 3.25 bpw */

#define Q2_V4_TILE_ROWS 64
#define Q2_V4_BLK_COLS  64
#define Q2_V4_BLK_BYTES 1152 /* 16 * 64 + 128 = 2.25 bpw */

/* Lloyd-Max bit-plane weights */
#define Q3_LM_A0 0.3297f
#define Q3_LM_A1 0.6237f
#define Q3_LM_A2 1.1242f

#define Q2_LM_A0 0.5288f
#define Q2_LM_A1 0.9816f

/* Fixed-point integer weights: round(a_k * 4096) */
#define Q3_LM_W0 1350
#define Q3_LM_W1 2555
#define Q3_LM_W2 4605

#define Q2_LM_W0 2166
#define Q2_LM_W1 4021

typedef struct {
    _Alignas(16) uint8_t lut[16][16]; /* unsigned uint8 = signed_i8 + 128 in [1, 255] */
    float xs;
} Q3V3LutBlock;

/* ───────────────────── Offline Quantizers (V3, V4a, V4b, V4c, Q2_V4) ───────────────────── */

static void quant_group64_q3_uniform(const float *w, int avail, int search_steps, uint16_t *out_step, int q3_out[64])
{
    float buf[64];
    double ss = 0.0;
    for (int i = 0; i < avail; ++i) { buf[i] = w[i]; ss += (double)w[i] * (double)w[i]; }
    for (int i = avail; i < 64; ++i) buf[i] = 0.0f;
    if (ss == 0.0) {
        *out_step = 0u;
        for (int i = 0; i < 64; ++i) q3_out[i] = 3;
        return;
    }
    float stdw = (float)sqrt(ss / (double)(avail > 0 ? avail : 1)) + 1e-12f;
    float step0 = 0.5860f * stdw;
    int steps = (search_steps > 1) ? search_steps : 1;
    uint16_t best_step = 0u;
    double best_err = 1e300;
    int best_q[64];
    for (int si = 0; si < steps; ++si) {
        float mul = (steps == 1) ? 1.0f : (0.72f + 0.52f * (float)si / (float)(steps - 1));
        float st_try = step0 * mul;
        float inv_st = (st_try > 0.0f) ? (1.0f / st_try) : 0.0f;
        int q_cur[64];
        double num = 0.0, den = 0.0;
        for (int i = 0; i < avail; ++i) {
            int q = (int)floorf(buf[i] * inv_st + 4.0f);
            if (q < 0) q = 0; else if (q > 7) q = 7;
            q_cur[i] = q;
            double vq = (double)q - 3.5;
            num += (double)buf[i] * vq;
            den += vq * vq;
        }
        for (int i = avail; i < 64; ++i) q_cur[i] = 3;
        float st_opt = (steps > 1 && den > 0.0) ? (float)(num / den) : st_try;
        if (st_opt <= 0.0f) st_opt = st_try;
        uint16_t st16 = fp32_to_fp16(st_opt);
        float st_val = fp16_to_fp32(st16);
        if (steps > 1 && st_val > 0.0f) {
            float inv_sv = 1.0f / st_val;
            for (int i = 0; i < avail; ++i) {
                int q = (int)floorf(buf[i] * inv_sv + 4.0f);
                if (q < 0) q = 0; else if (q > 7) q = 7;
                q_cur[i] = q;
            }
        }
        double err = 0.0;
        for (int i = 0; i < avail; ++i) {
            double diff = (double)buf[i] - (double)st_val * ((double)q_cur[i] - 3.5);
            err += diff * diff;
        }
        if (err < best_err) {
            best_err = err;
            best_step = st16;
            memcpy(best_q, q_cur, sizeof(best_q));
        }
    }
    *out_step = best_step;
    memcpy(q3_out, best_q, sizeof(best_q));
}

/* Quantize 64-element block using 8-level Lloyd-Max centroids; optional diagonal Hessian h[64] + 2-iter refine */
static void quant_group64_q3_lloydmax(const float w[64], const float *h, int refine_iters,
                                      uint16_t *out_scale, int q3_out[64])
{
    static const float c8[8] = {
        -Q3_LM_A2 - Q3_LM_A1 - Q3_LM_A0, /* 0: -2.0776 */
        -Q3_LM_A2 - Q3_LM_A1 + Q3_LM_A0, /* 1: -1.4182 */
        -Q3_LM_A2 + Q3_LM_A1 - Q3_LM_A0, /* 2: -0.8302 */
        -Q3_LM_A2 + Q3_LM_A1 + Q3_LM_A0, /* 3: -0.1708 */
         Q3_LM_A2 - Q3_LM_A1 - Q3_LM_A0, /* 4: +0.1708 */
         Q3_LM_A2 - Q3_LM_A1 + Q3_LM_A0, /* 5: +0.8302 */
         Q3_LM_A2 + Q3_LM_A1 - Q3_LM_A0, /* 6: +1.4182 */
         Q3_LM_A2 + Q3_LM_A1 + Q3_LM_A0  /* 7: +2.0776 */
    };
    double ss = 0.0;
    for (int i = 0; i < 64; ++i) ss += (double)w[i] * (double)w[i];
    if (ss == 0.0) {
        *out_scale = 0u;
        for (int i = 0; i < 64; ++i) q3_out[i] = 3;
        return;
    }
    float stdw = (float)sqrt(ss / 64.0) + 1e-12f;

    uint16_t best_sc16 = 0u;
    double best_err = 1e300;
    int best_q[64];

    for (int si = 0; si < 9; ++si) {
        float sc = stdw * (0.72f + 0.56f * (float)si / 8.0f);
        int q_cur[64];
        for (int it = 0; it <= refine_iters; ++it) {
            float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            double num = 0.0, den = 0.0;
            for (int i = 0; i < 64; ++i) {
                float u = w[i] * inv_sc;
                int best_k = 0;
                float best_d = fabsf(u - c8[0]);
                for (int k = 1; k < 8; ++k) {
                    float d = fabsf(u - c8[k]);
                    if (d < best_d) { best_d = d; best_k = k; }
                }
                q_cur[i] = best_k;
                double wi = h ? (double)h[i] : 1.0;
                num += wi * (double)w[i] * (double)c8[best_k];
                den += wi * (double)c8[best_k] * (double)c8[best_k];
            }
            if (den > 0.0 && num > 0.0) sc = (float)(num / den);
        }
        uint16_t sc16 = fp32_to_fp16(sc);
        float sc_q = fp16_to_fp32(sc16);
        if (sc_q > 0.0f && refine_iters > 0) {
            float inv_sq = 1.0f / sc_q;
            for (int i = 0; i < 64; ++i) {
                float u = w[i] * inv_sq;
                int best_k = 0;
                float best_d = fabsf(u - c8[0]);
                for (int k = 1; k < 8; ++k) {
                    float d = fabsf(u - c8[k]);
                    if (d < best_d) { best_d = d; best_k = k; }
                }
                q_cur[i] = best_k;
            }
        }
        double err = 0.0;
        for (int i = 0; i < 64; ++i) {
            double wi = h ? (double)h[i] : 1.0;
            double diff = (double)w[i] - (double)sc_q * (double)c8[q_cur[i]];
            err += wi * diff * diff;
        }
        if (err < best_err) {
            best_err = err;
            best_sc16 = sc16;
            memcpy(best_q, q_cur, sizeof(best_q));
        }
    }
    *out_scale = best_sc16;
    memcpy(q3_out, best_q, sizeof(best_q));
}

/* Quantize 64-element block using 4-level Lloyd-Max centroids; optional diagonal Hessian h[64] + 2-iter refine */
static void quant_group64_q2_lloydmax(const float w[64], const float *h, int refine_iters,
                                      uint16_t *out_scale, int q2_out[64])
{
    static const float c4[4] = {
        -Q2_LM_A1 - Q2_LM_A0, /* 0: -1.5104 */
        -Q2_LM_A1 + Q2_LM_A0, /* 1: -0.4528 */
         Q2_LM_A1 - Q2_LM_A0, /* 2: +0.4528 */
         Q2_LM_A1 + Q2_LM_A0  /* 3: +1.5104 */
    };
    double ss = 0.0;
    for (int i = 0; i < 64; ++i) ss += (double)w[i] * (double)w[i];
    if (ss == 0.0) {
        *out_scale = 0u;
        for (int i = 0; i < 64; ++i) q2_out[i] = 1;
        return;
    }
    float stdw = (float)sqrt(ss / 64.0) + 1e-12f;

    uint16_t best_sc16 = 0u;
    double best_err = 1e300;
    int best_q[64];

    for (int si = 0; si < 9; ++si) {
        float sc = stdw * (0.72f + 0.56f * (float)si / 8.0f);
        int q_cur[64];
        for (int it = 0; it <= refine_iters; ++it) {
            float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            double num = 0.0, den = 0.0;
            for (int i = 0; i < 64; ++i) {
                float u = w[i] * inv_sc;
                int best_k = 0;
                float best_d = fabsf(u - c4[0]);
                for (int k = 1; k < 4; ++k) {
                    float d = fabsf(u - c4[k]);
                    if (d < best_d) { best_d = d; best_k = k; }
                }
                q_cur[i] = best_k;
                double wi = h ? (double)h[i] : 1.0;
                num += wi * (double)w[i] * (double)c4[best_k];
                den += wi * (double)c4[best_k] * (double)c4[best_k];
            }
            if (den > 0.0 && num > 0.0) sc = (float)(num / den);
        }
        uint16_t sc16 = fp32_to_fp16(sc);
        float sc_q = fp16_to_fp32(sc16);
        if (sc_q > 0.0f && refine_iters > 0) {
            float inv_sq = 1.0f / sc_q;
            for (int i = 0; i < 64; ++i) {
                float u = w[i] * inv_sq;
                int best_k = 0;
                float best_d = fabsf(u - c4[0]);
                for (int k = 1; k < 4; ++k) {
                    float d = fabsf(u - c4[k]);
                    if (d < best_d) { best_d = d; best_k = k; }
                }
                q_cur[i] = best_k;
            }
        }
        double err = 0.0;
        for (int i = 0; i < 64; ++i) {
            double wi = h ? (double)h[i] : 1.0;
            double diff = (double)w[i] - (double)sc_q * (double)c4[q_cur[i]];
            err += wi * diff * diff;
        }
        if (err < best_err) {
            best_err = err;
            best_sc16 = sc16;
            memcpy(best_q, q_cur, sizeof(best_q));
        }
    }
    *out_scale = best_sc16;
    memcpy(q2_out, best_q, sizeof(best_q));
}

/* mode: 0 = V3 (no FWHT, uniform), 1 = V4a (FWHT, uniform), 2 = V4b (FWHT, Lloyd-Max), 3 = V4c (FWHT, Lloyd-Max + Hess + refine) */
static void requant_q3_combolut(const float *src_f32, int rows, int cols, int mode, const float *hess_blk64, uint8_t *dst)
{
    int n_tiles = (rows + Q3_V3_TILE_ROWS - 1) / Q3_V3_TILE_ROWS;
    int n_blk64 = (cols + Q3_V3_BLK_COLS - 1) / Q3_V3_BLK_COLS;
    size_t tile_bytes = (size_t)n_blk64 * Q3_V3_BLK_BYTES;
    memset(dst, 0, (size_t)n_tiles * tile_bytes);

    for (int tile = 0; tile < n_tiles; ++tile) {
        int r_base = tile * Q3_V3_TILE_ROWS;
        int valid = rows - r_base;
        if (valid > Q3_V3_TILE_ROWS) valid = Q3_V3_TILE_ROWS;
        uint8_t *tp = dst + (size_t)tile * tile_bytes;

        for (int lr = 0; lr < valid; ++lr) {
            int r = r_base + lr;
            int bo = lr & 31;
            int sh = (lr >= 32) ? 4 : 0;
            const float *row_in = src_f32 + (size_t)r * (size_t)cols;

            for (int blk = 0; blk < n_blk64; ++blk) {
                int base = blk * Q3_V3_BLK_COLS;
                int avail = cols - base;
                if (avail > Q3_V3_BLK_COLS) avail = Q3_V3_BLK_COLS;

                float wblk[64];
                if (avail == 64) memcpy(wblk, row_in + base, 64 * sizeof(float));
                else {
                    memcpy(wblk, row_in + base, (size_t)avail * sizeof(float));
                    memset(wblk + avail, 0, (size_t)(64 - avail) * sizeof(float));
                }
                if (mode >= 1) fwht64_f32(wblk);

                uint16_t sc16 = 0;
                int q3[64];
                if (mode <= 1) {
                    quant_group64_q3_uniform(wblk, (mode == 0) ? avail : 64, 8, &sc16, q3);
                } else if (mode == 2) {
                    quant_group64_q3_lloydmax(wblk, NULL, 0, &sc16, q3);
                } else {
                    const float *hb = hess_blk64 ? (hess_blk64 + (size_t)blk * 64u) : NULL;
                    quant_group64_q3_lloydmax(wblk, hb, 2, &sc16, q3);
                }

                uint8_t *bp = tp + (size_t)blk * Q3_V3_BLK_BYTES;
                memcpy(bp + 1536u + (size_t)lr * 2u, &sc16, 2);

                for (int g = 0; g < 16; ++g) {
                    uint8_t *gp = bp + (size_t)g * 96u;
                    int c0 = g * 4;
                    uint8_t nib2 = (uint8_t)(((q3[c0 + 0] >> 2) & 1) |
                                             (((q3[c0 + 1] >> 2) & 1) << 1) |
                                             (((q3[c0 + 2] >> 2) & 1) << 2) |
                                             (((q3[c0 + 3] >> 2) & 1) << 3));
                    uint8_t nib1 = (uint8_t)(((q3[c0 + 0] >> 1) & 1) |
                                             (((q3[c0 + 1] >> 1) & 1) << 1) |
                                             (((q3[c0 + 2] >> 1) & 1) << 2) |
                                             (((q3[c0 + 3] >> 1) & 1) << 3));
                    uint8_t nib0 = (uint8_t)((q3[c0 + 0] & 1) |
                                             ((q3[c0 + 1] & 1) << 1) |
                                             ((q3[c0 + 2] & 1) << 2) |
                                             ((q3[c0 + 3] & 1) << 3));
                    gp[0u  + (size_t)bo] |= (uint8_t)(nib2 << sh);
                    gp[32u + (size_t)bo] |= (uint8_t)(nib1 << sh);
                    gp[64u + (size_t)bo] |= (uint8_t)(nib0 << sh);
                }
            }
        }
    }
}

static void requant_q2_v4(const float *src_f32, int rows, int cols, const float *hess_blk64, uint8_t *dst)
{
    int n_tiles = (rows + Q2_V4_TILE_ROWS - 1) / Q2_V4_TILE_ROWS;
    int n_blk64 = (cols + Q2_V4_BLK_COLS - 1) / Q2_V4_BLK_COLS;
    size_t tile_bytes = (size_t)n_blk64 * Q2_V4_BLK_BYTES;
    memset(dst, 0, (size_t)n_tiles * tile_bytes);

    for (int tile = 0; tile < n_tiles; ++tile) {
        int r_base = tile * Q2_V4_TILE_ROWS;
        int valid = rows - r_base;
        if (valid > Q2_V4_TILE_ROWS) valid = Q2_V4_TILE_ROWS;
        uint8_t *tp = dst + (size_t)tile * tile_bytes;

        for (int lr = 0; lr < valid; ++lr) {
            int r = r_base + lr;
            int bo = lr & 31;
            int sh = (lr >= 32) ? 4 : 0;
            const float *row_in = src_f32 + (size_t)r * (size_t)cols;

            for (int blk = 0; blk < n_blk64; ++blk) {
                int base = blk * Q2_V4_BLK_COLS;
                int avail = cols - base;
                if (avail > Q2_V4_BLK_COLS) avail = Q2_V4_BLK_COLS;

                float wblk[64];
                if (avail == 64) memcpy(wblk, row_in + base, 64 * sizeof(float));
                else {
                    memcpy(wblk, row_in + base, (size_t)avail * sizeof(float));
                    memset(wblk + avail, 0, (size_t)(64 - avail) * sizeof(float));
                }
                fwht64_f32(wblk);

                uint16_t sc16 = 0;
                int q2[64];
                const float *hb = hess_blk64 ? (hess_blk64 + (size_t)blk * 64u) : NULL;
                quant_group64_q2_lloydmax(wblk, hb, 2, &sc16, q2);

                uint8_t *bp = tp + (size_t)blk * Q2_V4_BLK_BYTES;
                memcpy(bp + 1024u + (size_t)lr * 2u, &sc16, 2);

                for (int g = 0; g < 16; ++g) {
                    uint8_t *gp = bp + (size_t)g * 64u;
                    int c0 = g * 4;
                    uint8_t nib1 = (uint8_t)(((q2[c0 + 0] >> 1) & 1) |
                                             (((q2[c0 + 1] >> 1) & 1) << 1) |
                                             (((q2[c0 + 2] >> 1) & 1) << 2) |
                                             (((q2[c0 + 3] >> 1) & 1) << 3));
                    uint8_t nib0 = (uint8_t)((q2[c0 + 0] & 1) |
                                             ((q2[c0 + 1] & 1) << 1) |
                                             ((q2[c0 + 2] & 1) << 2) |
                                             ((q2[c0 + 3] & 1) << 3));
                    gp[0u  + (size_t)bo] |= (uint8_t)(nib1 << sh);
                    gp[32u + (size_t)bo] |= (uint8_t)(nib0 << sh);
                }
            }
        }
    }
}

/* ───────────────────── Shared LUT Construction (V3 & V4 with FWHT + Fixed-Point Scale) ───────────────────── */

static inline void q3_v3_build_lut_ex(Q3V3LutBlock *luts, const float *x, int cols, int use_fwht, float xs_div)
{
    const __m256 s0_lo = _mm256_setr_ps(-0.5f,  0.5f, -0.5f,  0.5f, -0.5f,  0.5f, -0.5f,  0.5f);
    const __m256 s1_lo = _mm256_setr_ps(-0.5f, -0.5f,  0.5f,  0.5f, -0.5f, -0.5f,  0.5f,  0.5f);
    const __m256 s2_lo = _mm256_setr_ps(-0.5f, -0.5f, -0.5f, -0.5f,  0.5f,  0.5f,  0.5f,  0.5f);
    const __m256 s3_lo = _mm256_set1_ps(-0.5f);
    const __m256 s3_hi = _mm256_set1_ps( 0.5f);
    const __m128i min_i8 = _mm_set1_epi8(-127);
    const __m128i bias_xor = _mm_set1_epi8((char)0x80);
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));

    int n_blk64 = (cols + Q3_V3_BLK_COLS - 1) / Q3_V3_BLK_COLS;
    for (int blk = 0; blk < n_blk64; ++blk) {
        float xb[64];
        int base = blk * 64;
        int avail = cols - base;
        if (avail >= 64) memcpy(xb, x + base, 64 * sizeof(float));
        else {
            memcpy(xb, x + base, (size_t)avail * sizeof(float));
            memset(xb + avail, 0, (size_t)(64 - avail) * sizeof(float));
        }
        if (use_fwht) fwht64_f32(xb);

        __m256 vmax = _mm256_set1_ps(1e-12f);
        for (int i = 0; i < 64; i += 16) {
            __m256 a = _mm256_and_ps(_mm256_loadu_ps(xb + i), abs_mask);
            __m256 b = _mm256_and_ps(_mm256_loadu_ps(xb + i + 8), abs_mask);
            __m256 s1 = _mm256_hadd_ps(a, b);
            __m256 s2 = _mm256_hadd_ps(s1, s1);
            vmax = _mm256_max_ps(vmax, s2);
        }
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        float m = 0.5f * _mm_cvtss_f32(m128);

        Q3V3LutBlock *lb = &luts[blk];
        float xs0 = m / 127.0f;
        lb->xs = xs0 * xs_div;
        float inv = 1.0f / xs0;
        for (int g = 0; g < 16; ++g) {
            __m256 vx0 = _mm256_set1_ps(xb[g * 4 + 0] * inv);
            __m256 vx1 = _mm256_set1_ps(xb[g * 4 + 1] * inv);
            __m256 vx2 = _mm256_set1_ps(xb[g * 4 + 2] * inv);
            __m256 vx3 = _mm256_set1_ps(xb[g * 4 + 3] * inv);
            __m256 base012 = _mm256_fmadd_ps(vx0, s0_lo, _mm256_fmadd_ps(vx1, s1_lo, _mm256_mul_ps(vx2, s2_lo)));
            __m256 r_lo = _mm256_fmadd_ps(vx3, s3_lo, base012);
            __m256 r_hi = _mm256_fmadd_ps(vx3, s3_hi, base012);
            __m256i i_lo = _mm256_cvtps_epi32(r_lo);
            __m256i i_hi = _mm256_cvtps_epi32(r_hi);
            __m128i p16_lo = _mm_packs_epi32(_mm256_castsi256_si128(i_lo), _mm256_extracti128_si256(i_lo, 1));
            __m128i p16_hi = _mm_packs_epi32(_mm256_castsi256_si128(i_hi), _mm256_extracti128_si256(i_hi, 1));
            __m128i p8 = _mm_max_epi8(_mm_packs_epi16(p16_lo, p16_hi), min_i8);
            __m128i u8 = _mm_xor_si128(p8, bias_xor);
            _mm_storeu_si128((__m128i *)lb->lut[g], u8);
        }
    }
}

/* ───────────────────── Q3_V3 Kernel (Uniform 1,2,4) ───────────────────── */

static inline __attribute__((always_inline)) void q3_v3_accum_half(const uint8_t *bp, const Q3V3LutBlock *lb,
                                    const uint16_t *sp, float *acc, int row_off, int is_hi)
{
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i mask_00ff = _mm256_set1_epi16(0x00FF);
    const __m256i vbias = _mm256_set1_epi16(14336);

    __m256i a2_ev = _mm256_setzero_si256(), a2_od = _mm256_setzero_si256();
    __m256i a1_ev = _mm256_setzero_si256(), a1_od = _mm256_setzero_si256();
    __m256i a0_ev = _mm256_setzero_si256(), a0_od = _mm256_setzero_si256();

    if (!is_hi) {
        for (int g = 0; g < 16; ++g) {
            const uint8_t *gp = bp + (size_t)g * 96u;
            __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lb->lut[g]));

            __m256i v2 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(gp + 0)), mask_lo));
            a2_ev = _mm256_add_epi16(a2_ev, _mm256_and_si256(v2, mask_00ff));
            a2_od = _mm256_add_epi16(a2_od, _mm256_srli_epi16(v2, 8));

            __m256i v1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(gp + 32)), mask_lo));
            a1_ev = _mm256_add_epi16(a1_ev, _mm256_and_si256(v1, mask_00ff));
            a1_od = _mm256_add_epi16(a1_od, _mm256_srli_epi16(v1, 8));

            __m256i v0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(gp + 64)), mask_lo));
            a0_ev = _mm256_add_epi16(a0_ev, _mm256_and_si256(v0, mask_00ff));
            a0_od = _mm256_add_epi16(a0_od, _mm256_srli_epi16(v0, 8));
        }
    } else {
        for (int g = 0; g < 16; ++g) {
            const uint8_t *gp = bp + (size_t)g * 96u;
            __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lb->lut[g]));

            __m256i v2 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256((const __m256i *)(gp + 0)), 4), mask_lo));
            a2_ev = _mm256_add_epi16(a2_ev, _mm256_and_si256(v2, mask_00ff));
            a2_od = _mm256_add_epi16(a2_od, _mm256_srli_epi16(v2, 8));

            __m256i v1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256((const __m256i *)(gp + 32)), 4), mask_lo));
            a1_ev = _mm256_add_epi16(a1_ev, _mm256_and_si256(v1, mask_00ff));
            a1_od = _mm256_add_epi16(a1_od, _mm256_srli_epi16(v1, 8));

            __m256i v0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256((const __m256i *)(gp + 64)), 4), mask_lo));
            a0_ev = _mm256_add_epi16(a0_ev, _mm256_and_si256(v0, mask_00ff));
            a0_od = _mm256_add_epi16(a0_od, _mm256_srli_epi16(v0, 8));
        }
    }

    __m256i s_ev = _mm256_sub_epi16(
        _mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(a2_ev, 2), _mm256_slli_epi16(a1_ev, 1)), a0_ev),
        vbias);
    __m256i s_od = _mm256_sub_epi16(
        _mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(a2_od, 2), _mm256_slli_epi16(a1_od, 1)), a0_od),
        vbias);
    __m256i lo_blk = _mm256_unpacklo_epi16(s_ev, s_od);
    __m256i hi_blk = _mm256_unpackhi_epi16(s_ev, s_od);

    __m256 vxs = _mm256_set1_ps(lb->xs);
    #define Q3V3_ACC8(S_128, OFF) do { \
        __m256 ws = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sp + row_off + (OFF)))), vxs); \
        __m256 fv = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(S_128)); \
        _mm256_store_ps(acc + row_off + (OFF), _mm256_fmadd_ps(fv, ws, _mm256_load_ps(acc + row_off + (OFF)))); \
    } while (0)
    Q3V3_ACC8(_mm256_castsi256_si128(lo_blk),     0);
    Q3V3_ACC8(_mm256_castsi256_si128(hi_blk),     8);
    Q3V3_ACC8(_mm256_extracti128_si256(lo_blk, 1), 16);
    Q3V3_ACC8(_mm256_extracti128_si256(hi_blk, 1), 24);
    #undef Q3V3_ACC8
}

static inline void q3_v3_tile_b1_avx2(const uint8_t *tile_ptr, int n_blk64,
                                      const Q3V3LutBlock *luts, int valid_rows, float *out_rows)
{
    _Alignas(32) float acc[64];
    for (int i = 0; i < 64; i += 8) _mm256_store_ps(acc + i, _mm256_setzero_ps());
    for (int blk = 0; blk < n_blk64; ++blk) {
        const uint8_t *bp = tile_ptr + (size_t)blk * Q3_V3_BLK_BYTES;
        if (blk + 2 < n_blk64) {
            const uint8_t *pf = bp + 2 * Q3_V3_BLK_BYTES;
            for (size_t off = 0; off < Q3_V3_BLK_BYTES; off += 128) LILA_PREFETCH(pf + off);
        }
        const uint16_t *sp = (const uint16_t *)(bp + 1536u);
        q3_v3_accum_half(bp, &luts[blk], sp, acc, 0, 0);
        if (valid_rows > 32) q3_v3_accum_half(bp, &luts[blk], sp, acc, 32, 1);
    }
    if (valid_rows == 64) {
        for (int i = 0; i < 64; i += 8) _mm256_storeu_ps(out_rows + i, _mm256_load_ps(acc + i));
    } else {
        memcpy(out_rows, acc, (size_t)valid_rows * sizeof(float));
    }
}

static inline void q3_v3_tile_b2_avx2(const uint8_t *tile_ptr, int n_blk64,
                                      const Q3V3LutBlock *luts0, const Q3V3LutBlock *luts1,
                                      int valid_rows, float *out0, float *out1)
{
    _Alignas(32) float acc0[64], acc1[64];
    for (int i = 0; i < 64; i += 8) {
        _mm256_store_ps(acc0 + i, _mm256_setzero_ps());
        _mm256_store_ps(acc1 + i, _mm256_setzero_ps());
    }
    for (int blk = 0; blk < n_blk64; ++blk) {
        const uint8_t *bp = tile_ptr + (size_t)blk * Q3_V3_BLK_BYTES;
        if (blk + 2 < n_blk64) {
            const uint8_t *pf = bp + 2 * Q3_V3_BLK_BYTES;
            for (size_t off = 0; off < Q3_V3_BLK_BYTES; off += 128) LILA_PREFETCH(pf + off);
        }
        const uint16_t *sp = (const uint16_t *)(bp + 1536u);
        q3_v3_accum_half(bp, &luts0[blk], sp, acc0, 0, 0);
        q3_v3_accum_half(bp, &luts1[blk], sp, acc1, 0, 0);
        if (valid_rows > 32) {
            q3_v3_accum_half(bp, &luts0[blk], sp, acc0, 32, 1);
            q3_v3_accum_half(bp, &luts1[blk], sp, acc1, 32, 1);
        }
    }
    if (valid_rows == 64) {
        for (int i = 0; i < 64; i += 8) {
            _mm256_storeu_ps(out0 + i, _mm256_load_ps(acc0 + i));
            _mm256_storeu_ps(out1 + i, _mm256_load_ps(acc1 + i));
        }
    } else {
        memcpy(out0, acc0, (size_t)valid_rows * sizeof(float));
        memcpy(out1, acc1, (size_t)valid_rows * sizeof(float));
    }
}

/* ───────────────────── Q3_V4 Kernel (Non-Uniform Lloyd-Max via vpmaddwd Epilogue) ───────────────────── */

static inline __attribute__((always_inline)) void q3_v4_accum_half(const uint8_t *bp, const Q3V3LutBlock *lb,
                                    const uint16_t *sp, float *acc, int row_off, int is_hi)
{
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i mask_00ff = _mm256_set1_epi16(0x00FF);
    const __m256i vbias16 = _mm256_set1_epi16(2048); /* 16 * 128 */
    const __m256i w21 = _mm256_set1_epi32((Q3_LM_W1 << 16) | Q3_LM_W2);
    const __m256i w00 = _mm256_set1_epi32(Q3_LM_W0); /* [W0, 0] */

    __m256i a2_ev = _mm256_setzero_si256(), a2_od = _mm256_setzero_si256();
    __m256i a1_ev = _mm256_setzero_si256(), a1_od = _mm256_setzero_si256();
    __m256i a0_ev = _mm256_setzero_si256(), a0_od = _mm256_setzero_si256();

    if (!is_hi) {
        for (int g = 0; g < 16; ++g) {
            const uint8_t *gp = bp + (size_t)g * 96u;
            __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lb->lut[g]));

            __m256i v2 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(gp + 0)), mask_lo));
            a2_ev = _mm256_add_epi16(a2_ev, _mm256_and_si256(v2, mask_00ff));
            a2_od = _mm256_add_epi16(a2_od, _mm256_srli_epi16(v2, 8));

            __m256i v1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(gp + 32)), mask_lo));
            a1_ev = _mm256_add_epi16(a1_ev, _mm256_and_si256(v1, mask_00ff));
            a1_od = _mm256_add_epi16(a1_od, _mm256_srli_epi16(v1, 8));

            __m256i v0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(gp + 64)), mask_lo));
            a0_ev = _mm256_add_epi16(a0_ev, _mm256_and_si256(v0, mask_00ff));
            a0_od = _mm256_add_epi16(a0_od, _mm256_srli_epi16(v0, 8));
        }
    } else {
        for (int g = 0; g < 16; ++g) {
            const uint8_t *gp = bp + (size_t)g * 96u;
            __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lb->lut[g]));

            __m256i v2 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256((const __m256i *)(gp + 0)), 4), mask_lo));
            a2_ev = _mm256_add_epi16(a2_ev, _mm256_and_si256(v2, mask_00ff));
            a2_od = _mm256_add_epi16(a2_od, _mm256_srli_epi16(v2, 8));

            __m256i v1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256((const __m256i *)(gp + 32)), 4), mask_lo));
            a1_ev = _mm256_add_epi16(a1_ev, _mm256_and_si256(v1, mask_00ff));
            a1_od = _mm256_add_epi16(a1_od, _mm256_srli_epi16(v1, 8));

            __m256i v0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256((const __m256i *)(gp + 64)), 4), mask_lo));
            a0_ev = _mm256_add_epi16(a0_ev, _mm256_and_si256(v0, mask_00ff));
            a0_od = _mm256_add_epi16(a0_od, _mm256_srli_epi16(v0, 8));
        }
    }

    a2_ev = _mm256_sub_epi16(a2_ev, vbias16); a2_od = _mm256_sub_epi16(a2_od, vbias16);
    a1_ev = _mm256_sub_epi16(a1_ev, vbias16); a1_od = _mm256_sub_epi16(a1_od, vbias16);
    a0_ev = _mm256_sub_epi16(a0_ev, vbias16); a0_od = _mm256_sub_epi16(a0_od, vbias16);

    __m256i lo_ev = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_unpacklo_epi16(a2_ev, a1_ev), w21),
        _mm256_madd_epi16(_mm256_unpacklo_epi16(a0_ev, a0_ev), w00));
    __m256i hi_ev = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_unpackhi_epi16(a2_ev, a1_ev), w21),
        _mm256_madd_epi16(_mm256_unpackhi_epi16(a0_ev, a0_ev), w00));
    __m256i lo_od = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_unpacklo_epi16(a2_od, a1_od), w21),
        _mm256_madd_epi16(_mm256_unpacklo_epi16(a0_od, a0_od), w00));
    __m256i hi_od = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_unpackhi_epi16(a2_od, a1_od), w21),
        _mm256_madd_epi16(_mm256_unpackhi_epi16(a0_od, a0_od), w00));

    __m256i r0 = _mm256_unpacklo_epi32(lo_ev, lo_od); /* [r0..r3  | r16..r19] */
    __m256i r1 = _mm256_unpackhi_epi32(lo_ev, lo_od); /* [r4..r7  | r20..r23] */
    __m256i r2 = _mm256_unpacklo_epi32(hi_ev, hi_od); /* [r8..r11 | r24..r27] */
    __m256i r3 = _mm256_unpackhi_epi32(hi_ev, hi_od); /* [r12..r15| r28..r31] */

    /* Combine lanes: [r0..r7] = permute2f128(r0, r1, 0x20), [r16..r23] = permute2f128(r0, r1, 0x31) */
    __m256i v0_7   = _mm256_permute2f128_si256(r0, r1, 0x20);
    __m256i v8_15  = _mm256_permute2f128_si256(r2, r3, 0x20);
    __m256i v16_23 = _mm256_permute2f128_si256(r0, r1, 0x31);
    __m256i v24_31 = _mm256_permute2f128_si256(r2, r3, 0x31);

    __m256 vxs = _mm256_set1_ps(lb->xs);
    #define Q3V4_ACC8(V32, OFF) do { \
        __m256 ws = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sp + row_off + (OFF)))), vxs); \
        __m256 fv = _mm256_cvtepi32_ps(V32); \
        _mm256_store_ps(acc + row_off + (OFF), _mm256_fmadd_ps(fv, ws, _mm256_load_ps(acc + row_off + (OFF)))); \
    } while (0)
    Q3V4_ACC8(v0_7,    0);
    Q3V4_ACC8(v8_15,   8);
    Q3V4_ACC8(v16_23, 16);
    Q3V4_ACC8(v24_31, 24);
    #undef Q3V4_ACC8
}

static inline void q3_v4_tile_b1_avx2(const uint8_t *tile_ptr, int n_blk64,
                                      const Q3V3LutBlock *luts, int valid_rows, float *out_rows)
{
    _Alignas(32) float acc[64];
    for (int i = 0; i < 64; i += 8) _mm256_store_ps(acc + i, _mm256_setzero_ps());
    for (int blk = 0; blk < n_blk64; ++blk) {
        const uint8_t *bp = tile_ptr + (size_t)blk * Q3_V3_BLK_BYTES;
        if (blk + 2 < n_blk64) {
            const uint8_t *pf = bp + 2 * Q3_V3_BLK_BYTES;
            for (size_t off = 0; off < Q3_V3_BLK_BYTES; off += 128) LILA_PREFETCH(pf + off);
        }
        const uint16_t *sp = (const uint16_t *)(bp + 1536u);
        q3_v4_accum_half(bp, &luts[blk], sp, acc, 0, 0);
        if (valid_rows > 32) q3_v4_accum_half(bp, &luts[blk], sp, acc, 32, 1);
    }
    if (valid_rows == 64) {
        for (int i = 0; i < 64; i += 8) _mm256_storeu_ps(out_rows + i, _mm256_load_ps(acc + i));
    } else {
        memcpy(out_rows, acc, (size_t)valid_rows * sizeof(float));
    }
}

static inline void q3_v4_tile_b2_avx2(const uint8_t *tile_ptr, int n_blk64,
                                      const Q3V3LutBlock *luts0, const Q3V3LutBlock *luts1,
                                      int valid_rows, float *out0, float *out1)
{
    _Alignas(32) float acc0[64], acc1[64];
    for (int i = 0; i < 64; i += 8) {
        _mm256_store_ps(acc0 + i, _mm256_setzero_ps());
        _mm256_store_ps(acc1 + i, _mm256_setzero_ps());
    }
    for (int blk = 0; blk < n_blk64; ++blk) {
        const uint8_t *bp = tile_ptr + (size_t)blk * Q3_V3_BLK_BYTES;
        if (blk + 2 < n_blk64) {
            const uint8_t *pf = bp + 2 * Q3_V3_BLK_BYTES;
            for (size_t off = 0; off < Q3_V3_BLK_BYTES; off += 128) LILA_PREFETCH(pf + off);
        }
        const uint16_t *sp = (const uint16_t *)(bp + 1536u);
        q3_v4_accum_half(bp, &luts0[blk], sp, acc0, 0, 0);
        q3_v4_accum_half(bp, &luts1[blk], sp, acc1, 0, 0);
        if (valid_rows > 32) {
            q3_v4_accum_half(bp, &luts0[blk], sp, acc0, 32, 1);
            q3_v4_accum_half(bp, &luts1[blk], sp, acc1, 32, 1);
        }
    }
    if (valid_rows == 64) {
        for (int i = 0; i < 64; i += 8) {
            _mm256_storeu_ps(out0 + i, _mm256_load_ps(acc0 + i));
            _mm256_storeu_ps(out1 + i, _mm256_load_ps(acc1 + i));
        }
    } else {
        memcpy(out0, acc0, (size_t)valid_rows * sizeof(float));
        memcpy(out1, acc1, (size_t)valid_rows * sizeof(float));
    }
}

/* ───────────────────── Q2_V4 Kernel (2-Plane Lloyd-Max via vpmaddwd) ───────────────────── */

static inline __attribute__((always_inline)) void q2_v4_accum_half(const uint8_t *bp, const Q3V3LutBlock *lb,
                                    const uint16_t *sp, float *acc, int row_off, int is_hi)
{
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i mask_00ff = _mm256_set1_epi16(0x00FF);
    const __m256i vbias16 = _mm256_set1_epi16(2048);
    const __m256i w10 = _mm256_set1_epi32((Q2_LM_W0 << 16) | Q2_LM_W1);

    __m256i a1_ev = _mm256_setzero_si256(), a1_od = _mm256_setzero_si256();
    __m256i a0_ev = _mm256_setzero_si256(), a0_od = _mm256_setzero_si256();

    if (!is_hi) {
        for (int g = 0; g < 16; ++g) {
            const uint8_t *gp = bp + (size_t)g * 64u;
            __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lb->lut[g]));

            __m256i v1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(gp + 0)), mask_lo));
            a1_ev = _mm256_add_epi16(a1_ev, _mm256_and_si256(v1, mask_00ff));
            a1_od = _mm256_add_epi16(a1_od, _mm256_srli_epi16(v1, 8));

            __m256i v0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(gp + 32)), mask_lo));
            a0_ev = _mm256_add_epi16(a0_ev, _mm256_and_si256(v0, mask_00ff));
            a0_od = _mm256_add_epi16(a0_od, _mm256_srli_epi16(v0, 8));
        }
    } else {
        for (int g = 0; g < 16; ++g) {
            const uint8_t *gp = bp + (size_t)g * 64u;
            __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lb->lut[g]));

            __m256i v1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256((const __m256i *)(gp + 0)), 4), mask_lo));
            a1_ev = _mm256_add_epi16(a1_ev, _mm256_and_si256(v1, mask_00ff));
            a1_od = _mm256_add_epi16(a1_od, _mm256_srli_epi16(v1, 8));

            __m256i v0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256((const __m256i *)(gp + 32)), 4), mask_lo));
            a0_ev = _mm256_add_epi16(a0_ev, _mm256_and_si256(v0, mask_00ff));
            a0_od = _mm256_add_epi16(a0_od, _mm256_srli_epi16(v0, 8));
        }
    }

    a1_ev = _mm256_sub_epi16(a1_ev, vbias16); a1_od = _mm256_sub_epi16(a1_od, vbias16);
    a0_ev = _mm256_sub_epi16(a0_ev, vbias16); a0_od = _mm256_sub_epi16(a0_od, vbias16);

    __m256i lo_ev = _mm256_madd_epi16(_mm256_unpacklo_epi16(a1_ev, a0_ev), w10);
    __m256i hi_ev = _mm256_madd_epi16(_mm256_unpackhi_epi16(a1_ev, a0_ev), w10);
    __m256i lo_od = _mm256_madd_epi16(_mm256_unpacklo_epi16(a1_od, a0_od), w10);
    __m256i hi_od = _mm256_madd_epi16(_mm256_unpackhi_epi16(a1_od, a0_od), w10);

    __m256i r0 = _mm256_unpacklo_epi32(lo_ev, lo_od);
    __m256i r1 = _mm256_unpackhi_epi32(lo_ev, lo_od);
    __m256i r2 = _mm256_unpacklo_epi32(hi_ev, hi_od);
    __m256i r3 = _mm256_unpackhi_epi32(hi_ev, hi_od);

    __m256i v0_7   = _mm256_permute2f128_si256(r0, r1, 0x20);
    __m256i v8_15  = _mm256_permute2f128_si256(r2, r3, 0x20);
    __m256i v16_23 = _mm256_permute2f128_si256(r0, r1, 0x31);
    __m256i v24_31 = _mm256_permute2f128_si256(r2, r3, 0x31);

    __m256 vxs = _mm256_set1_ps(lb->xs);
    #define Q2V4_ACC8(V32, OFF) do { \
        __m256 ws = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sp + row_off + (OFF)))), vxs); \
        __m256 fv = _mm256_cvtepi32_ps(V32); \
        _mm256_store_ps(acc + row_off + (OFF), _mm256_fmadd_ps(fv, ws, _mm256_load_ps(acc + row_off + (OFF)))); \
    } while (0)
    Q2V4_ACC8(v0_7,    0);
    Q2V4_ACC8(v8_15,   8);
    Q2V4_ACC8(v16_23, 16);
    Q2V4_ACC8(v24_31, 24);
    #undef Q2V4_ACC8
}

static inline void q2_v4_tile_b1_avx2(const uint8_t *tile_ptr, int n_blk64,
                                      const Q3V3LutBlock *luts, int valid_rows, float *out_rows)
{
    _Alignas(32) float acc[64];
    for (int i = 0; i < 64; i += 8) _mm256_store_ps(acc + i, _mm256_setzero_ps());
    for (int blk = 0; blk < n_blk64; ++blk) {
        const uint8_t *bp = tile_ptr + (size_t)blk * Q2_V4_BLK_BYTES;
        if (blk + 2 < n_blk64) {
            const uint8_t *pf = bp + 2 * Q2_V4_BLK_BYTES;
            for (size_t off = 0; off < Q2_V4_BLK_BYTES; off += 128) LILA_PREFETCH(pf + off);
        }
        const uint16_t *sp = (const uint16_t *)(bp + 1024u);
        q2_v4_accum_half(bp, &luts[blk], sp, acc, 0, 0);
        if (valid_rows > 32) q2_v4_accum_half(bp, &luts[blk], sp, acc, 32, 1);
    }
    if (valid_rows == 64) {
        for (int i = 0; i < 64; i += 8) _mm256_storeu_ps(out_rows + i, _mm256_load_ps(acc + i));
    } else {
        memcpy(out_rows, acc, (size_t)valid_rows * sizeof(float));
    }
}

static inline void q2_v4_tile_b2_avx2(const uint8_t *tile_ptr, int n_blk64,
                                      const Q3V3LutBlock *luts0, const Q3V3LutBlock *luts1,
                                      int valid_rows, float *out0, float *out1)
{
    _Alignas(32) float acc0[64], acc1[64];
    for (int i = 0; i < 64; i += 8) {
        _mm256_store_ps(acc0 + i, _mm256_setzero_ps());
        _mm256_store_ps(acc1 + i, _mm256_setzero_ps());
    }
    for (int blk = 0; blk < n_blk64; ++blk) {
        const uint8_t *bp = tile_ptr + (size_t)blk * Q2_V4_BLK_BYTES;
        if (blk + 2 < n_blk64) {
            const uint8_t *pf = bp + 2 * Q2_V4_BLK_BYTES;
            for (size_t off = 0; off < Q2_V4_BLK_BYTES; off += 128) LILA_PREFETCH(pf + off);
        }
        const uint16_t *sp = (const uint16_t *)(bp + 1024u);
        q2_v4_accum_half(bp, &luts0[blk], sp, acc0, 0, 0);
        q2_v4_accum_half(bp, &luts1[blk], sp, acc1, 0, 0);
        if (valid_rows > 32) {
            q2_v4_accum_half(bp, &luts0[blk], sp, acc0, 32, 1);
            q2_v4_accum_half(bp, &luts1[blk], sp, acc1, 32, 1);
        }
    }
    if (valid_rows == 64) {
        for (int i = 0; i < 64; i += 8) {
            _mm256_storeu_ps(out0 + i, _mm256_load_ps(acc0 + i));
            _mm256_storeu_ps(out1 + i, _mm256_load_ps(acc1 + i));
        }
    } else {
        memcpy(out0, acc0, (size_t)valid_rows * sizeof(float));
        memcpy(out1, acc1, (size_t)valid_rows * sizeof(float));
    }
}

/* ───────────────────── Task-1 (72-Matrix FFN) Workers ───────────────────── */

typedef struct {
    const uint8_t *w[72];
    int rows[72];
    int cols[72];
    int act_idx[72]; /* 0..23 for gate/up (1024), 24..47 for down (3584) */
    const void *act0;
    const void *act1;
    float *out0[72];
    float *out1[72];
    int n_mats;
    int batch;
    int tile_offsets[73];
    int total_tiles;
    atomic_int next_task;
} Ffn72Ctx;

static void ffn72_init_tiles(Ffn72Ctx *ctx)
{
    int off = 0;
    for (int m = 0; m < ctx->n_mats; ++m) {
        ctx->tile_offsets[m] = off;
        off += (ctx->rows[m] + 63) / 64;
    }
    ctx->tile_offsets[ctx->n_mats] = off;
    ctx->total_tiles = off;
}

static inline int find_mat_for_tile(const Ffn72Ctx *ctx, int t)
{
    int lo = 0, hi = ctx->n_mats - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        if (t < ctx->tile_offsets[mid]) hi = mid - 1;
        else if (t >= ctx->tile_offsets[mid + 1]) lo = mid + 1;
        else return mid;
    }
    return 0;
}

static void worker72_q6k(int tid, int nt, void *vctx)
{
    (void)tid; (void)nt;
    Ffn72Ctx *ctx = (Ffn72Ctx *)vctx;
    const LilaQ8KBlock *qx0 = (const LilaQ8KBlock *)ctx->act0;
    const LilaQ8KBlock *qx1 = (const LilaQ8KBlock *)ctx->act1;
    for (;;) {
        int t = atomic_fetch_add_explicit(&ctx->next_task, 1, memory_order_relaxed);
        if (t >= ctx->total_tiles) break;
        int m = find_mat_for_tile(ctx, t);
        int tile = t - ctx->tile_offsets[m];
        int r0 = tile * 64, r1 = r0 + 64;
        if (r1 > ctx->rows[m]) r1 = ctx->rows[m];
        int bpr = (ctx->cols[m] + QK_K - 1) / QK_K;
        size_t rb = (size_t)bpr * Q6_K_BLOCK_SIZE;
        size_t act_off = (ctx->act_idx[m] < 24) ? (size_t)ctx->act_idx[m] * 4u : (24u * 4u + (size_t)(ctx->act_idx[m] - 24) * 14u);
        const uint8_t *wm = ctx->w[m];
        for (int b = 0; b < ctx->batch; ++b) {
            const LilaQ8KBlock *qb = ((b == 0) ? qx0 : qx1) + act_off;
            float *ob = (b == 0) ? ctx->out0[m] : ctx->out1[m];
            int i = r0;
            for (; i + 1 < r1; i += 2) {
                const uint8_t *rp = wm + (size_t)i * rb;
                if (i + 3 < r1) {
                    for (size_t off = 0; off < rb; off += 128) {
                        LILA_PREFETCH(rp + 2 * rb + off);
                        LILA_PREFETCH(rp + 3 * rb + off);
                    }
                }
                q6k_dot2_q8k_avx2(rp, rp + rb, qb, bpr, &ob[i], &ob[i + 1]);
            }
            for (; i < r1; ++i) ob[i] = q6k_dot_q8k_simd(wm + (size_t)i * rb, qb, bpr);
        }
    }
}

static void worker72_q4_repack(int tid, int nt, void *vctx)
{
    (void)tid; (void)nt;
    Ffn72Ctx *ctx = (Ffn72Ctx *)vctx;
    if (ctx->batch == 1) {
        const LilaQ8_64Block *qx0 = (const LilaQ8_64Block *)ctx->act0;
        for (;;) {
            int t = atomic_fetch_add_explicit(&ctx->next_task, 1, memory_order_relaxed);
            if (t >= ctx->total_tiles) break;
            int m = find_mat_for_tile(ctx, t);
            int tile = t - ctx->tile_offsets[m];
            int r0 = tile * 64, r1 = r0 + 64;
            if (r1 > ctx->rows[m]) r1 = ctx->rows[m];
            int n_blk = ctx->cols[m] / 64;
            size_t rb = (size_t)n_blk * Q4_REPACK_BLOCK_SIZE;
            size_t act_off = (ctx->act_idx[m] < 24) ? (size_t)ctx->act_idx[m] * 16u : (24u * 16u + (size_t)(ctx->act_idx[m] - 24) * 56u);
            const LilaQ8_64Block *qb = qx0 + act_off;
            const uint8_t *wm = ctx->w[m];
            float *ob = ctx->out0[m];
            int i = r0;
            for (; i + 1 < r1; i += 2) {
                const uint8_t *rp = wm + (size_t)i * rb;
                if (i + 3 < r1) {
                    for (size_t off = 0; off < rb; off += 128) {
                        LILA_PREFETCH(rp + 2 * rb + off);
                        LILA_PREFETCH(rp + 3 * rb + off);
                    }
                }
                q4_repack_dot2_q8_64_avx2(rp, rp + rb, qb, n_blk, &ob[i], &ob[i + 1]);
            }
            for (; i < r1; ++i) ob[i] = q4_repack_dot_q8_64_simd(wm + (size_t)i * rb, qb, n_blk);
        }
    } else {
        const LilaQ8_64Block *qx_all = (const LilaQ8_64Block *)ctx->act0;
        for (;;) {
            int t = atomic_fetch_add_explicit(&ctx->next_task, 1, memory_order_relaxed);
            if (t >= ctx->total_tiles) break;
            int m = find_mat_for_tile(ctx, t);
            int tile = t - ctx->tile_offsets[m];
            int r0 = tile * 64, r1 = r0 + 64;
            if (r1 > ctx->rows[m]) r1 = ctx->rows[m];
            int n_blk = ctx->cols[m] / 64;
            size_t rb = (size_t)n_blk * Q4_REPACK_BLOCK_SIZE;
            size_t act_off = (ctx->act_idx[m] < 24) ? (size_t)ctx->act_idx[m] * 32u : (24u * 32u + (size_t)(ctx->act_idx[m] - 24) * 112u);
            const LilaQ8_64Block *ql = qx_all + act_off;
            const uint8_t *wm = ctx->w[m];
            float *ptrs[3] = { ctx->out0[m], ctx->out1[m], NULL };
            for (int i = r0; i < r1; ++i) {
                const uint8_t *rp = wm + (size_t)i * rb;
                if (i + 2 < r1) {
                    for (size_t off = 0; off < rb; off += 128) LILA_PREFETCH(rp + 2 * rb + off);
                }
                q4_repack_dot_1xB_q8_avx2(rp, ql, 2, 0, 2, n_blk, ptrs, i);
            }
        }
    }
}

#define DEFINE_COMBOLUT72_WORKER(NAME, BLK_BYTES, FN_B1, FN_B2) \
static void NAME(int tid, int nt, void *vctx) \
{ \
    (void)tid; (void)nt; \
    Ffn72Ctx *ctx = (Ffn72Ctx *)vctx; \
    const Q3V3LutBlock *luts0 = (const Q3V3LutBlock *)ctx->act0; \
    const Q3V3LutBlock *luts1 = (const Q3V3LutBlock *)ctx->act1; \
    for (;;) { \
        int t = atomic_fetch_add_explicit(&ctx->next_task, 1, memory_order_relaxed); \
        if (t >= ctx->total_tiles) break; \
        int m = find_mat_for_tile(ctx, t); \
        int tile = t - ctx->tile_offsets[m]; \
        int r0 = tile * 64; \
        int valid = ctx->rows[m] - r0; \
        if (valid > 64) valid = 64; \
        int n_blk64 = ctx->cols[m] / 64; \
        size_t tile_bytes = (size_t)n_blk64 * (BLK_BYTES); \
        const uint8_t *tp = ctx->w[m] + (size_t)tile * tile_bytes; \
        size_t act_off = (ctx->act_idx[m] < 24) ? (size_t)ctx->act_idx[m] * 16u : (24u * 16u + (size_t)(ctx->act_idx[m] - 24) * 56u); \
        if (ctx->batch == 1) { \
            FN_B1(tp, n_blk64, luts0 + act_off, valid, ctx->out0[m] + r0); \
        } else { \
            FN_B2(tp, n_blk64, luts0 + act_off, luts1 + act_off, valid, ctx->out0[m] + r0, ctx->out1[m] + r0); \
        } \
    } \
}

DEFINE_COMBOLUT72_WORKER(worker72_q3_v3, Q3_V3_BLK_BYTES, q3_v3_tile_b1_avx2, q3_v3_tile_b2_avx2)
DEFINE_COMBOLUT72_WORKER(worker72_q3_v4, Q3_V3_BLK_BYTES, q3_v4_tile_b1_avx2, q3_v4_tile_b2_avx2)
DEFINE_COMBOLUT72_WORKER(worker72_q2_v4, Q2_V4_BLK_BYTES, q2_v4_tile_b1_avx2, q2_v4_tile_b2_avx2)

typedef struct {
    float *qkvb;
    float *conv_state;
    const float *conv_w;
    uint32_t B;
    uint32_t qkv_dim;
    uint32_t k_conv;
    uint32_t conv_hist;
} AsiConv1dCtx;

static void asi_conv1d_worker(int tid, int n_threads, void *vctx)
{
    const AsiConv1dCtx *ctx = (const AsiConv1dCtx *)vctx;
    uint32_t g_total = (ctx->qkv_dim + 7u) / 8u;
    uint32_t ch_start = ((g_total * (uint32_t)tid) / (uint32_t)n_threads) * 8u;
    uint32_t ch_end = ((g_total * (uint32_t)(tid + 1)) / (uint32_t)n_threads) * 8u;
    if (ch_start > ctx->qkv_dim) ch_start = ctx->qkv_dim;
    if (ch_end > ctx->qkv_dim) ch_end = ctx->qkv_dim;
    uint32_t qkv_dim = ctx->qkv_dim;
    float *cs0 = ctx->conv_state;
    float *cs1 = ctx->conv_state + qkv_dim;
    float *cs2 = ctx->conv_state + 2 * qkv_dim;
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg = _mm256_set1_ps(-0.0f);
    float *qkv = ctx->qkvb;
    uint32_t ch = ch_start;
    for (; ch + 7 < ch_end; ch += 8) {
        const float *w = ctx->conv_w + (size_t)ch * 4;
        __m128 r0 = _mm_loadu_ps(w + 0), r1 = _mm_loadu_ps(w + 4);
        __m128 r2 = _mm_loadu_ps(w + 8), r3 = _mm_loadu_ps(w + 12);
        _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
        __m128 r4 = _mm_loadu_ps(w + 16), r5 = _mm_loadu_ps(w + 20);
        __m128 r6 = _mm_loadu_ps(w + 24), r7 = _mm_loadu_ps(w + 28);
        _MM_TRANSPOSE4_PS(r4, r5, r6, r7);
        __m256 vw0 = _mm256_set_m128(r4, r0);
        __m256 vw1 = _mm256_set_m128(r5, r1);
        __m256 vw2 = _mm256_set_m128(r6, r2);
        __m256 vw3 = _mm256_set_m128(r7, r3);
        __m256 vx = _mm256_loadu_ps(qkv + ch);
        __m256 vs0 = _mm256_loadu_ps(cs0 + ch);
        __m256 vs1 = _mm256_loadu_ps(cs1 + ch);
        __m256 vs2 = _mm256_loadu_ps(cs2 + ch);
        _mm256_storeu_ps(cs0 + ch, vs1);
        _mm256_storeu_ps(cs1 + ch, vs2);
        _mm256_storeu_ps(cs2 + ch, vx);
        __m256 vsum = _mm256_add_ps(_mm256_mul_ps(vw3, vx), _mm256_mul_ps(vw0, vs0));
        vsum = _mm256_add_ps(vsum, _mm256_mul_ps(vw1, vs1));
        vsum = _mm256_add_ps(vsum, _mm256_mul_ps(vw2, vs2));
        __m256 ve = c4v2_expf_avx2(_mm256_xor_ps(vsum, neg));
        _mm256_storeu_ps(qkv + ch, _mm256_div_ps(vsum, _mm256_add_ps(one, ve)));
    }
    for (; ch < ch_end; ++ch) {
        const float *w = ctx->conv_w + (size_t)ch * 4;
        float x = qkv[ch], s0 = cs0[ch], s1 = cs1[ch], s2 = cs2[ch];
        cs0[ch] = s1; cs1[ch] = s2; cs2[ch] = x;
        qkv[ch] = fast_silu(w[3] * x + w[0] * s0 + w[1] * s1 + w[2] * s2);
    }
}

typedef struct {
    float *ssm_state;
    float *qkvb;
    const float *zb;
    const float *ab;
    const float *bb;
    float *aob;
    const float *ssm_a;
    const float *dt_bias;
    const float *ssm_norm_w;
    uint32_t B;
    uint32_t n_heads;
    uint32_t k_dim;
    uint32_t v_dim;
    uint32_t inner;
    uint32_t qkv_dim;
    uint32_t ssm_r;
    float q_scale;
    float rms_eps;
    _Alignas(64) atomic_int next_h;
} AsiDeltaNetCtx;

static void asi_deltanet_worker(int tid, int n_threads, void *vctx)
{
    (void)tid;
    AsiDeltaNetCtx *ctx = (AsiDeltaNetCtx *)vctx;
    uint32_t n_heads = ctx->n_heads, k_dim = ctx->k_dim, v_dim = ctx->v_dim;
    _Alignas(32) float Q_tile[256], K_tile[256], V_tile[256], O_tile[256];

    for (uint32_t h_idx = 0;;) {
        uint32_t h = (n_threads <= 1) ? ((h_idx < n_heads) ? h_idx++ : n_heads)
                                      : (uint32_t)atomic_fetch_add_explicit(&ctx->next_h, 1, memory_order_relaxed);
        if (h >= n_heads) break;
        float *S = ctx->ssm_state + (size_t)h * v_dim * k_dim;
        float dt_bias_val = ctx->dt_bias[h], ssm_a_val = ctx->ssm_a[h];
        const float *qkv = ctx->qkvb;
        const float *qh = qkv + (size_t)h * k_dim;
        const float *kh = qkv + ctx->inner + (size_t)h * k_dim;
        const float *vh = qkv + 2 * ctx->inner + (size_t)h * v_dim;
        __m256 vq = _mm256_setzero_ps(), vk = _mm256_setzero_ps();
        for (uint32_t i = 0; i < k_dim; i += 8) {
            __m256 qv = _mm256_loadu_ps(qh + i), kv = _mm256_loadu_ps(kh + i);
            vq = _mm256_fmadd_ps(qv, qv, vq);
            vk = _mm256_fmadd_ps(kv, kv, vk);
        }
        __m256 vqi = _mm256_set1_ps(ctx->q_scale / sqrtf(lila_hsum_f32_avx2(vq) + 1e-6f));
        __m256 vki = _mm256_set1_ps(1.0f / sqrtf(lila_hsum_f32_avx2(vk) + 1e-6f));
        for (uint32_t i = 0; i < k_dim; i += 8) {
            _mm256_store_ps(Q_tile + i, _mm256_mul_ps(_mm256_loadu_ps(qh + i), vqi));
            _mm256_store_ps(K_tile + i, _mm256_mul_ps(_mm256_loadu_ps(kh + i), vki));
        }
        memcpy(V_tile, vh, v_dim * sizeof(float));
        float dt = fast_softplus(ctx->ab[h] + dt_bias_val);
        float g = expf(ssm_a_val * dt);
        float beta = fast_sigmoid(ctx->bb[h]);
        __m256 vg = _mm256_set1_ps(g);

        for (uint32_t j = 0; j < v_dim; j += 4) {
            float *S0 = S + (size_t)(j + 0) * k_dim, *S1 = S0 + k_dim, *S2 = S1 + k_dim, *S3 = S2 + k_dim;
            __m256 vp0 = _mm256_setzero_ps(), vp1 = _mm256_setzero_ps(), vp2 = _mm256_setzero_ps(), vp3 = _mm256_setzero_ps();
            for (uint32_t i = 0; i < k_dim; i += 8) {
                __m256 kv = _mm256_load_ps(K_tile + i);
                __m256 s0 = _mm256_mul_ps(_mm256_loadu_ps(S0 + i), vg);
                __m256 s1 = _mm256_mul_ps(_mm256_loadu_ps(S1 + i), vg);
                __m256 s2 = _mm256_mul_ps(_mm256_loadu_ps(S2 + i), vg);
                __m256 s3 = _mm256_mul_ps(_mm256_loadu_ps(S3 + i), vg);
                _mm256_storeu_ps(S0 + i, s0); _mm256_storeu_ps(S1 + i, s1);
                _mm256_storeu_ps(S2 + i, s2); _mm256_storeu_ps(S3 + i, s3);
                vp0 = _mm256_fmadd_ps(s0, kv, vp0); vp1 = _mm256_fmadd_ps(s1, kv, vp1);
                vp2 = _mm256_fmadd_ps(s2, kv, vp2); vp3 = _mm256_fmadd_ps(s3, kv, vp3);
            }
            __m256 vd0 = _mm256_set1_ps(beta * (V_tile[j + 0] - lila_hsum_f32_avx2(vp0)));
            __m256 vd1 = _mm256_set1_ps(beta * (V_tile[j + 1] - lila_hsum_f32_avx2(vp1)));
            __m256 vd2 = _mm256_set1_ps(beta * (V_tile[j + 2] - lila_hsum_f32_avx2(vp2)));
            __m256 vd3 = _mm256_set1_ps(beta * (V_tile[j + 3] - lila_hsum_f32_avx2(vp3)));
            __m256 vo0 = _mm256_setzero_ps(), vo1 = _mm256_setzero_ps(), vo2 = _mm256_setzero_ps(), vo3 = _mm256_setzero_ps();
            for (uint32_t i = 0; i < k_dim; i += 8) {
                __m256 kv = _mm256_load_ps(K_tile + i), qv = _mm256_load_ps(Q_tile + i);
                __m256 u0 = _mm256_fmadd_ps(vd0, kv, _mm256_loadu_ps(S0 + i));
                __m256 u1 = _mm256_fmadd_ps(vd1, kv, _mm256_loadu_ps(S1 + i));
                __m256 u2 = _mm256_fmadd_ps(vd2, kv, _mm256_loadu_ps(S2 + i));
                __m256 u3 = _mm256_fmadd_ps(vd3, kv, _mm256_loadu_ps(S3 + i));
                _mm256_storeu_ps(S0 + i, u0); _mm256_storeu_ps(S1 + i, u1);
                _mm256_storeu_ps(S2 + i, u2); _mm256_storeu_ps(S3 + i, u3);
                vo0 = _mm256_fmadd_ps(u0, qv, vo0); vo1 = _mm256_fmadd_ps(u1, qv, vo1);
                vo2 = _mm256_fmadd_ps(u2, qv, vo2); vo3 = _mm256_fmadd_ps(u3, qv, vo3);
            }
            O_tile[j + 0] = lila_hsum_f32_avx2(vo0); O_tile[j + 1] = lila_hsum_f32_avx2(vo1);
            O_tile[j + 2] = lila_hsum_f32_avx2(vo2); O_tile[j + 3] = lila_hsum_f32_avx2(vo3);
        }
        float *oh = ctx->aob + (size_t)h * v_dim;
        const float *zh = ctx->zb + (size_t)h * v_dim;
        rmsnorm(oh, O_tile, ctx->ssm_norm_w, v_dim, ctx->rms_eps);
        fast_silu_mul_out_vec(oh, zh, v_dim);
    }
}

typedef struct {
    float *qgb;
    float *aob;
    const uint16_t *k_cache;
    const uint16_t *v_cache;
    const float *qn_w;
    const float *rope_inv_freq;
    float *thread_scores_blk;
    size_t thread_scores_cap;
    uint32_t pos_start;
    uint32_t n_heads;
    uint32_t n_rep;
    uint32_t hd;
    uint32_t qg_dim;
    uint32_t kv_dim;
    uint32_t rope_dim;
    float rope_theta;
    float rms_eps;
    float scale;
    _Alignas(64) atomic_int next_h;
} AsiFullAttnCtx;

static void asi_full_attn_worker(int tid, int n_threads, void *vctx)
{
    AsiFullAttnCtx *ctx = (AsiFullAttnCtx *)vctx;
    uint32_t max_pos = ctx->pos_start + 1u;
    uint32_t hd = ctx->hd, kv_dim = ctx->kv_dim, n_heads = ctx->n_heads, n_rep = ctx->n_rep;
    uint32_t n_kv = n_heads / n_rep;
    float *scores_blk = ctx->thread_scores_blk + (size_t)tid * ctx->thread_scores_cap;
    _Alignas(32) float q_blk[8 * 256], o_blk[8 * 256], k_f32[256], v_f32[256];

    for (uint32_t seq_task = 0;;) {
        uint32_t kvh = (n_threads <= 1) ? ((seq_task < n_kv) ? seq_task++ : n_kv)
                                        : (uint32_t)atomic_fetch_add_explicit(&ctx->next_h, 1, memory_order_relaxed);
        if (kvh >= n_kv) break;
        uint32_t h_base = kvh * n_rep, stride_p = max_pos;
        float max_s[8];
        for (uint32_t r = 0; r < n_rep; ++r) {
            float *qh = ctx->qgb + (size_t)(h_base + r) * 2 * hd;
            float *q_dst = q_blk + (size_t)r * hd;
            rmsnorm(q_dst, qh, ctx->qn_w, hd, ctx->rms_eps);
            apply_rope_neox_partial(q_dst, ctx->rope_dim, ctx->pos_start, ctx->rope_inv_freq);
            max_s[r] = -1e30f;
        }
        memset(o_blk, 0, (size_t)n_rep * hd * sizeof(float));
        for (uint32_t p = 0; p < max_pos; ++p) {
            const uint16_t *kt = ctx->k_cache + (size_t)p * kv_dim + (size_t)kvh * hd;
            if (p + 2 < max_pos) LILA_PREFETCH(ctx->k_cache + (size_t)(p + 2) * kv_dim + (size_t)kvh * hd);
            for (uint32_t d = 0; d < hd; d += 8)
                _mm256_store_ps(k_f32 + d, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kt + d))));
            for (uint32_t r = 0; r < n_rep; ++r) {
                const float *qr = q_blk + (size_t)r * hd;
                __m256 ar = _mm256_setzero_ps();
                for (uint32_t d = 0; d < hd; d += 8)
                    ar = _mm256_fmadd_ps(_mm256_load_ps(qr + d), _mm256_load_ps(k_f32 + d), ar);
                float sr = lila_hsum_f32_avx2(ar) * ctx->scale;
                scores_blk[(size_t)r * stride_p + p] = sr;
                if (sr > max_s[r]) max_s[r] = sr;
            }
        }
        float inv_sum[8];
        for (uint32_t r = 0; r < n_rep; ++r)
            inv_sum[r] = asi_softmax_f32_inplace(scores_blk + (size_t)r * stride_p, max_pos, max_s[r]);
        for (uint32_t p = 0; p < max_pos; ++p) {
            const uint16_t *vt = ctx->v_cache + (size_t)p * kv_dim + (size_t)kvh * hd;
            if (p + 2 < max_pos) LILA_PREFETCH(ctx->v_cache + (size_t)(p + 2) * kv_dim + (size_t)kvh * hd);
            for (uint32_t d = 0; d < hd; d += 8)
                _mm256_store_ps(v_f32 + d, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + d))));
            for (uint32_t r = 0; r < n_rep; ++r) {
                __m256 wp = _mm256_set1_ps(scores_blk[(size_t)r * stride_p + p] * inv_sum[r]);
                float *op = o_blk + (size_t)r * hd;
                for (uint32_t d = 0; d < hd; d += 8)
                    _mm256_store_ps(op + d, _mm256_fmadd_ps(wp, _mm256_load_ps(v_f32 + d), _mm256_load_ps(op + d)));
            }
        }
        for (uint32_t r = 0; r < n_rep; ++r) {
            float *oh = ctx->aob + (size_t)(h_base + r) * hd;
            const float *gh = ctx->qgb + (size_t)(h_base + r) * 2 * hd + hd;
            memcpy(oh, o_blk + (size_t)r * hd, (size_t)hd * sizeof(float));
            asi_mul_sigmoid_vec(oh, gh, hd);
        }
    }
}

/* ───────────────────── Generic Full-Body Multi-Format Inference ───────────────────── */

typedef enum {
    FMT_Q6_K = 0,
    FMT_Q4_REPACK = 1,
    FMT_Q3_V4C = 2,
    FMT_Q2_V4 = 3
} BodyMatFmt;

typedef struct {
    const uint8_t *w;
    int rows;
    int cols;
    BodyMatFmt fmt;
} BodyMat;

typedef struct {
    int is_full;
    const AsiV2TensorEntry *attn_norm, *post_attn_norm;
    const AsiV2TensorEntry *ssm_a, *ssm_conv1d, *ssm_dt_bias, *ssm_norm;
    const AsiV2TensorEntry *attn_q_norm, *attn_k_norm;
    BodyMat bm_qkv, bm_gate, bm_alpha, bm_beta, bm_ssm_out;
    BodyMat bm_q, bm_k, bm_v, bm_attn_out;
    BodyMat bm_ffn_gate, bm_ffn_up, bm_ffn_down;
} BodyLayer;

typedef struct {
    const AsiV2Cartridge *cart;
    AsiThreadPool *pool;
    LilaLhcIndex *lhc_idx;
    LilaLhcWorkspace *lhc_ws;
    const AsiV2TensorEntry *token_embd, *output_norm, *output_weight;
    BodyLayer layers[24];
    float *conv_state[2][24];
    float *ssm_state[2][24];
    uint16_t *k_cache[2][24];
    uint16_t *v_cache[2][24];
    uint32_t max_ctx;
    float *rope_inv_freq;
    float *thread_scores_blk;
    size_t thread_scores_cap;
    /* Scratch for B=1 / B=2 */
    float *x[2], *x_norm[2], *qkv[2], *z[2], *qg[2], *k[2], *v[2], *attn_out[2], *proj_out[2];
    float *ffn_gate[2], *ffn_up[2], *alpha[2], *beta[2], *logits[2];
} BodyModel;

static size_t body_mat_bytes(int rows, int cols, BodyMatFmt fmt)
{
    if (fmt == FMT_Q4_REPACK) return lila_quant_matrix_bytes(100u, cols, rows, 0, 0);
    int n_tiles = (rows + 63) / 64;
    int n_blk64 = (cols + 63) / 64;
    size_t bb = (fmt == FMT_Q2_V4) ? Q2_V4_BLK_BYTES : Q3_V3_BLK_BYTES;
    return (size_t)n_tiles * (size_t)n_blk64 * bb;
}

typedef struct {
    const BodyMat *mats[4];
    float *out0[4];
    float *out1[4];
    int n_mats;
    int batch;
    const void *act0;
    const void *act1;
    int tile_offsets[5];
    int total_tiles;
    atomic_int next_task;
} BodyGroupCtx;

static void body_group_worker(int tid, int nt, void *vctx)
{
    (void)tid; (void)nt;
    BodyGroupCtx *ctx = (BodyGroupCtx *)vctx;
    for (;;) {
        int t = atomic_fetch_add_explicit(&ctx->next_task, 1, memory_order_relaxed);
        if (t >= ctx->total_tiles) break;
        int m = 0;
        while (m + 1 < ctx->n_mats && t >= ctx->tile_offsets[m + 1]) ++m;
        int tile = t - ctx->tile_offsets[m];
        const BodyMat *bm = ctx->mats[m];
        int r0 = tile * 64, r1 = r0 + 64;
        if (r1 > bm->rows) r1 = bm->rows;
        int valid = r1 - r0;

        if (bm->fmt == FMT_Q6_K) {
            int bpr = (bm->cols + QK_K - 1) / QK_K;
            size_t rb = (size_t)bpr * Q6_K_BLOCK_SIZE;
            const LilaQ8KBlock *q0 = (const LilaQ8KBlock *)ctx->act0;
            const LilaQ8KBlock *q1 = (const LilaQ8KBlock *)ctx->act1;
            for (int b = 0; b < ctx->batch; ++b) {
                const LilaQ8KBlock *qb = (b == 0) ? q0 : q1;
                float *ob = (b == 0) ? ctx->out0[m] : ctx->out1[m];
                int i = r0;
                for (; i + 1 < r1; i += 2) {
                    const uint8_t *rp = bm->w + (size_t)i * rb;
                    if (i + 3 < r1) {
                        for (size_t off = 0; off < rb; off += 128) {
                            LILA_PREFETCH(rp + 2 * rb + off);
                            LILA_PREFETCH(rp + 3 * rb + off);
                        }
                    }
                    q6k_dot2_q8k_avx2(rp, rp + rb, qb, bpr, &ob[i], &ob[i + 1]);
                }
                for (; i < r1; ++i) ob[i] = q6k_dot_q8k_simd(bm->w + (size_t)i * rb, qb, bpr);
            }
        } else if (bm->fmt == FMT_Q4_REPACK) {
            int n_blk = (bm->cols + 63) / 64;
            size_t rb = (size_t)n_blk * Q4_REPACK_BLOCK_SIZE;
            if (ctx->batch == 1) {
                const LilaQ8_64Block *qb = (const LilaQ8_64Block *)ctx->act0;
                float *ob = ctx->out0[m];
                int i = r0;
                for (; i + 1 < r1; i += 2) {
                    const uint8_t *rp = bm->w + (size_t)i * rb;
                    if (i + 3 < r1) {
                        for (size_t off = 0; off < rb; off += 128) {
                            LILA_PREFETCH(rp + 2 * rb + off);
                            LILA_PREFETCH(rp + 3 * rb + off);
                        }
                    }
                    q4_repack_dot2_q8_64_avx2(rp, rp + rb, qb, n_blk, &ob[i], &ob[i + 1]);
                }
                for (; i < r1; ++i) ob[i] = q4_repack_dot_q8_64_simd(bm->w + (size_t)i * rb, qb, n_blk);
            } else {
                const LilaQ8_64Block *ql = (const LilaQ8_64Block *)ctx->act0;
                float *ptrs[3] = { ctx->out0[m], ctx->out1[m], NULL };
                for (int i = r0; i < r1; ++i) {
                    const uint8_t *rp = bm->w + (size_t)i * rb;
                    if (i + 2 < r1) {
                        for (size_t off = 0; off < rb; off += 128) LILA_PREFETCH(rp + 2 * rb + off);
                    }
                    q4_repack_dot_1xB_q8_avx2(rp, ql, 2, 0, 2, n_blk, ptrs, i);
                }
            }
        } else if (bm->fmt == FMT_Q3_V4C) {
            int n_blk64 = (bm->cols + 63) / 64;
            const uint8_t *tp = bm->w + (size_t)tile * (size_t)n_blk64 * Q3_V3_BLK_BYTES;
            if (ctx->batch == 1) {
                q3_v4_tile_b1_avx2(tp, n_blk64, (const Q3V3LutBlock *)ctx->act0, valid, ctx->out0[m] + r0);
            } else {
                q3_v4_tile_b2_avx2(tp, n_blk64, (const Q3V3LutBlock *)ctx->act0, (const Q3V3LutBlock *)ctx->act1,
                                   valid, ctx->out0[m] + r0, ctx->out1[m] + r0);
            }
        } else {
            int n_blk64 = (bm->cols + 63) / 64;
            const uint8_t *tp = bm->w + (size_t)tile * (size_t)n_blk64 * Q2_V4_BLK_BYTES;
            if (ctx->batch == 1) {
                q2_v4_tile_b1_avx2(tp, n_blk64, (const Q3V3LutBlock *)ctx->act0, valid, ctx->out0[m] + r0);
            } else {
                q2_v4_tile_b2_avx2(tp, n_blk64, (const Q3V3LutBlock *)ctx->act0, (const Q3V3LutBlock *)ctx->act1,
                                   valid, ctx->out0[m] + r0, ctx->out1[m] + r0);
            }
        }
    }
}

static void dispatch_body_group(AsiThreadPool *pool, const BodyMat **mats, float **out0, float **out1,
                                int n_mats, int batch, const float *in0, const float *in1)
{
    int cols = mats[0]->cols;
    BodyMatFmt fmt = mats[0]->fmt;
    LilaQ8KBlock q8k0[64], q8k1[64];
    LilaQ8_64Block q864_0[64], q864_b2[128];
    Q3V3LutBlock lut0[64], lut1[64];

    BodyGroupCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.n_mats = n_mats;
    ctx.batch = batch;
    int off = 0;
    for (int m = 0; m < n_mats; ++m) {
        ctx.mats[m] = mats[m];
        ctx.out0[m] = out0[m];
        ctx.out1[m] = out1 ? out1[m] : NULL;
        ctx.tile_offsets[m] = off;
        off += (mats[m]->rows + 63) / 64;
    }
    ctx.tile_offsets[n_mats] = off;
    ctx.total_tiles = off;

    if (fmt == FMT_Q6_K) {
        quantize_vec_q8k(q8k0, in0, cols);
        if (batch == 2) quantize_vec_q8k(q8k1, in1, cols);
        ctx.act0 = q8k0; ctx.act1 = q8k1;
    } else if (fmt == FMT_Q4_REPACK) {
        if (batch == 1) {
            quantize_vec_q8_64_fast(q864_0, in0, cols);
            ctx.act0 = q864_0;
        } else {
            quantize_vec_q8_64_fast_strided(q864_b2 + 0, 2, in0, cols);
            quantize_vec_q8_64_fast_strided(q864_b2 + 1, 2, in1, cols);
            ctx.act0 = q864_b2;
        }
    } else {
        q3_v3_build_lut_ex(lut0, in0, cols, 1, 1.0f / 2048.0f);
        if (batch == 2) q3_v3_build_lut_ex(lut1, in1, cols, 1, 1.0f / 2048.0f);
        ctx.act0 = lut0; ctx.act1 = lut1;
    }

    atomic_init(&ctx.next_task, 0);
    asi_pool_run(pool, body_group_worker, &ctx);
}

static void body_model_reset_state(BodyModel *bm)
{
    const AsiV2ModelConfig *c = &bm->cart->config;
    uint32_t qkv_dim = c->ssm_inner_size * 3;
    size_t conv_sz = (size_t)(c->ssm_conv_kernel - 1) * qkv_dim * sizeof(float);
    size_t ssm_sz = (size_t)c->ssm_group_count * c->ssm_state_size * (c->ssm_inner_size / c->ssm_group_count) * sizeof(float);
    size_t kv_sz = (size_t)bm->max_ctx * c->n_kv_heads * c->head_dim * sizeof(uint16_t);
    for (int b = 0; b < 2; ++b) {
        for (uint32_t l = 0; l < c->n_layers; ++l) {
            if (bm->conv_state[b][l]) memset(bm->conv_state[b][l], 0, conv_sz);
            if (bm->ssm_state[b][l]) memset(bm->ssm_state[b][l], 0, ssm_sz);
            if (bm->k_cache[b][l]) memset(bm->k_cache[b][l], 0, kv_sz);
            if (bm->v_cache[b][l]) memset(bm->v_cache[b][l], 0, kv_sz);
        }
    }
}

/* Forward pass for B=1 (exact_lm=1 uses Q6_K exact LM head; exact_lm=0 uses Sieve LM head) */
static void body_forward_b1(BodyModel *bm, int32_t token_id, uint32_t pos, int exact_lm,
                            float *hess_attn_in, float *hess_proj_in, float *hess_ffn_in, float *hess_ffn_down_in,
                            float *save_ffn_in, float *save_ffn_down_in)
{
    const AsiV2Cartridge *cart = bm->cart;
    const AsiV2ModelConfig *c = &cart->config;
    uint32_t H = c->hidden_size, I = c->intermediate_size, qkv_dim = c->ssm_inner_size * 3;

    size_t emb_rb = lila_quant_row_bytes(bm->token_embd->quant_type, (int)H, 0);
    lila_dequant_row(bm->x[0], tensor_data(cart, bm->token_embd) + (size_t)token_id * emb_rb,
                     (int)H, bm->token_embd->quant_type, 0);

    for (uint32_t l = 0; l < c->n_layers; ++l) {
        BodyLayer *ly = &bm->layers[l];
        rmsnorm(bm->x_norm[0], bm->x[0], (const float *)tensor_data(cart, ly->attn_norm), H, c->rms_norm_eps);

        if (hess_attn_in) {
            float *hb = hess_attn_in + (size_t)l * H;
            for (uint32_t blk = 0; blk < H / 64; ++blk) {
                float tmp[64];
                memcpy(tmp, bm->x_norm[0] + blk * 64, 64 * sizeof(float));
                fwht64_f32(tmp);
                for (int j = 0; j < 64; ++j) hb[blk * 64 + j] += tmp[j] * tmp[j];
            }
        }

        if (!ly->is_full) {
            const BodyMat *mats[4] = {&ly->bm_qkv, &ly->bm_gate, &ly->bm_alpha, &ly->bm_beta};
            float *outs[4] = {bm->qkv[0], bm->z[0], bm->alpha[0], bm->beta[0]};
            dispatch_body_group(bm->pool, mats, outs, NULL, 4, 1, bm->x_norm[0], NULL);

            AsiConv1dCtx cctx = {bm->qkv[0], bm->conv_state[0][l], (const float *)tensor_data(cart, ly->ssm_conv1d),
                                 1, qkv_dim, c->ssm_conv_kernel, c->ssm_conv_kernel - 1};
            asi_pool_run(bm->pool, asi_conv1d_worker, &cctx);

            uint32_t n_heads = c->ssm_group_count, k_dim = c->ssm_state_size, v_dim = c->ssm_inner_size / n_heads;
            AsiDeltaNetCtx dctx = {
                bm->ssm_state[0][l], bm->qkv[0], bm->z[0], bm->alpha[0], bm->beta[0], bm->attn_out[0],
                (const float *)tensor_data(cart, ly->ssm_a),
                (const float *)tensor_data(cart, ly->ssm_dt_bias),
                (const float *)tensor_data(cart, ly->ssm_norm),
                1, n_heads, k_dim, v_dim, c->ssm_inner_size, qkv_dim, c->ssm_time_step_rank,
                1.0f / sqrtf((float)k_dim), c->rms_norm_eps, ATOMIC_VAR_INIT(0)
            };
            asi_pool_run(bm->pool, asi_deltanet_worker, &dctx);

            if (hess_proj_in) {
                float *hb = hess_proj_in + (size_t)l * c->ssm_inner_size;
                for (uint32_t blk = 0; blk < c->ssm_inner_size / 64; ++blk) {
                    float tmp[64];
                    memcpy(tmp, bm->attn_out[0] + blk * 64, 64 * sizeof(float));
                    fwht64_f32(tmp);
                    for (int j = 0; j < 64; ++j) hb[blk * 64 + j] += tmp[j] * tmp[j];
                }
            }
            const BodyMat *om[1] = {&ly->bm_ssm_out};
            float *oo[1] = {bm->proj_out[0]};
            dispatch_body_group(bm->pool, om, oo, NULL, 1, 1, bm->attn_out[0], NULL);
        } else {
            const BodyMat *mats[3] = {&ly->bm_q, &ly->bm_k, &ly->bm_v};
            float *outs[3] = {bm->qg[0], bm->k[0], bm->v[0]};
            dispatch_body_group(bm->pool, mats, outs, NULL, 3, 1, bm->x_norm[0], NULL);

            uint32_t n_kv = c->n_kv_heads, hd = c->head_dim, kv_dim = n_kv * hd;
            const float *kn_w = (const float *)tensor_data(cart, ly->attn_k_norm);
            for (uint32_t h = 0; h < n_kv; ++h) {
                float *kh = bm->k[0] + (size_t)h * hd;
                rmsnorm(kh, kh, kn_w, hd, c->rms_norm_eps);
                apply_rope_neox_partial(kh, c->rope_dim, pos, bm->rope_inv_freq);
            }
            uint16_t *k_dst = bm->k_cache[0][l] + (size_t)pos * kv_dim;
            uint16_t *v_dst = bm->v_cache[0][l] + (size_t)pos * kv_dim;
            for (uint32_t kv_i = 0; kv_i + 7 < kv_dim; kv_i += 8) {
                _mm_storeu_si128((__m128i *)(k_dst + kv_i), _mm256_cvtps_ph(_mm256_loadu_ps(bm->k[0] + kv_i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                _mm_storeu_si128((__m128i *)(v_dst + kv_i), _mm256_cvtps_ph(_mm256_loadu_ps(bm->v[0] + kv_i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            }
            AsiFullAttnCtx fctx = {
                bm->qg[0], bm->attn_out[0], bm->k_cache[0][l], bm->v_cache[0][l],
                (const float *)tensor_data(cart, ly->attn_q_norm), bm->rope_inv_freq,
                bm->thread_scores_blk, bm->thread_scores_cap,
                pos, c->n_heads, c->n_heads / n_kv, hd, c->n_heads * 2u * hd, kv_dim,
                c->rope_dim, c->rope_theta, c->rms_norm_eps, 1.0f / sqrtf((float)hd),
                ATOMIC_VAR_INIT(0)
            };
            asi_pool_run(bm->pool, asi_full_attn_worker, &fctx);

            if (hess_proj_in) {
                uint32_t ao = c->n_heads * hd;
                float *hb = hess_proj_in + (size_t)l * ao;
                for (uint32_t blk = 0; blk < ao / 64; ++blk) {
                    float tmp[64];
                    memcpy(tmp, bm->attn_out[0] + blk * 64, 64 * sizeof(float));
                    fwht64_f32(tmp);
                    for (int j = 0; j < 64; ++j) hb[blk * 64 + j] += tmp[j] * tmp[j];
                }
            }
            const BodyMat *om[1] = {&ly->bm_attn_out};
            float *oo[1] = {bm->proj_out[0]};
            dispatch_body_group(bm->pool, om, oo, NULL, 1, 1, bm->attn_out[0], NULL);
        }

        for (uint32_t i = 0; i < H; ++i) bm->x[0][i] += bm->proj_out[0][i];
        rmsnorm(bm->x_norm[0], bm->x[0], (const float *)tensor_data(cart, ly->post_attn_norm), H, c->rms_norm_eps);

        if (save_ffn_in) memcpy(save_ffn_in + (size_t)l * H, bm->x_norm[0], H * sizeof(float));
        if (hess_ffn_in) {
            float *hb = hess_ffn_in + (size_t)l * H;
            for (uint32_t blk = 0; blk < H / 64; ++blk) {
                float tmp[64];
                memcpy(tmp, bm->x_norm[0] + blk * 64, 64 * sizeof(float));
                fwht64_f32(tmp);
                for (int j = 0; j < 64; ++j) hb[blk * 64 + j] += tmp[j] * tmp[j];
            }
        }

        const BodyMat *fm[2] = {&ly->bm_ffn_gate, &ly->bm_ffn_up};
        float *fo[2] = {bm->ffn_gate[0], bm->ffn_up[0]};
        dispatch_body_group(bm->pool, fm, fo, NULL, 2, 1, bm->x_norm[0], NULL);
        fast_silu_mul_vec(bm->ffn_gate[0], bm->ffn_up[0], I);

        if (save_ffn_down_in) memcpy(save_ffn_down_in + (size_t)l * I, bm->ffn_gate[0], I * sizeof(float));
        if (hess_ffn_down_in) {
            float *hb = hess_ffn_down_in + (size_t)l * I;
            for (uint32_t blk = 0; blk < I / 64; ++blk) {
                float tmp[64];
                memcpy(tmp, bm->ffn_gate[0] + blk * 64, 64 * sizeof(float));
                fwht64_f32(tmp);
                for (int j = 0; j < 64; ++j) hb[blk * 64 + j] += tmp[j] * tmp[j];
            }
        }

        const BodyMat *dm[1] = {&ly->bm_ffn_down};
        float *do_[1] = {bm->proj_out[0]};
        dispatch_body_group(bm->pool, dm, do_, NULL, 1, 1, bm->ffn_gate[0], NULL);
        for (uint32_t i = 0; i < H; ++i) bm->x[0][i] += bm->proj_out[0][i];
    }

    rmsnorm(bm->x_norm[0], bm->x[0], (const float *)tensor_data(cart, bm->output_norm), H, c->rms_norm_eps);
    const AsiV2TensorEntry *lm = bm->output_weight ? bm->output_weight : bm->token_embd;
    if (exact_lm) {
        BodyMat lm_bm = {tensor_data(cart, lm), (int)c->vocab_size, (int)H, FMT_Q6_K};
        const BodyMat *lmm[1] = {&lm_bm};
        float *lmo[1] = {bm->logits[0]};
        dispatch_body_group(bm->pool, lmm, lmo, NULL, 1, 1, bm->x_norm[0], NULL);
    } else {
        lila_lhc_forward_pool(bm->lhc_idx, bm->lhc_ws, lhc_asi_dispatch, bm->pool,
                              tensor_data(cart, lm), bm->x_norm[0], bm->logits[0], 0);
    }
}

/* Forward pass for B=2 (batched matvecs across 2 independent tokens + 2x Sieve LM head) */
static void body_forward_b2(BodyModel *bm, int32_t tok0, int32_t tok1, uint32_t pos)
{
    const AsiV2Cartridge *cart = bm->cart;
    const AsiV2ModelConfig *c = &cart->config;
    uint32_t H = c->hidden_size, I = c->intermediate_size, qkv_dim = c->ssm_inner_size * 3;
    size_t emb_rb = lila_quant_row_bytes(bm->token_embd->quant_type, (int)H, 0);
    lila_dequant_row(bm->x[0], tensor_data(cart, bm->token_embd) + (size_t)tok0 * emb_rb, (int)H, bm->token_embd->quant_type, 0);
    lila_dequant_row(bm->x[1], tensor_data(cart, bm->token_embd) + (size_t)tok1 * emb_rb, (int)H, bm->token_embd->quant_type, 0);

    for (uint32_t l = 0; l < c->n_layers; ++l) {
        BodyLayer *ly = &bm->layers[l];
        rmsnorm(bm->x_norm[0], bm->x[0], (const float *)tensor_data(cart, ly->attn_norm), H, c->rms_norm_eps);
        rmsnorm(bm->x_norm[1], bm->x[1], (const float *)tensor_data(cart, ly->attn_norm), H, c->rms_norm_eps);

        if (!ly->is_full) {
            const BodyMat *mats[4] = {&ly->bm_qkv, &ly->bm_gate, &ly->bm_alpha, &ly->bm_beta};
            float *o0[4] = {bm->qkv[0], bm->z[0], bm->alpha[0], bm->beta[0]};
            float *o1[4] = {bm->qkv[1], bm->z[1], bm->alpha[1], bm->beta[1]};
            dispatch_body_group(bm->pool, mats, o0, o1, 4, 2, bm->x_norm[0], bm->x_norm[1]);

            for (int b = 0; b < 2; ++b) {
                AsiConv1dCtx cctx = {bm->qkv[b], bm->conv_state[b][l], (const float *)tensor_data(cart, ly->ssm_conv1d),
                                     1, qkv_dim, c->ssm_conv_kernel, c->ssm_conv_kernel - 1};
                asi_pool_run(bm->pool, asi_conv1d_worker, &cctx);
                uint32_t n_heads = c->ssm_group_count, k_dim = c->ssm_state_size, v_dim = c->ssm_inner_size / n_heads;
                AsiDeltaNetCtx dctx = {
                    bm->ssm_state[b][l], bm->qkv[b], bm->z[b], bm->alpha[b], bm->beta[b], bm->attn_out[b],
                    (const float *)tensor_data(cart, ly->ssm_a),
                    (const float *)tensor_data(cart, ly->ssm_dt_bias),
                    (const float *)tensor_data(cart, ly->ssm_norm),
                    1, n_heads, k_dim, v_dim, c->ssm_inner_size, qkv_dim, c->ssm_time_step_rank,
                    1.0f / sqrtf((float)k_dim), c->rms_norm_eps, ATOMIC_VAR_INIT(0)
                };
                asi_pool_run(bm->pool, asi_deltanet_worker, &dctx);
            }
            const BodyMat *om[1] = {&ly->bm_ssm_out};
            float *oo0[1] = {bm->proj_out[0]}, *oo1[1] = {bm->proj_out[1]};
            dispatch_body_group(bm->pool, om, oo0, oo1, 1, 2, bm->attn_out[0], bm->attn_out[1]);
        } else {
            const BodyMat *mats[3] = {&ly->bm_q, &ly->bm_k, &ly->bm_v};
            float *o0[3] = {bm->qg[0], bm->k[0], bm->v[0]};
            float *o1[3] = {bm->qg[1], bm->k[1], bm->v[1]};
            dispatch_body_group(bm->pool, mats, o0, o1, 3, 2, bm->x_norm[0], bm->x_norm[1]);

            uint32_t n_kv = c->n_kv_heads, hd = c->head_dim, kv_dim = n_kv * hd;
            const float *kn_w = (const float *)tensor_data(cart, ly->attn_k_norm);
            for (int b = 0; b < 2; ++b) {
                for (uint32_t h = 0; h < n_kv; ++h) {
                    float *kh = bm->k[b] + (size_t)h * hd;
                    rmsnorm(kh, kh, kn_w, hd, c->rms_norm_eps);
                    apply_rope_neox_partial(kh, c->rope_dim, pos, bm->rope_inv_freq);
                }
                uint16_t *k_dst = bm->k_cache[b][l] + (size_t)pos * kv_dim;
                uint16_t *v_dst = bm->v_cache[b][l] + (size_t)pos * kv_dim;
                for (uint32_t kv_i = 0; kv_i + 7 < kv_dim; kv_i += 8) {
                    _mm_storeu_si128((__m128i *)(k_dst + kv_i), _mm256_cvtps_ph(_mm256_loadu_ps(bm->k[b] + kv_i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                    _mm_storeu_si128((__m128i *)(v_dst + kv_i), _mm256_cvtps_ph(_mm256_loadu_ps(bm->v[b] + kv_i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                }
                AsiFullAttnCtx fctx = {
                    bm->qg[b], bm->attn_out[b], bm->k_cache[b][l], bm->v_cache[b][l],
                    (const float *)tensor_data(cart, ly->attn_q_norm), bm->rope_inv_freq,
                    bm->thread_scores_blk, bm->thread_scores_cap,
                    pos, c->n_heads, c->n_heads / n_kv, hd, c->n_heads * 2u * hd, kv_dim,
                    c->rope_dim, c->rope_theta, c->rms_norm_eps, 1.0f / sqrtf((float)hd),
                    ATOMIC_VAR_INIT(0)
                };
                asi_pool_run(bm->pool, asi_full_attn_worker, &fctx);
            }
            const BodyMat *om[1] = {&ly->bm_attn_out};
            float *oo0[1] = {bm->proj_out[0]}, *oo1[1] = {bm->proj_out[1]};
            dispatch_body_group(bm->pool, om, oo0, oo1, 1, 2, bm->attn_out[0], bm->attn_out[1]);
        }

        for (int b = 0; b < 2; ++b) {
            for (uint32_t i = 0; i < H; ++i) bm->x[b][i] += bm->proj_out[b][i];
            rmsnorm(bm->x_norm[b], bm->x[b], (const float *)tensor_data(cart, ly->post_attn_norm), H, c->rms_norm_eps);
        }
        const BodyMat *fm[2] = {&ly->bm_ffn_gate, &ly->bm_ffn_up};
        float *fo0[2] = {bm->ffn_gate[0], bm->ffn_up[0]}, *fo1[2] = {bm->ffn_gate[1], bm->ffn_up[1]};
        dispatch_body_group(bm->pool, fm, fo0, fo1, 2, 2, bm->x_norm[0], bm->x_norm[1]);
        fast_silu_mul_vec(bm->ffn_gate[0], bm->ffn_up[0], I);
        fast_silu_mul_vec(bm->ffn_gate[1], bm->ffn_up[1], I);

        const BodyMat *dm[1] = {&ly->bm_ffn_down};
        float *do0[1] = {bm->proj_out[0]}, *do1[1] = {bm->proj_out[1]};
        dispatch_body_group(bm->pool, dm, do0, do1, 1, 2, bm->ffn_gate[0], bm->ffn_gate[1]);
        for (int b = 0; b < 2; ++b) {
            for (uint32_t i = 0; i < H; ++i) bm->x[b][i] += bm->proj_out[b][i];
        }
    }

    const AsiV2TensorEntry *lm = bm->output_weight ? bm->output_weight : bm->token_embd;
    for (int b = 0; b < 2; ++b) {
        rmsnorm(bm->x_norm[b], bm->x[b], (const float *)tensor_data(cart, bm->output_norm), H, c->rms_norm_eps);
        lila_lhc_forward_pool(bm->lhc_idx, bm->lhc_ws, lhc_asi_dispatch, bm->pool,
                              tensor_data(cart, lm), bm->x_norm[b], bm->logits[b], 0);
    }
}

/* ───────────────────── Self-Test ───────────────────── */

static void run_self_tests(void)
{
    float w[64], x[64], wr[64], xr[64];
    for (int i = 0; i < 64; ++i) {
        w[i] = sinf(0.37f * (float)i + 0.1f) * 0.5f;
        x[i] = cosf(0.53f * (float)i - 0.2f) * 1.2f;
        wr[i] = w[i]; xr[i] = x[i];
    }
    fwht64_f32(wr); fwht64_f32(xr);
    double d0 = 0.0, d1 = 0.0;
    for (int i = 0; i < 64; ++i) { d0 += (double)w[i] * x[i]; d1 += (double)wr[i] * xr[i]; }
    if (fabs(d0 - d1) > 1e-4) {
        fprintf(stderr, "FWHT64 self-test FAILED: d0=%f d1=%f\n", d0, d1);
        exit(1);
    }

    /* Test Q3_V4b and Q2_V4 kernels against scalar dequantized dot product */
    float *mat = (float *)asi_aligned_alloc(64, 64 * 64 * sizeof(float));
    for (int i = 0; i < 64 * 64; ++i) mat[i] = sinf(0.11f * (float)i) * 0.3f;
    uint8_t *q3_buf = (uint8_t *)asi_aligned_alloc(64, Q3_V3_BLK_BYTES);
    uint8_t *q2_buf = (uint8_t *)asi_aligned_alloc(64, Q2_V4_BLK_BYTES);
    requant_q3_combolut(mat, 64, 64, 2, NULL, q3_buf);
    requant_q2_v4(mat, 64, 64, NULL, q2_buf);

    Q3V3LutBlock lut;
    q3_v3_build_lut_ex(&lut, x, 64, 1, 1.0f / 2048.0f);
    float out_q3[64], out_q2[64], ref_q3[64], ref_q2[64];
    q3_v4_tile_b1_avx2(q3_buf, 1, &lut, 64, out_q3);
    q2_v4_tile_b1_avx2(q2_buf, 1, &lut, 64, out_q2);

    static const float c8[8] = {
        -Q3_LM_A2 - Q3_LM_A1 - Q3_LM_A0, -Q3_LM_A2 - Q3_LM_A1 + Q3_LM_A0,
        -Q3_LM_A2 + Q3_LM_A1 - Q3_LM_A0, -Q3_LM_A2 + Q3_LM_A1 + Q3_LM_A0,
         Q3_LM_A2 - Q3_LM_A1 - Q3_LM_A0,  Q3_LM_A2 - Q3_LM_A1 + Q3_LM_A0,
         Q3_LM_A2 + Q3_LM_A1 - Q3_LM_A0,  Q3_LM_A2 + Q3_LM_A1 + Q3_LM_A0
    };
    static const float c4[4] = {
        -Q2_LM_A1 - Q2_LM_A0, -Q2_LM_A1 + Q2_LM_A0, Q2_LM_A1 - Q2_LM_A0, Q2_LM_A1 + Q2_LM_A0
    };
    for (int r = 0; r < 64; ++r) {
        int bo = r & 31, sh = (r >= 32) ? 4 : 0;
        uint16_t s3, s2;
        memcpy(&s3, q3_buf + 1536 + r * 2, 2);
        memcpy(&s2, q2_buf + 1024 + r * 2, 2);
        float f3 = fp16_to_fp32(s3), f2 = fp16_to_fp32(s2);
        double a3 = 0.0, a2 = 0.0;
        for (int g = 0; g < 16; ++g) {
            const uint8_t *gp3 = q3_buf + g * 96, *gp2 = q2_buf + g * 64;
            uint8_t n3_2 = (gp3[0 + bo] >> sh) & 0xF, n3_1 = (gp3[32 + bo] >> sh) & 0xF, n3_0 = (gp3[64 + bo] >> sh) & 0xF;
            uint8_t n2_1 = (gp2[0 + bo] >> sh) & 0xF, n2_0 = (gp2[32 + bo] >> sh) & 0xF;
            for (int j = 0; j < 4; ++j) {
                int q3 = (((n3_2 >> j) & 1) << 2) | (((n3_1 >> j) & 1) << 1) | ((n3_0 >> j) & 1);
                int q2 = (((n2_1 >> j) & 1) << 1) | ((n2_0 >> j) & 1);
                a3 += (double)(f3 * c8[q3]) * (double)xr[g * 4 + j];
                a2 += (double)(f2 * c4[q2]) * (double)xr[g * 4 + j];
            }
        }
        ref_q3[r] = (float)a3; ref_q2[r] = (float)a2;
    }
    double cs3 = cosine_sim(out_q3, ref_q3, 64), cs2 = cosine_sim(out_q2, ref_q2, 64);
    if (cs3 < 0.9995 || cs2 < 0.9995) {
        fprintf(stderr, "Kernel self-test FAILED: cs3=%.6f cs2=%.6f\n", cs3, cs2);
        exit(1);
    }
    asi_aligned_free(mat); asi_aligned_free(q3_buf); asi_aligned_free(q2_buf);
    printf("Self-tests PASSED: FWHT64 |d0-d1|=%.2e, Q3_V4 cos=%.6f, Q2_V4 cos=%.6f\n", fabs(d0 - d1), cs3, cs2);
}

/* ───────────────────── Main ───────────────────── */

int main(int argc, char **argv)
{
    const char *model_path = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi";
    int n_threads = 2;
    int n_runs = 9;
    if (argc >= 2 && atoi(argv[1]) > 0) n_threads = atoi(argv[1]);
    if (argc >= 3 && atoi(argv[2]) >= 7) n_runs = atoi(argv[2]);

    char cpu_buf[128] = {0};
    asi_cpu_feature_string(cpu_buf, sizeof(cpu_buf));
    printf("Exp C4-v2 ComboLUT V4 | CPU: %s | threads=%d | runs=%d\n", cpu_buf, n_threads, n_runs);
    run_self_tests();

    /* Tokenize calibration and evaluation English prompts */
    LilaAsiModel *lmodel = lila_asi_open(model_path, cpu_buf, sizeof(cpu_buf));
    if (!lmodel) { fprintf(stderr, "lila_asi_open failed: %s\n", cpu_buf); return 1; }
    LilaAsiTokenizer *tok = lila_asi_tok_create(lmodel);
    if (!tok) { fprintf(stderr, "lila_asi_tok_create failed\n"); return 1; }

    const char *cal_text =
        "Modern microprocessor pipelines balance memory bandwidth against execution port throughput. "
        "When matrix-vector multiplication streams quantized weights from DRAM, cache-line prefetching "
        "and register-resident accumulation determine whether the core stalls on latency or saturates "
        "the memory controller.";
    const char *eval_text =
        "In the early seventeenth century, astronomers across Europe began systematic telescopic "
        "observations of the night sky, discovering that Jupiter possessed four moons orbiting "
        "around it and that Venus exhibited a complete cycle of phases similar to those of the Moon. "
        "These empirical findings challenged long-standing geocentric models of the cosmos and "
        "demonstrated that careful mathematical analysis of physical measurements could uncover "
        "universal laws governing both terrestrial mechanics and celestial motion.";

    int32_t cal_ids[256], eval_ids[256];
    int32_t n_cal = lila_asi_tok_encode(tok, cal_text, strlen(cal_text), 0, cal_ids, 256);
    int32_t n_eval = lila_asi_tok_encode(tok, eval_text, strlen(eval_text), 0, eval_ids, 256);
    lila_asi_tok_free(tok);
    lila_asi_close(lmodel);
    printf("Tokenized prompts: cal_tokens=%d, eval_tokens=%d\n", n_cal, n_eval);
    if (n_eval < 65) { fprintf(stderr, "Need >= 64 eval transitions (got %d)\n", n_eval - 1); return 1; }

    AsiV2Cartridge cart;
    char err[256] = {0};
    if (asi_v2_open(model_path, &cart, err, sizeof(err)) != 0) {
        fprintf(stderr, "asi_v2_open failed: %s\n", err);
        return 1;
    }
    const AsiV2ModelConfig *c = &cart.config;
    const int n_layers = (int)c->n_layers;
    const uint32_t H = c->hidden_size, I = c->intermediate_size;

    /* Initialize BodyModel in Q6_K */
    BodyModel bm;
    memset(&bm, 0, sizeof(bm));
    bm.cart = &cart;
    bm.max_ctx = 256;
    bm.pool = asi_pool_create(n_threads);
    bm.token_embd = must_t(&cart, "token_embd.weight");
    bm.output_norm = must_t(&cart, "output_norm.weight");
    bm.output_weight = asi_v2_find_tensor(&cart, "output.weight");
    bm.thread_scores_cap = 8u * bm.max_ctx;
    bm.thread_scores_blk = (float *)calloc((size_t)n_threads * bm.thread_scores_cap, sizeof(float));
    bm.rope_inv_freq = (float *)malloc((c->rope_dim / 2) * sizeof(float));
    for (uint32_t i = 0; i < c->rope_dim / 2; ++i)
        bm.rope_inv_freq[i] = 1.0f / powf(c->rope_theta, (float)(2 * i) / (float)c->rope_dim);

    uint32_t qkv_dim = c->ssm_inner_size * 3;
    size_t ao = (size_t)c->n_heads * c->head_dim;
    if (c->ssm_inner_size > ao) ao = c->ssm_inner_size;
    for (int b = 0; b < 2; ++b) {
        bm.x[b] = (float *)asi_aligned_alloc(64, H * sizeof(float));
        bm.x_norm[b] = (float *)asi_aligned_alloc(64, H * sizeof(float));
        bm.qkv[b] = (float *)asi_aligned_alloc(64, qkv_dim * sizeof(float));
        bm.z[b] = (float *)asi_aligned_alloc(64, c->ssm_inner_size * sizeof(float));
        bm.qg[b] = (float *)asi_aligned_alloc(64, (size_t)c->n_heads * 2 * c->head_dim * sizeof(float));
        bm.k[b] = (float *)asi_aligned_alloc(64, (size_t)c->n_kv_heads * c->head_dim * sizeof(float));
        bm.v[b] = (float *)asi_aligned_alloc(64, (size_t)c->n_kv_heads * c->head_dim * sizeof(float));
        bm.attn_out[b] = (float *)asi_aligned_alloc(64, ao * sizeof(float));
        bm.proj_out[b] = (float *)asi_aligned_alloc(64, H * sizeof(float));
        bm.ffn_gate[b] = (float *)asi_aligned_alloc(64, I * sizeof(float));
        bm.ffn_up[b] = (float *)asi_aligned_alloc(64, I * sizeof(float));
        bm.alpha[b] = (float *)asi_aligned_alloc(64, c->ssm_time_step_rank * sizeof(float));
        bm.beta[b] = (float *)asi_aligned_alloc(64, c->ssm_time_step_rank * sizeof(float));
        bm.logits[b] = (float *)asi_aligned_alloc(64, c->vocab_size * sizeof(float));
    }

    char nm[64];
    for (int l = 0; l < n_layers; ++l) {
        BodyLayer *ly = &bm.layers[l];
        ly->is_full = (((l + 1) % (int)c->full_attention_interval) == 0);
        snprintf(nm, sizeof(nm), "blk.%d.attn_norm.weight", l); ly->attn_norm = must_t(&cart, nm);
        snprintf(nm, sizeof(nm), "blk.%d.post_attention_norm.weight", l); ly->post_attn_norm = must_t(&cart, nm);
        const AsiV2TensorEntry *te;
        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate.weight", l); te = must_t(&cart, nm);
        ly->bm_ffn_gate = (BodyMat){tensor_data(&cart, te), (int)te->shape[1], (int)te->shape[0], FMT_Q6_K};
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up.weight", l); te = must_t(&cart, nm);
        ly->bm_ffn_up = (BodyMat){tensor_data(&cart, te), (int)te->shape[1], (int)te->shape[0], FMT_Q6_K};
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down.weight", l); te = must_t(&cart, nm);
        ly->bm_ffn_down = (BodyMat){tensor_data(&cart, te), (int)te->shape[1], (int)te->shape[0], FMT_Q6_K};

        if (!ly->is_full) {
            snprintf(nm, sizeof(nm), "blk.%d.attn_qkv.weight", l); te = must_t(&cart, nm);
            ly->bm_qkv = (BodyMat){tensor_data(&cart, te), (int)te->shape[1], (int)te->shape[0], FMT_Q6_K};
            snprintf(nm, sizeof(nm), "blk.%d.attn_gate.weight", l); te = must_t(&cart, nm);
            ly->bm_gate = (BodyMat){tensor_data(&cart, te), (int)te->shape[1], (int)te->shape[0], FMT_Q6_K};
            snprintf(nm, sizeof(nm), "blk.%d.ssm_alpha.weight", l); te = must_t(&cart, nm);
            ly->bm_alpha = (BodyMat){tensor_data(&cart, te), (int)te->shape[1], (int)te->shape[0], FMT_Q6_K};
            snprintf(nm, sizeof(nm), "blk.%d.ssm_beta.weight", l); te = must_t(&cart, nm);
            ly->bm_beta = (BodyMat){tensor_data(&cart, te), (int)te->shape[1], (int)te->shape[0], FMT_Q6_K};
            snprintf(nm, sizeof(nm), "blk.%d.ssm_out.weight", l); te = must_t(&cart, nm);
            ly->bm_ssm_out = (BodyMat){tensor_data(&cart, te), (int)te->shape[1], (int)te->shape[0], FMT_Q6_K};
            snprintf(nm, sizeof(nm), "blk.%d.ssm_a", l); ly->ssm_a = must_t(&cart, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ssm_conv1d.weight", l); ly->ssm_conv1d = must_t(&cart, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ssm_dt.bias", l); ly->ssm_dt_bias = must_t(&cart, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ssm_norm.weight", l); ly->ssm_norm = must_t(&cart, nm);
            for (int b = 0; b < 2; ++b) {
                bm.conv_state[b][l] = (float *)calloc((size_t)(c->ssm_conv_kernel - 1) * qkv_dim, sizeof(float));
                bm.ssm_state[b][l] = (float *)calloc((size_t)c->ssm_group_count * c->ssm_state_size * (c->ssm_inner_size / c->ssm_group_count), sizeof(float));
            }
        } else {
            snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight", l); te = must_t(&cart, nm);
            ly->bm_q = (BodyMat){tensor_data(&cart, te), (int)te->shape[1], (int)te->shape[0], FMT_Q6_K};
            snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight", l); te = must_t(&cart, nm);
            ly->bm_k = (BodyMat){tensor_data(&cart, te), (int)te->shape[1], (int)te->shape[0], FMT_Q6_K};
            snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight", l); te = must_t(&cart, nm);
            ly->bm_v = (BodyMat){tensor_data(&cart, te), (int)te->shape[1], (int)te->shape[0], FMT_Q6_K};
            snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight", l); te = must_t(&cart, nm);
            ly->bm_attn_out = (BodyMat){tensor_data(&cart, te), (int)te->shape[1], (int)te->shape[0], FMT_Q6_K};
            snprintf(nm, sizeof(nm), "blk.%d.attn_q_norm.weight", l); ly->attn_q_norm = must_t(&cart, nm);
            snprintf(nm, sizeof(nm), "blk.%d.attn_k_norm.weight", l); ly->attn_k_norm = must_t(&cart, nm);
            for (int b = 0; b < 2; ++b) {
                bm.k_cache[b][l] = (uint16_t *)calloc((size_t)bm.max_ctx * c->n_kv_heads * c->head_dim, sizeof(uint16_t));
                bm.v_cache[b][l] = (uint16_t *)calloc((size_t)bm.max_ctx * c->n_kv_heads * c->head_dim, sizeof(uint16_t));
            }
        }
    }

    const AsiV2TensorEntry *lm = bm.output_weight ? bm.output_weight : bm.token_embd;
    int lm_rep = (lm->layout_flags & ASI_TENSOR_LAYOUT_AVX2_REPACK) ? 1 : 0;
    const AsiV2SectionEntry *sv = asi_v2_find_section(&cart, ASI_SEC_SIEVE_SKETCH);
    asi_pool_begin(bm.pool);
    if (sv && cart.base) {
        bm.lhc_idx = lila_lhc_from_serialized(LILA_LHC_MODE_1BIT_1024, cart.base + sv->offset, (size_t)sv->size,
                                              lm->quant_type, lm_rep, c->vocab_size, H);
    }
    if (!bm.lhc_idx) {
        bm.lhc_idx = lila_lhc_build_quant_pool(LILA_LHC_MODE_1BIT_1024, tensor_data(&cart, lm),
                                               lm->quant_type, lm_rep, c->vocab_size, H,
                                               (const float *)tensor_data(&cart, bm.output_norm),
                                               lhc_asi_dispatch, bm.pool);
    }
    bm.lhc_ws = lila_lhc_workspace_create(c->vocab_size, 2048u, (uint32_t)n_threads, 4u);

    /* 1. Calibration pass (Q6_K) to collect rotated diagonal Hessians */
    float *hess_attn_in = (float *)calloc((size_t)n_layers * H, sizeof(float));
    float *hess_proj_in = (float *)calloc((size_t)n_layers * ao, sizeof(float));
    float *hess_ffn_in = (float *)calloc((size_t)n_layers * H, sizeof(float));
    float *hess_ffn_down_in = (float *)calloc((size_t)n_layers * I, sizeof(float));

    body_model_reset_state(&bm);
    for (int t = 0; t < n_cal; ++t) {
        body_forward_b1(&bm, cal_ids[t], (uint32_t)t, 0,
                        hess_attn_in, hess_proj_in, hess_ffn_in, hess_ffn_down_in, NULL, NULL);
    }
    /* Add small epsilon floor to Hessians */
    for (size_t i = 0; i < (size_t)n_layers * H; ++i) { hess_attn_in[i] += 1e-6f; hess_ffn_in[i] += 1e-6f; }
    for (size_t i = 0; i < (size_t)n_layers * ao; ++i) hess_proj_in[i] += 1e-6f;
    for (size_t i = 0; i < (size_t)n_layers * I; ++i) hess_ffn_down_in[i] += 1e-6f;

    /* 2. Reference Q6_K evaluation pass on eval_ids (capture B=1, B=2 FFN activations + Q6_K logits) */
    float *ffn_in_b[2], *ffn_down_in_b[2];
    for (int b = 0; b < 2; ++b) {
        ffn_in_b[b] = (float *)asi_aligned_alloc(64, (size_t)n_layers * H * sizeof(float));
        ffn_down_in_b[b] = (float *)asi_aligned_alloc(64, (size_t)n_layers * I * sizeof(float));
    }
    float **q6_logits = (float **)malloc((size_t)(n_eval - 1) * sizeof(float *));
    int32_t *q6_top1 = (int32_t *)malloc((size_t)(n_eval - 1) * sizeof(int32_t));
    double q6_nll = 0.0;

    body_model_reset_state(&bm);
    for (int t = 0; t < n_eval - 1; ++t) {
        float *s_in = (t == 0) ? ffn_in_b[0] : ((t == 1) ? ffn_in_b[1] : NULL);
        float *s_dn = (t == 0) ? ffn_down_in_b[0] : ((t == 1) ? ffn_down_in_b[1] : NULL);
        body_forward_b1(&bm, eval_ids[t], (uint32_t)t, 1, NULL, NULL, NULL, NULL, s_in, s_dn);

        q6_logits[t] = (float *)malloc(c->vocab_size * sizeof(float));
        memcpy(q6_logits[t], bm.logits[0], c->vocab_size * sizeof(float));

        float mx = q6_logits[t][0];
        int32_t best = 0;
        for (uint32_t v = 1; v < c->vocab_size; ++v) {
            if (q6_logits[t][v] > mx) { mx = q6_logits[t][v]; best = (int32_t)v; }
        }
        q6_top1[t] = best;
        double sum_e = 0.0;
        for (uint32_t v = 0; v < c->vocab_size; ++v) sum_e += exp((double)q6_logits[t][v] - (double)mx);
        q6_nll -= ((double)q6_logits[t][eval_ids[t + 1]] - (double)mx - log(sum_e));
    }
    double q6_ppl = exp(q6_nll / (double)(n_eval - 1));
    printf("Q6_K exact baseline PPL over %d tokens = %.4f\n", n_eval - 1, q6_ppl);

    /* 3. Quantize all body projections for Q4_REPACK, Q3_V4c, and Q2_V4 (FFN), plus FFN ablations (V3, V4a, V4b) */
    printf("Quantizing 24-layer body weights (Q4_REPACK, Q3_V4c, Q2_V4 FFN, + V3/V4a/V4b FFN ablations)...\n");
    BodyMat *q4_mats = (BodyMat *)calloc(24 * 12, sizeof(BodyMat));
    BodyMat *q3c_mats = (BodyMat *)calloc(24 * 12, sizeof(BodyMat));
    BodyMat *q2_ffn_mats = (BodyMat *)calloc(24 * 3, sizeof(BodyMat));
    uint8_t *w_ffn_v3[72], *w_ffn_v4a[72], *w_ffn_v4b[72];
    const uint8_t *w_ffn_q6[72], *w_ffn_q4[72], *w_ffn_v4c[72], *w_ffn_q2[72];
    int ffn_rows[72], ffn_cols[72], ffn_act_idx[72];
    float *y_ref[2][72], *y_out[2][72];

    size_t max_mat_elems = (size_t)I * H;
    if ((size_t)qkv_dim * H > max_mat_elems) max_mat_elems = (size_t)qkv_dim * H;
    if ((size_t)c->n_heads * 2 * c->head_dim * H > max_mat_elems) max_mat_elems = (size_t)c->n_heads * 2 * c->head_dim * H;
    float *tmp_f32 = (float *)asi_aligned_alloc(64, max_mat_elems * sizeof(float));

    double mb_body_q6 = 0, mb_body_q4 = 0, mb_body_mixA = 0, mb_body_q3c = 0, mb_body_mixB = 0;

    typedef struct { BodyMat *src; int slot; const float *hess; int is_ffn; int ffn_kind; } QuantItem;
    for (int l = 0; l < n_layers; ++l) {
        BodyLayer *ly = &bm.layers[l];
        QuantItem items[9];
        int n_it = 0;
        items[n_it++] = (QuantItem){&ly->bm_ffn_gate, 0, hess_ffn_in + (size_t)l * H, 1, 0};
        items[n_it++] = (QuantItem){&ly->bm_ffn_up,   1, hess_ffn_in + (size_t)l * H, 1, 1};
        items[n_it++] = (QuantItem){&ly->bm_ffn_down, 2, hess_ffn_down_in + (size_t)l * I, 1, 2};
        if (!ly->is_full) {
            items[n_it++] = (QuantItem){&ly->bm_qkv,     3, hess_attn_in + (size_t)l * H, 0, -1};
            items[n_it++] = (QuantItem){&ly->bm_gate,    4, hess_attn_in + (size_t)l * H, 0, -1};
            items[n_it++] = (QuantItem){&ly->bm_alpha,   5, hess_attn_in + (size_t)l * H, 0, -1};
            items[n_it++] = (QuantItem){&ly->bm_beta,    6, hess_attn_in + (size_t)l * H, 0, -1};
            items[n_it++] = (QuantItem){&ly->bm_ssm_out, 7, hess_proj_in + (size_t)l * c->ssm_inner_size, 0, -1};
        } else {
            items[n_it++] = (QuantItem){&ly->bm_q,        3, hess_attn_in + (size_t)l * H, 0, -1};
            items[n_it++] = (QuantItem){&ly->bm_k,        4, hess_attn_in + (size_t)l * H, 0, -1};
            items[n_it++] = (QuantItem){&ly->bm_v,        5, hess_attn_in + (size_t)l * H, 0, -1};
            items[n_it++] = (QuantItem){&ly->bm_attn_out, 6, hess_proj_in + (size_t)l * (c->n_heads * c->head_dim), 0, -1};
        }

        for (int ii = 0; ii < n_it; ++ii) {
            BodyMat *src = items[ii].src;
            int rows = src->rows, cols = src->cols;
            lila_asi_dequant_f32(src->w, 14u, 0u, cols, rows, tmp_f32);

            size_t sz_q6 = lila_quant_matrix_bytes(14u, cols, rows, 0, 0);
            size_t sz_q4 = body_mat_bytes(rows, cols, FMT_Q4_REPACK);
            size_t sz_q3 = body_mat_bytes(rows, cols, FMT_Q3_V4C);

            uint8_t *p_q4 = (uint8_t *)asi_aligned_alloc(64, sz_q4);
            uint8_t *p_q3c = (uint8_t *)asi_aligned_alloc(64, sz_q3);
            lila_asi_requant_q4_repack(tmp_f32, rows, cols, 0, 8, p_q4);
            requant_q3_combolut(tmp_f32, rows, cols, 3, items[ii].hess, p_q3c);

            int idx = l * 12 + items[ii].slot;
            q4_mats[idx] = (BodyMat){p_q4, rows, cols, FMT_Q4_REPACK};
            q3c_mats[idx] = (BodyMat){p_q3c, rows, cols, FMT_Q3_V4C};

            mb_body_q6 += (double)sz_q6 * 1e-6;
            mb_body_q4 += (double)sz_q4 * 1e-6;
            mb_body_q3c += (double)sz_q3 * 1e-6;

            if (items[ii].is_ffn) {
                size_t sz_q2 = body_mat_bytes(rows, cols, FMT_Q2_V4);
                uint8_t *p_q2 = (uint8_t *)asi_aligned_alloc(64, sz_q2);
                requant_q2_v4(tmp_f32, rows, cols, items[ii].hess, p_q2);
                q2_ffn_mats[l * 3 + items[ii].ffn_kind] = (BodyMat){p_q2, rows, cols, FMT_Q2_V4};

                mb_body_mixA += (double)sz_q3 * 1e-6;
                mb_body_mixB += (double)sz_q2 * 1e-6;

                int m = l * 3 + items[ii].ffn_kind;
                ffn_rows[m] = rows; ffn_cols[m] = cols;
                ffn_act_idx[m] = (items[ii].ffn_kind < 2) ? l : (24 + l);
                w_ffn_q6[m] = src->w;
                w_ffn_q4[m] = p_q4;
                w_ffn_v4c[m] = p_q3c;
                w_ffn_q2[m] = p_q2;
                w_ffn_v3[m] = (uint8_t *)asi_aligned_alloc(64, sz_q3);
                w_ffn_v4a[m] = (uint8_t *)asi_aligned_alloc(64, sz_q3);
                w_ffn_v4b[m] = (uint8_t *)asi_aligned_alloc(64, sz_q3);
                requant_q3_combolut(tmp_f32, rows, cols, 0, NULL, w_ffn_v3[m]);
                requant_q3_combolut(tmp_f32, rows, cols, 1, NULL, w_ffn_v4a[m]);
                requant_q3_combolut(tmp_f32, rows, cols, 2, NULL, w_ffn_v4b[m]);

                for (int b = 0; b < 2; ++b) {
                    y_ref[b][m] = (float *)asi_aligned_alloc(64, (size_t)rows * sizeof(float));
                    y_out[b][m] = (float *)asi_aligned_alloc(64, (size_t)rows * sizeof(float));
                    const float *ax = (items[ii].ffn_kind < 2) ? (ffn_in_b[b] + (size_t)l * H) : (ffn_down_in_b[b] + (size_t)l * I);
                    for (int r = 0; r < rows; ++r) {
                        const float *wr = tmp_f32 + (size_t)r * (size_t)cols;
                        double acc = 0.0;
                        for (int c_i = 0; c_i < cols; ++c_i) acc += (double)wr[c_i] * (double)ax[c_i];
                        y_ref[b][m][r] = (float)acc;
                    }
                }
            } else {
                mb_body_mixA += (double)sz_q4 * 1e-6;
                mb_body_mixB += (double)sz_q4 * 1e-6;
            }
        }
    }
    asi_aligned_free(tmp_f32);

    /* ───────────────────── TASK 1: 72-Matrix FFN Ablation ───────────────────── */
    const int n_q8k_tok = 24 * 4 + 24 * 14;
    const int n_blk64_tok = 24 * 16 + 24 * 56;
    LilaQ8KBlock *t1_q8k[2];
    LilaQ8_64Block *t1_q864_b1[2], *t1_q864_b2;
    Q3V3LutBlock *t1_lut_v3[2], *t1_lut_v4a[2], *t1_lut_v4b[2];

    for (int b = 0; b < 2; ++b) {
        t1_q8k[b] = (LilaQ8KBlock *)asi_aligned_alloc(64, (size_t)n_q8k_tok * sizeof(LilaQ8KBlock));
        t1_q864_b1[b] = lila_q8_64_alloc((size_t)n_blk64_tok);
        t1_lut_v3[b] = (Q3V3LutBlock *)asi_aligned_alloc(64, (size_t)n_blk64_tok * sizeof(Q3V3LutBlock));
        t1_lut_v4a[b] = (Q3V3LutBlock *)asi_aligned_alloc(64, (size_t)n_blk64_tok * sizeof(Q3V3LutBlock));
        t1_lut_v4b[b] = (Q3V3LutBlock *)asi_aligned_alloc(64, (size_t)n_blk64_tok * sizeof(Q3V3LutBlock));
    }
    t1_q864_b2 = lila_q8_64_alloc((size_t)n_blk64_tok * 2);

    double prep_q6 = 0, prep_q4 = 0, prep_v3 = 0, prep_v4a = 0, prep_v4b = 0;
    for (int it = 0; it < 20; ++it) {
        double t0 = now_ns_d();
        for (int l = 0; l < n_layers; ++l) {
            quantize_vec_q8k(t1_q8k[0] + l * 4, ffn_in_b[0] + (size_t)l * H, (int)H);
            quantize_vec_q8k(t1_q8k[0] + 96 + l * 14, ffn_down_in_b[0] + (size_t)l * I, (int)I);
        }
        double t1 = now_ns_d();
        for (int l = 0; l < n_layers; ++l) {
            quantize_vec_q8_64_fast(t1_q864_b1[0] + l * 16, ffn_in_b[0] + (size_t)l * H, (int)H);
            quantize_vec_q8_64_fast(t1_q864_b1[0] + 384 + l * 56, ffn_down_in_b[0] + (size_t)l * I, (int)I);
        }
        double t2 = now_ns_d();
        for (int l = 0; l < n_layers; ++l) {
            q3_v3_build_lut_ex(t1_lut_v3[0] + l * 16, ffn_in_b[0] + (size_t)l * H, (int)H, 0, 1.0f);
            q3_v3_build_lut_ex(t1_lut_v3[0] + 384 + l * 56, ffn_down_in_b[0] + (size_t)l * I, (int)I, 0, 1.0f);
        }
        double t3 = now_ns_d();
        for (int l = 0; l < n_layers; ++l) {
            q3_v3_build_lut_ex(t1_lut_v4a[0] + l * 16, ffn_in_b[0] + (size_t)l * H, (int)H, 1, 1.0f);
            q3_v3_build_lut_ex(t1_lut_v4a[0] + 384 + l * 56, ffn_down_in_b[0] + (size_t)l * I, (int)I, 1, 1.0f);
        }
        double t4 = now_ns_d();
        for (int l = 0; l < n_layers; ++l) {
            q3_v3_build_lut_ex(t1_lut_v4b[0] + l * 16, ffn_in_b[0] + (size_t)l * H, (int)H, 1, 1.0f / 2048.0f);
            q3_v3_build_lut_ex(t1_lut_v4b[0] + 384 + l * 56, ffn_down_in_b[0] + (size_t)l * I, (int)I, 1, 1.0f / 2048.0f);
        }
        double t5 = now_ns_d();
        if (it >= 5) {
            prep_q6 += (t1 - t0) * 1e-6;
            prep_q4 += (t2 - t1) * 1e-6;
            prep_v3 += (t3 - t2) * 1e-6;
            prep_v4a += (t4 - t3) * 1e-6;
            prep_v4b += (t5 - t4) * 1e-6;
        }
    }
    prep_q6 /= 15.0; prep_q4 /= 15.0; prep_v3 /= 15.0; prep_v4a /= 15.0; prep_v4b /= 15.0;

    for (int l = 0; l < n_layers; ++l) {
        quantize_vec_q8k(t1_q8k[1] + l * 4, ffn_in_b[1] + (size_t)l * H, (int)H);
        quantize_vec_q8k(t1_q8k[1] + 96 + l * 14, ffn_down_in_b[1] + (size_t)l * I, (int)I);
        quantize_vec_q8_64_fast(t1_q864_b1[1] + l * 16, ffn_in_b[1] + (size_t)l * H, (int)H);
        quantize_vec_q8_64_fast(t1_q864_b1[1] + 384 + l * 56, ffn_down_in_b[1] + (size_t)l * I, (int)I);
        quantize_vec_q8_64_fast_strided(t1_q864_b2 + l * 32 + 0, 2, ffn_in_b[0] + (size_t)l * H, (int)H);
        quantize_vec_q8_64_fast_strided(t1_q864_b2 + l * 32 + 1, 2, ffn_in_b[1] + (size_t)l * H, (int)H);
        quantize_vec_q8_64_fast_strided(t1_q864_b2 + 768 + l * 112 + 0, 2, ffn_down_in_b[0] + (size_t)l * I, (int)I);
        quantize_vec_q8_64_fast_strided(t1_q864_b2 + 768 + l * 112 + 1, 2, ffn_down_in_b[1] + (size_t)l * I, (int)I);
        q3_v3_build_lut_ex(t1_lut_v3[1] + l * 16, ffn_in_b[1] + (size_t)l * H, (int)H, 0, 1.0f);
        q3_v3_build_lut_ex(t1_lut_v3[1] + 384 + l * 56, ffn_down_in_b[1] + (size_t)l * I, (int)I, 0, 1.0f);
        q3_v3_build_lut_ex(t1_lut_v4a[1] + l * 16, ffn_in_b[1] + (size_t)l * H, (int)H, 1, 1.0f);
        q3_v3_build_lut_ex(t1_lut_v4a[1] + 384 + l * 56, ffn_down_in_b[1] + (size_t)l * I, (int)I, 1, 1.0f);
        q3_v3_build_lut_ex(t1_lut_v4b[1] + l * 16, ffn_in_b[1] + (size_t)l * H, (int)H, 1, 1.0f / 2048.0f);
        q3_v3_build_lut_ex(t1_lut_v4b[1] + 384 + l * 56, ffn_down_in_b[1] + (size_t)l * I, (int)I, 1, 1.0f / 2048.0f);
    }

    double mb_72_q6 = 72.0 * (double)lila_quant_matrix_bytes(14u, (int)H, (int)I, 0, 0) * 1e-6;
    double mb_72_q4 = 72.0 * (double)body_mat_bytes((int)I, (int)H, FMT_Q4_REPACK) * 1e-6;
    double mb_72_q3 = 72.0 * (double)body_mat_bytes((int)I, (int)H, FMT_Q3_V4C) * 1e-6;
    double mb_72_q2 = 72.0 * (double)body_mat_bytes((int)I, (int)H, FMT_Q2_V4) * 1e-6;

    printf("\n72-FFN Prep (48 x 1024 + 24 x 3584, mean ms): Q8_K=%.3f | Q8_64_nocpuid=%.3f | V3_LUT=%.3f | V4a_FWHT=%.3f | V4bc_FWHT=%.3f\n",
           prep_q6, prep_q4, prep_v3, prep_v4a, prep_v4b);

    struct {
        const char *name;
        double bpw;
        double mb;
        double prep_ms;
        void (*fn)(int, int, void *);
        const uint8_t **w;
        const void *act0_b1;
        const void *act0_b2;
        const void *act1_b2;
    } t1_fmts[7] = {
        {"Q6_K (dot2)",           6.5625, mb_72_q6, prep_q6,  worker72_q6k,       w_ffn_q6,                   t1_q8k[0],     t1_q8k[0],     t1_q8k[1]},
        {"Q4_REPACK (row-pf)",    4.2500, mb_72_q4, prep_q4,  worker72_q4_repack, w_ffn_q4,                   t1_q864_b1[0], t1_q864_b2,    NULL},
        {"Q3_COMBOLUT_V3 (unif)", 3.2500, mb_72_q3, prep_v3,  worker72_q3_v3,     (const uint8_t **)w_ffn_v3, t1_lut_v3[0],  t1_lut_v3[0],  t1_lut_v3[1]},
        {"Q3_V4a (+FWHT)",        3.2500, mb_72_q3, prep_v4a, worker72_q3_v3,     (const uint8_t **)w_ffn_v4a,t1_lut_v4a[0], t1_lut_v4a[0], t1_lut_v4a[1]},
        {"Q3_V4b (+FWHT+LM)",     3.2500, mb_72_q3, prep_v4b, worker72_q3_v4,     (const uint8_t **)w_ffn_v4b,t1_lut_v4b[0], t1_lut_v4b[0], t1_lut_v4b[1]},
        {"Q3_V4c (+FWHT+LM+LS)",  3.2500, mb_72_q3, prep_v4b, worker72_q3_v4,     w_ffn_v4c,                  t1_lut_v4b[0], t1_lut_v4b[0], t1_lut_v4b[1]},
        {"Q2_V4  (+FWHT+LM+LS)",  2.2500, mb_72_q2, prep_v4b, worker72_q2_v4,     w_ffn_q2,                   t1_lut_v4b[0], t1_lut_v4b[0], t1_lut_v4b[1]},
    };

    double *t1_times = (double *)malloc((size_t)(7 * 2 * n_runs) * sizeof(double));
    double t1_cos[7][2];

    for (int fi = 0; fi < 7; ++fi) {
        for (int bi = 0; bi < 2; ++bi) {
            int B = (bi == 0) ? 1 : 2;
            Ffn72Ctx ctx;
            ctx.n_mats = 72; ctx.batch = B;
            for (int m = 0; m < 72; ++m) {
                ctx.w[m] = t1_fmts[fi].w[m];
                ctx.rows[m] = ffn_rows[m]; ctx.cols[m] = ffn_cols[m]; ctx.act_idx[m] = ffn_act_idx[m];
                ctx.out0[m] = y_out[0][m]; ctx.out1[m] = y_out[1][m];
            }
            ffn72_init_tiles(&ctx);
            ctx.act0 = (B == 1) ? t1_fmts[fi].act0_b1 : t1_fmts[fi].act0_b2;
            ctx.act1 = (B == 1) ? NULL : t1_fmts[fi].act1_b2;
            for (int w = 0; w < 2; ++w) { atomic_init(&ctx.next_task, 0); asi_pool_run(bm.pool, t1_fmts[fi].fn, &ctx); }
            double csum = 0.0;
            for (int m = 0; m < 72; ++m) {
                csum += cosine_sim(y_out[0][m], y_ref[0][m], (size_t)ffn_rows[m]);
                if (B == 2) csum += cosine_sim(y_out[1][m], y_ref[1][m], (size_t)ffn_rows[m]);
            }
            t1_cos[fi][bi] = csum / (double)(72 * B);
        }
    }

    for (int r = 0; r < n_runs; ++r) {
        for (int fi = 0; fi < 7; ++fi) {
            for (int bi = 0; bi < 2; ++bi) {
                int B = (bi == 0) ? 1 : 2;
                Ffn72Ctx ctx;
                ctx.n_mats = 72; ctx.batch = B;
                for (int m = 0; m < 72; ++m) {
                    ctx.w[m] = t1_fmts[fi].w[m];
                    ctx.rows[m] = ffn_rows[m]; ctx.cols[m] = ffn_cols[m]; ctx.act_idx[m] = ffn_act_idx[m];
                    ctx.out0[m] = y_out[0][m]; ctx.out1[m] = y_out[1][m];
                }
                ffn72_init_tiles(&ctx);
                ctx.act0 = (B == 1) ? t1_fmts[fi].act0_b1 : t1_fmts[fi].act0_b2;
                ctx.act1 = (B == 1) ? NULL : t1_fmts[fi].act1_b2;
                atomic_init(&ctx.next_task, 0);
                double t0 = now_ns_d();
                asi_pool_run(bm.pool, t1_fmts[fi].fn, &ctx);
                double t1 = now_ns_d();
                t1_times[(fi * 2 + bi) * n_runs + r] = ((t1 - t0) * 1e-6) / (double)B;
            }
        }
    }

    printf("\n=== TASK 1: 72-MATRIX FFN ABLATION (gate+up+down x 24L, 264.24M weights) ===\n");
    printf("%-22s | %6s | %7s | %5s | %18s | %8s | %10s | %9s\n",
           "Format", "bpw", "MB/tok", "Batch", "ms/tok med(min/max)", "tot(+prp)", "GB/s(med)", "CosSim");
    printf("---------------------------------------------------------------------------------------------------------\n");
    for (int fi = 0; fi < 7; ++fi) {
        for (int bi = 0; bi < 2; ++bi) {
            int B = (bi == 0) ? 1 : 2;
            double *tr = t1_times + (fi * 2 + bi) * n_runs;
            qsort(tr, (size_t)n_runs, sizeof(double), cmp_double);
            double med = tr[n_runs / 2], tmin = tr[0], tmax = tr[n_runs - 1];
            double gbs = t1_fmts[fi].mb / (med * (double)B);
            printf("%-22s | %6.3f | %7.2f | B=%-3d | %6.2f (%5.2f/%5.2f) | %8.2f | %10.2f | %9.6f\n",
                   t1_fmts[fi].name, t1_fmts[fi].bpw, t1_fmts[fi].mb, B, med, tmin, tmax, med + t1_fmts[fi].prep_ms, gbs, t1_cos[fi][bi]);
        }
    }
    free(t1_times);

    /* ───────────────────── TASK 2: End-to-End 24-Layer Quality & Speed Validation ───────────────────── */
    /* Save Q6_K BodyMats so we can restore or switch configs cleanly */
    BodyMat q6_saved[24 * 12];
    for (int l = 0; l < n_layers; ++l) {
        BodyLayer *ly = &bm.layers[l];
        q6_saved[l * 12 + 0] = ly->bm_ffn_gate;
        q6_saved[l * 12 + 1] = ly->bm_ffn_up;
        q6_saved[l * 12 + 2] = ly->bm_ffn_down;
        if (!ly->is_full) {
            q6_saved[l * 12 + 3] = ly->bm_qkv;
            q6_saved[l * 12 + 4] = ly->bm_gate;
            q6_saved[l * 12 + 5] = ly->bm_alpha;
            q6_saved[l * 12 + 6] = ly->bm_beta;
            q6_saved[l * 12 + 7] = ly->bm_ssm_out;
        } else {
            q6_saved[l * 12 + 3] = ly->bm_q;
            q6_saved[l * 12 + 4] = ly->bm_k;
            q6_saved[l * 12 + 5] = ly->bm_v;
            q6_saved[l * 12 + 6] = ly->bm_attn_out;
        }
    }

    struct {
        const char *name;
        double body_mb;
        int ffn_mode;  /* 0=Q6, 1=Q4, 2=Q3c, 3=Q2 */
        int attn_mode; /* 0=Q6, 1=Q4, 2=Q3c */
    } configs[5] = {
        {"Q6_K Baseline",             mb_body_q6,   0, 0},
        {"Q4_REPACK Full Body",       mb_body_q4,   1, 1},
        {"Mixed-A (Q3_V4c FFN+Q4)",   mb_body_mixA, 2, 1},
        {"Full-Body Q3_V4c",          mb_body_q3c,  2, 2},
        {"Mixed-B (Q2_V4 FFN+Q4)",    mb_body_mixB, 3, 1},
    };

    double cfg_ppl[5], cfg_kl[5], cfg_top1[5];
    double *t2_times = (double *)malloc((size_t)(5 * 2 * n_runs) * sizeof(double));

    for (int ci = 0; ci < 5; ++ci) {
        /* Configure BodyModel pointers */
        for (int l = 0; l < n_layers; ++l) {
            BodyLayer *ly = &bm.layers[l];
            BodyMat *f_src = (configs[ci].ffn_mode == 0) ? &q6_saved[l * 12] :
                             (configs[ci].ffn_mode == 1) ? &q4_mats[l * 12] :
                             (configs[ci].ffn_mode == 2) ? &q3c_mats[l * 12] : NULL;
            if (configs[ci].ffn_mode == 3) {
                ly->bm_ffn_gate = q2_ffn_mats[l * 3 + 0];
                ly->bm_ffn_up   = q2_ffn_mats[l * 3 + 1];
                ly->bm_ffn_down = q2_ffn_mats[l * 3 + 2];
            } else {
                ly->bm_ffn_gate = f_src[0];
                ly->bm_ffn_up   = f_src[1];
                ly->bm_ffn_down = f_src[2];
            }
            BodyMat *a_src = (configs[ci].attn_mode == 0) ? &q6_saved[l * 12] :
                             (configs[ci].attn_mode == 1) ? &q4_mats[l * 12] : &q3c_mats[l * 12];
            if (!ly->is_full) {
                ly->bm_qkv     = a_src[3];
                ly->bm_gate    = a_src[4];
                ly->bm_alpha   = a_src[5];
                ly->bm_beta    = a_src[6];
                ly->bm_ssm_out = a_src[7];
            } else {
                ly->bm_q        = a_src[3];
                ly->bm_k        = a_src[4];
                ly->bm_v        = a_src[5];
                ly->bm_attn_out = a_src[6];
            }
        }

        if (ci == 0) {
            cfg_ppl[0] = q6_ppl; cfg_kl[0] = 0.0; cfg_top1[0] = 1.0;
        } else {
            body_model_reset_state(&bm);
            double nll = 0.0, kl_sum = 0.0;
            int match = 0;
            for (int t = 0; t < n_eval - 1; ++t) {
                body_forward_b1(&bm, eval_ids[t], (uint32_t)t, 1, NULL, NULL, NULL, NULL, NULL, NULL);
                const float *lg = bm.logits[0];
                const float *lg_ref = q6_logits[t];
                float mx = lg[0], mx_ref = lg_ref[0];
                int32_t best = 0;
                for (uint32_t v = 1; v < c->vocab_size; ++v) {
                    if (lg[v] > mx) { mx = lg[v]; best = (int32_t)v; }
                    if (lg_ref[v] > mx_ref) mx_ref = lg_ref[v];
                }
                if (best == q6_top1[t]) ++match;
                double sum_e = 0.0, sum_er = 0.0;
                for (uint32_t v = 0; v < c->vocab_size; ++v) {
                    sum_e += exp((double)lg[v] - (double)mx);
                    sum_er += exp((double)lg_ref[v] - (double)mx_ref);
                }
                double lse = (double)mx + log(sum_e);
                double lse_r = (double)mx_ref + log(sum_er);
                nll -= ((double)lg[eval_ids[t + 1]] - lse);
                double kl = 0.0;
                for (uint32_t v = 0; v < c->vocab_size; ++v) {
                    double log_p = (double)lg[v] - lse;
                    double log_pr = (double)lg_ref[v] - lse_r;
                    double pr = exp(log_pr);
                    if (pr > 1e-12) kl += pr * (log_pr - log_p);
                }
                kl_sum += kl;
            }
            cfg_ppl[ci] = exp(nll / (double)(n_eval - 1));
            cfg_kl[ci] = kl_sum / (double)(n_eval - 1);
            cfg_top1[ci] = (double)match / (double)(n_eval - 1);
        }

        /* Warmup B=1 and B=2 speed */
        body_model_reset_state(&bm);
        for (int w = 0; w < 2; ++w) {
            body_forward_b1(&bm, eval_ids[w], (uint32_t)w, 0, NULL, NULL, NULL, NULL, NULL, NULL);
            body_forward_b2(&bm, eval_ids[w], eval_ids[w + 1], (uint32_t)w);
        }
    }

    /* Interleaved round-robin speed benchmark across all 5 configs x B=1,2 */
    for (int r = 0; r < n_runs; ++r) {
        for (int ci = 0; ci < 5; ++ci) {
            for (int l = 0; l < n_layers; ++l) {
                BodyLayer *ly = &bm.layers[l];
                BodyMat *f_src = (configs[ci].ffn_mode == 0) ? &q6_saved[l * 12] :
                                 (configs[ci].ffn_mode == 1) ? &q4_mats[l * 12] :
                                 (configs[ci].ffn_mode == 2) ? &q3c_mats[l * 12] : NULL;
                if (configs[ci].ffn_mode == 3) {
                    ly->bm_ffn_gate = q2_ffn_mats[l * 3 + 0];
                    ly->bm_ffn_up   = q2_ffn_mats[l * 3 + 1];
                    ly->bm_ffn_down = q2_ffn_mats[l * 3 + 2];
                } else {
                    ly->bm_ffn_gate = f_src[0]; ly->bm_ffn_up = f_src[1]; ly->bm_ffn_down = f_src[2];
                }
                BodyMat *a_src = (configs[ci].attn_mode == 0) ? &q6_saved[l * 12] :
                                 (configs[ci].attn_mode == 1) ? &q4_mats[l * 12] : &q3c_mats[l * 12];
                if (!ly->is_full) {
                    ly->bm_qkv = a_src[3]; ly->bm_gate = a_src[4]; ly->bm_alpha = a_src[5];
                    ly->bm_beta = a_src[6]; ly->bm_ssm_out = a_src[7];
                } else {
                    ly->bm_q = a_src[3]; ly->bm_k = a_src[4]; ly->bm_v = a_src[5]; ly->bm_attn_out = a_src[6];
                }
            }
            double t0 = now_ns_d();
            body_forward_b1(&bm, eval_ids[r % (n_eval - 2)], (uint32_t)(r % 16), 0, NULL, NULL, NULL, NULL, NULL, NULL);
            double t1 = now_ns_d();
            body_forward_b2(&bm, eval_ids[r % (n_eval - 2)], eval_ids[(r + 1) % (n_eval - 2)], (uint32_t)(r % 16));
            double t2 = now_ns_d();
            t2_times[(ci * 2 + 0) * n_runs + r] = (t1 - t0) * 1e-6;
            t2_times[(ci * 2 + 1) * n_runs + r] = ((t2 - t1) * 1e-6) / 2.0;
        }
    }

    printf("\n=== TASK 2: END-TO-END 24-LAYER QWEN3.5-0.8B VALIDATION (%d eval tokens) ===\n", n_eval - 1);
    printf("%-24s | %7s | %8s | %8s | %7s | %18s | %7s | %18s | %7s\n",
           "Configuration", "Body MB", "PPL", "Mean KL", "Top1%", "B=1 ms/tok(min/mx)", "B1 tok/s", "B=2 ms/tok(min/mx)", "B2 tok/s");
    printf("---------------------------------------------------------------------------------------------------------------------------------\n");
    for (int ci = 0; ci < 5; ++ci) {
        double *tr1 = t2_times + (ci * 2 + 0) * n_runs;
        double *tr2 = t2_times + (ci * 2 + 1) * n_runs;
        qsort(tr1, (size_t)n_runs, sizeof(double), cmp_double);
        qsort(tr2, (size_t)n_runs, sizeof(double), cmp_double);
        double m1 = tr1[n_runs / 2], m2 = tr2[n_runs / 2];
        printf("%-24s | %7.2f | %8.4f | %8.5f | %6.2f%% | %6.2f (%5.2f/%5.2f) | %7.2f | %6.2f (%5.2f/%5.2f) | %7.2f\n",
               configs[ci].name, configs[ci].body_mb, cfg_ppl[ci], cfg_kl[ci], 100.0 * cfg_top1[ci],
               m1, tr1[0], tr1[n_runs - 1], 1000.0 / m1,
               m2, tr2[0], tr2[n_runs - 1], 1000.0 / m2);
    }

    asi_pool_end(bm.pool);
    asi_pool_destroy(bm.pool);
    asi_v2_close(&cart);
    return 0;
}
