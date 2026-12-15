/*
 * exp_c3_fused_perm_ops.c — Exp C3: Operator Fusion & Execution-Order Permutations
 *
 * Benchmarks 3 concrete fusion & permutation comparisons on real weights of BOTH:
 *   1. lila_qwen35_08b_trained.asi (Q6_K)
 *   2. lila_qwen35_08b_v26_r4.asi  (Q4_REPACK)
 *
 * Tests:
 *   A. Fused RMSNorm + Quantize (Q8_K / Q8_64) across 48 calls/token
 *   B. FFN Execution Permutations: Perm 1 (Unfused) vs Perm 2 (Paired gate+up+SiLU*up)
 *      vs Perm 3 (Block-tiled fully fused -> down for T = 32, 64, 128, 256)
 *   C. DeltaNet Multi-Projection Dispatch (4 separate vs 1 fused vs 256 KiB Wafer-Stream)
 *
 * Zero modifications to source/engine/asi/ or source/engine/runtime/.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "asi_v2.h"
#include "asi_platform.h"
#include "asi_cpu.h"
#include "asi_pool.h"
#include "q4k.h"

#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

static inline double now_ns_d(void) { return (double)asi_monotonic_ns(); }

static const uint8_t *tensor_data(const AsiV2Cartridge *cart, const AsiV2TensorEntry *t) {
    return cart->weights_data + t->data_offset;
}

static const AsiV2TensorEntry *must_t(const AsiV2Cartridge *c, const char *name) {
    const AsiV2TensorEntry *t = asi_v2_find_tensor(c, name);
    if (!t) {
        fprintf(stderr, "Missing tensor: %s\n", name);
        exit(1);
    }
    return t;
}

/* ───────────────────── Parity & Stats Helpers ───────────────────── */

typedef struct {
    double max_abs_diff;
    double cos_sim;
} ParityResult;

static ParityResult check_parity(const float *ref, const float *cand, size_t n) {
    double max_d = 0.0;
    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double a = (double)ref[i];
        double b = (double)cand[i];
        double d = fabs(a - b);
        if (d > max_d) max_d = d;
        dot += a * b;
        n1 += a * a;
        n2 += b * b;
    }
    ParityResult r;
    r.max_abs_diff = max_d;
    double denom = sqrt(n1) * sqrt(n2);
    r.cos_sim = (denom > 0.0) ? (dot / denom) : 1.0;
    return r;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

typedef struct {
    double median;
    double min;
    double max;
} TimingStats;

static TimingStats compute_stats(double *samples, int n) {
    qsort(samples, (size_t)n, sizeof(double), cmp_double);
    TimingStats s;
    s.min = samples[0];
    s.max = samples[n - 1];
    s.median = (n & 1) ? samples[n / 2] : 0.5 * (samples[n / 2 - 1] + samples[n / 2]);
    return s;
}

static void fill_deterministic_vec(float *v, size_t n, uint32_t seed) {
    uint32_t s = seed ? seed : 0x12345678u;
    for (size_t i = 0; i < n; ++i) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        float u = (float)(s & 0xFFFFu) / 32768.0f - 1.0f;
        v[i] = u * 0.5f;
    }
}

/* ───────────────────── AVX2 Math Helpers ───────────────────── */

#if defined(__AVX2__)
static inline __m256 c3_expf_avx2(__m256 x) {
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

static inline float c3_hmax_abs_avx2(__m256 vmax) {
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
    return _mm_cvtss_f32(m128);
}
#endif

static inline float fast_silu_scalar(float x) { return x / (1.0f + expf(-x)); }

static inline void fast_silu_mul_vec(float *gate, const float *up, uint32_t n) {
    uint32_t i = 0;
#if defined(__AVX2__)
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg = _mm256_set1_ps(-0.0f);
    for (; i + 7 < n; i += 8) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 u = _mm256_loadu_ps(up + i);
        __m256 e = c3_expf_avx2(_mm256_xor_ps(g, neg));
        __m256 sig = _mm256_div_ps(g, _mm256_add_ps(one, e));
        _mm256_storeu_ps(gate + i, _mm256_mul_ps(sig, u));
    }
#endif
    for (; i < n; ++i) gate[i] = fast_silu_scalar(gate[i]) * up[i];
}

/* ───────────────────── TEST A: RMSNorm + Quantize ───────────────────── */

static void ref_rmsnorm(float *out, const float *x, const float *w, uint32_t n, float eps) {
    float ss = 0.0f;
#if defined(__AVX2__)
    if ((n & 7u) == 0u) {
        __m256 vss = _mm256_setzero_ps();
        for (uint32_t i = 0; i < n; i += 8) {
            __m256 vx = _mm256_loadu_ps(x + i);
            vss = _mm256_fmadd_ps(vx, vx, vss);
        }
        ss = lila_hsum_f32_avx2(vss);
        float inv = 1.0f / sqrtf(ss / (float)n + eps);
        __m256 vinv = _mm256_set1_ps(inv);
        for (uint32_t i = 0; i < n; i += 8) {
            __m256 vx = _mm256_loadu_ps(x + i);
            __m256 vw = _mm256_loadu_ps(w + i);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
        }
        return;
    }
#endif
    for (uint32_t i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (uint32_t i = 0; i < n; ++i) out[i] = (x[i] * inv) * w[i];
}

/* Clean AVX2 Q8_64 quantizer without per-call CPUID check (control for M3 CPUID bug) */
static void clean_quantize_vec_q8_64(LilaQ8_64Block *dst, const float *vec, int cols) {
    int n_blk = (cols + Q4_REPACK_GROUP_SIZE - 1) / Q4_REPACK_GROUP_SIZE;
    for (int b = 0; b < n_blk; ++b) {
        LilaQ8_64Block *out_b = &dst[b];
        const float *vp = vec + b * 64;
#if defined(__AVX2__)
        __m256 sign_mask = _mm256_set1_ps(-0.0f);
        __m256 vmax = _mm256_setzero_ps();
        for (int sb = 0; sb < 2; ++sb) {
            const float *sp = vp + sb * 32;
            __m256 m0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(sp + 0));
            __m256 m1 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(sp + 8));
            __m256 m2 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(sp + 16));
            __m256 m3 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(sp + 24));
            vmax = _mm256_max_ps(vmax, _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3)));
        }
        float amax = c3_hmax_abs_avx2(vmax);
        float d = amax / 127.0f;
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        out_b->d = d;
        __m256 vid = _mm256_set1_ps(id);
        const __m128i ones8 = _mm_set1_epi8(1);
        const __m128i ones16_128 = _mm_set1_epi16(1);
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
#endif
    }
}

/* Fused RMSNorm + Quantize Q8_K (zero intermediate float buffer) */
static void fused_rmsnorm_q8k(LilaQ8KBlock *dst, const float *x, const float *w, uint32_t n, float eps) {
    uint32_t n_blk = n / QK_K;
    float blk_amax[16];
    __m256 vss = _mm256_setzero_ps();
    __m256 sign_mask = _mm256_set1_ps(-0.0f);

    for (uint32_t b = 0; b < n_blk; ++b) {
        const float *xp = x + b * QK_K;
        const float *wp = w + b * QK_K;
        __m256 vmax = _mm256_setzero_ps();
        for (uint32_t i = 0; i < QK_K; i += 16) {
            __m256 vx0 = _mm256_loadu_ps(xp + i);
            __m256 vx1 = _mm256_loadu_ps(xp + i + 8);
            __m256 vw0 = _mm256_loadu_ps(wp + i);
            __m256 vw1 = _mm256_loadu_ps(wp + i + 8);
            vss = _mm256_fmadd_ps(vx0, vx0, vss);
            vss = _mm256_fmadd_ps(vx1, vx1, vss);
            __m256 y0 = _mm256_andnot_ps(sign_mask, _mm256_mul_ps(vx0, vw0));
            __m256 y1 = _mm256_andnot_ps(sign_mask, _mm256_mul_ps(vx1, vw1));
            vmax = _mm256_max_ps(vmax, _mm256_max_ps(y0, y1));
        }
        blk_amax[b] = c3_hmax_abs_avx2(vmax);
    }

    float ss = lila_hsum_f32_avx2(vss);
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    const __m128i ones8 = _mm_set1_epi8(1);
    const __m128i ones16_128 = _mm_set1_epi16(1);

    for (uint32_t b = 0; b < n_blk; ++b) {
        float amax = blk_amax[b] * inv;
        float d = amax / 127.0f;
        float scale = (amax > 0.0f) ? ((127.0f / amax) * inv) : 0.0f;
        LilaQ8KBlock *out_b = &dst[b];
        out_b->d = d;
        __m256 vscale = _mm256_set1_ps(scale);
        const float *xp = x + b * QK_K;
        const float *wp = w + b * QK_K;
        for (int sb = 0; sb < 8; ++sb) {
            const float *xs = xp + sb * 32;
            const float *ws = wp + sb * 32;
            __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xs + 0),  _mm256_loadu_ps(ws + 0)),  vscale));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xs + 8),  _mm256_loadu_ps(ws + 8)),  vscale));
            __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xs + 16), _mm256_loadu_ps(ws + 16)), vscale));
            __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xs + 24), _mm256_loadu_ps(ws + 24)), vscale));
            __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
            __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
            __m256i q8  = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
            _mm256_store_si256((__m256i *)(out_b->qs + sb * 32), q8);

            __m128i qlo = _mm256_castsi256_si128(q8);
            __m128i qhi = _mm256_extracti128_si256(q8, 1);
            __m128i h0 = _mm_madd_epi16(_mm_maddubs_epi16(ones8, qlo), ones16_128);
            __m128i h1 = _mm_madd_epi16(_mm_maddubs_epi16(ones8, qhi), ones16_128);
            __m128i ht = _mm_hadd_epi32(h0, h1);
            ht = _mm_hadd_epi32(ht, ht);
            out_b->bsums[sb * 2 + 0] = (int16_t)_mm_cvtsi128_si32(ht);
            out_b->bsums[sb * 2 + 1] = (int16_t)_mm_extract_epi32(ht, 1);
        }
    }
}

/* Fused RMSNorm + Quantize Q8_64 (zero intermediate float buffer) */
static void fused_rmsnorm_q8_64(LilaQ8_64Block *dst, const float *x, const float *w, uint32_t n, float eps) {
    uint32_t n_blk = n / Q4_REPACK_GROUP_SIZE;
    float blk_amax[64];
    __m256 vss = _mm256_setzero_ps();
    __m256 sign_mask = _mm256_set1_ps(-0.0f);

    for (uint32_t b = 0; b < n_blk; ++b) {
        const float *xp = x + b * 64;
        const float *wp = w + b * 64;
        __m256 vmax = _mm256_setzero_ps();
        for (uint32_t i = 0; i < 64; i += 16) {
            __m256 vx0 = _mm256_loadu_ps(xp + i);
            __m256 vx1 = _mm256_loadu_ps(xp + i + 8);
            __m256 vw0 = _mm256_loadu_ps(wp + i);
            __m256 vw1 = _mm256_loadu_ps(wp + i + 8);
            vss = _mm256_fmadd_ps(vx0, vx0, vss);
            vss = _mm256_fmadd_ps(vx1, vx1, vss);
            __m256 y0 = _mm256_andnot_ps(sign_mask, _mm256_mul_ps(vx0, vw0));
            __m256 y1 = _mm256_andnot_ps(sign_mask, _mm256_mul_ps(vx1, vw1));
            vmax = _mm256_max_ps(vmax, _mm256_max_ps(y0, y1));
        }
        blk_amax[b] = c3_hmax_abs_avx2(vmax);
    }

    float ss = lila_hsum_f32_avx2(vss);
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    const __m128i ones8 = _mm_set1_epi8(1);
    const __m128i ones16_128 = _mm_set1_epi16(1);

    for (uint32_t b = 0; b < n_blk; ++b) {
        float amax = blk_amax[b] * inv;
        float d = amax / 127.0f;
        float scale = (amax > 0.0f) ? ((127.0f / amax) * inv) : 0.0f;
        LilaQ8_64Block *out_b = &dst[b];
        out_b->d = d;
        __m256 vscale = _mm256_set1_ps(scale);
        const float *xp = x + b * 64;
        const float *wp = w + b * 64;
        int32_t sum_q = 0;
        for (int sb = 0; sb < 2; ++sb) {
            const float *xs = xp + sb * 32;
            const float *ws = wp + sb * 32;
            __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xs + 0),  _mm256_loadu_ps(ws + 0)),  vscale));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xs + 8),  _mm256_loadu_ps(ws + 8)),  vscale));
            __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xs + 16), _mm256_loadu_ps(ws + 16)), vscale));
            __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xs + 24), _mm256_loadu_ps(ws + 24)), vscale));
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
    }
}

/* ───────────────────── Row-Major Matvec & Full-Row Prefetch ───────────────────── */

static inline void prefetch_full_row(const uint8_t *rp, size_t rb) {
    for (size_t off = 0; off < rb; off += 64) {
        LILA_PREFETCH(rp + off);
    }
}

static void q6k_matvec_range(float *out, const uint8_t *w, const LilaQ8KBlock *qx,
                             int start, int end, int bpr, int full_pf) {
    size_t rb = (size_t)bpr * Q6_K_BLOCK_SIZE;
    int i = start;
    for (; i + 1 < end; i += 2) {
        const uint8_t *rp = w + (size_t)i * rb;
        if (i + 3 < end) {
            if (full_pf) {
                prefetch_full_row(rp + 2 * rb, rb);
                prefetch_full_row(rp + 3 * rb, rb);
            } else {
                LILA_PREFETCH(rp + 2 * rb);
                LILA_PREFETCH(rp + 3 * rb);
            }
        }
        q6k_dot2_q8k_avx2(rp, rp + rb, qx, bpr, &out[i], &out[i + 1]);
    }
    for (; i < end; ++i) {
        const uint8_t *rp = w + (size_t)i * rb;
        if (i + 2 < end) LILA_PREFETCH(rp + 2 * rb);
        out[i] = q6k_dot_q8k_simd(rp, qx, bpr);
    }
}

static void q4r_matvec_range_pf(float *out, const uint8_t *w, const LilaQ8_64Block *qx,
                                int start, int end, int n_blk, int full_pf) {
    size_t rb = (size_t)n_blk * Q4_REPACK_BLOCK_SIZE;
    int i = start;
    for (; i + 1 < end; i += 2) {
        const uint8_t *rp = w + (size_t)i * rb;
        if (i + 3 < end) {
            if (full_pf) {
                prefetch_full_row(rp + 2 * rb, rb);
                prefetch_full_row(rp + 3 * rb, rb);
            } else {
                LILA_PREFETCH(rp + 2 * rb);
                LILA_PREFETCH(rp + 3 * rb);
            }
        }
        q4_repack_dot2_q8_64_avx2(rp, rp + rb, qx, n_blk, &out[i], &out[i + 1]);
    }
    for (; i < end; ++i) {
        const uint8_t *rp = w + (size_t)i * rb;
        if (i + 2 < end) LILA_PREFETCH(rp + 2 * rb);
        out[i] = q4_repack_dot_q8_64_simd(rp, qx, n_blk);
    }
}

/* ───────────────────── TEST B: FFN Permutations ───────────────────── */

typedef struct {
    const uint8_t *w;
    const void *qx;
    float *out;
    int rows;
    int bpr;
    int chunk_rows;
    int is_q4r;
    int full_pf;
    _Alignas(64) atomic_int next_row;
} SingleMvCtx;

static void single_mv_worker(int tid, int n_threads, void *vctx) {
    (void)tid;
    SingleMvCtx *ctx = (SingleMvCtx *)vctx;
    if (n_threads <= 1) {
        if (ctx->is_q4r) q4r_matvec_range_pf(ctx->out, ctx->w, (const LilaQ8_64Block *)ctx->qx, 0, ctx->rows, ctx->bpr, ctx->full_pf);
        else             q6k_matvec_range(ctx->out, ctx->w, (const LilaQ8KBlock *)ctx->qx, 0, ctx->rows, ctx->bpr, ctx->full_pf);
        return;
    }
    int chunk = ctx->chunk_rows;
    for (;;) {
        int start = atomic_fetch_add_explicit(&ctx->next_row, chunk, memory_order_relaxed);
        if (start >= ctx->rows) break;
        int end = start + chunk;
        if (end > ctx->rows) end = ctx->rows;
        if (ctx->is_q4r) q4r_matvec_range_pf(ctx->out, ctx->w, (const LilaQ8_64Block *)ctx->qx, start, end, ctx->bpr, ctx->full_pf);
        else             q6k_matvec_range(ctx->out, ctx->w, (const LilaQ8KBlock *)ctx->qx, start, end, ctx->bpr, ctx->full_pf);
    }
}

typedef struct {
    const uint8_t *w;
    const float *in;
    float *out;
    int total_rows;
    int cols;
    int chunk_rows;
    _Alignas(64) atomic_int next_row;
} Q4ColMajorCtx;

static void q4_col_major_worker(int tid, int n_threads, void *vctx) {
    (void)tid;
    Q4ColMajorCtx *ctx = (Q4ColMajorCtx *)vctx;
    if (n_threads <= 1) {
        q4_repack_col_major_matvec_range(ctx->out, ctx->w, ctx->in, 0, ctx->total_rows,
                                         ctx->total_rows, ctx->cols, NULL, 0);
        return;
    }
    int chunk = ctx->chunk_rows;
    for (;;) {
        int start = atomic_fetch_add_explicit(&ctx->next_row, chunk, memory_order_relaxed);
        if (start >= ctx->total_rows) break;
        int end = start + chunk;
        if (end > ctx->total_rows) end = ctx->total_rows;
        q4_repack_col_major_matvec_range(ctx->out, ctx->w, ctx->in, start, end,
                                         ctx->total_rows, ctx->cols, NULL, 0);
    }
}

/* Perm 2: Paired gate+up+SiLU*up in L1/registers */
typedef struct {
    const uint8_t *w_gate;
    const uint8_t *w_up;
    const void *qx;
    float *h_out;
    int rows;
    int bpr;
    int chunk_rows;
    int is_q4r;
    int full_pf;
    _Alignas(64) atomic_int next_row;
} Perm2GateUpCtx;

static void perm2_gate_up_worker(int tid, int n_threads, void *vctx) {
    (void)tid;
    Perm2GateUpCtx *ctx = (Perm2GateUpCtx *)vctx;
    _Alignas(32) float up_buf[64];
    int chunk = (n_threads <= 1) ? 64 : ctx->chunk_rows;
    if (chunk > 64) chunk = 64;

    for (int pos = 0;;) {
        int start;
        if (n_threads <= 1) {
            if (pos >= ctx->rows) break;
            start = pos;
            pos += chunk;
        } else {
            start = atomic_fetch_add_explicit(&ctx->next_row, chunk, memory_order_relaxed);
            if (start >= ctx->rows) break;
        }
        int end = start + chunk;
        if (end > ctx->rows) end = ctx->rows;
        int cnt = end - start;
        if (ctx->is_q4r) {
            q4r_matvec_range_pf(ctx->h_out, ctx->w_gate, (const LilaQ8_64Block *)ctx->qx, start, end, ctx->bpr, ctx->full_pf);
            q4r_matvec_range_pf(up_buf - start, ctx->w_up, (const LilaQ8_64Block *)ctx->qx, start, end, ctx->bpr, ctx->full_pf);
        } else {
            q6k_matvec_range(ctx->h_out, ctx->w_gate, (const LilaQ8KBlock *)ctx->qx, start, end, ctx->bpr, ctx->full_pf);
            q6k_matvec_range(up_buf - start, ctx->w_up, (const LilaQ8KBlock *)ctx->qx, start, end, ctx->bpr, ctx->full_pf);
        }
        fast_silu_mul_vec(ctx->h_out + start, up_buf, (uint32_t)cnt);
    }
}

/* Accumulate col-major Q4_REPACK columns [c_start, c_end) into out[0..1023] (must be pre-zeroed) */
static void q4_repack_col_major_accum_tile(float *out, const uint8_t *w, const float *h_tile,
                                           int c_start, int T, int total_rows) {
    int n_row_blk = (total_rows + Q4_REPACK_GROUP_SIZE - 1) / Q4_REPACK_GROUP_SIZE;
    size_t col_bytes = (size_t)n_row_blk * Q4_REPACK_BLOCK_SIZE;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i v8  = _mm256_set1_epi32(8);

    for (int k = 0; k < T; ++k) {
        float xv = h_tile[k];
        if (xv == 0.0f) continue;
        const uint8_t *col_ptr = w + (size_t)(c_start + k) * col_bytes;
        if (k + 1 < T) {
            LILA_PREFETCH(w + (size_t)(c_start + k + 1) * col_bytes);
            LILA_PREFETCH(w + (size_t)(c_start + k + 1) * col_bytes + 256);
        }
        for (int rb = 0; rb < n_row_blk; ++rb) {
            int r0 = rb * 64;
            const uint8_t *bp = col_ptr + (size_t)rb * Q4_REPACK_BLOCK_SIZE;
            uint16_t d_raw;
            memcpy(&d_raw, bp, 2);
            __m256 sv = _mm256_set1_ps(fp16_to_fp32(d_raw) * xv);
            __m256i q = _mm256_loadu_si256((const __m256i *)(bp + 2));
            __m256i qlo = _mm256_and_si256(q, m0f);
            __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f);
            __m128i lo0 = _mm256_castsi256_si128(qlo);
            __m128i lo1 = _mm256_extracti128_si256(qlo, 1);
            __m128i hi0 = _mm256_castsi256_si128(qhi);
            __m128i hi1 = _mm256_extracti128_si256(qhi, 1);
            float *op = out + r0;
            _mm256_store_ps(op +  0, _mm256_fmadd_ps(sv, _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo0), v8)), _mm256_load_ps(op +  0)));
            _mm256_store_ps(op +  8, _mm256_fmadd_ps(sv, _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo0, 8)), v8)), _mm256_load_ps(op +  8)));
            _mm256_store_ps(op + 16, _mm256_fmadd_ps(sv, _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo1), v8)), _mm256_load_ps(op + 16)));
            _mm256_store_ps(op + 24, _mm256_fmadd_ps(sv, _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo1, 8)), v8)), _mm256_load_ps(op + 24)));
            _mm256_store_ps(op + 32, _mm256_fmadd_ps(sv, _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi0), v8)), _mm256_load_ps(op + 32)));
            _mm256_store_ps(op + 40, _mm256_fmadd_ps(sv, _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi0, 8)), v8)), _mm256_load_ps(op + 40)));
            _mm256_store_ps(op + 48, _mm256_fmadd_ps(sv, _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi1), v8)), _mm256_load_ps(op + 48)));
            _mm256_store_ps(op + 56, _mm256_fmadd_ps(sv, _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi1, 8)), v8)), _mm256_load_ps(op + 56)));
        }
    }
}

/* Perm 3: Block-tiled fully fused gate+up+SiLU*up -> down */
typedef struct {
    const uint8_t *w_gate;
    const uint8_t *w_up;
    const uint8_t *w_down;
    const void *qx;
    int hidden_size;
    int inter_size;
    int bpr_in;
    int bpr_down;
    int tile_T;
    int is_q4r;
    float *thread_out[4]; /* 1024 floats (4 KiB) per thread */
    _Alignas(64) atomic_int next_c;
} Perm3FusedCtx;

static void perm3_fused_worker(int tid, int n_threads, void *vctx) {
    Perm3FusedCtx *ctx = (Perm3FusedCtx *)vctx;
    float *out_local = ctx->thread_out[tid];
    memset(out_local, 0, (size_t)ctx->hidden_size * sizeof(float));

    _Alignas(32) float g_tile[256];
    _Alignas(32) float u_tile[256];
    int T = ctx->tile_T;

    for (int pos = 0;;) {
        int c0;
        if (n_threads <= 1) {
            if (pos >= ctx->inter_size) break;
            c0 = pos;
            pos += T;
        } else {
            c0 = atomic_fetch_add_explicit(&ctx->next_c, T, memory_order_relaxed);
            if (c0 >= ctx->inter_size) break;
        }
        int c_end = c0 + T;
        if (c_end > ctx->inter_size) c_end = ctx->inter_size;
        int cnt = c_end - c0;

        if (ctx->is_q4r) {
            q4r_matvec_range_pf(g_tile - c0, ctx->w_gate, (const LilaQ8_64Block *)ctx->qx, c0, c_end, ctx->bpr_in, 1);
            q4r_matvec_range_pf(u_tile - c0, ctx->w_up,   (const LilaQ8_64Block *)ctx->qx, c0, c_end, ctx->bpr_in, 1);
            fast_silu_mul_vec(g_tile, u_tile, (uint32_t)cnt);
            q4_repack_col_major_accum_tile(out_local, ctx->w_down, g_tile, c0, cnt, ctx->hidden_size);
        } else {
            /* Q6_K: T = 256 (1 Q6_K block per tile) */
            q6k_matvec_range(g_tile - c0, ctx->w_gate, (const LilaQ8KBlock *)ctx->qx, c0, c_end, ctx->bpr_in, 1);
            q6k_matvec_range(u_tile - c0, ctx->w_up,   (const LilaQ8KBlock *)ctx->qx, c0, c_end, ctx->bpr_in, 1);
            fast_silu_mul_vec(g_tile, u_tile, (uint32_t)cnt);
            LilaQ8KBlock qh_tile;
            quantize_vec_q8k(&qh_tile, g_tile, cnt);
            int b_idx = c0 / QK_K;
            size_t down_rb = (size_t)ctx->bpr_down * Q6_K_BLOCK_SIZE;
            size_t blk_off = (size_t)b_idx * Q6_K_BLOCK_SIZE;
            for (int r = 0; r < ctx->hidden_size; r += 2) {
                const uint8_t *r0 = ctx->w_down + (size_t)r * down_rb + blk_off;
                const uint8_t *r1 = r0 + down_rb;
                float d0 = 0.0f, d1 = 0.0f;
                q6k_dot2_q8k_avx2(r0, r1, &qh_tile, 1, &d0, &d1);
                out_local[r]     += d0;
                out_local[r + 1] += d1;
            }
        }
    }
}

/* ───────────────────── TEST C: DeltaNet Multi-Proj & 256 KiB Wafer-Stream ───────────────────── */

typedef struct {
    const uint8_t *w[4];
    float *out[4];
    int rows[4];
    int n_mats;
    const void *qx;
    int bpr;
    int is_q4r;
    _Alignas(64) atomic_int next_row[4];
} DnFusedSeqCtx;

static void dn_fused_seq_worker(int tid, int n_threads, void *vctx) {
    (void)tid;
    DnFusedSeqCtx *ctx = (DnFusedSeqCtx *)vctx;
    if (n_threads <= 1) {
        for (int m = 0; m < ctx->n_mats; ++m) {
            if (ctx->is_q4r) q4r_matvec_range_pf(ctx->out[m], ctx->w[m], (const LilaQ8_64Block *)ctx->qx, 0, ctx->rows[m], ctx->bpr, 1);
            else             q6k_matvec_range(ctx->out[m], ctx->w[m], (const LilaQ8KBlock *)ctx->qx, 0, ctx->rows[m], ctx->bpr, 1);
        }
        return;
    }
    for (int m = 0; m < ctx->n_mats; ++m) {
        int total = ctx->rows[m];
        int chunk = (total >= 256) ? 64 : 16;
        for (;;) {
            int start = atomic_fetch_add_explicit(&ctx->next_row[m], chunk, memory_order_relaxed);
            if (start >= total) break;
            int end = start + chunk;
            if (end > total) end = total;
            if (ctx->is_q4r) q4r_matvec_range_pf(ctx->out[m], ctx->w[m], (const LilaQ8_64Block *)ctx->qx, start, end, ctx->bpr, 1);
            else             q6k_matvec_range(ctx->out[m], ctx->w[m], (const LilaQ8KBlock *)ctx->qx, start, end, ctx->bpr, 1);
        }
    }
}

typedef struct {
    uint16_t mat_idx;
    uint16_t start;
    uint16_t end;
} WaferTile;

typedef struct {
    const uint8_t *w[4];
    float *out[4];
    const void *qx;
    int bpr;
    int is_q4r;
    const WaferTile *tiles;
    int n_tiles;
    _Alignas(64) atomic_int next_tile;
} DnWaferCtx;

static void dn_wafer_worker(int tid, int n_threads, void *vctx) {
    (void)tid;
    DnWaferCtx *ctx = (DnWaferCtx *)vctx;
    for (int t_idx = 0;;) {
        int idx;
        if (n_threads <= 1) {
            if (t_idx >= ctx->n_tiles) break;
            idx = t_idx++;
        } else {
            idx = atomic_fetch_add_explicit(&ctx->next_tile, 1, memory_order_relaxed);
            if (idx >= ctx->n_tiles) break;
        }
        WaferTile t = ctx->tiles[idx];
        int m = t.mat_idx;
        if (ctx->is_q4r) q4r_matvec_range_pf(ctx->out[m], ctx->w[m], (const LilaQ8_64Block *)ctx->qx, t.start, t.end, ctx->bpr, 1);
        else             q6k_matvec_range(ctx->out[m], ctx->w[m], (const LilaQ8KBlock *)ctx->qx, t.start, t.end, ctx->bpr, 1);
    }
}

/* ───────────────────── Model Container & Benchmark Runner ───────────────────── */

typedef struct {
    int is_full;
    const AsiV2TensorEntry *attn_norm, *post_attn_norm;
    const AsiV2TensorEntry *ffn_gate, *ffn_up, *ffn_down;
    const AsiV2TensorEntry *attn_qkv, *attn_gate, *ssm_alpha, *ssm_beta;
} LayerRefs;

typedef struct {
    AsiV2Cartridge cart;
    LayerRefs layers[24];
    uint32_t n_layers;
    uint32_t hidden_size;
    uint32_t inter_size;
    float rms_eps;
    int is_q4r;
    AsiThreadPool *pool;
} ModelWrap;

static void load_model(ModelWrap *mw, const char *path, int n_threads) {
    memset(mw, 0, sizeof(*mw));
    char err[256] = {0};
    if (asi_v2_open(path, &mw->cart, err, sizeof(err)) != 0) {
        fprintf(stderr, "asi_v2_open(%s) failed: %s\n", path, err);
        exit(1);
    }
    const AsiV2ModelConfig *c = &mw->cart.config;
    mw->n_layers = c->n_layers;
    mw->hidden_size = c->hidden_size;
    mw->inter_size = c->intermediate_size;
    mw->rms_eps = c->rms_norm_eps;
    mw->pool = asi_pool_create(n_threads);

    char nm[64];
    for (uint32_t i = 0; i < c->n_layers; ++i) {
        LayerRefs *lr = &mw->layers[i];
        lr->is_full = ((i + 1) % c->full_attention_interval == 0);
        snprintf(nm, sizeof(nm), "blk.%u.attn_norm.weight", i); lr->attn_norm = must_t(&mw->cart, nm);
        snprintf(nm, sizeof(nm), "blk.%u.post_attention_norm.weight", i); lr->post_attn_norm = must_t(&mw->cart, nm);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate.weight", i); lr->ffn_gate = must_t(&mw->cart, nm);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_up.weight", i); lr->ffn_up = must_t(&mw->cart, nm);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_down.weight", i); lr->ffn_down = must_t(&mw->cart, nm);
        if (!lr->is_full) {
            snprintf(nm, sizeof(nm), "blk.%u.attn_qkv.weight", i); lr->attn_qkv = must_t(&mw->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.attn_gate.weight", i); lr->attn_gate = must_t(&mw->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_alpha.weight", i); lr->ssm_alpha = must_t(&mw->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_beta.weight", i); lr->ssm_beta = must_t(&mw->cart, nm);
        }
    }
    mw->is_q4r = (mw->layers[0].ffn_gate->quant_type == ASI_QUANT_Q4_REPACK);
}

static void free_model(ModelWrap *mw) {
    asi_pool_destroy(mw->pool);
    asi_v2_close(&mw->cart);
}

static void dequant_q8k_vec(float *out, const LilaQ8KBlock *q, int n) {
    int nb = n / QK_K;
    for (int b = 0; b < nb; ++b) {
        for (int i = 0; i < QK_K; ++i) {
            out[b * QK_K + i] = q[b].d * (float)q[b].qs[i];
        }
    }
}

static void dequant_q8_64_vec(float *out, const LilaQ8_64Block *q, int n) {
    int nb = n / 64;
    for (int b = 0; b < nb; ++b) {
        for (int i = 0; i < 64; ++i) {
            out[b * 64 + i] = q[b].d * (float)q[b].qs[i];
        }
    }
}

static void run_suite(const char *label, const char *model_path, int n_threads, int warmup, int iters) {
    ModelWrap mw;
    load_model(&mw, model_path, n_threads);
    const uint32_t H = mw.hidden_size;
    const uint32_t I = mw.inter_size;
    const int is_q4r = mw.is_q4r;

    printf("\n================================================================================\n");
    printf("MODEL: %s (%s) | layers=%u H=%u I=%u threads=%d warmup=%d iters=%d\n",
           label, is_q4r ? "Q4_REPACK" : "Q6_K", mw.n_layers, H, I, n_threads, warmup, iters);
    printf("================================================================================\n");

    float *x_in = (float *)aligned_alloc(64, H * sizeof(float));
    float *norm_buf = (float *)aligned_alloc(64, H * sizeof(float));
    float *dq_ref = (float *)aligned_alloc(64, H * sizeof(float));
    float *dq_cand = (float *)aligned_alloc(64, H * sizeof(float));
    fill_deterministic_vec(x_in, H, 42);

    LilaQ8KBlock *qx_k_ref = lila_q8k_alloc(16);
    LilaQ8KBlock *qx_k_cand = lila_q8k_alloc(16);
    LilaQ8_64Block *qx_64_ref = lila_q8_64_alloc(64);
    LilaQ8_64Block *qx_64_cand = lila_q8_64_alloc(64);

    double *samples = (double *)malloc((size_t)iters * sizeof(double));

    /* ── TEST A: RMSNorm + Quantize (48 calls/tok) ── */
    printf("\n--- TEST A: RMSNorm + Quantize (48 calls/token) ---\n");
    {
        const float *w0 = (const float *)tensor_data(&mw.cart, mw.layers[0].attn_norm);
        if (!is_q4r) {
            ref_rmsnorm(norm_buf, x_in, w0, H, mw.rms_eps);
            quantize_vec_q8k(qx_k_ref, norm_buf, (int)H);
            fused_rmsnorm_q8k(qx_k_cand, x_in, w0, H, mw.rms_eps);
            dequant_q8k_vec(dq_ref, qx_k_ref, (int)H);
            dequant_q8k_vec(dq_cand, qx_k_cand, (int)H);
        } else {
            ref_rmsnorm(norm_buf, x_in, w0, H, mw.rms_eps);
            quantize_vec_q8_64(qx_64_ref, norm_buf, (int)H);
            fused_rmsnorm_q8_64(qx_64_cand, x_in, w0, H, mw.rms_eps);
            dequant_q8_64_vec(dq_ref, qx_64_ref, (int)H);
            dequant_q8_64_vec(dq_cand, qx_64_cand, (int)H);
        }
        ParityResult pr = check_parity(dq_ref, dq_cand, H);
        printf("Parity (Fused vs Unfused): max_abs_diff=%.6f cos=%.7f %s\n",
               pr.max_abs_diff, pr.cos_sim, (pr.cos_sim >= 0.99999) ? "[PASS]" : "[FAIL]");

        for (int w = 0; w < warmup + iters; ++w) {
            double t0 = now_ns_d();
            for (uint32_t l = 0; l < mw.n_layers; ++l) {
                const float *w1 = (const float *)tensor_data(&mw.cart, mw.layers[l].attn_norm);
                const float *w2 = (const float *)tensor_data(&mw.cart, mw.layers[l].post_attn_norm);
                ref_rmsnorm(norm_buf, x_in, w1, H, mw.rms_eps);
                if (is_q4r) quantize_vec_q8_64(qx_64_ref, norm_buf, (int)H);
                else        quantize_vec_q8k(qx_k_ref, norm_buf, (int)H);
                ref_rmsnorm(norm_buf, x_in, w2, H, mw.rms_eps);
                if (is_q4r) quantize_vec_q8_64(qx_64_ref, norm_buf, (int)H);
                else        quantize_vec_q8k(qx_k_ref, norm_buf, (int)H);
            }
            double dt = (now_ns_d() - t0) / 1e6;
            if (w >= warmup) samples[w - warmup] = dt;
        }
        TimingStats s_unfused = compute_stats(samples, iters);
        printf("Unfused (prod):       median=%.4f ms  (min=%.4f, max=%.4f)\n",
               s_unfused.median, s_unfused.min, s_unfused.max);

        if (is_q4r) {
            for (int w = 0; w < warmup + iters; ++w) {
                double t0 = now_ns_d();
                for (uint32_t l = 0; l < mw.n_layers; ++l) {
                    const float *w1 = (const float *)tensor_data(&mw.cart, mw.layers[l].attn_norm);
                    const float *w2 = (const float *)tensor_data(&mw.cart, mw.layers[l].post_attn_norm);
                    ref_rmsnorm(norm_buf, x_in, w1, H, mw.rms_eps);
                    clean_quantize_vec_q8_64(qx_64_ref, norm_buf, (int)H);
                    ref_rmsnorm(norm_buf, x_in, w2, H, mw.rms_eps);
                    clean_quantize_vec_q8_64(qx_64_ref, norm_buf, (int)H);
                }
                double dt = (now_ns_d() - t0) / 1e6;
                if (w >= warmup) samples[w - warmup] = dt;
            }
            TimingStats s_clean = compute_stats(samples, iters);
            printf("Unfused (no-CPUID):   median=%.4f ms  (min=%.4f, max=%.4f)\n",
                   s_clean.median, s_clean.min, s_clean.max);
        }

        for (int w = 0; w < warmup + iters; ++w) {
            double t0 = now_ns_d();
            for (uint32_t l = 0; l < mw.n_layers; ++l) {
                const float *w1 = (const float *)tensor_data(&mw.cart, mw.layers[l].attn_norm);
                const float *w2 = (const float *)tensor_data(&mw.cart, mw.layers[l].post_attn_norm);
                if (is_q4r) {
                    fused_rmsnorm_q8_64(qx_64_cand, x_in, w1, H, mw.rms_eps);
                    fused_rmsnorm_q8_64(qx_64_cand, x_in, w2, H, mw.rms_eps);
                } else {
                    fused_rmsnorm_q8k(qx_k_cand, x_in, w1, H, mw.rms_eps);
                    fused_rmsnorm_q8k(qx_k_cand, x_in, w2, H, mw.rms_eps);
                }
            }
            double dt = (now_ns_d() - t0) / 1e6;
            if (w >= warmup) samples[w - warmup] = dt;
        }
        TimingStats s_fused = compute_stats(samples, iters);
        printf("Fused (single-pass):  median=%.4f ms  (min=%.4f, max=%.4f) | saved vs prod=%.4f ms\n",
               s_fused.median, s_fused.min, s_fused.max, s_unfused.median - s_fused.median);
    }

    /* ── TEST B: FFN Execution Permutations (24 layers) ── */
    printf("\n--- TEST B: FFN Execution Permutations (24 layers, H=%u, I=%u) ---\n", H, I);
    {
        float *gate_buf = (float *)aligned_alloc(64, I * sizeof(float));
        float *up_buf   = (float *)aligned_alloc(64, I * sizeof(float));
        float *out_ref  = (float *)aligned_alloc(64, H * sizeof(float));
        float *out_cand = (float *)aligned_alloc(64, H * sizeof(float));
        float *t_out[4] = {
            (float *)aligned_alloc(64, H * sizeof(float)),
            (float *)aligned_alloc(64, H * sizeof(float)),
            (float *)aligned_alloc(64, H * sizeof(float)),
            (float *)aligned_alloc(64, H * sizeof(float))
        };
        LilaQ8KBlock *qh_k = lila_q8k_alloc(64);
        int bpr_in   = is_q4r ? (int)(H / 64) : (int)(H / QK_K);
        int bpr_down = is_q4r ? (int)(I / 64) : (int)(I / QK_K);

        if (is_q4r) clean_quantize_vec_q8_64(qx_64_ref, x_in, (int)H);
        else        quantize_vec_q8k(qx_k_ref, x_in, (int)H);
        const void *qx_ptr = is_q4r ? (const void *)qx_64_ref : (const void *)qx_k_ref;

        /* Helper lambda-like macros via blocks */
        #define RUN_PERM1(full_pf_flag, down_chunk, dst_out) do { \
            asi_pool_begin(mw.pool); \
            for (uint32_t l = 0; l < mw.n_layers; ++l) { \
                const LayerRefs *lr = &mw.layers[l]; \
                SingleMvCtx c_g = { tensor_data(&mw.cart, lr->ffn_gate), qx_ptr, gate_buf, (int)I, bpr_in, 64, is_q4r, (full_pf_flag), ATOMIC_VAR_INIT(0) }; \
                SingleMvCtx c_u = { tensor_data(&mw.cart, lr->ffn_up),   qx_ptr, up_buf,   (int)I, bpr_in, 64, is_q4r, (full_pf_flag), ATOMIC_VAR_INIT(0) }; \
                asi_pool_run(mw.pool, single_mv_worker, &c_g); \
                asi_pool_run(mw.pool, single_mv_worker, &c_u); \
                fast_silu_mul_vec(gate_buf, up_buf, I); \
                if (is_q4r) { \
                    Q4ColMajorCtx c_d = { tensor_data(&mw.cart, lr->ffn_down), gate_buf, (dst_out), (int)H, (int)I, (down_chunk), ATOMIC_VAR_INIT(0) }; \
                    asi_pool_run(mw.pool, q4_col_major_worker, &c_d); \
                } else { \
                    quantize_vec_q8k(qh_k, gate_buf, (int)I); \
                    SingleMvCtx c_d = { tensor_data(&mw.cart, lr->ffn_down), qh_k, (dst_out), (int)H, bpr_down, 32, 0, (full_pf_flag), ATOMIC_VAR_INIT(0) }; \
                    asi_pool_run(mw.pool, single_mv_worker, &c_d); \
                } \
            } \
            asi_pool_end(mw.pool); \
        } while (0)

        #define RUN_PERM2(full_pf_flag, down_chunk, dst_out) do { \
            asi_pool_begin(mw.pool); \
            for (uint32_t l = 0; l < mw.n_layers; ++l) { \
                const LayerRefs *lr = &mw.layers[l]; \
                Perm2GateUpCtx c_gu = { tensor_data(&mw.cart, lr->ffn_gate), tensor_data(&mw.cart, lr->ffn_up), qx_ptr, gate_buf, (int)I, bpr_in, 32, is_q4r, (full_pf_flag), ATOMIC_VAR_INIT(0) }; \
                asi_pool_run(mw.pool, perm2_gate_up_worker, &c_gu); \
                if (is_q4r) { \
                    Q4ColMajorCtx c_d = { tensor_data(&mw.cart, lr->ffn_down), gate_buf, (dst_out), (int)H, (int)I, (down_chunk), ATOMIC_VAR_INIT(0) }; \
                    asi_pool_run(mw.pool, q4_col_major_worker, &c_d); \
                } else { \
                    quantize_vec_q8k(qh_k, gate_buf, (int)I); \
                    SingleMvCtx c_d = { tensor_data(&mw.cart, lr->ffn_down), qh_k, (dst_out), (int)H, bpr_down, 32, 0, (full_pf_flag), ATOMIC_VAR_INIT(0) }; \
                    asi_pool_run(mw.pool, single_mv_worker, &c_d); \
                } \
            } \
            asi_pool_end(mw.pool); \
        } while (0)

        #define RUN_PERM3(T_size, dst_out) do { \
            asi_pool_begin(mw.pool); \
            for (uint32_t l = 0; l < mw.n_layers; ++l) { \
                const LayerRefs *lr = &mw.layers[l]; \
                Perm3FusedCtx c_p3 = { \
                    tensor_data(&mw.cart, lr->ffn_gate), tensor_data(&mw.cart, lr->ffn_up), \
                    tensor_data(&mw.cart, lr->ffn_down), qx_ptr, (int)H, (int)I, bpr_in, bpr_down, \
                    (T_size), is_q4r, { t_out[0], t_out[1], t_out[2], t_out[3] }, ATOMIC_VAR_INIT(0) \
                }; \
                asi_pool_run(mw.pool, perm3_fused_worker, &c_p3); \
                for (uint32_t i = 0; i < H; ++i) (dst_out)[i] = t_out[0][i]; \
                for (int th = 1; th < n_threads; ++th) \
                    for (uint32_t i = 0; i < H; ++i) (dst_out)[i] += t_out[th][i]; \
            } \
            asi_pool_end(mw.pool); \
        } while (0)

        /* Compute reference output (Perm 1 on layer 23) */
        RUN_PERM1(1, 512, out_ref);

        /* Benchmark Perm 1 (prod pf=0, down_chunk=128) */
        for (int w = 0; w < warmup + iters; ++w) {
            double t0 = now_ns_d();
            RUN_PERM1(0, 128, out_cand);
            double dt = (now_ns_d() - t0) / 1e6;
            if (w >= warmup) samples[w - warmup] = dt;
        }
        TimingStats s_p1_prod = compute_stats(samples, iters);
        printf("Perm 1 (Unfused, prod pf=0/c=128): median=%.3f ms (min=%.3f, max=%.3f)\n",
               s_p1_prod.median, s_p1_prod.min, s_p1_prod.max);

        /* Benchmark Perm 1 Fixed (full_pf=1, down_chunk=512) */
        for (int w = 0; w < warmup + iters; ++w) {
            double t0 = now_ns_d();
            RUN_PERM1(1, 512, out_cand);
            double dt = (now_ns_d() - t0) / 1e6;
            if (w >= warmup) samples[w - warmup] = dt;
        }
        TimingStats s_p1_fix = compute_stats(samples, iters);
        printf("Perm 1 (Unfused, full_pf=1/c=512): median=%.3f ms (min=%.3f, max=%.3f)\n",
               s_p1_fix.median, s_p1_fix.min, s_p1_fix.max);

        /* Benchmark Perm 2 (Paired gate+up+SiLU*up, full_pf=1, down_chunk=512) */
        for (int w = 0; w < warmup + iters; ++w) {
            double t0 = now_ns_d();
            RUN_PERM2(1, 512, out_cand);
            double dt = (now_ns_d() - t0) / 1e6;
            if (w >= warmup) samples[w - warmup] = dt;
        }
        ParityResult pr2 = check_parity(out_ref, out_cand, H);
        TimingStats s_p2 = compute_stats(samples, iters);
        printf("Perm 2 (Paired G+U+SiLU, pf=1/512): median=%.3f ms (min=%.3f, max=%.3f) | saved=%.3f ms | cos=%.7f max_d=%.6f\n",
               s_p2.median, s_p2.min, s_p2.max, s_p1_fix.median - s_p2.median, pr2.cos_sim, pr2.max_abs_diff);

        /* Benchmark Perm 3 (Block-tiled fully fused) */
        int tiles_q4r[4] = { 32, 64, 128, 256 };
        int n_tile_cfg = is_q4r ? 4 : 1;
        for (int ti = 0; ti < n_tile_cfg; ++ti) {
            int T = is_q4r ? tiles_q4r[ti] : 256;
            for (int w = 0; w < warmup + iters; ++w) {
                double t0 = now_ns_d();
                RUN_PERM3(T, out_cand);
                double dt = (now_ns_d() - t0) / 1e6;
                if (w >= warmup) samples[w - warmup] = dt;
            }
            ParityResult pr3 = check_parity(out_ref, out_cand, H);
            TimingStats s_p3 = compute_stats(samples, iters);
            printf("Perm 3 (Fully Fused T=%3d):        median=%.3f ms (min=%.3f, max=%.3f) | saved=%.3f ms | cos=%.7f max_d=%.6f\n",
                   T, s_p3.median, s_p3.min, s_p3.max, s_p1_fix.median - s_p3.median, pr3.cos_sim, pr3.max_abs_diff);
        }

        free(qh_k);
        for (int th = 0; th < 4; ++th) free(t_out[th]);
        free(gate_buf); free(up_buf); free(out_ref); free(out_cand);
    }

    /* ── TEST C: DeltaNet Multi-Proj & 256 KiB Wafer-Stream (18 layers) ── */
    printf("\n--- TEST C: DeltaNet Multi-Proj Dispatch & 256 KiB Wafer-Stream (18 layers) ---\n");
    {
        float *o_qkv  = (float *)aligned_alloc(64, 6144 * sizeof(float));
        float *o_gate = (float *)aligned_alloc(64, 2048 * sizeof(float));
        float *o_a    = (float *)aligned_alloc(64, 16 * sizeof(float));
        float *o_b    = (float *)aligned_alloc(64, 16 * sizeof(float));
        float *ref_all  = (float *)aligned_alloc(64, 8224 * sizeof(float));
        float *cand_all = (float *)aligned_alloc(64, 8224 * sizeof(float));

        int bpr_in = is_q4r ? (int)(H / 64) : (int)(H / QK_K);
        if (is_q4r) clean_quantize_vec_q8_64(qx_64_ref, x_in, (int)H);
        else        quantize_vec_q8k(qx_k_ref, x_in, (int)H);
        const void *qx_ptr = is_q4r ? (const void *)qx_64_ref : (const void *)qx_k_ref;

        /* Build 256 KiB-aligned Wafer-Stream tile schedule */
        /* Q6_K: 840 B/row -> 312 rows = 262,080 B (~256 KiB). Q4_REPACK: 544 B/row -> 480 rows = 261,120 B (~255 KiB). */
        int tile_rows = is_q4r ? 480 : 312;
        WaferTile wafer_tiles[128];
        int n_wt = 0;
        {
            /* Interleave qkv (6144 rows) and gate (2048 rows) in 256 KiB tiles, then alpha/beta */
            int q_pos = 0, g_pos = 0;
            while (q_pos < 6144 || g_pos < 2048) {
                for (int k = 0; k < 3 && q_pos < 6144; ++k) {
                    int q_end = q_pos + tile_rows;
                    if (q_end > 6144) q_end = 6144;
                    wafer_tiles[n_wt++] = (WaferTile){ 0, (uint16_t)q_pos, (uint16_t)q_end };
                    q_pos = q_end;
                }
                if (g_pos < 2048) {
                    int g_end = g_pos + tile_rows;
                    if (g_end > 2048) g_end = 2048;
                    wafer_tiles[n_wt++] = (WaferTile){ 1, (uint16_t)g_pos, (uint16_t)g_end };
                    g_pos = g_end;
                }
            }
            wafer_tiles[n_wt++] = (WaferTile){ 2, 0, 16 };
            wafer_tiles[n_wt++] = (WaferTile){ 3, 0, 16 };
        }

        /* 1. Unfused (4 separate dispatches per layer) */
        for (int w = 0; w < warmup + iters; ++w) {
            double t0 = now_ns_d();
            asi_pool_begin(mw.pool);
            for (uint32_t l = 0; l < mw.n_layers; ++l) {
                const LayerRefs *lr = &mw.layers[l];
                if (lr->is_full) continue;
                SingleMvCtx c0 = { tensor_data(&mw.cart, lr->attn_qkv),  qx_ptr, o_qkv,  6144, bpr_in, 64, is_q4r, 1, ATOMIC_VAR_INIT(0) };
                SingleMvCtx c1 = { tensor_data(&mw.cart, lr->attn_gate), qx_ptr, o_gate, 2048, bpr_in, 64, is_q4r, 1, ATOMIC_VAR_INIT(0) };
                SingleMvCtx c2 = { tensor_data(&mw.cart, lr->ssm_alpha), qx_ptr, o_a,      16, bpr_in, 16, is_q4r, 1, ATOMIC_VAR_INIT(0) };
                SingleMvCtx c3 = { tensor_data(&mw.cart, lr->ssm_beta),  qx_ptr, o_b,      16, bpr_in, 16, is_q4r, 1, ATOMIC_VAR_INIT(0) };
                asi_pool_run(mw.pool, single_mv_worker, &c0);
                asi_pool_run(mw.pool, single_mv_worker, &c1);
                asi_pool_run(mw.pool, single_mv_worker, &c2);
                asi_pool_run(mw.pool, single_mv_worker, &c3);
            }
            asi_pool_end(mw.pool);
            double dt = (now_ns_d() - t0) / 1e6;
            if (w >= warmup) samples[w - warmup] = dt;
        }
        memcpy(ref_all + 0,    o_qkv,  6144 * sizeof(float));
        memcpy(ref_all + 6144, o_gate, 2048 * sizeof(float));
        memcpy(ref_all + 8192, o_a,    16 * sizeof(float));
        memcpy(ref_all + 8208, o_b,    16 * sizeof(float));
        TimingStats s_dn_unfused = compute_stats(samples, iters);
        printf("Unfused (4 dispatches/L):       median=%.3f ms (min=%.3f, max=%.3f)\n",
               s_dn_unfused.median, s_dn_unfused.min, s_dn_unfused.max);

        /* 2. Fused Sequential (1 dispatch per layer) */
        for (int w = 0; w < warmup + iters; ++w) {
            double t0 = now_ns_d();
            asi_pool_begin(mw.pool);
            for (uint32_t l = 0; l < mw.n_layers; ++l) {
                const LayerRefs *lr = &mw.layers[l];
                if (lr->is_full) continue;
                DnFusedSeqCtx ctx = {
                    { tensor_data(&mw.cart, lr->attn_qkv), tensor_data(&mw.cart, lr->attn_gate),
                      tensor_data(&mw.cart, lr->ssm_alpha), tensor_data(&mw.cart, lr->ssm_beta) },
                    { o_qkv, o_gate, o_a, o_b },
                    { 6144, 2048, 16, 16 }, 4, qx_ptr, bpr_in, is_q4r,
                    { ATOMIC_VAR_INIT(0), ATOMIC_VAR_INIT(0), ATOMIC_VAR_INIT(0), ATOMIC_VAR_INIT(0) }
                };
                asi_pool_run(mw.pool, dn_fused_seq_worker, &ctx);
            }
            asi_pool_end(mw.pool);
            double dt = (now_ns_d() - t0) / 1e6;
            if (w >= warmup) samples[w - warmup] = dt;
        }
        memcpy(cand_all + 0,    o_qkv,  6144 * sizeof(float));
        memcpy(cand_all + 6144, o_gate, 2048 * sizeof(float));
        memcpy(cand_all + 8192, o_a,    16 * sizeof(float));
        memcpy(cand_all + 8208, o_b,    16 * sizeof(float));
        ParityResult pr_seq = check_parity(ref_all, cand_all, 8224);
        TimingStats s_dn_seq = compute_stats(samples, iters);
        printf("Fused-Seq (1 dispatch/L):       median=%.3f ms (min=%.3f, max=%.3f) | saved=%.3f ms | cos=%.7f max_d=%.6f\n",
               s_dn_seq.median, s_dn_seq.min, s_dn_seq.max, s_dn_unfused.median - s_dn_seq.median, pr_seq.cos_sim, pr_seq.max_abs_diff);

        /* 3. Fused 256 KiB Wafer-Stream (1 dispatch per layer, interleaved 256 KiB tiles) */
        for (int w = 0; w < warmup + iters; ++w) {
            double t0 = now_ns_d();
            asi_pool_begin(mw.pool);
            for (uint32_t l = 0; l < mw.n_layers; ++l) {
                const LayerRefs *lr = &mw.layers[l];
                if (lr->is_full) continue;
                DnWaferCtx ctx = {
                    { tensor_data(&mw.cart, lr->attn_qkv), tensor_data(&mw.cart, lr->attn_gate),
                      tensor_data(&mw.cart, lr->ssm_alpha), tensor_data(&mw.cart, lr->ssm_beta) },
                    { o_qkv, o_gate, o_a, o_b },
                    qx_ptr, bpr_in, is_q4r, wafer_tiles, n_wt, ATOMIC_VAR_INIT(0)
                };
                asi_pool_run(mw.pool, dn_wafer_worker, &ctx);
            }
            asi_pool_end(mw.pool);
            double dt = (now_ns_d() - t0) / 1e6;
            if (w >= warmup) samples[w - warmup] = dt;
        }
        memcpy(cand_all + 0,    o_qkv,  6144 * sizeof(float));
        memcpy(cand_all + 6144, o_gate, 2048 * sizeof(float));
        memcpy(cand_all + 8192, o_a,    16 * sizeof(float));
        memcpy(cand_all + 8208, o_b,    16 * sizeof(float));
        ParityResult pr_waf = check_parity(ref_all, cand_all, 8224);
        TimingStats s_dn_waf = compute_stats(samples, iters);
        printf("Fused-Wafer256K (%d tiles, %dR): median=%.3f ms (min=%.3f, max=%.3f) | saved vs unfused=%.3f ms | cos=%.7f max_d=%.6f\n",
               n_wt, tile_rows, s_dn_waf.median, s_dn_waf.min, s_dn_waf.max, s_dn_unfused.median - s_dn_waf.median, pr_waf.cos_sim, pr_waf.max_abs_diff);

        free(o_qkv); free(o_gate); free(o_a); free(o_b); free(ref_all); free(cand_all);
    }

    free(samples);
    free(qx_k_ref);
    free(qx_k_cand);
    lila_q8_64_free(qx_64_ref);
    lila_q8_64_free(qx_64_cand);
    free(x_in); free(norm_buf); free(dq_ref); free(dq_cand);
    free_model(&mw);
}

int main(int argc, char **argv) {
    int n_threads = 2;
    int warmup = 5;
    int iters = 11;
    if (argc > 1) n_threads = atoi(argv[1]);
    if (argc > 2) iters = atoi(argv[2]);

    run_suite("lila_qwen35_08b_trained.asi",
              "/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi",
              n_threads, warmup, iters);
    run_suite("lila_qwen35_08b_v26_r4.asi",
              "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi",
              n_threads, warmup, iters);
    return 0;
}
