/*
 * exp_c2_joint_ffn_sketch.c — Exp C2: Joint `gate x up` Combination Predictor ("Sieve-Everywhere" for FFN)
 *
 * Evaluates 1-bit (128 B/row + 2B scale) and 2-bit (256 B/row + 2B scale) sketches
 * (both Plain and Hadamard-rotated FWHT) for predicting top-p channels of |SiLU(gate) * up|
 * across all 24 layers of Qwen3.5-0.8B on BOTH:
 *   - lila_qwen35_08b_v26_r4.asi (Q4_REPACK, col-major ffn_down)
 *   - lila_qwen35_08b_trained.asi (Q6_K, row-major ffn_down)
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
#include "lila_lm_head_candidate.h"
#include "lila_asi.h"
#include "asi_tokenizer.h"

#include <float.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#define C2_LAYERS 24
#define C2_H 1024
#define C2_I 3584
#define C2_N_POS 24
#define C2_WARMUP_POS 8

/* ───────────────────── Helpers & Math ───────────────────── */

static inline double now_ns_d(void) { return (double)asi_monotonic_ns(); }

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

#if defined(__AVX2__)
static inline __m256 c2_expf_avx2(__m256 x) {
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
#endif

static inline float fast_silu(float x) { return x / (1.0f + expf(-x)); }
static inline float fast_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float fast_softplus(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

static inline void fast_silu_mul_vec(float *gate, const float *up, uint32_t n) {
    uint32_t i = 0;
#if defined(__AVX2__)
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg = _mm256_set1_ps(-0.0f);
    for (; i + 7 < n; i += 8) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 u = _mm256_loadu_ps(up + i);
        __m256 e = c2_expf_avx2(_mm256_xor_ps(g, neg));
        __m256 sig = _mm256_div_ps(g, _mm256_add_ps(one, e));
        _mm256_storeu_ps(gate + i, _mm256_mul_ps(sig, u));
    }
#endif
    for (; i < n; ++i) gate[i] = fast_silu(gate[i]) * up[i];
}

static inline float asi_softmax_f32_inplace(float *scores, uint32_t len, float max_score) {
    float sum_exp = 0.0f;
    uint32_t p = 0;
#if defined(__AVX2__)
    __m256 vmax = _mm256_set1_ps(max_score);
    __m256 vsum = _mm256_setzero_ps();
    for (; p + 7 < len; p += 8) {
        __m256 e = c2_expf_avx2(_mm256_sub_ps(_mm256_loadu_ps(scores + p), vmax));
        _mm256_storeu_ps(scores + p, e);
        vsum = _mm256_add_ps(vsum, e);
    }
    sum_exp = lila_hsum_f32_avx2(vsum);
#endif
    for (; p < len; ++p) {
        float e = expf(scores[p] - max_score);
        scores[p] = e;
        sum_exp += e;
    }
    return 1.0f / sum_exp;
}

static inline void asi_mul_sigmoid_vec(float *oh, const float *gh, uint32_t n) {
    uint32_t d = 0;
#if defined(__AVX2__)
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg = _mm256_set1_ps(-0.0f);
    for (; d + 7 < n; d += 8) {
        __m256 gv = _mm256_loadu_ps(gh + d);
        __m256 ov = _mm256_loadu_ps(oh + d);
        __m256 e = c2_expf_avx2(_mm256_xor_ps(gv, neg));
        __m256 sig = _mm256_div_ps(one, _mm256_add_ps(one, e));
        _mm256_storeu_ps(oh + d, _mm256_mul_ps(ov, sig));
    }
#endif
    for (; d < n; ++d) oh[d] *= fast_sigmoid(gh[d]);
}

static void rmsnorm(float *out, const float *x, const float *w, uint32_t n, float eps) {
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

static void apply_rope_neox_partial(float *vec, uint32_t rope_dim, uint32_t pos, float theta, const float *inv_freq) {
    uint32_t half = rope_dim / 2;
    for (uint32_t i = 0; i < half; ++i) {
        float freq = inv_freq ? inv_freq[i] : (1.0f / powf(theta, (float)(2 * i) / (float)rope_dim));
        float angle = (float)pos * freq;
        float c = cosf(angle), s = sinf(angle);
        float x0 = vec[i], x1 = vec[i + half];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x0 * s + x1 * c;
    }
}

/* Orthonormal 1024-point Fast Walsh-Hadamard Transform (scaled by 1/32 = 1/sqrt(1024)) */
static void fwht_1024(float *v) {
    for (int len = 1; len < 1024; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < 1024; i += step) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j];
                float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const float inv_sqrt = 1.0f / 32.0f;
#if defined(__AVX2__)
    __m256 vs = _mm256_set1_ps(inv_sqrt);
    for (int i = 0; i < 1024; i += 8) {
        _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), vs));
    }
#else
    for (int i = 0; i < 1024; ++i) v[i] *= inv_sqrt;
#endif
}

static double cosine_sim_f32(const float *a, const float *b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; ++i) {
        double va = a[i], vb = b[i];
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

static inline const uint8_t *tensor_data(const AsiV2Cartridge *cart, const AsiV2TensorEntry *t) {
    return cart->weights_data + t->data_offset;
}

static inline void asi_prefetch_row(const uint8_t *rp, size_t rb) {
    LILA_PREFETCH(rp);
    if (rb > 256) LILA_PREFETCH(rp + 256);
}

/* ───────────────────── Production Matvec & Attention Workers ───────────────────── */

static void lhc_asi_dispatch(void *pool_opaque, LilaLhcTaskFn fn, void *ctx) {
    AsiThreadPool *pool = (AsiThreadPool *)pool_opaque;
    if (pool) asi_pool_run(pool, fn, ctx);
    else fn(0, 1, ctx);
}

typedef struct {
    const uint8_t *w;
    const LilaQ8KBlock *qx;
    float *out;
    int rows;
    int blocks_per_row;
    uint32_t quant_type;
    _Alignas(64) atomic_int next_row;
    int chunk_rows;
} AsiMatvecCtx;

static void asi_matvec_range(const uint8_t *w, const LilaQ8KBlock *qx, float *out,
                             int start, int end, int bpr, uint32_t quant_type) {
    if (quant_type == 14) {
        size_t rb = (size_t)bpr * Q6_K_BLOCK_SIZE;
        int i = start;
#if defined(__AVX2__)
        for (; i + 1 < end; i += 2) {
            const uint8_t *rp = w + (size_t)i * rb;
            if (i + 3 < end) {
                asi_prefetch_row(rp + 2 * rb, rb);
                asi_prefetch_row(rp + 3 * rb, rb);
            }
            q6k_dot2_q8k_avx2(rp, rp + rb, qx, bpr, &out[i], &out[i + 1]);
        }
#endif
        for (; i < end; ++i) {
            const uint8_t *rp = w + (size_t)i * rb;
            if (i + 2 < end) asi_prefetch_row(rp + 2 * rb, rb);
            out[i] = q6k_dot_q8k_simd(rp, qx, bpr);
        }
    }
}

static void asi_matvec_worker(int tid, int n_threads, void *vctx) {
    (void)tid;
    AsiMatvecCtx *ctx = (AsiMatvecCtx *)vctx;
    int bpr = ctx->blocks_per_row, rows = ctx->rows, chunk = ctx->chunk_rows;
    if (n_threads <= 1) {
        asi_matvec_range(ctx->w, ctx->qx, ctx->out, 0, rows, bpr, ctx->quant_type);
        return;
    }
    for (;;) {
        int start = atomic_fetch_add_explicit(&ctx->next_row, chunk, memory_order_relaxed);
        if (start >= rows) break;
        int end = start + chunk;
        if (end > rows) end = rows;
        asi_matvec_range(ctx->w, ctx->qx, ctx->out, start, end, bpr, ctx->quant_type);
    }
}

typedef struct {
    const uint8_t *w[4];
    float *out[4];
    int rows[4];
    uint32_t quant_type[4];
    int n_mats;
    const LilaQ8KBlock *qx;
    int blocks_per_row;
    int apply_silu_mul;
    _Alignas(64) atomic_int next_row[4];
} AsiFusedMatvecCtx;

static void asi_fused_matvec_worker(int tid, int n_threads, void *vctx) {
    (void)tid;
    AsiFusedMatvecCtx *ctx = (AsiFusedMatvecCtx *)vctx;
    if (n_threads <= 1) {
        for (int m = 0; m < ctx->n_mats; ++m)
            asi_matvec_range(ctx->w[m], ctx->qx, ctx->out[m], 0, ctx->rows[m], ctx->blocks_per_row, ctx->quant_type[m]);
        if (ctx->apply_silu_mul && ctx->n_mats == 2 && ctx->rows[0] == ctx->rows[1])
            fast_silu_mul_vec(ctx->out[0], ctx->out[1], (uint32_t)ctx->rows[0]);
        return;
    }
    if (ctx->apply_silu_mul && ctx->n_mats == 2 && ctx->rows[0] == ctx->rows[1]) {
        int total = ctx->rows[0], chunk = (total >= 256) ? 32 : 16;
        for (;;) {
            int start = atomic_fetch_add_explicit(&ctx->next_row[0], chunk, memory_order_relaxed);
            if (start >= total) break;
            int end = start + chunk;
            if (end > total) end = total;
            asi_matvec_range(ctx->w[0], ctx->qx, ctx->out[0], start, end, ctx->blocks_per_row, ctx->quant_type[0]);
            asi_matvec_range(ctx->w[1], ctx->qx, ctx->out[1], start, end, ctx->blocks_per_row, ctx->quant_type[1]);
            fast_silu_mul_vec(ctx->out[0] + start, ctx->out[1] + start, (uint32_t)(end - start));
        }
        return;
    }
    for (int m = 0; m < ctx->n_mats; ++m) {
        int total = ctx->rows[m], chunk = (total >= 256) ? 32 : 16;
        for (;;) {
            int start = atomic_fetch_add_explicit(&ctx->next_row[m], chunk, memory_order_relaxed);
            if (start >= total) break;
            int end = start + chunk;
            if (end > total) end = total;
            asi_matvec_range(ctx->w[m], ctx->qx, ctx->out[m], start, end, ctx->blocks_per_row, ctx->quant_type[m]);
        }
    }
}

typedef struct {
    const uint8_t *w[4];
    float *out[4];
    int rows[4];
    int n_mats;
    const LilaQ8_64Block *qx64;
    int n_blk64;
    uint32_t quant_type[4];
    int apply_silu_mul;
    _Alignas(64) atomic_int next_row[4];
} AsiE07FusedMatvecCtx;

static void asi_e07_fused_matvec_worker(int tid, int n_threads, void *vctx) {
    (void)tid;
    AsiE07FusedMatvecCtx *ctx = (AsiE07FusedMatvecCtx *)vctx;
    if (n_threads <= 1) {
        for (int m = 0; m < ctx->n_mats; ++m)
            q4_repack_matvec_range(ctx->out[m], ctx->w[m], ctx->qx64, 0, ctx->rows[m], ctx->n_blk64);
        if (ctx->apply_silu_mul && ctx->n_mats == 2 && ctx->rows[0] == ctx->rows[1])
            fast_silu_mul_vec(ctx->out[0], ctx->out[1], (uint32_t)ctx->rows[0]);
        return;
    }
    if (ctx->apply_silu_mul && ctx->n_mats == 2 && ctx->rows[0] == ctx->rows[1]) {
        int total = ctx->rows[0], chunk = (total >= 256) ? 32 : 16;
        for (;;) {
            int start = atomic_fetch_add_explicit(&ctx->next_row[0], chunk, memory_order_relaxed);
            if (start >= total) break;
            int end = start + chunk;
            if (end > total) end = total;
            q4_repack_matvec_range(ctx->out[0], ctx->w[0], ctx->qx64, start, end, ctx->n_blk64);
            q4_repack_matvec_range(ctx->out[1], ctx->w[1], ctx->qx64, start, end, ctx->n_blk64);
            fast_silu_mul_vec(ctx->out[0] + start, ctx->out[1] + start, (uint32_t)(end - start));
        }
        return;
    }
    for (int m = 0; m < ctx->n_mats; ++m) {
        int total = ctx->rows[m], chunk = (total >= 256) ? 32 : 16;
        for (;;) {
            int start = atomic_fetch_add_explicit(&ctx->next_row[m], chunk, memory_order_relaxed);
            if (start >= total) break;
            int end = start + chunk;
            if (end > total) end = total;
            q4_repack_matvec_range(ctx->out[m], ctx->w[m], ctx->qx64, start, end, ctx->n_blk64);
        }
    }
}

typedef struct {
    const uint8_t *w;
    const LilaQ8_64Block *qx64;
    float *out;
    int rows;
    int n_blk64;
    int chunk_rows;
    _Alignas(64) atomic_int next_row;
} AsiE07MatvecCtx;

static void asi_e07_matvec_worker(int tid, int n_threads, void *vctx) {
    (void)tid;
    AsiE07MatvecCtx *ctx = (AsiE07MatvecCtx *)vctx;
    int rows = ctx->rows, chunk = ctx->chunk_rows;
    if (n_threads <= 1) {
        q4_repack_matvec_range(ctx->out, ctx->w, ctx->qx64, 0, rows, ctx->n_blk64);
        return;
    }
    for (;;) {
        int start = atomic_fetch_add_explicit(&ctx->next_row, chunk, memory_order_relaxed);
        if (start >= rows) break;
        int end = start + chunk;
        if (end > rows) end = rows;
        q4_repack_matvec_range(ctx->out, ctx->w, ctx->qx64, start, end, ctx->n_blk64);
    }
}

typedef struct {
    const uint8_t *w;
    const float *in;
    float *out;
    int total_rows;
    int cols;
    const uint32_t *active_cols;
    int n_active;
    int chunk_rows;
    _Alignas(64) atomic_int next_row;
} AsiQ4ColMajorCtx;

static void asi_q4_col_major_worker(int tid, int n_threads, void *vctx) {
    (void)tid;
    AsiQ4ColMajorCtx *ctx = (AsiQ4ColMajorCtx *)vctx;
    if (n_threads <= 1) {
        q4_repack_col_major_matvec_range(ctx->out, ctx->w, ctx->in, 0, ctx->total_rows,
                                          ctx->total_rows, ctx->cols, ctx->active_cols, ctx->n_active);
        return;
    }
    for (;;) {
        int start = atomic_fetch_add_explicit(&ctx->next_row, ctx->chunk_rows, memory_order_relaxed);
        if (start >= ctx->total_rows) break;
        int end = start + ctx->chunk_rows;
        if (end > ctx->total_rows) end = ctx->total_rows;
        q4_repack_col_major_matvec_range(ctx->out, ctx->w, ctx->in, start, end,
                                          ctx->total_rows, ctx->cols, ctx->active_cols, ctx->n_active);
    }
}

typedef struct {
    float *conv_state;
    const float *conv_w;
    float *qkvb;
    uint32_t qkv_dim;
    uint32_t conv_k;
    uint32_t ssm_r;
} AsiConv1dCtx;

static void asi_conv1d_worker(int tid, int n_threads, void *vctx) {
    AsiConv1dCtx *ctx = (AsiConv1dCtx *)vctx;
    uint32_t qkv_dim = ctx->qkv_dim;
    uint32_t chunk = (qkv_dim + (uint32_t)n_threads - 1u) / (uint32_t)n_threads;
    chunk = (chunk + 7u) & ~7u;
    uint32_t ch_start = (uint32_t)tid * chunk;
    if (ch_start >= qkv_dim) return;
    uint32_t ch_end = ch_start + chunk;
    if (ch_end > qkv_dim) ch_end = qkv_dim;
    float *cs0 = ctx->conv_state;
    float *cs1 = cs0 + qkv_dim;
    float *cs2 = cs1 + qkv_dim;
    float *qkv = ctx->qkvb;
    for (uint32_t ch = ch_start; ch < ch_end; ++ch) {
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
    uint32_t n_heads, k_dim, v_dim, inner;
    float q_scale, rms_eps;
    _Alignas(64) atomic_int next_h;
} AsiDeltaNetCtx;

static void asi_deltanet_worker(int tid, int n_threads, void *vctx) {
    (void)tid;
    AsiDeltaNetCtx *ctx = (AsiDeltaNetCtx *)vctx;
    uint32_t n_heads = ctx->n_heads, k_dim = ctx->k_dim, v_dim = ctx->v_dim;
    _Alignas(32) float Q_tile[256], K_tile[256], V_tile[256], O_tile[256];
    for (uint32_t h_idx = 0;;) {
        uint32_t h;
        if (n_threads <= 1) {
            if (h_idx >= n_heads) break;
            h = h_idx++;
        } else {
            h = (uint32_t)atomic_fetch_add_explicit(&ctx->next_h, 1, memory_order_relaxed);
            if (h >= n_heads) break;
        }
        float *S = ctx->ssm_state + (size_t)h * v_dim * k_dim;
        const float *qh = ctx->qkvb + (size_t)h * k_dim;
        const float *kh = ctx->qkvb + ctx->inner + (size_t)h * k_dim;
        const float *vh = ctx->qkvb + 2 * ctx->inner + (size_t)h * v_dim;
        float q_ss = 0.0f, k_ss = 0.0f;
        for (uint32_t i = 0; i < k_dim; ++i) { q_ss += qh[i] * qh[i]; k_ss += kh[i] * kh[i]; }
        float qi = ctx->q_scale / sqrtf(q_ss + 1e-6f);
        float ki = 1.0f / sqrtf(k_ss + 1e-6f);
        for (uint32_t i = 0; i < k_dim; ++i) { Q_tile[i] = qh[i] * qi; K_tile[i] = kh[i] * ki; }
        memcpy(V_tile, vh, v_dim * sizeof(float));
        float dt = fast_softplus(ctx->ab[h] + ctx->dt_bias[h]);
        float g = expf(ctx->ssm_a[h] * dt);
        float beta = fast_sigmoid(ctx->bb[h]);
        for (uint32_t j = 0; j < v_dim; ++j) {
            float *Sj = S + (size_t)j * k_dim;
            float pred = 0.0f;
            for (uint32_t i = 0; i < k_dim; ++i) {
                Sj[i] *= g;
                pred += Sj[i] * K_tile[i];
            }
            float delta = beta * (V_tile[j] - pred);
            float out = 0.0f;
            for (uint32_t i = 0; i < k_dim; ++i) {
                Sj[i] += delta * K_tile[i];
                out += Sj[i] * Q_tile[i];
            }
            O_tile[j] = out;
        }
        float *oh = ctx->aob + (size_t)h * v_dim;
        rmsnorm(oh, O_tile, ctx->ssm_norm_w, v_dim, ctx->rms_eps);
        for (uint32_t j = 0; j < v_dim; ++j) oh[j] *= fast_silu(ctx->zb[(size_t)h * v_dim + j]);
    }
}

typedef struct {
    const float *qgb;
    float *aob;
    const uint16_t *k_cache, *v_cache;
    const float *qn_w, *inv_freq;
    float *thread_scores;
    size_t thread_scores_cap;
    uint32_t pos, n_heads, kv_group, hd, q_stride, kv_dim, rope_dim;
    float rope_theta, rms_eps, attn_scale;
    _Alignas(64) atomic_int next_h;
} AsiFullAttnCtx;

static void asi_full_attn_worker(int tid, int n_threads, void *vctx) {
    AsiFullAttnCtx *ctx = (AsiFullAttnCtx *)vctx;
    uint32_t n_heads = ctx->n_heads, hd = ctx->hd, kv_len = ctx->pos + 1;
    float *scores = ctx->thread_scores + (size_t)tid * ctx->thread_scores_cap;
    for (uint32_t h_idx = 0;;) {
        uint32_t h;
        if (n_threads <= 1) {
            if (h_idx >= n_heads) break;
            h = h_idx++;
        } else {
            h = (uint32_t)atomic_fetch_add_explicit(&ctx->next_h, 1, memory_order_relaxed);
            if (h >= n_heads) break;
        }
        const float *q_pair = ctx->qgb + (size_t)h * 2 * hd;
        float qh[256];
        rmsnorm(qh, q_pair, ctx->qn_w, hd, ctx->rms_eps);
        apply_rope_neox_partial(qh, ctx->rope_dim, ctx->pos, ctx->rope_theta, ctx->inv_freq);
        const float *gh = q_pair + hd;
        uint32_t kv_h = h / ctx->kv_group;
        float max_s = -FLT_MAX;
        for (uint32_t p = 0; p < kv_len; ++p) {
            const uint16_t *kp = ctx->k_cache + (size_t)p * ctx->kv_dim + (size_t)kv_h * hd;
            float s = 0.0f;
            for (uint32_t d = 0; d < hd; d += 8) {
                __m256 vk = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kp + d)));
                __m256 vq = _mm256_loadu_ps(qh + d);
                s += lila_hsum_f32_avx2(_mm256_mul_ps(vq, vk));
            }
            s *= ctx->attn_scale;
            scores[p] = s;
            if (s > max_s) max_s = s;
        }
        float inv_sum = asi_softmax_f32_inplace(scores, kv_len, max_s);
        float *oh = ctx->aob + (size_t)h * hd;
        memset(oh, 0, hd * sizeof(float));
        for (uint32_t p = 0; p < kv_len; ++p) {
            float w = scores[p] * inv_sum;
            const uint16_t *vp = ctx->v_cache + (size_t)p * ctx->kv_dim + (size_t)kv_h * hd;
            __m256 vw = _mm256_set1_ps(w);
            for (uint32_t d = 0; d < hd; d += 8) {
                __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vp + d)));
                _mm256_storeu_ps(oh + d, _mm256_fmadd_ps(vw, vv, _mm256_loadu_ps(oh + d)));
            }
        }
        asi_mul_sigmoid_vec(oh, gh, hd);
    }
}

static void dispatch_fused_matvec(AsiThreadPool *pool, const AsiV2Cartridge *cart,
                                  const AsiV2TensorEntry **ts, float **outs, int n_mats,
                                  const float *in, int cols, int apply_silu_mul) {
    if (ts[0]->quant_type == ASI_QUANT_Q4_REPACK) {
        int n_blk64 = (cols + Q4_REPACK_GROUP_SIZE - 1) / Q4_REPACK_GROUP_SIZE;
        LilaQ8_64Block qx64[64];
        quantize_vec_q8_64(qx64, in, cols);
        AsiE07FusedMatvecCtx ctx = {0};
        ctx.n_mats = n_mats; ctx.qx64 = qx64; ctx.n_blk64 = n_blk64; ctx.apply_silu_mul = apply_silu_mul;
        for (int m = 0; m < n_mats; ++m) {
            ctx.w[m] = tensor_data(cart, ts[m]);
            ctx.out[m] = outs[m];
            ctx.rows[m] = (int)ts[m]->shape[1];
            ctx.quant_type[m] = ts[m]->quant_type;
            atomic_init(&ctx.next_row[m], 0);
        }
        asi_pool_run(pool, asi_e07_fused_matvec_worker, &ctx);
    } else {
        int bpr = (cols + QK_K - 1) / QK_K;
        LilaQ8KBlock qx[64];
        quantize_vec_q8k(qx, in, cols);
        AsiFusedMatvecCtx ctx = {0};
        ctx.n_mats = n_mats; ctx.qx = qx; ctx.blocks_per_row = bpr; ctx.apply_silu_mul = apply_silu_mul;
        for (int m = 0; m < n_mats; ++m) {
            ctx.w[m] = tensor_data(cart, ts[m]);
            ctx.out[m] = outs[m];
            ctx.rows[m] = (int)ts[m]->shape[1];
            ctx.quant_type[m] = ts[m]->quant_type;
            atomic_init(&ctx.next_row[m], 0);
        }
        asi_pool_run(pool, asi_fused_matvec_worker, &ctx);
    }
}

static void dispatch_single_matvec(AsiThreadPool *pool, const AsiV2Cartridge *cart,
                                   const AsiV2TensorEntry *t, float *out, const float *in,
                                   float sparse_keep, int col_chunk_rows) {
    int cols = (int)t->shape[0], rows = (int)t->shape[1];
    if (t->quant_type == ASI_QUANT_Q4_REPACK && (t->layout_flags & ASI_TENSOR_LAYOUT_COL_MAJOR)) {
        uint32_t active_buf[4096];
        uint32_t *active = NULL;
        int n_active = cols;
        if (sparse_keep > 0.0f && sparse_keep < 0.999f) {
            n_active = asi_select_topk_abs_cols(in, cols, sparse_keep, active_buf, cols);
            active = active_buf;
        }
        AsiQ4ColMajorCtx ctx = {tensor_data(cart, t), in, out, rows, cols, active, n_active, col_chunk_rows, ATOMIC_VAR_INIT(0)};
        asi_pool_run(pool, asi_q4_col_major_worker, &ctx);
    } else if (t->quant_type == ASI_QUANT_Q4_REPACK) {
        int n_blk64 = (cols + Q4_REPACK_GROUP_SIZE - 1) / Q4_REPACK_GROUP_SIZE;
        LilaQ8_64Block qx[64];
        quantize_vec_q8_64(qx, in, cols);
        AsiE07MatvecCtx ctx = {tensor_data(cart, t), qx, out, rows, n_blk64, (rows >= 16384) ? 512 : 64, ATOMIC_VAR_INIT(0)};
        asi_pool_run(pool, asi_e07_matvec_worker, &ctx);
    } else {
        int bpr = (cols + QK_K - 1) / QK_K;
        LilaQ8KBlock qx[64];
        quantize_vec_q8k(qx, in, cols);
        AsiMatvecCtx ctx = {tensor_data(cart, t), qx, out, rows, bpr, t->quant_type, ATOMIC_VAR_INIT(0), (rows >= 16384) ? 512 : 64};
        asi_pool_run(pool, asi_matvec_worker, &ctx);
    }
}

/* ───────────────────── C2 FFN Sketch Data Structures ───────────────────── */

/*
 * 1-bit sketch: 1024-bit = 128 B/row, packed in 64-row tiles (8192 B/tile) + 2 B fp16 scale/row.
 * 2-bit sketch: 256 B/row (8 x 32B blocks), packed in 8-row tiles (2048 B/tile) + 2 B fp16 scale/row.
 */
typedef struct {
    int bits;           /* 1 or 2 */
    int use_hadamard;   /* 0 = plain, 1 = FWHT(1024) */
    uint32_t rows;      /* 3584 */
    uint32_t cols;      /* 1024 */
    uint32_t n_tiles;   /* 56 for 1-bit, 448 for 2-bit */
    size_t tile_bytes;  /* 8192 for 1-bit, 2048 for 2-bit */
    uint8_t *data;      /* 64-byte aligned */
    uint16_t *scales;   /* 64-byte aligned, fp16 row scales */
    size_t total_bytes;
} C2MatrixSketch;

typedef struct {
    _Alignas(32) int8_t lut[256][16]; /* 1-bit: 256 groups of 4 */
    float b_scale[16];                /* 1-bit: 16 blocks of 64 */
    _Alignas(32) int8_t qx_planes[1024]; /* 2-bit: 8 blocks x 4 planes x 32 */
    float dx8[8];                     /* 2-bit: 8 blocks of 128 */
    float bias_x;
} C2QueryState;

static void c2_build_matrix_sketch(C2MatrixSketch *sk, const uint8_t *w, uint32_t quant_type,
                                   uint32_t rows, uint32_t cols, int bits, int use_hadamard) {
    memset(sk, 0, sizeof(*sk));
    sk->bits = bits;
    sk->use_hadamard = use_hadamard;
    sk->rows = rows;
    sk->cols = cols;
    size_t rb = lila_quant_row_bytes(quant_type, (int)cols, 0);
    if (bits == 1) {
        sk->n_tiles = (rows + 63u) / 64u;
        sk->tile_bytes = 256u * 32u; /* 8192 B */
        size_t db = (size_t)sk->n_tiles * sk->tile_bytes;
        size_t sb = (size_t)sk->n_tiles * 64u * sizeof(uint16_t);
        sk->data = (uint8_t *)asi_aligned_alloc(64, db);
        sk->scales = (uint16_t *)asi_aligned_alloc(64, sb);
        memset(sk->data, 0, db);
        memset(sk->scales, 0, sb);
        sk->total_bytes = (size_t)rows * 128u + (size_t)rows * 2u;

        float w_buf[1024];
        for (uint32_t t = 0; t < sk->n_tiles; ++t) {
            uint8_t *tp = sk->data + (size_t)t * sk->tile_bytes;
            uint16_t *sp = sk->scales + (size_t)t * 64u;
            uint32_t r0 = t * 64u;
            uint32_t valid = (r0 + 64u <= rows) ? 64u : (rows - r0);
            for (uint32_t lr = 0; lr < valid; ++lr) {
                lila_dequant_row(w_buf, w + (size_t)(r0 + lr) * rb, (int)cols, quant_type, 0);
                if (use_hadamard) fwht_1024(w_buf);
                float abs_sum = 0.0f;
                for (uint32_t i = 0; i < cols; ++i) abs_sum += fabsf(w_buf[i]);
                sp[lr] = fp32_to_fp16(abs_sum / (float)cols);
                uint32_t byte_off = lr & 31u;
                uint32_t shift = (lr >= 32u) ? 4u : 0u;
                for (uint32_t g = 0; g < 256u; ++g) {
                    uint8_t nib = 0;
                    if (w_buf[g * 4u + 0u] >= 0.0f) nib |= 1u;
                    if (w_buf[g * 4u + 1u] >= 0.0f) nib |= 2u;
                    if (w_buf[g * 4u + 2u] >= 0.0f) nib |= 4u;
                    if (w_buf[g * 4u + 3u] >= 0.0f) nib |= 8u;
                    tp[(size_t)g * 32u + byte_off] |= (uint8_t)(nib << shift);
                }
            }
        }
    } else {
        sk->n_tiles = (rows + 7u) / 8u;
        sk->tile_bytes = 8u * 256u; /* 2048 B */
        size_t db = (size_t)sk->n_tiles * sk->tile_bytes;
        size_t sb = (size_t)sk->n_tiles * 8u * sizeof(uint16_t);
        sk->data = (uint8_t *)asi_aligned_alloc(64, db);
        sk->scales = (uint16_t *)asi_aligned_alloc(64, sb);
        memset(sk->data, 0, db);
        memset(sk->scales, 0, sb);
        sk->total_bytes = (size_t)rows * 256u + (size_t)rows * 2u;

        float w_buf[1024];
        const float kStepMul = 0.9850f;
        for (uint32_t t = 0; t < sk->n_tiles; ++t) {
            uint8_t *tp = sk->data + (size_t)t * sk->tile_bytes;
            uint16_t *sp = sk->scales + (size_t)t * 8u;
            uint32_t r0 = t * 8u;
            uint32_t valid = (r0 + 8u <= rows) ? 8u : (rows - r0);
            for (uint32_t lr = 0; lr < valid; ++lr) {
                lila_dequant_row(w_buf, w + (size_t)(r0 + lr) * rb, (int)cols, quant_type, 0);
                if (use_hadamard) fwht_1024(w_buf);
                float ss = 0.0f;
                for (uint32_t i = 0; i < cols; ++i) ss += w_buf[i] * w_buf[i];
                float std_w = sqrtf(ss / (float)cols);
                float step = kStepMul * std_w + 1e-12f;
                float inv_step = 1.0f / step;
                uint8_t *dst = tp + (size_t)lr * 256u;
                float num = 0.0f, den = 0.0f;
                for (size_t b = 0; b < 256u; ++b) {
                    uint8_t packed = 0;
                    for (int k = 0; k < 4; ++k) {
                        float val = w_buf[b * 4u + (size_t)k];
                        int q = (int)floorf(val * inv_step);
                        if (q < -2) q = -2; else if (q > 1) q = 1;
                        uint8_t code = (uint8_t)(q + 2);
                        packed |= (uint8_t)(code << (2 * k));
                        float ql = (float)code - 1.5f;
                        num += val * ql;
                        den += ql * ql;
                    }
                    dst[b] = packed;
                }
                sp[lr] = fp32_to_fp16((den > 0.0f) ? (num / den) : 0.0f);
            }
        }
    }
}

static void c2_free_matrix_sketch(C2MatrixSketch *sk) {
    asi_aligned_free(sk->data);
    asi_aligned_free(sk->scales);
    memset(sk, 0, sizeof(*sk));
}

static inline int8_t c2_clamp_i8(float v) {
    int q = (int)lrintf(v);
    if (q > 127) return 127;
    if (q < -127) return -127;
    return (int8_t)q;
}

static void c2_build_query_state(C2QueryState *qs, const float *x_in, int bits, int use_hadamard) {
    float x_buf[1024];
    const float *xp = x_in;
    if (use_hadamard) {
        memcpy(x_buf, x_in, 1024 * sizeof(float));
        fwht_1024(x_buf);
        xp = x_buf;
    }
    if (bits == 1) {
        for (uint32_t b = 0; b < 16u; ++b) {
            uint32_t g0 = b * 16u;
            float smax = 0.0f;
            for (uint32_t g = 0; g < 16u; ++g) {
                const float *xg = xp + (size_t)(g0 + g) * 4u;
                float s = fabsf(xg[0]) + fabsf(xg[1]) + fabsf(xg[2]) + fabsf(xg[3]);
                if (s > smax) smax = s;
            }
            qs->b_scale[b] = smax * (1.0f / 127.0f);
            float inv = (smax > 0.0f) ? (127.0f / smax) : 0.0f;
            for (uint32_t g = 0; g < 16u; ++g) {
                const float *xg = xp + (size_t)(g0 + g) * 4u;
                float x0 = xg[0], x1 = xg[1], x2 = xg[2], x3 = xg[3];
                int8_t *dst = qs->lut[g0 + g];
                for (int mask = 0; mask < 16; ++mask) {
                    float dot = ((mask & 1) ? x0 : -x0) + ((mask & 2) ? x1 : -x1) +
                                ((mask & 4) ? x2 : -x2) + ((mask & 8) ? x3 : -x3);
                    dst[mask] = c2_clamp_i8(dot * inv);
                }
            }
        }
    } else {
        qs->bias_x = 0.0f;
        for (uint32_t blk = 0; blk < 8u; ++blk) {
            const float *xb = xp + blk * 128u;
            float amax = 0.0f;
            for (uint32_t i = 0; i < 128u; ++i) {
                float av = fabsf(xb[i]);
                if (av > amax) amax = av;
            }
            float dx = amax * (1.0f / 127.0f);
            float idx_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            qs->dx8[blk] = dx;
            int32_t sum_qx = 0;
            for (uint32_t l = 0; l < 32u; ++l) {
                for (uint32_t p = 0; p < 4u; ++p) {
                    int8_t q = c2_clamp_i8(xb[l * 4u + p] * idx_s);
                    qs->qx_planes[(size_t)blk * 128u + (size_t)p * 32u + (size_t)l] = q;
                    sum_qx += (int32_t)q;
                }
            }
            qs->bias_x += 1.5f * dx * (float)sum_qx;
        }
    }
}

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
static inline void c2_score_1bit_tile_avx2(const C2MatrixSketch *sk, const C2QueryState *qs,
                                           uint32_t tile, __m256 *out_f) {
    const uint8_t *tp = sk->data + (size_t)tile * sk->tile_bytes;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    __m256 f0 = _mm256_setzero_ps(), f1 = _mm256_setzero_ps();
    __m256 f2 = _mm256_setzero_ps(), f3 = _mm256_setzero_ps();
    __m256 f4 = _mm256_setzero_ps(), f5 = _mm256_setzero_ps();
    __m256 f6 = _mm256_setzero_ps(), f7 = _mm256_setzero_ps();

    for (uint32_t b = 0; b < 16u; ++b) {
        __m256i acc_lo0 = _mm256_setzero_si256(), acc_lo1 = _mm256_setzero_si256();
        __m256i acc_hi0 = _mm256_setzero_si256(), acc_hi1 = _mm256_setzero_si256();
        const uint32_t g_base = b * 16u;
        for (uint32_t g = 0; g < 16u; ++g) {
            __m256i packed = _mm256_load_si256((const __m256i *)tp);
            tp += 32;
            __m256i lo_idx = _mm256_and_si256(packed, mask_0f);
            __m256i hi_idx = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask_0f);
            __m256i v_lut = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)qs->lut[g_base + g]));
            __m256i s_lo = _mm256_shuffle_epi8(v_lut, lo_idx);
            __m256i s_hi = _mm256_shuffle_epi8(v_lut, hi_idx);
            acc_lo0 = _mm256_add_epi16(acc_lo0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(s_lo)));
            acc_lo1 = _mm256_add_epi16(acc_lo1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(s_lo, 1)));
            acc_hi0 = _mm256_add_epi16(acc_hi0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(s_hi)));
            acc_hi1 = _mm256_add_epi16(acc_hi1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(s_hi, 1)));
        }
        __m256 vbs = _mm256_set1_ps(qs->b_scale[b]);
        f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_lo0))), vbs, f0);
        f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_lo0, 1))), vbs, f1);
        f2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_lo1))), vbs, f2);
        f3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_lo1, 1))), vbs, f3);
        f4 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_hi0))), vbs, f4);
        f5 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_hi0, 1))), vbs, f5);
        f6 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc_hi1))), vbs, f6);
        f7 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc_hi1, 1))), vbs, f7);
    }
    const uint16_t *sp = sk->scales + (size_t)tile * 64u;
    out_f[0] = _mm256_mul_ps(f0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sp + 0))));
    out_f[1] = _mm256_mul_ps(f1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sp + 8))));
    out_f[2] = _mm256_mul_ps(f2, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sp + 16))));
    out_f[3] = _mm256_mul_ps(f3, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sp + 24))));
    out_f[4] = _mm256_mul_ps(f4, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sp + 32))));
    out_f[5] = _mm256_mul_ps(f5, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sp + 40))));
    out_f[6] = _mm256_mul_ps(f6, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sp + 48))));
    out_f[7] = _mm256_mul_ps(f7, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sp + 56))));
}

static inline __m256 c2_score_2bit_tile_avx2(const C2MatrixSketch *sk, const C2QueryState *qs, uint32_t tile) {
    const uint8_t *tp = sk->data + (size_t)tile * sk->tile_bytes;
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    float raw[8];
    for (int pair = 0; pair < 4; ++pair) {
        const uint8_t *r0 = tp + (size_t)(pair * 2 + 0) * 256u;
        const uint8_t *r1 = r0 + 256u;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        for (uint32_t blk = 0; blk < 8u; ++blk) {
            const int8_t *xp = qs->qx_planes + (size_t)blk * 128u;
            __m256i x0 = _mm256_load_si256((const __m256i *)(xp + 0));
            __m256i x1 = _mm256_load_si256((const __m256i *)(xp + 32));
            __m256i x2 = _mm256_load_si256((const __m256i *)(xp + 64));
            __m256i x3 = _mm256_load_si256((const __m256i *)(xp + 96));
            __m256i p0 = _mm256_load_si256((const __m256i *)(r0 + (size_t)blk * 32u));
            __m256i p1 = _mm256_load_si256((const __m256i *)(r1 + (size_t)blk * 32u));
            __m256i a01 = _mm256_add_epi16(
                _mm256_maddubs_epi16(_mm256_and_si256(p0, m03), x0),
                _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(p0, 2), m03), x1));
            __m256i a23 = _mm256_add_epi16(
                _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(p0, 4), m03), x2),
                _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(p0, 6), m03), x3));
            __m256i b01 = _mm256_add_epi16(
                _mm256_maddubs_epi16(_mm256_and_si256(p1, m03), x0),
                _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(p1, 2), m03), x1));
            __m256i b23 = _mm256_add_epi16(
                _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(p1, 4), m03), x2),
                _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(p1, 6), m03), x3));
            __m256 vdx = _mm256_set1_ps(qs->dx8[blk]);
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_add_epi16(a01, a23), ones16)), vdx, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_add_epi16(b01, b23), ones16)), vdx, acc1);
        }
        raw[pair * 2 + 0] = lila_hsum_f32_avx2(acc0) - qs->bias_x;
        raw[pair * 2 + 1] = lila_hsum_f32_avx2(acc1) - qs->bias_x;
    }
    const uint16_t *sp = sk->scales + (size_t)tile * 8u;
    return _mm256_mul_ps(_mm256_loadu_ps(raw), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)sp)));
}
#endif

typedef struct {
    const C2MatrixSketch *sk_gate;
    const C2MatrixSketch *sk_up;
    const C2QueryState *qs;
    float *joint_scores; /* [3584] */
    _Alignas(64) atomic_uint next_tile;
} C2JointSketchCtx;

static void c2_joint_sketch_worker(int tid, int n_threads, void *vctx) {
    (void)tid; (void)n_threads;
    C2JointSketchCtx *ctx = (C2JointSketchCtx *)vctx;
    const C2MatrixSketch *skg = ctx->sk_gate;
    const C2MatrixSketch *sku = ctx->sk_up;
    const C2QueryState *qs = ctx->qs;
    const uint32_t n_tiles = skg->n_tiles;
    const uint32_t chunk = (skg->bits == 1) ? 4u : 32u;
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg = _mm256_set1_ps(-0.0f);
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));

    for (;;) {
        uint32_t start = atomic_fetch_add_explicit(&ctx->next_tile, chunk, memory_order_relaxed);
        if (start >= n_tiles) break;
        uint32_t end = start + chunk;
        if (end > n_tiles) end = n_tiles;

        if (skg->bits == 1) {
            for (uint32_t t = start; t < end; ++t) {
                if (t + 2u < n_tiles) {
                    LILA_PREFETCH(skg->data + (size_t)(t + 2u) * skg->tile_bytes);
                    LILA_PREFETCH(sku->data + (size_t)(t + 2u) * sku->tile_bytes);
                }
                __m256 gv[8], uv[8];
                c2_score_1bit_tile_avx2(skg, qs, t, gv);
                c2_score_1bit_tile_avx2(sku, qs, t, uv);
                float *dst = ctx->joint_scores + (size_t)t * 64u;
                for (int k = 0; k < 8; ++k) {
                    __m256 e = c2_expf_avx2(_mm256_xor_ps(gv[k], neg));
                    __m256 sig = _mm256_div_ps(gv[k], _mm256_add_ps(one, e));
                    __m256 prod = _mm256_mul_ps(sig, uv[k]);
                    _mm256_storeu_ps(dst + k * 8, _mm256_and_ps(prod, abs_mask));
                }
            }
        } else {
            for (uint32_t t = start; t < end; ++t) {
                if (t + 2u < n_tiles) {
                    LILA_PREFETCH(skg->data + (size_t)(t + 2u) * skg->tile_bytes);
                    LILA_PREFETCH(sku->data + (size_t)(t + 2u) * sku->tile_bytes);
                }
                __m256 gv = c2_score_2bit_tile_avx2(skg, qs, t);
                __m256 uv = c2_score_2bit_tile_avx2(sku, qs, t);
                __m256 e = c2_expf_avx2(_mm256_xor_ps(gv, neg));
                __m256 sig = _mm256_div_ps(gv, _mm256_add_ps(one, e));
                __m256 prod = _mm256_mul_ps(sig, uv);
                _mm256_storeu_ps(ctx->joint_scores + (size_t)t * 8u, _mm256_and_ps(prod, abs_mask));
            }
        }
    }
}

/* Sparse row-wise exact gate+up execution for winning channels active_cols[0..n_active-1] */
typedef struct {
    const uint8_t *w_gate;
    const uint8_t *w_up;
    const LilaQ8_64Block *qx64;
    const LilaQ8KBlock *qx;
    size_t row_bytes;
    int blocks_per_row;
    uint32_t quant_type;
    const uint32_t *active_cols;
    int n_active;
    float *ffn_act; /* [3584] */
    _Alignas(64) atomic_int next_idx;
} C2SparseGateUpCtx;

static void c2_sparse_gate_up_worker(int tid, int n_threads, void *vctx) {
    (void)tid; (void)n_threads;
    C2SparseGateUpCtx *ctx = (C2SparseGateUpCtx *)vctx;
    int total = ctx->n_active;
    int chunk = 32;
    size_t rb = ctx->row_bytes;
    int is_q4r = (ctx->quant_type == ASI_QUANT_Q4_REPACK);

    for (;;) {
        int start = atomic_fetch_add_explicit(&ctx->next_idx, chunk, memory_order_relaxed);
        if (start >= total) break;
        int end = start + chunk;
        if (end > total) end = total;
        for (int i = start; i < end; ++i) {
            uint32_t c = ctx->active_cols[i];
            if (i + 2 < end) {
                uint32_t cn = ctx->active_cols[i + 2];
                asi_prefetch_row(ctx->w_gate + (size_t)cn * rb, rb);
                asi_prefetch_row(ctx->w_up + (size_t)cn * rb, rb);
            }
            const uint8_t *rg = ctx->w_gate + (size_t)c * rb;
            const uint8_t *ru = ctx->w_up + (size_t)c * rb;
            float g = 0.0f, u = 0.0f;
            if (is_q4r) {
                q4_repack_dot2_q8_64_avx2(rg, ru, ctx->qx64, ctx->blocks_per_row, &g, &u);
            } else {
                q6k_dot2_q8k_avx2(rg, ru, ctx->qx, ctx->blocks_per_row, &g, &u);
            }
            ctx->ffn_act[c] = fast_silu(g) * u;
        }
    }
}

/* Sparse row-wise exact up-only execution (for Gate-only pre-skip baseline) */
typedef struct {
    const uint8_t *w_up;
    const LilaQ8_64Block *qx64;
    const LilaQ8KBlock *qx;
    size_t row_bytes;
    int blocks_per_row;
    uint32_t quant_type;
    const uint32_t *active_cols;
    int n_active;
    const float *gate_out;
    float *ffn_act;
    _Alignas(64) atomic_int next_idx;
} C2SparseUpOnlyCtx;

static void c2_sparse_up_only_worker(int tid, int n_threads, void *vctx) {
    (void)tid; (void)n_threads;
    C2SparseUpOnlyCtx *ctx = (C2SparseUpOnlyCtx *)vctx;
    int total = ctx->n_active;
    int chunk = 32;
    size_t rb = ctx->row_bytes;
    int is_q4r = (ctx->quant_type == ASI_QUANT_Q4_REPACK);

    for (;;) {
        int start = atomic_fetch_add_explicit(&ctx->next_idx, chunk, memory_order_relaxed);
        if (start >= total) break;
        int end = start + chunk;
        if (end > total) end = total;
        int i = start;
        for (; i + 1 < end; i += 2) {
            uint32_t c0 = ctx->active_cols[i], c1 = ctx->active_cols[i + 1];
            if (i + 3 < end) {
                asi_prefetch_row(ctx->w_up + (size_t)ctx->active_cols[i + 2] * rb, rb);
                asi_prefetch_row(ctx->w_up + (size_t)ctx->active_cols[i + 3] * rb, rb);
            }
            float u0 = 0.0f, u1 = 0.0f;
            if (is_q4r) q4_repack_dot2_q8_64_avx2(ctx->w_up + (size_t)c0 * rb, ctx->w_up + (size_t)c1 * rb, ctx->qx64, ctx->blocks_per_row, &u0, &u1);
            else q6k_dot2_q8k_avx2(ctx->w_up + (size_t)c0 * rb, ctx->w_up + (size_t)c1 * rb, ctx->qx, ctx->blocks_per_row, &u0, &u1);
            ctx->ffn_act[c0] = fast_silu(ctx->gate_out[c0]) * u0;
            ctx->ffn_act[c1] = fast_silu(ctx->gate_out[c1]) * u1;
        }
        for (; i < end; ++i) {
            uint32_t c = ctx->active_cols[i];
            float u = is_q4r ? q4_repack_dot_q8_64_simd(ctx->w_up + (size_t)c * rb, ctx->qx64, ctx->blocks_per_row)
                             : q6k_dot_q8k_simd(ctx->w_up + (size_t)c * rb, ctx->qx, ctx->blocks_per_row);
            ctx->ffn_act[c] = fast_silu(ctx->gate_out[c]) * u;
        }
    }
}

/* ───────────────────── Model Container ───────────────────── */

typedef struct {
    int is_full;
    const AsiV2TensorEntry *attn_norm, *post_attn_norm;
    const AsiV2TensorEntry *ffn_gate, *ffn_up, *ffn_down;
    const AsiV2TensorEntry *attn_qkv, *attn_gate, *ssm_a, *ssm_alpha, *ssm_beta, *ssm_conv1d, *ssm_dt_bias, *ssm_norm, *ssm_out;
    const AsiV2TensorEntry *attn_q, *attn_k, *attn_v, *attn_q_norm, *attn_k_norm, *attn_output;
    float *conv_state, *ssm_state;
    uint16_t *k_cache, *v_cache;
} C2Layer;

typedef struct {
    AsiV2Cartridge cart;
    AsiThreadPool *pool;
    uint32_t n_threads, max_ctx;
    const AsiV2TensorEntry *token_embd, *output_norm, *output_weight;
    C2Layer *layers;
    float *x, *x_norm, *qkv, *z, *qg, *k, *v, *attn_out, *proj_out, *ffn_gate, *ffn_up, *alpha, *beta, *logits;
    float *thread_scores_blk, *rope_inv_freq;
    size_t thread_scores_cap;
    LilaLhcIndex *lhc_idx;
    LilaLhcWorkspace *lhc_ws;
} C2Model;

static const AsiV2TensorEntry *must_t(const AsiV2Cartridge *c, const char *name) {
    const AsiV2TensorEntry *t = asi_v2_find_tensor(c, name);
    if (!t) { fprintf(stderr, "Missing tensor %s\n", name); exit(1); }
    return t;
}

static void c2_model_init(C2Model *m, const char *path, uint32_t n_threads, uint32_t max_ctx) {
    memset(m, 0, sizeof(*m));
    char err[256] = {0};
    if (asi_v2_open(path, &m->cart, err, sizeof(err)) != 0) {
        fprintf(stderr, "asi_v2_open(%s) failed: %s\n", path, err);
        exit(1);
    }
    m->n_threads = n_threads;
    m->max_ctx = max_ctx;
    m->pool = asi_pool_create((int)n_threads);
    const AsiV2ModelConfig *c = &m->cart.config;
    m->token_embd = must_t(&m->cart, "token_embd.weight");
    m->output_norm = must_t(&m->cart, "output_norm.weight");
    m->output_weight = asi_v2_find_tensor(&m->cart, "output.weight");
    m->layers = (C2Layer *)calloc(c->n_layers, sizeof(C2Layer));

    uint32_t qkv_dim = c->ssm_inner_size * 3;
    m->x = (float *)asi_aligned_alloc(64, c->hidden_size * sizeof(float));
    m->x_norm = (float *)asi_aligned_alloc(64, c->hidden_size * sizeof(float));
    m->qkv = (float *)asi_aligned_alloc(64, qkv_dim * sizeof(float));
    m->z = (float *)asi_aligned_alloc(64, c->ssm_inner_size * sizeof(float));
    m->qg = (float *)asi_aligned_alloc(64, (size_t)c->n_heads * 2 * c->head_dim * sizeof(float));
    m->k = (float *)asi_aligned_alloc(64, (size_t)c->n_kv_heads * c->head_dim * sizeof(float));
    m->v = (float *)asi_aligned_alloc(64, (size_t)c->n_kv_heads * c->head_dim * sizeof(float));
    size_t ao = (size_t)c->n_heads * c->head_dim;
    if (c->ssm_inner_size > ao) ao = c->ssm_inner_size;
    m->attn_out = (float *)asi_aligned_alloc(64, ao * sizeof(float));
    m->proj_out = (float *)asi_aligned_alloc(64, c->hidden_size * sizeof(float));
    m->ffn_gate = (float *)asi_aligned_alloc(64, c->intermediate_size * sizeof(float));
    m->ffn_up = (float *)asi_aligned_alloc(64, c->intermediate_size * sizeof(float));
    m->alpha = (float *)asi_aligned_alloc(64, c->ssm_time_step_rank * sizeof(float));
    m->beta = (float *)asi_aligned_alloc(64, c->ssm_time_step_rank * sizeof(float));
    m->logits = (float *)asi_aligned_alloc(64, c->vocab_size * sizeof(float));
    m->thread_scores_cap = (size_t)8 * max_ctx;
    m->thread_scores_blk = (float *)calloc(n_threads * m->thread_scores_cap, sizeof(float));
    uint32_t half = c->rope_dim / 2;
    m->rope_inv_freq = (float *)malloc(half * sizeof(float));
    for (uint32_t i = 0; i < half; ++i)
        m->rope_inv_freq[i] = 1.0f / powf(c->rope_theta, (float)(2 * i) / (float)c->rope_dim);

    char nm[64];
    for (uint32_t i = 0; i < c->n_layers; ++i) {
        C2Layer *lw = &m->layers[i];
        lw->is_full = ((i + 1) % c->full_attention_interval == 0);
        snprintf(nm, sizeof(nm), "blk.%u.attn_norm.weight", i); lw->attn_norm = must_t(&m->cart, nm);
        snprintf(nm, sizeof(nm), "blk.%u.post_attention_norm.weight", i); lw->post_attn_norm = must_t(&m->cart, nm);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate.weight", i); lw->ffn_gate = must_t(&m->cart, nm);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_up.weight", i); lw->ffn_up = must_t(&m->cart, nm);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_down.weight", i); lw->ffn_down = must_t(&m->cart, nm);
        if (!lw->is_full) {
            snprintf(nm, sizeof(nm), "blk.%u.attn_qkv.weight", i); lw->attn_qkv = must_t(&m->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.attn_gate.weight", i); lw->attn_gate = must_t(&m->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_a", i); lw->ssm_a = must_t(&m->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_alpha.weight", i); lw->ssm_alpha = must_t(&m->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_beta.weight", i); lw->ssm_beta = must_t(&m->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_conv1d.weight", i); lw->ssm_conv1d = must_t(&m->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_dt.bias", i); lw->ssm_dt_bias = must_t(&m->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_norm.weight", i); lw->ssm_norm = must_t(&m->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_out.weight", i); lw->ssm_out = must_t(&m->cart, nm);
            lw->conv_state = (float *)calloc((size_t)(c->ssm_conv_kernel - 1) * qkv_dim, sizeof(float));
            lw->ssm_state = (float *)calloc((size_t)c->ssm_group_count * c->ssm_state_size * (c->ssm_inner_size / c->ssm_group_count), sizeof(float));
        } else {
            snprintf(nm, sizeof(nm), "blk.%u.attn_q.weight", i); lw->attn_q = must_t(&m->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.attn_k.weight", i); lw->attn_k = must_t(&m->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.attn_v.weight", i); lw->attn_v = must_t(&m->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.attn_q_norm.weight", i); lw->attn_q_norm = must_t(&m->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.attn_k_norm.weight", i); lw->attn_k_norm = must_t(&m->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.attn_output.weight", i); lw->attn_output = must_t(&m->cart, nm);
            lw->k_cache = (uint16_t *)calloc((size_t)max_ctx * c->n_kv_heads * c->head_dim, sizeof(uint16_t));
            lw->v_cache = (uint16_t *)calloc((size_t)max_ctx * c->n_kv_heads * c->head_dim, sizeof(uint16_t));
        }
    }

    const AsiV2TensorEntry *lm = m->output_weight ? m->output_weight : m->token_embd;
    int lm_rep = (lm->layout_flags & ASI_TENSOR_LAYOUT_AVX2_REPACK) ? 1 : 0;
    const AsiV2SectionEntry *sv = asi_v2_find_section(&m->cart, ASI_SEC_SIEVE_SKETCH);
    if (sv && m->cart.base) {
        m->lhc_idx = lila_lhc_from_serialized(LILA_LHC_MODE_1BIT_1024, m->cart.base + sv->offset, (size_t)sv->size,
                                              lm->quant_type, lm_rep, c->vocab_size, c->hidden_size);
    }
    if (!m->lhc_idx) {
        asi_pool_begin(m->pool);
        m->lhc_idx = lila_lhc_build_quant_pool(LILA_LHC_MODE_1BIT_1024, tensor_data(&m->cart, lm),
                                               lm->quant_type, lm_rep, c->vocab_size, c->hidden_size,
                                               (const float *)tensor_data(&m->cart, m->output_norm),
                                               lhc_asi_dispatch, m->pool);
        asi_pool_end(m->pool);
    }
    m->lhc_ws = lila_lhc_workspace_create(c->vocab_size, 2048u, n_threads, 4u);
}

static void c2_model_reset_state(C2Model *m) {
    const AsiV2ModelConfig *c = &m->cart.config;
    uint32_t qkv_dim = c->ssm_inner_size * 3;
    for (uint32_t i = 0; i < c->n_layers; ++i) {
        C2Layer *lw = &m->layers[i];
        if (!lw->is_full) {
            memset(lw->conv_state, 0, (size_t)(c->ssm_conv_kernel - 1) * qkv_dim * sizeof(float));
            memset(lw->ssm_state, 0, (size_t)c->ssm_group_count * c->ssm_state_size * (c->ssm_inner_size / c->ssm_group_count) * sizeof(float));
        } else {
            memset(lw->k_cache, 0, (size_t)m->max_ctx * c->n_kv_heads * c->head_dim * sizeof(uint16_t));
            memset(lw->v_cache, 0, (size_t)m->max_ctx * c->n_kv_heads * c->head_dim * sizeof(uint16_t));
        }
    }
}

static void c2_model_free(C2Model *m) {
    const AsiV2ModelConfig *c = &m->cart.config;
    if (m->lhc_ws) lila_lhc_workspace_free(m->lhc_ws);
    if (m->lhc_idx) lila_lhc_free(m->lhc_idx);
    if (m->layers) {
        for (uint32_t i = 0; i < c->n_layers; ++i) {
            free(m->layers[i].conv_state); free(m->layers[i].ssm_state);
            free(m->layers[i].k_cache); free(m->layers[i].v_cache);
        }
        free(m->layers);
    }
    asi_aligned_free(m->x); asi_aligned_free(m->x_norm); asi_aligned_free(m->qkv);
    asi_aligned_free(m->z); asi_aligned_free(m->qg); asi_aligned_free(m->k); asi_aligned_free(m->v);
    asi_aligned_free(m->attn_out); asi_aligned_free(m->proj_out);
    asi_aligned_free(m->ffn_gate); asi_aligned_free(m->ffn_up);
    asi_aligned_free(m->alpha); asi_aligned_free(m->beta); asi_aligned_free(m->logits);
    free(m->thread_scores_blk); free(m->rope_inv_freq);
    asi_pool_destroy(m->pool);
    asi_v2_close(&m->cart);
}

/* ───────────────────── FFN Strategy Execution ───────────────────── */

typedef enum {
    STRAT_DENSE = 0,
    STRAT_GATE_ONLY = 1,
    STRAT_DOWN_ONLY = 2,
    STRAT_JOINT_1BIT_PLAIN = 3,
    STRAT_JOINT_2BIT_PLAIN = 4,
    STRAT_JOINT_1BIT_FWHT = 5,
    STRAT_JOINT_2BIT_FWHT = 6
} C2Strategy;

static const char *strat_name(C2Strategy s) {
    switch (s) {
        case STRAT_DENSE: return "Dense 100%";
        case STRAT_GATE_ONLY: return "Gate-only";
        case STRAT_DOWN_ONLY: return "Down-only (fast)";
        case STRAT_JOINT_1BIT_PLAIN: return "Joint 1b Plain";
        case STRAT_JOINT_2BIT_PLAIN: return "Joint 2b Plain";
        case STRAT_JOINT_1BIT_FWHT: return "Joint 1b FWHT";
        case STRAT_JOINT_2BIT_FWHT: return "Joint 2b FWHT";
    }
    return "?";
}

typedef struct {
    C2MatrixSketch gate[C2_LAYERS];
    C2MatrixSketch up[C2_LAYERS];
    size_t total_bytes;
    double build_ms;
} C2ModelSketches;

static void build_all_layer_sketches(C2Model *m, C2ModelSketches *out, int bits, int use_hadamard) {
    memset(out, 0, sizeof(*out));
    double t0 = now_ns_d();
    for (int l = 0; l < C2_LAYERS; ++l) {
        const AsiV2TensorEntry *tg = m->layers[l].ffn_gate;
        const AsiV2TensorEntry *tu = m->layers[l].ffn_up;
        c2_build_matrix_sketch(&out->gate[l], tensor_data(&m->cart, tg), tg->quant_type, C2_I, C2_H, bits, use_hadamard);
        c2_build_matrix_sketch(&out->up[l], tensor_data(&m->cart, tu), tu->quant_type, C2_I, C2_H, bits, use_hadamard);
        out->total_bytes += out->gate[l].total_bytes + out->up[l].total_bytes;
    }
    out->build_ms = (now_ns_d() - t0) * 1e-6;
}

static void free_all_layer_sketches(C2ModelSketches *sk) {
    for (int l = 0; l < C2_LAYERS; ++l) {
        c2_free_matrix_sketch(&sk->gate[l]);
        c2_free_matrix_sketch(&sk->up[l]);
    }
}

typedef struct {
    double sketch_ms;
    double gu_ms;
    double down_ms;
    double total_ms;
    size_t bytes_read;
} FfnTimings;

/* Executes one layer's FFN in-place (x_norm -> proj_out) using the chosen strategy */
static void exec_ffn_layer(C2Model *m, int layer, const float *x_norm, float *proj_out,
                           float *ffn_act_out, uint32_t *selected_out, int *n_selected_out,
                           C2Strategy strat, float keep_p, const C2ModelSketches *sk,
                           FfnTimings *tim) {
    const C2Layer *lw = &m->layers[layer];
    const AsiV2Cartridge *cart = &m->cart;
    uint32_t quant_type = lw->ffn_gate->quant_type;
    int is_q4r = (quant_type == ASI_QUANT_Q4_REPACK);
    size_t rb_gu = lila_quant_row_bytes(quant_type, C2_H, 0);
    size_t rb_down_col = is_q4r ? lila_quant_row_bytes(quant_type, C2_H, 0) : 0;
    size_t bytes_down_full = lw->ffn_down->data_size;

    double t_start = now_ns_d();
    double t_sk = 0.0, t_gu = 0.0, t_dn = 0.0;
    size_t bytes_read = 0;

    if (strat == STRAT_DENSE || keep_p >= 0.999f) {
        double t0 = now_ns_d();
        const AsiV2TensorEntry *fts[2] = {lw->ffn_gate, lw->ffn_up};
        float *fouts[2] = {m->ffn_gate, m->ffn_up};
        dispatch_fused_matvec(m->pool, cart, fts, fouts, 2, x_norm, C2_H, 1);
        t_gu = (now_ns_d() - t0) * 1e-6;

        double t1 = now_ns_d();
        dispatch_single_matvec(m->pool, cart, lw->ffn_down, proj_out, m->ffn_gate, 1.0f, 128);
        t_dn = (now_ns_d() - t1) * 1e-6;

        if (ffn_act_out) memcpy(ffn_act_out, m->ffn_gate, C2_I * sizeof(float));
        if (selected_out) {
            for (uint32_t i = 0; i < C2_I; ++i) selected_out[i] = i;
        }
        if (n_selected_out) *n_selected_out = C2_I;
        bytes_read = lw->ffn_gate->data_size + lw->ffn_up->data_size + bytes_down_full;
    } else if (strat == STRAT_DOWN_ONLY) {
        double t0 = now_ns_d();
        const AsiV2TensorEntry *fts[2] = {lw->ffn_gate, lw->ffn_up};
        float *fouts[2] = {m->ffn_gate, m->ffn_up};
        dispatch_fused_matvec(m->pool, cart, fts, fouts, 2, x_norm, C2_H, 1);
        t_gu = (now_ns_d() - t0) * 1e-6;

        double t1 = now_ns_d();
        uint32_t active_buf[C2_I];
        int k = asi_select_topk_abs_cols(m->ffn_gate, C2_I, keep_p, active_buf, C2_I);
        if (is_q4r) {
            AsiQ4ColMajorCtx dctx = {tensor_data(cart, lw->ffn_down), m->ffn_gate, proj_out, C2_H, C2_I, active_buf, k, 128, ATOMIC_VAR_INIT(0)};
            asi_pool_run(m->pool, asi_q4_col_major_worker, &dctx);
            bytes_read = lw->ffn_gate->data_size + lw->ffn_up->data_size + (size_t)k * rb_down_col;
        } else {
            memset(m->ffn_up, 0, C2_I * sizeof(float));
            for (int i = 0; i < k; ++i) m->ffn_up[active_buf[i]] = m->ffn_gate[active_buf[i]];
            dispatch_single_matvec(m->pool, cart, lw->ffn_down, proj_out, m->ffn_up, 1.0f, 128);
            bytes_read = lw->ffn_gate->data_size + lw->ffn_up->data_size + bytes_down_full;
        }
        t_dn = (now_ns_d() - t1) * 1e-6;
        if (selected_out) memcpy(selected_out, active_buf, (size_t)k * sizeof(uint32_t));
        if (n_selected_out) *n_selected_out = k;
        if (ffn_act_out) memcpy(ffn_act_out, m->ffn_gate, C2_I * sizeof(float));
    } else if (strat == STRAT_GATE_ONLY) {
        double t0 = now_ns_d();
        dispatch_single_matvec(m->pool, cart, lw->ffn_gate, m->ffn_gate, x_norm, 1.0f, 64);
        _Alignas(32) float silu_abs[C2_I];
        for (int i = 0; i < C2_I; ++i) silu_abs[i] = fabsf(fast_silu(m->ffn_gate[i]));
        uint32_t active_buf[C2_I];
        int k = asi_select_topk_abs_cols(silu_abs, C2_I, keep_p, active_buf, C2_I);

        memset(m->ffn_up, 0, C2_I * sizeof(float));
        LilaQ8_64Block qx64[16];
        LilaQ8KBlock qx[4];
        if (is_q4r) quantize_vec_q8_64(qx64, x_norm, C2_H);
        else quantize_vec_q8k(qx, x_norm, C2_H);
        C2SparseUpOnlyCtx uctx = {
            tensor_data(cart, lw->ffn_up), qx64, qx, rb_gu,
            is_q4r ? (C2_H / Q4_REPACK_GROUP_SIZE) : (C2_H / QK_K),
            quant_type, active_buf, k, m->ffn_gate, m->ffn_up, ATOMIC_VAR_INIT(0)
        };
        asi_pool_run(m->pool, c2_sparse_up_only_worker, &uctx);
        t_gu = (now_ns_d() - t0) * 1e-6;

        double t1 = now_ns_d();
        if (is_q4r) {
            AsiQ4ColMajorCtx dctx = {tensor_data(cart, lw->ffn_down), m->ffn_up, proj_out, C2_H, C2_I, active_buf, k, 128, ATOMIC_VAR_INIT(0)};
            asi_pool_run(m->pool, asi_q4_col_major_worker, &dctx);
            bytes_read = lw->ffn_gate->data_size + (size_t)k * rb_gu + (size_t)k * rb_down_col;
        } else {
            dispatch_single_matvec(m->pool, cart, lw->ffn_down, proj_out, m->ffn_up, 1.0f, 128);
            bytes_read = lw->ffn_gate->data_size + (size_t)k * rb_gu + bytes_down_full;
        }
        t_dn = (now_ns_d() - t1) * 1e-6;
        if (selected_out) memcpy(selected_out, active_buf, (size_t)k * sizeof(uint32_t));
        if (n_selected_out) *n_selected_out = k;
        if (ffn_act_out) memcpy(ffn_act_out, m->ffn_up, C2_I * sizeof(float));
    } else {
        /* Joint 1-bit or 2-bit sketch pre-skip */
        double t0 = now_ns_d();
        const C2MatrixSketch *skg = &sk->gate[layer];
        const C2MatrixSketch *sku = &sk->up[layer];
        C2QueryState qs;
        c2_build_query_state(&qs, x_norm, skg->bits, skg->use_hadamard);
        _Alignas(32) float joint_scores[C2_I];
        C2JointSketchCtx sctx = {skg, sku, &qs, joint_scores, ATOMIC_VAR_INIT(0)};
        asi_pool_run(m->pool, c2_joint_sketch_worker, &sctx);
        uint32_t active_buf[C2_I];
        int k = asi_select_topk_abs_cols(joint_scores, C2_I, keep_p, active_buf, C2_I);
        t_sk = (now_ns_d() - t0) * 1e-6;

        double t1 = now_ns_d();
        if (!is_q4r) memset(m->ffn_up, 0, C2_I * sizeof(float));
        LilaQ8_64Block qx64[16];
        LilaQ8KBlock qx[4];
        if (is_q4r) quantize_vec_q8_64(qx64, x_norm, C2_H);
        else quantize_vec_q8k(qx, x_norm, C2_H);
        C2SparseGateUpCtx gctx = {
            tensor_data(cart, lw->ffn_gate), tensor_data(cart, lw->ffn_up),
            qx64, qx, rb_gu, is_q4r ? (C2_H / Q4_REPACK_GROUP_SIZE) : (C2_H / QK_K),
            quant_type, active_buf, k, m->ffn_up, ATOMIC_VAR_INIT(0)
        };
        asi_pool_run(m->pool, c2_sparse_gate_up_worker, &gctx);
        t_gu = (now_ns_d() - t1) * 1e-6;

        double t2 = now_ns_d();
        if (is_q4r) {
            AsiQ4ColMajorCtx dctx = {tensor_data(cart, lw->ffn_down), m->ffn_up, proj_out, C2_H, C2_I, active_buf, k, 128, ATOMIC_VAR_INIT(0)};
            asi_pool_run(m->pool, asi_q4_col_major_worker, &dctx);
            bytes_read = skg->total_bytes + sku->total_bytes + (size_t)k * (2u * rb_gu + rb_down_col);
        } else {
            dispatch_single_matvec(m->pool, cart, lw->ffn_down, proj_out, m->ffn_up, 1.0f, 128);
            bytes_read = skg->total_bytes + sku->total_bytes + (size_t)k * (2u * rb_gu) + bytes_down_full;
        }
        t_dn = (now_ns_d() - t2) * 1e-6;
        if (selected_out) memcpy(selected_out, active_buf, (size_t)k * sizeof(uint32_t));
        if (n_selected_out) *n_selected_out = k;
        if (ffn_act_out) memcpy(ffn_act_out, m->ffn_up, C2_I * sizeof(float));
    }

    if (tim) {
        tim->sketch_ms += t_sk;
        tim->gu_ms += t_gu;
        tim->down_ms += t_dn;
        tim->total_ms += (now_ns_d() - t_start) * 1e-6;
        tim->bytes_read += bytes_read;
    }
}

/* Full 24-layer token forward pass with configurable FFN strategy & optional capture */
static int32_t run_one_token_c2(C2Model *m, int32_t token_id, uint32_t pos,
                                C2Strategy strat, float keep_p, const C2ModelSketches *sk,
                                float *cap_xnorm_24x1024, float *cap_ffnout_24x1024, float *cap_ffnact_24x3584) {
    const AsiV2Cartridge *cart = &m->cart;
    const AsiV2ModelConfig *c = &cart->config;
    size_t emb_rb = lila_quant_row_bytes(m->token_embd->quant_type, (int)c->hidden_size, 0);
    lila_dequant_row(m->x, tensor_data(cart, m->token_embd) + (size_t)token_id * emb_rb,
                     (int)c->hidden_size, m->token_embd->quant_type, 0);
    asi_pool_begin(m->pool);

    for (uint32_t l = 0; l < c->n_layers; ++l) {
        C2Layer *lw = &m->layers[l];
        rmsnorm(m->x_norm, m->x, (const float *)tensor_data(cart, lw->attn_norm), c->hidden_size, c->rms_norm_eps);

        if (!lw->is_full) {
            const AsiV2TensorEntry *ts[4] = {lw->attn_qkv, lw->attn_gate, lw->ssm_alpha, lw->ssm_beta};
            float *outs[4] = {m->qkv, m->z, m->alpha, m->beta};
            dispatch_fused_matvec(m->pool, cart, ts, outs, 4, m->x_norm, (int)c->hidden_size, 0);

            AsiConv1dCtx cctx = {lw->conv_state, (const float *)tensor_data(cart, lw->ssm_conv1d), m->qkv,
                                 c->ssm_inner_size * 3, c->ssm_conv_kernel, c->ssm_time_step_rank};
            asi_pool_run(m->pool, asi_conv1d_worker, &cctx);

            uint32_t n_h = c->ssm_group_count, kd = c->ssm_state_size, vd = c->ssm_inner_size / n_h;
            AsiDeltaNetCtx dctx = {lw->ssm_state, m->qkv, m->z, m->alpha, m->beta, m->attn_out,
                                   (const float *)tensor_data(cart, lw->ssm_a),
                                   (const float *)tensor_data(cart, lw->ssm_dt_bias),
                                   (const float *)tensor_data(cart, lw->ssm_norm),
                                   n_h, kd, vd, c->ssm_inner_size, 1.0f / sqrtf((float)kd), c->rms_norm_eps,
                                   ATOMIC_VAR_INIT(0)};
            asi_pool_run(m->pool, asi_deltanet_worker, &dctx);

            dispatch_single_matvec(m->pool, cart, lw->ssm_out, m->proj_out, m->attn_out, 1.0f, 128);
            for (uint32_t i = 0; i < c->hidden_size; ++i) m->x[i] += m->proj_out[i];
        } else {
            uint32_t hd = c->head_dim, n_kv = c->n_kv_heads, kv_dim = n_kv * hd;
            const AsiV2TensorEntry *ts[3] = {lw->attn_q, lw->attn_k, lw->attn_v};
            float *outs[3] = {m->qg, m->k, m->v};
            dispatch_fused_matvec(m->pool, cart, ts, outs, 3, m->x_norm, (int)c->hidden_size, 0);

            const float *kn_w = (const float *)tensor_data(cart, lw->attn_k_norm);
            for (uint32_t h = 0; h < n_kv; ++h) {
                float *kh = m->k + (size_t)h * hd;
                rmsnorm(kh, kh, kn_w, hd, c->rms_norm_eps);
                apply_rope_neox_partial(kh, c->rope_dim, pos, c->rope_theta, m->rope_inv_freq);
            }
            uint16_t *k_dst = lw->k_cache + (size_t)pos * kv_dim;
            uint16_t *v_dst = lw->v_cache + (size_t)pos * kv_dim;
            for (uint32_t kv_i = 0; kv_i + 7 < kv_dim; kv_i += 8) {
                _mm_storeu_si128((__m128i *)(k_dst + kv_i), _mm256_cvtps_ph(_mm256_loadu_ps(m->k + kv_i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                _mm_storeu_si128((__m128i *)(v_dst + kv_i), _mm256_cvtps_ph(_mm256_loadu_ps(m->v + kv_i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            }
            AsiFullAttnCtx fctx = {
                m->qg, m->attn_out, lw->k_cache, lw->v_cache,
                (const float *)tensor_data(cart, lw->attn_q_norm), m->rope_inv_freq,
                m->thread_scores_blk, m->thread_scores_cap,
                pos, c->n_heads, c->n_heads / n_kv, hd, c->n_heads * 2u * hd, kv_dim,
                c->rope_dim, c->rope_theta, c->rms_norm_eps, 1.0f / sqrtf((float)hd),
                ATOMIC_VAR_INIT(0)
            };
            asi_pool_run(m->pool, asi_full_attn_worker, &fctx);

            dispatch_single_matvec(m->pool, cart, lw->attn_output, m->proj_out, m->attn_out, 1.0f, 128);
            for (uint32_t i = 0; i < c->hidden_size; ++i) m->x[i] += m->proj_out[i];
        }

        rmsnorm(m->x_norm, m->x, (const float *)tensor_data(cart, lw->post_attn_norm), c->hidden_size, c->rms_norm_eps);
        if (cap_xnorm_24x1024) memcpy(cap_xnorm_24x1024 + (size_t)l * C2_H, m->x_norm, C2_H * sizeof(float));

        exec_ffn_layer(m, (int)l, m->x_norm, m->proj_out,
                       cap_ffnact_24x3584 ? (cap_ffnact_24x3584 + (size_t)l * C2_I) : NULL,
                       NULL, NULL, strat, keep_p, sk, NULL);
        if (cap_ffnout_24x1024) memcpy(cap_ffnout_24x1024 + (size_t)l * C2_H, m->proj_out, C2_H * sizeof(float));

        for (uint32_t i = 0; i < c->hidden_size; ++i) m->x[i] += m->proj_out[i];
    }

    rmsnorm(m->x_norm, m->x, (const float *)tensor_data(cart, m->output_norm), c->hidden_size, c->rms_norm_eps);
    const AsiV2TensorEntry *lm = m->output_weight ? m->output_weight : m->token_embd;
    lila_lhc_forward_pool(m->lhc_idx, m->lhc_ws, lhc_asi_dispatch, m->pool,
                          tensor_data(cart, lm), m->x_norm, m->logits, 0);
    asi_pool_end(m->pool);

    int32_t best = 0;
    float best_v = m->logits[0];
    for (uint32_t i = 1; i < c->vocab_size; ++i) {
        if (m->logits[i] > best_v) { best_v = m->logits[i]; best = (int32_t)i; }
    }
    return best;
}

/* ───────────────────── Prompt Tokenization & Evaluation ───────────────────── */

static int tokenize_real_prompt(const char *asi_path, int32_t *out_ids, uint32_t max_ids) {
    char err[256] = {0};
    LilaAsiModel *am = lila_asi_open(asi_path, err, sizeof(err));
    if (!am) { fprintf(stderr, "lila_asi_open failed: %s\n", err); exit(1); }
    LilaAsiTokenizer *tok = lila_asi_tok_create(am);
    if (!tok) { fprintf(stderr, "lila_asi_tok_create failed\n"); exit(1); }
    const char *prompt =
        "In modern computer architecture, memory bandwidth often bottlenecks single-token autoregressive decoding on consumer CPUs. "
        "Sparse mixture and sketching methods aim to skip low-energy channels before loading full quantized weights from DRAM. "
        "By predicting the joint SwiGLU activation magnitude, we can avoid wasted memory traffic across all twenty-four transformer layers.";
    int32_t n = lila_asi_tok_encode(tok, prompt, strlen(prompt), 0, out_ids, max_ids);
    lila_asi_tok_free(tok);
    lila_asi_close(am);
    return n;
}

static void run_model_experiment(const char *label, const char *asi_path, const int32_t *prompt_ids, int n_prompt, uint32_t n_threads, int mode_flags) {
    /* mode_flags: bit 0 = timing, bit 1 = quality (default 3 = both) */
    const int do_timing  = (mode_flags & 1) != 0;
    const int do_quality = (mode_flags & 2) != 0;
    printf("\n=========================================================================================================\n");
    printf("MODEL: %s (%s) | threads=%u | mode=%s\n", label, asi_path, n_threads,
           (do_timing && do_quality) ? "full" : (do_timing ? "timing" : "quality"));
    printf("=========================================================================================================\n");

    C2Model m;
    c2_model_init(&m, asi_path, n_threads, 128);
    const uint32_t V = m.cart.config.vocab_size;
    const AsiV2TensorEntry *l0g = m.layers[0].ffn_gate;
    const AsiV2TensorEntry *l0d = m.layers[0].ffn_down;
    printf("Tensors L0: gate quant=%u col_major=%d (%zu B), down quant=%u col_major=%d (%zu B)\n",
           l0g->quant_type, !!(l0g->layout_flags & ASI_TENSOR_LAYOUT_COL_MAJOR), (size_t)l0g->data_size,
           l0d->quant_type, !!(l0d->layout_flags & ASI_TENSOR_LAYOUT_COL_MAJOR), (size_t)l0d->data_size);

    /* 1. Build all 4 sketch variants and report footprint + build time */
    C2ModelSketches sk_1b_plain, sk_2b_plain, sk_1b_fwht, sk_2b_fwht;
    build_all_layer_sketches(&m, &sk_1b_plain, 1, 0);
    build_all_layer_sketches(&m, &sk_2b_plain, 2, 0);
    build_all_layer_sketches(&m, &sk_1b_fwht,  1, 1);
    build_all_layer_sketches(&m, &sk_2b_fwht,  2, 1);

    printf("\n[Sketch Footprint & Build Time (24 layers x gate+up = 48 x 3584 x 1024)]\n");
    printf("  1-bit Plain (128+2 B/row): %6.2f MiB (%zu B) | build = %.2f ms\n",
           (double)sk_1b_plain.total_bytes / (1024.0 * 1024.0), sk_1b_plain.total_bytes, sk_1b_plain.build_ms);
    printf("  2-bit Plain (256+2 B/row): %6.2f MiB (%zu B) | build = %.2f ms\n",
           (double)sk_2b_plain.total_bytes / (1024.0 * 1024.0), sk_2b_plain.total_bytes, sk_2b_plain.build_ms);
    printf("  1-bit FWHT  (128+2 B/row): %6.2f MiB (%zu B) | build = %.2f ms\n",
           (double)sk_1b_fwht.total_bytes / (1024.0 * 1024.0), sk_1b_fwht.total_bytes, sk_1b_fwht.build_ms);
    printf("  2-bit FWHT  (256+2 B/row): %6.2f MiB (%zu B) | build = %.2f ms\n",
           (double)sk_2b_fwht.total_bytes / (1024.0 * 1024.0), sk_2b_fwht.total_bytes, sk_2b_fwht.build_ms);

    /* 2. Capture real 24-layer FFN inputs & dense ground truth across C2_N_POS=24 decode positions */
    float *cap_xnorm  = (float *)malloc((size_t)C2_N_POS * C2_LAYERS * C2_H * sizeof(float));
    float *cap_ffnout = (float *)malloc((size_t)C2_N_POS * C2_LAYERS * C2_H * sizeof(float));
    float *cap_ffnact = (float *)malloc((size_t)C2_N_POS * C2_LAYERS * C2_I * sizeof(float));
    float *dense_logits = (float *)malloc((size_t)C2_N_POS * V * sizeof(float));
    int32_t dense_top1[C2_N_POS];

    c2_model_reset_state(&m);
    for (int p = 0; p < C2_WARMUP_POS; ++p) {
        int32_t tok = prompt_ids[p % n_prompt];
        run_one_token_c2(&m, tok, (uint32_t)p, STRAT_DENSE, 1.0f, NULL, NULL, NULL, NULL);
    }
    for (int p = 0; p < C2_N_POS; ++p) {
        int32_t tok = prompt_ids[(C2_WARMUP_POS + p) % n_prompt];
        dense_top1[p] = run_one_token_c2(&m, tok, (uint32_t)(C2_WARMUP_POS + p), STRAT_DENSE, 1.0f, NULL,
                                         cap_xnorm + (size_t)p * C2_LAYERS * C2_H,
                                         cap_ffnout + (size_t)p * C2_LAYERS * C2_H,
                                         cap_ffnact + (size_t)p * C2_LAYERS * C2_I);
        memcpy(dense_logits + (size_t)p * V, m.logits, (size_t)V * sizeof(float));
    }

    /* 3. Quality & Speed Matrix
     * Run the timed 24-layer FFN sweep FIRST (all 25 configs finish in ~12s under steady clocks
     * before long end-to-end quality passes can trigger laptop thermal throttling), then run
     * deterministic per-layer + end-to-end quality evaluations. */
    const C2Strategy strats[] = {
        STRAT_DENSE, STRAT_GATE_ONLY, STRAT_DOWN_ONLY,
        STRAT_JOINT_1BIT_PLAIN, STRAT_JOINT_2BIT_PLAIN,
        STRAT_JOINT_1BIT_FWHT, STRAT_JOINT_2BIT_FWHT
    };
    const int n_strats = (int)(sizeof(strats) / sizeof(strats[0]));
    const float keep_ps[] = {0.25f, 0.35f, 0.50f, 0.65f, 1.00f};
    const int n_ps = (int)(sizeof(keep_ps) / sizeof(keep_ps[0]));

    typedef struct {
        C2Strategy st;
        float kp;
        const C2ModelSketches *sk;
        double med_sk, med_gu, med_dn, med_tot, min_tot, max_tot;
        size_t bytes_tok;
    } C2BenchRow;
    C2BenchRow rows[32];
    memset(rows, 0, sizeof(rows));
    int n_rows = 0;

    for (int si = 0; si < n_strats; ++si) {
        C2Strategy st = strats[si];
        const C2ModelSketches *sk = NULL;
        if (st == STRAT_JOINT_1BIT_PLAIN) sk = &sk_1b_plain;
        else if (st == STRAT_JOINT_2BIT_PLAIN) sk = &sk_2b_plain;
        else if (st == STRAT_JOINT_1BIT_FWHT) sk = &sk_1b_fwht;
        else if (st == STRAT_JOINT_2BIT_FWHT) sk = &sk_2b_fwht;
        for (int pi = 0; pi < n_ps; ++pi) {
            float kp = keep_ps[pi];
            if (st == STRAT_DENSE && kp < 0.99f) continue;
            if (st != STRAT_DENSE && kp >= 0.99f) continue;
            rows[n_rows].st = st;
            rows[n_rows].kp = kp;
            rows[n_rows].sk = sk;
            n_rows++;
        }
    }

    /* Phase 3A: Timed 24-layer FFN benchmark sweep (warmup=5, runs=15) */
    if (do_timing) {
        float pred_out[C2_H];
        const int n_runs = 15;
        double run_tot[15], run_sk[15], run_gu[15], run_dn[15];
        asi_pool_begin(m.pool);
        for (int ri = 0; ri < n_rows; ++ri) {
            C2BenchRow *br = &rows[ri];
            size_t bytes_tok = 0;
            for (int w = 0; w < 5; ++w) {
                for (int l = 0; l < C2_LAYERS; ++l)
                    exec_ffn_layer(&m, l, cap_xnorm + (size_t)l * C2_H, pred_out, NULL, NULL, NULL, br->st, br->kp, br->sk, NULL);
            }
            for (int r = 0; r < n_runs; ++r) {
                FfnTimings tim = {0};
                const float *xp_base = cap_xnorm + (size_t)(r % C2_N_POS) * C2_LAYERS * C2_H;
                for (int l = 0; l < C2_LAYERS; ++l) {
                    exec_ffn_layer(&m, l, xp_base + (size_t)l * C2_H, pred_out, NULL, NULL, NULL, br->st, br->kp, br->sk, &tim);
                }
                run_tot[r] = tim.total_ms;
                run_sk[r]  = tim.sketch_ms;
                run_gu[r]  = tim.gu_ms;
                run_dn[r]  = tim.down_ms;
                bytes_tok  = tim.bytes_read;
            }
            qsort(run_tot, n_runs, sizeof(double), cmp_double);
            qsort(run_sk,  n_runs, sizeof(double), cmp_double);
            qsort(run_gu,  n_runs, sizeof(double), cmp_double);
            qsort(run_dn,  n_runs, sizeof(double), cmp_double);
            br->med_tot   = run_tot[n_runs / 2];
            br->min_tot   = run_tot[0];
            br->max_tot   = run_tot[n_runs - 1];
            br->med_sk    = run_sk[n_runs / 2];
            br->med_gu    = run_gu[n_runs / 2];
            br->med_dn    = run_dn[n_runs / 2];
            br->bytes_tok = bytes_tok;
        }
        asi_pool_end(m.pool);
    }

    printf("\n[Quality & Speed Evaluation: %d decode positions x %d layers = %d FFN evals | warmup=5, 15 timed runs]\n",
           C2_N_POS, C2_LAYERS, C2_N_POS * C2_LAYERS);
    printf("%-17s | %5s | %8s | %8s | %7s | %8s | %7s | %7s | %7s | %7s | %9s | %7s\n",
           "Strategy", "Keep", "MeanCos", "MinCos", "TopKRec", "LogitCos", "Top1Mat",
           "Sk(ms)", "GU(ms)", "Dn(ms)", "Tot(ms)", "MB/tok");
    printf("-----------------------------------------------------------------------------------------------------------------------------------------\n");

    double dense_med_ms = rows[0].med_tot;

    /* Phase 3B/3C: Deterministic quality evaluation (per-layer cosine, top-K recall, end-to-end logits) */
    for (int ri = 0; ri < n_rows; ++ri) {
        const C2BenchRow *br = &rows[ri];
        C2Strategy st = br->st;
        float kp = br->kp;
        const C2ModelSketches *sk = br->sk;

        double mean_cos = 0.0, cos_min = 0.0, mean_rec = 0.0, mean_lcos = 0.0;
        int top1_matches = 0;

        if (do_quality) {
            double cos_sum = 0.0, rec_sum = 0.0;
            cos_min = 1.0;
            uint8_t true_mask[C2_I];
            uint32_t true_top[C2_I], pred_sel[C2_I];
            float pred_out[C2_H];

            asi_pool_begin(m.pool);
            for (int p = 0; p < C2_N_POS; ++p) {
                for (int l = 0; l < C2_LAYERS; ++l) {
                    const float *xn = cap_xnorm + ((size_t)p * C2_LAYERS + l) * C2_H;
                    const float *ref_out = cap_ffnout + ((size_t)p * C2_LAYERS + l) * C2_H;
                    const float *ref_act = cap_ffnact + ((size_t)p * C2_LAYERS + l) * C2_I;

                    int n_sel = 0;
                    exec_ffn_layer(&m, l, xn, pred_out, NULL, pred_sel, &n_sel, st, kp, sk, NULL);
                    double c = cosine_sim_f32(pred_out, ref_out, C2_H);
                    cos_sum += c;
                    if (c < cos_min) cos_min = c;

                    int k_true = asi_select_topk_abs_cols(ref_act, C2_I, kp, true_top, C2_I);
                    memset(true_mask, 0, sizeof(true_mask));
                    for (int i = 0; i < k_true; ++i) true_mask[true_top[i]] = 1;
                    int hit = 0;
                    for (int i = 0; i < n_sel; ++i) hit += true_mask[pred_sel[i]];
                    rec_sum += (k_true > 0) ? ((double)hit / (double)k_true) : 1.0;
                }
            }
            asi_pool_end(m.pool);

            mean_cos = cos_sum / (double)(C2_N_POS * C2_LAYERS);
            mean_rec = rec_sum / (double)(C2_N_POS * C2_LAYERS);

            double lcos_sum = 0.0;
            if (st == STRAT_DENSE) {
                lcos_sum = (double)C2_N_POS;
                top1_matches = C2_N_POS;
            } else {
                c2_model_reset_state(&m);
                for (int p = 0; p < C2_WARMUP_POS; ++p) {
                    int32_t tok = prompt_ids[p % n_prompt];
                    run_one_token_c2(&m, tok, (uint32_t)p, st, kp, sk, NULL, NULL, NULL);
                }
                for (int p = 0; p < C2_N_POS; ++p) {
                    int32_t tok = prompt_ids[(C2_WARMUP_POS + p) % n_prompt];
                    int32_t pred_t1 = run_one_token_c2(&m, tok, (uint32_t)(C2_WARMUP_POS + p), st, kp, sk, NULL, NULL, NULL);
                    if (pred_t1 == dense_top1[p]) top1_matches++;
                    lcos_sum += cosine_sim_f32(m.logits, dense_logits + (size_t)p * V, (int)V);
                }
            }
            mean_lcos = lcos_sum / (double)C2_N_POS;
        }
        double spdup = (br->med_tot > 0.0) ? (dense_med_ms / br->med_tot) : 0.0;

        printf("%-17s | %4.0f%% | %8.5f | %8.5f | %6.2f%% | %8.5f | %2d/%-4d | %7.2f | %7.2f | %7.2f | %6.2f (%4.2fx) | %7.2f  [min=%.2f max=%.2f]\n",
               strat_name(st), kp * 100.0f, mean_cos, cos_min, mean_rec * 100.0,
               mean_lcos, top1_matches, C2_N_POS,
               br->med_sk, br->med_gu, br->med_dn,
               br->med_tot, spdup, (double)br->bytes_tok / 1e6,
               br->min_tot, br->max_tot);
        fflush(stdout);
    }

    free(cap_xnorm); free(cap_ffnout); free(cap_ffnact); free(dense_logits);
    free_all_layer_sketches(&sk_1b_plain); free_all_layer_sketches(&sk_2b_plain);
    free_all_layer_sketches(&sk_1b_fwht);  free_all_layer_sketches(&sk_2b_fwht);
    c2_model_free(&m);
}

int main(int argc, char **argv) {
    uint32_t n_threads = 2;
    int mode_flags = 3; /* bit 0 = timing, bit 1 = quality */
    if (argc >= 2 && atoi(argv[1]) > 0) n_threads = (uint32_t)atoi(argv[1]);
    if (argc >= 3) {
        if (strcmp(argv[2], "--timing-only") == 0) mode_flags = 1;
        else if (strcmp(argv[2], "--quality-only") == 0) mode_flags = 2;
    }

    const char *path_q4 = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi";
    const char *path_q6 = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi";

    char cpu_buf[128] = {0};
    asi_cpu_feature_string(cpu_buf, sizeof(cpu_buf));
    printf("Exp C2 Joint gate x up FFN Sketch | CPU: %s | threads=%u\n", cpu_buf, n_threads);

    int32_t prompt_ids[256];
    int n_prompt = tokenize_real_prompt(path_q4, prompt_ids, 256);
    printf("Tokenized real multi-sentence prompt: %d tokens (warmup=%d, eval_decode=%d)\n",
           n_prompt, C2_WARMUP_POS, C2_N_POS);

    run_model_experiment("Q4_REPACK (v26_r4)", path_q4, prompt_ids, n_prompt, n_threads, mode_flags);
    run_model_experiment("Q6_K (trained)", path_q6, prompt_ids, n_prompt, n_threads, mode_flags);
    return 0;
}
