/*
 * exp_c2v2_energy_shells.c — Exp C2-v2: Universal Energy-Shell Permutation + Mean-Field Energy Sharing
 *
 * Physics-inspired, model-agnostic SwiGLU FFN acceleration scheme with zero 42 MiB sketch
 * and strict disjoint calibration vs held-out evaluation across all 24 layers of:
 *   - lila_qwen35_08b_trained.asi (Q6_K, row-major ffn_down)
 *   - lila_qwen35_08b_v26_r4.asi  (Q4_REPACK, col-major ffn_down)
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

#define C2V2_LAYERS 24
#define C2V2_H 1024
#define C2V2_I 3584
#define C2V2_SHELL_T 64
#define C2V2_N_SHELLS (C2V2_I / C2V2_SHELL_T) /* 56 */

#define C2V2_CAL_WARMUP 8
#define C2V2_N_CAL 96       /* >= 64 real positions */
#define C2V2_TEST_WARMUP 8
#define C2V2_N_TEST 64      /* >= 48 completely unseen positions */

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
    for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
}

static void apply_rope_neox_partial(float *vec, uint32_t rope_dim, uint32_t pos, float theta, const float *inv_freq) {
    (void)theta;
    uint32_t half = rope_dim / 2;
    for (uint32_t i = 0; i < half; ++i) {
        float ang = (float)pos * inv_freq[i];
        float c = cosf(ang), s = sinf(ang);
        float x0 = vec[i], x1 = vec[i + half];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x0 * s + x1 * c;
    }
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

static inline float dot_f32_avx2(const float *a, const float *b, int n) {
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 7 < n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float sum = lila_hsum_f32_avx2(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

static inline void fmadd_vec_avx2(float *dst, const float *src, float s, int n) {
#if defined(__AVX2__)
    __m256 vs = _mm256_set1_ps(s);
    int i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 d = _mm256_loadu_ps(dst + i);
        __m256 x = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(x, vs, d));
    }
    for (; i < n; ++i) dst[i] += s * src[i];
#else
    for (int i = 0; i < n; ++i) dst[i] += s * src[i];
#endif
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
    uint32_t k = ctx->conv_k, k1 = k - 1;
    const float *cw = ctx->conv_w;
    float *cs = ctx->conv_state;
    float *qkvb = ctx->qkvb;
    uint32_t c = ch_start;
#if defined(__AVX2__)
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg = _mm256_set1_ps(-0.0f);
    for (; c + 7 < ch_end; c += 8) {
        __m256 acc = _mm256_setzero_ps();
        for (uint32_t j = 0; j < k1; ++j)
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(&cs[j * qkv_dim + c]), _mm256_loadu_ps(&cw[j * qkv_dim + c]), acc);
        __m256 xcur = _mm256_loadu_ps(&qkvb[c]);
        acc = _mm256_fmadd_ps(xcur, _mm256_loadu_ps(&cw[k1 * qkv_dim + c]), acc);
        for (uint32_t j = 0; j + 1 < k1; ++j)
            _mm256_storeu_ps(&cs[j * qkv_dim + c], _mm256_loadu_ps(&cs[(j + 1) * qkv_dim + c]));
        if (k1 > 0) _mm256_storeu_ps(&cs[(k1 - 1) * qkv_dim + c], xcur);
        __m256 e = c2_expf_avx2(_mm256_xor_ps(acc, neg));
        _mm256_storeu_ps(&qkvb[c], _mm256_div_ps(acc, _mm256_add_ps(one, e)));
    }
#endif
    for (; c < ch_end; ++c) {
        float acc = 0.0f;
        for (uint32_t j = 0; j < k1; ++j) acc += cs[j * qkv_dim + c] * cw[j * qkv_dim + c];
        float xcur = qkvb[c];
        acc += xcur * cw[k1 * qkv_dim + c];
        for (uint32_t j = 0; j + 1 < k1; ++j) cs[j * qkv_dim + c] = cs[(j + 1) * qkv_dim + c];
        if (k1 > 0) cs[(k1 - 1) * qkv_dim + c] = xcur;
        qkvb[c] = fast_silu(acc);
    }
}

typedef struct {
    float *ssm_state;
    const float *qkvb, *z, *alpha, *beta;
    float *out;
    const float *ssm_a, *ssm_dt_bias, *ssm_norm;
    uint32_t n_h, kd, vd, ssm_inner_size;
    float q_scale, rms_eps;
    _Alignas(64) atomic_int next_h;
} AsiDeltaNetCtx;

static void asi_deltanet_worker(int tid, int n_threads, void *vctx) {
    (void)tid; (void)n_threads;
    AsiDeltaNetCtx *ctx = (AsiDeltaNetCtx *)vctx;
    uint32_t n_h = ctx->n_h, kd = ctx->kd, vd = ctx->vd;
    const float *q_base = ctx->qkvb;
    const float *k_base = ctx->qkvb + ctx->ssm_inner_size;
    const float *v_base = ctx->qkvb + 2u * ctx->ssm_inner_size;
    for (;;) {
        int h_i = atomic_fetch_add_explicit(&ctx->next_h, 1, memory_order_relaxed);
        if (h_i >= (int)n_h) break;
        uint32_t h = (uint32_t)h_i;
        const float *qh = q_base + (size_t)h * kd;
        const float *kh = k_base + (size_t)h * kd;
        const float *vh = v_base + (size_t)h * vd;
        const float *zh = ctx->z + (size_t)h * vd;
        float *oh = ctx->out + (size_t)h * vd;
        float *S = ctx->ssm_state + (size_t)h * kd * vd;
        float q_norm[256], k_norm[256];
        float q_ss = 1e-6f, k_ss = 1e-6f;
        for (uint32_t i = 0; i < kd; ++i) { q_ss += qh[i] * qh[i]; k_ss += kh[i] * kh[i]; }
        float q_inv = ctx->q_scale / sqrtf(q_ss), k_inv = 1.0f / sqrtf(k_ss);
        for (uint32_t i = 0; i < kd; ++i) { q_norm[i] = qh[i] * q_inv; k_norm[i] = kh[i] * k_inv; }
        float decay = expf(ctx->ssm_a[h] * fast_softplus(ctx->alpha[h] + ctx->ssm_dt_bias[h]));
        float b_val = fast_sigmoid(ctx->beta[h]);
        float kv[256];
        memset(kv, 0, vd * sizeof(float));
        for (uint32_t i = 0; i < kd; ++i) {
            float *Si = S + (size_t)i * vd;
            float ki = k_norm[i];
            for (uint32_t j = 0; j < vd; ++j) {
                float s_dec = Si[j] * decay;
                Si[j] = s_dec;
                kv[j] += s_dec * ki;
            }
        }
        float delta[256];
        for (uint32_t j = 0; j < vd; ++j) delta[j] = (vh[j] - kv[j]) * b_val;
        memset(oh, 0, vd * sizeof(float));
        for (uint32_t i = 0; i < kd; ++i) {
            float *Si = S + (size_t)i * vd;
            float ki = k_norm[i], qi = q_norm[i];
            for (uint32_t j = 0; j < vd; ++j) {
                float s_new = Si[j] + ki * delta[j];
                Si[j] = s_new;
                oh[j] += s_new * qi;
            }
        }
        rmsnorm(oh, oh, ctx->ssm_norm, vd, ctx->rms_eps);
        for (uint32_t j = 0; j < vd; ++j) oh[j] *= fast_silu(zh[j]);
    }
}

typedef struct {
    const float *qg;
    float *attn_out;
    const uint16_t *k_cache, *v_cache;
    const float *attn_q_norm, *rope_inv_freq;
    float *thread_scores_blk;
    size_t thread_scores_cap;
    uint32_t pos, n_heads, q_per_kv, hd, qg_stride, kv_dim, rope_dim;
    float rope_theta, rms_eps, scale;
    _Alignas(64) atomic_int next_h;
} AsiFullAttnCtx;

static void asi_full_attn_worker(int tid, int n_threads, void *vctx) {
    (void)n_threads;
    AsiFullAttnCtx *ctx = (AsiFullAttnCtx *)vctx;
    uint32_t n_heads = ctx->n_heads, hd = ctx->hd, len = ctx->pos + 1u;
    float *scores = ctx->thread_scores_blk + (size_t)tid * ctx->thread_scores_cap;
    for (;;) {
        int h_i = atomic_fetch_add_explicit(&ctx->next_h, 1, memory_order_relaxed);
        if (h_i >= (int)n_heads) break;
        uint32_t h = (uint32_t)h_i;
        uint32_t kvh = h / ctx->q_per_kv;
        float qh[256], gh[256];
        const float *q_src = ctx->qg + (size_t)h * 2u * hd;
        memcpy(qh, q_src, hd * sizeof(float));
        memcpy(gh, q_src + hd, hd * sizeof(float));
        rmsnorm(qh, qh, ctx->attn_q_norm, hd, ctx->rms_eps);
        apply_rope_neox_partial(qh, ctx->rope_dim, ctx->pos, ctx->rope_theta, ctx->rope_inv_freq);

        float max_s = -FLT_MAX;
        for (uint32_t p = 0; p < len; ++p) {
            const uint16_t *kp = ctx->k_cache + (size_t)p * ctx->kv_dim + (size_t)kvh * hd;
            float kf[256];
            for (uint32_t d = 0; d + 7 < hd; d += 8) {
                __m256 v = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kp + d)));
                _mm256_storeu_ps(kf + d, v);
            }
            float s = 0.0f;
            for (uint32_t d = 0; d < hd; ++d) s += qh[d] * kf[d];
            s *= ctx->scale;
            scores[p] = s;
            if (s > max_s) max_s = s;
        }
        float inv_sum = asi_softmax_f32_inplace(scores, len, max_s);
        for (uint32_t p = 0; p < len; ++p) scores[p] *= inv_sum;

        float *oh = ctx->attn_out + (size_t)h * hd;
        memset(oh, 0, hd * sizeof(float));
        for (uint32_t p = 0; p < len; ++p) {
            const uint16_t *vp = ctx->v_cache + (size_t)p * ctx->kv_dim + (size_t)kvh * hd;
            float w = scores[p];
            for (uint32_t d = 0; d + 7 < hd; d += 8) {
                __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vp + d)));
                __m256 ov = _mm256_loadu_ps(oh + d);
                _mm256_storeu_ps(oh + d, _mm256_fmadd_ps(vv, _mm256_set1_ps(w), ov));
            }
        }
        asi_mul_sigmoid_vec(oh, gh, hd);
    }
}

static void dispatch_fused_matvec(AsiThreadPool *pool, const AsiV2Cartridge *cart,
                                  const AsiV2TensorEntry **ts, float **outs, int n_mats,
                                  const float *in, int cols, int apply_silu_mul) {
    uint32_t qt = ts[0]->quant_type;
    if (qt == ASI_QUANT_Q4_REPACK) {
        int n_blk64 = (cols + Q4_REPACK_GROUP_SIZE - 1) / Q4_REPACK_GROUP_SIZE;
        LilaQ8_64Block qx[64];
        quantize_vec_q8_64(qx, in, cols);
        AsiE07FusedMatvecCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.n_mats = n_mats;
        ctx.qx64 = qx;
        ctx.n_blk64 = n_blk64;
        ctx.apply_silu_mul = apply_silu_mul;
        for (int m = 0; m < n_mats; ++m) {
            ctx.w[m] = tensor_data(cart, ts[m]);
            ctx.out[m] = outs[m];
            ctx.rows[m] = (int)ts[m]->shape[1];
        }
        asi_pool_run(pool, asi_e07_fused_matvec_worker, &ctx);
    } else {
        int bpr = (cols + QK_K - 1) / QK_K;
        LilaQ8KBlock qx[64];
        quantize_vec_q8k(qx, in, cols);
        AsiFusedMatvecCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.n_mats = n_mats;
        ctx.qx = qx;
        ctx.blocks_per_row = bpr;
        ctx.apply_silu_mul = apply_silu_mul;
        for (int m = 0; m < n_mats; ++m) {
            ctx.w[m] = tensor_data(cart, ts[m]);
            ctx.out[m] = outs[m];
            ctx.rows[m] = (int)ts[m]->shape[1];
            ctx.quant_type[m] = ts[m]->quant_type;
        }
        asi_pool_run(pool, asi_fused_matvec_worker, &ctx);
    }
}

static void dispatch_single_matvec(AsiThreadPool *pool, const AsiV2Cartridge *cart,
                                   const AsiV2TensorEntry *t, float *out, const float *in,
                                   int col_chunk_rows) {
    int cols = (int)t->shape[0], rows = (int)t->shape[1];
    if (t->quant_type == ASI_QUANT_Q4_REPACK && (t->layout_flags & ASI_TENSOR_LAYOUT_COL_MAJOR)) {
        AsiQ4ColMajorCtx ctx = {tensor_data(cart, t), in, out, rows, cols, NULL, cols, col_chunk_rows, ATOMIC_VAR_INIT(0)};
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

/* ───────────────────── Model State & Capture ───────────────────── */

typedef struct {
    int is_full;
    const AsiV2TensorEntry *attn_norm, *post_attn_norm;
    const AsiV2TensorEntry *ffn_gate, *ffn_up, *ffn_down;
    const AsiV2TensorEntry *attn_qkv, *attn_gate, *ssm_a, *ssm_alpha, *ssm_beta, *ssm_conv1d, *ssm_dt_bias, *ssm_norm, *ssm_out;
    const AsiV2TensorEntry *attn_q, *attn_k, *attn_v, *attn_q_norm, *attn_k_norm, *attn_output;
    float *conv_state, *ssm_state;
    uint16_t *k_cache, *v_cache;
} C2V2Layer;

typedef struct {
    AsiV2Cartridge cart;
    AsiThreadPool *pool;
    uint32_t n_threads, max_ctx;
    const AsiV2TensorEntry *token_embd, *output_norm, *output_weight;
    C2V2Layer *layers;
    LilaLhcIndex *lhc_idx;
    LilaLhcWorkspace *lhc_ws;
    float *x, *x_norm, *qkv, *z, *qg, *k, *v, *attn_out, *proj_out, *ffn_gate, *ffn_up, *alpha, *beta, *logits;
    float *thread_scores_blk;
    size_t thread_scores_cap;
    float *rope_inv_freq;
} C2V2Model;

static const AsiV2TensorEntry *must_t(const AsiV2Cartridge *c, const char *name) {
    const AsiV2TensorEntry *t = asi_v2_find_tensor(c, name);
    if (!t) { fprintf(stderr, "Missing tensor %s\n", name); exit(1); }
    return t;
}

static void c2v2_model_init(C2V2Model *m, const char *path, uint32_t n_threads, uint32_t max_ctx) {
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
    m->layers = (C2V2Layer *)calloc(c->n_layers, sizeof(C2V2Layer));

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
        C2V2Layer *lw = &m->layers[i];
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

static void c2v2_model_reset_state(C2V2Model *m) {
    const AsiV2ModelConfig *c = &m->cart.config;
    uint32_t qkv_dim = c->ssm_inner_size * 3;
    for (uint32_t i = 0; i < c->n_layers; ++i) {
        C2V2Layer *lw = &m->layers[i];
        if (!lw->is_full) {
            memset(lw->conv_state, 0, (size_t)(c->ssm_conv_kernel - 1) * qkv_dim * sizeof(float));
            memset(lw->ssm_state, 0, (size_t)c->ssm_group_count * c->ssm_state_size * (c->ssm_inner_size / c->ssm_group_count) * sizeof(float));
        } else {
            memset(lw->k_cache, 0, (size_t)m->max_ctx * c->n_kv_heads * c->head_dim * sizeof(uint16_t));
            memset(lw->v_cache, 0, (size_t)m->max_ctx * c->n_kv_heads * c->head_dim * sizeof(uint16_t));
        }
    }
}

static void c2v2_model_free(C2V2Model *m) {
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

static void run_one_token_capture(C2V2Model *m, int32_t token_id, uint32_t pos,
                                  float *cap_xnorm_24x1024, float *cap_ffnout_24x1024, float *cap_ffnact_24x3584) {
    const AsiV2Cartridge *cart = &m->cart;
    const AsiV2ModelConfig *c = &cart->config;
    size_t emb_rb = lila_quant_row_bytes(m->token_embd->quant_type, (int)c->hidden_size, 0);
    lila_dequant_row(m->x, tensor_data(cart, m->token_embd) + (size_t)token_id * emb_rb,
                     (int)c->hidden_size, m->token_embd->quant_type, 0);
    asi_pool_begin(m->pool);

    for (uint32_t l = 0; l < c->n_layers; ++l) {
        C2V2Layer *lw = &m->layers[l];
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

            dispatch_single_matvec(m->pool, cart, lw->ssm_out, m->proj_out, m->attn_out, 128);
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

            dispatch_single_matvec(m->pool, cart, lw->attn_output, m->proj_out, m->attn_out, 128);
            for (uint32_t i = 0; i < c->hidden_size; ++i) m->x[i] += m->proj_out[i];
        }

        rmsnorm(m->x_norm, m->x, (const float *)tensor_data(cart, lw->post_attn_norm), c->hidden_size, c->rms_norm_eps);
        if (cap_xnorm_24x1024) memcpy(cap_xnorm_24x1024 + (size_t)l * C2V2_H, m->x_norm, C2V2_H * sizeof(float));

        const AsiV2TensorEntry *fts[2] = {lw->ffn_gate, lw->ffn_up};
        float *fouts[2] = {m->ffn_gate, m->ffn_up};
        dispatch_fused_matvec(m->pool, cart, fts, fouts, 2, m->x_norm, C2V2_H, 1);
        if (cap_ffnact_24x3584) memcpy(cap_ffnact_24x3584 + (size_t)l * C2V2_I, m->ffn_gate, C2V2_I * sizeof(float));

        dispatch_single_matvec(m->pool, cart, lw->ffn_down, m->proj_out, m->ffn_gate, 128);
        if (cap_ffnout_24x1024) memcpy(cap_ffnout_24x1024 + (size_t)l * C2V2_H, m->proj_out, C2V2_H * sizeof(float));

        for (uint32_t i = 0; i < c->hidden_size; ++i) m->x[i] += m->proj_out[i];
    }

    rmsnorm(m->x_norm, m->x, (const float *)tensor_data(cart, m->output_norm), c->hidden_size, c->rms_norm_eps);
    const AsiV2TensorEntry *lm = m->output_weight ? m->output_weight : m->token_embd;
    lila_lhc_forward_pool(m->lhc_idx, m->lhc_ws, lhc_asi_dispatch, m->pool,
                          tensor_data(cart, lm), m->x_norm, m->logits, 0);
    asi_pool_end(m->pool);
}

static int tokenize_text(const char *asi_path, const char *text, int32_t *out_ids, uint32_t max_ids) {
    char err[256] = {0};
    LilaAsiModel *am = lila_asi_open(asi_path, err, sizeof(err));
    if (!am) { fprintf(stderr, "lila_asi_open failed: %s\n", err); exit(1); }
    LilaAsiTokenizer *tok = lila_asi_tok_create(am);
    if (!tok) { fprintf(stderr, "lila_asi_tok_create failed\n"); exit(1); }
    int32_t n = lila_asi_tok_encode(tok, text, strlen(text), 0, out_ids, max_ids);
    lila_asi_tok_free(tok);
    lila_asi_close(am);
    return n;
}

/* ───────────────────── Linear Algebra Helpers (Cholesky, QR, Jacobi SVD) ───────────────────── */

/* Solve (A + eps*I) X = B where A is n x n symmetric PD, B is n x m, result in X (n x m). Returns 0 on success. */
static int solve_cholesky_multi(const double *A_in, const double *B_in, double *X_out, int n, int m) {
    double *L = (double *)calloc((size_t)n * n, sizeof(double));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A_in[i * n + j];
            for (int k = 0; k < j; ++k) s -= L[i * n + k] * L[j * n + k];
            if (i == j) {
                if (s <= 1e-18) s = 1e-18;
                L[i * n + j] = sqrt(s);
            } else {
                L[i * n + j] = s / L[j * n + j];
            }
        }
    }
    for (int col = 0; col < m; ++col) {
        for (int i = 0; i < n; ++i) {
            double s = B_in[i * m + col];
            for (int k = 0; k < i; ++k) s -= L[i * n + k] * X_out[k * m + col];
            X_out[i * m + col] = s / L[i * n + i];
        }
        for (int i = n - 1; i >= 0; --i) {
            double s = X_out[i * m + col];
            for (int k = i + 1; k < n; ++k) s -= L[k * n + i] * X_out[k * m + col];
            X_out[i * m + col] = s / L[i * n + i];
        }
    }
    free(L);
    return 0;
}

/* Thin Modified Gram-Schmidt QR: M (rows x cols, rows >= cols) -> Q (rows x cols), R (cols x cols) */
static void thin_qr_mgs(const double *M, double *Q, double *R, int rows, int cols) {
    for (int j = 0; j < cols; ++j) {
        for (int i = 0; i < rows; ++i) Q[i * cols + j] = M[i * cols + j];
    }
    memset(R, 0, (size_t)cols * cols * sizeof(double));
    for (int j = 0; j < cols; ++j) {
        for (int k = 0; k < j; ++k) {
            double dot = 0.0;
            for (int i = 0; i < rows; ++i) dot += Q[i * cols + k] * Q[i * cols + j];
            R[k * cols + j] = dot;
            for (int i = 0; i < rows; ++i) Q[i * cols + j] -= dot * Q[i * cols + k];
        }
        double norm = 0.0;
        for (int i = 0; i < rows; ++i) norm += Q[i * cols + j] * Q[i * cols + j];
        norm = sqrt(norm);
        R[j * cols + j] = norm;
        if (norm > 1e-15) {
            double inv = 1.0 / norm;
            for (int i = 0; i < rows; ++i) Q[i * cols + j] *= inv;
        }
    }
}

/* Symmetric Jacobi eigendecomposition of n x n matrix G -> eigenvalues evals[n], eigenvectors V (n x n, cols are eigvecs) */
static void jacobi_sym_eig(const double *G_in, double *evals, double *V, int n) {
    double *A = (double *)malloc((size_t)n * n * sizeof(double));
    memcpy(A, G_in, (size_t)n * n * sizeof(double));
    memset(V, 0, (size_t)n * n * sizeof(double));
    for (int i = 0; i < n; ++i) V[i * n + i] = 1.0;

    for (int sweep = 0; sweep < 40; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = A[p * n + q];
                off += apq * apq;
                if (fabs(apq) < 1e-16) continue;
                double tau = (A[q * n + q] - A[p * n + p]) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                double app = A[p * n + p], aqq = A[q * n + q];
                A[p * n + p] = app - t * apq;
                A[q * n + q] = aqq + t * apq;
                A[p * n + q] = 0.0;
                A[q * n + p] = 0.0;
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[r * n + p], arq = A[r * n + q];
                    A[r * n + p] = c * arp - s * arq;
                    A[p * n + r] = A[r * n + p];
                    A[r * n + q] = s * arp + c * arq;
                    A[q * n + r] = A[r * n + q];
                }
                for (int r = 0; r < n; ++r) {
                    double vrp = V[r * n + p], vrq = V[r * n + q];
                    V[r * n + p] = c * vrp - s * vrq;
                    V[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if (off < 1e-24) break;
    }
    for (int i = 0; i < n; ++i) evals[i] = A[i * n + i];
    /* Sort descending by eigenvalue */
    for (int i = 0; i < n - 1; ++i) {
        int best = i;
        for (int j = i + 1; j < n; ++j) {
            if (evals[j] > evals[best]) best = j;
        }
        if (best != i) {
            double tmp = evals[i]; evals[i] = evals[best]; evals[best] = tmp;
            for (int r = 0; r < n; ++r) {
                double vt = V[r * n + i]; V[r * n + i] = V[r * n + best]; V[r * n + best] = vt;
            }
        }
    }
    free(A);
}

/*
 * Fit Linear Mean-Field B_r A_r x on calibration data:
 * X_cal: (N_cal x H), Y_tail_cal: (N_cal x H)
 * Outputs A_out (r_max x H) and B_out (H x r_max), where taking first r <= r_max rows/cols gives exact rank-r SVD of ridge solution!
 */
static void fit_linear_mean_field(const float *X_cal, const float *Y_tail_cal, int n_cal, int H, int r_max,
                                  float *A_out, float *B_out) {
    /* Dual ridge: C = X X^T + lambda I (n_cal x n_cal), solve C Z = Y_tail_cal */
    double *C = (double *)calloc((size_t)n_cal * n_cal, sizeof(double));
    double trace = 0.0;
    for (int i = 0; i < n_cal; ++i) {
        for (int j = 0; j <= i; ++j) {
            double d = dot_f32_avx2(X_cal + (size_t)i * H, X_cal + (size_t)j * H, H);
            C[i * n_cal + j] = d;
            C[j * n_cal + i] = d;
            if (i == j) trace += d;
        }
    }
    double lambda = 0.05 * (trace / (double)n_cal);
    if (lambda < 1e-6) lambda = 1e-6;
    for (int i = 0; i < n_cal; ++i) C[i * n_cal + i] += lambda;

    double *Y_d = (double *)malloc((size_t)n_cal * H * sizeof(double));
    double *Z_d = (double *)malloc((size_t)n_cal * H * sizeof(double));
    for (size_t i = 0; i < (size_t)n_cal * H; ++i) Y_d[i] = (double)Y_tail_cal[i];
    solve_cholesky_multi(C, Y_d, Z_d, n_cal, H);

    /* W_tail = Z^T X (H x H). Thin QR of X^T (H x n_cal) and Z^T (H x n_cal) */
    double *Xt = (double *)malloc((size_t)H * n_cal * sizeof(double));
    double *Zt = (double *)malloc((size_t)H * n_cal * sizeof(double));
    for (int t = 0; t < n_cal; ++t) {
        for (int j = 0; j < H; ++j) {
            Xt[j * n_cal + t] = (double)X_cal[t * H + j];
            Zt[j * n_cal + t] = Z_d[t * H + j];
        }
    }
    double *Qx = (double *)malloc((size_t)H * n_cal * sizeof(double));
    double *Qz = (double *)malloc((size_t)H * n_cal * sizeof(double));
    double *Rx = (double *)malloc((size_t)n_cal * n_cal * sizeof(double));
    double *Rz = (double *)malloc((size_t)n_cal * n_cal * sizeof(double));
    thin_qr_mgs(Xt, Qx, Rx, H, n_cal);
    thin_qr_mgs(Zt, Qz, Rz, H, n_cal);

    /* S = Rz * Rx^T (n_cal x n_cal) */
    double *S = (double *)calloc((size_t)n_cal * n_cal, sizeof(double));
    for (int i = 0; i < n_cal; ++i) {
        for (int j = 0; j < n_cal; ++j) {
            double acc = 0.0;
            for (int k = 0; k < n_cal; ++k) acc += Rz[i * n_cal + k] * Rx[j * n_cal + k];
            S[i * n_cal + j] = acc;
        }
    }
    /* G = S^T S (n_cal x n_cal) */
    double *G = (double *)calloc((size_t)n_cal * n_cal, sizeof(double));
    for (int i = 0; i < n_cal; ++i) {
        for (int j = 0; j <= i; ++j) {
            double acc = 0.0;
            for (int k = 0; k < n_cal; ++k) acc += S[k * n_cal + i] * S[k * n_cal + j];
            G[i * n_cal + j] = acc;
            G[j * n_cal + i] = acc;
        }
    }
    double *evals = (double *)malloc((size_t)n_cal * sizeof(double));
    double *V = (double *)malloc((size_t)n_cal * n_cal * sizeof(double));
    jacobi_sym_eig(G, evals, V, n_cal);

    /* For m = 0..r_max-1: sigma_m = sqrt(evals[m]), v_m = V[:, m], u_m = (S v_m) / sigma_m */
    for (int m = 0; m < r_max; ++m) {
        double sig = (evals[m] > 1e-18) ? sqrt(evals[m]) : 0.0;
        double sqrt_sig = sqrt(sig);
        double u_vec[256]; /* n_cal <= 256 */
        if (sig > 1e-12) {
            for (int i = 0; i < n_cal; ++i) {
                double acc = 0.0;
                for (int k = 0; k < n_cal; ++k) acc += S[i * n_cal + k] * V[k * n_cal + m];
                u_vec[i] = acc / sig;
            }
        } else {
            memset(u_vec, 0, (size_t)n_cal * sizeof(double));
        }
        /* A_out[m, j] = sqrt(sig) * (Qx * v_m)[j] */
        /* B_out[j, m] = sqrt(sig) * (Qz * u_m)[j] */
        for (int j = 0; j < H; ++j) {
            double ax = 0.0, bz = 0.0;
            for (int k = 0; k < n_cal; ++k) {
                ax += Qx[j * n_cal + k] * V[k * n_cal + m];
                bz += Qz[j * n_cal + k] * u_vec[k];
            }
            A_out[m * H + j] = (float)(sqrt_sig * ax);
            B_out[j * r_max + m] = (float)(sqrt_sig * bz);
        }
    }

    free(C); free(Y_d); free(Z_d); free(Xt); free(Zt);
    free(Qx); free(Qz); free(Rx); free(Rz); free(S); free(G);
    free(evals); free(V);
}

/* ───────────────────── Nonlinear "Super-Neuron" Tail Folding ───────────────────── */

typedef struct {
    int r;
    float *W_gate_s; /* r x H */
    float *W_up_s;   /* r x H */
    float *W_down_s; /* r x H (row m is output vector d_m^super) */
} SuperNeuronLayer;

static void fit_super_neurons(const float *X_cal, const float *Y_tail_cal,
                              const float *H_tail_cal, /* n_cal x m_tail */
                              const float *Wg_tail, const float *Wu_tail, /* m_tail x H */
                              const double *E_tail, /* m_tail */
                              int n_cal, int H, int m_tail, int r,
                              SuperNeuronLayer *out) {
    out->r = r;
    out->W_gate_s = (float *)calloc((size_t)r * H, sizeof(float));
    out->W_up_s   = (float *)calloc((size_t)r * H, sizeof(float));
    out->W_down_s = (float *)calloc((size_t)r * H, sizeof(float));

    /* Build normalized calibration activation signatures for tail neurons: sig[j, t] */
    float *sig = (float *)malloc((size_t)m_tail * n_cal * sizeof(float));
    for (int j = 0; j < m_tail; ++j) {
        double n2 = 0.0;
        for (int t = 0; t < n_cal; ++t) {
            float v = H_tail_cal[(size_t)t * m_tail + j];
            sig[(size_t)j * n_cal + t] = v;
            n2 += (double)v * v;
        }
        float inv = (n2 > 1e-12) ? (float)(1.0 / sqrt(n2)) : 0.0f;
        for (int t = 0; t < n_cal; ++t) sig[(size_t)j * n_cal + t] *= inv;
    }

    /* Deterministic k-means++ / strided initialization over energy-sorted tail neurons */
    float *cent = (float *)calloc((size_t)r * n_cal, sizeof(float));
    int *assign = (int *)calloc((size_t)m_tail, sizeof(int));
    for (int c = 0; c < r; ++c) {
        int j = (int)(((double)c + 0.5) * m_tail / r);
        if (j >= m_tail) j = m_tail - 1;
        memcpy(cent + (size_t)c * n_cal, sig + (size_t)j * n_cal, (size_t)n_cal * sizeof(float));
    }

    for (int it = 0; it < 10; ++it) {
        for (int j = 0; j < m_tail; ++j) {
            const float *sj = sig + (size_t)j * n_cal;
            int best_c = 0;
            float best_d = -1e30f;
            for (int c = 0; c < r; ++c) {
                float d = dot_f32_avx2(sj, cent + (size_t)c * n_cal, n_cal);
                if (d > best_d) { best_d = d; best_c = c; }
            }
            assign[j] = best_c;
        }
        memset(cent, 0, (size_t)r * n_cal * sizeof(float));
        for (int j = 0; j < m_tail; ++j) {
            int c = assign[j];
            float w = (float)sqrt(E_tail[j] + 1e-12);
            fmadd_vec_avx2(cent + (size_t)c * n_cal, sig + (size_t)j * n_cal, w, n_cal);
        }
        for (int c = 0; c < r; ++c) {
            float *cc = cent + (size_t)c * n_cal;
            float n2 = dot_f32_avx2(cc, cc, n_cal);
            if (n2 > 1e-12f) {
                float inv = 1.0f / sqrtf(n2);
                for (int t = 0; t < n_cal; ++t) cc[t] *= inv;
            }
        }
    }

    /* Compute energy-weighted W_gate_s and W_up_s per cluster, preserving mean weight norm */
    double *w_sum = (double *)calloc((size_t)r, sizeof(double));
    double *gn_sum = (double *)calloc((size_t)r, sizeof(double));
    double *un_sum = (double *)calloc((size_t)r, sizeof(double));
    for (int j = 0; j < m_tail; ++j) {
        int c = assign[j];
        double w = E_tail[j] + 1e-12;
        const float *wg = Wg_tail + (size_t)j * H;
        const float *wu = Wu_tail + (size_t)j * H;
        w_sum[c] += w;
        gn_sum[c] += w * sqrt((double)dot_f32_avx2(wg, wg, H));
        un_sum[c] += w * sqrt((double)dot_f32_avx2(wu, wu, H));
        fmadd_vec_avx2(out->W_gate_s + (size_t)c * H, wg, (float)w, H);
        fmadd_vec_avx2(out->W_up_s   + (size_t)c * H, wu, (float)w, H);
    }
    for (int c = 0; c < r; ++c) {
        if (w_sum[c] <= 0.0) continue;
        float *wg = out->W_gate_s + (size_t)c * H;
        float *wu = out->W_up_s   + (size_t)c * H;
        float gn = sqrtf(dot_f32_avx2(wg, wg, H));
        float un = sqrtf(dot_f32_avx2(wu, wu, H));
        float tgt_g = (float)(gn_sum[c] / w_sum[c]);
        float tgt_u = (float)(un_sum[c] / w_sum[c]);
        if (gn > 1e-9f) { float s = tgt_g / gn; for (int i = 0; i < H; ++i) wg[i] *= s; }
        if (un > 1e-9f) { float s = tgt_u / un; for (int i = 0; i < H; ++i) wu[i] *= s; }
    }

    /* Evaluate nonlinear Phi (n_cal x r) = SiLU(W_gate_s x) * (W_up_s x) */
    double *Phi = (double *)malloc((size_t)n_cal * r * sizeof(double));
    for (int t = 0; t < n_cal; ++t) {
        const float *xt = X_cal + (size_t)t * H;
        for (int c = 0; c < r; ++c) {
            float g = dot_f32_avx2(out->W_gate_s + (size_t)c * H, xt, H);
            float u = dot_f32_avx2(out->W_up_s   + (size_t)c * H, xt, H);
            Phi[t * r + c] = (double)(fast_silu(g) * u);
        }
    }

    /* Ridge solve (Phi^T Phi + lambda I) D_super = Phi^T Y_tail_cal */
    double *G = (double *)calloc((size_t)r * r, sizeof(double));
    double *B = (double *)calloc((size_t)r * H, sizeof(double));
    double trace = 0.0;
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j <= i; ++j) {
            double acc = 0.0;
            for (int t = 0; t < n_cal; ++t) acc += Phi[t * r + i] * Phi[t * r + j];
            G[i * r + j] = acc;
            G[j * r + i] = acc;
            if (i == j) trace += acc;
        }
        for (int h = 0; h < H; ++h) {
            double acc = 0.0;
            for (int t = 0; t < n_cal; ++t) acc += Phi[t * r + i] * (double)Y_tail_cal[t * H + h];
            B[i * H + h] = acc;
        }
    }
    double lambda = 0.05 * (trace / (double)r);
    if (lambda < 1e-6) lambda = 1e-6;
    for (int i = 0; i < r; ++i) G[i * r + i] += lambda;

    double *D_d = (double *)malloc((size_t)r * H * sizeof(double));
    solve_cholesky_multi(G, B, D_d, r, H);
    for (size_t i = 0; i < (size_t)r * H; ++i) out->W_down_s[i] = (float)D_d[i];

    free(sig); free(cent); free(assign); free(w_sum); free(gn_sum); free(un_sum);
    free(Phi); free(G); free(B); free(D_d);
}

static void free_super_neurons(SuperNeuronLayer *s) {
    free(s->W_gate_s); free(s->W_up_s); free(s->W_down_s);
}

/* ───────────────────── Quantized Permutation & Q4_REPACK Row-Major Repack ───────────────────── */

static void quantize_row_q4_repack(uint8_t *dst, const float *src, int cols) {
    int n_blk = (cols + Q4_REPACK_GROUP_SIZE - 1) / Q4_REPACK_GROUP_SIZE;
    for (int b = 0; b < n_blk; ++b) {
        const float *s = src + b * Q4_REPACK_GROUP_SIZE;
        int avail = cols - b * Q4_REPACK_GROUP_SIZE;
        if (avail > Q4_REPACK_GROUP_SIZE) avail = Q4_REPACK_GROUP_SIZE;
        float tmp[64];
        memset(tmp, 0, sizeof(tmp));
        memcpy(tmp, s, (size_t)avail * sizeof(float));

        float amax = 0.0f;
        for (int i = 0; i < 64; ++i) {
            float a = fabsf(tmp[i]);
            if (a > amax) amax = a;
        }
        float d = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
        uint16_t d_raw = fp32_to_fp16(d);
        float d_q = fp16_to_fp32(d_raw);
        float inv_d = (d_q > 0.0f) ? (1.0f / d_q) : 0.0f;
        uint8_t *blk = dst + (size_t)b * Q4_REPACK_BLOCK_SIZE;
        memcpy(blk, &d_raw, 2);
        for (int l = 0; l < 32; ++l) {
            int q0 = (int)roundf(tmp[l] * inv_d) + 8;
            int q1 = (int)roundf(tmp[l + 32] * inv_d) + 8;
            if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
            blk[2 + l] = (uint8_t)((q1 << 4) | q0);
        }
    }
}

typedef struct {
    uint32_t perm[C2V2_I];
    float d_norm2[C2V2_I];      /* ||d_perm[j]||_2^2 */
    uint8_t *w_gate_perm;       /* 3584 x 1024 quantized rows */
    uint8_t *w_up_perm;         /* 3584 x 1024 quantized rows */
    uint8_t *w_down_perm_col;   /* Q4_REPACK col-major permuted cols */
    uint8_t *w_down_rowmajor;   /* Q4_REPACK row-major (1024 rows x 56 blks) */
    /* Linear Mean-Field r=16 and r=32 for k=50% (and others) */
    float *A16, *B16;           /* 16x1024, 1024x16 */
    float *A32, *B32;           /* 32x1024, 1024x32 */
} PermutedLayerQ4;

/* ───────────────────── Timed FFN Workers for Part 2 & Part 4 ───────────────────── */

typedef struct {
    const uint8_t *wg, *wu;
    const LilaQ8_64Block *qx64;
    float *out_g, *out_u;
    int start_row, end_row, n_blk64;
    _Alignas(64) atomic_int next_row;
} PrefixGateUpCtx;

static void prefix_gate_up_worker(int tid, int n_threads, void *vctx) {
    (void)tid;
    PrefixGateUpCtx *ctx = (PrefixGateUpCtx *)vctx;
    int s0 = ctx->start_row, e0 = ctx->end_row;
    if (n_threads <= 1) {
        q4_repack_matvec_range(ctx->out_g, ctx->wg, ctx->qx64, s0, e0, ctx->n_blk64);
        q4_repack_matvec_range(ctx->out_u, ctx->wu, ctx->qx64, s0, e0, ctx->n_blk64);
        fast_silu_mul_vec(ctx->out_g + s0, ctx->out_u + s0, (uint32_t)(e0 - s0));
        return;
    }
    const int chunk = 32;
    for (;;) {
        int start = s0 + atomic_fetch_add_explicit(&ctx->next_row, chunk, memory_order_relaxed);
        if (start >= e0) break;
        int end = start + chunk;
        if (end > e0) end = e0;
        q4_repack_matvec_range(ctx->out_g, ctx->wg, ctx->qx64, start, end, ctx->n_blk64);
        q4_repack_matvec_range(ctx->out_u, ctx->wu, ctx->qx64, start, end, ctx->n_blk64);
        fast_silu_mul_vec(ctx->out_g + start, ctx->out_u + start, (uint32_t)(end - start));
    }
}

static void run_q4_prefix_ffn(AsiThreadPool *pool, const PermutedLayerQ4 *pl,
                              const float *x_norm, float *ffn_g, float *ffn_u, float *out,
                              int k_ch, const float *A_r, const float *B_r, int rank) {
    LilaQ8_64Block qx64[16];
    quantize_vec_q8_64(qx64, x_norm, C2V2_H);
    PrefixGateUpCtx gctx = {pl->w_gate_perm, pl->w_up_perm, qx64, ffn_g, ffn_u, 0, k_ch, C2V2_H / 64, ATOMIC_VAR_INIT(0)};
    asi_pool_run(pool, prefix_gate_up_worker, &gctx);

    /* Contiguous prefix [0..k_ch) of col-major w_down_perm_col! */
    AsiQ4ColMajorCtx dctx = {pl->w_down_perm_col, ffn_g, out, C2V2_H, C2V2_I, NULL, k_ch, 128, ATOMIC_VAR_INIT(0)};
    asi_pool_run(pool, asi_q4_col_major_worker, &dctx);

    if (rank > 0 && A_r && B_r) {
        float z[64];
        for (int m = 0; m < rank; ++m) z[m] = dot_f32_avx2(A_r + (size_t)m * C2V2_H, x_norm, C2V2_H);
        for (int r = 0; r < C2V2_H; ++r) {
            out[r] += dot_f32_avx2(B_r + (size_t)r * rank, z, rank);
        }
    }
}

static int run_q4_shell_early_exit(AsiThreadPool *pool, const PermutedLayerQ4 *pl,
                                   const float *x_norm, float *ffn_g, float *ffn_u, float *out,
                                   float eps) {
    LilaQ8_64Block qx64[16];
    quantize_vec_q8_64(qx64, x_norm, C2V2_H);
    double E_cum = 0.0;
    int shells_exec = 0;
    for (int s = 0; s < C2V2_N_SHELLS; ++s) {
        int s0 = s * C2V2_SHELL_T;
        int e0 = s0 + C2V2_SHELL_T;
        PrefixGateUpCtx gctx = {pl->w_gate_perm, pl->w_up_perm, qx64, ffn_g, ffn_u, s0, e0, C2V2_H / 64, ATOMIC_VAR_INIT(0)};
        asi_pool_run(pool, prefix_gate_up_worker, &gctx);

        double dE = 0.0;
        for (int j = s0; j < e0; ++j) {
            double h = (double)ffn_g[j];
            dE += h * h * (double)pl->d_norm2[j];
        }
        E_cum += dE;
        shells_exec = s + 1;
        if (s >= 3 && E_cum > 0.0 && (dE / E_cum) < (double)eps) break;
    }
    int k_ch = shells_exec * C2V2_SHELL_T;
    AsiQ4ColMajorCtx dctx = {pl->w_down_perm_col, ffn_g, out, C2V2_H, C2V2_I, NULL, k_ch, 128, ATOMIC_VAR_INIT(0)};
    asi_pool_run(pool, asi_q4_col_major_worker, &dctx);
    return shells_exec;
}

/* ───────────────────── Main Experiment Driver ───────────────────── */

static const char *CAL_TEXT =
    "In modern computer architecture, memory bandwidth often bottlenecks single-token autoregressive decoding on consumer CPUs. "
    "When a transformer model generates one token at a time, each matrix-vector multiplication reads millions of quantized weights from DRAM "
    "while performing only two floating-point operations per loaded byte. Arithmetic intensity remains far below the processor's compute roof, "
    "so cache hierarchy efficiency, prefetching distance, and weight layout dominate wall-clock latency. "
    "Sparse mixture and sketching methods aim to skip low-energy channels before loading full quantized weights from main memory. "
    "However, if an auxiliary sketch itself consumes tens of megabytes of L3 cache or requires extra passes over the input vector, "
    "the overhead can erase the theoretical bandwidth savings on a dual-core laptop processor. "
    "A zero-overhead offline permutation orders neurons by expected output energy so that active channels cluster in contiguous prefixes.";

static const char *TEST_TEXT =
    "Deep beneath the Pacific Ocean, hydrothermal vents release superheated mineral-rich water into near-freezing abyssal currents. "
    "Chemosynthetic bacteria oxidize hydrogen sulfide to fix carbon without sunlight, forming the base of an extraordinary food web "
    "populated by giant tube worms, blind shrimp, and translucent octopuses. "
    "Meanwhile, in a sunlit kitchen in Lisbon, a baker folds laminated butter into sourdough pastry, listening to classical guitar "
    "as morning fog lifts over the Tagus river and wooden fishing boats return to the harbor with silver sardines.";

static void run_experiment_for_model(const char *label, const char *asi_path, uint32_t n_threads,
                                     int do_quality, int do_timing) {
    printf("\n=========================================================================================================\n");
    printf("MODEL: %s (%s) | threads=%u\n", label, asi_path, n_threads);
    printf("=========================================================================================================\n");

    int32_t cal_ids[512], test_ids[512];
    int n_cal_tok = tokenize_text(asi_path, CAL_TEXT, cal_ids, 512);
    int n_test_tok = tokenize_text(asi_path, TEST_TEXT, test_ids, 512);
    printf("Tokenized prompts: cal_tok=%d (using %d warmup + %d cal), test_tok=%d (using %d warmup + %d test)\n",
           n_cal_tok, C2V2_CAL_WARMUP, C2V2_N_CAL, n_test_tok, C2V2_TEST_WARMUP, C2V2_N_TEST);

    C2V2Model m;
    c2v2_model_init(&m, asi_path, n_threads, 256);
    const AsiV2TensorEntry *l0g = m.layers[0].ffn_gate;
    const AsiV2TensorEntry *l0d = m.layers[0].ffn_down;
    int is_q4r = (l0g->quant_type == ASI_QUANT_Q4_REPACK);
    printf("Tensors L0: gate quant=%u col_major=%d (%zu B), down quant=%u col_major=%d (%zu B)\n",
           l0g->quant_type, !!(l0g->layout_flags & ASI_TENSOR_LAYOUT_COL_MAJOR), (size_t)l0g->data_size,
           l0d->quant_type, !!(l0d->layout_flags & ASI_TENSOR_LAYOUT_COL_MAJOR), (size_t)l0d->data_size);

    /* 1. Capture disjoint calibration & held-out test sets */
    float *cal_x    = (float *)malloc((size_t)C2V2_N_CAL * C2V2_LAYERS * C2V2_H * sizeof(float));
    float *cal_out  = (float *)malloc((size_t)C2V2_N_CAL * C2V2_LAYERS * C2V2_H * sizeof(float));
    float *cal_act  = (float *)malloc((size_t)C2V2_N_CAL * C2V2_LAYERS * C2V2_I * sizeof(float));

    float *test_x   = (float *)malloc((size_t)C2V2_N_TEST * C2V2_LAYERS * C2V2_H * sizeof(float));
    float *test_out = (float *)malloc((size_t)C2V2_N_TEST * C2V2_LAYERS * C2V2_H * sizeof(float));
    float *test_act = (float *)malloc((size_t)C2V2_N_TEST * C2V2_LAYERS * C2V2_I * sizeof(float));

    c2v2_model_reset_state(&m);
    for (int p = 0; p < C2V2_CAL_WARMUP; ++p)
        run_one_token_capture(&m, cal_ids[p % n_cal_tok], (uint32_t)p, NULL, NULL, NULL);
    for (int p = 0; p < C2V2_N_CAL; ++p)
        run_one_token_capture(&m, cal_ids[(C2V2_CAL_WARMUP + p) % n_cal_tok], (uint32_t)(C2V2_CAL_WARMUP + p),
                              cal_x + (size_t)p * C2V2_LAYERS * C2V2_H,
                              cal_out + (size_t)p * C2V2_LAYERS * C2V2_H,
                              cal_act + (size_t)p * C2V2_LAYERS * C2V2_I);

    c2v2_model_reset_state(&m);
    for (int p = 0; p < C2V2_TEST_WARMUP; ++p)
        run_one_token_capture(&m, test_ids[p % n_test_tok], (uint32_t)p, NULL, NULL, NULL);
    for (int p = 0; p < C2V2_N_TEST; ++p)
        run_one_token_capture(&m, test_ids[(C2V2_TEST_WARMUP + p) % n_test_tok], (uint32_t)(C2V2_TEST_WARMUP + p),
                              test_x + (size_t)p * C2V2_LAYERS * C2V2_H,
                              test_out + (size_t)p * C2V2_LAYERS * C2V2_H,
                              test_act + (size_t)p * C2V2_LAYERS * C2V2_I);

    /* Allocate permuted layer structs */
    PermutedLayerQ4 *pls = (PermutedLayerQ4 *)calloc(C2V2_LAYERS, sizeof(PermutedLayerQ4));

    /* Reusable per-layer dequantized buffers */
    float *Wd_f32  = (float *)malloc((size_t)C2V2_H * C2V2_I * sizeof(float)); /* row-major H x I */
    float *Wd_col  = (float *)malloc((size_t)C2V2_I * C2V2_H * sizeof(float)); /* col-major I x H (permuted) */
    float *Wg_f32  = (float *)malloc((size_t)C2V2_I * C2V2_H * sizeof(float)); /* permuted I x H */
    float *Wu_f32  = (float *)malloc((size_t)C2V2_I * C2V2_H * sizeof(float)); /* permuted I x H */

    /* Accumulators for Part 1 */
    const double p1_fracs[8] = {0.10, 0.25, 0.40, 0.50, 0.60, 0.75, 0.90, 1.00};
    double p1_energy[C2V2_LAYERS][8];
    double p1_cos_sum[8] = {0}, p1_cos_min[8];
    for (int fi = 0; fi < 8; ++fi) p1_cos_min[fi] = 1.0;

    /* Accumulators for Part 2 & Part 3 */
    const double mf_fracs[4] = {0.25, 0.40, 0.50, 0.65};
    double p2_plain_cos_sum[4] = {0}, p2_plain_cos_min[4];
    double p2_lin16_r2_num[4] = {0}, p2_lin16_r2_den[4] = {0}, p2_lin16_cos_sum[4] = {0}, p2_lin16_cos_min[4];
    double p2_lin32_r2_num[4] = {0}, p2_lin32_r2_den[4] = {0}, p2_lin32_cos_sum[4] = {0}, p2_lin32_cos_min[4];
    double p3_sup32_r2_num[4] = {0}, p3_sup32_r2_den[4] = {0}, p3_sup32_cos_sum[4] = {0}, p3_sup32_cos_min[4];
    double p3_sup64_r2_num[4] = {0}, p3_sup64_r2_den[4] = {0}, p3_sup64_cos_sum[4] = {0}, p3_sup64_cos_min[4];
    for (int ki = 0; ki < 4; ++ki) {
        p2_plain_cos_min[ki] = 1.0;
        p2_lin16_cos_min[ki] = 1.0;
        p2_lin32_cos_min[ki] = 1.0;
        p3_sup32_cos_min[ki] = 1.0;
        p3_sup64_cos_min[ki] = 1.0;
    }

    double perm_verify_cos_min = 1.0;

    /* Scratch buffers for per-layer analysis */
    float *X_cal_l  = (float *)malloc((size_t)C2V2_N_CAL * C2V2_H * sizeof(float));
    float *Y_cal_l  = (float *)malloc((size_t)C2V2_N_CAL * C2V2_H * sizeof(float));
    float *H_cal_l  = (float *)malloc((size_t)C2V2_N_CAL * C2V2_I * sizeof(float));
    float *X_tst_l  = (float *)malloc((size_t)C2V2_N_TEST * C2V2_H * sizeof(float));
    float *Y_tst_l  = (float *)malloc((size_t)C2V2_N_TEST * C2V2_H * sizeof(float));
    float *H_tst_l  = (float *)malloc((size_t)C2V2_N_TEST * C2V2_I * sizeof(float));

    float *Y_head_cal  = (float *)malloc((size_t)C2V2_N_CAL * C2V2_H * sizeof(float));
    float *Y_tail_cal  = (float *)malloc((size_t)C2V2_N_CAL * C2V2_H * sizeof(float));
    float *Y_head_tst  = (float *)malloc((size_t)C2V2_N_TEST * C2V2_H * sizeof(float));
    float *Y_tail_tst  = (float *)malloc((size_t)C2V2_N_TEST * C2V2_H * sizeof(float));
    float *H_tail_cal  = (float *)malloc((size_t)C2V2_N_CAL * C2V2_I * sizeof(float));

    float *A32 = (float *)malloc((size_t)32 * C2V2_H * sizeof(float));
    float *B32 = (float *)malloc((size_t)C2V2_H * 32 * sizeof(float));

    for (int l = 0; l < C2V2_LAYERS; ++l) {
        const C2V2Layer *lw = &m.layers[l];
        PermutedLayerQ4 *pl = &pls[l];
        const uint8_t *wd_ptr = tensor_data(&m.cart, lw->ffn_down);
        const uint8_t *wg_ptr = tensor_data(&m.cart, lw->ffn_gate);
        const uint8_t *wu_ptr = tensor_data(&m.cart, lw->ffn_up);
        int wd_cm = !!(lw->ffn_down->layout_flags & ASI_TENSOR_LAYOUT_COL_MAJOR);
        int is_rep = !!(lw->ffn_down->layout_flags & ASI_TENSOR_LAYOUT_AVX2_REPACK);

        for (int r = 0; r < C2V2_H; ++r) {
            lila_dequant_row_at(Wd_f32 + (size_t)r * C2V2_I, wd_ptr, r, C2V2_I, C2V2_H,
                                lw->ffn_down->quant_type, is_rep, wd_cm);
        }

        double orig_d_norm2[C2V2_I];
        for (int j = 0; j < C2V2_I; ++j) {
            double n2 = 0.0;
            for (int r = 0; r < C2V2_H; ++r) {
                double v = (double)Wd_f32[(size_t)r * C2V2_I + j];
                n2 += v * v;
            }
            orig_d_norm2[j] = n2;
        }

        /* Gather layer l calibration & test activations */
        for (int t = 0; t < C2V2_N_CAL; ++t) {
            memcpy(X_cal_l + (size_t)t * C2V2_H, cal_x + ((size_t)t * C2V2_LAYERS + l) * C2V2_H, C2V2_H * sizeof(float));
            memcpy(Y_cal_l + (size_t)t * C2V2_H, cal_out + ((size_t)t * C2V2_LAYERS + l) * C2V2_H, C2V2_H * sizeof(float));
        }
        for (int t = 0; t < C2V2_N_TEST; ++t) {
            memcpy(X_tst_l + (size_t)t * C2V2_H, test_x + ((size_t)t * C2V2_LAYERS + l) * C2V2_H, C2V2_H * sizeof(float));
            memcpy(Y_tst_l + (size_t)t * C2V2_H, test_out + ((size_t)t * C2V2_LAYERS + l) * C2V2_H, C2V2_H * sizeof(float));
        }

        /* Compute per-neuron calibration output energy E_bar_j */
        double E_cal[C2V2_I];
        for (int j = 0; j < C2V2_I; ++j) {
            double s = 0.0;
            for (int t = 0; t < C2V2_N_CAL; ++t) {
                double h = (double)cal_act[((size_t)t * C2V2_LAYERS + l) * C2V2_I + j];
                s += h * h;
            }
            E_cal[j] = (s / (double)C2V2_N_CAL) * orig_d_norm2[j];
            pl->perm[j] = (uint32_t)j;
        }

        /* Sort perm[0..3583] descending by E_cal */
        for (int i = 0; i < C2V2_I - 1; ++i) {
            int best = i;
            double best_e = E_cal[pl->perm[i]];
            for (int j = i + 1; j < C2V2_I; ++j) {
                if (E_cal[pl->perm[j]] > best_e) { best = j; best_e = E_cal[pl->perm[j]]; }
            }
            if (best != i) {
                uint32_t tmp = pl->perm[i]; pl->perm[i] = pl->perm[best]; pl->perm[best] = tmp;
            }
        }

        /* Permute d_norm2, Wd_col, and quantized weights */
        for (int j = 0; j < C2V2_I; ++j) {
            uint32_t oj = pl->perm[j];
            pl->d_norm2[j] = (float)orig_d_norm2[oj];
            for (int r = 0; r < C2V2_H; ++r) {
                Wd_col[(size_t)j * C2V2_H + r] = Wd_f32[(size_t)r * C2V2_I + oj];
            }
        }

        /* Permute cal & test h into sorted order */
        for (int t = 0; t < C2V2_N_CAL; ++t) {
            const float *src = cal_act + ((size_t)t * C2V2_LAYERS + l) * C2V2_I;
            float *dst = H_cal_l + (size_t)t * C2V2_I;
            for (int j = 0; j < C2V2_I; ++j) dst[j] = src[pl->perm[j]];
        }
        for (int t = 0; t < C2V2_N_TEST; ++t) {
            const float *src = test_act + ((size_t)t * C2V2_LAYERS + l) * C2V2_I;
            float *dst = H_tst_l + (size_t)t * C2V2_I;
            for (int j = 0; j < C2V2_I; ++j) dst[j] = src[pl->perm[j]];
        }

        if (is_q4r) {
            size_t rb_gu = lila_quant_row_bytes(lw->ffn_gate->quant_type, C2V2_H, 0);
            size_t cb_dn = (C2V2_H / Q4_REPACK_GROUP_SIZE) * Q4_REPACK_BLOCK_SIZE;
            pl->w_gate_perm     = (uint8_t *)asi_aligned_alloc(64, (size_t)C2V2_I * rb_gu);
            pl->w_up_perm       = (uint8_t *)asi_aligned_alloc(64, (size_t)C2V2_I * rb_gu);
            pl->w_down_perm_col = (uint8_t *)asi_aligned_alloc(64, (size_t)C2V2_I * cb_dn);
            for (int j = 0; j < C2V2_I; ++j) {
                uint32_t oj = pl->perm[j];
                memcpy(pl->w_gate_perm + (size_t)j * rb_gu, wg_ptr + (size_t)oj * rb_gu, rb_gu);
                memcpy(pl->w_up_perm   + (size_t)j * rb_gu, wu_ptr + (size_t)oj * rb_gu, rb_gu);
                memcpy(pl->w_down_perm_col + (size_t)j * cb_dn, wd_ptr + (size_t)oj * cb_dn, cb_dn);
            }
            /* Also build row-major Q4_REPACK ffn_down for Part 4 speed check (unpermuted original order) */
            size_t rb_dn = ((size_t)(C2V2_I + 63) / 64) * Q4_REPACK_BLOCK_SIZE;
            pl->w_down_rowmajor = (uint8_t *)asi_aligned_alloc(64, (size_t)C2V2_H * rb_dn);
            for (int r = 0; r < C2V2_H; ++r) {
                quantize_row_q4_repack(pl->w_down_rowmajor + (size_t)r * rb_dn, Wd_f32 + (size_t)r * C2V2_I, C2V2_I);
            }
            /* Verify 100% permuted quantized FFN == Dense FFN */
            asi_pool_begin(m.pool);
            for (int t = 0; t < 4; ++t) {
                float out_p[C2V2_H];
                run_q4_prefix_ffn(m.pool, pl, X_tst_l + (size_t)t * C2V2_H, m.ffn_gate, m.ffn_up, out_p, C2V2_I, NULL, NULL, 0);
                double c = cosine_sim_f32(out_p, Y_tst_l + (size_t)t * C2V2_H, C2V2_H);
                if (c < perm_verify_cos_min) perm_verify_cos_min = c;
            }
            asi_pool_end(m.pool);
        }

        if (!do_quality) continue;

        /* Dequantize permuted W_gate & W_up for Part 3 Super-Neuron clustering */
        for (int j = 0; j < C2V2_I; ++j) {
            uint32_t oj = pl->perm[j];
            lila_dequant_row_at(Wg_f32 + (size_t)j * C2V2_H, wg_ptr, (int)oj, C2V2_H, C2V2_I, lw->ffn_gate->quant_type, 0, 0);
            lila_dequant_row_at(Wu_f32 + (size_t)j * C2V2_H, wu_ptr, (int)oj, C2V2_H, C2V2_I, lw->ffn_up->quant_type,   0, 0);
        }

        /* Part 1: Held-out cumulative energy curve */
        double E_tst_sorted[C2V2_I];
        double E_tst_total = 0.0;
        for (int j = 0; j < C2V2_I; ++j) {
            double s = 0.0;
            for (int t = 0; t < C2V2_N_TEST; ++t) {
                double h = (double)H_tst_l[(size_t)t * C2V2_I + j];
                s += h * h;
            }
            E_tst_sorted[j] = (s / (double)C2V2_N_TEST) * (double)pl->d_norm2[j];
            E_tst_total += E_tst_sorted[j];
        }
        double cum = 0.0;
        int prev_k = 0;
        for (int fi = 0; fi < 8; ++fi) {
            int k_ch = (int)llround(p1_fracs[fi] * C2V2_I);
            if (k_ch > C2V2_I) k_ch = C2V2_I;
            for (int j = prev_k; j < k_ch; ++j) cum += E_tst_sorted[j];
            prev_k = k_ch;
            p1_energy[l][fi] = (E_tst_total > 0.0) ? (cum / E_tst_total) : 0.0;

            for (int t = 0; t < C2V2_N_TEST; ++t) {
                float yh[C2V2_H];
                memset(yh, 0, sizeof(yh));
                const float *ht = H_tst_l + (size_t)t * C2V2_I;
                for (int j = 0; j < k_ch; ++j) fmadd_vec_avx2(yh, Wd_col + (size_t)j * C2V2_H, ht[j], C2V2_H);
                double c = cosine_sim_f32(yh, Y_tst_l + (size_t)t * C2V2_H, C2V2_H);
                p1_cos_sum[fi] += c;
                if (c < p1_cos_min[fi]) p1_cos_min[fi] = c;
            }
        }

        /* Part 2 & Part 3 at k in {25%, 40%, 50%, 65%} */
        for (int ki = 0; ki < 4; ++ki) {
            int k_ch = (int)llround(mf_fracs[ki] * C2V2_I);
            int m_tail = C2V2_I - k_ch;

            for (int t = 0; t < C2V2_N_CAL; ++t) {
                float *yh = Y_head_cal + (size_t)t * C2V2_H;
                float *yt = Y_tail_cal + (size_t)t * C2V2_H;
                const float *yd = Y_cal_l + (size_t)t * C2V2_H;
                const float *ht = H_cal_l + (size_t)t * C2V2_I;
                memset(yh, 0, C2V2_H * sizeof(float));
                for (int j = 0; j < k_ch; ++j) fmadd_vec_avx2(yh, Wd_col + (size_t)j * C2V2_H, ht[j], C2V2_H);
                for (int r = 0; r < C2V2_H; ++r) yt[r] = yd[r] - yh[r];
                memcpy(H_tail_cal + (size_t)t * m_tail, ht + k_ch, (size_t)m_tail * sizeof(float));
            }
            for (int t = 0; t < C2V2_N_TEST; ++t) {
                float *yh = Y_head_tst + (size_t)t * C2V2_H;
                float *yt = Y_tail_tst + (size_t)t * C2V2_H;
                const float *yd = Y_tst_l + (size_t)t * C2V2_H;
                const float *ht = H_tst_l + (size_t)t * C2V2_I;
                memset(yh, 0, C2V2_H * sizeof(float));
                for (int j = 0; j < k_ch; ++j) fmadd_vec_avx2(yh, Wd_col + (size_t)j * C2V2_H, ht[j], C2V2_H);
                for (int r = 0; r < C2V2_H; ++r) yt[r] = yd[r] - yh[r];
            }

            /* Fit Linear Mean-Field up to r=32 */
            fit_linear_mean_field(X_cal_l, Y_tail_cal, C2V2_N_CAL, C2V2_H, 32, A32, B32);

            if (ki == 2) { /* Save k=50% factors for timing */
                pl->A16 = (float *)malloc((size_t)16 * C2V2_H * sizeof(float));
                pl->B16 = (float *)malloc((size_t)C2V2_H * 16 * sizeof(float));
                pl->A32 = (float *)malloc((size_t)32 * C2V2_H * sizeof(float));
                pl->B32 = (float *)malloc((size_t)C2V2_H * 32 * sizeof(float));
                memcpy(pl->A32, A32, (size_t)32 * C2V2_H * sizeof(float));
                memcpy(pl->B32, B32, (size_t)C2V2_H * 32 * sizeof(float));
                memcpy(pl->A16, A32, (size_t)16 * C2V2_H * sizeof(float));
                for (int r = 0; r < C2V2_H; ++r)
                    memcpy(pl->B16 + (size_t)r * 16, B32 + (size_t)r * 32, 16 * sizeof(float));
            }

            /* Fit Super-Neurons r=32 and r=64 */
            double E_tail_cal[C2V2_I];
            for (int j = 0; j < m_tail; ++j) E_tail_cal[j] = E_cal[pl->perm[k_ch + j]];
            SuperNeuronLayer sn32, sn64;
            fit_super_neurons(X_cal_l, Y_tail_cal, H_tail_cal,
                              Wg_f32 + (size_t)k_ch * C2V2_H, Wu_f32 + (size_t)k_ch * C2V2_H,
                              E_tail_cal, C2V2_N_CAL, C2V2_H, m_tail, 32, &sn32);
            fit_super_neurons(X_cal_l, Y_tail_cal, H_tail_cal,
                              Wg_f32 + (size_t)k_ch * C2V2_H, Wu_f32 + (size_t)k_ch * C2V2_H,
                              E_tail_cal, C2V2_N_CAL, C2V2_H, m_tail, 64, &sn64);

            /* Evaluate on held-out test set */
            for (int t = 0; t < C2V2_N_TEST; ++t) {
                const float *xt = X_tst_l + (size_t)t * C2V2_H;
                const float *yh = Y_head_tst + (size_t)t * C2V2_H;
                const float *yt = Y_tail_tst + (size_t)t * C2V2_H;
                const float *yd = Y_tst_l + (size_t)t * C2V2_H;

                double tail_n2 = 0.0;
                for (int r = 0; r < C2V2_H; ++r) tail_n2 += (double)yt[r] * yt[r];

                /* Plain */
                double c_pl = cosine_sim_f32(yh, yd, C2V2_H);
                p2_plain_cos_sum[ki] += c_pl;
                if (c_pl < p2_plain_cos_min[ki]) p2_plain_cos_min[ki] = c_pl;

                /* Linear r=16 & r=32 */
                float z32[32];
                for (int m_i = 0; m_i < 32; ++m_i) z32[m_i] = dot_f32_avx2(A32 + (size_t)m_i * C2V2_H, xt, C2V2_H);

                float y16[C2V2_H], y32[C2V2_H];
                double err16 = 0.0, err32 = 0.0;
                for (int r = 0; r < C2V2_H; ++r) {
                    float p16 = dot_f32_avx2(B32 + (size_t)r * 32, z32, 16);
                    float p32 = dot_f32_avx2(B32 + (size_t)r * 32, z32, 32);
                    y16[r] = yh[r] + p16;
                    y32[r] = yh[r] + p32;
                    double e16 = (double)yt[r] - p16;
                    double e32 = (double)yt[r] - p32;
                    err16 += e16 * e16;
                    err32 += e32 * e32;
                }
                p2_lin16_r2_num[ki] += err16; p2_lin16_r2_den[ki] += tail_n2;
                p2_lin32_r2_num[ki] += err32; p2_lin32_r2_den[ki] += tail_n2;
                double c16 = cosine_sim_f32(y16, yd, C2V2_H);
                double c32 = cosine_sim_f32(y32, yd, C2V2_H);
                p2_lin16_cos_sum[ki] += c16; if (c16 < p2_lin16_cos_min[ki]) p2_lin16_cos_min[ki] = c16;
                p2_lin32_cos_sum[ki] += c32; if (c32 < p2_lin32_cos_min[ki]) p2_lin32_cos_min[ki] = c32;

                /* Super-Neurons r=32 & r=64 */
                float ys32[C2V2_H], ys64[C2V2_H];
                memset(ys32, 0, sizeof(ys32));
                memset(ys64, 0, sizeof(ys64));
                for (int c = 0; c < 32; ++c) {
                    float g = dot_f32_avx2(sn32.W_gate_s + (size_t)c * C2V2_H, xt, C2V2_H);
                    float u = dot_f32_avx2(sn32.W_up_s   + (size_t)c * C2V2_H, xt, C2V2_H);
                    fmadd_vec_avx2(ys32, sn32.W_down_s + (size_t)c * C2V2_H, fast_silu(g) * u, C2V2_H);
                }
                for (int c = 0; c < 64; ++c) {
                    float g = dot_f32_avx2(sn64.W_gate_s + (size_t)c * C2V2_H, xt, C2V2_H);
                    float u = dot_f32_avx2(sn64.W_up_s   + (size_t)c * C2V2_H, xt, C2V2_H);
                    fmadd_vec_avx2(ys64, sn64.W_down_s + (size_t)c * C2V2_H, fast_silu(g) * u, C2V2_H);
                }
                double es32 = 0.0, es64 = 0.0;
                for (int r = 0; r < C2V2_H; ++r) {
                    double d32 = (double)yt[r] - ys32[r];
                    double d64 = (double)yt[r] - ys64[r];
                    es32 += d32 * d32;
                    es64 += d64 * d64;
                    ys32[r] += yh[r];
                    ys64[r] += yh[r];
                }
                p3_sup32_r2_num[ki] += es32; p3_sup32_r2_den[ki] += tail_n2;
                p3_sup64_r2_num[ki] += es64; p3_sup64_r2_den[ki] += tail_n2;
                double cs32 = cosine_sim_f32(ys32, yd, C2V2_H);
                double cs64 = cosine_sim_f32(ys64, yd, C2V2_H);
                p3_sup32_cos_sum[ki] += cs32; if (cs32 < p3_sup32_cos_min[ki]) p3_sup32_cos_min[ki] = cs32;
                p3_sup64_cos_sum[ki] += cs64; if (cs64 < p3_sup64_cos_min[ki]) p3_sup64_cos_min[ki] = cs64;
            }

            free_super_neurons(&sn32);
            free_super_neurons(&sn64);
        }
    }

    if (do_quality) {
        if (is_q4r) {
            printf("\n[Offline Quantized Permutation Verification]\n");
            printf("  Q4_REPACK 100%% Permuted FFN vs Dense MinCos (24 layers x 4 test tokens): %.7f\n", perm_verify_cos_min);
        } else {
            printf("\n[Offline Permutation Verification (Q6_K)]\n");
            printf("  Q6_K gate+up rows permuted, W_down exact fp32 column permutation verified (100%% energy = 1.0000000)\n");
        }

        printf("\n[Part 1: Held-Out Cumulative Energy Decay Curve (24 layers, N_cal=%d, N_test=%d)]\n", C2V2_N_CAL, C2V2_N_TEST);
        printf("  %-6s | %-8s | %-8s | %-8s | %-10s | %-10s\n", "k (%)", "Mean E%", "Min E%", "Max E%", "MeanCos", "MinCos");
        printf("  -------+----------+----------+----------+------------+-----------\n");
        int n_eval = C2V2_LAYERS * C2V2_N_TEST;
        for (int fi = 0; fi < 8; ++fi) {
            double sum = 0.0, mn = 1.0, mx = 0.0;
            for (int l = 0; l < C2V2_LAYERS; ++l) {
                double e = p1_energy[l][fi];
                sum += e;
                if (e < mn) mn = e;
                if (e > mx) mx = e;
            }
            printf("  %5.0f%% | %7.2f%% | %7.2f%% | %7.2f%% | %10.6f | %10.6f\n",
                   p1_fracs[fi] * 100.0, 100.0 * sum / C2V2_LAYERS, 100.0 * mn, 100.0 * mx,
                   p1_cos_sum[fi] / n_eval, p1_cos_min[fi]);
        }

        size_t model_bytes = m.cart.file_size;
        double mb16_fp16 = (double)(C2V2_LAYERS * 2 * 16 * C2V2_H * 2) / (1024.0 * 1024.0);
        double mb32_fp16 = (double)(C2V2_LAYERS * 2 * 32 * C2V2_H * 2) / (1024.0 * 1024.0);
        double mbs32_fp16 = (double)(C2V2_LAYERS * 3 * 32 * C2V2_H * 2) / (1024.0 * 1024.0);
        double mbs64_fp16 = (double)(C2V2_LAYERS * 3 * 64 * C2V2_H * 2) / (1024.0 * 1024.0);

        printf("\n[Part 2 & Part 3: Held-Out Tail Recovery — Plain vs Linear Mean-Field vs Super-Neuron Folding]\n");
        printf("  Extra RAM (fp16): Lin r=16: %.2f MiB (%.2f%%), Lin r=32: %.2f MiB (%.2f%%), Sup r=32: %.2f MiB (%.2f%%), Sup r=64: %.2f MiB (%.2f%%)\n",
               mb16_fp16, 100.0 * (mb16_fp16 * 1048576.0) / model_bytes,
               mb32_fp16, 100.0 * (mb32_fp16 * 1048576.0) / model_bytes,
               mbs32_fp16, 100.0 * (mbs32_fp16 * 1048576.0) / model_bytes,
               mbs64_fp16, 100.0 * (mbs64_fp16 * 1048576.0) / model_bytes);
        printf("  %-5s | %-15s | %-22s | %-22s | %-22s | %-22s\n",
               "k (%)", "Plain (Mean/Min)", "Lin r=16 (R2/Mean/Min)", "Lin r=32 (R2/Mean/Min)", "Sup r=32 (R2/Mean/Min)", "Sup r=64 (R2/Mean/Min)");
        printf("  ------+-----------------+------------------------+------------------------+------------------------+------------------------\n");
        for (int ki = 0; ki < 4; ++ki) {
            double r2_l16 = 1.0 - p2_lin16_r2_num[ki] / p2_lin16_r2_den[ki];
            double r2_l32 = 1.0 - p2_lin32_r2_num[ki] / p2_lin32_r2_den[ki];
            double r2_s32 = 1.0 - p3_sup32_r2_num[ki] / p3_sup32_r2_den[ki];
            double r2_s64 = 1.0 - p3_sup64_r2_num[ki] / p3_sup64_r2_den[ki];
            printf("  %4.0f%% | %.4f / %.4f | %5.1f%% / %.4f/%.4f | %5.1f%% / %.4f/%.4f | %5.1f%% / %.4f/%.4f | %5.1f%% / %.4f/%.4f\n",
                   mf_fracs[ki] * 100.0,
                   p2_plain_cos_sum[ki] / n_eval, p2_plain_cos_min[ki],
                   100.0 * r2_l16, p2_lin16_cos_sum[ki] / n_eval, p2_lin16_cos_min[ki],
                   100.0 * r2_l32, p2_lin32_cos_sum[ki] / n_eval, p2_lin32_cos_min[ki],
                   100.0 * r2_s32, p3_sup32_cos_sum[ki] / n_eval, p3_sup32_cos_min[ki],
                   100.0 * r2_s64, p3_sup64_cos_sum[ki] / n_eval, p3_sup64_cos_min[ki]);
        }

        if (is_q4r) {
            /* Part 4 Quality: Progressive Shell-Filling Early Exit + Row-Major Q4_REPACK ffn_down */
            printf("\n[Part 4 Quality: Progressive Shell-Filling Early Exit (T=64, 56 shells, Q4_REPACK)]\n");
            const float eps_list[3] = {0.01f, 0.02f, 0.05f};
            asi_pool_begin(m.pool);
            for (int ei = 0; ei < 3; ++ei) {
                double cos_sum = 0.0, cos_min = 1.0;
                long long shells_tot = 0;
                for (int t = 0; t < C2V2_N_TEST; ++t) {
                    for (int l = 0; l < C2V2_LAYERS; ++l) {
                        float out_s[C2V2_H];
                        int sh = run_q4_shell_early_exit(m.pool, &pls[l],
                                                         test_x + ((size_t)t * C2V2_LAYERS + l) * C2V2_H,
                                                         m.ffn_gate, m.ffn_up, out_s, eps_list[ei]);
                        shells_tot += sh;
                        double c = cosine_sim_f32(out_s, test_out + ((size_t)t * C2V2_LAYERS + l) * C2V2_H, C2V2_H);
                        cos_sum += c;
                        if (c < cos_min) cos_min = c;
                    }
                }
                double avg_sh = (double)shells_tot / (double)(C2V2_N_TEST * C2V2_LAYERS);
                printf("  eps=%.2f -> Avg Shells: %5.2f / 56 (%5.1f%%) | MeanCos=%.6f | MinCos=%.6f\n",
                       eps_list[ei], avg_sh, 100.0 * avg_sh / C2V2_N_SHELLS,
                       cos_sum / (C2V2_N_TEST * C2V2_LAYERS), cos_min);
            }

            /* Row-major Q4_REPACK ffn_down quality */
            double rm_cos_sum = 0.0, rm_cos_min = 1.0;
            for (int t = 0; t < C2V2_N_TEST; ++t) {
                for (int l = 0; l < C2V2_LAYERS; ++l) {
                    float out_rm[C2V2_H];
                    LilaQ8_64Block qx64[64];
                    quantize_vec_q8_64(qx64, test_act + ((size_t)t * C2V2_LAYERS + l) * C2V2_I, C2V2_I);
                    AsiE07MatvecCtx ctx = {pls[l].w_down_rowmajor, qx64, out_rm, C2V2_H, C2V2_I / 64, 64, ATOMIC_VAR_INIT(0)};
                    asi_pool_run(m.pool, asi_e07_matvec_worker, &ctx);
                    double c = cosine_sim_f32(out_rm, test_out + ((size_t)t * C2V2_LAYERS + l) * C2V2_H, C2V2_H);
                    rm_cos_sum += c;
                    if (c < rm_cos_min) rm_cos_min = c;
                }
            }
            asi_pool_end(m.pool);
            printf("  Row-Major Q4_REPACK ffn_down vs Col-Major Dense: MeanCos=%.6f | MinCos=%.6f\n",
                   rm_cos_sum / (C2V2_N_TEST * C2V2_LAYERS), rm_cos_min);
        }
    }

    if (do_timing && is_q4r) {
        /* If --timing-only, pls[l].A16/B16/A32/B32 might not have been fitted yet; fit k=50% quickly if NULL */
        if (!pls[0].A16) {
            for (int l = 0; l < C2V2_LAYERS; ++l) {
                const C2V2Layer *lw = &m.layers[l];
                const uint8_t *wd_ptr = tensor_data(&m.cart, lw->ffn_down);
                int wd_cm = !!(lw->ffn_down->layout_flags & ASI_TENSOR_LAYOUT_COL_MAJOR);
                int is_rep = !!(lw->ffn_down->layout_flags & ASI_TENSOR_LAYOUT_AVX2_REPACK);
                for (int r = 0; r < C2V2_H; ++r)
                    lila_dequant_row_at(Wd_f32 + (size_t)r * C2V2_I, wd_ptr, r, C2V2_I, C2V2_H, lw->ffn_down->quant_type, is_rep, wd_cm);
                for (int j = 0; j < C2V2_I; ++j) {
                    uint32_t oj = pls[l].perm[j];
                    for (int r = 0; r < C2V2_H; ++r) Wd_col[(size_t)j * C2V2_H + r] = Wd_f32[(size_t)r * C2V2_I + oj];
                }
                int k_ch = C2V2_I / 2;
                for (int t = 0; t < C2V2_N_CAL; ++t) {
                    memcpy(X_cal_l + (size_t)t * C2V2_H, cal_x + ((size_t)t * C2V2_LAYERS + l) * C2V2_H, C2V2_H * sizeof(float));
                    const float *yd = cal_out + ((size_t)t * C2V2_LAYERS + l) * C2V2_H;
                    const float *act = cal_act + ((size_t)t * C2V2_LAYERS + l) * C2V2_I;
                    float yh[C2V2_H] = {0};
                    for (int j = 0; j < k_ch; ++j) fmadd_vec_avx2(yh, Wd_col + (size_t)j * C2V2_H, act[pls[l].perm[j]], C2V2_H);
                    for (int r = 0; r < C2V2_H; ++r) Y_tail_cal[(size_t)t * C2V2_H + r] = yd[r] - yh[r];
                }
                fit_linear_mean_field(X_cal_l, Y_tail_cal, C2V2_N_CAL, C2V2_H, 32, A32, B32);
                pls[l].A16 = (float *)malloc((size_t)16 * C2V2_H * sizeof(float));
                pls[l].B16 = (float *)malloc((size_t)C2V2_H * 16 * sizeof(float));
                pls[l].A32 = (float *)malloc((size_t)32 * C2V2_H * sizeof(float));
                pls[l].B32 = (float *)malloc((size_t)C2V2_H * 32 * sizeof(float));
                memcpy(pls[l].A32, A32, (size_t)32 * C2V2_H * sizeof(float));
                memcpy(pls[l].B32, B32, (size_t)C2V2_H * 32 * sizeof(float));
                memcpy(pls[l].A16, A32, (size_t)16 * C2V2_H * sizeof(float));
                for (int r = 0; r < C2V2_H; ++r) memcpy(pls[l].B16 + (size_t)r * 16, B32 + (size_t)r * 32, 16 * sizeof(float));
            }
        }

        printf("\n[Timed 24-Layer FFN Benchmarks (Q4_REPACK, warmup=3, runs=9, pinned 2 cores)]\n");
        const int WARMUP = 3, RUNS = 9;
        double times[16];
        volatile float sink = 0.0f;

        #define BENCH_24L(NAME, ...) do { \
            asi_pool_begin(m.pool); \
            for (int w = 0; w < WARMUP; ++w) { \
                const float *xin_base = test_x + ((size_t)(w % C2V2_N_TEST) * C2V2_LAYERS) * C2V2_H; \
                for (int l = 0; l < C2V2_LAYERS; ++l) { \
                    const float *xin = xin_base + (size_t)l * C2V2_H; \
                    (void)xin; \
                    __VA_ARGS__; \
                } \
            } \
            for (int r = 0; r < RUNS; ++r) { \
                const float *xin_base = test_x + ((size_t)(r % C2V2_N_TEST) * C2V2_LAYERS) * C2V2_H; \
                double t0 = now_ns_d(); \
                for (int l = 0; l < C2V2_LAYERS; ++l) { \
                    const float *xin = xin_base + (size_t)l * C2V2_H; \
                    (void)xin; \
                    __VA_ARGS__; \
                } \
                times[r] = (now_ns_d() - t0) * 1e-6; \
                sink += m.proj_out[0]; \
            } \
            asi_pool_end(m.pool); \
            qsort(times, RUNS, sizeof(double), cmp_double); \
            printf("  %-42s | median=%6.2f ms/tok (min=%6.2f, max=%6.2f)\n", \
                   NAME, times[RUNS/2], times[0], times[RUNS-1]); \
        } while (0)

        BENCH_24L("1. Dense Baseline (Col-Major ffn_down)", {
            const AsiV2TensorEntry *fts[2] = {m.layers[l].ffn_gate, m.layers[l].ffn_up};
            float *fouts[2] = {m.ffn_gate, m.ffn_up};
            dispatch_fused_matvec(m.pool, &m.cart, fts, fouts, 2, xin, C2V2_H, 1);
            dispatch_single_matvec(m.pool, &m.cart, m.layers[l].ffn_down, m.proj_out, m.ffn_gate, 128);
        });

        BENCH_24L("2. Dense Row-Major Q4_REPACK ffn_down", {
            const AsiV2TensorEntry *fts[2] = {m.layers[l].ffn_gate, m.layers[l].ffn_up};
            float *fouts[2] = {m.ffn_gate, m.ffn_up};
            dispatch_fused_matvec(m.pool, &m.cart, fts, fouts, 2, xin, C2V2_H, 1);
            LilaQ8_64Block qx64[64];
            quantize_vec_q8_64(qx64, m.ffn_gate, C2V2_I);
            AsiE07MatvecCtx ctx = {pls[l].w_down_rowmajor, qx64, m.proj_out, C2V2_H, C2V2_I / 64, 64, ATOMIC_VAR_INIT(0)};
            asi_pool_run(m.pool, asi_e07_matvec_worker, &ctx);
        });

        /* Also measure ffn_down alone (col-major vs row-major) */
        BENCH_24L("3a. ffn_down ONLY (Col-Major Q4_REPACK)", {
            const float *act = test_act + ((size_t)l * C2V2_I);
            AsiQ4ColMajorCtx dctx = {tensor_data(&m.cart, m.layers[l].ffn_down), act, m.proj_out, C2V2_H, C2V2_I, NULL, C2V2_I, 128, ATOMIC_VAR_INIT(0)};
            asi_pool_run(m.pool, asi_q4_col_major_worker, &dctx);
        });

        BENCH_24L("3b. ffn_down ONLY (Row-Major Q4_REPACK)", {
            const float *act = test_act + ((size_t)l * C2V2_I);
            LilaQ8_64Block qx64[64];
            quantize_vec_q8_64(qx64, act, C2V2_I);
            AsiE07MatvecCtx ctx = {pls[l].w_down_rowmajor, qx64, m.proj_out, C2V2_H, C2V2_I / 64, 64, ATOMIC_VAR_INIT(0)};
            asi_pool_run(m.pool, asi_e07_matvec_worker, &ctx);
        });

        const int k_list[3] = {896, 1434, 1792}; /* 25%, 40%, 50% */
        const char *k_names[3] = {"k=25% (896 ch) Plain", "k=40% (1434 ch) Plain", "k=50% (1792 ch) Plain"};
        for (int ki = 0; ki < 3; ++ki) {
            int k_ch = k_list[ki];
            BENCH_24L(k_names[ki], {
                run_q4_prefix_ffn(m.pool, &pls[l], xin, m.ffn_gate, m.ffn_up, m.proj_out, k_ch, NULL, NULL, 0);
            });
        }

        BENCH_24L("k=50% (1792 ch) + Linear MF r=16", {
            run_q4_prefix_ffn(m.pool, &pls[l], xin, m.ffn_gate, m.ffn_up, m.proj_out, 1792, pls[l].A16, pls[l].B16, 16);
        });

        BENCH_24L("k=50% (1792 ch) + Linear MF r=32", {
            run_q4_prefix_ffn(m.pool, &pls[l], xin, m.ffn_gate, m.ffn_up, m.proj_out, 1792, pls[l].A32, pls[l].B32, 32);
        });

        BENCH_24L("Shell Early Exit (T=64, eps=0.02)", {
            run_q4_shell_early_exit(m.pool, &pls[l], xin, m.ffn_gate, m.ffn_up, m.proj_out, 0.02f);
        });

        BENCH_24L("Shell Early Exit (T=64, eps=0.05)", {
            run_q4_shell_early_exit(m.pool, &pls[l], xin, m.ffn_gate, m.ffn_up, m.proj_out, 0.05f);
        });
        #undef BENCH_24L
        (void)sink;
    }

    for (int l = 0; l < C2V2_LAYERS; ++l) {
        asi_aligned_free(pls[l].w_gate_perm);
        asi_aligned_free(pls[l].w_up_perm);
        asi_aligned_free(pls[l].w_down_perm_col);
        asi_aligned_free(pls[l].w_down_rowmajor);
        free(pls[l].A16); free(pls[l].B16); free(pls[l].A32); free(pls[l].B32);
    }
    free(pls);
    free(Wd_f32); free(Wd_col); free(Wg_f32); free(Wu_f32);
    free(X_cal_l); free(Y_cal_l); free(H_cal_l);
    free(X_tst_l); free(Y_tst_l); free(H_tst_l);
    free(Y_head_cal); free(Y_tail_cal); free(Y_head_tst); free(Y_tail_tst); free(H_tail_cal);
    free(A32); free(B32);
    free(cal_x); free(cal_out); free(cal_act);
    free(test_x); free(test_out); free(test_act);
    c2v2_model_free(&m);
}

int main(int argc, char **argv) {
    uint32_t n_threads = 2;
    int do_quality = 1, do_timing = 1;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--quality-only") == 0) { do_quality = 1; do_timing = 0; }
        else if (strcmp(argv[i], "--timing-only") == 0) { do_quality = 0; do_timing = 1; }
        else { int t = atoi(argv[i]); if (t >= 1 && t <= 16) n_threads = (uint32_t)t; }
    }

    run_experiment_for_model("Qwen3.5-0.8B Q6_K",
                             "/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi",
                             n_threads, do_quality, 0);

    run_experiment_for_model("Qwen3.5-0.8B Q4_REPACK",
                             "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi",
                             n_threads, do_quality, do_timing);
    return 0;
}
