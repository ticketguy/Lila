/*
 * exp_m1_profiler.c — Step 0 Layer-by-Layer Roofline & Q4_REPACK Mystery Audit
 *
 * Clean standalone C11 harness inside experiments/exp_m1_roofline/ that uses the
 * production .asi loader (asi_v2.c), thread pool (asi_pool.h), SIMD kernels (q4k.h),
 * and Sieve LM head (lila_lm_head_candidate.c) over the real tensor bytes of BOTH models.
 *
 * Zero permanent modifications to source/engine/asi/.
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

#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

/* ───────────────────── Helpers copied verbatim from asi_arch.c ───────────────────── */

static void lhc_asi_dispatch(void *pool_opaque, LilaLhcTaskFn fn, void *ctx)
{
    AsiThreadPool *pool = (AsiThreadPool *)pool_opaque;
    if (pool) asi_pool_run(pool, fn, ctx);
    else fn(0, 1, ctx);
}

static inline double now_ns_d(void) { return (double)asi_monotonic_ns(); }

#if defined(__AVX2__)
static inline __m256 lila_expf_avx2(__m256 x)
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
#endif

static inline float fast_silu(float x) { return x / (1.0f + expf(-x)); }
static inline float fast_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float fast_softplus(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

static inline void fast_silu_mul_vec(float *gate, const float *up, uint32_t n)
{
    uint32_t i = 0;
#if defined(__AVX2__)
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg = _mm256_set1_ps(-0.0f);
    for (; i + 7 < n; i += 8)
    {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 u = _mm256_loadu_ps(up + i);
        __m256 e = lila_expf_avx2(_mm256_xor_ps(g, neg));
        __m256 sig = _mm256_div_ps(g, _mm256_add_ps(one, e));
        _mm256_storeu_ps(gate + i, _mm256_mul_ps(sig, u));
    }
#endif
    for (; i < n; ++i) gate[i] = fast_silu(gate[i]) * up[i];
}

static inline void fast_silu_mul_out_vec(float *out, const float *gate, uint32_t n)
{
    uint32_t i = 0;
#if defined(__AVX2__)
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg = _mm256_set1_ps(-0.0f);
    for (; i + 7 < n; i += 8)
    {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 o = _mm256_loadu_ps(out + i);
        __m256 e = lila_expf_avx2(_mm256_xor_ps(g, neg));
        __m256 sig = _mm256_div_ps(g, _mm256_add_ps(one, e));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(o, sig));
    }
#endif
    for (; i < n; ++i) out[i] *= fast_silu(gate[i]);
}

static inline float asi_softmax_f32_inplace(float *scores, uint32_t len, float max_score)
{
    float sum_exp = 0.0f;
    uint32_t p = 0;
#if defined(__AVX2__)
    __m256 vmax = _mm256_set1_ps(max_score);
    __m256 vsum = _mm256_setzero_ps();
    for (; p + 7 < len; p += 8)
    {
        __m256 e = lila_expf_avx2(_mm256_sub_ps(_mm256_loadu_ps(scores + p), vmax));
        _mm256_storeu_ps(scores + p, e);
        vsum = _mm256_add_ps(vsum, e);
    }
    sum_exp = lila_hsum_f32_avx2(vsum);
#endif
    for (; p < len; ++p)
    {
        float e = expf(scores[p] - max_score);
        scores[p] = e;
        sum_exp += e;
    }
    return 1.0f / sum_exp;
}

static inline void asi_mul_sigmoid_vec(float *oh, const float *gh, uint32_t n)
{
    uint32_t d = 0;
#if defined(__AVX2__)
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg = _mm256_set1_ps(-0.0f);
    for (; d + 7 < n; d += 8)
    {
        __m256 gv = _mm256_loadu_ps(gh + d);
        __m256 ov = _mm256_loadu_ps(oh + d);
        __m256 e = lila_expf_avx2(_mm256_xor_ps(gv, neg));
        __m256 sig = _mm256_div_ps(one, _mm256_add_ps(one, e));
        _mm256_storeu_ps(oh + d, _mm256_mul_ps(ov, sig));
    }
#endif
    for (; d < n; ++d) oh[d] *= fast_sigmoid(gh[d]);
}

static void rmsnorm(float *out, const float *x, const float *w, uint32_t n, float eps)
{
    float ss = 0.0f;
#if defined(__AVX2__)
    if ((n & 7u) == 0u)
    {
        __m256 vss = _mm256_setzero_ps();
        for (uint32_t i = 0; i < n; i += 8)
        {
            __m256 vx = _mm256_loadu_ps(x + i);
            vss = _mm256_fmadd_ps(vx, vx, vss);
        }
        ss = lila_hsum_f32_avx2(vss);
        float inv = 1.0f / sqrtf(ss / (float)n + eps);
        __m256 vinv = _mm256_set1_ps(inv);
        for (uint32_t i = 0; i < n; i += 8)
        {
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

static void apply_rope_neox_partial(float *vec, uint32_t rope_dim, uint32_t pos, float theta, const float *inv_freq)
{
    uint32_t half = rope_dim / 2;
    for (uint32_t i = 0; i < half; ++i)
    {
        float freq = inv_freq ? inv_freq[i] : (1.0f / powf(theta, (float)(2 * i) / (float)rope_dim));
        float angle = (float)pos * freq;
        float c = cosf(angle);
        float s = sinf(angle);
        float x0 = vec[i];
        float x1 = vec[i + half];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x0 * s + x1 * c;
    }
}

static inline const uint8_t *tensor_data(const AsiV2Cartridge *cart, const AsiV2TensorEntry *t)
{
    return cart->weights_data + t->data_offset;
}

static inline void asi_prefetch_row(const uint8_t *rp, size_t rb)
{
    LILA_PREFETCH(rp);
    if (rb > 256) LILA_PREFETCH(rp + 256);
}

/* ───────────────────── Production Matvec Workers ───────────────────── */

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
                             int start, int end, int bpr, uint32_t quant_type)
{
    if (quant_type == 14)
    {
        size_t rb = (size_t)bpr * Q6_K_BLOCK_SIZE;
        int i = start;
#if defined(__AVX2__)
        for (; i + 1 < end; i += 2)
        {
            const uint8_t *rp = w + (size_t)i * rb;
            if (i + 3 < end)
            {
                asi_prefetch_row(rp + 2 * rb, rb);
                asi_prefetch_row(rp + 3 * rb, rb);
            }
            q6k_dot2_q8k_avx2(rp, rp + rb, qx, bpr, &out[i], &out[i + 1]);
        }
#endif
        for (; i < end; ++i)
        {
            const uint8_t *rp = w + (size_t)i * rb;
            if (i + 2 < end) asi_prefetch_row(rp + 2 * rb, rb);
            out[i] = q6k_dot_q8k_simd(rp, qx, bpr);
        }
    }
}

static void asi_matvec_worker(int tid, int n_threads, void *vctx)
{
    (void)tid;
    AsiMatvecCtx *ctx = (AsiMatvecCtx *)vctx;
    int bpr = ctx->blocks_per_row;
    int rows = ctx->rows;
    int chunk = ctx->chunk_rows;
    if (n_threads <= 1)
    {
        asi_matvec_range(ctx->w, ctx->qx, ctx->out, 0, rows, bpr, ctx->quant_type);
        return;
    }
    for (;;)
    {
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

static void asi_fused_matvec_worker(int tid, int n_threads, void *vctx)
{
    (void)tid;
    AsiFusedMatvecCtx *ctx = (AsiFusedMatvecCtx *)vctx;
    if (n_threads <= 1)
    {
        for (int m = 0; m < ctx->n_mats; ++m)
            asi_matvec_range(ctx->w[m], ctx->qx, ctx->out[m], 0, ctx->rows[m], ctx->blocks_per_row, ctx->quant_type[m]);
        if (ctx->apply_silu_mul && ctx->n_mats == 2 && ctx->rows[0] == ctx->rows[1])
            fast_silu_mul_vec(ctx->out[0], ctx->out[1], (uint32_t)ctx->rows[0]);
        return;
    }
    if (ctx->apply_silu_mul && ctx->n_mats == 2 && ctx->rows[0] == ctx->rows[1])
    {
        int total = ctx->rows[0];
        int chunk = (total >= 256) ? 32 : 16;
        for (;;)
        {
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
    for (int m = 0; m < ctx->n_mats; ++m)
    {
        int total = ctx->rows[m];
        int chunk = (total >= 256) ? 32 : 16;
        for (;;)
        {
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

static void asi_e07_fused_matvec_worker(int tid, int n_threads, void *vctx)
{
    (void)tid;
    AsiE07FusedMatvecCtx *ctx = (AsiE07FusedMatvecCtx *)vctx;
    if (n_threads <= 1)
    {
        for (int m = 0; m < ctx->n_mats; ++m)
            q4_repack_matvec_range(ctx->out[m], ctx->w[m], ctx->qx64, 0, ctx->rows[m], ctx->n_blk64);
        if (ctx->apply_silu_mul && ctx->n_mats == 2 && ctx->rows[0] == ctx->rows[1])
            fast_silu_mul_vec(ctx->out[0], ctx->out[1], (uint32_t)ctx->rows[0]);
        return;
    }
    if (ctx->apply_silu_mul && ctx->n_mats == 2 && ctx->rows[0] == ctx->rows[1])
    {
        int total = ctx->rows[0];
        int chunk = 64;
        for (;;)
        {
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
    for (int m = 0; m < ctx->n_mats; ++m)
    {
        int total = ctx->rows[m];
        int chunk = 64;
        for (;;)
        {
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
    _Alignas(64) atomic_int next_row;
    int chunk_rows;
} AsiE07MatvecCtx;

static void asi_e07_matvec_worker(int tid, int n_threads, void *vctx)
{
    (void)tid;
    AsiE07MatvecCtx *ctx = (AsiE07MatvecCtx *)vctx;
    int rows = ctx->rows;
    if (n_threads <= 1)
    {
        q4_repack_matvec_range(ctx->out, ctx->w, ctx->qx64, 0, rows, ctx->n_blk64);
        return;
    }
    int chunk = ctx->chunk_rows;
    for (;;)
    {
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

static void asi_q4_col_major_worker(int tid, int n_threads, void *vctx)
{
    (void)tid;
    AsiQ4ColMajorCtx *ctx = (AsiQ4ColMajorCtx *)vctx;
    if (n_threads <= 1)
    {
        q4_repack_col_major_matvec_range(ctx->out, ctx->w, ctx->in, 0, ctx->total_rows,
                                         ctx->total_rows, ctx->cols,
                                         ctx->active_cols, ctx->n_active);
        return;
    }
    int chunk = ctx->chunk_rows;
    for (;;)
    {
        int start = atomic_fetch_add_explicit(&ctx->next_row, chunk, memory_order_relaxed);
        if (start >= ctx->total_rows) break;
        int end = start + chunk;
        if (end > ctx->total_rows) end = ctx->total_rows;
        q4_repack_col_major_matvec_range(ctx->out, ctx->w, ctx->in, start, end,
                                         ctx->total_rows, ctx->cols,
                                         ctx->active_cols, ctx->n_active);
    }
}

/* ───────────────────── Conv1D, DeltaNet, Full-Attn Workers ───────────────────── */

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
#if defined(__AVX2__)
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg = _mm256_set1_ps(-0.0f);
    float *qkv = ctx->qkvb;
    uint32_t ch = ch_start;
    for (; ch + 7 < ch_end; ch += 8)
    {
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
        __m256 ve = lila_expf_avx2(_mm256_xor_ps(vsum, neg));
        _mm256_storeu_ps(qkv + ch, _mm256_div_ps(vsum, _mm256_add_ps(one, ve)));
    }
    for (; ch < ch_end; ++ch)
    {
        const float *w = ctx->conv_w + (size_t)ch * 4;
        float x = qkv[ch], s0 = cs0[ch], s1 = cs1[ch], s2 = cs2[ch];
        cs0[ch] = s1; cs1[ch] = s2; cs2[ch] = x;
        qkv[ch] = fast_silu(w[3] * x + w[0] * s0 + w[1] * s1 + w[2] * s2);
    }
#else
    for (uint32_t ch = ch_start; ch < ch_end; ++ch)
    {
        const float *w = ctx->conv_w + (size_t)ch * 4;
        float x = ctx->qkvb[ch], s0 = cs0[ch], s1 = cs1[ch], s2 = cs2[ch];
        cs0[ch] = s1; cs1[ch] = s2; cs2[ch] = x;
        ctx->qkvb[ch] = fast_silu(w[3] * x + w[0] * s0 + w[1] * s1 + w[2] * s2);
    }
#endif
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
    uint32_t n_heads = ctx->n_heads;
    uint32_t k_dim = ctx->k_dim;
    uint32_t v_dim = ctx->v_dim;
    _Alignas(32) float Q_tile[256];
    _Alignas(32) float K_tile[256];
    _Alignas(32) float V_tile[256];
    _Alignas(32) float O_tile[256];

    for (uint32_t h_idx = 0;;)
    {
        uint32_t h;
        if (n_threads <= 1)
        {
            if (h_idx >= n_heads) break;
            h = h_idx++;
        }
        else
        {
            h = (uint32_t)atomic_fetch_add_explicit(&ctx->next_h, 1, memory_order_relaxed);
            if (h >= n_heads) break;
        }
        float *S = ctx->ssm_state + (size_t)h * v_dim * k_dim;
        float dt_bias_val = ctx->dt_bias[h];
        float ssm_a_val = ctx->ssm_a[h];
        const float *qkv = ctx->qkvb;
        const float *qh = qkv + (size_t)h * k_dim;
        const float *kh = qkv + ctx->inner + (size_t)h * k_dim;
        const float *vh = qkv + 2 * ctx->inner + (size_t)h * v_dim;
        __m256 vq = _mm256_setzero_ps();
        __m256 vk = _mm256_setzero_ps();
        for (uint32_t i = 0; i < k_dim; i += 8)
        {
            __m256 qv = _mm256_loadu_ps(qh + i);
            __m256 kv = _mm256_loadu_ps(kh + i);
            vq = _mm256_fmadd_ps(qv, qv, vq);
            vk = _mm256_fmadd_ps(kv, kv, vk);
        }
        float q_ss = lila_hsum_f32_avx2(vq);
        float k_ss = lila_hsum_f32_avx2(vk);
        __m256 vqi = _mm256_set1_ps(ctx->q_scale / sqrtf(q_ss + 1e-6f));
        __m256 vki = _mm256_set1_ps(1.0f / sqrtf(k_ss + 1e-6f));
        for (uint32_t i = 0; i < k_dim; i += 8)
        {
            _mm256_store_ps(Q_tile + i, _mm256_mul_ps(_mm256_loadu_ps(qh + i), vqi));
            _mm256_store_ps(K_tile + i, _mm256_mul_ps(_mm256_loadu_ps(kh + i), vki));
        }
        memcpy(V_tile, vh, v_dim * sizeof(float));
        float dt = fast_softplus(ctx->ab[h] + dt_bias_val);
        float g = expf(ssm_a_val * dt);
        float beta = fast_sigmoid(ctx->bb[h]);
        __m256 vg = _mm256_set1_ps(g);

        for (uint32_t j = 0; j < v_dim; j += 4)
        {
            float *S0 = S + (size_t)(j + 0) * k_dim;
            float *S1 = S0 + k_dim;
            float *S2 = S1 + k_dim;
            float *S3 = S2 + k_dim;
            __m256 vp0 = _mm256_setzero_ps(), vp1 = _mm256_setzero_ps();
            __m256 vp2 = _mm256_setzero_ps(), vp3 = _mm256_setzero_ps();
            for (uint32_t i = 0; i < k_dim; i += 8)
            {
                __m256 kv = _mm256_load_ps(K_tile + i);
                __m256 s0 = _mm256_mul_ps(_mm256_loadu_ps(S0 + i), vg);
                __m256 s1 = _mm256_mul_ps(_mm256_loadu_ps(S1 + i), vg);
                __m256 s2 = _mm256_mul_ps(_mm256_loadu_ps(S2 + i), vg);
                __m256 s3 = _mm256_mul_ps(_mm256_loadu_ps(S3 + i), vg);
                _mm256_storeu_ps(S0 + i, s0);
                _mm256_storeu_ps(S1 + i, s1);
                _mm256_storeu_ps(S2 + i, s2);
                _mm256_storeu_ps(S3 + i, s3);
                vp0 = _mm256_fmadd_ps(s0, kv, vp0);
                vp1 = _mm256_fmadd_ps(s1, kv, vp1);
                vp2 = _mm256_fmadd_ps(s2, kv, vp2);
                vp3 = _mm256_fmadd_ps(s3, kv, vp3);
            }
            __m256 vd0 = _mm256_set1_ps(beta * (V_tile[j + 0] - lila_hsum_f32_avx2(vp0)));
            __m256 vd1 = _mm256_set1_ps(beta * (V_tile[j + 1] - lila_hsum_f32_avx2(vp1)));
            __m256 vd2 = _mm256_set1_ps(beta * (V_tile[j + 2] - lila_hsum_f32_avx2(vp2)));
            __m256 vd3 = _mm256_set1_ps(beta * (V_tile[j + 3] - lila_hsum_f32_avx2(vp3)));
            __m256 vo0 = _mm256_setzero_ps(), vo1 = _mm256_setzero_ps();
            __m256 vo2 = _mm256_setzero_ps(), vo3 = _mm256_setzero_ps();
            for (uint32_t i = 0; i < k_dim; i += 8)
            {
                __m256 kv = _mm256_load_ps(K_tile + i);
                __m256 qv = _mm256_load_ps(Q_tile + i);
                __m256 u0 = _mm256_fmadd_ps(vd0, kv, _mm256_loadu_ps(S0 + i));
                __m256 u1 = _mm256_fmadd_ps(vd1, kv, _mm256_loadu_ps(S1 + i));
                __m256 u2 = _mm256_fmadd_ps(vd2, kv, _mm256_loadu_ps(S2 + i));
                __m256 u3 = _mm256_fmadd_ps(vd3, kv, _mm256_loadu_ps(S3 + i));
                _mm256_storeu_ps(S0 + i, u0);
                _mm256_storeu_ps(S1 + i, u1);
                _mm256_storeu_ps(S2 + i, u2);
                _mm256_storeu_ps(S3 + i, u3);
                vo0 = _mm256_fmadd_ps(u0, qv, vo0);
                vo1 = _mm256_fmadd_ps(u1, qv, vo1);
                vo2 = _mm256_fmadd_ps(u2, qv, vo2);
                vo3 = _mm256_fmadd_ps(u3, qv, vo3);
            }
            O_tile[j + 0] = lila_hsum_f32_avx2(vo0);
            O_tile[j + 1] = lila_hsum_f32_avx2(vo1);
            O_tile[j + 2] = lila_hsum_f32_avx2(vo2);
            O_tile[j + 3] = lila_hsum_f32_avx2(vo3);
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
    uint32_t hd = ctx->hd;
    uint32_t kv_dim = ctx->kv_dim;
    uint32_t n_heads = ctx->n_heads;
    uint32_t n_rep = ctx->n_rep;
    uint32_t n_kv = n_heads / n_rep;

    if (n_kv >= (uint32_t)n_threads)
    {
        float *scores_blk = ctx->thread_scores_blk + (size_t)tid * ctx->thread_scores_cap;
        _Alignas(32) float q_blk[8 * 256];
        _Alignas(32) float o_blk[8 * 256];
        _Alignas(32) float k_f32[256];
        _Alignas(32) float v_f32[256];
        for (uint32_t seq_task = 0;;)
        {
            uint32_t kvh = (n_threads <= 1)
                ? ((seq_task < n_kv) ? seq_task++ : n_kv)
                : (uint32_t)atomic_fetch_add_explicit(&ctx->next_h, 1, memory_order_relaxed);
            if (kvh >= n_kv) break;
            uint32_t h_base = kvh * n_rep;
            uint32_t stride_p = max_pos;
            float max_s[8];
            for (uint32_t r = 0; r < n_rep; ++r)
            {
                float *qh = ctx->qgb + (size_t)(h_base + r) * 2 * hd;
                float *q_dst = q_blk + (size_t)r * hd;
                rmsnorm(q_dst, qh, ctx->qn_w, hd, ctx->rms_eps);
                apply_rope_neox_partial(q_dst, ctx->rope_dim, ctx->pos_start, ctx->rope_theta, ctx->rope_inv_freq);
                max_s[r] = -1e30f;
            }
            memset(o_blk, 0, (size_t)n_rep * hd * sizeof(float));
            for (uint32_t p = 0; p < max_pos; ++p)
            {
                const uint16_t *kt = ctx->k_cache + (size_t)p * kv_dim + (size_t)kvh * hd;
                if (p + 2 < max_pos) LILA_PREFETCH(ctx->k_cache + (size_t)(p + 2) * kv_dim + (size_t)kvh * hd);
                for (uint32_t d = 0; d < hd; d += 8)
                    _mm256_store_ps(k_f32 + d, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kt + d))));
                for (uint32_t r = 0; r < n_rep; ++r)
                {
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
            for (uint32_t p = 0; p < max_pos; ++p)
            {
                const uint16_t *vt = ctx->v_cache + (size_t)p * kv_dim + (size_t)kvh * hd;
                if (p + 2 < max_pos) LILA_PREFETCH(ctx->v_cache + (size_t)(p + 2) * kv_dim + (size_t)kvh * hd);
                for (uint32_t d = 0; d < hd; d += 8)
                    _mm256_store_ps(v_f32 + d, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + d))));
                for (uint32_t r = 0; r < n_rep; ++r)
                {
                    __m256 wp = _mm256_set1_ps(scores_blk[(size_t)r * stride_p + p] * inv_sum[r]);
                    float *op = o_blk + (size_t)r * hd;
                    for (uint32_t d = 0; d < hd; d += 8)
                        _mm256_store_ps(op + d, _mm256_fmadd_ps(wp, _mm256_load_ps(v_f32 + d), _mm256_load_ps(op + d)));
                }
            }
            for (uint32_t r = 0; r < n_rep; ++r)
            {
                float *oh = ctx->aob + (size_t)(h_base + r) * hd;
                const float *gh = ctx->qgb + (size_t)(h_base + r) * 2 * hd + hd;
                memcpy(oh, o_blk + (size_t)r * hd, (size_t)hd * sizeof(float));
                asi_mul_sigmoid_vec(oh, gh, hd);
            }
        }
        return;
    }

    float *scores = ctx->thread_scores_blk + (size_t)tid * ctx->thread_scores_cap;
    _Alignas(32) float q_buf[256];
    for (uint32_t seq_h = 0;;)
    {
        uint32_t h = (n_threads <= 1)
            ? ((seq_h < n_heads) ? seq_h++ : n_heads)
            : (uint32_t)atomic_fetch_add_explicit(&ctx->next_h, 1, memory_order_relaxed);
        if (h >= n_heads) break;
        uint32_t kvh = h / n_rep;
        float *qh = ctx->qgb + (size_t)h * 2 * hd;
        const float *gh = qh + hd;
        float *oh = ctx->aob + (size_t)h * hd;
        rmsnorm(q_buf, qh, ctx->qn_w, hd, ctx->rms_eps);
        apply_rope_neox_partial(q_buf, ctx->rope_dim, ctx->pos_start, ctx->rope_theta, ctx->rope_inv_freq);
        float max_s = -1e30f;
        for (uint32_t p = 0; p < max_pos; ++p)
        {
            const uint16_t *kt = ctx->k_cache + (size_t)p * kv_dim + (size_t)kvh * hd;
            __m256 vacc = _mm256_setzero_ps();
            for (uint32_t d = 0; d < hd; d += 8)
                vacc = _mm256_fmadd_ps(_mm256_load_ps(q_buf + d), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kt + d))), vacc);
            float sc = lila_hsum_f32_avx2(vacc) * ctx->scale;
            scores[p] = sc;
            if (sc > max_s) max_s = sc;
        }
        float inv_s = asi_softmax_f32_inplace(scores, max_pos, max_s);
        memset(oh, 0, (size_t)hd * sizeof(float));
        for (uint32_t p = 0; p < max_pos; ++p)
        {
            const uint16_t *vt = ctx->v_cache + (size_t)p * kv_dim + (size_t)kvh * hd;
            __m256 vp = _mm256_set1_ps(scores[p] * inv_s);
            for (uint32_t d = 0; d < hd; d += 8)
                _mm256_storeu_ps(oh + d, _mm256_fmadd_ps(vp, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + d))), _mm256_loadu_ps(oh + d)));
        }
        asi_mul_sigmoid_vec(oh, gh, hd);
    }
}

/* ───────────────────── Model Struct & Loader ───────────────────── */

typedef struct {
    int is_full;
    const AsiV2TensorEntry *attn_norm, *post_attn_norm;
    const AsiV2TensorEntry *ffn_gate, *ffn_up, *ffn_down;
    const AsiV2TensorEntry *attn_qkv, *attn_gate, *ssm_a, *ssm_alpha, *ssm_beta, *ssm_conv1d, *ssm_dt_bias, *ssm_norm, *ssm_out;
    const AsiV2TensorEntry *attn_q, *attn_k, *attn_v, *attn_q_norm, *attn_k_norm, *attn_output;
    float *conv_state;
    float *ssm_state;
    uint16_t *k_cache, *v_cache;
} ProfLayer;

typedef struct {
    AsiV2Cartridge cart;
    const AsiV2TensorEntry *token_embd, *output_norm, *output_weight;
    ProfLayer *layers;
    LilaLhcIndex *lhc_idx;
    LilaLhcWorkspace *lhc_ws;
    uint32_t n_threads;
    uint32_t max_ctx;
    AsiThreadPool *pool;
    float *rope_inv_freq;
    float *x, *x_norm, *qkv, *z, *qg, *k, *v, *attn_out, *proj_out, *ffn_gate, *ffn_up, *alpha, *beta, *logits;
    float *thread_scores_blk;
    size_t thread_scores_cap;
    float *saved_ffn_gate[24];
} ProfModel;

static const AsiV2TensorEntry *must_t(const AsiV2Cartridge *c, const char *name)
{
    const AsiV2TensorEntry *t = asi_v2_find_tensor(c, name);
    if (!t) { fprintf(stderr, "Missing tensor %s\n", name); exit(1); }
    return t;
}

static void prof_model_init(ProfModel *pm, const char *path, uint32_t n_threads, uint32_t max_ctx)
{
    memset(pm, 0, sizeof(*pm));
    char err[256] = {0};
    if (asi_v2_open(path, &pm->cart, err, sizeof(err)) != 0)
    {
        fprintf(stderr, "asi_v2_open(%s) failed: %s\n", path, err);
        exit(1);
    }
    pm->n_threads = n_threads;
    pm->max_ctx = max_ctx;
    pm->pool = asi_pool_create((int)n_threads);
    const AsiV2ModelConfig *c = &pm->cart.config;

    pm->token_embd = must_t(&pm->cart, "token_embd.weight");
    pm->output_norm = must_t(&pm->cart, "output_norm.weight");
    pm->output_weight = asi_v2_find_tensor(&pm->cart, "output.weight");
    pm->layers = (ProfLayer *)calloc(c->n_layers, sizeof(ProfLayer));

    uint32_t qkv_dim = c->ssm_inner_size * 3;
    pm->x = (float *)asi_aligned_alloc(64, c->hidden_size * sizeof(float));
    pm->x_norm = (float *)asi_aligned_alloc(64, c->hidden_size * sizeof(float));
    pm->qkv = (float *)asi_aligned_alloc(64, qkv_dim * sizeof(float));
    pm->z = (float *)asi_aligned_alloc(64, c->ssm_inner_size * sizeof(float));
    pm->qg = (float *)asi_aligned_alloc(64, (size_t)c->n_heads * 2 * c->head_dim * sizeof(float));
    pm->k = (float *)asi_aligned_alloc(64, (size_t)c->n_kv_heads * c->head_dim * sizeof(float));
    pm->v = (float *)asi_aligned_alloc(64, (size_t)c->n_kv_heads * c->head_dim * sizeof(float));
    size_t ao = (size_t)c->n_heads * c->head_dim;
    if (c->ssm_inner_size > ao) ao = c->ssm_inner_size;
    pm->attn_out = (float *)asi_aligned_alloc(64, ao * sizeof(float));
    pm->proj_out = (float *)asi_aligned_alloc(64, c->hidden_size * sizeof(float));
    pm->ffn_gate = (float *)asi_aligned_alloc(64, c->intermediate_size * sizeof(float));
    pm->ffn_up = (float *)asi_aligned_alloc(64, c->intermediate_size * sizeof(float));
    pm->alpha = (float *)asi_aligned_alloc(64, c->ssm_time_step_rank * sizeof(float));
    pm->beta = (float *)asi_aligned_alloc(64, c->ssm_time_step_rank * sizeof(float));
    pm->logits = (float *)asi_aligned_alloc(64, c->vocab_size * sizeof(float));
    pm->thread_scores_cap = (size_t)8 * max_ctx;
    pm->thread_scores_blk = (float *)calloc(n_threads * pm->thread_scores_cap, sizeof(float));
    uint32_t half = c->rope_dim / 2;
    pm->rope_inv_freq = (float *)malloc(half * sizeof(float));
    for (uint32_t i = 0; i < half; ++i)
        pm->rope_inv_freq[i] = 1.0f / powf(c->rope_theta, (float)(2 * i) / (float)c->rope_dim);

    char nm[64];
    for (uint32_t i = 0; i < c->n_layers; ++i)
    {
        ProfLayer *lw = &pm->layers[i];
        lw->is_full = ((i + 1) % c->full_attention_interval == 0);
        snprintf(nm, sizeof(nm), "blk.%u.attn_norm.weight", i); lw->attn_norm = must_t(&pm->cart, nm);
        snprintf(nm, sizeof(nm), "blk.%u.post_attention_norm.weight", i); lw->post_attn_norm = must_t(&pm->cart, nm);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate.weight", i); lw->ffn_gate = must_t(&pm->cart, nm);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_up.weight", i); lw->ffn_up = must_t(&pm->cart, nm);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_down.weight", i); lw->ffn_down = must_t(&pm->cart, nm);
        pm->saved_ffn_gate[i] = (float *)asi_aligned_alloc(64, c->intermediate_size * sizeof(float));
        if (!lw->is_full)
        {
            snprintf(nm, sizeof(nm), "blk.%u.attn_qkv.weight", i); lw->attn_qkv = must_t(&pm->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.attn_gate.weight", i); lw->attn_gate = must_t(&pm->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_a", i); lw->ssm_a = must_t(&pm->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_alpha.weight", i); lw->ssm_alpha = must_t(&pm->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_beta.weight", i); lw->ssm_beta = must_t(&pm->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_conv1d.weight", i); lw->ssm_conv1d = must_t(&pm->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_dt.bias", i); lw->ssm_dt_bias = must_t(&pm->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_norm.weight", i); lw->ssm_norm = must_t(&pm->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_out.weight", i); lw->ssm_out = must_t(&pm->cart, nm);
            lw->conv_state = (float *)calloc((size_t)(c->ssm_conv_kernel - 1) * qkv_dim, sizeof(float));
            lw->ssm_state = (float *)calloc((size_t)c->ssm_group_count * c->ssm_state_size * (c->ssm_inner_size / c->ssm_group_count), sizeof(float));
        }
        else
        {
            snprintf(nm, sizeof(nm), "blk.%u.attn_q.weight", i); lw->attn_q = must_t(&pm->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.attn_k.weight", i); lw->attn_k = must_t(&pm->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.attn_v.weight", i); lw->attn_v = must_t(&pm->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.attn_q_norm.weight", i); lw->attn_q_norm = must_t(&pm->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.attn_k_norm.weight", i); lw->attn_k_norm = must_t(&pm->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.attn_output.weight", i); lw->attn_output = must_t(&pm->cart, nm);
            lw->k_cache = (uint16_t *)calloc((size_t)max_ctx * c->n_kv_heads * c->head_dim, sizeof(uint16_t));
            lw->v_cache = (uint16_t *)calloc((size_t)max_ctx * c->n_kv_heads * c->head_dim, sizeof(uint16_t));
        }
    }

    const AsiV2TensorEntry *lm = pm->output_weight ? pm->output_weight : pm->token_embd;
    int lm_rep = (lm->layout_flags & ASI_TENSOR_LAYOUT_AVX2_REPACK) ? 1 : 0;
    const AsiV2SectionEntry *sv = asi_v2_find_section(&pm->cart, ASI_SEC_SIEVE_SKETCH);
    if (sv && pm->cart.base)
    {
        pm->lhc_idx = lila_lhc_from_serialized(LILA_LHC_MODE_1BIT_1024, pm->cart.base + sv->offset, (size_t)sv->size,
                                              lm->quant_type, lm_rep, c->vocab_size, c->hidden_size);
    }
    if (!pm->lhc_idx)
    {
        asi_pool_begin(pm->pool);
        pm->lhc_idx = lila_lhc_build_quant_pool(LILA_LHC_MODE_1BIT_1024, tensor_data(&pm->cart, lm),
                                                lm->quant_type, lm_rep, c->vocab_size, c->hidden_size,
                                                (const float *)tensor_data(&pm->cart, pm->output_norm),
                                                lhc_asi_dispatch, pm->pool);
        asi_pool_end(pm->pool);
    }
    pm->lhc_ws = lila_lhc_workspace_create(c->vocab_size, 2048u, n_threads, 4u);
}

static void prof_model_free(ProfModel *pm)
{
    const AsiV2ModelConfig *c = &pm->cart.config;
    if (pm->lhc_ws) lila_lhc_workspace_free(pm->lhc_ws);
    if (pm->lhc_idx) lila_lhc_free(pm->lhc_idx);
    if (pm->layers)
    {
        for (uint32_t i = 0; i < c->n_layers; ++i)
        {
            free(pm->layers[i].conv_state);
            free(pm->layers[i].ssm_state);
            free(pm->layers[i].k_cache);
            free(pm->layers[i].v_cache);
            asi_aligned_free(pm->saved_ffn_gate[i]);
        }
        free(pm->layers);
    }
    asi_aligned_free(pm->x); asi_aligned_free(pm->x_norm); asi_aligned_free(pm->qkv);
    asi_aligned_free(pm->z); asi_aligned_free(pm->qg); asi_aligned_free(pm->k); asi_aligned_free(pm->v);
    asi_aligned_free(pm->attn_out); asi_aligned_free(pm->proj_out);
    asi_aligned_free(pm->ffn_gate); asi_aligned_free(pm->ffn_up);
    asi_aligned_free(pm->alpha); asi_aligned_free(pm->beta); asi_aligned_free(pm->logits);
    free(pm->thread_scores_blk);
    free(pm->rope_inv_freq);
    asi_pool_destroy(pm->pool);
    asi_v2_close(&pm->cart);
}

/* ───────────────────── Timing Accumulators ───────────────────── */

typedef struct {
    double token_embd_ms;
    double rmsnorm_ms;
    double dn_quant_ms;
    double dn_qkv_proj_ms;
    double dn_conv1d_ms;
    double dn_ssm_ms;
    double dn_out_quant_ms;
    double dn_out_ms;
    double fa_quant_ms;
    double fa_qkv_proj_ms;
    double fa_kv_gqa_ms;
    double fa_out_quant_ms;
    double fa_out_ms;
    double ffn_gu_quant_ms;
    double ffn_gu_ms;
    double ffn_down_quant_ms;
    double ffn_down_topk_ms;
    double ffn_down_ms;
    double residual_ms;
    double sieve_s1_ms;
    double sieve_s2_ms;
    double lm_head_total_ms;
    double total_tok_ms;
} OpTimings;

static void dispatch_fused_matvec(AsiThreadPool *pool, const AsiV2Cartridge *cart,
                                  const AsiV2TensorEntry **ts, float **outs, int n_mats,
                                  const float *in, int cols, int apply_silu_mul,
                                  double *quant_ns_acc, double *mv_ns_acc)
{
    double t0 = now_ns_d();
    int is_q4r = (ts[0]->quant_type == ASI_QUANT_Q4_REPACK);
    if (is_q4r)
    {
        int n_blk64 = (cols + Q4_REPACK_GROUP_SIZE - 1) / Q4_REPACK_GROUP_SIZE;
        LilaQ8_64Block qx64[64];
        quantize_vec_q8_64(qx64, in, cols);
        double t1 = now_ns_d();
        if (quant_ns_acc) *quant_ns_acc += (t1 - t0);
        AsiE07FusedMatvecCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.n_mats = n_mats;
        ctx.qx64 = qx64;
        ctx.n_blk64 = n_blk64;
        ctx.apply_silu_mul = apply_silu_mul;
        for (int m = 0; m < n_mats; ++m)
        {
            ctx.w[m] = tensor_data(cart, ts[m]);
            ctx.out[m] = outs[m];
            ctx.rows[m] = (int)ts[m]->shape[1];
            ctx.quant_type[m] = ts[m]->quant_type;
            atomic_init(&ctx.next_row[m], 0);
        }
        asi_pool_run(pool, asi_e07_fused_matvec_worker, &ctx);
        if (mv_ns_acc) *mv_ns_acc += (now_ns_d() - t1);
    }
    else
    {
        int bpr = (cols + QK_K - 1) / QK_K;
        LilaQ8KBlock qx[64];
        quantize_vec_q8k(qx, in, cols);
        double t1 = now_ns_d();
        if (quant_ns_acc) *quant_ns_acc += (t1 - t0);
        AsiFusedMatvecCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.n_mats = n_mats;
        ctx.qx = qx;
        ctx.blocks_per_row = bpr;
        ctx.apply_silu_mul = apply_silu_mul;
        for (int m = 0; m < n_mats; ++m)
        {
            ctx.w[m] = tensor_data(cart, ts[m]);
            ctx.out[m] = outs[m];
            ctx.rows[m] = (int)ts[m]->shape[1];
            ctx.quant_type[m] = ts[m]->quant_type;
            atomic_init(&ctx.next_row[m], 0);
        }
        asi_pool_run(pool, asi_fused_matvec_worker, &ctx);
        if (mv_ns_acc) *mv_ns_acc += (now_ns_d() - t1);
    }
}

static void dispatch_single_matvec(AsiThreadPool *pool, const AsiV2Cartridge *cart,
                                   const AsiV2TensorEntry *t, float *out, const float *in,
                                   float sparse_keep, int col_chunk_rows,
                                   double *quant_ns_acc, double *topk_ns_acc, double *mv_ns_acc)
{
    int cols = (int)t->shape[0];
    int rows = (int)t->shape[1];
    double t0 = now_ns_d();
    if (t->quant_type == ASI_QUANT_Q4_REPACK && (t->layout_flags & ASI_TENSOR_LAYOUT_COL_MAJOR))
    {
        uint32_t active_buf[4096];
        uint32_t *active = NULL;
        int n_active = cols;
        if (sparse_keep > 0.0f && sparse_keep < 0.999f)
        {
            n_active = asi_select_topk_abs_cols(in, cols, sparse_keep, active_buf, cols);
            active = active_buf;
        }
        double t1 = now_ns_d();
        if (topk_ns_acc) *topk_ns_acc += (t1 - t0);
        AsiQ4ColMajorCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.w = tensor_data(cart, t);
        ctx.in = in;
        ctx.out = out;
        ctx.total_rows = rows;
        ctx.cols = cols;
        ctx.active_cols = active;
        ctx.n_active = n_active;
        ctx.chunk_rows = col_chunk_rows;
        atomic_init(&ctx.next_row, 0);
        asi_pool_run(pool, asi_q4_col_major_worker, &ctx);
        if (mv_ns_acc) *mv_ns_acc += (now_ns_d() - t1);
    }
    else if (t->quant_type == ASI_QUANT_Q4_REPACK)
    {
        int n_blk64 = (cols + Q4_REPACK_GROUP_SIZE - 1) / Q4_REPACK_GROUP_SIZE;
        LilaQ8_64Block qx[64];
        quantize_vec_q8_64(qx, in, cols);
        double t1 = now_ns_d();
        if (quant_ns_acc) *quant_ns_acc += (t1 - t0);
        AsiE07MatvecCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.w = tensor_data(cart, t);
        ctx.qx64 = qx;
        ctx.out = out;
        ctx.rows = rows;
        ctx.n_blk64 = n_blk64;
        ctx.chunk_rows = (rows >= 16384) ? 512 : 64;
        atomic_init(&ctx.next_row, 0);
        asi_pool_run(pool, asi_e07_matvec_worker, &ctx);
        if (mv_ns_acc) *mv_ns_acc += (now_ns_d() - t1);
    }
    else
    {
        int bpr = (cols + QK_K - 1) / QK_K;
        LilaQ8KBlock qx[64];
        quantize_vec_q8k(qx, in, cols);
        double t1 = now_ns_d();
        if (quant_ns_acc) *quant_ns_acc += (t1 - t0);
        AsiMatvecCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.w = tensor_data(cart, t);
        ctx.qx = qx;
        ctx.out = out;
        ctx.rows = rows;
        ctx.blocks_per_row = bpr;
        ctx.quant_type = t->quant_type;
        ctx.chunk_rows = (rows >= 16384) ? 512 : 64;
        atomic_init(&ctx.next_row, 0);
        asi_pool_run(pool, asi_matvec_worker, &ctx);
        if (mv_ns_acc) *mv_ns_acc += (now_ns_d() - t1);
    }
}

static int32_t run_one_token_profiled(ProfModel *pm, int32_t token_id, uint32_t pos,
                                      float sparse_keep, OpTimings *t_out, int capture_ffn)
{
    const AsiV2Cartridge *cart = &pm->cart;
    const AsiV2ModelConfig *c = &cart->config;
    double emb_ns = 0, norm_ns = 0, dn_q_ns = 0, dn_mv_ns = 0, dn_c_ns = 0, dn_s_ns = 0;
    double dn_oq_ns = 0, dn_o_ns = 0, fa_q_ns = 0, fa_mv_ns = 0, fa_gqa_ns = 0, fa_oq_ns = 0, fa_o_ns = 0;
    double gu_q_ns = 0, gu_mv_ns = 0, fd_q_ns = 0, fd_tk_ns = 0, fd_mv_ns = 0, res_ns = 0, lm_ns = 0;

    double t_tok0 = now_ns_d();
    asi_pool_begin(pm->pool);

    double t0 = now_ns_d();
    size_t emb_rb = lila_quant_row_bytes(pm->token_embd->quant_type, (int)c->hidden_size, 0);
    lila_dequant_row(pm->x, tensor_data(cart, pm->token_embd) + (size_t)token_id * emb_rb,
                     (int)c->hidden_size, pm->token_embd->quant_type, 0);
    emb_ns += now_ns_d() - t0;

    for (uint32_t l = 0; l < c->n_layers; ++l)
    {
        ProfLayer *lw = &pm->layers[l];
        t0 = now_ns_d();
        rmsnorm(pm->x_norm, pm->x, (const float *)tensor_data(cart, lw->attn_norm), c->hidden_size, c->rms_norm_eps);
        norm_ns += now_ns_d() - t0;

        if (!lw->is_full)
        {
            const AsiV2TensorEntry *ts[4] = {lw->attn_qkv, lw->attn_gate, lw->ssm_alpha, lw->ssm_beta};
            float *outs[4] = {pm->qkv, pm->z, pm->alpha, pm->beta};
            dispatch_fused_matvec(pm->pool, cart, ts, outs, 4, pm->x_norm, (int)c->hidden_size, 0, &dn_q_ns, &dn_mv_ns);

            t0 = now_ns_d();
            uint32_t inner = c->ssm_inner_size, qkv_dim = inner * 3;
            AsiConv1dCtx cctx = {pm->qkv, lw->conv_state, (const float *)tensor_data(cart, lw->ssm_conv1d),
                                 1, qkv_dim, c->ssm_conv_kernel, c->ssm_conv_kernel - 1};
            asi_pool_run(pm->pool, asi_conv1d_worker, &cctx);
            dn_c_ns += now_ns_d() - t0;

            t0 = now_ns_d();
            uint32_t n_heads = c->ssm_group_count, k_dim = c->ssm_state_size, v_dim = inner / n_heads;
            AsiDeltaNetCtx dctx = {
                lw->ssm_state, pm->qkv, pm->z, pm->alpha, pm->beta, pm->attn_out,
                (const float *)tensor_data(cart, lw->ssm_a),
                (const float *)tensor_data(cart, lw->ssm_dt_bias),
                (const float *)tensor_data(cart, lw->ssm_norm),
                1, n_heads, k_dim, v_dim, inner, qkv_dim, c->ssm_time_step_rank,
                1.0f / sqrtf((float)k_dim), c->rms_norm_eps, ATOMIC_VAR_INIT(0)
            };
            asi_pool_run(pm->pool, asi_deltanet_worker, &dctx);
            dn_s_ns += now_ns_d() - t0;

            dispatch_single_matvec(pm->pool, cart, lw->ssm_out, pm->proj_out, pm->attn_out,
                                   1.0f, 128, &dn_oq_ns, NULL, &dn_o_ns);
            t0 = now_ns_d();
            for (uint32_t i = 0; i < c->hidden_size; ++i) pm->x[i] += pm->proj_out[i];
            res_ns += now_ns_d() - t0;
        }
        else
        {
            const AsiV2TensorEntry *ts[3] = {lw->attn_q, lw->attn_k, lw->attn_v};
            float *outs[3] = {pm->qg, pm->k, pm->v};
            dispatch_fused_matvec(pm->pool, cart, ts, outs, 3, pm->x_norm, (int)c->hidden_size, 0, &fa_q_ns, &fa_mv_ns);

            t0 = now_ns_d();
            uint32_t n_kv = c->n_kv_heads, hd = c->head_dim, kv_dim = n_kv * hd;
            const float *kn_w = (const float *)tensor_data(cart, lw->attn_k_norm);
            for (uint32_t h = 0; h < n_kv; ++h)
            {
                float *kh = pm->k + (size_t)h * hd;
                rmsnorm(kh, kh, kn_w, hd, c->rms_norm_eps);
                apply_rope_neox_partial(kh, c->rope_dim, pos, c->rope_theta, pm->rope_inv_freq);
            }
            uint16_t *k_dst = lw->k_cache + (size_t)pos * kv_dim;
            uint16_t *v_dst = lw->v_cache + (size_t)pos * kv_dim;
            for (uint32_t kv_i = 0; kv_i + 7 < kv_dim; kv_i += 8)
            {
                _mm_storeu_si128((__m128i *)(k_dst + kv_i), _mm256_cvtps_ph(_mm256_loadu_ps(pm->k + kv_i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                _mm_storeu_si128((__m128i *)(v_dst + kv_i), _mm256_cvtps_ph(_mm256_loadu_ps(pm->v + kv_i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            }
            AsiFullAttnCtx fctx = {
                pm->qg, pm->attn_out, lw->k_cache, lw->v_cache,
                (const float *)tensor_data(cart, lw->attn_q_norm), pm->rope_inv_freq,
                pm->thread_scores_blk, pm->thread_scores_cap,
                pos, c->n_heads, c->n_heads / n_kv, hd, c->n_heads * 2u * hd, kv_dim,
                c->rope_dim, c->rope_theta, c->rms_norm_eps, 1.0f / sqrtf((float)hd),
                ATOMIC_VAR_INIT(0)
            };
            asi_pool_run(pm->pool, asi_full_attn_worker, &fctx);
            fa_gqa_ns += now_ns_d() - t0;

            dispatch_single_matvec(pm->pool, cart, lw->attn_output, pm->proj_out, pm->attn_out,
                                   1.0f, 128, &fa_oq_ns, NULL, &fa_o_ns);
            t0 = now_ns_d();
            for (uint32_t i = 0; i < c->hidden_size; ++i) pm->x[i] += pm->proj_out[i];
            res_ns += now_ns_d() - t0;
        }

        t0 = now_ns_d();
        rmsnorm(pm->x_norm, pm->x, (const float *)tensor_data(cart, lw->post_attn_norm), c->hidden_size, c->rms_norm_eps);
        norm_ns += now_ns_d() - t0;

        const AsiV2TensorEntry *fts[2] = {lw->ffn_gate, lw->ffn_up};
        float *fouts[2] = {pm->ffn_gate, pm->ffn_up};
        dispatch_fused_matvec(pm->pool, cart, fts, fouts, 2, pm->x_norm, (int)c->hidden_size, 1, &gu_q_ns, &gu_mv_ns);
        if (capture_ffn) memcpy(pm->saved_ffn_gate[l], pm->ffn_gate, c->intermediate_size * sizeof(float));

        dispatch_single_matvec(pm->pool, cart, lw->ffn_down, pm->proj_out, pm->ffn_gate,
                               sparse_keep, 128, &fd_q_ns, &fd_tk_ns, &fd_mv_ns);
        t0 = now_ns_d();
        for (uint32_t i = 0; i < c->hidden_size; ++i) pm->x[i] += pm->proj_out[i];
        res_ns += now_ns_d() - t0;
    }

    t0 = now_ns_d();
    rmsnorm(pm->x_norm, pm->x, (const float *)tensor_data(cart, pm->output_norm), c->hidden_size, c->rms_norm_eps);
    norm_ns += now_ns_d() - t0;

    LilaLhcStats st_before, st_after;
    lila_lhc_get_stats(pm->lhc_ws, &st_before);
    const AsiV2TensorEntry *lm = pm->output_weight ? pm->output_weight : pm->token_embd;
    t0 = now_ns_d();
    lila_lhc_forward_pool(pm->lhc_idx, pm->lhc_ws, lhc_asi_dispatch, pm->pool,
                          tensor_data(cart, lm), pm->x_norm, pm->logits, 0);
    lm_ns += now_ns_d() - t0;
    lila_lhc_get_stats(pm->lhc_ws, &st_after);

    asi_pool_end(pm->pool);
    double t_tok1 = now_ns_d();

    if (t_out)
    {
        t_out->token_embd_ms += emb_ns * 1e-6;
        t_out->rmsnorm_ms += norm_ns * 1e-6;
        t_out->dn_quant_ms += dn_q_ns * 1e-6;
        t_out->dn_qkv_proj_ms += dn_mv_ns * 1e-6;
        t_out->dn_conv1d_ms += dn_c_ns * 1e-6;
        t_out->dn_ssm_ms += dn_s_ns * 1e-6;
        t_out->dn_out_quant_ms += dn_oq_ns * 1e-6;
        t_out->dn_out_ms += dn_o_ns * 1e-6;
        t_out->fa_quant_ms += fa_q_ns * 1e-6;
        t_out->fa_qkv_proj_ms += fa_mv_ns * 1e-6;
        t_out->fa_kv_gqa_ms += fa_gqa_ns * 1e-6;
        t_out->fa_out_quant_ms += fa_oq_ns * 1e-6;
        t_out->fa_out_ms += fa_o_ns * 1e-6;
        t_out->ffn_gu_quant_ms += gu_q_ns * 1e-6;
        t_out->ffn_gu_ms += gu_mv_ns * 1e-6;
        t_out->ffn_down_quant_ms += fd_q_ns * 1e-6;
        t_out->ffn_down_topk_ms += fd_tk_ns * 1e-6;
        t_out->ffn_down_ms += fd_mv_ns * 1e-6;
        t_out->residual_ms += res_ns * 1e-6;
        t_out->sieve_s1_ms += (st_after.stage1_ms_sum - st_before.stage1_ms_sum);
        t_out->sieve_s2_ms += (st_after.stage2_ms_sum - st_before.stage2_ms_sum);
        t_out->lm_head_total_ms += lm_ns * 1e-6;
        t_out->total_tok_ms += (t_tok1 - t_tok0) * 1e-6;
    }

    int32_t best = 0;
    float best_v = pm->logits[0];
    for (uint32_t i = 1; i < c->vocab_size; ++i)
    {
        if (pm->logits[i] > best_v) { best_v = pm->logits[i]; best = (int32_t)i; }
    }
    return best;
}

/* ───────────────────── Step 3: Mystery Audit Microbenchmarks ───────────────────── */

static int cmp_double(const void *a, const void *b)
{
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static void empty_barrier_worker(int tid, int n_threads, void *ctx)
{
    (void)tid; (void)n_threads;
    atomic_fetch_add_explicit((atomic_int *)ctx, 1, memory_order_relaxed);
}

typedef struct {
    const uint8_t *buf;
    size_t bytes;
    volatile uint64_t sink[8];
} DramRoCtx;

static void dram_ro_worker(int tid, int n_threads, void *vctx)
{
    DramRoCtx *ctx = (DramRoCtx *)vctx;
    size_t chunk = (ctx->bytes / (size_t)n_threads) & ~(size_t)63;
    const uint8_t *p = ctx->buf + (size_t)tid * chunk;
    const uint8_t *end = (tid == n_threads - 1) ? (ctx->buf + ctx->bytes) : (p + chunk);
    __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
    for (; p + 64 <= end; p += 64)
    {
        acc0 = _mm256_xor_si256(acc0, _mm256_load_si256((const __m256i *)(p + 0)));
        acc1 = _mm256_xor_si256(acc1, _mm256_load_si256((const __m256i *)(p + 32)));
    }
    __m256i tot = _mm256_xor_si256(acc0, acc1);
    ctx->sink[tid] = (uint64_t)_mm256_extract_epi64(tot, 0) ^ (uint64_t)_mm256_extract_epi64(tot, 1);
}

/* Full-row prefetch variant of Q4_REPACK matvec to test Hypothesis: prefetching +0..+256..+512 */
typedef struct {
    const uint8_t *w;
    const LilaQ8_64Block *qx64;
    float *out;
    int rows;
    int n_blk64;
    _Alignas(64) atomic_int next_row;
} Q4RFullPrefetchCtx;

static void q4r_full_prefetch_worker(int tid, int n_threads, void *vctx)
{
    (void)tid; (void)n_threads;
    Q4RFullPrefetchCtx *ctx = (Q4RFullPrefetchCtx *)vctx;
    int n_blk = ctx->n_blk64;
    size_t rb = (size_t)n_blk * Q4_REPACK_BLOCK_SIZE;
    for (;;)
    {
        int start = atomic_fetch_add_explicit(&ctx->next_row, 64, memory_order_relaxed);
        if (start >= ctx->rows) break;
        int end = start + 64;
        if (end > ctx->rows) end = ctx->rows;
        int i = start;
        for (; i + 1 < end; i += 2)
        {
            const uint8_t *rp = ctx->w + (size_t)i * rb;
            if (i + 3 < end)
            {
                for (size_t off = 0; off < rb; off += 128)
                {
                    LILA_PREFETCH(rp + 2 * rb + off);
                    LILA_PREFETCH(rp + 3 * rb + off);
                }
            }
            q4_repack_dot2_q8_64_avx2(rp, rp + rb, ctx->qx64, n_blk, &ctx->out[i], &ctx->out[i + 1]);
        }
        for (; i < end; ++i)
            ctx->out[i] = q4_repack_dot_q8_64_simd(ctx->w + (size_t)i * rb, ctx->qx64, n_blk);
    }
}

/* Test a 2-column-at-a-time or register-tiled col-major AXPY? Or test simple scalar vs AVX2 unpack vs chunk=512 */
static void audit_ffn_down_and_kernels(ProfModel *pm_q6, ProfModel *pm_q4, uint32_t n_threads)
{
    const AsiV2ModelConfig *c = &pm_q6->cart.config;
    uint32_t H = c->hidden_size;      /* 1024 */
    uint32_t I = c->intermediate_size;/* 3584 */
    int n_layers = (int)c->n_layers;  /* 24 */

    printf("\n=== STEP 3 AUDIT (threads=%u) ===\n", n_threads);

    /* 3A. Thread-pool barrier overhead (140 barriers/tok) */
    {
        AsiThreadPool *pool = asi_pool_create((int)n_threads);
        atomic_int cnt;
        asi_pool_begin(pool);
        for (int w = 0; w < 20; ++w) { atomic_init(&cnt, 0); asi_pool_run(pool, empty_barrier_worker, &cnt); }
        double samples[20];
        for (int it = 0; it < 20; ++it)
        {
            double t0 = now_ns_d();
            for (int b = 0; b < 140; ++b) { atomic_init(&cnt, 0); asi_pool_run(pool, empty_barrier_worker, &cnt); }
            samples[it] = (now_ns_d() - t0) * 1e-6;
        }
        asi_pool_end(pool);
        qsort(samples, 20, sizeof(double), cmp_double);
        printf("[M4] 140x asi_pool_run barriers: median=%.3f ms (min=%.3f, %.2f us/barrier)\n",
               samples[10], samples[0], samples[10] * 1000.0 / 140.0);
        asi_pool_destroy(pool);
    }

    /* 3B. Quantization overhead: 72 vec quantizations/tok (36x1024 + 24x2048 + ... wait exact token counts) */
    {
        /* Exact per token: 18*(1024+2048) + 6*(1024+2048) + 24*(1024) [+ 24*(3584) for Q6_K ffn_down] */
        LilaQ8KBlock q8k[64];
        LilaQ8_64Block q8_64[64];
        const float *x1024 = pm_q6->x_norm;
        const float *x2048 = pm_q6->attn_out;
        const float *x3584 = pm_q6->saved_ffn_gate[0];
        double s_q8k_nfd[20], s_q8k_fd[20], s_q864[20];
        for (int it = 0; it < 20; ++it)
        {
            double t0 = now_ns_d();
            for (int k = 0; k < 48; ++k) quantize_vec_q8k(q8k, x1024, 1024);
            for (int k = 0; k < 24; ++k) quantize_vec_q8k(q8k, x2048, 2048);
            double t1 = now_ns_d();
            for (int k = 0; k < 24; ++k) quantize_vec_q8k(q8k, x3584, 3584);
            double t2 = now_ns_d();
            for (int k = 0; k < 48; ++k) quantize_vec_q8_64(q8_64, x1024, 1024);
            for (int k = 0; k < 24; ++k) quantize_vec_q8_64(q8_64, x2048, 2048);
            double t3 = now_ns_d();
            s_q8k_nfd[it] = (t1 - t0) * 1e-6;
            s_q8k_fd[it] = (t2 - t1) * 1e-6;
            s_q864[it] = (t3 - t2) * 1e-6;
        }
        qsort(s_q8k_nfd, 20, sizeof(double), cmp_double);
        qsort(s_q8k_fd, 20, sizeof(double), cmp_double);
        qsort(s_q864, 20, sizeof(double), cmp_double);
        printf("[M3] quantize_vec_q8k (48x1024 + 24x2048): median=%.3f ms | +24x3584=%.3f ms (total=%.3f ms)\n",
               s_q8k_nfd[10], s_q8k_fd[10], s_q8k_nfd[10] + s_q8k_fd[10]);
        printf("[M3] quantize_vec_q8_64 (48x1024 + 24x2048): median=%.3f ms\n", s_q864[10]);
    }

    /* 3C. Raw DRAM Read-Only Bandwidth vs Q6_K dot2 vs Q4_REPACK dot2 on 64 MiB DRAM-resident weight buffer */
    {
        size_t q6_rows = 32768; /* ~66 MiB at 2100 B/row */
        size_t q6_rb = (H / 256) * Q6_K_BLOCK_SIZE; /* 840 B */
        size_t q6_bytes = q6_rows * q6_rb; /* 27.5 MiB -> double to 65536 rows = 55 MiB */
        q6_rows = 78000; q6_bytes = q6_rows * q6_rb; /* 65.52 MB */
        uint8_t *buf_q6 = (uint8_t *)asi_aligned_alloc(64, q6_bytes);
        /* Use real Q6_K bytes tiled from token_embd */
        const uint8_t *src_q6 = tensor_data(&pm_q6->cart, pm_q6->token_embd);
        memcpy(buf_q6, src_q6, q6_bytes);

        size_t q4_rows = 120000;
        size_t q4_rb = (H / 64) * Q4_REPACK_BLOCK_SIZE; /* 544 B */
        size_t q4_bytes = q4_rows * q4_rb; /* 65.28 MB */
        uint8_t *buf_q4 = (uint8_t *)asi_aligned_alloc(64, q4_bytes);
        const uint8_t *src_q4 = tensor_data(&pm_q4->cart, pm_q4->layers[0].ffn_gate);
        size_t src_q4_sz = pm_q4->layers[0].ffn_gate->data_size;
        for (size_t off = 0; off < q4_bytes; off += src_q4_sz)
        {
            size_t cp = (q4_bytes - off < src_q4_sz) ? (q4_bytes - off) : src_q4_sz;
            memcpy(buf_q4 + off, src_q4, cp);
        }

        float *out_f = (float *)asi_aligned_alloc(64, q4_rows * sizeof(float));
        LilaQ8KBlock qx[4]; quantize_vec_q8k(qx, pm_q6->x_norm, 1024);
        LilaQ8_64Block qx64[16]; quantize_vec_q8_64(qx64, pm_q4->x_norm, 1024);

        AsiThreadPool *pool = asi_pool_create((int)n_threads);
        asi_pool_begin(pool);

        /* DRAM RO */
        DramRoCtx dctx = {buf_q6, q6_bytes & ~(size_t)63, {0}};
        for (int w = 0; w < 2; ++w) asi_pool_run(pool, dram_ro_worker, &dctx);
        double ro_t[10], q6_t[10], q4_t[10], q4pf_t[10];
        for (int it = 0; it < 10; ++it)
        {
            double t0 = now_ns_d();
            asi_pool_run(pool, dram_ro_worker, &dctx);
            ro_t[it] = (now_ns_d() - t0) * 1e-6;
        }

        AsiMatvecCtx m6 = {buf_q6, qx, out_f, (int)q6_rows, 4, 14, ATOMIC_VAR_INIT(0), 64};
        asi_pool_run(pool, asi_matvec_worker, &m6);
        for (int it = 0; it < 10; ++it)
        {
            atomic_init(&m6.next_row, 0);
            double t0 = now_ns_d();
            asi_pool_run(pool, asi_matvec_worker, &m6);
            q6_t[it] = (now_ns_d() - t0) * 1e-6;
        }

        AsiE07MatvecCtx m4 = {buf_q4, qx64, out_f, (int)q4_rows, 16, ATOMIC_VAR_INIT(0), 64};
        asi_pool_run(pool, asi_e07_matvec_worker, &m4);
        for (int it = 0; it < 10; ++it)
        {
            atomic_init(&m4.next_row, 0);
            double t0 = now_ns_d();
            asi_pool_run(pool, asi_e07_matvec_worker, &m4);
            q4_t[it] = (now_ns_d() - t0) * 1e-6;
        }

        Q4RFullPrefetchCtx m4pf = {buf_q4, qx64, out_f, (int)q4_rows, 16, ATOMIC_VAR_INIT(0)};
        asi_pool_run(pool, q4r_full_prefetch_worker, &m4pf);
        for (int it = 0; it < 10; ++it)
        {
            atomic_init(&m4pf.next_row, 0);
            double t0 = now_ns_d();
            asi_pool_run(pool, q4r_full_prefetch_worker, &m4pf);
            q4pf_t[it] = (now_ns_d() - t0) * 1e-6;
        }

        asi_pool_end(pool);
        asi_pool_destroy(pool);

        qsort(ro_t, 10, sizeof(double), cmp_double);
        qsort(q6_t, 10, sizeof(double), cmp_double);
        qsort(q4_t, 10, sizeof(double), cmp_double);
        qsort(q4pf_t, 10, sizeof(double), cmp_double);

        printf("[M1] 65 MB DRAM_RO (_mm256_load): median=%.2f ms -> %.2f GB/s (best=%.2f GB/s)\n",
               ro_t[5], (double)dctx.bytes / (ro_t[5] * 1e6), (double)dctx.bytes / (ro_t[0] * 1e6));
        printf("[M1] 65.5 MB Q6_K dot2 (78K x 1024): median=%.2f ms -> %.2f GB/s, %.2f GFLOP/s (best=%.2f GB/s)\n",
               q6_t[5], (double)q6_bytes / (q6_t[5] * 1e6), (2.0 * (double)q6_rows * 1024.0) / (q6_t[5] * 1e6),
               (double)q6_bytes / (q6_t[0] * 1e6));
        printf("[M1] 65.3 MB Q4_REPACK dot2 (120K x 1024, +0B pf): median=%.2f ms -> %.2f GB/s, %.2f GFLOP/s (best=%.2f GB/s)\n",
               q4_t[5], (double)q4_bytes / (q4_t[5] * 1e6), (2.0 * (double)q4_rows * 1024.0) / (q4_t[5] * 1e6),
               (double)q4_bytes / (q4_t[0] * 1e6));
        printf("[M1] 65.3 MB Q4_REPACK dot2 (120K x 1024, full-row pf): median=%.2f ms -> %.2f GB/s, %.2f GFLOP/s (best=%.2f GB/s)\n",
               q4pf_t[5], (double)q4_bytes / (q4pf_t[5] * 1e6), (2.0 * (double)q4_rows * 1024.0) / (q4pf_t[5] * 1e6),
               (double)q4_bytes / (q4pf_t[0] * 1e6));

        asi_aligned_free(buf_q6);
        asi_aligned_free(buf_q4);
        asi_aligned_free(out_f);
    }

    /* 3D. ffn_down 24-layer Audit on REAL weights + REAL saved_ffn_gate activations */
    {
        AsiThreadPool *pool = asi_pool_create((int)n_threads);
        asi_pool_begin(pool);
        float out_buf[1024];
        uint32_t seq_cols[1792];
        for (int c_i = 0; c_i < 1792; ++c_i) seq_cols[c_i] = (uint32_t)c_i;

        double t_q6[15], t_cm50_tot[15], t_cm50_tk[15], t_cm50_ax[15], t_cm100[15], t_cm50_c512[15], t_cm50_seq[15], t_rm100[15];
        int active_sum = 0;
        for (int it = 0; it < 15; ++it)
        {
            double acc_q6 = 0, acc_tk = 0, acc_ax = 0, acc_100 = 0, acc_c512 = 0, acc_seq = 0, acc_rm = 0;
            int act_it = 0;
            for (int l = 0; l < n_layers; ++l)
            {
                const float *in = pm_q4->saved_ffn_gate[l];
                /* 1) Q6_K dense */
                {
                    double q_ns = 0, mv_ns = 0;
                    dispatch_single_matvec(pool, &pm_q6->cart, pm_q6->layers[l].ffn_down, out_buf, in, 1.0f, 128, &q_ns, NULL, &mv_ns);
                    acc_q6 += (q_ns + mv_ns) * 1e-6;
                }
                /* 2) Q4_REPACK col-major 50% sparse (chunk=128) */
                {
                    double tk_ns = 0, mv_ns = 0;
                    uint32_t abuf[4096];
                    double a0 = now_ns_d();
                    int na = asi_select_topk_abs_cols(in, (int)I, 0.5f, abuf, (int)I);
                    double a1 = now_ns_d();
                    tk_ns = a1 - a0;
                    act_it += na;
                    AsiQ4ColMajorCtx ctx = {tensor_data(&pm_q4->cart, pm_q4->layers[l].ffn_down), in, out_buf, (int)H, (int)I, abuf, na, 128, ATOMIC_VAR_INIT(0)};
                    asi_pool_run(pool, asi_q4_col_major_worker, &ctx);
                    mv_ns = now_ns_d() - a1;
                    acc_tk += tk_ns * 1e-6;
                    acc_ax += mv_ns * 1e-6;
                }
                /* 3) Q4_REPACK col-major 100% dense (chunk=128) */
                {
                    double a0 = now_ns_d();
                    AsiQ4ColMajorCtx ctx = {tensor_data(&pm_q4->cart, pm_q4->layers[l].ffn_down), in, out_buf, (int)H, (int)I, NULL, (int)I, 128, ATOMIC_VAR_INIT(0)};
                    asi_pool_run(pool, asi_q4_col_major_worker, &ctx);
                    acc_100 += (now_ns_d() - a0) * 1e-6;
                }
                /* 4) Q4_REPACK col-major 50% sparse (chunk=512 -> 1 pass/thread) */
                {
                    uint32_t abuf[4096];
                    int na = asi_select_topk_abs_cols(in, (int)I, 0.5f, abuf, (int)I);
                    double a0 = now_ns_d();
                    AsiQ4ColMajorCtx ctx = {tensor_data(&pm_q4->cart, pm_q4->layers[l].ffn_down), in, out_buf, (int)H, (int)I, abuf, na, 512, ATOMIC_VAR_INIT(0)};
                    asi_pool_run(pool, asi_q4_col_major_worker, &ctx);
                    acc_c512 += (now_ns_d() - a0) * 1e-6;
                }
                /* 5) Q4_REPACK col-major 50% CONTIGUOUS prefix (0..1791, chunk=128) */
                {
                    double a0 = now_ns_d();
                    AsiQ4ColMajorCtx ctx = {tensor_data(&pm_q4->cart, pm_q4->layers[l].ffn_down), in, out_buf, (int)H, (int)I, seq_cols, 1792, 128, ATOMIC_VAR_INIT(0)};
                    asi_pool_run(pool, asi_q4_col_major_worker, &ctx);
                    acc_seq += (now_ns_d() - a0) * 1e-6;
                }
                /* 6) Q4_REPACK row-major 100% dot2 (using ffn_gate weight of identical 1,949,696 B size, 3584x1024 shape) */
                {
                    /* Note: ffn_gate is shape (1024, 3584) -> 3584 rows x 1024 cols = 1,949,696 B (same bytes as 1024x3584!) */
                    double q_ns = 0, mv_ns = 0;
                    dispatch_single_matvec(pool, &pm_q4->cart, pm_q4->layers[l].ffn_gate, pm_q4->ffn_up, pm_q4->x_norm, 1.0f, 64, &q_ns, NULL, &mv_ns);
                    acc_rm += (q_ns + mv_ns) * 1e-6;
                }
            }
            active_sum = act_it;
            t_q6[it] = acc_q6;
            t_cm50_tk[it] = acc_tk;
            t_cm50_ax[it] = acc_ax;
            t_cm50_tot[it] = acc_tk + acc_ax;
            t_cm100[it] = acc_100;
            t_cm50_c512[it] = acc_c512;
            t_cm50_seq[it] = acc_seq;
            t_rm100[it] = acc_rm;
        }
        asi_pool_end(pool);
        asi_pool_destroy(pool);

        qsort(t_q6, 15, sizeof(double), cmp_double);
        qsort(t_cm50_tk, 15, sizeof(double), cmp_double);
        qsort(t_cm50_ax, 15, sizeof(double), cmp_double);
        qsort(t_cm50_tot, 15, sizeof(double), cmp_double);
        qsort(t_cm100, 15, sizeof(double), cmp_double);
        qsort(t_cm50_c512, 15, sizeof(double), cmp_double);
        qsort(t_cm50_seq, 15, sizeof(double), cmp_double);
        qsort(t_rm100, 15, sizeof(double), cmp_double);

        printf("[M2] 24x ffn_down (real weights, mean active_cols=%d/3584):\n", active_sum / 24);
        printf("     Q6_K dense row-major dot2   (68.91 MiB): median=%.2f ms (best=%.2f ms) -> %.2f GB/s\n",
               t_q6[7], t_q6[0], (72.25344) / t_q6[7]);
        printf("     Q4_REPACK col-major 50%% prod  (22.31 MiB): median=%.2f ms (topk=%.2f + axpy=%.2f, best=%.2f ms) -> %.2f GB/s\n",
               t_cm50_tot[7], t_cm50_tk[7], t_cm50_ax[7], t_cm50_tot[0], 23.396352 / t_cm50_tot[7]);
        printf("     Q4_REPACK col-major 100%% prod (44.62 MiB): median=%.2f ms (best=%.2f ms) -> %.2f GB/s\n",
               t_cm100[7], t_cm100[0], 46.792704 / t_cm100[7]);
        printf("     Q4_REPACK col-major 50%% c=512 (22.31 MiB): median=%.2f ms axpy (best=%.2f ms) -> %.2f GB/s\n",
               t_cm50_c512[7], t_cm50_c512[0], 23.396352 / t_cm50_c512[7]);
        printf("     Q4_REPACK col-major 50%% seq   (22.31 MiB): median=%.2f ms axpy (best=%.2f ms) -> %.2f GB/s\n",
               t_cm50_seq[7], t_cm50_seq[0], 23.396352 / t_cm50_seq[7]);
        printf("     Q4_REPACK row-major 100%% dot2 (44.62 MiB): median=%.2f ms (best=%.2f ms) -> %.2f GB/s\n",
               t_rm100[7], t_rm100[0], 46.792704 / t_rm100[7]);
    }
}

static void print_op_table(const char *title, uint32_t n_threads, int n_iters,
                           const OpTimings *q6, const OpTimings *q4,
                           double lm_exact_q6_ms, double lm_exact_q4_ms)
{
    double inv = 1.0 / (double)n_iters;
    /* Exact MB/tok read (10^6 bytes/MB for GB/s, also note MiB) */
    struct {
        const char *name;
        const char *fmt;
        double mb_q6;
        double mb_q4;
        double ms_q6;
        double ms_q4;
    } rows[] = {
        {"token_embd (1 row)",               "Q6_K vs Q6_K",          0.000840,   0.000840,   q6->token_embd_ms*inv, q4->token_embd_ms*inv},
        {"rmsnorm (49 calls)",               "F32 vs F32",            0.200704,   0.200704,   q6->rmsnorm_ms*inv,    q4->rmsnorm_ms*inv},
        {"DN qkv+gate+a+b (quant)",          "Q8_K vs Q8_64",         0.0,        0.0,        q6->dn_quant_ms*inv,   q4->dn_quant_ms*inv},
        {"DN qkv+gate+a+b (matvec)",         "Q6_K vs Q4_REPACK",     124.346880, 80.529408,  q6->dn_qkv_proj_ms*inv,q4->dn_qkv_proj_ms*inv},
        {"DN conv1d (18L)",                  "F32 wt+state R+W",    4.423680,   4.423680,   q6->dn_conv1d_ms*inv,  q4->dn_conv1d_ms*inv},
        {"DN ssm recurrence (18L)",          "F32 state (37.75MB)",   37.748736,  37.748736,  q6->dn_ssm_ms*inv,     q4->dn_ssm_ms*inv},
        {"DN ssm_out (quant)",               "Q8_K vs Q8_64",         0.0,        0.0,        q6->dn_out_quant_ms*inv,q4->dn_out_quant_ms*inv},
        {"DN ssm_out (matvec)",              "Q6_K vs Q4_REPACK",     30.965760,  20.054016,  q6->dn_out_ms*inv,     q4->dn_out_ms*inv},
        {"FA q+k+v (quant)",                 "Q8_K vs Q8_64",         0.0,        0.0,        q6->fa_quant_ms*inv,   q4->fa_quant_ms*inv},
        {"FA q+k+v (matvec)",                "Q6_K vs Q4_REPACK",     25.804800,  16.711680,  q6->fa_qkv_proj_ms*inv,q4->fa_qkv_proj_ms*inv},
        {"FA kv_prep + gqa (6L)",            "F16 KV cache",          0.0,        0.0,        q6->fa_kv_gqa_ms*inv,  q4->fa_kv_gqa_ms*inv},
        {"FA attn_output (quant)",           "Q8_K vs Q8_64",         0.0,        0.0,        q6->fa_out_quant_ms*inv,q4->fa_out_quant_ms*inv},
        {"FA attn_output (matvec)",          "Q6_K vs Q4_REPACK",     10.321920,  6.684672,   q6->fa_out_ms*inv,     q4->fa_out_ms*inv},
        {"FFN gate+up+SiLU*up (quant)",      "Q8_K vs Q8_64",         0.0,        0.0,        q6->ffn_gu_quant_ms*inv,q4->ffn_gu_quant_ms*inv},
        {"FFN gate+up+SiLU*up (matvec)",     "Q6_K vs Q4_REPACK",     144.506880, 93.585408,  q6->ffn_gu_ms*inv,     q4->ffn_gu_ms*inv},
        {"FFN down (quant / topk_select)",   "Q8_K vs topk50%",       0.0,        0.0,        q6->ffn_down_quant_ms*inv, q4->ffn_down_topk_ms*inv},
        {"FFN down (matvec / axpy 50%)",     "Q6_K vs Q4R_COL_50%",   72.253440,  23.396352,  q6->ffn_down_ms*inv,   q4->ffn_down_ms*inv},
        {"Residual adds (48x1024)",          "F32 vs F32",            0.0,        0.0,        q6->residual_ms*inv,   q4->residual_ms*inv},
        {"lm_head Sieve Stage-1 (1bit1024)", "Sketch (32.28 MB)",     32.281600,  32.281600,  q6->sieve_s1_ms*inv,   q4->sieve_s1_ms*inv},
        {"lm_head Sieve Stage-2 (K=2048)",   "Q6_K rows (1.72 MB)",   1.720320,   1.720320,   q6->sieve_s2_ms*inv,   q4->sieve_s2_ms*inv},
        {"lm_head Exact (ref only)",         "Q6_K (208.59 MB)",      208.588800, 208.588800, lm_exact_q6_ms,      lm_exact_q4_ms},
    };

    printf("\n=== %s (threads=%u, mean over %d warm tokens) ===\n", title, n_threads, n_iters);
    printf("%-32s | %-18s | %11s | %11s | %9s | %9s | %10s | %10s\n",
           "Operator", "Format (Q6 vs Q4R)", "MB/tok(Q6)", "MB/tok(Q4R)", "ms(Q6)", "ms(Q4R)", "GB/s(Q6)", "GB/s(Q4R)");
    printf("---------------------------------------------------------------------------------------------------------------------------------\n");
    int n_rows = (int)(sizeof(rows) / sizeof(rows[0]));
    for (int i = 0; i < n_rows; ++i)
    {
        double gb_q6 = (rows[i].mb_q6 > 0 && rows[i].ms_q6 > 0) ? (rows[i].mb_q6 / rows[i].ms_q6) : 0.0;
        double gb_q4 = (rows[i].mb_q4 > 0 && rows[i].ms_q4 > 0) ? (rows[i].mb_q4 / rows[i].ms_q4) : 0.0;
        printf("%-32s | %-18s | %11.3f | %11.3f | %9.3f | %9.3f | %10.2f | %10.2f\n",
               rows[i].name, rows[i].fmt, rows[i].mb_q6, rows[i].mb_q4,
               rows[i].ms_q6, rows[i].ms_q4, gb_q6, gb_q4);
    }
    double tot_mb_q6 = 408.199680 + 32.281600 + 1.720320;
    double tot_mb_q4 = 240.961536 + 32.281600 + 1.720320;
    double tot_ms_q6 = q6->total_tok_ms * inv;
    double tot_ms_q4 = q4->total_tok_ms * inv;
    printf("---------------------------------------------------------------------------------------------------------------------------------\n");
    printf("%-32s | %-18s | %11.3f | %11.3f | %9.3f | %9.3f | %10.2f | %10.2f\n",
           "TOTAL B=1 Decode (with Sieve)", "End-to-End", tot_mb_q6, tot_mb_q4,
           tot_ms_q6, tot_ms_q4, tot_mb_q6 / tot_ms_q6, tot_mb_q4 / tot_ms_q4);
    printf("Throughput: Q6_K = %.2f tok/s | Q4_REPACK = %.2f tok/s\n",
           1000.0 / tot_ms_q6, 1000.0 / tot_ms_q4);
}

static double bench_exact_lm_head(ProfModel *pm)
{
    const AsiV2TensorEntry *lm = pm->output_weight ? pm->output_weight : pm->token_embd;
    asi_pool_begin(pm->pool);
    double q_ns = 0, mv_ns = 0;
    dispatch_single_matvec(pm->pool, &pm->cart, lm, pm->logits, pm->x_norm, 1.0f, 512, &q_ns, NULL, &mv_ns);
    double times[5];
    for (int it = 0; it < 5; ++it)
    {
        q_ns = 0; mv_ns = 0;
        dispatch_single_matvec(pm->pool, &pm->cart, lm, pm->logits, pm->x_norm, 1.0f, 512, &q_ns, NULL, &mv_ns);
        times[it] = (q_ns + mv_ns) * 1e-6;
    }
    asi_pool_end(pm->pool);
    qsort(times, 5, sizeof(double), cmp_double);
    return times[2];
}

int main(int argc, char **argv)
{
    const char *path_q6 = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi";
    const char *path_q4 = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi";
    int threads_list[2] = {2, 4};
    int n_threads_cnt = 2;
    int warmup = 8;
    int n_iters = 24;
    if (argc >= 2 && atoi(argv[1]) > 0) { threads_list[0] = atoi(argv[1]); n_threads_cnt = 1; }

    char cpu_buf[128] = {0};
    asi_cpu_feature_string(cpu_buf, sizeof(cpu_buf));
    printf("Exp M1 Profiler | CPU: %s | warmup=%d | iters=%d\n", cpu_buf, warmup, n_iters);

    for (int ti = 0; ti < n_threads_cnt; ++ti)
    {
        uint32_t nt = (uint32_t)threads_list[ti];
        ProfModel pm_q6, pm_q4;
        prof_model_init(&pm_q6, path_q6, nt, 256);
        prof_model_init(&pm_q4, path_q4, nt, 256);

        int32_t tok = 9707;
        for (int w = 0; w < warmup; ++w)
            tok = run_one_token_profiled(&pm_q6, tok, (uint32_t)w, 1.0f, NULL, w == warmup - 1);
        OpTimings t_q6 = {0};
        for (int it = 0; it < n_iters; ++it)
            tok = run_one_token_profiled(&pm_q6, tok, (uint32_t)(warmup + it), 1.0f, &t_q6, 0);
        double lm_ex_q6 = bench_exact_lm_head(&pm_q6);

        tok = 9707;
        for (int w = 0; w < warmup; ++w)
            tok = run_one_token_profiled(&pm_q4, tok, (uint32_t)w, 0.5f, NULL, w == warmup - 1);
        OpTimings t_q4 = {0};
        for (int it = 0; it < n_iters; ++it)
            tok = run_one_token_profiled(&pm_q4, tok, (uint32_t)(warmup + it), 0.5f, &t_q4, 0);
        double lm_ex_q4 = bench_exact_lm_head(&pm_q4);

        print_op_table("STEP 2: B=1 OPERATOR ROOFLINE", nt, n_iters, &t_q6, &t_q4, lm_ex_q6, lm_ex_q4);
        audit_ffn_down_and_kernels(&pm_q6, &pm_q4, nt);

        prof_model_free(&pm_q6);
        prof_model_free(&pm_q4);
    }
    return 0;
}
