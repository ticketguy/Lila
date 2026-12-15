#include "e08_common.h"
#include <omp.h>

/*
 * Exp 8G: ChunkWY-32 v2 Breakthrough (`[ISOLATED PROTOTYPE]`)
 *
 * Head-to-head evaluation on Qwen3.5-0.8B DeltaNet geometry:
 *   n_layers = 18, n_heads = 16, k_dim = 128, v_dim = 128 (inner = 2048, qkv_dim = 6144)
 *   Batch prefill lengths: B = 64, 256, 512 (pinned to OMP_NUM_THREADS=2).
 *
 * Baselines & Candidates:
 *   A  : Exact v2.3 4-row AVX2 sequential DeltaNet (CHUNKWY=0)
 *   B  : Old E07 ChunkWY-32 (CHUNKWY=1: ~168 KiB per-call alloc + S_T transpose + 8x small GEMMs)
 *   C0 : ChunkWY-8  L1-Fused (C=8,  zero-alloc L1-resident scratchpad, V_BLK=16)
 *   C1 : ChunkWY-16 L1-Fused (C=16, zero-alloc <32 KiB L1-resident scratchpad, V_BLK=16)
 *   C2 : ChunkWY-32 L1-Fused (C=32, zero-alloc L1-fused tiled microkernel, V_BLK=16)
 */

#define DN_LAYERS 18u
#define DN_HEADS  16u
#define DN_KDIM   128u
#define DN_VDIM   128u
#define DN_INNER  (DN_HEADS * DN_VDIM)
#define DN_QKVDIM (3u * DN_INNER)
#define DN_RMS_EPS 1e-6f

/* ─────────────────────────── Math & Vector Helpers ─────────────────────────── */

#if defined(__AVX2__) && defined(__FMA__)
static inline float lila_hsum_f32_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline __m128 hsum4_avx2(__m256 v0, __m256 v1, __m256 v2, __m256 v3) {
    __m256 t0 = _mm256_hadd_ps(v0, v1);
    __m256 t1 = _mm256_hadd_ps(v2, v3);
    __m256 t2 = _mm256_hadd_ps(t0, t1);
    return _mm_add_ps(_mm256_castps256_ps128(t2), _mm256_extractf128_ps(t2, 1));
}

static inline __m256 lila_expf_avx2(__m256 x) {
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

static inline float fast_silu(float x) {
    return x / (1.0f + expf(-x));
}

static inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float fast_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

static inline void fast_silu_mul_out_vec(float *out, const float *gate, uint32_t n) {
    uint32_t i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg = _mm256_set1_ps(-0.0f);
    for (; i + 7 < n; i += 8) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 o = _mm256_loadu_ps(out + i);
        __m256 e = lila_expf_avx2(_mm256_xor_ps(g, neg));
        __m256 sig = _mm256_div_ps(g, _mm256_add_ps(one, e));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(o, sig));
    }
#endif
    for (; i < n; ++i) {
        out[i] *= fast_silu(gate[i]);
    }
}

static void rmsnorm(float *out, const float *x, const float *w, uint32_t n, float eps) {
    float ss = 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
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

static inline void rmsnorm_silu_vec(float *oh, const float *x, const float *w, const float *zh, uint32_t n, float eps) {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 vss = _mm256_setzero_ps();
    for (uint32_t i = 0; i < n; i += 8) {
        __m256 vx = _mm256_load_ps(x + i);
        vss = _mm256_fmadd_ps(vx, vx, vss);
    }
    float inv = 1.0f / sqrtf(lila_hsum_f32_avx2(vss) / (float)n + eps);
    __m256 vinv = _mm256_set1_ps(inv);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg = _mm256_set1_ps(-0.0f);
    for (uint32_t i = 0; i < n; i += 8) {
        __m256 vx = _mm256_load_ps(x + i);
        __m256 vw = _mm256_loadu_ps(w + i);
        __m256 g = _mm256_loadu_ps(zh + i);
        __m256 norm_v = _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw);
        __m256 e = lila_expf_avx2(_mm256_xor_ps(g, neg));
        __m256 silu = _mm256_div_ps(g, _mm256_add_ps(one, e));
        _mm256_storeu_ps(oh + i, _mm256_mul_ps(norm_v, silu));
    }
#else
    rmsnorm(oh, x, w, n, eps);
    fast_silu_mul_out_vec(oh, zh, n);
#endif
}

/* ─────────────────────────── Layer Context ─────────────────────────── */

typedef struct {
    float *ssm_state;       /* [n_heads * v_dim * k_dim] */
    const float *qkvb;      /* [B * qkv_dim] */
    const float *zb;        /* [B * inner] */
    const float *ab;        /* [B * ssm_r] */
    const float *bb;        /* [B * ssm_r] */
    float *aob;             /* [B * inner] */
    const float *ssm_a;     /* [n_heads] */
    const float *dt_bias;   /* [n_heads] */
    const float *ssm_norm_w;/* [v_dim] */
    uint32_t B;
    uint32_t n_heads;
    uint32_t k_dim;
    uint32_t v_dim;
    uint32_t inner;
    uint32_t qkv_dim;
    uint32_t ssm_r;
    float q_scale;
    float rms_eps;
} DnLayerArgs;

/* ─────────────────────────── Baseline A: v2.3 Sequential (CHUNKWY=0) ─────────────────────────── */

static void dn_layer_v23_seq(const DnLayerArgs *ctx) {
    const uint32_t n_heads = ctx->n_heads;
    const uint32_t k_dim = ctx->k_dim;
    const uint32_t v_dim = ctx->v_dim;

#pragma omp parallel
    {
#if defined(__AVX2__) && defined(__FMA__)
        const uint32_t dt_t = 32u;
        _Alignas(32) float Q_tile[4096];
        _Alignas(32) float K_tile[4096];
        _Alignas(32) float V_tile[4096];
        _Alignas(32) float O_tile[4096];
        float g_arr[32], beta_arr[32];

#pragma omp for schedule(dynamic, 1)
        for (uint32_t h = 0; h < n_heads; ++h) {
            float *S = ctx->ssm_state + (size_t)h * v_dim * k_dim;
            float dt_bias_val = ctx->dt_bias[h];
            float ssm_a_val = ctx->ssm_a[h];

            for (uint32_t t0 = 0; t0 < ctx->B; t0 += dt_t) {
                uint32_t nt = ctx->B - t0;
                if (nt > dt_t) nt = dt_t;

                for (uint32_t tc = 0; tc < nt; ++tc) {
                    uint32_t t = t0 + tc;
                    const float *qkv = ctx->qkvb + (size_t)t * ctx->qkv_dim;
                    const float *qh = qkv + (size_t)h * k_dim;
                    const float *kh = qkv + ctx->inner + (size_t)h * k_dim;
                    const float *vh = qkv + 2 * ctx->inner + (size_t)h * v_dim;
                    float *qp = Q_tile + (size_t)tc * k_dim;
                    float *kp = K_tile + (size_t)tc * k_dim;
                    float *vp = V_tile + (size_t)tc * v_dim;

                    __m256 vq = _mm256_setzero_ps();
                    __m256 vk = _mm256_setzero_ps();
                    for (uint32_t i = 0; i < k_dim; i += 8) {
                        __m256 qv = _mm256_loadu_ps(qh + i);
                        __m256 kv = _mm256_loadu_ps(kh + i);
                        vq = _mm256_fmadd_ps(qv, qv, vq);
                        vk = _mm256_fmadd_ps(kv, kv, vk);
                    }
                    float q_ss = lila_hsum_f32_avx2(vq);
                    float k_ss = lila_hsum_f32_avx2(vk);
                    __m256 vqi = _mm256_set1_ps(ctx->q_scale / sqrtf(q_ss + 1e-6f));
                    __m256 vki = _mm256_set1_ps(1.0f / sqrtf(k_ss + 1e-6f));
                    for (uint32_t i = 0; i < k_dim; i += 8) {
                        _mm256_store_ps(qp + i, _mm256_mul_ps(_mm256_loadu_ps(qh + i), vqi));
                        _mm256_store_ps(kp + i, _mm256_mul_ps(_mm256_loadu_ps(kh + i), vki));
                    }
                    memcpy(vp, vh, v_dim * sizeof(float));

                    float alpha_val = ctx->ab[(size_t)t * ctx->ssm_r + h];
                    float beta_raw = ctx->bb[(size_t)t * ctx->ssm_r + h];
                    float dt = fast_softplus(alpha_val + dt_bias_val);
                    g_arr[tc] = expf(ssm_a_val * dt);
                    beta_arr[tc] = fast_sigmoid(beta_raw);
                }

                for (uint32_t j = 0; j < v_dim; j += 4) {
                    float *S0 = S + (size_t)(j + 0) * k_dim;
                    float *S1 = S0 + k_dim;
                    float *S2 = S1 + k_dim;
                    float *S3 = S2 + k_dim;
                    for (uint32_t tc = 0; tc < nt; ++tc) {
                        const float *kp = K_tile + (size_t)tc * k_dim;
                        const float *qp = Q_tile + (size_t)tc * k_dim;
                        const float *vp = V_tile + (size_t)tc * v_dim + j;
                        float *op = O_tile + (size_t)tc * v_dim + j;
                        __m256 vg = _mm256_set1_ps(g_arr[tc]);
                        float beta = beta_arr[tc];

                        __m256 vp0 = _mm256_setzero_ps(), vp1 = _mm256_setzero_ps();
                        __m256 vp2 = _mm256_setzero_ps(), vp3 = _mm256_setzero_ps();
                        for (uint32_t i = 0; i < k_dim; i += 8) {
                            __m256 kv = _mm256_load_ps(kp + i);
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
                        __m256 vd0 = _mm256_set1_ps(beta * (vp[0] - lila_hsum_f32_avx2(vp0)));
                        __m256 vd1 = _mm256_set1_ps(beta * (vp[1] - lila_hsum_f32_avx2(vp1)));
                        __m256 vd2 = _mm256_set1_ps(beta * (vp[2] - lila_hsum_f32_avx2(vp2)));
                        __m256 vd3 = _mm256_set1_ps(beta * (vp[3] - lila_hsum_f32_avx2(vp3)));

                        __m256 vo0 = _mm256_setzero_ps(), vo1 = _mm256_setzero_ps();
                        __m256 vo2 = _mm256_setzero_ps(), vo3 = _mm256_setzero_ps();
                        for (uint32_t i = 0; i < k_dim; i += 8) {
                            __m256 kv = _mm256_load_ps(kp + i);
                            __m256 qv = _mm256_load_ps(qp + i);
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
                        op[0] = lila_hsum_f32_avx2(vo0);
                        op[1] = lila_hsum_f32_avx2(vo1);
                        op[2] = lila_hsum_f32_avx2(vo2);
                        op[3] = lila_hsum_f32_avx2(vo3);
                    }
                }

                for (uint32_t tc = 0; tc < nt; ++tc) {
                    uint32_t t = t0 + tc;
                    float *oh = ctx->aob + (size_t)t * ctx->inner + (size_t)h * v_dim;
                    const float *zh = ctx->zb + (size_t)t * ctx->inner + (size_t)h * v_dim;
                    rmsnorm(oh, O_tile + (size_t)tc * v_dim, ctx->ssm_norm_w, v_dim, ctx->rms_eps);
                    fast_silu_mul_out_vec(oh, zh, v_dim);
                }
            }
        }
#else
        float q_norm[DN_KDIM], k_norm[DN_KDIM], o_tmp[DN_VDIM];
#pragma omp for schedule(dynamic, 1)
        for (uint32_t h = 0; h < n_heads; ++h) {
            float *S = ctx->ssm_state + (size_t)h * v_dim * k_dim;
            float dt_bias_val = ctx->dt_bias[h];
            float ssm_a_val = ctx->ssm_a[h];
            for (uint32_t t = 0; t < ctx->B; ++t) {
                const float *qkv = ctx->qkvb + (size_t)t * ctx->qkv_dim;
                const float *qh = qkv + (size_t)h * k_dim;
                const float *kh = qkv + ctx->inner + (size_t)h * k_dim;
                const float *vh = qkv + 2 * ctx->inner + (size_t)h * v_dim;
                const float *zh = ctx->zb + (size_t)t * ctx->inner + (size_t)h * v_dim;
                float *oh = ctx->aob + (size_t)t * ctx->inner + (size_t)h * v_dim;

                float q_ss = 0.0f, k_ss = 0.0f;
                for (uint32_t i = 0; i < k_dim; ++i) {
                    q_ss += qh[i] * qh[i];
                    k_ss += kh[i] * kh[i];
                }
                float q_inv = ctx->q_scale / sqrtf(q_ss + 1e-6f);
                float k_inv = 1.0f / sqrtf(k_ss + 1e-6f);
                for (uint32_t i = 0; i < k_dim; ++i) {
                    q_norm[i] = qh[i] * q_inv;
                    k_norm[i] = kh[i] * k_inv;
                }

                float dt = fast_softplus(ctx->ab[(size_t)t * ctx->ssm_r + h] + dt_bias_val);
                float g = expf(ssm_a_val * dt);
                float beta = fast_sigmoid(ctx->bb[(size_t)t * ctx->ssm_r + h]);

                for (uint32_t j = 0; j < v_dim; ++j) {
                    float *Sj = S + (size_t)j * k_dim;
                    float pred = 0.0f;
                    for (uint32_t i = 0; i < k_dim; ++i) {
                        Sj[i] *= g;
                        pred += Sj[i] * k_norm[i];
                    }
                    float delta = beta * (vh[j] - pred);
                    float outv = 0.0f;
                    for (uint32_t i = 0; i < k_dim; ++i) {
                        Sj[i] += delta * k_norm[i];
                        outv += Sj[i] * q_norm[i];
                    }
                    o_tmp[j] = outv;
                }
                rmsnorm(oh, o_tmp, ctx->ssm_norm_w, v_dim, ctx->rms_eps);
                fast_silu_mul_out_vec(oh, zh, v_dim);
            }
        }
#endif
    }
}

/* ─────────────────────────── Baseline B: Old E07 ChunkWY-32 (CHUNKWY=1) ─────────────────────────── */

#if defined(__AVX2__) && defined(__FMA__)
static inline void asi_kernel_6x16_f32_avx2(int kc,
                                            const float *a0, const float *a1, const float *a2,
                                            const float *a3, const float *a4, const float *a5,
                                            const float *Bp,
                                            float *c0, float *c1, float *c2,
                                            float *c3, float *c4, float *c5,
                                            float beta, int n_cnt) {
    __m256 r00, r01, r10, r11, r20, r21, r30, r31, r40, r41, r50, r51;
    if (beta == 0.0f) {
        r00 = _mm256_setzero_ps(); r01 = _mm256_setzero_ps();
        r10 = _mm256_setzero_ps(); r11 = _mm256_setzero_ps();
        r20 = _mm256_setzero_ps(); r21 = _mm256_setzero_ps();
        r30 = _mm256_setzero_ps(); r31 = _mm256_setzero_ps();
        r40 = _mm256_setzero_ps(); r41 = _mm256_setzero_ps();
        r50 = _mm256_setzero_ps(); r51 = _mm256_setzero_ps();
    } else if (n_cnt == 16) {
        r00 = _mm256_loadu_ps(c0); r01 = _mm256_loadu_ps(c0 + 8);
        r10 = _mm256_loadu_ps(c1); r11 = _mm256_loadu_ps(c1 + 8);
        r20 = _mm256_loadu_ps(c2); r21 = _mm256_loadu_ps(c2 + 8);
        r30 = _mm256_loadu_ps(c3); r31 = _mm256_loadu_ps(c3 + 8);
        r40 = _mm256_loadu_ps(c4); r41 = _mm256_loadu_ps(c4 + 8);
        r50 = _mm256_loadu_ps(c5); r51 = _mm256_loadu_ps(c5 + 8);
    } else {
        _Alignas(32) float tmp_in[16] = {0};
        float *cs[6] = {c0, c1, c2, c3, c4, c5};
        __m256 tlo[6], thi[6];
        for (int i = 0; i < 6; ++i) {
            memcpy(tmp_in, cs[i], (size_t)n_cnt * sizeof(float));
            tlo[i] = _mm256_load_ps(tmp_in);
            thi[i] = _mm256_load_ps(tmp_in + 8);
        }
        r00 = tlo[0]; r01 = thi[0]; r10 = tlo[1]; r11 = thi[1]; r20 = tlo[2]; r21 = thi[2];
        r30 = tlo[3]; r31 = thi[3]; r40 = tlo[4]; r41 = thi[4]; r50 = tlo[5]; r51 = thi[5];
    }

    for (int k = 0; k < kc; ++k) {
        __m256 b0 = _mm256_load_ps(Bp + k * 16);
        __m256 b1 = _mm256_load_ps(Bp + k * 16 + 8);
        __m256 va;
        va = _mm256_broadcast_ss(a0 + k); r00 = _mm256_fmadd_ps(va, b0, r00); r01 = _mm256_fmadd_ps(va, b1, r01);
        va = _mm256_broadcast_ss(a1 + k); r10 = _mm256_fmadd_ps(va, b0, r10); r11 = _mm256_fmadd_ps(va, b1, r11);
        va = _mm256_broadcast_ss(a2 + k); r20 = _mm256_fmadd_ps(va, b0, r20); r21 = _mm256_fmadd_ps(va, b1, r21);
        va = _mm256_broadcast_ss(a3 + k); r30 = _mm256_fmadd_ps(va, b0, r30); r31 = _mm256_fmadd_ps(va, b1, r31);
        va = _mm256_broadcast_ss(a4 + k); r40 = _mm256_fmadd_ps(va, b0, r40); r41 = _mm256_fmadd_ps(va, b1, r41);
        va = _mm256_broadcast_ss(a5 + k); r50 = _mm256_fmadd_ps(va, b0, r50); r51 = _mm256_fmadd_ps(va, b1, r51);
    }

    if (n_cnt == 16) {
        _mm256_storeu_ps(c0, r00); _mm256_storeu_ps(c0 + 8, r01);
        _mm256_storeu_ps(c1, r10); _mm256_storeu_ps(c1 + 8, r11);
        _mm256_storeu_ps(c2, r20); _mm256_storeu_ps(c2 + 8, r21);
        _mm256_storeu_ps(c3, r30); _mm256_storeu_ps(c3 + 8, r31);
        _mm256_storeu_ps(c4, r40); _mm256_storeu_ps(c4 + 8, r41);
        _mm256_storeu_ps(c5, r50); _mm256_storeu_ps(c5 + 8, r51);
    } else {
        _Alignas(32) float tmp_out[16];
        float *cs[6] = {c0, c1, c2, c3, c4, c5};
        __m256 slo[6] = {r00, r10, r20, r30, r40, r50};
        __m256 shi[6] = {r01, r11, r21, r31, r41, r51};
        for (int i = 0; i < 6; ++i) {
            _mm256_store_ps(tmp_out, slo[i]);
            _mm256_store_ps(tmp_out + 8, shi[i]);
            memcpy(cs[i], tmp_out, (size_t)n_cnt * sizeof(float));
        }
    }
}
#endif

static void asi_sgemm_rm(int M, int N, int K,
                         const float *A, int lda,
                         const float *B, int ldb,
                         float beta,
                         float *C, int ldc) {
    if (beta != 0.0f && beta != 1.0f) {
        for (int i = 0; i < M; ++i) {
            float *ci = C + (size_t)i * ldc;
            for (int j = 0; j < N; ++j) ci[j] *= beta;
        }
    }
    const float k_beta = (beta == 0.0f) ? 0.0f : 1.0f;
#if defined(__AVX2__) && defined(__FMA__)
    _Alignas(32) float Bp[128 * 16];
    for (int j0 = 0; j0 < N; j0 += 16) {
        int n_cnt = N - j0;
        if (n_cnt > 16) n_cnt = 16;
        if (n_cnt == 16) {
            for (int k = 0; k < K; ++k)
                memcpy(Bp + (size_t)k * 16, B + (size_t)k * ldb + j0, 16 * sizeof(float));
        } else {
            for (int k = 0; k < K; ++k) {
                float *dst = Bp + (size_t)k * 16;
                memcpy(dst, B + (size_t)k * ldb + j0, (size_t)n_cnt * sizeof(float));
                for (int r = n_cnt; r < 16; ++r) dst[r] = 0.0f;
            }
        }
        int i = 0;
        for (; i + 5 < M; i += 6) {
            asi_kernel_6x16_f32_avx2(K,
                                     A + (size_t)(i + 0) * lda, A + (size_t)(i + 1) * lda,
                                     A + (size_t)(i + 2) * lda, A + (size_t)(i + 3) * lda,
                                     A + (size_t)(i + 4) * lda, A + (size_t)(i + 5) * lda,
                                     Bp,
                                     C + (size_t)(i + 0) * ldc + j0, C + (size_t)(i + 1) * ldc + j0,
                                     C + (size_t)(i + 2) * ldc + j0, C + (size_t)(i + 3) * ldc + j0,
                                     C + (size_t)(i + 4) * ldc + j0, C + (size_t)(i + 5) * ldc + j0,
                                     k_beta, n_cnt);
        }
        for (; i < M; ++i) {
            _Alignas(32) float tmp[16];
            memset(tmp, 0, sizeof(tmp));
            if (k_beta != 0.0f) memcpy(tmp, C + (size_t)i * ldc + j0, (size_t)n_cnt * sizeof(float));
            __m256 c0 = _mm256_load_ps(tmp);
            __m256 c1 = _mm256_load_ps(tmp + 8);
            const float *ai = A + (size_t)i * lda;
            for (int k = 0; k < K; ++k) {
                __m256 va = _mm256_broadcast_ss(ai + k);
                c0 = _mm256_fmadd_ps(va, _mm256_load_ps(Bp + (size_t)k * 16), c0);
                c1 = _mm256_fmadd_ps(va, _mm256_load_ps(Bp + (size_t)k * 16 + 8), c1);
            }
            _mm256_store_ps(tmp, c0);
            _mm256_store_ps(tmp + 8, c1);
            memcpy(C + (size_t)i * ldc + j0, tmp, (size_t)n_cnt * sizeof(float));
        }
    }
#else
    for (int i = 0; i < M; ++i) {
        const float *ai = A + (size_t)i * lda;
        float *ci = C + (size_t)i * ldc;
        if (k_beta == 0.0f) memset(ci, 0, (size_t)N * sizeof(float));
        for (int k = 0; k < K; ++k) {
            float a = ai[k];
            const float *bk = B + (size_t)k * ldb;
            for (int j = 0; j < N; ++j) ci[j] += a * bk[j];
        }
    }
#endif
}

typedef struct {
    float S_T[128 * 128];
    float KT[128 * 32];
    float Gkk[32 * 32];
    float Gqk[32 * 32];
    float P[32 * 128];
    float O_inter[32 * 128];
    float RHS[32 * 128];
    float U[32 * 128];
    float Linv[32 * 32];
    float A_mat[32 * 32];
} AsiDeltaNetWyBuf;

static int asi_deltanet_wy_chunk(AsiDeltaNetWyBuf *wb,
                                 const float *Q_tile,
                                 const float *K_tile,
                                 const float *V_tile,
                                 const float *log_g_arr,
                                 const float *beta_arr,
                                 float *O_tile,
                                 uint32_t nt,
                                 uint32_t k_dim,
                                 uint32_t v_dim) {
    int C = (int)nt;
    int Kd = (int)k_dim;
    int Vd = (int)v_dim;
    double L[32];
    float Gamma[32];
    double acc_log = 0.0;
    for (int i = 0; i < C; ++i) {
        acc_log += (double)log_g_arr[i];
        if (!isfinite(acc_log)) return -1;
        L[i] = acc_log;
        Gamma[i] = (float)exp(acc_log);
    }
    double L_end = L[C - 1];
    float Gamma_end = Gamma[C - 1];

    for (int j = 0; j < C; ++j) {
        const float *kj = K_tile + (size_t)j * Kd;
        for (int k = 0; k < Kd; ++k) wb->KT[(size_t)k * C + j] = kj[k];
    }

    asi_sgemm_rm(C, C, Kd, K_tile, Kd, wb->KT, C, 0.0f, wb->Gkk, C);
    asi_sgemm_rm(C, C, Kd, Q_tile, Kd, wb->KT, C, 0.0f, wb->Gqk, C);
    asi_sgemm_rm(C, Vd, Kd, K_tile, Kd, wb->S_T, Vd, 0.0f, wb->P, Vd);
    asi_sgemm_rm(C, Vd, Kd, Q_tile, Kd, wb->S_T, Vd, 0.0f, wb->O_inter, Vd);

    for (int i = 0; i < C; ++i) {
        float bi = beta_arr[i];
        float gi = Gamma[i];
        const float *vi = V_tile + (size_t)i * Vd;
        const float *pi = wb->P + (size_t)i * Vd;
        float *ri = wb->RHS + (size_t)i * Vd;
        for (int d = 0; d < Vd; ++d) ri[d] = bi * (vi[d] - gi * pi[d]);
    }

    memset(wb->Linv, 0, (size_t)C * C * sizeof(float));
    for (int i = 0; i < C; ++i) {
        wb->Linv[i * C + i] = 1.0f;
        float bi = beta_arr[i];
        double li = L[i];
        for (int k = 0; k < i; ++k) {
            float mik = bi * expf((float)(li - L[k])) * wb->Gkk[i * C + k];
            for (int j = 0; j <= k; ++j)
                wb->Linv[i * C + j] -= mik * wb->Linv[k * C + j];
        }
    }
    asi_sgemm_rm(C, Vd, C, wb->Linv, C, wb->RHS, Vd, 0.0f, wb->U, Vd);

    for (int i = 0; i < C; ++i) {
        float gi = Gamma[i];
        double li = L[i];
        const float *oi = wb->O_inter + (size_t)i * Vd;
        float *oo = O_tile + (size_t)i * Vd;
        for (int d = 0; d < Vd; ++d) oo[d] = gi * oi[d];
        for (int j = 0; j < C; ++j)
            wb->A_mat[i * C + j] = (j <= i) ? (expf((float)(li - L[j])) * wb->Gqk[i * C + j]) : 0.0f;
    }
    asi_sgemm_rm(C, Vd, C, wb->A_mat, C, wb->U, Vd, 1.0f, O_tile, Vd);

    for (int j = 0; j < C; ++j) {
        float sc = expf((float)(L_end - L[j]));
        for (int k = 0; k < Kd; ++k) wb->KT[(size_t)k * C + j] *= sc;
    }
    asi_sgemm_rm(Kd, Vd, C, wb->KT, C, wb->U, Vd, Gamma_end, wb->S_T, Vd);
    return 0;
}

static void dn_layer_e07_chunkwy32(const DnLayerArgs *ctx) {
    const uint32_t n_heads = ctx->n_heads;
    const uint32_t k_dim = ctx->k_dim;
    const uint32_t v_dim = ctx->v_dim;

#pragma omp parallel
    {
        AsiDeltaNetWyBuf *wb = (AsiDeltaNetWyBuf *)e08_aligned_alloc(32, sizeof(AsiDeltaNetWyBuf));
        _Alignas(32) float Q_tile[4096];
        _Alignas(32) float K_tile[4096];
        _Alignas(32) float V_tile[4096];
        _Alignas(32) float O_tile[4096];
        float log_g_arr[32], beta_arr[32];

#pragma omp for schedule(dynamic, 1)
        for (uint32_t h = 0; h < n_heads; ++h) {
            if (!wb) continue;
            float *S = ctx->ssm_state + (size_t)h * v_dim * k_dim;
            for (uint32_t j = 0; j < v_dim; ++j)
                for (uint32_t k = 0; k < k_dim; ++k)
                    wb->S_T[(size_t)k * v_dim + j] = S[(size_t)j * k_dim + k];

            float dt_bias_val = ctx->dt_bias[h];
            float ssm_a_val = ctx->ssm_a[h];
            for (uint32_t t0 = 0; t0 < ctx->B; t0 += 32u) {
                uint32_t nt = ctx->B - t0;
                if (nt > 32u) nt = 32u;
                for (uint32_t tc = 0; tc < nt; ++tc) {
                    uint32_t t = t0 + tc;
                    const float *qkv = ctx->qkvb + (size_t)t * ctx->qkv_dim;
                    const float *qh = qkv + (size_t)h * k_dim;
                    const float *kh = qkv + ctx->inner + (size_t)h * k_dim;
                    const float *vh = qkv + 2 * ctx->inner + (size_t)h * v_dim;
                    float *qp = Q_tile + (size_t)tc * k_dim;
                    float *kp = K_tile + (size_t)tc * k_dim;
                    float *vp = V_tile + (size_t)tc * v_dim;
                    float q_ss = 0.0f, k_ss = 0.0f;
                    for (uint32_t i = 0; i < k_dim; ++i) {
                        q_ss += qh[i] * qh[i];
                        k_ss += kh[i] * kh[i];
                    }
                    float q_inv = ctx->q_scale / sqrtf(q_ss + 1e-6f);
                    float k_inv = 1.0f / sqrtf(k_ss + 1e-6f);
                    for (uint32_t i = 0; i < k_dim; ++i) {
                        qp[i] = qh[i] * q_inv;
                        kp[i] = kh[i] * k_inv;
                    }
                    memcpy(vp, vh, v_dim * sizeof(float));
                    float dt = fast_softplus(ctx->ab[(size_t)t * ctx->ssm_r + h] + dt_bias_val);
                    log_g_arr[tc] = ssm_a_val * dt;
                    beta_arr[tc] = fast_sigmoid(ctx->bb[(size_t)t * ctx->ssm_r + h]);
                }
                (void)asi_deltanet_wy_chunk(wb, Q_tile, K_tile, V_tile, log_g_arr, beta_arr, O_tile, nt, k_dim, v_dim);
                for (uint32_t tc = 0; tc < nt; ++tc) {
                    uint32_t t = t0 + tc;
                    float *oh = ctx->aob + (size_t)t * ctx->inner + (size_t)h * v_dim;
                    const float *zh = ctx->zb + (size_t)t * ctx->inner + (size_t)h * v_dim;
                    rmsnorm(oh, O_tile + (size_t)tc * v_dim, ctx->ssm_norm_w, v_dim, ctx->rms_eps);
                    fast_silu_mul_out_vec(oh, zh, v_dim);
                }
            }
            for (uint32_t j = 0; j < v_dim; ++j)
                for (uint32_t k = 0; k < k_dim; ++k)
                    S[(size_t)j * k_dim + k] = wb->S_T[(size_t)k * v_dim + j];
        }
        e08_aligned_free(wb);
    }
}

/* ─────────────────────────── Candidates C0/C1/C2: Zero-Alloc L1-Fused ChunkWY v2 ─────────────────────────── */

/*
 * L1-Resident ChunkWY v2 Design (Zero per-call malloc, Native [Vd x Kd] S layout):
 *
 * For chunk C <= 16 (ChunkWy16Scratch = 28.5 KiB < 32 KiB L1D!):
 *   - K_tile[C * 128]   (8 KiB at C=16)
 *   - Q_tile[C * 128]   (8 KiB at C=16)
 *   - O_tile[C * 128]   (8 KiB at C=16)
 *   - M[C * C]          (1 KiB at C=16)
 *   - A[C * C]          (1 KiB at C=16)
 *   - U_blk[C * 16]     (1 KiB at C=16) -> P_blk -> RHS_blk -> U_blk -> U_scaled_blk
 *   - O_blk[C * 16]     (1 KiB at C=16) -> O_inter_blk -> O_final_blk
 *   - 1D metadata: L, Gamma, end_scale, beta (< 512 B)
 *
 * For each V_BLK=16 strip of S (8 KiB of S = 16 rows x 128 cols):
 *   1. S[j_blk] is fetched from L2 into L1D once during fused P_blk = K @ S^T & O_inter_blk = Q @ S^T
 *      (4x3 AVX2+FMA register-blocked dot-product microkernel with hsum4_avx2!).
 *   2. Direct in-L1 forward substitution (I + M) U_blk = RHS_blk (no Linv matrix inversion!).
 *   3. Fused causal intra-chunk attention O_blk = Gamma * O_inter_blk + A @ U_blk (4x16 AVX2+FMA).
 *   4. S[j_blk] (still hot in L1D!) is updated in-place via 4x16 AVX2+FMA rank-C update
 *      S[j_blk] = Gamma_end * S[j_blk] + (U_blk * end_scale)^T @ K_tile.
 */

#define CHUNKWY_V2_SCRATCH_DECL(NAME, CMAX) \
    typedef struct { \
        _Alignas(32) float K_tile[(CMAX) * DN_KDIM]; \
        _Alignas(32) float Q_tile[(CMAX) * DN_KDIM]; \
        _Alignas(32) float O_tile[(CMAX) * DN_VDIM]; \
        _Alignas(32) float M[(CMAX) * (CMAX)]; \
        _Alignas(32) float A[(CMAX) * (CMAX)]; \
        _Alignas(32) float U_blk[(CMAX) * 16]; \
        _Alignas(32) float O_blk[(CMAX) * 16]; \
        _Alignas(32) float Gamma[(CMAX)]; \
        _Alignas(32) float end_scale[(CMAX)]; \
        _Alignas(32) float beta[(CMAX)]; \
        double L[(CMAX)]; \
    } NAME

CHUNKWY_V2_SCRATCH_DECL(ChunkWy8Scratch, 8);
CHUNKWY_V2_SCRATCH_DECL(ChunkWy16Scratch, 16);
CHUNKWY_V2_SCRATCH_DECL(ChunkWy32Scratch, 32);

/* Static check: C=16 scratchpad fits strictly under 32 KiB L1D! */
_Static_assert(sizeof(ChunkWy16Scratch) < 32768u, "ChunkWy16Scratch must stay under 32 KiB L1D");

#if defined(__AVX2__) && defined(__FMA__)
/* Compute dot(T[0..nt-1], S_row[0..3]) for 4 rows of S and store into out_blk[t * 16 + jj..jj+3] */
static inline void dn_v2_proj_4rows_avx2(const float *T_tile,
                                          int nt,
                                          const float *S0, const float *S1,
                                          const float *S2, const float *S3,
                                          float *out_blk_col) {
    int c = 0;
    for (; c + 2 < nt; c += 3) {
        const float *t0 = T_tile + (size_t)(c + 0) * DN_KDIM;
        const float *t1 = T_tile + (size_t)(c + 1) * DN_KDIM;
        const float *t2 = T_tile + (size_t)(c + 2) * DN_KDIM;

        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
        __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();
        __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c22 = _mm256_setzero_ps(), c23 = _mm256_setzero_ps();

        for (uint32_t k = 0; k < DN_KDIM; k += 8) {
            __m256 vt0 = _mm256_load_ps(t0 + k);
            __m256 vt1 = _mm256_load_ps(t1 + k);
            __m256 vt2 = _mm256_load_ps(t2 + k);
            __m256 vs;

            vs = _mm256_loadu_ps(S0 + k);
            c00 = _mm256_fmadd_ps(vt0, vs, c00);
            c10 = _mm256_fmadd_ps(vt1, vs, c10);
            c20 = _mm256_fmadd_ps(vt2, vs, c20);

            vs = _mm256_loadu_ps(S1 + k);
            c01 = _mm256_fmadd_ps(vt0, vs, c01);
            c11 = _mm256_fmadd_ps(vt1, vs, c11);
            c21 = _mm256_fmadd_ps(vt2, vs, c21);

            vs = _mm256_loadu_ps(S2 + k);
            c02 = _mm256_fmadd_ps(vt0, vs, c02);
            c12 = _mm256_fmadd_ps(vt1, vs, c12);
            c22 = _mm256_fmadd_ps(vt2, vs, c22);

            vs = _mm256_loadu_ps(S3 + k);
            c03 = _mm256_fmadd_ps(vt0, vs, c03);
            c13 = _mm256_fmadd_ps(vt1, vs, c13);
            c23 = _mm256_fmadd_ps(vt2, vs, c23);
        }

        _mm_store_ps(out_blk_col + (size_t)(c + 0) * 16, hsum4_avx2(c00, c01, c02, c03));
        _mm_store_ps(out_blk_col + (size_t)(c + 1) * 16, hsum4_avx2(c10, c11, c12, c13));
        _mm_store_ps(out_blk_col + (size_t)(c + 2) * 16, hsum4_avx2(c20, c21, c22, c23));
    }
    for (; c < nt; ++c) {
        const float *tc = T_tile + (size_t)c * DN_KDIM;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (uint32_t k = 0; k < DN_KDIM; k += 8) {
            __m256 vt = _mm256_load_ps(tc + k);
            a0 = _mm256_fmadd_ps(vt, _mm256_loadu_ps(S0 + k), a0);
            a1 = _mm256_fmadd_ps(vt, _mm256_loadu_ps(S1 + k), a1);
            a2 = _mm256_fmadd_ps(vt, _mm256_loadu_ps(S2 + k), a2);
            a3 = _mm256_fmadd_ps(vt, _mm256_loadu_ps(S3 + k), a3);
        }
        _mm_store_ps(out_blk_col + (size_t)c * 16, hsum4_avx2(a0, a1, a2, a3));
    }
}
#endif

static inline int dn_v2_chunk_process(float *S,
                                      const float *qkv_base,
                                      const float *z_base,
                                      const float *a_base,
                                      const float *b_base,
                                      float *ao_base,
                                      uint32_t h,
                                      uint32_t nt,
                                      uint32_t c_stride,
                                      float dt_bias_val,
                                      float ssm_a_val,
                                      float q_scale,
                                      const float *ssm_norm_w,
                                      float *K_tile,
                                      float *Q_tile,
                                      float *O_tile,
                                      float *M,
                                      float *A,
                                      float *U_blk,
                                      float *O_blk,
                                      float *Gamma,
                                      float *end_scale,
                                      float *beta_arr,
                                      double *L) {
    /* 1. Fused load + L2-norm Q/K + decay metadata */
    double acc_log = 0.0;
    for (uint32_t tc = 0; tc < nt; ++tc) {
        const float *qkv = qkv_base + (size_t)tc * DN_QKVDIM;
        const float *qh = qkv + (size_t)h * DN_KDIM;
        const float *kh = qkv + DN_INNER + (size_t)h * DN_KDIM;
        float *qp = Q_tile + (size_t)tc * DN_KDIM;
        float *kp = K_tile + (size_t)tc * DN_KDIM;

#if defined(__AVX2__) && defined(__FMA__)
        __m256 vq = _mm256_setzero_ps();
        __m256 vk = _mm256_setzero_ps();
        for (uint32_t i = 0; i < DN_KDIM; i += 8) {
            __m256 qv = _mm256_loadu_ps(qh + i);
            __m256 kv = _mm256_loadu_ps(kh + i);
            vq = _mm256_fmadd_ps(qv, qv, vq);
            vk = _mm256_fmadd_ps(kv, kv, vk);
        }
        float q_ss = lila_hsum_f32_avx2(vq);
        float k_ss = lila_hsum_f32_avx2(vk);
        __m256 vqi = _mm256_set1_ps(q_scale / sqrtf(q_ss + 1e-6f));
        __m256 vki = _mm256_set1_ps(1.0f / sqrtf(k_ss + 1e-6f));
        for (uint32_t i = 0; i < DN_KDIM; i += 8) {
            _mm256_store_ps(qp + i, _mm256_mul_ps(_mm256_loadu_ps(qh + i), vqi));
            _mm256_store_ps(kp + i, _mm256_mul_ps(_mm256_loadu_ps(kh + i), vki));
        }
#else
        float q_ss = 0.0f, k_ss = 0.0f;
        for (uint32_t i = 0; i < DN_KDIM; ++i) {
            q_ss += qh[i] * qh[i];
            k_ss += kh[i] * kh[i];
        }
        float q_inv = q_scale / sqrtf(q_ss + 1e-6f);
        float k_inv = 1.0f / sqrtf(k_ss + 1e-6f);
        for (uint32_t i = 0; i < DN_KDIM; ++i) {
            qp[i] = qh[i] * q_inv;
            kp[i] = kh[i] * k_inv;
        }
#endif

        float dt = fast_softplus(a_base[(size_t)tc * DN_HEADS + h] + dt_bias_val);
        double log_g = (double)(ssm_a_val * dt);
        acc_log += log_g;
        if (!isfinite(acc_log)) return -1;
        L[tc] = acc_log;
        Gamma[tc] = (float)exp(acc_log);
        beta_arr[tc] = fast_sigmoid(b_base[(size_t)tc * DN_HEADS + h]);
    }

    const double L_end = L[nt - 1];
    const float Gamma_end = Gamma[nt - 1];
    for (uint32_t tc = 0; tc < nt; ++tc) {
        end_scale[tc] = expf((float)(L_end - L[tc]));
    }

    /* 2. Fused lower-triangular Gkk -> M and Gqk -> A */
#if defined(__AVX2__) && defined(__FMA__)
    for (uint32_t i = 0; i < nt; ++i) {
        const float *ki = K_tile + (size_t)i * DN_KDIM;
        const float *qi = Q_tile + (size_t)i * DN_KDIM;
        const float bi = beta_arr[i];
        const double li = L[i];
        float *Mi = M + (size_t)i * c_stride;
        float *Ai = A + (size_t)i * c_stride;

        uint32_t j = 0;
        for (; j + 3 <= i; j += 4) {
            const float *kj0 = K_tile + (size_t)(j + 0) * DN_KDIM;
            const float *kj1 = K_tile + (size_t)(j + 1) * DN_KDIM;
            const float *kj2 = K_tile + (size_t)(j + 2) * DN_KDIM;
            const float *kj3 = K_tile + (size_t)(j + 3) * DN_KDIM;
            __m256 kk0 = _mm256_setzero_ps(), kk1 = _mm256_setzero_ps();
            __m256 kk2 = _mm256_setzero_ps(), kk3 = _mm256_setzero_ps();
            __m256 qk0 = _mm256_setzero_ps(), qk1 = _mm256_setzero_ps();
            __m256 qk2 = _mm256_setzero_ps(), qk3 = _mm256_setzero_ps();
            for (uint32_t d = 0; d < DN_KDIM; d += 8) {
                __m256 vki = _mm256_load_ps(ki + d);
                __m256 vqi = _mm256_load_ps(qi + d);
                __m256 k0 = _mm256_load_ps(kj0 + d);
                __m256 k1 = _mm256_load_ps(kj1 + d);
                __m256 k2 = _mm256_load_ps(kj2 + d);
                __m256 k3 = _mm256_load_ps(kj3 + d);
                kk0 = _mm256_fmadd_ps(vki, k0, kk0);
                kk1 = _mm256_fmadd_ps(vki, k1, kk1);
                kk2 = _mm256_fmadd_ps(vki, k2, kk2);
                kk3 = _mm256_fmadd_ps(vki, k3, kk3);
                qk0 = _mm256_fmadd_ps(vqi, k0, qk0);
                qk1 = _mm256_fmadd_ps(vqi, k1, qk1);
                qk2 = _mm256_fmadd_ps(vqi, k2, qk2);
                qk3 = _mm256_fmadd_ps(vqi, k3, qk3);
            }
            _Alignas(16) float kkf[4], qkf[4];
            _mm_store_ps(kkf, hsum4_avx2(kk0, kk1, kk2, kk3));
            _mm_store_ps(qkf, hsum4_avx2(qk0, qk1, qk2, qk3));
            for (uint32_t r = 0; r < 4; ++r) {
                float dec = expf((float)(li - L[j + r]));
                Mi[j + r] = bi * dec * kkf[r];
                Ai[j + r] = dec * qkf[r];
            }
        }
        for (; j <= i; ++j) {
            const float *kj = K_tile + (size_t)j * DN_KDIM;
            __m256 qk = _mm256_setzero_ps();
            if (j < i) {
                __m256 kk = _mm256_setzero_ps();
                for (uint32_t d = 0; d < DN_KDIM; d += 8) {
                    __m256 vk = _mm256_load_ps(kj + d);
                    kk = _mm256_fmadd_ps(_mm256_load_ps(ki + d), vk, kk);
                    qk = _mm256_fmadd_ps(_mm256_load_ps(qi + d), vk, qk);
                }
                float dec = expf((float)(li - L[j]));
                Mi[j] = bi * dec * lila_hsum_f32_avx2(kk);
                Ai[j] = dec * lila_hsum_f32_avx2(qk);
            } else {
                for (uint32_t d = 0; d < DN_KDIM; d += 8) {
                    qk = _mm256_fmadd_ps(_mm256_load_ps(qi + d), _mm256_load_ps(kj + d), qk);
                }
                Ai[j] = lila_hsum_f32_avx2(qk);
            }
        }
    }
#else
    for (uint32_t i = 0; i < nt; ++i) {
        const float *ki = K_tile + (size_t)i * DN_KDIM;
        const float *qi = Q_tile + (size_t)i * DN_KDIM;
        const float bi = beta_arr[i];
        const double li = L[i];
        float *Mi = M + (size_t)i * c_stride;
        float *Ai = A + (size_t)i * c_stride;
        for (uint32_t j = 0; j <= i; ++j) {
            const float *kj = K_tile + (size_t)j * DN_KDIM;
            float qk = 0.0f;
            if (j < i) {
                float kk = 0.0f;
                for (uint32_t d = 0; d < DN_KDIM; ++d) {
                    kk += ki[d] * kj[d];
                    qk += qi[d] * kj[d];
                }
                float dec = expf((float)(li - L[j]));
                Mi[j] = bi * dec * kk;
                Ai[j] = dec * qk;
            } else {
                for (uint32_t d = 0; d < DN_KDIM; ++d) qk += qi[d] * kj[d];
                Ai[j] = qk;
            }
        }
    }
#endif

    /* 3. V_BLK = 16 L1-fused pipeline over S[0..127, 0..127] */
    for (uint32_t j_blk = 0; j_blk < DN_VDIM; j_blk += 16u) {
        float *S_blk = S + (size_t)j_blk * DN_KDIM;

#if defined(__AVX2__) && defined(__FMA__)
        /* 3a. P_blk = K @ S_blk^T -> U_blk, and O_inter_blk = Q @ S_blk^T -> O_blk */
        for (uint32_t r = 0; r < 16u; r += 4u) {
            const float *S0 = S_blk + (size_t)(r + 0u) * DN_KDIM;
            const float *S1 = S0 + DN_KDIM;
            const float *S2 = S1 + DN_KDIM;
            const float *S3 = S2 + DN_KDIM;
            dn_v2_proj_4rows_avx2(K_tile, (int)nt, S0, S1, S2, S3, U_blk + r);
            dn_v2_proj_4rows_avx2(Q_tile, (int)nt, S0, S1, S2, S3, O_blk + r);
        }

        /* 3b. Build RHS in U_blk and solve (I + M) U_blk = RHS directly in L1D */
        for (uint32_t i = 0; i < nt; ++i) {
            const float *vh_blk = qkv_base + (size_t)i * DN_QKVDIM + 2u * DN_INNER + (size_t)h * DN_VDIM + j_blk;
            __m256 vbi = _mm256_set1_ps(beta_arr[i]);
            __m256 vgi = _mm256_set1_ps(Gamma[i]);
            __m256 p0 = _mm256_load_ps(U_blk + (size_t)i * 16u);
            __m256 p1 = _mm256_load_ps(U_blk + (size_t)i * 16u + 8u);
            __m256 u0 = _mm256_mul_ps(vbi, _mm256_fnmadd_ps(vgi, p0, _mm256_loadu_ps(vh_blk)));
            __m256 u1 = _mm256_mul_ps(vbi, _mm256_fnmadd_ps(vgi, p1, _mm256_loadu_ps(vh_blk + 8u)));

            const float *Mi = M + (size_t)i * c_stride;
            for (uint32_t k = 0; k < i; ++k) {
                __m256 vm = _mm256_broadcast_ss(Mi + k);
                u0 = _mm256_fnmadd_ps(vm, _mm256_load_ps(U_blk + (size_t)k * 16u), u0);
                u1 = _mm256_fnmadd_ps(vm, _mm256_load_ps(U_blk + (size_t)k * 16u + 8u), u1);
            }
            _mm256_store_ps(U_blk + (size_t)i * 16u, u0);
            _mm256_store_ps(U_blk + (size_t)i * 16u + 8u, u1);
        }

        /* 3c. Fused intra-chunk causal attention: O_blk = Gamma * O_blk + A @ U_blk (4x16 blocked) */
        uint32_t i = 0;
        for (; i + 3u < nt; i += 4u) {
            __m256 o00 = _mm256_mul_ps(_mm256_load_ps(O_blk + (size_t)(i + 0u) * 16u), _mm256_set1_ps(Gamma[i + 0u]));
            __m256 o01 = _mm256_mul_ps(_mm256_load_ps(O_blk + (size_t)(i + 0u) * 16u + 8u), _mm256_set1_ps(Gamma[i + 0u]));
            __m256 o10 = _mm256_mul_ps(_mm256_load_ps(O_blk + (size_t)(i + 1u) * 16u), _mm256_set1_ps(Gamma[i + 1u]));
            __m256 o11 = _mm256_mul_ps(_mm256_load_ps(O_blk + (size_t)(i + 1u) * 16u + 8u), _mm256_set1_ps(Gamma[i + 1u]));
            __m256 o20 = _mm256_mul_ps(_mm256_load_ps(O_blk + (size_t)(i + 2u) * 16u), _mm256_set1_ps(Gamma[i + 2u]));
            __m256 o21 = _mm256_mul_ps(_mm256_load_ps(O_blk + (size_t)(i + 2u) * 16u + 8u), _mm256_set1_ps(Gamma[i + 2u]));
            __m256 o30 = _mm256_mul_ps(_mm256_load_ps(O_blk + (size_t)(i + 3u) * 16u), _mm256_set1_ps(Gamma[i + 3u]));
            __m256 o31 = _mm256_mul_ps(_mm256_load_ps(O_blk + (size_t)(i + 3u) * 16u + 8u), _mm256_set1_ps(Gamma[i + 3u]));

            const float *A0 = A + (size_t)(i + 0u) * c_stride;
            const float *A1 = A + (size_t)(i + 1u) * c_stride;
            const float *A2 = A + (size_t)(i + 2u) * c_stride;
            const float *A3 = A + (size_t)(i + 3u) * c_stride;

            for (uint32_t j = 0; j <= i; ++j) {
                __m256 u0 = _mm256_load_ps(U_blk + (size_t)j * 16u);
                __m256 u1 = _mm256_load_ps(U_blk + (size_t)j * 16u + 8u);
                __m256 va;
                va = _mm256_broadcast_ss(A0 + j); o00 = _mm256_fmadd_ps(va, u0, o00); o01 = _mm256_fmadd_ps(va, u1, o01);
                va = _mm256_broadcast_ss(A1 + j); o10 = _mm256_fmadd_ps(va, u0, o10); o11 = _mm256_fmadd_ps(va, u1, o11);
                va = _mm256_broadcast_ss(A2 + j); o20 = _mm256_fmadd_ps(va, u0, o20); o21 = _mm256_fmadd_ps(va, u1, o21);
                va = _mm256_broadcast_ss(A3 + j); o30 = _mm256_fmadd_ps(va, u0, o30); o31 = _mm256_fmadd_ps(va, u1, o31);
            }
            /* Upper-left triangular corner (j in {i+1, i+2, i+3}) */
            for (uint32_t r_off = 1u; r_off < 4u; ++r_off) {
                uint32_t j = i + r_off;
                __m256 u0 = _mm256_load_ps(U_blk + (size_t)j * 16u);
                __m256 u1 = _mm256_load_ps(U_blk + (size_t)j * 16u + 8u);
                if (r_off <= 1u) { __m256 va = _mm256_broadcast_ss(A1 + j); o10 = _mm256_fmadd_ps(va, u0, o10); o11 = _mm256_fmadd_ps(va, u1, o11); }
                if (r_off <= 2u) { __m256 va = _mm256_broadcast_ss(A2 + j); o20 = _mm256_fmadd_ps(va, u0, o20); o21 = _mm256_fmadd_ps(va, u1, o21); }
                { __m256 va = _mm256_broadcast_ss(A3 + j); o30 = _mm256_fmadd_ps(va, u0, o30); o31 = _mm256_fmadd_ps(va, u1, o31); }
            }
            _mm256_storeu_ps(O_tile + (size_t)(i + 0u) * DN_VDIM + j_blk, o00);
            _mm256_storeu_ps(O_tile + (size_t)(i + 0u) * DN_VDIM + j_blk + 8u, o01);
            _mm256_storeu_ps(O_tile + (size_t)(i + 1u) * DN_VDIM + j_blk, o10);
            _mm256_storeu_ps(O_tile + (size_t)(i + 1u) * DN_VDIM + j_blk + 8u, o11);
            _mm256_storeu_ps(O_tile + (size_t)(i + 2u) * DN_VDIM + j_blk, o20);
            _mm256_storeu_ps(O_tile + (size_t)(i + 2u) * DN_VDIM + j_blk + 8u, o21);
            _mm256_storeu_ps(O_tile + (size_t)(i + 3u) * DN_VDIM + j_blk, o30);
            _mm256_storeu_ps(O_tile + (size_t)(i + 3u) * DN_VDIM + j_blk + 8u, o31);
        }
        for (; i < nt; ++i) {
            __m256 vg = _mm256_set1_ps(Gamma[i]);
            __m256 o0 = _mm256_mul_ps(_mm256_load_ps(O_blk + (size_t)i * 16u), vg);
            __m256 o1 = _mm256_mul_ps(_mm256_load_ps(O_blk + (size_t)i * 16u + 8u), vg);
            const float *Ai = A + (size_t)i * c_stride;
            for (uint32_t j = 0; j <= i; ++j) {
                __m256 va = _mm256_broadcast_ss(Ai + j);
                o0 = _mm256_fmadd_ps(va, _mm256_load_ps(U_blk + (size_t)j * 16u), o0);
                o1 = _mm256_fmadd_ps(va, _mm256_load_ps(U_blk + (size_t)j * 16u + 8u), o1);
            }
            _mm256_storeu_ps(O_tile + (size_t)i * DN_VDIM + j_blk, o0);
            _mm256_storeu_ps(O_tile + (size_t)i * DN_VDIM + j_blk + 8u, o1);
        }

        /* 3d. Scale U_blk by end_scale in-place and update S_blk (4x16 AVX2+FMA) */
        for (uint32_t c = 0; c < nt; ++c) {
            __m256 vs = _mm256_set1_ps(end_scale[c]);
            float *uc = U_blk + (size_t)c * 16u;
            _mm256_store_ps(uc, _mm256_mul_ps(_mm256_load_ps(uc), vs));
            _mm256_store_ps(uc + 8u, _mm256_mul_ps(_mm256_load_ps(uc + 8u), vs));
        }

        const __m256 vg_end = _mm256_set1_ps(Gamma_end);
        for (uint32_t r = 0; r < 16u; r += 4u) {
            float *S0 = S_blk + (size_t)(r + 0u) * DN_KDIM;
            float *S1 = S0 + DN_KDIM;
            float *S2 = S1 + DN_KDIM;
            float *S3 = S2 + DN_KDIM;
            for (uint32_t k = 0; k < DN_KDIM; k += 16u) {
                __m256 s00 = _mm256_mul_ps(_mm256_loadu_ps(S0 + k), vg_end);
                __m256 s01 = _mm256_mul_ps(_mm256_loadu_ps(S0 + k + 8u), vg_end);
                __m256 s10 = _mm256_mul_ps(_mm256_loadu_ps(S1 + k), vg_end);
                __m256 s11 = _mm256_mul_ps(_mm256_loadu_ps(S1 + k + 8u), vg_end);
                __m256 s20 = _mm256_mul_ps(_mm256_loadu_ps(S2 + k), vg_end);
                __m256 s21 = _mm256_mul_ps(_mm256_loadu_ps(S2 + k + 8u), vg_end);
                __m256 s30 = _mm256_mul_ps(_mm256_loadu_ps(S3 + k), vg_end);
                __m256 s31 = _mm256_mul_ps(_mm256_loadu_ps(S3 + k + 8u), vg_end);

                for (uint32_t c = 0; c < nt; ++c) {
                    const float *kc = K_tile + (size_t)c * DN_KDIM + k;
                    const float *uc = U_blk + (size_t)c * 16u + r;
                    __m256 k0 = _mm256_load_ps(kc);
                    __m256 k1 = _mm256_load_ps(kc + 8u);
                    __m256 vu;
                    vu = _mm256_broadcast_ss(uc + 0u); s00 = _mm256_fmadd_ps(vu, k0, s00); s01 = _mm256_fmadd_ps(vu, k1, s01);
                    vu = _mm256_broadcast_ss(uc + 1u); s10 = _mm256_fmadd_ps(vu, k0, s10); s11 = _mm256_fmadd_ps(vu, k1, s11);
                    vu = _mm256_broadcast_ss(uc + 2u); s20 = _mm256_fmadd_ps(vu, k0, s20); s21 = _mm256_fmadd_ps(vu, k1, s21);
                    vu = _mm256_broadcast_ss(uc + 3u); s30 = _mm256_fmadd_ps(vu, k0, s30); s31 = _mm256_fmadd_ps(vu, k1, s31);
                }

                _mm256_storeu_ps(S0 + k, s00); _mm256_storeu_ps(S0 + k + 8u, s01);
                _mm256_storeu_ps(S1 + k, s10); _mm256_storeu_ps(S1 + k + 8u, s11);
                _mm256_storeu_ps(S2 + k, s20); _mm256_storeu_ps(S2 + k + 8u, s21);
                _mm256_storeu_ps(S3 + k, s30); _mm256_storeu_ps(S3 + k + 8u, s31);
            }
        }
#else
        /* Portable Scalar fallback matching exact L1-tiled structure */
        for (uint32_t c = 0; c < nt; ++c) {
            const float *kc = K_tile + (size_t)c * DN_KDIM;
            const float *qc = Q_tile + (size_t)c * DN_KDIM;
            for (uint32_t r = 0; r < 16u; ++r) {
                const float *Sr = S_blk + (size_t)r * DN_KDIM;
                float p_acc = 0.0f, o_acc = 0.0f;
                for (uint32_t k = 0; k < DN_KDIM; ++k) {
                    p_acc += kc[k] * Sr[k];
                    o_acc += qc[k] * Sr[k];
                }
                U_blk[(size_t)c * 16u + r] = p_acc;
                O_blk[(size_t)c * 16u + r] = o_acc;
            }
        }
        for (uint32_t i = 0; i < nt; ++i) {
            const float *vh_blk = qkv_base + (size_t)i * DN_QKVDIM + 2u * DN_INNER + (size_t)h * DN_VDIM + j_blk;
            float bi = beta_arr[i], gi = Gamma[i];
            float *ui = U_blk + (size_t)i * 16u;
            for (uint32_t r = 0; r < 16u; ++r) ui[r] = bi * (vh_blk[r] - gi * ui[r]);
            const float *Mi = M + (size_t)i * c_stride;
            for (uint32_t k = 0; k < i; ++k) {
                float m = Mi[k];
                const float *uk = U_blk + (size_t)k * 16u;
                for (uint32_t r = 0; r < 16u; ++r) ui[r] -= m * uk[r];
            }
        }
        for (uint32_t i = 0; i < nt; ++i) {
            float gi = Gamma[i];
            const float *oi = O_blk + (size_t)i * 16u;
            float *ot = O_tile + (size_t)i * DN_VDIM + j_blk;
            for (uint32_t r = 0; r < 16u; ++r) ot[r] = gi * oi[r];
            const float *Ai = A + (size_t)i * c_stride;
            for (uint32_t j = 0; j <= i; ++j) {
                float a = Ai[j];
                const float *uj = U_blk + (size_t)j * 16u;
                for (uint32_t r = 0; r < 16u; ++r) ot[r] += a * uj[r];
            }
        }
        for (uint32_t c = 0; c < nt; ++c) {
            float sc = end_scale[c];
            float *uc = U_blk + (size_t)c * 16u;
            for (uint32_t r = 0; r < 16u; ++r) uc[r] *= sc;
        }
        for (uint32_t r = 0; r < 16u; ++r) {
            float *Sr = S_blk + (size_t)r * DN_KDIM;
            for (uint32_t k = 0; k < DN_KDIM; ++k) Sr[k] *= Gamma_end;
            for (uint32_t c = 0; c < nt; ++c) {
                float u_val = U_blk[(size_t)c * 16u + r];
                const float *kc = K_tile + (size_t)c * DN_KDIM;
                for (uint32_t k = 0; k < DN_KDIM; ++k) Sr[k] += u_val * kc[k];
            }
        }
#endif
    }

    /* 4. Fused RMSNorm + SiLU gate directly from O_tile to ao_base */
    for (uint32_t tc = 0; tc < nt; ++tc) {
        float *oh = ao_base + (size_t)tc * DN_INNER + (size_t)h * DN_VDIM;
        const float *zh = z_base + (size_t)tc * DN_INNER + (size_t)h * DN_VDIM;
        rmsnorm_silu_vec(oh, O_tile + (size_t)tc * DN_VDIM, ssm_norm_w, zh, DN_VDIM, DN_RMS_EPS);
    }
    return 0;
}

#define DEFINE_CHUNKWY_V2_LAYER(FN_NAME, SCRATCH_TYPE, CHUNK_C) \
static void FN_NAME(const DnLayerArgs *ctx) { \
    const uint32_t n_heads = ctx->n_heads; \
    const uint32_t k_dim = ctx->k_dim; \
    const uint32_t v_dim = ctx->v_dim; \
_Pragma("omp parallel") \
    { \
        SCRATCH_TYPE sc; \
_Pragma("omp for schedule(dynamic, 1)") \
        for (uint32_t h = 0; h < n_heads; ++h) { \
            float *S = ctx->ssm_state + (size_t)h * v_dim * k_dim; \
            const float dt_bias_val = ctx->dt_bias[h]; \
            const float ssm_a_val = ctx->ssm_a[h]; \
            for (uint32_t t0 = 0; t0 < ctx->B; t0 += (CHUNK_C)) { \
                uint32_t nt = ctx->B - t0; \
                if (nt > (CHUNK_C)) nt = (CHUNK_C); \
                (void)dn_v2_chunk_process(S, \
                                          ctx->qkvb + (size_t)t0 * DN_QKVDIM, \
                                          ctx->zb + (size_t)t0 * DN_INNER, \
                                          ctx->ab + (size_t)t0 * DN_HEADS, \
                                          ctx->bb + (size_t)t0 * DN_HEADS, \
                                          ctx->aob + (size_t)t0 * DN_INNER, \
                                          h, nt, (CHUNK_C), \
                                          dt_bias_val, ssm_a_val, ctx->q_scale, ctx->ssm_norm_w, \
                                          sc.K_tile, sc.Q_tile, sc.O_tile, sc.M, sc.A, \
                                          sc.U_blk, sc.O_blk, sc.Gamma, sc.end_scale, sc.beta, sc.L); \
            } \
        } \
    } \
}

DEFINE_CHUNKWY_V2_LAYER(dn_layer_chunkwy_v2_c8,  ChunkWy8Scratch,  8u)
DEFINE_CHUNKWY_V2_LAYER(dn_layer_chunkwy_v2_c16, ChunkWy16Scratch, 16u)
DEFINE_CHUNKWY_V2_LAYER(dn_layer_chunkwy_v2_c32, ChunkWy32Scratch, 32u)

/* ─────────────────────────── Benchmark Harness ─────────────────────────── */

typedef void (*DnLayerFn)(const DnLayerArgs *ctx);

typedef struct {
    const char *name;
    DnLayerFn fn;
    double ms_median;
    double ms_min;
    double tok_s;
    double speedup_vs_a;
    double cos_out;
    double rel_out;
    double cos_state;
    double rel_state;
} BenchEntry;

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static void fill_rand_buf(float *p, size_t n, uint64_t *rng, float scale) {
    for (size_t i = 0; i < n; ++i) {
        p[i] = e08_rand_normal(rng) * scale;
    }
}

int main(int argc, char **argv) {
    int quick_mode = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--quick") == 0) quick_mode = 1;
    }

    if (getenv("OMP_NUM_THREADS") == NULL) {
        omp_set_num_threads(2);
    }
    int active_threads = 1;
#pragma omp parallel
    {
#pragma omp single
        active_threads = omp_get_num_threads();
    }

    const uint32_t B_list[3] = {64u, 256u, 512u};
    const uint32_t n_B = quick_mode ? 1u : 3u;
    const uint32_t n_layers = quick_mode ? 2u : DN_LAYERS;
    const uint32_t max_B = B_list[n_B - 1u];

    printf("=====================================================================================================\n");
    printf("Exp 8G: ChunkWY-32 v2 Breakthrough Benchmark (Zero-Alloc, L1-Fused vs v2.3 Sequential)\n");
    printf("ISA: %s | Host AVX2+FMA+F16C: %d | OMP Threads: %d | Quick: %d\n",
           e08_build_isa_name(), e08_host_has_avx2_fma_f16c(), active_threads, quick_mode);
    printf("Geometry: %u DeltaNet layers x %u heads x (Kd=%u, Vd=%u), qkv_dim=%u\n",
           n_layers, DN_HEADS, DN_KDIM, DN_VDIM, DN_QKVDIM);
    printf("Scratch sizes: ChunkWY8=%.2f KiB | ChunkWY16=%.2f KiB (<32 KiB L1D) | ChunkWY32=%.2f KiB\n",
           (double)sizeof(ChunkWy8Scratch) / 1024.0,
           (double)sizeof(ChunkWy16Scratch) / 1024.0,
           (double)sizeof(ChunkWy32Scratch) / 1024.0);
    printf("=====================================================================================================\n");

    const size_t state_per_layer = (size_t)DN_HEADS * DN_VDIM * DN_KDIM;
    const size_t state_total = (size_t)n_layers * state_per_layer;

    float *S_init = (float *)e08_aligned_alloc(64, state_total * sizeof(float));
    float *S_ref  = (float *)e08_aligned_alloc(64, state_total * sizeof(float));
    float *S_work = (float *)e08_aligned_alloc(64, state_total * sizeof(float));

    float *qkvb = (float *)e08_aligned_alloc(64, (size_t)max_B * DN_QKVDIM * sizeof(float));
    float *zb   = (float *)e08_aligned_alloc(64, (size_t)max_B * DN_INNER * sizeof(float));
    float *ab   = (float *)e08_aligned_alloc(64, (size_t)max_B * DN_HEADS * sizeof(float));
    float *bb   = (float *)e08_aligned_alloc(64, (size_t)max_B * DN_HEADS * sizeof(float));
    float *aob_ref  = (float *)e08_aligned_alloc(64, (size_t)max_B * DN_INNER * sizeof(float));
    float *aob_work = (float *)e08_aligned_alloc(64, (size_t)max_B * DN_INNER * sizeof(float));

    float *ssm_a      = (float *)e08_aligned_alloc(64, (size_t)n_layers * DN_HEADS * sizeof(float));
    float *dt_bias    = (float *)e08_aligned_alloc(64, (size_t)n_layers * DN_HEADS * sizeof(float));
    float *ssm_norm_w = (float *)e08_aligned_alloc(64, (size_t)n_layers * DN_VDIM * sizeof(float));

    if (!S_init || !S_ref || !S_work || !qkvb || !zb || !ab || !bb ||
        !aob_ref || !aob_work || !ssm_a || !dt_bias || !ssm_norm_w) {
        fprintf(stderr, "Allocation failure!\n");
        return 1;
    }

    uint64_t rng = 0x202611270807ULL;
    fill_rand_buf(S_init, state_total, &rng, 0.05f);
    fill_rand_buf(qkvb, (size_t)max_B * DN_QKVDIM, &rng, 0.5f);
    fill_rand_buf(zb,   (size_t)max_B * DN_INNER,  &rng, 0.5f);
    fill_rand_buf(ab,   (size_t)max_B * DN_HEADS,  &rng, 0.5f);
    fill_rand_buf(bb,   (size_t)max_B * DN_HEADS,  &rng, 0.5f);

    for (size_t i = 0; i < (size_t)n_layers * DN_HEADS; ++i) {
        /* Realistic Qwen3.5 negative decay rate & dt_bias */
        ssm_a[i] = -(0.02f + 0.25f * e08_rand_u01(&rng));
        dt_bias[i] = -0.5f + 1.0f * e08_rand_u01(&rng);
    }
    for (size_t i = 0; i < (size_t)n_layers * DN_VDIM; ++i) {
        ssm_norm_w[i] = 0.8f + 0.4f * e08_rand_u01(&rng);
    }

    const float q_scale = 1.0f / sqrtf((float)DN_KDIM);

    const char *cand_names[5] = {
        "A: v2.3 Seq (CHUNKWY=0)",
        "B: E07 ChunkWY-32 (old)",
        "C0: ChunkWY-8  L1-Fused",
        "C1: ChunkWY-16 L1-Fused",
        "C2: ChunkWY-32 L1-Fused"
    };
    const DnLayerFn cand_fns[5] = {
        dn_layer_v23_seq,
        dn_layer_e07_chunkwy32,
        dn_layer_chunkwy_v2_c8,
        dn_layer_chunkwy_v2_c16,
        dn_layer_chunkwy_v2_c32
    };

    double c1_speedups[3] = {0.0, 0.0, 0.0};
    double c2_speedups[3] = {0.0, 0.0, 0.0};
    double c1_min_cos = 1.0, c2_min_cos = 1.0;

    for (uint32_t bi = 0; bi < n_B; ++bi) {
        uint32_t B = B_list[bi];
        int warmup = 1;
        int repeats = quick_mode ? 1 : (E08_HAS_AVX2 ? ((B == 64u) ? 9 : ((B == 256u) ? 7 : 5)) : ((B == 64u) ? 3 : 2));

        BenchEntry results[5];
        double trials[5][16];
        double base_ms = 0.0;

        for (int m = 0; m < 5; ++m) {
            results[m].name = cand_names[m];
            results[m].fn = cand_fns[m];

            /* Correctness pass (single 18-layer pass starting from identical S_init) */
            memcpy(S_work, S_init, state_total * sizeof(float));
            memset(aob_work, 0, (size_t)B * DN_INNER * sizeof(float));
            for (uint32_t l = 0; l < n_layers; ++l) {
                DnLayerArgs args = {
                    S_work + (size_t)l * state_per_layer,
                    qkvb, zb, ab, bb, aob_work,
                    ssm_a + (size_t)l * DN_HEADS,
                    dt_bias + (size_t)l * DN_HEADS,
                    ssm_norm_w + (size_t)l * DN_VDIM,
                    B, DN_HEADS, DN_KDIM, DN_VDIM, DN_INNER, DN_QKVDIM, DN_HEADS,
                    q_scale, DN_RMS_EPS
                };
                cand_fns[m](&args);
            }

            if (m == 0) {
                memcpy(S_ref, S_work, state_total * sizeof(float));
                memcpy(aob_ref, aob_work, (size_t)B * DN_INNER * sizeof(float));
                results[m].cos_out = 1.0;
                results[m].rel_out = 0.0;
                results[m].cos_state = 1.0;
                results[m].rel_state = 0.0;
            } else {
                results[m].cos_out = e08_cosine_sim(aob_ref, aob_work, (size_t)B * DN_INNER);
                results[m].rel_out = e08_rel_l2(aob_ref, aob_work, (size_t)B * DN_INNER);
                results[m].cos_state = e08_cosine_sim(S_ref, S_work, state_total);
                results[m].rel_state = e08_rel_l2(S_ref, S_work, state_total);
            }

            /* Warmup */
            for (int w = 0; w < warmup; ++w) {
                memcpy(S_work, S_init, state_total * sizeof(float));
                for (uint32_t l = 0; l < n_layers; ++l) {
                    DnLayerArgs args = {
                        S_work + (size_t)l * state_per_layer,
                        qkvb, zb, ab, bb, aob_work,
                        ssm_a + (size_t)l * DN_HEADS,
                        dt_bias + (size_t)l * DN_HEADS,
                        ssm_norm_w + (size_t)l * DN_VDIM,
                        B, DN_HEADS, DN_KDIM, DN_VDIM, DN_INNER, DN_QKVDIM, DN_HEADS,
                        q_scale, DN_RMS_EPS
                    };
                    cand_fns[m](&args);
                }
            }
        }

        /* Interleaved timed rounds across all 5 candidates to eliminate drift & preemption bias */
        for (int r = 0; r < repeats; ++r) {
            for (int step = 0; step < 5; ++step) {
                int m = (r + step) % 5;
                memcpy(S_work, S_init, state_total * sizeof(float));
                double t0 = e08_now_ms();
                for (uint32_t l = 0; l < n_layers; ++l) {
                    DnLayerArgs args = {
                        S_work + (size_t)l * state_per_layer,
                        qkvb, zb, ab, bb, aob_work,
                        ssm_a + (size_t)l * DN_HEADS,
                        dt_bias + (size_t)l * DN_HEADS,
                        ssm_norm_w + (size_t)l * DN_VDIM,
                        B, DN_HEADS, DN_KDIM, DN_VDIM, DN_INNER, DN_QKVDIM, DN_HEADS,
                        q_scale, DN_RMS_EPS
                    };
                    cand_fns[m](&args);
                }
                double t1 = e08_now_ms();
                trials[m][r] = (t1 - t0);
            }
        }

        for (int m = 0; m < 5; ++m) {
            qsort(trials[m], (size_t)repeats, sizeof(double), cmp_double);
            results[m].ms_min = trials[m][0];
            results[m].ms_median = (repeats % 2 == 1)
                ? trials[m][repeats / 2]
                : 0.5 * (trials[m][repeats / 2 - 1] + trials[m][repeats / 2]);
            results[m].tok_s = ((double)B * 1000.0) / results[m].ms_median;
            if (m == 0) base_ms = results[m].ms_median;
            results[m].speedup_vs_a = base_ms / results[m].ms_median;
        }

        c1_speedups[bi] = results[3].speedup_vs_a;
        c2_speedups[bi] = results[4].speedup_vs_a;
        if (results[3].cos_out < c1_min_cos) c1_min_cos = results[3].cos_out;
        if (results[3].cos_state < c1_min_cos) c1_min_cos = results[3].cos_state;
        if (results[4].cos_out < c2_min_cos) c2_min_cos = results[4].cos_out;
        if (results[4].cos_state < c2_min_cos) c2_min_cos = results[4].cos_state;

        printf("\n--- B = %u tokens (%u layers x %u heads, interleaved trials=%d) ---\n", B, n_layers, DN_HEADS, repeats);
        printf("%-26s | %9s | %9s | %10s | %8s | %10s | %9s | %10s | %9s\n",
               "Kernel", "Med (ms)", "Min (ms)", "DN tok/s", "vs A", "cos(out)", "relL2(out)", "cos(S)", "relL2(S)");
        printf("---------------------------+-----------+-----------+------------+----------+------------+-----------+------------+----------\n");
        for (int m = 0; m < 5; ++m) {
            printf("%-26s | %9.2f | %9.2f | %10.1f | %7.3fx | %10.8f | %9.2e | %10.8f | %9.2e\n",
                   results[m].name,
                   results[m].ms_median,
                   results[m].ms_min,
                   results[m].tok_s,
                   results[m].speedup_vs_a,
                   results[m].cos_out,
                   results[m].rel_out,
                   results[m].cos_state,
                   results[m].rel_state);
        }
    }

    if (!quick_mode) {
        double c1_min_spd = c1_speedups[0];
        double c2_min_spd = c2_speedups[0];
        for (uint32_t i = 1; i < n_B; ++i) {
            if (c1_speedups[i] < c1_min_spd) c1_min_spd = c1_speedups[i];
            if (c2_speedups[i] < c2_min_spd) c2_min_spd = c2_speedups[i];
        }
        int c1_pass = (c1_min_spd > 1.05 && c1_min_cos >= 0.99999);
        int c2_pass = (c2_min_spd > 1.05 && c2_min_cos >= 0.99999);

        printf("\n=====================================================================================================\n");
        printf("BEAT-OR-MATCH GATE (>1.05x faster vs CHUNKWY=0 AND cos_sim >= 0.99999):\n");
        printf("  C1 (ChunkWY-16 L1-Fused): speedups=[%.3fx, %.3fx, %.3fx], min_cos=%.8f -> %s\n",
               c1_speedups[0], c1_speedups[1], c1_speedups[2], c1_min_cos,
               c1_pass ? "PROMOTE" : "KEEP EXPERIMENTAL");
        printf("  C2 (ChunkWY-32 L1-Fused): speedups=[%.3fx, %.3fx, %.3fx], min_cos=%.8f -> %s\n",
               c2_speedups[0], c2_speedups[1], c2_speedups[2], c2_min_cos,
               c2_pass ? "PROMOTE" : "KEEP EXPERIMENTAL");
        printf("=====================================================================================================\n");
    } else {
        printf("\n[QUICK ASan/UBSan CHECK COMPLETE] min_cos(C1)=%.8f, min_cos(C2)=%.8f\n", c1_min_cos, c2_min_cos);
    }

    e08_aligned_free(S_init);
    e08_aligned_free(S_ref);
    e08_aligned_free(S_work);
    e08_aligned_free(qkvb);
    e08_aligned_free(zb);
    e08_aligned_free(ab);
    e08_aligned_free(bb);
    e08_aligned_free(aob_ref);
    e08_aligned_free(aob_work);
    e08_aligned_free(ssm_a);
    e08_aligned_free(dt_bias);
    e08_aligned_free(ssm_norm_w);
    return 0;
}
