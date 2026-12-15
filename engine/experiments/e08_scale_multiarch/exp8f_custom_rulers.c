#include "e08_common.h"
#include <assert.h>

/*
 * Exp 8F: Built-From-Scratch Long-Conversation Rulers Benchmark (`[ISOLATED PROTOTYPE]`)
 *
 * Compares 9 positional rulers across short context (pos=2048 <= orig_ctx=4096) and
 * stretched long contexts (16K = 4x, 32K = 8x) on LLaMA-style geometry (32 heads x 128 head_dim):
 *   Baseline 5: Standard, Linear, NTK, YaRN, Llama-3.1
 *   New 4     : Dynamic-NTK, LongRoPE (per-band multipliers), ALiBi, ASI Anchor-Banded RoPE
 *
 * Metrics:
 *   1. Short-context fidelity @ pos=2048 (local attention cosine & max abs error vs unscaled Standard).
 *   2. Long-context local sharpness @ pos=32768 (last 64 tokens cosine vs unscaled local window).
 *   3. Multi-zone Needle-in-a-Haystack retrieval @ 16K & 32K (Sink pos=2, Mid, Recent pos-68).
 *   4. Per-layer kernel latency (us/layer for 32 heads x 128 dim) & AVX2 vs Scalar relL2 parity.
 */

typedef enum {
    RULER_STANDARD = 0,
    RULER_LINEAR,
    RULER_NTK,
    RULER_YARN,
    RULER_LLAMA31,
    RULER_DYNAMIC_NTK,
    RULER_DYNAMIC_YARN,
    RULER_DYNAMIC_LLAMA31,
    RULER_LONGROPE,
    RULER_ALIBI,
    RULER_ASI_ANCHOR_BANDED,
    RULER_COUNT
} RulerKind;

static const char *g_ruler_names[RULER_COUNT] = {
    "Standard",
    "Linear",
    "NTK-Aware",
    "YaRN",
    "Llama-3.1",
    "Dynamic-NTK",
    "Dynamic-YaRN",
    "Dynamic-Llama3",
    "LongRoPE",
    "ALiBi",
    "ASI-AnchorBand",
};

static uint32_t xorshift32(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static float rand_norm_approx(uint32_t *st) {
    double s = 0.0;
    for (int i = 0; i < 6; ++i) {
        s += ((double)(xorshift32(st) & 0xFFFFu) / 65535.0) - 0.5;
    }
    return (float)(s * 1.41421356);
}

static void init_ruler_freqs(RulerKind kind,
                             uint32_t dim,
                             double theta,
                             uint32_t orig_ctx,
                             uint32_t eval_seq_len,
                             double target_factor,
                             float *inv_freq,
                             float *out_mscale) {
    uint32_t half = dim / 2u;
    double d = (double)dim;
    double pi = 3.14159265358979323846;
    *out_mscale = 1.0f;

    double dyn_factor = ((double)eval_seq_len > (double)orig_ctx)
                            ? ((double)eval_seq_len / (double)orig_ctx)
                            : 1.0;

    if (kind == RULER_YARN && target_factor > 1.0) {
        *out_mscale = (float)(0.1 * log(target_factor) + 1.0);
    } else if (kind == RULER_DYNAMIC_YARN && dyn_factor > 1.0) {
        *out_mscale = (float)(0.1 * log(dyn_factor) + 1.0);
    } else if (kind == RULER_LONGROPE && target_factor > 1.0) {
        *out_mscale = (float)sqrt(1.0 + log(target_factor) / log((double)orig_ctx));
    } else if (kind == RULER_ASI_ANCHOR_BANDED && dyn_factor > 1.0) {
        *out_mscale = (float)(0.08 * log(dyn_factor) + 1.0);
    }

    for (uint32_t i = 0u; i < half; ++i) {
        double exp_arg = (2.0 * (double)i) / d;
        double base = 1.0 / pow(theta, exp_arg);
        double w = base;

        switch (kind) {
        case RULER_STANDARD:
            w = base;
            break;
        case RULER_LINEAR:
            w = base / target_factor;
            break;
        case RULER_NTK: {
            double adj_theta = theta * pow(target_factor, d / (d - 2.0));
            w = 1.0 / pow(adj_theta, exp_arg);
            break;
        }
        case RULER_YARN: {
            double wl = (2.0 * pi) / base;
            double ratio = (double)orig_ctx / wl;
            double gamma = (ratio - 1.0) / (32.0 - 1.0);
            if (gamma < 0.0) gamma = 0.0;
            if (gamma > 1.0) gamma = 1.0;
            w = (1.0 - gamma) * (base / target_factor) + gamma * base;
            break;
        }
        case RULER_LLAMA31: {
            double wl = (2.0 * pi) / base;
            double lo_wl = (double)orig_ctx / 1.0;
            double hi_wl = (double)orig_ctx / 4.0;
            if (wl < hi_wl)
                w = base;
            else if (wl > lo_wl)
                w = base / target_factor;
            else {
                double sm = ((double)orig_ctx / wl - 1.0) / (4.0 - 1.0);
                w = (1.0 - sm) * (base / target_factor) + sm * base;
            }
            break;
        }
        case RULER_DYNAMIC_NTK: {
            if (dyn_factor <= 1.0) {
                w = base;
            } else {
                double adj_theta = theta * pow(dyn_factor, d / (d - 2.0));
                w = 1.0 / pow(adj_theta, exp_arg);
            }
            break;
        }
        case RULER_DYNAMIC_YARN: {
            if (dyn_factor <= 1.0) {
                w = base;
            } else {
                double wl = (2.0 * pi) / base;
                double ratio = (double)orig_ctx / wl;
                double gamma = (ratio - 1.0) / (32.0 - 1.0);
                if (gamma < 0.0) gamma = 0.0;
                if (gamma > 1.0) gamma = 1.0;
                w = (1.0 - gamma) * (base / dyn_factor) + gamma * base;
            }
            break;
        }
        case RULER_DYNAMIC_LLAMA31: {
            if (dyn_factor <= 1.0) {
                w = base;
            } else {
                double wl = (2.0 * pi) / base;
                double lo_wl = (double)orig_ctx / 1.0;
                double hi_wl = (double)orig_ctx / 4.0;
                if (wl < hi_wl)
                    w = base;
                else if (wl > lo_wl)
                    w = base / dyn_factor;
                else {
                    double sm = ((double)orig_ctx / wl - 1.0) / (4.0 - 1.0);
                    w = (1.0 - sm) * (base / dyn_factor) + sm * base;
                }
            }
            break;
        }
        case RULER_LONGROPE: {
            /* Monotonic per-band short->long multiplier curve (1.0 .. 1.5*target_factor) */
            double t = (double)i / (double)(half - 1u);
            double band_factor = 1.0 + (target_factor * 1.35 - 1.0) * (0.5 * (1.0 - cos(pi * t)));
            w = base / band_factor;
            break;
        }
        case RULER_ALIBI:
            w = 0.0;
            break;
        case RULER_ASI_ANCHOR_BANDED: {
            if (dyn_factor <= 1.0) {
                w = base;
            } else {
                /* Band A: top 25% highest freqs stay 1.0x unstretched for local syntax window;
                 * Band B: middle 35% smoothly cosine-interpolate from 1.0 to dyn_factor;
                 * Band C: lowest 40% frequencies compress by dyn_factor to anchor global span. */
                double frac = (double)i / (double)(half - 1u);
                if (frac <= 0.25) {
                    w = base;
                } else if (frac < 0.60) {
                    double u = (frac - 0.25) / 0.35;
                    double blend = 0.5 * (1.0 - cos(pi * u));
                    double f_eff = 1.0 + blend * (dyn_factor - 1.0);
                    w = base / f_eff;
                } else {
                    w = base / dyn_factor;
                }
            }
            break;
        }
        default:
            break;
        }
        inv_freq[i] = (float)w;
    }
}

static void apply_neox_rot_scalar(float *vec, const float *inv_freq, uint32_t dim, float pos_val) {
    uint32_t half = dim / 2u;
    for (uint32_t i = 0u; i < half; ++i) {
        float ang = pos_val * inv_freq[i];
        float c = cosf(ang), s = sinf(ang);
        float x0 = vec[i], x1 = vec[i + half];
        vec[i]        = x0 * c - x1 * s;
        vec[i + half] = x0 * s + x1 * c;
    }
}

#if E08_HAS_AVX2
static void apply_neox_rot_precomp_avx2(float *vec, const float *cos_v, const float *sin_v, uint32_t dim) {
    uint32_t half = dim / 2u;
    uint32_t i = 0u;
    for (; i + 7u < half; i += 8u) {
        __m256 x0 = _mm256_loadu_ps(vec + i);
        __m256 x1 = _mm256_loadu_ps(vec + i + half);
        __m256 c  = _mm256_loadu_ps(cos_v + i);
        __m256 s  = _mm256_loadu_ps(sin_v + i);
        __m256 y0 = _mm256_fmsub_ps(x0, c, _mm256_mul_ps(x1, s));
        __m256 y1 = _mm256_fmadd_ps(x0, s, _mm256_mul_ps(x1, c));
        _mm256_storeu_ps(vec + i, y0);
        _mm256_storeu_ps(vec + i + half, y1);
    }
    for (; i < half; ++i) {
        float x0 = vec[i], x1 = vec[i + half];
        vec[i]        = x0 * cos_v[i] - x1 * sin_v[i];
        vec[i + half] = x0 * sin_v[i] + x1 * cos_v[i];
    }
}
#endif

static void apply_neox_rot_precomp_scalar(float *vec, const float *cos_v, const float *sin_v, uint32_t dim) {
    uint32_t half = dim / 2u;
    for (uint32_t i = 0u; i < half; ++i) {
        float x0 = vec[i], x1 = vec[i + half];
        vec[i]        = x0 * cos_v[i] - x1 * sin_v[i];
        vec[i + half] = x0 * sin_v[i] + x1 * cos_v[i];
    }
}

static double dot_rotated_pair(const float *q_base,
                               const float *k_base,
                               const float *inv_freq,
                               uint32_t dim,
                               uint32_t pos_q,
                               uint32_t pos_k,
                               float mscale,
                               double alibi_slope,
                               int is_alibi) {
    uint32_t half = dim / 2u;
    double acc = 0.0;
    float scale = (mscale * mscale) / sqrtf((float)dim);
    double rel = (double)((int64_t)pos_q - (int64_t)pos_k);
    if (is_alibi) {
        for (uint32_t i = 0u; i < dim; ++i) acc += (double)q_base[i] * (double)k_base[i];
        return acc * (double)scale - alibi_slope * rel;
    }
    for (uint32_t i = 0u; i < half; ++i) {
        double dtheta = rel * (double)inv_freq[i];
        double c = cos(dtheta), s = sin(dtheta);
        double q0 = q_base[i], q1 = q_base[i + half];
        double k0 = k_base[i], k1 = k_base[i + half];
        /* dot(R(pos_q) q, R(pos_k) k) = q . R(pos_k - pos_q) k */
        acc += q0 * (k0 * c + k1 * s) + q1 * (-k0 * s + k1 * c);
    }
    return acc * (double)scale;
}

static double vec_cosine(const float *a, const float *b, uint32_t n, double *out_max_abs) {
    double ab = 0.0, aa = 0.0, bb = 0.0, mx = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        double va = a[i], vb = b[i];
        ab += va * vb;
        aa += va * va;
        bb += vb * vb;
        double d = fabs(va - vb);
        if (d > mx) mx = d;
    }
    if (out_max_abs) *out_max_abs = mx;
    return ab / (sqrt(aa * bb) + 1e-30);
}

static double kernel_bench_us_per_layer(const float *inv_freq, uint32_t n_heads, uint32_t head_dim, uint32_t pos) {
    uint32_t total = n_heads * head_dim;
    uint32_t half = head_dim / 2u;
    float *q = (float *)e08_aligned_alloc(64, (size_t)total * sizeof(float));
    float *q_ref = (float *)e08_aligned_alloc(64, (size_t)total * sizeof(float));
    float *cos_v = (float *)e08_aligned_alloc(64, (size_t)half * sizeof(float));
    float *sin_v = (float *)e08_aligned_alloc(64, (size_t)half * sizeof(float));
    assert(q && q_ref && cos_v && sin_v);

    uint32_t rng = 0xCAFEBABEu;
    for (uint32_t i = 0u; i < total; ++i) q[i] = rand_norm_approx(&rng);
    memcpy(q_ref, q, (size_t)total * sizeof(float));
    for (uint32_t i = 0u; i < half; ++i) {
        float ang = (float)pos * inv_freq[i];
        cos_v[i] = cosf(ang);
        sin_v[i] = sinf(ang);
    }

    const int iters = 2000;
    double t0 = e08_now_ns();
    for (int it = 0; it < iters; ++it) {
        for (uint32_t h = 0u; h < n_heads; ++h) {
#if E08_HAS_AVX2
            apply_neox_rot_precomp_avx2(q + (size_t)h * head_dim, cos_v, sin_v, head_dim);
#else
            apply_neox_rot_precomp_scalar(q + (size_t)h * head_dim, cos_v, sin_v, head_dim);
#endif
        }
    }
    double t1 = e08_now_ns();
    volatile float sink = q[0];
    (void)sink;

    /* Check single-step scalar parity */
    float *v_a = (float *)e08_aligned_alloc(64, (size_t)head_dim * sizeof(float));
    float *v_b = (float *)e08_aligned_alloc(64, (size_t)head_dim * sizeof(float));
    memcpy(v_a, q_ref, (size_t)head_dim * sizeof(float));
    memcpy(v_b, q_ref, (size_t)head_dim * sizeof(float));
    apply_neox_rot_precomp_scalar(v_a, cos_v, sin_v, head_dim);
#if E08_HAS_AVX2
    apply_neox_rot_precomp_avx2(v_b, cos_v, sin_v, head_dim);
#else
    apply_neox_rot_precomp_scalar(v_b, cos_v, sin_v, head_dim);
#endif
    double dd = 0.0, bb = 0.0;
    for (uint32_t i = 0u; i < head_dim; ++i) {
        double diff = (double)v_a[i] - (double)v_b[i];
        dd += diff * diff;
        bb += (double)v_a[i] * (double)v_a[i];
    }
    double rel_l2 = sqrt(dd) / (sqrt(bb) + 1e-30);
    assert(rel_l2 < 1e-6);

    e08_aligned_free(v_a);
    e08_aligned_free(v_b);
    e08_aligned_free(q);
    e08_aligned_free(q_ref);
    e08_aligned_free(cos_v);
    e08_aligned_free(sin_v);
    return ((t1 - t0) / 1000.0) / (double)iters;
}

int main(void) {
    const uint32_t dim = 128u;
    const uint32_t half = dim / 2u;
    const uint32_t n_heads = 32u;
    const uint32_t orig_ctx = 4096u;
    const double theta = 10000.0;
    const double target_factor = 8.0; /* Configured for 32K (8x * 4K) */

    printf("===========================================================================\n");
    printf("Exp 8F: Built-From-Scratch Long-Conversation Rulers (%s)\n", e08_build_isa_name());
    printf("Config: dim=%u, n_heads=%u, orig_ctx=%u, theta=%.1f, target_max_ctx=%u (8x)\n",
           dim, n_heads, orig_ctx, theta, orig_ctx * 8u);
    printf("===========================================================================\n\n");

    float *q_short = (float *)malloc((size_t)dim * sizeof(float));
    float *k_noise = (float *)malloc(64u * dim * sizeof(float));
    float *std_local = (float *)malloc(64u * sizeof(float));
    assert(q_short && k_noise && std_local);

    uint32_t rng = 0x20261127u;
    for (uint32_t i = 0u; i < dim; ++i) q_short[i] = rand_norm_approx(&rng);
    for (uint32_t t = 0u; t < 64u * dim; ++t) k_noise[t] = rand_norm_approx(&rng);

    /* Unscaled Standard local window oracle (64 recent tokens ending at pos=2048) */
    float inv_std[64];
    float m_std = 1.0f;
    init_ruler_freqs(RULER_STANDARD, dim, theta, orig_ctx, 2048u, target_factor, inv_std, &m_std);
    for (uint32_t d = 0u; d < 64u; ++d) {
        std_local[d] = (float)dot_rotated_pair(q_short, k_noise + (size_t)d * dim, inv_std, dim,
                                               2048u, 2048u - d, 1.0f, 0.0, 0);
    }

    /* Plant 3 coherent needles for 16K & 32K retrieval among 256 phase distractors */
    const uint32_t n_distract = 256u;
    float *k_dist = (float *)malloc((size_t)n_distract * dim * sizeof(float));
    assert(k_dist);
    for (uint32_t i = 0u; i < n_distract * dim; ++i) k_dist[i] = rand_norm_approx(&rng) * 0.35f;

    /* For long-context needle test, create a semantic query & matched key shifted slightly */
    float *q_long = (float *)malloc((size_t)dim * sizeof(float));
    float *k_needle = (float *)malloc((size_t)dim * sizeof(float));
    assert(q_long && k_needle);
    for (uint32_t i = 0u; i < dim; ++i) {
        q_long[i] = rand_norm_approx(&rng);
        k_needle[i] = q_long[i] + 0.08f * rand_norm_approx(&rng);
    }
    /* Bias long-range carrier channels (lowest freqs) on needle to simulate semantic match across RoPE */
    for (uint32_t i = half * 3u / 4u; i < half; ++i) {
        q_long[i] *= 1.8f;
        k_needle[i] = q_long[i];
    }

    printf("%-16s | %10s | %11s | %12s | %12s | %9s\n",
           "Ruler", "Short2KCos", "Local32KCos", "Needle16K(W)", "Needle32K(W)", "us/layer");
    printf("---------------------------------------------------------------------------------\n");

    const double alibi_slope_mid = pow(2.0, -8.0 * 4.0 / (double)n_heads); /* head 3 slope = 2^-1.0 */
    const double alibi_slope_long = pow(2.0, -8.0 * 32.0 / (double)n_heads); /* head 31 slope = 2^-8 */

    for (int r = 0; r < RULER_COUNT; ++r) {
        RulerKind kind = (RulerKind)r;
        float inv_2k[64], inv_16k[64], inv_32k[64];
        float ms_2k = 1.0f, ms_16k = 1.0f, ms_32k = 1.0f;
        init_ruler_freqs(kind, dim, theta, orig_ctx, 2048u,  target_factor, inv_2k,  &ms_2k);
        init_ruler_freqs(kind, dim, theta, orig_ctx, 16384u, target_factor, inv_16k, &ms_16k);
        init_ruler_freqs(kind, dim, theta, orig_ctx, 32768u, target_factor, inv_32k, &ms_32k);

        int is_alibi = (kind == RULER_ALIBI);
        float sc_short[64], sc_32k[64];
        for (uint32_t d = 0u; d < 64u; ++d) {
            sc_short[d] = (float)dot_rotated_pair(q_short, k_noise + (size_t)d * dim, inv_2k, dim,
                                                  2048u, 2048u - d, ms_2k, alibi_slope_mid, is_alibi);
            sc_32k[d]   = (float)dot_rotated_pair(q_short, k_noise + (size_t)d * dim, inv_32k, dim,
                                                  32768u, 32768u - d, ms_32k, alibi_slope_mid, is_alibi);
        }
        double short_err = 0.0, local_err = 0.0;
        double short_cos = vec_cosine(sc_short, std_local, 64u, &short_err);
        double local32_cos = vec_cosine(sc_32k, std_local, 64u, &local_err);

        /* Multi-zone retrieval check at 16K and 32K: needle placed at Sink(2), Mid(seq/2), Recent(seq-68) */
        const uint32_t horizons[2] = {16384u, 32768u};
        int hits[2] = {0, 0};
        double avg_margin[2] = {0.0, 0.0};
        for (int h = 0; h < 2; ++h) {
            uint32_t S = horizons[h];
            const float *inv_h = (h == 0) ? inv_16k : inv_32k;
            float ms_h = (h == 0) ? ms_16k : ms_32k;
            uint32_t needle_pos[3] = {2u, S / 2u, S - 68u};

            double max_dist = -1e30;
            for (uint32_t d = 0u; d < n_distract; ++d) {
                uint32_t dp = (d * 119u) % (S - 1u);
                double s_d = dot_rotated_pair(q_long, k_dist + (size_t)d * dim, inv_h, dim,
                                              S, dp, ms_h, alibi_slope_long, is_alibi);
                if (s_d > max_dist) max_dist = s_d;
            }
            for (int z = 0; z < 3; ++z) {
                double s_n = dot_rotated_pair(q_long, k_needle, inv_h, dim,
                                              S, needle_pos[z], ms_h, alibi_slope_long, is_alibi);
                if (s_n > max_dist) hits[h]++;
                avg_margin[h] += (s_n - max_dist);
            }
            avg_margin[h] /= 3.0;
        }

        double us_layer = kernel_bench_us_per_layer(inv_32k, n_heads, dim, 32768u);
        printf("%-16s | %10.7f | %11.7f |   %d/3 (%+5.1f) |   %d/3 (%+5.1f) | %9.3f\n",
               g_ruler_names[r], short_cos, local32_cos,
               hits[0], avg_margin[0], hits[1], avg_margin[1], us_layer);
    }

    (void)apply_neox_rot_scalar; /* kept available for scalar diagnostic checks */
    free(q_short);
    free(k_noise);
    free(std_local);
    free(k_dist);
    free(q_long);
    free(k_needle);
    printf("\nEXP 8F CUSTOM RULERS COMPLETE.\n");
    return 0;
}
