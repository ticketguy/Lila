/*
 * exp_c4_combo_lut.c — Exp C4: Shared Input-Combination Lookup Tables (vpshufb vs Port-0 Wall)
 *
 * Benchmarks and accuracy-checks 4 formats head-to-head on real Qwen3.5-0.8B 24-layer
 * FFN gate+up weights (48 matrices x 3584 x 1024 = 176.16M weights) and real activations
 * captured from the Q6_K forward pass for both B=1 and B=2:
 *   1. Q6_K          (6.5625 bpw, production reference)
 *   2. Q4_REPACK     (4.25   bpw, with full-row prefetch fix from M1)
 *   3. Q3_SPLITLUT   (3.125  bpw, existing q4k.h split hi2/lo1 LUT kernel)
 *   4. Q3_COMBOLUT_V2(3.25   bpw, per-64 3-plane 4-weight shared vpshufb LUT + full-tile prefetch + fused B=2)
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

/* ───────────────────── Minimal Q6_K Forward Pass for Real Activations ───────────────────── */

static inline __m256 c4_expf_avx2(__m256 x)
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

static void rmsnorm(float *out, const float *x, const float *w, uint32_t n, float eps)
{
    float ss = 0.0f;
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
        float c = cosf(angle), s = sinf(angle);
        float x0 = vec[i], x1 = vec[i + half];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x0 * s + x1 * c;
    }
}

static void q6k_matvec_simple(const uint8_t *w, const LilaQ8KBlock *qx, float *out, int rows, int bpr)
{
    size_t rb = (size_t)bpr * Q6_K_BLOCK_SIZE;
    int i = 0;
    for (; i + 1 < rows; i += 2)
    {
        const uint8_t *rp = w + (size_t)i * rb;
        q6k_dot2_q8k_avx2(rp, rp + rb, qx, bpr, &out[i], &out[i + 1]);
    }
    for (; i < rows; ++i)
        out[i] = q6k_dot_q8k_simd(w + (size_t)i * rb, qx, bpr);
}

static void capture_real_ffn_activations(const AsiV2Cartridge *cart, float *out_act[2][24])
{
    const AsiV2ModelConfig *c = &cart->config;
    uint32_t H = c->hidden_size, I = c->intermediate_size, qkv_dim = c->ssm_inner_size * 3;
    uint32_t max_ctx = 16;

    float *x = (float *)asi_aligned_alloc(64, H * sizeof(float));
    float *xn = (float *)asi_aligned_alloc(64, H * sizeof(float));
    float *qkv = (float *)asi_aligned_alloc(64, qkv_dim * sizeof(float));
    float *z = (float *)asi_aligned_alloc(64, c->ssm_inner_size * sizeof(float));
    float *qg = (float *)asi_aligned_alloc(64, (size_t)c->n_heads * 2 * c->head_dim * sizeof(float));
    float *k = (float *)asi_aligned_alloc(64, (size_t)c->n_kv_heads * c->head_dim * sizeof(float));
    float *v = (float *)asi_aligned_alloc(64, (size_t)c->n_kv_heads * c->head_dim * sizeof(float));
    size_t ao = (size_t)c->n_heads * c->head_dim;
    if (c->ssm_inner_size > ao) ao = c->ssm_inner_size;
    float *attn_out = (float *)asi_aligned_alloc(64, ao * sizeof(float));
    float *proj_out = (float *)asi_aligned_alloc(64, H * sizeof(float));
    float *fg = (float *)asi_aligned_alloc(64, I * sizeof(float));
    float *fu = (float *)asi_aligned_alloc(64, I * sizeof(float));
    float *alpha = (float *)asi_aligned_alloc(64, c->ssm_time_step_rank * sizeof(float));
    float *beta = (float *)asi_aligned_alloc(64, c->ssm_time_step_rank * sizeof(float));
    float *scores = (float *)calloc(max_ctx, sizeof(float));
    float *inv_freq = (float *)malloc((c->rope_dim / 2) * sizeof(float));
    for (uint32_t i = 0; i < c->rope_dim / 2; ++i)
        inv_freq[i] = 1.0f / powf(c->rope_theta, (float)(2 * i) / (float)c->rope_dim);

    float *conv_st[24] = {0}, *ssm_st[24] = {0};
    uint16_t *k_cache[24] = {0}, *v_cache[24] = {0};
    for (uint32_t l = 0; l < c->n_layers; ++l)
    {
        if ((l + 1) % c->full_attention_interval != 0)
        {
            conv_st[l] = (float *)calloc((size_t)(c->ssm_conv_kernel - 1) * qkv_dim, sizeof(float));
            ssm_st[l] = (float *)calloc((size_t)c->ssm_group_count * c->ssm_state_size * (c->ssm_inner_size / c->ssm_group_count), sizeof(float));
        }
        else
        {
            k_cache[l] = (uint16_t *)calloc((size_t)max_ctx * c->n_kv_heads * c->head_dim, sizeof(uint16_t));
            v_cache[l] = (uint16_t *)calloc((size_t)max_ctx * c->n_kv_heads * c->head_dim, sizeof(uint16_t));
        }
    }

    const AsiV2TensorEntry *emb = must_t(cart, "token_embd.weight");
    size_t emb_rb = lila_quant_row_bytes(emb->quant_type, (int)H, 0);
    int32_t toks[2] = {9707, 374}; /* two real prompt tokens */
    LilaQ8KBlock qx[16];
    char nm[64];

    for (uint32_t pos = 0; pos < 2; ++pos)
    {
        lila_dequant_row(x, tensor_data(cart, emb) + (size_t)toks[pos] * emb_rb, (int)H, emb->quant_type, 0);
        for (uint32_t l = 0; l < c->n_layers; ++l)
        {
            int is_full = ((l + 1) % c->full_attention_interval == 0);
            snprintf(nm, sizeof(nm), "blk.%u.attn_norm.weight", l);
            rmsnorm(xn, x, (const float *)tensor_data(cart, must_t(cart, nm)), H, c->rms_norm_eps);
            quantize_vec_q8k(qx, xn, (int)H);

            if (!is_full)
            {
                snprintf(nm, sizeof(nm), "blk.%u.attn_qkv.weight", l);
                const AsiV2TensorEntry *t_qkv = must_t(cart, nm);
                q6k_matvec_simple(tensor_data(cart, t_qkv), qx, qkv, (int)t_qkv->shape[1], (int)H / 256);
                snprintf(nm, sizeof(nm), "blk.%u.attn_gate.weight", l);
                const AsiV2TensorEntry *t_g = must_t(cart, nm);
                q6k_matvec_simple(tensor_data(cart, t_g), qx, z, (int)t_g->shape[1], (int)H / 256);
                snprintf(nm, sizeof(nm), "blk.%u.ssm_alpha.weight", l);
                const AsiV2TensorEntry *t_a = must_t(cart, nm);
                q6k_matvec_simple(tensor_data(cart, t_a), qx, alpha, (int)t_a->shape[1], (int)H / 256);
                snprintf(nm, sizeof(nm), "blk.%u.ssm_beta.weight", l);
                const AsiV2TensorEntry *t_b = must_t(cart, nm);
                q6k_matvec_simple(tensor_data(cart, t_b), qx, beta, (int)t_b->shape[1], (int)H / 256);

                snprintf(nm, sizeof(nm), "blk.%u.ssm_conv1d.weight", l);
                const float *cw = (const float *)tensor_data(cart, must_t(cart, nm));
                uint32_t ck = c->ssm_conv_kernel, cs = ck - 1;
                for (uint32_t d = 0; d < qkv_dim; ++d)
                {
                    const float *cwc = cw + (size_t)d * ck;
                    float acc = qkv[d] * cwc[cs];
                    for (uint32_t j = 0; j < cs; ++j) acc += conv_st[l][(size_t)j * qkv_dim + d] * cwc[j];
                    for (uint32_t j = 0; j + 1 < cs; ++j) conv_st[l][(size_t)j * qkv_dim + d] = conv_st[l][(size_t)(j + 1) * qkv_dim + d];
                    conv_st[l][(size_t)(cs - 1) * qkv_dim + d] = qkv[d];
                    qkv[d] = fast_silu(acc);
                }

                snprintf(nm, sizeof(nm), "blk.%u.ssm_a", l); const float *sa = (const float *)tensor_data(cart, must_t(cart, nm));
                snprintf(nm, sizeof(nm), "blk.%u.ssm_dt.bias", l); const float *dt = (const float *)tensor_data(cart, must_t(cart, nm));
                snprintf(nm, sizeof(nm), "blk.%u.ssm_norm.weight", l); const float *sn = (const float *)tensor_data(cart, must_t(cart, nm));
                uint32_t nh = c->ssm_group_count, kd = c->ssm_state_size, vd = c->ssm_inner_size / nh;
                float q_scale = 1.0f / sqrtf((float)kd);
                for (uint32_t h = 0; h < nh; ++h)
                {
                    float *qh = qkv + (size_t)h * kd;
                    float *kh = qkv + c->ssm_inner_size + (size_t)h * kd;
                    float *vh = qkv + 2 * c->ssm_inner_size + (size_t)h * vd;
                    float *oh = attn_out + (size_t)h * vd;
                    float *gh = z + (size_t)h * vd;
                    float *S = ssm_st[l] + (size_t)h * kd * vd;
                    float qn = 0.0f, kn = 0.0f;
                    for (uint32_t j = 0; j < kd; ++j) { qn += qh[j] * qh[j]; kn += kh[j] * kh[j]; }
                    float iq = q_scale / sqrtf(qn + 1e-6f), ik = 1.0f / sqrtf(kn + 1e-6f);
                    for (uint32_t j = 0; j < kd; ++j) { qh[j] *= iq; kh[j] *= ik; }
                    float decay = expf(sa[h] * fast_softplus(alpha[h] + dt[h]));
                    float bh = fast_sigmoid(beta[h]);
                    for (uint32_t j = 0; j < kd; ++j)
                        for (uint32_t d = 0; d < vd; ++d) S[(size_t)j * vd + d] *= decay;
                    for (uint32_t d = 0; d < vd; ++d)
                    {
                        float kv = 0.0f;
                        for (uint32_t j = 0; j < kd; ++j) kv += S[(size_t)j * vd + d] * kh[j];
                        float delta = (vh[d] - kv) * bh;
                        float o_val = 0.0f;
                        for (uint32_t j = 0; j < kd; ++j)
                        {
                            float nv = S[(size_t)j * vd + d] + kh[j] * delta;
                            S[(size_t)j * vd + d] = nv;
                            o_val += nv * qh[j];
                        }
                        oh[d] = o_val;
                    }
                    rmsnorm(oh, oh, sn, vd, c->rms_norm_eps);
                    for (uint32_t d = 0; d < vd; ++d) oh[d] *= fast_silu(gh[d]);
                }

                snprintf(nm, sizeof(nm), "blk.%u.ssm_out.weight", l);
                const AsiV2TensorEntry *t_so = must_t(cart, nm);
                quantize_vec_q8k(qx, attn_out, (int)c->ssm_inner_size);
                q6k_matvec_simple(tensor_data(cart, t_so), qx, proj_out, (int)H, (int)c->ssm_inner_size / 256);
                for (uint32_t i = 0; i < H; ++i) x[i] += proj_out[i];
            }
            else
            {
                snprintf(nm, sizeof(nm), "blk.%u.attn_q.weight", l);
                const AsiV2TensorEntry *t_q = must_t(cart, nm);
                q6k_matvec_simple(tensor_data(cart, t_q), qx, qg, (int)t_q->shape[1], (int)H / 256);
                snprintf(nm, sizeof(nm), "blk.%u.attn_k.weight", l);
                const AsiV2TensorEntry *t_k = must_t(cart, nm);
                q6k_matvec_simple(tensor_data(cart, t_k), qx, k, (int)t_k->shape[1], (int)H / 256);
                snprintf(nm, sizeof(nm), "blk.%u.attn_v.weight", l);
                const AsiV2TensorEntry *t_v = must_t(cart, nm);
                q6k_matvec_simple(tensor_data(cart, t_v), qx, v, (int)t_v->shape[1], (int)H / 256);

                snprintf(nm, sizeof(nm), "blk.%u.attn_k_norm.weight", l); const float *knw = (const float *)tensor_data(cart, must_t(cart, nm));
                snprintf(nm, sizeof(nm), "blk.%u.attn_q_norm.weight", l); const float *qnw = (const float *)tensor_data(cart, must_t(cart, nm));
                uint32_t nkv = c->n_kv_heads, hd = c->head_dim, kvd = nkv * hd, gqa = c->n_heads / nkv;
                for (uint32_t h = 0; h < nkv; ++h)
                {
                    rmsnorm(k + h * hd, k + h * hd, knw, hd, c->rms_norm_eps);
                    apply_rope_neox_partial(k + h * hd, c->rope_dim, pos, c->rope_theta, inv_freq);
                }
                for (uint32_t i = 0; i < kvd; ++i)
                {
                    k_cache[l][(size_t)pos * kvd + i] = fp32_to_fp16(k[i]);
                    v_cache[l][(size_t)pos * kvd + i] = fp32_to_fp16(v[i]);
                }
                float asc = 1.0f / sqrtf((float)hd);
                for (uint32_t h = 0; h < c->n_heads; ++h)
                {
                    float qh[256], gh[256];
                    memcpy(qh, qg + (size_t)h * 2 * hd, hd * sizeof(float));
                    memcpy(gh, qg + (size_t)h * 2 * hd + hd, hd * sizeof(float));
                    rmsnorm(qh, qh, qnw, hd, c->rms_norm_eps);
                    apply_rope_neox_partial(qh, c->rope_dim, pos, c->rope_theta, inv_freq);
                    uint32_t kvh = h / gqa;
                    float ms = -1e30f;
                    for (uint32_t p = 0; p <= pos; ++p)
                    {
                        float s = 0.0f;
                        const uint16_t *kp = k_cache[l] + (size_t)p * kvd + (size_t)kvh * hd;
                        for (uint32_t d = 0; d < hd; ++d) s += qh[d] * fp16_to_fp32(kp[d]);
                        scores[p] = s * asc;
                        if (scores[p] > ms) ms = scores[p];
                    }
                    float se = 0.0f;
                    for (uint32_t p = 0; p <= pos; ++p) { scores[p] = expf(scores[p] - ms); se += scores[p]; }
                    float inv_se = 1.0f / se;
                    float *oh = attn_out + (size_t)h * hd;
                    memset(oh, 0, hd * sizeof(float));
                    for (uint32_t p = 0; p <= pos; ++p)
                    {
                        float prob = scores[p] * inv_se;
                        const uint16_t *vp = v_cache[l] + (size_t)p * kvd + (size_t)kvh * hd;
                        for (uint32_t d = 0; d < hd; ++d) oh[d] += prob * fp16_to_fp32(vp[d]);
                    }
                    for (uint32_t d = 0; d < hd; ++d) oh[d] *= fast_sigmoid(gh[d]);
                }

                snprintf(nm, sizeof(nm), "blk.%u.attn_output.weight", l);
                const AsiV2TensorEntry *t_ao = must_t(cart, nm);
                quantize_vec_q8k(qx, attn_out, (int)(c->n_heads * hd));
                q6k_matvec_simple(tensor_data(cart, t_ao), qx, proj_out, (int)H, (int)(c->n_heads * hd) / 256);
                for (uint32_t i = 0; i < H; ++i) x[i] += proj_out[i];
            }

            snprintf(nm, sizeof(nm), "blk.%u.post_attention_norm.weight", l);
            rmsnorm(xn, x, (const float *)tensor_data(cart, must_t(cart, nm)), H, c->rms_norm_eps);
            memcpy(out_act[pos][l], xn, H * sizeof(float));

            quantize_vec_q8k(qx, xn, (int)H);
            snprintf(nm, sizeof(nm), "blk.%u.ffn_gate.weight", l);
            q6k_matvec_simple(tensor_data(cart, must_t(cart, nm)), qx, fg, (int)I, (int)H / 256);
            snprintf(nm, sizeof(nm), "blk.%u.ffn_up.weight", l);
            q6k_matvec_simple(tensor_data(cart, must_t(cart, nm)), qx, fu, (int)I, (int)H / 256);
            for (uint32_t i = 0; i < I; ++i) fg[i] = fast_silu(fg[i]) * fu[i];

            quantize_vec_q8k(qx, fg, (int)I);
            snprintf(nm, sizeof(nm), "blk.%u.ffn_down.weight", l);
            q6k_matvec_simple(tensor_data(cart, must_t(cart, nm)), qx, proj_out, (int)H, (int)I / 256);
            for (uint32_t i = 0; i < H; ++i) x[i] += proj_out[i];
        }
    }

    for (uint32_t l = 0; l < c->n_layers; ++l)
    {
        free(conv_st[l]); free(ssm_st[l]); free(k_cache[l]); free(v_cache[l]);
    }
    free(inv_freq); free(scores);
    asi_aligned_free(x); asi_aligned_free(xn); asi_aligned_free(qkv); asi_aligned_free(z);
    asi_aligned_free(qg); asi_aligned_free(k); asi_aligned_free(v);
    asi_aligned_free(attn_out); asi_aligned_free(proj_out);
    asi_aligned_free(fg); asi_aligned_free(fu); asi_aligned_free(alpha); asi_aligned_free(beta);
}

/* ───────────────────── Format 4: Q3_COMBOLUT_V2 (Per-64 3-Plane ComboLUT, 3.25 bpw) ───────────────────── */
/*
 * Layout:
 *   Tile = 64 rows x 64 cols (Q3_V2_BLK_BYTES = 1664 bytes = 26 * 64B cache lines -> 3.25 bpw).
 *   Within each 64x64 block:
 *     - 16 groups g = 0..15 (4 cols per group).
 *     - For each group g, 96 consecutive bytes:
 *         bytes [0..31]  = plane b2 (MSB): lo nibble = rows 0..31, hi nibble = rows 32..63
 *         bytes [32..63] = plane b1 (mid)
 *         bytes [64..95] = plane b0 (LSB)
 *     - Followed by 128 bytes = 64 x fp16 row scales for this 64-col block.
 *   Weight reconstruction: w ≈ step * (4*(b2 - 0.5) + 2*(b1 - 0.5) + (b0 - 0.5)) = step * (q - 3.5).
 *   Shared LUT: ONE 16-entry int8_t table per 4-col group g (256B per 64 cols = 4 KB for cols=1024).
 */
#define Q3_V2_TILE_ROWS 64
#define Q3_V2_BLK_COLS  64
#define Q3_V2_BLK_BYTES 1664

typedef struct {
    _Alignas(16) int8_t lut[16][16]; /* 16 groups x 16 nibble combinations = 256 B */
    float xs;
} Q3V2LutBlock;

static void quant_group64_q3(const float *w, int avail, int search_steps, uint16_t *out_step, int q3_out[64])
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

static void requant_q3_combolut_v2(const float *src_f32, int rows, int cols, int search_steps, uint8_t *dst)
{
    int n_tiles = (rows + Q3_V2_TILE_ROWS - 1) / Q3_V2_TILE_ROWS;
    int n_blk64 = (cols + Q3_V2_BLK_COLS - 1) / Q3_V2_BLK_COLS;
    size_t tile_bytes = (size_t)n_blk64 * Q3_V2_BLK_BYTES;
    memset(dst, 0, (size_t)n_tiles * tile_bytes);

    for (int tile = 0; tile < n_tiles; ++tile) {
        int r_base = tile * Q3_V2_TILE_ROWS;
        int valid = rows - r_base;
        if (valid > Q3_V2_TILE_ROWS) valid = Q3_V2_TILE_ROWS;
        uint8_t *tp = dst + (size_t)tile * tile_bytes;

        for (int lr = 0; lr < valid; ++lr) {
            int r = r_base + lr;
            int bo = lr & 31;
            int sh = (lr >= 32) ? 4 : 0;
            const float *row_in = src_f32 + (size_t)r * (size_t)cols;

            for (int blk = 0; blk < n_blk64; ++blk) {
                int base = blk * Q3_V2_BLK_COLS;
                int avail = cols - base;
                if (avail > Q3_V2_BLK_COLS) avail = Q3_V2_BLK_COLS;
                uint16_t sc16 = 0;
                int q3[64];
                quant_group64_q3(row_in + base, avail, search_steps, &sc16, q3);

                uint8_t *bp = tp + (size_t)blk * Q3_V2_BLK_BYTES;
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

static inline void q3_v2_build_lut(Q3V2LutBlock *luts, const float *x, int cols)
{
    const __m256 s0_lo = _mm256_setr_ps(-0.5f,  0.5f, -0.5f,  0.5f, -0.5f,  0.5f, -0.5f,  0.5f);
    const __m256 s1_lo = _mm256_setr_ps(-0.5f, -0.5f,  0.5f,  0.5f, -0.5f, -0.5f,  0.5f,  0.5f);
    const __m256 s2_lo = _mm256_setr_ps(-0.5f, -0.5f, -0.5f, -0.5f,  0.5f,  0.5f,  0.5f,  0.5f);
    const __m256 s3_lo = _mm256_set1_ps(-0.5f);
    const __m256 s3_hi = _mm256_set1_ps( 0.5f);
    const __m128i min_i8 = _mm_set1_epi8(-127);
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));

    int n_blk64 = (cols + Q3_V2_BLK_COLS - 1) / Q3_V2_BLK_COLS;
    for (int blk = 0; blk < n_blk64; ++blk) {
        float xb[64];
        int base = blk * 64;
        int avail = cols - base;
        if (avail >= 64) memcpy(xb, x + base, 64 * sizeof(float));
        else {
            memcpy(xb, x + base, (size_t)avail * sizeof(float));
            memset(xb + avail, 0, (size_t)(64 - avail) * sizeof(float));
        }
        /* Compute max_{g=0..15} 0.5 * (|x0|+|x1|+|x2|+|x3|) using AVX2 */
        __m256 vmax = _mm256_set1_ps(1e-12f);
        for (int i = 0; i < 64; i += 16) {
            __m256 a = _mm256_and_ps(_mm256_loadu_ps(xb + i), abs_mask);
            __m256 b = _mm256_and_ps(_mm256_loadu_ps(xb + i + 8), abs_mask);
            __m256 s1 = _mm256_hadd_ps(a, b); /* [g0_01, g0_23, g2_01, g2_23, g1_01, g1_23, g3_01, g3_23] */
            __m256 s2 = _mm256_hadd_ps(s1, s1);
            vmax = _mm256_max_ps(vmax, s2);
        }
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        float m = 0.5f * _mm_cvtss_f32(m128);

        Q3V2LutBlock *lb = &luts[blk];
        lb->xs = m / 127.0f;
        float inv = 1.0f / lb->xs;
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
            _mm_storeu_si128((__m128i *)lb->lut[g], p8);
        }
    }
}

static inline void q3_v2_tile_b1_avx2(const uint8_t *tile_ptr, int n_blk64,
                                      const Q3V2LutBlock *luts, int valid_rows,
                                      float *out_rows)
{
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    _Alignas(32) float acc[64];
    for (int i = 0; i < 64; i += 8) _mm256_store_ps(acc + i, _mm256_setzero_ps());

    for (int blk = 0; blk < n_blk64; ++blk) {
        const uint8_t *bp = tile_ptr + (size_t)blk * Q3_V2_BLK_BYTES;
        if (blk + 2 < n_blk64) {
            const uint8_t *pf = bp + 2 * Q3_V2_BLK_BYTES;
            for (size_t off = 0; off < Q3_V2_BLK_BYTES; off += 128) LILA_PREFETCH(pf + off);
        }
        const Q3V2LutBlock *lb = &luts[blk];

        __m256i a2_0 = _mm256_setzero_si256(), a2_1 = _mm256_setzero_si256();
        __m256i a2_2 = _mm256_setzero_si256(), a2_3 = _mm256_setzero_si256();
        __m256i a1_0 = _mm256_setzero_si256(), a1_1 = _mm256_setzero_si256();
        __m256i a1_2 = _mm256_setzero_si256(), a1_3 = _mm256_setzero_si256();
        __m256i a0_0 = _mm256_setzero_si256(), a0_1 = _mm256_setzero_si256();
        __m256i a0_2 = _mm256_setzero_si256(), a0_3 = _mm256_setzero_si256();

        for (int g = 0; g < 16; ++g) {
            const uint8_t *gp = bp + (size_t)g * 96u;
            __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lb->lut[g]));

            __m256i w2 = _mm256_loadu_si256((const __m256i *)(gp + 0));
            __m256i v2l = _mm256_shuffle_epi8(lut, _mm256_and_si256(w2, mask_lo));
            __m256i v2h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(w2, 4), mask_lo));
            a2_0 = _mm256_add_epi16(a2_0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v2l)));
            a2_1 = _mm256_add_epi16(a2_1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v2l, 1)));
            a2_2 = _mm256_add_epi16(a2_2, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v2h)));
            a2_3 = _mm256_add_epi16(a2_3, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v2h, 1)));

            __m256i w1 = _mm256_loadu_si256((const __m256i *)(gp + 32));
            __m256i v1l = _mm256_shuffle_epi8(lut, _mm256_and_si256(w1, mask_lo));
            __m256i v1h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_lo));
            a1_0 = _mm256_add_epi16(a1_0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v1l)));
            a1_1 = _mm256_add_epi16(a1_1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v1l, 1)));
            a1_2 = _mm256_add_epi16(a1_2, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v1h)));
            a1_3 = _mm256_add_epi16(a1_3, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v1h, 1)));

            __m256i w0 = _mm256_loadu_si256((const __m256i *)(gp + 64));
            __m256i v0l = _mm256_shuffle_epi8(lut, _mm256_and_si256(w0, mask_lo));
            __m256i v0h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_lo));
            a0_0 = _mm256_add_epi16(a0_0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v0l)));
            a0_1 = _mm256_add_epi16(a0_1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v0l, 1)));
            a0_2 = _mm256_add_epi16(a0_2, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v0h)));
            a0_3 = _mm256_add_epi16(a0_3, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v0h, 1)));
        }

        __m256i s0 = _mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(a2_0, 2), _mm256_slli_epi16(a1_0, 1)), a0_0);
        __m256i s1 = _mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(a2_1, 2), _mm256_slli_epi16(a1_1, 1)), a0_1);
        __m256i s2 = _mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(a2_2, 2), _mm256_slli_epi16(a1_2, 1)), a0_2);
        __m256i s3 = _mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(a2_3, 2), _mm256_slli_epi16(a1_3, 1)), a0_3);

        const uint16_t *sp = (const uint16_t *)(bp + 1536u);
        __m256 vxs = _mm256_set1_ps(lb->xs);
        #define Q3V2_ACC8(S_128, OFF) do { \
            __m256 ws = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sp + (OFF)))), vxs); \
            __m256 fv = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(S_128)); \
            _mm256_store_ps(acc + (OFF), _mm256_fmadd_ps(fv, ws, _mm256_load_ps(acc + (OFF)))); \
        } while (0)
        Q3V2_ACC8(_mm256_castsi256_si128(s0),  0);
        Q3V2_ACC8(_mm256_extracti128_si256(s0, 1),  8);
        Q3V2_ACC8(_mm256_castsi256_si128(s1), 16);
        Q3V2_ACC8(_mm256_extracti128_si256(s1, 1), 24);
        Q3V2_ACC8(_mm256_castsi256_si128(s2), 32);
        Q3V2_ACC8(_mm256_extracti128_si256(s2, 1), 40);
        Q3V2_ACC8(_mm256_castsi256_si128(s3), 48);
        Q3V2_ACC8(_mm256_extracti128_si256(s3, 1), 56);
        #undef Q3V2_ACC8
    }

    if (valid_rows == 64) {
        for (int i = 0; i < 64; i += 8) _mm256_storeu_ps(out_rows + i, _mm256_load_ps(acc + i));
    } else {
        memcpy(out_rows, acc, (size_t)valid_rows * sizeof(float));
    }
}

/* Fused B=2 kernel: processes rows 0..31 then 32..63 so all 12 int16 accumulators stay in YMM registers */
static inline void q3_v2_tile_b2_avx2(const uint8_t *tile_ptr, int n_blk64,
                                      const Q3V2LutBlock *luts0, const Q3V2LutBlock *luts1,
                                      int valid_rows, float *out0, float *out1)
{
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    _Alignas(32) float acc0[64], acc1[64];
    for (int i = 0; i < 64; i += 8) {
        _mm256_store_ps(acc0 + i, _mm256_setzero_ps());
        _mm256_store_ps(acc1 + i, _mm256_setzero_ps());
    }

    for (int blk = 0; blk < n_blk64; ++blk) {
        const uint8_t *bp = tile_ptr + (size_t)blk * Q3_V2_BLK_BYTES;
        if (blk + 2 < n_blk64) {
            const uint8_t *pf = bp + 2 * Q3_V2_BLK_BYTES;
            for (size_t off = 0; off < Q3_V2_BLK_BYTES; off += 128) LILA_PREFETCH(pf + off);
        }
        const Q3V2LutBlock *lb0 = &luts0[blk];
        const Q3V2LutBlock *lb1 = &luts1[blk];
        const uint16_t *sp = (const uint16_t *)(bp + 1536u);

        for (int half = 0; half < 2; ++half) {
            int row_off = half * 32;
            if (row_off >= valid_rows) break;

            __m256i a2_t0_0 = _mm256_setzero_si256(), a2_t0_1 = _mm256_setzero_si256();
            __m256i a1_t0_0 = _mm256_setzero_si256(), a1_t0_1 = _mm256_setzero_si256();
            __m256i a0_t0_0 = _mm256_setzero_si256(), a0_t0_1 = _mm256_setzero_si256();
            __m256i a2_t1_0 = _mm256_setzero_si256(), a2_t1_1 = _mm256_setzero_si256();
            __m256i a1_t1_0 = _mm256_setzero_si256(), a1_t1_1 = _mm256_setzero_si256();
            __m256i a0_t1_0 = _mm256_setzero_si256(), a0_t1_1 = _mm256_setzero_si256();

            for (int g = 0; g < 16; ++g) {
                const uint8_t *gp = bp + (size_t)g * 96u;
                __m256i lut0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lb0->lut[g]));
                __m256i lut1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lb1->lut[g]));

                __m256i w2 = _mm256_loadu_si256((const __m256i *)(gp + 0));
                __m256i n2 = half ? _mm256_and_si256(_mm256_srli_epi16(w2, 4), mask_lo) : _mm256_and_si256(w2, mask_lo);
                __m256i v2_0 = _mm256_shuffle_epi8(lut0, n2);
                __m256i v2_1 = _mm256_shuffle_epi8(lut1, n2);
                a2_t0_0 = _mm256_add_epi16(a2_t0_0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v2_0)));
                a2_t0_1 = _mm256_add_epi16(a2_t0_1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v2_0, 1)));
                a2_t1_0 = _mm256_add_epi16(a2_t1_0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v2_1)));
                a2_t1_1 = _mm256_add_epi16(a2_t1_1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v2_1, 1)));

                __m256i w1 = _mm256_loadu_si256((const __m256i *)(gp + 32));
                __m256i n1 = half ? _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_lo) : _mm256_and_si256(w1, mask_lo);
                __m256i v1_0 = _mm256_shuffle_epi8(lut0, n1);
                __m256i v1_1 = _mm256_shuffle_epi8(lut1, n1);
                a1_t0_0 = _mm256_add_epi16(a1_t0_0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v1_0)));
                a1_t0_1 = _mm256_add_epi16(a1_t0_1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v1_0, 1)));
                a1_t1_0 = _mm256_add_epi16(a1_t1_0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v1_1)));
                a1_t1_1 = _mm256_add_epi16(a1_t1_1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v1_1, 1)));

                __m256i w0 = _mm256_loadu_si256((const __m256i *)(gp + 64));
                __m256i n0 = half ? _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_lo) : _mm256_and_si256(w0, mask_lo);
                __m256i v0_0 = _mm256_shuffle_epi8(lut0, n0);
                __m256i v0_1 = _mm256_shuffle_epi8(lut1, n0);
                a0_t0_0 = _mm256_add_epi16(a0_t0_0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v0_0)));
                a0_t0_1 = _mm256_add_epi16(a0_t0_1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v0_0, 1)));
                a0_t1_0 = _mm256_add_epi16(a0_t1_0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v0_1)));
                a0_t1_1 = _mm256_add_epi16(a0_t1_1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v0_1, 1)));
            }

            __m256i s0_0 = _mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(a2_t0_0, 2), _mm256_slli_epi16(a1_t0_0, 1)), a0_t0_0);
            __m256i s0_1 = _mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(a2_t0_1, 2), _mm256_slli_epi16(a1_t0_1, 1)), a0_t0_1);
            __m256i s1_0 = _mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(a2_t1_0, 2), _mm256_slli_epi16(a1_t1_0, 1)), a0_t1_0);
            __m256i s1_1 = _mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(a2_t1_1, 2), _mm256_slli_epi16(a1_t1_1, 1)), a0_t1_1);

            __m256 vxs0 = _mm256_set1_ps(lb0->xs);
            __m256 vxs1 = _mm256_set1_ps(lb1->xs);
            #define Q3V2_B2_ACC8(S0_128, S1_128, OFF) do { \
                __m256 ws = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sp + row_off + (OFF)))); \
                __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(S0_128)); \
                __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(S1_128)); \
                _mm256_store_ps(acc0 + row_off + (OFF), _mm256_fmadd_ps(f0, _mm256_mul_ps(ws, vxs0), _mm256_load_ps(acc0 + row_off + (OFF)))); \
                _mm256_store_ps(acc1 + row_off + (OFF), _mm256_fmadd_ps(f1, _mm256_mul_ps(ws, vxs1), _mm256_load_ps(acc1 + row_off + (OFF)))); \
            } while (0)
            Q3V2_B2_ACC8(_mm256_castsi256_si128(s0_0), _mm256_castsi256_si128(s1_0),  0);
            Q3V2_B2_ACC8(_mm256_extracti128_si256(s0_0, 1), _mm256_extracti128_si256(s1_0, 1),  8);
            Q3V2_B2_ACC8(_mm256_castsi256_si128(s0_1), _mm256_castsi256_si128(s1_1), 16);
            Q3V2_B2_ACC8(_mm256_extracti128_si256(s0_1, 1), _mm256_extracti128_si256(s1_1, 1), 24);
            #undef Q3V2_B2_ACC8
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

/* ───────────────────── Format 5: Q4_COMBOLUT (Per-64 4-Plane ComboLUT, 4.25 bpw) ───────────────────── */
#define Q4_V2_BLK_BYTES 2176 /* 16 groups * 128B (4 planes * 32B) + 128B fp16 scales = 4.25 bpw */

static void quant_group64_q4(const float *w, int avail, int search_steps, uint16_t *out_step, int q4_out[64])
{
    float buf[64];
    double ss = 0.0, amax = 0.0;
    for (int i = 0; i < avail; ++i) {
        buf[i] = w[i];
        ss += (double)w[i] * (double)w[i];
        double a = fabs((double)w[i]);
        if (a > amax) amax = a;
    }
    for (int i = avail; i < 64; ++i) buf[i] = 0.0f;
    if (ss == 0.0) { *out_step = 0u; for (int i = 0; i < 64; ++i) q4_out[i] = 7; return; }
    float step0 = (float)(amax / 7.5);
    int steps = (search_steps > 1) ? search_steps : 1;
    uint16_t best_step = 0u;
    double best_err = 1e300;
    int best_q[64];
    for (int si = 0; si < steps; ++si) {
        float mul = (steps == 1) ? 1.0f : (0.76f + 0.30f * (float)si / (float)(steps - 1));
        float st_try = step0 * mul;
        float inv_st = (st_try > 0.0f) ? (1.0f / st_try) : 0.0f;
        int q_cur[64];
        double num = 0.0, den = 0.0;
        for (int i = 0; i < avail; ++i) {
            int q = (int)floorf(buf[i] * inv_st + 8.0f);
            if (q < 0) q = 0; else if (q > 15) q = 15;
            q_cur[i] = q;
            double vq = (double)q - 7.5;
            num += (double)buf[i] * vq;
            den += vq * vq;
        }
        for (int i = avail; i < 64; ++i) q_cur[i] = 7;
        float st_opt = (steps > 1 && den > 0.0) ? (float)(num / den) : st_try;
        if (st_opt <= 0.0f) st_opt = st_try;
        uint16_t st16 = fp32_to_fp16(st_opt);
        float st_val = fp16_to_fp32(st16);
        double err = 0.0;
        for (int i = 0; i < avail; ++i) {
            double diff = (double)buf[i] - (double)st_val * ((double)q_cur[i] - 7.5);
            err += diff * diff;
        }
        if (err < best_err) { best_err = err; best_step = st16; memcpy(best_q, q_cur, sizeof(best_q)); }
    }
    *out_step = best_step;
    memcpy(q4_out, best_q, sizeof(best_q));
}

static void requant_q4_combolut(const float *src_f32, int rows, int cols, int search_steps, uint8_t *dst)
{
    int n_tiles = (rows + 63) / 64;
    int n_blk64 = (cols + 63) / 64;
    size_t tile_bytes = (size_t)n_blk64 * Q4_V2_BLK_BYTES;
    memset(dst, 0, (size_t)n_tiles * tile_bytes);
    for (int tile = 0; tile < n_tiles; ++tile) {
        int r_base = tile * 64;
        int valid = rows - r_base;
        if (valid > 64) valid = 64;
        uint8_t *tp = dst + (size_t)tile * tile_bytes;
        for (int lr = 0; lr < valid; ++lr) {
            int r = r_base + lr, bo = lr & 31, sh = (lr >= 32) ? 4 : 0;
            const float *row_in = src_f32 + (size_t)r * (size_t)cols;
            for (int blk = 0; blk < n_blk64; ++blk) {
                int base = blk * 64, avail = cols - base;
                if (avail > 64) avail = 64;
                uint16_t sc16 = 0;
                int q4[64];
                quant_group64_q4(row_in + base, avail, search_steps, &sc16, q4);
                uint8_t *bp = tp + (size_t)blk * Q4_V2_BLK_BYTES;
                memcpy(bp + 2048u + (size_t)lr * 2u, &sc16, 2);
                for (int g = 0; g < 16; ++g) {
                    uint8_t *gp = bp + (size_t)g * 128u;
                    int c0 = g * 4;
                    for (int p = 0; p < 4; ++p) {
                        int bshift = 3 - p;
                        uint8_t nib = (uint8_t)(((q4[c0+0] >> bshift) & 1) |
                                                (((q4[c0+1] >> bshift) & 1) << 1) |
                                                (((q4[c0+2] >> bshift) & 1) << 2) |
                                                (((q4[c0+3] >> bshift) & 1) << 3));
                        gp[(size_t)p * 32u + (size_t)bo] |= (uint8_t)(nib << sh);
                    }
                }
            }
        }
    }
}

static inline void q4_v2_tile_avx2(const uint8_t *tile_ptr, int n_blk64,
                                   const Q3V2LutBlock *luts, int valid_rows, float *out_rows)
{
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    _Alignas(32) float acc[64];
    for (int i = 0; i < 64; i += 8) _mm256_store_ps(acc + i, _mm256_setzero_ps());

    for (int blk = 0; blk < n_blk64; ++blk) {
        const uint8_t *bp = tile_ptr + (size_t)blk * Q4_V2_BLK_BYTES;
        if (blk + 2 < n_blk64) {
            const uint8_t *pf = bp + 2 * Q4_V2_BLK_BYTES;
            for (size_t off = 0; off < Q4_V2_BLK_BYTES; off += 128) LILA_PREFETCH(pf + off);
        }
        const Q3V2LutBlock *lb = &luts[blk];
        const uint16_t *sp = (const uint16_t *)(bp + 2048u);
        __m256 vxs = _mm256_set1_ps(lb->xs);

        for (int half = 0; half < 2; ++half) {
            int row_off = half * 32;
            if (row_off >= valid_rows) break;
            __m256i a3_0 = _mm256_setzero_si256(), a3_1 = _mm256_setzero_si256();
            __m256i a2_0 = _mm256_setzero_si256(), a2_1 = _mm256_setzero_si256();
            __m256i a1_0 = _mm256_setzero_si256(), a1_1 = _mm256_setzero_si256();
            __m256i a0_0 = _mm256_setzero_si256(), a0_1 = _mm256_setzero_si256();
            for (int g = 0; g < 16; ++g) {
                const uint8_t *gp = bp + (size_t)g * 128u;
                __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lb->lut[g]));
                #define Q4V2_PLANE(OFF, A0, A1) do { \
                    __m256i w = _mm256_loadu_si256((const __m256i *)(gp + (OFF))); \
                    __m256i nb = half ? _mm256_and_si256(_mm256_srli_epi16(w, 4), mask_lo) : _mm256_and_si256(w, mask_lo); \
                    __m256i v = _mm256_shuffle_epi8(lut, nb); \
                    (A0) = _mm256_add_epi16((A0), _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v))); \
                    (A1) = _mm256_add_epi16((A1), _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v, 1))); \
                } while (0)
                Q4V2_PLANE( 0, a3_0, a3_1);
                Q4V2_PLANE(32, a2_0, a2_1);
                Q4V2_PLANE(64, a1_0, a1_1);
                Q4V2_PLANE(96, a0_0, a0_1);
                #undef Q4V2_PLANE
            }
            __m256i s0 = _mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(a3_0, 3), _mm256_slli_epi16(a2_0, 2)),
                                          _mm256_add_epi16(_mm256_slli_epi16(a1_0, 1), a0_0));
            __m256i s1 = _mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(a3_1, 3), _mm256_slli_epi16(a2_1, 2)),
                                          _mm256_add_epi16(_mm256_slli_epi16(a1_1, 1), a0_1));
            #define Q4V2_ACC8(S_128, OFF) do { \
                __m256 ws = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sp + row_off + (OFF)))), vxs); \
                __m256 fv = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(S_128)); \
                _mm256_store_ps(acc + row_off + (OFF), _mm256_fmadd_ps(fv, ws, _mm256_load_ps(acc + row_off + (OFF)))); \
            } while (0)
            Q4V2_ACC8(_mm256_castsi256_si128(s0),  0);
            Q4V2_ACC8(_mm256_extracti128_si256(s0, 1),  8);
            Q4V2_ACC8(_mm256_castsi256_si128(s1), 16);
            Q4V2_ACC8(_mm256_extracti128_si256(s1, 1), 24);
            #undef Q4V2_ACC8
        }
    }
    if (valid_rows == 64) {
        for (int i = 0; i < 64; i += 8) _mm256_storeu_ps(out_rows + i, _mm256_load_ps(acc + i));
    } else {
        memcpy(out_rows, acc, (size_t)valid_rows * sizeof(float));
    }
}

/* ───────── Format 6 & 7: Port-Balanced Unsigned-Biased ComboLUT V3 (Eliminates Port-5 vpmovsxbw Wall) ───────── */
/*
 * On Broadwell, vpshufb, vpmovsxbw, and vextracti128 ALL execute exclusively on Port 5 (1/cycle).
 * V2 spent 4 Port-5 uops per 32 rows per plane (vpshufb + vextracti128 + 2x vpmovsxbw), creating a
 * severe Port-5 bottleneck. V3 stores uint8_t LUT entries biased by +128 (in [1, 255]) so widening
 * 32x uint8 -> two 16x uint16 registers uses:
 *   ev = v & 0x00FF   (Port 0/1/5)
 *   od = v >> 8       (Port 0 ONLY)
 * cutting Port-5 uops per 32 rows per plane from 4 -> 1 (just vpshufb!), while balancing work
 * evenly across Ports 0, 1, and 5 with zero register spills (6 accumulators per half).
 */
typedef struct {
    _Alignas(16) uint8_t lut[16][16]; /* unsigned uint8 = signed_i8 + 128 in [1, 255] */
    float xs;
} Q3V3LutBlock;

static inline void q3_v3_build_lut(Q3V3LutBlock *luts, const float *x, int cols)
{
    const __m256 s0_lo = _mm256_setr_ps(-0.5f,  0.5f, -0.5f,  0.5f, -0.5f,  0.5f, -0.5f,  0.5f);
    const __m256 s1_lo = _mm256_setr_ps(-0.5f, -0.5f,  0.5f,  0.5f, -0.5f, -0.5f,  0.5f,  0.5f);
    const __m256 s2_lo = _mm256_setr_ps(-0.5f, -0.5f, -0.5f, -0.5f,  0.5f,  0.5f,  0.5f,  0.5f);
    const __m256 s3_lo = _mm256_set1_ps(-0.5f);
    const __m256 s3_hi = _mm256_set1_ps( 0.5f);
    const __m128i min_i8 = _mm_set1_epi8(-127);
    const __m128i bias_xor = _mm_set1_epi8((char)0x80);
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));

    int n_blk64 = (cols + Q3_V2_BLK_COLS - 1) / Q3_V2_BLK_COLS;
    for (int blk = 0; blk < n_blk64; ++blk) {
        float xb[64];
        int base = blk * 64;
        int avail = cols - base;
        if (avail >= 64) memcpy(xb, x + base, 64 * sizeof(float));
        else {
            memcpy(xb, x + base, (size_t)avail * sizeof(float));
            memset(xb + avail, 0, (size_t)(64 - avail) * sizeof(float));
        }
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
        lb->xs = m / 127.0f;
        float inv = 1.0f / lb->xs;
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
            __m128i u8 = _mm_xor_si128(p8, bias_xor); /* signed [-127, 127] -> unsigned [1, 255] */
            _mm_storeu_si128((__m128i *)lb->lut[g], u8);
        }
    }
}

static inline __attribute__((always_inline)) void q3_v3_accum_half(const uint8_t *bp, const Q3V3LutBlock *lb,
                                    const uint16_t *sp, float *acc, int row_off, int is_hi)
{
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i mask_00ff = _mm256_set1_epi16(0x00FF);
    const __m256i vbias = _mm256_set1_epi16(14336); /* 7 * 16 * 128 */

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
    __m256i lo_blk = _mm256_unpacklo_epi16(s_ev, s_od); /* [r0..r7  | r16..r23] */
    __m256i hi_blk = _mm256_unpackhi_epi16(s_ev, s_od); /* [r8..r15 | r24..r31] */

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
        const uint8_t *bp = tile_ptr + (size_t)blk * Q3_V2_BLK_BYTES;
        if (blk + 2 < n_blk64) {
            const uint8_t *pf = bp + 2 * Q3_V2_BLK_BYTES;
            for (size_t off = 0; off < Q3_V2_BLK_BYTES; off += 128) LILA_PREFETCH(pf + off);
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
        const uint8_t *bp = tile_ptr + (size_t)blk * Q3_V2_BLK_BYTES;
        if (blk + 2 < n_blk64) {
            const uint8_t *pf = bp + 2 * Q3_V2_BLK_BYTES;
            for (size_t off = 0; off < Q3_V2_BLK_BYTES; off += 128) LILA_PREFETCH(pf + off);
        }
        const uint16_t *sp = (const uint16_t *)(bp + 1536u);
        /* Process both tokens while bp (1.66 KiB) is hot in L1d, zero spills */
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

static inline __attribute__((always_inline)) void q4_v3_accum_half(const uint8_t *bp, const Q3V3LutBlock *lb,
                                    const uint16_t *sp, float *acc, int row_off, int is_hi)
{
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i mask_00ff = _mm256_set1_epi16(0x00FF);
    const __m256i vbias = _mm256_set1_epi16(30720); /* 15 * 16 * 128; mod-65536 exact for [-30480, +30480] */

    __m256i a3_ev = _mm256_setzero_si256(), a3_od = _mm256_setzero_si256();
    __m256i a2_ev = _mm256_setzero_si256(), a2_od = _mm256_setzero_si256();
    __m256i a1_ev = _mm256_setzero_si256(), a1_od = _mm256_setzero_si256();
    __m256i a0_ev = _mm256_setzero_si256(), a0_od = _mm256_setzero_si256();

    if (!is_hi) {
        for (int g = 0; g < 16; ++g) {
            const uint8_t *gp = bp + (size_t)g * 128u;
            __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lb->lut[g]));
            #define Q4V3_P_LO(OFF, AEV, AOD) do { \
                __m256i v = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(gp + (OFF))), mask_lo)); \
                (AEV) = _mm256_add_epi16((AEV), _mm256_and_si256(v, mask_00ff)); \
                (AOD) = _mm256_add_epi16((AOD), _mm256_srli_epi16(v, 8)); \
            } while (0)
            Q4V3_P_LO( 0, a3_ev, a3_od);
            Q4V3_P_LO(32, a2_ev, a2_od);
            Q4V3_P_LO(64, a1_ev, a1_od);
            Q4V3_P_LO(96, a0_ev, a0_od);
            #undef Q4V3_P_LO
        }
    } else {
        for (int g = 0; g < 16; ++g) {
            const uint8_t *gp = bp + (size_t)g * 128u;
            __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lb->lut[g]));
            #define Q4V3_P_HI(OFF, AEV, AOD) do { \
                __m256i v = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256((const __m256i *)(gp + (OFF))), 4), mask_lo)); \
                (AEV) = _mm256_add_epi16((AEV), _mm256_and_si256(v, mask_00ff)); \
                (AOD) = _mm256_add_epi16((AOD), _mm256_srli_epi16(v, 8)); \
            } while (0)
            Q4V3_P_HI( 0, a3_ev, a3_od);
            Q4V3_P_HI(32, a2_ev, a2_od);
            Q4V3_P_HI(64, a1_ev, a1_od);
            Q4V3_P_HI(96, a0_ev, a0_od);
            #undef Q4V3_P_HI
        }
    }

    __m256i s_ev = _mm256_sub_epi16(
        _mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(a3_ev, 3), _mm256_slli_epi16(a2_ev, 2)),
                         _mm256_add_epi16(_mm256_slli_epi16(a1_ev, 1), a0_ev)),
        vbias);
    __m256i s_od = _mm256_sub_epi16(
        _mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(a3_od, 3), _mm256_slli_epi16(a2_od, 2)),
                         _mm256_add_epi16(_mm256_slli_epi16(a1_od, 1), a0_od)),
        vbias);
    __m256i lo_blk = _mm256_unpacklo_epi16(s_ev, s_od);
    __m256i hi_blk = _mm256_unpackhi_epi16(s_ev, s_od);

    __m256 vxs = _mm256_set1_ps(lb->xs);
    #define Q4V3_ACC8(S_128, OFF) do { \
        __m256 ws = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sp + row_off + (OFF)))), vxs); \
        __m256 fv = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(S_128)); \
        _mm256_store_ps(acc + row_off + (OFF), _mm256_fmadd_ps(fv, ws, _mm256_load_ps(acc + row_off + (OFF)))); \
    } while (0)
    Q4V3_ACC8(_mm256_castsi256_si128(lo_blk),     0);
    Q4V3_ACC8(_mm256_castsi256_si128(hi_blk),     8);
    Q4V3_ACC8(_mm256_extracti128_si256(lo_blk, 1), 16);
    Q4V3_ACC8(_mm256_extracti128_si256(hi_blk, 1), 24);
    #undef Q4V3_ACC8
}

static inline void q4_v3_tile_b1_avx2(const uint8_t *tile_ptr, int n_blk64,
                                      const Q3V3LutBlock *luts, int valid_rows, float *out_rows)
{
    _Alignas(32) float acc[64];
    for (int i = 0; i < 64; i += 8) _mm256_store_ps(acc + i, _mm256_setzero_ps());
    for (int blk = 0; blk < n_blk64; ++blk) {
        const uint8_t *bp = tile_ptr + (size_t)blk * Q4_V2_BLK_BYTES;
        if (blk + 2 < n_blk64) {
            const uint8_t *pf = bp + 2 * Q4_V2_BLK_BYTES;
            for (size_t off = 0; off < Q4_V2_BLK_BYTES; off += 128) LILA_PREFETCH(pf + off);
        }
        const uint16_t *sp = (const uint16_t *)(bp + 2048u);
        q4_v3_accum_half(bp, &luts[blk], sp, acc, 0, 0);
        if (valid_rows > 32) q4_v3_accum_half(bp, &luts[blk], sp, acc, 32, 1);
    }
    if (valid_rows == 64) {
        for (int i = 0; i < 64; i += 8) _mm256_storeu_ps(out_rows + i, _mm256_load_ps(acc + i));
    } else {
        memcpy(out_rows, acc, (size_t)valid_rows * sizeof(float));
    }
}

static inline void q4_v3_tile_b2_avx2(const uint8_t *tile_ptr, int n_blk64,
                                      const Q3V3LutBlock *luts0, const Q3V3LutBlock *luts1,
                                      int valid_rows, float *out0, float *out1)
{
    _Alignas(32) float acc0[64], acc1[64];
    for (int i = 0; i < 64; i += 8) {
        _mm256_store_ps(acc0 + i, _mm256_setzero_ps());
        _mm256_store_ps(acc1 + i, _mm256_setzero_ps());
    }
    for (int blk = 0; blk < n_blk64; ++blk) {
        const uint8_t *bp = tile_ptr + (size_t)blk * Q4_V2_BLK_BYTES;
        if (blk + 2 < n_blk64) {
            const uint8_t *pf = bp + 2 * Q4_V2_BLK_BYTES;
            for (size_t off = 0; off < Q4_V2_BLK_BYTES; off += 128) LILA_PREFETCH(pf + off);
        }
        const uint16_t *sp = (const uint16_t *)(bp + 2048u);
        q4_v3_accum_half(bp, &luts0[blk], sp, acc0, 0, 0);
        q4_v3_accum_half(bp, &luts1[blk], sp, acc1, 0, 0);
        if (valid_rows > 32) {
            q4_v3_accum_half(bp, &luts0[blk], sp, acc0, 32, 1);
            q4_v3_accum_half(bp, &luts1[blk], sp, acc1, 32, 1);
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

/* ───────────────────── Parallel Benchmark Workers (48 Matrices x 3584 x 1024) ───────────────────── */

typedef struct {
    const uint8_t *w[48];
    const void *act0;
    const void *act1;
    float *out0[48];
    float *out1[48];
    int rows;
    int cols;
    int n_mats;
    int batch;
    _Alignas(64) atomic_int next_task;
} BenchCtx;

/* Task index = mat_idx * n_chunks + chunk_idx */
static void worker_q6k(int tid, int nt, void *vctx)
{
    (void)tid; (void)nt;
    BenchCtx *ctx = (BenchCtx *)vctx;
    int bpr = ctx->cols / 256;
    size_t rb = (size_t)bpr * Q6_K_BLOCK_SIZE;
    int chunk = 64;
    int n_chunks = (ctx->rows + chunk - 1) / chunk;
    int total_tasks = ctx->n_mats * n_chunks;
    const LilaQ8KBlock *qx0 = (const LilaQ8KBlock *)ctx->act0;
    const LilaQ8KBlock *qx1 = (const LilaQ8KBlock *)ctx->act1;

    for (;;) {
        int t = atomic_fetch_add_explicit(&ctx->next_task, 1, memory_order_relaxed);
        if (t >= total_tasks) break;
        int m = t / n_chunks;
        int c = t % n_chunks;
        int r0 = c * chunk, r1 = r0 + chunk;
        if (r1 > ctx->rows) r1 = ctx->rows;
        int l = m / 2;
        const LilaQ8KBlock *q0 = qx0 + (size_t)l * bpr;
        const LilaQ8KBlock *q1 = qx1 + (size_t)l * bpr;
        const uint8_t *wm = ctx->w[m];

        for (int b = 0; b < ctx->batch; ++b) {
            const LilaQ8KBlock *qb = (b == 0) ? q0 : q1;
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
            for (; i < r1; ++i)
                ob[i] = q6k_dot_q8k_simd(wm + (size_t)i * rb, qb, bpr);
        }
    }
}

static void worker_q4_repack_pf(int tid, int nt, void *vctx)
{
    (void)tid; (void)nt;
    BenchCtx *ctx = (BenchCtx *)vctx;
    int n_blk = ctx->cols / 64;
    size_t rb = (size_t)n_blk * Q4_REPACK_BLOCK_SIZE;
    int chunk = 64;
    int n_chunks = (ctx->rows + chunk - 1) / chunk;
    int total_tasks = ctx->n_mats * n_chunks;

    if (ctx->batch == 1) {
        const LilaQ8_64Block *qx0 = (const LilaQ8_64Block *)ctx->act0;
        for (;;) {
            int t = atomic_fetch_add_explicit(&ctx->next_task, 1, memory_order_relaxed);
            if (t >= total_tasks) break;
            int m = t / n_chunks;
            int c = t % n_chunks;
            int r0 = c * chunk, r1 = r0 + chunk;
            if (r1 > ctx->rows) r1 = ctx->rows;
            int l = m / 2;
            const LilaQ8_64Block *qb = qx0 + (size_t)l * n_blk;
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
            for (; i < r1; ++i)
                ob[i] = q4_repack_dot_q8_64_simd(wm + (size_t)i * rb, qb, n_blk);
        }
    } else {
        /* Fused B=2: act0 holds interleaved LilaQ8_64Block[n_blk * 2] per layer */
        const LilaQ8_64Block *qx_all = (const LilaQ8_64Block *)ctx->act0;
        for (;;) {
            int t = atomic_fetch_add_explicit(&ctx->next_task, 1, memory_order_relaxed);
            if (t >= total_tasks) break;
            int m = t / n_chunks;
            int c = t % n_chunks;
            int r0 = c * chunk, r1 = r0 + chunk;
            if (r1 > ctx->rows) r1 = ctx->rows;
            int l = m / 2;
            const LilaQ8_64Block *ql = qx_all + (size_t)l * n_blk * 2;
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

static void worker_q3_splitlut(int tid, int nt, void *vctx)
{
    (void)tid; (void)nt;
    BenchCtx *ctx = (BenchCtx *)vctx;
    int n_blk128 = ctx->cols / Q3_SPLITLUT_BLK_COLS;
    size_t tile_bytes = (size_t)n_blk128 * Q3_SPLITLUT_BLK_BYTES;
    int n_tiles = (ctx->rows + Q3_SPLITLUT_TILE_ROWS - 1) / Q3_SPLITLUT_TILE_ROWS;
    int total_tasks = ctx->n_mats * n_tiles;
    const LilaQ3LutBlock *luts0 = (const LilaQ3LutBlock *)ctx->act0;
    const LilaQ3LutBlock *luts1 = (const LilaQ3LutBlock *)ctx->act1;

    for (;;) {
        int t = atomic_fetch_add_explicit(&ctx->next_task, 1, memory_order_relaxed);
        if (t >= total_tasks) break;
        int m = t / n_tiles;
        int tile = t % n_tiles;
        int r_base = tile * Q3_SPLITLUT_TILE_ROWS;
        int valid = ctx->rows - r_base;
        if (valid > Q3_SPLITLUT_TILE_ROWS) valid = Q3_SPLITLUT_TILE_ROWS;
        int l = m / 2;
        const uint8_t *tp = ctx->w[m] + (size_t)tile * tile_bytes;
        if (tile + 1 < n_tiles) LILA_PREFETCH(tp + tile_bytes);
        q3_splitlut_tile_simd(tp, n_blk128, luts0 + (size_t)l * n_blk128, valid, ctx->out0[m] + r_base);
        if (ctx->batch == 2) {
            q3_splitlut_tile_simd(tp, n_blk128, luts1 + (size_t)l * n_blk128, valid, ctx->out1[m] + r_base);
        }
    }
}

static void worker_q3_v2(int tid, int nt, void *vctx)
{
    (void)tid; (void)nt;
    BenchCtx *ctx = (BenchCtx *)vctx;
    int n_blk64 = ctx->cols / Q3_V2_BLK_COLS;
    size_t tile_bytes = (size_t)n_blk64 * Q3_V2_BLK_BYTES;
    int n_tiles = (ctx->rows + Q3_V2_TILE_ROWS - 1) / Q3_V2_TILE_ROWS;
    int total_tasks = ctx->n_mats * n_tiles;
    const Q3V2LutBlock *luts0 = (const Q3V2LutBlock *)ctx->act0;
    const Q3V2LutBlock *luts1 = (const Q3V2LutBlock *)ctx->act1;

    for (;;) {
        int t = atomic_fetch_add_explicit(&ctx->next_task, 1, memory_order_relaxed);
        if (t >= total_tasks) break;
        int m = t / n_tiles;
        int tile = t % n_tiles;
        int r_base = tile * Q3_V2_TILE_ROWS;
        int valid = ctx->rows - r_base;
        if (valid > Q3_V2_TILE_ROWS) valid = Q3_V2_TILE_ROWS;
        int l = m / 2;
        const uint8_t *tp = ctx->w[m] + (size_t)tile * tile_bytes;
        if (ctx->batch == 1) {
            q3_v2_tile_b1_avx2(tp, n_blk64, luts0 + (size_t)l * n_blk64, valid, ctx->out0[m] + r_base);
        } else {
            q3_v2_tile_b2_avx2(tp, n_blk64, luts0 + (size_t)l * n_blk64, luts1 + (size_t)l * n_blk64,
                               valid, ctx->out0[m] + r_base, ctx->out1[m] + r_base);
        }
    }
}

static void worker_q4_combolut(int tid, int nt, void *vctx)
{
    (void)tid; (void)nt;
    BenchCtx *ctx = (BenchCtx *)vctx;
    int n_blk64 = ctx->cols / 64;
    size_t tile_bytes = (size_t)n_blk64 * Q4_V2_BLK_BYTES;
    int n_tiles = (ctx->rows + 63) / 64;
    int total_tasks = ctx->n_mats * n_tiles;
    const Q3V2LutBlock *luts0 = (const Q3V2LutBlock *)ctx->act0;
    const Q3V2LutBlock *luts1 = (const Q3V2LutBlock *)ctx->act1;

    for (;;) {
        int t = atomic_fetch_add_explicit(&ctx->next_task, 1, memory_order_relaxed);
        if (t >= total_tasks) break;
        int m = t / n_tiles;
        int tile = t % n_tiles;
        int r_base = tile * 64;
        int valid = ctx->rows - r_base;
        if (valid > 64) valid = 64;
        int l = m / 2;
        const uint8_t *tp = ctx->w[m] + (size_t)tile * tile_bytes;
        q4_v2_tile_avx2(tp, n_blk64, luts0 + (size_t)l * n_blk64, valid, ctx->out0[m] + r_base);
        if (ctx->batch == 2) {
            q4_v2_tile_avx2(tp, n_blk64, luts1 + (size_t)l * n_blk64, valid, ctx->out1[m] + r_base);
        }
    }
}

static void worker_q3_v3(int tid, int nt, void *vctx)
{
    (void)tid; (void)nt;
    BenchCtx *ctx = (BenchCtx *)vctx;
    int n_blk64 = ctx->cols / Q3_V2_BLK_COLS;
    size_t tile_bytes = (size_t)n_blk64 * Q3_V2_BLK_BYTES;
    int n_tiles = (ctx->rows + Q3_V2_TILE_ROWS - 1) / Q3_V2_TILE_ROWS;
    int total_tasks = ctx->n_mats * n_tiles;
    const Q3V3LutBlock *luts0 = (const Q3V3LutBlock *)ctx->act0;
    const Q3V3LutBlock *luts1 = (const Q3V3LutBlock *)ctx->act1;

    for (;;) {
        int t = atomic_fetch_add_explicit(&ctx->next_task, 1, memory_order_relaxed);
        if (t >= total_tasks) break;
        int m = t / n_tiles;
        int tile = t % n_tiles;
        int r_base = tile * Q3_V2_TILE_ROWS;
        int valid = ctx->rows - r_base;
        if (valid > Q3_V2_TILE_ROWS) valid = Q3_V2_TILE_ROWS;
        int l = m / 2;
        const uint8_t *tp = ctx->w[m] + (size_t)tile * tile_bytes;
        if (ctx->batch == 1) {
            q3_v3_tile_b1_avx2(tp, n_blk64, luts0 + (size_t)l * n_blk64, valid, ctx->out0[m] + r_base);
        } else {
            q3_v3_tile_b2_avx2(tp, n_blk64, luts0 + (size_t)l * n_blk64, luts1 + (size_t)l * n_blk64,
                               valid, ctx->out0[m] + r_base, ctx->out1[m] + r_base);
        }
    }
}

static void worker_q4_v3(int tid, int nt, void *vctx)
{
    (void)tid; (void)nt;
    BenchCtx *ctx = (BenchCtx *)vctx;
    int n_blk64 = ctx->cols / 64;
    size_t tile_bytes = (size_t)n_blk64 * Q4_V2_BLK_BYTES;
    int n_tiles = (ctx->rows + 63) / 64;
    int total_tasks = ctx->n_mats * n_tiles;
    const Q3V3LutBlock *luts0 = (const Q3V3LutBlock *)ctx->act0;
    const Q3V3LutBlock *luts1 = (const Q3V3LutBlock *)ctx->act1;

    for (;;) {
        int t = atomic_fetch_add_explicit(&ctx->next_task, 1, memory_order_relaxed);
        if (t >= total_tasks) break;
        int m = t / n_tiles;
        int tile = t % n_tiles;
        int r_base = tile * 64;
        int valid = ctx->rows - r_base;
        if (valid > 64) valid = 64;
        int l = m / 2;
        const uint8_t *tp = ctx->w[m] + (size_t)tile * tile_bytes;
        if (ctx->batch == 1) {
            q4_v3_tile_b1_avx2(tp, n_blk64, luts0 + (size_t)l * n_blk64, valid, ctx->out0[m] + r_base);
        } else {
            q4_v3_tile_b2_avx2(tp, n_blk64, luts0 + (size_t)l * n_blk64, luts1 + (size_t)l * n_blk64,
                               valid, ctx->out0[m] + r_base, ctx->out1[m] + r_base);
        }
    }
}

static double cosine_sim(const float *a, const float *b, size_t n)
{
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : 0.0;
}

int main(int argc, char **argv)
{
    const char *model_path = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi";
    int n_threads = 2;
    int n_runs = 9;
    if (argc >= 2 && atoi(argv[1]) > 0) n_threads = atoi(argv[1]);
    if (argc >= 3 && atoi(argv[2]) >= 7) n_runs = atoi(argv[2]);

    char cpu_buf[128] = {0};
    asi_cpu_feature_string(cpu_buf, sizeof(cpu_buf));
    printf("Exp C4 ComboLUT | CPU: %s | threads=%d | runs=%d\n", cpu_buf, n_threads, n_runs);

    AsiV2Cartridge cart;
    char err[256] = {0};
    if (asi_v2_open(model_path, &cart, err, sizeof(err)) != 0) {
        fprintf(stderr, "asi_v2_open failed: %s\n", err);
        return 1;
    }

    const int n_layers = 24;
    const int n_mats = 48;
    const int rows = 3584, cols = 1024;
    const size_t n_weights_per_mat = (size_t)rows * cols;

    /* 1. Capture real activations for 2 tokens across all 24 layers */
    float *act_f32[2][24];
    for (int b = 0; b < 2; ++b)
        for (int l = 0; l < n_layers; ++l)
            act_f32[b][l] = (float *)asi_aligned_alloc(64, (size_t)cols * sizeof(float));
    capture_real_ffn_activations(&cart, act_f32);
    printf("Captured real post_attention_norm activations (2 tokens x 24 layers x 1024).\n");

    /* 2. Extract Q6_K weights -> FP32 reference -> requantize into Q4_REPACK, Q3_SPLITLUT, Q3_COMBOLUT_V2, Q4_COMBOLUT */
    const uint8_t *w_q6[48];
    uint8_t *w_q4[48], *w_q3s[48], *w_q3v2[48], *w_q4v2[48];
    float *y_ref[2][48];
    float *y_out[2][48];

    size_t sz_q6_mat   = lila_quant_matrix_bytes(14u, cols, rows, 0, 0);
    size_t sz_q4_mat   = lila_quant_matrix_bytes(100u, cols, rows, 0, 0);
    size_t sz_q3s_mat  = lila_quant_matrix_bytes(101u, cols, rows, 0, 0);
    size_t sz_q3v2_mat = (size_t)((rows + Q3_V2_TILE_ROWS - 1) / Q3_V2_TILE_ROWS) *
                         (size_t)((cols + Q3_V2_BLK_COLS - 1) / Q3_V2_BLK_COLS) * Q3_V2_BLK_BYTES;
    size_t sz_q4v2_mat = (size_t)((rows + 63) / 64) * (size_t)((cols + 63) / 64) * Q4_V2_BLK_BYTES;

    float *tmp_f32 = (float *)asi_aligned_alloc(64, n_weights_per_mat * sizeof(float));
    char nm[64];
    for (int l = 0; l < n_layers; ++l) {
        for (int kind = 0; kind < 2; ++kind) {
            int m = l * 2 + kind;
            snprintf(nm, sizeof(nm), "blk.%d.%s.weight", l, kind == 0 ? "ffn_gate" : "ffn_up");
            const AsiV2TensorEntry *te = must_t(&cart, nm);
            w_q6[m] = tensor_data(&cart, te);
            lila_asi_dequant_f32(w_q6[m], 14u, 0u, cols, rows, tmp_f32);

            w_q4[m]   = (uint8_t *)asi_aligned_alloc(64, sz_q4_mat);
            w_q3s[m]  = (uint8_t *)asi_aligned_alloc(64, sz_q3s_mat);
            w_q3v2[m] = (uint8_t *)asi_aligned_alloc(64, sz_q3v2_mat);
            w_q4v2[m] = (uint8_t *)asi_aligned_alloc(64, sz_q4v2_mat);
            lila_asi_requant_q4_repack(tmp_f32, rows, cols, 0, 8, w_q4[m]);
            lila_asi_requant_q3_splitlut(tmp_f32, rows, cols, 8, w_q3s[m]);
            requant_q3_combolut_v2(tmp_f32, rows, cols, 8, w_q3v2[m]);
            requant_q4_combolut(tmp_f32, rows, cols, 8, w_q4v2[m]);

            for (int b = 0; b < 2; ++b) {
                y_ref[b][m] = (float *)asi_aligned_alloc(64, (size_t)rows * sizeof(float));
                y_out[b][m] = (float *)asi_aligned_alloc(64, (size_t)rows * sizeof(float));
                const float *ax = act_f32[b][l];
                for (int r = 0; r < rows; ++r) {
                    const float *wr = tmp_f32 + (size_t)r * cols;
                    double acc = 0.0;
                    for (int c = 0; c < cols; ++c) acc += (double)wr[c] * (double)ax[c];
                    y_ref[b][m][r] = (float)acc;
                }
            }
        }
    }
    asi_aligned_free(tmp_f32);

    double mb_q6   = (double)(n_mats * sz_q6_mat) * 1e-6;
    double mb_q4   = (double)(n_mats * sz_q4_mat) * 1e-6;
    double mb_q3s  = (double)(n_mats * sz_q3s_mat) * 1e-6;
    double mb_q3v2 = (double)(n_mats * sz_q3v2_mat) * 1e-6;
    double mb_q4v2 = (double)(n_mats * sz_q4v2_mat) * 1e-6;

    /* 3. Pre-prepare quantized activations / LUTs (and time their per-token prep!) */
    LilaQ8KBlock   *qx_b1[2];
    LilaQ8_64Block *q864_b1[2], *q864_b2;
    LilaQ3LutBlock *q3s_luts[2];
    Q3V2LutBlock   *q3v2_luts[2];
    Q3V3LutBlock   *q3v3_luts[2];

    for (int b = 0; b < 2; ++b) {
        qx_b1[b]    = (LilaQ8KBlock *)asi_aligned_alloc(64, (size_t)n_layers * 4 * sizeof(LilaQ8KBlock));
        q864_b1[b]  = lila_q8_64_alloc((size_t)n_layers * 16);
        q3s_luts[b] = (LilaQ3LutBlock *)asi_aligned_alloc(64, (size_t)n_layers * 8 * sizeof(LilaQ3LutBlock));
        q3v2_luts[b]= (Q3V2LutBlock *)asi_aligned_alloc(64, (size_t)n_layers * 16 * sizeof(Q3V2LutBlock));
        q3v3_luts[b]= (Q3V3LutBlock *)asi_aligned_alloc(64, (size_t)n_layers * 16 * sizeof(Q3V3LutBlock));
    }
    q864_b2 = lila_q8_64_alloc((size_t)n_layers * 16 * 2);

    double prep_q6 = 0, prep_q4 = 0, prep_q3s = 0, prep_q3v2 = 0, prep_q3v3 = 0;
    for (int it = 0; it < 20; ++it) {
        double t0 = now_ns_d();
        for (int l = 0; l < n_layers; ++l) quantize_vec_q8k(qx_b1[0] + l * 4, act_f32[0][l], cols);
        double t1 = now_ns_d();
        for (int l = 0; l < n_layers; ++l) quantize_vec_q8_64(q864_b1[0] + l * 16, act_f32[0][l], cols);
        double t2 = now_ns_d();
        for (int l = 0; l < n_layers; ++l) q3_splitlut_build_lut(q3s_luts[0] + l * 8, act_f32[0][l], cols);
        double t3 = now_ns_d();
        for (int l = 0; l < n_layers; ++l) q3_v2_build_lut(q3v2_luts[0] + l * 16, act_f32[0][l], cols);
        double t4 = now_ns_d();
        for (int l = 0; l < n_layers; ++l) q3_v3_build_lut(q3v3_luts[0] + l * 16, act_f32[0][l], cols);
        double t5 = now_ns_d();
        if (it >= 5) {
            prep_q6   += (t1 - t0) * 1e-6;
            prep_q4   += (t2 - t1) * 1e-6;
            prep_q3s  += (t3 - t2) * 1e-6;
            prep_q3v2 += (t4 - t3) * 1e-6;
            prep_q3v3 += (t5 - t4) * 1e-6;
        }
    }
    prep_q6 /= 15.0; prep_q4 /= 15.0; prep_q3s /= 15.0; prep_q3v2 /= 15.0; prep_q3v3 /= 15.0;

    for (int l = 0; l < n_layers; ++l) {
        quantize_vec_q8k(qx_b1[1] + l * 4, act_f32[1][l], cols);
        quantize_vec_q8_64(q864_b1[1] + l * 16, act_f32[1][l], cols);
        quantize_vec_q8_64_strided(q864_b2 + l * 32 + 0, 2, act_f32[0][l], cols);
        quantize_vec_q8_64_strided(q864_b2 + l * 32 + 1, 2, act_f32[1][l], cols);
        q3_splitlut_build_lut(q3s_luts[1] + l * 8, act_f32[1][l], cols);
        q3_v2_build_lut(q3v2_luts[1] + l * 16, act_f32[1][l], cols);
        q3_v3_build_lut(q3v3_luts[1] + l * 16, act_f32[1][l], cols);
    }

    printf("\nActivation prep (24 x 1024, mean ms): Q8_K=%.3f | Q8_64=%.3f | Q3_SPLITLUT_LUT=%.3f | Q3_V2_LUT=%.3f | Q3_V3_LUT=%.3f\n",
           prep_q6, prep_q4, prep_q3s, prep_q3v2, prep_q3v3);

    AsiThreadPool *pool = asi_pool_create(n_threads);
    asi_pool_begin(pool);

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
    } fmts[7] = {
        {"Q6_K (dot2)",           6.5625, mb_q6,   prep_q6,   worker_q6k,          w_q6,   qx_b1[0],    qx_b1[0],     qx_b1[1]},
        {"Q4_REPACK (full-pf)",   4.2500, mb_q4,   prep_q4,   worker_q4_repack_pf, (const uint8_t **)w_q4,   q864_b1[0],  q864_b2,      NULL},
        {"Q3_SPLITLUT (q4k.h)",   3.1250, mb_q3s,  prep_q3s,  worker_q3_splitlut,  (const uint8_t **)w_q3s,  q3s_luts[0], q3s_luts[0],  q3s_luts[1]},
        {"Q3_COMBOLUT_V2 (P5)",   3.2500, mb_q3v2, prep_q3v2, worker_q3_v2,        (const uint8_t **)w_q3v2, q3v2_luts[0],q3v2_luts[0], q3v2_luts[1]},
        {"Q3_COMBOLUT_V3 (p-bal)",3.2500, mb_q3v2, prep_q3v3, worker_q3_v3,        (const uint8_t **)w_q3v2, q3v3_luts[0],q3v3_luts[0], q3v3_luts[1]},
        {"Q4_COMBOLUT_V2 (P5)",   4.2500, mb_q4v2, prep_q3v2, worker_q4_combolut,  (const uint8_t **)w_q4v2, q3v2_luts[0],q3v2_luts[0], q3v2_luts[1]},
        {"Q4_COMBOLUT_V3 (p-bal)",4.2500, mb_q4v2, prep_q3v3, worker_q4_v3,        (const uint8_t **)w_q4v2, q3v3_luts[0],q3v3_luts[0], q3v3_luts[1]},
    };

    printf("\n=== 48x REAL FFN (3584x1024, 176.16M weights) HEAD-TO-HEAD (INTERLEAVED ROUNDS) ===\n");
    printf("%-22s | %6s | %7s | %5s | %18s | %8s | %10s | %9s\n",
           "Format", "bpw", "MB/wt", "Batch", "ms/tok med(min/max)", "tot(+prp)", "GB/s(med)", "CosSim");
    printf("---------------------------------------------------------------------------------------------------------\n");

    double *times_all = (double *)malloc((size_t)(7 * 2 * n_runs) * sizeof(double));
    double cos_all[7][2];

    /* Warmup + accuracy verification for every (format, batch) */
    for (int fi = 0; fi < 7; ++fi) {
        for (int bi = 0; bi < 2; ++bi) {
            int B = (bi == 0) ? 1 : 2;
            BenchCtx ctx;
            for (int m = 0; m < n_mats; ++m) {
                ctx.w[m] = fmts[fi].w[m];
                ctx.out0[m] = y_out[0][m];
                ctx.out1[m] = y_out[1][m];
            }
            ctx.act0 = (B == 1) ? fmts[fi].act0_b1 : fmts[fi].act0_b2;
            ctx.act1 = (B == 1) ? NULL : fmts[fi].act1_b2;
            ctx.rows = rows; ctx.cols = cols; ctx.n_mats = n_mats; ctx.batch = B;

            for (int w = 0; w < 2; ++w) {
                atomic_init(&ctx.next_task, 0);
                asi_pool_run(pool, fmts[fi].fn, &ctx);
            }
            double cos_sum = 0.0;
            for (int m = 0; m < n_mats; ++m) {
                cos_sum += cosine_sim(y_out[0][m], y_ref[0][m], (size_t)rows);
                if (B == 2) cos_sum += cosine_sim(y_out[1][m], y_ref[1][m], (size_t)rows);
            }
            cos_all[fi][bi] = cos_sum / (double)(n_mats * B);
        }
    }

    /* Interleaved round-robin timed runs so all formats share identical thermal & host-load state */
    for (int r = 0; r < n_runs; ++r) {
        for (int fi = 0; fi < 7; ++fi) {
            for (int bi = 0; bi < 2; ++bi) {
                int B = (bi == 0) ? 1 : 2;
                BenchCtx ctx;
                for (int m = 0; m < n_mats; ++m) {
                    ctx.w[m] = fmts[fi].w[m];
                    ctx.out0[m] = y_out[0][m];
                    ctx.out1[m] = y_out[1][m];
                }
                ctx.act0 = (B == 1) ? fmts[fi].act0_b1 : fmts[fi].act0_b2;
                ctx.act1 = (B == 1) ? NULL : fmts[fi].act1_b2;
                ctx.rows = rows; ctx.cols = cols; ctx.n_mats = n_mats; ctx.batch = B;

                atomic_init(&ctx.next_task, 0);
                double t0 = now_ns_d();
                asi_pool_run(pool, fmts[fi].fn, &ctx);
                double t1 = now_ns_d();
                times_all[(fi * 2 + bi) * n_runs + r] = ((t1 - t0) * 1e-6) / (double)B;
            }
        }
    }

    for (int fi = 0; fi < 7; ++fi) {
        for (int bi = 0; bi < 2; ++bi) {
            int B = (bi == 0) ? 1 : 2;
            double *tr = times_all + (fi * 2 + bi) * n_runs;
            qsort(tr, (size_t)n_runs, sizeof(double), cmp_double);
            double med = tr[n_runs / 2], tmin = tr[0], tmax = tr[n_runs - 1];
            double gbs = fmts[fi].mb / (med * (double)B); /* weight MB / total wall ms */

            printf("%-22s | %6.3f | %7.2f | B=%-3d | %6.2f (%5.2f/%5.2f) | %8.2f | %10.2f | %9.6f\n",
                   fmts[fi].name, fmts[fi].bpw, fmts[fi].mb, B, med, tmin, tmax, med + fmts[fi].prep_ms, gbs, cos_all[fi][bi]);
        }
    }

    free(times_all);
    asi_pool_end(pool);
    asi_pool_destroy(pool);

    for (int b = 0; b < 2; ++b) {
        asi_aligned_free(qx_b1[b]);
        lila_q8_64_free(q864_b1[b]);
        asi_aligned_free(q3s_luts[b]);
        asi_aligned_free(q3v2_luts[b]);
        asi_aligned_free(q3v3_luts[b]);
        for (int l = 0; l < n_layers; ++l) asi_aligned_free(act_f32[b][l]);
        for (int m = 0; m < n_mats; ++m) {
            asi_aligned_free(y_ref[b][m]);
            asi_aligned_free(y_out[b][m]);
        }
    }
    lila_q8_64_free(q864_b2);
    for (int m = 0; m < n_mats; ++m) {
        asi_aligned_free(w_q4[m]);
        asi_aligned_free(w_q3s[m]);
        asi_aligned_free(w_q3v2[m]);
        asi_aligned_free(w_q4v2[m]);
    }
    asi_v2_close(&cart);
    return 0;
}
