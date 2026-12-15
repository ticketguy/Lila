#define _GNU_SOURCE
#include <fcntl.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/*
 * Exp 3A: Real SwiGLU FFN Activation Sparsity & Pruning Probe on `lila_qwen35_08b_trained.asi`
 *
 * Runs an exact 24-layer Qwen3.5-0.8B forward pass directly on the real Q6_K weights of
 * `/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi` over a 16-token real prompt
 * and measures:
 *   1. True empirical SwiGLU activation distribution (|SiLU(gate)| and |SiLU(gate)*up|) across all 24 layers
 *   2. End-to-end final logit cosine similarity & Top-1 exact match rate under:
 *        (a) Value-pruned `ffn_down` (skipping bottom 30%, 50%, 65%, 75% channels by |h[i]|)
 *        (b) Gate-first pruning (skipping bottom 30%, 50%, 65% channels by |SiLU(gate[i])| -> skips BOTH ffn_up AND ffn_down!)
 *   3. Real DDR3-streaming wall-clock speedup of Column-Major Sparse `ffn_down` (24 layers = 68.9 MiB Q6_K / 47.2 MiB Q4)
 *      at 0%, 30%, 50%, 65% sparsity on Broadwell i5-5300U!
 */

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline float f16_to_f32(uint16_t h) { return _cvtsh_ss(h); }
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

typedef struct {
    uint32_t magic, version, arch_id, flags, n_sections, reserved;
    uint64_t total_size, section_table_offset;
    uint8_t  identity_hash[24];
} AsiHdr;
typedef struct { uint32_t type, flags; uint64_t offset, size, checksum; } AsiSec;
typedef struct {
    uint32_t arch_id, n_layers, hidden_size, intermediate_size;
    uint32_t n_heads, n_kv_heads, head_dim, vocab_size;
    uint32_t max_seq_len, rope_dim;
    float rope_theta, rms_norm_eps, embed_scale;
    uint32_t full_attention_interval, ssm_conv_kernel, ssm_state_size;
    uint32_t ssm_group_count, ssm_inner_size, ssm_time_step_rank, default_quant_type;
    uint32_t reserved[4];
} AsiCfg;
typedef struct { uint32_t n_tensors, flags; uint64_t data_offset; } AsiWHdr;
typedef struct { char name[40]; uint32_t quant_type, layout_flags; uint64_t shape[2], data_offset, data_size; } AsiTensor;

static const AsiTensor *find_t(const AsiTensor *ts, uint32_t n, const char *name) {
    for (uint32_t i = 0; i < n; ++i) if (strcmp(ts[i].name, name) == 0) return &ts[i];
    return NULL;
}

static void dequant_q6k_row(float *dst, const uint8_t *src, int cols) {
    int nb = cols / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t *blk = src + b * 210;
        const uint8_t *ql = blk, *qh = blk + 128;
        const int8_t *sc = (const int8_t *)(blk + 192);
        uint16_t d_raw; memcpy(&d_raw, blk + 208, 2);
        float d = f16_to_f32(d_raw);
        float *y = dst + b * 256;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                y[l +  0] = d * sc[is + 0] * ((int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                y[l + 32] = d * sc[is + 2] * ((int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                y[l + 64] = d * sc[is + 4] * ((int8_t)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                y[l + 96] = d * sc[is + 6] * ((int8_t)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32);
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

// Fast exact Q6_K x Q8_K matvec (multithreaded for large matrices)
typedef struct {
    int8_t qs[256];
    int16_t bsums[16];
    float d;
} Q8KBlk;

static void quant_q8k(Q8KBlk *out, const float *x, int cols) {
    int nb = cols / 256;
    for (int b = 0; b < nb; ++b) {
        const float *xb = x + b * 256;
        float amax = 1e-12f;
        for (int i = 0; i < 256; ++i) { float a = fabsf(xb[i]); if (a > amax) amax = a; }
        float d = amax / 127.0f;
        float inv = 1.0f / d;
        out[b].d = d;
        for (int sb = 0; sb < 16; ++sb) {
            int s = 0;
            for (int i = 0; i < 16; ++i) {
                int q = (int)lrintf(xb[sb * 16 + i] * inv);
                if (q > 127) q = 127; if (q < -127) q = -127;
                out[b].qs[sb * 16 + i] = (int8_t)q;
                s += q;
            }
            out[b].bsums[sb] = (int16_t)s;
        }
    }
}

static void q6k_matvec_range(float *y, const uint8_t *w, const Q8KBlk *qx, int r0, int r1, int cols) {
    int nb = cols / 256;
    size_t row_b = (size_t)nb * 210;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m2 = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);

    for (int r = r0; r < r1; ++r) {
        const uint8_t *row = w + (size_t)r * row_b;
        float sum = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *blk = row + b * 210;
            const uint8_t *ql = blk, *qh = blk + 128;
            const int8_t *sc = (const int8_t *)(blk + 192);
            uint16_t d_raw; memcpy(&d_raw, blk + 208, 2);
            float d = f16_to_f32(d_raw) * qx[b].d;

            __m256i acc32 = _mm256_setzero_si256();
            int bsum_corr = 0;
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
                for (int k = 0; k < 8; ++k) bsum_corr += scb[k] * qx[b].bsums[n * 8 + k];
            }
            int32_t tmp[8]; _mm256_storeu_si256((__m256i *)tmp, acc32);
            int isum = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7] - 32 * bsum_corr;
            sum += d * (float)isum;
        }
        y[r] = sum;
    }
}

typedef struct { float *y; const uint8_t *w; const Q8KBlk *qx; int r0, r1, cols; } MvTask;
static void *mv_worker(void *a) { MvTask *t = (MvTask *)a; q6k_matvec_range(t->y, t->w, t->qx, t->r0, t->r1, t->cols); return NULL; }

static void q6k_matvec(float *y, const uint8_t *w, const float *x, int rows, int cols) {
    Q8KBlk qx[16];
    quant_q8k(qx, x, cols);
    if (rows < 512) {
        q6k_matvec_range(y, w, qx, 0, rows, cols);
        return;
    }
    pthread_t th[4]; MvTask tk[4];
    int ch = rows / 4;
    for (int i = 0; i < 4; ++i) {
        tk[i] = (MvTask){y, w, qx, i * ch, (i == 3) ? rows : (i + 1) * ch, cols};
        pthread_create(&th[i], NULL, mv_worker, &tk[i]);
    }
    for (int i = 0; i < 4; ++i) pthread_join(th[i], NULL);
}

static void rmsnorm_f32(float *out, const float *x, const float *w, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
}
static inline float silu(float x) { return x / (1.0f + expf(-x)); }
static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float softplus(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

static void apply_rope(float *v, int rope_dim, int pos, float theta) {
    int half = rope_dim / 2;
    for (int i = 0; i < half; ++i) {
        float freq = 1.0f / powf(theta, (float)(2 * i) / (float)rope_dim);
        float ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        float x0 = v[i], x1 = v[i + half];
        v[i] = x0 * c - x1 * s;
        v[i + half] = x0 * s + x1 * c;
    }
}

static int cmp_float_asc(const void *a, const void *b) {
    float fa = *(const float *)a, fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

typedef struct {
    int mode;       // 0=exact, 1=prune ffn_down by |h|, 2=gate-first prune by |SiLU(gate)|
    float drop_frac;// fraction of channels to zero out (0.0 .. 0.75)
} PruneCfg;

typedef struct {
    double frac_lt_001;
    double frac_lt_005;
    double frac_lt_010;
    double energy_top50;
    double energy_top35;
    double energy_top25;
    double gate_neg_frac;
    int count;
} SparsityStats;

static void eval_sequence(const uint8_t *wdata, const AsiTensor *ts, uint32_t n_t, const AsiCfg *cfg,
                          const int32_t *tokens, int n_toks, PruneCfg pcfg,
                          float *out_logits_last, int32_t *out_top1_per_tok, SparsityStats *stats) {
    const int L = (int)cfg->n_layers;
    const int H = (int)cfg->hidden_size;      // 1024
    const int I = (int)cfg->intermediate_size;// 3584
    const int V = (int)cfg->vocab_size;

    // Allocate layer states
    float *conv_st[24] = {0}, *ssm_st[24] = {0};
    float *k_cache[24] = {0}, *v_cache[24] = {0};
    for (int l = 0; l < L; ++l) {
        if ((l + 1) % 4 != 0) {
            conv_st[l] = (float *)calloc(3 * 6144, sizeof(float));
            ssm_st[l]  = (float *)calloc(16 * 128 * 128, sizeof(float));
        } else {
            k_cache[l] = (float *)calloc((size_t)n_toks * 512, sizeof(float));
            v_cache[l] = (float *)calloc((size_t)n_toks * 512, sizeof(float));
        }
    }

    const AsiTensor *t_embd = find_t(ts, n_t, "token_embd.weight");
    const AsiTensor *t_onorm = find_t(ts, n_t, "output_norm.weight");

    float x[1024], xn[1024], qkv[6144], z[2048], alpha[16], beta[16], aout[2048], pout[1024];
    float qg[4096], kvec[512], vvec[512];
    float fg[3584], fu[3584], fh[3584], tmp_sort[3584];
    float *logits = (float *)malloc((size_t)V * sizeof(float));

    for (int pos = 0; pos < n_toks; ++pos) {
        dequant_q6k_row(x, wdata + t_embd->data_offset + (size_t)tokens[pos] * 840, H);

        for (int l = 0; l < L; ++l) {
            char nm[64];
            snprintf(nm, sizeof(nm), "blk.%d.attn_norm.weight", l);
            const float *an = (const float *)(wdata + find_t(ts, n_t, nm)->data_offset);
            rmsnorm_f32(xn, x, an, H, cfg->rms_norm_eps);

            if ((l + 1) % 4 != 0) {
                snprintf(nm, sizeof(nm), "blk.%d.attn_qkv.weight", l);
                q6k_matvec(qkv, wdata + find_t(ts, n_t, nm)->data_offset, xn, 6144, H);
                snprintf(nm, sizeof(nm), "blk.%d.attn_gate.weight", l);
                q6k_matvec(z, wdata + find_t(ts, n_t, nm)->data_offset, xn, 2048, H);
                snprintf(nm, sizeof(nm), "blk.%d.ssm_alpha.weight", l);
                q6k_matvec(alpha, wdata + find_t(ts, n_t, nm)->data_offset, xn, 16, H);
                snprintf(nm, sizeof(nm), "blk.%d.ssm_beta.weight", l);
                q6k_matvec(beta, wdata + find_t(ts, n_t, nm)->data_offset, xn, 16, H);

                // Conv1d + SiLU
                snprintf(nm, sizeof(nm), "blk.%d.ssm_conv1d.weight", l);
                const float *cw = (const float *)(wdata + find_t(ts, n_t, nm)->data_offset);
                float *cs = conv_st[l];
                for (int c = 0; c < 6144; ++c) {
                    float cur = qkv[c];
                    float sum = cw[c*4+0]*cs[0*6144+c] + cw[c*4+1]*cs[1*6144+c] + cw[c*4+2]*cs[2*6144+c] + cw[c*4+3]*cur;
                    cs[0*6144+c] = cs[1*6144+c];
                    cs[1*6144+c] = cs[2*6144+c];
                    cs[2*6144+c] = cur;
                    qkv[c] = silu(sum);
                }

                snprintf(nm, sizeof(nm), "blk.%d.ssm_a", l);
                const float *sa = (const float *)(wdata + find_t(ts, n_t, nm)->data_offset);
                snprintf(nm, sizeof(nm), "blk.%d.ssm_dt.bias", l);
                const float *db = (const float *)(wdata + find_t(ts, n_t, nm)->data_offset);
                snprintf(nm, sizeof(nm), "blk.%d.ssm_norm.weight", l);
                const float *sn = (const float *)(wdata + find_t(ts, n_t, nm)->data_offset);

                float q_scale = 1.0f / sqrtf(128.0f);
                for (int h = 0; h < 16; ++h) {
                    float *qh = qkv + h * 128;
                    float *kh = qkv + 2048 + h * 128;
                    float *vh = qkv + 4096 + h * 128;
                    float qss = 0, kss = 0;
                    for (int d = 0; d < 128; ++d) { qss += qh[d]*qh[d]; kss += kh[d]*kh[d]; }
                    float qi = q_scale / sqrtf(qss + 1e-6f), ki = 1.0f / sqrtf(kss + 1e-6f);
                    for (int d = 0; d < 128; ++d) { qh[d] *= qi; kh[d] *= ki; }

                    float g = expf(sa[h] * softplus(alpha[h] + db[h]));
                    float b = sigmoid(beta[h]);
                    float *S = ssm_st[l] + h * 128 * 128;
                    float oh[128];
                    for (int j = 0; j < 128; ++j) {
                        float *Sj = S + j * 128;
                        float vp = 0;
                        for (int d = 0; d < 128; ++d) { Sj[d] *= g; vp += Sj[d] * kh[d]; }
                        float del = b * (vh[j] - vp);
                        float o = 0;
                        for (int d = 0; d < 128; ++d) { Sj[d] += del * kh[d]; o += Sj[d] * qh[d]; }
                        oh[j] = o;
                    }
                    rmsnorm_f32(aout + h * 128, oh, sn, 128, cfg->rms_norm_eps);
                    for (int d = 0; d < 128; ++d) aout[h * 128 + d] *= silu(z[h * 128 + d]);
                }

                snprintf(nm, sizeof(nm), "blk.%d.ssm_out.weight", l);
                q6k_matvec(pout, wdata + find_t(ts, n_t, nm)->data_offset, aout, H, 2048);
                for (int i = 0; i < H; ++i) x[i] += pout[i];
            } else {
                snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight", l);
                q6k_matvec(qg, wdata + find_t(ts, n_t, nm)->data_offset, xn, 4096, H);
                snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight", l);
                q6k_matvec(kvec, wdata + find_t(ts, n_t, nm)->data_offset, xn, 512, H);
                snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight", l);
                q6k_matvec(vvec, wdata + find_t(ts, n_t, nm)->data_offset, xn, 512, H);

                snprintf(nm, sizeof(nm), "blk.%d.attn_q_norm.weight", l);
                const float *qnw = (const float *)(wdata + find_t(ts, n_t, nm)->data_offset);
                snprintf(nm, sizeof(nm), "blk.%d.attn_k_norm.weight", l);
                const float *knw = (const float *)(wdata + find_t(ts, n_t, nm)->data_offset);

                for (int kh = 0; kh < 2; ++kh) {
                    rmsnorm_f32(kvec + kh * 256, kvec + kh * 256, knw, 256, cfg->rms_norm_eps);
                    apply_rope(kvec + kh * 256, 64, pos, cfg->rope_theta);
                }
                memcpy(k_cache[l] + pos * 512, kvec, 512 * sizeof(float));
                memcpy(v_cache[l] + pos * 512, vvec, 512 * sizeof(float));

                float scale = 1.0f / sqrtf(256.0f);
                for (int h = 0; h < 8; ++h) {
                    float *qh = qg + h * 512;
                    float *gh = qh + 256;
                    rmsnorm_f32(qh, qh, qnw, 256, cfg->rms_norm_eps);
                    apply_rope(qh, 64, pos, cfg->rope_theta);
                    int kvh = h / 4;
                    float scs[64], maxs = -1e30f;
                    for (int p = 0; p <= pos; ++p) {
                        const float *kp = k_cache[l] + p * 512 + kvh * 256;
                        float dot = 0;
                        for (int d = 0; d < 256; ++d) dot += qh[d] * kp[d];
                        scs[p] = dot * scale;
                        if (scs[p] > maxs) maxs = scs[p];
                    }
                    float se = 0;
                    for (int p = 0; p <= pos; ++p) { scs[p] = expf(scs[p] - maxs); se += scs[p]; }
                    float *oh = aout + h * 256;
                    memset(oh, 0, 256 * sizeof(float));
                    for (int p = 0; p <= pos; ++p) {
                        float pr = scs[p] / se;
                        const float *vp = v_cache[l] + p * 512 + kvh * 256;
                        for (int d = 0; d < 256; ++d) oh[d] += pr * vp[d];
                    }
                    for (int d = 0; d < 256; ++d) oh[d] *= sigmoid(gh[d]);
                }
                snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight", l);
                q6k_matvec(pout, wdata + find_t(ts, n_t, nm)->data_offset, aout, H, 2048);
                for (int i = 0; i < H; ++i) x[i] += pout[i];
            }

            // Post-attention SwiGLU FFN
            snprintf(nm, sizeof(nm), "blk.%d.post_attention_norm.weight", l);
            const float *pn = (const float *)(wdata + find_t(ts, n_t, nm)->data_offset);
            rmsnorm_f32(xn, x, pn, H, cfg->rms_norm_eps);

            snprintf(nm, sizeof(nm), "blk.%d.ffn_gate.weight", l);
            q6k_matvec(fg, wdata + find_t(ts, n_t, nm)->data_offset, xn, I, H);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_up.weight", l);
            q6k_matvec(fu, wdata + find_t(ts, n_t, nm)->data_offset, xn, I, H);

            float max_h = 1e-12f;
            int neg_g = 0;
            for (int i = 0; i < I; ++i) {
                if (fg[i] < 0.0f) neg_g++;
                fh[i] = silu(fg[i]) * fu[i];
                float ah = fabsf(fh[i]);
                if (ah > max_h) max_h = ah;
            }

            if (stats && pos >= 4) {
                int c01 = 0, c05 = 0, c10 = 0;
                double tot_e = 0.0;
                for (int i = 0; i < I; ++i) {
                    float ah = fabsf(fh[i]);
                    if (ah < 0.01f * max_h) c01++;
                    if (ah < 0.05f * max_h) c05++;
                    if (ah < 0.10f * max_h) c10++;
                    tmp_sort[i] = ah;
                    tot_e += (double)ah * ah;
                }
                qsort(tmp_sort, I, sizeof(float), cmp_float_asc);
                double e50 = 0, e35 = 0, e25 = 0;
                for (int i = I - (int)(I * 0.50); i < I; ++i) e50 += (double)tmp_sort[i] * tmp_sort[i];
                for (int i = I - (int)(I * 0.35); i < I; ++i) e35 += (double)tmp_sort[i] * tmp_sort[i];
                for (int i = I - (int)(I * 0.25); i < I; ++i) e25 += (double)tmp_sort[i] * tmp_sort[i];
                stats->frac_lt_001 += (double)c01 / I;
                stats->frac_lt_005 += (double)c05 / I;
                stats->frac_lt_010 += (double)c10 / I;
                stats->energy_top50 += e50 / (tot_e + 1e-30);
                stats->energy_top35 += e35 / (tot_e + 1e-30);
                stats->energy_top25 += e25 / (tot_e + 1e-30);
                stats->gate_neg_frac += (double)neg_g / I;
                stats->count++;
            }

            // Apply pruning if requested
            if (pcfg.mode == 1 && pcfg.drop_frac > 0.0f) {
                for (int i = 0; i < I; ++i) tmp_sort[i] = fabsf(fh[i]);
                qsort(tmp_sort, I, sizeof(float), cmp_float_asc);
                float thr = tmp_sort[(int)(I * pcfg.drop_frac)];
                for (int i = 0; i < I; ++i) if (fabsf(fh[i]) < thr) fh[i] = 0.0f;
            } else if (pcfg.mode == 2 && pcfg.drop_frac > 0.0f) {
                for (int i = 0; i < I; ++i) tmp_sort[i] = fabsf(silu(fg[i]));
                qsort(tmp_sort, I, sizeof(float), cmp_float_asc);
                float thr = tmp_sort[(int)(I * pcfg.drop_frac)];
                for (int i = 0; i < I; ++i) if (fabsf(silu(fg[i])) < thr) fh[i] = 0.0f;
            }

            snprintf(nm, sizeof(nm), "blk.%d.ffn_down.weight", l);
            q6k_matvec(pout, wdata + find_t(ts, n_t, nm)->data_offset, fh, H, I);
            for (int i = 0; i < H; ++i) x[i] += pout[i];
        }

        // Compute top-1 (on last 8 tokens to keep runtime fast, ~30ms/tok)
        if (pos >= n_toks - 8) {
            rmsnorm_f32(xn, x, (const float *)(wdata + t_onorm->data_offset), H, cfg->rms_norm_eps);
            q6k_matvec(logits, wdata + t_embd->data_offset, xn, V, H);
            int32_t best_id = 0; float best_v = logits[0];
            for (int i = 1; i < V; ++i) if (logits[i] > best_v) { best_v = logits[i]; best_id = i; }
            out_top1_per_tok[pos - (n_toks - 8)] = best_id;
            if (pos == n_toks - 1 && out_logits_last) memcpy(out_logits_last, logits, (size_t)V * sizeof(float));
        }
    }

    free(logits);
    for (int l = 0; l < L; ++l) {
        free(conv_st[l]); free(ssm_st[l]); free(k_cache[l]); free(v_cache[l]);
    }
}

/* ==================== Column-Major Sparse ffn_down Benchmark ==================== */
/*
 * In Qwen3.5-0.8B, 24 layers of ffn_down (1024 x 3584) in Q4-Repack (4.25 bpw) = 24 * 3584 * 544 B = 44.6 MiB
 * (or 68.9 MiB in Q6_K).
 * Stored column-major: 3584 contiguous columns of length 1024 (each column = 512B int4 + 32B fp16 scales = 544B).
 * When channel c is pruned (h[c] == 0), we NEVER TOUCH its 544 bytes in DDR3!
 */
typedef struct {
    const uint8_t *w_cols;   // [24 * 3584, 512]
    const uint16_t *w_sc;    // [24 * 3584, 16]
    const float *h;          // [24 * 3584]
    float *y_local;          // [1024] per thread
    int c0, c1, iters;
} ColSparseTask;

static void *col_sparse_worker(void *arg) {
    ColSparseTask *t = (ColSparseTask *)arg;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i v8 = _mm256_set1_epi32(8);

    for (int it = 0; it < t->iters; ++it) {
        memset(t->y_local, 0, 1024 * sizeof(float));
        for (int c = t->c0; c < t->c1; ++c) {
            float hc = t->h[c];
            if (hc == 0.0f) continue; // SKIP ENTIRE 544B COLUMN IN DDR3!
            const uint8_t *col = t->w_cols + (size_t)c * 512;
            const uint16_t *sc = t->w_sc + (size_t)c * 16;
            for (int blk = 0; blk < 16; ++blk) {
                __m256 vs = _mm256_set1_ps(hc * f16_to_f32(sc[blk]));
                const uint8_t *bp = col + blk * 32;
                float *yp = t->y_local + blk * 64;
                // Unpack 32 bytes -> 64 nibbles -> 8 AVX2 FMA ops into y_local[blk*64..blk*64+63] (all in L1d!)
                for (int q = 0; q < 4; ++q) {
                    __m128i b8 = _mm_loadl_epi64((const __m128i *)(bp + q * 8));
                    __m256i lo = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_and_si128(b8, _mm256_castsi256_si128(mask_lo))), v8);
                    __m256i hi = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(b8, 4), _mm256_castsi256_si128(mask_lo))), v8);
                    _mm256_storeu_ps(yp + q * 8,      _mm256_fmadd_ps(_mm256_cvtepi32_ps(lo), vs, _mm256_loadu_ps(yp + q * 8)));
                    _mm256_storeu_ps(yp + 32 + q * 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi), vs, _mm256_loadu_ps(yp + 32 + q * 8)));
                }
            }
        }
    }
    return NULL;
}

static void bench_col_major_ffn_down(void) {
    const int total_cols = 24 * 3584; // all 24 layers of ffn_down
    size_t b_w = (size_t)total_cols * 512;
    size_t b_s = (size_t)total_cols * 16 * 2;
    size_t tot = (b_w + b_s + 2097151u) & ~2097151u;
    uint8_t *mem = (uint8_t *)mmap(NULL, tot, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
    madvise(mem, tot, MADV_HUGEPAGE);
    memset(mem, 0x5A, b_w + b_s);

    float *h = (float *)aligned_alloc(64, (size_t)total_cols * sizeof(float));
    float y_thr[4][1024];

    printf("\n=== Exp 3A-Part2: Column-Major Sparse ffn_down Benchmark (24 layers = %.1f MiB Q4, 4T THP) ===\n",
           (double)(b_w + b_s) / 1048576.0);
    double dense_ms = 0.0;
    float skips[4] = {0.0f, 0.30f, 0.50f, 0.65f};
    for (int si = 0; si < 4; ++si) {
        float sk = skips[si];
        uint32_t rng = 42u;
        int active = 0;
        for (int c = 0; c < total_cols; ++c) {
            rng = rng * 1664525u + 1013904223u;
            float u = (float)(rng >> 8) / 16777216.0f;
            if (u < sk) { h[c] = 0.0f; } else { h[c] = 0.1f; active++; }
        }
        ColSparseTask tk[4]; pthread_t th[4];
        int ch = total_cols / 4;
        double best = 1e9;
        int iters = 6;
        for (int r = 0; r < 4; ++r) {
            for (int i = 0; i < 4; ++i)
                tk[i] = (ColSparseTask){mem, (uint16_t *)(mem + b_w), h, y_thr[i], i*ch, (i==3)?total_cols:(i+1)*ch, iters};
            double t0 = now_sec();
            for (int i = 0; i < 4; ++i) pthread_create(&th[i], NULL, col_sparse_worker, &tk[i]);
            for (int i = 0; i < 4; ++i) pthread_join(th[i], NULL);
            double dt = (now_sec() - t0) * 1000.0 / iters;
            if (dt < best) best = dt;
        }
        if (si == 0) dense_ms = best;
        double read_mb = ((double)active * 544.0) / 1048576.0;
        printf("  Skip %4.0f%% (%5d/%d cols active, %5.1f MiB read) | 24L time: %5.2f ms | Speedup: %.2fx\n",
               sk * 100.0f, active, total_cols, read_mb, best, dense_ms / best);
    }
    munmap(mem, tot);
    free(h);
}

static double cosine(const float *a, const float *b, int n) {
    double ab = 0, aa = 0, bb = 0;
    for (int i = 0; i < n; ++i) { ab += (double)a[i]*b[i]; aa += (double)a[i]*a[i]; bb += (double)b[i]*b[i]; }
    return ab / (sqrt(aa * bb) + 1e-30);
}

int main(void) {
    const char *asi_path = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi";
    int fd = open(asi_path, O_RDONLY);
    struct stat st; fstat(fd, &st);
    const uint8_t *base = (const uint8_t *)mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    madvise((void *)base, (size_t)st.st_size, MADV_HUGEPAGE);

    const AsiHdr *hdr = (const AsiHdr *)base;
    const AsiSec *secs = (const AsiSec *)(base + hdr->section_table_offset);
    const AsiSec *csec = NULL, *wsec = NULL;
    for (uint32_t i = 0; i < hdr->n_sections; ++i) {
        if (secs[i].type == 0x01) csec = &secs[i];
        if (secs[i].type == 0x02) wsec = &secs[i];
    }
    const AsiCfg *cfg = (const AsiCfg *)(base + csec->offset);
    const AsiWHdr *wh = (const AsiWHdr *)(base + wsec->offset);
    const AsiTensor *ts = (const AsiTensor *)(base + wsec->offset + sizeof(AsiWHdr));
    const uint8_t *wdata = base + wsec->offset + wh->data_offset;

    // 16 real English prompt tokens
    const int32_t prompt16[16] = {
        785, 4588, 315, 9625, 374, 12095, 13, 358, 1079, 264, 10950, 17847, 13, 576, 3974, 14198
    };
    const int V = (int)cfg->vocab_size;
    float *ref_logits = (float *)malloc((size_t)V * sizeof(float));
    float *cur_logits = (float *)malloc((size_t)V * sizeof(float));
    int32_t ref_top1[8], cur_top1[8];
    SparsityStats stats = {0};

    printf("=== Exp 3A: Real SwiGLU FFN Activation Sparsity on lila_qwen35_08b_trained.asi (24 layers x 12 tokens) ===\n");
    eval_sequence(wdata, ts, wh->n_tensors, cfg, prompt16, 16, (PruneCfg){0, 0.0f}, ref_logits, ref_top1, &stats);

    printf("  Empirical SwiGLU channel distribution (averaged over %d layer-token activations, I=3584):\n", stats.count);
    printf("    gate < 0 (SiLU suppressed)     : %5.1f%%\n", 100.0 * stats.gate_neg_frac / stats.count);
    printf("    |h_i| <  1%% of max(|h|)        : %5.1f%%\n", 100.0 * stats.frac_lt_001 / stats.count);
    printf("    |h_i| <  5%% of max(|h|)        : %5.1f%%\n", 100.0 * stats.frac_lt_005 / stats.count);
    printf("    |h_i| < 10%% of max(|h|)        : %5.1f%%\n", 100.0 * stats.frac_lt_010 / stats.count);
    printf("    L2 energy in top 50%% channels  : %5.2f%%\n", 100.0 * stats.energy_top50 / stats.count);
    printf("    L2 energy in top 35%% channels  : %5.2f%%\n", 100.0 * stats.energy_top35 / stats.count);
    printf("    L2 energy in top 25%% channels  : %5.2f%%\n\n", 100.0 * stats.energy_top25 / stats.count);

    printf("  End-to-End 24-Layer Pruning Accuracy (8 evaluated token positions):\n");
    printf("  %-34s | %10s | %12s\n", "Pruning Policy (all 24 layers)", "Logit Cos", "Top-1 Match");
    printf("  -----------------------------------+------------+-------------\n");
    PruneCfg tests[] = {
        {1, 0.30f}, {1, 0.50f}, {1, 0.65f}, {1, 0.75f},
        {2, 0.30f}, {2, 0.50f}, {2, 0.65f}
    };
    const char *names[] = {
        "ffn_down value-prune 30% drop",
        "ffn_down value-prune 50% drop",
        "ffn_down value-prune 65% drop",
        "ffn_down value-prune 75% drop",
        "gate-first (up+down) 30% drop",
        "gate-first (up+down) 50% drop",
        "gate-first (up+down) 65% drop",
    };
    for (int ti = 0; ti < 7; ++ti) {
        eval_sequence(wdata, ts, wh->n_tensors, cfg, prompt16, 16, tests[ti], cur_logits, cur_top1, NULL);
        int matches = 0;
        for (int k = 0; k < 8; ++k) if (cur_top1[k] == ref_top1[k]) matches++;
        printf("  %-34s | %10.6f |   %d / 8 (%3.0f%%)\n",
               names[ti], cosine(ref_logits, cur_logits, V), matches, 100.0 * matches / 8.0);
    }

    bench_col_major_ffn_down();

    free(ref_logits); free(cur_logits);
    munmap((void *)base, (size_t)st.st_size);
    return 0;
}
