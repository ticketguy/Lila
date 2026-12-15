#include "asi_arch.h"
#include "asi_dense.h"
#include "asi_v2.h"
#include "lila_asi.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define TEST_ASSERT(cond, ...)                                                     \
    do {                                                                           \
        if (!(cond)) {                                                             \
            fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);                 \
            fprintf(stderr, __VA_ARGS__);                                          \
            fprintf(stderr, "\n");                                                 \
            return 1;                                                              \
        }                                                                          \
    } while (0)

#define TEST_GOTO(cond, label_goto, ...)                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);                 \
            fprintf(stderr, __VA_ARGS__);                                          \
            fprintf(stderr, "\n");                                                 \
            goto label_goto;                                                       \
        }                                                                          \
    } while (0)

/* ── Independent Scalar Helpers (Zero engine runtime header dependencies) ── */

static uint16_t ref_fp32_to_fp16(float f)
{
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t abs_x = x & 0x7FFFFFFFu;
    if (abs_x >= 0x47800000u) return (uint16_t)(sign | 0x7C00u);
    if (abs_x < 0x38800000u)
    {
        if (abs_x < 0x33000000u) return (uint16_t)sign;
        uint32_t shift = 125u - (abs_x >> 23);
        uint32_t mant = (0x800000u | (x & 0x7FFFFFu)) >> shift;
        return (uint16_t)(sign | ((mant + 1u) >> 1));
    }
    uint32_t exp = ((abs_x >> 23) - 112u) << 10;
    uint32_t mant = (x >> 13) & 0x3FFu;
    uint32_t rem = x & 0x1FFFu;
    uint16_t h = (uint16_t)(sign | exp | mant);
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
    return h;
}

static float ref_fp16_to_fp32(uint16_t h)
{
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t res = 0;
    if (exp == 0u)
    {
        if (mant != 0u)
        {
            while (!(mant & 0x400u)) { mant <<= 1; exp--; }
            exp++;
            mant &= ~0x400u;
            res = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        else
        {
            res = sign;
        }
    }
    else if (exp == 31u)
    {
        res = sign | 0x7F800000u | (mant << 13);
    }
    else
    {
        res = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &res, 4);
    return f;
}

static void ref_quantize_q4k_block(uint8_t *blk, const float *src)
{
    float sb_mins[8];
    float sb_spans[8];
    float max_span = 0.0f;
    float max_min = 0.0f;
    for (int sb = 0; sb < 8; ++sb)
    {
        float lo = 0.0f;
        float hi = src[sb * 32];
        for (int j = 0; j < 32; ++j)
        {
            float v = src[sb * 32 + j];
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        sb_mins[sb] = -lo;
        sb_spans[sb] = (hi > lo) ? (hi - lo) : 0.0f;
        if (sb_spans[sb] > max_span) max_span = sb_spans[sb];
        if (sb_mins[sb] > max_min) max_min = sb_mins[sb];
    }

    float d_f = (max_span > 0.0f) ? (max_span / (15.0f * 63.0f)) : 0.0f;
    float dm_f = (max_min > 0.0f) ? (max_min / 63.0f) : 0.0f;
    uint16_t d_h = ref_fp32_to_fp16(d_f);
    uint16_t dm_h = ref_fp32_to_fp16(dm_f);
    float d = ref_fp16_to_fp32(d_h);
    float dm = ref_fp16_to_fp32(dm_h);

    uint8_t sc[8] = {0};
    uint8_t mn[8] = {0};
    uint8_t qs_vals[256] = {0};
    for (int sb = 0; sb < 8; ++sb)
    {
        int sq = (d > 0.0f) ? (int)lrintf(sb_spans[sb] / (15.0f * d)) : 0;
        int mq = (dm > 0.0f) ? (int)lrintf(sb_mins[sb] / dm) : 0;
        if (sq < 0) sq = 0; else if (sq > 63) sq = 63;
        if (mq < 0) mq = 0; else if (mq > 63) mq = 63;
        sc[sb] = (uint8_t)sq;
        mn[sb] = (uint8_t)mq;
        float scale = d * (float)sq;
        float bias = dm * (float)mq;
        for (int j = 0; j < 32; ++j)
        {
            int q = (scale > 0.0f) ? (int)lrintf((src[sb * 32 + j] + bias) / scale) : 0;
            if (q < 0) q = 0; else if (q > 15) q = 15;
            qs_vals[sb * 32 + j] = (uint8_t)q;
        }
    }

    memcpy(blk + 0, &d_h, 2);
    memcpy(blk + 2, &dm_h, 2);
    uint8_t *scales = blk + 4;
    for (int j = 0; j < 4; ++j)
    {
        scales[j]     = (uint8_t)((sc[j] & 63u) | ((sc[j + 4] >> 4) << 6));
        scales[j + 4] = (uint8_t)((mn[j] & 63u) | ((mn[j + 4] >> 4) << 6));
        scales[j + 8] = (uint8_t)((sc[j + 4] & 0xFu) | ((mn[j + 4] & 0xFu) << 4));
    }
    uint8_t *qs = blk + 16;
    for (int it = 0; it < 4; ++it)
    {
        for (int l = 0; l < 32; ++l)
        {
            qs[it * 32 + l] = (uint8_t)((qs_vals[it * 64 + l] & 0xFu) |
                                        ((qs_vals[it * 64 + 32 + l] & 0xFu) << 4));
        }
    }
}

static void ref_quantize_q6k_block(uint8_t *blk, const float *src)
{
    float sb_max[16];
    float gmax = 0.0f;
    for (int sb = 0; sb < 16; ++sb)
    {
        float m = 0.0f;
        for (int j = 0; j < 16; ++j)
        {
            float av = fabsf(src[sb * 16 + j]);
            if (av > m) m = av;
        }
        sb_max[sb] = m;
        if (m > gmax) gmax = m;
    }
    float d_f = (gmax > 0.0f) ? (gmax / (31.0f * 127.0f)) : 0.0f;
    uint16_t d_h = ref_fp32_to_fp16(d_f);
    float d = ref_fp16_to_fp32(d_h);

    int8_t sc[16] = {0};
    uint8_t u6[256];
    for (int i = 0; i < 256; ++i) u6[i] = 32;
    if (d > 0.0f)
    {
        for (int sb = 0; sb < 16; ++sb)
        {
            int si = (int)lrintf(sb_max[sb] / (31.0f * d));
            if (si < 1) si = 1; else if (si > 127) si = 127;
            sc[sb] = (int8_t)si;
            float step = d * (float)si;
            for (int j = 0; j < 16; ++j)
            {
                int q = (int)lrintf(src[sb * 16 + j] / step);
                if (q < -32) q = -32; else if (q > 31) q = 31;
                u6[sb * 16 + j] = (uint8_t)(q + 32);
            }
        }
    }

    uint8_t *ql = blk;
    uint8_t *qh = blk + 128;
    for (int half = 0; half < 2; ++half)
    {
        int b = half * 128;
        uint8_t *ql_h = ql + half * 64;
        uint8_t *qh_h = qh + half * 32;
        for (int l = 0; l < 32; ++l)
        {
            uint8_t u0 = u6[b + l + 0];
            uint8_t u1 = u6[b + l + 32];
            uint8_t u2 = u6[b + l + 64];
            uint8_t u3 = u6[b + l + 96];
            ql_h[l + 0]  = (uint8_t)((u0 & 0xFu) | ((u2 & 0xFu) << 4));
            ql_h[l + 32] = (uint8_t)((u1 & 0xFu) | ((u3 & 0xFu) << 4));
            qh_h[l]      = (uint8_t)(((u0 >> 4) & 3u) |
                                     (((u1 >> 4) & 3u) << 2) |
                                     (((u2 >> 4) & 3u) << 4) |
                                     (((u3 >> 4) & 3u) << 6));
        }
    }
    memcpy(blk + 192, sc, 16);
    memcpy(blk + 208, &d_h, 2);
}

static void ref_dequant_q4k_block(float *dst, const uint8_t *blk)
{
    uint16_t d_r, dm_r;
    memcpy(&d_r, blk, 2);
    memcpy(&dm_r, blk + 2, 2);
    float d = ref_fp16_to_fp32(d_r);
    float dm = ref_fp16_to_fp32(dm_r);
    const uint8_t *q = blk + 4;
    const uint8_t *qs = blk + 16;
    int is = 0;
    float *y = dst;
    for (int j = 0; j < 256; j += 64)
    {
        for (int sub = 0; sub < 2; ++sub)
        {
            int idx = is + sub;
            uint8_t sc, m;
            if (idx < 4)
            {
                sc = q[idx] & 63u;
                m  = q[idx + 4] & 63u;
            }
            else
            {
                sc = (q[idx + 4] & 0xFu) | ((q[idx - 4] >> 6) << 4);
                m  = (q[idx + 4] >> 4) | ((q[idx] >> 6) << 4);
            }
            float ds = d * (float)sc;
            float ms = dm * (float)m;
            for (int l = 0; l < 32; ++l)
            {
                uint8_t nib = (sub == 0) ? (qs[l] & 0xFu) : (qs[l] >> 4);
                *y++ = ds * (float)nib - ms;
            }
        }
        qs += 32;
        is += 2;
    }
}

static void ref_dequant_q6k_block(float *dst, const uint8_t *blk)
{
    const uint8_t *ql = blk;
    const uint8_t *qh = blk + 128;
    const int8_t *sc = (const int8_t *)(blk + 192);
    uint16_t d_r;
    memcpy(&d_r, blk + 208, 2);
    float d = ref_fp16_to_fp32(d_r);
    float *y = dst;
    for (int half = 0; half < 2; ++half)
    {
        for (int l = 0; l < 32; ++l)
        {
            int is = l >> 4;
            int8_t q1 = (int8_t)((ql[l + 0] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
            int8_t q2 = (int8_t)((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
            int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
            int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
            y[l + 0]  = d * (float)sc[is + 0] * (float)q1;
            y[l + 32] = d * (float)sc[is + 2] * (float)q2;
            y[l + 64] = d * (float)sc[is + 4] * (float)q3;
            y[l + 96] = d * (float)sc[is + 6] * (float)q4;
        }
        y  += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

/* ── Synthetic Dense .asi v2 Cartridge Builder ── */

typedef struct {
    uint32_t arch_id;
    uint32_t n_layers;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t vocab_size;
    uint32_t max_seq_len;
    uint32_t rope_dim;
    float rope_theta;
    float rms_norm_eps;
    float embed_scale;
    int with_qkv_bias;
    int with_qk_norm;
    int tied_lm_head;
    int with_post_norms;
    uint32_t mat_quant;  /* 0=F32 or 12=Q4_K */
    uint32_t emb_quant;  /* 0=F32 or 14=Q6_K */
    uint32_t seed;
    uint8_t id_salt;
} DenseSynthSpec;

typedef struct {
    char name[40];
    uint32_t quant_type;
    uint64_t cols;
    uint64_t rows;
    uint64_t data_offset;
    uint64_t data_size;
    uint8_t *blob;
} SynthTensorItem;

static uint64_t align_up_u64(uint64_t v, uint64_t a)
{
    return (v + a - 1u) & ~(a - 1u);
}

static void fill_smooth_matrix(float *dst, uint32_t rows, uint32_t cols, uint32_t seed, float amp)
{
    for (uint32_t r = 0; r < rows; ++r)
    {
        for (uint32_t c = 0; c < cols; ++c)
        {
            uint64_t z = ((uint64_t)seed * 0x9E3779B97F4A7C15ULL) ^
                         ((uint64_t)(r + 1u) * 0xBF58476D1CE4E5B9ULL) ^
                         ((uint64_t)(c + 1u) * 0x94D049BB133111EBULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z ^= (z >> 31);
            int32_t sv = (int32_t)((uint32_t)(z >> 40) & 0xFFFFFFu) - 8388608;
            dst[(size_t)r * cols + c] = amp * ((float)sv / 8388608.0f);
        }
    }
}

static void fill_smooth_vector(float *dst, uint32_t n, float base, float amp, uint32_t seed)
{
    for (uint32_t i = 0; i < n; ++i)
        dst[i] = base + amp * (float)sin((double)(i * 19u + seed * 7u) * 0.21);
}

static int push_mat_tensor(SynthTensorItem *items, size_t *count, size_t cap,
                           const char *name, uint32_t qtype, uint32_t rows, uint32_t cols,
                           uint32_t seed, float amp)
{
    if (*count >= cap) return -1;
    SynthTensorItem *it = &items[*count];
    memset(it, 0, sizeof(*it));
    snprintf(it->name, sizeof(it->name), "%s", name);
    it->quant_type = qtype;
    it->cols = cols;
    it->rows = rows;

    size_t nf = (size_t)rows * cols;
    float *fp = (float *)malloc(nf * sizeof(float));
    if (!fp) return -1;
    fill_smooth_matrix(fp, rows, cols, seed, amp);

    if (qtype == 0u)
    {
        it->data_size = (uint64_t)nf * sizeof(float);
        it->blob = (uint8_t *)fp;
    }
    else if (qtype == 12u)
    {
        size_t bpr = ((size_t)cols + 255u) / 256u;
        it->data_size = (uint64_t)rows * bpr * 144u;
        it->blob = (uint8_t *)calloc(1, (size_t)it->data_size);
        if (!it->blob) { free(fp); return -1; }
        for (uint32_t r = 0; r < rows; ++r)
        {
            for (size_t b = 0; b < bpr; ++b)
            {
                float tmp[256] = {0};
                size_t avail = cols - b * 256u;
                if (avail > 256u) avail = 256u;
                memcpy(tmp, fp + (size_t)r * cols + b * 256u, avail * sizeof(float));
                ref_quantize_q4k_block(it->blob + ((size_t)r * bpr + b) * 144u, tmp);
            }
        }
        free(fp);
    }
    else if (qtype == 14u)
    {
        size_t bpr = ((size_t)cols + 255u) / 256u;
        it->data_size = (uint64_t)rows * bpr * 210u;
        it->blob = (uint8_t *)calloc(1, (size_t)it->data_size);
        if (!it->blob) { free(fp); return -1; }
        for (uint32_t r = 0; r < rows; ++r)
        {
            for (size_t b = 0; b < bpr; ++b)
            {
                float tmp[256] = {0};
                size_t avail = cols - b * 256u;
                if (avail > 256u) avail = 256u;
                memcpy(tmp, fp + (size_t)r * cols + b * 256u, avail * sizeof(float));
                ref_quantize_q6k_block(it->blob + ((size_t)r * bpr + b) * 210u, tmp);
            }
        }
        free(fp);
    }
    else
    {
        free(fp);
        return -1;
    }

    (*count)++;
    return 0;
}

static int push_vec_tensor(SynthTensorItem *items, size_t *count, size_t cap,
                           const char *name, uint32_t n, float base, float amp, uint32_t seed)
{
    if (*count >= cap) return -1;
    SynthTensorItem *it = &items[*count];
    memset(it, 0, sizeof(*it));
    snprintf(it->name, sizeof(it->name), "%s", name);
    it->quant_type = 0u;
    it->cols = n;
    it->rows = 1u;
    it->data_size = (uint64_t)n * sizeof(float);
    it->blob = (uint8_t *)malloc((size_t)it->data_size);
    if (!it->blob) return -1;
    fill_smooth_vector((float *)it->blob, n, base, amp, seed);
    (*count)++;
    return 0;
}

static int write_synth_dense_asi(const char *path, const DenseSynthSpec *sp)
{
    SynthTensorItem items[96];
    size_t n_t = 0;
    const size_t cap = 96;
    uint32_t H = sp->hidden_size;
    uint32_t I = sp->intermediate_size;
    uint32_t q_dim = sp->n_heads * sp->head_dim;
    uint32_t kv_dim = sp->n_kv_heads * sp->head_dim;
    uint32_t V = sp->vocab_size;

    if (push_mat_tensor(items, &n_t, cap, "token_embd.weight", sp->emb_quant, V, H, sp->seed + 1u, 0.16f) != 0 ||
        push_vec_tensor(items, &n_t, cap, "output_norm.weight", H, 1.0f, 0.08f, sp->seed + 2u) != 0)
        goto fail;
    if (!sp->tied_lm_head)
    {
        if (push_mat_tensor(items, &n_t, cap, "output.weight", sp->emb_quant, V, H, sp->seed + 3u, 0.15f) != 0)
            goto fail;
    }

    char name[64];
    for (uint32_t l = 0; l < sp->n_layers; ++l)
    {
        uint32_t s = sp->seed + (l + 1u) * 100u;
        snprintf(name, sizeof(name), "blk.%u.attn_norm.weight", l);
        if (push_vec_tensor(items, &n_t, cap, name, H, 1.0f, 0.06f, s + 1u) != 0) goto fail;
        snprintf(name, sizeof(name), "blk.%u.ffn_norm.weight", l);
        if (push_vec_tensor(items, &n_t, cap, name, H, 1.0f, 0.06f, s + 2u) != 0) goto fail;
        if (sp->with_post_norms)
        {
            snprintf(name, sizeof(name), "blk.%u.post_attention_norm.weight", l);
            if (push_vec_tensor(items, &n_t, cap, name, H, 1.0f, 0.04f, s + 3u) != 0) goto fail;
            snprintf(name, sizeof(name), "blk.%u.post_ffw_norm.weight", l);
            if (push_vec_tensor(items, &n_t, cap, name, H, 1.0f, 0.04f, s + 4u) != 0) goto fail;
        }
        snprintf(name, sizeof(name), "blk.%u.attn_q.weight", l);
        if (push_mat_tensor(items, &n_t, cap, name, sp->mat_quant, q_dim, H, s + 10u, 0.05f) != 0) goto fail;
        snprintf(name, sizeof(name), "blk.%u.attn_k.weight", l);
        if (push_mat_tensor(items, &n_t, cap, name, sp->mat_quant, kv_dim, H, s + 11u, 0.05f) != 0) goto fail;
        snprintf(name, sizeof(name), "blk.%u.attn_v.weight", l);
        if (push_mat_tensor(items, &n_t, cap, name, sp->mat_quant, kv_dim, H, s + 12u, 0.05f) != 0) goto fail;
        snprintf(name, sizeof(name), "blk.%u.attn_output.weight", l);
        if (push_mat_tensor(items, &n_t, cap, name, sp->mat_quant, H, q_dim, s + 13u, 0.04f) != 0) goto fail;

        if (sp->with_qkv_bias)
        {
            snprintf(name, sizeof(name), "blk.%u.attn_q.bias", l);
            if (push_vec_tensor(items, &n_t, cap, name, q_dim, 0.0f, 0.04f, s + 20u) != 0) goto fail;
            snprintf(name, sizeof(name), "blk.%u.attn_k.bias", l);
            if (push_vec_tensor(items, &n_t, cap, name, kv_dim, 0.0f, 0.04f, s + 21u) != 0) goto fail;
            snprintf(name, sizeof(name), "blk.%u.attn_v.bias", l);
            if (push_vec_tensor(items, &n_t, cap, name, kv_dim, 0.0f, 0.04f, s + 22u) != 0) goto fail;
        }
        if (sp->with_qk_norm)
        {
            snprintf(name, sizeof(name), "blk.%u.attn_q_norm.weight", l);
            if (push_vec_tensor(items, &n_t, cap, name, sp->head_dim, 1.0f, 0.07f, s + 30u) != 0) goto fail;
            snprintf(name, sizeof(name), "blk.%u.attn_k_norm.weight", l);
            if (push_vec_tensor(items, &n_t, cap, name, sp->head_dim, 1.0f, 0.07f, s + 31u) != 0) goto fail;
        }
        snprintf(name, sizeof(name), "blk.%u.ffn_gate.weight", l);
        if (push_mat_tensor(items, &n_t, cap, name, sp->mat_quant, I, H, s + 40u, 0.05f) != 0) goto fail;
        snprintf(name, sizeof(name), "blk.%u.ffn_up.weight", l);
        if (push_mat_tensor(items, &n_t, cap, name, sp->mat_quant, I, H, s + 41u, 0.05f) != 0) goto fail;
        snprintf(name, sizeof(name), "blk.%u.ffn_down.weight", l);
        if (push_mat_tensor(items, &n_t, cap, name, sp->mat_quant, H, I, s + 42u, 0.035f) != 0) goto fail;
    }

    uint64_t w_hdr_bytes = sizeof(AsiV2WeightsHeader) + n_t * sizeof(AsiV2TensorEntry);
    uint64_t w_data_start = align_up_u64(w_hdr_bytes, 64u);
    uint64_t cur_rel = 0;
    for (size_t i = 0; i < n_t; ++i)
    {
        items[i].data_offset = cur_rel;
        cur_rel = align_up_u64(cur_rel + items[i].data_size, 64u);
    }

    uint64_t cfg_off = ASI_V2_PAGE_SIZE;
    uint64_t w_off = ASI_V2_PAGE_SIZE * 2u;
    uint64_t w_sec_size = w_data_start + cur_rel;
    uint64_t tok_off = align_up_u64(w_off + w_sec_size, ASI_V2_PAGE_SIZE);
    const char *tok_json = "{}";
    uint64_t tok_size = 2u;
    uint64_t total_size = align_up_u64(tok_off + tok_size, ASI_V2_PAGE_SIZE);

    uint8_t *buf = (uint8_t *)calloc(1, (size_t)total_size);
    if (!buf) goto fail;

    AsiV2ModelConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.arch_id = sp->arch_id;
    cfg.n_layers = sp->n_layers;
    cfg.hidden_size = H;
    cfg.intermediate_size = I;
    cfg.n_heads = sp->n_heads;
    cfg.n_kv_heads = sp->n_kv_heads;
    cfg.head_dim = sp->head_dim;
    cfg.vocab_size = V;
    cfg.max_seq_len = sp->max_seq_len;
    cfg.rope_dim = sp->rope_dim;
    cfg.rope_theta = sp->rope_theta;
    cfg.rms_norm_eps = sp->rms_norm_eps;
    cfg.embed_scale = sp->embed_scale;
    cfg.full_attention_interval = 1u;
    cfg.default_quant_type = sp->mat_quant;
    memcpy(buf + cfg_off, &cfg, sizeof(cfg));

    AsiV2WeightsHeader wh = {(uint32_t)n_t, 0u, w_data_start};
    memcpy(buf + w_off, &wh, sizeof(wh));
    uint8_t *w_tbl = buf + w_off + sizeof(wh);
    uint8_t *w_blob = buf + w_off + w_data_start;
    for (size_t i = 0; i < n_t; ++i)
    {
        AsiV2TensorEntry te;
        memset(&te, 0, sizeof(te));
        memcpy(te.name, items[i].name, sizeof(te.name));
        te.quant_type = items[i].quant_type;
        te.layout_flags = ASI_TENSOR_LAYOUT_ROW_MAJOR;
        te.shape[0] = items[i].cols;
        te.shape[1] = items[i].rows;
        te.data_offset = items[i].data_offset;
        te.data_size = items[i].data_size;
        memcpy(w_tbl + i * sizeof(te), &te, sizeof(te));
        memcpy(w_blob + items[i].data_offset, items[i].blob, (size_t)items[i].data_size);
    }
    memcpy(buf + tok_off, tok_json, (size_t)tok_size);

    AsiV2SectionEntry secs[3];
    memset(secs, 0, sizeof(secs));
    secs[0].type = ASI_SEC_MODEL_CONFIG;
    secs[0].offset = cfg_off;
    secs[0].size = sizeof(cfg);
    secs[0].checksum = asi_v2_crc64(buf + cfg_off, sizeof(cfg));
    secs[1].type = ASI_SEC_WEIGHTS;
    secs[1].offset = w_off;
    secs[1].size = w_sec_size;
    secs[1].checksum = asi_v2_crc64(buf + w_off, (size_t)w_sec_size);
    secs[2].type = ASI_SEC_TOKENIZER;
    secs[2].offset = tok_off;
    secs[2].size = tok_size;
    secs[2].checksum = asi_v2_crc64(buf + tok_off, (size_t)tok_size);
    memcpy(buf + sizeof(AsiV2Header), secs, sizeof(secs));

    AsiV2Header hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = ASI_V2_MAGIC;
    hdr.version = ASI_V2_VERSION;
    hdr.arch_id = sp->arch_id;
    hdr.n_sections = 3u;
    hdr.total_size = total_size;
    hdr.section_table_offset = sizeof(AsiV2Header);
    for (size_t i = 0; i < 24; ++i) hdr.identity_hash[i] = (uint8_t)(0xB0u + i + sp->id_salt);
    memcpy(buf, &hdr, sizeof(hdr));

    FILE *fp = fopen(path, "wb");
    int rc = -1;
    if (fp)
    {
        if (fwrite(buf, 1, (size_t)total_size, fp) == (size_t)total_size) rc = 0;
        fclose(fp);
    }
    free(buf);
    for (size_t i = 0; i < n_t; ++i) free(items[i].blob);
    return rc;

fail:
    for (size_t i = 0; i < n_t; ++i) free(items[i].blob);
    return -1;
}

/* ── Independent Pure-C Naive Dense Transformer Oracle ── */

typedef struct {
    AsiV2Cartridge cart;
    uint32_t max_ctx;
    uint16_t **k_cache;
    uint16_t **v_cache;
} NaiveOracle;

static void oracle_dequant_row(const AsiV2Cartridge *cart, const AsiV2TensorEntry *t, uint32_t row, float *out)
{
    uint32_t cols = (uint32_t)t->shape[0];
    const uint8_t *base = cart->weights_data + t->data_offset;
    if (t->quant_type == 0u)
    {
        memcpy(out, base + (size_t)row * cols * sizeof(float), (size_t)cols * sizeof(float));
        return;
    }
    uint32_t bpr = (cols + 255u) / 256u;
    size_t blk_sz = (t->quant_type == 12u) ? 144u : 210u;
    const uint8_t *rp = base + (size_t)row * bpr * blk_sz;
    for (uint32_t b = 0; b < bpr; ++b)
    {
        float tmp[256];
        if (t->quant_type == 12u) ref_dequant_q4k_block(tmp, rp + (size_t)b * 144u);
        else ref_dequant_q6k_block(tmp, rp + (size_t)b * 210u);
        uint32_t avail = cols - b * 256u;
        if (avail > 256u) avail = 256u;
        memcpy(out + b * 256u, tmp, (size_t)avail * sizeof(float));
    }
}

static void oracle_matvec(const AsiV2Cartridge *cart, const AsiV2TensorEntry *t,
                          const float *x, float *out, const float *bias)
{
    uint32_t cols = (uint32_t)t->shape[0];
    uint32_t rows = (uint32_t)t->shape[1];
    float *row_buf = (float *)malloc((size_t)cols * sizeof(float));
    for (uint32_t r = 0; r < rows; ++r)
    {
        oracle_dequant_row(cart, t, r, row_buf);
        double acc = 0.0;
        for (uint32_t c = 0; c < cols; ++c) acc += (double)row_buf[c] * (double)x[c];
        if (bias) acc += (double)bias[r];
        out[r] = (float)acc;
    }
    free(row_buf);
}

static void oracle_rmsnorm(float *out, const float *x, const float *w, uint32_t n, float eps)
{
    double ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) ss += (double)x[i] * (double)x[i];
    double inv = 1.0 / sqrt(ss / (double)n + (double)eps);
    for (uint32_t i = 0; i < n; ++i) out[i] = (float)((double)x[i] * inv * (double)w[i]);
}

static void oracle_rope(float *v, uint32_t rope_dim, uint32_t pos, float theta, int neox)
{
    uint32_t half = rope_dim / 2u;
    for (uint32_t i = 0; i < half; ++i)
    {
        float freq = 1.0f / powf(theta, (float)(2u * i) / (float)rope_dim);
        float ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        if (neox)
        {
            float x0 = v[i], x1 = v[i + half];
            v[i]        = x0 * c - x1 * s;
            v[i + half] = x0 * s + x1 * c;
        }
        else
        {
            float x0 = v[2u * i], x1 = v[2u * i + 1u];
            v[2u * i]      = x0 * c - x1 * s;
            v[2u * i + 1u] = x0 * s + x1 * c;
        }
    }
}

static const float *oracle_vec_ptr(const AsiV2Cartridge *cart, const char *name)
{
    const AsiV2TensorEntry *t = asi_v2_find_tensor(cart, name);
    return t ? (const float *)(cart->weights_data + t->data_offset) : NULL;
}

static int oracle_init(NaiveOracle *o, const char *asi_path, uint32_t max_ctx)
{
    memset(o, 0, sizeof(*o));
    char err[256] = {0};
    if (asi_v2_open(asi_path, &o->cart, err, sizeof(err)) != 0) return -1;
    o->max_ctx = max_ctx;
    uint32_t n_kv = o->cart.config.n_kv_heads ? o->cart.config.n_kv_heads : o->cart.config.n_heads;
    uint32_t hd = o->cart.config.head_dim ? o->cart.config.head_dim : (o->cart.config.hidden_size / o->cart.config.n_heads);
    size_t kv_elems = (size_t)max_ctx * n_kv * hd;
    o->k_cache = (uint16_t **)calloc(o->cart.config.n_layers, sizeof(uint16_t *));
    o->v_cache = (uint16_t **)calloc(o->cart.config.n_layers, sizeof(uint16_t *));
    for (uint32_t l = 0; l < o->cart.config.n_layers; ++l)
    {
        o->k_cache[l] = (uint16_t *)calloc(kv_elems, sizeof(uint16_t));
        o->v_cache[l] = (uint16_t *)calloc(kv_elems, sizeof(uint16_t));
    }
    return 0;
}

static void oracle_free(NaiveOracle *o)
{
    if (o->k_cache && o->v_cache)
    {
        for (uint32_t l = 0; l < o->cart.config.n_layers; ++l)
        {
            free(o->k_cache[l]);
            free(o->v_cache[l]);
        }
    }
    free(o->k_cache);
    free(o->v_cache);
    asi_v2_close(&o->cart);
}

static void oracle_step(NaiveOracle *o, int32_t token_id, uint32_t pos, float *out_logits)
{
    const AsiV2Cartridge *cart = &o->cart;
    const AsiV2ModelConfig *c = &cart->config;
    uint32_t H = c->hidden_size;
    uint32_t I = c->intermediate_size;
    uint32_t n_heads = c->n_heads;
    uint32_t n_kv = c->n_kv_heads ? c->n_kv_heads : n_heads;
    uint32_t hd = c->head_dim ? c->head_dim : (H / n_heads);
    uint32_t q_dim = n_heads * hd;
    uint32_t kv_dim = n_kv * hd;
    uint32_t n_rep = n_heads / n_kv;
    uint32_t rdim = c->rope_dim ? c->rope_dim : hd;
    float theta = c->rope_theta > 0.0f ? c->rope_theta : 10000.0f;
    float eps = c->rms_norm_eps > 0.0f ? c->rms_norm_eps : 1e-6f;
    int neox = (c->arch_id != ASI_ARCH_DENSE_LLAMA);
    int geglu = (c->arch_id == ASI_ARCH_DENSE_GEMMA);
    float es = (c->embed_scale > 0.0f) ? c->embed_scale : (geglu ? sqrtf((float)H) : 1.0f);

    float *x = (float *)calloc(H, sizeof(float));
    float *xn = (float *)calloc(H, sizeof(float));
    float *q = (float *)calloc(q_dim, sizeof(float));
    float *k = (float *)calloc(kv_dim, sizeof(float));
    float *v = (float *)calloc(kv_dim, sizeof(float));
    float *ao = (float *)calloc(q_dim, sizeof(float));
    float *po = (float *)calloc(H, sizeof(float));
    float *fg = (float *)calloc(I, sizeof(float));
    float *fu = (float *)calloc(I, sizeof(float));
    double *scores = (double *)calloc(pos + 1u, sizeof(double));

    const AsiV2TensorEntry *emb = asi_v2_find_tensor(cart, "token_embd.weight");
    oracle_dequant_row(cart, emb, (uint32_t)token_id, x);
    if (es != 1.0f) for (uint32_t i = 0; i < H; ++i) x[i] *= es;

    char nm[64];
    for (uint32_t l = 0; l < c->n_layers; ++l)
    {
        snprintf(nm, sizeof(nm), "blk.%u.attn_norm.weight", l);
        oracle_rmsnorm(xn, x, oracle_vec_ptr(cart, nm), H, eps);

        snprintf(nm, sizeof(nm), "blk.%u.attn_q.weight", l);
        const AsiV2TensorEntry *wq = asi_v2_find_tensor(cart, nm);
        snprintf(nm, sizeof(nm), "blk.%u.attn_k.weight", l);
        const AsiV2TensorEntry *wk = asi_v2_find_tensor(cart, nm);
        snprintf(nm, sizeof(nm), "blk.%u.attn_v.weight", l);
        const AsiV2TensorEntry *wv = asi_v2_find_tensor(cart, nm);
        snprintf(nm, sizeof(nm), "blk.%u.attn_q.bias", l);
        const float *bq = oracle_vec_ptr(cart, nm);
        snprintf(nm, sizeof(nm), "blk.%u.attn_k.bias", l);
        const float *bk = oracle_vec_ptr(cart, nm);
        snprintf(nm, sizeof(nm), "blk.%u.attn_v.bias", l);
        const float *bv = oracle_vec_ptr(cart, nm);

        oracle_matvec(cart, wq, xn, q, bq);
        oracle_matvec(cart, wk, xn, k, bk);
        oracle_matvec(cart, wv, xn, v, bv);

        snprintf(nm, sizeof(nm), "blk.%u.attn_q_norm.weight", l);
        const float *qnw = oracle_vec_ptr(cart, nm);
        snprintf(nm, sizeof(nm), "blk.%u.attn_k_norm.weight", l);
        const float *knw = oracle_vec_ptr(cart, nm);

        for (uint32_t h = 0; h < n_heads; ++h)
        {
            float *qh = q + (size_t)h * hd;
            if (qnw) oracle_rmsnorm(qh, qh, qnw, hd, eps);
            oracle_rope(qh, rdim, pos, theta, neox);
        }
        for (uint32_t h = 0; h < n_kv; ++h)
        {
            float *kh = k + (size_t)h * hd;
            if (knw) oracle_rmsnorm(kh, kh, knw, hd, eps);
            oracle_rope(kh, rdim, pos, theta, neox);
        }

        uint16_t *kc = o->k_cache[l] + (size_t)pos * kv_dim;
        uint16_t *vc = o->v_cache[l] + (size_t)pos * kv_dim;
        for (uint32_t i = 0; i < kv_dim; ++i)
        {
            kc[i] = ref_fp32_to_fp16(k[i]);
            vc[i] = ref_fp32_to_fp16(v[i]);
        }

        double scale = 1.0 / sqrt((double)hd);
        for (uint32_t h = 0; h < n_heads; ++h)
        {
            uint32_t kvh = h / n_rep;
            const float *qh = q + (size_t)h * hd;
            double max_s = -1e30;
            for (uint32_t p = 0; p <= pos; ++p)
            {
                const uint16_t *kp = o->k_cache[l] + (size_t)p * kv_dim + (size_t)kvh * hd;
                double s = 0.0;
                for (uint32_t d = 0; d < hd; ++d) s += (double)qh[d] * (double)ref_fp16_to_fp32(kp[d]);
                s *= scale;
                scores[p] = s;
                if (s > max_s) max_s = s;
            }
            double sum_e = 0.0;
            for (uint32_t p = 0; p <= pos; ++p)
            {
                scores[p] = exp(scores[p] - max_s);
                sum_e += scores[p];
            }
            float *oh = ao + (size_t)h * hd;
            for (uint32_t d = 0; d < hd; ++d)
            {
                double acc = 0.0;
                for (uint32_t p = 0; p <= pos; ++p)
                {
                    const uint16_t *vp = o->v_cache[l] + (size_t)p * kv_dim + (size_t)kvh * hd;
                    acc += (scores[p] / sum_e) * (double)ref_fp16_to_fp32(vp[d]);
                }
                oh[d] = (float)acc;
            }
        }

        snprintf(nm, sizeof(nm), "blk.%u.attn_output.weight", l);
        oracle_matvec(cart, asi_v2_find_tensor(cart, nm), ao, po, NULL);
        snprintf(nm, sizeof(nm), "blk.%u.post_attention_norm.weight", l);
        const float *apn = oracle_vec_ptr(cart, nm);
        if (apn) oracle_rmsnorm(po, po, apn, H, eps);
        for (uint32_t i = 0; i < H; ++i) x[i] += po[i];

        snprintf(nm, sizeof(nm), "blk.%u.ffn_norm.weight", l);
        oracle_rmsnorm(xn, x, oracle_vec_ptr(cart, nm), H, eps);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate.weight", l);
        oracle_matvec(cart, asi_v2_find_tensor(cart, nm), xn, fg, NULL);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_up.weight", l);
        oracle_matvec(cart, asi_v2_find_tensor(cart, nm), xn, fu, NULL);

        for (uint32_t i = 0; i < I; ++i)
        {
            double g = (double)fg[i];
            double act = geglu
                ? 0.5 * g * (1.0 + tanh(0.79788456080286535588 * g * (1.0 + 0.044715 * g * g)))
                : (g / (1.0 + exp(-g)));
            fg[i] = (float)(act * (double)fu[i]);
        }
        snprintf(nm, sizeof(nm), "blk.%u.ffn_down.weight", l);
        oracle_matvec(cart, asi_v2_find_tensor(cart, nm), fg, po, NULL);
        snprintf(nm, sizeof(nm), "blk.%u.post_ffw_norm.weight", l);
        const float *fpn = oracle_vec_ptr(cart, nm);
        if (fpn) oracle_rmsnorm(po, po, fpn, H, eps);
        for (uint32_t i = 0; i < H; ++i) x[i] += po[i];
    }

    oracle_rmsnorm(xn, x, oracle_vec_ptr(cart, "output_norm.weight"), H, eps);
    const AsiV2TensorEntry *lm = asi_v2_find_tensor(cart, "output.weight");
    if (!lm) lm = emb;
    oracle_matvec(cart, lm, xn, out_logits, NULL);

    free(x); free(xn); free(q); free(k); free(v);
    free(ao); free(po); free(fg); free(fu); free(scores);
}

/* ── Metric Helpers ── */

static float compute_rel_l2(const float *a, const float *b, uint32_t n)
{
    double diff = 0.0, norm = 0.0;
    for (uint32_t i = 0; i < n; ++i)
    {
        double d = (double)a[i] - (double)b[i];
        diff += d * d;
        norm += (double)b[i] * (double)b[i];
    }
    return (float)sqrt(diff / (norm + 1e-18));
}

static float compute_max_abs_diff(const float *a, const float *b, uint32_t n)
{
    float mx = 0.0f;
    for (uint32_t i = 0; i < n; ++i)
    {
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static int32_t argmax_f32(const float *v, uint32_t n)
{
    uint32_t best = 0;
    float bv = v[0];
    for (uint32_t i = 1; i < n; ++i)
    {
        if (v[i] > bv) { bv = v[i]; best = i; }
    }
    return (int32_t)best;
}

static int corrupt_file_copy(const char *src_path, const char *dst_path,
                             size_t flip_offset, int truncate_tail, int append_byte)
{
    FILE *fi = fopen(src_path, "rb");
    if (!fi) return -1;
    if (fseek(fi, 0, SEEK_END) != 0) { fclose(fi); return -1; }
    long sz_l = ftell(fi);
    if (sz_l <= 0) { fclose(fi); return -1; }
    size_t sz = (size_t)sz_l;
    rewind(fi);
    uint8_t *buf = (uint8_t *)malloc(sz + 1u);
    if (!buf) { fclose(fi); return -1; }
    if (fread(buf, 1, sz, fi) != sz) { free(buf); fclose(fi); return -1; }
    fclose(fi);

    if (flip_offset < sz) buf[flip_offset] ^= 0x5Au;
    size_t out_sz = sz;
    if (truncate_tail > 0 && (size_t)truncate_tail < sz) out_sz = sz - (size_t)truncate_tail;
    if (append_byte) buf[out_sz++] = 0xAAu;

    FILE *fo = fopen(dst_path, "wb");
    if (!fo) { free(buf); return -1; }
    int rc = (fwrite(buf, 1, out_sz, fo) == out_sz) ? 0 : -1;
    fclose(fo);
    free(buf);
    return rc;
}

/* ── Test Suites ── */

static int run_suite_for_model(const char *label,
                               const char *f32_path,
                               const char *q_path,
                               const char *other_path)
{
    char err[256] = {0};
    printf("\n=== Suite: %s ===\n", label);

    /* 1. FP32-Ref vs Independent Pure-C Naive Oracle on both F32 & Q4_K/Q6_K cartridges */
    const char *ref_paths[2] = {f32_path, q_path};
    const char *ref_tags[2] = {"F32", "Q4K/Q6K"};
    for (int m = 0; m < 2; ++m)
    {
        int rc1 = 1;
        NaiveOracle oracle;
        memset(&oracle, 0, sizeof(oracle));
        LilaAsiModel *model = NULL;
        LilaAsiSession *sess = NULL;
        float *l_eng = NULL, *l_ref = NULL;

        TEST_GOTO(oracle_init(&oracle, ref_paths[m], 64) == 0, cleanup1, "oracle_init failed");
        uint32_t V = oracle.cart.config.vocab_size;

        setenv("LILA_ASI_FP32_REF", "1", 1);
        model = lila_asi_open(ref_paths[m], err, sizeof(err));
        TEST_GOTO(model != NULL, cleanup1, "lila_asi_open(%s): %s", ref_paths[m], err);
        sess = lila_asi_session_create(model, 64, 2, err, sizeof(err));
        TEST_GOTO(sess != NULL, cleanup1, "session_create: %s", err);

        l_eng = (float *)calloc(V, sizeof(float));
        l_ref = (float *)calloc(V, sizeof(float));
        TEST_GOTO(l_eng && l_ref, cleanup1, "oom");
        const int32_t prompt[6] = {1, 7 % (int32_t)V, 19 % (int32_t)V, 3 % (int32_t)V, 11 % (int32_t)V, 5 % (int32_t)V};
        float max_rel_l2 = 0.0f;
        int32_t tok = prompt[0];
        int argmax_ok = 0;
        const uint32_t total_steps = 12;
        for (uint32_t pos = 0; pos < total_steps; ++pos)
        {
            if (pos < 6u) tok = prompt[pos];
            TEST_GOTO(lila_asi_eval_token(sess, tok, pos, l_eng) == 0, cleanup1, "eval_token failed");
            oracle_step(&oracle, tok, pos, l_ref);
            float rl2 = compute_rel_l2(l_eng, l_ref, V);
            if (rl2 > max_rel_l2) max_rel_l2 = rl2;
            int32_t ae = argmax_f32(l_eng, V);
            int32_t ar = argmax_f32(l_ref, V);
            if (ae == ar) argmax_ok++;
            TEST_GOTO(rl2 < 1e-5f && ae == ar, cleanup1,
                      "%s %s pos=%u rel_l2=%.8g ae=%d ar=%d",
                      label, ref_tags[m], pos, rl2, ae, ar);
            tok = ae;
        }
        printf("  [PASS] FP32-Ref vs Naive Oracle (%s): steps=%u argmax=%d/%u max_rel_l2=%.2e\n",
               ref_tags[m], total_steps, argmax_ok, total_steps, max_rel_l2);
        rc1 = 0;
    cleanup1:
        free(l_eng); free(l_ref);
        lila_asi_session_free(sess);
        lila_asi_close(model);
        oracle_free(&oracle);
        if (rc1 != 0) return 1;
    }

    /* 2. Quantized Q4_K/Q6_K Q8_K fast path vs FP32-Ref */
    {
        int rc2 = 1;
        LilaAsiModel *model = lila_asi_open(q_path, err, sizeof(err));
        LilaAsiSession *s_fp32 = NULL, *s_q8k = NULL;
        float *lf = NULL, *lq = NULL;
        TEST_GOTO(model != NULL, cleanup2, "lila_asi_open(q): %s", err);
        AsiV2ModelConfig cfg;
        TEST_GOTO(lila_asi_model_info(model, &cfg) == 0, cleanup2, "model_info failed");
        uint32_t V = cfg.vocab_size;

        setenv("LILA_ASI_FP32_REF", "1", 1);
        s_fp32 = lila_asi_session_create(model, 64, 2, err, sizeof(err));
        setenv("LILA_ASI_FP32_REF", "0", 1);
        s_q8k  = lila_asi_session_create(model, 64, 2, err, sizeof(err));
        TEST_GOTO(s_fp32 && s_q8k, cleanup2, "session_create failed");

        lf = (float *)calloc(V, sizeof(float));
        lq = (float *)calloc(V, sizeof(float));
        TEST_GOTO(lf && lq, cleanup2, "oom");
        float max_rl2 = 0.0f;
        int32_t toks[6] = {2 % (int32_t)V, 13 % (int32_t)V, 29 % (int32_t)V, 4 % (int32_t)V, 9 % (int32_t)V, 17 % (int32_t)V};
        for (uint32_t pos = 0; pos < 6u; ++pos)
        {
            TEST_GOTO(lila_asi_eval_token(s_fp32, toks[pos], pos, lf) == 0, cleanup2, "eval fp32 failed");
            TEST_GOTO(lila_asi_eval_token(s_q8k,  toks[pos], pos, lq) == 0, cleanup2, "eval q8k failed");
            float rl2 = compute_rel_l2(lq, lf, V);
            if (rl2 > max_rl2) max_rl2 = rl2;
            TEST_GOTO(rl2 < 0.02f, cleanup2, "%s Q8_K vs FP32-Ref pos=%u rel_l2=%.6f >= 0.02", label, pos, rl2);
        }
        printf("  [PASS] Quantized Q4_K/Q6_K Q8_K vs FP32-Ref: max_rel_l2=%.6f (< 0.02)\n", max_rl2);
        rc2 = 0;
    cleanup2:
        free(lf); free(lq);
        lila_asi_session_free(s_fp32);
        lila_asi_session_free(s_q8k);
        lila_asi_close(model);
        if (rc2 != 0) return 1;
    }

    /* 3 & 4. Batch vs Token-by-Token Parity + 1T vs 2T Multi-Thread Determinism (B=18 exercises >=16 tile!) */
    {
        int rc34 = 1;
        setenv("LILA_ASI_FP32_REF", "0", 1);
        LilaAsiModel *model = lila_asi_open(q_path, err, sizeof(err));
        LilaAsiSession *s_tok_1t = NULL, *s_tok_2t = NULL, *s_bat_1t = NULL, *s_bat_2t = NULL;
        float *lt1 = NULL, *lt2 = NULL, *lb1 = NULL, *lb2 = NULL;
        TEST_GOTO(model != NULL, cleanup34, "open failed");
        AsiV2ModelConfig cfg;
        lila_asi_model_info(model, &cfg);
        uint32_t V = cfg.vocab_size;

        s_tok_1t = lila_asi_session_create(model, 64, 1, err, sizeof(err));
        s_tok_2t = lila_asi_session_create(model, 64, 2, err, sizeof(err));
        s_bat_1t = lila_asi_session_create(model, 64, 1, err, sizeof(err));
        s_bat_2t = lila_asi_session_create(model, 64, 2, err, sizeof(err));
        TEST_GOTO(s_tok_1t && s_tok_2t && s_bat_1t && s_bat_2t, cleanup34, "session create failed");

        const uint32_t B = 18;
        int32_t batch[18];
        for (uint32_t i = 0; i < B; ++i) batch[i] = (int32_t)((i * 7u + 3u) % V);

        lt1 = (float *)calloc(V, sizeof(float));
        lt2 = (float *)calloc(V, sizeof(float));
        lb1 = (float *)calloc(V, sizeof(float));
        lb2 = (float *)calloc(V, sizeof(float));
        TEST_GOTO(lt1 && lt2 && lb1 && lb2, cleanup34, "oom");

        for (uint32_t p = 0; p < B; ++p)
        {
            TEST_GOTO(lila_asi_eval_token(s_tok_1t, batch[p], p, lt1) == 0, cleanup34, "tok 1t failed");
            TEST_GOTO(lila_asi_eval_token(s_tok_2t, batch[p], p, lt2) == 0, cleanup34, "tok 2t failed");
            TEST_GOTO(memcmp(lt1, lt2, (size_t)V * sizeof(float)) == 0, cleanup34,
                      "%s 1T vs 2T token mismatch at p=%u", label, p);
        }
        TEST_GOTO(lila_asi_eval_batch(s_bat_1t, batch, B, 0, lb1) == 0, cleanup34, "batch 1t failed");
        TEST_GOTO(lila_asi_eval_batch(s_bat_2t, batch, B, 0, lb2) == 0, cleanup34, "batch 2t failed");
        TEST_GOTO(memcmp(lb1, lb2, (size_t)V * sizeof(float)) == 0, cleanup34, "%s 1T vs 2T batch mismatch", label);

        float diff_bat_tok = compute_max_abs_diff(lb2, lt2, V);
        TEST_GOTO(diff_bat_tok < 1e-5f, cleanup34, "%s batch vs token max_abs_diff=%.8g >= 1e-5", label, diff_bat_tok);

        /* Verify 6 subsequent generated tokens match across token-by-token, batch, 1T, 2T */
        int32_t gen_cur = argmax_f32(lt2, V);
        float max_gen_diff = diff_bat_tok;
        for (uint32_t g = 0; g < 6u; ++g)
        {
            uint32_t pos = B + g;
            TEST_GOTO(lila_asi_eval_token(s_tok_1t, gen_cur, pos, lt1) == 0, cleanup34, "gen t1 failed");
            TEST_GOTO(lila_asi_eval_token(s_tok_2t, gen_cur, pos, lt2) == 0, cleanup34, "gen t2 failed");
            TEST_GOTO(lila_asi_eval_token(s_bat_2t, gen_cur, pos, lb2) == 0, cleanup34, "gen b2 failed");
            TEST_GOTO(memcmp(lt1, lt2, (size_t)V * sizeof(float)) == 0, cleanup34, "%s 1T vs 2T gen mismatch", label);
            float gd = compute_max_abs_diff(lb2, lt2, V);
            if (gd > max_gen_diff) max_gen_diff = gd;
            TEST_GOTO(gd < 1e-5f, cleanup34, "%s post-batch gen diff=%.8g", label, gd);
            int32_t a1 = argmax_f32(lt2, V);
            int32_t a2 = argmax_f32(lb2, V);
            TEST_GOTO(a1 == a2, cleanup34, "%s post-batch gen token mismatch %d != %d", label, a1, a2);
            gen_cur = a1;
        }
        printf("  [PASS] Batch(B=%u)+Gen vs Token-by-Token: max_abs_diff=%.2e (< 1e-5) | 1T vs 2T: bit-identical (memcmp=0)\n",
               B, max_gen_diff);
        rc34 = 0;
    cleanup34:
        free(lt1); free(lt2); free(lb1); free(lb2);
        lila_asi_session_free(s_tok_1t);
        lila_asi_session_free(s_tok_2t);
        lila_asi_session_free(s_bat_1t);
        lila_asi_session_free(s_bat_2t);
        lila_asi_close(model);
        if (rc34 != 0) return 1;
    }

    /* 5. ASIPFX02 RAM & Disk Prefix Snapshot Parity + Tamper Rejection */
    {
        int rc5 = 1;
        setenv("LILA_ASI_FP32_REF", "0", 1);
        LilaAsiModel *model = lila_asi_open(q_path, err, sizeof(err));
        LilaAsiSession *s_ref = NULL, *s_ram = NULL, *s_disk = NULL;
        LilaAsiModel *om = NULL;
        LilaAsiSession *os = NULL;
        float *l_clean = NULL, *l_ram = NULL, *l_disk = NULL;
        const char *pfx_file = "/tmp/test_dense_prefix.asip";
        const char *bad_file = "/tmp/test_dense_prefix_bad.asip";

        TEST_GOTO(model != NULL, cleanup5, "open failed");
        AsiV2ModelConfig cfg;
        lila_asi_model_info(model, &cfg);
        uint32_t V = cfg.vocab_size;

        s_ref  = lila_asi_session_create(model, 64, 2, err, sizeof(err));
        s_ram  = lila_asi_session_create(model, 64, 2, err, sizeof(err));
        s_disk = lila_asi_session_create(model, 64, 2, err, sizeof(err));
        TEST_GOTO(s_ref && s_ram && s_disk, cleanup5, "session create failed");

        const int32_t prefix[5] = {1, 8 % (int32_t)V, 15 % (int32_t)V, 3 % (int32_t)V, 21 % (int32_t)V};
        const int32_t suffix[4] = {4 % (int32_t)V, 17 % (int32_t)V, 6 % (int32_t)V, 12 % (int32_t)V};
        const int32_t junk[5]   = {9 % (int32_t)V, 2 % (int32_t)V, 19 % (int32_t)V, 11 % (int32_t)V, 0};

        l_clean = (float *)calloc(V, sizeof(float));
        l_ram   = (float *)calloc(V, sizeof(float));
        l_disk  = (float *)calloc(V, sizeof(float));
        TEST_GOTO(l_clean && l_ram && l_disk, cleanup5, "oom");

        /* Clean full run on s_ref */
        TEST_GOTO(lila_asi_eval_batch(s_ref, prefix, 5, 0, l_clean) == 0, cleanup5, "clean prefix failed");
        for (uint32_t k = 0; k < 4u; ++k)
            TEST_GOTO(lila_asi_eval_token(s_ref, suffix[k], 5u + k, l_clean) == 0, cleanup5, "clean suffix failed");

        /* Snapshot prefix to RAM + disk on s_ram, pollute KV cache, restore RAM, eval suffix */
        TEST_GOTO(lila_asi_eval_batch(s_ram, prefix, 5, 0, l_ram) == 0, cleanup5, "ram prefix failed");
        TEST_GOTO(lila_asi_session_save_prefix(s_ram, 5) == 0, cleanup5, "save_prefix failed");

        uint8_t key[32];
        for (size_t i = 0; i < 32; ++i) key[i] = (uint8_t)(0x41u + i * 5u);
        TEST_GOTO(lila_asi_session_save_prefix_file(s_ram, key, pfx_file) == 0, cleanup5, "save_prefix_file failed");

        for (uint32_t k = 0; k < 5u; ++k)
            TEST_GOTO(lila_asi_eval_token(s_ram, junk[k], 5u + k, l_ram) == 0, cleanup5, "junk eval failed");

        uint32_t rn = 0;
        TEST_GOTO(lila_asi_session_restore_prefix(s_ram, &rn) == 0 && rn == 5u, cleanup5, "restore_prefix failed");
        for (uint32_t k = 0; k < 4u; ++k)
            TEST_GOTO(lila_asi_eval_token(s_ram, suffix[k], 5u + k, l_ram) == 0, cleanup5, "ram suffix failed");
        TEST_GOTO(memcmp(l_clean, l_ram, (size_t)V * sizeof(float)) == 0, cleanup5,
                  "%s RAM prefix restore mismatch", label);

        /* Load disk snapshot into fresh session s_disk, eval suffix, verify bit-identical */
        uint32_t dn = 0;
        TEST_GOTO(lila_asi_session_load_prefix_file(s_disk, key, pfx_file, &dn) == 0 && dn == 5u,
                  cleanup5, "load_prefix_file failed");
        for (uint32_t k = 0; k < 4u; ++k)
            TEST_GOTO(lila_asi_eval_token(s_disk, suffix[k], 5u + k, l_disk) == 0, cleanup5, "disk suffix failed");
        TEST_GOTO(memcmp(l_clean, l_disk, (size_t)V * sizeof(float)) == 0, cleanup5,
                  "%s Disk prefix load mismatch", label);

        /* Negative tamper checks on .asip */
        uint8_t wrong_key[32];
        memcpy(wrong_key, key, 32);
        wrong_key[3] ^= 1u;
        TEST_GOTO(lila_asi_session_load_prefix_file(s_disk, wrong_key, pfx_file, &dn) != 0,
                  cleanup5, "wrong key_hash accepted");
        size_t flip_offs[3] = {0u, 72u, 200u};
        for (int k = 0; k < 3; ++k)
        {
            TEST_GOTO(corrupt_file_copy(pfx_file, bad_file, flip_offs[k], 0, 0) == 0, cleanup5, "corrupt copy failed");
            TEST_GOTO(lila_asi_session_load_prefix_file(s_disk, key, bad_file, &dn) != 0,
                      cleanup5, "tampered byte at %zu accepted", flip_offs[k]);
        }
        TEST_GOTO(corrupt_file_copy(pfx_file, bad_file, (size_t)-1, 8, 0) == 0, cleanup5, "trunc copy failed");
        TEST_GOTO(lila_asi_session_load_prefix_file(s_disk, key, bad_file, &dn) != 0, cleanup5, "truncated file accepted");
        TEST_GOTO(corrupt_file_copy(pfx_file, bad_file, (size_t)-1, 0, 1) == 0, cleanup5, "append copy failed");
        TEST_GOTO(lila_asi_session_load_prefix_file(s_disk, key, bad_file, &dn) != 0, cleanup5, "trailing file accepted");

        if (other_path)
        {
            om = lila_asi_open(other_path, err, sizeof(err));
            TEST_GOTO(om != NULL, cleanup5, "open other failed");
            os = lila_asi_session_create(om, 64, 1, err, sizeof(err));
            TEST_GOTO(os != NULL, cleanup5, "other session failed");
            TEST_GOTO(lila_asi_session_load_prefix_file(os, key, pfx_file, &dn) != 0,
                      cleanup5, "cross-model prefix accepted");
        }

        printf("  [PASS] ASIPFX02 RAM + Disk Prefix Snapshot Parity: memcmp=0 (bit-identical) + tamper checks passed\n");
        rc5 = 0;
    cleanup5:
        unlink(bad_file);
        unlink(pfx_file);
        lila_asi_session_free(os);
        lila_asi_close(om);
        free(l_clean); free(l_ram); free(l_disk);
        lila_asi_session_free(s_ref);
        lila_asi_session_free(s_ram);
        lila_asi_session_free(s_disk);
        lila_asi_close(model);
        if (rc5 != 0) return 1;
    }

    return 0;
}

typedef struct {
    const AsiV2Cartridge *cart;
    const AsiV2TensorEntry *seen_tensor;
    int calls;
} TestLmHeadCtx;

static int test_lm_head_hook_cb(void *user_ctx,
                                const AsiV2TensorEntry *lm_head,
                                const float *x_norm,
                                float *out_logits)
{
    TestLmHeadCtx *ctx = (TestLmHeadCtx *)user_ctx;
    ctx->seen_tensor = lm_head;
    ctx->calls++;
    uint32_t H = (uint32_t)lm_head->shape[0];
    uint32_t V = (uint32_t)lm_head->shape[1];
    const float *w = (const float *)(ctx->cart->weights_data + lm_head->data_offset);
    for (uint32_t r = 0; r < V; ++r)
    {
        float acc = 0.0f;
        for (uint32_t c = 0; c < H; ++c) acc += w[(size_t)r * H + c] * x_norm[c];
        out_logits[r] = acc;
    }
    return 0;
}

static int test_lm_head_hook_and_context_len(const char *f32_path)
{
    printf("\n=== Suite: Exp E03 lm_head Hook & context_len ===\n");
    int rc = 1;
    AsiV2Cartridge cart;
    memset(&cart, 0, sizeof(cart));
    char err[256] = {0};
    const AsiArchHandler *h = NULL;
    AsiArchSession *s_def = NULL;
    AsiArchSession *s_hook = NULL;
    float *ld = NULL, *lh = NULL;

    TEST_GOTO(asi_v2_open(f32_path, &cart, err, sizeof(err)) == 0, cleanup, "asi_v2_open failed: %s", err);
    h = asi_arch_find(cart.header.arch_id);
    TEST_GOTO(h != NULL && h->init_session != NULL, cleanup, "handler missing");

    TEST_GOTO(h->init_session(&cart, 64, 1, &s_def, err, sizeof(err)) == 0, cleanup, "init s_def failed");
    TEST_GOTO(h->init_session(&cart, 64, 1, &s_hook, err, sizeof(err)) == 0, cleanup, "init s_hook failed");
    TEST_GOTO(asi_dense_session_context_len(s_hook) == 0u, cleanup, "initial context_len != 0");
    TEST_GOTO(asi_dense_get_lm_head_tensor(s_hook) != NULL, cleanup, "lm_head tensor NULL");
    TEST_GOTO(asi_dense_get_output_norm_f32(s_hook) != NULL, cleanup, "output_norm NULL");

    TestLmHeadCtx hctx = {&cart, NULL, 0};
    TEST_GOTO(asi_dense_set_lm_head_hook(s_hook, test_lm_head_hook_cb, &hctx) == 0, cleanup, "set hook failed");

    uint32_t V = cart.config.vocab_size;
    ld = (float *)calloc(V, sizeof(float));
    lh = (float *)calloc(V, sizeof(float));
    TEST_GOTO(ld && lh, cleanup, "oom");
    int32_t prompt[3] = {1, 4, 9};
    TEST_GOTO(h->forward_batch(s_def, prompt, 3, 0, ld) == 0, cleanup, "batch def failed");
    TEST_GOTO(h->forward_batch(s_hook, prompt, 3, 0, lh) == 0, cleanup, "batch hook failed");
    TEST_GOTO(hctx.calls == 1 && hctx.seen_tensor == asi_dense_get_lm_head_tensor(s_hook),
              cleanup, "hook not invoked on batch");
    TEST_GOTO(asi_dense_session_context_len(s_hook) == 3u, cleanup, "context_len after batch != 3");

    float rl2 = compute_rel_l2(lh, ld, V);
    TEST_GOTO(rl2 < 1e-5f, cleanup, "hook logits mismatch rel_l2=%.8g", rl2);

    TEST_GOTO(h->save_prefix(s_hook, 3) == 0, cleanup, "save_prefix failed");
    TEST_GOTO(h->forward_token(s_hook, 7, 3, lh) == 0, cleanup, "eval_token failed");
    TEST_GOTO(hctx.calls == 2 && asi_dense_session_context_len(s_hook) == 4u, cleanup, "context_len != 4");
    uint32_t rn = 0;
    TEST_GOTO(h->restore_prefix(s_hook, &rn) == 0 && rn == 3u, cleanup, "restore_prefix failed");
    TEST_GOTO(asi_dense_session_context_len(s_hook) == 3u, cleanup, "context_len after restore != 3");
    h->reset_state(s_hook);
    TEST_GOTO(asi_dense_session_context_len(s_hook) == 0u, cleanup, "context_len after reset != 0");

    printf("  [PASS] Exp E03 lm_head hook invoked (calls=%d, rel_l2=%.2e) & context_len lifecycle verified\n",
           hctx.calls, rl2);
    rc = 0;
cleanup:
    free(ld); free(lh);
    if (h && s_def) h->free_session(s_def);
    if (h && s_hook) h->free_session(s_hook);
    asi_v2_close(&cart);
    return rc;
}

int main(void)
{
    const char *llama_f32  = "/tmp/test_dense_llama_f32.asi";
    const char *llama_q    = "/tmp/test_dense_llama_q.asi";
    const char *qwen3_f32  = "/tmp/test_dense_qwen3_f32.asi";
    const char *qwen3_q    = "/tmp/test_dense_qwen3_q.asi";
    const char *qwen2_f32  = "/tmp/test_dense_qwen2_f32.asi";
    const char *qwen2_q    = "/tmp/test_dense_qwen2_q.asi";
    const char *gemma_f32  = "/tmp/test_dense_gemma_f32.asi";
    const char *gemma_q    = "/tmp/test_dense_gemma_q.asi";

    /* 1. Llama-style dense model: no QKV bias, no Q/K norm, untied output.weight, NORM RoPE */
    DenseSynthSpec sp_llama = {
        .arch_id = ASI_ARCH_DENSE_LLAMA,
        .n_layers = 2, .hidden_size = 256, .intermediate_size = 512,
        .n_heads = 4, .n_kv_heads = 2, .head_dim = 64, .vocab_size = 48,
        .max_seq_len = 64, .rope_dim = 64, .rope_theta = 10000.0f,
        .rms_norm_eps = 1e-6f, .embed_scale = 1.0f,
        .with_qkv_bias = 0, .with_qk_norm = 0, .tied_lm_head = 0, .with_post_norms = 0,
        .mat_quant = 0u, .emb_quant = 0u, .seed = 101u, .id_salt = 1u,
    };
    TEST_ASSERT(write_synth_dense_asi(llama_f32, &sp_llama) == 0, "write llama f32 failed");
    sp_llama.mat_quant = 12u; sp_llama.emb_quant = 14u; sp_llama.id_salt = 2u;
    TEST_ASSERT(write_synth_dense_asi(llama_q, &sp_llama) == 0, "write llama q failed");

    /* 2. Qwen3-style dense model: QKV bias + Q/K RMSNorm + head_dim*n_heads != hidden + tied output.weight + NeoX RoPE */
    DenseSynthSpec sp_qwen3 = {
        .arch_id = ASI_ARCH_DENSE_QWEN3,
        .n_layers = 2, .hidden_size = 256, .intermediate_size = 512,
        .n_heads = 8, .n_kv_heads = 2, .head_dim = 64, .vocab_size = 48, /* q_dim=512 != H=256 */
        .max_seq_len = 64, .rope_dim = 64, .rope_theta = 1000000.0f,
        .rms_norm_eps = 1e-6f, .embed_scale = 1.0f,
        .with_qkv_bias = 1, .with_qk_norm = 1, .tied_lm_head = 1, .with_post_norms = 0,
        .mat_quant = 0u, .emb_quant = 0u, .seed = 205u, .id_salt = 3u,
    };
    TEST_ASSERT(write_synth_dense_asi(qwen3_f32, &sp_qwen3) == 0, "write qwen3 f32 failed");
    sp_qwen3.mat_quant = 12u; sp_qwen3.emb_quant = 14u; sp_qwen3.id_salt = 4u;
    TEST_ASSERT(write_synth_dense_asi(qwen3_q, &sp_qwen3) == 0, "write qwen3 q failed");

    /* 3. Qwen2-style dense model: QKV bias, no Q/K norm, untied output.weight */
    DenseSynthSpec sp_qwen2 = {
        .arch_id = ASI_ARCH_DENSE_QWEN2,
        .n_layers = 2, .hidden_size = 256, .intermediate_size = 512,
        .n_heads = 4, .n_kv_heads = 2, .head_dim = 64, .vocab_size = 48,
        .max_seq_len = 64, .rope_dim = 64, .rope_theta = 1000000.0f,
        .rms_norm_eps = 1e-6f, .embed_scale = 1.0f,
        .with_qkv_bias = 1, .with_qk_norm = 0, .tied_lm_head = 0, .with_post_norms = 0,
        .mat_quant = 0u, .emb_quant = 0u, .seed = 307u, .id_salt = 5u,
    };
    TEST_ASSERT(write_synth_dense_asi(qwen2_f32, &sp_qwen2) == 0, "write qwen2 f32 failed");
    sp_qwen2.mat_quant = 12u; sp_qwen2.emb_quant = 14u; sp_qwen2.id_salt = 6u;
    TEST_ASSERT(write_synth_dense_asi(qwen2_q, &sp_qwen2) == 0, "write qwen2 q failed");

    /* 4. Gemma-style dense model: embed_scale=sqrt(H), GeGLU, tied output.weight, post-norms */
    DenseSynthSpec sp_gemma = {
        .arch_id = ASI_ARCH_DENSE_GEMMA,
        .n_layers = 2, .hidden_size = 256, .intermediate_size = 512,
        .n_heads = 4, .n_kv_heads = 2, .head_dim = 64, .vocab_size = 48,
        .max_seq_len = 64, .rope_dim = 64, .rope_theta = 10000.0f,
        .rms_norm_eps = 1e-6f, .embed_scale = 16.0f, /* sqrt(256) */
        .with_qkv_bias = 0, .with_qk_norm = 0, .tied_lm_head = 1, .with_post_norms = 1,
        .mat_quant = 0u, .emb_quant = 0u, .seed = 404u, .id_salt = 7u,
    };
    TEST_ASSERT(write_synth_dense_asi(gemma_f32, &sp_gemma) == 0, "write gemma f32 failed");
    sp_gemma.mat_quant = 12u; sp_gemma.emb_quant = 14u; sp_gemma.id_salt = 8u;
    TEST_ASSERT(write_synth_dense_asi(gemma_q, &sp_gemma) == 0, "write gemma q failed");

    int rc = 0;
    if (run_suite_for_model("Llama (ASI_ARCH_DENSE_LLAMA, untied, no-bias, NORM RoPE, SwiGLU)",
                            llama_f32, llama_q, qwen3_q) != 0) rc = 1;
    if (rc == 0 && run_suite_for_model("Qwen3 (ASI_ARCH_DENSE_QWEN3, tied, QKV-bias, QK-norm, q_dim!=H, NEOX RoPE)",
                                       qwen3_f32, qwen3_q, llama_q) != 0) rc = 1;
    if (rc == 0 && run_suite_for_model("Qwen2 (ASI_ARCH_DENSE_QWEN2, untied, QKV-bias, NEOX RoPE)",
                                       qwen2_f32, qwen2_q, llama_q) != 0) rc = 1;
    if (rc == 0 && run_suite_for_model("Gemma (ASI_ARCH_DENSE_GEMMA, tied, embed_scale=16, GeGLU, post-norms)",
                                       gemma_f32, gemma_q, llama_q) != 0) rc = 1;
    if (rc == 0 && test_lm_head_hook_and_context_len(llama_f32) != 0) rc = 1;

    unlink(llama_f32); unlink(llama_q);
    unlink(qwen3_f32); unlink(qwen3_q);
    unlink(qwen2_f32); unlink(qwen2_q);
    unlink(gemma_f32); unlink(gemma_q);

    if (rc == 0)
        printf("\nALL DENSE TRANSFORMER VERIFICATION TESTS PASSED!\n");
    return rc;
}
