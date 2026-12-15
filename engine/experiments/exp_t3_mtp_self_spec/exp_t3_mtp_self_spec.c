#include <fcntl.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "asi_graph_vm.h"
#include "asi_planner.h"
#include "engine_v27/asi/asi_cpu.h"
#include "engine_v27/asi/asi_tokenizer.h"
#include "engine_v27/runtime/q4k.h"

#define T3_MAX_K       64u
#define T3_MAX_PROMPT  512u
#define T3_MAX_GEN     256u
#define T3_NGRAM_CAP   1024u
#define T3_NGRAM_LEN   6u
#define T3_MAX_DRAFT   6u

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int32_t argmax_f32(const float *v, uint32_t n)
{
    int32_t best = 0;
    float best_v = v[0];
    for (uint32_t i = 1; i < n; ++i) {
        if (v[i] > best_v) {
            best_v = v[i];
            best = (int32_t)i;
        }
    }
    return best;
}

static void topk_f32(const float *v, uint32_t n, uint32_t k, int32_t *out_ids)
{
    float best_v[16];
    for (uint32_t j = 0; j < k; ++j) {
        best_v[j] = -1e30f;
        out_ids[j] = 0;
    }
    for (uint32_t i = 0; i < n; ++i) {
        float val = v[i];
        if (val > best_v[k - 1u]) {
            uint32_t pos = k - 1u;
            while (pos > 0u && val > best_v[pos - 1u]) {
                best_v[pos] = best_v[pos - 1u];
                out_ids[pos] = out_ids[pos - 1u];
                pos--;
            }
            best_v[pos] = val;
            out_ids[pos] = (int32_t)i;
        }
    }
}

static double peak_rss_mb(void)
{
    FILE *f = fopen("/proc/self/status", "r");
    if (f) {
        char line[256];
        unsigned long kb = 0;
        while (fgets(line, sizeof(line), f)) {
            if (sscanf(line, "VmHWM: %lu kB", &kb) == 1) {
                fclose(f);
                return (double)kb / 1024.0;
            }
        }
        fclose(f);
    }
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return (double)ru.ru_maxrss / 1024.0;
    }
    return 0.0;
}

static long major_faults(void)
{
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) return ru.ru_majflt;
    return 0;
}

static void drop_page_cache(const char *path)
{
    int fd = open(path, O_RDONLY);
    if (fd >= 0) {
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        close(fd);
    }
}

/* fp32_to_fp16 / fp16_to_fp32 provided by q4k.h */

static float dot_f32_avx2(const float *a, const float *b, int n)
{
    float sum = 0.0f;
    int i = 0;
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 7 < n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    sum = lila_hsum_f32_avx2(acc);
#endif
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

static void rmsnorm_f32(float *out, const float *in, const float *w, uint32_t n, float eps)
{
    double ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) ss += (double)in[i] * (double)in[i];
    float inv = 1.0f / sqrtf((float)(ss / (double)n) + eps);
    for (uint32_t i = 0; i < n; ++i) out[i] = in[i] * inv * w[i];
}

static void rope_neox_partial(float *v, uint32_t rdim, uint32_t pos, float theta)
{
    uint32_t half = rdim / 2u;
    for (uint32_t i = 0; i < half; ++i) {
        float freq = 1.0f / powf(theta, (float)(2u * i) / (float)rdim);
        float ang = (float)pos * freq;
        float c = cosf(ang);
        float s = sinf(ang);
        float x0 = v[i];
        float x1 = v[i + half];
        v[i]        = x0 * c - x1 * s;
        v[i + half] = x0 * s + x1 * c;
    }
}

/* --- MTP blk.64 Sidecar --- */
#pragma pack(push, 1)
typedef struct {
    char     magic[8];
    uint32_t n_tensors;
    uint32_t reserved;
    uint32_t hidden_size;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t rope_dim;
    uint32_t ffn_dim;
    float    rope_theta;
    float    rms_eps;
} MtpSidecarHeader;

typedef struct {
    char     name[64];
    uint32_t rows;
    uint32_t cols;
    uint32_t dtype;
    uint32_t reserved;
    uint64_t data_offset;
    uint64_t data_bytes;
} MtpTensorDesc;
#pragma pack(pop)

typedef struct {
    const uint8_t *data;
    uint32_t rows;
    uint32_t cols;
    uint32_t dtype;
    int      n_blk64;
} MtpTensor;

typedef struct {
    uint8_t *blob;
    size_t   blob_size;
    MtpSidecarHeader hdr;
    uint32_t max_ctx;

    MtpTensor w_enorm;
    MtpTensor w_hnorm;
    MtpTensor w_eh_proj;
    MtpTensor w_anorm;
    MtpTensor w_q;
    MtpTensor w_k;
    MtpTensor w_v;
    MtpTensor w_qn;
    MtpTensor w_kn;
    MtpTensor w_o;
    MtpTensor w_fnorm;
    MtpTensor w_gate;
    MtpTensor w_up;
    MtpTensor w_down;
    MtpTensor w_shnorm;

    /* Committed KV cache + speculative scratch tail */
    uint16_t *k_cache; /* [max_ctx, kv_dim] */
    uint16_t *v_cache; /* [max_ctx, kv_dim] */
    uint16_t *k_draft; /* [T3_MAX_DRAFT, kv_dim] */
    uint16_t *v_draft; /* [T3_MAX_DRAFT, kv_dim] */

    /* Scratch buffers */
    float *embed_buf;
    float *e_norm;
    float *h_norm;
    float *eh_cat;
    float *x;
    float *x_norm;
    float *q_buf;
    float *k_buf;
    float *v_buf;
    float *attn_out;
    float *proj_out;
    float *ffn_gate;
    float *ffn_up;
    float *ffn_act;
    float *sh_norm;
    float *scores;
    LilaQ8_64Block *qx64;
} MtpBlk64;

static int mtp_find_assign(MtpBlk64 *m, const MtpTensorDesc *d)
{
    MtpTensor t;
    t.data = m->blob + d->data_offset;
    t.rows = d->rows;
    t.cols = d->cols;
    t.dtype = d->dtype;
    t.n_blk64 = (int)((d->cols + 63u) / 64u);

    if (strcmp(d->name, "blk.64.nextn.enorm.weight") == 0) m->w_enorm = t;
    else if (strcmp(d->name, "blk.64.nextn.hnorm.weight") == 0) m->w_hnorm = t;
    else if (strcmp(d->name, "blk.64.nextn.eh_proj.weight") == 0) m->w_eh_proj = t;
    else if (strcmp(d->name, "blk.64.attn_norm.weight") == 0) m->w_anorm = t;
    else if (strcmp(d->name, "blk.64.attn_q.weight") == 0) m->w_q = t;
    else if (strcmp(d->name, "blk.64.attn_k.weight") == 0) m->w_k = t;
    else if (strcmp(d->name, "blk.64.attn_v.weight") == 0) m->w_v = t;
    else if (strcmp(d->name, "blk.64.attn_q_norm.weight") == 0) m->w_qn = t;
    else if (strcmp(d->name, "blk.64.attn_k_norm.weight") == 0) m->w_kn = t;
    else if (strcmp(d->name, "blk.64.attn_output.weight") == 0) m->w_o = t;
    else if (strcmp(d->name, "blk.64.post_attention_norm.weight") == 0) m->w_fnorm = t;
    else if (strcmp(d->name, "blk.64.ffn_gate.weight") == 0) m->w_gate = t;
    else if (strcmp(d->name, "blk.64.ffn_up.weight") == 0) m->w_up = t;
    else if (strcmp(d->name, "blk.64.ffn_down.weight") == 0) m->w_down = t;
    else if (strcmp(d->name, "blk.64.nextn.shared_head_norm.weight") == 0) m->w_shnorm = t;
    else return -1;
    return 0;
}

static MtpBlk64 *mtp_load(const char *path, uint32_t max_ctx)
{
    FILE *f = fopen(path, "rb");
    if (!f) { perror("fopen mtp sidecar"); return NULL; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= (long)sizeof(MtpSidecarHeader)) { fclose(f); return NULL; }

    MtpBlk64 *m = (MtpBlk64 *)calloc(1, sizeof(MtpBlk64));
    if (!m) { fclose(f); return NULL; }
    m->blob = (uint8_t *)aligned_alloc(64, (size_t)((sz + 63) / 64 * 64));
    if (!m->blob || fread(m->blob, 1, (size_t)sz, f) != (size_t)sz) {
        fclose(f);
        free(m->blob);
        free(m);
        return NULL;
    }
    fclose(f);
    m->blob_size = (size_t)sz;
    memcpy(&m->hdr, m->blob, sizeof(MtpSidecarHeader));
    if (memcmp(m->hdr.magic, "MTPB64R1", 8) != 0) {
        fprintf(stderr, "Invalid MTP sidecar magic\n");
        free(m->blob);
        free(m);
        return NULL;
    }
    const MtpTensorDesc *descs = (const MtpTensorDesc *)(m->blob + sizeof(MtpSidecarHeader));
    for (uint32_t i = 0; i < m->hdr.n_tensors; ++i) {
        mtp_find_assign(m, &descs[i]);
    }

    uint32_t H = m->hdr.hidden_size;
    uint32_t kv_dim = m->hdr.n_kv_heads * m->hdr.head_dim;
    uint32_t q_dim = m->hdr.n_heads * m->hdr.head_dim;
    uint32_t ffn = m->hdr.ffn_dim;
    m->max_ctx = max_ctx;

    m->k_cache = (uint16_t *)calloc((size_t)max_ctx * kv_dim, sizeof(uint16_t));
    m->v_cache = (uint16_t *)calloc((size_t)max_ctx * kv_dim, sizeof(uint16_t));
    m->k_draft = (uint16_t *)calloc((size_t)T3_MAX_DRAFT * kv_dim, sizeof(uint16_t));
    m->v_draft = (uint16_t *)calloc((size_t)T3_MAX_DRAFT * kv_dim, sizeof(uint16_t));

    m->embed_buf = (float *)aligned_alloc(64, H * sizeof(float));
    m->e_norm    = (float *)aligned_alloc(64, H * sizeof(float));
    m->h_norm    = (float *)aligned_alloc(64, H * sizeof(float));
    m->eh_cat    = (float *)aligned_alloc(64, 2u * H * sizeof(float));
    m->x         = (float *)aligned_alloc(64, H * sizeof(float));
    m->x_norm    = (float *)aligned_alloc(64, H * sizeof(float));
    m->q_buf     = (float *)aligned_alloc(64, 2u * q_dim * sizeof(float));
    m->k_buf     = (float *)aligned_alloc(64, kv_dim * sizeof(float));
    m->v_buf     = (float *)aligned_alloc(64, kv_dim * sizeof(float));
    m->attn_out  = (float *)aligned_alloc(64, q_dim * sizeof(float));
    m->proj_out  = (float *)aligned_alloc(64, H * sizeof(float));
    m->ffn_gate  = (float *)aligned_alloc(64, ffn * sizeof(float));
    m->ffn_up    = (float *)aligned_alloc(64, ffn * sizeof(float));
    m->ffn_act   = (float *)aligned_alloc(64, ffn * sizeof(float));
    m->sh_norm   = (float *)aligned_alloc(64, H * sizeof(float));
    m->scores    = (float *)aligned_alloc(64, (max_ctx + T3_MAX_DRAFT) * sizeof(float));
    uint32_t max_blk64 = (ffn + 63u) / 64u;
    m->qx64      = (LilaQ8_64Block *)aligned_alloc(64, max_blk64 * sizeof(LilaQ8_64Block));
    return m;
}

static void mtp_free(MtpBlk64 *m)
{
    if (!m) return;
    free(m->blob);
    free(m->k_cache); free(m->v_cache);
    free(m->k_draft); free(m->v_draft);
    free(m->embed_buf); free(m->e_norm); free(m->h_norm); free(m->eh_cat);
    free(m->x); free(m->x_norm);
    free(m->q_buf); free(m->k_buf); free(m->v_buf);
    free(m->attn_out); free(m->proj_out);
    free(m->ffn_gate); free(m->ffn_up); free(m->ffn_act);
    free(m->sh_norm); free(m->scores); free(m->qx64);
    free(m);
}

static void mtp_matvec_q4r(const MtpTensor *w, const LilaQ8_64Block *qx64, float *out)
{
    int rows = (int)w->rows;
    int nb = w->n_blk64;
    const uint8_t *wd = w->data;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; r += 64) {
        int end = (r + 64 < rows) ? (r + 64) : rows;
        q4_repack_matvec_range(out, wd, qx64, r, end, nb);
    }
}

/* Run one blk.64 MTP step.
 * - eh_order: 0 = [e, h], 1 = [h, e]
 * - commit_kv: if != 0, writes K,V into committed k_cache/v_cache at `pos`;
 *              if == 0, writes into k_draft/v_draft at `draft_step` (0 .. T3_MAX_DRAFT-1)
 *              and attends to k_cache[0..pos_base-1] + k_draft[0..draft_step].
 * - out_h: receives H floats of blk.64 hidden state (before shared_head_norm) for iterative chaining.
 * - out_logits: if non-NULL, evaluates Sieve/LM head and writes V floats.
 */
static int mtp_forward_step(MtpBlk64 *m,
                            AsiGraphVM *vm,
                            int32_t tok_id,
                            const float *h_in,
                            uint32_t pos_base,
                            uint32_t draft_step,
                            int commit_kv,
                            int eh_order,
                            float *out_h,
                            float *out_logits)
{
    uint32_t H = m->hdr.hidden_size;
    uint32_t nh = m->hdr.n_heads;
    uint32_t nkv = m->hdr.n_kv_heads;
    uint32_t hd = m->hdr.head_dim;
    uint32_t rdim = m->hdr.rope_dim;
    uint32_t ffn = m->hdr.ffn_dim;
    float theta = m->hdr.rope_theta;
    float eps = m->hdr.rms_eps;
    uint32_t pos = commit_kv ? pos_base : (pos_base + draft_step);

    if (pos >= m->max_ctx) return -1;

    if (asi_graph_vm_embed_token(vm, tok_id, m->embed_buf) != 0) return -1;
    rmsnorm_f32(m->e_norm, m->embed_buf, (const float *)m->w_enorm.data, H, eps);
    rmsnorm_f32(m->h_norm, h_in, (const float *)m->w_hnorm.data, H, eps);

    if (eh_order == 0) {
        memcpy(m->eh_cat, m->e_norm, H * sizeof(float));
        memcpy(m->eh_cat + H, m->h_norm, H * sizeof(float));
    } else {
        memcpy(m->eh_cat, m->h_norm, H * sizeof(float));
        memcpy(m->eh_cat + H, m->e_norm, H * sizeof(float));
    }

    quantize_vec_q8_64(m->qx64, m->eh_cat, (int)(2u * H));
    mtp_matvec_q4r(&m->w_eh_proj, m->qx64, m->x);

    /* Attention block */
    rmsnorm_f32(m->x_norm, m->x, (const float *)m->w_anorm.data, H, eps);
    quantize_vec_q8_64(m->qx64, m->x_norm, (int)H);
    mtp_matvec_q4r(&m->w_q, m->qx64, m->q_buf);
    mtp_matvec_q4r(&m->w_k, m->qx64, m->k_buf);
    mtp_matvec_q4r(&m->w_v, m->qx64, m->v_buf);

    uint32_t q_stride = 2u * hd; /* gated Q */
    const float *qn_w = (const float *)m->w_qn.data;
    const float *kn_w = (const float *)m->w_kn.data;
    for (uint32_t h = 0; h < nh; ++h) {
        float *qh = m->q_buf + (size_t)h * q_stride;
        rmsnorm_f32(qh, qh, qn_w, hd, eps);
        rope_neox_partial(qh, rdim, pos, theta);
    }
    for (uint32_t h = 0; h < nkv; ++h) {
        float *kh = m->k_buf + (size_t)h * hd;
        rmsnorm_f32(kh, kh, kn_w, hd, eps);
        rope_neox_partial(kh, rdim, pos, theta);
    }

    uint32_t kv_dim = nkv * hd;
    uint16_t *k_dst = commit_kv ? (m->k_cache + (size_t)pos * kv_dim)
                                : (m->k_draft + (size_t)draft_step * kv_dim);
    uint16_t *v_dst = commit_kv ? (m->v_cache + (size_t)pos * kv_dim)
                                : (m->v_draft + (size_t)draft_step * kv_dim);
    for (uint32_t i = 0; i < kv_dim; ++i) {
        k_dst[i] = fp32_to_fp16(m->k_buf[i]);
        v_dst[i] = fp32_to_fp16(m->v_buf[i]);
    }

    float scale = 1.0f / sqrtf((float)hd);
    uint32_t n_rep = nh / nkv;
    uint32_t attend_len = pos + 1u;
    _Alignas(32) float k_f32[256], o_acc[256];

    for (uint32_t h = 0; h < nh; ++h) {
        uint32_t kvh = h / n_rep;
        const float *qh = m->q_buf + (size_t)h * q_stride;
        const float *zh = qh + hd;
        float max_s = -1e30f;

        for (uint32_t p = 0; p < attend_len; ++p) {
            const uint16_t *kp16 = (!commit_kv && p >= pos_base)
                ? (m->k_draft + (size_t)(p - pos_base) * kv_dim + (size_t)kvh * hd)
                : (m->k_cache + (size_t)p * kv_dim + (size_t)kvh * hd);
            for (uint32_t d = 0; d < hd; ++d) k_f32[d] = fp16_to_fp32(kp16[d]);
            float s = dot_f32_avx2(qh, k_f32, (int)hd) * scale;
            m->scores[p] = s;
            if (s > max_s) max_s = s;
        }
        float sum_e = 0.0f;
        for (uint32_t p = 0; p < attend_len; ++p) {
            m->scores[p] = expf(m->scores[p] - max_s);
            sum_e += m->scores[p];
        }
        float inv_sum = 1.0f / sum_e;
        memset(o_acc, 0, sizeof(o_acc));
        for (uint32_t p = 0; p < attend_len; ++p) {
            float w = m->scores[p] * inv_sum;
            const uint16_t *vp16 = (!commit_kv && p >= pos_base)
                ? (m->v_draft + (size_t)(p - pos_base) * kv_dim + (size_t)kvh * hd)
                : (m->v_cache + (size_t)p * kv_dim + (size_t)kvh * hd);
            for (uint32_t d = 0; d < hd; ++d) o_acc[d] += w * fp16_to_fp32(vp16[d]);
        }
        float *ao = m->attn_out + (size_t)h * hd;
        for (uint32_t d = 0; d < hd; ++d) {
            float g = 1.0f / (1.0f + expf(-zh[d]));
            ao[d] = o_acc[d] * g;
        }
    }

    quantize_vec_q8_64(m->qx64, m->attn_out, (int)(nh * hd));
    mtp_matvec_q4r(&m->w_o, m->qx64, m->proj_out);
    for (uint32_t i = 0; i < H; ++i) m->x[i] += m->proj_out[i];

    /* FFN block */
    rmsnorm_f32(m->x_norm, m->x, (const float *)m->w_fnorm.data, H, eps);
    quantize_vec_q8_64(m->qx64, m->x_norm, (int)H);
    mtp_matvec_q4r(&m->w_gate, m->qx64, m->ffn_gate);
    mtp_matvec_q4r(&m->w_up, m->qx64, m->ffn_up);
    for (uint32_t i = 0; i < ffn; ++i) {
        float g = m->ffn_gate[i];
        float sig = 1.0f / (1.0f + expf(-g));
        m->ffn_act[i] = (g * sig) * m->ffn_up[i];
    }
    quantize_vec_q8_64(m->qx64, m->ffn_act, (int)ffn);
    mtp_matvec_q4r(&m->w_down, m->qx64, m->proj_out);
    for (uint32_t i = 0; i < H; ++i) m->x[i] += m->proj_out[i];

    if (out_h) memcpy(out_h, m->x, H * sizeof(float));

    if (out_logits) {
        rmsnorm_f32(m->sh_norm, m->x, (const float *)m->w_shnorm.data, H, eps);
        if (asi_graph_vm_eval_lm_head(vm, m->sh_norm, out_logits) != 0) return -1;
    }
    return 0;
}

/* --- N-Gram Pool & Set-Tree --- */
typedef struct {
    int32_t  toks[T3_NGRAM_LEN];
    uint32_t len;
    uint64_t stamp;
} NGramEntry;

typedef struct {
    NGramEntry entries[T3_NGRAM_CAP];
    uint32_t   count;
    uint64_t   clock;
} NGramPool;

static void ngram_pool_add(NGramPool *pool, const int32_t *seq, uint32_t len)
{
    if (!pool || !seq || len < 2u) return;
    if (len > T3_NGRAM_LEN) len = T3_NGRAM_LEN;
    pool->clock++;
    for (uint32_t i = 0; i < pool->count; ++i) {
        NGramEntry *e = &pool->entries[i];
        if (e->len == len && memcmp(e->toks, seq, (size_t)len * sizeof(int32_t)) == 0) {
            e->stamp = pool->clock;
            return;
        }
    }
    uint32_t slot = pool->count;
    if (pool->count < T3_NGRAM_CAP) {
        pool->count++;
    } else {
        uint64_t oldest = UINT64_MAX;
        slot = 0;
        for (uint32_t i = 0; i < T3_NGRAM_CAP; ++i) {
            if (pool->entries[i].stamp < oldest) { oldest = pool->entries[i].stamp; slot = i; }
        }
    }
    memcpy(pool->entries[slot].toks, seq, (size_t)len * sizeof(int32_t));
    pool->entries[slot].len = len;
    pool->entries[slot].stamp = pool->clock;
}

static void ngram_pool_ingest(NGramPool *pool, const int32_t *seq, uint32_t n)
{
    for (uint32_t i = 0; i + 1u < n; ++i) {
        uint32_t ml = n - i;
        if (ml > T3_NGRAM_LEN) ml = T3_NGRAM_LEN;
        ngram_pool_add(pool, seq + i, ml);
    }
}

typedef struct {
    int32_t  tokens[T3_MAX_K];
    int32_t  parents[T3_MAX_K];
    uint32_t n_nodes;
    uint32_t raw_path_tokens;
} SetTree;

static int32_t tree_add_child(SetTree *tr, uint32_t k_max, int32_t parent, int32_t tok)
{
    for (uint32_t i = 1u; i < tr->n_nodes; ++i) {
        if (tr->parents[i] == parent && tr->tokens[i] == tok) return (int32_t)i;
    }
    if (tr->n_nodes >= k_max) return -1;
    int32_t id = (int32_t)tr->n_nodes++;
    tr->tokens[id] = tok;
    tr->parents[id] = parent;
    return id;
}

static void tree_insert_path(SetTree *tr, uint32_t k_max, const int32_t *path, uint32_t len)
{
    if (len == 0u) return;
    tr->raw_path_tokens += len;
    int32_t cur = 0;
    for (uint32_t i = 0; i < len; ++i) {
        cur = tree_add_child(tr, k_max, cur, path[i]);
        if (cur < 0) break;
    }
}

/* --- Benchmark Result --- */
typedef struct {
    int32_t  gen_tokens[T3_MAX_GEN];
    uint32_t n_gen;
    uint32_t n_sweeps;
    double   prefill_s;
    double   gen_s;
    double   accepted_tok_s;
    double   eff_tok_per_sweep;
    double   dedup_ratio;
    uint64_t total_raw_tokens;
    uint64_t total_unique_nodes;
    double   mtp_draft_ms_avg;
    uint32_t mtp_1step_top1;
    uint32_t mtp_1step_top3;
    uint32_t mtp_1step_total;
    uint32_t mtp_multi_hits;
    uint32_t mtp_multi_total;
    double   quartz_byte_hit_pct;
    double   ring_byte_hit_pct;
    double   ssd_mb;
    double   ssd_mb_s;
    double   vmhwm_mb;
    long     majflt;
    double   cold_pct;
    uint32_t parity_mismatch;
} T3Result;

static int run_sanity(AsiPlanner *planner, MtpBlk64 *mtp, const int32_t *prompt, uint32_t np, uint32_t n_gen)
{
    AsiGraphVM *vm = asi_planner_vm(planner);
    const AsiV2Cartridge *cart = asi_planner_cartridge(planner);
    uint32_t V = cart->config.vocab_size;
    uint32_t H = cart->config.hidden_size;
    float *logits = (float *)malloc((size_t)V * sizeof(float));
    float *mtp_logits = (float *)malloc((size_t)V * sizeof(float));
    float *h63_snap = (float *)malloc((size_t)H * sizeof(float));
    float *h64_tmp = (float *)malloc((size_t)H * sizeof(float));

    asi_graph_vm_reset(vm);
    uint32_t pos = 0;
    int32_t cur_tok = 0;
    for (uint32_t i = 0; i < np; ++i) {
        if (asi_graph_vm_forward_token(vm, prompt[i], pos, (i + 1u == np) ? logits : NULL) != 0) return -1;
        if (i + 1u < np) {
            memcpy(h63_snap, asi_graph_vm_get_hidden_x(vm), (size_t)H * sizeof(float));
            /* Populate blk.64 KV cache on prompt tokens with eh_order=0 (just to warm KV) */
            mtp_forward_step(mtp, vm, prompt[i + 1u], h63_snap, pos, 0, 1, 0, h64_tmp, NULL);
        }
        pos++;
    }
    cur_tok = argmax_f32(logits, V);
    memcpy(h63_snap, asi_graph_vm_get_hidden_x(vm), (size_t)H * sizeof(float));

    int match_top1[2] = {0, 0}, match_top3[2] = {0, 0};
    double total_draft_ms = 0.0;
    int n_drafts = 0;

    for (uint32_t g = 0; g < n_gen; ++g) {
        int32_t top3_0[3], top3_1[3];
        double t0 = now_s();
        mtp_forward_step(mtp, vm, cur_tok, h63_snap, pos, 0, 0, 0, h64_tmp, mtp_logits);
        double dt0 = (now_s() - t0) * 1000.0;
        topk_f32(mtp_logits, V, 3, top3_0);

        double t1 = now_s();
        mtp_forward_step(mtp, vm, cur_tok, h63_snap, pos, 0, 0, 1, h64_tmp, mtp_logits);
        double dt1 = (now_s() - t1) * 1000.0;
        topk_f32(mtp_logits, V, 3, top3_1);

        total_draft_ms += (dt0 + dt1) * 0.5;
        n_drafts++;

        /* Run true 27B step on cur_tok */
        if (asi_graph_vm_forward_token(vm, cur_tok, pos, logits) != 0) return -1;
        int32_t true_next = argmax_f32(logits, V);
        memcpy(h63_snap, asi_graph_vm_get_hidden_x(vm), (size_t)H * sizeof(float));

        for (int k = 0; k < 3; ++k) {
            if (top3_0[k] == true_next) { if (k == 0) match_top1[0]++; match_top3[0]++; break; }
        }
        for (int k = 0; k < 3; ++k) {
            if (top3_1[k] == true_next) { if (k == 0) match_top1[1]++; match_top3[1]++; break; }
        }
        printf("SANITY step=%u cur=%d true_next=%d | order0[e,h]=(%d,%d,%d) %.1fms | order1[h,e]=(%d,%d,%d) %.1fms\n",
               g, cur_tok, true_next,
               top3_0[0], top3_0[1], top3_0[2], dt0,
               top3_1[0], top3_1[1], top3_1[2], dt1);

        /* Commit KV for cur_tok using order 0 */
        mtp_forward_step(mtp, vm, cur_tok, h63_snap, pos, 0, 1, 0, h64_tmp, NULL);
        pos++;
        cur_tok = true_next;
    }

    printf("SANITY_SUMMARY n=%u avg_draft_ms=%.2f | order0[e,h] top1=%d/%u top3=%d/%u | order1[h,e] top1=%d/%u top3=%d/%u\n",
           n_gen, total_draft_ms / (double)n_drafts,
           match_top1[0], n_gen, match_top3[0], n_gen,
           match_top1[1], n_gen, match_top3[1], n_gen);

    free(logits); free(mtp_logits); free(h63_snap); free(h64_tmp);
    return 0;
}

static int run_method(AsiPlanner *planner,
                      MtpBlk64 *mtp,
                      const int32_t *prompt,
                      uint32_t np,
                      uint32_t n_gen,
                      uint32_t k_sweet,
                      int use_mtp_tree,
                      int eh_order,
                      const int32_t *ref_tokens,
                      T3Result *res)
{
    memset(res, 0, sizeof(*res));
    res->n_gen = n_gen;

    AsiGraphVM *vm = asi_planner_vm(planner);
    const AsiV2Cartridge *cart = asi_planner_cartridge(planner);
    uint32_t V = cart->config.vocab_size;
    uint32_t H = cart->config.hidden_size;

    float *logits = (float *)malloc((size_t)(use_mtp_tree ? k_sweet : 1u) * (size_t)V * sizeof(float));
    float *mtp_logits = (float *)malloc((size_t)V * sizeof(float));
    float *h63_snap = (float *)malloc((size_t)H * sizeof(float));
    float *h64_cur = (float *)malloc((size_t)H * sizeof(float));
    float *h64_nxt = (float *)malloc((size_t)H * sizeof(float));
    if (!logits || !mtp_logits || !h63_snap || !h64_cur || !h64_nxt) return -1;

    asi_graph_vm_reset(vm);
    NGramPool pool;
    memset(&pool, 0, sizeof(pool));
    ngram_pool_ingest(&pool, prompt, np);

    if (np == 0u) {
        free(logits); free(mtp_logits); free(h63_snap); free(h64_cur); free(h64_nxt);
        return -1;
    }

    double tp0 = now_s();
    uint32_t max_chunk = (k_sweet > 0u && k_sweet < 16u) ? k_sweet : 16u;
    uint32_t pos = 0;
    while (pos + 1u < np) {
        uint32_t rem = (np - 1u) - pos;
        uint32_t chunk = (rem < max_chunk) ? rem : max_chunk;
        if (asi_graph_vm_forward_batch(vm, prompt + pos, chunk, pos, 0, NULL) != 0) {
            fprintf(stderr, "[T3 prefill %s] forward_batch failed at pos=%u chunk=%u\n",
                    use_mtp_tree ? "MTP+Tree" : "B=1", pos, chunk);
            fflush(stderr);
            free(logits); free(mtp_logits); free(h63_snap); free(h64_cur); free(h64_nxt);
            return -1;
        }
        if (use_mtp_tree) {
            const float *vm_x_all = asi_graph_vm_get_hidden_x(vm);
            for (uint32_t t = 0; t < chunk; ++t) {
                mtp_forward_step(mtp, vm, prompt[pos + t + 1u], vm_x_all + (size_t)t * H,
                                 pos + t, 0, 1, eh_order, h64_nxt, NULL);
            }
        }
        pos += chunk;
        fprintf(stderr, "[T3 prefill %s] chunk %u/%u (%.2fs)\n",
                use_mtp_tree ? "MTP+Tree" : "B=1", pos, np, now_s() - tp0);
        fflush(stderr);
    }
    if (asi_graph_vm_forward_token(vm, prompt[np - 1u], pos, logits) != 0) {
        free(logits); free(mtp_logits); free(h63_snap); free(h64_cur); free(h64_nxt);
        return -1;
    }
    pos++;
    res->prefill_s = now_s() - tp0;
    fprintf(stderr, "[T3 prefill %s] done %u/%u (%.2fs)\n",
            use_mtp_tree ? "MTP+Tree" : "B=1", pos, np, res->prefill_s);
    fflush(stderr);

    int32_t cur_tok = argmax_f32(logits, V);
    memcpy(h63_snap, asi_graph_vm_get_hidden_x(vm), (size_t)H * sizeof(float));

    AsiPlannerStats pstats_before;
    asi_planner_get_stats(planner, &pstats_before);

    double tg0 = now_s();
    double draft_ms_sum = 0.0;
    uint32_t draft_calls = 0;
    uint32_t gen_count = 0;

    while (gen_count < n_gen) {
        if (!use_mtp_tree) {
            if (asi_graph_vm_forward_token(vm, cur_tok, pos, logits) != 0) return -1;
            res->n_sweeps++;
            res->total_raw_tokens += 1u;
            res->total_unique_nodes += 1u;
            res->gen_tokens[gen_count++] = cur_tok;
            pos++;
            cur_tok = argmax_f32(logits, V);
            fprintf(stderr, "[T3 decode B=1] sweep=%u gen=%u/%u (%.2fs)\n",
                    res->n_sweeps, gen_count, n_gen, now_s() - tg0);
            fflush(stderr);
        } else {
            /* Step 1: Draft multi-step MTP tree from RAM */
            SetTree tree;
            memset(&tree, 0, sizeof(tree));
            tree.tokens[0] = cur_tok;
            tree.parents[0] = -1;
            tree.n_nodes = 1u;
            tree.raw_path_tokens = 0u;

            int32_t spine[4] = {0};
            int32_t top3_s1[3] = {0};
            int32_t top2_s2[2] = {0};

            double td0 = now_s();
            mtp_forward_step(mtp, vm, cur_tok, h63_snap, pos, 0, 0, eh_order, h64_cur, mtp_logits);
            topk_f32(mtp_logits, V, 3, top3_s1);
            spine[0] = top3_s1[0];
            draft_calls++;

            mtp_forward_step(mtp, vm, spine[0], h64_cur, pos, 1, 0, eh_order, h64_nxt, mtp_logits);
            topk_f32(mtp_logits, V, 2, top2_s2);
            spine[1] = top2_s2[0];
            draft_calls++;

            memcpy(h64_cur, h64_nxt, (size_t)H * sizeof(float));
            mtp_forward_step(mtp, vm, spine[1], h64_cur, pos, 2, 0, eh_order, h64_nxt, mtp_logits);
            spine[2] = argmax_f32(mtp_logits, V);
            draft_calls++;

            memcpy(h64_cur, h64_nxt, (size_t)H * sizeof(float));
            mtp_forward_step(mtp, vm, spine[2], h64_cur, pos, 3, 0, eh_order, h64_nxt, mtp_logits);
            spine[3] = argmax_f32(mtp_logits, V);
            draft_calls++;
            draft_ms_sum += (now_s() - td0) * 1000.0;

            /* Insert primary 4-step MTP spine */
            tree_insert_path(&tree, k_sweet, spine, 4u);
            /* Insert top-K MTP branch alternatives */
            int32_t alt1[1] = { top3_s1[1] };
            tree_insert_path(&tree, k_sweet, alt1, 1u);
            int32_t alt2[1] = { top3_s1[2] };
            tree_insert_path(&tree, k_sweet, alt2, 1u);
            int32_t alt3[2] = { spine[0], top2_s2[1] };
            tree_insert_path(&tree, k_sweet, alt3, 2u);

            /* Fill remaining K_sweet budget from n-gram pool matching cur_tok */
            for (uint32_t e = pool.count; e > 0u && tree.n_nodes < k_sweet; --e) {
                const NGramEntry *ne = &pool.entries[e - 1u];
                if (ne->toks[0] == cur_tok && ne->len > 1u) {
                    tree_insert_path(&tree, k_sweet, ne->toks + 1, ne->len - 1u);
                }
            }

            /* Verify tree in ONE 27B SSD weight sweep */
            if (asi_graph_vm_forward_tree(vm, tree.tokens, tree.parents, tree.n_nodes, pos, logits) != 0) return -1;
            res->n_sweeps++;
            res->total_raw_tokens += (1u + tree.raw_path_tokens);
            res->total_unique_nodes += tree.n_nodes;

            /* Walk longest exact greedy match */
            int32_t win_node = 0;
            uint32_t gen_before = gen_count;
            res->gen_tokens[gen_count++] = tree.tokens[0];
            int32_t next_tok = argmax_f32(logits, V);

            /* Measure MTP 1-step accuracy */
            res->mtp_1step_total++;
            if (top3_s1[0] == next_tok) res->mtp_1step_top1++;
            if (top3_s1[0] == next_tok || top3_s1[1] == next_tok || top3_s1[2] == next_tok) {
                res->mtp_1step_top3++;
            }

            uint32_t spine_depth = 0;
            while (gen_count < n_gen) {
                int32_t child = -1;
                for (uint32_t c = 1u; c < tree.n_nodes; ++c) {
                    if (tree.parents[c] == win_node && tree.tokens[c] == next_tok) {
                        child = (int32_t)c;
                        break;
                    }
                }
                if (child < 0) break;
                if (spine_depth < 4u && next_tok == spine[spine_depth]) {
                    res->mtp_multi_hits++;
                    spine_depth++;
                }
                win_node = child;
                res->gen_tokens[gen_count++] = tree.tokens[win_node];
                next_tok = argmax_f32(logits + (size_t)win_node * (size_t)V, V);
            }
            res->mtp_multi_total += 4u;

            /* Reconstruct winning path to sync blk.64 KV cache */
            int32_t win_path[T3_MAX_K];
            uint32_t wlen = 0;
            int32_t wcur = win_node;
            while (wcur >= 0) { win_path[wlen++] = wcur; wcur = tree.parents[wcur]; }
            for (uint32_t i = 0; i < wlen / 2u; ++i) {
                int32_t t = win_path[i]; win_path[i] = win_path[wlen - 1u - i]; win_path[wlen - 1u - i] = t;
            }
            const float *vm_x_all = asi_graph_vm_get_hidden_x(vm);
            for (uint32_t i = 0; i < wlen; ++i) {
                int32_t nid = win_path[i];
                if (i + 1u < wlen) {
                    /* Commit KV for nid using h_63 of nid */
                    mtp_forward_step(mtp, vm, tree.tokens[win_path[i]], vm_x_all + (size_t)nid * H,
                                     pos + i, 0, 1, eh_order, h64_nxt, NULL);
                }
            }

            int committed = asi_graph_vm_commit_tree_path(vm, tree.parents, tree.n_nodes, pos, win_node);
            if (committed < 0) return -1;

            /* Update h63_snap from winning node for next sweep */
            memcpy(h63_snap, vm_x_all + (size_t)win_node * H, (size_t)H * sizeof(float));
            pos += (uint32_t)committed;
            cur_tok = next_tok;

            uint32_t ingest_start = (gen_before > T3_NGRAM_LEN) ? (gen_before - T3_NGRAM_LEN) : 0u;
            ngram_pool_ingest(&pool, res->gen_tokens + ingest_start, gen_count - ingest_start);
            fprintf(stderr, "[T3 decode MTP+Tree] sweep=%u gen=%u/%u (%.2fs)\n",
                    res->n_sweeps, gen_count, n_gen, now_s() - tg0);
            fflush(stderr);
        }
    }

    res->gen_s = now_s() - tg0;
    res->accepted_tok_s = (res->gen_s > 0.0) ? ((double)n_gen / res->gen_s) : 0.0;
    res->eff_tok_per_sweep = (res->n_sweeps > 0u) ? ((double)n_gen / (double)res->n_sweeps) : 0.0;
    res->dedup_ratio = (res->total_unique_nodes > 0u)
        ? ((double)res->total_raw_tokens / (double)res->total_unique_nodes) : 1.0;
    res->mtp_draft_ms_avg = (draft_calls > 0u) ? (draft_ms_sum / (double)draft_calls) : 0.0;

    res->cold_pct = asi_planner_measure_cold_pagecache(planner);
    AsiPlannerStats pstats;
    asi_planner_get_stats(planner, &pstats);

    uint64_t pass_total_bytes = pstats.quartz_total_bytes - pstats_before.quartz_total_bytes;
    uint64_t pass_pinned_bytes = pstats.quartz_pinned_hit_bytes - pstats_before.quartz_pinned_hit_bytes;
    uint64_t pass_ring_bytes = pstats.quartz_ring_hit_bytes - pstats_before.quartz_ring_hit_bytes;
    uint64_t pass_ssd_bytes = pstats.ssd_bytes_read - pstats_before.ssd_bytes_read;
    uint64_t pass_ssd_ns = pstats.ssd_read_ns - pstats_before.ssd_read_ns;

    res->quartz_byte_hit_pct = (pass_total_bytes > 0)
        ? (100.0 * (double)pass_pinned_bytes / (double)pass_total_bytes) : 0.0;
    res->ring_byte_hit_pct = (pass_total_bytes > 0)
        ? (100.0 * (double)pass_ring_bytes / (double)pass_total_bytes) : 0.0;
    res->ssd_mb = (double)pass_ssd_bytes / (1024.0 * 1024.0);
    res->ssd_mb_s = (pass_ssd_ns > 0)
        ? (((double)pass_ssd_bytes / (1024.0 * 1024.0)) / ((double)pass_ssd_ns * 1e-9)) : 0.0;
    res->vmhwm_mb = peak_rss_mb();
    res->majflt = major_faults();

    if (ref_tokens) {
        for (uint32_t i = 0; i < n_gen; ++i) {
            if (res->gen_tokens[i] != ref_tokens[i]) res->parity_mismatch++;
        }
    }

    free(logits); free(mtp_logits); free(h63_snap); free(h64_cur); free(h64_nxt);
    return 0;
}

static const char *DOMAIN_NAMES[3] = { "prose", "code", "json" };
static const char *DOMAIN_PROMPTS[3] = {
    "Write a short technical summary explaining how solid-state drives use parallel flash channels and internal wear leveling to sustain high sequential read throughput over time:\n\nSolid-state drives",
    "```python\ndef binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    while left <= right:\n        mid = (left + right) // 2\n        if arr[mid] == target:\n            return mid\n",
    "{\n  \"service\": \"asi-inference-engine\",\n  \"version\": \"2.7.0\",\n  \"status\": \"ok\",\n  \"metrics\": {\n    \"throughput_tok_s\": 12.4,\n    \"cache_hit_pct\": 89.2,\n    \"active_nodes\": 8\n  },\n  \"endpoints\": [\n    {\"path\": \"/v1/generate\", \"method\": \"POST\"},\n    {\"path\": \"/v1/health\", \"method\": \""
};

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *model_path = "../exp_v27_stack/models/qwen38_27b_v27_r4.asi";
    const char *mtp_path = "mtp_blk64_q4r.bin";
    uint64_t ram_budget_mb = 1024u;
    uint32_t n_threads = 2u;
    uint32_t max_ctx = 512u;
    uint32_t k_sweet = 8u;
    uint32_t n_gen = 12u;
    int domain_sel = -1;
    int method_sel = 0; /* 0 = both B=1 and MTP+SetTree, 1 = B=1 only, 2 = MTP+SetTree only */
    int cold_start = 0;
    int sanity_only = 0;
    int verify_prefill = 0;
    int eh_order = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--mtp") == 0 && i + 1 < argc) mtp_path = argv[++i];
        else if (strcmp(argv[i], "--ram-budget-mb") == 0 && i + 1 < argc) ram_budget_mb = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) n_threads = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-sweet") == 0 && i + 1 < argc) k_sweet = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--n-tokens") == 0 && i + 1 < argc) n_gen = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--eh-order") == 0 && i + 1 < argc) eh_order = atoi(argv[++i]);
        else if (strcmp(argv[i], "--method") == 0 && i + 1 < argc) method_sel = atoi(argv[++i]);
        else if (strcmp(argv[i], "--cold-start") == 0) cold_start = 1;
        else if (strcmp(argv[i], "--sanity-only") == 0) sanity_only = 1;
        else if (strcmp(argv[i], "--verify-prefill") == 0) verify_prefill = 1;
        else if (strcmp(argv[i], "--domain") == 0 && i + 1 < argc) {
            const char *d = argv[++i];
            if (strcmp(d, "prose") == 0) domain_sel = 0;
            else if (strcmp(d, "code") == 0) domain_sel = 1;
            else if (strcmp(d, "json") == 0) domain_sel = 2;
        }
    }

    omp_set_num_threads((int)n_threads);
    if (cold_start) drop_page_cache(model_path);

    MtpBlk64 *mtp = NULL;
    if (strcmp(mtp_path, "none") != 0) {
        mtp = mtp_load(mtp_path, max_ctx);
        if (!mtp) return 1;
    }

    char err[256] = {0};
    AsiPlanner *planner = asi_planner_create_ex(model_path, ram_budget_mb, max_ctx, k_sweet, n_threads, 0, err, sizeof(err));
    if (!planner) {
        fprintf(stderr, "Planner init failed: %s\n", err[0] ? err : "unknown");
        mtp_free(mtp);
        return 1;
    }

    const AsiV2Cartridge *cart = asi_planner_cartridge(planner);
    const AsiV2SectionEntry *tsec = asi_v2_find_section(cart, ASI_SEC_TOKENIZER);
    LilaAsiTokenizer *tok = lila_asi_tok_create_from_json((const char *)(cart->base + tsec->offset), (size_t)tsec->size);

    if (verify_prefill) {
        int32_t pids[T3_MAX_PROMPT];
        int32_t np = lila_asi_tok_encode(tok, DOMAIN_PROMPTS[2], strlen(DOMAIN_PROMPTS[2]),
                                         LILA_ASI_TOK_ENCODE_RAW, pids, T3_MAX_PROMPT);
        AsiGraphVM *vm = asi_planner_vm(planner);
        uint32_t V = cart->config.vocab_size;
        uint32_t H = cart->config.hidden_size;
        float *l_seq = (float *)malloc((size_t)V * sizeof(float));
        float *l_bat = (float *)malloc((size_t)V * sizeof(float));
        float *h_seq = (float *)malloc((size_t)H * sizeof(float));
        float *h_bat = (float *)malloc((size_t)H * sizeof(float));
        asi_graph_vm_reset(vm);
        for (int32_t i = 0; i < np; ++i) {
            asi_graph_vm_forward_token(vm, pids[i], (uint32_t)i, (i + 1 == np) ? l_seq : NULL);
        }
        memcpy(h_seq, asi_graph_vm_get_hidden_x(vm), (size_t)H * sizeof(float));
        int32_t tok_seq = argmax_f32(l_seq, V);

        asi_graph_vm_reset(vm);
        uint32_t max_chunk = (k_sweet > 0u && k_sweet < 16u) ? k_sweet : 16u;
        uint32_t pos = 0;
        while (pos + 1u < (uint32_t)np) {
            uint32_t rem = ((uint32_t)np - 1u) - pos;
            uint32_t chunk = (rem < max_chunk) ? rem : max_chunk;
            asi_graph_vm_forward_batch(vm, pids + pos, chunk, pos, 0, NULL);
            pos += chunk;
        }
        asi_graph_vm_forward_token(vm, pids[np - 1], pos, l_bat);
        memcpy(h_bat, asi_graph_vm_get_hidden_x(vm), (size_t)H * sizeof(float));
        int32_t tok_bat = argmax_f32(l_bat, V);

        float max_ldiff = 0.0f, max_hdiff = 0.0f;
        for (uint32_t i = 0; i < V; ++i) {
            float d = fabsf(l_seq[i] - l_bat[i]);
            if (d > max_ldiff) max_ldiff = d;
        }
        for (uint32_t i = 0; i < H; ++i) {
            float d = fabsf(h_seq[i] - h_bat[i]);
            if (d > max_hdiff) max_hdiff = d;
        }
        printf("VERIFY_PREFILL np=%d chunk<=%u tok_seq=%d tok_bat=%d match=%d max_logit_diff=%.6g max_h_diff=%.6g\n",
               np, max_chunk, tok_seq, tok_bat, (tok_seq == tok_bat) ? 1 : 0, max_ldiff, max_hdiff);
        free(l_seq); free(l_bat); free(h_seq); free(h_bat);
        lila_asi_tok_free(tok);
        asi_planner_free(planner);
        mtp_free(mtp);
        return (tok_seq == tok_bat) ? 0 : 1;
    }

    if (sanity_only) {
        const char *sp = "The capital of France is";
        int32_t pids[64];
        int32_t np = lila_asi_tok_encode(tok, sp, strlen(sp), LILA_ASI_TOK_ENCODE_RAW, pids, 64);
        run_sanity(planner, mtp, pids, (uint32_t)np, 6u);
        lila_asi_tok_free(tok);
        asi_planner_free(planner);
        mtp_free(mtp);
        return 0;
    }

    int d_start = (domain_sel < 0) ? 0 : domain_sel;
    int d_end   = (domain_sel < 0) ? 2 : domain_sel;

    for (int d = d_start; d <= d_end; ++d) {
        int32_t pids[T3_MAX_PROMPT];
        int32_t np = lila_asi_tok_encode(tok, DOMAIN_PROMPTS[d], strlen(DOMAIN_PROMPTS[d]),
                                         LILA_ASI_TOK_ENCODE_RAW, pids, T3_MAX_PROMPT);
        printf("\n=== DOMAIN=%s prompt_tokens=%d n_gen=%u k_sweet=%u eh_order=%d ===\n",
               DOMAIN_NAMES[d], np, n_gen, k_sweet, eh_order);

        T3Result r1, r2;
        int32_t *ref_ptr = NULL;
        if (method_sel == 0 || method_sel == 1) {
            if (cold_start) drop_page_cache(model_path);
            run_method(planner, mtp, pids, (uint32_t)np, n_gen, k_sweet, 0, eh_order, NULL, &r1);
            ref_ptr = r1.gen_tokens;
            printf("T3_RESULT domain=%s method=1_B1_baseline k=1 n_gen=%u sweeps=%u prefill_s=%.4f gen_s=%.4f acc_tok_s=%.4f eff_tok_sweep=%.4f quartz_hit=%.4f%% ring_hit=%.4f%% ssd_mb=%.2f ssd_mb_s=%.1f vmhwm_mb=%.1f majflt=%ld cold_pct=%.2f%% parity_mismatch=%u\n",
                   DOMAIN_NAMES[d], n_gen, r1.n_sweeps, r1.prefill_s, r1.gen_s, r1.accepted_tok_s,
                   r1.eff_tok_per_sweep, r1.quartz_byte_hit_pct, r1.ring_byte_hit_pct,
                   r1.ssd_mb, r1.ssd_mb_s, r1.vmhwm_mb, r1.majflt, r1.cold_pct, r1.parity_mismatch);
            char dec_buf[4096];
            int32_t dec_len = lila_asi_tok_decode(tok, r1.gen_tokens, n_gen, dec_buf, sizeof(dec_buf) - 1u);
            if (dec_len >= 0 && (size_t)dec_len < sizeof(dec_buf)) dec_buf[dec_len] = '\0';
            else dec_buf[0] = '\0';
            printf("T3_TEXT domain=%s method=1_B1_baseline text=<<<%s>>>\n", DOMAIN_NAMES[d], dec_buf);
        }
        if (method_sel == 0 || method_sel == 2) {
            if (cold_start) drop_page_cache(model_path);
            run_method(planner, mtp, pids, (uint32_t)np, n_gen, k_sweet, 1, eh_order, ref_ptr, &r2);
            double spd = (method_sel == 0 && r2.gen_s > 0.0) ? (r1.gen_s / r2.gen_s) : 0.0;
            double top1_pct = r2.mtp_1step_total ? (100.0 * r2.mtp_1step_top1 / r2.mtp_1step_total) : 0.0;
            double top3_pct = r2.mtp_1step_total ? (100.0 * r2.mtp_1step_top3 / r2.mtp_1step_total) : 0.0;
            double multi_pct = r2.mtp_multi_total ? (100.0 * r2.mtp_multi_hits / r2.mtp_multi_total) : 0.0;
            printf("T3_RESULT domain=%s method=2_MTP_SetTree k=%u n_gen=%u sweeps=%u prefill_s=%.4f gen_s=%.4f acc_tok_s=%.4f speedup=%.3fx eff_tok_sweep=%.4f dedup_ratio=%.4f draft_ms=%.2f mtp_top1=%.1f%% mtp_top3=%.1f%% mtp_multi=%.1f%% quartz_hit=%.4f%% ring_hit=%.4f%% ssd_mb=%.2f ssd_mb_s=%.1f vmhwm_mb=%.1f majflt=%ld cold_pct=%.2f%% parity_mismatch=%u\n",
                   DOMAIN_NAMES[d], k_sweet, n_gen, r2.n_sweeps, r2.prefill_s, r2.gen_s, r2.accepted_tok_s,
                   spd, r2.eff_tok_per_sweep, r2.dedup_ratio, r2.mtp_draft_ms_avg,
                   top1_pct, top3_pct, multi_pct,
                   r2.quartz_byte_hit_pct, r2.ring_byte_hit_pct,
                   r2.ssd_mb, r2.ssd_mb_s, r2.vmhwm_mb, r2.majflt, r2.cold_pct, r2.parity_mismatch);
            char dec_buf[4096];
            int32_t dec_len = lila_asi_tok_decode(tok, r2.gen_tokens, n_gen, dec_buf, sizeof(dec_buf) - 1u);
            if (dec_len >= 0 && (size_t)dec_len < sizeof(dec_buf)) dec_buf[dec_len] = '\0';
            else dec_buf[0] = '\0';
            printf("T3_TEXT domain=%s method=2_MTP_SetTree text=<<<%s>>>\n", DOMAIN_NAMES[d], dec_buf);
        }
    }

    lila_asi_tok_free(tok);
    asi_planner_free(planner);
    mtp_free(mtp);
    return 0;
}
