#include "e08_common.h"

/*
 * Exp 8A: Quantized (Q8_0 & Q4_0) Paged KV Cache + Streaming Sink Eviction
 *
 * Clean portable C11 with Scalar reference + AVX2/FMA/F16C SIMD paths
 * (+ ARM NEON conditional dispatch hook).
 *
 * Features:
 *   - True dynamic Paged KV Block Table (page_size = 32 tokens, no upfront max_ctx calloc)
 *   - Formats: FP16 (2 B/elem), Q8_0 (34 B / 32 elems = 1.0625 B/elem),
 *              Q4_0 (18 B / 32 elems = 0.5625 B/elem)
 *   - Streaming Sink Eviction: n_sink = 4 pinned initial tokens + sliding ring window W,
 *     zero-copy O(1) page recycling via free-list
 *   - Page-tiled GQA online softmax (reads K, V once across all Q heads per KV head)
 *   - Benchmarks across Llama-3-8B, Qwen3-4B, Gemma-2-2B, Qwen3.5-0.8B at 4K / 16K / 64K
 */

#define KV_PAGE_SIZE 32u
#define KV_BLK_ELEMS 32u
#define KV_MAX_GQA   8u
#define KV_MAX_HD    256u

typedef enum {
    KV_FMT_FP16 = 0,
    KV_FMT_Q8_0 = 1,
    KV_FMT_Q4_0 = 2,
} KvFormat;

static const char *kv_fmt_name(KvFormat fmt) {
    switch (fmt) {
        case KV_FMT_FP16: return "FP16";
        case KV_FMT_Q8_0: return "Q8_0";
        case KV_FMT_Q4_0: return "Q4_0";
        default:          return "UNKNOWN";
    }
}

static size_t kv_bytes_per_vec(KvFormat fmt, uint32_t head_dim) {
    uint32_t n_blk = head_dim / KV_BLK_ELEMS;
    switch (fmt) {
        case KV_FMT_FP16: return (size_t)head_dim * 2u;
        case KV_FMT_Q8_0: return (size_t)n_blk * (2u + 32u);
        case KV_FMT_Q4_0: return (size_t)n_blk * (2u + 16u);
        default:          return 0u;
    }
}

/*
 * Paged KV Page: stores K and V for `page_size` tokens x `n_kv_heads` x `head_dim`.
 * Layout per page is head-major: [kv_head][token_in_page][...], so GQA decoding
 * for a given kv_head streams sequentially over contiguous cache lines.
 */
typedef struct KvPage {
    struct KvPage *next_free;
    uint16_t *k_scales; /* [n_kv_heads][page_size][n_blks] (unused for FP16) */
    uint16_t *v_scales; /* [n_kv_heads][page_size][n_blks] (unused for FP16) */
    uint8_t  *k_data;   /* FP16: uint16_t[...], Q8_0: int8_t[...], Q4_0: uint8_t[hd/2] */
    uint8_t  *v_data;
    size_t    alloc_bytes;
} KvPage;

typedef struct {
    KvFormat fmt;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t n_blks;
    uint32_t page_size;
    uint32_t n_sink;
    uint32_t window_cap;     /* 0 = unbounded growth, >0 = sliding ring max tokens */

    KvPage  *sink_page;      /* dedicated pinned page holding first n_sink tokens */
    uint32_t sink_count;

    KvPage **ring_pages;     /* circular buffer of page pointers (grows dynamically) */
    uint32_t ring_cap;
    uint32_t ring_head_pg;
    uint32_t ring_head_slot; /* first live token offset inside ring_pages[ring_head_pg] */
    uint32_t ring_tail_pg;
    uint32_t ring_tail_slot; /* next free slot in ring_pages[ring_tail_pg] (0..page_size) */
    uint32_t ring_n_pages;   /* active pages in ring */
    uint32_t ring_len;       /* active tokens in ring */

    KvPage  *free_list;
    uint64_t pages_alloced;
    uint64_t pages_recycled;
    uint64_t tokens_evicted;
    uint64_t total_seen;
    size_t   peak_page_bytes;
    size_t   curr_page_bytes;
} PagedKvCache;

static KvPage *kv_page_create(KvFormat fmt, uint32_t n_kv_heads, uint32_t head_dim, uint32_t page_size) {
    KvPage *pg = (KvPage *)calloc(1, sizeof(KvPage));
    if (!pg) return NULL;
    uint32_t n_blks = head_dim / KV_BLK_ELEMS;
    size_t vec_q_bytes = (fmt == KV_FMT_FP16) ? ((size_t)head_dim * 2u)
                       : (fmt == KV_FMT_Q8_0) ? (size_t)head_dim
                                              : ((size_t)head_dim / 2u);
    size_t k_q_sz = (size_t)n_kv_heads * page_size * vec_q_bytes;
    size_t s_sz   = (fmt == KV_FMT_FP16) ? 0u : ((size_t)n_kv_heads * page_size * n_blks * sizeof(uint16_t));

    pg->k_data = (uint8_t *)e08_aligned_alloc(32u, k_q_sz);
    pg->v_data = (uint8_t *)e08_aligned_alloc(32u, k_q_sz);
    if (!pg->k_data || !pg->v_data) {
        e08_aligned_free(pg->k_data);
        e08_aligned_free(pg->v_data);
        free(pg);
        return NULL;
    }
    if (s_sz > 0u) {
        pg->k_scales = (uint16_t *)e08_aligned_alloc(32u, s_sz);
        pg->v_scales = (uint16_t *)e08_aligned_alloc(32u, s_sz);
        if (!pg->k_scales || !pg->v_scales) {
            e08_aligned_free(pg->k_scales);
            e08_aligned_free(pg->v_scales);
            e08_aligned_free(pg->k_data);
            e08_aligned_free(pg->v_data);
            free(pg);
            return NULL;
        }
    }
    pg->alloc_bytes = sizeof(KvPage) + 2u * k_q_sz + 2u * s_sz;
    return pg;
}

static void kv_page_destroy(KvPage *pg) {
    if (!pg) return;
    e08_aligned_free(pg->k_scales);
    e08_aligned_free(pg->v_scales);
    e08_aligned_free(pg->k_data);
    e08_aligned_free(pg->v_data);
    free(pg);
}

static PagedKvCache *paged_kv_create(KvFormat fmt,
                                     uint32_t n_kv_heads,
                                     uint32_t head_dim,
                                     uint32_t page_size,
                                     uint32_t n_sink,
                                     uint32_t window_cap) {
    if (head_dim == 0u || (head_dim % KV_BLK_ELEMS) != 0u || page_size == 0u) return NULL;
    PagedKvCache *c = (PagedKvCache *)calloc(1, sizeof(PagedKvCache));
    if (!c) return NULL;
    c->fmt = fmt;
    c->n_kv_heads = n_kv_heads;
    c->head_dim = head_dim;
    c->n_blks = head_dim / KV_BLK_ELEMS;
    c->page_size = page_size;
    c->n_sink = n_sink;
    c->window_cap = window_cap;
    /* Start with tiny 16-entry ring directory; grows dynamically on demand */
    c->ring_cap = 16u;
    c->ring_pages = (KvPage **)calloc(c->ring_cap, sizeof(KvPage *));
    if (!c->ring_pages) {
        free(c);
        return NULL;
    }
    return c;
}

static void paged_kv_destroy(PagedKvCache *c) {
    if (!c) return;
    kv_page_destroy(c->sink_page);
    for (uint32_t i = 0u; i < c->ring_n_pages; ++i) {
        uint32_t idx = (c->ring_head_pg + i) % c->ring_cap;
        kv_page_destroy(c->ring_pages[idx]);
    }
    KvPage *fl = c->free_list;
    while (fl) {
        KvPage *nxt = fl->next_free;
        kv_page_destroy(fl);
        fl = nxt;
    }
    free(c->ring_pages);
    free(c);
}

static KvPage *paged_kv_acquire_page(PagedKvCache *c) {
    if (c->free_list) {
        KvPage *pg = c->free_list;
        c->free_list = pg->next_free;
        pg->next_free = NULL;
        return pg;
    }
    KvPage *pg = kv_page_create(c->fmt, c->n_kv_heads, c->head_dim, c->page_size);
    if (!pg) return NULL;
    c->pages_alloced++;
    c->curr_page_bytes += pg->alloc_bytes;
    if (c->curr_page_bytes > c->peak_page_bytes) c->peak_page_bytes = c->curr_page_bytes;
    return pg;
}

static int paged_kv_grow_ring(PagedKvCache *c) {
    uint32_t new_cap = c->ring_cap * 2u;
    KvPage **np = (KvPage **)calloc(new_cap, sizeof(KvPage *));
    if (!np) return -1;
    for (uint32_t i = 0u; i < c->ring_n_pages; ++i) {
        np[i] = c->ring_pages[(c->ring_head_pg + i) % c->ring_cap];
    }
    free(c->ring_pages);
    c->ring_pages = np;
    c->ring_cap = new_cap;
    c->ring_head_pg = 0u;
    c->ring_tail_pg = (c->ring_n_pages > 0u) ? (c->ring_n_pages - 1u) : 0u;
    return 0;
}

/* ─────────────────────────── Quantize / Store Helpers ─────────────────────────── */

static void quantize_vec_q8_0(const float *src, uint32_t dim, int8_t *dst_q, uint16_t *dst_s) {
    uint32_t nb = dim / KV_BLK_ELEMS;
    for (uint32_t b = 0u; b < nb; ++b) {
        const float *xb = src + (size_t)b * KV_BLK_ELEMS;
        float amax = 0.0f;
        for (uint32_t i = 0u; i < KV_BLK_ELEMS; ++i) {
            float av = fabsf(xb[i]);
            if (av > amax) amax = av;
        }
        float d = amax / 127.0f;
        float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        dst_s[b] = e08_f32_to_f16(d);
        int8_t *qb = dst_q + (size_t)b * KV_BLK_ELEMS;
        for (uint32_t i = 0u; i < KV_BLK_ELEMS; ++i) {
            int v = (int)lrintf(xb[i] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            qb[i] = (int8_t)v;
        }
    }
}

static void quantize_vec_q4_0(const float *src, uint32_t dim, uint8_t *dst_q, uint16_t *dst_s) {
    uint32_t nb = dim / KV_BLK_ELEMS;
    for (uint32_t b = 0u; b < nb; ++b) {
        const float *xb = src + (size_t)b * KV_BLK_ELEMS;
        float amax = 0.0f;
        int max_idx = 0;
        for (uint32_t i = 0u; i < KV_BLK_ELEMS; ++i) {
            float av = fabsf(xb[i]);
            if (av > amax) {
                amax = av;
                max_idx = (int)i;
            }
        }
        /* Match GGML Q4_0 signed range [-8, +7] using signed max / -8 */
        float d = (amax > 0.0f) ? (xb[max_idx] / -8.0f) : 0.0f;
        if (d == 0.0f) d = amax / 7.5f;
        float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        dst_s[b] = e08_f32_to_f16(d);
        uint8_t *qb = dst_q + (size_t)b * 16u;
        for (uint32_t j = 0u; j < 16u; ++j) {
            int q0 = (int)floorf(xb[j] * id + 8.5f);
            int q1 = (int)floorf(xb[j + 16u] * id + 8.5f);
            if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
            qb[j] = (uint8_t)((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
        }
    }
}

static void kv_page_write_token(KvPage *pg,
                                KvFormat fmt,
                                uint32_t n_kv_heads,
                                uint32_t head_dim,
                                uint32_t page_size,
                                uint32_t slot,
                                const float *k_tok,
                                const float *v_tok) {
    uint32_t n_blks = head_dim / KV_BLK_ELEMS;
    for (uint32_t h = 0u; h < n_kv_heads; ++h) {
        const float *kh = k_tok + (size_t)h * head_dim;
        const float *vh = v_tok + (size_t)h * head_dim;
        size_t tok_idx = (size_t)h * page_size + slot;

        if (fmt == KV_FMT_FP16) {
            uint16_t *kd = (uint16_t *)pg->k_data + tok_idx * head_dim;
            uint16_t *vd = (uint16_t *)pg->v_data + tok_idx * head_dim;
            for (uint32_t d = 0u; d < head_dim; ++d) {
                kd[d] = e08_f32_to_f16(kh[d]);
                vd[d] = e08_f32_to_f16(vh[d]);
            }
        } else if (fmt == KV_FMT_Q8_0) {
            int8_t *kd = (int8_t *)pg->k_data + tok_idx * head_dim;
            int8_t *vd = (int8_t *)pg->v_data + tok_idx * head_dim;
            uint16_t *ks = pg->k_scales + tok_idx * n_blks;
            uint16_t *vs = pg->v_scales + tok_idx * n_blks;
            quantize_vec_q8_0(kh, head_dim, kd, ks);
            quantize_vec_q8_0(vh, head_dim, vd, vs);
        } else {
            uint8_t *kd = pg->k_data + tok_idx * (head_dim / 2u);
            uint8_t *vd = pg->v_data + tok_idx * (head_dim / 2u);
            uint16_t *ks = pg->k_scales + tok_idx * n_blks;
            uint16_t *vs = pg->v_scales + tok_idx * n_blks;
            quantize_vec_q4_0(kh, head_dim, kd, ks);
            quantize_vec_q4_0(vh, head_dim, vd, vs);
        }
    }
}

static int paged_kv_append(PagedKvCache *c, const float *k_tok, const float *v_tok) {
    if (c->sink_count < c->n_sink) {
        if (!c->sink_page) {
            c->sink_page = paged_kv_acquire_page(c);
            if (!c->sink_page) return -1;
        }
        kv_page_write_token(c->sink_page, c->fmt, c->n_kv_heads, c->head_dim,
                            c->page_size, c->sink_count, k_tok, v_tok);
        c->sink_count++;
        c->total_seen++;
        return 0;
    }

    /* Streaming Sink Eviction: O(1) ring advance & zero-copy page recycle */
    if (c->window_cap > 0u && c->ring_len == c->window_cap) {
        c->ring_head_slot++;
        c->ring_len--;
        c->tokens_evicted++;
        if (c->ring_head_slot == c->page_size) {
            KvPage *old_pg = c->ring_pages[c->ring_head_pg];
            c->ring_pages[c->ring_head_pg] = NULL;
            c->ring_head_pg = (c->ring_head_pg + 1u) % c->ring_cap;
            c->ring_head_slot = 0u;
            c->ring_n_pages--;
            old_pg->next_free = c->free_list;
            c->free_list = old_pg;
            c->pages_recycled++;
        }
    }

    if (c->ring_n_pages == 0u || c->ring_tail_slot == c->page_size) {
        if (c->ring_n_pages == c->ring_cap) {
            if (paged_kv_grow_ring(c) != 0) return -1;
        }
        KvPage *pg = paged_kv_acquire_page(c);
        if (!pg) return -1;
        uint32_t new_idx = (c->ring_head_pg + c->ring_n_pages) % c->ring_cap;
        c->ring_pages[new_idx] = pg;
        c->ring_tail_pg = new_idx;
        c->ring_tail_slot = 0u;
        c->ring_n_pages++;
    }

    kv_page_write_token(c->ring_pages[c->ring_tail_pg], c->fmt, c->n_kv_heads,
                        c->head_dim, c->page_size, c->ring_tail_slot, k_tok, v_tok);
    c->ring_tail_slot++;
    c->ring_len++;
    c->total_seen++;
    return 0;
}

/* ─────────────────────────── Dot & V-Accumulate Kernels ─────────────────────────── */

static float dot_fp16_scalar(const float *q, const uint16_t *k_f16, uint32_t hd) {
    float sum = 0.0f;
    for (uint32_t d = 0u; d < hd; ++d) {
        sum += q[d] * e08_f16_to_f32_scalar(k_f16[d]);
    }
    return sum;
}

static void accum_v_fp16_scalar(float *acc, const uint16_t *v_f16, float w, uint32_t hd) {
    for (uint32_t d = 0u; d < hd; ++d) {
        acc[d] += w * e08_f16_to_f32_scalar(v_f16[d]);
    }
}

static float dot_q8_0_scalar(const int8_t *q_q8, const uint16_t *q_sc,
                             const int8_t *k_q8, const uint16_t *k_sc, uint32_t n_blks) {
    float sum = 0.0f;
    for (uint32_t b = 0u; b < n_blks; ++b) {
        int32_t idot = 0;
        const int8_t *qb = q_q8 + b * 32u;
        const int8_t *kb = k_q8 + b * 32u;
        for (uint32_t i = 0u; i < 32u; ++i) {
            idot += (int32_t)qb[i] * (int32_t)kb[i];
        }
        sum += (float)idot * e08_f16_to_f32_scalar(q_sc[b]) * e08_f16_to_f32_scalar(k_sc[b]);
    }
    return sum;
}

static void accum_v_q8_0_scalar(float *acc, const int8_t *v_q8, const uint16_t *v_sc,
                                float w, uint32_t n_blks) {
    for (uint32_t b = 0u; b < n_blks; ++b) {
        float ws = w * e08_f16_to_f32_scalar(v_sc[b]);
        const int8_t *vb = v_q8 + b * 32u;
        float *ab = acc + b * 32u;
        for (uint32_t i = 0u; i < 32u; ++i) {
            ab[i] += ws * (float)vb[i];
        }
    }
}

static float dot_q4_0_scalar(const int8_t *q_q8, const uint16_t *q_sc, const int32_t *q_bsum,
                             const uint8_t *k_q4, const uint16_t *k_sc, uint32_t n_blks) {
    float sum = 0.0f;
    for (uint32_t b = 0u; b < n_blks; ++b) {
        int32_t idot = 0;
        const int8_t *qb = q_q8 + b * 32u;
        const uint8_t *kb = k_q4 + b * 16u;
        for (uint32_t j = 0u; j < 16u; ++j) {
            uint8_t packed = kb[j];
            int32_t lo = (int32_t)(packed & 0x0Fu);
            int32_t hi = (int32_t)(packed >> 4);
            idot += lo * (int32_t)qb[j] + hi * (int32_t)qb[j + 16u];
        }
        idot -= 8 * q_bsum[b];
        sum += (float)idot * e08_f16_to_f32_scalar(q_sc[b]) * e08_f16_to_f32_scalar(k_sc[b]);
    }
    return sum;
}

static void accum_v_q4_0_scalar(float *acc, const uint8_t *v_q4, const uint16_t *v_sc,
                                float w, uint32_t n_blks) {
    for (uint32_t b = 0u; b < n_blks; ++b) {
        float ws = w * e08_f16_to_f32_scalar(v_sc[b]);
        const uint8_t *vb = v_q4 + b * 16u;
        float *ab = acc + b * 32u;
        for (uint32_t j = 0u; j < 16u; ++j) {
            uint8_t packed = vb[j];
            int32_t lo = (int32_t)(packed & 0x0Fu) - 8;
            int32_t hi = (int32_t)(packed >> 4) - 8;
            ab[j]       += ws * (float)lo;
            ab[j + 16u] += ws * (float)hi;
        }
    }
}

#if E08_HAS_AVX2

static float dot_fp16_avx2(const float *q, const uint16_t *k_f16, uint32_t hd) {
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t d = 0u; d < hd; d += 8u) {
        __m256 vq = _mm256_loadu_ps(q + d);
        __m256 vk = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k_f16 + d)));
        acc = _mm256_fmadd_ps(vq, vk, acc);
    }
    return e08_hsum_avx2(acc);
}

static void accum_v_fp16_avx2(float *acc, const uint16_t *v_f16, float w, uint32_t hd) {
    __m256 vw = _mm256_set1_ps(w);
    for (uint32_t d = 0u; d < hd; d += 8u) {
        __m256 va = _mm256_loadu_ps(acc + d);
        __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v_f16 + d)));
        _mm256_storeu_ps(acc + d, _mm256_fmadd_ps(vw, vv, va));
    }
}

static float dot_q8_0_avx2(const int8_t *q_q8, const uint16_t *q_sc,
                           const int8_t *k_q8, const uint16_t *k_sc, uint32_t n_blks) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t b = 0u; b < n_blks; ++b) {
        __m256i vq = _mm256_loadu_si256((const __m256i *)(q_q8 + b * 32u));
        __m256i vk = _mm256_load_si256((const __m256i *)(k_q8 + b * 32u));
        __m256i ak = _mm256_abs_epi8(vk);
        __m256i sq = _mm256_sign_epi8(vq, vk);
        __m256i p16 = _mm256_maddubs_epi16(ak, sq);
        __m256i p32 = _mm256_madd_epi16(p16, ones16);
        float sc = _cvtsh_ss(q_sc[b]) * _cvtsh_ss(k_sc[b]);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(sc), acc);
    }
    return e08_hsum_avx2(acc);
}

static void accum_v_q8_0_avx2(float *acc, const int8_t *v_q8, const uint16_t *v_sc,
                              float w, uint32_t n_blks) {
    for (uint32_t b = 0u; b < n_blks; ++b) {
        __m256 vws = _mm256_set1_ps(w * _cvtsh_ss(v_sc[b]));
        const int8_t *vb = v_q8 + b * 32u;
        float *ab = acc + b * 32u;
        for (uint32_t s = 0u; s < 32u; s += 8u) {
            __m128i v8 = _mm_loadl_epi64((const __m128i *)(vb + s));
            __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v8));
            __m256 va = _mm256_loadu_ps(ab + s);
            _mm256_storeu_ps(ab + s, _mm256_fmadd_ps(vws, vf, va));
        }
    }
}

static float dot_q4_0_avx2(const int8_t *q_q8, const uint16_t *q_sc, const int32_t *q_bsum,
                           const uint8_t *k_q4, const uint16_t *k_sc, uint32_t n_blks) {
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    float total = 0.0f;
    for (uint32_t b = 0u; b < n_blks; ++b) {
        __m128i packed = _mm_loadu_si128((const __m128i *)(k_q4 + b * 16u));
        __m128i u_lo = _mm_and_si128(packed, mask_lo);
        __m128i u_hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo);
        __m256i ku = _mm256_set_m128i(u_hi, u_lo);
        __m256i qv = _mm256_loadu_si256((const __m256i *)(q_q8 + b * 32u));
        __m256i p16 = _mm256_maddubs_epi16(ku, qv);
        __m256i p32 = _mm256_madd_epi16(p16, ones16);
        int32_t tmp[8];
        _mm256_storeu_si256((__m256i *)tmp, p32);
        int32_t idot = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
        idot -= 8 * q_bsum[b];
        total += (float)idot * _cvtsh_ss(q_sc[b]) * _cvtsh_ss(k_sc[b]);
    }
    return total;
}

static void accum_v_q4_0_avx2(float *acc, const uint8_t *v_q4, const uint16_t *v_sc,
                              float w, uint32_t n_blks) {
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i eight8  = _mm_set1_epi8(8);
    for (uint32_t b = 0u; b < n_blks; ++b) {
        __m256 vws = _mm256_set1_ps(w * _cvtsh_ss(v_sc[b]));
        __m128i packed = _mm_loadu_si128((const __m128i *)(v_q4 + b * 16u));
        __m128i v_lo = _mm_sub_epi8(_mm_and_si128(packed, mask_lo), eight8);
        __m128i v_hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo), eight8);
        float *ab = acc + b * 32u;

        __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_lo));
        __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_lo, 8)));
        __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v_hi));
        __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v_hi, 8)));

        _mm256_storeu_ps(ab +  0u, _mm256_fmadd_ps(vws, f0, _mm256_loadu_ps(ab +  0u)));
        _mm256_storeu_ps(ab +  8u, _mm256_fmadd_ps(vws, f1, _mm256_loadu_ps(ab +  8u)));
        _mm256_storeu_ps(ab + 16u, _mm256_fmadd_ps(vws, f2, _mm256_loadu_ps(ab + 16u)));
        _mm256_storeu_ps(ab + 24u, _mm256_fmadd_ps(vws, f3, _mm256_loadu_ps(ab + 24u)));
    }
}

#elif E08_HAS_NEON

/* Structural ARM NEON fallback path for non-x86 builds */
static float dot_fp16_neon(const float *q, const uint16_t *k_f16, uint32_t hd) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (uint32_t d = 0u; d < hd; d += 4u) {
        float tmp[4];
        for (uint32_t j = 0u; j < 4u; ++j) tmp[j] = e08_f16_to_f32_scalar(k_f16[d + j]);
        acc = vmlaq_f32(acc, vld1q_f32(q + d), vld1q_f32(tmp));
    }
    return vaddvq_f32(acc);
}

#endif

/* ─────────────────────────── Page-Tiled GQA Attention ─────────────────────────── */

typedef struct {
    const PagedKvCache *kv;
    const float *q;       /* [n_heads, head_dim] */
    float *out;           /* [n_heads, head_dim] */
    uint32_t n_heads;
    float scale;
    int use_avx2;
    _Alignas(64) atomic_uint next_kvh;
} GqaAttnCtx;

static void gqa_eval_page(const PagedKvCache *kv,
                          const KvPage *pg,
                          uint32_t kv_h,
                          uint32_t slot_beg,
                          uint32_t slot_end,
                          uint32_t g_count,
                          const float *q_group,
                          const int8_t *q_q8_group,
                          const uint16_t *q_sc_group,
                          const int32_t *q_bsum_group,
                          float scale,
                          int use_avx2,
                          float m_state[KV_MAX_GQA],
                          float l_state[KV_MAX_GQA],
                          float acc_state[KV_MAX_GQA][KV_MAX_HD]) {
    const uint32_t hd = kv->head_dim;
    const uint32_t n_blks = kv->n_blks;
    const uint32_t psize = kv->page_size;
    const size_t base_tok = (size_t)kv_h * psize;
    const uint32_t n_tok = slot_end - slot_beg;
    if (n_tok == 0u) return;

    float scores[KV_MAX_GQA][KV_PAGE_SIZE];

    for (uint32_t s = 0u; s < n_tok; ++s) {
        size_t ti = base_tok + slot_beg + s;
        if (kv->fmt == KV_FMT_FP16) {
            const uint16_t *kf = (const uint16_t *)pg->k_data + ti * hd;
            for (uint32_t g = 0u; g < g_count; ++g) {
                float dot = 0.0f;
#if E08_HAS_AVX2
                if (use_avx2) dot = dot_fp16_avx2(q_group + (size_t)g * hd, kf, hd);
                else          dot = dot_fp16_scalar(q_group + (size_t)g * hd, kf, hd);
#elif E08_HAS_NEON
                (void)use_avx2;
                dot = dot_fp16_neon(q_group + (size_t)g * hd, kf, hd);
#else
                (void)use_avx2;
                dot = dot_fp16_scalar(q_group + (size_t)g * hd, kf, hd);
#endif
                scores[g][s] = dot * scale;
            }
        } else if (kv->fmt == KV_FMT_Q8_0) {
            const int8_t *kq = (const int8_t *)pg->k_data + ti * hd;
            const uint16_t *ks = pg->k_scales + ti * n_blks;
            for (uint32_t g = 0u; g < g_count; ++g) {
                float dot = 0.0f;
#if E08_HAS_AVX2
                if (use_avx2) dot = dot_q8_0_avx2(q_q8_group + (size_t)g * hd, q_sc_group + (size_t)g * n_blks, kq, ks, n_blks);
                else          dot = dot_q8_0_scalar(q_q8_group + (size_t)g * hd, q_sc_group + (size_t)g * n_blks, kq, ks, n_blks);
#else
                dot = dot_q8_0_scalar(q_q8_group + (size_t)g * hd, q_sc_group + (size_t)g * n_blks, kq, ks, n_blks);
#endif
                scores[g][s] = dot * scale;
            }
        } else {
            const uint8_t *kq = pg->k_data + ti * (hd / 2u);
            const uint16_t *ks = pg->k_scales + ti * n_blks;
            for (uint32_t g = 0u; g < g_count; ++g) {
                float dot = 0.0f;
#if E08_HAS_AVX2
                if (use_avx2) dot = dot_q4_0_avx2(q_q8_group + (size_t)g * hd, q_sc_group + (size_t)g * n_blks, q_bsum_group + (size_t)g * n_blks, kq, ks, n_blks);
                else          dot = dot_q4_0_scalar(q_q8_group + (size_t)g * hd, q_sc_group + (size_t)g * n_blks, q_bsum_group + (size_t)g * n_blks, kq, ks, n_blks);
#else
                dot = dot_q4_0_scalar(q_q8_group + (size_t)g * hd, q_sc_group + (size_t)g * n_blks, q_bsum_group + (size_t)g * n_blks, kq, ks, n_blks);
#endif
                scores[g][s] = dot * scale;
            }
        }
    }

    float weights[KV_MAX_GQA][KV_PAGE_SIZE];
    for (uint32_t g = 0u; g < g_count; ++g) {
        float pg_max = scores[g][0];
        for (uint32_t s = 1u; s < n_tok; ++s) {
            if (scores[g][s] > pg_max) pg_max = scores[g][s];
        }
        float new_m = (m_state[g] > pg_max) ? m_state[g] : pg_max;
        float rescale = isfinite(m_state[g]) ? expf(m_state[g] - new_m) : 0.0f;
        if (rescale != 1.0f && l_state[g] > 0.0f) {
            for (uint32_t d = 0u; d < hd; ++d) acc_state[g][d] *= rescale;
            l_state[g] *= rescale;
        }
        float w_sum = 0.0f;
        for (uint32_t s = 0u; s < n_tok; ++s) {
            float w = expf(scores[g][s] - new_m);
            weights[g][s] = w;
            w_sum += w;
        }
        m_state[g] = new_m;
        l_state[g] += w_sum;
    }

    for (uint32_t s = 0u; s < n_tok; ++s) {
        size_t ti = base_tok + slot_beg + s;
        if (kv->fmt == KV_FMT_FP16) {
            const uint16_t *vf = (const uint16_t *)pg->v_data + ti * hd;
            for (uint32_t g = 0u; g < g_count; ++g) {
#if E08_HAS_AVX2
                if (use_avx2) accum_v_fp16_avx2(acc_state[g], vf, weights[g][s], hd);
                else          accum_v_fp16_scalar(acc_state[g], vf, weights[g][s], hd);
#else
                accum_v_fp16_scalar(acc_state[g], vf, weights[g][s], hd);
#endif
            }
        } else if (kv->fmt == KV_FMT_Q8_0) {
            const int8_t *vq = (const int8_t *)pg->v_data + ti * hd;
            const uint16_t *vs = pg->v_scales + ti * n_blks;
            for (uint32_t g = 0u; g < g_count; ++g) {
#if E08_HAS_AVX2
                if (use_avx2) accum_v_q8_0_avx2(acc_state[g], vq, vs, weights[g][s], n_blks);
                else          accum_v_q8_0_scalar(acc_state[g], vq, vs, weights[g][s], n_blks);
#else
                accum_v_q8_0_scalar(acc_state[g], vq, vs, weights[g][s], n_blks);
#endif
            }
        } else {
            const uint8_t *vq = pg->v_data + ti * (hd / 2u);
            const uint16_t *vs = pg->v_scales + ti * n_blks;
            for (uint32_t g = 0u; g < g_count; ++g) {
#if E08_HAS_AVX2
                if (use_avx2) accum_v_q4_0_avx2(acc_state[g], vq, vs, weights[g][s], n_blks);
                else          accum_v_q4_0_scalar(acc_state[g], vq, vs, weights[g][s], n_blks);
#else
                accum_v_q4_0_scalar(acc_state[g], vq, vs, weights[g][s], n_blks);
#endif
            }
        }
    }
}

static void gqa_worker(int tid, int n_threads, void *vctx) {
    (void)tid;
    (void)n_threads;
    GqaAttnCtx *ctx = (GqaAttnCtx *)vctx;
    const PagedKvCache *kv = ctx->kv;
    const uint32_t hd = kv->head_dim;
    const uint32_t n_blks = kv->n_blks;
    const uint32_t g_ratio = ctx->n_heads / kv->n_kv_heads;

    for (;;) {
        uint32_t kvh = atomic_fetch_add_explicit(&ctx->next_kvh, 1u, memory_order_relaxed);
        if (kvh >= kv->n_kv_heads) break;

        uint32_t h_base = kvh * g_ratio;
        const float *qg = ctx->q + (size_t)h_base * hd;
        int8_t q_q8[KV_MAX_GQA * KV_MAX_HD];
        uint16_t q_sc[KV_MAX_GQA * (KV_MAX_HD / KV_BLK_ELEMS)];
        int32_t q_bsum[KV_MAX_GQA * (KV_MAX_HD / KV_BLK_ELEMS)];

        if (kv->fmt != KV_FMT_FP16) {
            for (uint32_t g = 0u; g < g_ratio; ++g) {
                quantize_vec_q8_0(qg + (size_t)g * hd, hd,
                                  q_q8 + (size_t)g * hd,
                                  q_sc + (size_t)g * n_blks);
                if (kv->fmt == KV_FMT_Q4_0) {
                    for (uint32_t b = 0u; b < n_blks; ++b) {
                        int32_t bs = 0;
                        const int8_t *qb = q_q8 + (size_t)g * hd + b * KV_BLK_ELEMS;
                        for (uint32_t i = 0u; i < KV_BLK_ELEMS; ++i) bs += (int32_t)qb[i];
                        q_bsum[(size_t)g * n_blks + b] = bs;
                    }
                }
            }
        }

        float m_st[KV_MAX_GQA];
        float l_st[KV_MAX_GQA];
        float acc_st[KV_MAX_GQA][KV_MAX_HD];
        for (uint32_t g = 0u; g < g_ratio; ++g) {
            m_st[g] = -INFINITY;
            l_st[g] = 0.0f;
            memset(acc_st[g], 0, (size_t)hd * sizeof(float));
        }

        if (kv->sink_page && kv->sink_count > 0u) {
            gqa_eval_page(kv, kv->sink_page, kvh, 0u, kv->sink_count, g_ratio,
                          qg, q_q8, q_sc, q_bsum, ctx->scale, ctx->use_avx2,
                          m_st, l_st, acc_st);
        }

        for (uint32_t pi = 0u; pi < kv->ring_n_pages; ++pi) {
            uint32_t idx = (kv->ring_head_pg + pi) % kv->ring_cap;
            const KvPage *pg = kv->ring_pages[idx];
            uint32_t sb = (pi == 0u) ? kv->ring_head_slot : 0u;
            uint32_t se = (pi + 1u == kv->ring_n_pages) ? kv->ring_tail_slot : kv->page_size;
            if (se > sb) {
                gqa_eval_page(kv, pg, kvh, sb, se, g_ratio,
                              qg, q_q8, q_sc, q_bsum, ctx->scale, ctx->use_avx2,
                              m_st, l_st, acc_st);
            }
        }

        for (uint32_t g = 0u; g < g_ratio; ++g) {
            float inv_l = (l_st[g] > 0.0f) ? (1.0f / l_st[g]) : 0.0f;
            float *dst = ctx->out + (size_t)(h_base + g) * hd;
            for (uint32_t d = 0u; d < hd; ++d) {
                dst[d] = acc_st[g][d] * inv_l;
            }
        }
    }
}

static void paged_kv_attention(E08Pool *pool,
                               const PagedKvCache *kv,
                               const float *q,
                               uint32_t n_heads,
                               int use_avx2,
                               float *out) {
    GqaAttnCtx ctx;
    ctx.kv = kv;
    ctx.q = q;
    ctx.out = out;
    ctx.n_heads = n_heads;
    ctx.scale = 1.0f / sqrtf((float)kv->head_dim);
    ctx.use_avx2 = use_avx2;
    atomic_init(&ctx.next_kvh, 0u);

    if (pool && pool->n_threads > 1u && kv->n_kv_heads > 1u) {
        e08_pool_run(pool, gqa_worker, &ctx);
    } else {
        gqa_worker(0, 1, &ctx);
    }
}

/* Exact FP32 Attention Reference */
static void exact_fp32_attention(const float *q,
                                 const float *k_buf,
                                 const float *v_buf,
                                 uint32_t seq_len,
                                 uint32_t n_heads,
                                 uint32_t n_kv_heads,
                                 uint32_t head_dim,
                                 float *out) {
    float scale = 1.0f / sqrtf((float)head_dim);
    uint32_t g_ratio = n_heads / n_kv_heads;
    size_t tok_stride = (size_t)n_kv_heads * head_dim;

    for (uint32_t h = 0u; h < n_heads; ++h) {
        uint32_t kvh = h / g_ratio;
        const float *qh = q + (size_t)h * head_dim;
        float *oh = out + (size_t)h * head_dim;

        double m = -INFINITY;
        double l = 0.0;
        double acc[KV_MAX_HD] = {0};

        for (uint32_t t = 0u; t < seq_len; ++t) {
            const float *kt = k_buf + (size_t)t * tok_stride + (size_t)kvh * head_dim;
            const float *vt = v_buf + (size_t)t * tok_stride + (size_t)kvh * head_dim;
            double dot = 0.0;
            for (uint32_t d = 0u; d < head_dim; ++d) dot += (double)qh[d] * (double)kt[d];
            double s = dot * (double)scale;
            if (s > m) {
                double alpha = isfinite(m) ? exp(m - s) : 0.0;
                l = l * alpha + 1.0;
                for (uint32_t d = 0u; d < head_dim; ++d) acc[d] = acc[d] * alpha + (double)vt[d];
                m = s;
            } else {
                double w = exp(s - m);
                l += w;
                for (uint32_t d = 0u; d < head_dim; ++d) acc[d] += w * (double)vt[d];
            }
        }
        double inv_l = (l > 0.0) ? (1.0 / l) : 0.0;
        for (uint32_t d = 0u; d < head_dim; ++d) oh[d] = (float)(acc[d] * inv_l);
    }
}

/* ─────────────────────────── Benchmark Shapes ─────────────────────────── */

typedef struct {
    const char *name;
    uint32_t total_layers;
    uint32_t kv_layers; /* full-attn layers holding KV cache */
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
} ModelKvShape;

static const ModelKvShape kModels[] = {
    {"Llama-3-8B",   32u, 32u, 32u, 8u, 128u},
    {"Qwen3-4B",     36u, 36u, 32u, 8u, 128u},
    {"Gemma-2-2B",   26u, 26u,  8u, 4u, 256u},
    {"Qwen3.5-0.8B", 24u,  6u,  8u, 2u, 256u},
};

static void fill_realistic_kv(uint64_t *rng,
                                float *k_out,
                                float *v_out,
                                uint32_t seq_len,
                                uint32_t n_kv_heads,
                                uint32_t head_dim,
                                int heavy_tail_outliers) {
    size_t tok_stride = (size_t)n_kv_heads * head_dim;
    for (uint32_t t = 0u; t < seq_len; ++t) {
        float *kt = k_out + (size_t)t * tok_stride;
        float *vt = v_out + (size_t)t * tok_stride;
        for (uint32_t h = 0u; h < n_kv_heads; ++h) {
            for (uint32_t d = 0u; d < head_dim; ++d) {
                float kv = e08_rand_normal(rng);
                float vv = e08_rand_normal(rng);
                /* Model RoPE/channel outliers seen in Llama-3/Qwen keys (5% channels ~6x larger) */
                if (heavy_tail_outliers && (d % 20u == 3u)) {
                    kv *= 6.0f;
                }
                /* Give sink tokens slightly stronger salience */
                if (t < 4u) kv *= 1.5f;
                kt[(size_t)h * head_dim + d] = kv;
                vt[(size_t)h * head_dim + d] = vv;
            }
        }
    }
}

int main(void) {
    printf("=== Exp 8A: Quantized (Q8_0 & Q4_0) Paged KV Cache + Streaming Sink Eviction ===\n");
    printf("Build ISA: %s | Host AVX2+FMA+F16C: %s | Online CPUs: %u | PageSize: %u\n\n",
           e08_build_isa_name(),
           e08_host_has_avx2_fma_f16c() ? "yes" : "no",
           e08_online_cpus(),
           KV_PAGE_SIZE);

    /* 1. Exact RAM Footprint across 4K, 16K, 64K */
    printf("--- 1. Exact Model KV Cache RAM Footprint (MiB) ---\n");
    printf("%-14s | %4s | %10s | %10s | %10s | %9s\n",
           "Model", "Ctx", "FP16 MiB", "Q8_0 MiB", "Q4_0 MiB", "Q4_0 Save");
    printf("---------------+------+------------+------------+------------+----------\n");
    const uint32_t ctxs[3] = {4096u, 16384u, 65536u};
    for (size_t m = 0; m < sizeof(kModels) / sizeof(kModels[0]); ++m) {
        const ModelKvShape *ms = &kModels[m];
        for (int ci = 0; ci < 3; ++ci) {
            uint32_t ctx = ctxs[ci];
            double mult = (double)ms->kv_layers * 2.0 * (double)ms->n_kv_heads * (double)ctx / (1024.0 * 1024.0);
            double mib_fp16 = mult * (double)kv_bytes_per_vec(KV_FMT_FP16, ms->head_dim);
            double mib_q8   = mult * (double)kv_bytes_per_vec(KV_FMT_Q8_0, ms->head_dim);
            double mib_q4   = mult * (double)kv_bytes_per_vec(KV_FMT_Q4_0, ms->head_dim);
            printf("%-14s | %3uK | %10.2f | %10.2f | %10.2f | %8.2fx\n",
                   ms->name, ctx / 1024u, mib_fp16, mib_q8, mib_q4, mib_fp16 / mib_q4);
        }
    }

    /* Verify Dynamic Paged Allocation (zero monolithic max_ctx calloc) */
    {
        PagedKvCache *dyn = paged_kv_create(KV_FMT_Q8_0, 8u, 128u, KV_PAGE_SIZE, 4u, 65532u);
        float k_tmp[8u * 128u], v_tmp[8u * 128u];
        for (uint32_t i = 0u; i < 8u * 128u; ++i) { k_tmp[i] = 0.1f; v_tmp[i] = -0.1f; }
        for (uint32_t t = 0u; t < 128u; ++t) paged_kv_append(dyn, k_tmp, v_tmp);
        double resident_128 = (double)dyn->curr_page_bytes / (1024.0 * 1024.0);
        double monolithic_64k = 2.0 * 8.0 * 65536.0 * kv_bytes_per_vec(KV_FMT_Q8_0, 128u) / (1024.0 * 1024.0);
        printf("\nDynamic Paged Allocation Check (1 layer, 8 kv_heads, hd=128, max_ctx=64K, active=128 tok):\n");
        printf("  Pages alloced: %llu (%.3f MiB) vs Monolithic 64K calloc (%.2f MiB) -> %.1fx smaller at short ctx!\n",
               (unsigned long long)dyn->pages_alloced, resident_128, monolithic_64k,
               monolithic_64k / resident_128);
        paged_kv_destroy(dyn);
    }

    /* 2. Accuracy & Scalar vs AVX2 Parity at ctx = 4096 */
    printf("\n--- 2. Attention Numerical Accuracy (ctx = 4096) & Scalar vs AVX2 Parity ---\n");
    printf("%-22s | %-5s | %10s | %10s | %11s\n",
           "Distribution / Shape", "Fmt", "Cos vs F32", "RelL2 F32", "Scalar-AVX2");
    printf("-----------------------+-------+------------+------------+------------\n");

    const uint32_t acc_ctx = 4096u;
    for (int dist = 0; dist < 2; ++dist) {
        const char *dlabel = (dist == 0) ? "Gaussian (Llama3-8B)" : "Outlier-K (Llama3-8B)";
        uint32_t n_h = 32u, n_kvh = 8u, hd = 128u;
        size_t q_elems = (size_t)n_h * hd;
        size_t kv_elems = (size_t)acc_ctx * n_kvh * hd;
        float *q = (float *)malloc(q_elems * sizeof(float));
        float *k_buf = (float *)malloc(kv_elems * sizeof(float));
        float *v_buf = (float *)malloc(kv_elems * sizeof(float));
        float *out_ref = (float *)malloc(q_elems * sizeof(float));
        float *out_sc  = (float *)malloc(q_elems * sizeof(float));
        float *out_av  = (float *)malloc(q_elems * sizeof(float));

        uint64_t rng = 0xCAFEBABE1234ULL + (uint64_t)dist;
        for (size_t i = 0; i < q_elems; ++i) q[i] = e08_rand_normal(&rng);
        fill_realistic_kv(&rng, k_buf, v_buf, acc_ctx, n_kvh, hd, dist);
        exact_fp32_attention(q, k_buf, v_buf, acc_ctx, n_h, n_kvh, hd, out_ref);

        KvFormat fmts[3] = {KV_FMT_FP16, KV_FMT_Q8_0, KV_FMT_Q4_0};
        for (int fi = 0; fi < 3; ++fi) {
            PagedKvCache *kv = paged_kv_create(fmts[fi], n_kvh, hd, KV_PAGE_SIZE, 4u, 0u);
            for (uint32_t t = 0u; t < acc_ctx; ++t) {
                paged_kv_append(kv, k_buf + (size_t)t * n_kvh * hd, v_buf + (size_t)t * n_kvh * hd);
            }
            paged_kv_attention(NULL, kv, q, n_h, 0, out_sc);
            paged_kv_attention(NULL, kv, q, n_h, E08_HAS_AVX2, out_av);

            double cos_f32 = e08_cosine_sim(out_ref, out_av, q_elems);
            double l2_f32  = e08_rel_l2(out_ref, out_av, q_elems);
            double l2_par  = e08_rel_l2(out_sc, out_av, q_elems);
            printf("%-22s | %-5s | %10.7f | %10.3e | %11.3e\n",
                   dlabel, kv_fmt_name(fmts[fi]), cos_f32, l2_f32, l2_par);
            paged_kv_destroy(kv);
        }
        free(q); free(k_buf); free(v_buf); free(out_ref); free(out_sc); free(out_av);
    }

    /* 3. Attention Decode Latency (ms/token at 4K and 16K) */
    printf("\n--- 3. Single-Layer & Projected Full-Model Attention Decode Latency ---\n");
    printf("%-14s | %4s | %-5s | %4s | %8s | %9s | %10s\n",
           "Model", "Ctx", "Fmt", "ISA", "Thr", "1-L (ms)", "All-L (ms)");
    printf("---------------+------+-------+------+----------+-----------+-----------\n");

    E08Pool pool2, pool4;
    e08_pool_init(&pool2, 2u);
    e08_pool_init(&pool4, 4u);

    for (size_t m = 0; m < sizeof(kModels) / sizeof(kModels[0]); ++m) {
        const ModelKvShape *ms = &kModels[m];
        for (int ci = 0; ci < 2; ++ci) {
            uint32_t ctx = (ci == 0) ? 4096u : 16384u;
            size_t q_elems = (size_t)ms->n_heads * ms->head_dim;
            size_t tok_elems = (size_t)ms->n_kv_heads * ms->head_dim;
            float *q = (float *)malloc(q_elems * sizeof(float));
            float *k_one = (float *)malloc(tok_elems * sizeof(float));
            float *v_one = (float *)malloc(tok_elems * sizeof(float));
            float *out = (float *)malloc(q_elems * sizeof(float));
            uint64_t rng = 12345ULL + m * 100u + (uint64_t)ci;
            for (size_t i = 0; i < q_elems; ++i) q[i] = e08_rand_normal(&rng);

            KvFormat fmts[3] = {KV_FMT_FP16, KV_FMT_Q8_0, KV_FMT_Q4_0};
            for (int fi = 0; fi < 3; ++fi) {
                PagedKvCache *kv = paged_kv_create(fmts[fi], ms->n_kv_heads, ms->head_dim,
                                                   KV_PAGE_SIZE, 4u, 0u);
                for (uint32_t t = 0u; t < ctx; ++t) {
                    for (size_t i = 0; i < tok_elems; ++i) {
                        k_one[i] = ((float)((t + i) & 31u) - 15.5f) * 0.05f;
                        v_one[i] = ((float)((t * 3u + i) & 31u) - 15.5f) * 0.05f;
                    }
                    paged_kv_append(kv, k_one, v_one);
                }
                int iters = (ctx == 4096u) ? 40 : 12;

                /* Scalar 1T vs AVX2 2T/4T (on Qwen3.5-0.8B 2 kv_heads, 2T matches kv_heads) */
                int modes = E08_HAS_AVX2 ? 3 : 1;
                for (int mode = 0; mode < modes; ++mode) {
                    int use_avx2 = (mode > 0) ? 1 : 0;
                    E08Pool *pl = (mode == 2) ? &pool4 : (mode == 1) ? &pool2 : NULL;
                    uint32_t nt = pl ? pl->n_threads : 1u;
                    if (mode == 0) {
                        /* Only print scalar 1T for FP16/Q8_0/Q4_0 at 4K Llama-3 to keep table compact */
                        if (!(m == 0u && ci == 0)) continue;
                    }
                    if (mode == 2 && ms->n_kv_heads < 4u) continue;
                    /* Warmup */
                    paged_kv_attention(pl, kv, q, ms->n_heads, use_avx2, out);
                    double t0 = e08_now_ms();
                    for (int it = 0; it < iters; ++it) {
                        paged_kv_attention(pl, kv, q, ms->n_heads, use_avx2, out);
                    }
                    double dt = (e08_now_ms() - t0) / (double)iters;
                    printf("%-14s | %3uK | %-5s | %-4s | %6uT  | %9.3f | %10.2f\n",
                           ms->name, ctx / 1024u, kv_fmt_name(fmts[fi]),
                           use_avx2 ? "AVX2" : "Scal", nt, dt, dt * (double)ms->kv_layers);
                }
                paged_kv_destroy(kv);
            }
            free(q); free(k_one); free(v_one); free(out);
        }
    }

    /* 4. Context-Shift Streaming Sink Eviction (4096 -> 4608 tokens) */
    printf("\n--- 4. Context-Shift Streaming Sink Eviction (4096 -> 4608, n_sink=4, W=4092) ---\n");
    {
        const uint32_t n_h = 32u, n_kvh = 8u, hd = 128u;
        const uint32_t n_sink = 4u, window = 4092u, total_toks = 4608u;
        size_t q_elems = (size_t)n_h * hd;
        size_t tok_elems = (size_t)n_kvh * hd;

        float *q = (float *)malloc(q_elems * sizeof(float));
        float *k_stream = (float *)malloc((size_t)total_toks * tok_elems * sizeof(float));
        float *v_stream = (float *)malloc((size_t)total_toks * tok_elems * sizeof(float));
        float *out_shifted = (float *)malloc(q_elems * sizeof(float));
        float *out_oracle  = (float *)malloc(q_elems * sizeof(float));

        uint64_t rng = 0xBEEFCAFE777ULL;
        for (size_t i = 0; i < q_elems; ++i) q[i] = e08_rand_normal(&rng);
        fill_realistic_kv(&rng, k_stream, v_stream, total_toks, n_kvh, hd, 1);

        KvFormat fmts[2] = {KV_FMT_Q8_0, KV_FMT_Q4_0};
        for (int fi = 0; fi < 2; ++fi) {
            PagedKvCache *kv = paged_kv_create(fmts[fi], n_kvh, hd, KV_PAGE_SIZE, n_sink, window);
            for (uint32_t t = 0u; t < 4096u; ++t) {
                paged_kv_append(kv, k_stream + (size_t)t * tok_elems, v_stream + (size_t)t * tok_elems);
            }
            double t0 = e08_now_ms();
            for (uint32_t t = 4096u; t < total_toks; ++t) {
                paged_kv_append(kv, k_stream + (size_t)t * tok_elems, v_stream + (size_t)t * tok_elems);
            }
            double evict_ms = e08_now_ms() - t0;

            /* Build exact reference [0..3] ++ [516..4607] without eviction */
            PagedKvCache *oracle = paged_kv_create(fmts[fi], n_kvh, hd, KV_PAGE_SIZE, n_sink, 0u);
            for (uint32_t t = 0u; t < n_sink; ++t) {
                paged_kv_append(oracle, k_stream + (size_t)t * tok_elems, v_stream + (size_t)t * tok_elems);
            }
            for (uint32_t t = total_toks - window; t < total_toks; ++t) {
                paged_kv_append(oracle, k_stream + (size_t)t * tok_elems, v_stream + (size_t)t * tok_elems);
            }

            paged_kv_attention(&pool4, kv, q, n_h, E08_HAS_AVX2, out_shifted);
            paged_kv_attention(&pool4, oracle, q, n_h, E08_HAS_AVX2, out_oracle);

            double cos_or = e08_cosine_sim(out_oracle, out_shifted, q_elems);
            double l2_or  = e08_rel_l2(out_oracle, out_shifted, q_elems);
            printf("  [%s] 512 shifted appends in %.3f ms (%.2f us/tok) | evicted=%llu, recycled=%llu pgs, "
                   "peak_RAM=%.2f MiB (1L) | oracle cos=%.7f, relL2=%.3e\n",
                   kv_fmt_name(fmts[fi]), evict_ms, evict_ms * 1000.0 / 512.0,
                   (unsigned long long)kv->tokens_evicted,
                   (unsigned long long)kv->pages_recycled,
                   (double)kv->peak_page_bytes / (1024.0 * 1024.0),
                   cos_or, l2_or);

            paged_kv_destroy(kv);
            paged_kv_destroy(oracle);
        }
        free(q); free(k_stream); free(v_stream); free(out_shifted); free(out_oracle);
    }

    e08_pool_destroy(&pool2);
    e08_pool_destroy(&pool4);
    return 0;
}
