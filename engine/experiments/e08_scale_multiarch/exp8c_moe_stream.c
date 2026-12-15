#include "e08_common.h"

/*
 * Exp 8C: CPU Sparse MoE Expert Streaming (4.25 bpw Repack + mmap + Hot-Expert LRU Cache)
 *
 * Tests how 10B-30B-total-param MoE models (Mixtral-8x style & Qwen3-MoE 64x style)
 * behave on a 5.7 GiB DDR3 laptop under:
 *   1. In-RAM THP (MADV_HUGEPAGE) upper bound
 *   2. Warm OS Page-Cache mmap (MADV_RANDOM vs MADV_WILLNEED prefetch)
 *   3. Cold Disk mmap (evicted via POSIX_FADV_DONTNEED + MADV_DONTNEED):
 *        - Zipf-skewed routing (p=0.8 hot-20% experts) vs Uniform routing (1/E thrashing)
 *        - With vs without pinned THP Hot-Expert LRU Cache
 *   4. Batched Prefill Token Grouping by expert ID vs ungrouped per-token dispatch
 *
 * Includes both portable Scalar C11 reference AND AVX2 vpmaddubsw kernels (+ ARM NEON stub).
 */

#define Q4R_GRP 64u

typedef struct {
    uint32_t hidden_size;
    uint32_t inter_size;
    size_t   gate_q_bytes;
    size_t   gate_s_bytes;
    size_t   down_q_bytes;
    size_t   down_s_bytes;
    size_t   expert_bytes; /* aligned to 64 bytes */
} MoeExpertLayout;

static MoeExpertLayout moe_calc_layout(uint32_t H, uint32_t I) {
    MoeExpertLayout L;
    L.hidden_size  = H;
    L.inter_size   = I;
    L.gate_q_bytes = (size_t)I * (H / 2u);
    L.gate_s_bytes = (size_t)I * (H / Q4R_GRP) * sizeof(uint16_t);
    L.down_q_bytes = (size_t)H * (I / 2u);
    L.down_s_bytes = (size_t)H * (I / Q4R_GRP) * sizeof(uint16_t);
    size_t raw = 2u * (L.gate_q_bytes + L.gate_s_bytes) + (L.down_q_bytes + L.down_s_bytes);
    L.expert_bytes = (raw + 4095u) & ~(size_t)4095u; /* 4K page aligned per expert for clean mmap/madvise */
    return L;
}

typedef struct {
    const uint8_t  *gate_q;
    const uint16_t *gate_s;
    const uint8_t  *up_q;
    const uint16_t *up_s;
    const uint8_t  *down_q;
    const uint16_t *down_s;
} ExpertPtrs;

static ExpertPtrs moe_unpack_ptrs(const uint8_t *base, const MoeExpertLayout *L) {
    ExpertPtrs p;
    size_t off = 0u;
    p.gate_q = base + off; off += L->gate_q_bytes;
    p.gate_s = (const uint16_t *)(base + off); off += L->gate_s_bytes;
    p.up_q   = base + off; off += L->gate_q_bytes;
    p.up_s   = (const uint16_t *)(base + off); off += L->gate_s_bytes;
    p.down_q = base + off; off += L->down_q_bytes;
    p.down_s = (const uint16_t *)(base + off);
    return p;
}

static void pack_q4r_matrix(uint64_t *rng, uint32_t M, uint32_t K, uint8_t *wq, uint16_t *ws) {
    uint32_t nblk = K / Q4R_GRP;
    for (uint32_t r = 0u; r < M; ++r) {
        for (uint32_t b = 0u; b < nblk; ++b) {
            float vals[Q4R_GRP];
            float amax = 0.0f;
            for (uint32_t i = 0u; i < Q4R_GRP; ++i) {
                vals[i] = e08_rand_normal(rng) * 0.05f;
                float av = fabsf(vals[i]);
                if (av > amax) amax = av;
            }
            float d = (amax > 0.0f) ? (amax / 7.0f) : 1e-6f;
            float id = 1.0f / d;
            ws[(size_t)r * nblk + b] = e08_f32_to_f16(d);
            uint8_t *qb = wq + (size_t)r * (K / 2u) + (size_t)b * 32u;
            for (uint32_t i = 0u; i < 32u; ++i) {
                int q0 = (int)lrintf(vals[i] * id) + 8;
                int q1 = (int)lrintf(vals[i + 32u] * id) + 8;
                if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                qb[i] = (uint8_t)((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4u));
            }
        }
    }
}

/* ─────────────────────────── Q4_Repack Activation Quant & GEMV/GEMM ─────────────────────────── */

typedef struct {
    int8_t  *xq;
    float   *xs;
    float   *xbias;
} Q4RAct;

static void quantize_q4r_act(const float *x, uint32_t K, Q4RAct *out) {
    uint32_t nblk = K / Q4R_GRP;
    for (uint32_t b = 0u; b < nblk; ++b) {
        const float *xb = x + (size_t)b * Q4R_GRP;
        float amax = 0.0f;
        for (uint32_t i = 0u; i < Q4R_GRP; ++i) {
            float av = fabsf(xb[i]);
            if (av > amax) amax = av;
        }
        float d = amax / 127.0f;
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        out->xs[b] = d;
        int32_t sum_q = 0;
        int8_t *qb = out->xq + (size_t)b * Q4R_GRP;
        for (uint32_t i = 0u; i < Q4R_GRP; ++i) {
            int q = (int)lrintf(xb[i] * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            qb[i] = (int8_t)q;
            sum_q += q;
        }
        out->xbias[b] = -8.0f * d * (float)sum_q;
    }
}

static void q4r_gemv_scalar(const uint8_t *wq,
                            const uint16_t *ws,
                            const Q4RAct *act,
                            uint32_t r0,
                            uint32_t r1,
                            uint32_t K,
                            float *y) {
    uint32_t nblk = K / Q4R_GRP;
    size_t rbytes = K / 2u;
    for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t *wr = wq + (size_t)r * rbytes;
        const uint16_t *sr = ws + (size_t)r * nblk;
        float acc = 0.0f;
        for (uint32_t b = 0u; b < nblk; ++b) {
            const uint8_t *wb = wr + (size_t)b * 32u;
            const int8_t *x0 = act->xq + (size_t)b * Q4R_GRP;
            const int8_t *x1 = x0 + 32u;
            int32_t idot = 0;
            for (uint32_t i = 0u; i < 32u; ++i) {
                uint8_t p = wb[i];
                idot += (int32_t)(p & 0x0Fu) * (int32_t)x0[i] + (int32_t)(p >> 4u) * (int32_t)x1[i];
            }
            float sw = e08_f16_to_f32_scalar(sr[b]);
            acc += sw * ((float)idot * act->xs[b] + act->xbias[b]);
        }
        y[r] = acc;
    }
}

static void q4r_gemv2_scalar(const uint8_t *wq,
                             const uint16_t *ws,
                             const Q4RAct *act0,
                             const Q4RAct *act1,
                             uint32_t r0,
                             uint32_t r1,
                             uint32_t K,
                             float *y0,
                             float *y1) {
    uint32_t nblk = K / Q4R_GRP;
    size_t rbytes = K / 2u;
    for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t *wr = wq + (size_t)r * rbytes;
        const uint16_t *sr = ws + (size_t)r * nblk;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint32_t b = 0u; b < nblk; ++b) {
            const uint8_t *wb = wr + (size_t)b * 32u;
            const int8_t *x0a = act0->xq + (size_t)b * Q4R_GRP;
            const int8_t *x0b = x0a + 32u;
            const int8_t *x1a = act1->xq + (size_t)b * Q4R_GRP;
            const int8_t *x1b = x1a + 32u;
            int32_t id0 = 0, id1 = 0;
            for (uint32_t i = 0u; i < 32u; ++i) {
                uint8_t p = wb[i];
                int32_t lo = (int32_t)(p & 0x0Fu), hi = (int32_t)(p >> 4u);
                id0 += lo * (int32_t)x0a[i] + hi * (int32_t)x0b[i];
                id1 += lo * (int32_t)x1a[i] + hi * (int32_t)x1b[i];
            }
            float sw = e08_f16_to_f32_scalar(sr[b]);
            acc0 += sw * ((float)id0 * act0->xs[b] + act0->xbias[b]);
            acc1 += sw * ((float)id1 * act1->xs[b] + act1->xbias[b]);
        }
        y0[r] = acc0;
        y1[r] = acc1;
    }
}

#if E08_HAS_AVX2
static void q4r_gemv_avx2(const uint8_t *wq,
                          const uint16_t *ws,
                          const Q4RAct *act,
                          uint32_t r0,
                          uint32_t r1,
                          uint32_t K,
                          float *y) {
    uint32_t nblk = K / Q4R_GRP;
    size_t rbytes = K / 2u;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    uint32_t r = r0;
    for (; r + 1u < r1; r += 2u) {
        const uint8_t *w0 = wq + (size_t)r * rbytes;
        const uint8_t *w1 = w0 + rbytes;
        const uint16_t *s0 = ws + (size_t)r * nblk;
        const uint16_t *s1 = s0 + nblk;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        float b0 = 0.0f, b1 = 0.0f;

        for (uint32_t blk = 0u; blk < nblk; ++blk) {
            __m256i x_lo = _mm256_loadu_si256((const __m256i *)(act->xq + (size_t)blk * Q4R_GRP + 0u));
            __m256i x_hi = _mm256_loadu_si256((const __m256i *)(act->xq + (size_t)blk * Q4R_GRP + 32u));
            __m256i wb0  = _mm256_loadu_si256((const __m256i *)(w0 + (size_t)blk * 32u));
            __m256i wb1  = _mm256_loadu_si256((const __m256i *)(w1 + (size_t)blk * 32u));

            __m256i p0 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(wb0, mask_lo), x_lo), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(wb0, 4), mask_lo), x_hi), ones16));
            __m256i p1 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(wb1, mask_lo), x_lo), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(wb1, 4), mask_lo), x_hi), ones16));

            float sw0 = _cvtsh_ss(s0[blk]), sw1 = _cvtsh_ss(s1[blk]);
            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(sw0 * act->xs[blk]), a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(sw1 * act->xs[blk]), a1);
            b0 += sw0 * act->xbias[blk];
            b1 += sw1 * act->xbias[blk];
        }
        y[r]     = e08_hsum_avx2(a0) + b0;
        y[r + 1] = e08_hsum_avx2(a1) + b1;
    }
    if (r < r1) {
        q4r_gemv_scalar(wq, ws, act, r, r1, K, y);
    }
}

/* 2-token simultaneous batched GEMV (safe Broadwell register budget per E07 Exp 3C!) */
static void q4r_gemv2_avx2(const uint8_t *wq,
                           const uint16_t *ws,
                           const Q4RAct *act0,
                           const Q4RAct *act1,
                           uint32_t r0,
                           uint32_t r1,
                           uint32_t K,
                           float *y0,
                           float *y1) {
    uint32_t nblk = K / Q4R_GRP;
    size_t rbytes = K / 2u;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t *wr = wq + (size_t)r * rbytes;
        const uint16_t *sr = ws + (size_t)r * nblk;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        float b0 = 0.0f, b1 = 0.0f;

        for (uint32_t blk = 0u; blk < nblk; ++blk) {
            __m256i wb = _mm256_loadu_si256((const __m256i *)(wr + (size_t)blk * 32u));
            __m256i wlo = _mm256_and_si256(wb, mask_lo);
            __m256i whi = _mm256_and_si256(_mm256_srli_epi16(wb, 4), mask_lo);

            __m256i x0_lo = _mm256_loadu_si256((const __m256i *)(act0->xq + (size_t)blk * Q4R_GRP + 0u));
            __m256i x0_hi = _mm256_loadu_si256((const __m256i *)(act0->xq + (size_t)blk * Q4R_GRP + 32u));
            __m256i x1_lo = _mm256_loadu_si256((const __m256i *)(act1->xq + (size_t)blk * Q4R_GRP + 0u));
            __m256i x1_hi = _mm256_loadu_si256((const __m256i *)(act1->xq + (size_t)blk * Q4R_GRP + 32u));

            __m256i p0 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(wlo, x0_lo), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(whi, x0_hi), ones16));
            __m256i p1 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(wlo, x1_lo), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(whi, x1_hi), ones16));

            float sw = _cvtsh_ss(sr[blk]);
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(sw * act0->xs[blk]), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(sw * act1->xs[blk]), acc1);
            b0 += sw * act0->xbias[blk];
            b1 += sw * act1->xbias[blk];
        }
        y0[r] = e08_hsum_avx2(acc0) + b0;
        y1[r] = e08_hsum_avx2(acc1) + b1;
    }
}
#endif

/* ─────────────────────────── Parallel Expert SwiGLU FFN ─────────────────────────── */

typedef struct {
    ExpertPtrs ep;
    uint32_t H;
    uint32_t I;
    const Q4RAct *act_x;
    const Q4RAct *act_h;
    float *gate_buf;
    float *up_buf;
    float *down_buf;
    int phase; /* 0 = gate+up+silu, 1 = down */
    int use_avx2;
    _Alignas(64) atomic_uint next_row;
} ExpertFfnCtx;

static void expert_ffn_worker(int tid, int n_threads, void *vctx) {
    (void)tid;
    (void)n_threads;
    ExpertFfnCtx *c = (ExpertFfnCtx *)vctx;
    uint32_t limit = (c->phase == 0) ? c->I : c->H;
    for (;;) {
        uint32_t r0 = atomic_fetch_add_explicit(&c->next_row, 64u, memory_order_relaxed);
        if (r0 >= limit) break;
        uint32_t r1 = r0 + 64u;
        if (r1 > limit) r1 = limit;

        if (c->phase == 0) {
#if E08_HAS_AVX2
            if (c->use_avx2) {
                q4r_gemv_avx2(c->ep.gate_q, c->ep.gate_s, c->act_x, r0, r1, c->H, c->gate_buf);
                q4r_gemv_avx2(c->ep.up_q, c->ep.up_s, c->act_x, r0, r1, c->H, c->up_buf);
            } else {
                q4r_gemv_scalar(c->ep.gate_q, c->ep.gate_s, c->act_x, r0, r1, c->H, c->gate_buf);
                q4r_gemv_scalar(c->ep.up_q, c->ep.up_s, c->act_x, r0, r1, c->H, c->up_buf);
            }
#else
            q4r_gemv_scalar(c->ep.gate_q, c->ep.gate_s, c->act_x, r0, r1, c->H, c->gate_buf);
            q4r_gemv_scalar(c->ep.up_q, c->ep.up_s, c->act_x, r0, r1, c->H, c->up_buf);
#endif
            for (uint32_t r = r0; r < r1; ++r) {
                float g = c->gate_buf[r];
                float sig = 1.0f / (1.0f + expf(-g));
                c->gate_buf[r] = (g * sig) * c->up_buf[r];
            }
        } else {
#if E08_HAS_AVX2
            if (c->use_avx2) q4r_gemv_avx2(c->ep.down_q, c->ep.down_s, c->act_h, r0, r1, c->I, c->down_buf);
            else             q4r_gemv_scalar(c->ep.down_q, c->ep.down_s, c->act_h, r0, r1, c->I, c->down_buf);
#else
            q4r_gemv_scalar(c->ep.down_q, c->ep.down_s, c->act_h, r0, r1, c->I, c->down_buf);
#endif
        }
    }
}

typedef struct {
    int8_t  *xq_x, *xq_h;
    float   *xs_x, *xb_x, *xs_h, *xb_h;
    float   *gate, *up, *down;
} MoeScratch;

static void moe_scratch_init(MoeScratch *s, uint32_t H, uint32_t I) {
    s->xq_x = (int8_t *)e08_aligned_alloc(32u, H);
    s->xs_x = (float *)e08_aligned_alloc(32u, (H / Q4R_GRP) * sizeof(float));
    s->xb_x = (float *)e08_aligned_alloc(32u, (H / Q4R_GRP) * sizeof(float));
    s->xq_h = (int8_t *)e08_aligned_alloc(32u, I);
    s->xs_h = (float *)e08_aligned_alloc(32u, (I / Q4R_GRP) * sizeof(float));
    s->xb_h = (float *)e08_aligned_alloc(32u, (I / Q4R_GRP) * sizeof(float));
    s->gate = (float *)e08_aligned_alloc(32u, I * sizeof(float));
    s->up   = (float *)e08_aligned_alloc(32u, I * sizeof(float));
    s->down = (float *)e08_aligned_alloc(32u, H * sizeof(float));
}

static void moe_scratch_free(MoeScratch *s) {
    e08_aligned_free(s->xq_x); e08_aligned_free(s->xs_x); e08_aligned_free(s->xb_x);
    e08_aligned_free(s->xq_h); e08_aligned_free(s->xs_h); e08_aligned_free(s->xb_h);
    e08_aligned_free(s->gate); e08_aligned_free(s->up);   e08_aligned_free(s->down);
}

static void run_expert_swiglu(E08Pool *pool,
                              const uint8_t *expert_blob,
                              const MoeExpertLayout *L,
                              const Q4RAct *act_x,
                              MoeScratch *sc,
                              float route_w,
                              int use_avx2,
                              float *y_accum) {
    ExpertFfnCtx ctx;
    ctx.ep = moe_unpack_ptrs(expert_blob, L);
    ctx.H = L->hidden_size;
    ctx.I = L->inter_size;
    ctx.act_x = act_x;
    Q4RAct act_h = {sc->xq_h, sc->xs_h, sc->xb_h};
    ctx.act_h = &act_h;
    ctx.gate_buf = sc->gate;
    ctx.up_buf = sc->up;
    ctx.down_buf = sc->down;
    ctx.use_avx2 = use_avx2;

    ctx.phase = 0;
    atomic_init(&ctx.next_row, 0u);
    if (pool && pool->n_threads > 1u) e08_pool_run(pool, expert_ffn_worker, &ctx);
    else expert_ffn_worker(0, 1, &ctx);

    quantize_q4r_act(sc->gate, L->inter_size, &act_h);

    ctx.phase = 1;
    atomic_init(&ctx.next_row, 0u);
    if (pool && pool->n_threads > 1u) e08_pool_run(pool, expert_ffn_worker, &ctx);
    else expert_ffn_worker(0, 1, &ctx);

    for (uint32_t d = 0u; d < L->hidden_size; ++d) {
        y_accum[d] += route_w * sc->down[d];
    }
}

/* ─────────────────────────── Top-K Softmax Router ─────────────────────────── */

static void moe_route_topk(const float *w_router,
                           const float *x,
                           uint32_t n_exp,
                           uint32_t H,
                           uint32_t top_k,
                           uint32_t *out_ids,
                           float *out_weights) {
    float logits[128];
    float max_l = -1e30f;
    for (uint32_t e = 0u; e < n_exp; ++e) {
        const float *wr = w_router + (size_t)e * H;
        float s = 0.0f;
        for (uint32_t i = 0u; i < H; ++i) s += wr[i] * x[i];
        logits[e] = s;
        if (s > max_l) max_l = s;
    }
    float sum_exp = 0.0f;
    for (uint32_t e = 0u; e < n_exp; ++e) {
        logits[e] = expf(logits[e] - max_l);
        sum_exp += logits[e];
    }
    float inv_s = 1.0f / sum_exp;
    for (uint32_t e = 0u; e < n_exp; ++e) logits[e] *= inv_s;

    int used[128] = {0};
    float top_sum = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        uint32_t best = 0u;
        float best_p = -1.0f;
        for (uint32_t e = 0u; e < n_exp; ++e) {
            if (!used[e] && logits[e] > best_p) {
                best_p = logits[e];
                best = e;
            }
        }
        used[best] = 1;
        out_ids[k] = best;
        out_weights[k] = best_p;
        top_sum += best_p;
    }
    float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : 1.0f;
    for (uint32_t k = 0u; k < top_k; ++k) out_weights[k] *= inv_top;
}

/* ─────────────────────────── Hot-Expert LRU Cache (Pinned THP RAM) ─────────────────────────── */

typedef struct {
    uint64_t key; /* ((uint64_t)layer << 32) | expert */
    uint32_t prev;
    uint32_t next;
    int      valid;
} LruEntry;

typedef struct {
    uint32_t capacity;
    size_t   slot_bytes;
    uint8_t *pool_mem; /* aligned + MADV_HUGEPAGE */
    LruEntry *entries;
    uint32_t head;     /* MRU */
    uint32_t tail;     /* LRU */
    uint32_t count;
    uint64_t hits;
    uint64_t misses;
} HotExpertLru;

static HotExpertLru *lru_create(uint32_t cap, size_t slot_bytes) {
    HotExpertLru *c = (HotExpertLru *)calloc(1, sizeof(HotExpertLru));
    if (!c) return NULL;
    c->capacity = cap;
    c->slot_bytes = slot_bytes;
    c->pool_mem = (uint8_t *)e08_aligned_alloc(64u, (size_t)cap * slot_bytes);
    c->entries = (LruEntry *)calloc(cap, sizeof(LruEntry));
    if (!c->pool_mem || !c->entries) {
        e08_aligned_free(c->pool_mem);
        free(c->entries);
        free(c);
        return NULL;
    }
    memset(c->pool_mem, 0, (size_t)cap * slot_bytes); /* pre-fault THP RAM slots */
    e08_madvise_hugepage(c->pool_mem, (size_t)cap * slot_bytes);
    c->head = UINT32_MAX;
    c->tail = UINT32_MAX;
    return c;
}

static void lru_destroy(HotExpertLru *c) {
    if (!c) return;
    e08_aligned_free(c->pool_mem);
    free(c->entries);
    free(c);
}

static void lru_move_front(HotExpertLru *c, uint32_t idx) {
    if (c->head == idx) return;
    uint32_t p = c->entries[idx].prev;
    uint32_t n = c->entries[idx].next;
    if (p != UINT32_MAX) c->entries[p].next = n;
    if (n != UINT32_MAX) c->entries[n].prev = p;
    if (c->tail == idx) c->tail = p;

    c->entries[idx].prev = UINT32_MAX;
    c->entries[idx].next = c->head;
    if (c->head != UINT32_MAX) c->entries[c->head].prev = idx;
    c->head = idx;
    if (c->tail == UINT32_MAX) c->tail = idx;
}

static const uint8_t *lru_get_or_load(HotExpertLru *c,
                                      uint32_t layer,
                                      uint32_t expert,
                                      const uint8_t *mmap_src,
                                      double *copy_ms_acc) {
    uint64_t key = ((uint64_t)layer << 32u) | (uint64_t)expert;
    for (uint32_t i = 0u; i < c->count; ++i) {
        if (c->entries[i].valid && c->entries[i].key == key) {
            c->hits++;
            lru_move_front(c, i);
            return c->pool_mem + (size_t)i * c->slot_bytes;
        }
    }
    c->misses++;
    uint32_t slot;
    if (c->count < c->capacity) {
        slot = c->count++;
        c->entries[slot].prev = UINT32_MAX;
        c->entries[slot].next = c->head;
        if (c->head != UINT32_MAX) c->entries[c->head].prev = slot;
        c->head = slot;
        if (c->tail == UINT32_MAX) c->tail = slot;
    } else {
        slot = c->tail;
        lru_move_front(c, slot);
    }
    c->entries[slot].key = key;
    c->entries[slot].valid = 1;
    uint8_t *dst = c->pool_mem + (size_t)slot * c->slot_bytes;
    double t0 = e08_now_ms();
    memcpy(dst, mmap_src, c->slot_bytes);
    if (copy_ms_acc) *copy_ms_acc += (e08_now_ms() - t0);
    return dst;
}

/* ─────────────────────────── Disk-Backed Store Helper ─────────────────────────── */

static int create_moe_disk_file(const char *path,
                                uint32_t n_layers,
                                uint32_t n_exp,
                                const MoeExpertLayout *L) {
    int fd = open(path, O_CREAT | O_RDWR | O_TRUNC, 0644);
    if (fd < 0) return -1;
    uint8_t *buf = (uint8_t *)e08_aligned_alloc(64u, L->expert_bytes);
    if (!buf) { close(fd); return -1; }
    memset(buf, 0, L->expert_bytes);

    uint64_t rng = 0x4D6F453843000001ULL;
    for (uint32_t l = 0u; l < n_layers; ++l) {
        for (uint32_t e = 0u; e < n_exp; ++e) {
            size_t off = 0u;
            pack_q4r_matrix(&rng, L->inter_size, L->hidden_size, buf + off, (uint16_t *)(buf + off + L->gate_q_bytes));
            off += L->gate_q_bytes + L->gate_s_bytes;
            pack_q4r_matrix(&rng, L->inter_size, L->hidden_size, buf + off, (uint16_t *)(buf + off + L->gate_q_bytes));
            off += L->gate_q_bytes + L->gate_s_bytes;
            pack_q4r_matrix(&rng, L->hidden_size, L->inter_size, buf + off, (uint16_t *)(buf + off + L->down_q_bytes));
            size_t written = 0u;
            while (written < L->expert_bytes) {
                ssize_t w = write(fd, buf + written, L->expert_bytes - written);
                if (w <= 0) { e08_aligned_free(buf); close(fd); return -1; }
                written += (size_t)w;
            }
        }
    }
    fsync(fd);
    e08_aligned_free(buf);
    return fd;
}

static void drop_file_cache(int fd, uint8_t *map_ptr, size_t total_bytes) {
    e08_madvise_mode(map_ptr, total_bytes, MADV_DONTNEED);
    (void)posix_fadvise(fd, 0, (off_t)total_bytes, POSIX_FADV_DONTNEED);
}

static uint32_t sample_zipf_expert(uint64_t *rng, uint32_t n_exp, double hot_prob) {
    /* Top 20% experts get `hot_prob` (e.g. 0.80) of traffic */
    uint32_t n_hot = n_exp / 5u;
    if (n_hot == 0u) n_hot = 1u;
    double u = (double)e08_rand_u01(rng);
    if (u < hot_prob) {
        return (uint32_t)(e08_splitmix64(rng) % n_hot);
    }
    return n_hot + (uint32_t)(e08_splitmix64(rng) % (n_exp - n_hot));
}

static void run_moe_suite(E08Pool *pool4,
                          const char *label,
                          uint32_t n_exp,
                          uint32_t top_k,
                          uint32_t H,
                          uint32_t I,
                          uint32_t disk_layers,
                          uint32_t full_layers,
                          const char *tmp_path) {
    MoeExpertLayout L = moe_calc_layout(H, I);
    size_t layer_bytes = (size_t)n_exp * L.expert_bytes;
    size_t disk_bytes  = (size_t)disk_layers * layer_bytes;
    double full_gb     = (double)full_layers * (double)layer_bytes / (1024.0 * 1024.0 * 1024.0);

    printf("\n=== MoE Config: %s (E=%u, top-%u, H=%u, I=%u, 1-exp=%.2f MiB, 1L=%.1f MiB, %uL=%.2f GiB) ===\n",
           label, n_exp, top_k, H, I,
           (double)L.expert_bytes / (1024.0 * 1024.0),
           (double)layer_bytes / (1024.0 * 1024.0),
           full_layers, full_gb);

    int fd = create_moe_disk_file(tmp_path, disk_layers, n_exp, &L);
    if (fd < 0) {
        fprintf(stderr, "Failed to create temp MoE file %s\n", tmp_path);
        return;
    }
    uint8_t *mapped = (uint8_t *)mmap(NULL, disk_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        close(fd);
        unlink(tmp_path);
        return;
    }

    float *x = (float *)e08_aligned_alloc(32u, H * sizeof(float));
    float *y_sc = (float *)e08_aligned_alloc(32u, H * sizeof(float));
    float *y_av = (float *)e08_aligned_alloc(32u, H * sizeof(float));
    float *w_router = (float *)malloc((size_t)n_exp * H * sizeof(float));
    MoeScratch sc;
    moe_scratch_init(&sc, H, I);
    Q4RAct act_x = {sc.xq_x, sc.xs_x, sc.xb_x};

    uint64_t rng = 0x777788889999AAAAULL;
    for (uint32_t i = 0u; i < H; ++i) x[i] = e08_rand_normal(&rng);
    for (size_t i = 0u; i < (size_t)n_exp * H; ++i) w_router[i] = e08_rand_normal(&rng) * 0.05f;
    quantize_q4r_act(x, H, &act_x);

    /* 0. Scalar vs AVX2 parity check on single expert + 2-token batched GEMV */
    memset(y_sc, 0, H * sizeof(float));
    memset(y_av, 0, H * sizeof(float));
    run_expert_swiglu(NULL, mapped, &L, &act_x, &sc, 1.0f, 0, y_sc);
    run_expert_swiglu(pool4, mapped, &L, &act_x, &sc, 1.0f, E08_HAS_AVX2, y_av);
    ExpertPtrs ep0 = moe_unpack_ptrs(mapped, &L);
    float *g2_sc = (float *)e08_aligned_alloc(32u, I * sizeof(float));
    float *g2_av = (float *)e08_aligned_alloc(32u, I * sizeof(float));
    float *g2_b  = (float *)e08_aligned_alloc(32u, I * sizeof(float));
    q4r_gemv2_scalar(ep0.gate_q, ep0.gate_s, &act_x, &act_x, 0u, I, H, g2_sc, g2_b);
#if E08_HAS_AVX2
    q4r_gemv2_avx2(ep0.gate_q, ep0.gate_s, &act_x, &act_x, 0u, I, H, g2_av, g2_b);
#else
    q4r_gemv2_scalar(ep0.gate_q, ep0.gate_s, &act_x, &act_x, 0u, I, H, g2_av, g2_b);
#endif
    printf("  Scalar vs AVX2 Parity: FFN cos=%.7f relL2=%.3e | GEMV2 relL2=%.3e\n",
           e08_cosine_sim(y_sc, y_av, H), e08_rel_l2(y_sc, y_av, H), e08_rel_l2(g2_sc, g2_av, I));
    e08_aligned_free(g2_sc); e08_aligned_free(g2_av); e08_aligned_free(g2_b);

    /* Router check */
    uint32_t r_ids[16];
    float r_wts[16];
    moe_route_topk(w_router, x, n_exp, H, top_k, r_ids, r_wts);

    /* 1. Warm Page-Cache mmap: MADV_RANDOM vs MADV_WILLNEED */
    e08_madvise_mode(mapped, disk_bytes, MADV_RANDOM);
    /* Warm layer 0 */
    volatile uint8_t sink = 0;
    for (size_t off = 0u; off < layer_bytes; off += 4096u) sink ^= mapped[off];
    (void)sink;

    const int n_steps = 12;
    double warm_rand_ms = 0.0, warm_will_ms = 0.0;
    for (int st = 0; st < n_steps; ++st) {
        double t0 = e08_now_ms();
        memset(y_av, 0, H * sizeof(float));
        for (uint32_t k = 0u; k < top_k; ++k) {
            uint32_t eid = (uint32_t)((st * top_k + k) % n_exp);
            const uint8_t *ep = mapped + (size_t)eid * L.expert_bytes;
            run_expert_swiglu(pool4, ep, &L, &act_x, &sc, r_wts[k], E08_HAS_AVX2, y_av);
        }
        warm_rand_ms += (e08_now_ms() - t0);
    }
    warm_rand_ms /= n_steps;

    for (int st = 0; st < n_steps; ++st) {
        double t0 = e08_now_ms();
        for (uint32_t k = 0u; k < top_k; ++k) {
            uint32_t eid = (uint32_t)((st * top_k + k) % n_exp);
            e08_madvise_mode(mapped + (size_t)eid * L.expert_bytes, L.expert_bytes, MADV_WILLNEED);
        }
        memset(y_av, 0, H * sizeof(float));
        for (uint32_t k = 0u; k < top_k; ++k) {
            uint32_t eid = (uint32_t)((st * top_k + k) % n_exp);
            const uint8_t *ep = mapped + (size_t)eid * L.expert_bytes;
            run_expert_swiglu(pool4, ep, &L, &act_x, &sc, r_wts[k], E08_HAS_AVX2, y_av);
        }
        warm_will_ms += (e08_now_ms() - t0);
    }
    warm_will_ms /= n_steps;

    /* 2. Pinned THP In-RAM Ceiling (active top-k experts in hugepage buffer) */
    uint8_t *thp_buf = (uint8_t *)e08_aligned_alloc(64u, (size_t)top_k * L.expert_bytes);
    e08_madvise_hugepage(thp_buf, (size_t)top_k * L.expert_bytes);
    for (uint32_t k = 0u; k < top_k; ++k) {
        memcpy(thp_buf + (size_t)k * L.expert_bytes, mapped + (size_t)k * L.expert_bytes, L.expert_bytes);
    }
    double thp_ms = 0.0;
    for (int st = 0; st < n_steps; ++st) {
        double t0 = e08_now_ms();
        memset(y_av, 0, H * sizeof(float));
        for (uint32_t k = 0u; k < top_k; ++k) {
            run_expert_swiglu(pool4, thp_buf + (size_t)k * L.expert_bytes, &L, &act_x, &sc, r_wts[k], E08_HAS_AVX2, y_av);
        }
        thp_ms += (e08_now_ms() - t0);
    }
    thp_ms /= n_steps;
    e08_aligned_free(thp_buf);

    printf("  [RAM / Page-Cache] THP In-RAM: %.2f ms/L (%.1f tok/s @%uL) | Warm mmap RAND: %.2f ms/L | WILLNEED: %.2f ms/L\n",
           thp_ms, 1000.0 / (thp_ms * full_layers), full_layers, warm_rand_ms, warm_will_ms);

    /* 3. Cold Disk Streaming (POSIX_FADV_DONTNEED): Zipf (p=0.80) vs Uniform + Hot-Expert LRU Cache */
    uint32_t lru_slots = (disk_layers * n_exp) / 4u; /* 25% of experts fit in pinned LRU RAM */
    if (lru_slots < top_k) lru_slots = top_k;
    HotExpertLru *lru = lru_create(lru_slots, L.expert_bytes);

    for (int policy = 0; policy < 3; ++policy) {
        const char *pname = (policy == 0) ? "Cold Disk Uniform (No LRU)"
                          : (policy == 1) ? "Cold Disk Zipf-0.8 (No LRU)"
                                          : "Cold Disk Zipf-0.8 + 25% LRU";
        drop_file_cache(fd, mapped, disk_bytes);
        uint64_t min0 = 0, maj0 = 0, min1 = 0, maj1 = 0;
        e08_page_faults(&min0, &maj0);
        size_t rss_before = e08_rss_bytes();
        lru->hits = 0u; lru->misses = 0u;
        double copy_ms = 0.0;

        /* Warm up LRU slightly for 4 steps before measuring steady-state 12 tokens across disk_layers */
        const int eval_toks = (policy == 2) ? 16 : 8;
        int measure_start = (policy == 2) ? 4 : 0;
        double meas_ms = 0.0;
        int meas_cnt = 0;
        uint64_t m_min0 = 0, m_maj0 = 0;

        for (int tok = 0; tok < eval_toks; ++tok) {
            if (tok == measure_start) {
                e08_page_faults(&m_min0, &m_maj0);
            }
            double t_tok0 = e08_now_ms();
            for (uint32_t l = 0u; l < disk_layers; ++l) {
                memset(y_av, 0, H * sizeof(float));
                /* Select top_k unique experts for this layer */
                uint32_t chosen[16];
                for (uint32_t k = 0u; k < top_k; ++k) {
                    uint32_t cand;
                    for (;;) {
                        cand = (policy == 0) ? (uint32_t)(e08_splitmix64(&rng) % n_exp)
                                             : sample_zipf_expert(&rng, n_exp, 0.80);
                        int dup = 0;
                        for (uint32_t j = 0u; j < k; ++j) if (chosen[j] == cand) { dup = 1; break; }
                        if (!dup) break;
                    }
                    chosen[k] = cand;
                }
                if (policy != 2) {
                    for (uint32_t k = 0u; k < top_k; ++k) {
                        const uint8_t *ep = mapped + ((size_t)l * n_exp + chosen[k]) * L.expert_bytes;
                        e08_madvise_mode((void *)(uintptr_t)ep, L.expert_bytes, MADV_WILLNEED);
                    }
                }
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const uint8_t *mmap_ep = mapped + ((size_t)l * n_exp + chosen[k]) * L.expert_bytes;
                    const uint8_t *ep = (policy == 2)
                                            ? lru_get_or_load(lru, l, chosen[k], mmap_ep, &copy_ms)
                                            : mmap_ep;
                    run_expert_swiglu(pool4, ep, &L, &act_x, &sc, 1.0f / (float)top_k, E08_HAS_AVX2, y_av);
                }
            }
            double dt_tok = e08_now_ms() - t_tok0;
            if (tok >= measure_start) {
                meas_ms += dt_tok;
                meas_cnt++;
            }
        }
        e08_page_faults(&min1, &maj1);
        size_t rss_after = e08_rss_bytes();
        double ms_per_layer = meas_ms / (double)(meas_cnt * disk_layers);
        double proj_tok_s = 1000.0 / (ms_per_layer * (double)full_layers);
        uint64_t dmaj = maj1 - m_maj0, dmin = min1 - m_min0;
        if (policy == 2) {
            printf("  %-28s: %6.2f ms/L -> %5.2f tok/s (@%uL) | hit_rate=%.1f%% | majflt=%llu minflt=%llu | VmRSS=%.1f MiB\n",
                   pname, ms_per_layer, proj_tok_s, full_layers,
                   100.0 * (double)lru->hits / (double)(lru->hits + lru->misses),
                   (unsigned long long)dmaj, (unsigned long long)dmin,
                   (double)(rss_after > rss_before ? rss_after : rss_after) / (1024.0 * 1024.0));
        } else {
            printf("  %-28s: %6.2f ms/L -> %5.2f tok/s (@%uL) | majflt=%llu minflt=%llu | VmRSS=%.1f MiB\n",
                   pname, ms_per_layer, proj_tok_s, full_layers,
                   (unsigned long long)dmaj, (unsigned long long)dmin,
                   (double)rss_after / (1024.0 * 1024.0));
        }
    }
    lru_destroy(lru);

    /* 4. Batched Prefill: Ungrouped vs Token-Grouped Expert Dispatch (B = 64 tokens, warm RAM) */
    {
        const uint32_t B = 64u;
        float *x_batch = (float *)e08_aligned_alloc(32u, (size_t)B * H * sizeof(float));
        Q4RAct *b_acts = (Q4RAct *)calloc(B, sizeof(Q4RAct));
        for (uint32_t t = 0u; t < B; ++t) {
            for (uint32_t i = 0u; i < H; ++i) x_batch[(size_t)t * H + i] = e08_rand_normal(&rng);
            b_acts[t].xq = (int8_t *)e08_aligned_alloc(32u, H);
            b_acts[t].xs = (float *)e08_aligned_alloc(32u, (H / Q4R_GRP) * sizeof(float));
            b_acts[t].xbias = (float *)e08_aligned_alloc(32u, (H / Q4R_GRP) * sizeof(float));
            quantize_q4r_act(x_batch + (size_t)t * H, H, &b_acts[t]);
        }
        uint32_t *tok_exps = (uint32_t *)malloc((size_t)B * top_k * sizeof(uint32_t));
        for (uint32_t t = 0u; t < B; ++t) {
            for (uint32_t k = 0u; k < top_k; ++k) {
                tok_exps[(size_t)t * top_k + k] = sample_zipf_expert(&rng, n_exp, 0.80);
            }
        }

        /* Ungrouped: token-by-token expert sweep */
        double tu0 = e08_now_ms();
        for (uint32_t t = 0u; t < B; ++t) {
            memset(y_av, 0, H * sizeof(float));
            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint8_t *ep = mapped + (size_t)tok_exps[(size_t)t * top_k + k] * L.expert_bytes;
                run_expert_swiglu(pool4, ep, &L, &b_acts[t], &sc, 1.0f / (float)top_k, E08_HAS_AVX2, y_av);
            }
        }
        double ungrouped_ms = e08_now_ms() - tu0;

        /* Grouped: bucket tokens by expert ID, read each expert weight matrix once per 2-token pair! */
        double tg0 = e08_now_ms();
        uint32_t *counts = (uint32_t *)calloc(n_exp, sizeof(uint32_t));
        uint32_t *offsets = (uint32_t *)calloc(n_exp + 1u, sizeof(uint32_t));
        uint32_t *bucket_tok = (uint32_t *)malloc((size_t)B * top_k * sizeof(uint32_t));
        for (uint32_t i = 0u; i < B * top_k; ++i) counts[tok_exps[i]]++;
        for (uint32_t e = 0u; e < n_exp; ++e) offsets[e + 1u] = offsets[e] + counts[e];
        memset(counts, 0, (size_t)n_exp * sizeof(uint32_t));
        for (uint32_t t = 0u; t < B; ++t) {
            for (uint32_t k = 0u; k < top_k; ++k) {
                uint32_t e = tok_exps[(size_t)t * top_k + k];
                bucket_tok[offsets[e] + counts[e]++] = t;
            }
        }

        float *g2 = (float *)e08_aligned_alloc(32u, I * sizeof(float));
        float *u2 = (float *)e08_aligned_alloc(32u, I * sizeof(float));
        float *d2 = (float *)e08_aligned_alloc(32u, H * sizeof(float));
        Q4RAct act_h2;
        act_h2.xq = (int8_t *)e08_aligned_alloc(32u, I);
        act_h2.xs = (float *)e08_aligned_alloc(32u, (I / Q4R_GRP) * sizeof(float));
        act_h2.xbias = (float *)e08_aligned_alloc(32u, (I / Q4R_GRP) * sizeof(float));
        Q4RAct act_h1 = {sc.xq_h, sc.xs_h, sc.xb_h};

        for (uint32_t e = 0u; e < n_exp; ++e) {
            uint32_t n_tok = offsets[e + 1u] - offsets[e];
            if (n_tok == 0u) continue;
            const uint8_t *ep_blob = mapped + (size_t)e * L.expert_bytes;
            ExpertPtrs ep = moe_unpack_ptrs(ep_blob, &L);
            uint32_t p = 0u;
            for (; p + 1u < n_tok; p += 2u) {
                uint32_t t0 = bucket_tok[offsets[e] + p];
                uint32_t t1 = bucket_tok[offsets[e] + p + 1u];
#if E08_HAS_AVX2
                q4r_gemv2_avx2(ep.gate_q, ep.gate_s, &b_acts[t0], &b_acts[t1], 0u, I, H, sc.gate, g2);
                q4r_gemv2_avx2(ep.up_q,   ep.up_s,   &b_acts[t0], &b_acts[t1], 0u, I, H, sc.up,   u2);
                for (uint32_t i = 0u; i < I; ++i) {
                    float a = sc.gate[i], b = g2[i];
                    sc.gate[i] = (a / (1.0f + expf(-a))) * sc.up[i];
                    g2[i]      = (b / (1.0f + expf(-b))) * u2[i];
                }
                quantize_q4r_act(sc.gate, I, &act_h1);
                quantize_q4r_act(g2, I, &act_h2);
                q4r_gemv2_avx2(ep.down_q, ep.down_s, &act_h1, &act_h2, 0u, H, I, sc.down, d2);
#else
                q4r_gemv2_scalar(ep.gate_q, ep.gate_s, &b_acts[t0], &b_acts[t1], 0u, I, H, sc.gate, g2);
                q4r_gemv2_scalar(ep.up_q,   ep.up_s,   &b_acts[t0], &b_acts[t1], 0u, I, H, sc.up,   u2);
                for (uint32_t i = 0u; i < I; ++i) {
                    float a = sc.gate[i], b = g2[i];
                    sc.gate[i] = (a / (1.0f + expf(-a))) * sc.up[i];
                    g2[i]      = (b / (1.0f + expf(-b))) * u2[i];
                }
                quantize_q4r_act(sc.gate, I, &act_h1);
                quantize_q4r_act(g2, I, &act_h2);
                q4r_gemv2_scalar(ep.down_q, ep.down_s, &act_h1, &act_h2, 0u, H, I, sc.down, d2);
#endif
            }
            if (p < n_tok) {
                uint32_t t0 = bucket_tok[offsets[e] + p];
                run_expert_swiglu(pool4, ep_blob, &L, &b_acts[t0], &sc, 1.0f, E08_HAS_AVX2, y_av);
            }
        }
        double grouped_ms = e08_now_ms() - tg0;
        printf("  [Batched Prefill B=%u] Ungrouped: %.2f ms/L (%.1f tok/s) | Token-Grouped: %.2f ms/L (%.1f tok/s, %.2fx)\n",
               B, ungrouped_ms, 1000.0 * B / ungrouped_ms, grouped_ms, 1000.0 * B / grouped_ms, ungrouped_ms / grouped_ms);

        e08_aligned_free(act_h2.xq); e08_aligned_free(act_h2.xs); e08_aligned_free(act_h2.xbias);
        e08_aligned_free(g2); e08_aligned_free(u2); e08_aligned_free(d2);
        free(counts); free(offsets); free(bucket_tok); free(tok_exps);
        for (uint32_t t = 0u; t < B; ++t) {
            e08_aligned_free(b_acts[t].xq); e08_aligned_free(b_acts[t].xs); e08_aligned_free(b_acts[t].xbias);
        }
        free(b_acts);
        e08_aligned_free(x_batch);
    }

    moe_scratch_free(&sc);
    free(w_router);
    e08_aligned_free(x);
    e08_aligned_free(y_sc);
    e08_aligned_free(y_av);
    munmap(mapped, disk_bytes);
    close(fd);
    unlink(tmp_path);
}

int main(void) {
    printf("=== Exp 8C: CPU Sparse MoE Expert Streaming (4.25 bpw + mmap + Hot-Expert LRU) ===\n");
    printf("Build ISA: %s | Host AVX2+FMA+F16C: %s | Online CPUs: %u | Initial VmRSS: %.1f MiB\n",
           e08_build_isa_name(),
           e08_host_has_avx2_fma_f16c() ? "yes" : "no",
           e08_online_cpus(),
           (double)e08_rss_bytes() / (1024.0 * 1024.0));

    E08Pool pool4;
    e08_pool_init(&pool4, 4u);

    /* Config 1: Qwen3-MoE-style 64 experts, top-8 (10B-class @ 4.25 bpw = 5.02 GiB / 24L -> exceeds 2.6 GiB avail RAM!) */
    run_moe_suite(&pool4, "Qwen3-MoE-64x-10B", 64u, 8u, 2048u, 1024u, 4u, 24u,
                  "/home/ticket/workspaces/lila/source/engine/experiments/e08_scale_multiarch/.tmp_moe_qwen3.bin");

    /* Config 2: Mixtral-8x-style 8 experts, top-2 (8x small-medium 3.76 GiB / 24L) */
    run_moe_suite(&pool4, "Mixtral-8x-Small", 8u, 2u, 2048u, 6144u, 4u, 24u,
                  "/home/ticket/workspaces/lila/source/engine/experiments/e08_scale_multiarch/.tmp_moe_mix8s.bin");

    /* Config 3: Mixtral-8x7B-class single-layer streaming probe (8 experts, top-2, H=4096, I=14336 -> 749 MiB/L, 23.4 GiB/32L) */
    run_moe_suite(&pool4, "Mixtral-8x7B-47B", 8u, 2u, 4096u, 14336u, 1u, 32u,
                  "/home/ticket/workspaces/lila/source/engine/experiments/e08_scale_multiarch/.tmp_moe_mix7b.bin");

    e08_pool_destroy(&pool4);
    return 0;
}
