/*
 * exp_c1_combo_parallel.c — Exp C1: Multi-Combination Parallel Evaluation over 1 Weight Pass
 *
 * Evaluates B = 1, 2, 3, 4, 8 vectors in a single fused weight pass across all 24 layers
 * (FFN gate+up+down, DeltaNet qkv+gate+ssm_out, FA q+k+v+attn_output) of BOTH real
 * cartridges:
 *   - lila_qwen35_08b_trained.asi (Q6_K)
 *   - lila_qwen35_08b_v26_r4.asi  (Q4_REPACK, row-major + col-major ffn_down)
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

#include <immintrin.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_B 8
#define MAX_LAYERS 24

static inline double now_ns_d(void) { return (double)asi_monotonic_ns(); }

static int cmp_double(const void *a, const void *b)
{
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static inline const uint8_t *tensor_data(const AsiV2Cartridge *cart, const AsiV2TensorEntry *t)
{
    return cart->weights_data + t->data_offset;
}

static inline void prefetch_full_row(const uint8_t *rp, size_t row_bytes)
{
    for (size_t off = 0; off < row_bytes; off += 128)
        LILA_PREFETCH(rp + off);
}

/* ───────────────────── Custom Fused dot_B Kernels (Q6_K & Q4_REPACK) ───────────────────── */

/*
 * Fused Q6_K x Q8_K dot_B for B in [1..8].
 * Loads each Q6_K block (210B) ONCE and accumulates dot products for all B vectors.
 * qx_all is strided by B: qx_all[b * B + k].
 */
LILA_ALWAYS_INLINE void q6k_dot_B_q8k_avx2_const(const uint8_t *row_ptr,
                                                        const LilaQ8KBlock *qx_all,
                                                        const int B,
                                                        int blocks_per_row,
                                                        float * const out_ptrs[MAX_B],
                                                        int row_idx)
{
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i mask_03 = _mm256_set1_epi8(0x03);
    const __m256i shuf_q0 = _mm256_setr_epi8(0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1, 2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3);
    const __m256i shuf_q1 = _mm256_setr_epi8(4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5, 6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7);
    const __m256i shuf_q2 = _mm256_setr_epi8(8,9,8,9,8,9,8,9,8,9,8,9,8,9,8,9, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11);
    const __m256i shuf_q3 = _mm256_setr_epi8(12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15);

    __m256 sum_vec[MAX_B];
    float bias[MAX_B];
    for (int k = 0; k < B; ++k)
    {
        sum_vec[k] = _mm256_setzero_ps();
        bias[k] = 0.0f;
    }

    for (int b = 0; b < blocks_per_row; ++b)
    {
        const uint8_t *block = row_ptr + (size_t)b * Q6_K_BLOCK_SIZE;
        uint16_t d_raw;
        memcpy(&d_raw, block + 208, 2);
        float d = fp16_to_fp32(d_raw);
        const LilaQ8KBlock *xb = qx_all + (size_t)b * (size_t)B;

        __m256i sumi[MAX_B];
        int32_t sbias[MAX_B];
        for (int k = 0; k < B; ++k)
        {
            sumi[k] = _mm256_setzero_si256();
            sbias[k] = 0;
        }

        for (int half = 0; half < 2; ++half)
        {
            const uint8_t *ql_h = block + half * 64;
            const uint8_t *qh_h = block + 128 + half * 32;
            const int8_t  *sc_h = (const int8_t *)(block + 192) + half * 8;
            int sb_base = half * 4;

            __m128i sc8 = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)sc_h));
            __m256i sc_b = _mm256_broadcastsi128_si256(sc8);
            for (int k = 0; k < B; ++k)
            {
                __m128i bs128 = _mm_loadu_si128((const __m128i *)(xb[k].bsums + sb_base * 2));
                sbias[k] += lila_q6k_hsum_bsums_sse(sc8, bs128);
            }

            __m256i ql0 = _mm256_loadu_si256((const __m256i *)(ql_h + 0));
            __m256i ql1 = _mm256_loadu_si256((const __m256i *)(ql_h + 32));
            __m256i qh0 = _mm256_loadu_si256((const __m256i *)qh_h);

            #define C1_Q6_ACC(Q_IDX, U_EXPR, SHUF) do { \
                __m256i u = (U_EXPR); \
                __m256i sv_w = _mm256_shuffle_epi8(sc_b, (SHUF)); \
                int qs_off = (sb_base + (Q_IDX)) * 32; \
                for (int k = 0; k < B; ++k) { \
                    __m256i xv = _mm256_loadu_si256((const __m256i *)(xb[k].qs + qs_off)); \
                    sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(_mm256_maddubs_epi16(u, xv), sv_w)); \
                } \
            } while (0)

            C1_Q6_ACC(0, _mm256_or_si256(_mm256_and_si256(ql0, mask_0f), _mm256_slli_epi16(_mm256_and_si256(qh0, mask_03), 4)), shuf_q0);
            C1_Q6_ACC(1, _mm256_or_si256(_mm256_and_si256(ql1, mask_0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 2), mask_03), 4)), shuf_q1);
            C1_Q6_ACC(2, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 4), mask_03), 4)), shuf_q2);
            C1_Q6_ACC(3, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 6), mask_03), 4)), shuf_q3);
            #undef C1_Q6_ACC
        }

        for (int k = 0; k < B; ++k)
        {
            float xd = d * xb[k].d;
            sum_vec[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi[k]), _mm256_set1_ps(xd), sum_vec[k]);
            bias[k] += 32.0f * xd * (float)sbias[k];
        }
    }

    for (int k = 0; k < B; ++k)
        out_ptrs[k][row_idx] = lila_hsum_f32_avx2(sum_vec[k]) - bias[k];
}

/*
 * Fused Q4_REPACK x Q8_64 dot_B for B in [1..8].
 * Loads each Q4_REPACK block (34B) ONCE and accumulates dot products for all B vectors.
 * qx_all is strided by B: qx_all[b * B + k].
 */
LILA_ALWAYS_INLINE void q4_repack_dot_B_q8_avx2_const(const uint8_t *row_ptr,
                                                             const LilaQ8_64Block *qx_all,
                                                             const int B,
                                                             int n_blk,
                                                             float * const out_ptrs[MAX_B],
                                                             int row_idx)
{
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 acc[MAX_B];
    float bias[MAX_B];
    for (int k = 0; k < B; ++k)
    {
        acc[k] = _mm256_setzero_ps();
        bias[k] = 0.0f;
    }

    for (int b = 0; b < n_blk; ++b)
    {
        const uint8_t *blk = row_ptr + (size_t)b * Q4_REPACK_BLOCK_SIZE;
        uint16_t d_raw;
        memcpy(&d_raw, blk, 2);
        float sw = _cvtsh_ss(d_raw);
        __m256i wb = _mm256_loadu_si256((const __m256i *)(blk + 2));
        __m256i w_lo = _mm256_and_si256(wb, mask_lo);
        __m256i w_hi = _mm256_and_si256(_mm256_srli_epi16(wb, 4), mask_lo);
        const LilaQ8_64Block *xb = qx_all + (size_t)b * (size_t)B;

        for (int k = 0; k < B; ++k)
        {
            __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_lo, _mm256_load_si256((const __m256i *)(xb[k].qs + 0))), ones16);
            __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_hi, _mm256_load_si256((const __m256i *)(xb[k].qs + 32))), ones16);
            __m256i p = _mm256_add_epi32(p0, p1);
            acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(sw * xb[k].d), acc[k]);
            bias[k] += sw * xb[k].bias;
        }
    }

    for (int k = 0; k < B; ++k)
        out_ptrs[k][row_idx] = lila_hsum_f32_avx2(acc[k]) + bias[k];
}

/*
 * Fused Column-Major Q4_REPACK matvec for B in [1..8].
 * Each 34-byte weight block (64 rows) is loaded ONCE and applied to all B output vectors.
 */
static inline void q4_repack_col_major_matvec_B(float * const outs[MAX_B],
                                                int B,
                                                const uint8_t *w,
                                                const float * const ins[MAX_B],
                                                int row_start,
                                                int row_end,
                                                int total_rows,
                                                int cols)
{
    for (int k = 0; k < B; ++k)
        for (int r = row_start; r < row_end; ++r)
            outs[k][r] = 0.0f;

    int n_row_blk = (total_rows + Q4_REPACK_GROUP_SIZE - 1) / Q4_REPACK_GROUP_SIZE;
    size_t col_bytes = (size_t)n_row_blk * Q4_REPACK_BLOCK_SIZE;
    int rb_start = row_start / Q4_REPACK_GROUP_SIZE;
    int rb_end = (row_end - 1) / Q4_REPACK_GROUP_SIZE;

    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i v8  = _mm256_set1_epi32(8);

    for (int c = 0; c < cols; ++c)
    {
        const uint8_t *col_ptr = w + (size_t)c * col_bytes;
        if (c + 1 < cols)
            LILA_PREFETCH(w + (size_t)(c + 1) * col_bytes + (size_t)rb_start * Q4_REPACK_BLOCK_SIZE);

        for (int rb = rb_start; rb <= rb_end; ++rb)
        {
            int r0 = rb * Q4_REPACK_GROUP_SIZE;
            int full_blk = (r0 >= row_start && r0 + Q4_REPACK_GROUP_SIZE <= row_end);
            const uint8_t *bp = col_ptr + (size_t)rb * Q4_REPACK_BLOCK_SIZE;
            uint16_t d_raw;
            memcpy(&d_raw, bp, 2);
            float d = fp16_to_fp32(d_raw);

            if (full_blk)
            {
                __m256i q = _mm256_loadu_si256((const __m256i *)(bp + 2));
                __m256i qlo = _mm256_and_si256(q, m0f);
                __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f);
                __m128i lo0 = _mm256_castsi256_si128(qlo);
                __m128i lo1 = _mm256_extracti128_si256(qlo, 1);
                __m128i hi0 = _mm256_castsi256_si128(qhi);
                __m128i hi1 = _mm256_extracti128_si256(qhi, 1);

                __m256 w0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo0), v8));
                __m256 w1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo0, 8)), v8));
                __m256 w2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo1), v8));
                __m256 w3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo1, 8)), v8));
                __m256 w4 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi0), v8));
                __m256 w5 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi0, 8)), v8));
                __m256 w6 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi1), v8));
                __m256 w7 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi1, 8)), v8));

                for (int k = 0; k < B; ++k)
                {
                    __m256 sv = _mm256_set1_ps(d * ins[k][c]);
                    float *op = outs[k] + r0;
                    _mm256_storeu_ps(op +  0, _mm256_fmadd_ps(sv, w0, _mm256_loadu_ps(op +  0)));
                    _mm256_storeu_ps(op +  8, _mm256_fmadd_ps(sv, w1, _mm256_loadu_ps(op +  8)));
                    _mm256_storeu_ps(op + 16, _mm256_fmadd_ps(sv, w2, _mm256_loadu_ps(op + 16)));
                    _mm256_storeu_ps(op + 24, _mm256_fmadd_ps(sv, w3, _mm256_loadu_ps(op + 24)));
                    _mm256_storeu_ps(op + 32, _mm256_fmadd_ps(sv, w4, _mm256_loadu_ps(op + 32)));
                    _mm256_storeu_ps(op + 40, _mm256_fmadd_ps(sv, w5, _mm256_loadu_ps(op + 40)));
                    _mm256_storeu_ps(op + 48, _mm256_fmadd_ps(sv, w6, _mm256_loadu_ps(op + 48)));
                    _mm256_storeu_ps(op + 56, _mm256_fmadd_ps(sv, w7, _mm256_loadu_ps(op + 56)));
                }
            }
            else
            {
                const uint8_t *qs = bp + 2;
                int j_start = (row_start > r0) ? (row_start - r0) : 0;
                int j_end = (row_end < r0 + Q4_REPACK_GROUP_SIZE) ? (row_end - r0) : Q4_REPACK_GROUP_SIZE;
                for (int j = j_start; j < j_end; ++j)
                {
                    uint8_t byte = qs[j & 31];
                    int8_t nib = (j < 32) ? (int8_t)(byte & 0x0F) : (int8_t)(byte >> 4);
                    float wv = d * (float)(nib - 8);
                    for (int k = 0; k < B; ++k)
                        outs[k][r0 + j] += wv * ins[k][c];
                }
            }
        }
    }
}

/* ───────────────────── Thread Pool Workers ───────────────────── */

typedef struct {
    const uint8_t *w[4];
    float *outs[4][MAX_B];
    int rows[4];
    int cols;
    int n_mats;
    int B;
    uint32_t quant_type[4];
    uint32_t layout_flags[4];
    const LilaQ8KBlock *qx_all;
    const LilaQ8_64Block *qx64_all;
    const float *in_f32[MAX_B];
    int bpr;
    int n_blk64;
    _Alignas(64) atomic_int next_row[4];
} C1FusedCtx;

static void c1_seq_b1_range(const uint8_t *w, float *out, const LilaQ8KBlock *qx,
                            const LilaQ8_64Block *qx64, const float *in_f32,
                            int start, int end, int total_rows, int cols,
                            int bpr, int n_blk64, uint32_t quant_type, uint32_t layout_flags)
{
    if (quant_type == ASI_QUANT_Q4_REPACK && (layout_flags & ASI_TENSOR_LAYOUT_COL_MAJOR))
    {
        q4_repack_col_major_matvec_range(out, w, in_f32, start, end, total_rows, cols, NULL, 0);
    }
    else if (quant_type == ASI_QUANT_Q4_REPACK)
    {
        /*
         * Direct 2-row AVX2 kernel matching q4_repack_matvec_range WITHOUT its
         * per-chunk uncached asi_cpu_has_avx2_fma_f16c() CPUID VM-exit overhead
         * on WSL2 (~20 ms/pass across 11,712 chunks), ensuring a fair B=1 baseline.
         */
        size_t rb = (size_t)n_blk64 * Q4_REPACK_BLOCK_SIZE;
        int i = start;
        for (; i + 1 < end; i += 2)
        {
            const uint8_t *rp = w + (size_t)i * rb;
            if (i + 3 < end)
            {
                prefetch_full_row(rp + 2 * rb, rb);
                prefetch_full_row(rp + 3 * rb, rb);
            }
            q4_repack_dot2_q8_64_avx2(rp, rp + rb, qx64, n_blk64, &out[i], &out[i + 1]);
        }
        for (; i < end; ++i)
        {
            const uint8_t *rp = w + (size_t)i * rb;
            if (i + 2 < end) prefetch_full_row(rp + 2 * rb, rb);
            out[i] = q4_repack_dot_q8_64_simd(rp, qx64, n_blk64);
        }
    }
    else
    {
        size_t rb = (size_t)bpr * Q6_K_BLOCK_SIZE;
        int i = start;
        for (; i + 1 < end; i += 2)
        {
            const uint8_t *rp = w + (size_t)i * rb;
            if (i + 3 < end)
            {
                prefetch_full_row(rp + 2 * rb, rb);
                prefetch_full_row(rp + 3 * rb, rb);
            }
            q6k_dot2_q8k_avx2(rp, rp + rb, qx, bpr, &out[i], &out[i + 1]);
        }
        for (; i < end; ++i)
        {
            const uint8_t *rp = w + (size_t)i * rb;
            if (i + 2 < end) prefetch_full_row(rp + 2 * rb, rb);
            out[i] = q6k_dot_q8k_simd(rp, qx, bpr);
        }
    }
}

static void c1_fused_range(const uint8_t *w, float * const outs[MAX_B],
                           const LilaQ8KBlock *qx_all, const LilaQ8_64Block *qx64_all,
                           const float * const in_f32[MAX_B],
                           int start, int end, int total_rows, int cols,
                           int bpr, int n_blk64, int B,
                           uint32_t quant_type, uint32_t layout_flags)
{
    if (quant_type == ASI_QUANT_Q4_REPACK && (layout_flags & ASI_TENSOR_LAYOUT_COL_MAJOR))
    {
        q4_repack_col_major_matvec_B(outs, B, w, in_f32, start, end, total_rows, cols);
    }
    else if (quant_type == ASI_QUANT_Q4_REPACK)
    {
        size_t rb = (size_t)n_blk64 * Q4_REPACK_BLOCK_SIZE;
        #define RUN_Q4_LOOP(B_CONST) do { \
            for (int i = start; i < end; ++i) { \
                const uint8_t *rp = w + (size_t)i * rb; \
                if (i + 2 < end) prefetch_full_row(rp + 2 * rb, rb); \
                q4_repack_dot_B_q8_avx2_const(rp, qx64_all, (B_CONST), n_blk64, outs, i); \
            } \
        } while (0)
        switch (B) {
            case 1: RUN_Q4_LOOP(1); break;
            case 2: RUN_Q4_LOOP(2); break;
            case 3: RUN_Q4_LOOP(3); break;
            case 4: RUN_Q4_LOOP(4); break;
            case 8: RUN_Q4_LOOP(8); break;
            default: RUN_Q4_LOOP(B); break;
        }
        #undef RUN_Q4_LOOP
    }
    else
    {
        size_t rb = (size_t)bpr * Q6_K_BLOCK_SIZE;
        #define RUN_Q6_LOOP(B_CONST) do { \
            for (int i = start; i < end; ++i) { \
                const uint8_t *rp = w + (size_t)i * rb; \
                if (i + 2 < end) prefetch_full_row(rp + 2 * rb, rb); \
                q6k_dot_B_q8k_avx2_const(rp, qx_all, (B_CONST), bpr, outs, i); \
            } \
        } while (0)
        switch (B) {
            case 1: RUN_Q6_LOOP(1); break;
            case 2: RUN_Q6_LOOP(2); break;
            case 3: RUN_Q6_LOOP(3); break;
            case 4: RUN_Q6_LOOP(4); break;
            case 8: RUN_Q6_LOOP(8); break;
            default: RUN_Q6_LOOP(B); break;
        }
        #undef RUN_Q6_LOOP
    }
}

static void c1_seq_worker(int tid, int n_threads, void *vctx)
{
    (void)tid;
    C1FusedCtx *ctx = (C1FusedCtx *)vctx;
    for (int m = 0; m < ctx->n_mats; ++m)
    {
        int total = ctx->rows[m];
        int chunk = (ctx->quant_type[m] == ASI_QUANT_Q4_REPACK && (ctx->layout_flags[m] & ASI_TENSOR_LAYOUT_COL_MAJOR))
                        ? 128
                        : ((total >= 256) ? 32 : 16);
        if (n_threads <= 1)
        {
            c1_seq_b1_range(ctx->w[m], ctx->outs[m][0], ctx->qx_all, ctx->qx64_all, ctx->in_f32[0],
                            0, total, total, ctx->cols, ctx->bpr, ctx->n_blk64,
                            ctx->quant_type[m], ctx->layout_flags[m]);
            continue;
        }
        for (;;)
        {
            int start = atomic_fetch_add_explicit(&ctx->next_row[m], chunk, memory_order_relaxed);
            if (start >= total) break;
            int end = start + chunk;
            if (end > total) end = total;
            c1_seq_b1_range(ctx->w[m], ctx->outs[m][0], ctx->qx_all, ctx->qx64_all, ctx->in_f32[0],
                            start, end, total, ctx->cols, ctx->bpr, ctx->n_blk64,
                            ctx->quant_type[m], ctx->layout_flags[m]);
        }
    }
}

static void c1_fused_worker(int tid, int n_threads, void *vctx)
{
    (void)tid;
    C1FusedCtx *ctx = (C1FusedCtx *)vctx;
    for (int m = 0; m < ctx->n_mats; ++m)
    {
        int total = ctx->rows[m];
        int chunk = (ctx->quant_type[m] == ASI_QUANT_Q4_REPACK && (ctx->layout_flags[m] & ASI_TENSOR_LAYOUT_COL_MAJOR))
                        ? 128
                        : ((total >= 256) ? 32 : 16);
        if (n_threads <= 1)
        {
            c1_fused_range(ctx->w[m], ctx->outs[m], ctx->qx_all, ctx->qx64_all, ctx->in_f32,
                           0, total, total, ctx->cols, ctx->bpr, ctx->n_blk64, ctx->B,
                           ctx->quant_type[m], ctx->layout_flags[m]);
            continue;
        }
        for (;;)
        {
            int start = atomic_fetch_add_explicit(&ctx->next_row[m], chunk, memory_order_relaxed);
            if (start >= total) break;
            int end = start + chunk;
            if (end > total) end = total;
            c1_fused_range(ctx->w[m], ctx->outs[m], ctx->qx_all, ctx->qx64_all, ctx->in_f32,
                           start, end, total, ctx->cols, ctx->bpr, ctx->n_blk64, ctx->B,
                           ctx->quant_type[m], ctx->layout_flags[m]);
        }
    }
}

/* ───────────────────── 24-Layer Projection Set ───────────────────── */

typedef struct {
    int is_full;
    const AsiV2TensorEntry *ffn_gate, *ffn_up, *ffn_down;
    const AsiV2TensorEntry *attn_qkv, *attn_gate, *ssm_out;
    const AsiV2TensorEntry *attn_q, *attn_k, *attn_v, *attn_output;
} C1Layer;

typedef struct {
    AsiV2Cartridge cart;
    C1Layer layers[MAX_LAYERS];
    uint32_t n_layers;
    AsiThreadPool *pool;
    uint64_t total_weight_bytes;

    /* Per-B input & output buffers */
    float *in_hidden[MAX_B];     /* hidden_size (1024) */
    float *in_ssm_inner[MAX_B];  /* ssm_inner_size (2048) */
    float *in_fa_out[MAX_B];     /* n_heads * head_dim (2048) */
    float *in_ffn[MAX_B];        /* intermediate_size (3584) */

    float *out_qkv[MAX_B];
    float *out_z[MAX_B];
    float *out_q[MAX_B];
    float *out_k[MAX_B];
    float *out_v[MAX_B];
    float *out_proj[MAX_B];
    float *out_ffn_gate[MAX_B];
    float *out_ffn_up[MAX_B];

    /* Strided quantized input buffers (max cols = 3584 -> 14 Q8K blocks or 56 Q8_64 blocks) */
    LilaQ8KBlock *qx_buf;
    LilaQ8_64Block *qx64_buf;
} C1Model;

static const AsiV2TensorEntry *must_t(const AsiV2Cartridge *c, const char *name)
{
    const AsiV2TensorEntry *t = asi_v2_find_tensor(c, name);
    if (!t) { fprintf(stderr, "Missing tensor: %s\n", name); exit(1); }
    return t;
}

static void fill_deterministic(float *buf, size_t n, uint32_t seed)
{
    uint32_t x = seed ? seed : 1u;
    for (size_t i = 0; i < n; ++i)
    {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        buf[i] = ((float)(x & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
    }
}

static void c1_model_init(C1Model *m, const char *path, int n_threads)
{
    memset(m, 0, sizeof(*m));
    char err[256] = {0};
    if (asi_v2_open(path, &m->cart, err, sizeof(err)) != 0)
    {
        fprintf(stderr, "asi_v2_open(%s) failed: %s\n", path, err);
        exit(1);
    }
    const AsiV2ModelConfig *c = &m->cart.config;
    m->n_layers = c->n_layers;
    m->pool = asi_pool_create(n_threads);

    char nm[64];
    for (uint32_t i = 0; i < m->n_layers; ++i)
    {
        C1Layer *lw = &m->layers[i];
        lw->is_full = ((i + 1) % c->full_attention_interval == 0);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate.weight", i); lw->ffn_gate = must_t(&m->cart, nm);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_up.weight", i);   lw->ffn_up   = must_t(&m->cart, nm);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_down.weight", i); lw->ffn_down = must_t(&m->cart, nm);
        m->total_weight_bytes += lw->ffn_gate->data_size + lw->ffn_up->data_size + lw->ffn_down->data_size;

        if (!lw->is_full)
        {
            snprintf(nm, sizeof(nm), "blk.%u.attn_qkv.weight", i);  lw->attn_qkv  = must_t(&m->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.attn_gate.weight", i); lw->attn_gate = must_t(&m->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_out.weight", i);   lw->ssm_out   = must_t(&m->cart, nm);
            m->total_weight_bytes += lw->attn_qkv->data_size + lw->attn_gate->data_size + lw->ssm_out->data_size;
        }
        else
        {
            snprintf(nm, sizeof(nm), "blk.%u.attn_q.weight", i);      lw->attn_q      = must_t(&m->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.attn_k.weight", i);      lw->attn_k      = must_t(&m->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.attn_v.weight", i);      lw->attn_v      = must_t(&m->cart, nm);
            snprintf(nm, sizeof(nm), "blk.%u.attn_output.weight", i); lw->attn_output = must_t(&m->cart, nm);
            m->total_weight_bytes += lw->attn_q->data_size + lw->attn_k->data_size +
                                     lw->attn_v->data_size + lw->attn_output->data_size;
        }
    }

    size_t fa_in_dim = (size_t)c->n_heads * c->head_dim;
    size_t fa_q_dim  = (size_t)c->n_heads * 2 * c->head_dim;
    size_t fa_kv_dim = (size_t)c->n_kv_heads * c->head_dim;
    size_t qkv_dim   = (size_t)c->ssm_inner_size * 3;

    for (int k = 0; k < MAX_B; ++k)
    {
        m->in_hidden[k]    = (float *)asi_aligned_alloc(64, c->hidden_size * sizeof(float));
        m->in_ssm_inner[k] = (float *)asi_aligned_alloc(64, c->ssm_inner_size * sizeof(float));
        m->in_fa_out[k]    = (float *)asi_aligned_alloc(64, fa_in_dim * sizeof(float));
        m->in_ffn[k]       = (float *)asi_aligned_alloc(64, c->intermediate_size * sizeof(float));

        m->out_qkv[k]      = (float *)asi_aligned_alloc(64, qkv_dim * sizeof(float));
        m->out_z[k]        = (float *)asi_aligned_alloc(64, c->ssm_inner_size * sizeof(float));
        m->out_q[k]        = (float *)asi_aligned_alloc(64, fa_q_dim * sizeof(float));
        m->out_k[k]        = (float *)asi_aligned_alloc(64, fa_kv_dim * sizeof(float));
        m->out_v[k]        = (float *)asi_aligned_alloc(64, fa_kv_dim * sizeof(float));
        m->out_proj[k]     = (float *)asi_aligned_alloc(64, c->hidden_size * sizeof(float));
        m->out_ffn_gate[k] = (float *)asi_aligned_alloc(64, c->intermediate_size * sizeof(float));
        m->out_ffn_up[k]   = (float *)asi_aligned_alloc(64, c->intermediate_size * sizeof(float));

        fill_deterministic(m->in_hidden[k],    c->hidden_size,       (uint32_t)(101 + k * 17));
        fill_deterministic(m->in_ssm_inner[k], c->ssm_inner_size,    (uint32_t)(202 + k * 19));
        fill_deterministic(m->in_fa_out[k],    fa_in_dim,            (uint32_t)(303 + k * 23));
        fill_deterministic(m->in_ffn[k],       c->intermediate_size, (uint32_t)(404 + k * 29));
    }

    m->qx_buf   = lila_q8k_alloc((size_t)64 * MAX_B);
    m->qx64_buf = lila_q8_64_alloc((size_t)64 * MAX_B);
}

static void c1_model_free(C1Model *m)
{
    for (int k = 0; k < MAX_B; ++k)
    {
        asi_aligned_free(m->in_hidden[k]);
        asi_aligned_free(m->in_ssm_inner[k]);
        asi_aligned_free(m->in_fa_out[k]);
        asi_aligned_free(m->in_ffn[k]);
        asi_aligned_free(m->out_qkv[k]);
        asi_aligned_free(m->out_z[k]);
        asi_aligned_free(m->out_q[k]);
        asi_aligned_free(m->out_k[k]);
        asi_aligned_free(m->out_v[k]);
        asi_aligned_free(m->out_proj[k]);
        asi_aligned_free(m->out_ffn_gate[k]);
        asi_aligned_free(m->out_ffn_up[k]);
    }
    asi_aligned_free(m->qx_buf);
    asi_aligned_free(m->qx64_buf);
    asi_pool_destroy(m->pool);
    asi_v2_close(&m->cart);
}

/* ───────────────────── Dispatchers ───────────────────── */

static void run_group(C1Model *m, const AsiV2TensorEntry **ts, float *outs[][MAX_B],
                      int n_mats, float * const ins[MAX_B], int cols, int B,
                      int fused, double *quant_ns, double *mv_ns, double *col_ns)
{
    double t0 = now_ns_d();
    int is_q4r = (ts[0]->quant_type == ASI_QUANT_Q4_REPACK);
    int is_col = (ts[0]->layout_flags & ASI_TENSOR_LAYOUT_COL_MAJOR) != 0;

    if (!fused)
    {
        /* Sequential B=1 pass for vector idx=0 (caller loops B times) */
        if (is_q4r && !is_col)
            quantize_vec_q8_64(m->qx64_buf, ins[0], cols);
        else if (!is_q4r)
            quantize_vec_q8k(m->qx_buf, ins[0], cols);

        double t1 = now_ns_d();
        if (quant_ns) *quant_ns += (t1 - t0);

        C1FusedCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.n_mats = n_mats;
        ctx.cols = cols;
        ctx.B = 1;
        ctx.bpr = (cols + QK_K - 1) / QK_K;
        ctx.n_blk64 = (cols + Q4_REPACK_GROUP_SIZE - 1) / Q4_REPACK_GROUP_SIZE;
        ctx.qx_all = m->qx_buf;
        ctx.qx64_all = m->qx64_buf;
        ctx.in_f32[0] = ins[0];
        for (int i = 0; i < n_mats; ++i)
        {
            ctx.w[i] = tensor_data(&m->cart, ts[i]);
            ctx.outs[i][0] = outs[i][0];
            ctx.rows[i] = (int)ts[i]->shape[1];
            ctx.quant_type[i] = ts[i]->quant_type;
            ctx.layout_flags[i] = ts[i]->layout_flags;
            atomic_init(&ctx.next_row[i], 0);
        }
        asi_pool_run(m->pool, c1_seq_worker, &ctx);
        double dt = now_ns_d() - t1;
        if (mv_ns) *mv_ns += dt;
        if (is_col && col_ns) *col_ns += dt;
    }
    else
    {
        if (is_q4r && !is_col)
        {
            for (int k = 0; k < B; ++k)
                quantize_vec_q8_64_strided(m->qx64_buf + k, B, ins[k], cols);
        }
        else if (!is_q4r)
        {
            for (int k = 0; k < B; ++k)
                quantize_vec_q8k_strided(m->qx_buf + k, B, ins[k], cols);
        }
        double t1 = now_ns_d();
        if (quant_ns) *quant_ns += (t1 - t0);

        C1FusedCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.n_mats = n_mats;
        ctx.cols = cols;
        ctx.B = B;
        ctx.bpr = (cols + QK_K - 1) / QK_K;
        ctx.n_blk64 = (cols + Q4_REPACK_GROUP_SIZE - 1) / Q4_REPACK_GROUP_SIZE;
        ctx.qx_all = m->qx_buf;
        ctx.qx64_all = m->qx64_buf;
        for (int k = 0; k < B; ++k) ctx.in_f32[k] = ins[k];
        for (int i = 0; i < n_mats; ++i)
        {
            ctx.w[i] = tensor_data(&m->cart, ts[i]);
            for (int k = 0; k < B; ++k) ctx.outs[i][k] = outs[i][k];
            ctx.rows[i] = (int)ts[i]->shape[1];
            ctx.quant_type[i] = ts[i]->quant_type;
            ctx.layout_flags[i] = ts[i]->layout_flags;
            atomic_init(&ctx.next_row[i], 0);
        }
        asi_pool_run(m->pool, c1_fused_worker, &ctx);
        double dt = now_ns_d() - t1;
        if (mv_ns) *mv_ns += dt;
        if (is_col && col_ns) *col_ns += dt;
    }
}

static void run_24_layers_seq_one(C1Model *m, int vec_idx, double *quant_ns, double *mv_ns, double *col_ns)
{
    const AsiV2ModelConfig *c = &m->cart.config;
    float *in_h[MAX_B]  = { m->in_hidden[vec_idx] };
    float *in_dn[MAX_B] = { m->in_ssm_inner[vec_idx] };
    float *in_fa[MAX_B] = { m->in_fa_out[vec_idx] };
    float *in_ff[MAX_B] = { m->in_ffn[vec_idx] };

    for (uint32_t l = 0; l < m->n_layers; ++l)
    {
        C1Layer *lw = &m->layers[l];
        if (!lw->is_full)
        {
            const AsiV2TensorEntry *ts[2] = { lw->attn_qkv, lw->attn_gate };
            float *outs[2][MAX_B];
            outs[0][0] = m->out_qkv[vec_idx];
            outs[1][0] = m->out_z[vec_idx];
            run_group(m, ts, outs, 2, in_h, (int)c->hidden_size, 1, 0, quant_ns, mv_ns, col_ns);

            const AsiV2TensorEntry *ts_o[1] = { lw->ssm_out };
            float *outs_o[1][MAX_B];
            outs_o[0][0] = m->out_proj[vec_idx];
            run_group(m, ts_o, outs_o, 1, in_dn, (int)c->ssm_inner_size, 1, 0, quant_ns, mv_ns, col_ns);
        }
        else
        {
            const AsiV2TensorEntry *ts[3] = { lw->attn_q, lw->attn_k, lw->attn_v };
            float *outs[3][MAX_B];
            outs[0][0] = m->out_q[vec_idx];
            outs[1][0] = m->out_k[vec_idx];
            outs[2][0] = m->out_v[vec_idx];
            run_group(m, ts, outs, 3, in_h, (int)c->hidden_size, 1, 0, quant_ns, mv_ns, col_ns);

            const AsiV2TensorEntry *ts_o[1] = { lw->attn_output };
            float *outs_o[1][MAX_B];
            outs_o[0][0] = m->out_proj[vec_idx];
            run_group(m, ts_o, outs_o, 1, in_fa, (int)(c->n_heads * c->head_dim), 1, 0, quant_ns, mv_ns, col_ns);
        }

        const AsiV2TensorEntry *fts[2] = { lw->ffn_gate, lw->ffn_up };
        float *fouts[2][MAX_B];
        fouts[0][0] = m->out_ffn_gate[vec_idx];
        fouts[1][0] = m->out_ffn_up[vec_idx];
        run_group(m, fts, fouts, 2, in_h, (int)c->hidden_size, 1, 0, quant_ns, mv_ns, col_ns);

        const AsiV2TensorEntry *dts[1] = { lw->ffn_down };
        float *douts[1][MAX_B];
        douts[0][0] = m->out_proj[vec_idx];
        run_group(m, dts, douts, 1, in_ff, (int)c->intermediate_size, 1, 0, quant_ns, mv_ns, col_ns);
    }
}

static void run_24_layers_fused(C1Model *m, int B, double *quant_ns, double *mv_ns, double *col_ns)
{
    const AsiV2ModelConfig *c = &m->cart.config;
    for (uint32_t l = 0; l < m->n_layers; ++l)
    {
        C1Layer *lw = &m->layers[l];
        if (!lw->is_full)
        {
            const AsiV2TensorEntry *ts[2] = { lw->attn_qkv, lw->attn_gate };
            float *outs[2][MAX_B];
            for (int k = 0; k < B; ++k) { outs[0][k] = m->out_qkv[k]; outs[1][k] = m->out_z[k]; }
            run_group(m, ts, outs, 2, m->in_hidden, (int)c->hidden_size, B, 1, quant_ns, mv_ns, col_ns);

            const AsiV2TensorEntry *ts_o[1] = { lw->ssm_out };
            float *outs_o[1][MAX_B];
            for (int k = 0; k < B; ++k) outs_o[0][k] = m->out_proj[k];
            run_group(m, ts_o, outs_o, 1, m->in_ssm_inner, (int)c->ssm_inner_size, B, 1, quant_ns, mv_ns, col_ns);
        }
        else
        {
            const AsiV2TensorEntry *ts[3] = { lw->attn_q, lw->attn_k, lw->attn_v };
            float *outs[3][MAX_B];
            for (int k = 0; k < B; ++k) {
                outs[0][k] = m->out_q[k];
                outs[1][k] = m->out_k[k];
                outs[2][k] = m->out_v[k];
            }
            run_group(m, ts, outs, 3, m->in_hidden, (int)c->hidden_size, B, 1, quant_ns, mv_ns, col_ns);

            const AsiV2TensorEntry *ts_o[1] = { lw->attn_output };
            float *outs_o[1][MAX_B];
            for (int k = 0; k < B; ++k) outs_o[0][k] = m->out_proj[k];
            run_group(m, ts_o, outs_o, 1, m->in_fa_out, (int)(c->n_heads * c->head_dim), B, 1, quant_ns, mv_ns, col_ns);
        }

        const AsiV2TensorEntry *fts[2] = { lw->ffn_gate, lw->ffn_up };
        float *fouts[2][MAX_B];
        for (int k = 0; k < B; ++k) {
            fouts[0][k] = m->out_ffn_gate[k];
            fouts[1][k] = m->out_ffn_up[k];
        }
        run_group(m, fts, fouts, 2, m->in_hidden, (int)c->hidden_size, B, 1, quant_ns, mv_ns, col_ns);

        const AsiV2TensorEntry *dts[1] = { lw->ffn_down };
        float *douts[1][MAX_B];
        for (int k = 0; k < B; ++k) douts[0][k] = m->out_proj[k];
        run_group(m, dts, douts, 1, m->in_ffn, (int)c->intermediate_size, B, 1, quant_ns, mv_ns, col_ns);
    }
}

/* ───────────────────── Parity Verification ───────────────────── */

static double solve_chain_alpha(double ratio, int K)
{
    if (ratio <= 1.0) return 0.0;
    if (ratio >= (double)(K + 1)) return 1.0;
    double lo = 0.0, hi = 1.0;
    for (int it = 0; it < 40; ++it)
    {
        double mid = 0.5 * (lo + hi);
        double s = 1.0, p = 1.0;
        for (int k = 1; k <= K; ++k) { p *= mid; s += p; }
        if (s < ratio) lo = mid; else hi = mid;
    }
    return 0.5 * (lo + hi);
}

static void verify_parity_for_B(C1Model *m, int B, const char *label)
{
    const AsiV2ModelConfig *c = &m->cart.config;
    size_t hidden = c->hidden_size;
    size_t inter  = c->intermediate_size;
    size_t qkv_d  = c->ssm_inner_size * 3;
    size_t ssm_d  = c->ssm_inner_size;
    size_t fa_in_d = (size_t)c->n_heads * c->head_dim;
    size_t fa_q_d = (size_t)c->n_heads * 2 * c->head_dim;
    size_t fa_kv_d = (size_t)c->n_kv_heads * c->head_dim;

    /* Allocate reference outputs across all 10 projection types */
    float *ref_gate[MAX_B], *ref_up[MAX_B], *ref_down[MAX_B];
    float *ref_q[MAX_B], *ref_k[MAX_B], *ref_v[MAX_B], *ref_fa_o[MAX_B];
    float *ref_qkv[MAX_B], *ref_z[MAX_B], *ref_ssm_o[MAX_B];
    for (int k = 0; k < B; ++k)
    {
        ref_gate[k]  = (float *)malloc(inter * sizeof(float));
        ref_up[k]    = (float *)malloc(inter * sizeof(float));
        ref_down[k]  = (float *)malloc(hidden * sizeof(float));
        ref_q[k]     = (float *)malloc(fa_q_d * sizeof(float));
        ref_k[k]     = (float *)malloc(fa_kv_d * sizeof(float));
        ref_v[k]     = (float *)malloc(fa_kv_d * sizeof(float));
        ref_fa_o[k]  = (float *)malloc(hidden * sizeof(float));
        ref_qkv[k]   = (float *)malloc(qkv_d * sizeof(float));
        ref_z[k]     = (float *)malloc(ssm_d * sizeof(float));
        ref_ssm_o[k] = (float *)malloc(hidden * sizeof(float));
    }

    asi_pool_begin(m->pool);

    double max_abs = 0.0;
    double dot = 0.0, n_ref = 0.0, n_f = 0.0;

    for (int k = 0; k < B; ++k)
    {
        float *in_h[MAX_B]  = { m->in_hidden[k] };
        float *in_dn[MAX_B] = { m->in_ssm_inner[k] };
        float *in_fa[MAX_B] = { m->in_fa_out[k] };
        float *in_ff[MAX_B] = { m->in_ffn[k] };

        const AsiV2TensorEntry *ts_dn[2] = { m->layers[0].attn_qkv, m->layers[0].attn_gate };
        float *outs_dn[2][MAX_B]; outs_dn[0][0] = ref_qkv[k]; outs_dn[1][0] = ref_z[k];
        run_group(m, ts_dn, outs_dn, 2, in_h, (int)hidden, 1, 0, NULL, NULL, NULL);

        const AsiV2TensorEntry *ts_so[1] = { m->layers[0].ssm_out };
        float *outs_so[1][MAX_B]; outs_so[0][0] = ref_ssm_o[k];
        run_group(m, ts_so, outs_so, 1, in_dn, (int)ssm_d, 1, 0, NULL, NULL, NULL);

        const AsiV2TensorEntry *ts_fa[3] = { m->layers[3].attn_q, m->layers[3].attn_k, m->layers[3].attn_v };
        float *outs_fa[3][MAX_B]; outs_fa[0][0] = ref_q[k]; outs_fa[1][0] = ref_k[k]; outs_fa[2][0] = ref_v[k];
        run_group(m, ts_fa, outs_fa, 3, in_h, (int)hidden, 1, 0, NULL, NULL, NULL);

        const AsiV2TensorEntry *ts_fao[1] = { m->layers[3].attn_output };
        float *outs_fao[1][MAX_B]; outs_fao[0][0] = ref_fa_o[k];
        run_group(m, ts_fao, outs_fao, 1, in_fa, (int)fa_in_d, 1, 0, NULL, NULL, NULL);

        const AsiV2TensorEntry *ts_gu[2] = { m->layers[23].ffn_gate, m->layers[23].ffn_up };
        float *outs_gu[2][MAX_B]; outs_gu[0][0] = ref_gate[k]; outs_gu[1][0] = ref_up[k];
        run_group(m, ts_gu, outs_gu, 2, in_h, (int)hidden, 1, 0, NULL, NULL, NULL);

        const AsiV2TensorEntry *ts_fd[1] = { m->layers[23].ffn_down };
        float *outs_fd[1][MAX_B]; outs_fd[0][0] = ref_down[k];
        run_group(m, ts_fd, outs_fd, 1, in_ff, (int)inter, 1, 0, NULL, NULL, NULL);
    }

    #define ACC_PARITY(REF_P, FUS_P, LEN) do { \
        for (size_t idx = 0; idx < (LEN); ++idx) { \
            double r = (double)(REF_P)[idx], f = (double)(FUS_P)[idx]; \
            double d = fabs(r - f); \
            if (d > max_abs) max_abs = d; \
            dot += r * f; n_ref += r * r; n_f += f * f; \
        } \
    } while (0)

    /* Fused DeltaNet L0 */
    {
        const AsiV2TensorEntry *ts[2] = { m->layers[0].attn_qkv, m->layers[0].attn_gate };
        float *outs[2][MAX_B];
        for (int k = 0; k < B; ++k) { outs[0][k] = m->out_qkv[k]; outs[1][k] = m->out_z[k]; }
        run_group(m, ts, outs, 2, m->in_hidden, (int)hidden, B, 1, NULL, NULL, NULL);
        for (int k = 0; k < B; ++k) {
            ACC_PARITY(ref_qkv[k], m->out_qkv[k], qkv_d);
            ACC_PARITY(ref_z[k], m->out_z[k], ssm_d);
        }
        const AsiV2TensorEntry *ts_o[1] = { m->layers[0].ssm_out };
        float *outs_o[1][MAX_B];
        for (int k = 0; k < B; ++k) outs_o[0][k] = m->out_proj[k];
        run_group(m, ts_o, outs_o, 1, m->in_ssm_inner, (int)ssm_d, B, 1, NULL, NULL, NULL);
        for (int k = 0; k < B; ++k) ACC_PARITY(ref_ssm_o[k], m->out_proj[k], hidden);
    }
    /* Fused FA L3 */
    {
        const AsiV2TensorEntry *ts[3] = { m->layers[3].attn_q, m->layers[3].attn_k, m->layers[3].attn_v };
        float *outs[3][MAX_B];
        for (int k = 0; k < B; ++k) { outs[0][k] = m->out_q[k]; outs[1][k] = m->out_k[k]; outs[2][k] = m->out_v[k]; }
        run_group(m, ts, outs, 3, m->in_hidden, (int)hidden, B, 1, NULL, NULL, NULL);
        for (int k = 0; k < B; ++k) {
            ACC_PARITY(ref_q[k], m->out_q[k], fa_q_d);
            ACC_PARITY(ref_k[k], m->out_k[k], fa_kv_d);
            ACC_PARITY(ref_v[k], m->out_v[k], fa_kv_d);
        }
        const AsiV2TensorEntry *ts_o[1] = { m->layers[3].attn_output };
        float *outs_o[1][MAX_B];
        for (int k = 0; k < B; ++k) outs_o[0][k] = m->out_proj[k];
        run_group(m, ts_o, outs_o, 1, m->in_fa_out, (int)fa_in_d, B, 1, NULL, NULL, NULL);
        for (int k = 0; k < B; ++k) ACC_PARITY(ref_fa_o[k], m->out_proj[k], hidden);
    }
    /* Fused FFN L23 */
    {
        const AsiV2TensorEntry *ts_gu[2] = { m->layers[23].ffn_gate, m->layers[23].ffn_up };
        float *outs_gu[2][MAX_B];
        for (int k = 0; k < B; ++k) { outs_gu[0][k] = m->out_ffn_gate[k]; outs_gu[1][k] = m->out_ffn_up[k]; }
        run_group(m, ts_gu, outs_gu, 2, m->in_hidden, (int)hidden, B, 1, NULL, NULL, NULL);
        for (int k = 0; k < B; ++k) {
            ACC_PARITY(ref_gate[k], m->out_ffn_gate[k], inter);
            ACC_PARITY(ref_up[k],   m->out_ffn_up[k],   inter);
        }
        const AsiV2TensorEntry *ts_fd[1] = { m->layers[23].ffn_down };
        float *outs_fd[1][MAX_B];
        for (int k = 0; k < B; ++k) outs_fd[0][k] = m->out_proj[k];
        run_group(m, ts_fd, outs_fd, 1, m->in_ffn, (int)inter, B, 1, NULL, NULL, NULL);
        for (int k = 0; k < B; ++k) ACC_PARITY(ref_down[k], m->out_proj[k], hidden);
    }
    #undef ACC_PARITY

    asi_pool_end(m->pool);

    double cos_sim = dot / (sqrt(n_ref) * sqrt(n_f) + 1e-30);
    printf("  [PARITY] %-10s B=%d: max_abs_diff=%.6g | cos_sim=%.9f | %s\n",
           label, B, max_abs, cos_sim, (cos_sim >= 0.999999) ? "PASS" : "FAIL");

    for (int k = 0; k < B; ++k)
    {
        free(ref_gate[k]); free(ref_up[k]); free(ref_down[k]);
        free(ref_q[k]); free(ref_k[k]); free(ref_v[k]); free(ref_fa_o[k]);
        free(ref_qkv[k]); free(ref_z[k]); free(ref_ssm_o[k]);
    }
}

/* ───────────────────── Benchmark Runner ───────────────────── */

static void bench_model(const char *path, const char *label, int n_threads, int warmup, int n_runs)
{
    C1Model m;
    c1_model_init(&m, path, n_threads);
    double total_mb = (double)m.total_weight_bytes / 1e6;
    double total_mib = (double)m.total_weight_bytes / (1024.0 * 1024.0);

    printf("\n================================================================================\n");
    printf("Model: %s (%s) | threads=%d | 24-layer projections = %.2f MB (%.2f MiB)\n",
           label, path, n_threads, total_mb, total_mib);
    printf("================================================================================\n");

    const int Bs[5] = { 1, 2, 3, 4, 8 };

    printf("\n--- Numerical Parity Verification (all 10 projection types) ---\n");
    for (int bi = 0; bi < 5; ++bi)
        verify_parity_for_B(&m, Bs[bi], label);

    printf("\n--- 24-Layer Weight Pass Benchmark (interleaved B sweep, warmup=%d, runs=%d) ---\n", warmup, n_runs);
    printf("%-4s | %-24s | %-24s | %-9s | %-9s | %-9s | %-8s | %-8s\n",
           "B", "Fused med [min..max](ms)", "Paired T_B/T1 [min..max]",
           "Eff Bx1", "ms/cand", "Eff GB/s", "Quant ms", "ColMj ms");
    printf("---------------------------------------------------------------------------------------------------------------------\n");

    double seq1_ms[32], seq4_ms[32];
    double fus_ms[5][32], fus_q_ms[5][32], fus_c_ms[5][32], ratio_r[5][32];

    asi_pool_begin(m.pool);

    for (int w = 0; w < warmup; ++w)
    {
        run_24_layers_seq_one(&m, 0, NULL, NULL, NULL);
        for (int bi = 0; bi < 5; ++bi)
            run_24_layers_fused(&m, Bs[bi], NULL, NULL, NULL);
    }

    for (int r = 0; r < n_runs; ++r)
    {
        double t0 = now_ns_d();
        run_24_layers_seq_one(&m, 0, NULL, NULL, NULL);
        seq1_ms[r] = (now_ns_d() - t0) * 1e-6;

        for (int bi = 0; bi < 5; ++bi)
        {
            int B = Bs[bi];
            double qns = 0.0, mvns = 0.0, cns = 0.0;
            t0 = now_ns_d();
            run_24_layers_fused(&m, B, &qns, &mvns, &cns);
            fus_ms[bi][r]   = (now_ns_d() - t0) * 1e-6;
            fus_q_ms[bi][r] = qns * 1e-6;
            fus_c_ms[bi][r] = cns * 1e-6;
            ratio_r[bi][r]  = fus_ms[bi][r] / seq1_ms[r];
        }

        /* Direct 4x sequential B=1 passes for explicit B=4 tree comparison */
        t0 = now_ns_d();
        for (int k = 0; k < 4; ++k) run_24_layers_seq_one(&m, k, NULL, NULL, NULL);
        seq4_ms[r] = (now_ns_d() - t0) * 1e-6;
    }

    asi_pool_end(m.pool);

    int mid = n_runs / 2;
    qsort(seq1_ms, (size_t)n_runs, sizeof(double), cmp_double);
    qsort(seq4_ms, (size_t)n_runs, sizeof(double), cmp_double);
    double t1_prod = seq1_ms[mid], t1_min = seq1_ms[0], t1_max = seq1_ms[n_runs - 1];
    double t4_seq  = seq4_ms[mid], t4_seq_min = seq4_ms[0], t4_seq_max = seq4_ms[n_runs - 1];

    printf("Prod B=1 (2-row dot2): med=%.2f ms [%.2f..%.2f] | Eff BW=%.2f GB/s\n",
           t1_prod, t1_min, t1_max, total_mb / t1_prod);
    printf("Direct 4x Seq B=1    : med=%.2f ms [%.2f..%.2f] (%.2fx of single B=1)\n\n",
           t4_seq, t4_seq_min, t4_seq_max, t4_seq / t1_prod);

    double fus_meds[5] = {0}, fus_mins[5] = {0}, r_meds[5] = {0};
    for (int bi = 0; bi < 5; ++bi)
    {
        int B = Bs[bi];
        qsort(fus_ms[bi],   (size_t)n_runs, sizeof(double), cmp_double);
        qsort(fus_q_ms[bi], (size_t)n_runs, sizeof(double), cmp_double);
        qsort(fus_c_ms[bi], (size_t)n_runs, sizeof(double), cmp_double);
        qsort(ratio_r[bi],  (size_t)n_runs, sizeof(double), cmp_double);

        double f_med = fus_ms[bi][mid], f_min = fus_ms[bi][0], f_max = fus_ms[bi][n_runs - 1];
        double rm = ratio_r[bi][mid], rmin = ratio_r[bi][0], rmax = ratio_r[bi][n_runs - 1];
        double q_med = fus_q_ms[bi][mid], c_med = fus_c_ms[bi][mid];
        double eff_sp = (double)B / rm;
        double ms_cand = f_med / (double)B;
        double eff_gbps = total_mb / f_med;

        fus_meds[bi] = f_med; fus_mins[bi] = f_min; r_meds[bi] = rm;

        printf("B=%-2d | %6.2f [%6.2f..%6.2f] | %5.3fx [%5.3f..%5.3f] | %7.2fx  | %9.2f | %9.2f | %8.2f | %8.2f\n",
               B, f_med, f_min, f_max, rm, rmin, rmax, eff_sp, ms_cand, eff_gbps, q_med, c_med);
        fflush(stdout);
    }

    /* Break-even acceptance analysis vs paired Prod B=1 */
    double t1_fus = fus_meds[0];
    printf("\n--- Broadwell B_sweet & Break-Even Acceptance vs Prod B=1 (paired median T_B/T1) ---\n");
    printf("%-4s | %-11s | %-11s | %-10s | %-11s | %-11s | %-11s\n",
           "B", "Paired T/T1", "Med T_B/T1f", "Eff vs Bx1", "a_1step(%)", "a_2step(%)", "a_3step(%)");
    printf("---------------------------------------------------------------------------------------\n");
    for (int bi = 1; bi < 5; ++bi)
    {
        int B = Bs[bi];
        double r_prod = r_meds[bi];
        double r_fus  = fus_meds[bi] / t1_fus;
        double eff_sp = (double)B / r_prod;
        double a1 = (r_prod <= 2.0) ? solve_chain_alpha(r_prod, 1) * 100.0 : -1.0;
        double a2 = (r_prod <= 3.0) ? solve_chain_alpha(r_prod, 2) * 100.0 : -1.0;
        double a3 = (r_prod <= 4.0) ? solve_chain_alpha(r_prod, 3) * 100.0 : -1.0;
        printf("B=%-2d | %10.3fx | %10.3fx | %9.2fx | ", B, r_prod, r_fus, eff_sp);
        if (a1 >= 0) printf("%10.1f%% | ", a1); else printf("    >100%%   | ");
        if (a2 >= 0) printf("%10.1f%% | ", a2); else printf("    >100%%   | ");
        if (a3 >= 0) printf("%10.1f%%\n", a3); else printf("    >100%%\n");
    }

    /* Simulated Anchor / Speculative Combination Tree (2x2 = 4 two-step combos & 4 parallel branches) */
    double t4_med = fus_meds[3];
    double r4_prod = r_meds[3];
    printf("\n--- Simulated Anchor / Speculative Combination Tree (B=4: 2x2 combos & 4 branches) ---\n");
    printf("  Prod B=1 baseline (dot2)   : %.2f ms/pass (min %.2f ms, %.2f GB/s)\n", t1_prod, t1_min, total_mb / t1_prod);
    printf("  4x Sequential B=1 passes   : %.2f ms (%.2f ms/cand)\n", t4_seq, t4_seq / 4.0);
    printf("  Fused 1-pass B=4 (2x2/4br) : %.2f ms (min %.2f ms) | %.2f ms/cand | %.2fx vs 4x seq\n",
           t4_med, fus_mins[3], t4_med / 4.0, t4_seq / t4_med);
    printf("  Paired overhead T4/T1      : %.3fx (min-ratio %.3fx) -> needs E[tok] >= %.3f to beat B=1\n",
           r4_prod, fus_mins[3] / t1_min, r4_prod);
    printf("  2x2 2-step tree (max 3 tok): break-even E[tok]=1+a1+a1*a2 >= %.3f (sym a >= %.1f%%)\n",
           r4_prod, (r4_prod <= 3.0) ? solve_chain_alpha(r4_prod, 2) * 100.0 : 100.0);
    printf("  4-branch Anchor/beam-4     : saves %.1f%% wall time vs 4 sequential evaluations (%.2f -> %.2f ms)\n",
           (1.0 - t4_med / t4_seq) * 100.0, t4_seq, t4_med);

    c1_model_free(&m);
}

int main(int argc, char **argv)
{
    const char *path_q6 = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi";
    const char *path_q4 = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi";
    int n_threads = 2;
    int warmup = 3;
    int n_runs = 9;
    if (argc >= 2 && atoi(argv[1]) > 0) n_threads = atoi(argv[1]);
    if (argc >= 3 && atoi(argv[2]) > 0) n_runs = atoi(argv[2]);
    if (n_runs < 7) n_runs = 7;
    if (n_runs > 31) n_runs = 31;

    char cpu_buf[128] = {0};
    asi_cpu_feature_string(cpu_buf, sizeof(cpu_buf));
    printf("Exp C1: Multi-Combination Parallel Evaluation over 1 Weight Pass\n");
    printf("CPU: %s | threads=%d | warmup=%d | runs=%d\n", cpu_buf, n_threads, warmup, n_runs);

    bench_model(path_q6, "Q6_K", n_threads, warmup, n_runs);
    bench_model(path_q4, "Q4_REPACK", n_threads, warmup, n_runs);

    return 0;
}
