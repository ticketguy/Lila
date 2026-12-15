#ifndef LILA_Q6_HEAD_PROBE_INTERNAL_H
#define LILA_Q6_HEAD_PROBE_INTERNAL_H

#include "q4k.h"
#include <stdio.h>

/* Reuse the first experiment without changing its files or arithmetic. */
#define lila_sv_prepare_q6 lila_sv_prepare_q6_streaming
#define lila_sv_q6_range lila_sv_q6_range_streaming
#include "../../spec_verify/src/q6_head_verify_internal.h"
#undef lila_sv_prepare_q6
#undef lila_sv_q6_range

static inline LilaSvState *lila_sv_prepare_q6(const uint8_t *weights,
                                             const LilaQ8KBlock *qx,
                                             int n_tokens, int rows, int bpr,
                                             const int32_t *draft_ids) {
#if defined(__AVX2__)
    if (n_tokens < 2 || n_tokens > 4 || rows < 1 || bpr < 1 || !draft_ids) return NULL;
    const int count = n_tokens - 1;
    const size_t row_bytes = (size_t)bpr * Q6_K_BLOCK_SIZE;
    int32_t unique_ids[3];
    int map[3], n_unique = 0;
    float cross[3][3], candidates[3];
    for (int j = 0; j < count; ++j) {
        if (draft_ids[j] < 0 || draft_ids[j] >= rows) return NULL;
        int index = 0;
        for (; index < n_unique && unique_ids[index] != draft_ids[j]; ++index) {}
        if (index == n_unique) unique_ids[n_unique++] = draft_ids[j];
        map[j] = index;
    }
    /* Each distinct draft row is unpacked once for all predicting vectors.
     * Reuse its diagonal score for the certificate instead of rescoring it. */
    for (int rival = 0; rival < n_unique; ++rival) {
        float *outputs[4] = {&cross[rival][0], &cross[rival][1], &cross[rival][2], NULL};
        const uint8_t *row = weights + (size_t)unique_ids[rival] * row_bytes;
        switch (count) {
            case 3: lila_q6k_1xK_reg_avx2(row, qx, n_tokens, 0, 3, bpr, outputs, 0); break;
            case 2: lila_q6k_1xK_reg_avx2(row, qx, n_tokens, 0, 2, bpr, outputs, 0); break;
            default: lila_q6k_1xK_reg_avx2(row, qx, n_tokens, 0, 1, bpr, outputs, 0); break;
        }
    }
    for (int j = 0; j < count; ++j) candidates[j] = cross[map[j]][j];
    LilaSvState *state = lila_sv_create((uint32_t)n_tokens, draft_ids, candidates);
    if (!state) return NULL;
    for (int rival = 0; rival < n_unique && lila_sv_active_inline(state) > 1u; ++rival)
        for (int j = 0; j < count; ++j)
            lila_sv_observe_inline(state, (uint32_t)j, unique_ids[rival], cross[rival][j]);
    const char *statistics = getenv("LILA_ASI_VERIFY_STATS");
    if (statistics && statistics[0] && strcmp(statistics, "0") != 0)
        fprintf(stderr, "[ASI SV probes] positions=%d unique_rows=%d pre_scores=%d extra_scores=%d live_before_stream=%u\n",
                n_tokens, n_unique, n_unique * count, n_unique * count - count,
                lila_sv_active_inline(state));
    return state;
#else
    return lila_sv_prepare_q6_streaming(weights, qx, n_tokens, rows, bpr, draft_ids);
#endif
}

#if defined(__AVX2__)
static inline uint64_t lila_sv_q6_check_earlier_range(float *out0, float *out_rest,
                                                     const uint8_t *weights, const LilaQ8KBlock *qx,
                                                     int n_tokens, int start, int end,
                                                     int rows, int bpr, LilaSvState *state) {
    const size_t row_bytes = (size_t)bpr * Q6_K_BLOCK_SIZE;
    float *outputs[4] = {
        out0,
        n_tokens > 1 ? out_rest : NULL,
        n_tokens > 2 ? out_rest + (size_t)rows : NULL,
        n_tokens > 3 ? out_rest + (size_t)2 * rows : NULL
    };
    uint64_t evaluated = 0;
    int row = start;
    for (; row + 1 < end; row += 2) {
        const uint8_t *w0 = weights + (size_t)row * row_bytes;
        const uint8_t *w1 = w0 + row_bytes;
        if (row + 3 < end) {
            LILA_PREFETCH(w0 + 2 * row_bytes);
            LILA_PREFETCH(w1 + 2 * row_bytes);
        }
        const uint32_t live = lila_sv_active_inline(state);
        switch (live) {
            case 4: lila_q6k_2xK_reg_avx2(w0,w1,qx,n_tokens,0,4,bpr,outputs,row); break;
            case 3: lila_q6k_2xK_reg_avx2(w0,w1,qx,n_tokens,0,3,bpr,outputs,row); break;
            case 2: lila_q6k_2xK_reg_avx2(w0,w1,qx,n_tokens,0,2,bpr,outputs,row); break;
            default: lila_q6k_2xK_reg_avx2(w0,w1,qx,n_tokens,0,1,bpr,outputs,row); break;
        }
        evaluated += 2u * live;
        /* The final live position is already the rejection boundary (or
         * has no following draft). Only earlier positions can shrink it. */
        for (uint32_t j = 0; j < state->n_candidates && j + 1u < live; ++j) {
            lila_sv_observe_inline(state, j, row, outputs[j][row]);
            lila_sv_observe_inline(state, j, row + 1, outputs[j][row + 1]);
        }
    }
    if (row < end) {
        const uint32_t live = lila_sv_active_inline(state);
        const uint8_t *w = weights + (size_t)row * row_bytes;
        switch (live) {
            case 4: lila_q6k_1xK_reg_avx2(w,qx,n_tokens,0,4,bpr,outputs,row); break;
            case 3: lila_q6k_1xK_reg_avx2(w,qx,n_tokens,0,3,bpr,outputs,row); break;
            case 2: lila_q6k_1xK_reg_avx2(w,qx,n_tokens,0,2,bpr,outputs,row); break;
            default: lila_q6k_1xK_reg_avx2(w,qx,n_tokens,0,1,bpr,outputs,row); break;
        }
        evaluated += live;
        for (uint32_t j = 0; j < state->n_candidates && j + 1u < live; ++j)
            lila_sv_observe_inline(state, j, row, outputs[j][row]);
    }
    return evaluated;
}

static inline uint64_t lila_sv_q6_fixed_one_range(float *out0,
                                                 const uint8_t *weights, const LilaQ8KBlock *qx,
                                                 int n_tokens, int start, int end, int bpr) {
    const size_t row_bytes = (size_t)bpr * Q6_K_BLOCK_SIZE;
    float *outputs[4] = {out0, NULL, NULL, NULL};
    int row = start;
    for (; row + 1 < end; row += 2) {
        const uint8_t *w0 = weights + (size_t)row * row_bytes;
        const uint8_t *w1 = w0 + row_bytes;
        if (row + 3 < end) {
            LILA_PREFETCH(w0 + 2 * row_bytes);
            LILA_PREFETCH(w1 + 2 * row_bytes);
        }
        lila_q6k_2xK_reg_avx2(w0, w1, qx, n_tokens, 0, 1, bpr, outputs, row);
    }
    if (row < end)
        lila_q6k_1xK_reg_avx2(weights + (size_t)row * row_bytes,
                             qx, n_tokens, 0, 1, bpr, outputs, row);
    return (uint64_t)(end - start);
}
#endif

static inline uint64_t lila_sv_q6_range(float *out0, float *out_rest,
                                       const uint8_t *weights, const LilaQ8KBlock *qx,
                                       int n_tokens, int start, int end,
                                       int rows, int bpr, LilaSvState *state) {
#if defined(__AVX2__)
    if (state) {
        /* A single worker may receive the whole vocabulary as one range.
         * Revisit the terminal state at bounded row intervals so it too can
         * leave the polling kernel after a contradiction found in the scan.
         * The frontier cannot increase, so the fixed-width tail is exact. */
        uint64_t evaluated = 0;
        for (int row = start; row < end;) {
            if (lila_sv_active_inline(state) == 1u)
                return evaluated + lila_sv_q6_fixed_one_range(out0, weights, qx,
                                                              n_tokens, row, end, bpr);
            const int stop = end - row > 128 ? row + 128 : end;
            evaluated += lila_sv_q6_check_earlier_range(out0, out_rest, weights, qx, n_tokens,
                                                       row, stop, rows, bpr, state);
            row = stop;
        }
        return evaluated;
    }
#endif
    return lila_sv_q6_range_streaming(out0, out_rest, weights, qx, n_tokens,
                                      start, end, rows, bpr, state);
}

#endif