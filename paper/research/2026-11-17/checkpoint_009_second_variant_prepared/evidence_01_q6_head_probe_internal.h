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
    LilaSvState *state = lila_sv_prepare_q6_streaming(weights, qx, n_tokens, rows, bpr, draft_ids);
#if defined(__AVX2__)
    if (state && state->n_candidates >= 2u) {
        const size_t row_bytes = (size_t)bpr * Q6_K_BLOCK_SIZE;
        uint32_t probe_scores = 0;
        for (uint32_t rival = 0; rival < state->n_candidates; ++rival) {
            if (lila_sv_active_inline(state) == 1u) break;
            float scores[3];
            float *outputs[4] = {&scores[0], &scores[1], &scores[2], NULL};
            const uint8_t *row = weights + (size_t)draft_ids[rival] * row_bytes;
            if (state->n_candidates == 3u)
                lila_q6k_1xK_reg_avx2(row, qx, n_tokens, 0, 3, bpr, outputs, 0);
            else
                lila_q6k_1xK_reg_avx2(row, qx, n_tokens, 0, 2, bpr, outputs, 0);
            probe_scores += state->n_candidates;
            for (uint32_t position = 0; position < state->n_candidates; ++position)
                lila_sv_observe_inline(state, position, draft_ids[rival], scores[position]);
        }
        const char *statistics = getenv("LILA_ASI_VERIFY_STATS");
        if (statistics && statistics[0] && strcmp(statistics, "0") != 0)
            fprintf(stderr, "[ASI SV probes] positions=%d extra_scores=%u live_before_stream=%u\n",
                    n_tokens, probe_scores, lila_sv_active_inline(state));
    }
#endif
    return state;
}

static inline uint64_t lila_sv_q6_range(float *out0, float *out_rest,
                                       const uint8_t *weights, const LilaQ8KBlock *qx,
                                       int n_tokens, int start, int end,
                                       int rows, int bpr, LilaSvState *state) {
#if defined(__AVX2__)
    /* The frontier cannot increase. Once only the anchor remains, this entire
     * row range can use a fixed-width kernel without further atomic polling. */
    if (state && lila_sv_active_inline(state) == 1u) {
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
    return lila_sv_q6_range_streaming(out0, out_rest, weights, qx, n_tokens,
                                      start, end, rows, bpr, state);
}

#endif
