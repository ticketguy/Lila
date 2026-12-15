#ifndef LILA_LM_HEAD_FILTER_H
#define LILA_LM_HEAD_FILTER_H

#include <stddef.h>
#include <stdint.h>

#if defined(__GNUC__)
#define LILA_LHF_API __attribute__((visibility("default")))
#else
#define LILA_LHF_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Two-stage coarse-to-fine full-vocabulary LM-head screening (Track 4).
 *
 * Preserves ALL 248,320 vocabulary tokens across every language (no static
 * active_vocab or language range skipping). At model load time (or one-time
 * unpack), builds a compact coarse representation of all [vocab_size x cols]
 * Q6_K output.weight rows. During single-token decode:
 *   Stage 1: Fast AVX2 coarse scoring across all V = 248,320 tokens.
 *   Stage 2: Select top-K candidates (e.g. K = 512, 1024, 2048, 4096) and
 *            evaluate exact Q6_K x Q8_K dot products on those K rows.
 *
 * Supported sketch modes for experimental comparison:
 *   1. LILA_LHF_SKETCH_SUBBLOCK64 (16.4 MB for V=248,320):
 *      64-dim int8 sub-block mean per 16-element Q6_K sub-block + fp16 scale.
 *   2. LILA_LHF_SKETCH_GROUP128 (32.3 MB for V=248,320):
 *      128-dim int8 8-element group mean + fp16 scale.
 *   3. LILA_LHF_SKETCH_1BIT_512 (16.4 MB for V=248,320):
 *      512-dim 2-element pooled 1-bit sign packed into 64 bytes/row + fp16 scale,
 *      evaluated via AVX2 vpshufb 4-bit LUT.
 *   4. LILA_LHF_SKETCH_1BIT_1024 (32.3 MB for V=248,320):
 *      Full 1024-dim 1-bit sign packed into 128 bytes/row + fp16 row scale
 *      (130 bytes/row total), evaluated via AVX2 vpshufb 4-bit LUT + vpsadbw.
 *   5. LILA_LHF_SKETCH_2BIT_1024 (64.0 MB for V=248,320):
 *      Full 1024-dim 2-bit symmetric Lloyd-Max quantizer {-1.5, -0.5, +0.5, +1.5}
 *      packed into 256 bytes/row + fp16 row scale (258 bytes/row total),
 *      evaluated via AVX2 vpshufb 4-bit LUT.
 */

typedef enum {
    LILA_LHF_SKETCH_SUBBLOCK64 = 1,
    LILA_LHF_SKETCH_GROUP128   = 2,
    LILA_LHF_SKETCH_1BIT_512   = 3,
    LILA_LHF_SKETCH_1BIT_1024  = 4,
    LILA_LHF_SKETCH_2BIT_1024  = 5,
} LilaLhfSketchKind;

typedef struct LilaLhfIndex LilaLhfIndex;

typedef struct {
    LilaLhfSketchKind kind;
    uint32_t vocab_size;
    uint32_t hidden_size;
    size_t sketch_bytes_per_row;
    size_t total_sketch_bytes;
    size_t exact_q6k_bytes;
} LilaLhfInfo;

typedef struct {
    uint32_t top_k;
    int32_t exact_top1_id;
    float exact_top1_logit;
    int32_t filtered_top1_id;
    float filtered_top1_logit;
    uint32_t true_top1_coarse_rank; /* 0-indexed rank of exact_top1_id in coarse scores */
    int top1_match;                 /* 1 if filtered_top1_id == exact_top1_id */
    uint32_t top10_recall_count;    /* how many of exact top-10 are in coarse top-K */
    uint32_t top64_recall_count;    /* how many of exact top-64 are in coarse top-K */
    double kl_divergence;           /* KL(P_exact || P_filtered) at T=1.0 */
    double kl_divergence_t07;       /* KL(P_exact || P_filtered) at T=0.7 */
    size_t coarse_bytes_read;
    size_t fine_bytes_read;
    size_t total_bytes_read;
    double bandwidth_reduction_ratio;
} LilaLhfEvalMetrics;

LILA_LHF_API uint32_t lila_lhf_abi_version(void);

/* Build a coarse screening index from raw Q6_K rows [vocab_size, hidden_size].
 * Optional output_norm [hidden_size] weights the L2 fit by typical activation scale. */
LILA_LHF_API LilaLhfIndex *lila_lhf_build_q6k(LilaLhfSketchKind kind,
                                              const uint8_t *q6k_weights,
                                              uint32_t vocab_size,
                                              uint32_t hidden_size,
                                              const float *output_norm);

LILA_LHF_API void lila_lhf_free(LilaLhfIndex *index);

LILA_LHF_API int lila_lhf_get_info(const LilaLhfIndex *index, LilaLhfInfo *out_info);

/* Compute coarse scores for all vocab_size rows given hidden state x_norm [hidden_size]. */
LILA_LHF_API int lila_lhf_score_coarse(const LilaLhfIndex *index,
                                       const float *x_norm,
                                       float *out_coarse_scores);

/* Select top_k token IDs from coarse_scores [vocab_size] using a fast min-heap / radix filter. */
LILA_LHF_API int lila_lhf_select_topk(const float *coarse_scores,
                                      uint32_t vocab_size,
                                      uint32_t top_k,
                                      int32_t *out_candidate_ids);

/* Two-stage coarse-to-fine matvec:
 *   1. Score all vocab_size tokens with coarse sketch.
 *   2. Select top_k candidates.
 *   3. Evaluate exact Q6_K x Q8_K dot product on those top_k rows.
 *   If out_logits is non-NULL, non-selected rows are filled with -1e30f and
 *   selected rows receive exact Q6_K logits. Returns the winning argmax token ID. */
LILA_LHF_API int32_t lila_lhf_forward_q6k(const LilaLhfIndex *index,
                                          const uint8_t *q6k_weights,
                                          const float *x_norm,
                                          uint32_t top_k,
                                          float *coarse_scratch,
                                          int32_t *cand_scratch,
                                          float *out_logits);

/* Evaluate recall, top-1 agreement, coarse rank of true winner, KL divergence,
 * and exact DRAM byte traffic against precomputed exact_logits [vocab_size]. */
LILA_LHF_API int lila_lhf_evaluate_metrics(const LilaLhfIndex *index,
                                           const float *exact_logits,
                                           const float *coarse_scores,
                                           uint32_t top_k,
                                           LilaLhfEvalMetrics *out_metrics);

#ifdef __cplusplus
}
#endif

#endif /* LILA_LM_HEAD_FILTER_H */
