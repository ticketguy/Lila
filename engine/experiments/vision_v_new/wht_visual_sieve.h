#ifndef WHT_VISUAL_SIEVE_H
#define WHT_VISUAL_SIEVE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Pure-C11 2D Walsh-Hadamard "Visual Sieve" (zero weights, zero multiplies).
 * Ranks 16x16 image blocks by AC energy, drops flat background, and outputs
 * a tight bounding box (out_roi_xyxy) covering the highest-detail blocks.
 */
int wht_sieve_analyze(const uint8_t *rgb,
                      int w,
                      int h,
                      float keep_ratio,
                      float *out_energy_map,
                      uint8_t *out_keep_mask,
                      int *out_kept_blocks,
                      int *out_total_blocks,
                      int out_roi_xyxy[4]);

#ifdef __cplusplus
}
#endif

#endif /* WHT_VISUAL_SIEVE_H */
