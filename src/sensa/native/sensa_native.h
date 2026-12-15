#ifndef SENSA_NATIVE_H
#define SENSA_NATIVE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Find 4-connected components in a binary mask (0 = background, non-zero = active).
 * Outputs up to max_boxes integer boxes [x1, y1, x2, y2] scaled by (scale_x, scale_y).
 * Returns number of boxes written (>= 0), or -1 on invalid arguments / allocation failure.
 */
int sensa_connected_boxes(
    const uint8_t *mask,
    int height,
    int width,
    int min_pixels,
    double scale_x,
    double scale_y,
    int32_t *out_boxes,
    int max_boxes
);

/**
 * 3-frame (or 2-frame if rgb_c == NULL) camera-compensated motion grid differencing +
 * connected-component box extraction on resized grid RGB frames [grid_h, grid_w, 3].
 * Shifts (dx_ab, dy_ab) and (dx_cb, dy_cb) are in grid cells (dst = src + shift).
 * Matches VisionEngine.detect_motion_regions coordinate and intersection conventions.
 * Returns number of boxes written (>= 0), or -1 on error.
 */
int sensa_motion_boxes_3frame(
    const uint8_t *rgb_a,
    const uint8_t *rgb_b,
    const uint8_t *rgb_c,
    int grid_h,
    int grid_w,
    int dx_ab,
    int dy_ab,
    int dx_cb,
    int dy_cb,
    int diff_threshold,
    int min_cells,
    double scale_x,
    double scale_y,
    int32_t *out_boxes,
    int max_boxes
);

/**
 * Extract an L2-normalized 67-float appearance descriptor from an RGB crop [x1, y1, x2, y2]:
 * 4x4x4 RGB quantized color histogram (64 dims) + [top_luma, bot_luma, aspect] (3 dims).
 * Returns 0 on success, -1 if crop is empty or invalid.
 */
int sensa_extract_appearance(
    const uint8_t *rgb,
    int height,
    int width,
    int x1,
    int y1,
    int x2,
    int y2,
    int orig_bbox_w,
    int orig_bbox_h,
    float *out_feat,
    int out_dim
);

/**
 * Exact O(N^3) Hungarian / Jonker-Volgenant minimum-cost bipartite matching.
 * cost_matrix has shape [n_rows, n_cols] in row-major order.
 * out_rows[k], out_cols[k] receive matched index pairs.
 * Returns number of matched pairs (min(n_rows, n_cols)), or -1 on error.
 */
int sensa_linear_sum_assignment(
    const double *cost_matrix,
    int n_rows,
    int n_cols,
    int32_t *out_rows,
    int32_t *out_cols
);

/**
 * Decode raw YOLOX output tensor [8400, 85] (strides 8/16/32 at input_h x input_w),
 * filter by confidence, scale by 1/ratio clamped to [orig_w, orig_h], and apply classwise NMS.
 * Returns number of kept detections (<= max_det), or -1 on error.
 */
int sensa_yolox_decode_nms(
    const float *preds,
    int num_preds,
    int num_cols,
    int input_h,
    int input_w,
    float ratio,
    int orig_w,
    int orig_h,
    float conf_threshold,
    float nms_iou,
    int32_t *out_boxes,
    float *out_scores,
    int32_t *out_class_ids,
    int max_det
);

/**
 * Pure C11 STFT (N=512, hop=256, sqrt-Hann COLA) MMSE-Wiener denoiser with 2-pass
 * adaptive noise floor and SNR-adaptive wet/dry gating directly at sample_rate.
 * Returns 0 on success, -1 on invalid args / allocation failure.
 */
int sensa_spectral_denoise_c11(
    const int16_t *in_pcm,
    int16_t *out_pcm,
    int num_samples,
    int sample_rate,
    double *out_est_snr_db
);

/**
 * Tight C11 loop calling librnnoise.so (48 kHz mono int16_t) via dlopen/dlsym
 * with configurable wet_mix [0..1] blending and mean VAD confidence output.
 * Returns 0 on success, -1 if librnnoise fails to load or invalid args.
 */
int sensa_rnnoise_enhance_c11(
    const char *librnnoise_path,
    const int16_t *in_pcm,
    int16_t *out_pcm,
    int num_samples,
    float wet_mix,
    float *out_mean_vad
);

/**
 * Temporal median background subtraction on packed [num_frames, grid_h, grid_w, 3]
 * uint8 RGB grids for target_idx, followed by 4-connected component box extraction.
 * Eliminates uniform-interior aperture blindness on stationary cameras.
 * Returns number of boxes written (>= 0), or -1 on error.
 */
int sensa_bg_subtract_boxes(
    const uint8_t *frames_rgb,
    int num_frames,
    int grid_h,
    int grid_w,
    int target_idx,
    int diff_threshold,
    int min_cells,
    double scale_x,
    double scale_y,
    int32_t *out_boxes,
    int max_boxes
);

#ifdef __cplusplus
}
#endif

#endif /* SENSA_NATIVE_H */
