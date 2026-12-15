#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/*
 * Exp V-New1: Pure-Math 2D Walsh-Hadamard "Visual Sieve"
 *
 * Uses zero neural weights and zero multiplications inside the 16x16 2D-WHT
 * transform (additions/subtractions only) to rank 16x16 image blocks by AC
 * detail energy, drop flat background patches, and return a tight ROI box.
 */

static inline void wht16_1d(int32_t *x)
{
    for (int step = 1; step < 16; step <<= 1) {
        int span = step << 1;
        for (int i = 0; i < 16; i += span) {
            for (int j = 0; j < step; ++j) {
                int32_t a = x[i + j];
                int32_t b = x[i + j + step];
                x[i + j] = a + b;
                x[i + j + step] = a - b;
            }
        }
    }
}

static int cmp_desc_idx(const void *a, const void *b)
{
    const float *fa = (const float *)a;
    const float *fb = (const float *)b;
    if (fb[0] > fa[0]) return 1;
    if (fb[0] < fa[0]) return -1;
    return 0;
}

int wht_sieve_analyze(const uint8_t *rgb,
                      int w,
                      int h,
                      float keep_ratio,
                      float *out_energy_map,
                      uint8_t *out_keep_mask,
                      int *out_kept_blocks,
                      int *out_total_blocks,
                      int out_roi_xyxy[4])
{
    if (!rgb || w < 16 || h < 16 || !out_energy_map || !out_keep_mask)
        return -1;
    if (keep_ratio <= 0.0f) keep_ratio = 0.05f;
    if (keep_ratio > 1.0f) keep_ratio = 1.0f;

    const int bw = w / 16;
    const int bh = h / 16;
    const int n_blocks = bw * bh;
    if (n_blocks <= 0) return -1;

    float *pairs = (float *)malloc((size_t)n_blocks * 2u * sizeof(float));
    if (!pairs) return -1;

    int32_t buf[16 * 16];
    int32_t col[16];

    for (int by = 0; by < bh; ++by) {
        for (int bx = 0; bx < bw; ++bx) {
            const int x0 = bx * 16;
            const int y0 = by * 16;

            for (int r = 0; r < 16; ++r) {
                const uint8_t *rowp = rgb + ((size_t)(y0 + r) * (size_t)w + (size_t)x0) * 3u;
                int32_t *brow = buf + r * 16;
                for (int c = 0; c < 16; ++c) {
                    int32_t R = rowp[c * 3 + 0];
                    int32_t G = rowp[c * 3 + 1];
                    int32_t B = rowp[c * 3 + 2];
                    brow[c] = (77 * R + 150 * G + 29 * B) >> 8;
                }
                wht16_1d(brow);
            }

            int64_t ac_sum = 0;
            for (int c = 0; c < 16; ++c) {
                for (int r = 0; r < 16; ++r)
                    col[r] = buf[r * 16 + c];
                wht16_1d(col);
                for (int r = 0; r < 16; ++r) {
                    if (r == 0 && c == 0) continue;
                    int32_t v = col[r];
                    ac_sum += (v < 0) ? -(int64_t)v : (int64_t)v;
                }
            }

            int idx = by * bw + bx;
            float e = (float)ac_sum / 256.0f;
            out_energy_map[idx] = e;
            out_keep_mask[idx] = 0;
            pairs[idx * 2 + 0] = e;
            pairs[idx * 2 + 1] = (float)idx;
        }
    }

    qsort(pairs, (size_t)n_blocks, 2u * sizeof(float), cmp_desc_idx);

    int target_keep = (int)ceilf((float)n_blocks * keep_ratio);
    if (target_keep < 1) target_keep = 1;
    if (target_keep > n_blocks) target_keep = n_blocks;

    int kept = 0;
    int min_bx = bw - 1, min_by = bh - 1, max_bx = 0, max_by = 0;
    for (int k = 0; k < target_keep; ++k) {
        int idx = (int)pairs[k * 2 + 1];
        float e = pairs[k * 2 + 0];
        if (k > 0 && e <= 1e-3f) break;
        out_keep_mask[idx] = 1;
        kept++;
        int bx = idx % bw;
        int by = idx / bw;
        if (bx < min_bx) min_bx = bx;
        if (by < min_by) min_by = by;
        if (bx > max_bx) max_bx = bx;
        if (by > max_by) max_by = by;
    }

    free(pairs);

    if (kept == 0) {
        min_bx = 0; min_by = 0; max_bx = bw - 1; max_by = bh - 1;
    } else {
        if (min_bx > 0) min_bx--;
        if (min_by > 0) min_by--;
        if (max_bx + 1 < bw) max_bx++;
        if (max_by + 1 < bh) max_by++;
    }

    if (out_kept_blocks) *out_kept_blocks = kept;
    if (out_total_blocks) *out_total_blocks = n_blocks;
    if (out_roi_xyxy) {
        out_roi_xyxy[0] = min_bx * 16;
        out_roi_xyxy[1] = min_by * 16;
        out_roi_xyxy[2] = (max_bx + 1) * 16;
        out_roi_xyxy[3] = (max_by + 1) * 16;
    }
    return 0;
}
