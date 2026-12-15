#include "sensa_native.h"

#include <dlfcn.h>
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int32_t x1;
    int32_t y1;
    int32_t x2;
    int32_t y2;
    int32_t area;
} BoxItem;

static int cmp_box_desc(const void *a, const void *b) {
    const BoxItem *ba = (const BoxItem *)a;
    const BoxItem *bb = (const BoxItem *)b;
    if (bb->area > ba->area) return 1;
    if (bb->area < ba->area) return -1;
    if (ba->y1 != bb->y1) return (ba->y1 < bb->y1) ? -1 : 1;
    if (ba->x1 != bb->x1) return (ba->x1 < bb->x1) ? -1 : 1;
    return 0;
}

int sensa_connected_boxes(
    const uint8_t *mask,
    int height,
    int width,
    int min_pixels,
    double scale_x,
    double scale_y,
    int32_t *out_boxes,
    int max_boxes
) {
    if (!mask || !out_boxes || height <= 0 || width <= 0 || max_boxes <= 0) {
        return -1;
    }
    if (min_pixels < 1) {
        min_pixels = 1;
    }

    size_t total = (size_t)height * (size_t)width;
    uint8_t *visited = (uint8_t *)calloc(total, sizeof(uint8_t));
    int32_t *queue = (int32_t *)malloc(total * sizeof(int32_t));
    size_t cap = 64;
    BoxItem *items = (BoxItem *)malloc(cap * sizeof(BoxItem));
    if (!visited || !queue || !items) {
        free(visited);
        free(queue);
        free(items);
        return -1;
    }

    size_t count_boxes = 0;
    const int dx[4] = {1, -1, 0, 0};
    const int dy[4] = {0, 0, 1, -1};

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            size_t idx = (size_t)y * (size_t)width + (size_t)x;
            if (!mask[idx] || visited[idx]) {
                continue;
            }
            visited[idx] = 1;
            int head = 0;
            int tail = 0;
            queue[tail++] = (int32_t)idx;

            int min_x = x, max_x = x;
            int min_y = y, max_y = y;
            int comp_pixels = 0;

            while (head < tail) {
                int32_t cur = queue[head++];
                int cy = cur / width;
                int cx = cur % width;
                ++comp_pixels;

                if (cx < min_x) min_x = cx;
                if (cx > max_x) max_x = cx;
                if (cy < min_y) min_y = cy;
                if (cy > max_y) max_y = cy;

                for (int d = 0; d < 4; ++d) {
                    int nx = cx + dx[d];
                    int ny = cy + dy[d];
                    if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
                        continue;
                    }
                    size_t nidx = (size_t)ny * (size_t)width + (size_t)nx;
                    if (mask[nidx] && !visited[nidx]) {
                        visited[nidx] = 1;
                        queue[tail++] = (int32_t)nidx;
                    }
                }
            }

            if (comp_pixels >= min_pixels) {
                int32_t x1 = (int32_t)llround(nearbyint((double)min_x * scale_x));
                int32_t y1 = (int32_t)llround(nearbyint((double)min_y * scale_y));
                int32_t x2 = (int32_t)llround(nearbyint((double)(max_x + 1) * scale_x));
                int32_t y2 = (int32_t)llround(nearbyint((double)(max_y + 1) * scale_y));

                if (count_boxes == cap) {
                    cap *= 2;
                    BoxItem *tmp = (BoxItem *)realloc(items, cap * sizeof(BoxItem));
                    if (!tmp) {
                        free(visited);
                        free(queue);
                        free(items);
                        return -1;
                    }
                    items = tmp;
                }
                BoxItem bi;
                bi.x1 = x1;
                bi.y1 = y1;
                bi.x2 = x2;
                bi.y2 = y2;
                int32_t bw = (x2 > x1) ? (x2 - x1) : 0;
                int32_t bh = (y2 > y1) ? (y2 - y1) : 0;
                bi.area = bw * bh;
                items[count_boxes++] = bi;
            }
        }
    }

    qsort(items, count_boxes, sizeof(BoxItem), cmp_box_desc);

    int written = (int)((count_boxes < (size_t)max_boxes) ? count_boxes : (size_t)max_boxes);
    for (int i = 0; i < written; ++i) {
        out_boxes[i * 4 + 0] = items[i].x1;
        out_boxes[i * 4 + 1] = items[i].y1;
        out_boxes[i * 4 + 2] = items[i].x2;
        out_boxes[i * 4 + 3] = items[i].y2;
    }

    free(visited);
    free(queue);
    free(items);
    return written;
}

static void build_grid_diff_mask(
    const uint8_t *rgb_ref,
    const uint8_t *rgb_b,
    int grid_h,
    int grid_w,
    int dx_grid,
    int dy_grid,
    int diff_threshold,
    uint8_t *out_mask
) {
    size_t total = (size_t)grid_h * (size_t)grid_w;
    memset(out_mask, 0, total);

    int src_x0 = (dx_grid < 0) ? -dx_grid : 0;
    int src_x1 = grid_w - ((dx_grid > 0) ? dx_grid : 0);
    int src_y0 = (dy_grid < 0) ? -dy_grid : 0;
    int src_y1 = grid_h - ((dy_grid > 0) ? dy_grid : 0);
    if (src_x1 <= src_x0 || src_y1 <= src_y0) {
        return;
    }

    for (int sy = src_y0; sy < src_y1; ++sy) {
        int dy = sy + dy_grid;
        const uint8_t *row_ref = rgb_ref + ((size_t)sy * (size_t)grid_w) * 3;
        const uint8_t *row_b = rgb_b + ((size_t)dy * (size_t)grid_w) * 3;
        uint8_t *row_out = out_mask + (size_t)dy * (size_t)grid_w;
        for (int sx = src_x0; sx < src_x1; ++sx) {
            int dx = sx + dx_grid;
            const uint8_t *pr = row_ref + (size_t)sx * 3;
            const uint8_t *pb = row_b + (size_t)dx * 3;
            int dr = abs((int)pr[0] - (int)pb[0]);
            int dg = abs((int)pr[1] - (int)pb[1]);
            int db = abs((int)pr[2] - (int)pb[2]);
            int maxd = dr;
            if (dg > maxd) maxd = dg;
            if (db > maxd) maxd = db;
            row_out[dx] = (maxd >= diff_threshold) ? 1 : 0;
        }
    }
}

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
) {
    if (!rgb_a || !rgb_b || !out_boxes || grid_h <= 0 || grid_w <= 0 || max_boxes <= 0) {
        return -1;
    }

    size_t gsize = (size_t)grid_h * (size_t)grid_w;
    uint8_t *mask_ab = (uint8_t *)malloc(gsize);
    if (!mask_ab) {
        return -1;
    }
    build_grid_diff_mask(rgb_a, rgb_b, grid_h, grid_w, dx_ab, dy_ab, diff_threshold, mask_ab);

    if (rgb_c) {
        uint8_t *mask_bc = (uint8_t *)malloc(gsize);
        uint8_t *mask_inter = (uint8_t *)malloc(gsize);
        if (!mask_bc || !mask_inter) {
            free(mask_ab);
            free(mask_bc);
            free(mask_inter);
            return -1;
        }
        build_grid_diff_mask(rgb_c, rgb_b, grid_h, grid_w, dx_cb, dy_cb, diff_threshold, mask_bc);
        for (size_t i = 0; i < gsize; ++i) {
            mask_inter[i] = (mask_ab[i] && mask_bc[i]) ? 1 : 0;
        }
        int n_inter = sensa_connected_boxes(
            mask_inter, grid_h, grid_w, min_cells, scale_x, scale_y, out_boxes, max_boxes
        );
        free(mask_bc);
        free(mask_inter);
        if (n_inter > 0) {
            free(mask_ab);
            return n_inter;
        }
    }

    int n_ab = sensa_connected_boxes(
        mask_ab, grid_h, grid_w, min_cells, scale_x, scale_y, out_boxes, max_boxes
    );
    free(mask_ab);
    return n_ab;
}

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
) {
    if (!rgb || !out_feat || height <= 0 || width <= 0 || out_dim != 67) {
        return -1;
    }

    if (x1 < 0) x1 = 0;
    if (x1 >= width) x1 = width - 1;
    if (y1 < 0) y1 = 0;
    if (y1 >= height) y1 = height - 1;
    if (x2 < x1 + 1) x2 = x1 + 1;
    if (x2 > width) x2 = width;
    if (y2 < y1 + 1) y2 = y1 + 1;
    if (y2 > height) y2 = height;

    int ch = y2 - y1;
    int cw = x2 - x1;
    if (ch <= 0 || cw <= 0) {
        return -1;
    }

    memset(out_feat, 0, (size_t)out_dim * sizeof(float));

    int mid = ch / 2;
    if (mid < 1) mid = 1;

    uint64_t sum_top = 0;
    uint64_t cnt_top = 0;
    uint64_t sum_bot = 0;
    uint64_t cnt_bot = 0;
    int px_count = 0;

    for (int ry = 0; ry < ch; ++ry) {
        const uint8_t *row = rgb + ((size_t)(y1 + ry) * (size_t)width + (size_t)x1) * 3;
        int is_top = (ry < mid);
        for (int rx = 0; rx < cw; ++rx) {
            const uint8_t *px = row + (size_t)rx * 3;
            int r = px[0];
            int g = px[1];
            int b = px[2];
            int bin_idx = ((r >> 6) * 16) + ((g >> 6) * 4) + (b >> 6);
            out_feat[bin_idx] += 1.0f;
            ++px_count;
            if (is_top) {
                sum_top += (uint64_t)(r + g + b);
                cnt_top += 3;
            } else {
                sum_bot += (uint64_t)(r + g + b);
                cnt_bot += 3;
            }
        }
    }

    float hist_denom = (float)px_count + 1e-6f;
    for (int i = 0; i < 64; ++i) {
        out_feat[i] /= hist_denom;
    }

    float top_luma = (cnt_top > 0) ? ((float)sum_top / (float)cnt_top / 255.0f) : 0.0f;
    float bot_luma = (cnt_bot > 0) ? ((float)sum_bot / (float)cnt_bot / 255.0f) : top_luma;
    float denom_h = (float)(orig_bbox_h > 1 ? orig_bbox_h : 1);
    float aspect_raw = (float)orig_bbox_w / denom_h;
    if (aspect_raw > 3.0f) aspect_raw = 3.0f;
    if (aspect_raw < 0.0f) aspect_raw = 0.0f;
    float aspect = aspect_raw / 3.0f;

    out_feat[64] = top_luma;
    out_feat[65] = bot_luma;
    out_feat[66] = aspect;

    double norm_sq = 0.0;
    for (int i = 0; i < 67; ++i) {
        norm_sq += (double)out_feat[i] * (double)out_feat[i];
    }
    double norm = sqrt(norm_sq);
    if (norm <= 1e-8) {
        return -1;
    }
    float inv_norm = (float)(1.0 / norm);
    for (int i = 0; i < 67; ++i) {
        out_feat[i] *= inv_norm;
    }
    return 0;
}

int sensa_linear_sum_assignment(
    const double *cost_matrix,
    int n_rows,
    int n_cols,
    int32_t *out_rows,
    int32_t *out_cols
) {
    if (n_rows < 0 || n_cols < 0 || !out_rows || !out_cols) {
        return -1;
    }
    if (n_rows == 0 || n_cols == 0) {
        return 0;
    }
    if (!cost_matrix) {
        return -1;
    }

    int transposed = 0;
    int n = n_rows;
    int m = n_cols;
    if (n_rows > n_cols) {
        transposed = 1;
        n = n_cols;
        m = n_rows;
    }

    double *u = (double *)calloc((size_t)(n + 1), sizeof(double));
    double *v = (double *)calloc((size_t)(m + 1), sizeof(double));
    int *p = (int *)calloc((size_t)(m + 1), sizeof(int));
    int *way = (int *)calloc((size_t)(m + 1), sizeof(int));
    double *minv = (double *)malloc((size_t)(m + 1) * sizeof(double));
    uint8_t *used = (uint8_t *)malloc((size_t)(m + 1) * sizeof(uint8_t));
    if (!u || !v || !p || !way || !minv || !used) {
        free(u);
        free(v);
        free(p);
        free(way);
        free(minv);
        free(used);
        return -1;
    }

    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        int j0 = 0;
        for (int j = 0; j <= m; ++j) {
            minv[j] = DBL_MAX;
            used[j] = 0;
        }
        do {
            used[j0] = 1;
            int i0 = p[j0];
            double delta = DBL_MAX;
            int j1 = 0;
            for (int j = 1; j <= m; ++j) {
                if (!used[j]) {
                    double cij = transposed
                        ? cost_matrix[(size_t)(j - 1) * (size_t)n_cols + (size_t)(i0 - 1)]
                        : cost_matrix[(size_t)(i0 - 1) * (size_t)n_cols + (size_t)(j - 1)];
                    double cur = cij - u[i0] - v[j];
                    if (cur < minv[j]) {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if (minv[j] < delta) {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for (int j = 0; j <= m; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);

        do {
            int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    int *row_to_col = (int *)malloc((size_t)(n + 1) * sizeof(int));
    if (!row_to_col) {
        free(u);
        free(v);
        free(p);
        free(way);
        free(minv);
        free(used);
        return -1;
    }
    for (int i = 0; i <= n; ++i) row_to_col[i] = -1;
    for (int j = 1; j <= m; ++j) {
        if (p[j] > 0) {
            row_to_col[p[j]] = j;
        }
    }

    int count = 0;
    for (int i = 1; i <= n; ++i) {
        int j = row_to_col[i];
        if (j > 0) {
            if (!transposed) {
                out_rows[count] = i - 1;
                out_cols[count] = j - 1;
            } else {
                out_rows[count] = j - 1;
                out_cols[count] = i - 1;
            }
            ++count;
        }
    }

    free(row_to_col);
    free(u);
    free(v);
    free(p);
    free(way);
    free(minv);
    free(used);
    return count;
}

typedef struct {
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
    int32_t class_id;
} YoloCand;

static int cmp_cand_desc(const void *a, const void *b) {
    const YoloCand *ca = (const YoloCand *)a;
    const YoloCand *cb = (const YoloCand *)b;
    if (cb->score > ca->score) return 1;
    if (cb->score < ca->score) return -1;
    return 0;
}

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
) {
    if (!preds || !out_boxes || !out_scores || !out_class_ids ||
        num_preds <= 0 || num_cols < 6 || ratio <= 0.0f || max_det <= 0) {
        return -1;
    }

    const int strides[3] = {8, 16, 32};
    int expected = 0;
    for (int s = 0; s < 3; ++s) {
        int gh = input_h / strides[s];
        int gw = input_w / strides[s];
        expected += gh * gw;
    }
    if (expected != num_preds) {
        return -1;
    }

    size_t cap = 128;
    size_t n_cands = 0;
    YoloCand *cands = (YoloCand *)malloc(cap * sizeof(YoloCand));
    if (!cands) {
        return -1;
    }

    float inv_ratio = 1.0f / ratio;
    int row_idx = 0;
    for (int s = 0; s < 3; ++s) {
        int stride = strides[s];
        int gh = input_h / stride;
        int gw = input_w / stride;
        float fstride = (float)stride;

        for (int gy = 0; gy < gh; ++gy) {
            for (int gx = 0; gx < gw; ++gx) {
                const float *p = preds + (size_t)row_idx * (size_t)num_cols;
                ++row_idx;

                float obj = p[4];
                int best_cls = 0;
                float best_prob = p[5];
                for (int c = 6; c < num_cols; ++c) {
                    if (p[c] > best_prob) {
                        best_prob = p[c];
                        best_cls = c - 5;
                    }
                }
                float score = obj * best_prob;
                if (score < conf_threshold) {
                    continue;
                }

                float cx = (p[0] + (float)gx) * fstride;
                float cy = (p[1] + (float)gy) * fstride;
                float w_exp = p[2];
                float h_exp = p[3];
                if (w_exp > 20.0f) w_exp = 20.0f;
                if (w_exp < -20.0f) w_exp = -20.0f;
                if (h_exp > 20.0f) h_exp = 20.0f;
                if (h_exp < -20.0f) h_exp = -20.0f;
                float bw = expf(w_exp) * fstride;
                float bh = expf(h_exp) * fstride;

                float x1 = (cx - 0.5f * bw) * inv_ratio;
                float y1 = (cy - 0.5f * bh) * inv_ratio;
                float x2 = (cx + 0.5f * bw) * inv_ratio;
                float y2 = (cy + 0.5f * bh) * inv_ratio;

                if (x1 < 0.0f) x1 = 0.0f;
                if (y1 < 0.0f) y1 = 0.0f;
                if (x2 > (float)orig_w) x2 = (float)orig_w;
                if (y2 > (float)orig_h) y2 = (float)orig_h;

                if (n_cands == cap) {
                    cap *= 2;
                    YoloCand *tmp = (YoloCand *)realloc(cands, cap * sizeof(YoloCand));
                    if (!tmp) {
                        free(cands);
                        return -1;
                    }
                    cands = tmp;
                }
                YoloCand yc;
                yc.x1 = x1;
                yc.y1 = y1;
                yc.x2 = x2;
                yc.y2 = y2;
                yc.score = score;
                yc.class_id = (int32_t)best_cls;
                cands[n_cands++] = yc;
            }
        }
    }

    if (n_cands == 0) {
        free(cands);
        return 0;
    }

    qsort(cands, n_cands, sizeof(YoloCand), cmp_cand_desc);

    uint8_t *suppressed = (uint8_t *)calloc(n_cands, sizeof(uint8_t));
    if (!suppressed) {
        free(cands);
        return -1;
    }

    int kept = 0;
    for (size_t i = 0; i < n_cands && kept < max_det; ++i) {
        if (suppressed[i]) {
            continue;
        }
        const YoloCand *ci = &cands[i];
        float area_i = ((ci->x2 > ci->x1) ? (ci->x2 - ci->x1) : 0.0f)
            * ((ci->y2 > ci->y1) ? (ci->y2 - ci->y1) : 0.0f);

        for (size_t j = i + 1; j < n_cands; ++j) {
            if (suppressed[j]) {
                continue;
            }
            const YoloCand *cj = &cands[j];
            if (cj->class_id != ci->class_id) {
                continue;
            }
            float xx1 = (ci->x1 > cj->x1) ? ci->x1 : cj->x1;
            float yy1 = (ci->y1 > cj->y1) ? ci->y1 : cj->y1;
            float xx2 = (ci->x2 < cj->x2) ? ci->x2 : cj->x2;
            float yy2 = (ci->y2 < cj->y2) ? ci->y2 : cj->y2;
            float iw = (xx2 > xx1) ? (xx2 - xx1) : 0.0f;
            float ih = (yy2 > yy1) ? (yy2 - yy1) : 0.0f;
            float inter = iw * ih;
            float area_j = ((cj->x2 > cj->x1) ? (cj->x2 - cj->x1) : 0.0f)
                * ((cj->y2 > cj->y1) ? (cj->y2 - cj->y1) : 0.0f);
            float iou = inter / (area_i + area_j - inter + 1e-6f);
            if (iou > nms_iou) {
                suppressed[j] = 1;
            }
        }

        int32_t bx1 = (int32_t)llroundf(nearbyintf(ci->x1));
        int32_t by1 = (int32_t)llroundf(nearbyintf(ci->y1));
        int32_t bx2 = (int32_t)llroundf(nearbyintf(ci->x2));
        int32_t by2 = (int32_t)llroundf(nearbyintf(ci->y2));
        if (bx2 <= bx1 || by2 <= by1) {
            continue;
        }

        out_boxes[kept * 4 + 0] = bx1;
        out_boxes[kept * 4 + 1] = by1;
        out_boxes[kept * 4 + 2] = bx2;
        out_boxes[kept * 4 + 3] = by2;
        out_scores[kept] = ci->score;
        out_class_ids[kept] = ci->class_id;
        ++kept;
    }

    free(suppressed);
    free(cands);
    return kept;
}

#ifndef SENSA_PI
#define SENSA_PI 3.14159265358979323846
#endif

static void fft_radix2_512(double *re, double *im, int inverse) {
    const int N = 512;
    /* Bit-reversal permutation */
    int j = 0;
    for (int i = 1; i < N; ++i) {
        int bit = N >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    double sign = inverse ? 1.0 : -1.0;
    for (int len = 2; len <= N; len <<= 1) {
        int half = len >> 1;
        double ang = sign * (2.0 * SENSA_PI / (double)len);
        double wlen_r = cos(ang);
        double wlen_i = sin(ang);
        for (int i = 0; i < N; i += len) {
            double wr = 1.0;
            double wi = 0.0;
            for (int k = 0; k < half; ++k) {
                int u_idx = i + k;
                int v_idx = i + k + half;
                double ur = re[u_idx];
                double ui = im[u_idx];
                double vr = re[v_idx] * wr - im[v_idx] * wi;
                double vi = re[v_idx] * wi + im[v_idx] * wr;
                re[u_idx] = ur + vr;
                im[u_idx] = ui + vi;
                re[v_idx] = ur - vr;
                im[v_idx] = ui - vi;
                double next_wr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = next_wr;
            }
        }
    }
    if (inverse) {
        double inv_n = 1.0 / (double)N;
        for (int i = 0; i < N; ++i) {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

typedef struct {
    int idx;
    double energy;
} FrameEnergy;

static int cmp_frame_energy(const void *a, const void *b) {
    const FrameEnergy *fa = (const FrameEnergy *)a;
    const FrameEnergy *fb = (const FrameEnergy *)b;
    if (fa->energy < fb->energy) return -1;
    if (fa->energy > fb->energy) return 1;
    return 0;
}

int sensa_spectral_denoise_c11(
    const int16_t *in_pcm,
    int16_t *out_pcm,
    int num_samples,
    int sample_rate,
    double *out_est_snr_db
) {
    (void)sample_rate;
    if (!in_pcm || !out_pcm || num_samples <= 0) {
        return -1;
    }
    const int N = 512;
    const int HOP = 256;
    const int NBINS = N / 2 + 1;

    if (num_samples < N) {
        memcpy(out_pcm, in_pcm, (size_t)num_samples * sizeof(int16_t));
        if (out_est_snr_db) *out_est_snr_db = 20.0;
        return 0;
    }

    int n_frames = (num_samples - N) / HOP + 1;
    double win[512];
    for (int k = 0; k < N; ++k) {
        win[k] = sqrt(0.5 * (1.0 - cos(2.0 * SENSA_PI * (double)k / (double)N)));
    }

    FrameEnergy *fe = (FrameEnergy *)malloc((size_t)n_frames * sizeof(FrameEnergy));
    double *psd_accum = (double *)calloc((size_t)NBINS, sizeof(double));
    double *noise_psd = (double *)calloc((size_t)NBINS, sizeof(double));
    double *prev_speech_psd = (double *)calloc((size_t)NBINS, sizeof(double));
    double *gain = (double *)malloc((size_t)NBINS * sizeof(double));
    double *smooth_gain = (double *)malloc((size_t)NBINS * sizeof(double));
    double *ola = (double *)calloc((size_t)num_samples, sizeof(double));
    double *w_norm = (double *)calloc((size_t)num_samples, sizeof(double));
    if (!fe || !psd_accum || !noise_psd || !prev_speech_psd || !gain || !smooth_gain || !ola || !w_norm) {
        free(fe); free(psd_accum); free(noise_psd); free(prev_speech_psd);
        free(gain); free(smooth_gain); free(ola); free(w_norm);
        return -1;
    }

    double re[512];
    double im[512];

    /* Pass 1: estimate frame energies and quiet-percentile noise PSD */
    for (int f = 0; f < n_frames; ++f) {
        int off = f * HOP;
        double e = 0.0;
        for (int k = 0; k < N; ++k) {
            double v = (double)in_pcm[off + k] / 32768.0;
            e += v * v;
        }
        fe[f].idx = f;
        fe[f].energy = e / (double)N;
    }

    FrameEnergy *fe_sorted = (FrameEnergy *)malloc((size_t)n_frames * sizeof(FrameEnergy));
    if (!fe_sorted) {
        free(fe); free(psd_accum); free(noise_psd); free(prev_speech_psd);
        free(gain); free(smooth_gain); free(ola); free(w_norm);
        return -1;
    }
    memcpy(fe_sorted, fe, (size_t)n_frames * sizeof(FrameEnergy));
    qsort(fe_sorted, (size_t)n_frames, sizeof(FrameEnergy), cmp_frame_energy);

    /* Ignore dead-digital zero silence frames if active noise exists */
    int first_nz = 0;
    while (first_nz < n_frames - 1 && fe_sorted[first_nz].energy < 1e-9) {
        ++first_nz;
    }
    int avail_nz = n_frames - first_nz;
    int noise_k = avail_nz / 6;
    if (noise_k < 4) noise_k = (avail_nz < 4) ? avail_nz : 4;

    double noise_e_sum = 0.0;
    double sig_e_sum = 0.0;
    for (int i = 0; i < noise_k; ++i) {
        int off = fe_sorted[first_nz + i].idx * HOP;
        noise_e_sum += fe_sorted[first_nz + i].energy;
        for (int k = 0; k < N; ++k) {
            re[k] = ((double)in_pcm[off + k] / 32768.0) * win[k];
            im[k] = 0.0;
        }
        fft_radix2_512(re, im, 0);
        for (int b = 0; b < NBINS; ++b) {
            noise_psd[b] += re[b] * re[b] + im[b] * im[b];
        }
    }
    for (int f = 0; f < n_frames; ++f) {
        sig_e_sum += fe[f].energy;
    }
    for (int b = 0; b < NBINS; ++b) {
        noise_psd[b] = fmax(noise_psd[b] / (double)noise_k, 1e-8);
    }

    double avg_noise_e = noise_e_sum / (double)noise_k;
    double avg_sig_e = sig_e_sum / (double)n_frames;
    double est_snr_db = 10.0 * log10(fmax((avg_sig_e - avg_noise_e) / (avg_noise_e + 1e-12), 0.1));
    if (out_est_snr_db) {
        *out_est_snr_db = est_snr_db;
    }

    /* Adaptive wet blend & floor based on estimated clip SNR */
    double min_gain = (est_snr_db > 16.0) ? 0.35 : 0.14;
    double wet_mix = (est_snr_db > 20.0) ? 0.30 : (est_snr_db > 12.0 ? 0.72 : 0.88);
    const double alpha = 0.96;

    /* Pass 2: Decision-Directed Wiener/MMSE filtering + COLA reconstruction */
    for (int f = 0; f < n_frames; ++f) {
        int off = f * HOP;
        for (int k = 0; k < N; ++k) {
            re[k] = ((double)in_pcm[off + k] / 32768.0) * win[k];
            im[k] = 0.0;
        }
        fft_radix2_512(re, im, 0);

        for (int b = 0; b < NBINS; ++b) {
            double p = re[b] * re[b] + im[b] * im[b];
            double np = noise_psd[b];
            /* Slowly adapt noise floor only when bin power is close to current floor */
            if (p < np * 1.35) {
                np = 0.94 * np + 0.06 * p;
                noise_psd[b] = fmax(np, 1e-8);
            }
            double post_snr = p / (np + 1e-10);
            double inst_prior = fmax(post_snr - 1.0, 0.0);
            double prior_snr = alpha * (prev_speech_psd[b] / (np + 1e-10)) + (1.0 - alpha) * inst_prior;
            double g = prior_snr / (1.0 + prior_snr);
            if (g < min_gain) g = min_gain;
            gain[b] = g;
        }

        /* Light 3-bin frequency smoothing eliminates musical-noise isolated peaks */
        for (int b = 0; b < NBINS; ++b) {
            double gl = (b > 0) ? gain[b - 1] : gain[b];
            double gr = (b + 1 < NBINS) ? gain[b + 1] : gain[b];
            double sg = 0.15 * gl + 0.70 * gain[b] + 0.15 * gr;
            smooth_gain[b] = (1.0 - wet_mix) + wet_mix * sg;

            double p_cur = re[b] * re[b] + im[b] * im[b];
            prev_speech_psd[b] = smooth_gain[b] * smooth_gain[b] * p_cur;

            re[b] *= smooth_gain[b];
            im[b] *= smooth_gain[b];
            if (b > 0 && b < N / 2) {
                re[N - b] = re[b];
                im[N - b] = -im[b];
            }
        }

        fft_radix2_512(re, im, 1);
        for (int k = 0; k < N; ++k) {
            ola[off + k] += re[k] * win[k];
            w_norm[off + k] += win[k] * win[k];
        }
    }

    for (int i = 0; i < num_samples; ++i) {
        double v;
        if (w_norm[i] > 1e-6) {
            v = (ola[i] / w_norm[i]) * 32768.0;
        } else {
            v = (double)in_pcm[i];
        }
        if (v > 32767.0) v = 32767.0;
        if (v < -32768.0) v = -32768.0;
        out_pcm[i] = (int16_t)llround(v);
    }

    free(fe_sorted);
    free(fe);
    free(psd_accum);
    free(noise_psd);
    free(prev_speech_psd);
    free(gain);
    free(smooth_gain);
    free(ola);
    free(w_norm);
    return 0;
}

typedef void *(*fn_rnnoise_create)(void *);
typedef void (*fn_rnnoise_destroy)(void *);
typedef int (*fn_rnnoise_frame_size)(void);
typedef float (*fn_rnnoise_process)(void *, float *, const float *);

int sensa_rnnoise_enhance_c11(
    const char *librnnoise_path,
    const int16_t *in_pcm,
    int16_t *out_pcm,
    int num_samples,
    float wet_mix,
    float *out_mean_vad
) {
    if (!librnnoise_path || !in_pcm || !out_pcm || num_samples <= 0) {
        return -1;
    }
    if (wet_mix < 0.0f) wet_mix = 0.0f;
    if (wet_mix > 1.0f) wet_mix = 1.0f;

    void *handle = dlopen(librnnoise_path, RTLD_LAZY | RTLD_LOCAL);
    if (!handle) {
        return -1;
    }

    fn_rnnoise_create f_create = NULL;
    fn_rnnoise_destroy f_destroy = NULL;
    fn_rnnoise_frame_size f_fsize = NULL;
    fn_rnnoise_process f_proc = NULL;

    void *s1 = dlsym(handle, "rnnoise_create");
    void *s2 = dlsym(handle, "rnnoise_destroy");
    void *s3 = dlsym(handle, "rnnoise_get_frame_size");
    void *s4 = dlsym(handle, "rnnoise_process_frame");
    if (!s1 || !s2 || !s3 || !s4) {
        dlclose(handle);
        return -1;
    }
    memcpy(&f_create, &s1, sizeof(f_create));
    memcpy(&f_destroy, &s2, sizeof(f_destroy));
    memcpy(&f_fsize, &s3, sizeof(f_fsize));
    memcpy(&f_proc, &s4, sizeof(f_proc));

    int frame_size = f_fsize();
    if (frame_size <= 0 || frame_size > 2048) {
        dlclose(handle);
        return -1;
    }

    void *st = f_create(NULL);
    if (!st) {
        dlclose(handle);
        return -1;
    }

    float buf[2048];
    double vad_sum = 0.0;
    int vad_cnt = 0;
    float dry_mix = 1.0f - wet_mix;

    for (int off = 0; off < num_samples; off += frame_size) {
        int chunk = num_samples - off;
        if (chunk > frame_size) chunk = frame_size;

        for (int k = 0; k < chunk; ++k) {
            buf[k] = (float)in_pcm[off + k];
        }
        for (int k = chunk; k < frame_size; ++k) {
            buf[k] = 0.0f;
        }
        float vad = f_proc(st, buf, buf);
        vad_sum += (double)vad;
        ++vad_cnt;

        for (int k = 0; k < chunk; ++k) {
            float blended = dry_mix * (float)in_pcm[off + k] + wet_mix * buf[k];
            if (blended > 32767.0f) blended = 32767.0f;
            if (blended < -32768.0f) blended = -32768.0f;
            out_pcm[off + k] = (int16_t)llroundf(blended);
        }
    }

    if (out_mean_vad) {
        *out_mean_vad = (vad_cnt > 0) ? (float)(vad_sum / (double)vad_cnt) : 0.0f;
    }
    f_destroy(st);
    dlclose(handle);
    return 0;
}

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
) {
    if (!frames_rgb || !out_boxes || num_frames < 2 || grid_h <= 0 || grid_w <= 0 ||
        target_idx < 0 || target_idx >= num_frames || max_boxes <= 0) {
        return -1;
    }

    const int MAX_SAMPLES = 15;
    int sample_indices[15];
    int m = 0;
    if (num_frames <= MAX_SAMPLES) {
        for (int i = 0; i < num_frames; ++i) sample_indices[m++] = i;
    } else {
        for (int i = 0; i < MAX_SAMPLES; ++i) {
            sample_indices[m++] = (i * (num_frames - 1)) / (MAX_SAMPLES - 1);
        }
    }

    size_t plane_bytes = (size_t)grid_h * (size_t)grid_w * 3;
    size_t gsize = (size_t)grid_h * (size_t)grid_w;
    uint8_t *mask = (uint8_t *)malloc(gsize);
    if (!mask) {
        return -1;
    }

    const uint8_t *target = frames_rgb + (size_t)target_idx * plane_bytes;
    int mid_m = m / 2;
    uint8_t ch_vals[15];

    for (size_t p = 0; p < gsize; ++p) {
        size_t base = p * 3;
        int max_diff = 0;
        for (int c = 0; c < 3; ++c) {
            for (int k = 0; k < m; ++k) {
                uint8_t v = frames_rgb[(size_t)sample_indices[k] * plane_bytes + base + (size_t)c];
                /* Insertion sort */
                int pos = k;
                while (pos > 0 && ch_vals[pos - 1] > v) {
                    ch_vals[pos] = ch_vals[pos - 1];
                    --pos;
                }
                ch_vals[pos] = v;
            }
            int med = (int)ch_vals[mid_m];
            int tv = (int)target[base + (size_t)c];
            int d = abs(tv - med);
            if (d > max_diff) max_diff = d;
        }
        mask[p] = (max_diff >= diff_threshold) ? 1 : 0;
    }

    int n = sensa_connected_boxes(
        mask, grid_h, grid_w, min_cells, scale_x, scale_y, out_boxes, max_boxes
    );
    free(mask);
    return n;
}
