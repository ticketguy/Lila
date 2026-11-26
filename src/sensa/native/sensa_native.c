#include "sensa_native.h"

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
