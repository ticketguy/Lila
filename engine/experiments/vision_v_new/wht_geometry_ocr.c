#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Pure-C11 Deterministic Geometry, Color, Nested-Object & Template OCR Module
 * Zero external dependencies — compiled straight to libwht_geometry_ocr.so.
 */

typedef struct {
    int32_t x1;
    int32_t y1;
    int32_t x2;
    int32_t y2;
    int32_t area;
    float   fill_ratio;
    float   aspect;
    uint8_t r;
    uint8_t g;
    uint8_t b;
    int32_t shape_id;   /* 1=circle, 2=square, 3=vbar, 4=hbar, 5=rect, 6=region */
    int32_t is_nested;  /* 0=outer component, 1=contrasting inner component */
} GeomObject;

static int classify_shape(int bw, int bh, float fill)
{
    if (bw <= 0 || bh <= 0) return 6;
    float asp = (float)bw / (float)bh;
    if (asp <= 0.45f && fill >= 0.72f) return 3; /* vertical bar */
    if (asp >= 2.20f && fill >= 0.72f) return 4; /* horizontal bar */
    if (asp >= 0.72f && asp <= 1.38f) {
        if (fill >= 0.68f && fill <= 0.87f) return 1; /* circle/ellipse */
        if (fill > 0.87f) return 2;                   /* square */
    }
    if (fill >= 0.85f) return 5; /* rectangle */
    return 6;                    /* irregular region */
}

static int cmp_geom_pos(const void *a, const void *b)
{
    const GeomObject *ga = (const GeomObject *)a;
    const GeomObject *gb = (const GeomObject *)b;
    if (ga->is_nested != gb->is_nested) return ga->is_nested - gb->is_nested;
    if (ga->x1 != gb->x1) return ga->x1 - gb->x1;
    return ga->y1 - gb->y1;
}

int geom_analyze_rgb(const uint8_t *rgb,
                     int w,
                     int h,
                     GeomObject *out_objs,
                     int max_objs,
                     int *out_count)
{
    if (!rgb || w < 16 || h < 16 || !out_objs || max_objs <= 0 || !out_count)
        return -1;
    *out_count = 0;

    /* Estimate background RGB from image border (median-like average of 4px border) */
    int64_t br = 0, bg = 0, bb = 0, bcnt = 0;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (x < 4 || x >= w - 4 || y < 4 || y >= h - 4) {
                const uint8_t *p = rgb + ((size_t)y * (size_t)w + (size_t)x) * 3u;
                br += p[0]; bg += p[1]; bb += p[2];
                bcnt++;
            }
        }
    }
    int bg_r = (int)(br / (bcnt > 0 ? bcnt : 1));
    int bg_g = (int)(bg / (bcnt > 0 ? bcnt : 1));
    int bg_b = (int)(bb / (bcnt > 0 ? bcnt : 1));

    const size_t n_px = (size_t)w * (size_t)h;
    uint8_t *vis = (uint8_t *)calloc(n_px, 1);
    int32_t *queue = (int32_t *)malloc(n_px * sizeof(int32_t));
    if (!vis || !queue) {
        free(vis);
        free(queue);
        return -1;
    }

    int count = 0;
    const int dx[4] = {1, -1, 0, 0};
    const int dy[4] = {0, 0, 1, -1};

    for (int sy = 0; sy < h && count < max_objs; ++sy) {
        for (int sx = 0; sx < w && count < max_objs; ++sx) {
            size_t sidx = (size_t)sy * (size_t)w + (size_t)sx;
            if (vis[sidx]) continue;
            const uint8_t *sp = rgb + sidx * 3u;
            int dist = abs((int)sp[0] - bg_r) + abs((int)sp[1] - bg_g) + abs((int)sp[2] - bg_b);
            if (dist < 45) continue;

            int head = 0, tail = 0;
            queue[tail++] = (int32_t)sidx;
            vis[sidx] = 1;

            int min_x = sx, max_x = sx, min_y = sy, max_y = sy;
            int64_t sr = 0, sg = 0, sb = 0;
            int area = 0;

            while (head < tail) {
                int32_t cur = queue[head++];
                int cx = cur % w;
                int cy = cur / w;
                const uint8_t *cp = rgb + (size_t)cur * 3u;
                sr += cp[0]; sg += cp[1]; sb += cp[2];
                area++;
                if (cx < min_x) min_x = cx;
                if (cx > max_x) max_x = cx;
                if (cy < min_y) min_y = cy;
                if (cy > max_y) max_y = cy;

                for (int d = 0; d < 4; ++d) {
                    int nx = cx + dx[d];
                    int ny = cy + dy[d];
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                    size_t nidx = (size_t)ny * (size_t)w + (size_t)nx;
                    if (vis[nidx]) continue;
                    const uint8_t *np = rgb + nidx * 3u;
                    int ndist = abs((int)np[0] - bg_r) + abs((int)np[1] - bg_g) + abs((int)np[2] - bg_b);
                    if (ndist >= 45) {
                        vis[nidx] = 1;
                        queue[tail++] = (int32_t)nidx;
                    }
                }
            }

            int bw = max_x - min_x + 1;
            int bh = max_y - min_y + 1;
            if (area >= 120 && bw >= 8 && bh >= 8 && area < (int)(n_px * 0.70)) {
                GeomObject obj;
                obj.x1 = min_x;
                obj.y1 = min_y;
                obj.x2 = max_x + 1;
                obj.y2 = max_y + 1;
                obj.area = area;
                obj.fill_ratio = (float)area / (float)(bw * bh);
                obj.aspect = (float)bw / (float)bh;
                obj.r = (uint8_t)(sr / area);
                obj.g = (uint8_t)(sg / area);
                obj.b = (uint8_t)(sb / area);
                obj.shape_id = classify_shape(bw, bh, obj.fill_ratio);
                obj.is_nested = 0;
                out_objs[count++] = obj;
            }
        }
    }

    /* Second pass: check inside large outer objects for contrasting nested shapes */
    int outer_n = count;
    memset(vis, 0, n_px);
    for (int oi = 0; oi < outer_n && count < max_objs; ++oi) {
        GeomObject par = out_objs[oi];
        int pw = par.x2 - par.x1;
        int ph = par.y2 - par.y1;
        if (pw < 48 || ph < 48) continue;

        /* Sample outer body color ~16% inward from edges (avoids thin border strokes and center targets) */
        int sx_l = par.x1 + (pw / 6 > 6 ? pw / 6 : 6);
        int sx_r = par.x2 - 1 - (pw / 6 > 6 ? pw / 6 : 6);
        int sy_m = par.y1 + ph / 2;
        const uint8_t *pl = rgb + ((size_t)sy_m * (size_t)w + (size_t)sx_l) * 3u;
        const uint8_t *pr_p = rgb + ((size_t)sy_m * (size_t)w + (size_t)sx_r) * 3u;
        int pr = ((int)pl[0] + (int)pr_p[0]) / 2;
        int pg = ((int)pl[1] + (int)pr_p[1]) / 2;
        int pb = ((int)pl[2] + (int)pr_p[2]) / 2;

        for (int sy = par.y1 + 6; sy < par.y2 - 6 && count < max_objs; ++sy) {
            for (int sx = par.x1 + 6; sx < par.x2 - 6 && count < max_objs; ++sx) {
                size_t sidx = (size_t)sy * (size_t)w + (size_t)sx;
                if (vis[sidx]) continue;
                const uint8_t *sp = rgb + sidx * 3u;
                int d_par = abs((int)sp[0] - pr) + abs((int)sp[1] - pg) + abs((int)sp[2] - pb);
                int d_bg = abs((int)sp[0] - bg_r) + abs((int)sp[1] - bg_g) + abs((int)sp[2] - bg_b);
                if (d_par < 55 || d_bg < 45) continue;

                int head = 0, tail = 0;
                queue[tail++] = (int32_t)sidx;
                vis[sidx] = 1;
                int min_x = sx, max_x = sx, min_y = sy, max_y = sy;
                int64_t sr = 0, sg = 0, sb = 0;
                int area = 0;
                while (head < tail) {
                    int32_t cur = queue[head++];
                    int cx = cur % w, cy = cur / w;
                    const uint8_t *cp = rgb + (size_t)cur * 3u;
                    sr += cp[0]; sg += cp[1]; sb += cp[2];
                    area++;
                    if (cx < min_x) min_x = cx;
                    if (cx > max_x) max_x = cx;
                    if (cy < min_y) min_y = cy;
                    if (cy > max_y) max_y = cy;
                    for (int d = 0; d < 4; ++d) {
                        int nx = cx + dx[d], ny = cy + dy[d];
                        if (nx <= par.x1 || nx >= par.x2 - 1 || ny <= par.y1 || ny >= par.y2 - 1) continue;
                        size_t nidx = (size_t)ny * (size_t)w + (size_t)nx;
                        if (vis[nidx]) continue;
                        const uint8_t *np = rgb + nidx * 3u;
                        int nd_par = abs((int)np[0] - pr) + abs((int)np[1] - pg) + abs((int)np[2] - pb);
                        int nd_bg = abs((int)np[0] - bg_r) + abs((int)np[1] - bg_g) + abs((int)np[2] - bg_b);
                        if (nd_par >= 55 && nd_bg >= 45) {
                            vis[nidx] = 1;
                            queue[tail++] = (int32_t)nidx;
                        }
                    }
                }
                int nbw = max_x - min_x + 1, nbh = max_y - min_y + 1;
                if (area >= 120 && area < (int)(par.area * 0.65) && nbw >= 8 && nbh >= 8) {
                    GeomObject nobj;
                    nobj.x1 = min_x; nobj.y1 = min_y; nobj.x2 = max_x + 1; nobj.y2 = max_y + 1;
                    nobj.area = area;
                    nobj.fill_ratio = (float)area / (float)(nbw * nbh);
                    nobj.aspect = (float)nbw / (float)nbh;
                    nobj.r = (uint8_t)(sr / area);
                    nobj.g = (uint8_t)(sg / area);
                    nobj.b = (uint8_t)(sb / area);
                    nobj.shape_id = classify_shape(nbw, nbh, nobj.fill_ratio);
                    nobj.is_nested = 1;
                    out_objs[count++] = nobj;
                }
            }
        }
    }

    free(vis);
    free(queue);
    if (count > 1) qsort(out_objs, (size_t)count, sizeof(GeomObject), cmp_geom_pos);
    *out_count = count;
    return 0;
}

int geom_border_stats(const uint8_t *rgb,
                      int w,
                      int h,
                      float *out_border_std,
                      float *out_hf_text_score)
{
    if (!rgb || w < 16 || h < 16 || !out_border_std || !out_hf_text_score)
        return -1;

    double sum = 0.0, sum2 = 0.0;
    int64_t bcnt = 0;
    for (int y = 0; y < h; ++y) {
        int step_x = (y < 4 || y >= h - 4) ? 2 : (w > 8 ? w - 8 : 1);
        for (int x = 0; x < w; x += (y < 4 || y >= h - 4 ? 2 : 1)) {
            if (!(x < 4 || x >= w - 4 || y < 4 || y >= h - 4)) {
                x += step_x - 1;
                continue;
            }
            const uint8_t *p = rgb + ((size_t)y * (size_t)w + (size_t)x) * 3u;
            double lum = (77.0 * p[0] + 150.0 * p[1] + 29.0 * p[2]) / 256.0;
            sum += lum;
            sum2 += lum * lum;
            bcnt++;
        }
    }
    double mean = sum / (bcnt > 0 ? (double)bcnt : 1.0);
    double var = (sum2 / (bcnt > 0 ? (double)bcnt : 1.0)) - mean * mean;
    *out_border_std = (float)(var > 0.0 ? sqrt(var) : 0.0);

    /* Fast horizontal high-contrast stroke-edge transition rate (samples every 2nd row) */
    int64_t transitions = 0, samples = 0;
    for (int y = 2; y < h - 2; y += 2) {
        const uint8_t *row = rgb + (size_t)y * (size_t)w * 3u;
        int prev_lum = (77 * row[0] + 150 * row[1] + 29 * row[2]) >> 8;
        for (int x = 2; x < w - 2; x += 2) {
            int lum = (77 * row[x * 3 + 0] + 150 * row[x * 3 + 1] + 29 * row[x * 3 + 2]) >> 8;
            if (abs(lum - prev_lum) >= 55) transitions++;
            prev_lum = lum;
            samples++;
        }
    }
    *out_hf_text_score = (samples > 0) ? ((float)transitions / (float)samples) : 0.0f;
    return 0;
}

typedef struct {
    int x1, y1, x2, y2, area;
} GlyphBox;

static int cmp_glyph_box(const void *a, const void *b)
{
    const GlyphBox *ga = (const GlyphBox *)a;
    const GlyphBox *gb = (const GlyphBox *)b;
    int cy_a = (ga->y1 + ga->y2) / 2;
    int cy_b = (gb->y1 + gb->y2) / 2;
    if (abs(cy_a - cy_b) > 14) return cy_a - cy_b;
    return ga->x1 - gb->x1;
}

int ocr_match_roi(const uint8_t *rgb,
                  int w,
                  int h,
                  const uint8_t *tmpl_bits,
                  int n_tmpls,
                  const char *tmpl_chars,
                  char *out_text,
                  int out_cap)
{
    if (!rgb || w < 8 || h < 8 || !tmpl_bits || n_tmpls <= 0 || !tmpl_chars || !out_text || out_cap <= 1)
        return -1;
    out_text[0] = '\0';

    const size_t n_px = (size_t)w * (size_t)h;
    uint8_t *gray = (uint8_t *)malloc(n_px);
    uint8_t *vis = (uint8_t *)calloc(n_px, 1);
    int32_t *queue = (int32_t *)malloc(n_px * sizeof(int32_t));
    if (!gray || !vis || !queue) {
        free(gray); free(vis); free(queue);
        return -1;
    }

    int g_min = 255, g_max = 0;
    for (size_t i = 0; i < n_px; ++i) {
        uint8_t g = (uint8_t)((77 * rgb[i * 3 + 0] + 150 * rgb[i * 3 + 1] + 29 * rgb[i * 3 + 2]) >> 8);
        gray[i] = g;
        if (g < g_min) g_min = g;
        if (g > g_max) g_max = g;
    }
    if (g_max - g_min < 40) {
        free(gray); free(vis); free(queue);
        return 0;
    }

    GlyphBox boxes[256];
    int n_boxes = 0;
    const int dx[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    const int dy[8] = {0, 0, 1, -1, 1, -1, 1, -1};

    /* Test both bright-on-dark (pol=1) and dark-on-bright (pol=0) and pick whichever yields more valid glyphs */
    for (int pol = 0; pol < 2; ++pol) {
        GlyphBox cand[256];
        int nc = 0;
        memset(vis, 0, n_px);
        int thr = pol ? (g_max - (g_max - g_min) / 3) : (g_min + (g_max - g_min) / 3);

        for (int sy = 0; sy < h && nc < 256; ++sy) {
            for (int sx = 0; sx < w && nc < 256; ++sx) {
                size_t sidx = (size_t)sy * (size_t)w + (size_t)sx;
                if (vis[sidx]) continue;
                int fg = pol ? (gray[sidx] >= thr) : (gray[sidx] <= thr);
                if (!fg) continue;

                int head = 0, tail = 0;
                queue[tail++] = (int32_t)sidx;
                vis[sidx] = 1;
                int min_x = sx, max_x = sx, min_y = sy, max_y = sy, area = 0;
                while (head < tail) {
                    int32_t cur = queue[head++];
                    int cx = cur % w, cy = cur / w;
                    area++;
                    if (cx < min_x) min_x = cx;
                    if (cx > max_x) max_x = cx;
                    if (cy < min_y) min_y = cy;
                    if (cy > max_y) max_y = cy;
                    for (int d = 0; d < 8; ++d) {
                        int nx = cx + dx[d], ny = cy + dy[d];
                        if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                        size_t nidx = (size_t)ny * (size_t)w + (size_t)nx;
                        if (vis[nidx]) continue;
                        int nfg = pol ? (gray[nidx] >= thr) : (gray[nidx] <= thr);
                        if (nfg) {
                            vis[nidx] = 1;
                            queue[tail++] = (int32_t)nidx;
                        }
                    }
                }
                int bw = max_x - min_x + 1, bh = max_y - min_y + 1;
                if (bh >= 6 && bh <= 64 && bw >= 1 && bw <= 48 && area >= 6 && area < 1500) {
                    cand[nc++] = (GlyphBox){min_x, min_y, max_x + 1, max_y + 1, area};
                }
            }
        }
        if (nc > n_boxes) {
            n_boxes = nc;
            memcpy(boxes, cand, (size_t)nc * sizeof(GlyphBox));
            /* Keep polarity flag in mind by re-using thr below; store winning polarity */
            if (nc > 0) {
                /* Run matching right here for winning polarity */
                qsort(boxes, (size_t)n_boxes, sizeof(GlyphBox), cmp_glyph_box);
                int out_pos = 0;
                int prev_x2 = -1, prev_cy = -1, avg_w = 0;
                for (int i = 0; i < n_boxes; ++i) avg_w += (boxes[i].x2 - boxes[i].x1);
                avg_w = (n_boxes > 0) ? (avg_w / n_boxes) : 8;
                if (avg_w < 4) avg_w = 4;

                for (int i = 0; i < n_boxes && out_pos < out_cap - 2; ++i) {
                    GlyphBox b = boxes[i];
                    int bw = b.x2 - b.x1, bh = b.y2 - b.y1;
                    int cy = (b.y1 + b.y2) / 2;
                    if (prev_x2 >= 0) {
                        if (abs(cy - prev_cy) > 14) {
                            out_text[out_pos++] = ' ';
                        } else if (b.x1 - prev_x2 > (avg_w * 3) / 5) {
                            out_text[out_pos++] = ' ';
                        }
                    }
                    /* Resample glyph box to 16x16 */
                    uint8_t g16[256];
                    float g_norm = 0.0f;
                    for (int ry = 0; ry < 16; ++ry) {
                        int sy = b.y1 + (ry * bh) / 16;
                        for (int rx = 0; rx < 16; ++rx) {
                            int sx = b.x1 + (rx * bw) / 16;
                            uint8_t px = gray[(size_t)sy * (size_t)w + (size_t)sx];
                            uint8_t bit = (uint8_t)(pol ? (px >= thr ? 1 : 0) : (px <= thr ? 1 : 0));
                            g16[ry * 16 + rx] = bit;
                            g_norm += (float)bit;
                        }
                    }
                    g_norm = sqrtf(g_norm > 1.0f ? g_norm : 1.0f);

                    float best_score = -1.0f;
                    char best_ch = '?';
                    for (int t = 0; t < n_tmpls; ++t) {
                        const uint8_t *tp = tmpl_bits + (size_t)t * 256u;
                        float dot = 0.0f, t_norm = 0.0f;
                        for (int k = 0; k < 256; ++k) {
                            dot += (float)(g16[k] & tp[k]);
                            t_norm += (float)tp[k];
                        }
                        float sc = dot / (g_norm * sqrtf(t_norm > 1.0f ? t_norm : 1.0f));
                        if (sc > best_score) {
                            best_score = sc;
                            best_ch = tmpl_chars[t];
                        }
                    }
                    if (best_score >= 0.45f) {
                        out_text[out_pos++] = best_ch;
                    }
                    prev_x2 = b.x2;
                    prev_cy = cy;
                }
                out_text[out_pos] = '\0';
            }
        }
    }

    free(gray);
    free(vis);
    free(queue);
    return n_boxes;
}
