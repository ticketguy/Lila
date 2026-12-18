/*
 * lila_island_render.c — Pixel-for-Pixel Pure C11 GDI+ Renderer for Lila Island
 */

#ifdef _WIN32

#include "lila_island_render.h"
#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#define LILA_TAU ((float)(2.0 * M_PI))

/* ------------------------------------------------------------------------- */
/* 1. Dynamic GDI+ Flat API + DWM Frosted Glass Loader                       */
/* ------------------------------------------------------------------------- */

#define LOAD_GP(field, name) do { \
    FARPROC _fp = GetProcAddress(gp->dll, (name)); \
    if (!_fp) { lila_gdip_shutdown(gp); return -1; } \
    memcpy(&gp->field, &_fp, sizeof(_fp)); \
} while (0)

int lila_gdip_init(LilaGdipApi *gp) {
    if (!gp) return -1;
    memset(gp, 0, sizeof(*gp));
    gp->dll = LoadLibraryA("gdiplus.dll");
    if (!gp->dll) return -1;

    LOAD_GP(Startup,                "GdiplusStartup");
    LOAD_GP(Shutdown,               "GdiplusShutdown");
    LOAD_GP(CreateFromHDC,          "GdipCreateFromHDC");
    LOAD_GP(DeleteGraphics,         "GdipDeleteGraphics");
    LOAD_GP(GraphicsClear,          "GdipGraphicsClear");
    LOAD_GP(SetSmoothingMode,       "GdipSetSmoothingMode");
    LOAD_GP(SetPixelOffsetMode,     "GdipSetPixelOffsetMode");
    LOAD_GP(SaveGraphics,           "GdipSaveGraphics");
    LOAD_GP(RestoreGraphics,        "GdipRestoreGraphics");
    LOAD_GP(SetClipPath,            "GdipSetClipPath");
    LOAD_GP(ResetClip,              "GdipResetClip");
    LOAD_GP(TranslateTransform,     "GdipTranslateWorldTransform");
    LOAD_GP(ScaleTransform,         "GdipScaleWorldTransform");
    LOAD_GP(ResetTransform,         "GdipResetWorldTransform");

    LOAD_GP(CreatePath,             "GdipCreatePath");
    LOAD_GP(DeletePath,             "GdipDeletePath");
    LOAD_GP(AddPathArc,             "GdipAddPathArc");
    LOAD_GP(AddPathLine,            "GdipAddPathLine");
    LOAD_GP(AddPathEllipse,         "GdipAddPathEllipse");
    LOAD_GP(AddPathRectangle,       "GdipAddPathRectangle");
    LOAD_GP(ClosePathFigure,        "GdipClosePathFigure");

    LOAD_GP(CreateSolidFill,        "GdipCreateSolidFill");
    LOAD_GP(CreateLineBrush,        "GdipCreateLineBrushFromRectWithAngle");
    LOAD_GP(CreatePathGradient,     "GdipCreatePathGradientFromPath");
    LOAD_GP(SetPathGradCenter,      "GdipSetPathGradientCenterPoint");
    LOAD_GP(SetPathGradCenterColor, "GdipSetPathGradientCenterColor");
    LOAD_GP(SetPathGradSurround,    "GdipSetPathGradientSurroundColorsWithCount");
    LOAD_GP(DeleteBrush,            "GdipDeleteBrush");

    LOAD_GP(CreatePen1,             "GdipCreatePen1");
    LOAD_GP(CreatePen2,             "GdipCreatePen2");
    LOAD_GP(SetPenLineCap,          "GdipSetPenLineCap197819");
    LOAD_GP(SetPenLineJoin,         "GdipSetPenLineJoin");
    LOAD_GP(DeletePen,              "GdipDeletePen");

    LOAD_GP(FillPath,               "GdipFillPath");
    LOAD_GP(DrawPath,               "GdipDrawPath");
    LOAD_GP(FillEllipse,            "GdipFillEllipse");
    LOAD_GP(DrawEllipse,            "GdipDrawEllipse");
    LOAD_GP(FillRectangle,          "GdipFillRectangle");
    LOAD_GP(DrawLine,               "GdipDrawLine");
    LOAD_GP(DrawLines,              "GdipDrawLines");
    LOAD_GP(DrawArc,                "GdipDrawArc");
    LOAD_GP(DrawClosedCurve2,       "GdipDrawClosedCurve2");

    LOAD_GP(CreateRegionPath,       "GdipCreateRegionPath");
    LOAD_GP(GetRegionHRgn,          "GdipGetRegionHRgn");
    LOAD_GP(DeleteRegion,           "GdipDeleteRegion");
    LOAD_GP(CreateBitmapFromHBITMAP,"GdipCreateBitmapFromHBITMAP");
    LOAD_GP(SaveImageToFile,        "GdipSaveImageToFile");
    LOAD_GP(DisposeImage,           "GdipDisposeImage");

    GdiplusStartupInput in = { 1, NULL, FALSE, FALSE };
    if (gp->Startup(&gp->token, &in, NULL) != 0) {
        FreeLibrary(gp->dll);
        memset(gp, 0, sizeof(*gp));
        return -1;
    }
    gp->ready = 1;
    return 0;
}

void lila_gdip_shutdown(LilaGdipApi *gp) {
    if (!gp) return;
    if (gp->ready && gp->Shutdown) gp->Shutdown(gp->token);
    if (gp->dll) FreeLibrary(gp->dll);
    memset(gp, 0, sizeof(*gp));
}

typedef HRESULT (WINAPI *pfn_DwmSetWindowAttribute)(HWND, DWORD, LPCVOID, DWORD);
typedef struct { int AccentState, AccentFlags, GradientColor, AnimationId; } LilaAccentPolicy;
typedef struct { int Attribute; void *Data; int SizeOfData; } LilaWinCompAttrData;
typedef BOOL (WINAPI *pfn_SetWindowCompositionAttribute)(HWND, LilaWinCompAttrData *);
typedef LONG (WINAPI *pfn_RtlGetVersion)(OSVERSIONINFOW *);

int lila_win_apply_glass_backdrop(HWND hwnd) {
    if (!hwnd) return 0;
    DWORD build = 0;
    HMODULE ntdll = GetModuleHandleA("ntdll.dll");
    if (ntdll) {
        pfn_RtlGetVersion rtl_ver = NULL;
        FARPROC fp = GetProcAddress(ntdll, "RtlGetVersion");
        if (fp) {
            memcpy(&rtl_ver, &fp, sizeof(fp));
            OSVERSIONINFOW vi;
            memset(&vi, 0, sizeof(vi));
            vi.dwOSVersionInfoSize = sizeof(vi);
            if (rtl_ver(&vi) == 0) build = vi.dwBuildNumber;
        }
    }

    int glass_ok = 0;
    HMODULE dwm = LoadLibraryA("dwmapi.dll");
    if (dwm) {
        pfn_DwmSetWindowAttribute set_attr = NULL;
        FARPROC fp = GetProcAddress(dwm, "DwmSetWindowAttribute");
        if (fp) {
            memcpy(&set_attr, &fp, sizeof(fp));
            int dark = 1;
            set_attr(hwnd, 20, &dark, sizeof(dark));
            if (build >= 22000) {
                int corner = 2; /* DWMWCP_ROUND */
                int backdrop = 3; /* DWMSBT_TRANSIENTWINDOW */
                set_attr(hwnd, 33, &corner, sizeof(corner));
                if (set_attr(hwnd, 38, &backdrop, sizeof(backdrop)) == 0) glass_ok = 1;
            }
        }
        FreeLibrary(dwm);
    }

    if (!glass_ok && build >= 17134) {
        HMODULE u32 = GetModuleHandleA("user32.dll");
        if (u32) {
            pfn_SetWindowCompositionAttribute set_wca = NULL;
            FARPROC fp = GetProcAddress(u32, "SetWindowCompositionAttribute");
            if (fp) {
                memcpy(&set_wca, &fp, sizeof(fp));
                LilaAccentPolicy pol = { 3, 2, (int)0x99121620u, 0 }; /* ACCENT_ENABLE_BLURBEHIND */
                LilaWinCompAttrData data = { 19, &pol, (int)sizeof(pol) };
                if (set_wca(hwnd, &data)) glass_ok = 1;
            }
        }
    }
    return glass_ok;
}

void lila_win_place_directly_behind(HWND behind, HWND front) {
    if (!behind || !front) return;
    SetWindowPos(behind, front, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
}

/* ------------------------------------------------------------------------- */
/* 2. Geometry Helpers                                                       */
/* ------------------------------------------------------------------------- */

GpPath *lila_make_rounded_rect(const LilaGdipApi *gp, float x, float y, float w, float h, float radius) {
    GpPath *path = NULL;
    if (gp->CreatePath(GP_FILL_ALTERNATE, &path) != 0 || !path) return NULL;
    float d = radius * 2.0f;
    if (d > w) d = w;
    if (d > h) d = h;
    if (d <= 0.5f) {
        gp->AddPathRectangle(path, x, y, w, h);
        return path;
    }
    gp->AddPathArc(path, x,         y,         d, d, 180.0f, 90.0f);
    gp->AddPathArc(path, x + w - d, y,         d, d, 270.0f, 90.0f);
    gp->AddPathArc(path, x + w - d, y + h - d, d, d,   0.0f, 90.0f);
    gp->AddPathArc(path, x,         y + h - d, d, d,  90.0f, 90.0f);
    gp->ClosePathFigure(path);
    return path;
}

HRGN lila_make_rounded_hrgn(const LilaGdipApi *gp, HDC hdc, int w, int h, float radius) {
    if (w <= 0 || h <= 0) return NULL;
    GpPath *path = lila_make_rounded_rect(gp, 0.0f, 0.0f, (float)w, (float)h, radius);
    if (!path) return CreateRoundRectRgn(0, 0, w + 1, h + 1, (int)(radius * 2), (int)(radius * 2));
    GpRegion *reg = NULL;
    GpGraphics *g = NULL;
    HRGN hrgn = NULL;
    if (gp->CreateRegionPath(path, &reg) == 0 && reg) {
        if (gp->CreateFromHDC(hdc, &g) == 0 && g) {
            gp->GetRegionHRgn(reg, g, &hrgn);
            gp->DeleteGraphics(g);
        }
        gp->DeleteRegion(reg);
    }
    gp->DeletePath(path);
    return hrgn ? hrgn : CreateRoundRectRgn(0, 0, w + 1, h + 1, (int)(radius * 2), (int)(radius * 2));
}

void lila_fill_rounded_box(
    const LilaGdipApi *gp,
    GpGraphics *g,
    float x, float y, float w, float h,
    float radius,
    GpARGB fill_argb,
    GpARGB border_argb,
    float border_w
) {
    if (w < 2.0f || h < 2.0f) return;
    GpPath *p = lila_make_rounded_rect(gp, x, y, w, h, radius);
    if (!p) return;
    if ((fill_argb >> 24) > 0) {
        GpSolidFill *b = NULL;
        if (gp->CreateSolidFill(fill_argb, &b) == 0 && b) {
            gp->FillPath(g, b, p);
            gp->DeleteBrush(b);
        }
    }
    if ((border_argb >> 24) > 0 && border_w > 0.0f) {
        GpPen *pen = NULL;
        if (gp->CreatePen1(border_argb, border_w, GP_UNIT_WORLD, &pen) == 0 && pen) {
            gp->DrawPath(g, pen, p);
            gp->DeletePen(pen);
        }
    }
    gp->DeletePath(p);
}

/* ------------------------------------------------------------------------- */
/* 3. Exact Frosted-Glass Surface (MainForm.PaintIslandSurface 1:1)          */
/* ------------------------------------------------------------------------- */

void lila_draw_island_surface(
    const LilaGdipApi *gp,
    GpGraphics *g,
    int w, int h,
    float dpi_scale,
    int expanded,
    int tucked,
    LilaVisualState visual_state,
    float wash_phase
) {
    if (w < 4 || h < 4) return;
    gp->SetSmoothingMode(g, GP_SMOOTHING_ANTIALIAS);
    gp->SetPixelOffsetMode(g, GP_PIXEL_OFFSET_HIGHQUAL);

    float radius = (tucked ? 14.0f : (expanded ? 16.0f : 18.0f)) * dpi_scale;
    GpPath *path = lila_make_rounded_rect(gp, 1.0f, 1.0f, (float)w - 3.0f, (float)h - 3.0f, radius);
    if (!path) return;

    /* Base dark glass tint (#141820) */
    GpSolidFill *base_fill = NULL;
    if (gp->CreateSolidFill(GP_ARGB(255, 20, 24, 32), &base_fill) == 0 && base_fill) {
        gp->FillPath(g, base_fill, path);
        gp->DeleteBrush(base_fill);
    }

    /* Directional 35-deg state-reactive breathing wash */
    float breath = 0.72f + 0.28f * (0.5f + 0.5f * sinf(wash_phase * LILA_TAU));
    GpARGB wash_s, wash_e, bord_s, bord_e;
    switch (visual_state) {
        case LILA_VIS_LISTENING:
            wash_s = GP_ARGB((int)(56.0f * breath), 124, 156, 255);
            wash_e = GP_ARGB(10, 124, 156, 255);
            bord_s = GP_ARGB(168, 124, 156, 255);
            bord_e = GP_ARGB(72, 124, 156, 255);
            break;
        case LILA_VIS_SPEAKING:
        case LILA_VIS_THINKING:
            wash_s = GP_ARGB((int)(56.0f * breath), 176, 108, 255);
            wash_e = GP_ARGB(10, 124, 156, 255);
            bord_s = GP_ARGB(168, 176, 108, 255);
            bord_e = GP_ARGB(72, 124, 156, 255);
            break;
        case LILA_VIS_ATTENTION:
        case LILA_VIS_INTERRUPTED:
            wash_s = GP_ARGB((int)(54.0f * breath), 255, 184, 107);
            wash_e = GP_ARGB(8, 255, 184, 107);
            bord_s = GP_ARGB(172, 255, 184, 107);
            bord_e = GP_ARGB(68, 255, 184, 107);
            break;
        case LILA_VIS_MUTED:
        case LILA_VIS_ERROR:
            wash_s = GP_ARGB(30, 255, 93, 93);
            wash_e = GP_ARGB(6, 255, 93, 93);
            bord_s = GP_ARGB(115, 255, 93, 93);
            bord_e = GP_ARGB(46, 255, 255, 255);
            break;
        default:
            wash_s = GP_ARGB(22, 124, 156, 255);
            wash_e = GP_ARGB(8, 176, 108, 255);
            bord_s = GP_ARGB(58, 255, 255, 255);
            bord_e = GP_ARGB(34, 255, 255, 255);
            break;
    }

    GpRectF full_rf = { 0.0f, 0.0f, (float)w, (float)h };
    GpLineGradient *wash = NULL;
    if (gp->CreateLineBrush(&full_rf, wash_s, wash_e, 35.0f, FALSE, GP_WRAP_TILE_FLIP_XY, &wash) == 0 && wash) {
        gp->FillPath(g, wash, path);
        gp->DeleteBrush(wash);
    }

    /* Top 36% iOS frosted-glass specular sheen */
    float sheen_h = (float)h * 0.36f;
    if (sheen_h < 16.0f) sheen_h = 16.0f;
    GpRectF sheen_rf = { 0.0f, 0.0f, (float)w, sheen_h };
    GpLineGradient *sheen = NULL;
    if (gp->CreateLineBrush(&sheen_rf, GP_ARGB(26, 255, 255, 255), GP_ARGB(0, 255, 255, 255),
                            90.0f, FALSE, GP_WRAP_TILE_FLIP_XY, &sheen) == 0 && sheen) {
        gp->SetClipPath(g, path, GP_COMBINE_REPLACE);
        gp->FillRectangle(g, sheen, 0.0f, 0.0f, (float)w, sheen_h);
        gp->ResetClip(g);
        gp->DeleteBrush(sheen);
    }

    /* Crisp inner glass rim */
    if (w > 8 && h > 8) {
        float ir = radius - 1.0f;
        if (ir < 4.0f) ir = 4.0f;
        GpPath *inner_path = lila_make_rounded_rect(gp, 2.2f, 2.2f, (float)w - 5.4f, (float)h - 5.4f, ir);
        if (inner_path) {
            GpLineGradient *rim_b = NULL;
            if (gp->CreateLineBrush(&full_rf, GP_ARGB(44, 255, 255, 255), GP_ARGB(10, 255, 255, 255),
                                    90.0f, FALSE, GP_WRAP_TILE_FLIP_XY, &rim_b) == 0 && rim_b) {
                GpPen *rim_p = NULL;
                if (gp->CreatePen2(rim_b, 1.0f, GP_UNIT_WORLD, &rim_p) == 0 && rim_p) {
                    gp->DrawPath(g, rim_p, inner_path);
                    gp->DeletePen(rim_p);
                }
                gp->DeleteBrush(rim_b);
            }
            gp->DeletePath(inner_path);
        }
    }

    /* Outer 35-deg gradient border */
    GpLineGradient *bord_b = NULL;
    if (gp->CreateLineBrush(&full_rf, bord_s, bord_e, 35.0f, FALSE, GP_WRAP_TILE_FLIP_XY, &bord_b) == 0 && bord_b) {
        float bw = 1.5f * dpi_scale;
        if (bw < 1.3f) bw = 1.3f;
        GpPen *bord_p = NULL;
        if (gp->CreatePen2(bord_b, bw, GP_UNIT_WORLD, &bord_p) == 0 && bord_p) {
            gp->DrawPath(g, bord_p, path);
            gp->DeletePen(bord_p);
        }
        gp->DeleteBrush(bord_b);
    }

    gp->DeletePath(path);
}

/* ------------------------------------------------------------------------- */
/* 4. Exact Plasma Orb Avatar (IslandAvatarControl.OnPaint 1:1)              */
/* ------------------------------------------------------------------------- */

static struct {
    int    ready;
    int    is_light;
    GpARGB bg;
    GpARGB surface;
    GpARGB accent1;
    GpARGB accent2;
    GpARGB accent3;
    GpARGB text_col;
} g_rt;

void lila_render_set_theme(
    int is_light,
    GpARGB bg,
    GpARGB surface,
    GpARGB accent1,
    GpARGB accent2,
    GpARGB accent3,
    GpARGB text_col
) {
    g_rt.ready    = 1;
    g_rt.is_light = is_light ? 1 : 0;
    g_rt.bg       = bg;
    g_rt.surface  = surface;
    g_rt.accent1  = accent1;
    g_rt.accent2  = accent2;
    g_rt.accent3  = accent3;
    g_rt.text_col = text_col;
}

static GpARGB avatar_accent(LilaVisualState st) {
    switch (st) {
        case LILA_VIS_LISTENING:    return GP_ARGB(255,  95, 224, 168);
        case LILA_VIS_SPEAKING:     return GP_ARGB(255, 181, 140, 255);
        case LILA_VIS_ATTENTION:
        case LILA_VIS_INTERRUPTED:  return GP_ARGB(255, 255, 184, 107);
        case LILA_VIS_THINKING:     return GP_ARGB(255, 255, 184, 107);
        case LILA_VIS_MUTED:
        case LILA_VIS_ERROR:        return GP_ARGB(255, 255, 100, 100);
        case LILA_VIS_DISCONNECTED: return GP_ARGB(255, 125, 132, 145);
        default:                    return g_rt.ready ? g_rt.accent2 : GP_ARGB(255, 124, 156, 255);
    }
}

static GpARGB with_alpha(uint8_t a, GpARGB rgb) {
    return (((GpARGB)a) << 24) | (rgb & 0x00FFFFFFu);
}

static void draw_lila_creature_mark(
    const LilaGdipApi *gp,
    GpGraphics *g,
    float ox, float oy, float sz,
    GpARGB rim_col,
    int full_detail
) {
    float sc = sz / 512.0f;
    /* Pill body: x=32..480, y=190..390 (or full_detail: x=88..424, y=214..362) */
    float px = ox + (full_detail ? 88.0f : 32.0f) * sc;
    float py = oy + (full_detail ? 214.0f : 190.0f) * sc;
    float pw = (full_detail ? 336.0f : 448.0f) * sc;
    float ph = (full_detail ? 148.0f : 200.0f) * sc;
    float pr = ph * 0.5f;

    GpPath *bp = lila_make_rounded_rect(gp, px, py, pw, ph, pr);
    if (bp) {
        GpSolidFill *bf = NULL;
        if (gp->CreateSolidFill(GP_ARGB(255, 21, 17, 31), &bf) == 0 && bf) {
            gp->FillPath(g, bf, bp);
            gp->DeleteBrush(bf);
        }
        /* Top sheen */
        GpRectF srf = { px, py, pw, ph * 0.5f };
        GpLineGradient *sg = NULL;
        if (gp->CreateLineBrush(&srf, GP_ARGB(46, 255, 255, 255), GP_ARGB(0, 255, 255, 255),
                                90.0f, FALSE, GP_WRAP_TILE_FLIP_XY, &sg) == 0 && sg) {
            gp->SetClipPath(g, bp, GP_COMBINE_REPLACE);
            gp->FillRectangle(g, sg, px, py, pw, ph * 0.5f);
            gp->ResetClip(g);
            gp->DeleteBrush(sg);
        }
        if (rim_col != 0) {
            float rw = 1.4f * (sz / 48.0f);
            if (rw < 1.0f) rw = 1.0f;
            GpPen *rp = NULL;
            if (gp->CreatePen1(rim_col, rw, GP_UNIT_WORLD, &rp) == 0 && rp) {
                gp->DrawPath(g, rp, bp);
                gp->DeletePen(rp);
            }
        }
        gp->DeletePath(bp);
    }

    /* Left open eye */
    float ex = ox + (full_detail ? 196.0f : 170.0f) * sc;
    float ey = oy + (full_detail ? 282.0f : 290.0f) * sc;
    float erx = (full_detail ? 16.0f : 26.0f) * sc;
    float ery = (full_detail ? 26.0f : 42.0f) * sc;
    GpSolidFill *ef = NULL;
    if (gp->CreateSolidFill(GP_ARGB(255, 242, 234, 255), &ef) == 0 && ef) {
        gp->FillEllipse(g, ef, ex - erx, ey - ery, erx * 2.0f, ery * 2.0f);
        gp->DeleteBrush(ef);
    }

    /* Right winking eye arc */
    {
        float x0 = ox + (full_detail ? 296.0f : 290.0f) * sc;
        float x1 = ox + (full_detail ? 318.0f : 326.0f) * sc;
        float x2 = ox + (full_detail ? 340.0f : 362.0f) * sc;
        float y0 = oy + (full_detail ? 292.0f : 306.0f) * sc;
        float y1 = oy + (full_detail ? 270.0f : 272.0f) * sc;
        float sw = (full_detail ? 11.0f : 18.0f) * sc;
        if (sw < 1.3f) sw = 1.3f;
        /* Clean open winking chevron-arc */
        GpPath *arc = NULL;
        if (gp->CreatePath(GP_FILL_ALTERNATE, &arc) == 0 && arc) {
            gp->AddPathLine(arc, x0, y0, x1, y1);
            gp->AddPathLine(arc, x1, y1, x2, y0);
            GpPen *ap = NULL;
            if (gp->CreatePen1(GP_ARGB(255, 242, 234, 255), sw, GP_UNIT_WORLD, &ap) == 0 && ap) {
                gp->SetPenLineCap(ap, GP_LINECAP_ROUND, GP_LINECAP_ROUND, 0);
                gp->SetPenLineJoin(ap, GP_LINEJOIN_ROUND);
                gp->DrawPath(g, ap, arc);
                gp->DeletePen(ap);
            }
            gp->DeletePath(arc);
        }
    }

    if (full_detail) {
        /* Blush + cute smile */
        GpSolidFill *bl = NULL;
        if (gp->CreateSolidFill(GP_ARGB(140, 255, 143, 191), &bl) == 0 && bl) {
            gp->FillEllipse(g, bl, ox + 132.0f * sc, oy + 306.0f * sc, 36.0f * sc, 20.0f * sc);
            gp->FillEllipse(g, bl, ox + 344.0f * sc, oy + 306.0f * sc, 36.0f * sc, 20.0f * sc);
            gp->DeleteBrush(bl);
        }
        GpPath *sm = NULL;
        if (gp->CreatePath(GP_FILL_ALTERNATE, &sm) == 0 && sm) {
            gp->AddPathLine(sm, ox + 240.0f * sc, oy + 318.0f * sc, ox + 256.0f * sc, oy + 330.0f * sc);
            gp->AddPathLine(sm, ox + 256.0f * sc, oy + 330.0f * sc, ox + 272.0f * sc, oy + 318.0f * sc);
            GpPen *sp = NULL;
            float ssw = 8.0f * sc; if (ssw < 1.2f) ssw = 1.2f;
            if (gp->CreatePen1(GP_ARGB(255, 242, 234, 255), ssw, GP_UNIT_WORLD, &sp) == 0 && sp) {
                gp->SetPenLineCap(sp, GP_LINECAP_ROUND, GP_LINECAP_ROUND, 0);
                gp->SetPenLineJoin(sp, GP_LINEJOIN_ROUND);
                gp->DrawPath(g, sp, sm);
                gp->DeletePen(sp);
            }
            gp->DeletePath(sm);
        }
    }

    /* 4-petal lilac blossom + golden center */
    {
        float fx = ox + (full_detail ? 366.0f : 404.0f) * sc;
        float fy = oy + (full_detail ? 206.0f : 178.0f) * sc;
        float po = (full_detail ? 26.0f : 34.0f) * sc;
        float pr2 = (full_detail ? 22.0f : 30.0f) * sc;
        float cr2 = (full_detail ? 13.0f : 18.0f) * sc;
        GpSolidFill *pf = NULL;
        GpARGB petal_col = full_detail ? GP_ARGB(255, 244, 236, 255) : GP_ARGB(255, 201, 179, 255);
        if (gp->CreateSolidFill(petal_col, &pf) == 0 && pf) {
            gp->FillEllipse(g, pf, fx - pr2, fy - po - pr2, pr2 * 2.0f, pr2 * 2.0f);
            gp->FillEllipse(g, pf, fx + po - pr2, fy - pr2, pr2 * 2.0f, pr2 * 2.0f);
            gp->FillEllipse(g, pf, fx - pr2, fy + po - pr2, pr2 * 2.0f, pr2 * 2.0f);
            gp->FillEllipse(g, pf, fx - po - pr2, fy - pr2, pr2 * 2.0f, pr2 * 2.0f);
            gp->DeleteBrush(pf);
        }
        GpSolidFill *cf = NULL;
        if (gp->CreateSolidFill(GP_ARGB(255, 255, 213, 107), &cf) == 0 && cf) {
            gp->FillEllipse(g, cf, fx - cr2, fy - cr2, cr2 * 2.0f, cr2 * 2.0f);
            gp->DeleteBrush(cf);
        }
    }
}

void lila_draw_tucked_peeker(
    const LilaGdipApi *gp,
    GpGraphics *g,
    float w,
    float h,
    float dpi_scale,
    int docked_right,
    int hovered,
    int is_muted,
    LilaVisualState state
) {
    if (!gp || !g || w < 8.0f || h < 8.0f) return;
    gp->SetSmoothingMode(g, GP_SMOOTHING_ANTIALIAS);
    gp->SetPixelOffsetMode(g, GP_PIXEL_OFFSET_HIGHQUAL);

    float sc = h / 58.0f;
    if (sc < 0.5f) sc = 0.5f;
    float peek_margin = hovered ? (1.0f * dpi_scale) : (3.0f * dpi_scale);
    float body_len = w - peek_margin;
    if (body_len < 12.0f) body_len = 12.0f;

    float body_y = h * 0.16f;
    float body_h = h * 0.70f;
    float body_r = body_h * 0.48f;

    /* Extend past the wall edge by body_r so the docked side is flush */
    float bx_raw = docked_right ? (w - body_len) : (-body_r);
    float bw_raw = body_len + body_r;

    GpPath *bp = lila_make_rounded_rect(gp, bx_raw, body_y, bw_raw, body_h, body_r);
    if (bp) {
        GpSolidFill *bf = NULL;
        if (gp->CreateSolidFill(GP_ARGB(255, 21, 17, 31), &bf) == 0 && bf) {
            gp->FillPath(g, bf, bp);
            gp->DeleteBrush(bf);
        }
        /* Subtle top sheen */
        GpRectF srf = { bx_raw, body_y, bw_raw, body_h * 0.5f };
        GpLineGradient *sg = NULL;
        if (gp->CreateLineBrush(&srf, GP_ARGB(46, 255, 255, 255), GP_ARGB(0, 255, 255, 255),
                                90.0f, FALSE, GP_WRAP_TILE_FLIP_XY, &sg) == 0 && sg) {
            gp->SetClipPath(g, bp, GP_COMBINE_REPLACE);
            gp->FillRectangle(g, sg, bx_raw, body_y, bw_raw, body_h * 0.5f);
            gp->ResetClip(g);
            gp->DeleteBrush(sg);
        }
        int active_rim = (state == LILA_VIS_LISTENING || state == LILA_VIS_SPEAKING ||
                          state == LILA_VIS_THINKING  || state == LILA_VIS_ATTENTION ||
                          state == LILA_VIS_INTERRUPTED || state == LILA_VIS_ERROR ||
                          state == LILA_VIS_MUTED);
        if (active_rim || hovered) {
            GpARGB rim = active_rim
                ? with_alpha(hovered ? 225 : 165, avatar_accent(state))
                : GP_ARGB(140, 201, 179, 255);
            GpPen *rp = NULL;
            float rw = 1.4f * sc;
            if (rw < 1.0f) rw = 1.0f;
            if (gp->CreatePen1(rim, rw, GP_UNIT_WORLD, &rp) == 0 && rp) {
                gp->DrawPath(g, rp, bp);
                gp->DeletePen(rp);
            }
        }
        gp->DeletePath(bp);
    }

    /* Two small paws gripping the docked wall */
    {
        float paw_r = 4.0f * sc;
        float paw_cx = docked_right ? (w - paw_r * 0.72f) : (paw_r * 0.72f);
        float paw_y1 = body_y + body_h * 0.22f;
        float paw_y2 = body_y + body_h * 0.78f;
        GpSolidFill *pf = NULL;
        if (gp->CreateSolidFill(GP_ARGB(255, 34, 28, 48), &pf) == 0 && pf) {
            gp->FillEllipse(g, pf, paw_cx - paw_r, paw_y1 - paw_r, paw_r * 2.0f, paw_r * 2.0f);
            gp->FillEllipse(g, pf, paw_cx - paw_r, paw_y2 - paw_r, paw_r * 2.0f, paw_r * 2.0f);
            gp->DeleteBrush(pf);
        }
        GpPen *pp = NULL;
        if (gp->CreatePen1(GP_ARGB(130, 180, 160, 225), 1.0f * sc, GP_UNIT_WORLD, &pp) == 0 && pp) {
            gp->DrawEllipse(g, pp, paw_cx - paw_r, paw_y1 - paw_r, paw_r * 2.0f, paw_r * 2.0f);
            gp->DrawEllipse(g, pp, paw_cx - paw_r, paw_y2 - paw_r, paw_r * 2.0f, paw_r * 2.0f);
            gp->DeletePen(pp);
        }
    }

    /* Helper macro to map t in [0..1] from wall edge toward outer tip */
    #define PEEK_X(t) (docked_right ? (w - (t) * body_len) : ((t) * body_len))

    /* Soft pink blush ovals */
    {
        float by_bl = body_y + body_h * 0.62f;
        float brx = 3.6f * sc;
        float bry = 2.0f * sc;
        GpSolidFill *bl = NULL;
        if (gp->CreateSolidFill(GP_ARGB(135, 255, 143, 191), &bl) == 0 && bl) {
            float b1x = PEEK_X(0.26f);
            float b2x = PEEK_X(0.74f);
            gp->FillEllipse(g, bl, b1x - brx, by_bl - bry, brx * 2.0f, bry * 2.0f);
            gp->FillEllipse(g, bl, b2x - brx, by_bl - bry, brx * 2.0f, bry * 2.0f);
            gp->DeleteBrush(bl);
        }
    }

    /* Glowing open oval eye (near wall) */
    {
        float ex = PEEK_X(0.30f);
        float ey = body_y + body_h * 0.45f;
        float grx = 4.2f * sc, gry = 5.4f * sc;
        float erx = 2.8f * sc, ery = 3.8f * sc;
        GpSolidFill *gf = NULL;
        if (gp->CreateSolidFill(GP_ARGB(115, 205, 187, 255), &gf) == 0 && gf) {
            gp->FillEllipse(g, gf, ex - grx, ey - gry, grx * 2.0f, gry * 2.0f);
            gp->DeleteBrush(gf);
        }
        GpSolidFill *ef = NULL;
        if (gp->CreateSolidFill(GP_ARGB(255, 242, 234, 255), &ef) == 0 && ef) {
            gp->FillEllipse(g, ef, ex - erx, ey - ery, erx * 2.0f, ery * 2.0f);
            gp->DeleteBrush(ef);
        }
    }

    /* Winking upward arc (outer side) */
    {
        float x0 = PEEK_X(0.60f);
        float x1 = PEEK_X(0.69f);
        float x2 = PEEK_X(0.78f);
        float y0 = body_y + body_h * 0.48f;
        float y1 = y0 - 3.2f * sc;
        float sw = 1.8f * sc;
        if (sw < 1.2f) sw = 1.2f;
        GpPath *arc = NULL;
        if (gp->CreatePath(GP_FILL_ALTERNATE, &arc) == 0 && arc) {
            gp->AddPathLine(arc, x0, y0, x1, y1);
            gp->AddPathLine(arc, x1, y1, x2, y0);
            GpPen *ap = NULL;
            if (gp->CreatePen1(GP_ARGB(255, 242, 234, 255), sw, GP_UNIT_WORLD, &ap) == 0 && ap) {
                gp->SetPenLineCap(ap, GP_LINECAP_ROUND, GP_LINECAP_ROUND, 0);
                gp->SetPenLineJoin(ap, GP_LINEJOIN_ROUND);
                gp->DrawPath(g, ap, arc);
                gp->DeletePen(ap);
            }
            gp->DeletePath(arc);
        }
    }

    /* Cute smile */
    {
        float sx0 = PEEK_X(0.43f);
        float sx1 = PEEK_X(0.50f);
        float sx2 = PEEK_X(0.57f);
        float sy0 = body_y + body_h * 0.56f;
        float sy1 = sy0 + 2.6f * sc;
        float ssw = 1.5f * sc;
        if (ssw < 1.1f) ssw = 1.1f;
        GpPath *sm = NULL;
        if (gp->CreatePath(GP_FILL_ALTERNATE, &sm) == 0 && sm) {
            gp->AddPathLine(sm, sx0, sy0, sx1, sy1);
            gp->AddPathLine(sm, sx1, sy1, sx2, sy0);
            GpPen *sp = NULL;
            if (gp->CreatePen1(GP_ARGB(255, 242, 234, 255), ssw, GP_UNIT_WORLD, &sp) == 0 && sp) {
                gp->SetPenLineCap(sp, GP_LINECAP_ROUND, GP_LINECAP_ROUND, 0);
                gp->SetPenLineJoin(sp, GP_LINEJOIN_ROUND);
                gp->DrawPath(g, sp, sm);
                gp->DeletePen(sp);
            }
            gp->DeletePath(sm);
        }
    }

    /* 4-petal lilac blossom + golden center on outer top corner */
    {
        float fx = PEEK_X(0.76f);
        float fy = body_y + 1.5f * sc;
        float po = 3.2f * sc;
        float pr2 = 2.8f * sc;
        float cr2 = 1.7f * sc;
        GpSolidFill *pf = NULL;
        if (gp->CreateSolidFill(GP_ARGB(255, 244, 236, 255), &pf) == 0 && pf) {
            gp->FillEllipse(g, pf, fx - pr2, fy - po - pr2, pr2 * 2.0f, pr2 * 2.0f);
            gp->FillEllipse(g, pf, fx + po - pr2, fy - pr2, pr2 * 2.0f, pr2 * 2.0f);
            gp->FillEllipse(g, pf, fx - pr2, fy + po - pr2, pr2 * 2.0f, pr2 * 2.0f);
            gp->FillEllipse(g, pf, fx - po - pr2, fy - pr2, pr2 * 2.0f, pr2 * 2.0f);
            gp->DeleteBrush(pf);
        }
        GpSolidFill *cf = NULL;
        if (gp->CreateSolidFill(GP_ARGB(255, 255, 213, 107), &cf) == 0 && cf) {
            gp->FillEllipse(g, cf, fx - cr2, fy - cr2, cr2 * 2.0f, cr2 * 2.0f);
            gp->DeleteBrush(cf);
        }
    }

    /* Subtle muted indicator dot */
    if (is_muted) {
        float mx = PEEK_X(0.84f);
        float my = body_y + body_h - 4.0f * sc;
        float mr = 2.4f * sc;
        GpSolidFill *mf = NULL;
        if (gp->CreateSolidFill(GP_ARGB(235, 255, 107, 129), &mf) == 0 && mf) {
            gp->FillEllipse(g, mf, mx - mr, my - mr, mr * 2.0f, mr * 2.0f);
            gp->DeleteBrush(mf);
        }
    }

    #undef PEEK_X
}

void lila_draw_app_icon(
    const LilaGdipApi *gp,
    GpGraphics *g,
    float x, float y, float w, float h
) {
    float sz = (w < h) ? w : h;
    if (sz < 8.0f) return;
    gp->SetSmoothingMode(g, GP_SMOOTHING_ANTIALIAS);
    gp->SetPixelOffsetMode(g, GP_PIXEL_OFFSET_HIGHQUAL);
    float ox = x + (w - sz) * 0.5f;
    float oy = y + (h - sz) * 0.5f;
    float rad = sz * (112.0f / 512.0f);

    GpPath *bg = lila_make_rounded_rect(gp, ox, oy, sz, sz, rad);
    if (bg) {
        GpRectF rf = { ox, oy, sz, sz };
        GpLineGradient *lg = NULL;
        if (gp->CreateLineBrush(&rf, GP_ARGB(255, 214, 198, 255), GP_ARGB(255, 132, 96, 238),
                                45.0f, FALSE, GP_WRAP_TILE_FLIP_XY, &lg) == 0 && lg) {
            gp->FillPath(g, lg, bg);
            gp->DeleteBrush(lg);
        }
        gp->DeletePath(bg);
    }
    draw_lila_creature_mark(gp, g, ox, oy, sz, 0, 1);
}

void lila_draw_avatar(
    const LilaGdipApi *gp,
    GpGraphics *g,
    float x, float y, float w, float h,
    LilaVisualState state,
    int is_muted,
    float phase,
    int flashing_mute,
    float flash_t
) {
    float sz = (w < h) ? w : h;
    float scale = sz / 48.0f;
    if (scale <= 0.0f) return;

    gp->SetSmoothingMode(g, GP_SMOOTHING_ANTIALIAS);
    gp->SetPixelOffsetMode(g, GP_PIXEL_OFFSET_HIGHQUAL);

    float ox = x + (w - sz) * 0.5f;
    float oy = y + (h - sz) * 0.5f;
    (void)phase;

    /* Clean full-size Lila icon (zero surrounding circles) */
    if (sz >= 56.0f) {
        lila_draw_app_icon(gp, g, ox, oy, sz, sz);
    } else {
        GpARGB rim = (state != LILA_VIS_IDLE) ? with_alpha(210, avatar_accent(state)) : 0;
        draw_lila_creature_mark(gp, g, ox, oy, sz, rim, 0);
    }

    /* 3. Mute badge (#FF5D5D bottom-right circle + white minus bar) */
    if (is_muted || state == LILA_VIS_MUTED) {
        float ff = flashing_mute ? (1.0f + 0.8f * sinf(flash_t * (float)M_PI)) : 1.0f;
        float bsz = 15.5f * scale * ff;
        float bcx = ox + 39.5f * scale;
        float bcy = oy + 39.5f * scale;
        float bx = bcx - bsz * 0.5f;
        float by = bcy - bsz * 0.5f;

        if (flashing_mute) {
            float inf = 3.5f * scale;
            GpSolidFill *fg = NULL;
            if (gp->CreateSolidFill(GP_ARGB(110, 255, 93, 93), &fg) == 0 && fg) {
                gp->FillEllipse(g, fg, bx - inf, by - inf, bsz + inf * 2.0f, bsz + inf * 2.0f);
                gp->DeleteBrush(fg);
            }
        }
        GpSolidFill *bf = NULL;
        if (gp->CreateSolidFill(GP_ARGB(255, 255, 93, 93), &bf) == 0 && bf) {
            gp->FillEllipse(g, bf, bx, by, bsz, bsz);
            gp->DeleteBrush(bf);
        }
        GpPen *bb = NULL;
        if (gp->CreatePen1(GP_ARGB(190, 18, 22, 30), 1.6f * scale, GP_UNIT_WORLD, &bb) == 0 && bb) {
            gp->DrawEllipse(g, bb, bx, by, bsz, bsz);
            gp->DeletePen(bb);
        }
        float half_w = 3.2f * scale * ff;
        float lw = 1.8f * scale * ff;
        if (lw < 1.6f) lw = 1.6f;
        GpPen *mp = NULL;
        if (gp->CreatePen1(GP_ARGB(255, 255, 255, 255), lw, GP_UNIT_WORLD, &mp) == 0 && mp) {
            gp->SetPenLineCap(mp, GP_LINECAP_ROUND, GP_LINECAP_ROUND, 0);
            gp->DrawLine(g, mp, bcx - half_w, bcy, bcx + half_w, bcy);
            gp->DeletePen(mp);
        }
    }
}

/* ------------------------------------------------------------------------- */
/* 5. Exact 5-Bar Voice Equalizer (IslandEqualizerControl.OnPaint 1:1)       */
/* ------------------------------------------------------------------------- */

void lila_draw_equalizer(
    const LilaGdipApi *gp,
    GpGraphics *g,
    float x, float y, float w, float h,
    LilaVisualState state,
    float phase
) {
    if (state != LILA_VIS_LISTENING && state != LILA_VIS_SPEAKING) return;
    gp->SetSmoothingMode(g, GP_SMOOTHING_ANTIALIAS);
    float scale = h / 14.0f;
    if (scale < 1.0f) scale = 1.0f;
    float bw = 2.5f * scale;
    float gap = 2.0f * scale;
    float total_w = 5.0f * bw + 4.0f * gap;
    float start_x = x + (w - total_w) * 0.5f;
    float cy = y + h * 0.5f;
    GpARGB col = (state == LILA_VIS_SPEAKING) ? GP_ARGB(255, 207, 163, 255) : GP_ARGB(255, 165, 188, 255);

    GpSolidFill *br = NULL;
    if (gp->CreateSolidFill(col, &br) != 0 || !br) return;
    for (int i = 0; i < 5; ++i) {
        float wave = 0.5f + 0.5f * sinf((phase + i * 0.14f) * LILA_TAU);
        float bh = (3.2f + 9.8f * wave) * scale;
        float bx = start_x + i * (bw + gap);
        float by = cy - bh * 0.5f;
        float r = (bw < bh) ? bw : bh;
        GpPath *p = lila_make_rounded_rect(gp, bx, by, bw, bh, r * 0.5f);
        if (p) {
            gp->FillPath(g, br, p);
            gp->DeletePath(p);
        }
    }
    gp->DeleteBrush(br);
}

/* ------------------------------------------------------------------------- */
/* 6. Exact Circular Icon Button + Edge Tab (IslandIconButton.OnPaint 1:1)   */
/* ------------------------------------------------------------------------- */

static void draw_vector_icon(const LilaGdipApi *gp, GpGraphics *g, GpPen *pen, GpARGB fill_col, LilaIslandIcon icon) {
    GpSolidFill *dot = NULL;
    switch (icon) {
        case LILA_ICON_SETTINGS:
            gp->DrawEllipse(g, pen, 8.5f, 8.5f, 7.0f, 7.0f);
            for (int i = 0; i < 8; ++i) {
                float a = i * (float)M_PI / 4.0f;
                gp->DrawLine(g, pen, 12.0f + cosf(a) * 6.2f, 12.0f + sinf(a) * 6.2f,
                                     12.0f + cosf(a) * 9.2f, 12.0f + sinf(a) * 9.2f);
            }
            break;
        case LILA_ICON_MORE_HORIZONTAL:
            if (gp->CreateSolidFill(fill_col, &dot) == 0 && dot) {
                gp->FillEllipse(g, dot,  4.2f, 10.2f, 3.6f, 3.6f);
                gp->FillEllipse(g, dot, 10.2f, 10.2f, 3.6f, 3.6f);
                gp->FillEllipse(g, dot, 16.2f, 10.2f, 3.6f, 3.6f);
                gp->DeleteBrush(dot);
            }
            break;
        case LILA_ICON_ARROW_LEFT: {
            GpPointF pts[3] = { {11, 6}, {5, 12}, {11, 18} };
            gp->DrawLine(g, pen, 19, 12, 5, 12);
            gp->DrawLines(g, pen, pts, 3);
            break;
        }
        case LILA_ICON_CHEVRON_LEFT: {
            GpPointF pts[3] = { {15, 5}, {8, 12}, {15, 19} };
            gp->DrawLines(g, pen, pts, 3);
            break;
        }
        case LILA_ICON_CHEVRON_RIGHT: {
            GpPointF pts[3] = { {9, 5}, {16, 12}, {9, 19} };
            gp->DrawLines(g, pen, pts, 3);
            break;
        }
        case LILA_ICON_MICROPHONE: {
            GpPath *mic = lila_make_rounded_rect(gp, 9.0f, 3.0f, 6.0f, 11.0f, 3.0f);
            if (mic) { gp->DrawPath(g, pen, mic); gp->DeletePath(mic); }
            gp->DrawArc(g, pen, 5.0f, 6.0f, 14.0f, 13.0f, 0.0f, 180.0f);
            gp->DrawLine(g, pen, 12.0f, 19.0f, 12.0f, 22.0f);
            break;
        }
        case LILA_ICON_SEND: {
            GpPointF pts[3] = { {6, 11}, {12, 5}, {18, 11} };
            gp->DrawLine(g, pen, 12.0f, 19.0f, 12.0f, 5.0f);
            gp->DrawLines(g, pen, pts, 3);
            break;
        }
        case LILA_ICON_STOP: {
            GpPath *sp = lila_make_rounded_rect(gp, 6.5f, 6.5f, 11.0f, 11.0f, 2.2f);
            if (sp && gp->CreateSolidFill(fill_col, &dot) == 0 && dot) {
                gp->FillPath(g, dot, sp);
                gp->DeleteBrush(dot);
            }
            if (sp) gp->DeletePath(sp);
            break;
        }
        case LILA_ICON_ATTACH:
            gp->DrawArc(g, pen, 7.0f,  3.5f, 10.0f, 10.0f, 180.0f, 180.0f);
            gp->DrawLine(g, pen, 17.0f, 8.5f, 17.0f, 16.0f);
            gp->DrawArc(g, pen, 9.0f, 11.5f,  8.0f,  8.0f,   0.0f, 180.0f);
            gp->DrawLine(g, pen,  9.0f, 15.5f,  9.0f,  7.5f);
            gp->DrawArc(g, pen, 9.0f,  5.5f,  5.0f,  5.0f, 180.0f, 180.0f);
            gp->DrawLine(g, pen, 14.0f,  8.0f, 14.0f, 15.0f);
            break;
        case LILA_ICON_CLOSE:
            gp->DrawLine(g, pen,  6.0f,  6.0f, 18.0f, 18.0f);
            gp->DrawLine(g, pen, 18.0f,  6.0f,  6.0f, 18.0f);
            break;
        case LILA_ICON_SCREEN_HIGHLIGHT: {
            GpPointF c1[3] = { {4, 9}, {4, 4}, {9, 4} };
            GpPointF c2[3] = { {15, 4}, {20, 4}, {20, 9} };
            GpPointF c3[3] = { {20, 15}, {20, 20}, {15, 20} };
            GpPointF c4[3] = { {9, 20}, {4, 20}, {4, 15} };
            gp->DrawLines(g, pen, c1, 3);
            gp->DrawLines(g, pen, c2, 3);
            gp->DrawLines(g, pen, c3, 3);
            gp->DrawLines(g, pen, c4, 3);
            if (gp->CreateSolidFill(fill_col, &dot) == 0 && dot) {
                gp->FillEllipse(g, dot, 10.2f, 10.2f, 3.6f, 3.6f);
                gp->DeleteBrush(dot);
            }
            break;
        }
    }
}

void lila_draw_icon_button(
    const LilaGdipApi *gp,
    GpGraphics *g,
    float x, float y, float w, float h,
    const LilaIconBtnStyle *st
) {
    if (!st || w < 4.0f || h < 4.0f) return;
    gp->SetSmoothingMode(g, GP_SMOOTHING_ANTIALIAS);
    gp->SetPixelOffsetMode(g, GP_PIXEL_OFFSET_HIGHQUAL);

    float min_wh = (w < h) ? w : h;
    float scale = min_wh / 24.0f;
    if (scale < 0.65f) scale = 0.65f;

    /* Shape path */
    GpPath *shape = NULL;
    if (gp->CreatePath(GP_FILL_ALTERNATE, &shape) != 0 || !shape) return;
    float bx = x + 1.0f, by = y + 1.0f, bw = w - 2.0f, bh = h - 2.0f;
    if (st->is_edge_tab) {
        float ds = h / 56.0f;
        if (ds < 1.0f) ds = 1.0f;
        float rad = 14.0f * ds;
        if (rad > bw - 2.0f) rad = bw - 2.0f;
        if (rad < 2.0f) rad = 2.0f;
        if (!st->is_docked_right) {
            gp->AddPathLine(shape, bx, by, bx + bw - rad, by);
            gp->AddPathArc(shape, bx + bw - rad * 2.0f, by, rad * 2.0f, rad * 2.0f, 270.0f, 90.0f);
            gp->AddPathLine(shape, bx + bw, by + rad, bx + bw, by + bh - rad);
            gp->AddPathArc(shape, bx + bw - rad * 2.0f, by + bh - rad * 2.0f, rad * 2.0f, rad * 2.0f, 0.0f, 90.0f);
            gp->AddPathLine(shape, bx + bw - rad, by + bh, bx, by + bh);
            gp->AddPathLine(shape, bx, by + bh, bx, by);
        } else {
            gp->AddPathLine(shape, bx + rad, by, bx + bw, by);
            gp->AddPathLine(shape, bx + bw, by, bx + bw, by + bh);
            gp->AddPathLine(shape, bx + bw, by + bh, bx + rad, by + bh);
            gp->AddPathArc(shape, bx, by + bh - rad * 2.0f, rad * 2.0f, rad * 2.0f, 90.0f, 90.0f);
            gp->AddPathLine(shape, bx, by + bh - rad, bx, by + rad);
            gp->AddPathArc(shape, bx, by, rad * 2.0f, rad * 2.0f, 180.0f, 90.0f);
        }
        gp->ClosePathFigure(shape);
    } else {
        gp->AddPathEllipse(shape, bx, by, bw, bh);
    }

    /* Background fill */
    int active_grad = st->enabled && !st->is_edge_tab &&
        (st->is_primary || st->activity_state == LILA_VIS_LISTENING ||
         st->activity_state == LILA_VIS_SPEAKING || st->activity_state == LILA_VIS_THINKING);
    if (active_grad) {
        GpRectF rf = { x, y, w, h };
        GpLineGradient *lg = NULL;
        GpARGB g1 = g_rt.ready ? g_rt.accent2 : GP_ARGB(255, 124, 156, 255);
        GpARGB g2 = g_rt.ready ? g_rt.accent1 : GP_ARGB(255, 176, 108, 255);
        if (gp->CreateLineBrush(&rf, g1, g2,
                                35.0f, FALSE, GP_WRAP_TILE_FLIP_XY, &lg) == 0 && lg) {
            gp->FillPath(g, lg, shape);
            gp->DeleteBrush(lg);
        }
    } else {
        GpARGB bg;
        if (st->is_edge_tab) {
            uint8_t ea = (uint8_t)((st->is_dimmed && !st->hovered) ? 140 : 235);
            bg = g_rt.ready ? with_alpha(ea, g_rt.surface) : GP_ARGB(ea, 20, 24, 32);
        } else if (!st->enabled) {
            bg = g_rt.ready ? with_alpha(40, g_rt.surface) : GP_ARGB(18, 255, 255, 255);
        } else if (st->is_muted || st->activity_state == LILA_VIS_MUTED || st->activity_state == LILA_VIS_ERROR) {
            bg = GP_ARGB(46, 255, 93, 93);
        } else if (st->activity_state == LILA_VIS_ATTENTION) {
            bg = GP_ARGB(50, 255, 184, 107);
        } else if (st->pressed) {
            bg = g_rt.ready ? with_alpha(230, g_rt.accent1) : GP_ARGB(65, 255, 255, 255);
        } else if (st->hovered) {
            bg = g_rt.ready ? with_alpha(190, g_rt.surface) : GP_ARGB(40, 255, 255, 255);
        } else {
            bg = g_rt.ready ? (g_rt.is_light ? with_alpha(210, g_rt.surface) : with_alpha(75, g_rt.accent1)) : GP_ARGB(20, 255, 255, 255);
        }
        GpSolidFill *sb = NULL;
        if (gp->CreateSolidFill(bg, &sb) == 0 && sb) {
            gp->FillPath(g, sb, shape);
            gp->DeleteBrush(sb);
        }
    }

    /* Border */
    GpARGB bcol = 0;
    if (st->is_edge_tab) {
        if (st->activity_state == LILA_VIS_ATTENTION) bcol = GP_ARGB(180, 255, 184, 107);
        else if (st->activity_state == LILA_VIS_LISTENING) bcol = GP_ARGB(180, 124, 156, 255);
        else if (st->activity_state == LILA_VIS_SPEAKING || st->activity_state == LILA_VIS_THINKING)
            bcol = GP_ARGB(180, 176, 108, 255);
        else bcol = g_rt.ready ? with_alpha(120, g_rt.accent3) : GP_ARGB(60, 255, 255, 255);
    } else {
        if (st->activity_state == LILA_VIS_ATTENTION) bcol = GP_ARGB(180, 255, 184, 107);
        else if (st->is_muted || st->activity_state == LILA_VIS_MUTED || st->activity_state == LILA_VIS_ERROR)
            bcol = GP_ARGB(170, 255, 93, 93);
        else if (!st->is_primary) bcol = g_rt.ready ? with_alpha(95, g_rt.accent3) : GP_ARGB(38, 255, 255, 255);
    }
    if (bcol != 0) {
        float penw = scale * 0.7f;
        if (penw < 1.0f) penw = 1.0f;
        GpPen *bp = NULL;
        if (gp->CreatePen1(bcol, penw, GP_UNIT_WORLD, &bp) == 0 && bp) {
            gp->DrawPath(g, bp, shape);
            gp->DeletePen(bp);
        }
    }
    gp->DeletePath(shape);

    uint8_t alpha = (uint8_t)((st->is_edge_tab && st->is_dimmed && !st->hovered) ? 135 : (st->enabled ? 245 : 105));
    GpARGB icon_col = (!st->is_edge_tab && (st->is_muted || st->activity_state == LILA_VIS_MUTED))
        ? GP_ARGB(alpha, 255, 142, 142)
        : (active_grad ? GP_ARGB(alpha, 255, 255, 255) : (g_rt.ready ? with_alpha(alpha, g_rt.text_col) : GP_ARGB(alpha, 255, 255, 255)));

    if (st->is_edge_tab) {
        float ds = h / 56.0f;
        if (ds < 1.0f) ds = 1.0f;
        if (st->is_muted || st->activity_state == LILA_VIS_MUTED) {
            float dsz = 7.0f * ds;
            float dx = x + (w - dsz) * 0.5f, dy = y + 7.0f * ds;
            GpSolidFill *gb = NULL, *db = NULL;
            if (gp->CreateSolidFill(GP_ARGB(100, 255, 93, 93), &gb) == 0 && gb) {
                gp->FillEllipse(g, gb, dx - 2.5f * ds, dy - 2.5f * ds, dsz + 5.0f * ds, dsz + 5.0f * ds);
                gp->DeleteBrush(gb);
            }
            if (gp->CreateSolidFill(GP_ARGB(255, 255, 93, 93), &db) == 0 && db) {
                gp->FillEllipse(g, db, dx, dy, dsz, dsz);
                gp->DeleteBrush(db);
            }
        }
        float csz = 13.0f * ds;
        if (csz > w * 0.62f) csz = w * 0.62f;
        UINT saved = 0;
        gp->SaveGraphics(g, &saved);
        gp->TranslateTransform(g, x + (w - csz) * 0.5f, y + (h - csz) * 0.5f, GP_MATRIX_PREPEND);
        gp->ScaleTransform(g, csz / 24.0f, csz / 24.0f, GP_MATRIX_PREPEND);
        GpPen *cp = NULL;
        if (gp->CreatePen1(icon_col, 2.2f, GP_UNIT_WORLD, &cp) == 0 && cp) {
            gp->SetPenLineCap(cp, GP_LINECAP_ROUND, GP_LINECAP_ROUND, 0);
            gp->SetPenLineJoin(cp, GP_LINEJOIN_ROUND);
            draw_vector_icon(gp, g, cp, icon_col, st->icon);
            gp->DeletePen(cp);
        }
        gp->RestoreGraphics(g, saved);

        if (st->activity_state == LILA_VIS_LISTENING || st->activity_state == LILA_VIS_SPEAKING) {
            GpARGB bc = (st->activity_state == LILA_VIS_SPEAKING) ? GP_ARGB(255, 207, 163, 255) : GP_ARGB(255, 165, 188, 255);
            GpSolidFill *bb = NULL;
            if (gp->CreateSolidFill(bc, &bb) == 0 && bb) {
                float mw = 2.0f * ds, mg = 2.0f * ds;
                float sx = x + (w - (3.0f * mw + 2.0f * mg)) * 0.5f;
                float by2 = y + h - 6.0f * ds;
                for (int i = 0; i < 3; ++i) {
                    float wv = 0.5f + 0.5f * sinf((st->tab_phase + i * 0.22f) * LILA_TAU);
                    float mh = (3.0f + 6.0f * wv) * ds;
                    gp->FillRectangle(g, bb, sx + i * (mw + mg), by2 - mh, mw, mh);
                }
                gp->DeleteBrush(bb);
            }
        }
        return;
    }

    float isz = 16.5f * scale;
    UINT saved = 0;
    gp->SaveGraphics(g, &saved);
    gp->TranslateTransform(g, x + (w - isz) * 0.5f, y + (h - isz) * 0.5f, GP_MATRIX_PREPEND);
    gp->ScaleTransform(g, isz / 24.0f, isz / 24.0f, GP_MATRIX_PREPEND);
    GpPen *ip = NULL;
    if (gp->CreatePen1(icon_col, 2.0f, GP_UNIT_WORLD, &ip) == 0 && ip) {
        gp->SetPenLineCap(ip, GP_LINECAP_ROUND, GP_LINECAP_ROUND, 0);
        gp->SetPenLineJoin(ip, GP_LINEJOIN_ROUND);
        draw_vector_icon(gp, g, ip, icon_col, st->icon);
        gp->DeletePen(ip);
    }
    if (st->is_muted && st->icon == LILA_ICON_MICROPHONE) {
        GpPen *mp = NULL;
        if (gp->CreatePen1(GP_ARGB(255, 255, 93, 93), 2.1f, GP_UNIT_WORLD, &mp) == 0 && mp) {
            gp->SetPenLineCap(mp, GP_LINECAP_ROUND, GP_LINECAP_ROUND, 0);
            gp->DrawLine(g, mp, 4.0f, 4.0f, 20.0f, 20.0f);
            gp->DeletePen(mp);
        }
    }
    gp->RestoreGraphics(g, saved);
}

/* ------------------------------------------------------------------------- */
/* 7. Exact Composer Input Pill (MainForm.PaintInputPill 1:1)                */
/* ------------------------------------------------------------------------- */

void lila_draw_input_pill(
    const LilaGdipApi *gp,
    GpGraphics *g,
    float x, float y, float w, float h,
    float dpi_scale,
    int focused
) {
    if (w < 4.0f || h < 4.0f) return;
    gp->SetSmoothingMode(g, GP_SMOOTHING_ANTIALIAS);
    GpARGB border = focused ? GP_ARGB(185, 124, 156, 255) : GP_ARGB(52, 255, 255, 255);
    float bw = dpi_scale;
    if (bw < 1.0f) bw = 1.0f;
    lila_fill_rounded_box(gp, g, x + 0.5f, y + 0.5f, w - 1.0f, h - 1.0f, 17.0f * dpi_scale,
                          GP_ARGB(255, 20, 24, 34), border, bw);
}

/* ------------------------------------------------------------------------- */
/* 8. Exact Bottom-Center Dynamic Island Pill (LilaScreenOverlayForm 1:1)    */
/* ------------------------------------------------------------------------- */

void lila_draw_dynamic_island_pill(
    const LilaGdipApi *gp,
    GpGraphics *g,
    float x, float y, float w, float h,
    float dpi_scale,
    LilaVisualState state,
    int is_idle_chip,
    float anim_phase
) {
    if (w < 20.0f || h < 20.0f) return;
    gp->SetSmoothingMode(g, GP_SMOOTHING_ANTIALIAS);
    gp->SetPixelOffsetMode(g, GP_PIXEL_OFFSET_HIGHQUAL);

    GpARGB accent = avatar_accent(state);
    float px = x + 1.0f;
    float py = y + 1.0f;
    float pw = w - 2.0f;
    float ph = h - 2.0f;
    float radius = ph * 0.5f;

    /* 1. Crisp opaque dark glass pill fill (#141820) + top 50% specular sheen (no outer box halo) */
    GpPath *path = lila_make_rounded_rect(gp, px, py, pw, ph, radius);
    if (!path) return;
    GpSolidFill *fill = NULL;
    GpARGB pill_fill = g_rt.ready ? g_rt.bg : GP_ARGB(255, 20, 24, 32);
    if (gp->CreateSolidFill(pill_fill, &fill) == 0 && fill) {
        gp->FillPath(g, fill, path);
        gp->DeleteBrush(fill);
    }

    GpRectF sheen_rf = { px, py, pw, ph * 0.5f };
    GpLineGradient *sheen = NULL;
    GpARGB sheen_top = g_rt.ready ? with_alpha(38, g_rt.accent2) : GP_ARGB(28, 255, 255, 255);
    if (gp->CreateLineBrush(&sheen_rf, sheen_top, GP_ARGB(0, 255, 255, 255),
                            90.0f, FALSE, GP_WRAP_TILE_FLIP_XY, &sheen) == 0 && sheen) {
        gp->SetClipPath(g, path, GP_COMBINE_REPLACE);
        gp->FillRectangle(g, sheen, px, py, pw, ph * 0.5f);
        gp->ResetClip(g);
        gp->DeleteBrush(sheen);
    }

    /* 2. 35-deg accent -> palette border cleanly hugging the capsule */
    GpRectF pill_rf = { px, py, pw, ph };
    GpLineGradient *bord = NULL;
    GpARGB b2 = g_rt.ready ? with_alpha(135, g_rt.accent3) : GP_ARGB(65, 255, 255, 255);
    if (gp->CreateLineBrush(&pill_rf, accent, b2,
                            35.0f, FALSE, GP_WRAP_TILE_FLIP_XY, &bord) == 0 && bord) {
        float bw = 1.4f * dpi_scale;
        if (bw < 1.3f) bw = 1.3f;
        GpPen *pen = NULL;
        if (gp->CreatePen2(bord, bw, GP_UNIT_WORLD, &pen) == 0 && pen) {
            gp->DrawPath(g, pen, path);
            gp->DeletePen(pen);
        }
        gp->DeleteBrush(bord);
    }
    gp->DeletePath(path);

    /* 4. Left compact orb (22x22 inside 34px Floating Glass pill) */
    float ava_sz = 22.0f * dpi_scale;
    if (ava_sz > ph - 6.0f) ava_sz = ph - 6.0f;
    float ax = x + 6.0f * dpi_scale;
    float ay = y + (h - ava_sz) * 0.5f;
    lila_draw_avatar(gp, g, ax, ay, ava_sz, ava_sz, state, (state == LILA_VIS_MUTED), anim_phase, 0, 0.0f);

    /* 5. Right state indicator ring when active (matches Quiet Glass / Floating Glass .dyn .stp) */
    if (!is_idle_chip) {
        float rsz = 12.0f * dpi_scale;
        float rx = (x + w) - 10.0f * dpi_scale - rsz;
        float ry = y + (h - rsz) * 0.5f;
        GpPen *rp = NULL;
        if (gp->CreatePen1(accent, 1.6f * dpi_scale, GP_UNIT_WORLD, &rp) == 0 && rp) {
            gp->DrawEllipse(g, rp, rx, ry, rsz, rsz);
            gp->DeletePen(rp);
        }
        GpSolidFill *rb = NULL;
        if (gp->CreateSolidFill(accent, &rb) == 0 && rb) {
            float ins = 3.5f * dpi_scale;
            gp->FillEllipse(g, rb, rx + ins, ry + ins, rsz - ins * 2.0f, rsz - ins * 2.0f);
            gp->DeleteBrush(rb);
        }
    }
}

#endif /* _WIN32 */
