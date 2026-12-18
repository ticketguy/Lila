/*
 * lila_island_render.h — Pixel-for-Pixel Pure C11 GDI+ Renderer for Lila Island
 *
 * Exact 1:1 visual port of:
 *   - MainForm.PaintIslandSurface / PaintInputPill / PaintApprovalBorder / Bubbles
 *   - IslandAvatarControl (obsidian orb, 4 orbiting plasma blobs, 64-pt organic wave ring,
 *     outer orbital track, 14-dot Thinking comet trail, #FF5D5D mute badge + flash)
 *   - IslandEqualizerControl (5-bar Listening #A5BCFF / Speaking #CFA3FF equalizer)
 *   - IslandIconButton (all 11 vector icons + 22x56 tucked edge tab with mini 3-bar EQ)
 */

#ifndef LILA_ISLAND_RENDER_H
#define LILA_ISLAND_RENDER_H

#ifdef _WIN32

#include "lila_gdip.h"

typedef enum {
    LILA_VIS_IDLE         = 0,
    LILA_VIS_LISTENING    = 1,
    LILA_VIS_SPEAKING     = 2,
    LILA_VIS_ATTENTION    = 3,
    LILA_VIS_THINKING     = 4,
    LILA_VIS_INTERRUPTED  = 5,
    LILA_VIS_MUTED        = 6,
    LILA_VIS_ERROR        = 7,
    LILA_VIS_DISCONNECTED = 8
} LilaVisualState;

typedef enum {
    LILA_ICON_SETTINGS = 0,
    LILA_ICON_MORE_HORIZONTAL,
    LILA_ICON_ARROW_LEFT,
    LILA_ICON_CHEVRON_LEFT,
    LILA_ICON_CHEVRON_RIGHT,
    LILA_ICON_MICROPHONE,
    LILA_ICON_SEND,
    LILA_ICON_STOP,
    LILA_ICON_ATTACH,
    LILA_ICON_CLOSE,
    LILA_ICON_SCREEN_HIGHLIGHT
} LilaIslandIcon;

typedef struct {
    LilaIslandIcon  icon;
    int             is_muted;
    int             is_primary;
    int             is_edge_tab;
    int             is_docked_right;
    int             is_dimmed;
    int             enabled;
    int             hovered;
    int             pressed;
    float           tab_phase;
    LilaVisualState activity_state;
} LilaIconBtnStyle;

/* Create rounded rectangle GraphicsPath (caller frees with gp->DeletePath) */
GpPath *lila_make_rounded_rect(const LilaGdipApi *gp, float x, float y, float w, float h, float radius);

/* Create exact smooth rounded HRGN using GDI+ (same as UpdateIslandRegion) */
HRGN lila_make_rounded_hrgn(const LilaGdipApi *gp, HDC hdc, int w, int h, float radius);

/* 1. Exact frosted-glass Island surface with directional breathing wash, top sheen, inner rim, border */
void lila_draw_island_surface(
    const LilaGdipApi *gp,
    GpGraphics *g,
    int w, int h,
    float dpi_scale,
    int expanded,
    int tucked,
    LilaVisualState visual_state,
    float wash_phase
);

/* 2. Exact animated Plasma Orb Avatar (IslandAvatarControl.OnPaint 1:1) */
void lila_draw_avatar(
    const LilaGdipApi *gp,
    GpGraphics *g,
    float x, float y, float w, float h,
    LilaVisualState state,
    int is_muted,
    float phase,
    int flashing_mute,
    float flash_t
);

/* 3. Exact 5-bar voice equalizer (IslandEqualizerControl.OnPaint 1:1) */
void lila_draw_equalizer(
    const LilaGdipApi *gp,
    GpGraphics *g,
    float x, float y, float w, float h,
    LilaVisualState state,
    float phase
);

/* 4. Exact circular icon button OR 22x56 tucked edge tab (IslandIconButton.OnPaint 1:1) */
void lila_draw_icon_button(
    const LilaGdipApi *gp,
    GpGraphics *g,
    float x, float y, float w, float h,
    const LilaIconBtnStyle *st
);

/* 5. Exact composer input pill (#141822 + focus glow border) */
void lila_draw_input_pill(
    const LilaGdipApi *gp,
    GpGraphics *g,
    float x, float y, float w, float h,
    float dpi_scale,
    int focused
);

/* 6. Exact rounded bubble / panel fill + optional border */
void lila_fill_rounded_box(
    const LilaGdipApi *gp,
    GpGraphics *g,
    float x, float y, float w, float h,
    float radius,
    GpARGB fill_argb,
    GpARGB border_argb,
    float border_w
);

/* 7. Exact Bottom-Center Dynamic Island Pill (LilaScreenOverlayForm.DrawPill 1:1) */
void lila_draw_dynamic_island_pill(
    const LilaGdipApi *gp,
    GpGraphics *g,
    float x, float y, float w, float h,
    float dpi_scale,
    LilaVisualState state,
    int is_idle_chip,
    float anim_phase
);

void lila_draw_app_icon(
    const LilaGdipApi *gp,
    GpGraphics *g,
    float x, float y, float w, float h
);

void lila_render_set_theme(
    int is_light,
    GpARGB bg,
    GpARGB surface,
    GpARGB accent1,
    GpARGB accent2,
    GpARGB accent3,
    GpARGB text_col
);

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
);

#endif /* _WIN32 */
#endif /* LILA_ISLAND_RENDER_H */
