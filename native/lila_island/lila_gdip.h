/*
 * lila_gdip.h — Pure C11 Dynamic Loader for Windows Native GDI+ Flat API & DWM Glass
 *
 * Zero C++ headers, zero external libraries: dynamically binds `gdiplus.dll`,
 * `dwmapi.dll`, and `SetWindowCompositionAttribute` from `user32.dll` (built into
 * every Windows 10/11 system) so pure C11 renders the exact same anti-aliased
 * GraphicsPath, PathGradientBrush, LinearGradientBrush, and frosted glass blur
 * as Lila.Desktop.
 */

#ifndef LILA_GDIP_H
#define LILA_GDIP_H

#ifdef _WIN32

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>

typedef uint32_t GpARGB;
typedef int      GpStatus;
typedef void     GpGraphics;
typedef void     GpBrush;
typedef void     GpSolidFill;
typedef void     GpLineGradient;
typedef void     GpPathGradient;
typedef void     GpPen;
typedef void     GpPath;
typedef void     GpRegion;
typedef void     GpImage;

typedef struct { float X, Y; } GpPointF;
typedef struct { float X, Y, Width, Height; } GpRectF;
typedef struct { int X, Y, Width, Height; } GpRect;

typedef struct {
    UINT32 GdiplusVersion;
    void  *DebugEventCallback;
    BOOL   SuppressBackgroundThread;
    BOOL   SuppressExternalCodecs;
} GdiplusStartupInput;

#define GP_ARGB(a, r, g, b) \
    ((((GpARGB)(uint8_t)(a)) << 24) | (((GpARGB)(uint8_t)(r)) << 16) | \
     (((GpARGB)(uint8_t)(g)) << 8)  |  ((GpARGB)(uint8_t)(b)))

/* GDI+ Enums */
#define GP_SMOOTHING_ANTIALIAS     4
#define GP_PIXEL_OFFSET_HIGHQUAL   2
#define GP_FILL_ALTERNATE          0
#define GP_WRAP_TILE_FLIP_XY       3
#define GP_LINECAP_ROUND           2
#define GP_LINEJOIN_ROUND          2
#define GP_UNIT_WORLD              0
#define GP_COMBINE_REPLACE         0
#define GP_MATRIX_PREPEND          0

typedef GpStatus (WINAPI *pfn_GdiplusStartup)(ULONG_PTR *, const GdiplusStartupInput *, void *);
typedef void     (WINAPI *pfn_GdiplusShutdown)(ULONG_PTR);
typedef GpStatus (WINAPI *pfn_GdipCreateFromHDC)(HDC, GpGraphics **);
typedef GpStatus (WINAPI *pfn_GdipDeleteGraphics)(GpGraphics *);
typedef GpStatus (WINAPI *pfn_GdipGraphicsClear)(GpGraphics *, GpARGB);
typedef GpStatus (WINAPI *pfn_GdipSetSmoothingMode)(GpGraphics *, int);
typedef GpStatus (WINAPI *pfn_GdipSetPixelOffsetMode)(GpGraphics *, int);
typedef GpStatus (WINAPI *pfn_GdipSaveGraphics)(GpGraphics *, UINT *);
typedef GpStatus (WINAPI *pfn_GdipRestoreGraphics)(GpGraphics *, UINT);
typedef GpStatus (WINAPI *pfn_GdipSetClipPath)(GpGraphics *, GpPath *, int);
typedef GpStatus (WINAPI *pfn_GdipResetClip)(GpGraphics *);
typedef GpStatus (WINAPI *pfn_GdipTranslateWorldTransform)(GpGraphics *, float, float, int);
typedef GpStatus (WINAPI *pfn_GdipScaleWorldTransform)(GpGraphics *, float, float, int);
typedef GpStatus (WINAPI *pfn_GdipResetWorldTransform)(GpGraphics *);

typedef GpStatus (WINAPI *pfn_GdipCreatePath)(int, GpPath **);
typedef GpStatus (WINAPI *pfn_GdipDeletePath)(GpPath *);
typedef GpStatus (WINAPI *pfn_GdipAddPathArc)(GpPath *, float, float, float, float, float, float);
typedef GpStatus (WINAPI *pfn_GdipAddPathLine)(GpPath *, float, float, float, float);
typedef GpStatus (WINAPI *pfn_GdipAddPathEllipse)(GpPath *, float, float, float, float);
typedef GpStatus (WINAPI *pfn_GdipAddPathRectangle)(GpPath *, float, float, float, float);
typedef GpStatus (WINAPI *pfn_GdipClosePathFigure)(GpPath *);

typedef GpStatus (WINAPI *pfn_GdipCreateSolidFill)(GpARGB, GpSolidFill **);
typedef GpStatus (WINAPI *pfn_GdipCreateLineBrushFromRectWithAngle)(const GpRectF *, GpARGB, GpARGB, float, BOOL, int, GpLineGradient **);
typedef GpStatus (WINAPI *pfn_GdipCreatePathGradientFromPath)(const GpPath *, GpPathGradient **);
typedef GpStatus (WINAPI *pfn_GdipSetPathGradientCenterPoint)(GpPathGradient *, const GpPointF *);
typedef GpStatus (WINAPI *pfn_GdipSetPathGradientCenterColor)(GpPathGradient *, GpARGB);
typedef GpStatus (WINAPI *pfn_GdipSetPathGradientSurroundColorsWithCount)(GpPathGradient *, const GpARGB *, int *);
typedef GpStatus (WINAPI *pfn_GdipDeleteBrush)(GpBrush *);

typedef GpStatus (WINAPI *pfn_GdipCreatePen1)(GpARGB, float, int, GpPen **);
typedef GpStatus (WINAPI *pfn_GdipCreatePen2)(GpBrush *, float, int, GpPen **);
typedef GpStatus (WINAPI *pfn_GdipSetPenLineCap197819)(GpPen *, int, int, int);
typedef GpStatus (WINAPI *pfn_GdipSetPenLineJoin)(GpPen *, int);
typedef GpStatus (WINAPI *pfn_GdipDeletePen)(GpPen *);

typedef GpStatus (WINAPI *pfn_GdipFillPath)(GpGraphics *, GpBrush *, GpPath *);
typedef GpStatus (WINAPI *pfn_GdipDrawPath)(GpGraphics *, GpPen *, GpPath *);
typedef GpStatus (WINAPI *pfn_GdipFillEllipse)(GpGraphics *, GpBrush *, float, float, float, float);
typedef GpStatus (WINAPI *pfn_GdipDrawEllipse)(GpGraphics *, GpPen *, float, float, float, float);
typedef GpStatus (WINAPI *pfn_GdipFillRectangle)(GpGraphics *, GpBrush *, float, float, float, float);
typedef GpStatus (WINAPI *pfn_GdipDrawLine)(GpGraphics *, GpPen *, float, float, float, float);
typedef GpStatus (WINAPI *pfn_GdipDrawLines)(GpGraphics *, GpPen *, const GpPointF *, int);
typedef GpStatus (WINAPI *pfn_GdipDrawArc)(GpGraphics *, GpPen *, float, float, float, float, float, float);
typedef GpStatus (WINAPI *pfn_GdipDrawClosedCurve2)(GpGraphics *, GpPen *, const GpPointF *, int, float);

typedef GpStatus (WINAPI *pfn_GdipCreateRegionPath)(GpPath *, GpRegion **);
typedef GpStatus (WINAPI *pfn_GdipGetRegionHRgn)(GpRegion *, GpGraphics *, HRGN *);
typedef GpStatus (WINAPI *pfn_GdipDeleteRegion)(GpRegion *);
typedef GpStatus (WINAPI *pfn_GdipCreateBitmapFromHBITMAP)(HBITMAP, HPALETTE, GpImage **);
typedef GpStatus (WINAPI *pfn_GdipLoadImageFromStream)(void *, GpImage **);
typedef GpStatus (WINAPI *pfn_GdipDrawImageRect)(GpGraphics *, GpImage *, float, float, float, float);
typedef GpStatus (WINAPI *pfn_GdipSetInterpolationMode)(GpGraphics *, int);
typedef GpStatus (WINAPI *pfn_GdipSaveImageToFile)(GpImage *, const WCHAR *, const GUID *, const void *);
typedef GpStatus (WINAPI *pfn_GdipDisposeImage)(GpImage *);

typedef struct LilaGdipApi {
    HMODULE   dll;
    ULONG_PTR token;
    int       ready;

    pfn_GdiplusStartup                             Startup;
    pfn_GdiplusShutdown                            Shutdown;
    pfn_GdipCreateFromHDC                          CreateFromHDC;
    pfn_GdipDeleteGraphics                         DeleteGraphics;
    pfn_GdipGraphicsClear                          GraphicsClear;
    pfn_GdipSetSmoothingMode                       SetSmoothingMode;
    pfn_GdipSetPixelOffsetMode                     SetPixelOffsetMode;
    pfn_GdipSaveGraphics                           SaveGraphics;
    pfn_GdipRestoreGraphics                        RestoreGraphics;
    pfn_GdipSetClipPath                            SetClipPath;
    pfn_GdipResetClip                              ResetClip;
    pfn_GdipTranslateWorldTransform                TranslateTransform;
    pfn_GdipScaleWorldTransform                    ScaleTransform;
    pfn_GdipResetWorldTransform                    ResetTransform;

    pfn_GdipCreatePath                             CreatePath;
    pfn_GdipDeletePath                             DeletePath;
    pfn_GdipAddPathArc                             AddPathArc;
    pfn_GdipAddPathLine                            AddPathLine;
    pfn_GdipAddPathEllipse                         AddPathEllipse;
    pfn_GdipAddPathRectangle                       AddPathRectangle;
    pfn_GdipClosePathFigure                        ClosePathFigure;

    pfn_GdipCreateSolidFill                        CreateSolidFill;
    pfn_GdipCreateLineBrushFromRectWithAngle       CreateLineBrush;
    pfn_GdipCreatePathGradientFromPath             CreatePathGradient;
    pfn_GdipSetPathGradientCenterPoint             SetPathGradCenter;
    pfn_GdipSetPathGradientCenterColor             SetPathGradCenterColor;
    pfn_GdipSetPathGradientSurroundColorsWithCount SetPathGradSurround;
    pfn_GdipDeleteBrush                            DeleteBrush;

    pfn_GdipCreatePen1                             CreatePen1;
    pfn_GdipCreatePen2                             CreatePen2;
    pfn_GdipSetPenLineCap197819                    SetPenLineCap;
    pfn_GdipSetPenLineJoin                         SetPenLineJoin;
    pfn_GdipDeletePen                              DeletePen;

    pfn_GdipFillPath                               FillPath;
    pfn_GdipDrawPath                               DrawPath;
    pfn_GdipFillEllipse                            FillEllipse;
    pfn_GdipDrawEllipse                            DrawEllipse;
    pfn_GdipFillRectangle                          FillRectangle;
    pfn_GdipDrawLine                               DrawLine;
    pfn_GdipDrawLines                              DrawLines;
    pfn_GdipDrawArc                                DrawArc;
    pfn_GdipDrawClosedCurve2                       DrawClosedCurve2;

    pfn_GdipCreateRegionPath                       CreateRegionPath;
    pfn_GdipGetRegionHRgn                          GetRegionHRgn;
    pfn_GdipDeleteRegion                           DeleteRegion;
    pfn_GdipCreateBitmapFromHBITMAP                CreateBitmapFromHBITMAP;
    pfn_GdipLoadImageFromStream                    LoadImageFromStream;
    pfn_GdipDrawImageRect                          DrawImageRect;
    pfn_GdipSetInterpolationMode                   SetInterpolationMode;
    pfn_GdipSaveImageToFile                        SaveImageToFile;
    pfn_GdipDisposeImage                           DisposeImage;
} LilaGdipApi;

int  lila_gdip_init(LilaGdipApi *gp);
void lila_gdip_shutdown(LilaGdipApi *gp);

/* DWM Glass Backdrop matching IslandNativeWindow.ApplyGlassBackdrop exactly */
int  lila_win_apply_glass_backdrop(HWND hwnd);
void lila_win_place_directly_behind(HWND behind, HWND front);

#endif /* _WIN32 */
#endif /* LILA_GDIP_H */
