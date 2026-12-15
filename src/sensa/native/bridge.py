"""ctypes bridge to optional C11 `libsensa_native.so`."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

import numpy as np

_LIB: Optional[ctypes.CDLL] = None
_LOAD_ATTEMPTED: bool = False


def _find_library_path() -> Optional[Path]:
    env_path = os.environ.get("SENSA_NATIVE_LIB", "").strip()
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
        return None
    candidate = Path(__file__).resolve().parent / "libsensa_native.so"
    if candidate.is_file():
        return candidate
    return None


def _load_library() -> Optional[ctypes.CDLL]:
    global _LIB, _LOAD_ATTEMPTED
    if os.environ.get("SENSA_DISABLE_NATIVE", "").strip() in {"1", "true", "yes"}:
        return None
    if _LOAD_ATTEMPTED:
        return _LIB
    _LOAD_ATTEMPTED = True
    path = _find_library_path()
    if path is None:
        return None
    try:
        lib = ctypes.CDLL(str(path))
        lib.sensa_connected_boxes.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
        ]
        lib.sensa_connected_boxes.restype = ctypes.c_int

        lib.sensa_motion_boxes_3frame.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
        ]
        lib.sensa_motion_boxes_3frame.restype = ctypes.c_int

        lib.sensa_extract_appearance.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
        lib.sensa_extract_appearance.restype = ctypes.c_int

        lib.sensa_linear_sum_assignment.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.sensa_linear_sum_assignment.restype = ctypes.c_int

        lib.sensa_yolox_decode_nms.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
        ]
        lib.sensa_yolox_decode_nms.restype = ctypes.c_int

        lib.sensa_spectral_denoise_c11.argtypes = [
            ctypes.POINTER(ctypes.c_int16),
            ctypes.POINTER(ctypes.c_int16),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.sensa_spectral_denoise_c11.restype = ctypes.c_int

        lib.sensa_rnnoise_enhance_c11.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int16),
            ctypes.POINTER(ctypes.c_int16),
            ctypes.c_int,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.sensa_rnnoise_enhance_c11.restype = ctypes.c_int

        lib.sensa_bg_subtract_boxes.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
        ]
        lib.sensa_bg_subtract_boxes.restype = ctypes.c_int
        _LIB = lib
    except OSError:
        _LIB = None
    return _LIB


def is_native_available() -> bool:
    """Return True when C11 shared library is loaded and active."""
    return _load_library() is not None


def native_connected_boxes(
    mask: np.ndarray,
    *,
    min_pixels: int = 1,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    max_boxes: int = 512,
) -> Optional[list[tuple[int, int, int, int]]]:
    lib = _load_library()
    if lib is None or mask.ndim != 2:
        return None
    h, w = int(mask.shape[0]), int(mask.shape[1])
    if h <= 0 or w <= 0:
        return []
    m = np.ascontiguousarray(mask != 0, dtype=np.uint8)
    out = np.empty((max_boxes, 4), dtype=np.int32)
    n = lib.sensa_connected_boxes(
        m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        h,
        w,
        int(min_pixels),
        float(scale_x),
        float(scale_y),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(max_boxes),
    )
    if n < 0:
        return None
    return [(int(out[i, 0]), int(out[i, 1]), int(out[i, 2]), int(out[i, 3])) for i in range(n)]


def native_motion_boxes_3frame(
    rgb_a: np.ndarray,
    rgb_b: np.ndarray,
    rgb_c: Optional[np.ndarray],
    *,
    dx_ab: int = 0,
    dy_ab: int = 0,
    dx_cb: int = 0,
    dy_cb: int = 0,
    diff_threshold: int = 25,
    min_cells: int = 2,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    max_boxes: int = 256,
) -> Optional[list[tuple[int, int, int, int]]]:
    lib = _load_library()
    if lib is None or rgb_a.ndim != 3 or rgb_b.shape != rgb_a.shape:
        return None
    h, w, c = int(rgb_a.shape[0]), int(rgb_a.shape[1]), int(rgb_a.shape[2])
    if c != 3:
        return None
    a_u8 = np.ascontiguousarray(rgb_a, dtype=np.uint8)
    b_u8 = np.ascontiguousarray(rgb_b, dtype=np.uint8)
    c_ptr = ctypes.POINTER(ctypes.c_uint8)()
    c_u8 = None
    if rgb_c is not None:
        if rgb_c.shape != rgb_a.shape:
            return None
        c_u8 = np.ascontiguousarray(rgb_c, dtype=np.uint8)
        c_ptr = c_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    out = np.empty((max_boxes, 4), dtype=np.int32)
    n = lib.sensa_motion_boxes_3frame(
        a_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        b_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        c_ptr,
        h,
        w,
        int(dx_ab),
        int(dy_ab),
        int(dx_cb),
        int(dy_cb),
        int(diff_threshold),
        int(min_cells),
        float(scale_x),
        float(scale_y),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(max_boxes),
    )
    if n < 0:
        return None
    return [(int(out[i, 0]), int(out[i, 1]), int(out[i, 2]), int(out[i, 3])) for i in range(n)]


def native_extract_appearance(
    rgb_arr: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    *,
    orig_bbox_w: int,
    orig_bbox_h: int,
) -> Optional[np.ndarray]:
    lib = _load_library()
    if lib is None or rgb_arr.ndim != 3 or rgb_arr.shape[2] != 3:
        return None
    h, w, _ = int(rgb_arr.shape[0]), int(rgb_arr.shape[1]), int(rgb_arr.shape[2])
    u8 = np.ascontiguousarray(rgb_arr, dtype=np.uint8)
    feat = np.empty(67, dtype=np.float32)
    rc = lib.sensa_extract_appearance(
        u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        h,
        w,
        int(x1),
        int(y1),
        int(x2),
        int(y2),
        int(orig_bbox_w),
        int(orig_bbox_h),
        feat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        67,
    )
    if rc != 0:
        return None
    return feat


def native_linear_sum_assignment(cost_matrix: np.ndarray) -> Optional[list[tuple[int, int]]]:
    lib = _load_library()
    if lib is None or cost_matrix.ndim != 2:
        return None
    n_rows, n_cols = int(cost_matrix.shape[0]), int(cost_matrix.shape[1])
    if n_rows == 0 or n_cols == 0:
        return []
    cm = np.ascontiguousarray(cost_matrix, dtype=np.float64)
    k = min(n_rows, n_cols)
    out_r = np.empty(k, dtype=np.int32)
    out_c = np.empty(k, dtype=np.int32)
    n = lib.sensa_linear_sum_assignment(
        cm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n_rows,
        n_cols,
        out_r.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    if n < 0:
        return None
    return [(int(out_r[i]), int(out_c[i])) for i in range(n)]


def native_yolox_decode_nms(
    preds: np.ndarray,
    input_h: int,
    input_w: int,
    ratio: float,
    orig_w: int,
    orig_h: int,
    conf_threshold: float,
    nms_iou: float,
    max_det: int,
) -> Optional[list[tuple[int, int, int, int, float, int]]]:
    lib = _load_library()
    if lib is None or preds.ndim != 2:
        return None
    num_preds, num_cols = int(preds.shape[0]), int(preds.shape[1])
    if max_det <= 0:
        return []
    p32 = np.ascontiguousarray(preds, dtype=np.float32)
    out_boxes = np.empty((max_det, 4), dtype=np.int32)
    out_scores = np.empty(max_det, dtype=np.float32)
    out_cls = np.empty(max_det, dtype=np.int32)
    n = lib.sensa_yolox_decode_nms(
        p32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        num_preds,
        num_cols,
        int(input_h),
        int(input_w),
        float(ratio),
        int(orig_w),
        int(orig_h),
        float(conf_threshold),
        float(nms_iou),
        out_boxes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_cls.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(max_det),
    )
    if n < 0:
        return None
    return [
        (
            int(out_boxes[i, 0]),
            int(out_boxes[i, 1]),
            int(out_boxes[i, 2]),
            int(out_boxes[i, 3]),
            float(out_scores[i]),
            int(out_cls[i]),
        )
        for i in range(n)
    ]


def native_spectral_denoise(
    pcm_int16: np.ndarray,
    *,
    sample_rate: int = 16_000,
) -> Optional[tuple[np.ndarray, float]]:
    lib = _load_library()
    if lib is None or pcm_int16.ndim != 1 or pcm_int16.size == 0:
        return None
    src = np.ascontiguousarray(pcm_int16, dtype=np.int16)
    dst = np.empty_like(src)
    snr_db = ctypes.c_double(0.0)
    rc = lib.sensa_spectral_denoise_c11(
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        dst.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        int(src.size),
        int(sample_rate),
        ctypes.byref(snr_db),
    )
    if rc != 0:
        return None
    return dst, float(snr_db.value)


def native_rnnoise_enhance(
    librnnoise_path: str | Path,
    pcm_48k_int16: np.ndarray,
    *,
    wet_mix: float = 1.0,
) -> Optional[tuple[np.ndarray, float]]:
    lib = _load_library()
    if lib is None or pcm_48k_int16.ndim != 1 or pcm_48k_int16.size == 0:
        return None
    src = np.ascontiguousarray(pcm_48k_int16, dtype=np.int16)
    dst = np.empty_like(src)
    mean_vad = ctypes.c_float(0.0)
    rc = lib.sensa_rnnoise_enhance_c11(
        str(librnnoise_path).encode("utf-8"),
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        dst.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        int(src.size),
        float(wet_mix),
        ctypes.byref(mean_vad),
    )
    if rc != 0:
        return None
    return dst, float(mean_vad.value)


def native_bg_subtract_boxes(
    frames_grid_u8: np.ndarray,
    target_idx: int,
    *,
    diff_threshold: int = 25,
    min_cells: int = 2,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    max_boxes: int = 128,
) -> Optional[list[tuple[int, int, int, int]]]:
    lib = _load_library()
    if lib is None or frames_grid_u8.ndim != 4 or frames_grid_u8.shape[3] != 3:
        return None
    n_frames, gh, gw, _ = (int(x) for x in frames_grid_u8.shape)
    arr = np.ascontiguousarray(frames_grid_u8, dtype=np.uint8)
    out = np.empty((max_boxes, 4), dtype=np.int32)
    n = lib.sensa_bg_subtract_boxes(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        n_frames,
        gh,
        gw,
        int(target_idx),
        int(diff_threshold),
        int(min_cells),
        float(scale_x),
        float(scale_y),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(max_boxes),
    )
    if n < 0:
        return None
    return [(int(out[i, 0]), int(out[i, 1]), int(out[i, 2]), int(out[i, 3])) for i in range(n)]
