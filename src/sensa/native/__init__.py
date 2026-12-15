"""Optional native C11 accelerator bridge for Sensa."""

from .bridge import (
    is_native_available,
    native_bg_subtract_boxes,
    native_connected_boxes,
    native_extract_appearance,
    native_linear_sum_assignment,
    native_motion_boxes_3frame,
    native_rnnoise_enhance,
    native_spectral_denoise,
    native_yolox_decode_nms,
)

__all__ = [
    "is_native_available",
    "native_bg_subtract_boxes",
    "native_connected_boxes",
    "native_extract_appearance",
    "native_linear_sum_assignment",
    "native_motion_boxes_3frame",
    "native_rnnoise_enhance",
    "native_spectral_denoise",
    "native_yolox_decode_nms",
]
