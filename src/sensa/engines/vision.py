"""Sensa CPU-first visual analysis, VLM grid alignment, motion detection, and region proposals."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
from PIL import Image, ImageFilter

from ..capabilities import EngineCapability, SensaEngine
from ..config import SensaConfig
from ..errors import MediaValidationError
from ..resources import ResourceBudgetManager


@dataclass(frozen=True)
class ImageMetadata:
    """Basic dimensions and luminance statistics for an image."""

    path: str
    width: int
    height: int
    mode: str
    format: Optional[str]
    mean_luminance: float
    contrast_std: float


@dataclass(frozen=True)
class PreparedImage:
    """Image prepared and smart-resized to exact VLM patch-grid multiples."""

    source_path: str
    original_size: tuple[int, int]
    target_size: tuple[int, int]
    patch_multiple: int
    grid_size: tuple[int, int]
    rgb_bytes: Optional[bytes]
    output_path: Optional[str] = None


@dataclass(frozen=True)
class BoundingBox:
    """Normalized pixel-space bounding box (x1, y1, x2, y2)."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)


@dataclass(frozen=True)
class Detection:
    """Detected visual region with confidence and pluggable backend label."""

    label: str
    confidence: float
    bbox: BoundingBox
    backend: str = "saliency_cpu"


def _load_rgb_image(image_path: Path | str) -> tuple[Path, Image.Image]:
    path = Path(image_path)
    if not path.is_file():
        raise MediaValidationError(f"Image file does not exist: {path}")
    try:
        img = Image.open(path)
        rgb = img.convert("RGB")
        return path, rgb
    except Exception as exc:
        raise MediaValidationError(f"Unable to open image '{path}': {exc}") from exc


def _connected_boxes_from_mask(mask: np.ndarray, *, min_pixels: int, scale_x: float = 1.0, scale_y: float = 1.0) -> list[BoundingBox]:
    """Find axis-aligned bounding boxes of 4-connected active cells in a boolean mask."""
    h, w = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    boxes: list[BoundingBox] = []
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or visited[y, x]:
                continue
            q = deque([(y, x)])
            visited[y, x] = True
            min_y = max_y = y
            min_x = max_x = x
            count = 0
            while q:
                cy, cx = q.popleft()
                count += 1
                if cy < min_y:
                    min_y = cy
                if cy > max_y:
                    max_y = cy
                if cx < min_x:
                    min_x = cx
                if cx > max_x:
                    max_x = cx
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))
            if count >= min_pixels:
                boxes.append(
                    BoundingBox(
                        x1=int(round(min_x * scale_x)),
                        y1=int(round(min_y * scale_y)),
                        x2=int(round((max_x + 1) * scale_x)),
                        y2=int(round((max_y + 1) * scale_y)),
                    )
                )
    boxes.sort(key=lambda b: b.area, reverse=True)
    return boxes


class VisionEngine(SensaEngine):
    """CPU-first visual engine using Pillow and NumPy with optional pluggable detector."""

    engine_id = "vision"
    version = "0.1.0"

    def __init__(
        self,
        config: SensaConfig,
        budget: ResourceBudgetManager,
        *,
        detector: Optional[Callable[[Path], Sequence[Detection]]] = None,
    ) -> None:
        super().__init__()
        self._config = config
        self._budget = budget
        self._detector = detector

    def describe(self) -> EngineCapability:
        missing = self.probe_packages(("PIL", "numpy"))
        return EngineCapability(
            engine_id=self.engine_id,
            version=self.version,
            summary="Image inspection, VLM 32px-aligned resizing, motion regions, dominant colors, and region proposals.",
            operations=(
                "inspect_image",
                "prepare_for_vlm",
                "detect_motion_regions",
                "extract_dominant_colors",
                "detect",
            ),
            required_binaries=(),
            optional_packages=("PIL", "numpy", "cv2"),
            estimated_ram_mb=128,
            gpu_optional=True,
            available=len(missing) == 0,
            missing_dependencies=missing,
        )

    def inspect_image(self, image_path: Path | str) -> ImageMetadata:
        """Inspect dimensions and brightness/contrast stats for an image."""
        self._budget.ensure_loaded(self)
        path = Path(image_path)
        if not path.is_file():
            raise MediaValidationError(f"Image file does not exist: {path}")
        with Image.open(path) as img:
            fmt = img.format
            mode = img.mode
            w, h = img.size
            gray = np.asarray(img.convert("L"), dtype=np.float32)
        return ImageMetadata(
            path=str(path),
            width=int(w),
            height=int(h),
            mode=str(mode),
            format=fmt,
            mean_luminance=round(float(gray.mean()), 3),
            contrast_std=round(float(gray.std()), 3),
        )

    def prepare_for_vlm(
        self,
        image_path: Path | str,
        output_path: Optional[Path | str] = None,
        *,
        patch_multiple: Optional[int] = None,
        min_pixels: Optional[int] = None,
        max_pixels: Optional[int] = None,
        return_rgb: bool = True,
    ) -> PreparedImage:
        """Smart-resize image to exact multiples of patch_multiple (default 32) within pixel bounds."""
        self._budget.ensure_loaded(self)
        path, rgb = _load_rgb_image(image_path)
        orig_w, orig_h = rgb.size
        mult = int(patch_multiple if patch_multiple is not None else self._config.vlm_patch_multiple)
        min_px = int(min_pixels if min_pixels is not None else self._config.vlm_min_pixels)
        max_px = int(max_pixels if max_pixels is not None else self._config.vlm_max_pixels)
        if mult <= 0 or min_px <= 0 or max_px < min_px:
            raise MediaValidationError("Invalid patch_multiple or pixel bounds.")

        h_bar = max(mult, round(orig_h / mult) * mult)
        w_bar = max(mult, round(orig_w / mult) * mult)
        if h_bar * w_bar > max_px:
            beta = math.sqrt((orig_h * orig_w) / float(max_px))
            h_bar = max(mult, math.floor(orig_h / beta / mult) * mult)
            w_bar = max(mult, math.floor(orig_w / beta / mult) * mult)
        elif h_bar * w_bar < min_px:
            beta = math.sqrt(float(min_px) / float(max(1, orig_h * orig_w)))
            h_bar = math.ceil(orig_h * beta / mult) * mult
            w_bar = math.ceil(orig_w * beta / mult) * mult

        resized = rgb if (w_bar, h_bar) == (orig_w, orig_h) else rgb.resize((w_bar, h_bar), Image.Resampling.BICUBIC)
        saved_path: Optional[str] = None
        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            resized.save(out)
            saved_path = str(out)

        raw = resized.tobytes() if (return_rgb or output_path is None) else None
        return PreparedImage(
            source_path=str(path),
            original_size=(int(orig_w), int(orig_h)),
            target_size=(int(w_bar), int(h_bar)),
            patch_multiple=mult,
            grid_size=(int(w_bar // mult), int(h_bar // mult)),
            rgb_bytes=raw,
            output_path=saved_path,
        )

    def detect_motion_regions(
        self,
        frame_a: Path | str,
        frame_b: Path | str,
        *,
        diff_threshold: int = 25,
        min_area_ratio: float = 0.004,
    ) -> list[BoundingBox]:
        """Detect changed bounding boxes between two aligned image frames."""
        self._budget.ensure_loaded(self)
        _, img_a = _load_rgb_image(frame_a)
        _, img_b = _load_rgb_image(frame_b)
        if img_b.size != img_a.size:
            img_b = img_b.resize(img_a.size, Image.Resampling.BILINEAR)

        w, h = img_a.size
        # Downsample onto a compact analysis grid to keep CPU cost tiny and stable.
        grid_w = min(160, w)
        grid_h = max(1, min(120, int(round(h * (grid_w / float(w))))))
        arr_a = np.asarray(img_a.resize((grid_w, grid_h), Image.Resampling.BILINEAR), dtype=np.int16)
        arr_b = np.asarray(img_b.resize((grid_w, grid_h), Image.Resampling.BILINEAR), dtype=np.int16)
        diff = np.abs(arr_a - arr_b).max(axis=2)
        mask = diff >= int(diff_threshold)
        min_cells = max(2, int(round(float(min_area_ratio) * grid_w * grid_h)))
        return _connected_boxes_from_mask(
            mask,
            min_pixels=min_cells,
            scale_x=float(w) / float(grid_w),
            scale_y=float(h) / float(grid_h),
        )

    def extract_dominant_colors(self, image_path: Path | str, *, k: int = 5) -> list[tuple[int, int, int]]:
        """Extract top k representative RGB palette colors using Pillow quantization."""
        self._budget.ensure_loaded(self)
        if int(k) <= 0:
            raise MediaValidationError("k must be positive.")
        _, rgb = _load_rgb_image(image_path)
        thumb = rgb.copy()
        thumb.thumbnail((128, 128))
        quantized = thumb.quantize(colors=int(k), method=Image.Quantize.MEDIANCUT)
        palette = quantized.getpalette() or []
        counts = quantized.getcolors(maxcolors=int(k) * 2) or []
        counts.sort(key=lambda item: item[0], reverse=True)
        colors: list[tuple[int, int, int]] = []
        for _, color_idx in counts[: int(k)]:
            base = int(color_idx) * 3
            if base + 2 < len(palette):
                colors.append((int(palette[base]), int(palette[base + 1]), int(palette[base + 2])))
        return colors

    def detect(self, image_path: Path | str, *, max_regions: int = 10) -> list[Detection]:
        """Run plugged-in detector if set, or CPU saliency region proposal fallback."""
        self._budget.ensure_loaded(self)
        path, rgb = _load_rgb_image(image_path)
        if self._detector is not None:
            return list(self._detector(path))[: int(max_regions)]

        w, h = rgb.size
        grid_w = min(128, w)
        grid_h = max(1, min(96, int(round(h * (grid_w / float(w))))))
        gray = rgb.convert("L").resize((grid_w, grid_h), Image.Resampling.BILINEAR)
        edges = gray.filter(ImageFilter.FIND_EDGES)
        arr = np.asarray(edges, dtype=np.float32)
        mean_val = float(arr.mean())
        std_val = float(arr.std())
        thresh = max(18.0, mean_val + 1.25 * std_val)
        mask = arr >= thresh
        boxes = _connected_boxes_from_mask(
            mask,
            min_pixels=max(3, (grid_w * grid_h) // 300),
            scale_x=float(w) / float(grid_w),
            scale_y=float(h) / float(grid_h),
        )
        max_area = float(max(1, w * h))
        detections: list[Detection] = []
        for box in boxes[: int(max_regions)]:
            conf = min(0.99, max(0.2, 0.35 + (box.area / max_area) * 1.5))
            detections.append(
                Detection(
                    label="salient_region",
                    confidence=round(conf, 3),
                    bbox=box,
                    backend="saliency_cpu",
                )
            )
        return detections
