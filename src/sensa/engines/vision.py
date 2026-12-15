"""Sensa visual perception: VLM 32px prep, CPU region proposals, optional ONNX YOLOX object detection, and camera-motion compensation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable, Optional, Sequence

import numpy as np
from PIL import Image, ImageFilter

from ..capabilities import EngineCapability, SensaEngine
from ..config import SensaConfig
from ..errors import MediaValidationError, MissingDependencyError
from ..native import (
    native_bg_subtract_boxes,
    native_connected_boxes,
    native_motion_boxes_3frame,
    native_yolox_decode_nms,
)
from ..resources import ResourceBudgetManager

COCO_CLASSES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)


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
    """Pixel-space bounding box (x1, y1, x2, y2)."""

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
    """Detected visual region or semantic object with confidence and backend provenance."""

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


def _connected_boxes_from_mask(
    mask: np.ndarray,
    *,
    min_pixels: int,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> list[BoundingBox]:
    """Find axis-aligned bounding boxes of 4-connected active cells in a boolean mask."""
    native_res = native_connected_boxes(
        mask,
        min_pixels=min_pixels,
        scale_x=scale_x,
        scale_y=scale_y,
    )
    if native_res is not None:
        return [BoundingBox(x1, y1, x2, y2) for x1, y1, x2, y2 in native_res]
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


def _nms_classwise(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float,
) -> list[int]:
    """Pure-NumPy per-class Non-Maximum Suppression."""
    keep: list[int] = []
    for cls_id in np.unique(class_ids):
        idxs = np.where(class_ids == cls_id)[0]
        cls_boxes = boxes_xyxy[idxs]
        cls_scores = scores[idxs]
        order = cls_scores.argsort()[::-1]
        areas = np.maximum(0.0, cls_boxes[:, 2] - cls_boxes[:, 0]) * np.maximum(
            0.0, cls_boxes[:, 3] - cls_boxes[:, 1]
        )
        while order.size > 0:
            i = int(order[0])
            keep.append(int(idxs[i]))
            if order.size == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(cls_boxes[i, 0], cls_boxes[rest, 0])
            yy1 = np.maximum(cls_boxes[i, 1], cls_boxes[rest, 1])
            xx2 = np.minimum(cls_boxes[i, 2], cls_boxes[rest, 2])
            yy2 = np.minimum(cls_boxes[i, 3], cls_boxes[rest, 3])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            union = areas[i] + areas[rest] - inter + 1e-6
            iou = inter / union
            order = rest[iou <= iou_threshold]
    keep.sort(key=lambda idx: float(scores[idx]), reverse=True)
    return keep


class OnnxYoloxDetector:
    """Lazy, unloadable CPU ONNX Runtime detector for Apache-2.0 YOLOX weights."""

    backend_id = "onnx_yolox"

    def __init__(self, model_path: Path, *, max_threads: int = 2) -> None:
        self.model_path = Path(model_path)
        self.max_threads = max(1, int(max_threads))
        self._session: Optional[Any] = None
        self._input_name: str = "images"
        self._input_hw: tuple[int, int] = (640, 640)
        self._grids: Optional[np.ndarray] = None
        self._strides: Optional[np.ndarray] = None

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    def load(self) -> None:
        if self._session is not None:
            return
        if not self.model_path.is_file():
            raise MissingDependencyError(
                "yolox_s.onnx",
                hint=f"ONNX detection model not found at {self.model_path}.",
            )
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise MissingDependencyError(
                "onnxruntime",
                hint="Install optional 'onnxruntime' package for ONNX object detection.",
            ) from exc

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.max_threads
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        inp = sess.get_inputs()[0]
        self._input_name = inp.name
        shape = inp.shape
        ih = int(shape[2]) if isinstance(shape[2], int) and shape[2] > 0 else 640
        iw = int(shape[3]) if isinstance(shape[3], int) and shape[3] > 0 else 640
        self._input_hw = (ih, iw)

        grids = []
        strides = []
        for st in (8, 16, 32):
            hs, ws = ih // st, iw // st
            xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
            grids.append(np.stack((xv, yv), axis=2).reshape(-1, 2))
            strides.append(np.full((hs * ws, 1), st, dtype=np.float32))
        self._grids = np.concatenate(grids, axis=0).astype(np.float32)
        self._strides = np.concatenate(strides, axis=0).astype(np.float32)
        self._session = sess

    def unload(self) -> None:
        self._session = None
        self._grids = None
        self._strides = None

    def detect_rgb(
        self,
        rgb: Image.Image,
        *,
        conf_threshold: float = 0.25,
        nms_iou: float = 0.45,
        max_regions: int = 25,
    ) -> list[Detection]:
        if self._session is None:
            self.load()
        assert self._session is not None and self._grids is not None and self._strides is not None

        ih, iw = self._input_hw
        orig_w, orig_h = rgb.size
        ratio = min(ih / float(orig_h), iw / float(orig_w))
        rw, rh = max(1, int(orig_w * ratio)), max(1, int(orig_h * ratio))
        resized = np.asarray(rgb.resize((rw, rh), Image.Resampling.BILINEAR), dtype=np.float32)
        # Megvii official YOLOX ONNX uses BGR 0..255 padded with 114.0
        bgr = resized[:, :, ::-1]
        padded = np.full((ih, iw, 3), 114.0, dtype=np.float32)
        padded[:rh, :rw] = bgr
        tensor = np.ascontiguousarray(padded.transpose(2, 0, 1))[None]

        preds = self._session.run(None, {self._input_name: tensor})[0][0]
        native_res = native_yolox_decode_nms(
            preds,
            ih,
            iw,
            float(ratio),
            int(orig_w),
            int(orig_h),
            float(conf_threshold),
            float(nms_iou),
            int(max_regions),
        )
        if native_res is not None:
            return [
                Detection(
                    label=COCO_CLASSES[cid] if 0 <= cid < len(COCO_CLASSES) else f"class_{cid}",
                    confidence=round(float(score), 4),
                    bbox=BoundingBox(bx1, by1, bx2, by2),
                    backend=self.backend_id,
                )
                for bx1, by1, bx2, by2, score, cid in native_res
            ]

        obj = preds[:, 4:5]
        cls_probs = preds[:, 5:]
        cls_ids = np.argmax(cls_probs, axis=1)
        scores = obj[:, 0] * cls_probs[np.arange(preds.shape[0]), cls_ids]

        valid = scores >= float(conf_threshold)
        if not np.any(valid):
            return []

        sel_preds = preds[valid]
        sel_grids = self._grids[valid]
        sel_strides = self._strides[valid]
        sel_scores = scores[valid]
        sel_cls = cls_ids[valid]

        cx = (sel_preds[:, 0:1] + sel_grids[:, 0:1]) * sel_strides
        cy = (sel_preds[:, 1:2] + sel_grids[:, 1:2]) * sel_strides
        bw = np.exp(np.clip(sel_preds[:, 2:3], -20.0, 20.0)) * sel_strides
        bh = np.exp(np.clip(sel_preds[:, 3:4], -20.0, 20.0)) * sel_strides

        x1 = np.clip((cx[:, 0] - bw[:, 0] * 0.5) / ratio, 0.0, float(orig_w))
        y1 = np.clip((cy[:, 0] - bh[:, 0] * 0.5) / ratio, 0.0, float(orig_h))
        x2 = np.clip((cx[:, 0] + bw[:, 0] * 0.5) / ratio, 0.0, float(orig_w))
        y2 = np.clip((cy[:, 0] + bh[:, 0] * 0.5) / ratio, 0.0, float(orig_h))
        boxes_xyxy = np.stack((x1, y1, x2, y2), axis=1)

        keep = _nms_classwise(boxes_xyxy, sel_scores, sel_cls, float(nms_iou))
        detections: list[Detection] = []
        for idx in keep:
            bx1, by1, bx2, by2 = (int(round(v)) for v in boxes_xyxy[idx])
            if bx2 <= bx1 or by2 <= by1:
                continue
            cid = int(sel_cls[idx])
            label = COCO_CLASSES[cid] if 0 <= cid < len(COCO_CLASSES) else f"class_{cid}"
            detections.append(
                Detection(
                    label=label,
                    confidence=round(float(sel_scores[idx]), 4),
                    bbox=BoundingBox(bx1, by1, bx2, by2),
                    backend=self.backend_id,
                )
            )
            if len(detections) >= int(max_regions):
                break
        return detections


class OnnxWorkerDetector:
    """Bounded subprocess ONNX YOLOX runner so host RAM reclaims cleanly on unload()."""

    backend_id = "onnx_yolox"

    def __init__(
        self,
        model_path: Path,
        *,
        max_threads: int = 2,
        timeout_sec: float = 45.0,
    ) -> None:
        self._model_path = Path(model_path)
        self._max_threads = max(1, int(max_threads))
        self._timeout_sec = max(5.0, float(timeout_sec))
        self._proc: Optional[subprocess.Popen[str]] = None

    def load(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        worker_mod = f"{__package__}._onnx_worker"
        pkg_depth = len((__package__ or "sensa.engines").split("."))
        pkg_root = str(Path(__file__).resolve().parents[pkg_depth])
        env = os.environ.copy()
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{pkg_root}{os.pathsep}{prev_pp}" if prev_pp else pkg_root
        self._proc = subprocess.Popen(
            [sys.executable, "-m", worker_mod, str(self._model_path), str(self._max_threads)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        assert self._proc.stdout is not None
        ready_line = self._proc.stdout.readline().strip()
        if not ready_line:
            err = ""
            if self._proc.stderr is not None:
                err = self._proc.stderr.read().strip()
            self.unload()
            raise RuntimeError(f"ONNX worker failed to initialize: {err}")

    def unload(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass

    def detect_path(
        self,
        image_path: Path,
        *,
        conf_threshold: float = 0.25,
        nms_iou: float = 0.45,
        max_regions: int = 25,
    ) -> list[Detection]:
        if self._proc is None or self._proc.poll() is not None:
            self.load()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        req = {
            "cmd": "detect",
            "image_path": str(image_path),
            "conf_threshold": float(conf_threshold),
            "nms_iou": float(nms_iou),
            "max_regions": int(max_regions),
        }
        self._proc.stdin.write(json.dumps(req) + "\n")
        self._proc.stdin.flush()
        raw = self._proc.stdout.readline().strip()
        if not raw:
            raise RuntimeError("ONNX worker terminated unexpectedly during detection.")
        resp = json.loads(raw)
        if not resp.get("ok"):
            raise RuntimeError(f"ONNX worker error: {resp.get('error')}")
        return [
            Detection(
                label=str(item["label"]),
                confidence=float(item["confidence"]),
                bbox=BoundingBox(*(int(v) for v in item["bbox"])),
                backend=str(item.get("backend") or self.backend_id),
            )
            for item in resp.get("detections", [])
        ]


class VisionEngine(SensaEngine):
    """Modular visual engine separating RegionProposals, ObjectDetection, and MotionAnalysis."""

    engine_id = "vision"
    version = "0.2.0"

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
        self._onnx_detector: Optional[OnnxYoloxDetector] = None

    def _resolve_onnx_model_path(self) -> Optional[Path]:
        if self._config.detection_model_path is not None:
            p = Path(self._config.detection_model_path)
            return p if p.is_file() else None
        if self._config.models_dir is not None:
            cand = Path(self._config.models_dir) / "yolox_s.onnx"
            if cand.is_file():
                return cand
        return None

    def has_object_detector(self) -> bool:
        """Return True when a real semantic object detector (custom or ONNX) is available."""
        if self._detector is not None:
            return True
        if self._config.detection_backend == "saliency_cpu":
            return False
        try:
            ort_ok = importlib.util.find_spec("onnxruntime") is not None
        except Exception:
            ort_ok = False
        return bool(ort_ok and self._resolve_onnx_model_path() is not None)

    def load(self) -> None:
        super().load()
        if (
            self._detector is None
            and self._config.detection_backend in {"auto", "onnx_yolox"}
            and self._onnx_detector is None
        ):
            model_path = self._resolve_onnx_model_path()
            try:
                ort_ok = importlib.util.find_spec("onnxruntime") is not None
            except Exception:
                ort_ok = False
            if model_path is not None and ort_ok:
                if self._config.detection_isolation == "subprocess":
                    self._onnx_detector = OnnxWorkerDetector(
                        model_path,
                        max_threads=self._config.max_threads,
                        timeout_sec=self._config.command_timeout_sec,
                    )
                else:
                    self._onnx_detector = OnnxYoloxDetector(
                        model_path,
                        max_threads=self._config.max_threads,
                    )

    def unload(self) -> None:
        if self._onnx_detector is not None:
            self._onnx_detector.unload()
            self._onnx_detector = None
        super().unload()

    def describe(self) -> EngineCapability:
        missing = self.probe_packages(("PIL", "numpy"))
        has_onnx = self.has_object_detector()
        return EngineCapability(
            engine_id=self.engine_id,
            version=self.version,
            summary=(
                "VLM 32px preparation, RegionProposals (saliency_cpu), optional ObjectDetection "
                "(onnx_yolox), dominant palette extraction, and camera-compensated MotionAnalysis."
            ),
            operations=(
                "inspect_image",
                "prepare_for_vlm",
                "propose_regions",
                "detect_objects",
                "detect",
                "estimate_camera_shift",
                "detect_motion_regions",
                "frame_change_metrics",
                "extract_dominant_colors",
            ),
            required_binaries=(),
            optional_packages=("PIL", "numpy", "onnxruntime", "cv2"),
            estimated_ram_mb=192 if has_onnx else 128,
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

    def frame_change_metrics(
        self,
        frame_a: Path | str,
        frame_b: Path | str,
        *,
        diff_threshold: int = 30,
    ) -> tuple[float, float]:
        """Return (mean_abs_diff, changed_pixel_ratio) between two frames for cut detection."""
        self._budget.ensure_loaded(self)
        _, img_a = _load_rgb_image(frame_a)
        _, img_b = _load_rgb_image(frame_b)
        if img_b.size != img_a.size:
            img_b = img_b.resize(img_a.size, Image.Resampling.BILINEAR)
        arr_a = np.asarray(img_a.resize((96, 54), Image.Resampling.BILINEAR), dtype=np.int16)
        arr_b = np.asarray(img_b.resize((96, 54), Image.Resampling.BILINEAR), dtype=np.int16)
        diff = np.abs(arr_a - arr_b)
        mean_diff = float(diff.mean())
        changed_ratio = float((diff.max(axis=2) >= int(diff_threshold)).mean())
        return round(mean_diff, 3), round(changed_ratio, 4)

    def estimate_camera_shift(
        self,
        frame_a: Path | str,
        frame_b: Path | str,
    ) -> tuple[float, float, float]:
        """Estimate global camera translation (dx, dy) from frame_a to frame_b using 2D FFT phase correlation."""
        self._budget.ensure_loaded(self)
        _, img_a = _load_rgb_image(frame_a)
        _, img_b = _load_rgb_image(frame_b)
        w, h = img_a.size
        grid_w, grid_h = 128, 96
        ga = np.asarray(img_a.convert("L").resize((grid_w, grid_h), Image.Resampling.BILINEAR), dtype=np.float32)
        gb = np.asarray(img_b.convert("L").resize((grid_w, grid_h), Image.Resampling.BILINEAR), dtype=np.float32)

        win = np.outer(np.hanning(grid_h), np.hanning(grid_w)).astype(np.float32)
        a_norm = (ga - ga.mean()) * win
        b_norm = (gb - gb.mean()) * win
        fa = np.fft.rfft2(a_norm)
        fb = np.fft.rfft2(b_norm)
        cross = fb * np.conj(fa)
        mag = np.abs(cross) + 1e-8
        corr = np.fft.irfft2(cross / mag, s=(grid_h, grid_w))

        peak_idx = int(np.argmax(corr))
        py, px = divmod(peak_idx, grid_w)
        peak_val = float(corr[py, px])
        dy_grid = py if py <= grid_h // 2 else py - grid_h
        dx_grid = px if px <= grid_w // 2 else px - grid_w
        dx = float(dx_grid) * (float(w) / float(grid_w))
        dy = float(dy_grid) * (float(h) / float(grid_h))
        return round(dx, 2), round(dy, 2), round(peak_val, 4)

    @staticmethod
    def _shift_grid_array(arr: np.ndarray, dx_grid: int, dy_grid: int) -> tuple[np.ndarray, np.ndarray]:
        """Shift a (H, W, 3) grid array by (dx_grid, dy_grid) and return (shifted, valid_mask)."""
        h, w, _ = arr.shape
        shifted = np.zeros_like(arr)
        valid = np.zeros((h, w), dtype=bool)

        src_x0 = max(0, -dx_grid)
        src_x1 = min(w, w - dx_grid)
        src_y0 = max(0, -dy_grid)
        src_y1 = min(h, h - dy_grid)
        if src_x1 <= src_x0 or src_y1 <= src_y0:
            return shifted, valid

        dst_x0 = src_x0 + dx_grid
        dst_x1 = src_x1 + dx_grid
        dst_y0 = src_y0 + dy_grid
        dst_y1 = src_y1 + dy_grid
        shifted[dst_y0:dst_y1, dst_x0:dst_x1] = arr[src_y0:src_y1, src_x0:src_x1]
        valid[dst_y0:dst_y1, dst_x0:dst_x1] = True
        return shifted, valid

    def _validated_camera_grid_shift(
        self,
        frame_ref: Path | str,
        frame_b: Path | str,
        grid_ref_u8: np.ndarray,
        grid_b_u8: np.ndarray,
        orig_w: int,
        orig_h: int,
        diff_threshold: int,
    ) -> tuple[int, int]:
        """Accept global camera-shift compensation only when shifting aligns the background."""
        grid_h, grid_w = grid_b_u8.shape[:2]
        dx_px, dy_px, conf = self.estimate_camera_shift(frame_ref, frame_b)
        if conf < 0.08:
            return 0, 0
        dx_g = int(round(dx_px * float(grid_w) / float(orig_w)))
        dy_g = int(round(dy_px * float(grid_h) / float(orig_h)))
        if (dx_g == 0 and dy_g == 0) or abs(dx_g) > grid_w // 4 or abs(dy_g) > grid_h // 4:
            return 0, 0
        ref_i16 = grid_ref_u8.astype(np.int16)
        b_i16 = grid_b_u8.astype(np.int16)
        unchanged_0 = float((np.abs(ref_i16 - b_i16).max(axis=2) < int(diff_threshold)).mean())
        if unchanged_0 >= 0.85:
            return 0, 0
        shifted_ref, valid_mask = self._shift_grid_array(ref_i16, dx_g, dy_g)
        valid_count = int(valid_mask.sum())
        if valid_count == 0:
            return 0, 0
        matched_s = int(((np.abs(shifted_ref - b_i16).max(axis=2) < int(diff_threshold)) & valid_mask).sum())
        unchanged_s = float(matched_s) / float(valid_count)
        if unchanged_s - unchanged_0 >= 0.08:
            return dx_g, dy_g
        return 0, 0

    def detect_motion_regions(
        self,
        frame_a: Path | str,
        frame_b: Path | str,
        *,
        frame_c: Optional[Path | str] = None,
        diff_threshold: int = 25,
        min_area_ratio: float = 0.004,
        compensate_camera: bool = False,
    ) -> list[BoundingBox]:
        """Detect changed bounding boxes; supports 3-frame ghost removal and global camera-shift compensation."""
        self._budget.ensure_loaded(self)
        _, img_a = _load_rgb_image(frame_a)
        _, img_b = _load_rgb_image(frame_b)
        if img_b.size != img_a.size:
            img_b = img_b.resize(img_a.size, Image.Resampling.BILINEAR)

        w, h = img_a.size
        grid_w = min(160, w)
        grid_h = max(1, min(120, int(round(h * (grid_w / float(w))))))
        grid_a_u8 = np.asarray(img_a.resize((grid_w, grid_h), Image.Resampling.BILINEAR), dtype=np.uint8)
        grid_b_u8 = np.asarray(img_b.resize((grid_w, grid_h), Image.Resampling.BILINEAR), dtype=np.uint8)

        dx_ab, dy_ab = (
            self._validated_camera_grid_shift(frame_a, frame_b, grid_a_u8, grid_b_u8, w, h, diff_threshold)
            if compensate_camera
            else (0, 0)
        )

        min_cells = max(2, int(round(float(min_area_ratio) * grid_w * grid_h)))
        scale_x = float(w) / float(grid_w)
        scale_y = float(h) / float(grid_h)

        grid_c_u8: Optional[np.ndarray] = None
        dx_cb, dy_cb = 0, 0
        if frame_c is not None:
            _, img_c = _load_rgb_image(frame_c)
            if img_c.size != img_a.size:
                img_c = img_c.resize(img_a.size, Image.Resampling.BILINEAR)
            grid_c_u8 = np.asarray(img_c.resize((grid_w, grid_h), Image.Resampling.BILINEAR), dtype=np.uint8)
            if compensate_camera:
                dx_cb, dy_cb = self._validated_camera_grid_shift(
                    frame_c, frame_b, grid_c_u8, grid_b_u8, w, h, diff_threshold
                )

        native_boxes = native_motion_boxes_3frame(
            grid_a_u8,
            grid_b_u8,
            grid_c_u8,
            dx_ab=dx_ab,
            dy_ab=dy_ab,
            dx_cb=dx_cb,
            dy_cb=dy_cb,
            diff_threshold=int(diff_threshold),
            min_cells=min_cells,
            scale_x=scale_x,
            scale_y=scale_y,
        )
        if native_boxes is not None:
            return [BoundingBox(x1, y1, x2, y2) for x1, y1, x2, y2 in native_boxes]

        arr_a = grid_a_u8.astype(np.int16)
        arr_b = grid_b_u8.astype(np.int16)
        valid_ab = np.ones((grid_h, grid_w), dtype=bool)
        if dx_ab != 0 or dy_ab != 0:
            arr_a, valid_ab = self._shift_grid_array(arr_a, dx_ab, dy_ab)

        mask_ab = (np.abs(arr_a - arr_b).max(axis=2) >= int(diff_threshold)) & valid_ab

        if grid_c_u8 is not None:
            arr_c = grid_c_u8.astype(np.int16)
            valid_bc = np.ones((grid_h, grid_w), dtype=bool)
            if dx_cb != 0 or dy_cb != 0:
                arr_c, valid_bc = self._shift_grid_array(arr_c, dx_cb, dy_cb)
            mask_bc = (np.abs(arr_c - arr_b).max(axis=2) >= int(diff_threshold)) & valid_bc
            inter_boxes = _connected_boxes_from_mask(
                mask_ab & mask_bc,
                min_pixels=min_cells,
                scale_x=scale_x,
                scale_y=scale_y,
            )
            if inter_boxes:
                return inter_boxes

        return _connected_boxes_from_mask(
            mask_ab,
            min_pixels=min_cells,
            scale_x=scale_x,
            scale_y=scale_y,
        )

    def detect_motion_regions_batch(
        self,
        frame_paths: Sequence[Path | str],
        *,
        diff_threshold: int = 25,
        min_area_ratio: float = 0.004,
    ) -> list[list[BoundingBox]]:
        """Compute temporal-median background subtraction across a static-camera clip."""
        self._budget.ensure_loaded(self)
        paths = [Path(p) for p in frame_paths]
        if not paths:
            return []
        _, first_img = _load_rgb_image(paths[0])
        w, h = first_img.size
        grid_w = min(160, w)
        grid_h = max(1, min(120, int(round(h * (grid_w / float(w))))))
        min_cells = max(2, int(round(float(min_area_ratio) * grid_w * grid_h)))
        scale_x = float(w) / float(grid_w)
        scale_y = float(h) / float(grid_h)

        grids = np.empty((len(paths), grid_h, grid_w, 3), dtype=np.uint8)
        for idx, fp in enumerate(paths):
            _, im = _load_rgb_image(fp)
            if im.size != (w, h):
                im = im.resize((w, h), Image.Resampling.BILINEAR)
            grids[idx] = np.asarray(im.resize((grid_w, grid_h), Image.Resampling.BILINEAR), dtype=np.uint8)

        out: list[list[BoundingBox]] = []
        bg_med_i16: Optional[np.ndarray] = None
        for idx in range(len(paths)):
            n_res = native_bg_subtract_boxes(
                grids,
                idx,
                diff_threshold=int(diff_threshold),
                min_cells=min_cells,
                scale_x=scale_x,
                scale_y=scale_y,
            )
            if n_res is not None:
                out.append([BoundingBox(x1, y1, x2, y2) for x1, y1, x2, y2 in n_res])
                continue
            if bg_med_i16 is None:
                sample_idx = np.linspace(0, len(paths) - 1, num=min(15, len(paths)), dtype=int)
                bg_med_i16 = np.median(grids[sample_idx], axis=0).astype(np.int16)
            mask = np.abs(grids[idx].astype(np.int16) - bg_med_i16).max(axis=2) >= int(diff_threshold)
            out.append(
                _connected_boxes_from_mask(
                    mask,
                    min_pixels=min_cells,
                    scale_x=scale_x,
                    scale_y=scale_y,
                )
            )
        return out

    def extract_dominant_colors(
        self,
        image_path: Path | str,
        *,
        k: int = 5,
        min_distance: float = 42.0,
    ) -> list[tuple[int, int, int]]:
        """Extract up to k perceptually distinct RGB palette colors using Pillow quantization + diversity filter."""
        self._budget.ensure_loaded(self)
        if int(k) <= 0:
            raise MediaValidationError("k must be positive.")
        _, rgb = _load_rgb_image(image_path)
        thumb = rgb.copy()
        thumb.thumbnail((128, 128))
        pool_k = max(16, int(k) * 4)
        quantized = thumb.quantize(colors=pool_k, method=Image.Quantize.MEDIANCUT)
        palette = quantized.getpalette() or []
        counts = quantized.getcolors(maxcolors=pool_k * 2) or []
        counts.sort(key=lambda item: item[0], reverse=True)

        candidates: list[tuple[int, int, int]] = []
        for _, color_idx in counts:
            base = int(color_idx) * 3
            if base + 2 < len(palette):
                candidates.append((int(palette[base]), int(palette[base + 1]), int(palette[base + 2])))

        selected: list[tuple[int, int, int]] = []
        skipped: list[tuple[int, int, int]] = []
        thresh_sq = float(min_distance) ** 2
        for cand in candidates:
            if all(
                ((cand[0] - s[0]) ** 2 + (cand[1] - s[1]) ** 2 + (cand[2] - s[2]) ** 2) >= thresh_sq
                for s in selected
            ):
                selected.append(cand)
                if len(selected) >= int(k):
                    break
            else:
                skipped.append(cand)

        if len(selected) < int(k):
            for cand in skipped:
                if cand not in selected:
                    selected.append(cand)
                    if len(selected) >= int(k):
                        break
        return selected[: int(k)]

    def propose_regions(self, image_path: Path | str, *, max_regions: int = 10) -> list[Detection]:
        """CPU-only edge saliency region proposals (unlabeled; does not claim semantic classes)."""
        self._budget.ensure_loaded(self)
        _, rgb = _load_rgb_image(image_path)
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

    def detect_objects(
        self,
        image_path: Path | str,
        *,
        max_regions: int = 25,
        confidence_threshold: Optional[float] = None,
    ) -> list[Detection]:
        """Run semantic object detection via custom detector or ONNX YOLOX (raises if unavailable)."""
        self._budget.ensure_loaded(self)
        path, rgb = _load_rgb_image(image_path)
        if self._detector is not None:
            return list(self._detector(path))[: int(max_regions)]

        if self._onnx_detector is None:
            model_path = self._resolve_onnx_model_path()
            if model_path is None:
                raise MissingDependencyError(
                    "yolox_s.onnx",
                    hint="Place yolox_s.onnx in config.models_dir or set config.detection_model_path.",
                )
            if self._config.detection_isolation == "subprocess":
                self._onnx_detector = OnnxWorkerDetector(
                    model_path,
                    max_threads=self._config.max_threads,
                    timeout_sec=self._config.command_timeout_sec,
                )
            else:
                self._onnx_detector = OnnxYoloxDetector(model_path, max_threads=self._config.max_threads)

        conf = float(
            confidence_threshold
            if confidence_threshold is not None
            else self._config.detection_confidence_threshold
        )
        if isinstance(self._onnx_detector, OnnxWorkerDetector):
            return self._onnx_detector.detect_path(
                path,
                conf_threshold=conf,
                nms_iou=float(self._config.detection_nms_iou),
                max_regions=int(max_regions),
            )
        return self._onnx_detector.detect_rgb(
            rgb,
            conf_threshold=conf,
            nms_iou=float(self._config.detection_nms_iou),
            max_regions=int(max_regions),
        )

    def detect(
        self,
        image_path: Path | str,
        *,
        max_regions: int = 25,
        confidence_threshold: Optional[float] = None,
        backend: Optional[str] = None,
        fallback_to_saliency: bool = True,
    ) -> list[Detection]:
        """Detect objects (via ONNX/custom backend when available) or fall back to CPU region proposals."""
        self._budget.ensure_loaded(self)
        chosen = (backend or self._config.detection_backend or "auto").strip().lower()
        path, _ = _load_rgb_image(image_path)

        if self._detector is not None and chosen != "saliency_cpu":
            return list(self._detector(path))[: int(max_regions)]

        if chosen == "onnx_yolox":
            return self.detect_objects(
                path,
                max_regions=max_regions,
                confidence_threshold=confidence_threshold,
            )

        if chosen == "auto" and self.has_object_detector():
            objs = self.detect_objects(
                path,
                max_regions=max_regions,
                confidence_threshold=confidence_threshold,
            )
            if objs or not fallback_to_saliency:
                return objs

        return self.propose_regions(path, max_regions=max_regions)
