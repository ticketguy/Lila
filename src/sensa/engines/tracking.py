"""Sensa object tracking separating MotionPrediction (Kalman), Association (Hungarian), and ReIdentification."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from PIL import Image

from ..capabilities import EngineCapability, SensaEngine
from ..config import SensaConfig
from ..errors import MediaValidationError
from ..native import native_extract_appearance, native_linear_sum_assignment
from ..resources import ResourceBudgetManager
from .video import VideoEngine
from .vision import BoundingBox, Detection, VisionEngine


@dataclass(frozen=True)
class TrackPoint:
    """One timestamped detection/motion box along a track."""

    frame_index: int
    timestamp_sec: float
    bbox: BoundingBox
    label: str = "moving_region"
    confidence: float = 1.0
    reidentified: bool = False


@dataclass(frozen=True)
class Track:
    """Tracked object trajectory across consecutive frames."""

    track_id: int
    points: tuple[TrackPoint, ...]
    start_frame: int
    end_frame: int
    label: str = "moving_region"
    reid_recoveries: int = 0


@dataclass(frozen=True)
class TrackingResult:
    """Video tracking summary across sampled frames."""

    source_path: str
    sampled_frames: int
    fps: float
    tracks: tuple[Track, ...]
    backend: str = "motion_iou"


def _bbox_iou(a: BoundingBox, b: BoundingBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = a.area + b.area - inter
    return float(inter) / float(union) if union > 0 else 0.0


def _centroid_distance(a: BoundingBox, b: BoundingBox) -> float:
    ax, ay = a.center
    bx, by = b.center
    return math.hypot(ax - bx, ay - by)


class KalmanBoxPredictor:
    """8-state constant-velocity Kalman filter [cx, cy, w, h, vx, vy, vw, vh]."""

    def __init__(self, bbox: BoundingBox) -> None:
        cx, cy = bbox.center
        self.x = np.array(
            [cx, cy, float(max(4, bbox.width)), float(max(4, bbox.height)), 0.0, 0.0, 0.0, 0.0],
            dtype=np.float64,
        )
        self.P = np.diag([16.0, 16.0, 25.0, 25.0, 64.0, 64.0, 16.0, 16.0])
        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = 1.0
        self.H = np.zeros((4, 8), dtype=np.float64)
        for i in range(4):
            self.H[i, i] = 1.0
        self.Q = np.diag([4.0, 4.0, 4.0, 4.0, 2.0, 2.0, 1.0, 1.0])
        self.R = np.diag([9.0, 9.0, 16.0, 16.0])

    def predict(self) -> BoundingBox:
        """Advance state by one frame step and return predicted BoundingBox."""
        self.x = self.F @ self.x
        # Guard against shrinking width/height under extended occlusion
        self.x[2] = max(6.0, float(self.x[2]))
        self.x[3] = max(6.0, float(self.x[3]))
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.current_bbox()

    def update(self, bbox: BoundingBox) -> None:
        """Incorporate an associated measurement bbox into state."""
        cx, cy = bbox.center
        z = np.array([cx, cy, float(max(4, bbox.width)), float(max(4, bbox.height))], dtype=np.float64)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[2] = max(6.0, float(self.x[2]))
        self.x[3] = max(6.0, float(self.x[3]))
        I = np.eye(8, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P

    def current_bbox(self) -> BoundingBox:
        cx, cy, w, h = float(self.x[0]), float(self.x[1]), float(self.x[2]), float(self.x[3])
        x1 = int(round(cx - w * 0.5))
        y1 = int(round(cy - h * 0.5))
        x2 = int(round(cx + w * 0.5))
        y2 = int(round(cy + h * 0.5))
        return BoundingBox(x1, y1, max(x1 + 2, x2), max(y1 + 2, y2))


class AppearanceReIdentifier:
    """Lightweight appearance feature extractor + cosine similarity Re-ID gallery."""

    @staticmethod
    def extract(rgb_arr: Optional[np.ndarray], bbox: BoundingBox) -> Optional[np.ndarray]:
        if rgb_arr is None:
            return None
        native_feat = native_extract_appearance(
            rgb_arr,
            int(bbox.x1),
            int(bbox.y1),
            int(bbox.x2),
            int(bbox.y2),
            orig_bbox_w=int(bbox.width),
            orig_bbox_h=int(bbox.height),
        )
        if native_feat is not None:
            return native_feat
        fh, fw, _ = rgb_arr.shape
        x1 = max(0, min(fw - 1, int(bbox.x1)))
        y1 = max(0, min(fh - 1, int(bbox.y1)))
        x2 = max(x1 + 1, min(fw, int(bbox.x2)))
        y2 = max(y1 + 1, min(fh, int(bbox.y2)))
        crop = rgb_arr[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        # 4x4x4 RGB color histogram (64 dims) capturing object appearance independent of background
        bins = (crop // 64).astype(np.int32)
        flat_idx = bins[:, :, 0] * 16 + bins[:, :, 1] * 4 + bins[:, :, 2]
        hist = np.bincount(flat_idx.ravel(), minlength=64).astype(np.float32)
        hist /= float(hist.sum() + 1e-6)

        # Coarse vertical brightness split + geometry hint
        ch = crop.shape[0]
        mid = max(1, ch // 2)
        top_luma = float(crop[:mid].mean()) / 255.0
        bot_luma = float(crop[mid:].mean()) / 255.0
        aspect = min(3.0, float(bbox.width) / float(max(1, bbox.height))) / 3.0
        feat = np.concatenate([hist, np.array([top_luma, bot_luma, aspect], dtype=np.float32)])
        norm = float(np.linalg.norm(feat))
        return (feat / norm) if norm > 1e-8 else None

    @staticmethod
    def cosine_similarity(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
        if a is None or b is None:
            return 0.5  # neutral unknown when frames aren't provided
        sim = float(np.dot(a, b))
        return max(-1.0, min(1.0, sim))

    @staticmethod
    def ema_update(prev: Optional[np.ndarray], cur: Optional[np.ndarray], alpha: float = 0.25) -> Optional[np.ndarray]:
        if cur is None:
            return prev
        if prev is None:
            return cur
        blended = (1.0 - alpha) * prev + alpha * cur
        norm = float(np.linalg.norm(blended))
        return (blended / norm) if norm > 1e-8 else prev


def _linear_sum_assignment(cost_matrix: np.ndarray) -> list[tuple[int, int]]:
    """Optimal minimum-cost bipartite matching (Jonker-Volgenant / Hungarian O(N^3) numpy solver)."""
    n_rows, n_cols = cost_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return []
    native_pairs = native_linear_sum_assignment(cost_matrix)
    if native_pairs is not None:
        return native_pairs
    transposed = False
    if n_rows > n_cols:
        cost = cost_matrix.T
        n_rows, n_cols = cost.shape
        transposed = True
    else:
        cost = cost_matrix

    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            row_vals = cost[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = float(row_vals[j - 1]) - float(u[i0]) - float(v[j])
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = float(minv[j])
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: list[tuple[int, int]] = []
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            r_idx = int(p[j]) - 1
            c_idx = j - 1
            pairs.append((c_idx, r_idx) if transposed else (r_idx, c_idx))
    return pairs


@dataclass
class _TrackState:
    track_id: int
    label: str
    predictor: KalmanBoxPredictor
    embedding: Optional[np.ndarray]
    points: list[TrackPoint]
    missed: int = 0
    reid_recoveries: int = 0


class TrackingEngine(SensaEngine):
    """Multi-frame tracker combining Kalman motion prediction, Hungarian association, and appearance Re-ID."""

    engine_id = "tracking"
    version = "0.2.0"

    def __init__(
        self,
        config: SensaConfig,
        budget: ResourceBudgetManager,
        video_engine: VideoEngine,
        vision_engine: VisionEngine,
    ) -> None:
        super().__init__()
        self._config = config
        self._budget = budget
        self._video = video_engine
        self._vision = vision_engine

    def describe(self) -> EngineCapability:
        missing = self.probe_packages(("PIL", "numpy"))
        has_det = self._vision.has_object_detector()
        return EngineCapability(
            engine_id=self.engine_id,
            version=self.version,
            summary=(
                "Multi-object tracking with Kalman MotionPrediction, Hungarian Association, "
                "appearance Re-ID, scene-cut splitting, and camera-motion compensation."
            ),
            operations=("track_frames", "track"),
            required_binaries=(),
            optional_packages=("onnxruntime", "norfair", "supervision"),
            estimated_ram_mb=128 if has_det else 96,
            gpu_optional=True,
            available=len(missing) == 0,
            missing_dependencies=missing,
        )

    def _has_camera_motion(self, paths: Sequence[Path], *, diff_threshold: int = 25) -> bool:
        if len(paths) < 2:
            return False
        mid = len(paths) // 2
        sample_pairs = [(0, 1)]
        if mid + 1 < len(paths) and mid != 0:
            sample_pairs.append((mid, mid + 1))
        for ia, ib in sample_pairs:
            with Image.open(paths[ia]) as ima, Image.open(paths[ib]) as imb:
                ra = ima.convert("RGB")
                rb = imb.convert("RGB")
                if rb.size != ra.size:
                    rb = rb.resize(ra.size, Image.Resampling.BILINEAR)
                w, h = ra.size
                gw = min(160, w)
                gh = max(1, min(120, int(round(h * (gw / float(w))))))
                ga = np.asarray(ra.resize((gw, gh), Image.Resampling.BILINEAR), dtype=np.uint8)
                gb = np.asarray(rb.resize((gw, gh), Image.Resampling.BILINEAR), dtype=np.uint8)
            dx_g, dy_g = self._vision._validated_camera_grid_shift(
                paths[ia], paths[ib], ga, gb, w, h, diff_threshold
            )
            if dx_g != 0 or dy_g != 0:
                return True
        return False

    def track_frames(
        self,
        frame_paths: Sequence[Path | str],
        *,
        fps: float = 1.0,
        iou_threshold: float = 0.15,
        max_missed: int = 18,
        diff_threshold: int = 25,
        split_on_scene_cut: bool = True,
        compensate_camera: bool = True,
        reid_min_similarity: float = 0.78,
        mode: str = "auto",
        motion_backend: str = "auto",
        detections_per_frame: Optional[Sequence[Sequence[BoundingBox]]] = None,
    ) -> list[Track]:
        """Track objects across ordered frame images with Kalman prediction, Hungarian matching, and Re-ID."""
        self._budget.ensure_loaded(self)
        paths = [Path(p) for p in frame_paths]
        if len(paths) < 2 and detections_per_frame is None:
            raise MediaValidationError("Need at least 2 frames to track motion.")
        if fps <= 0:
            raise MediaValidationError("fps must be positive.")

        requested_mode = str(mode or "auto").strip().lower()
        if requested_mode not in {"auto", "detection", "motion"}:
            raise MediaValidationError(f"Unsupported tracking mode: {mode!r}")
        chosen_mode = "detection" if (requested_mode in {"auto", "detection"} and self._vision.has_object_detector()) else "motion"
        if requested_mode == "detection":
            chosen_mode = "detection"

        # Prepare per-frame Detection objects + optional RGB arrays for Re-ID
        per_frame_steps: list[tuple[int, list[Detection], Optional[np.ndarray], bool]] = []
        if detections_per_frame is not None:
            for idx, boxes in enumerate(detections_per_frame):
                rgb_arr = None
                if idx < len(paths) and paths[idx].is_file():
                    with Image.open(paths[idx]) as im:
                        rgb_arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                dets = [Detection("moving_region", 1.0, b, backend="supplied") for b in boxes]
                per_frame_steps.append((idx, dets, rgb_arr, False))
        else:
            cut_before = [False] * len(paths)
            if split_on_scene_cut:
                for i in range(1, len(paths)):
                    mean_d, changed_r = self._vision.frame_change_metrics(paths[i - 1], paths[i])
                    if mean_d >= 35.0 or changed_r >= 0.55:
                        cut_before[i] = True

            rgb_cache: list[Optional[np.ndarray]] = []
            if chosen_mode == "detection":
                total_det = 0
                frames_with_dets = 0
                for idx, fp in enumerate(paths):
                    with Image.open(fp) as im:
                        rgb_arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                    rgb_cache.append(rgb_arr)
                    dets = self._vision.detect_objects(fp, max_regions=25)
                    total_det += len(dets)
                    if dets:
                        frames_with_dets += 1
                    per_frame_steps.append((idx, dets, rgb_arr, cut_before[idx]))
                if requested_mode == "auto" and (
                    total_det == 0 or (len(paths) >= 4 and frames_with_dets < max(2, len(paths) // 5))
                ):
                    chosen_mode = "motion"
                    per_frame_steps.clear()

            if chosen_mode == "motion":
                chosen_mb = str(motion_backend or "auto").strip().lower()
                if chosen_mb not in {"auto", "bg_median", "3frame"}:
                    raise MediaValidationError(f"Unsupported motion_backend: {motion_backend!r}")
                use_bg_median = False
                if chosen_mb == "bg_median":
                    use_bg_median = len(paths) >= 4
                elif chosen_mb == "auto" and len(paths) >= 4 and not any(cut_before):
                    use_bg_median = not self._has_camera_motion(paths, diff_threshold=diff_threshold)

                batch_boxes: Optional[list[list[BoundingBox]]] = None
                if use_bg_median:
                    batch_boxes = self._vision.detect_motion_regions_batch(
                        paths, diff_threshold=diff_threshold
                    )
                    self._last_motion_backend = "kalman_reid_bg_median"
                else:
                    self._last_motion_backend = "kalman_reid_motion"

                for idx, fp in enumerate(paths):
                    if idx < len(rgb_cache) and rgb_cache[idx] is not None:
                        rgb_arr = rgb_cache[idx]
                    else:
                        with Image.open(fp) as im:
                            rgb_arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                    if batch_boxes is not None:
                        boxes = batch_boxes[idx]
                    else:
                        has_prev = idx > 0 and not cut_before[idx]
                        has_next = idx + 1 < len(paths) and not cut_before[idx + 1]
                        if has_prev and has_next:
                            boxes = self._vision.detect_motion_regions(
                                paths[idx - 1],
                                paths[idx],
                                frame_c=paths[idx + 1],
                                diff_threshold=diff_threshold,
                                compensate_camera=compensate_camera,
                            )
                        elif has_prev:
                            boxes = self._vision.detect_motion_regions(
                                paths[idx - 1],
                                paths[idx],
                                diff_threshold=diff_threshold,
                                compensate_camera=compensate_camera,
                            )
                        elif has_next and idx == 0:
                            boxes = self._vision.detect_motion_regions(
                                paths[idx],
                                paths[idx + 1],
                                diff_threshold=diff_threshold,
                                compensate_camera=compensate_camera,
                            )
                        else:
                            boxes = []
                    dets = [
                        Detection(
                            "moving_region",
                            1.0,
                            b,
                            backend="bg_median_cpu" if batch_boxes is not None else "motion_cpu",
                        )
                        for b in boxes
                    ]
                    per_frame_steps.append((idx, dets, rgb_arr, cut_before[idx]))

        active: list[_TrackState] = []
        finished: list[_TrackState] = []
        next_id = 1
        active_gate_missed = min(2, int(max_missed))

        for frame_idx, dets, rgb_arr, is_cut in per_frame_steps:
            if is_cut and active:
                finished.extend(active)
                active = []
            ts = round(frame_idx / float(fps), 4)

            det_embs = [AppearanceReIdentifier.extract(rgb_arr, d.bbox) for d in dets]
            pred_boxes: dict[int, BoundingBox] = {}
            for tr in active:
                pred_boxes[tr.track_id] = tr.predictor.predict()

            matched_det_indices: set[int] = set()
            matched_track_ids: set[int] = set()

            # Stage 1: associate active tracks (missed <= 2) via Hungarian motion + appearance cost
            live_tracks = [tr for tr in active if tr.missed <= active_gate_missed]
            if live_tracks and dets:
                cost = np.full((len(live_tracks), len(dets)), 1e6, dtype=np.float64)
                for r, tr in enumerate(live_tracks):
                    pbox = pred_boxes[tr.track_id]
                    max_dist = max(42.0, math.hypot(pbox.width, pbox.height) * 2.5)
                    for c_idx, det in enumerate(dets):
                        if chosen_mode == "detection" and tr.label != det.label:
                            continue
                        iou = _bbox_iou(pbox, det.bbox)
                        dist = _centroid_distance(pbox, det.bbox)
                        app_sim = AppearanceReIdentifier.cosine_similarity(tr.embedding, det_embs[c_idx])
                        if iou >= iou_threshold or dist <= max_dist:
                            motion_cost = 0.65 * (1.0 - iou) + 0.35 * min(1.0, dist / max_dist)
                            cost[r, c_idx] = 0.65 * motion_cost + 0.35 * (1.0 - app_sim)

                for r, c_idx in _linear_sum_assignment(cost):
                    if cost[r, c_idx] < 1.5:
                        tr = live_tracks[r]
                        det = dets[c_idx]
                        tr.predictor.update(det.bbox)
                        tr.embedding = AppearanceReIdentifier.ema_update(tr.embedding, det_embs[c_idx])
                        tr.missed = 0
                        tr.points.append(
                            TrackPoint(
                                frame_index=frame_idx,
                                timestamp_sec=ts,
                                bbox=det.bbox,
                                label=det.label,
                                confidence=det.confidence,
                                reidentified=False,
                            )
                        )
                        matched_track_ids.add(tr.track_id)
                        matched_det_indices.add(c_idx)

            # Stage 2: appearance-verified Re-ID for occluded tracks (2 < missed <= max_missed)
            unmatched_dets = [i for i in range(len(dets)) if i not in matched_det_indices]
            occluded_tracks = [
                tr for tr in active if tr.missed > active_gate_missed and tr.track_id not in matched_track_ids
            ]
            if occluded_tracks and unmatched_dets:
                rcost = np.full((len(occluded_tracks), len(unmatched_dets)), 1e6, dtype=np.float64)
                for r, tr in enumerate(occluded_tracks):
                    pbox = pred_boxes[tr.track_id]
                    reach_gate = max(80.0, math.hypot(pbox.width, pbox.height) * (2.5 + 0.65 * tr.missed))
                    for col_pos, d_idx in enumerate(unmatched_dets):
                        det = dets[d_idx]
                        if chosen_mode == "detection" and tr.label != det.label:
                            continue
                        dist = _centroid_distance(pbox, det.bbox)
                        app_sim = AppearanceReIdentifier.cosine_similarity(tr.embedding, det_embs[d_idx])
                        # Strict rule: do NOT claim Re-ID from motion alone when visual features disagree
                        if dist <= reach_gate and app_sim >= float(reid_min_similarity):
                            rcost[r, col_pos] = (1.0 - app_sim) + 0.35 * min(1.0, dist / reach_gate)

                for r, col_pos in _linear_sum_assignment(rcost):
                    if rcost[r, col_pos] < 1.2:
                        tr = occluded_tracks[r]
                        d_idx = unmatched_dets[col_pos]
                        det = dets[d_idx]
                        tr.predictor.update(det.bbox)
                        tr.embedding = AppearanceReIdentifier.ema_update(tr.embedding, det_embs[d_idx])
                        tr.missed = 0
                        tr.reid_recoveries += 1
                        tr.points.append(
                            TrackPoint(
                                frame_index=frame_idx,
                                timestamp_sec=ts,
                                bbox=det.bbox,
                                label=det.label,
                                confidence=det.confidence,
                                reidentified=True,
                            )
                        )
                        matched_track_ids.add(tr.track_id)
                        matched_det_indices.add(d_idx)

            still_active: list[_TrackState] = []
            for tr in active:
                if tr.track_id not in matched_track_ids:
                    tr.missed += 1
                if tr.missed > int(max_missed):
                    finished.append(tr)
                else:
                    still_active.append(tr)

            for idx_d, det in enumerate(dets):
                if idx_d in matched_det_indices:
                    continue
                still_active.append(
                    _TrackState(
                        track_id=next_id,
                        label=det.label,
                        predictor=KalmanBoxPredictor(det.bbox),
                        embedding=det_embs[idx_d],
                        points=[
                            TrackPoint(
                                frame_index=frame_idx,
                                timestamp_sec=ts,
                                bbox=det.bbox,
                                label=det.label,
                                confidence=det.confidence,
                                reidentified=False,
                            )
                        ],
                    )
                )
                next_id += 1
            active = still_active

        all_tracks = finished + active
        return [
            Track(
                track_id=tr.track_id,
                points=tuple(tr.points),
                start_frame=tr.points[0].frame_index,
                end_frame=tr.points[-1].frame_index,
                label=tr.label,
                reid_recoveries=tr.reid_recoveries,
            )
            for tr in all_tracks
            if tr.points
        ]

    def track(
        self,
        video_path: Path | str,
        *,
        fps: float = 2.0,
        max_frames: int = 60,
        iou_threshold: float = 0.15,
        max_missed: int = 18,
        compensate_camera: bool = True,
        mode: str = "auto",
        motion_backend: str = "auto",
    ) -> TrackingResult:
        """Sample bounded frames from a video and track detected or moving objects cleanly."""
        self._budget.ensure_loaded(self)
        path = Path(video_path)
        if not path.is_file():
            raise MediaValidationError(f"Video file does not exist: {path}")
        chosen_mode = str(mode or "auto").strip().lower()
        if chosen_mode == "auto":
            chosen_mode = "detection" if self._vision.has_object_detector() else "motion"

        with self._budget.temp_workspace("sensa_track_") as tmp:
            frames = self._video.extract_frames(path, tmp, fps=fps, max_frames=max_frames, image_format="jpg")
            tracks = (
                self.track_frames(
                    frames,
                    fps=fps,
                    iou_threshold=iou_threshold,
                    max_missed=max_missed,
                    compensate_camera=compensate_camera,
                    mode=mode,
                    motion_backend=motion_backend,
                )
                if len(frames) >= 2
                else []
            )
            used_detection = chosen_mode == "detection" and any(t.label != "moving_region" for t in tracks)
            backend = "kalman_reid_onnx" if used_detection else getattr(self, "_last_motion_backend", "kalman_reid_motion")
            return TrackingResult(
                source_path=str(path),
                sampled_frames=len(frames),
                fps=float(fps),
                tracks=tuple(tracks),
                backend=backend,
            )
