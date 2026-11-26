"""Sensa lightweight CPU multi-frame IoU & centroid object tracking."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Optional, Sequence

from ..capabilities import EngineCapability, SensaEngine
from ..config import SensaConfig
from ..errors import MediaValidationError
from ..resources import ResourceBudgetManager
from .video import VideoEngine
from .vision import BoundingBox, VisionEngine


@dataclass(frozen=True)
class TrackPoint:
    """One timestamped bounding box along a track."""

    frame_index: int
    timestamp_sec: float
    bbox: BoundingBox


@dataclass(frozen=True)
class Track:
    """Tracked object trajectory across consecutive frames."""

    track_id: int
    points: tuple[TrackPoint, ...]
    start_frame: int
    end_frame: int


@dataclass(frozen=True)
class TrackingResult:
    """Video tracking summary across sampled frames."""

    source_path: str
    sampled_frames: int
    fps: float
    tracks: tuple[Track, ...]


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


@dataclass
class _ActiveTrack:
    track_id: int
    points: list[TrackPoint]
    missed: int = 0


class TrackingEngine(SensaEngine):
    """Multi-frame IoU + centroid proximity tracker with optional Norfair upgrade path."""

    engine_id = "tracking"
    version = "0.1.0"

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
        return EngineCapability(
            engine_id=self.engine_id,
            version=self.version,
            summary="Lightweight CPU multi-frame IoU & centroid motion tracking across frames or video.",
            operations=("track_frames", "track"),
            required_binaries=(),
            optional_packages=("norfair", "supervision"),
            estimated_ram_mb=96,
            gpu_optional=True,
            available=len(missing) == 0,
            missing_dependencies=missing,
        )

    def track_frames(
        self,
        frame_paths: Sequence[Path | str],
        *,
        fps: float = 1.0,
        iou_threshold: float = 0.2,
        max_missed: int = 2,
        diff_threshold: int = 25,
        detections_per_frame: Optional[Sequence[Sequence[BoundingBox]]] = None,
    ) -> list[Track]:
        """Track objects across ordered frame images or precomputed bounding boxes."""
        self._budget.ensure_loaded(self)
        paths = [Path(p) for p in frame_paths]
        if len(paths) < 2 and detections_per_frame is None:
            raise MediaValidationError("Need at least 2 frames to track motion.")
        if fps <= 0:
            raise MediaValidationError("fps must be positive.")

        per_frame_boxes: list[Sequence[BoundingBox]] = []
        if detections_per_frame is not None:
            per_frame_boxes = [list(b) for b in detections_per_frame]
        else:
            for idx in range(len(paths) - 1):
                boxes = self._vision.detect_motion_regions(
                    paths[idx],
                    paths[idx + 1],
                    diff_threshold=diff_threshold,
                )
                per_frame_boxes.append(boxes)

        active: list[_ActiveTrack] = []
        finished: list[_ActiveTrack] = []
        next_id = 1

        for frame_idx, boxes in enumerate(per_frame_boxes):
            ts = round(frame_idx / float(fps), 4)
            used_tracks: set[int] = set()
            unmatched_boxes: list[BoundingBox] = []

            for box in boxes:
                best_track: Optional[_ActiveTrack] = None
                best_score = -1.0
                max_diag = max(24.0, math.hypot(box.width, box.height) * 2.5)
                for tr in active:
                    if tr.track_id in used_tracks:
                        continue
                    prev_box = tr.points[-1].bbox
                    iou = _bbox_iou(prev_box, box)
                    dist = _centroid_distance(prev_box, box)
                    if iou >= iou_threshold or dist <= max_diag:
                        score = iou + max(0.0, 1.0 - dist / max_diag) * 0.5
                        if score > best_score:
                            best_score = score
                            best_track = tr
                if best_track is not None:
                    best_track.points.append(TrackPoint(frame_index=frame_idx, timestamp_sec=ts, bbox=box))
                    best_track.missed = 0
                    used_tracks.add(best_track.track_id)
                else:
                    unmatched_boxes.append(box)

            still_active: list[_ActiveTrack] = []
            for tr in active:
                if tr.track_id not in used_tracks:
                    tr.missed += 1
                if tr.missed > int(max_missed):
                    finished.append(tr)
                else:
                    still_active.append(tr)

            for box in unmatched_boxes:
                still_active.append(
                    _ActiveTrack(
                        track_id=next_id,
                        points=[TrackPoint(frame_index=frame_idx, timestamp_sec=ts, bbox=box)],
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
        iou_threshold: float = 0.2,
    ) -> TrackingResult:
        """Sample bounded frames from a video and track moving regions."""
        self._budget.ensure_loaded(self)
        path = Path(video_path)
        if not path.is_file():
            raise MediaValidationError(f"Video file does not exist: {path}")
        with self._budget.temp_workspace("sensa_track_") as tmp:
            frames = self._video.extract_frames(path, tmp, fps=fps, max_frames=max_frames, image_format="jpg")
            tracks = (
                self.track_frames(frames, fps=fps, iou_threshold=iou_threshold)
                if len(frames) >= 2
                else []
            )
            return TrackingResult(
                source_path=str(path),
                sampled_frames=len(frames),
                fps=float(fps),
                tracks=tuple(tracks),
            )
