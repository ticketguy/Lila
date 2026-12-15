"""Structured timestamped perception contract with source-frame coordinates and provenance."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from typing import Any, Optional, Tuple


@dataclass(frozen=True)
class EvidenceProvenance:
    """Origin, timing, resolution, and backend identity backing any observation."""

    source_path: str
    media_kind: str  # "image" | "video" | "audio"
    frame_index: Optional[int]
    timestamp_sec: Optional[float]
    source_resolution: Optional[Tuple[int, int]]
    backend: str
    model_id: Optional[str] = None


@dataclass(frozen=True)
class DetectionObservation:
    """Single timestamped visual detection anchored to source-frame pixel coordinates."""

    observation_id: str
    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in source-frame pixels
    timestamp_sec: float
    frame_index: int
    uncertain: bool
    provenance: EvidenceProvenance


@dataclass(frozen=True)
class TrackObservation:
    """Persistent multi-frame trajectory with source-frame points and Re-ID telemetry."""

    track_id: int
    label: str
    start_time_sec: float
    end_time_sec: float
    point_count: int
    reid_recoveries: int
    confidence: float
    trajectory: Tuple[dict[str, Any], ...]
    provenance: EvidenceProvenance


@dataclass(frozen=True)
class SceneObservation:
    """Detected scene boundary segment."""

    scene_index: int
    start_time_sec: float
    end_time_sec: float
    cut_score: Optional[float]
    provenance: EvidenceProvenance


@dataclass(frozen=True)
class AudioObservation:
    """Speech or silence interval anchored to media timestamps."""

    kind: str  # "speech" | "silence"
    start_time_sec: float
    end_time_sec: float
    text: str
    confidence: Optional[float]
    provenance: EvidenceProvenance


@dataclass(frozen=True)
class MediaEvent:
    """Synthesized structured perception event with supporting evidence link."""

    event_type: str
    timestamp_sec: float
    confidence: float
    track_id: Optional[int]
    label: Optional[str]
    details: dict[str, Any]
    provenance: EvidenceProvenance


@dataclass(frozen=True)
class ObservationReport:
    """Unified, JSON-serializable structured perception report returned by Sensa.observe()."""

    schema_version: str
    source_path: str
    media_kind: str
    duration_sec: float
    resolution: Optional[Tuple[int, int]]
    detections: Tuple[DetectionObservation, ...]
    tracks: Tuple[TrackObservation, ...]
    scenes: Tuple[SceneObservation, ...]
    audio: Tuple[AudioObservation, ...]
    events: Tuple[MediaEvent, ...]
    backends_used: dict[str, str]
    warnings: Tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Convert the observation hierarchy into plain JSON-safe Python dicts."""
        return asdict(self)

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize the observation report to UTF-8 JSON."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)
