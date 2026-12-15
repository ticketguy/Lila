"""Sensa — Standalone Media Intelligence Package for Lila."""

from __future__ import annotations

from .api import MediaIntelligence, Sensa
from .capabilities import EngineCapability, SensaEngine
from .config import SensaConfig
from .engines import (
    AudioEngine,
    AudioMetadata,
    BoundingBox,
    Detection,
    EnhancementEngine,
    ImageMetadata,
    PreparedImage,
    SceneCut,
    SilenceInterval,
    SpeechTranscriber,
    SubtitleCue,
    SubtitleEngine,
    Track,
    TrackPoint,
    TrackingEngine,
    TrackingResult,
    Transcript,
    TranscriptSegment,
    VideoEngine,
    VideoMetadata,
    VisionEngine,
)
from .errors import (
    MediaCommandError,
    MediaValidationError,
    MissingDependencyError,
    ResourceBudgetError,
    SensaConfigError,
    SensaError,
)
from .observations import (
    AudioObservation,
    DetectionObservation,
    EvidenceProvenance,
    MediaEvent,
    ObservationReport,
    SceneObservation,
    TrackObservation,
)
from .pipeline import MediaPipeline, PipelineResult, PipelineStepResult
from .resources import ResourceBudgetManager

__version__ = "0.3.0"

__all__ = [
    "__version__",
    "AudioEngine",
    "AudioMetadata",
    "AudioObservation",
    "BoundingBox",
    "Detection",
    "DetectionObservation",
    "EngineCapability",
    "EnhancementEngine",
    "EvidenceProvenance",
    "ImageMetadata",
    "MediaCommandError",
    "MediaEvent",
    "MediaIntelligence",
    "MediaPipeline",
    "MediaValidationError",
    "MissingDependencyError",
    "ObservationReport",
    "PipelineResult",
    "PipelineStepResult",
    "PreparedImage",
    "ResourceBudgetError",
    "ResourceBudgetManager",
    "SceneCut",
    "SceneObservation",
    "Sensa",
    "SensaConfig",
    "SensaConfigError",
    "SensaEngine",
    "SensaError",
    "SilenceInterval",
    "SpeechTranscriber",
    "SubtitleCue",
    "SubtitleEngine",
    "Track",
    "TrackObservation",
    "TrackPoint",
    "TrackingEngine",
    "TrackingResult",
    "Transcript",
    "TranscriptSegment",
    "VideoEngine",
    "VideoMetadata",
    "VisionEngine",
]
