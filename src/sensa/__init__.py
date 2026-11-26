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
from .pipeline import MediaPipeline, PipelineResult, PipelineStepResult
from .resources import ResourceBudgetManager

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AudioEngine",
    "AudioMetadata",
    "BoundingBox",
    "Detection",
    "EngineCapability",
    "EnhancementEngine",
    "ImageMetadata",
    "MediaCommandError",
    "MediaIntelligence",
    "MediaPipeline",
    "MediaValidationError",
    "MissingDependencyError",
    "PipelineResult",
    "PipelineStepResult",
    "PreparedImage",
    "ResourceBudgetError",
    "ResourceBudgetManager",
    "SceneCut",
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
    "TrackPoint",
    "TrackingEngine",
    "TrackingResult",
    "Transcript",
    "TranscriptSegment",
    "VideoEngine",
    "VideoMetadata",
    "VisionEngine",
]
