"""vTalks public API for Lila's current speech input runtime."""

from .asr import ParakeetTranscriber
from .capture import AudioCapture
from .contracts import (
    AudioCaptureTimeoutError, MicrophoneError, Transcriber, TranscriptionError,
    VoiceConfig, VoiceInputError, VoiceSessionBusyError, VoiceSessionCancelled,
    VoiceSessionError,
)
from .session import LilaVoice
try:
    from .native import VTalksDspConfigC, VTalksDspNative, VTalksFrameResultC
except Exception:  # pragma: no cover
    VTalksDspConfigC = None  # type: ignore[assignment]
    VTalksDspNative = None  # type: ignore[assignment]
    VTalksFrameResultC = None  # type: ignore[assignment]

try:
    from .speak import ChatterboxTurboEngine, KokoroStyleEngine, default_vtalks_models_dir
except Exception:  # pragma: no cover
    ChatterboxTurboEngine = None  # type: ignore[assignment]
    KokoroStyleEngine = None  # type: ignore[assignment]
    default_vtalks_models_dir = None  # type: ignore[assignment]

__all__ = [
    "AudioCapture", "AudioCaptureTimeoutError", "ChatterboxTurboEngine",
    "KokoroStyleEngine", "LilaVoice", "MicrophoneError", "ParakeetTranscriber",
    "Transcriber", "TranscriptionError", "VTalksDspConfigC", "VTalksDspNative",
    "VTalksFrameResultC", "VoiceConfig", "VoiceInputError",
    "VoiceSessionBusyError", "VoiceSessionCancelled", "VoiceSessionError",
    "default_vtalks_models_dir",
]
