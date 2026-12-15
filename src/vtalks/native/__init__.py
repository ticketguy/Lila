"""Native C11 DSP + Full-Duplex Audio front-end for vTalks."""

from .audio_bridge import (
    VTalksAudioConfigC,
    VTalksAudioNative,
    VTalksAudioTelemetryC,
)
from .bridge import (
    VTalksDspConfigC,
    VTalksDspNative,
    VTalksFrameResultC,
    VTalksSculptParamsC,
    VTalksWordStressC,
)

__all__ = [
    "VTalksAudioConfigC",
    "VTalksAudioNative",
    "VTalksAudioTelemetryC",
    "VTalksDspConfigC",
    "VTalksDspNative",
    "VTalksFrameResultC",
    "VTalksSculptParamsC",
    "VTalksWordStressC",
]
