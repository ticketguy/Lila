"""Configuration and resource budgets for standalone Sensa."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
from typing import Optional

from .errors import SensaConfigError


def _default_models_dir() -> Path:
    env_dir = os.environ.get("SENSA_MODELS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    # Probe repository/workspace models/sensa cleanly without assuming host layout
    here = Path(__file__).resolve()
    for parent in list(here.parents)[1:5]:
        cand = parent / "models" / "sensa"
        if cand.is_dir():
            return cand
    return Path.home() / ".local" / "share" / "lila" / "models" / "sensa"


@dataclass
class SensaConfig:
    """CPU-first, low-RAM configuration for Sensa media engines."""

    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    work_dir: Optional[Path] = None
    models_dir: Optional[Path] = None
    max_threads: int = 2
    max_memory_mb: int = 1024
    max_resident_engines: int = 2
    command_timeout_sec: float = 120.0
    max_frames_default: int = 30
    vlm_patch_multiple: int = 32
    vlm_min_pixels: int = 65_536
    vlm_max_pixels: int = 1_048_576
    prefer_gpu: bool = False
    detection_backend: str = "auto"  # "auto" | "onnx_yolox" | "saliency_cpu"
    detection_model_path: Optional[Path] = None
    detection_confidence_threshold: float = 0.25
    detection_nms_iou: float = 0.45
    detection_isolation: str = "inprocess"  # "inprocess" | "subprocess"
    speech_enhance_backend: str = "auto"  # "auto" | "c11_spectral" | "rnnoise_c11" | "rnnoise_py" | "rnnoise" | "afftdn"

    def __post_init__(self) -> None:
        if not str(self.ffmpeg_bin or "").strip():
            raise SensaConfigError("ffmpeg_bin must not be empty.")
        if not str(self.ffprobe_bin or "").strip():
            raise SensaConfigError("ffprobe_bin must not be empty.")
        if self.work_dir is None:
            self.work_dir = Path(tempfile.gettempdir()) / "sensa_work"
        else:
            self.work_dir = Path(self.work_dir)
        if self.models_dir is None:
            self.models_dir = _default_models_dir()
        else:
            self.models_dir = Path(self.models_dir)
        if self.detection_model_path is not None:
            self.detection_model_path = Path(self.detection_model_path)
        if int(self.max_threads) <= 0:
            raise SensaConfigError("max_threads must be positive.")
        if int(self.max_memory_mb) <= 0:
            raise SensaConfigError("max_memory_mb must be positive.")
        if int(self.max_resident_engines) <= 0:
            raise SensaConfigError("max_resident_engines must be positive.")
        if float(self.command_timeout_sec) <= 0:
            raise SensaConfigError("command_timeout_sec must be positive.")
        if int(self.max_frames_default) <= 0:
            raise SensaConfigError("max_frames_default must be positive.")
        if int(self.vlm_patch_multiple) <= 0:
            raise SensaConfigError("vlm_patch_multiple must be positive.")
        if int(self.vlm_min_pixels) <= 0 or int(self.vlm_max_pixels) < int(self.vlm_min_pixels):
            raise SensaConfigError("vlm pixel bounds must be positive with max >= min.")
        if self.detection_backend not in {"auto", "onnx_yolox", "saliency_cpu"}:
            raise SensaConfigError(f"Unsupported detection_backend: {self.detection_backend!r}")
        if not (0.0 < float(self.detection_confidence_threshold) < 1.0):
            raise SensaConfigError("detection_confidence_threshold must be in (0, 1).")
        if not (0.0 < float(self.detection_nms_iou) <= 1.0):
            raise SensaConfigError("detection_nms_iou must be in (0, 1].")
        if self.detection_isolation not in {"inprocess", "subprocess"}:
            raise SensaConfigError(f"Unsupported detection_isolation: {self.detection_isolation!r}")
        if self.speech_enhance_backend not in {
            "auto",
            "c11_spectral",
            "rnnoise_c11",
            "rnnoise_py",
            "rnnoise",
            "afftdn",
        }:
            raise SensaConfigError(f"Unsupported speech_enhance_backend: {self.speech_enhance_backend!r}")
