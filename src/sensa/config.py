"""Configuration and resource budgets for standalone Sensa."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Optional

from .errors import SensaConfigError


@dataclass
class SensaConfig:
    """CPU-first, low-RAM configuration for Sensa media engines."""

    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    work_dir: Optional[Path] = None
    max_threads: int = 2
    max_memory_mb: int = 1024
    max_resident_engines: int = 2
    command_timeout_sec: float = 120.0
    max_frames_default: int = 30
    vlm_patch_multiple: int = 32
    vlm_min_pixels: int = 65_536
    vlm_max_pixels: int = 1_048_576
    prefer_gpu: bool = False

    def __post_init__(self) -> None:
        if not str(self.ffmpeg_bin or "").strip():
            raise SensaConfigError("ffmpeg_bin must not be empty.")
        if not str(self.ffprobe_bin or "").strip():
            raise SensaConfigError("ffprobe_bin must not be empty.")
        if self.work_dir is None:
            self.work_dir = Path(tempfile.gettempdir()) / "sensa_work"
        else:
            self.work_dir = Path(self.work_dir)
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
