"""Sensa CPU-first image/video enhancement with pluggable super-resolution hook."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from PIL import Image, ImageFilter

from ..capabilities import EngineCapability, SensaEngine
from ..config import SensaConfig
from ..errors import MediaValidationError
from ..resources import ResourceBudgetManager, run_media_command

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"})


class EnhancementEngine(SensaEngine):
    """Image/video upscaling, frame-rate interpolation, and spatial video denoising."""

    engine_id = "enhancement"
    version = "0.1.0"

    def __init__(
        self,
        config: SensaConfig,
        budget: ResourceBudgetManager,
        *,
        upscaler: Optional[Callable[[Path, Path, float], Path]] = None,
    ) -> None:
        super().__init__()
        self._config = config
        self._budget = budget
        self._upscaler = upscaler

    def describe(self) -> EngineCapability:
        missing_bins = self.probe_binaries((self._config.ffmpeg_bin,))
        missing_pkgs = self.probe_packages(("PIL",))
        missing = missing_bins + missing_pkgs
        return EngineCapability(
            engine_id=self.engine_id,
            version=self.version,
            summary="CPU-first image/video Lanczos upscaling, minterpolate FPS boosting, and hqdn3d denoising.",
            operations=("upscale", "interpolate_fps", "denoise_video"),
            required_binaries=(self._config.ffmpeg_bin,),
            optional_packages=("PIL", "realesrgan", "rife"),
            estimated_ram_mb=128,
            gpu_optional=True,
            available=len(missing) == 0,
            missing_dependencies=missing,
        )

    def upscale(
        self,
        media_path: Path | str,
        output_path: Path | str,
        *,
        scale: float = 2.0,
        method: str = "lanczos",
        sharpen: bool = True,
    ) -> Path:
        """Upscale an image (Pillow) or video (FFmpeg), or delegate to a plugged-in upscaler."""
        self._budget.ensure_loaded(self)
        src = Path(media_path)
        if not src.is_file():
            raise MediaValidationError(f"Media file does not exist: {src}")
        if float(scale) <= 0:
            raise MediaValidationError("scale must be positive.")

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if self._upscaler is not None:
            return Path(self._upscaler(src, out, float(scale)))

        if src.suffix.lower() in IMAGE_EXTENSIONS:
            resample = (
                Image.Resampling.BICUBIC if method.lower() == "bicubic" else Image.Resampling.LANCZOS
            )
            with Image.open(src) as img:
                rgb = img.convert("RGB")
                new_w = max(2, int(round(rgb.width * float(scale))))
                new_h = max(2, int(round(rgb.height * float(scale))))
                up = rgb.resize((new_w, new_h), resample)
                if sharpen:
                    up = up.filter(ImageFilter.UnsharpMask(radius=1.0, percent=80, threshold=2))
                up.save(out)
            return out

        flags = "bicubic" if method.lower() == "bicubic" else "lanczos"
        vf = f"scale=trunc(iw*{float(scale):.4f}/2)*2:trunc(ih*{float(scale):.4f}/2)*2:flags={flags}"
        if sharpen:
            vf = f"{vf},unsharp=3:3:0.5:3:3:0.0"

        run_media_command(
            [
                self._config.ffmpeg_bin,
                "-y",
                "-v",
                "error",
                *self._budget.ffmpeg_thread_args(),
                "-i",
                str(src),
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-c:a",
                "copy",
                str(out),
            ],
            timeout=self._config.command_timeout_sec,
        )
        return out

    def interpolate_fps(
        self,
        video_path: Path | str,
        output_path: Path | str,
        *,
        target_fps: int = 60,
        mode: str = "blend",
    ) -> Path:
        """Increase video frame rate cleanly via FFmpeg minterpolate."""
        self._budget.ensure_loaded(self)
        src = Path(video_path)
        if not src.is_file():
            raise MediaValidationError(f"Video file does not exist: {src}")
        if int(target_fps) <= 0:
            raise MediaValidationError("target_fps must be positive.")
        mi_mode = mode.strip().lower()
        if mi_mode not in {"blend", "dup", "mci"}:
            raise MediaValidationError("mode must be one of: blend, dup, mci.")

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        run_media_command(
            [
                self._config.ffmpeg_bin,
                "-y",
                "-v",
                "error",
                *self._budget.ffmpeg_thread_args(),
                "-i",
                str(src),
                "-vf",
                f"minterpolate=fps={int(target_fps)}:mi_mode={mi_mode}",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "21",
                "-c:a",
                "copy",
                str(out),
            ],
            timeout=self._config.command_timeout_sec,
        )
        return out

    def denoise_video(
        self,
        video_path: Path | str,
        output_path: Path | str,
        *,
        strength: float = 4.0,
    ) -> Path:
        """Apply fast spatial-temporal video denoising via FFmpeg hqdn3d."""
        self._budget.ensure_loaded(self)
        src = Path(video_path)
        if not src.is_file():
            raise MediaValidationError(f"Video file does not exist: {src}")
        if float(strength) <= 0:
            raise MediaValidationError("strength must be positive.")

        s = float(strength)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        run_media_command(
            [
                self._config.ffmpeg_bin,
                "-y",
                "-v",
                "error",
                *self._budget.ffmpeg_thread_args(),
                "-i",
                str(src),
                "-vf",
                f"hqdn3d={s:.2f}:{s * 0.75:.2f}:{s * 1.5:.2f}:{s * 1.1:.2f}",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "21",
                "-c:a",
                "copy",
                str(out),
            ],
            timeout=self._config.command_timeout_sec,
        )
        return out
