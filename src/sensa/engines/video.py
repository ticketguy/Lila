"""Sensa video inspection, frame extraction, scene detection, trimming, and transcoding."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Optional

from ..capabilities import EngineCapability, SensaEngine
from ..config import SensaConfig
from ..errors import MediaValidationError
from ..resources import ResourceBudgetManager, run_media_command


@dataclass(frozen=True)
class VideoMetadata:
    """Structured metadata extracted by ffprobe."""

    path: str
    duration_sec: float
    width: int
    height: int
    fps: float
    video_codec: str
    audio_codec: Optional[str]
    has_audio: bool
    size_bytes: int
    bit_rate: int


@dataclass(frozen=True)
class SceneCut:
    """Detected visual scene boundary timestamp and change score."""

    index: int
    timestamp_sec: float
    score: float


def _parse_rate(raw: str) -> float:
    text = str(raw or "").strip()
    if not text or text == "0/0":
        return 0.0
    if "/" in text:
        num, den = text.split("/", 1)
        try:
            d = float(den)
            return float(num) / d if d > 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


def _validate_existing_file(path: Path | str) -> Path:
    resolved = Path(path)
    if not resolved.is_file():
        raise MediaValidationError(f"Media file does not exist: {resolved}")
    return resolved


class VideoEngine(SensaEngine):
    """FFmpeg/FFprobe-backed video processing engine."""

    engine_id = "video"
    version = "0.1.0"

    _SCD_TIME_RE = re.compile(r"lavfi\.scd\.time:\s*([0-9]+(?:\.[0-9]+)?)")
    _SCD_SCORE_RE = re.compile(r"lavfi\.scd\.score:\s*([0-9]+(?:\.[0-9]+)?)")

    def __init__(self, config: SensaConfig, budget: ResourceBudgetManager) -> None:
        super().__init__()
        self._config = config
        self._budget = budget

    def describe(self) -> EngineCapability:
        missing = self.probe_binaries((self._config.ffmpeg_bin, self._config.ffprobe_bin))
        return EngineCapability(
            engine_id=self.engine_id,
            version=self.version,
            summary="Video metadata inspection, frame extraction, scene cuts, trimming, and transcoding via FFmpeg/FFprobe.",
            operations=(
                "inspect",
                "extract_frames",
                "extract_frame_at",
                "detect_scenes",
                "trim",
                "transcode",
            ),
            required_binaries=(self._config.ffmpeg_bin, self._config.ffprobe_bin),
            optional_packages=(),
            estimated_ram_mb=96,
            gpu_optional=True,
            available=len(missing) == 0,
            missing_dependencies=missing,
        )

    def inspect(self, media_path: Path | str) -> VideoMetadata:
        """Inspect container and stream metadata for a video file."""
        self._budget.ensure_loaded(self)
        path = _validate_existing_file(media_path)
        res = run_media_command(
            [
                self._config.ffprobe_bin,
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(path),
            ],
            timeout=self._config.command_timeout_sec,
        )
        try:
            payload = json.loads(res.stdout or "{}")
        except json.JSONDecodeError as exc:
            raise MediaValidationError(f"Invalid ffprobe JSON output for {path}") from exc

        streams = payload.get("streams") or []
        fmt = payload.get("format") or {}
        vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
        astream = next((s for s in streams if s.get("codec_type") == "audio"), None)
        if vstream is None:
            raise MediaValidationError(f"No video stream found in: {path}")

        duration = float(fmt.get("duration") or vstream.get("duration") or 0.0)
        fps = _parse_rate(vstream.get("avg_frame_rate") or vstream.get("r_frame_rate") or "0")
        size_bytes = int(fmt.get("size") or path.stat().st_size)
        bit_rate = int(fmt.get("bit_rate") or vstream.get("bit_rate") or 0)
        return VideoMetadata(
            path=str(path),
            duration_sec=duration,
            width=int(vstream.get("width") or 0),
            height=int(vstream.get("height") or 0),
            fps=round(fps, 4),
            video_codec=str(vstream.get("codec_name") or "unknown"),
            audio_codec=str(astream.get("codec_name")) if astream else None,
            has_audio=astream is not None,
            size_bytes=size_bytes,
            bit_rate=bit_rate,
        )

    def extract_frames(
        self,
        media_path: Path | str,
        output_dir: Path | str,
        *,
        fps: float = 1.0,
        max_frames: Optional[int] = None,
        width: Optional[int] = None,
        image_format: str = "jpg",
    ) -> list[Path]:
        """Extract bounded frames at a target FPS into output_dir."""
        self._budget.ensure_loaded(self)
        path = _validate_existing_file(media_path)
        if fps <= 0:
            raise MediaValidationError("fps must be positive.")
        limit = int(max_frames if max_frames is not None else self._config.max_frames_default)
        if limit <= 0:
            raise MediaValidationError("max_frames must be positive.")
        fmt = str(image_format or "jpg").strip().lower().lstrip(".")
        if fmt not in {"jpg", "jpeg", "png"}:
            raise MediaValidationError(f"Unsupported frame format '{image_format}'.")

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        pattern = out_dir / f"frame_%05d.{fmt}"

        vf_parts = [f"fps={fps:.6g}"]
        if width is not None:
            if int(width) <= 0:
                raise MediaValidationError("width must be positive.")
            vf_parts.append(f"scale={int(width)}:-2")

        cmd = [
            self._config.ffmpeg_bin,
            "-y",
            "-v",
            "error",
            *self._budget.ffmpeg_thread_args(),
            "-i",
            str(path),
            "-vf",
            ",".join(vf_parts),
            "-frames:v",
            str(limit),
        ]
        if fmt in {"jpg", "jpeg"}:
            cmd.extend(["-q:v", "2"])
        cmd.append(str(pattern))

        run_media_command(cmd, timeout=self._config.command_timeout_sec)
        frames = sorted(out_dir.glob(f"frame_*.{fmt}"))
        return frames[:limit]

    def extract_frame_at(
        self,
        media_path: Path | str,
        timestamp_sec: float,
        output_path: Path | str,
    ) -> Path:
        """Extract a single frame nearest to timestamp_sec."""
        self._budget.ensure_loaded(self)
        path = _validate_existing_file(media_path)
        if timestamp_sec < 0:
            raise MediaValidationError("timestamp_sec must be non-negative.")
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        run_media_command(
            [
                self._config.ffmpeg_bin,
                "-y",
                "-v",
                "error",
                *self._budget.ffmpeg_thread_args(),
                "-ss",
                f"{float(timestamp_sec):.3f}",
                "-i",
                str(path),
                "-frames:v",
                "1",
                str(out),
            ],
            timeout=self._config.command_timeout_sec,
        )
        if not out.is_file():
            raise MediaValidationError(f"Failed to extract frame at {timestamp_sec}s from {path}")
        return out

    def detect_scenes(
        self,
        media_path: Path | str,
        *,
        threshold: float = 0.15,
        max_scenes: int = 100,
    ) -> list[SceneCut]:
        """Detect scene cuts using FFmpeg scdet filter."""
        self._budget.ensure_loaded(self)
        path = _validate_existing_file(media_path)
        if not (0.0 < float(threshold) <= 1.0):
            raise MediaValidationError("threshold must be in (0, 1].")
        if int(max_scenes) <= 0:
            raise MediaValidationError("max_scenes must be positive.")

        res = run_media_command(
            [
                self._config.ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "info",
                *self._budget.ffmpeg_thread_args(),
                "-i",
                str(path),
                "-vf",
                f"scdet=threshold={float(threshold) * 100.0:.2f}",
                "-f",
                "null",
                "-",
            ],
            timeout=self._config.command_timeout_sec,
        )

        cuts: list[SceneCut] = []
        pending_score: Optional[float] = None
        for line in res.stderr.splitlines():
            score_match = self._SCD_SCORE_RE.search(line)
            if score_match:
                pending_score = float(score_match.group(1))
            time_match = self._SCD_TIME_RE.search(line)
            if time_match:
                ts = float(time_match.group(1))
                score = pending_score if pending_score is not None else float(threshold) * 100.0
                cuts.append(SceneCut(index=len(cuts), timestamp_sec=round(ts, 4), score=round(score, 4)))
                pending_score = None
                if len(cuts) >= max_scenes:
                    break
        return cuts

    def trim(
        self,
        media_path: Path | str,
        start_sec: float,
        end_sec: float,
        output_path: Path | str,
        *,
        reencode: bool = True,
    ) -> Path:
        """Trim a clip between start_sec and end_sec."""
        self._budget.ensure_loaded(self)
        path = _validate_existing_file(media_path)
        if start_sec < 0 or end_sec <= start_sec:
            raise MediaValidationError("Requires 0 <= start_sec < end_sec.")
        duration = float(end_sec) - float(start_sec)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            self._config.ffmpeg_bin,
            "-y",
            "-v",
            "error",
            *self._budget.ffmpeg_thread_args(),
            "-ss",
            f"{float(start_sec):.3f}",
            "-t",
            f"{duration:.3f}",
            "-i",
            str(path),
        ]
        if reencode:
            cmd.extend(["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "aac"])
        else:
            cmd.extend(["-c", "copy"])
        cmd.append(str(out))
        run_media_command(cmd, timeout=self._config.command_timeout_sec)
        return out

    def transcode(
        self,
        media_path: Path | str,
        output_path: Path | str,
        *,
        video_codec: str = "libx264",
        audio_codec: str = "aac",
        crf: int = 23,
        width: Optional[int] = None,
    ) -> Path:
        """Transcode video with bounded CPU threads and optional scaling."""
        self._budget.ensure_loaded(self)
        path = _validate_existing_file(media_path)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            self._config.ffmpeg_bin,
            "-y",
            "-v",
            "error",
            *self._budget.ffmpeg_thread_args(),
            "-i",
            str(path),
        ]
        if width is not None:
            if int(width) <= 0:
                raise MediaValidationError("width must be positive.")
            cmd.extend(["-vf", f"scale={int(width)}:-2"])
        cmd.extend(["-c:v", str(video_codec), "-preset", "veryfast", "-crf", str(int(crf))])
        if audio_codec:
            cmd.extend(["-c:a", str(audio_codec)])
        else:
            cmd.append("-an")
        cmd.append(str(out))
        run_media_command(cmd, timeout=self._config.command_timeout_sec)
        return out
