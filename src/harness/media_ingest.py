"""
Local media ingestion utilities for video attachments (pure ASI / local tools only).

Extracts video metadata (`ffprobe`), spoken audio transcripts (`ffmpeg` + vTalks
Parakeet ASR when available), and keyframe on-screen OCR (`ffmpeg` +
`VisualPerceptionBroker._ocr_image_bytes`). Never imports or uses llama.cpp.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Optional

from .visual_perception import VisualPerceptionBroker
from .world_model import translate_user_path

VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"})
MAX_VIDEO_BYTES = 250 * 1024 * 1024  # 250 MB safety cap


def _format_timestamp(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _probe_video(ffprobe_bin: str, video_path: Path, timeout_s: float = 10.0) -> dict[str, Any]:
    """Read container/stream metadata via ffprobe without failing on missing fields."""
    info: dict[str, Any] = {
        "duration_s": 0.0,
        "width": 0,
        "height": 0,
        "video_codec": "",
        "audio_codec": "",
        "has_audio": False,
        "has_video": False,
    }
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            return info
        payload = json.loads(proc.stdout)
        fmt = payload.get("format") or {}
        try:
            info["duration_s"] = max(0.0, float(fmt.get("duration") or 0.0))
        except (TypeError, ValueError):
            info["duration_s"] = 0.0
        for stream in payload.get("streams") or []:
            if not isinstance(stream, dict):
                continue
            ctype = stream.get("codec_type")
            if ctype == "video" and not info["has_video"]:
                info["has_video"] = True
                info["width"] = int(stream.get("width") or 0)
                info["height"] = int(stream.get("height") or 0)
                info["video_codec"] = str(stream.get("codec_name") or "")
                if info["duration_s"] <= 0.0:
                    try:
                        info["duration_s"] = max(0.0, float(stream.get("duration") or 0.0))
                    except (TypeError, ValueError):
                        pass
            elif ctype == "audio" and not info["has_audio"]:
                info["has_audio"] = True
                info["audio_codec"] = str(stream.get("codec_name") or "")
    except Exception:
        pass
    return info


def extract_video_context(
    raw_path: str,
    *,
    transcriber: Optional[Any] = None,
    sensa: Optional[Any] = None,
    max_frames: int = 4,
    max_audio_seconds: int = 120,
    vision_enabled: bool = False,
) -> dict[str, Any]:
    """Extract metadata, speech transcript (Parakeet), keyframe OCR, and Sensa visual perception from a local video."""
    resolved_str = translate_user_path(str(raw_path or "").strip())
    video_path = Path(resolved_str).expanduser()
    result: dict[str, Any] = {
        "ok": False,
        "path": str(video_path),
        "filename": video_path.name or str(raw_path),
        "duration_s": 0.0,
        "width": 0,
        "height": 0,
        "video_codec": "",
        "audio_codec": "",
        "has_audio": False,
        "has_video": False,
        "transcript": "",
        "frame_ocr": [],
        "visual_objects": {},
        "track_count": 0,
        "scene_cuts": 0,
        "sensa_backend": None,
        "vision_enabled": bool(vision_enabled),
        "error": None,
    }

    if not str(raw_path or "").strip():
        result["error"] = "Empty video path."
        return result
    if not video_path.is_file():
        result["error"] = f"Video file not found: {video_path}"
        return result
    if video_path.suffix.casefold() not in VIDEO_EXTENSIONS:
        result["error"] = f"Unsupported video format: {video_path.suffix or '(none)'}"
        return result
    try:
        size_bytes = video_path.stat().st_size
    except OSError as exc:
        result["error"] = f"Cannot inspect video file: {exc}"
        return result
    if size_bytes <= 0:
        result["error"] = "Video file is empty."
        return result
    if size_bytes > MAX_VIDEO_BYTES:
        result["error"] = f"Video exceeds {MAX_VIDEO_BYTES // (1024 * 1024)} MB safety limit."
        return result

    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin or not ffprobe_bin:
        result["error"] = "Local ffmpeg/ffprobe tools are not installed."
        return result

    meta = _probe_video(ffprobe_bin, video_path)
    result.update(meta)

    duration_s = float(meta.get("duration_s") or 0.0)
    with tempfile.TemporaryDirectory(prefix="lila-video-") as tmp_dir:
        tmp = Path(tmp_dir)

        # 1. Extract spoken audio -> 16 kHz mono WAV -> local vTalks Parakeet ASR
        if meta.get("has_audio") and transcriber is not None and callable(getattr(transcriber, "transcribe", None)):
            wav_path = tmp / "audio_16k.wav"
            try:
                proc = subprocess.run(
                    [
                        ffmpeg_bin,
                        "-y",
                        "-i",
                        str(video_path),
                        "-t",
                        str(max(1, int(max_audio_seconds))),
                        "-vn",
                        "-ac",
                        "1",
                        "-ar",
                        "16000",
                        "-c:a",
                        "pcm_s16le",
                        str(wav_path),
                    ],
                    capture_output=True,
                    timeout=25.0,
                    check=False,
                )
                if proc.returncode == 0 and wav_path.is_file() and wav_path.stat().st_size > 44:
                    transcript = str(transcriber.transcribe(wav_path) or "").strip()
                    if transcript:
                        result["transcript"] = transcript[:6000]
            except Exception:
                pass

        # 2. Extract evenly spaced keyframe PNG snapshots -> run local OCR on each
        frame_count = max(1, min(int(max_frames), 8))
        if meta.get("has_video", True):
            if duration_s > 0.25:
                timestamps = [
                    round(duration_s * (idx + 0.5) / frame_count, 2)
                    for idx in range(frame_count)
                ]
            else:
                timestamps = [0.0]

            seen_ocr: set[str] = set()
            frame_ocr: list[tuple[str, str]] = []
            for idx, ts in enumerate(timestamps, 1):
                frame_path = tmp / f"frame_{idx}.png"
                try:
                    proc = subprocess.run(
                        [
                            ffmpeg_bin,
                            "-y",
                            "-ss",
                            f"{ts:.2f}",
                            "-i",
                            str(video_path),
                            "-frames:v",
                            "1",
                            "-vf",
                            "scale=min(1280\\,iw):-2",
                            str(frame_path),
                        ],
                        capture_output=True,
                        timeout=12.0,
                        check=False,
                    )
                    if proc.returncode == 0 and frame_path.is_file():
                        img_bytes = frame_path.read_bytes()
                        ocr_text = VisualPerceptionBroker._ocr_image_bytes(img_bytes, timeout_s=4.5).strip()
                        if ocr_text and ocr_text not in seen_ocr:
                            seen_ocr.add(ocr_text)
                            frame_ocr.append((_format_timestamp(ts), ocr_text[:1500]))
                except Exception:
                    continue
            result["frame_ocr"] = frame_ocr

    if sensa is not None and hasattr(sensa, "observe"):
        try:
            obs = sensa.observe(
                video_path,
                fps=2.0,
                max_frames=min(12, max(4, int(max_frames) * 2)),
                detect_scenes=True,
                transcribe=False,
            )
            cls_counts: dict[str, int] = {}
            for det in getattr(obs, "detections", ()):
                lbl = str(getattr(det, "label", "") or "")
                if lbl and lbl != "moving_region":
                    cls_counts[lbl] = cls_counts.get(lbl, 0) + 1
            result["visual_objects"] = cls_counts
            result["track_count"] = len(getattr(obs, "tracks", ()))
            result["scene_cuts"] = max(0, len(getattr(obs, "scenes", ())) - 1)
            backends = getattr(obs, "backends_used", {}) or {}
            result["sensa_backend"] = backends.get("tracking") or backends.get("vision")
        except Exception:
            pass

    result["ok"] = True
    return result


def extract_image_context(
    image_bytes: bytes,
    *,
    sensa: Optional[Any] = None,
    filename: str = "image",
) -> dict[str, Any]:
    """Extract dimensions, dominant colors, and Sensa object detections from raw image bytes."""
    out: dict[str, Any] = {
        "ok": False,
        "filename": str(filename or "image"),
        "width": 0,
        "height": 0,
        "dominant_colors": [],
        "detections": [],
        "backend": None,
    }
    if sensa is None or not image_bytes:
        return out
    try:
        with tempfile.TemporaryDirectory(prefix="lila-img-") as tmp_dir:
            tmp_path = Path(tmp_dir) / "input.bin"
            tmp_path.write_bytes(image_bytes)
            imeta = sensa.vision.inspect_image(tmp_path)
            cols = sensa.vision.extract_dominant_colors(tmp_path, k=4)
            dets = sensa.vision.detect(tmp_path, max_regions=15)
            out["ok"] = True
            out["width"] = imeta.width
            out["height"] = imeta.height
            out["dominant_colors"] = [list(c) for c in cols]
            out["backend"] = dets[0].backend if dets else ("onnx_yolox" if sensa.vision.has_object_detector() else "saliency_cpu")
            out["detections"] = [
                {
                    "label": d.label,
                    "confidence": d.confidence,
                    "bbox": [d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2],
                    "backend": d.backend,
                }
                for d in dets
            ]
    except Exception:
        pass
    return out


def format_image_context_block(info: dict[str, Any], index: int = 1) -> str:
    """Format Sensa image detections and colors for LLM prompt augmentation."""
    if not info.get("ok"):
        return ""
    dims = f"{info.get('width', 0)}x{info.get('height', 0)}"
    dets = list(info.get("detections") or [])
    cls_counts: dict[str, int] = {}
    top_items: list[str] = []
    for d in dets:
        lbl = str(d.get("label") or "object")
        cls_counts[lbl] = cls_counts.get(lbl, 0) + 1
        if len(top_items) < 6:
            top_items.append(f"{lbl} ({float(d.get('confidence', 0.0)):.2f}) at {d.get('bbox')}")
    summary = ", ".join(f"{k} x{v}" for k, v in cls_counts.items()) if cls_counts else "none"
    lines = [
        f"[Attached image #{index} Sensa perception ({dims}, backend={info.get('backend')})]",
        f"Detected objects summary: {summary}",
    ]
    if top_items:
        lines.append("Top detections: " + "; ".join(top_items))
    return "\n".join(lines)


def format_video_context_block(info: dict[str, Any]) -> str:
    """Render extracted video metadata, transcript, Sensa visual perception, and keyframe OCR."""
    name = str(info.get("filename") or info.get("path") or "video")
    if not info.get("ok"):
        err = str(info.get("error") or "unknown error")
        return f"[Attached video '{name}' could not be processed: {err}]"

    dims = (
        f"{info['width']}x{info['height']}"
        if info.get("width") and info.get("height")
        else "unknown resolution"
    )
    dur = f"{float(info.get('duration_s') or 0.0):.1f}s"
    parts = [f"[Attached video: {name} | duration={dur}, resolution={dims}]"]

    transcript = str(info.get("transcript") or "").strip()
    if transcript:
        parts.append(f"[Video spoken audio transcript]\n{transcript}")
    elif info.get("has_audio"):
        parts.append("[Video spoken audio transcript]\n(no recognizable speech extracted)")

    vis_objs = dict(info.get("visual_objects") or {})
    if info.get("sensa_backend") or vis_objs or info.get("track_count") or info.get("scene_cuts"):
        obj_txt = ", ".join(f"{k} x{v}" for k, v in sorted(vis_objs.items(), key=lambda kv: kv[1], reverse=True)[:8]) or "motion/salient regions only"
        parts.append(
            f"[Video Sensa visual & tracking summary (backend={info.get('sensa_backend')})]\n"
            f"tracks={int(info.get('track_count') or 0)}, scene_cuts={int(info.get('scene_cuts') or 0)}, "
            f"object_observations: {obj_txt}"
        )

    frame_ocr = list(info.get("frame_ocr") or [])
    if frame_ocr:
        ocr_lines = [f"[{ts}] {txt}" for ts, txt in frame_ocr]
        parts.append("[Video keyframe on-screen OCR text]\n" + "\n\n".join(ocr_lines))

    if not info.get("vision_enabled") and not vis_objs:
        parts.append(
            "[Video inspection note: Your active ASI runtime does not currently load a C pixel vision encoder. "
            "Use the video metadata, spoken audio transcript, and keyframe OCR text above; tell the user honestly "
            "if a question requires seeing non-text visual details you cannot observe.]"
        )
    return "\n\n".join(parts)
