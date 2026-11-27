"""Optional thin Harness capability adapter for standalone Sensa Media Intelligence."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from typing import Any, Optional, Sequence

from src.capability_engine.models import CapabilityBundle, SkillSpec, estimate_token_count
from src.capability_engine.providers import ExternalProviderRegistry, ProviderRegistration
from src.sensa import Sensa, SensaConfig, SpeechTranscriber
from src.sensa.errors import SensaError

from .tools import Tool, ToolArg, ToolRegistry, ToolResult

_SENSA_WORKFLOW_INSTRUCTIONS = """Use Sensa tools to perceive and process media:
1. Run `sensa_observe` for unified structured perception (objects, tracks, scene cuts, audio events, provenance).
2. Use `sensa_detect_objects` for image object localization (`onnx_yolox` + CPU saliency fallback) or `sensa_track_objects` for video multi-object tracking.
3. Run `sensa_inspect_media` to verify streams, dimensions, duration, and audio availability.
4. Use `sensa_extract_frames` with bounded `fps` and `max_frames` for visual sampling or VLM 32px preparation.
5. Use `sensa_detect_scenes` to find cut timestamps before trimming clips.
6. Use `sensa_prepare_audio` to extract 16 kHz mono WAV, enhance speech, denoise, or normalize audio.
7. Use `sensa_subtitles` to generate or burn in SRT/ASS captions."""


def _compute_digest(text: str) -> str:
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()


class SensaCapabilityProvider:
    """CapabilityProvider exposing standalone Sensa workflows to Harness without coupling."""

    provider_id = "sensa"
    version = "0.2.0"

    def __init__(
        self,
        *,
        sensa_config: Optional[SensaConfig] = None,
        transcriber: Optional[SpeechTranscriber] = None,
    ) -> None:
        self._sensa = Sensa(sensa_config, transcriber=transcriber)

    @property
    def sensa(self) -> Sensa:
        return self._sensa

    def close(self) -> None:
        self._sensa.close()

    def describe_skills(self) -> tuple[SkillSpec, ...]:
        tokens = estimate_token_count(_SENSA_WORKFLOW_INSTRUCTIONS)
        return (
            SkillSpec(
                skill_id="sensa_media_workflows",
                version=self.version,
                title="Sensa Media Intelligence Workflows",
                summary="Inspect video/audio streams, extract bounded frames, detect scene cuts, prepare audio, and author subtitles.",
                instructions_markdown=_SENSA_WORKFLOW_INSTRUCTIONS,
                content_digest=_compute_digest(_SENSA_WORKFLOW_INSTRUCTIONS),
                tags=("media", "video", "audio", "subtitles", "vision", "sensa"),
                recommended_tools=(
                    "sensa_observe",
                    "sensa_detect_objects",
                    "sensa_track_objects",
                    "sensa_inspect_media",
                    "sensa_extract_frames",
                    "sensa_detect_scenes",
                    "sensa_prepare_audio",
                    "sensa_subtitles",
                ),
                estimated_tokens=tokens,
                origin="provider:sensa",
            ),
        )

    def describe_bundles(self) -> tuple[CapabilityBundle, ...]:
        return (
            CapabilityBundle(
                capability_id="media_intelligence",
                version=self.version,
                title="Sensa Media Intelligence",
                summary="CPU-first audiovisual observation, object detection, Kalman+Re-ID tracking, scene detection, audio enhancement, and subtitles.",
                skill_ids=("sensa_media_workflows",),
                tool_names=(
                    "sensa_observe",
                    "sensa_detect_objects",
                    "sensa_track_objects",
                    "sensa_inspect_media",
                    "sensa_extract_frames",
                    "sensa_detect_scenes",
                    "sensa_prepare_audio",
                    "sensa_subtitles",
                ),
                tags=("media", "video", "audio", "subtitles", "vision", "tracking", "sensa"),
                trigger_phrases=(
                    "observe media",
                    "detect objects",
                    "track objects",
                    "inspect video",
                    "extract frames",
                    "detect scenes",
                    "prepare audio",
                    "generate subtitles",
                ),
                estimated_total_tokens=estimate_token_count(_SENSA_WORKFLOW_INSTRUCTIONS) + 220,
                origin="provider:sensa",
                auto_activate_allowed=False,
                risk_tier="moderate",
            ),
        )

    def _tool_inspect_media(self, media_path: str, kind: str = "auto") -> ToolResult:
        try:
            p = Path(media_path)
            sel = str(kind or "auto").strip().lower()
            payload: dict[str, Any] = {"path": str(p)}
            if sel in {"image", "img"} or (sel == "auto" and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}):
                payload["image"] = asdict(self._sensa.vision.inspect_image(p))
            elif sel == "audio" or (sel == "auto" and p.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg", ".m4a"}):
                payload["audio"] = asdict(self._sensa.audio.inspect_audio(p))
            else:
                vmeta = self._sensa.video.inspect(p)
                payload["video"] = asdict(vmeta)
                if vmeta.has_audio:
                    payload["audio"] = asdict(self._sensa.audio.inspect_audio(p))
            return ToolResult(True, json.dumps(payload, indent=2), data=payload)
        except SensaError as exc:
            return ToolResult(False, "", error=str(exc))

    def _tool_extract_frames(
        self,
        media_path: str,
        output_dir: str,
        fps: float = 1.0,
        max_frames: int = 10,
        width: Optional[int] = None,
    ) -> ToolResult:
        try:
            frames = self._sensa.video.extract_frames(
                media_path,
                output_dir,
                fps=float(fps),
                max_frames=int(max_frames),
                width=int(width) if width is not None else None,
            )
            paths = [str(f) for f in frames]
            return ToolResult(
                True,
                f"Extracted {len(paths)} frame(s) to {output_dir}.",
                data={"frames": paths, "count": len(paths)},
            )
        except SensaError as exc:
            return ToolResult(False, "", error=str(exc))

    def _tool_detect_scenes(
        self,
        media_path: str,
        threshold: float = 0.15,
        max_scenes: int = 100,
    ) -> ToolResult:
        try:
            cuts = self._sensa.video.detect_scenes(
                media_path,
                threshold=float(threshold),
                max_scenes=int(max_scenes),
            )
            data = [asdict(c) for c in cuts]
            return ToolResult(True, json.dumps(data, indent=2), data={"scenes": data})
        except SensaError as exc:
            return ToolResult(False, "", error=str(exc))

    def _tool_prepare_audio(
        self,
        media_path: str,
        output_path: str,
        operation: str = "extract",
    ) -> ToolResult:
        try:
            op = str(operation or "extract").strip().lower()
            if op == "extract":
                out = self._sensa.audio.extract_audio(media_path, output_path)
            elif op == "denoise":
                out = self._sensa.audio.denoise(media_path, output_path)
            elif op == "enhance_speech":
                out = self._sensa.audio.enhance_speech(media_path, output_path)
            elif op == "normalize":
                out = self._sensa.audio.normalize(media_path, output_path)
            else:
                return ToolResult(False, "", error=f"Unsupported audio operation '{operation}'.")
            return ToolResult(True, f"Audio written to {out}", data={"output_path": str(out), "operation": op})
        except SensaError as exc:
            return ToolResult(False, "", error=str(exc))

    def _tool_observe(
        self,
        media_path: str,
        fps: float = 2.0,
        max_frames: int = 16,
        transcribe: bool = False,
    ) -> ToolResult:
        try:
            report = self._sensa.observe(
                media_path,
                fps=float(fps),
                max_frames=int(max_frames),
                transcribe=bool(transcribe),
            )
            return ToolResult(True, report.to_json(indent=2), data=report.to_dict())
        except SensaError as exc:
            return ToolResult(False, "", error=str(exc))

    def _tool_detect_objects(
        self,
        image_path: str,
        max_regions: int = 25,
        backend: str = "auto",
    ) -> ToolResult:
        try:
            dets = self._sensa.vision.detect(
                image_path,
                max_regions=int(max_regions),
                backend=str(backend or "auto"),
            )
            payload = {
                "path": str(image_path),
                "count": len(dets),
                "detections": [
                    {
                        "label": d.label,
                        "confidence": d.confidence,
                        "bbox": [d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2],
                        "backend": d.backend,
                    }
                    for d in dets
                ],
            }
            return ToolResult(True, json.dumps(payload, indent=2), data=payload)
        except SensaError as exc:
            return ToolResult(False, "", error=str(exc))

    def _tool_track_objects(
        self,
        video_path: str,
        fps: float = 2.0,
        max_frames: int = 30,
        mode: str = "auto",
    ) -> ToolResult:
        try:
            res = self._sensa.tracking.track(
                video_path,
                fps=float(fps),
                max_frames=int(max_frames),
                mode=str(mode or "auto"),
            )
            payload = {
                "path": str(video_path),
                "backend": res.backend,
                "sampled_frames": res.sampled_frames,
                "track_count": len(res.tracks),
                "tracks": [
                    {
                        "track_id": tr.track_id,
                        "label": tr.label,
                        "start_frame": tr.start_frame,
                        "end_frame": tr.end_frame,
                        "point_count": len(tr.points),
                        "reid_recoveries": tr.reid_recoveries,
                    }
                    for tr in res.tracks
                ],
            }
            return ToolResult(True, json.dumps(payload, indent=2), data=payload)
        except SensaError as exc:
            return ToolResult(False, "", error=str(exc))

    def _tool_subtitles(
        self,
        text: str,
        output_path: str,
        fmt: str = "srt",
        duration_sec: Optional[float] = None,
    ) -> ToolResult:
        try:
            cues = self._sensa.subtitles.generate(
                text,
                duration_sec=float(duration_sec) if duration_sec is not None else None,
            )
            clean_fmt = str(fmt or "srt").strip().lower().lstrip(".")
            if clean_fmt == "ass":
                out = self._sensa.subtitles.write_ass(cues, output_path)
            elif clean_fmt == "srt":
                out = self._sensa.subtitles.write_srt(cues, output_path)
            else:
                return ToolResult(False, "", error=f"Unsupported subtitle format '{fmt}'.")
            return ToolResult(
                True,
                f"Wrote {len(cues)} {clean_fmt.upper()} cue(s) to {out}.",
                data={"output_path": str(out), "cue_count": len(cues), "format": clean_fmt},
            )
        except SensaError as exc:
            return ToolResult(False, "", error=str(exc))

    def register_tools(self, tool_registry: ToolRegistry) -> None:
        """Idempotently register all Sensa media tools on a Harness ToolRegistry."""
        tools = (
            Tool(
                name="sensa_observe",
                description="Run structured provenance-backed perception (detections, tracks, scenes, audio events) on an image or video.",
                args=[
                    ToolArg("media_path", "path", "Path to image or video file"),
                    ToolArg("fps", "float", "Video sampling FPS", required=False, default=2.0),
                    ToolArg("max_frames", "int", "Maximum video frames to sample", required=False, default=16),
                    ToolArg("transcribe", "bool", "Also transcribe video speech via vTalks if available", required=False, default=False),
                ],
                execute=self._tool_observe,
                category="media",
            ),
            Tool(
                name="sensa_detect_objects",
                description="Detect labeled objects (ONNX YOLOX) or salient regions in an image via Sensa VisionEngine.",
                args=[
                    ToolArg("image_path", "path", "Path to image file"),
                    ToolArg("max_regions", "int", "Maximum detections to return", required=False, default=25),
                    ToolArg("backend", "string", "Backend: auto, onnx_yolox, or saliency_cpu", required=False, default="auto"),
                ],
                execute=self._tool_detect_objects,
                category="media",
            ),
            Tool(
                name="sensa_track_objects",
                description="Track objects across video frames with Kalman prediction, Hungarian association, camera compensation, and Re-ID.",
                args=[
                    ToolArg("video_path", "path", "Path to video file"),
                    ToolArg("fps", "float", "Sampling frames per second", required=False, default=2.0),
                    ToolArg("max_frames", "int", "Maximum frames to track", required=False, default=30),
                    ToolArg("mode", "string", "Tracking mode: auto, detection, or motion", required=False, default="auto"),
                ],
                execute=self._tool_track_objects,
                category="media",
            ),
            Tool(
                name="sensa_inspect_media",
                description="Inspect video, audio, or image metadata and statistics via Sensa.",
                args=[
                    ToolArg("media_path", "path", "Path to the media file to inspect"),
                    ToolArg("kind", "string", "Media kind hint: auto, video, audio, or image", required=False, default="auto"),
                ],
                execute=self._tool_inspect_media,
                category="media",
            ),
            Tool(
                name="sensa_extract_frames",
                description="Extract bounded frames from a video file using Sensa VideoEngine.",
                args=[
                    ToolArg("media_path", "path", "Source video path"),
                    ToolArg("output_dir", "path", "Directory where frames should be written"),
                    ToolArg("fps", "float", "Sampling frames per second", required=False, default=1.0),
                    ToolArg("max_frames", "int", "Maximum frames to extract", required=False, default=10),
                    ToolArg("width", "int", "Optional scaled frame width", required=False, default=None),
                ],
                execute=self._tool_extract_frames,
                category="media",
            ),
            Tool(
                name="sensa_detect_scenes",
                description="Detect visual scene cut timestamps in a video via Sensa.",
                args=[
                    ToolArg("media_path", "path", "Source video path"),
                    ToolArg("threshold", "float", "Scene change threshold in (0, 1]", required=False, default=0.15),
                    ToolArg("max_scenes", "int", "Maximum cuts to return", required=False, default=100),
                ],
                execute=self._tool_detect_scenes,
                category="media",
            ),
            Tool(
                name="sensa_prepare_audio",
                description="Extract 16kHz mono WAV, denoise, or loudnorm-normalize audio via Sensa.",
                args=[
                    ToolArg("media_path", "path", "Input audio or video file"),
                    ToolArg("output_path", "path", "Output audio path"),
                    ToolArg("operation", "string", "One of: extract, denoise, normalize", required=False, default="extract"),
                ],
                execute=self._tool_prepare_audio,
                category="media",
            ),
            Tool(
                name="sensa_subtitles",
                description="Generate SRT or ASS subtitles from transcript text via Sensa.",
                args=[
                    ToolArg("text", "string", "Transcript or caption text"),
                    ToolArg("output_path", "path", "Destination .srt or .ass path"),
                    ToolArg("fmt", "string", "Subtitle format: srt or ass", required=False, default="srt"),
                    ToolArg("duration_sec", "float", "Optional total duration in seconds", required=False, default=None),
                ],
                execute=self._tool_subtitles,
                category="media",
            ),
        )
        for tool in tools:
            if tool_registry.get(tool.name) is None:
                tool_registry.register(tool)


def attach_sensa_provider(
    external_provider_registry: ExternalProviderRegistry,
    *,
    tool_registry: Optional[ToolRegistry] = None,
    sensa_config: Optional[SensaConfig] = None,
    transcriber: Optional[SpeechTranscriber] = None,
    allow_auto_activate: bool = False,
    actor: str = "owner",
) -> tuple[SensaCapabilityProvider, ProviderRegistration]:
    """Attach Sensa as an optional standalone CapabilityProvider on Harness."""
    provider = SensaCapabilityProvider(sensa_config=sensa_config, transcriber=transcriber)
    registration = external_provider_registry.register_provider(
        provider,
        tool_registry=tool_registry,
        allow_auto_activate=allow_auto_activate,
        actor=actor,
    )
    return provider, registration


def detach_sensa_provider(
    external_provider_registry: ExternalProviderRegistry,
    *,
    session_ids: Sequence[str] = ("default",),
    actor: str = "owner",
) -> bool:
    """Detach Sensa cleanly from an ExternalProviderRegistry."""
    return external_provider_registry.unregister_provider(
        SensaCapabilityProvider.provider_id,
        session_ids=session_ids,
        actor=actor,
    )
