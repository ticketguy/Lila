"""Public standalone facade for Sensa Media Intelligence."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Optional

from .capabilities import EngineCapability, SensaEngine
from .config import SensaConfig
from .engines.audio import AudioEngine, SpeechTranscriber
from .engines.enhancement import EnhancementEngine
from .engines.subtitles import SubtitleEngine
from .engines.tracking import TrackingEngine
from .engines.video import VideoEngine
from .engines.vision import VisionEngine
from .errors import MediaValidationError
from .observations import (
    AudioObservation,
    DetectionObservation,
    EvidenceProvenance,
    MediaEvent,
    ObservationReport,
    SceneObservation,
    TrackObservation,
)
from .pipeline import MediaPipeline
from .resources import ResourceBudgetManager

_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"})


class Sensa:
    """Standalone Media Intelligence package with lazy-loaded, replaceable engines."""

    def __init__(
        self,
        config: Optional[SensaConfig] = None,
        *,
        transcriber: Optional[SpeechTranscriber] = None,
        engines: Optional[Mapping[str, SensaEngine]] = None,
    ) -> None:
        self.config = config or SensaConfig()
        self.budget = ResourceBudgetManager(self.config)
        self._transcriber = transcriber
        self._overrides = dict(engines or {})
        self._engines: dict[str, SensaEngine] = {}

    def _get_engine(self, key: str) -> SensaEngine:
        if key in self._overrides:
            return self._overrides[key]
        if key not in self._engines:
            if key == "video":
                self._engines[key] = VideoEngine(self.config, self.budget)
            elif key == "vision":
                self._engines[key] = VisionEngine(self.config, self.budget)
            elif key == "audio":
                self._engines[key] = AudioEngine(
                    self.config, self.budget, transcriber=self._transcriber
                )
            elif key == "subtitles":
                self._engines[key] = SubtitleEngine(self.config, self.budget)
            elif key == "enhancement":
                self._engines[key] = EnhancementEngine(self.config, self.budget)
            elif key == "tracking":
                self._engines[key] = TrackingEngine(
                    self.config, self.budget, self.video, self.vision
                )
            else:
                raise KeyError(f"Unknown Sensa engine: {key}")
        return self._engines[key]

    @property
    def video(self) -> VideoEngine:
        return self._get_engine("video")  # type: ignore[return-value]

    @property
    def vision(self) -> VisionEngine:
        return self._get_engine("vision")  # type: ignore[return-value]

    @property
    def tracking(self) -> TrackingEngine:
        return self._get_engine("tracking")  # type: ignore[return-value]

    @property
    def audio(self) -> AudioEngine:
        return self._get_engine("audio")  # type: ignore[return-value]

    @property
    def subtitles(self) -> SubtitleEngine:
        return self._get_engine("subtitles")  # type: ignore[return-value]

    @property
    def enhancement(self) -> EnhancementEngine:
        return self._get_engine("enhancement")  # type: ignore[return-value]

    def capabilities(self) -> dict[str, EngineCapability]:
        """Return self-describing capabilities for all 6 engines without forcing loads."""
        keys = ("video", "vision", "tracking", "audio", "subtitles", "enhancement")
        return {key: self._get_engine(key).describe() for key in keys}

    def health(self) -> dict[str, Any]:
        """Report tool binary availability, budget usage, and resident engines."""
        missing_bins = SensaEngine.probe_binaries((self.config.ffmpeg_bin, self.config.ffprobe_bin))
        return {
            "ok": len(missing_bins) == 0,
            "missing_binaries": list(missing_bins),
            "resident_engines": list(self.budget.resident_engine_ids),
            "resident_ram_mb": self.budget.resident_ram_mb,
            "max_resident_engines": self.config.max_resident_engines,
            "max_memory_mb": self.config.max_memory_mb,
            "config": {
                **asdict(self.config),
                "work_dir": str(self.config.work_dir),
                "models_dir": str(self.config.models_dir) if self.config.models_dir else None,
                "detection_model_path": (
                    str(self.config.detection_model_path)
                    if self.config.detection_model_path
                    else None
                ),
            },
        }

    def observe(
        self,
        media_path: Path | str,
        *,
        fps: float = 2.0,
        max_frames: int = 20,
        detect_scenes: bool = True,
        transcribe: bool = False,
        tracking_mode: str = "auto",
    ) -> ObservationReport:
        """Run structured, provenance-backed perception over an image or video file."""
        path = Path(media_path)
        if not path.is_file():
            raise MediaValidationError(f"Media file does not exist: {path}")

        warnings: list[str] = []
        backends_used: dict[str, str] = {}

        if path.suffix.lower() in _IMAGE_EXTS:
            imeta = self.vision.inspect_image(path)
            res = (imeta.width, imeta.height)
            dets = self.vision.detect(path, max_regions=25)
            det_backend = dets[0].backend if dets else (
                "onnx_yolox" if self.vision.has_object_detector() else "saliency_cpu"
            )
            backends_used["vision"] = det_backend
            obs_dets: list[DetectionObservation] = []
            events: list[MediaEvent] = []
            for idx, d in enumerate(dets):
                prov = EvidenceProvenance(
                    source_path=str(path),
                    media_kind="image",
                    frame_index=0,
                    timestamp_sec=0.0,
                    source_resolution=res,
                    backend=d.backend,
                    model_id="yolox_s.onnx" if d.backend == "onnx_yolox" else None,
                )
                obs_dets.append(
                    DetectionObservation(
                        observation_id=f"det-0-{idx}",
                        label=d.label,
                        confidence=d.confidence,
                        bbox=(d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2),
                        timestamp_sec=0.0,
                        frame_index=0,
                        uncertain=d.confidence < 0.45,
                        provenance=prov,
                    )
                )
            return ObservationReport(
                schema_version="0.2.0",
                source_path=str(path),
                media_kind="image",
                duration_sec=0.0,
                resolution=res,
                detections=tuple(obs_dets),
                tracks=(),
                scenes=(),
                audio=(),
                events=tuple(events),
                backends_used=backends_used,
                warnings=tuple(warnings),
            )

        # Video perception
        vmeta = self.video.inspect(path)
        res = (vmeta.width, vmeta.height)
        backends_used["video"] = "ffprobe+ffmpeg"

        scenes_obs: list[SceneObservation] = []
        events_out: list[MediaEvent] = []
        if detect_scenes:
            cuts = self.video.detect_scenes(path)
            prev_t = 0.0
            for c in cuts:
                prov = EvidenceProvenance(
                    source_path=str(path),
                    media_kind="video",
                    frame_index=None,
                    timestamp_sec=c.timestamp_sec,
                    source_resolution=res,
                    backend="ffmpeg_scdet",
                )
                scenes_obs.append(
                    SceneObservation(
                        scene_index=c.index,
                        start_time_sec=prev_t,
                        end_time_sec=c.timestamp_sec,
                        cut_score=c.score,
                        provenance=prov,
                    )
                )
                events_out.append(
                    MediaEvent(
                        event_type="scene_changed",
                        timestamp_sec=c.timestamp_sec,
                        confidence=min(1.0, round(c.score / 50.0, 3)),
                        track_id=None,
                        label=None,
                        details={"scene_index": c.index, "score": c.score},
                        provenance=prov,
                    )
                )
                prev_t = c.timestamp_sec
            scenes_obs.append(
                SceneObservation(
                    scene_index=len(cuts),
                    start_time_sec=prev_t,
                    end_time_sec=round(vmeta.duration_sec, 4),
                    cut_score=None,
                    provenance=EvidenceProvenance(
                        source_path=str(path),
                        media_kind="video",
                        frame_index=None,
                        timestamp_sec=prev_t,
                        source_resolution=res,
                        backend="ffmpeg_scdet",
                    ),
                )
            )

        track_res = self.tracking.track(
            path,
            fps=fps,
            max_frames=max_frames,
            mode=tracking_mode,
        )
        backends_used["tracking"] = track_res.backend
        backends_used["vision"] = (
            "onnx_yolox" if "onnx" in track_res.backend else "motion_cpu"
        )

        det_obs_list: list[DetectionObservation] = []
        track_obs_list: list[TrackObservation] = []
        for tr in track_res.tracks:
            traj = []
            confs = [p.confidence for p in tr.points]
            mean_conf = round(sum(confs) / float(len(confs)), 4) if confs else 0.0
            for pt_idx, pt in enumerate(tr.points):
                prov = EvidenceProvenance(
                    source_path=str(path),
                    media_kind="video",
                    frame_index=pt.frame_index,
                    timestamp_sec=pt.timestamp_sec,
                    source_resolution=res,
                    backend=track_res.backend,
                    model_id="yolox_s.onnx" if "onnx" in track_res.backend else None,
                )
                det_obs_list.append(
                    DetectionObservation(
                        observation_id=f"tr{tr.track_id}-f{pt.frame_index}",
                        label=pt.label,
                        confidence=pt.confidence,
                        bbox=(pt.bbox.x1, pt.bbox.y1, pt.bbox.x2, pt.bbox.y2),
                        timestamp_sec=pt.timestamp_sec,
                        frame_index=pt.frame_index,
                        uncertain=pt.confidence < 0.45,
                        provenance=prov,
                    )
                )
                traj.append({
                    "frame_index": pt.frame_index,
                    "timestamp_sec": pt.timestamp_sec,
                    "bbox": [pt.bbox.x1, pt.bbox.y1, pt.bbox.x2, pt.bbox.y2],
                    "confidence": pt.confidence,
                    "reidentified": pt.reidentified,
                })
                if pt.reidentified:
                    events_out.append(
                        MediaEvent(
                            event_type="object_reidentified",
                            timestamp_sec=pt.timestamp_sec,
                            confidence=pt.confidence,
                            track_id=tr.track_id,
                            label=tr.label,
                            details={"frame_index": pt.frame_index},
                            provenance=prov,
                        )
                    )

            t0_pt = tr.points[0]
            t1_pt = tr.points[-1]
            tr_prov = EvidenceProvenance(
                source_path=str(path),
                media_kind="video",
                frame_index=t0_pt.frame_index,
                timestamp_sec=t0_pt.timestamp_sec,
                source_resolution=res,
                backend=track_res.backend,
                model_id="yolox_s.onnx" if "onnx" in track_res.backend else None,
            )
            track_obs_list.append(
                TrackObservation(
                    track_id=tr.track_id,
                    label=tr.label,
                    start_time_sec=t0_pt.timestamp_sec,
                    end_time_sec=t1_pt.timestamp_sec,
                    point_count=len(tr.points),
                    reid_recoveries=tr.reid_recoveries,
                    confidence=mean_conf,
                    trajectory=tuple(traj),
                    provenance=tr_prov,
                )
            )
            events_out.append(
                MediaEvent(
                    event_type="object_entered",
                    timestamp_sec=t0_pt.timestamp_sec,
                    confidence=t0_pt.confidence,
                    track_id=tr.track_id,
                    label=tr.label,
                    details={"bbox": [t0_pt.bbox.x1, t0_pt.bbox.y1, t0_pt.bbox.x2, t0_pt.bbox.y2]},
                    provenance=tr_prov,
                )
            )
            if len(tr.points) >= 2:
                exit_prov = EvidenceProvenance(
                    source_path=str(path),
                    media_kind="video",
                    frame_index=t1_pt.frame_index,
                    timestamp_sec=t1_pt.timestamp_sec,
                    source_resolution=res,
                    backend=track_res.backend,
                )
                events_out.append(
                    MediaEvent(
                        event_type="object_exited",
                        timestamp_sec=t1_pt.timestamp_sec,
                        confidence=t1_pt.confidence,
                        track_id=tr.track_id,
                        label=tr.label,
                        details={"bbox": [t1_pt.bbox.x1, t1_pt.bbox.y1, t1_pt.bbox.x2, t1_pt.bbox.y2]},
                        provenance=exit_prov,
                    )
                )

        audio_obs_list: list[AudioObservation] = []
        if vmeta.has_audio:
            backends_used["audio"] = "ffmpeg"
            for sil in self.audio.detect_silence(path):
                s_prov = EvidenceProvenance(
                    source_path=str(path),
                    media_kind="audio",
                    frame_index=None,
                    timestamp_sec=sil.start_sec,
                    source_resolution=None,
                    backend="ffmpeg_silencedetect",
                )
                audio_obs_list.append(
                    AudioObservation(
                        kind="silence",
                        start_time_sec=sil.start_sec,
                        end_time_sec=sil.end_sec,
                        text="",
                        confidence=None,
                        provenance=s_prov,
                    )
                )
                events_out.append(
                    MediaEvent(
                        event_type="silence_detected",
                        timestamp_sec=sil.start_sec,
                        confidence=1.0,
                        track_id=None,
                        label="silence",
                        details={"duration_sec": sil.duration_sec},
                        provenance=s_prov,
                    )
                )
            if transcribe:
                try:
                    transcript = self.audio.transcribe(path)
                    backends_used["asr"] = transcript.backend
                    for seg in transcript.segments:
                        a_prov = EvidenceProvenance(
                            source_path=str(path),
                            media_kind="audio",
                            frame_index=None,
                            timestamp_sec=seg.start_sec,
                            source_resolution=None,
                            backend=transcript.backend,
                        )
                        audio_obs_list.append(
                            AudioObservation(
                                kind="speech",
                                start_time_sec=seg.start_sec,
                                end_time_sec=seg.end_sec,
                                text=seg.text,
                                confidence=None,
                                provenance=a_prov,
                            )
                        )
                        events_out.append(
                            MediaEvent(
                                event_type="speech_detected",
                                timestamp_sec=seg.start_sec,
                                confidence=1.0,
                                track_id=None,
                                label="speech",
                                details={"text": seg.text, "end_time_sec": seg.end_sec},
                                provenance=a_prov,
                            )
                        )
                except Exception as exc:
                    warnings.append(f"Transcription skipped/empty ({type(exc).__name__}: {exc})")

        events_out.sort(key=lambda e: e.timestamp_sec)
        return ObservationReport(
            schema_version="0.2.0",
            source_path=str(path),
            media_kind="video",
            duration_sec=round(vmeta.duration_sec, 4),
            resolution=res,
            detections=tuple(det_obs_list),
            tracks=tuple(track_obs_list),
            scenes=tuple(scenes_obs),
            audio=tuple(audio_obs_list),
            events=tuple(events_out),
            backends_used=backends_used,
            warnings=tuple(warnings),
        )

    def pipeline(self, *, use_temp_workspace: bool = False) -> MediaPipeline:
        """Create a fluent MediaPipeline bound to this Sensa resource budget."""
        return MediaPipeline(budget=self.budget, use_temp_workspace=use_temp_workspace)

    def unload_all(self) -> None:
        """Unload all resident engines to free RAM."""
        self.budget.unload_all()

    def close(self) -> None:
        """Release all loaded engine resources."""
        self.unload_all()

    def __enter__(self) -> Sensa:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


MediaIntelligence = Sensa
