"""Public standalone facade for Sensa Media Intelligence."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Mapping, Optional

from .capabilities import EngineCapability, SensaEngine
from .config import SensaConfig
from .engines.audio import AudioEngine, SpeechTranscriber
from .engines.enhancement import EnhancementEngine
from .engines.subtitles import SubtitleEngine
from .engines.tracking import TrackingEngine
from .engines.video import VideoEngine
from .engines.vision import VisionEngine
from .pipeline import MediaPipeline
from .resources import ResourceBudgetManager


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
            },
        }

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
