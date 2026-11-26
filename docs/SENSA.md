# Sensa v0.1 — Standalone Media Intelligence Package

Sensa is Lila's standalone, CPU-first audiovisual intelligence package (`src/sensa/`). It works on its own with **zero forced imports** from `src.core`, `src.harness`, `src.daemon`, `src.oia`, `src.capability_engine`, or `engine`.

---

## 1. Quickstart (Standalone)

```python
from pathlib import Path
from src.sensa import Sensa, SensaConfig

with Sensa(SensaConfig(max_threads=2, max_resident_engines=2)) as media:
    # Self-describing engine catalog (does not force loading)
    caps = media.capabilities()
    print({k: (v.available, v.estimated_ram_mb) for k, v in caps.items()})

    # Video inspection, frames, and scene cuts
    meta = media.video.inspect("clip.mp4")
    cuts = media.video.detect_scenes("clip.mp4", threshold=0.35)
    frames = media.video.extract_frames("clip.mp4", Path("/tmp/frames"), fps=1.0, max_frames=10)

    # Smart-resize frames to multiples of 32 for Qwen3.5 / Native ASI Vision v2.5
    prepared = media.vision.prepare_for_vlm(frames[0], patch_multiple=32)
    print(prepared.target_size, prepared.grid_size)

    # Motion tracking across sampled frames
    tracks = media.tracking.track("clip.mp4", fps=2.0, max_frames=30)

    # Subtitles & burn-in
    cues = media.subtitles.generate("Hello from Sensa!", duration_sec=meta.duration_sec)
    srt_path = media.subtitles.write_srt(cues, Path("/tmp/out.srt"))
    media.subtitles.burn_in("clip.mp4", srt_path, Path("/tmp/subtitled.mp4"))

    # CPU-first upscaling / smoothing
    media.enhancement.upscale(frames[0], Path("/tmp/upscaled.png"), scale=2.0)
```

---

## 2. Speech Boundary (`vTalks` Integration)

Sensa does **not** duplicate native ASR engines. `AudioEngine.transcribe()` accepts any object implementing `transcribe(audio_path: Path) -> str` (matching `vtalks.Transcriber`), automatically converts non-16kHz/non-mono inputs into 16 kHz mono PCM WAV inside a bounded temp workspace, and only lazily resolves `vtalks.ParakeetTranscriber` when no custom transcriber is passed:

```python
from src.sensa import Sensa
from src.vtalks import ParakeetTranscriber

media = Sensa(transcriber=ParakeetTranscriber())
transcript = media.audio.transcribe("meeting.mp4")
```

---

## 3. Resource & LOWRAM Guarantees

- **Lazy loading + LRU eviction:** Engines stay unloaded (`is_loaded == False`) until first use. `ResourceBudgetManager` enforces `max_resident_engines` and `max_memory_mb`, evicting the least-recently-used engine via `.unload()`.
- **Bounded subprocesses:** All external `ffmpeg` / `ffprobe` calls run via `subprocess.run(..., shell=False)` with `timeout=config.command_timeout_sec`, `-threads config.max_threads`, and truncated output capture.
- **Scoped workspaces:** Temporary files live under `budget.temp_workspace(...)` and are cleaned up on exit.

---

## 4. Pipelining (`MediaPipeline`)

```python
res = (
    media.pipeline(use_temp_workspace=True)
    .add("inspect", lambda p, ws: (p, media.video.inspect(p)))
    .add("extract_audio", lambda data, ws: media.audio.extract_audio(data[0], ws / "a.wav"))
    .add("transcribe", lambda wav, ws: media.audio.transcribe(wav))
    .add("cues", lambda tr, ws: media.subtitles.generate(tr))
    .run("clip.mp4")
)
```

---

## 5. Optional Harness Integration

When running full Lila, Harness can attach Sensa cleanly through [media_adapter.py](file:///home/ticket/workspaces/lila/source/src/harness/media_adapter.py) using `ExternalProviderRegistry`:

```python
from src.harness.media_adapter import attach_sensa_provider, detach_sensa_provider

provider, reg = attach_sensa_provider(cap_engine.providers, tool_registry=tool_registry)
# ...
detach_sensa_provider(cap_engine.providers)
```

Registered tools: `sensa_inspect_media`, `sensa_extract_frames`, `sensa_detect_scenes`, `sensa_prepare_audio`, and `sensa_subtitles`.

---

## 6. Replaceable Phase 2 / Phase 3 Seams

- **`VisionEngine(..., detector=callable)`**: swap the built-in CPU saliency fallback for `OpenCV` / `Supervision` / `ONNX Runtime`.
- **`EnhancementEngine(..., upscaler=callable)`**: swap Pillow/FFmpeg scaling for `Real-ESRGAN` or `RIFE` without changing callers.
- **`AudioEngine(..., transcriber=callable)`**: inject `vTalks`, `DeepFilterNet`, or `Demucs`-backed pipelines cleanly.
