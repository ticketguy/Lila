# Sensa v0.2 — Standalone Media Intelligence Package

Sensa is Lila's standalone, CPU-first audiovisual intelligence package (`src/sensa/`). It runs on its own with **zero forced imports** from `src.core`, `src.harness`, `src.daemon`, `src.oia`, `src.capability_engine`, or `engine`.

---

## 1. Quickstart (Standalone)

```python
from pathlib import Path
from src.sensa import Sensa, SensaConfig

with Sensa(SensaConfig(max_threads=2, max_resident_engines=2)) as media:
    # Self-describing engine catalog (does not force loading)
    caps = media.capabilities()
    print({k: (v.available, v.estimated_ram_mb) for k, v in caps.items()})

    # Structured observation contract (detections, tracks, scenes, events, provenance)
    report = media.observe("clip.mp4", fps=2.0, max_frames=20)
    print(report.to_json(indent=2))

    # Smart-resize frames to multiples of 32 for VLMs
    prepared = media.vision.prepare_for_vlm("frame.jpg", patch_multiple=32)
    print(prepared.target_size, prepared.grid_size)

    # Object detection (ONNX YOLOX when available, clean CPU saliency fallback)
    detections = media.vision.detect("street.jpg", max_regions=25)

    # Subtitles & burn-in
    cues = media.subtitles.generate("Hello from Sensa!", duration_sec=4.0)
    srt_path = media.subtitles.write_srt(cues, Path("/tmp/out.srt"))
    media.subtitles.burn_in("clip.mp4", srt_path, Path("/tmp/subtitled.mp4"))

    # CPU-first upscaling / smoothing
    media.enhancement.upscale("frame.jpg", Path("/tmp/upscaled.png"), scale=2.0)
```

---

## 2. Optional Native C11 Accelerator (`src/sensa/native/`)

Sensa includes a pure C11 accelerator (`libsensa_native.so`, zero external C dependencies beyond `libc` and `libm`) with exact Python/NumPy fallbacks:

```bash
make -C src/sensa/native
```

Accelerated kernels:
- `sensa_connected_boxes`: 4-connected BFS region extraction & scaling
- `sensa_motion_boxes_3frame`: camera-compensated 3-frame RGB grid differencing
- `sensa_extract_appearance`: 67-dim L2-normalized appearance descriptor (`4x4x4` RGB histogram + vertical luminance split + aspect)
- `sensa_linear_sum_assignment`: $O(N^3)$ Hungarian / Jonker-Volgenant optimal bipartite matcher
- `sensa_yolox_decode_nms`: multi-stride (`8/16/32`) YOLOX raw grid decoder + per-class NMS

Set `SENSA_DISABLE_NATIVE=1` (or omit `libsensa_native.so`) to run 100% in pure Python/NumPy fallback mode.

---

## 3. Vision, Tracking, Camera Compensation & Speech

- **Vision (`VisionEngine`):** Optional CPU `onnxruntime` YOLOX (`yolox_s.onnx`) detector with automatic `saliency_cpu` fallback and lazy `load()` / `unload()`.
- **Tracking (`TrackingEngine`):** Separates `KalmanBoxPredictor` motion prediction, Hungarian detection association, validated 2D FFT camera-motion compensation (`_validated_camera_grid_shift`), and appearance-gated `AppearanceReIdentifier` recovery (`reid_min_similarity`) so objects maintain identities across crossing and full occlusion without falsely merging visually distinct targets.
- **Audio (`AudioEngine` + `vTalks` boundary):** Sensa delegates speech recognition cleanly to any `SpeechTranscriber` (`vTalks` `ParakeetTranscriber` when installed) and provides optional `enhance_speech(backend="rnnoise")` via `pyrnnoise` alongside FFmpeg `afftdn` noise reduction and `loudnorm`. Based on Phase 2 WER benchmarks, `rnnoise` is best kept opt-in / SNR-gated while `afftdn` remains the fast baseline denoiser.

---

## 4. Resource & LOWRAM Guarantees

- **Lazy loading + LRU eviction:** Engines stay unloaded until first use. `ResourceBudgetManager` enforces `max_resident_engines` and `max_memory_mb`, calling `.unload()` on evicted engines.
- **Bounded subprocesses:** All `ffmpeg` / `ffprobe` commands run with `shell=False`, `timeout=config.command_timeout_sec`, and `-threads config.max_threads`.
- **Scoped workspaces:** Temporary intermediates live under `budget.temp_workspace(...)` and are removed on exit.

---

## 5. Structured Observations & Harness Integration

- `Sensa.observe(media_path)` emits a timestamped `ObservationReport` (`schema_version="0.2.0"`) containing `DetectionObservation`, `TrackObservation`, `SceneObservation`, `AudioObservation`, `MediaEvent`, `warnings`, and `EvidenceProvenance` (`source_resolution`, `frame_index`, `timestamp_sec`, `backend`, `model_id`).
- When running inside full Lila, Harness attaches Sensa via `src/harness/media_adapter.py` (`attach_sensa_provider` / `detach_sensa_provider`).
