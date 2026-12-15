# Sensa v0.3 — Standalone Media Intelligence Package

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
    # Use detection_isolation="subprocess" for deterministic post-unload host RAM reclamation.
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

Sensa includes an 8-kernel pure C11 accelerator (`libsensa_native.so`, zero mandatory external C dependencies beyond `libc`, `libm`, and `libdl`) with exact Python/NumPy fallbacks:

```bash
make -C src/sensa/native
```

Accelerated kernels:
- `sensa_connected_boxes`: 4-connected BFS region extraction & scaling
- `sensa_motion_boxes_3frame`: camera-compensated 3-frame RGB grid differencing
- `sensa_bg_subtract_boxes`: temporal-median background subtraction for stationary-camera motion recall
- `sensa_extract_appearance`: 67-dim L2-normalized appearance descriptor (`4x4x4` RGB histogram + vertical luminance split + aspect)
- `sensa_linear_sum_assignment`: $O(N^3)$ Hungarian / Jonker-Volgenant optimal bipartite matcher
- `sensa_yolox_decode_nms`: multi-stride (`8/16/32`) YOLOX raw grid decoder + per-class NMS
- `sensa_spectral_denoise_c11`: from-scratch STFT (`N=512`, `hop=256`, sqrt-Hann COLA) Ephraim-Malah MMSE-Wiener denoiser with 2-pass noise estimator and SNR-adaptive wet/dry gate
- `sensa_rnnoise_enhance_c11`: `dlopen`-batched C11 RNNoise frame loop with configurable `wet_mix`

Set `SENSA_DISABLE_NATIVE=1` (or omit `libsensa_native.so`) to run 100% in pure Python/NumPy fallback mode.

---

## 3. Vision, Tracking, Subprocess Isolation & Speech

- **Vision (`VisionEngine`):** Optional CPU `onnxruntime` YOLOX (`yolox_s.onnx`) detector with automatic `saliency_cpu` fallback, lazy `load()` / `unload()`, and optional `detection_isolation="subprocess"` (`_onnx_worker.py`) to reclaim 100% of ONNX C++ allocator arena RSS after unload.
- **Tracking (`TrackingEngine`):** Separates `KalmanBoxPredictor` motion prediction, Hungarian detection association, `motion_backend="auto" | "bg_median" | "3frame"` stationary temporal-median vs. camera-motion-compensated routing, and appearance-gated `AppearanceReIdentifier` recovery (`reid_min_similarity`).
- **Audio (`AudioEngine` + `vTalks` boundary):** Sensa delegates speech recognition cleanly to any `SpeechTranscriber` (`vTalks` `ParakeetTranscriber` when installed). `enhance_speech()` defaults (`"auto"`) to **`c11_spectral`** when native C11 is active (fast native 16 kHz processing, preserves mild speech proper nouns), with opt-in `"rnnoise_c11"`, `"rnnoise_py"`, and FFmpeg `"afftdn"` fallbacks.

---

## 4. Resource & LOWRAM Guarantees

- **Lazy loading + LRU eviction:** Engines stay unloaded until first use. `ResourceBudgetManager` enforces `max_resident_engines` and `max_memory_mb`, calling `.unload()` on evicted engines (plus terminating the ONNX subprocess worker when `detection_isolation="subprocess"`).
- **Bounded subprocesses:** All `ffmpeg` / `ffprobe` / worker commands run with `shell=False`, bounded timeouts, and `-threads config.max_threads`.
- **Scoped workspaces:** Temporary intermediates live under `budget.temp_workspace(...)` and are removed on exit.

---

## 5. Structured Observations & Harness Integration

- `Sensa.observe(media_path)` emits a timestamped `ObservationReport` (`schema_version="0.2.0"`) containing `DetectionObservation`, `TrackObservation`, `SceneObservation`, `AudioObservation`, `MediaEvent`, `warnings`, and `EvidenceProvenance`.
- When running inside full Lila, Harness attaches Sensa (`SensaCapabilityProvider v0.2.0`, 8 tools including `sensa_observe`, `sensa_detect_objects`, and `sensa_track_objects`) via `src/harness/media_adapter.py`, and `media_ingest.py` (`extract_image_context` / `extract_video_context`) enriches `LilaDaemon` media prompts automatically.
