# vTalks (Local Voice Input & Live Parakeet ASR)

## What It Is (In Plain English)

**vTalks** (`source/src/vtalks/`) is Lila's local, offline speech-to-text system. When you hold `Right Ctrl` or press `Pause` (`Fn+P`), Windows tells the WSL daemon to start listening on your microphone, captures your speech locally without uploading audio to the cloud, transcribes it on your CPU using NVIDIA's Parakeet speech model (`ggml-parakeet-tdt-0.6b-v3-q4_k.bin`), and sends the exact transcript to `LilaCore.think()` (or straight to OIA during private spoken approvals).

In earlier prototype drafts (and older docs), voice transcription always waited until key release and spawned a cold `parakeet-cli` process. In the **current codebase**, `vTalks` keeps the model warm inside memory via `libparakeet.so` and streams partial words live as you speak, while still supporting `parakeet-cli` as a clean fallback.

---

## How the Voice Pipeline Works

### 1. Two Session Modes (`LilaVoice` in `source/src/vtalks/session.py`)
- **Ordinary Conversational Sessions (`start_session`, `stop_session`, `cancel_session`):**
  - Captures `16,000 Hz` mono signed 16-bit PCM (`--rate=16000 --channels=1 --format=s16le`) via PulseAudio `parecord` (configurable via `LILA_VOICE_CAPTURE_DEVICE` / default PulseAudio source; verified on WSLg with `RDPSource`). Max recording limit: `120s`.
  - Runs in **live-stream raw mode** (`parecord --raw`) when live transcription is enabled, teeing `100ms` (`3,200-byte`) PCM frames to both the live ASR worker and a strict `0600` WAV file inside `0700` storage (`experiments/voice/recordings/` by default, outside Git).
  - Delivers the unmodified final transcript directly into `LilaCore.think()` (never altered by a second hidden cleanup LLM) and saves `<recording>.transcript.txt` (`0600`).
- **Private OIA Sessions (`start_private_session`, `stop_private_session`):**
  - Uses batch WAV capture (`parecord ... --file-format=wav`), **never** emits live partial transcripts, **never** writes a `.transcript.txt`, **never** touches `LilaCore.think()` or conversation logs, and best-effort deletes the temporary `.wav` immediately after authentication.

### 2. Warm In-Process Streaming (`vTalks-TokenBridge`, `vTalks-PulseStream`, `VTalksEdgeGuard`, `vTalks-AnchorFlush`)
Implemented in `source/src/vtalks/asr.py` (`_WarmParakeetEngine`) and `source/src/vtalks/session.py` (`_LiveVoiceStream`, `VTalksEdgeGuard`):
- **Warm Shared Library (`_WarmParakeetEngine`):** `LilaDaemon` starts background thread `lila-asr-warmup` at boot, loading sibling `libparakeet.so` via `ctypes` (`use_gpu = False`, `transcription_threads = 2`, `180s` timeout) so `ggml-parakeet-tdt-0.6b-v3-q4_k.bin` (`415,611,879` bytes) stays loaded in RAM.
- **`vTalks-TokenBridge`:** `transcribe_pulse_tokens()` runs `parakeet_chunk()` with a persistent stream state (`no_context = True`, `audio_ctx = 301` when `pcm.size >= 48,000`), replacing SentencePiece `▁` (`\u2581`) with spaces and converting `10ms` mel indices to millisecond timestamps (`VTalksToken`).
- **`vTalks-PulseStream`:** Reads `100ms` PCM frames using RMS frame VAD (`live_rms_threshold = 0.015`, `300ms` pre-roll buffer), emits rolling windows (up to `3.0s` / `48,000` samples every `0.8s` stride, dropping stale unstarted snapshots so CPU inference never lags), and flushes after `0.4s` trailing silence (`live_silence_seconds = 0.35` -> `4` frames).
- **`VTalksEdgeGuard`:** Groups subword tokens into whole words (`VTalksWord`), protects the unstable right edge (`guard_ms = 350ms`, `left_context_ms = 1200ms`), applies LocalAgreement-2 matching with a `1600ms` age-out fallback, and deduplicates boundary repeats.
- **`vTalks-AnchorFlush`:** When capture stops cleanly on utterances between `0.2s` and `15.0s`, runs one full-context `parakeet_full()` pass over the complete recording and publishes `is_final = True` to eliminate chunk-boundary word-split errors.
- **Subprocess Fallback:** If `libparakeet.so` is unavailable or WAV format differs, `ParakeetTranscriber` falls back cleanly to `parakeet-cli --no-gpu --threads 2 --model ... --no-prints`.

### 3. Windows Controls & Live UI Delivery
- **`Right Ctrl` (`0xA3`, Hold):** `180ms` default arming delay (`100–600ms` configurable); suppressed if any non-modifier key is pressed during arming; `115s` safety watchdog.
- **`Pause` / `Fn+P` (`0x13`, Toggle):** `220ms` debounce; first press starts, second press submits.
- **`Escape` (`0x1B`):** Cancels capture without submitting text.
- **No external app typing / clipboard hijacking:** Windows delegates audio & ASR entirely to WSL (`Lila.Desktop` has no audio capture, no C++ Parakeet runner, and no global clipboard paste for dictation). Partial transcripts stream via daemon SSE `voice.transcript` events into the Island header, composer (while empty/owned), and bottom live captions.

---

## What Is Built vs. What Is Not Built

- **Implemented & Verified:** Push-to-talk capture (`parecord` batch & `--raw` streaming), mono `16 kHz` WAV validation, warm `libparakeet.so` (`parakeet_full` + `parakeet_chunk`), RMS VAD, `vTalks-TokenBridge`, `vTalks-PulseStream`, `VTalksEdgeGuard`, `vTalks-AnchorFlush`, `parakeet-cli` fallback, cancellation, `0700`/`0600` private storage, zero-persistence OIA private capture, and `/voice/*` REST + SSE `voice.transcript` events.
- **Not Implemented (by Design / Future):** Spoken TTS synthesis (`speak()` only prints text to terminal; the Island displays text), wake-word ("Hey Lila") continuous background listening, speaker verification (`provider.model_not_configured`), Silero neural VAD (`for-tests-silero-v6.2.0-ggml.bin` exists in `experiments/voice/whisper.cpp/models/` as an unused test asset while runtime uses RMS VAD), and acoustic echo cancellation. (Whisper Small/Small-Q5 weights on disk are retained research files, not active runtime backends.)

---

## Proof & Verification

- **Automated Voice & API Tests (Run in Current Session):**
  - `tests/test_vtalks_public_api.py` + `tests/test_voice_input.py` (with scheduler/HTTP suite): **all tests passed inside 37 tests in 4.769s**, including `test_vtalks_edge_guard_stabilizes_right_edge_and_flushes`, `test_private_auth_transcription_uses_existing_asr_and_deletes_auth_audio`, `test_private_session_never_streams_live_transcripts`, and `test_voice_assets_and_capture_source_can_be_overridden_per_machine`.
  - `tests/test_service_voice_api.py` (inside **28 passed in 9.749s** run): verified `/voice/start`, `/voice/stop` -> unmodified transcript to `LilaCore`, `/voice/cancel`, `409` conflict on duplicate active sessions, and safe error sanitization.
- **Recorded Hardware Parakeet Benchmark (Intel `i5-5300U`, `threads = 2`, `benchmark-01.wav` = `34.94s` `16 kHz` mono WAV):**
  - Warm in-process `libparakeet.so` (`transcribe_pcm()`): **`13.29 s`** (**`0.38x` real-time factor** / **`2.63×` faster than real-time**; `~1.1 s` for a typical `3s` utterance).
  - Cold external `parakeet-cli` subprocess: **`30.62 s`** (`0.88x` real-time factor).
  - *Honest note:* No formal ground-truth WER score log or physical ThinkPad T450s keyboard acceptance sign-off has been recorded on disk (`source/docs/voice-input/acceptance.md` checkboxes remained unchecked).
- **Live Daemon Endpoint (`https://127.0.0.1:8765/voice/status`):**
  - Verified HTTP `200`: `{"state": "idle", "session_id": null, "elapsed_seconds": null, "error": null}`.
