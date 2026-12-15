"""vTalks push-to-talk and private voice-session orchestration."""

from __future__ import annotations

import os
import queue
import re
import signal
import subprocess
import threading
import time
import uuid
import wave
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from .asr import ParakeetTranscriber, VTalksToken
from .capture import AudioCapture
try:
    from .native import VTalksDspConfigC, VTalksDspNative
except Exception:  # pragma: no cover - optional native shared library fallback
    VTalksDspConfigC = None  # type: ignore[assignment]
    VTalksDspNative = None  # type: ignore[assignment]
from .contracts import (
    AudioCaptureTimeoutError, MicrophoneError, Transcriber, TranscriptionError,
    VoiceConfig, VoiceInputError, VoiceSessionBusyError, VoiceSessionCancelled,
    VoiceSessionError,
)
from .storage import (
    open_private_text, restrictive_umask, secure_private_directory,
    secure_private_file,
)


_WORD_NORM_RE = re.compile(r"[^\w']")


def _norm_word(word: str) -> str:
    return _WORD_NORM_RE.sub("", word.lower())


@dataclass(frozen=True, slots=True)
class VTalksWord:
    """Whole word reconstructed from vTalks-TokenBridge subword tokens."""

    text: str
    norm: str
    t0_ms: int
    t1_ms: int


class VTalksEdgeGuard:
    """vTalks-EdgeGuard: right-edge guard + LocalAgreement-2 word stabilizer."""

    def __init__(self, guard_ms: int = 350, left_context_ms: int = 1200) -> None:
        self.guard_ms = guard_ms
        self.left_context_ms = left_context_ms
        self.committed_words: list[str] = []
        self.committed_until_ms: int = 0
        self._prev_candidates: list[VTalksWord] = []

    @staticmethod
    def group_tokens(tokens: list[VTalksToken], window_start_ms: int) -> list[VTalksWord]:
        """Group subword tokens into timestamped whole words."""
        words: list[VTalksWord] = []
        buf: list[str] = []
        t0 = 0
        t1 = 0
        for tok in tokens:
            starts_new = (tok.is_word_start or tok.piece.startswith(" ")) and bool(buf)
            if starts_new:
                text = "".join(buf).strip()
                if text:
                    words.append(VTalksWord(text=text, norm=_norm_word(text), t0_ms=t0, t1_ms=t1))
                buf.clear()
            if not buf:
                t0 = window_start_ms + tok.t0_ms
            buf.append(tok.piece)
            t1 = window_start_ms + tok.t1_ms
        if buf:
            text = "".join(buf).strip()
            if text:
                words.append(VTalksWord(text=text, norm=_norm_word(text), t0_ms=t0, t1_ms=t1))
        return words

    def update(
        self,
        tokens: list[VTalksToken],
        *,
        window_start_ms: int,
        window_end_ms: int,
        flush: bool = False,
    ) -> tuple[str, str]:
        """Stabilize words from a sliding window; returns (committed_text, full_live_text)."""
        words = self.group_tokens(tokens, window_start_ms)
        if not words:
            committed = " ".join(self.committed_words)
            return committed, committed

        # Keep only words at or after the committed timestamp horizon.
        horizon = max(0, self.committed_until_ms - 80)
        uncommitted = [w for w in words if w.t0_ms >= horizon or w.t1_ms > self.committed_until_ms + 40]
        # Avoid duplicating the immediately preceding committed word due to boundary jitter.
        if uncommitted and self.committed_words:
            last_norm = _norm_word(self.committed_words[-1])
            if uncommitted[0].norm == last_norm and uncommitted[0].t0_ms < self.committed_until_ms + 120:
                uncommitted = uncommitted[1:]

        if flush:
            self.committed_words.extend(w.text for w in uncommitted)
            if uncommitted:
                self.committed_until_ms = max(self.committed_until_ms, uncommitted[-1].t1_ms)
            self._prev_candidates = []
            committed = " ".join(self.committed_words)
            return committed, committed

        safe_cutoff_ms = window_end_ms - self.guard_ms
        candidates = [w for w in uncommitted if w.t1_ms <= safe_cutoff_ms]
        tentative = [w for w in uncommitted if w.t1_ms > safe_cutoff_ms]

        # LocalAgreement-2: commit longest matching normalized prefix with previous stride.
        agree_len = 0
        limit = min(len(self._prev_candidates), len(candidates))
        while agree_len < limit and self._prev_candidates[agree_len].norm == candidates[agree_len].norm:
            agree_len += 1

        # Age-out fallback: if older words are >1.6s behind the live edge, commit them
        # so the rolling audio window can advance cleanly.
        force_cutoff_ms = window_end_ms - 1600
        while agree_len < len(candidates) and candidates[agree_len].t1_ms <= force_cutoff_ms:
            agree_len += 1

        if agree_len > 0:
            newly_committed = candidates[:agree_len]
            self.committed_words.extend(w.text for w in newly_committed)
            self.committed_until_ms = max(self.committed_until_ms, newly_committed[-1].t1_ms)
            remaining_candidates = candidates[agree_len:]
        else:
            remaining_candidates = candidates

        self._prev_candidates = remaining_candidates
        committed = " ".join(self.committed_words)
        live_tail = [w.text for w in remaining_candidates] + [w.text for w in tentative]
        full_live = " ".join(self.committed_words + live_tail).strip()
        return committed, full_live

    def trim_before_ms(self) -> int:
        """Earliest audio timestamp (ms) that must remain in the rolling buffer."""
        return max(0, self.committed_until_ms - self.left_context_ms)


class _LiveVoiceStream:
    """Tee raw 16 kHz s16le PCM to a WAV file and run vTalks-PulseStream live ASR."""

    _FRAME_SECONDS = 0.1
    _PRE_ROLL_FRAMES = 3
    _PULSE_WINDOW_SECONDS = 3.0
    _PULSE_STRIDE_SECONDS = 0.8
    _PULSE_AUDIO_CTX = 301  # 48000 / 160 + 1 mel frames for fixed-shape graph caching

    def __init__(
        self,
        *,
        process: subprocess.Popen,
        audio_path: Path,
        transcriber: object,
        sample_rate: int,
        chunk_seconds: float,
        silence_seconds: float,
        rms_threshold: float,
        on_transcript: Callable[[str, str, bool], None] | None,
        use_native_dsp: bool = True,
        dsp_denoise: bool = True,
        dsp_agc: bool = True,
        dsp_aec: bool = True,
        on_dsp_frame: Callable[[dict], None] | None = None,
        aec_ref_provider: Callable[[int], np.ndarray | None] | None = None,
    ) -> None:
        self._process = process
        self._audio_path = audio_path
        self._transcriber = transcriber
        self._sample_rate = sample_rate
        self._use_pulse = callable(getattr(transcriber, "transcribe_pulse_tokens", None))
        self._chunk_frames = max(5, int(round(chunk_seconds / self._FRAME_SECONDS)))
        self._pulse_stride_frames = max(4, int(round(self._PULSE_STRIDE_SECONDS / self._FRAME_SECONDS)))
        self._pulse_max_samples = int(round(self._PULSE_WINDOW_SECONDS * sample_rate))
        self._silence_frames_limit = max(2, int(round(silence_seconds / self._FRAME_SECONDS)))
        self._rms_threshold = rms_threshold
        self._on_transcript = on_transcript
        self._on_dsp_frame = on_dsp_frame
        self._aec_ref_provider = aec_ref_provider
        self._dsp: VTalksDspNative | None = None
        self._dsp_lock = threading.Lock()
        self._latest_dsp_telemetry: dict | None = None
        if use_native_dsp and sample_rate == 16_000 and VTalksDspNative is not None:
            try:
                dsp = VTalksDspNative()
                dsp.config.enable_denoise = 1 if dsp_denoise else 0
                dsp.config.enable_agc = 1 if dsp_agc else 0
                dsp.config.enable_aec = 1 if dsp_aec else 0
                # Recreate state with the configured toggles cleanly
                dsp.close()
                self._dsp = VTalksDspNative(config=dsp.config)
            except Exception:
                self._dsp = None
        self._frame_bytes = int(sample_rate * self._FRAME_SECONDS) * 2
        self._asr_queue: queue.Queue[tuple[np.ndarray, int, bool] | None] = queue.Queue()
        self._cancelled = threading.Event()
        self._segments: list[str] = []
        self._segments_lock = threading.Lock()
        self._edge_guard = VTalksEdgeGuard()
        self._trim_before_ms = 0
        self._trim_lock = threading.Lock()
        self._latest_live_text = ""
        self._reader_thread = threading.Thread(
            target=self._reader_loop, name="vtalks-pcm-reader", daemon=True
        )
        self._asr_thread = threading.Thread(
            target=self._asr_loop, name="vtalks-live-asr", daemon=True
        )

    @property
    def native_dsp_active(self) -> bool:
        return self._dsp is not None

    def get_dsp_telemetry(self) -> dict | None:
        with self._dsp_lock:
            return dict(self._latest_dsp_telemetry) if self._latest_dsp_telemetry is not None else None

    def set_assistant_speaking(self, speaking: bool) -> None:
        with self._dsp_lock:
            if self._dsp is not None:
                self._dsp.set_assistant_speaking(speaking)

    def start(self) -> None:
        self._reader_thread.start()
        self._asr_thread.start()

    def _enqueue_snapshot(self, samples: np.ndarray, start_ms: int, flush: bool) -> None:
        # Keep only the latest unstarted snapshot so inference never falls behind real-time.
        if not flush:
            while not self._asr_queue.empty():
                try:
                    item = self._asr_queue.get_nowait()
                except queue.Empty:
                    break
                if item is None:
                    self._asr_queue.put(None)
                    return
                if item[2]:  # preserve flush snapshots
                    self._asr_queue.put(item)
                    break
        self._asr_queue.put((samples, start_ms, flush))

    def _reader_loop(self) -> None:
        stdout = self._process.stdout
        if stdout is None:
            self._asr_queue.put(None)
            return

        pre_roll: deque[np.ndarray] = deque(maxlen=self._PRE_ROLL_FRAMES)
        speech_frames: list[np.ndarray] = []
        rolling_pcm = np.empty(0, dtype=np.float32)
        rolling_start_ms = 0
        total_ms = 0
        frames_since_emit = 0
        in_speech = False
        silence_frames = 0

        try:
            with restrictive_umask(), wave.open(str(self._audio_path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(self._sample_rate)
                while not self._cancelled.is_set():
                    raw = stdout.read(self._frame_bytes)
                    if not raw:
                        break
                    even_len = len(raw) - (len(raw) % 2)
                    if even_len <= 0:
                        continue
                    pcm_bytes = raw[:even_len]
                    raw_samples = (
                        np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
                        / 32768.0
                    )
                    frame_ms = int(round((len(raw_samples) / self._sample_rate) * 1000))

                    # Stage order when native C11 DSP is active:
                    #   AEC (if ref active) -> Causal Denoise -> Hybrid VAD -> Speech-Gated AGC
                    # Pre-AGC loudness (in_rms_db) is preserved in telemetry for whisper/loudness prosody.
                    if self._dsp is not None and len(raw_samples) >= 160:
                        ref_pcm = None
                        if self._aec_ref_provider is not None:
                            try:
                                ref_pcm = self._aec_ref_provider(len(raw_samples))
                            except Exception:
                                ref_pcm = None
                        with self._dsp_lock:
                            clean_samples, dsp_results = self._dsp.process_stream_f32(
                                raw_samples, ref_pcm=ref_pcm
                            )
                        samples = clean_samples
                        clean_i16 = np.clip(
                            np.round(samples * 32767.0), -32768, 32767
                        ).astype("<i2")
                        wav.writeframes(clean_i16.tobytes())
                        speech_active = any(r.vad_active == 1 for r in dsp_results)
                        if dsp_results:
                            last_r = dsp_results[-1]
                            voiced_f0s = [r.f0_hz for r in dsp_results if r.f0_hz > 0.0]
                            telemetry = {
                                "vad_active": bool(speech_active),
                                "turn_code": int(last_r.turn_code),
                                "voice_quality": int(last_r.voice_quality),
                                "burst_ms": int(last_r.burst_ms),
                                "trailing_sil_ms": int(last_r.trailing_sil_ms),
                                "in_rms_db": float(last_r.in_rms_db),
                                "out_rms_db": float(last_r.out_rms_db),
                                "noise_floor_db": float(last_r.noise_floor_db),
                                "frame_snr_db": float(last_r.frame_snr_db),
                                "f0_hz": float(np.median(voiced_f0s)) if voiced_f0s else 0.0,
                                "f0_slope_st_s": float(last_r.f0_slope_st_s),
                                "eou_prob": float(last_r.eou_prob),
                                "agc_gain_db": float(last_r.agc_gain_db),
                                "aec_erle_db": float(last_r.aec_erle_db),
                                "aec_double_talk": bool(last_r.aec_double_talk),
                            }
                            with self._dsp_lock:
                                self._latest_dsp_telemetry = telemetry
                            if self._on_dsp_frame is not None:
                                try:
                                    self._on_dsp_frame(telemetry)
                                except Exception:
                                    pass
                    else:
                        wav.writeframes(pcm_bytes)
                        samples = raw_samples
                        rms = float(np.sqrt(np.mean(samples * samples)))
                        speech_active = rms >= self._rms_threshold

                    if self._use_pulse:
                        if speech_active:
                            if not in_speech:
                                if rolling_pcm.size == 0 and pre_roll:
                                    pre = np.concatenate(list(pre_roll))
                                    rolling_pcm = pre
                                    rolling_start_ms = max(0, total_ms - int(round((len(pre) / self._sample_rate) * 1000)))
                                    pre_roll.clear()
                                elif rolling_pcm.size == 0:
                                    rolling_start_ms = total_ms
                                in_speech = True
                            rolling_pcm = np.concatenate((rolling_pcm, samples)) if rolling_pcm.size else samples
                            frames_since_emit += 1
                            silence_frames = 0
                        elif in_speech:
                            rolling_pcm = np.concatenate((rolling_pcm, samples))
                            frames_since_emit += 1
                            silence_frames += 1
                            if silence_frames >= self._silence_frames_limit:
                                self._enqueue_snapshot(rolling_pcm.copy(), rolling_start_ms, True)
                                rolling_pcm = np.empty(0, dtype=np.float32)
                                in_speech = False
                                silence_frames = 0
                                frames_since_emit = 0
                        else:
                            pre_roll.append(samples)

                        if in_speech:
                            # Trim PCM older than vTalks-EdgeGuard's left-context horizon or max window.
                            with self._trim_lock:
                                target_start_ms = self._trim_before_ms
                            if rolling_pcm.size > self._pulse_max_samples:
                                excess = rolling_pcm.size - self._pulse_max_samples
                                rolling_pcm = rolling_pcm[excess:]
                                rolling_start_ms += int(round((excess / self._sample_rate) * 1000))
                            elif target_start_ms > rolling_start_ms + 200:
                                drop_samples = int(((target_start_ms - rolling_start_ms) / 1000.0) * self._sample_rate)
                                if 0 < drop_samples < rolling_pcm.size:
                                    rolling_pcm = rolling_pcm[drop_samples:]
                                    rolling_start_ms += int(round((drop_samples / self._sample_rate) * 1000))

                            if frames_since_emit >= self._pulse_stride_frames:
                                self._enqueue_snapshot(rolling_pcm.copy(), rolling_start_ms, False)
                                frames_since_emit = 0
                        total_ms += frame_ms
                        continue

                    if speech_active:
                        if not in_speech:
                            speech_frames.extend(pre_roll)
                            pre_roll.clear()
                            in_speech = True
                        speech_frames.append(samples)
                        silence_frames = 0
                    elif in_speech:
                        speech_frames.append(samples)
                        silence_frames += 1
                        if silence_frames >= self._silence_frames_limit:
                            self._asr_queue.put((np.concatenate(speech_frames), 0, True))
                            speech_frames.clear()
                            in_speech = False
                            silence_frames = 0
                    else:
                        pre_roll.append(samples)

                    if in_speech and len(speech_frames) >= self._chunk_frames:
                        self._asr_queue.put((np.concatenate(speech_frames), 0, False))
                        speech_frames.clear()
                        silence_frames = 0
                    total_ms += frame_ms
        finally:
            if self._audio_path.exists():
                secure_private_file(self._audio_path)
            if self._use_pulse:
                if rolling_pcm.size >= int(self._sample_rate * 0.2) and not self._cancelled.is_set():
                    self._enqueue_snapshot(rolling_pcm.copy(), rolling_start_ms, True)
            elif speech_frames and not self._cancelled.is_set():
                tail = np.concatenate(speech_frames)
                if len(tail) >= int(self._sample_rate * 0.2):
                    self._asr_queue.put((tail, 0, True))
            with self._dsp_lock:
                if self._dsp is not None:
                    self._dsp.close()
                    self._dsp = None
            self._asr_queue.put(None)

    def _asr_loop(self) -> None:
        if self._use_pulse:
            transcribe_pulse = getattr(self._transcriber, "transcribe_pulse_tokens")
            while True:
                item = self._asr_queue.get()
                if item is None or self._cancelled.is_set():
                    break
                pcm, start_ms, flush = item
                if pcm.size == 0:
                    continue
                audio_ctx = self._PULSE_AUDIO_CTX if pcm.size >= self._pulse_max_samples else 0
                try:
                    tokens = transcribe_pulse(pcm, audio_ctx=audio_ctx)
                except (TranscriptionError, VoiceSessionCancelled):
                    continue
                if self._cancelled.is_set():
                    continue
                end_ms = start_ms + int(round((pcm.size / self._sample_rate) * 1000))
                committed, full_live = self._edge_guard.update(
                    tokens,
                    window_start_ms=start_ms,
                    window_end_ms=end_ms,
                    flush=flush,
                )
                with self._trim_lock:
                    self._trim_before_ms = self._edge_guard.trim_before_ms()
                with self._segments_lock:
                    self._latest_live_text = full_live
                if full_live and self._on_transcript is not None:
                    try:
                        self._on_transcript(committed, full_live, False)
                    except Exception:
                        pass
            return

        transcribe_pcm = getattr(self._transcriber, "transcribe_pcm")
        while True:
            item = self._asr_queue.get()
            if item is None or self._cancelled.is_set():
                break
            chunk, _start_ms, _flush = item
            try:
                text = transcribe_pcm(chunk).strip()
            except TranscriptionError:
                continue
            if not text or self._cancelled.is_set():
                continue
            with self._segments_lock:
                self._segments.append(text)
                accumulated = " ".join(self._segments)
            if self._on_transcript is not None:
                try:
                    self._on_transcript(text, accumulated, False)
                except Exception:
                    pass

    def finish(self, timeout_seconds: float = 30.0) -> str:
        self._reader_thread.join(timeout=5.0)
        self._asr_thread.join(timeout=timeout_seconds)
        if self._use_pulse and not self._cancelled.is_set():
            # vTalks-AnchorFlush: for utterances <= 15s, run one full-context pass
            # so Lila receives 0% boundary-split WER while live UI already streamed.
            transcribe_full = getattr(self._transcriber, "transcribe", None)
            if callable(transcribe_full) and self._audio_path.is_file():
                try:
                    with wave.open(str(self._audio_path), "rb") as wf:
                        dur = wf.getnframes() / float(wf.getframerate() or self._sample_rate)
                    if 0.2 <= dur <= 15.0:
                        anchored = str(transcribe_full(self._audio_path)).strip()
                        if anchored:
                            if self._on_transcript is not None:
                                try:
                                    self._on_transcript(anchored, anchored, True)
                                except Exception:
                                    pass
                            return anchored
                except (wave.Error, OSError, TranscriptionError):
                    pass
        with self._segments_lock:
            if self._use_pulse:
                return (
                    " ".join(self._edge_guard.committed_words).strip()
                    or self._latest_live_text.strip()
                )
            return " ".join(self._segments).strip()

    def cancel(self) -> None:
        self._cancelled.set()
        while not self._asr_queue.empty():
            try:
                self._asr_queue.get_nowait()
            except queue.Empty:
                break
        self._asr_queue.put(None)
        cancel_asr = getattr(self._transcriber, "cancel_active", None)
        if callable(cancel_asr):
            cancel_asr()


class LilaVoice:
    """Capture push-to-talk utterances and deliver raw transcripts to a callback."""

    def __init__(
        self,
        config: VoiceConfig | None = None,
        transcriber: Transcriber | None = None,
    ) -> None:
        self.config = config or VoiceConfig()
        self._capture = AudioCapture(self.config)
        self._transcriber = transcriber or ParakeetTranscriber(
            executable=self.config.asr_executable,
            model=self.config.asr_model,
            timeout_seconds=self.config.transcription_timeout_seconds,
            threads=self.config.transcription_threads,
        )
        self._listening = False
        self._on_input: Callable[[str], None] | None = None
        self._capture_process: subprocess.Popen | None = None
        self._capture_lock = threading.Lock()
        self._session_lock = threading.RLock()
        self._session_state = "idle"
        self._session_id: str | None = None
        self._session_started_at: float | None = None
        self._session_audio_path: Path | None = None
        self._session_timer: threading.Timer | None = None
        self._session_error: str | None = None
        self._session_cancel_requested = False
        self._session_private = False
        self._live_stream: _LiveVoiceStream | None = None
        self._live_on_transcript: Callable[[str, str, bool], None] | None = None
        self._live_on_dsp_frame: Callable[[dict], None] | None = None
        self._aec_ref_provider: Callable[[int], np.ndarray | None] | None = None
        self._assistant_speaking = False
        self._tts_engine = None
        self._tts_lock = threading.Lock()

    def set_assistant_speaking(self, speaking: bool) -> None:
        """Inform active C11 DSP whether Lila is currently speaking (enables barge-in vs backchannel)."""
        self._assistant_speaking = bool(speaking)
        with self._session_lock:
            if self._live_stream is not None:
                self._live_stream.set_assistant_speaking(self._assistant_speaking)

    def set_aec_reference_provider(
        self,
        provider: Callable[[int], np.ndarray | None] | None,
    ) -> None:
        """Attach an optional playback-PCM provider for live C11 MDF Acoustic Echo Cancellation."""
        self._aec_ref_provider = provider

    def get_dsp_telemetry(self) -> dict | None:
        """Return latest pre-AGC prosody, SNR, pitch, EOU, and AEC metrics for the active stream."""
        with self._session_lock:
            if self._live_stream is not None:
                return self._live_stream.get_dsp_telemetry()
        return None

    def _open_private_text(self, path: Path, mode: str):
        return open_private_text(path, mode)

    def _get_tts_engine(self):
        with self._tts_lock:
            if self._tts_engine is not None:
                return self._tts_engine
            from .speak import ChatterboxTurboEngine, KokoroStyleEngine, default_vtalks_models_dir

            models_dir = default_vtalks_models_dir()
            choice = (self.config.tts_model or "chatterbox_q4").strip().lower()
            if choice in {"chatterbox", "chatterbox_q4", "default"}:
                cb_dir = models_dir / "chatterbox_turbo_q4"
                vb_path = models_dir / "voices" / "lila_multimood_voice_bank.npz"
                if (cb_dir / "tokenizer.json").is_file() and vb_path.is_file():
                    tts_threads = int(os.environ.get("LILA_VOICE_TTS_THREADS", "1") or "1")
                    self._tts_engine = ChatterboxTurboEngine(
                        cb_dir, vb_path, threads=max(1, tts_threads)
                    )
                    return self._tts_engine
            kokoro_onnx = models_dir / "kokoro-v1.0.int8.onnx"
            kokoro_voices = models_dir / "voices-v1.0.bin"
            if kokoro_onnx.is_file() and kokoro_voices.is_file():
                self._tts_engine = KokoroStyleEngine(kokoro_onnx, kokoro_voices)
                return self._tts_engine
            return None

    @staticmethod
    def _play_wav_file(wav_path: Path) -> bool:
        """Play a WAV file live to host speakers (Windows SoundPlayer on WSL, or aplay/paplay on Linux)."""
        import shutil
        import subprocess as _sp

        if shutil.which("powershell.exe") and shutil.which("wslpath"):
            win_path = _sp.check_output(["wslpath", "-w", str(wav_path)], text=True).strip()
            ps_cmd = f"(New-Object Media.SoundPlayer '{win_path}').PlaySync()"
            _sp.run(["powershell.exe", "-NoProfile", "-Command", ps_cmd], check=False, stdout=_sp.DEVNULL, stderr=_sp.DEVNULL)
            return True
        for player in ("paplay", "aplay"):
            if shutil.which(player):
                _sp.run([player, str(wav_path)], check=False, stdout=_sp.DEVNULL, stderr=_sp.DEVNULL)
                return True
        return False

    def speak(
        self,
        text: str,
        *,
        user_voice_quality: str | None = None,
        play_audio: bool | None = None,
        save_wav_path: Path | None = None,
    ) -> Path | None:
        """Print Lila's reply and synthesize/play expressive audio when TTS is enabled."""
        print(f"🌸 Lila: {text}", flush=True)
        want_tts = self.config.tts_enabled if play_audio is None else bool(play_audio)
        if not want_tts or not str(text or "").strip():
            return None
        try:
            engine = self._get_tts_engine()
            if engine is None:
                return None
            from .speak import save_wav

            chunks: list[np.ndarray] = []
            sr_out = 24000
            for syn in engine.stream_speak(text, user_voice_quality=user_voice_quality):
                sr_out = syn.sample_rate
                if syn.clause.pause_before_ms > 0:
                    chunks.append(np.zeros(int(sr_out * syn.clause.pause_before_ms / 1000), dtype=np.float32))
                chunks.append(syn.pcm_f32)
                if syn.clause.pause_after_ms > 0:
                    chunks.append(np.zeros(int(sr_out * syn.clause.pause_after_ms / 1000), dtype=np.float32))
            if not chunks:
                return None
            pcm = np.concatenate(chunks)
            out_wav = Path(save_wav_path) if save_wav_path is not None else (Path("/tmp") / f"lila_speak_{uuid.uuid4().hex[:8]}.wav")
            save_wav(out_wav, pcm, sr_out)
            self.set_assistant_speaking(True)
            try:
                self._play_wav_file(out_wav)
            finally:
                self.set_assistant_speaking(False)
                if save_wav_path is None:
                    try:
                        out_wav.unlink()
                    except OSError:
                        pass
            return out_wav if save_wav_path is not None else None
        except Exception as exc:
            print(f"   (vTalks audio playback skipped: {exc})", flush=True)
            return None

    @property
    def private_asr_available(self) -> bool:
        """True only when the configured existing Parakeet assets are present."""
        return (isinstance(self._transcriber, ParakeetTranscriber)
                and self._transcriber.executable.is_file()
                and self._transcriber.model.is_file())

    def start_listening(self, on_input: Callable[[str], None]) -> None:
        """Run a push-to-talk loop and pass each raw transcript to ``on_input``."""
        self._on_input = on_input
        self._listening = True
        print("🌸 Push-to-talk ready. Press Enter to record; type q to quit.")
        try:
            while self._listening:
                try:
                    command = input("Voice input (Enter to record, q to quit): ")
                except EOFError:
                    self.stop_listening()
                    break
                except KeyboardInterrupt:
                    self.stop_listening()
                    break

                if command.strip().casefold() in {"q", "quit", "exit"}:
                    self.stop_listening()
                    break
                if command.strip():
                    print("Press Enter to record, or type q to quit.")
                    continue

                transcript = self.listen_once()
                if not self._listening:
                    break
                if self._on_input is not None:
                    self._on_input(transcript)
        except Exception:
            self.stop_listening()
            raise

    def listen_once(self) -> str:
        """Capture one utterance, save its audio and raw transcript, then return it."""
        audio_path = self._capture_audio()
        transcript = self._transcriber.transcribe(audio_path)
        if not transcript.strip():
            raise TranscriptionError("Speech recognition returned no speech.")

        transcript_path = audio_path.with_name(
            f"{audio_path.stem}.transcript.txt"
        )
        try:
            with self._open_private_text(transcript_path, "w") as stream:
                stream.write(transcript)
        except OSError as exc:
            raise VoiceInputError(
                f"Unable to preserve transcript at {transcript_path}."
            ) from exc
        return transcript

    def start_session(
        self,
        on_transcript: Callable[[str, str, bool], None] | None = None,
        on_dsp_frame: Callable[[dict], None] | None = None,
    ) -> dict:
        """Start one API-controlled recording without reading terminal input."""
        return self._start_session(
            private=False,
            on_transcript=on_transcript,
            on_dsp_frame=on_dsp_frame,
        )

    def start_private_session(self) -> dict:
        """Start a capture reserved for a private caller-managed workflow."""
        return self._start_session(private=True)

    def _start_session(
        self,
        *,
        private: bool,
        on_transcript: Callable[[str, str, bool], None] | None = None,
        on_dsp_frame: Callable[[dict], None] | None = None,
    ) -> dict:
        with self._session_lock:
            if self._session_state in {"recording", "transcribing", "cancelling", "timed_out"}:
                raise VoiceSessionBusyError("A voice session is already active.")

            recordings_dir = Path(self.config.recordings_dir)
            try:
                secure_private_directory(recordings_dir)
            except OSError as exc:
                raise MicrophoneError(
                    f"Unable to create voice recordings directory: {recordings_dir}"
                ) from exc

            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            audio_path = recordings_dir / f"lila-{timestamp}-{uuid.uuid4().hex[:8]}.wav"
            use_streaming = (
                not private
                and getattr(self.config, "live_transcription", False)
                and callable(getattr(self._transcriber, "transcribe_pcm", None))
                and self._capture.can_stream_raw()
                and self._capture.start is AudioCapture.start
            )
            command = (
                self._capture.raw_command()
                if use_streaming
                else self._capture_command(audio_path)
            )
            try:
                with restrictive_umask():
                    process = (
                        self._capture.start_raw(command)
                        if use_streaming
                        else self._capture.start(command)
                    )
            except OSError as exc:
                self._session_state = "failed"
                self._session_error = f"Unable to start microphone capture ({type(exc).__name__})."
                raise MicrophoneError(self._session_error) from exc

            time.sleep(0.1)
            if process.poll() is not None:
                process.wait()
                if audio_path.exists():
                    secure_private_file(audio_path)
                self._session_state = "failed"
                self._session_error = (
                    f"Microphone capture exited before recording (status {process.returncode})."
                )
                raise MicrophoneError(self._session_error)

            session_id = uuid.uuid4().hex
            with self._capture_lock:
                self._capture_process = process
            self._session_id = session_id
            self._session_started_at = time.monotonic()
            self._session_audio_path = audio_path
            self._session_state = "recording"
            self._session_error = None
            self._session_cancel_requested = False
            self._session_private = private
            self._live_on_transcript = on_transcript if use_streaming else None
            self._live_on_dsp_frame = on_dsp_frame if use_streaming else None
            if use_streaming:
                live_stream = _LiveVoiceStream(
                    process=process,
                    audio_path=audio_path,
                    transcriber=self._transcriber,
                    sample_rate=self.config.sample_rate,
                    chunk_seconds=getattr(self.config, "live_chunk_seconds", 4.0),
                    silence_seconds=getattr(self.config, "live_silence_seconds", 0.6),
                    rms_threshold=getattr(self.config, "live_rms_threshold", 0.015),
                    on_transcript=on_transcript,
                    use_native_dsp=bool(getattr(self.config, "use_native_dsp", True)),
                    dsp_denoise=bool(getattr(self.config, "native_dsp_denoise", True)),
                    dsp_agc=bool(getattr(self.config, "native_dsp_agc", True)),
                    dsp_aec=bool(getattr(self.config, "native_dsp_aec", True)),
                    on_dsp_frame=on_dsp_frame,
                    aec_ref_provider=self._aec_ref_provider,
                )
                live_stream.set_assistant_speaking(self._assistant_speaking)
                self._live_stream = live_stream
                live_stream.start()
            else:
                self._live_stream = None
            timer = threading.Timer(
                self.config.max_recording_seconds,
                self._expire_session,
                args=(session_id,),
            )
            timer.daemon = True
            self._session_timer = timer
            timer.start()
            return self.get_session_status()

    def stop_session(self, session_id: str | None = None) -> str:
        """Stop capture, run Parakeet, persist its raw output and return it."""
        return self._stop_session(session_id, private=False)

    def stop_private_session(self, session_id: str | None = None) -> str:
        """Transcribe one private utterance without transcript-file retention.

        Uses the configured existing ParakeetTranscriber and the same capture
        session. The caller must keep the result in a private authentication
        path and must not forward it to Core or conversation history.
        """
        return self._stop_session(session_id, private=True)

    def _stop_session(self, session_id: str | None, *, private: bool) -> str:
        with self._session_lock:
            self._require_session(session_id)
            if private is not self._session_private:
                raise VoiceSessionError("Voice session type does not match the requested route.")
            if self._session_state == "failed" and self._session_error:
                raise VoiceSessionError(self._session_error)
            if self._session_state != "recording":
                raise VoiceSessionBusyError(
                    f"Voice session cannot be stopped while {self._session_state}."
                )
            self._session_state = "transcribing"
            timer = self._session_timer
            process = self._capture_process
            audio_path = self._session_audio_path
            active_id = self._session_id
            live_stream = self._live_stream
            live_on_transcript = self._live_on_transcript
            self._live_stream = None
            self._live_on_transcript = None
            if timer is not None:
                timer.cancel()

        assert process is not None and audio_path is not None and active_id is not None
        try:
            self._stop_capture_process(process)
            streamed_transcript = ""
            if live_stream is not None:
                streamed_transcript = live_stream.finish(
                    timeout_seconds=float(self.config.transcription_timeout_seconds)
                )
            secure_private_file(audio_path)
            self._validate_audio_file(audio_path)
            transcript = (
                streamed_transcript
                if streamed_transcript.strip()
                else self._transcriber.transcribe(audio_path)
            )
            if self._cancel_was_requested(active_id):
                raise VoiceSessionCancelled("Voice session was cancelled.")
            if not transcript.strip():
                raise TranscriptionError("Speech recognition returned no speech.")
            if live_on_transcript is not None:
                try:
                    live_on_transcript("", transcript, True)
                except Exception:
                    pass
            if private:
                with self._session_lock:
                    if self._session_id != active_id or self._session_cancel_requested:
                        raise VoiceSessionCancelled("Voice session was cancelled.")
                    self._session_state = "completed"
                    self._session_error = None
            else:
                transcript_path = audio_path.with_name(
                    f"{audio_path.stem}.transcript.txt"
                )
                self._persist_session_transcript(active_id, transcript, transcript_path)
            return transcript
        except Exception as exc:
            with self._session_lock:
                if self._session_id == active_id:
                    if self._session_cancel_requested:
                        self._session_state = "cancelled"
                        self._session_error = None
                    else:
                        self._session_state = "failed"
                        self._session_error = (
                            "private transcription failed"
                            if private else str(exc)[:300]
                        )
            raise
        finally:
            with self._capture_lock:
                if self._capture_process is process:
                    self._capture_process = None
            if private:
                # Best-effort cleanup of captured auth material. Secure erasure
                # cannot be guaranteed on copy-on-write or journaled filesystems.
                try:
                    audio_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def _persist_session_transcript(
        self, session_id: str, transcript: str, transcript_path: Path
    ) -> None:
        """Write privately, then atomically publish only if cancellation has not won."""
        temporary_path = transcript_path.with_name(
            f"{transcript_path.name}.tmp-{uuid.uuid4().hex}"
        )
        try:
            with self._open_private_text(temporary_path, "w") as stream:
                stream.write(transcript)

            # The final check and atomic rename share the session lock with
            # cancel_session. Cancellation can proceed while the private
            # temporary file is written, but cannot slip between this check
            # and publication. The lock is held only for the local rename and
            # state update, not for ASR or file-content I/O.
            with self._session_lock:
                if self._session_id != session_id or self._session_cancel_requested:
                    raise VoiceSessionCancelled("Voice session was cancelled.")
                os.replace(temporary_path, transcript_path)
                self._session_state = "completed"
                self._session_error = None
        finally:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass

    def cancel_session(self, session_id: str | None = None) -> dict:
        """Cancel recording or an in-flight ASR call without delivering text."""
        with self._session_lock:
            self._require_session(session_id)
            if self._session_state not in {"recording", "transcribing", "timed_out"}:
                raise VoiceSessionBusyError(
                    f"Voice session cannot be cancelled while {self._session_state}."
                )
            previous_state = self._session_state
            active_id = self._session_id
            process = self._capture_process
            timer = self._session_timer
            live_stream = self._live_stream
            self._live_stream = None
            self._live_on_transcript = None
            self._session_cancel_requested = True
            self._session_state = "cancelling"
            if timer is not None:
                timer.cancel()

        try:
            if live_stream is not None:
                live_stream.cancel()
            if previous_state in {"recording", "timed_out"} and process is not None:
                self._stop_capture_process(process)
                audio_path = self._session_audio_path
                if audio_path is not None and audio_path.is_file():
                    secure_private_file(audio_path)
            cancel_asr = getattr(self._transcriber, "cancel_active", None)
            if previous_state == "transcribing" and callable(cancel_asr):
                cancel_asr()
        except Exception as exc:
            with self._session_lock:
                self._session_state = "failed"
                self._session_error = f"Cancellation failed ({type(exc).__name__})."
            raise VoiceSessionError(self._session_error) from exc

        with self._session_lock:
            if self._session_id == active_id and previous_state != "transcribing":
                self._session_state = "cancelled"
                self._session_error = None
            status = self.get_session_status()
        if process is not None and previous_state != "transcribing":
            with self._capture_lock:
                if self._capture_process is process:
                    self._capture_process = None
        return status

    def get_session_status(self) -> dict:
        """Return bounded state metadata without exposing private transcript text."""
        with self._session_lock:
            elapsed = None
            if self._session_started_at is not None and self._session_state in {
                "recording", "transcribing", "cancelling", "timed_out"
            }:
                elapsed = round(time.monotonic() - self._session_started_at, 2)
            return {
                "state": self._session_state,
                "session_id": self._session_id,
                "elapsed_seconds": elapsed,
                "error": self._session_error,
            }

    def _require_session(self, session_id: str | None) -> None:
        if self._session_id is None or (
            session_id is not None and session_id != self._session_id
        ):
            raise VoiceSessionError("Voice session ID is missing or no longer current.")

    def _cancel_was_requested(self, session_id: str) -> bool:
        with self._session_lock:
            return self._session_id != session_id or self._session_cancel_requested

    def _expire_session(self, session_id: str) -> None:
        with self._session_lock:
            if self._session_id != session_id or self._session_state != "recording":
                return
            self._session_state = "timed_out"
            self._session_error = (
                f"Recording reached {self.config.max_recording_seconds} seconds."
            )
            process = self._capture_process
        if process is not None:
            self._stop_capture_process(process)
        audio_path = self._session_audio_path
        if audio_path is not None and audio_path.is_file():
            try:
                secure_private_file(audio_path)
            except OSError:
                pass
        with self._session_lock:
            if self._session_id == session_id and self._session_state == "timed_out":
                self._session_state = "failed"

    def _capture_audio(self) -> Path:
        recordings_dir = Path(self.config.recordings_dir)
        try:
            secure_private_directory(recordings_dir)
        except OSError as exc:
            raise MicrophoneError(
                f"Unable to create voice recordings directory: {recordings_dir}"
            ) from exc

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        audio_path = recordings_dir / f"lila-{timestamp}-{uuid.uuid4().hex[:8]}.wav"
        command = self._capture_command(audio_path)
        try:
            # parecord creates the WAV, so give the child a restrictive umask.
            with restrictive_umask():
                process = AudioCapture.start(command)
        except OSError as exc:
            raise MicrophoneError(
                f"Unable to start microphone capture ({type(exc).__name__})."
            ) from exc
        with self._capture_lock:
            self._capture_process = process
        time.sleep(0.1)
        if process.poll() is not None:
            process.wait()
            self._clear_capture_process(process)
            raise MicrophoneError(
                f"Microphone capture exited before recording "
                f"(status {process.returncode})."
            )

        duration_reached = threading.Event()

        def stop_at_duration_limit() -> None:
            duration_reached.set()
            try:
                process.send_signal(signal.SIGINT)
            except OSError:
                pass

        timer = threading.Timer(
            self.config.max_recording_seconds, stop_at_duration_limit
        )
        timer.daemon = True
        timer.start()
        try:
            input("Recording. Speak now, then press Enter to finish: ")
        except (EOFError, KeyboardInterrupt) as exc:
            raise MicrophoneError("Audio capture was cancelled.") from exc
        finally:
            timer.cancel()
            self._stop_capture_process(process)
            self._clear_capture_process(process)

        try:
            secure_private_file(audio_path)
        except (OSError, PermissionError) as exc:
            raise MicrophoneError(
                f"Unable to secure captured audio at {audio_path}."
            ) from exc

        if duration_reached.is_set():
            raise AudioCaptureTimeoutError(
                f"Recording reached {self.config.max_recording_seconds} seconds; "
                f"audio retained at {audio_path}."
            )

        if process.returncode not in (0, -signal.SIGINT):
            raise MicrophoneError(
                f"Microphone capture exited with status {process.returncode}."
            )
        self._validate_audio_file(audio_path)
        return audio_path

    def _capture_command(self, audio_path: Path) -> list[str]:
        return self._capture.command(audio_path)

    def _validate_audio_file(self, audio_path: Path) -> None:
        self._capture.validate(audio_path)

    @staticmethod
    def _stop_capture_process(process: subprocess.Popen) -> None:
        AudioCapture.stop(process)

    def stop_listening(self) -> None:
        self._listening = False
        with self._capture_lock:
            process = self._capture_process
        if process is not None and process.poll() is None:
            try:
                process.send_signal(signal.SIGINT)
            except OSError:
                pass

    def _clear_capture_process(self, process: subprocess.Popen) -> None:
        with self._capture_lock:
            if self._capture_process is process:
                self._capture_process = None

    @property
    def is_listening(self) -> bool:
        return self._listening
