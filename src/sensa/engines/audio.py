"""Sensa audio inspection, extraction, silence detection, filtering, and vTalks ASR boundary."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import re
from typing import Any, Optional, Protocol
import wave

import numpy as np

from ..capabilities import EngineCapability, SensaEngine
from ..config import SensaConfig
from ..errors import MediaValidationError, MissingDependencyError
from ..native import is_native_available, native_rnnoise_enhance, native_spectral_denoise
from ..resources import ResourceBudgetManager, run_media_command


class SpeechTranscriber(Protocol):
    """Structural speech transcriber boundary compatible with vTalks.Transcriber."""

    def transcribe(self, audio_path: Path) -> str: ...


@dataclass(frozen=True)
class AudioMetadata:
    """Audio stream properties inspected via ffprobe."""

    path: str
    duration_sec: float
    codec: str
    sample_rate: int
    channels: int
    bit_rate: int


@dataclass(frozen=True)
class SilenceInterval:
    """Detected silence span in seconds."""

    start_sec: float
    end_sec: float
    duration_sec: float


@dataclass(frozen=True)
class TranscriptSegment:
    """Timestamped transcript segment."""

    start_sec: float
    end_sec: float
    text: str


@dataclass(frozen=True)
class Transcript:
    """Speech transcription output produced via injected or lazy vTalks backend."""

    source_path: str
    text: str
    segments: tuple[TranscriptSegment, ...]
    backend: str


def _validate_existing_file(path: Path | str) -> Path:
    resolved = Path(path)
    if not resolved.is_file():
        raise MediaValidationError(f"Audio/media file does not exist: {resolved}")
    return resolved


class AudioEngine(SensaEngine):
    """FFmpeg audio engine that delegates speech transcription to an injected or lazy vTalks Transcriber."""

    engine_id = "audio"
    version = "0.1.0"

    _SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9]+(?:\.[0-9]+)?)")
    _SILENCE_END_RE = re.compile(
        r"silence_end:\s*([0-9]+(?:\.[0-9]+)?)\s*\|\s*silence_duration:\s*([0-9]+(?:\.[0-9]+)?)"
    )

    def __init__(
        self,
        config: SensaConfig,
        budget: ResourceBudgetManager,
        *,
        transcriber: Optional[SpeechTranscriber] = None,
    ) -> None:
        super().__init__()
        self._config = config
        self._budget = budget
        self._transcriber = transcriber

    def describe(self) -> EngineCapability:
        missing = self.probe_binaries((self._config.ffmpeg_bin, self._config.ffprobe_bin))
        try:
            has_rnnoise = importlib.util.find_spec("pyrnnoise") is not None
        except Exception:
            has_rnnoise = False
        return EngineCapability(
            engine_id=self.engine_id,
            version=self.version,
            summary=(
                "Audio metadata, 16kHz PCM extraction, silence detection, neural speech enhancement "
                "(RNNoise), afftdn denoise, loudnorm, and vTalks ASR delegation."
            ),
            operations=(
                "inspect_audio",
                "extract_audio",
                "detect_silence",
                "denoise",
                "enhance_speech",
                "normalize",
                "transcribe",
            ),
            required_binaries=(self._config.ffmpeg_bin, self._config.ffprobe_bin),
            optional_packages=("pyrnnoise", "vtalks", "scipy", "soundfile"),
            estimated_ram_mb=112 if has_rnnoise else 96,
            gpu_optional=True,
            available=len(missing) == 0,
            missing_dependencies=missing,
        )

    def inspect_audio(self, media_path: Path | str) -> AudioMetadata:
        """Inspect the primary audio stream using ffprobe."""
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
                "-select_streams",
                "a:0",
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
        if not streams:
            raise MediaValidationError(f"No audio stream found in: {path}")
        astream = streams[0]
        duration = float(astream.get("duration") or fmt.get("duration") or 0.0)
        return AudioMetadata(
            path=str(path),
            duration_sec=duration,
            codec=str(astream.get("codec_name") or "unknown"),
            sample_rate=int(astream.get("sample_rate") or 0),
            channels=int(astream.get("channels") or 0),
            bit_rate=int(astream.get("bit_rate") or fmt.get("bit_rate") or 0),
        )

    def extract_audio(
        self,
        media_path: Path | str,
        output_path: Path | str,
        *,
        sample_rate: int = 16_000,
        channels: int = 1,
    ) -> Path:
        """Extract/convert audio into uncompressed PCM WAV (defaults to 16 kHz mono for vTalks)."""
        self._budget.ensure_loaded(self)
        path = _validate_existing_file(media_path)
        if int(sample_rate) <= 0 or int(channels) <= 0:
            raise MediaValidationError("sample_rate and channels must be positive.")
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        run_media_command(
            [
                self._config.ffmpeg_bin,
                "-y",
                "-v",
                "error",
                *self._budget.ffmpeg_thread_args(),
                "-i",
                str(path),
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                str(int(sample_rate)),
                "-ac",
                str(int(channels)),
                str(out),
            ],
            timeout=self._config.command_timeout_sec,
        )
        return out

    def detect_silence(
        self,
        audio_path: Path | str,
        *,
        noise_db: float = -35.0,
        min_duration: float = 0.4,
    ) -> list[SilenceInterval]:
        """Detect silence intervals using FFmpeg silencedetect."""
        self._budget.ensure_loaded(self)
        path = _validate_existing_file(audio_path)
        if min_duration <= 0:
            raise MediaValidationError("min_duration must be positive.")
        res = run_media_command(
            [
                self._config.ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "info",
                *self._budget.ffmpeg_thread_args(),
                "-i",
                str(path),
                "-af",
                f"silencedetect=noise={float(noise_db):.1f}dB:d={float(min_duration):.3f}",
                "-f",
                "null",
                "-",
            ],
            timeout=self._config.command_timeout_sec,
        )

        intervals: list[SilenceInterval] = []
        pending_start: Optional[float] = None
        for line in res.stderr.splitlines():
            m_start = self._SILENCE_START_RE.search(line)
            if m_start:
                pending_start = float(m_start.group(1))
                continue
            m_end = self._SILENCE_END_RE.search(line)
            if m_end:
                end_t = float(m_end.group(1))
                dur_t = float(m_end.group(2))
                start_t = pending_start if pending_start is not None else max(0.0, end_t - dur_t)
                intervals.append(
                    SilenceInterval(
                        start_sec=round(start_t, 4),
                        end_sec=round(end_t, 4),
                        duration_sec=round(dur_t, 4),
                    )
                )
                pending_start = None
        return intervals

    def denoise(
        self,
        audio_path: Path | str,
        output_path: Path | str,
        *,
        nr_db: float = 12.0,
    ) -> Path:
        """Apply FFmpeg FFT noise reduction (afftdn)."""
        self._budget.ensure_loaded(self)
        path = _validate_existing_file(audio_path)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        run_media_command(
            [
                self._config.ffmpeg_bin,
                "-y",
                "-v",
                "error",
                *self._budget.ffmpeg_thread_args(),
                "-i",
                str(path),
                "-af",
                f"afftdn=nr={float(nr_db):.2f}",
                str(out),
            ],
            timeout=self._config.command_timeout_sec,
        )
        return out

    def enhance_speech(
        self,
        audio_path: Path | str,
        output_path: Path | str,
        *,
        backend: Optional[str] = None,
        wet_mix: Optional[float] = None,
    ) -> Path:
        """Apply optional speech enhancement ('c11_spectral', 'rnnoise_c11', 'rnnoise_py', 'rnnoise', 'afftdn')."""
        self._budget.ensure_loaded(self)
        path = _validate_existing_file(audio_path)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        chosen = (backend or self._config.speech_enhance_backend or "auto").strip().lower()

        if chosen == "auto":
            chosen = "c11_spectral" if is_native_available() else "afftdn"

        if chosen == "c11_spectral":
            if not is_native_available():
                return self.denoise(path, out)
            orig_meta = self.inspect_audio(path)
            target_sr = orig_meta.sample_rate if orig_meta.sample_rate > 0 else 16_000
            target_ch = orig_meta.channels if orig_meta.channels > 0 else 1
            with self._budget.temp_workspace("sensa_spec_") as tmp:
                wav_mono = self.extract_audio(path, tmp / "in_mono.wav", sample_rate=target_sr, channels=1)
                with wave.open(str(wav_mono), "rb") as wf:
                    raw_frames = wf.readframes(wf.getnframes())
                pcm = np.frombuffer(raw_frames, dtype=np.int16)
                res = native_spectral_denoise(pcm, sample_rate=target_sr)
                if res is None:
                    return self.denoise(path, out)
                cleaned, _snr_db = res
                clean_mono = tmp / "out_mono.wav"
                with wave.open(str(clean_mono), "wb") as wf_out:
                    wf_out.setnchannels(1)
                    wf_out.setsampwidth(2)
                    wf_out.setframerate(target_sr)
                    wf_out.writeframes(cleaned.tobytes())
                run_media_command(
                    [
                        self._config.ffmpeg_bin,
                        "-y",
                        "-v",
                        "error",
                        *self._budget.ffmpeg_thread_args(),
                        "-i",
                        str(clean_mono),
                        "-ar",
                        str(target_sr),
                        "-ac",
                        str(target_ch),
                        str(out),
                    ],
                    timeout=self._config.command_timeout_sec,
                )
            return out

        if chosen in {"rnnoise", "rnnoise_c11", "rnnoise_py"}:
            try:
                import pyrnnoise.rnnoise as rn_mod
            except ImportError as exc:
                if chosen in {"rnnoise", "rnnoise_c11", "rnnoise_py"}:
                    raise MissingDependencyError(
                        "pyrnnoise",
                        hint="Install 'pyrnnoise' or use backend='c11_spectral' / 'afftdn'.",
                    ) from exc
                return self.denoise(path, out)

            orig_meta = self.inspect_audio(path)
            target_sr = orig_meta.sample_rate if orig_meta.sample_rate > 0 else 16_000
            target_ch = orig_meta.channels if orig_meta.channels > 0 else 1

            with self._budget.temp_workspace("sensa_rnn_") as tmp:
                wav_48k = self.extract_audio(path, tmp / "in_48k.wav", sample_rate=rn_mod.SAMPLE_RATE, channels=1)
                with wave.open(str(wav_48k), "rb") as wf:
                    raw_frames = wf.readframes(wf.getnframes())
                pcm = np.frombuffer(raw_frames, dtype=np.int16)
                orig_len = int(pcm.size)
                if orig_len == 0:
                    return self.denoise(path, out)

                cleaned: Optional[np.ndarray] = None
                lib_path = getattr(rn_mod, "LIBRNNOISE", "")
                if chosen in {"rnnoise", "rnnoise_c11"} and lib_path and is_native_available():
                    mix = float(wet_mix if wet_mix is not None else 1.0)
                    c_res = native_rnnoise_enhance(lib_path, pcm, wet_mix=mix)
                    if c_res is not None:
                        cleaned = c_res[0][:orig_len]

                if cleaned is None:
                    if chosen == "rnnoise_c11":
                        return self.denoise(path, out)
                    pad = (-orig_len) % rn_mod.FRAME_SIZE
                    pcm_padded = np.concatenate([pcm, np.zeros(pad, dtype=np.int16)]) if pad else pcm
                    st = [rn_mod.create()]
                    out_chunks: list[np.ndarray] = []
                    try:
                        for offset in range(0, pcm_padded.size, rn_mod.FRAME_SIZE):
                            frame = pcm_padded[offset : offset + rn_mod.FRAME_SIZE].reshape(1, rn_mod.FRAME_SIZE)
                            clean_frame, _ = rn_mod.process_frame(st, frame)
                            out_chunks.append(clean_frame[0])
                    finally:
                        rn_mod.destroy(st[0])
                    cleaned = np.concatenate(out_chunks)[:orig_len].astype(np.int16)

                clean_48k = tmp / "out_48k.wav"
                with wave.open(str(clean_48k), "wb") as wf_out:
                    wf_out.setnchannels(1)
                    wf_out.setsampwidth(2)
                    wf_out.setframerate(rn_mod.SAMPLE_RATE)
                    wf_out.writeframes(cleaned.tobytes())

                run_media_command(
                    [
                        self._config.ffmpeg_bin,
                        "-y",
                        "-v",
                        "error",
                        *self._budget.ffmpeg_thread_args(),
                        "-i",
                        str(clean_48k),
                        "-ar",
                        str(target_sr),
                        "-ac",
                        str(target_ch),
                        str(out),
                    ],
                    timeout=self._config.command_timeout_sec,
                )
            return out

        return self.denoise(path, out)

    def normalize(
        self,
        audio_path: Path | str,
        output_path: Path | str,
        *,
        target_i: float = -16.0,
        target_tp: float = -1.5,
        target_lra: float = 11.0,
    ) -> Path:
        """Normalize perceived loudness via FFmpeg EBU R128 loudnorm while preserving sample rate."""
        self._budget.ensure_loaded(self)
        path = _validate_existing_file(audio_path)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        rate_args: list[str] = []
        try:
            meta = self.inspect_audio(path)
            if meta.sample_rate > 0:
                rate_args.extend(["-ar", str(meta.sample_rate)])
            if meta.channels > 0:
                rate_args.extend(["-ac", str(meta.channels)])
        except Exception:
            pass
        run_media_command(
            [
                self._config.ffmpeg_bin,
                "-y",
                "-v",
                "error",
                *self._budget.ffmpeg_thread_args(),
                "-i",
                str(path),
                "-af",
                f"loudnorm=I={float(target_i):.1f}:TP={float(target_tp):.1f}:LRA={float(target_lra):.1f}",
                *rate_args,
                str(out),
            ],
            timeout=self._config.command_timeout_sec,
        )
        return out

    def _resolve_lazy_vtalks_transcriber(self) -> SpeechTranscriber:
        try:
            try:
                from vtalks import ParakeetTranscriber, VoiceConfig
            except ImportError:
                from src.vtalks import ParakeetTranscriber, VoiceConfig
        except ImportError as exc:
            raise MissingDependencyError(
                "transcriber",
                hint="Pass a Transcriber implementation to AudioEngine/transcribe() or make vtalks importable.",
            ) from exc

        vcfg = VoiceConfig()
        if not vcfg.asr_executable.is_file() or not vcfg.asr_model.is_file():
            raise MissingDependencyError(
                "vtalks_asr_assets",
                hint=(
                    f"Missing vTalks ASR binary ({vcfg.asr_executable}) or model ({vcfg.asr_model}). "
                    "Inject a custom Transcriber or configure LILA_VOICE_HOME."
                ),
            )
        return ParakeetTranscriber(
            executable=vcfg.asr_executable,
            model=vcfg.asr_model,
            timeout_seconds=vcfg.transcription_timeout_seconds,
            threads=vcfg.transcription_threads,
        )

    def transcribe(
        self,
        media_or_audio_path: Path | str,
        *,
        transcriber: Optional[SpeechTranscriber] = None,
    ) -> Transcript:
        """Normalize input to 16kHz mono WAV and transcribe via injected or lazy vTalks Transcriber."""
        self._budget.ensure_loaded(self)
        path = _validate_existing_file(media_or_audio_path)
        active_transcriber: Optional[Any] = transcriber or self._transcriber
        if active_transcriber is None:
            active_transcriber = self._resolve_lazy_vtalks_transcriber()

        meta = self.inspect_audio(path)
        needs_prepare = (
            path.suffix.lower() != ".wav"
            or meta.sample_rate != 16_000
            or meta.channels != 1
        )
        backend_name = type(active_transcriber).__name__

        if needs_prepare:
            with self._budget.temp_workspace("sensa_asr_") as tmp:
                wav_path = self.extract_audio(path, tmp / "prepared_16k.wav", sample_rate=16_000, channels=1)
                raw_text = str(active_transcriber.transcribe(wav_path) or "").strip()
        else:
            raw_text = str(active_transcriber.transcribe(path) or "").strip()

        segments: tuple[TranscriptSegment, ...] = ()
        if raw_text:
            end_sec = round(max(0.1, float(meta.duration_sec or 1.0)), 3)
            segments = (TranscriptSegment(start_sec=0.0, end_sec=end_sec, text=raw_text),)

        return Transcript(
            source_path=str(path),
            text=raw_text,
            segments=segments,
            backend=backend_name,
        )
