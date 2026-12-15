"""Local audio capture adapter backed directly by Pure C11 `libvtalks_audio` (zero parecord subprocesses)."""
from __future__ import annotations

import os
import threading
import time
import wave
from pathlib import Path

from .contracts import MicrophoneError, VoiceConfig
from .native import VTalksAudioNative


class _NativeAudioCaptureHandle:
    """Process-compatible handle backed by pure C11 `libvtalks_audio` (miniaudio + C11 DSP)."""

    def __init__(self, *, sample_rate: int, audio_path: Path | None = None, raw_pipe: bool = False) -> None:
        self._sample_rate = sample_rate
        self._audio_path = audio_path
        self._stop_event = threading.Event()
        self._returncode: int | None = None
        self._engine = VTalksAudioNative(enable_hardware_io=True, auto_barge_in_duck=True)
        self._engine.start()

        self.stdout = None
        self._write_fd: int | None = None
        if raw_pipe:
            r_fd, w_fd = os.pipe()
            self.stdout = os.fdopen(r_fd, "rb", buffering=0)
            self._write_fd = w_fd

        self._thread = threading.Thread(target=self._pump_loop, name="vtalks-c11-capture", daemon=True)
        self._thread.start()

    def _pump_loop(self) -> None:
        wav_file: wave.Wave_write | None = None
        try:
            if self._audio_path is not None:
                wav_file = wave.open(str(self._audio_path), "wb")
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(self._sample_rate)

            while not self._stop_event.is_set():
                pcm = self._engine.read_clean_mic_pcm16(1600)
                if pcm:
                    if wav_file is not None:
                        wav_file.writeframes(pcm)
                    if self._write_fd is not None:
                        try:
                            os.write(self._write_fd, pcm)
                        except OSError:
                            break
                else:
                    time.sleep(0.01)
            self._returncode = 0
        except Exception:
            self._returncode = 1
        finally:
            if wav_file is not None:
                try:
                    wav_file.close()
                except Exception:
                    pass
            if self._write_fd is not None:
                try:
                    os.close(self._write_fd)
                except OSError:
                    pass
                self._write_fd = None
            self._engine.close()

    def poll(self) -> int | None:
        return self._returncode

    def send_signal(self, _sig: int) -> None:
        self._stop_event.set()

    def terminate(self) -> None:
        self._stop_event.set()

    def kill(self) -> None:
        self._stop_event.set()

    def wait(self, timeout: float | None = None) -> int:
        self._stop_event.set()
        self._thread.join(timeout=timeout)
        return 0 if self._returncode is None else self._returncode


class AudioCapture:
    """Thin Python adapter for `session.py` delegating 100% of audio capture to C11 `libvtalks_audio`."""

    def __init__(self, config: VoiceConfig):
        self.config = config

    def command(self, audio_path: Path) -> list[str]:
        return ["libvtalks_audio", str(audio_path)]

    def raw_command(self) -> list[str]:
        return ["libvtalks_audio", "--raw"]

    @staticmethod
    def start(command: list[str]) -> _NativeAudioCaptureHandle:
        audio_path = Path(command[-1]) if command and command[-1].lower().endswith(".wav") else None
        return _NativeAudioCaptureHandle(sample_rate=16000, audio_path=audio_path)

    @staticmethod
    def start_raw(_command: list[str]) -> _NativeAudioCaptureHandle:
        return _NativeAudioCaptureHandle(sample_rate=16000, raw_pipe=True)

    @staticmethod
    def can_stream_raw() -> bool:
        return VTalksAudioNative.is_available()

    def validate(self, audio_path: Path) -> None:
        try:
            with wave.open(str(audio_path), "rb") as recording:
                valid_audio = (
                    recording.getnchannels() == 1
                    and recording.getframerate() == self.config.sample_rate
                    and recording.getnframes() > 0
                )
        except (OSError, EOFError, wave.Error) as exc:
            raise MicrophoneError(
                f"Microphone produced an invalid WAV recording: {audio_path}"
            ) from exc
        if not valid_audio:
            raise MicrophoneError(
                f"Microphone recording is empty or has an invalid format: {audio_path}"
            )

    @staticmethod
    def stop(process: _NativeAudioCaptureHandle) -> None:
        process.terminate()
        process.wait(timeout=5)
