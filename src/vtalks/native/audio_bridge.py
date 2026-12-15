"""ctypes bridge to pure C11 full-duplex `libvtalks_audio.so` / `vtalks_audio.dll`."""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Optional

import numpy as np

from .bridge import VTalksDspConfigC, VTalksFrameResultC, VTalksWordStressC

_NATIVE_DIR = Path(__file__).resolve().parent


class VTalksAudioConfigC(ctypes.Structure):
    _fields_ = [
        ("sample_rate", ctypes.c_int),
        ("auto_barge_in_duck", ctypes.c_int),
        ("duck_fade_ms", ctypes.c_int),
        ("enable_hardware_io", ctypes.c_int),
        ("dsp", VTalksDspConfigC),
    ]


class VTalksAudioTelemetryC(ctypes.Structure):
    _fields_ = [
        ("frames_processed", ctypes.c_uint64),
        ("playback_samples_sent", ctypes.c_uint64),
        ("barge_in_events", ctypes.c_uint32),
        ("assistant_speaking", ctypes.c_int32),
        ("ducking_active", ctypes.c_int32),
        ("playback_queued", ctypes.c_uint32),
        ("clean_mic_available", ctypes.c_uint32),
        ("last_dsp", VTalksFrameResultC),
    ]


def _load_audio_lib() -> ctypes.CDLL:
    candidates = [
        _NATIVE_DIR / "libvtalks_audio.so",
        _NATIVE_DIR / "vtalks_audio.dll",
        _NATIVE_DIR / "libvtalks_audio.dylib",
    ]
    for path in candidates:
        if path.is_file():
            lib = ctypes.CDLL(str(path))
            _bind_audio_signatures(lib)
            return lib
    raise FileNotFoundError(f"libvtalks_audio shared library not found in {_NATIVE_DIR}")


def _bind_audio_signatures(lib: ctypes.CDLL) -> None:
    lib.vtalks_audio_default_config.argtypes = [ctypes.POINTER(VTalksAudioConfigC)]
    lib.vtalks_audio_default_config.restype = None

    lib.vtalks_audio_create.argtypes = [ctypes.POINTER(VTalksAudioConfigC)]
    lib.vtalks_audio_create.restype = ctypes.c_void_p

    lib.vtalks_audio_destroy.argtypes = [ctypes.c_void_p]
    lib.vtalks_audio_destroy.restype = None

    lib.vtalks_audio_start.argtypes = [ctypes.c_void_p]
    lib.vtalks_audio_start.restype = ctypes.c_int

    lib.vtalks_audio_stop.argtypes = [ctypes.c_void_p]
    lib.vtalks_audio_stop.restype = None

    lib.vtalks_audio_queue_playback_f32.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32,
    ]
    lib.vtalks_audio_queue_playback_f32.restype = ctypes.c_uint32

    lib.vtalks_audio_read_clean_mic_f32.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32,
    ]
    lib.vtalks_audio_read_clean_mic_f32.restype = ctypes.c_uint32

    lib.vtalks_audio_trigger_barge_in_duck.argtypes = [ctypes.c_void_p]
    lib.vtalks_audio_trigger_barge_in_duck.restype = None

    lib.vtalks_audio_reset_playback_cursor.argtypes = [ctypes.c_void_p]
    lib.vtalks_audio_reset_playback_cursor.restype = None

    lib.vtalks_audio_get_telemetry.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(VTalksAudioTelemetryC),
    ]
    lib.vtalks_audio_get_telemetry.restype = None

    lib.vtalks_audio_query_word_stress.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(VTalksWordStressC),
    ]
    lib.vtalks_audio_query_word_stress.restype = ctypes.c_int


class VTalksAudioNative:
    """Zero-subprocess pure C11 full-duplex audio engine (miniaudio + C11 DSP)."""

    def __init__(self, *, enable_hardware_io: bool = True, auto_barge_in_duck: bool = True) -> None:
        self._lib = _load_audio_lib()
        cfg = VTalksAudioConfigC()
        self._lib.vtalks_audio_default_config(ctypes.byref(cfg))
        cfg.enable_hardware_io = 1 if enable_hardware_io else 0
        cfg.auto_barge_in_duck = 1 if auto_barge_in_duck else 0
        self._handle = self._lib.vtalks_audio_create(ctypes.byref(cfg))
        if not self._handle:
            raise RuntimeError("Failed to initialize pure C11 vtalks_audio engine")
        self._started = False

    def start(self) -> None:
        rc = self._lib.vtalks_audio_start(self._handle)
        if rc != 0:
            raise OSError(f"vtalks_audio_start failed with rc={rc}")
        self._started = True

    def stop(self) -> None:
        if self._handle and self._started:
            self._lib.vtalks_audio_stop(self._handle)
            self._started = False

    def close(self) -> None:
        if self._handle:
            self.stop()
            self._lib.vtalks_audio_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def queue_playback(self, pcm_f32: np.ndarray) -> int:
        arr = np.ascontiguousarray(pcm_f32, dtype=np.float32)
        if arr.size == 0:
            return 0
        ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        return int(self._lib.vtalks_audio_queue_playback_f32(self._handle, ptr, arr.size))

    def read_clean_mic(self, max_samples: int = 1600) -> np.ndarray:
        buf = np.empty(max_samples, dtype=np.float32)
        ptr = buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        got = int(self._lib.vtalks_audio_read_clean_mic_f32(self._handle, ptr, max_samples))
        return buf[:got]

    def read_clean_mic_pcm16(self, max_samples: int = 1600) -> bytes:
        f32 = self.read_clean_mic(max_samples)
        if f32.size == 0:
            return b""
        clipped = np.clip(f32, -1.0, 1.0)
        return (clipped * 32767.0).astype("<i2").tobytes()

    def trigger_barge_in_duck(self) -> None:
        self._lib.vtalks_audio_trigger_barge_in_duck(self._handle)

    def telemetry(self) -> VTalksAudioTelemetryC:
        out = VTalksAudioTelemetryC()
        self._lib.vtalks_audio_get_telemetry(self._handle, ctypes.byref(out))
        return out

    @staticmethod
    def is_available() -> bool:
        try:
            _load_audio_lib()
            return True
        except Exception:
            return False
