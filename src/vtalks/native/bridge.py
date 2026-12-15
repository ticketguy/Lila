"""Thin ctypes bridge to bare-metal C11 libvtalks_dsp.so."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np


class VTalksDspConfigC(ctypes.Structure):
    _fields_ = [
        ("enable_aec", ctypes.c_int),
        ("aec_step_size", ctypes.c_float),
        ("aec_dtd_ratio", ctypes.c_float),
        ("enable_denoise", ctypes.c_int),
        ("denoise_min_gain", ctypes.c_float),
        ("denoise_alpha_dd", ctypes.c_float),
        ("denoise_over_sub", ctypes.c_float),
        ("enable_agc", ctypes.c_int),
        ("agc_target_rms", ctypes.c_float),
        ("agc_max_gain_lin", ctypes.c_float),
        ("vad_snr_voiced", ctypes.c_float),
        ("vad_snr_unvoiced", ctypes.c_float),
        ("vad_min_band_energy", ctypes.c_float),
        ("vad_click_high_ratio", ctypes.c_float),
        ("vad_onset_frames", ctypes.c_int),
        ("vad_hangover_frames", ctypes.c_int),
        ("yin_f0_min_hz", ctypes.c_float),
        ("yin_f0_max_hz", ctypes.c_float),
        ("yin_threshold", ctypes.c_float),
        ("eou_quick_ms", ctypes.c_float),
        ("eou_confident_ms", ctypes.c_float),
        ("barge_in_min_ms", ctypes.c_float),
        ("eou_mu", ctypes.c_float * 3),
        ("eou_std", ctypes.c_float * 3),
        ("eou_w", ctypes.c_float * 3),
        ("eou_bias", ctypes.c_float),
    ]


class VTalksFrameResultC(ctypes.Structure):
    _fields_ = [
        ("vad_active", ctypes.c_int32),
        ("turn_code", ctypes.c_int32),
        ("voice_quality", ctypes.c_int32),
        ("burst_ms", ctypes.c_int32),
        ("trailing_sil_ms", ctypes.c_int32),
        ("in_rms_db", ctypes.c_float),
        ("out_rms_db", ctypes.c_float),
        ("noise_floor_db", ctypes.c_float),
        ("frame_snr_db", ctypes.c_float),
        ("f0_hz", ctypes.c_float),
        ("f0_slope_st_s", ctypes.c_float),
        ("eou_prob", ctypes.c_float),
        ("agc_gain_db", ctypes.c_float),
        ("high_ratio", ctypes.c_float),
        ("aec_erle_db", ctypes.c_float),
        ("aec_double_talk", ctypes.c_int32),
        ("speaker_f0_base_hz", ctypes.c_float),
        ("speaker_db_base", ctypes.c_float),
    ]


class VTalksWordStressC(ctypes.Structure):
    _fields_ = [
        ("word_db_mean", ctypes.c_float),
        ("delta_db", ctypes.c_float),
        ("word_f0_mean_hz", ctypes.c_float),
        ("delta_f0_hz", ctypes.c_float),
        ("f0_slope_st_s", ctypes.c_float),
        ("dur_ratio", ctypes.c_float),
        ("is_emphasized", ctypes.c_int32),
        ("is_falling_f0", ctypes.c_int32),
        ("is_rising_f0", ctypes.c_int32),
        ("is_tense", ctypes.c_int32),
        ("frames_matched", ctypes.c_int32),
    ]


class VTalksSculptParamsC(ctypes.Structure):
    _fields_ = [
        ("pitch_shift_st", ctypes.c_float),
        ("phrase_arc_st", ctypes.c_float),
        ("chest_db", ctypes.c_float),
        ("body_db", ctypes.c_float),
        ("presence_db", ctypes.c_float),
        ("air_db", ctypes.c_float),
        ("breath_mix", ctypes.c_float),
        ("out_gain_db", ctypes.c_float),
    ]


class VTalksDspNative:
    """Zero-bloat Python wrapper around libvtalks_dsp.so."""

    def __init__(self, lib_path: Path | None = None, config: VTalksDspConfigC | None = None) -> None:
        self.lib_path = Path(lib_path) if lib_path else Path(__file__).resolve().parent / "libvtalks_dsp.so"
        self._lib = ctypes.CDLL(str(self.lib_path))
        self._bind()
        if config is None:
            config = VTalksDspConfigC()
            self._lib.vtalks_dsp_default_config(ctypes.byref(config))
        self.config = config
        self._state = self._lib.vtalks_dsp_create(ctypes.byref(self.config))
        if not self._state:
            raise RuntimeError("vtalks_dsp_create returned NULL")

    def _bind(self) -> None:
        lib = self._lib
        lib.vtalks_dsp_default_config.argtypes = [ctypes.POINTER(VTalksDspConfigC)]
        lib.vtalks_dsp_default_config.restype = None
        lib.vtalks_dsp_state_size.argtypes = []
        lib.vtalks_dsp_state_size.restype = ctypes.c_size_t
        lib.vtalks_dsp_create.argtypes = [ctypes.POINTER(VTalksDspConfigC)]
        lib.vtalks_dsp_create.restype = ctypes.c_void_p
        lib.vtalks_dsp_destroy.argtypes = [ctypes.c_void_p]
        lib.vtalks_dsp_destroy.restype = None
        lib.vtalks_dsp_reset.argtypes = [ctypes.c_void_p]
        lib.vtalks_dsp_reset.restype = None
        lib.vtalks_dsp_set_assistant_speaking.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.vtalks_dsp_set_assistant_speaking.restype = None
        lib.vtalks_dsp_process_stream_with_ref_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(VTalksFrameResultC),
            ctypes.c_int,
        ]
        lib.vtalks_dsp_process_stream_with_ref_f32.restype = ctypes.c_int
        lib.vtalks_dsp_process_stream_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(VTalksFrameResultC),
            ctypes.c_int,
        ]
        lib.vtalks_dsp_process_stream_f32.restype = ctypes.c_int
        lib.vtalks_stress_bridge_query.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.POINTER(VTalksWordStressC),
        ]
        lib.vtalks_stress_bridge_query.restype = ctypes.c_int
        lib.vtalks_sculpt_preset.argtypes = [ctypes.c_char_p, ctypes.POINTER(VTalksSculptParamsC)]
        lib.vtalks_sculpt_preset.restype = None
        lib.vtalks_sculpt_apply_f32.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(VTalksSculptParamsC),
        ]
        lib.vtalks_sculpt_apply_f32.restype = ctypes.c_int

    @property
    def state_bytes(self) -> int:
        return int(self._lib.vtalks_dsp_state_size())

    def reset(self) -> None:
        self._lib.vtalks_dsp_reset(self._state)

    def set_assistant_speaking(self, speaking: bool) -> None:
        self._lib.vtalks_dsp_set_assistant_speaking(self._state, 1 if speaking else 0)

    def process_stream_f32(
        self,
        pcm: np.ndarray,
        ref_pcm: np.ndarray | None = None,
    ) -> tuple[np.ndarray, list[VTalksFrameResultC]]:
        inp = np.ascontiguousarray(pcm, dtype=np.float32)
        out = np.empty_like(inp)
        n_frames = inp.size // 160
        res_arr = (VTalksFrameResultC * n_frames)()
        if ref_pcm is not None:
            ref = np.ascontiguousarray(ref_pcm, dtype=np.float32)
            if ref.size < inp.size:
                ref = np.pad(ref, (0, inp.size - ref.size), mode="constant")
            rc = self._lib.vtalks_dsp_process_stream_with_ref_f32(
                self._state,
                inp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ref.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(inp.size),
                res_arr,
                n_frames,
            )
        else:
            rc = self._lib.vtalks_dsp_process_stream_f32(
                self._state,
                inp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(inp.size),
                res_arr,
                n_frames,
            )
        if rc < 0:
            raise RuntimeError(f"vtalks_dsp_process_stream failed: rc={rc}")
        return out, list(res_arr)

    def query_word_stress(
        self,
        t_start_ms: int,
        t_end_ms: int,
        avg_word_ms: float = 260.0,
    ) -> VTalksWordStressC:
        """Level 1 VTalks-StressBridge: fuse C11 10ms prosody over [t_start_ms, t_end_ms]."""
        out = VTalksWordStressC()
        rc = self._lib.vtalks_stress_bridge_query(
            self._state,
            int(max(0, t_start_ms)),
            int(max(t_start_ms + 10, t_end_ms)),
            float(avg_word_ms),
            ctypes.byref(out),
        )
        if rc < 0:
            raise RuntimeError(f"vtalks_stress_bridge_query failed: rc={rc}")
        return out

    def sculpt_emotion_f32(
        self,
        pcm: np.ndarray,
        *,
        sample_rate: int = 24000,
        emotion: str = "neutral",
        params: VTalksSculptParamsC | None = None,
    ) -> np.ndarray:
        """Apply C11 frequency-domain emotion sculpting (Hz pitch + 4-band tilt + breathiness)."""
        inp = np.ascontiguousarray(pcm, dtype=np.float32)
        out = np.empty_like(inp)
        if params is None:
            params = VTalksSculptParamsC()
            self._lib.vtalks_sculpt_preset(emotion.encode("utf-8"), ctypes.byref(params))
        rc = self._lib.vtalks_sculpt_apply_f32(
            inp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(inp.size),
            int(sample_rate),
            ctypes.byref(params),
        )
        if rc != 0:
            raise RuntimeError(f"vtalks_sculpt_apply_f32 failed: rc={rc}")
        return out

    def close(self) -> None:
        if getattr(self, "_state", None):
            self._lib.vtalks_dsp_destroy(self._state)
            self._state = None

    def __del__(self) -> None:
        self.close()
