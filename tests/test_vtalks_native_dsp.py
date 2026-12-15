"""Thorough integration, live-audio, AEC, privacy & endurance tests for vTalks C11 DSP."""

from __future__ import annotations

import io
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np

from src.vtalks import (
    LilaVoice,
    VTalksDspNative,
    VoiceConfig,
)
from src.vtalks.session import _LiveVoiceStream

SR = 16_000
REAL_AUDIO_DIR = Path("/home/ticket/workspaces/lila/experiments/vtalks_math/real_audio")


def _load_wav_mono_f32(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        assert wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == SR
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


class VTalksNativeDspWiringTests(unittest.TestCase):
    def test_01_native_c11_library_loads_and_reports_mcu_state_size(self):
        dsp = VTalksDspNative()
        try:
            self.assertTrue(dsp.lib_path.is_file())
            self.assertLess(dsp.state_bytes, 96 * 1024)
            self.assertEqual(dsp.config.enable_aec, 1)
            self.assertEqual(dsp.config.enable_denoise, 1)
            self.assertEqual(dsp.config.enable_agc, 1)
        finally:
            dsp.close()

    def test_02_live_stream_with_c11_dsp_handles_immediate_onset_speech_and_emits_telemetry(self):
        # Reproduces push-to-talk immediate speech at t=0.0s (no leading silence)
        t = np.linspace(0, 0.5, int(SR * 0.5), endpoint=False)
        speech = (0.25 * np.sin(2 * np.pi * 220.0 * t) * 32767.0).astype(np.int16)
        silence = np.zeros(int(SR * 0.7), dtype=np.int16)
        pcm_stream = io.BytesIO(speech.tobytes() + silence.tobytes())

        fake_proc = Mock()
        fake_proc.stdout = pcm_stream

        class FakeTranscriber:
            def __init__(self):
                self.chunks = []

            def transcribe(self, audio_path):
                return "hello lila"

            def transcribe_pcm(self, samples):
                self.chunks.append(len(samples))
                return "hello lila"

        transcriber = FakeTranscriber()
        transcript_events = []
        dsp_events = []
        with TemporaryDirectory() as tmp:
            audio_path = Path(tmp) / "live_c11.wav"
            stream = _LiveVoiceStream(
                process=fake_proc,
                audio_path=audio_path,
                transcriber=transcriber,
                sample_rate=SR,
                chunk_seconds=4.0,
                silence_seconds=0.6,
                rms_threshold=0.015,
                on_transcript=lambda c, acc, f: transcript_events.append((c, acc, f)),
                use_native_dsp=True,
                on_dsp_frame=dsp_events.append,
            )
            self.assertTrue(stream.native_dsp_active)
            stream.start()
            combined = stream.finish(timeout_seconds=5.0)

            self.assertEqual(combined, "hello lila")
            self.assertGreaterEqual(len(transcriber.chunks), 1)
            self.assertGreaterEqual(len(transcript_events), 1)
            self.assertGreaterEqual(len(dsp_events), 10)
            # Telemetry must preserve pre-AGC in_rms_db and log agc_gain_db
            for ev in dsp_events:
                self.assertIn("in_rms_db", ev)
                self.assertIn("out_rms_db", ev)
                self.assertIn("agc_gain_db", ev)
                self.assertIn("eou_prob", ev)
                self.assertIn("aec_erle_db", ev)
            self.assertTrue(any(ev["vad_active"] for ev in dsp_events))
            self.assertTrue(audio_path.is_file())
            with wave.open(str(audio_path), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getframerate(), SR)
                self.assertGreater(wf.getnframes(), 0)

    def test_03_pre_agc_loudness_preserves_whisper_vs_loud_cue(self):
        rng = np.random.default_rng(42)
        noise = (0.0008 * rng.standard_normal(SR * 3)).astype(np.float32)
        t = np.arange(SR * 2, dtype=np.float32) / SR
        # Whisper-level voice (~ -48 dBFS) vs loud voice (~ -18 dBFS)
        quiet_voice = (0.004 * (np.sin(2 * np.pi * 120 * t) + 0.7 * np.sin(2 * np.pi * 240 * t))).astype(np.float32)
        loud_voice = (0.12 * (np.sin(2 * np.pi * 120 * t) + 0.7 * np.sin(2 * np.pi * 240 * t))).astype(np.float32)

        sig_quiet = noise.copy()
        sig_quiet[SR // 2 : SR // 2 + SR * 2] += quiet_voice
        sig_loud = noise.copy()
        sig_loud[SR // 2 : SR // 2 + SR * 2] += loud_voice

        dsp = VTalksDspNative()
        try:
            _, res_q = dsp.process_stream_f32(sig_quiet)
            dsp.reset()
            _, res_l = dsp.process_stream_f32(sig_loud)
        finally:
            dsp.close()

        q_in_db = float(np.median([r.in_rms_db for r in res_q[80:220]]))
        l_in_db = float(np.median([r.in_rms_db for r in res_l[80:220]]))
        q_agc = float(np.median([r.agc_gain_db for r in res_q[120:220]]))
        # Pre-AGC loudness must cleanly separate whisper vs loud by > 20 dB
        self.assertGreater(l_in_db - q_in_db, 20.0)
        # AGC boosts quiet speech while logging positive gain
        self.assertGreater(q_agc, 6.0)

    def test_04_live_stream_with_mdf_aec_reference_cancels_echo_and_detects_double_talk(self):
        rng = np.random.default_rng(7)
        n = SR * 4
        # Colored far-end playback reference
        raw = rng.standard_normal(n).astype(np.float32)
        ref = np.zeros(n, dtype=np.float32)
        lp = 0.0
        for i in range(n):
            lp = 0.7 * lp + 0.3 * float(raw[i]) * 0.25
            ref[i] = lp

        # Room echo (20ms + 55ms reflections) + near-end barge-in from 2.8s..3.7s
        mic = np.zeros(n, dtype=np.float32)
        mic[320:] += 0.42 * ref[:-320]
        mic[880:] += -0.18 * ref[:-880]
        t = np.arange(n, dtype=np.float32) / SR
        barge_mask = (t >= 2.8) & (t < 3.7)
        mic[barge_mask] += 0.14 * np.sin(2 * np.pi * 135.0 * t[barge_mask])

        mic_i16 = np.clip(np.round(mic * 32767.0), -32768, 32767).astype("<i2")
        pcm_stream = io.BytesIO(mic_i16.tobytes())
        fake_proc = Mock()
        fake_proc.stdout = pcm_stream

        ref_cursor = [0]

        def ref_provider(n_samples: int) -> np.ndarray:
            s = ref_cursor[0]
            ref_cursor[0] += n_samples
            return ref[s : s + n_samples]

        class DummyTranscriber:
            def transcribe(self, audio_path):
                return "stop right there"

            def transcribe_pcm(self, samples):
                return "stop right there"

        dsp_events = []
        with TemporaryDirectory() as tmp:
            audio_path = Path(tmp) / "aec_live.wav"
            stream = _LiveVoiceStream(
                process=fake_proc,
                audio_path=audio_path,
                transcriber=DummyTranscriber(),
                sample_rate=SR,
                chunk_seconds=4.0,
                silence_seconds=0.6,
                rms_threshold=0.015,
                on_transcript=None,
                use_native_dsp=True,
                dsp_denoise=False,
                dsp_agc=False,
                dsp_aec=True,
                on_dsp_frame=dsp_events.append,
                aec_ref_provider=ref_provider,
            )
            stream.set_assistant_speaking(True)
            stream.start()
            stream.finish(timeout_seconds=5.0)

        # Converged echo region (1.5s..2.7s -> events 15..27) must show > 15 dB ERLE
        converged_erles = [ev["aec_erle_db"] for ev in dsp_events[15:27]]
        self.assertGreater(float(np.median(converged_erles)), 15.0)
        # Barge-in region (2.9s..3.7s -> events 29..37) must trigger double-talk
        self.assertTrue(any(ev["aec_double_talk"] for ev in dsp_events[28:38]))

    def test_05_legacy_rms_fallback_when_native_dsp_disabled(self):
        t = np.linspace(0, 0.5, int(SR * 0.5), endpoint=False)
        speech = (0.25 * np.sin(2 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
        silence = np.zeros(int(SR * 0.7), dtype=np.int16)
        fake_proc = Mock()
        fake_proc.stdout = io.BytesIO(speech.tobytes() + silence.tobytes())

        class DummyTranscriber:
            def transcribe_pcm(self, samples):
                return "fallback ok"

        with TemporaryDirectory() as tmp:
            stream = _LiveVoiceStream(
                process=fake_proc,
                audio_path=Path(tmp) / "fallback.wav",
                transcriber=DummyTranscriber(),
                sample_rate=SR,
                chunk_seconds=4.0,
                silence_seconds=0.6,
                rms_threshold=0.015,
                on_transcript=None,
                use_native_dsp=False,
            )
            self.assertFalse(stream.native_dsp_active)
            stream.start()
            out = stream.finish(timeout_seconds=5.0)
            self.assertEqual(out, "fallback ok")
            self.assertIsNone(stream.get_dsp_telemetry())

    def test_06_sixty_session_create_process_destroy_endurance(self):
        rng = np.random.default_rng(123)
        chunk = (0.02 * rng.standard_normal(SR // 2)).astype(np.float32)
        for _ in range(60):
            dsp = VTalksDspNative()
            out, res = dsp.process_stream_f32(chunk)
            self.assertEqual(len(out), len(chunk))
            self.assertEqual(len(res), len(chunk) // 160)
            self.assertTrue(np.all(np.isfinite(out)))
            dsp.close()

    def test_07_real_noisy_workspace_recording_snr_and_burst_gate(self):
        # Verifies real noisy Take 4 & Take 2 recordings if present on disk
        take4 = REAL_AUDIO_DIR / "real_04_noisy_typing.wav"
        take2 = REAL_AUDIO_DIR / "real_02_soft_whisper.wav"
        if not (take4.is_file() and take2.is_file()):
            self.skipTest("Real workspace recordings not present on this machine")

        dsp = VTalksDspNative()
        try:
            for wp, min_gain_db in ((take2, 14.0), (take4, 14.0)):
                pcm = _load_wav_mono_f32(wp)
                dsp.reset()
                out, res = dsp.process_stream_f32(pcm)
                self.assertTrue(np.all(np.isfinite(out)))
                vad = np.array([r.vad_active == 1 for r in res], dtype=bool)
                valid = np.arange(len(res)) >= 15
                in_db = np.array([r.in_rms_db for r in res], dtype=np.float32)
                out_db = np.array([r.out_rms_db for r in res], dtype=np.float32)
                snr_in = float(np.median(in_db[vad & valid]) - np.median(in_db[(~vad) & valid]))
                snr_out = float(np.median(out_db[vad & valid]) - np.median(out_db[(~vad) & valid]))
                self.assertGreater(snr_out - snr_in, min_gain_db, f"{wp.name} SNR gain too low")
        finally:
            dsp.close()

    def test_08_lila_voice_api_controls_and_private_oia_isolation(self):
        with TemporaryDirectory() as tmp:
            cfg = VoiceConfig(recordings_dir=Path(tmp))
            self.assertTrue(cfg.use_native_dsp)
            self.assertTrue(cfg.native_dsp_aec)
            voice = LilaVoice(config=cfg)
            voice.set_assistant_speaking(True)
            self.assertTrue(voice._assistant_speaking)
            voice.set_aec_reference_provider(lambda n: np.zeros(n, dtype=np.float32))
            self.assertIsNotNone(voice._aec_ref_provider)
            # No active session -> telemetry cleanly None
            self.assertIsNone(voice.get_dsp_telemetry())

    def test_09_stress_bridge_cuda_code_and_online_baseline_via_ctypes(self):
        rng = np.random.default_rng(99)
        n = int(SR * 2.6)
        pcm = (0.001 * rng.standard_normal(n)).astype(np.float32)
        ph = 0.0
        for i in range(n):
            t = i / SR
            if 0.30 <= t < 1.05:
                ph += 2.0 * np.pi * 120.0 / SR
                pcm[i] += 0.04 * (np.sin(ph) + 0.6 * np.sin(2.0 * ph))
            elif 1.10 <= t < 1.45:
                ph += 2.0 * np.pi * 162.0 / SR
                pcm[i] += 0.08 * (np.sin(ph) + 0.7 * np.sin(2.0 * ph))
            elif 1.50 <= t < 2.30:
                f = 122.0 - 34.0 * (t - 1.50)
                ph += 2.0 * np.pi * f / SR
                pcm[i] += 0.04 * (np.sin(ph) + 0.6 * np.sin(2.0 * ph))

        dsp = VTalksDspNative()
        try:
            _, res = dsp.process_stream_f32(pcm)
            st_base = dsp.query_word_stress(350, 600, avg_word_ms=250.0)
            st_she = dsp.query_word_stress(1100, 1450, avg_word_ms=250.0)
            self.assertEqual(st_base.is_emphasized, 0)
            self.assertEqual(st_she.is_emphasized, 1)
            self.assertGreater(st_she.delta_db, 3.0)
            self.assertGreater(st_she.delta_f0_hz, 25.0)
            self.assertGreater(res[-1].speaker_f0_base_hz, 90.0)
        finally:
            dsp.close()


if __name__ == "__main__":
    unittest.main()
