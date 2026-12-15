















































































































































































































































































































































































































































































        repo_root = Path(__file__).resolve().parents[1]

        self.assertNotIn(repo_root, config.recordings_dir.parents)
        self.assertIn("experiments", config.asr_executable.parts)
        self.assertIn("experiments", config.asr_model.parts)
        self.assertIsNone(config.capture_device)
        self.assertEqual(config.sample_rate, 16_000)
        self.assertEqual(config.recordings_dir.parts[-2:], ("lila", "recordings"))

    def test_voice_assets_and_capture_source_can_be_overridden_per_machine(self):
        with patch.dict(os.environ, {
            "LILA_VOICE_HOME": str(self.root / "voice assets"),
            "LILA_VOICE_ASR_EXECUTABLE": str(self.root / "bin" / "parakeet"),
            "LILA_VOICE_ASR_MODEL": str(self.root / "models" / "custom.bin"),
            "LILA_VOICE_CAPTURE_DEVICE": "custom.source",
            "LILA_RECORDINGS_DIR": str(self.root / "private-recordings"),
        }):
            config = VoiceConfig()

        self.assertEqual(config.asr_executable, self.root / "bin" / "parakeet")
        self.assertEqual(config.asr_model, self.root / "models" / "custom.bin")
        self.assertEqual(config.capture_device, "custom.source")
        self.assertEqual(config.recordings_dir, self.root / "private-recordings")

    def test_live_voice_stream_chunks_speech_emits_callbacks_and_writes_wav(self):
        import io
        import wave
        import numpy as np
        from src.vtalks.session import _LiveVoiceStream

        sr = 16_000
        t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False)
        speech = (0.25 * np.sin(2 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
        silence = np.zeros(int(sr * 0.7), dtype=np.int16)
        pcm_stream = io.BytesIO(speech.tobytes() + silence.tobytes())

        fake_proc = Mock()
        fake_proc.stdout = pcm_stream

        class PcmTranscriber:
            def __init__(self):
                self.chunks = []

            def transcribe(self, audio_path):
                raise AssertionError("full-file transcribe should not be needed")

            def transcribe_pcm(self, samples):
                self.chunks.append(len(samples))
                return "hello lila"

        transcriber = PcmTranscriber()
        events = []
        audio_path = self.root / "streamed.wav"
        stream = _LiveVoiceStream(
            process=fake_proc,
            audio_path=audio_path,
            transcriber=transcriber,
            sample_rate=sr,
            chunk_seconds=4.0,
            silence_seconds=0.6,
            rms_threshold=0.015,
            on_transcript=lambda chunk, acc, final: events.append((chunk, acc, final)),
        )
        stream.start()
        combined = stream.finish(timeout_seconds=5.0)

        self.assertEqual(combined, "hello lila")
        self.assertEqual(len(transcriber.chunks), 1)
        self.assertEqual(events, [("hello lila", "hello lila", False)])
        with wave.open(str(audio_path), "rb") as wav:
            self.assertEqual(wav.getnchannels(), 1)
            self.assertEqual(wav.getsampwidth(), 2)
            self.assertEqual(wav.getframerate(), sr)
            self.assertGreater(wav.getnframes(), 0)

    def test_private_session_never_streams_live_transcripts(self):
        class DualTranscriber:
            def transcribe(self, audio_path):
                return "secret passphrase"

            def transcribe_pcm(self, samples):
                raise AssertionError("private session must never call transcribe_pcm")

        voice = self.voice(transcriber=DualTranscriber())
        voice.config.live_transcription = True
        with patch.object(voice._capture, "start_raw", side_effect=AssertionError("must not stream raw")):
            with patch("src.core.voice.subprocess.Popen", side_effect=FakeCaptureProcess):
                with patch("src.core.voice.time.sleep"):
                    started = voice.start_private_session()
                    result = voice.stop_private_session(started["session_id"])

        self.assertEqual(result, "secret passphrase")

    def test_vtalks_edge_guard_stabilizes_right_edge_and_flushes(self):
        from src.vtalks.asr import VTalksToken
        from src.vtalks.session import VTalksEdgeGuard

        guard = VTalksEdgeGuard(guard_ms=350, left_context_ms=1200)
        # First stride (0..1200ms): "testing" is safe (ends 600ms), "now" is inside 350ms guard (ends 1100ms)
        t1 = [
            VTalksToken(" testing", 100, 600, True),
            VTalksToken(" now", 700, 1100, True),
        ]
        committed1, live1 = guard.update(t1, window_start_ms=0, window_end_ms=1200, flush=False)
        self.assertEqual(committed1, "")
        self.assertEqual(live1, "testing now")

        # Second stride (0..2000ms): "testing" agrees -> committed; "working" is inside guard (ends 1900ms)
        t2 = [
            VTalksToken(" testing", 100, 600, True),
            VTalksToken(" now", 700, 1050, True),
            VTalksToken(" work", 1200, 1500, True),
            VTalksToken("ing", 1500, 1900, False),
        ]
        committed2, live2 = guard.update(t2, window_start_ms=0, window_end_ms=2000, flush=False)
        self.assertEqual(committed2, "testing")
        self.assertEqual(live2, "testing now working")

        # Flush at EOS commits remaining tentative words
        committed3, live3 = guard.update(t2, window_start_ms=0, window_end_ms=2000, flush=True)
        self.assertEqual(committed3, "testing now working")
        self.assertEqual(live3, "testing now working")

    def test_live_voice_stream_uses_vtalks_pulsestream_when_available(self):
        import io
        import wave
        import numpy as np
        from src.vtalks.asr import VTalksToken
        from src.vtalks.session import _LiveVoiceStream

        sr = 16000
        t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
        tone = (np.sin(2 * np.pi * 440 * t) * 12000).astype(np.int16)
        pcm_stream = io.BytesIO(tone.tobytes())

        fake_proc = Mock()
        fake_proc.stdout = pcm_stream

        class PulseTranscriber:
            def __init__(self):
                self.calls = 0

            def transcribe_pulse_tokens(self, samples, *, audio_ctx=0, on_token=None):
                self.calls += 1
                return [
                    VTalksToken(" open", 100, 400, True),
                    VTalksToken(" browser", 450, 900, True),
                ]

        transcriber = PulseTranscriber()
        events = []
        audio_path = self.root / "pulse.wav"
        stream = _LiveVoiceStream(
            process=fake_proc,
            audio_path=audio_path,
            transcriber=transcriber,
            sample_rate=sr,
            chunk_seconds=1.0,
            silence_seconds=0.35,
            rms_threshold=0.015,
            on_transcript=lambda committed, live, final: events.append((committed, live, final)),
        )
        stream.start()
        combined = stream.finish(timeout_seconds=5.0)

        self.assertEqual(combined, "open browser")
        self.assertGreaterEqual(transcriber.calls, 1)
        self.assertTrue(any(live == "open browser" for _c, live, _f in events))


if __name__ == "__main__":
    unittest.main()