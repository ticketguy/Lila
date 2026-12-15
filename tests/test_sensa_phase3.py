"""Phase 3 tests: raw C11 speech/motion kernels, ONNX subprocess isolation, and Harness/Daemon wiring."""

from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

from src.capability_engine import CapabilityEngine
from src.harness.media_adapter import SensaCapabilityProvider, attach_sensa_provider, detach_sensa_provider
from src.harness.media_ingest import extract_image_context, extract_video_context, format_image_context_block, format_video_context_block
from src.harness.tools import ToolRegistry
from src.sensa import Sensa, SensaConfig
from src.sensa.native import (
    is_native_available,
    native_bg_subtract_boxes,
    native_rnnoise_enhance,
    native_spectral_denoise,
)

SENSA_ROOT = Path(__file__).resolve().parents[1] / "src" / "sensa"
MODELS_DIR = Path(__file__).resolve().parents[2] / "models" / "sensa"


def _ffmpeg(args: list[str]) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", *args],
        check=True,
        capture_output=True,
        text=True,
    )


class TestSensaPhase3C11AndArchitecture(unittest.TestCase):
    def test_spectral_denoise_c11_snr_and_noise_reduction(self) -> None:
        self.assertTrue(is_native_available())
        sr = 16_000
        t = np.arange(sr, dtype=np.float64) / float(sr)
        clean_sig = 0.35 * np.sin(2.0 * np.pi * 440.0 * t)
        # Put speech-like active second half, pure noise first half so Pass-1 measures noise floor
        env = np.where(t >= 0.4, 1.0, 0.0)
        rng = np.random.default_rng(10)
        noise = 0.08 * rng.normal(0.0, 1.0, size=sr)
        noisy_i16 = np.clip((clean_sig * env + noise) * 32767.0, -32768, 32767).astype(np.int16)

        res = native_spectral_denoise(noisy_i16, sample_rate=sr)
        self.assertIsNotNone(res)
        assert res is not None
        out_pcm, est_snr = res
        self.assertEqual(out_pcm.shape, noisy_i16.shape)
        self.assertGreater(est_snr, 1.0)
        # Quiet noise floor RMS in [0..0.35s] must drop noticeably
        in_noise_rms = float(np.sqrt(np.mean(noisy_i16[:5000].astype(np.float64) ** 2)))
        out_noise_rms = float(np.sqrt(np.mean(out_pcm[:5000].astype(np.float64) ** 2)))
        self.assertLess(out_noise_rms, in_noise_rms * 0.65)

    def test_rnnoise_c11_batched_enhance(self) -> None:
        try:
            import pyrnnoise.rnnoise as rn_mod
        except ImportError:
            self.skipTest("pyrnnoise not installed")
        t = np.arange(48_000, dtype=np.float64) / 48_000.0
        pcm = np.clip((0.25 * np.sin(2.0 * np.pi * 440.0 * t)) * 32767.0, -32768, 32767).astype(np.int16)
        res = native_rnnoise_enhance(rn_mod.LIBRNNOISE, pcm, wet_mix=0.8)
        self.assertIsNotNone(res)
        assert res is not None
        cleaned, mean_vad = res
        self.assertEqual(cleaned.shape, pcm.shape)
        self.assertGreaterEqual(mean_vad, 0.0)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            wav_in = d / "in.wav"
            _ffmpeg(["-f", "lavfi", "-i", "sine=frequency=440:duration=0.6", "-ar", "16000", "-ac", "1", str(wav_in)])
            sensa = Sensa(SensaConfig(work_dir=d / "work"))
            out_spec = sensa.audio.enhance_speech(wav_in, d / "spec.wav", backend="c11_spectral")
            out_rnn_c = sensa.audio.enhance_speech(wav_in, d / "rnn_c.wav", backend="rnnoise_c11")
            self.assertTrue(out_spec.is_file() and out_spec.stat().st_size > 44)
            self.assertTrue(out_rnn_c.is_file() and out_rnn_c.stat().st_size > 44)
            sensa.close()

    def test_bg_subtract_boxes_and_tracking_bg_median(self) -> None:
        # 12 frames with moving solid square across static striped background
        n_frames, gh, gw = 12, 90, 160
        bg = np.full((gh, gw, 3), 25, dtype=np.uint8)
        for gx in range(0, gw, 20):
            bg[:, gx : gx + 1, :] = [70, 80, 95]
        grids = np.empty((n_frames, gh, gw, 3), dtype=np.uint8)
        for idx in range(n_frames):
            f = bg.copy()
            x0 = 10 + idx * 11
            f[35:55, x0 : x0 + 18, :] = [20, 230, 210]
            grids[idx] = f

        boxes_mid = native_bg_subtract_boxes(grids, 6, diff_threshold=25, min_cells=10, scale_x=4.0, scale_y=4.0)
        self.assertIsNotNone(boxes_mid)
        assert boxes_mid is not None
        self.assertEqual(len(boxes_mid), 1)
        x1, y1, x2, y2 = boxes_mid[0]
        self.assertAlmostEqual((x1 + x2) * 0.5, (10 + 6 * 11 + 9) * 4.0, delta=12.0)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            fps_list: list[Path] = []
            for idx in range(10):
                im = Image.new("RGB", (320, 180), (20, 24, 34))
                dr = ImageDraw.Draw(im)
                cx = 30 + idx * 26
                dr.ellipse((cx - 16, 74, cx + 16, 106), fill=(30, 225, 200))
                fp = d / f"bg_{idx:02d}.png"
                im.save(fp)
                fps_list.append(fp)

            sensa = Sensa(SensaConfig(work_dir=d / "work", models_dir=d / "nomodels"))
            tracks = sensa.tracking.track_frames(fps_list, fps=10.0, motion_backend="bg_median")
            self.assertEqual(len(tracks), 1)
            self.assertGreaterEqual(len(tracks[0].points), 9)
            sensa.close()

    def test_onnx_worker_subprocess_isolation_and_unload(self) -> None:
        onnx_path = MODELS_DIR / "yolox_s.onnx"
        if not onnx_path.is_file():
            self.skipTest("yolox_s.onnx missing")

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            img_path = d / "sample.jpg"
            Image.new("RGB", (320, 240), (30, 40, 60)).save(img_path)
            cfg = SensaConfig(
                work_dir=d / "work",
                models_dir=MODELS_DIR,
                detection_model_path=onnx_path,
                detection_isolation="subprocess",
            )
            with Sensa(cfg) as sensa:
                dets = sensa.vision.detect_objects(img_path)
                self.assertIsInstance(dets, list)
                worker = sensa.vision._onnx_detector
                self.assertIsNotNone(worker)
                proc = getattr(worker, "_proc", None)
                self.assertIsNotNone(proc)
                assert proc is not None
                self.assertIsNone(proc.poll())  # alive before unload
                sensa.vision.unload()
                self.assertIsNotNone(proc.poll())  # deterministically exited!
                self.assertIsNone(sensa.vision._onnx_detector)

    def test_harness_v02_tools_and_media_ingest_sensa_wiring(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            cap = CapabilityEngine()
            regs = ToolRegistry()
            prov, _ = attach_sensa_provider(
                cap.providers,
                tool_registry=regs,
                sensa_config=SensaConfig(work_dir=d / "work", models_dir=d / "nomodels"),
            )
            self.assertEqual(prov.version, "0.2.0")
            for name in (
                "sensa_observe",
                "sensa_detect_objects",
                "sensa_track_objects",
                "sensa_inspect_media",
                "sensa_prepare_audio",
            ):
                self.assertIsNotNone(regs.get(name), f"Missing tool {name}")

            # Test image context extraction + video context extraction through media_ingest
            img = Image.new("RGB", (200, 120), (15, 25, 45))
            ImageDraw.Draw(img).rectangle((40, 30, 150, 90), fill=(235, 180, 40))
            ip = d / "card.png"
            img.save(ip)
            ic = extract_image_context(ip.read_bytes(), sensa=prov.sensa, filename="card.png")
            self.assertTrue(ic["ok"])
            self.assertGreaterEqual(len(ic["detections"]), 1)
            self.assertIn("Sensa perception", format_image_context_block(ic))

            vid = d / "clip.mp4"
            _ffmpeg([
                "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10:duration=1.2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vid),
            ])
            vc = extract_video_context(str(vid), sensa=prov.sensa, max_frames=3)
            self.assertTrue(vc["ok"])
            self.assertIn("track_count", vc)
            self.assertIn("tracks=", format_video_context_block(vc))

            obs_res = regs.get("sensa_observe").execute(media_path=str(ip))
            self.assertTrue(obs_res.success)
            detach_sensa_provider(cap.providers)
            prov.close()

    def test_ast_standalone_isolation_preserved_phase3(self) -> None:
        forbidden = ("src.core", "src.harness", "src.daemon", "src.oia", "src.capability_engine", "engine")
        for py_file in SENSA_ROOT.rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(any(alias.name == p or alias.name.startswith(p + ".") for p in forbidden))
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    self.assertFalse(any(node.module == p or node.module.startswith(p + ".") for p in forbidden))


if __name__ == "__main__":
    unittest.main()
