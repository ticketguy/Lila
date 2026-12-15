"""Phase 2 + C11 accelerator tests for Sensa v0.2."""

from __future__ import annotations

import ast
import importlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from src.sensa import (
    ObservationReport,
    Sensa,
    SensaConfig,
    VisionEngine,
)
from src.sensa.engines.tracking import AppearanceReIdentifier, KalmanBoxPredictor, _linear_sum_assignment
from src.sensa.engines.vision import BoundingBox, OnnxYoloxDetector, _connected_boxes_from_mask, _nms_classwise
from src.sensa.native import (
    is_native_available,
    native_connected_boxes,
    native_extract_appearance,
    native_linear_sum_assignment,
    native_motion_boxes_3frame,
    native_yolox_decode_nms,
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


class TestSensaNativeC11Parity(unittest.TestCase):
    def test_native_library_compiled_and_loaded(self) -> None:
        self.assertTrue(is_native_available(), "libsensa_native.so must be compiled and loaded")

    def test_connected_boxes_c11_vs_python_parity(self) -> None:
        rng = np.random.default_rng(42)
        mask = np.zeros((90, 160), dtype=bool)
        mask[10:25, 15:40] = True
        mask[50:72, 95:130] = True
        # sprinkle 1-pixel noise that should be filtered by min_pixels=12
        for _ in range(15):
            y = int(rng.integers(0, 90))
            x = int(rng.integers(0, 160))
            if not (8 <= y <= 27 and 13 <= x <= 42) and not (48 <= y <= 74 and 93 <= x <= 132):
                mask[y, x] = True

        c_boxes = native_connected_boxes(mask, min_pixels=12, scale_x=4.0, scale_y=3.5)
        self.assertIsNotNone(c_boxes)
        with patch("src.sensa.engines.vision.native_connected_boxes", return_value=None):
            py_boxes = _connected_boxes_from_mask(mask, min_pixels=12, scale_x=4.0, scale_y=3.5)

        self.assertEqual(
            c_boxes,
            [(b.x1, b.y1, b.x2, b.y2) for b in py_boxes],
        )

    def test_motion_boxes_3frame_c11_vs_python_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # Textured background shifted by (+24px, 0) between frames, plus a real moving square
            rng = np.random.default_rng(7)
            bg = rng.integers(30, 180, size=(120, 200, 3), dtype=np.uint8)
            for idx, (shift_x, sq_x) in enumerate([(0, 40), (16, 70), (32, 100)]):
                canvas = np.roll(bg, shift_x, axis=1).copy()
                canvas[45:75, sq_x : sq_x + 25] = [245, 30, 30]
                Image.fromarray(canvas, mode="RGB").save(d / f"f{idx}.png")

            config = SensaConfig(work_dir=d / "work")
            engine = VisionEngine(config, Sensa(config).budget)
            c_boxes = engine.detect_motion_regions(
                d / "f0.png",
                d / "f1.png",
                frame_c=d / "f2.png",
                compensate_camera=True,
            )
            with patch("src.sensa.engines.vision.native_motion_boxes_3frame", return_value=None):
                with patch("src.sensa.engines.vision.native_connected_boxes", return_value=None):
                    py_boxes = engine.detect_motion_regions(
                        d / "f0.png",
                        d / "f1.png",
                        frame_c=d / "f2.png",
                        compensate_camera=True,
                    )
            self.assertEqual(c_boxes, py_boxes)

    def test_appearance_reid_c11_vs_python_parity(self) -> None:
        rng = np.random.default_rng(99)
        arr = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
        bbox = BoundingBox(40, 30, 140, 190)

        c_feat = native_extract_appearance(
            arr, bbox.x1, bbox.y1, bbox.x2, bbox.y2, orig_bbox_w=bbox.width, orig_bbox_h=bbox.height
        )
        self.assertIsNotNone(c_feat)
        with patch("src.sensa.engines.tracking.native_extract_appearance", return_value=None):
            py_feat = AppearanceReIdentifier.extract(arr, bbox)

        assert c_feat is not None and py_feat is not None
        self.assertEqual(c_feat.shape, (67,))
        self.assertLess(float(np.max(np.abs(c_feat - py_feat))), 1e-5)
        self.assertGreater(float(np.dot(c_feat, py_feat)), 0.99999)

    def test_linear_sum_assignment_c11_vs_python_parity(self) -> None:
        rng = np.random.default_rng(123)
        for rows, cols in [(4, 7), (7, 4), (6, 6), (1, 5)]:
            cost = rng.uniform(0.0, 50.0, size=(rows, cols))
            c_pairs = native_linear_sum_assignment(cost)
            self.assertIsNotNone(c_pairs)
            with patch("src.sensa.engines.tracking.native_linear_sum_assignment", return_value=None):
                py_pairs = _linear_sum_assignment(cost)

            assert c_pairs is not None
            self.assertEqual(len(c_pairs), min(rows, cols))
            c_total = sum(cost[r, c] for r, c in c_pairs)
            py_total = sum(cost[r, c] for r, c in py_pairs)
            self.assertAlmostEqual(c_total, py_total, places=9)

    def test_yolox_decode_nms_c11_vs_python_parity(self) -> None:
        ih, iw = 640, 640
        preds = np.zeros((8400, 85), dtype=np.float32)
        # Plant 4 synthetic candidates across stride-8, stride-16, stride-32 + overlapping duplicate
        preds[100, 0:4] = [0.2, 0.3, 1.5, 1.8]
        preds[100, 4] = 0.90
        preds[100, 5 + 2] = 0.85  # class 2 (car)
        # Overlapping duplicate of class 2
        preds[101, 0:4] = [-0.6, 0.2, 1.48, 1.78]
        preds[101, 4] = 0.72
        preds[101, 5 + 2] = 0.80
        # Distinct class 0 (person) at stride 32 (offset 6400 + 1600 = 8000)
        preds[8005, 0:4] = [0.1, 0.1, 0.9, 1.6]
        preds[8005, 4] = 0.82
        preds[8005, 5 + 0] = 0.91

        ratio = min(ih / 720.0, iw / 1280.0)
        c_res = native_yolox_decode_nms(preds, ih, iw, ratio, 1280, 720, 0.25, 0.45, 25)
        self.assertIsNotNone(c_res)
        assert c_res is not None
        self.assertEqual(len(c_res), 2)

        # Compute NumPy reference identically
        grids, strides = [], []
        for st in (8, 16, 32):
            hs, ws = ih // st, iw // st
            xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
            grids.append(np.stack((xv, yv), axis=2).reshape(-1, 2))
            strides.append(np.full((hs * ws, 1), st, dtype=np.float32))
        g_all = np.concatenate(grids, axis=0).astype(np.float32)
        s_all = np.concatenate(strides, axis=0).astype(np.float32)
        cls_ids = np.argmax(preds[:, 5:], axis=1)
        scores = preds[:, 4] * preds[np.arange(preds.shape[0]), 5 + cls_ids]
        valid = scores >= 0.25
        sp, sg, ss, sc, scls = preds[valid], g_all[valid], s_all[valid], scores[valid], cls_ids[valid]
        cx = (sp[:, 0:1] + sg[:, 0:1]) * ss
        cy = (sp[:, 1:2] + sg[:, 1:2]) * ss
        bw = np.exp(np.clip(sp[:, 2:3], -20.0, 20.0)) * ss
        bh = np.exp(np.clip(sp[:, 3:4], -20.0, 20.0)) * ss
        boxes = np.stack(
            [
                np.clip((cx[:, 0] - bw[:, 0] * 0.5) / ratio, 0.0, 1280.0),
                np.clip((cy[:, 0] - bh[:, 0] * 0.5) / ratio, 0.0, 720.0),
                np.clip((cx[:, 0] + bw[:, 0] * 0.5) / ratio, 0.0, 1280.0),
                np.clip((cy[:, 0] + bh[:, 0] * 0.5) / ratio, 0.0, 720.0),
            ],
            axis=1,
        )
        keep = _nms_classwise(boxes, sc, scls, 0.45)
        py_res = [
            (*tuple(int(round(v)) for v in boxes[idx]), float(sc[idx]), int(scls[idx]))
            for idx in keep
        ]
        self.assertEqual([r[:4] for r in c_res], [r[:4] for r in py_res])
        self.assertEqual([r[5] for r in c_res], [r[5] for r in py_res])


class TestSensaPhase2ArchitectureAndCapabilities(unittest.TestCase):
    def test_ast_standalone_isolation_across_phase2_files(self) -> None:
        forbidden_prefixes = (
            "src.core",
            "src.harness",
            "src.daemon",
            "src.oia",
            "src.capability_engine",
            "engine",
        )
        for py_file in SENSA_ROOT.rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(
                            any(
                                alias.name == p or alias.name.startswith(p + ".")
                                for p in forbidden_prefixes
                            ),
                            f"Forbidden import {alias.name} in {py_file}",
                        )
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    self.assertFalse(
                        any(
                            node.module == p or node.module.startswith(p + ".")
                            for p in forbidden_prefixes
                        ),
                        f"Forbidden from-import {node.module} in {py_file}",
                    )

    def test_camera_motion_estimation_and_compensation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            rng = np.random.default_rng(11)
            bg = rng.integers(20, 220, size=(180, 320, 3), dtype=np.uint8)
            for idx, shift_x in enumerate([0, 24]):
                shifted = np.roll(bg, shift_x, axis=1)
                Image.fromarray(shifted, mode="RGB").save(d / f"pan_{idx}.png")

            config = SensaConfig(work_dir=d / "work")
            sensa = Sensa(config)
            dx, dy, conf = sensa.vision.estimate_camera_shift(d / "pan_0.png", d / "pan_1.png")
            self.assertGreater(conf, 0.25)
            self.assertAlmostEqual(dx, 24.0, delta=6.0)
            self.assertAlmostEqual(dy, 0.0, delta=4.0)

            uncomp = sensa.vision.detect_motion_regions(d / "pan_0.png", d / "pan_1.png", compensate_camera=False)
            comp = sensa.vision.detect_motion_regions(d / "pan_0.png", d / "pan_1.png", compensate_camera=True)
            uncomp_area = sum(b.area for b in uncomp)
            comp_area = sum(b.area for b in comp)
            self.assertLessEqual(comp_area, uncomp_area)

    def test_crossing_and_full_occlusion_tracking_and_reid_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            frames: list[Path] = []
            # Object A: distinct bright red moving right; Object B: distinct bright blue moving left
            # Behind central dark pillar x=[145..175] around frames 7..12
            for f in range(20):
                img = Image.new("RGB", (320, 180), (210, 210, 210))
                draw = ImageDraw.Draw(img)
                ax = 20 + f * 14
                bx = 290 - f * 14
                # Only draw unoccluded positions (simulate full occlusion frames 8..11 for both)
                if not (8 <= f <= 11):
                    draw.rectangle([ax - 12, 72, ax + 12, 108], fill=(235, 30, 30))
                    draw.rectangle([bx - 12, 72, bx + 12, 108], fill=(25, 65, 240))
                fp = d / f"occ_{f:02d}.png"
                img.save(fp)
                frames.append(fp)

            detections_per_frame = []
            for f in range(20):
                if 8 <= f <= 11:
                    detections_per_frame.append([])
                else:
                    ax = 20 + f * 14
                    bx = 290 - f * 14
                    detections_per_frame.append(
                        [
                            BoundingBox(ax - 12, 72, ax + 12, 108),
                            BoundingBox(bx - 12, 72, bx + 12, 108),
                        ]
                    )

            config = SensaConfig(work_dir=d / "work")
            sensa = Sensa(config)
            tracks = sensa.tracking.track_frames(
                frames,
                fps=10.0,
                max_missed=6,
                reid_min_similarity=0.80,
                detections_per_frame=detections_per_frame,
            )
            long_tracks = [t for t in tracks if len(t.points) >= 14]
            self.assertEqual(len(long_tracks), 2, f"Expected 2 persistent tracks, got {len(tracks)} total")
            self.assertTrue(any(p.reidentified for t in long_tracks for p in t.points))

            # Anti-false-ReID rule: if color flips completely after occlusion, Re-ID must NOT merge
            frames_flip = list(frames)
            for f in range(12, 20):
                img = Image.new("RGB", (320, 180), (210, 210, 210))
                draw = ImageDraw.Draw(img)
                ax = 20 + f * 14
                draw.rectangle([ax - 12, 72, ax + 12, 108], fill=(20, 230, 40))  # bright green!
                fp = d / f"flip_{f:02d}.png"
                img.save(fp)
                frames_flip[f] = fp
            dets_single = [
                [] if (8 <= f <= 11) else [BoundingBox(20 + f * 14 - 12, 72, 20 + f * 14 + 12, 108)]
                for f in range(20)
            ]
            flip_tracks = sensa.tracking.track_frames(
                frames_flip,
                fps=10.0,
                max_missed=6,
                reid_min_similarity=0.85,
                detections_per_frame=dets_single,
            )
            self.assertGreaterEqual(len(flip_tracks), 2, "Mismatched appearance must NOT falsely Re-ID")

    def test_onnx_yolox_detection_and_unload(self) -> None:
        onnx_path = MODELS_DIR / "yolox_s.onnx"
        if not onnx_path.is_file():
            self.skipTest("yolox_s.onnx not present")

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            config = SensaConfig(
                work_dir=d / "work",
                models_dir=MODELS_DIR,
                detection_model_path=onnx_path,
            )
            sensa = Sensa(config)
            img_path = d / "blank.png"
            Image.new("RGB", (320, 240), (15, 25, 45)).save(img_path)
            # Runs real ONNX inference + decode, safely handles empty detections and unloads cleanly
            objs = sensa.vision.detect_objects(img_path)
            self.assertIsInstance(objs, list)
            sensa.vision.unload()
            self.assertIsNone(sensa.vision._onnx_detector)

    def test_speech_enhancement_rnnoise_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            noisy = d / "noisy_16k.wav"
            _ffmpeg(
                [
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:duration=0.6",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    str(noisy),
                ]
            )
            config = SensaConfig(work_dir=d / "work")
            sensa = Sensa(config)
            rnn_out = sensa.audio.enhance_speech(noisy, d / "rnn_out.wav", backend="rnnoise")
            self.assertTrue(rnn_out.is_file())
            meta = sensa.audio.inspect_audio(rnn_out)
            self.assertEqual(meta.sample_rate, 16000)
            self.assertEqual(meta.channels, 1)

            aff_out = sensa.audio.enhance_speech(noisy, d / "aff_out.wav", backend="afftdn")
            self.assertTrue(aff_out.is_file())

    def test_structured_observation_contract(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            vid = d / "mini.mp4"
            _ffmpeg(
                [
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=160x120:rate=10:duration=1.2",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:duration=1.2",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    str(vid),
                ]
            )
            config = SensaConfig(work_dir=d / "work", models_dir=d / "nomodels")
            sensa = Sensa(config)
            report = sensa.observe(vid, transcribe=False, detect_scenes=True, tracking_mode="auto")
            self.assertIsInstance(report, ObservationReport)
            payload = json.loads(report.to_json())
            self.assertEqual(payload["schema_version"], "0.2.0")
            self.assertEqual(payload["media_kind"], "video")
            self.assertEqual(payload["resolution"], [160, 120])
            self.assertGreaterEqual(len(payload["scenes"]), 1)
            self.assertIn("audio", payload["backends_used"])
            self.assertIsInstance(payload["audio"], list)
            self.assertIn("vision", payload["backends_used"])


if __name__ == "__main__":
    unittest.main()
