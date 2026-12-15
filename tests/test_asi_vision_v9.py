from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
ASI_DIR = REPO_ROOT / "engine" / "asi"
if str(ASI_DIR) not in sys.path:
    sys.path.insert(0, str(ASI_DIR))

from asi_vision_sdk import (  # noqa: E402
    AdaptiveVisionController,
    AsiVisionSession,
    CoordTransformChain,
    EvidenceStatus,
    InspectionBudget,
    VisualEvidenceLedger,
)
from src.core.asi_backend import AsiRuntime  # noqa: E402

MODEL_PATH = REPO_ROOT.parent / "models" / "lila_qwen35_08b_trained.asi"
ASIV_PATH = REPO_ROOT.parent / "models" / "mmproj-Qwen3.5-0.8B-heretic-Q8_0.asiv"
LIB_PATH = ASI_DIR / "liblila_asi.so"


class TestAsiVisionV9SDK(unittest.TestCase):
    def test_01_coord_chain_and_visual_evidence_ledger(self) -> None:
        chain = CoordTransformChain(1920, 1080)
        chain.add_crop(160, 120, 800, 600, 1920, 1080)
        chain.add_resize(800, 600, 224, 224)

        orig_x, orig_y = 543.25, 411.75
        dx, dy = chain.forward_xy(orig_x, orig_y)
        rx, ry = chain.to_original_xy(dx, dy)
        self.assertLess(abs(rx - orig_x), 1e-4)
        self.assertLess(abs(ry - orig_y), 1e-4)

        ledger = VisualEvidenceLedger()
        ledger.add_record(
            source_image_sha256="ab" * 32,
            region_id="roi_0",
            original_box_xyxy=chain.to_original_box(0.0, 0.0, 224.0, 224.0),
            adapter_id=1,
            confidence=0.95,
            status=EvidenceStatus.OBSERVED,
            summary="verified ROI observation",
            n_tokens=49,
            grid_thw=(1, 7, 7),
        )
        ledger.add_record(
            source_image_sha256="ab" * 32,
            region_id="hypothesis_only",
            original_box_xyxy=(0.0, 0.0, 100.0, 100.0),
            adapter_id=1,
            confidence=0.2,
            status=EvidenceStatus.UNVERIFIED,
            summary="guess without visual backing",
            n_tokens=0,
            grid_thw=(0, 0, 0),
        )
        self.assertTrue(ledger.has_grounded_evidence("roi_0"))
        self.assertFalse(ledger.has_grounded_evidence("hypothesis_only"))
        self.assertEqual(len(ledger.observed_records()), 1)

    def test_02_adaptive_controller_budget_cache_and_comparison(self) -> None:
        if not LIB_PATH.exists() or not ASIV_PATH.exists():
            self.skipTest("missing liblila_asi.so or .asiv")

        vsess = AsiVisionSession(ASIV_PATH, lib_path=LIB_PATH)
        try:
            ctrl = AdaptiveVisionController(vsess)
            img = np.zeros((280, 320, 3), dtype=np.uint8)
            img[40:110, 60:140] = (240, 220, 30)
            img[170:240, 200:280] = (40, 230, 240)

            budget = InspectionBudget(
                max_iterations=3,
                region_budget=2,
                compute_budget_ms=20000.0,
                min_pixels=56 * 56,
                coarse_max_pixels=112 * 112,
                fine_max_pixels=224 * 224,
            )
            res1 = ctrl.inspect(img, budget=budget, n_threads=2)
            self.assertEqual(res1["iterations"], 3)
            self.assertEqual(len(res1["ledger"].records), 3)
            self.assertEqual(ctrl.cache_misses, 3)

            res2 = ctrl.inspect(img, budget=budget, n_threads=2)
            self.assertEqual(ctrl.cache_hits, 3)
            self.assertTrue(all(r.cached for r in res2["ledger"].records))

            cmp_res = ctrl.compare_inspection_modes(img, budget=budget, n_threads=2)
            self.assertIn("single_pass_low_res", cmp_res)
            self.assertIn("fixed_high_res", cmp_res)
            self.assertIn("adaptive_coarse_roi", cmp_res)
            self.assertGreaterEqual(cmp_res["adaptive_coarse_roi"]["regions"], 2)
            print(f"[V9 INSPECTION COMPARE] {cmp_res}")
        finally:
            vsess.close()

    def test_03_text_only_zero_vision_and_live_multimodal_runtime(self) -> None:
        if not LIB_PATH.exists() or not MODEL_PATH.exists() or not ASIV_PATH.exists():
            self.skipTest("missing model or .asiv artifacts")

        old_mode = os.environ.get("LILA_ASI_MODE")
        os.environ["LILA_ASI_MODE"] = "exact"
        rt = AsiRuntime(str(MODEL_PATH), n_ctx=512, n_threads=2, lib_path=str(LIB_PATH))
        try:
            self.assertIsNone(rt._vision_session)
            self.assertEqual(rt.evict_vision(), 0)

            rt.attach_vision(ASIV_PATH)
            self.assertIsNotNone(rt._vision_session)

            red = np.zeros((224, 224, 3), dtype=np.uint8)
            red[:, :, 0] = 230
            red[:, :, 1] = 20
            red[:, :, 2] = 20
            out_red = rt.create_multimodal_completion(
                "Name the dominant color in one word.", [red], max_tokens=8, temperature=0.0
            )
            self.assertIn("red", out_red["text"].lower())

            blue = np.zeros((224, 224, 3), dtype=np.uint8)
            blue[:, :, 0] = 20
            blue[:, :, 1] = 40
            blue[:, :, 2] = 230
            out_multi = rt.create_multimodal_completion(
                "Name the colors of the two images.",
                [red, blue],
                max_tokens=20,
                temperature=0.0,
                adaptive=False,
            )
            self.assertEqual(out_multi["rope_delta"], -84)
            self.assertIn("red", out_multi["text"].lower())
            self.assertIn("blue", out_multi["text"].lower())

            out_adap = rt.create_multimodal_completion(
                "Name the colors of the two images.",
                [red, blue],
                max_tokens=20,
                temperature=0.0,
                adaptive=True,
            )
            self.assertEqual(out_adap["rope_delta"], -12)
            self.assertGreaterEqual(len(out_adap["evidence_ledger"]), 2)
            self.assertEqual(rt.evict_vision(), 0)
            print(
                f"[V9 E2E MULTIMODAL] red={out_red['text']!r} multi={out_multi['text']!r} "
                f"delta={out_multi['rope_delta']} adap_delta={out_adap['rope_delta']}"
            )
        finally:
            rt.close()
            if old_mode is None:
                os.environ.pop("LILA_ASI_MODE", None)
            else:
                os.environ["LILA_ASI_MODE"] = old_mode


if __name__ == "__main__":
    unittest.main()
