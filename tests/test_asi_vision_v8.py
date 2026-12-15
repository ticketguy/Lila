from __future__ import annotations

import ctypes
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
ASI_PY_DIR = REPO_ROOT / "engine" / "asi"
if str(ASI_PY_DIR) not in sys.path:
    sys.path.insert(0, str(ASI_PY_DIR))

from asi_pairing_registry import PairingRegistry, PairingState  # noqa: E402
from asi_pairing_seal import (  # noqa: E402
    BRIDGE_MLP_2LAYER,
    SEC_VISION,
    inspect_cartridge_sections,
    pack_pairing_section,
    seal_pairing_into_cartridge,
)
from asi_pairing_trainer import (  # noqa: E402
    PriorityTier,
    export_colab_bundle,
    forward_bridge,
    import_colab_artifact,
    train_bridge_resumable,
    validate_bridge,
)
from tests.test_asi_vision_v6_e2e import (  # noqa: E402
    ASIV_PATH,
    AsiCoordTransform,
    AsiImageView,
    AsiV2ModelConfig,
    AsiV2VisionHeader,
    AsiVisionPlan,
    LIB_PATH,
    _load_lib as _load_v6_lib,
)

ASI_ARCH_DENSE_LLAMA = 1
ASI_ARCH_DENSE_GEMMA = 3


class AsiPairingHeader(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_char * 8),
        ("format_version", ctypes.c_uint32),
        ("state", ctypes.c_uint32),
        ("bridge_kind", ctypes.c_uint32),
        ("act_type", ctypes.c_uint32),
        ("in_dim", ctypes.c_uint32),
        ("hidden_dim", ctypes.c_uint32),
        ("out_dim", ctypes.c_uint32),
        ("target_llm_arch_id", ctypes.c_uint32),
        ("target_mrope_sections", ctypes.c_uint32 * 4),
        ("val_passed", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("val_cosine", ctypes.c_float),
        ("val_loss", ctypes.c_float),
        ("train_steps", ctypes.c_uint32),
        ("n_tensors", ctypes.c_uint32),
        ("weights_offset", ctypes.c_uint64),
        ("source_vision_sha256", ctypes.c_uint8 * 32),
        ("target_llm_sha256", ctypes.c_uint8 * 32),
        ("reserved", ctypes.c_uint32 * 10),
    ]


assert ctypes.sizeof(AsiPairingHeader) == 192


def _load_v8_lib() -> ctypes.CDLL:
    lib = _load_v6_lib()
    lib.lila_asi_vision_has_pairing.argtypes = [ctypes.c_void_p]
    lib.lila_asi_vision_has_pairing.restype = ctypes.c_int
    lib.lila_asi_vision_pairing_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(AsiPairingHeader)]
    lib.lila_asi_vision_pairing_info.restype = ctypes.c_int
    lib.lila_asi_vision_encode_paired_rgb.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(AsiImageView),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(AsiCoordTransform),
    ]
    lib.lila_asi_vision_encode_paired_rgb.restype = ctypes.c_int
    return lib


class TestAsiVisionV8Pairing(unittest.TestCase):
    def test_01_registry_7_state_lifecycle_and_fail_closed_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            reg_path = Path(td) / "pairing_registry.json"
            reg = PairingRegistry(reg_path)
            vis_sha = "11" * 32
            llm_sha = "22" * 32

            rec = reg.discover(
                vision_sha256=vis_sha,
                llm_sha256=llm_sha,
                target_llm_arch_id=ASI_ARCH_DENSE_LLAMA,
                in_dim=1024,
                out_dim=512,
                evidence_source="qwen35_teacher",
            )
            self.assertFalse(reg.is_approved(vis_sha, llm_sha))

            # Cannot promote directly without VALIDATION
            with self.assertRaises(ValueError):
                reg.transition(rec.pair_key, PairingState.APPROVED)

            reg.transition(rec.pair_key, PairingState.COMPAT_CHECKED, native_compatible=False)
            with self.assertRaises(ValueError):
                reg.transition(rec.pair_key, PairingState.APPROVED)

            reg.transition(rec.pair_key, PairingState.LEARNING_REQUIRED)
            reg.transition(rec.pair_key, PairingState.TRAINING, staging_asip_path="cand.asip")
            reg.transition(rec.pair_key, PairingState.VALIDATION, val_passed=False, val_cosine=0.41)
            with self.assertRaises(ValueError):
                reg.transition(rec.pair_key, PairingState.APPROVED)

            reg.transition(rec.pair_key, PairingState.REJECTED, note="cosine below threshold")
            self.assertFalse(reg.is_approved(vis_sha, llm_sha))

            # Re-train & validate properly
            reg.transition(rec.pair_key, PairingState.LEARNING_REQUIRED)
            reg.transition(rec.pair_key, PairingState.TRAINING)
            reg.transition(rec.pair_key, PairingState.VALIDATION, val_passed=True, val_cosine=0.996, val_loss=0.002)
            reg.transition(rec.pair_key, PairingState.APPROVED)
            self.assertTrue(reg.is_approved(vis_sha, llm_sha))

            # Reload from disk and verify persistence + continuous improvement staging
            reg2 = PairingRegistry(reg_path)
            self.assertTrue(reg2.is_approved(vis_sha, llm_sha))
            reg2.transition(rec.pair_key, PairingState.CONTINUOUS_IMPROVEMENT)
            self.assertTrue(reg2.is_approved(vis_sha, llm_sha))

    def test_02_resumable_preemptable_training_and_colab_sync(self) -> None:
        rng = np.random.default_rng(7)
        in_dim, hid_dim, out_dim = 32, 64, 24
        w_gt = rng.normal(0.0, 0.2, size=(out_dim, in_dim)).astype(np.float32)
        x_all = rng.normal(0.0, 1.0, size=(420, in_dim)).astype(np.float32)
        y_all = x_all @ w_gt.T
        x_tr, y_tr = x_all[:340], y_all[:340]
        x_va, y_va = x_all[340:], y_all[340:]

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "bridge_ckpt.npz"

            # Pause at step 20 due to Priority-1 live inference
            res1 = train_bridge_resumable(
                x_tr,
                y_tr,
                checkpoint_path=ckpt,
                in_dim=in_dim,
                hidden_dim=hid_dim,
                out_dim=out_dim,
                bridge_kind=BRIDGE_MLP_2LAYER,
                act_type=1,
                total_steps=160,
                lr=2e-2,
                priority=PriorityTier.P3_IDLE_LEARNING,
                preempt_check=lambda s: s >= 20,
            )
            self.assertFalse(res1.completed)
            self.assertTrue(res1.paused_by_preemption)
            self.assertEqual(res1.steps_done, 20)

            # Resume when inference finishes
            res2 = train_bridge_resumable(
                x_tr,
                y_tr,
                checkpoint_path=ckpt,
                in_dim=in_dim,
                hidden_dim=hid_dim,
                out_dim=out_dim,
                bridge_kind=BRIDGE_MLP_2LAYER,
                act_type=1,
                total_steps=160,
                lr=2e-2,
                priority=PriorityTier.P2_BACKGROUND_LEARNING,
            )
            self.assertTrue(res2.completed)
            self.assertEqual(res2.steps_done, 160)
            self.assertLess(res2.last_loss, res1.last_loss)

            val = validate_bridge(res2.weights, x_va, y_va, bridge_kind=BRIDGE_MLP_2LAYER, act_type=1, min_cosine=0.95)
            self.assertTrue(val["passed"], val)
            self.assertGreaterEqual(val["cosine"], 0.95)

            # Verify Colab bundle export/import + valid colab notebook JSON
            bundle_zip = export_colab_bundle(
                Path(td) / "pairing_bundle.zip",
                manifest={"in_dim": in_dim, "hidden_dim": hid_dim, "out_dim": out_dim, "bridge_kind": 2},
                x_train=x_tr,
                y_train=y_tr,
                x_val=x_va,
                y_val=y_va,
            )
            self.assertTrue(bundle_zip.exists())

            fake_sec = pack_pairing_section(
                res2.weights,
                state=int(PairingState.APPROVED),
                bridge_kind=BRIDGE_MLP_2LAYER,
                act_type=1,
                in_dim=in_dim,
                hidden_dim=hid_dim,
                out_dim=out_dim,
                target_llm_arch_id=ASI_ARCH_DENSE_LLAMA,
                source_vision_sha256=b"\x33" * 32,
                val_passed=True,
                val_cosine=float(val["cosine"]),
                val_loss=float(val["mse"]),
                train_steps=70,
            )
            art_dir = Path(td) / "colab_artifact"
            art_dir.mkdir()
            (art_dir / "pairing_section.asip").write_bytes(fake_sec)
            (art_dir / "colab_report.json").write_text(json.dumps({"val_cosine": val["cosine"]}), encoding="utf-8")
            sec_back, rep_back = import_colab_artifact(art_dir)
            self.assertEqual(sec_back, fake_sec)
            self.assertGreaterEqual(rep_back["val_cosine"], 0.95)

            nb = json.loads((ASI_PY_DIR / "asi_pairing_colab.ipynb").read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"], 4)
            self.assertGreaterEqual(len(nb["cells"]), 3)

    def test_03_immutable_sealing_and_c11_paired_encode_parity(self) -> None:
        if not LIB_PATH.exists() or not ASIV_PATH.exists():
            self.skipTest("missing liblila_asi.so or .asiv")

        lib = _load_v8_lib()
        err = ctypes.create_string_buffer(256)
        vm_orig = lib.lila_asi_vision_open(str(ASIV_PATH).encode("utf-8"), err, 256)
        self.assertIsNotNone(vm_orig, err.value.decode(errors="replace"))
        vhdr = AsiV2VisionHeader()
        self.assertEqual(lib.lila_asi_vision_info(vm_orig, ctypes.byref(vhdr)), 0)
        self.assertEqual(lib.lila_asi_vision_has_pairing(vm_orig), 0)

        # Encode 224x224 baseline embeddings from base .asiv
        img = np.zeros((224, 224, 3), dtype=np.uint8)
        img[:, :, 0] = 210
        img[:, :, 1] = 80
        img[:, :, 2] = 35
        plan = AsiVisionPlan()
        self.assertEqual(lib.lila_asi_vision_plan_grid(vm_orig, 224, 224, 56 * 56, 448 * 448, ctypes.byref(plan)), 0)
        base_embds = np.zeros(plan.n_tokens * vhdr.projection_dim, dtype=np.float32)
        iv = AsiImageView()
        iv.rgb_u8 = img.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        iv.width = 224
        iv.height = 224
        iv.stride_bytes = 224 * 3
        self.assertEqual(
            lib.lila_asi_vision_encode_rgb(
                vm_orig, ctypes.byref(iv), 56 * 56, 448 * 448, 2, None,
                base_embds.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                base_embds.size, None, None, None, None, None,
            ),
            0,
        )
        lib.lila_asi_vision_close(vm_orig)

        base_2d = base_embds.reshape(plan.n_tokens, vhdr.projection_dim)
        # Train a 1024 -> 256 -> 512 bridge for target DENSE_LLAMA 512 using base_2d teacher patterns
        rng = np.random.default_rng(123)
        target_proj = rng.normal(0.0, 0.05, size=(512, 1024)).astype(np.float32)
        y_teacher = base_2d @ target_proj.T

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "real_bridge_ckpt.npz"
            tr = train_bridge_resumable(
                base_2d,
                y_teacher,
                checkpoint_path=ckpt,
                in_dim=1024,
                hidden_dim=256,
                out_dim=512,
                bridge_kind=BRIDGE_MLP_2LAYER,
                act_type=1,
                total_steps=240,
                lr=3e-3,
            )
            val = validate_bridge(tr.weights, base_2d, y_teacher, bridge_kind=BRIDGE_MLP_2LAYER, act_type=1, min_cosine=0.98)
            self.assertTrue(val["passed"], val)

            vision_sha = bytes(vhdr.source_fingerprint)
            llm_sha = hashlib.sha256(b"synthetic-llama-512-checkpoint").digest()

            # Refuses to seal REJECTED / unvalidated pairing
            bad_sec = pack_pairing_section(
                tr.weights,
                state=int(PairingState.REJECTED),
                bridge_kind=BRIDGE_MLP_2LAYER,
                act_type=1,
                in_dim=1024,
                hidden_dim=256,
                out_dim=512,
                target_llm_arch_id=ASI_ARCH_DENSE_LLAMA,
                source_vision_sha256=vision_sha,
                target_llm_sha256=llm_sha,
                val_passed=False,
            )
            sealed_path = Path(td) / "mmproj_sealed_llama512.asiv"
            with self.assertRaises(ValueError):
                seal_pairing_into_cartridge(ASIV_PATH, bad_sec, sealed_path)

            good_sec = pack_pairing_section(
                tr.weights,
                state=int(PairingState.APPROVED),
                bridge_kind=BRIDGE_MLP_2LAYER,
                act_type=1,
                in_dim=1024,
                hidden_dim=256,
                out_dim=512,
                target_llm_arch_id=ASI_ARCH_DENSE_LLAMA,
                source_vision_sha256=vision_sha,
                target_llm_sha256=llm_sha,
                val_passed=True,
                val_cosine=float(val["cosine"]),
                val_loss=float(val["mse"]),
                train_steps=tr.steps_done,
            )
            seal_res = seal_pairing_into_cartridge(ASIV_PATH, good_sec, sealed_path)
            self.assertGreaterEqual(seal_res["verified_immutable_sections"], 1)

            # Bit-for-bit verification of SEC_VISION between original and sealed cartridges
            orig_vis = [s for s in inspect_cartridge_sections(ASIV_PATH)["sections"] if s[0] == SEC_VISION][0]
            seal_vis = [s for s in inspect_cartridge_sections(sealed_path)["sections"] if s[0] == SEC_VISION][0]
            self.assertEqual(orig_vis[4], seal_vis[4])
            self.assertEqual(orig_vis[5], seal_vis[5])

            # Load sealed cartridge via C11 ABI & run paired encode
            vm_s = lib.lila_asi_vision_open(str(sealed_path).encode("utf-8"), err, 256)
            self.assertIsNotNone(vm_s, err.value.decode(errors="replace"))
            try:
                self.assertEqual(lib.lila_asi_vision_has_pairing(vm_s), 1)
                cfg_llama = AsiV2ModelConfig(arch_id=ASI_ARCH_DENSE_LLAMA, hidden_size=512)
                cfg_gemma = AsiV2ModelConfig(arch_id=ASI_ARCH_DENSE_GEMMA, hidden_size=512)
                self.assertEqual(lib.lila_asi_vision_check_compat(vm_s, ctypes.byref(cfg_llama), err, 256), 0)
                self.assertLess(lib.lila_asi_vision_check_compat(vm_s, ctypes.byref(cfg_gemma), err, 256), 0)

                c_out = np.zeros((plan.n_tokens, 512), dtype=np.float32)
                rc = lib.lila_asi_vision_encode_paired_rgb(
                    vm_s, ctypes.byref(iv), 56 * 56, 448 * 448, 2, None,
                    c_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), c_out.size,
                    None, None, None,
                )
                self.assertEqual(rc, 0)
                py_ref = forward_bridge(tr.weights, base_2d, bridge_kind=BRIDGE_MLP_2LAYER, act_type=1)
                max_diff = float(np.max(np.abs(c_out - py_ref)))
                cos_c_py = float(
                    np.dot(c_out.ravel().astype(np.float64), py_ref.ravel().astype(np.float64))
                    / (np.linalg.norm(c_out) * np.linalg.norm(py_ref) + 1e-12)
                )
                print(f"[V8 PAIRED ENCODE PARITY] C11_vs_Py_max_diff={max_diff:.2e} cos={cos_c_py:.9f}")
                self.assertLessEqual(max_diff, 1e-5)
                self.assertGreaterEqual(cos_c_py, 0.999999)
            finally:
                lib.lila_asi_vision_close(vm_s)


if __name__ == "__main__":
    unittest.main()
