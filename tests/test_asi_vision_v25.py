from __future__ import annotations

import ctypes
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
VISION_EXP_DIR = REPO_ROOT / "engine" / "experiments" / "vision_v25"
if str(VISION_EXP_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_EXP_DIR))

from golden_vit_ref import encode_image_golden_with_stages, make_synthetic_test_image  # noqa: E402

LIB_PATH = REPO_ROOT / "engine" / "asi" / "liblila_asi.so"
ASIV_PATH = Path("/home/ticket/workspaces/lila/models/mmproj-Qwen3.5-0.8B-heretic-Q8_0.asiv")
GGUF_PATH = Path("/home/ticket/workspaces/lila/models/mmproj-Qwen3.5-0.8B-heretic-Q8_0.gguf")
TEXT_ASI_PATH = Path("/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi")


class AsiV2VisionHeader(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_char * 8),
        ("format_version", ctypes.c_uint32),
        ("adapter_id", ctypes.c_uint32),
        ("mode", ctypes.c_uint32),
        ("output_kinds", ctypes.c_uint32),
        ("expected_llm_arch_id", ctypes.c_uint32),
        ("expected_llm_hidden_size", ctypes.c_uint32),
        ("patch_size", ctypes.c_uint32),
        ("temporal_patch_size", ctypes.c_uint32),
        ("spatial_merge_size", ctypes.c_uint32),
        ("image_size", ctypes.c_uint32),
        ("hidden_size", ctypes.c_uint32),
        ("intermediate_size", ctypes.c_uint32),
        ("n_heads", ctypes.c_uint32),
        ("n_layers", ctypes.c_uint32),
        ("projection_dim", ctypes.c_uint32),
        ("ln_eps", ctypes.c_float),
        ("rope_theta", ctypes.c_float),
        ("image_mean", ctypes.c_float * 3),
        ("image_std", ctypes.c_float * 3),
        ("mrope_sections", ctypes.c_uint32 * 4),
        ("vision_start_id", ctypes.c_uint32),
        ("vision_end_id", ctypes.c_uint32),
        ("image_pad_id", ctypes.c_uint32),
        ("video_pad_id", ctypes.c_uint32),
        ("default_max_pixels", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("n_tensor_shapes", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 4),
        ("source_fingerprint", ctypes.c_uint8 * 32),
    ]


class AsiCoordTransform(ctypes.Structure):
    _fields_ = [
        ("src_width", ctypes.c_uint32),
        ("src_height", ctypes.c_uint32),
        ("crop_x", ctypes.c_uint32),
        ("crop_y", ctypes.c_uint32),
        ("crop_w", ctypes.c_uint32),
        ("crop_h", ctypes.c_uint32),
        ("dst_width", ctypes.c_uint32),
        ("dst_height", ctypes.c_uint32),
        ("scale_x", ctypes.c_float),
        ("scale_y", ctypes.c_float),
        ("rotation_deg", ctypes.c_float),
        ("frame_index", ctypes.c_uint32),
        ("timestamp_ms", ctypes.c_uint64),
        ("source_sha256", ctypes.c_uint8 * 32),
    ]


class AsiImageView(ctypes.Structure):
    _fields_ = [
        ("rgb_u8", ctypes.POINTER(ctypes.c_uint8)),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("stride_bytes", ctypes.c_uint32),
        ("provenance", AsiCoordTransform),
    ]


class AsiVisionPlan(ctypes.Structure):
    _fields_ = [
        ("resized_w", ctypes.c_uint32),
        ("resized_h", ctypes.c_uint32),
        ("grid_thw", ctypes.c_uint32 * 3),
        ("n_patches", ctypes.c_uint32),
        ("n_tokens", ctypes.c_uint32),
        ("est_scratch_bytes", ctypes.c_size_t),
    ]


assert ctypes.sizeof(AsiV2VisionHeader) == 192
assert ctypes.sizeof(AsiCoordTransform) == 88

STAGE_HOOK = ctypes.CFUNCTYPE(
    None,
    ctypes.c_char_p,
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_size_t,
    ctypes.c_void_p,
)


def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(LIB_PATH))

    lib.lila_asi_vision_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.lila_asi_vision_open.restype = ctypes.c_void_p

    lib.lila_asi_vision_close.argtypes = [ctypes.c_void_p]
    lib.lila_asi_vision_close.restype = None

    lib.lila_asi_vision_evict.argtypes = [ctypes.c_void_p]
    lib.lila_asi_vision_evict.restype = ctypes.c_int

    lib.lila_asi_vision_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(AsiV2VisionHeader)]
    lib.lila_asi_vision_info.restype = ctypes.c_int

    lib.lila_asi_vision_plan_grid.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(AsiVisionPlan),
    ]
    lib.lila_asi_vision_plan_grid.restype = ctypes.c_int

    lib.lila_asi_vision_encode_rgb.argtypes = [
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
        STAGE_HOOK,
        ctypes.c_void_p,
    ]
    lib.lila_asi_vision_encode_rgb.restype = ctypes.c_int

    lib.lila_asi_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.lila_asi_open.restype = ctypes.c_void_p

    lib.lila_asi_close.argtypes = [ctypes.c_void_p]
    lib.lila_asi_close.restype = None
    return lib


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64, copy=False).ravel()
    bf = b.astype(np.float64, copy=False).ravel()
    denom = np.linalg.norm(bf)
    if denom < 1e-12:
        return float(np.linalg.norm(af - bf))
    return float(np.linalg.norm(af - bf) / denom)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64, copy=False).ravel()
    bf = b.astype(np.float64, copy=False).ravel()
    na = np.linalg.norm(af)
    nb = np.linalg.norm(bf)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


class TestAsiVisionV25DifferentialParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not LIB_PATH.exists():
            raise unittest.SkipTest(f"missing {LIB_PATH}")
        if not ASIV_PATH.exists() or not GGUF_PATH.exists():
            raise unittest.SkipTest("missing vision model files")
        cls.lib = _load_lib()
        err = ctypes.create_string_buffer(256)
        cls.vmodel = cls.lib.lila_asi_vision_open(str(ASIV_PATH).encode("utf-8"), err, 256)
        if not cls.vmodel:
            raise RuntimeError(f"lila_asi_vision_open failed: {err.value.decode(errors='replace')}")
        cls.vhdr = AsiV2VisionHeader()
        rc = cls.lib.lila_asi_vision_info(cls.vmodel, ctypes.byref(cls.vhdr))
        if rc != 0:
            raise RuntimeError(f"lila_asi_vision_info failed rc={rc}")

    @classmethod
    def tearDownClass(cls) -> None:
        if getattr(cls, "vmodel", None):
            cls.lib.lila_asi_vision_close(cls.vmodel)
            cls.vmodel = None

    def test_stage_by_stage_differential_parity(self) -> None:
        shapes = [(224, 224), (192, 256), (256, 192), (173, 211)]
        min_pixels = 56 * 56
        max_pixels = 448 * 448

        for h, w in shapes:
            with self.subTest(shape=(h, w)):
                rgb = np.ascontiguousarray(make_synthetic_test_image(height=h, width=w), dtype=np.uint8)
                g_stages, g_thw = encode_image_golden_with_stages(
                    GGUF_PATH,
                    rgb,
                    max_pixels=max_pixels,
                    min_pixels=min_pixels,
                    gelu_mode="tanh",
                )

                plan = AsiVisionPlan()
                rc = self.lib.lila_asi_vision_plan_grid(
                    self.vmodel, w, h, min_pixels, max_pixels, ctypes.byref(plan)
                )
                self.assertEqual(rc, 0)

                out_embds = np.zeros(plan.n_tokens * self.vhdr.projection_dim, dtype=np.float32)
                c_stages: dict[str, np.ndarray] = {}

                def _hook(name_bytes: bytes, ptr, n_floats: int, _ud) -> None:
                    name = name_bytes.decode("utf-8")
                    arr = np.ctypeslib.as_array(ptr, shape=(n_floats,)).copy()
                    c_stages[name] = arr

                cb = STAGE_HOOK(_hook)
                iv = AsiImageView()
                iv.rgb_u8 = rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
                iv.width = w
                iv.height = h
                iv.stride_bytes = w * 3

                out_thw = (ctypes.c_uint32 * 3)()
                out_ntok = ctypes.c_uint32(0)
                xf = AsiCoordTransform()

                rc = self.lib.lila_asi_vision_encode_rgb(
                    self.vmodel,
                    ctypes.byref(iv),
                    min_pixels,
                    max_pixels,
                    2,
                    None,
                    out_embds.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    out_embds.size,
                    out_thw,
                    ctypes.byref(out_ntok),
                    ctypes.byref(xf),
                    cb,
                    None,
                )
                self.assertEqual(rc, 0)
                self.assertEqual((out_thw[0], out_thw[1], out_thw[2]), g_thw)
                self.assertEqual(out_ntok.value, plan.n_tokens)

                # Early stages <= 1e-5 Rel-L2
                for st in ("patch_embd", "pos_added"):
                    self.assertIn(st, c_stages)
                    err = _rel_l2(c_stages[st].reshape(g_stages[st].shape), g_stages[st])
                    self.assertLessEqual(err, 1e-5, f"{(h, w)} {st} rel_l2={err}")

                # Transformer blocks, post_ln, final_embds <= 1e-4 Rel-L2
                max_blk_err = 0.0
                for l_idx in range(self.vhdr.n_layers):
                    st = f"blk_{l_idx}"
                    self.assertIn(st, c_stages)
                    err = _rel_l2(c_stages[st].reshape(g_stages[st].shape), g_stages[st])
                    max_blk_err = max(max_blk_err, err)
                    self.assertLessEqual(err, 1e-4, f"{(h, w)} {st} rel_l2={err}")

                post_err = _rel_l2(c_stages["post_ln"].reshape(g_stages["post_ln"].shape), g_stages["post_ln"])
                self.assertLessEqual(post_err, 1e-4, f"{(h, w)} post_ln rel_l2={post_err}")

                c_final = out_embds.reshape(g_stages["final_embds"].shape)
                final_err = _rel_l2(c_final, g_stages["final_embds"])
                cos = _cosine_sim(c_final, g_stages["final_embds"])
                self.assertLessEqual(final_err, 1e-4, f"{(h, w)} final_embds rel_l2={final_err}")
                self.assertGreaterEqual(cos, 0.999999, f"{(h, w)} cosine={cos}")

                print(
                    f"[PARITY {h}x{w} -> thw={g_thw}] "
                    f"patch={_rel_l2(c_stages['patch_embd'].reshape(g_stages['patch_embd'].shape), g_stages['patch_embd']):.2e} "
                    f"pos={_rel_l2(c_stages['pos_added'].reshape(g_stages['pos_added'].shape), g_stages['pos_added']):.2e} "
                    f"max_blk={max_blk_err:.2e} post_ln={post_err:.2e} final={final_err:.2e} cos={cos:.9f}"
                )


class TestAsiTextOnlyZeroVisionIsolation(unittest.TestCase):
    def test_text_only_asi_zero_vision_mapping(self) -> None:
        if not LIB_PATH.exists() or not TEXT_ASI_PATH.exists():
            self.skipTest("missing liblila_asi.so or lila_qwen35_08b_trained.asi")
        lib = _load_lib()
        maps_before = Path("/proc/self/maps").read_text(encoding="utf-8", errors="ignore")
        self.assertNotIn(".asiv", maps_before)

        err = ctypes.create_string_buffer(256)
        model = lib.lila_asi_open(str(TEXT_ASI_PATH).encode("utf-8"), err, 256)
        self.assertIsNotNone(model, f"lila_asi_open failed: {err.value.decode(errors='replace')}")
        try:
            maps_during = Path("/proc/self/maps").read_text(encoding="utf-8", errors="ignore")
            self.assertNotIn(".asiv", maps_during)
        finally:
            lib.lila_asi_close(model)


if __name__ == "__main__":
    unittest.main()
