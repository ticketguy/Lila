from __future__ import annotations

import ctypes
import json
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
VISION_EXP_DIR = REPO_ROOT / "engine" / "experiments" / "vision_v25"
if str(VISION_EXP_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_EXP_DIR))

from golden_vit_ref import encode_image_golden_with_stages, make_synthetic_test_image  # noqa: E402
from tests.test_asi_vision_v6_e2e import (  # noqa: E402
    ASI_PATH,
    ASI_SEC_TOKENIZER,
    ASIV_PATH,
    AsiCoordTransform,
    AsiImageView,
    AsiV2ModelConfig,
    AsiV2VisionHeader,
    AsiVisionPlan,
    CartridgeBpeTokenizer,
    LILA_ASI_MROPE_INTERLEAVED,
    LIB_PATH,
    _load_lib as _load_v6_lib,
)

GGUF_PATH = Path("/home/ticket/workspaces/lila/models/mmproj-Qwen3.5-0.8B-heretic-Q8_0.gguf")
ASI_VISION_EXEC_FAST = 1
ASI_VISION_EXEC_GRAPH = 2

STAGE_HOOK = ctypes.CFUNCTYPE(
    None,
    ctypes.c_char_p,
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_size_t,
    ctypes.c_void_p,
)


def _load_v7_lib() -> ctypes.CDLL:
    lib = _load_v6_lib()
    lib.lila_asi_vision_has_graph.argtypes = [ctypes.c_void_p]
    lib.lila_asi_vision_has_graph.restype = ctypes.c_int
    lib.lila_asi_vision_set_exec_mode.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.lila_asi_vision_set_exec_mode.restype = ctypes.c_int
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
    return lib


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64, copy=False).ravel()
    bf = b.astype(np.float64, copy=False).ravel()
    denom = np.linalg.norm(bf)
    return float(np.linalg.norm(af - bf) / (denom if denom >= 1e-12 else 1.0))


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64, copy=False).ravel()
    bf = b.astype(np.float64, copy=False).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


class TestAsiVisionV7UniversalGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not LIB_PATH.exists() or not ASI_PATH.exists() or not ASIV_PATH.exists() or not GGUF_PATH.exists():
            raise unittest.SkipTest("missing liblila_asi.so or model cartridges")
        cls.lib = _load_v7_lib()
        err = ctypes.create_string_buffer(256)
        cls.vmodel = cls.lib.lila_asi_vision_open(str(ASIV_PATH).encode("utf-8"), err, 256)
        if not cls.vmodel:
            raise RuntimeError(f"lila_asi_vision_open failed: {err.value.decode(errors='replace')}")
        cls.vhdr = AsiV2VisionHeader()
        if cls.lib.lila_asi_vision_info(cls.vmodel, ctypes.byref(cls.vhdr)) != 0:
            raise RuntimeError("lila_asi_vision_info failed")

        cls.model = cls.lib.lila_asi_open(str(ASI_PATH).encode("utf-8"), err, 256)
        if not cls.model:
            raise RuntimeError(f"lila_asi_open failed: {err.value.decode(errors='replace')}")
        cls.cfg = AsiV2ModelConfig()
        cls.lib.lila_asi_model_info(cls.model, ctypes.byref(cls.cfg))
        tok_ptr = ctypes.c_void_p()
        tok_sz = ctypes.c_size_t(0)
        cls.lib.lila_asi_get_section(cls.model, ASI_SEC_TOKENIZER, ctypes.byref(tok_ptr), ctypes.byref(tok_sz))
        cls.tok = CartridgeBpeTokenizer(json.loads(ctypes.string_at(tok_ptr.value, tok_sz.value).decode("utf-8")))
        cls.session = cls.lib.lila_asi_session_create(cls.model, 512, 2, err, 256)
        if not cls.session:
            raise RuntimeError(f"session create failed: {err.value.decode(errors='replace')}")

    @classmethod
    def tearDownClass(cls) -> None:
        if getattr(cls, "session", None):
            cls.lib.lila_asi_session_free(cls.session)
            cls.session = None
        if getattr(cls, "model", None):
            cls.lib.lila_asi_close(cls.model)
            cls.model = None
        if getattr(cls, "vmodel", None):
            cls.lib.lila_asi_vision_close(cls.vmodel)
            cls.vmodel = None

    def _run_encode_with_stages(self, rgb: np.ndarray, exec_mode: int) -> tuple[np.ndarray, dict[str, np.ndarray], tuple[int, int, int]]:
        h, w, _ = rgb.shape
        plan = AsiVisionPlan()
        self.assertEqual(
            self.lib.lila_asi_vision_plan_grid(self.vmodel, w, h, 56 * 56, 448 * 448, ctypes.byref(plan)),
            0,
        )
        self.assertEqual(self.lib.lila_asi_vision_set_exec_mode(self.vmodel, exec_mode), 0)
        out = np.zeros(plan.n_tokens * self.vhdr.projection_dim, dtype=np.float32)
        stages: dict[str, np.ndarray] = {}

        def _hook(name_b: bytes, ptr, n_floats: int, _ud) -> None:
            stages[name_b.decode("utf-8")] = np.ctypeslib.as_array(ptr, shape=(n_floats,)).copy()

        cb = STAGE_HOOK(_hook)
        iv = AsiImageView()
        iv.rgb_u8 = rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        iv.width = w
        iv.height = h
        iv.stride_bytes = w * 3
        thw = (ctypes.c_uint32 * 3)()
        ntok = ctypes.c_uint32(0)
        rc = self.lib.lila_asi_vision_encode_rgb(
            self.vmodel, ctypes.byref(iv), 56 * 56, 448 * 448, 2, None,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), out.size,
            thw, ctypes.byref(ntok), None, cb, None,
        )
        self.assertEqual(rc, 0)
        return out, stages, (thw[0], thw[1], thw[2])

    def test_01_dual_path_stage_by_stage_equivalence_and_golden_parity(self) -> None:
        self.assertEqual(self.lib.lila_asi_vision_has_graph(self.vmodel), 1)
        for h, w in ((224, 224), (173, 211)):
            with self.subTest(shape=(h, w)):
                rgb = np.ascontiguousarray(make_synthetic_test_image(height=h, width=w), dtype=np.uint8)
                g_stages, g_thw = encode_image_golden_with_stages(
                    GGUF_PATH, rgb, max_pixels=448 * 448, min_pixels=56 * 56, gelu_mode="tanh"
                )
                out_fast, st_fast, thw_f = self._run_encode_with_stages(rgb, ASI_VISION_EXEC_FAST)
                out_graph, st_graph, thw_g = self._run_encode_with_stages(rgb, ASI_VISION_EXEC_GRAPH)

                self.assertEqual(thw_f, g_thw)
                self.assertEqual(thw_g, g_thw)

                check_stages = ["patch_embd", "pos_added"] + [f"blk_{i}" for i in range(self.vhdr.n_layers)] + ["post_ln", "final_embds"]
                max_fg_diff = 0.0
                for name in check_stages:
                    self.assertIn(name, st_fast)
                    self.assertIn(name, st_graph)
                    fg = float(np.max(np.abs(st_fast[name] - st_graph[name])))
                    max_fg_diff = max(max_fg_diff, fg)
                    self.assertLessEqual(fg, 1e-5, f"{(h, w)} {name} FAST vs GRAPH diff={fg}")

                    rel = _rel_l2(st_graph[name].reshape(g_stages[name].shape), g_stages[name])
                    tol = 1e-5 if name in ("patch_embd", "pos_added") else 1e-4
                    self.assertLessEqual(rel, tol, f"{(h, w)} {name} GRAPH vs golden rel_l2={rel}")

                cos_val = _cos(out_graph.reshape(g_stages["final_embds"].shape), g_stages["final_embds"])
                self.assertGreaterEqual(cos_val, 0.999999)
                print(
                    f"[V7 DUAL-PATH {h}x{w}] FAST_vs_GRAPH_max_diff={max_fg_diff:.2e} "
                    f"GRAPH_vs_golden_final={_rel_l2(out_graph.reshape(g_stages['final_embds'].shape), g_stages['final_embds']):.2e} "
                    f"cos={cos_val:.9f}"
                )

    def test_02_e2e_multimodal_forced_universal_graph_mode(self) -> None:
        logits = np.zeros(self.cfg.vocab_size, dtype=np.float32)
        im_end = self.tok.tok_to_id["<|im_end|>"]
        eot = self.tok.tok_to_id["<|endoftext|>"]

        for name, color in (("red", (230, 20, 20)), ("blue", (20, 40, 230))):
            self.lib.lila_asi_session_reset(self.session)
            img = np.zeros((224, 224, 3), dtype=np.uint8)
            img[:, :] = color
            embds, _, thw = self._run_encode_with_stages(img, ASI_VISION_EXEC_GRAPH)

            p0 = self.tok.encode("<|im_start|>user\n<|vision_start|>")
            suf = self.tok.encode(
                "<|vision_end|>What single color fills this image? Reply with just the color name.<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n"
            )
            arr0 = (ctypes.c_int32 * len(p0))(*p0)
            self.assertEqual(
                self.lib.lila_asi_eval_batch(self.session, arr0, len(p0), 0, logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))),
                0,
            )
            kv_pos = len(p0)
            n_tok = embds.size // self.cfg.hidden_size
            pos3d = np.zeros(n_tok * 3, dtype=np.uint32)
            thw_c = (ctypes.c_uint32 * 3)(*thw)
            next_rope = self.lib.lila_asi_build_mrope_grid(
                kv_pos, thw_c, pos3d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), pos3d.size
            )
            self.assertEqual(
                self.lib.lila_asi_eval_embd(
                    self.session, embds.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    n_tok, kv_pos, pos3d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    None, LILA_ASI_MROPE_INTERLEAVED, next_rope, None, None,
                ),
                0,
            )
            kv_pos += n_tok
            arrs = (ctypes.c_int32 * len(suf))(*suf)
            self.assertEqual(
                self.lib.lila_asi_eval_batch(self.session, arrs, len(suf), kv_pos, logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))),
                0,
            )
            kv_pos += len(suf)

            gen: list[int] = []
            for _ in range(16):
                nxt = self.lib.lila_asi_sample(logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), self.cfg.vocab_size, 0.0, 0, 1.0, None)
                if nxt in (im_end, eot) or nxt < 0:
                    break
                gen.append(nxt)
                self.assertEqual(
                    self.lib.lila_asi_eval_token(self.session, nxt, kv_pos, logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))),
                    0,
                )
                kv_pos += 1
            text = self.tok.decode(gen).strip()
            print(f"[V7 GRAPH-E2E {name}] text={text!r}")
            self.assertIn(name, text.lower())


if __name__ == "__main__":
    unittest.main()
