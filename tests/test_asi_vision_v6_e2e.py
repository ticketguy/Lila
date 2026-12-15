from __future__ import annotations

import ctypes
import json
import re
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
LIB_PATH = REPO_ROOT / "engine" / "asi" / "liblila_asi.so"
ASI_PATH = Path("/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi")
ASIV_PATH = Path("/home/ticket/workspaces/lila/models/mmproj-Qwen3.5-0.8B-heretic-Q8_0.asiv")

ASI_SEC_TOKENIZER = 0x04
LILA_ASI_MROPE_INTERLEAVED = 1


class AsiV2ModelConfig(ctypes.Structure):
    _fields_ = [
        ("arch_id", ctypes.c_uint32),
        ("n_layers", ctypes.c_uint32),
        ("hidden_size", ctypes.c_uint32),
        ("intermediate_size", ctypes.c_uint32),
        ("n_heads", ctypes.c_uint32),
        ("n_kv_heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("max_seq_len", ctypes.c_uint32),
        ("rope_dim", ctypes.c_uint32),
        ("rope_theta", ctypes.c_float),
        ("rms_norm_eps", ctypes.c_float),
        ("embed_scale", ctypes.c_float),
        ("full_attention_interval", ctypes.c_uint32),
        ("ssm_conv_kernel", ctypes.c_uint32),
        ("ssm_state_size", ctypes.c_uint32),
        ("ssm_group_count", ctypes.c_uint32),
        ("ssm_inner_size", ctypes.c_uint32),
        ("ssm_time_step_rank", ctypes.c_uint32),
        ("default_quant_type", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 4),
    ]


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


assert ctypes.sizeof(AsiV2ModelConfig) == 96
assert ctypes.sizeof(AsiV2VisionHeader) == 192
assert ctypes.sizeof(AsiCoordTransform) == 88


def _bytes_to_unicode() -> tuple[dict[int, str], dict[str, int]]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    u2b = {v: k for k, v in b2u.items()}
    return b2u, u2b


class CartridgeBpeTokenizer:
    SPECIALS = (
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
    )

    def __init__(self, tok_json: dict) -> None:
        self.tokens: list[str] = tok_json["tokens"]
        self.tok_to_id: dict[str, int] = {t: i for i, t in enumerate(self.tokens)}
        self.ranks: dict[tuple[str, str], int] = {}
        for idx, pair in enumerate(tok_json.get("merges", [])):
            a, b = pair.split(" ", 1)
            self.ranks[(a, b)] = idx
        self.b2u, self.u2b = _bytes_to_unicode()
        self._bpe_cache: dict[str, list[str]] = {}
        self._special_re = re.compile("(" + "|".join(re.escape(s) for s in self.SPECIALS) + ")")
        self._chunk_re = re.compile(r"'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z]+| ?[0-9]| ?[^\sA-Za-z0-9]+|\s+")

    def _bpe(self, token: str) -> list[str]:
        if token in self._bpe_cache:
            return self._bpe_cache[token]
        word = list(token)
        while len(word) > 1:
            best_pair = None
            best_rank = 10**12
            for i in range(len(word) - 1):
                p = (word[i], word[i + 1])
                r = self.ranks.get(p)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = p
            if best_pair is None:
                break
            a, b = best_pair
            merged: list[str] = []
            i = 0
            while i < len(word):
                if i + 1 < len(word) and word[i] == a and word[i + 1] == b:
                    merged.append(a + b)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = merged
        self._bpe_cache[token] = word
        return word

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for part in self._special_re.split(text):
            if not part:
                continue
            if part in self.tok_to_id and part in self.SPECIALS:
                ids.append(self.tok_to_id[part])
                continue
            for chunk in self._chunk_re.findall(part):
                u_piece = "".join(self.b2u[b] for b in chunk.encode("utf-8"))
                for sub in self._bpe(u_piece):
                    ids.append(self.tok_to_id[sub])
        return ids

    def decode(self, ids: list[int]) -> str:
        buf = bytearray()
        for tid in ids:
            piece = self.tokens[tid]
            if piece in self.SPECIALS:
                buf.extend(piece.encode("utf-8"))
            else:
                for ch in piece:
                    if ch in self.u2b:
                        buf.append(self.u2b[ch])
                    else:
                        buf.extend(ch.encode("utf-8"))
        return buf.decode("utf-8", errors="replace")


def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(LIB_PATH))

    lib.lila_asi_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.lila_asi_open.restype = ctypes.c_void_p
    lib.lila_asi_close.argtypes = [ctypes.c_void_p]
    lib.lila_asi_close.restype = None

    lib.lila_asi_model_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(AsiV2ModelConfig)]
    lib.lila_asi_model_info.restype = ctypes.c_int
    lib.lila_asi_get_section.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.lila_asi_get_section.restype = ctypes.c_int

    lib.lila_asi_session_create.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t
    ]
    lib.lila_asi_session_create.restype = ctypes.c_void_p
    lib.lila_asi_session_free.argtypes = [ctypes.c_void_p]
    lib.lila_asi_session_free.restype = None
    lib.lila_asi_session_reset.argtypes = [ctypes.c_void_p]
    lib.lila_asi_session_reset.restype = None
    lib.lila_asi_session_get_rope_delta.argtypes = [ctypes.c_void_p]
    lib.lila_asi_session_get_rope_delta.restype = ctypes.c_int64

    lib.lila_asi_eval_token.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)
    ]
    lib.lila_asi_eval_token.restype = ctypes.c_int
    lib.lila_asi_eval_batch.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)
    ]
    lib.lila_asi_eval_batch.restype = ctypes.c_int
    lib.lila_asi_eval_embd.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.lila_asi_eval_embd.restype = ctypes.c_int
    lib.lila_asi_build_mrope_grid.argtypes = [
        ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t
    ]
    lib.lila_asi_build_mrope_grid.restype = ctypes.c_uint32
    lib.lila_asi_sample.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_float, ctypes.c_uint32, ctypes.c_float, ctypes.c_void_p
    ]
    lib.lila_asi_sample.restype = ctypes.c_int32

    lib.lila_asi_vision_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.lila_asi_vision_open.restype = ctypes.c_void_p
    lib.lila_asi_vision_close.argtypes = [ctypes.c_void_p]
    lib.lila_asi_vision_close.restype = None
    lib.lila_asi_vision_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(AsiV2VisionHeader)]
    lib.lila_asi_vision_info.restype = ctypes.c_int
    lib.lila_asi_vision_check_compat.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(AsiV2ModelConfig), ctypes.c_char_p, ctypes.c_size_t
    ]
    lib.lila_asi_vision_check_compat.restype = ctypes.c_int
    lib.lila_asi_vision_plan_grid.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(AsiVisionPlan)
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
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.lila_asi_vision_encode_rgb.restype = ctypes.c_int
    return lib


class TestAsiVisionV6EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not LIB_PATH.exists() or not ASI_PATH.exists() or not ASIV_PATH.exists():
            raise unittest.SkipTest("missing liblila_asi.so or model cartridges")
        cls.lib = _load_lib()
        err = ctypes.create_string_buffer(256)
        cls.model = cls.lib.lila_asi_open(str(ASI_PATH).encode("utf-8"), err, 256)
        if not cls.model:
            raise RuntimeError(f"lila_asi_open failed: {err.value.decode(errors='replace')}")
        cls.cfg = AsiV2ModelConfig()
        if cls.lib.lila_asi_model_info(cls.model, ctypes.byref(cls.cfg)) != 0:
            raise RuntimeError("lila_asi_model_info failed")

        cls.vmodel = cls.lib.lila_asi_vision_open(str(ASIV_PATH).encode("utf-8"), err, 256)
        if not cls.vmodel:
            raise RuntimeError(f"lila_asi_vision_open failed: {err.value.decode(errors='replace')}")
        cls.vhdr = AsiV2VisionHeader()
        if cls.lib.lila_asi_vision_info(cls.vmodel, ctypes.byref(cls.vhdr)) != 0:
            raise RuntimeError("lila_asi_vision_info failed")

        tok_ptr = ctypes.c_void_p()
        tok_sz = ctypes.c_size_t(0)
        if cls.lib.lila_asi_get_section(cls.model, ASI_SEC_TOKENIZER, ctypes.byref(tok_ptr), ctypes.byref(tok_sz)) != 0:
            raise RuntimeError("ASI_SEC_TOKENIZER missing")
        tok_bytes = ctypes.string_at(tok_ptr.value, tok_sz.value)
        cls.tok = CartridgeBpeTokenizer(json.loads(tok_bytes.decode("utf-8")))
        cls.session = cls.lib.lila_asi_session_create(cls.model, 512, 2, err, 256)
        if not cls.session:
            raise RuntimeError(f"lila_asi_session_create failed: {err.value.decode(errors='replace')}")

    @classmethod
    def tearDownClass(cls) -> None:
        if getattr(cls, "session", None):
            cls.lib.lila_asi_session_free(cls.session)
            cls.session = None
        if getattr(cls, "vmodel", None):
            cls.lib.lila_asi_vision_close(cls.vmodel)
            cls.vmodel = None
        if getattr(cls, "model", None):
            cls.lib.lila_asi_close(cls.model)
            cls.model = None

    def _encode_image(self, rgb: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int]]:
        h, w, _ = rgb.shape
        plan = AsiVisionPlan()
        min_px, max_px = 56 * 56, 448 * 448
        rc = self.lib.lila_asi_vision_plan_grid(self.vmodel, w, h, min_px, max_px, ctypes.byref(plan))
        self.assertEqual(rc, 0)
        embds = np.zeros(plan.n_tokens * self.vhdr.projection_dim, dtype=np.float32)
        iv = AsiImageView()
        iv.rgb_u8 = rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        iv.width = w
        iv.height = h
        iv.stride_bytes = w * 3
        thw = (ctypes.c_uint32 * 3)()
        ntok = ctypes.c_uint32(0)
        xf = AsiCoordTransform()
        rc = self.lib.lila_asi_vision_encode_rgb(
            self.vmodel,
            ctypes.byref(iv),
            min_px,
            max_px,
            2,
            None,
            embds.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            embds.size,
            thw,
            ctypes.byref(ntok),
            ctypes.byref(xf),
            None,
            None,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(ntok.value, plan.n_tokens)
        return embds, (thw[0], thw[1], thw[2])

    def _eval_text_ids(self, ids: list[int], kv_pos: int, logits: np.ndarray) -> int:
        arr = (ctypes.c_int32 * len(ids))(*ids)
        rc = self.lib.lila_asi_eval_batch(
            self.session,
            arr,
            len(ids),
            kv_pos,
            logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        self.assertEqual(rc, 0)
        return kv_pos + len(ids)

    def _eval_image_embds(self, embds: np.ndarray, thw: tuple[int, int, int], kv_pos: int, rope_pos: int) -> tuple[int, int]:
        n_tok = embds.size // self.cfg.hidden_size
        pos3d = np.zeros(n_tok * 3, dtype=np.uint32)
        thw_c = (ctypes.c_uint32 * 3)(*thw)
        next_rope = self.lib.lila_asi_build_mrope_grid(
            rope_pos,
            thw_c,
            pos3d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            pos3d.size,
        )
        self.assertGreater(next_rope, rope_pos)
        rc = self.lib.lila_asi_eval_embd(
            self.session,
            embds.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_tok,
            kv_pos,
            pos3d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            None,
            LILA_ASI_MROPE_INTERLEAVED,
            next_rope,
            None,
            None,
        )
        self.assertEqual(rc, 0)
        return kv_pos + n_tok, next_rope

    def _greedy_generate(self, logits: np.ndarray, kv_pos: int, max_tokens: int = 24) -> list[int]:
        gen: list[int] = []
        im_end = self.tok.tok_to_id["<|im_end|>"]
        eot = self.tok.tok_to_id["<|endoftext|>"]
        for _ in range(max_tokens):
            self.assertTrue(np.all(np.isfinite(logits)), "non-finite decoder logits")
            nxt = self.lib.lila_asi_sample(
                logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.cfg.vocab_size,
                0.0,
                0,
                1.0,
                None,
            )
            if nxt in (im_end, eot) or nxt < 0:
                break
            gen.append(nxt)
            rc = self.lib.lila_asi_eval_token(
                self.session, nxt, kv_pos, logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            )
            self.assertEqual(rc, 0)
            kv_pos += 1
        return gen

    def test_01_compat_and_tokenizer_sanity(self) -> None:
        err = ctypes.create_string_buffer(256)
        rc = self.lib.lila_asi_vision_check_compat(self.vmodel, ctypes.byref(self.cfg), err, 256)
        self.assertEqual(rc, 0, err.value.decode(errors="replace"))
        sample = "<|im_start|>user\n<|vision_start|>Hello!<|im_end|>\n"
        self.assertEqual(self.tok.decode(self.tok.encode(sample)), sample)

    def test_02_e2e_solid_red_vs_blue_color_grounding(self) -> None:
        logits = np.zeros(self.cfg.vocab_size, dtype=np.float32)
        answers: dict[str, str] = {}

        for name, rgb_color in (("red", (230, 20, 20)), ("blue", (20, 40, 230))):
            self.lib.lila_asi_session_reset(self.session)
            img = np.zeros((224, 224, 3), dtype=np.uint8)
            img[:, :, 0] = rgb_color[0]
            img[:, :, 1] = rgb_color[1]
            img[:, :, 2] = rgb_color[2]

            embds, thw = self._encode_image(img)
            prefix_ids = self.tok.encode("<|im_start|>user\n<|vision_start|>")
            suffix_ids = self.tok.encode(
                "<|vision_end|>What single color fills this image? Reply with just the color name.<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n"
            )

            kv_pos = 0
            kv_pos = self._eval_text_ids(prefix_ids, kv_pos, logits)
            rope_pos = kv_pos
            kv_pos, next_rope = self._eval_image_embds(embds, thw, kv_pos, rope_pos)
            self.assertEqual(self.lib.lila_asi_session_get_rope_delta(self.session), next_rope - kv_pos)
            kv_pos = self._eval_text_ids(suffix_ids, kv_pos, logits)

            out_ids = self._greedy_generate(logits, kv_pos, max_tokens=20)
            text = self.tok.decode(out_ids).strip()
            print(f"[E2E COLOR {name}] tokens={out_ids} text={text!r}")
            answers[name] = text.lower()
            self.assertTrue(len(text) > 0)

        self.assertIn("red", answers["red"], f"expected 'red' in {answers['red']!r}")
        self.assertIn("blue", answers["blue"], f"expected 'blue' in {answers['blue']!r}")

    def test_03_e2e_multi_image_rope_delta_sequence(self) -> None:
        self.lib.lila_asi_session_reset(self.session)
        logits = np.zeros(self.cfg.vocab_size, dtype=np.float32)

        red = np.zeros((224, 224, 3), dtype=np.uint8)
        red[:, :] = (230, 20, 20)
        blue = np.zeros((224, 224, 3), dtype=np.uint8)
        blue[:, :] = (20, 40, 230)

        embd1, thw1 = self._encode_image(red)
        embd2, thw2 = self._encode_image(blue)

        p0 = self.tok.encode("<|im_start|>user\n<|vision_start|>")
        mid = self.tok.encode("<|vision_end|><|vision_start|>")
        suf = self.tok.encode(
            "<|vision_end|>Name the two colors shown in the two images in order.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n"
        )

        kv_pos = self._eval_text_ids(p0, 0, logits)
        kv_pos, next_rope = self._eval_image_embds(embd1, thw1, kv_pos, kv_pos)
        kv_pos = self._eval_text_ids(mid, kv_pos, logits)
        rope2 = next_rope + len(mid)
        kv_pos, next_rope2 = self._eval_image_embds(embd2, thw2, kv_pos, rope2)
        expected_delta = next_rope2 - kv_pos
        self.assertEqual(self.lib.lila_asi_session_get_rope_delta(self.session), expected_delta)

        kv_pos = self._eval_text_ids(suf, kv_pos, logits)
        out_ids = self._greedy_generate(logits, kv_pos, max_tokens=24)
        text = self.tok.decode(out_ids).strip()
        print(f"[E2E MULTI-IMAGE] delta={expected_delta} text={text!r}")
        self.assertTrue(len(text) > 0)
        self.assertTrue("red" in text.lower() or "blue" in text.lower(), f"unexpected multi-image answer: {text!r}")


if __name__ == "__main__":
    unittest.main()
