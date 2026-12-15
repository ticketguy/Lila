from __future__ import annotations

import base64
import ctypes
import io
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
ENGINE_ASI_DIR = REPO_ROOT / "engine" / "asi"
if str(ENGINE_ASI_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_ASI_DIR))

from asi_vision_sdk import AsiV2ModelConfig, AsiVisionSession  # noqa: E402
from gguf_to_asi_v2 import convert_gguf_to_asi_v2  # noqa: E402
from gguf_to_asiv import is_vision_gguf  # noqa: E402
from src.core.asi_backend import AsiRuntime  # noqa: E402
from src.core.lilacore import LilaCore  # noqa: E402

ASI_PATH = Path("/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi")
ASIV_PATH = Path("/home/ticket/workspaces/lila/models/mmproj-Qwen3.5-0.8B-heretic-Q8_0.asiv")
MMPROJ_GGUF_PATH = Path("/home/ticket/workspaces/lila/models/mmproj-Qwen3.5-0.8B-heretic-Q8_0.gguf")
LIB_PATH = REPO_ROOT / "engine" / "asi" / "liblila_asi.so"


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_minimal_generic_vit_gguf(path: Path) -> None:
    """Write a minimal valid GGUF v3 CLIP/ViT file with non-Qwen3VL projector `mlp`."""
    dim = 32
    inter = 64
    patch = 14
    patch_vec = 3 * patch * patch
    kvs: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, _pack_gguf_str("clip")),
        ("clip.has_vision_encoder", 7, b"\x01"),
        ("clip.projector_type", 8, _pack_gguf_str("mlp")),
        ("clip.use_gelu", 7, b"\x01"),
        ("clip.vision.block_count", 4, struct.pack("<I", 1)),
        ("clip.vision.embedding_length", 4, struct.pack("<I", dim)),
        ("clip.vision.attention.head_count", 4, struct.pack("<I", 4)),
        ("clip.vision.feed_forward_length", 4, struct.pack("<I", inter)),
        ("clip.vision.patch_size", 4, struct.pack("<I", patch)),
        ("clip.vision.projection_dim", 4, struct.pack("<I", dim)),
        ("clip.vision.image_size", 4, struct.pack("<I", 28)),
    ]

    rng = np.random.default_rng(7)
    tensors: list[tuple[str, tuple[int, ...], np.ndarray]] = [
        ("v.patch_embd.weight", (patch_vec, dim), rng.normal(0.0, 0.02, (dim, patch_vec)).astype(np.float32)),
        ("v.patch_embd.bias", (dim,), np.zeros(dim, dtype=np.float32)),
        ("v.blk.0.ln1.weight", (dim,), np.ones(dim, dtype=np.float32)),
        ("v.blk.0.attn_qkv.weight", (dim, 3 * dim), rng.normal(0.0, 0.02, (3 * dim, dim)).astype(np.float32)),
        ("v.blk.0.attn_out.weight", (dim, dim), rng.normal(0.0, 0.02, (dim, dim)).astype(np.float32)),
        ("v.blk.0.ln2.weight", (dim,), np.ones(dim, dtype=np.float32)),
        ("v.blk.0.ffn_up.weight", (dim, inter), rng.normal(0.0, 0.02, (inter, dim)).astype(np.float32)),
        ("v.blk.0.ffn_down.weight", (inter, dim), rng.normal(0.0, 0.02, (dim, inter)).astype(np.float32)),
        ("mm.0.weight", (dim, dim), rng.normal(0.0, 0.02, (dim, dim)).astype(np.float32)),
        ("mm.0.bias", (dim,), np.zeros(dim, dtype=np.float32)),
    ]

    hdr = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kvs))
    kv_blob = bytearray()
    for key, vtype, raw in kvs:
        kv_blob += _pack_gguf_str(key)
        kv_blob += struct.pack("<I", vtype)
        kv_blob += raw

    infos = bytearray()
    payload = bytearray()
    cur_off = 0
    for name, dims, arr in tensors:
        raw_bytes = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        infos += _pack_gguf_str(name)
        infos += struct.pack("<I", len(dims))
        for d in dims:
            infos += struct.pack("<Q", d)
        infos += struct.pack("<IQ", 0, cur_off)  # ggml_type=0 (F32)
        pad = (-len(raw_bytes)) % 32
        payload += raw_bytes + (b"\x00" * pad)
        cur_off += len(raw_bytes) + pad

    prefix = hdr + kv_blob + infos
    align_pad = (-len(prefix)) % 32
    path.write_bytes(prefix + (b"\x00" * align_pad) + payload)


class TestAsiVisionLilaCoreWiring(unittest.TestCase):
    def test_01_generic_vit_graph_section_non_qwen_projector(self) -> None:
        if not LIB_PATH.is_file():
            self.skipTest("missing liblila_asi.so")
        with tempfile.TemporaryDirectory(prefix="asi-generic-vit-") as tmp:
            tdir = Path(tmp)
            gguf_path = tdir / "tiny_clip_mlp.gguf"
            _write_minimal_generic_vit_gguf(gguf_path)

            out_asiv = convert_gguf_to_asi_v2(gguf_path)
            self.assertEqual(out_asiv, tdir / "tiny_clip_mlp.asiv")
            self.assertTrue(out_asiv.is_file())

            vs = AsiVisionSession(out_asiv, lib_path=LIB_PATH)
            try:
                self.assertEqual(int(vs.header.adapter_id), 0)
                self.assertTrue(vs.has_graph())
                rgb = np.full((28, 28, 3), 128, dtype=np.uint8)
                enc = vs.encode_rgb(rgb, min_pixels=28 * 28, max_pixels=28 * 28, n_threads=1)
                self.assertEqual(enc.n_tokens, 4)
                self.assertEqual(enc.embds.shape, (4, 32))
                self.assertTrue(np.all(np.isfinite(enc.embds)))
            finally:
                vs.close()

    def test_02_unified_gguf_converter_auto_detects_real_mmproj(self) -> None:
        if not MMPROJ_GGUF_PATH.is_file() or not ASI_PATH.is_file() or not LIB_PATH.is_file():
            self.skipTest("missing real mmproj GGUF or cartridge")
        from gguf_reader import GgufFile

        self.assertTrue(is_vision_gguf(GgufFile(MMPROJ_GGUF_PATH)))
        with tempfile.TemporaryDirectory(prefix="asi-auto-conv-") as tmp:
            tdir = Path(tmp)
            link_gguf = tdir / "mmproj_auto.gguf"
            link_gguf.symlink_to(MMPROJ_GGUF_PATH)
            out_path = convert_gguf_to_asi_v2(link_gguf)
            self.assertEqual(out_path, tdir / "mmproj_auto.asiv")
            self.assertTrue(out_path.is_file())

            vs = AsiVisionSession(out_path, lib_path=LIB_PATH)
            try:
                self.assertTrue(vs.has_graph())
                rt = AsiRuntime(str(ASI_PATH), n_ctx=256, n_threads=1, lib_path=str(LIB_PATH))
                try:
                    vcfg = AsiV2ModelConfig()
                    ctypes.memmove(ctypes.byref(vcfg), ctypes.byref(rt._cfg), ctypes.sizeof(AsiV2ModelConfig))
                    vs.check_compat(vcfg)
                finally:
                    rt.close()
            finally:
                vs.close()

    def test_03_lilacore_auto_attaches_compatible_asiv_on_boot_and_reload(self) -> None:
        if not ASI_PATH.is_file() or not ASIV_PATH.is_file() or not LIB_PATH.is_file():
            self.skipTest("missing real .asi/.asiv artifacts")
        with tempfile.TemporaryDirectory(prefix="lila-core-asiv-") as tmp:
            tdir = Path(tmp)
            asi_link = tdir / ASI_PATH.name
            asiv_link = tdir / ASIV_PATH.name
            broken_asiv = tdir / "000_invalid.asiv"
            asi_link.symlink_to(ASI_PATH)
            asiv_link.symlink_to(ASIV_PATH)
            broken_asiv.write_bytes(b"NOT_AN_ASIV_FILE")

            core = object.__new__(LilaCore)
            core._vision_enabled = False
            core._vision_asiv_path = None
            core.n_ctx = 512
            core.n_threads = 1
            core.memory_dir = None

            rt = AsiRuntime(str(asi_link), n_ctx=512, n_threads=1, lib_path=str(LIB_PATH))
            try:
                attached = core._attach_compatible_vision_sidecar(rt, str(asi_link))
                self.assertEqual(attached, asiv_link)
                self.assertTrue(core._vision_enabled)
                self.assertEqual(core._vision_asiv_path, str(asiv_link))
                self.assertTrue(rt.vision_enabled)

                core._llm = rt
                info = core.reload_asi_cartridge(str(asi_link))
                try:
                    self.assertTrue(info["reloaded"])
                    self.assertTrue(info["vision_enabled"])
                    self.assertEqual(info["vision_asiv_path"], str(asiv_link))
                    self.assertTrue(core._vision_enabled)
                finally:
                    if getattr(core, "_llm", None) is not None and core._llm is not rt:
                        core._llm.close()
            finally:
                rt.close()

    def test_04_asi_runtime_chat_completion_multimodal_preserves_system_and_streams(self) -> None:
        if not ASI_PATH.is_file() or not ASIV_PATH.is_file() or not LIB_PATH.is_file():
            self.skipTest("missing real .asi/.asiv artifacts")
        old_mode = os.environ.get("LILA_ASI_MODE")
        os.environ["LILA_ASI_MODE"] = "exact"
        rt = AsiRuntime(str(ASI_PATH), n_ctx=512, n_threads=2, lib_path=str(LIB_PATH))
        try:
            rt.attach_vision(ASIV_PATH)
            buf = io.BytesIO()
            Image.new("RGB", (96, 96), (230, 20, 20)).save(buf, format="PNG")
            data_uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            messages = [
                {"role": "system", "content": "Answer concisely with the exact color name."},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_uri}},
                        {"type": "text", "text": "Name the dominant color in one word."},
                    ],
                },
            ]
            resp = rt.create_chat_completion(messages, max_tokens=10, temperature=0.0, stream=False)
            text = resp["choices"][0]["message"]["content"]
            self.assertIn("red", text.lower())

            streamed = "".join(
                ev["choices"][0]["delta"].get("content", "")
                for ev in rt.create_chat_completion(messages, max_tokens=10, temperature=0.0, stream=True)
            )
            self.assertIn("red", streamed.lower())
        finally:
            rt.close()
            if old_mode is None:
                os.environ.pop("LILA_ASI_MODE", None)
            else:
                os.environ["LILA_ASI_MODE"] = old_mode


if __name__ == "__main__":
    unittest.main()

