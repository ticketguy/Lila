"""End-to-end multi-quantization verification across Hybrid Qwen3.5 and Dense Llama ASI v2 models."""

from __future__ import annotations

import ctypes
import json
import math
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ENGINE_ASI_DIR = Path(__file__).resolve().parents[1] / "engine" / "asi"
sys.path.insert(0, str(ENGINE_ASI_DIR))

from asi_v2 import (  # noqa: E402
    ARCH_IDS,
    SEC_METADATA,
    SEC_MODEL_CONFIG,
    SEC_TOKENIZER,
    SEC_WEIGHTS,
    TENSOR_LAYOUT_ROW_MAJOR,
    pack_model_config,
    pack_weights_section,
    write_asi_v2,
)


def _fp32_to_fp16_u16(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(val)))[0]


def _fp32_to_bf16_u16(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0] >> 16


def _encode_matrix(rows: int, cols: int, qtype: int, seed_offset: int = 0) -> bytes:
    """Encode a deterministic non-zero matrix of shape [cols, rows] in the requested ggml quant type."""
    if qtype == 0:  # F32
        vals = [(((r * 7 + c + seed_offset) % 19) - 9) * 0.02 for r in range(rows) for c in range(cols)]
        return struct.pack(f"<{len(vals)}f", *vals)
    if qtype == 1:  # F16
        vals = [
            _fp32_to_fp16_u16((((r * 7 + c + seed_offset) % 19) - 9) * 0.02)
            for r in range(rows)
            for c in range(cols)
        ]
        return struct.pack(f"<{len(vals)}H", *vals)
    if qtype == 30:  # BF16
        vals = [
            _fp32_to_bf16_u16((((r * 7 + c + seed_offset) % 19) - 9) * 0.02)
            for r in range(rows)
            for c in range(cols)
        ]
        return struct.pack(f"<{len(vals)}H", *vals)
    if qtype == 2:  # Q4_0 (18 bytes / 32 elems)
        d = _fp32_to_fp16_u16(0.05)
        n_blocks = (cols + 31) // 32
        out = bytearray()
        for r in range(rows):
            for b in range(n_blocks):
                out += struct.pack("<H", d)
                qs = bytes([(((r + b + j + seed_offset) & 0x0F) | (((r * 3 + j + 5) & 0x0F) << 4)) for j in range(16)])
                out += qs
        return bytes(out)
    if qtype == 8:  # Q8_0 (34 bytes / 32 elems)
        d = _fp32_to_fp16_u16(0.01)
        n_blocks = (cols + 31) // 32
        out = bytearray()
        for r in range(rows):
            for b in range(n_blocks):
                out += struct.pack("<H", d)
                qs = struct.pack("<32b", *[((r * 5 + b * 3 + j + seed_offset) % 31) - 15 for j in range(32)])
                out += qs
        return bytes(out)
    if qtype == 12:  # Q4_K (144 bytes / 256 elems)
        d = _fp32_to_fp16_u16(0.02)
        m = _fp32_to_fp16_u16(0.01)
        n_blocks = (cols + 255) // 256
        out = bytearray()
        for r in range(rows):
            for b in range(n_blocks):
                out += struct.pack("<HH", d, m)
                out += bytes([((r + s + 1) & 0x3F) for s in range(12)])
                out += bytes([(((r + b + q + seed_offset) & 0x0F) | (((q + 3) & 0x0F) << 4)) for q in range(128)])
        return bytes(out)
    if qtype == 13:  # Q5_K (176 bytes / 256 elems)
        d = _fp32_to_fp16_u16(0.02)
        m = _fp32_to_fp16_u16(0.005)
        n_blocks = (cols + 255) // 256
        out = bytearray()
        for r in range(rows):
            for b in range(n_blocks):
                out += struct.pack("<HH", d, m)
                out += bytes([((r + s + 2) & 0x3F) for s in range(12)])
                out += bytes([((r + q + b) & 0xFF) for q in range(32)])
                out += bytes([((r * 3 + q + seed_offset) & 0xFF) for q in range(128)])
        return bytes(out)
    if qtype == 14:  # Q6_K (210 bytes / 256 elems)
        d = _fp32_to_fp16_u16(0.015)
        n_blocks = (cols + 255) // 256
        out = bytearray()
        for r in range(rows):
            for b in range(n_blocks):
                out += bytes([((r + q + seed_offset) & 0xFF) for q in range(128)])
                out += bytes([((b + q) & 0xFF) for q in range(64)])
                out += struct.pack("<16b", *[((s + r) % 9) - 4 for s in range(16)])
                out += struct.pack("<H", d)
        return bytes(out)
    raise ValueError(f"Unsupported qtype {qtype}")


def _ones_f32(n: int, val: float = 1.0) -> bytes:
    return struct.pack(f"<{n}f", *([val] * n))


def _build_hybrid_qwen35_cartridge(out_path: Path, qtype: int) -> None:
    """Build a 4-layer (3 DeltaNet + 1 FullAttn) Qwen3.5 mini cartridge in the target quant type."""
    H = 256
    I = 256
    V = 32
    n_layers = 4
    n_heads = 4
    n_kv_heads = 1
    head_dim = 64
    ssm_inner = 256
    ssm_state = 64
    ssm_groups = 4
    ssm_rank = 4
    ssm_conv = 4
    qkv_dim = ssm_inner * 3
    qg_dim = n_heads * 2 * head_dim

    cfg = pack_model_config(
        arch_id=ARCH_IDS["hybrid_qwen35"],
        n_layers=n_layers,
        hidden_size=H,
        intermediate_size=I,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        vocab_size=V,
        max_seq_len=64,
        rope_dim=16,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        embed_scale=1.0,
        full_attention_interval=4,
        ssm_conv_kernel=ssm_conv,
        ssm_state_size=ssm_state,
        ssm_group_count=ssm_groups,
        ssm_inner_size=ssm_inner,
        ssm_time_step_rank=ssm_rank,
        default_quant_type=qtype,
    )

    tensors = [
        ("token_embd.weight", qtype, TENSOR_LAYOUT_ROW_MAJOR, (H, V), _encode_matrix(V, H, qtype, 1)),
        ("output_norm.weight", 0, TENSOR_LAYOUT_ROW_MAJOR, (H, 1), _ones_f32(H, 1.0)),
    ]
    for l in range(n_layers):
        tensors.extend([
            (f"blk.{l}.attn_norm.weight", 0, TENSOR_LAYOUT_ROW_MAJOR, (H, 1), _ones_f32(H, 1.0)),
            (f"blk.{l}.post_attention_norm.weight", 0, TENSOR_LAYOUT_ROW_MAJOR, (H, 1), _ones_f32(H, 1.0)),
            (f"blk.{l}.ffn_gate.weight", qtype, TENSOR_LAYOUT_ROW_MAJOR, (H, I), _encode_matrix(I, H, qtype, l + 2)),
            (f"blk.{l}.ffn_up.weight", qtype, TENSOR_LAYOUT_ROW_MAJOR, (H, I), _encode_matrix(I, H, qtype, l + 3)),
            (f"blk.{l}.ffn_down.weight", qtype, TENSOR_LAYOUT_ROW_MAJOR, (I, H), _encode_matrix(H, I, qtype, l + 4)),
        ])
        if (l + 1) % 4 != 0:
            tensors.extend([
                (f"blk.{l}.attn_qkv.weight", qtype, TENSOR_LAYOUT_ROW_MAJOR, (H, qkv_dim), _encode_matrix(qkv_dim, H, qtype, l + 5)),
                (f"blk.{l}.attn_gate.weight", qtype, TENSOR_LAYOUT_ROW_MAJOR, (H, ssm_inner), _encode_matrix(ssm_inner, H, qtype, l + 6)),
                (f"blk.{l}.ssm_alpha.weight", qtype, TENSOR_LAYOUT_ROW_MAJOR, (H, ssm_rank), _encode_matrix(ssm_rank, H, qtype, l + 7)),
                (f"blk.{l}.ssm_beta.weight", qtype, TENSOR_LAYOUT_ROW_MAJOR, (H, ssm_rank), _encode_matrix(ssm_rank, H, qtype, l + 8)),
                (f"blk.{l}.ssm_conv1d.weight", 0, TENSOR_LAYOUT_ROW_MAJOR, (ssm_conv, qkv_dim), _ones_f32(ssm_conv * qkv_dim, 0.1)),
                (f"blk.{l}.ssm_a", 0, TENSOR_LAYOUT_ROW_MAJOR, (ssm_rank, 1), _ones_f32(ssm_rank, -1.0)),
                (f"blk.{l}.ssm_dt.bias", 0, TENSOR_LAYOUT_ROW_MAJOR, (ssm_rank, 1), _ones_f32(ssm_rank, 0.0)),
                (f"blk.{l}.ssm_norm.weight", 0, TENSOR_LAYOUT_ROW_MAJOR, (ssm_inner // ssm_groups, 1), _ones_f32(ssm_inner // ssm_groups, 1.0)),
                (f"blk.{l}.ssm_out.weight", qtype, TENSOR_LAYOUT_ROW_MAJOR, (ssm_inner, H), _encode_matrix(H, ssm_inner, qtype, l + 9)),
            ])
        else:
            tensors.extend([
                (f"blk.{l}.attn_q.weight", qtype, TENSOR_LAYOUT_ROW_MAJOR, (H, qg_dim), _encode_matrix(qg_dim, H, qtype, l + 10)),
                (f"blk.{l}.attn_k.weight", qtype, TENSOR_LAYOUT_ROW_MAJOR, (H, n_kv_heads * head_dim), _encode_matrix(n_kv_heads * head_dim, H, qtype, l + 11)),
                (f"blk.{l}.attn_v.weight", qtype, TENSOR_LAYOUT_ROW_MAJOR, (H, n_kv_heads * head_dim), _encode_matrix(n_kv_heads * head_dim, H, qtype, l + 12)),
                (f"blk.{l}.attn_q_norm.weight", 0, TENSOR_LAYOUT_ROW_MAJOR, (head_dim, 1), _ones_f32(head_dim, 1.0)),
                (f"blk.{l}.attn_k_norm.weight", 0, TENSOR_LAYOUT_ROW_MAJOR, (head_dim, 1), _ones_f32(head_dim, 1.0)),
                (f"blk.{l}.attn_output.weight", qtype, TENSOR_LAYOUT_ROW_MAJOR, (n_heads * head_dim, H), _encode_matrix(H, n_heads * head_dim, qtype, l + 13)),
            ])

    weights_bytes = pack_weights_section(tensors)
    tok_bytes = json.dumps({"tokens": [f"t{i}" for i in range(V)], "eos_token_id": 0}).encode("utf-8")
    meta_bytes = json.dumps({"format": "asi-v2", "quant_type": qtype}).encode("utf-8")
    write_asi_v2(
        out_path,
        arch_id=ARCH_IDS["hybrid_qwen35"],
        flags=0,
        sections=[
            (SEC_MODEL_CONFIG, 0, cfg),
            (SEC_WEIGHTS, 0, weights_bytes),
            (SEC_TOKENIZER, 0, tok_bytes),
            (SEC_METADATA, 0, meta_bytes),
        ],
    )


def _build_dense_llama_cartridge(out_path: Path, qtype: int) -> None:
    """Build a 1-layer dense_llama mini cartridge in the target quant type."""
    H = 256
    I = 256
    V = 32
    n_heads = 4
    n_kv_heads = 2
    head_dim = 64

    cfg = pack_model_config(
        arch_id=ARCH_IDS["dense_llama"],
        n_layers=1,
        hidden_size=H,
        intermediate_size=I,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        vocab_size=V,
        max_seq_len=64,
        rope_dim=64,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        embed_scale=1.0,
        full_attention_interval=1,
        default_quant_type=qtype,
    )

    tensors = [
        ("token_embd.weight", qtype, TENSOR_LAYOUT_ROW_MAJOR, (H, V), _encode_matrix(V, H, qtype, 11)),
        ("output_norm.weight", 0, TENSOR_LAYOUT_ROW_MAJOR, (H, 1), _ones_f32(H, 1.0)),
        ("blk.0.attn_norm.weight", 0, TENSOR_LAYOUT_ROW_MAJOR, (H, 1), _ones_f32(H, 1.0)),
        ("blk.0.ffn_norm.weight", 0, TENSOR_LAYOUT_ROW_MAJOR, (H, 1), _ones_f32(H, 1.0)),
        ("blk.0.attn_q.weight", qtype, TENSOR_LAYOUT_ROW_MAJOR, (H, n_heads * head_dim), _encode_matrix(n_heads * head_dim, H, qtype, 12)),
        ("blk.0.attn_k.weight", qtype, TENSOR_LAYOUT_ROW_MAJOR, (H, n_kv_heads * head_dim), _encode_matrix(n_kv_heads * head_dim, H, qtype, 13)),
        ("blk.0.attn_v.weight", qtype, TENSOR_LAYOUT_ROW_MAJOR, (H, n_kv_heads * head_dim), _encode_matrix(n_kv_heads * head_dim, H, qtype, 14)),
        ("blk.0.attn_output.weight", qtype, TENSOR_LAYOUT_ROW_MAJOR, (n_heads * head_dim, H), _encode_matrix(H, n_heads * head_dim, qtype, 15)),
        ("blk.0.ffn_gate.weight", qtype, TENSOR_LAYOUT_ROW_MAJOR, (H, I), _encode_matrix(I, H, qtype, 16)),
        ("blk.0.ffn_up.weight", qtype, TENSOR_LAYOUT_ROW_MAJOR, (H, I), _encode_matrix(I, H, qtype, 17)),
        ("blk.0.ffn_down.weight", qtype, TENSOR_LAYOUT_ROW_MAJOR, (I, H), _encode_matrix(H, I, qtype, 18)),
    ]

    weights_bytes = pack_weights_section(tensors)
    tok_bytes = json.dumps({"tokens": [f"t{i}" for i in range(V)], "eos_token_id": 0}).encode("utf-8")
    meta_bytes = json.dumps({"format": "asi-v2", "quant_type": qtype}).encode("utf-8")
    write_asi_v2(
        out_path,
        arch_id=ARCH_IDS["dense_llama"],
        flags=0,
        sections=[
            (SEC_MODEL_CONFIG, 0, cfg),
            (SEC_WEIGHTS, 0, weights_bytes),
            (SEC_TOKENIZER, 0, tok_bytes),
            (SEC_METADATA, 0, meta_bytes),
        ],
    )


class AsiMultiQuantTests(unittest.TestCase):
    QUANT_CASES = (
        (0, "F32"),
        (1, "F16"),
        (2, "Q4_0"),
        (8, "Q8_0"),
        (12, "Q4_K"),
        (13, "Q5_K"),
        (14, "Q6_K"),
        (30, "BF16"),
    )

    @classmethod
    def setUpClass(cls) -> None:
        lib_path = Path(os.environ.get("LILA_TEST_ASI_LIB") or (ENGINE_ASI_DIR / "liblila_asi.so"))
        if not lib_path.exists():
            raise unittest.SkipTest(f"Missing {lib_path}")
        cls.lib = ctypes.CDLL(str(lib_path))
        cls.lib.lila_asi_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        cls.lib.lila_asi_open.restype = ctypes.c_void_p
        cls.lib.lila_asi_close.argtypes = [ctypes.c_void_p]
        cls.lib.lila_asi_close.restype = None
        cls.lib.lila_asi_session_create.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.lib.lila_asi_session_create.restype = ctypes.c_void_p
        cls.lib.lila_asi_session_free.argtypes = [ctypes.c_void_p]
        cls.lib.lila_asi_session_free.restype = None
        cls.lib.lila_asi_session_reset.argtypes = [ctypes.c_void_p]
        cls.lib.lila_asi_session_reset.restype = None
        cls.lib.lila_asi_eval_token.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
        ]
        cls.lib.lila_asi_eval_token.restype = ctypes.c_int
        cls.lib.lila_asi_eval_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
        ]
        cls.lib.lila_asi_eval_batch.restype = ctypes.c_int

    def _run_cartridge_check(self, cart_path: Path, V: int = 32) -> None:
        err = ctypes.create_string_buffer(512)
        model = self.lib.lila_asi_open(str(cart_path).encode("utf-8"), err, len(err))
        self.assertTrue(model, f"lila_asi_open failed for {cart_path.name}: {err.value.decode()}")
        try:
            sess = self.lib.lila_asi_session_create(model, 32, 2, err, len(err))
            self.assertTrue(sess, f"lila_asi_session_create failed for {cart_path.name}: {err.value.decode()}")
            try:
                tok_logits = (ctypes.c_float * V)()
                bat_logits = (ctypes.c_float * V)()

                rc0 = self.lib.lila_asi_eval_token(sess, 1, 0, tok_logits)
                self.assertEqual(rc0, 0)
                rc1 = self.lib.lila_asi_eval_token(sess, 2, 1, tok_logits)
                self.assertEqual(rc1, 0)

                self.lib.lila_asi_session_reset(sess)
                ids = (ctypes.c_int32 * 2)(1, 2)
                rc_b = self.lib.lila_asi_eval_batch(sess, ids, 2, 0, bat_logits)
                self.assertEqual(rc_b, 0)

                max_diff = 0.0
                for i in range(V):
                    self.assertTrue(math.isfinite(tok_logits[i]))
                    self.assertTrue(math.isfinite(bat_logits[i]))
                    d = abs(tok_logits[i] - bat_logits[i])
                    if d > max_diff:
                        max_diff = d
                self.assertLess(max_diff, 1e-2, f"token vs batch diff {max_diff} too large for {cart_path.name}")
            finally:
                self.lib.lila_asi_session_free(sess)
        finally:
            self.lib.lila_asi_close(model)

    def test_hybrid_qwen35_supports_all_quant_types(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for qtype, qname in self.QUANT_CASES:
                with self.subTest(quant=qname, qtype=qtype):
                    p = Path(tmp) / f"hybrid_{qname}.asi"
                    _build_hybrid_qwen35_cartridge(p, qtype)
                    self._run_cartridge_check(p, V=32)

    def test_dense_llama_supports_all_quant_types(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for qtype, qname in self.QUANT_CASES:
                with self.subTest(quant=qname, qtype=qtype):
                    p = Path(tmp) / f"dense_{qname}.asi"
                    _build_dense_llama_cartridge(p, qtype)
                    self._run_cartridge_check(p, V=32)


if __name__ == "__main__":
    unittest.main()
