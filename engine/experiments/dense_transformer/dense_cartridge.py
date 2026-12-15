#!/usr/bin/env python3
"""
Isolated Dense Transformer ASI v2 Cartridge Helper & GGUF Converter.

Documents and works around gaps audited in source/engine/asi/gguf_to_asi_v2.py
without modifying production asi/ files:
  1. Defaults rope_dim to head_dim when {arch}.rope.dimension_count is missing/0.
  2. Defaults n_kv_heads to n_heads when {arch}.attention.head_count_kv is missing/0
     (and handles per-layer array metadata).
  3. Infers head_dim from blk.0.attn_q.weight output_dim // n_heads if
     {arch}.attention.key_length is omitted (crucial for Qwen3 / Gemma2 where
     n_heads * head_dim != hidden_size).
  4. Defaults embed_scale to sqrt(hidden_size) for gemma/gemma2 when
     {arch}.embedding_scale is absent (llama.cpp applies sqrt(n_embd) implicitly).
  5. Records GGML tensor quant_type IDs explicitly (0=F32, 1=F16, 8=Q8_0,
     12=Q4_K, 14=Q6_K, 30=BF16) and exposes synthetic Q4_K / Q6_K / F32
     cartridge builders for Llama, Gemma, Qwen2, and Qwen3 verification.
"""

from __future__ import annotations

import json
import math
import mmap
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
ASI_DIR = THIS_DIR.parents[1] / "asi"
if str(ASI_DIR) not in sys.path:
    sys.path.insert(0, str(ASI_DIR))

from asi_v2 import (
    ARCH_IDS,
    SEC_CHAT_TEMPLATE,
    SEC_METADATA,
    SEC_MODEL_CONFIG,
    SEC_TOKENIZER,
    SEC_WEIGHTS,
    TENSOR_LAYOUT_ROW_MAJOR,
    pack_model_config,
    pack_weights_section,
    write_asi_v2,
)
from gguf_reader import GgufFile

DENSE_ARCH_MAP = {
    "llama": "dense_llama",
    "gemma": "dense_gemma",
    "gemma2": "dense_gemma",
    "qwen2": "dense_qwen2",
    "qwen3": "dense_qwen3",
}

GGML_F32 = 0
GGML_F16 = 1
GGML_Q8_0 = 8
GGML_Q4_K = 12
GGML_Q6_K = 14
GGML_BF16 = 30


def _meta(md: Dict[str, Any], arch: str, key: str, default: Any = None) -> Any:
    return md.get(f"{arch}.{key}", default)


def _scalar_int(val: Any, default: int = 0) -> int:
    if val is None:
        return default
    if isinstance(val, (list, tuple)):
        return int(val[0]) if val else default
    return int(val)


def build_dense_model_config(gguf: GgufFile) -> Tuple[int, bytes]:
    md = gguf.metadata
    arch_str = str(md.get("general.architecture", "unknown"))
    if arch_str not in DENSE_ARCH_MAP:
        raise ValueError(f"Unsupported dense GGUF architecture: {arch_str!r}")
    arch_id = ARCH_IDS[DENSE_ARCH_MAP[arch_str]]

    tensor_map = {t.name: t for t in gguf.tensors}
    n_layers = _scalar_int(_meta(md, arch_str, "block_count"), 0)
    hidden_size = _scalar_int(_meta(md, arch_str, "embedding_length"), 0)
    intermediate_size = _scalar_int(_meta(md, arch_str, "feed_forward_length"), 0)
    n_heads = _scalar_int(_meta(md, arch_str, "attention.head_count"), 0)
    n_kv_heads = _scalar_int(_meta(md, arch_str, "attention.head_count_kv"), 0) or n_heads

    head_dim = _scalar_int(_meta(md, arch_str, "attention.key_length"), 0)
    if head_dim == 0:
        qt = tensor_map.get("blk.0.attn_q.weight")
        if qt is not None and len(qt.dims) >= 2 and n_heads > 0:
            head_dim = int(qt.dims[1]) // n_heads
        elif n_heads > 0:
            head_dim = hidden_size // n_heads

    tokens = md.get("tokenizer.ggml.tokens")
    vocab_size = len(tokens) if isinstance(tokens, list) else _scalar_int(_meta(md, arch_str, "vocab_size"), 0)
    if vocab_size == 0:
        emb = tensor_map.get("token_embd.weight")
        if emb is not None and len(emb.dims) >= 2:
            vocab_size = int(emb.dims[1])

    max_seq_len = _scalar_int(_meta(md, arch_str, "context_length"), 2048)
    rope_dim = _scalar_int(_meta(md, arch_str, "rope.dimension_count"), 0) or head_dim
    rope_theta = float(_meta(md, arch_str, "rope.freq_base", 10000.0) or 10000.0)
    rms_norm_eps = float(_meta(md, arch_str, "attention.layer_norm_rms_epsilon", 1e-6) or 1e-6)

    raw_es = _meta(md, arch_str, "embedding_scale", None)
    if raw_es is not None:
        embed_scale = float(raw_es)
    elif arch_str in ("gemma", "gemma2") and hidden_size > 0:
        embed_scale = math.sqrt(float(hidden_size))
    else:
        embed_scale = 1.0

    cfg = pack_model_config(
        arch_id=arch_id,
        n_layers=n_layers,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        rope_dim=rope_dim,
        rope_theta=rope_theta,
        rms_norm_eps=rms_norm_eps,
        embed_scale=embed_scale,
        full_attention_interval=1,
        default_quant_type=int(md.get("general.file_type", 0)),
    )
    return arch_id, cfg


def convert_dense_gguf_to_asi_v2(gguf_path: Path, out_path: Path) -> Path:
    gguf = GgufFile(gguf_path, skip_large_arrays=False)
    arch_id, cfg_bytes = build_dense_model_config(gguf)

    tensors: List[Tuple[str, int, int, Tuple[int, int], bytes]] = []
    with gguf.path.open("rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            for t in gguf.tensors:
                if len(t.name.encode("utf-8")) > 39:
                    raise ValueError(f"Tensor name exceeds 39-byte ASI v2 limit: {t.name!r}")
                d0 = t.dims[0] if len(t.dims) >= 1 else 1
                d1 = t.dims[1] if len(t.dims) >= 2 else 1
                if len(t.dims) > 2:
                    for extra in t.dims[2:]:
                        d1 *= extra
                raw = gguf.read_tensor_bytes(mm, t)
                tensors.append((t.name, t.ggml_type, TENSOR_LAYOUT_ROW_MAJOR, (d0, d1), raw))

    md = gguf.metadata
    tok_payload = {
        "model": md.get("tokenizer.ggml.model", ""),
        "pre": md.get("tokenizer.ggml.pre", ""),
        "bos_token_id": md.get("tokenizer.ggml.bos_token_id"),
        "eos_token_id": md.get("tokenizer.ggml.eos_token_id"),
        "padding_token_id": md.get("tokenizer.ggml.padding_token_id"),
        "add_bos_token": md.get("tokenizer.ggml.add_bos_token", False),
        "tokens": md.get("tokenizer.ggml.tokens", []),
        "token_type": md.get("tokenizer.ggml.token_type", []),
        "merges": md.get("tokenizer.ggml.merges", []),
    }
    tok_bytes = json.dumps(tok_payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    sections: List[Tuple[int, int, bytes]] = [
        (SEC_MODEL_CONFIG, 0, cfg_bytes),
        (SEC_WEIGHTS, 0, pack_weights_section(tensors)),
        (SEC_TOKENIZER, 0, tok_bytes),
    ]
    flags = 0
    chat_tmpl = md.get("tokenizer.chat_template")
    if isinstance(chat_tmpl, str) and chat_tmpl:
        sections.append((SEC_CHAT_TEMPLATE, 0, chat_tmpl.encode("utf-8")))
        flags |= 1 << 4

    meta = {
        "format": "asi-v2",
        "source_gguf": gguf_path.name,
        "architecture": md.get("general.architecture", "unknown"),
        "n_tensors": len(gguf.tensors),
    }
    sections.append((SEC_METADATA, 0, json.dumps(meta, separators=(",", ":")).encode("utf-8")))
    return write_asi_v2(out_path, arch_id=arch_id, flags=flags, sections=sections)


def _float_to_f16_bits(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", val))[0]


def quantize_row_q6k_bytes(vals: Sequence[float]) -> bytes:
    """Quantize a multiple-of-256 float row into GGML Q6_K (210 B / 256 elems)."""
    if len(vals) % 256 != 0:
        raise ValueError("Q6_K row length must be divisible by 256")
    out = bytearray()
    for blk_off in range(0, len(vals), 256):
        block = vals[blk_off : blk_off + 256]
        sb_maxes = []
        for sb in range(16):
            sub = block[sb * 16 : (sb + 1) * 16]
            sb_maxes.append(max(abs(v) for v in sub))
        global_max = max(sb_maxes)
        # Choose d so max sub-block scale <= 127 and max quantized value <= 31
        d = (global_max / (31.0 * 127.0)) if global_max > 0.0 else 0.0
        d_f16 = _float_to_f16_bits(d)
        d = struct.unpack("<e", struct.pack("<H", d_f16))[0]
        ql = bytearray(128)
        qh = bytearray(64)
        sc = bytearray(16)
        q_u6 = [32] * 256
        if d > 0.0:
            for sb in range(16):
                sub_max = sb_maxes[sb]
                s_i = max(1, min(127, int(round(sub_max / (31.0 * d)))))
                sc[sb] = s_i & 0xFF
                step = d * float(s_i)
                for j in range(16):
                    q = int(round(block[sb * 16 + j] / step))
                    q = max(-32, min(31, q))
                    q_u6[sb * 16 + j] = q + 32
        for half in range(2):
            base = half * 128
            ql_off = half * 64
            qh_off = half * 32
            for l in range(32):
                u0 = q_u6[base + l + 0]
                u1 = q_u6[base + l + 32]
                u2 = q_u6[base + l + 64]
                u3 = q_u6[base + l + 96]
                ql[ql_off + l + 0] = (u0 & 0xF) | ((u2 & 0xF) << 4)
                ql[ql_off + l + 32] = (u1 & 0xF) | ((u3 & 0xF) << 4)
                qh[qh_off + l] = (
                    ((u0 >> 4) & 3)
                    | (((u1 >> 4) & 3) << 2)
                    | (((u2 >> 4) & 3) << 4)
                    | (((u3 >> 4) & 3) << 6)
                )
        out.extend(ql)
        out.extend(qh)
        out.extend(sc)
        out.extend(struct.pack("<H", d_f16))
    return bytes(out)


def quantize_row_q4k_bytes(vals: Sequence[float]) -> bytes:
    """Quantize a multiple-of-256 float row into GGML Q4_K (144 B / 256 elems)."""
    if len(vals) % 256 != 0:
        raise ValueError("Q4_K row length must be divisible by 256")
    out = bytearray()
    for blk_off in range(0, len(vals), 256):
        block = vals[blk_off : blk_off + 256]
        sb_mins = []
        sb_spans = []
        for sb in range(8):
            sub = block[sb * 32 : (sb + 1) * 32]
            lo = min(0.0, min(sub))
            hi = max(sub)
            sb_mins.append(-lo)
            sb_spans.append(max(0.0, hi - lo))
        max_span = max(sb_spans)
        max_min = max(sb_mins)
        d = (max_span / (15.0 * 63.0)) if max_span > 0.0 else 0.0
        dmin = (max_min / 63.0) if max_min > 0.0 else 0.0
        d_f16 = _float_to_f16_bits(d)
        dm_f16 = _float_to_f16_bits(dmin)
        d = struct.unpack("<e", struct.pack("<H", d_f16))[0]
        dmin = struct.unpack("<e", struct.pack("<H", dm_f16))[0]

        sc_arr = [0] * 8
        m_arr = [0] * 8
        qs_vals = [0] * 256
        for sb in range(8):
            sc_q = max(0, min(63, int(round(sb_spans[sb] / (15.0 * d))) if d > 0.0 else 0))
            m_q = max(0, min(63, int(round(sb_mins[sb] / dmin)) if dmin > 0.0 else 0))
            sc_arr[sb] = sc_q
            m_arr[sb] = m_q
            scale = d * float(sc_q)
            bias = dmin * float(m_q)
            for j in range(32):
                v = block[sb * 32 + j]
                q = int(round((v + bias) / scale)) if scale > 0.0 else 0
                qs_vals[sb * 32 + j] = max(0, min(15, q))

        scales = bytearray(12)
        for j in range(4):
            scales[j] = (sc_arr[j] & 63) | ((sc_arr[j + 4] >> 4) << 6)
            scales[j + 4] = (m_arr[j] & 63) | ((m_arr[j + 4] >> 4) << 6)
            scales[j + 8] = (sc_arr[j + 4] & 0xF) | ((m_arr[j + 4] & 0xF) << 4)

        qs = bytearray(128)
        for it in range(4):
            for l in range(32):
                lo_nib = qs_vals[it * 64 + l]
                hi_nib = qs_vals[it * 64 + 32 + l]
                qs[it * 32 + l] = (lo_nib & 0xF) | ((hi_nib & 0xF) << 4)

        out.extend(struct.pack("<HH", d_f16, dm_f16))
        out.extend(scales)
        out.extend(qs)
    return bytes(out)


def write_synthetic_dense_cartridge(
    out_path: Path,
    *,
    arch_name: str = "dense_qwen3",
    n_layers: int = 2,
    hidden_size: int = 256,
    intermediate_size: int = 512,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    head_dim: int = 64,
    vocab_size: int = 64,
    max_seq_len: int = 128,
    rope_dim: int = 0,
    rope_theta: float = 10000.0,
    rms_norm_eps: float = 1e-6,
    embed_scale: float = 1.0,
    with_qkv_bias: bool = False,
    with_qk_norm: bool = False,
    tied_lm_head: bool = False,
    quant_mode: str = "q4k_q6k",
    seed: int = 1337,
) -> Path:
    """
    Create a valid synthetic dense .asi v2 cartridge with deterministic weights.
    quant_mode: "f32" or "q4k_q6k" (Q6_K embeddings/output + Q4_K layer matrices).
    """
    arch_id = ARCH_IDS[arch_name]
    rdim = rope_dim if rope_dim > 0 else head_dim
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim

    def gen_mat(rows: int, cols: int, salt: int, amp: float = 0.08) -> List[float]:
        out = []
        for r in range(rows):
            for c in range(cols):
                phase = ((r * 37 + c * 19 + salt * 53 + seed) % 97) - 48
                out.append(amp * (float(phase) / 48.0))
        return out

    def pack_mat(name: str, rows: int, cols: int, vals: List[float], qtype: int) -> Tuple[str, int, int, Tuple[int, int], bytes]:
        if qtype == GGML_F32:
            raw = struct.pack(f"<{len(vals)}f", *vals)
        elif qtype == GGML_Q4_K:
            raw = b"".join(quantize_row_q4k_bytes(vals[r * cols : (r + 1) * cols]) for r in range(rows))
        elif qtype == GGML_Q6_K:
            raw = b"".join(quantize_row_q6k_bytes(vals[r * cols : (r + 1) * cols]) for r in range(rows))
        else:
            raise ValueError(f"Unsupported qtype={qtype}")
        return (name, qtype, TENSOR_LAYOUT_ROW_MAJOR, (cols, rows), raw)

    def pack_vec(name: str, vals: List[float]) -> Tuple[str, int, int, Tuple[int, int], bytes]:
        return (name, GGML_F32, TENSOR_LAYOUT_ROW_MAJOR, (len(vals), 1), struct.pack(f"<{len(vals)}f", *vals))

    mat_qt = GGML_F32 if quant_mode == "f32" else GGML_Q4_K
    emb_qt = GGML_F32 if quant_mode == "f32" else GGML_Q6_K

    tensors = [
        pack_mat("token_embd.weight", vocab_size, hidden_size, gen_mat(vocab_size, hidden_size, 1, 0.12), emb_qt),
        pack_vec("output_norm.weight", [1.0 + 0.02 * ((i % 7) - 3) for i in range(hidden_size)]),
    ]
    if not tied_lm_head:
        tensors.append(
            pack_mat("output.weight", vocab_size, hidden_size, gen_mat(vocab_size, hidden_size, 2, 0.10), emb_qt)
        )

    for l in range(n_layers):
        s = (l + 1) * 100
        tensors.append(pack_vec(f"blk.{l}.attn_norm.weight", [1.0 + 0.03 * ((i % 5) - 2) for i in range(hidden_size)]))
        tensors.append(pack_vec(f"blk.{l}.ffn_norm.weight", [1.0 - 0.02 * ((i % 5) - 2) for i in range(hidden_size)]))
        tensors.append(pack_mat(f"blk.{l}.attn_q.weight", q_dim, hidden_size, gen_mat(q_dim, hidden_size, s + 1), mat_qt))
        tensors.append(pack_mat(f"blk.{l}.attn_k.weight", kv_dim, hidden_size, gen_mat(kv_dim, hidden_size, s + 2), mat_qt))
        tensors.append(pack_mat(f"blk.{l}.attn_v.weight", kv_dim, hidden_size, gen_mat(kv_dim, hidden_size, s + 3), mat_qt))
        tensors.append(pack_mat(f"blk.{l}.attn_output.weight", hidden_size, q_dim, gen_mat(hidden_size, q_dim, s + 4), mat_qt))
        if with_qkv_bias:
            tensors.append(pack_vec(f"blk.{l}.attn_q.bias", [0.01 * ((i % 9) - 4) for i in range(q_dim)]))
            tensors.append(pack_vec(f"blk.{l}.attn_k.bias", [0.01 * ((i % 7) - 3) for i in range(kv_dim)]))
            tensors.append(pack_vec(f"blk.{l}.attn_v.bias", [0.01 * ((i % 5) - 2) for i in range(kv_dim)]))
        if with_qk_norm:
            tensors.append(pack_vec(f"blk.{l}.attn_q_norm.weight", [1.0 + 0.05 * ((i % 5) - 2) for i in range(head_dim)]))
            tensors.append(pack_vec(f"blk.{l}.attn_k_norm.weight", [1.0 - 0.04 * ((i % 5) - 2) for i in range(head_dim)]))
        tensors.append(pack_mat(f"blk.{l}.ffn_gate.weight", intermediate_size, hidden_size, gen_mat(intermediate_size, hidden_size, s + 5), mat_qt))
        tensors.append(pack_mat(f"blk.{l}.ffn_up.weight", intermediate_size, hidden_size, gen_mat(intermediate_size, hidden_size, s + 6), mat_qt))
        tensors.append(pack_mat(f"blk.{l}.ffn_down.weight", hidden_size, intermediate_size, gen_mat(hidden_size, intermediate_size, s + 7), mat_qt))

    cfg_bytes = pack_model_config(
        arch_id=arch_id,
        n_layers=n_layers,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        rope_dim=rdim,
        rope_theta=rope_theta,
        rms_norm_eps=rms_norm_eps,
        embed_scale=embed_scale,
        full_attention_interval=1,
        default_quant_type=mat_qt,
    )
    tok_bytes = json.dumps(
        {"model": "synthetic", "bos_token_id": 1, "eos_token_id": 2, "tokens": [f"t{i}" for i in range(vocab_size)]},
        separators=(",", ":"),
    ).encode("utf-8")
    meta_bytes = json.dumps({"format": "asi-v2", "synthetic": True, "arch": arch_name}, separators=(",", ":")).encode("utf-8")

    return write_asi_v2(
        out_path,
        arch_id=arch_id,
        flags=0,
        sections=[
            (SEC_MODEL_CONFIG, 0, cfg_bytes),
            (SEC_WEIGHTS, 0, pack_weights_section(tensors)),
            (SEC_TOKENIZER, 0, tok_bytes),
            (SEC_METADATA, 0, meta_bytes),
        ],
    )
