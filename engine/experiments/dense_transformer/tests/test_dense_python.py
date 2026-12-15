#!/usr/bin/env python3
"""
Python verification for dense_cartridge.py (GGUF -> ASI v2 dense converter +
synthetic cartridge builders) against the release liblila_asi_dense_candidate.so.
"""

from __future__ import annotations

import ctypes
import json
import math
import struct
import sys
import tempfile
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
EXP_DIR = THIS_DIR.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from dense_cartridge import (
    GGML_F32,
    GGML_Q4_K,
    GGML_Q6_K,
    convert_dense_gguf_to_asi_v2,
    quantize_row_q4k_bytes,
    quantize_row_q6k_bytes,
    write_synthetic_dense_cartridge,
)


def _write_gguf_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf.extend(struct.pack("<Q", len(b)))
    buf.extend(b)


def write_synthetic_gguf(
    out_path: Path,
    *,
    arch: str,
    n_layers: int,
    hidden_size: int,
    intermediate_size: int,
    n_heads: int,
    n_kv_heads: int | None,
    head_dim: int | None,
    rope_dim: int | None,
    vocab_size: int,
    with_qkv_bias: bool = False,
    with_qk_norm: bool = False,
) -> Path:
    """Create a valid minimal GGUF v3 file testing missing optional metadata defaults."""
    kv_entries = []

    def add_str(k: str, v: str) -> None:
        b = bytearray()
        _write_gguf_str(b, k)
        b.extend(struct.pack("<I", 8))
        _write_gguf_str(b, v)
        kv_entries.append(bytes(b))

    def add_u32(k: str, v: int) -> None:
        b = bytearray()
        _write_gguf_str(b, k)
        b.extend(struct.pack("<II", 4, v))
        kv_entries.append(bytes(b))

    def add_f32(k: str, v: float) -> None:
        b = bytearray()
        _write_gguf_str(b, k)
        b.extend(struct.pack("<If", 6, v))
        kv_entries.append(bytes(b))

    def add_str_arr(k: str, arr: list[str]) -> None:
        b = bytearray()
        _write_gguf_str(b, k)
        b.extend(struct.pack("<IIQ", 9, 8, len(arr)))
        for s in arr:
            _write_gguf_str(b, s)
        kv_entries.append(bytes(b))

    add_str("general.architecture", arch)
    add_u32(f"{arch}.block_count", n_layers)
    add_u32(f"{arch}.embedding_length", hidden_size)
    add_u32(f"{arch}.feed_forward_length", intermediate_size)
    add_u32(f"{arch}.attention.head_count", n_heads)
    if n_kv_heads is not None:
        add_u32(f"{arch}.attention.head_count_kv", n_kv_heads)
    if head_dim is not None:
        add_u32(f"{arch}.attention.key_length", head_dim)
    if rope_dim is not None:
        add_u32(f"{arch}.rope.dimension_count", rope_dim)
    add_u32(f"{arch}.context_length", 128)
    add_f32(f"{arch}.rope.freq_base", 10000.0)
    add_f32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    add_str_arr("tokenizer.ggml.tokens", [f"tok_{i}" for i in range(vocab_size)])
    add_u32("tokenizer.ggml.bos_token_id", 1)
    add_u32("tokenizer.ggml.eos_token_id", 2)

    eff_hd = head_dim if head_dim is not None else (hidden_size // n_heads)
    eff_kv = n_kv_heads if n_kv_heads is not None else n_heads
    q_dim = n_heads * eff_hd
    kv_dim = eff_kv * eff_hd

    def gen_mat(rows: int, cols: int, salt: int) -> list[float]:
        return [
            0.08 * math.sin((r * 23 + c * 13 + salt * 7) * 0.17)
            for r in range(rows)
            for c in range(cols)
        ]

    tensors = []
    def add_mat(name: str, rows: int, cols: int, qtype: int, salt: int) -> None:
        vals = gen_mat(rows, cols, salt)
        if qtype == GGML_Q4_K:
            raw = b"".join(quantize_row_q4k_bytes(vals[r * cols : (r + 1) * cols]) for r in range(rows))
        elif qtype == GGML_Q6_K:
            raw = b"".join(quantize_row_q6k_bytes(vals[r * cols : (r + 1) * cols]) for r in range(rows))
        else:
            raw = struct.pack(f"<{len(vals)}f", *vals)
        tensors.append((name, (cols, rows), qtype, raw))

    def add_vec(name: str, n: int, base: float) -> None:
        raw = struct.pack(f"<{n}f", *[base + 0.02 * ((i % 5) - 2) for i in range(n)])
        tensors.append((name, (n,), GGML_F32, raw))

    add_mat("token_embd.weight", vocab_size, hidden_size, GGML_Q6_K, 1)
    add_vec("output_norm.weight", hidden_size, 1.0)
    for l in range(n_layers):
        s = (l + 1) * 30
        add_vec(f"blk.{l}.attn_norm.weight", hidden_size, 1.0)
        add_vec(f"blk.{l}.ffn_norm.weight", hidden_size, 1.0)
        add_mat(f"blk.{l}.attn_q.weight", q_dim, hidden_size, GGML_Q4_K, s + 1)
        add_mat(f"blk.{l}.attn_k.weight", kv_dim, hidden_size, GGML_Q4_K, s + 2)
        add_mat(f"blk.{l}.attn_v.weight", kv_dim, hidden_size, GGML_Q4_K, s + 3)
        add_mat(f"blk.{l}.attn_output.weight", hidden_size, q_dim, GGML_Q4_K, s + 4)
        if with_qkv_bias:
            add_vec(f"blk.{l}.attn_q.bias", q_dim, 0.01)
            add_vec(f"blk.{l}.attn_k.bias", kv_dim, -0.01)
            add_vec(f"blk.{l}.attn_v.bias", kv_dim, 0.01)
        if with_qk_norm:
            add_vec(f"blk.{l}.attn_q_norm.weight", eff_hd, 1.0)
            add_vec(f"blk.{l}.attn_k_norm.weight", eff_hd, 1.0)
        add_mat(f"blk.{l}.ffn_gate.weight", intermediate_size, hidden_size, GGML_Q4_K, s + 5)
        add_mat(f"blk.{l}.ffn_up.weight", intermediate_size, hidden_size, GGML_Q4_K, s + 6)
        add_mat(f"blk.{l}.ffn_down.weight", hidden_size, intermediate_size, GGML_Q4_K, s + 7)

    hdr = bytearray()
    hdr.extend(b"GGUF")
    hdr.extend(struct.pack("<IQQ", 3, len(tensors), len(kv_entries)))
    for kv in kv_entries:
        hdr.extend(kv)

    rel_off = 0
    t_infos = bytearray()
    t_blobs = bytearray()
    for name, dims, qtype, raw in tensors:
        _write_gguf_str(t_infos, name)
        t_infos.extend(struct.pack("<I", len(dims)))
        for d in dims:
            t_infos.extend(struct.pack("<Q", d))
        t_infos.extend(struct.pack("<IQ", qtype, rel_off))
        pad = (32 - (len(raw) % 32)) % 32
        t_blobs.extend(raw)
        t_blobs.extend(b"\x00" * pad)
        rel_off += len(raw) + pad

    header_all = hdr + t_infos
    align_pad = (32 - (len(header_all) % 32)) % 32
    out_path.write_bytes(header_all + b"\x00" * align_pad + t_blobs)
    return out_path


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


def main() -> int:
    so_path = Path(sys.argv[1]) if len(sys.argv) > 1 else (EXP_DIR / "build_rel" / "liblila_asi_dense_candidate.so")
    if not so_path.exists():
        raise FileNotFoundError(f"Missing shared library: {so_path}")

    lib = ctypes.CDLL(str(so_path))
    lib.lila_asi_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.lila_asi_open.restype = ctypes.c_void_p
    lib.lila_asi_close.argtypes = [ctypes.c_void_p]
    lib.lila_asi_model_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(AsiV2ModelConfig)]
    lib.lila_asi_model_info.restype = ctypes.c_int
    lib.lila_asi_session_create.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t
    ]
    lib.lila_asi_session_create.restype = ctypes.c_void_p
    lib.lila_asi_session_free.argtypes = [ctypes.c_void_p]
    lib.lila_asi_eval_batch.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)
    ]
    lib.lila_asi_eval_batch.restype = ctypes.c_int
    lib.lila_asi_eval_token.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)
    ]
    lib.lila_asi_eval_token.restype = ctypes.c_int
    lib.lila_asi_sample.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_float, ctypes.c_uint32, ctypes.c_float, ctypes.POINTER(ctypes.c_uint64)
    ]
    lib.lila_asi_sample.restype = ctypes.c_int32

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # Case 1: GGUF with omitted head_count_kv, key_length, rope.dimension_count, embedding_scale
        gguf_q3 = write_synthetic_gguf(
            tmp / "qwen3_synth.gguf",
            arch="qwen3",
            n_layers=1,
            hidden_size=256,
            intermediate_size=256,
            n_heads=4,
            n_kv_heads=None,  # omitted -> defaults to n_heads=4
            head_dim=None,    # omitted -> inferred from attn_q or hidden/n_heads
            rope_dim=None,    # omitted -> defaults to head_dim=64
            vocab_size=32,
            with_qkv_bias=True,
            with_qk_norm=True,
        )
        asi_q3 = convert_dense_gguf_to_asi_v2(gguf_q3, tmp / "qwen3_synth.asi")

        # Case 2: Gemma GGUF with omitted embedding_scale -> defaults to sqrt(256) = 16.0
        gguf_gm = write_synthetic_gguf(
            tmp / "gemma_synth.gguf",
            arch="gemma",
            n_layers=1,
            hidden_size=256,
            intermediate_size=256,
            n_heads=4,
            n_kv_heads=2,
            head_dim=64,
            rope_dim=None,
            vocab_size=32,
        )
        asi_gm = convert_dense_gguf_to_asi_v2(gguf_gm, tmp / "gemma_synth.asi")

        # Case 3: Direct synthetic dense_llama cartridge
        asi_ll = write_synthetic_dense_cartridge(
            tmp / "llama_synth.asi",
            arch_name="dense_llama",
            n_layers=1,
            hidden_size=256,
            intermediate_size=256,
            n_heads=4,
            n_kv_heads=2,
            head_dim=64,
            vocab_size=32,
        )

        err = ctypes.create_string_buffer(256)
        for path, exp_arch, exp_kv, exp_rope, exp_es in [
            (asi_q3, 5, 4, 64, 1.0),
            (asi_gm, 3, 2, 64, 16.0),
            (asi_ll, 1, 2, 64, 1.0),
        ]:
            m = lib.lila_asi_open(str(path).encode("utf-8"), err, 256)
            assert m, f"lila_asi_open failed on {path}: {err.value.decode()}"
            cfg = AsiV2ModelConfig()
            assert lib.lila_asi_model_info(m, ctypes.byref(cfg)) == 0
            assert cfg.arch_id == exp_arch, f"arch {cfg.arch_id} != {exp_arch}"
            assert cfg.n_kv_heads == exp_kv, f"n_kv_heads {cfg.n_kv_heads} != {exp_kv}"
            assert cfg.rope_dim == exp_rope, f"rope_dim {cfg.rope_dim} != {exp_rope}"
            assert abs(cfg.embed_scale - exp_es) < 1e-5, f"embed_scale {cfg.embed_scale} != {exp_es}"

            sess = lib.lila_asi_session_create(m, 32, 2, err, 256)
            assert sess, f"session_create failed: {err.value.decode()}"
            logits_b = (ctypes.c_float * cfg.vocab_size)()
            logits_t = (ctypes.c_float * cfg.vocab_size)()
            toks = (ctypes.c_int32 * 3)(1, 5, 11)
            assert lib.lila_asi_eval_batch(sess, toks, 3, 0, logits_b) == 0
            lib.lila_asi_session_free(sess)

            sess2 = lib.lila_asi_session_create(m, 32, 1, err, 256)
            for pos, t in enumerate((1, 5, 11)):
                assert lib.lila_asi_eval_token(sess2, t, pos, logits_t) == 0
            max_diff = max(abs(logits_b[i] - logits_t[i]) for i in range(cfg.vocab_size))
            assert max_diff < 1e-5, f"{path.name} batch vs token diff={max_diff}"
            rng = ctypes.c_uint64(1)
            tok_out = lib.lila_asi_sample(logits_t, cfg.vocab_size, 0.0, 10, 1.0, ctypes.byref(rng))
            assert 0 <= tok_out < cfg.vocab_size
            lib.lila_asi_session_free(sess2)
            lib.lila_asi_close(m)
            print(f"[PASS] Python GGUF/ASI roundtrip {path.name}: arch={cfg.arch_id} max_diff={max_diff:.2e} top1={tok_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
