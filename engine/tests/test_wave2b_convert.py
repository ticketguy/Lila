#!/usr/bin/env python3
"""
Wave 2B — Universal C++17 converter (asi-convert) end-to-end test.

Plain English: we build ONE tiny random model, save it in every popular format
(GGUF, HuggingFace Safetensors single + sharded, raw NumPy manifest), convert each
with ./asi-convert, then actually RUN every converted .asi through liblila_asi.so and
check the answers match the reference model. We also measure converter peak RAM.

Usage: python test_wave2b_convert.py [path/to/asi-convert]
"""
from __future__ import annotations

import ctypes
import json
import os
import resource
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ENGINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ENGINE / "asi"))
import asi_v2  # noqa: E402

CONVERT = Path(sys.argv[1]) if len(sys.argv) > 1 else ENGINE / "asi-convert"
LIB = ENGINE / "asi" / "liblila_asi.so"
REAL_GGUF = Path("/home/ticket/workspaces/lila/models/mmproj-Qwen3.5-0.8B-heretic-Q8_0.gguf")

H, I, L, NH, NKV, HD, V, CTX = 128, 256, 2, 2, 2, 64, 256, 256
PROMPT = [5, 17, 42, 99, 130, 7, 200, 63]

# ---------------------------------------------------------------- weights
rng = np.random.default_rng(1234)


def mat(rows, cols, s=0.08):
    return (rng.standard_normal((rows, cols)) * s).astype(np.float32)


W = {"token_embd.weight": mat(V, H), "output_norm.weight": (1.0 + 0.1 * rng.standard_normal(H)).astype(np.float32)}
for l in range(L):
    p = f"blk.{l}."
    W[p + "attn_norm.weight"] = (1.0 + 0.1 * rng.standard_normal(H)).astype(np.float32)
    W[p + "ffn_norm.weight"] = (1.0 + 0.1 * rng.standard_normal(H)).astype(np.float32)
    W[p + "attn_q.weight"] = mat(NH * HD, H)
    W[p + "attn_k.weight"] = mat(NKV * HD, H)
    W[p + "attn_v.weight"] = mat(NKV * HD, H)
    W[p + "attn_output.weight"] = mat(H, NH * HD)
    W[p + "ffn_gate.weight"] = mat(I, H)
    W[p + "ffn_up.weight"] = mat(I, H)
    W[p + "ffn_down.weight"] = mat(H, I)

HF_NAME = {"token_embd.weight": "model.embed_tokens.weight", "output_norm.weight": "model.norm.weight"}
for l in range(L):
    for a, b in [("attn_norm", "input_layernorm"), ("ffn_norm", "post_attention_layernorm"),
                 ("attn_q", "self_attn.q_proj"), ("attn_k", "self_attn.k_proj"), ("attn_v", "self_attn.v_proj"),
                 ("attn_output", "self_attn.o_proj"), ("ffn_gate", "mlp.gate_proj"), ("ffn_up", "mlp.up_proj"),
                 ("ffn_down", "mlp.down_proj")]:
        HF_NAME[f"blk.{l}.{a}.weight"] = f"model.layers.{l}.{b}.weight"

TOKENS = [f"t{i}" for i in range(V)]
TOK_JSON = {"tokens": TOKENS, "merges": []}


def shape_cols_rows(a):
    return (a.shape[0], 1) if a.ndim == 1 else (a.shape[1], a.shape[0])


def q8_0_bytes(a: np.ndarray) -> bytes:
    rows = a.reshape(-1, a.shape[-1])
    out = bytearray()
    for r in rows:
        for b in range(0, r.size, 32):
            blk = r[b:b + 32]
            d = np.float16(np.abs(blk).max() / 127.0)
            inv = 1.0 / float(d) if float(d) > 0 else 0.0
            q = np.clip(np.rint(blk * inv), -127, 127).astype(np.int8)
            out += d.tobytes() + q.tobytes()
    return bytes(out)


def bf16_bytes(a: np.ndarray) -> bytes:
    return (a.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes()


# ---------------------------------------------------------------- writers
def write_reference(path: Path):
    cfg = asi_v2.pack_model_config(arch_id=asi_v2.ARCH_IDS["dense_llama"], n_layers=L, hidden_size=H,
                                   intermediate_size=I, n_heads=NH, n_kv_heads=NKV, head_dim=HD, vocab_size=V,
                                   max_seq_len=CTX, rope_dim=HD, rope_theta=10000.0, rms_norm_eps=1e-6,
                                   embed_scale=1.0, default_quant_type=0)
    ts = [(n, 0, asi_v2.TENSOR_LAYOUT_ROW_MAJOR, shape_cols_rows(a), a.tobytes()) for n, a in W.items()]
    asi_v2.write_asi_v2(path, arch_id=asi_v2.ARCH_IDS["dense_llama"], flags=0,
                        sections=[(asi_v2.SEC_MODEL_CONFIG, 0, cfg), (asi_v2.SEC_WEIGHTS, 0, asi_v2.pack_weights_section(ts)),
                                  (asi_v2.SEC_TOKENIZER, 0, json.dumps(TOK_JSON).encode())])


def gguf_str(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path: Path, use_q8: bool):
    kv = []

    def kv_u32(k, v): kv.append(gguf_str(k) + struct.pack("<II", 4, v))
    def kv_f32(k, v): kv.append(gguf_str(k) + struct.pack("<If", 6, v))
    def kv_s(k, v): kv.append(gguf_str(k) + struct.pack("<I", 8) + gguf_str(v))

    kv_s("general.architecture", "llama")
    kv_s("general.name", "wave2b-tiny")
    kv_u32("general.alignment", 32)
    kv_u32("llama.block_count", L)
    kv_u32("llama.embedding_length", H)
    kv_u32("llama.feed_forward_length", I)
    kv_u32("llama.attention.head_count", NH)
    kv_u32("llama.attention.head_count_kv", NKV)
    kv_u32("llama.context_length", CTX)
    kv_u32("llama.rope.dimension_count", HD)
    kv_f32("llama.rope.freq_base", 10000.0)
    kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-6)
    kv_s("tokenizer.ggml.model", "gpt2")
    kv.append(gguf_str("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, V) + b"".join(gguf_str(t) for t in TOKENS))

    infos, blobs, off = [], [], 0
    for n, a in W.items():
        cols, rows = shape_cols_rows(a)
        if use_q8 and a.ndim == 2:
            data, gt = q8_0_bytes(a), 8
        else:
            data, gt = a.tobytes(), 0
        dims = [cols] if a.ndim == 1 else [cols, rows]
        infos.append(gguf_str(n) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
                     + struct.pack("<IQ", gt, off))
        pad = (-len(data)) % 32
        blobs.append(data + b"\0" * pad)
        off += len(data) + pad
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv)) + b"".join(kv) + b"".join(infos)
    head += b"\0" * ((-len(head)) % 32)
    path.write_bytes(head + b"".join(blobs))


def write_safetensors(path: Path, names, dtype: str):
    hdr, blobs, off = {}, [], 0
    for n in names:
        a = W[n]
        data = a.tobytes() if dtype == "F32" else bf16_bytes(a)
        hdr[HF_NAME[n]] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [off, off + len(data)]}
        blobs.append(data)
        off += len(data)
    hj = json.dumps(hdr).encode()
    hj += b" " * ((-len(hj)) % 8)
    path.write_bytes(struct.pack("<Q", len(hj)) + hj + b"".join(blobs))


def write_hf_dir(d: Path, dtype: str, shards: int):
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({
        "model_type": "llama", "architectures": ["LlamaForCausalLM"], "num_hidden_layers": L, "hidden_size": H,
        "intermediate_size": I, "num_attention_heads": NH, "num_key_value_heads": NKV, "head_dim": HD,
        "vocab_size": V, "max_position_embeddings": CTX, "rope_theta": 10000.0, "rms_norm_eps": 1e-6}))
    (d / "tokenizer.json").write_text(json.dumps(TOK_JSON))
    names = list(W.keys())
    if shards == 1:
        write_safetensors(d / "model.safetensors", names, dtype)
        return
    half = len(names) // 2
    parts = [names[:half], names[half:]]
    wmap = {}
    for i, part in enumerate(parts):
        fn = f"model-{i + 1:05d}-of-{shards:05d}.safetensors"
        write_safetensors(d / fn, part, dtype)
        for n in part:
            wmap[HF_NAME[n]] = fn
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}))


def write_raw_dir(d: Path):
    d.mkdir(parents=True, exist_ok=True)
    ents = []
    for i, (n, a) in enumerate(W.items()):
        if i % 2 == 0:
            fn = f"t{i}.npy"
            np.save(d / fn, a)
        else:
            fn = f"t{i}.bin"
            (d / fn).write_bytes(a.tobytes())
        ents.append({"name": n, "file": fn, "dtype": "F32", "shape": list(a.shape)})
    (d / "manifest.json").write_text(json.dumps({
        "arch": "dense_llama", "n_layers": L, "hidden_size": H, "intermediate_size": I, "n_heads": NH,
        "n_kv_heads": NKV, "head_dim": HD, "vocab_size": V, "max_seq_len": CTX, "rope_dim": HD,
        "rope_theta": 10000.0, "rms_norm_eps": 1e-6, "tokenizer": "tok.json", "tensors": ents}))
    (d / "tok.json").write_text(json.dumps(TOK_JSON))


# ---------------------------------------------------------------- runtime
lib = ctypes.CDLL(str(LIB))
lib.lila_asi_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
lib.lila_asi_open.restype = ctypes.c_void_p
lib.lila_asi_close.argtypes = [ctypes.c_void_p]
lib.lila_asi_session_create.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t]
lib.lila_asi_session_create.restype = ctypes.c_void_p
lib.lila_asi_session_free.argtypes = [ctypes.c_void_p]
lib.lila_asi_eval_batch.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)]
lib.lila_asi_eval_token.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)]


def run_logits(path: Path) -> np.ndarray:
    err = ctypes.create_string_buffer(256)
    m = lib.lila_asi_open(str(path).encode(), err, 256)
    assert m, f"lila_asi_open({path.name}) failed: {err.value.decode()}"
    s = lib.lila_asi_session_create(m, CTX, 2, err, 256)
    assert s, f"session failed: {err.value.decode()}"
    out = (ctypes.c_float * V)()
    arr = (ctypes.c_int32 * len(PROMPT))(*PROMPT)
    assert lib.lila_asi_eval_batch(s, arr, len(PROMPT), 0, out) == 0
    assert lib.lila_asi_eval_token(s, 11, len(PROMPT), out) == 0
    res = np.ctypeslib.as_array(out).copy()
    lib.lila_asi_session_free(s)
    lib.lila_asi_close(m)
    assert np.all(np.isfinite(res)), f"non-finite logits in {path.name}"
    return res


peak_rss_kib = 0


def convert(src: Path, dst: Path, *extra: str) -> str:
    global peak_rss_kib
    r = subprocess.run([str(CONVERT), str(src), str(dst), *extra], capture_output=True, text=True)
    assert r.returncode == 0, f"asi-convert failed for {src}: {r.stderr}"
    peak_rss_kib = max(peak_rss_kib, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    return r.stdout.strip()


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def main() -> int:
    assert CONVERT.exists(), f"missing {CONVERT}"
    tmp = Path(tempfile.mkdtemp(prefix="wave2b_conv_"))
    try:
        print("[wave2b_convert] 1. --inspect on the real Qwen3.5 mmproj GGUF...")
        if REAL_GGUF.exists():
            r = subprocess.run([str(CONVERT), "--inspect", str(REAL_GGUF)], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
            for line in r.stdout.splitlines()[:8]:
                print("   " + line)
            assert "GGUF v3" in r.stdout or "GGUF v2" in r.stdout
            assert "Tensor count:" in r.stdout

        print("[wave2b_convert] 2. Building one tiny model in every format...")
        ref_path = tmp / "reference.asi"
        write_reference(ref_path)
        ref = run_logits(ref_path)
        write_gguf(tmp / "m_f32.gguf", use_q8=False)
        write_gguf(tmp / "m_q8.gguf", use_q8=True)
        write_hf_dir(tmp / "hf_single", "F32", 1)
        write_hf_dir(tmp / "hf_sharded", "F32", 2)
        write_hf_dir(tmp / "hf_bf16", "BF16", 1)
        write_raw_dir(tmp / "raw")

        cases = [
            ("GGUF v3 F32", tmp / "m_f32.gguf", [], 0.999999),
            ("GGUF v3 Q8_0", tmp / "m_q8.gguf", [], 0.999),
            ("Safetensors single F32", tmp / "hf_single", [], 0.999999),
            ("Safetensors 2-shard F32", tmp / "hf_sharded", [], 0.999999),
            ("Safetensors BF16", tmp / "hf_bf16", [], 0.999),
            ("Raw .npy/.bin manifest", tmp / "raw", [], 0.999999),
            ("Safetensors -> --requant f16", tmp / "hf_single", ["--requant", "f16"], 0.9999),
            ("Safetensors -> --requant q8_0", tmp / "hf_single", ["--requant", "q8_0"], 0.999),
            ("GGUF F32 -> --requant q4_repack", tmp / "m_f32.gguf", ["--requant", "q4_repack"], 0.95),
            ("Raw -> --requant q4_repack", tmp / "raw", ["--requant", "q4_repack"], 0.95),
        ]
        print("[wave2b_convert] 3. Convert -> open in liblila_asi.so -> run real inference -> compare to reference...")
        for i, (label, src, extra, min_cos) in enumerate(cases):
            out = tmp / f"out_{i}.asi"
            convert(src, out, *extra)
            lg = run_logits(out)
            c = cos(ref, lg)
            same_top1 = int(np.argmax(lg)) == int(np.argmax(ref))
            print(f"   {label:34s} -> {out.stat().st_size / 1024:7.1f} KiB  cos={c:.6f}  "
                  f"max_diff={np.abs(ref - lg).max():.3g}  top1_same={same_top1}")
            assert c >= min_cos, f"{label}: cosine {c:.6f} < {min_cos}"
        print(f"[wave2b_convert] 4. Peak converter RSS across all runs: {peak_rss_kib / 1024:.1f} MiB (limit 128 MiB)")
        assert peak_rss_kib < 128 * 1024
        print("ALL WAVE 2B CONVERTER TESTS PASSED.")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
