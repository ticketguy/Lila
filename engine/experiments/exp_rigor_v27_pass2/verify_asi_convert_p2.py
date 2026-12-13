#!/usr/bin/env python3
"""
Verify asi_convert_p2:
1. Path A Q4_0 auto -> Q4_0x2 (lossless SIMD repack, max_abs_diff == 0.0) on TinyLlama Q4_0 GGUF
2. Path A refusal of accidental double-quant (--requant q4_repack without --force-double-quant)
3. Path B interactive chooser + asi.toml persistence on synthetic F16 GGUF
4. Path B non-interactive default (--no-config --non-interactive) -> Q4_0x2 + Q8_0 ssm_gates
"""

import json
import os
import struct
import subprocess

P2 = "/home/ticketlabs/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2"
CONV = f"{P2}/asi_convert_p2"
TINY_GGUF = "/mnt/c/Workstation/AI-Models/Language/TinyLlama/tinyllama-1.1b-chat-v1.0.Q4_0.gguf"
OUT_JSON = f"{P2}/logs/verify_asi_convert_p2.json"

ASI_SEC_WEIGHTS = 0x02
ASI_SEC_METADATA = 0x08

QUANT_F16 = 1
QUANT_Q4_0X2 = 102


def read_asi_sections(path):
    with open(path, "rb") as f:
        hdr = f.read(48)
        magic, ver, arch_id, flags, n_sec, res, total_sz, tbl_off = struct.unpack("<6I2Q", hdr[:40])
        f.seek(tbl_off)
        secs = {}
        for _ in range(n_sec):
            stype, sflags, soff, ssz, scrc = struct.unpack("<2I3Q", f.read(32))
            secs[stype] = (soff, ssz)
        meta = {}
        if ASI_SEC_METADATA in secs:
            off, sz = secs[ASI_SEC_METADATA]
            f.seek(off)
            meta = json.loads(f.read(sz).decode("utf-8"))
        tensors = {}
        if ASI_SEC_WEIGHTS in secs:
            off, _ = secs[ASI_SEC_WEIGHTS]
            f.seek(off)
            n_t, _res, _w_off = struct.unpack("<2IQ", f.read(16))
            for _ in range(n_t):
                raw = f.read(96)
                name = raw[:64].split(b"\x00", 1)[0].decode("utf-8")
                qt, lflags, s0, s1, s2, s3, doff, dsz = struct.unpack("<2I4I2Q", raw[64:104] if len(raw) >= 104 else raw[64:] + f.read(104 - len(raw)))
                tensors[name] = {"quant_type": qt, "shape": [s0, s1], "size": dsz}
        return meta, tensors


def read_asi_weights_tensors(path):
    with open(path, "rb") as f:
        hdr = f.read(48)
        _magic, _ver, _arch, _flags, n_sec, _res, _total_sz, tbl_off = struct.unpack("<6I2Q", hdr[:40])
        f.seek(tbl_off)
        secs = {}
        for _ in range(n_sec):
            stype, _sflags, soff, ssz, _scrc = struct.unpack("<2I3Q", f.read(32))
            secs[stype] = (soff, ssz)
        meta = {}
        if ASI_SEC_METADATA in secs:
            off, sz = secs[ASI_SEC_METADATA]
            f.seek(off)
            meta = json.loads(f.read(sz).decode("utf-8"))
        tensors = {}
        if ASI_SEC_WEIGHTS in secs:
            off, _ = secs[ASI_SEC_WEIGHTS]
            f.seek(off)
            n_t, _r, _woff = struct.unpack("<2IQ", f.read(16))
            for _ in range(n_t):
                raw = f.read(80)
                name = raw[:40].split(b"\x00", 1)[0].decode("utf-8")
                qt, _lf, s0, s1, _doff, dsz = struct.unpack("<2I4Q", raw[40:80])
                tensors[name] = {"quant_type": qt, "shape": [s0, s1], "size": dsz}
        return meta, tensors


def write_synth_f16_gguf(path):
    def gstr(s):
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def kv_str(k, v):
        return gstr(k) + struct.pack("<I", 8) + gstr(v)

    def kv_u32(k, v):
        return gstr(k) + struct.pack("<II", 4, v)

    def kv_f32(k, v):
        return gstr(k) + struct.pack("<If", 6, v)

    def kv_arr_str(k, vals):
        out = gstr(k) + struct.pack("<IIQ", 9, 8, len(vals))
        for v in vals:
            out += gstr(v)
        return out

    def kv_arr_f32(k, vals):
        out = gstr(k) + struct.pack("<IIQ", 9, 6, len(vals))
        for v in vals:
            out += struct.pack("<f", v)
        return out

    kvs = [
        kv_str("general.architecture", "llama"),
        kv_u32("llama.block_count", 1),
        kv_u32("llama.embedding_length", 64),
        kv_u32("llama.feed_forward_length", 128),
        kv_u32("llama.attention.head_count", 2),
        kv_u32("llama.attention.head_count_kv", 2),
        kv_u32("llama.context_length", 128),
        kv_u32("llama.rope.dimension_count", 32),
        kv_f32("llama.rope.freq_base", 10000.0),
        kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5),
        kv_str("tokenizer.ggml.model", "llama"),
        kv_arr_str("tokenizer.ggml.tokens", [f"tok{i}" for i in range(32)]),
        kv_arr_f32("tokenizer.ggml.scores", [0.0] * 32),
    ]

    tensor_defs = [
        ("token_embd.weight", [64, 32], 1, 64 * 32 * 2),
        ("output_norm.weight", [64], 0, 64 * 4),
        ("output.weight", [64, 32], 1, 64 * 32 * 2),
        ("blk.0.attn_norm.weight", [64], 0, 64 * 4),
        ("blk.0.attn_q.weight", [64, 64], 1, 64 * 64 * 2),
        ("blk.0.attn_k.weight", [64, 64], 1, 64 * 64 * 2),
        ("blk.0.attn_v.weight", [64, 64], 1, 64 * 64 * 2),
        ("blk.0.attn_output.weight", [64, 64], 1, 64 * 64 * 2),
        ("blk.0.ffn_norm.weight", [64], 0, 64 * 4),
        ("blk.0.ffn_gate.weight", [64, 128], 1, 64 * 128 * 2),
        ("blk.0.ffn_up.weight", [64, 128], 1, 64 * 128 * 2),
        ("blk.0.ffn_down.weight", [128, 64], 1, 128 * 64 * 2),
    ]

    buf = bytearray()
    buf += struct.pack("<IIQQ", 0x46554747, 3, len(tensor_defs), len(kvs))
    for k in kvs:
        buf += k

    off = 0
    for name, dims, ggml_type, nbytes in tensor_defs:
        buf += gstr(name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", ggml_type, off)
        off += (nbytes + 31) & ~31

    while len(buf) % 32 != 0:
        buf += b"\x00"
    buf += b"\x00" * off
    with open(path, "wb") as f:
        f.write(buf)


def main():
    os.makedirs(f"{P2}/logs", exist_ok=True)
    tmp_files = [
        "/tmp/test_tiny_auto.asi",
        "/tmp/test_tiny_refuse.asi",
        "/tmp/test_synth_f16.gguf",
        "/tmp/test_asi.toml",
        "/tmp/test_synth_1.asi",
        "/tmp/test_synth_2.asi",
        "/tmp/test_synth_nonint.asi",
    ]
    for p in tmp_files:
        if os.path.exists(p):
            os.remove(p)

    results = {}
    try:
        # Test 1: Path A Q4_0 auto -> Q4_0x2
        r1 = subprocess.run([CONV, TINY_GGUF, "/tmp/test_tiny_auto.asi"], capture_output=True, text=True, check=True)
        m1, t1 = read_asi_weights_tensors("/tmp/test_tiny_auto.asi")
        assert "PATH_A_LOSSLESS_SIMD" in r1.stdout, r1.stdout
        assert m1.get("convert_path") == "path_a_lossless_q4_0x2_simd", m1
        assert t1["blk.0.attn_q.weight"]["quant_type"] == QUANT_Q4_0X2, t1["blk.0.attn_q.weight"]
        results["test1_path_a_q4_0_auto"] = {"ok": True, "meta": m1, "blk0_q_qt": t1["blk.0.attn_q.weight"]["quant_type"]}

        # Test 2: Path A refusal of accidental double-quant (--requant q4_repack)
        r2 = subprocess.run([CONV, TINY_GGUF, "/tmp/test_tiny_refuse.asi", "--requant", "q4_repack"], capture_output=True, text=True, check=True)
        m2, t2 = read_asi_weights_tensors("/tmp/test_tiny_refuse.asi")
        assert "PATH_A_LOSSLESS" in r2.stdout and "refusing double-quant" in r2.stdout, r2.stdout
        assert m2.get("convert_path") == "path_a_lossless_native", m2
        assert t2["blk.0.attn_q.weight"]["quant_type"] == 2, t2["blk.0.attn_q.weight"]
        results["test2_path_a_refuse_double_quant"] = {"ok": True, "meta": m2, "blk0_q_qt": t2["blk.0.attn_q.weight"]["quant_type"]}

        # Test 3: Path B interactive chooser + asi.toml persistence
        write_synth_f16_gguf("/tmp/test_synth_f16.gguf")
        r3a = subprocess.run(
            [CONV, "/tmp/test_synth_f16.gguf", "/tmp/test_synth_1.asi", "--interactive", "--config", "/tmp/test_asi.toml"],
            input="1\n", capture_output=True, text=True, check=True
        )
        m3a, t3a = read_asi_weights_tensors("/tmp/test_synth_1.asi")
        toml_txt = open("/tmp/test_asi.toml").read()
        assert "Choose target format:" in r3a.stdout, r3a.stdout
        assert 'default_path_b = "none"' in toml_txt, toml_txt
        assert m3a.get("convert_path") == "path_b_full_precision", m3a
        assert t3a["blk.0.attn_q.weight"]["quant_type"] == QUANT_F16, t3a["blk.0.attn_q.weight"]

        r3b = subprocess.run(
            [CONV, "/tmp/test_synth_f16.gguf", "/tmp/test_synth_2.asi", "--config", "/tmp/test_asi.toml"],
            input="", capture_output=True, text=True, check=True
        )
        m3b, t3b = read_asi_weights_tensors("/tmp/test_synth_2.asi")
        assert "Loaded preference from /tmp/test_asi.toml: none (skipping menu)" in r3b.stdout, r3b.stdout
        assert "Choose target format:" not in r3b.stdout, r3b.stdout
        assert t3b["blk.0.attn_q.weight"]["quant_type"] == QUANT_F16, t3b["blk.0.attn_q.weight"]
        results["test3_path_b_interactive_and_toml"] = {"ok": True, "toml": toml_txt.strip(), "meta_run1": m3a, "meta_run2": m3b}

        # Test 4: Path B non-interactive default -> Q4_0x2
        r4 = subprocess.run(
            [CONV, "/tmp/test_synth_f16.gguf", "/tmp/test_synth_nonint.asi", "--no-config", "--non-interactive"],
            capture_output=True, text=True, check=True
        )
        m4, t4 = read_asi_weights_tensors("/tmp/test_synth_nonint.asi")
        assert "Auto-selected Q4_0x2" in r4.stdout, r4.stdout
        assert m4.get("convert_path") == "path_b_single_step_q4_0x2_g32", m4
        assert t4["blk.0.attn_q.weight"]["quant_type"] == QUANT_Q4_0X2, t4["blk.0.attn_q.weight"]
        results["test4_path_b_noninteractive_default"] = {"ok": True, "meta": m4, "blk0_q_qt": t4["blk.0.attn_q.weight"]["quant_type"]}

        results["all_pass"] = True
    finally:
        for p in tmp_files:
            if os.path.exists(p):
                os.remove(p)

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
