#!/usr/bin/env python3
"""
Probe 1: Empirical Shannon Entropy Floor on real Q4_0 (TinyLlama) & Q4_REPACK (Qwen3.5-0.8B) weights.
Measures exact nibble histogram, H(nibbles), scale overhead, theoretical lossless floor,
and practical zlib compression on 256-weight and 1024-weight tiles.
"""

import json
import math
import os
import struct
import zlib

OUT_DIR = "/home/ticketlabs/workspaces/lila/source/engine/experiments/exp_v28_probes"
TINY_GGUF = "/mnt/c/Workstation/AI-Models/Language/TinyLlama/tinyllama-1.1b-chat-v1.0.Q4_0.gguf"
ASI_08B = "/home/ticketlabs/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi"


def shannon_entropy(counts):
    tot = sum(counts)
    if tot == 0:
        return 0.0
    h = 0.0
    for c in counts:
        if c > 0:
            p = c / tot
            h -= p * math.log2(p)
    return h


def tile_zlib_bpw(nib_bytes, block_bytes, tile_weights, scale_bytes_per_block, weights_per_block):
    tile_blocks = max(1, tile_weights // weights_per_block)
    tile_nib_bytes = tile_blocks * (block_bytes - scale_bytes_per_block)
    raw_bytes = 0
    comp_bytes = 0
    n_tiles = min(2000, len(nib_bytes) // tile_nib_bytes)
    for i in range(n_tiles):
        chunk = nib_bytes[i * tile_nib_bytes : (i + 1) * tile_nib_bytes]
        raw_bytes += len(chunk) + tile_blocks * scale_bytes_per_block
        comp_bytes += len(zlib.compress(chunk, level=6)) + tile_blocks * scale_bytes_per_block
    return round((comp_bytes * 8.0) / (n_tiles * tile_blocks * weights_per_block), 4) if n_tiles > 0 else 0.0


def probe_gguf_q4_0(path, max_bytes=32 * 1024 * 1024):
    # Read GGUF v3 header & tensor info, sample Q4_0 (type=2) tensors
    def r_u32(f): return struct.unpack("<I", f.read(4))[0]
    def r_u64(f): return struct.unpack("<Q", f.read(8))[0]
    def r_str(f):
        n = r_u64(f)
        return f.read(n).decode("utf-8", "replace")

    def skip_val(f, t):
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if t in sizes:
            f.read(sizes[t])
        elif t == 8:
            r_str(f)
        elif t == 9:
            et = r_u32(f)
            cnt = r_u64(f)
            for _ in range(cnt):
                skip_val(f, et)

    counts = [0] * 16
    nib_buf = bytearray()
    n_blocks = 0
    with open(path, "rb") as f:
        magic, ver, n_tens, n_kv = struct.unpack("<IIQQ", f.read(24))
        assert magic == 0x46554747
        for _ in range(n_kv):
            _k = r_str(f)
            vt = r_u32(f)
            skip_val(f, vt)
        tinfos = []
        for _ in range(n_tens):
            name = r_str(f)
            nd = r_u32(f)
            dims = [r_u64(f) for _ in range(nd)]
            ttype = r_u32(f)
            off = r_u64(f)
            tinfos.append((name, dims, ttype, off))
        data_start = (f.tell() + 31) & ~31

        for name, dims, ttype, off in tinfos:
            if ttype != 2 or not name.startswith("blk."):
                continue
            elems = 1
            for d in dims:
                elems *= d
            nb = elems // 32
            nbytes = nb * 18
            f.seek(data_start + off)
            raw = f.read(nbytes)
            for b in range(nb):
                blk = raw[b * 18 : (b + 1) * 18]
                qs = blk[2:18]
                nib_buf.extend(qs)
                for byte in qs:
                    counts[byte & 0x0F] += 1
                    counts[byte >> 4] += 1
            n_blocks += nb
            if len(nib_buf) >= max_bytes:
                break

    h_nib = shannon_entropy(counts)
    raw_bpw = 4.50
    floor_bpw = h_nib + 0.50
    return {
        "model": os.path.basename(path),
        "format": "Q4_0 (18B/32w)",
        "sampled_weights": n_blocks * 32,
        "nibble_entropy_bpw": round(h_nib, 4),
        "scale_bpw": 0.50,
        "raw_bpw": raw_bpw,
        "theoretical_floor_bpw": round(floor_bpw, 4),
        "max_theoretical_savings_pct": round(100.0 * (1.0 - floor_bpw / raw_bpw), 2),
        "zlib_tile256_bpw": tile_zlib_bpw(nib_buf, 18, 256, 2, 32),
        "zlib_tile1024_bpw": tile_zlib_bpw(nib_buf, 18, 1024, 2, 32),
        "nibble_hist_pct": [round(100.0 * c / sum(counts), 2) for c in counts],
    }


def probe_asi_q4_k(path, max_bytes=32 * 1024 * 1024):
    counts = [0] * 16
    nib_buf = bytearray()
    n_blocks = 0
    with open(path, "rb") as f:
        hdr = f.read(64)
        _magic, _ver, _arch, _flags, n_sec, _res, _tot, tbl_off = struct.unpack("<6I2Q", hdr[:40])
        f.seek(tbl_off)
        w_off = None
        for _ in range(n_sec):
            st, _sf, soff, _ssz, _sc = struct.unpack("<2I3Q", f.read(32))
            if st == 0x02:
                w_off = soff
                break
        f.seek(w_off)
        n_t, _r, data_rel = struct.unpack("<2IQ", f.read(16))
        tentries = []
        for _ in range(n_t):
            raw = f.read(80)
            name = raw[:40].split(b"\x00", 1)[0].decode("utf-8", "replace")
            qt, _lf, s0, s1, doff, dsz = struct.unpack("<2I4Q", raw[40:80])
            tentries.append((name, qt, s0, s1, doff, dsz))
        w_base = w_off + data_rel
        for name, qt, s0, s1, doff, dsz in tentries:
            if qt != 12 or not name.startswith("blk."):
                continue
            f.seek(w_base + doff)
            raw = f.read(dsz)
            nb = dsz // 144
            for b in range(nb):
                blk = raw[b * 144 : (b + 1) * 144]
                qs = blk[16:144]
                nib_buf.extend(qs)
                for byte in qs:
                    counts[byte & 0x0F] += 1
                    counts[byte >> 4] += 1
            n_blocks += nb
            if len(nib_buf) >= max_bytes:
                break

    h_nib = shannon_entropy(counts)
    raw_bpw = 4.50
    floor_bpw = h_nib + 0.50
    return {
        "model": os.path.basename(path),
        "format": "Q4_K (144B/256w)",
        "sampled_weights": n_blocks * 256,
        "nibble_entropy_bpw": round(h_nib, 4),
        "scale_bpw": 0.50,
        "raw_bpw": raw_bpw,
        "theoretical_floor_bpw": round(floor_bpw, 4),
        "max_theoretical_savings_pct": round(100.0 * (1.0 - floor_bpw / raw_bpw), 2),
        "zlib_tile256_bpw": tile_zlib_bpw(nib_buf, 144, 256, 16, 256),
        "zlib_tile1024_bpw": tile_zlib_bpw(nib_buf, 144, 1024, 16, 256),
        "nibble_hist_pct": [round(100.0 * c / sum(counts), 2) for c in counts],
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    res = {
        "tinyllama_q4_0": probe_gguf_q4_0(TINY_GGUF),
        "qwen35_08b_q4_k": probe_asi_q4_k(ASI_08B),
    }
    with open(f"{OUT_DIR}/probe1_entropy.json", "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
