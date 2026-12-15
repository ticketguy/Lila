import math
import os
import random
import struct
import subprocess

POLY = 0x42F0E1EBA9EA3693
CRC_TABLE = []
for i in range(256):
    crc = i << 56
    for _ in range(8):
        crc = ((crc << 1) ^ POLY) & 0xFFFFFFFFFFFFFFFF if (crc & (1 << 63)) else (crc << 1) & 0xFFFFFFFFFFFFFFFF
    CRC_TABLE.append(crc)

def crc64(data: bytes) -> int:
    c = 0
    for b in data:
        c = ((c << 8) ^ CRC_TABLE[((c >> 56) ^ b) & 0xFF]) & 0xFFFFFFFFFFFFFFFF
    return c

def align_up(x, a=4096):
    return (x + a - 1) // a * a

def make_node(op, flags=0, in_s=(-1,-1,-1,-1), out_s=(-1,-1,-1,-1), w_idx=(-1,-1,-1,-1), ip=(0,0,0,0,0,0), fp=(0.0,0.0)):
    return struct.pack("<II4i4i4i6i2f2I", op, flags, *in_s, *out_s, *w_idx, *ip, *fp, 0, 0)

def build_3loop_moe(path, H=256, INTER=256, V=64, N_EXP=4, TOP_K=2, TRIPS=3, N_COLD_LAYERS=8):
    rng = random.Random(123)
    EPS = 1e-6

    def pack_f32_rand(n, scale=0.05):
        return struct.pack(f"<{n}f", *[rng.gauss(0.0, scale) for _ in range(n)])

    tensors = [
        ("token_embd.weight",     0, 1, H, V, pack_f32_rand(V * H, 0.1)),
        ("blk.0.ffn_norm.weight", 0, 1, H, 1, struct.pack(f"<{H}f", *([1.0] * H))),
        ("blk.0.ffn_gate_inp.weight", 0, 1, H, N_EXP, pack_f32_rand(N_EXP * H, 0.2)),
        ("blk.0.ffn_gate_exps.weight", 0, 1, H, N_EXP * INTER, pack_f32_rand(N_EXP * INTER * H, 0.05)),
        ("blk.0.ffn_up_exps.weight",   0, 1, H, N_EXP * INTER, pack_f32_rand(N_EXP * INTER * H, 0.05)),
        ("blk.0.ffn_down_exps.weight", 0, 1, INTER, N_EXP * H, pack_f32_rand(N_EXP * H * INTER, 0.05)),
    ]
    # Add extra MoE layers so total weight > 22 MiB (triggers LARGER_THAN_RAM at --ram-budget-mb 24)
    for l in range(1, 1 + N_COLD_LAYERS):
        tensors.extend([
            (f"blk.{l}.ffn_norm.weight",      0, 1, H, 1, struct.pack(f"<{H}f", *([1.0] * H))),
            (f"blk.{l}.ffn_gate_inp.weight",  0, 1, H, N_EXP, pack_f32_rand(N_EXP * H, 0.2)),
            (f"blk.{l}.ffn_gate_exps.weight", 0, 1, H, N_EXP * INTER, pack_f32_rand(N_EXP * INTER * H, 0.05)),
            (f"blk.{l}.ffn_up_exps.weight",   0, 1, H, N_EXP * INTER, pack_f32_rand(N_EXP * INTER * H, 0.05)),
            (f"blk.{l}.ffn_down_exps.weight", 0, 1, INTER, N_EXP * H, pack_f32_rand(N_EXP * H * INTER, 0.05)),
        ])
    tensors.extend([
        ("output_norm.weight", 0, 1, H, 1, struct.pack(f"<{H}f", *([1.0] * H))),
        ("output.weight",      0, 1, H, V, pack_f32_rand(V * H, 0.1)),
    ])

    n_t = len(tensors)
    dir_size = 16 + n_t * 80
    data_start = align_up(dir_size, 4096)
    w_entries = bytearray()
    w_data = bytearray()
    for name, qt, lf, s0, s1, raw in tensors:
        off = len(w_data)
        w_data.extend(raw)
        pad = align_up(len(w_data), 4096) - len(w_data)
        w_data.extend(b"\x00" * pad)
        nb = name.encode("utf-8")[:39] + b"\x00" * max(0, 40 - len(name.encode("utf-8")[:39]))
        w_entries.extend(struct.pack("<40sIIQQQQ", nb, qt, lf, s0, s1, off, len(raw)))
    sec_weights = struct.pack("<IIQ", n_t, 0, data_start) + w_entries + b"\x00" * (data_start - dir_size) + w_data
    sec_cfg = struct.pack("<10I2f12I", 0, 1 + N_COLD_LAYERS, H, INTER, 2, 2, 32, V, 128, 32, 10000.0, EPS, *([0]*12))
    sec_tok = b"{}"

    SLOT_TOK, SLOT_X, SLOT_NORM, SLOT_PROJ, SLOT_RIDS, SLOT_RW, SLOT_LOGITS = 0, 1, 2, 3, 4, 5, 6
    nodes = [
        make_node(1, 0, (SLOT_TOK,-1,-1,-1), (SLOT_X,-1,-1,-1), (0,-1,-1,-1)),
        # 3-loop around blk.0 MoE (hot experts pinned in Quartz Runner)
        make_node(12, 0, (-1,-1,-1,-1), (-1,-1,-1,-1), (-1,-1,-1,-1), (TRIPS,0,0,0,0,0)),
        make_node(2, 0, (SLOT_X,-1,-1,-1), (SLOT_NORM,-1,-1,-1), (1,-1,-1,-1), (0,0,0,0,0,0), (EPS,0.0)),
        make_node(10, 0, (SLOT_NORM,-1,-1,-1), (SLOT_RIDS,SLOT_RW,-1,-1), (2,-1,-1,-1), (N_EXP,TOP_K,0,0,0,0)),
        make_node(11, 0, (SLOT_NORM,SLOT_RIDS,SLOT_RW,-1), (SLOT_PROJ,-1,-1,-1), (3,4,5,-1), (N_EXP,TOP_K,H,INTER,0,0)),
        make_node(4, 0, (SLOT_X,SLOT_PROJ,-1,-1), (SLOT_X,-1,-1,-1), (-1,-1,-1,-1), (H,0,0,0,0,0)),
        make_node(13, 0, (-1,-1,-1,-1), (-1,-1,-1,-1), (-1,-1,-1,-1), (1,0,0,0,0,0)),
    ]
    for l in range(1, 1 + N_COLD_LAYERS):
        base = 1 + l * 5
        nodes.extend([
            make_node(2, 0, (SLOT_X,-1,-1,-1), (SLOT_NORM,-1,-1,-1), (base,-1,-1,-1), (0,0,0,0,0,0), (EPS,0.0)),
            make_node(10, 0, (SLOT_NORM,-1,-1,-1), (SLOT_RIDS,SLOT_RW,-1,-1), (base+1,-1,-1,-1), (N_EXP,TOP_K,0,0,0,0)),
            make_node(11, 0, (SLOT_NORM,SLOT_RIDS,SLOT_RW,-1), (SLOT_PROJ,-1,-1,-1), (base+2,base+3,base+4,-1), (N_EXP,TOP_K,H,INTER,0,0)),
            make_node(4, 0, (SLOT_X,SLOT_PROJ,-1,-1), (SLOT_X,-1,-1,-1), (-1,-1,-1,-1), (H,0,0,0,0,0)),
        ])
    on_idx = 1 + (1 + N_COLD_LAYERS) * 5
    nodes.extend([
        make_node(2, 0, (SLOT_X,-1,-1,-1), (SLOT_NORM,-1,-1,-1), (on_idx,-1,-1,-1), (0,0,0,0,0,0), (EPS,0.0)),
        make_node(15, 0, (SLOT_NORM,-1,-1,-1), (SLOT_LOGITS,-1,-1,-1), (on_idx+1,-1,-1,-1), (V,H,0,0,0,0)),
    ])
    gh = struct.pack("<8s8I6I", b"ASIG0002", 2, 7, len(nodes), 1, SLOT_TOK, SLOT_LOGITS, 0, 2, 0,0,0,0,0,0)
    sec_graph = gh + b"".join(nodes)

    sections = [(0x01, bytes(sec_cfg)), (0x02, bytes(sec_weights)), (0x04, bytes(sec_tok)), (0x0F, bytes(sec_graph))]
    n_sec = len(sections)
    sec_tbl_off = 64
    cur_off = align_up(sec_tbl_off + n_sec * 32, 4096)
    sec_entries = bytearray()
    sec_blobs = bytearray(cur_off - (sec_tbl_off + n_sec * 32))
    for stype, sdata in sections:
        csum = crc64(sdata) if stype != 0x02 else 0
        sec_entries.extend(struct.pack("<IIQQQ", stype, 0, cur_off, len(sdata), csum))
        sec_blobs.extend(sdata)
        pad = align_up(len(sdata), 4096) - len(sdata)
        sec_blobs.extend(b"\x00" * pad)
        cur_off += len(sdata) + pad
    file_hdr = struct.pack("<IIIIIIQQ24s", 0x41534921, 2, 0, 0, n_sec, 0, cur_off, sec_tbl_off, b"\x00"*24)
    with open(path, "wb") as f:
        f.write(file_hdr + sec_entries + sec_blobs)

if __name__ == "__main__":
    p = "/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/bench_27b/moe_3loop_quartz.asi"
    build_3loop_moe(p)
    print(f"Built {p}: {os.path.getsize(p)/(1024*1024):.2f} MiB")
