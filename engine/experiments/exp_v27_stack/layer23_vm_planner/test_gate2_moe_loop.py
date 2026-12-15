import math
import os
import random
import struct
import subprocess

# CRC-64 ECMA-182 matching asi_v2.c
POLY = 0x42F0E1EBA9EA3693
CRC_TABLE = []
for i in range(256):
    crc = i << 56
    for _ in range(8):
        if crc & (1 << 63):
            crc = ((crc << 1) ^ POLY) & 0xFFFFFFFFFFFFFFFF
        else:
            crc = (crc << 1) & 0xFFFFFFFFFFFFFFFF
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

def matvec(M, x):
    return [sum(r[j] * x[j] for j in range(len(x))) for r in M]

def main():
    rng = random.Random(42)
    H = 64
    INTER = 128
    V = 32
    N_EXP = 4
    TOP_K = 2
    TRIPS = 3
    EPS = 1e-6

    def rand_mat(rows, cols, scale):
        return [[rng.gauss(0.0, scale) for _ in range(cols)] for _ in range(rows)]

    def pack_f32(flat):
        return struct.pack(f"<{len(flat)}f", *flat)

    token_embd = rand_mat(V, H, 0.2)
    ffn_norm   = [1.0 + rng.gauss(0.0, 0.05) for _ in range(H)]
    router_w   = rand_mat(N_EXP, H, 0.3)
    gate_exps  = [rand_mat(INTER, H, 0.1) for _ in range(N_EXP)]
    up_exps    = [rand_mat(INTER, H, 0.1) for _ in range(N_EXP)]
    down_exps  = [rand_mat(H, INTER, 0.1) for _ in range(N_EXP)]
    out_norm   = [1.0 + rng.gauss(0.0, 0.05) for _ in range(H)]
    output_w   = rand_mat(V, H, 0.2)

    tensors = [
        ("token_embd.weight",          0, 1, H, V, pack_f32([v for r in token_embd for v in r])),
        ("blk.0.ffn_norm.weight",      0, 1, H, 1, pack_f32(ffn_norm)),
        ("blk.0.ffn_gate_inp.weight",  0, 1, H, N_EXP, pack_f32([v for r in router_w for v in r])),
        ("blk.0.ffn_gate_exps.weight", 0, 1, H, N_EXP * INTER, pack_f32([v for e in gate_exps for r in e for v in r])),
        ("blk.0.ffn_up_exps.weight",   0, 1, H, N_EXP * INTER, pack_f32([v for e in up_exps for r in e for v in r])),
        ("blk.0.ffn_down_exps.weight", 0, 1, INTER, N_EXP * H, pack_f32([v for e in down_exps for r in e for v in r])),
        ("output_norm.weight",         0, 1, H, 1, pack_f32(out_norm)),
        ("output.weight",              0, 1, H, V, pack_f32([v for r in output_w for v in r])),
    ]

    n_t = len(tensors)
    dir_size = 16 + n_t * 80
    data_start = align_up(dir_size, 64)
    w_entries = bytearray()
    w_data = bytearray()
    for name, qt, lf, s0, s1, raw in tensors:
        off = len(w_data)
        w_data.extend(raw)
        pad = align_up(len(w_data), 64) - len(w_data)
        w_data.extend(b"\x00" * pad)
        nb = name.encode("utf-8")[:39]
        nb = nb + b"\x00" * (40 - len(nb))
        w_entries.extend(struct.pack("<40sIIQQQQ", nb, qt, lf, s0, s1, off, len(raw)))
    w_hdr = struct.pack("<IIQ", n_t, 0, data_start)
    sec_weights = w_hdr + w_entries + b"\x00" * (data_start - dir_size) + w_data

    sec_cfg = struct.pack("<10I2f12I",
        0, 1, H, INTER, 2, 2, 32, V, 128, 32,
        10000.0, EPS,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    sec_tok = b"{}"

    SLOT_TOK, SLOT_X, SLOT_NORM, SLOT_PROJ, SLOT_RIDS, SLOT_RW, SLOT_LOGITS = 0, 1, 2, 3, 4, 5, 6
    nodes = [
        make_node(1, 0, (SLOT_TOK,-1,-1,-1), (SLOT_X,-1,-1,-1), (0,-1,-1,-1)),
        make_node(12, 0, (-1,-1,-1,-1), (-1,-1,-1,-1), (-1,-1,-1,-1), (TRIPS,0,0,0,0,0)),
        make_node(2, 0, (SLOT_X,-1,-1,-1), (SLOT_NORM,-1,-1,-1), (1,-1,-1,-1), (0,0,0,0,0,0), (EPS,0.0)),
        make_node(10, 0, (SLOT_NORM,-1,-1,-1), (SLOT_RIDS,SLOT_RW,-1,-1), (2,-1,-1,-1), (N_EXP,TOP_K,0,0,0,0)),
        make_node(11, 0, (SLOT_NORM,SLOT_RIDS,SLOT_RW,-1), (SLOT_PROJ,-1,-1,-1), (3,4,5,-1), (N_EXP,TOP_K,H,INTER,0,0)),
        make_node(4, 0, (SLOT_X,SLOT_PROJ,-1,-1), (SLOT_X,-1,-1,-1), (-1,-1,-1,-1), (H,0,0,0,0,0)),
        make_node(13, 0, (-1,-1,-1,-1), (-1,-1,-1,-1), (-1,-1,-1,-1), (1,0,0,0,0,0)),
        make_node(2, 0, (SLOT_X,-1,-1,-1), (SLOT_NORM,-1,-1,-1), (6,-1,-1,-1), (0,0,0,0,0,0), (EPS,0.0)),
        make_node(15, 0, (SLOT_NORM,-1,-1,-1), (SLOT_LOGITS,-1,-1,-1), (7,-1,-1,-1), (V,H,0,0,0,0)),
    ]
    gh = struct.pack("<8s8I6I", b"ASIG0002", 2, 7, len(nodes), 1, SLOT_TOK, SLOT_LOGITS, 0, 2, 0,0,0,0,0,0)
    sec_graph = gh + b"".join(nodes)

    sections = [
        (0x01, bytes(sec_cfg)),
        (0x02, bytes(sec_weights)),
        (0x04, bytes(sec_tok)),
        (0x0F, bytes(sec_graph)),
    ]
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
    asi_path = os.path.join(os.path.dirname(__file__), "gate2_loop_moe.asi")
    with open(asi_path, "wb") as f:
        f.write(file_hdr + sec_entries + sec_blobs)

    # FP32 Reference
    def rmsnorm(x, w):
        inv = 1.0 / math.sqrt(sum(v*v for v in x) / len(x) + EPS)
        return [x[i] * inv * w[i] for i in range(len(x))]

    def silu(v):
        return v / (1.0 + math.exp(-v))

    tok = 5
    x = list(token_embd[tok])
    for _ in range(TRIPS):
        xn = rmsnorm(x, ffn_norm)
        rlogits = matvec(router_w, xn)
        top_ids = sorted(range(N_EXP), key=lambda e: -rlogits[e])[:TOP_K]
        mx = max(rlogits[e] for e in top_ids)
        exps = [math.exp(rlogits[e] - mx) for e in top_ids]
        s_e = sum(exps)
        top_w = [v / s_e for v in exps]
        y = [0.0] * H
        for k in range(TOP_K):
            eid = top_ids[k]
            g = matvec(gate_exps[eid], xn)
            u = matvec(up_exps[eid], xn)
            h_act = [silu(g[i]) * u[i] for i in range(INTER)]
            eo = matvec(down_exps[eid], h_act)
            for i in range(H):
                y[i] += top_w[k] * eo[i]
        x = [x[i] + y[i] for i in range(H)]
    xn = rmsnorm(x, out_norm)
    ref_logits = matvec(output_w, xn)

    cli = os.path.join(os.path.dirname(__file__), "asi-v27-vm-cli")
    out = subprocess.check_output([cli, "--model", asi_path, "--tokens", str(tok), "--max-tokens", "1", "--threads", "1", "--dump-logits"], text=True)
    print(out.strip())
    vm_logits = None
    for line in out.splitlines():
        if line.startswith("LOGITS:"):
            vm_logits = [float(v) for v in line[7:].split(",")]
    assert vm_logits is not None and len(vm_logits) == V
    dot = sum(a * b for a, b in zip(ref_logits, vm_logits))
    na = math.sqrt(sum(a * a for a in ref_logits))
    nb = math.sqrt(sum(b * b for b in vm_logits))
    cos = dot / (na * nb)
    max_diff = max(abs(a - b) for a, b in zip(ref_logits, vm_logits))
    ref_top1 = max(range(V), key=lambda i: ref_logits[i])
    vm_top1 = max(range(V), key=lambda i: vm_logits[i])
    print(f"GATE 2: cos={cos:.8f}, max_abs_diff={max_diff:.6e}, ref_top1={ref_top1}, vm_top1={vm_top1}")
    assert cos >= 0.99999, f"Gate 2 cosine {cos} < 0.99999"
    print("GATE 2 PASS!")

if __name__ == "__main__":
    main()
