import struct

path = "/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen38_27b_v27_r4.asi"
with open(path, "rb") as f:
    hdr = f.read(64)
    magic, ver, arch, flags, n_sec, res, total_sz, sec_off = struct.unpack("<IIIIIIQQ", hdr[:40])
    f.seek(sec_off)
    secs = [struct.unpack("<IIQQQ", f.read(32)) for _ in range(n_sec)]
    w_sec = [s for s in secs if s[0] == 2][0]
    f.seek(w_sec[2])
    n_t, wf, doff = struct.unpack("<IIQ", f.read(16))
    t_names = []
    for _ in range(n_t):
        te = f.read(80)
        name = te[:40].split(b"\x00", 1)[0].decode()
        qt, lf, s0, s1, _, _ = struct.unpack("<IIQQQQ", te[40:80])
        t_names.append((name, qt, lf, s0, s1))
        if "blk.0." in name or "blk.3." in name:
            print(f"TENSOR {name:32s} qt={qt:3d} lf={lf} shape=[{s0},{s1}]")

    g_sec = [s for s in secs if s[0] == 0x0f][0]
    f.seek(g_sec[2])
    gh = f.read(64)
    mg, fv, ns, nn, nst, islot, oslot, f0, abi = struct.unpack("<8s8I", gh[:40])
    for i in range(nn):
        nd = f.read(96)
        op, nfl, *rest = struct.unpack("<II4i4i4i6i2f2I", nd)
        if i < 10 or (27 <= i <= 38) or i >= nn - 3:
            wn = [t_names[w][0] if 0 <= w < len(t_names) else str(w) for w in rest[8:12]]
            print(f"node {i:3d}: op={op:2d} fl=0x{nfl:x} in={rest[0:4]} out={rest[4:8]} w={rest[8:12]}({wn}) ip={rest[12:18]} fp={rest[18:20]}")
