import struct, sys

path = sys.argv[1]
with open(path, "rb") as f:
    hdr = f.read(64)
    magic, ver, arch, flags, n_sec, res, total_sz, sec_off = struct.unpack("<IIIIIIQQ", hdr[:40])
    f.seek(sec_off)
    secs = [struct.unpack("<IIQQQ", f.read(32)) for _ in range(n_sec)]
    w = [s for s in secs if s[0] == 2][0]
    f.seek(w[2])
    n_t, wflags, d_off = struct.unpack("<IIQ", f.read(16))
    for i in range(min(30, n_t)):
        te = f.read(80)
        name = te[:40].split(b"\x00", 1)[0].decode()
        qt, lf, s0, s1, doff, dsz = struct.unpack("<IIQQQQ", te[40:80])
        print(f"{i:3d} {name:36s} qt={qt:3d} lf={lf} shape=[{s0},{s1}] sz={dsz}")
    f.seek(w[2] + 16 + (n_t - 5) * 80)
    print("--- last 5 ---")
    for i in range(max(0, n_t - 5), n_t):
        te = f.read(80)
        name = te[:40].split(b"\x00", 1)[0].decode()
        qt, lf, s0, s1, doff, dsz = struct.unpack("<IIQQQQ", te[40:80])
        print(f"{i:3d} {name:36s} qt={qt:3d} lf={lf} shape=[{s0},{s1}] sz={dsz}")
