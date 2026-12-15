import struct
import sys

QUANT_NAMES = {
    0: "F32",
    1: "FIGINT4",
    2: "Q4_K",
    3: "Q6_K",
    4: "F16",
    5: "Q8_0",
    12: "GGML_Q4_K",
    14: "GGML_Q6_K",
    100: "Q4_REPACK",
    101: "Q3_SPLITLUT",
}

def inspect_asi(path):
    print(f"=== {path} ===")
    with open(path, "rb") as f:
        hdr = f.read(64)
        magic, ver, arch_id, flags, n_sec, reserved, total_sz, sec_off = struct.unpack("<IIIIIIQQ", hdr[:40])
        print(f"magic={magic:#x} ver={ver} arch={arch_id} flags={flags:#x} n_sec={n_sec} total={total_sz}")
        f.seek(sec_off)
        secs = {}
        for _ in range(n_sec):
            stype, sflags, off, sz, csum = struct.unpack("<IIQQQ", f.read(32))
            secs[stype] = (sflags, off, sz)
            print(f"  sec {stype:#04x}: off={off} sz={sz} ({sz/1048576:.2f} MiB)")
        if 0x02 in secs:
            _, woff, wsz = secs[0x02]
            f.seek(woff)
            n_ten, wflags, data_off = struct.unpack("<IIQ", f.read(16))
            print(f"  WEIGHTS: n_tensors={n_ten} data_off={data_off}")
            by_qtype = {}
            samples = {}
            for _ in range(n_ten):
                raw = f.read(80)
                name = raw[:40].split(b"\x00", 1)[0].decode("utf-8", "replace")
                qt, lf, s0, s1, doff, dsz = struct.unpack("<IIQQQQ", raw[40:])
                qname = QUANT_NAMES.get(qt, f"QT_{qt}")
                key = (qname, lf)
                by_qtype[key] = by_qtype.get(key, [0, 0])
                by_qtype[key][0] += 1
                by_qtype[key][1] += dsz
                suffix = name.split(".")[-2] + "." + name.split(".")[-1] if "." in name else name
                if suffix not in samples:
                    samples[suffix] = (name, qname, lf, s0, s1, dsz)
            print("  Summary by (quant_type, layout_flags):")
            for (qn, lf), (cnt, tot) in sorted(by_qtype.items()):
                print(f"    {qn:12s} lf={lf:#x}: {cnt:3d} tensors, {tot/1048576:8.2f} MiB ({tot} B)")
            print("  Sample tensor per role:")
            for suf, (nm, qn, lf, s0, s1, dsz) in sorted(samples.items()):
                print(f"    {nm:35s} {qn:12s} lf={lf:#x} shape=({s0}, {s1}) bytes={dsz}")

for p in [
    "/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi",
    "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi",
]:
    inspect_asi(p)
