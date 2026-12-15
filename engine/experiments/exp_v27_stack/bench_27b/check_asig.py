import struct

for label, path in [
    ("0.8B", "/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen35_08b_v27_vm.asi"),
    ("27B",  "/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen38_27b_v27_r4.asi"),
]:
    with open(path, "rb") as f:
        hdr = f.read(64)
        magic, ver, arch, flags, n_sec, res, total_sz, sec_off = struct.unpack("<IIIIIIQQ", hdr[:40])
        f.seek(sec_off)
        secs = [struct.unpack("<IIQQQ", f.read(32)) for _ in range(n_sec)]
        for t, fl, off, sz, cs in secs:
            if t == 0x0f:
                f.seek(off)
                gh = f.read(64)
                mg, fv, ns, nn, nst, islot, oslot, f0, abi = struct.unpack("<8s8I", gh[:40])
                print(f"{label}: ASIG magic={mg} ver={fv} slots={ns} nodes={nn} states={nst}")
                shown = 0
                for i in range(nn):
                    nd = f.read(96)
                    op, nfl, *rest = struct.unpack("<II4i4i4i6i2f2I", nd)
                    if op == 7 and shown < 2:
                        print(f"  node {i}: DELTANET in={rest[0:4]} out={rest[4:8]} w={rest[8:12]} iparams={rest[12:18]} fparams={rest[18:20]}")
                        shown += 1
                    elif op == 9 and shown < 4:
                        print(f"  node {i}: KV_GQA in={rest[0:4]} out={rest[4:8]} w={rest[8:12]} iparams={rest[12:18]} fparams={rest[18:20]}")
                        shown += 1
