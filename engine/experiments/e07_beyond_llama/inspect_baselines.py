import json, struct

with open("/home/ticket/workspaces/lila/source/engine/bench/build/tuning/search.json") as f:
    s = json.load(f)
print("=== tuning/search.json keys ===", list(s.keys()))
for k in ("selected", "finalists", "confirmations"):
    if k in s:
        print(f"key {k}: type={type(s[k]).__name__}, len={len(s[k])}")

# Find fastest decode and prefill rates in search.json
def walk_runs(obj, out):
    if isinstance(obj, dict):
        if "confirmed_durations_s" in obj or "durations_s" in obj or "turn1_decode_tps" in obj or "long_prefill_tps" in obj:
            out.append(obj)
        for v in obj.values():
            walk_runs(v, out)
    elif isinstance(obj, list):
        for v in obj:
            walk_runs(v, out)

runs = []
walk_runs(s, runs)
print(f"Found {len(runs)} run records in search.json")
for r in runs[:5]:
    print("  sample keys:", list(r.keys())[:12])

with open("/home/ticket/workspaces/lila/source/paper/baselines/broadwell_native_cpp_default_n15_2026-11-16.json") as f:
    b = json.load(f)
print("\n=== broadwell_native_cpp_default_n15 summary ===")
print(json.dumps(b.get("summary", {}), indent=2))
if "pairs" in b and len(b["pairs"]) > 0:
    print("sample pair[0] keys:", list(b["pairs"][0].keys()))
    for eng in ("asi", "llama"):
        if eng in b["pairs"][0]:
            print(f"  pair[0][{eng}]:", {k: v for k, v in b["pairs"][0][eng].items() if not isinstance(v, (list, dict))})

path = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi"
with open(path, "rb") as f:
    hdr = f.read(64)
    magic, ver, arch, flags, n_sec, res, total_sz, sec_off = struct.unpack("<IIIIIIQQ", hdr[:40])
    f.seek(sec_off)
    w_off = w_sz = 0
    for _ in range(n_sec):
        st, sf, so, ss, sc = struct.unpack("<IIQQQ", f.read(32))
        if st == 2:
            w_off, w_sz = so, ss
    f.seek(w_off)
    n_t, w_flags, data_off = struct.unpack("<IIQ", f.read(16))
    by_quant = {}
    by_cat = {}
    qnames = {0:"F32", 1:"FIGINT4", 2:"Q4_K", 3:"Q6_K", 4:"F16", 5:"Q8_0"}
    tensors = []
    body_bytes = 0
    embd_bytes = 0
    lm_head_bytes = 0
    ffn_gate_up_bytes = 0
    ffn_down_bytes = 0
    attn_bytes = 0
    ssm_bytes = 0
    for _ in range(n_t):
        raw = f.read(80)
        name = raw[:40].split(b'\0', 1)[0].decode()
        qt, lf, s0, s1, do, ds = struct.unpack("<IIQQQQ", raw[40:])
        qn = qnames.get(qt, str(qt))
        by_quant[qn] = by_quant.get(qn, 0) + ds
        if "token_embd" in name:
            embd_bytes += ds
            cat = "token_embd"
        elif "output.weight" in name:
            lm_head_bytes += ds
            cat = "output.weight"
        elif "ffn_down" in name:
            ffn_down_bytes += ds
            body_bytes += ds
            cat = "ffn_down"
        elif "ffn_" in name:
            ffn_gate_up_bytes += ds
            body_bytes += ds
            cat = "ffn_gate_up"
        elif "ssm_" in name:
            ssm_bytes += ds
            body_bytes += ds
            cat = "ssm"
        elif "attn_" in name:
            attn_bytes += ds
            body_bytes += ds
            cat = "attn"
        else:
            body_bytes += ds
            cat = "other"
        by_cat[cat] = by_cat.get(cat, 0) + ds
        tensors.append((name, qn, lf, s0, s1, ds))

print(f"\n=== lila_qwen35_08b_trained.asi: {n_t} tensors, total weights={sum(by_quant.values())/1048576:.2f} MiB ===")
print("By quant:", {k: f"{v/1048576:.2f} MiB" for k, v in sorted(by_quant.items(), key=lambda x:-x[1])})
print("By category:", {k: f"{v/1048576:.2f} MiB" for k, v in sorted(by_cat.items(), key=lambda x:-x[1])})
print(f"Body (non-embd, non-output): {body_bytes/1048576:.2f} MiB | embd: {embd_bytes/1048576:.2f} MiB | output: {lm_head_bytes/1048576:.2f} MiB")
print("Non-block, blk.0 (DeltaNet), blk.3 (Full Attn) tensors:")
for t in tensors:
    if t[0].startswith("blk.0.") or t[0].startswith("blk.3.") or not t[0].startswith("blk."):
        print(f"  {t[0]:32s} {t[1]:5s} lf={t[2]} shape=({t[3]},{t[4]}) {t[5]/1048576:.3f} MiB")
