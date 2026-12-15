#!/usr/bin/env bash
set -euo pipefail
cd /home/ticket/workspaces/lila/source/engine/experiments/e07_beyond_llama

echo "=== [1] Exact llama.cpp tuned results from tuning/search.json ==="
python3 - <<'PY'
import json
s = json.load(open("/home/ticket/workspaces/lila/source/engine/bench/build/tuning/search.json"))
print("selections keys:", list(s.get("selections", {}).keys()))
for k, v in s.get("selections", {}).items():
    print(f"  sel[{k}]:", v)
cfgs = s.get("configurations", {})
print("configurations type:", type(cfgs).__name__, "len:", len(cfgs))
if isinstance(cfgs, dict):
    k0 = next(iter(cfgs))
    print("sample cfg keys:", list(cfgs[k0].keys()))
    # Print top decode & prefill confirmed runs
    rows = []
    for cid, c in cfgs.items():
        lbl = c.get("label", cid)
        for st_name, st_val in c.items():
            if isinstance(st_val, list) and st_val and isinstance(st_val[0], dict) and "t1_dec" in st_val[0]:
                t1d = sorted(r["t1_dec"] for r in st_val)[len(st_val)//2]
                t2d = sorted(r["t2_dec"] for r in st_val)[len(st_val)//2]
                pf  = sorted(r["long_prefill_tps"] for r in st_val)[len(st_val)//2]
                ld  = sorted(r["load_s"] for r in st_val)[len(st_val)//2]*1000.0
                tt1 = sorted(r["t1_ttft"] for r in st_val)[len(st_val)//2]*1000.0
                rss = sorted(r["rss_mb"] for r in st_val)[len(st_val)//2]
                rows.append((st_name, len(st_val), lbl, ld, tt1, pf, t1d, t2d, rss))
    print(f"Found {len(rows)} stage summaries")
    print("Top 5 by t1_dec:")
    for r in sorted(rows, key=lambda x: -x[6])[:5]:
        print(f"  [{r[0]} n={r[1]}] {r[2]:52s} | load={r[3]:6.1f}ms ttft={r[4]:6.1f}ms pf939={r[5]:5.2f} dec1={r[6]:5.2f} dec2={r[7]:5.2f} rss={r[8]:.0f}")
    print("Top 5 by long_prefill_tps:")
    for r in sorted(rows, key=lambda x: -x[5])[:5]:
        print(f"  [{r[0]} n={r[1]}] {r[2]:52s} | load={r[3]:6.1f}ms ttft={r[4]:6.1f}ms pf939={r[5]:5.2f} dec1={r[6]:5.2f} dec2={r[7]:5.2f} rss={r[8]:.0f}")
PY

echo ""
echo "=== [2] Exp 3C: Multi-Token Speculative Verification Sweep (B=1..4, 4-bit Repack 4.25 bpw, 4T THP) ==="
gcc -O3 -march=native -mf16c -pthread exp3_spec_batch_gemv.c -o exp3_spec_batch_gemv -lm
./exp3_spec_batch_gemv

echo ""
echo "=== [3] Clean lila-asi-cli --bench across exact / balanced / fast (T=2) ==="
/home/ticket/workspaces/lila/source/engine/lila-asi-cli /home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi --bench -t 2 -n 32 --mode exact
/home/ticket/workspaces/lila/source/engine/lila-asi-cli /home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi --bench -t 2 -n 32 --mode balanced
/home/ticket/workspaces/lila/source/engine/lila-asi-cli /home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi --bench -t 2 -n 32 --mode fast
