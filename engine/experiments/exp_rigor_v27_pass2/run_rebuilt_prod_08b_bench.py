import hashlib
import json
import os
import random
import re
import statistics
import subprocess
import time

eng = "/home/ticketlabs/workspaces/lila/source/engine"
p2 = eng + "/experiments/exp_rigor_v27_pass2"
model = "/home/ticketlabs/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi"
prompt = "7734,264,2716,10597,11782,24228,1204,6235,20105,19505,958,14835,7960,11407,321,5138,9558,70504,310,13480,1496,49282,1301,61610,888,854,25,845,44408,20105,19505"
arms = {
    "prod_v26": f"{p2}/prod_baseline/ab_harness_prod",
    "rebuilt_prod": "/tmp/ab_harness_rebuilt",
}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def parse_res(s):
    d = {}
    for m in re.finditer(r"([a-zA-Z0-9_]+)=([^\s]+)", s):
        k, v = m.group(1), m.group(2)
        if k == "tokens":
            d[k] = v
        else:
            try:
                d[k] = float(v)
            except ValueError:
                d[k] = v
    return d


def run_one(binp, n_gen):
    cmd = [
        "systemd-run", "--user", "--scope", "--quiet",
        "-p", "MemoryMax=2G", "-p", "MemorySwapMax=0",
        "taskset", "-c", "0,2",
        binp, "--model", model, "--prompt-tokens", prompt,
        "--threads", "2", "--n-gen", str(n_gen), "--print-tokens",
    ]
    t0 = time.monotonic()
    r = subprocess.run(cmd, capture_output=True, text=True)
    wall_ms = (time.monotonic() - t0) * 1000.0
    parsed = parse_res(r.stdout)
    return {
        "rc": r.returncode,
        "wall_ms": round(wall_ms, 3),
        "parsed": parsed,
        "stderr": r.stderr.strip()[-200:],
    }


def iqr(xs):
    s = sorted(xs)
    n = len(s)
    return statistics.median(s[n // 2:]) - statistics.median(s[:(n + 1) // 2])


def boot_ratio_ci(a_vals, b_vals, n_boot=10000):
    rng = random.Random(42)
    ratios = [b / a for a, b in zip(a_vals, b_vals)]
    n = len(ratios)
    meds = []
    for _ in range(n_boot):
        samp = [ratios[rng.randrange(n)] for _ in range(n)]
        meds.append(statistics.median(samp))
    meds.sort()
    return {
        "paired_median_ratio": round(statistics.median(ratios), 6),
        "ci95_lo": round(meds[int(0.025 * n_boot)], 6),
        "ci95_hi": round(meds[int(0.975 * n_boot)], 6),
    }


def main():
    prov = {
        "liblila_asi_prod_so": sha256(f"{p2}/prod_baseline/liblila_asi_prod.so"),
        "rebuilt_liblila_asi_so": sha256(f"{eng}/asi/liblila_asi.so"),
        "model_sha256": sha256(model),
        "loadavg_start": open("/proc/loadavg").read().strip(),
    }

    ttft_rounds = []
    for i in range(10):
        order = ["prod_v26", "rebuilt_prod"] if i % 2 == 0 else ["rebuilt_prod", "prod_v26"]
        row = {"round": i + 1, "order": order, "arms": {k: run_one(arms[k], 1) for k in order}}
        row["parity"] = row["arms"]["prod_v26"]["parsed"].get("tokens") == row["arms"]["rebuilt_prod"]["parsed"].get("tokens")
        ttft_rounds.append(row)
        p_w = row["arms"]["prod_v26"]["wall_ms"]
        r_w = row["arms"]["rebuilt_prod"]["wall_ms"]
        print(f"TTFT R{i+1}: prod={p_w:.1f}ms rebuilt={r_w:.1f}ms parity={row['parity']}", flush=True)

    dec_rounds = []
    for i in range(10):
        order = ["prod_v26", "rebuilt_prod"] if i % 2 == 0 else ["rebuilt_prod", "prod_v26"]
        row = {"round": i + 1, "order": order, "arms": {k: run_one(arms[k], 64) for k in order}}
        row["parity"] = row["arms"]["prod_v26"]["parsed"].get("tokens") == row["arms"]["rebuilt_prod"]["parsed"].get("tokens")
        dec_rounds.append(row)
        p_t = row["arms"]["prod_v26"]["parsed"].get("decode_tps", 0.0)
        r_t = row["arms"]["rebuilt_prod"]["parsed"].get("decode_tps", 0.0)
        print(f"DEC  R{i+1}: prod={p_t:.3f} rebuilt={r_t:.3f} parity={row['parity']}", flush=True)

    p_ttft = [r["arms"]["prod_v26"]["wall_ms"] for r in ttft_rounds]
    r_ttft = [r["arms"]["rebuilt_prod"]["wall_ms"] for r in ttft_rounds]
    p_dec = [r["arms"]["prod_v26"]["parsed"]["decode_tps"] for r in dec_rounds]
    r_dec = [r["arms"]["rebuilt_prod"]["parsed"]["decode_tps"] for r in dec_rounds]

    summary = {
        "ttft_wall_ms": {
            "prod_v26": {"median": round(statistics.median(p_ttft), 3), "iqr": round(iqr(p_ttft), 3)},
            "rebuilt_prod": {"median": round(statistics.median(r_ttft), 3), "iqr": round(iqr(r_ttft), 3)},
            "ratio_rebuilt_vs_prod": boot_ratio_ci(p_ttft, r_ttft),
            "parity_all": all(r["parity"] for r in ttft_rounds),
            "rc0_all": all(r["arms"][k]["rc"] == 0 for r in ttft_rounds for k in arms),
        },
        "decode_tps": {
            "prod_v26": {"median": round(statistics.median(p_dec), 6), "iqr": round(iqr(p_dec), 6)},
            "rebuilt_prod": {"median": round(statistics.median(r_dec), 6), "iqr": round(iqr(r_dec), 6)},
            "ratio_rebuilt_vs_prod": boot_ratio_ci(p_dec, r_dec),
            "parity_all": all(r["parity"] for r in dec_rounds),
            "rc0_all": all(r["arms"][k]["rc"] == 0 for r in dec_rounds for k in arms),
        },
        "loadavg_end": open("/proc/loadavg").read().strip(),
    }
    out = {"provenance": prov, "ttft_rounds": ttft_rounds, "decode_rounds": dec_rounds, "summary": summary}
    os.makedirs(f"{p2}/logs", exist_ok=True)
    with open(f"{p2}/logs/rebuilt_prod_08b_bench.json", "w") as f:
        json.dump(out, f, indent=2)
    if os.path.exists("/tmp/ab_harness_rebuilt"):
        os.remove("/tmp/ab_harness_rebuilt")
    print("SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
