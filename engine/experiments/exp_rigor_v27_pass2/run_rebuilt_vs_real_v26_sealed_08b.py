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
base_m = "/home/ticketlabs/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi"
seal_m = "/tmp/v26_r4_sealed.asi"
prompt = "7734,264,2716,10597,11782,24228,1204,6235,20105,19505,958,14835,7960,11407,321,5138,9558,70504,310,13480,1496,49282,1301,61610,888,854,25,845,44408,20105,19505"
arms = {
    "v26_real": "/tmp/ab_v26_real",
    "rebuilt": "/tmp/ab_rebuilt",
}


def ensure_artifacts():
    if not os.path.exists(seal_m):
        r = subprocess.run(["python3", f"{eng}/asi/asi_sieve_seal.py", "--mode", "1bit1024", base_m, seal_m], check=True)
    for outp, libdir in [("/tmp/ab_v26_real", "/home/ticketlabs/workspaces/lila-asi/lib"), ("/tmp/ab_rebuilt", f"{eng}/asi")]:
        if not os.path.exists(outp):
            cmd = f"gcc -O3 -std=c11 -I {eng}/asi -I {eng}/runtime {p2}/prod_baseline/ab_harness.c {libdir}/liblila_asi.so -Wl,-rpath,{libdir} -o {outp} -lm"
            subprocess.run(cmd, shell=True, check=True)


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
        binp, "--model", seal_m, "--prompt-tokens", prompt,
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
    ensure_artifacts()
    prov = {
        "v26_real_liblila_asi_so": sha256("/home/ticketlabs/workspaces/lila-asi/lib/liblila_asi.so"),
        "rebuilt_liblila_asi_so": sha256(f"{eng}/asi/liblila_asi.so"),
        "sealed_model_sha256": sha256(seal_m),
        "loadavg_start": open("/proc/loadavg").read().strip(),
    }

    ttft_rounds = []
    for i in range(10):
        order = ["v26_real", "rebuilt"] if i % 2 == 0 else ["rebuilt", "v26_real"]
        row = {"round": i + 1, "order": order, "arms": {k: run_one(arms[k], 1) for k in order}}
        row["parity"] = row["arms"]["v26_real"]["parsed"].get("tokens") == row["arms"]["rebuilt"]["parsed"].get("tokens")
        ttft_rounds.append(row)
        v_w = row["arms"]["v26_real"]["wall_ms"]
        r_w = row["arms"]["rebuilt"]["wall_ms"]
        v_l = row["arms"]["v26_real"]["parsed"].get("load_s", 0.0) * 1000.0
        r_l = row["arms"]["rebuilt"]["parsed"].get("load_s", 0.0) * 1000.0
        print(f"TTFT R{i+1}: v26_real={v_w:.1f}ms(load={v_l:.1f}) rebuilt={r_w:.1f}ms(load={r_l:.1f}) parity={row['parity']}", flush=True)

    dec_rounds = []
    for i in range(10):
        order = ["v26_real", "rebuilt"] if i % 2 == 0 else ["rebuilt", "v26_real"]
        row = {"round": i + 1, "order": order, "arms": {k: run_one(arms[k], 64) for k in order}}
        row["parity"] = row["arms"]["v26_real"]["parsed"].get("tokens") == row["arms"]["rebuilt"]["parsed"].get("tokens")
        dec_rounds.append(row)
        v_t = row["arms"]["v26_real"]["parsed"].get("decode_tps", 0.0)
        r_t = row["arms"]["rebuilt"]["parsed"].get("decode_tps", 0.0)
        print(f"DEC  R{i+1}: v26_real={v_t:.3f} rebuilt={r_t:.3f} parity={row['parity']}", flush=True)

    v_ttft = [r["arms"]["v26_real"]["wall_ms"] for r in ttft_rounds]
    r_ttft = [r["arms"]["rebuilt"]["wall_ms"] for r in ttft_rounds]
    v_load = [r["arms"]["v26_real"]["parsed"]["load_s"] * 1000.0 for r in ttft_rounds]
    r_load = [r["arms"]["rebuilt"]["parsed"]["load_s"] * 1000.0 for r in ttft_rounds]
    v_dec = [r["arms"]["v26_real"]["parsed"]["decode_tps"] for r in dec_rounds]
    r_dec = [r["arms"]["rebuilt"]["parsed"]["decode_tps"] for r in dec_rounds]

    summary = {
        "ttft_wall_ms": {
            "v26_real": {"median": round(statistics.median(v_ttft), 3), "iqr": round(iqr(v_ttft), 3)},
            "rebuilt": {"median": round(statistics.median(r_ttft), 3), "iqr": round(iqr(r_ttft), 3)},
            "ratio_rebuilt_vs_v26_real": boot_ratio_ci(v_ttft, r_ttft),
            "parity_all": all(r["parity"] for r in ttft_rounds),
            "rc0_all": all(r["arms"][k]["rc"] == 0 for r in ttft_rounds for k in arms),
        },
        "load_ms": {
            "v26_real_median": round(statistics.median(v_load), 3),
            "rebuilt_median": round(statistics.median(r_load), 3),
        },
        "decode_tps": {
            "v26_real": {"median": round(statistics.median(v_dec), 6), "iqr": round(iqr(v_dec), 6)},
            "rebuilt": {"median": round(statistics.median(r_dec), 6), "iqr": round(iqr(r_dec), 6)},
            "ratio_rebuilt_vs_v26_real": boot_ratio_ci(v_dec, r_dec),
            "parity_all": all(r["parity"] for r in dec_rounds),
            "rc0_all": all(r["arms"][k]["rc"] == 0 for r in dec_rounds for k in arms),
        },
        "loadavg_end": open("/proc/loadavg").read().strip(),
    }
    out = {"provenance": prov, "ttft_rounds": ttft_rounds, "decode_rounds": dec_rounds, "summary": summary}
    os.makedirs(f"{p2}/logs", exist_ok=True)
    with open(f"{p2}/logs/rebuilt_vs_real_v26_sealed_08b.json", "w") as f:
        json.dump(out, f, indent=2)
    for p in [seal_m, "/tmp/ab_v26_real", "/tmp/ab_rebuilt"]:
        if os.path.exists(p):
            os.remove(p)
    print("SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
