#!/usr/bin/env python3
import fcntl
import json
import math
import os
import re
import statistics
import subprocess
import time

V27D = "/home/ticket/workspaces/lila/source/engine/experiments/v27_candidate_ab"
P2D  = "/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2"
FDIR = f"{P2D}/fix_08b"

H_V26 = f"{V27D}/build/ab_harness_v26"
H_V27 = f"{V27D}/build/ab_harness_v27"
H_FIX = f"{FDIR}/ab_harness_fix08b"

M_Q6K = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi"
M_Q4R = "/tmp/v27_ab_rowmajor.asi"
DOMAINS = ["prose", "code", "json"]

def read_loadavg():
    with open("/proc/loadavg") as f:
        s = f.read().strip()
    return float(s.split()[0]), s

def read_cpu_mhz():
    mhz = []
    with open("/proc/cpuinfo") as f:
        for line in f:
            if line.startswith("cpu MHz"):
                mhz.append(float(line.split(":")[1].strip()))
    return mhz

def read_pswpout():
    with open("/proc/vmstat") as f:
        for line in f:
            if line.startswith("pswpout "):
                return int(line.split()[1])
    return 0

def wait_quiet_cpu(thresh=0.25, max_wait_s=600):
    t0 = time.time()
    while True:
        l1, full = read_loadavg()
        if l1 < thresh or (time.time() - t0 >= max_wait_s):
            return full, time.time() - t0
        time.sleep(5)

def percentile(sorted_vals, p):
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)

def summarize(vals):
    if not vals:
        return {}
    s = sorted(vals)
    return {
        "n": len(s),
        "median": statistics.median(s),
        "mean": statistics.mean(s),
        "iqr": percentile(s, 0.75) - percentile(s, 0.25),
        "min": s[0],
        "max": s[-1],
    }

def run_asi(cmd, env_extra):
    env = os.environ.copy()
    env.update(env_extra)
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    res = {}
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            for tok in line.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    try:
                        res[k] = float(v) if "." in v else int(v)
                    except ValueError:
                        res[k] = v
        elif line.startswith("TOKENS "):
            res["tokens"] = [int(x) for x in line.split()[1:]]
    for line in p.stderr.splitlines():
        if "drafted=" in line and "accepted=" in line:
            for m in re.finditer(r"(\w+)=(\d+)", line):
                res["spec_" + m.group(1)] = int(m.group(2))
        if "[ASI SPEC GATE]" in line:
            for m in re.finditer(r"(\w+)=(\d+)", line):
                res["gate_" + m.group(1)] = int(m.group(2))
    return res

def main():
    lock_fd = open("/tmp/asi_bench.lock", "w")
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    try:
        for mp in [M_Q6K, M_Q4R]:
            subprocess.run(["sh", "-c", f"cat {mp} > /dev/null"], check=True)

        env_s0 = {"LILA_ASI_LMHEAD_MODE": "1bit1024", "LILA_ASI_LMHEAD_K": "2048", "LILA_ASI_SPECULATIVE": "0", "LILA_ASI_FFN_SPARSE_KEEP": "1.0"}
        env_s1 = {"LILA_ASI_LMHEAD_MODE": "1bit1024", "LILA_ASI_LMHEAD_K": "2048", "LILA_ASI_SPECULATIVE": "1", "LILA_ASI_SPEC_STATS": "1", "LILA_ASI_FFN_SPARSE_KEEP": "1.0"}

        print("=== 1. Parity Gate (64 tokens x 3 domains) ===", flush=True)
        parity = {}
        for dom in DOMAINS:
            q6_v26 = run_asi(["taskset", "-c", "0,2", H_V26, "decode", M_Q6K, "--threads", "2", "--n-gen", "64", "--domain", dom, "--print-tokens"], env_s0)["tokens"]
            q6_f0  = run_asi(["taskset", "-c", "0,2", H_FIX, "decode", M_Q6K, "--threads", "2", "--n-gen", "64", "--domain", dom, "--print-tokens"], env_s0)["tokens"]
            q6_f1  = run_asi(["taskset", "-c", "0,2", H_FIX, "decode", M_Q6K, "--threads", "2", "--n-gen", "64", "--domain", dom, "--print-tokens"], env_s1)["tokens"]
            q4_v27 = run_asi(["taskset", "-c", "0,2", H_V27, "decode", M_Q4R, "--threads", "2", "--n-gen", "64", "--domain", dom, "--print-tokens"], env_s0)["tokens"]
            q4_f0  = run_asi(["taskset", "-c", "0,2", H_FIX, "decode", M_Q4R, "--threads", "2", "--n-gen", "64", "--domain", dom, "--print-tokens"], env_s0)["tokens"]
            q4_f1  = run_asi(["taskset", "-c", "0,2", H_FIX, "decode", M_Q4R, "--threads", "2", "--n-gen", "64", "--domain", dom, "--print-tokens"], env_s1)["tokens"]
            parity[dom] = {
                "q6_fix0_vs_v26": sum(1 for a, b in zip(q6_f0, q6_v26) if a == b),
                "q6_fix1_vs_fix0": sum(1 for a, b in zip(q6_f1, q6_f0) if a == b),
                "q4_fix0_vs_v27": sum(1 for a, b in zip(q4_f0, q4_v27) if a == b),
                "q4_fix1_vs_fix0": sum(1 for a, b in zip(q4_f1, q4_f0) if a == b),
                "total": 64,
            }
            print(f"  PARITY {dom}: {parity[dom]}", flush=True)

        load_before, waited = wait_quiet_cpu(0.25, 600)
        mhz_before = read_cpu_mhz()
        swap_before = read_pswpout()
        print(f"QUIET_CPU loadavg='{load_before}' waited_s={waited:.1f} mhz={mhz_before} pswpout={swap_before}", flush=True)

        # Table A: Pure B=1 Decode (SPEC=0, 2T, N=15)
        print("=== 2. Table A: Pure B=1 Decode (SPEC=0, 2T, N=15) ===", flush=True)
        a_arms = [
            ("v26_q6k",     H_V26, M_Q6K, env_s0),
            ("v27_q6k",     H_V27, M_Q6K, env_s0),
            ("fix08b_q6k",  H_FIX, M_Q6K, env_s0),
            ("v27_q4r",     H_V27, M_Q4R, env_s0),
            ("fix08b_q4r",  H_FIX, M_Q4R, env_s0),
        ]
        for w in range(2):
            dom = DOMAINS[w % 3]
            for _, hb, mp, ev in a_arms:
                run_asi(["taskset", "-c", "0,2", hb, "decode", mp, "--threads", "2", "--n-gen", "64", "--domain", dom], ev)
        raw_a = {k: [] for k, _, _, _ in a_arms}
        for i in range(15):
            dom = DOMAINS[i % 3]
            order = a_arms if (i % 2 == 0) else list(reversed(a_arms))
            for k, hb, mp, ev in order:
                r = run_asi(["taskset", "-c", "0,2", hb, "decode", mp, "--threads", "2", "--n-gen", "64", "--domain", dom], ev)
                raw_a[k].append(r)
        sum_a = {k: summarize([x["decode_tps"] for x in raw_a[k]]) for k in raw_a}
        for k in raw_a:
            print(f"  TableA {k}: med={sum_a[k]['median']:.3f} tok/s (iqr={sum_a[k]['iqr']:.3f})", flush=True)

        # Table B: Speculative Decode (SPEC=1 vs fix08b SPEC=0, 2T, N=15 across Prose/Code/JSON)
        print("=== 3. Table B: Speculative Decode (SPEC=1 vs SPEC=0, 2T, N=15) ===", flush=True)
        b_arms = [
            ("v27_q6k_s1",    H_V27, M_Q6K, env_s1),
            ("fix08b_q6k_s1", H_FIX, M_Q6K, env_s1),
            ("v27_q4r_s1",    H_V27, M_Q4R, env_s1),
            ("fix08b_q4r_s1", H_FIX, M_Q4R, env_s1),
            ("fix08b_q4r_s0", H_FIX, M_Q4R, env_s0),
        ]
        for w in range(2):
            dom = DOMAINS[w % 3]
            for _, hb, mp, ev in b_arms:
                run_asi(["taskset", "-c", "0,2", hb, "decode", mp, "--threads", "2", "--n-gen", "64", "--domain", dom], ev)
        raw_b = {k: [] for k, _, _, _ in b_arms}
        for i in range(15):
            dom = DOMAINS[i % 3]
            order = b_arms if (i % 2 == 0) else list(reversed(b_arms))
            for k, hb, mp, ev in order:
                r = run_asi(["taskset", "-c", "0,2", hb, "decode", mp, "--threads", "2", "--n-gen", "64", "--domain", dom], ev)
                raw_b[k].append(r)
        sum_b = {}
        for k in raw_b:
            by_dom = {d: summarize([x["decode_tps"] for x in raw_b[k] if x["domain"] == d]) for d in DOMAINS}
            d_sum = sum(x.get("spec_drafted", 0) for x in raw_b[k])
            a_sum = sum(x.get("spec_accepted", 0) for x in raw_b[k])
            sk_sum = sum(x.get("gate_skips", 0) for x in raw_b[k])
            sum_b[k] = {
                "overall": summarize([x["decode_tps"] for x in raw_b[k]]),
                "by_domain": by_dom,
                "drafted": d_sum,
                "accepted": a_sum,
                "accept_pct": (100.0 * a_sum / d_sum) if d_sum > 0 else 0.0,
                "gate_skips": sk_sum,
            }
            print(f"  TableB {k}: overall_med={sum_b[k]['overall']['median']:.3f} | prose={by_dom['prose']['median']:.3f} code={by_dom['code']['median']:.3f} json={by_dom['json']['median']:.3f} | acc={a_sum}/{d_sum} skips={sk_sum}", flush=True)

        # Table C: Prefill pp128 (2T & 4T, N=15)
        print("=== 4. Table C: Prefill pp128 (2T & 4T, N=15) ===", flush=True)
        raw_c = {}
        sum_c = {}
        for threads, cpus in [(2, "0,2"), (4, "0,1,2,3")]:
            c_arms = [
                ("v27_q4r",    H_V27, M_Q4R),
                ("fix08b_q4r", H_FIX, M_Q4R),
            ]
            for w in range(2):
                for _, hb, mp in c_arms:
                    run_asi(["taskset", "-c", cpus, hb, "prefill", mp, "--threads", str(threads), "--n-prompt", "128"], env_s0)
            rc = {k: [] for k, _, _ in c_arms}
            for i in range(15):
                order = c_arms if (i % 2 == 0) else list(reversed(c_arms))
                for k, hb, mp in order:
                    rc[k].append(run_asi(["taskset", "-c", cpus, hb, "prefill", mp, "--threads", str(threads), "--n-prompt", "128"], env_s0))
            raw_c[f"{threads}T"] = rc
            sum_c[f"{threads}T"] = {k: summarize([x["prefill_tps"] for x in rc[k]]) for k in rc}
            for k in rc:
                print(f"  TableC {threads}T {k}: med={sum_c[f'{threads}T'][k]['median']:.2f} tok/s", flush=True)

        _, load_after = read_loadavg()
        out = {
            "loadavg_before": load_before,
            "loadavg_after": load_after,
            "waited_s": waited,
            "cpu_mhz_before": mhz_before,
            "cpu_mhz_after": read_cpu_mhz(),
            "pswpout_before": swap_before,
            "pswpout_after": read_pswpout(),
            "parity": parity,
            "summary": {"table_a_b1": sum_a, "table_b_spec": sum_b, "table_c_pp128": sum_c},
            "raw": {"table_a_b1": raw_a, "table_b_spec": raw_b, "table_c_pp128": raw_c},
        }
        with open(f"{FDIR}/raw_runs.json", "w") as f:
            json.dump(out, f, indent=2)
        print("FIX08B_BENCH_COMPLETE", flush=True)
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()

if __name__ == "__main__":
    main()
