#!/usr/bin/env python3
import fcntl
import json
import math
import os
import re
import statistics
import subprocess
import time

BASE = "/home/ticket/workspaces/lila/source/engine/experiments/v27_candidate_ab"
H_V26 = f"{BASE}/build/ab_harness_v26"
H_V27 = f"{BASE}/build/ab_harness_v27"

M_Q6K = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi"
M_V26_R4 = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi"
M_V27_RM = "/tmp/v27_ab_rowmajor.asi"

DOMAINS = ["prose", "code", "json"]

def read_loadavg():
    with open("/proc/loadavg") as f:
        return f.read().strip()

def percentile(sorted_vals, p):
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)

def stats(vals):
    s = sorted(vals)
    q25 = percentile(s, 0.25)
    q75 = percentile(s, 0.75)
    return {
        "n": len(s),
        "median": statistics.median(s),
        "mean": statistics.mean(s),
        "iqr": q75 - q25,
        "stdev": statistics.stdev(s) if len(s) > 1 else 0.0,
        "p95": percentile(s, 0.95),
        "min": s[0],
        "max": s[-1],
    }

def run_cmd(cmd, env_extra):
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
    # Parse LILA_ASI_SPEC_STATS if present in stderr
    for line in p.stderr.splitlines():
        if "drafted=" in line and "accepted=" in line:
            for m in re.finditer(r"(\w+)=(\d+)", line):
                res["spec_" + m.group(1)] = int(m.group(2))
    return res

def run_paired(name, cmd_a, env_a, cmd_b, env_b, warmups=2, n_runs=15, use_domains=True):
    print(f"=== Running {name} (warmups={warmups}, N={n_runs}) ===", flush=True)
    for w in range(warmups):
        dom = DOMAINS[w % 3]
        ca = cmd_a + (["--domain", dom] if use_domains else [])
        cb = cmd_b + (["--domain", dom] if use_domains else [])
        run_cmd(ca, env_a)
        run_cmd(cb, env_b)

    res_a, res_b = [], []
    for i in range(n_runs):
        dom = DOMAINS[i % 3]
        ca = cmd_a + (["--domain", dom] if use_domains else [])
        cb = cmd_b + (["--domain", dom] if use_domains else [])
        if i % 2 == 0:
            ra = run_cmd(ca, env_a)
            rb = run_cmd(cb, env_b)
        else:
            rb = run_cmd(cb, env_b)
            ra = run_cmd(ca, env_a)
        res_a.append(ra)
        res_b.append(rb)
    return res_a, res_b

def main():
    os.makedirs(BASE, exist_ok=True)
    lock_fd = open("/tmp/asi_bench.lock", "w")
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    try:
        # Warm page cache
        for mp in [M_Q6K, M_V26_R4, M_V27_RM]:
            subprocess.run(["sh", "-c", f"cat {mp} > /dev/null"], check=True)

        load_before = read_loadavg()
        out = {"loadavg_before": load_before, "tables": {}}

        env_sieve_0 = {
            "LILA_ASI_LMHEAD_MODE": "1bit1024",
            "LILA_ASI_LMHEAD_K": "2048",
            "LILA_ASI_SPECULATIVE": "0",
        }
        env_sieve_1 = {
            "LILA_ASI_LMHEAD_MODE": "1bit1024",
            "LILA_ASI_LMHEAD_K": "2048",
            "LILA_ASI_SPECULATIVE": "1",
            "LILA_ASI_SPEC_STATS": "1",
        }

        # Table 1: Pure B=1 Decode (SPEC=0, 2T, n=64, taskset -c 0,2)
        t1_q6k_a, t1_q6k_b = run_paired(
            "Table 1: Q6_K B=1 Decode",
            ["taskset", "-c", "0,2", H_V26, "decode", M_Q6K, "--threads", "2", "--n-gen", "64"], env_sieve_0,
            ["taskset", "-c", "0,2", H_V27, "decode", M_Q6K, "--threads", "2", "--n-gen", "64"], env_sieve_0,
        )
        t1_q4_a, t1_q4_b = run_paired(
            "Table 1: Q4_REPACK B=1 Decode (v26 col-50% vs v27 dense row-major)",
            ["taskset", "-c", "0,2", H_V26, "decode", M_V26_R4, "--threads", "2", "--n-gen", "64"],
            {**env_sieve_0, "LILA_ASI_FFN_SPARSE_KEEP": "0.5"},
            ["taskset", "-c", "0,2", H_V27, "decode", M_V27_RM, "--threads", "2", "--n-gen", "64"],
            {**env_sieve_0, "LILA_ASI_FFN_SPARSE_KEEP": "1.0"},
        )
        # Diagnostic: v27 on v26_r4
        t1_q4_diag_a, t1_q4_diag_b = run_paired(
            "Table 1 Diag: v26 vs v27 on v26_r4",
            ["taskset", "-c", "0,2", H_V26, "decode", M_V26_R4, "--threads", "2", "--n-gen", "64"],
            {**env_sieve_0, "LILA_ASI_FFN_SPARSE_KEEP": "0.5"},
            ["taskset", "-c", "0,2", H_V27, "decode", M_V26_R4, "--threads", "2", "--n-gen", "64"],
            {**env_sieve_0, "LILA_ASI_FFN_SPARSE_KEEP": "0.5"},
        )
        out["tables"]["table1"] = {
            "q6k_v26": t1_q6k_a, "q6k_v27": t1_q6k_b,
            "q4_v26_col50": t1_q4_a, "q4_v27_dense_rm": t1_q4_b,
            "q4_diag_v26": t1_q4_diag_a, "q4_diag_v27_col50": t1_q4_diag_b,
        }

        # Table 2: Speculative Decode (Die-Bing SPEC=1, 2T, n=64, taskset -c 0,2)
        t2_q6k_a, t2_q6k_b = run_paired(
            "Table 2: Q6_K Die-Bing SPEC=1",
            ["taskset", "-c", "0,2", H_V26, "decode", M_Q6K, "--threads", "2", "--n-gen", "64"], env_sieve_1,
            ["taskset", "-c", "0,2", H_V27, "decode", M_Q6K, "--threads", "2", "--n-gen", "64"], env_sieve_1,
        )
        t2_q4_a, t2_q4_b = run_paired(
            "Table 2: Q4_REPACK Die-Bing SPEC=1",
            ["taskset", "-c", "0,2", H_V26, "decode", M_V26_R4, "--threads", "2", "--n-gen", "64"],
            {**env_sieve_1, "LILA_ASI_FFN_SPARSE_KEEP": "0.5"},
            ["taskset", "-c", "0,2", H_V27, "decode", M_V27_RM, "--threads", "2", "--n-gen", "64"],
            {**env_sieve_1, "LILA_ASI_FFN_SPARSE_KEEP": "1.0"},
        )
        out["tables"]["table2"] = {
            "q6k_v26": t2_q6k_a, "q6k_v27": t2_q6k_b,
            "q4_v26_col50": t2_q4_a, "q4_v27_dense_rm": t2_q4_b,
        }

        # Table 2b: Anchor B=4 Parallel Branch Evaluation (N=15, taskset -c 0,2)
        t2b_q6k, t2b_q4r = run_paired(
            "Table 2b: Anchor B=4 Parallel Branch (Q6_K & Q4R dense row-major)",
            ["taskset", "-c", "0,2", H_V27, "anchor", M_Q6K, "--threads", "2"], env_sieve_0,
            ["taskset", "-c", "0,2", H_V27, "anchor", M_V27_RM, "--threads", "2"], {**env_sieve_0, "LILA_ASI_FFN_SPARSE_KEEP": "1.0"},
        )
        out["tables"]["table2b"] = {"q6k_v27": t2b_q6k, "q4_v27_dense_rm": t2b_q4r}

        # Table 3: Prefill (128 & 256 tokens, 2T pinned 0,2 vs 4T pinned 0,1,2,3 / auto-split)
        t3 = {}
        for plen in [128, 256]:
            # Q6K 2T
            a, b = run_paired(
                f"Table 3: Q6_K Prefill {plen}t 2T",
                ["taskset", "-c", "0,2", H_V26, "prefill", M_Q6K, "--threads", "2", "--n-prompt", str(plen)], env_sieve_0,
                ["taskset", "-c", "0,2", H_V27, "prefill", M_Q6K, "--threads", "2", "--n-prompt", str(plen)], env_sieve_0,
                use_domains=False,
            )
            t3[f"q6k_{plen}_2t"] = {"v26": a, "v27": b}
            # Q6K 4T (v26 --threads 4 vs v27 --threads 0 auto-split)
            a, b = run_paired(
                f"Table 3: Q6_K Prefill {plen}t 4T",
                ["taskset", "-c", "0,1,2,3", H_V26, "prefill", M_Q6K, "--threads", "4", "--n-prompt", str(plen)], env_sieve_0,
                ["taskset", "-c", "0,1,2,3", H_V27, "prefill", M_Q6K, "--threads", "0", "--n-prompt", str(plen)], env_sieve_0,
                use_domains=False,
            )
            t3[f"q6k_{plen}_4t"] = {"v26": a, "v27": b}
            # Q4R 2T
            a, b = run_paired(
                f"Table 3: Q4R Prefill {plen}t 2T",
                ["taskset", "-c", "0,2", H_V26, "prefill", M_V26_R4, "--threads", "2", "--n-prompt", str(plen)],
                {**env_sieve_0, "LILA_ASI_FFN_SPARSE_KEEP": "0.5"},
                ["taskset", "-c", "0,2", H_V27, "prefill", M_V27_RM, "--threads", "2", "--n-prompt", str(plen)],
                {**env_sieve_0, "LILA_ASI_FFN_SPARSE_KEEP": "1.0"},
                use_domains=False,
            )
            t3[f"q4r_{plen}_2t"] = {"v26": a, "v27": b}
            # Q4R 4T
            a, b = run_paired(
                f"Table 3: Q4R Prefill {plen}t 4T",
                ["taskset", "-c", "0,1,2,3", H_V26, "prefill", M_V26_R4, "--threads", "4", "--n-prompt", str(plen)],
                {**env_sieve_0, "LILA_ASI_FFN_SPARSE_KEEP": "0.5"},
                ["taskset", "-c", "0,1,2,3", H_V27, "prefill", M_V27_RM, "--threads", "0", "--n-prompt", str(plen)],
                {**env_sieve_0, "LILA_ASI_FFN_SPARSE_KEEP": "1.0"},
                use_domains=False,
            )
            t3[f"q4r_{plen}_4t"] = {"v26": a, "v27": b}
        out["tables"]["table3"] = t3
        out["loadavg_after"] = read_loadavg()

        with open(f"{BASE}/bench_results.json", "w") as f:
            json.dump(out, f, indent=2)
        print("BENCHMARKS_COMPLETE", flush=True)
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()

if __name__ == "__main__":
    main()
