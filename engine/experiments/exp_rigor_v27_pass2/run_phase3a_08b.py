#!/usr/bin/env python3
import fcntl
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import time

P2D = "/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2"
LBIN = "/home/ticket/workspaces/lila/source/engine/experiments/exp_llama_baseline/llama.cpp/build/bin"
H_FIX = f"{P2D}/fix_08b/ab_harness_fix08b"
CONV = f"{P2D}/asi_convert_p2"

SRC_08B_Q4KM = "/mnt/c/Workstation/AI-Models/Language/Qwen/qwen3.5-0.8B-heretic/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf"
M_Q6K = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi"

TMP_Q4KM_GGUF = "/tmp/p2_08b_q4km.gguf"
TMP_PATHA_Q4KM = "/tmp/p2_08b_patha_q4km.asi"
TMP_Q4_0_GGUF = "/tmp/p2_08b_q4_0.gguf"
TMP_Q4_0_STD = "/tmp/p2_08b_q4_0_std.asi"
TMP_Q4_0X2 = "/tmp/p2_08b_q4_0x2.asi"
TMP_Q4R = "/tmp/p2_08b_q4_repack.asi"

DOMAINS = ["prose", "code", "json"]

def sys_snap():
    with open("/proc/loadavg") as f:
        load = f.read().strip()
    mhz = []
    with open("/proc/cpuinfo") as f:
        for line in f:
            if line.startswith("cpu MHz"):
                mhz.append(round(float(line.split(":")[1].strip()), 0))
    pswpout = 0
    with open("/proc/vmstat") as f:
        for line in f:
            if line.startswith("pswpout "):
                pswpout = int(line.split()[1])
                break
    with open("/sys/block/sdd/stat") as f:
        sdd_sec = int(f.read().split()[2])
    return {"loadavg": load, "mhz": mhz, "pswpout": pswpout, "sdd_sec": sdd_sec}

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
        "median": round(statistics.median(s), 4),
        "iqr": round(percentile(s, 0.75) - percentile(s, 0.25), 4),
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
    }

def drop_page_cache(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)

def run_asi(model, dom, n_gen, spec, print_tokens=False, fp32_ref=0):
    env = os.environ.copy()
    env.update({
        "LILA_ASI_LMHEAD_MODE": "1bit1024",
        "LILA_ASI_LMHEAD_K": "2048",
        "LILA_ASI_SPECULATIVE": str(spec),
        "LILA_ASI_SPEC_STATS": "1" if spec else "0",
        "LILA_ASI_FFN_SPARSE_KEEP": "1.0",
        "LILA_ASI_FP32_REF": str(fp32_ref),
    })
    cmd = ["taskset", "-c", "0,2", H_FIX, "decode", model, "--threads", "2", "--n-gen", str(n_gen), "--domain", dom]
    if print_tokens:
        cmd.append("--print-tokens")
    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    res = {"wall_ms": round(wall_ms, 3)}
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
    return res

def run_llama_bench(model_gguf, p_len=100, n_gen=64):
    cmd = ["taskset", "-c", "0,2", f"{LBIN}/llama-bench", "-m", model_gguf, "-t", "2", "-p", str(p_len), "-n", str(n_gen), "-r", "1", "-o", "json"]
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    rows = json.loads(p.stdout)
    out = {}
    for r in rows:
        if r.get("n_prompt", 0) > 0:
            out["prefill_tps"] = r["avg_ts"]
        if r.get("n_gen", 0) > 0:
            out["decode_tps"] = r["avg_ts"]
    return out

def run_llama_cli_ttft(model_gguf, prompt_str):
    cmd = [
        "taskset", "-c", "0,2", f"{LBIN}/llama-cli",
        "-m", model_gguf, "-t", "2", "-c", "2048", "-p", prompt_str,
        "-n", "1", "--single-turn", "--no-display-prompt", "--simple-io", "--temp", "0"
    ]
    t0 = time.perf_counter()
    subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, check=True)
    return round((time.perf_counter() - t0) * 1000.0, 3)

def main():
    lock_fd = open("/tmp/asi_bench.lock", "w")
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    report = {"sys_start": sys_snap(), "parity": {}, "asi_3a1": {}, "matched_3a2": {}, "ttft_3a3": {}}
    try:
        print("=== 0. Preparing 0.8B models in /tmp ===", flush=True)
        shutil.copyfile(SRC_08B_Q4KM, TMP_Q4KM_GGUF)
        subprocess.run([CONV, TMP_Q4KM_GGUF, TMP_PATHA_Q4KM, "--requant", "auto", "--wafer-align", "262144", "--build-sieve"], check=True)
        subprocess.run([f"{LBIN}/llama-quantize", "--allow-requantize", TMP_Q4KM_GGUF, TMP_Q4_0_GGUF, "Q4_0"], check=True)
        subprocess.run([CONV, TMP_Q4_0_GGUF, TMP_Q4_0_STD, "--requant", "auto", "--wafer-align", "262144"], check=True)
        subprocess.run([CONV, TMP_Q4_0_GGUF, TMP_Q4_0X2, "--requant", "q4_0x2", "--wafer-align", "262144", "--build-sieve"], check=True)
        subprocess.run([CONV, TMP_Q4KM_GGUF, TMP_Q4R, "--requant", "q4_repack", "--force-double-quant", "--wafer-align", "262144", "--build-sieve"], check=True)

        print("=== 1. Parity Gate (64 tokens x 3 domains = 192 tokens) ===", flush=True)
        for dom in DOMAINS:
            t_q40_std = run_asi(TMP_Q4_0_STD, dom, 64, 0, True, fp32_ref=1)["tokens"]
            t_q40x2_fp32 = run_asi(TMP_Q4_0X2, dom, 64, 0, True, fp32_ref=1)["tokens"]
            t_q40x2_0 = run_asi(TMP_Q4_0X2, dom, 64, 0, True)["tokens"]
            t_q40x2_1 = run_asi(TMP_Q4_0X2, dom, 64, 1, True)["tokens"]
            t_q4r_0   = run_asi(TMP_Q4R, dom, 64, 0, True)["tokens"]
            t_q4r_1   = run_asi(TMP_Q4R, dom, 64, 1, True)["tokens"]
            t_q4km_0  = run_asi(TMP_PATHA_Q4KM, dom, 64, 0, True)["tokens"]
            t_q4km_1  = run_asi(TMP_PATHA_Q4KM, dom, 64, 1, True)["tokens"]
            t_q6k_0   = run_asi(M_Q6K, dom, 64, 0, True)["tokens"]
            t_q6k_1   = run_asi(M_Q6K, dom, 64, 1, True)["tokens"]
            p = {
                "q4_0x2_fp32_vs_q4_0_std": sum(1 for a, b in zip(t_q40x2_fp32, t_q40_std) if a == b),
                "q4_0x2_s1_vs_s0": sum(1 for a, b in zip(t_q40x2_1, t_q40x2_0) if a == b),
                "q4r_s1_vs_s0": sum(1 for a, b in zip(t_q4r_1, t_q4r_0) if a == b),
                "q4km_s1_vs_s0": sum(1 for a, b in zip(t_q4km_1, t_q4km_0) if a == b),
                "q6k_s1_vs_s0": sum(1 for a, b in zip(t_q6k_1, t_q6k_0) if a == b),
            }
            q8_vs_fp32 = sum(1 for a, b in zip(t_q40x2_0, t_q40_std) if a == b)
            report["parity"][dom] = dict(p, q4_0x2_q8_vs_fp32=q8_vs_fp32)
            print(f"  {dom}: {report['parity'][dom]}", flush=True)
            for k, v in p.items():
                if v != 64:
                    raise RuntimeError(f"PARITY FAIL {dom} {k}={v}/64")

        print("=== 2. Bench 3A.1: ASI N=15 Interleaved (Prose/Code/JSON) ===", flush=True)
        arms = [
            ("q4_0x2_s0", TMP_Q4_0X2, 0),
            ("q4_0x2_s1", TMP_Q4_0X2, 1),
            ("q4r_s0", TMP_Q4R, 0),
            ("q4r_s1", TMP_Q4R, 1),
            ("q4km_s0", TMP_PATHA_Q4KM, 0),
            ("q6k_s0", M_Q6K, 0),
            ("q6k_s1", M_Q6K, 1),
        ]
        for name, _, _ in arms:
            report["asi_3a1"][name] = {d: [] for d in DOMAINS}
        # Warmup
        for _, mp, sp in arms:
            run_asi(mp, "prose", 16, sp)
        for rep in range(15):
            for dom in DOMAINS:
                order = arms if (rep % 2 == 0) else list(reversed(arms))
                for name, mp, sp in order:
                    r = run_asi(mp, dom, 64, sp)
                    r["sys"] = sys_snap()
                    report["asi_3a1"][name][dom].append(r)
            if (rep + 1) % 5 == 0:
                print(f"  3A.1 rep {rep+1}/15 done", flush=True)
        with open(f"{P2D}/logs/phase3a_08b.json", "w") as f:
            json.dump(report, f, indent=2)

        print("=== 3. Bench 3A.2: Matched-Weight & Prompt ASI vs llama.cpp (N=15) ===", flush=True)
        matched_pairs = [
            ("q4_0_matched", TMP_Q4_0X2, TMP_Q4_0_GGUF),
            ("q4km_matched", TMP_PATHA_Q4KM, TMP_Q4KM_GGUF),
        ]
        for pname, asi_m, gguf_m in matched_pairs:
            asi_vals, ll_vals, asi_pp, ll_pp = [], [], [], []
            for rep in range(15):
                if rep % 2 == 0:
                    ra = run_asi(asi_m, "prose", 64, 0)
                    rl = run_llama_bench(gguf_m, p_len=100, n_gen=64)
                else:
                    rl = run_llama_bench(gguf_m, p_len=100, n_gen=64)
                    ra = run_asi(asi_m, "prose", 64, 0)
                asi_vals.append(ra["decode_tps"])
                ll_vals.append(rl["decode_tps"])
                asi_pp.append(ra["prefill_tps"])
                ll_pp.append(rl["prefill_tps"])
            report["matched_3a2"][pname] = {
                "asi_decode": summarize(asi_vals),
                "llama_decode": summarize(ll_vals),
                "asi_prefill": summarize(asi_pp),
                "llama_prefill": summarize(ll_pp),
                "raw_asi_decode": asi_vals,
                "raw_llama_decode": ll_vals,
            }
            print(f"  {pname}: ASI={report['matched_3a2'][pname]['asi_decode']} vs llama={report['matched_3a2'][pname]['llama_decode']}", flush=True)
        with open(f"{P2D}/logs/phase3a_08b.json", "w") as f:
            json.dump(report, f, indent=2)

        print("=== 4. Bench 3A.3: Task 2 Cold & Warm TTFT (N=10, process start -> 1st token) ===", flush=True)
        prompt_100 = " ".join(["The quick brown fox jumps over the lazy dog."] * 10)
        for pname, asi_m, gguf_m in matched_pairs:
            cold_asi, cold_ll, warm_asi, warm_ll = [], [], [], []
            for rep in range(10):
                drop_page_cache(asi_m)
                cold_asi.append(run_asi(asi_m, "prose", 1, 0)["wall_ms"])
                drop_page_cache(gguf_m)
                cold_ll.append(run_llama_cli_ttft(gguf_m, prompt_100))
                warm_asi.append(run_asi(asi_m, "prose", 1, 0)["wall_ms"])
                warm_ll.append(run_llama_cli_ttft(gguf_m, prompt_100))
            report["ttft_3a3"][pname] = {
                "cold_asi_ms": summarize(cold_asi),
                "cold_llama_ms": summarize(cold_ll),
                "warm_asi_ms": summarize(warm_asi),
                "warm_llama_ms": summarize(warm_ll),
                "raw": {"cold_asi": cold_asi, "cold_ll": cold_ll, "warm_asi": warm_asi, "warm_ll": warm_ll},
            }
            print(f"  TTFT {pname}: cold ASI={report['ttft_3a3'][pname]['cold_asi_ms']['median']}ms vs llama={report['ttft_3a3'][pname]['cold_llama_ms']['median']}ms | warm ASI={report['ttft_3a3'][pname]['warm_asi_ms']['median']}ms vs llama={report['ttft_3a3'][pname]['warm_llama_ms']['median']}ms", flush=True)

        # Print summary for 3A.1
        summary_3a1 = {}
        for name, _, _ in arms:
            summary_3a1[name] = {}
            all_tps = []
            for dom in DOMAINS:
                vals = [r["decode_tps"] for r in report["asi_3a1"][name][dom]]
                all_tps.extend(vals)
                summary_3a1[name][dom] = summarize(vals)
            summary_3a1[name]["overall"] = summarize(all_tps)
        report["summary_3a1"] = summary_3a1
        report["sys_end"] = sys_snap()
        with open(f"{P2D}/logs/phase3a_08b.json", "w") as f:
            json.dump(report, f, indent=2)
        print("=== SUMMARY 3A.1 ===", flush=True)
        for name in summary_3a1:
            s = summary_3a1[name]
            print(f"  {name:12s} overall={s['overall']['median']:6.3f} (iqr={s['overall']['iqr']:.3f}) | prose={s['prose']['median']:6.3f} code={s['code']['median']:6.3f} json={s['json']['median']:6.3f}", flush=True)
    finally:
        for p in [TMP_Q4KM_GGUF, TMP_PATHA_Q4KM, TMP_Q4_0_GGUF, TMP_Q4_0_STD, TMP_Q4_0X2, TMP_Q4R]:
            if os.path.exists(p):
                os.remove(p)
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()

if __name__ == "__main__":
    main()
