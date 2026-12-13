#!/usr/bin/env python3
import fcntl
import json
import math
import os
import statistics
import subprocess
import time

P2D = "/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2"
LBIN = "/home/ticket/workspaces/lila/source/engine/experiments/exp_llama_baseline/llama.cpp/build/bin"
H_FIX = f"{P2D}/fix_08b/ab_harness_fix08b"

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

def run_asi_ttft(model):
    env = os.environ.copy()
    env.update({
        "LILA_ASI_LMHEAD_MODE": "1bit1024",
        "LILA_ASI_LMHEAD_K": "2048",
        "LILA_ASI_SPECULATIVE": "0",
        "LILA_ASI_FFN_SPARSE_KEEP": "1.0",
    })
    cmd = ["taskset", "-c", "0,2", H_FIX, "decode", model, "--threads", "2", "--n-gen", "1", "--domain", "prose"]
    t0 = time.perf_counter()
    subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, check=True)
    return round((time.perf_counter() - t0) * 1000.0, 3)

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
    try:
        with open(f"{P2D}/logs/phase3a_08b.json") as f:
            report = json.load(f)
        prompt_100 = " ".join(["The quick brown fox jumps over the lazy dog."] * 10)
        matched_pairs = [
            ("q4_0_matched", TMP_Q4_0X2, TMP_Q4_0_GGUF),
            ("q4km_matched", TMP_PATHA_Q4KM, TMP_Q4KM_GGUF),
        ]
        report["ttft_3a3"] = {}
        print("=== 4. Bench 3A.3: Task 2 Cold & Warm TTFT (N=10, process start -> 1st token) ===", flush=True)
        for pname, asi_m, gguf_m in matched_pairs:
            cold_asi, cold_ll, warm_asi, warm_ll = [], [], [], []
            for rep in range(10):
                drop_page_cache(asi_m)
                cold_asi.append(run_asi_ttft(asi_m))
                drop_page_cache(gguf_m)
                cold_ll.append(run_llama_cli_ttft(gguf_m, prompt_100))
                warm_asi.append(run_asi_ttft(asi_m))
                warm_ll.append(run_llama_cli_ttft(gguf_m, prompt_100))
            report["ttft_3a3"][pname] = {
                "cold_asi_ms": summarize(cold_asi),
                "cold_llama_ms": summarize(cold_ll),
                "warm_asi_ms": summarize(warm_asi),
                "warm_llama_ms": summarize(warm_ll),
                "raw": {"cold_asi": cold_asi, "cold_ll": cold_ll, "warm_asi": warm_asi, "warm_ll": warm_ll},
            }
            print(f"  TTFT {pname}: cold ASI={report['ttft_3a3'][pname]['cold_asi_ms']['median']}ms (iqr={report['ttft_3a3'][pname]['cold_asi_ms']['iqr']}) vs llama={report['ttft_3a3'][pname]['cold_llama_ms']['median']}ms (iqr={report['ttft_3a3'][pname]['cold_llama_ms']['iqr']}) | warm ASI={report['ttft_3a3'][pname]['warm_asi_ms']['median']}ms vs llama={report['ttft_3a3'][pname]['warm_llama_ms']['median']}ms", flush=True)

        summary_3a1 = {}
        for name in report["asi_3a1"]:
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
