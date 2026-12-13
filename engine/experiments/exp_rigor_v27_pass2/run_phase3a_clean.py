#!/usr/bin/env python3
import fcntl
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import time

P2D = "/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2"
LBIN = "/home/ticket/workspaces/lila/source/engine/experiments/exp_llama_baseline/llama.cpp/build/bin"
H_CLEAN = f"{P2D}/fix_08b/ab_harness_clean"
CONV = f"{P2D}/asi_convert_p2"
PROSE_TXT = "/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27/prompts/prose.txt"

SRC_08B_Q4KM = "/mnt/c/Workstation/AI-Models/Language/Qwen/qwen3.5-0.8B-heretic/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf"
TMP_Q4KM_GGUF = "/tmp/p2_08b_q4km.gguf"
TMP_PATHA_Q4KM = "/tmp/p2_08b_patha_q4km.asi"
TMP_Q4_0_GGUF = "/tmp/p2_08b_q4_0.gguf"
TMP_Q4_0X2 = "/tmp/p2_08b_q4_0x2.asi"
DOMAINS = ["prose", "code", "json"]

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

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
    return {"loadavg_1m": float(load.split()[0]), "loadavg": load, "mhz": mhz, "pswpout": pswpout, "sdd_sec": sdd_sec}

def wait_quiet_cpu(thresh=0.25, max_wait_s=300):
    t0 = time.time()
    while True:
        s = sys_snap()
        if s["loadavg_1m"] < thresh or (time.time() - t0 >= max_wait_s):
            return s, round(time.time() - t0, 1)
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
    s = sorted(vals)
    return {
        "n": len(s),
        "median": round(statistics.median(s), 4),
        "iqr": round(percentile(s, 0.75) - percentile(s, 0.25), 4),
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
    }

def paired_bootstrap_ci(a_vals, b_vals, n_resamples=10000, seed=42):
    diffs = [a - b for a, b in zip(a_vals, b_vals)]
    ratios = [a / b for a, b in zip(a_vals, b_vals) if b > 0]
    rng = random.Random(seed)
    n = len(diffs)
    med_diffs = []
    med_ratios = []
    for _ in range(n_resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        med_diffs.append(statistics.median([diffs[i] for i in idxs]))
        med_ratios.append(statistics.median([ratios[i] for i in idxs]))
    med_diffs.sort()
    med_ratios.sort()
    return {
        "paired_delta_median": round(statistics.median(diffs), 4),
        "paired_delta_ci95": [round(percentile(med_diffs, 0.025), 4), round(percentile(med_diffs, 0.975), 4)],
        "paired_ratio_median": round(statistics.median(ratios), 4),
        "paired_ratio_ci95": [round(percentile(med_ratios, 0.025), 4), round(percentile(med_ratios, 0.975), 4)],
    }

def drop_page_cache(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)

def run_asi(model, n_gen, spec, sieve_mode="1bit1024", domain="prose", prompt_file=None, print_tokens=False):
    env = os.environ.copy()
    env.update({
        "LILA_ASI_LMHEAD_MODE": sieve_mode,
        "LILA_ASI_LMHEAD_K": "2048",
        "LILA_ASI_SPECULATIVE": str(spec),
        "LILA_ASI_SPEC_STATS": "1" if spec else "0",
        "LILA_ASI_FFN_SPARSE_KEEP": "1.0",
    })
    cmd = ["taskset", "-c", "0,2", H_CLEAN, "decode", model, "--threads", "2", "--n-gen", str(n_gen)]
    if prompt_file:
        cmd.extend(["--prompt-file", prompt_file])
    else:
        cmd.extend(["--domain", domain])
    if print_tokens:
        cmd.append("--print-tokens")
    sys_pre = sys_snap()
    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120, check=True)
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    res = {"wall_ms": wall_ms, "sys_pre": sys_pre}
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
        elif line.startswith("PROMPT_IDS "):
            res["prompt_ids"] = line.split(" ", 1)[1].strip()
    return res

def run_llama_cli(model_gguf, prompt_file, n_gen):
    cmd = [
        "taskset", "-c", "0,2", f"{LBIN}/llama-cli",
        "-m", model_gguf, "--no-repack", "-t", "2", "-c", "2048",
        "--no-jinja", "-f", prompt_file, "-n", str(n_gen),
        "--single-turn", "--no-display-prompt", "--simple-io", "--temp", "0"
    ]
    sys_pre = sys_snap()
    t0 = time.perf_counter()
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120, check=True)
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    out = p.stdout + "\n" + p.stderr
    m = re.search(r"\[\s*Prompt:\s*([0-9.]+)\s*t/s\s*\|\s*Generation:\s*([0-9.]+)\s*t/s\s*\]", out)
    if not m:
        raise RuntimeError(f"Could not parse llama-cli timings:\n{out[-500:]}")
    return {
        "wall_ms": wall_ms,
        "prefill_tps": float(m.group(1)),
        "decode_tps": float(m.group(2)),
        "sys_pre": sys_pre,
    }

def main():
    lock_fd = open("/tmp/asi_bench.lock", "w")
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    report = {"provenance": {}, "paired_prose": {}, "spark_3dom": {}, "ttft": {}}
    try:
        print("=== 0. Preparing 0.8B models in /tmp ===", flush=True)
        shutil.copyfile(SRC_08B_Q4KM, TMP_Q4KM_GGUF)
        subprocess.run([CONV, TMP_Q4KM_GGUF, TMP_PATHA_Q4KM, "--requant", "auto", "--wafer-align", "262144", "--build-sieve"], check=True)
        subprocess.run([f"{LBIN}/llama-quantize", "--allow-requantize", TMP_Q4KM_GGUF, TMP_Q4_0_GGUF, "Q4_0", "2"], check=True)
        subprocess.run([CONV, TMP_Q4_0_GGUF, TMP_Q4_0X2, "--requant", "q4_0x2", "--wafer-align", "262144", "--build-sieve"], check=True)

        report["provenance"]["models"] = {
            "q4km_gguf_sha256": sha256_file(TMP_Q4KM_GGUF),
            "patha_q4km_asi_sha256": sha256_file(TMP_PATHA_Q4KM),
            "q4_0_gguf_sha256": sha256_file(TMP_Q4_0_GGUF),
            "q4_0x2_asi_sha256": sha256_file(TMP_Q4_0X2),
        }

        q_snap, waited = wait_quiet_cpu(0.25, 300)
        print(f"=== Quiet Gate: loadavg={q_snap['loadavg']} (waited {waited}s) ===", flush=True)
        report["quiet_gate"] = {"snap": q_snap, "waited_s": waited}

        # Warm page cache
        for mp in [TMP_Q4KM_GGUF, TMP_PATHA_Q4KM, TMP_Q4_0_GGUF, TMP_Q4_0X2]:
            subprocess.run(["sh", "-c", f"cat {mp} > /dev/null"], check=True)

        print("=== 1. Paired Matched-Input Comparisons (N=15, prose.txt, n=64, physical cores 0,2) ===", flush=True)
        pairs = [
            ("q4_0_matched", TMP_Q4_0X2, TMP_Q4_0_GGUF),
            ("q4km_matched", TMP_PATHA_Q4KM, TMP_Q4KM_GGUF),
        ]
        for pname, asi_m, gguf_m in pairs:
            s_on, s_off, ll_runs = [], [], []
            # Warmup
            run_asi(asi_m, 8, 0, "1bit1024", prompt_file=PROSE_TXT)
            run_llama_cli(gguf_m, PROSE_TXT, 8)
            for rep in range(15):
                if rep % 2 == 0:
                    r_on = run_asi(asi_m, 64, 0, "1bit1024", prompt_file=PROSE_TXT)
                    r_off = run_asi(asi_m, 64, 0, "exact", prompt_file=PROSE_TXT)
                    r_ll = run_llama_cli(gguf_m, PROSE_TXT, 64)
                else:
                    r_ll = run_llama_cli(gguf_m, PROSE_TXT, 64)
                    r_off = run_asi(asi_m, 64, 0, "exact", prompt_file=PROSE_TXT)
                    r_on = run_asi(asi_m, 64, 0, "1bit1024", prompt_file=PROSE_TXT)
                s_on.append(r_on)
                s_off.append(r_off)
                ll_runs.append(r_ll)
            on_tps = [r["decode_tps"] for r in s_on]
            off_tps = [r["decode_tps"] for r in s_off]
            ll_tps = [r["decode_tps"] for r in ll_runs]
            report["paired_prose"][pname] = {
                "p_len": s_on[0]["p_len"],
                "asi_sieve_on": summarize(on_tps),
                "asi_sieve_off": summarize(off_tps),
                "llama_cli": summarize(ll_tps),
                "paired_on_vs_llama": paired_bootstrap_ci(on_tps, ll_tps),
                "paired_off_vs_llama": paired_bootstrap_ci(off_tps, ll_tps),
                "raw": {"sieve_on": s_on, "sieve_off": s_off, "llama": ll_runs},
            }
            print(f"  {pname} (p_len={s_on[0]['p_len']}): SieveON={summarize(on_tps)} | SieveOFF={summarize(off_tps)} | llama={summarize(ll_tps)}", flush=True)
            print(f"    Paired ON vs llama: {report['paired_prose'][pname]['paired_on_vs_llama']}", flush=True)
            print(f"    Paired OFF vs llama: {report['paired_prose'][pname]['paired_off_vs_llama']}", flush=True)
        with open(f"{P2D}/logs/phase3a_clean.json", "w") as f:
            json.dump(report, f, indent=2)

        print("=== 2. Spark (SPEC=1, 2-miss bypass) vs SPEC=0 (N=15 interleaved, Sieve ON) ===", flush=True)
        for mname, mp in [("q4_0x2", TMP_Q4_0X2), ("q4km_patha", TMP_PATHA_Q4KM)]:
            parity = {}
            for dom in DOMAINS:
                t0 = run_asi(mp, 64, 0, "1bit1024", domain=dom, print_tokens=True)["tokens"]
                t1 = run_asi(mp, 64, 1, "1bit1024", domain=dom, print_tokens=True)["tokens"]
                m = sum(1 for a, b in zip(t0, t1) if a == b)
                parity[dom] = m
                if m != 64:
                    raise RuntimeError(f"SPARK PARITY FAIL {mname} {dom}: {m}/64")
            runs = {d: {"s0": [], "s1": []} for d in DOMAINS}
            for rep in range(15):
                for dom in DOMAINS:
                    if rep % 2 == 0:
                        runs[dom]["s0"].append(run_asi(mp, 64, 0, "1bit1024", domain=dom))
                        runs[dom]["s1"].append(run_asi(mp, 64, 1, "1bit1024", domain=dom))
                    else:
                        runs[dom]["s1"].append(run_asi(mp, 64, 1, "1bit1024", domain=dom))
                        runs[dom]["s0"].append(run_asi(mp, 64, 0, "1bit1024", domain=dom))
            summ = {}
            all0, all1 = [], []
            for dom in DOMAINS:
                v0 = [r["decode_tps"] for r in runs[dom]["s0"]]
                v1 = [r["decode_tps"] for r in runs[dom]["s1"]]
                all0.extend(v0); all1.extend(v1)
                summ[dom] = {"s0": summarize(v0), "s1": summarize(v1), "paired": paired_bootstrap_ci(v1, v0)}
            summ["overall"] = {"s0": summarize(all0), "s1": summarize(all1), "paired": paired_bootstrap_ci(all1, all0)}
            report["spark_3dom"][mname] = {"parity": parity, "summary": summ, "raw": runs}
            print(f"  Spark {mname} parity={parity}: overall S0={summ['overall']['s0']['median']} vs S1={summ['overall']['s1']['median']} | prose {summ['prose']['s0']['median']}->{summ['prose']['s1']['median']} code {summ['code']['s0']['median']}->{summ['code']['s1']['median']} json {summ['json']['s0']['median']}->{summ['json']['s1']['median']}", flush=True)
        with open(f"{P2D}/logs/phase3a_clean.json", "w") as f:
            json.dump(report, f, indent=2)

        print("=== 3. Cold & Warm TTFT (N=10, prose.txt, n_gen=1, process start -> 1st token) ===", flush=True)
        for pname, asi_m, gguf_m in pairs:
            c_asi, c_ll, w_asi, w_ll = [], [], [], []
            for rep in range(10):
                drop_page_cache(asi_m)
                c_asi.append(run_asi(asi_m, 1, 0, "1bit1024", prompt_file=PROSE_TXT)["wall_ms"])
                drop_page_cache(gguf_m)
                c_ll.append(run_llama_cli(gguf_m, PROSE_TXT, 1)["wall_ms"])
                w_asi.append(run_asi(asi_m, 1, 0, "1bit1024", prompt_file=PROSE_TXT)["wall_ms"])
                w_ll.append(run_llama_cli(gguf_m, PROSE_TXT, 1)["wall_ms"])
            report["ttft"][pname] = {
                "cold_asi_ms": summarize(c_asi), "cold_llama_ms": summarize(c_ll),
                "cold_paired": paired_bootstrap_ci(c_asi, c_ll),
                "warm_asi_ms": summarize(w_asi), "warm_llama_ms": summarize(w_ll),
                "warm_paired": paired_bootstrap_ci(w_asi, w_ll),
                "raw": {"cold_asi": c_asi, "cold_llama": c_ll, "warm_asi": w_asi, "warm_llama": w_ll},
            }
            print(f"  TTFT {pname}: cold ASI={summarize(c_asi)['median']}ms vs llama={summarize(c_ll)['median']}ms | warm ASI={summarize(w_asi)['median']}ms vs llama={summarize(w_ll)['median']}ms", flush=True)
        with open(f"{P2D}/logs/phase3a_clean.json", "w") as f:
            json.dump(report, f, indent=2)
        print("PHASE3A_CLEAN_COMPLETE", flush=True)
    finally:
        for p in [TMP_Q4KM_GGUF, TMP_PATHA_Q4KM, TMP_Q4_0_GGUF, TMP_Q4_0X2]:
            if os.path.exists(p):
                os.remove(p)
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()

if __name__ == "__main__":
    main()

