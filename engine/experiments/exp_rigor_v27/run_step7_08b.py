#!/usr/bin/env python3
import fcntl
import json
import math
import os
import re
import statistics
import subprocess
import time

RDIR = "/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27"
V27D = "/home/ticket/workspaces/lila/source/engine/experiments/v27_candidate_ab"
LBIN = "/home/ticket/workspaces/lila/source/engine/experiments/exp_llama_baseline/llama.cpp/build/bin"

H_V26 = f"{V27D}/build/ab_harness_v26"
H_V27 = f"{V27D}/build/ab_harness_v27"
H_B3  = f"{RDIR}/b3_check/ab_harness_b3"
SO_V26 = f"{V27D}/build/liblila_asi_v26.so"
SO_V27 = f"{V27D}/build/liblila_asi_v27.so"

M_GGUF = "/tmp/qwen35_08b_q4km.gguf"
M_Q6K  = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi"
M_V26  = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi"
M_V27  = "/tmp/v27_ab_rowmajor.asi"

DOMAINS = ["prose", "code", "json"]

PROMPT_PROSE = (
    "In distributed systems, consensus protocols allow a set of unreliable nodes to agree on a shared "
    "sequence of state transitions even when individual machines crash or network packets are delayed "
    "and reordered. Explain how leader election, log replication, and safety invariants interact in "
    "practical implementations such as Raft and Multi-Paxos, and describe the trade-offs between "
    "tail latency, disk fsync batching, and read-lease optimizations under heavy write contention. "
    "Provide a clear technical analysis with concrete examples of split-brain prevention."
)
PROMPT_CODE = (
    "```c\n#include <stdint.h>\n#include <stddef.h>\n"
    "/* Lock-free ring buffer with power-of-two capacity and cache-line padding */\n"
    "typedef struct {\n    _Alignas(64) uint64_t head;\n    _Alignas(64) uint64_t tail;\n"
    "    uint32_t mask;\n    int32_t *buf;\n} RingBuf;\n```\n"
    "Write the C11 `ring_push` and `ring_pop` functions using `stdatomic.h` acquire/release memory "
    "ordering, and also show a Python ctypes wrapper that reads batches safely without data races."
)
PROMPT_JSON = (
    "Convert the following system telemetry snapshot into a strict JSON object with keys "
    "`host`, `cpu_topology`, `memory`, `benchmarks`, and `gates_passed`:\n"
    "- host: wsl2-x86_64-avx2\n"
    "- physical_cores: 2, logical_cpus: 4, l2_kb: 512, l3_mb: 16\n"
    "- dram_ceiling_gbps: 12.25, peak_rss_mib: 540.7\n"
    "- q6k_decode_tps: 8.02, q4r_dense_decode_tps: 9.76\n"
    "- parity_match: true, ppl_eval_tokens: 2048\n"
    "Respond with valid JSON only:\n{"
)
PROMPTS = {"prose": PROMPT_PROSE, "code": PROMPT_CODE, "json": PROMPT_JSON}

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

def wait_quiet_cpu(thresh=0.25, max_wait_s=600):
    t0 = time.time()
    while True:
        l1, full = read_loadavg()
        if l1 < thresh:
            return full, time.time() - t0
        if time.time() - t0 >= max_wait_s:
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
    res = {"stdout": p.stdout}
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            for tok in line.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    try:
                        res[k] = float(v) if "." in v else int(v)
                    except ValueError:
                        res[k] = v
        elif line.startswith("LOAD_MS "):
            for tok in line.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    res[k] = float(v)
        elif line.startswith("TOKENS "):
            res["tokens"] = [int(x) for x in line.split()[1:]]
    for line in p.stderr.splitlines():
        if "drafted=" in line and "accepted=" in line:
            for m in re.finditer(r"(\w+)=(\d+)", line):
                res["spec_" + m.group(1)] = int(m.group(2))
    return res

def run_llama_bench(cpus, p_tok, n_tok, threads):
    cmd = [
        "taskset", "-c", cpus,
        f"{LBIN}/llama-bench", "-m", M_GGUF,
        "-p", str(p_tok), "-n", str(n_tok), "-t", str(threads),
        "-r", "1", "-o", "json"
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    arr = json.loads(p.stdout)
    row = arr[0]
    return {"tps": float(row["avg_ts"]), "ns": float(row["avg_ns"])}

def run_llama_lookup(dom, n_gen=64):
    cmd = [
        "taskset", "-c", "0,2",
        f"{LBIN}/llama-lookup", "-m", M_GGUF,
        "-t", "2", "-n", str(n_gen), "--spec-draft-n-max", "8",
        "-p", PROMPTS[dom]
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    txt = p.stdout
    err = p.stderr
    res = {"text_sample": txt[:240]}
    m_dec = re.search(r"decoded\s+\d+\s+tokens\s+in\s+([0-9.]+)\s+seconds,\s+speed:\s+([0-9.]+)\s+t/s", err)
    if m_dec:
        res["decode_ms"] = float(m_dec.group(1)) * 1000.0
        res["decode_tps"] = float(m_dec.group(2))
    m_d = re.search(r"n_drafted\s*=\s*(\d+)", err)
    m_a = re.search(r"n_accept\s*=\s*(\d+)", err)
    if m_d:
        res["spec_drafted"] = int(m_d.group(1))
    if m_a:
        res["spec_accepted"] = int(m_a.group(1))
    return res

def main():
    lock_fd = open("/tmp/asi_bench.lock", "w")
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    try:
        load_str, waited = wait_quiet_cpu(0.25, 600)
        mhz_before = read_cpu_mhz()
        print(f"QUIET_CPU loadavg='{load_str}' waited_s={waited:.1f} mhz={mhz_before}", flush=True)

        # Warm page cache for in-RAM baselines
        for mp in [M_GGUF, M_Q6K, M_V26, M_V27]:
            subprocess.run(["sh", "-c", f"cat {mp} > /dev/null"], check=True)

        out = {
            "loadavg_before": load_str,
            "waited_s": waited,
            "cpu_mhz_before": mhz_before,
        }

        env_s0_v26 = {"LILA_ASI_LMHEAD_MODE": "1bit1024", "LILA_ASI_LMHEAD_K": "2048", "LILA_ASI_SPECULATIVE": "0", "LILA_ASI_FFN_SPARSE_KEEP": "0.5"}
        env_s0_v27 = {"LILA_ASI_LMHEAD_MODE": "1bit1024", "LILA_ASI_LMHEAD_K": "2048", "LILA_ASI_SPECULATIVE": "0", "LILA_ASI_FFN_SPARSE_KEEP": "1.0"}
        env_s1_v26 = {"LILA_ASI_LMHEAD_MODE": "1bit1024", "LILA_ASI_LMHEAD_K": "2048", "LILA_ASI_SPECULATIVE": "1", "LILA_ASI_SPEC_STATS": "1", "LILA_ASI_FFN_SPARSE_KEEP": "0.5"}
        env_s1_v27 = {"LILA_ASI_LMHEAD_MODE": "1bit1024", "LILA_ASI_LMHEAD_K": "2048", "LILA_ASI_SPECULATIVE": "1", "LILA_ASI_SPEC_STATS": "1", "LILA_ASI_FFN_SPARSE_KEEP": "1.0"}

        # 0. B=1 vs B=2 vs B=3 on v27_ab_rowmajor.asi (N=5, 2T, SPEC=1 with FORCE_K=0,1,2)
        print("=== 2C.0 B=1 vs B=2 vs B=3 on v27_ab_rowmajor.asi ===", flush=True)
        b_res = {}
        ref_toks = {}
        for dom in DOMAINS:
            e0 = dict(env_s1_v27, LILA_ASI_SPEC_FORCE_K="0")
            r0 = run_asi(["taskset", "-c", "0,2", H_B3, "decode", M_V27, "--threads", "2", "--n-gen", "64", "--domain", dom, "--print-tokens"], e0)
            ref_toks[dom] = r0["tokens"]
        for k_val, b_lbl in [("0", "B=1"), ("1", "B=2"), ("2", "B=3")]:
            vals, acc_d, acc_a, mm = [], 0, 0, 0
            ek = dict(env_s1_v27, LILA_ASI_SPEC_FORCE_K=k_val)
            # 1 warmup
            run_asi(["taskset", "-c", "0,2", H_B3, "decode", M_V27, "--threads", "2", "--n-gen", "64", "--domain", "code"], ek)
            for i in range(6):
                dom = DOMAINS[i % 3]
                r = run_asi(["taskset", "-c", "0,2", H_B3, "decode", M_V27, "--threads", "2", "--n-gen", "64", "--domain", dom, "--print-tokens"], ek)
                vals.append(r["decode_tps"])
                acc_d += r.get("spec_drafted", 0)
                acc_a += r.get("spec_accepted", 0)
                if r["tokens"] != ref_toks[dom]:
                    mm += 1
            b_res[b_lbl] = {"tps": summarize(vals), "drafted": acc_d, "accepted": acc_a, "parity_mismatches": mm}
            print(f"  {b_lbl}: med={b_res[b_lbl]['tps']['median']:.3f} tok/s accept={acc_a}/{acc_d} mismatches={mm}", flush=True)
        out["b3_check"] = b_res

        # 1. Table 1: Cold & Warm Load Time (N=15, 2T)
        print("=== 2C.1 Table 1: Cold & Warm Load Time (N=15) ===", flush=True)
        load_arms = [
            ("llama_q4km_mmap", [f"{RDIR}/load_bench_llama", M_GGUF, "--mmap"]),
            ("v26_q6k",         [f"{RDIR}/load_bench_asi", SO_V26, M_Q6K]),
            ("v26_q4r_col50",   [f"{RDIR}/load_bench_asi", SO_V26, M_V26]),
            ("v27_q6k",         [f"{RDIR}/load_bench_asi", SO_V27, M_Q6K]),
            ("v27_q4r_rm100",   [f"{RDIR}/load_bench_asi", SO_V27, M_V27]),
        ]
        t1_warm = {k: [] for k, _ in load_arms}
        t1_cold = {k: [] for k, _ in load_arms}
        for w in range(2):
            for _, cmd in load_arms:
                run_asi(["taskset", "-c", "0,2"] + cmd, {})
        for i in range(15):
            order = load_arms if (i % 2 == 0) else list(reversed(load_arms))
            for k, cmd in order:
                r = run_asi(["taskset", "-c", "0,2"] + cmd, {})
                t1_warm[k].append(r["total_ms"])
        for i in range(15):
            order = load_arms if (i % 2 == 0) else list(reversed(load_arms))
            for k, cmd in order:
                r = run_asi(["taskset", "-c", "0,2"] + cmd + ["--cold"], {})
                t1_cold[k].append(r["total_ms"])
        out["table1_load_ms"] = {
            "warm": {k: summarize(v) for k, v in t1_warm.items()},
            "cold": {k: summarize(v) for k, v in t1_cold.items()},
        }
        for k, _ in load_arms:
            print(f"  Load {k}: warm_med={out['table1_load_ms']['warm'][k]['median']:.2f} ms, cold_med={out['table1_load_ms']['cold'][k]['median']:.2f} ms", flush=True)

        # Re-warm page cache
        for mp in [M_GGUF, M_Q6K, M_V26, M_V27]:
            subprocess.run(["sh", "-c", f"cat {mp} > /dev/null"], check=True)

        # 2. Table 2: Prefill pp128 (2T & 4T, N=15)
        print("=== 2C.2 Table 2: Prefill pp128 (2T & 4T, N=15) ===", flush=True)
        t2_res = {}
        for threads, cpus in [(2, "0,2"), (4, "0,1,2,3")]:
            arms = [
                ("llama_q4km",    lambda t=threads, c=cpus: run_llama_bench(c, 128, 0, t)["tps"]),
                ("v26_q6k",       lambda t=threads, c=cpus: run_asi(["taskset", "-c", c, H_V26, "prefill", M_Q6K, "--threads", str(t), "--n-prompt", "128"], env_s0_v26)["prefill_tps"]),
                ("v26_q4r_col50", lambda t=threads, c=cpus: run_asi(["taskset", "-c", c, H_V26, "prefill", M_V26, "--threads", str(t), "--n-prompt", "128"], env_s0_v26)["prefill_tps"]),
                ("v27_q6k",       lambda t=threads, c=cpus: run_asi(["taskset", "-c", c, H_V27, "prefill", M_Q6K, "--threads", str(t), "--n-prompt", "128"], env_s0_v27)["prefill_tps"]),
                ("v27_q4r_rm100", lambda t=threads, c=cpus: run_asi(["taskset", "-c", c, H_V27, "prefill", M_V27, "--threads", str(t), "--n-prompt", "128"], env_s0_v27)["prefill_tps"]),
            ]
            for w in range(2):
                for _, fn in arms:
                    fn()
            vals = {k: [] for k, _ in arms}
            for i in range(15):
                order = arms if (i % 2 == 0) else list(reversed(arms))
                for k, fn in order:
                    vals[k].append(fn())
            t2_res[f"{threads}T"] = {k: summarize(v) for k, v in vals.items()}
            for k, _ in arms:
                print(f"  pp128 {threads}T {k}: med={t2_res[f'{threads}T'][k]['median']:.2f} tok/s", flush=True)
        out["table2_prefill_pp128"] = t2_res

        # 3. Table 3: Pure B=1 Decode (SPEC=0, 2T, N=15)
        print("=== 2C.3 Table 3: Pure B=1 Decode (SPEC=0, 2T, N=15) ===", flush=True)
        d_arms = [
            ("llama_q4km",    lambda dom: run_llama_bench("0,2", 0, 64, 2)),
            ("v26_q6k",       lambda dom: run_asi(["taskset", "-c", "0,2", H_V26, "decode", M_Q6K, "--threads", "2", "--n-gen", "64", "--domain", dom], env_s0_v26)),
            ("v26_q4r_col50", lambda dom: run_asi(["taskset", "-c", "0,2", H_V26, "decode", M_V26, "--threads", "2", "--n-gen", "64", "--domain", dom], env_s0_v26)),
            ("v27_q6k",       lambda dom: run_asi(["taskset", "-c", "0,2", H_V27, "decode", M_Q6K, "--threads", "2", "--n-gen", "64", "--domain", dom], env_s0_v27)),
            ("v27_q4r_rm100", lambda dom: run_asi(["taskset", "-c", "0,2", H_V27, "decode", M_V27, "--threads", "2", "--n-gen", "64", "--domain", dom], env_s0_v27)),
        ]
        for w in range(2):
            for _, fn in d_arms:
                fn(DOMAINS[w % 3])
        d_tps = {k: [] for k, _ in d_arms}
        d_rss = {k: [] for k, _ in d_arms}
        for i in range(15):
            dom = DOMAINS[i % 3]
            order = d_arms if (i % 2 == 0) else list(reversed(d_arms))
            for k, fn in order:
                r = fn(dom)
                t = r["tps"] if k == "llama_q4km" else r["decode_tps"]
                d_tps[k].append(t)
                if "rss_mib" in r:
                    d_rss[k].append(r["rss_mib"])
        out["table3_decode_b1"] = {
            k: {
                "tps": summarize(d_tps[k]),
                "ms_per_tok_med": 1000.0 / statistics.median(d_tps[k]),
                "rss_mib_med": statistics.median(d_rss[k]) if d_rss[k] else None,
            }
            for k, _ in d_arms
        }
        for k, _ in d_arms:
            print(f"  B=1 {k}: med={out['table3_decode_b1'][k]['tps']['median']:.3f} tok/s ({out['table3_decode_b1'][k]['ms_per_tok_med']:.1f} ms/tok)", flush=True)

        # 4. Table 4: Speculative Decode (SPEC=1, 2T, N=15 across 3 real prompts)
        print("=== 2C.4 Table 4: Speculative Decode (SPEC=1, 2T, N=15) ===", flush=True)
        s_arms = [
            ("llama_lookup_q4km", lambda dom: run_llama_lookup(dom, 64)),
            ("v26_q6k",           lambda dom: run_asi(["taskset", "-c", "0,2", H_V26, "decode", M_Q6K, "--threads", "2", "--n-gen", "64", "--domain", dom], env_s1_v26)),
            ("v26_q4r_col50",     lambda dom: run_asi(["taskset", "-c", "0,2", H_V26, "decode", M_V26, "--threads", "2", "--n-gen", "64", "--domain", dom], env_s1_v26)),
            ("v27_q6k",           lambda dom: run_asi(["taskset", "-c", "0,2", H_V27, "decode", M_Q6K, "--threads", "2", "--n-gen", "64", "--domain", dom], env_s1_v27)),
            ("v27_q4r_rm100",     lambda dom: run_asi(["taskset", "-c", "0,2", H_V27, "decode", M_V27, "--threads", "2", "--n-gen", "64", "--domain", dom], env_s1_v27)),
        ]
        for w in range(2):
            for _, fn in s_arms:
                fn(DOMAINS[w % 3])
        s_tps = {k: [] for k, _ in s_arms}
        s_draft = {k: 0 for k, _ in s_arms}
        s_acc = {k: 0 for k, _ in s_arms}
        s_rss = {k: [] for k, _ in s_arms}
        s_samples = {}
        for i in range(15):
            dom = DOMAINS[i % 3]
            order = s_arms if (i % 2 == 0) else list(reversed(s_arms))
            for k, fn in order:
                r = fn(dom)
                if "decode_tps" in r:
                    s_tps[k].append(r["decode_tps"])
                s_draft[k] += r.get("spec_drafted", 0)
                s_acc[k] += r.get("spec_accepted", 0)
                if "rss_mib" in r:
                    s_rss[k].append(r["rss_mib"])
                if k == "llama_lookup_q4km" and dom not in s_samples:
                    s_samples[dom] = r.get("text_sample", "")
        out["table4_spec_decode"] = {
            k: {
                "tps": summarize(s_tps[k]),
                "drafted": s_draft[k],
                "accepted": s_acc[k],
                "accept_pct": (100.0 * s_acc[k] / s_draft[k]) if s_draft[k] > 0 else 0.0,
                "rss_mib_med": statistics.median(s_rss[k]) if s_rss[k] else None,
            }
            for k, _ in s_arms
        }
        out["llama_lookup_08b_samples"] = s_samples
        for k, _ in s_arms:
            print(f"  SPEC {k}: med={out['table4_spec_decode'][k]['tps'].get('median', 0):.3f} tok/s accept={out['table4_spec_decode'][k]['accept_pct']:.2f}% ({s_acc[k]}/{s_draft[k]})", flush=True)

        # 5. Quality Gate (>= 2048 tokens)
        print("=== 2C.5 Quality Gate (>= 2048 tokens + Parity) ===", flush=True)
        subprocess.run(["python3", f"{V27D}/run_quality_gates.py"], check=False)
        if os.path.exists(f"{V27D}/quality_results.json"):
            with open(f"{V27D}/quality_results.json") as f:
                out["quality_gates"] = json.load(f)

        _, load_after = read_loadavg()
        out["loadavg_after"] = load_after
        out["cpu_mhz_after"] = read_cpu_mhz()

        with open(f"{RDIR}/step7_08b_results.json", "w") as f:
            json.dump(out, f, indent=2)
        print("STEP7_08B_COMPLETE", flush=True)
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()

if __name__ == "__main__":
    main()
