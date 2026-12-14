#!/usr/bin/env python3
"""
Step 2: Expanded TinyLlama-1.1B-Q4_0 Benchmark (N=15 counterbalanced, n_gen=64)
Archives exit statuses, unrounded timings, whole-process I/O, cgroup peak,
raw generated tokens/text, token parity, 95% bootstrap CIs, and SHA-256 provenance.
"""

import glob
import hashlib
import json
import os
import random
import re
import statistics
import subprocess
import time

LBIN = "/home/ticket/workspaces/lila/source/engine/experiments/exp_llama_baseline/llama.cpp/build/bin"
P2 = "/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2"
GGUF = "/mnt/c/Workstation/AI-Models/Language/TinyLlama/tinyllama-1.1b-chat-v1.0.Q4_0.gguf"
ASI_Q4 = "/tmp/p2_tinyllama_q4_0.asi"
ASI_X2 = "/tmp/p2_tinyllama_q4_0x2.asi"
OUT_JSON = f"{P2}/logs/tinyllama_q4_0_bench_n15.json"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def ensure_models():
    if not os.path.exists(ASI_Q4):
        subprocess.run([f"{P2}/asi_convert_p2", GGUF, ASI_Q4, "--requant", "none"], check=True)
    if not os.path.exists(ASI_X2):
        subprocess.run([f"{P2}/asi_convert_p2", GGUF, ASI_X2, "--requant", "q4_0x2"], check=True)


def run_cg_monitored(unit, cmd):
    t0 = time.monotonic()
    full_cmd = [
        "systemd-run", "--user", "--scope", f"--unit={unit}",
        "-p", "MemoryMax=2G", "-p", "MemorySwapMax=0",
        "--", "taskset", "-c", "0,2",
    ] + cmd
    proc = subprocess.Popen(full_cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    cg_dir = None
    peak_b = 0
    events = {}
    while proc.poll() is None:
        if cg_dir is None:
            m = glob.glob(f"/sys/fs/cgroup/**/{unit}.scope", recursive=True)
            if m:
                cg_dir = m[0]
        if cg_dir and os.path.exists(cg_dir):
            try:
                with open(f"{cg_dir}/memory.peak") as f:
                    v = int(f.read().strip())
                    if v > peak_b:
                        peak_b = v
            except OSError:
                pass
            try:
                with open(f"{cg_dir}/memory.events") as f:
                    for ln in f:
                        p = ln.strip().split()
                        if len(p) == 2:
                            events[p[0]] = int(p[1])
            except OSError:
                pass
        time.sleep(0.025)
    out, _ = proc.communicate()
    wall_ms = (time.monotonic() - t0) * 1000.0
    return {
        "rc": proc.returncode,
        "wall_ms": wall_ms,
        "cg_peak_bytes": peak_b,
        "oom_kill": events.get("oom_kill", 0),
        "output": out,
    }


def parse_llama(out):
    pm = re.search(r"prompt eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*tokens", out)
    gm = re.search(r"(?<!prompt )eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*runs", out)
    prefill_s = float(pm.group(1)) / 1000.0 if pm else None
    n_prompt = int(pm.group(2)) if pm else None
    decode_s = float(gm.group(1)) / 1000.0 if gm else None
    n_runs = int(gm.group(2)) if gm else None
    decode_tps = (n_runs / decode_s) if (decode_s and decode_s > 0) else None
    # Extract generated text between 'generate:' line and 'common_perf_print:'
    gen_lines = []
    in_gen = False
    for ln in out.splitlines():
        if "I generate:" in ln:
            in_gen = True
            continue
        if in_gen:
            if "common_perf_print:" in ln or ln.startswith("0.") and "I common_" in ln:
                break
            gen_lines.append(ln)
    gen_text = "\n".join(gen_lines).strip()
    return {
        "n_prompt": n_prompt,
        "prefill_s": prefill_s,
        "decode_s": decode_s,
        "decode_tps": decode_tps,
        "gen_text": gen_text,
    }


def parse_ab(out):
    for ln in out.splitlines():
        if ln.startswith("AB_RESULT "):
            kv = dict(tok.split("=", 1) for tok in ln[len("AB_RESULT "):].split() if "=" in tok)
            return {
                "n_prompt": int(kv["p_len"]),
                "n_gen": int(kv["n_gen"]),
                "load_s": float(kv["load_s"]),
                "prefill_s": float(kv["prefill_s"]),
                "decode_s": float(kv["decode_s"]),
                "decode_tps": float(kv["decode_tps"]),
                "total_s": float(kv["total_s"]),
                "tokens": kv.get("tokens", ""),
            }
    return None


def summary_stats(vals):
    s = sorted(vals)
    q = statistics.quantiles(s, n=4)
    return {
        "n": len(s),
        "median": round(statistics.median(s), 6),
        "iqr": round(q[2] - q[0], 6),
        "min": round(s[0], 6),
        "max": round(s[-1], 6),
    }


def bootstrap_ratio_ci(xs, ys, n_resamples=10000, seed=42):
    rng = random.Random(seed)
    n = len(xs)
    ratios = []
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        mx = statistics.median(xs[i] for i in idx)
        my = statistics.median(ys[i] for i in idx)
        if my > 0:
            ratios.append(mx / my)
    ratios.sort()
    return {
        "paired_median_ratio": round(statistics.median(x / y for x, y in zip(xs, ys)), 6),
        "ci95_lo": round(ratios[int(0.025 * len(ratios))], 6),
        "ci95_hi": round(ratios[int(0.975 * len(ratios))], 6),
    }


def main():
    os.makedirs(f"{P2}/logs", exist_ok=True)
    ensure_models()
    print("Cooling down 15s after model conversion...", flush=True)
    time.sleep(15)
    t_idle0 = time.monotonic()
    while time.monotonic() - t_idle0 < 120.0:
        if float(open("/proc/loadavg").read().split()[0]) < 0.50:
            break
        time.sleep(5)
    print("Start loadavg:", open("/proc/loadavg").read().strip(), flush=True)

    provenance = {
        "tinyllama_q4_0_gguf": {"path": GGUF, "bytes": os.path.getsize(GGUF), "sha256": sha256_file(GGUF)},
        "asi_q4_0": {"path": ASI_Q4, "bytes": os.path.getsize(ASI_Q4), "sha256": sha256_file(ASI_Q4)},
        "asi_q4_0x2": {"path": ASI_X2, "bytes": os.path.getsize(ASI_X2), "sha256": sha256_file(ASI_X2)},
        "ab_harness_cand": {"sha256": sha256_file(f"{P2}/fix_08b/ab_harness_cand")},
        "liblila_asi_cand": {"sha256": sha256_file(f"{P2}/fix_08b/asi/liblila_asi.so")} if os.path.exists(f"{P2}/fix_08b/asi/liblila_asi.so") else {"note": "static_linked_into_ab_harness_cand"},
        "llama_completion": {"sha256": sha256_file(f"{LBIN}/llama-completion")},
        "asi_convert_p2": {"sha256": sha256_file(f"{P2}/asi_convert_p2")},
    }

    cmds = {
        "llama_q4_0": [
            f"{LBIN}/llama-completion", "-m", GGUF, "--no-repack", "-lm", "mmap",
            "-t", "2", "-c", "512", "-p", "Hello", "-n", "64",
            "-no-cnv", "--no-display-prompt", "--simple-io", "--temp", "0", "--no-warmup", "--perf",
        ],
        "asi_q4_0": [
            f"{P2}/fix_08b/ab_harness_cand", "--model", ASI_Q4,
            "--prompt-tokens", "1,15043", "--n-gen", "64", "--max-ctx", "512", "--threads", "2", "--print-tokens",
        ],
        "asi_q4_0x2": [
            f"{P2}/fix_08b/ab_harness_cand", "--model", ASI_X2,
            "--prompt-tokens", "1,15043", "--n-gen", "64", "--max-ctx", "512", "--threads", "2", "--print-tokens",
        ],
    }
    orders = [
        ["llama_q4_0", "asi_q4_0", "asi_q4_0x2"],
        ["asi_q4_0", "asi_q4_0x2", "llama_q4_0"],
        ["asi_q4_0x2", "llama_q4_0", "asi_q4_0"],
    ]

    rounds = []
    for r in range(15):
        if r > 0:
            time.sleep(6)
        ord_ = orders[r % 3]
        row = {"round": r + 1, "order": ord_, "loadavg": open("/proc/loadavg").read().strip(), "arms": {}}
        for k in ord_:
            res = run_cg_monitored(f"tl-{os.getpid()}-r{r+1}-{k}", cmds[k])
            parsed = parse_llama(res["output"]) if k == "llama_q4_0" else parse_ab(res["output"])
            row["arms"][k] = {
                "rc": res["rc"],
                "oom_kill": res["oom_kill"],
                "wall_ms": round(res["wall_ms"], 3),
                "cg_peak_mb": round(res["cg_peak_bytes"] / (1024 * 1024), 2),
                "parsed": parsed,
            }
        t_q4 = row["arms"]["asi_q4_0"]["parsed"]["tokens"].split(",")
        t_x2 = row["arms"]["asi_q4_0x2"]["parsed"]["tokens"].split(",")
        row["q4_0_vs_q4_0x2_exact_match"] = sum(1 for a, b in zip(t_q4, t_x2) if a == b)
        rounds.append(row)
        print(
            f"R{r+1:02d} ({','.join(ord_)}): "
            f"llama={row['arms']['llama_q4_0']['parsed']['decode_tps']:.3f} (rc={row['arms']['llama_q4_0']['rc']}) | "
            f"q4_0={row['arms']['asi_q4_0']['parsed']['decode_tps']:.3f} (rc={row['arms']['asi_q4_0']['rc']}) | "
            f"q4_0x2={row['arms']['asi_q4_0x2']['parsed']['decode_tps']:.3f} (rc={row['arms']['asi_q4_0x2']['rc']}) "
            f"match={row['q4_0_vs_q4_0x2_exact_match']}/64",
            flush=True,
        )

    l_tps = [r["arms"]["llama_q4_0"]["parsed"]["decode_tps"] for r in rounds]
    q_tps = [r["arms"]["asi_q4_0"]["parsed"]["decode_tps"] for r in rounds]
    x_tps = [r["arms"]["asi_q4_0x2"]["parsed"]["decode_tps"] for r in rounds]

    summary = {
        "n_rounds": 15,
        "all_rc_zero": all(r["arms"][k]["rc"] == 0 for r in rounds for k in cmds),
        "all_zero_oom": all(r["arms"][k]["oom_kill"] == 0 for r in rounds for k in cmds),
        "decode_tps": {
            "llama_q4_0": summary_stats(l_tps),
            "asi_q4_0": summary_stats(q_tps),
            "asi_q4_0x2": summary_stats(x_tps),
        },
        "ratios_95ci": {
            "asi_q4_0_vs_llama": bootstrap_ratio_ci(q_tps, l_tps),
            "asi_q4_0x2_vs_llama": bootstrap_ratio_ci(x_tps, l_tps),
            "asi_q4_0x2_vs_asi_q4_0": bootstrap_ratio_ci(x_tps, q_tps),
        },
        "archived_outputs_sample": {
            "llama_text": rounds[0]["arms"]["llama_q4_0"]["parsed"]["gen_text"],
            "asi_q4_0_tokens": rounds[0]["arms"]["asi_q4_0"]["parsed"]["tokens"],
            "asi_q4_0x2_tokens": rounds[0]["arms"]["asi_q4_0x2"]["parsed"]["tokens"],
        },
    }

    with open(OUT_JSON, "w") as f:
        json.dump({"provenance": provenance, "rounds": rounds, "summary": summary}, f, indent=2)
    print("=== TINYLLAMA_N15_SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    for p in (ASI_Q4, ASI_X2):
        if os.path.exists(p):
            os.remove(p)


if __name__ == "__main__":
    main()
