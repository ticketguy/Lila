#!/usr/bin/env python3
"""
Suite A: Matched 0.8B Comparison (Production ASI v2.6 vs Candidate ASI v2.7 vs llama.cpp)
+ Adaptive Pinning Multi-Budget & Memory-Pressure Verification.
Zero edits to production source/engine/.
"""

import json
import os
import random
import re
import statistics
import subprocess
import sys
import time

P2 = "/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2"
LBIN = "/home/ticket/workspaces/lila/source/engine/experiments/exp_llama_baseline/llama.cpp/build/bin"
GGUF_08B = "/mnt/c/Workstation/AI-Models/Language/Qwen/qwen3.5-0.8B-heretic/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf"
ASI_08B = "/tmp/p2_08b_patha_q4km.asi"
PROMPT_FILE = "/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27/prompts/prose.txt"
WRAPPER_PY = "/tmp/p2_cg_wrap_08b.py"
OUT_JSON = f"{P2}/logs/adaptive_suite_08b.json"

CG_WRAPPER_CODE = r"""#!/usr/bin/env python3
import json, mmap, os, resource, subprocess, sys, threading, time

hog_mb = int(os.environ.get("ASI_MEM_HOG_MB", "0"))
hog_buf = None
if hog_mb > 0:
    sz = hog_mb * 1024 * 1024
    hog_buf = mmap.mmap(-1, sz)
    for off in range(0, sz, 4096):
        hog_buf[off] = 0x5A

cmd = sys.argv[1:]
io_snap = {}
stop_ev = threading.Event()

def poll_io(pid):
    path = f"/proc/{pid}/io"
    while not stop_ev.is_set():
        try:
            with open(path, "r") as f:
                snap = {}
                for line in f:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        snap[k.strip()] = int(v.strip())
                if snap:
                    io_snap.update(snap)
        except OSError:
            break
        time.sleep(0.02)

t0 = time.monotonic()
proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
th = threading.Thread(target=poll_io, args=(proc.pid,), daemon=True)
th.start()
out, _ = proc.communicate()
stop_ev.set()
th.join(timeout=1.0)
wall_ms = (time.monotonic() - t0) * 1000.0

ru = resource.getrusage(resource.RUSAGE_CHILDREN)
cg_peak_bytes = None
oom_kill = 0
try:
    with open("/proc/self/cgroup", "r") as f:
        for line in f:
            parts = line.strip().split(":", 2)
            if len(parts) == 3:
                cg_rel = parts[2]
                p = f"/sys/fs/cgroup{cg_rel}/memory.peak"
                if os.path.exists(p):
                    with open(p, "r") as mf:
                        cg_peak_bytes = int(mf.read().strip())
                pe = f"/sys/fs/cgroup{cg_rel}/memory.events"
                if os.path.exists(pe):
                    with open(pe, "r") as ef:
                        for el in ef:
                            if el.startswith("oom_kill "):
                                oom_kill = int(el.split()[1])
                break
except OSError:
    pass

sys.stdout.write(out)
if out and not out.endswith("\n"):
    sys.stdout.write("\n")
print("CG_TELEM " + json.dumps({
    "rc": proc.returncode,
    "wall_ms": wall_ms,
    "io": io_snap,
    "ru_majflt": ru.ru_majflt,
    "ru_maxrss_kb": ru.ru_maxrss,
    "cg_peak_bytes": cg_peak_bytes,
    "oom_kill": oom_kill,
}))
sys.exit(proc.returncode)
"""


def get_prompt_ids():
    out = subprocess.check_output(
        [f"{LBIN}/llama-tokenize", "-m", GGUF_08B, "-f", PROMPT_FILE, "--ids"],
        text=True, stderr=subprocess.DEVNULL,
    )
    ids = [int(x) for x in re.findall(r"-?\d+", out)]
    return ",".join(str(x) for x in ids), len(ids)


def read_pswpout():
    with open("/proc/vmstat") as f:
        for line in f:
            if line.startswith("pswpout "):
                return int(line.split()[1])
    return 0


def run_cg(inner_cmd, mem_limit="2G", hog_mb=0):
    sw0 = read_pswpout()
    env = os.environ.copy()
    env["ASI_MEM_HOG_MB"] = str(hog_mb)
    cmd = [
        "systemd-run", "--user", "--scope",
        "-p", f"MemoryMax={mem_limit}", "-p", "MemorySwapMax=0",
        "--", "taskset", "-c", "0,2",
        "python3", WRAPPER_PY,
    ] + inner_cmd
    res = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace")
    sw1 = read_pswpout()
    combined = (res.stdout or "") + "\n" + (res.stderr or "")
    telem = {}
    for line in combined.splitlines():
        if line.startswith("CG_TELEM "):
            try:
                telem = json.loads(line[len("CG_TELEM "):])
            except json.JSONDecodeError:
                pass
    return {
        "rc": res.returncode,
        "pswpout_delta": sw1 - sw0,
        "telem": telem,
        "output": combined,
    }


def parse_kv_line(output, prefix):
    for line in output.splitlines():
        if line.startswith(prefix):
            kv = {}
            for tok in line[len(prefix):].split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    kv[k] = v
            return kv
    return None


def parse_llama(output):
    n_prompt, prompt_ms, prompt_tps = None, None, None
    n_gen, decode_ms, decode_tps = None, None, None
    m_p = re.search(r"prompt eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*tokens", output)
    if m_p:
        prompt_ms = float(m_p.group(1))
        n_prompt = int(m_p.group(2))
        if prompt_ms > 0:
            prompt_tps = n_prompt / (prompt_ms / 1000.0)
    m_g = re.search(r"(?<!prompt )eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*runs", output)
    if m_g:
        decode_ms = float(m_g.group(1))
        n_gen = int(m_g.group(2))
        if decode_ms > 0:
            decode_tps = n_gen / (decode_ms / 1000.0)
    return {
        "n_prompt": n_prompt, "prompt_ms": prompt_ms, "prompt_tps": prompt_tps,
        "n_gen": n_gen, "decode_ms": decode_ms, "decode_tps": decode_tps,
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
        "median_ratio": statistics.median(x / y for x, y in zip(xs, ys)),
        "ci95_lo": ratios[int(0.025 * len(ratios))],
        "ci95_hi": ratios[int(0.975 * len(ratios))],
    }


def main():
    os.makedirs(f"{P2}/logs", exist_ok=True)
    with open(WRAPPER_PY, "w") as f:
        f.write(CG_WRAPPER_CODE)

    prompt_csv, n_prompt = get_prompt_ids()
    print(f"0.8B prose.txt n_prompt={n_prompt}", flush=True)

    results = {
        "n_prompt": n_prompt,
        "prompt_csv": prompt_csv,
        "decode_rounds": [],
        "ttft_rounds": [],
        "adaptive_budgets": [],
        "summary": {},
    }

    arms = {
        "llama": [
            f"{LBIN}/llama-completion", "-m", GGUF_08B,
            "--no-repack", "-lm", "mmap", "-t", "2", "-c", "512",
            "-f", PROMPT_FILE, "-n", "64", "-no-cnv", "--no-display-prompt",
            "--simple-io", "--temp", "0", "--no-warmup", "--perf",
        ],
        "prod_asi": [
            f"{P2}/prod_baseline/ab_harness_prod", "--model", ASI_08B,
            "--prompt-tokens", prompt_csv, "--n-gen", "64", "--max-ctx", "512", "--threads", "2", "--print-tokens",
        ],
        "cand_asi": [
            f"{P2}/fix_08b/ab_harness_cand", "--model", ASI_08B,
            "--prompt-tokens", prompt_csv, "--n-gen", "64", "--max-ctx", "512", "--threads", "2", "--print-tokens",
        ],
    }

    orders = [
        ["llama", "prod_asi", "cand_asi"],
        ["prod_asi", "cand_asi", "llama"],
        ["cand_asi", "llama", "prod_asi"],
    ]

    print("=== Suite A.1: 0.8B 3-Way Matched Decode (N=9 counterbalanced, n_gen=64, 2G cgroup) ===", flush=True)
    for rnd in range(9):
        order = orders[rnd % 3]
        row = {"round": rnd + 1, "order": order, "arms": {}}
        for name in order:
            r = run_cg(arms[name], mem_limit="2G")
            t = r["telem"]
            if name == "llama":
                p = parse_llama(r["output"])
            else:
                kv = parse_kv_line(r["output"], "AB_RESULT ")
                p = {
                    "n_prompt": int(kv["p_len"]),
                    "n_gen": int(kv["n_gen"]),
                    "load_s": float(kv["load_s"]),
                    "prefill_s": float(kv["prefill_s"]),
                    "prefill_tps": float(kv["prefill_tps"]),
                    "decode_s": float(kv["decode_s"]),
                    "decode_tps": float(kv["decode_tps"]),
                    "total_s": float(kv["total_s"]),
                    "tokens": kv.get("tokens", ""),
                }
            row["arms"][name] = {
                "rc": r["rc"],
                "wall_ms": t.get("wall_ms"),
                "proc_read_bytes": t.get("io", {}).get("read_bytes", 0),
                "cg_peak_bytes": t.get("cg_peak_bytes"),
                "majflt": t.get("ru_majflt"),
                "pswpout_delta": r["pswpout_delta"],
                "oom_kill": t.get("oom_kill", 0),
                "parsed": p,
            }
        # Verify prod_asi == cand_asi parity
        toks_p = row["arms"]["prod_asi"]["parsed"].get("tokens", "")
        toks_c = row["arms"]["cand_asi"]["parsed"].get("tokens", "")
        row["parity_prod_cand"] = (toks_p == toks_c and len(toks_p) > 0)
        results["decode_rounds"].append(row)
        print(
            f"  R{rnd+1} ({','.join(order)}): "
            f"llama={row['arms']['llama']['parsed']['decode_tps']:.3f} "
            f"prod={row['arms']['prod_asi']['parsed']['decode_tps']:.3f} "
            f"cand={row['arms']['cand_asi']['parsed']['decode_tps']:.3f} tok/s "
            f"parity={row['parity_prod_cand']}",
            flush=True,
        )

    print("=== Suite A.2: 0.8B 3-Way Matched TTFT (N=6 counterbalanced, n_gen=1, 2G cgroup) ===", flush=True)
    ttft_arms = {
        "llama": [
            f"{LBIN}/llama-completion", "-m", GGUF_08B,
            "--no-repack", "-lm", "mmap", "-t", "2", "-c", "512",
            "-f", PROMPT_FILE, "-n", "1", "-no-cnv", "--no-display-prompt",
            "--simple-io", "--temp", "0", "--no-warmup", "--perf",
        ],
        "prod_asi": [
            f"{P2}/prod_baseline/ab_harness_prod", "--model", ASI_08B,
            "--prompt-tokens", prompt_csv, "--n-gen", "1", "--max-ctx", "512", "--threads", "2", "--print-tokens",
        ],
        "cand_asi": [
            f"{P2}/fix_08b/ab_harness_cand", "--model", ASI_08B,
            "--prompt-tokens", prompt_csv, "--n-gen", "1", "--max-ctx", "512", "--threads", "2", "--print-tokens",
        ],
    }
    for rnd in range(6):
        order = orders[rnd % 3]
        row = {"round": rnd + 1, "order": order, "arms": {}}
        for name in order:
            r = run_cg(ttft_arms[name], mem_limit="2G")
            t = r["telem"]
            row["arms"][name] = {
                "rc": r["rc"],
                "wall_ms": t.get("wall_ms"),
                "cg_peak_bytes": t.get("cg_peak_bytes"),
                "oom_kill": t.get("oom_kill", 0),
            }
        results["ttft_rounds"].append(row)
        print(
            f"  TTFT R{rnd+1}: llama={row['arms']['llama']['wall_ms']:.1f}ms "
            f"prod={row['arms']['prod_asi']['wall_ms']:.1f}ms "
            f"cand={row['arms']['cand_asi']['wall_ms']:.1f}ms",
            flush=True,
        )

    print("=== Suite A.3: 0.8B Adaptive Pinning Across Cgroups & Memory Pressure (exp_quartz_bench --pin-mode auto) ===", flush=True)
    cases = [
        ("850M", "850M", 0, 850 * 1024 * 1024),
        ("1G", "1G", 0, 1024 * 1024 * 1024),
        ("2G", "2G", 0, 2 * 1024 * 1024 * 1024),
        ("1200M_hog300M", "1200M", 300, 1200 * 1024 * 1024),
    ]
    ref_toks = None
    for label, lim, hog_mb, lim_bytes in cases:
        cmd = [
            f"{P2}/exp_quartz_bench", "--model", ASI_08B,
            "--pin-mode", "auto", "--max-ctx", "512", "--threads", "2",
            "--n-tokens", "8", "--prompt-tokens", prompt_csv,
        ]
        r = run_cg(cmd, mem_limit=lim, hog_mb=hog_mb)
        t = r["telem"]
        q = parse_kv_line(r["output"], "QUARTZ_RESULT ")
        dec_line = next((ln for ln in r["output"].splitlines() if ln.startswith("PLANNER_DECISION ")), "")
        toks = q.get("tokens", "") if q else ""
        if ref_toks is None and toks:
            ref_toks = toks
        entry = {
            "label": label,
            "limit": lim,
            "limit_bytes": lim_bytes,
            "hog_mb": hog_mb,
            "rc": r["rc"],
            "oom_kill": t.get("oom_kill", 0),
            "cg_peak_bytes": t.get("cg_peak_bytes"),
            "planner_decision": dec_line,
            "pinned_bytes": int(q["pinned_bytes"]) if q else None,
            "tok_s": float(q["tok_s"]) if q else None,
            "tokens": toks,
            "parity_ok": (toks == ref_toks and len(toks) > 0),
        }
        results["adaptive_budgets"].append(entry)
        cg_mib = (entry['cg_peak_bytes'] / (1024 * 1024)) if entry['cg_peak_bytes'] is not None else -1.0
        pin_mib = (entry['pinned_bytes'] / (1024 * 1024)) if entry['pinned_bytes'] is not None else -1.0
        print(
            f"  {label}: rc={entry['rc']} oom={entry['oom_kill']} "
            f"cg_peak={cg_mib:.1f}MiB "
            f"pinned={pin_mib:.1f}MiB "
            f"tok_s={entry['tok_s']} parity={entry['parity_ok']}",
            flush=True,
        )

    cand_tps = [r["arms"]["cand_asi"]["parsed"]["decode_tps"] for r in results["decode_rounds"]]
    prod_tps = [r["arms"]["prod_asi"]["parsed"]["decode_tps"] for r in results["decode_rounds"]]
    llama_tps = [r["arms"]["llama"]["parsed"]["decode_tps"] for r in results["decode_rounds"]]
    results["summary"] = {
        "decode_tps_median": {
            "llama": statistics.median(llama_tps),
            "prod_asi": statistics.median(prod_tps),
            "cand_asi": statistics.median(cand_tps),
        },
        "cand_vs_prod_ci": bootstrap_ratio_ci(cand_tps, prod_tps),
        "cand_vs_llama_ci": bootstrap_ratio_ci(cand_tps, llama_tps),
        "ttft_ms_median": {
            "llama": statistics.median(r["arms"]["llama"]["wall_ms"] for r in results["ttft_rounds"]),
            "prod_asi": statistics.median(r["arms"]["prod_asi"]["wall_ms"] for r in results["ttft_rounds"]),
            "cand_asi": statistics.median(r["arms"]["cand_asi"]["wall_ms"] for r in results["ttft_rounds"]),
        },
        "decode_parity_all": all(r["parity_prod_cand"] for r in results["decode_rounds"]),
        "adaptive_all_zero_oom": all(e["rc"] == 0 and e["oom_kill"] == 0 and e["parity_ok"] for e in results["adaptive_budgets"]),
    }

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print("=== SUITE_08B_SUMMARY ===", flush=True)
    print(json.dumps(results["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
