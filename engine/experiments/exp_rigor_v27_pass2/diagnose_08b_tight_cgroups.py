#!/usr/bin/env python3
"""
Step 1: Reliable Per-Cgroup Telemetry Diagnosis of Tight 0.8B Cases
Polls cgroup v2 memory.{current,peak,events,stat} from the parent process every 25ms
using a deterministic --unit=<scope_name> so telemetry is captured even on OOM kill.
Zero edits to asi_planner.c or production code.
"""

import glob
import json
import os
import re
import subprocess
import sys
import time

P2 = "/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2"
LBIN = "/home/ticket/workspaces/lila/source/engine/experiments/exp_llama_baseline/llama.cpp/build/bin"
GGUF_08B = "/mnt/c/Workstation/AI-Models/Language/Qwen/qwen3.5-0.8B-heretic/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf"
ASI_08B = "/tmp/p2_08b_patha_q4km.asi"
PROMPT_FILE = "/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27/prompts/prose.txt"
OUT_JSON = f"{P2}/logs/diag_08b_tight_cgroups.json"


def ensure_asi():
    if not os.path.exists(ASI_08B):
        subprocess.run(
            [f"{P2}/asi_convert_p2", GGUF_08B, ASI_08B, "--requant", "none", "--build-sieve"],
            check=True,
        )


def get_prompt_ids():
    out = subprocess.check_output(
        [f"{LBIN}/llama-tokenize", "-m", GGUF_08B, "-f", PROMPT_FILE, "--ids"],
        text=True, stderr=subprocess.DEVNULL,
    )
    ids = [int(x) for x in re.findall(r"-?\d+", out)]
    return ",".join(str(x) for x in ids)


def find_scope_cg_dir(unit_name):
    matches = glob.glob(f"/sys/fs/cgroup/**/{unit_name}.scope", recursive=True)
    return matches[0] if matches else None


def read_int(path):
    try:
        with open(path) as f:
            return int(f.read().strip())
    except OSError:
        return None


def read_kv(path):
    d = {}
    try:
        with open(path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 2:
                    d[parts[0]] = int(parts[1])
    except OSError:
        pass
    return d


def run_case(label, mem_limit, hog_mb, pin_mode, sieve_mode, prompt_csv):
    unit = f"asi-diag-{os.getpid()}-{label}"
    inner = [
        f"{P2}/exp_quartz_bench", "--model", ASI_08B,
        "--pin-mode", pin_mode, "--sieve", sieve_mode,
        "--max-ctx", "512", "--threads", "2", "--n-tokens", "8",
        "--prompt-tokens", prompt_csv,
    ]
    if hog_mb > 0:
        py_hog = (
            "import mmap, os, subprocess, sys; "
            f"sz={hog_mb}*1024*1024; b=mmap.mmap(-1, sz); "
            "[b.__setitem__(o, 0x5A) for o in range(0, sz, 4096)]; "
            "sys.exit(subprocess.call(sys.argv[1:]))"
        )
        wrapped = ["python3", "-c", py_hog] + inner
    else:
        wrapped = inner

    cmd = [
        "systemd-run", "--user", "--scope", f"--unit={unit}",
        "-p", f"MemoryMax={mem_limit}", "-p", "MemorySwapMax=0",
        "--", "taskset", "-c", "0,2",
    ] + wrapped

    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")

    cg_dir = None
    peak_seen = 0
    last_stat = {}
    last_events = {}
    samples = []

    while proc.poll() is None:
        if cg_dir is None:
            cg_dir = find_scope_cg_dir(unit)
        if cg_dir and os.path.exists(cg_dir):
            cur = read_int(f"{cg_dir}/memory.current")
            pk = read_int(f"{cg_dir}/memory.peak")
            st = read_kv(f"{cg_dir}/memory.stat")
            ev = read_kv(f"{cg_dir}/memory.events")
            if pk is not None and pk > peak_seen:
                peak_seen = pk
            if cur is not None and cur > peak_seen:
                peak_seen = cur
            if st:
                last_stat = st
            if ev:
                last_events = ev
            if cur is not None:
                samples.append({
                    "t_ms": round((time.monotonic() - t0) * 1000.0, 1),
                    "cur_mb": round(cur / (1024 * 1024), 2),
                    "anon_mb": round(st.get("anon", 0) / (1024 * 1024), 2),
                    "file_mb": round(st.get("file", 0) / (1024 * 1024), 2),
                    "kernel_mb": round(st.get("kernel", 0) / (1024 * 1024), 2),
                    "slab_mb": round(st.get("slab", 0) / (1024 * 1024), 2),
                })
        time.sleep(0.025)

    # Final read in case scope dir still exists briefly
    if cg_dir and os.path.exists(cg_dir):
        pk = read_int(f"{cg_dir}/memory.peak")
        if pk is not None and pk > peak_seen:
            peak_seen = pk
        st = read_kv(f"{cg_dir}/memory.stat")
        ev = read_kv(f"{cg_dir}/memory.events")
        if st:
            last_stat = st
        if ev:
            last_events = ev

    out, _ = proc.communicate()
    wall_ms = (time.monotonic() - t0) * 1000.0

    # Capture systemd journal for this scope + kernel OOM lines
    j_user = subprocess.run(
        ["journalctl", "--user", "-u", f"{unit}.scope", "--no-pager", "-n", "20"],
        capture_output=True, text=True, errors="replace",
    ).stdout.strip()
    j_kern = ""
    if proc.returncode != 0:
        j_kern = subprocess.run(
            ["journalctl", "-k", "--since", "-20s", "--no-pager", "-n", "25"],
            capture_output=True, text=True, errors="replace",
        ).stdout.strip()

    dec_line = next((ln for ln in out.splitlines() if ln.startswith("PLANNER_DECISION ")), "")
    init_line = next((ln for ln in out.splitlines() if ln.startswith("INIT done ")), "")
    q_line = next((ln for ln in out.splitlines() if ln.startswith("QUARTZ_RESULT ")), "")

    peak_sample = max(samples, key=lambda s: s["cur_mb"]) if samples else {}
    return {
        "label": label,
        "mem_limit": mem_limit,
        "hog_mb": hog_mb,
        "pin_mode": pin_mode,
        "sieve_mode": sieve_mode,
        "rc": proc.returncode,
        "wall_ms": round(wall_ms, 2),
        "cg_dir_found": cg_dir is not None,
        "peak_mb": round(peak_seen / (1024 * 1024), 2),
        "peak_sample": peak_sample,
        "last_events": last_events,
        "last_stat_mb": {k: round(last_stat.get(k, 0) / (1024 * 1024), 2) for k in ("anon", "file", "kernel", "slab", "pgtables")},
        "planner_decision": dec_line,
        "init_line": init_line,
        "quartz_result": q_line,
        "journal_user": j_user,
        "journal_kern": j_kern,
        "n_samples": len(samples),
    }


def main():
    os.makedirs(f"{P2}/logs", exist_ok=True)
    ensure_asi()
    prompt_csv = get_prompt_ids()

    matrix = [
        ("850M_auto_sieve1bit", "850M", 0, "auto", "1bit"),
        ("850M_auto_sieveoff", "850M", 0, "auto", "off"),
        ("850M_off_sieve1bit", "850M", 0, "off", "1bit"),
        ("850M_off_sieveoff", "850M", 0, "off", "off"),
        ("1200M_hog300_auto_sieve1bit", "1200M", 300, "auto", "1bit"),
        ("1200M_hog300_auto_sieveoff", "1200M", 300, "auto", "off"),
        ("1200M_hog300_off_sieve1bit", "1200M", 300, "off", "1bit"),
        ("1200M_hog300_off_sieveoff", "1200M", 300, "off", "off"),
        ("2G_off_sieve1bit", "2G", 0, "off", "1bit"),
        ("2G_off_sieveoff", "2G", 0, "off", "off"),
    ]

    results = []
    for label, lim, hog, pm, sm in matrix:
        r = run_case(label, lim, hog, pm, sm, prompt_csv)
        results.append(r)
        print(
            f"{label}: rc={r['rc']} peak={r['peak_mb']}MiB "
            f"(peak_anon={r['peak_sample'].get('anon_mb')} file={r['peak_sample'].get('file_mb')} "
            f"kern={r['peak_sample'].get('kernel_mb')}) events={r['last_events']}",
            flush=True,
        )
        if r["planner_decision"]:
            print(f"  {r['planner_decision']}", flush=True)

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print("DIAG_08B_COMPLETE", flush=True)


if __name__ == "__main__":
    main()

