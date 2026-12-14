#!/usr/bin/env python3
"""
Step 4: Live Unpromoted Test on Lila (Experimental v2.7)
Runs 3 live interactive-style tests with parent-side cgroup telemetry:
1. TinyLlama-1.1B Lossless Q4_0x2 (2 GiB cgroup, ASI_DENSE_PROFILE=1)
2. Qwen3.5-0.8B Sealed 0x11 Sieve (2 GiB cgroup)
3. Quartz Adaptive Pinning on Qwen3.5-0.8B under tight 850 MiB cgroup
"""

import glob
import json
import os
import subprocess
import time

ENG = "/home/ticketlabs/workspaces/lila/source/engine"
P2 = f"{ENG}/experiments/exp_rigor_v27_pass2"
CLI = "/tmp/lila_asi_cli_v27_exp"
QUARTZ = f"{P2}/exp_quartz_bench"
TINY_GGUF = "/mnt/c/Workstation/AI-Models/Language/TinyLlama/tinyllama-1.1b-chat-v1.0.Q4_0.gguf"
TINY_ASI = "/tmp/live_tinyllama_q4_0x2.asi"
M08B_BASE = "/home/ticketlabs/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi"
M08B_SEAL = "/tmp/live_08b_sealed.asi"
OUT_JSON = f"{P2}/logs/live_v27_demo.json"


def run_cg(unit, mem_max, cmd, env=None):
    t0 = time.monotonic()
    full_cmd = [
        "systemd-run", "--user", "--scope", f"--unit={unit}",
        "-p", f"MemoryMax={mem_max}", "-p", "MemorySwapMax=0",
        "--", "taskset", "-c", "0,2",
    ] + cmd
    proc = subprocess.Popen(
        full_cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        env=env,
    )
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
        "wall_ms": round(wall_ms, 2),
        "cg_peak_mb": round(peak_b / (1024 * 1024), 2),
        "oom_kill": events.get("oom_kill", 0),
        "output": out,
    }


def main():
    os.makedirs(f"{P2}/logs", exist_ok=True)
    for p in (TINY_ASI, M08B_SEAL):
        if os.path.exists(p):
            os.remove(p)

    try:
        print("=== Preparing TinyLlama Q4_0x2 & Sealed 0.8B ===", flush=True)
        subprocess.run([f"{P2}/asi_convert_p2", TINY_GGUF, TINY_ASI], check=True)
        subprocess.run(["python3", f"{ENG}/asi/asi_sieve_seal.py", "--mode", "1bit1024", M08B_BASE, M08B_SEAL], check=True)

        time.sleep(10)
        load_start = open("/proc/loadavg").read().strip()

        env_prof = dict(os.environ)
        env_prof["ASI_DENSE_PROFILE"] = "1"

        print("=== Live Test 1: TinyLlama Q4_0x2 (2G cgroup) ===", flush=True)
        t1 = run_cg(
            f"live-tiny-{os.getpid()}", "2G",
            [
                CLI, TINY_ASI,
                "-p", "Explain in 3 short sentences how a computer uses RAM and storage to run an AI model.",
                "-n", "96", "-t", "2", "--temp", "0", "--raw-prompt",
            ],
            env=env_prof,
        )
        print(t1["output"], flush=True)

        time.sleep(6)
        print("=== Live Test 2: Qwen3.5-0.8B Sealed 0x11 Sieve (2G cgroup) ===", flush=True)
        t2 = run_cg(
            f"live-08b-{os.getpid()}", "2G",
            [
                CLI, M08B_SEAL,
                "-p", "Explain in 3 short sentences what makes a fast AI inference engine on a laptop.",
                "-n", "96", "-t", "2", "--temp", "0",
            ],
        )
        print(t2["output"], flush=True)

        time.sleep(6)
        print("=== Live Test 3: Quartz Adaptive Pinning (850M tight cgroup) ===", flush=True)
        t3 = run_cg(
            f"live-quartz-{os.getpid()}", "850M",
            [
                QUARTZ, "--model", M08B_SEAL,
                "--pin-mode", "auto", "--ram-budget-mb", "0",
                "--sieve", "1bit", "--n-tokens", "16", "--threads", "2",
                "--prompt-tokens", "7734,264,2716,10597,11782,24228,1204,6235",
            ],
        )
        print(t3["output"], flush=True)

        load_end = open("/proc/loadavg").read().strip()
        res = {
            "loadavg_start": load_start,
            "loadavg_end": load_end,
            "test1_tinyllama_q4_0x2": t1,
            "test2_qwen35_08b_sealed": t2,
            "test3_quartz_850m_auto": t3,
        }
        with open(OUT_JSON, "w") as f:
            json.dump(res, f, indent=2)
        print("LIVE_V27_DEMO_SAVED:", OUT_JSON, flush=True)
    finally:
        for p in (TINY_ASI, M08B_SEAL, CLI):
            if os.path.exists(p):
                os.remove(p)


if __name__ == "__main__":
    main()
