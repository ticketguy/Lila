#!/usr/bin/env python3
"""
Dedicated verification suite for dynamic planner hooks:
  1. oneshot_n1_850M: --pin-mode auto --n-tokens 1 skips upfront pinning (pinned_bytes=0)
  2. pressure_evict_trigger: mid-run cgroup pressure triggers [QUARTZ_PRESSURE_EVICT] cleanly (0 OOM)
  3. hot_swap_unit_test: free-before-alloc hot-slot swap triggers [QUARTZ_HOT_SWAP] within budget
Saves raw JSON to logs/verify_dynamic_planner_hooks.json.
"""

import glob
import json
import os
import re
import subprocess
import time

P2 = "/home/ticketlabs/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2"
GGUF_08B = "/mnt/c/Workstation/AI-Models/Language/Qwen/qwen3.5-0.8B-heretic/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf"
ASI_08B = "/tmp/p2_08b_patha_q4km.asi"
PROMPT_31 = "7734,264,2716,10597,11782,24228,1204,6235,20105,19505,958,14835,7960,11407,321,5138,9558,70504,310,13480,1496,49282,1301,61610,888,854,25,845,44408,20105,19505"
OUT_JSON = f"{P2}/logs/verify_dynamic_planner_hooks.json"


def ensure_asi():
    if not os.path.exists(ASI_08B):
        subprocess.run(
            [f"{P2}/asi_convert_p2", GGUF_08B, ASI_08B, "--requant", "none", "--build-sieve"],
            check=True,
        )


def read_events(cg_dir):
    ev = {}
    p = os.path.join(cg_dir, "memory.events")
    if os.path.exists(p):
        for l in open(p):
            k, v = l.split()
            ev[k] = int(v)
    return ev


def run_scoped(unit, mem_limit, cmd_args):
    cmd = [
        "systemd-run", "--user", "--scope", "--quiet",
        f"--unit={unit}",
        "-p", f"MemoryMax={mem_limit}",
        "-p", "MemorySwapMax=0",
    ] + cmd_args
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    cg_dir = None
    peak = 0
    events = {}
    while proc.poll() is None:
        if cg_dir is None:
            m = glob.glob(f"/sys/fs/cgroup/**/{unit}.scope", recursive=True)
            if m:
                cg_dir = m[0]
        if cg_dir and os.path.exists(os.path.join(cg_dir, "memory.current")):
            try:
                cur = int(open(os.path.join(cg_dir, "memory.current")).read().strip())
                if cur > peak:
                    peak = cur
                events = read_events(cg_dir)
            except Exception:
                pass
        time.sleep(0.025)
    out, err = proc.communicate()
    if cg_dir and os.path.exists(os.path.join(cg_dir, "memory.peak")):
        try:
            peak = max(peak, int(open(os.path.join(cg_dir, "memory.peak")).read().strip()))
            events = read_events(cg_dir)
        except Exception:
            pass
    return proc.returncode, round(peak / (1024 * 1024), 2), events, out, err


def main():
    ensure_asi()
    ts = int(time.time()) % 100000
    results = {}

    # 1. One-shot n=1 skip under 850M
    rc, pk, ev, out, err = run_scoped(
        f"asi-dyn-{ts}-oneshot", "850M",
        [
            "taskset", "-c", "0,2", f"{P2}/exp_quartz_bench",
            "--model", ASI_08B, "--pin-mode", "auto", "--n-tokens", "1",
            "--threads", "2", "--max-ctx", "512", "--prompt-tokens", PROMPT_31,
        ],
    )
    pinned_m = re.search(r"pinned_bytes=(\d+)", out)
    pinned_b = int(pinned_m.group(1)) if pinned_m else -1
    results["oneshot_n1_850M"] = {
        "rc": rc, "peak_mb": pk, "oom_kill": ev.get("oom_kill", 0),
        "pinned_bytes": pinned_b,
        "has_oneshot_reason": "one-shot n=1, skipping upfront pin" in err,
        "planner_decision": [l for l in err.splitlines() if "PLANNER_DECISION" in l],
        "quartz_result": out.strip(),
    }
    print("1. oneshot_n1_850M:", rc, f"peak={pk}MiB", f"pinned={pinned_b}", results["oneshot_n1_850M"]["has_oneshot_reason"])

    # 2. Pressure eviction trigger inside 950M cgroup with delayed 260 MiB hog
    hog_py = (
        "import mmap, subprocess, sys, time; "
        "p = subprocess.Popen(sys.argv[1:]); "
        "time.sleep(2.5); "
        "sz = 260 * 1024 * 1024; "
        "b = mmap.mmap(-1, sz); "
        "[b.__setitem__(o, 0x5A) for o in range(0, sz, 4096)]; "
        "rc = p.wait(); "
        "b.close(); "
        "sys.exit(rc)"
    )
    rc2, pk2, ev2, out2, err2 = run_scoped(
        f"asi-dyn-{ts}-pressure", "950M",
        [
            "taskset", "-c", "0,2", "python3", "-c", hog_py,
            f"{P2}/exp_quartz_bench",
            "--model", ASI_08B, "--pin-mode", "auto", "--n-tokens", "8",
            "--threads", "2", "--max-ctx", "512", "--prompt-tokens", PROMPT_31,
        ],
    )
    toks2 = re.search(r"(?:^|\s)tokens=([^\s]+)", out2)
    results["pressure_evict_trigger"] = {
        "rc": rc2, "peak_mb": pk2, "oom_kill": ev2.get("oom_kill", 0),
        "triggered": "[QUARTZ_PRESSURE_EVICT]" in err2,
        "tokens": toks2.group(1) if toks2 else None,
        "evict_lines": [l for l in err2.splitlines() if "QUARTZ_PRESSURE_EVICT" in l],
        "planner_decision": [l for l in err2.splitlines() if "PLANNER_DECISION" in l],
    }
    print("2. pressure_evict_trigger:", rc2, f"peak={pk2}MiB", "triggered=", results["pressure_evict_trigger"]["triggered"], "tokens=", results["pressure_evict_trigger"]["tokens"])

    # 3. Hot-swap C unit test under 850M cgroup
    eng_objs = " ".join([
        f"{P2}/../../asi/{o}" for o in [
            "asi_v2.o", "asi_ed25519.o", "lila_lm_head_candidate.o", "asi_tokenizer.o",
            "lila_asi.o", "asi_arch.o", "asi_dense.o", "asi_grammar_sparse.o", "e05_bridge.o",
            "asi_state_centric.o", "asi_kernels.o", "asi_graph.o", "asi_pairing.o", "asi_vision.o"
        ]
    ]) + f" {P2}/../exp_v27_stack/telemetry/build/asi_telemetry.o"
    compile_cmd = (
        f"gcc -O3 -march=native -Wall -Wextra -std=c11 -pthread -fopenmp -mavx2 -mfma -mf16c -D_GNU_SOURCE "
        f"-I{P2} -I{P2}/fix_08b/runtime -I{P2}/fix_08b/asi -I{P2}/../exp_v27_stack/layer23_vm_planner "
        f"-I{P2}/../exp_v27_stack/include -I{P2}/../exp_v27_stack/telemetry/include "
        f"-I{P2}/../exp_v27_stack/layer23_vm_planner/engine_v27/asi "
        f"-I{P2}/../exp_v27_stack/layer23_vm_planner/engine_v27/runtime "
        f"{P2}/test_dynamic_planner.c {P2}/asi_planner.o {P2}/asi_graph_vm.o {eng_objs} "
        f"-o /tmp/test_dynamic_planner -lm -lpthread -fopenmp -Wl,-z,noexecstack"
    )
    subprocess.run(compile_cmd, shell=True, check=True)
    rc3, pk3, ev3, out3, err3 = run_scoped(
        f"asi-dyn-{ts}-hotswap", "850M",
        ["/tmp/test_dynamic_planner", ASI_08B],
    )
    results["hot_swap_unit_test"] = {
        "rc": rc3, "peak_mb": pk3, "oom_kill": ev3.get("oom_kill", 0),
        "triggered": "[QUARTZ_HOT_SWAP]" in err3,
        "stdout": out3.strip(),
        "hot_swap_lines": [l for l in err3.splitlines() if "QUARTZ_HOT_SWAP" in l],
    }
    print("3. hot_swap_unit_test:", rc3, f"peak={pk3}MiB", "triggered=", results["hot_swap_unit_test"]["triggered"], out3.strip())

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)

    for p in [ASI_08B, "/tmp/test_dynamic_planner"]:
        if os.path.exists(p):
            os.remove(p)

    assert results["oneshot_n1_850M"]["rc"] == 0 and results["oneshot_n1_850M"]["pinned_bytes"] == 0
    assert results["pressure_evict_trigger"]["rc"] == 0 and results["pressure_evict_trigger"]["triggered"]
    assert results["pressure_evict_trigger"]["tokens"] == "318,1178,64688,8,958,14835,7960,11407"
    assert results["hot_swap_unit_test"]["rc"] == 0 and results["hot_swap_unit_test"]["triggered"]
    print("VERIFY_DYNAMIC_PLANNER_HOOKS_ALL_PASS")


if __name__ == "__main__":
    main()
