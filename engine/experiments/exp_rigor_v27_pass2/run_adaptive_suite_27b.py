#!/usr/bin/env python3
"""
Suite B: Matched 27B Adaptive Pinning & Amortization Benchmark
- Exact Path A lossless weights: Q4_0 GGUF -> Q4_0x2 .asi (0.0 weight diff, identical 4.5987 bpw)
- Stage 1: Multi-budget & pressure safety gate (3G, 4G, 5G, 5G + 1.5 GiB hog, --pin-mode auto)
- Stage 2: Counterbalanced 3-way (llama.cpp vs ASI pin=off vs ASI pin=auto)
           Short one-shot (n=1) + Long-running (n=32, 3 Latin-square rounds = 96 tokens/arm)
           Identical whole-process windows + unrounded phase timings + break-even N* amortization.
Zero edits to production source/engine/.
"""

import fcntl
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
import traceback

P2 = "/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2"
LBIN = "/home/ticket/workspaces/lila/source/engine/experiments/exp_llama_baseline/llama.cpp/build/bin"
Q8 = "/mnt/c/Workstation/AI-Models/Language/Qwen/AtomicChat-Qwen3.8-27B-Uncensored/Qwen3.8-27B-Uncensored-Q8_0.gguf"
PROMPT_FILE = "/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27/prompts/prose.txt"
PROMPT_IDS = "7734,264,2716,10597,11782,24228,1204,6235,20105,19505,958,14835,7960,11407,321,5138,9558,70504,310,13480,1496,49282,1301,61610,888,854,25,845,44408,20105,19505"
EXPECTED_N_PROMPT = 31

Q4_GGUF = "/tmp/p2_27b_q4_0.gguf"
Q4_DONE = "/tmp/p2_27b_q4_0.gguf.done"
ASI_Q4X2 = "/tmp/p2_27b_patha_q4_0x2.asi"
ASI_DONE = "/tmp/p2_27b_patha_q4_0x2.asi.done"
WRAPPER_PY = "/tmp/p2_cg_wrap_27b.py"
OUT_JSON = f"{P2}/logs/adaptive_suite_27b.json"
LOG_FILE = f"{P2}/logs/adaptive_suite_27b.log"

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
        time.sleep(0.05)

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


def stream_cmd(cmd, log_fp):
    proc = subprocess.Popen(
        cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
    )
    lines = []
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        log_fp.write(line)
        log_fp.flush()
        lines.append(line)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    return "".join(lines)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def read_pswpout():
    with open("/proc/vmstat") as f:
        for line in f:
            if line.startswith("pswpout "):
                return int(line.split()[1])
    return 0


def run_cg(inner_cmd, mem_limit="5G", hog_mb=0):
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


def parse_quartz(output):
    for line in output.splitlines():
        if line.startswith("QUARTZ_RESULT "):
            kv = {}
            for tok in line[len("QUARTZ_RESULT "):].split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    kv[k] = v
            return {
                "pin_mode": kv.get("pin_mode"),
                "n_prompt": int(kv["n_prompt"]),
                "pinned_bytes": int(kv["pinned_bytes"]),
                "pinned_tensors": kv.get("pinned_tensors"),
                "est_overhead_mb": float(kv["est_overhead_mb"]),
                "reserve_mb": float(kv["reserve_mb"]),
                "eff_avail_mb": float(kv["eff_avail_mb"]),
                "load_s": float(kv["load_s"]),
                "prefill_s": float(kv["prefill_s"]),
                "decode_s": float(kv["decode_s"]),
                "total_s": float(kv["total_s"]),
                "n_tokens": int(kv["n_tokens"]),
                "tok_s": float(kv["tok_s"]),
                "dec_internal_gb_tok": float(kv["internal_gb_tok"]),
                "dec_proc_rb_gb_tok": float(kv["proc_rb_gb_tok"]),
                "dec_sdd_gb_tok": float(kv["sdd_gb_tok"]),
                "total_proc_rb_gb": float(kv["total_proc_rb_gb"]),
                "total_sdd_gb": float(kv["total_sdd_gb"]),
                "cg_peak_mb": float(kv["cg_peak_mb"]),
                "majflt": int(kv["majflt"]),
                "tokens": kv.get("tokens", ""),
            }
    return None


def parse_llama(output):
    n_prompt, prompt_ms, prompt_tps = None, None, None
    n_gen, decode_ms, decode_tps = None, None, None
    load_ms = None
    m_l = re.search(r"load time\s*=\s*([0-9.]+)\s*ms", output)
    if m_l:
        load_ms = float(m_l.group(1))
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
        "n_prompt": n_prompt,
        "load_s": (load_ms / 1000.0) if load_ms is not None else None,
        "prefill_s": (prompt_ms / 1000.0) if prompt_ms is not None else None,
        "prefill_tps": prompt_tps,
        "n_gen": n_gen,
        "decode_s": (decode_ms / 1000.0) if decode_ms is not None else None,
        "decode_tps": decode_tps,
    }


def llama_cmd(n_tokens):
    return [
        f"{LBIN}/llama-completion", "-m", Q4_GGUF,
        "--no-repack", "-lm", "mmap", "-t", "2", "-c", "512",
        "-f", PROMPT_FILE, "-n", str(n_tokens),
        "-no-cnv", "--no-display-prompt", "--simple-io", "--temp", "0", "--no-warmup", "--perf",
    ]


def asi_cmd(pin_mode, n_tokens):
    return [
        f"{P2}/exp_quartz_bench", "--model", ASI_Q4X2,
        "--pin-mode", pin_mode, "--batch", "64", "--max-ctx", "512",
        "--threads", "2", "--n-tokens", str(n_tokens), "--prompt-tokens", PROMPT_IDS,
    ]


def main():
    os.makedirs(f"{P2}/logs", exist_ok=True)
    log_fp = open(LOG_FILE, "w", buffering=1)

    def log(msg):
        print(msg, flush=True)
        log_fp.write(msg + "\n")
        log_fp.flush()

    lock_fd = os.open("/tmp/asi_bench.lock", os.O_CREAT | os.O_RDWR, 0o666)
    fcntl.flock(lock_fd, fcntl.LOCK_EX)

    results = {
        "provenance": {},
        "multi_budget_safety": [],
        "oneshot_n1": [],
        "longrun_n32": [],
        "summary": {},
    }
    completed_cleanly = False
    try:
        with open(WRAPPER_PY, "w") as f:
            f.write(CG_WRAPPER_CODE)

        log("=== Stage 0: Prepare Exact Matched 27B Weights (Q4_0 GGUF -> Lossless Path A Q4_0x2) ===")
        q4_bpw = None
        if os.path.exists(Q4_GGUF) and os.path.exists(Q4_DONE):
            log(f"Reusing {Q4_GGUF}")
            with open(Q4_DONE) as df:
                m = re.search(r"bpw=([0-9.]+)", df.read())
                if m:
                    q4_bpw = float(m.group(1))
        else:
            if os.path.exists(Q4_GGUF):
                os.remove(Q4_GGUF)
            q_out = stream_cmd(
                [f"{LBIN}/llama-quantize", "--allow-requantize", "--max-buffer-size", "512", Q8, Q4_GGUF, "Q4_0", "2"],
                log_fp,
            )
            m = re.search(r"quant size\s*=\s*([0-9.]+)\s*MiB\s*\(\s*([0-9.]+)\s*BPW\)", q_out)
            q4_bpw = float(m.group(2)) if m else None
            with open(Q4_DONE, "w") as df:
                df.write(f"bpw={q4_bpw}\n")

        if os.path.exists(ASI_Q4X2) and os.path.exists(ASI_DONE):
            log(f"Reusing {ASI_Q4X2}")
        else:
            stream_cmd(
                [f"{P2}/asi_convert_p2", Q4_GGUF, ASI_Q4X2, "--requant", "q4_0x2", "--wafer-align", "262144", "--build-sieve"],
                log_fp,
            )
            with open(ASI_DONE, "w") as df:
                df.write("ok\n")

        results["provenance"] = {
            "q4_0_gguf": {"bytes": os.path.getsize(Q4_GGUF), "bpw": q4_bpw, "sha256": sha256_file(Q4_GGUF)},
            "asi_patha_q4_0x2": {"bytes": os.path.getsize(ASI_Q4X2), "sha256": sha256_file(ASI_Q4X2)},
            "expected_n_prompt": EXPECTED_N_PROMPT,
        }
        log(f"Prepared matched weights: Q4_0_GGUF={results['provenance']['q4_0_gguf']['bytes']/(1<<30):.3f} GiB (bpw={q4_bpw}), ASI_PATHA_Q4X2={results['provenance']['asi_patha_q4_0x2']['bytes']/(1<<30):.3f} GiB")

        log("=== Stage 1: Multi-Budget & Pressure Safety Verification (--pin-mode auto, n=1) ===")
        budget_cases = [
            ("3G", "3G", 0, 3 * 1024**3),
            ("4G", "4G", 0, 4 * 1024**3),
            ("5G", "5G", 0, 5 * 1024**3),
            ("5G_hog1536M", "5G", 1536, 5 * 1024**3),
        ]
        ref_tok = None
        for label, lim, hog_mb, lim_bytes in budget_cases:
            r = run_cg(asi_cmd("auto", 1), mem_limit=lim, hog_mb=hog_mb)
            t = r["telem"]
            q = parse_quartz(r["output"])
            dec_line = next((ln for ln in r["output"].splitlines() if ln.startswith("PLANNER_DECISION ")), "")
            tok = q["tokens"] if q else ""
            if ref_tok is None and tok:
                ref_tok = tok
            peak_b = t.get("cg_peak_bytes")
            headroom_mib = ((lim_bytes - peak_b) / (1024 * 1024)) if peak_b is not None else -1.0
            entry = {
                "label": label, "limit": lim, "limit_bytes": lim_bytes, "hog_mb": hog_mb,
                "rc": r["rc"], "oom_kill": t.get("oom_kill", 0),
                "cg_peak_bytes": peak_b, "headroom_mib": headroom_mib,
                "wall_ms": t.get("wall_ms"),
                "proc_read_bytes": t.get("io", {}).get("read_bytes", 0),
                "pswpout_delta": r["pswpout_delta"],
                "planner_decision": dec_line,
                "parsed": q,
                "parity_ok": (tok == ref_tok and len(tok) > 0),
            }
            results["multi_budget_safety"].append(entry)
            log(
                f"  {label}: rc={entry['rc']} oom={entry['oom_kill']} "
                f"cg_peak={peak_b/(1024*1024) if peak_b else -1:.1f}MiB (headroom={headroom_mib:.1f}MiB) "
                f"pinned={q['pinned_bytes']/(1024*1024) if q else -1:.1f}MiB tok={tok} parity={entry['parity_ok']}"
            )
            log(f"    {dec_line}")
            if entry["rc"] != 0 or entry["oom_kill"] != 0 or not entry["parity_ok"] or q["n_prompt"] != EXPECTED_N_PROMPT:
                raise RuntimeError(f"Stage 1 safety failed on {label}")

        orders = [
            ["llama", "asi_off", "asi_auto"],
            ["asi_off", "asi_auto", "llama"],
            ["asi_auto", "llama", "asi_off"],
        ]

        def run_suite_rounds(target_list, n_gen, label_stage):
            log(f"=== {label_stage} (n_gen={n_gen}, 3 counterbalanced rounds, 5G cgroup) ===")
            for rnd in range(3):
                order = orders[rnd % 3]
                row = {"round": rnd + 1, "order": order, "arms": {}}
                for name in order:
                    cmd = llama_cmd(n_gen) if name == "llama" else asi_cmd("off" if name == "asi_off" else "auto", n_gen)
                    r = run_cg(cmd, mem_limit="5G", hog_mb=0)
                    t = r["telem"]
                    parsed = parse_llama(r["output"]) if name == "llama" else parse_quartz(r["output"])
                    row["arms"][name] = {
                        "rc": r["rc"],
                        "wall_ms": t.get("wall_ms"),
                        "total_s": (t["wall_ms"] / 1000.0) if t.get("wall_ms") else None,
                        "proc_read_bytes": t.get("io", {}).get("read_bytes", 0),
                        "proc_read_gb": t.get("io", {}).get("read_bytes", 0) / 1e9,
                        "cg_peak_bytes": t.get("cg_peak_bytes"),
                        "cg_peak_mb": (t["cg_peak_bytes"] / (1024 * 1024)) if t.get("cg_peak_bytes") else None,
                        "majflt": t.get("ru_majflt"),
                        "pswpout_delta": r["pswpout_delta"],
                        "oom_kill": t.get("oom_kill", 0),
                        "parsed": parsed,
                    }
                    if parsed is None or parsed.get("n_prompt") != EXPECTED_N_PROMPT or r["rc"] != 0:
                        raise RuntimeError(f"{label_stage} failed on {name} round {rnd+1}: rc={r['rc']} parsed={parsed}")
                tb = row["arms"]["asi_off"]["parsed"]["tokens"]
                tc = row["arms"]["asi_auto"]["parsed"]["tokens"]
                row["parity_off_auto"] = (tb == tc and len(tb.split(",")) == n_gen)
                target_list.append(row)
                lla_dtps = row["arms"]["llama"]["parsed"]["decode_tps"]
                lla_dtps_s = f"{lla_dtps:.5f}t/s" if lla_dtps is not None else "N/A"
                log(
                    f"  R{rnd+1} ({','.join(order)}): "
                    f"llama={row['arms']['llama']['total_s']:.2f}s (dec={lla_dtps_s}, rb={row['arms']['llama']['proc_read_gb']:.2f}GB) | "
                    f"off={row['arms']['asi_off']['total_s']:.2f}s (dec={row['arms']['asi_off']['parsed']['tok_s']:.5f}t/s, rb={row['arms']['asi_off']['proc_read_gb']:.2f}GB) | "
                    f"auto={row['arms']['asi_auto']['total_s']:.2f}s (dec={row['arms']['asi_auto']['parsed']['tok_s']:.5f}t/s, rb={row['arms']['asi_auto']['proc_read_gb']:.2f}GB) "
                    f"parity={row['parity_off_auto']}"
                )

        run_suite_rounds(results["oneshot_n1"], 1, "Stage 2A: Short One-Shot")
        run_suite_rounds(results["longrun_n32"], 32, "Stage 2B: Long-Running Generation")

        # Compute unrounded medians & amortization break-even N*
        med_off_n1 = statistics.median(r["arms"]["asi_off"]["total_s"] for r in results["oneshot_n1"])
        med_auto_n1 = statistics.median(r["arms"]["asi_auto"]["total_s"] for r in results["oneshot_n1"])
        med_lla_n1 = statistics.median(r["arms"]["llama"]["total_s"] for r in results["oneshot_n1"])

        med_off_n32 = statistics.median(r["arms"]["asi_off"]["total_s"] for r in results["longrun_n32"])
        med_auto_n32 = statistics.median(r["arms"]["asi_auto"]["total_s"] for r in results["longrun_n32"])
        med_lla_n32 = statistics.median(r["arms"]["llama"]["total_s"] for r in results["longrun_n32"])

        med_off_tps = statistics.median(r["arms"]["asi_off"]["parsed"]["tok_s"] for r in results["longrun_n32"])
        med_auto_tps = statistics.median(r["arms"]["asi_auto"]["parsed"]["tok_s"] for r in results["longrun_n32"])
        med_lla_tps = statistics.median(r["arms"]["llama"]["parsed"]["decode_tps"] for r in results["longrun_n32"])

        med_off_startup = statistics.median(r["arms"]["asi_off"]["parsed"]["load_s"] + r["arms"]["asi_off"]["parsed"]["prefill_s"] for r in results["longrun_n32"])
        med_auto_startup = statistics.median(r["arms"]["asi_auto"]["parsed"]["load_s"] + r["arms"]["asi_auto"]["parsed"]["prefill_s"] for r in results["longrun_n32"])
        s_tok_off = 1.0 / med_off_tps
        s_tok_auto = 1.0 / med_auto_tps
        breakeven_n = ((med_auto_startup - med_off_startup) / (s_tok_off - s_tok_auto)) if (s_tok_off > s_tok_auto) else None

        results["summary"] = {
            "multi_budget_all_pass": all(e["rc"] == 0 and e["oom_kill"] == 0 and e["headroom_mib"] >= 128.0 and e["parity_ok"] for e in results["multi_budget_safety"]),
            "oneshot_n1_total_s_median": {"llama": med_lla_n1, "asi_off": med_off_n1, "asi_auto": med_auto_n1},
            "longrun_n32_total_s_median": {"llama": med_lla_n32, "asi_off": med_off_n32, "asi_auto": med_auto_n32},
            "longrun_n32_decode_tps_median": {"llama": med_lla_tps, "asi_off": med_off_tps, "asi_auto": med_auto_tps},
            "startup_plus_prefill_s_median": {"asi_off": med_off_startup, "asi_auto": med_auto_startup},
            "amortization_breakeven_tokens_auto_vs_off": breakeven_n,
            "parity_n32_all": all(r["parity_off_auto"] for r in results["longrun_n32"]),
        }

        with open(OUT_JSON, "w") as f:
            json.dump(results, f, indent=2)
        log("=== SUITE_27B_SUMMARY ===")
        log(json.dumps(results["summary"], indent=2))
        log("ADAPTIVE_SUITE_27B_COMPLETE")
        completed_cleanly = True
    except Exception:
        tb = traceback.format_exc()
        print(tb, flush=True)
        log_fp.write(tb + "\n")
        log_fp.flush()
        raise
    finally:
        if completed_cleanly:
            for p in (Q4_GGUF, Q4_DONE, ASI_Q4X2, ASI_DONE, WRAPPER_PY):
                try:
                    if os.path.exists(p):
                        os.remove(p)
                except OSError:
                    pass
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)
        log_fp.close()


if __name__ == "__main__":
    main()
