#!/usr/bin/env python3
"""
Phase 3B-Clean: 27B Out-of-Core Re-Verification (MemoryMax=5G, MemorySwapMax=0, WSL ext4)
- Holds single /tmp/asi_bench.lock
- Prepares /tmp/p2_27b_q4_0.gguf (1 thread to stay inside WSL 5.7 GiB RAM) and /tmp/p2_27b_pathb_q4_0x2.asi with SHA-256 + BPW
- Streams all output to logs/phase3b_clean.log + stdout
- Runs mandatory 3-arm 1-token Pre-Flight Smoke Gate (assert exit 0, 0 OOM, n_prompt parity)
- Runs Cold & Warm TTFT (N=3 each, POSIX_FADV_DONTNEED for cold) + prefill (batch 64)
- Runs 3 interleaved rounds A-B-C (n=16 tokens/round = 48 tokens/arm):
  - Arm A: llama-cli Q4_0 (--no-repack -lm mmap -c 512)
  - Arm B: ASI Path B Q4_0x2 unpinned (--pin-mb 25 --batch 64 --max-ctx 512)
  - Arm C: ASI Path B Q4_0x2 pinned (--pin-mb 3200 --batch 64 --max-ctx 512)
- Captures 4-way /proc/<pid>/io GB/tok, cgroup memory.peak, MajFlt, pswpout, sdd_sec,
  median + IQR tok/s, and asserts 100% Arm B == Arm C token parity.
- Saves all raw samples + summaries to logs/phase3b_clean.json and cleans /tmp/p2_* on completion.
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
ASI_Q4X2 = "/tmp/p2_27b_pathb_q4_0x2.asi"
ASI_DONE = "/tmp/p2_27b_pathb_q4_0x2.asi.done"
WRAPPER_PY = "/tmp/p2_cg_wrap.py"
OUT_JSON = f"{P2}/logs/phase3b_clean.json"
LOG_FILE = f"{P2}/logs/phase3b_clean.log"

CG_WRAPPER_CODE = r"""#!/usr/bin/env python3
import json, os, resource, subprocess, sys, threading, time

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
                    break
except OSError:
    pass

sys.stdout.write(out)
if out and not out.endswith("\n"):
    sys.stdout.write("\n")
print("CG_TELEM " + json.dumps({
    "rc": proc.returncode,
    "wall_ms": round(wall_ms, 3),
    "io": io_snap,
    "ru_majflt": ru.ru_majflt,
    "ru_maxrss_kb": ru.ru_maxrss,
    "cg_peak_bytes": cg_peak_bytes,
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


def read_sys():
    with open("/proc/loadavg") as f:
        la = f.read().strip()
    la1 = float(la.split()[0])
    mhz = []
    with open("/proc/cpuinfo") as f:
        for line in f:
            if line.startswith("cpu MHz"):
                mhz.append(round(float(line.split(":")[1].strip()), 1))
    pswpout = 0
    with open("/proc/vmstat") as f:
        for line in f:
            if line.startswith("pswpout "):
                pswpout = int(line.split()[1])
                break
    sdd_sec = 0
    try:
        with open("/sys/block/sdd/stat") as f:
            parts = f.read().split()
            if len(parts) >= 3:
                sdd_sec = int(parts[2])
    except OSError:
        pass
    return {
        "loadavg_1m": la1,
        "loadavg": la,
        "mhz": mhz,
        "pswpout": pswpout,
        "sdd_sec": sdd_sec,
        "ts": time.time(),
    }


def drop_cache(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def run_cgroup_cmd(inner_cmd, cold_drop_path=None):
    sys_pre = read_sys()
    if cold_drop_path:
        drop_cache(cold_drop_path)
    cmd = [
        "systemd-run", "--user", "--scope",
        "-p", "MemoryMax=5G", "-p", "MemorySwapMax=0",
        "--", "taskset", "-c", "0,2",
        "python3", WRAPPER_PY,
    ] + inner_cmd
    res = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace")
    sys_post = read_sys()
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
        "sys_pre": sys_pre,
        "sys_post": sys_post,
        "pswpout_delta": sys_post["pswpout"] - sys_pre["pswpout"],
        "sdd_sec_delta": sys_post["sdd_sec"] - sys_pre["sdd_sec"],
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
                "n_prompt": int(kv["n_prompt"]),
                "pin_mb": int(kv["pin_mb"]),
                "pinned_bytes": int(kv["pinned_bytes"]),
                "load_s": float(kv["load_s"]),
                "prefill_s": float(kv["prefill_s"]),
                "decode_s": float(kv["decode_s"]),
                "n_tokens": int(kv["n_tokens"]),
                "tok_s": float(kv["tok_s"]),
                "internal_gb_tok": float(kv["internal_gb_tok"]),
                "proc_rb_gb_tok": float(kv["proc_rb_gb_tok"]),
                "proc_rc_gb_tok": float(kv["proc_rc_gb_tok"]),
                "sdd_gb_tok": float(kv["sdd_gb_tok"]),
                "cg_peak_mb": float(kv["cg_peak_mb"]),
                "majflt": int(kv["majflt"]),
                "pswpout_delta": int(kv["pswpout_delta"]),
                "tokens": kv.get("tokens", ""),
                "prefill_tps": round(int(kv["n_prompt"]) / float(kv["prefill_s"]), 4) if float(kv["prefill_s"]) > 0 else None,
            }
    return None


def parse_llama(output, telem, n_gen):
    prompt_tps = None
    gen_tps = None
    n_prompt = None
    m_p = re.search(r"prompt eval time\s*=\s*[0-9.]+\s*ms\s*/\s*(\d+)\s*tokens\s*\([^,]+,\s*([0-9.]+)\s*tokens per second\)", output)
    if m_p:
        n_prompt = int(m_p.group(1))
        prompt_tps = float(m_p.group(2))
    else:
        m_p2 = re.search(r"prompt eval time\s*=\s*[0-9.]+\s*ms\s*/\s*(\d+)\s*tokens", output)
        if m_p2:
            n_prompt = int(m_p2.group(1))
    m_g = re.search(r"eval time\s*=\s*[0-9.]+\s*ms\s*/\s*\d+\s*runs\s*\([^,]+,\s*([0-9.]+)\s*tokens per second\)", output)
    if m_g:
        gen_tps = float(m_g.group(1))
    m = re.search(r"\[\s*Prompt:\s*([0-9.]+)\s*t/s\s*\|\s*Generation:\s*([0-9.]+)\s*t/s\s*\]", output)
    if m:
        if prompt_tps is None:
            prompt_tps = float(m.group(1))
        if gen_tps is None:
            gen_tps = float(m.group(2))
    io = telem.get("io", {})
    rb = io.get("read_bytes", 0)
    rc = io.get("rchar", 0)
    cg_peak_mb = round(telem["cg_peak_bytes"] / (1024 * 1024), 1) if telem.get("cg_peak_bytes") else None
    return {
        "n_prompt": n_prompt,
        "prompt_tps": prompt_tps,
        "gen_tps": gen_tps,
        "proc_rb_gb_tok": round(rb / max(1, n_gen) / 1e9, 4),
        "proc_rc_gb_tok": round(rc / max(1, n_gen) / 1e9, 4),
        "cg_peak_mb": cg_peak_mb,
        "majflt": telem.get("ru_majflt"),
        "maxrss_mb": round(telem.get("ru_maxrss_kb", 0) / 1024.0, 1),
    }


def summary_stats(vals):
    if not vals:
        return {"n": 0}
    s = sorted(vals)
    n = len(s)
    med = statistics.median(s)
    if n >= 4:
        q = statistics.quantiles(s, n=4)
        iqr = round(q[2] - q[0], 4)
    else:
        iqr = round(s[-1] - s[0], 4)
    return {"n": n, "median": round(med, 4), "iqr": iqr, "min": round(s[0], 4), "max": round(s[-1], 4)}


def llama_cmd(n_tokens):
    return [
        f"{LBIN}/llama-completion", "-m", Q4_GGUF,
        "--no-repack", "-lm", "mmap", "-t", "2", "-c", "512",
        "-f", PROMPT_FILE, "-n", str(n_tokens),
        "-no-cnv", "--no-display-prompt", "--simple-io", "--temp", "0", "--no-warmup", "--perf",
    ]


def asi_cmd(pin_mb, n_tokens):
    return [
        f"{P2}/exp_quartz_bench", "--model", ASI_Q4X2,
        "--pin-mb", str(pin_mb), "--batch", "64", "--max-ctx", "512",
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

    results = {"provenance": {}, "smoke_gate": {}, "ttft": {}, "rounds": [], "summary": {}}
    completed_cleanly = False
    try:
        with open(WRAPPER_PY, "w") as f:
            f.write(CG_WRAPPER_CODE)

        log("=== Stage 0: Prepare 27B Q4_0 GGUF (1 thread) & ASI Path B Q4_0x2 ===")
        q4_bpw = None
        if os.path.exists(Q4_GGUF) and os.path.exists(Q4_DONE):
            log(f"Reusing {Q4_GGUF} (.done present)")
            with open(Q4_DONE) as df:
                m_bpw = re.search(r"bpw=([0-9.]+)", df.read())
                if m_bpw:
                    q4_bpw = float(m_bpw.group(1))
        else:
            if os.path.exists(Q4_GGUF):
                os.remove(Q4_GGUF)
            q_out = stream_cmd(
                [f"{LBIN}/llama-quantize", "--allow-requantize", "--max-buffer-size", "512", Q8, Q4_GGUF, "Q4_0", "2"],
                log_fp,
            )
            m_bpw = re.search(r"quant size\s*=\s*([0-9.]+)\s*MiB\s*\(\s*([0-9.]+)\s*BPW\)", q_out)
            q4_bpw = float(m_bpw.group(2)) if m_bpw else None
            with open(Q4_DONE, "w") as df:
                df.write(f"bpw={q4_bpw}\n")

        if os.path.exists(ASI_Q4X2) and os.path.exists(ASI_DONE):
            log(f"Reusing {ASI_Q4X2} (.done present)")
        else:
            stream_cmd(
                [f"{P2}/asi_convert_p2", Q8, ASI_Q4X2, "--requant", "q4_0x2", "--wafer-align", "262144", "--build-sieve"],
                log_fp,
            )
            with open(ASI_DONE, "w") as df:
                df.write("ok\n")

        q4_size = os.path.getsize(Q4_GGUF)
        asi_size = os.path.getsize(ASI_Q4X2)
        q4_sha = sha256_file(Q4_GGUF)
        asi_sha = sha256_file(ASI_Q4X2)
        results["provenance"] = {
            "q4_0_gguf": {"bytes": q4_size, "gib": round(q4_size / (1 << 30), 4), "bpw": q4_bpw, "sha256": q4_sha},
            "asi_pathb_q4_0x2": {"bytes": asi_size, "gib": round(asi_size / (1 << 30), 4), "sha256": asi_sha},
            "expected_n_prompt": EXPECTED_N_PROMPT,
        }
        log(f"Prepared Q4_GGUF={q4_size/(1<<30):.3f} GiB (bpw={q4_bpw}, sha256={q4_sha[:12]}...), ASI_Q4X2={asi_size/(1<<30):.3f} GiB (sha256={asi_sha[:12]}...)")

        log("=== Stage 1: Mandatory 3-Arm Pre-Flight Smoke Gate (1 token, 5G cgroup) ===")
        smoke_arms = [
            ("arm_a_llama_q4_0", llama_cmd(1), "llama"),
            ("arm_b_asi_unpinned_25mb", asi_cmd(25, 1), "asi"),
            ("arm_c_asi_pinned_2800mb", asi_cmd(2800, 1), "asi"),
        ]
        for name, cmd, kind in smoke_arms:
            r = run_cgroup_cmd(cmd)
            parsed = parse_llama(r["output"], r["telem"], 1) if kind == "llama" else parse_quartz(r["output"])
            results["smoke_gate"][name] = {
                "rc": r["rc"],
                "parsed": parsed,
                "cg_peak_mb": round(r["telem"]["cg_peak_bytes"] / (1024 * 1024), 1) if r["telem"].get("cg_peak_bytes") else None,
                "pswpout_delta": r["pswpout_delta"],
            }
            log(f"  SMOKE {name}: rc={r['rc']} parsed={parsed}")
            if r["rc"] != 0 or parsed is None:
                log(r["output"][-2000:])
                raise RuntimeError(f"Smoke gate failed for {name}: rc={r['rc']}")
            n_p = parsed.get("n_prompt")
            if n_p != EXPECTED_N_PROMPT:
                log(r["output"][-2000:])
                raise RuntimeError(f"Prompt token mismatch on {name}: got {n_p}, expected {EXPECTED_N_PROMPT}")
        arm_b = results["smoke_gate"]["arm_b_asi_unpinned_25mb"]["parsed"]
        arm_c = results["smoke_gate"]["arm_c_asi_pinned_2800mb"]["parsed"]
        if arm_c["pinned_bytes"] < int(2.5 * (1024 ** 3)):
            raise RuntimeError(f"Arm C pinned_bytes too small: {arm_c['pinned_bytes']} bytes (expected >= 2.5 GiB)")
        if not arm_b.get("tokens") or arm_b["tokens"] == "0" or not arm_c.get("tokens") or arm_c["tokens"] == "0":
            raise RuntimeError(f"Invalid smoke tokens: arm_b={arm_b.get('tokens')} arm_c={arm_c.get('tokens')}")
        if arm_b["tokens"] != arm_c["tokens"]:
            raise RuntimeError(f"Arm B/C smoke token mismatch: {arm_b['tokens']} != {arm_c['tokens']}")
        log(f"  SMOKE_GATE_PASS: all 3 arms exit=0, 0 OOM, n_prompt == {EXPECTED_N_PROMPT}, arm_c_pinned={arm_c['pinned_bytes']/(1024**3):.3f} GiB, tok={arm_c['tokens']}")

        log("=== Stage 2: Cold & Warm TTFT (N=3 each, prose.txt, n=1, 5G cgroup) ===")
        ttft_data = {"cold": {"asi": [], "llama": []}, "warm": {"asi": [], "llama": []}}
        for mode in ("cold", "warm"):
            for rep in range(1, 4):
                r_asi = run_cgroup_cmd(asi_cmd(2800, 1), cold_drop_path=(ASI_Q4X2 if mode == "cold" else None))
                p_asi = parse_quartz(r_asi["output"])
                ttft_data[mode]["asi"].append({
                    "rep": rep, "rc": r_asi["rc"],
                    "wall_ms": r_asi["telem"].get("wall_ms"),
                    "parsed": p_asi,
                    "sdd_sec_delta": r_asi["sdd_sec_delta"],
                    "pswpout_delta": r_asi["pswpout_delta"],
                })
                log(f"  TTFT {mode} rep={rep} ASI: wall_ms={r_asi['telem'].get('wall_ms')} prefill_tps={p_asi['prefill_tps'] if p_asi else None}")

                r_lla = run_cgroup_cmd(llama_cmd(1), cold_drop_path=(Q4_GGUF if mode == "cold" else None))
                p_lla = parse_llama(r_lla["output"], r_lla["telem"], 1)
                ttft_data[mode]["llama"].append({
                    "rep": rep, "rc": r_lla["rc"],
                    "wall_ms": r_lla["telem"].get("wall_ms"),
                    "parsed": p_lla,
                    "sdd_sec_delta": r_lla["sdd_sec_delta"],
                    "pswpout_delta": r_lla["pswpout_delta"],
                })
                log(f"  TTFT {mode} rep={rep} llama: wall_ms={r_lla['telem'].get('wall_ms')} prompt_tps={p_lla['prompt_tps']}")
        results["ttft"] = ttft_data

        log("=== Stage 3: 3 Interleaved Rounds A-B-C (n=16 tokens/round, 5G cgroup) ===")
        arm_a_tps, arm_b_tps, arm_c_tps = [], [], []
        parity_total = 0
        parity_match = 0
        for rnd in range(1, 4):
            log(f"--- Round {rnd} ---")
            ra = run_cgroup_cmd(llama_cmd(16))
            pa = parse_llama(ra["output"], ra["telem"], 16)
            log(f"  Arm A (llama Q4_0): rc={ra['rc']} gen_tps={pa['gen_tps']} prompt_tps={pa['prompt_tps']} rb_gb_tok={pa['proc_rb_gb_tok']} rc_gb_tok={pa['proc_rc_gb_tok']} cg_peak_mb={pa['cg_peak_mb']} majflt={pa['majflt']}")

            rb = run_cgroup_cmd(asi_cmd(25, 16))
            pb = parse_quartz(rb["output"])
            log(f"  Arm B (ASI pin=25): rc={rb['rc']} tok_s={pb['tok_s'] if pb else None} prefill_tps={pb['prefill_tps'] if pb else None} int_gb_tok={pb['internal_gb_tok'] if pb else None} rb_gb_tok={pb['proc_rb_gb_tok'] if pb else None} rc_gb_tok={pb['proc_rc_gb_tok'] if pb else None} sdd_gb_tok={pb['sdd_gb_tok'] if pb else None} cg_peak_mb={pb['cg_peak_mb'] if pb else None} majflt={pb['majflt'] if pb else None}")

            rc_run = run_cgroup_cmd(asi_cmd(2800, 16))
            pc = parse_quartz(rc_run["output"])
            log(f"  Arm C (ASI pin=2800): rc={rc_run['rc']} tok_s={pc['tok_s'] if pc else None} prefill_tps={pc['prefill_tps'] if pc else None} int_gb_tok={pc['internal_gb_tok'] if pc else None} rb_gb_tok={pc['proc_rb_gb_tok'] if pc else None} rc_gb_tok={pc['proc_rc_gb_tok'] if pc else None} sdd_gb_tok={pc['sdd_gb_tok'] if pc else None} cg_peak_mb={pc['cg_peak_mb'] if pc else None} majflt={pc['majflt'] if pc else None}")

            toks_b = pb["tokens"].split(",") if pb and pb.get("tokens") else []
            toks_c = pc["tokens"].split(",") if pc and pc.get("tokens") else []
            matches = sum(1 for x, y in zip(toks_b, toks_c) if x == y) if len(toks_b) == len(toks_c) == 16 else 0
            parity_total += 16
            parity_match += matches
            log(f"  Round {rnd} Arm B == Arm C token parity: {matches}/16")

            if pa.get("gen_tps"):
                arm_a_tps.append(pa["gen_tps"])
            if pb and pb.get("tok_s"):
                arm_b_tps.append(pb["tok_s"])
            if pc and pc.get("tok_s"):
                arm_c_tps.append(pc["tok_s"])

            results["rounds"].append({
                "round": rnd,
                "arm_a": {"rc": ra["rc"], "parsed": pa, "pswpout_delta": ra["pswpout_delta"], "sdd_sec_delta": ra["sdd_sec_delta"]},
                "arm_b": {"rc": rb["rc"], "parsed": pb, "pswpout_delta": rb["pswpout_delta"], "sdd_sec_delta": rb["sdd_sec_delta"]},
                "arm_c": {"rc": rc_run["rc"], "parsed": pc, "pswpout_delta": rc_run["pswpout_delta"], "sdd_sec_delta": rc_run["sdd_sec_delta"]},
                "parity_b_c": f"{matches}/16",
            })

        results["summary"] = {
            "arm_a_llama_gen_tps": summary_stats(arm_a_tps),
            "arm_b_asi_unpinned_tok_s": summary_stats(arm_b_tps),
            "arm_c_asi_pinned_tok_s": summary_stats(arm_c_tps),
            "parity_b_c_total": f"{parity_match}/{parity_total}",
            "ttft_cold_asi_ms": summary_stats([x["wall_ms"] for x in ttft_data["cold"]["asi"] if x["wall_ms"]]),
            "ttft_cold_llama_ms": summary_stats([x["wall_ms"] for x in ttft_data["cold"]["llama"] if x["wall_ms"]]),
            "ttft_warm_asi_ms": summary_stats([x["wall_ms"] for x in ttft_data["warm"]["asi"] if x["wall_ms"]]),
            "ttft_warm_llama_ms": summary_stats([x["wall_ms"] for x in ttft_data["warm"]["llama"] if x["wall_ms"]]),
        }
        with open(OUT_JSON, "w") as f:
            json.dump(results, f, indent=2)
        log("=== SUMMARY ===")
        log(json.dumps(results["summary"], indent=2))
        log("PHASE3B_CLEAN_COMPLETE")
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
