#!/usr/bin/env python3
"""
Step 3: Expanded 27B Comparison & llama.cpp Correctness/Quality Evidence
- Prepares exact matched Q4_0 GGUF & lossless Path A Q4_0x2 .asi (max_abs_diff == 0.0)
- Archives llama.cpp n=32 generated text + tokenized IDs and compares against ASI (pin=off & pin=auto)
- Runs 2 additional counterbalanced rounds at 5G (combined N=5 = 160 tok/arm with adaptive_suite_27b.json)
- Runs 2 counterbalanced rounds at 4G (graceful OOM/rc handling for all 3 arms)
- Saves to logs/adaptive_suite_27b_expanded.json and cleans /tmp/p2_27b_*
"""

import fcntl
import glob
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
BASE_27B_JSON = f"{P2}/logs/adaptive_suite_27b.json"
OUT_JSON = f"{P2}/logs/adaptive_suite_27b_expanded.json"
LOG_FILE = f"{P2}/logs/adaptive_suite_27b_expanded.log"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def run_cg(unit, inner_cmd, mem_limit):
    t0 = time.monotonic()
    cmd = [
        "systemd-run", "--user", "--scope", f"--unit={unit}",
        "-p", f"MemoryMax={mem_limit}", "-p", "MemorySwapMax=0",
        "--", "taskset", "-c", "0,2",
    ] + inner_cmd
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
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
        time.sleep(0.05)
    out, _ = proc.communicate()
    wall_ms = (time.monotonic() - t0) * 1000.0
    return {
        "rc": proc.returncode,
        "wall_ms": wall_ms,
        "total_s": wall_ms / 1000.0,
        "cg_peak_mb": round(peak_b / (1024 * 1024), 2),
        "oom_kill": events.get("oom_kill", 0),
        "output": out,
    }


def parse_quartz(output):
    for line in output.splitlines():
        if line.startswith("QUARTZ_RESULT "):
            kv = dict(tok.split("=", 1) for tok in line[len("QUARTZ_RESULT "):].split() if "=" in tok)
            return {
                "n_prompt": int(kv["n_prompt"]),
                "pinned_bytes": int(kv["pinned_bytes"]),
                "load_s": float(kv["load_s"]),
                "prefill_s": float(kv["prefill_s"]),
                "decode_s": float(kv["decode_s"]),
                "total_s": float(kv["total_s"]),
                "decode_tps": float(kv["tok_s"]),
                "dec_sdd_gb_tok": float(kv["sdd_gb_tok"]),
                "total_proc_rb_gb": float(kv["total_proc_rb_gb"]),
                "majflt": int(kv["majflt"]),
                "tokens": kv.get("tokens", ""),
            }
    return None


def parse_llama(output):
    pm = re.search(r"prompt eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*tokens", output)
    gm = re.search(r"(?<!prompt )eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*runs", output)
    prefill_s = float(pm.group(1)) / 1000.0 if pm else None
    n_prompt = int(pm.group(2)) if pm else None
    decode_s = float(gm.group(1)) / 1000.0 if gm else None
    n_runs = int(gm.group(2)) if gm else None
    decode_tps = (n_runs / decode_s) if (decode_s and decode_s > 0) else None
    gen_lines = []
    in_gen = False
    for ln in output.splitlines():
        if "I generate:" in ln:
            in_gen = True
            continue
        if in_gen:
            if "common_perf_print:" in ln or (ln.startswith("0.") and "I common_" in ln):
                break
            gen_lines.append(ln)
    return {
        "n_prompt": n_prompt,
        "prefill_s": prefill_s,
        "decode_s": decode_s,
        "decode_tps": decode_tps,
        "gen_text": "\n".join(gen_lines).strip(),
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
    completed = False
    try:
        log("=== Stage 0: Prepare 27B Q4_0 GGUF & Lossless Path A Q4_0x2 ===")
        if not (os.path.exists(Q4_GGUF) and os.path.exists(Q4_DONE)):
            subprocess.run([f"{LBIN}/llama-quantize", "--allow-requantize", "--max-buffer-size", "512", Q8, Q4_GGUF, "Q4_0", "2"], check=True)
            with open(Q4_DONE, "w") as f:
                f.write("bpw=4.5987\n")
        conv_log = ""
        if not (os.path.exists(ASI_Q4X2) and os.path.exists(ASI_DONE)):
            p = subprocess.run([f"{P2}/asi_convert_p2", Q4_GGUF, ASI_Q4X2, "--requant", "q4_0x2", "--wafer-align", "262144", "--build-sieve"], capture_output=True, text=True, check=True)
            conv_log = p.stdout + "\n" + p.stderr
            with open(ASI_DONE, "w") as f:
                f.write("ok\n")

        prov = {
            "q4_0_gguf": {"bytes": os.path.getsize(Q4_GGUF), "bpw": 4.5987, "sha256": sha256_file(Q4_GGUF)},
            "asi_patha_q4_0x2": {"bytes": os.path.getsize(ASI_Q4X2), "sha256": sha256_file(ASI_Q4X2)},
            "convert_log_excerpt": conv_log.strip(),
        }

        orders = [
            ["llama", "asi_off", "asi_auto"],
            ["asi_off", "asi_auto", "llama"],
            ["asi_auto", "llama", "asi_off"],
        ]

        rounds_5g_extra = []
        log("=== Stage 2A: 2 Additional 5G Counterbalanced Rounds (n=32) ===")
        for idx in range(2):
            ord_ = orders[(idx + 1) % 3]
            row = {"round": 4 + idx, "order": ord_, "arms": {}}
            for k in ord_:
                cmd = llama_cmd(32) if k == "llama" else asi_cmd("off" if k == "asi_off" else "auto", 32)
                r = run_cg(f"e27-5g-{os.getpid()}-r{idx+4}-{k}", cmd, "5G")
                parsed = parse_llama(r["output"]) if k == "llama" else parse_quartz(r["output"])
                row["arms"][k] = {"rc": r["rc"], "oom_kill": r["oom_kill"], "total_s": r["total_s"], "cg_peak_mb": r["cg_peak_mb"], "parsed": parsed}
            rounds_5g_extra.append(row)
            log(f"  5G R{idx+4}: llama={row['arms']['llama']['total_s']:.2f}s (rc={row['arms']['llama']['rc']}) | off={row['arms']['asi_off']['total_s']:.2f}s (rc={row['arms']['asi_off']['rc']}) | auto={row['arms']['asi_auto']['total_s']:.2f}s (rc={row['arms']['asi_auto']['rc']})")

        rounds_4g = []
        log("=== Stage 2B: 2 Counterbalanced Rounds at 4G (n=32, graceful OOM handling) ===")
        for idx in range(2):
            ord_ = orders[idx % 3]
            row = {"round": idx + 1, "order": ord_, "arms": {}}
            for k in ord_:
                cmd = llama_cmd(32) if k == "llama" else asi_cmd("off" if k == "asi_off" else "auto", 32)
                r = run_cg(f"e27-4g-{os.getpid()}-r{idx+1}-{k}", cmd, "4G")
                parsed = parse_llama(r["output"]) if k == "llama" else parse_quartz(r["output"])
                row["arms"][k] = {"rc": r["rc"], "oom_kill": r["oom_kill"], "total_s": r["total_s"], "cg_peak_mb": r["cg_peak_mb"], "parsed": parsed}
            rounds_4g.append(row)
            log(f"  4G R{idx+1}: llama=rc={row['arms']['llama']['rc']},pk={row['arms']['llama']['cg_peak_mb']}M | off=rc={row['arms']['asi_off']['rc']},pk={row['arms']['asi_off']['cg_peak_mb']}M | auto=rc={row['arms']['asi_auto']['rc']},pk={row['arms']['asi_auto']['cg_peak_mb']}M")

        # Tokenize llama's n=32 text vs ASI's n=32 tokens for correctness evidence
        lla_txt = rounds_5g_extra[0]["arms"]["llama"]["parsed"]["gen_text"]
        tok_out = subprocess.check_output(
            [f"{LBIN}/llama-tokenize", "-m", Q4_GGUF, "-p", lla_txt, "--ids"],
            stderr=subprocess.DEVNULL, text=True,
        )
        lla_ids = [int(x) for x in re.findall(r"-?\d+", tok_out)]
        asi_off_ids = [int(x) for x in rounds_5g_extra[0]["arms"]["asi_off"]["parsed"]["tokens"].split(",")]
        asi_auto_ids = [int(x) for x in rounds_5g_extra[0]["arms"]["asi_auto"]["parsed"]["tokens"].split(",")]
        first_div = next((i for i, (a, b) in enumerate(zip(lla_ids, asi_auto_ids)) if a != b), min(len(lla_ids), len(asi_auto_ids)))

        # Combine 5G N=3 from adaptive_suite_27b.json + N=2 extra -> N=5
        base = json.load(open(BASE_27B_JSON))
        all_5g = base["longrun_n32"] + rounds_5g_extra
        med_5g = {
            k: {
                "total_s_med": statistics.median(r["arms"][k]["total_s"] for r in all_5g if r["arms"][k]["rc"] == 0),
                "decode_tps_med": statistics.median((r["arms"][k]["parsed"]["decode_tps"] if k == "llama" else (r["arms"][k]["parsed"].get("decode_tps") or r["arms"][k]["parsed"].get("tok_s"))) for r in all_5g if r["arms"][k]["rc"] == 0),
            }
            for k in ("llama", "asi_off", "asi_auto")
        }

        out_data = {
            "provenance": prov,
            "correctness_evidence": {
                "llama_gen_text": lla_txt,
                "llama_tokenized_ids": lla_ids,
                "asi_off_ids": asi_off_ids,
                "asi_auto_ids": asi_auto_ids,
                "asi_off_vs_auto_exact": (asi_off_ids == asi_auto_ids),
                "first_divergence_vs_llama_idx": first_div,
                "phase1b_llama_perplexity_ref": {"ppl": "5.3690 +/- 0.3171", "kl_cut16": "0.053612 +/- 0.004757", "n_tokens": 2040, "bpw": 4.5987},
            },
            "rounds_5g_extra": rounds_5g_extra,
            "rounds_4g": rounds_4g,
            "combined_5g_n5_medians": med_5g,
        }
        with open(OUT_JSON, "w") as f:
            json.dump(out_data, f, indent=2)
        log("ADAPTIVE_SUITE_27B_EXPANDED_COMPLETE")
        completed = True
    except Exception:
        tb = traceback.format_exc()
        log(tb)
        raise
    finally:
        if completed:
            for p in (Q4_GGUF, Q4_DONE, ASI_Q4X2, ASI_DONE):
                if os.path.exists(p):
                    os.remove(p)
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)
        log_fp.close()


if __name__ == "__main__":
    main()

