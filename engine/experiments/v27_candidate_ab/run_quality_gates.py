#!/usr/bin/env python3
import fcntl
import json
import os
import subprocess

BASE = "/home/ticket/workspaces/lila/source/engine/experiments/v27_candidate_ab"
H_V26 = f"{BASE}/build/ab_harness_v26"
H_V27 = f"{BASE}/build/ab_harness_v27"
PPL_V26 = f"{BASE}/build/eval_ppl_2048_v26"
PPL_V27 = f"{BASE}/build/eval_ppl_2048_v27"

M_Q6K = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi"
M_V26_R4 = "/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi"
M_V27_RM = "/tmp/v27_ab_rowmajor.asi"

def get_tokens(harness, model, domain, spec, keep=None):
    env = os.environ.copy()
    env["LILA_ASI_LMHEAD_MODE"] = "1bit1024"
    env["LILA_ASI_LMHEAD_K"] = "2048"
    env["LILA_ASI_SPECULATIVE"] = str(spec)
    if keep is not None:
        env["LILA_ASI_FFN_SPARSE_KEEP"] = str(keep)
    cmd = ["taskset", "-c", "0,2", harness, "decode", model, "--threads", "2", "--n-gen", "64", "--domain", domain, "--print-tokens"]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    for line in p.stdout.splitlines():
        if line.startswith("TOKENS "):
            return [int(x) for x in line.split()[1:]]
    raise RuntimeError(f"No TOKENS line in output: {p.stdout}")

def run_ppl(bin_path, ref_model, test_model, keep=None):
    env = os.environ.copy()
    if keep is not None:
        env["LILA_ASI_FFN_SPARSE_KEEP"] = str(keep)
    cmd = ["taskset", "-c", "0,2", bin_path, ref_model, test_model, "2"]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    return p.stdout + "\n" + p.stderr

def main():
    lock_fd = open("/tmp/asi_bench.lock", "w")
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    try:
        parity = {}
        for dom in ["prose", "code", "json"]:
            q6_v26_s0 = get_tokens(H_V26, M_Q6K, dom, 0)
            q6_v27_s0 = get_tokens(H_V27, M_Q6K, dom, 0)
            q6_v27_s1 = get_tokens(H_V27, M_Q6K, dom, 1)
            q4_v27_s0 = get_tokens(H_V27, M_V27_RM, dom, 0, keep=1.0)
            q4_v27_s1 = get_tokens(H_V27, M_V27_RM, dom, 1, keep=1.0)
            parity[dom] = {
                "q6k_v26_vs_v27_match": sum(1 for a, b in zip(q6_v26_s0, q6_v27_s0) if a == b),
                "q6k_spec1_vs_spec0_match": sum(1 for a, b in zip(q6_v27_s1, q6_v27_s0) if a == b),
                "q4r_dense_spec1_vs_spec0_match": sum(1 for a, b in zip(q4_v27_s1, q4_v27_s0) if a == b),
                "total": len(q6_v26_s0),
            }
            print(f"PARITY {dom}: {parity[dom]}", flush=True)

        print("Running eval_ppl_2048_v26 (Q6_K vs v2.6.0 Q4R col-50%)...", flush=True)
        ppl_v26_out = run_ppl(PPL_V26, M_Q6K, M_V26_R4, keep=0.5)
        print(ppl_v26_out, flush=True)

        print("Running eval_ppl_2048_v27 (Q6_K vs v2.7-cand Q4R dense row-major)...", flush=True)
        ppl_v27_out = run_ppl(PPL_V27, M_Q6K, M_V27_RM, keep=1.0)
        print(ppl_v27_out, flush=True)

        with open(f"{BASE}/quality_results.json", "w") as f:
            json.dump({"parity": parity, "ppl_v26": ppl_v26_out, "ppl_v27": ppl_v27_out}, f, indent=2)
        print("QUALITY_GATES_COMPLETE", flush=True)
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()

if __name__ == "__main__":
    main()
