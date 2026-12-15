#!/usr/bin/env python3
import fcntl
import json
import os
import statistics
import subprocess
import sys

sys.path.insert(0, "/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27")
import run_step7_08b as s7

def main():
    lock_fd = open("/tmp/asi_bench.lock", "w")
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    out = {}
    try:
        load_str, waited = s7.wait_quiet_cpu(0.25, 600)
        mhz_before = s7.read_cpu_mhz()
        print(f"QUIET_CPU_PART2 loadavg='{load_str}' waited_s={waited:.1f} mhz={mhz_before}", flush=True)
        out["loadavg_before"] = load_str
        out["cpu_mhz_before"] = mhz_before

        for mp in [s7.M_GGUF, s7.M_Q6K, s7.M_V26, s7.M_V27]:
            subprocess.run(["sh", "-c", f"cat {mp} > /dev/null"], check=True)

        env_s1_v26 = {"LILA_ASI_LMHEAD_MODE": "1bit1024", "LILA_ASI_LMHEAD_K": "2048", "LILA_ASI_SPECULATIVE": "1", "LILA_ASI_SPEC_STATS": "1", "LILA_ASI_FFN_SPARSE_KEEP": "0.5"}
        env_s1_v27 = {"LILA_ASI_LMHEAD_MODE": "1bit1024", "LILA_ASI_LMHEAD_K": "2048", "LILA_ASI_SPECULATIVE": "1", "LILA_ASI_SPEC_STATS": "1", "LILA_ASI_FFN_SPARSE_KEEP": "1.0"}

        print("=== 2C.4 Table 4: Speculative Decode (SPEC=1, 2T, N=15) ===", flush=True)
        s_arms = [
            ("llama_lookup_q4km", lambda dom: s7.run_llama_lookup(dom, 64)),
            ("v26_q6k",           lambda dom: s7.run_asi(["taskset", "-c", "0,2", s7.H_V26, "decode", s7.M_Q6K, "--threads", "2", "--n-gen", "64", "--domain", dom], env_s1_v26)),
            ("v26_q4r_col50",     lambda dom: s7.run_asi(["taskset", "-c", "0,2", s7.H_V26, "decode", s7.M_V26, "--threads", "2", "--n-gen", "64", "--domain", dom], env_s1_v26)),
            ("v27_q6k",           lambda dom: s7.run_asi(["taskset", "-c", "0,2", s7.H_V27, "decode", s7.M_Q6K, "--threads", "2", "--n-gen", "64", "--domain", dom], env_s1_v27)),
            ("v27_q4r_rm100",     lambda dom: s7.run_asi(["taskset", "-c", "0,2", s7.H_V27, "decode", s7.M_V27, "--threads", "2", "--n-gen", "64", "--domain", dom], env_s1_v27)),
        ]
        for w in range(2):
            for _, fn in s_arms:
                fn(s7.DOMAINS[w % 3])
        s_tps = {k: [] for k, _ in s_arms}
        s_draft = {k: 0 for k, _ in s_arms}
        s_acc = {k: 0 for k, _ in s_arms}
        s_rss = {k: [] for k, _ in s_arms}
        s_samples = {}
        for i in range(15):
            dom = s7.DOMAINS[i % 3]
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
                "tps": s7.summarize(s_tps[k]),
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

        _, load_after = s7.read_loadavg()
        out["loadavg_after"] = load_after
        out["cpu_mhz_after"] = s7.read_cpu_mhz()
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()

    # Run Quality Gate standalone (acquires /tmp/asi_bench.lock itself)
    print("=== 2C.5 Quality Gate (>= 2048 tokens + Parity) ===", flush=True)
    subprocess.run(["python3", f"{s7.V27D}/run_quality_gates.py"], check=True)
    with open(f"{s7.V27D}/quality_results.json") as f:
        out["quality_gates"] = json.load(f)

    # Check add_bos_token on 0.8B GGUF
    with open(s7.M_GGUF, "rb") as f:
        hdr = f.read(1024 * 1024)
    idx = hdr.find(b"add_bos_token")
    out["gguf_08b_add_bos_idx"] = idx

    with open(f"{s7.RDIR}/step7b_spec_and_ppl.json", "w") as f:
        json.dump(out, f, indent=2)
    print("STEP7B_COMPLETE", flush=True)

if __name__ == "__main__":
    main()
