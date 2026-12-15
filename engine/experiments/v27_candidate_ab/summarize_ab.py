#!/usr/bin/env python3
import json
import math
import statistics

BASE = "/home/ticket/workspaces/lila/source/engine/experiments/v27_candidate_ab"

def pct(s, p):
    k = (len(s) - 1) * p
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)

def st(vals):
    s = sorted(vals)
    return {
        "med": statistics.median(s),
        "mean": statistics.mean(s),
        "iqr": pct(s, 0.75) - pct(s, 0.25),
        "stdev": statistics.stdev(s) if len(s) > 1 else 0.0,
        "p95": pct(s, 0.95),
    }

def fmt_row(label, runs, mb_per_tok=None):
    tps = st([r["decode_tps"] for r in runs])
    ms = st([r["ms_per_tok"] for r in runs])
    rss = statistics.median([r["rss_mib"] for r in runs])
    extra = ""
    if mb_per_tok is not None:
        gbps = tps["med"] * mb_per_tok / 1024.0
        ceil_pct = 100.0 * gbps / 12.25
        extra = f" | MB/tok={mb_per_tok:.2f} | GB/s={gbps:.2f} ({ceil_pct:.1f}%)"
    print(f"{label:38s} | tok/s: med={tps['med']:.2f} mean={tps['mean']:.2f} IQR={tps['iqr']:.2f} sd={tps['stdev']:.2f} p95={tps['p95']:.2f} | ms/tok: med={ms['med']:.1f} mean={ms['mean']:.1f} IQR={ms['iqr']:.1f} sd={ms['stdev']:.1f} p95={ms['p95']:.1f}{extra} | RSS={rss:.1f} MiB")

def fmt_paired_delta(label, runs_a, runs_b, key="decode_tps"):
    ratios = [(b[key] / a[key] - 1.0) * 100.0 for a, b in zip(runs_a, runs_b)]
    rs = st(ratios)
    med_delta = (statistics.median([b[key] for b in runs_b]) / statistics.median([a[key] for a in runs_a]) - 1.0) * 100.0
    print(f"  -> Paired delta ({label}): median_of_medians={med_delta:+.2f}%, per-pair med={rs['med']:+.2f}% (IQR={rs['iqr']:.2f}%, mean={rs['mean']:+.2f}%)")

def main():
    d = json.load(open(f"{BASE}/bench_results.json"))
    print(f"loadavg_before: {d['loadavg_before']}")
    print(f"loadavg_after:  {d['loadavg_after']}\n")

    print("=== TABLE 1: Pure B=1 Decode (SPEC=0, Sieve 1bit1024 K=2048, 2T, n=64, taskset -c 0,2) ===")
    t1 = d["tables"]["table1"]
    fmt_row("Q6_K v2.6.0", t1["q6k_v26"], 442.20)
    fmt_row("Q6_K v2.7-cand", t1["q6k_v27"], 442.20)
    fmt_paired_delta("Q6_K v2.7 vs v2.6", t1["q6k_v26"], t1["q6k_v27"])
    fmt_row("Q4R v2.6.0 col-50%", t1["q4_v26_col50"], 274.96)
    fmt_row("Q4R v2.7-cand dense row-major", t1["q4_v27_dense_rm"], 298.36)
    fmt_paired_delta("Q4R dense-rm v2.7 vs col50 v2.6", t1["q4_v26_col50"], t1["q4_v27_dense_rm"])
    fmt_row("Q4R v2.6.0 col-50% (diag pair)", t1["q4_diag_v26"], 274.96)
    fmt_row("Q4R v2.7-cand col-50% (diag)", t1["q4_diag_v27_col50"], 274.96)
    fmt_paired_delta("Q4R col50 v2.7 vs v2.6", t1["q4_diag_v26"], t1["q4_diag_v27_col50"])

    print("\n=== TABLE 2: Speculative Decode (Die-Bing SPEC=1, Sieve, 2T, n=64, taskset -c 0,2) ===")
    t2 = d["tables"]["table2"]
    for name, runs in [
        ("Q6_K v2.6.0 (B=3)", t2["q6k_v26"]),
        ("Q6_K v2.7-cand (B=3)", t2["q6k_v27"]),
        ("Q4R v2.6.0 col-50% (B=3)", t2["q4_v26_col50"]),
        ("Q4R v2.7-cand dense row-major (B=2)", t2["q4_v27_dense_rm"]),
    ]:
        fmt_row(name, runs)
        tot_draft = sum(r.get("spec_drafted", 0) for r in runs)
        tot_acc = sum(r.get("spec_accepted", 0) for r in runs)
        tot_batches = sum(r.get("spec_batches", 0) for r in runs)
        tot_eval = sum(r.get("spec_eval_calls", 64) for r in runs)
        # In Die-Bing: each batch verifies 1 + k tokens; total weight passes = batches + unbatched_eval_calls
        # Or more precisely: spec_eval_calls = 64, and each accepted draft saves 1 weight pass, so passes = 64 - accepted (per run)!
        tot_passes = sum(64 - r.get("spec_accepted", 0) for r in runs)
        acc_rate = 100.0 * tot_acc / tot_draft if tot_draft else 0.0
        eff_tok_pass = tot_eval / tot_passes if tot_passes else 0.0
        print(f"   overall: drafted={tot_draft} accepted={tot_acc} ({acc_rate:.2f}%) eff_tok/pass={eff_tok_pass:.3f}")
        for dom in ["prose", "code", "json"]:
            dr = [r for r in runs if r.get("domain") == dom]
            dd = sum(r.get("spec_drafted", 0) for r in dr)
            da = sum(r.get("spec_accepted", 0) for r in dr)
            dp = sum(64 - r.get("spec_accepted", 0) for r in dr)
            de = sum(r.get("spec_eval_calls", 64) for r in dr)
            dtps = statistics.median([r["decode_tps"] for r in dr])
            print(f"   domain={dom:5s}: med_tps={dtps:.2f} accepted={da}/{dd} ({100.0*da/dd if dd else 0:.2f}%) eff_tok/pass={de/dp if dp else 0:.3f}")
    fmt_paired_delta("Q6_K SPEC v2.7 vs v2.6", t2["q6k_v26"], t2["q6k_v27"])
    fmt_paired_delta("Q4R SPEC v2.7 dense-rm vs v2.6 col50", t2["q4_v26_col50"], t2["q4_v27_dense_rm"])

    print("\n=== TABLE 2b: Anchor B=4 Parallel Branch Sub-Table (N=15, taskset -c 0,2) ===")
    t2b = d["tables"]["table2b"]
    for name, runs in [("Q6_K v2.7-cand", t2b["q6k_v27"]), ("Q4R dense row-major v2.7-cand", t2b["q4_v27_dense_rm"])]:
        seq = st([r["seq_4x1_ms"] for r in runs])
        par = st([r["par_b4_ms"] for r in runs])
        spd = st([r["speedup"] for r in runs])
        t1m = [r["top1_match"] for r in runs]
        print(f"{name:32s} | seq_4x1_ms: med={seq['med']:.2f} mean={seq['mean']:.2f} IQR={seq['iqr']:.2f} p95={seq['p95']:.2f} | par_b4_ms: med={par['med']:.2f} mean={par['mean']:.2f} IQR={par['iqr']:.2f} p95={par['p95']:.2f} | speedup: med={spd['med']:.2f}x | top1={min(t1m)}-{max(t1m)}/4")

    print("\n=== TABLE 3: Prefill (128 & 256 tokens, 2T pinned 0,2 vs 4T pinned 0,1,2,3 / auto-split) ===")
    t3 = d["tables"]["table3"]
    for k in ["q6k_128_2t", "q6k_128_4t", "q4r_128_2t", "q4r_128_4t", "q6k_256_2t", "q6k_256_4t", "q4r_256_2t", "q4r_256_4t"]:
        a = st([r["prefill_tps"] for r in t3[k]["v26"]])
        b = st([r["prefill_tps"] for r in t3[k]["v27"]])
        ams = st([r["prefill_ms"] for r in t3[k]["v26"]])
        bms = st([r["prefill_ms"] for r in t3[k]["v27"]])
        delta = (b["med"] / a["med"] - 1.0) * 100.0
        print(f"{k:12s} | v2.6: med={a['med']:.2f} tok/s ({ams['med']:.1f} ms, IQR={a['iqr']:.2f}, p95={a['p95']:.2f}) | v2.7: med={b['med']:.2f} tok/s ({bms['med']:.1f} ms, IQR={b['iqr']:.2f}, p95={b['p95']:.2f}) | delta={delta:+.2f}%")

if __name__ == "__main__":
    main()
