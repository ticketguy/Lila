#!/usr/bin/env python3
"""
Step 4B Analyzer:
1. Exports source/paper/audit_bundle_2026-11-20/06_e06_overhead_n15_v2_per_trial.csv
   matching the column schema of 02_e03_n15_per_trial.csv.
2. Computes median, IQR (Q75-Q25), min, max, and paired block differences (tok/s & ms/tok)
   across working (liblila_asi.so), candidate (liblila_asi_state_centric.so), and llama_cpp.
3. Audits steal_jiffies, iowait_jiffies, cpu_total_jiffies, and checks for any throttling dips (< 15.0 tok/s).
4. Compares clean working (v2.4 Sieve) & llama_cpp against 02_e03_n15_per_trial.csv / 02_e03_n15_raw.json
   to determine whether the 02_e03_n15 baseline had any throttling contamination.
5. Writes source/paper/audit_bundle_2026-11-20/06_e06_overhead_n15_v2_audit.json.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import statistics
import sys
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent


def quantiles_iqr(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {"median": 0.0, "iqr": 0.0, "q25": 0.0, "q75": 0.0, "min": 0.0, "max": 0.0, "mean": 0.0}
    s = sorted(vals)
    med = statistics.median(s)
    if len(s) >= 4:
        qs = statistics.quantiles(s, n=4, method="inclusive")
        q25, q75 = qs[0], qs[2]
    else:
        q25, q75 = s[0], s[-1]
    return {
        "median": round(med, 4),
        "iqr": round(q75 - q25, 4),
        "q25": round(q25, 4),
        "q75": round(q75, 4),
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
        "mean": round(statistics.mean(s), 4),
    }


def extract_trials_from_compare_json(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if "blocks" in data:
        for b in data["blocks"]:
            b_idx = int(b["block"])
            order = b.get("order", [])
            results = b.get("results", {})
            for pos_idx, prof in enumerate(order):
                if prof not in results:
                    continue
                r = results[prof]
                rows.append({
                    "block": b_idx,
                    "order_position": pos_idx,
                    "profile": prof,
                    "t1_ttft": float(r.get("t1_ttft", 0.0)),
                    "t1_dec": float(r.get("t1_dec", 0.0)),
                    "t2_ttft": float(r.get("t2_ttft", 0.0)),
                    "t2_dec": float(r.get("t2_dec", 0.0)),
                    "long_prefill_tps": float(r.get("long_prefill_tps", 0.0)),
                    "rss_mb": float(r.get("rss_mb", 0.0)),
                    "vm_hwm_mb": float(r.get("vm_hwm_mb", 0.0)),
                    "load_s": float(r.get("load_s", 0.0)),
                    "load_open_s": float(r.get("load_open_s", 0.0)),
                    "steal_jiffies": int(r.get("steal_jiffies", 0)),
                    "iowait_jiffies": int(r.get("iowait_jiffies", 0)),
                    "cpu_total_jiffies": int(r.get("cpu_total_jiffies", r.get("total_jiffies", 0))),
                    "worker_monotonic_s": float(r.get("worker_monotonic_s", 0.0)),
                    "completed_at_utc": str(r.get("completed_at_utc", "")),
                })
    return rows


def summarize_profile_rows(rows: List[Dict[str, Any]], prof: str) -> Dict[str, Any]:
    prows = [r for r in rows if r["profile"] == prof]
    prows.sort(key=lambda x: int(x["block"]))
    metrics = ("t1_ttft", "t1_dec", "t2_ttft", "t2_dec", "long_prefill_tps", "rss_mb", "load_s")
    out: Dict[str, Any] = {"n_blocks": len(prows)}
    for m in metrics:
        vals = [float(r[m]) for r in prows]
        st = quantiles_iqr(vals)
        if m in ("t1_dec", "t2_dec") and st["median"] > 0:
            st["median_ms_per_tok"] = round(1000.0 / st["median"], 3)
            st["dips_below_15_tok_s"] = [
                {"block": int(r["block"]), m: round(float(r[m]), 3)}
                for r in prows if float(r[m]) < 15.0
            ]
        out[m] = st
    out["steal_jiffies_total"] = sum(int(r.get("steal_jiffies") or 0) for r in prows)
    out["iowait_jiffies_total"] = sum(int(r.get("iowait_jiffies") or 0) for r in prows)
    out["cpu_total_jiffies_total"] = sum(int(r.get("cpu_total_jiffies") or r.get("total_jiffies") or 0) for r in prows)
    return out


def paired_summary(rows: List[Dict[str, Any]], cand_prof: str, ctrl_prof: str) -> Dict[str, Any]:
    by_b_cand = {int(r["block"]): r for r in rows if r["profile"] == cand_prof}
    by_b_ctrl = {int(r["block"]): r for r in rows if r["profile"] == ctrl_prof}
    common = sorted(set(by_b_cand.keys()) & set(by_b_ctrl.keys()))
    out: Dict[str, Any] = {"n_paired_blocks": len(common)}
    for m, higher_better in (
        ("t1_dec", True),
        ("t2_dec", True),
        ("t1_ttft", False),
        ("t2_ttft", False),
        ("long_prefill_tps", True),
        ("rss_mb", False),
        ("load_s", False),
    ):
        pct_gains: List[float] = []
        for b in common:
            c_val = float(by_b_cand[b][m])
            w_val = float(by_b_ctrl[b][m])
            if w_val <= 0 or c_val <= 0:
                continue
            if higher_better:
                pct = 100.0 * (c_val - w_val) / w_val
            else:
                pct = 100.0 * (w_val - c_val) / w_val
            pct_gains.append(pct)
        c_med = statistics.median(float(by_b_cand[b][m]) for b in common) if common else 0.0
        w_med = statistics.median(float(by_b_ctrl[b][m]) for b in common) if common else 0.0
        med_rel_pct = (
            100.0 * (c_med - w_med) / w_med if higher_better else 100.0 * (w_med - c_med) / w_med
        ) if w_med > 0 else 0.0
        out[m] = {
            "candidate_median": round(c_med, 4),
            "control_median": round(w_med, 4),
            "unpaired_median_gain_pct": round(med_rel_pct, 3),
            "paired_block_gain_pct": quantiles_iqr(pct_gains),
        }
    return out


def main() -> int:
    v2_json_path = Path(sys.argv[1]) if len(sys.argv) > 1 else (HERE / "06_e06_overhead_n15_v2.json")
    assert v2_json_path.exists(), f"Missing {v2_json_path}"

    v2_data = json.loads(v2_json_path.read_text(encoding="utf-8"))
    v2_rows = extract_trials_from_compare_json(v2_data)
    assert v2_rows, f"No trial rows extracted from {v2_json_path}"

    # Export per-trial CSV matching 02_e03_n15_per_trial.csv columns
    ref_csv = HERE / "02_e03_n15_per_trial.csv"
    fieldnames = list(v2_rows[0].keys())
    if ref_csv.exists():
        with ref_csv.open("r", encoding="utf-8") as f:
            r = csv.reader(f)
            ref_header = next(r, None)
            if ref_header:
                for col in ref_header:
                    if col not in fieldnames:
                        fieldnames.append(col)
                # Keep ref_header order first
                ordered = [c for c in ref_header if c in fieldnames] + [c for c in fieldnames if c not in ref_header]
                fieldnames = ordered

    out_csv = HERE / "06_e06_overhead_n15_v2_per_trial.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in v2_rows:
            w.writerow(row)

    profiles = sorted({r["profile"] for r in v2_rows})
    prof_summaries = {p: summarize_profile_rows(v2_rows, p) for p in profiles}

    # Load 02_e03_n15_per_trial.csv to audit baseline cleanliness
    e03_audit: Dict[str, Any] = {}
    if ref_csv.exists():
        with ref_csv.open("r", encoding="utf-8") as f:
            e03_rows = list(csv.DictReader(f))
        e03_profs = sorted({r["profile"] for r in e03_rows})
        for ep in e03_profs:
            e03_audit[ep] = summarize_profile_rows(e03_rows, ep)

    audit = {
        "source_json": str(v2_json_path),
        "per_trial_csv": str(out_csv),
        "adoption_gate": v2_data.get("adoption_gate", {}),
        "profiles": prof_summaries,
        "paired_comparisons": {
            "e06_candidate_vs_working_sieve": paired_summary(v2_rows, "candidate", "working"),
            "e06_candidate_vs_llama_cpp": paired_summary(v2_rows, "candidate", "llama_cpp"),
            "working_sieve_vs_llama_cpp": paired_summary(v2_rows, "working", "llama_cpp"),
        },
        "baseline_02_e03_n15_cleanliness_audit": e03_audit,
    }
    out_audit = HERE / "06_e06_overhead_n15_v2_audit.json"
    out_audit.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"[Step 4B Audit] Wrote {out_csv}\n[Step 4B Audit] Wrote {out_audit}", flush=True)
    print(json.dumps({
        "profiles": prof_summaries,
        "e06_candidate_vs_working_sieve": audit["paired_comparisons"]["e06_candidate_vs_working_sieve"],
        "baseline_02_e03_candidate_sieve": e03_audit.get("candidate", {}),
        "baseline_02_e03_llama_cpp": e03_audit.get("llama_cpp", {}),
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
