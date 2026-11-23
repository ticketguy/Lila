#!/usr/bin/env python3
"""Recompute E03 N=15 ratios directly from 02_e03_n15_per_trial.csv (both ratio-of-medians and median-of-pair-ratios)."""
import csv
import statistics
from pathlib import Path

CSV_PATH = Path(__file__).resolve().parent / "02_e03_n15_per_trial.csv"
METRICS = [
    ("t1_ttft", "lower"),
    ("t1_dec", "higher"),
    ("t2_ttft", "lower"),
    ("t2_dec", "higher"),
    ("long_prefill_tps", "higher"),
    ("rss_mb", "lower"),
    ("load_s", "lower"),
]

by_prof = {}
with CSV_PATH.open("r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        by_prof.setdefault(row["profile"], {})[int(row["block"])] = row

blocks = sorted(by_prof["candidate"].keys())
print(f"Loaded {len(blocks)} blocks from {CSV_PATH.name}\n")

for ctrl in ("working", "working_nospec", "llama_cpp", "llama_cpp_prefill"):
    print(f"=== candidate vs {ctrl} ===")
    for metric, direction in METRICS:
        cand_vals = [float(by_prof["candidate"][b][metric]) for b in blocks]
        ctrl_vals = [float(by_prof[ctrl][b][metric]) for b in blocks]
        med_cand = statistics.median(cand_vals)
        med_ctrl = statistics.median(ctrl_vals)
        if direction == "higher":
            ratio_of_medians_pct = (med_cand / med_ctrl - 1.0) * 100.0
            pair_gains = [(a / b - 1.0) * 100.0 for a, b in zip(cand_vals, ctrl_vals)]
        else:
            ratio_of_medians_pct = (med_ctrl / med_cand - 1.0) * 100.0
            pair_gains = [(b / a - 1.0) * 100.0 for a, b in zip(cand_vals, ctrl_vals)]
        med_of_pair_ratios_pct = statistics.median(pair_gains)
        print(
            f"  {metric:16s} | med={med_cand:8.3f} vs {med_ctrl:8.3f} "
            f"| ratio_of_medians={ratio_of_medians_pct:+7.2f}% "
            f"| median_of_pair_ratios={med_of_pair_ratios_pct:+7.2f}%"
        )
    print()
