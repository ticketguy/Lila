#!/usr/bin/env python3
"""
Step 2 Quiet-Machine N=15 Decode & Overhead Runner (5-Profile Interleaved):
  1. working           : Previous promoted Sieve baseline (engine/asi/liblila_asi_promoted_sieve.so, SHA-256 56c0b61b...)
  2. e06_only          : Isolated Exp E06 State-Centric library (engine/experiments/state_centric_c/build/liblila_asi_state_centric.so)
  3. candidate         : Integrated Sieve + E04 + E05 (asleep) + E06 candidate (engine/asi/liblila_asi_candidate.so)
  4. llama_cpp_decode  : Fixed decode-tuned C++ llama.cpp control (best_decode.json)
  5. llama_cpp_prefill : Fixed prefill-tuned C++ llama.cpp control (best_prefill.json)

Features:
  - Enforces a truly quiet machine (refuses to run if lila.service is active).
  - Exports dedicated per-trial CSV to `paper/audit_bundle_2026-11-20/07_integrated_ab_n15_quiet_per_trial.csv`
    (never overwrites `06_e06_overhead_n15_v2_per_trial.csv`).
  - Computes BOTH Ratio-of-Medians 95% bootstrap CI AND Paired-Difference 95% bootstrap CI
    against an explicit +-3% equivalence margin.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.tests import bench_strict_bar as bench
from engine.experiments.compare_native import (
    METRICS,
    balanced_orders,
    child_environment,
    compare,
    conservative_adoption_gate,
    run_profile,
    write_record,
)


def ratio_of_medians_ci(
    cand: List[float],
    ctrl: List[float],
    direction: str,
    n_boot: int = 10000,
    seed: int = 20261121,
) -> Dict[str, Any]:
    med_c = statistics.median(cand)
    med_w = statistics.median(ctrl)
    if direction == "higher":
        point = (med_c / med_w - 1.0) * 100.0
    else:
        point = (med_w / med_c - 1.0) * 100.0

    rng = random.Random(seed)
    n = len(cand)
    boots: List[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        mc = statistics.median(cand[i] for i in idxs)
        mw = statistics.median(ctrl[i] for i in idxs)
        b = (mc / mw - 1.0) * 100.0 if direction == "higher" else (mw / mc - 1.0) * 100.0
        boots.append(b)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[min(n_boot - 1, int(0.975 * n_boot))]
    return {
        "ratio_of_medians_pct": round(point, 3),
        "ci95_lo_pct": round(lo, 3),
        "ci95_hi_pct": round(hi, 3),
        "equivalent_within_pm3pct": bool(lo >= -3.0 and hi <= 3.0),
    }


def paired_diff_ci(
    cand: List[float],
    ctrl: List[float],
    n_boot: int = 10000,
    seed: int = 20261121,
) -> Dict[str, Any]:
    diffs = [a - b for a, b in zip(cand, ctrl)]
    point = statistics.median(diffs)
    rng = random.Random(seed)
    n = len(diffs)
    boots = sorted(statistics.median(rng.choices(diffs, k=n)) for _ in range(n_boot))
    lo = boots[int(0.025 * n_boot)]
    hi = boots[min(n_boot - 1, int(0.975 * n_boot))]
    return {
        "median_diff": round(point, 4),
        "ci95_lo": round(lo, 4),
        "ci95_hi": round(hi, 4),
    }


def enrich_comparison(
    runs: Dict[str, List[Dict[str, Any]]], cand_name: str, ctrl_name: str
) -> Dict[str, Any]:
    base = compare(runs, cand_name, ctrl_name)
    for key, _unit, direction in METRICS:
        a = [float(r[key]) for r in runs[cand_name]]
        b = [float(r[key]) for r in runs[ctrl_name]]
        base[key]["ratio_of_medians"] = ratio_of_medians_ci(a, b, direction)
        base[key]["paired_diff"] = paired_diff_ci(a, b)
    return base


def check_lila_service_state() -> str:
    try:
        res = subprocess.run(
            ["systemctl", "--user", "is-active", "lila.service"],
            capture_output=True,
            text=True,
            check=False,
        )
        return res.stdout.strip() or "unknown"
    except FileNotFoundError:
        return "unavailable"


def get_system_load_snapshot() -> Dict[str, Any]:
    load1, load5, load15 = (0.0, 0.0, 0.0)
    try:
        parts = Path("/proc/loadavg").read_text().split()
        load1, load5, load15 = float(parts[0]), float(parts[1]), float(parts[2])
    except Exception:
        pass
    return {
        "lila_service_state": check_lila_service_state(),
        "loadavg_1m": load1,
        "loadavg_5m": load5,
        "loadavg_15m": load15,
    }


def export_per_trial_csv(record: Dict[str, Any], out_csv: Path) -> None:
    rows: List[Dict[str, Any]] = []
    for b in record["blocks"]:
        b_idx = int(b["block"])
        for pos_idx, prof in enumerate(b["order"]):
            r = b["results"][prof]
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
                "worker_monotonic_s": float(r.get("worker_monotonic_s", 0.0)),
                "completed_at_utc": str(r.get("completed_at_utc", "")),
            })
    fieldnames = list(rows[0].keys())
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Quiet-machine N=15 5-profile ASI benchmark")
    parser.add_argument(
        "--allow-noisy",
        action="store_true",
        default=False,
        help="Allow running even when lila.service is active or loadavg_1m > 0.50",
    )
    cli_args = parser.parse_args(argv)

    start_load = get_system_load_snapshot()
    print(f"Pre-run host state: {start_load}", flush=True)
    if not cli_args.allow_noisy:
        if start_load.get("lila_service_state") == "active":
            raise SystemExit(
                "REFUSING TO RUN N=15: lila.service is active! Stop lila.service first (or pass --allow-noisy)."
            )
        if float(start_load.get("loadavg_1m", 0.0)) > 0.50:
            raise SystemExit(
                f"REFUSING TO RUN N=15: loadavg_1m={start_load['loadavg_1m']} > 0.50! Wait for idle host (or pass --allow-noisy)."
            )

    audit_dir = ROOT / "paper" / "audit_bundle_2026-11-20"
    out_json = audit_dir / "07_integrated_ab_n15_quiet.json"
    out_csv = audit_dir / "07_integrated_ab_n15_quiet_per_trial.csv"

    if out_json.exists():
        out_json.unlink()

    working_lib = str((ROOT / "engine/asi/liblila_asi_promoted_sieve.so").resolve())
    e06_lib = str((ROOT / "engine/experiments/state_centric_c/build/liblila_asi_state_centric.so").resolve())
    candidate_lib = str((ROOT / "engine/asi/liblila_asi_candidate.so").resolve())
    decode_cfg_path = ROOT / "engine/bench/build/tuning/selected/best_decode.json"
    prefill_cfg_path = ROOT / "engine/bench/build/tuning/selected/best_prefill.json"

    sel_dec = json.loads(decode_cfg_path.read_text(encoding="utf-8"))
    opt_dec = bench._load_llama_config(str(decode_cfg_path))
    worker_dec = str(Path(sel_dec.get("native_worker") or bench.DEFAULT_NATIVE_WORKER).resolve())

    sel_pre = json.loads(prefill_cfg_path.read_text(encoding="utf-8"))
    opt_pre = bench._load_llama_config(str(prefill_cfg_path))
    worker_pre = str(Path(sel_pre.get("native_worker") or bench.DEFAULT_NATIVE_WORKER).resolve())

    asi_path = "/tmp/qwen35_0.8b.asi"
    gguf_path = "/home/ticket/workspaces/lila/models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf"

    args = argparse.Namespace(
        asi=asi_path,
        gguf=gguf_path,
        native_worker=worker_dec,
        n=15,
        n_gen=32,
        n_threads=2,
        n_ctx=2048,
        n_batch=512,
        prepopulate=True,
        llama_flash_attn="on",
        lib=working_lib,
    )

    sieve_env = {
        "LILA_ASI_PROFILE": "0",
        "LILA_ASI_SPEC_STATS": "0",
        "LILA_ASI_VERIFY_STATS": "0",
        "LILA_ASI_SPECULATIVE": "1",
        "LILA_ASI_LMHEAD_MODE": "1bit1024",
        "LILA_ASI_LMHEAD_K": "2048",
        "LILA_ASI_SPEC_GATE": "1",
    }

    profiles = [
        {"name": "working", "engine": "asi", "library": working_lib, "environment": dict(sieve_env)},
        {"name": "e06_only", "engine": "asi", "library": e06_lib, "environment": dict(sieve_env)},
        {"name": "candidate", "engine": "asi", "library": candidate_lib, "environment": dict(sieve_env)},
        {
            "name": "llama_cpp_decode",
            "engine": "llama",
            "library": working_lib,
            "environment": {**sieve_env, **sel_dec.get("environment", {})},
            "native_options": opt_dec,
            "native_worker": worker_dec,
        },
        {
            "name": "llama_cpp_prefill",
            "engine": "llama",
            "library": working_lib,
            "environment": {**sieve_env, **sel_pre.get("environment", {})},
            "native_options": opt_pre,
            "native_worker": worker_pre,
        },
    ]

    for prof in profiles:
        args.lib = prof["library"]
        args.native_worker = prof.get("native_worker", worker_dec)
        with child_environment(prof["environment"]):
            prof["provenance"] = bench._collect_run_provenance(args)
    args.native_worker = worker_dec

    prompts = {"t1": bench.T1_PROMPT, "t2": bench.T2_DELTA, "long": bench.LONG_PROMPT}
    tokens = bench._validate_tokens(
        bench._native_request({"op": "tokenize", "model_path": gguf_path, "prompts": prompts}, worker_dec)
    )
    tokens_json = json.dumps(tokens)
    runs: Dict[str, List[Dict[str, Any]]] = {p["name"]: [] for p in profiles}
    orders = balanced_orders(list(runs.keys()), args.n)

    git_commit = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()

    record: Dict[str, Any] = {
        "status": "running",
        "purpose": "Truly quiet-machine N=15 5-profile comparison: working (promoted Sieve) vs e06_only vs candidate (integrated E05+E06) vs llama_cpp_decode vs llama_cpp_prefill",
        "config": {
            "started_at_utc": bench._utc_now(),
            "git_commit": git_commit,
            "candidate_sha256": bench._sha256_file(candidate_lib),
            "host_state_at_start": start_load,
            "n_blocks": args.n,
            "n_gen": args.n_gen,
            "n_threads": args.n_threads,
            "n_ctx": args.n_ctx,
            "n_batch": args.n_batch,
            "prepopulate": args.prepopulate,
            "asi_path": asi_path,
            "asi_sha256": bench._sha256_file(asi_path),
            "gguf_path": gguf_path,
            "gguf_sha256": bench._sha256_file(gguf_path),
            "hardware_passport": bench._collect_hardware_passport(args.n_threads),
            "token_counts": {k: len(v) for k, v in tokens.items()},
            "order_method": "Latin rotations across 5 profiles; reverse each cycle; sequential workers; no sample removal",
        },
        "profiles": profiles,
        "warmups": {},
        "blocks": [],
        "runs": runs,
        "orders": orders,
    }

    write_record(out_json, record)
    for prof in profiles:
        print(f"Warmup: {prof['name']}", flush=True)
        record["warmups"][prof["name"]] = run_profile(args, prof, tokens_json)
        write_record(out_json, record)

    prof_map = {p["name"]: p for p in profiles}
    for idx, order in enumerate(orders):
        block: Dict[str, Any] = {"block": idx + 1, "order": order, "results": {}}
        record["blocks"].append(block)
        for name in order:
            print(f"Block {idx + 1}/{args.n}: {name}", flush=True)
            res = run_profile(args, prof_map[name], tokens_json)
            runs[name].append(res)
            block["results"][name] = res
            print(
                f"  T1={res['t1_dec']:.3f} T2={res['t2_dec']:.3f} tok/s; "
                f"t1_ttft={res['t1_ttft']:.3f}s; prefill={res['long_prefill_tps']:.3f}; RSS={res['rss_mb']:.1f} MiB",
                flush=True,
            )
            write_record(out_json, record)
        for turn in ("t1", "t2"):
            w_ids = block["results"]["working"][turn + "_generated_ids"]
            e_ids = block["results"]["e06_only"][turn + "_generated_ids"]
            c_ids = block["results"]["candidate"][turn + "_generated_ids"]
            if w_ids != e_ids or w_ids != c_ids:
                raise RuntimeError(f"Generated token IDs diverged in block {idx + 1} ({turn})")

    comparisons = {
        "candidate_vs_working": enrich_comparison(runs, "candidate", "working"),
        "e06_only_vs_working": enrich_comparison(runs, "e06_only", "working"),
        "candidate_vs_e06_only": enrich_comparison(runs, "candidate", "e06_only"),
        "candidate_vs_llama_cpp_decode": enrich_comparison(runs, "candidate", "llama_cpp_decode"),
        "candidate_vs_llama_cpp_prefill": enrich_comparison(runs, "candidate", "llama_cpp_prefill"),
        "working_vs_llama_cpp_decode": enrich_comparison(runs, "working", "llama_cpp_decode"),
        "working_vs_llama_cpp_prefill": enrich_comparison(runs, "working", "llama_cpp_prefill"),
    }
    record["comparisons"] = comparisons
    record["generated_ids_exact"] = {
        "candidate_vs_working": True,
        "e06_only_vs_working": True,
        "candidate_vs_e06_only": True,
    }
    record["adoption_gate_candidate_vs_working"] = conservative_adoption_gate(
        comparisons["candidate_vs_working"], args.n, True
    )
    record["adoption_gate_e06_vs_working"] = conservative_adoption_gate(
        comparisons["e06_only_vs_working"], args.n, True
    )
    record["position_counts"] = {
        name: dict(Counter(order.index(name) for order in orders)) for name in runs
    }
    record["status"] = "complete"
    record["config"]["completed_at_utc"] = bench._utc_now()
    write_record(out_json, record)
    export_per_trial_csv(record, out_csv)
    print(f"Saved {out_json} and {out_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
