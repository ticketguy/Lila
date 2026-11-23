#!/usr/bin/env python3
"""Interleave working ASI, isolated ASI candidates and native C++ llama.cpp."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from engine.tests import bench_strict_bar as bench
from engine.experiments.research_checkpoint import checkpoint as research_checkpoint

METRICS = [
    ("t1_ttft", "s", "lower"), ("t1_dec", "tok/s", "higher"),
    ("t2_ttft", "s", "lower"), ("t2_dec", "tok/s", "higher"),
    ("long_prefill_tps", "tok/s", "higher"), ("rss_mb", "MiB", "lower"),
    ("load_s", "s", "lower"),
]


def balanced_orders(names: list[str], n: int) -> list[list[str]]:
    """Rotate position equally, reversing each complete rotation cycle."""
    if len(names) < 3 or len(set(names)) != len(names) or n < 1:
        raise ValueError("Need at least three unique profiles and a positive trial count")
    orders = []
    for i in range(n):
        base = names if (i // len(names)) % 2 == 0 else list(reversed(names))
        offset = i % len(names)
        orders.append(base[offset:] + base[:offset])
    return orders


@contextmanager
def child_environment(overrides: dict[str, str]) -> Iterator[None]:
    """Strict workers run serially; keep profile overrides out of later profiles."""
    missing = object()
    previous = {name: os.environ.get(name, missing) for name in overrides}
    try:
        os.environ.update(overrides)
        yield
    finally:
        for name, value in previous.items():
            if value is missing:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def paired_gain_interval(candidate: list[float], control: list[float], direction: str,
                          n_boot: int = 10000) -> dict[str, Any]:
    if len(candidate) != len(control) or not candidate or any(x <= 0 for x in candidate + control):
        raise ValueError("Paired performance samples must be positive and matched")
    gains = [(a / b - 1) * 100 if direction == "higher" else (b / a - 1) * 100
             for a, b in zip(candidate, control)]
    rng = random.Random(20261116)
    boot = sorted(statistics.median(rng.choices(gains, k=len(gains))) for _ in range(n_boot))
    lo = boot[int(n_boot * .025)]; hi = boot[min(n_boot - 1, int(n_boot * .975))]
    return {"median_pct": statistics.median(gains), "ci95_lo_pct": lo, "ci95_hi_pct": hi,
            "per_block_gain_pct": gains, "method": "paired block bootstrap median; seed=20261116"}


def compare(runs: dict[str, list[dict[str, Any]]], candidate: str, control: str) -> dict[str, Any]:
    result = {}
    for key, unit, direction in METRICS:
        a = [run[key] for run in runs[candidate]]; b = [run[key] for run in runs[control]]
        a_stats = bench._engine_stats(a); b_stats = bench._engine_stats(b)
        p = bench._mann_whitney_u_p(a, b)
        verdict = bench._evaluate_g1_verdict(a, b, a_stats, b_stats, direction, pval=p)
        result[key] = {"unit": unit, "direction": direction, "candidate": a_stats, "control": b_stats,
                       "mwu_p": p, **verdict, "paired_gain": paired_gain_interval(a, b, direction)}
    return result


def conservative_adoption_gate(comparison: dict[str, Any], n: int, exact_outputs: bool) -> dict[str, Any]:
    # An experimental improvement does not automatically authorize replacing the
    # working library. Require zero below the lower bound to preserve the user's
    # no-regression preference. This can leave equal/noisy paths unproven.
    required = list(bench.PRIMARY_METRICS) + ["rss_mb"]
    below_bound = [key for key in required if comparison[key]["paired_gain"]["ci95_lo_pct"] < 0]
    significant_gains = [key for key in bench.PRIMARY_METRICS
        if comparison[key]["paired_gain"]["ci95_lo_pct"] > 0 and comparison[key]["mwu_p"] < .05]
    passed = n >= 15 and exact_outputs and not below_bound and bool(significant_gains)
    return {"decision": "ELIGIBLE_FOR_FURTHER_VALIDATION" if passed else "RETAIN_WORKING",
            "n_at_least_15": n >= 15, "exact_generated_ids": exact_outputs,
            "metrics_without_proven_nonregression": below_bound,
            "significant_primary_gains": significant_gains,
            "rule": "N>=15; exact candidate/working IDs; all primary/RSS paired median gain CI lower bounds >=0; at least one primary gain with MWU p<0.05",
            "limits": "One run and token parity do not establish full quality, novelty, portability or independent reproduction. No automatic installation."}


def write_record(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def run_profile(args: argparse.Namespace, profile: dict[str, Any], tokens_json: str) -> dict[str, Any]:
    wall_before, monotonic_before = time.time(), time.monotonic()
    with child_environment(profile["environment"]):
        result = bench._run_worker_subprocess(profile["engine"], args.asi, args.gguf, profile["library"],
            tokens_json, args.n_ctx, args.n_threads, args.n_batch, args.n_gen,
            prepopulate=args.prepopulate, native_worker=profile.get("native_worker", args.native_worker),
            llama_flash_attn=args.llama_flash_attn, llama_options=profile.get("native_options"))
    wall_elapsed, monotonic_elapsed = time.time() - wall_before, time.monotonic() - monotonic_before
    result["worker_wall_s"] = wall_elapsed
    result["worker_monotonic_s"] = monotonic_elapsed
    result["wall_minus_monotonic_s"] = wall_elapsed - monotonic_elapsed
    result["completed_at_utc"] = bench._utc_now()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--working-lib", default=bench.DEFAULT_LIB_PATH)
    parser.add_argument("--candidate-lib", required=True)
    parser.add_argument("--candidate-manifest", type=Path)
    parser.add_argument("--include-nospec", action="store_true")
    parser.add_argument("--asi", default=bench.DEFAULT_ASI_PATH)
    parser.add_argument("--gguf", default=bench.DEFAULT_GGUF_PATH)
    parser.add_argument("--native-worker", default=None)
    parser.add_argument("--llama-config", type=Path, required=True, help="Required fixed tuned C++ control selected before final measurements")
    parser.add_argument("--extra-llama-config", type=Path, action="append", default=[],
                        help="Also measure strongest lookup/prefill controls when they differ from the decode winner")
    parser.add_argument("--n", type=int, default=15)
    parser.add_argument("--n-gen", type=int, default=32)
    parser.add_argument("--n-threads", type=int, default=2)
    parser.add_argument("--n-ctx", type=int, default=2048)
    parser.add_argument("--n-batch", type=int, default=512)
    parser.add_argument("--llama-flash-attn", choices=("off", "on", "auto"), default="off")
    parser.add_argument("--no-prepopulate", dest="prepopulate", action="store_false", default=True)
    parser.add_argument("--workload", type=Path, help="Optional JSON object with t1,t2,long prompt strings")
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--record-research", action="store_true", help="Archive evidence and update the plain-English journal between rounds")
    parser.add_argument("--research-interval", type=int, default=5, help="Record a journal checkpoint every N complete rounds")
    args = parser.parse_args()
    selected_cpp = json.loads(args.llama_config.read_text())
    cpp_options = bench._load_llama_config(str(args.llama_config))
    args.native_worker = args.native_worker or selected_cpp.get("native_worker") or bench.DEFAULT_NATIVE_WORKER
    if args.n < 1 or args.n_gen < 1 or args.n_threads < 1 or args.research_interval < 1:
        parser.error("Counts must be positive")
    if args.json_out.exists():
        parser.error("Evidence path already exists; select a new capture name")
    quiet = {"LILA_ASI_PROFILE": "0", "LILA_ASI_SPEC_STATS": "0", "LILA_ASI_VERIFY_STATS": "0"}
    profiles = [
        {"name": "working", "engine": "asi", "library": str(Path(args.working_lib).resolve()),
         "environment": {**quiet, "LILA_ASI_SPECULATIVE": "1"}},
        {"name": "candidate", "engine": "asi", "library": str(Path(args.candidate_lib).resolve()),
         "environment": {**quiet, "LILA_ASI_SPECULATIVE": "1"}},
        {"name": "llama_cpp", "engine": "llama", "library": str(Path(args.working_lib).resolve()),
         "environment": {**quiet, **selected_cpp.get("environment", {})}, "native_options": cpp_options},
    ]
    if args.include_nospec:
        profiles.append({"name": "working_nospec", "engine": "asi", "library": str(Path(args.working_lib).resolve()),
                         "environment": {**quiet, "LILA_ASI_SPECULATIVE": "0"}})
    cpp_configs = [(args.llama_config, selected_cpp), *[(path, json.loads(path.read_text())) for path in args.extra_llama_config]]
    cpp_identities = set()
    config_records = []
    for index, (path, selected) in enumerate(cpp_configs):
        options = bench._load_llama_config(str(path))
        worker = str(Path((args.native_worker if index == 0 else selected.get("native_worker")) or args.native_worker).resolve())
        environment = {**quiet, **selected.get("environment", {})}
        key = json.dumps({"worker": worker, "options": options, "environment": environment}, sort_keys=True)
        config_records.append({"path": str(path.resolve()), "sha256": bench._sha256_file(str(path)), "data": selected})
        if key in cpp_identities:
            continue
        cpp_identities.add(key)
        if selected.get("exact_reference_ids") is False:
            print("C++ output identity FAILED for " + str(path) + "; measure its speed without claiming quality equivalence", flush=True)
        if selected.get("native_worker_sha256") and bench._sha256_file(worker) != selected["native_worker_sha256"]:
            raise RuntimeError("Selected C++ worker changed after tuning")
        if selected.get("native_build_manifest_sha256"):
            manifest = Path(worker).parent.parent / "native_build_manifest.json"
            if not manifest.is_file() or bench._sha256_file(str(manifest)) != selected["native_build_manifest_sha256"]:
                raise RuntimeError("Selected C++ build changed after tuning")
        if selected.get("gguf_sha256") and bench._sha256_file(args.gguf) != selected["gguf_sha256"]:
            raise RuntimeError("Selected C++ control was tuned on different weights")
        if index == 0:
            profiles[2].update(native_worker=worker)
        else:
            name = "llama_cpp_" + selected.get("objective", str(index))
            if name in {profile["name"] for profile in profiles}:
                raise ValueError("Extra C++ control names must be unique")
            profiles.append({"name": name, "engine": "llama", "library": str(Path(args.working_lib).resolve()),
                             "environment": environment, "native_options": options, "native_worker": worker})
    default_worker = args.native_worker
    for profile in profiles:
        args.lib = profile["library"]
        args.native_worker = profile.get("native_worker", default_worker)
        with child_environment(profile["environment"]):
            profile["provenance"] = bench._collect_run_provenance(args)
        if not profile["provenance"]["upstream_manifest_verified"]:
            raise RuntimeError("Experiments require a verified clean native C++ baseline")
    args.native_worker = default_worker
    candidate_manifest = None
    if args.candidate_manifest:
        candidate_manifest = json.loads(args.candidate_manifest.read_text())
        expected = candidate_manifest["artifacts"]["liblila_asi_candidate.so"]["sha256"]
        if expected != profiles[1]["provenance"]["asi_runtime_sha256"]:
            raise RuntimeError("Candidate library differs from supplied build manifest")
    prompts = {"t1": bench.T1_PROMPT, "t2": bench.T2_DELTA, "long": bench.LONG_PROMPT}
    if args.workload:
        prompts = json.loads(args.workload.read_text())
        if set(prompts) != {"t1", "t2", "long"} or any(not isinstance(x, str) or not x for x in prompts.values()):
            raise ValueError("Workload needs exactly three nonempty prompt strings")
    tokens = bench._validate_tokens(bench._native_request(
        {"op": "tokenize", "model_path": args.gguf, "prompts": prompts}, args.native_worker))
    tokens_json = json.dumps(tokens)
    runs = {p["name"]: [] for p in profiles}
    record: dict[str, Any] = {"status": "running", "purpose": "Interleaved candidate/working/native-C++ experiment",
        "config": {"started_at_utc": bench._utc_now(), "n_blocks": args.n, "n_gen": args.n_gen,
            "n_threads": args.n_threads, "n_threads_batch": args.n_threads, "n_ctx": args.n_ctx,
            "n_batch": args.n_batch, "prepopulate": args.prepopulate,
            "llama_flash_attn": cpp_options.get("flash_attn", args.llama_flash_attn),
            "llama_lookup": cpp_options.get("llama_lookup", {"type": "none"}),
            "selected_cpp_config": selected_cpp, "selected_cpp_config_sha256": bench._sha256_file(str(args.llama_config)),
            "cpp_control_configurations": config_records,
            "sampling": "greedy", "decode_steps_per_turn": args.n_gen,
            "generated_ids_per_turn": args.n_gen + 1, "runner": "native-cpp-both-engines",
            "hardware_passport": bench._collect_hardware_passport(args.n_threads),
            "parent_asi_environment": bench._collect_lila_asi_env(),
            "asi_path": args.asi, "asi_sha256": bench._sha256_file(args.asi),
            "gguf_path": args.gguf, "gguf_sha256": bench._sha256_file(args.gguf),
            "token_counts": {key: len(value) for key, value in tokens.items()},
            "tokens_sha256": hashlib.sha256(tokens_json.encode()).hexdigest(),
            "order_method": "Latin rotations; reverse each rotation cycle; sequential workers; no sample removal"},
        "profiles": profiles, "candidate_manifest": candidate_manifest, "prompts": prompts, "tokens": tokens,
        "quality_scope": "Candidate/working ASI must keep exact generated IDs. Upstream C++ output identity failures remain visible and do not remove faster controls. Timings alone do not establish matched quality.",
        "runner_sources": {str(Path(path).resolve()): bench._sha256_file(str(path)) for path in
            (__file__, bench.__file__, str(ROOT / "engine/experiments/research_checkpoint.py"))},
        "warmups": {}, "blocks": [], "runs": runs,
        "orders": balanced_orders(list(runs), args.n)}
    def journal(event: str, note: str) -> None:
        if args.record_research:
            folder = research_checkpoint(event, note, [path for path, _ in cpp_configs], comparison=args.json_out)
            record.setdefault("research_checkpoints", []).append(str(folder.relative_to(ROOT)))
            write_record(args.json_out, record)
    try:
        write_record(args.json_out, record)
        journal("final_comparison_started", "The strongest measured C++ settings are fixed. The final comparison is starting with working ASI, the separate experiment and the selected C++ controls. Warmups are recorded separately; slow measurements will be kept.")
        for profile in profiles:
            print("Warmup: " + profile["name"], flush=True)
            record["warmups"][profile["name"]] = run_profile(args, profile, tokens_json)
            write_record(args.json_out, record)
        profile_map = {p["name"]: p for p in profiles}
        for index, order in enumerate(record["orders"]):
            block: dict[str, Any] = {"block": index + 1, "order": order, "results": {}}
            record["blocks"].append(block)
            for name in order:
                print(f"Block {index + 1}/{args.n}: {name}", flush=True)
                result = run_profile(args, profile_map[name], tokens_json)
                runs[name].append(result); block["results"][name] = result
                print(f"  T1={result['t1_dec']:.3f} T2={result['t2_dec']:.3f} tok/s; prefill={result['long_prefill_tps']:.3f}; RSS={result['rss_mb']:.1f} MiB", flush=True)
                write_record(args.json_out, record)
            for turn in ("t1", "t2"):
                if block["results"]["working"][turn + "_generated_ids"] != block["results"]["candidate"][turn + "_generated_ids"]:
                    raise RuntimeError("Candidate changed generated token IDs in block " + str(index + 1))
            if (index + 1) % args.research_interval == 0:
                journal(f"comparison_round_{index + 1}", f"Completed {index + 1} of {args.n} full comparison rounds. The experiment and working ASI produced the same tokens in these rounds. All speed and memory measurements are preserved. A speed verdict waits for the full test.")
        for profile in profiles:
            if bench._sha256_file(profile["library"]) != profile["provenance"]["asi_runtime_sha256"]:
                raise RuntimeError("Runtime library changed during capture")
            current_args = argparse.Namespace(native_worker=profile.get("native_worker", default_worker), lib=profile["library"])
            with child_environment(profile["environment"]):
                current_provenance = bench._collect_run_provenance(current_args)
            if current_provenance["native_worker_sha256"] != profile["provenance"]["native_worker_sha256"]:
                raise RuntimeError("Native worker changed during capture")
            if current_provenance["native_libraries"] != profile["provenance"]["native_libraries"]:
                raise RuntimeError("Loaded native libraries changed during capture")
        for entry in config_records:
            if bench._sha256_file(entry["path"]) != entry["sha256"]:
                raise RuntimeError("Selected C++ configuration changed during capture")
        for path_key in ("asi", "gguf"):
            if bench._sha256_file(getattr(args, path_key)) != record["config"][path_key + "_sha256"]:
                raise RuntimeError("Model file changed during capture")
        comparisons = {"candidate_vs_" + name: compare(runs, "candidate", name)
                       for name in runs if name != "candidate"}
        for asi_name in ("working", "working_nospec"):
            if asi_name in runs:
                for cpp_name in runs:
                    if cpp_name.startswith("llama_cpp"):
                        comparisons[asi_name + "_vs_" + cpp_name] = compare(runs, asi_name, cpp_name)
        record["comparisons"] = comparisons
        record["claim_verdicts"] = {name: bench._evaluate_claim_verdict(values, args.n,
            cpu_label=str(record["config"]["hardware_passport"].get("cpu_model", "unknown CPU")))
            for name, values in comparisons.items() if "_vs_llama_cpp" in name}
        record["adoption_gate"] = conservative_adoption_gate(comparisons["candidate_vs_working"], args.n, True)
        record["generated_ids_exact"] = {"candidate_vs_working": True}
        record["cpp_output_identity_checks"] = {entry["data"].get("objective", str(index)):
            {"exact_reference_ids": entry["data"].get("exact_reference_ids"),
             "quality_status": entry["data"].get("quality_status", "NOT_RECORDED")}
            for index, entry in enumerate(config_records)}
        record["matched_quality_speed_claim_supported"] = False
        record["determinism_by_profile"] = {name: all(
            all(row[turn + "_generated_ids"] == rows[0][turn + "_generated_ids"] for turn in ("t1", "t2"))
            for row in rows) for name, rows in runs.items()}
        record["telemetry"] = {name: bench._summarize_telemetry(rows, [])["asi"] for name, rows in runs.items()}
        record["position_counts"] = {name: dict(Counter(order.index(name) for order in record["orders"])) for name in runs}
        record["status"] = "complete"; record["config"]["completed_at_utc"] = bench._utc_now()
        write_record(args.json_out, record)
        journal("final_comparison_complete", "The full comparison has finished. All measured rounds and the calculated results are saved. " +
            ("The evidence does not justify replacing working ASI, so it remains in place." if record["adoption_gate"]["decision"] == "RETAIN_WORKING"
             else "The candidate meets this comparison's checks for further validation; broader quality and novelty checks remain open."))
        for label, values in comparisons.items():
            print(label, flush=True)
            for key, value in values.items():
                gain = value["paired_gain"]
                print(f"  {key}: medians {value['candidate']['median']:.3f}/{value['control']['median']:.3f}; paired gain {gain['median_pct']:+.2f}% [{gain['ci95_lo_pct']:+.2f}..{gain['ci95_hi_pct']:+.2f}], MWU p={value['mwu_p']:.4g}", flush=True)
        print("Decision: " + record["adoption_gate"]["decision"], flush=True)
        print("Evidence: " + str(args.json_out), flush=True)
        return 0
    except BaseException as error:
        record["status"] = "failed"; record["error"] = repr(error)
        record["config"]["completed_at_utc"] = bench._utc_now(); write_record(args.json_out, record)
        try:
            journal("comparison_stopped", "The comparison stopped before all required work finished. The partial measurements and exact error are saved; this is not a completed result or a speed-win claim.")
        except Exception as journal_error:
            print("Could not write research checkpoint: " + str(journal_error), file=sys.stderr)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
