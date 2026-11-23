#!/usr/bin/env python3
"""Measure native llama.cpp CPU/lookup settings before fixing the final control.

Screening and confirmation are exploratory. Performance claims require a fresh
N>=15 interleaved ASI/C++ capture after the settings are fixed. Upstream source,
target weights, F16 cache types, context and token workloads stay unchanged.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from engine.tests import bench_strict_bar as bench
from engine.experiments.compare_native import child_environment, write_record

METRIC_KEYS = ("t1_ttft", "t2_ttft", "t1_dec", "t2_dec", "long_prefill_tps", "rss_mb", "load_s")


def identity(profile: dict[str, Any]) -> str:
    data = {key: profile[key] for key in ("native_worker", "options", "environment")}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:20]


def durations(result: dict[str, Any]) -> dict[str, float]:
    return {"decode": result["t1_dec_s"] + result["t2_dec_s"],
            "prefill": result["long_prefill_s"],
            "total": sum(result[key] for key in ("t1_ttft", "t2_ttft", "t1_dec_s", "t2_dec_s", "long_prefill_s"))}


def ranked(rows: list[dict[str, Any]], objective: str, confirmed: bool = False) -> list[dict[str, Any]]:
    def score(row: dict[str, Any]) -> float:
        samples = row.get("confirmation", []) if confirmed else row.get("screening", [])
        return statistics.median(durations(sample)[objective] for sample in samples)
    return sorted((row for row in rows if row.get("eligible", False)
                   and row.get("confirmation" if confirmed else "screening")), key=score)


def unique(profiles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return list({identity(profile): profile for profile in profiles}.values())


def changed(base: dict[str, Any], label: str, **options: Any) -> dict[str, Any]:
    result = deepcopy(base)
    result["label"] = label
    result["options"].update(options)
    return result


class Search:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        prompts = {"t1": bench.T1_PROMPT, "t2": bench.T2_DELTA, "long": bench.LONG_PROMPT}
        tokens = bench._validate_tokens(bench._native_request({"op": "tokenize", "model_path": args.gguf,
            "prompts": prompts}, args.native_worker[0]))
        self.tokens_json = json.dumps(tokens)
        builds = []
        for worker in args.native_worker:
            provenance_args = SimpleNamespace(native_worker=worker, lib=bench.DEFAULT_LIB_PATH)
            provenance = bench._collect_run_provenance(provenance_args)
            if not provenance["upstream_manifest_verified"]:
                raise RuntimeError("Tuning requires a verified unmodified upstream build")
            builds.append(provenance)
        inputs = {"gguf": str(Path(args.gguf).resolve()), "gguf_sha256": bench._sha256_file(args.gguf),
                  "n_ctx": args.n_ctx, "screen_gen": args.screen_gen, "confirm_gen": args.confirm_gen,
                  "tokens_sha256": hashlib.sha256(self.tokens_json.encode()).hexdigest(),
                  "workers": [{"worker": item["native_worker"], "sha256": item["native_worker_sha256"],
                               "manifest_sha256": item["native_build_manifest"]["sha256"]} for item in builds]}
        if args.json_out.exists():
            if not args.resume:
                raise RuntimeError("Evidence exists; use --resume or a new output path")
            self.record = json.loads(args.json_out.read_text())
            if self.record["inputs"] != inputs:
                raise RuntimeError("Cannot resume tuning after changing builds, weights or workload")
        else:
            self.record = {"status": "running", "started_at_utc": bench._utc_now(), "inputs": inputs,
                "purpose": "Exploratory native C++ configuration search; no ASI win/significance claim",
                "hardware_passport": bench._collect_hardware_passport(2), "builds": builds,
                "source_git": bench._source_provenance(), "prompts": prompts, "tokens": tokens,
                "tuner_sha256": bench._sha256_file(__file__), "configurations": {}, "completed_stages": [],
                "selection_rule": "Lowest confirmed combined T1/T2 decode duration; preserve fastest lookup and prefill controls. Report output identity separately; do not handicap upstream by filtering batch numerical differences.",
                "limits": "Finite staged search, not proof of a global optimum. Same target GGUF, CPU-only, F16 KV, greedy. No external trained draft model. No samples discarded. Different greedy outputs are not a quality pass; no matched-quality win can be claimed from these timings."}
        self.save()

    def save(self) -> None:
        write_record(self.args.json_out, self.record)

    def run(self, profile: dict[str, Any], n_gen: int) -> dict[str, Any]:
        wall, mono = time.time(), time.monotonic()
        with child_environment(profile["environment"]):
            result = bench._run_worker_subprocess("llama", bench.DEFAULT_ASI_PATH, self.args.gguf,
                bench.DEFAULT_LIB_PATH, self.tokens_json, self.args.n_ctx, 2, 512, n_gen,
                native_worker=profile["native_worker"], llama_options=profile["options"])
        result.update({"worker_wall_s": time.time() - wall, "worker_monotonic_s": time.monotonic() - mono,
                       "completed_at_utc": bench._utc_now()})
        result["wall_minus_monotonic_s"] = result["worker_wall_s"] - result["worker_monotonic_s"]
        return result

    def screen(self, profiles: list[dict[str, Any]], stage: str) -> None:
        if stage in self.record["completed_stages"]:
            return
        profiles = unique(profiles)
        random.Random(20261117 + len(stage)).shuffle(profiles)
        for index, profile in enumerate(profiles):
            key = identity(profile)
            existing = self.record["configurations"].get(key)
            if existing and (existing["screening"] or "error" in existing):
                continue
            row = {"profile": profile, "stage": stage, "screening": [], "eligible": False}
            self.record["configurations"][key] = row
            self.save()
            print(f"{stage} {index + 1}/{len(profiles)}: {profile['label']}", flush=True)
            try:
                result = self.run(profile, self.args.screen_gen)
                row["screening"].append(result)
                row["eligible"] = True
                print(f"  T1={result['t1_dec']:.3f}, T2={result['t2_dec']:.3f}, prefill={result['long_prefill_tps']:.3f}; "
                      f"accepted={result['native_options']['lookup']['accepted_tokens']}", flush=True)
            except Exception as error:
                row["error"] = repr(error)
                print("  FAILED: " + str(error)[-1500:], flush=True)
            self.save()
        if stage not in self.record["completed_stages"]:
            self.record["completed_stages"].append(stage)
        self.save()

    def rows(self, worker: str | None = None, lookup: bool | None = None) -> list[dict[str, Any]]:
        return [row for row in self.record["configurations"].values()
                if (worker is None or row["profile"]["native_worker"] == worker)
                and (lookup is None or (row["profile"]["options"].get("llama_lookup", {}).get("type", "none") != "none") == lookup)]

    def best(self, worker: str, objective: str, lookup: bool | None = None) -> dict[str, Any]:
        rows = ranked(self.rows(worker, lookup), objective)
        if not rows:
            raise RuntimeError("No eligible native control for " + worker)
        return rows[0]["profile"]

    def confirm(self) -> None:
        if "confirmation" in self.record["completed_stages"]:
            return
        profiles = []
        for worker in self.args.native_worker:
            for objective in ("decode", "prefill", "total"):
                profiles.append(self.best(worker, objective))
            for row in ranked(self.rows(worker, True), "decode")[:2]:
                profiles.append(row["profile"])
            profiles.extend(row["profile"] for row in ranked(self.rows(worker, False), "decode")[:2])
        profiles = self.record.get("confirmation_profiles", unique(profiles))
        self.record["confirmation_profiles"] = profiles
        self.save()
        # One separate warmup per finalist, then balanced circular orders.
        for profile in profiles:
            row = self.record["configurations"][identity(profile)]
            if "confirmation_warmup" not in row:
                print("Confirmation warmup: " + profile["label"], flush=True)
                row["confirmation_warmup"] = self.run(profile, self.args.confirm_gen)
                self.save()
        for block in range(self.args.confirm_n):
            base = profiles if block % 2 == 0 else list(reversed(profiles))
            offset = block % len(base)
            for profile in base[offset:] + base[:offset]:
                row = self.record["configurations"][identity(profile)]
                samples = row.setdefault("confirmation", [])
                if len(samples) > block:
                    continue
                print(f"Confirmation {block + 1}/{self.args.confirm_n}: {profile['label']}", flush=True)
                result = self.run(profile, self.args.confirm_gen)
                samples.append(result)
                self.save()
        # Measure identity against each finalist's own sequential target.
        # Preserve failed identity evidence without excluding a faster upstream
        # configuration from the requested strongest-control speed comparison.
        for profile in profiles:
            row = self.record["configurations"][identity(profile)]
            reference_profile = changed(profile, "quality-reference", llama_lookup={"type": "none"})
            if profile["options"].get("llama_lookup", {}).get("type", "none") == "none":
                reference = row["confirmation"][0]
            else:
                print("Output check: " + profile["label"], flush=True)
                reference = self.run(reference_profile, self.args.confirm_gen)
            row["lookup_reference"] = reference
            row["exact_reference_ids"] = all(
                sample[turn + "_generated_ids"] == reference[turn + "_generated_ids"]
                for sample in row["confirmation"] for turn in ("t1", "t2"))
            row["quality_status"] = "EXACT_GENERATED_IDS" if row["exact_reference_ids"] else "OUTPUT_IDENTITY_FAILED"
            if not row["exact_reference_ids"]:
                print("  Output identity FAILED; retain as upstream speed control, no matched-quality claim", flush=True)
            self.save()
        if "confirmation" not in self.record["completed_stages"]:
            self.record["completed_stages"].append("confirmation")
        self.save()

    def select(self) -> None:
        all_rows = self.rows()
        confirmed = ranked(all_rows, "decode", True)
        if not confirmed:
            raise RuntimeError("No successful confirmed native control")
        choices = {"decode": confirmed[0], "prefill": ranked(all_rows, "prefill", True)[0],
                   "total": ranked(all_rows, "total", True)[0]}
        lookup_rows = ranked(self.rows(lookup=True), "decode", True)
        if not lookup_rows:
            raise RuntimeError("No verified lookup-enabled finalist; do not publish a best-speculative comparison")
        choices["lookup"] = lookup_rows[0]
        exact_rows = [row for row in confirmed if row.get("exact_reference_ids")]
        if exact_rows:
            choices["exact_decode"] = exact_rows[0]
        self.record["selections"] = {}
        self.args.selection_dir.mkdir(parents=True, exist_ok=True)
        for name, row in choices.items():
            profile = row["profile"]
            selection = {**profile, "purpose": "Fixed upstream speed control selected before final N>=15 comparison; output identity reported separately",
                "objective": name, "configuration_id": identity(profile), "selected_at_utc": bench._utc_now(),
                "confirmation_n": len(row["confirmation"]), "confirmed_durations_s": {
                    key: statistics.median(durations(result)[key] for result in row["confirmation"])
                    for key in ("decode", "prefill", "total")},
                "exact_reference_ids": row["exact_reference_ids"], "quality_status": row["quality_status"],
                "matched_quality_claim_supported": False, "search_evidence": str(self.args.json_out.resolve()),
                "native_worker_sha256": bench._sha256_file(profile["native_worker"]),
                "native_build_manifest_sha256": next(item["native_build_manifest"]["sha256"]
                    for item in self.record["builds"] if item["native_worker"] == profile["native_worker"]),
                "gguf_sha256": self.record["inputs"]["gguf_sha256"], "finite_search_limits": self.record["limits"]}
            path = self.args.selection_dir / ("best_" + name + ".json")
            write_record(path, selection)
            self.record["selections"][name] = {"path": str(path), "configuration_id": identity(profile), "selection": selection}
            print("Selected " + name + ": " + profile["label"], flush=True)
        self.record["status"] = "complete"
        self.record["completed_at_utc"] = bench._utc_now()
        self.save()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-worker", action="append", help="Repeat to compare native and BLAS builds")
    parser.add_argument("--gguf", default=bench.DEFAULT_GGUF_PATH)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument("--screen-gen", type=int, default=16)
    parser.add_argument("--confirm-gen", type=int, default=32)
    parser.add_argument("--confirm-n", type=int, default=3)
    parser.add_argument("--n-ctx", type=int, default=2048)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.native_worker = [str(Path(worker).resolve()) for worker in (args.native_worker or [bench.DEFAULT_NATIVE_WORKER])]
    if min(args.screen_gen, args.confirm_gen, args.confirm_n) < 1:
        parser.error("Counts must be positive")
    search = Search(args)
    env = {"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"}
    core_profiles = []
    for index, worker in enumerate(args.native_worker):
        for threads in (1, 2, 4):
            for batch_threads in (1, 2, 4):
                core_profiles.append({"label": f"build{index}/threads{threads}/batch_threads{batch_threads}",
                    "native_worker": worker, "environment": env,
                    "options": {"n_threads": threads, "n_threads_batch": batch_threads, "n_batch": 512,
                        "n_ubatch": 512, "flash_attn": "on", "backend_sampling": True, "cpu_repack": True,
                        "llama_lookup": {"type": "none"}}})
    search.screen(core_profiles, "cores")
    features = []
    for worker in args.native_worker:
        base = search.best(worker, "decode", False)
        features += [changed(base, base["label"] + "/fa-" + mode, flash_attn=mode) for mode in ("off", "auto")]
        features += [changed(base, base["label"] + "/host-sampling", backend_sampling=False)]
        features += [changed(base, base["label"] + "/no-repack", cpu_repack=False)]
        features += [changed(base, base["label"] + "/poll-" + str(poll), cpu_poll=poll) for poll in (0, 100)]
        allowed = sorted(os.sched_getaffinity(0))
        features += [changed(base, base["label"] + "/pinned", cpu_ids=allowed, cpu_poll=50)]
        # A mask containing 0,1 can place two threads on the same Broadwell
        # core. Also measure one allowed sibling per physical core.
        physical = []
        groups = set()
        for cpu in allowed:
            topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
            if topology.is_file():
                group = topology.read_text().strip()
                if group not in groups:
                    groups.add(group); physical.append(cpu)
        if physical and len(physical) >= base["options"]["n_threads"] and physical != allowed:
            features += [changed(base, base["label"] + "/physical-cores", cpu_ids=physical, cpu_poll=50)]
        for blas_threads in (1, 2):
            variant = changed(base, base["label"] + f"/blas-threads{blas_threads}")
            variant["environment"] = {**env, "OPENBLAS_NUM_THREADS": str(blas_threads)}
            features.append(variant)
    search.screen(features, "features")
    batches = []
    for worker in args.native_worker:
        for objective in ("decode", "prefill"):
            base = search.best(worker, objective, False)
            batches += [changed(base, base["label"] + "/ubatch-" + str(batch), n_ubatch=batch) for batch in (64, 128, 256)]
            batches += [changed(base, base["label"] + "/batch-1024", n_batch=1024, n_ubatch=1024)]
    search.screen(batches, "batches")
    lookup_bases = [search.best(worker, "decode", False) for worker in args.native_worker]
    lookups = []
    for base in lookup_bases:
        for mode in ("ngram-simple", "ngram-map-k", "ngram-map-k4v", "ngram-cache", "ngram-mod"):
            for maximum in (2, 4):
                for rollback in ("snapshots", "checkpoint"):
                    lookup = {"type": mode, "n_max": maximum, "ngram_n": 16 if mode == "ngram-mod" else 4,
                              "n_min": 1, "min_hits": 1, "rollback": rollback}
                    lookups.append(changed(base, base["label"] + f"/{mode}/max{maximum}/{rollback}", llama_lookup=lookup))
    search.screen(lookups, "lookup-modes")
    combinations = []
    for base in lookup_bases:
        for mode in ("ngram-mod,ngram-map-k4v", "ngram-simple,ngram-cache", "ngram-map-k4v,ngram-mod"):
            for maximum in (2, 4, 8):
                lookup = {"type": mode, "n_max": maximum, "ngram_n": 4, "ngram_mod_n": 24,
                          "n_min": 1, "min_hits": 1, "rollback": "snapshots"}
                combinations.append(changed(base, base["label"] + f"/{mode}/max{maximum}", llama_lookup=lookup))
    search.screen(combinations, "lookup-combinations")
    refinements = []
    for worker in args.native_worker:
        best_kinds = []
        for row in ranked(search.rows(worker, True), "decode"):
            if row["profile"]["options"]["llama_lookup"]["type"] not in best_kinds:
                best_kinds.append(row["profile"]["options"]["llama_lookup"]["type"])
            if len(best_kinds) == 2:
                break
        for mode in best_kinds:
            base = next(row["profile"] for row in ranked(search.rows(worker, True), "decode")
                        if row["profile"]["options"]["llama_lookup"]["type"] == mode)
            lookup = base["options"]["llama_lookup"]
            for maximum in (1, 8, 16, 32):
                value = {**lookup, "n_max": maximum}
                refinements.append(changed(base, base["label"] + f"/max{maximum}", llama_lookup=value))
            if mode != "ngram-cache":
                for ngram in ((16, 24) if mode == "ngram-mod" else (2, 8)):
                    value = {**lookup, "ngram_n": ngram}
                    refinements.append(changed(base, base["label"] + f"/ngram{ngram}", llama_lookup=value))
            value = {**lookup, "rollback": "checkpoint"}
            refinements.append(changed(base, base["label"] + "/checkpoint", llama_lookup=value))
    search.screen(refinements, "lookup-refinement")
    # Verification batches can favor a different thread layout from ordinary
    # one-token decode. Refine the strongest lookup mode before confirmation.
    lookup_execution = []
    for worker in args.native_worker:
        base = search.best(worker, "decode", True)
        for threads in (1, 2, 4):
            for batch_threads in (1, 2, 4):
                lookup_execution.append(changed(base, base["label"] + f"/threads{threads}/batch_threads{batch_threads}",
                    n_threads=threads, n_threads_batch=batch_threads))
        lookup_execution += [changed(base, base["label"] + "/host-sampling", backend_sampling=False),
                             changed(base, base["label"] + "/repack", cpu_repack=True),
                             changed(base, base["label"] + "/no-repack", cpu_repack=False)]
    search.screen(lookup_execution, "lookup-execution")
    search.confirm()
    search.select()
    print("Search evidence: " + str(args.json_out), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
