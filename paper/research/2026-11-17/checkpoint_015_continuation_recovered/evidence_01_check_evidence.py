"""Tie saved correctness checks and fixed C++ controls to the files being timed.

These checks do not run inference or change a selection. A faster upstream
control remains a speed control even when its recorded output-identity check
failed; that failure is carried into the evidence instead of being filtered out.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from engine.tests import bench_strict_bar as bench


def fingerprint(path: Path, expected: str, description: str) -> str:
    actual = bench._sha256_file(str(path))
    if actual != expected:
        raise RuntimeError(description + " changed: " + str(path))
    return actual


def candidate_evidence(build: Path, root: Path, asi: Path, gguf: Path,
                       minimum_steps: int = 64) -> dict[str, Any]:
    build = build.resolve()
    manifest_path = build / "candidate_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("sanitizer_tests") is not True:
        raise RuntimeError("The recorded memory-check executable must use sanitizers")
    for name in ("liblila_asi_candidate.so", "liblila_asi_working.so", "test_spec_verify"):
        artifact = manifest["artifacts"][name]
        if Path(artifact["path"]).resolve() != build / name:
            raise RuntimeError("Candidate artifact points outside its recorded build: " + name)
        fingerprint(build / name, artifact["sha256"], "Candidate validation artifact")
    for relative, expected in manifest["working_fingerprints"].items():
        fingerprint(root / relative, expected, "Working baseline")

    parity_path = build / "model_parity.json"
    parity = json.loads(parity_path.read_text())
    if parity.get("all_passed") is not True:
        raise RuntimeError("Saved candidate/working model checks did not pass")
    fingerprint(manifest_path, parity["candidate_manifest_sha256"], "Validated candidate manifest")
    if parity.get("candidate_manifest") != manifest:
        raise RuntimeError("Saved model checks belong to another candidate manifest")
    fingerprint(build / "model_parity", parity["parity_binary_sha256"], "Model-check executable")
    fingerprint(root / "engine/experiments/spec_verify/tests/model_parity.cpp",
                parity["parity_source_sha256"], "Model-check source")
    fingerprint(asi, parity["asi_sha256"], "Validated ASI model")
    fingerprint(gguf, parity["gguf_sha256"], "Validated GGUF model")

    required = {"english_general", "french", "spanish", "yoruba", "arabic", "chinese",
                "code", "strict_t1", "strict_t2", "sampled_english", "forced_cache_divergence"}
    threads = set()
    total_logits = 0
    for run in parity.get("runs", []):
        if run.get("passed") is not True or run.get("total_logits_compared", 0) <= 0:
            raise RuntimeError("A saved model-check run is incomplete or failed")
        cases = {case["name"]: case for case in run["cases"]}
        if not required.issubset(cases):
            raise RuntimeError("Saved model checks omit required language/cache/sampling cases")
        for name in required:
            case = cases[name]
            if (case.get("bit_exact") is not True or case.get("prefix_restore_parity") is not True
                    or len(case.get("generated_ids", [])) < minimum_steps):
                raise RuntimeError("Saved model check is insufficient: " + name)
        if cases["sampled_english"].get("temperature", 0) <= 0:
            raise RuntimeError("Saved random-sampling case did not use random sampling")
        if cases["forced_cache_divergence"].get("diverge_step", -1) < 0:
            raise RuntimeError("Saved rejection case did not force a wrong cached token")
        threads.add(run["n_threads"])
        total_logits += run["total_logits_compared"]
    if not {1, 2}.issubset(threads):
        raise RuntimeError("Saved model checks must cover one and two CPU workers")
    return {"passed": True, "candidate_manifest": str(manifest_path),
            "candidate_manifest_sha256": bench._sha256_file(str(manifest_path)),
            "model_parity": str(parity_path), "model_parity_sha256": bench._sha256_file(str(parity_path)),
            "threads": sorted(threads), "minimum_generation_steps": minimum_steps,
            "total_logits_compared": total_logits,
            "scope": "Exact parity against working ASI on recorded cases; not FP16 dataset/task quality"}


def cpp_selections(search_path: Path, choices: list[Path]) -> dict[str, Any]:
    search = json.loads(search_path.read_text())
    if search.get("status") != "complete":
        raise RuntimeError("C++ control selection must finish before the final comparison")
    builds = {str(Path(build["native_worker"]).resolve()): build for build in search["builds"]}
    verified_builds = set()
    selections = []
    objectives = set()
    for path in choices:
        selected = json.loads(path.read_text())
        objective = selected["objective"]
        recorded = search["selections"][objective]
        if selected != recorded["selection"]:
            raise RuntimeError("Selected C++ settings differ from their search record: " + objective)
        row = search["configurations"][selected["configuration_id"]]
        for key in ("native_worker", "options", "environment"):
            if selected[key] != row["profile"][key]:
                raise RuntimeError("Selected C++ profile differs from the measured profile: " + key)
        if (len(row.get("confirmation", [])) < 3
                or selected.get("confirmation_n") != len(row["confirmation"])
                or selected.get("exact_reference_ids") is not row.get("exact_reference_ids")
                or selected.get("quality_status") != row.get("quality_status")):
            raise RuntimeError("Selected C++ control lacks consistent repeat/output checks")
        if selected.get("exact_reference_ids") not in (True, False):
            raise RuntimeError("C++ output identity was not checked")
        worker = str(Path(selected["native_worker"]).resolve())
        build = builds[worker]
        if (build.get("upstream_manifest_verified") is not True
                or selected["native_worker_sha256"] != build["native_worker_sha256"]
                or selected["native_build_manifest_sha256"] != build["native_build_manifest"]["sha256"]
                or selected["gguf_sha256"] != search["inputs"]["gguf_sha256"]):
            raise RuntimeError("Selected C++ control belongs to another build or model")
        if worker not in verified_builds:
            fingerprint(Path(worker), build["native_worker_sha256"], "Tuned C++ worker")
            fingerprint(Path(build["native_build_manifest"]["path"]),
                        build["native_build_manifest"]["sha256"], "Tuned C++ build manifest")
            for library in build["native_libraries"]:
                fingerprint(Path(library["path"]), library["sha256"], "Tuned C++ library")
            verified_builds.add(worker)
        if objective == "lookup" and selected["options"].get("llama_lookup", {}).get("type", "none") == "none":
            raise RuntimeError("The best speculative C++ control has guessing disabled")
        objectives.add(objective)
        selections.append({"path": str(path.resolve()), "sha256": bench._sha256_file(str(path)),
                           "objective": objective, "configuration_id": selected["configuration_id"],
                           "exact_reference_ids": selected["exact_reference_ids"],
                           "quality_status": selected["quality_status"]})
    if not {"decode", "lookup", "prefill", "total"}.issubset(objectives):
        raise RuntimeError("Keep generation, speculative, prompt-reading and total-time C++ controls")
    return {"passed": True, "search": str(search_path.resolve()),
            "search_sha256": bench._sha256_file(str(search_path)), "controls": selections,
            "scope": "Strongest confirmed settings in the recorded finite search; output failures retained"}
