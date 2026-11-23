#!/usr/bin/env python3
"""Wait for recorded C++ tuning, then validate and compare the isolated candidate.

The existing search must already be running. This script never tunes or rebuilds
either engine and never installs an experiment. Measurements use the existing
native strict benchmark and its unchanged statistical routines.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from engine.experiments.research_checkpoint import checkpoint
from engine.experiments.check_evidence import candidate_evidence, cpp_selections
from engine.tests import bench_strict_bar as bench


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tuning", type=Path, required=True)
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=15)
    parser.add_argument("--n-gen", type=int, default=32)
    args = parser.parse_args()
    if args.n < 15 or args.n_gen < 1:
        parser.error("The final comparison requires at least 15 rounds and positive generation length")
    if args.json_out.exists():
        parser.error("Use a new evidence filename; existing captures are retained")
    print("Waiting for the existing C++ setting search; no second tuning job is started.", flush=True)
    while True:
        search = json.loads(args.tuning.read_text())
        if search["status"] == "complete":
            break
        if search["status"] != "running":
            raise RuntimeError("C++ search did not finish successfully: " + search["status"])
        time.sleep(30)
    choices = [args.selection_dir / ("best_" + name + ".json")
               for name in ("decode", "lookup", "prefill", "total", "exact_decode")]
    if any(not path.is_file() for path in choices[:4]):
        raise RuntimeError("The C++ search must save generation, lookup, prefill and total-time controls")
    choices = [path for path in choices if path.is_file()]
    # The setting search and performance workers must not overlap with tests.
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests",
                    "-p", "test_research_evidence.py"],
                   cwd=ROOT, check=True)
    build = ROOT / "engine/experiments/spec_verify/build"
    manifest_path = build / "candidate_manifest.json"
    preflight = {"candidate": candidate_evidence(build, ROOT, Path(bench.DEFAULT_ASI_PATH),
                                                Path(bench.DEFAULT_GGUF_PATH)),
                 "cpp_controls": cpp_selections(args.tuning, choices)}
    proof = args.json_out.with_name(args.json_out.stem + "_preflight.json")
    if proof.exists():
        raise RuntimeError("Preflight evidence already exists; choose a new final capture filename")
    proof.parent.mkdir(parents=True, exist_ok=True)
    proof.write_text(json.dumps(preflight, indent=2) + "\n")
    log = args.json_out.with_name(args.json_out.stem + "_sanitizers.log")
    if log.exists():
        raise RuntimeError("Sanitizer evidence already exists; choose a new final capture filename")
    print("C++ controls are fixed. Running the saved memory-check test before performance workers.", flush=True)
    result = subprocess.run([str(build / "test_spec_verify")], cwd=ROOT,
                            capture_output=True, text=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("exit_code=" + str(result.returncode) + "\n" + result.stdout + result.stderr)
    if result.returncode:
        checkpoint("candidate_memory_check_failed", "The fresh memory-check execution failed. Its full log is saved. The final performance comparison has not started, and working ASI remains in place.", [log, manifest_path], tuning=args.tuning)
        raise RuntimeError("Candidate memory-check test failed; inspect " + str(log))
    checkpoint("candidate_memory_check_recorded", "The saved candidate test completed its fresh memory-check run successfully. We also checked that the saved answer tests and selected C++ settings belong to the exact libraries and model files being timed. The full logs and file fingerprints are saved; the next step is the full speed comparison.", [log, proof, manifest_path, *choices], tuning=args.tuning)
    command = [sys.executable, "-u", str(ROOT / "engine/experiments/compare_native.py"),
               "--working-lib", str(build / "liblila_asi_working.so"),
               "--candidate-lib", str(build / "liblila_asi_candidate.so"),
               "--candidate-manifest", str(manifest_path), "--include-nospec",
               "--llama-config", str(choices[0]), "--n", str(args.n),
               "--n-gen", str(args.n_gen), "--n-threads", "2",
               "--record-research", "--research-interval", "3",
               "--json-out", str(args.json_out)]
    for path in choices[1:]:
        command.extend(["--extra-llama-config", str(path)])
    print("Starting the recorded native comparison. No candidate is installed by this script.", flush=True)
    return subprocess.run(command, cwd=ROOT).returncode


if __name__ == "__main__":
    raise SystemExit(main())
