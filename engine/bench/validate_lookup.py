#!/usr/bin/env python3
"""Validate upstream lookup/rollback paths against native C++ greedy output."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from engine.tests import bench_strict_bar as bench


def chat(text: str, prefix: str = "") -> str:
    return "<|im_start|>system\nFollow the user's instructions.<|im_end|>\n<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n" + prefix


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-worker", default=bench.DEFAULT_NATIVE_WORKER)
    parser.add_argument("--gguf", default=bench.DEFAULT_GGUF_PATH)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--n-gen", type=int, default=32)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    prompts = {
        "ordinary": bench.T1_PROMPT,
        "repetition": chat("Continue the sequence red green blue, repeating those three words and nothing else.",
                           "<think>\n\n</think>\n\nred green blue red green blue red green blue red green blue "),
        "french": chat("Explique en français pourquoi la glace flotte sur l'eau."),
        "t2": bench.T2_DELTA,
    }
    ids = bench._native_request({"op": "tokenize", "model_path": args.gguf, "prompts": prompts}, args.native_worker)
    modes = [
        {"type": "none"},
        {"type": "ngram-simple", "n_max": 3, "ngram_n": 2, "rollback": "snapshots"},
        {"type": "ngram-simple", "n_max": 3, "ngram_n": 2, "rollback": "checkpoint"},
        {"type": "ngram-map-k", "n_max": 4, "ngram_n": 3, "rollback": "snapshots"},
        {"type": "ngram-map-k4v", "n_max": 4, "ngram_n": 3, "rollback": "snapshots"},
        {"type": "ngram-mod", "n_max": 8, "ngram_n": 16, "n_min": 1, "rollback": "snapshots"},
        {"type": "ngram-cache", "n_max": 4, "rollback": "snapshots"},
        {"type": "ngram-mod,ngram-map-k4v", "n_max": 4, "ngram_n": 3, "ngram_mod_n": 16, "rollback": "snapshots"},
    ]
    if args.quick:
        modes = modes[:3]
    runs = []
    record = {"purpose": "Native lookup implementation/output validation; N=1 per configuration, no speed claim",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "native_build": bench._native_request({"op": "info"}, args.native_worker),
        "worker_sha256": bench._sha256_file(args.native_worker), "gguf_sha256": bench._sha256_file(args.gguf),
        "source_git": bench._source_provenance(), "prompts": prompts, "tokens": ids, "runs": runs}
    for workload in ("ordinary", "repetition", "french"):
        reference = None
        configs = [(mode, False) for mode in modes]
        configs += [({"type": "none"}, True), (modes[1], True)]
        for mode, backend_sampling in configs:
            print(f"Validate {workload}: {mode['type']} {mode.get('rollback', '')} backend_sampling={backend_sampling}", flush=True)
            options = {"llama_lookup": mode, "backend_sampling": backend_sampling}
            result = bench._run_worker_subprocess("llama", bench.DEFAULT_ASI_PATH, args.gguf, bench.DEFAULT_LIB_PATH,
                json.dumps({"t1": ids[workload], "t2": ids["t2"], "long": ids[workload]}),
                2048, 2, 512, args.n_gen, native_worker=args.native_worker, llama_options=options)
            if reference is None:
                reference = result
            exact = all(result[turn + "_generated_ids"] == reference[turn + "_generated_ids"] for turn in ("t1", "t2"))
            row = {"workload": workload, "options": options, "exact_reference_ids": exact, "result": result}
            runs.append(row)
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
            if not exact:
                raise RuntimeError("Native lookup changed greedy output in " + workload + "; see " + str(args.json_out))
            print("PASS " + json.dumps(result["native_options"]), flush=True)
    record["all_passed"] = True
    record["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    record["coverage"] = {
        "draft_batches": sum(row["result"]["native_options"]["lookup"]["draft_batches"] for row in runs),
        "accepted_tokens": sum(row["result"]["native_options"]["lookup"]["accepted_tokens"] for row in runs),
        "snapshot_rollbacks": sum(row["result"]["native_options"]["lookup"]["snapshot_rollbacks"] for row in runs),
        "checkpoint_replays": sum(row["result"]["native_options"]["lookup"]["checkpoint_replays"] for row in runs),
    }
    if record["coverage"]["draft_batches"] == 0 or record["coverage"]["accepted_tokens"] == 0:
        raise RuntimeError("Lookup validation did not exercise a speculative hit")
    args.json_out.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    print("Native lookup parity passed: " + str(args.json_out), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
