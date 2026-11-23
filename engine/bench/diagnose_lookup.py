#!/usr/bin/env python3
"""Compare full native logits on identical teacher-forced prefixes.

This diagnoses lookup state errors versus floating-point batching differences.
All native results are marked validation-only and barred from performance data.
The reference is the same quantized native target, not FP16 quality evidence.
"""
from __future__ import annotations

import argparse
from array import array
import json
import math
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from engine.tests import bench_strict_bar as bench
from engine.experiments.compare_native import write_record


def compare_traces(reference: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    a, b = reference["validation_trace"], candidate["validation_trace"]
    if a["vocab_size"] != b["vocab_size"] or len(a["rows"]) != len(b["rows"]):
        raise RuntimeError("Incompatible full-logit traces")
    size = a["vocab_size"]
    rows = []
    with Path(a["file"]).open("rb") as fa, Path(b["file"]).open("rb") as fb:
        for index, (ra, rb) in enumerate(zip(a["rows"], b["rows"])):
            if ra["input_position"] != rb["input_position"]:
                raise RuntimeError("Teacher-forced traces evaluated different prefix positions")
            ax, bx = array("f"), array("f")
            ax.frombytes(fa.read(size * 4)); bx.frombytes(fb.read(size * 4))
            if len(ax) != size or len(bx) != size:
                raise RuntimeError("Incomplete full-logit trace")
            max_diff = l2_diff = l2_ref = 0.0
            za = zb = expected_delta = 0.0
            ma, mb = max(ax), max(bx)
            for x, y in zip(ax, bx):
                if not math.isfinite(x) or not math.isfinite(y):
                    raise RuntimeError("Nonfinite native validation logits")
                delta = x - y
                max_diff = max(max_diff, abs(delta)); l2_diff += delta * delta; l2_ref += x * x
                pa = math.exp(x - ma)
                za += pa; zb += math.exp(y - mb); expected_delta += pa * delta
            kl = expected_delta / za + mb - ma + math.log(zb / za)
            rows.append({"sample_index": index, "input_position": ra["input_position"],
                "max_abs_diff": max_diff, "rel_l2": math.sqrt(l2_diff / max(l2_ref, 1e-300)),
                "kl_reference_to_candidate": max(0.0, kl), "reference_top1": ra["top1_id"],
                "candidate_top1": rb["top1_id"], "reference_margin": ra["margin"],
                "flip_within_numeric_error": ra["top1_id"] == rb["top1_id"] or ra["margin"] <= 2 * max_diff})
        if fa.read(1) or fb.read(1):
            raise RuntimeError("Unexpected trailing full-logit rows")
    return {"rows": rows, "max_abs_diff": max(row["max_abs_diff"] for row in rows),
        "max_rel_l2": max(row["rel_l2"] for row in rows),
        "max_kl": max(row["kl_reference_to_candidate"] for row in rows),
        "greedy_flips": [row for row in rows if row["reference_top1"] != row["candidate_top1"]],
        "all_flips_within_numeric_error": all(row["flip_within_numeric_error"] for row in rows)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-worker", default=bench.DEFAULT_NATIVE_WORKER)
    parser.add_argument("--gguf", default=bench.DEFAULT_GGUF_PATH)
    parser.add_argument("--n-gen", type=int, default=16)
    parser.add_argument("--n-max", type=int, default=3)
    parser.add_argument("--cpu-repack", choices=("on", "off"), default="on")
    parser.add_argument("--tensor-position", type=int, help="Dump layers 0..23 at this input position, for diagnosis only")
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    tokens = bench._native_request({"op": "tokenize", "model_path": args.gguf,
        "prompts": {"t1": bench.T1_PROMPT, "t2": bench.T2_DELTA, "long": bench.T1_PROMPT}}, args.native_worker)
    request = {"op": "diagnose", "engine": "llama", "gguf_path": args.gguf,
        "n_ctx": 2048, "n_threads": 2, "n_batch": 512, "n_gen": args.n_gen,
        "prepopulate": True, "flash_attn": "off", "backend_sampling": False,
        "cpu_repack": args.cpu_repack == "on", "tokens": tokens}
    record = {"purpose": "Full-logit teacher-forced lookup diagnosis; no performance or FP16 quality claim",
        "native_build": bench._native_request({"op": "info"}, args.native_worker),
        "native_worker_sha256": bench._sha256_file(args.native_worker), "gguf_sha256": bench._sha256_file(args.gguf),
        "started_at_utc": bench._utc_now(), "request": request, "candidates": [],
        "predeclared_diagnostic_limits": {"max_abs_diff": .005, "max_rel_l2": .0001,
            "reason": "Conservative numerical-debug thresholds against the same FP32-accumulating quantized target; not a dataset quality gate"}}
    ref_path = args.json_out.with_name(args.json_out.stem + "_reference.f32").resolve()
    def validation(path: Path, forced: list[int] | None = None) -> dict[str, Any]:
        value: dict[str, Any] = {"trace_file": str(path)}
        if forced is not None:
            value["forced_ids"] = forced
        if args.tensor_position is not None:
            value.update({"tensor_file": str(path.with_suffix(".tensors")), "tensor_position": args.tensor_position})
        return value
    print("Capture native sequential full-logit reference", flush=True)
    reference = bench._native_request({**request, "llama_lookup": {"type": "none"},
        "validation": validation(ref_path)}, args.native_worker)
    record["reference"] = reference
    write_record(args.json_out, record)
    forced = reference["t1_generated_ids"] + reference["t2_generated_ids"]
    for policy in ("snapshots", "checkpoint"):
        print("Capture teacher-forced upstream lookup: " + policy, flush=True)
        path = args.json_out.with_name(args.json_out.stem + "_" + policy + ".f32").resolve()
        candidate = bench._native_request({**request,
            "llama_lookup": {"type": "ngram-simple", "ngram_n": 2, "n_max": args.n_max, "rollback": policy},
            "validation": validation(path, forced)}, args.native_worker)
        comparison = compare_traces(reference, candidate)
        limits = record["predeclared_diagnostic_limits"]
        comparison["within_debug_limits"] = comparison["max_abs_diff"] <= limits["max_abs_diff"] and comparison["max_rel_l2"] <= limits["max_rel_l2"]
        record["candidates"].append({"policy": policy, "result": candidate, "comparison": comparison})
        write_record(args.json_out, record)
        print(json.dumps({key: value for key, value in comparison.items() if key != "rows"}), flush=True)
    record["completed_at_utc"] = bench._utc_now()
    write_record(args.json_out, record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
