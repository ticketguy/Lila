#!/usr/bin/env python3
"""Diagnostic only: time current speculative calls and retain their native logs."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from engine.tests import bench_strict_bar as bench

BUILD = Path(__file__).resolve().parent / "build"
WORKING_SHA256 = "c3a468f080cbf6c594e46fa46edef09dc6578f900753ed70b2a627eb4e7e0c3d"


def freeze_working_library() -> Path:
    source = Path(bench.DEFAULT_LIB_PATH)
    if bench._sha256_file(str(source)) != WORKING_SHA256:
        raise RuntimeError("Working ASI differs from the captured starting baseline")
    BUILD.mkdir(parents=True, exist_ok=True)
    frozen = BUILD / "liblila_asi_working.so"
    if not frozen.exists():
        shutil.copy2(source, frozen)
    if bench._sha256_file(str(frozen)) != WORKING_SHA256:
        raise RuntimeError("Frozen working library has changed")
    return frozen


def main() -> int:
    library = freeze_working_library()
    worker = bench._native_worker_path()
    tokens = bench._tokenize_once(bench.DEFAULT_GGUF_PATH)
    records = []
    for label, enabled in (("working_spec", "1"), ("working_nospec", "0")):
        request = {"op": "trial", "engine": "asi", "asi_path": bench.DEFAULT_ASI_PATH,
                   "gguf_path": bench.DEFAULT_GGUF_PATH, "asi_lib_path": str(library),
                   "n_ctx": 2048, "n_threads": 2, "n_batch": 512, "n_gen": 32,
                   "prepopulate": True, "flash_attn": "off", "tokens": tokens}
        environment = os.environ.copy()
        environment.update({"LILA_ASI_SPECULATIVE": enabled, "LILA_ASI_SPEC_STATS": "1", "LILA_ASI_PROFILE": "1"})
        started = datetime.now(timezone.utc).isoformat()
        print("Profiling " + label + " (diagnostic N=1; no performance claim)", flush=True)
        completed = subprocess.run([str(worker)], input=json.dumps(request)+"\n",
                                   capture_output=True, text=True, env=environment)
        (BUILD / (label+".stderr.log")).write_text(completed.stderr)
        if completed.returncode:
            raise RuntimeError(completed.stderr[-4000:])
        result = json.loads(completed.stdout)
        bench._validate_trial_result(result, "asi", tokens, 32)
        batch_lines = [line for line in completed.stderr.splitlines() if "spec=1" in line]
        stat_line = next((line for line in completed.stderr.splitlines() if "ASI SPEC STATS" in line), "")
        stats = {key: int(value) for key, value in re.findall(r"(\w+)=(\d+)", stat_line)}
        record = {"profile": label, "started_at_utc": started,
                  "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                  "result": result, "speculative_batch_timings": batch_lines, "spec_stats": stats}
        records.append(record)
        print(json.dumps({"profile": label, "t1_dec": result["t1_dec"], "t2_dec": result["t2_dec"],
                          "spec_stats": stats, "spec_batches": batch_lines}, indent=2), flush=True)
    (BUILD / "current_probe.json").write_text(json.dumps({"purpose": "Diagnostic; N=1 per configuration",
         "working_library_sha256": WORKING_SHA256, "token_counts": {key: len(value) for key,value in tokens.items()},
         "runs": records}, indent=2)+"\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())