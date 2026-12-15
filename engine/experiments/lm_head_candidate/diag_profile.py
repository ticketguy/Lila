#!/usr/bin/env python3
"""Quick LILA_ASI_PROFILE=1 + LILA_ASI_LMHEAD_STATS=1 diagnostic for Exp E03 (-O3)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from engine.tests import bench_strict_bar as bench

CAND_LIB = HERE / "build" / "liblila_asi_candidate.so"
WORK_LIB = HERE / "build" / "liblila_asi_working.so"


def run_diag(label: str, lib_path: Path, env_overrides: dict[str, str], tokens: dict, n_gen: int = 64) -> dict:
    worker = bench._native_worker_path()
    request = {
        "op": "trial",
        "engine": "asi",
        "asi_path": bench.DEFAULT_ASI_PATH,
        "gguf_path": bench.DEFAULT_GGUF_PATH,
        "asi_lib_path": str(lib_path),
        "n_ctx": 2048,
        "n_threads": 2,
        "n_batch": 512,
        "n_gen": n_gen,
        "prepopulate": True,
        "flash_attn": "off",
        "tokens": tokens,
    }
    env = os.environ.copy()
    env.update({
        "LILA_ASI_PROFILE": "1",
        "LILA_ASI_SPEC_STATS": "1",
        "LILA_ASI_LMHEAD_STATS": "1",
    })
    env.update(env_overrides)
    proc = subprocess.run([str(worker)], input=json.dumps(request) + "\n",
                          capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"{label} failed:\n{proc.stderr[-4000:]}")
    res = json.loads(proc.stdout)
    lm_times = [float(x) for x in re.findall(r"\[PROF token pos=\d+\].*?lm_head=([0-9.]+)", proc.stderr)]
    tot_times = [float(x) for x in re.findall(r"\[PROF token pos=\d+\] total=([0-9.]+)", proc.stderr)]
    init_line = next((l for l in proc.stderr.splitlines() if "[ASI LMHEAD INIT]" in l), "")
    stats_line = next((l for l in proc.stderr.splitlines() if "[ASI LMHEAD STATS]" in l), "")
    spec_line = next((l for l in proc.stderr.splitlines() if "[ASI SPEC STATS]" in l), "")
    gate_line = next((l for l in proc.stderr.splitlines() if "[ASI SPEC GATE]" in l), "")
    med_lm = sorted(lm_times)[len(lm_times) // 2] if lm_times else 0.0
    med_tot = sorted(tot_times)[len(tot_times) // 2] if tot_times else 0.0
    return {
        "label": label,
        "load_s": res["load_s"],
        "load_open_s": res["load_open_s"],
        "rss_mb": res["rss_mb"],
        "t1_dec": res["t1_dec"],
        "t2_dec": res["t2_dec"],
        "med_lm_ms": med_lm,
        "med_tot_ms": med_tot,
        "t1_ids": res["t1_generated_ids"],
        "t2_ids": res["t2_generated_ids"],
        "init_line": init_line,
        "stats_line": stats_line,
        "spec_line": spec_line,
        "gate_line": gate_line,
    }


def main() -> int:
    n_gen = 64
    tokens = bench._tokenize_once(bench.DEFAULT_GGUF_PATH)
    # Warm page cache before timing
    _ = run_diag("warmup", WORK_LIB, {"LILA_ASI_SPECULATIVE": "0"}, tokens, n_gen=16)

    configs = [
        ("working_spec", WORK_LIB, {"LILA_ASI_SPECULATIVE": "1"}),
        ("working_nospec", WORK_LIB, {"LILA_ASI_SPECULATIVE": "0"}),
        ("cand_1bit512_k1024", CAND_LIB, {"LILA_ASI_SPECULATIVE": "0", "LILA_ASI_LMHEAD_MODE": "1bit512", "LILA_ASI_LMHEAD_K": "1024"}),
        ("cand_1bit1024_k1024", CAND_LIB, {"LILA_ASI_SPECULATIVE": "0", "LILA_ASI_LMHEAD_MODE": "1bit1024", "LILA_ASI_LMHEAD_K": "1024"}),
        ("cand_1bit1024_k2048", CAND_LIB, {"LILA_ASI_SPECULATIVE": "0", "LILA_ASI_LMHEAD_MODE": "1bit1024", "LILA_ASI_LMHEAD_K": "2048"}),
        ("cand_1bit1024_k2048_gate", CAND_LIB, {"LILA_ASI_SPECULATIVE": "1", "LILA_ASI_SPEC_GATE": "1", "LILA_ASI_LMHEAD_MODE": "1bit1024", "LILA_ASI_LMHEAD_K": "2048"}),
        ("cand_2bit1024_k512", CAND_LIB, {"LILA_ASI_SPECULATIVE": "0", "LILA_ASI_LMHEAD_MODE": "2bit1024", "LILA_ASI_LMHEAD_K": "512"}),
        ("cand_2bit1024_k1024", CAND_LIB, {"LILA_ASI_SPECULATIVE": "0", "LILA_ASI_LMHEAD_MODE": "2bit1024", "LILA_ASI_LMHEAD_K": "1024"}),
        ("cand_2bit1024_k1024_spec", CAND_LIB, {"LILA_ASI_SPECULATIVE": "1", "LILA_ASI_SPEC_GATE": "0", "LILA_ASI_LMHEAD_MODE": "2bit1024", "LILA_ASI_LMHEAD_K": "1024"}),
        ("cand_2bit1024_k1024_gate", CAND_LIB, {"LILA_ASI_SPECULATIVE": "1", "LILA_ASI_SPEC_GATE": "1", "LILA_ASI_LMHEAD_MODE": "2bit1024", "LILA_ASI_LMHEAD_K": "1024"}),
    ]
    base_ids = None
    results = []
    for label, lib, env in configs:
        r = run_diag(label, lib, env, tokens, n_gen=n_gen)
        results.append(r)
        if base_ids is None:
            base_ids = (r["t1_ids"], r["t2_ids"])
        t1_eq = (r["t1_ids"] == base_ids[0])
        t2_eq = (r["t2_ids"] == base_ids[1])
        r["t1_exact"] = t1_eq
        r["t2_exact"] = t2_eq
        print(f"{label:26s} | t1_dec={r['t1_dec']:5.2f} t2_dec={r['t2_dec']:5.2f} tok/s | "
              f"med_lm={r['med_lm_ms']:5.2f}ms med_tot={r['med_tot_ms']:5.2f}ms | "
              f"load={r['load_s']:.3f}s rss={r['rss_mb']:.1f}MiB | exact=({t1_eq},{t2_eq})", flush=True)
        for k in ("init_line", "stats_line", "spec_line", "gate_line"):
            if r[k]:
                print("  " + r[k], flush=True)

    # Repetitive-text SPEC_GATE verification (real token chunk repeated 4x inside prompt)
    rep_tokens = dict(tokens)
    t1_list = list(tokens["t1"])
    rep_slice = t1_list[-20:-4] if len(t1_list) >= 24 else t1_list[:-4]
    rep_tokens["t1"] = t1_list[:-4] + rep_slice * 4 + t1_list[-4:]
    print("\n--- Repetitive Prompt Spec-Gate Check (n_gen=64) ---", flush=True)
    rep_configs = [
        ("rep_2bit1024_k1024_nospec", CAND_LIB, {"LILA_ASI_SPECULATIVE": "0", "LILA_ASI_LMHEAD_MODE": "2bit1024", "LILA_ASI_LMHEAD_K": "1024"}),
        ("rep_2bit1024_k1024_gate", CAND_LIB, {"LILA_ASI_SPECULATIVE": "1", "LILA_ASI_SPEC_GATE": "1", "LILA_ASI_LMHEAD_MODE": "2bit1024", "LILA_ASI_LMHEAD_K": "1024"}),
        ("rep_1bit1024_k2048_gate", CAND_LIB, {"LILA_ASI_SPECULATIVE": "1", "LILA_ASI_SPEC_GATE": "1", "LILA_ASI_LMHEAD_MODE": "1bit1024", "LILA_ASI_LMHEAD_K": "2048"}),
    ]
    rep_base = None
    rep_results = []
    for label, lib, env in rep_configs:
        r = run_diag(label, lib, env, rep_tokens, n_gen=n_gen)
        if rep_base is None:
            rep_base = (r["t1_ids"], r["t2_ids"])
        r["t1_exact"] = (r["t1_ids"] == rep_base[0])
        r["t2_exact"] = (r["t2_ids"] == rep_base[1])
        rep_results.append(r)
        print(f"{label:26s} | t1_dec={r['t1_dec']:5.2f} t2_dec={r['t2_dec']:5.2f} tok/s | "
              f"exact=({r['t1_exact']},{r['t2_exact']})", flush=True)
        for k in ("spec_line", "gate_line"):
            if r[k]:
                print("  " + r[k], flush=True)

    out_path = HERE / "build" / "diag_profile.json"
    out_path.write_text(json.dumps({"results": results, "rep_results": rep_results}, indent=2) + "\n")
    print("Saved diagnostic profile: " + str(out_path), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
