#!/usr/bin/env python3
"""Verify speculative execution (SPEC_GATE=1 + two-stage lm_head) matches exact working IDs across all 11 cases."""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from engine.tests import bench_strict_bar as bench
import evaluate_quality as eq

WORK_LIB = HERE / "build" / "liblila_asi_working.so"
CAND_LIB = HERE / "build" / "liblila_asi_candidate.so"


def run_lib(lib_path: Path, cases: list[dict], env_overrides: dict[str, str], n_threads: int = 2) -> dict[str, list[int]]:
    for k, v in env_overrides.items():
        os.environ[k] = v
    api = eq.AsiLib(lib_path)
    err = ctypes.create_string_buffer(512)
    model = api.lib.lila_asi_open(bench.DEFAULT_ASI_PATH.encode(), err, len(err))
    if not model:
        raise RuntimeError(err.value.decode())
    cfg = eq.AsiV2ModelConfig()
    if api.lib.lila_asi_model_info(model, ctypes.byref(cfg)) != 0:
        raise RuntimeError("model_info failed")
    vocab_size = int(cfg.vocab_size)
    sess = api.lib.lila_asi_session_create(model, 2048, n_threads, err, len(err))
    if not sess:
        raise RuntimeError(err.value.decode())

    logits_buf = (ctypes.c_float * vocab_size)()
    out: dict[str, list[int]] = {}
    try:
        for case in cases:
            p_ids = case["tokens"]
            n_gen = case["n_gen"]
            temp = float(case["temperature"])
            div = int(case["diverge_step"])
            api.lib.lila_asi_session_reset(sess)
            arr = (ctypes.c_int32 * len(p_ids))(*p_ids)
            if api.lib.lila_asi_eval_batch(sess, arr, len(p_ids), 0, logits_buf) != 0:
                raise RuntimeError(f"eval_batch failed on {case['name']}")
            rng = ctypes.c_uint64(0x9586920913856)
            gen_ids: list[int] = []
            for step in range(n_gen):
                nxt = int(api.lib.lila_asi_sample(logits_buf, vocab_size, temp, 40, 0.9, ctypes.byref(rng)))
                if step == div:
                    nxt = (nxt + 1) % vocab_size
                gen_ids.append(nxt)
                if step + 1 < n_gen:
                    pos = len(p_ids) + step
                    if api.lib.lila_asi_eval_token(sess, nxt, pos, logits_buf) != 0:
                        raise RuntimeError(f"eval_token failed on {case['name']} step={step}")
            out[case["name"]] = gen_ids
    finally:
        api.lib.lila_asi_session_free(sess)
        api.lib.lila_asi_close(model)
    return out


def main() -> int:
    cases = eq.build_cases(bench.DEFAULT_GGUF_PATH, 64)
    ref = run_lib(WORK_LIB, cases, {"LILA_ASI_SPECULATIVE": "0"})
    configs = [
        ("1bit1024_k2048_gate", {"LILA_ASI_SPECULATIVE": "1", "LILA_ASI_SPEC_GATE": "1", "LILA_ASI_LMHEAD_MODE": "1bit1024", "LILA_ASI_LMHEAD_K": "2048"}),
        ("2bit1024_k1024_gate", {"LILA_ASI_SPECULATIVE": "1", "LILA_ASI_SPEC_GATE": "1", "LILA_ASI_LMHEAD_MODE": "2bit1024", "LILA_ASI_LMHEAD_K": "1024"}),
    ]
    report = {}
    all_ok = True
    for label, env in configs:
        got = run_lib(CAND_LIB, cases, env)
        case_res = {}
        exact_cases = 0
        for case in cases:
            name = case["name"]
            r_ids = ref[name]
            g_ids = got[name]
            pref = 0
            while pref < len(r_ids) and r_ids[pref] == g_ids[pref]:
                pref += 1
            if pref == len(r_ids):
                exact_cases += 1
            else:
                all_ok = False
            case_res[name] = {"match_len": pref, "total": len(r_ids)}
        report[label] = {"exact_cases": exact_cases, "total_cases": len(cases), "cases": case_res}
        print(f"{label}: exact_cases={exact_cases}/{len(cases)}", flush=True)
        for name, v in case_res.items():
            if v["match_len"] != v["total"]:
                print(f"  MISMATCH {name}: {v['match_len']}/{v['total']}", flush=True)
    out_path = HERE / "build" / "spec_gate_parity.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print("Saved:", out_path)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
