#!/usr/bin/env python3
"""
Step 3 Runner: Verify llama.cpp GBNF Baseline (No-Grammar, Default Sample-First
grammar_first=false, and Eager grammar_first=true) vs Unconstrained ASI v2.4 Sieve
& Exp E05 Grammar-Aware Sparse lm_head + Fast-Forward on the exact 10 tool prompts.

Runs sequentially with zero overlapping workloads and captures /proc/stat & loadavg.
Saves:
  - source/paper/audit_bundle_2026-11-20/05_e05_vs_llama_gbnf_v2.json
  - source/paper/audit_bundle_2026-11-20/05_e05_vs_llama_gbnf_v2.csv
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List

AUDIT_DIR = Path(__file__).resolve().parent
SOURCE_DIR = AUDIT_DIR.parents[1]
EXP_DIR = SOURCE_DIR / "engine" / "experiments" / "grammar_sparse_head"
BUILD_DIR = EXP_DIR / "build"
CPP_SRC = EXP_DIR / "tests" / "bench_llama_gbnf_v2.cpp"
CPP_BIN = BUILD_DIR / "bench_llama_gbnf_v2"
ASI_BIN = BUILD_DIR / "bench_qwen35_toolcall"
LLAMA_LIB_DIR = SOURCE_DIR / "engine" / "bench" / "build" / "lib"
LLAMA_INC_DIR = SOURCE_DIR.parent / "environment" / ".venv" / "lib" / "python3.12" / "site-packages" / "include"

ASI_MODEL = "/tmp/qwen35_0.8b.asi"
GGUF_MODEL = "/home/ticket/workspaces/lila/models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf"


def read_proc() -> Dict[str, Any]:
    load1 = 0.0
    try:
        load1 = float(Path("/proc/loadavg").read_text().split()[0])
    except Exception:
        pass
    steal = iowait = total = 0
    try:
        parts = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
        vals = [int(x) for x in parts]
        iowait = vals[4] if len(vals) > 4 else 0
        steal = vals[7] if len(vals) > 7 else 0
        total = sum(vals[:8])
    except Exception:
        pass
    return {"loadavg_1m": load1, "steal": steal, "iowait": iowait, "cpu_total": total}


def _check_valid_tool_call_basic(text: str) -> bool:
    if "<tool_call>" not in text or "</tool_call>" not in text:
        return False
    try:
        body = text.split("<tool_call>", 1)[1].split("</tool_call>", 1)[0].strip()
        obj = json.loads(body)
        return isinstance(obj, dict) and isinstance(obj.get("name"), str) and isinstance(obj.get("arguments"), dict)
    except Exception:
        return False


def main() -> int:
    assert CPP_SRC.exists(), f"Missing {CPP_SRC}"
    assert ASI_BIN.exists(), f"Missing {ASI_BIN}"
    assert Path(ASI_MODEL).exists(), f"Missing {ASI_MODEL}"
    assert Path(GGUF_MODEL).exists(), f"Missing {GGUF_MODEL}"

    print("=== [Step 3.1] Compiling bench_llama_gbnf_v2 against pinned libllama.so ===", flush=True)
    compile_cmd = [
        "g++", "-O3", "-std=c++17",
        f"-I{LLAMA_INC_DIR}",
        str(CPP_SRC),
        f"-L{LLAMA_LIB_DIR}", "-lllama",
        f"-Wl,-rpath,{LLAMA_LIB_DIR}",
        "-lm", "-lpthread",
        "-o", str(CPP_BIN),
    ]
    subprocess.run(compile_cmd, check=True)
    print(f"Built {CPP_BIN}", flush=True)

    llama_out = BUILD_DIR / "llama_gbnf_v2.json"
    asi_out = BUILD_DIR / "bench_qwen35_toolcall_v2.json"
    asi_csv = BUILD_DIR / "bench_qwen35_toolcall_v2.csv"

    print("\n=== [Step 3.2] Running bench_llama_gbnf_v2 (no_grammar + sample_first + eager) ===", flush=True)
    t_l0 = time.perf_counter()
    subprocess.run([str(CPP_BIN), GGUF_MODEL, str(llama_out), "2"], check=True)
    llama_wall_s = time.perf_counter() - t_l0

    print("\n=== [Step 3.3] Running bench_qwen35_toolcall (unconstrained_sieve + Exp E05) ===", flush=True)
    st_asi0 = read_proc()
    t_a0 = time.perf_counter()
    subprocess.run([str(ASI_BIN), ASI_MODEL, str(asi_out), str(asi_csv)], check=True)
    asi_wall_s = time.perf_counter() - t_a0
    st_asi1 = read_proc()

    llama_data = json.loads(llama_out.read_text(encoding="utf-8"))
    asi_data = json.loads(asi_out.read_text(encoding="utf-8"))

    # Add valid_count + valid-only equal subset where both unc ASI AND llama_no_grammar succeeded cleanly
    l_modes = llama_data["modes"]
    for mname, mobj in l_modes.items():
        for pr in mobj["prompts"]:
            pr["valid"] = int(_check_valid_tool_call_basic(pr["text"]))
        mobj["valid_count"] = sum(pr["valid"] for pr in mobj["prompts"])

    # Determine equal valid subset where Unconstrained ASI Sieve is valid
    unc_valid_indices = [p["idx"] for p in asi_data["prompts"] if int(p["unc_valid"]) == 1]
    both_unc_valid_indices = [
        p["idx"] for p in asi_data["prompts"]
        if int(p["unc_valid"]) == 1
        and l_modes["llama_no_grammar"]["prompts"][p["idx"] - 1]["valid"] == 1
    ]

    def _subset_asi(key_prefix: str, idxs: List[int]) -> Dict[str, Any]:
        ps = [p for p in asi_data["prompts"] if p["idx"] in idxs]
        toks = sum(p[f"{key_prefix}_tokens"] for p in ps)
        ms = sum(p[f"{key_prefix}_total_ms"] for p in ps)
        return {
            "n_prompts": len(ps),
            "total_tokens": toks,
            "total_ms": round(ms, 3),
            "ms_per_tok": round(ms / toks, 3) if toks else 0.0,
            "tok_per_s": round(1000.0 * toks / ms, 3) if ms else 0.0,
        }

    def _subset_llama(mobj: Dict[str, Any], idxs: List[int]) -> Dict[str, Any]:
        ps = [p for p in mobj["prompts"] if p["idx"] in idxs]
        toks = sum(p["gen_tokens"] for p in ps)
        ms = sum(p["total_ms"] for p in ps)
        dec_ms = sum(p["decode_ms"] for p in ps)
        smp_ms = sum(p["sampler_ms"] for p in ps)
        fb = sum(p["fallback_tokens"] for p in ps)
        return {
            "n_prompts": len(ps),
            "total_tokens": toks,
            "fallback_tokens": fb,
            "total_ms": round(ms, 3),
            "decode_ms": round(dec_ms, 3),
            "sampler_ms": round(smp_ms, 3),
            "ms_per_tok": round(ms / toks, 3) if toks else 0.0,
            "tok_per_s": round(1000.0 * toks / ms, 3) if ms else 0.0,
            "decode_ms_per_tok": round(dec_ms / toks, 3) if toks else 0.0,
            "sampler_ms_per_tok": round(smp_ms / toks, 3) if toks else 0.0,
        }

    # Check exact text matches: E05 vs llama_gbnf_sample_first and vs llama_gbnf_eager
    match_e05_sf = sum(
        1 for i in range(10)
        if asi_data["prompts"][i]["e05_text"] == l_modes["llama_gbnf_sample_first"]["prompts"][i]["text"]
    )
    match_e05_eg = sum(
        1 for i in range(10)
        if asi_data["prompts"][i]["e05_text"] == l_modes["llama_gbnf_eager"]["prompts"][i]["text"]
    )

    e05_sum = asi_data["summary"]
    e05_all_tok_s = round(1000.0 * e05_sum["e05_total_tokens"] / e05_sum["e05_total_ms"], 3)
    unc_all_tok_s = round(1000.0 * e05_sum["unconstrained_total_tokens"] / e05_sum["unconstrained_total_ms"], 3)

    all10 = {
        "e05_grammar_sparse_ff": {
            "valid_count": e05_sum["e05_valid_count"],
            "total_tokens": e05_sum["e05_total_tokens"],
            "fast_forwarded_tokens": e05_sum["e05_fast_forwarded_tokens"],
            "fast_forward_pct": e05_sum["e05_fast_forward_pct"],
            "total_ms": e05_sum["e05_total_ms"],
            "ms_per_tok": e05_sum["e05_ms_per_token"],
            "tok_per_s": e05_all_tok_s,
            "amortized_lm_head_ms_per_tok": e05_sum["e05_amortized_lm_head_ms_per_token"],
        },
        "unconstrained_asi_sieve": {
            "valid_count": e05_sum["unconstrained_valid_count"],
            "total_tokens": e05_sum["unconstrained_total_tokens"],
            "total_ms": e05_sum["unconstrained_total_ms"],
            "ms_per_tok": e05_sum["unconstrained_ms_per_token"],
            "tok_per_s": unc_all_tok_s,
        },
        "llama_no_grammar": {
            "valid_count": l_modes["llama_no_grammar"]["valid_count"],
            "total_tokens": l_modes["llama_no_grammar"]["total_tokens"],
            "total_ms": l_modes["llama_no_grammar"]["total_ms"],
            "ms_per_tok": l_modes["llama_no_grammar"]["ms_per_tok"],
            "tok_per_s": l_modes["llama_no_grammar"]["tok_per_s"],
            "decode_ms_per_tok": l_modes["llama_no_grammar"]["decode_ms_per_tok"],
            "sampler_ms_per_tok": l_modes["llama_no_grammar"]["sampler_ms_per_tok"],
        },
        "llama_gbnf_sample_first": {
            "valid_count": l_modes["llama_gbnf_sample_first"]["valid_count"],
            "total_tokens": l_modes["llama_gbnf_sample_first"]["total_tokens"],
            "fallback_tokens": l_modes["llama_gbnf_sample_first"]["fallback_tokens"],
            "fallback_rate_pct": l_modes["llama_gbnf_sample_first"]["fallback_rate_pct"],
            "total_ms": l_modes["llama_gbnf_sample_first"]["total_ms"],
            "ms_per_tok": l_modes["llama_gbnf_sample_first"]["ms_per_tok"],
            "tok_per_s": l_modes["llama_gbnf_sample_first"]["tok_per_s"],
            "decode_ms_per_tok": l_modes["llama_gbnf_sample_first"]["decode_ms_per_tok"],
            "sampler_ms_per_tok": l_modes["llama_gbnf_sample_first"]["sampler_ms_per_tok"],
        },
        "llama_gbnf_eager": {
            "valid_count": l_modes["llama_gbnf_eager"]["valid_count"],
            "total_tokens": l_modes["llama_gbnf_eager"]["total_tokens"],
            "total_ms": l_modes["llama_gbnf_eager"]["total_ms"],
            "ms_per_tok": l_modes["llama_gbnf_eager"]["ms_per_tok"],
            "tok_per_s": l_modes["llama_gbnf_eager"]["tok_per_tok"] if "tok_per_tok" in l_modes["llama_gbnf_eager"] else l_modes["llama_gbnf_eager"]["tok_per_s"],
            "decode_ms_per_tok": l_modes["llama_gbnf_eager"]["decode_ms_per_tok"],
            "sampler_ms_per_tok": l_modes["llama_gbnf_eager"]["sampler_ms_per_tok"],
        },
    }

    all10_ratios = {
        "e05_vs_llama_no_grammar_speedup": round(all10["llama_no_grammar"]["ms_per_tok"] / all10["e05_grammar_sparse_ff"]["ms_per_tok"], 3),
        "e05_vs_llama_gbnf_sample_first_speedup": round(all10["llama_gbnf_sample_first"]["ms_per_tok"] / all10["e05_grammar_sparse_ff"]["ms_per_tok"], 3),
        "e05_vs_llama_gbnf_eager_speedup": round(all10["llama_gbnf_eager"]["ms_per_tok"] / all10["e05_grammar_sparse_ff"]["ms_per_tok"], 3),
        "e05_vs_unconstrained_sieve_speedup": round(all10["unconstrained_asi_sieve"]["ms_per_tok"] / all10["e05_grammar_sparse_ff"]["ms_per_tok"], 3),
        "sample_first_vs_eager_llama_speedup": round(all10["llama_gbnf_eager"]["ms_per_tok"] / all10["llama_gbnf_sample_first"]["ms_per_tok"], 3),
    }

    eq_unc_asi = {
        "indices": unc_valid_indices,
        "e05_grammar_sparse_ff": _subset_asi("e05", unc_valid_indices),
        "unconstrained_asi_sieve": _subset_asi("unc", unc_valid_indices),
        "llama_no_grammar": _subset_llama(l_modes["llama_no_grammar"], unc_valid_indices),
        "llama_gbnf_sample_first": _subset_llama(l_modes["llama_gbnf_sample_first"], unc_valid_indices),
        "llama_gbnf_eager": _subset_llama(l_modes["llama_gbnf_eager"], unc_valid_indices),
    }
    eq_both = {
        "indices": both_unc_valid_indices,
        "e05_grammar_sparse_ff": _subset_asi("e05", both_unc_valid_indices),
        "unconstrained_asi_sieve": _subset_asi("unc", both_unc_valid_indices),
        "llama_no_grammar": _subset_llama(l_modes["llama_no_grammar"], both_unc_valid_indices),
        "llama_gbnf_sample_first": _subset_llama(l_modes["llama_gbnf_sample_first"], both_unc_valid_indices),
        "llama_gbnf_eager": _subset_llama(l_modes["llama_gbnf_eager"], both_unc_valid_indices),
    } if both_unc_valid_indices else {}

    per_prompt_rows: List[Dict[str, Any]] = []
    for i in range(10):
        ap = asi_data["prompts"][i]
        lp_ng = l_modes["llama_no_grammar"]["prompts"][i]
        lp_sf = l_modes["llama_gbnf_sample_first"]["prompts"][i]
        lp_eg = l_modes["llama_gbnf_eager"]["prompts"][i]
        e05_ms_tok = ap["e05_total_ms"] / max(1, ap["e05_tokens"])
        per_prompt_rows.append({
            "prompt_idx": i + 1,
            "unc_valid": ap["unc_valid"],
            "unc_tokens": ap["unc_tokens"],
            "unc_ms_per_tok": round(ap["unc_total_ms"] / max(1, ap["unc_tokens"]), 3),
            "unc_tok_per_s": round(1000.0 * ap["unc_tokens"] / max(1e-6, ap["unc_total_ms"]), 3),
            "e05_valid": ap["e05_valid"],
            "e05_tokens": ap["e05_tokens"],
            "e05_ff_tokens": ap["e05_ff_tokens"],
            "e05_ms_per_tok": round(e05_ms_tok, 3),
            "e05_tok_per_s": round(1000.0 * ap["e05_tokens"] / max(1e-6, ap["e05_total_ms"]), 3),
            "llama_no_gram_valid": lp_ng["valid"],
            "llama_no_gram_tokens": lp_ng["gen_tokens"],
            "llama_no_gram_ms_per_tok": lp_ng["ms_per_tok"],
            "llama_no_gram_tok_per_s": lp_ng["tok_per_s"],
            "llama_sf_valid": lp_sf["valid"],
            "llama_sf_tokens": lp_sf["gen_tokens"],
            "llama_sf_fb_tokens": lp_sf["fallback_tokens"],
            "llama_sf_ms_per_tok": lp_sf["ms_per_tok"],
            "llama_sf_tok_per_s": lp_sf["tok_per_s"],
            "llama_eg_ms_per_tok": lp_eg["ms_per_tok"],
            "llama_eg_tok_per_s": lp_eg["tok_per_s"],
            "e05_eq_sf_text": int(ap["e05_text"] == lp_sf["text"]),
            "e05_eq_eg_text": int(ap["e05_text"] == lp_eg["text"]),
        })

    out_json = AUDIT_DIR / "05_e05_vs_llama_gbnf_v2.json"
    out_csv = AUDIT_DIR / "05_e05_vs_llama_gbnf_v2.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_prompt_rows[0].keys()))
        w.writeheader()
        w.writerows(per_prompt_rows)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_threads": 2,
        "parity_checks": {
            "llama_sample_first_vs_eager_text_matches": llama_data["sample_first_vs_eager_exact_text_matches"],
            "e05_vs_llama_sample_first_text_matches": match_e05_sf,
            "e05_vs_llama_eager_text_matches": match_e05_eg,
        },
        "system_load": {
            "llama_wall_s": round(llama_wall_s, 2),
            "llama_modes_proc": {
                k: {kk: l_modes[k][kk] for kk in ("steal_delta", "iowait_delta", "cpu_total_delta", "loadavg_before", "loadavg_after")}
                for k in ("llama_no_grammar", "llama_gbnf_sample_first", "llama_gbnf_eager")
            },
            "asi_wall_s": round(asi_wall_s, 2),
            "asi_proc": {
                "steal_delta": st_asi1["steal"] - st_asi0["steal"],
                "iowait_delta": st_asi1["iowait"] - st_asi0["iowait"],
                "cpu_total_delta": st_asi1["cpu_total"] - st_asi0["cpu_total"],
                "loadavg_before": st_asi0["loadavg_1m"],
                "loadavg_after": st_asi1["loadavg_1m"],
            },
        },
        "all_10_prompts": all10,
        "all_10_speedups": all10_ratios,
        "equal_asi_unc_valid_subset": eq_unc_asi,
        "equal_both_unc_valid_subset": eq_both,
        "per_prompt": per_prompt_rows,
    }
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Step 3] Wrote {out_json}\n[Step 3] Wrote {out_csv}", flush=True)
    print(json.dumps({"parity": report["parity_checks"], "all_10_prompts": all10, "all_10_speedups": all10_ratios}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
