#!/usr/bin/env python3
"""
Item 6 Audit v2: Held-Out 36 Tool Tasks (Full 19-Tool Schema vs Lazy Compact Index)
evaluated on real Qwen3.5-0.8B via promoted source/engine/asi/liblila_asi.so
with fixed prompt/tools, real Qwen3.5 BPE special tokenization, max_think_tokens=192,
max_tokens=384, temperature=0.0, and separate syntax/name/arguments reporting.

Outputs into source/paper/audit_bundle_2026-11-20/:
  - 06_lazy_vs_full_tools_36tasks_v2.csv
  - 06_lazy_vs_full_tools_36tasks_v2.json
"""
from __future__ import annotations

import argparse
import ctypes
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile
import time
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.core.asi_backend import AsiRuntime
from src.core.personality import LilaIdentity
from src.harness.tools import parse_load_tools_requests, parse_tool_calls

from tool_eval_common_v2 import (
    NEWLINE_ID,
    Qwen35SpecialBpeTokenizer,
    TASKS_36_V2,
    THINK_CLOSE_ID,
    THINK_OPEN_ID,
    TOOL_CATALOG_19,
    assert_catalog_and_tasks_match,
    build_tool_prompt_v2,
    get_tool_schemas_v2,
    grade_task_v2,
    read_asi_tokenizer_json,
    summarize_tool_rows_v2,
)

DEFAULT_ASI_PATH = "/tmp/qwen35_0.8b.asi"
DEFAULT_LIB_PATH = str(ROOT / "engine" / "asi" / "liblila_asi.so")


def generate_turn_with_think_cap(
    adapter: AsiRuntime,
    messages: List[Dict[str, str]],
    *,
    max_tokens: int,
    max_think_tokens: int,
) -> Dict[str, Any]:
    """
    Generate one assistant turn via AsiRuntime's session + cached prefix,
    enforcing live Lila's max_think_tokens=192 budget by injecting </think>\n
    directly into the active DeltaNet/KV session (no </|im_end|> turn break).
    """
    lib = adapter._lib
    sess = adapter._session
    bpe: Qwen35SpecialBpeTokenizer = adapter.tokenizer  # type: ignore[assignment]
    logits = adapter._logits
    V = int(adapter._cfg.vocab_size)
    eos = int(bpe.eos_token_id)

    sys_msg = messages[0]
    static_prefix_txt = adapter._format_message_prefix(sys_msg["role"], sys_msg["static_prefix"])
    prompt_str = adapter._format_chat(messages)
    prompt_ids = bpe.encode(prompt_str)
    static_ids = bpe.encode(static_prefix_txt)
    assert prompt_ids[: len(static_ids)] == static_ids, "Static prefix token alignment mismatch"

    # Ensure static prefix is saved in RAM and restore it (zero re-prefill cost)
    if adapter._cached_prefix_ids != static_ids:
        adapter._save_prefix_locked(static_prefix_txt, static_ids)
    n_restored = ctypes.c_uint32(0)
    assert lib.lila_asi_session_restore_prefix(sess, ctypes.byref(n_restored)) == 0
    assert int(n_restored.value) == len(static_ids)

    rem_ids = prompt_ids[len(static_ids):]
    pos = len(static_ids)
    assert rem_ids
    arr = (ctypes.c_int32 * len(rem_ids))(*rem_ids)
    assert lib.lila_asi_eval_batch(sess, arr, len(rem_ids), pos, logits) == 0
    pos += len(rem_ids)

    rng = ctypes.c_uint64(42)
    gen_tokens: List[int] = []
    in_think = False
    think_toks = 0
    think_capped = False

    while len(gen_tokens) < max_tokens:
        tok = int(lib.lila_asi_sample(logits, V, ctypes.c_float(0.0), 0, ctypes.c_float(1.0), ctypes.byref(rng)))
        if tok == eos or tok < 0:
            break
        gen_tokens.append(tok)
        if len(gen_tokens) >= max_tokens:
            break

        if tok == THINK_OPEN_ID:
            in_think = True
        elif in_think:
            if tok == THINK_CLOSE_ID:
                in_think = False
            else:
                think_toks += 1

        if (
            in_think
            and not think_capped
            and max_think_tokens > 0
            and think_toks >= max_think_tokens
            and (len(gen_tokens) + 2 < max_tokens)
        ):
            in_think = False
            think_capped = True
            assert lib.lila_asi_eval_token(sess, tok, pos, logits) == 0
            pos += 1
            gen_tokens.extend([THINK_CLOSE_ID, NEWLINE_ID])
            assert lib.lila_asi_eval_token(sess, THINK_CLOSE_ID, pos, logits) == 0
            pos += 1
            assert lib.lila_asi_eval_token(sess, NEWLINE_ID, pos, logits) == 0
            pos += 1
            continue

        assert lib.lila_asi_eval_token(sess, tok, pos, logits) == 0
        pos += 1

    return {
        "text": bpe.decode(gen_tokens),
        "prompt_tokens": len(prompt_ids),
        "static_tokens": len(static_ids),
        "gen_tokens": len(gen_tokens),
        "think_capped": int(think_capped),
        "think_tokens_observed": think_toks,
    }


def run_mode(
    adapter: AsiRuntime,
    identity: LilaIdentity,
    *,
    lazy_tools: bool,
    max_tokens: int,
    max_think_tokens: int,
) -> Dict[str, Any]:
    tool_prompt, prompt_names = build_tool_prompt_v2(lazy=lazy_tools)
    static_prefix = identity.build_static_system_prefix(tool_prompt=tool_prompt, lazy_tools=lazy_tools)
    system_prompt = identity.build_system_prompt(tool_prompt=tool_prompt, memory_context="", lazy_tools=lazy_tools)
    assert len(prompt_names) == len(TOOL_CATALOG_19)

    t_warm0 = time.perf_counter()
    static_tokens = adapter.warm_prefix(static_prefix, is_partial_prefix=True)
    warm_s = time.perf_counter() - t_warm0

    rows: List[Dict[str, Any]] = []
    for task in TASKS_36_V2:
        msgs = [
            {"role": "system", "content": system_prompt, "static_prefix": static_prefix},
            {"role": "user", "content": task["prompt"]},
        ]
        t0 = time.perf_counter()
        r1 = generate_turn_with_think_cap(
            adapter, msgs, max_tokens=max_tokens, max_think_tokens=max_think_tokens
        )
        lat1 = time.perf_counter() - t0
        raw1 = r1["text"]

        vis1 = re.sub(r"<think>.*?</think>", "", raw1, flags=re.DOTALL).strip()
        requested_schemas = parse_load_tools_requests(vis1)
        calls1 = [c for c in parse_tool_calls(vis1) if c.get("name") != "load_tool_schema"]

        used_load_tools = False
        raw2 = ""
        tok_r2 = 0
        lat2 = 0.0
        r2_think_capped = 0
        final_text = raw1

        if lazy_tools and requested_schemas and not calls1:
            used_load_tools = True
            schema_block = get_tool_schemas_v2(requested_schemas[:3], max_tools=3)
            msgs2 = list(msgs) + [
                {"role": "assistant", "content": raw1},
                {"role": "user", "content": schema_block},
            ]
            t1 = time.perf_counter()
            r2 = generate_turn_with_think_cap(
                adapter, msgs2, max_tokens=max_tokens, max_think_tokens=max_think_tokens
            )
            lat2 = time.perf_counter() - t1
            raw2 = r2["text"]
            tok_r2 = r2["prompt_tokens"]
            r2_think_capped = r2["think_capped"]
            final_text = raw2

        g = grade_task_v2(task, final_text)
        row = {
            "mode": "lazy" if lazy_tools else "full",
            "task_id": task["id"],
            "category": task["category"],
            "expected_mode": task["expected_mode"],
            "expected_tools": ",".join(task["expected_tools"]),
            "grammar_engaged": 0,
            "think_capped": int(bool(r1["think_capped"] or r2_think_capped)),
            "used_load_tools": int(used_load_tools),
            "loaded_tools": ",".join(requested_schemas),
            "tool_call_attempted": g["tool_call_attempted"],
            "valid_json_syntax": g["valid_json_syntax"],
            "tool_name_pass": g["tool_name_pass"],
            "args_pass": g["args_pass"],
            "multi_all_called": g["multi_all_called"],
            "multi_all_args": g["multi_all_args"],
            "wrong_tool_commit": g["wrong_tool_commit"],
            "copied_lila_py": g["copied_lila_py"],
            "called_tools": ",".join(g["called_names"]),
            "static_prefix_tokens": int(static_tokens),
            "prompt_tokens_r1": int(r1["prompt_tokens"]),
            "prompt_tokens_r2": int(tok_r2),
            "total_prompt_tokens": int(r1["prompt_tokens"] + tok_r2),
            "gen_tokens_r1": int(r1["gen_tokens"]),
            "latency_r1_s": round(lat1, 4),
            "latency_r2_s": round(lat2, 4),
            "total_latency_s": round(lat1 + lat2, 4),
            "raw_output_r1": raw1.replace("\n", "\\n")[:450],
            "raw_output_r2": raw2.replace("\n", "\\n")[:450],
        }
        rows.append(row)
        print(
            f"[Item6-v2] mode={'lazy' if lazy_tools else 'full':4s} task={task['id']:23s} "
            f"syn={g['valid_json_syntax']} name={g['tool_name_pass']} args={g['args_pass']} "
            f"tcap={row['think_capped']} load={requested_schemas} call={g['called_names']} "
            f"({r1['prompt_tokens']}+{tok_r2}ptok, {lat1+lat2:.2f}s)",
            flush=True,
        )

    metrics = summarize_tool_rows_v2(rows)
    return {
        "mode": "lazy" if lazy_tools else "full",
        "static_prefix_tokens": int(static_tokens),
        "warm_prefix_s": round(warm_s, 4),
        "load_tools_invocations": sum(r["used_load_tools"] for r in rows),
        "mean_prompt_tokens_r1": round(statistics.mean(r["prompt_tokens_r1"] for r in rows), 1),
        "mean_total_prompt_tokens": round(statistics.mean(r["total_prompt_tokens"] for r in rows), 1),
        "median_latency_s": round(statistics.median(r["total_latency_s"] for r in rows), 4),
        "mean_latency_s": round(statistics.mean(r["total_latency_s"] for r in rows), 4),
        **metrics,
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asi", default=DEFAULT_ASI_PATH)
    parser.add_argument("--lib", default=DEFAULT_LIB_PATH)
    parser.add_argument("--out-dir", type=Path, default=HERE)
    parser.add_argument("--n-threads", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--max-think-tokens", type=int, default=192)
    args = parser.parse_args()

    os.environ["LILA_ASI_LIB"] = args.lib
    os.environ["LILA_ASI_LMHEAD_MODE"] = "1bit1024"
    os.environ["LILA_ASI_LMHEAD_K"] = "2048"
    os.environ["LILA_ASI_SPEC_GATE"] = "1"
    os.environ["LILA_ASI_SPECULATIVE"] = "0"

    assert_catalog_and_tasks_match()
    tok_json = read_asi_tokenizer_json(args.asi)
    special_bpe = Qwen35SpecialBpeTokenizer(tok_json)

    t0_all = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="lila_item6_v2_") as tmpdir:
        tmp = Path(tmpdir)
        identity = LilaIdentity()
        adapter = AsiRuntime(
            model_path=args.asi,
            n_ctx=2048,
            n_threads=args.n_threads,
            prefix_cache_dir=tmp / "prefix_cache",
        )
        # Use real Qwen3.5 special-token BPE on this audit instance
        adapter.tokenizer = special_bpe
        try:
            full_res = run_mode(
                adapter, identity, lazy_tools=False,
                max_tokens=args.max_tokens, max_think_tokens=args.max_think_tokens,
            )
            lazy_res = run_mode(
                adapter, identity, lazy_tools=True,
                max_tokens=args.max_tokens, max_think_tokens=args.max_think_tokens,
            )
        finally:
            adapter.close()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "06_lazy_vs_full_tools_36tasks_v2.csv"
    json_path = out_dir / "06_lazy_vs_full_tools_36tasks_v2.json"

    all_rows = full_res["rows"] + lazy_res["rows"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "asi_model": args.asi,
        "asi_lib": args.lib,
        "lmhead_mode": "1bit1024",
        "lmhead_k": 2048,
        "spec_gate": 1,
        "speculative": 0,
        "temperature": 0.0,
        "max_tokens": args.max_tokens,
        "max_think_tokens": args.max_think_tokens,
        "n_tools": len(TOOL_CATALOG_19),
        "n_threads": args.n_threads,
        "n_tasks": len(TASKS_36_V2),
        "elapsed_sec": round(time.perf_counter() - t0_all, 2),
        "comparison": {
            "static_prefix_tokens_full": full_res["static_prefix_tokens"],
            "static_prefix_tokens_lazy": lazy_res["static_prefix_tokens"],
            "static_prefix_reduction_pct": round(
                100.0 * (1.0 - lazy_res["static_prefix_tokens"] / max(1, full_res["static_prefix_tokens"])), 2
            ),
            "full_overall_name_pct": full_res["overall_36"]["passed_name_pct"],
            "full_overall_strict_args_pct": full_res["overall_36"]["passed_strict_pct"],
            "lazy_overall_name_pct": lazy_res["overall_36"]["passed_name_pct"],
            "lazy_overall_strict_args_pct": lazy_res["overall_36"]["passed_strict_pct"],
            "full_tool21_name": full_res["tool_tasks_21"]["correct_tool_name"],
            "full_tool21_args": full_res["tool_tasks_21"]["correct_arguments"],
            "lazy_tool21_name": lazy_res["tool_tasks_21"]["correct_tool_name"],
            "lazy_tool21_args": lazy_res["tool_tasks_21"]["correct_arguments"],
            "lazy_load_tools_invocations": lazy_res["load_tools_invocations"],
        },
        "full_schema": {k: v for k, v in full_res.items() if k != "rows"},
        "lazy_schema": {k: v for k, v in lazy_res.items() if k != "rows"},
    }
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Item6-v2] Wrote {csv_path}\n[Item6-v2] Wrote {json_path}", flush=True)
    print(json.dumps(summary["comparison"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
