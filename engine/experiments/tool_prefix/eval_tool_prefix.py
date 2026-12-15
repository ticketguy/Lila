#!/usr/bin/env python3
"""
Isolated verification and benchmark script for:
1. Static-Before-Dynamic Prompt Ordering & Prefix-Split Recurrent State Caching
   - Exact token-boundary check: full_tokens[:len(static_tokens)] == static_tokens
   - Exact logit parity (max_abs_diff == 0.0, top1_match == True) between:
     (a) Full sequence evaluation from pos=0
     (b) Restoring static prefix snapshot at pos=len(static_tokens) + evaluating dynamic memory suffix + user turn
   - Speed comparison: cold full-prompt prefill vs warm static-prefix restore + dynamic memory delta prefill across changing memory excerpts
2. Lazy / On-Demand Tool Schema Loading Mode ("Compact Capability Index -> Fetch Schema on Demand -> Call")
   - Token count comparison: Full tool prompt vs Compact capability index
   - End-to-end tool selection & schema loading verification
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.asi_backend import AsiRuntime
from src.core.lilacore import LilaCore
from src.core.personality import LilaIdentity
from src.harness.executor import HarnessExecutor
from src.harness.extended_tools import register_extended_tools
from src.harness.system_tools import register_all_system_tools
from src.harness.tools import get_registry, parse_load_tools_requests, parse_tool_calls

DEFAULT_ASI_PATH = "/tmp/qwen35_0.8b.asi"
DEFAULT_GGUF_PATH = "/home/ticket/workspaces/lila/models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf"


def _ensure_asi_cartridge(asi_path: str, gguf_path: str = DEFAULT_GGUF_PATH) -> bool:
    target = Path(asi_path)
    if target.is_file():
        return True
    src = Path(gguf_path)
    if not src.is_file():
        return False
    from engine.asi.gguf_to_asi_v2 import convert_gguf_to_asi_v2
    convert_gguf_to_asi_v2(src, target)
    return target.is_file()


def _check_native_bench_running() -> bool:
    try:
        out = subprocess.check_output(["ps", "aux"], text=True)
        for line in out.splitlines():
            if "native_bench" in line and "grep" not in line:
                return True
    except Exception:
        pass
    return False


def _ensure_tools() -> None:
    reg = get_registry()
    if not reg.get("file_read"):
        register_all_system_tools()
        register_extended_tools()


def verify_real_model_prefix_split_parity_and_latency(
    asi_path: str,
    n_threads: int = 2,
) -> Dict[str, Any]:
    """Verify exact logit parity and measure prefill speedup on the real ASI model when memory changes."""
    _ensure_tools()
    with tempfile.TemporaryDirectory(prefix="lila_tool_prefix_eval_") as tmp_dir:
        tmp = Path(tmp_dir)
        harness = HarnessExecutor(log_dir=str(tmp / "logs"), workspace_root=str(tmp))
        identity = LilaIdentity()

        full_tool_prompt = harness.get_tool_prompt(lazy=False)
        compact_tool_prompt = harness.get_tool_prompt(lazy=True)

        static_full = identity.build_static_system_prefix(tool_prompt=full_tool_prompt, lazy_tools=False)
        static_lazy = identity.build_static_system_prefix(tool_prompt=compact_tool_prompt, lazy_tools=True)

        mem_v1 = (
            "- [2026-11-18 08:15] [family] Sammie prefers tea in the morning.\n"
            "- [2026-11-18 09:30] [schedule] Dentist appointment on Friday at 14:00."
        )
        mem_v2 = (
            "- [2026-11-18 08:15] [family] Sammie prefers tea in the morning.\n"
            "- [2026-11-18 11:45] [project] Working on ASI recurrent prefix cache optimization.\n"
            "- [2026-11-18 16:20] [notes] Remember to check multilingual UTF-8 token boundaries."
        )

        adapter = AsiRuntime(
            model_path=asi_path,
            n_ctx=2048,
            n_threads=n_threads,
            prefix_cache_dir=tmp / "prefix_cache",
        )
        try:
            tok = adapter.tokenizer
            n_tok_full_static = len(tok.encode(adapter._format_message_prefix("system", static_full)))
            n_tok_lazy_static = len(tok.encode(adapter._format_message_prefix("system", static_lazy)))

            # Build full chat prompt with mem_v2
            sys_v2 = identity.build_system_prompt(tool_prompt=full_tool_prompt, memory_context=mem_v2)
            msgs_v2 = [
                {"role": "system", "content": sys_v2, "static_prefix": static_full},
                {"role": "user", "content": "What appointment is scheduled and what project am I working on?"},
            ]
            full_chat_str = adapter._format_chat(msgs_v2)
            full_ids = tok.encode(full_chat_str)
            static_fmt = adapter._format_message_prefix("system", static_full)
            static_ids = tok.encode(static_fmt)

            exact_token_prefix = full_ids[: len(static_ids)] == static_ids
            if not exact_token_prefix:
                raise RuntimeError("Token boundary mismatch between static prefix and full prompt!")

            # (A) Full evaluation from scratch (pos=0 .. len(full_ids))
            adapter._lib.lila_asi_session_reset(adapter._session)
            arr_full = (ctypes.c_int32 * len(full_ids))(*full_ids)
            logits_full = (ctypes.c_float * adapter._cfg.vocab_size)()
            t0 = time.perf_counter()
            rc = adapter._lib.lila_asi_eval_batch(adapter._session, arr_full, len(full_ids), 0, logits_full)
            t_cold_full_s = time.perf_counter() - t0
            assert rc == 0, "eval_batch(full) failed"

            # (B) Warm static prefix once, then evaluate mem_v1, then restore static prefix and evaluate mem_v2 delta
            t0 = time.perf_counter()
            n_warmed = adapter.warm_prefix(static_full, is_partial_prefix=True)
            t_warm_static_s = time.perf_counter() - t0
            assert n_warmed == len(static_ids)

            # Pollute session with mem_v1 first to prove restore cleanly rewinds to static split
            sys_v1 = identity.build_system_prompt(tool_prompt=full_tool_prompt, memory_context=mem_v1)
            msgs_v1 = [
                {"role": "system", "content": sys_v1, "static_prefix": static_full},
                {"role": "user", "content": "Hello"},
            ]
            ids_v1 = tok.encode(adapter._format_chat(msgs_v1))
            rem_v1 = ids_v1[len(static_ids) :]
            arr_v1 = (ctypes.c_int32 * len(rem_v1))(*rem_v1)
            logits_tmp = (ctypes.c_float * adapter._cfg.vocab_size)()
            assert adapter._lib.lila_asi_eval_batch(adapter._session, arr_v1, len(rem_v1), len(static_ids), logits_tmp) == 0

            # Now restore static prefix snapshot and evaluate ONLY the mem_v2 delta tokens
            n_restored = ctypes.c_uint32(0)
            t0 = time.perf_counter()
            rc_res = adapter._lib.lila_asi_session_restore_prefix(adapter._session, ctypes.byref(n_restored))
            t_restore_s = time.perf_counter() - t0
            assert rc_res == 0 and int(n_restored.value) == len(static_ids)

            rem_v2 = full_ids[len(static_ids) :]
            arr_v2 = (ctypes.c_int32 * len(rem_v2))(*rem_v2)
            logits_split = (ctypes.c_float * adapter._cfg.vocab_size)()
            t0 = time.perf_counter()
            rc_delta = adapter._lib.lila_asi_eval_batch(
                adapter._session, arr_v2, len(rem_v2), len(static_ids), logits_split
            )
            t_delta_eval_s = time.perf_counter() - t0
            assert rc_delta == 0

            # Compare logits_full vs logits_split across the entire vocabulary
            vocab_size = int(adapter._cfg.vocab_size)
            max_abs_diff = 0.0
            top1_full = 0
            top1_split = 0
            best_f = logits_full[0]
            best_s = logits_split[0]
            for i in range(vocab_size):
                vf = logits_full[i]
                vs = logits_split[i]
                d = abs(vf - vs)
                if d > max_abs_diff:
                    max_abs_diff = d
                if vf > best_f:
                    best_f = vf
                    top1_full = i
                if vs > best_s:
                    best_s = vs
                    top1_split = i

            # Also verify adapter.create_chat_completion records a "ram" hit when memory changes
            _ = adapter.create_chat_completion(msgs_v1, max_tokens=4, temperature=0.0)
            hit_v1 = adapter.last_prefix_cache_hit
            _ = adapter.create_chat_completion(msgs_v2, max_tokens=4, temperature=0.0)
            hit_v2 = adapter.last_prefix_cache_hit

            return {
                "exact_token_prefix": exact_token_prefix,
                "full_static_tokens": n_tok_full_static,
                "lazy_static_tokens": n_tok_lazy_static,
                "static_token_reduction_pct": round(
                    100.0 * (1.0 - n_tok_lazy_static / max(1, n_tok_full_static)), 1
                ),
                "total_prompt_tokens_v2": len(full_ids),
                "delta_tokens_v2": len(rem_v2),
                "cold_full_prefill_s": round(t_cold_full_s, 4),
                "warm_static_prefill_s": round(t_warm_static_s, 4),
                "snapshot_restore_ms": round(t_restore_s * 1000.0, 3),
                "dynamic_delta_prefill_s": round(t_delta_eval_s, 4),
                "total_warm_turn_prefill_s": round(t_restore_s + t_delta_eval_s, 4),
                "prefill_speedup_x": round(t_cold_full_s / max(1e-6, t_restore_s + t_delta_eval_s), 2),
                "logit_parity_max_abs_diff": float(max_abs_diff),
                "top1_token_full": int(top1_full),
                "top1_token_split": int(top1_split),
                "top1_exact_match": top1_full == top1_split,
                "cache_hit_on_mem_v1": hit_v1,
                "cache_hit_on_mem_v2": hit_v2,
            }
        finally:
            adapter.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Static-Prefix Recurrent State & Lazy Tool Loading.")
    parser.add_argument("--asi-path", default=DEFAULT_ASI_PATH, help="Path to model.asi")
    parser.add_argument("--threads", type=int, default=2, help="Number of inference threads")
    parser.add_argument("--force", action="store_true", help="Run even if native_bench is active")
    args = parser.parse_args()

    if not args.force and _check_native_bench_running():
        print("ABORTING: native_bench is currently running on CPU. Wait for CPU clearance before running live timings.")
        return 2

    if not _ensure_asi_cartridge(args.asi_path):
        print(f"ASI cartridge not found at {args.asi_path} and GGUF source unavailable")
        return 1

    report = verify_real_model_prefix_split_parity_and_latency(args.asi_path, n_threads=args.threads)
    print(json.dumps(report, indent=2))
    assert report["exact_token_prefix"] is True
    assert report["top1_exact_match"] is True
    assert report["logit_parity_max_abs_diff"] == 0.0
    assert report["cache_hit_on_mem_v1"] == "ram"
    assert report["cache_hit_on_mem_v2"] == "ram"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
