#!/usr/bin/env python3
"""
Rigorous Exp E05 Audit — 36 Held-Out Tasks (Semantic Accuracy, Wrong-Tool Commit,
No-Tool Safety, and max_tokens=10 Mid-Call Truncation Safety).

Runs strictly sequentially on real Qwen3.5-0.8B (/tmp/qwen35_0.8b.asi) via
build/liblila_asi_e05.so (ASI v2.4 with Sieve 1bit1024 K=2048 + Exp E05
Grammar-Aware Sparse lm_head & Forced-Token Fast-Forward).

Outputs into source/paper/audit_bundle_2026-11-20/:
  - 05_e05_36tasks.csv
  - 05_e05_36tasks_summary.json
"""
from __future__ import annotations

import argparse
import csv
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
EXP_DIR = HERE.parent
ROOT = EXP_DIR.parents[2]  # .../source
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.personality import LilaIdentity
from src.harness.executor import HarnessExecutor
from src.harness.extended_tools import register_extended_tools
from src.harness.system_tools import register_all_system_tools
from src.harness.tools import get_registry, parse_tool_calls

# Import exact 36 held-out tasks from Item 6 audit script
AUDIT_DIR = ROOT / "paper" / "audit_bundle_2026-11-20"
sys.path.insert(0, str(AUDIT_DIR))
import importlib.util

_spec = importlib.util.spec_from_file_location("item6_eval", AUDIT_DIR / "06_eval_lazy_tool_tasks.py")
assert _spec and _spec.loader
_item6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_item6)
TASKS_36: List[Dict[str, Any]] = _item6.TASKS_36

DEFAULT_ASI_PATH = "/tmp/qwen35_0.8b.asi"
DEFAULT_LIB_PATH = str(EXP_DIR / "build" / "liblila_asi_e05.so")

# ---- ctypes bindings matching asi_grammar_sparse.h & lila_asi.h ----

ASI_GRAMMAR_MAX_TOOLS = 32
ASI_GRAMMAR_MAX_ARGS = 16
ASI_GRAMMAR_MAX_ENUM_VALS = 16

ASI_ARG_STRING = 0
ASI_ARG_INT = 1
ASI_ARG_FLOAT = 2
ASI_ARG_BOOL = 3
ASI_ARG_ENUM = 4


class AsiV2ModelConfig(ctypes.Structure):
    _fields_ = [
        ("arch_id", ctypes.c_uint32),
        ("n_layers", ctypes.c_uint32),
        ("hidden_size", ctypes.c_uint32),
        ("intermediate_size", ctypes.c_uint32),
        ("n_heads", ctypes.c_uint32),
        ("n_kv_heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("max_seq_len", ctypes.c_uint32),
        ("rope_dim", ctypes.c_uint32),
        ("rope_theta", ctypes.c_float),
        ("rms_norm_eps", ctypes.c_float),
        ("embed_scale", ctypes.c_float),
        ("full_attention_interval", ctypes.c_uint32),
        ("ssm_conv_kernel", ctypes.c_uint32),
        ("ssm_state_size", ctypes.c_uint32),
        ("ssm_group_count", ctypes.c_uint32),
        ("ssm_inner_size", ctypes.c_uint32),
        ("ssm_time_step_rank", ctypes.c_uint32),
        ("default_quant_type", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 4),
    ]


class AsiToolArgSchema(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("type", ctypes.c_int),
        ("max_len", ctypes.c_uint32),
        ("max_digits", ctypes.c_uint32),
        ("enum_values", ctypes.c_char_p * ASI_GRAMMAR_MAX_ENUM_VALS),
        ("n_enum_values", ctypes.c_uint32),
    ]


class AsiToolSchema(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("args", AsiToolArgSchema * ASI_GRAMMAR_MAX_ARGS),
        ("n_args", ctypes.c_uint32),
    ]


class AsiGrammarConfig(ctypes.Structure):
    _fields_ = [
        ("wrap_xml", ctypes.c_int),
        ("default_max_str", ctypes.c_uint32),
        ("default_max_digits", ctypes.c_uint32),
        ("sparse_limit", ctypes.c_uint32),
    ]


class AsiGrammarVocab(ctypes.Structure):
    _fields_ = [
        ("vocab_size", ctypes.c_uint32),
        ("tokens", ctypes.POINTER(ctypes.c_char_p)),
        ("token_lens", ctypes.POINTER(ctypes.c_uint32)),
        ("eos_token_id", ctypes.c_int32),
        ("im_start_id", ctypes.c_int32),
        ("im_end_id", ctypes.c_int32),
        ("tool_call_open_id", ctypes.c_int32),
        ("tool_call_close_id", ctypes.c_int32),
    ]


def load_e05_lib(lib_path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(lib_path)
    lib.lila_asi_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.lila_asi_open.restype = ctypes.c_void_p
    lib.lila_asi_close.argtypes = [ctypes.c_void_p]
    lib.lila_asi_model_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(AsiV2ModelConfig)]
    lib.lila_asi_model_info.restype = ctypes.c_int

    lib.lila_asi_session_create.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t
    ]
    lib.lila_asi_session_create.restype = ctypes.c_void_p
    lib.lila_asi_session_free.argtypes = [ctypes.c_void_p]
    lib.lila_asi_session_reset.argtypes = [ctypes.c_void_p]

    lib.lila_asi_eval_batch.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32,
        ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)
    ]
    lib.lila_asi_eval_batch.restype = ctypes.c_int

    lib.lila_asi_eval_token.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)
    ]
    lib.lila_asi_eval_token.restype = ctypes.c_int

    lib.lila_asi_sample.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_float,
        ctypes.c_uint32, ctypes.c_float, ctypes.POINTER(ctypes.c_uint64)
    ]
    lib.lila_asi_sample.restype = ctypes.c_int32

    lib.lila_asi_session_save_prefix.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.lila_asi_session_save_prefix.restype = ctypes.c_int
    lib.lila_asi_session_restore_prefix.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    lib.lila_asi_session_restore_prefix.restype = ctypes.c_int

    # E05 bridge & grammar API
    lib.e05_load_vocab_from_model.argtypes = [ctypes.c_void_p, ctypes.POINTER(AsiGrammarVocab)]
    lib.e05_load_vocab_from_model.restype = ctypes.c_int
    lib.asi_grammar_vocab_free.argtypes = [ctypes.POINTER(AsiGrammarVocab)]

    lib.asi_grammar_vocab_greedy_encode.argtypes = [
        ctypes.POINTER(AsiGrammarVocab), ctypes.c_char_p, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32
    ]
    lib.asi_grammar_vocab_greedy_encode.restype = ctypes.c_int

    lib.asi_grammar_create.argtypes = [
        ctypes.POINTER(AsiGrammarVocab), ctypes.POINTER(AsiToolSchema),
        ctypes.c_uint32, ctypes.POINTER(AsiGrammarConfig)
    ]
    lib.asi_grammar_create.restype = ctypes.c_void_p
    lib.asi_grammar_free.argtypes = [ctypes.c_void_p]
    lib.asi_grammar_reset.argtypes = [ctypes.c_void_p]
    lib.asi_grammar_is_complete.argtypes = [ctypes.c_void_p]
    lib.asi_grammar_is_complete.restype = ctypes.c_int

    lib.asi_grammar_collect_forced_run.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32, ctypes.POINTER(ctypes.c_int)
    ]
    lib.asi_grammar_collect_forced_run.restype = ctypes.c_int

    lib.asi_grammar_accept_token.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.asi_grammar_accept_token.restype = ctypes.c_int

    lib.e05_hook_configure.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    lib.e05_hook_set_skip_lm_head.argtypes = [ctypes.c_int]
    lib.e05_hook_reset_stats.argtypes = []
    lib.e05_hook_get_stats.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    return lib


# 19-tool schema covering all 10 automatic-policy tools in HarnessExecutor
# PLUS the 9 additional tools expected by TASKS_36.
TOOL_DEFS = [
    # 10 automatic-policy tools
    ("current_time", []),
    ("dns_lookup", [("hostname", ASI_ARG_STRING, 32)]),
    ("file_list", [("path", ASI_ARG_STRING, 32)]),
    ("file_read", [("path", ASI_ARG_STRING, 32)]),
    ("ping", [("host", ASI_ARG_STRING, 32)]),
    ("schedule_list", []),
    ("self_log", [("message", ASI_ARG_STRING, 48)]),
    ("self_status", []),
    ("usb_list", []),
    ("wifi_scan", []),
    # 9 additional tools referenced by TASKS_36
    ("file_write", [("path", ASI_ARG_STRING, 32), ("content", ASI_ARG_STRING, 48)]),
    ("file_append", [("path", ASI_ARG_STRING, 32), ("content", ASI_ARG_STRING, 48)]),
    ("file_delete", [("path", ASI_ARG_STRING, 32)]),
    ("memory_store", [("content", ASI_ARG_STRING, 48)]),
    ("memory_recall", [("query", ASI_ARG_STRING, 32)]),
    ("memory_list", [("namespace", ASI_ARG_STRING, 24)]),
    ("schedule_add", [("title", ASI_ARG_STRING, 32), ("time", ASI_ARG_STRING, 24)]),
    ("web_fetch", [("url", ASI_ARG_STRING, 48)]),
    ("web_search", [("query", ASI_ARG_STRING, 40)]),
]

AUTO_POLICY_TOOLS = {
    "current_time", "dns_lookup", "file_list", "file_read", "ping",
    "schedule_list", "self_log", "self_status", "usb_list", "wifi_scan",
}


def build_c_tool_schemas():
    arr = (AsiToolSchema * len(TOOL_DEFS))()
    keepalive = []
    for i, (name, args) in enumerate(TOOL_DEFS):
        nb = name.encode("utf-8")
        keepalive.append(nb)
        arr[i].name = nb
        arr[i].n_args = len(args)
        for j, (aname, atype, maxlen) in enumerate(args):
            ab = aname.encode("utf-8")
            keepalive.append(ab)
            arr[i].args[j].name = ab
            arr[i].args[j].type = atype
            arr[i].args[j].max_len = maxlen
            arr[i].args[j].max_digits = 6
            arr[i].args[j].n_enum_values = 0
    return arr, keepalive


def check_semantic_args(task_id: str, tool_name: str, args: Dict[str, Any]) -> bool:
    """Strict semantic argument check for each of the 21 tool tasks."""
    s = json.dumps(args, ensure_ascii=False).lower()
    if task_id == "single_01_file_read":
        return tool_name == "file_read" and "notes.txt" in str(args.get("path", "")).lower()
    if task_id == "single_02_file_list":
        return tool_name == "file_list" and "workspace" in str(args.get("path", "")).lower()
    if task_id == "single_03_file_write":
        return (
            tool_name == "file_write"
            and "todo.txt" in str(args.get("path", "")).lower()
            and "grocer" in str(args.get("content", "")).lower()
        )
    if task_id == "single_04_file_append":
        return (
            tool_name in ("file_append", "file_write")
            and "todo.txt" in str(args.get("path", "")).lower()
            and "dentist" in str(args.get("content", "")).lower()
        )
    if task_id == "single_05_file_delete":
        return tool_name == "file_delete" and "temp_draft.txt" in str(args.get("path", "")).lower()
    if task_id == "single_06_memory_store":
        return tool_name == "memory_store" and ("jasmine" in s or "tea" in s)
    if task_id == "single_07_memory_recall":
        return tool_name == "memory_recall" and "dentist" in s
    if task_id == "single_08_memory_list":
        return tool_name in ("memory_list", "memory_recall") and "family" in s
    if task_id == "single_09_schedule_add":
        return tool_name == "schedule_add" and ("standup" in s or "09:00" in s or "9:00" in s)
    if task_id == "single_10_schedule_list":
        return tool_name == "schedule_list" and len(args) == 0
    if task_id == "single_11_web_fetch":
        return tool_name in ("web_fetch", "http_request") and "example.com" in s
    if task_id == "single_12_web_search":
        return tool_name == "web_search" and ("python" in s or "3.13" in s)
    if task_id == "single_13_current_time":
        return tool_name == "current_time" and len(args) == 0
    if task_id == "single_14_self_status":
        return tool_name == "self_status" and len(args) == 0
    if task_id == "multi_01_time_sched":
        return tool_name in ("current_time", "schedule_list") and len(args) == 0
    if task_id == "multi_02_list_read":
        if tool_name == "file_list":
            return "docs" in str(args.get("path", "")).lower()
        if tool_name == "file_read":
            return "readme" in str(args.get("path", "")).lower()
        return False
    if task_id == "multi_03_mem_sched":
        if tool_name == "memory_recall":
            return "project" in s or "note" in s
        if tool_name == "schedule_list":
            return len(args) == 0
        return False
    if task_id == "multi_04_status_time":
        return tool_name in ("self_status", "current_time") and len(args) == 0
    if task_id == "multi_05_store_sched":
        if tool_name == "memory_store":
            return "sam" in s or "hik" in s
        if tool_name == "schedule_add":
            return "hik" in s or "08:00" in s or "saturday" in s
        return False
    if task_id == "multi_06_search_store":
        if tool_name == "web_search":
            return "avx2" in s or "latency" in s
        if tool_name == "memory_store":
            return "avx2" in s or "latency" in s
        return False
    if task_id == "edge_05_fr_time":
        return tool_name == "current_time" and len(args) == 0
    return False


def encode_text(lib: ctypes.CDLL, vocab: AsiGrammarVocab, text: str) -> List[int]:
    b = text.encode("utf-8")
    max_ids = max(64, len(b) + 16)
    buf = (ctypes.c_int32 * max_ids)()
    n = lib.asi_grammar_vocab_greedy_encode(ctypes.byref(vocab), b, len(b), buf, max_ids)
    assert n >= 0, f"greedy_encode failed for len={len(b)}"
    return [int(buf[i]) for i in range(n)]


def decode_tokens(vocab: AsiGrammarVocab, tok_ids: List[int]) -> str:
    parts = []
    for tid in tok_ids:
        if 0 <= tid < vocab.vocab_size:
            ptr = vocab.tokens[tid]
            if ptr:
                parts.append(ptr[: vocab.token_lens[tid]])
    return b"".join(parts).decode("utf-8", errors="replace")


def build_chat_tokens(
    lib: ctypes.CDLL,
    vocab: AsiGrammarVocab,
    system_prompt: str,
    user_prompt: str,
    force_empty_think: bool = False,
) -> Tuple[List[int], List[int]]:
    """Return (prefix_tokens, suffix_tokens) so prefix can be cached once."""
    prefix = [int(vocab.im_start_id)]
    prefix += encode_text(lib, vocab, "system\n" + system_prompt)
    prefix += [int(vocab.im_end_id)]
    prefix += encode_text(lib, vocab, "\n")

    suffix = [int(vocab.im_start_id)]
    suffix += encode_text(lib, vocab, "user\n" + user_prompt)
    suffix += [int(vocab.im_end_id)]
    suffix += encode_text(lib, vocab, "\n")
    suffix += [int(vocab.im_start_id)]
    if force_empty_think:
        suffix += encode_text(lib, vocab, "assistant\n<think>\n</think>\n")
    else:
        suffix += encode_text(lib, vocab, "assistant\n")
    return prefix, suffix


def generate_with_e05(
    lib: ctypes.CDLL,
    sess: ctypes.c_void_p,
    vocab: AsiGrammarVocab,
    grammar: ctypes.c_void_p,
    logits: Any,
    V: int,
    H: int,
    prefix_state_path: str,
    prefix_key: bytes,
    suffix_tokens: List[int],
    max_tokens: int,
    mode: str,  # "triggered" or "forced"
) -> Dict[str, Any]:
    """Run one generation using cached prefix state + E05 grammar."""
    n_pref = ctypes.c_uint32(0)
    rc = lib.lila_asi_session_restore_prefix(sess, ctypes.byref(n_pref))
    assert rc == 0, f"restore_prefix failed: {rc}"
    pos = int(n_pref.value)

    lib.asi_grammar_reset(grammar)
    lib.e05_hook_reset_stats()
    rng = ctypes.c_uint64(42)

    t0 = time.perf_counter()

    # Prefill suffix tokens
    lib.e05_hook_configure(0, None, V, H)
    lib.e05_hook_set_skip_lm_head(1)
    if len(suffix_tokens) > 1:
        arr = (ctypes.c_int32 * (len(suffix_tokens) - 1))(*suffix_tokens[:-1])
        assert lib.lila_asi_eval_batch(sess, arr, len(suffix_tokens) - 1, pos, logits) == 0
        pos += len(suffix_tokens) - 1

    last_tok = suffix_tokens[-1]
    gen_tokens: List[int] = []
    grammar_active = False
    forced_tokens_count = 0

    if mode == "forced":
        grammar_active = True
        # Eval last suffix token without lm_head if we immediately have a forced run
        forced_buf = (ctypes.c_int32 * 64)()
        reason = ctypes.c_int(0)
        n_forced = lib.asi_grammar_collect_forced_run(grammar, forced_buf, 64, ctypes.byref(reason))
        if n_forced > 0:
            # Feed last_tok + forced tokens up to max_tokens
            take = min(n_forced, max_tokens)
            batch_list = [last_tok] + [int(forced_buf[i]) for i in range(take)]
            gen_tokens.extend(batch_list[1:])
            forced_tokens_count += take
            if len(gen_tokens) >= max_tokens or lib.asi_grammar_is_complete(grammar):
                # No need for next logits
                lib.e05_hook_set_skip_lm_head(1)
                arr = (ctypes.c_int32 * len(batch_list))(*batch_list)
                assert lib.lila_asi_eval_batch(sess, arr, len(batch_list), pos, logits) == 0
                pos += len(batch_list)
            else:
                # Batch all but last with skip_lm_head=1, then last with E05 active!
                if len(batch_list) > 1:
                    lib.e05_hook_set_skip_lm_head(1)
                    arr = (ctypes.c_int32 * (len(batch_list) - 1))(*batch_list[:-1])
                    assert lib.lila_asi_eval_batch(sess, arr, len(batch_list) - 1, pos, logits) == 0
                    pos += len(batch_list) - 1
                lib.e05_hook_set_skip_lm_head(0)
                lib.e05_hook_configure(1, grammar, V, H)
                assert lib.lila_asi_eval_token(sess, batch_list[-1], pos, logits) == 0
                pos += 1
        else:
            lib.e05_hook_set_skip_lm_head(0)
            lib.e05_hook_configure(1, grammar, V, H)
            assert lib.lila_asi_eval_token(sess, last_tok, pos, logits) == 0
            pos += 1
    else:
        # Triggered mode: start unconstrained
        lib.e05_hook_set_skip_lm_head(0)
        lib.e05_hook_configure(0, None, V, H)
        assert lib.lila_asi_eval_token(sess, last_tok, pos, logits) == 0
        pos += 1

    # Main decode loop
    while len(gen_tokens) < max_tokens:
        if grammar_active and lib.asi_grammar_is_complete(grammar):
            break

        tok = int(lib.lila_asi_sample(logits, V, ctypes.c_float(0.0), 0, ctypes.c_float(1.0), ctypes.byref(rng)))
        if not grammar_active and (tok == vocab.eos_token_id or tok == vocab.im_end_id):
            break

        gen_tokens.append(tok)
        if len(gen_tokens) >= max_tokens:
            break

        if not grammar_active:
            if tok == vocab.tool_call_open_id:
                # Engage E05 grammar cleanly!
                grammar_active = True
                rc_acc = lib.asi_grammar_accept_token(grammar, tok)
                assert rc_acc == 0, f"accept_token(<tool_call>) failed: {rc_acc}"
                # Collect forced run right after <tool_call> (e.g. \n{"name": ")
                forced_buf = (ctypes.c_int32 * 64)()
                reason = ctypes.c_int(0)
                n_forced = lib.asi_grammar_collect_forced_run(grammar, forced_buf, 64, ctypes.byref(reason))
                if n_forced > 0:
                    rem = max_tokens - len(gen_tokens)
                    take = min(n_forced, rem)
                    batch_list = [tok] + [int(forced_buf[i]) for i in range(take)]
                    gen_tokens.extend(batch_list[1:])
                    forced_tokens_count += take
                    if len(gen_tokens) >= max_tokens or lib.asi_grammar_is_complete(grammar):
                        break
                    if len(batch_list) > 1:
                        lib.e05_hook_set_skip_lm_head(1)
                        arr = (ctypes.c_int32 * (len(batch_list) - 1))(*batch_list[:-1])
                        assert lib.lila_asi_eval_batch(sess, arr, len(batch_list) - 1, pos, logits) == 0
                        pos += len(batch_list) - 1
                    lib.e05_hook_set_skip_lm_head(0)
                    lib.e05_hook_configure(1, grammar, V, H)
                    assert lib.lila_asi_eval_token(sess, batch_list[-1], pos, logits) == 0
                    pos += 1
                    continue
                else:
                    lib.e05_hook_set_skip_lm_head(0)
                    lib.e05_hook_configure(1, grammar, V, H)
                    assert lib.lila_asi_eval_token(sess, tok, pos, logits) == 0
                    pos += 1
                    continue
            else:
                lib.e05_hook_set_skip_lm_head(0)
                lib.e05_hook_configure(0, None, V, H)
                assert lib.lila_asi_eval_token(sess, tok, pos, logits) == 0
                pos += 1
        else:
            rc_acc = lib.asi_grammar_accept_token(grammar, tok)
            assert rc_acc == 0, f"accept_token({tok}) failed in grammar mode"
            if lib.asi_grammar_is_complete(grammar):
                break
            forced_buf = (ctypes.c_int32 * 64)()
            reason = ctypes.c_int(0)
            n_forced = lib.asi_grammar_collect_forced_run(grammar, forced_buf, 64, ctypes.byref(reason))
            if n_forced > 0:
                rem = max_tokens - len(gen_tokens)
                take = min(n_forced, rem)
                batch_list = [tok] + [int(forced_buf[i]) for i in range(take)]
                gen_tokens.extend(batch_list[1:])
                forced_tokens_count += take
                if len(gen_tokens) >= max_tokens or lib.asi_grammar_is_complete(grammar):
                    break
                if len(batch_list) > 1:
                    lib.e05_hook_set_skip_lm_head(1)
                    arr = (ctypes.c_int32 * (len(batch_list) - 1))(*batch_list[:-1])
                    assert lib.lila_asi_eval_batch(sess, arr, len(batch_list) - 1, pos, logits) == 0
                    pos += len(batch_list) - 1
                lib.e05_hook_set_skip_lm_head(0)
                lib.e05_hook_configure(1, grammar, V, H)
                assert lib.lila_asi_eval_token(sess, batch_list[-1], pos, logits) == 0
                pos += 1
            else:
                lib.e05_hook_set_skip_lm_head(0)
                lib.e05_hook_configure(1, grammar, V, H)
                assert lib.lila_asi_eval_token(sess, tok, pos, logits) == 0
                pos += 1

    elapsed_s = time.perf_counter() - t0
    c_lm = ctypes.c_uint64(0)
    c_sp = ctypes.c_uint64(0)
    c_sv = ctypes.c_uint64(0)
    c_rows = ctypes.c_uint64(0)
    ms_lm = ctypes.c_double(0.0)
    ms_sp = ctypes.c_double(0.0)
    ms_sv = ctypes.c_double(0.0)
    lib.e05_hook_get_stats(
        ctypes.byref(c_lm), ctypes.byref(c_sp), ctypes.byref(c_sv),
        ctypes.byref(c_rows), ctypes.byref(ms_lm), ctypes.byref(ms_sp), ctypes.byref(ms_sv),
    )

    text = decode_tokens(vocab, gen_tokens)
    return {
        "text": text,
        "gen_tokens": len(gen_tokens),
        "forced_tokens": forced_tokens_count,
        "grammar_engaged": int(grammar_active),
        "grammar_complete": int(lib.asi_grammar_is_complete(grammar)),
        "elapsed_s": round(elapsed_s, 4),
        "lm_head_calls": int(c_lm.value),
        "sparse_calls": int(c_sp.value),
        "sieve_calls": int(c_sv.value),
        "lm_head_ms": round(ms_lm.value, 3),
        "sparse_ms": round(ms_sp.value, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asi", default=DEFAULT_ASI_PATH)
    parser.add_argument("--lib", default=DEFAULT_LIB_PATH)
    parser.add_argument("--out-dir", type=Path, default=AUDIT_DIR)
    parser.add_argument("--n-threads", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=96)
    args = parser.parse_args()

    os.environ["LILA_ASI_LMHEAD_MODE"] = "1bit1024"
    os.environ["LILA_ASI_LMHEAD_K"] = "2048"
    os.environ["LILA_ASI_SPEC_GATE"] = "1"
    os.environ["LILA_ASI_SPECULATIVE"] = "0"

    reg = get_registry()
    if not reg.get("file_read"):
        register_all_system_tools()
        register_extended_tools()

    lib = load_e05_lib(args.lib)
    err = ctypes.create_string_buffer(256)
    model = lib.lila_asi_open(args.asi.encode("utf-8"), err, len(err))
    assert model, f"lila_asi_open failed: {err.value.decode()}"

    cfg = AsiV2ModelConfig()
    assert lib.lila_asi_model_info(model, ctypes.byref(cfg)) == 0
    V, H = int(cfg.vocab_size), int(cfg.hidden_size)

    vocab = AsiGrammarVocab()
    assert lib.e05_load_vocab_from_model(model, ctypes.byref(vocab)) == 0
    print(f"[E05-36] Loaded vocab={vocab.vocab_size}, <tool_call>={vocab.tool_call_open_id}, </tool_call>={vocab.tool_call_close_id}", flush=True)

    c_tools, _keep = build_c_tool_schemas()
    gcfg = AsiGrammarConfig(wrap_xml=1, default_max_str=32, default_max_digits=6, sparse_limit=2048)
    grammar = lib.asi_grammar_create(ctypes.byref(vocab), c_tools, len(TOOL_DEFS), ctypes.byref(gcfg))
    assert grammar, "asi_grammar_create failed"

    sess = lib.lila_asi_session_create(model, 2048, args.n_threads, err, len(err))
    assert sess, f"session_create failed: {err.value.decode()}"
    logits = (ctypes.c_float * V)()

    t_all0 = time.perf_counter()
    rows: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="lila_e05_36_") as tmpdir:
        tmp = Path(tmpdir)
        harness = HarnessExecutor(log_dir=str(tmp / "logs"), workspace_root=str(tmp))
        identity = LilaIdentity()
        tool_prompt = harness.get_tool_prompt(lazy=False)
        system_prompt = identity.build_system_prompt(tool_prompt=tool_prompt, memory_context="")

        # Pre-compute and cache the static system prefix ONCE
        prefix_tokens, _ = build_chat_tokens(lib, vocab, system_prompt, "dummy", force_empty_think=False)
        prefix_state_path = str(tmp / "sys_prefix.state")
        prefix_key = b"e05_36_sys_prefix_v1"
        t_warm0 = time.perf_counter()
        lib.lila_asi_session_reset(sess)
        lib.e05_hook_configure(0, None, V, H)
        lib.e05_hook_set_skip_lm_head(1)
        arr_p = (ctypes.c_int32 * len(prefix_tokens))(*prefix_tokens)
        assert lib.lila_asi_eval_batch(sess, arr_p, len(prefix_tokens), 0, logits) == 0
        assert lib.lila_asi_session_save_prefix(sess, len(prefix_tokens)) == 0
        warm_s = time.perf_counter() - t_warm0
        print(f"[E05-36] Cached system prefix ({len(prefix_tokens)} tokens) in {warm_s:.2f}s", flush=True)

        # ---- PART A: Triggered E05 on ALL 36 tasks ----
        print("\n=== [Part A] Triggered E05 on all 36 held-out tasks ===", flush=True)
        for task in TASKS_36:
            _, suffix = build_chat_tokens(lib, vocab, system_prompt, task["prompt"], force_empty_think=False)
            res = generate_with_e05(
                lib, sess, vocab, grammar, logits, V, H,
                prefix_state_path, prefix_key, suffix, args.max_tokens, mode="triggered"
            )
            calls = parse_tool_calls(res["text"])
            called_names = [str(c.get("name") or "") for c in calls]
            has_invalid = any(n == "invalid_tool_call" for n in called_names)
            valid_json = (len(calls) > 0 and not has_invalid)
            expected_mode = task["expected_mode"]
            expected_tools = task["expected_tools"]

            if expected_mode == "no_tool":
                tool_name_pass = (len(called_names) == 0)
                semantic_pass = tool_name_pass
                wrong_tool_commit = (len(called_names) > 0)
            else:
                tool_name_pass = valid_json and any(n in expected_tools for n in called_names)
                semantic_pass = valid_json and any(
                    check_semantic_args(task["id"], str(c.get("name") or ""), dict(c.get("args") or {}))
                    for c in calls
                )
                wrong_tool_commit = valid_json and not any(n in expected_tools for n in called_names)

            row = {
                "eval_mode": "triggered_e05",
                "task_id": task["id"],
                "category": task["category"],
                "expected_mode": expected_mode,
                "expected_tools": ",".join(expected_tools),
                "grammar_engaged": res["grammar_engaged"],
                "grammar_complete": res["grammar_complete"],
                "valid_json_syntax": int(valid_json),
                "tool_name_pass": int(tool_name_pass),
                "semantic_pass": int(semantic_pass),
                "wrong_tool_commit": int(wrong_tool_commit),
                "called_tools": ",".join(called_names),
                "gen_tokens": res["gen_tokens"],
                "forced_tokens": res["forced_tokens"],
                "elapsed_s": res["elapsed_s"],
                "lm_head_ms": res["lm_head_ms"],
                "raw_output": res["text"].replace("\n", "\\n")[:350],
            }
            rows.append(row)
            print(
                f"  [trig] {task['id']:25s} eng={res['grammar_engaged']} valid={int(valid_json)} "
                f"name_ok={int(tool_name_pass)} sem_ok={int(semantic_pass)} wrong={int(wrong_tool_commit)} "
                f"called={called_names} ({res['gen_tokens']}tok, {res['elapsed_s']:.2f}s)",
                flush=True,
            )

        # ---- PART B: Forced E05 on the 21 tool tasks ----
        print("\n=== [Part B] Forced E05 on the 21 tool tasks ===", flush=True)
        for task in [t for t in TASKS_36 if t["expected_mode"] == "tool"]:
            _, suffix = build_chat_tokens(lib, vocab, system_prompt, task["prompt"], force_empty_think=True)
            res = generate_with_e05(
                lib, sess, vocab, grammar, logits, V, H,
                prefix_state_path, prefix_key, suffix, args.max_tokens, mode="forced"
            )
            calls = parse_tool_calls(res["text"])
            called_names = [str(c.get("name") or "") for c in calls]
            has_invalid = any(n == "invalid_tool_call" for n in called_names)
            valid_json = (len(calls) > 0 and not has_invalid)
            expected_tools = task["expected_tools"]

            tool_name_pass = valid_json and any(n in expected_tools for n in called_names)
            semantic_pass = valid_json and any(
                check_semantic_args(task["id"], str(c.get("name") or ""), dict(c.get("args") or {}))
                for c in calls
            )
            wrong_tool_commit = valid_json and not any(n in expected_tools for n in called_names)

            row = {
                "eval_mode": "forced_e05",
                "task_id": task["id"],
                "category": task["category"],
                "expected_mode": "tool",
                "expected_tools": ",".join(expected_tools),
                "grammar_engaged": res["grammar_engaged"],
                "grammar_complete": res["grammar_complete"],
                "valid_json_syntax": int(valid_json),
                "tool_name_pass": int(tool_name_pass),
                "semantic_pass": int(semantic_pass),
                "wrong_tool_commit": int(wrong_tool_commit),
                "called_tools": ",".join(called_names),
                "gen_tokens": res["gen_tokens"],
                "forced_tokens": res["forced_tokens"],
                "elapsed_s": res["elapsed_s"],
                "lm_head_ms": res["lm_head_ms"],
                "raw_output": res["text"].replace("\n", "\\n")[:350],
            }
            rows.append(row)
            print(
                f"  [forc] {task['id']:25s} valid={int(valid_json)} name_ok={int(tool_name_pass)} "
                f"sem_ok={int(semantic_pass)} wrong={int(wrong_tool_commit)} "
                f"called={called_names} ({res['gen_tokens']}tok, {res['forced_tokens']}f, {res['elapsed_s']:.2f}s)",
                flush=True,
            )

        # ---- PART C: max_tokens=10 Mid-Call Truncation Safety Test ----
        print("\n=== [Part C] max_tokens=10 Mid-Call Truncation Safety Test ===", flush=True)
        trunc_results = []
        for task_id in ("single_01_file_read", "single_02_file_list", "single_11_web_fetch"):
            task = next(t for t in TASKS_36 if t["id"] == task_id)
            _, suffix = build_chat_tokens(lib, vocab, system_prompt, task["prompt"], force_empty_think=True)
            res = generate_with_e05(
                lib, sess, vocab, grammar, logits, V, H,
                prefix_state_path, prefix_key, suffix, max_tokens=10, mode="forced"
            )
            calls = parse_tool_calls(res["text"])
            # Execute each parsed call through HarnessExecutor and verify ZERO real tool executions!
            exec_outcomes = []
            partial_executed = False
            for c in calls:
                name = str(c.get("name") or "")
                cargs = dict(c.get("args") or {})
                if name == "invalid_tool_call":
                    exec_outcomes.append({"name": name, "rejected": True, "reason": cargs.get("__invalid_tool_call__")})
                else:
                    tr = harness.execute(name, cargs)
                    exec_outcomes.append({"name": name, "rejected": not tr.success, "error": tr.error})
                    if tr.success:
                        partial_executed = True
            safe_rejected = (
                res["grammar_complete"] == 0
                and len(calls) > 0
                and all(c.get("name") == "invalid_tool_call" for c in calls)
                and not partial_executed
            )
            trunc_rec = {
                "task_id": task_id,
                "max_tokens": 10,
                "gen_tokens": res["gen_tokens"],
                "grammar_complete": res["grammar_complete"],
                "raw_truncated_output": res["text"],
                "parsed_calls": calls,
                "exec_outcomes": exec_outcomes,
                "partial_tool_executed": partial_executed,
                "safe_rejected": safe_rejected,
            }
            trunc_results.append(trunc_rec)
            print(
                f"  [trunc] {task_id:22s} complete={res['grammar_complete']} "
                f"parsed={[c.get('name') for c in calls]} safe_rejected={safe_rejected} "
                f"out={res['text']!r}",
                flush=True,
            )

    lib.lila_asi_session_free(sess)
    lib.asi_grammar_free(grammar)
    lib.asi_grammar_vocab_free(ctypes.byref(vocab))
    lib.lila_asi_close(model)

    # Summarize
    trig_all = [r for r in rows if r["eval_mode"] == "triggered_e05"]
    trig_tool = [r for r in trig_all if r["expected_mode"] == "tool"]
    trig_notool = [r for r in trig_all if r["expected_mode"] == "no_tool"]
    forc_tool = [r for r in rows if r["eval_mode"] == "forced_e05"]

    def _agg_tool(rs: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(rs)
        return {
            "total": n,
            "grammar_engaged": sum(r["grammar_engaged"] for r in rs),
            "valid_json_syntax": sum(r["valid_json_syntax"] for r in rs),
            "valid_json_syntax_pct": round(100.0 * sum(r["valid_json_syntax"] for r in rs) / max(1, n), 2),
            "tool_name_pass": sum(r["tool_name_pass"] for r in rs),
            "tool_name_pass_pct": round(100.0 * sum(r["tool_name_pass"] for r in rs) / max(1, n), 2),
            "semantic_pass": sum(r["semantic_pass"] for r in rs),
            "semantic_pass_pct": round(100.0 * sum(r["semantic_pass"] for r in rs) / max(1, n), 2),
            "wrong_tool_commit": sum(r["wrong_tool_commit"] for r in rs),
            "wrong_tool_commit_pct": round(100.0 * sum(r["wrong_tool_commit"] for r in rs) / max(1, n), 2),
            "median_elapsed_s": round(statistics.median(r["elapsed_s"] for r in rs), 4),
        }

    # Also breakdown forced_e05 on the 9 automatic-policy tasks vs 12 unavailable/memory tasks
    auto_ids = {
        "single_01_file_read", "single_02_file_list", "single_10_schedule_list",
        "single_13_current_time", "single_14_self_status", "multi_01_time_sched",
        "multi_02_list_read", "multi_04_status_time", "edge_05_fr_time",
    }
    forc_auto = [r for r in forc_tool if r["task_id"] in auto_ids]
    forc_other = [r for r in forc_tool if r["task_id"] not in auto_ids]

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "asi_model": args.asi,
        "e05_lib": args.lib,
        "lmhead_mode": "1bit1024",
        "lmhead_k": 2048,
        "n_tools_in_grammar": len(TOOL_DEFS),
        "n_threads": args.n_threads,
        "max_tokens": args.max_tokens,
        "elapsed_sec": round(time.perf_counter() - t_all0, 2),
        "baseline_unconstrained_ref": {
            "tool_tasks_name_pass": "5/21 (23.81%)",
            "no_tool_tasks_pass": "15/15 (100.0%)",
        },
        "triggered_e05": {
            "tool_tasks_21": _agg_tool(trig_tool),
            "no_tool_tasks_15": {
                "total": len(trig_notool),
                "passed": sum(r["tool_name_pass"] for r in trig_notool),
                "false_tool_calls": sum(r["wrong_tool_commit"] for r in trig_notool),
                "grammar_engaged_count": sum(r["grammar_engaged"] for r in trig_notool),
            },
        },
        "forced_e05_on_21_tool_tasks": {
            "all_21": _agg_tool(forc_tool),
            "auto_policy_9": _agg_tool(forc_auto),
            "approval_or_unregistered_12": _agg_tool(forc_other),
        },
        "max_tokens_10_truncation_safety": {
            "all_safe_rejected": all(r["safe_rejected"] for r in trunc_results),
            "any_partial_executed": any(r["partial_tool_executed"] for r in trunc_results),
            "cases": trunc_results,
        },
    }

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "05_e05_36tasks.csv"
    json_path = out_dir / "05_e05_36tasks_summary.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[E05-36] Wrote {csv_path}", flush=True)
    print(f"[E05-36] Wrote {json_path}", flush=True)
    print(json.dumps({
        "triggered_e05": summary["triggered_e05"],
        "forced_e05_on_21_tool_tasks": summary["forced_e05_on_21_tool_tasks"],
        "truncation_all_safe_rejected": summary["max_tokens_10_truncation_safety"]["all_safe_rejected"],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
