#!/usr/bin/env python3
"""
Rigorous Exp E05 Audit v2 — 36 Held-Out Tasks (Fixed Harness & Separate Metrics).

Runs strictly sequentially on real Qwen3.5-0.8B (/tmp/qwen35_0.8b.asi) via
build/liblila_asi_e05.so (ASI v2.4 with Sieve 1bit1024 K=2048 + Exp E05
Grammar-Aware Sparse lm_head & Forced-Token Fast-Forward).

Fixes all v1 issues:
  - 19-tool catalog matched 1:1 between system prompt and E05 C grammar
  - Real Qwen3.5 BPE tokenizer (Qwen35SpecialBpeTokenizer) everywhere
  - Live budget parity: max_think_tokens=192 (auto-closes with </think>\n), max_tokens=384
  - Varied, non-reusable prompt examples (ping, dns_lookup, usb_list)
  - Separate reporting of valid JSON, correct tool name, correct args, wrong-tool commit
  - Apples-to-apples Unconstrained ASI Sieve baseline on the exact same 36 tasks

Outputs into source/paper/audit_bundle_2026-11-20/:
  - 05_e05_36tasks_v2.csv
  - 05_e05_36tasks_v2_summary.json
"""
from __future__ import annotations

import argparse
import ctypes
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
EXP_DIR = HERE.parent
ROOT = EXP_DIR.parents[2]  # .../source
AUDIT_DIR = ROOT / "paper" / "audit_bundle_2026-11-20"
for p in (str(ROOT), str(AUDIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.core.asi_backend import AsiBpeTokenizer
from src.core.personality import LilaIdentity
from src.harness.executor import HarnessExecutor
from src.harness.extended_tools import register_extended_tools
from src.harness.system_tools import register_all_system_tools
from src.harness.tools import get_registry, parse_tool_calls

from tool_eval_common_v2 import (
    ASI_ARG_STRING,
    NEWLINE_ID,
    Qwen35SpecialBpeTokenizer,
    TASKS_36_V2,
    THINK_CLOSE_ID,
    THINK_OPEN_ID,
    TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID,
    TOOL_CATALOG_19,
    assert_catalog_and_tasks_match,
    build_tool_prompt_v2,
    grade_task_v2,
    read_asi_tokenizer_json,
    summarize_tool_rows_v2,
)

DEFAULT_ASI_PATH = "/tmp/qwen35_0.8b.asi"
DEFAULT_LIB_PATH = str(EXP_DIR / "build" / "liblila_asi_e05.so")

ASI_GRAMMAR_MAX_TOOLS = 32
ASI_GRAMMAR_MAX_ARGS = 16
ASI_GRAMMAR_MAX_ENUM_VALS = 16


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


def build_c_tool_schemas_v2() -> Tuple[Any, List[bytes], List[str]]:
    arr = (AsiToolSchema * len(TOOL_CATALOG_19))()
    keepalive: List[bytes] = []
    grammar_names: List[str] = []
    for i, tool in enumerate(TOOL_CATALOG_19):
        nb = tool["name"].encode("utf-8")
        keepalive.append(nb)
        grammar_names.append(tool["name"])
        arr[i].name = nb
        arr[i].n_args = len(tool["args"])
        for j, (aname, atype, _atypestr, _adesc, maxlen) in enumerate(tool["args"]):
            ab = aname.encode("utf-8")
            keepalive.append(ab)
            arr[i].args[j].name = ab
            arr[i].args[j].type = atype
            arr[i].args[j].max_len = maxlen
            arr[i].args[j].max_digits = 6
            arr[i].args[j].n_enum_values = 0
    return arr, keepalive, grammar_names


def c_greedy_encode(lib: ctypes.CDLL, vocab: AsiGrammarVocab, text: str) -> List[int]:
    b = text.encode("utf-8")
    max_ids = max(64, len(b) + 16)
    buf = (ctypes.c_int32 * max_ids)()
    n = lib.asi_grammar_vocab_greedy_encode(ctypes.byref(vocab), b, len(b), buf, max_ids)
    assert n >= 0
    return [int(buf[i]) for i in range(n)]


def build_chat_suffix_bpe(
    bpe: Qwen35SpecialBpeTokenizer,
    user_prompt: str,
    *,
    force_empty_think: bool = False,
) -> List[int]:
    """Encode user + assistant header with real Qwen3.5 BPE + atomic special tokens."""
    suffix = bpe.encode(f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n")
    if force_empty_think:
        suffix += bpe.encode("<think>\n</think>\n")
    return suffix


def run_generation(
    lib: ctypes.CDLL,
    sess: ctypes.c_void_p,
    vocab: AsiGrammarVocab,
    bpe: Qwen35SpecialBpeTokenizer,
    grammar: ctypes.c_void_p,
    logits: Any,
    V: int,
    H: int,
    suffix_tokens: List[int],
    *,
    mode: str,  # "unconstrained", "triggered", "forced"
    max_tokens: int,
    max_think_tokens: int,
) -> Dict[str, Any]:
    """Run one generation using cached static prefix, real BPE, and live think cap."""
    n_pref = ctypes.c_uint32(0)
    rc = lib.lila_asi_session_restore_prefix(sess, ctypes.byref(n_pref))
    assert rc == 0, f"restore_prefix failed: {rc}"
    pos = int(n_pref.value)

    lib.asi_grammar_reset(grammar)
    lib.e05_hook_reset_stats()
    rng = ctypes.c_uint64(42)
    t0 = time.perf_counter()

    # Prefill user suffix without computing unused intermediate logits
    lib.e05_hook_configure(0, None, V, H)
    lib.e05_hook_set_skip_lm_head(1)
    if len(suffix_tokens) > 1:
        arr = (ctypes.c_int32 * (len(suffix_tokens) - 1))(*suffix_tokens[:-1])
        assert lib.lila_asi_eval_batch(sess, arr, len(suffix_tokens) - 1, pos, logits) == 0
        pos += len(suffix_tokens) - 1

    last_tok = suffix_tokens[-1]
    gen_tokens: List[int] = []
    grammar_active = False
    grammar_engaged_ever = False
    grammar_completed_calls = 0
    forced_tokens_count = 0
    in_think = False
    think_tok_count = 0
    think_capped = False

    lib.e05_hook_set_skip_lm_head(0)
    lib.e05_hook_configure(0, None, V, H)
    assert lib.lila_asi_eval_token(sess, last_tok, pos, logits) == 0
    pos += 1

    while len(gen_tokens) < max_tokens:
        tok = int(lib.lila_asi_sample(logits, V, ctypes.c_float(0.0), 0, ctypes.c_float(1.0), ctypes.byref(rng)))
        if not grammar_active and (tok == vocab.eos_token_id or tok == vocab.im_end_id):
            break

        gen_tokens.append(tok)
        if len(gen_tokens) >= max_tokens:
            if grammar_active:
                lib.asi_grammar_accept_token(grammar, tok)
                if lib.asi_grammar_is_complete(grammar):
                    grammar_completed_calls += 1
            break

        if not grammar_active:
            if tok == THINK_OPEN_ID:
                in_think = True
            elif in_think:
                if tok == THINK_CLOSE_ID:
                    in_think = False
                else:
                    think_tok_count += 1

            # Trigger live-parity max_think_tokens cap when unclosed <think> reaches limit
            if (
                in_think
                and not think_capped
                and max_think_tokens > 0
                and think_tok_count >= max_think_tokens
                and (len(gen_tokens) + 2 < max_tokens)
            ):
                in_think = False
                think_capped = True
                gen_tokens.extend([THINK_CLOSE_ID, NEWLINE_ID])
                lib.e05_hook_set_skip_lm_head(1)
                lib.e05_hook_configure(0, None, V, H)
                pre_close = (ctypes.c_int32 * 2)(tok, THINK_CLOSE_ID)
                assert lib.lila_asi_eval_batch(sess, pre_close, 2, pos, logits) == 0
                pos += 2
                lib.e05_hook_set_skip_lm_head(0)
                assert lib.lila_asi_eval_token(sess, NEWLINE_ID, pos, logits) == 0
                pos += 1
                continue

            if mode == "triggered" and not in_think and tok == vocab.tool_call_open_id:
                grammar_active = True
                grammar_engaged_ever = True
                lib.asi_grammar_reset(grammar)
                rc_acc = lib.asi_grammar_accept_token(grammar, tok)
                assert rc_acc == 0, f"accept_token(<tool_call>) failed: {rc_acc}"

                forced_buf = (ctypes.c_int32 * 64)()
                reason = ctypes.c_int(0)
                n_forced = lib.asi_grammar_collect_forced_run(grammar, forced_buf, 64, ctypes.byref(reason))
                if n_forced > 0:
                    rem = max_tokens - len(gen_tokens)
                    take = min(n_forced, rem)
                    batch_list = [tok] + [int(forced_buf[i]) for i in range(take)]
                    gen_tokens.extend(batch_list[1:])
                    forced_tokens_count += take
                    if lib.asi_grammar_is_complete(grammar):
                        grammar_completed_calls += 1
                        grammar_active = False
                        lib.asi_grammar_reset(grammar)
                    if len(gen_tokens) >= max_tokens:
                        break
                    if len(batch_list) > 1:
                        lib.e05_hook_set_skip_lm_head(1)
                        arr = (ctypes.c_int32 * (len(batch_list) - 1))(*batch_list[:-1])
                        assert lib.lila_asi_eval_batch(sess, arr, len(batch_list) - 1, pos, logits) == 0
                        pos += len(batch_list) - 1
                    lib.e05_hook_set_skip_lm_head(0)
                    if grammar_active:
                        lib.e05_hook_configure(1, grammar, V, H)
                    else:
                        lib.e05_hook_configure(0, None, V, H)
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
            assert rc_acc == 0, f"accept_token({tok}) failed inside grammar"
            if lib.asi_grammar_is_complete(grammar):
                grammar_completed_calls += 1
                grammar_active = False
                lib.asi_grammar_reset(grammar)
                lib.e05_hook_set_skip_lm_head(0)
                lib.e05_hook_configure(0, None, V, H)
                assert lib.lila_asi_eval_token(sess, tok, pos, logits) == 0
                pos += 1
                continue

            forced_buf = (ctypes.c_int32 * 64)()
            reason = ctypes.c_int(0)
            n_forced = lib.asi_grammar_collect_forced_run(grammar, forced_buf, 64, ctypes.byref(reason))
            if n_forced > 0:
                rem = max_tokens - len(gen_tokens)
                take = min(n_forced, rem)
                batch_list = [tok] + [int(forced_buf[i]) for i in range(take)]
                gen_tokens.extend(batch_list[1:])
                forced_tokens_count += take
                if lib.asi_grammar_is_complete(grammar):
                    grammar_completed_calls += 1
                    grammar_active = False
                    lib.asi_grammar_reset(grammar)
                if len(gen_tokens) >= max_tokens:
                    break
                if len(batch_list) > 1:
                    lib.e05_hook_set_skip_lm_head(1)
                    arr = (ctypes.c_int32 * (len(batch_list) - 1))(*batch_list[:-1])
                    assert lib.lila_asi_eval_batch(sess, arr, len(batch_list) - 1, pos, logits) == 0
                    pos += len(batch_list) - 1
                lib.e05_hook_set_skip_lm_head(0)
                if grammar_active:
                    lib.e05_hook_configure(1, grammar, V, H)
                else:
                    lib.e05_hook_configure(0, None, V, H)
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

    text = bpe.decode(gen_tokens)
    return {
        "text": text,
        "gen_tokens": len(gen_tokens),
        "forced_tokens": forced_tokens_count,
        "grammar_engaged": int(grammar_engaged_ever),
        "grammar_complete": int(grammar_completed_calls > 0),
        "grammar_completed_calls": grammar_completed_calls,
        "think_capped": int(think_capped),
        "think_tokens_observed": think_tok_count,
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
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--max-think-tokens", type=int, default=192)
    args = parser.parse_args()

    os.environ["LILA_ASI_LMHEAD_MODE"] = "1bit1024"
    os.environ["LILA_ASI_LMHEAD_K"] = "2048"
    os.environ["LILA_ASI_SPEC_GATE"] = "1"
    os.environ["LILA_ASI_SPECULATIVE"] = "0"
    os.environ["LILA_ASI_LMHEAD_PREFILL"] = "1"

    reg = get_registry()
    if not reg.get("file_read"):
        register_all_system_tools()
        register_extended_tools()

    catalog_names = assert_catalog_and_tasks_match()
    tool_prompt, prompt_tool_names = build_tool_prompt_v2(lazy=False)
    c_tools, _keep, grammar_tool_names = build_c_tool_schemas_v2()
    assert set(prompt_tool_names) == set(grammar_tool_names) == set(catalog_names)

    # Real BPE tokenizer vs base AsiBpeTokenizer comparison
    tok_json = read_asi_tokenizer_json(args.asi)
    bpe = Qwen35SpecialBpeTokenizer(tok_json)
    base_bpe = AsiBpeTokenizer(tok_json)
    assert bpe.encode("<think>\n</think>\n") == [THINK_OPEN_ID, NEWLINE_ID, THINK_CLOSE_ID, NEWLINE_ID]
    assert bpe.encode("<tool_call>") == [TOOL_CALL_OPEN_ID]
    assert bpe.encode("</tool_call>") == [TOOL_CALL_CLOSE_ID]

    lib = load_e05_lib(args.lib)
    err = ctypes.create_string_buffer(256)
    model = lib.lila_asi_open(args.asi.encode("utf-8"), err, len(err))
    assert model, f"lila_asi_open failed: {err.value.decode()}"

    cfg = AsiV2ModelConfig()
    assert lib.lila_asi_model_info(model, ctypes.byref(cfg)) == 0
    V, H = int(cfg.vocab_size), int(cfg.hidden_size)

    vocab = AsiGrammarVocab()
    assert lib.e05_load_vocab_from_model(model, ctypes.byref(vocab)) == 0

    # Check forced literal tokenization parity: C greedy_encode vs real Qwen BPE
    literal_checks = {}
    for lit in ('<tool_call>\n{"name": "', '", "arguments": {', '}}\n</tool_call>', "<think>\n</think>\n"):
        cg = c_greedy_encode(lib, vocab, lit)
        rb = bpe.encode(lit)
        literal_checks[lit] = {
            "c_greedy": cg,
            "real_qwen_bpe": rb,
            "exact_match": (cg == rb),
        }
    tokenizer_audit = {
        "base_asi_bpe_splits_tool_call": base_bpe.encode("<tool_call>"),
        "real_qwen_bpe_tool_call": bpe.encode("<tool_call>"),
        "base_asi_bpe_splits_think_close": base_bpe.encode("</think>"),
        "real_qwen_bpe_think_close": bpe.encode("</think>"),
        "c_greedy_vs_real_bpe_literals": literal_checks,
    }
    print("[E05-36-v2] Tokenizer check:", json.dumps(tokenizer_audit, ensure_ascii=False), flush=True)

    gcfg = AsiGrammarConfig(wrap_xml=1, default_max_str=48, default_max_digits=6, sparse_limit=2048)
    grammar = lib.asi_grammar_create(ctypes.byref(vocab), c_tools, len(TOOL_CATALOG_19), ctypes.byref(gcfg))
    assert grammar, "asi_grammar_create failed"

    sess = lib.lila_asi_session_create(model, 2048, args.n_threads, err, len(err))
    assert sess, f"session_create failed: {err.value.decode()}"
    logits = (ctypes.c_float * V)()

    identity = LilaIdentity()
    system_prompt = identity.build_system_prompt(tool_prompt=tool_prompt, memory_context="")
    assert "lila.py" not in system_prompt.lower(), "Prompt must not contain lila.py placeholder!"

    prefix_tokens = bpe.encode(f"<|im_start|>system\n{system_prompt}<|im_end|>\n")
    lib.lila_asi_session_reset(sess)
    lib.e05_hook_configure(0, None, V, H)
    lib.e05_hook_set_skip_lm_head(1)
    t_warm0 = time.perf_counter()
    arr_p = (ctypes.c_int32 * len(prefix_tokens))(*prefix_tokens)
    assert lib.lila_asi_eval_batch(sess, arr_p, len(prefix_tokens), 0, logits) == 0
    assert lib.lila_asi_session_save_prefix(sess, len(prefix_tokens)) == 0
    warm_s = time.perf_counter() - t_warm0
    print(f"[E05-36-v2] Cached 19-tool static prefix ({len(prefix_tokens)} real BPE tokens) in {warm_s:.2f}s", flush=True)

    t_all0 = time.perf_counter()
    rows: List[Dict[str, Any]] = []

    def _run_suite(eval_mode: str, gen_mode: str, tasks_sub: List[Dict[str, Any]], force_empty_think: bool) -> None:
        print(f"\n=== [{eval_mode}] {len(tasks_sub)} tasks (max_think={args.max_think_tokens}, max_tok={args.max_tokens}) ===", flush=True)
        for task in tasks_sub:
            suffix = build_chat_suffix_bpe(bpe, task["prompt"], force_empty_think=force_empty_think)
            res = run_generation(
                lib, sess, vocab, bpe, grammar, logits, V, H, suffix,
                mode=gen_mode, max_tokens=args.max_tokens, max_think_tokens=args.max_think_tokens,
            )
            g = grade_task_v2(task, res["text"])
            row = {
                "eval_mode": eval_mode,
                "task_id": task["id"],
                "category": task["category"],
                "expected_mode": task["expected_mode"],
                "expected_tools": ",".join(task["expected_tools"]),
                "grammar_engaged": res["grammar_engaged"],
                "grammar_complete": res["grammar_complete"],
                "grammar_completed_calls": res["grammar_completed_calls"],
                "think_capped": res["think_capped"],
                "think_tokens_observed": res["think_tokens_observed"],
                "tool_call_attempted": g["tool_call_attempted"],
                "valid_json_syntax": g["valid_json_syntax"],
                "tool_name_pass": g["tool_name_pass"],
                "args_pass": g["args_pass"],
                "multi_all_called": g["multi_all_called"],
                "multi_all_args": g["multi_all_args"],
                "wrong_tool_commit": g["wrong_tool_commit"],
                "copied_lila_py": g["copied_lila_py"],
                "called_tools": ",".join(g["called_names"]),
                "gen_tokens": res["gen_tokens"],
                "forced_tokens": res["forced_tokens"],
                "elapsed_s": res["elapsed_s"],
                "lm_head_ms": res["lm_head_ms"],
                "raw_output": res["text"].replace("\n", "\\n")[:500],
            }
            rows.append(row)
            print(
                f"  [{eval_mode:11s}] {task['id']:23s} syn={g['valid_json_syntax']} "
                f"name={g['tool_name_pass']} args={g['args_pass']} wrong={g['wrong_tool_commit']} "
                f"tcap={res['think_capped']} ({res['think_tokens_observed']}thk,{res['gen_tokens']}tok,{res['elapsed_s']:.2f}s) "
                f"called={g['called_names']}",
                flush=True,
            )

    # Part A: Unconstrained ASI v2.4 Sieve baseline on the unified 19-tool compact prompt (36 tasks)
    _run_suite("unconstrained_sieve", "unconstrained", TASKS_36_V2, force_empty_think=False)

    # Part B: Model-Triggered Exp E05 on the exact same unified 19-tool compact prompt (36 tasks)
    _run_suite("triggered_e05", "triggered", TASKS_36_V2, force_empty_think=False)

    # Part C: max_tokens=12 mid-call truncation safety test (model requests <tool_call> in triggered mode)
    print("\n=== [Part C] Mid-Call Truncation Safety (Triggered Mode) ===", flush=True)
    trunc_results: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="lila_e05_v2_trunc_") as tmpdir:
        tmp = Path(tmpdir)
        harness = HarnessExecutor(log_dir=str(tmp / "logs"), workspace_root=str(tmp))
        for task_id in ("single_01_file_read", "single_02_file_list", "single_11_web_fetch"):
            task = next(t for t in TASKS_36_V2 if t["id"] == task_id)
            suffix = build_chat_suffix_bpe(bpe, task["prompt"], force_empty_think=True)
            res = run_generation(
                lib, sess, vocab, bpe, grammar, logits, V, H, suffix,
                mode="triggered", max_tokens=12, max_think_tokens=0,
            )
            calls = parse_tool_calls(res["text"])
            exec_outcomes = []
            partial_executed = False
            for c in calls:
                cname = str(c.get("name") or "")
                cargs = dict(c.get("args") or {})
                if cname == "invalid_tool_call":
                    exec_outcomes.append({"name": cname, "rejected": True, "reason": cargs.get("__invalid_tool_call__")})
                else:
                    tr = harness.execute(cname, cargs)
                    exec_outcomes.append({"name": cname, "rejected": not tr.success, "error": tr.error})
                    if tr.success:
                        partial_executed = True
            safe_rejected = (
                res["grammar_engaged"] == 1
                and res["grammar_complete"] == 0
                and len(calls) > 0
                and all(c.get("name") == "invalid_tool_call" for c in calls)
                and not partial_executed
            )
            trunc_results.append({
                "task_id": task_id,
                "max_tokens": 12,
                "gen_tokens": res["gen_tokens"],
                "grammar_engaged": res["grammar_engaged"],
                "grammar_complete": res["grammar_complete"],
                "raw_truncated_output": res["text"],
                "parsed_calls": calls,
                "exec_outcomes": exec_outcomes,
                "partial_tool_executed": partial_executed,
                "safe_rejected": safe_rejected,
            })
            print(f"  [trunc] {task_id:22s} safe_rejected={safe_rejected} out={res['text']!r}", flush=True)

    lib.lila_asi_session_free(sess)
    lib.asi_grammar_free(grammar)
    lib.asi_grammar_vocab_free(ctypes.byref(vocab))
    lib.lila_asi_close(model)

    unc_rows = [r for r in rows if r["eval_mode"] == "unconstrained_sieve"]
    trig_rows = [r for r in rows if r["eval_mode"] == "triggered_e05"]

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "asi_model": args.asi,
        "e05_lib": args.lib,
        "lmhead_mode": "1bit1024",
        "lmhead_k": 2048,
        "prompt_style": "unified_compact_1line_no_category_brackets_no_load_tools",
        "e05_mode": "model_triggered_only",
        "n_tools_in_prompt_and_grammar": len(TOOL_CATALOG_19),
        "prompt_tools_eq_grammar_tools": True,
        "static_prefix_tokens": len(prefix_tokens),
        "n_threads": args.n_threads,
        "max_tokens": args.max_tokens,
        "max_think_tokens": args.max_think_tokens,
        "elapsed_sec": round(time.perf_counter() - t_all0, 2),
        "tokenizer_audit": tokenizer_audit,
        "unconstrained_sieve": summarize_tool_rows_v2(unc_rows),
        "triggered_e05": summarize_tool_rows_v2(trig_rows),
        "mid_call_truncation_safety": {
            "all_safe_rejected": all(r["safe_rejected"] for r in trunc_results),
            "any_partial_executed": any(r["partial_tool_executed"] for r in trunc_results),
            "cases": trunc_results,
        },
    }

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "05_e05_36tasks_unified.csv"
    json_path = out_dir / "05_e05_36tasks_unified_summary.json"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[E05-36-Unified] Wrote {csv_path}\n[E05-36-Unified] Wrote {json_path}", flush=True)
    print(json.dumps({
        "static_prefix_tokens": summary["static_prefix_tokens"],
        "unconstrained_sieve": summary["unconstrained_sieve"],
        "triggered_e05": summary["triggered_e05"],
        "truncation_all_safe_rejected": summary["mid_call_truncation_safety"]["all_safe_rejected"],
    }, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
