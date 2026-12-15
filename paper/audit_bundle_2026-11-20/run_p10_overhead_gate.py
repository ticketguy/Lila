#!/usr/bin/env python3
"""
Noise-Robust Interleaved p10 Per-Token Latency Benchmark (2,560 Tokens/Arm)
+ LILA_ASI_DISABLE_E05=1 Kill-Switch Verification
for Unpromoted Integrated Candidate (`liblila_asi_candidate.so`) vs Promoted Baseline (`liblila_asi_promoted_sieve.so`).

Protocol:
  - Stops lila.service cleanly in try/finally (always restarts before exit if it was active).
  - Waits up to 15s for loadavg_1m <= 0.60 before starting.
  - Spawns TWO persistent isolated worker subprocesses (working vs candidate) communicating
    synchronously via stdin/stdout JSON lines (zero dlopen/mmap jitter, zero CPU overlap).
  - Shipped-default env: LILA_ASI_MODE=fast, 1bit1024 K=2048, SPECULATIVE=1, SPEC_GATE=1, E05 asleep.
  - 1 warmup episode (64 tokens) per arm (discarded), followed by 20 paired AB/BA blocks x 128 tokens
    = 2,560 timed eval_token steps per arm (5,120 total).
  - Computes p05/p10/p25/p50/p90/mean across all tokens AND forward-pass-only tokens (>= 5.0 ms),
    plus 10,000-resample bootstrap 95% CIs (both pooled across tokens and paired across 20 AB/BA blocks).
  - Verifies LILA_ASI_DISABLE_E05=1 bypasses E05 at both the C hook level and AsiRuntime level.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = Path(__file__).resolve().parent
WORKING_LIB = ROOT / "engine" / "asi" / "liblila_asi_promoted_sieve.so"
CANDIDATE_LIB = ROOT / "engine" / "asi" / "liblila_asi_candidate.so"
ASI_MODEL = Path("/tmp/qwen35_0.8b.asi")

OUT_CSV = AUDIT_DIR / "07_integrated_p10_overhead.csv"
OUT_JSON = AUDIT_DIR / "07_integrated_p10_overhead.json"
OUT_LOG = AUDIT_DIR / "07_integrated_p10_overhead.log"

PROMPT_TEXT = (
    "<|im_start|>system\n"
    "You are a clear, concise science teacher.<|im_end|>\n"
    "<|im_start|>user\n"
    "Explain step by step how photosynthesis converts sunlight, water, and carbon dioxide into "
    "glucose and oxygen, and how cellular respiration reverses that process.<|im_end|>\n"
    "<|im_start|>assistant\n"
    "<think>\n\n</think>\n\n"
)

N_CTX = 2048
N_THREADS = 2
N_WARMUP = 64
N_BLOCKS = 20
N_TOKENS_PER_EPISODE = 128
FWD_PASS_THRESHOLD_MS = 5.0

SHIPPED_DEFAULT_ENV = {
    "LILA_ASI_MODE": "fast",
    "LILA_ASI_LMHEAD_MODE": "1bit1024",
    "LILA_ASI_LMHEAD_K": "2048",
    "LILA_ASI_SPECULATIVE": "1",
    "LILA_ASI_SPEC_GATE": "1",
    "LILA_ASI_PROFILE": "0",
    "LILA_ASI_SPEC_STATS": "0",
    "LILA_ASI_VERIFY_STATS": "0",
}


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
        ("enum_values", ctypes.c_char_p * 16),
        ("n_enum_values", ctypes.c_uint32),
    ]


class AsiToolSchema(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("args", AsiToolArgSchema * 16),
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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _bind_asi_core(lib_path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(lib_path)
    lib.lila_asi_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.lila_asi_open.restype = ctypes.c_void_p
    lib.lila_asi_close.argtypes = [ctypes.c_void_p]
    lib.lila_asi_model_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(AsiV2ModelConfig)]
    lib.lila_asi_model_info.restype = ctypes.c_int
    lib.lila_asi_session_create.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.lila_asi_session_create.restype = ctypes.c_void_p
    lib.lila_asi_session_free.argtypes = [ctypes.c_void_p]
    lib.lila_asi_session_reset.argtypes = [ctypes.c_void_p]
    lib.lila_asi_eval_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.lila_asi_eval_batch.restype = ctypes.c_int
    lib.lila_asi_eval_token.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.lila_asi_eval_token.restype = ctypes.c_int
    lib.lila_asi_sample.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.lila_asi_sample.restype = ctypes.c_int32
    return lib


def _service_main_pid() -> int:
    try:
        res = subprocess.run(
            ["systemctl", "--user", "show", "-p", "MainPID", "--value", "lila.service"],
            capture_output=True,
            text=True,
            check=False,
        )
        return int(res.stdout.strip() or "0")
    except Exception:
        return 0


def _read_proc_cpu_jiffies(pid: int) -> Optional[int]:
    if pid <= 0:
        return None
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        rparen = raw.rfind(")")
        if rparen < 0:
            return None
        fields = raw[rparen + 2 :].split()
        # fields[0] is proc field 3 (state); utime=field 14 (idx 11), stime=field 15 (idx 12)
        return int(fields[11]) + int(fields[12])
    except Exception:
        return None


def _measure_service_cpu_pct(pid: int, wall_s: float = 1.0) -> Optional[float]:
    j0 = _read_proc_cpu_jiffies(pid)
    t0 = time.monotonic()
    if j0 is None:
        return None
    time.sleep(wall_s)
    j1 = _read_proc_cpu_jiffies(pid)
    dt = time.monotonic() - t0
    if j1 is None or dt <= 0:
        return None
    clk = os.sysconf("SC_CLK_TCK")
    return ((j1 - j0) / clk / dt) * 100.0


def _service_state() -> str:
    try:
        res = subprocess.run(
            ["systemctl", "--user", "is-active", "lila.service"],
            capture_output=True,
            text=True,
            check=False,
        )
        return res.stdout.strip() or "unknown"
    except FileNotFoundError:
        return "unavailable"


def _read_loadavg() -> Tuple[float, float, float]:
    parts = Path("/proc/loadavg").read_text(encoding="utf-8").split()
    return float(parts[0]), float(parts[1]), float(parts[2])


def _wait_quiet_loadavg(max_wait_s: float = 15.0, target: float = 0.60) -> Tuple[float, float, float]:
    deadline = time.monotonic() + max_wait_s
    la = _read_loadavg()
    while la[0] > target and time.monotonic() < deadline:
        time.sleep(0.5)
        la = _read_loadavg()
    return la


def _encode_prompt_subprocess() -> List[int]:
    """Encode PROMPT_TEXT in a clean short-lived subprocess so the parent holds no ASI libs."""
    sys.path.insert(0, str(ROOT))
    from src.core.asi_backend import AsiRuntime

    rt = AsiRuntime(
        str(ASI_MODEL),
        n_ctx=N_CTX,
        n_threads=1,
        lib_path=str(CANDIDATE_LIB),
    )
    try:
        ids = rt.tokenizer.encode(
            PROMPT_TEXT,
            allow_special=("<|im_start|>", "<|im_end|>", "<think>", "</think>"),
        )
        return [int(x) for x in ids]
    finally:
        rt.close()


def _worker_loop(lib_path: str, model_path: str) -> int:
    """Persistent isolated worker servicing synchronous JSON-line inference episodes."""
    for k, v in SHIPPED_DEFAULT_ENV.items():
        os.environ[k] = v

    lib = _bind_asi_core(lib_path)
    err = ctypes.create_string_buffer(256)
    model = lib.lila_asi_open(model_path.encode("utf-8"), err, 256)
    if not model:
        sys.stdout.write(json.dumps({"ok": False, "error": err.value.decode("utf-8", "replace")}) + "\n")
        sys.stdout.flush()
        return 1

    cfg = AsiV2ModelConfig()
    lib.lila_asi_model_info(model, ctypes.byref(cfg))
    vocab_size = int(cfg.vocab_size)
    sess = lib.lila_asi_session_create(model, N_CTX, N_THREADS, err, 256)
    if not sess:
        lib.lila_asi_close(model)
        sys.stdout.write(json.dumps({"ok": False, "error": err.value.decode("utf-8", "replace")}) + "\n")
        sys.stdout.flush()
        return 1

    logits = (ctypes.c_float * vocab_size)()
    rng = ctypes.c_uint64(0x9E3779B97F4A7C15)

    sys.stdout.write(json.dumps({"ok": True, "pid": os.getpid(), "vocab_size": vocab_size}) + "\n")
    sys.stdout.flush()

    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            req = json.loads(line)
            op = req.get("op")
            if op == "quit":
                sys.stdout.write(json.dumps({"ok": True}) + "\n")
                sys.stdout.flush()
                break

            prompt_ids: List[int] = [int(x) for x in req["prompt_ids"]]
            n_gen = int(req["n_gen"])
            lib.lila_asi_session_reset(sess)

            arr = (ctypes.c_int32 * len(prompt_ids))(*prompt_ids)
            t_pf0 = time.perf_counter_ns()
            rc = lib.lila_asi_eval_batch(sess, arr, len(prompt_ids), 0, logits)
            pf_ns = time.perf_counter_ns() - t_pf0
            if rc != 0:
                raise RuntimeError(f"eval_batch failed rc={rc}")

            rng.value = 0x9E3779B97F4A7C15
            tok = int(lib.lila_asi_sample(logits, vocab_size, 0.0, 0, 0.0, ctypes.byref(rng)))
            pos = len(prompt_ids)
            gen_ids: List[int] = []
            latencies_ns: List[int] = []

            for _ in range(n_gen):
                gen_ids.append(tok)
                t0 = time.perf_counter_ns()
                rc = lib.lila_asi_eval_token(sess, tok, pos, logits)
                dt_ns = time.perf_counter_ns() - t0
                if rc != 0:
                    raise RuntimeError(f"eval_token failed at pos={pos} rc={rc}")
                latencies_ns.append(dt_ns)
                pos += 1
                tok = int(lib.lila_asi_sample(logits, vocab_size, 0.0, 0, 0.0, ctypes.byref(rng)))

            sys.stdout.write(
                json.dumps(
                    {
                        "ok": True,
                        "pid": os.getpid(),
                        "prefill_ns": pf_ns,
                        "generated_ids": gen_ids,
                        "latencies_ns": latencies_ns,
                    }
                )
                + "\n"
            )
            sys.stdout.flush()
    finally:
        lib.lila_asi_session_free(sess)
        lib.lila_asi_close(model)
    return 0


def _run_disable_e05_worker(mode: str) -> Dict[str, Any]:
    """Verify LILA_ASI_DISABLE_E05=1 bypasses E05 at both the C hook level and AsiRuntime level."""
    for k, v in SHIPPED_DEFAULT_ENV.items():
        os.environ[k] = v

    if mode == "python_runtime":
        os.environ["LILA_ASI_DISABLE_E05"] = "1"
        sys.path.insert(0, str(ROOT))
        from src.core.asi_backend import AsiRuntime

        rt = AsiRuntime(str(ASI_MODEL), n_ctx=512, n_threads=N_THREADS, lib_path=str(CANDIDATE_LIB))
        try:
            enabled = rt._ensure_e05_grammar_locked()
            return {
                "ensure_e05_returned": enabled,
                "e05_grammar_is_none": getattr(rt, "_e05_grammar", None) is None,
                "supports_e05": bool(getattr(rt, "_supports_e05", False)),
            }
        finally:
            rt.close()

    # C-level hook bypass check: configure a real E05 grammar with LILA_ASI_DISABLE_E05=1 vs off vs active
    if mode == "c_disabled":
        os.environ["LILA_ASI_DISABLE_E05"] = "1"
    else:
        os.environ.pop("LILA_ASI_DISABLE_E05", None)

    lib = _bind_asi_core(str(CANDIDATE_LIB))
    lib.lila_asi_get_section.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.lila_asi_get_section.restype = ctypes.c_int
    lib.e05_load_vocab_from_model.argtypes = [ctypes.c_void_p, ctypes.POINTER(AsiGrammarVocab)]
    lib.e05_load_vocab_from_model.restype = ctypes.c_int
    lib.asi_grammar_vocab_free.argtypes = [ctypes.POINTER(AsiGrammarVocab)]
    lib.asi_grammar_create.argtypes = [
        ctypes.POINTER(AsiGrammarVocab),
        ctypes.POINTER(AsiToolSchema),
        ctypes.c_uint32,
        ctypes.POINTER(AsiGrammarConfig),
    ]
    lib.asi_grammar_create.restype = ctypes.c_void_p
    lib.asi_grammar_free.argtypes = [ctypes.c_void_p]
    lib.asi_grammar_accept_token.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.asi_grammar_accept_token.restype = ctypes.c_int
    lib.asi_grammar_is_complete.argtypes = [ctypes.c_void_p]
    lib.asi_grammar_is_complete.restype = ctypes.c_int
    lib.e05_hook_configure.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    lib.e05_hook_reset_stats.argtypes = []
    lib.e05_hook_get_stats.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]

    err = ctypes.create_string_buffer(256)
    model = lib.lila_asi_open(str(ASI_MODEL).encode("utf-8"), err, 256)
    assert model, err.value.decode("utf-8", "replace")
    cfg = AsiV2ModelConfig()
    lib.lila_asi_model_info(model, ctypes.byref(cfg))
    vocab_size = int(cfg.vocab_size)
    hidden_size = int(cfg.hidden_size)
    sess = lib.lila_asi_session_create(model, 512, N_THREADS, err, 256)
    assert sess, err.value.decode("utf-8", "replace")

    grammar = None
    vocab = AsiGrammarVocab()
    vocab_loaded = False
    try:
        sys.path.insert(0, str(ROOT))
        from src.core.asi_backend import AsiBpeTokenizer

        sec_ptr = ctypes.c_void_p()
        sec_sz = ctypes.c_size_t()
        assert lib.lila_asi_get_section(model, 0x04, ctypes.byref(sec_ptr), ctypes.byref(sec_sz)) == 0
        tok_json = json.loads(ctypes.string_at(sec_ptr.value, sec_sz.value).decode("utf-8"))
        tokenizer = AsiBpeTokenizer(tok_json)
        prompt_tokens = tokenizer.encode(
            '<|im_start|>system\nYou have get_weather(city). Respond with <tool_call>{"name": "get_weather", "arguments": {"city": "..."}}</tool_call>.<|im_end|>\n'
            "<|im_start|>user\nWhat is the weather in Tokyo?<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
            allow_special=("<|im_start|>", "<|im_end|>", "<think>", "</think>"),
        )
        tool_open_id = int(tokenizer.vocab["<tool_call>"])

        if mode in ("c_disabled", "c_enabled"):
            assert lib.e05_load_vocab_from_model(model, ctypes.byref(vocab)) == 0
            vocab_loaded = True
            tool = AsiToolSchema()
            t_name = b"get_weather"
            a_name = b"city"
            tool.name = t_name
            tool.n_args = 1
            tool.args[0].name = a_name
            tool.args[0].type = 0
            tool.args[0].max_len = 64
            gcfg = AsiGrammarConfig(wrap_xml=1, default_max_str=64, default_max_digits=6, sparse_limit=2048)
            grammar = lib.asi_grammar_create(ctypes.byref(vocab), ctypes.byref(tool), 1, ctypes.byref(gcfg))
            assert grammar
            lib.e05_hook_reset_stats()
            lib.e05_hook_configure(1, grammar, vocab_size, hidden_size)
        else:
            lib.e05_hook_configure(0, None, 0, 0)

        logits = (ctypes.c_float * vocab_size)()
        rng = ctypes.c_uint64(0x9E3779B97F4A7C15)
        arr = (ctypes.c_int32 * len(prompt_tokens))(*prompt_tokens)
        assert lib.lila_asi_eval_batch(sess, arr, len(prompt_tokens), 0, logits) == 0

        # Force <tool_call> as first assistant token so grammar constraint engages when active
        gen_ids: List[int] = [tool_open_id]
        tok = tool_open_id
        pos = len(prompt_tokens)
        for _ in range(16):
            if grammar and not lib.asi_grammar_is_complete(grammar):
                lib.asi_grammar_accept_token(grammar, tok)
            assert lib.lila_asi_eval_token(sess, tok, pos, logits) == 0
            pos += 1
            tok = int(lib.lila_asi_sample(logits, vocab_size, 0.0, 0, 0.0, ctypes.byref(rng)))
            gen_ids.append(tok)

        lm_calls = ctypes.c_uint64(0)
        sp_calls = ctypes.c_uint64(0)
        sv_calls = ctypes.c_uint64(0)
        sp_rows = ctypes.c_uint64(0)
        lib.e05_hook_get_stats(
            ctypes.byref(lm_calls),
            ctypes.byref(sp_calls),
            ctypes.byref(sv_calls),
            ctypes.byref(sp_rows),
            None,
            None,
            None,
        )
        return {
            "mode": mode,
            "generated_ids": gen_ids,
            "lm_head_calls": int(lm_calls.value),
            "sparse_calls": int(sp_calls.value),
            "sieve_calls": int(sv_calls.value),
            "sparse_rows_sum": int(sp_rows.value),
        }
    finally:
        lib.e05_hook_configure(0, None, 0, 0)
        if grammar:
            lib.asi_grammar_free(grammar)
        if vocab_loaded:
            lib.asi_grammar_vocab_free(ctypes.byref(vocab))
        lib.lila_asi_session_free(sess)
        lib.lila_asi_close(model)


def _compute_latency_stats(values_ms: List[float]) -> Dict[str, Any]:
    if not values_ms:
        return {"n": 0}
    arr = np.asarray(values_ms, dtype=np.float64)
    p05, p10, p25, p50, p90 = np.percentile(arr, [5, 10, 25, 50, 90])
    mean_v = float(np.mean(arr))
    return {
        "n": int(arr.size),
        "min_ms": round(float(np.min(arr)), 4),
        "p05_ms": round(float(p05), 4),
        "p10_ms": round(float(p10), 4),
        "p25_ms": round(float(p25), 4),
        "p50_ms": round(float(p50), 4),
        "p90_ms": round(float(p90), 4),
        "mean_ms": round(mean_v, 4),
        "max_ms": round(float(np.max(arr)), 4),
        "p10_implied_tok_s": round(1000.0 / float(p10), 3) if p10 > 0 else None,
        "p50_implied_tok_s": round(1000.0 / float(p50), 3) if p50 > 0 else None,
        "mean_implied_tok_s": round(1000.0 / mean_v, 3) if mean_v > 0 else None,
    }


def _bootstrap_p10_pooled(
    work_ms: List[float], cand_ms: List[float], n_boot: int = 10000, seed: int = 20261123
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    w_arr = np.asarray(work_ms, dtype=np.float64)
    c_arr = np.asarray(cand_ms, dtype=np.float64)
    w_p10 = float(np.percentile(w_arr, 10))
    c_p10 = float(np.percentile(c_arr, 10))
    point_pct = ((c_p10 - w_p10) / w_p10) * 100.0

    # Vectorized in chunks to stay fast and low-RAM
    boots = np.empty(n_boot, dtype=np.float64)
    chunk = 500
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        wi = rng.integers(0, len(w_arr), size=(m, len(w_arr)))
        ci = rng.integers(0, len(c_arr), size=(m, len(c_arr)))
        wp = np.percentile(w_arr[wi], 10, axis=1)
        cp = np.percentile(c_arr[ci], 10, axis=1)
        boots[start : start + m] = ((cp - wp) / wp) * 100.0
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "working_p10_ms": round(w_p10, 4),
        "candidate_p10_ms": round(c_p10, 4),
        "delta_p10_ms": round(c_p10 - w_p10, 4),
        "pct_diff": round(point_pct, 3),
        "ci95_lo_pct": round(float(lo), 3),
        "ci95_hi_pct": round(float(hi), 3),
        "equivalent_within_pm3pct": bool(lo >= -3.0 and hi <= 3.0),
        "no_slowdown_gt_3pct": bool(hi <= 3.0),
    }


def _bootstrap_p10_paired_blocks(
    work_blocks_ms: List[List[float]],
    cand_blocks_ms: List[List[float]],
    n_boot: int = 10000,
    seed: int = 20261124,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    n_b = len(work_blocks_ms)
    w_flat = [x for blk in work_blocks_ms for x in blk]
    c_flat = [x for blk in cand_blocks_ms for x in blk]
    w_p10 = float(np.percentile(np.asarray(w_flat, dtype=np.float64), 10))
    c_p10 = float(np.percentile(np.asarray(c_flat, dtype=np.float64), 10))
    point_pct = ((c_p10 - w_p10) / w_p10) * 100.0

    # Cluster bootstrap over paired blocks
    cluster_boots: List[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n_b) for _ in range(n_b)]
        wb = [x for i in idxs for x in work_blocks_ms[i]]
        cb = [x for i in idxs for x in cand_blocks_ms[i]]
        wp = float(np.percentile(np.asarray(wb, dtype=np.float64), 10))
        cp = float(np.percentile(np.asarray(cb, dtype=np.float64), 10))
        cluster_boots.append(((cp - wp) / wp) * 100.0)
    cluster_boots.sort()
    c_lo = cluster_boots[int(0.025 * n_boot)]
    c_hi = cluster_boots[min(n_boot - 1, int(0.975 * n_boot))]

    # Per-block p10 paired percentage differences
    per_block_pct = []
    for wb, cb in zip(work_blocks_ms, cand_blocks_ms):
        wp = float(np.percentile(np.asarray(wb, dtype=np.float64), 10))
        cp = float(np.percentile(np.asarray(cb, dtype=np.float64), 10))
        per_block_pct.append(((cp - wp) / wp) * 100.0)
    block_med = statistics.median(per_block_pct)
    blk_boots = sorted(statistics.median(rng.choices(per_block_pct, k=n_b)) for _ in range(n_boot))
    b_lo = blk_boots[int(0.025 * n_boot)]
    b_hi = blk_boots[min(n_boot - 1, int(0.975 * n_boot))]

    return {
        "cluster_bootstrap": {
            "working_p10_ms": round(w_p10, 4),
            "candidate_p10_ms": round(c_p10, 4),
            "pct_diff": round(point_pct, 3),
            "ci95_lo_pct": round(c_lo, 3),
            "ci95_hi_pct": round(c_hi, 3),
            "equivalent_within_pm3pct": bool(c_lo >= -3.0 and c_hi <= 3.0),
            "no_slowdown_gt_3pct": bool(c_hi <= 3.0),
        },
        "per_block_p10_median_diff": {
            "per_block_pct_diffs": [round(x, 3) for x in per_block_pct],
            "median_pct_diff": round(block_med, 3),
            "ci95_lo_pct": round(b_lo, 3),
            "ci95_hi_pct": round(b_hi, 3),
            "equivalent_within_pm3pct": bool(b_lo >= -3.0 and b_hi <= 3.0),
            "no_slowdown_gt_3pct": bool(b_hi <= 3.0),
        },
    }


def _spawn_worker(lib_path: Path, extra_env: Optional[Dict[str, str]] = None) -> subprocess.Popen:
    env = os.environ.copy()
    env.update(SHIPPED_DEFAULT_ENV)
    if extra_env:
        env.update(extra_env)
    proc = subprocess.Popen(
        [
            sys.executable,
            __file__,
            "--worker",
            "--lib-path",
            str(lib_path),
            "--model-path",
            str(ASI_MODEL),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        bufsize=1,
    )
    assert proc.stdout is not None
    ready_line = proc.stdout.readline()
    if not ready_line:
        err = proc.stderr.read() if proc.stderr else ""
        raise RuntimeError(f"Worker failed to start for {lib_path}: {err}")
    ready = json.loads(ready_line)
    if not ready.get("ok"):
        raise RuntimeError(f"Worker init failed for {lib_path}: {ready}")
    return proc


def _rpc(proc: subprocess.Popen, payload: Dict[str, Any]) -> Dict[str, Any]:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(json.dumps(payload) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        err = proc.stderr.read() if proc.stderr else ""
        raise RuntimeError(f"Worker EOF: {err}")
    res = json.loads(line)
    if not res.get("ok"):
        raise RuntimeError(f"Worker error: {res}")
    return res


def _summarize_order_subset(work_blocks: List[List[float]], cand_blocks: List[List[float]]) -> Dict[str, Any]:
    w_flat = [x for blk in work_blocks for x in blk]
    c_flat = [x for blk in cand_blocks for x in blk]
    ws = _compute_latency_stats(w_flat)
    cs = _compute_latency_stats(c_flat)
    wp10 = ws.get("p10_ms") or 0.0
    cp10 = cs.get("p10_ms") or 0.0
    wp50 = ws.get("p50_ms") or 0.0
    cp50 = cs.get("p50_ms") or 0.0
    wp90 = ws.get("p90_ms") or 0.0
    cp90 = cs.get("p90_ms") or 0.0
    return {
        "n_blocks": len(work_blocks),
        "working": ws,
        "candidate": cs,
        "p10_delta_pct": round(((cp10 - wp10) / wp10) * 100.0, 3) if wp10 > 0 else None,
        "p50_delta_pct": round(((cp50 - wp50) / wp50) * 100.0, 3) if wp50 > 0 else None,
        "p90_delta_pct": round(((cp90 - wp90) / wp90) * 100.0, 3) if wp90 > 0 else None,
    }


def run_benchmark(
    keep_idle_service: bool = False,
    candidate_disable_e05: bool = False,
    out_prefix: str = "07_integrated_p10_overhead",
) -> int:
    out_csv = AUDIT_DIR / f"{out_prefix}.csv"
    out_json = AUDIT_DIR / f"{out_prefix}.json"
    out_log = AUDIT_DIR / f"{out_prefix}.log"
    log_lines: List[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    assert WORKING_LIB.exists(), f"Missing {WORKING_LIB}"
    assert CANDIDATE_LIB.exists(), f"Missing {CANDIDATE_LIB}"
    assert ASI_MODEL.exists(), f"Missing {ASI_MODEL}"

    working_sha = _sha256_file(WORKING_LIB)
    candidate_sha = _sha256_file(CANDIDATE_LIB)
    asi_sha = _sha256_file(ASI_MODEL)
    assert working_sha.startswith("56c0b61b"), f"Unexpected working SHA: {working_sha}"
    assert candidate_sha.startswith("111e4e1e"), f"Unexpected candidate SHA: {candidate_sha}"

    log("=== Noise-Robust Interleaved p10 Per-Token Latency Benchmark ===")
    log(f"working   : {WORKING_LIB} (sha256={working_sha})")
    log(f"candidate : {CANDIDATE_LIB} (sha256={candidate_sha})")
    log(f"model     : {ASI_MODEL} (sha256={asi_sha})")
    log(f"mode      : keep_idle_service={keep_idle_service}, candidate_disable_e05={candidate_disable_e05}, out_prefix={out_prefix}")

    # Tokenize before checking/stopping lila.service
    sub_tok = subprocess.run(
        [sys.executable, __file__, "--encode-prompt"],
        capture_output=True,
        text=True,
        check=True,
    )
    prompt_ids: List[int] = json.loads(sub_tok.stdout)
    log(f"prompt_tokens={len(prompt_ids)}, blocks={N_BLOCKS}, tokens_per_episode={N_TOKENS_PER_EPISODE} (2560/arm)")

    # Verify LILA_ASI_DISABLE_E05=1 bypass cleanly in isolated subprocesses
    sub_py = subprocess.run(
        [sys.executable, __file__, "--e05-check", "python_runtime"],
        capture_output=True,
        text=True,
        check=True,
    )
    e05_py = json.loads(sub_py.stdout)
    sub_c_off = subprocess.run(
        [sys.executable, __file__, "--e05-check", "c_off"],
        capture_output=True,
        text=True,
        check=True,
    )
    e05_c_off = json.loads(sub_c_off.stdout)
    sub_c_dis = subprocess.run(
        [sys.executable, __file__, "--e05-check", "c_disabled"],
        capture_output=True,
        text=True,
        check=True,
    )
    e05_c_dis = json.loads(sub_c_dis.stdout)
    sub_c_en = subprocess.run(
        [sys.executable, __file__, "--e05-check", "c_enabled"],
        capture_output=True,
        text=True,
        check=True,
    )
    e05_c_en = json.loads(sub_c_en.stdout)

    e05_bypass_ok = (
        e05_py.get("ensure_e05_returned") is False
        and e05_py.get("e05_grammar_is_none") is True
        and e05_c_en.get("sparse_calls", 0) > 0
        and e05_c_dis.get("lm_head_calls") == 0
        and e05_c_dis.get("sparse_calls") == 0
        and e05_c_dis.get("generated_ids") == e05_c_off.get("generated_ids")
    )
    log(
        f"LILA_ASI_DISABLE_E05=1 check: ok={e05_bypass_ok} "
        f"(py_ensure={e05_py.get('ensure_e05_returned')}, "
        f"c_enabled_sparse={e05_c_en.get('sparse_calls')}, "
        f"c_dis_lm_calls={e05_c_dis.get('lm_head_calls')}, c_dis_sparse={e05_c_dis.get('sparse_calls')}, "
        f"parity={e05_c_dis.get('generated_ids') == e05_c_off.get('generated_ids')})"
    )
    if not e05_bypass_ok:
        raise RuntimeError(
            f"LILA_ASI_DISABLE_E05=1 check failed: py={e05_py} en={e05_c_en} dis={e05_c_dis} off={e05_c_off}"
        )

    initial_svc = _service_state()
    svc_initial_pid = _service_main_pid()
    log(f"initial lila.service={initial_svc} MainPID={svc_initial_pid}")
    stopped_here = False
    workers: Dict[str, subprocess.Popen] = {}
    t_bench0 = time.perf_counter()
    started_at_utc = datetime.now(timezone.utc).isoformat()
    clk_tck = os.sysconf("SC_CLK_TCK")

    csv_rows: List[Dict[str, Any]] = []
    block_logs: List[Dict[str, Any]] = []
    work_all_ms: List[float] = []
    cand_all_ms: List[float] = []
    work_fwd_ms: List[float] = []
    cand_fwd_ms: List[float] = []
    work_blocks_all: List[List[float]] = []
    cand_blocks_all: List[List[float]] = []
    work_blocks_fwd: List[List[float]] = []
    cand_blocks_fwd: List[List[float]] = []
    parity_mismatches = 0
    unexpected_service_active = 0
    service_restarted_any = False
    max_svc_block_cpu_pct = 0.0

    try:
        if keep_idle_service:
            svc_cpu0 = _measure_service_cpu_pct(svc_initial_pid, wall_s=1.0)
            log(f"idle-service guard: pid={svc_initial_pid} cpu_1s={svc_cpu0}")
            if svc_cpu0 is not None and svc_cpu0 > 15.0:
                raise RuntimeError(
                    f"REFUSING TO RUN: lila.service (PID {svc_initial_pid}) CPU is {svc_cpu0:.2f}% > 15.0%"
                )
            load_start = _wait_quiet_loadavg(max_wait_s=30.0, target=0.70)
        else:
            if initial_svc == "active":
                subprocess.run(["systemctl", "--user", "stop", "lila.service"], check=True)
                for _ in range(30):
                    if _service_state() != "active":
                        break
                    time.sleep(0.2)
                stopped_here = True
                log(f"stopped lila.service -> state={_service_state()}")
            load_start = _wait_quiet_loadavg(max_wait_s=15.0, target=0.60)
        log(f"settled loadavg={load_start}")

        cand_extra_env = {"LILA_ASI_DISABLE_E05": "1"} if candidate_disable_e05 else None
        workers["working"] = _spawn_worker(WORKING_LIB)
        workers["candidate"] = _spawn_worker(CANDIDATE_LIB, extra_env=cand_extra_env)
        log(f"persistent workers spawned cleanly (candidate_extra_env={cand_extra_env})")

        # 1 warmup episode per arm (discarded)
        for name in ("working", "candidate"):
            _rpc(workers[name], {"op": "episode", "prompt_ids": prompt_ids, "n_gen": N_WARMUP})
            log(f"warmup {name}: {N_WARMUP} tokens done")

        for b_idx in range(1, N_BLOCKS + 1):
            order = ("working", "candidate") if (b_idx % 2 == 1) else ("candidate", "working")
            svc_before = _service_state()
            la_before = _read_loadavg()
            blk_t0 = time.monotonic()
            blk_pid0 = _service_main_pid()
            blk_j0 = _read_proc_cpu_jiffies(blk_pid0)
            ep_out: Dict[str, Dict[str, Any]] = {}
            ep_meta: Dict[str, Tuple[float, str, Optional[float]]] = {}
            for o_pos, prof in enumerate(order):
                ep_t0 = time.monotonic()
                ep_j0 = _read_proc_cpu_jiffies(_service_main_pid())
                ep = _rpc(workers[prof], {"op": "episode", "prompt_ids": prompt_ids, "n_gen": N_TOKENS_PER_EPISODE})
                ep_dt = time.monotonic() - ep_t0
                ep_j1 = _read_proc_cpu_jiffies(_service_main_pid())
                ep_svc_cpu = (
                    round(((ep_j1 - ep_j0) / clk_tck / ep_dt) * 100.0, 3)
                    if (ep_j0 is not None and ep_j1 is not None and ep_dt > 0)
                    else None
                )
                ep_out[prof] = ep
                svc_now = _service_state()
                la_now = _read_loadavg()
                if not keep_idle_service and svc_now == "active":
                    unexpected_service_active += 1
                ep_meta[prof] = (la_now[0], svc_now, ep_svc_cpu)
                for step_i, (tok_id, lat_ns) in enumerate(zip(ep["generated_ids"], ep["latencies_ns"])):
                    lat_ms = lat_ns / 1e6
                    csv_rows.append(
                        {
                            "block": b_idx,
                            "order_pos": o_pos,
                            "profile": prof,
                            "step": step_i,
                            "token_id": int(tok_id),
                            "latency_ns": int(lat_ns),
                            "latency_ms": round(lat_ms, 6),
                            "forward_pass_only": int(lat_ms >= FWD_PASS_THRESHOLD_MS),
                            "loadavg_1m": la_now[0],
                            "lila_service_state": svc_now,
                            "lila_service_cpu_pct": ep_svc_cpu if ep_svc_cpu is not None else -1.0,
                        }
                    )

            w_ids = ep_out["working"]["generated_ids"]
            c_ids = ep_out["candidate"]["generated_ids"]
            exact_b = (w_ids == c_ids)
            if not exact_b:
                parity_mismatches += 1

            w_ms = [ns / 1e6 for ns in ep_out["working"]["latencies_ns"]]
            c_ms = [ns / 1e6 for ns in ep_out["candidate"]["latencies_ns"]]
            w_f = [x for x in w_ms if x >= FWD_PASS_THRESHOLD_MS]
            c_f = [x for x in c_ms if x >= FWD_PASS_THRESHOLD_MS]

            work_all_ms.extend(w_ms)
            cand_all_ms.extend(c_ms)
            work_fwd_ms.extend(w_f)
            cand_fwd_ms.extend(c_f)
            work_blocks_all.append(w_ms)
            cand_blocks_all.append(c_ms)
            work_blocks_fwd.append(w_f)
            cand_blocks_fwd.append(c_f)

            blk_dt = time.monotonic() - blk_t0
            blk_pid1 = _service_main_pid()
            blk_j1 = _read_proc_cpu_jiffies(blk_pid1)
            restarted_here = bool(svc_initial_pid > 0 and blk_pid1 != svc_initial_pid) or bool(
                blk_pid0 > 0 and blk_pid1 != blk_pid0
            )
            if restarted_here:
                service_restarted_any = True
            blk_svc_cpu = (
                round(((blk_j1 - blk_j0) / clk_tck / blk_dt) * 100.0, 3)
                if (blk_j0 is not None and blk_j1 is not None and blk_pid1 == blk_pid0 and blk_dt > 0)
                else None
            )
            if blk_svc_cpu is not None and blk_svc_cpu > max_svc_block_cpu_pct:
                max_svc_block_cpu_pct = blk_svc_cpu

            la_after = _read_loadavg()
            svc_after = _service_state()
            wp10 = float(np.percentile(np.asarray(w_ms), 10))
            cp10 = float(np.percentile(np.asarray(c_ms), 10))
            wfp10 = float(np.percentile(np.asarray(w_f), 10)) if w_f else 0.0
            cfp10 = float(np.percentile(np.asarray(c_f), 10)) if c_f else 0.0

            block_logs.append(
                {
                    "block": b_idx,
                    "order": list(order),
                    "parity_exact": exact_b,
                    "lila_service_before": svc_before,
                    "lila_service_after": svc_after,
                    "lila_service_pid": blk_pid1,
                    "lila_service_cpu_pct": blk_svc_cpu,
                    "lila_service_restarted": restarted_here,
                    "loadavg_before_1m": la_before[0],
                    "loadavg_after_1m": la_after[0],
                    "working_p10_all_ms": round(wp10, 4),
                    "candidate_p10_all_ms": round(cp10, 4),
                    "working_p10_fwd_ms": round(wfp10, 4),
                    "candidate_p10_fwd_ms": round(cfp10, 4),
                    "working_spec_hits": len(w_ms) - len(w_f),
                    "candidate_spec_hits": len(c_ms) - len(c_f),
                }
            )
            log(
                f"Block {b_idx:2d}/20 ({order[0][:4]}->{order[1][:4]}) | "
                f"all p10: work={wp10:.2f}ms cand={cp10:.2f}ms | "
                f"fwd p10: work={wfp10:.2f}ms cand={cfp10:.2f}ms | "
                f"parity={exact_b} svc={svc_after}(pid={blk_pid1},cpu={blk_svc_cpu}%) load={la_after[0]:.2f}"
            )
    finally:
        for name, proc in workers.items():
            try:
                _rpc(proc, {"op": "quit"})
            except Exception:
                pass
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
        if stopped_here:
            subprocess.run(["systemctl", "--user", "start", "lila.service"], check=False)
            for _ in range(30):
                if _service_state() == "active":
                    break
                time.sleep(0.2)
            log(f"restored lila.service -> state={_service_state()}")

    assert parity_mismatches == 0, f"Token parity mismatches in {parity_mismatches} blocks!"

    stats_all_work = _compute_latency_stats(work_all_ms)
    stats_all_cand = _compute_latency_stats(cand_all_ms)
    stats_fwd_work = _compute_latency_stats(work_fwd_ms)
    stats_fwd_cand = _compute_latency_stats(cand_fwd_ms)

    boot_all_pooled = _bootstrap_p10_pooled(work_all_ms, cand_all_ms, seed=20261123)
    boot_all_paired = _bootstrap_p10_paired_blocks(work_blocks_all, cand_blocks_all, seed=20261124)
    boot_fwd_pooled = _bootstrap_p10_pooled(work_fwd_ms, cand_fwd_ms, seed=20261125)
    boot_fwd_paired = _bootstrap_p10_paired_blocks(work_blocks_fwd, cand_blocks_fwd, seed=20261126)

    ab_summary = _summarize_order_subset(
        [work_blocks_all[i] for i in range(0, N_BLOCKS, 2)],
        [cand_blocks_all[i] for i in range(0, N_BLOCKS, 2)],
    )
    ba_summary = _summarize_order_subset(
        [work_blocks_all[i] for i in range(1, N_BLOCKS, 2)],
        [cand_blocks_all[i] for i in range(1, N_BLOCKS, 2)],
    )

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    n_total = len(work_all_ms)
    w_spec_hits = n_total - len(work_fwd_ms)
    c_spec_hits = n_total - len(cand_fwd_ms)

    summary = {
        "benchmark": "integrated_p10_per_token_overhead",
        "started_at_utc": started_at_utc,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t_bench0, 2),
        "keep_idle_service": keep_idle_service,
        "candidate_disable_e05": candidate_disable_e05,
        "out_prefix": out_prefix,
        "lila_service_initial_pid": svc_initial_pid,
        "lila_service_restarted_any": service_restarted_any,
        "lila_service_max_block_cpu_pct": round(max_svc_block_cpu_pct, 3),
        "git_commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "working_lib": str(WORKING_LIB),
        "working_sha256": working_sha,
        "candidate_lib": str(CANDIDATE_LIB),
        "candidate_sha256": candidate_sha,
        "asi_model": str(ASI_MODEL),
        "asi_sha256": asi_sha,
        "shipped_default_env": SHIPPED_DEFAULT_ENV,
        "n_ctx": N_CTX,
        "n_threads": N_THREADS,
        "n_blocks": N_BLOCKS,
        "tokens_per_episode": N_TOKENS_PER_EPISODE,
        "tokens_per_arm": n_total,
        "prompt_tokens": len(prompt_ids),
        "forward_pass_threshold_ms": FWD_PASS_THRESHOLD_MS,
        "unexpected_service_active_events": unexpected_service_active,
        "token_parity": {
            "blocks_exact": N_BLOCKS - parity_mismatches,
            "total_blocks": N_BLOCKS,
            "tokens_exact": n_total,
            "total_tokens": n_total,
            "exact_100pct": parity_mismatches == 0,
        },
        "e05_kill_switch_check": {
            "env_var": "LILA_ASI_DISABLE_E05=1",
            "passed": e05_bypass_ok,
            "python_runtime": e05_py,
            "c_hook_enabled_control": e05_c_en,
            "c_hook_disabled": e05_c_dis,
            "c_hook_off_baseline": e05_c_off,
        },
        "all_tokens": {
            "working": stats_all_work,
            "candidate": stats_all_cand,
            "pooled_p10_bootstrap": boot_all_pooled,
            "paired_block_p10_bootstrap": boot_all_paired,
        },
        "order_breakdown": {
            "ab_odd_blocks": ab_summary,
            "ba_even_blocks": ba_summary,
        },
        "forward_pass_only_tokens": {
            "working_spec_hits_lt_5ms": w_spec_hits,
            "candidate_spec_hits_lt_5ms": c_spec_hits,
            "working": stats_fwd_work,
            "candidate": stats_fwd_cand,
            "pooled_p10_bootstrap": boot_fwd_pooled,
            "paired_block_p10_bootstrap": boot_fwd_paired,
        },
        "blocks": block_logs,
    }
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    log("\n=== Summary ===")
    log(
        f"All tokens (n={n_total}/arm): "
        f"working p10={stats_all_work['p10_ms']:.3f}ms p50={stats_all_work['p50_ms']:.3f}ms p90={stats_all_work['p90_ms']:.3f}ms, "
        f"candidate p10={stats_all_cand['p10_ms']:.3f}ms p50={stats_all_cand['p50_ms']:.3f}ms p90={stats_all_cand['p90_ms']:.3f}ms | "
        f"pooled={boot_all_pooled['pct_diff']:+.3f}% 95%CI [{boot_all_pooled['ci95_lo_pct']:+.3f}%, {boot_all_pooled['ci95_hi_pct']:+.3f}%] | "
        f"paired_cluster={boot_all_paired['cluster_bootstrap']['pct_diff']:+.3f}% "
        f"[{boot_all_paired['cluster_bootstrap']['ci95_lo_pct']:+.3f}%, {boot_all_paired['cluster_bootstrap']['ci95_hi_pct']:+.3f}%]"
    )
    log(
        f"AB order delta: p10={ab_summary['p10_delta_pct']:+.3f}% p50={ab_summary['p50_delta_pct']:+.3f}% p90={ab_summary['p90_delta_pct']:+.3f}% | "
        f"BA order delta: p10={ba_summary['p10_delta_pct']:+.3f}% p50={ba_summary['p50_delta_pct']:+.3f}% p90={ba_summary['p90_delta_pct']:+.3f}%"
    )
    log(
        f"Forward-pass-only (>={FWD_PASS_THRESHOLD_MS}ms; spec hits work={w_spec_hits}, cand={c_spec_hits}): "
        f"working p10={stats_fwd_work['p10_ms']:.3f}ms ({stats_fwd_work['p10_implied_tok_s']:.2f} tok/s), "
        f"candidate p10={stats_fwd_cand['p10_ms']:.3f}ms ({stats_fwd_cand['p10_implied_tok_s']:.2f} tok/s) | "
        f"pooled={boot_fwd_pooled['pct_diff']:+.3f}% 95%CI [{boot_fwd_pooled['ci95_lo_pct']:+.3f}%, {boot_fwd_pooled['ci95_hi_pct']:+.3f}%] | "
        f"paired_cluster={boot_fwd_paired['cluster_bootstrap']['pct_diff']:+.3f}% "
        f"[{boot_fwd_paired['cluster_bootstrap']['ci95_lo_pct']:+.3f}%, {boot_fwd_paired['cluster_bootstrap']['ci95_hi_pct']:+.3f}%]"
    )
    log(f"Wrote {out_csv}, {out_json}")
    out_log.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--lib-path", default="")
    p.add_argument("--model-path", default="")
    p.add_argument("--encode-prompt", action="store_true")
    p.add_argument("--e05-check", choices=["python_runtime", "c_off", "c_disabled", "c_enabled"], default=None)
    p.add_argument("--keep-idle-service", action="store_true", default=False)
    p.add_argument("--candidate-disable-e05", action="store_true", default=False)
    p.add_argument("--out-prefix", default="07_integrated_p10_overhead")
    args = p.parse_args()

    if args.encode_prompt:
        print(json.dumps(_encode_prompt_subprocess()))
        return 0
    if args.e05_check:
        print(json.dumps(_run_disable_e05_worker(args.e05_check)))
        return 0
    if args.worker:
        return _worker_loop(args.lib_path, args.model_path)
    return run_benchmark(
        keep_idle_service=args.keep_idle_service,
        candidate_disable_e05=args.candidate_disable_e05,
        out_prefix=args.out_prefix,
    )


if __name__ == "__main__":
    raise SystemExit(main())
