#!/usr/bin/env python3
"""
Exp E06 Verification on Real Qwen3.5-0.8B (/tmp/qwen35_0.8b.asi):
  1. Independent FP64 Python check of C11 lila_asi_sample_ex confidence telemetry
     (top1_logit, top2_logit, margin, top1_logprob, entropy -> assert max_abs_diff < 1e-4).
  2. Adaptive Gear-Shifter evaluation (Cruise Sieve vs Careful Exact Q6_K) across
     7 real multilingual prompts (English, Spanish, Arabic, French, Chinese, Yoruba, Code),
     reporting exact Cruise %, Careful %, Top-1 agreement %, and average lm_head ms.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

ENGINE_DIR = Path(__file__).resolve().parents[3]  # .../source/engine
TESTS_DIR = ENGINE_DIR / "tests"
EXP_DIR = Path(__file__).resolve().parents[1]
BUILD_DIR = EXP_DIR / "build"
LIB_PATH = BUILD_DIR / "liblila_asi_state_centric.so"
ASI_PATH = "/tmp/qwen35_0.8b.asi"

sys.path.insert(0, str(TESTS_DIR))
import bench_strict_bar as bench  # type: ignore

PROMPTS = {
    "english": "Explain why a metal spoon feels colder than a wooden spoon at the same room temperature.",
    "spanish": "Explica en español cómo se forma un arcoíris y por qué muestra varios colores.",
    "arabic": "اشرح بالعربية لماذا يتغير طول الظل خلال اليوم.",
    "french": "Explique en français pourquoi les saisons sont différentes entre les hémisphères nord et sud.",
    "chinese": "请用中文解释为什么空气中的水蒸气会在冷玻璃上凝结。",
    "yoruba": "Dáhùn ní èdè Yorùbá: ṣàlàyé bí a ṣe lè pa omi mọ́ nígbà tí òjò kò rọ̀.",
    "code": "Write a short Python function that counts repeated words while preserving the order of first appearance.",
}


def chat(text: str) -> str:
    return (
        "<|im_start|>system\nYou are a helpful assistant. Use the requested language.<|im_end|>\n"
        "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n"
    )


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


class AsiSampleStats(ctypes.Structure):
    _fields_ = [
        ("token_id", ctypes.c_int32),
        ("top1_logit", ctypes.c_float),
        ("top2_logit", ctypes.c_float),
        ("margin", ctypes.c_float),
        ("top1_logprob", ctypes.c_float),
        ("entropy", ctypes.c_float),
        ("n_finite", ctypes.c_uint32),
    ]


class AsiAdaptiveStats(ctypes.Structure):
    _fields_ = [
        ("total_steps", ctypes.c_uint64),
        ("cruise_steps", ctypes.c_uint64),
        ("exact_fallback_count", ctypes.c_uint64),
        ("cruise_lmhead_ms_sum", ctypes.c_double),
        ("careful_lmhead_ms_sum", ctypes.c_double),
        ("adaptive_margin_threshold", ctypes.c_float),
        ("last_margin", ctypes.c_float),
        ("last_used_fallback", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 3),
    ]


def load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(LIB_PATH))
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

    lib.lila_asi_sample_ex.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_float,
        ctypes.c_uint32, ctypes.c_float, ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(AsiSampleStats)
    ]
    lib.lila_asi_sample_ex.restype = ctypes.c_int32

    lib.lila_asi_set_adaptive_margin.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.lila_asi_set_adaptive_margin.restype = ctypes.c_int
    lib.lila_asi_get_adaptive_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(AsiAdaptiveStats)]
    lib.lila_asi_get_adaptive_stats.restype = ctypes.c_int
    lib.lila_asi_reset_adaptive_stats.argtypes = [ctypes.c_void_p]
    lib.lila_asi_reset_adaptive_stats.restype = ctypes.c_int
    return lib


def py_fp64_sample_stats(logits_seq: List[float]) -> Tuple[int, float, float, float, float, float]:
    """Independent FP64 Python computation of top1/top2/margin/top1_logprob/entropy over top-64."""
    best_id = 0
    best_val = -math.inf
    finite_vals: List[float] = []
    for idx, v in enumerate(logits_seq):
        if math.isfinite(v):
            finite_vals.append(float(v))
            if v > best_val:
                best_val = float(v)
                best_id = idx
    finite_vals.sort(reverse=True)
    top64 = finite_vals[:64]
    top1 = top64[0]
    top2 = top64[1] if len(top64) > 1 else -math.inf
    margin = top1 - top2
    sum_exp = sum(math.exp(x - top1) for x in top64)
    lse = top1 + math.log(sum_exp)
    top1_logprob = top1 - lse
    entropy = 0.0
    for x in top64:
        diff = x - lse
        p = math.exp(diff)
        if p > 0.0:
            entropy -= p * diff
    return best_id, top1, top2, margin, top1_logprob, entropy


def main() -> int:
    os.environ["LILA_ASI_SPECULATIVE"] = "0"
    n_gen = 32
    n_threads = 2

    print("Tokenizing 7 multilingual prompts via llama.cpp GGUF tokenizer...")
    chat_prompts = {k: chat(v) for k, v in PROMPTS.items()}
    tokenized = bench._native_request({
        "op": "tokenize",
        "model_path": bench.DEFAULT_GGUF_PATH,
        "prompts": chat_prompts,
    })
    prompt_names = sorted(tokenized.keys())
    for k in prompt_names:
        print(f"  {k:10s}: {len(tokenized[k])} tokens")

    lib = load_lib()
    err = ctypes.create_string_buffer(256)
    model = lib.lila_asi_open(ASI_PATH.encode("utf-8"), err, len(err))
    assert model, f"lila_asi_open failed: {err.value.decode()}"

    cfg = AsiV2ModelConfig()
    assert lib.lila_asi_model_info(model, ctypes.byref(cfg)) == 0
    V = cfg.vocab_size
    logits = (ctypes.c_float * V)()

    # ------------------------------------------------------------------
    # 1. Exact Q6_K baseline + Independent FP64 Python check of sample_ex
    # ------------------------------------------------------------------
    print("\n=== [1/3] Exact Q6_K Baseline + FP64 Verification of lila_asi_sample_ex ===")
    os.environ["LILA_ASI_LMHEAD_MODE"] = "off"
    os.environ["LILA_ASI_ADAPTIVE_MARGIN"] = "0"
    sess_exact = lib.lila_asi_session_create(model, 512, n_threads, err, len(err))
    assert sess_exact, f"session_create exact failed: {err.value.decode()}"

    exact_trajectories: Dict[str, List[int]] = {}
    max_diffs = {"top1_logit": 0.0, "top2_logit": 0.0, "margin": 0.0, "top1_logprob": 0.0, "entropy": 0.0}
    sample_ex_checked = 0
    rng = ctypes.c_uint64(0x123456789ABCDEF0)

    lib.lila_asi_reset_adaptive_stats(sess_exact)
    for name in prompt_names:
        lib.lila_asi_session_reset(sess_exact)
        ptoks = tokenized[name]
        arr = (ctypes.c_int32 * len(ptoks))(*ptoks)
        assert lib.lila_asi_eval_batch(sess_exact, arr, len(ptoks), 0, logits) == 0

        gen_toks: List[int] = []
        st = AsiSampleStats()
        tok = lib.lila_asi_sample_ex(logits, V, 0.0, 0, 1.0, ctypes.byref(rng), ctypes.byref(st))
        gen_toks.append(int(tok))

        pos = len(ptoks)
        for step in range(n_gen - 1):
            assert lib.lila_asi_eval_token(sess_exact, tok, pos, logits) == 0
            tok = lib.lila_asi_sample_ex(logits, V, 0.0, 0, 1.0, ctypes.byref(rng), ctypes.byref(st))
            gen_toks.append(int(tok))
            # Check FP64 Python parity on first 4 steps of english, spanish, arabic (12 real steps)
            if name in ("english", "spanish", "arabic") and step < 4:
                py_id, py_t1, py_t2, py_m, py_lp, py_ent = py_fp64_sample_stats(list(logits))
                assert py_id == tok, f"token_id mismatch on {name} step {step}: {py_id} vs {tok}"
                max_diffs["top1_logit"] = max(max_diffs["top1_logit"], abs(st.top1_logit - py_t1))
                max_diffs["top2_logit"] = max(max_diffs["top2_logit"], abs(st.top2_logit - py_t2))
                max_diffs["margin"] = max(max_diffs["margin"], abs(st.margin - py_m))
                max_diffs["top1_logprob"] = max(max_diffs["top1_logprob"], abs(st.top1_logprob - py_lp))
                max_diffs["entropy"] = max(max_diffs["entropy"], abs(st.entropy - py_ent))
                sample_ex_checked += 1
            pos += 1
        exact_trajectories[name] = gen_toks

    exact_adst = AsiAdaptiveStats()
    lib.lila_asi_get_adaptive_stats(sess_exact, ctypes.byref(exact_adst))
    exact_avg_lmhead_ms = exact_adst.careful_lmhead_ms_sum / max(1, exact_adst.total_steps)
    lib.lila_asi_session_free(sess_exact)

    print(f"  Exact Q6_K baseline: {exact_adst.total_steps} decode steps, avg lm_head = {exact_avg_lmhead_ms:.3f} ms")
    print(f"  lila_asi_sample_ex FP64 check ({sample_ex_checked} real steps): max_abs_diff = {max_diffs}")
    for k, v in max_diffs.items():
        assert v < 1e-4, f"lila_asi_sample_ex {k} diff {v} >= 1e-4!"

    # ------------------------------------------------------------------
    # 2. Adaptive Gear-Shifter Sweep: 1bit1024 K=2048 (Default Cruise)
    #    and 1bit512 K=1024 (Aggressive Sieve with real misses to recover!)
    # ------------------------------------------------------------------
    configs = [
        ("1bit1024", 2048, [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]),
        ("1bit512", 1024, [0.0, 1.0, 1.5, 2.0]),
    ]
    sweep_results: List[Dict[str, Any]] = []

    for mode_name, top_k, margins in configs:
        print(f"\n=== [Adaptive Sweep] Cruise={mode_name} K={top_k} ===")
        os.environ["LILA_ASI_LMHEAD_MODE"] = mode_name
        os.environ["LILA_ASI_LMHEAD_K"] = str(top_k)
        os.environ["LILA_ASI_ADAPTIVE_MARGIN"] = "0"
        sess = lib.lila_asi_session_create(model, 512, n_threads, err, len(err))
        assert sess, f"session_create {mode_name} failed: {err.value.decode()}"

        for margin_th in margins:
            lib.lila_asi_set_adaptive_margin(sess, ctypes.c_float(margin_th))
            lib.lila_asi_reset_adaptive_stats(sess)

            tf_total = 0
            tf_agree = 0
            per_case: Dict[str, Any] = {}

            for name in prompt_names:
                lib.lila_asi_session_reset(sess)
                ptoks = tokenized[name]
                ref_gen = exact_trajectories[name]
                arr = (ctypes.c_int32 * len(ptoks))(*ptoks)
                assert lib.lila_asi_eval_batch(sess, arr, len(ptoks), 0, logits) == 0

                # Teacher-forced evaluation over exact trajectory tokens
                case_agree = 0
                case_steps = len(ref_gen) - 1
                pos = len(ptoks)
                for step in range(case_steps):
                    inp_tok = ref_gen[step]
                    exp_next = ref_gen[step + 1]
                    assert lib.lila_asi_eval_token(sess, inp_tok, pos, logits) == 0
                    st = AsiSampleStats()
                    pred = lib.lila_asi_sample_ex(logits, V, 0.0, 0, 1.0, ctypes.byref(rng), ctypes.byref(st))
                    if int(pred) == int(exp_next):
                        case_agree += 1
                    pos += 1
                tf_total += case_steps
                tf_agree += case_agree
                per_case[name] = {
                    "steps": case_steps,
                    "top1_agree": case_agree,
                    "top1_pct": round(100.0 * case_agree / max(1, case_steps), 3),
                }

            adst = AsiAdaptiveStats()
            lib.lila_asi_get_adaptive_stats(sess, ctypes.byref(adst))
            total_s = int(adst.total_steps)
            cruise_s = int(adst.cruise_steps)
            careful_s = int(adst.exact_fallback_count)
            cruise_pct = 100.0 * cruise_s / max(1, total_s)
            careful_pct = 100.0 * careful_s / max(1, total_s)
            avg_lmhead_ms = (adst.cruise_lmhead_ms_sum + adst.careful_lmhead_ms_sum) / max(1, total_s)
            avg_cruise_ms = adst.cruise_lmhead_ms_sum / max(1, cruise_s) if cruise_s else 0.0
            avg_careful_ms = adst.careful_lmhead_ms_sum / max(1, careful_s) if careful_s else 0.0
            top1_pct = 100.0 * tf_agree / max(1, tf_total)

            rec = {
                "cruise_mode": mode_name,
                "cruise_k": top_k,
                "adaptive_margin": margin_th,
                "total_steps": total_s,
                "cruise_steps": cruise_s,
                "careful_steps": careful_s,
                "cruise_pct": round(cruise_pct, 2),
                "careful_pct": round(careful_pct, 2),
                "top1_agree": tf_agree,
                "top1_total": tf_total,
                "top1_agree_pct": round(top1_pct, 3),
                "avg_lmhead_ms": round(avg_lmhead_ms, 3),
                "avg_cruise_ms": round(avg_cruise_ms, 3),
                "avg_careful_ms": round(avg_careful_ms, 3),
                "speedup_vs_exact_lmhead": round(exact_avg_lmhead_ms / max(1e-6, avg_lmhead_ms), 3),
                "per_case": per_case,
            }
            sweep_results.append(rec)
            print(
                f"  margin={margin_th:4.2f} | cruise={cruise_pct:6.2f}% ({cruise_s}/{total_s}) "
                f"| careful={careful_pct:5.2f}% ({careful_s}) | top1={tf_agree}/{tf_total} ({top1_pct:6.2f}%) "
                f"| avg_lmhead={avg_lmhead_ms:6.3f} ms (cruise={avg_cruise_ms:.2f}ms, careful={avg_careful_ms:.2f}ms)"
            )

        lib.lila_asi_session_free(sess)

    lib.lila_asi_close(model)

    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "asi_path": ASI_PATH,
        "lib_path": str(LIB_PATH),
        "n_threads": n_threads,
        "n_prompts": len(prompt_names),
        "prompt_names": prompt_names,
        "n_gen_per_prompt": n_gen,
        "exact_q6k_baseline": {
            "total_steps": int(exact_adst.total_steps),
            "avg_lmhead_ms": round(exact_avg_lmhead_ms, 3),
        },
        "sample_ex_fp64_verification": {
            "steps_checked": sample_ex_checked,
            "max_abs_diff": {k: float(f"{v:.3e}") for k, v in max_diffs.items()},
            "pass_lt_1e4": all(v < 1e-4 for v in max_diffs.values()),
        },
        "adaptive_gear_shifter_sweep": sweep_results,
    }
    out_path = BUILD_DIR / "e06_adaptive_and_telemetry.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved verified JSON report -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
