#!/usr/bin/env python3
"""
Rigorous Exp E06 Audit — Adaptive Gear-Shifter on Real Default Sieve (1bit1024 K=2048).

1. Reproduces the exact 2 real Sieve misses from 03_e03_quality_5000pos_misses.csv:
     - p04_spanish_prose @ pos 8  (asi_exact_top1=5066, e03_top1=87680)
     - p06_arabic_prose  @ pos 296 (asi_exact_top1=220,  e03_top1=160919)
   Measures the exact Sieve margin (top1 - top2) at both positions and tests
   recovery across adaptive_margin thresholds.
2. Sweeps adaptive_margin across the 7 multilingual prompts (English, Spanish,
   Arabic, French, Chinese, Yoruba, Code) on real 1bit1024 K=2048 to measure
   honest fallback rate (%) and actual time cost (lm_head ms/tok and total ms/tok).

Saves raw JSON to:
  source/paper/audit_bundle_2026-11-20/06_e06_gear_shifter_real_sieve.json
"""
from __future__ import annotations

import ctypes
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

EXP_DIR = Path(__file__).resolve().parents[1]
ENGINE_DIR = EXP_DIR.parents[1]
ROOT_DIR = ENGINE_DIR.parent
AUDIT_DIR = ROOT_DIR / "paper" / "audit_bundle_2026-11-20"
TESTS_DIR = ENGINE_DIR / "tests"

LIB_PATH = EXP_DIR / "build" / "liblila_asi_state_centric.so"
ASI_PATH = "/tmp/qwen35_0.8b.asi"

sys.path.insert(0, str(TESTS_DIR))
import bench_strict_bar as bench  # type: ignore

# Load SPANISH_TEXT and ARABIC_TEXT from 03_eval_5000pos_quality.py
_spec3 = importlib.util.spec_from_file_location("item3_eval", AUDIT_DIR / "03_eval_5000pos_quality.py")
assert _spec3 and _spec3.loader
_item3 = importlib.util.module_from_spec(_spec3)
_spec3.loader.exec_module(_item3)

# Load PROMPTS & ctypes helpers from eval_adaptive_and_telemetry.py
_spec_ad = importlib.util.spec_from_file_location("e06_ad", EXP_DIR / "tests" / "eval_adaptive_and_telemetry.py")
assert _spec_ad and _spec_ad.loader
_ad = importlib.util.module_from_spec(_spec_ad)
_spec_ad.loader.exec_module(_ad)


def eval_miss_position(
    lib: ctypes.CDLL,
    sess: ctypes.c_void_p,
    tokens: List[int],
    target_pos: int,
    V: int,
    logits: Any,
) -> Dict[str, Any]:
    """Prefill tokens[0..target_pos-1] via eval_batch, then eval_token at target_pos."""
    lib.lila_asi_session_reset(sess)
    lib.lila_asi_reset_adaptive_stats(sess)
    if target_pos > 0:
        arr = (ctypes.c_int32 * target_pos)(*tokens[:target_pos])
        assert lib.lila_asi_eval_batch(sess, arr, target_pos, 0, logits) == 0
    # Reset stats right before the target position so we measure this exact step
    lib.lila_asi_reset_adaptive_stats(sess)
    t0 = time.perf_counter()
    assert lib.lila_asi_eval_token(sess, int(tokens[target_pos]), target_pos, logits) == 0
    step_ms = (time.perf_counter() - t0) * 1000.0

    rng = ctypes.c_uint64(1)
    st = _ad.AsiSampleStats()
    pred = int(lib.lila_asi_sample_ex(logits, V, ctypes.c_float(0.0), 0, ctypes.c_float(1.0), ctypes.byref(rng), ctypes.byref(st)))
    adst = _ad.AsiAdaptiveStats()
    lib.lila_asi_get_adaptive_stats(sess, ctypes.byref(adst))
    return {
        "pos": target_pos,
        "input_token": int(tokens[target_pos]),
        "pred_top1": pred,
        "top1_logit": round(float(st.top1_logit), 6),
        "top2_logit": round(float(st.top2_logit), 6),
        "sample_margin": round(float(st.margin), 6),
        "sieve_last_margin": round(float(adst.last_margin), 6),
        "used_fallback": int(adst.last_used_fallback),
        "step_ms": round(step_ms, 3),
    }


def main() -> int:
    os.environ["LILA_ASI_SPECULATIVE"] = "0"
    n_threads = 2
    n_gen = 32

    print("[E06-GS] Tokenizing Spanish/Arabic miss texts + 7 multilingual prompts...", flush=True)
    chat_prompts = {k: _ad.chat(v) for k, v in _ad.PROMPTS.items()}
    all_to_tok = dict(chat_prompts)
    all_to_tok["p04_spanish_prose"] = _item3.SPANISH_TEXT.strip()
    all_to_tok["p06_arabic_prose"] = _item3.ARABIC_TEXT.strip()

    tokenized = bench._native_request({
        "op": "tokenize",
        "model_path": bench.DEFAULT_GGUF_PATH,
        "prompts": all_to_tok,
    })

    sp_toks = tokenized["p04_spanish_prose"]
    ar_toks = tokenized["p06_arabic_prose"]
    prompt_names = sorted(chat_prompts.keys())
    print(f"  p04_spanish_prose: {len(sp_toks)} tokens (checking pos 8)", flush=True)
    print(f"  p06_arabic_prose:  {len(ar_toks)} tokens (checking pos 296)", flush=True)

    lib = _ad.load_lib()
    err = ctypes.create_string_buffer(256)
    model = lib.lila_asi_open(ASI_PATH.encode("utf-8"), err, len(err))
    assert model, f"lila_asi_open failed: {err.value.decode()}"

    cfg = _ad.AsiV2ModelConfig()
    assert lib.lila_asi_model_info(model, ctypes.byref(cfg)) == 0
    V = int(cfg.vocab_size)
    logits = (ctypes.c_float * V)()

    # 1. Exact Q6_K baseline on the 2 miss positions + 7 multilingual prompts
    print("\n=== [1/3] Exact Q6_K Baseline (LILA_ASI_LMHEAD_MODE=off) ===", flush=True)
    os.environ["LILA_ASI_LMHEAD_MODE"] = "off"
    os.environ["LILA_ASI_ADAPTIVE_MARGIN"] = "0"
    sess_exact = lib.lila_asi_session_create(model, 1024, n_threads, err, len(err))
    assert sess_exact, f"session_create exact failed: {err.value.decode()}"

    exact_sp8 = eval_miss_position(lib, sess_exact, sp_toks, 8, V, logits)
    exact_ar296 = eval_miss_position(lib, sess_exact, ar_toks, 296, V, logits)
    print(f"  Exact Spanish pos 8:   top1={exact_sp8['pred_top1']} margin={exact_sp8['sample_margin']}", flush=True)
    print(f"  Exact Arabic  pos 296: top1={exact_ar296['pred_top1']} margin={exact_ar296['sample_margin']}", flush=True)

    # Generate exact reference trajectories for the 7 multilingual prompts
    exact_trajectories: Dict[str, List[int]] = {}
    rng = ctypes.c_uint64(0x123456789ABCDEF0)
    lib.lila_asi_reset_adaptive_stats(sess_exact)
    exact_decode_ms_sum = 0.0
    exact_decode_steps = 0
    for name in prompt_names:
        lib.lila_asi_session_reset(sess_exact)
        ptoks = tokenized[name]
        arr = (ctypes.c_int32 * len(ptoks))(*ptoks)
        assert lib.lila_asi_eval_batch(sess_exact, arr, len(ptoks), 0, logits) == 0
        st = _ad.AsiSampleStats()
        tok = int(lib.lila_asi_sample_ex(logits, V, ctypes.c_float(0.0), 0, ctypes.c_float(1.0), ctypes.byref(rng), ctypes.byref(st)))
        gen_toks = [tok]
        pos = len(ptoks)
        for _ in range(n_gen - 1):
            t0 = time.perf_counter()
            assert lib.lila_asi_eval_token(sess_exact, tok, pos, logits) == 0
            exact_decode_ms_sum += (time.perf_counter() - t0) * 1000.0
            exact_decode_steps += 1
            tok = int(lib.lila_asi_sample_ex(logits, V, ctypes.c_float(0.0), 0, ctypes.c_float(1.0), ctypes.byref(rng), ctypes.byref(st)))
            gen_toks.append(tok)
            pos += 1
        exact_trajectories[name] = gen_toks

    exact_adst = _ad.AsiAdaptiveStats()
    lib.lila_asi_get_adaptive_stats(sess_exact, ctypes.byref(exact_adst))
    exact_avg_lmhead_ms = exact_adst.careful_lmhead_ms_sum / max(1, exact_adst.total_steps)
    exact_avg_total_ms = exact_decode_ms_sum / max(1, exact_decode_steps)
    lib.lila_asi_session_free(sess_exact)
    print(f"  Exact Q6_K 7-prompt avg: total={exact_avg_total_ms:.2f} ms/tok, lm_head={exact_avg_lmhead_ms:.2f} ms/tok", flush=True)

    # 2. Real Default Sieve (1bit1024 K=2048) on the 2 miss positions
    print("\n=== [2/3] Default Sieve (1bit1024 K=2048) on the 2 Real Miss Positions ===", flush=True)
    os.environ["LILA_ASI_LMHEAD_MODE"] = "1bit1024"
    os.environ["LILA_ASI_LMHEAD_K"] = "2048"
    os.environ["LILA_ASI_ADAPTIVE_MARGIN"] = "0"
    sess_sieve = lib.lila_asi_session_create(model, 1024, n_threads, err, len(err))
    assert sess_sieve, f"session_create sieve failed: {err.value.decode()}"

    lib.lila_asi_set_adaptive_margin(sess_sieve, ctypes.c_float(0.0))
    sieve_sp8 = eval_miss_position(lib, sess_sieve, sp_toks, 8, V, logits)
    sieve_ar296 = eval_miss_position(lib, sess_sieve, ar_toks, 296, V, logits)
    print(f"  Sieve (m=0) Spanish pos 8:   top1={sieve_sp8['pred_top1']} (exact={exact_sp8['pred_top1']}) sieve_margin={sieve_sp8['sieve_last_margin']}", flush=True)
    print(f"  Sieve (m=0) Arabic  pos 296: top1={sieve_ar296['pred_top1']} (exact={exact_ar296['pred_top1']}) sieve_margin={sieve_ar296['sieve_last_margin']}", flush=True)

    # Build sweep thresholds including exact recovery thresholds (+0.01 above each miss's sieve_margin)
    base_thresholds = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
    for mval in (sieve_sp8["sieve_last_margin"], sieve_ar296["sieve_last_margin"]):
        if mval > 0.0:
            cand = round(mval + 0.01, 3)
            if cand not in base_thresholds:
                base_thresholds.append(cand)
    thresholds = sorted(set(base_thresholds))

    # 3. Sweep thresholds on BOTH the 2 real misses AND the 7 multilingual prompts
    print(f"\n=== [3/3] Adaptive Gear-Shifter Sweep on 1bit1024 K=2048 (thresholds={thresholds}) ===", flush=True)
    sweep_rows: List[Dict[str, Any]] = []
    for th in thresholds:
        lib.lila_asi_set_adaptive_margin(sess_sieve, ctypes.c_float(th))
        sp_res = eval_miss_position(lib, sess_sieve, sp_toks, 8, V, logits)
        ar_res = eval_miss_position(lib, sess_sieve, ar_toks, 296, V, logits)
        sp_recovered = (sp_res["pred_top1"] == exact_sp8["pred_top1"])
        ar_recovered = (ar_res["pred_top1"] == exact_ar296["pred_top1"])

        # Now run 7 multilingual prompts teacher-forced
        lib.lila_asi_reset_adaptive_stats(sess_sieve)
        tf_total = 0
        tf_agree = 0
        dec_ms_sum = 0.0
        for name in prompt_names:
            lib.lila_asi_session_reset(sess_sieve)
            ptoks = tokenized[name]
            ref_gen = exact_trajectories[name]
            arr = (ctypes.c_int32 * len(ptoks))(*ptoks)
            assert lib.lila_asi_eval_batch(sess_sieve, arr, len(ptoks), 0, logits) == 0
            pos = len(ptoks)
            for step in range(len(ref_gen) - 1):
                t0 = time.perf_counter()
                assert lib.lila_asi_eval_token(sess_sieve, ref_gen[step], pos, logits) == 0
                dec_ms_sum += (time.perf_counter() - t0) * 1000.0
                st = _ad.AsiSampleStats()
                pred = int(lib.lila_asi_sample_ex(logits, V, ctypes.c_float(0.0), 0, ctypes.c_float(1.0), ctypes.byref(rng), ctypes.byref(st)))
                if pred == ref_gen[step + 1]:
                    tf_agree += 1
                tf_total += 1
                pos += 1

        adst = _ad.AsiAdaptiveStats()
        lib.lila_asi_get_adaptive_stats(sess_sieve, ctypes.byref(adst))
        tot_s = int(adst.total_steps)
        cr_s = int(adst.cruise_steps)
        cf_s = int(adst.exact_fallback_count)
        fb_pct = 100.0 * cf_s / max(1, tot_s)
        avg_lm_ms = (adst.cruise_lmhead_ms_sum + adst.careful_lmhead_ms_sum) / max(1, tot_s)
        avg_tot_ms = dec_ms_sum / max(1, tf_total)

        row = {
            "adaptive_margin": th,
            "spanish_pos8_recovered": bool(sp_recovered),
            "spanish_pos8_fallback": bool(sp_res["used_fallback"]),
            "spanish_pos8_pred": sp_res["pred_top1"],
            "arabic_pos296_recovered": bool(ar_recovered),
            "arabic_pos296_fallback": bool(ar_res["used_fallback"]),
            "arabic_pos296_pred": ar_res["pred_top1"],
            "misses_recovered_of_2": int(sp_recovered) + int(ar_recovered),
            "multilingual_7_steps": tot_s,
            "cruise_steps": cr_s,
            "careful_fallback_steps": cf_s,
            "fallback_rate_pct": round(fb_pct, 2),
            "multilingual_7_top1_agree": f"{tf_agree}/{tf_total}",
            "avg_lmhead_ms_per_tok": round(avg_lm_ms, 3),
            "avg_total_decode_ms_per_tok": round(avg_tot_ms, 3),
        }
        sweep_rows.append(row)
        print(
            f"  margin={th:5.3f} | sp8_rec={int(sp_recovered)} ar296_rec={int(ar_recovered)} ({row['misses_recovered_of_2']}/2) "
            f"| 7-prompt fallback={fb_pct:6.2f}% ({cf_s}/{tot_s}) "
            f"| lm_head={avg_lm_ms:6.2f} ms/tok | total={avg_tot_ms:6.2f} ms/tok",
            flush=True,
        )

    lib.lila_asi_session_free(sess_sieve)
    lib.lila_asi_close(model)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "asi_path": ASI_PATH,
        "lib_path": str(LIB_PATH),
        "sieve_config": {"mode": "1bit1024", "k": 2048},
        "n_threads": n_threads,
        "exact_baseline": {
            "spanish_pos8": exact_sp8,
            "arabic_pos296": exact_ar296,
            "multilingual_7_avg_lmhead_ms": round(exact_avg_lmhead_ms, 3),
            "multilingual_7_avg_total_ms": round(exact_avg_total_ms, 3),
        },
        "sieve_margin_0_baseline": {
            "spanish_pos8": sieve_sp8,
            "arabic_pos296": sieve_ar296,
        },
        "sweep": sweep_rows,
    }
    out_path = AUDIT_DIR / "06_e06_gear_shifter_real_sieve.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[E06-GS] Wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
