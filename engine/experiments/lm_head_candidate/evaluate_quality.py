#!/usr/bin/env python3
"""
End-to-end real-model quality & accuracy audit on Qwen3.5-0.8B across the 11
multilingual/code/strict/sampled test cases comparing off (exact Q6_K) vs
1bit512, 1bit1024, and 2bit1024 with K=256, 512, 1024, 2048.

Measures:
  - Teacher-forced top-1 exact agreement (%)
  - Top-64 recall (%) on eval_token steps
  - Mean & max KL divergence on top-64 exact softmax distribution (and full-vocab mass loss)
  - Teacher-forced perplexity ratio (PPL_candidate / PPL_exact)
  - Greedy free-running match length across all languages
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from engine.tests import bench_strict_bar as bench

CAND_LIB = HERE / "build" / "liblila_asi_candidate.so"

PROMPTS = {
    "english_general": "Explain why a metal spoon feels colder than a wooden spoon at the same room temperature.",
    "french": "Explique en français pourquoi les saisons sont différentes entre les hémisphères nord et sud.",
    "spanish": "Explica en español cómo se forma un arcoíris y por qué muestra varios colores.",
    "yoruba": "Dáhùn ní èdè Yorùbá: ṣàlàyé bí a ṣe lè pa omi mọ́ nígbà tí òjò kò rọ̀.",
    "arabic": "اشرح بالعربية لماذا يتغير طول الظل خلال اليوم.",
    "chinese": "请用中文解释为什么空气中的水蒸气会在冷玻璃上凝结。",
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


class AsiLib:
    def __init__(self, so_path: Path):
        self.lib = ctypes.CDLL(str(so_path))
        self.lib.lila_asi_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        self.lib.lila_asi_open.restype = ctypes.c_void_p
        self.lib.lila_asi_close.argtypes = [ctypes.c_void_p]
        self.lib.lila_asi_model_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(AsiV2ModelConfig)]
        self.lib.lila_asi_model_info.restype = ctypes.c_int
        self.lib.lila_asi_session_create.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t
        ]
        self.lib.lila_asi_session_create.restype = ctypes.c_void_p
        self.lib.lila_asi_session_free.argtypes = [ctypes.c_void_p]
        self.lib.lila_asi_session_reset.argtypes = [ctypes.c_void_p]
        self.lib.lila_asi_eval_batch.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float)
        ]
        self.lib.lila_asi_eval_batch.restype = ctypes.c_int
        self.lib.lila_asi_eval_token.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)
        ]
        self.lib.lila_asi_eval_token.restype = ctypes.c_int
        self.lib.lila_asi_sample.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_float,
            ctypes.c_uint32, ctypes.c_float, ctypes.POINTER(ctypes.c_uint64)
        ]
        self.lib.lila_asi_sample.restype = ctypes.c_int32


def build_cases(gguf_path: str, n_gen: int) -> list[dict[str, Any]]:
    prompts = {name: chat(text) for name, text in PROMPTS.items()}
    prompts["strict_t1"] = bench.T1_PROMPT
    prompts["strict_t2"] = bench.T1_PROMPT + bench.T2_DELTA
    tokens = bench._native_request({"op": "tokenize", "model_path": gguf_path, "prompts": prompts})
    cases = [
        {"name": name, "tokens": ids, "n_gen": n_gen, "temperature": 0.0, "diverge_step": -1}
        for name, ids in tokens.items()
    ]
    cases.append({
        "name": "sampled_english",
        "tokens": tokens["english_general"],
        "n_gen": n_gen,
        "temperature": 0.7,
        "diverge_step": -1,
    })
    cases.append({
        "name": "forced_cache_divergence",
        "tokens": tokens["strict_t1"],
        "n_gen": n_gen,
        "temperature": 0.0,
        "diverge_step": 16,
    })
    return cases


def exact_step_summary(logits: np.ndarray, target_id: int | None = None) -> dict[str, Any]:
    """Summarize exact logits: top1, top64 IDs & probs, full logsumexp."""
    top64_unsorted = np.argpartition(logits, -64)[-64:]
    top64_ids = top64_unsorted[np.argsort(-logits[top64_unsorted])]
    top64_logits = logits[top64_ids].astype(np.float64)

    max_l = float(np.max(top64_logits))
    # Full softmax log-partition at T=1.0
    lse_full = max_l + float(np.log(np.sum(np.exp(logits.astype(np.float64) - max_l))))
    # Top-64 normalized probabilities (exact softmax restricted to top-64)
    exp64 = np.exp(top64_logits - max_l)
    p64_renorm = exp64 / float(np.sum(exp64))
    # Full-vocab probabilities of the top-64 items
    p64_full = np.exp(top64_logits - lse_full)

    return {
        "top1_id": int(top64_ids[0]),
        "top64_ids": top64_ids.astype(np.int32),
        "p64_renorm": p64_renorm,
        "p64_full": p64_full,
        "lse_full": lse_full,
        "max_l": max_l,
        "target_id": target_id,
        "target_nll": (lse_full - float(logits[target_id])) if target_id is not None else 0.0,
    }


def eval_cand_step_metrics(cand_logits: np.ndarray, ref: dict[str, Any], target_id: int) -> dict[str, Any]:
    top1_cand = int(np.argmax(cand_logits))
    top1_match = 1 if top1_cand == ref["top1_id"] else 0

    kept_mask = cand_logits > -1e29
    top64_ids = ref["top64_ids"]
    top64_kept = kept_mask[top64_ids]
    top64_recall = int(np.sum(top64_kept))

    # Top-64 exact softmax KL(P_top64 || Q_top64) at T=1.0 and T=0.7
    cand_64_logits = cand_logits[top64_ids].astype(np.float64)
    if np.any(top64_kept):
        m_c = float(np.max(cand_64_logits[top64_kept]))
        q_unnorm = np.where(top64_kept, np.exp(cand_64_logits - m_c), 0.0)
        q64 = q_unnorm / float(np.sum(q_unnorm))
        q_unnorm_07 = np.where(top64_kept, np.exp((cand_64_logits - m_c) / 0.7), 0.0)
        q64_07 = q_unnorm_07 / float(np.sum(q_unnorm_07))
    else:
        q64 = np.full(64, 1.0 / 64.0)
        q64_07 = np.full(64, 1.0 / 64.0)
    p64 = ref["p64_renorm"]
    p64_07_raw = np.exp((np.log(np.maximum(p64, 1e-30))) / 0.7)
    p64_07 = p64_07_raw / float(np.sum(p64_07_raw))
    kl_top64 = float(np.sum(p64 * np.log(np.maximum(p64, 1e-30) / np.maximum(q64, 1e-12))))
    kl_top64_t07 = float(np.sum(p64_07 * np.log(np.maximum(p64_07, 1e-30) / np.maximum(q64_07, 1e-12))))

    # Full-vocab mass loss over all kept rows: -log(sum_{i in S} P_exact(i))
    kept_logits = cand_logits[kept_mask].astype(np.float64)
    max_k = float(np.max(kept_logits)) if kept_logits.size > 0 else 0.0
    lse_cand = max_k + float(np.log(np.sum(np.exp(kept_logits - max_k))))
    kl_mass_loss = max(0.0, ref["lse_full"] - lse_cand)

    # Candidate NLL on teacher-forced target token
    target_kept = bool(kept_mask[target_id])
    if target_kept:
        nll_cand = lse_cand - float(cand_logits[target_id])
    else:
        nll_cand = max(ref["target_nll"], math.log(float(cand_logits.shape[0])))

    return {
        "top1_match": top1_match,
        "top64_recall": top64_recall,
        "kl_top64": kl_top64,
        "kl_top64_t07": kl_top64_t07,
        "kl_mass_loss": kl_mass_loss,
        "nll_cand": nll_cand,
        "target_kept": target_kept,
    }


def run_exact_baseline(api: AsiLib, model: ctypes.c_void_p, vocab_size: int,
                       cases: list[dict[str, Any]], n_threads: int) -> dict[str, Any]:
    os.environ["LILA_ASI_LMHEAD_MODE"] = "off"
    os.environ["LILA_ASI_SPECULATIVE"] = "0"
    err = ctypes.create_string_buffer(512)
    sess = api.lib.lila_asi_session_create(model, 2048, n_threads, err, len(err))
    if not sess:
        raise RuntimeError(err.value.decode())

    logits_buf = (ctypes.c_float * vocab_size)()
    logits_np = np.ctypeslib.as_array(logits_buf)
    baseline: dict[str, Any] = {}

    try:
        for case in cases:
            name = case["name"]
            p_ids = case["tokens"]
            n_gen = case["n_gen"]
            temp = float(case["temperature"])
            div = int(case["diverge_step"])

            api.lib.lila_asi_session_reset(sess)
            arr = (ctypes.c_int32 * len(p_ids))(*p_ids)
            if api.lib.lila_asi_eval_batch(sess, arr, len(p_ids), 0, logits_buf) != 0:
                raise RuntimeError(f"eval_batch failed on {name}")

            rng = ctypes.c_uint64(0x9586920913856)
            gen_ids: list[int] = []
            step_refs: list[dict[str, Any]] = []

            for step in range(n_gen):
                nxt = int(api.lib.lila_asi_sample(logits_buf, vocab_size, temp, 40, 0.9, ctypes.byref(rng)))
                if step == div:
                    nxt = (nxt + 1) % vocab_size
                gen_ids.append(nxt)
                if step > 0:
                    # step_refs[k] aligns with eval_token step k (predicting gen_ids[step])
                    step_refs.append(exact_step_summary(logits_np, target_id=nxt))

                if step + 1 < n_gen:
                    pos = len(p_ids) + step
                    if api.lib.lila_asi_eval_token(sess, nxt, pos, logits_buf) != 0:
                        raise RuntimeError(f"eval_token failed on {name} step={step}")

            baseline[name] = {
                "tokens": p_ids,
                "gen_ids": gen_ids,
                "step_refs": step_refs,  # length n_gen - 1 (all eval_token steps)
            }
    finally:
        api.lib.lila_asi_session_free(sess)
    return baseline


def eval_config(api: AsiLib, model: ctypes.c_void_p, vocab_size: int,
                cases: list[dict[str, Any]], baseline: dict[str, Any],
                mode: str, k_val: int, n_threads: int) -> dict[str, Any]:
    os.environ["LILA_ASI_LMHEAD_MODE"] = mode
    os.environ["LILA_ASI_LMHEAD_K"] = str(k_val)
    os.environ["LILA_ASI_SPECULATIVE"] = "0"
    err = ctypes.create_string_buffer(512)
    t_init0 = time.perf_counter()
    sess = api.lib.lila_asi_session_create(model, 2048, n_threads, err, len(err))
    init_s = time.perf_counter() - t_init0
    if not sess:
        raise RuntimeError(err.value.decode())

    logits_buf = (ctypes.c_float * vocab_size)()
    logits_np = np.ctypeslib.as_array(logits_buf)

    total_tf_steps = 0
    total_top1_hits = 0
    total_top64_recall = 0
    kl_top64_vals: list[float] = []
    kl_top64_t07_vals: list[float] = []
    kl_mass_vals: list[float] = []
    nll_exact_sum = 0.0
    nll_cand_sum = 0.0
    steps_valid10 = 0
    nll_exact_valid10 = 0.0
    nll_cand_valid10 = 0.0
    dropped_targets = 0
    case_reports: dict[str, Any] = {}

    try:
        for case in cases:
            name = case["name"]
            p_ids = case["tokens"]
            n_gen = case["n_gen"]
            temp = float(case["temperature"])
            div = int(case["diverge_step"])
            base_gen = baseline[name]["gen_ids"]
            step_refs = baseline[name]["step_refs"]

            # 1. Free-running pass
            api.lib.lila_asi_session_reset(sess)
            arr = (ctypes.c_int32 * len(p_ids))(*p_ids)
            if api.lib.lila_asi_eval_batch(sess, arr, len(p_ids), 0, logits_buf) != 0:
                raise RuntimeError(f"eval_batch failed on {name}")

            rng = ctypes.c_uint64(0x9586920913856)
            cand_gen: list[int] = []
            free_match_len = 0
            diverged = False
            tf_metrics: list[dict[str, Any]] = []

            for step in range(n_gen):
                nxt = int(api.lib.lila_asi_sample(logits_buf, vocab_size, temp, 40, 0.9, ctypes.byref(rng)))
                if step == div:
                    nxt = (nxt + 1) % vocab_size
                cand_gen.append(nxt)
                if not diverged:
                    if nxt == base_gen[step]:
                        free_match_len += 1
                    else:
                        diverged = True

                # If we haven't diverged yet, this eval_token step had identical input history!
                if step > 0 and not (diverged and step > free_match_len):
                    # Wait: step is 1..free_match_len -> input history up to step-1 matched!
                    # Actually, if divergence happened AT step, history up to step-1 STILL matched,
                    # so logits at `step` are exact teacher-forced logits for `step`!
                    pass

                if step > 0 and (not diverged or step == free_match_len):
                    tf_metrics.append(eval_cand_step_metrics(logits_np, step_refs[step - 1], base_gen[step]))

                if step + 1 < n_gen:
                    pos = len(p_ids) + step
                    if api.lib.lila_asi_eval_token(sess, nxt, pos, logits_buf) != 0:
                        raise RuntimeError(f"eval_token failed on {name} step={step}")

            # 2. If free-running diverged before the end, complete teacher-forced evaluation
            if len(tf_metrics) < n_gen - 1:
                resume_step = len(tf_metrics) + 1  # step index in 1..n_gen-1 whose logits we still need
                api.lib.lila_asi_session_reset(sess)
                prefix_seq = p_ids + base_gen[:resume_step]
                arr_pf = (ctypes.c_int32 * len(prefix_seq))(*prefix_seq)
                # Evaluate prompt + base_gen[:resume_step-1] in batch, then step resume_step-1 by token!
                #Wait: batch size len(prefix_seq)-1 gives last logits at pos len(prefix_seq)-2;
                #Actually batch(prefix_seq) updates state through base_gen[resume_step-1] and outputs logits for step `resume_step`!
                #Wait: when resume_step >= 1, eval_batch(prefix_seq) runs exact Q6_K on the last token, which is base_gen[resume_step-1]!
                #To get *filtered* eval_token logits for `resume_step`, batch up to `resume_step - 1` and call eval_token for `base_gen[resume_step - 1]`!
                batch_prefix = p_ids + base_gen[: resume_step - 1]
                arr_bp = (ctypes.c_int32 * len(batch_prefix))(*batch_prefix)
                if api.lib.lila_asi_eval_batch(sess, arr_bp, len(batch_prefix), 0, logits_buf) != 0:
                    raise RuntimeError("teacher-forced batch prefix failed")
                for step in range(resume_step, n_gen):
                    prev_tok = base_gen[step - 1]
                    pos = len(p_ids) + (step - 1)
                    if api.lib.lila_asi_eval_token(sess, prev_tok, pos, logits_buf) != 0:
                        raise RuntimeError("teacher-forced eval_token failed")
                    tf_metrics.append(eval_cand_step_metrics(logits_np, step_refs[step - 1], base_gen[step]))

            assert len(tf_metrics) == n_gen - 1
            c_top1 = sum(m["top1_match"] for m in tf_metrics)
            c_rec64 = sum(m["top64_recall"] for m in tf_metrics)
            c_kl64 = [m["kl_top64"] for m in tf_metrics]
            c_kl64_07 = [m["kl_top64_t07"] for m in tf_metrics]
            c_klm = [m["kl_mass_loss"] for m in tf_metrics]
            c_nll_ex = sum(r["target_nll"] for r in step_refs)
            c_nll_ca = sum(m["nll_cand"] for m in tf_metrics)
            c_drop = sum(0 if m["target_kept"] else 1 for m in tf_metrics)

            total_tf_steps += (n_gen - 1)
            total_top1_hits += c_top1
            total_top64_recall += c_rec64
            kl_top64_vals.extend(c_kl64)
            kl_top64_t07_vals.extend(c_kl64_07)
            kl_mass_vals.extend(c_klm)
            nll_exact_sum += c_nll_ex
            nll_cand_sum += c_nll_ca
            if name != "forced_cache_divergence":
                steps_valid10 += (n_gen - 1)
                nll_exact_valid10 += c_nll_ex
                nll_cand_valid10 += c_nll_ca
            dropped_targets += c_drop

            case_reports[name] = {
                "prompt_len": len(p_ids),
                "n_eval_token_steps": n_gen - 1,
                "tf_top1_agree": c_top1,
                "tf_top1_pct": round(100.0 * c_top1 / (n_gen - 1), 2),
                "top64_recall_pct": round(100.0 * c_rec64 / (64.0 * (n_gen - 1)), 2),
                "mean_kl_top64": round(float(np.mean(c_kl64)), 6),
                "max_kl_top64": round(float(np.max(c_kl64)), 6),
                "mean_kl_top64_t07": round(float(np.mean(c_kl64_07)), 6),
                "max_kl_top64_t07": round(float(np.max(c_kl64_07)), 6),
                "mean_kl_mass_loss": round(float(np.mean(c_klm)), 6),
                "ppl_ratio": round(math.exp((c_nll_ca - c_nll_ex) / (n_gen - 1)), 6),
                "free_running_match_len": free_match_len,
                "free_running_total": n_gen,
                "dropped_targets": c_drop,
            }
    finally:
        api.lib.lila_asi_session_free(sess)

    return {
        "mode": mode,
        "top_k": k_val,
        "session_init_s": round(init_s, 3),
        "total_eval_token_steps": total_tf_steps,
        "tf_top1_agree": total_top1_hits,
        "tf_top1_pct": round(100.0 * total_top1_hits / total_tf_steps, 3),
        "top64_recall_pct": round(100.0 * total_top64_recall / (64.0 * total_tf_steps), 3),
        "mean_kl_top64": round(float(np.mean(kl_top64_vals)), 6),
        "max_kl_top64": round(float(np.max(kl_top64_vals)), 6),
        "mean_kl_top64_t07": round(float(np.mean(kl_top64_t07_vals)), 6),
        "max_kl_top64_t07": round(float(np.max(kl_top64_t07_vals)), 6),
        "mean_kl_mass_loss": round(float(np.mean(kl_mass_vals)), 6),
        "max_kl_mass_loss": round(float(np.max(kl_mass_vals)), 6),
        "ppl_exact": round(math.exp(nll_exact_sum / total_tf_steps), 4),
        "ppl_candidate": round(math.exp(nll_cand_sum / total_tf_steps), 4),
        "ppl_ratio": round(math.exp((nll_cand_sum - nll_exact_sum) / total_tf_steps), 6),
        "ppl_exact_valid10": round(math.exp(nll_exact_valid10 / steps_valid10), 4),
        "ppl_candidate_valid10": round(math.exp(nll_cand_valid10 / steps_valid10), 4),
        "ppl_ratio_valid10": round(math.exp((nll_cand_valid10 - nll_exact_valid10) / steps_valid10), 6),
        "dropped_targets": dropped_targets,
        "min_free_match": min(c["free_running_match_len"] for c in case_reports.values()),
        "exact_free_cases": sum(1 for c in case_reports.values() if c["free_running_match_len"] == c["free_running_total"]),
        "cases": case_reports,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asi", default=bench.DEFAULT_ASI_PATH)
    parser.add_argument("--gguf", default=bench.DEFAULT_GGUF_PATH)
    parser.add_argument("--n-gen", type=int, default=64)
    parser.add_argument("--n-threads", type=int, default=2)
    parser.add_argument("--modes", default="1bit512,1bit1024,2bit1024")
    parser.add_argument("--ks", default="256,512,1024,2048")
    parser.add_argument("--json-out", type=Path, default=HERE / "build" / "quality_audit.json")
    args = parser.parse_args()

    api = AsiLib(CAND_LIB)
    err = ctypes.create_string_buffer(512)
    model = api.lib.lila_asi_open(args.asi.encode(), err, len(err))
    if not model:
        raise RuntimeError(err.value.decode())

    cfg = AsiV2ModelConfig()
    if api.lib.lila_asi_model_info(model, ctypes.byref(cfg)) != 0:
        raise RuntimeError("model_info failed")
    vocab_size = int(cfg.vocab_size)

    cases = build_cases(args.gguf, args.n_gen)
    print(f"Running exact Q6_K baseline across {len(cases)} cases x {args.n_gen} steps...", flush=True)
    baseline = run_exact_baseline(api, model, vocab_size, cases, args.n_threads)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    ks = [int(x.strip()) for x in args.ks.split(",") if x.strip()]

    results = []
    for mode in modes:
        for k_val in ks:
            r = eval_config(api, model, vocab_size, cases, baseline, mode, k_val, args.n_threads)
            results.append(r)
            print(
                f"{mode:9s} K={k_val:4d} | TF_top1={r['tf_top1_pct']:6.2f}% ({r['tf_top1_agree']}/{r['total_eval_token_steps']}) "
                f"| recall@64={r['top64_recall_pct']:6.2f}% | KL64={r['mean_kl_top64']:.5f}/{r['max_kl_top64']:.5f} "
                f"| KL64_T07={r['mean_kl_top64_t07']:.5f}/{r['max_kl_top64_t07']:.5f} "
                f"| PPL10={r['ppl_ratio_valid10']:.6f} PPL11={r['ppl_ratio']:.6f} | free={r['exact_free_cases']}/{len(cases)} (min={r['min_free_match']}/{args.n_gen})",
                flush=True,
            )

    api.lib.lila_asi_close(model)

    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "asi_path": args.asi,
        "candidate_lib": str(CAND_LIB),
        "n_gen": args.n_gen,
        "n_threads": args.n_threads,
        "n_cases": len(cases),
        "case_names": [c["name"] for c in cases],
        "results": results,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n")
    print("Saved quality audit: " + str(args.json_out), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
