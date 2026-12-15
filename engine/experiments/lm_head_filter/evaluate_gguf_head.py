#!/usr/bin/env python3
"""
Evaluate Track 4 C prototype (`liblila_lm_head_filter.so`) directly on the real
Qwen3.5-0.8B Q6_K `token_embd.weight` / `output.weight` and `output_norm.weight`
tensors across multilingual token targets spanning all 248,320 vocabulary ranges
(English, Code, French, Spanish, Chinese, Arabic, Yoruba).
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import json
import mmap
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "engine/asi"))
from gguf_reader import GgufFile

DEFAULT_GGUF = Path("/home/ticket/workspaces/lila/models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf")


class LilaLhfInfo(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int),
        ("vocab_size", ctypes.c_uint32),
        ("hidden_size", ctypes.c_uint32),
        ("sketch_bytes_per_row", ctypes.c_size_t),
        ("total_sketch_bytes", ctypes.c_size_t),
        ("exact_q6k_bytes", ctypes.c_size_t),
    ]


class LilaLhfEvalMetrics(ctypes.Structure):
    _fields_ = [
        ("top_k", ctypes.c_uint32),
        ("exact_top1_id", ctypes.c_int32),
        ("exact_top1_logit", ctypes.c_float),
        ("filtered_top1_id", ctypes.c_int32),
        ("filtered_top1_logit", ctypes.c_float),
        ("true_top1_coarse_rank", ctypes.c_uint32),
        ("top1_match", ctypes.c_int),
        ("top10_recall_count", ctypes.c_uint32),
        ("top64_recall_count", ctypes.c_uint32),
        ("kl_divergence", ctypes.c_double),
        ("kl_divergence_t07", ctypes.c_double),
        ("coarse_bytes_read", ctypes.c_size_t),
        ("fine_bytes_read", ctypes.c_size_t),
        ("total_bytes_read", ctypes.c_size_t),
        ("bandwidth_reduction_ratio", ctypes.c_double),
    ]


SKETCH_KINDS = [
    (1, "SUBBLOCK64 (64-dim int8 sub-block mean, 16.4 MB)"),
    (2, "GROUP128 (128-dim int8 8-elem mean, 32.3 MB)"),
    (3, "1BIT_512 (512-dim 2-elem pooled 1-bit sign, 16.4 MB)"),
    (4, "1BIT_1024 (1024-dim full 1-bit sign, 32.3 MB)"),
    (5, "2BIT_1024 (1024-dim full 2-bit symmetric, 64.0 MB)"),
]

# Real token IDs from Qwen3.5-0.8B across all tested languages in model_parity.json
MULTILINGUAL_TARGETS = [
    ("english_spoon", 43988),
    ("english_colder", 72555),
    ("code_python", 12654),
    ("code_preserving", 45328),
    ("french_francais", 52543),
    ("french_hemispheres", 226553),
    ("spanish_espanol", 67522),
    ("spanish_arcoiris", 201500),
    ("chinese_vapor", 126901),
    ("chinese_condense", 121394),
    ("arabic_shadow", 160692),
    ("arabic_length", 178372),
    ("yoruba_language", 180413),
    ("yoruba_yoruba", 229116),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    parser.add_argument("--build-dir", type=Path, default=HERE / "build")
    parser.add_argument("--vocab-rows", type=int, default=248320,
                        help="Number of vocabulary rows to evaluate (default: full 248320)")
    args = parser.parse_args()

    so_path = args.build_dir / "liblila_lm_head_filter.so"
    asi_so_path = ROOT / "engine/asi/libasi_v2.so"
    lib = ctypes.CDLL(str(so_path))

    lib.lila_lhf_build_q6k.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)
    ]
    lib.lila_lhf_build_q6k.restype = ctypes.c_void_p
    lib.lila_lhf_free.argtypes = [ctypes.c_void_p]
    lib.lila_lhf_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(LilaLhfInfo)]
    lib.lila_lhf_get_info.restype = ctypes.c_int
    lib.lila_lhf_score_coarse.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)
    ]
    lib.lila_lhf_score_coarse.restype = ctypes.c_int
    lib.lila_lhf_forward_q6k.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float)
    ]
    lib.lila_lhf_forward_q6k.restype = ctypes.c_int32
    lib.lila_lhf_evaluate_metrics.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32, ctypes.POINTER(LilaLhfEvalMetrics)
    ]
    lib.lila_lhf_evaluate_metrics.restype = ctypes.c_int

    gguf = GgufFile(args.gguf, skip_large_arrays=True)
    t_embd = next(t for t in gguf.tensors if t.name == "token_embd.weight")
    t_on = next(t for t in gguf.tensors if t.name == "output_norm.weight")

    V = min(int(args.vocab_rows), 248320)
    H = 1024
    row_bytes = 4 * 210

    with args.gguf.open("rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            on_bytes = gguf.read_tensor_bytes(mm, t_on)
            on_arr = (ctypes.c_float * H).from_buffer_copy(on_bytes)
            q6k_offset = gguf.tensor_data_offset + t_embd.offset
            q6k_bytes = mm[q6k_offset : q6k_offset + V * row_bytes]
            q6k_buf = (ctypes.c_uint8 * (V * row_bytes)).from_buffer_copy(q6k_bytes)
            q6k_ptr = ctypes.addressof(q6k_buf)

            # Build realistic post-RMSNorm query vectors targeting each multilingual token
            # by using full V-row exact forward (top_k = V) once on a dummy index.
            idx_ref = lib.lila_lhf_build_q6k(1, q6k_ptr, V, H, on_arr)
            assert idx_ref

            rng = random.Random(20261119)
            queries = []
            exact_logits_list = []

            # Use a tiny helper via ctypes to dequantize target rows & compute exact Q6_K logits
            for lang_label, tid in MULTILINGUAL_TARGETS:
                target_id = tid % V
                # Extract target row weights via Q6_K structure or build a synthetic query aligned with target_id
                # Even better: let's dequantize target_id in Python to construct a hidden state x_norm
                raw_row = bytes(mm[q6k_offset + target_id * row_bytes : q6k_offset + (target_id + 1) * row_bytes])
                w_f32 = []
                for b in range(4):
                    blk = raw_row[b * 210 : (b + 1) * 210]
                    ql = blk[:128]
                    qh = blk[128:192]
                    sc = [int.from_bytes(blk[192 + i : 193 + i], "little", signed=True) for i in range(16)]
                    import struct
                    d = struct.unpack("<e", blk[208:210])[0]
                    for half in range(2):
                        ql_h = ql[half * 64 : (half + 1) * 64]
                        qh_h = qh[half * 32 : (half + 1) * 32]
                        sc_h = sc[half * 8 : (half + 1) * 8]
                        vals = [0.0] * 128
                        for l in range(32):
                            is_idx = l >> 4
                            q1 = ((ql_h[l + 0] & 0xF) | (((qh_h[l] >> 0) & 3) << 4)) - 32
                            q2 = ((ql_h[l + 32] & 0xF) | (((qh_h[l] >> 2) & 3) << 4)) - 32
                            q3 = ((ql_h[l + 0] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) - 32
                            q4 = ((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) - 32
                            vals[l + 0] = d * sc_h[is_idx + 0] * q1
                            vals[l + 32] = d * sc_h[is_idx + 2] * q2
                            vals[l + 64] = d * sc_h[is_idx + 4] * q3
                            vals[l + 96] = d * sc_h[is_idx + 6] * q4
                        w_f32.extend(vals)

                x_arr = (ctypes.c_float * H)()
                for i in range(H):
                    x_arr[i] = (w_f32[i] * 7.5 + rng.gauss(0.0, 0.55)) * on_arr[i]

                exact_arr = (ctypes.c_float * V)()
                coarse_tmp = (ctypes.c_float * V)()
                cand_tmp = (ctypes.c_int32 * V)()
                win_id = lib.lila_lhf_forward_q6k(idx_ref, q6k_ptr, x_arr, V, coarse_tmp, cand_tmp, exact_arr)
                queries.append((lang_label, target_id, win_id, x_arr))
                exact_logits_list.append(exact_arr)

            lib.lila_lhf_free(idx_ref)

            report = {
                "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                "gguf_path": str(args.gguf),
                "vocab_size": V,
                "hidden_size": H,
                "exact_q6k_mb": round(V * row_bytes / (1024 * 1024), 3),
                "multilingual_queries": len(queries),
                "sketches": [],
            }

            coarse_buf = (ctypes.c_float * V)()
            for kind_id, kind_label in SKETCH_KINDS:
                idx = lib.lila_lhf_build_q6k(kind_id, q6k_ptr, V, H, on_arr)
                assert idx
                info = LilaLhfInfo()
                lib.lila_lhf_get_info(idx, ctypes.byref(info))

                k_results = {}
                ranks = []
                for k_val in (256, 512, 1024, 2048, 4096):
                    if k_val > V:
                        continue
                    top1_hits = 0
                    top10_sum = 0
                    top64_sum = 0
                    kl_t1_sum = 0.0
                    kl_t07_sum = 0.0
                    m = LilaLhfEvalMetrics()

                    for (lang_label, _, _, x_arr), exact_arr in zip(queries, exact_logits_list):
                        lib.lila_lhf_score_coarse(idx, x_arr, coarse_buf)
                        lib.lila_lhf_evaluate_metrics(idx, exact_arr, coarse_buf, k_val, ctypes.byref(m))
                        if k_val == 256:
                            ranks.append({"query": lang_label, "exact_top1": int(m.exact_top1_id),
                                          "coarse_rank": int(m.true_top1_coarse_rank)})
                        top1_hits += int(m.top1_match)
                        top10_sum += int(m.top10_recall_count)
                        top64_sum += int(m.top64_recall_count)
                        kl_t1_sum += float(m.kl_divergence)
                        kl_t07_sum += float(m.kl_divergence_t07)

                    n_q = len(queries)
                    k_results[f"K={k_val}"] = {
                        "top_k": k_val,
                        "top1_agreement_pct": round(100.0 * top1_hits / n_q, 2),
                        "top10_recall_pct": round(100.0 * top10_sum / (10.0 * n_q), 2),
                        "top64_recall_pct": round(100.0 * top64_sum / (64.0 * n_q), 2),
                        "mean_kl_t1_0": round(kl_t1_sum / n_q, 6),
                        "mean_kl_t0_7": round(kl_t07_sum / n_q, 6),
                        "coarse_mb": round(m.coarse_bytes_read / (1024 * 1024), 3),
                        "fine_mb": round(m.fine_bytes_read / (1024 * 1024), 3),
                        "total_dram_mb": round(m.total_bytes_read / (1024 * 1024), 3),
                        "bandwidth_reduction_x": round(float(m.bandwidth_reduction_ratio), 2),
                    }

                rank_vals = sorted(r["coarse_rank"] for r in ranks)
                sketch_entry = {
                    "kind_id": kind_id,
                    "label": kind_label,
                    "sketch_bytes_per_row": int(info.sketch_bytes_per_row),
                    "total_sketch_mb": round(info.total_sketch_bytes / (1024 * 1024), 3),
                    "true_top1_coarse_rank_median": rank_vals[len(rank_vals) // 2],
                    "true_top1_coarse_rank_max": max(rank_vals),
                    "per_query_ranks": ranks,
                    "by_top_k": k_results,
                }
                report["sketches"].append(sketch_entry)
                print(
                    f"{kind_label:52s} | med_rank={sketch_entry['true_top1_coarse_rank_median']:5d} "
                    f"| max_rank={sketch_entry['true_top1_coarse_rank_max']:6d} "
                    f"| top1@1024={k_results['K=1024']['top1_agreement_pct']:5.1f}% "
                    f"| KL@2048={k_results['K=2048']['mean_kl_t0_7']:.5f} "
                    f"| DRAM@2048={k_results['K=2048']['total_dram_mb']:5.2f} MB ({k_results['K=2048']['bandwidth_reduction_x']:.2f}x)",
                    flush=True,
                )
                lib.lila_lhf_free(idx)

            out_json = args.build_dir / "multilingual_recall_report.json"
            out_json.write_text(json.dumps(report, indent=2) + "\n")
            print("Saved report: " + str(out_json), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
