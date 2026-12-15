#!/usr/bin/env python3
"""
Probe 3: Sieve Cold KV Recall & Q4 Fidelity (L=2048, head_dim=256, n_kv_heads=2).
Tests raw 1-bit sign vs Hadamard-rotated 1-bit sign vs 16-token page-grouped index
(with & without 4 sink + 64 recent local tokens), plus Q4_0 KV quantization cosine.
"""

import json
import math
import os
import numpy as np

OUT_DIR = "/home/ticketlabs/workspaces/lila/source/engine/experiments/exp_v28_probes"


def walsh_hadamard_256(x):
    # Fast orthogonal WHT for last dim = 256
    h = x.copy()
    step = 1
    while step < 256:
        h = h.reshape(*x.shape[:-1], -1, step * 2)
        a = h[..., :step]
        b = h[..., step:]
        h = np.concatenate([a + b, a - b], axis=-1)
        step *= 2
    return h.reshape(x.shape) / 16.0


def q4_0_quant_dequant(x):
    # x: [..., 256] -> blocks of 32
    orig_shape = x.shape
    xb = x.reshape(-1, 32)
    absmax = np.max(np.abs(xb), axis=1, keepdims=True)
    d = absmax / 7.0
    d_safe = np.where(d > 0, d, 1.0)
    q = np.clip(np.round(xb / d_safe) + 8, 0, 15) - 8
    return (q * d).reshape(orig_shape)


def cosine(a, b):
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb + 1e-12))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(42)
    L = 2048
    D = 256
    n_queries = 32

    # Keys with realistic channel outliers (8 outlier dims ~8x std)
    K = rng.standard_normal((L, D)).astype(np.float32) * 0.5
    outlier_dims = rng.choice(D, size=8, replace=False)
    K[:, outlier_dims] *= 8.0
    V = rng.standard_normal((L, D)).astype(np.float32)

    # Plant 8 needle tokens at random mid-context positions
    needle_pos = [120, 350, 610, 890, 1140, 1410, 1680, 1900]
    Q = rng.standard_normal((n_queries, D)).astype(np.float32) * 0.5
    Q[:, outlier_dims] *= 4.0
    for qi in range(n_queries):
        np_idx = needle_pos[qi % len(needle_pos)]
        # Make query strongly align with its needle key + small noise
        Q[qi] = 0.85 * K[np_idx] / (np.linalg.norm(K[np_idx]) + 1e-9) * 12.0 + 0.15 * Q[qi]

    # Exact FP16-like reference scores and attention outputs
    K_q4 = q4_0_quant_dequant(K)
    V_q4 = q4_0_quant_dequant(V)

    # 1-bit sign sketches (raw vs Hadamard)
    K_raw_sign = np.where(K >= 0, 1.0, -1.0).astype(np.float32)
    Q_raw_sign = np.where(Q >= 0, 1.0, -1.0).astype(np.float32)

    K_had = walsh_hadamard_256(K)
    Q_had = walsh_hadamard_256(Q)
    K_had_sign = np.where(K_had >= 0, 1.0, -1.0).astype(np.float32)
    Q_had_sign = np.where(Q_had >= 0, 1.0, -1.0).astype(np.float32)

    # 16-token page-grouped Hadamard centroid sign
    page_sz = 16
    n_pages = L // page_sz
    K_page_had = K_had.reshape(n_pages, page_sz, D).mean(axis=1)
    K_page_sign = np.where(K_page_had >= 0, 1.0, -1.0).astype(np.float32)

    methods = ["raw_1bit", "hadamard_1bit", "page16_had_1bit", "page16_had_1bit_sink4_win64"]
    Ks = [16, 32, 64]
    stats = {m: {str(k): {"top16_recall": [], "needle_recall": [], "attn_cos_q4": []} for k in Ks} for m in methods}
    q4_only_cos = []

    scale = 1.0 / math.sqrt(D)
    for qi in range(n_queries):
        q = Q[qi]
        scores_exact = (K @ q) * scale
        probs_exact = np.exp(scores_exact - np.max(scores_exact))
        probs_exact /= np.sum(probs_exact)
        out_exact = probs_exact @ V

        # Q4_0 full cache baseline
        sc_q4 = (K_q4 @ q) * scale
        pr_q4 = np.exp(sc_q4 - np.max(sc_q4))
        pr_q4 /= np.sum(pr_q4)
        q4_only_cos.append(cosine(out_exact, pr_q4 @ V_q4))

        true_top16 = set(np.argsort(scores_exact)[-16:].tolist())
        target_needle = needle_pos[qi % len(needle_pos)]

        s_raw = K_raw_sign @ Q_raw_sign[qi]
        s_had = K_had_sign @ Q_had_sign[qi]
        s_page = K_page_sign @ Q_had_sign[qi]

        for k in Ks:
            for m in methods:
                if m == "raw_1bit":
                    sel = set(np.argsort(s_raw)[-k:].tolist())
                elif m == "hadamard_1bit":
                    sel = set(np.argsort(s_had)[-k:].tolist())
                elif m == "page16_had_1bit":
                    np_take = max(1, k // page_sz)
                    pages = np.argsort(s_page)[-np_take:]
                    sel = {int(p * page_sz + j) for p in pages for j in range(page_sz)}
                else:
                    # 4 sink + 64 recent local + top pages for remaining budget
                    sel = set(range(4)) | set(range(L - 64, L))
                    np_take = max(1, k // page_sz)
                    pages = np.argsort(s_page)[-np_take:]
                    for p in pages:
                        for j in range(page_sz):
                            sel.add(int(p * page_sz + j))

                idx = sorted(sel)
                stats[m][str(k)]["top16_recall"].append(len(true_top16 & sel) / 16.0)
                stats[m][str(k)]["needle_recall"].append(1.0 if target_needle in sel else 0.0)
                sc_sub = (K_q4[idx] @ q) * scale
                pr_sub = np.exp(sc_sub - np.max(sc_sub))
                pr_sub /= np.sum(pr_sub)
                out_sub = pr_sub @ V_q4[idx]
                stats[m][str(k)]["attn_cos_q4"].append(cosine(out_exact, out_sub))

    summary = {"q4_0_full_kv_attn_cos": round(float(np.mean(q4_only_cos)), 5), "methods": {}}
    for m in methods:
        summary["methods"][m] = {}
        for k in Ks:
            d = stats[m][str(k)]
            summary["methods"][m][f"K={k}"] = {
                "top16_recall": round(float(np.mean(d["top16_recall"])), 4),
                "needle_recall": round(float(np.mean(d["needle_recall"])), 4),
                "attn_cos_q4": round(float(np.mean(d["attn_cos_q4"])), 4),
            }

    with open(f"{OUT_DIR}/probe3_sieve_kv.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
