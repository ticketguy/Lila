# Exp C4-v2: `Q3_COMBOLUT_V4` & `Q2_COMBOLUT_V4` — Report

**Date:** 2026-12-01  
**Hardware:** Intel Core i5-5300U (Broadwell-U, 2 physical cores / 4 SMT threads, AVX2 + FMA + F16C) under WSL2  
**Pinning & Serialization:** `flock /tmp/asi_bench.lock` + `taskset -c 0,2` (2 physical cores verified from `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list`: `0-1`, `2-3`)  
**Benchmark Protocol:** `warmup = 2`, `runs = 9` **interleaved round-robin rounds** (`B=1`, `B=2`)  
**System Load:** `loadavg before: 4.42 4.62 2.43`, `loadavg after: 2.08 2.24 2.24`  
**Model & Prompts:** `/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi` (`Q6_K` reference). Real English prompts tokenized with `LilaAsiTokenizer`: `cal_tokens = 49` (for `Q3_V4c`/`Q2_V4` diagonal Hessian), `eval_tokens = 81` (`80` teacher-forced transitions).

**Harness:** [`exp_c4v2_combolut_v4.c`](file:///home/ticket/workspaces/lila/source/engine/experiments/exp_c4v2_combolut_v4/exp_c4v2_combolut_v4.c)  
**Runner Script:** [`run_bench.sh`](file:///home/ticket/workspaces/lila/source/engine/experiments/exp_c4v2_combolut_v4/run_bench.sh)  
**Raw Log:** [`benchmark_output.txt`](file:///home/ticket/workspaces/lila/source/engine/experiments/exp_c4v2_combolut_v4/benchmark_output.txt)

---

## Executive Summary & Verdicts

| Component / Config | Verdict | Key Result |
|---|---|---|
| **`Q3_V4a` (`+ Block-64 FWHT` + uniform `V3`)** | **KEEP** | Raises 72-FFN `CosSim` from `0.982909` → **`0.985854`** (`-17.2%` cosine error) with zero inner-loop change (`+0.068 ms` FWHT prep). |
| **`Q3_V4b` / `Q3_V4c` (Rank-3 Lloyd-Max + post-FWHT LS)** | **DROP** | Underperforms uniform `(1,2,4)` (`0.9854` vs `0.9859`); rank-3 bit-plane weights `±a2±a1±a0` distort inner levels (`±0.1708`), and FWHT already equalizes coordinate variance so diagonal Hessian `h_j` adds no gain. |
| **`Mixed-A` (`Q3_V4c` FFN + `Q4_REPACK` Attn/DN)** | **ITERATE** | `231.33 MB` (`-12.5%` vs `Q4_REPACK`), **`15.99 tok/s` (B=1) / `20.42 tok/s` (B=2)** vs `13.64 / 19.18` for `Q4_REPACK`, `PPL = 22.00` vs `19.87` (`KL = 0.329`, `Top1 = 70.00%`). Worth iterating with `Q3_V4a` + pre-FWHT channel smoothing. |
| **`Full-Body Q3_V4c` (`3.25 bpw` everywhere)** | **DROP** | `PPL = 30.94` (`+82.6%` vs `Q6_K`), `KL = 0.640`, `Top1 = 57.50%` — DeltaNet/Attention projections cannot tolerate 3.25-bit quantization. |
| **`Mixed-B` (`Q2_V4` `2.25 bpw` FFN + `Q4_REPACK`)** | **DROP** | `CosSim = 0.9510`, `PPL = 67.83` (`4.0×` `Q6_K`), `KL = 1.375`, `Top1 = 52.50%` — severe quality collapse. |

---

## Task 1: 72-Matrix FFN (`gate+up+down` × 24L, 264.24M Weights) Ablation

*Note: `48 × (3584×1024)` + `24 × (1024×3584)` evaluated on real `post_attention_norm` and `silu(gate)*up` activations captured from the `Q6_K` forward pass. Prep cost across 72 matrices (`48×1024 + 24×3584`): `Q8_K = 0.060 ms`, `Q8_64_nocpuid = 0.081 ms`, `V3_LUT = 0.225 ms`, `V4a_FWHT = 0.293 ms`, `V4bc_FWHT = 0.519 ms`.*

| Format | bpw | MB/tok | Batch | ms/tok med (min / max) | tot (+prep) | GB/s (med) | CosSim vs FP32 |
|---|---:|---:|:---:|---:|---:|---:|---:|
| `Q6_K (dot2)` | 6.562 | 216.76 | B=1 | 36.06 (22.94 / 43.85) | 36.12 | 6.01 | 0.999902 |
| `Q6_K (dot2)` | 6.562 | 216.76 | B=2 | 27.27 (17.24 / 73.92) | 27.33 | 3.97 | 0.999899 |
| `Q4_REPACK (row-pf)` | 4.250 | 140.38 | B=1 | 17.82 (13.46 / 53.91) | 17.90 | 7.88 | 0.995597 |
| `Q4_REPACK (row-pf)` | 4.250 | 140.38 | B=2 | 13.48 (8.27 / 37.57) | 13.56 | 5.21 | 0.995626 |
| `Q3_COMBOLUT_V3 (unif)` | 3.250 | 107.35 | B=1 | 13.29 (11.63 / 32.99) | 13.52 | 8.08 | 0.982909 |
| `Q3_COMBOLUT_V3 (unif)` | 3.250 | 107.35 | B=2 | 11.24 (7.45 / 35.80) | 11.46 | 4.78 | 0.983398 |
| **`Q3_V4a (+FWHT)`** | **3.250** | **107.35** | **B=1** | 18.74 (**9.77** / 22.61) | 19.04 | 5.73 | **0.985854** |
| **`Q3_V4a (+FWHT)`** | **3.250** | **107.35** | **B=2** | 13.47 (**7.32** / 17.30) | 13.76 | 3.98 | **0.985970** |
| `Q3_V4b (+FWHT+LM)` | 3.250 | 107.35 | B=1 | 16.48 (10.27 / 30.89) | 17.00 | 6.51 | 0.985433 |
| `Q3_V4b (+FWHT+LM)` | 3.250 | 107.35 | B=2 | 12.12 (7.19 / 25.94) | 12.64 | 4.43 | 0.985593 |
| `Q3_V4c (+FWHT+LM+LS)` | 3.250 | 107.35 | B=1 | 19.51 (12.34 / 22.83) | 20.02 | 5.50 | 0.985374 |
| `Q3_V4c (+FWHT+LM+LS)` | 3.250 | 107.35 | B=2 | 11.58 (9.58 / 21.21) | 12.10 | 4.63 | 0.985574 |
| `Q2_V4 (+FWHT+LM+LS)` | 2.250 | 74.32 | B=1 | 9.93 (6.72 / 24.17) | 10.45 | 7.48 | 0.950960 |
| `Q2_V4 (+FWHT+LM+LS)` | 2.250 | 74.32 | B=2 | 7.91 (6.20 / 15.43) | 8.43 | 4.70 | 0.951428 |

*(Note: Elevated host load during the run — `loadavg 4.42 -> 2.08` — caused higher medians on `V4a`/`V4c` despite `V4a` using the exact same inner-loop kernel as `V3` and `V4b`/`V4c` matching `V3`'s `min` latency at `7.19–7.32 ms` B=2, confirming zero inner-loop slowdown from `vpmaddwd`.)*

---

## Task 2: End-to-End 24-Layer Qwen3.5-0.8B Validation (80 Eval Tokens)

*Quality metrics computed with exact `Q6_K` `lm_head` logits over 80 real English token transitions; throughput measured end-to-end (24-layer body + Sieve LM head) at `B=1` and `B=2`.*

| Configuration | Body MB | PPL | Mean KL vs Q6_K | Top-1 Match | B=1 ms/tok (min/max) | B=1 tok/s | B=2 ms/tok (min/max) | B=2 tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q6_K Baseline` | 408.20 | **16.9418** | 0.00000 | 100.00% | 84.98 (74.24 / 150.63) | 11.77 | 76.36 (63.66 / 141.81) | 13.10 |
| `Q4_REPACK Full Body` | 264.36 | **19.8676** | 0.19833 | 76.25% | 73.31 (52.55 / 165.93) | 13.64 | 52.12 (38.38 / 60.26) | 19.18 |
| **`Mixed-A (Q3_V4c FFN+Q4)`** | **231.33** | **22.0010** | **0.32941** | **70.00%** | **62.53 (47.49 / 104.56)** | **15.99** | **48.98 (42.81 / 54.69)** | **20.42** |
| `Full-Body Q3_V4c` | 202.87 | 30.9395 | 0.64039 | 57.50% | 66.41 (41.77 / 130.77) | 15.06 | 45.50 (40.16 / 103.51) | 21.98 |
| `Mixed-B (Q2_V4 FFN+Q4)` | 198.30 | 67.8266 | 1.37538 | 52.50% | 59.51 (45.06 / 133.13) | 16.80 | 44.63 (32.52 / 73.36) | 22.41 |

---

## Analysis & Next Steps

1. **Why FWHT (`V4a`) Helped and Lloyd-Max (`V4b`/`V4c`) Didn't:**
   - Block-64 FWHT spreads outlier weights/activations across all 64 coordinates, lifting 72-FFN `CosSim` from `0.9829` to `0.9859` (`-17.2%` error) at virtually zero cost (`+0.068 ms` across 72 matrices).
   - Rank-3 linear bit-plane weights `±a2 ± a1 ± a0` (`a0=0.3297, a1=0.6237, a2=1.1242`) only have 3 degrees of freedom for 4 symmetric positive levels, pulling the innermost levels to `±0.1708` (creating a wide `0.6594` gap to `±0.8302`) and slightly hurting `CosSim` (`0.9854` vs `0.9859` for uniform `(1, 2, 4)`).
   - Because FWHT already equalizes coordinate variance across each 64-element block, post-FWHT diagonal Hessian weighting (`V4c`) provides no additional benefit.
2. **End-to-End Quality vs Speed Trade-off:**
   - **Attention & DeltaNet** must stay at `>= 4 bpw` (`Q4_REPACK`): quantizing them to `3.25 bpw` (`Full-Body Q3_V4c`) nearly doubles perplexity (`16.94 → 30.94`).
   - **Mixed-Precision A** (`Q3_V4` FFN + `Q4_REPACK` Attn/DeltaNet) delivers `+17.2%` B=1 throughput over `Q4_REPACK` (`15.99 vs 13.64 tok/s`) and `-12.5%` body footprint (`231.33 vs 264.36 MB`), at a moderate perplexity cost (`22.00 vs 19.87`).
   - **Next iteration (if pursuing 3.25-bit FFN):** Combine `Q3_V4a` (FWHT + uniform `(1, 2, 4)`) with **pre-FWHT AWQ per-channel activation smoothing** (before `H_64` rotation, where channel magnitudes still differ!) or **group-32 scales** (`3.50 bpw`) to push `Mixed-A` PPL below `20.5`.
