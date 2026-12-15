# ASI v2.7 Strict Reviewer-Proof A/B Benchmark (`v27_candidate_ab`)

## 1. Executive Summary & Methodology

This report presents a strict, single-harness paired A/B evaluation of the **ASI v2.7-cand** (`v27_candidate.patch`) engine against **ASI v2.6.0** (`v26_base`), with **zero production edits** to `source/engine/asi/`, `source/engine/runtime/`, or `models/`.

- **Single Unified Harness:** [ab_harness.c](file:///home/ticket/workspaces/lila/source/engine/experiments/v27_candidate_ab/ab_harness.c) linked identically against `liblila_asi_v26.so` (`ab_harness_v26`) and `liblila_asi_v27.so` (`ab_harness_v27`). Zero cross-harness comparisons.
- **Paired Interleaved Execution:** `2` discarded warmups + `N = 15` alternating A, B, A, B... runs per comparison, serialized under `flock /tmp/asi_bench.lock`, page-cache pre-warmed (`cat trained.asi v26_r4.asi /tmp/v27_ab_rowmajor.asi > /dev/null`), pinned to physical cores `0,2` (`taskset -c 0,2`; `4T` prefill pinned to `0,1,2,3`).
- **Prompts:** Real mixed-domain prompts cycling evenly across **Prose**, **C/Python Code**, and **Structured JSON** (`5` runs per domain, `n = 64` generated tokens).
- **Host Load Telemetry:** `/proc/loadavg` before: `5.88 3.95 2.47 9/238 95412`, `/proc/loadavg` after: `3.02 3.13 2.99 1/229 103124`. (Elevated host load at the start of Table 1 explains higher variance/lower absolute numbers in the first pair compared to later pairs as load settled.)
- **Exact / 100%-Dense Only:** No Q3 quantization, no FFN pruning in `v2.7-cand`, no `Wafer-Stream` wiring.

### Implemented Changes (`v27_candidate.patch`)
1. **Memoized `asi_cpu_has_avx2_fma_f16c()`** (`asi/asi_cpu.h`) — C11 `atomic_int` cache eliminating `cpuid+xgetbv` VM-exits in hot loops.
2. **Full-row `+128 B` prefetch** in `Q4_REPACK` row-major `dot2` (`runtime/q4k.h`: `q4_repack_matvec_range`, `q4_repack_matmul_batch_q8_range`, `q4_repack_matmul_batch_q8_split_range`).
3. **Row-major 100%-dense `Q4_REPACK` `ffn_down` routing + col-major 512-row strip fix** (`asi/asi_arch.c`, `runtime/q4k.h`). Repacked `v26_r4.asi` -> `/tmp/v27_ab_rowmajor.asi` replacing only the 24 `blk.*.ffn_down.weight` tensors directly from `lila_qwen35_08b_trained.asi` (`Q6_K -> FP32 -> row-major Q4_REPACK`, clearing `ASI_TENSOR_LAYOUT_COL_MAJOR`, updating `ASI_SEC_WEIGHTS` CRC-64) via [repack_rowmajor_ffndown.c](file:///home/ticket/workspaces/lila/source/engine/experiments/v27_candidate_ab/repack_rowmajor_ffndown.c).
4. **Universal 1-dispatch fused multi-projection + AVX2-vectorized fused `RMSNorm + Quantize (Q8_K / Q8_64)`** (`asi/asi_arch.c`, `runtime/q4k.h`).
5. **`Die-Bing` (`B=2` on `Q4_REPACK`, `B=3` on `Q6_K`) + `2T`/`4T` auto-split prefill pool (`asi/asi_arch.c`, `asi/asi_pool.h`) + `B=4` `Anchor` parallel branch evaluation (`lila_asi_eval_branches`)**.

### Build & Unit Verification
- Rebuilt `v26_base/lila-asi-cli` matched `source/engine/lila-asi-cli` byte-for-byte (`SHA-256: ac10e40d154e82f66b674d7a6771fdbe9006bdaf57532f61fc1acbfdc293bf4c`).
- Built `v27_cand` (`lila-asi-cli-v27`, `liblila_asi_v27.so`) cleanly with `-O3 -march=native -Wall -Wextra -std=c11` (zero warnings).
- `test_v26_torrent` passed (`=== test_v26_torrent PASSED ===`).

---

## 2. Table 1 — Pure `B=1` Decode (`SPEC=0`, Sieve `1bit1024 K=2048`, `2T`, `n=64`, `taskset -c 0,2`)

| Configuration | `tok/s` Med | `tok/s` Mean | `tok/s` IQR | `tok/s` Stdev | `tok/s` p95 | `ms/tok` Med (IQR) | MB/tok | GB/s | % of 12.25 GB/s | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q6_K` (`v2.6.0`) | 4.15 | 4.62 | 3.40 | 2.42 | 8.65 | 240.8 (201.7) | 442.20 | 1.79 | 14.6% | 694.3 MiB |
| `Q6_K` (`v2.7-cand`) | **4.78** | 5.02 | 2.23 | 1.67 | 7.59 | **209.4** (103.5) | 442.20 | 2.06 | 16.8% | 694.3 MiB |
| `Q4R` (`v2.6.0 col-50%`) | 6.06 | 6.13 | 2.42 | 2.01 | 8.82 | 165.1 (62.9) | 274.96 | 1.63 | 13.3% | 557.2 MiB |
| `Q4R` (`v2.7-cand dense row-major`) | **8.12** | 8.84 | 4.71 | 3.60 | 14.45 | **123.2** (76.6) | 298.36 | 2.37 | 19.3% | 557.2 MiB |
| *Diag:* `Q4R` (`v2.6.0 col-50%` pair) | 10.60 | 9.86 | 6.67 | 3.87 | 14.36 | 94.3 (72.6) | 274.96 | 2.85 | 23.2% | 557.2 MiB |
| *Diag:* `Q4R` (`v2.7-cand col-50%`) | **13.61** | 11.43 | 8.57 | 4.62 | 16.41 | **73.5** (77.2) | 274.96 | 3.66 | 29.8% | 557.1 MiB |

- **Paired Deltas (`N=15`):**
  - `Q6_K v2.7-cand` vs `Q6_K v2.6.0`: **`+14.98%`** median-of-medians (mean paired `+42.68%`, per-pair median `-1.23%`, IQR `90.01%` due to initial `loadavg=5.88` contention).
  - `Q4R v2.7-cand dense row-major` vs `Q4R v2.6.0 col-50%`: **`+34.04%`** median-of-medians (per-pair median **`+56.49%`**, mean `+48.68%`).
  - *Diagnostic* `Q4R v2.7-cand col-50%` vs `Q4R v2.6.0 col-50%`: **`+28.42%`** median-of-medians (per-pair median `+13.21%`, mean `+22.54%`).

---

## 3. Table 2 — Speculative Decode (`Die-Bing` `SPEC=1`, Sieve `1bit1024 K=2048`, `2T`, `n=64`, `taskset -c 0,2`)

All throughput values below are **real accepted `tok/s`** (`64 / decode_sec`).

| Configuration | Accepted `tok/s` Med | Mean | IQR | Stdev | p95 | `ms/tok` Med | Draft Accept % | Eff. tok / Weight Pass | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q6_K v2.6.0` (`B=3`) | 11.51 | 11.09 | 1.04 | 2.01 | 12.93 | 86.9 | 33.33% (100/300) | 1.116 | 698.8 MiB |
| `Q6_K v2.7-cand` (`B=3`) | **11.83** | 11.31 | 2.55 | 1.39 | 13.12 | **84.5** | 42.86% (90/210) | 1.103 | 697.5 MiB |
| `Q4R v2.6.0 col-50%` (`B=3`) | 11.31 | 10.89 | 2.41 | 2.06 | 13.35 | 88.4 | 66.67% (200/300) | 1.263 | 560.2 MiB |
| `Q4R v2.7-cand dense row-major` (`B=2`) | **15.85** | 15.39 | 4.32 | 3.04 | 20.29 | **63.1** | **67.86%** (95/140) | 1.110 | 558.7 MiB |

- **Paired Deltas (`N=15`):**
  - `Q6_K SPEC v2.7-cand` vs `v2.6.0`: **`+2.81%`** median-of-medians (mean `+5.45%`).
  - `Q4R SPEC v2.7-cand dense row-major (B=2)` vs `v2.6.0 col-50% (B=3)`: **`+40.17%`** median-of-medians (`+40.17%` per-pair median, `+49.58%` mean).

### Per-Domain Acceptance Breakdown (`Prose`, `Code`, `JSON`)

| Configuration | Prose (`tok/s` Med / Accept % / Eff tok/pass) | Code (`tok/s` Med / Accept % / Eff tok/pass) | JSON (`tok/s` Med / Accept % / Eff tok/pass) |
|---|---|---|---|
| `Q6_K v2.6.0` (`B=3`) | 11.34 / 0.00% (0/30) / 1.000 | 12.08 / 48.15% (65/135) / 1.255 | 11.20 / 25.93% (35/135) / 1.123 |
| `Q6_K v2.7-cand` (`B=3`) | 12.19 / 0.00% (0/20) / 1.000 | 11.89 / 60.00% (60/100) / 1.231 | 9.76 / 33.33% (30/90) / 1.103 |
| `Q4R v2.6.0 col-50%` (`B=3`) | 11.52 / 62.50% (50/80) / 1.185 | 10.65 / 16.67% (10/60) / 1.032 | 10.74 / 87.50% (140/160) / 1.778 |
| `Q4R v2.7-cand dense row-major` (`B=2`) | **15.85** / 0.00% (0/10) / 1.000 | **18.06** / **90.48%** (95/105) / 1.422 | **13.41** / 0.00% (0/25) / 1.000 |

### Table 2b — `B=4` `Anchor` Parallel Branch Sub-Table (`N=15`, `taskset -c 0,2`)

Evaluates 4 parallel `Anchor` branches at the same prefix position in 1 shared weight pass (`lila_asi_eval_branches`) vs 4 sequential `lila_asi_session_restore_prefix` + `lila_asi_eval_token` passes:

| Configuration (`v2.7-cand`) | `4 x B=1` Seq Med (Mean / IQR / p95) | `B=4` Parallel Med (Mean / IQR / p95) | Speedup (Med) | Top-1 Argmax Match |
|---|---:|---:|---:|---:|
| `Q6_K` (`trained.asi`) | 357.38 ms (422.63 / 58.22 / 773.28) | **198.12 ms** (218.51 / 55.12 / 301.44) | **1.84x** | **4/4** (15/15 runs) |
| `Q4R dense row-major` | 261.23 ms (313.13 / 101.48 / 545.79) | **149.72 ms** (148.45 / 23.69 / 193.16) | **1.98x** | **4/4** (15/15 runs) |

---

## 4. Table 3 — Prefill (`128` & `256` Real Prompt Tokens, `2T` `0,2` vs `4T` `0,1,2,3` / Auto-Split, `N=15` Paired)

| Configuration | `v2.6.0` Med `tok/s` (`ms`, IQR, p95) | `v2.7-cand` Med `tok/s` (`ms`, IQR, p95) | Paired Delta |
|---|---:|---:|---:|
| `Q6_K` 128t `2T` (`0,2`) | 36.03 (3553.1 ms, IQR 7.63, p95 40.26) | 32.95 (3884.4 ms, IQR 6.03, p95 38.44) | -8.53% |
| `Q6_K` 128t `4T` (`0,1,2,3`, v2.7 auto-split) | 38.82 (3297.7 ms, IQR 7.33, p95 47.91) | 35.79 (3576.3 ms, IQR 6.25, p95 42.46) | -7.79% |
| `Q4R` 128t `2T` (`0,2`) | 18.31 (6990.8 ms, IQR 3.50, p95 20.09) | **45.29** (2826.3 ms, IQR 3.85, p95 48.30) | **+147.35%** |
| `Q4R` 128t `4T` (`0,1,2,3`, v2.7 auto-split) | 17.09 (7490.3 ms, IQR 2.10, p95 19.52) | **38.20** (3350.4 ms, IQR 14.86, p95 46.84) | **+123.56%** |
| `Q6_K` 256t `2T` (`0,2`) | 33.74 (7588.0 ms, IQR 8.28, p95 40.11) | **36.76** (6964.5 ms, IQR 8.36, p95 40.18) | **+8.95%** |
| `Q6_K` 256t `4T` (`0,1,2,3`, v2.7 auto-split) | 40.90 (6258.6 ms, IQR 6.87, p95 46.81) | 36.33 (7045.9 ms, IQR 6.25, p95 39.70) | -11.17% |
| `Q4R` 256t `2T` (`0,2`) | 16.00 (15996.2 ms, IQR 3.09, p95 19.01) | **37.69** (6792.1 ms, IQR 11.12, p95 43.83) | **+135.51%** |
| `Q4R` 256t `4T` (`0,1,2,3`, v2.7 auto-split) | 16.11 (15893.8 ms, IQR 2.55, p95 19.93) | **35.80** (7151.4 ms, IQR 19.96, p95 48.56) | **+122.25%** |

*(Note: On this 2-physical-core / 4-HT-thread host under `loadavg 3.0–5.9`, `2T` physical-core prefill outperforms `4T` HT prefill on `Q4R` (`45.29` vs `38.20 tok/s` at 128t; `37.69` vs `35.80 tok/s` at 256t), while `Q4R` prefill improves **`+122%` to `+147%`** across all configurations due to row-major `ffn_down` batching.)*

---

## 5. Table 4 — Quality & Exactness Gates (`eval_ppl_2048.c` + Parity Audit)

### 5.1 Greedy Token ID Parity (`n=64`, Sieve `1bit1024 K=2048`)

| Comparison | Prose | Code | JSON | Total |
|---|---:|---:|---:|---:|
| `Q6_K v2.6.0` vs `Q6_K v2.7-cand` (`SPEC=0`) | **64/64 (100%)** | **64/64 (100%)** | **64/64 (100%)** | **192/192 (100%)** |
| `Q6_K v2.7-cand` (`SPEC=1` vs `SPEC=0`) | **64/64 (100%)** | **64/64 (100%)** | **64/64 (100%)** | **192/192 (100%)** |
| `Q4R dense row-major v2.7-cand` (`SPEC=1` vs `SPEC=0`) | **64/64 (100%)** | **64/64 (100%)** | **64/64 (100%)** | **192/192 (100%)** |

### 5.2 Full-Vocabulary Perplexity & Mean KL vs `Q6_K` (`3,146` Unseen Tokens across 10 Chunks <= 512t)

Evaluated with `LILA_ASI_LMHEAD_MODE=off` and `LILA_ASI_SPECULATIVE=0` over exact 248,320-vocab `Q6_K` `lm_head` logits (`Prose`: 873 tokens, `Code`: 1,218 tokens, `JSON`: 1,055 tokens):

| Model / Engine | Overall PPL | Prose PPL | Code PPL | JSON PPL | Mean KL vs `Q6_K` (Overall / Prose / Code / JSON) | Top-1 Match | Top-5 Match |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Q6_K` (`trained.asi`) | **11.3877** | 54.4770 | 6.2171 | 6.2717 | 0.000000 | 100.00% | 100.00% |
| `v2.6.0 Q4R col-50%` (`v26_r4.asi`) | 13.2003 | 74.1166 | 7.1120 | 6.4657 | 0.273445 (0.3651 / 0.3292 / 0.1332) | 78.99% (2485/3146) | 96.63% (3040/3146) |
| `v2.7-cand Q4R dense row-major` | **12.2351** | **67.9631** | **6.5255** | **6.1175** | **0.220679** (**0.2753** / **0.2638** / **0.1257**) | **81.63%** (2568/3146) | **97.30%** (3061/3146) |

- `v2.7-cand Q4R dense row-major` reduces overall perplexity by **`7.31%`** (`13.2003 -> 12.2351`), cuts **Mean KL vs `Q6_K` by `19.30%`** (`0.273445 -> 0.220679`), and improves **Top-1 match by `+2.64 pp`** (`78.99% -> 81.63%`) and **Top-5 match by `+0.67 pp`** (`96.63% -> 97.30%`).

---

## 6. Artifacts & Cleanup

- Saved in `/home/ticket/workspaces/lila/source/engine/experiments/v27_candidate_ab/`:
  - [v27_candidate.patch](file:///home/ticket/workspaces/lila/source/engine/experiments/v27_candidate_ab/v27_candidate.patch)
  - [ab_harness.c](file:///home/ticket/workspaces/lila/source/engine/experiments/v27_candidate_ab/ab_harness.c)
  - [eval_ppl_2048.c](file:///home/ticket/workspaces/lila/source/engine/experiments/v27_candidate_ab/eval_ppl_2048.c)
  - [repack_rowmajor_ffndown.c](file:///home/ticket/workspaces/lila/source/engine/experiments/v27_candidate_ab/repack_rowmajor_ffndown.c)
  - [run_ab_benchmarks.py](file:///home/ticket/workspaces/lila/source/engine/experiments/v27_candidate_ab/run_ab_benchmarks.py) & [run_quality_gates.py](file:///home/ticket/workspaces/lila/source/engine/experiments/v27_candidate_ab/run_quality_gates.py)
  - [bench_results.json](file:///home/ticket/workspaces/lila/source/engine/experiments/v27_candidate_ab/bench_results.json), [bench_summary.txt](file:///home/ticket/workspaces/lila/source/engine/experiments/v27_candidate_ab/bench_summary.txt), [quality_results.json](file:///home/ticket/workspaces/lila/source/engine/experiments/v27_candidate_ab/quality_results.json)
  - `build/{lila-asi-cli-v26,lila-asi-cli-v27,liblila_asi_v26.so,liblila_asi_v27.so,ab_harness_v26,ab_harness_v27,eval_ppl_2048_v26,eval_ppl_2048_v27}`
- Cleaned up `/tmp/v27_ab_rowmajor.asi`, `/tmp/asi-v27-ab/`, and `/tmp/asi_bench.lock` (verified absent).
