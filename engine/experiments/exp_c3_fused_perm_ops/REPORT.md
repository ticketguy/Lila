# Exp C3: Operator Fusion & Execution-Order Permutations — Report

**Date:** 2026-12-01  
**Hardware:** Intel Core i5-5300U (Broadwell, 2 physical cores / 4 SMT threads, AVX2+FMA+F16C, 64 KiB L1d total / 32 KiB per core) under WSL2  
**Pinning & Serialization:** `flock /tmp/asi_bench.lock` + `taskset -c 0,2` (2 physical cores, detected from `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list`), `warmup=5`, `iters=11`  
**System Load:** `loadavg before: 1.48 3.03 3.60`, `loadavg after: 2.42 3.12 3.62`  
**Models (all 24 layers, real weights):**
- `lila_qwen35_08b_trained.asi` (`Q6_K`, `H=1024`, `I=3584`)
- `lila_qwen35_08b_v26_r4.asi` (`Q4_REPACK` row-major + col-major `ffn_down`, `H=1024`, `I=3584`)

**Harness:** [`exp_c3_fused_perm_ops.c`](file:///home/ticket/workspaces/lila/source/engine/experiments/exp_c3_fused_perm_ops/exp_c3_fused_perm_ops.c)  
**Raw Log:** [`benchmark_output.txt`](file:///home/ticket/workspaces/lila/source/engine/experiments/exp_c3_fused_perm_ops/benchmark_output.txt)

---

## Executive Summary & Verdicts

| Experiment | Model | Baseline (ms/tok) | Best Candidate (ms/tok) | Saved (ms/tok) | Parity (`cos` / `max_abs_diff`) | Verdict |
|---|---|---:|---:|---:|---|---|
| **Test A: Fused `RMSNorm + Quantize`** (48 calls) | `Q6_K` (`Q8_K`) | 0.0541 | **0.0455** | **+0.0086** (+15.9%) | `1.0000000` / `0.000000` | **KEEP** |
| **Test A: Fused `RMSNorm + Quantize`** (48 calls) | `Q4_REPACK` (`Q8_64`) | 0.2539 (prod) / 0.0540 (no-CPUID) | **0.0335** | **+0.2204** vs prod / **+0.0205** vs no-CPUID | `1.0000000` / `0.000000` | **KEEP** |
| **Test B: FFN Perm 2** (`Paired G+U+SiLU`) | `Q6_K` | 92.828 (`Perm 1-fix`) | 113.730 | −20.903 (−22.5%) | `1.0000000` / `0.000000` | **DROP** |
| **Test B: FFN Perm 2** (`Paired G+U+SiLU`) | `Q4_REPACK` | 74.066 (`Perm 1-fix`) | 75.306 | −1.240 (−1.7%) | `1.0000000` / `0.000000` | **DROP** |
| **Test B: FFN Perm 3** (`Fully Fused T=256`) | `Q6_K` (row-major `down`) | 92.828 (`Perm 1-fix`) | 155.419 | −62.591 (−67.4%) | `1.0000000` / `0.000000` | **DROP** |
| **Test B: FFN Perm 3** (`Fully Fused T=64`) | `Q4_REPACK` (col-major `down`) | 74.066 (`Perm 1-fix`) | **65.498** | **+8.568** (+11.6%) | `1.0000000` / `0.000000` | **ITERATE** |
| **Test C: `DeltaNet` 1-Dispatch** (`Wafer256K`) | `Q6_K` | 44.862 (4 dispatches) | **29.115** | **+15.747** (+35.1%) | `1.0000000` / `0.000000` | **KEEP** |
| **Test C: `DeltaNet` 1-Dispatch** (`Fused-Seq`) | `Q4_REPACK` | 66.208 (4 dispatches) | **34.529** | **+31.678** (+47.8%) | `1.0000000` / `0.000000` | **KEEP** |

---

## Detailed Results

### Test A — Fused `RMSNorm + Quantize (Q8_K / Q8_64)` (48 calls/token)

Single-pass fused kernel computes `sum(x^2)` and per-block `max(|x[i]*w[i]|)` in Pass 1, then scales and quantizes directly from `(x, w)` (8 KiB total, resident in L1d) into `LilaQ8KBlock` / `LilaQ8_64Block` in Pass 2 without writing/reading an intermediate `norm_buf`.

| Model / Quant | Variant | Median (ms) | Min (ms) | Max (ms) | Saved vs Prod (ms) |
|---|---|---:|---:|---:|---:|
| `Q6_K` (`Q8_K`) | Unfused (prod) | 0.0541 | 0.0479 | 0.1561 | — |
| `Q6_K` (`Q8_K`) | **Fused (single-pass)** | **0.0455** | 0.0359 | 9.8571 | **+0.0086** |
| `Q4_REPACK` (`Q8_64`) | Unfused (prod, with CPUID) | 0.2539 | 0.2179 | 0.3892 | — |
| `Q4_REPACK` (`Q8_64`) | Unfused (no-CPUID control) | 0.0540 | 0.0490 | 0.0735 | +0.1999 |
| `Q4_REPACK` (`Q8_64`) | **Fused (single-pass)** | **0.0335** | 0.0325 | 0.0632 | **+0.2204** (+0.0205 vs no-CPUID) |

**Key Insight:** `q4k.h`'s `quantize_vec_q8_64_strided()` executes `asi_cpu_has_avx2_fma_f16c()` (`cpuid`) on every call, accounting for `~0.20 ms/tok` of serializing overhead. Even after isolating that bug (`0.0540 ms`), single-pass fusion saves an additional **0.0205 ms/tok** (`38.0%`) on `Q8_64` and **0.0086 ms/tok** (`15.9%`) on `Q8_K` with exact numerical parity (`cos = 1.0000000`, `max_abs_diff = 0.000000`). **Verdict: KEEP.**

---

### Test B — FFN Execution Permutations (24 layers, `H=1024`, `I=3584`)

To avoid conflating M1's known `Q4_REPACK` prefetch/strip bugs with fusion effects, `Perm 1` was measured both with production settings (`pf=0, down_chunk=128`) and fixed settings (`full_pf=1, down_chunk=512`).

#### `Q6_K` (`lila_qwen35_08b_trained.asi`, row-major `ffn_down`)
| Permutation | Median (ms) | Min (ms) | Max (ms) | Saved vs `Perm 1-fix` (ms) |
|---|---:|---:|---:|---:|
| `Perm 1 (Unfused, pf=0 / c=128)` | 111.392 | 96.939 | 342.835 | — |
| **`Perm 1 (Unfused, full_pf=1 / c=512)`** | **92.828** | 81.562 | 194.969 | baseline |
| `Perm 2 (Paired G+U+SiLU, pf=1/512)` | 113.730 | 95.056 | 248.102 | −20.903 |
| `Perm 3 (Fully Fused T=256)` | 155.419 | 91.423 | 303.775 | −62.591 |

#### `Q4_REPACK` (`lila_qwen35_08b_v26_r4.asi`, col-major `ffn_down`)
| Permutation | Median (ms) | Min (ms) | Max (ms) | Saved vs `Perm 1-fix` (ms) |
|---|---:|---:|---:|---:|
| `Perm 1 (Unfused, pf=0 / c=128)` | 124.786 | 110.605 | 180.955 | — |
| `Perm 1 (Unfused, full_pf=1 / c=512)` | 74.066 | 61.277 | 120.523 | baseline (+50.720 vs prod) |
| `Perm 2 (Paired G+U+SiLU, pf=1/512)` | 75.306 | 52.564 | 198.849 | −1.240 |
| `Perm 3 (Fully Fused T=32)` | 79.793 | 57.727 | 107.083 | −5.727 |
| **`Perm 3 (Fully Fused T=64)`** | **65.498** | 58.798 | 109.050 | **+8.568** (+11.6%) |
| `Perm 3 (Fully Fused T=128)` | 73.118 | 52.578 | 176.308 | +0.948 |
| `Perm 3 (Fully Fused T=256)` | 122.533 | 78.884 | 253.039 | −48.468 |

**Key Insights:**
1. **M1 bug fix (`full_pf=1 + c=512`):** Fixing `Q4_REPACK` full-row prefetch + 512-row `ffn_down` worker strips alone saves **50.720 ms/tok** (`40.6%`) in `Perm 1`.
2. **Perm 2 (`Paired G+U+SiLU`):** **DROP.** `qx` (`1.26–1.50 KiB`) already fits in L1d across separate `gate` and `up` passes. Alternating between `w_gate` and `w_up` every 32 rows disrupts hardware spatial prefetching, costing `+20.90 ms` on `Q6_K` and `+1.24 ms` on `Q4_REPACK`.
3. **Perm 3 (`Block-tiled Fully Fused -> down`):**
   - On `Q6_K` (row-major `ffn_down`), `T=256` is **−62.59 ms** slower because looping over `1024` rows per `256`-col tile jumps by `2940 B` row strides, thrashing DRAM row buffers and prefetchers. **DROP for `Q6_K`.**
   - On `Q4_REPACK` (col-major `ffn_down`), `T=64` hits the L1d sweet spot (`out_local[1024]` = 4 KiB + `g_tile/u_tile[64]` = 512 B + 56 tiles across 2 threads), eliminating the `3584`-float RAM round-trip and saving **+8.568 ms/tok** (`11.6%`) over `Perm 1-fix` with `cos = 1.0000000`. **ITERATE for `Q4_REPACK`** (e.g., combine with `2`-thread `T=64` or sparse col-major skip).

---

### Test C — `DeltaNet` Multi-Projection Dispatch & `256 KiB` `Wafer-Stream` Tile Permutation (18 layers)

| Model | Dispatch Mode | Median (ms) | Min (ms) | Max (ms) | Saved vs Unfused (ms) |
|---|---|---:|---:|---:|---:|
| `Q6_K` | Unfused (4 dispatches/L) | 44.862 | 30.054 | 53.515 | — |
| `Q6_K` | Fused-Seq (1 dispatch/L) | 31.082 | 23.662 | 50.781 | +13.780 |
| `Q6_K` | **Fused-Wafer256K (29 tiles, 312R)** | **29.115** | 21.619 | 34.726 | **+15.747** (+35.1%) |
| `Q4_REPACK` | Unfused (4 dispatches/L) | 66.208 | 39.174 | 448.663 | — |
| `Q4_REPACK` | **Fused-Seq (1 dispatch/L)** | **34.529** | 21.516 | 130.175 | **+31.678** (+47.8%) |
| `Q4_REPACK` | Fused-Wafer256K (20 tiles, 480R) | 50.443 | 33.316 | 114.961 | +15.765 |

**Key Insights:**
- Collapsing 4 `asi_pool_run` dispatches per DeltaNet layer (72 dispatches/tok) into 1 fused dispatch saves **13.78–15.75 ms/tok** on `Q6_K` and **31.68 ms/tok** on `Q4_REPACK` (`cos = 1.0000000`).
- On `Q6_K`, `256 KiB` `Wafer-Stream` tiles (`312` rows = `262,080 B`, 29 tiles) improve median by `+1.967 ms` over `Fused-Seq` and cut worst-case tail latency (`50.78 ms -> 34.73 ms`).
- On `Q4_REPACK`, `480`-row tiles (`20` tiles) are too coarse for 2-thread dynamic load balancing compared to `64`-row chunks (`Fused-Seq` wins by `15.91 ms`). **Verdict: KEEP** 1-dispatch fusion (`Wafer256K` for `Q6_K`, `Fused-Seq` 64-row chunks for `Q4_REPACK`).
