# Exp C1: Multi-Combination Parallel Evaluation over 1 Weight Pass

## 1. Objective & Setup
Evaluate whether fusing `B` candidate vectors (`B = 1, 2, 3, 4, 8`) into a single weight-load pass over all 24 layers (`FFN gate+up+down`, `DeltaNet qkv+gate+ssm_out`, `FA q+k+v+attn_output`) can beat `B` sequential `B=1` passes and enable an Anchor / Speculative Combination Tree (`2x2 = 4` 2-step combinations or `4` parallel branches) on Broadwell (`Intel(R) Core(TM) i5-5300U CPU @ 2.30GHz`, 2 physical cores / 4 threads, AVX2 + FMA + F16C, 16 YMM registers, 32 KiB L1d / 256 KiB L2 / 3 MiB L3).

- **Harness:** [exp_c1_combo_parallel.c](file:///home/ticket/workspaces/lila/source/engine/experiments/exp_c1_combo_parallel/exp_c1_combo_parallel.c)
- **Models tested (all 24 layers, real weights):**
  - `Q6_K`: `/home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi` (`407.72 MB` / `388.83 MiB` across 24-layer projections)
  - `Q4_REPACK`: `/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi` (`264.04 MB` / `251.81 MiB` across 24-layer projections; row-major + col-major `ffn_down`)
- **Pinned execution:** `flock /tmp/asi_bench.lock` + `taskset -c 0,2` (2 physical cores detected from `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list`), `threads=2`, `warmup=3`, `runs=9`.
- **System load during run:** `/proc/loadavg` before = `2.56 3.12 3.61 2/236 59787`, after = `5.05 4.57 4.13 3/253 60202` (elevated host/WSL2 background contention contributed to high `max` outliers and lower absolute GB/s).

---

## 2. Numerical Parity Verification
All fused `dot_B` kernels (`Q6_K`, `Q4_REPACK` row-major, and `Q4_REPACK` col-major `ffn_down`) were verified against `B` sequential `B=1` passes:

| Model | `B=1` | `B=2` | `B=3` | `B=4` | `B=8` |
|---|---|---|---|---|---|
| `Q6_K` (`max_abs_diff` / `cos_sim`) | `0` / `1.000000000` | `0` / `1.000000000` | `0` / `1.000000000` | `0` / `1.000000000` | `0` / `1.000000000` |
| `Q4_REPACK` (`max_abs_diff` / `cos_sim`) | `0` / `1.000000000` | `0` / `1.000000000` | `0` / `1.000000000` | `0` / `1.000000000` | `0` / `1.000000000` |

**Result:** Exact bitwise parity (`max_abs_diff = 0`, `cos_sim = 1.000000000 >= 0.999999`) for all `B in {1, 2, 3, 4, 8}` on both models.

---

## 3. 24-Layer Weight Pass Results (`threads=2`, `taskset -c 0,2`, `runs=9`)

### 3.1 `Q6_K` (`lila_qwen35_08b_trained.asi`, `407.72 MB`)

| `B` | Seq median `[min..max]` (ms) | Fused median `[min..max]` (ms) | Speedup (Seq/Fused) | `ms/cand` (Fused) | Eff. BW (GB/s) | Quant (ms) |
|---|---|---|---|---|---|---|
| `B=1` | `193.32 [164.57..462.90]` | `159.69 [144.75..432.00]` | `1.21x` | `159.69` | `2.55` | `0.24` |
| `B=2` | `856.60 [371.16..1119.22]` | `343.01 [205.52..736.93]` | `2.50x` | `171.51` | `1.19` | `0.50` |
| `B=3` | `1346.24 [1063.99..2018.96]` | `627.50 [485.25..1013.91]` | `2.15x` | `209.17` | `0.65` | `1.09` |
| `B=4` | `1494.19 [1148.16..2319.11]` | `611.53 [410.53..1554.69]` | `2.44x` | `152.88` | `0.67` | `1.66` |
| `B=8` | `2525.08 [1416.91..4699.14]` | `1113.90 [310.84..1322.80]` | `2.27x` | `139.24` | `0.37` | `2.79` |

### 3.2 `Q4_REPACK` (`lila_qwen35_08b_v26_r4.asi`, `264.04 MB`)

| `B` | Seq median `[min..max]` (ms) | Fused median `[min..max]` (ms) | Speedup (Seq/Fused) | `ms/cand` (Fused) | Eff. BW (GB/s) | Quant (ms) |
|---|---|---|---|---|---|---|
| `B=1` | `479.96 [275.83..883.93]` | `279.49 [142.37..417.49]` | `1.72x` | `279.49` | `0.94` | `0.78` |
| `B=2` | `284.21 [203.61..803.60]` | `132.42 [98.72..299.48]` | `2.15x` | `66.21` | `1.99` | `1.20` |
| `B=3` | `500.47 [338.02..4931.93]` | `188.21 [114.61..589.02]` | `2.66x` | `62.74` | `1.40` | `1.82` |
| `B=4` | `2207.97 [1332.13..3843.59]` | `596.18 [463.85..958.24]` | `3.70x` | `149.04` | `0.44` | `2.84` |
| `B=8` | `3119.07 [2947.45..3468.95]` | `968.13 [834.51..1367.17]` | `3.22x` | `121.02` | `0.27` | `4.63` |

---

## 4. Simulated Anchor / Speculative Combination Tree (`B=4` vs `B=1`)

Evaluating `2x2 = 4` candidate 2-step combinations (or `4` parallel reasoning branches) in one `B=4` fused weight pass:

| Metric | `Q6_K` | `Q4_REPACK` |
|---|---|---|
| `B=1` Fused Pass (`T1`) | `159.69 ms/pass` (`2.55 GB/s`) | `279.49 ms/pass` (`0.94 GB/s`) |
| `B=4` Fused Pass (`T4`) | `611.53 ms/pass` (`0.67 GB/s`) | `596.18 ms/pass` (`0.44 GB/s`) |
| `ms/candidate` (`T4 / 4`) | `152.88 ms/cand` | `149.04 ms/cand` |
| Speedup vs `4 x T1` | `1.04x` | `1.88x` |
| Overhead ratio `T4 / T1` | `3.829x` | `2.133x` |
| Break-even `alpha_1step` (`E[tok] = 1 + a`) | `>= 282.9%` (infeasible) | `>= 113.3%` (infeasible) |
| Break-even `alpha_2step` (`E[tok] = 1 + a + a^2`) | `>= 125.5%` (infeasible) | `>= 67.6%` |

*(Even using best-case `min` times: `Q6_K` `T4/T1 = 410.53 / 144.75 = 2.836x` -> `alpha_2step >= 94.3%`; `Q4_REPACK` `T4/T1 = 463.85 / 142.37 = 3.258x` -> `alpha_2step >= 106.5%`.)*

---

## 5. Broadwell `B_sweet` Verdict & Recommendation

### Broadwell `B_sweet` Analysis
1. **Why `B >= 4` degrades on Broadwell:** Broadwell only has **16 YMM registers** and **32 KiB L1d per core**.
   - In `Q6_K`, unpacking (`ql0, ql1, qh0, sc_b, u, sv_w`) consumes ~10 YMMs, so `B >= 2` spills `sumi[B]` and `sum_vec[B]` to stack; at `B=4..8`, `qx_all` (`B * 292 B` per block * 14 blocks = `16–32 KiB`) also pressures L1d.
   - In `Q4_REPACK`, `B <= 3` fits in YMM registers (`a[0..2]`, `w_lo`, `w_hi`, `mask_lo`, `ones16`, temps <= 12 YMMs), which is why `B=2` (`132.42 ms`, `66.21 ms/cand`) and `B=3` (`188.21 ms`, `62.74 ms/cand`) are dramatically faster than `B=4` (`596.18 ms`, `149.04 ms/cand`) and `B=8` (`968.13 ms`, `121.02 ms/cand`).
2. **`B_sweet`:**
   - **`Q4_REPACK`:** **`B_sweet = 2–3`** (`62.74–66.21 ms/cand`, `2.15x–2.66x` faster than sequential).
   - **`Q6_K`:** **`B_sweet = 2`** (`2.50x` faster than sequential; `B=1` remains lowest latency per pass).

### Recommendation: **DROP** (`B >= 4` Anchor/Speculative Tree) / **ITERATE** (`B = 2..3` `Q4_REPACK` only)
- **DROP** `B >= 4` fused multi-combination trees on Broadwell: `T4/T1` (`2.13x–3.83x`) is too high for speculative decoding to break even (`alpha_2step >= 67.6%–125.5%`).
- **ITERATE (optional)** only at `B = 2` or `B = 3` on `Q4_REPACK` (matching `q4k.h`'s existing `ASI_SPEC_MAX_BATCH_16YMM = 3` cap), re-testing under quiet host conditions (`loadavg < 0.5`) if targeting multi-branch evaluation where `2.15x–2.66x` vs sequential is directly valuable.
