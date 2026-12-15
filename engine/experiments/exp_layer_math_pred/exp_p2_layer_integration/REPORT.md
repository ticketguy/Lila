# Exp P2: Pinned Layer-Result Early-Exit & Numerical Integration Curve

**Date:** 2026-12-03  
**Harness:** [exp_p2_layer_integration.c](file:///home/ticket/workspaces/lila/source/engine/experiments/exp_layer_math_pred/exp_p2_layer_integration/exp_p2_layer_integration.c) (local [asi_graph_vm.c](file:///home/ticket/workspaces/lila/source/engine/experiments/exp_layer_math_pred/exp_p2_layer_integration/asi_graph_vm.c) / [asi_planner.c](file:///home/ticket/workspaces/lila/source/engine/experiments/exp_layer_math_pred/exp_p2_layer_integration/asi_planner.c) copy with `layer_tap` and `asi_graph_vm_eval_head_batch` hooks).  
**Environment & Discipline:**
- Host: Intel Core i5-5300U @ 2.30 GHz (2 physical cores / 4 threads, AVX2 + FMA + F16C), WSL2 Ubuntu 24.04.
- Serialized & pinned: `flock /tmp/asi_bench.lock taskset -c 0,2` (`--threads 2`), `posix_fadvise(POSIX_FADV_DONTNEED)` before runs (`cold_pagecache_pct = 0.00%`).
- Zero production edits (`source/engine/asi/`, `source/engine/runtime/`, `source/engine/tools/`, and `source/engine/experiments/exp_v27_stack/` untouched).
- Single streaming forward pass per token: all post-layer hidden states `h_L` (`L = 0..n_layers`) pinned in RAM (`96 KiB/tok` on `0.8B`, `1.25 MiB/tok` on `27B`), with `output_norm + lm_head` evaluated in a single batched pass (`B = 29 <= 32`) at the end of each token.

---

## 1. Part A — `0.8B` (`24` Layers, `H = 1024`, `V = 248,320`, `IN_RAM`)

- **Dataset:** `80` real tokens across **Prose + Code + JSON** (`dom_toks = [62, 135, 104]`), split into:
  - **Calibration (`16` disjoint tokens):** `6` Prose + `5` Code + `5` JSON
  - **Held-Out Evaluation (`64` unseen tokens):** `22` Prose + `21` Code + `21` JSON
- **System:** `--ram-budget-mb 1024` (`IN_RAM`), `fwd_s = 7.50s`, `head_s = 108.93s`, `VmHWM = 588.4 MiB`, `loadavg`: `0.40 0.61 0.84` -> `1.95 1.15 1.02`.

### 1.1 Calibrated Optimal Scalars `c_opt` (`16` Calibration Tokens)

`c_opt = sum(dot(h_24 - h_L, h_L - h_{L-w})) / sum(||h_L - h_{L-w}||^2)`:

| Layer `L` | `c (w=1)` | `c (w=2)` | `c (w=4)` |
|---:|---:|---:|---:|
| `4` | `-0.6396` | `-0.7368` | `-0.4704` |
| `8` | `+0.7904` | `+0.3871` | `-0.7805` |
| `12` | `+0.3885` | `+0.1365` | `+0.0970` |
| `16` | `-0.0031` | `-0.1571` | `-0.1382` |
| `18` | `-0.1895` | `-0.1899` | `-0.1920` |
| `20` | `-0.2881` | `-0.2760` | `-0.2793` |
| `22` | `-0.1472` | `-0.1524` | `-0.2452` |

### 1.2 Held-Out Accuracy (`64` Unseen Tokens)

| Method | `L` | Top-1 Match | Top-5 Match | Top-1 in Top-16 | Top-16 Overlap | `Cos(h, h_24)` | Mean `tau` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `RawLogit` | `4` | `0.0%` | `0.0%` | `1.6%` | `0.4%` | `0.1913` | `0.67` |
| `RawLogit` | `8` | `0.0%` | `0.0%` | `0.0%` | `0.4%` | `0.2272` | `0.80` |
| `RawLogit` | `12` | `0.0%` | `0.0%` | `1.6%` | `0.3%` | `0.2561` | `0.76` |
| `RawLogit` | `16` | `0.0%` | `4.7%` | `7.8%` | `2.2%` | `0.3580` | `0.76` |
| `Extrap(w=1)` | `16` | `0.0%` | `4.7%` | `7.8%` | `2.2%` | `0.3580` | `0.77` |
| `RawLogit` | `18` | `4.7%` | `12.5%` | `21.9%` | `5.3%` | `0.4321` | `1.00` |
| `Extrap(w=1)` | `18` | `4.7%` | `10.9%` | `20.3%` | `5.1%` | `0.4311` | `0.94` |
| `RawLogit` | `20` | `10.9%` | `23.4%` | `32.8%` | `9.3%` | `0.5191` | `0.82` |
| `Extrap(w=2)` | `20` | `12.5%` | `21.9%` | `29.7%` | `8.8%` | `0.5119` | `0.80` |
| `RawLogit` | `22` | `25.0%` | `53.1%` | `65.6%` | `24.1%` | `0.6193` | `1.12` |
| `Extrap(w=1)` | `22` | `23.4%` | `53.1%` | `64.1%` | `23.5%` | `0.6165` | `1.08` |
| `Extrap(w=2)` | `22` | `23.4%` | `53.1%` | `62.5%` | `23.3%` | `0.6133` | `1.05` |
| `Extrap(w=4)` | `22` | `20.3%` | `48.4%` | `64.1%` | `22.7%` | `0.6065` | `1.00` |
| `RawLogit` | `24` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `1.0000` | `1.40` |

### 1.3 Confidence-Margin Early-Exit Gate (`64` Held-Out Tokens)

| `tau` | `RawLogit` Top-1 Agree | `RawLogit` Layers Skipped | `Extrap(w=1)` Top-1 Agree | `Extrap(w=1)` Layers Skipped | `Extrap(w=4)` Top-1 Agree | `Extrap(w=4)` Layers Skipped |
|---:|---:|---:|---:|---:|---:|---:|
| `0.50` | `0.00%` | `69.01%` | `0.00%` | `67.97%` | `0.00%` | `77.99%` |
| `1.00` | `15.62%` | `45.44%` | `18.75%` | `45.83%` | `6.25%` | `64.71%` |
| `1.50` | `53.12%` | `22.27%` | `48.44%` | `30.73%` | `31.25%` | `47.92%` |
| `2.00` | `68.75%` | `11.59%` | `67.19%` | `17.97%` | `56.25%` | `30.34%` |
| `3.00` | `90.62%` | `3.39%` | `87.50%` | `5.86%` | `76.56%` | `16.93%` |
| **`4.00`** | **`95.31%`** | **`2.73%`** | **`95.31%`** | **`2.60%`** | `85.94%` | `10.94%` |
| **`5.00`** | `96.88%` | `1.43%` | `96.88%` | `1.43%` | **`95.31%`** | **`2.99%`** |
| `7.00` | `98.44%` | `0.78%` | `98.44%` | `0.78%` | `96.88%` | `2.08%` |
| `10.00` | `100.00%` | `0.00%` | `100.00%` | `0.00%` | `100.00%` | `0.00%` |

---

## 2. Part B — Real `27B` (`64` Layers, `H = 5120`, `--ram-budget-mb 1024`, `O_DIRECT`)

- **Dataset:** `9` real positions across **Prose + Code + JSON** (`3` Prose + `3` Code + `3` JSON):
  - **Calibration (`3` tokens):** `1` Prose + `1` Code + `1` JSON
  - **Held-Out Evaluation (`6` unseen tokens):** `2` Prose + `2` Code + `2` JSON
- **System:** `o_direct = 1`, `cold_pagecache_pct = 0.00%`, `majflt = 0`, `VmHWM = 1876.8 MiB`, `fwd_s = 329.64s` (`36.6s/tok`), `head_s = 254.20s`, `ssd_fwd_mb = 110,925.08 MiB`, `loadavg`: `1.52 1.09 1.00` -> `2.13 1.76 1.34`.

### 2.1 Held-Out (`eval = 6`) & All-9 (`n = 9`) Layer Curve

| Method | `L` | Top-1 Match (`eval=6`) | Top-5 Match (`eval=6`) | Top-1 in 16 (`eval=6`) | Top-16 Overlap (`eval=6`) | `Cos(h, h_64)` (`eval=6`) | `RawLogit` Top-1 (`n=9`) | `Cos(h, h_64)` (`n=9`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `RawLogit` | `16` | `0.0%` | `0.0%` | `16.7%` | `3.1%` | `0.2810` | `0.0%` | `0.2446` |
| `RawLogit` | `24` | `0.0%` | `0.0%` | `0.0%` | `3.1%` | `0.2802` | `0.0%` | `0.2265` |
| `RawLogit` | `32` | `16.7%` | `16.7%` | `16.7%` | `5.2%` | `0.3020` | `11.1%` | `0.2367` |
| `RawLogit` | `40` | `0.0%` | `33.3%` | `33.3%` | `7.3%` | `0.3337` | `0.0%` | `0.2548` |
| `RawLogit` | `48` | `16.7%` | `33.3%` | `33.3%` | `11.5%` | `0.3470` | `11.1%` | `0.2627` |
| `Extrap(w=2)` | `48` | `33.3%` | `33.3%` | `33.3%` | `13.5%` | `0.3427` | — | — |
| `RawLogit` | `56` | `33.3%` | `50.0%` | `66.7%` | `29.2%` | `0.4755` | `33.3%` | `0.4288` |
| `Extrap(w=4)` | `56` | `33.3%` | `66.7%` | `66.7%` | `30.2%` | `0.4405` | — | — |
| `RawLogit` | `60` | `50.0%` | `66.7%` | `83.3%` | `35.4%` | `0.5437` | `55.6%` | `0.5389` |
| `Extrap(w=1)` | `60` | `50.0%` | `50.0%` | `83.3%` | `34.4%` | `0.5468` | — | — |
| `Extrap(w=2)` | `60` | `50.0%` | `66.7%` | `83.3%` | `32.3%` | `0.5450` | — | — |
| `Extrap(w=4)` | `60` | `50.0%` | `66.7%` | `83.3%` | `34.4%` | `0.5465` | — | — |
| `RawLogit` | `64` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `1.0000` | `100.0%` | `1.0000` |

### 2.2 `27B` Confidence-Margin Gate & Honest Savable SSD Bytes

Total `27B` model weights = `14,923.61 MiB` (`12,347.03 MiB` across `64` layers + `2,576.58 MiB` non-layer `token_embd` / `output`). Each skipped layer saves `~192.92 MiB` (`1.29%` of total model bytes).

| `tau` | `RawLogit` Top-1 Agree | `RawLogit` Layers Skipped | `Extrap(w=4)` Top-1 Agree | `Extrap(w=4)` Layers Skipped |
|---:|---:|---:|---:|---:|
| `1.50` | `33.33%` | `29.17%` | `83.33%` | `9.38%` |
| `2.00` | `66.67%` | `7.29%` | `83.33%` | `9.38%` |
| **`3.00`** | **`100.00%`** | **`3.12%`** | **`100.00%`** | **`1.04%`** |
| `4.00` | `100.00%` | `1.04%` | `100.00%` | `1.04%` |

- **Honest % of SSD bytes savable at `>= 95%` accuracy:** **`~2.59%` (`3.12%` of layers = `2.0 / 64` layers = `385.8 MiB` out of `14,923.61 MiB`)** on `27B`, and **`2.73%–2.99%` of layers (`~1.5%` of model bytes)** on `0.8B`.
- Furthermore, because `output.weight` is not pinned in `1024 MiB` RAM on `27B`, any intermediate early-exit check that fails the gate (`margin < tau`) would incur an extra `output.weight` SSD read unless `Sieve` coarse sketches are used.

---

## 3. Verdict: **DROP**

**Recommendation: DROP** raw `Logit-Lens` and linear Euler/momentum residual extrapolation (`h_L + c * (h_L - h_{L-w})`) as an SSD-streaming early-exit mechanism.

1. **Non-collinear residual dynamics:** Hidden states rotate rapidly through the final layers (`Cos(h_22, h_24) = 0.6193` on `0.8B`; `Cos(h_60, h_64) = 0.5437` on `27B`), and `c_opt` is negative on `0.8B` (`-0.15` to `-0.29`), so linear extrapolation does not improve over raw `Logit-Lens`.
2. **Negligible savable SSD bandwidth at `>= 95%` accuracy:** Only **`2.73%–2.99%`** of layers on `0.8B` and **`3.12%`** of layers (**`2.59%`** of model bytes) on `27B` can be skipped while maintaining `>= 95%` Top-1 agreement — too small to offset the cost of intermediate `lm_head` / `Sieve` evaluation.
