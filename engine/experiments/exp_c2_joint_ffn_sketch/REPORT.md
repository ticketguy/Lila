# Exp C2: Joint `gate x up` Combination Predictor ("Sieve-Everywhere" for FFN)

## Verdict: **DROP**

Joint 1-bit and 2-bit `gate x up` sketching **does not close the speed/quality Pareto frontier** for `Qwen3.5-0.8B` SwiGLU FFN on either `Q4_REPACK` (`v26_r4.asi`) or `Q6_K` (`trained.asi`):

1. **Zero net speedup at production-grade quality (`MeanCos >= 0.98`, `Top1 >= 23/24`):**
   - On `Q4_REPACK` (`v26_r4.asi`), the best sketch variant (**Joint 2-bit FWHT @ 65%**) runs in **`32.28 ms/tok` (`1.38x` vs Dense `44.42 ms`)** with `MeanCos = 0.98290`, `MinCos = 0.96519`, `Top1 = 24/24`, reading **`135.65 MB/tok`** and requiring **`+42.33 MiB` RAM** + `~1.9s` sketch build.
   - The existing zero-memory baseline (**Down-only @ 50%**) runs in **`32.14 ms/tok` (`1.38x` vs Dense)** — an **exact wall-clock tie** — with **higher** per-layer cosine (`0.98883` vs `0.98290`), **higher** worst-layer cosine (`0.97707` vs `0.96519`), **`-18.7 MB/tok` less DRAM traffic** (`116.98` vs `135.65 MB/tok`), and **`0 MiB` extra RAM**.
   - On `Q6_K` (`trained.asi`, row-major `ffn_down`), **Joint 2-bit FWHT @ 65%** yields only **`1.05x`** over exact dense (`26.30 ms` vs `27.50 ms`, saving just `2.9%` of DRAM reads: `210.58` vs `216.76 MB/tok`) while dropping `Top1` to `20/24` and costing `+42.33 MiB` RAM.
2. **1-bit sketches (`21.33 MiB`) fail quality** (`TopKRec = 53.9%–73.8%`, `MeanCos <= 0.954`, `Top1 <= 19/24` even at `p = 65%` with FWHT; plain 1-bit collapses to `MinCos = 0.55–0.62` due to coordinate outliers).
3. **Gate-only pre-skip (`0 MiB` extra RAM) fails top-K recall** (`48.3%–67.6%` for `p = 25%–50%`, `Top1 = 6–9/24`) because `up` carries independent magnitude variance.
4. **Only in the lossy regime (`MeanCos ≈ 0.938–0.967`, `Top1 = 14–19/24`, 21–42% greedy token divergence)** does `Joint 2-bit FWHT` (`p = 35–50%`) beat iso-quality `Down-only` (`p = 25–35%`) by `12%–15%` (`27.19 ms` vs `30.92 ms` at `0.967` cos on `v26_r4`), which is insufficient to justify `+42.33 MiB` RAM (`+9%` footprint) and heavy token drift.
5. **Key secondary discovery:** Dense 100% col-major `Q4_REPACK` `ffn_down` (`25.42 ms` for `46.8 MB`) is **`3.0x` slower** than dense 100% row-major `Q6_K` `ffn_down` (`8.44 ms` for `72.3 MB`). As a result, *every* sparse `Q4_REPACK` strategy at `MeanCos >= 0.98` (`~32.2 ms`) is still slower than **100% exact dense `Q6_K` FFN (`27.08 ms`)**. Replacing col-major `Q4_REPACK` `ffn_down` with row-major `Q4_REPACK` `ffn_down` is a much higher-leverage win than FFN sketching.

---

## 1. Experimental Setup

- **Binary:** [`exp_c2_joint_ffn_sketch.c`](file:///home/ticket/workspaces/lila/source/engine/experiments/exp_c2_joint_ffn_sketch/exp_c2_joint_ffn_sketch.c) (standalone harness; **zero edits** to `source/engine/asi/` or `source/engine/runtime/`).
  - Bug fix applied before benchmarking: initialized `selected_out[0..3583]` for `STRAT_DENSE` (previously left uninitialized on the stack during recall check).
- **Hardware & Timing Discipline:**
  - CPU: x86_64 AVX2 + FMA + F16C, 2 physical cores (`0,2` verified via `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list`: `0-1`, `2-3`), `threads=2`.
  - Serialized under `flock /tmp/asi_bench.lock`, pinned via `taskset -c 0,2`.
  - Primary Run #2 (`2026-12-01T17:51:58Z`, `Loadavg before: 0.89 1.29 0.91`, warmup=5, **15 timed runs**); Companion Run #1 (`2026-12-01T17:47:15Z`, `Loadavg before: 0.82 1.08 0.68`, warmup=3, **9 timed runs**). Raw outputs in [`results.txt`](file:///home/ticket/workspaces/lila/source/engine/experiments/exp_c2_joint_ffn_sketch/results.txt).
  - Note on thermal/host noise: Run #2 is completely uncontended and monotonic across all 25 rows of `Q4_REPACK` and rows 1–6 of `Q6_K`; mid-way through `Q6_K` in Run #2 an external host burst spiked some rows, so clean Run #1 medians (where `Loadavg before = 0.82` and `Q6_K` `Joint FWHT` / `Down-only` rows are uncontended) are cross-referenced explicitly below. All quality metrics (`MeanCos`, `MinCos`, `TopKRec`, `LogitCos`, `Top1Mat`) are 100% deterministic and matched to 5 decimal places across both runs.
- **Workload:** Real 69-token technical English prompt tokenized by the cartridge's own tokenizer, run through the full 24-layer `Qwen3.5-0.8B` hybrid DeltaNet + Full-Attention model (`8` warmup tokens + `24` decode positions x `24` layers = **`576` real FFN evaluations** + **`24` end-to-end full-model decode tokens** comparing full `248,320`-vocab logits and greedy Top-1 token against exact Dense 100%).
- **Models Evaluated:**
  - `lila_qwen35_08b_v26_r4.asi`: `Q4_REPACK` (`4.25 bpw`, `1.95 MB` per FFN matrix; row-major `gate`/`up`, **col-major `ffn_down`**; `140.38 MB/tok` dense FFN).
  - `lila_qwen35_08b_trained.asi`: `Q6_K` (`6.56 bpw`, `3.01 MB` per FFN matrix; row-major `gate`/`up`/`down`; `216.76 MB/tok` dense FFN).
- **Strategies Compared (`p in {0.25, 0.35, 0.50, 0.65, 1.00}`):**
  1. `Dense 100%`: Fused dense `gate+up` + dense `ffn_down`.
  2. `Gate-only`: Full exact `ffn_gate`, pick top-`p` by `|SiLU(gate)|`, sparse exact `ffn_up` (and sparse col-major `ffn_down` on `v26_r4`).
  3. `Down-only (fast)`: Full exact fused `gate+up`, pick top-`p` by exact `|SiLU(gate) * up|`, sparse col-major `ffn_down` on `v26_r4` (zero-masked dense row-major `ffn_down` on `trained`).
  4. `Joint 1-bit` & `Joint 2-bit` (both **Plain** and **orthonormal 1024-pt FWHT Hadamard-rotated**): SIMD AVX2 1-bit `vpshufb` LUT / 2-bit `vpmaddubsw` sketches of BOTH `gate` and `up` -> estimate `|SiLU(gate_hat) * up_hat|` -> pick top-`p` -> fused sparse exact `dot2(gate[c], up[c])` + `ffn_down`.

---

## 2. Sketch Footprint & Build Time (24 Layers x `gate + up` = 48 x `3584 x 1024`)

| Sketch Variant | Format | Total Size | % of `v26_r4` (492 MB) | % of `trained` (598 MB) | Build Time (`v26_r4`) | Build Time (`trained`) |
|---|---|---:|---:|---:|---:|---:|
| **1-bit Plain** | `128 B + 2 B fp16 / row` (64-row tiles) | **21.33 MiB** (22.36 MB) | +4.5% | +3.7% | 405–422 ms | 654–762 ms |
| **2-bit Plain** | `256 B + 2 B fp16 / row` (8-row tiles) | **42.33 MiB** (44.38 MB) | +9.0% | +7.4% | 961–1186 ms | 1131–1378 ms |
| **1-bit FWHT** | `128 B + 2 B fp16 / row` + 1024-pt FWHT | **21.33 MiB** (22.36 MB) | +4.5% | +3.7% | 1059–1386 ms | 1289–2075 ms |
| **2-bit FWHT** | `256 B + 2 B fp16 / row` + 1024-pt FWHT | **42.33 MiB** (44.38 MB) | +9.0% | +7.4% | 1908–3331 ms | 1834–2205 ms |

*Note: Build time is single-threaded dequant + pack; could be parallelized across 2 cores (~1.8x faster) or pre-serialized into `.asi` like `ASI_SEC_SIEVE_SKETCH`, though the RAM/disk footprint (`21.33` / `42.33 MiB`) is fixed.*

---

## 3. Full Quality & Speed Results

### 3A. `Q4_REPACK` (`lila_qwen35_08b_v26_r4.asi`, col-major `ffn_down`) — Run #2 (15 timed runs, uncontended)

| Strategy | Keep | MeanCos | MinCos | TopKRec | LogitCos | Top1Mat | Sk (ms) | GU (ms) | Dn (ms) | **Tot (ms)** | Speedup | **MB/tok** | Min–Max (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dense 100%** | 100% | 1.00000 | 1.00000 | 100.00% | 1.00000 | 24/24 | 0.00 | 19.12 | 25.42 | **44.42** | 1.00x | 140.38 | 41.33–89.75 |
| Gate-only | 25% | 0.81314 | 0.63499 | 48.27% | 0.99552 | 6/24 | 0.00 | 8.67 | 6.96 | **15.75** | 2.82x | 70.19 | 15.18–21.78 |
| Gate-only | 35% | 0.86959 | 0.71993 | 55.95% | 0.99621 | 9/24 | 0.00 | 12.05 | 9.94 | **21.30** | 2.09x | 79.56 | 20.17–25.61 |
| Gate-only | 50% | 0.93139 | 0.84864 | 67.58% | 0.99719 | 9/24 | 0.00 | 12.36 | 13.80 | **26.37** | 1.68x | 93.59 | 24.13–32.40 |
| Gate-only | 65% | 0.97141 | 0.92644 | 78.00% | 0.99811 | 17/24 | 0.00 | 13.12 | 17.20 | **29.92** | 1.48x | 107.63 | 29.05–32.34 |
| Down-only (fast) | 25% | 0.93870 | 0.89068 | 100.00% | 0.99751 | 17/24 | 0.00 | 18.78 | 8.03 | **26.79** | 1.66x | 105.28 | 24.07–32.20 |
| Down-only (fast) | 35% | 0.96732 | 0.93638 | 100.00% | 0.99813 | 19/24 | 0.00 | 19.35 | 11.17 | **30.92** | 1.44x | 109.97 | 25.60–57.47 |
| **Down-only (fast)** | **50%** | **0.98883** | **0.97707** | **100.00%** | **0.99890** | **23/24** | 0.00 | 18.00 | 13.86 | **32.14** | **1.38x** | **116.98** | 30.10–37.44 |
| Down-only (fast) | 65% | 0.99707 | 0.99267 | 100.00% | 0.99937 | 23/24 | 0.00 | 21.90 | 19.83 | **41.88** | 1.06x | 124.01 | 38.55–53.81 |
| Joint 1b Plain | 25% | 0.80620 | 0.54989 | 51.55% | 0.99580 | 9/24 | 4.64 | 5.22 | 7.98 | **18.00** | 2.47x | 57.46 | 15.78–22.37 |
| Joint 1b Plain | 35% | 0.85336 | 0.57100 | 56.89% | 0.99630 | 8/24 | 4.81 | 6.56 | 10.57 | **22.13** | 2.01x | 71.52 | 19.77–27.72 |
| Joint 1b Plain | 50% | 0.90520 | 0.60487 | 64.84% | 0.99689 | 12/24 | 4.51 | 7.59 | 13.62 | **25.29** | 1.76x | 92.55 | 23.27–32.71 |
| Joint 1b Plain | 65% | 0.94212 | 0.62186 | 73.47% | 0.99741 | 14/24 | 4.25 | 8.72 | 17.14 | **29.84** | 1.49x | 113.63 | 28.04–33.01 |
| Joint 2b Plain | 25% | 0.89709 | 0.79540 | 70.88% | 0.99671 | 14/24 | 5.27 | 4.30 | 7.15 | **16.99** | 2.61x | 79.48 | 15.43–26.05 |
| Joint 2b Plain | 35% | 0.93124 | 0.85784 | 73.75% | 0.99720 | 12/24 | 6.30 | 5.55 | 9.92 | **21.50** | 2.07x | 93.54 | 19.44–26.94 |
| Joint 2b Plain | 50% | 0.96221 | 0.91082 | 77.42% | 0.99797 | 13/24 | 7.10 | 8.64 | 15.59 | **30.96** | 1.43x | 114.57 | 25.13–117.97 |
| Joint 2b Plain | 65% | 0.97993 | 0.92572 | 81.37% | 0.99851 | 20/24 | 6.71 | 9.95 | 18.64 | **35.72** | 1.24x | 135.65 | 32.10–55.13 |
| Joint 1b FWHT | 25% | 0.83767 | 0.72062 | 53.93% | 0.99639 | 9/24 | 4.96 | 4.71 | 7.85 | **17.37** | 2.56x | 57.46 | 16.45–32.16 |
| Joint 1b FWHT | 35% | 0.87999 | 0.80089 | 58.54% | 0.99676 | 12/24 | 5.06 | 5.79 | 11.37 | **21.95** | 2.02x | 71.52 | 21.26–27.79 |
| Joint 1b FWHT | 50% | 0.92298 | 0.86694 | 65.73% | 0.99727 | 13/24 | 5.11 | 7.84 | 14.48 | **26.44** | 1.68x | 92.55 | 25.11–32.36 |
| Joint 1b FWHT | 65% | 0.95400 | 0.90977 | 73.83% | 0.99782 | 19/24 | 4.38 | 8.53 | 17.24 | **29.93** | 1.48x | 113.63 | 27.64–33.30 |
| Joint 2b FWHT | 25% | 0.90540 | 0.84188 | 72.39% | 0.99698 | 15/24 | 5.39 | 4.15 | 7.10 | **16.64** | 2.67x | 79.48 | 15.78–20.15 |
| Joint 2b FWHT | 35% | 0.93830 | 0.88326 | 74.81% | 0.99751 | 14/24 | 6.67 | 5.94 | 10.32 | **22.83** | 1.95x | 93.54 | 20.26–29.48 |
| Joint 2b FWHT | 50% | 0.96690 | 0.93661 | 78.17% | 0.99814 | 19/24 | 6.20 | 7.38 | 13.52 | **27.19** | 1.63x | 114.57 | 24.80–33.46 |
| **Joint 2b FWHT** | **65%** | **0.98290** | **0.96519** | **81.83%** | **0.99863** | **24/24** | 6.10 | 8.72 | 17.25 | **32.28** | **1.38x** | **135.65** | 29.46–45.08 |

### 3B. `Q6_K` (`lila_qwen35_08b_trained.asi`, row-major `ffn_down`)

*Because `Q6_K` `ffn_down` is row-major, sparse channel masking cannot skip `ffn_down` weights (`Dn` reads the full `72.25 MB` = `~7.5–8.5 ms`). Timings below take the cleaner uncontended run per row (Run #2 for Dense / Gate-only / Down-only 25–35%; Run #1 for Down-only 50–65% and Joint FWHT/Plain; full logs for both runs are preserved verbatim in `results.txt`).*

| Strategy | Keep | MeanCos | MinCos | TopKRec | LogitCos | Top1Mat | Sk (ms) | GU (ms) | Dn (ms) | **Tot (ms)** | Speedup | **MB/tok** | Run (Min–Max) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Dense 100%** | 100% | 1.00000 | 1.00000 | 100.00% | 1.00000 | 24/24 | 0.00 | 18.62 | 8.44 | **27.08** | 1.00x | 216.76 | R2 (20.17–45.57) / R1: 27.50 |
| Gate-only | 25% | 0.81741 | 0.63034 | 48.35% | 0.99537 | 4/24 | 0.00 | 13.62 | 8.04 | **22.11** | 1.22x | 162.57 | R2 (17.50–25.33) |
| Gate-only | 35% | 0.87197 | 0.72800 | 55.77% | 0.99622 | 9/24 | 0.00 | 14.11 | 7.55 | **21.47** | 1.26x | 169.81 | R2 (16.88–24.93) |
| Gate-only | 50% | 0.93187 | 0.85231 | 67.45% | 0.99720 | 12/24 | 0.00 | 14.93 | 7.50 | **22.01** | 1.23x | 180.63 | R2 (20.09–27.21) |
| Gate-only | 65% | 0.97166 | 0.92262 | 77.95% | 0.99816 | 16/24 | 0.00 | 16.04 | 7.16 | **23.32** | 1.16x | 191.48 | R2 (21.13–27.47) |
| Down-only (fast) | 25% | 0.93988 | 0.88379 | 100.00% | 0.99760 | 16/24 | 0.00 | 16.72 | 7.96 | **24.69** | 1.10x | 216.76 | R2 (21.51–29.86) |
| Down-only (fast) | 35% | 0.96786 | 0.93444 | 100.00% | 0.99811 | 19/24 | 0.00 | 17.46 | 8.30 | **25.93** | 1.04x | 216.76 | R2 (22.81–28.95) |
| Down-only (fast) | 50% | 0.98899 | 0.97608 | 100.00% | 0.99879 | 20/24 | 0.00 | 20.94 | 10.00 | **30.84** | 0.89x | 216.76 | R1 (28.66–42.74) |
| Down-only (fast) | 65% | 0.99706 | 0.99347 | 100.00% | 0.99931 | 23/24 | 0.00 | 21.28 | 9.64 | **31.08** | 0.88x | 216.76 | R1 (26.61–54.35) |
| Joint 1b Plain | 35% | 0.86420 | 0.75522 | 57.59% | 0.99655 | 11/24 | 4.95 | 9.60 | 9.17 | **23.36** | 1.18x | 145.22 | R1 (20.72–41.88) |
| Joint 1b Plain | 50% | 0.91229 | 0.81534 | 65.28% | 0.99714 | 13/24 | 4.95 | 12.03 | 8.91 | **25.55** | 1.08x | 166.87 | R1 (24.36–46.65) |
| Joint 1b Plain | 65% | 0.94709 | 0.84554 | 73.70% | 0.99778 | 13/24 | 5.07 | 14.44 | 8.84 | **28.94** | 0.95x | 188.56 | R1 (26.10–45.79) |
| Joint 1b FWHT | 35% | 0.88119 | 0.76944 | 58.60% | 0.99665 | 11/24 | 4.76 | 8.72 | 8.19 | **21.77** | 1.26x | 145.22 | R1 (19.85–25.75) |
| Joint 1b FWHT | 50% | 0.92357 | 0.83904 | 65.72% | 0.99728 | 12/24 | 4.78 | 10.91 | 8.12 | **23.78** | 1.16x | 166.87 | R1 (22.91–35.51) |
| Joint 1b FWHT | 65% | 0.95419 | 0.90161 | 73.85% | 0.99786 | 13/24 | 4.70 | 13.62 | 8.35 | **26.51** | 1.04x | 188.56 | R1 (25.60–29.72) |
| Joint 2b FWHT | 25% | 0.90691 | 0.82081 | 72.44% | 0.99703 | 10/24 | 6.71 | 6.62 | 8.19 | **20.97** | 1.31x | 152.76 | R1 (18.17–31.31) |
| Joint 2b FWHT | 35% | 0.93921 | 0.87393 | 74.89% | 0.99762 | 15/24 | 7.41 | 9.24 | 8.89 | **25.66** | 1.07x | 167.24 | R1 (22.99–33.75) |
| Joint 2b FWHT | 50% | 0.96767 | 0.93267 | 78.22% | 0.99815 | 18/24 | 6.07 | 10.08 | 7.48 | **23.43** | 1.17x | 188.89 | R1 (22.39–29.17) |
| **Joint 2b FWHT** | **65%** | **0.98320** | **0.96585** | **81.90%** | **0.99866** | **20/24** | 6.34 | 12.34 | 7.60 | **26.30** | **1.05x** | **210.58** | R1 (22.26–30.62) |

---

## 4. Iso-Quality Pareto Analysis (`Q4_REPACK`, `v26_r4.asi`)

Comparing strategies at **matched per-layer cosine similarity** exposes the core trade-off cleanly:

| Quality Tier | Strategy | Keep | MeanCos | MinCos | Top1Mat | **Tot (ms)** | vs Down-only | **MB/tok** | Extra RAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **High (`>= 0.98`)** | **Down-only (fast)** | 50% | **0.98883** | **0.97707** | 23/24 | **32.14 ms** | baseline | **116.98** | **0 MiB** |
| **High (`>= 0.98`)** | Joint 2b FWHT | 65% | 0.98290 | 0.96519 | 24/24 | 32.28 ms | **-0.4% (tie)** | 135.65 (+16%) | +42.33 MiB |
| **Mid (`~0.967`)** | Down-only (fast) | 35% | 0.96732 | 0.93638 | 19/24 | 30.92 ms | baseline | 109.97 | **0 MiB** |
| **Mid (`~0.967`)** | Gate-only | 65% | 0.97141 | 0.92644 | 17/24 | 29.92 ms | +3.3% | 107.63 | **0 MiB** |
| **Mid (`~0.967`)** | **Joint 2b FWHT** | 50% | 0.96690 | 0.93661 | 19/24 | **27.19 ms** | **+13.7% faster** | 114.57 (+4%) | +42.33 MiB |
| **Lossy (`~0.938`)** | Down-only (fast) | 25% | 0.93870 | 0.89068 | 17/24 | 26.79 ms | baseline | 105.28 | **0 MiB** |
| **Lossy (`~0.938`)** | **Joint 2b FWHT** | 35% | 0.93830 | 0.88326 | 14/24 | **22.83 ms** | **+17.3% faster** | 93.54 (-11%) | +42.33 MiB |

---

## 5. Why "Sieve-Everywhere" Fails for SwiGLU FFN (First-Principles Math)

Why does 1-bit Sieve yield massive wins on the LM Head (`248,320 x 1024`) while failing on `Qwen3.5-0.8B` SwiGLU FFN (`3,584 x 1024`)? Three compounding structural factors:

1. **SwiGLU FFN is not ultra-sparse:** Unlike the LM Head (where keeping `K = 64–2048` out of `248,320` rows is `p = 0.03%–0.8%`) or ReLU FFNs (85–95% exact zeros), dense-trained `Qwen3.5-0.8B` SwiGLU (`I = 3584`) spreads energy broadly across channels. Even with an **exact oracle** (`Down-only`, 100% recall), keeping `MeanCos >= 0.985` and `>= 95%` Top-1 match requires `p >= 50%`.
2. **Sketch recall tax inflates `p` by `+15 pp`:** Even with FWHT outlier-smoothing (which recovers `+0.29` `MinCos` on 1-bit and `+0.04` on 2-bit), 2-bit joint scoring only reaches `78.2%` Top-K recall at `p = 50%` and `81.8%` at `p = 65%`. Matching `Down-only @ 50%` quality therefore requires running `Joint 2b FWHT @ 65%`.
3. **The bandwidth inequality breaks on low-bit weights (`Q4_REPACK` / `Q6_K`):**
   - For `gate + up`, the sketch + sparse exact byte ratio relative to dense `gate + up` is:
     $$R_{\text{GU}} = \frac{b_{\text{sketch}}}{b_{\text{weight}}} + p$$
   - On `Q4_REPACK` (`4.25 bpw`): a 2-bit sketch (`2.02 bpw`) is **47.4% of the full weight size**! At `p = 65%`, $R_{\text{GU}} = 0.474 + 0.65 = \mathbf{1.124}$ — **12.4% MORE bytes read than dense `gate+up`!**
   - On `Q6_K` (`6.56 bpw`): a 2-bit sketch is **30.7% of the full weight size**. At `p = 65%`, $R_{\text{GU}} = 0.307 + 0.65 = \mathbf{0.957}$ — only **4.3% byte savings** on `gate+up` (`2.9%` on full FFN), producing a negligible `1.05x` total speedup (`-1.2 ms/tok`) that cannot justify `+42.33 MiB` RAM.
   - Dropping to 1-bit FWHT lowers the byte overhead to `23.9%` (`Q4_REPACK`) / `15.5%` (`Q6_K`), but 1-bit correlation (`~0.64` after `SiLU(g)*u`) is too noisy to rank top-K channels (`Top1 <= 19/24` on `v26_r4`, `13/24` on `trained` even at `p = 65%`).

---

## 6. Recommendation & Follow-Up

- **DROP** Exp C2 for `Qwen3.5-0.8B` (`Q4_REPACK` and `Q6_K`). Do not add per-layer FFN sketches to the production engine or `.asi` cartridge format.
- **Revisit condition:** Only revisit joint FFN sketching if targeting (a) **ReLU / ReLU² / sparsity-regularized MoE/FFN models** where `p <= 15%–20%` preserves `MeanCos >= 0.99`, or (b) **higher-precision weights (`FP16`/`Q8_0`)** where 2-bit sketches cost `<= 25%` of exact weights.
- **High-leverage finding uncovered by Exp C2:** On `v26_r4.asi`, dense col-major `Q4_REPACK` `ffn_down` (`25.42 ms`) is **`3.0x` slower** than dense row-major `Q6_K` `ffn_down` (`8.44 ms`). Benchmarking row-major `Q4_REPACK` `ffn_down` (estimated `~5–6 ms` at 100% exact accuracy) against col-major sparse `Down-only @ 50%` (`13.86 ms` with lossy pruning) could yield a **free `-8 ms/tok` speedup with 100% exact quality and 0 MiB extra RAM**.
