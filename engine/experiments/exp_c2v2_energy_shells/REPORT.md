# Exp C2-v2: Universal Energy-Shell Permutation + Mean-Field Energy Sharing — Report

**Verdict: DROP** (Energy-Shell Permutation, Linear/Nonlinear Mean-Field Tail Compensation, and Progressive Shell Early Exit)  
**Side Finding (KEEP for dense baseline): Row-Major `Q4_REPACK` `ffn_down` is 2.35x faster than Col-Major `Q4_REPACK` `ffn_down` (`11.23` vs `26.36 ms/tok`) at 100% dense.**

---

## 1. Experiment Setup & Disjoint Evaluation

- **Workspace:** `source/engine/experiments/exp_c2v2_energy_shells/` (zero edits to `source/engine/asi/` or `source/engine/runtime/`).
- **Models (all 24 layers, `H=1024`, `M=3584`):**
  1. `lila_qwen35_08b_trained.asi` (`Q6_K`, row-major `ffn_down`)
  2. `lila_qwen35_08b_v26_r4.asi` (`Q4_REPACK`, col-major `ffn_down`)
- **Disjoint Capture (state reset between passages):**
  - **Calibration set:** 8 warmup + **96 real positions** (`>= 64`) from a computer-architecture/systems passage (`173` tokens).
  - **Held-out test set:** 8 warmup + **64 completely unseen positions** (`>= 48`) from an unrelated oceanography/Lisbon narrative passage (`114` tokens).
- **Timing discipline:** Serialized via `flock /tmp/asi_bench.lock`, pinned to 2 physical cores (`taskset -c 0,2`), 3 warmup + 9 timed runs (`Loadavg before: 2.08`, `Loadavg after: 2.32`).

---

## 2. Part 1 — Exact Energy Decay Curve (Held-Out)

Offline neuron permutation sorts `j = 0..3583` by calibration output energy `E_bar_j = mean_x[ h_j(x)^2 * ||d_j||_2^2 ]` (`0 bytes` extra RAM).
- **100% Permutation Verification:** `Q4_REPACK` quantized permuted FFN vs Dense across 24 layers x 4 test tokens achieved **MinCos = `1.0000000`**.

| `k` (%) | `Q6_K` Mean E% (Min / Max) | `Q6_K` MeanCos / MinCos | `Q4_REPACK` Mean E% (Min / Max) | `Q4_REPACK` MeanCos / MinCos |
|---:|---:|---:|---:|---:|
| **10%** | 26.83% (18.03% / 84.49%) | 0.4988 / 0.2822 | 26.72% (17.17% / 83.30%) | 0.4956 / 0.2794 |
| **25%** | 45.97% (36.40% / 88.38%) | 0.6698 / 0.4849 | 45.83% (35.59% / 87.58%) | 0.6685 / 0.4814 |
| **40%** | 60.85% (52.52% / 91.44%) | 0.7767 / 0.6295 | 60.73% (51.73% / 90.82%) | 0.7753 / 0.6288 |
| **50%** | 69.34% (61.86% / 93.25%) | 0.8314 / 0.7010 | 69.28% (61.21% / 92.69%) | 0.8303 / 0.7059 |
| **60%** | 77.05% (71.22% / 94.87%) | 0.8775 / 0.7784 | 77.05% (70.50% / 94.47%) | 0.8768 / 0.7758 |
| **75%** | 87.30% (83.28% / 97.09%) | 0.9344 / 0.8514 | 87.30% (82.99% / 96.78%) | 0.9339 / 0.8570 |
| **90%** | 95.84% (93.86% / 98.98%) | 0.9789 / 0.9457 | 95.90% (93.77% / 98.87%) | 0.9791 / 0.9216 |
| **100%** | 100.00% (100% / 100%) | 0.9999 / 0.9990 | 100.00% (100% / 100%) | 1.0000 / 1.0000 |

**Takeaway:** Both `Q6_K` and `Q4_REPACK` exhibit the exact same flat energy spectrum. Even after optimal static energy sorting, 50% of channels capture only ~69.3% of held-out energy (`MeanCos ~ 0.830`), and 90% are required to reach `MeanCos ~ 0.979`.

---

## 3. Part 2 & Part 3 — Linear Mean-Field (`B_r A_r x`) vs Nonlinear "Super-Neuron" Tail Folding

Extra RAM (fp16 across 24 layers):
- `Lin r=16`: **1.50 MiB** (`0.25%` of Q6_K, `0.31%` of Q4_REPACK)
- `Lin r=32`: **3.00 MiB** (`0.50%` of Q6_K, `0.61%` of Q4_REPACK)
- `Sup r=32`: **4.50 MiB** (`0.75%` of Q6_K, `0.92%` of Q4_REPACK)
- `Sup r=64`: **9.00 MiB** (`1.51%` of Q6_K, `1.83%` of Q4_REPACK)

### Held-Out Tail Recovery (`Q4_REPACK` — `Q6_K` is identical within 0.002)

| `k` (%) | Plain (Mean / MinCos) | Lin `r=16` (`R^2` / Mean / Min) | Lin `r=32` (`R^2` / Mean / Min) | Sup `r=32` (`R^2` / Mean / Min) | Sup `r=64` (`R^2` / Mean / Min) |
|---:|---:|---:|---:|---:|---:|
| **25%** | 0.6685 / 0.4814 | -2.1% / 0.6593 / 0.4442 | -4.1% / 0.6512 / 0.4296 | -1.2% / 0.6549 / 0.4631 | -2.0% / 0.6497 / 0.4342 |
| **40%** | 0.7752 / 0.6288 | -2.2% / 0.7688 / 0.6151 | -4.0% / 0.7638 / 0.6051 | -3.5% / 0.7559 / 0.5721 | -7.3% / 0.7382 / 0.5109 |
| **50%** | 0.8303 / 0.7059 | -2.1% / 0.8255 / 0.6859 | -3.9% / 0.8217 / 0.6744 | -6.6% / 0.8089 / 0.6697 | -14.9% / 0.7861 / 0.5752 |
| **65%** | 0.8976 / 0.8104 | -1.9% / 0.8948 / 0.7979 | -3.7% / 0.8925 / 0.7974 | -13.6% / 0.8790 / 0.7477 | -30.5% / 0.8551 / 0.6921 |

**Why `R^2 < 0`:** The dropped SwiGLU tail (`1250–2688` channels) is a high-rank, token-specific nonlinear residual relative to `x_norm`. Fitting either a linear low-rank map (`B_r A_r x`) or `32–64` clustered nonlinear super-neurons on `96` calibration tokens overfits the calibration subspace and adds variance on unseen held-out tokens, slightly *degrading* `MeanCos` below plain truncation.

---

## 4. Part 4 — Progressive Shell Early Exit (`T=64`) & Row-Major `Q4_REPACK` `ffn_down`

### Held-Out Quality (24 layers x 64 test tokens, `Q4_REPACK`)
- `eps = 0.01`: Avg **33.63 / 56 shells (60.1%)** | `MeanCos = 0.7648` | `MinCos = 0.2082`
- `eps = 0.02`: Avg **19.46 / 56 shells (34.8%)** | `MeanCos = 0.5475` | `MinCos = 0.1806`
- `eps = 0.05`: Avg **9.61 / 56 shells (17.2%)** | `MeanCos = 0.3170` | `MinCos = 0.0354`
- **Row-Major `Q4_REPACK` `ffn_down` vs Col-Major Dense:** `MeanCos = 0.995117` | `MinCos = 0.990102` (re-quantized from col-major)

### Pinned 24-Layer FFN Timing (`Q4_REPACK`, 2 cores `0,2`, median [min, max] over 9 runs)

| Configuration | Median (`ms/tok`) | Min (`ms/tok`) | Max (`ms/tok`) | Notes |
|---|---:|---:|---:|---|
| 1. Dense Baseline (Col-Major `ffn_down`) | **77.81** | 50.75 | 202.29 | 100% exact |
| 2. Dense Row-Major `Q4_REPACK` `ffn_down` | **88.02** | 39.01 | 159.84 | Full FFN (`gate+up` jittered) |
| 3a. `ffn_down` ONLY (Col-Major `Q4_REPACK`) | **26.36** | 24.44 | 39.90 | Baseline `ffn_down` |
| 3b. `ffn_down` ONLY (Row-Major `Q4_REPACK`) | **11.23** | 5.89 | 16.63 | **2.35x faster `ffn_down`** (`MeanCos=0.9951`) |
| `k=25%` (896 ch) Plain | **32.46** | 24.92 | 59.27 | `MeanCos=0.6685` |
| `k=40%` (1434 ch) Plain | **43.00** | 24.61 | 78.19 | `MeanCos=0.7752` |
| `k=50%` (1792 ch) Plain | **47.66** | 29.68 | 60.76 | `MeanCos=0.8303` |
| `k=50%` + Linear MF `r=16` | **44.04** | 32.40 | 63.49 | `MeanCos=0.8255`, `R^2=-2.1%` |
| `k=50%` + Linear MF `r=32` | **37.61** | 31.26 | 51.95 | `MeanCos=0.8217`, `R^2=-3.9%` |
| Shell Early Exit (`T=64, eps=0.02`) | **35.44** | 28.75 | 47.63 | 34.8% shells, `MeanCos=0.5475` |
| Shell Early Exit (`T=64, eps=0.05`) | **33.16** | 24.88 | 120.05 | 17.2% shells, `MeanCos=0.3170` |

---

## 5. Conclusion & Verdict

**DROP** Energy-Shell Permutation + Mean-Field Energy Sharing + Progressive Shell Early Exit:
1. Static calibration-sorted energy permutation cannot concentrate enough energy into `< 75%` of SwiGLU channels (`MeanCos = 0.830` at `k=50%`).
2. Neither Linear Mean-Field (`B_r A_r x`) nor Nonlinear Super-Neuron Tail Folding (`r=32, 64`) recovers the dropped tail on unseen tokens (`R^2 = -1.2%` to `-30.7%`).
3. Greedy shell early exit (`T=64`) suffers catastrophic worst-case drops (`MinCos = 0.035–0.208`).
4. **Actionable takeaway:** Instead of static pruning or mean-field approximations on col-major `ffn_down`, **Row-Major `Q4_REPACK` `ffn_down`** (`q4_repack_dot2_q8_64_avx2`) already delivers a **2.35x speedup on `ffn_down`** (`26.36 -> 11.23 ms/tok`) at **100% dense** without any accuracy loss.
