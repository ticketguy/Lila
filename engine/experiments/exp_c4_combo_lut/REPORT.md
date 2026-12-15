# Exp C4: Shared Input-Combination Lookup Tables (`vpshufb` Math vs Broadwell Port-0 Wall)

**Verdict: `ITERATE` on `Q3_COMBOLUT_V2` (needs outlier/mixed-precision for `cos >= 0.990`); `DROP` `Q3_SPLITLUT` and `Q4_COMBOLUT`.**

## 1. Setup & Methodology
- **Hardware & Pinning:** Intel Core i5-5300U (Broadwell, 2 physical cores / 4 threads, AVX2 + FMA + F16C, 3 MiB L3). Physical core IDs detected from `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list` (`0-1`, `2-3` → physical cores `0,2`).
- **Serialization & Load:** Serialized via `flock /tmp/asi_bench.lock`, pinned with `taskset -c 0,2`, `OMP_NUM_THREADS=1`, 2 warmup iterations + 9 timed runs. `/proc/loadavg` before: `5.05 4.57 4.13 4/251`, after: `3.82 4.06 4.00 5/240`.
- **Workload (Real Weights + Real Activations):**
  - **Weights:** All 24 layers' `ffn_gate.weight` and `ffn_up.weight` (`48` matrices × `3584 × 1024` = `176,160,768` weights) extracted from [`lila_qwen35_08b_trained.asi`](file:///home/ticket/workspaces/lila/models/lila_qwen35_08b_trained.asi) (`Q6_K`), dequantized to FP32 reference, and quantized on-the-fly into each candidate format.
  - **Activations:** Real `post_attention_norm` activations captured from 2 tokens (`pos=0,1`) of the `Q6_K` forward pass across all 24 layers (`B=1` and `B=2`).
- **Formats Tested:**
  1. `Q6_K (dot2)`: `6.5625 bpw` production reference (`q6k_dot2_q8k_avx2` with full-row prefetch).
  2. `Q4_REPACK (full-pf)`: `4.250 bpw` per-64 4-bit (`q4_repack_dot2_q8_64_avx2` for `B=1`, `q4_repack_dot_1xB_q8_avx2` for `B=2`, both with full-row prefetch).
  3. `Q3_SPLITLUT (q4k.h)`: `3.125 bpw` existing per-128 split `hi2/lo1` `vpshufb` kernel ([`q4k.h:3251-3443`](file:///home/ticket/workspaces/lila/source/engine/runtime/q4k.h#L3251-L3443)).
  4. `Q3_COMBOLUT_V2` (ours): `3.250 bpw` per-64 3-bit 3-plane (`b2,b1,b0`) 4-weight shared 16-entry `vpshufb` LUT kernel with AVX2-vectorized LUT builder, full-block prefetch, and fused `B=2` LUT reuse ([`exp_c4_combo_lut.c`](file:///home/ticket/workspaces/lila/source/engine/experiments/exp_c4_combo_lut/exp_c4_combo_lut.c)).
  5. `Q4_COMBOLUT` (ablation): `4.250 bpw` per-64 4-bit 4-plane (`b3,b2,b1,b0`) `vpshufb` kernel at the exact same `bpw` as `Q4_REPACK`.

## 2. Results (48 × 3584 × 1024 = 176.16M Weights, 2 Threads)

### Activation Preparation Time (24 × 1024 vectors, mean ms/tok)
| Format | Prep Kernel | Prep ms/tok |
|---|---|---:|
| `Q6_K` | `quantize_vec_q8k` | `0.026 ms` |
| `Q4_REPACK` | `quantize_vec_q8_64` | `0.151 ms` |
| `Q3_SPLITLUT` | `q3_splitlut_build_lut` (scalar) | `10.327 ms` |
| `Q3_COMBOLUT_V2` / `Q4_COMBOLUT` | `q3_v2_build_lut` (AVX2) | `0.114 ms` |

### Head-to-Head Kernel Benchmark & Accuracy vs FP32 Reference
| Format | bpw | MB/tok | Batch | ms/tok med (min / max) | Total (+prep) ms/tok | GB/s (med) | Cosine Sim |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Q6_K (dot2)` | 6.562 | 144.51 | B=1 | 94.54 (72.34 / 97.61) | 94.57 | 1.53 | 0.999928 |
| `Q6_K (dot2)` | 6.562 | 144.51 | B=2 | 66.16 (49.54 / 78.56) | 66.19 | 1.09 | 0.999919 |
| `Q4_REPACK (full-pf)` | 4.250 | 93.59 | B=1 | 62.91 (46.43 / 109.14) | 63.06 | 1.49 | 0.995859 |
| `Q4_REPACK (full-pf)` | 4.250 | 93.59 | B=2 | 40.25 (29.64 / 64.31) | 40.40 | 1.16 | 0.996008 |
| `Q3_SPLITLUT (q4k.h)` | 3.125 | 68.81 | B=1 | 79.81 (59.43 / 162.52) | 90.13 | 0.86 | 0.983161 |
| `Q3_SPLITLUT (q4k.h)` | 3.125 | 68.81 | B=2 | 47.98 (47.66 / 48.25) | 58.30 | 0.72 | 0.983815 |
| **`Q3_COMBOLUT_V2 (ours)`** | **3.250** | **71.57** | **B=1** | **32.76 (23.93 / 33.80)** | **32.87** | **2.18** | **0.984524** |
| **`Q3_COMBOLUT_V2 (ours)`** | **3.250** | **71.57** | **B=2** | **25.30 (23.84 / 38.52)** | **25.41** | **1.41** | **0.985222** |
| `Q4_COMBOLUT (ablation)` | 4.250 | 93.59 | B=1 | 59.90 (47.60 / 112.36) | 60.02 | 1.56 | 0.995926 |
| `Q4_COMBOLUT (ablation)` | 4.250 | 93.59 | B=2 | 40.69 (38.02 / 72.68) | 40.80 | 1.15 | 0.996071 |

## 3. Key Findings
1. **`Q3_COMBOLUT_V2` fixes `Q3_SPLITLUT`'s bottlenecks:**
   - **90× faster LUT build:** Vectorizing the 4-weight combination LUT builder with AVX2 and sharing one 16-entry LUT across all 3 bit-planes (`b2,b1,b0`) cut prep time from `10.327 ms` (`Q3_SPLITLUT`) to `0.114 ms`.
   - **1.92× faster than `Q4_REPACK` on `B=1`:** `32.76 ms` (`2.18 GB/s`) vs `62.91 ms` (`1.49 GB/s`), and `1.59×` faster on `B=2` (`25.30 ms/tok` vs `40.25 ms/tok`).
2. **Accuracy wall at 3-bit (`cos < 0.990`):**
   - Both `Q3_SPLITLUT` (`0.9832`) and `Q3_COMBOLUT_V2` (`0.9845`) fall short of the `cos >= 0.990` threshold on real Qwen3.5 `ffn_gate`/`ffn_up` weights.
   - The `Q4_COMBOLUT` ablation (`4.250 bpw`) achieves `cos = 0.9959` (slightly better than `Q4_REPACK`'s `0.9959`), proving that the `int8_t` LUT quantization itself is accurate and that `0.9845` is purely the 3-bit (8-level) weight quantization noise.
3. **Port-5 `vpmovsxbw`/`vpshufb` ceiling at 4-bit:**
   - At equal `4.250 bpw`, `Q4_COMBOLUT` (`59.90 ms` B=1, `40.69 ms` B=2) only ties `Q4_REPACK` (`62.91 ms` B=1, `40.25 ms` B=2) because 4 bit-planes × 2 passes saturates Broadwell Port 5 (`vpshufb` + `vpmovsxbw`).

## 4. Verdict & Next Step
- **`Q3_SPLITLUT`:** **DROP** (slow `0.86 GB/s`, `10.33 ms` LUT build, `cos = 0.9832`).
- **`Q4_COMBOLUT`:** **DROP** (passes `cos >= 0.990`, but ties `Q4_REPACK` at `4.25 bpw`).
- **`Q3_COMBOLUT_V2`:** **ITERATE** — the `vpshufb` kernel itself is a clear speed win (`1.92×` faster than `Q4_REPACK` on `B=1`, `2.18 GB/s` vs `1.49 GB/s`), so if paired with a sparse FP16/INT8 outlier residual or mixed-precision (`Q4` on sensitive layers, `Q3_COMBOLUT_V2` on insensitive layers) to lift `cos >= 0.990`, it is a viable path.
