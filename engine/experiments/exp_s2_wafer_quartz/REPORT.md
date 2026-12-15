# Exp S2: `Wafer-Stream` (`256 KiB` Async `O_DIRECT` Ring) + `Quartz Runner` (Fixed-RAM Hot-Tile Cache + Shared-Wafer `B=1,2,4` Compute)

**Status:** `[MEASURED]`  
**Verdict:** **KEEP**  
**Directory:** `source/engine/experiments/exp_s2_wafer_quartz/`  
**Production Guard:** Zero files modified in `source/engine/asi/` or `source/engine/runtime/`.

---

## 1. Executive Summary

We pitted our storage-native execution architecture (**`Wafer-Stream`** + **`Quartz Runner`**) head-to-head against OS `mmap` on a **`1.0 GiB` (`4096 × 256 KiB` wafers)** tiled model (`/tmp/exp_s2_wafer_1g.bin`, unlinked cleanly after test) built from real `Q4_REPACK` weight tensors (`186` tensors, `252.11 MiB`) of `models/lila_qwen35_08b_v26_r4.asi`.

Key measured outcomes (pinned to physical cores `0,2` under `flock /tmp/asi_bench.lock`, warmup + 3 cold-evicted runs):

1. **Bit-Exact Numerical Parity (`max_abs_diff = 0.000000e+00`, `cos = 1.0000000`):** Every `Wafer-Stream` (`B=1, 2, 4`) and `Quartz Runner` configuration produced bit-exact identical FP32 outputs across all `1,966,080` output elements (`4096 × 480`) compared to `mmap`.
2. **Zero Page-Cache Bloat & Fixed RAM (`18.65 MiB` Peak RSS vs `1,034.18 MiB` Cold `mmap`):** `Wafer-Stream` (`B=1`, `8 MiB` `O_DIRECT` ring, `QD=16`) achieved **`265.12 MB/s`** (`4.0500 s`) with **`0 / 262,144` (`0.00%`)** Linux page-cache residency (`mincore()`) and **`0` major page faults**, beating bounded `mmap + MADV_WILLNEED / MADV_DONTNEED` (`250.84 MB/s`, `4.2806 s`, `100.00%` page cache) while using **`55.4×` less Peak RSS** than cold `mmap`.
3. **Shared-Wafer `B=2` & `B=4` Breaks the Single-Stream SATA Wall (`3.52×` Effective `tok/s`):** Reusing each streamed `256 KiB` wafer across `B=2` and `B=4` candidate vectors simultaneously via `q4_repack_matmul_batch_q8_range` lifted effective candidate throughput from **`0.247 tok/s` (`B=1`)** to **`0.684 tok/s` (`B=2`, `2.77×`)** and **`0.869 tok/s` (`B=4`, `3.52×`)** — **`2.31×` faster** than cold `mmap B=1` (`0.377 tok/s`) at `41.10 MiB` Peak RSS (`0.00%` page cache).
4. **`Quartz Runner` Beats `mmap + MADV_DONTNEED` on Skewed / MoE Access (`2.049` vs `1.674 tok/s`):** With `25%` (`256 MiB`) hot tiles pinned in Quartz's fixed RAM budget and `75%` cold tiles (`25%` active = `192 MiB/token`, 2-of-8 experts), `Quartz Runner + Wafer-Stream` achieved **`2.049 candidate tok/s`** (`962.47 MB/s` effective compute bandwidth, `0.00%` OS page cache), outperforming `mmap + MADV_DONTNEED` (`1.674 tok/s`, `786.44 MB/s`) by **`1.22×`** even when `mmap` retained `90.62%` of the file in the OS page cache.

---

## 2. Experimental Setup & Methodology

- **Hardware / OS:** `Intel(R) Core(TM) i5-5300U CPU @ 2.30GHz` (Broadwell, 2 physical cores / 4 threads, AVX2 + FMA + F16C), `5.7 GiB` RAM, WSL2 Ubuntu 24.04 on `/dev/sdd` (`ext4`, backed by `INTEL SSDSC2BF240A5L` SATA 6Gb/s SSD).
- **Wafer File Format (`/tmp/exp_s2_wafer_1g.bin`):**
  - `4096` aligned `256 KiB` (`262,144 B`) wafers = `1,073,741,824 B` (`1.00 GiB`).
  - Each wafer: `64 B` `WaferHeader` + `480` rows × `544 B/row` (`K=1024`, `16` `Q4_REPACK` blocks of `34 B`) = `261,120 B` real model weights + `960 B` padding.
- **Build Command:**
  ```bash
  gcc -std=c11 -O3 -march=native -mavx2 -mfma -mf16c -fopenmp -pthread \
      -Wall -Wextra -D_GNU_SOURCE \
      -I /home/ticket/workspaces/lila/source/engine/asi \
      -I /home/ticket/workspaces/lila/source/engine/runtime \
      exp_s2_wafer_quartz.c \
      -L /home/ticket/workspaces/lila/source/engine/asi -llila_asi \
      -Wl,-rpath,/home/ticket/workspaces/lila/source/engine/asi \
      -lm -o exp_s2_wafer_quartz
  ```
- **Serialization & Pinning:** Executed via `flock /tmp/asi_bench.lock` and `taskset -c 0,2` (2 physical cores). Each regime ran in its own fresh process so `VmHWM` (`Peak RSS`) reflects true per-regime memory without cross-regime contamination.
- **Cold-Cache Protocol:** Before every pass (1 warmup + 3 timed runs per regime), `posix_fadvise(POSIX_FADV_DONTNEED)` evicted the file from Linux page cache, verified via `mincore()` (`0 / 262,144` pages = `0.00%`).
- **Loadavg:** `loadavg_before = 0.16 0.14 0.12`, `loadavg_after = 11.16 4.58 1.77` (elevated during `Wafer-Stream` runs due to `QD=16` I/O threads entering uninterruptible `D` sleep in Hyper-V `blk-mq` `O_DIRECT` `pread()`).

---

## 3. Bit-Exact Numerical Parity

All `1,966,080` FP32 outputs (`4096 × 480`) were compared against the `mmap` reference (`q4_repack_matvec_range`):

| Comparison | `max_abs_diff` | Cosine Similarity | Status |
|---|---:|---:|---|
| `mmap` vs `Wafer-Stream (B=1)` | `0.000000e+00` | `1.0000000` | **BIT-EXACT** |
| `mmap` vs `Wafer-Stream (B=2, c0..c1)` | `0.000000e+00` | `1.0000000` | **BIT-EXACT** |
| `mmap` vs `Wafer-Stream (B=4, c0..c3)` | `0.000000e+00` | `1.0000000` | **BIT-EXACT** |
| `mmap` vs `Quartz Runner` (active tiles) | `0.000000e+00` | `1.0000000` | **BIT-EXACT** |

---

## 4. Head-to-Head Benchmark Results (Warmup + 3 Cold-Evicted Runs)

### 4.1 Sequential `1.0 GiB` Model Regimes (Regimes 1–4, `QD=16`, `8 MiB` Ring)

| Regime | Median Wall (s) | Min / Max (s) | Effective BW (MB/s) | Candidate `tok/s` | Peak RSS (`VmHWM`) | `mincore()` After | `MajFlt` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **R1: Cold `mmap` (`B=1`)** | `2.6560` | `2.5715 / 3.1934` | `404.27` | `0.377` | `1034.18 MiB` | `100.00%` | `40` |
| **R2: Bounded `mmap + WILLNEED/DONTNEED` (`B=1`)** | `4.2806` | `3.8812 / 4.5362` | `250.84` | `0.234` | `18.14 MiB` | `100.00%` | `0` |
| **R3: `Wafer-Stream` `O_DIRECT` Ring (`B=1`)** | `4.0500` | `3.3973 / 4.9731` | `265.12` | `0.247` | `18.65 MiB` | **`0.00%`** | **`0`** |
| **R4: `Wafer-Stream` Shared-Wafer (`B=2`)** | `2.9254` | `2.5873 / 3.6585` | `367.04` | **`0.684`** (`2.77×`) | `26.11 MiB` | **`0.00%`** | **`0`** |
| **R4: `Wafer-Stream` Shared-Wafer (`B=4`)** | `4.6055` | `4.1150 / 5.6887` | `233.14` | **`0.869`** (`3.52×`) | `41.10 MiB` | **`0.00%`** | **`0`** |

### 4.2 Skewed / MoE / Energy-Shell Regime (Regime 5: `25%` Hot = `256 MiB`, `25%` Cold Active/Tok = `192 MiB`, `5` Tokens/Run)

| Regime | Median Wall (s) | Min / Max (s) | Effective Compute BW (MB/s) | Candidate `tok/s` | Peak RSS (`VmHWM`) | `mincore()` After |
|---|---:|---:|---:|---:|---:|---:|
| **R5: `Quartz Runner` (`256 MiB` Hot + `Wafer-Stream`)** | **`2.4404`** | `2.3993 / 3.1577` | **`962.47`** | **`2.049`** | `273.97 MiB` | **`0.00%`** |
| **R5: `mmap + MADV_DONTNEED` (`448 MiB`/tok)** | `2.9866` | `2.9193 / 3.0940` | `786.44` | `1.674` | `17.37 MiB` | `90.62%` |

### 4.3 Queue-Depth Sensitivity Check (`QD=8` vs `QD=16` on `Wafer-Stream`)

Testing `QD=8` on `Wafer-Stream` degraded throughput to `160.54 MB/s` (`6.6884 s`, `B=1`), `150.65 MB/s` (`7.1276 s`, `B=2`), and `208.84 MB/s` (`5.1415 s`, `B=4`), confirming `Exp S1`'s finding that `QD=16` is required on WSL2 Hyper-V VMBus to keep the SATA SSD pipeline saturated.

---

## 5. Key Insights & Honest Assessment

1. **Why `MADV_DONTNEED` is Not Enough for Truly Larger-than-RAM Models:** In R2 and R5-mmap, `madvise(..., MADV_DONTNEED)` on `MAP_SHARED` unmaps PTEs from the process (`VmHWM = 17.37–18.14 MiB`), but leaves `90.62–100.00%` of the file resident in the Linux OS page cache (`mincore()`). On a `5.7 GiB` host with a `1.0 GiB` file, `mmap` silently uses the OS page cache as a free RAM buffer; on a truly larger-than-RAM model (e.g., `16 GiB` model on `4 GiB` RAM), Linux page-cache thrashing and OOM/reclaim stalls would hit immediately, whereas `Wafer-Stream` (`0.00%` page cache) and `Quartz Runner` (`273.97 MiB` fixed budget, `0.00%` page cache) remain strictly bounded and deterministic.
2. **Why `B=2` Outperformed `B=4` in Raw Wall Time (`2.93 s` vs `4.61 s`):** `q4_repack_matmul_batch_q8_range` in `q4k.h` hard-caps its register pass at `ASI_SPEC_MAX_BATCH_16YMM = 3` (so `B=4` executes two `k_cnt=2` passes over each `256 KiB` wafer, doubling L2/ALU load on 2 physical cores). Even with that extra pass, `B=4` still delivered **`0.869 tok/s`** (**`3.52×`** over `B=1`), while `B=2` hit **`0.684 tok/s`** (**`2.77×`** over `B=1`) with **faster wall time than `B=1`**.
3. **Verdict — KEEP:** `Wafer-Stream` (`256 KiB` `O_DIRECT` ring, `QD=16`, `<= 16 MiB` RAM) + `Quartz Runner` (`256 MiB` pinned hot-tile cache) + Shared-Wafer `B=2,4` batching delivers bit-exact results, `0.00%` OS page-cache bloat, `3.52×` candidate `tok/s` scaling over `B=1` on SATA SSD, and `1.22×` speedup over `mmap` even when `mmap` has `90.62%` OS page-cache residency.

---

## 6. Artifacts

- Source: [exp_s2_wafer_quartz.c](file:///home/ticket/workspaces/lila/source/engine/experiments/exp_s2_wafer_quartz/exp_s2_wafer_quartz.c)
- Runner: [run_bench.sh](file:///home/ticket/workspaces/lila/source/engine/experiments/exp_s2_wafer_quartz/run_bench.sh)
- Raw Output: [benchmark_output.txt](file:///home/ticket/workspaces/lila/source/engine/experiments/exp_s2_wafer_quartz/benchmark_output.txt)
- Cleanup: `/tmp/exp_s2_wafer_1g.bin` verified removed.
