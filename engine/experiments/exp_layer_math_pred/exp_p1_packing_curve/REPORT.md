# Exp P1: Exact `K = 1, 4, 8, 16, 32` Parallel Packing Curve on Real `27B`

**Date:** 2026-12-03  
**Harness:** `/home/ticket/workspaces/lila/source/engine/experiments/exp_layer_math_pred/exp_p1_packing_curve/exp_p1_packing.c` (local `asi_graph_vm.c` / `asi_planner.c` copy with `max_batch >= 32`, unused `SLOT_LOGITS` 31 MiB allocation removed, and byte-weighted `Quartz` counters).  
**Environment & Discipline:**
- Host: Intel Core i5-5300U @ 2.30 GHz (2 physical cores / 4 threads, AVX2 + FMA + F16C), WSL2 Ubuntu 24.04.
- Every timed run acquired `flock /tmp/asi_bench.lock`, pinned to physical cores `0,2` (`taskset -c 0,2`, `threads=2`), and dropped OS page cache via `posix_fadvise(POSIX_FADV_DONTNEED)` before cold SSD runs (`mincore()` cold page-cache = `0.00%`, `MajFlt = 0` on all 40 runs).
- Zero production edits (`source/engine/asi/`, `source/engine/runtime/`, `source/engine/tools/`, and `source/engine/experiments/exp_v27_stack/` untouched).

---

## 1. Exact Argmax Parity Verification (`K/K`, `mismatch = 0`)

- **`0.8B`** (`qwen35_08b_v27_vm.asi`, `--ram-budget-mb 192`, `--token 9707`, `V = 248,320`):
  - `K = 1` reference argmax: `2367`
  - `K ∈ {1, 4, 8, 16, 32}` across `N = 5` runs each (`25` runs total): **`internal_mismatch = 0`, `ref_mismatch = 0`** (`100%` exact `K/K` parity).
- **Real `27B`** (`qwen38_27b_v27_r4.asi`, `--ram-budget-mb 1024`, `--token 9707`, `V = 248,320`):
  - `K = 1` reference argmax: `13`
  - `K ∈ {1, 4, 8, 16, 32}` across `N = 3` runs each (`15` runs total): **`internal_mismatch = 0`, `ref_mismatch = 0`** (`100%` exact `K/K` parity).

---

## 2. `0.8B` Cold-Cache Packing Curve (`--ram-budget-mb 192`, `N = 5` Runs per `K`)

- **Demanded weight bytes per pass:** `683,529,472 B` (`651.86 MiB`)
- **Byte-weighted `Quartz` hit rate (`pinned_demanded_bytes / total_demanded_bytes`):** `73,053,440 / 683,529,472` = **`10.69%`** (`10.6877%`)
- **Wafer-Ring byte-weighted hit rate:** `328,355,840 / 683,529,472` = **`48.04%`** (`48.0383%`)
- **`O_DIRECT` SSD read per pass:** `383.27 MiB`

| `K` | Median `s/pass` | Min / Max `s/pass` | `+Δs` vs `K=1` | `%Δ` vs `K=1` | `s/slot` | `slots/sec` | `Quartz` Hit % (Byte) | `VmHWM` (`MiB`) | `MajFlt` | `mincore()` Cold % | Median SSD `MB/s` | Parity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `1` | `1.7652` | `1.2238` / `4.3536` | `+0.0000` | `+0.00%` | `1.7652` | `0.5665` | `10.69%` | `378.0` | `0` | `0.00%` | `248.0` | `1/1` |
| `4` | `1.5592` | `1.2377` / `2.6461` | `-0.2060` | `-11.67%` | `0.3898` | `2.5654` | `10.69%` | `381.1` | `0` | `0.00%` | `308.6` | `4/4` |
| `8` | `1.5630` | `1.4313` / `2.0444` | `-0.2022` | `-11.45%` | `0.1954` | `5.1184` | `10.69%` | `385.8` | `0` | `0.00%` | `306.1` | `8/8` |
| **`16`** | **`1.9935`** | `1.8964` / `2.3001` | **`+0.2283`** | **`+12.93%`** | `0.1246` | **`8.0261`** | `10.69%` | `395.0` | `0` | `0.00%` | `282.0` | `16/16` |
| `32` | `4.0192` | `2.3932` / `4.6460` | `+2.2540` | `+127.69%` | `0.1256` | `7.9618` | `10.69%` | `413.8` | `0` | `0.00%` | `252.6` | `32/32` |

- `0.8B` `/proc/loadavg`: `0.50` before `K=1` -> `1.58` after `K=32`.
- **`K_sweet` on `0.8B`:** **`K = 16`** (`+12.93%` vs `K=1`, `14.17x` higher slot throughput than `K=1`).

---

## 3. Real `27B` Cold-Cache Packing Curve (`--ram-budget-mb 1024`, `N = 3` Runs per `K`)

- **Demanded weight bytes per pass:** `15,648,536,576 B` (`14,923.6 MiB`)
- **Byte-weighted `Quartz` hit rate (`pinned_demanded_bytes / total_demanded_bytes`):** `23,115,776 / 15,648,536,576` = **`0.15%`** (`0.1477%`, `22.0 MiB` pinned small tensors `<= 512 KiB`)
- **Wafer-Ring byte-weighted hit rate:** `1,350,860,800 / 15,648,536,576` = **`8.63%`** (`8.6325%`)
- **`O_DIRECT` SSD read per pass:** `13,613.29 MiB` (`13.29 GiB`)

| `K` | Median `s/pass` | Min / Max `s/pass` | `+Δs` vs `K=1` | `%Δ` vs `K=1` | `s/slot` | `slots/sec` | `Quartz` Hit % (Byte) | `VmHWM` (`MiB`) | `MajFlt` | `mincore()` Cold % | Median SSD `MB/s` | Parity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `1` | `47.2938` | `39.1226` / `49.1283` | `+0.0000` | `+0.00%` | `47.2938` | `0.0211` | `0.15%` | `1,828.0` | `0` | `0.00%` | `349.9` | `1/1` |
| `4` | `44.0843` | `42.4705` / `44.7433` | `-3.2095` | `-6.79%` | `11.0211` | `0.0907` | `0.15%` | `1,831.2` | `0` | `0.00%` | `415.1` | `4/4` |
| **`8`** | **`52.7995`** | `52.1847` / `53.1109` | **`+5.5057`** | **`+11.64%`** | **`6.5999`** | **`0.1515`** | `0.15%` | `1,839.2` | `0` | `0.00%` | `410.0` | `8/8` |
| `16` | `65.4340` | `61.3590` / `72.7882` | `+18.1402` | `+38.36%` | `4.0896` | `0.2445` | `0.15%` | `1,854.9` | `0` | `0.00%` | `429.1` | `16/16` |
| `32` | `124.1520` | `102.9214` / `134.0181` | `+76.8582` | `+162.51%` | `3.8798` | `0.2577` | `0.15%` | `1,886.9` | `0` | `0.00%` | `381.4` | `32/32` |

- `27B` `/proc/loadavg`: `1.08 0.80 0.35` before `K=1` -> `1.83 1.67 1.20` after `K=32`.

---

## 4. Key Findings & `K_sweet`

1. **Exact `K_sweet` on Real `27B`:** **`K_sweet = 8`**.
   - At `K = 8`, one shared cold SSD pass (`13.61 GiB` read at `410.0 MB/s`) evaluates `8` parallel branches in **`52.80 s`** (`+5.51 s` / **`+11.64%`** over `K = 1` median `47.29 s`), well within the `<= +25%` pass-time budget, delivering **`0.1515 slots/sec`** (`6.60 s/slot`, **`7.17x`** higher slot throughput than `K = 1`).
   - At `K = 16`, pass time rises to `65.43 s` (`+38.36%`), crossing the `+25%` threshold as CPU matvec compute overtakes SSD I/O hiding.
   - At `K = 32`, pass time jumps to `124.15 s` (`+162.51%`), becoming fully compute-bound on 2 physical cores.
2. **Byte-Weighted `Quartz` Reality:**
   - Under `--ram-budget-mb 1024`, `Quartz` pins `22.0 MiB` of small tensors (`<= 512 KiB`), which is **`0.15%`** (`0.1477%`) of total demanded weight bytes (`15.65 GB`), while `Wafer-Stream` ring/large-slot reuse accounts for `8.63%` (`1.35 GB`) and `O_DIRECT` streams the remaining `13.61 GiB` cleanly with `0` major page faults and `0.00%` OS page-cache residency.
