# Exp S1 (Step 0): Universal Storage Tile Profiler (`B_opt` Benchmark)

**Status:** `[MEASURED]`  
**Directory:** `source/engine/experiments/exp_s1_storage_tile/`  
**Production Guard:** Zero files modified in `source/engine/asi/`.

---

## 1. Hardware, OS, and Filesystem Verification

- **Kernel / OS:** `Linux 6.18.58.1-microsoft-standard-WSL2 #1 SMP PREEMPT_DYNAMIC x86_64` (Ubuntu 24.04 WSL2)
- **CPU:** `Intel(R) Core(TM) i5-5300U CPU @ 2.30GHz` (Broadwell, 2 physical cores / 4 logical threads, AVX2 + FMA + F16C, 3 MiB L3 cache)
- **Memory:** 5.7 GiB total, ~4.7 GiB available
- **Workspace & `/tmp` Filesystem (`df -T`):** Both `/tmp` and `/home/ticket/workspaces/lila` reside on `/dev/sdd` (`ext4`, `~987 GiB` free — WSL2 Hyper-V virtual SCSI disk backed by `ext4.vhdx`, distinct from `/mnt/c` drvfs/9p)
- **WSL2 Block Device (`lsblk`):** `/dev/sdd` (`1T`, `ROTA=1` reported by Hyper-V synthetic SCSI, `PHY-SEC=4096`, `LOG-SEC=512`)
- **Underlying Host Physical Disk (`Get-PhysicalDisk`):** `INTEL SSDSC2BF240A5L` (`240 GB` SATA 6Gb/s SSD)
- **Backing File:** `/tmp/exp_s1_backing_512m.bin` (`512 MiB` = `536,870,912` bytes), filled with deterministic non-zero pseudo-random bytes (`xorshift64*`), `fsync()`ed and evicted with `posix_fadvise(POSIX_FADV_DONTNEED)` before measurement, and unlinked cleanly after completion.
- **Page-Cache Bypass Verification:**
  - `O_DIRECT` open: **SUCCEEDED** (`open(..., O_RDONLY | O_DIRECT)` active for all 240 cells; portable `posix_fadvise(POSIX_FADV_DONTNEED)` fallback is implemented if `O_DIRECT` is ever unsupported on a target FS).
  - `mincore()` residency probe before sweep: **`0 / 131,072` pages resident (`0.00%`)**
  - `mincore()` residency probe after sweep: **`0 / 131,072` pages resident (`0.00%`)** — verified 0 Linux page-cache cheating.

---

## 2. Reproducible Source & Build Commands

- **Source:** `source/engine/experiments/exp_s1_storage_tile/exp_s1_tile_profiler.c` (portable pure C11 + POSIX `O_DIRECT`/`pread()` + persistent `pthread` pool for `QD=1..32` + reusable AVX2/FMA `q4_repack` compute load with scalar fallback)
- **Build (AVX2 + FMA):**
  ```bash
  gcc -std=c11 -O3 -mavx2 -mfma -Wall -Wextra -Werror -pthread \
      exp_s1_tile_profiler.c -o exp_s1_tile_profiler -lm
  ```
- **Build (Portable Scalar Fallback):**
  ```bash
  gcc -std=c11 -O3 -Wall -Wextra -Werror -pthread \
      exp_s1_tile_profiler.c -o exp_s1_tile_profiler_scalar -lm
  ```
- **Run Command (used for all data below):**
  ```bash
  ./exp_s1_tile_profiler --size-mib 512 --ms 500 --min-ops 128 --csv exp_s1_results.csv
  ```
- **Sweep Parameters:**
  - Tile sizes (`B_tile`): `4 KiB, 8 KiB, 16 KiB, 32 KiB, 64 KiB, 128 KiB, 256 KiB, 512 KiB, 1 MiB, 2 MiB`
  - Patterns: `SEQ` (advancing atomic `B_tile`-aligned cursor wrapping across `512 MiB`) vs `RAND` (uniform random `B_tile`-aligned offsets across `512 MiB`)
  - Queue depths (`QD`): `1, 2, 4, 8, 16, 32` concurrent `pread()` worker threads
  - CPU interference modes: `IDLE` (0 SIMD threads) vs `SIMD` (`n_cpus - QD` AVX2 FMA + `q4_repack` threads for `QD < 4`, and `2` threads = 1 per physical core for `QD >= 4` so CPU/L3/bus contention persists at high QD)
  - Throughput units: `1 MB = 10^6 bytes`, `1 GB = 10^9 bytes` (with `MiB/s` also recorded in `exp_s1_results.csv`).

---

## 3. `B_opt` Executive Summary

- **Peak Sequential `O_DIRECT` Bandwidth (`IDLE`):** **`505.36 MB/s`** (`0.505 GB/s`, `481.95 MiB/s`) at `B_tile = 2 MiB, QD = 8` (`504.55 MB/s` at `QD = 16`).
- **Peak Sequential `O_DIRECT` Bandwidth (`SIMD`):** **`468.83 MB/s`** (`0.469 GB/s`, `447.11 MiB/s`) at `B_tile = 2 MiB, QD = 32` (`465.14 MB/s` at `B_tile = 256 KiB, QD = 32`).
- **`B_opt` (`IDLE` CPU baseline):** **`64 KiB`** — crosses `>= 80%` of peak sequential `O_DIRECT` bandwidth at `QD = 32` (`412.41 MB/s` = `81.6%`), saturating (`>= 95%` of its peak) at `QD = 32`. `128 KiB` reaches `92.9%` (`469.36 MB/s` at `QD = 32`), and `256 KiB` reaches `96.3%` (`486.80 MB/s` at `QD = 32`, saturating at `QD = 16`).
- **`B_opt` (`SIMD` Concurrent Compute Load):** **`256 KiB`** — under concurrent AVX2 FMA + `q4_repack` contention (`8–28 GFLOP/s`), `64 KiB` and `128 KiB` random-read throughput collapses by `50–55%` (`204.71 MB/s` = `43.7%` and `211.17 MB/s` = `45.0%` of mode peak sequential), whereas `256 KiB` crosses `>= 80%` cleanly at `QD = 32` with **`444.14 MB/s`** (`94.7%` of `SIMD` peak sequential, `87.9%` of `IDLE` peak sequential).

### Random-Read `B_opt` Scaling Summary

| B_tile | IDLE Peak Rand (MB/s) | IDLE Peak QD | IDLE % Peak Seq | SIMD Peak Rand (MB/s) | SIMD Peak QD | SIMD % Mode Seq | SIMD % Idle Seq |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 KiB | 69.32 | 16 | 13.7% | 51.20 | 32 | 10.9% | 10.1% |
| 8 KiB | 121.99 | 32 | 24.1% | 75.12 | 32 | 16.0% | 14.9% |
| 16 KiB | 199.65 | 32 | 39.5% | 111.55 | 32 | 23.8% | 22.1% |
| 32 KiB | 306.80 | 16 | 60.7% | 186.87 | 16 | 39.9% | 37.0% |
| 64 KiB | 412.41 | 32 | 81.6% | 204.71 | 32 | 43.7% | 40.5% |
| 128 KiB | 469.36 | 32 | 92.9% | 211.17 | 16 | 45.0% | 41.8% |
| 256 KiB | 486.80 | 32 | 96.3% | 444.14 | 32 | 94.7% | 87.9% |
| 512 KiB | 489.78 | 32 | 96.9% | 450.58 | 32 | 96.1% | 89.2% |
| 1 MiB | 499.20 | 32 | 98.8% | 461.61 | 32 | 98.5% | 91.3% |
| 2 MiB | 503.96 | 8 | 99.7% | 457.78 | 16 | 97.6% | 90.6% |

---

## 4. WSL2 Hyper-V Virtual Disk vs. Raw Hardware Expectations

1. **Virtualization Path & High Per-Op Latency Floor:** Although the underlying physical drive is a SATA 6Gb/s SSD (`INTEL SSDSC2BF240A5L`), inside WSL2 every `O_DIRECT` `pread()` traverses Linux ext4 -> `blk-mq` -> `hv_storvsc` VMBus ring buffer -> Windows Hyper-V `ext4.vhdx` -> Windows NTFS/storage stack -> AHCI driver and back. This yields a `p50` floor latency of `~210–384 us` at `4 KiB QD=1` (compared to `~50–100 us` on bare-metal SATA SSD and `~15–60 us` on bare-metal PCIe NVMe). Notice also that `lsblk` reports `ROTA=1` for `/dev/sdd` even though the host drive is solid-state.
2. **Tail Latency & Windows Host Scheduling Jitter:** Occasional `p99` spikes (`15–82 ms`, e.g., `IDLE SEQ 64 KiB QD=1..4` and `IDLE RAND 64 KiB QD=8` or `SIMD RAND 512 KiB QD=16`) reflect Hyper-V VMBus interrupt coalescing / Windows host background I/O contention rather than Linux page-cache effects. Driving higher queue depth (`QD = 16..32`) and larger tiles (`>= 256 KiB`) keeps the pipeline saturated through transient host stalls.
3. **Why Concurrent AVX2 Compute Shifts `B_opt` from `64 KiB` to `256 KiB`:** On this 2-core / 4-thread Broadwell CPU (`i5-5300U`, `15W` TDP), running `2–3` AVX2+FMA `q4_repack` threads concurrently triggers CPU wakeup contention for VMBus completion threads, Broadwell AVX2 frequency/TDP throttling, and L3/DRAM contention. High-IOPS small tiles (`4–128 KiB`, requiring `1,600–12,500` syscalls/s) lose `40–55%` of throughput under compute load. Moving to **`B_tile = 256 KiB`** drops required IOPS to `~1,694 IOPS` at `444.14 MB/s` (`87.9%` of Idle peak / `94.7%` of SIMD peak), making `256 KiB` (at `QD = 16..32`) the recommended universal `.asi` streaming tile size (`B_opt`) for this platform.
4. **Raw Bare-Metal Hardware Projection:** On bare-metal Linux without Hyper-V VMBus (`~50 us` SATA SSD or `~20 us` NVMe), per-op syscall/VMBus overhead drops by `3x–10x`, shifting `B_opt` down toward `32–64 KiB` at `QD = 8..16` on SATA/NVMe, while `256 KiB` remains near `95–100%` of sequential line rate with minimal CPU overhead.