# Exp T2: Native Windows `OVERLAPPED` Raw DMA + Zero-Bubble Ring + `vmovntdqa` AVX2 Microkernel

**Date:** 2026-12-03  
**Hardware:** Intel Core i5-5300U @ 2.30 GHz (2 physical cores / 4 threads, Broadwell AVX2 + FMA + F16C), `INTEL SSDSC2BF240A5L` SATA-III SSD (`C:\`)  
**Discipline:** Zero production edits (`source/engine/asi/`, `source/engine/runtime/`, `source/engine/tools/`, `exp_v27_stack/` untouched). All WSL2 benchmarks serialized under `flock /tmp/asi_bench.lock`, pinned to physical cores `0,2` (`taskset -c 0,2`), with `posix_fadvise(POSIX_FADV_DONTNEED)` cold-cache drops. Temporary `512 MiB` backing files deleted cleanly after each run.

---

## Part A: Native Windows `OVERLAPPED` + IOCP vs WSL2 `O_DIRECT` (`ext4.vhdx`)

**Workload:** `512 MiB` backing file (`%TEMP%\exp_t2_native_512m.bin` on Windows `C:\`, `/tmp/exp_t2_wsl_512m.bin` on WSL2 `ext4.vhdx`), `256 KiB` aligned tiles (`2048` tiles), `QD = 1, 4, 8, 16, 32`, measured both **IDLE** and under **Concurrent AVX2 `Q4_REPACK` Compute** (`n_rows=1024, n_blk=80`, pinned to Core 2 while I/O runs on Core 0).

### IDLE Sequential `256 KiB` Reads
| Queue Depth (`QD`) | Native Windows IOCP (`MB/s`) | WSL2 `O_DIRECT` (`MB/s`) | Native vs WSL2 |
|---:|---:|---:|---:|
| **1** | **270.02** | 188.80 | **+43.0%** (`30.1%` WSL2 tax) |
| **4** | **442.18** | 419.63 | +5.4% |
| **8** | **462.77** | 437.85 | +5.7% |
| **16** | 463.25 | **495.45** | -6.5% |
| **32** | **477.38** | 425.58 | +12.2% |

### Concurrent AVX2 `Q4_REPACK` Compute (Core 2) + SSD Reads (Core 0)
| Queue Depth (`QD`) | Native Windows IOCP (`MB/s` / Iters) | WSL2 `O_DIRECT` (`MB/s` / Iters) | Native vs WSL2 |
|---:|---:|---:|---:|
| **1** | **287.73** (`4,612` iters) | 201.76 (`5,064` iters) | **+42.6%** (`29.9%` WSL2 tax) |
| **4** | 424.89 (`3,085` iters) | **471.82** (`2,562` iters) | -9.9% |
| **8** | 460.41 (`2,904` iters) | **482.49** (`2,482` iters) | -4.6% |
| **16** | 478.71 (`2,413` iters) | **505.91** (`2,345` iters) | -5.4% |
| **32** | 438.99 (`2,617` iters) | **509.51** (`1,993` iters) | -13.8% |

**Part A Key Finding:**  
WSL2 Hyper-V `ext4.vhdx` imposes a **~30% virtualization latency tax at `QD=1`** (`188.80` vs `270.02 MB/s` IDLE; `201.76` vs `287.73 MB/s` Concurrent). However, once **`QD >= 4`** hides the Hyper-V VMBus round-trip latency, WSL2 `O_DIRECT` saturates the physical SATA-III SSD bus at **`471.82–509.51 MB/s`**, matching or slightly exceeding native Windows IOCP (`424.89–478.71 MB/s`). Porting the entire runtime to native Win32 is therefore **not** necessary solely for raw `QD=16` SSD bandwidth.

---

## Part B: Zero-Bubble Double-Buffered `O_DIRECT` Ring + `vmovntdqa` AVX2 ASM

**Workload:** `64` real `Qwen3.8-27B` `Q4_REPACK` tensors (`1,584.62 MiB` total, max tensor `45.16 MiB`, `max_rows=17408`, `max_n_blk=272`) streamed cold (`O_DIRECT` + `posix_fadvise(POSIX_FADV_DONTNEED)`) from `/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen38_27b_v27_r4.asi`.

### 1. Bit-Exact Numerical Parity (`blk.0.attn_gate.weight`, `5120x6144`)
- **`B=1` (`q4_repack_matvec_nt_asm` vs `q4_repack_dot2`):** `max_abs_diff = 0`, `cos = 1.0000000`
- **`B=4` (`q4_repack_batch_nt_asm` vs `q4_repack_dot_1xB`):** `max_abs_diff = 0`, `cos = 1.0000000`

### 2. Compute-Only Microbenchmark (`blk.0.ffn_down.weight`, `45.16 MiB`, `15` iters)
| Batch | Standard Loads (`vmovdqu`) | `vmovntdqa` + `prefetchnta` ASM -> L1 | Speedup |
|---:|---:|---:|---:|
| `B=1` | `0.1363 s` (`4.85 GB/s`) | `0.1410 s` (`4.69 GB/s`) | `0.966x` |
| `B=4` | `0.3719 s` (`1.78 GB/s`) | `0.3827 s` (`1.73 GB/s`) | `0.972x` |
| `B=8` | `0.6027 s` (`1.10 GB/s`) | `0.6606 s` (`1.00 GB/s`) | `0.912x` |

*(On Intel Broadwell Write-Back DRAM, `vmovntdqa` behaves as a normal cached load and staging into an L1D row buffer adds `~3–9%` copy overhead in pure RAM-resident loops.)*

### 3. End-to-End Cold-Cache 27B `O_DIRECT` Streaming (`64` tensors, `1,584.62 MiB`)
| Mode | Batch | `s/pass` | Effective `MB/s` | Speedup vs Sync |
|---|---:|---:|---:|---:|
| `Sync O_DIRECT + Std` | `B=1` | `4.0117` | `395.00` | `1.000x` |
| `Zero-Bubble + Std` | `B=1` | `4.0803` | `388.36` | `0.983x` |
| `Zero-Bubble + vmovntdqa` | `B=1` | `4.3198` | `366.83` | `0.929x` |
| `Sync O_DIRECT + Std` | `B=4` | `5.3613` | `295.57` | `1.000x` |
| `Zero-Bubble + Std` | `B=4` | `4.3788` | `361.89` | **`1.224x`** (`-18.3%` pass time) |
| **`Zero-Bubble + vmovntdqa`** | **`B=4`** | **`4.0342`** | **`392.80`** | **`1.329x`** (`-24.8%` pass time) |

**Part B Key Finding:**  
- At **`B=1`**, AVX2 compute (`4.85 GB/s`) is >10x faster than SSD (`395 MB/s`), so synchronous `O_DIRECT` already runs at SSD wire speed and double-buffering/NT-staging adds slight overhead.
- At **`B=4` (`Die-Bing` batch)**, compute becomes heavy enough (`~1.35 s` exposed in `Sync`) to create a major bubble. **Zero-Bubble double-buffered async `O_DIRECT` + `vmovntdqa` ASM eliminates the compute bubble completely**, cutting `s/pass` from `5.3613 s` to **`4.0342 s`** (**`1.329x` speedup**, `392.80 MB/s` = **99.4% of `B=1` SSD wire speed**).

---

## Final Verdict

| Component | Verdict | Rationale |
|---|---|---|
| **Zero-Bubble Double-Buffered `O_DIRECT` Ring** | **KEEP** | Delivers **`1.22x–1.33x` (`-18.3%` to `-24.8%` `s/pass`)** on `B=4` `Die-Bing` 27B streaming by hiding compute completely behind SSD I/O. |
| **Native Windows IOCP Port** | **ITERATE / OPTIONAL** | Only helps `QD=1` (`+43%`); at `QD>=4`, WSL2 `O_DIRECT` already matches native Windows (`~480–509 MB/s`). Keep Windows IOCP only if shipping a native Windows `.exe` binary. |
| **`vmovntdqa` ASM Staging** | **ITERATE / CONDITIONAL** | Bit-exact (`max_abs_diff = 0`, `cos = 1.0000000`) and paired with Zero-Bubble `B=4` hit the best `392.80 MB/s` (`1.329x`), but on Broadwell WB DRAM it is `-3–9%` in pure compute-only loops; use only for cold-streamed `B>=4` paths or combine with `prefetchnta` without extra L1 copy. |

### Artifacts Created in `exp_t2_native_dma/`
- `win_dma_bench.c` / `win_dma_bench.exe` — Native Windows `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` + IOCP benchmark
- `wsl_odirect_bench.c` / `wsl_odirect_bench` — Apples-to-apples WSL2 `O_DIRECT` `QD=1..32` baseline
- `t2_zerobubble_asm.c` / `t2_zerobubble_asm` — Zero-Bubble double-buffered `O_DIRECT` + `vmovntdqa` AVX2 ASM benchmark on 27B `Q4_REPACK`
- `REPORT.md` — This report
