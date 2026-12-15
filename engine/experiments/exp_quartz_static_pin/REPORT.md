# Exp Quartz Static Pin (Step 1): `Quartz Runner` Static Pinning + `O_DIRECT` Audit vs. `llama.cpp --mmap` (`5.0 GiB` Cgroup)

**Date:** 2026-12-04  
**Host Environment:** Lenovo ThinkPad T450s, Intel Core i5-5300U @ 2.30 GHz (2 physical cores / 4 threads, AVX2 + FMA + F16C), WSL2 Ubuntu 24.04 (`5,864 MiB` VM RAM).  
**Cgroup & Timing Discipline:** Every 27B run executed inside an identical **`5.0 GiB` Linux cgroup v2 cap (`systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0`)** (`memory.max = 5368709120`, `memory.swap.max = 0`), serialized under `flock /tmp/asi_bench.lock`, pinned to physical cores `0,2` (`taskset -c 0,2`, `threads=2`), with `posix_fadvise(POSIX_FADV_DONTNEED)` cold-cache eviction before start.  
**Production Edits:** None (`source/engine/asi/`, `source/engine/runtime/`, `source/engine/tools/`, `exp_v27_stack/`, and `exp_p3_jacobi_tree/` untouched; original `26.89 GiB` `Q8_0` GGUF strictly read-only at `28,887,832,640` B).

---

## 1. Root-Cause Audit of Prior SSD-Read Accounting & Static Pinning Bugs

Before benchmarking, we audited the prior `asi_planner.c` / `asi_graph_vm.c` code and found **three exact causes** for the earlier discrepancy and under-utilization of RAM:

1. **Why `Quartz Runner` left `~3+ GiB` of RAM empty (`<= 2 MiB` filter bug):**
   - `asi_planner.c` previously gated Pass 2 pinning on `t->data_size + 2 * 4096 <= 2 MiB`. Because 27B trunk weights (`ffn_gate`, `ffn_up`, `ffn_down`, `attn_qkv`, `attn_gate`, `ssm_out`) are `16.9–45.2 MiB` each, **zero** large tensors were ever pinned, leaving `~3.4 GiB` of RAM unused while streaming `14.27 GB/tok`.
   - **Fix:** Added forward-order static whole-layer pinning across ALL tensor sizes (`Pass 1`: small `<= 512 KiB`, `Pass 2`: `output.weight` `1.29 GB`, `Pass 3`: forward-order trunk layers up to `--pin-mb`), using zero-copy `O_DIRECT` reads directly into `posix_memalign` buffers.
2. **Accidental `output.weight` `pin_count` leak in `asi_graph_vm_enable_sieve`:**
   - When `asi_graph_vm_enable_sieve` fell back to `vm_get_weight(vm, lm_idx)`, it never called `release_weight(...)`, leaving `output.weight` (`1.29 GB`) accidentally stuck in `large_slots` without appearing in `quartz_pinned_bytes`.
   - **Fix:** Added explicit `release_weight` calls in `asi_graph_vm_enable_sieve`, and separated `init_ssd_bytes_read` from decode `ssd_bytes_read` via `asi_planner_reset_decode_stats()`.
3. **Why 8-thread `512 KiB` striping hurt on 2-core Broadwell (`346 MB/s` vs contiguous `O_DIRECT`):**
   - Splitting a contiguous `28–45 MiB` tensor across 8 user-space `pread` threads on `taskset -c 0,2` caused 12-thread CPU contention and out-of-order LBA requests. Keeping contiguous `O_DIRECT` `pread` with a single async `large_io_worker` lookahead thread avoids contention.

### 4-Way I/O Counter Reconciliation (`internal == /proc/self/io read_bytes == rchar ≈ /sys/block/sdd/stat`)

| Workload | `internal_gb_tok` | `proc_rb_gb_tok` | `proc_rc_gb_tok` | `sdd_gb_tok` | Max Spread |
|---|---:|---:|---:|---:|---:|
| **`0.8B` Unpinned** (`--pin-mb 25`, `n=16`) | `0.4495` | `0.4495` | `0.4495` | `0.4495` | **`0.00%`** |
| **`0.8B` Quartz-Pinned** (`--pin-mb 128`, `n=16`) | `0.3409` | `0.3409` | `0.3409` | `0.3409` | **`0.00%`** |
| **`27B` ASI Unpinned** (`--pin-mb 25`, `n=8`) | `14.2718` | `14.2718` | `14.2718` | `14.2782` | **`0.04%`** |
| **`27B` ASI Quartz-Pinned** (`--pin-mb 3200`, `n=8`) | `10.9434` | `10.9434` | `10.9434` | `10.9447` | **`0.01%`** |
| **`27B` `llama.cpp --mmap`** (`Q4_0`, `n=8`) | — | `16.1493` | `0.0014` *(mmap)* | `16.1500` | **`0.004%`** |

*(All `0.8B` runs matched `16/16` tokens `2367,40,13,198,16,13,561,1118,854,264,491,1455,369,3568,310,279`; all `27B` ASI runs matched `8/8` tokens `13,220,16,13,3437,369,279,6463`.)*

---

## 2. `5.0 GiB` Cgroup (`MemorySwapMax=0`) `B=1` Zero-Speculation Comparison (`Qwen3.8-27B`, `n=8`, WSL `ext4`)

> **Strict Apples-to-Apples:** Same `5.0 GiB` cgroup (`MemoryMax=5G, MemorySwapMax=0`), same WSL `ext4` SSD, same `taskset -c 0,2` (`-t 2`), same `n=8` decode tokens, **zero speculation**.

| Engine / Mode | Weight Format | `tok/s` *(mean)* | `s/tok` *(mean / med / min)* | Wall Time *(load + prefill + decode)* | SSD Read / tok (`GB` / `GiB`) | `VmHWM` (`MiB`) | Cgroup `memory.peak` (`MiB`) | `MajFlt` | Cold Page-Cache | Parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`llama.cpp --mmap` (`B=1`, `tg8`)** | GGUF `Q4_0` (`14.63 GiB`) | `0.02014` | `49.66 s` *(pure `avg_ns/8`)* | `524.36 s` | `16.15 GB` / `15.04 GiB` | `5,048.7` | `5,120.0` *(100% cap)* | `4,574` | N/A (`mmap`) | — |
| **ASI `Wafer-Stream B=1` Unpinned** (`--pin-mb 25`) | `Q4_REPACK` (`14.57 GiB` active) | `0.01847` | `54.15 s` / `51.44 s` / `38.28 s` | `517.94 s` | `14.27 GB` / `13.29 GiB` | **`1,809.5`** | **`1,811.7`** | **`3`** | `0.00%` | `8/8` |
| **ASI `Wafer-Stream + Quartz` Static Pin** (`--pin-mb 3200`) | `Q4_REPACK` (`3.12 GiB` pinned) | **`0.03341`** *(**`0.03569` med**)* | **`29.93 s`** / **`28.02 s`** / **`27.14 s`** | **`300.68 s`** | **`10.94 GB`** / **`10.19 GiB`** | `3,740.5` | `3,745.3` | **`5`** | **`0.00%`** | **`8/8`** |

---

## 3. Key Findings

1. **Quartz Static Pinning Beats `llama.cpp --mmap` Even at `B=1` (Zero Speculation):**
   - Inside the identical `5.0 GiB` cgroup (`MemorySwapMax=0`), `llama.cpp --mmap` hit the `5,120.0 MiB` RAM ceiling (`4,574` major page faults) and suffered Linux LRU cyclic-scan thrashing (`16.15 GB/tok` = `49.66 s/tok` pure decode, `524.36 s` total wall time).
   - `ASI Wafer-Stream + Quartz` static pinning (`3,198.9 MiB` / `513` of `851` tensors pinned: small norms/routers + `output.weight` + first trunk layers) cut SSD reads to **`10.94 GB/tok`** (**`-32.2%`** vs `llama.cpp`), delivering **`0.03341 tok/s` mean / `0.03569 tok/s` median (`1.66×`–`1.77×` faster than `llama.cpp --mmap B=1`)** and **`1.74×` faster wall-to-wall (`300.68 s` vs `524.36 s`)**, while using **`1,374.7 MiB` less RAM (`3,745.3 MiB` vs `5,120.0 MiB`)** and **`0.00%`** cold page-cache pollution.
2. **Ready for Step 2 (Bulletproof Head-to-Head Suite):**
   - `llama-lookup` and `llama-perplexity` are built and `/tmp/qwen38_27b_q4_0.gguf` is ready in `/tmp` for the multi-rep `64–128` token `27B` comparison (`ASI Set-Tree` vs `llama-lookup`), `0.8B` `N=15` in-RAM benchmark, and `Q4` vs `Q8_0` Perplexity/KL quality check.
