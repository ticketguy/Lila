# ASI v2.7 Real `Qwen3.8-27B` 3-Way Stack Validation Report

**Date:** 2026-12-02  
**Host Environment:** WSL2 Ubuntu 24.04 on Intel Core i5-5300U @ 2.30 GHz (2 physical cores / 4 threads, AVX2 + FMA + F16C), `5,864 MiB` RAM (`~4,880–4,980 MiB` `MemAvailable`), `2,048 MiB` Swap.  
**Timing Discipline:** All timed runs serialized under `flock /tmp/asi_bench.lock`, pinned to physical cores `0,2` (`taskset -c 0,2`, `threads=2`), with `posix_fadvise(POSIX_FADV_DONTNEED)` cold-cache drops before every 27B storage-native arm.  
**Production Edits:** None (`source/engine/asi/`, `source/engine/runtime/`, `source/engine/tools/` untouched; original 27B GGUF strictly read-only).

---

## Block 1: Model Inventory, Quantization & Active Bytes/Token

- **`llama.cpp` Host Check:** Checked WSL PATH, Windows PATH (`where.exe`), and `/mnt/c/Workstation/` — **`llama.cpp` binary (`llama-cli` / `llama-bench`) not installed on host** (per rules, no packages were installed).

| Artifact | Path | Format & Quantization | File Size | Active Bytes / Token |
|---|---|---|---|---|
| **Original 27B GGUF** (read-only) | `/mnt/c/Workstation/AI-Models/Language/Qwen/AtomicChat-Qwen3.8-27B-Uncensored/Qwen3.8-27B-Uncensored-Q8_0.gguf` | GGUF `Q8_0` | `26.90 GiB` (`28,887,832,640` B) | `26.90 GiB` |
| **ASI v2.7 27B Cartridge** | `models/qwen38_27b_v27_r4.asi` | `ASIG0002` (579 nodes) + `ASISV01` (`H=5120`), 64 layers (48 DeltaNet + 16 GQA), `Q4_REPACK` trunk + `Q8_0` embd/lm_head (`256 KiB` wafer-aligned) | **`14.86 GiB`** (`15,213.54 MiB` / `15,952,551,936` B) | **`14.57 GiB`** (`14,923.6 MiB` weights) |
| **ASI v2.7 0.8B Cartridge** | `models/qwen35_08b_v27_vm.asi` | `ASIG0002` (219 nodes), 24 layers, `Q4_REPACK` trunk + `Q6_K` embd | `554.81 MiB` (`581,763,072` B) | `452.9 MiB` |
| **Gate 2 3-Loop MoE (In-RAM)** | `layer23_vm_planner/gate2_loop_moe.asi` | `ASIG0002` (9 nodes, `LOOP` x3, Top-2 of 4 experts, `F32`) | `0.41 MiB` (`430,080` B) | `0.4 MiB` |
| **3-Loop Top-2 MoE (Quartz Cold)** | `bench_27b/moe_3loop_quartz.asi` | `ASIG0002` (41 nodes, `blk.0` `LOOP` x3 + 8 cold MoE layers, Top-2 of 4 experts, `F32`) | `27.22 MiB` | `27.2 MiB` |

---

## Block 2: Apples-to-Apples Performance (`B=1` vs `mmap` vs `v2.6.0` vs `Die-Bing`)

> **Metric Separation:** `B=1` accepted `tok/s` is kept strictly separate from `Die-Bing` (`B=2`, `B=4`) `Anchor` parallel branch `branch-tok/s` and `s/pass`.

### 2A. Live `v2.6.0` Baseline (`source/engine/lila-asi-cli --mode exact -t 2`)
| Model | Result | Prefill | Decode (`B=1`) | `VmHWM` | `MajFlt` |
|---|---|---|---|---|---|
| `0.8B` (`qwen35_08b_v27_vm.asi`, `n=16`) | **PASS** | `13 tok in 1632.3 ms (8.0 tok/s)` | **`7.56 tok/s`** (`2115.5 ms`) | `540.0 MiB` (`552,972 KiB`) | `17` |
| `27B` (`qwen38_27b_v27_r4.asi`, `n=2`) | **FAIL / TIMEOUT (`45s`, `EXIT=124`)** | Stalled on demand-paged `mmap` | — | — | — |

*(Note: `asi-v27-vm-cli` on `0.8B` `IN_RAM` achieved `9.14 tok/s` decode, `VmHWM=577.2 MiB`.)*

### 2B. Real `Qwen3.8-27B` Head-to-Head Storage-Native Benchmark (`--tokens 9707 --max-tokens 4`, Cold Start)

| Arm | Runner / Mode | `s/tok` (Decode `B=1`) | `tok/s` (`B=1`) | Wall Time (`ELAPSED`) | `Init` + `Prefill` | Speedup vs Arm 1 | Tokens (`4/4` Parity) |
|---|---|---|---|---|---|---|---|
| **Arm 1: Baseline `mmap + MADV_WILLNEED/DONTNEED`** | `asi-v27-vm-cli --mmap-stream` | `44.33 s/tok` | `0.0226 tok/s` | `326.19 s` | `13.84 s` + `170.06 s` | `1.00x` | `13,220,16,13` |
| **Arm 2: `ASI v2.7` Stack (`B=1`)** | `Quartz 2048 MiB` + `Wafer-Stream O_DIRECT QD=16` | **`36.89 s/tok`** | **`0.0271 tok/s`** | **`154.76 s`** | `1.09 s` + `38.51 s` | **`1.20x` decode / `2.11x` wall** | **`13,220,16,13` (100% match)** |

### 2C. Real `Qwen3.8-27B` `Die-Bing` Parallel Branch Throughput (1 Shared SSD Pass, `Anchor` Mode)

| Arm | Batch `B` | Shared SSD `s/pass` | `Anchor` Parallel Branch Speed | Branch Speedup vs `B x B=1` | Argmax Parity |
|---|---|---|---|---|---|
| **Arm 3A: `ASI v2.7 + Die-Bing`** | `B=2` | `40.436 s/pass` | **`0.0495 branch-tok/s`** | `1.83x` (`73.78s` -> `40.44s`) | `2/2` (`branch_mismatch=0`, `13,220,16,13`) |
| **Arm 3B: `ASI v2.7 + Die-Bing`** | `B=4` | **`38.054 s/pass`** | **`0.1051 branch-tok/s`** | **`3.88x`** (`147.56s` -> `38.05s`) | **`4/4`** (`branch_mismatch=0`, `13,220,16,13`) |

---

## Block 3: Memory Residency, Page Faults, SSD Bandwidth & 27B Coherence Proof

| Arm | `VmHWM` (`Peak RSS`) | `MajFlt` | `mincore()` Cold Page-Cache | Sustained SSD `MB/s` | Total `O_DIRECT` Read | `Quartz` Hit % |
|---|---|---|---|---|---|---|
| **Arm 1 (`mmap + MADV_WILLNEED/DONTNEED`)** | `1,556.6 MiB` (`1,593,912 KiB`) | `2,737` | `13.68%` (OS page-cache pollution) | N/A (OS page fault I/O) | `0.00 MiB` | `100.00%` (mmap) |
| **Arm 2 (`Wafer-Stream O_DIRECT`, `B=1`)** | `1,831.5 MiB` (`1,875,428 KiB`) | **`0`** | `3.59%` | **`377.4 MB/s`** | `50,611.02 MiB` | `52.97%` |
| **Arm 3A (`Die-Bing B=2`)** | `1,832.7 MiB` (`1,876,520 KiB`) | **`0`** | `3.22%` | **`366.8 MB/s`** | `87,586.02 MiB` | `52.98%` |
| **Arm 3B (`Die-Bing B=4`)** | `1,834.8 MiB` (`1,878,664 KiB`) | **`0`** | **`0.00%`** | **`414.5 MB/s`** | `87,586.02 MiB` | `52.98%` |

### Verbatim `Qwen3.8-27B` Coherence Proof (`--ram-budget-mb 2048`, `n=16`, `O_DIRECT`)
- **Prompt:** `"Explain in two clear sentences how CPU caches speed up programs:"`
- **Verbatim Output Text:**
  ```text
   first, describe the basic mechanism of storing recently used data in fast on-chip
  ```
- **Token IDs:** `1118,11,7276,279,6557,16456,314,26678,5742,1429,795,303,4778,383,11249,558`
- **Telemetry:** `VmHWM = 1,859.0 MiB` (`1,903,372 KiB`, strictly `< 2048 MiB` budget), `MajFlt = 0`, `cold_pagecache_pct = 0.00%`, `ssd_mb_s = 367.4 MB/s`, `quartz_hit_pct = 52.94%`, `ELAPSED = 1087.85 s`.

---

## Block 4: `Quartz Runner` Expert/Tile Cache Hit Rate (3-Loop MoE & Consecutive Tokens)

| Workload | Mode & Budget | Pinned / Cold Tensors | `Quartz` Hit Rate (3 Loop Passes & Consecutive Tokens) | `ssd_mb` / `ssd_mb_s` | `mincore()` Cold Page-Cache | `MajFlt` |
|---|---|---|---|---|---|---|
| **`gate2_loop_moe.asi`** (`n=4` tokens, 3 loops/tok) | `IN_RAM` (`0.4 MiB`) | `8` pinned / `0` cold | **`100.00%`** | `0.00 MiB` | `0.00%` | `1` |
| **`moe_3loop_quartz.asi`** (`n=1` token, `blk.0` 3-loop + 8 cold layers) | `LARGER_THAN_RAM` (`--ram-budget-mb 24`, `8.2 MiB` pinned) | `29` pinned / `19` cold (`o_direct=1`) | **`100.00%`** (all 3 loop passes on `blk.0` hit pinned `Quartz Runner`; cold layers pre-staged in `Wafer-Stream` ring) | `27.20 MiB` / `107.9 MB/s` | `100.00%` (residual from creation) | `0` |
| **`moe_3loop_quartz.asi`** (`n=4` consecutive tokens, 3 loops/tok) | `LARGER_THAN_RAM` (`--ram-budget-mb 24`, `8.2 MiB` pinned) | `29` pinned / `19` cold (`o_direct=1`) | **`100.00%`** (`8.2 MiB` pinned hot `blk.0` loop experts reused across all `3 x 4 = 12` loop passes with zero SSD re-reads) | `84.20 MiB` / `271.2 MB/s` | **`0.00%`** | **`0`** |
| **Real `Qwen3.8-27B`** (`n=4` tokens, `2048 MiB` budget) | `LARGER_THAN_RAM` (`22.0 MiB` pinned small tensors + `large_slots[4]`) | `449` pinned / `402` cold (`o_direct=1`) | **`52.97%`** (`449/851` tensors pinned in `Quartz Runner` + `16 x 2 MiB` ring hits across consecutive tokens) | `50,611.02 MiB` / `377.4 MB/s` | `0.00%` (Arm 3B / Task 2) | **`0`** |

---

## Key Engineering Fixes Validated in `layer23_vm_planner/` (Zero Production Edits)
1. **`asi_planner.c` Compact Metadata Loader:** Fixed `open_cartridge_metadata_only()` so non-weight sections (`ASIG0002`, `ASISV01`, `TOKENIZER`) appended after `ASI_SEC_WEIGHTS` in `14.86 GiB` cartridges pack into a `~8 MiB` heap buffer instead of attempting a `15.95 GiB` `malloc()`.
2. **`asi_planner.c` `large_slots[4]` Staging:** Replaced the single `large_buf` with `4` pin-tracked `large_slots` so `MATVEC_FUSED` nodes with multiple `> 2 MiB` matrices (e.g., `ffn_gate` + `ffn_up` = `45.16 MiB` each, `attn_qkv` + `attn_gate`) never overwrite each other.
3. **`asi_graph_vm.c` Asymmetric DeltaNet GQA (`n_v_heads=48, n_qk_heads=16`):** Updated `vm_exec_deltanet` / `vm_deltanet_worker` to support `qkv_dim = 10240` (`Q:2048, K:2048, V:6144`) and `n_v_heads = 48` (`v_dim = 128`, matching `ssm_norm.weight`), enabling coherent 27B reasoning.
4. **`asi_planner.c` & `asi_v27_vm_cli.c` `--mmap-stream` + `DIEBING` Instrumentation:** Added apples-to-apples `mmap + MADV_WILLNEED/DONTNEED` baseline mode and isolated `Die-Bing` shared-SSD pass timing (`s/pass` and `branch-tok/s`).
