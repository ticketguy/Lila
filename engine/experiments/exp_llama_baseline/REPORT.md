# Exp L1: `llama.cpp --mmap` Real `Qwen3.8-27B` Baseline vs. ASI v2.7

**Date:** 2026-12-04  
**Host Environment:** Lenovo ThinkPad T450s, Intel Core i5-5300U @ 2.30 GHz (2 physical cores / 4 threads, AVX2 + FMA + F16C), 11.88 GiB physical RAM (`5,864 MiB` WSL2 Ubuntu 24.04 RAM).  
**Run Discipline:** Serialized via `flock /tmp/asi_bench.lock`, pinned to physical cores `0,2` (`taskset -c 0,2`, `-t 2`), cold page cache (`POSIX_FADV_DONTNEED`) before Arm B runs. Zero edits to production ASI code (`source/engine/asi/`, `source/engine/runtime/`, `source/engine/tools/`). Original `26.89 GiB` `Q8_0` GGUF remained strictly read-only (`28,887,832,640` B), and temporary `/tmp/qwen38_27b_q4_0.gguf` was deleted immediately after Arm B.

---

## 1. Exact `llama.cpp` Benchmark Commands

- **Binary:** `llama.cpp` commit `59b7165` compiled natively (`-DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release`).
- **Arm A (Original `26.89 GiB` `Q8_0` GGUF over `/mnt/c`):**
  ```bash
  flock /tmp/asi_bench.lock taskset -c 0,2 /usr/bin/time -v timeout 900 \
    llama-bench -m ".../Qwen3.8-27B-Uncensored-Q8_0.gguf" \
    -lm mmap --repack 0 --no-warmup --progress -t 2 -p 0 -n 1 -r 1
  ```
  *(Note: `-n 2` timed out at `900s` with `exit 124`; `-n 1` completed cleanly with `exit 0`.)*
- **Arm B (Apples-to-Apples `14.63 GiB` `Q4_0` GGUF on WSL `ext4`):**
  ```bash
  flock /tmp/asi_bench.lock taskset -c 0,2 /usr/bin/time -v timeout 900 \
    llama-bench -m /tmp/qwen38_27b_q4_0.gguf \
    -lm mmap --repack 0 --no-warmup -o json -t 2 -p 0 -n 4 -r 1
  ```
  *(Note: `--repack 0` and `--no-warmup` were essential so `llama.cpp` ran genuine memory-mapped I/O instead of copying `14.63 GiB` into anonymous RAM and OOM-killing inside `5.86 GiB` WSL2 RAM.)*

---

## 2. Head-to-Head Comparison: `llama.cpp --mmap` vs. ASI v2.7

> **Unit Conversion:** Words/sec and GB/word use the standard English ratio `1 word ≈ 1.333 tokens` (`words/sec = tok/s × 0.75`, `GB/word = GB/tok × 1.333`). Decimal `GB` (`10^9` B) and binary `GiB` (`2^30` B) are both shown where measured.

| System / Mode | Format / Size | Decode `tok/s` | Decode `words/sec` | `s/tok` | SSD Read / tok | SSD Read / word | Peak RSS (`VmHWM`) | `MajFlt` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`llama.cpp --mmap` (Arm A, `/mnt/c`)** | GGUF `Q8_0` (`26.89 GiB`) | `0.00155` | `0.00116` | `644.32 s` *(wall, `tg1`)* | `>= 28.89 GB` *(135.04 GB C: total across `-n 2` timeout + `-n 1`)* | `>= 38.52 GB` | `5,439.0 MiB` (`5.31 GiB`) | `60,609` |
| **`llama.cpp --mmap` (Arm B, WSL `ext4`)** | GGUF `Q4_0` (`14.63 GiB` / `15.70 GB`) | **`0.0302`** *(pure `tg4`)* / `0.0242` *(wall)* | **`0.0227`** *(pure)* / `0.0182` *(wall)* | `33.10 s` *(pure)* / `41.28 s` *(wall)* | **`18.66 GB`** (`17.38 GiB`) | **`24.88 GB`** (`23.17 GiB`) | `5,361.3 MiB` (`5.24 GiB`) | `2,215` |
| **ASI v2.7 `Wafer-Stream B=1`** | `Q4_REPACK` (`14.57 GiB` active / `14.86 GiB` file) | `0.0271` | `0.0203` | `36.89 s` | `~15.64 GB` (`14.57 GiB`) | `~20.85 GB` (`19.43 GiB`) | **`1,831.5 MiB`** (`1.79 GiB`) | **`0`** |
| **ASI v2.7 `Exp P3` Set-Tree (`K=8`, zero extra model)** | `Q4_REPACK` (`14.57 GiB` active) | **`0.0546`** | **`0.0410`** | `18.32 s` | **`5.39 GB`** (`5.02 GiB`) | **`7.18 GB`** (`6.69 GiB`) | `3,061.9 MiB` (`2.99 GiB`) | `2` |
| **ASI v2.7 `Exp T3` MTP + Set-Tree (`K=8`, 3-domain mean)** | `Q4_REPACK` (`+215 MiB` `blk.64`) | **`0.0651`** | **`0.0488`** | `15.36 s` *(effective)* | **`3.77 GB`** (`3.51 GiB`) | **`5.02 GB`** (`4.68 GiB`) | `3,032–3,280 MiB` (`~3.1 GiB`) | **`0`** |
| **ASI v2.7 `Exp T3` MTP + Set-Tree (`K=8`, Code)** | `Q4_REPACK` (`+215 MiB` `blk.64`) | **`0.0856`** | **`0.0642`** | `11.68 s` *(effective)* | **`3.23 GB`** (`3.01 GiB`) | **`4.31 GB`** (`4.01 GiB`) | `3,279.5 MiB` (`3.20 GiB`) | **`0`** |

---

## 3. Key Takeaways

1. **Why `llama.cpp --mmap` Struggles on Larger-than-RAM (`Q4_0`, Arm B):**
   - `llama.cpp` relies on OS demand-paged `mmap` and fills nearly **100% of available WSL2 RAM (`5.24 GiB` Peak RSS)**, triggering **`2,215` major page faults** and OS page-cache thrashing.
   - Because the `14.63 GiB` (`15.70 GB`) model cannot fit in `5.86 GiB`, Linux readahead + page eviction forced `/dev/sdd` to read **`74.66 GB` for 4 tokens (`18.66 GB/tok` = `24.88 GB/word`)** — **18.8% more SSD bytes per token** than the model file size itself!
   - Even with `O_DIRECT` + `0` major page faults, single-token `B=1` streaming (`0.0271 tok/s` ASI vs `0.0302 tok/s` pure / `0.0242 tok/s` wall `llama.cpp`) is fundamentally bounded by reading `~15–18 GB` per token off a `~400–500 MB/s` SATA-III SSD — while ASI uses **`2.93×` less RAM (`1.79 GiB` vs `5.24 GiB`)**.
2. **How ASI Beats the `llama.cpp --mmap` Baseline:**
   - **Zero-extra-model `Exp P3` Set-Tree (`K=8`):** **`0.0546 tok/s` (`0.0410 words/sec`)** — **`1.81×` faster** than `llama.cpp Q4_0` pure decode (`2.25×` faster than `llama.cpp` wall time) while cutting SSD reads to **`7.18 GB/word`** (**`3.46×` less SSD wear/traffic**).
   - **`Exp T3` Native MTP + Set-Tree (`K=8`):** **`0.0651 tok/s` (`0.0488 words/sec`)** mean and **`0.0856 tok/s` (`0.0642 words/sec`)** on Code — **`2.15×`–`2.83×` faster** than `llama.cpp Q4_0` pure decode, cutting SSD reads to **`4.31–5.02 GB/word`** (**`4.96×`–`5.77×` less SSD traffic per word**) with **`0` major page faults**.

---

## 4. Cleanup & Integrity Verification

- `/tmp/qwen38_27b_q4_0.gguf` deleted (`ls: No such file or directory`).
- Original `Qwen3.8-27B-Uncensored-Q8_0.gguf` verified untouched (`28,887,832,640` B).
- `git status --short` verified zero edits to `source/engine/asi/`, `source/engine/runtime/`, `source/engine/tools/`, or `models/` from `Exp L1`.
