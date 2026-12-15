# Exp P3: Zero-Extra-Model Pure-Math Jacobi / Lookahead + Set-Deduplicated Permutation Tree

**Date:** 2026-12-03  
**Harness:** `/home/ticket/workspaces/lila/source/engine/experiments/exp_layer_math_pred/exp_p3_jacobi_tree/exp_p3_jacobi_tree.c` (with local `asi_graph_vm.c` / `asi_graph_vm.h` / `asi_planner.c` / `asi_planner.h` supporting tree-structured causal KV attention & DeltaNet recurrent/conv state rollback/commit in ONE weight sweep).  
**Environment & Discipline:**
- Host: Intel Core i5-5300U @ 2.30 GHz (2 physical cores / 4 threads, AVX2 + FMA + F16C), WSL2 Ubuntu 24.04.
- Every timed run acquired `flock /tmp/asi_bench.lock`, pinned to physical cores `0,2` (`taskset -c 0,2`, `threads=2`), and dropped OS page cache via `posix_fadvise(POSIX_FADV_DONTNEED)` before each run (`mincore()` cold page-cache = `0.00%` across all runs).
- Zero production edits (`source/engine/asi/`, `source/engine/runtime/`, `source/engine/tools/`, and `source/engine/experiments/exp_v27_stack/` untouched).
- Zero extra model in RAM: pure math + target model's own Jacobi trajectory & context n-gram pool.

---

## 1. Architecture: Exact Tree-Structured Hybrid DeltaNet + GQA Execution

To guarantee **100% bit-for-bit greedy token parity** with `B=1` on hybrid DeltaNet + Full-Attention models (`Qwen3.5-0.8B` and `Qwen3.8-27B`) in a single weight sweep of `B <= K_sweet` tree nodes:

1. **Topological Tree Representation:** Nodes `0 .. B-1` are ordered with `parent_ids[t] < t` (`-1` for root `cur_tok` at `pos_start`).
2. **Full-Attention (`KV_GQA_ATTN` + `ROPE_1D`):**
   - Each node `t` receives `pos = pos_start + depth[t]`.
   - Each node's `K, V` projections are quantized to FP16 (`tree_kv_states[t]`) matching `kv_cache` precision, and each node attends strictly to committed `kv_cache[0 .. pos_start - 1]` plus its own ancestor chain `anc[0 .. depth[t]]`.
3. **DeltaNet (`CONV1D_STATE` + `DELTANET_STEP`):**
   - Each node `t` copies its parent's recurrent `conv_state` and `ssm_state` (`dn_states` if `parent == -1`, else `tree_dn_states[parent]`) and executes the exact `B=1` in-place update into `tree_dn_states[t]` — never mutating committed states or leaking across sibling branches.
4. **Exact Commit:** After evaluating all `B` nodes in ONE weight sweep, the longest greedy match `0 -> ... -> win_node` is found (`>= 1` token guaranteed since `node[0] == cur_tok`), and `asi_graph_vm_commit_tree_path` commits `tree_dn_states[win_node]` and the winning path's `tree_kv_states` into `kv_cache[pos_start .. pos_start + win_len - 1]`.

---

## 2. Part A — `0.8B` 3-Domain Evaluation (`n = 64` per domain = `192` tokens)

**Model:** `qwen35_08b_v27_vm.asi` (`--ram-budget-mb 192`, `K_sweet = 16`, `threads = 2`, cold start).  
**Exact Greedy Parity:** **`192 / 192` (`100.00%`)** across all 3 domains and all 3 methods (`parity_mismatch = 0` on every run).  
**Telemetry:** `quartz_hit = 10.6877%` (byte-weighted), `ring_hit = 47.39%–48.04%`, `cold_pagecache = 0.00%`, `MajFlt = 0`.

### Per-Domain Results (`n = 64` generated tokens each)

| Domain | Method | `K` | Sweeps | `gen_s` | Accepted `tok/s` | `eff_tok/sweep` | `dedup_ratio` (`raw/uniq`) | Net Speedup vs `B=1` | Parity |
|---|---|---|---|---|---|---|---|---|---|
| **Prose** (`34` prompt tok) | 1: `B=1` Baseline | `1` | `64` | `87.35` | `0.7327` | `1.0000` | `1.0000` | `1.000x` | `64/64` |
| **Prose** | 2: Pure Jacobi (`W=8`) | `8` | `60` | `100.16` | `0.6390` | `1.0667` | `1.0000` | `0.872x` | `64/64` |
| **Prose** | **3: Set-Tree (`K=16`)** | **`16`** | **`31`** | **`59.19`** | **`1.0812`** | **`2.0645`** | **`2.2848`** (`1019/446`) | **`1.476x`** | **`64/64`** |
| **Code** (`62` prompt tok) | 1: `B=1` Baseline | `1` | `64` | `99.95` | `0.6403` | `1.0000` | `1.0000` | `1.000x` | `64/64` |
| **Code** | 2: Pure Jacobi (`W=8`) | `8` | `62` | `92.38` | `0.6928` | `1.0323` | `1.0000` | `1.082x` | `64/64` |
| **Code** | **3: Set-Tree (`K=16`)** | **`16`** | **`32`** | **`71.30`** | **`0.8976`** | **`2.0000`** | **`2.2671`** (`1095/483`) | **`1.402x`** | **`64/64`** |
| **JSON** (`123` prompt tok) | 1: `B=1` Baseline | `1` | `64` | `77.84` | `0.8222` | `1.0000` | `1.0000` | `1.000x` | `64/64` |
| **JSON** | 2: Pure Jacobi (`W=8`) | `8` | `57` | `77.60` | `0.8247` | `1.1228` | `1.0000` | `1.003x` | `64/64` |
| **JSON** | **3: Set-Tree (`K=16`)** | **`16`** | **`12`** | **`19.25`** | **`3.3248`** | **`5.3333`** | **`2.5291`** (`435/172`) | **`4.044x`** | **`64/64`** |

### Overall `0.8B` Summary (`192` Tokens Total)

| Method | Total Sweeps | Total `gen_s` | Overall Accepted `tok/s` | Overall `eff_tok/sweep` | Overall `dedup_ratio` | Overall Net Speedup | Parity |
|---|---|---|---|---|---|---|---|
| **1: `B=1` Baseline** | `192` | `265.14` | `0.7241` | `1.0000` | `1.0000` | `1.000x` | `192/192` |
| **2: Pure Jacobi (`W=8`)** | `179` | `270.14` | `0.7107` | `1.0726` | `1.0000` | `0.982x` | `192/192` |
| **3: Set-Tree (`K=16`)** | **`75`** | **`149.74`** | **`1.2822`** | **`2.5600`** | **`2.3152`** (`2549/1101`) | **`1.771x`** | **`192/192`** |

---

## 3. Part B — Real `Qwen3.8-27B` Cold-Cache End-to-End Proof (`14.86 GiB`)

**Model:** `qwen38_27b_v27_r4.asi` (`--ram-budget-mb 1024`, `O_DIRECT`, `taskset -c 0,2`, `flock /tmp/asi_bench.lock`, cold start).  
**Prompt (`38` tokens):** `{"status": "ok", "endpoints": [{"path": "/v1/health", "method": "GET"}, {"path": "/v1/status", "method": "`  
**Generated Tokens (`n = 12`):**

- **Method 1 (`B=1`) Verbatim Output:** `GET"}, {"path": "/v1/queue", "`
- **Method 3 (`Set-Tree K=8`) Verbatim Output:** `GET"}, {"path": "/v1/queue", "`
- **Exact Greedy Parity:** **`12 / 12` (`100.00%`, `parity_mismatch = 0`)**.

| Metric | Method 1 (`B=1` Baseline) | Method 3 (`Set-Tree K_sweet=8`) | Delta / Ratio |
|---|---|---|---|
| **Sweeps (`12` tokens)** | `12` | **`5`** | **`-58.3%` sweeps** |
| **Generation Wall Time (`gen_s`)** | `359.8112 s` | **`219.7890 s`** | **`-140.02 s` (`-38.9%`)** |
| **Real Accepted `tok/s`** | `0.0334 tok/s` | **`0.0546 tok/s`** | **`1.637x` net speedup** |
| **Accepted `tok/sweep`** | `1.0000` | **`2.4000`** | **`2.40x`** |
| **Tree `dedup_ratio` (`raw/uniq`)** | `1.0000` (`12/12`) | **`1.5667`** (`47/30`) | `+56.7%` path packing |
| **Byte-Weighted `Quartz` Hit %** | `0.1477%` | `0.1477%` | Identical |
| **Byte-Weighted Ring Hit %** | `17.2650%` | `17.2650%` | Identical |
| **`O_DIRECT` SSD Read (`MiB`)** | `147,900.01` | **`61,625.00`** | **`-86,275 MiB` (`-58.3%`)** |
| **Sustained SSD `MB/s`** | `443.3 MB/s` | `424.4 MB/s` | Cold `O_DIRECT` |
| **`VmHWM` (`MiB`)** | `1,859.2` | `3,061.9` | `+1,202.7 MiB` (8x DeltaNet tree states) |
| **`MajFlt`** | `0` | `2` | Near-zero |
| **`mincore()` Cold %** | `0.00%` | `0.00%` | True cold SSD |

---

## 4. Verdict: **KEEP**

1. **Zero-Extra-Model Net Win Proven End-to-End:** Set-Deduplicated Permutation Tree (`Method 3`) delivers **`1.771x`** overall speedup on `0.8B` (`4.044x` on JSON, `1.476x` on Prose, `1.402x` on Code) and **`1.637x`** real cold-SSD speedup on **`27B`** (`2.4000` accepted tok/sweep, `-58.3%` SSD read volume) with **`100%` (`192/192` + `12/12`) exact greedy token parity** and **zero extra model in RAM**.
2. **Why Pure Jacobi (`W=8`) Fails Alone:** Without n-gram pool + tree deduplication, Pure Jacobi (`Method 2`) achieves only `1.0726` tok/sweep (`0.982x` net speedup on `0.8B`), because a single linear trajectory cannot cover branching continuations. Set Union deduplication compresses `2.32x` (`0.8B`) / `1.57x` (`27B`) more candidate path tokens into the `K_sweet` budget.
3. **Engineering Note for Production Promotion:** On `27B`, storing `K=8` full FP32 DeltaNet `ssm_state` snapshots adds `+1.20 GiB` `VmHWM` (`3,061.9 MiB` vs `1,859.2 MiB`). For tighter RAM hosts, `tree_dn_states` can be allocated only for non-leaf nodes or stored in BF16/FP16 between sweeps.
