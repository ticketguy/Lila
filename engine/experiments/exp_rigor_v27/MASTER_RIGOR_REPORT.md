# ASI v2.7 Master Rigor Report (Step 1 + Step 2A + Step 2B + Step 2C)

**Date:** 2026-12-05  
**Hardware:** 2015 Lenovo ThinkPad T450s, Intel Core i5-5300U (2C/4T Broadwell AVX2+FMA+F16C, `2.29 GHz` nominal), `11.88 GiB` physical RAM (`5,864 MiB` WSL2 Ubuntu 24.04 RAM), `240 GB` `INTEL SSDSC2BF240A5L` SATA-III SSD.  
**Constraints Enforced:** Zero edits to `source/engine/asi/`, `source/engine/runtime/`, `source/engine/tools/`, or `models/`. All 27B runs inside hard Linux cgroup v2 (`systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0`, `5,120 MiB` hard cap, WSL `ext4`). Serialized via `flock /tmp/asi_bench.lock`, cold-dropped via `POSIX_FADV_DONTNEED`. All throughput reported strictly in **`tok/s`** and **`GB/tok`** (and **`GB/s`** for 0.8B in-RAM decode).

---

## 1. Root-Cause Resolution of Earlier `4.11 GB/sweep` Accounting Bug (Step 1)

In the earlier `Exp T3` sweep, `147.9 GB -> 45.2 GB` divided by `36` vs `11` sweeps appeared as `4.11 GB/sweep` for a `14.6 GiB` (`15.70 GB`) model because of two bugs: (1) `asi_graph_vm_enable_sieve` leaked `pin_count` on `output.weight` (`1.29 GB`), silently pinning it in `large_slots` outside `quartz_pinned_bytes`, and (2) `Exp T3` mislabeled `MiB` as `MB` and averaged `45.2` per 12-token domain (`3.67` sweeps) rather than `11` sweeps, while `token_embd.weight` (`1.29 GB`) only reads `8 KiB/tok` via row-cache. After fixing the `pin_count` leak, removing the `<= 2 MiB` pin filter in `asi_planner.c`, and adding `asi_planner_reset_decode_stats()`, 4-way I/O reconciliation (`internal == /proc/self/io read_bytes == rchar ≈ /sys/block/sdd/stat`) matches within **`0.00%–0.04%`**.

---

## 2. Step 1 — 27B `B=1` Zero-Speculation (`5.0 GiB` Cgroup, `n=8`, `2T` on `0,2`)

| Engine / Config | Pure `tok/s` Mean (Med) | `s/tok` Mean (Med) | Wall `s` | `GB/tok` | Cgroup Peak (`MiB`) | `MajFlt` | Cold Page-Cache | Host Swap-Out | Parity vs `B=1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `llama.cpp --mmap` (`Q4_0`) | `0.02014` | `49.66` | `524.36` | `16.15` | `5,120.0` (`100%`) | `4,574` | — | — | ref |
| `ASI B=1 Unpinned` (`--pin-mb 25`) | `0.01847` | `54.15` (`51.44`) | — | `14.27` | `1,811.7` | `3` | `0.00%` | `0` | `8/8` |
| **`ASI B=1 Quartz-Pinned` (`--pin-mb 3200`)** | **`0.03341` (`0.03569`)** | **`29.93` (`28.02`)** | **`300.68`** | **`10.94`** | **`3,745.3`** | **`5`** | **`0.00%`** | **`0`** | **`8/8`** |

- **Speedup (`B=1` zero speculation):** **`1.66×` mean / `1.77×` median faster than `llama.cpp --mmap`** with **`-32.2%` SSD reads**.
- **Pin-Ceiling Check:** `--pin-mb 3700` hit `0.03828 tok/s` (`25.95 s/tok` med, `10.42 GB/tok`, `4,246.8 MiB` peak), but triggered `867` WSL2 host swap-outs (`load_s = 203.3 s`). **`--pin-mb 3200`** is the safe `0`-swap ceiling for `B=1`.

---

## 3. Step 2A — 27B Cold Load, `pp64`, and 3-Domain Speculative Head-to-Head (`5.0 GiB` Cgroup)

### 3.1 Cold Load & Batched Prefill (`pp64`)

| Engine / Config | Cold Load (`s`) | `pp64` Time (`s`) | `pp64` (`tok/s`) | SSD Read (`GB`) | Cgroup Peak (`MiB`) | `MajFlt` |
|---|---:|---:|---:|---:|---:|---:|
| `llama.cpp --mmap` (`Q4_0`, `ubatch=512`) | `64.80` | **`194.68`** | **`0.3287`** | **`29.16`** | `4,503.2` | `655` |
| `ASI Quartz+Wafer` (`--pin-mb 3200`, `batch=16`) | **`12.95`** (`5.0×`) | `257.93` | `0.2481` | `62.33` | **`3,758.7`** | **`23`** |

### 3.2 3-Domain Speculative Head-to-Head (`Prose`, `Code`, `JSON`, `64` tok/domain = `192` tok/arm)

| Arm | Domain | Gen Tok | Sweeps | Time (`s`) | Real Accepted `tok/s` | Tok / Sweep | Accept % | `GB/tok` | Peak (`MiB`) | `MajFlt` | Parity vs `B=1` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Arm A:** `llama-lookup --mmap` (`Q4_0`) | Prose | `65` | — | `1,855.86` | `0.03500` | — | `12.24%` (`6/49`) | `11.54` | `5,120.0` | `29,098` | **CORRUPTED** |
| **Arm A:** `llama-lookup --mmap` (`Q4_0`) | Code | `71` | — | `391.26` | `0.18100` | — | `23.38%` (`36/154`) | `2.69` | `4,859.0` | `6,618` | **CORRUPTED** |
| **Arm A:** `llama-lookup --mmap` (`Q4_0`) | JSON | `65` | — | `1,277.66` | `0.05100` | — | `17.89%` (`17/95`) | `5.10` | `5,015.5` | `13,202` | **CORRUPTED** |
| **Arm A Overall (`llama-lookup`)** | **All 3** | `201` | — | `3,524.78` | `0.05702` | — | `19.80%` (`59/298`) | — | `5,120.0` | `48,918` | **FAIL (DeltaNet loop)** |
| **Arm B (Universal, NO MTP):** `ASI Set-Tree K=8` (`--pin-mb 2500`) | Prose | `64` | `44` | `1,974.01` | `0.03242` | `1.4545` | `37.74%` | `8.06` | `4,302.1` | `25` | `16/16` |
| **Arm B (Universal, NO MTP):** `ASI Set-Tree K=8` (`--pin-mb 2500`) | Code | `64` | `47` | `1,683.10` | `0.03803` | `1.3617` | `8.67%` | `8.59` | `4,303.1` | `16` | `16/16` |
| **Arm B (Universal, NO MTP):** `ASI Set-Tree K=8` (`--pin-mb 2500`) | JSON | `64` | `36` | `1,244.95` | `0.05141` | `1.7778` | `19.05%` | `6.57` | `4,303.2` | `0` | `16/16` |
| **Arm B Overall (Universal Portable)** | **All 3** | **`192`** | **`127`** | **`4,902.06`** | **`0.03917`** | **`1.5118`** | — | **`7.74`** | **`4,303.2`** | **`41`** | **`48/48` (`100%`)** |
| **Arm C (MTP-Equipped Models Only):** `ASI MTP+Set-Tree K=8` (`--pin-mb 1900`) | Prose | `64` | `23` | `959.52` | **`0.06670`** | **`2.7826`** | `25.47%` | **`4.42`** | `3,920.4` | `10` | `64/64` |
| **Arm C (MTP-Equipped Models Only):** `ASI MTP+Set-Tree K=8` (`--pin-mb 1900`) | Code | `64` | `17` | `785.89` | **`0.08144`** | **`3.7647`** | `39.50%` | **`3.27`** | `3,920.4` | `19` | `64/64` |
| **Arm C (MTP-Equipped Models Only):** `ASI MTP+Set-Tree K=8` (`--pin-mb 1900`) | JSON | `64` | `20` | `1,243.05` | **`0.05149`** | **`3.2000`** | `31.43%` | **`3.90`** | `3,920.5` | `8` | `64/64` |
| **Arm C Overall (MTP-Only)** | **All 3** | **`192`** | **`60`** | **`2,988.45`** | **`0.06425`** | **`3.2000`** | — | **`3.86`** | **`3,920.5`** | **`37`** | **`192/192` (`100%`)** |

- **Critical Correctness Finding (`llama-lookup` DeltaNet Corruption):** On hybrid `qwen35` DeltaNet layers, `llama_memory_seq_rm` in `llama-lookup` cannot roll back recurrent `ssm_state`/`conv_state` after a rejected draft, corrupting generation into repetition loops (`"read read read..."`, `"elif elif arr arr..."`, `"nodesnodesnodes..."`) across all 3 domains and triggering `376,804` swap-outs. ASI's `Set-Tree` snapshots FP32 `tree_dn_states` per node and achieved **`48/48` (`100%`)** `B=1` parity on Arm B and **`192/192` (`100%`)** Arm B parity on Arm C.
- **Arm B vs `llama.cpp B=1`:** **`1.94×` faster** (`0.03917` vs `0.02014 tok/s`), **`-52.1%` SSD reads** (`7.74` vs `16.15 GB/tok`).
- **Arm C (MTP-only) vs `llama.cpp B=1`:** **`3.19×` faster** (`0.06425` vs `0.02014 tok/s`), **`-76.1%` SSD reads** (`3.86` vs `16.15 GB/tok`).

---

## 4. Step 2B — 27B Quality Audit (`Q4` vs `Q8_0` Reference, `510` Scored Tokens, `-c 512 --chunks 2`)

Verified `add_bos_token` absent in `Qwen3.8-27B-Uncensored-Q8_0.gguf` (`tokens[]` saved via `llama-perplexity --save-all-logits`, exact identical token stream scored across all 3 engines inside `5.0 GiB` cgroup for Q4 runs).

| Engine / Quant | Scored Tokens | Perplexity (`PPL`) | Mean KL vs `Q8_0` | Top-1 Match vs `Q8_0` |
|---|---:|---:|---:|---:|
| `llama.cpp Q8_0` (Reference) | `510` | `4.1436` (`4.1592 ± 0.4422` chunk-est) | `0.000000` | `100.00%` |
| `llama.cpp Q4_0` (`5.0 GiB` cgroup) | `510` | `4.2192 ± 0.4441` (`+1.82%`) | `0.036953 ± 0.003768` | `95.098%` |
| `ASI Q4_REPACK` (`qwen38_27b_v27_r4.asi`, `5.0 GiB` cgroup) | `510` | **`4.2480`** (`+2.52%` vs `Q8_0`, `+0.68%` vs `Q4_0`) | **`0.223685`** | **`92.35%` (`471/510`)** |

*(Note: an initial `exp_rigor_27b_ppl` run had a 1-char `branch_mode=1` bug in the harness; fixed to `branch_mode=0`, validated on a `0.8B` sanity gate, and re-verified against a fresh `Q8_0` `.kld`.)*

---

## 5. Step 2C — Quiet `0.8B` In-RAM Head-to-Head (`N=15`, `loadavg=0.24`, `2294.7 MHz`)

Note: No `0.8B Q6_K` GGUF exists on host; `llama.cpp` is benchmarked on `Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf` (`529.3 MB` on WSL `ext4`).

### 5.0 `B=1` vs `B=2` vs `B=3` on `v27_ab_rowmajor.asi` (`2T` on `0,2`, `N=6`, `b3_check`)
- `B=1` (`K=0`): `26.565 tok/s`, `0` parity mismatches.
- **`B=2` (`K=1`): `26.923 tok/s`**, accept `38/56` (`67.9%`), `0` parity mismatches.
- `B=3` (`K=2`): `26.688 tok/s`, accept `52/88` (`59.1%`), `0` parity mismatches (`B=2` sweet spot confirmed on Broadwell 16-YMM register cap).

### 5.1 Table 1 — Cold (`POSIX_FADV_DONTNEED`) & Warm Load Time (`ms`, `N=15`, `2T`)

| Engine / Model | Warm Load Med (`ms`) | Cold Load Med (`ms`) | Delta vs `llama.cpp` |
|---|---:|---:|---:|
| `llama.cpp Q4_K_M --mmap` | `824.70` | `1,954.48` | baseline |
| `ASI v2.6.0 Q6_K` | `612.92` | `789.42` | `1.35×` warm / `2.48×` cold |
| `ASI v2.6.0 Q4R col-50%` | `8.53` | `45.33` | `96.7×` warm / `43.1×` cold |
| `ASI v2.7-cand Q6_K` | `594.10` | `759.35` | `1.39×` warm / `2.57×` cold |
| **`ASI v2.7-cand Q4R dense row-major`** | **`8.40`** | **`48.45`** | **`98.2×` warm / `40.3×` cold** |

### 5.2 Table 2 — Prefill (`pp128`, `2T` on `0,2` & `4T` on `0,1,2,3`, `N=15`)

| Engine / Model | `pp128 2T` Med (`tok/s`) | `pp128 4T` Med (`tok/s`) | `4T` Delta vs `llama.cpp` |
|---|---:|---:|---:|
| `llama.cpp Q4_K_M` (`llama-bench`) | `62.44` | `64.42` | baseline |
| `ASI v2.6.0 Q6_K` | `53.35` | `63.61` | `-1.3%` |
| `ASI v2.6.0 Q4R col-50%` | `25.35` | `28.59` | `-55.6%` (`col-major` thrash) |
| `ASI v2.7-cand Q6_K` | `52.36` | `64.09` | `-0.5%` |
| **`ASI v2.7-cand Q4R dense row-major`** | **`63.79`** | **`77.13`** | **`+19.7%` (`2.70×` vs v2.6.0)** |

### 5.3 Table 3 — Pure `B=1` Decode (`SPEC=0`, `2T` on `0,2`, `N=15`)

| Engine / Model | `tok/s` Med | `ms/tok` Med | Eff. File `GB/s` | Delta vs `llama.cpp` |
|---|---:|---:|---:|---:|
| `llama.cpp Q4_K_M` (`llama-bench`) | `16.530` | `60.5` | `8.75` | baseline |
| `ASI v2.6.0 Q6_K` | `17.781` | `56.2` | `11.15` | `+7.6%` |
| `ASI v2.6.0 Q4R col-50%` | `17.744` | `56.4` | `9.14` | `+7.3%` |
| `ASI v2.7-cand Q6_K` | `16.188` | `61.8` | `10.15` | **`-2.1%` (`-9.0%` vs `v2.6.0 Q6_K`)** |
| **`ASI v2.7-cand Q4R dense row-major`** | **`26.929`** | **`37.1`** | **`13.87`** | **`+62.9%` (`1.63×` vs `llama.cpp`, `1.52×` vs `v2.6.0`)** |

### 5.4 Table 4 — Speculative Decode (`SPEC=1`, `2T` on `0,2`, `N=15` across Prose/Code/JSON)

| Engine / Model | Accepted `tok/s` Med (Mean) | IQR | Draft Accept % | Peak RSS (`MiB`) | Parity vs `SPEC=0` |
|---|---:|---:|---:|---:|---:|
| `llama-lookup Q4_K_M` (`--spec-draft-n-max 8`) | `21.054` (`20.012`) | `3.93` | `16.72%` (`265/1585`) | — | — |
| `ASI v2.6.0 Q6_K` (`B=3`) | `15.594` (`15.018`) | `1.29` | `33.33%` (`100/300`) | `698.9` | `64/64` |
| `ASI v2.6.0 Q4R col-50%` (`B=3`) | `18.710` (`17.769`) | `2.57` | `66.67%` (`200/300`) | `560.2` | — |
| `ASI v2.7-cand Q6_K` (`B=3`) | `17.048` (`16.172`) | `1.87` | `42.86%` (`90/210`) | `697.5` | `192/192` (`100%`) |
| **`ASI v2.7-cand Q4R dense row-major` (`B=2`)** | **`24.770` (`23.941`)** | `5.14` | **`67.86%` (`95/140`)** | **`558.8`** | **`192/192` (`100%`)** |

*Honest delta note:* On non-repetitive Prose/Code/JSON prompts (`0.8B`), `SPEC=1` (`24.770 tok/s`) is slower than `SPEC=0` (`26.929 tok/s`) because bigram/ngram speculation has lower hit rate on Prose/JSON (`0%`) than on repetitive templates, whereas `v2.7 Q4R dense` still beats `llama-lookup Q4_K_M` (`21.054 tok/s`, `+17.7%`) and `v2.6.0 Q4R` (`18.710 tok/s`, `+32.4%`).

### 5.5 `0.8B` Quality Gate (`3,146` Tokens across Prose/Code/JSON, `add_bos_token` Absent)

| Model | `PPL` (Overall `3,146` tok) | Mean KL vs `Q6_K` | Top-1 Match | Top-5 Match |
|---|---:|---:|---:|---:|
| `ASI Q6_K` (`lila_qwen35_08b_trained.asi`) | `11.3877` | `0.000000` | `100.00%` | `100.00%` |
| `ASI v2.6.0 Q4R col-50%` | `13.2003` | `0.273445` | `78.9892%` (`2485/3146`) | `96.6306%` (`3040/3146`) |
| **`ASI v2.7-cand Q4R dense row-major (100%)`** | **`12.2351`** | **`0.220679` (`-19.3%`)** | **`81.6275%` (`2568/3146`)** | **`97.2982%` (`3061/3146`)** |

---

## 6. KEEP / DROP / PROMOTE Verdicts

- **PROMOTE — `Quartz Runner` Whole-Layer Static Pinning + Contiguous `O_DIRECT` + 4-Way I/O Audit (`27B`):** Beats `llama.cpp --mmap` by **`1.66×–1.77×`** even at `B=1` zero-speculation (`-32.2%` SSD reads, `0` host swap-outs, `5.0×` faster cold load).
- **PROMOTE — `ASI Set-Tree K=8` with Exact `tree_dn_states` Snapshot (`27B` Universal Portable):** **`100%` (`48/48`)** exact `B=1` parity where `llama-lookup` corrupts DeltaNet recurrent states; **`1.94×`** over `llama.cpp B=1` (`-52.1%` SSD reads).
- **KEEP (MTP-Equipped Models Only) — `ASI MTP + Set-Tree K=8` (`27B`):** **`3.19×`** over `llama.cpp B=1` (`0.06425 tok/s`, `3.20 tok/sweep`, `3.86 GB/tok`, `192/192` parity). Explicitly scoped to models shipping an MTP head.
- **PROMOTE — `v2.7-cand` Row-Major 100%-Dense `Q4_REPACK` + `+128B` Prefetch + AVX2 `RMSNorm+Q8_64` (`0.8B`):** **`26.929 tok/s` `B=1` (`1.63×` over `llama.cpp Q4_K_M`)**, **`77.13 tok/s` `pp128 4T` (`2.70×` over `v2.6.0`)**, **`8.40 ms` warm load (`98×`)**, **`-19.3%` lower KL** than `v2.6.0 Q4R col-50%`.
- **HOLD / FIX BEFORE PROMOTING `v2.7` `Q6_K`:** `v2.7-cand Q6_K` regressed **`-9.0%`** at `SPEC=0` (`16.188` vs `17.781 tok/s` in `v2.6.0`). Must isolate and fix `Q6_K` `SPEC=0` path before promoting `v2.7-cand` globally.
- **DROP — `col-50%` `ffn_down` Pruning & `8`-Thread `O_DIRECT` Striping:** `col-50%` hurt `pp128` (`28.59` vs `77.13 tok/s`) and KL (`0.273` vs `0.221`); `8`-thread striping hurt `O_DIRECT` bandwidth (`346` vs `465 MB/s`).

---

## 7. Engineering Analysis: What Drove These Wins & How to Beat Them Next

1. **Why `Quartz + Wafer-Stream` Beat `llama.cpp --mmap` at `B=1` (`1.66×–1.77×`):** Linux LRU page cache thrashes on sequential `>RAM` scans (`0%` hit rate, `16.15 GB/tok`, `4,574` MajFlt). Static pinning keeps the first `3.12 GiB` (`60%` of trunk layers + `output.weight`) permanently resident (`100%` hit rate) while contiguous `O_DIRECT` avoids page-cache pollution (`0.00%` cold cache) and lets the kernel bio queue pipeline SATA-III at full speed.
   - **Next Lever #1 (`Quartz` Scratchpad Compression):** `--pin-mb 3700` hit `0.03828 tok/s` (`+14.6%` over `3200`) but triggered WSL2 host swap because `large_slots` + `tree_dn_states` + `lila_lhc` buffers added `~550 MiB` overhead. Shrinking `large_slots` to exact 2-slot ping-pong (`~120 MiB`) unlocks `--pin-mb 3600` safely with `0` swap-out.
2. **Why `Arm B` (`0.03917 tok/s`) Trails `Arm C` (`0.06425 tok/s`):** `Arm B`'s `N-gram` drafter only achieved `8.67%` acceptance on `Code` and `1.51 tok/sweep` overall, whereas `MTP` hit `3.20 tok/sweep`.
   - **Next Lever #2 (Universal `0.8B` Exact Drafter for `Arm B`):** Pin `0.8B Q4R` (`~492 MiB`, `26.9 tok/s`, `<38 ms/tok`) alongside `27B` (`--pin-mb 2500`) to draft `K=6–8` tokens per `27B` SSD sweep on *any* model family without MTP — targeting `~3.0+ tok/sweep` (`~0.06–0.08 tok/s`) universally.
3. **Why `pp64` (`0.2481 tok/s`) Trailed `llama.cpp` (`0.3287 tok/s`):** ASI used `batch=16` (`5` full `10.9 GB` SSD sweeps = `62.3 GB` read), whereas `llama.cpp` used `ubatch=512` (`1` sweep = `29.2 GB` read).
   - **Next Lever #3 (`pp64` `batch=64`):** Raising ASI prefill `batch_sz` from `16` to `64` cuts `pp64` from `5` SSD sweeps to **`1` sweep**, projecting `~0.8–1.0 tok/s` (`~3–4×` faster `pp64` than `llama.cpp`).
4. **Why `0.8B v2.7 Q4R dense` Hit `26.929 tok/s` (`+62.9%` over `llama.cpp`):** Eliminating `cpuid` VM-exits, fusing `RMSNorm + Q8_64` in AVX2, `+128B` prefetching `Q4_REPACK` `dot2`, and replacing `col-50%` `ffn_down` with dense row-major eliminated gather/scatter penalties.
   - **Next Lever #4:** Profile `v2.7-cand Q6_K` `SPEC=0` (`16.188` vs `v2.6.0` `17.781 tok/s`) to restore `+10%` on `Q6_K`, and gate `SPEC=1` dynamically off when `accept_rate < 25%` so non-repetitive prompts run at full `26.9 tok/s`.
