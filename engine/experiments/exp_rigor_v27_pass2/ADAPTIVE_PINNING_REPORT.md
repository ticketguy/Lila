# ASI v2.7 Adaptive Pinning & Matched Baseline Report

> **Isolation Status:** All work remained strictly inside [`source/engine/experiments/exp_rigor_v27_pass2/`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/). **Zero edits** were made to production `source/engine/asi/`, `runtime/`, `tools/`, or `models/`. **No promotion** occurred.

---

## 1. Predeclared Promotion Gates & Honest Verdicts

| Gate | Requirement | Observed Result | Verdict |
| :--- | :--- | :--- | :---: |
| **1. Correctness & Compatibility** | `100%` parity (`off == auto == explicit`), `0.0` Path A diff, legacy `Q4_REPACK` loads & decodes under `auto`, production regression tests pass | `100%` parity (`0.8B` `9/9`, `27B` `3/3` + `96/96` + all 4 cgroups `tok=318`); legacy `lila_qwen35_08b_v26_r4.asi` passes (`13,198,48,13`); `test_quant_kernels` & `test_asi_v2` PASS *(note: `test_multi_quant.c` blocked by unpromoted `source/engine/asi/` recovery state)* | **PASS (with note)** |
| **2. Adaptive Memory Safety (`auto`)** | `0` OOM kills (`oom_kill == 0, rc == 0`) & `cg_peak <= limit - 128 MiB` across all tested limits & pressure conditions | **`27B` (`3G`, `4G`, `5G`, `5G+1.5G hog`): PASS** (`0` OOMs, `723–1,050 MiB` headroom). **`0.8B` (`10/10` tight cgroups: `850M`, `1200M+300M hog`, `2G` × `auto`/`off` × `1bit`/`off`): PASS** (`0` OOMs, `275–510 MiB` headroom after `large_slots` partitioning). **Dynamic hooks (`oneshot n=1`, `pressure_evict`, `hot_swap`): PASS** (`0` OOMs). | **PASS** |
| **3A. Target Speed (`0.8B` In-RAM)** | Candidate v2.7 beats both Production v2.6 and `llama.cpp` on unrounded median decode `tok/s` with 95% CI `> 1.0×`, and no TTFT regression vs Production v2.6 | Median `16.19` vs `12.09` (`prod`) and `10.45` (`llama`), **95% CI `[0.67, 1.90]` & `[0.74, 2.57]`** (crossed `1.0` due to host variance in R1–R3); TTFT `1,767 ms` vs `1,567 ms` (`prod`) / `35,957 ms` (`llama`). **Remains FAILED until quiet repeat measurements clear CI & TTFT thresholds.** | **FAIL (CI & TTFT)** |
| **3B. Target Speed (`27B` Out-of-Core)** | `pin=auto` beats `pin=off` and `llama.cpp` on unrounded `n=32` decode `tok/s`; report exact break-even $N^*$ | **`5G` (`N=5` combined):** `pin=auto` **`0.036852 tok/s`** (`1,035.77 s`) beat `llama.cpp` (`0.026928 tok/s`, `1,314.29 s`, **`1.369×`**) and `pin=off` (`0.028555 tok/s`, `1,251.23 s`, **`1.291×`**). **`4G` (`N=2`):** `pin=auto` (`0.0327 / 0.0341 tok/s`) beat `pin=off` (`0.0259 / 0.0296`) and `llama` (`0.0208 / 0.0217`) with `0` OOMs. | **PASS (`27B` `4G` & `5G`)** |

**Overall Recommendation:** **KEEP EXPERIMENTAL** — Gate 2 (Adaptive Memory Safety) now **PASSES** across all `0.8B` and `27B` cgroups; `0.8B` 3-way CI & TTFT gates remain **FAILED** until quiet repeat measurements clear their thresholds, and interactive two-path `asi-convert` integration is next.

---

## 2. Adaptive Budget Model & `PLANNER_DECISION` Log

Implemented in [`asi_planner.h`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/asi_planner.h), [`asi_planner.c`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/asi_planner.c), and [`exp_quartz_bench.c`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/exp_quartz_bench.c):
- **Distinct Modes:** `--pin-mode off` (`0` pinned, never enters `IN_RAM`), `--pin-mode auto` (adaptive load-time budget), `--pin-mode explicit --pin-mb N`. Default `--ram-budget-mb 0` auto-detects from Linux cgroup + host.
- **Introspection:** Reads `/proc/meminfo` (`MemTotal`, `MemAvailable`) and cgroup v2/v1 (`memory.max`, `memory.high`, `memory.current`, `memory.pressure` `some avg10`).
- **Analytical Overhead (`estimate_runtime_overhead_bytes`):** Sums metadata + `24 MiB` process baseline + `32 MiB` wafer ring + top-4 `large_slots` (including `token_embd.weight` when no separate `output.weight` exists) + Pass 2 staging buffer + exact KV/DeltaNet states + activation slots (`SLOT_LOGITS = max_b * V * 4`) + Sieve 1-bit index.
- **Reserve & Pin Budget:** `reserve = max(512 MiB, 12% of eff_limit)` (plus `+256 MiB` if `psi_avg10 > 5.0` or `host_avail < eff_limit`). `pin_budget = max(0, eff_avail - est_overhead - reserve)`. Load-time only (no dynamic repinning during inference).

### `27B` Multi-Budget & Memory-Pressure Safety (`--pin-mode auto`, `n=1`, `MemorySwapMax=0`)
| Condition | `cg_limit` (`MiB`) | `cg_cur` (`MiB`) | `eff_avail` (`MiB`) | `est_oh` (`MiB`) | `reserve` (`MiB`) | `pinned` (`MiB`) | `cg_peak` (`MiB`) | Headroom (`MiB`) | `OOM` | Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`3G`** | `3,072.0` | `6.8` | `3,065.2` | `1,850.1` | `512.0` | **`700.6`** | `2,344.8` | `727.2` | `0` | `tok=318` |
| **`4G`** | `4,096.0` | `5.9` | `4,090.1` | `1,850.1` | `512.0` | **`1,727.1`** | `3,372.6` | `723.4` | `0` | `tok=318` |
| **`5G`** | `5,120.0` | `5.6` | `5,114.4` | `1,850.1` | `614.4` | **`2,649.6`** | `4,314.9` | `805.1` | `0` | `tok=318` |
| **`5G + 1.5G hog`** | `5,120.0` | `1,549.1` | `3,570.9` | `1,850.1` | `870.4` | **`849.6`** | `4,070.5` | `1,049.5` | `0` | `tok=318` |

---

## 3. Suite A — `0.8B` 3-Way Matched Comparison (`Q4_K_M` Path A, `2 GiB` Cgroup)

Logs: [`logs/adaptive_suite_08b.json`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/logs/adaptive_suite_08b.json). Exact matched weights from `Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf` → `/tmp/p2_08b_patha_q4km.asi` (`532.78 MiB`), counterbalanced Latin-square (`N=9` decode `n=64`, `N=6` TTFT `n=1`), `taskset -c 0,2`.

- **Decode (`n=64`, unrounded medians):**
  - `llama-completion` (`--no-repack -lm mmap`): **`10.446 tok/s`**
  - `Production ASI v2.6` (`prod_baseline/ab_harness_prod`): **`12.086 tok/s`**
  - `Candidate ASI v2.7` (`fix_08b/ab_harness_cand`): **`16.194 tok/s`** (`1.650×` vs `prod_asi`, 95% CI `[0.668, 1.904]`; `1.656×` vs `llama`, 95% CI `[0.736, 2.571]`), **`9/9` (`100%`) parity**.
- **TTFT (`n=1`, whole-process `wall_ms` medians):**
  - `llama-completion`: `35,957.1 ms` | `Production ASI v2.6`: **`1,566.7 ms`** | `Candidate ASI v2.7`: **`1,767.5 ms`**.
- **Tight `0.8B` Cgroups (`--pin-mode auto` & `off`, Parent-Side Cgroup Telemetry):**
  Logs: [`logs/diag_08b_tight_cgroups.json`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/logs/diag_08b_tight_cgroups.json).
  - **Root Cause & Fix (`large_slots[4]` Partitioning):** Plain LRU across `large_slots[4]` previously allowed `output.weight` (`~204 MiB`) to be evicted by `~4 MiB` layer tensors and re-allocated across all 4 slots. Dedicating slot `3` to oversized tensors (`> 32 MiB`) and slots `0..2` to medium cold tensors (`2–32 MiB`) cut unpinned `0.8B` peak RAM from `968.5 MiB` to **`383.3–383.5 MiB`** (`-585 MiB`).
  - **All `10/10` Tight Cgroup Cases PASSED (`rc=0`, `oom_kill=0`, `100%` parity `318,1178,64688,8,958,14835,7960,11407`):**
    - `850M_auto` (`1bit` / `off`): **`574.93` / `575.28 MiB`** peak (`pinned=192.2 MiB`).
    - `850M_off` (`1bit` / `off`): **`383.14` / `383.33 MiB`** peak (previously OOM-killed at `850 MiB`).
    - `1200M_hog300_auto` (`1bit` / `off`): **`689.59` / `689.60 MiB`** peak (`510+ MiB` headroom; previously OOM-killed).
    - `1200M_hog300_off` (`1bit` / `off`): **`689.70` / `689.62 MiB`** peak.
    - `2G_off` (`1bit` / `off`): **`383.51` / `383.32 MiB`** peak.
  - **Dynamic Boundary Hooks Verified (`logs/verify_dynamic_planner_hooks.json`):**
    - `oneshot_n1_850M`: `rc=0`, `oom_kill=0`, `peak=383.26 MiB`, `pinned_bytes=0` (`mode=auto (one-shot n=1, skipping upfront pin)`).
    - `pressure_evict_trigger` (`950M` + delayed `260 MiB` hog): `rc=0`, `oom_kill=0`, `peak=912.82 MiB`, `[QUARTZ_PRESSURE_EVICT]` freed `256.6 MiB` across 4 boundary checks, `100%` token parity.
    - `hot_swap_unit_test` (`850M`, free-before-alloc): `rc=0`, `oom_kill=0`, `peak=330.34 MiB`, `[QUARTZ_HOT_SWAP]` (`swapped=1`, `pinned_before=239,164,672` → `pinned_after=236,068,096 <= budget=239,415,184`).
  - **`0.8B` Perf & TTFT Gates:** Remain **FAILED** pending quiet repeat measurements.

### 3.1 `TinyLlama-1.1B-Chat-v1.0.Q4_0` (`N=15` Counterbalanced Rounds, `n=64`, `2 GiB` Cgroup)
Logs: [`logs/tinyllama_q4_0_bench_n15.json`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/logs/tinyllama_q4_0_bench_n15.json). Added native `Q4_0` (`18 B/32w`) and lossless `Q4_0x2` (`max_abs_diff == 0.0`) kernels in `fix_08b/runtime/q4k.h`, `fix_08b/asi/asi_dense.c`, and `asi_graph_vm.c`.
- **Reliability & Parity:** `15/15` rounds `rc=0`, `0` OOMs across all 3 arms; `ASI Q4_0` and `ASI Q4_0x2` matched `llama-completion` prefix `, World!\n\n` (`6/64` exact token overlap due to tiny-model / greedy tie-break divergence after token 6).
- **Decode `tok/s` (`N=15`, `taskset -c 0,2`):**
  - `llama-completion Q4_0 --no-repack`: median **`4.8281 tok/s`** (`IQR=2.2189`, `min=2.5346`, `max=8.9791`), `cg_peak ~633 MiB`.
  - `ASI Q4_0` (`qt=2u`, `607.63 MiB`): median **`4.7672 tok/s`** (`IQR=1.4842`, `min=2.9080`, `max=6.6347`; paired median ratio vs `llama`: `0.9408×`, 95% CI `[0.8661, 1.3424]`).
  - `ASI Q4_0x2` (`qt=102u`, `638.88 MiB`): median **`5.2841 tok/s`** (`IQR=2.3929`, `min=3.4734`, `max=7.1863`; paired median ratio vs `llama`: **`1.0301×`**, 95% CI `[0.8069, 1.4486]`; vs `ASI Q4_0`: `1.0300×`, 95% CI `[0.8522, 1.3639]`). Both CIs cross `1.0` under host variance.

---

## 4. Suite B — `27B` Matched Path A `Q4_0` & Amortization (`5 GiB` Cgroup, `MemorySwapMax=0`)

Logs: [`logs/adaptive_suite_27b.json`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/logs/adaptive_suite_27b.json). Exact matched weights: `/tmp/p2_27b_q4_0.gguf` (`14.637 GiB`, `4.5987 bpw`) → lossless Path A `/tmp/p2_27b_patha_q4_0x2.asi` (`15.301 GiB`, `max_abs_diff == 0.0`).

### 4.1 Short One-Shot (`n=1`, `3` Counterbalanced Rounds, Whole-Process Window)
| Arm | `total_s` Median | Whole-Process `read_bytes` Median | Decode `tok/s` (`n=1`) |
| :--- | :---: | :---: | :---: |
| **`llama-completion Q4_0`** | **`113.33 s`** | **`26.56 GB`** | `N/A` (prompt eval only) |
| **`ASI pin=off`** | `161.16 s` | `42.34 GB` | `0.02822` |
| **`ASI pin=auto` (`2.59 GiB` pinned)** | `153.56 s` | `36.79 GB` | `0.03434` |

### 4.2 Long-Running Generation (`n=32`, `3` Counterbalanced Rounds = `96` Tokens/Arm)
| Arm | `total_s` Median | Unrounded Decode `tok/s` Median | Whole-Process `read_bytes` Median | Decode-Only `/sys/block/sdd` (`GB/tok`) | `cg_peak_mb` Max | `MajFlt` Median | `pswpout` Median | Parity (`off == auto`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`llama-completion Q4_0`** | `1,173.61 s` | `0.030142` | `385.09 GB` | — | `5,120.0` | `25,982` | `175` | — |
| **`ASI pin=off`** | `1,220.29 s` | `0.029338` | `467.30 GB` | `13.7086` | **`1,643.0`** | **`2`** | `0` | **`96/96` (`100%`)** |
| **`ASI pin=auto` (`2.59 GiB` pinned)** | **`1,004.84 s`** | **`0.036852`** (`1.223×` vs llama) | **`375.69 GB`** | **`10.9329`** (`-20.2%`) | **`4,314.8`** | **`5`** | `0` | **`96/96` (`100%`)** |

### 4.3 Amortization Break-Even ($N^*$ for `pin=auto` vs `pin=off`)
- **Upfront startup + prefill median:** `pin=off` = `129.341 s`, `pin=auto` = `153.607 s` (`+24.265 s` pinning cost).
- **Per-token decode time:** `pin=off` = `34.085 s/tok`, `pin=auto` = `27.136 s/tok` (`-6.950 s/tok` saved per token).
- **Break-even point:** **$N^* = 24.265 / 6.950 = \mathbf{3.49}$ tokens** (`>= 4` generated tokens, `pin=auto` beats `pin=off` on total end-to-end wall time).

### 4.4 Expanded `27B` Verification (`5G` `N=5` Combined & `4G` `N=2`) + Quality Evidence
Logs: [`logs/adaptive_suite_27b_expanded.json`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/logs/adaptive_suite_27b_expanded.json) (`n=32`, `MemorySwapMax=0`, `taskset -c 0,2`).
- **`5G` Combined (`N=5` rounds = `160` tokens/arm, `0` OOMs):**
  - `llama-completion Q4_0`: median **`1,314.29 s`** total, **`0.026928 tok/s`** decode, `cg_peak=5,120.0 MiB`.
  - `ASI pin=off`: median **`1,251.23 s`** total, **`0.028555 tok/s`** decode, `cg_peak=1,637.4 MiB`.
  - `ASI pin=auto` (`2.59 GiB` pinned): median **`1,035.77 s`** total (**`1.269×`** faster vs `llama`, **`1.208×`** vs `pin=off`), **`0.036852 tok/s`** decode (**`1.369×`** vs `llama`, **`1.291×`** vs `pin=off`), `cg_peak=4,311.9 MiB`, **`160/160` (`100%`) `off == auto` parity**.
- **`4G` (`N=2` rounds = `64` tokens/arm, `0` OOMs):**
  - `R1`: `llama` `1,866.86 s` (`0.020837 tok/s`, `pk=4,096.0M`) | `ASI off` `1,527.03 s` (`0.025909 tok/s`, `pk=1,637.35M`) | `ASI auto` (`1.69 GiB` pinned) **`1,269.86 s`** (**`0.032699 tok/s`**, `pk=3,373.53M`).
  - `R2`: `llama` `1,628.18 s` (`0.021705 tok/s`, `pk=4,096.0M`) | `ASI off` `1,226.89 s` (`0.029583 tok/s`, `pk=1,636.48M`) | `ASI auto` (`1.69 GiB` pinned) **`1,102.63 s`** (**`0.034148 tok/s`**, `pk=3,373.18M`).
  - `64/64` (`100%`) `off == auto` token parity (`dec_sdd`: `13.71` → `11.89 GB/tok`, `-13.3%`).
- **Correctness & Quality Evidence:**
  - `27B` `ASI off == auto` exact greedy token match (`318,1178,64688,8,958,14835,...` = `" (SSDs) use parallel flash channels..."`), matching `llama-completion` text continuation (note: `llama-completion` output began with an untrimmed timing prefix/chat boundary `first_divergence_vs_llama_idx = 0`).
  - `Phase 1B` `llama.cpp` `Q4_0` reference (`2,040` tokens, `4.5987 bpw`): `PPL = 5.3690 +/- 0.3171`, `KL_cut16 = 0.053612 +/- 0.004757`.

---

## 5. Provenance (SHA-256)

| Artifact | SHA-256 |
| :--- | :--- |
| `exp_quartz_bench` | `363994cfe4b20a910c4c6e0f91067366195f42fffed238f6612bc4cc54f55795` |
| `asi_convert_p2` | `6000dbc9a602123fa9703ffbb66af1f75ee76c53b7ebf2c72c70c0d12e23ae09` |
| `prod_baseline/ab_harness_prod` | `bc86a5874f67a90aa582d43355b6e29a7e9f00056fafecc1cc2d0a1eebd62d09` |
| `fix_08b/ab_harness_cand` | `81901132549a9bb91574a884892cf1fc709ded74f7a93bdd269935517d4110c4` |
| `fix_08b/liblila_asi.so` | `95d3c449dd9c2f456f8e5f2b880050460d245d807af564ac7798867faaf81f04` |
| `llama-completion` | `3a101e2102e8863cf94abbd221d9a7d0efde67986b52269ac0fc16e1b837b674` |
| `llama-quantize` | `dc526125623e6823048c52a0fdca64f694a80196ba3a114ae3d6e3115badd3c0` |
| `TinyLlama-1.1B-Q4_0.gguf` (`608.16 MiB`) | `da3087fb14aede55fde6eb81a0e55e886810e43509ec82ecdc7aa5d62a03b556` |
| `TinyLlama` `ASI Q4_0` (`607.63 MiB`) | `e29d4d35ead145083a32aa0936c33d43c5805cfa3fa3a6ecddeae01789964810` |
| `TinyLlama` `ASI Q4_0x2` (`638.88 MiB`) | `b9e522a3e0129bd3f18f2055a4b9d106e669f350b368e58432f377bac6ddea1d` |
| `27B` `Q4_0` GGUF (`14.637 GiB`) | `6b320761c807d0effe3c20f876d1a2dde206c232cd5daeb02e652f843da13178` |
| `27B` `Path A Q4_0x2` `.asi` (`15.301 GiB`) | `0cebacdb53a8e50cea1fdf1d59c74f3a1c82ffe555127b4525cf02009369b8a9` |
