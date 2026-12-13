# 0.8B Regression Investigation & Fix Report (`exp_rigor_v27_pass2/fix_08b/`)

**Date:** 2026-12-06  
**Status:** **HOLD (Isolated Only — Zero Promotion to `source/engine/`)**  
**Raw Logs:** [raw_runs.json](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/fix_08b/raw_runs.json) · [task-12933.log](file:///C:/Users/USER/.gemini/antigravity/brain/c301982f-1f19-4d1f-b1c5-c7d2ed9c2f5f/.system_generated/tasks/task-12933.log)

---

## 1. Root-Cause Findings (Profiling `LILA_ASI_PROFILE=1`)

1. **`Q6_K SPEC=0` (`-9%` in earlier report):**
   - `LILA_ASI_PROFILE=1` confirmed `norm=0.00 ms` in `v2.7-cand` (`matvec_fused_rmsnorm_pool` successfully took `all_q8k == 1` with fused `lila_rmsnorm_quantize_q8k`), beating `v2.6.0` on the serialized `n=16` profile (`16.596` vs `15.057 tok/s`).
   - In the quiet interleaved `N=15` run (`loadavg=0.23`), `v26_q6k` (`13.517 tok/s`, `iqr=5.514`), `v27_q6k` (`13.227 tok/s`, `iqr=2.565`), and `fix08b_q6k` (`13.313 tok/s`, `iqr=5.292`) all fell within `~2%` of each other (`< 0.5×` IQR) — showing no structural `Q6_K` kernel regression, just thermal/host-scheduling IQR on Broadwell.
2. **`SPEC=1` slower than `SPEC=0` on non-repetitive Prose/JSON (`21.4` vs `27.3 tok/s`):**
   - Profiling revealed two causes:
     1. `qwen35_forward_speculative()` called `ensure_batch_scratch()` + `ensure_spec_buffers()` *before* checking `k > 0`, and scanned `token_history` on every non-cooldown token even after consecutive `0`-accept misses.
     2. On `Q4R`, a `B=2` speculative verify pass costs **`55–68 ms`** (`lm_head` alone jumps from `~4.5 ms` at `B=1` to `~10.5 ms` at `B=2`) vs `~36.5 ms` at `B=1`. So every missed draft costs `~22 ms`, and `SPEC=1` only wins when acceptance is high (e.g., `code`: **`29.01 tok/s`** vs `25.10 tok/s` `SPEC=0`).

---

## 2. Implemented Fix (`fix_08b/asi/asi_arch.c`, Isolated)

1. Deferred `ensure_batch_scratch()` and `ensure_spec_buffers()` until *after* `k > 0`.
2. Added rolling-acceptance auto-bypass (`LILA_ASI_SPEC_MIN_ACCEPT=0.25` default): if `spec_win_drafted >= 4` and acceptance `< 25%`, set `spec_bypass_rem = 48` (fast-path directly to `qwen35_forward_token()` with zero history scan).

---

## 3. Parity & Quiet Interleaved `N=15` Results (`loadavg=0.23`, `2294.7 MHz`, `0` Swap-Outs)

### Parity Gate (`64` tokens × `3` domains = `192` tokens/pair)
- `Q6_K fix08b SPEC=0 == v2.6.0 SPEC=0`: **`64/64` (`100%`)** on Prose, Code, JSON (`192/192`).
- `Q6_K fix08b SPEC=1 == SPEC=0`: **`192/192` (`100%`)**.
- `Q4R dense fix08b SPEC=0 == v2.7-cand SPEC=0`: **`192/192` (`100%`)**.
- `Q4R dense fix08b SPEC=1 == SPEC=0`: **`192/192` (`100%`)**.

### Table A — Pure `B=1` Decode (`SPEC=0`, `2T` on `0,2`, `N=15` Interleaved)
| Config | Median (`tok/s`) | IQR (`tok/s`) | Verdict vs Baseline |
|---|---:|---:|---|
| `v2.6.0 Q6_K` | `13.517` | `5.514` | baseline |
| `v2.7-cand Q6_K` | `13.227` | `2.565` | `-2.1%` (within IQR) |
| `fix08b Q6_K` | `13.313` | `5.292` | `-1.5%` (within IQR) |
| `v2.7-cand Q4R dense` | `21.807` | `11.317` | `+61.3%` vs `v26_q6k` |
| `fix08b Q4R dense` | `21.009` | `8.639` | `+55.4%` vs `v26_q6k` |

### Table B — Speculative Decode (`SPEC=1` vs `SPEC=0`, `2T` on `0,2`, `N=15` Interleaved)
| Config | Overall Med (`tok/s`) | Prose (`tok/s`) | Code (`tok/s`) | JSON (`tok/s`) | Accept (`acc/draft`) | Gate Skips |
|---|---:|---:|---:|---:|---:|---:|
| `v2.7-cand Q6_K SPEC=1` | `12.031` | `16.512` | `11.448` | `15.098` | `90/210` (`42.9%`) | `300` |
| **`fix08b Q6_K SPEC=1`** | **`13.870` (`+15.3%`)** | `15.679` | **`12.710`** | **`16.055`** | `0/60` | `625` |
| `v2.7-cand Q4R SPEC=1` | `21.158` | `21.158` | `28.452` | `18.119` | `95/140` (`67.9%`) | `255` |
| **`fix08b Q4R SPEC=1`** | **`23.776` (`+12.4%`)** | `21.819` | **`29.007`** | **`20.245`** | `95/135` (`70.4%`) | `260` |
| `fix08b Q4R SPEC=0` | **`24.744`** | `24.744` | `25.103` | `24.526` | `0/0` | `0` |

### Table C — Prefill `pp128` (`2T` & `4T`, `N=15`)
- `2T`: `v27_q4r = 57.56 tok/s`, **`fix08b_q4r = 59.09 tok/s` (`+2.7%`)**.
- `4T`: `v27_q4r = 68.20 tok/s`, `fix08b_q4r = 66.39 tok/s` (`-2.7%`).

---

## 4. Honest Verdict & Next Improvement Needed
- **What improved:** `fix08b` boosted `SPEC=1` by **`+15.3%` on `Q6_K`** (`13.870` vs `12.031`) and **`+12.4%` on `Q4R`** (`23.776` vs `21.158`), with **`100%` parity** and **`+15.5%` gain on `Code`** (`29.007` vs `25.103 tok/s`).
- **Why `SPEC=1` still trails `SPEC=0` on `Prose` (`21.8` vs `24.7`) and `JSON` (`20.2` vs `24.5`):** `spec_win_drafted >= 4` waited for **4 misses** before triggering bypass (so on `Prose`, which only drafted `2` tokens total, bypass never fired, and on `JSON` it absorbed `4` misses first). Lowering the initial trigger to **`2` consecutive `0`-accept misses** (instead of `4`) should close the remaining `Prose`/`JSON` gap.
- **Verdict:** **HOLD** (`fix_08b` improves `SPEC=1` significantly but does not yet match `SPEC=0` on `Prose`/`JSON`, and `Q6_K SPEC=0` differences are within run-to-run IQR; keep isolated, no promotion).
