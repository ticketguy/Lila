

### 2026-12-05T01:42:00+01:00 — `ASI v2.7` Larger-than-RAM `Qwen3.8-27B` Rigor Audit (Step 1 + Step 2A inside `5.0 GiB` Cgroup)

All runs below are isolated in `source/engine/experiments/exp_quartz_static_pin/` and `source/engine/experiments/exp_rigor_v27/` (zero edits to `source/engine/asi/`, `source/engine/runtime/`, `source/engine/tools/`, or `models/`), pinned to physical cores `0,2` (`taskset -c 0,2`, `threads=2`), serialized with `flock /tmp/asi_bench.lock`, cold-cache dropped via `POSIX_FADV_DONTNEED`, and bounded by **`systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0`** (`memory.max = 5368709120`, `memory.swap.max = 0`).

1. **Step 1 — `Quartz Runner` Static Whole-Layer Pinning + 4-Way I/O Audit (`exp_quartz_static_pin/REPORT.md`)**:
   - **Root-Cause Fixes:** Removed the `<= 2 MiB` tensor-size filter in `asi_planner.c` so `Quartz Runner` pins whole trunk layers + `output.weight` (`3,198.9 MiB` / `513/851` tensors at `--pin-mb 3200`, `0` host swap-out; `--pin-mb 3700` hit `25.95 s/tok` med but triggered `867` swap-outs on the `5.86 GiB` WSL2 VM). Fixed an accidental `output.weight` `pin_count` leak in `asi_graph_vm_enable_sieve` and separated init vs. decode SSD accounting (`internal == /proc/self/io read_bytes == rchar ≈ /sys/block/sdd/stat` within **`0.00%–0.04%`**).
   - **Zero-Speculation `B=1` (`n=8`):** `llama.cpp --mmap` (`Q4_0`) scored `0.02014 tok/s` (`49.66 s/tok` pure, `524.36 s` wall, `16.15 GB/tok`, `5,120.0 MiB` cgroup peak, `4,574` MajFlt); `ASI Wafer-Stream + Quartz` (`--pin-mb 3200`, `Q4_REPACK`) scored **`0.03341 tok/s` mean (`0.03569 tok/s` median, `28.02 s/tok`, `300.68 s` wall)** = **`1.66×` mean / `1.77×` median faster than `llama.cpp --mmap` at `B=1`**, reading **`10.94 GB/tok`** (**`-32.2%`** SSD bytes), `3,745.3 MiB` cgroup peak, `5` MajFlt, `0.00%` cold page-cache, `8/8` parity.

2. **Step 2A — 27B Cold Load + `pp64` + 3-Domain Speculative Head-to-Head (`192` tokens/arm in `5.0 GiB` Cgroup)**:
   - **Cold Load & `pp64`:** `ASI` cold-loaded in **`12.95 s`** (**`5.0×` faster** than `llama.cpp` `64.80 s`); `pp64` took `257.93 s` (`batch=16`, `3,758.7 MiB` peak, `23` MajFlt) vs `llama.cpp` `194.68 s` (`ubatch=512`, `4,503.2 MiB` peak, `655` MajFlt).
   - **Arm A (`llama-lookup --mmap`, `Q4_0`, `3` domains × `64` tok):** `prose 0.03500`, `code 0.18100`, `json 0.05100 tok/s` (`201 tok` in `3,524.78 s` = `0.05702 tok/s` overall, `48,918` MajFlt, `376,804` swap-outs). **Critical correctness finding:** `llama_memory_seq_rm` in `llama-lookup` corrupts `qwen35` DeltaNet recurrent states on rejected drafts, producing degenerate repetition loops on all 3 domains.
   - **Arm B (`ASI Quartz+Wafer + Set-Tree K=8`, Universal Portable NO MTP, `--pin-mb 2500`, `192` tok):** `prose 0.03242` (`1.4545 tok/sweep`, `8.06 GB/tok`), `code 0.03803` (`1.3617 tok/sweep`, `8.59 GB/tok`), `json 0.05141 tok/s` (`1.7778 tok/sweep`, `6.57 GB/tok`). Overall **`0.03917 tok/s`** (`1.5118 tok/sweep`, `7.74 GB/tok`, `0.00%` cold page-cache, **`48/48` (`100%`) parity vs `B=1`**).
   - **Arm C (`ASI Quartz+Wafer + MTP + Set-Tree K=8`, MTP-equipped models only, `--pin-mb 1900`, `192` tok):** `prose 0.06670` (`2.7826 tok/sweep`, `4.42 GB/tok`), `code 0.08144` (`3.7647 tok/sweep`, `3.27 GB/tok`), `json 0.05149 tok/s` (`3.2000 tok/sweep`, `3.90 GB/tok`). Overall **`0.06425 tok/s`** (**`3.19×` over `llama.cpp B=1`**), **`3.2000 tok/sweep`**, **`3.86 GB/tok`** (**`-76.1%`** SSD reads vs `llama.cpp B=1`), `3,920.5 MiB` peak, `0.00%` cold page-cache, **`192/192` (`100%`) parity vs Arm B**.

### 2026-12-05T06:43:00+01:00 — `ASI v2.7` Step 2B (27B Quality Audit) + Step 2C (`0.8B` Quiet `N=15` & `3,146`-Token Quality Gate) (`exp_rigor_v27/MASTER_RIGOR_REPORT.md`)

1. **Step 2B — 27B Quality Audit (`510` Scored Tokens, `-c 512 --chunks 2`, `5.0 GiB` Cgroup for Q4):**
   - Verified `add_bos_token` absent on `Qwen3.8-27B-Uncensored-Q8_0.gguf`. After fixing a 1-char `branch_mode=1 -> 0` bug in `exp_rigor_27b_ppl.c` (validated via a `0.8B` sanity gate) and re-generating `Q8_0` `.kld`:
     - `llama.cpp Q8_0` (Reference): `PPL = 4.1436` (`4.1592 ± 0.4422` chunk-est).
     - `llama.cpp Q4_0`: `PPL = 4.2192 ± 0.4441`, `Mean KLD = 0.036953 ± 0.003768`, `Same top p = 95.098%`.
     - `ASI Q4_REPACK` (`qwen38_27b_v27_r4.asi`): **`PPL = 4.2480`** (`+0.68%` vs `Q4_0`), **`Mean KLD = 0.223685`**, **`Top-1 match = 92.35% (471/510)`**.
2. **Step 2C — `0.8B` In-RAM Quiet `N=15` (`loadavg=0.24`, `2294.7 MHz`, `add_bos_token` Absent):**
   - **`B=1/2/3` (`v27_ab_rowmajor.asi`, `0` parity mismatches):** `B=1: 26.565`, `B=2: 26.923` (`38/56`), `B=3: 26.688 tok/s` (`52/88`).
   - **Cold/Warm Load (`N=15`):** `v27 Q4R dense` **`8.40 ms` warm / `48.45 ms` cold** vs `llama.cpp Q4_K_M --mmap` `824.70 ms` / `1,954.48 ms` (**`98×` / `40×`**).
   - **Prefill `pp128` (`N=15`):** `v27 Q4R dense` **`63.79 tok/s` (`2T`)** / **`77.13 tok/s` (`4T`)** vs `llama.cpp` `62.44` / `64.42 tok/s` (`+19.7%` at `4T`, `2.70×` vs `v2.6.0 Q4R col-50%`).
   - **Pure `B=1` Decode (`SPEC=0`, `2T`, `N=15`):** `v27 Q4R dense` **`26.929 tok/s` (`37.1 ms/tok`)** vs `llama.cpp Q4_K_M` `16.530 tok/s` (`60.5 ms/tok`) (**`1.63×`**) and `v2.6.0 Q4R col-50%` `17.744 tok/s` (**`1.52×`**); `v2.7-cand Q6_K` regressed `-9.0%` vs `v2.6.0 Q6_K` (`16.188` vs `17.781 tok/s`).
   - **Speculative `SPEC=1` (`2T`, `N=15` across Prose/Code/JSON):** `v27 Q4R dense` **`24.770 tok/s` (`67.86%` accept, `558.8 MiB`)** vs `llama-lookup Q4_K_M` `21.054 tok/s` (`16.72%` accept) and `v2.6.0 Q4R col-50%` `18.710 tok/s` (`66.67%` accept).
   - **Quality Gate (`3,146` tokens):** `64/64` (`100%`) parity on all 3 domains; `Q6_K` `PPL=11.3877`, `v2.6.0 Q4R col-50%` `PPL=13.2003` (`KL=0.273445`), **`v2.7-cand Q4R dense` `PPL=12.2351` (`KL=0.220679`, `-19.3%` lower KL)**.
   - All temporary `/tmp` model files cleaned up; full analysis and verdicts recorded in `source/engine/experiments/exp_rigor_v27/MASTER_RIGOR_REPORT.md`.

### 2026-12-05T21:30:00+01:00 — Rigor Pass 2, Task 1 (quality gate): 0.8B KL root-cause bisection (`exp_rigor_v27_pass2/`)

Setup: `2,040` scored tokens (`-c 512 --chunks 8`) on mixed Prose/Code/JSON (`heldout_mixed_2048.txt`). The reference logits come from `llama.cpp` on `Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf` (`PPL 16.7558 ± 1.299`). KL uses llama.cpp's `p_log_base > -16` cutoff (`kl_cut16`). CIs are 10,000-resample bootstrap.

| Run | Weights | kl_cut16 [95% CI] | top-1 | asi PPL |
|---|---|---:|---:|---:|
| A1 | ASI reading the identical Q4_K_M tensors | **0.0041** [0.0039, 0.0043] | 97.21% | 16.68 |
| A3 | Q4_REPACK (g64), all 2D tensors, Q8_64 activations | 0.1840 [0.1742, 0.1944] | 81.76% | 20.47 |
| A4 | same as A3, FP32 dot (activation quant off) | 0.1824 [0.1727, 0.1927] | 82.06% | 20.41 |
| A5 | `lila_qwen35_08b_trained.asi` Q6_K | 0.2805 | 78.28% | 16.98 |
| B1* | Q4_0 (g32), all 2D tensors | 0.1294 | 83.73% | 17.93 |
| B2* | Q4_REPACK + ssm_alpha/beta kept Q8_0 | 0.1895 | 81.57% | 18.86 |
| B3 | Q4_REPACK + ssm_alpha/beta/attn_v/ssm_out/first+last layer kept | 0.0917 [0.0866, 0.0975] | 87.50% | 18.31 |
| B4* | Q4_REPACK on layers 0–5 only (rest exact) | 0.0740 | 87.45% | 16.83 |
| B4* | Q4_REPACK on layers 6–11 only | 0.0332 | 90.59% | 16.73 |
| B4* | Q4_REPACK on layers 12–17 only | 0.0348 | 91.96% | 17.03 |
| B4* | Q4_REPACK on layers 18–23 only | 0.0488 | 90.39% | 16.65 |

`*` = 510-token screening run (2 chunks). Treat these as indicative only.

Findings:
1. **The ASI runtime math is clean.** On identical weights, ASI matches llama.cpp to kl_cut16 = 0.004 with 100% top-5 agreement.
2. **The previous 27B KL figure was inflated by the harness.** `exp_rigor_27b_ppl.c` computed KL over the full vocabulary, without llama.cpp's −16 log-prob cutoff. On 0.8B that adds about +0.10 of noise from the uint16 quantization of the `.kld` tail. The 27B ASI Q4_REPACK number (0.224) therefore can't be compared with llama.cpp Q4_0 (0.037) and has to be re-measured with kl_cut16.
3. **The Sieve LM head is not the cause.** Sieve ON (A2) changes top-1 by −0.15%. It was also inactive in the 27B quality run.
4. **Activation quantization is not the cause.** Q8_64 activation quantization contributes only about 0.002 KL (A3 vs A4).
5. **The KL gap is weight quantization in the converter.** `asi_convert_v27` quantizes every 2D tensor uniformly. Group size helps (g32 at 0.129 vs g64 at 0.184), and protecting sensitive tensors helps (0.092). The early layers (0–5) drift most. Keeping only the SSM gates at Q8_0 does nothing.
6. **Confound (stated plainly):** this 0.8B Q4_REPACK was re-quantized from an already Q4_K_M (imatrix, mixed-precision) source, and the reference *is* that Q4_K_M. These numbers measure requantization loss relative to Q4_K_M, not quality at equal bit width against an FP16/Q8 reference. The clean bit-width comparison is the 27B run against a Q8_0 reference.

Gate status: **FAIL / HOLD.** The best ASI 4-bit variant (B3, 0.092) is still far above A1. Speed claims stay on hold, per the rigor protocol.

Next steps:
- Re-run the 27B quality comparison against Q8_0 with kl_cut16, on ≥2,000 tokens.
- Try a quantizer with g32 plus protection for sensitive and early layers, optionally imatrix-weighted, and compare it with llama.cpp Q4_0 at matched bits per weight.

**Positioning note (related work):** PowerInfer-2's 11.68 tok/s on a 47B model used TurboSparse-Mixtral-47B, a retrained ~90%-sparse MoE with ~4B active parameters. It ran with 19 GB of usable RAM on UFS 4.0. At a 7 GB RAM limit it fell to 2.13 tok/s, with about 2.6 GB of that spent on neuron predictors. Apple's LLM in a Flash likewise relies on ReLU-sparsified models. Neither result transfers to unmodified dense SwiGLU/DeltaNet models under a 5 GiB cap on SATA. Ideas worth carrying over: row-column bundling (fits the 256 KiB Wafer tiles), a sliding-window delta cache (fits Quartz), and native-sparse MoE through `fetch([expert_ids])`.

### 2026-12-06T01:05:00+01:00 — 0.8B `Q6_K` & `SPEC=1` Regression Check (`exp_rigor_v27_pass2/FIX_08B_REPORT.md`)

1. **Profiling (`LILA_ASI_PROFILE=1`):** Confirmed `v2.7-cand` `Q6_K SPEC=0` executes the fused `RMSNorm+Q8_K` path (`norm=0.00 ms`, `16.596` vs `v2.6.0` `15.057 tok/s` serialized), and in interleaved `N=15` (`loadavg=0.23`), `v26_q6k` (`13.517`, `iqr=5.514`), `v27_q6k` (`13.227`, `iqr=2.565`), and `fix08b_q6k` (`13.313`, `iqr=5.292`) all fell within `<2%` (`<0.5×` IQR) — showing no structural `Q6_K` regression.
2. **Rolling-Acceptance `SPEC=1` Auto-Bypass (`fix_08b`, `100%` parity `192/192` across Prose/Code/JSON):**
   - `Q6_K SPEC=1`: **`13.870`** vs `v2.7-cand` `12.031 tok/s` (**`+15.3%`**).
   - `Q4R SPEC=1`: **`23.776`** vs `v2.7-cand` `21.158 tok/s` (**`+12.4%`**, `code` **`29.007`** vs `SPEC=0` `25.103 tok/s`), vs `fix08b Q4R SPEC=0` `24.744 tok/s`.
   - **Remaining gap:** `spec_win_drafted >= 4` waited for 4 misses before bypassing, so `prose` (`2` drafts) and `json` (`20.245` vs `24.526 tok/s`) still paid initial miss overhead. Verdict: **HOLD** (keep isolated, tighten trigger from 4 misses to 2 before any promotion; zero edits to `source/engine/`).

### 2026-12-06T01:14:00+01:00 — Rigor Pass 2 Phase 1A (Two-Path Auto-Detect Converter) & Phase 2 (`27B` Lossless rANS Probe)

1. **Phase 1A (`exp_rigor_v27_pass2/asi_convert_p2.cpp`) — `PASS`:**
   - Added `--requant auto` (default) and `--force-double-quant` (off by default).
   - Verified on `Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf` (`--requant auto` and `--requant q4_repack` without `--force-double-quant`): both refused 4-bit → 4-bit double quantization and emitted bit-exact `ASI_SEC_WEIGHTS` (`SHA-256: 960be45f4b110d91132f1fa294ec0bbb2802c549ec6fa8d7d2736af0462d50b8`, `max_abs_diff == 0.0`) with `METADATA` recording `convert_path=path_a_lossless_native, source_quant=Q4_K, convert_action=native_passthrough`.
2. **Phase 2 (`exp_rigor_v27_pass2/rans_probe.cpp`, `logs/phase2_rans_probe.txt`) — `FAIL → CLEAN DROP`:**
   - Sampled `16` full layers (`3.01 GiB` / `6.09B` real `Q4_REPACK` weights) of `qwen38_27b_v27_r4.asi` (`27B`):
     - **Real nibble Shannon entropy:** `3.6595 bpw` (`+ 0.250 bpw` fp16 scale = **`3.9095 bpw`** vs `4.250 bpw` raw → **information-theoretic ceiling is only `8.0%` reduction / `1.09×`**, not `15 → 6–8 GB`).
     - **Real 4-way interleaved rANS (`roundtrip_err = 0` on every tile, `taskset -c 0,2`):**
       - `Tile=256`: `-2.32%` (`16.32 GB`), `2T_decode = 173.3 MB/s (iqr=6.0)`
       - `Tile=512`: `2.83%` (`15.50 GB`), `2T_decode = 97.9 MB/s (iqr=6.7)`
       - `Tile=1024`: `5.40%` (`15.09 GB`), `2T_decode = 106.0 MB/s (iqr=44.2)`
   - Fails both gates (`>= 20%` cut and `>= 600 MB/s` 2-core decode). Cleanly **DROP**ped.

### 2026-12-07T13:45:00+01:00 — Rigor Pass 2 Phase 1B (`27B` `2,040`-Token Task 1 Quality Gate)

- **Harness & Scope:** `-c 512 --chunks 8` (`2,040` scored tokens) on `exp_rigor_v27_pass2/heldout_mixed_2048.txt`, `5.0 GiB` cgroup (`MemoryMax=5G, MemorySwapMax=0`), serialized under `/tmp/asi_bench.lock`, `taskset -c 0,2`. Logits saved from `Qwen3.8-27B-Uncensored-Q8_0.gguf` (`26.89 GiB`). `10,000`-resample bootstrap 95% CIs in `exp_rigor_v27_pass2/logs/p1b_27b_bootstrap.txt`.
- **Results:**
  1. **`Q8_0` reference (`llama-perplexity`, `N=2040`):** `PPL = 5.1497 ± 0.3016` (`llama-perplexity` `Mean PPL(base) = 5.1443 ± 0.3005`; `exp_p2_ppl` `base_ppl = 5.1443 [4.5886, 5.7734]`).
  2. **`llama.cpp Q4_0` (`4.5987 bpw`, `N=2040`):** `PPL = 5.3690 ± 0.3171`, `kl_cut16 = 0.053612 ± 0.004757`, `Same top p = 92.157 ± 0.595%` (`logs/p1b_27b_llama_q4_0.out`). **Task 1 gate (`<= 1.5×`) threshold: `kl_cut16 <= 0.0804`.**
  3. **`ASI Path B Q4_0-g32` (`Q8_0 -> Q4_0 group=32 + Q8_0 ssm_gates`, `N=2040`) — `PASS`:**
     - `asi_ppl = 5.3663 (95% CI [4.7856, 6.0345])`
     - **`kl_cut16 = 0.052971 (95% CI [0.043399, 0.064696])`** (`0.988×` of `llama.cpp Q4_0`; upper 95% CI `0.0647 < 0.0804`)
     - `kl_full = 0.206054 (95% CI [0.195779, 0.218331])` (`+0.153` `.kld` `-16.0f` tail quantization noise)
     - `top1 = 92.16% (1880/2040, 95% CI [90.98%, 93.33%])`, `top5 = 99.51% (2030/2040, 95% CI [99.22%, 99.80%])` (`logs/p1b_27b_pathb_q4_0.out`).
  4. **`ASI Q4_REPACK` (`qwen38_27b_v27_r4.asi`, interrupted at `N=1224` / chunk 5/8 by server restart) — `HOLD`:**
     - At `N=1224`: `base_ppl = 4.9114 [4.2630, 5.6678]`, `asi_ppl = 5.2948 [4.5721, 6.1520]`, `kl_cut16 = 0.083724 [0.069753, 0.100770]` (`~1.25×` of `llama.cpp Q4_0` at chunk 5 `0.06486`), `top1 = 89.95%`, `top5 = 99.26%` (`logs/p1b_27b_q4_repack.err`, `logs/p1b_27b_bootstrap.txt`). Chunks 6–8 did not complete before the WSL reboot wiped `/tmp/p2_27b_q8_2040.kld`.
- **Conclusion:** `Path B Q4_0-g32 + Q8_0 ssm_gates` **clears the 27B Task 1 quality gate** (`kl_cut16 = 0.052971` vs `llama.cpp Q4_0` `0.053612`). Next: build a lossless SIMD `Q4_0-g32` (`36 B / 64 weights`) AVX2 `dot2` kernel + v2.7 speed stack so `Q4_0-g32` approaches `Q4_REPACK` throughput with `0.000000` weight diff.

### 2026-12-08T00:50:00+01:00 — Rigor Pass 2 Phase 3A (`0.8B` Lossless `Q4_0x2`, `Q4_K_M` Prefetch, 2-Miss `SPEC=1` Fix, & Task 2 TTFT)

- **Implementation (isolated in `exp_rigor_v27_pass2/fix_08b/` + `asi_convert_p2.cpp`, zero edits to `source/engine/`):**
  - **`ASI_QUANT_Q4_0X2` (`102u`, 36 B / 64 weights):** Pairs two `group=32` `Q4_0` blocks (`d0, d1, qs0[16], qs1[16]`) with `max_abs_diff == 0.000000`, fused `RMSNorm + Q8_32x2`, 2-row `dot2` AVX2 kernel, `+128 B` full-row prefetch, and Sieve `lm_head` dispatch (`test_q4_0x2_exact.c`: `max_dequant_diff=0.000000000`, `max_q_diff=0`, `max_dot_err=0.000007629`).
  - **Native `Q4_K`/`Q6_K` `+128 B` full-row prefetch (`lila_prefetch_row`)** and **2-miss `SPEC=1` auto-bypass (`spec_consec_misses >= 2u`)**.
- **Parity Gate (`192/192` = `100%` across Prose/Code/JSON, `64` tokens/domain):**
  - `Q4_0x2 (LILA_ASI_FP32_REF=1)` vs `Q4_0_std`: `192/192`
  - `Q4_0x2 (Q8_32x2)` vs `Q4_0_std`: `192/192`
  - `SPEC=1` (2-miss bypass) vs `SPEC=0` on `Q4_0x2`, `Q4_REPACK`, `Path A Q4_K_M`, `Q6_K`: `192/192` on all four (`logs/phase3a_08b.json`).
- **Bench 3A.1 (`0.8B`, `N=15` interleaved across Prose/Code/JSON, `taskset -c 0,2`):**
  - `Q4_REPACK SPEC=1` (2-miss bypass): **`26.685 tok/s`** (`iqr=6.224`; `prose=27.305`, `code=27.456`, `json=25.794`) vs `Q4_REPACK SPEC=0` `24.891 tok/s` (**`+7.2%` overall, beating `SPEC=0` on all 3 domains** — 2-miss bypass eliminated the Prose/JSON regression!).
  - `Q4_0x2 SPEC=0`: **`22.270 tok/s`** (`iqr=7.122`; `prose=22.066`, `code=21.942`, `json=22.863`); `Q4_0x2 SPEC=1`: `21.970 tok/s` (`prose=24.240`, `code=21.283`, `json=22.095`).
  - `Path A Q4_K_M SPEC=0`: `20.578 tok/s` (`iqr=7.312`); `Q6_K SPEC=0` / `SPEC=1`: `15.942` / `15.709 tok/s`.
- **Bench 3A.2 (`0.8B` Matched-Weight & Matched-Prompt `ASI` vs `llama.cpp`, `N=15` interleaved, `p_len=100, n_gen=64`):**
  - **`Q4_K_M` matched:** ASI **`20.489 tok/s`** (`iqr=1.822`, `min=16.419`, `max=23.303`) vs `llama.cpp` **`17.295 tok/s`** (`iqr=0.653`, `min=12.081`, `max=18.368`) → **`1.185×` faster** on identical weights.
  - **`Q4_0` matched:** ASI `Q4_0x2` `15.946 tok/s` (`iqr=14.562`, `max=23.763`) vs `llama.cpp` `15.263 tok/s` (`iqr=12.222`, `max=18.280`) — high IQR due to transient background load during that pair.
- **Bench 3A.3 (Task 2 — `0.8B` Cold & Warm TTFT, `N=10`, process start → 1st generated token):**
  - **`Q4_0` matched:** Cold ASI **`3,103.2 ms`** (`iqr=287.4`) vs `llama.cpp` **`5,249.6 ms`** (`iqr=639.4`, **`1.69×` faster**); Warm ASI **`2,621.9 ms`** vs `llama.cpp` **`3,842.8 ms`** (**`1.47×` faster**).
  - **`Q4_K_M` matched:** Cold ASI **`2,718.1 ms`** (`iqr=715.1`) vs `llama.cpp` **`4,916.8 ms`** (`iqr=592.0`, **`1.81×` faster**); Warm ASI **`1,866.3 ms`** vs `llama.cpp` **`3,609.0 ms`** (**`1.93×` faster**).
  - *(Note: supersedes earlier `8.40 ms` / `48.45 ms` figures, which measured lazy `mmap`/file open rather than full process-start-to-first-token TTFT.)*

### 2026-12-08T21:00:00+01:00 — Rigor Pass 2 Clean Re-Verification (`Phase 3A-Clean` Complete; `Phase 3B-Clean` Blocked on Host `C:\` Space)

- **Full Report:** [`source/engine/experiments/exp_rigor_v27_pass2/PASS2_CLEAN_REPORT.md`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/PASS2_CLEAN_REPORT.md) (git commit `fb4e6f12bb07ba238f279b3e6ff6f08d4244d6e2`, zero edits to production `source/engine/`).
- **`Phase 3A-Clean` (`0.8B`, `N=15` interleaved paired A/B on `prose.txt` `p_len=34`, `n=64`, cores `0,2`, `logs/phase3a_clean.json`; quiet gate timed out at `301.9s` with `loadavg_1m=1.97`):**
  - **`Q4_0` matched (`ASI Q4_0x2` vs `llama-cli Q4_0 --repack 0`):** `Sieve ON` median **`19.6482 tok/s`** (IQR `4.7877`, paired ratio **`1.6156×`**, 95% CI `[1.3276, 1.7334]`); `Sieve OFF` **`14.2436 tok/s`** (`1.1526×` `[0.9717, 1.3373]`) vs `llama-cli` `13.5000 tok/s`. Cold TTFT `1,787.34 ms` vs `3,710.99 ms` (`0.4792×`); Warm TTFT `1,114.86 ms` vs `2,612.06 ms` (`0.4146×`).
  - **`Q4_K_M` matched (`ASI Path A Q4_K_M` vs `llama-cli Q4_K_M`):** `Sieve ON` median **`20.2969 tok/s`** (IQR `3.5610`, paired ratio **`1.4090×`**, 95% CI `[1.1750, 1.5035]`); `Sieve OFF` **`15.0905 tok/s`** (`0.9754×` `[0.8542, 1.1000]`) vs `llama-cli` `14.8000 tok/s`. Cold TTFT `1,781.70 ms` vs `3,785.66 ms` (`0.4723×`); Warm TTFT `975.57 ms` vs `2,588.15 ms` (`0.3998×`).
  - **`Spark` (`SPEC=1` 2-miss bypass vs `SPEC=0`, `N=15`, `Sieve ON`):** `192/192` token parity across Prose/Code/JSON on both `Q4_0x2` (`23.1651 -> 23.7012 tok/s`, no prose/JSON regression) and `Path A Q4_K_M` (`21.2374 -> 26.8031 tok/s`, `+33.3%` overall, `+41.6%` code, `+43.7%` JSON).
- **`Phase 3B-Clean` (`27B`, `5 GiB` cgroup):** **BLOCKED / NOT RUN** — host `C:\` has `4.20 GB` free (`ext4.vhdx` `66.09 GB` could not be marked sparse while IDE held `\\wsl.localhost`), and no pre-converted `27B` `.asi`/`Q4_0.gguf` exists on disk. `run_phase3b_clean.py` is ready once `35+ GB` is reclaimed on `C:\`.

### 2026-12-09T18:20:00+01:00 — Rigor Pass 2 `Phase 3B-Clean` Complete (`27B`, `MemoryMax=5G, MemorySwapMax=0`, WSL `ext4`)

- **Report & Logs:** [`source/engine/experiments/exp_rigor_v27_pass2/PASS2_CLEAN_REPORT.md`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/PASS2_CLEAN_REPORT.md), [`logs/phase3b_clean.json`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/logs/phase3b_clean.json) (`0` edits to production `source/engine/`).
- **Bugs Caught & Fixed in `exp_rigor_v27_pass2/`:**
  1. `asi_graph_vm.c`: Fixed swapped `(qt, cols)` argument order at all 8 `lila_quant_row_bytes(cols, qt, is_repacked)` call sites (`tokens=0` bug) and added `F32`/`F16`/`Q4_0`/`Q8_0` support in `fix_08b/runtime/q4k.h`.
  2. `asi_planner.c` Pass 2: Raised pin-eligible tensor size cap from `2 MiB` (`WAFER_RING_SLOT_SIZE`) to `128 MiB` (`!= output.weight`), allowing `--pin-mb 2800` to pin `2.733 GiB` (`2,934,634,496 B`) while leaving `~355 MiB` headroom under `MemoryMax=5G` (`--pin-mb 3200` OOM'd at `5,137 MiB`).
- **Results (`27B`, `prose.txt` `n_prompt == 31`, `3` interleaved `A-B-C` rounds × `16` tokens = `48` tokens/arm):**
  - **Arm A (`llama-completion Q4_0 --no-repack -lm mmap -c 512`):** `0.03 tok/s` (`iqr=0.01`), `proc_rb=13.5591 GB/tok`, `cg_peak=5,120.0 MiB`, `MajFlt=9,803`.
  - **Arm B (`ASI Path B Q4_0x2 --pin-mb 25 --batch 64`):** `0.0231 tok/s` (`iqr=0.0081`), `sdd=13.6937 GB/tok` (exact 4-way I/O match), `cg_peak=1,962.2 MiB` (`-61.7%`), `MajFlt=3`.
  - **Arm C (`ASI Path B Q4_0x2 --pin-mb 2800 --batch 64`):** `0.0288 tok/s` (`iqr=0.0065`), `sdd=10.7857 GB/tok` (`-21.2%` vs Arm B, `-20.5%` vs `llama.cpp`), `cg_peak=4,764.4 MiB`, `MajFlt=5`, **`48/48` (`100%`) Arm B == Arm C token parity**.
  - **Cold / Warm TTFT (`N=3`):** Cold `230.9 s` vs `211.6 s`; Warm `348.4 s` vs `296.4 s` (`ASI` incurs `~12–22 s` upfront `2.73 GiB` pin load over WSL `ext4`).

### 2026-12-10T10:35:00+01:00 — Adaptive Pinning & Matched Baseline Gate (`KEEP EXPERIMENTAL`)

- **Report & Logs:** [`source/engine/experiments/exp_rigor_v27_pass2/ADAPTIVE_PINNING_REPORT.md`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/ADAPTIVE_PINNING_REPORT.md), [`logs/adaptive_suite_08b.json`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/logs/adaptive_suite_08b.json), [`logs/adaptive_suite_27b.json`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/logs/adaptive_suite_27b.json). Zero edits to production `source/engine/`.
- **Adaptive Planner (`asi_planner.c`):** Added `off | auto | explicit` modes, cgroup v2/v1 + `/proc/meminfo` + PSI introspection, analytical overhead estimation, and `PLANNER_DECISION` load-time logging.
- **27B Exact Matched Path A `Q4_0` (`5 GiB` cgroup, `n=32`, 3 counterbalanced rounds):**
  - `ASI pin=auto` (`2.59 GiB` pinned) hit **`0.036852 tok/s`** decode (`1,004.84 s` total, `375.69 GB` whole-process reads, `cg_peak=4,314.8 MiB`, `MajFlt=5`), beating **both** `llama.cpp` (`0.030142 tok/s`, `1,173.61 s` total, `385.09 GB` reads, `cg_peak=5,120.0 MiB`, `MajFlt=25,982`) and `ASI pin=off` (`0.029338 tok/s`, `1,220.29 s` total, `467.30 GB` reads, `cg_peak=1,643.0 MiB`) with **`96/96` (`100%`) parity** and amortization break-even **$N^* = 3.49$ tokens**.
  - Multi-budget `auto` safety (`3G`, `4G`, `5G`, `5G + 1.5 GiB` hog): **`0` OOMs**, `723–1,050 MiB` headroom, `100%` parity.
- **Why `KEEP EXPERIMENTAL` (Not Promoted Yet):**
  1. `0.8B` tight cgroups (`850M`, `1200M_hog300M`) OOM-killed (`rc=-15`) because `sieve_ws` at `batch=64, V=248k` exceeded the fixed `16 MiB` Sieve estimate (`1G` and `2G` passed with `0` OOMs).
  2. `0.8B` 3-way matched decode (`N=9`) had median `16.19` vs `12.09` (`prod`) / `10.45` (`llama`), but 95% CIs (`[0.67, 1.90]` / `[0.74, 2.57]`) crossed `1.0` due to host load variance in R1–R3, and TTFT was `1,767 ms` vs `1,567 ms` (`prod`).

### 2026-12-10T10:50:00+01:00 — Native `Q4_0` (`18 B / 32w`) & `Q4_0x2` Dense Kernels (`TinyLlama-1.1B-Q4_0` Verified)

- **Scope (isolated in `exp_rigor_v27_pass2/`, zero edits to production `source/engine/`):**
  - [`fix_08b/runtime/q4k.h`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/fix_08b/runtime/q4k.h): Added native `Q4_0` (`18 B / 32w`) AVX2 + scalar dot/matvec kernels (`q4_0_dot_fp32`, `q4_0_dot_q8_32x2_scalar`, `q4_0_dot_q8_32x2_simd`, `q4_0_dot2_q8_32x2_avx2`, `q4_0_matvec_range`).
  - [`fix_08b/asi/asi_dense.c`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/fix_08b/asi/asi_dense.c) & [`asi_graph_vm.c`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/asi_graph_vm.c): Wired native `Q4_0` (`2u`) and lossless `Q4_0x2` (`102u`) across `dense_expected_bytes`, `dense_embed_lookup`, `dense_dot_row_fp32`, `dense_eval_mat_range`, `dense_matmul_multi`, and `vm_matvec_range`.
- **`TinyLlama-1.1B-Chat-v1.0.Q4_0.gguf` Verification (`N=5` counterbalanced, `n=64`, `taskset -c 0,2`, [`logs/tinyllama_q4_0_bench.json`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/logs/tinyllama_q4_0_bench.json)):**
  - **Correctness:** Both `ASI` native `Q4_0` and `Path A Q4_0x2` output `, World!\n\n` on `Hello` (`29892,2787,29991,13,13`), matching `llama-completion` greedy output.
  - **Speed (medians):** `ASI Path A Q4_0x2` **`8.1538 tok/s`** (`1.093×` vs `llama.cpp`) > `llama.cpp Q4_0 --no-repack` **`7.4619 tok/s`** > `ASI native Q4_0` **`6.9491 tok/s`** (`exp_quartz_bench` `Q4_0` also jumped `9.9×` from `0.664` to `6.564 tok/s`).

### 2026-12-11T05:00:00+01:00 — Follow-Up Verification: Tight `0.8B` Telemetry, `TinyLlama` `N=15`, & Expanded `27B` (`5G` `N=5` + `4G` `N=2`)

- **Report & Logs:** Updated [`ADAPTIVE_PINNING_REPORT.md`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/ADAPTIVE_PINNING_REPORT.md), [`logs/diag_08b_tight_cgroups.json`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/logs/diag_08b_tight_cgroups.json), [`logs/tinyllama_q4_0_bench_n15.json`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/logs/tinyllama_q4_0_bench_n15.json), and [`logs/adaptive_suite_27b_expanded.json`](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_rigor_v27_pass2/logs/adaptive_suite_27b_expanded.json). Zero edits to production `source/engine/`.
- **Tight `0.8B` Per-Cgroup Telemetry (`diag_08b_tight_cgroups.json`):** Disproved the `sieve_ws` hypothesis (`--sieve 1bit` vs `--sieve off` differed by `< 1.1 MiB`: `781.63` vs `782.74 MiB` at `850M_auto`, `968.48` vs `968.56 MiB` at `2G_off`). `850M_auto` passed (`rc=0`, `cg_peak=781.63 MiB`, `pinned=191.0 MiB`), while `1200M_hog300M` (`893.3 MiB` headroom) OOM-killed in all 4 arms because unpinned `0.8B` (`batch=64`) peaks at `968.5 MiB` (`anon=966.1 MiB`). `0.8B` perf and TTFT gates remain **FAILED**.
- **`TinyLlama-1.1B-Q4_0` (`N=15` counterbalanced, `n=64`, `MemoryMax=2G`):** `15/15` `rc=0`, `0` OOMs. Medians: `ASI Q4_0x2` **`5.2841 tok/s`** (`1.0301×` vs `llama`, 95% CI `[0.8069, 1.4486]`) vs `llama-completion` **`4.8281 tok/s`** vs `ASI Q4_0` **`4.7672 tok/s`** (`0.9408×` vs `llama`, 95% CI `[0.8661, 1.3424]`).
- **`27B` Expanded (`5G` `N=5` combined + `4G` `N=2`, `n=32`, `MemorySwapMax=0`):**
  - `5G` (`N=5`): `ASI pin=auto` **`0.036852 tok/s`** (`1,035.77 s` total) beat `llama.cpp` (`0.026928 tok/s`, `1,314.29 s`, **`1.369×`** decode) and `ASI pin=off` (`0.028555 tok/s`, `1,251.23 s`, **`1.291×`** decode) with `160/160` (`100%`) `off == auto` parity.
  - `4G` (`N=2`): `0` OOMs across all 3 arms; `ASI pin=auto` (`0.0327 / 0.0341 tok/s`, `cg_peak=3,373.5 MiB`) beat `pin=off` (`0.0259 / 0.0296 tok/s`, `1,637.4 MiB`) and `llama` (`0.0208 / 0.0217 tok/s`, `4,096.0 MiB`) with `64/64` parity.
