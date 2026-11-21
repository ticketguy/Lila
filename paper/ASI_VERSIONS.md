# ASI Version Registry & Working Feature Names

ASI is a standalone C11/SIMD inference runtime and `.asi` v2 cartridge engine with zero dependency on `llama.cpp` (hosted via [`AsiRuntime`](file:///home/ticket/workspaces/lila/source/src/core/asi_backend.py) in `source/src/core/asi_backend.py`).

## Naming Policy

- **Engine versions use plain engineering IDs** (`ASI v2.0`, `ASI v2.1`, `ASI v2.2`, `ASI v2.3`, `ASI v2.4`). An engine-wide codename is reserved for when a broader system design holds up across multiple machines and architectures.
- **Feature working names** are attached specifically to the mechanism that changed and are explicitly labeled as **working names** so they cannot be mistaken for an unverified novelty claim:
  - **`Sieve`** *(working name)*: the two-stage full-vocabulary `lm_head` mechanism (`output_norm`-scaled 1-bit/2-bit AVX2 screening over all `248,320` tokens + sorted exact `Q6_K` Stage-2 refinement) paired with confidence-gated speculation.

---

## Current Promoted Baseline: **`ASI v2.4 with Sieve`**

- **Location:** [`engine/asi/liblila_asi.so`](file:///home/ticket/workspaces/lila/source/engine/asi/liblila_asi.so) (SHA-256 `f40fb330cb021ad483d090be62cc7cf586be26593ef707cbb7938ac825958759`)
- **What Changed from `ASI v2.3` (`bf85dbe`):**
  1. **Sieve (working name, promoted from `Exp E03`):** Enabled by default (`1bit1024`, `K=2048`, `LILA_ASI_SPEC_GATE=1`) on large-vocab `Q6_K` models (`vocab_size > 4096`, `hidden_size == 1024`, `fp32_ref == 0`). Setting `LILA_ASI_LMHEAD_MODE=off` cleanly disables Sieve for exact full-vocabulary `Q6_K` math.
  2. **Dense Transformer Handler (promoted from `Exp E04`):** Full `g_asi_arch_dense_transformer` (`Llama`, `Gemma`, `Qwen2`, `Qwen3` — GQA, RoPE, Q/K norm, biases, `ASIPFX02` snapshots, plus Sieve hook).
- **Verified Evidence Behind Promotion:**
  - **`N = 15` Native C++ Comparison (`02_e03_n15_raw.json`):** `20.57 / 19.80 tok/s` (`T1`/`T2`) vs C++ `llama.cpp` `best_decode` `15.23 / 14.68 tok/s` (`+35.1%` / `+34.9%` ratio of medians; `+45.3%` / `+42.1%` paired median gain; formal verdict **`BEATS`**), `644.9` vs `924.8 MiB` RAM (`280 MiB` less), `0.685` vs `1.044 s` load.
  - **5,062-Position Multilingual Quality Audit (`03_e03_quality_5000pos.csv`):** `5,060 / 5,062` (`99.9605%`) exact top-1 vs ASI-Exact (`0.0395%` miss rate, 95% Wilson CI `[0.0108%, 0.1440%]`, `100.0%` on English, Code, French, Yoruba, Chinese), exact tie vs `FP32-Ref` (`4,876/5,062 = 96.3256%`), worst sketch rank `3,049 / 248,320`.
  - **G0 Gate & Sanitizers (`04_e03_g0_gate.json`):** `320/320` (`100%`) batch-vs-token top-1, `316/320` (`98.75%`) vs `llama.cpp`, `5/5` fresh-load determinism at `1T` and `2T`, `0` ASan/UBSan/LSan errors across `Qwen3.5` and all 4 dense families.

---

## Complete Version & Experiment Ledger

| Engineering ID | Feature Working Name | What It Built / Tested | Status & Outcome | Location |
| :--- | :--- | :--- | :--- | :--- |
| **ASI v2.0** | — | Founding standalone C11/AVX2 `.asi` v2 cartridge runtime (`mmap`, zero-copy tokenizer, Qwen3.5 DeltaNet + GQA) | **Superseded** | Git `30d89a8`–`652ccb6` |
| **ASI v2.1** | — | `1x4` register prefill GEMM, dTLB `T_TILE`, `1x`-unpack `tile_out`, bounded-spin pool, `FP32-Ref` audit | **Superseded** | Git `db0a696`–`49d958e` |
| **ASI v2.2** | — | `dot2` default kernels, SMT-aware pool, `ASIPFX02` disk prefix snapshots, AVX-512 8-lane alignment | **Merged into v2.3/v2.4** | Git `969f703`–`d3eec6c` |
| **ASI v2.3-proto** | — | Early Jev-style `1-gram` speculation (`+25.5 MiB` rollback) + heuristic page shortlist | **Evaluated & Discarded** (regressed `T2`, broke greedy parity) | Git `3a35d6f` (Trial 11) |
| **ASI v2.3** | — | Pure-SIMD `vpshufb` scale broadcasts, 32B aligned `Q8_K`, parallel `conv1d`/`full_attn`, zero-rollback stack-scratch speculation (`LILA_ASI_SPECULATIVE=1/0` on one binary) | **Superseded by v2.4** (archived SHA-256 `c3a468f...`) | Git `bf85dbe` (Trial 12) |
| **Exp E01 / E02** | — | Speculative early-rejection dictionary gate & rival probing (`spec_verify`, `spec_verify_probes`) | **Archived / Discarded** (missed `N=15` gate; diagnosed upstream `B=4` trunk cost on weak prose n-grams) | Summaries archived in `paper/research/` |
| **ASI v2.4** | **`Sieve`** *(working name for 2-stage `lm_head`)* | **Promoted `Exp E03` (Sieve + confidence-gated speculation) + `Exp E04` (Dense Transformer handler for Llama/Gemma/Qwen2/Qwen3)** | **CURRENT PROMOTED BASELINE** (`f40fb330...`) | [`engine/asi/liblila_asi.so`](file:///home/ticket/workspaces/lila/source/engine/asi/liblila_asi.so) |
| **Exp E05 (`grammar_sparse_head`)** | *(In progress)* | C DFA `<tool_call>` format guardrails + Grammar-Aware Sparse `lm_head` (exact `Q6_K` only on legal grammar rows) + forced-token fast-forward | **Active Experiment (built on v2.4)** | `engine/experiments/grammar_sparse_head/` |
| **Exp E06 (`state_centric_c`)** | *(In progress)* | C Forkable Copy-on-Write State Tree (`ASITREE1`) + per-branch provenance + Confidence API (`logprob`, `margin`, `entropy`) + Adaptive Gear-Shifter | **Active Experiment (built on v2.4)** | `engine/experiments/state_centric_c/` |
