# ASI research status

Last update: 2026-11-20T11:00:00+00:00 — Promoted **`ASI v2.4 with Sieve`** (`f40fb330...`) into `source/engine/asi/liblila_asi.so`, and completed & verified both isolated C11 state-centric experiments (**Exp E05** and **Exp E06**) on real `Qwen3.5-0.8B` with 0 ASan/UBSan/LSan errors.

We are building ASI into a fast, state-centric local CPU runtime while keeping all `248,320` vocabulary tokens and every language available.

1. **Current Promoted Engine Baseline — `ASI v2.4 with Sieve` (`engine/asi/liblila_asi.so`, SHA-256 `f40fb330...`)**:
   - **Sieve (working name, promoted from Exp E03):** Enabled by default (`1bit1024`, `K=2048`, `LILA_ASI_SPEC_GATE=1`; set `LILA_ASI_LMHEAD_MODE=off` for exact full-vocab `Q6_K`). Achieved `20.57 / 19.80 tok/s` (`N=15`, formal **`BEATS`** vs tuned C++ `llama.cpp` `15.23 / 14.68 tok/s`), `644.9` vs `924.8 MiB` RAM, `5,060 / 5,062` (`99.9605%`) exact top-1 across 7 real text domains (`0.0395%` miss rate, `0` net degradation vs `FP32-Ref`), `320/320` G0 top-1, `5/5` fresh-load determinism at `1T` & `2T`, and `0` ASan/UBSan errors.
   - **Dense Transformer Support (promoted from Exp E04):** Full `g_asi_arch_dense_transformer` (`Llama`, `Gemma`, `Qwen2`, `Qwen3`) with Sieve hook (`asi_dense_set_lm_head_hook`), verified across synthetic cartridges under ASan/UBSan/LSan (`0` errors; real dense GGUF verification still open).
   - Live `lila.service` remains on `llama-cpp-python` for testing until you choose to flip `LILA_BACKEND=asi`.

2. **Completed Isolated C11 Experiments Built Directly on `ASI v2.4 with Sieve`**:
   - **Exp E05 (`engine/experiments/grammar_sparse_head/` — PASSED):** Pure C11 `<tool_call>` JSON-Schema DFA + Grammar-Aware Sparse `Q6_K` `lm_head` + forced-token fast-forward. `0` ASan/UBSan/LSan errors, `0.0` exact sparse parity, `50/50` adversarial JSON validity. On 10 real `Qwen3.5-0.8B` tool-call prompts: valid JSON jumped from **`5/10 (50%)` → `10/10 (100%)`**, **`72.9%`** of tool tokens fast-forwarded (`0` `lm_head`), Case-2 sparse `Q6_K` averaged **`0.144 ms/call`**, amortized `lm_head` dropped to **`0.924 ms/tok`** (`7.22×` faster than Sieve / `52.6×` faster than full `Q6_K`), and total tool-call latency improved **`2.24×`** (`25.57 s → 11.42 s`, `35.6 ms/tok`).
   - **Exp E06 (`engine/experiments/state_centric_c/` — PASSED):** Pure C11 16-slot CoW Forkable State Tree (`ASITREE1`) + per-branch provenance (`ACTIVE`/`COMMITTED`/`ABANDONED`) + crash-recoverable Session WAL + C Confidence API (`lila_asi_sample_ex`) + Adaptive Gear-Shifter. `6/6` real `Qwen3.5-0.8B` tests passed under ASan/UBSan/LSan (`0` errors, `0` leaks): `memcmp == 0` branch isolation across DeltaNet + KV, `6/6` bit-identical post-crash WAL resume (with torn trailing record ignored), `<= 1.12e-7` entropy parity vs FP64 Python, and Adaptive Gear-Shifter recovered `8/8` real misses on `1bit512 K=1024` (`100%` top-1 at `margin=1.50`).

3. **Raw Audit Bundle & Remaining Open Items**:
   - All local raw files are packaged in [`paper/audit_bundle_2026-11-20/`](audit_bundle_2026-11-20/).
   - Still open for external/second-machine validation: unquantized FP16 WikiText-2 check, real dense Llama/Qwen3 GGUF parity run, and second-machine reproduction.

[Version Registry & Working Feature Names](ASI_VERSIONS.md) · [Detailed research journal](ASI_RESEARCH_JOURNAL.md) · [Lila Wiring Audit](E03_LILA_WIRING_AUDIT.md) · [Roadmap](ROADMAP.md)


