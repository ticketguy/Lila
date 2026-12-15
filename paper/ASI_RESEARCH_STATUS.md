# ASI research status

Last update: 2026-11-19T18:45:00+00:00 — Enforced earned-codename policy (`0` codenames awarded yet), clarified `ASI v2.3` single-binary runtime modes (`LILA_ASI_SPECULATIVE=1/0`), and started Workstream 1 (`Exp E03: lm_head_candidate`) + Workstream 2 (`Exp E04: dense_transformer`).

We are testing whether ASI can generate text faster and respond sooner on CPU while keeping all `248,320` vocabulary tokens and every language available.

Your working engine — **ASI v2.3** (`engine/asi/liblila_asi.so`, commit `bf85dbe`) — remains preserved and byte-identical. It is **one single binary** with two runtime switches (`LILA_ASI_SPECULATIVE=1` for speculative mode [`working`], `LILA_ASI_SPECULATIVE=0` for straight-line non-speculative mode [`working_nospec`]). Plain engineering IDs are used until an experiment earns a codename by proving a genuine novel breakthrough across `N >= 15` native benchmarks and quality parity ([Version Registry & Codename Policy](ASI_VERSIONS.md)).

1. **Exp E01 (`spec_verify`) & Exp E02 (`spec_verify_probes`)**:
   - **Exp E01** finished its 15-round native comparison (`15/15` rounds) with decision `RETAIN_WORKING`.
   - **Exp E02** passed all `1,080` matrix tests and `9` tie/fallback edge cases under ASan/UBSan (`0` errors) and matched working **ASI v2.3** bit-for-bit across `398,801,920` returned scores on 1 and 2 CPU workers (`23.3767%` of streamed dictionary row-lanes avoided vs `23.3737%` in E01).
   - Layer-by-layer timing showed why non-speculative **ASI v2.3 (`LILA_ASI_SPECULATIVE=0`, `working_nospec`)** (`12.93 / 13.05 tok/s` median) beat speculative **ASI v2.3 (`LILA_ASI_SPECULATIVE=1`, `working`)** (`11.95 / 10.24 tok/s`) on ordinary prose (`T1`/`T2`): n-gram history guessing on non-repetitive prose accepted only `2 of 15` drafted tokens (`13.3%`), and the wasted `B=4` 24-layer trunk pass (`+56 ms` over `B=1`) dominates even after E01/E02 eliminate the wasted `lm_head` dictionary work (`~31 ms` saved).

2. **Exp E03 (`lm_head_candidate`, building on `lm_head_filter` prototype) — IN PROGRESS (Track 1)**:
   - Prototype already proved on real `Qwen3.5-0.8B` `Q6_K` weights why 64-dim/128-dim block means, low-rank SVD, and Cauchy-Schwarz pruning fail, whereas full-dimensional 1-bit sign (`1BIT_512` `16.39 MB`, `1BIT_1024` `32.28 MB`) and 2-bit symmetric (`2BIT_1024` `64.07 MB`) sketches with `output_norm`-weighted FP16 row scales achieve `100.0%` top-1 agreement across all 14 multilingual queries while cutting `lm_head` DRAM traffic by `3.17x` to `11.52x`.
   - Now wiring into an isolated full ASI engine candidate with confidence-gated speculation to measure real end-to-end perplexity/KL quality and `N >= 15` decode speed against C++ `llama.cpp`.

3. **Exp E04 (`dense_transformer`) — IN PROGRESS (Track 2)**:
   - Implementing full `g_asi_arch_dense_transformer` (`Llama`, `Gemma`, `Qwen2`, `Qwen3`) in isolation under `engine/experiments/dense_transformer/` with unit/Sanitizer/reference parity tests.

4. **Host Runtime (`AsiRuntime`), Live Streaming, Incremental UTF-8, Static-Prefix State Caching & Frontier Harness Upgrades**:
   - Renamed the Python standalone runtime class from `AsiLlamaAdapter` to `AsiRuntime` (`src/core/asi_backend.py`) to reflect zero `llama.cpp` dependency, and documented that `lila.service` falls back to `llama-cpp-python` until `LILA_BACKEND=asi` / `.asi` path is wired in after engine validation finishes.
   - Live streaming, incremental UTF-8 decoding, static-prefix split state caching (`4.36x` faster warm-turn prefill, `0.0` max logit diff), and frontier harness upgrades are verified across `src/`, `tests/`, and `windows/`.

[Version Registry & Earned Codename Policy](ASI_VERSIONS.md) · [Detailed research journal](ASI_RESEARCH_JOURNAL.md) · [Latest E01 N=15 snapshot](research/2026-11-17/checkpoint_039_final_comparison_complete/metadata.json) · [E02 validation & analysis](../engine/experiments/spec_verify_probes/build/e01_e02_validation_and_analysis.json) · [E03 LM-Head Filter Report](../engine/experiments/lm_head_filter/build/multilingual_recall_report.json) · [Roadmap](ROADMAP.md)


