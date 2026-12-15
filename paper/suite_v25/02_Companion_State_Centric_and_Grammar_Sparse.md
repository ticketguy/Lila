# Companion Paper: `Rail` Grammar-Sparse Tool Execution (`Exp E05`), `Anchor` State-Centric CoW Runtime (`Exp E06`), and Verifiable Agent Architecture

**Suite Index:** [00_PAPER_SUITE_INDEX.md](file:///home/ticket/workspaces/lila/source/paper/suite_v25/00_PAPER_SUITE_INDEX.md)  
**Primary Status Tags:** `Exp E05` `[PROMOTED]` *(env/API gated, kill switch `LILA_ASI_DISABLE_E05=1`)* · `Exp E06` StateTree / WAL / Confidence `[PROMOTED]` · `Exp E06` Margin Gear-Shifter `[NEGATIVE / DISCARDED]` · `tool_prefix` & `cognitive_vm` `[ISOLATED PROTOTYPE]`

---

## 1. Executive Summary

While `ASI v2.4` (`E03 + E04`) solved baseline vocabulary-head bandwidth for unconstrained generation, autonomous desktop agents face three failure modes in small-parameter models (`0.8B`): (i) **structural syntax and hallucination failures** when emitting `<tool_call>` JSON schemas, (ii) **redundant compute** over deterministic JSON boilerplate (`{"name": "`, `", "arguments": {"`, `}}\n</tool_call>`), and (iii) **volatile generation state** that loses KV/DeltaNet progress on `SIGKILL` crashes or lacks zero-copy multi-branch exploration.

This companion paper compiles the complete C11 implementations and empirical audits of **`Rail` (`Exp E05` / `grammar_sparse_head`)**, **`Anchor` (`Exp E06` / `state_centric_c`)**, and supporting prototypes (`tool_prefix`, `cognitive_vm`) integrated atop `ASI v2.4`:
1. **`Exp E05` (Grammar-Aware Sparse `lm_head` + Forced-Token Fast-Forward):** Compiles up to `32` JSON-Schema tools into a character/BPE-trie DFA (`521–560` states) inside C11, shrinking stage-2 `lm_head` evaluation from `248,320` (`K=2,048` Sieve) to a mean of **`11.93` legal rows/call** (`0.142–0.148 ms/call`), while fast-forwarding **`72.90%` (`234/321`)** of tokens without running `lm_head` at all. On real `Qwen3.5-0.8B`, `E05 v2` reaches **`23.261 tok/s` (`42.990 ms/tok`, `5.071x` faster than `llama.cpp` eager GBNF)**, lifts held-out 40-task accuracy to **`85.00%` (`34/40`, `25/25 = 100%` valid JSON)** vs `77.50%` (`31/40`) unconstrained and `llama.cpp` GBNF, and rejects `3/3` mid-call truncations safely.
2. **`Exp E06` (CoW State Tree, Session WAL, & Confidence API):** Implements a 16-slot Copy-on-Write (`16`-token KV pages + O(1) DeltaNet state) fork tree persisted via CRC-64 `ASITREE1` snapshots (`memcmp == 0` branch isolation), an `fsync`-backed WAL passing **`20/20` real `SIGKILL` crash recoveries** (median resume `504.99 ms`, exact tokens + `0x02ff31053e827227` `rng_state`) and **`4/4` torn-write fault injections**, and C confidence telemetry (`logprob`, `margin`, Shannon `entropy`) with `100%` token parity (`2,560/2560`) and `+0.94%` pooled `p10` overhead (`P10`, within `±3%`).
3. **Honest Deprecations & Limits:** Documents the root causes that broke `E05 v1`, the audit deprecation of `E06`'s margin-based Gear-Shifter (superseded theoretically by a `z_cal = 6.0` residual certificate at `0.92%` fallback), and `E05`'s current `32`-tool / `128`-byte-string schema bounds.

---

## 2. `Exp E05`: Grammar-Aware Sparse `lm_head` & Forced-Token Fast-Forward `[PROMOTED]`

### 2.1 C11 DFA & Pure-C11 BPE Trie Architecture
Defined in [asi_grammar_sparse.h](file:///home/ticket/workspaces/lila/source/engine/asi/asi_grammar_sparse.h) and wired through [e05_bridge.c](file:///home/ticket/workspaces/lila/source/engine/asi/e05_bridge.c), `E05` avoids external Rust dependencies (`llguidance`, `~2–4 MB`) and upstream GBNF per-token logit scanning (`100.375 ms/tok` sampler overhead observed in `llama_gbnf_eager`) by compiling JSON-Schema tool signatures (`name`, typed args: `ASI_ARG_STRING`, `ASI_ARG_INT`, `ASI_ARG_NUMBER`, `ASI_ARG_BOOL`, `ASI_ARG_ENUM` up to 16 values, `ASI_GRAMMAR_MAX_TOOLS = 32u`) directly into a compact integer DFA in pure C11:
- **Zero-Python Tokenizer Extraction:** Parses `ASI_SEC_TOKENIZER` JSON inside C11 (`test_grammar_sparse_head_asan.log`: GPT-2 BPE byte decoding + special token extraction, fixing `<tool_call>` `248058` and `</think>` `248069`).
- **Dual Optimization Inside One Trigger:** When unconstrained, normal `1bit1024` Sieve runs (`100%` unchanged non-tool chat speed). Upon emitting `<tool_call>` (or explicit trigger), `E05` engages two mechanisms:
  1. **Forced-Token Fast-Forward:** Whenever the DFA path has a single deterministic character sequence (e.g., `"\n{\"name\": \""`, `"\", \"arguments\": {\""`, fixed property keys, `"}}\n</tool_call>"`), C11 greedily extracts BPE tokens along the unique path and feeds them through DeltaNet+KV directly, **skipping `lm_head` completely**.
  2. **Grammar-Sparse `lm_head` (`exact` bit-parity):** At genuine choice points (tool name, string/int/bool argument values), `E05` computes bitmasks of valid vocabulary IDs from the DFA state and evaluates quantized dot products **only over those legal rows**, masking illegal rows to `-inf`. Unit/ASan verification ([test_grammar_sparse_head_asan.log](file:///home/ticket/workspaces/lila/source/engine/experiments/grammar_sparse_head/build/test_grammar_sparse_head_asan.log)) proves **`0.0` `max_abs_diff`** against full `Q6_K` (`fp32_ref=0` and `1`), masking `4087/4087` illegal rows, and `50/50` (`100%`) schema-valid JSON under extreme adversarial hidden states (`+100.0` logit spikes on `unregistered_evil_tool` / `}}}`, `987/1340 = 73.7%` fast-forwarded).

### 2.2 Speedup Comparison vs. Unconstrained ASI & `llama.cpp` GBNF

Table 1 reports head-to-head Broadwell `2T` benchmarks across the 10 real Qwen3.5-0.8B tool-call prompts ([05_e05_vs_llama_gbnf_v2.json](file:///home/ticket/workspaces/lila/source/paper/audit_bundle_2026-11-20/05_e05_vs_llama_gbnf_v2.json) and standalone C harness [bench_qwen35_toolcall_audit.json](file:///home/ticket/workspaces/lila/source/engine/experiments/grammar_sparse_head/build/bench_qwen35_toolcall_audit.json)).

| Benchmark Arm (`Qwen3.5-0.8B`, `2T`) | Valid Calls | Total Tokens | Fast-Forward / Fallback | Decode ms/tok (`tok/s`) | Speedup (`E05` / Arm) | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`E05` (`05_e05_vs_llama_gbnf_v2`)** | **`10/10`** | `321` | **`72.90%` (`234/321`)** | **`42.990` (`23.261 tok/s`)** | `1.000x` | Amortized `lm_head = 1.0722 ms/tok`; `11.93` legal rows (`0.142 ms/call`) |
| `unconstrained_asi_sieve` (`v2`) | `5/10` | `424` | `0%` | `87.979` (`11.366 tok/s`) | **`2.046x` / tok** (`2.703x` wall) | Fails 5 calls (hallucinates signature args inside `"name"`) |
| `llama_gbnf_eager` | `10/10` | `321` | `0%` | `217.988` (`4.587 tok/s`) | **`5.071x`** | Exact text match `10/10`; sampler overhead **`100.375 ms/tok`** |
| `llama_gbnf_sample_first` | `10/10` | `321` | `3.115%` (`10/321`) | `358.859` (`2.787 tok/s`) | **`8.347x`** | Exact text match `10/10`; decode bottleneck `351.09 ms/tok` |
| `llama_no_grammar` | `5/10` | `351` | `0%` | `473.694` (`2.111 tok/s`) | **`11.019x`** | Verbose preamble/errors |
| `E05` (`bench_qwen35_toolcall_audit`) | **`10/10`** | `321` | **`72.90%`** | **`31.955` (`31.29 tok/s`)** | **`2.481x` wall** (`2.240x` v1) | Amortized `lm_head = 0.9066 ms/tok` vs `6.205 ms/tok` unc (`60.019 ms/tok`) |

### 2.3 Failure Archaeology (`E05 v1 -> E05 v2`) & Held-Out 40-Task Evaluation

An earlier 36-task semantic integration test (`E05 v1`) exhibited severe accuracy regressions despite 100% JSON syntax validity (`e05_e06_side_research.md`). Systematic audit identified five root causes unrelated to sparse masking itself:
1. **Prompt–Harness Mismatch:** `HarnessExecutor` exposed only `7/19` tools cleanly without OIA permissions while `E05` compiled all `19` (`12/21` disabled/approval mismatches).
2. **Unbounded `<think>` Loops:** Setting `max_tokens=96` without capping reasoning consumed the budget before tool invocation.
3. **Host Tokenizer Special-Token Split:** `AsiBpeTokenizer` split `<tool_call>` into `[27, 13766, 62, 6450, 29]` and `</think>` into `[510, 26003, 29]` instead of single IDs `248058` and `248069`, fixed and verified in `05_e05_36tasks_unified_summary.json` (`c_greedy == real_qwen_bpe` exact match on all literal prefixes).
4. **Prompt Few-Shot Copying & Multi-Turn Limit:** Models copied `"lila.py"` from prompt examples, and single-call DFA locked multi-tool calls.

After fixing prompt consistency, tokenizer IDs, and DFA multi-call state (`E05 v2`), quality improved cleanly on **both** dev (`36` tasks) and fresh **held-out (`40` tasks)** benchmarks (Table 2).

| Suite & Arm (`665`-token prompt, `Q4_K_M`, `2T`) | Overall Strict Pass | Tool Tasks: Valid JSON | Correct Tool Name | Correct Args | Safe `max_tokens` Truncation |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Dev 36 Unconstrained Sieve** ([05_e05_36tasks_unified](file:///home/ticket/workspaces/lila/source/paper/audit_bundle_2026-11-20/05_e05_36tasks_unified_summary.json)) | `27/36` (`75.00%`) | `19/21` (`90.48%`) | `18/21` (`85.71%`) | `15/21` (`71.43%`) | — |
| **Dev 36 Triggered `E05 v2`** | **`31/36` (`86.11%`)** | **`21/21` (`100.0%`)** | **`20/21` (`95.24%`)** | **`19/21` (`90.48%`)** | **`3/3`** (`partial_tool_executed = false`) |
| **Held-Out 40 Unconstrained ASI** ([08_heldout_40tasks](file:///home/ticket/workspaces/lila/source/paper/audit_bundle_2026-11-20/08_heldout_40tasks_summary.json)) | `31/40` (`77.50%`) | `24/25` (`96.00%`) | `23/25` (`92.00%`) | `21/25` (`84.00%`) | — |
| **Held-Out 40 `llama.cpp` GBNF** | `31/40` (`77.50%`) | `24/25` (`96.00%`) | `22/25` (`88.00%`) | `22/25` (`88.00%`) | — |
| **Held-Out 40 Triggered `E05 v2`** | **`34/40` (`85.00%`, CI `[70.9%, 92.9%]`)** | **`25/25` (`100.0%`, CI `[86.7%, 100%]`)** | **`24/25` (`96.00%`)** | **`24/25` (`96.00%`, `100%` given name)** | No-tool false positive identical (`5/15 = 33.33%`) |

*(Open Engineering Debt Noted in `RESEARCH_BACKLOG_SAVED.md`: `ASI_GRAMMAR_MAX_TOOLS = 32` is below the `48` active host tools in `ToolRegistry`; `asi_backend.py:719,765` calls non-existent `reg.list_tools()` and hardcodes `n_enum_values=0`; `compile_string_arg()` disallows `"`, `\`, empty `""`, and length `>128` bytes.)*

---

## 3. `Exp E06`: Forkable CoW State Tree, Session WAL & Confidence API

### 3.1 16-Slot CoW `ASITREE1` State Tree `[PROMOTED]`
Implemented in [asi_state_centric.h](file:///home/ticket/workspaces/lila/source/engine/asi/asi_state_centric.h) (`asi_state_centric.c`), `E06` partitions the 6 Full-Attention KV layers of `Qwen3.5-0.8B` into fixed `16`-token Copy-on-Write (CoW) pages (`~192 KiB` per 16 dirty KV tokens across 6 layers) alongside compact O(1) DeltaNet recurrent snapshots (`19.27 MiB` per active branch) up to `16` concurrent branch slots:
- **Zero Cross-Branch Pollution ([test_state_centric_asan.log](file:///home/ticket/workspaces/lila/source/engine/experiments/state_centric_c/build/test_state_centric_asan.log)):** Branch A writes to physical CoW pages (`live_slots=2, phys=18, logical=24, shared=6, reuses=6`), restores parent, forks Branch B, and verifies `memcmp == 0` for cleanDeltaNet + shared KV pages while blocking `ABANDONED` branch commits.
- **Tamper-Proof `ASITREE1` Persistence:** `ASITREE1` (`160`-byte header + payload CRC-64) saves and restores bit-identically and rejects any 1-bit header/payload flip or mismatched cartridge/session key under ASan+UBSan+LSan.

### 3.2 `fsync` Session WAL Crash Recovery (`20/20` SIGKILL & `4/4` Torn Writes) `[PROMOTED]`
During generation, `E06` appends `{checkpoint_id, token_ids, rng_state, phase, tool_journal}` records protected by per-line CRC32 to an `fsync`-flushed write-ahead log paired with atomic `tmp -> fsync -> rename` `ASITREE1` checkpoints:
- **`20/20` Real `SIGKILL` (`kill -9`) Recoveries ([07_integrated_sigkill_20runs.json](file:///home/ticket/workspaces/lila/source/paper/audit_bundle_2026-11-20/07_integrated_sigkill_20runs.json)):** Across 20 live `signal 9` terminations mid-generation on real `Qwen3.5-0.8B`, **`20/20` recovered exact post-crash tokens and identical `rng_state = 0x02ff31053e827227`** in **`203.05–1729.41 ms`** (median **`504.99 ms`**).
- **`4/4` Torn-Write Fault Injections ([07_integrated_torn_write_fault_injection.json](file:///home/ticket/workspaces/lila/source/paper/audit_bundle_2026-11-20/07_integrated_torn_write_fault_injection.json)):** Injecting a truncated final WAL line (`de37f852|T|13|1|3a8`), corrupted tail CRC (`f137f852...`), partial garbage tail (`deadbeef|T|999|1|partial_torn`), and truncated record + `40`-byte orphan `ckpt_orphan.tmp` achieved **`4/4` exact recovery** (`32/32` tokens + `rng_exact`, `757.5–944.3 ms`).

### 3.3 Confidence API (`lila_asi_sample_ex`) & `P10` Overhead Gate `[PROMOTED]`
`lila_asi_sample_ex` exposes per-step `top1 - top2` `margin`, `logprob`, and Shannon `entropy` alongside rewind bit-exactness (`5/5` `memcmp == 0`). Under the `P10` per-token equivalence audit (`20` blocks $\times 128 = 2,560$ tokens/arm, [07_integrated_p10_e05_disabled.json](file:///home/ticket/workspaces/lila/source/paper/audit_bundle_2026-11-20/07_integrated_p10_e05_disabled.json) & [07_integrated_p10_overhead.json](file:///home/ticket/workspaces/lila/source/paper/audit_bundle_2026-11-20/07_integrated_p10_overhead.json)):
- **Token Parity:** **`2,560 / 2,560` (`100%`)** exact token IDs across both arms.
- **Pooled `p10` Overhead:** **`+0.940%`** (`43.130 -> 43.535 ms`, `CI [-0.284%, +2.840%]` within `±3%`) when `E05` is disabled (`lila_service` max CPU `0.249%`), and **`+1.252%`** (`42.535 -> 43.067 ms`, `CI [-0.328%, +2.707%]`) when enabled. *(Caveat: paired-block cluster bootstrap CIs widened to `[-2.47%, +5.65%]` / `[-3.00%, +5.24%]` across blocks; see Index Section 4.6.)*

### 3.4 Audit Deprecation of Margin-Based Gear-Shifter & Calibrated Residual Theory `[NEGATIVE / DISCARDED]` -> `[THEORY]`
In [06_e06_gear_shifter_real_sieve.json](file:///home/ticket/workspaces/lila/source/paper/audit_bundle_2026-11-20/06_e06_gear_shifter_real_sieve.json), sweeping `adaptive_margin` on `1bit1024` showed `margin = 0.691` recovered both real 5,062-position misses (`sp8` `margin=0.68138 -> 5066`, `ar296` `margin=0.40988 -> 220`), raising `217`-step fallback rate to **`27.65%` (`60/217`)** (`margin = 1.50` recovered `8/8` on weak `1bit512`). However, [asi_state_centric.h](file:///home/ticket/workspaces/lila/source/engine/asi/asi_state_centric.h#L11) explicitly records *"The earlier margin-based Adaptive Gear-Shifter was dropped after audit"*, because margin triggering is blind to rows missing from Stage 1 and wastes `~28–45%` exact fallbacks. In [e05_e06_side_research.md](file:///home/ticket/workspaces/lila/source/paper/research/e05_e06_side_research.md#L64-L99), mathematical analysis demonstrates that sorting $K$ survivors fails when residual orthogonal mass pushes a miss above top-1: by recording zero extra bytes per row and bounding $|r_v(x)| \le z_{\text{cal}} \sqrt{\max(0, \sigma_v^2 \|x\|^2 - \hat{s}_v^2)}$, a threshold of **`z_cal = 6.0` achieves `0.92%` theoretical fallback** (`30x` lower than margin `0.691`), remaining `[THEORY / TOY VERIFIED]` until implemented in C11.

---

## 4. Supporting Context: `tool_prefix` & `cognitive_vm` `[ISOLATED PROTOTYPE]`

1. **`tool_prefix` (`06_lazy_vs_full_tools_36tasks_v2.json` & `APP_PATH_REVIEW.md`):** Early `v1` lazy tool indexing regressed (`41.67%` vs `55.56%`). Aligning the prompt in `v2` (`36` tasks) cut static prefix tokens by **`49.6%` (`1,113 -> 561`)**, cut `warm_prefix_s` from **`28.88 s -> 12.38 s`**, and lifted strict accuracy from **`58.33%` (`21/36`) to `66.67%` (`24/36`)** (`69.44%` tool name) — even though `load_tools_invocations` remained `0` (`tool_prefix/APP_PATH_REVIEW.md` also flagged streaming UTF-8 replacement hazards and hidden `<think>` time vs `t1_ttft`).
2. **`cognitive_vm` (`cognitive_vm/README.md`, `adaptive_controller.py`):** Prototyped the Python pre-C11 reference for `ASITREE1`, DFA (`66.5%`–`82.4%` fast-forward), and **Verifiable Execution Receipts (`.asireceipt.json`)** sealing 8 deterministic hashes (`cartridge`, `engine`, `numerics_version`, `prompt_ids`, `grammar`, `seed`, `tool_observations`, `output_ids`), passing `8/8` synthetic tests in `<1 s`.
