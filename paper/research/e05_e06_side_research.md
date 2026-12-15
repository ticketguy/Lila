# Exp E05 & Exp E06 Side Research Briefs (2026-11-20)

> Produced by read-only Side Researcher (`640ae7e2-2b79-4b87-aa0c-b69df9f8d1`) inspecting `Qwen3.5-0.8B` (`/tmp/qwen35_0.8b.asi`), `05_e05_36tasks.csv`, `06_lazy_vs_full_tools_36tasks.csv`, `src/harness/executor.py`, `src/harness/system_tools.py`, `src/harness/permissions.py`, `src/core/personality.py`, `src/core/asi_backend.py`, `asi_grammar_sparse.c`, `lila_lm_head_candidate.c`, and `03_e03_quality_5000pos_misses.csv`.

---

# Brief 1: Exp E05 Side Research (`Qwen3.5-0.8B` Tool Use & Grammar-Sparse `lm_head`)

## 1. Root-Cause Failure Taxonomy (`05_e05_36tasks.csv` & `06_lazy_vs_full_tools_36tasks.csv`)

1. **Prompt-Schema & Permission Contradiction (`12/21` tool tasks in v1 E05 / Item 6):**
   - `HarnessExecutor._classify_callable_tools` (`src/harness/executor.py:649-672`) omits `disabled` tools (`memory_store`, `memory_recall`, `memory_list` per `src/harness/permissions.py:279-281`) and moves `approval` tools without an owner approval service (`file_write`, `file_append`, `file_delete`, `schedule_add`, `web_fetch`, `http_request` per `permissions.py:251-264`, plus `web_search` registered at `src/harness/extended_tools.py:696` defaulting to `("high", "approval")` via `policy_for` at `permissions.py:285-287`) into `unavailable`.
   - `get_tool_prompt` (`executor.py:697-705`) strips all argument schemas from `unavailable`, lists only bare `- {tool.name}`, and explicitly instructs `"Valid callable tool names (ONLY use an exact name from this list): current_time, dns_lookup, file_list, file_read, ping, schedule_list, self_log, self_status, usb_list, wifi_scan"` (reinforced by `src/core/personality.py:101`).
   - Yet v1 `eval_e05_36tasks.py:216-238` and `06_eval_lazy_tool_tasks.py` graded `12/21` tasks (`approval_or_unregistered_12` in `05_e05_36tasks_summary.json:63-75`) expecting those hidden/forbidden tools, and `eval_e05_36tasks.py:232,235` used different argument names than `src/harness/system_tools.py:531-554` (`memory_store(content)` vs `(namespace, key, content)`; `schedule_add(title, time)` vs `(event, time_str)`). Under `forced_e05`, because `memory_*` was absent from the system prompt, **4/4** memory-related tasks (`single_06`, `single_07`, `single_08`, `multi_06`) obeyed the callable list and fell back to `file_read(path="lila.py")`.
   - Additionally, `_describe_tool_group` (`executor.py:787`) formats `[filesystem] file_list`, causing `0.8B` in `Item 6 full` `single_02_file_list` to hallucinate `"name": "filesystem"` (`06_lazy_vs_full_tools_36tasks.csv:13`). And `Item 6 lazy` (`get_compact_tool_index`, `executor.py:724-740`) omitted both `unavailable` and `disabled` tools, removed argument schemas and `<tool_call>` JSON fields, and asked zero-shot for custom `<load_tools>...</load_tools>` tags -> `0` invocations (`0/21` tool pass, `19/21` stuck in `<think>`).

2. **Unbounded `<think>` Exhausting `max_tokens=96` (dominant failure in triggered mode):**
   - **`triggered_e05` (`05_e05_36tasks.csv`)**: **11/21 (`52.4%`)** tool tasks (`single_06..08`, `single_10..12`, `multi_01`, `multi_03`, `multi_04`, `multi_06`, `edge_05`) + **10/15** `no_tool` tasks exhausted 96 tokens before emitting `</think>` (`grammar_engaged=0`); `single_14_self_status` entered `<tool_call>` at step 87 so `rem=9` truncated (`invalid_tool_call`); `chat_01` false-triggered `self_log` at step 82 (`forced_tokens=14`, truncated at 96).
   - **`Item 6` (`06_lazy_vs_full_tools_36tasks.csv`)**: `full` had **10/21** tool tasks stuck in `<think>` + **3/21** late truncations (`single_13`, `single_14`, `multi_02`, `has_invalid_call=1`) + **9/15** `no_tool` unclosed `<think>`; `lazy` had **19/21** tool tasks stuck in `<think>` + **1/21** late truncation (`single_14`) + **12/15** `no_tool` unclosed `<think>`.
   - Paradoxically `personality.py:96` instructs `"never expose private internal reasoning or <think> tags"` without actually prefilling/clamping `<think>`, while `force_empty_think=True` (`forced_e05`) jumped `valid_json_syntax` `42.86% -> 100.0%`, `semantic_pass` `19.05% -> 38.1%`, and cut median latency `5.595 s -> 1.529 s`.

3. **Tokenizer Mismatches Across Both Pipelines (directly verified on `ASI_SEC_TOKENIZER`):**
   - **`AsiBpeTokenizer` (`src/core/asi_backend.py:282`)**: `self._special_tokens` ONLY handles `("<|im_start|>", "<|im_end|>", "<|endoftext|>")`, omitting XML special tokens present in `/tmp/qwen35_0.8b.asi` (`248058="<tool_call>"`, `248059="</tool_call>"`, `248066/248067="<tool_response>"/"</tool_response>"`, `248068/248069="<think>"/"</think>"`). Hence `Item 6` v1 encoded `"<tool_call>"` as 5 tokens `[27, 13766, 62, 6450, 29]` (`['<','tool','_','call','>']`) and `"<think>"` as 3 tokens `[27, 26003, 29]`, misaligning prompts vs generated special token IDs.
   - **`asi_grammar_vocab_greedy_encode` (`asi_grammar_sparse.c:890`) & `asi_grammar_collect_forced_run` (`asi_grammar_sparse.c:1167`)**: greedy longest-match ignores GPT-2 `_PRE_RE` pre-tokenization and `bpe_ranks`. Directly probing `<tool_call>\n{"name": "file_read", "arguments": {"path": "notes.txt"}}\n</tool_call>` showed greedy produces `[..., 1152, 6241, 487, ...]` (`file`+`_read`+`",`) and `[17742, 3778, 29958]` (`notes`+`.txt`+`"}}\n`), whereas ranked `AsiBpeTokenizer` produces `[1152, 62, 851, 487]` and `[17742, 13, 8324, 29958]`. This off-distribution boundary also explains `05_e05_vs_llama_gbnf.json:260-291` Prompts 9 & 10 having `e05_tokens=34, 33` vs `llama_gbnf_tokens=33, 32` despite identical decoded text (`e05_text_eq_llama_gbnf=1`).
   - **Truncation-state bug (`eval_e05_36tasks.py:483-491`)**: `asi_grammar_collect_forced_run` advances `grammar->state` across all `n_forced` tokens (`asi_grammar_sparse.c:1177,1204`) before Python caps `take = min(n_forced, rem)`. On `single_14_self_status` (`05_e05_36tasks.csv:25`, `gen_tokens=96, forced_tokens=9`), `grammar_complete` reported `1` even though the forced closing XML was truncated (`valid_json_syntax=0`).

4. **Example Copying (`"lila.py"`) & Prior Attractors (`self_log` / `file_read`) + Grading Drift:**
   - `executor.py:708` puts concrete `{"name": "file_read", "arguments": {"path": "lila.py"}}` in the prompt. Models copied `"lila.py"` into **6/21** `forced_e05` calls, **2/21** `triggered_e05` calls, and **5** `Item 6 full` rows. Note v1 `06_eval_lazy_tool_tasks.py:217` graded tool-name only, counting `3` corrupted-arg `Item 6 full` calls as passes; genuine semantic passes in v1 `Item 6 full` were only **2/21 (`9.52%`)**.
   - Without CoT (`forced_e05`), **`self_log` absorbed 6/21 wrong commits** (`single_13`, `multi_01`, `multi_03..05`, `edge_05`) because its free-form `message` string lets `0.8B` write answer text inside JSON instead of picking a zero-arg sensor tool (`current_time`, `self_status`, `schedule_list`).

5. **Single-Call DFA Preventing Multi-Tool Continuation (`0/6` across all modes):**
   - `compile_tool_schemas` (`asi_grammar_sparse.c:725-797`) merges all tool exits directly into one terminal `final_accept` after `}}\n</tool_call>`, and v1 `eval_e05_36tasks.py:463-464` halted immediately at `asi_grammar_is_complete(grammar)`, so `multi_01..06` got `0/6` in every mode. Also `compile_tool_schemas:753-767` forces fixed argument order with zero optional args.

## 2. Making Grammar-Aware Sparse `lm_head` Improve Semantic Accuracy on `0.8B`

- **Two-stage tool-name routing + calibrated abstain gate:** Do not cold-force `<tool_call>\n{"name": "` when a tool call isn't guaranteed, and remove `self_log` from default user-facing schemas unless explicitly logging. Use a lightweight Stage-1 sparse `Q6_K` decision over `{no_tool_token | callable tool names}` (or force `<tool_call>\n{"name": "` only after `0.8B` completes a short `</think>` or calibrated `logsumexp(tool_names) - logit(<|im_end|>)` threshold), avoiding blind forced commits onto `file_read`/`self_log`.
- **Token-aligned BPE forced runs + DFA fixes:**
  1. Populate `AsiBpeTokenizer._special_tokens` (`asi_backend.py:282`) from all `token_type != 1` special entries in `ASI_SEC_TOKENIZER`.
  2. Replace greedy substring splitting in `asi_grammar_collect_forced_run` (`asi_grammar_sparse.c:1167`) & `asi_grammar_vocab_greedy_encode` (`890`) with ranked GPT-2 BPE merges (precomputing exact canonical token IDs for each forced key/prefix string inside `compile_tool_schemas`), and pass `rem_budget` into `asi_grammar_collect_forced_run` so `grammar->state` never over-advances past `max_tokens`.
  3. Extend `compile_tool_schemas` (`asi_grammar_sparse.c:753-767`) for optional arguments (`subset/skip` edges) and multi-call transitions (`final_accept` -> `<|im_end|>` or `\n<tool_call>` with max-calls bound), plus graceful early stopping when `<|im_end|>` follows `</tool_call>`.
- **Eliminate Case-3 blind spots (`asi_grammar_lm_head_forward_q6k:1545-1565`):** When `n_legal > 2048` (e.g., string-arg tokens), E05 runs *unconstrained* `1bit1024` Stage-1 over all `248,320` rows and masks afterwards (with a fallback of only `min(n_legal, 256)` rows on 0 overlap). Maintain a compact `uint32_t legal_bits[ceil(V/32)]` (`~31 KB`) from `get_legal_ids` to filter inside Stage-1 so heap slots are never wasted on illegal tokens.
- **Prompt & `<think>` budget hygiene:** Replace `"lila.py"` (`executor.py:708`) with abstract/varied placeholder examples; drop `[category]` brackets if needed or clarify tool names; replace custom `<load_tools>` with standard `<tool_call>` `load_tools` tool schema in lazy mode; enforce a capped `<think>` budget so `0.8B` gets bounded disambiguation reasoning without truncating before emitting `<tool_call>`.

## 3. Comparison: E05 vs `llama.cpp` GBNF vs XGrammar / `llguidance`

| Mechanism | `lm_head` DRAM & Math (`V=248,320`, `Q6_K = 208.59 MB`) | Forced / Deterministic Tokens | Grammar Check Timing & Cost (`05_e05_vs_llama_gbnf.json`, `N=10`, 2T) | Expressivity |
|---|---|---|---|---|
| **E05 Sparse + Fast-Forward** | **Bypassed on forced (`0` rows)**; Case-2 runs exact `Q6_K` **only on `legal_ids` (`<=2048` rows, `<0.2 ms`)**; Case-3 falls back to Sieve + mask. | `asi_grammar_collect_forced_run` emits multi-token spans in 1 `lila_asi_eval_batch` call (`234/321 = 72.90%` tokens skipped `lm_head`). | Cached per-DFA-state ASCII first-byte buckets; `31.955 ms/tok`, `0.907 ms/tok` amortized `lm_head` (`5.262x` faster than eager `llama_gbnf`, `10/10` exact text match). | Finite static JSON-Schema `CharDfa` (no recursion/unlimited strings yet). |
| **`llama.cpp` `grammar_first=false` (default sample-first)** & **`grammar_first=true` (`bench_llama_gbnf.cpp:139`)** | **Full `V`-row exact `Q6_K` (`208.59 MB`) on every single token** (both modes). | None in standard path (every literal token still pays full decode + `208.59 MB` `lm_head`). | `grammar_first=false` samples unconstrained first & checks 1 token, running `llama_grammar_apply` over all `V` candidates *only* on rejection; `grammar_first=true` took `168.155 ms/tok` (`decode=91.274`, `sampler=76.877`). | Full pushdown GBNF (recursion, regex, lazy patterns). |
| **XGrammar / `llguidance`** | Designed for **GPU/NPU compute-bound batching**: full `lm_head` runs first, then `uint32[V/32]` (`~31 KB`) mask zeros GPU logits. | `llguidance` `compute_ff_tokens()` & XGrammar jump-forward batch forced tokens (similar to E05 Case 1). | Sub-`100 us` CPU trie / bitmask precomputation (`O(1)` per token on cached masks), **not** wired to skip `Q6_K` `lm_head` rows on CPU without a sparse matvec integration like E05. | Full CFG / PDA + JSON Schema + regex lookahead. |

---

# Brief 2: Exp E06 Sketch-Error-Bound Replacement Signal Design

## 1. Exact `1bit1024` Math & Failure Mode (`lila_lm_head_candidate.c` & `03_e03_quality_5000pos_misses.csv`)

- **Build-time (`lhc_build_tile` `lines 205-229`, `lila_lhc_build_q6k_pool` `290-374`):**
  With `wt[i] = output_norm[i]^2` (`351-355`; on `/tmp/qwen35_0.8b.asi`, `H=1024`, `output_norm` L2 = `139.5439`, range `[0.2227, 6.3125]`), each `Q6_K` row `w_r` (`lm_head = token_embd.weight`) stores 256 4-bit sign nibbles `s_r in {-1,+1}^1024` and FP16 scale `alpha_r = fp16((sum_i wt[i]*|w_r[i]|) / sum_i wt[i])`.
- **Query LUT & Stage-1 score (`lhc_build_query_lut` `493-515`, `lhc_score_tile_avx2` `662-719`):**
  Across `b=0..15` blocks (`16` 4-dim nibbles `g=0..15`), `smax_b = max_g ||x_{b,g}||_1`, `b_scale[b] = smax_b / 127.0f`, `lut[16*b+g][mask] = clamp_i8(round(dot_s(mask, x_{b,g}) / b_scale[b]))`, yielding:
  `S_sketch(r) = alpha_r * sum_{b=0}^{15} b_scale[b] * sum_{g=0}^{15} q_{r,b,g} = alpha_r * <s_r, x_norm> + delta_LUT(r, x_norm)`.
- **Exact error identity:** Defining row weight residual `r_w(r)[i] = w_r[i] - alpha_r * s_r[i]`:
  `S_exact(r) - S_sketch(r) = <r_w(r), x_norm> - delta_LUT(r, x_norm) + delta_Q8(r, x_norm)`,
  where `|delta_LUT(r, x_norm)| <= 8 * alpha_r * sum_{b=0}^{15} b_scale[b]`.
- **Why Stage-2 margin failed (`06_e06_gear_shifter_real_sieve.json`):**
  Only **2/5,062** positions (`03_e03_quality_5000pos_summary.json:11-20`, `99.9605%`) dropped `asi_exact_top1` from Stage-1 `K=2048`:
  - `p04_spanish_prose` pos `8` (`misses.csv:62`): true `#1 = 5066` (`exact=13.880720`, `sketch=3.590249`, `rank=2894`, `diff=+10.290471` vs `cutoff_sketch=3.900898`, only `0.3106` below cutoff) was dropped, leaving `#2 = 87680` (`13.806470`) ahead of `#3 = 6387` (`13.125090`) with **false wide Stage-2 margin `0.68138`** (`exact margin = 0.07425`).
  - `p06_arabic_prose` pos `296` (`misses.csv:139`): true `#1 = 220` (`exact=14.120058`, `sketch=3.414271`, `rank=3049`, `diff=+10.705787` vs `cutoff_sketch=3.757375`, `0.3431` below cutoff) was dropped, leaving `160919` (`13.484474`) ahead of `51686` (`13.074594`) with Stage-2 margin `0.40988` (`exact margin = 0.635584`).
  - Recovering both via Stage-2 margin required `adaptive_margin >= 0.691`, causing **`60/217 = 27.65%`** exact fallbacks (`06_e06_gear_shifter_real_sieve.json:130-144`).
- **Root physical cause verified on `/tmp/qwen35_0.8b.asi`:**
  Across 2,006 sampled rows (`V=248,320`), `alpha` is `[0.00887..0.02451]` (`p50=0.01510`), `||r_w(r)||_2` is `[0.2725..0.6475]` (`p50=0.38214`, `p99=0.47961`, `max=0.64747` on row `220` itself), and `||r_w||_2 / ||w||_2` `p50=0.6122` (~isotropic `sqrt(1 - 2/pi) = 0.6028`). Full-vocab `S_exact - S_sketch` measurements gave:
  - `sp8`: `mean=-1.0890, std=1.6173`, `max=+10.2905` (`true 5066 = 6.36 sigma`), `||x_norm||_2=139.1346`, `sum(b_scale)=3.1823`, peak `x_norm[194]=28.69`.
  - `ar296`: `mean=-0.8940, std=1.6322`, `max=+10.7058` (`true 220 = 6.56 sigma`), `||x_norm||_2=137.6000`, `sum(b_scale)=3.2585`, outlier `x_norm[829]=-49.2` (`35.8%` of `||x_norm||_2`).

## 2. Concrete C-Level Certificate & Expected Fallback Rate

Inside `lila_lhc_build_q6k_pool` (`lila_lm_head_candidate.c:290-374`), compute 3 build-time scalars on `LilaLhcIndex` (**0 extra bytes per row**):
- `res_l2_rms = sqrt( (1/V) * sum_r ||w_r - alpha_r * sign(w_r)||_2^2 )` (`~0.385` weighted RMS)
- `res_l2_max = max_r ||w_r - alpha_r * sign(w_r)||_2` (`>= 0.6475`)
- `alpha_max = max_r fp16_to_fp32(row_scales[r])` (`>= 0.02451`)

Inside `lila_lhc_forward_pool` (`lila_lm_head_candidate.c:1096-1162`):
1. Extend `lhc_merge_thread_heaps` (`lines 622-657`) to also return `float *out_cutoff`: when `c0 == top_k && top_k < index->vocab_size`, `*out_cutoff = h0[0].score` (the exact Stage-1 `K`-th cutoff score; `-FLT_MAX` when `top_k >= V`).
2. After Stage 2, compute `best_finalist_exact_score = max_{k < cand_count} out_logits[ws->cands[k]]`, `x_l2 = sqrtf(sum_{i=0}^{H-1} x_norm[i]^2)`, and `b_scale_sum = sum_{b=0}^{n_blocks-1} ws->luts[0].b_scale[b]`.
3. Evaluate the calibrated residual + LUT error bound (avoiding the uncalibrated Cauchy-Schwarz `res_l2_max * x_l2 ~ 90` which triggers 100% of steps):
```c
float lut_err_max = 8.0f * index->alpha_max * b_scale_sum;
float sigma_wt    = (index->res_l2_rms / sqrtf((float)H)) * x_l2;
float q8_margin   = fp32_ref ? 0.0f : 0.05f;
float eps         = z_cal * sigma_wt + lut_err_max + q8_margin;
int   certified   = (best_finalist_exact_score > cutoff_sketch_score + eps);
```
- **Verification across `sp8`, `ar296`, and all `217` multilingual steps:**
  - `sp8`: `best_finalist=13.806470`, `cutoff=3.900898` -> `GAP = 9.905571` (`GAP / x_l2 = 0.071194`).
  - `ar296`: `best_finalist=13.484474`, `cutoff=3.757375` -> `GAP = 9.727099` (`GAP / x_l2 = 0.070691`).
  - Across all `217` multilingual decode steps: `GAP` spans `[9.1044 .. 27.0030]` (`p5=12.1602`, `p50=17.0022`).
  - **At `z_cal = 6.0` (`eps ~ 10.7-10.9`)**, BOTH misses (`9.9056` and `9.7271`) are flagged (`2/2` recovery), while **fallback rate across all 217 steps drops to `2 / 217 = 0.92%`** (a **`30.0x` reduction** vs `60 / 217 = 27.65%` margin fallback). At `z_cal = 6.3`, fallback is **`3 / 217 = 1.38%`** (`20x` reduction).
- **Recommended escalation action (`!certified`):** Instead of jumping straight to `208.59 MB` full `Q6_K`, run progressive Stage-2 widening (`K=4096` / `8192` secondary heap or evaluating `[2048..4095]`): both real misses sit at `rank=2894` (`sp8`) and `rank=3049` (`ar296`), reading only `+1.72 MB` vs `208.59 MB` on the `~0.92%` flagged tokens.
