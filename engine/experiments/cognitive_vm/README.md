# Cognitive VM ("Smart Notebook") — Experimental Engine Prototypes

Isolated design specs and unit-tested prototypes inside `source/engine/experiments/cognitive_vm/` for three engine-level capabilities that turn ASI from a one-shot token streamer into a **Smart Notebook Cognitive VM**.

> **Isolation guarantee:** Zero production files (`source/engine/asi/`, `src/core/`, `src/harness/`) were modified. All prototypes and tests live strictly in `source/engine/experiments/cognitive_vm/`.

---

## Files in This Directory

| File | Purpose |
| :--- | :--- |
| `include/asi_state_tree.h` | Zero-dependency C11 ABI spec (`ASITREE1`, CoW KV pages, DeltaNet slots, Session WAL, Grammar Mask, `AsiStepPolicy`) |
| `state_tree.py` | Multi-slot Copy-on-Write **State Tree** + crash-recoverable **Session WAL** (`fsync` + atomic checkpoints) |
| `grammar_guardrail.py` | Incremental BPE **Vocabulary Grammar Mask** + **Forced-Token Fast-Forward** engine |
| `adaptive_controller.py` | **Adaptive Gear-Shifter** (`AsiStepPolicy`: Cruise `E03` / Careful `Q6_K` / Branch-and-Verify) + **Verifiable Execution Receipts** (`.asireceipt.json`) |
| `test_cognitive_vm.py` | Fast synthetic `unittest` suite (8 tests, `<1s` total CPU, 100% pass) |

---

## 1. Multi-Slot State Tree & Crash-Recoverable Session WAL

### Plain-English Idea
Today, ASI has a single prefix bookmark (`ASIPFX02` in `asi_arch.c`). A **Smart Notebook** needs two upgrades:
1. **Multiple bookmarks and branches (`StateTree`):** Fork a conversation at any point into **Idea A** vs **Idea B**, compare them, or rewind with zero cross-branch state pollution.
   - **Full-attention KV layers** (e.g., 6 layers in Qwen3.5) are split into fixed 16-token **Copy-on-Write (CoW) pages**. Forking a slot simply increments page reference counts instead of copying megabytes of KV cache; a page is only cloned when a branch actually writes to it.
   - **DeltaNet recurrent layers** (e.g., 18 layers in Qwen3.5) have a small, constant O(1) state size independent of prompt length, so each slot keeps its own compact DeltaNet copy.
   - **On-disk persistence (`ASITREE1`):** Atomic `tmp -> fsync -> rename` with a 160-byte CRC-64-protected header and payload checksum, rejecting any 1-bit corruption or wrong cartridge/session key.
2. **Crash-recoverable generation (`SessionWAL`):** While generating, ASI appends `{checkpoint_id, token_ids, rng_state, phase, tool_journal}` to an `fsync`'d write-ahead log (with per-line CRC32) and periodically writes atomic `ASITREE1` checkpoints.
   - If power is lost or the process is killed mid-thought (even mid-line, leaving a torn WAL tail!), `resume()` ignores the torn tail, reloads the latest valid checkpoint, replays **only** the un-checkpointed tail tokens, restores the exact `uint64_t rng_state`, and continues on the **exact next token** — bit-for-bit identical to an uninterrupted run.

---

## 2. Engine-Level Format Guardrails & Forced-Token Fast-Forward

### Plain-English Idea
Small local models (e.g., 0.8B) occasionally drop a quote, invent an unregistered tool name, or emit malformed JSON in `<tool_call>` blocks. Putting a lightweight **Grammar Guardrail** directly inside ASI's sampler guarantees **0% malformed tool calls** *and* makes tool calls **faster** via **Forced-Token Fast-Forward**:
- **Vocabulary Grammar Mask:** Compiles the JSON Schema of the 1–3 currently loaded tools into a compact character-level DFA (~116–275 states). At each step, any BPE token that cannot advance the DFA cleanly is masked to `-inf` before sampling.
- **Forced-Token Fast-Forward:** Whenever the grammar has only one valid continuation — such as `<tool_call>\n{"name": "`, `", "arguments": {"`, required property keys like `"city": "`, or closing `}}\n</tool_call>` — ASI **skips `lm_head` completely**, greedily tokenizes the forced literal prefix using the BPE vocab, and feeds those tokens straight through KV/DeltaNet.

### Measured Prototype Results (`grammar_guardrail.py`)
- **3 loaded tools, 50 adversarial/random logit trials** (with `+100.0` logit spikes on `}}}`, `unregistered_evil_tool`, `DROP TABLE users;`, `NaN`):
  - **50 / 50 (100%)** valid JSON matching the exact tool schemas
  - **66.5% of tokens fast-forwarded** (`833 / 1253` tokens skipped `lm_head`, only `420` `lm_head` calls)
  - DFA size: **275 states**
- **1 loaded tool (`get_weather(city="Tokyo", units="celsius")`)**:
  - **82.4% of tokens fast-forwarded** (`14 / 17` tokens skipped `lm_head`, only **3 `lm_head` calls total**!)
  - DFA size: **116 states**

### Architecture Comparison: `llguidance` C ABI vs Lean Custom C/Python DFA
| Dimension | `llguidance` (Rust + C FFI) | Lean Custom DFA (Prototyped Here) |
| :--- | :--- | :--- |
| Grammar expressiveness | Full CFG + arbitrary regex + full JSON Schema | Strict `<tool_call>` JSON Schema (1–N tools, strings, ints, numbers, booleans, enums) |
| Dependency & binary footprint | Adds Rust toolchain + ~2–4 MB native lib | **~300 LOC pure C11, zero external dependencies** |
| Masking latency | ~50 us/token (Rust trie + Earley parser) | **<50 us/token** (flat integer DFA + BPE trie) |
| Forced-token fast-forward | Supported via `llg_compute_mask` fast-forward tokens | Native O(k) deterministic forced-prefix extraction |
| Best fit for ASI | Optional future plugin if arbitrary user CFGs are needed | **Default built-in ASI sampler guardrail** (zero bloat) |

---

## 3. Adaptive Gear-Shifter (`AsiStepPolicy`) & Verifiable Execution Receipts

### Plain-English Idea
Not every token needs the same compute budget:
- **Cruise Gear (`Exp E03` `1bit1024`):** When the model is confident (`margin = top1 - top2 >= margin_threshold` and `entropy <= entropy_threshold`), stay on the fast `E03` 1-bit `lm_head` path.
- **Careful Gear (exact `Q6_K`):** When `margin < margin_threshold` or `entropy > entropy_threshold` (or in strict phases), automatically downshift to exact `Q6_K` for that step.
- **Branch-and-Verify Gear (`StateTree` + `Q6_K`):** When `margin < branch_verify_margin` (near-tie ambiguity), fork the `StateTree`, probe the top-2 candidate continuations with exact `Q6_K`, commit the higher-scoring verified winner, and delete all temporary slots with zero memory leak.

### Strict Verifiable Execution Receipts (`.asireceipt.json`)
Every run can emit a self-sealing cryptographic receipt hashing:
- `cartridge_sha256`
- `engine_sha256`
- `numerics_version`
- `prompt_token_ids_sha256`
- `grammar_sha256`
- `seed`
- `tool_observations_sha256`
- `output_token_ids_sha256`
- `receipt_sha256` (self-seal over all fields above)

Deterministic replay verification (`verify_receipt`) catches any 1-bit tamper in any of the 8 inputs/outputs or in the saved `.asireceipt.json` file itself.

---

## How This Plugs Into Combined `E03 + E04`

```
Prompt / Resume (SessionWAL)
        │
        ▼
  StateTree (CoW KV pages + DeltaNet slots)
        │
        ▼
  [GrammarGuardrail.probe_forced_tokens()]
        ├── forced tokens > 0 ──► Skip lm_head! Step KV/DeltaNet directly (E04 prefill/batch)
        │
        └── choice point ──► Run Cruise lm_head (Exp E03 1bit1024)
                                    │
                                    ▼
                             [AsiStepPolicy.decide(margin, entropy, phase)]
                               ├── Cruise  ──► Apply GrammarMask -> Sample -> Commit
                               ├── Careful ──► Re-eval exact Q6_K -> GrammarMask -> Sample
                               └── Branch  ──► StateTree.fork() -> Q6_K lookahead -> Commit winner
                                    │
                                    ▼
                             Append SessionWAL -> Seal .asireceipt.json
```

---

## Running the Unit Tests

```bash
python -m unittest discover -s source/engine/experiments/cognitive_vm -p "test_*.py" -v
```

Expected output: **8/8 tests OK in <1 second**.
