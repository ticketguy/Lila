# Next-Gen Harness Notes & Frontier Improvements

Captured design notes comparing Lila's current harness (`source/src/harness/` + `source/src/core/lilacore.py`) against current frontier AI harnesses, plus next-generation environment features that even frontier harnesses still lack.

---

## 1. Immediate Gaps in Lila's Current Harness

Lila's harness is strong on fail-closed authorization, capability manifests, owner-authenticated approvals, and workspace isolation, but falls short on runtime loop & prompt efficiency:

1. **Per-Turn Prompt Bloat** (`executor.py`, `lilacore.py`): All 38 tool schemas are dumped into the system prompt on every message instead of keeping a KV-cached base prefix and loading tool schemas lazily on demand.
2. **Hard 3-Round Ceiling** (`lilacore.py` `range(3)`): Multi-step tasks terminate after 3 tool rounds instead of running an adaptive loop with stall/cycle detection and step budgets.
3. **Unconstrained `<tool_call>` Text Parsing**: Free-form `<tool_call>{...}</tool_call>` parsing is fragile for a `0.8B` model compared to grammar/GBNF-constrained or native tool calling.
4. **No Context Compaction or Output Truncation**: Full tool outputs accumulate in `messages` inside a fixed `4096` `n_ctx`.
5. **Coarse Edit Tools & No Checkpointing**: Relies on `file_read` / `file_write` / `bash` without targeted diff-based edits or instant rollback.
6. **Single-Lock Turn Execution** (`service.py` `_interaction_lock`): Blocks concurrent responsiveness with no mid-turn steering.

---

## 2. Next-Gen Harness Features (Beyond Current Frontier Harnesses)

1. **Structured, Queryable Working Memory (No Amnesia Compaction)**
   - Separate verified facts, modified files, failing checks, and user constraints from the flat scrolling chat log so context compaction never erases critical invariants.

2. **First-Class Semantic / LSP & Dependency-Graph Tools**
   - Provide `references(symbol)`, `type_at(file, line)`, and `impacted_tests(diff)` natively so tracing and refactoring take 1 exact query instead of 10 `grep` + line-range reads.

3. **Speculative Sandboxes & Copy-on-Write Micro-Snapshots**
   - Cheaply snapshot before risky edits, test an approach, and commit or roll back in milliseconds (or race parallel approaches and keep the passing one).

4. **Structured, Diff-First Tool Outputs**
   - Return compact structured summaries by default (e.g., `{passed, failed, first_failure_traceback}` or `{file, line, code, message}`), keeping raw terminal logs behind an on-demand handle.

5. **Mid-Flight Reactive Steering**
   - Allow lightweight user course corrections while an agent loop is active without cancelling and discarding work already completed.

6. **Zero-Bloat Boot + Think-First Lazy Capability Loading**
   - Pre-evaluate and pin the base identity + tiny capability index once at boot (refreshing only when tools change).
   - On each message, the model thinks first (with a bounded `<think>` budget) and loads only the 1–3 relevant tool schemas if a tool is actually needed.

7. **Harness-Enforced Verification Gates**
   - Track dirty files by language/subsystem and enforce or auto-run targeted verification before a turn can claim completion.
