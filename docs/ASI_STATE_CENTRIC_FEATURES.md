# ASI Engine Features & State-Centric Runtime Notes

Captured roadmap for evolving **ASI** from a standard inference runner into a **State-Centric Runtime** tailored for **Lila** (including hybrid models like Qwen3.5's Attention KV + Gated DeltaNet + Conv states).

---

## 1. Immediate Practical Upgrades for Lila (Suggested Order)
*(Skip datacenter-only features like continuous batching, multi-GPU, and disaggregated serving.)*

1. **Grammar-Constrained Decoding (GBNF / JSON Schema)**
   - Enforce valid `<tool_call>` JSON and exact tool names by construction so `0.8B` never emits malformed tool calls.
2. **Forkable Copy-on-Write Sessions**
   - Extend ASI's `.asip` snapshots into a copy-on-write state tree so Lila can branch, test an edit/action alongside `StagedPatchWorkspace`, and roll back cleanly on failure.
3. **Confidence API (Per-Token Logprobs & Entropy)**
   - Expose live token uncertainty so `ModelRouter` knows when `0.8B` is guessing and can pause early, escalate to a stronger model (preserving `ContextEngineeringStore` state), or ask the user.
4. **Grammar-Aware Sparse `lm_head`**
   - When the active grammar permits only a small set of valid tokens (tool names, JSON keys), compute only those rows of the 248K-row output matrix instead of the full projection.
5. **Direct Tool-Result Injection & Deterministic Cancel/Steer**
   - Inject tool results without re-evaluating full prompt history; support instant cancellation and steady CPU latency.

---

## 2. Five Research Directions for a State-Centric ASI Runtime

1. **Architecture-Defined State Contracts (Foundation)**
   - Replace Transformer-centric KV assumptions with formal per-component state-transition contracts: what state a layer owns (Attention KV, Gated DeltaNet matrices, conv history, MoE routing), how it updates per token, and its fork/rollback/serialization/numerical guarantees.
2. **Provenance-Carrying Inference State**
   - Tag persistent state tensors with lineage (contributing tokens, branch ID, model config, parent state version, committed vs. abandoned status) so rolled-back branches cannot leak into committed reasoning across any state type.
3. **Error-Budgeted State Precision**
   - Make numerical precision a runtime resource: observe state components, estimate quantization error and downstream logit impact, compress insensitive KV/activations aggressively, protect sensitive recurrent matrices, and refine/recompute if error exceeds tolerance.
4. **Unified Heterogeneous State Allocator**
   - Manage Attention KV, recurrent matrices, conv histories, activations, and branch states under one global cost model driven by memory size, reuse probability, recompute cost, precision requirement, and eviction impact.
5. **Information-Value Branching**
   - Allocate branch compute by marginal decision value (`expected decision improvement / additional inference cost`), pruning branches whose continuations become equivalent rather than running uniform best-of-N.

---

## 3. How This Changes Lila in Practice
- **Faster, valid tool calls** on CPU via grammar + sparse `lm_head`.
- **Clean try-and-rollback** where failed branches disappear from both the workspace (`StagedPatchWorkspace`) and ASI's model state.
- **Self-awareness via Confidence API** feeding `ModelRouter` escalation instead of guessing.
- **Predictable long-session CPU performance** across hybrid Attention + DeltaNet states.
