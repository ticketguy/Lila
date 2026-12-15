# Lila Frontier Harness Gap Analysis & Engineering Roadmap

Code-grounded analysis of `source/src/harness/`, `source/src/core/`, and `source/src/daemon/` against frontier AI agent harnesses.

---

## 1. What Already Exists and Works
- **Lazy Tool Schema Loading (`LILA_LAZY_TOOLS`)**: `HarnessExecutor.get_tool_prompt(lazy=...)`, `get_compact_tool_index()`, `get_tool_schemas()` (`source/src/harness/executor.py`) + `parse_load_tools_requests()`, `rescue_trailing_tool_calls_from_unclosed_think()` (`source/src/harness/tools.py`) wired into `LilaCore._run_harness_cycle()` (`source/src/core/lilacore.py`).
- **ASI Prefix / KV Continuation**: `AsiLlamaAdapter.warm_prefix()` and `.asip` prefix snapshots (`source/src/core/asi_backend.py`).
- **DAG Orchestration & Locking**: `BoundedTaskOrchestrator`, `CanonicalResourceLockManager`, `DurableCheckpointStore.recover_on_restart()` (`source/src/harness/orchestration.py`).
- **Execution Security, Verification & Audit**: `ExecutionContextIssuer` (`execution_context.py`), `ApprovalContinuationService` (`approval_continuation.py`), `VerifiedFileHandle` (`file_targets.py`), `IndependentVerifierRegistry` + `CorrelatedTraceStore` (`verification.py`), `PermissionDecisionObserver` (`executor.py`).
- **Read-Only Visual Revalidation**: `VisualPerceptionBroker` (`visual_perception.py`).

## 2. Gaps to Close (Phased Roadmap)

### Phase 1 — Unify & Expose Existing Foundations
1. Unify `traces.jsonl` & `harness_checkpoints.json` paths between `LilaCore` and `LilaDaemon`; fix the stale `"three-round"` fallback message in `lilacore.py`.
2. Register `file_patch` and `rollback_file_backup` as standalone `Tool`s in `system_tools.py`; wire `ServiceHealthProbeVerifier` into `IndependentVerifierRegistry`.
3. Introduce a `WorkspaceEnvironment` abstraction wrapping `BoundedProcessBroker`, `StagedPatchWorkspace`, and `BubblewrapSandboxBackend` (`isolation.py`).
4. Default `LILA_LAZY_TOOLS` on (when supported) + add bounded `<think>` token budget and structured `<tool_call>` rescue/validation.

### Phase 2 — Evolve `BoundedTaskOrchestrator` Into Durable Agent-Task Runtime
1. Add serializable step specs (`tool_name`, `args`, `expected_postconditions`) + deterministic handler rehydration to `TaskNode` and multi-run storage to `DurableCheckpointStore`.
2. Wire `TaskState.WAITING_APPROVAL` pause/resume with `ApprovalContinuationService` and unify `DaemonTaskCenter` with orchestrator runs.
3. Wire `CapabilityPromotionService` (`capability_learning.py`) with `record_promoted_digest` / `restore_catalog_snapshot` on `CapabilityRegistry` / `ToolRegistry`.

### Phase 3 — Context Engineering, End-to-End Observability & Adaptive Model Routing
1. Add structured working-state extraction (objective, modified files, test results, next step) surviving `_trimmed_history` / compaction.
2. Unify turn-level `trace_id` across `LilaCore` + `AsiLlamaAdapter` (TTFT, tokens/sec, `.asip` cache hits) + `HarnessExecutor`.
3. Extend `ModelRouter` from single-boot gating to per-turn/per-capability routing preserving task state.

### Phase 4 — Environmental World Model, Capability Composition & Computer-Use
1. Add an `EnvironmentModel` snapshot/graph (host OS, services, attached devices, networks) feeding progressive capability discovery.
2. Add typed `output_contract` + step-to-step dataflow bindings for declarative composite workflows.
3. Implement desktop capture/OCR/UIA + `COMPUTER_INTERACTION` actuator behind `VisualPerceptionBroker` and OIA.
