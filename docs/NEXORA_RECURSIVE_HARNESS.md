# Nexora — Recursive Harness Architecture (revised)

**Naming:** **Lila** is the whole collective system (model, harness, memory, conversation layer, UIs). **Nexora** is the name of the harness runtime inside Lila. **Ember Diaries** is Nexora's operational memory; the **conversation layer** is its episodic event history; **ASI Memory Fabric** is the model's internal memory.
**Status:** architecture + foundations; R1/R2 core of `lila_evolve` and the protected `lila_release` kernel are implemented, tested and wired (pass 10). `lila_evolve` spec: `docs/LILA_EVOLVE_SPEC.md`. R2.5 behavioural verification, R3 native patch evolution and R4 bounded autonomous recursion remain pending. Nothing here permits bypassing the policy kernel, OIA, or audit authority.

## 1. Non-negotiable principle

The model is the source of proposals. Nexora is the authority on validation, promotion and execution. The policy kernel, OIA, sandbox enforcement, ledger/audit and promotion/rollback authority stay **outside** the recursive mutation boundary.

## 2. Four separated subsystems (diagnosis is not mutation)

| Subsystem | Responsibility | Owns | May not |
|---|---|---|---|
| **Observer** | record execution evidence: traces, verifier ledger, conversation events, Ember failures, eval runs | append-only stores | propose or mutate |
| **Diagnostician** | cluster failures, identify recurring patterns, produce typed improvement proposals with evidence references | Ember `proposal` records / `evolve/proposals` | modify runtime or promote |
| **Evolution Engine (`lila_evolve`)** | candidate creation, isolation workspace, reproducible evaluation, comparison, request promotion | candidates, evaluations, workspaces | write policy/OIA, promote without OIA, roll back |
| **Protected Release/Rollback (`lila_release`)** | immutable version store, promotion ledger, last-known-good pointer, rollback | `release/versions`, `release/promotion-ledger.jsonl` | depend on the model or `lila_evolve` |

A faulty diagnostic process cannot corrupt the runtime; a broken evolution engine cannot prevent rollback.

## 3. Recursive loop

Observe → Diagnose → Propose → Isolate candidate → Evaluate reproducibly → OIA approval bound to candidate digest → Promote via release subsystem → Monitor live metrics → Rollback on regression (release subsystem).

## 4. Strengthened requirements

### 4.1 Reproducible evaluation records
Every evaluation records: baseline version + digest, candidate version + digest, eval suite digest, environment/config digest, individual test results, regression measurements, timestamp, evaluation-run ID, and verdict. Evaluations are immutable history; two generations can be compared objectively.

### 4.2 Cryptographic approval binding
An approval binds:
`candidate_digest, target_component, evaluation_digest, evaluation_result, deployment_scope, approval_nonce, expiration, owner_identity`.
Nexora verifies the canonical binding hash at promotion. An approval for one candidate can never authorize a modified candidate, and the model can never manufacture or reuse approval.

### 4.3 Improvement budgets
Every evolution cycle is bounded: maximum iterations per cycle, token budget for diagnosis/proposal, candidate evaluation timeout, candidate workspace storage quota, limited concurrent candidates, and explicit OIA authorization for promotion. Budget exhaustion stops the cycle and reports.

### 4.4 Protected rollback
Rollback belongs to `lila_release`, not `lila_evolve`. It restores the last known-good artifact using local files and digests with no model or evolution-engine dependency, verified by an owner approval digest or a pre-authorized automatic regression rule.

### 4.5 Evolution lineage
Every promoted change keeps ancestry: parent version → motivating failures → proposals → candidate alternatives (including rejected ones) → evaluation records → approval → promoted version. Nexora can answer why a change exists, what failed before it, which alternatives lost, what evidence justified it, whether it worked, and which prior version restores behavior. Failed approaches are remembered so they are not repeatedly rediscovered.

## 5. Mutable vs immutable surfaces

| Surface | Change allowed | Gate |
|---|---|---|
| Prompt templates, tool descriptions, routing heuristics | yes | eval suite + owner approval |
| Procedures, skills, recovery playbooks (Ember records) | yes | sandbox self-test + held-out eval + approval; provenance required |
| Memory policies, context budgets, consolidation thresholds | yes | eval suite + approval |
| C11 harness modules | candidate patch in sandbox only | build + all tests + ASan + eval + owner approval + staged rollout |
| Policy kernel, OIA, sandbox, ledger/audit, token signing, release/rollback, owner identity | **never auto-mutated** | owner-signed release only |

Model weights and `.asi` cartridges are out of scope; Memory Fabric remains independent.

## 6. Recursion levels and implementation order

- **R1 — Evidence and diagnosis:** structured failure events, trace/ledger references, immutable eval fixtures, Ember proposal records. Foundations exist; observer failure events and diagnostician to be completed.
- **R2 — Candidate evolution:** `lila_evolve` for prompts, tool descriptions, procedures, skills; sandbox evaluation, candidate comparison, owner-approved promotion through `lila_release`.
- **R2.5 — Behavioural verification:** mock-provider tests, trajectory replay, adversarial evaluations, regression monitoring.
- **R3 — Native runtime evolution:** proposed C11 patches, isolated compilation, ASan, full tests, evaluation, staged deployment.
- **R4 — Bounded recursive improvement:** autonomous opportunity detection and improvement cycles inside explicit authority, budgets, invariants and audit; owner can revoke.

## 7. Foundation already present

- Durable traces (`runs/traces.jsonl`) with `run_id`, `lila_ledger` hash-chained verification verdicts persisted to `runs/ledger.jsonl`.
- Ember Diaries `.ember` records (failure/proposal types, supersession, seals, WAL, task state).
- Conversation layer raw event log (`events.jsonl`) with cross-thread search tool `conversation_search`.
- Capability tokens (`lila_tokens`) and OIA one-use approvals with revocation.
- Standalone eval suite (`evals/harness_eval.c`, 30 checks) and sandbox execution broker.
- `lila_catalog` / `lila_registry` as the single tool surface.

`lila_evolve` and `lila_release` are **not built yet**; `docs/LILA_EVOLVE_SPEC.md` defines their C11 ABI, structures, filesystem layout, API contracts and tests.
