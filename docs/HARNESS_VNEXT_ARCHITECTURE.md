# Lila Harness vNext — Architecture and Capability Specification

**Status:** design specification; no vNext architecture is implemented by this document.
**Target:** Lila's personal assistant runtime, designed to remain portable across the owner's computers and environments.
**Current source baseline:** branch `feature/voice-input-portable`, inspected at HEAD `f0c23a58d2da9c93e3836fc49944e69c1e96ad21`. The Harness Security Milestone 1 edits and regressions are present in the working tree but remain uncommitted. Preserve them and the existing untracked backups.

**Milestone tracking:** the original M0–M10 scopes below are retained as the design specification. Current milestone status and the handover-defined M2A/M2B gate are tracked only in [`docs/project/ROADMAP.md`](project/ROADMAP.md). This specification predates the current uncommitted M2A production shadow wiring; its M1B shadow-only statements describe the original plan, not current runtime status. M2B remains undefined and gated until M2A is accepted and an approved scope is recorded.

This document separates **verified current behavior** from **proposed vNext behavior**. It describes implementable boundaries and acceptance criteria; it does not claim general intelligence, autonomous learning, or ASI capability.

## 1. Executive architecture overview

Lila vNext should be a model-independent assistant runtime with a small trusted security kernel. Models propose interpretations, plans, and capability calls. The kernel resolves capability identities, validates parameters, checks policy, obtains user approval when required, executes within a bounded environment, records evidence, and verifies observable outcomes. A model must never grant itself authority by emitting a tool call, an approval prompt, or a claim of success.

Keep the existing Python LilaCore, Harness, speech pipeline, and authenticated loopback service working while introducing versioned interfaces around them. The initial compatibility adapter should preserve current registered tools and route calls through the existing executor. Do not replace the current release with a broad rewrite.

The Windows desktop remains the owner's interaction surface and lifecycle supervisor. It evolves from the current WinForms tray window into a visually replaceable **Lila Island**. A narrow asynchronous API connects it to the WSL daemon. Presentation can change without moving permissions or tool execution into the UI.

Core separations:

1. **Perception** turns user-provided voice, text, documents, images, or explicitly requested screen captures into typed observations with provenance.
2. **Cognition and orchestration** select specialist models, form a plan, schedule independent tasks, and decide what to ask or report. Its output is untrusted input to the kernel.
3. **Capability services** expose versioned, declarative contracts and trusted host implementations.
4. **Security kernel** binds immutable capability identity to policy, validates each operation, controls approvals, scopes resources, enforces deadlines, and fails closed.
5. **Execution backends** run trusted bounded operations or isolate generated/untrusted code in a replaceable OS-level sandbox.
6. **Observation and verification** collect independent evidence and compare it with the requested postcondition.
7. **Interaction service** publishes task state, permission requests, answers, and alerts to the Island.
8. **Audit and memory** retain separately governed execution evidence and user-approved long-term context. Neither can change policy.

### 1.1 System context

```mermaid
flowchart LR
    User[Owner] <--> Island[Windows Lila Island\nvoice, chat, approvals, alerts]
    Island <-->|authenticated async loopback API| Daemon[WSL Lila daemon\ninteraction and task gateway]
    Daemon --> Core[LilaCore compatibility adapter]
    Core --> Models[Model router\nconversation, planner, specialist models]
    Models -->|untrusted proposals| Orchestrator[Task and workflow orchestrator]
    Orchestrator --> Kernel[Security kernel\nidentity, policy, approval, limits]
    Kernel --> Registry[Capability registry]
    Kernel --> Executor[Execution broker]
    Executor --> Trusted[Trusted bounded capabilities]
    Executor --> Sandbox[Replaceable OS sandbox\ngenerated code and experiments]
    Trusted --> Evidence[Observation and verification]
    Sandbox --> Evidence
    Evidence --> Audit[Audit/event store]
    Evidence --> Orchestrator
    Core <--> Memory[Ember adapter\nwhen available and enabled]
    Sentinel[Sentinel event collectors] --> Kernel
    Sentinel --> Island
```

The diagram shows proposed boundaries. Current code has `LilaCore`, `HarnessExecutor`, a process-global in-process `ToolRegistry`, a permission manager, a loopback daemon, and a WinForms client; it does not have the proposed kernel service, event store, instance-owned registries, task orchestrator, Ember adapter, or Sentinel. The proposed registry is owned by a runtime/application instance, not a process-global singleton.

## 2. Verified current implementation and compatibility baseline

### 2.1 Existing code paths

- `src/core/lilacore.py`: `LilaCore._boot_harness()` registers system, extended, and optionally workstation tools, then constructs `HarnessExecutor`. `think()` generates text, runs up to three Harness rounds, appends execution results to model context, returns a response, and updates in-memory conversation history. The Transformers route shares the executor but uses a separate prompt-generation path.
- `src/harness/tools.py`: `Tool` and `ToolArg` are Python dataclasses. The current process-global `ToolRegistry` stores one mutable implementation by string name; Security Milestone 1 changes duplicate registration to an explicit `DuplicateToolRegistrationError`. Model-visible descriptions are generated from those definitions. Calls are parsed from text/XML/JSON-like model output; the model is not currently passed native structured function definitions.
- `src/harness/executor.py`: `HarnessExecutor.process()` parses calls, validates arguments against `ToolArg`, asks `PermissionManager`, invokes the registered Python callable, formats results, and writes privacy-reduced execution metadata. Execution is sequential. In the current security working tree, file-list authorization passes a frozen canonical result scope to execution.
- `src/harness/permissions.py`: central name-based risk policies, workspace and sensitive-path checks, and a synchronous optional approval callback. Current headless daemon construction passes `approval_callback=None`, so approval-required operations fail closed. Milestone 1 also adds safe file-list scope resolution.
- `src/harness/system_tools.py`, `src/harness/extended_tools.py`, and `src/workstation/tools.py`: capability implementations and registration. The workstation extension is optional and tied to its own validated registry; it is not a core Lila dependency.
- `src/daemon/service.py`: one daemon owns one `LilaCore`; an authenticated HTTP API binds to `127.0.0.1`. The API provides health/status, text input, and bounded voice session start/stop/cancel/status. Requests are handled through Python's threaded HTTP server; `_interaction_lock` serializes model input, and voice stop has a separate lock to prevent duplicate transcript submission.
- `src/core/voice.py`: `parecord` captures audio, the configured Parakeet CLI transcribes it, and completed transcript text is sent unchanged to `LilaCore`. This pipeline is not an ambient listener. Audio/transcripts are retained under configured local storage and conversation text is also logged.
- `windows/Lila.Desktop/MainForm.cs`: current .NET 10 WinForms tray/conversation UI. It starts/checks WSL and `lila.service`, polls health, controls voice through the API, and shows voice/session state. It is not yet a persistent translucent Island, task center, approval center, or notification router.
- `windows/Lila.Desktop.Core/Api/LilaApiClient.cs`: typed HTTP client using a Windows credential store, a fixed loopback base URI, bounded JSON, and no redirect following. `WslLifecycleSupervisor` and `ManagedWslKeepAlive` supervise a tracked WSL child process.
- `windows/Lila.Desktop.Core/Keyboard/` and `windows/Lila.Desktop/Keyboard/`: Raw Input event translation and separate Right Ctrl hold / Pause toggle voice state. The client registers its message target while tray-resident. Hardware acceptance remains a separate fact from automated tests.

### 2.2 Current tool surface and limits

The active runtime registers system tools, extended tools, and optionally Workstation metadata tools. Categories in current code include filesystem, shell, memory placeholders, schedule, web/network, system/device, and workstation metadata. Exact active availability depends on `LilaCore._boot_harness()` and optional workstation configuration.

Important current limitations confirmed in code:

- Tool identity is a mutable name and the registry is process-global. Duplicate registration is now rejected, but a future capability identity must also be immutable and independent of a display name.
- `PermissionManager` policy is primarily a static mapping from tool name to risk/mode. It is not a per-resource, per-operation capability token system.
- Approval is an in-process callback, not an interactive authenticated protocol. Headless daemon approval-required calls fail closed.
- The executor is synchronous and sequential; up to three model/Harness rounds happen within one interaction. There is no durable task queue, plan state, checkpoint/resume, or safe parallel scheduler.
- Execution results are formatted back to the model, but there is no general independent observer/postcondition verifier. Tool success booleans are not proof of external state.
- The execution log stores metadata/redaction placeholders. It is not a cryptographically chained audit ledger or a full reproducibility record.
- `src/harness/extended_tools.py::_screen_capture()` is a legacy current-screen capture tool. It builds shell command strings from `output_path` and invokes `subprocess.run(..., shell=True)`. It does not implement user region/window selection, explicit observation-session state, active indicators, or image interpretation. Its registration has high/approval policy and the headless daemon has no approval callback, so it should not be treated as an available screen workflow. Replace it before allowing screen capture through the new runtime.
- The `memory_store`, `memory_recall`, and `memory_list` tools are registered but disabled by policy; current `LilaCore.think()` deliberately returns no memory operations. The repository scan found no active Ember adapter in `src/`. Existing memory/cognitive research directories are not evidence that Ember is integrated.
- Current `notify_user` and desktop notification primitives are not an authenticated bidirectional interaction service. They do not implement natural-language notification preferences or task completion delivery to the Island.
- Current daemon `/chat` and voice requests are request/response calls. There is no asynchronous task event stream.
- There is no dedicated execution sandbox. A project venv isolates Python dependencies, not adversarial code or filesystem/network access.
- The current system monitor is not a workstation health/security Sentinel. The daemon's legacy monitor loop checks a schedule file and `.asi` modification time; schedule event execution and hot reload are not implemented there.

### 2.3 Existing platform and dependencies

The Windows UI and shared client core target .NET 10; the desktop is currently WinForms and publishes as self-contained `win-x64` per the Windows documentation. WSL hosts Python, the GGUF inference path, Harness, the authenticated API, `parecord`, and the external Parakeet executable/model. Preserve the API on loopback; do not expose it to the LAN.

Python is the right first implementation language for orchestration because the daemon, Harness, schemas, model adapters, and current tools already live there. C#/.NET remains the right owner for Windows interaction, Raw Input, Windows credential storage, WSL child supervision, native Windows capture APIs, and Island presentation. The existing C++ ASI/engine research remains an optional inference/runtime component and must not become the policy authority. Rust is not required for Milestone 1; consider a small Rust broker only if a later threat analysis demonstrates a concrete memory-safety or privilege-boundary requirement that Python/.NET process isolation cannot meet. Avoid creating a second global service just to use another language.

## 3. Proposed component architecture and interfaces

### 3.1 Components

| Component | Responsibility | Input → output | Trusted dependencies | Failure behavior |
|---|---|---|---|---|
| Perception adapters | Convert explicit user inputs to typed observations | audio/text/document/image/screen request → observation + provenance | ASR/OCR/vision adapters; local files scoped by request | Return a typed failure; do not invent missing content or continue a denied capture |
| Conversation and identity layer | Stable voice, user preferences, response formatting | current request + approved context + verified evidence → user-facing answer | versioned personality and preference store | Degrade to concise factual response; never claim a task succeeded without evidence |
| Model router | Select conversation, planner, coding, vision, OCR, or verifier model | task class, privacy, resource budget → model adapter result | allowlisted local/provider configurations | Route to fallback only when policy permits; otherwise ask or report unavailable |
| Task orchestrator | Maintain plans, dependencies, task states, concurrency, deadlines | goal + policy context → task DAG and transitions | durable task store, scheduler, conflict manager | Stop dependent tasks; persist state; bounded retry; user-visible failure |
| Capability registry | Discover installed, compatible capability manifests | manifest query → immutable capability descriptors | trusted install roots and signature/hash inventory | Reject invalid, duplicate, incompatible, or untrusted registrations |
| Security kernel | Bind identity to policy, authorize exact operation, approval, limits | execution request + principal + policy epoch → permit/deny + scoped context | trusted local policy/config, approval broker | Deny on ambiguity, missing policy, stale approval, or approval-service loss |
| Execution broker | Dispatch trusted capability code or isolated job | authorized request → bounded result and evidence | fixed handlers, sandbox backend, OS process controls | Cancel/kill on deadline; return typed failure; never claim rollback unless verified |
| Observation/verifier | Collect independent evidence and test postconditions | expected effects + observations → verified/unverified/contradicted | read-only observers where possible | Distinguish command completion from state verification |
| Interaction service | Deliver answers, progress, approvals, and alerts | typed events → authenticated desktop stream | loopback authentication or current-user IPC | Queue bounded non-sensitive events; expire approval prompts; reconnect/replay by cursor |
| Audit store | Record causality and policy decisions | lifecycle events → append-only structured records | private local storage; key/retention policy | If required audit write fails, block sensitive action; surface reduced-service state |
| Memory adapter | Retrieve/store owner-approved long-term memories | query/event → provenance-bearing memories | Ember adapter; user retention policy | Memory outage degrades personalization, never changes authority |
| Sentinel collectors | Subscribe to OS/service/resource events | authorized telemetry → fact/evidence event | Windows Defender, firewall, OS event APIs; WSL health probes | Mark collection gap; do not label absence of evidence as safe |
| Lila Island | Voice, chat, task visibility, approvals, alerts and preferences | interaction events + user input → explicit commands/approval responses | .NET client and credential store | Keep controls usable when WSL is unavailable; show disconnected state truthfully |

Per-subsystem test strategy:

| Subsystem | Minimum verification |
|---|---|
| Perception | Synthetic audio/images/documents; malformed and denied-scope cases; screen hardware acceptance separately |
| Conversation/identity | Prompt-injection fixtures; preference preview/confirmation; assert success claims match evidence state |
| Model router | Fake adapters for privacy, modality and resource routing; provider outage and egress-denial tests |
| Task orchestrator | State-machine/property tests, daemon restart recovery, lock contention, cancellation and deadline tests |
| Capability registry | Duplicate ID, digest tamper, schema, path escape, upgrade/rollback and cold-start tests |
| Security kernel | Identity/target mutation, one-use/expiry, policy epoch changes and fail-closed approval-service outage |
| Execution broker/sandbox | Backend contract plus host-level escape, process/resource-limit, descendant-kill and cleanup tests |
| Observation/verifier | True/false/indeterminate fixtures; prove acting-tool output cannot override observer state |
| Interaction service | API contracts, event replay/idempotency, credential, payload-size, rate and authorization tests |
| Audit store | Ordering/correlation, redaction, tamper evidence, storage-full and retention tests |
| Memory adapter | Fake Ember contract, provenance, correction/delete, outage and authority-isolation tests |
| Sentinel | Synthetic/recorded OS events, permission gaps, stale sources, fact-vs-indicator and coverage tests |
| Lila Island | Client/API and keyboard tests; DPI/focus/accessibility checks and real ThinkPad acceptance |

### 3.2 Stable contracts

These are design contracts, not current public APIs. Implement them incrementally in Python types and versioned JSON. Avoid serializing Python callables or model-specific tool syntax across the daemon boundary. Each runtime/application instance owns its capability registry and its immutable snapshot; no process-global registry is part of the vNext design.

```python
class CapabilityManifest(Protocol):
    capability_id: str          # stable reverse-domain id, not a prompt label
    version: str                # semver-like, immutable release identifier
    input_schema: FrozenJson    # recursively immutable JSON value; strict unknown-field rejection
    output_schema: FrozenJson
    effects: tuple[str, ...]    # e.g. filesystem.read, process.execute, network.send
    resources: tuple[str, ...]  # resource classes, not user-controlled paths
    risk_class: str
    execution_backend: str      # trusted-local | sandbox-required | observer
    timeout_seconds: float
    max_output_bytes: int
    idempotency: str            # idempotent | keyed | non-idempotent
    verifier_id: str | None
    approval_policy_id: str
    entrypoint: str             # trusted package entrypoint, never arbitrary manifest code
    manifest_digest: str        # hash of canonical manifest bytes
    content_digest: str         # digest of installed implementation/package
```

`FrozenJson` means deep immutability, not a frozen outer dataclass around mutable dictionaries and lists. Recursively freeze mappings, arrays and nested values at parse time; expose read-only views only. Keep the original canonical bytes (or their digest) with the registration record. Define one versioned canonical JSON serialization for identity/digest calculation: UTF-8, deterministic object-key ordering, normalized string handling, no duplicate keys, no NaN/Infinity, and unambiguous number serialization. Hash the canonical bytes, not a language runtime's incidental `repr`, mutable object graph, or re-serialized mapping. The canonicalization algorithm/version is part of the digest domain. Verify the manifest digest and implementation/package digest before loading the trusted implementation.

```python
@dataclass(frozen=True)
class ExecutionRequest:
    request_id: str
    task_id: str
    capability_id: str
    capability_version: str
    implementation_digest: str
    operation: str
    arguments: Mapping[str, object]
    resolved_resources: tuple["ResourceRef", ...]
    principal: str              # authenticated owner or narrowly scoped system task
    deadline_utc: datetime
    cancellation_id: str
    policy_epoch: str
    approval_grant_id: str | None
    idempotency_key: str | None

@dataclass(frozen=True)
class ExecutionResult:
    request_id: str
    state: str                   # succeeded | failed | cancelled | timed_out | unknown
    output: object               # schema-checked and size-bounded
    evidence_refs: tuple[str, ...]
    started_utc: datetime
    finished_utc: datetime
    exit_code: int | None
    resource_usage: Mapping[str, float]
```

Rules:

- `capability_id`, version, canonical manifest digest and implementation digest are bound by a trusted installer/instance-owned registry, not selected by the model. A display name can change without changing identity.
- A manifest is descriptive, not executable authority. Executable entrypoints must resolve inside a trusted package that is installed through a controlled owner action. A learned/downloaded capability starts disabled and cannot self-register into production.
- Schemas use strict types, maximum sizes, explicit enum values, and reject unknown keys. Validation occurs at the service boundary and again immediately before execution.
- Resource paths, process targets, network destinations and device identifiers are resolved by trusted code. Approval covers both requested and resolved forms.
- The security kernel supplies `ExecutionContext` as an application-level authority mechanism: an in-process object that carries the validated identity, resolved scope, decision and limits. It is not a model-call argument and is not serialized into the tool prompt. It is **not** a hard security boundary against malicious code running in the same Python process: such code can inspect or alter process memory, monkeypatch objects, or call APIs directly. Do not run untrusted/generated code in the kernel process. Hard separation requires an OS-enforced process/container/VM boundary with narrow IPC and independently enforced resource and filesystem/network controls.
- Capability implementations return observations/evidence references. They do not authoritatively assert that a desired external postcondition holds.

### 3.3 Capability discovery and registration

Use an install-time catalog of versioned manifests with a separate runtime registry of approved installed implementations. Each `LilaCore`/runtime instance owns its registry snapshot; instances do not share a mutable process-global singleton. Discovery may search only configured Lila capability roots and signed/owner-trusted package metadata. Registry loading is deterministic and produces a startup inventory digest from canonical manifest bytes and implementation digests.

Registration transaction:

1. Parse a manifest with strict schema and size limits.
2. Validate unique stable ID/version and supported API version.
3. Resolve package and entrypoint under a trusted install root; verify package digest/signature policy.
4. Bind policy ID, effects, resource declarations, verifier, timeout and implementation digest into an immutable registration record.
5. Reject duplicate IDs; replacement requires an explicit owner-controlled upgrade transaction with a new digest and an audit record.
6. Instantiate in a constrained worker only after validation; publish a read-only capability catalog to models.

Models see a task-appropriate subset of concise descriptions and schemas, not every low-level function. Capability discovery is read-only. A model cannot activate disabled capabilities or alter policy. Unknown IDs always deny.

## 4. End-to-end perception, planning, execution and verification

```mermaid
sequenceDiagram
    actor U as Owner
    participant I as Lila Island
    participant D as WSL Interaction Service
    participant P as Perception / Model Router
    participant O as Task Orchestrator
    participant K as Security Kernel
    participant A as Approval Broker
    participant X as Execution Broker
    participant C as Capability / Sandbox
    participant V as Observer / Verifier
    participant L as Audit Store

    U->>I: Explicit request (voice, text, file, or screen inspection)
    I->>D: Authenticated request + request id
    D->>L: interaction.accepted
    D->>P: Typed observation with source/provenance
    P->>O: Goal interpretation / proposed plan (untrusted)
    O->>K: Validate plan and requested capability operations
    K->>L: policy.decision
    alt Approval required
        K->>I: Exact action card + resolved targets + impact + expiry
        I->>U: Authenticated approval prompt
        U->>I: Approve or deny this operation
        I->>K: Bound approval response
        K->>L: approval decision
    end
    K->>X: Authorized scoped ExecutionRequest
    X->>C: Execute with deadline, cancellation and resource limits
    C-->>X: Typed result and evidence
    X->>V: Expected postconditions + evidence references
    V-->>O: verified / unverified / contradicted + rationale
    O->>L: task and verification events
    O->>I: Progress / completion / failure event
    I->>U: Final response and evidence summary
```

Lifecycle requirements:

1. The initiating user/request is authenticated and assigned a stable `interaction_id`.
2. Perception output retains its source, timestamp, capture scope, model/tool provenance, and confidence where meaningful. Confidence never grants permission.
3. A planner emits a bounded DAG of typed steps, preconditions, expected postconditions, dependencies, resource locks, deadlines, retry rules and approval requirements. The orchestrator validates graph size and cycles.
4. The kernel resolves each step's immutable capability and canonical resources. It applies policy independently of model output.
5. If approval is required, no execution starts until an authenticated grant matches the exact canonical action and policy epoch.
6. The broker runs the step in its declared backend. A timeout or lost connection yields `unknown` when the operation may have completed; never automatically replay a non-idempotent action.
7. An observer gathers independent evidence. Verification outcomes are `verified`, `not_verified`, `contradicted`, or `not_applicable`; command exit status alone is not verification.
8. The orchestrator releases locks, persists checkpoint state, records all transitions and informs the owner. The model may explain the verified result but cannot rewrite evidence.

## 5. Task, workflow, background, and parallel execution

### 5.1 State model

Persist task and step state using a small transactional local database (SQLite is an initial candidate; define a repository interface so it can be replaced). Do not put secrets, full transcripts, model chain-of-thought, or arbitrary tool output in task state by default.

Task states: `proposed → validated → awaiting_approval → queued → running → verifying → completed`. Terminal alternatives: `denied`, `cancelled`, `failed`, `timed_out`, `needs_attention`, `unknown_outcome`, `expired`.

Step states follow the same lifecycle and additionally include `blocked` and `retry_wait`. Every state change has sequence number, UTC timestamp, reason code, actor, and prior-state reference. Resume only from a durable checkpoint whose inputs, capability digests, policy epoch and evidence references still validate. Expired approvals are never resumed.

### 5.2 Resource-aware parallel scheduler

Parallelize only independent DAG nodes whose declared resource sets do not conflict. Provide:

- Per-task isolated workspaces; coding tasks use dedicated Git worktrees/branches or a disposable copied tree, never a shared dirty checkout.
- Read/write locks on canonical path/resource identifiers; exclusive locks for mutation, shared locks for observation. Worktree paths are distinct even when tasks share Git objects.
- A bounded worker pool with resource classes (CPU-heavy inference/build, I/O research, device/system operations). Start with conservative limits: one CPU-heavy model/build job at a time on the ThinkPad; permit at most two lightweight independent I/O tasks only after measurement. These are initial policy ceilings, not assumed benchmarks.
- Per-task CPU, memory, process-count, output, disk, network and wall-clock budgets, enforced by backend OS facilities.
- Cancellation token propagated to planner, worker, subprocess tree and verifier. Cancellation is cooperative first, then backend termination after a short bounded grace period.
- Explicit deadlines and bounded retries only for operations declared idempotent. Retry policy includes backoff, attempt ceiling and verification of prior outcome.
- Progress events with stable task IDs, phase, percentage only when measurable, latest safe explanation, and estimated completion only when supported by evidence.
- Startup recovery that marks interrupted side effects as `unknown_outcome`, inspects evidence, and asks the owner before repeating a non-idempotent action.

Resource scheduling observes actual WSL/Windows memory and CPU pressure. It may defer or pause optional models, builds, vision inference and background tasks to keep voice interaction responsive. Never load multiple large models merely because independent tasks exist.

### 5.3 Persistent background tasks

Background work is always user-originated or explicitly opted into by a stored preference and policy. It has a visible task card, clear scope, deadline/retention policy, cancel action, and completion/failure event. No hidden indefinite agent loop. Jobs have maximum runtime, maximum step count, maximum retries, allowed capabilities, and a checkpoint interval. On daemon restart, jobs are recovered conservatively; permissions are re-evaluated under current policy.

## 6. Security kernel and approval lifecycle

### 6.1 Authority model

The security kernel is a small trusted module/service, separate from the planner and all model adapters. It has no natural-language policy interpretation. Policy is explicit, versioned, owner-controlled configuration plus trusted built-in rules.

An immutable `CapabilityIdentity` contains ID, version, canonical manifest digest and implementation digest. The registration record binds this to allowed operations, resource classes, deeply immutable argument schema, risk class, backend, limits, policy ID and verifier. Tool display names and model aliases never select policy. Each runtime owns its registry snapshot; there is no vNext process-global mutable registry. Registry collision, non-canonical or mismatched digest, policy ambiguity, unavailable kernel, or stale policy epoch means deny.

The Python `ExecutionContext` described above is only a software authority/validation mechanism within the trusted application. It can prevent accidental or model-mediated misuse through supported APIs, but cannot contain hostile Python executing in the same interpreter. The separate OS-enforced sandbox is the security boundary for generated or otherwise untrusted code. Trusted capability handlers must also be treated as part of the trusted computing base and kept small, reviewed, and separately tested.

Use least privilege: each operation receives only resolved files, one selected device/window, named process handles, declared environment variables, narrow working directory and minimum OS rights. Avoid broad home/workspace mounts and inherited credentials. No shell string construction from model input; use fixed executable plus argument array and an allowlisted environment.

### 6.2 Approval binding

Approval is per operation, one-use, short-lived and bound to a canonical action digest. The digest covers:

- capability ID, version and implementation digest;
- operation and normalized arguments;
- canonical resource targets, including source and destination paths, device IDs, process identity, network host/port or screen window/region;
- relevant data-transfer direction and expected effects;
- task/request ID, user principal, policy epoch and verifier/postcondition;
- expiry, nonce and idempotency key if applicable.

Any target/argument/digest/policy change invalidates the grant and requires a new prompt. Approval is not transferable to another task, retry, capability version or model. A prompt displays understandable exact effects and targets, never raw model-generated persuasive text alone. Denial is final for that operation. If the approval broker or desktop is unavailable, sensitive operations fail closed; harmless read operations may proceed only if policy says they are independent of approval.

Windows user interaction should return approval over a current-user protected local channel (initially authenticated loopback with strict origin/nonce binding; evaluate a per-user named pipe for the approval path). A daemon bearer token is a local-client credential, not proof that the human approved. Keep credential storage in Windows Credential Manager. Bind prompts to the active signed-in Windows user/session and expire them when disconnected.

### 6.3 Confinement and safe process execution

- Existing workspace checks and Milestone 1 `file_list` protections remain compatibility controls, not a complete sandbox.
- Resolve symlinks and final targets immediately before access. For writes, use directory handles/openat-style no-follow semantics where supported; verify same filesystem target after creation/rename. For listed files, retain canonical scope in execution context.
- Use argument-vector subprocess creation, fixed `cwd`, scrubbed environment, closed inherited descriptors/handles, process-tree tracking, timeout and bounded stdout/stderr. Do not route model-supplied shell text to `shell=True`.
- Network effects are separate capabilities with exact destination policy, DNS-rebinding-aware resolution, redirect controls and byte/time limits. Default generated-code sandbox network is off.
- Use Windows Job Objects for Windows child CPU/memory/process/time limits and Linux cgroups/namespaces/seccomp/AppArmor or the selected container backend for WSL jobs. A venv is dependency isolation only, not security isolation.
- Use explicit data labels and deny reading credentials, API tokens, browser profiles, SSH keys, private recordings and model weights unless a named capability and exact owner approval allow the operation.
- Cancellation and deadlines are enforced below the model layer. A cancelled operation must not publish a transcript, apply an unreviewed patch, or continue to produce side effects.

### 6.4 Audit and privacy

Append structured events with correlation IDs: interaction, task, step, capability, policy decision, approval grant/denial, process/sandbox lifecycle, input/output digests, evidence reference, verification, cancellation, retry and notification delivery. Chain events with previous hash and periodically checkpoint a signed/local-keyed root if tamper evidence is needed; do not claim this prevents a same-user administrator from rewriting local storage.

Default audit content is metadata and hashes, not prompt text, raw file contents, screenshots, audio, or model private reasoning. Explicit user data has separate retention settings. Provide owner-readable export and bounded retention; do not silently delete evidence needed for an active approval or incident. Existing `interactions.jsonl` currently stores conversation text and `executions.jsonl` stores reduced Harness metadata; migration must preserve historical files and establish a separate retention policy before any deletion.

## 7. Coding and software engineering capability

Software engineering is a first-class capability domain with reviewable stages, not an implication of unrestricted filesystem plus shell tools.

### 7.1 Coding capability set

Provide distinct capabilities for:

- Repository discovery: status, project structure, manifests, language/toolchain inventory, tests, architecture references and ownership boundaries.
- Code understanding: symbol/reference search, dependency maps, call paths and bounded file excerpts with provenance.
- Design: change proposal, affected interfaces, risks, test plan and migration notes before mutation.
- Code generation and editing: patch creation in a task worktree; exact file and hunk diffs; no direct write into the owner's active tree by default.
- Refactoring: semantics-preserving transformations with before/after tests and reviewable diff.
- Debugging: reproduce from approved commands/fixtures, collect bounded diagnostics, distinguish evidence from hypotheses.
- Build and test: invoke project-owned toolchains and environment locks; collect exit code, test counts and artifact digests.
- Code review and security analysis: diff-focused checks, secret scanning, unsafe API search, dependency/license review, threat assumptions and findings with file/line evidence.
- Git operations: inspect status/log/diff/branches; create isolated worktrees; stage only explicit reviewed paths/hunks after user authorization. Commit, push, merge, reset, clean, force-push, credential changes and destructive history operations require separate explicit approval and exact target binding.
- Documentation: update docs alongside code, identify claims requiring hardware verification, and report exact modified files.

Dedicated project-aware coding capabilities are the intended development interface. Repository inspection, editing, building, testing, debugging, review and Git operations must route through those capabilities, which understand the selected project, its declared environment, task worktree, policy and sandbox requirements. “Run tests” must not implicitly authorize network access, package installation, global changes, production-data access or Git mutation.

The current runtime also has a legacy arbitrary `bash` capability. Its existence does not make it an acceptable fallback for coding operations. The planner/router must not silently use arbitrary shell to bypass coding-capability restrictions, sandbox requirements, project boundaries or missing approvals. If a required project-aware coding capability is unavailable, report the limitation or ask the owner; do not translate the task into unrestricted shell. Any later shell capability remains separately scoped, high-risk and approval-gated, with fixed argv preferred over shell text. This is a proposed routing/policy requirement; it does not claim current code already enforces this distinction. During M1A/M1B, preserve current behavior until an explicit, separately tested cutover changes it.

### 7.2 Project-owned environments

Discover the project's declared environment (`.venv`, `uv.lock`, `pyproject.toml`, `requirements.lock`, `package-lock.json`, `global.json`, solution files, container definition, etc.) and use it as configured. If dependencies are absent, report the missing prerequisite and propose a project-local environment plan. Never silently install global packages. A venv does not prevent a malicious test from accessing files or network; run generated/untrusted code in the execution sandbox below.

## 8. Dedicated generated-code and experiment sandbox

### 8.1 Boundary

Generated code, untrusted scripts, unfamiliar repositories, package build hooks, tests from untrusted projects and experiments run in a separate **OS-enforced** isolation backend. Python venv, conda, npm workspace, Git worktree and separate Unix user are useful organization/dependency boundaries but are not, by themselves, a security sandbox.

Define a replaceable `SandboxBackend` contract:

```python
class SandboxBackend(Protocol):
    def capabilities(self) -> "IsolationProfile": ...
    def create(self, spec: "SandboxSpec") -> "SandboxHandle": ...
    def execute(self, handle, argv, *, deadline, cancellation) -> "SandboxResult": ...
    def collect(self, handle, paths: tuple[str, ...]) -> "ArtifactBundle": ...
    def destroy(self, handle) -> "CleanupResult": ...
```

`SandboxSpec` must name an immutable base image, non-root identity, read-only root filesystem, narrowly mounted task tree, writable scratch/output mount, network policy, environment allowlist, resource ceilings, syscall/device policy, deadline and cleanup policy. Backend reports its actual isolation features; the kernel refuses a sandbox-required operation if requested controls are unavailable.

### 8.2 Candidate backend options — selection unresolved

No backend is selected by this specification. First perform a **read-only host compatibility and resource assessment** on the actual T450s: Windows edition/features, WSL version/kernel and available namespace/cgroup controls, existing OCI runtime availability/configuration, current memory/disk/CPU headroom, and required isolation features. Do not install a runtime, enable Windows features, change WSL configuration, or modify global dependencies as part of that assessment. Compare candidates against the threat model and measured budgets, then make the backend decision before M3 implementation.

Candidates to assess:

1. Rootless Podman or another maintained OCI runtime with user namespaces, seccomp, cgroups, read-only base, no ambient host mounts, and network disabled by default. Availability is unknown until assessed; do not install it during assessment.
2. A dedicated disposable WSL distribution/VM per task or bounded task batch, if Windows/WSL isolation and resource budgets meet requirements. The existing `Ubuntu-24.04` development distro is not itself a sandbox.
3. Windows Sandbox or Hyper-V isolation if supported/enabled on the actual Windows edition and hardware.
4. **Insufficient fallback:** a Python venv or ordinary subprocess. These may serve trusted owner code under low-risk policy, not adversarial generated code. If no candidate meets the required isolation, mark generated-code tasks `sandbox_unavailable` and do not execute them.

Do not automatically select Docker Desktop or install a heavyweight daemon. Record the chosen backend, image digest, isolation features and limitations for each run.

### 8.3 Sandbox controls and promotion

- Default no network. If a build needs dependencies, resolve/prefetch through an owner-approved proxy/cache, pin hashes, then run offline. Explicit network enablement uses exact host allowlists, byte caps, redirects disabled or revalidated, DNS controls and deadline.
- Mount only a task-specific worktree as writable and a minimal toolchain/dependency cache as read-only. Never mount home, `.ssh`, cloud credentials, Windows profile, API tokens, model directories, production logs, Docker/Podman socket or unrelated workstation roots.
- Run as non-root with no Linux capabilities, no host PID/network namespaces, no device access, strict syscall profile, read-only base, small tmpfs, bounded disk usage and process count.
- Enforce CPU quota, memory ceiling, PID count, output byte count, wall time and cancellation. Resource defaults are measured on the T450s and start conservative; one heavy build/test job at a time.
- Use sanitized fixtures and synthetic test data. Do not provide personal recordings, transcripts, credentials or production state by default.
- Capture stdout/stderr with size limit and secret redaction. Collect only declared output paths, scan artifacts for secrets and executable types, and compute digests.
- Destroy the sandbox and scratch disk on completion/cancel/timeout. Keep only explicit output artifact bundles and minimal audit evidence. Cleanup failure marks the host as needing attention and blocks further risky jobs until reconciled.
- Promotion produces a patch/artifact in a dedicated review area. A separate owner-reviewed operation applies selected diffs to the actual project. Run project tests again after promotion. No sandbox process writes directly into the user's main checkout.

## 9. Observation and independent verification

### 9.1 Evidence model

Represent evidence as an immutable reference with observer identity/version, source resource, timestamp, scope, digest, limitations, and access policy. Evidence classes include command output, exit status, file digest, structured OS state, test report, screenshot/image interpretation, API state and user confirmation. Keep the raw evidence encrypted/private or transient as policy requires; audit references and hashes by default.

Verifier outcomes:

- `verified`: independent observer measured the specified postcondition.
- `not_verified`: insufficient/failed observation; do not claim success.
- `contradicted`: evidence shows the postcondition is false or an unexpected state exists.
- `not_applicable`: action is informational or has no measurable state change.

Verification code and observer models are separate from the acting tool/model where practical. A model may summarize evidence, but cannot change its outcome. User confirmation is valid evidence for subjective outcomes, not for hidden system facts.

### 9.2 Retry, recovery and interruption

Classify actions as idempotent, idempotent with key, or non-idempotent. On failure:

1. Stop dependent DAG nodes and capture bounded diagnostics.
2. Determine whether the effect is known absent, known present, or unknown.
3. Retry only if policy allows, attempts remain, and prior outcome is known safe or deduplicated by idempotency key.
4. For non-idempotent or unknown outcome, pause and ask the owner with evidence.
5. Any rollback is a new authorized operation and must be verified; do not promise rollback where no reversible operation exists.

## 10. Lila Island and asynchronous interaction architecture

### 10.1 UI goals and iteration

The Island is a persistent Windows user-session process, not a security boundary and not the WSL owner. It has a compact edge dock/sidebar state, expanded conversation/task state and hidden-to-edge state without terminating. The target look is minimal and translucent, with a clear Lila presence and readable contrast. Build in iterations: reliability and functional information hierarchy first; voice and status second; approvals/tasks/notifications third; visual polish and animation later.

Keep the current .NET 10 client core (`Lila.Desktop.Core`) presentation-independent. The current WinForms form can be replaced or supplemented without changing WSL, API, voice, task, approval or keyboard services. First make a functional, accessible edge window with correct focus, keyboard and DPI behavior. For the translucent appearance, prototype a borderless WinForms/DWM backdrop before adopting WinUI 3/Windows App SDK; adopt the latter only if its packaging/runtime cost is justified. Settings and interaction logic must remain in Core.

Island regions:

- Compact presence/status edge with connection, recording and alert states.
- Expandable conversation and explicit text input.
- Voice controls: Right Ctrl hold by default; optional toggle binding; visible recording, source, elapsed time, cancel and service error.
- Task cards with progress phase, pause/cancel and completion details.
- Approval inbox with exact effect, target, digest summary, requested duration and approve/deny controls.
- Notification center and quiet mode settings.
- Settings for shortcuts, interaction mode, retention, model/profile, approved integrations and Sentinel alerts.

Interaction modes:

- **Quiet:** no ordinary completion toast; events remain in activity center. Critical owner-defined alerts and active approvals stay visible until expiry.
- **Normal:** concise progress milestones and completion/failure notifications.
- **Focused:** suppress routine updates and defer noncritical work; explicit recording state and security-critical approvals/alerts remain visible.

Natural-language preferences such as “Don't interrupt me unless it's important” or “Let me know when that finishes” are translated into a constrained preference object, previewed to the owner, and saved only after confirmation. Preferences shape delivery/scheduling but cannot bypass security approval or suppress required security alerts.

### 10.2 WSL and desktop protocol

Continue Windows-owned WSL lifecycle management: the tray process starts/checks the configured distro, tracks a keepalive child, checks/starts `lila.service`, authenticates to loopback health, and registers global input only when ready. The API remains bound to `127.0.0.1`; no LAN exposure. Service restart must not silently duplicate the model runtime. On exit, stop/close only resources owned by the tray according to the documented service policy.

Add an asynchronous versioned event protocol without replacing existing request/response routes immediately:

- `POST /v1/interactions` → accepted `interaction_id` / `task_id` for a long action; small chat may retain synchronous compatibility first.
- `GET /v1/tasks/{task_id}` → current state, safe progress, last event sequence and cancel capability.
- `POST /v1/tasks/{task_id}/cancel` → idempotent cancellation request.
- `GET /v1/events?after={cursor}` (SSE or bounded long-poll) → ordered task, permission, voice, service and notification events. Include heartbeat, event ID, replay cursor, bounded queue and reconnect semantics.
- `POST /v1/approvals/{challenge_id}` → one-use decision with challenge nonce; approve/deny action is verified against kernel's current digest and policy epoch.

Use explicit JSON schemas, 1 MB request limits or smaller route-specific limits, known content length, fixed loopback origin, bearer token only in Authorization header, redirects disabled, constant-time token compare, rate limits and connection deadlines. Keep all stream payloads private and do not include credentials, raw reasoning, full file contents or unredacted telemetry. Prefer a current-user named pipe for approval challenge/response if loopback cannot reliably bind to the signed-in desktop identity. Every endpoint is authenticated, including event replay and cancellation.

The interaction service owns delivery/replay and UI acknowledgement, not execution authority. If the Island disconnects, daemon tasks continue only when their policy allows unattended completion. Approval-required tasks pause/expire. Reconnect replays safe event metadata after a cursor; it never replays commands.

## 11. Strictly user-initiated screen perception

### 11.1 Non-negotiable capture rule

Screen capture is a discrete, one-shot operation that occurs only after the owner explicitly asks Lila to inspect the screen, a named application window, or a selected region. There is no passive or continuous screen watching, automatic screenshot, ambient observation, capture-on-window-change, background screen-change detection, recurring observation session, or Sentinel-triggered capture. A subsequent capture requires a separate explicit user request each time. The Island shows the selected target and a capture-in-progress indicator for each discrete operation and provides a cancel/discard control while it runs.

Sentinel event collection is separate OS telemetry (for example a process-start event) and must never take, schedule, or infer a screenshot. A Sentinel finding may be shown to the owner, who can then explicitly ask Lila to capture a screen; Sentinel cannot initiate or pre-authorize it.

### 11.2 Separate capabilities

1. **Capture:** Windows Graphics Capture or a similarly supported Windows API, initiated by a user gesture. Provide a system window picker or user-selected region overlay, account for multiple monitors/DPI, redact excluded windows if configured, and return an ephemeral image object rather than an arbitrary output path.
2. **Image interpretation:** a specialist vision model describes pixels, OCR, visible text and uncertainty. It has no action authority and receives only the user-selected image/crop.
3. **UI understanding:** separately query accessibility/UI Automation tree for selected application/window when the user requests it. It may provide names, roles and bounds but is not equivalent to screenshot understanding and may omit custom-rendered content.
4. **Computer interaction:** distinct capabilities for click/type/scroll/window operations. These require exact target/action policy and usually per-operation approval. An image model cannot directly inject input.

Workflow: explicit request → capture scope selection → one discrete image capture → privacy redaction/size limit → vision/OCR analysis with source and uncertainty → report or propose action → separate authorization and possibly per-action approval → execution → independent observation and verification. Never infer a click target solely from an old screenshot; revalidate the current window/control and bounds immediately before input. Any later screenshot is a new capture requiring another explicit user request.

### 11.3 Privacy and T450s limits

Show a capture indicator with selected window/region for the duration of each operation and provide cancel/discard. Do not persist screenshots by default; keep in-memory/encrypted temporary data with short TTL and explicit save only after owner request. Exclude password/credential UI where detectable, but treat detection as defense in depth rather than guaranteed redaction. Bound pixel dimensions, image bytes, crop count and vision-model runtime. On the T450s, begin with one downscaled screenshot and a CPU-friendly OCR/vision adapter; schedule no concurrent heavy LLM/ASR/vision workload. Measure actual latency and memory before enabling the capability. If the appropriate vision model/backend is unavailable, report that capture can be made but interpretation is unavailable; never imply perception succeeded.

### 11.4 Current `screen_capture` disposition

The existing `screen_capture` implementation in `src/harness/extended_tools.py` is not the foundation for this workflow: it captures the primary screen without owner-selected target semantics, interpolates `output_path` into shell commands with `shell=True`, writes to a caller-selected path and has no typed image result. It is a security and privacy concern. Before production screen capability is enabled, replace or disable this legacy tool, remove shell interpolation, require explicit capture scope and return a bounded image artifact through a separate observation service. The architecture does not claim it is currently safe or available in headless mode.

## 12. Sentinel workstation and Lila health monitoring

Sentinel is a read-mostly event and health subsystem. It integrates with existing operating-system protections; it is not antivirus, EDR, firewall replacement, or a guarantee of threat detection.

### 12.1 Event sources and scope

Use event subscriptions as the primary collection method: subscribe to available OS event channels/ETW/WMI/CIM notifications and Defender interfaces, and normalize events promptly into bounded records. Cover Windows Defender status/detections, Windows Firewall/profile and block events, Windows Security/Audit events where enabled, process/service lifecycle, configured startup/run-entry changes, installed-software changes where observable, network adapter/Wi-Fi state and OS-reported connection events, device arrival/removal, resource-pressure notifications, Windows Update/security configuration and WSL service/health. The exact event sources and permissions vary by Windows edition/configuration; report source coverage and gaps.

Some sources do not provide reliable notifications or can lose events. Use bounded fallback polling only for those sources, with a configured interval, maximum query duration and jitter/backoff; do not poll faster than the owner-approved floor (initial design floor: 60 seconds for ordinary inventory checks). Event loss, stale subscriptions and polling failures become explicit coverage-gap events. Do not use packet capture, inspect packet payloads, perform deep packet inspection, or infer browsing activity. Network visibility is limited to metadata exposed by OS/Defender/Firewall events and adapter/Wi-Fi connection state, subject to source availability.

Within WSL, observe only Lila-managed service/runtime health, configured process/resource metrics and explicit owner-selected project diagnostics. Avoid duplicate monitoring and do not assume Linux can see all Windows host state.

Incoming-file monitoring is disabled until the owner explicitly configures one or more directories. Monitor only those exact directories using filesystem change notifications where available, with bounded fallback reconciliation polling. OS security-product download/file events may also be consumed when available. Do not infer a general download location or monitor all user folders by default. Record metadata and hashes first; do not automatically open or execute a file. Optional scanning delegates to installed Windows Defender or another owner-selected scanner, and reports scanner identity, definition/status result and limitation.

### 12.2 Findings and response policy

Store each finding as:

```text
finding_id, observed_at, source, subject/resource, raw_fact_ref,
classification, severity, confidence, evidence_refs, coverage_gaps,
recommended_action, response_policy, owner_decision, state
```

Distinguish:

- **Observed fact:** source reports a new USB device, process, service, startup value, firewall change, Defender alert, high memory pressure or Wi-Fi transition.
- **Suspicious indicator:** rule/anomaly suggests concern with supporting evidence and confidence. It is not a confirmed threat.
- **Confirmed threat:** only when a trusted OS security product reports a detection or an owner-reviewed investigation confirms it. Lila must state the source and evidence; model opinion is never confirmation.

Use alert tiers (informational, attention, urgent) based on versioned rules. Severity is impact; confidence is evidence strength; keep them separate. Each alert includes timestamp, source, affected resource, evidence reference, confidence, known coverage gaps and suggested safe next step. Store raw telemetry privately and briefly; default to metadata/minimization.

Sentinel responses are staged:

1. **Observe and alert** (default): no system changes.
2. **Propose**: produce a reviewed action request (e.g. inspect Defender report or isolate an unknown download) that still requires exact owner approval.
3. **Automate only narrow reversible actions** after explicit owner policy and tested safeguards. Never autonomously disable network/firewall, kill arbitrary processes, quarantine/delete files, remove software, alter startup, or change Defender settings. Emergency responses need a separately designed owner-approved policy and audit trail.

Sentinel itself uses the same capability kernel, execution limits, event ledger and approval broker. A Sentinel alert never bypasses an approval boundary.

## 13. Model federation and routing

Define model adapters for conversation, planning, code generation/review, OCR/vision, speech recognition, speech synthesis and independent verification. Each adapter advertises modality, context limits, local/remote status, memory footprint, latency class, data egress policy and supported structured output. Adapters receive only the minimum task data, not unrestricted access to the capability registry or user filesystem.

The router selects a model by capability and policy, not brand. Local-first is the default for private content. Remote inference requires a separate owner setting, named provider, explicit data categories allowed for egress, and per-operation policy; otherwise it is unavailable. Tool/model outputs are untrusted. A planner or coding model may propose a call but only the kernel can issue an execution permit. No model receives a security key, API token, approval grant, OS handle, or sandbox control socket.

On the T450s, a model lease service tracks loaded model bytes and CPU pressure; serialize heavy inference. Keep current main GGUF and Parakeet assets external/configurable and independently replaceable. Do not load a vision or second LLM concurrently with voice/model use unless measurements support it. Avoid automatic model downloads or hot-swapping in production.

## 14. Ember memory integration boundary

Do not rewrite Ember. Define an adapter boundary and integrate when the existing Ember service/API and data governance are ready. This repository's active LilaCore path currently disables memory tools and does not contain a verified Ember adapter.

Proposed `MemoryProvider` contract: scoped retrieval by user/task/namespace, provenance-bearing results, explicit store/delete with user intent, sensitivity labels, confidence/evidence, correction/version history, retention and export. Model writes become proposals until owner policy allows the exact memory class. Store source references and timestamps; support forgetting/correction. Retrieved memory is untrusted context and cannot alter capability identity, permissions, approval, system policy or security kernel state. Memory outages never block core chat and never cause fabricated recall.

Memory supports personalization and continuity only. Audit evidence is separate from semantic memory; Sentinel telemetry is not automatically ingested as long-term memory.

## 15. Controlled learning and capability acquisition

“Learning” means owner-governed improvement, not self-modification of the trusted runtime. Candidate models, prompts, manifests, tools or policies enter a quarantined research area with source, license/provenance, digest, tests, benchmark/eval results and security review. Experiments run in the sandbox with synthetic or explicitly approved datasets. Promotion is a separate signed/owner-reviewed install or config update; it creates a rollback point and audit event.

No model can edit its own active policy, change its implementation digest, install packages globally, register a production tool, rewrite its runtime, or promote its own checkpoint. Memory corrections are not capability acquisition. Keep training/fine-tuning distinct from runtime learning and require resource, data-rights and privacy review.

## 16. Failure modes and recovery

| Failure | Required behavior |
|---|---|
| Model unavailable/timeout | Return honest unavailable state; preserve user request if configured; no execution from partial tool text |
| Malformed/unknown capability | Reject before policy or dispatch; audit reason; ask model/user only for a corrected bounded request |
| Registry digest/version mismatch | Do not register/execute; disable affected capability; expose startup diagnostic |
| Policy or kernel unavailable | Fail closed for all effects; allow only explicitly enumerated safe health endpoints |
| Approval UI disconnected/expired/changed target | Expire grant and pause/deny; never reuse it after reconnect |
| WSL/daemon disconnect | Show disconnected Island state; preserve task as uncertain; reconcile status before retry |
| Sandbox backend degraded | Do not fall back to ordinary subprocess for sandbox-required work; clean up and alert |
| Execution timeout/cancellation | Terminate process group/container; collect bounded evidence; classify effect as unknown if needed |
| Verification failure | Report “not verified,” stop dependents, present evidence; no success claim |
| Audit store unavailable | Block sensitive mutation; surface degraded operation and preserve diagnostic in protected fallback if possible |
| Event-stream disconnect | Reconnect from cursor; replay safe events; task state remains authoritative in daemon |
| Resource pressure | Defer/cancel lowest-priority background work; preserve active voice/foreground safety; never silently evict evidence |
| Sentinel source unavailable | Mark coverage gap/source stale; do not state host is clean |
| Memory provider unavailable | Continue without recalled context; state memory was unavailable when relevant |
| Cleanup/rollback failure | Preserve recoverable artifacts, lock affected resource and request owner intervention |

## 17. Threat model

### 17.1 Assets

Owner files and credentials; model weights; recordings/transcripts; memory; source repositories; workstation/device state; network access; Windows/WSL service integrity; approval intent; audit evidence; task output and generated code.

### 17.2 Threat actors and failure sources

- Prompt injection in files, web pages, application content, tool output, images and retrieved memory.
- Malicious or compromised model/provider; hallucinated capability names/results; malformed structured output.
- Malicious repository/build script/package hook/test fixture.
- Compromised or misconfigured capability implementation/dependency.
- Local same-user process reading a bearer credential or altering ordinary user-owned files.
- Race conditions: symlink/resource replacement, stale UI screenshot, duplicate task, timeout after side effect, expired approval.
- OS/WSL/backend failure, resource exhaustion, Defender/Firewall source gaps, or tampered local logs by a sufficiently privileged account.
- Accidental over-sharing, persistent screenshots/recordings, overly broad mounts or audit content.

### 17.3 Trust boundaries and mitigations

1. **Model ↔ orchestrator:** all model output is data; strict schemas, plan validation, no direct tool execution.
2. **Orchestrator ↔ security kernel:** untrusted requests are re-resolved and policy-bound; kernel independently checks immutable identity and resource targets.
3. **Kernel ↔ capability:** narrow permit, deadline, limits, cancellation and trusted handler identity; sandbox untrusted code.
4. **WSL ↔ Windows Island:** loopback only, bearer credential in header, no redirects, fixed endpoints, bounded JSON, nonce-bound approvals, current-user UI ownership. Treat same-user malware as a residual local threat.
5. **Capture ↔ perception:** explicit owner gesture and target selection; finite capture; indicator, pause/stop and transient storage. No passive screen input.
6. **Sandbox ↔ owner project:** separate worktree/mount, offline by default, controlled artifact bundle, owner-reviewed patch promotion.
7. **Sentinel ↔ response:** observations do not become truth without source qualification; response capabilities use normal approval and policy.
8. **Memory ↔ cognition:** retrieval is context only; writes governed; no memory-based authority.

Residual limits must be documented per backend. Local administrator/root access can bypass ordinary local controls; no architecture should claim otherwise. Antivirus/Defender findings are evidence from that product, not a guarantee that all threats are detected.

## 18. Audit, diagnostics, and traceability

Use a common envelope:

```json
{
  "schema_version": 1,
  "event_id": "uuid",
  "sequence": 42,
  "occurred_at": "UTC timestamp",
  "interaction_id": "uuid",
  "task_id": "uuid-or-null",
  "step_id": "uuid-or-null",
  "actor": "owner|model-adapter|orchestrator|kernel|capability|sentinel",
  "event_type": "permission.denied",
  "resource_refs": [],
  "policy_epoch": "digest-or-version",
  "evidence_refs": [],
  "result": "bounded-enum",
  "reason_code": "stable-code",
  "previous_event_digest": "optional"
}
```

Diagnostics should expose service readiness, capability inventory digest, task count/state, approval queue, current resource budget, sandbox backend status, event source coverage, and recent sanitized errors. Do not expose secrets, raw model reasoning, complete command output, private file paths or screen content by default. Owner can opt to inspect a specific task's detailed evidence from the Island.

## 19. Test strategy and measurable acceptance

Every milestone adds unit, integration, adversarial and recovery tests. Test fakes cannot establish OS security; sandbox/container/keyboard/capture acceptance also needs host-level tests on the actual Windows/WSL setup.

Cross-cutting acceptance criteria:

- Unknown/duplicate/mismatched capability identity denies 100% of attempts in deterministic tests; registration replacement cannot change policy.
- Schema rejects unknown keys, invalid types, oversized values, traversal/resource escapes, and stale digests before handler invocation.
- Approval grant digest changes on any target, argument, capability version or policy epoch change; grant is one-use and expires; approval service down fails closed.
- No model prompt can directly mark approval complete or mutate policy.
- Cancellation/deadline reaches child process/container and returns within configured grace plus cleanup bound; ambiguous side effects are `unknown_outcome` and never replay automatically.
- Sandbox tests prove no home/credential mount, no default network, non-root identity, process/memory/CPU/disk/output bounds, and cleanup after success/failure/cancel. Escape tests run only in a disposable test host.
- Parallel scheduler never runs tasks with conflicting write locks concurrently; worker limits hold under load; one task cancellation does not cancel unrelated work.
- Verifier distinguishes failed command, successful command but unmet postcondition, and verified postcondition; model text cannot override result.
- Island disconnect/reconnect resumes event cursor without duplicate execution; an expired approval remains expired.
- Screen tests assert exactly one capture per explicit request, repeated captures require new requests, no background change detection exists, selected scope is honored, the transient indicator/cancel-discard controls work, and Sentinel events cannot invoke capture.
- Sentinel fixtures distinguish observed fact, suspicious indicator and confirmed OS-product detection; source loss reports coverage gap, not “clean.”
- Test suite includes deterministic synthetic data and never reads personal recordings or production secrets.

## 20. Implementation roadmap

Milestones are intentionally small; do not start later milestones until earlier acceptance criteria pass. Existing systems continue through compatibility adapters until the new contract is proven.

### M0 — Preserve and baseline security work

**Scope:** keep Security Milestone 1 file-list scope validation and duplicate rejection intact; run the existing Python suite; record the working-tree diff; add no broader changes.
**Acceptance:** current regression tests pass; no backup is altered; API/tool behavior remains compatible; security edits are reviewed and committed only through the owner's release process.

### M1A — Capability identity, canonical manifests, and instance-owned registry

**Implement:** stable immutable capability IDs/versioning; canonical manifest serialization and manifest digests; recursively immutable manifest/schema values; instance-owned registry snapshots with duplicate/version rejection. Manifest digests are computed from canonical manifest content, and changed content produces a different digest. M1A does not establish supplied-digest verification or trusted provider-artifact integrity verification for current legacy providers; their provenance remains unverified. Before verified provider-integrity claims are made, define a reproducible provider artifact/package boundary that accounts for relevant dependencies, native extensions, installed-package provenance, and external executable provenance. This is a contract and registry foundation only.

**No premature behavior changes:** do not route live model calls, permission decisions or execution through the new manifests in M1A. Keep the current tool descriptions, current runtime registry, policy decisions and execution paths unchanged. Run the new catalog in tests or read-only shadow mode and compare its inventory against the current active tools.

**Python:** manifest parser/canonicalizer, immutable value representation, registry type, inventory reporting. **No C++/Rust required.**

**Acceptance:** the descriptive tool inventory maps to unique stable IDs; canonical bytes and manifest digests are deterministic across repeated runs; changed manifest content produces a different digest; nested manifest values cannot be mutated after load; duplicate IDs/versions, malformed input and incompatible versions fail explicitly; each LilaCore/runtime instance receives a distinct registry; current behavior and all existing Harness/security tests remain unchanged and pass. M1A computes manifest digests but does not verify caller-supplied digests or establish verified provider-artifact integrity for legacy tools. Legacy consumer-exposure metadata is descriptive: future consumers must use an explicit reviewed allowlist and must never expose every registered entry by default.

### M1B — Execution context and compatibility adapter

**Implement:** application-level `ExecutionContext`, scoped resolved resources, request/decision/result types, and an adapter that can represent existing `Tool`/`ToolArg` calls under M1A manifests. Document and test that this context is not a same-process sandbox. Keep `HarnessExecutor` as the live executor while building the adapter in tests/shadow mode.

**No premature behavior changes:** do not silently change active capability exposure, authorization policy, call parsing, tool execution order, or externally visible results in M1B. A separately reviewed cutover milestone must explicitly switch live execution and prove parity before removing the legacy path.

**Python:** context types, validation adapter, parity/shadow comparison tests. **No C++/Rust required.**

**Acceptance:** context is never model-serializable or user-constructible through tool arguments; adapter preserves current validated arguments/results and decisions in parity tests; denied/unknown calls stay denied; malformed or missing context fails safely in the adapter; current Harness and seven Milestone 1 security regressions remain green; running production behavior is unchanged.

### M2 — Permission kernel and interactive approval protocol

**Implement:** effect/resource policies, exact canonical target resolution, grant digest and expiry, nonce-bound one-use approvals, desktop approval cards and fail-closed disconnected behavior. Preserve current daemon denial behavior until approval UI has end-to-end tests.

**Python:** policy/evaluation and approval broker. **C#/.NET:** authenticated Island approval UI/protocol.

**Acceptance:** target/arg/version/policy changes invalidate approval; one grant authorizes one operation; daemon/desktop outage denies; no model text can approve; loopback credential remains private; integration test traces prompt → explicit owner action → exact execution.

### M3 — Execution isolation and bounds

**Implement:** fixed argv process runner, process-tree cancellation, timeouts, output caps, resource leases, backend interface and a sandbox backend selected only after the read-only host assessment and owner review. Remove `shell=True` from high-risk/current screen code as part of replacing unsafe entrypoints, not by exposing them further. Implement artifact collection and owner-reviewed patch staging.

**Python:** broker/adapters. **OS backend:** existing OCI/WSL/Windows isolation facilities; do not require Rust. **C#/.NET:** Windows Job Object integration only where desktop-owned processes need it.

**Acceptance:** sandbox-required tasks fail before execution without strong isolation; egress is off by default; isolation/limits and cleanup are host-tested; timeout/cancel tests terminate descendants; artifacts do not contain detected credentials; project checkout is unchanged until promotion. Backend choice has a recorded compatibility/resource assessment and owner decision; no host changes were made merely to make a candidate fit.

### M4 — Independent observation, verification, and trace store

**Implement:** evidence references, observer/verifier contract, structured event journal, event correlation and privacy/retention settings. Keep existing logs readable and non-destructive.

**Python:** event/state store and verifiers. **C#/.NET:** task/evidence viewer. SQLite is an implementation option behind an interface, not a new service requirement.

**Acceptance:** tests separate exit status from postcondition; events correlate through action/approval/evidence; private payload is absent by default; audit storage failure blocks designated sensitive operations.

### M5 — Durable task orchestration and bounded parallelism

**Implement:** DAG schema/state machine, checkpointing, retry/idempotency policy, canonical resource locks, Git worktree manager, worker pool, queue quotas and recovery after daemon restart.

**Python:** scheduler/state transitions; C# only renders/control commands.

**Acceptance:** independent jobs run concurrently up to configured budget; conflicting writes serialize; restart recovers safe tasks and marks uncertain effects accurately; cancellation is scoped; resource ceilings hold; no unbounded loop or hidden job.

### M6 — Asynchronous interaction service and first functional Island increment

**Implement:** versioned task/event API, cursor/replay, reconnect, task cancellation, approval and notification messages; current WinForms presentation first, maintaining replaceable Core. Functional edge presence and voice reliability precede styling.

**C#/.NET:** API models/client, lifecycle UI, keyboard/voice/task state and presentation adapter. **Python:** event/task endpoints and event publisher.

**Acceptance:** existing voice start/stop/cancel works; new events replay without duplicate tasks; UI shows disconnected state; Right Ctrl and Pause behavior remain compatible; close hides while Exit releases managed resources; no API LAN bind.

### M7 — Screen capture and visual perception (explicit request only)

**Implement:** remove/disable unsafe legacy `screen_capture`; user-picked window/region capture; transient image object; indicator, pause/stop/discard; separate vision, OCR/UIA, and computer interaction capabilities.

**C#/.NET:** native Windows capture picker/UI and indicator. **Python:** typed observation routing and model adapter. **Vision runtime:** selected optional specialist backend.

**Acceptance:** no screenshot occurs from Sentinel, model request alone, or background task; one explicit user gesture captures only selected scope; no persistence by default; controls and expiry function; stale-image action is revalidated; measured T450s memory/latency remains within owner-set budget.

### M8 — Sentinel read-only telemetry and triage

**Implement:** opt-in event source discovery, coverage reporting, Windows security/Defender/firewall/process/device/resource collectors, fact/indicator/threat vocabulary and alert tiers. No autonomous remediation.

**C#/.NET:** Windows event/Defender collectors where it fits the user-session boundary. **Python:** normalized event policy, Lila health and triage workflows. Use OS integrations, not custom antivirus.

**Acceptance:** synthetic source tests verify evidence, severity/confidence separation, gaps and alert routing; all actions are read-only; no screen capture; unavailable permissions produce coverage gaps; hardware/Windows version matrix recorded.

### M9 — Ember integration and model federation

**Implement:** adapter only after verifying Ember's actual API, identity, data model, permissions, retention and deployment. Add model router/leases and specialist interfaces with local-first data policy.

**Python:** adapters/router. **C++:** existing engine remains optional inference implementation only. **Rust:** defer absent measured need.

**Acceptance:** memory failure gracefully degrades; retrieved memory has provenance and cannot affect authority; model routing obeys egress policy and measured resource budgets; no simultaneous model load above ceiling.

### M10 — Controlled capability learning and owner promotion

**Implement:** quarantined candidate catalog, provenance, tests, benchmark/eval/security review, owner-reviewed install, digest/policy versioning and rollback.

**Python:** candidate workflow and report generation; sandbox backend executes experiments. **C#/.NET:** review/approval screens.

**Acceptance:** candidate cannot execute in production before explicit promotion; provenance and tests are required; failed promotion restores prior trusted catalog; generated code cannot edit live policy or grant itself authority.

## 21. First implementation milestone recommendation

Start with **M1A: Capability identity, canonical manifests, and instance-owned registry**, while preserving the just-completed file-list and duplicate-registration fixes. M1A is read-only/shadow-only and makes no runtime behavior change. Follow with M1B only after M1A acceptance; it adds the application-level execution context and compatibility adapter, also without switching live execution. These foundations enable exact policy binding without making the current UI or model a trust dependency.

Before M1A code, separately review and version the pending Security Milestone 1 work through the normal release process. M1A/M1B should not combine approval UI, new parallel execution, screen capture, Sentinel or Ember integration. Their completion gate is stable identity and declarative contracts for active tools, with current execution and behavior unchanged and all existing tests green.

## 22. Unresolved owner decisions

1. Which sandbox backend is available and acceptable on the T450s Windows edition/WSL installation (rootless OCI runtime, disposable WSL distro, Windows Sandbox/Hyper-V, or a combination)? What maximum memory, disk and runtime budget should it use?
2. What is the exact current Ember service/API contract, authentication model, data lifecycle and integration readiness? No active adapter was verified in this repository.
3. Which data categories may ever leave the machine for optional remote model inference, if any?
4. What approval timeout and authentication UX should the Island use, and should approval require Windows Hello or only an explicit signed-in desktop action?
5. Which exact OS telemetry sources and Windows permissions are acceptable for Sentinel, and which directories (if any) should be monitored for incoming files?
6. What are the retention periods for interaction text, voice recordings/transcripts, screenshots, Sentinel events, task artifacts and audit records? Current voice data has no automatic rotation.
7. What are acceptable initial alert tiers and allowed low-risk proactive recommendations? Security-affecting actions remain owner-approved.
8. Should the first Island implementation stay WinForms with DWM backdrop, or move to WinUI 3 after a focused packaging and accessibility prototype?
9. Which project-owned sandbox toolchains and dependency caches should be allowed for coding tasks, and how should offline dependency acquisition be reviewed?

These questions do not block M1A or M1B. The sandbox decision is blocked pending a read-only host compatibility/resource assessment. The remaining questions block the corresponding memory, remote-model, Sentinel, retention, incoming-file monitoring, and visual-platform decisions.

## 23. Repository references inspected

The following are evidence for the compatibility statements above, not claims that the proposed vNext interfaces already exist:

- `src/core/lilacore.py`: `_boot_harness`, `think`, `_build_messages`, `_run_harness_cycle`, `_run_transformers_harness_cycle`, `_generate_gguf`, conversation/log handling.
- `src/harness/tools.py`: `Tool`, `ToolArg`, `ToolResult`, `ToolRegistry`, duplicate registration guard, call parsing.
- `src/harness/executor.py`: `validate_tool_arguments`, `HarnessExecutor.process`, permission handling, result formatting, `_log`.
- `src/harness/permissions.py`: `POLICIES`, `policy_for`, `PermissionManager.authorize`, `authorize_with_context`, `resolve_file_list_scope` (Security Milestone 1 working-tree changes).
- `src/harness/system_tools.py`: filesystem, shell, memory placeholders, schedule and system tool registrations.
- `src/harness/extended_tools.py`: network, device, notification, clipboard, power, legacy screen capture and tool registration.
- `src/workstation/tools.py`, `src/workstation/registry.py`: optional read-only Workstation metadata integration and its fixed/validated registry boundary.
- `src/core/voice.py`: capture/transcription/session lifecycle; `src/daemon/service.py`: `LilaDaemon`, `_make_api_handler`, authenticated loopback service and voice routes.
- `windows/Lila.Desktop/MainForm.cs`, `Program.cs`, `Wsl/ManagedWslKeepAlive.cs`, `Settings/`, `Startup/`: current tray UI, startup, settings and managed WSL lifecycle.
- `windows/Lila.Desktop.Core/Api/LilaApiClient.cs`, `Api/LilaApiModels.cs`, `Voice/VoiceSessionController.cs`, `Wsl/WslLifecycleSupervisor.cs`, `Keyboard/`: typed client, voice, lifecycle and key behavior.
- `windows/Lila.Desktop.Tests/`: current API/WSL, keyboard/voice, shortcut safety and lifecycle automated tests. These tests do not establish real ThinkPad hardware acceptance.
- `docs/LILA_ARCHITECTURE.md`, `docs/LILA_VOICE_ARCHITECTURE.md`, `docs/LILA_SERVICE_OPERATIONS.md`, `docs/WINDOWS_CLIENT_INTEGRATION.md`, `docs/voice-input/`: current operational and voice behavior documentation.
