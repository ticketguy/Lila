# Lila Requirements Register

**Status:** Architecture-level traceability baseline (verified **2026-11-13**). Requirements marked `PROPOSED` or `DECISION` do not authorize implementation outside the active milestone.  
**Related:** [ARCHITECTURE.md](ARCHITECTURE.md) · [ROADMAP.md](ROADMAP.md) · [WORKSTREAMS.md](WORKSTREAMS.md) · [FEATURES.md](FEATURES.md)

---

## 1. Status Vocabulary

- **VERIFIED; OWNER-ACCEPTED** — Implemented, verified by tests/runtime, and explicitly accepted by the owner.
- **IMPLEMENTED & VERIFIED** — Implemented and verified by automated tests (`unittest` / `dotnet test`), pending owner acceptance.
- **BASELINE** — Foundational behavior or constraint active in the current repository.
- **PARTIAL** — Implemented for a subset of capabilities or routes; full acceptance criteria remain open.
- **PROPOSED** — Target requirement for a future milestone (`M3–M10`).
- **DECISION** — Requires an explicit owner decision before implementation can be bounded.
- **RESEARCH** — Exploratory work outside the production dependency path.

---

## 2. Requirements Matrix (`REQ-*`)

| ID | Requirement | Owner / Workstream | Milestone | Status | Minimum Measurable Acceptance |
|---|---|---|---|---|---|
| `REQ-CORE-01` | Route typed and voice-transcribed user turns through the same `LilaCore.think()` path. | Core / `WS-CORE` | Baseline; `M6` | **BASELINE** | Integration tests prove CLI, `/chat`, and `/voice/stop` reach `LilaCore.think()` with unchanged text. |
| `REQ-CORE-02` | Treat model output as untrusted proposals, never as authority or owner approval. | Core + Harness / `WS-SEC` | `M2` | **BASELINE** | Forged model approval/context fields are rejected on every entry path. |
| `REQ-CORE-03` | Keep configured local inference the default; missing local dependencies fail clearly without implicit remote fallback/download. | Core / `WS-CORE` | Baseline | **BASELINE** | `tests/test_model_loading_security.py` proves local-only default and zero implicit remote downloads. |
| `REQ-CORE-04` | Define replaceable model-runtime interfaces and bounded single-model lifecycle/resource use. | Core / `WS-CORE` | `M5`/`M9` | **PARTIAL** | `runtime_lock.py` enforces single-model process lock; full multi-target resource budget awaits `M5`/`M9`. |
| `REQ-CORE-05` | Never send private user/project data to a remote model without explicit opt-in and policy. | Core / `WS-SEC` | `M9` | **PROPOSED** | Routing tests deny remote calls by default and enforce data-class policy. |
| `REQ-CORE-06` | Preserve conversation continuity without treating generated summaries as verified facts. | Core / `WS-CORE` | `M5` | **PROPOSED** | Restart/checkpoint tests preserve provenance and uncertainty. |
| `REQ-HARN-01` | Give each capability a stable identity, version, typed schema, and canonical integrity digest. | Harness / `WS-HARN` | `M1A` | **IMPLEMENTED & VERIFIED** | `tests/test_capability_manifests.py` & `test_capability_registry.py` (34 tests pass); pending owner acceptance. |
| `REQ-HARN-02` | Keep capability catalog ownership scoped to a `LilaCore`/Harness instance. | Harness / `WS-HARN` | `M1A` | **PARTIAL** | `CapabilityRegistry` is instance-owned per `LilaCore`; legacy `ToolRegistry` singleton remains until `M2` transition. |
| `REQ-HARN-03` | A capability description never grants permission. | Harness / `WS-SEC` | `M1A–M2` | **BASELINE** | Registration/discovery cannot dispatch; unknown IDs deny. |
| `REQ-HARN-04` | Bind execution context to a trusted issuer, invocation, validated arguments, and one policy result. | Harness / `WS-HARN` | `M1B` | **IMPLEMENTED & VERIFIED** | `tests/test_execution_context.py` passes; model/user cannot serialize or substitute context. |
| `REQ-HARN-05` | Retain a compatibility adapter without changing legacy behavior until reviewed migration. | Harness / `WS-HARN` | `M1B` | **IMPLEMENTED & VERIFIED** | `tests/test_legacy_adapter.py` passes across valid, invalid, denied, and unknown calls. |
| `REQ-HARN-06` | Maintain one live authorization and dispatch authority across CLI, daemon, voice, and Island. | Harness / `WS-SEC` | `M2` | **BASELINE** | `tests/test_execution_authority.py` proves one authorization boundary and no direct handler bypass. |
| `REQ-HARN-07` | Produce typed `ALLOW`, `DENY`, `REQUIRE_APPROVAL`, and `UNAVAILABLE` policy outcomes. | Policy / `WS-SEC` | `M2B Step 1` | **VERIFIED; OWNER-ACCEPTED** | `tests/test_policy_evaluation.py` (8 tests) passes; malformed/unknown policies fail closed. |
| `REQ-HARN-08` | Resolve and bind exact canonical target and final validated arguments at authorization and dispatch. | Policy + Broker / `WS-SEC` | `M2B`/`M3` | **PARTIAL** | `file_read` (`VerifiedFileHandle` `O_PATH \| O_NOFOLLOW`) and `file_list` have reviewed target resolvers; `bash` is unreviewed; 20 approval tools lack resolvers and fail closed (`UNAVAILABLE`). |
| `REQ-HARN-09` | Represent pending approval invocations immutably with bounded lifecycle and explicit terminal release. | Harness / `WS-SEC` | `M2B Step 2` | **VERIFIED; OWNER-ACCEPTED** | `tests/test_pending_invocations.py` (17 tests) passes. |
| `REQ-HARN-10` | Bind approval grants to one invocation, capability/version, exact target, arguments, policy, and expiry. | Harness / `WS-SEC` | `M2B Step 3` | **VERIFIED; OWNER-ACCEPTED** | `tests/test_approval_grants.py` (7 tests) passes; no grant alone dispatches. |
| `REQ-HARN-11` | Authenticate explicit owner approval or rejection with a fresh challenge bound to the exact operation. | Harness + OIA / `WS-SEC` | `M2B Step 4` | **VERIFIED; OWNER-ACCEPTED** | `tests/test_approval_authentication.py` (16 tests) and `test_oia_approval_integration.py` pass. |
| `REQ-HARN-12` | Enforce one-use consumption, expiry, replay rejection, and invalidation on policy/target drift. | Harness / `WS-SEC` | `M2B Step 5` | **IMPLEMENTED & VERIFIED** | `tests/test_approval_continuation.py` passes; pending owner acceptance. |
| `REQ-HARN-13` | Continue deferred work asynchronously only after verified approval and revalidation. | Harness / `WS-SEC` | `M2B Step 6` | **IMPLEMENTED & VERIFIED** | `HarnessExecutor.process()` suspends `REQUIRE_APPROVAL` and dispatches once after `Step 5`; pending owner acceptance. |
| `REQ-HARN-14` | Bound execution time, output, process trees, resource use, and cancellation. | Broker / `WS-EXEC` | `M3` | **PROPOSED** | Host tests prove limits, descendant cancellation, cleanup, and timeout outcomes. |
| `REQ-HARN-15` | Run generated/untrusted code only inside a suitable OS isolation boundary. | Broker / `WS-EXEC` | `M3` | **PROPOSED** | Host assessment verifies isolation; required-isolation jobs fail closed if unavailable. |
| `REQ-HARN-16` | Keep audit evidence structured, correlated, minimized, and governed by retention/failure policy. | Trace / `WS-VERIFY` | `M4` | **PARTIAL** | Redacted `logs/harness/executions.jsonl` (`0600`) exists; correlated trace store awaits `M4`. |
| `REQ-HARN-17` | Independently verify task postconditions; process exit alone is not task success. | Verifier / `WS-VERIFY` | `M4` | **PROPOSED** | Tests distinguish exit code from independently checked postconditions. |
| `REQ-HARN-18` | Persist task state/checkpoints and recover uncertain effects without duplicate execution. | Orchestrator / `WS-ORCH` | `M5` | **PROPOSED** | Crash/restart and idempotency tests prevent duplicate non-idempotent side effects. |
| `REQ-HARN-19` | Serialize conflicting resource writes and enforce bounded concurrency. | Orchestrator / `WS-ORCH` | `M5` | **PROPOSED** | Stress tests stay within worker/resource budgets and serialize conflicts. |
| `REQ-HARN-20` | Use staged, reviewable artifacts and explicit owner promotion for code changes. | Broker + Island / `WS-EXEC` | `M3`/`M10` | **PROPOSED** | Checkout remains unchanged before promotion; artifact and diff are inspectable. |
| `REQ-ISL-01` | Provide a versioned, authenticated local interaction contract over pinned mTLS. | Island + Daemon / `WS-ISLAND` | `M2B`/`M6` | **PARTIAL** | Mandatory mTLS (TLS 1.2+, SHA-256 cert pinning) + Bearer auth is implemented (`transport.py`, `LilaMutualTlsHandler.cs`); async event streaming awaits `M6`. |
| `REQ-ISL-02` | Show truthful task states, progress, errors, and disconnected/reconnect state matching `lila-island-preview.html`. | Island / `WS-ISLAND` | `M2B`/`M6` | **PARTIAL** | Polling status exists; full visual/feature alignment with HTML preview and `MainForm.cs:921` shortcut fix are in progress ([../LILA_ISLAND_SPEC.md](../LILA_ISLAND_SPEC.md)). |
| `REQ-ISL-03` | Present exact-operation approval details (`>= 200px`), countdown bar, and tucked toast, collecting authenticated owner intent. | Island + OIA + Harness / `WS-ISLAND` | `M2B Step 7` | **PARTIAL** | Typed Owner Phrase approval works over mTLS for `file_read`/`file_list`; card height (`>= 200px`), `.tbar` progress bar, and `#toast` tucked card are specified in [../LILA_ISLAND_SPEC.md](../LILA_ISLAND_SPEC.md). |
| `REQ-ISL-04` | Replay task events without duplicate task creation and support explicit cancellation. | Daemon + Core / `WS-ISLAND` | `M5`/`M6` | **PROPOSED** | Replay cursor, duplicate, and cancellation integration tests pass. |
| `REQ-ISL-05` | Preserve platform-specific client responsibilities behind replaceable Core/host contracts (`Lila Island` as reusable infra). | Platform / `WS-PLATFORM` | Cross-cutting | **PARTIAL** | `Lila.Desktop.Core` separates keyboard/voice/placement logic; `IIslandHost` UI shell extraction is specified in [../LILA_ISLAND_SPEC.md](../LILA_ISLAND_SPEC.md). |
| `REQ-VT-01..06` | Keep speech transcripts on the same Core/Harness path; require explicit capture; preserve raw ASR transcript; keep private OIA audio out of Core; separate TTS/streaming into future scoped milestones. | vTalks / `WS-VTALKS` | Baseline; future | **BASELINE** | `src/vtalks/` implements `parecord` + `parakeet-cli` and private OIA capture (`tests/test_voice_input.py`). |
| `REQ-SENT-01..05` | Opt-in, allowlisted, read-only telemetry with coverage/uncertainty reporting and zero remediation/actuation. | Sentinel / `WS-SENTINEL` | `M8` | **PROPOSED** | Default-off, allowlist, and findings-only tests. |
| `REQ-EMB-01..05` | Keep memory behind a reviewed adapter with provenance, consent, retention, and zero policy authority; keep memory-in-weights research separate. | Ember / `WS-MEMORY` | `M9` | **PROPOSED** | Memory tools remain `DENY` until Ember contract is verified. |
| `REQ-PLAT-01..05` | Keep Core/Harness contracts platform-neutral; isolate OS/audio/desktop/hardware behind adapters; treat WSL, `/mnt/c`, and native Linux storage according to their real permission semantics. | Platform / `WS-PLATFORM` | Cross-cutting | **PARTIAL** | `private_storage.py` verifies effective POSIX modes (`0700`/`0600`) and fails closed on unsupported mounts. |
| `REQ-HW-01..04` | Separate read-only hardware discovery from physical actuation; bind actuators to verified device identity, safe bounds, and emergency stop. | Hardware / `WS-HW` | Separately planned | **PROPOSED** | Legacy hardware stubs in `extended_tools.py` currently fail closed (`UNAVAILABLE`). |
| `REQ-RES-01..04` & `REQ-OPS-01..06` | Bound CPU/RAM/threads/timeouts; avoid duplicate model loads; keep credentials/private data out of logs (`0700`/`0600`); fail offline without implicit downloads. | Operations / `WS-OPS` | Cross-cutting | **BASELINE / PARTIAL** | Enforced by `runtime_lock.py`, `private_storage.py`, `approvals.py` redaction, and local-only model loading. |
| `REQ-RESR-01` | Keep Little Fig, CPU-native training, `engine/` C/ASM, and `src/cognitive/` experiments outside production dependencies. | Research / `WS-RESEARCH` | Outside `M0–M10` | **RESEARCH** | Isolated from `LilaCore` and `HarnessExecutor` runtime paths. |

---

## 3. OIA-01 Traceability Summary (`src/oia/`)

| OIA-01 Capability | Code Status & Verification Evidence | Remaining Gate for Full Acceptance |
|---|---|---|
| **Single local owner enrollment (`src.oia.cli`)** | **IMPLEMENTED & VERIFIED** — Local terminal/TTY enrollment only; no HTTP bootstrap route (`test_remote_owner_bootstrap_route_does_not_exist`). | Verify clean-install operator workflow on target host. |
| **Typed Owner Phrase (`Argon2id` + `AES-256-GCM`)** | **IMPLEMENTED & VERIFIED** — `argon2-cffi` and `cryptography` are installed in `environment/.venv`; `tests/test_oia_credentials.py` passes. | Add phrase rotation and recovery lifecycle. |
| **Pinned mTLS Transport (`Windows ↔ WSL`)** | **IMPLEMENTED & VERIFIED** — TLS 1.2+ with `CERT_REQUIRED`, client leaf SHA-256 allowlist, and pinned server SHA-256 (`src/daemon/transport.py`, `LilaMutualTlsHandler.cs`). | Live end-to-end verification with running `Lila.Desktop.exe`. |
| **OIA-to-Harness Proof Handoff & `VerifiedFileHandle`** | **IMPLEMENTED & VERIFIED** — `src/daemon/oia_harness.py` + `file_target_verification.py`; `13/13` tests in `test_daemon_approvals.py` and `test_oia_approval_integration.py` pass. | Expand reviewed target/display resolvers beyond `file_read` and `file_list`. |
| **Private Spoken Owner Phrase + 6-Digit Challenge** | **IMPLEMENTED IN CODE; GATED OFF** (`spoken_owner_phrase_live_verified=False`) — Uses `LilaVoice.start_private_session()` + `ParakeetTranscriber`. | Test and calibrate against a consented live owner voice recording. |
| **Speaker Verification, Biometrics/FIDO2, PIN & Recovery** | **NOT IMPLEMENTED / UNAVAILABLE** — Provider contracts report `unsupported` truthfully. | Future OIA phases after `M2B` acceptance. |
