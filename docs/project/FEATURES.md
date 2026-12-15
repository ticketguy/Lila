# Lila Feature & Runtime Behavior Inventory (Code Truth)

**Baseline:** Verified directly against source code and automated test suites on **2026-11-13**.  
**Status Rule:** `IMPLEMENTED AND VERIFIED` means the behavior is present in code and verified by tests/runtime inspection. Milestone owner acceptance is tracked separately in [ROADMAP.md](ROADMAP.md).

---

## 1. Subsystem Feature Matrix

### 1.1 Core Intelligence & Model Runtime (`src/core/`)

| Feature | Actual Runtime Behavior | Status | Source Evidence | Current Limits |
|---|---|---|---|---|
| **Local model loading (`LilaCore.boot`)** | Resolves model path from CLI/env (`LILA_GGUF_PATH`, `LILA_MODEL_PATH`) or default `<workspace>/models/qwen3-0.6b-q4_k_m.gguf` (fallback `~/.lila/`). Loads GGUF via `llama-cpp-python` (`n_ctx=4096`, `n_threads=4`, `n_gpu_layers=0`) or local HF directory via `transformers` (`local_files_only=True`). Remote HF IDs are rejected unless `--allow-remote-model` is explicitly passed. | **IMPLEMENTED AND VERIFIED** | `src/core/lilacore.py:92-215`; `tests/test_model_loading_security.py` | Single model per process enforced by `runtime_lock.py` (`fcntl.flock` on `<workspace>/logs/runtime/model.lock`). |
| **3-round tool-call loop (`LilaCore.think`)** | Builds prompt (`[SYSTEM]`, `[TOOLS]`, last 6 history turns, `[USER]`), generates response, strips `<think>...</think>` blocks, parses `<tool_call>` JSON/XML/legacy calls, dispatches through `HarnessExecutor.process()`, and feeds results back into context for up to 3 rounds. | **IMPLEMENTED AND VERIFIED** | `src/core/lilacore.py:258-420`; `tests/test_execution_authority.py` | Synchronous/sequential execution; no durable task queue (`M5`). |
| **Interaction logging & privacy** | Appends JSONL records to `<workspace>/logs/interactions.jsonl` with directory mode `0700` and file mode `0600` (`src/core/private_storage.py`). | **IMPLEMENTED AND VERIFIED** | `src/core/lilacore.py:422-442`, `src/core/private_storage.py` | Logs retain raw user and assistant text (including normal voice transcripts); no automatic rotation. |
| **Personality & cognitive research** | `src/core/personality.py` defines `PersonalityCore` and `TrustLevel`; `src/cognitive/` (`fast_loop.py`, `consolidation.py`, `emergence.py`) and `src/training/` contain experimental code. | **RESEARCH / NOT WIRED** | `src/core/personality.py`, `src/cognitive/`, `src/training/` | Not called on the active `LilaCore.think()` path. |

### 1.2 Harness vNext, Permissions & Approval Lifecycle (`src/harness/`)

| Feature | Actual Runtime Behavior | Status | Source Evidence | Current Limits |
|---|---|---|---|---|
| **Capability manifests & instance catalog (`M1A`)** | Converts legacy `Tool` definitions into frozen `CapabilityManifest` objects with canonical JSON SHA-256 digests in an instance-owned `CapabilityRegistry`. | **IMPLEMENTED AND VERIFIED** (Pending Owner Acceptance) | `src/harness/capabilities.py`; `tests/test_capability_*.py` (34 tests) | Descriptive catalog; legacy `ToolRegistry` singleton (`tools.py`) still holds handler references at boot. |
| **Execution context & legacy adapter (`M1B`)** | `ExecutionContextIssuer` issues non-serializable `ExecutionContext` tokens bound to validated arguments and policy results. | **IMPLEMENTED AND VERIFIED** (Pending Owner Acceptance) | `src/harness/execution_context.py`, `legacy_adapter.py`; 25 tests | Application-level token inside one Python process, not an OS sandbox. |
| **Production shadow observation (`M2A`)** | Evaluates `PermissionDecisionEvaluator` in shadow mode on every `HarnessExecutor.process()` call and stores up to 256 payload-free observations without affecting live allow/deny outcomes. | **IMPLEMENTED, VERIFIED, OWNER-ACCEPTED** | `src/harness/permission_decisions.py`, `executor.py`; `tests/test_permission_decisions_runtime.py` (13 tests) | Observational only. |
| **Typed policy evaluation (`M2B Step 1`)** | `PermissionManager.evaluate_for_executor()` returns a sealed `PolicyEvaluationResult` (`ALLOW`, `DENY`, `REQUIRE_APPROVAL`, `UNAVAILABLE`) with `PolicyReasonCode` and risk tier. | **IMPLEMENTED, VERIFIED, OWNER-ACCEPTED** | `src/harness/permissions.py`; `tests/test_policy_evaluation.py` (8 tests) | `policy_revision` is `None`; `Step 5` freshly re-evaluates policy before consumption. |
| **Immutable pending invocation (`M2B Step 2`)** | `PendingInvocationRegistry` stores up to 64 concurrent `REQUIRE_APPROVAL` invocations (`60s` default lifetime) with deep-frozen argument snapshots and resolved `TargetBinding`. | **IMPLEMENTED, VERIFIED, OWNER-ACCEPTED** | `src/harness/pending_invocations.py`; `tests/test_pending_invocations.py` (17 tests) | In-memory only; terminal records require explicit `release_terminal()`. |
| **Exact-operation approval grant (`M2B Step 3`)** | Issues at most one `ApprovalGrant` per pending invocation, binding invocation ID, manifest digest, argument digests, target digest, and expiry into a 64-hex-char `operation_digest`. | **IMPLEMENTED, VERIFIED, OWNER-ACCEPTED** | `src/harness/approval_grants.py`; `tests/test_approval_grants.py` (7 tests) | Data-only binding record; does not authorize dispatch by itself. |
| **Challenge & HMAC decision verifier (`M2B Step 4`)** | `ApprovalAuthenticator` issues a 256-bit random challenge nonce (`60s` lifetime) and verifies explicit `APPROVE`/`REJECT` HMAC-SHA-256 proofs under the owner secret. | **IMPLEMENTED, VERIFIED, OWNER-ACCEPTED** | `src/harness/approval_authentication.py`; `tests/test_approval_authentication.py` (16 tests) | Application-level verifier; relies on `OIA` for secret protection. |
| **One-use consumption & async continuation (`M2B Steps 5–6`)** | `ApprovalContinuationService` suspends `REQUIRE_APPROVAL` calls at `HarnessExecutor.process()`, burns each challenge once, freshly re-evaluates policy/manifest/target/lifecycle, transitions to `CONSUMED`, and dispatches the handler once. | **IMPLEMENTED AND VERIFIED** (Pending Owner Acceptance) | `src/harness/approval_continuation.py`, `executor.py`; `tests/test_approval_continuation.py` | In-memory only; standalone `lila.py` CLI passes no service so CLI approvals fail closed (`UNAVAILABLE`). |
| **TOCTOU-resistant `VerifiedFileHandle` (`file_read`)** | `FileReadExecutionTargetAdapter` walks every path component from `/` using `O_RDONLY | O_DIRECTORY | O_NOFOLLOW`, opens the leaf with `O_PATH | O_NOFOLLOW`, re-opens via `/proc/self/fd/N`, and verifies `dev`/`ino`/`mode`/`size`/`mtime_ns`/`ctime_ns` before and after reading. | **IMPLEMENTED AND VERIFIED** | `src/harness/file_target_verification.py`, `system_tools.py:30-80`; `tests/test_oia_approval_integration.py` | Linux/WSL-specific (`O_PATH` + `/proc/self/fd`); currently applied to `file_read`. |

### 1.3 Owner Identity & Authentication (`src/oia/` & `src/daemon/oia_harness.py`)

| Feature | Actual Runtime Behavior | Status | Source Evidence | Current Limits |
|---|---|---|---|---|
| **Local owner enrollment (`src.oia.cli`)** | `python -m src.oia.cli` (or foreground daemon TTY) enrolls a single local owner profile, generating a 32-byte random secret wrapped with **Argon2id** (`64 MiB`, `t=3`, `p=2`, 16-byte salt) + **AES-256-GCM** (12-byte nonce) in `~/.local/share/lila/owner/credential.json` (`0600`). | **IMPLEMENTED AND VERIFIED** | `src/oia/credentials.py`, `src/oia/cli.py`; `tests/test_oia_credentials.py` | No remote/HTTP bootstrap; no phrase rotation or recovery codes yet. |
| **Typed Owner Phrase approval (`M2B Step 7`)** | Island prompts for the masked Owner Phrase (`OwnerPhrasePrompt`) and posts to `POST /owner/approvals/{id}/decision`. Daemon verifies phrase via OIA (rate-limited: 5 failures in 60s → 30s lockout), generates the Step 4 HMAC proof in-process, and triggers Steps 5–6 continuation. | **IMPLEMENTED AND VERIFIED** (Partial across catalog) | `src/oia/service.py`, `src/daemon/oia_harness.py`, `MainForm.cs:1078-1121`; `tests/test_daemon_approvals.py` | Only `file_read` and `file_list` have `reviewed=True` display contracts (`approval_ready=True`). `bash` has `reviewed=False` and other approval tools lack target resolvers. |
| **Private spoken Owner Phrase approval** | `POST /owner/approvals/{id}/voice/start` and `/stop` record a private utterance via `LilaVoice.start_private_session()` (no `.transcript.txt`, WAV unlinked in `finally`), transcribe with Parakeet, and check `<Owner Phrase> + <approve/reject> + <6-digit challenge code>`. | **IMPLEMENTED IN CODE; DISABLED BY POLICY GATE** | `src/vtalks/session.py:187-271`, `src/oia/service.py:310-385`, `src/daemon/service.py:424-498` | Disabled by default (`spoken_owner_phrase_live_verified=False`) until verified with a consented live owner voice recording. |

### 1.4 Lila vTalks (`src/vtalks/`)

| Feature | Actual Runtime Behavior | Status | Source Evidence | Current Limits |
|---|---|---|---|---|
| **Completed-utterance capture & Parakeet ASR** | Captures `16 kHz` mono `s16le` WAV via `parecord` (up to `120s`), validates WAV header/data, runs `parakeet-cli` (`ggml-parakeet-tdt-0.6b-v3-q4_k.bin`, `--no-gpu`, 2 threads, `180s` timeout), saves `<wav>.transcript.txt` (`0600`), and passes unmodified stdout to `LilaCore.think()`. | **IMPLEMENTED AND VERIFIED** | `src/vtalks/{capture,asr,session,storage}.py`; `tests/test_voice_input.py`, `tests/test_service_voice_api.py` | No streaming ASR, VAD, barge-in, or TTS (`speak()` prints to stdout). |

### 1.5 Daemon API & Mutual TLS Transport (`src/daemon/`)

All 14 HTTP routes bind to `127.0.0.1:8765`, require **mutual TLS (TLS 1.2+, `CERT_REQUIRED`, pinned client cert SHA-256)** AND **`Authorization: Bearer <LILA_API_TOKEN>`**, and reject bodies `> 1,000,000` bytes:

| Method & Route | Purpose |
|---|---|
| `GET /health` & `GET /status` | Returns daemon status, `ready`, `voice_ready`, and loaded model name. |
| `POST /chat` | Runs `LilaCore.think(text)` and returns `{response, tool_results, tool_results_omitted, pending_approvals}`. |
| `GET /voice/status` | Returns current `vTalks` session state (`idle`, `recording`, `transcribing`, `cancelling`, `completed`, `cancelled`, `failed`, `timed_out`). |
| `POST /voice/start` | Starts an ordinary `vTalks` microphone capture session and returns `session_id` (HTTP 409 if busy). |
| `POST /voice/stop` | Stops capture, runs Parakeet ASR, routes transcript to `LilaCore.think()`, and returns transcript + response. |
| `POST /voice/cancel` | Cancels active capture/transcription without delivering transcript to `LilaCore`. |
| `GET /approvals` | Lists active pending approval requests with redacted arguments and target descriptors. |
| `GET /approvals/{id}` | Returns detailed pending or terminal view (`approval_ready`, `voice_challenge_code`, `remaining_seconds`, etc.). |
| `GET /approvals/{id}/status` | Read-only status poll (`pending`, `approved`, `rejected`, `expired`, `cancelled`, `invalidated`, `failed`, `unavailable`). |
| `POST /approvals/{id}/decision` | Low-level Step 4 proof-carrying decision endpoint (returns HTTP 403 `approval.owner_authentication_required` if `proof` is omitted). |
| `GET /owner/authentication/status` | Returns OIA enrollment and provider availability (`typed_phrase`, `spoken_phrase`, etc.). |
| `POST /owner/approvals/{id}/decision` | Verifies typed Owner Phrase via OIA, generates Step 4 HMAC proof in-process, and executes Steps 5–6 continuation. |
| `POST /owner/approvals/{id}/voice/start` | Starts a private OIA voice capture session bound to `(invocation_id, challenge_id)`. |
| `POST /owner/approvals/{id}/voice/stop` & `/cancel` | Stops/cancels private OIA capture; `/stop` transcribes privately and verifies spoken phrase + decision + 6-digit challenge code. |

---

## 2. Complete Inventory of Registered Tools (42 Tools)

At boot, `LilaCore._boot_harness()` registers **36 default tools** (`22` in `src/harness/system_tools.py` + `14` in `src/harness/extended_tools.py`) plus **6 optional workstation tools** (`src/workstation/tools.py` when `LILA_WORKSTATION_ENABLED=1`).

| Category | Tools | Policy Disposition (`PermissionManager`) | Production Execution Behavior Today |
|---|---|---|---|
| **Auto-Allowed System & Extended Tools (14)** | `file_list` (inside workspace), `file_search`, `process_list`, `system_info`, `schedule_list`, `web_search`, `clipboard_get`, `screen_capture`, `audio_control` (`status`/`volume`), `network_info`, `bluetooth_control` (`status`/`scan`), `serial_ports`, `usb_devices`, `camera_capture` (`list`) | `ALLOW` (Low Risk) | **Executes immediately** via `HarnessExecutor.process()`. |
| **Auto-Allowed Workstation Tools (6, opt-in)** | `workstation_overview`, `workstation_list_categories`, `workstation_list_workspaces`, `workstation_get_workspace`, `workstation_intake_settings`, `workstation_software_settings` | `ALLOW` (Low Risk) | **Executes immediately** when `LILA_WORKSTATION_ENABLED=1`; reads only `/mnt/c/Workstation/00_Command_Center/PROJECT_REGISTRY.json`. |
| **Auto-Allowed Safe Workspace File Reads (`file_read`)** | `file_read` on non-sensitive paths inside `<workspace>` | `ALLOW` (Low Risk) | **Executes immediately** using `FileReadExecutionTargetAdapter` (`VerifiedFileHandle` with `O_PATH \| O_NOFOLLOW`). |
| **Approval-Ready Tools with Reviewed Target & Display Contracts (2)** | `file_read` (outside workspace or sensitive filenames like `.env`, `*secret*`, `*token*`, `*key*`), `file_list` (outside workspace) | `REQUIRE_APPROVAL` (Medium/High Risk) | **Suspends as `PENDING` (`approval_ready=True`)** when OIA owner profile is enrolled. Can be approved from Lila Island via Owner Phrase; `file_read` dispatches via `VerifiedFileHandle`. |
| **Approval-Suspended Tool with Unreviewed Display (1)** | `bash` | `REQUIRE_APPROVAL` (High Risk) | **Suspends as `PENDING` (`approval_ready=False`)**. Target resolver is registered with `reviewed=False`, so Island disables the Approve button; direct API approval is still possible with valid OIA phrase. |
| **Approval-Required Tools Missing Target Resolvers (20)** | `file_write`, `process_kill`, `app_launch`, `schedule_add`, `schedule_remove`, `web_fetch`, `clipboard_set`, `audio_control` (`mute`/`unmute`), `notify`, `wifi_control`, `bluetooth_control` (`connect`/`disconnect`), `serial_send`, `gpio_control`, `i2c_transfer`, `spi_transfer`, `camera_capture` (`photo`), `power_control`, `service_control`, `package_install`, `archive_control` | `REQUIRE_APPROVAL` (Medium/High Risk) | **Fails closed (`UNAVAILABLE` — `target.resolver_missing`)** in production because no target resolver is registered in `src/daemon/oia_harness.py`. |
| **Hard-Denied Memory Tools (2)** | `memory_store`, `memory_recall` | `DENY` (`MEMORY_OPERATIONS_DISABLED`) | **Always denied** pending `M9` Ember integration. |
