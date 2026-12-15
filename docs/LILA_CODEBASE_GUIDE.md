# Lila Codebase Guide

**Related:** [Project Overview](project/PROJECT_OVERVIEW.md) · [Architecture](project/ARCHITECTURE.md) · [Feature & Tool Inventory](project/FEATURES.md) · [Lila Island Spec](LILA_ISLAND_SPEC.md)

---

## 1. Entry Points & Runtime Paths

### 1.1 Standalone CLI (`lila.py`)
- `python lila.py` (or `--voice` / `--check`): Acquires `<workspace>/logs/runtime/model.lock` (`src/core/runtime_lock.py`), constructs `LilaCore`, registers the 36 default tools (plus 6 workstation tools when `LILA_WORKSTATION_ENABLED=1`), loads the local GGUF/Transformers model, and runs an interactive text or push-to-talk loop calling `LilaCore.think()`.
- Note: Standalone CLI mode does not pass an `approval_service_factory` to `LilaCore`, so all `REQUIRE_APPROVAL` tools fail closed as `UNAVAILABLE` (the legacy `_approve_tool` function in `lila.py:16-45` is unused by `HarnessExecutor.process()`).

### 1.2 Headless / Foreground Daemon (`src/daemon/service.py`)
- `python -m src.daemon.service --headless --port 8765`: Acquires both `<workspace>/logs/runtime/daemon.lock` and `model.lock`, binds the **mutual TLS (`TLS 1.2+`, `ssl.CERT_REQUIRED`, pinned client cert SHA-256) + Bearer token** HTTP server to `127.0.0.1:8765` before model loading so clients can poll `/health`, and initializes `OwnerAuthenticationService` (`src/oia/`) + `build_approval_service()` (`src/daemon/oia_harness.py`).

### 1.3 Owner Enrollment CLI (`src/oia/cli.py`)
- `python -m src.oia.cli status` / `enroll`: Local TTY-only enrollment of the primary owner profile (`~/.local/share/lila/owner/credential.json`, mode `0600`).

### 1.4 Windows Desktop Client (`windows/Lila.Desktop`)
- `.NET 10` WinForms application (`Lila.Desktop.exe`) that supervises WSL (`WslLifecycleSupervisor` + `ManagedWslKeepAlive`), starts `lila.service`, listens to global Raw Input shortcuts (`Right Ctrl` hold, `Fn + P` toggle, `Esc` cancel), and connects to `https://127.0.0.1:8765` via `LilaMutualTlsHandler`.

---

## 2. Repository Directory Map

### Root (`/home/ticket/workspaces/lila/source`)
- `lila.py` — Standalone terminal CLI entry point.
- `README.md` — Top-level documentation index and quick-start commands.
- `requirements-oia.txt` — Declares `argon2-cffi` and `cryptography` (installed in `../environment/.venv`).
- `docs/` — Project records (`docs/project/`), subsystem specifications (`LILA_ISLAND_SPEC.md`, `HARNESS_VNEXT_ARCHITECTURE.md`, `OIA.md`, `VTALKS.md`), and operations guides (`docs/voice-input/`, `docs/design/island-reference/`).
- `deploy/` — `deploy/systemd/lila.service` template, `deploy/linux/{activate-voice-input.sh,provision-mtls.sh}`, and `deploy/windows/{Setup-Lila.ps1,Install-LilaVoiceInput.ps1,Uninstall-LilaVoiceInput.ps1}`.
- `tests/` — 19 Python `unittest` suites (**353 tests** total).
- `windows/` — `.NET 10` solution (`Lila.Desktop`, `Lila.Desktop.Core`, `Lila.Desktop.Tests` — **68 tests** total).
- `engine/` — Standalone experimental C and `x86_64` assembly inference/ASI subproject (not loaded by `LilaCore`).

### `src/core/` — Core Intelligence & Shared Runtime Helpers
- `lilacore.py` — Model loading (`llama-cpp-python` / `transformers`), prompt construction, 3-round tool loop (`think()`), `HarnessExecutor` wiring, and `logs/interactions.jsonl` logging.
- `personality.py` — Emergent personality and family trust tier models (`TrustLevel`, `PersonalityCore`).
- `private_storage.py` — Enforces POSIX `0700` directory and `0600` file permissions with `077` umask.
- `runtime_lock.py` — Non-blocking `fcntl.flock` on `<workspace>/logs/runtime/model.lock`.
- `utf8.py` — UTF-8 stream configuration helper.
- `voice.py` — Compatibility shim re-exporting `src.vtalks`.

### `src/harness/` — Capability Catalog, Policy Kernel, Approval Lifecycle & Execution
- `tools.py` — Legacy `Tool`, `ToolArg`, `ToolResult`, `ToolRegistry`, and `<tool_call>` parser.
- `capabilities.py` — `M1A` `CapabilityManifest`, canonical JSON SHA-256 digest, and instance-owned `CapabilityRegistry`.
- `execution_context.py` & `legacy_adapter.py` — `M1B` trusted `ExecutionContextIssuer` and `LegacyToolAdapter`.
- `permission_decisions.py` — `M2A` shadow permission evaluator and bounded `PermissionDecisionObserver`.
- `permissions.py` — `M2B Step 1` `PermissionManager` (`evaluate_for_executor()`, `PolicyDisposition`, `PolicyEvaluationResult`).
- `pending_invocations.py` — `M2B Step 2` `PendingInvocation`, `TargetBindingResolverRegistry`, and bounded `PendingInvocationRegistry`.
- `approval_grants.py` — `M2B Step 3` `ApprovalGrant` and domain-separated `operation_digest`.
- `approval_authentication.py` — `M2B Step 4` `ApprovalChallenge`, `ApprovalAuthenticator`, and HMAC-SHA-256 verification.
- `approval_continuation.py` — `M2B Steps 5–6` `ApprovalContinuationService` (one-use challenge burn, fresh policy/manifest/target revalidation, atomic `CONSUMED` transition, and handler dispatch).
- `file_target_verification.py` — Linux `O_PATH | O_NOFOLLOW` directory-by-directory walker and `VerifiedFileHandle` for `file_read`.
- `executor.py` — Central `HarnessExecutor.process()` and redacted `logs/harness/executions.jsonl` logger.
- `system_tools.py` (22 tools) & `extended_tools.py` (14 tools) — Built-in tool handlers and schemas.

### `src/oia/` — Owner Identity & Authentication (`OIA-01`)
- `contracts.py` — Public types (`OwnerProfile`, `AuthenticationChallenge`, `AuthenticationRequest`, `AuthenticationEvidence`, `OIAError`).
- `credentials.py` — Argon2id (`64 MiB, t=3, p=2`) + AES-256-GCM wrapping of a 32-byte random owner secret (`OwnerCredentialFile`).
- `service.py` — `OwnerAuthenticationService` (enrollment, NFKC/casefold/whitespace phrase normalization, rate limiting, in-memory presence, typed & spoken challenge-bound authentication).
- `providers.py` — Provider protocols and truthful `unsupported` reporting for biometrics/FIDO2/PIN/speaker verification.
- `cli.py` — Local TTY enrollment CLI (`python -m src.oia.cli`).
- `harness_adapter.py` — Compatibility shim re-exporting `src/daemon/oia_harness.py`.

### `src/vtalks/` — Voice Capture & Transcription Subsystem
- `contracts.py` — `VoiceConfig`, `Transcriber` protocol, `VoiceSessionStatus`, `VoiceInputError`.
- `capture.py` — `AudioCapture` (`parecord` subprocess management and 16 kHz mono WAV validation).
- `asr.py` — `ParakeetTranscriber` (`parakeet-cli` CPU subprocess invocation).
- `session.py` — `LilaVoice` (`listen_once`, ordinary API sessions, and zero-persistence `start_private_session` / `stop_private_session` for OIA).
- `storage.py` — Private WAV and `.transcript.txt` permission helpers (`0700`/`0600`).

### `src/daemon/` — Headless Service, mTLS Transport & Approval Adapter
- `service.py` — `LilaDaemon` lifecycle, signal handling, and 14 authenticated HTTP endpoints.
- `transport.py` — `TLSConfig`, TLS 1.2+ `SSLContext` (`ssl.CERT_REQUIRED`), and `request_client_cert_sha256` leaf pinning.
- `approvals.py` — Redacted `ApprovalRequestView` projection and `ApprovalDecisionRequest` parser.
- `oia_harness.py` — `build_approval_service()`, target resolvers (`file_read`, `file_list`, `bash`), and OIA-to-Harness HMAC proof handoff.

### `src/workstation/` — Optional Workstation Metadata Extension
- `models.py`, `registry.py`, `tools.py` — Read-only loader and 6 tools for `/mnt/c/Workstation/00_Command_Center/PROJECT_REGISTRY.json` (enabled via `LILA_WORKSTATION_ENABLED=1`).

### `src/cognitive/`, `src/training/`, `src/perception/` — Research Modules
- Experimental modules not wired into the active `LilaCore.think()` runtime path.

---

## 3. Parent Workspace Layout (`/home/ticket/workspaces/lila/`)

- `source/` — This Git repository.
- `environment/.venv/` — Project Python virtual environment (`python 3.12`, `llama-cpp-python`, `transformers`, `argon2-cffi`, `cryptography`).
- `models/` — Default local LLM weights (`qwen3-0.6b-q4_k_m.gguf`).
- `experiments/voice/` — External `whisper.cpp/build/bin/parakeet-cli`, `ggml-parakeet-tdt-0.6b-v3-q4_k.bin`, and `recordings/` (`0700`/`0600`).
- `logs/` — `interactions.jsonl`, `harness/executions.jsonl`, and `runtime/{model,daemon}.lock`.
- `memory/` — Reserved directory (memory tools are disabled in `PermissionManager`).
