# Lila Architecture: Target Vision vs. Current Implementation

**Baseline:** Repository and runtime verified on **2026-11-13**.  
**Related Records:** [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) · [FEATURES.md](FEATURES.md) · [ROADMAP.md](ROADMAP.md) · [REQUIREMENTS.md](REQUIREMENTS.md) · [WORKSTREAMS.md](WORKSTREAMS.md) · [../HARNESS_VNEXT_ARCHITECTURE.md](../HARNESS_VNEXT_ARCHITECTURE.md)

---

## 1. Architectural Overview

Lila separates **conversation and reasoning** (`Core Intelligence`), **identity and authentication** (`OIA`), **speech perception/expression** (`vTalks`), **desktop presence** (`Lila Island`), and **capability authorization/execution** (`Harness vNext`).

This document records both:
1. **The Target Architecture (`M0–M10`)** — the complete planned system design.
2. **Where the Architecture Is Right Now (Code Truth)** — the exact runtime topology, security boundaries, and wiring present in the repository today.

---

## 2. Target Architecture vs. Current Architecture

### 2.1 Target System Flow (`M0–M10`)

```mermaid
flowchart TD
    Owner["Owner (Text, Voice, Desktop UI)"]
    Island["Lila Island\n(Translucent Desktop Presence, Shortcuts, Approvals)"]
    CLI["CLI / Local Terminal"]
    vTalks["Lila vTalks\n(Capture, ASR, Turn-Taking, Conversational TTS)"]
    OIA["Lila OIA\n(Owner Profile, Argon2id+AES-GCM, Challenge Proof)"]
    SysCore["Lila System Core\n(Lifecycle, Subsystem Registry, Health, Event Bus)"]
    Core["Core Intelligence\n(Model Inference, Personality, Context, Planning)"]
    Harness["Harness vNext\n(Manifest Catalog, Policy Kernel, One-Use Approval, Broker)"]
    Sandbox["Execution Broker & OS Sandbox (M3)"]
    Verifier["Independent Observer, Verifier & Trace Store (M4)"]
    Orch["Durable Task Orchestrator & Resource Locks (M5)"]
    EnvHW["Environment (WS-ENV), Hardware (WS-HW) & Sentinel (M8)"]
    Ember["Ember Memory & Optional Model Federation (M9)"]

    Owner --> Island
    Owner --> CLI
    Island <-->|Versioned mTLS API + Replay Events| SysCore
    CLI --> SysCore
    vTalks <--> SysCore
    SysCore <--> Core
    Core <--> Ember
    Core -->|Untrusted Capability Proposals| Harness
    Island -->|Owner Phrase / Spoken Auth| OIA
    OIA -->|Challenge-Bound HMAC Proof| Harness
    Harness -->|Authorized & Target-Pinned Calls| Sandbox
    Sandbox --> Verifier
    Verifier --> Orch
    Orch --> Core
    EnvHW -->|Read-Only Observations| SysCore
```

### 2.2 Current Implemented Flow (Code Truth as of 2026-11-13)

```mermaid
flowchart TD
    subgraph WindowsHost["Windows 10 Host (.NET 10)"]
        RawInput["RawKeyboardListener\n(Right Ctrl Hold, Fn+P Toggle, Esc)"]
        ShortCtrl["GlobalVoiceShortcutController\n+ VoiceSessionController"]
        WinUI["MainForm (Lila Island)\n+ SettingsForm + OwnerPhrasePrompt"]
        WslSup["WslLifecycleSupervisor\n+ ManagedWslKeepAlive"]
        mTLSClient["LilaApiClient + LilaMutualTlsHandler\n(Client Cert from CurrentUser\\My + Pinned Server SHA-256 + Bearer)"]

        RawInput --> ShortCtrl
        ShortCtrl --> WinUI
        WinUI --> WslSup
        WinUI --> mTLSClient
        ShortCtrl --> mTLSClient
    end

    subgraph WSLRuntime["WSL Ubuntu-24.04 (Python Runtime)"]
        mTLSServer["LilaDaemon ThreadingHTTPServer\n(TLS 1.2+ CERT_REQUIRED + Allowed Client SHA-256 + Bearer)"]
        OIASvc["OwnerAuthenticationService (src/oia/)\n(Argon2id + AES-256-GCM credential.json)"]
        OIAHarness["oia_harness.build_approval_service()\n(Target Resolvers: file_read, file_list, bash)"]
        VoiceSvc["LilaVoice (src/vtalks/)\n(parecord 16kHz WAV -> parakeet-cli CPU)"]
        LilaCore["LilaCore (src/core/lilacore.py)\n(GGUF / Transformers + 3-Round Tool Loop)"]
        Exec["HarnessExecutor (src/harness/executor.py)\n+ PermissionManager + M2A Shadow Observer"]
        ContSvc["ApprovalContinuationService\n(PendingInvocation -> ApprovalGrant -> Challenge -> One-Use Consume)"]
        FileVerify["FileReadExecutionTargetAdapter\n(O_PATH | O_NOFOLLOW VerifiedFileHandle)"]
        Logs["Private Logs (0700/0600)\ninteractions.jsonl & harness/executions.jsonl"]

        mTLSClient <==>|HTTPS 127.0.0.1:8765| mTLSServer
        mTLSServer --> VoiceSvc
        mTLSServer --> LilaCore
        mTLSServer --> OIASvc
        VoiceSvc -->|Normal transcript| LilaCore
        VoiceSvc -->|Private OIA transcript| OIASvc
        LilaCore --> Exec
        Exec -->|ALLOW| FileVerify
        Exec -->|REQUIRE_APPROVAL| ContSvc
        OIASvc --> OIAHarness
        OIAHarness -->|Step 4 HMAC Proof| ContSvc
        ContSvc -->|Step 5-6 One-Use Dispatch| FileVerify
        LilaCore --> Logs
        Exec --> Logs
    end
```

---

## 3. Side-by-Side Comparison: Planned Architecture vs. Current Code State

| Architectural Area | Planned Target (`M0–M10`) | Where It Is Now (Verified Code State) | Gap to Target |
|---|---|---|---|
| **1. Transport & Client/Daemon Boundary** | Versioned, authenticated local API with durable event stream, replay cursors, and task cancellation (`M6`). | `src/daemon/service.py` + `transport.py` enforce **mandatory mTLS (TLS 1.2+, `CERT_REQUIRED`, client leaf SHA-256 allowlist)** + Bearer token on `127.0.0.1:8765`. Exposes 14 synchronous HTTP endpoints (`/health`, `/status`, `/chat`, `/voice/*`, `/approvals/*`, `/owner/approvals/*`). Windows polls every 5s. | Event streaming, replay cursors, and durable task IDs (`M5`/`M6`). |
| **2. Capability Catalog & Context (`M1A`, `M1B`)** | Instance-owned immutable `CapabilityManifest` catalog, canonical digests, and issuer-bound `ExecutionContext`. | Implemented in `src/harness/capabilities.py`, `execution_context.py`, and `legacy_adapter.py`. Each `LilaCore` instance builds its own `CapabilityRegistry` and `ExecutionContextIssuer`. However, legacy `ToolRegistry` (`src/harness/tools.py`) remains a process-global singleton populated at boot. | Full retirement of process-global `ToolRegistry` after `M2` acceptance; owner acceptance of `M1A`/`M1B`. |
| **3. Permission Policy & Shadow Observation (`M2A`, `M2B Step 1`)** | Typed policy kernel (`ALLOW`, `DENY`, `REQUIRE_APPROVAL`, `UNAVAILABLE`) with authoritative policy epochs. | `PermissionManager.evaluate_for_executor()` (`src/harness/permissions.py`) is live on the executor path. `M2A` shadow observer runs in parallel. `policy_revision` is currently `None` (no epoch counter), so `Step 5` performs a fresh policy re-evaluation immediately before consumption. | Policy revision/epoch versioning; owner acceptance of `Steps 5–8`. |
| **4. Pending Invocations, Grants & Challenges (`M2B Steps 2–6`)** | Deeply immutable pending records, exact-operation grants, HMAC-SHA-256 challenges, and atomic one-use asynchronous continuation. | Implemented in `pending_invocations.py`, `approval_grants.py`, `approval_authentication.py`, and `approval_continuation.py`. Wired into `HarnessExecutor.process()`. When `ApprovalContinuationService` is present, `REQUIRE_APPROVAL` calls suspend immediately and return `status="pending"`. | In-memory only (daemon restart cancels pending requests); CLI `lila.py` passes no continuation service so CLI approvals return `UNAVAILABLE`. |
| **5. Target Resolution & TOCTOU Protection (`M2B Step 7`)** | Every approval-gated capability resolves a canonical target identity and binds execution to that exact target. | `src/daemon/oia_harness.py` registers target resolvers for **3 of the 23 approval-gated tools**: `file_read` (`reviewed=True`), `file_list` (`reviewed=True`), and `bash` (`reviewed=False`, UI decision disabled). `file_read` uses `FileReadExecutionTargetAdapter` (`src/harness/file_target_verification.py`) which walks every path component from `/` with `O_RDONLY | O_DIRECTORY | O_NOFOLLOW`, opens the leaf with `O_PATH | O_NOFOLLOW`, verifies device/inode/size/mtime/ctime before and after read, and passes only a `VerifiedFileHandle` to `file_read`. The remaining 20 approval-gated tools have no resolver and fail closed (`UNAVAILABLE`). | Target resolvers and reviewed display-sensitivity contracts for `file_write`, `bash`, process, web, schedule, and hardware tools. |
| **6. Owner Identity & Authentication (`OIA-01`)** | Multi-factor local owner identity (typed phrase, spoken phrase + 6-digit challenge, speaker verification, OS biometrics/FIDO2, recovery/rotation). | `src/oia/` implements single-owner CLI/TTY enrollment (`python -m src.oia.cli`), Argon2id (`64 MiB, t=3, p=2`) + AES-256-GCM (`credential.json`), failure throttling (5 failures / 60s → 30s lockout), and challenge-bound HMAC proof handoff. Typed Owner Phrase works end-to-end from Island (`POST /owner/approvals/{id}/decision`). Private spoken route (`POST /owner/approvals/{id}/voice/start` & `stop`) is implemented in code, but gated off in UI (`spoken_owner_phrase_live_verified=False`) until tested with a consented live owner recording. | Live owner voice test to enable spoken approval; phrase rotation/recovery; speaker verification & OS biometrics. |
| **7. Execution Isolation & Sandbox (`M3`)** | Fixed-argv process broker, process-tree cancellation, resource leases, OS-level sandbox, and staged code patches. | Not implemented. Tools execute directly in the Python process or via `subprocess.run`. `bash` uses `shell=True` (currently blocked in production because `bash` display is unreviewed). | Host assessment, OS sandbox backend selection, and `M3` broker implementation. |
| **8. Verification, Orchestration & Sentinel (`M4`, `M5`, `M8`)** | Independent postcondition verifiers, append-only correlated trace store, durable DAG scheduler, and opt-in read-only Sentinel telemetry. | `HarnessExecutor` writes redacted metadata to `logs/harness/executions.jsonl` (`0600`) and `LilaCore` writes conversation text to `logs/interactions.jsonl` (`0600`). Tool calls run synchronously in up to 3 rounds per `think()` turn. | `M4` verifier/trace store, `M5` durable orchestrator, and `M8` Sentinel collectors. |
| **9. Lila Island (`windows/`)** | Translucent floating desktop presence (`64×64` collapsed, `380×560` panel, `22×56` edge tab) matching `lila-island-preview.html` and structured as reusable UI infrastructure. | `.NET 10` WinForms app (`Lila.Desktop` + `Lila.Desktop.Core`). Functional mTLS client, WSL supervisor, Raw Input shortcuts, conversation view, and approval polling. Currently has a critical shortcut regression at `MainForm.cs:921`, opaque Win10 surface, square avatar background, cramped approval card, and missing HTML features (`.bars`, `#toast`, `#peek`, `⋯` menu, in-panel Settings sheet). | Fix `MainForm.cs:921` shortcut regression first, then complete the 5-step Island alignment plan in [../LILA_ISLAND_SPEC.md](../LILA_ISLAND_SPEC.md). |

---

## 4. Security & Trust Boundaries (Current Code Truth)

### 4.1 Mutual TLS + Bearer Token Transport (`Windows ↔ WSL`)
1. **Provisioning (`deploy/windows/Setup-Lila.ps1` & `deploy/linux/provision-mtls.sh`):**
   - Generates a private root CA (`ca.crt`/`ca.key`), a server leaf cert for `127.0.0.1` (`server.crt`/`server.key`), and a client leaf cert (`client.crt`/`client.key`/`client.pfx`) under `~/.config/lila/tls/material/` (`0700` dir, `0600` files).
   - Imports `client.pfx` into Windows `CurrentUser\My` (`NonExportable`), deletes the temporary `.pfx`, and writes `LILA_TLS_SERVER_CERT`, `LILA_TLS_SERVER_KEY`, `LILA_TLS_CLIENT_CA`, and `LILA_TLS_ALLOWED_CLIENT_SHA256` into `~/.config/lila/service.env` (`0600`), plus `LILA_TLS_CLIENT_CERT_SHA256` and `LILA_TLS_SERVER_CERT_SHA256` into `%LOCALAPPDATA%\LilaDesktop\VoiceInput\config\voice-input.env`.
2. **Server Enforcement (`src/daemon/transport.py` & `src/daemon/service.py:547-571`):**
   - Requires TLS 1.2+ and `ssl.CERT_REQUIRED`.
   - Every HTTP request checks both `request_client_cert_sha256(self.connection)` against `LILA_TLS_ALLOWED_CLIENT_SHA256` and `Authorization: Bearer <LILA_API_TOKEN>` via `hmac.compare_digest`.
3. **Client Enforcement (`windows/Lila.Desktop.Core/Api/LilaMutualTlsHandler.cs`):**
   - Loads the client certificate matching `LILA_TLS_CLIENT_CERT_SHA256` from `CurrentUser\My`, disables redirects/cookies, enforces TLS 1.2/1.3, and verifies the server certificate against `LILA_TLS_SERVER_CERT_SHA256` via `CryptographicOperations.FixedTimeEquals`.

### 4.2 Approval Lifecycle & `VerifiedFileHandle` (`OIA` → `Harness`)
1. **Suspension (`HarnessExecutor.process`):**
   - When `PermissionManager.evaluate_for_executor()` returns `REQUIRE_APPROVAL`, `ApprovalContinuationService.submit()` creates an immutable `PendingInvocation` (resolving the target via `TargetBindingResolverRegistry`), mints one `ApprovalGrant` (`operation_digest`), and issues one `ApprovalChallenge` (`256-bit` random nonce, `60s` lifetime).
2. **Authentication (`OIA` → `Step 4`):**
   - The daemon's `/owner/approvals/{id}/decision` endpoint passes the masked Owner Phrase to `OwnerAuthenticationService.authenticate_typed_decision()`.
   - OIA unwraps the 32-byte random owner secret with Argon2id + AES-256-GCM in memory, computes the Step 4 HMAC-SHA-256 proof over `approval_proof_message(challenge, decision)`, hands it to `ApprovalContinuationService.respond()` via an in-process callback, and zeroes the temporary key buffer in `finally`.
3. **One-Use Consumption & Execution (`Steps 5–6`):**
   - `ApprovalContinuationService.respond()` burns the challenge first, freshly re-evaluates `PermissionManager` policy, revalidates the `CapabilityManifest` and target binding, atomically transitions the `PendingInvocation` to `CONSUMED`, opens the verified execution target (`FileReadExecutionTargetAdapter`), and invokes the tool handler once.

---

## 5. Open Architectural Decisions (Owner-Gated)

1. **M2B Step 7 Target & Display Coverage:** Which additional approval-gated tools (beyond `file_read` and `file_list`) should receive target resolvers and reviewed argument-display classifications in the current milestone vs. waiting for `M3`?
2. **M3 OS Sandbox Backend:** Which OS isolation mechanism (e.g., bubblewrap / user namespaces / Landlock / seccomp on WSL Linux) is selected after host capability assessment?
3. **CLI Approval Path (`lila.py`):** Should standalone interactive CLI mode (`lila.py`) be wired to `OwnerAuthenticationService` + `build_approval_service()` with terminal phrase prompting, or remain fail-closed for `REQUIRE_APPROVAL` tools?
4. **Spoken Owner Phrase Calibration:** Recording a consented live owner utterance through `parecord` + `parakeet-cli` to validate recognition accuracy before setting `spoken_owner_phrase_live_verified=True`.
5. **Sequencing of `WS-ENV` and `WS-HW`:** Where read-only Environment Intelligence and Hardware Intelligence sit relative to `M3` and `M8`.
