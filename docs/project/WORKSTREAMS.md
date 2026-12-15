# Lila Subsystem Workstreams (`WP-*`)

**Status:** Work-package decomposition for the `M0–M10` roadmap plus cross-cutting subsystem packages (`OIA-01`, `vTalks`, `Lila Island`, `WS-ENV`, `WS-HW`), reconciled with repository code and live verification evidence as of **2026-11-13**.  
**Related:** [ROADMAP.md](ROADMAP.md) · [ARCHITECTURE.md](ARCHITECTURE.md) · [REQUIREMENTS.md](REQUIREMENTS.md) · [../LILA_ISLAND_SPEC.md](../LILA_ISLAND_SPEC.md)

---

## 1. Workstream Overview & Sequencing Rules

Every implementation package maps to `REQ-*` requirements, preserves the single `HarnessExecutor` authority path, and requires explicit owner review comparing code against actual live runtime behavior for final acceptance.

```text
M0 → M1A → M1B → M2A → M2B (Steps 1–8) / M2 → M3 → M4 → M5 → M6 ──→ M7
Telemetry source/permission decisions ─────────────────────────────→ M8
M3 + M4 + verified Ember contract & routing policy ────────────────→ M9 (conditional)
M3 + M4 + versioned policy/capabilities ───────────────────────────→ M10
```

---

## 2. Active & Completed Work Packages

### 2.1 `WS-HARN` & `WS-SEC` — Harness vNext & Permission Kernel (`M0–M2B`)

| Package | Scope & Deliverables | Current Status (2026-11-13) |
|---|---|---|
| `WP-HARN-01` (`M1A`) | Versioned `CapabilityManifest`, canonical SHA-256 digest, instance-owned `CapabilityRegistry`. | **Implemented & Verified** (`34/34` tests pass). |
| `WP-HARN-02` (`M1B`) | Trusted `ExecutionContextIssuer` and `LegacyToolAdapter`. | **Implemented & Verified** (`25/25` tests pass). |
| `WP-SEC-00` (`M2A`) | Production shadow permission observation in `HarnessExecutor.process()`. | **Implemented, Verified (`13/13` tests), Accepted by Owner.** |
| `WP-SEC-01` (`M2B Steps 1–3`) | Typed `PolicyEvaluationResult` (`Step 1`), immutable `PendingInvocationRegistry` (`Step 2`), and `ApprovalGrant` (`Step 3`). | **Implemented, Verified (`32/32` tests), Accepted by Owner.** |
| `WP-SEC-02` (`M2B Step 4`) | `ApprovalAuthenticator` 256-bit challenge nonce (`"ch-"` URL-safe prefix) and HMAC-SHA-256 decision verification. | **Implemented, Verified (`16/16` tests), Accepted by Owner.** |
| `WP-SEC-03` (`M2B Step 5`) | One-use challenge burn, fresh policy/manifest/target/lifecycle revalidation, atomic `CONSUMED` transition, and structured `ContinuationAuditEvent` emission. | **Implemented & Verified** (`test_approval_continuation.py` + `test_m2_end_to_end_security.py`). |
| `WP-SEC-04` (`M2B Step 6`) | Asynchronous suspension of `REQUIRE_APPROVAL` calls in `HarnessExecutor.process()`, one-time continuation dispatch, and redacted lifecycle stage logging (`requested`, `approved`, `dispatched`, `completed`, `denied`, `expired`, `cancelled`, `invalidated`) in `executions.jsonl`. | **Implemented & Verified**; wired into `LilaDaemon` via `build_approval_service()`. |
| `WP-SEC-05` (`M2B Step 7`) | Daemon approval routes (`/approvals/*`, `/owner/approvals/*`), mandatory mTLS + SHA-256 cert pinning, OIA phrase-to-HMAC handoff, `VerifiedFileHandle` (`O_PATH \| O_NOFOLLOW` for `file_read`), and Lila Island approval UX (`>= 200px` details, `.tbar` countdown, inline masked Owner Phrase, `#toast` tucked popup). | **Implemented & Verified** (`13/13` tests in `test_daemon_approvals.py` + `13/13` in `test_daemon_mtls.py` + `71/71` in `Lila.Desktop.Tests`). |
| `WP-SEC-06` (`M2B Step 8`) | Independent adversarial end-to-end security verification across Windows Island mTLS client, WSL daemon, OIA, permission kernel, lifecycle/restart recovery, replay/substitution defense, `VerifiedFileHandle`, and redacted audit trail. | **Implemented & Verified End-to-End** (`tests/test_m2_end_to_end_security.py` `5/5` + `tests/run_m2_live_evidence.py` + `LiveMutualTlsTests.cs` `2/2` live cross-OS tests; `358/358` Python tests and `71/71` .NET tests passing). |

### 2.2 `OIA-01` — Owner Identity & Authentication (`src/oia/`)

- **Implemented & Verified:** Single local owner profile enrollment (`python -m src.oia.cli`), Argon2id (`64 MiB, t=3, p=2`) + AES-256-GCM secret wrapping (`credential.json`, mode `0600`), rate-limited typed Owner Phrase verification, in-memory owner presence, challenge-bound HMAC proof generation (`src/daemon/oia_harness.py`), and private spoken capture route via `vTalks`.
- **Remaining Post-M2 Enhancements:** Consented live owner voice calibration through `parecord` + `parakeet-cli` to enable spoken approval (`spoken_owner_phrase_live_verified=True`); phrase rotation and recovery codes; optional speaker verification / OS biometrics.

### 2.3 `WS-VTALKS` — Lila vTalks Voice Subsystem (`src/vtalks/`)

- **Implemented & Verified (`WP-VT-01`, `WP-VT-02`):** Extracted reusable `src/vtalks/` package (`contracts.py`, `capture.py`, `asr.py`, `session.py`, `storage.py`) with `parecord` 16 kHz mono WAV capture, `parakeet-cli` CPU transcription, `0700`/`0600` private storage, and zero-persistence private sessions for OIA. Fixed the Windows shortcut readiness regression via `VoiceSessionController.ObserveRemoteStatus()` and `GlobalVoiceShortcutController.ApplyRuntimeState()` (`3/3` regression tests pass).
- **Future Packages:** Streaming ASR & conversational turn-taking (`WP-VT-03`), neural TTS playback & barge-in (`WP-VT-04`), and owner-initiated visual perception (`WP-VT-05` / `M7`).

### 2.4 `WS-ISLAND` — Lila Island Desktop Presence & Reusable UI Infrastructure (`windows/`)

- **Implemented, Verified & Deployed Live (`C:\Users\USER\AppData\Local\LilaDesktop\VoiceInput\app\Lila.Desktop.exe`):**
  1. **Task 1 (Shortcut Readiness Regression Fix):** `MainForm.ApplyAvailability` delegates remote voice status to `VoiceSessionController.ObserveRemoteStatus()` and `GlobalVoiceShortcutController.ApplyRuntimeState(ready, _remoteVoiceStatus)`, ensuring cached remote `"recording"` never cancels an active local `Right Ctrl` or `Fn + P` session (`71/71` .NET tests pass).
  2. **Task 2 (Avatar, Approval Card, Composer, `⋯` Overflow Menu, In-Panel Settings Sheet):**
     - `IslandAvatarControl.cs`: Transparent circular region, conic-style `.think` spinning ring, `.live`/`.speak`/`.attn` state glows, and `14×14` `.mbadge` mute badge with `.flash` `scale(1.8)` animation when a shortcut/mic is triggered while muted.
     - Approval Card (`#ap`): `>= 200px` detail height, collapsed single-item selector, `.tbar` progress bar + `250ms` countdown timer, equal-width `Reject` and `.primary` gradient `Approve` buttons, and inline masked Owner Phrase challenge.
     - Composer & Footer: Separate `#msg` pill input (`17px` radius), separate `34×34` circular `#mic` button (hold `>= 300ms` = hold-to-talk; tap `< 300ms` = toggle), and separate `34×34` `.primary` gradient `#send` button, followed below by `.keys`.
     - Header & Settings: 5-bar `.bars` (`IslandEqualizerControl`), `32×32` Mute, `32×32` `⋯` overflow menu (`Settings`, `Retry connection`, `Stop Lila`, `Keyboard diagnostic`), `32×32` Tuck, and in-panel `SettingsSheetControl` with `← Back`.
  3. **Task 3 (Launch Placement & Backdrop Diagnostics):** Placement computed and applied in `MainForm` constructor before `Show`; `IslandNativeWindow.LastBackdropDiagnostic` records OS build, glass tier, and DWM `HRESULT`s.
  4. **Task 4 (Glass Surface, Auto-Retuck & Satellite Popups):** Tier 1 translucent dark tint surface with directional state-reactive `#wash` gradient and `1.5px` state-reactive border; `22×56` `#tab` with `7×7` `.muted` dot, `.dim` fullscreen opacity, 3-bar mini equalizer, and `250ms` auto-retuck on `MouseLeave`; `IslandPeekPopup` (`#peek`, `280px`, `6s` auto-fade) and `IslandApprovalToastPopup` (`#toast`, `300px` when tucked with a pending approval).

---

## 3. Planned Post-M2 Workstreams (`M3–M10`, `WS-ENV`, `WS-HW`)

| Workstream | Milestone | Summary of Deliverables & Stop Conditions |
|---|---|---|
| **`WS-CORE`** (`WP-CORE-01..04`) | Baseline, `M5`, `M9` | Unified interaction boundary (done), local model lifecycle (partial), durable task checkpoints (`M5`), conditional model federation (`M9`). *Stop condition:* No hidden downloads or model-generated approvals. |
| **`WS-EXEC`** (`WP-EXEC-01..05`) | `M3` | **Implemented & Verified (`9/9` tests in `tests/test_m3_execution_isolation.py`):** Read-only host capability assessment (`assess_host_isolation`), fixed-argv process broker (`BoundedProcessBroker`), process-tree cancellation (`SIGTERM` → `SIGKILL` on pgid), ThinkPad resource leases (`ResourceLeaseManager`), fail-closed sandbox backend (`FailClosedSandboxBackend` / `BubblewrapSandboxBackend` with network egress off by default), isolated patch staging (`StagedPatchWorkspace`), and removal of `shell=True` from legacy `_screen_capture`. |
| **`WS-VERIFY`** (`WP-VERIFY-01..04`) | `M4` | Typed evidence contract, independent postcondition verifiers, correlated append-only trace store, owner-approved retention/deletion lifecycle. *Stop condition:* Process exit `0` is never claimed as verified task success. |
| **`WS-ORCH`** (`WP-ORCH-01..04`) | `M5` | Durable task state machine, crash/restart recovery (`uncertain` state for interrupted non-idempotent work), canonical resource locks, bounded worker pool, idempotent retry policy. |
| **`WS-SENTINEL`** (`WP-SENT-01`) | `M8` | Opt-in allowlisted read-only system/security telemetry, source coverage and uncertainty reporting, alert triage. *Stop condition:* Zero autonomous remediation or device actuation. |
| **`WS-ENV`** (`WP-ENV-01..03`) | Sequencing decision pending | Read-only discovery of OS/host profile, resources, installed tools, and compatibility. *Stop condition:* Discovery never installs software or grants capability permission. |
| **`WS-HW`** (`WP-HW-01..03`) | Sequencing decision pending | Read-only device discovery (`WP-HW-01`), protocol adapters (`WP-HW-02`), and actuation safety design (`WP-HW-03`). *Stop condition:* Every physical actuator requires an explicit Harness capability, target binding, and owner authorization. |
| **`WS-MEMORY` & `WS-RESEARCH`** | `M9`, `M10`, Research | Ember contract verification and governed adapter (`M9`), quarantined candidate promotion with rollback (`M10`), and strict separation of research code (`Little Fig`, `engine/`, `src/cognitive/`) from production dependencies. |
