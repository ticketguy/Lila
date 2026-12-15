

## 2026-11-13 — Full codebase audit, workspace cleanup, clock-fixture fix, and documentation alignment

**Milestone:** Cross-cutting project records alignment, workspace hygiene, and `M2B Step 7` / `Lila Island` verification baseline.

**Objective:** Audit the entire codebase (`src/`, `windows/`, `deploy/`, `tests/`, `docs/`) against actual runtime behavior; create a full recoverable backup before cleaning up workspace leftovers; reconcile all stale or contradictory documentation; fix the fake-clock test fixture defect in `tests/test_daemon_approvals.py`; and record the complete `Lila Island` specification and multi-agent engineering record.

**Pre-cleanup backup:** Archived `/home/ticket/workspaces/lila-snapshots/2026-11-13-pre-cleanup/` containing `HEAD.txt` (`f0c23a58d2da9c93e3836fc49944e69c1e96ad21`), `status.txt`, `tracked-changes.patch` (`326,464` bytes), `untracked-files.tar.gz` (`429,229` bytes), and `source-tree.tar.gz` (`1,362,612` bytes).

**Workspace cleanup:**
- Removed 7 empty directory skeletons (`agent/`, `config/`, `deploy/`, `src/`, `tests/`, `tools/`, `windows/`) and the empty uninitialized `.git/` directory from `/home/ticket/workspaces/lila/`.
- Removed all 14 dated `.backup-*` files in `/home/ticket/workspaces/lila/source/` (preserved in the snapshot archive).
- Removed `source/docs/design/island-reference/Lila Island preview.html:Zone.Identifier` and untracked compiled `.o` / Linux binary artifacts in `source/engine/`.

**Key audit findings reconciled in documentation:**
1. **Mandatory mTLS Transport (`Windows ↔ WSL`):** `src/daemon/service.py`, `src/daemon/transport.py`, `deploy/linux/provision-mtls.sh`, and `windows/Lila.Desktop.Core/Api/LilaMutualTlsHandler.cs` enforce TLS 1.2+ with `ssl.CERT_REQUIRED`, client leaf SHA-256 allowlisting (`LILA_TLS_ALLOWED_CLIENT_SHA256`), and server SHA-256 pinning alongside the API Bearer token, with no plain-HTTP fallback.
2. **Production OIA & Step 7 Wiring:** `LilaDaemon._create_lila_core()` wires `OwnerAuthenticationService` and `build_approval_service()` (`src/daemon/oia_harness.py`) into `LilaCore`, registering target resolvers for `file_read` (`reviewed=True`, backed by Linux `O_PATH | O_NOFOLLOW` `VerifiedFileHandle` in `src/harness/file_target_verification.py`), `file_list` (`reviewed=True`), and `bash` (`reviewed=False`). `argon2-cffi` and `cryptography` are installed in `environment/.venv`.
3. **Lila Island Root-Cause Verification:** Confirmed the `MainForm.cs:916-921` voice shortcut readiness regression (`ApplyAvailability` calling `_shortcuts.SetReady(false)` when `_remoteVoiceStatus` caches `"recording"`, triggering `OnServiceUnavailable()` → `CancelActive()`), Windows 10 build 19045 DWM backdrop incompatibility + opaque GDI surfaces, `IslandAvatarControl` missing `SupportsTransparentBackColor` and circular `Region`, `_approvalDetails` clipped to `64px` logical (`96px` @ 150% DPI), initial `(0,0)` form placement before `Shown`, and all UI/feature gaps relative to `docs/design/island-reference/lila-island-preview.html`.

**Code/test fix:**
- `tests/test_daemon_approvals.py`: Added `self.service._authenticator._clock = lambda: now[0]` in `test_expired_http_decision_and_replay_cannot_revive_pending_invocation` so `ApprovalAuthenticator` shares the test's fake monotonic clock instead of reading host `time.monotonic()`.

**Verification:**
- `tests.test_daemon_approvals`: **13 passed**.
- `dotnet test windows/Lila.Desktop.Tests/Lila.Desktop.Tests.csproj --no-restore`: **66 passed, 0 failed, 2 skipped** (opt-in live mTLS tests).

**Files added/updated:**
- `docs/project/AGENT_ENGINEERING_RECORD.md` (new)
- `docs/LILA_ISLAND_SPEC.md` (new)
- `docs/project/{PROJECT_OVERVIEW,ARCHITECTURE,FEATURES,ROADMAP,REQUIREMENTS,WORKSTREAMS,SESSION_SUMMARY,IMPLEMENTATION_NOTES}.md`
- `docs/design/island-reference/NATIVE_UI_CHECKPOINT.md`
- `README.md`, `docs/{LILA_ARCHITECTURE,LILA_CODEBASE_GUIDE,LILA_SYSTEM_DESIGN,LILA_SERVICE_OPERATIONS,WINDOWS_CLIENT_INTEGRATION}.md`
- `tests/test_daemon_approvals.py`
