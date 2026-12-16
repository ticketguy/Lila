# Lila Daemon & Operations (`lila.service` & HTTP/SSE API)

## What It Is (In Plain English)

`lila-daemon-c11` (`source/native/lila_core/lila_daemon.c`) is Lila's Pure-C11 Linux/WSL background service. It uses the provider-neutral `lila_inference` ABI to drive `liblila_asi.so` (ASI v2.7 default), any OpenAI-compatible HTTP/HTTPS endpoint, or direct Anthropic `/v1/messages` (`--llm-provider`, `--llm-url`, `--llm-model`, optional `--llm-key`, or `POST /inference/configure`), warms the persistent Kokoro-82M clause TTS server (`tts_server.py`), persists conversation history (`~/.local/share/lila/conversations/history.jsonl`), coordinates close/far paired devices (`lila_hub` + `lila-relay`), runs sandboxed tools (`sandbox_write`, `sandbox_run`, `artifact_create`), and serves the encrypted mTLS 1.2 API (`https://127.0.0.1:8765`).

---

## Service Setup, Provisioning & Daily Operations

### 1. First-Time Setup from Windows (Recommended)
Run from the `source/` directory in PowerShell:
```powershell
powershell -ExecutionPolicy Bypass -File .\deploy\windows\Setup-Lila.ps1
```
What this idempotent script does (`deploy/windows/Setup-Lila.ps1` & `deploy/linux/provision-mtls.sh`):
1. Provisions a private local CA, server cert/key (`server.pem`, `server.key`), and client cert/key (`client.pem`, `client.key`) in `~/.config/lila/tls/material/` (directory `0700`, files `0600`). *(Note: files use `.pem` extensions, not `.crt`.)*
2. Writes `~/.config/lila/service.env` (`0600`) with `LILA_API_TOKEN` (`>= 32` chars), `LILA_TLS_SERVER_CERT`, `LILA_TLS_SERVER_KEY`, `LILA_TLS_CLIENT_CA`, and `LILA_TLS_ALLOWED_CLIENT_SHA256`.
3. Imports the client certificate into Windows `CurrentUser\My` as non-exportable, stores the Bearer token in Windows Credential Manager (`"Lila.Desktop/127.0.0.1:8765"`), deletes the temporary `.pfx`, and activates `lila.service`.

### 2. Managing `lila.service` in WSL
Unit template: `deploy/systemd/lila.service`, installed to `~/.config/systemd/user/lila.service` (`ExecStart=@LILA_PYTHON@ -m src.daemon.service --headless --port 8765`, `UMask=0077`, `Restart=on-failure`).

```bash
# Install / refresh the user service unit
bash deploy/linux/activate-voice-input.sh

# Check status, logs, restart, stop
systemctl --user is-active lila.service
systemctl --user status lila.service
journalctl --user -u lila.service -n 50 --no-pager
systemctl --user restart lila.service
systemctl --user stop lila.service

# Deactivate cleanly (preserves models, credentials, logs)
bash deploy/linux/activate-voice-input.sh --deactivate
```

### 3. Windows WSL Lifecycle Keepalive & Desktop Launch
Because WSL terminates automatically if no Windows client holds it open, `Lila.Desktop.exe` runs `WslLifecycleSupervisor` + `ManagedWslKeepAlive` (one tracked `wsl.exe` process reading stdin), verifies `lila.service`, and starts a current-user NamedPipe server `LilaDesktopBridge_<SID>` for native bridge actions. **Exit** in the tray cleanly cancels active voice capture and stops `lila.service`.

---

## Complete Authenticated HTTPS / SSE API (`https://127.0.0.1:8765`)

All **54 active routes** (`22 GET`, `32 POST`) require **both**:
- Valid mutual-TLS client certificate matching `LILA_TLS_ALLOWED_CLIENT_SHA256`
- Header `Authorization: Bearer <LILA_API_TOKEN>`
- For JSON `POST`: explicit `Content-Length` (`<= 1,000,000` bytes; `<= 4,096` bytes on `/owner/approvals/*`), no `Transfer-Encoding: chunked`, and `Content-Type: application/json; charset=utf-8`.

### Health, Chat & Model State
| Method & Path | Purpose | Notes / Payload |
|---|---|---|
| `GET /health`, `GET /status` | Service readiness, `.asi` cartridge path, voice flag, capability catalog version | Alias pair |
| `POST /chat` | Turn routed through serialized `LilaCore.think()` | `{text[, images, image_paths, video_paths, stream]}` -> `{response, tool_results, tool_results_omitted[, task_id]}` |
| `POST /chat/stream` | SSE token streaming (`text/event-stream`, `180s` socket timeout) | Accepts `{text[, images, image_paths, video_paths]}`; emits `answer_delta`, `answer_reset`, `answer_done`, `runtime.asi_reloaded`, `error` |
| `GET /eval` | Runtime `HarnessEvaluator` metrics from `logs/harness/traces.jsonl` | Overall + `by_model` stats |
| `GET /experiences` | Verified experience lookup (`?q=`) | Reads `memory/experiences.jsonl` |
| `GET /environment`, `GET /world` | Live `EnvironmentalWorldModel` + `WorkspaceEnvironment` graph snapshot | Includes USB/ADB/MCU device nodes |
| `GET /traces` | Harness execution trace entries (`?limit=50`, clamped `1..200`) | Includes independent verifier status |

### Tasks, Events & Sentinel
| Method & Path | Purpose | Notes / Payload |
|---|---|---|
| `GET /events` | Poll `VersionedEventStream` (`?since=0&limit=100`) | Cursor-based event replay (includes `capability.promoted`, `capability.rolled_back`, `notification.posted`, `runtime.asi_reloaded`) |
| `GET /events/stream` | Live SSE event stream (`Last-Event-ID` or `?since=0`, `?once=1`) | Heartbeat every `5s` (`1s` once-mode) |
| `GET /tasks`, `GET /tasks/{id}` | List active/recovered/scheduled tasks or fetch one task (`404` if missing) | Unifies `DaemonTaskCenter` + `BoundedTaskOrchestrator` |
| `GET /tasks/schedules` | List persisted scheduled jobs (`~/.local/share/lila/scheduled_tasks.json`) | — |
| `POST /tasks/schedule` | Enqueue one-shot/interval `TaskNode` DAG (`run_id`, `nodes`, `interval_seconds`, `run_at_utc`) | Immediate `tick()` when `run_at_utc` omitted; future/interval ticks + `schedule.json` reminders run live under `_start_monitor_if_needed()` in headless mode too |
| `POST /tasks/{id}/cancel` | Cancel running/pending task or active scheduled job run | Cancels both `DaemonTaskCenter` and `BackgroundTaskScheduler` runs (`cancel_run`) |
| `GET /sentinel/triage` | Read-only Sentinel host triage (`?sources=...`) | Never mutates host state |
| `POST /sentinel/triage` | Triage with validated `read_only=True` `host_facts` | Rejects mutating payloads |

### OIA Owner Auth, Approvals & Spoken Enrollment
| Method & Path | Purpose | Notes / Payload |
|---|---|---|
| `GET /owner/status` | OIA enrollment status, `session_valid`, provider availability | *(Active path is `/owner/status`)* |
| `POST /owner/enroll` | First-time typed Owner Phrase enrollment (`{phrase, confirmation}`) | `409` if already enrolled |
| `POST /owner/spoken/{start,stop,cancel}` | Live spoken phrase verification setup | `{}` on start; `{"session_id":"..."}` on stop/cancel |
| `GET /approvals`, `/approvals/{id}`, `/approvals/{id}/status` | List/inspect/poll redacted pending approval challenges | Arguments redacted (`arguments={}`); `30` reviewed resolvers (`power_action` intentionally unreviewed) |
| `POST /approvals/{id}/decision` | Low-level Step 4 HMAC proof endpoint | `403` without valid OIA `proof` |
| `POST /owner/approvals/{id}/decision` | Approve/reject using typed `{phrase, decision}` | Scrubs request body in `finally`; binds `OiaComputerUseApprovalGate` dispatch tokens on `computer_act` / `screen_capture` |
| `POST /owner/approvals/{id}/voice/{start,stop,cancel}` | Spoken OIA decision bound to challenge | `{}` on start; `{"session_id":"..."}` on stop/cancel |

### Voice (`vTalks`), Visual Perception (`M7`) & Capability Promotion (`M10`)
| Method & Path | Purpose | Notes / Payload |
|---|---|---|
| `GET /voice/status` | Current `vTalks` capture/ASR state | `idle`, `recording`, `transcribing`, etc. |
| `POST /voice/start`, `/voice/stop`, `/voice/cancel` | Bounded microphone session lifecycle | `{}` on start; `{"session_id":"..."}` on stop/cancel |
| `POST /perception/gesture` | Mint single-use HMAC gesture token | `{"scope":"window"\|"region"}` |
| `POST /perception/capture` | Store transient in-memory PNG capture | Requires `initiator="owner_gesture"` + gesture token |
| `POST /perception/observe`, `/perception/ocr` | Inspect or OCR an active `capture_id` | Revalidates digest & TTL (`Windows.Media.Ocr` via stdin + System32 fallback on WSL) |
| `POST /perception/{pause,resume,discard,stop}` | Instant visual perception pause, resume, or wipe | Discarding wipes RAM bytes |
| `GET /capabilities/candidates` | List current catalog version & candidate capabilities | Loads persisted `catalog_versions.json` + `candidates.json` |
| `POST /capabilities/candidates/{id}/promote`, `/capabilities/rollback` | Promote candidate (`owner_approved=True` -> `403` otherwise) or roll back | Live hot-reloads into `ToolRegistry`, updates `CapabilityEngine` bundles, and emits `capability.promoted` / `capability.rolled_back` SSE events |
| `GET /capabilities/engine` | Inspect Capability Engine summary, starter/authored bundles, skills & providers | Optional `?session_id=default` |
| `GET /capabilities/audit`, `/capabilities/gaps` | Verify immutable SHA-256 audit ledger (`?limit=50`) & detect capability gaps | Audit chain returns `integrity_ok` + tamper issues; gaps combine requests, trace failures & blocks |
| `POST /capabilities/discover`, `/activate`, `/deactivate` | Run Capability Engine discovery & session lifecycle control actions | Never bypasses Harness/OIA execution authority |
| `POST /capabilities/skills`, `/capabilities/tools/develop` | Author or evolve Skills (`evolve=true`), or test & quarantine candidate tools in M3 sandbox | Developed tools stay `awaiting_owner_approval=true` until promoted via `/capabilities/candidates/{id}/promote` |

---

## Resolved Operational Notes & Active Runtime Guarantees
- **Headless `_monitor_loop` & Timed Reminders (`service.py`):** `_start_monitor_if_needed()` starts `_monitor_thread` in `--headless` mode too, ticking `background_scheduler.tick()`, firing due `schedule.json` reminders (`notification.posted` + tray toast), and running debounced `.asi` cartridge hot-reload (`reload_asi_if_changed`, emitting `runtime.asi_reloaded`).
- **Live `CapabilityPromotionService` Hot-Reload (`service.py`, `capability_learning.py`):** `LilaDaemon.start()` calls `capability_learning.attach_live_registries(tool_registry=get_registry(), live_reload=True)` after `LilaCore.boot()`, hot-registering promoted tools immediately and re-syncing promoted capabilities on daemon restart.
- **Live `CapabilityEngine` Phases 1–3 (`service.py`, `src/capability_engine/`):** `LilaDaemon` initializes **11 bundles & 11 skills** (including `cap.sandbox-lab` / `sandbox_run`), bridges `CapabilityPromotionService` + `ToolRegistry` at startup, and exposes all 8 `/capabilities/*` discovery, audit, gap, skill, and sandboxed tool-development routes.
- **WSL → Windows System32 Bridge (`extended_tools.py`, `visual_perception.py`):** Systemd `lila.service` runs with a minimal `PATH` excluding Windows directories, so Core Audio `set_volume`, OCR (`powershell.exe`), clipboard, notifications, WiFi, and USB probes explicitly resolve `/mnt/c/Windows/System32/...`.
- **Compact Lazy Tool Index & Context Budget (`service.py`, `personality.py`, `executor.py`, `~/.config/lila/service.env`):** `LilaDaemon._create_lila_core()` defaults `lazy_tools=True` unless explicitly overridden via `LILA_LAZY_TOOLS=0`, and the tightened voice `PERSONALITY_CONSTITUTION` + category-grouped lazy index keeps the base OIA system prompt compact inside `LILA_N_CTX=6144` (`~/.config/lila/service.env` pins `LILA_LAZY_TOOLS=1` and `LILA_N_CTX=6144`).

---

## Proof & Verification

- **Live `lila.service` Runtime Check (Current Session, Post-Restart):**
  - `systemctl --user is-active lila.service`: **`active`** (`Main PID: 236017`, `LILA_LAZY_TOOLS=1`, `LILA_N_CTX=6144`, `Harness enabled: 51 registered tools`, `ASI v2.4 with Sieve [mode=fast] (speculative=on)`).
  - Live authenticated mTLS probes against `https://127.0.0.1:8765`:
    - `GET /status` -> `200`: `{"ready": true, "capability_engine": {"bundles": 11, "skills": 11, "callable_tools": 50, "audit_integrity_ok": true, ...}, ...}`.
    - `GET /capabilities/engine` -> `200` (`bundles: 11`, `skills: 11`); `GET /capabilities/audit?limit=5` -> `200` (`integrity_ok: true`, `issues: []`); `GET /capabilities/gaps` -> `200`; `POST /capabilities/discover` (`{"query": "sandbox python test"}`) -> `200` (`['skill.sandbox-build-and-test', 'cap.sandbox-lab', 'sandbox_run']`).
    - `GET /health`, `/eval`, `/environment`, `/tasks`, `/traces`, `/capabilities/candidates`, `/owner/status` -> all **`200` OK**.
    - Live `POST /chat` execution verified (`logs/interactions.jsonl`): `turn-93cfde1d5765` returned a clean reply with `prefix_cache_stats: {"ram": 2, "disk": 1, "miss": 0, "session": 1}` and zero `lila_asi_eval_batch(prefix)` errors.
- **Automated Harness, Capability Engine, OIA & Daemon Regression Suites (Current Session):**
  - Batch 1 (`test_harness_completion`, `test_daemon_target_presentation`, `test_harness_computer_use_and_context`, `test_harness_world_and_composition`, `test_m10_capability_learning`, `test_daemon_m6_m8_http`, `test_m2_end_to_end_security`): **38 passed, 0 failed in 21.451s**.
  - Extra Harness (`test_harness_frontier_phase1_3`, `test_harness_multi_agent_and_learning`, `test_harness_routing_and_eval`, `test_harness_workspace_and_tools`, `test_live_phase3_4_wiring`, `test_m5_durable_orchestration`): **35 passed, 0 failed in 12.313s**.
  - OIA / Manifests / Audit / Scheduler (`test_oia_approval_integration`, `test_oia_public_api`, `test_capability_manifests`, `test_approval_continuation`, `test_remaining_fixes_audit`, `test_daemon_background_scheduler`): **54 passed, 0 failed in 2.514s**.
  - Full Capability Engine (Phases 1–3), `sandbox_run`, Prompt, Core & Service Combined Run (`test_capability_engine`, `test_capability_engine_phases2_3`, `test_phase1_core_intelligence`, `test_conversation_reliability`, `test_static_prefix_and_lazy_tools`, `test_harness_completion`, `test_service_voice_api`, `test_daemon_approvals`, `test_daemon_m6_m8_http`, `test_m10_capability_learning`, `test_capability_manifests`, `test_remaining_fixes_audit`): **123 passed, 0 failed in 48.028s**.
