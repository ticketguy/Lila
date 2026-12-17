# Lila Harness (Tools, Security, Background Automation & Computer Control)

## What It Is (In Plain English)

If `LilaCore` is the brain that decides what it wants to do, the **Harness** (`source/src/harness/`) is Lila's body and safety harness combined. It makes sure:
1. The AI can use real tools (reading/patching files, running bounded commands, checking USB/ADB phones or microcontrollers, reading the screen, managing scheduled tasks).
2. The AI can **never** run dangerous actions just because it wrote a convincing message or `<tool_call>` tag — every risky tool hits strict policies, path checks, sandboxes, and Owner Interaction Authority (OIA) approvals.
3. Multi-step work doesn't vanish if Lila restarts — tasks run with checkpoints, locks, and independent postcondition verification.

---

## Tool Inventory (`54` Defined, `51` Enabled by Default)

- `source/src/harness/system_tools.py` (**26 tools**): `file_read`, `file_write`, `file_patch` (enforces read-before-write + backup), `rollback_file_backup`, `file_append`, `file_list`, `file_delete`, `bash`, `memory_store` *(disabled)*, `memory_recall` *(disabled)*, `memory_list` *(disabled)*, `schedule_add`, `schedule_list`, `web_fetch`, `current_time`, `self_status`, `self_log`, `environment_info`, `request_owner_approval`, `task_create`, `task_update`, `task_cancel`, `task_list`, `compose_workflow`, `delegate_subtasks`, `sandbox_run` *(M3 on-demand namespace test runner; optional isolated testing tool that never blocks normal workspace building)*.
- `source/src/harness/extended_tools.py` (**28 tools**): `tcp_connect`, `udp_send`, `tcp_listen`, `ssh_exec`, `wifi_scan`, `wifi_connect`, `dns_lookup`, `ping`, `http_request`, `gpio_write`, `gpio_read`, `i2c_transfer`, `spi_transfer`, `serial_write`, `serial_read`, `usb_list`, `set_volume`, `power_action`, `notify_user`, `clipboard_get`, `clipboard_set`, `screen_capture`, `computer_observe`, `computer_act`, `island_control`, `screen_present`, `web_search`, `file_search`.
- **Policy Breakdown:** Of those 54 core+extended tools, `22` run automatically (`auto`), `29` require owner approval (`approval`), and `3` legacy local-memory tools are denied (`disabled`) — which is why `lila.service` logs **`51 registered tools`** in `available_tools` at startup.
- **Optional Workstation Pack (`source/src/workstation/tools.py`, `LILA_WORKSTATION_ENABLED=1`):** Adds **6** read-only workstation metadata tools (making **60** total defined capabilities in `LEGACY_CAPABILITY_IDS`).

---

## Key Subsystems Inside `source/src/harness/`

### 1. Execution & Security Kernel (`executor.py`, `permissions.py`, `capabilities.py`, `execution_context.py`, `legacy_adapter.py`, `pending_invocations.py`, `approval_*.py`, `file_targets.py`, `permission_decisions.py`)
- **`PermissionManager` + `HarnessExecutor`:** Every tool call is validated for argument types, workspace boundary safety (`FileListScopeError` blocks path escapes and symlinks), and policy disposition (`auto`, `approval`, `disabled`). Unlisted high-risk tools default to `approval`.
- **M2B Multi-Step Approval Binding:** Approval-required operations bind canonical `TargetBinding` metadata across **`30` reviewed OIA resolvers** (`src/daemon/oia_harness.py`): `file_read` (`filesystem.file` + `VerifiedFileHandle` anti-TOCTOU), `file_list` (`filesystem.directory`), `file_write`/`file_append`/`file_patch`/`rollback_file_backup`/`file_delete` (`filesystem.file_mutation` with inode/mtime snapshot), `bash`, `compose_workflow`, `request_owner_approval`, network, hardware, schedule, notification, volume, clipboard, and perception/computer-use tools. Only **`power_action`** intentionally remains without a resolver as the fail-closed test sentinel (`target.binding_policy_unavailable`).
- **Shadow Observation (`M2A`):** Records structured permission decision observations without widening runtime authority.

### 2. Bounded Process Sandbox & Verification (`isolation.py`, `workspace.py`, `verification.py`)
- **`BoundedProcessBroker` (`M3`):** Runs `bash`, extended CLI tools, and untrusted candidate capability tests inside Linux namespace/resource limits (`LinuxNamespacesSandboxBackend` / `FailClosedSandboxBackend`), collecting artifacts without leaking unbounded background processes.
- **`WorkspaceEnvironment` & `StagedPatchWorkspace`:** Library primitives for staged patch isolation (snapshot/commit/rollback).
- **`IndependentVerifierRegistry` & `CorrelatedTraceStore` (`M4`):** Independent verifiers (`FilePostconditionVerifier`, `CommandPostconditionVerifier`, `ServiceHealthProbeVerifier`) cross-check outcomes and log correlated audit traces to `logs/harness/traces.jsonl` (served at `GET /traces`).

### 3. Durable Task Orchestrator & Daemon Scheduler (`orchestration.py` + `daemon/service.py`)
- **`BoundedTaskOrchestrator` (`M5`):** Runs DAGs of `TaskNode` steps in parallel (default `max_workers=2`), acquires canonical resource locks (`CanonicalResourceLockManager`), saves checkpoints in `DurableCheckpointStore` (`~/.local/share/lila/harness_checkpoints.json`), and recovers cleanly on restart (marking non-idempotent interrupted nodes `uncertain` and publishing `task.uncertain` on SSE).
- **`LilaCore` wiring & Cancellation:** Multi-tool turns (`len(calls) > 1`) route through `BoundedTaskOrchestrator`. Per-run `cancel_run` / `cancel_event` let `POST /tasks/{id}/cancel` cancel both tracked agent tasks and scheduled background jobs.
- **`BackgroundTaskScheduler` (`source/src/daemon/service.py`):** Persists one-shot and recurring jobs in `~/.local/share/lila/scheduled_tasks.json`, ticks inside `LilaDaemon._monitor_loop()` (**running in both headless `--headless` mode and interactive mode** via `_start_monitor_if_needed()`), processes due `schedule.json` reminders (`parse_schedule_time` + `_process_due_reminders`), and streams `task.started`, `task.completed`, `task.failed`, `task.cancelled`, and `notification.posted` events (`GET /tasks`, `GET /tasks/schedules`, `POST /tasks/schedule`).

### 4. Visual Perception, Native Computer Use & Media Ingestion (`visual_perception.py`, `computer_use.py`, `media_ingest.py`)
- **`VisualPerceptionBroker` (`M7`):** Enforces explicit capture scopes (`CaptureScope`), single-use HMAC gesture tokens (`GestureTokenIssuer`), short in-memory TTLs, live indicator state, pause/resume/discard/stop controls, and digest revalidation before any vision read or UI click.
- **Live OCR Pipeline (`_ocr_image_bytes`):** Tries `pytesseract` -> `tesseract` CLI -> WSL-to-Windows `powershell.exe` (with explicit `/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe` fallback for systemd environments) `Windows.Media.Ocr.OcrEngine` receiving PNG bytes safely via **`stdin`**.
- **Local Video Media Ingestion (`source/src/harness/media_ingest.py`):** Extracts metadata, keyframes (+ OCR), and optional `vTalks` Parakeet audio transcripts from `.mp4`/`.mov`/`.mkv`/`.webm`/`.avi`/`.m4v` (`<= 250 MB`) via `ffprobe` / `ffmpeg`, with **zero `llama_cpp`**.
- **`ComputerUseAdapter` + Live `OiaComputerUseApprovalGate`:** Routes Windows captures, UI inputs (`click`, `type_text`, `key_combo`, `focus_window`), Core Audio `set_volume` (`IAudioEndpointVolume`), clipboard, notifications, WiFi, and USB probes through explicit `/mnt/c/Windows/System32/...` / `Lila.Desktop.exe` NamedPipe/CLI bridges. On `LilaDaemon`, `configure_computer_use(broker=self.visual_perception, approval_gate=self.computer_use_approval_gate)` is wired live at startup and binds `OiaComputerUseApprovalGate` single-use HMAC dispatch tokens strictly to verified OIA approvals (`_respond_with_evidence`), failing closed outside an approved OIA dispatch.

### 5. World Model, Composition Workflows & Multi-Agent Delegation (`world_model.py`, `composition.py`, `multi_agent.py`)
- **`EnvironmentalWorldModel`:** Builds a live graph (`EnvironmentNode` / `EnvironmentEdge`) covering the host machine, OS, Python runtime, filesystem workspace, plus **USB / ADB / MTP phone & microcontroller serial probes** (`default_usb_phone_and_mcu_probe` scanning Windows PnP / ADB / `/dev/ttyACM*` / `/dev/ttyUSB*` / MTP mounts). Exposed live on `GET /environment` and `GET /world` with progressive capability disclosure (`query_possible_operations`).
- **`compose_workflow` (`CapabilityCompositionEngine`):** Exposed as an approval-gated tool (`moderate`, `approval`) that validates acyclic multi-step DAGs (`<= 16` steps), enforces typed output contracts and `$prev`/`$ctx` bindings, executes nested steps strictly through Harness policy/verification (refusing `approval`/`disabled` nested tools so OIA can never be bypassed), and runs reverse-order saga rollbacks on failure.
- **`delegate_subtasks` (`MultiAgentCoordinator`):** Exposed as an auto-approved coordinator tool (`low`, `auto`) delegating `1..8` isolated subtasks across specialist roles (`research`, `verification`, `security`, `engineering`), enforcing `SingleWriterLockTable`, read-only `AgentSpec` allowlists + policy checks, and automatic `VERIFICATION` invocation when specialist claims conflict.

### 6. Capability Learning & Live Hot-Reload (`capability_learning.py`) & Experience Loop (`experience_loop.py`)
- **`CapabilityPromotionService` (`M10`):** Accepts quarantined tool candidates, checks AST safety + sandboxed tests inside `BoundedProcessBroker`, persists both `catalog_versions.json` and `candidates.json`, requires `owner_approved=True`, and supports instant `rollback()`. On `LilaDaemon.start()`, `attach_live_registries(tool_registry=get_registry(), live_reload=True)` is wired live so promotions/rollbacks hot-register or unregister tools immediately and publish `capability.promoted` and `capability.rolled_back` SSE events (`/capabilities/candidates`, `/capabilities/candidates/{id}/promote`, `/capabilities/rollback`).
- **`ExperienceExtractor` & `ExperienceStore`:** Converts verified multi-step tool outcomes into structured records (`memory/experiences.jsonl`, served at `GET /experiences`), promoting only entries with `success=True` and non-null verification evidence.

### 7. Standalone Capability Engine Phases 1–3 (`src/capability_engine/` + `sandbox_run` + `executor.py`)
- **`sandbox_run` (`low`/`auto`):** First-class Harness tool powered by `execute_python_in_m3_sandbox` (`src/harness/isolation.py`), giving Lila an on-demand isolated M3 namespace sandbox to verify code/builds safely when she chooses—without blocking normal workspace authoring.
- **`HarnessCapabilityAdapter` + Phases 1–3 Services:** `HarnessExecutor` optionally accepts `capability_adapter=HarnessCapabilityAdapter(engine)` (keeping existing callers unchanged when omitted). `LilaDaemon` wires `CapabilityEngine` live with **11 starter bundles & 11 skills** (`cap.sandbox-lab`, `SkillAuthoringService`, `ToolDevelopmentPipeline`, `CapabilityEvolutionEngine`, `ExternalProviderRegistry`, and immutable hash-chained `CapabilityAuditLedger`), enforcing strict inactive-tool gating (`capability.inactive`) and keeping `PermissionManager` + OIA as sole execution authorities. See [CAPABILITY_ENGINE_SPEC.md](./CAPABILITY_ENGINE_SPEC.md).

---

## Proof & Verification

- **Completion, OIA Resolvers, Computer-Use Gate, Composition, Multi-Agent & Hot-Reload (`tests/test_harness_completion.py` + Suite Batch 1):**
  - `test_harness_completion`, `test_daemon_target_presentation`, `test_harness_computer_use_and_context`, `test_harness_world_and_composition`, `test_m10_capability_learning`, `test_daemon_m6_m8_http`, `test_m2_end_to_end_security`: **38 passed, 0 failed in 21.451s**.
- **Phase 1–4 Orchestration, Multi-Agent, Eval & Workspace Suites:**
  - `test_harness_frontier_phase1_3`, `test_harness_multi_agent_and_learning`, `test_harness_routing_and_eval`, `test_harness_workspace_and_tools`, `test_live_phase3_4_wiring`, `test_m5_durable_orchestration`: **35 passed, 0 failed in 12.313s** (with `LilaCore` booting `50 registered tools`).
- **OIA, Manifests, Remaining Fixes Audit & Background Scheduler Suites:**
  - `test_oia_approval_integration`, `test_oia_public_api`, `test_capability_manifests`, `test_approval_continuation`, `test_remaining_fixes_audit`, `test_daemon_background_scheduler`: **54 passed, 0 failed in 2.514s**.
- **Standalone Capability Engine (Phases 1–3), `sandbox_run` & Combined Regression Run:**
  - `test_capability_engine`, `test_capability_engine_phases2_3`, `test_phase1_core_intelligence`, `test_conversation_reliability`, `test_static_prefix_and_lazy_tools`, `test_harness_completion`, `test_service_voice_api`, `test_daemon_approvals`, `test_daemon_m6_m8_http`, `test_m10_capability_learning`, `test_capability_manifests`, `test_remaining_fixes_audit`: **123 passed, 0 failed in 48.028s**.

---

## v2.10.0 Real-Time Parallelism, Six-Clock Telemetry & MCP Server Update
- **Unlimited True Parallel Subagents:** `LilaSubagentSlot` grows dynamically with isolated `LilaContextWindow` + `cancel_flag`, lock-free parallel cloud inference, and `lila_asi_bridge_chat_parallel()` for concurrent local ASI sessions (`0` changes to `engine/asi/`).
- **SSE Push + Streaming Action Dispatch:** `GET /events/stream` pushes host actions in `< 3 ms` via `pthread_cond_t` wakeup, while `on_stream_action` dispatches safe `device_act` commands mid-stream.
- **Six-Clock Telemetry (`GET /harness/clocks`):** Records `observe_ms`, `transport_ms`, `infer_ms`, `dispatch_ms`, `app_resp_ms`, and `feedback_ms` into `~/.local/share/lila/runs/blue_knight.jsonl`.
- **Blue Knight MCP Server (`POST /mcp` & `lila-cli --mcp`):** Exposes `ui_tree`, `screen_observe`, `device_act`, `host_control`, `subagent_spawn`, `subagent_list`, and `harness_clocks` over JSON-RPC 2.0 behind mTLS + `lila_policy`.
- **Blue Knight Cross-OS Computer Use (`lila_act.c`, `lila_daemon.c`, `lila_island_win32.c`, `companion/lila_host_agent.py`):**
  - `ui_tree` (`POST /ui/tree`) returns live semantic UI elements `{role, name, x, y, w, h}` on Windows (Win32 + UIA), macOS (`AXUIElement`), and Linux (`AT-SPI`).
  - `device_act` supports `click`, `double_click`, `right_click`, `move`, `drag`, `scroll`, `key` (full modifier combos), `KEYEVENTF_UNICODE` `type`, `clipboard_set`, and `clipboard_get`, guarded by Double-`Esc` emergency kill switch, `1500 ms` Human Input Priority, and `lila_frame_dhash64` perception diffing.
- **C11 Harness Subagent Spawner (`subagent_spawn`, `subagent_status`, `subagent_list`, `GET /subagents`, `POST /subagents/spawn`):**
  - 16 thread-safe background worker slots executing `run_chat_with_tools` in parallel and emitting `subagent_done` events.
- **Unlimited Dynamic Skill Book (`lila_skills.h/.c`) & 12-Round Root-Cause Loop:**
  - Dynamically growing heap-allocated skill registry with `--self-test` sandbox verification, anti-spam code/description deduplication (`reused_existing_skill:<name>`), `@host` promotion, and a 16-entry before/after Change Journal (`harness_diagnose`, `GET /harness/journal`).
