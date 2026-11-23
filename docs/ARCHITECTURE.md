# Lila System Architecture

## Big Picture (In Plain English)

**Lila** is built from independent, standalone-capable subsystems (ASI inference engine, `vTalks` voice ASR, Safety Harness, OIA identity vault, Windows Dynamic Island, and future standalone `Sensa` media intelligence) that compose cleanly together when running the full assistant — split across **Windows for human interaction** and **Linux/WSL for thinking, speech, security, and execution**:

1. **You interact on Windows** through the floating **Dynamic Island** (`Lila.Desktop.exe`) — typing messages, attaching photos or local videos, pressing `Right Ctrl` or `Pause` to speak, dragging to highlight a region of your screen, inspecting background tasks/world nodes/evals, or approving sensitive tool actions.
2. **Every request travels over mutual-TLS HTTPS (`https://127.0.0.1:8765`)** with a local CA, leaf SHA-256 certificate pinning, and a Bearer token in Windows Credential Manager. No plain HTTP fallback exists, and nothing leaves to external APIs unless you run an explicit network tool.
3. **The WSL Daemon (`lila.service` / `LilaDaemon`)** owns one long-lived `LilaCore` instance, keeps Parakeet voice ASR warm in RAM (`vTalks`), publishes live SSE updates (`/events/stream`, `/chat/stream`), runs scheduled jobs and timed reminders (`_monitor_loop` active in headless mode), hot-reloads promoted tools (`CapabilityPromotionService`) and `.asi` cartridges, and protects visual captures.
4. **`LilaCore` (Standalone ASI v2.4 Native Engine — Zero `llama_cpp`)** loads `.asi` model cartridges (`liblila_asi.so`, no `llama-cpp-python`), handles prompt reasoning, clean token streaming, local image OCR + local video ingestion (`media_ingest.py`), and up to `8` tool rounds — **but never authorizes or runs tools itself**.
5. **The Harness & OIA Kernel (`src/harness/` + `src/oia/`)** act as the safety bodyguard and executor: validating inputs, resolving canonical file/process/network/hardware/UI targets across `30` reviewed resolvers (while keeping `power_action` fail-closed), gating `computer_act` & `screen_capture` through `OiaComputerUseApprovalGate`, requiring cryptographic owner confirmation via Argon2id + AES-256-GCM + Step 4 HMAC proofs, running commands in bounded sandboxes, and verifying results independently.

---

## System Topology

```mermaid
flowchart LR
    Owner["Human Owner"] <--> Island["Windows Dynamic Island<br/>(Lila.Desktop.exe + Core)"]
    Island <-->|"mTLS 1.2+ & Bearer Token<br/>https://127.0.0.1:8765 + SSE"| Daemon["WSL Daemon<br/>(LilaDaemon / lila.service)"]
    Island -.->|"NamedPipe CLI Bridge<br/>--capture-screen / --input-action"| CU["Harness Computer-Use<br/>(NativeScreenCapture / NativeInput)"]

    subgraph WSL["WSL2 Local Runtime (Linux)"]
        Daemon --> vTalks["vTalks ASR<br/>(parecord + libparakeet.so / parakeet-cli)"]
        Daemon --> OIA["OIA Identity Vault<br/>(Argon2id + AES-256-GCM)"]
        Daemon --> Core["LilaCore Brain<br/>(Standalone ASI v2.4 .asi, zero llama_cpp)"]
        Daemon --> Events["VersionedEventStream +<br/>BackgroundTaskScheduler + Reminders"]
        Core -->|"untrusted <tool_call>"| Harness["HarnessExecutor & Policy Kernel<br/>(50 active / 53 defined + 6 opt Workstation)"]
        OIA -->|"Step 4 HMAC + OiaComputerUseApprovalGate"| Harness
        Harness --> Orchestrator["BoundedTaskOrchestrator (M5)<br/>+ compose_workflow + delegate_subtasks<br/>+ Live CapabilityPromotionService (M10)"]
        Harness --> World["EnvironmentalWorldModel<br/>(Host + USB / ADB / MCU + Win System32 Bridge)"]
        Harness --> Perception["VisualPerceptionBroker (M7)<br/>+ Windows.Media.Ocr (stdin) / Tesseract + media_ingest"]
        Harness --> Verify["BoundedProcessBroker (M3) +<br/>IndependentVerifierRegistry (M4)"]
    end
```

---

## Component Responsibilities

| Component | Where It Lives | Plain-English Responsibility | Deep-Dive Doc |
|---|---|---|---|
| **Dynamic Island** | `source/windows/Lila.Desktop/` & `Lila.Desktop.Core/` | Floating Windows pill/panel, non-stealing overlay, screen highlighter, Raw Input shortcuts, Inspector tabs, NamedPipe OS bridge | [ISLAND.md](./ISLAND.md) |
| **LilaCore & ASI v2.4** | `source/src/core/` | Standalone `.asi` inference (zero `llama_cpp`), live `.asi` reload, local OCR/video context extraction, streaming filters, 8-round tool loop, working-state compaction | [CORE.md](./CORE.md) |
| **Harness** | `source/src/harness/` | Policy checks, sandboxed processes, file-descriptor target locks, DAG orchestration, `compose_workflow`, `delegate_subtasks`, live computer-use gate, USB/MCU + Win bridge, `media_ingest`, live tool hot-reload | [HARNESS.md](./HARNESS.md) |
| **vTalks** | `source/src/vtalks/` | Local `parecord` capture, warm `libparakeet.so` streaming (`PulseStream` + `EdgeGuard` + `AnchorFlush`), private OIA voice capture | [VTALKS.md](./VTALKS.md) |
| **OIA & Transport** | `source/src/oia/` & `src/daemon/oia_harness.py` | Encrypted owner secret, challenge-bound approval proofs, `30` reviewed resolvers + `OiaComputerUseApprovalGate`, `VerifiedFileHandle` anti-TOCTOU, mTLS + SHA-256 leaf pinning | [OIA.md](./OIA.md) |
| **Daemon & Ops** | `source/src/daemon/` & `deploy/` | Systemd unit `lila.service`, provisioning scripts, HTTPS/SSE endpoints, headless `_monitor_loop` & timed reminders, live capability promotion events | [DAEMON_AND_OPERATIONS.md](./DAEMON_AND_OPERATIONS.md) |
| **Standalone Reuse** | All modular packages above | How to embed any standalone subsystem (ASI, UI, vTalks, Harness, OIA, future Sensa, REST/SSE client) without locking into full Lila | [STANDALONE_INTEGRATION_GUIDE.md](./STANDALONE_INTEGRATION_GUIDE.md) |

---

## Request Lifecycles at a Glance

### Text or Media Chat (`POST /chat` or `/chat/stream`)
1. Island sends prompt (plus optional highlighted region, local `images`/`image_paths`, or `video_paths`) -> `LilaDaemon` serializes via `_interaction_lock` -> `LilaCore.think()`.
2. Because the native `.asi` C runtime (`v2.4`) is text-only today (no `llama_cpp`), attached images are extracted locally via OCR (`Windows.Media.Ocr` via stdin / Tesseract), and attached local videos (`.mp4`/`.mov`/`.mkv`/`.webm`/`.avi`/`.m4v`, `<= 250 MB`) are inspected via `media_ingest.py` (`ffprobe` metadata + `ffmpeg` keyframes -> OCR + optional `vTalks` Parakeet audio transcription).
3. Text deltas stream cleanly through `IncrementalVisibleStreamFilter` (hiding internal `<think>` / `<tool_call>` tags and accidental secret patterns).
4. Any `<tool_call>` passes through `HarnessExecutor`: auto-approved read/info/delegation calls run immediately (multi-call turns execute on `BoundedTaskOrchestrator`); approval-gated calls pause cleanly behind OIA challenges (`30` reviewed resolvers + `OiaComputerUseApprovalGate`, while unreviewed `power_action` fails closed); outcomes verify and write to `logs/harness/traces.jsonl` + `memory/experiences.jsonl`.

### Push-to-Talk Voice (`Right Ctrl` / `Pause`)
1. Windows Raw Input detects `Right Ctrl` hold or `Pause` toggle without swallowing desktop keys.
2. `POST /voice/start` starts `parecord --raw` (`16 kHz` mono PCM); `vTalks-PulseStream` + `VTalksEdgeGuard` emit live `voice.transcript` SSE updates to the Island.
3. `POST /voice/stop` finishes via `vTalks-AnchorFlush` (full-context pass for `<= 15s` utterances) and passes the unmodified transcript to `LilaCore.think()`.

---

## Proof & System Verification Snapshot (Observed Live)

- **`lila.service` (systemd user daemon):** Active (`active (running)`) on `https://127.0.0.1:8765`, booting `models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.asi` via **`ASI v2.4 with Sieve [mode=fast] (speculative=on)`**, loading **`51` registered tools** (`54` defined Core+Harness including `sandbox_run` and `3` disabled memory tools; plus `6` optional Workstation tools). `LilaDaemon` defaults `lazy_tools=True` (`LILA_LAZY_TOOLS=1` + `LILA_N_CTX=6144` in `~/.config/lila/service.env`), with the tightened voice constitution + category-grouped lazy index and full **Phases 1–3** `CapabilityEngine` (`11` bundles, `11` skills, `50` active callable tools, immutable hash-chained audit ledger) wired live.
- **Live mTLS REST Probes (`https://127.0.0.1:8765`):** Verified `200 OK` on `/status` (`MainPID=236017`, `ready: true`), `/capabilities/engine` (`bundles: 11`, `skills: 11`), `/capabilities/audit` (`integrity_ok: true`, `issues: []`), `/capabilities/gaps`, `POST /capabilities/discover`, plus `/health`, `/eval`, `/environment`, `/tasks`, `/traces`, `/capabilities/candidates`, and `/owner/status`, and verified live `POST /chat` execution through `lila.service` with zero `lila_asi_eval_batch(prefix)` errors (`turn-93cfde1d5765`).
- **Harness, Capability Engine, OIA & Daemon Verification Suites (Observed after final edits):**
  - Core Harness & Completion (`test_harness_completion`, `test_daemon_target_presentation`, `test_harness_computer_use_and_context`, `test_harness_world_and_composition`, `test_m10_capability_learning`, `test_daemon_m6_m8_http`, `test_m2_end_to_end_security`): **38/38 passed** (`21.451s`).
  - Phase 1–4 Orchestration, Multi-Agent, Eval & Tools (`test_harness_frontier_phase1_3`, `test_harness_multi_agent_and_learning`, `test_harness_routing_and_eval`, `test_harness_workspace_and_tools`, `test_live_phase3_4_wiring`, `test_m5_durable_orchestration`): **35/35 passed** (`12.313s`).
  - OIA, Manifests, Audit & Scheduler (`test_oia_approval_integration`, `test_oia_public_api`, `test_capability_manifests`, `test_approval_continuation`, `test_remaining_fixes_audit`, `test_daemon_background_scheduler`): **54/54 passed** (`2.514s`).
  - Full Capability Engine (Phases 1–3) + Core + Harness + Daemon Combined Run (`test_capability_engine`, `test_capability_engine_phases2_3`, `test_phase1_core_intelligence`, `test_conversation_reliability`, `test_static_prefix_and_lazy_tools`, `test_harness_completion`, `test_service_voice_api`, `test_daemon_approvals`, `test_daemon_m6_m8_http`, `test_m10_capability_learning`, `test_capability_manifests`, `test_remaining_fixes_audit`): **123/123 passed** (`48.028s`).
