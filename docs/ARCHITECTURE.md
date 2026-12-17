# Lila System Architecture (Pure-C11 Unified Runtime)

## Overview

**Lila** is composed of independent, standalone-capable Pure-C11 engines connected together by **LilaHub (ABI v1)** with zero `.NET` and zero Python in the core daemon or desktop UI:

1. **Windows Desktop Presence & Native HTTPS Phone Companion (`native/lila_island/lila_island.exe`, `v2.9.0`):**
   - Translucent frosted-glass floating Island + borderless floating Dynamic Island pill + **Ambient "No-UI" brain control** (`POST /ui/control` / `ui_control`) + **6-tab Hub & Tasks Drawer** (`System Info`, `Hub`, `Devices`, `Capabilities`, `Harness`, `Tasks`).
   - Connects over **persistent HTTP/1.1 Keep-Alive mTLS 1.2** (`lila_schannel.c`) with `400 ms` background event polling + two-way `/events/ack`.
   - Hosts the **Blue Knight Windows Driver** (`ui_tree`, `screen_observe` JPEG capture, `KEYEVENTF_UNICODE` typing, `double_click`, `right_click`, `drag`, clipboard, `host_control`) and the **Native Win32 SChannel HTTPS Phone Companion** (`lila_companion_srv.c` + `lila_qr.c` on `:8768` with direct camera `Eye`, `Mic`, and `File` upload).
   - Auto-loads persistent chat history, provides bubble context actions (`Copy`, `Reply`, `Forward`, `Highlight`) and clickable `Open <artifact>` pills, streams Kokoro-82M voice replies clause-by-clause, and supports `Right Ctrl` / `Fn+P` Always-Active Voice.
2. **Headless Pure-C11 Daemon, CLI & Relay (`native/lila-daemon-c11`, `native/lila-cli`, `native/lila-relay`):**
   - Uses a provider-neutral Pure-C11 inference interface (`lila_inference.h` / `lila_inference.c`): **ASI v2.7** (default, `liblila_asi.so` via `dlopen`, zero changes to `engine/asi/`), any **OpenAI-compatible HTTP/HTTPS endpoint** (local servers, custom routers, OpenAI, Gemini, OpenRouter, Groq), or **direct Anthropic `/v1/messages`** (`LILA_LLM_PROVIDER=anthropic`), served over persistent Keep-Alive mTLS REST + SSE on `https://127.0.0.1:8765`.
   - **Architectural rule:** The model only proposes actions; Lila's C11 harness (`lila_policy`, OIA approvals, `lila_sandbox`) authorizes and executes every tool call (`sandbox_write`, `sandbox_run`, `artifact_create`, etc.) and persists turns to `~/.local/share/lila/conversations/history.jsonl`.
   - `lila-relay` provides a standalone Pure-C11 relay server for far-away paired devices when local no-internet LAN is unreachable.
3. **Strict Architectural Separation:**
   - **`lila_hub` (`native/lila_hub/`):** Pure connector board (auto-discovers built-ins, drop-in `plugins/*/lila_plugin.json`, and remote Edge/MCU nodes over HTTP `/cmd`). Does **not** own capability logic.
   - **`lila_capabilities` (`native/lila_capabilities/`):** Independent zero-`malloc` Capability Engine owning versioned skills/bundles, prompt-injection filtering, SHA-256 hash-chained audit ledger, task-scoped activation, Context Reclamation, and gap tracking. During chat, `lila-daemon-c11` automatically activates matching capabilities (`system.hardware`, `hub.systems`, `media.sensa`), injects live verified C11 telemetry into the turn context, and reclaims immediately after.
   - **`lila_harness` + `lila_sandbox` + `lila_oia`:** Fail-closed policy enforcement (`lila_policy.c`), one-use Owner Approvals verified by PBKDF2-HMAC-SHA256 (`lila_oia.c`), scrubbed-env fixed-argv sandbox execution (`lila_sandbox.c`), and verified execution traces.
   - **`lila_system` (`native/lila_system/`):** Read-only host hardware & performance telemetry (`lila-sentinel`: CPU model, cores, MHz, live CPU %, 1m load, RAM/Swap, Disk, Daemon RSS, uptime), one-shot CSPRNG gesture tokens (`lila-perception`), and workstation registry.
   - **`lila_sensa` (`native/lila_sensa/` + `src/sensa/native/libsensa_native.so`):** Auto-loaded C11 adapter verifying 8 native vision, Hungarian tracking, and STFT/RNNoise audio kernels.
   - **`vTalks` (`src/vtalks/`):** C11 DSP (`libvtalks_dsp.so`), C11 cross-OS audio (`libvtalks_audio.so`, `vtalks_audio.dll`), and Kokoro-82M neural TTS (`/voice/speak`).

---

## System Topology

```mermaid
flowchart LR
    Owner["Human Owner"] <--> Island["Pure-C11 Lila Island<br/>(lila_island.exe | 261 KB | ~14 MB RAM)"]
    Island <-->|"Persistent mTLS 1.2 Keep-Alive + SSE<br/>https://127.0.0.1:8765"| Daemon["Pure-C11 Daemon<br/>(lila-daemon-c11 | 122 KB)"]

    subgraph Hub["LilaHub Connector Board (ABI v1 — Auto-Discovery)"]
        Daemon --> ASI["lila-asi<br/>(liblila_asi.so via dlopen)"]
        Daemon --> Caps["lila-capabilities<br/>(Standalone, SHA-256 Audit + Reclamation)"]
        Daemon --> Harness["lila-harness + lila-sandbox<br/>(Fail-Closed Policy + One-Use Approvals)"]
        Daemon --> OIA["lila-oia<br/>(PBKDF2-SHA256 + Lockout)"]
        Daemon --> Sentinel["lila-sentinel + lila-perception<br/>(Live Hardware/Perf Telemetry)"]
        Daemon --> Sensa["lila-sensa<br/>(8/8 Native C11 Vision & Audio Kernels)"]
        Daemon --> VTalks["lila-vtalks<br/>(C11 DSP + Kokoro-82M Voice)"]
        Daemon --> Plugins["Drop-in plugins/*/lila_plugin.json<br/>+ Edge/MCU HTTP /cmd Nodes"]
    end
```

---

## Live mTLS Endpoints (`https://127.0.0.1:8765`)

| Endpoint | Module | Purpose |
|---|---|---|
| `GET /health`, `/status` | `lila_daemon` | Runtime state, ASI model, `harness_version` (`2.10.0`), `blue_knight_version`, `tok/s`, mTLS, OIA |
| `POST /chat`, `POST /chat/cancel` | `lila_asi_bridge` | JSON or live SSE token streaming (supports `image_base64` vision + streaming action dispatch) |
| `GET /events/stream`, `GET /events`, `POST /events/ack` | `lila_tasks` | `< 3 ms` SSE push host action stream + polling fallback + two-way host evidence |
| `POST /ui/tree`, `POST /screen/frame` | `lila-perception` | Blue Knight live UI accessibility tree + `1.5 Hz` `dHash64` change-gated JPEG / Phone Eye frames |
| `GET /subagents`, `POST /subagents/spawn` | `lila-harness` | Unlimited true parallel C11 subagent workers (isolated context + parallel local ASI / cloud) |
| `GET /harness/clocks`, `POST /mcp` | `lila-harness` | Six-Clock latency telemetry (`runs/blue_knight.jsonl`) + JSON-RPC 2.0 MCP Server |
| `GET /tasks`, `POST /tasks/add`, `/tasks/tick` | `lila_tasks` | Autonomous background reminders, health/file/device watches |
| `POST /skills/author`, `GET /skills`, `POST /skills/run` | `lila-capabilities` | Unlimited Dynamic Skill Book with sandbox `--self-test`, anti-spam dedup, `@host` promotion |
| `GET /harness/journal`, `POST /ui/control` | `lila-harness` | 16-entry before/after Change Journal + brain-controlled Island UI actions |
| `GET /hub/status` | `lila_hub` | Auto-discovered standalones, drop-in plugins, and Edge/MCU nodes |
| `GET /sentinel/triage` | `lila_system` | Live CPU model/cores/MHz/%, load, RAM/Swap, Disk, Daemon RSS, uptime |
| `GET /sensa/status` | `lila_sensa` | Verified native C11 Sensa vision & audio kernel status (`8/8`) |
| `GET /capabilities/snapshot`, `/audit` | `lila_capabilities` | Registered/active skills, reclamations, gaps, SHA-256 audit chain integrity |
| `POST /capabilities/activate`, `/reclaim`, `/register` | `lila_capabilities` | Task-scoped activation, Context Reclamation, injection-checked registration |
| `POST /tools/invoke`, `GET /approvals`, `GET /traces` | `lila_harness` | Policy-checked tool invocation, pending approvals, verified execution traces |
| `POST /owner/enroll`, `/owner/verify`, `/owner/approvals/<id>/decision` | `lila_oia` + `lila_harness` | Owner passphrase enrollment, verification, and one-use approval decisions |
| `GET /sandbox/status` | `lila_sandbox` | Host isolation probe (`rlimit_broker` / `bwrap`) |
| `POST /voice/speak`, `/voice/start`, `/voice/stop`, `/voice/cancel` | `vTalks` | Kokoro-82M 24 kHz WAV speech synthesis and voice session control |
