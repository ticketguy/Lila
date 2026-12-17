# Lila — Pure-C11 Local-First AI Assistant & Modular Ecosystem

Lila is a private, local-first personal AI assistant engineered in **Pure C11** for desktop, mobile, edge SBCs, and bare-metal microcontrollers — built from independent, standalone-capable TicketLabs engines connected through **LilaHub (ABI v1)**:

- **Provider-Neutral Inference ABI (`native/lila_core/lila_inference.h`)** — decouples Lila's C11 orchestration from any single model:
  - **ASI v2.7 Native Inference Engine** (`engine/asi/`, untouched) — runs `.asi` model cartridges locally on CPU (`~22 tok/s` on 2-core Broadwell AVX2) with dynamic `engine_version` & cartridge metadata, prefix KV/SSM cache reuse, `4096`-token context, and 24-token loop guard.
  - **Generic OpenAI-Compatible & Direct Anthropic Backends** — connects to any local server, custom router, OpenAI, Gemini OpenAI-compat, or direct Anthropic `/v1/messages` (`--llm-provider`, `--llm-url`, `--llm-model`, optional `--llm-key` / `POST /inference/configure`) with native tool normalization while keeping all policy, OIA approvals, and sandbox execution strictly in Lila's C11 runtime.
- **Pure-C11 Headless Daemon & CLI** (`native/lila-daemon-c11`, `native/lila-cli`, `native/lila-relay`) — persistent HTTP/1.1 Keep-Alive mTLS 1.2 server (`https://127.0.0.1:8765`), persistent JSONL conversation history, general sandboxed `<tool_call>` loop (`sandbox_write`, `sandbox_run`, `artifact_create`), zero Python in core runtime, `~1 s` cold boot.
- **Standalone C11 Capability Engine** (`native/lila_capabilities/` + `native/lila_core/lila_skills.c`, `v2.9.0`) — strictly separate from `lila_hub`; owns versioned skills & bundles, **Unlimited Dynamic Skill Book** (`realloc`, anti-spam deduplication, `@host` promotion), prompt-injection filtering, SHA-256 hash-chained audit ledger with tamper detection, task-scoped activation, and Context Reclamation.
- **Standalone C11 Harness, Blue Knight & Subagents** (`native/lila_harness/`, `native/lila_sandbox/`, `native/lila_core/lila_policy.c`, `native/lila_core/lila_act.c`, `native/lila_core/lila_mcp.c`, `v3.0.0`) — fail-closed tool authorization, one-use Owner Approvals verified via OIA PBKDF2-SHA256, **Blue Knight Cross-OS Computer Use** (`ui_tree`, `screen_observe` JPEG + `1.5 Hz` change-gated `dHash64` watcher, DPI-aware `MOUSEEVENTF_VIRTUALDESK` `device_act`, `host_control`, `companion/lila_host_agent.py`), **Unlimited True Parallel Subagents** (local ASI per-call sessions + cloud parallel HTTP, isolated context), **Real-Time SSE `/events/stream`** (`< 3 ms` push), **Streaming Action Dispatch**, **Six-Clock Telemetry & Replay** (`GET /harness/clocks` + `deploy/lila_bench.py`), **Blue Knight MCP Server** (`POST /mcp` & `lila-cli --mcp`), **12-Round Root-Cause Loop**, and scrubbed-env isolation.
- **Standalone C11 OIA** (`native/lila_core/lila_oia.c`) — RFC 6234 SHA-256 + PBKDF2-HMAC-SHA256 (`60,000` rounds), compact 64-byte `LOIA` profile, lockout protection.
- **Standalone C11 LilaHub Connector Board & Device Coordinator** (`native/lila_hub/`, `v2.0.0`, `-DLILA_HUB_BAREMETAL` MCU-ready, plus `native/lila_relay/`) — auto-discovers built-in standalones, drop-in `plugins/*/lila_plugin.json`, and pairs phones/MCUs with automatic **Close (LAN) ↔ Far (`lila-relay`)** failover (`deploy/relay_server_setup.md`).
- **Standalone C11 Sensa** (`native/lila_sensa/` + `src/sensa/native/libsensa_native.so`) — 8 compiled C11 vision, Hungarian tracking, and STFT/RNNoise audio kernels auto-loaded on `lila_hub`.
- **vTalks Full-Duplex Voice** (`src/vtalks/`, `v2.0.0`) — Pure-C11 DSP (`libvtalks_dsp.so`: zero-alloc NLMS AEC + DTD, `< 350 ms` backchannel vs `>= 420 ms` barge-in with 70 ms cosine fade, VTalks-StressBridge prosody tags) + cross-OS audio (`libvtalks_audio.so`, `vtalks_audio.dll`) + warm persistent Kokoro-82M clause TTS + Always-Active Voice Mode (`Fn+P` / `Pause`).
- **Pure-C11 Windows Floating Island & Native HTTPS Phone Companion** (`native/lila_island/`, `v2.9.0`, `~20 MB` RAM, zero `.NET`) — pixel-exact frosted-glass Island, native Windows Schannel mTLS Keep-Alive, **Ambient "No-UI" brain control** (`POST /ui/control`), persistent chat history + bubble context menu + clickable artifact pills, **6-tab System Info, Harness Hub & Tasks Drawer** (`System Info`, `Hub`, `Devices`, `Capabilities`, `Harness`, `Tasks`), **Blue Knight Windows UIA/`SendInput` driver**, **Native SChannel HTTPS Phone Companion** (`https://<PC_IP>:8768` with Pure-C11 QR v4-L, direct camera `Eye`, `Mic`, `File` upload), Windows `System.Speech` PTT (`Right Ctrl` / Mic), and 16-slot clause-by-clause Kokoro playback.

---

## Quick Start

### Linux / macOS / Raspberry Pi / Edge SBCs
```bash
./deploy/start-lila.sh
./native/lila-cli
```

### Build & Verify All Pure-C11 Modules + ASan/UBSan/LeakSanitizer
```bash
make -C native all
make -C native test
make -C native asan
make -C native win32     # Cross-compiles native/lila_island.exe via Zig 0.13.0
python3 deploy/check_repo_health.py
```

### Repackage & Sync All Standalones
```bash
python3 deploy/package_standalones.py --target all
python3 deploy/sync_standalones.py --target public --dry-run
```

---

## Documentation Index

- **[Changelog (v3.0.0)](CHANGELOG.md)** — Feature-backed version history across `lila-harness`, `lila-vtalks`, `lila-hub`, `lila-capabilities`, `lila-perception`, `lila-island`, and `lila-sandbox`.
- **[System Architecture](docs/ARCHITECTURE.md)** — Pure-C11 topology, LilaHub separation, live chat capability telemetry, and request lifecycles.
- **[Lila Island Specification](docs/ISLAND.md)** — Pure-C11 Win32 + GDI+ + Schannel Island, 4-tab System Info & Harness Hub, Dynamic Island, and `Fn+P` Always-Active Voice.
- **[Daemon & Operations](docs/DAEMON_AND_OPERATIONS.md)** — Persistent mTLS Keep-Alive endpoints, systemd service, and cross-OS POSIX boot.
- **[Capability Engine Spec](docs/CAPABILITY_ENGINE_SPEC.md)** — Standalone capability ownership, Context Reclamation, and SHA-256 audit chain.
- **[Harness & Security](docs/HARNESS.md)** & **[OIA](docs/OIA.md)** — Fail-closed policies, one-use owner approvals, and rlimit/bwrap sandboxing.
- **[Sensa](docs/SENSA.md)** & **[vTalks](docs/VTALKS.md)** — Native C11 vision/audio kernels and bidirectional voice architecture.
- **[Standalone Integration Guide](docs/STANDALONE_INTEGRATION_GUIDE.md)** — Embedding any standalone package independently.
