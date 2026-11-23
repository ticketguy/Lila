# Lila

Lila is a private, local-first personal and family AI assistant with configurable local model backends (`GGUF` via `llama-cpp-python` and local Hugging Face directories via `transformers`), a centralized capability authorization and execution kernel (`Harness vNext`), challenge-bound Owner Identity & Authentication (`OIA`), push-to-talk speech capture and Parakeet transcription (`vTalks`), and a translucent Windows desktop presence (`Lila Island`) connected over mutual TLS.

---

## 1. Canonical Project Records (`docs/project/`)

Start here for how Lila is designed to behave, how she behaves right now, the planned vs. current architecture, and milestone acceptance status:

- **[Project Overview & Principles](docs/project/PROJECT_OVERVIEW.md)** — How we want Lila to behave, core security invariants, and the **Reusable Infrastructure Principle** (`Harness vNext`, `vTalks`, `OIA`, `Lila Island`).
- **[Architecture (Target vs. Current)](docs/project/ARCHITECTURE.md)** — Planned `M0–M10` system architecture side-by-side with the current implemented runtime (mTLS transport, OIA phrase/spoken auth, `VerifiedFileHandle`).
- **[Feature & 42-Tool Inventory (Code Truth)](docs/project/FEATURES.md)** — Verified runtime behavior across every subsystem, all 14 daemon mTLS endpoints, and all 42 registered tools with their live policy dispositions and target resolvers.
- **[Development Roadmap & Acceptance Review](docs/project/ROADMAP.md)** — `M0–M10` milestones and `M2B Steps 1–8` with side-by-side comparison of specification, code implementation, test evidence, and actual runtime behavior.
- **[Requirements Register](docs/project/REQUIREMENTS.md)** — Traceable `REQ-*` requirements and measurable acceptance criteria.
- **[Subsystem Workstreams](docs/project/WORKSTREAMS.md)** — `WP-*` work packages, dependencies, and stop conditions.
- **[Agent Engineering Record](docs/project/AGENT_ENGINEERING_RECORD.md)** — Persistent engineering findings, reconciled doc contradictions, bug root causes, and multi-agent alignment notes.
- **[Session Summary](docs/project/SESSION_SUMMARY.md)** & **[Implementation Notes](docs/project/IMPLEMENTATION_NOTES.md)** — Chronological handover and batch verification logs.

---

## 2. Subsystem & Operations Guides (`docs/`)

- **[Lila Island UI/UX & Infrastructure Specification](docs/LILA_ISLAND_SPEC.md)** — Complete specification for the Windows desktop presence matching [lila-island-preview.html](docs/design/island-reference/lila-island-preview.html), resolved design decisions (`⋯` menu, in-panel Settings sheet, separate pill composer), and reusable UI architecture.
- **[Harness vNext Architecture Specification](docs/HARNESS_VNEXT_ARCHITECTURE.md)** — Detailed `M0–M10` security and capability kernel specification.
- **[Owner Identity & Authentication (`OIA`)](docs/OIA.md)** — Local owner enrollment, Argon2id + AES-256-GCM credentials, challenge-bound HMAC proofs, mTLS transport, and `VerifiedFileHandle`.
- **[vTalks Voice Subsystem](docs/VTALKS.md)** & **[Voice Architecture](docs/LILA_VOICE_ARCHITECTURE.md)** — `src/vtalks/` audio capture (`parecord`), CPU Parakeet ASR (`parakeet-cli`), private OIA voice sessions, and [Voice Research Roadmap](docs/LILA_VOICE_RESEARCH_ROADMAP.md).
- **[Codebase Guide](docs/LILA_CODEBASE_GUIDE.md)** & **[System Overview](docs/LILA_ARCHITECTURE.md)** — Package layout, runtime entry points, and data paths.
- **[Service Operations](docs/LILA_SERVICE_OPERATIONS.md)**, **[Windows Client Integration](docs/WINDOWS_CLIENT_INTEGRATION.md)**, and **[Portable Voice Setup](docs/voice-input/README.md)** — `systemd --user` setup, mTLS provisioning (`Setup-Lila.ps1` / `provision-mtls.sh`), and Windows `.NET 10` client operations.

---

## 3. Quick Start & Verification

### Run in WSL (from `/home/ticket/workspaces/lila/source`)

```bash
# Startup self-check
../environment/.venv/bin/python lila.py --check

# Interactive terminal conversation (or --voice for terminal push-to-talk)
../environment/.venv/bin/python lila.py
../environment/.venv/bin/python lila.py --voice

# Enroll or inspect local OIA owner profile (TTY required for enrollment)
../environment/.venv/bin/python -m src.oia.cli status
../environment/.venv/bin/python -m src.oia.cli enroll

# Run the headless mTLS daemon (requires LILA_API_TOKEN and LILA_TLS_* env vars)
../environment/.venv/bin/python -m src.daemon.service --headless --port 8765
```

### Run Automated Test Suites

```bash
# Full Python test suite in WSL (353 tests)
../environment/.venv/bin/python -m unittest discover -s tests

# Windows .NET 10 unit test suite (68 tests: 66 unit + 2 opt-in live mTLS)
dotnet test windows/Lila.Desktop.Tests/Lila.Desktop.Tests.csproj
```

---

## 4. Core Runtime Boundaries

- **Single Execution Authority:** Every model tool call passes through `HarnessExecutor`, schema validation, and `PermissionManager`.
- **Mandatory Mutual TLS on Daemon API:** The headless daemon (`127.0.0.1:8765`) enforces TLS 1.2+ with `CERT_REQUIRED`, SHA-256 client certificate pinning (`LILA_TLS_ALLOWED_CLIENT_SHA256`), and Bearer token authentication. There is no plain-HTTP fallback.
- **Local-Only Default:** Remote Hugging Face model downloads are blocked unless both `--model <id>` and `--allow-remote-model` are specified.
- **Optional Workstation Extension:** Enable read-only Command Center registry tools with `LILA_WORKSTATION_ENABLED=1` (disabled by default).
- **Separate C/ASM Engine:** The experimental C/assembly engine under `engine/` is a standalone subproject and is not loaded by `LilaCore`.
