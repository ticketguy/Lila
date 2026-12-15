# Lila Architecture Overview

**Canonical Project Architecture (Target vs. Current):** [docs/project/ARCHITECTURE.md](project/ARCHITECTURE.md)  
**Detailed M0–M10 Specification:** [docs/HARNESS_VNEXT_ARCHITECTURE.md](HARNESS_VNEXT_ARCHITECTURE.md)  
**Verified Feature & Tool Inventory:** [docs/project/FEATURES.md](project/FEATURES.md)

---

## 1. What Lila Is

Lila is a local-first AI assistant runtime. In the active implementation:
- **`LilaCore` (`src/core/lilacore.py`)** owns local model loading (`GGUF` via `llama-cpp-python` or local Hugging Face models via `transformers`), conversation context, and tool-call proposal parsing (up to 3 rounds per response).
- **`HarnessExecutor` (`src/harness/executor.py`)** is the **sole authority** for capability schema validation, policy evaluation (`PermissionManager`), challenge-bound one-use approval continuation (`ApprovalContinuationService`), and tool execution.
- **`OIA` (`src/oia/`)** owns local owner identity enrollment, Argon2id + AES-256-GCM secret storage, and challenge-bound HMAC proof generation (`src/daemon/oia_harness.py`).
- **`vTalks` (`src/vtalks/`)** owns push-to-talk audio capture (`parecord`), CPU Parakeet transcription (`parakeet-cli`), and zero-persistence private capture for spoken OIA authentication.
- **`Lila Island` (`windows/Lila.Desktop` & `windows/Lila.Desktop.Core`)** is the `.NET 10` Windows desktop presence, global Raw Input shortcut controller, conversation UI, and approval client connected to the WSL daemon over **mandatory mutual TLS (`127.0.0.1:8765`)**.
- The experimental C/assembly inference engine in `engine/` is a separate subproject and is not loaded by `LilaCore`.

---

## 2. Active Runtime Topology

```mermaid
flowchart TD
    User["Owner (CLI, Voice, or Windows Lila Island)"]
    CLI["CLI: lila.py"]
    Island["Windows Client: Lila.Desktop\n(mTLS Client Cert + Pinned Server SHA-256 + Bearer)"]
    Daemon["WSL Daemon: src/daemon/service.py\n(HTTPS 127.0.0.1:8765, TLS 1.2+ CERT_REQUIRED)"]
    vTalks["vTalks: src/vtalks/\n(parecord 16kHz WAV -> Parakeet CLI)"]
    OIA["OIA: src/oia/ + src/daemon/oia_harness.py\n(Argon2id + AES-256-GCM -> Step 4 HMAC Proof)"]
    Core["LilaCore.think()"]
    Exec["HarnessExecutor.process()\n+ PermissionManager + M2A Shadow Observer"]
    Cont["ApprovalContinuationService (M2B Steps 2–6)\n(PendingInvocation -> Grant -> Challenge -> One-Use Consume)"]
    Target["FileReadExecutionTargetAdapter\n(O_PATH | O_NOFOLLOW VerifiedFileHandle)"]
    Tools["Registered Tools (36 Default + 6 Opt-In Workstation)"]
    Logs["Private Logs (0700 dir / 0600 files)\nlogs/interactions.jsonl & logs/harness/executions.jsonl"]

    User --> CLI
    User --> Island
    CLI --> Core
    CLI --> vTalks
    Island <==>|mTLS + Bearer| Daemon
    Daemon --> Core
    Daemon --> vTalks
    Daemon --> OIA
    vTalks -->|Normal transcript| Core
    vTalks -->|Private OIA transcript| OIA
    Core --> Exec
    Exec -->|ALLOW| Target
    Exec -->|REQUIRE_APPROVAL| Cont
    OIA -->|Verified Proof| Cont
    Cont -->|Step 5-6 Dispatch| Target
    Target --> Tools
    Core --> Logs
    Exec --> Logs
```

---

## 3. Core Component Boundaries

1. **Single Execution Authority (`src/harness/`):**
   - Low-risk read-only tools execute automatically (`ALLOW`).
   - Memory tools (`memory_store`, `memory_recall`) are disabled (`DENY`).
   - Approval-required tools (`REQUIRE_APPROVAL`) route exclusively through `ApprovalContinuationService`.
   - In the daemon, `build_approval_service()` (`src/daemon/oia_harness.py`) provisions target resolvers for `file_read` (`reviewed=True`, using `VerifiedFileHandle`), `file_list` (`reviewed=True`), and `bash` (`reviewed=False`). The other 20 approval-required tools lack target resolvers and fail closed (`UNAVAILABLE`).
   - In standalone CLI mode (`lila.py`), no `approval_service_factory` is wired, so all `REQUIRE_APPROVAL` tools fail closed as `UNAVAILABLE`.
2. **Workstation Awareness (`src/workstation/`):**
   - Opt-in via `LILA_WORKSTATION_ENABLED=1`. Reads only the fixed `/mnt/c/Workstation/00_Command_Center/PROJECT_REGISTRY.json` and exposes 6 bounded read-only metadata tools.
3. **Privacy & Storage (`src/core/private_storage.py`):**
   - Log and recording directories are secured to POSIX `0700` and individual files to `0600`.
   - `logs/interactions.jsonl` retains user and assistant conversation text; `logs/harness/executions.jsonl` records payload-redacted tool execution metadata.
