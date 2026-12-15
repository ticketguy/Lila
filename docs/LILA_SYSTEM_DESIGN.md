# Lila System Design Decisions & Operational Limits

**Related:** [Project Overview](project/PROJECT_OVERVIEW.md) · [Architecture](project/ARCHITECTURE.md) · [Feature & Tool Inventory](project/FEATURES.md) · [Service Operations](LILA_SERVICE_OPERATIONS.md)

---

## 1. Implemented Architectural Decisions

| Area | Current Implementation (Verified 2026-11-13) |
|---|---|
| **Orchestration** | `LilaCore` (`src/core/lilacore.py`) loads the configured local GGUF or Transformers model and manages the 3-round tool-call conversation loop. |
| **Single Tool Authority** | `HarnessExecutor` (`src/harness/executor.py`) validates schemas, evaluates `PermissionManager` policy, records M2A shadow observations, and routes all `REQUIRE_APPROVAL` calls through `ApprovalContinuationService`. |
| **Owner Authentication & Approval** | `LilaDaemon` wires `OwnerAuthenticationService` (`src/oia/`) and `build_approval_service()` (`src/daemon/oia_harness.py`) into `LilaCore`. Typed Owner Phrase approvals from Lila Island authenticate via Argon2id + AES-256-GCM and dispatch `file_read` (`VerifiedFileHandle` `O_PATH \| O_NOFOLLOW`) and `file_list` once (`Steps 4–6`). Tools without a registered target resolver fail closed (`UNAVAILABLE`). |
| **Mutual TLS + Bearer API** | Headless daemon binds to `127.0.0.1:8765` over **mandatory mutual TLS (TLS 1.2+, `ssl.CERT_REQUIRED`, pinned client leaf SHA-256 `LILA_TLS_ALLOWED_CLIENT_SHA256`)** plus `Authorization: Bearer <LILA_API_TOKEN>`. Plain HTTP is not supported. |
| **Voice Pipeline (`vTalks`)** | `src/vtalks/` captures 16 kHz mono WAV via `parecord` and transcribes via external CPU `parakeet-cli`. Normal sessions persist `.wav` + `.transcript.txt` (`0600`) and pass unmodified text to `LilaCore.think()`. Private OIA sessions skip `.transcript.txt`, unlink the `.wav`, and route text only to OIA. |
| **Windows Client (`Lila Island`)** | `.NET 10` WinForms client (`windows/Lila.Desktop`) supervises WSL (`WslLifecycleSupervisor` + `ManagedWslKeepAlive`), owns global Raw Input (`Right Ctrl` hold, `Fn + P` toggle, `Esc` cancel), and connects over mTLS (`LilaMutualTlsHandler`). Full UI/feature spec is in [LILA_ISLAND_SPEC.md](LILA_ISLAND_SPEC.md). |
| **Workstation Registry** | Optional read-only extension enabled via `LILA_WORKSTATION_ENABLED=1`; reads only `/mnt/c/Workstation/00_Command_Center/PROJECT_REGISTRY.json`. |

---

## 2. Privacy, Security & Operational Limits

1. **Log & Recording Retention:**
   - `<workspace>/logs/interactions.jsonl` retains user and assistant text (including normal voice transcripts).
   - `<workspace>/logs/harness/executions.jsonl` redacts tool arguments and outputs.
   - Private OIA authentication phrases and private spoken challenge transcripts are never written to interaction logs or sent to `LilaCore`.
   - Private directories enforce POSIX `0700` and private files enforce `0600` (`src/core/private_storage.py`). These are OS access controls, not encryption at rest; recordings and logs have no automatic rotation or deletion policy yet.
2. **File Target Verification Scope:**
   - `FileReadExecutionTargetAdapter` (`src/harness/file_target_verification.py`) pins directory descriptors from `/` with `O_NOFOLLOW` and opens regular files with `O_PATH | O_NOFOLLOW`, rechecking `fstat` attributes before and after reading.
   - Only `file_read` and `file_list` currently have `reviewed=True` target/display resolvers in `src/daemon/oia_harness.py`. `bash` has `reviewed=False` (Island disables Approve), and the other 20 approval-required tools fail closed (`UNAVAILABLE`) until capability-specific resolvers and M3 sandboxing are implemented.
3. **Standalone CLI Approval:**
   - `lila.py` does not wire `approval_service_factory`, so approval-gated tools in standalone CLI mode return `"Approval is unavailable in this runtime."`
4. **External Assets & Portability:**
   - LLM weights (`models/`), Parakeet executable and model (`experiments/voice/`), Python `.venv` (`environment/.venv/`), OIA credentials (`~/.local/share/lila/owner/credential.json`), and mTLS certificates (`~/.config/lila/tls/material/`) live outside Git. See [voice-input/portability.md](voice-input/portability.md).
