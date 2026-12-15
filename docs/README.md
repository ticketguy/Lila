# Lila Documentation Index

All Lila architecture and subsystem documentation lives here, written in plain English and audited directly against the current repository code and live runtime tests.

## Lila System Documentation

| Document | Covers |
|---|---|
| **[ARCHITECTURE.md](./ARCHITECTURE.md)** | Big-picture overview of how Windows, WSL, Core, Harness, vTalks, and OIA connect, with live verification proof. |
| **[CAPABILITY_ENGINE_SPEC.md](./CAPABILITY_ENGINE_SPEC.md)** | Architectural specification for the standalone **Lila Capability Engine** (`Tools`, `Skills`, `Capabilities`, dual model/assisted discovery, 4-layer transient context & unloading, lifecycle state machine, M10 Phase 2 evolution, and 50-tool starter bundles). |
| **[CORE.md](./CORE.md)** | `LilaCore`, standalone native ASI v2.4 `.asi` runtime (zero `llama_cpp`), local OCR & video ingestion (`media_ingest.py`), 8-round tool loop, `ContextEngineeringStore`, memory boundaries, `ModelRouter`, and `HarnessEvaluator`. |
| **[HARNESS.md](./HARNESS.md)** | The tool registry (`50` active / `53` defined + `6` optional workstation), security kernel, sandbox, `BoundedTaskOrchestrator`, `compose_workflow`, `delegate_subtasks`, `EnvironmentalWorldModel` (USB/ADB/MCU), OCR/computer use + OIA gate, `media_ingest.py`, and live `CapabilityPromotionService` hot-reload. |
| **[ISLAND.md](./ISLAND.md)** | Windows `.NET 10` Dynamic Island (`Lila.Desktop`), visual modes, popups, screen overlay, Screen Highlighter, `HarnessInspectorForm`, and the `NativeBridgeCli` NamedPipe bridge. |
| **[VTALKS.md](./VTALKS.md)** | Local offline speech capture (`parecord`), warm `libparakeet.so` (`vTalks-PulseStream`, `VTalksEdgeGuard`, `vTalks-AnchorFlush`), `parakeet-cli` fallback, shortcuts, and benchmarks. |
| **[OIA.md](./OIA.md)** | Owner Identity & Authentication (Argon2id + AES-256-GCM secret store, challenge-bound HMAC proofs, `30` reviewed target resolvers + fail-closed `power_action`, `OiaComputerUseApprovalGate`, `VerifiedFileHandle`, `VisualPerceptionBroker`, mutual TLS 1.2+). |
| **[DAEMON_AND_OPERATIONS.md](./DAEMON_AND_OPERATIONS.md)** | Setup (`Setup-Lila.ps1`, `activate-voice-input.sh`), `systemd` `lila.service` commands, complete reference of HTTPS/SSE API endpoints (including headless scheduler, `.asi` hot-reload, capability SSE events, and `video_paths` chat), and runtime verification. |
| **[STANDALONE_INTEGRATION_GUIDE.md](./STANDALONE_INTEGRATION_GUIDE.md)** | Practical copy-paste recipes for extracting and using individual Lila subsystems (Island UI, Parakeet ASR, Harness safety/DAGs, OIA, or REST/SSE client) inside another project. |

## Separate ASI Engine Documentation (Untouched)

The C engine / ASI specification files remain separate by request and are left unmodified:
- [ASI_CONTROLS.md](./ASI_CONTROLS.md)
- [ASI_STATE_CENTRIC_FEATURES.md](./ASI_STATE_CENTRIC_FEATURES.md)
- [ASI_V2_PLAN.md](./ASI_V2_PLAN.md)
