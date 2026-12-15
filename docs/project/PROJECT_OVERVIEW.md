# Lila Project Overview: Intended Behavior, Principles & Reusable Architecture

**Purpose:** Canonical reference for what Lila is, how we want her to behave, the architectural principles governing her development, and how her core subsystems are designed both as native parts of Lila and as reusable infrastructure.

- **Architecture (Planned vs. Current):** [ARCHITECTURE.md](ARCHITECTURE.md)
- **Verified Runtime Behavior & Tool Inventory:** [FEATURES.md](FEATURES.md)
- **Milestone Roadmap & Acceptance Review (Code vs. Behavior):** [ROADMAP.md](ROADMAP.md)
- **Traceable Requirements:** [REQUIREMENTS.md](REQUIREMENTS.md)
- **Subsystem Work Packages:** [WORKSTREAMS.md](WORKSTREAMS.md)
- **Lila Island Complete UI & Infrastructure Spec:** [../LILA_ISLAND_SPEC.md](../LILA_ISLAND_SPEC.md)
- **Agent Engineering Record & Findings:** [AGENT_ENGINEERING_RECORD.md](AGENT_ENGINEERING_RECORD.md)

---

## 1. How We Want Lila to Behave

### 1.1 Identity, Personality, and Family Trust
Lila is a private, local-first AI assistant designed for her owner and family. Unlike stateless command wrappers, Lila is intended to have:
- **Warm, emergent conversational presence:** Grounded in her core values (curiosity, honesty, care, humility, courage, playfulness) and growing through interaction (`src/core/personality.py`), while keeping internal reasoning private and presenting clear, natural responses.
- **Role-aware family boundaries:** The primary owner (`trusted_adult` / enrolled OIA owner) holds administrative and approval authority; family adults and children receive age- and role-appropriate interaction boundaries.
- **Natural multi-modal interaction:** Seamless switching between typed conversation, push-to-talk / continuous voice (`vTalks`), and an unobtrusive, translucent desktop presence (`Lila Island`) that tucks to the screen edge when not needed and surfaces concisely for replies or approvals.

### 1.2 Non-Negotiable Behavioral Invariants
1. **Single Authorization & Execution Authority (`Harness vNext`):**
   - `Core Intelligence` (`LilaCore`) interprets context, reasons, and *proposes* typed tool calls. It **never** authorizes or executes tools directly.
   - Every capability invocation—whether triggered from CLI text, CLI voice, daemon API, or Lila Island—enters through `HarnessExecutor`.
2. **Model Output Is Never Authority:**
   - Generated text, retrieved files, web results, transcripts, and memories are untrusted inputs. Model output can never approve an operation, forge an `ExecutionContext`, or escalate permissions.
3. **Fail Closed Everywhere:**
   - If policy is unknown, a capability lacks a reviewed target resolver, owner authentication is unconfigured or expired, a file target changes between approval and read (`VerifiedFileHandle`), or the required OS sandbox is unavailable, the operation **must fail closed** (`DENY` or `UNAVAILABLE`).
   - Missing dependencies or models never imply permission to auto-install packages or silently fall back to remote cloud APIs.
4. **Exact-Operation & Exact-Target Approval:**
   - When an action requires owner approval (`REQUIRE_APPROVAL`), approval is bound to the **exact capability version, immutable argument digest, and resolved target identity** (e.g., device/inode/mtime for files), authenticated by a fresh challenge (`OIA` → `Harness Step 4`), and consumed **at most once** (`Steps 5–6`).
5. **Privacy & Local Ownership of Data:**
   - Inference, speech capture (`parecord`), and ASR (`Parakeet`) run locally by default.
   - Private runtime directories use POSIX `0700` and private files (`interactions.jsonl`, `executions.jsonl`, WAVs, transcripts, OIA credentials, TLS keys) use `0600`.
   - Private authentication phrases and spoken OIA challenge transcripts never enter `LilaCore`, conversation logs, or model context.

---

## 2. The Reusable Infrastructure Principle

A defining architectural goal of this project is that Lila's major subsystems are **architected as native parts of Lila, yet decoupled behind clean contracts so they can be adopted standalone in any AI system**:

```mermaid
flowchart TB
    subgraph LilaSystem["Lila Complete Assistant System"]
        SysCore["Lila System Core\n(Lifecycle, Health, Config, Events)"]
        Core["Lila Core Intelligence\n(Model Inference, Personality, Reasoning)"]
        
        subgraph ReusablePillars["Reusable Infrastructure Subsystems"]
            Harness["Harness vNext\n(Capability Catalog, Policy, One-Use Approval, Broker)"]
            vTalks["Lila vTalks\n(Audio Capture, ASR, Turn-Taking, Conversational Voice)"]
            OIA["Lila OIA\n(Owner Identity & Challenge-Bound Authentication)"]
            Island["Lila Island\n(Translucent Desktop Presence, Shortcuts, Approval UI)"]
        end
        
        SysCore --> Core
        Core -->|Proposes typed calls| Harness
        vTalks -->|Unmodified transcript| Core
        Island <-->|mTLS + Bearer API| SysCore
        OIA -->|Challenge-bound proof| Harness
    end
```

Every reusable pillar satisfies **two design requirements simultaneously**:
1. **Deep integration inside Lila:** Tailored to Lila's security invariants, latency/resource budgets, and user experience.
2. **External portability without requiring `LilaCore`:**
   - **Harness vNext (`src/harness/`):** Any agent runtime can register `CapabilityManifest`s, evaluate typed policy, issue `PendingInvocation`s and `ApprovalGrant`s, verify challenge-bound proofs, and enforce one-use continuation without importing `LilaCore`.
   - **vTalks (`src/vtalks/`):** Designed so an external developer can connect their own Core to `vTalks` for audio capture, ASR, turn management, and future conversational speech synthesis without re-implementing audio pipelines.
   - **OIA (`src/oia/`):** Provides local owner profile enrollment, Argon2id + AES-256-GCM credential protection, and challenge-bound proof generation through `ProofMessageEncoder` with zero dependency on `Harness` internals.
   - **Lila Island (`windows/Lila.Desktop.Core` + `windows/Lila.Desktop`):** Being structured so the floating glass shell, edge-tab tucking, global Raw Input shortcut state machine, equalizer bars, reply peek, and approval toast/card bind to clean host interfaces (`IIslandHost` / `IVoiceSessionApi`) that can front any local or remote agent daemon.

---

## 3. Subsystem Ownership Map

| Subsystem | Core Responsibility | Current Repository Location | Status Summary |
|---|---|---|---|
| **Lila System Core** | Coordinate overall lifecycle, subsystem registration, health, configuration, and events. | `src/daemon/service.py` (partial coordinator) | Partial in daemon; full System Core service is target architecture (`M5`/`M6`). |
| **Core Intelligence** | Model loading (`GGUF` / `Transformers`), conversation state, tool-call parsing, 3-round tool loop. | `src/core/lilacore.py`, `src/core/personality.py` | **Active.** Proposes tool calls; cannot authorize or execute them. |
| **Lila Harness (`vNext`)** | Sole capability catalog, schema validation, permission policy, one-use approval continuation, and execution dispatch. | `src/harness/` | **Active.** `M2A` and `M2B Steps 1–4` owner-accepted; `Steps 5–6` implemented & verified (pending owner acceptance); `Step 7` implemented for `file_read`/`file_list` (partial across catalog); `Step 8` outstanding. |
| **Owner Identity & Auth (`OIA`)** | Local owner enrollment, Argon2id + AES-256-GCM secret storage, typed & private spoken phrase verification, challenge-bound HMAC proof handoff. | `src/oia/`, `src/daemon/oia_harness.py` | **Active (`OIA-01` partial).** Typed phrase works end-to-end over mTLS; private spoken route awaits live owner voice calibration. |
| **Lila vTalks** | Push-to-talk & session audio capture (`parecord`), CPU Parakeet ASR (`parakeet-cli`), private OIA capture, future conversational TTS/streaming. | `src/vtalks/` (`src/core/voice.py` shim) | **Active** for completed-utterance capture & ASR. Streaming, VAD, barge-in, and TTS are planned/research. |
| **Lila Island** | Translucent Windows desktop presence, edge-tab tucking, global Raw Input voice shortcuts, conversation view, and approval UI. | `windows/Lila.Desktop/`, `windows/Lila.Desktop.Core/` | **Active (`M2B Step 7` / UI alignment in progress).** Functional mTLS client; requires `MainForm.cs:921` shortcut regression fix and full visual/feature alignment with `lila-island-preview.html`. |
| **Workstation Awareness** | Bounded read-only queries against `/mnt/c/Workstation/00_Command_Center/PROJECT_REGISTRY.json`. | `src/workstation/` | **Implemented & verified.** Opt-in via `LILA_WORKSTATION_ENABLED=1`. |
| **Environment Intelligence** | Read-only discovery of OS, host profile, resources, installed tools, and compatibility. | Planned (`WS-ENV`) | Not yet implemented; awaits roadmap sequencing decision. |
| **Hardware Intelligence** | Read-only device discovery and bounded protocol adapters; physical actuation requires explicit Harness capabilities. | `src/harness/extended_tools.py` (legacy stubs); planned (`WS-HW`) | Legacy stubs require approval (currently fail closed without target resolvers); full `WS-HW` awaits sequencing. |
| **Sentinel** | Opt-in, allowlisted, read-only system/security telemetry and health triage. | Planned (`M8` / `WS-SENTINEL`) | Planned for `M8`; never remediates or actuates. |
| **Ember** | Provenance-bearing memory storage/retrieval behind consent and retention contracts. | External foundation; planned adapter (`M9`) | Memory tools in `src/harness/` are disabled (`DENY`); `M9` adapter awaits verified Ember contract. |

---

## 4. Engineering & Acceptance Discipline

1. **Preserve User Work & Backups:** Never discard uncommitted work without an external snapshot. Do not stage, commit, or push unless explicitly requested by the owner.
2. **Code vs. Live Behavior Acceptance:**
   - **Implemented:** Code exists in the working tree.
   - **Verified:** Automated unit/integration tests and/or live runtime checks pass.
   - **Accepted:** The owner has reviewed the code side-by-side against actual runtime behavior and recorded explicit acceptance. Passing tests never automatically set `Accepted`.
3. **Live Testing Alongside Running Lila:** Because `Lila.Desktop.exe` and the WSL daemon run on the owner's machine, every completed feature or fix must be verified both by automated test suites (`unittest` in WSL and `dotnet test` on Windows) and by live behavior inspection.
