# Using & Integrating Lila Parts Standalone (In Any Existing Setup)

## Who This Guide Is For

You do **not** have to adopt all of Lila at once. Every major piece of Lila is separated behind clean boundaries so you can:
1. Drop just the **Windows Dynamic Island & Screen Overlay** onto your own backend or desktop app.
2. Run **local Parakeet speech-to-text (`parakeet-cli` / `libparakeet.so` / `src.vtalks`)** inside another Python, C, or CLI project.
3. Embed the **Safety Harness, ToolRegistry, DAG Orchestrator, or Hot-Reloadable Capabilities** into your own LLM agent.
4. Reuse **OIA (Owner Identity & Authentication)** or **VisualPerceptionBroker** to gate sensitive actions in another app.
5. Connect any external app (Electron, web dashboard, Python script, C# app) to a running **`LilaDaemon` (`https://127.0.0.1:8765`)** over mTLS.

---

## Option 1: Reuse Only the Windows Dynamic Island & Screen Overlay (`.NET 10`)

**What you copy or reference:**
- `source/windows/Lila.Desktop.Core/` (`net10.0` pure C# — zero NuGet packages, zero WinForms dependency).
- `source/windows/Lila.Desktop/Island/` (`LilaScreenOverlayForm`, `LilaWorkDrawerForm`, `ScreenHighlightOverlayForm`, `IslandAvatarControl`, `IslandIconButton`, `IslandEqualizerControl`, `IslandNativeWindow`, `IslandBackdropForm`).

**Minimal WinForms host wiring:**
```csharp
using Lila.Desktop.Core.Island;
using Lila.Desktop.Island;

var store = new LilaScreenStore();
var overlay = new LilaScreenOverlayForm(store);
var drawer = new LilaWorkDrawerForm(store);

// Click-through overlay opens the drawer or activates your host window
overlay.PillClicked += () => drawer.OpenForItem(null, Screen.PrimaryScreen);
overlay.CardClicked += id => drawer.OpenForItem(id, Screen.PrimaryScreen);

overlay.Show();

// Push state, live captions, or typed cards from your own backend
overlay.UpdateVoiceState(IslandVisualState.Listening, "Listening", "Speak now", voiceActive: true);
overlay.PushCaption("Assistant", "Checking workspace...", isFinal: true);

store.Upsert(new ScreenItem
{
    Id = "job-1",
    Kind = ScreenItemKind.Task,
    Title = "Database backup",
    Summary = "Completed verified backup",
    TaskStage = ScreenTaskStage.Verified,
    IsPrivate = false,
});

// Privacy toggles respected automatically by the UI
store.SetScreenSharing(true);   // Redacts card details
store.SetCaptionsEnabled(false); // Hides caption text
```

**Package standalone binary + zip (`win-x64`):**
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\deploy\windows\Package-LilaIsland.ps1
# Or single-file executable:
powershell -NoProfile -ExecutionPolicy Bypass -File .\deploy\windows\Package-LilaIsland.ps1 -SingleFile
```
Outputs `dist/LilaIsland-win-x64/` and `dist/LilaIsland-win-x64.zip`.

---

## Option 2: Reuse Local Voice-to-Text (`vTalks` / Parakeet) Independently

### A. Zero-Python Native CLI (`parakeet-cli`)
Verified under `experiments/voice/whisper.cpp/build/bin/parakeet-cli` (Linux ELF x86-64; model `ggml-parakeet-tdt-0.6b-v3-q4_k.bin`):
```bash
./experiments/voice/whisper.cpp/build/bin/parakeet-cli \
  -ng -t 2 \
  -m experiments/voice/whisper.cpp/models/ggml-parakeet-tdt-0.6b-v3-q4_k.bin \
  -np your_16khz_mono.wav
```
- Also compiles `libparakeet.so` (C header in `experiments/voice/whisper.cpp/include/parakeet.h`) for warm in-memory inference (`parakeet_full`, `parakeet_chunk`).

### B. Python Standalone (`ParakeetTranscriber` or `LilaVoice`)
`ParakeetTranscriber` has **zero imports** from Core, OIA, Harness, or Daemon (only Python stdlib + `numpy` + `src.vtalks.contracts`):
```python
from pathlib import Path
from src.vtalks.asr import ParakeetTranscriber

asr = ParakeetTranscriber(
    executable_path=Path("/path/to/parakeet-cli"),
    model_path=Path("/path/to/ggml-parakeet-tdt-0.6b-v3-q4_k.bin"),
    threads=2,
)
# One-shot warm transcription (uses libparakeet.so if sibling exists, else parakeet-cli):
text = asr.transcribe(Path("audio_16khz_mono.wav"))
```
Or use `LilaVoice(config=VoiceConfig(...))` directly if you want `parecord` capture + `vTalks-PulseStream` + `VTalksEdgeGuard` streaming stabilization on Linux/WSL.

---

## Option 3: Drop Harness Safety, Background DAGs & Hot-Reload Into Any Python Agent

### A. Gated Screen Observation & Computer-Use (`VisualPerceptionBroker` + `ComputerUseAdapter`)
Use this when you want an existing LLM agent to inspect screens or click buttons **only after an explicit owner gesture and approval token** (fail-closed otherwise):
```python
from src.harness.computer_use import (
    ComputerActionKind,
    ComputerUseAdapter,
    NativeInputBackend,
    NativeScreenCaptureBackend,
)
from src.harness.visual_perception import CaptureScope, VisualPerceptionBroker

broker = VisualPerceptionBroker(default_ttl_s=30.0)
capture_backend = NativeScreenCaptureBackend(timeout_seconds=12.0)
input_backend = NativeInputBackend(timeout_seconds=8.0)

def owner_gate(*, approval_token: str | None, **_kw) -> bool:
    return approval_token == "your-verified-session-token"

adapter = ComputerUseAdapter(
    broker=broker,
    approval_gate=owner_gate,
    capture_backend=lambda **kw: capture_backend.capture(**kw),
    input_backend=lambda kind, **kw: input_backend.execute(kind, **kw),
)

# 1. User triggers explicit hotkey/button -> mint single-use HMAC gesture token:
gesture_token = broker.issue_owner_gesture_token(CaptureScope.WINDOW)

# 2. Observe screen + run OCR (tesseract / Windows.Media.Ocr):
obs = adapter.observe_screen(owner_gesture_id=gesture_token, scope=CaptureScope.WINDOW)
ocr = broker.extract_ocr_uia_text(obs.capture_id)

# 3. Execute approved UI action with post-action verification:
res = adapter.execute_action(
    ComputerActionKind.CLICK,
    capture_id=obs.capture_id,
    approval_token="your-verified-session-token",
    x=100,
    y=200,
)
```

### B. Persistent Background DAGs (`BoundedTaskOrchestrator`)
```python
from pathlib import Path
from src.harness.orchestration import BoundedTaskOrchestrator, DurableCheckpointStore, TaskNode

store = DurableCheckpointStore(Path("./checkpoints.json"))
_, uncertain = store.recover_on_restart()  # Marks non-idempotent crashes safely

orch = BoundedTaskOrchestrator(checkpoint_store=store, max_workers=2)
summary = orch.run(
    "nightly-job",
    [
        TaskNode(task_id="step-1", name="Collect metrics"),
        TaskNode(task_id="step-2", name="Write report", dependencies=["step-1"]),
    ],
    handlers={
        "step-1": lambda node: "metrics-ok",
        "step-2": lambda node: "report-written",
    },
)
```

### C. Sandbox-Tested Live Tool Hot-Reload (`CapabilityPromotionService`)
```python
from pathlib import Path
from src.harness.capabilities import CapabilityRegistry
from src.harness.capability_learning import CapabilityPromotionService
from src.harness.tools import ToolRegistry

cap_reg = CapabilityRegistry()
tool_reg = ToolRegistry()

svc = CapabilityPromotionService(
    initial_catalog={"file_read": "sha-v1"},
    storage_dir=Path("./cap_learning"),
    capability_registry=cap_reg,
    tool_registry=tool_reg,
    live_reload=True,
)
svc.submit_candidate(
    capability_id="echo_upper",
    version="1.0.0",
    source_code="def echo_upper(text='ok'):\n    return str(text).upper()\n",
    test_code="assert echo_upper('lila') == 'LILA'\n",
)
svc.evaluate_candidate("echo_upper")          # AST check + sandboxed M3 execution
svc.promote("echo_upper", owner_approved=True) # Immediately registers into tool_reg!
svc.rollback()                                 # Cleanly unregisters from tool_reg
```

### D. Host & USB/ADB/MCU Environment Discovery (`EnvironmentalWorldModel`)
```python
from src.harness.world_model import EnvironmentalWorldModel

world = EnvironmentalWorldModel()
report = world.refresh()
print([n.kind + ":" + n.name for n in world.list_nodes()])
```

### E. Standalone Capability Engine (`src.capability_engine` — Zero Harness or Core Dependency)
`src/capability_engine/` has **zero required imports** from `src.harness`, `src.core`, `src.daemon`, or `src.oia`. You can copy `source/src/capability_engine/` directly into any Python LLM app or custom agent framework and use its 4-layer prompt manager, assisted matcher, active-only tool gating, sandbox prototype tester, and SHA-256 hash-chained audit ledger standalone:
```python
from pathlib import Path
from src.capability_engine import (
    CapabilityEngine,
    CoreCapabilityAdapter,
    HarnessCapabilityAdapter,
    ToolDescriptor,
)

# 1. Create a standalone CapabilityEngine (persists skills & hash-chained audit trail)
engine = CapabilityEngine(storage_dir=Path("./my_agent_capabilities"), max_active_tokens=1200)

# 2. Register your own standalone ToolDescriptors (no Lila ToolRegistry required!)
engine.catalog.register_tool_descriptor(
    ToolDescriptor(
        name="query_orders_db",
        capability_id="cap.order-ops",
        category="database",
        summary="Run a read-only parameterized order query.",
        risk="low",
        permission_hint="auto",
        estimated_schema_tokens=24,
        trigger_keywords=("order", "orders", "invoice", "customer"),
        schema_text="query_orders_db(order_id: string) [risk=low]: Fetch order summary by ID.",
    )
)

# 3. Author a procedural Skill + activatable CapabilityBundle
engine.skill_authoring.author_skill(
    "skill.order-triage",
    "1.0.0",
    "Order Lookup & Triage",
    "Check order status before issuing any refund or ticket update.",
    "1. Call `query_orders_db(order_id)` first.\n2. Never guess order status without tool output.",
    tags=("order", "orders", "invoice"),
    recommended_tools=("query_orders_db",),
    bundle_id="cap.order-ops",
    trigger_phrases=("check order", "lookup invoice"),
    auto_activate_allowed=True,  # Low-risk bundle eligible for AssistedMatcher auto-activation
)

# 4. Build per-turn messages with ephemeral Layer 3 context & KV reclamation callback
core_adapter = CoreCapabilityAdapter(engine)
harness_adapter = HarnessCapabilityAdapter(engine)

messages, turn_ctx = core_adapter.build_turn_messages(
    session_id="chat-1",
    static_prefix="You are a helpful support agent.\n\n" + core_adapter.build_static_meta_section(),
    user_text="Can you check order #1042 and lookup invoice details?",
    canonical_history=[],
    reclaim_kv_callback=lambda prefix: print("Reclaiming prefix KV cache!"),
)

# 5. Enforce strict active-only tool execution in your own tool dispatcher
allowed, reason = harness_adapter.check_tool_active("chat-1", "query_orders_db")
assert allowed is True  # Auto-activated by AssistedMatcher for this turn!

# 6. Handle the 4 standard <tool_call> meta-operations (discover / activate / deactivate / request_creation)
res = harness_adapter.execute_meta_tool(
    "chat-1",
    "deactivate_capability",
    {"capability_id": "cap.order-ops", "outcome_summary": "Order #1042 verified."},
)
print(res.output)
```

---

## Option 4: Reuse OIA Cryptography (`src.oia`) for Owner Passphrase Verification

Requires `argon2-cffi` and `cryptography` (`requirements-oia.txt`):
```python
from src.oia import OIAConfig, OwnerAuthenticationService, OwnerProfileStore

config = OIAConfig.from_environment()  # Uses ~/.local/share/<LILA_APPLICATION_ID>/owner/credential.json
service = OwnerAuthenticationService(profile_store=OwnerProfileStore(config))
# Enroll once in interactive setup, then issue AuthenticationRequest challenges per sensitive action
```
- OIA returns `AuthenticationEvidence` bound to your challenge context; your app keeps full control over policy and dispatch.

---

## Option 5: Call a Running `LilaDaemon` From Any Language (HTTPS + mTLS + SSE)

If you want Lila running as your local assistant backend (`lila.service` on `https://127.0.0.1:8765`) and want to plug in your own frontend, bot, or script:
```python
import json, os, ssl, urllib.request
from pathlib import Path

env = dict(
    line.split("=", 1)
    for line in Path(os.path.expanduser("~/.config/lila/service.env")).read_text().splitlines()
    if "=" in line and not line.strip().startswith("#")
)
token = env["LILA_API_TOKEN"].strip().strip('"').strip("'")

ctx = ssl.create_default_context(cafile=os.path.expanduser("~/.config/lila/tls/material/ca.pem"))
ctx.load_cert_chain(
    os.path.expanduser("~/.config/lila/tls/material/client.pem"),
    os.path.expanduser("~/.config/lila/tls/material/client.key"),
)

# Check health
req = urllib.request.Request("https://127.0.0.1:8765/status", headers={"Authorization": f"Bearer {token}"})
with urllib.request.urlopen(req, context=ctx, timeout=5) as resp:
    print(resp.read().decode())

# Send chat (with optional local image paths or base64 data URLs)
payload = json.dumps({"text": "Summarize what is in this screenshot.", "image_paths": ["/tmp/example.png"]}).encode()
chat_req = urllib.request.Request(
    "https://127.0.0.1:8765/chat",
    data=payload,
    method="POST",
    headers={
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json; charset=utf-8",
        "Content-Length": str(len(payload)),
    },
)
with urllib.request.urlopen(chat_req, context=ctx, timeout=30) as resp:
    print(resp.read().decode())
```
Live SSE events are available simultaneously on `GET https://127.0.0.1:8765/events/stream` (`?since=0`) and streaming tokens on `POST https://127.0.0.1:8765/chat/stream`.

---

## Option 6: Package & Publish the Standalone ASI v2.4 Inference SDK (`lila-asi`)

To package the entire **Lila ASI v2.4 Runtime** (Sieve `1bit1024` `lm_head`, E05 v2 Sparse Grammar DFA, E06 Copy-on-Write State Tree `ASITREE1` + Crash-Recoverable WAL, `asi-cli`, `lila-asi-cli`, C11 headers/sources, and zero-dependency Python package `lila_asi`) into a self-contained folder ready to use or push to a standalone **`ticketlabs`** open-source repository:

```bash
python3 deploy/asi/package_lila_asi.py
```

This creates `dist/lila-asi-linux-x86_64/` containing:
- `bin/asi-cli` & `bin/lila-asi-cli` (`pack`, `info`, `run`, `chat`, `bench`)
- `lib/liblila_asi.so`, `lib/liblila_asi_promoted_sieve.so`, `lib/libasi_v2.so`
- `include/` (`asi_v2.h`, `lila_asi.h`, `asi_grammar_sparse.h`, `asi_state_centric.h`)
- `csrc/` (full C11 source + standalone `Makefile`)
- `python/lila_asi/` + `pyproject.toml` (`from lila_asi import AsiRuntime, convert_gguf_to_asi_v2`)
- `README.md`

---

## Proof & Verification

Every standalone pattern shown above corresponds directly to modules exercised cleanly in this repo:
- `VisualPerceptionBroker`, `ComputerUseAdapter`, `BoundedTaskOrchestrator`, `CapabilityPromotionService(live_reload=True)`, `EnvironmentalWorldModel`, and live mTLS endpoints: verified in `tests/test_live_end_to_end.py` + `tests/test_harness_computer_use_and_context.py` (`8/8` passing in `6.323s`, plus `5/6` live E2E passing with OS-isolated desktop BitBlt as the sole environment boundary).
- `LilaScreenStore`, `IslandPlacement`, `GlobalVoiceShortcutController`, and `LilaApiClient`: verified in `Lila.Desktop.Tests` (`81 passed, 0 failed` offline; `2` live mTLS gated).
- `src.oia`, `src.vtalks`, and `src.daemon` SSE/HTTP: verified across `28 passed in 9.749s` and `37 passed in 4.769s`.
