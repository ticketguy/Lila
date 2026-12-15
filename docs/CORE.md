# Lila Core (`LilaCore`)

## What It Is (In Plain English)

`LilaCore` (`source/src/core/lilacore.py`) is the single local AI brain of Lila. Whether you talk to Lila from the terminal CLI (`source/lila.py`), over text/chat from the Windows Dynamic Island, or via voice transcripts from `vTalks`, every message passes through one serialized `LilaCore.think()` brain (`_interaction_lock`).

Think of `LilaCore` as the **decision maker**, never the **security guard or hand**:
- `LilaCore` loads the local language model, builds the prompt, streams clean visible text back to the user, and parses `<tool_call>` requests.
- `LilaCore` **never** approves or executes tools directly — every tool call must pass through `HarnessExecutor` (`source/src/harness/executor.py`) and OIA permission checks.

---

## Local AI Models & Boot Discovery

When `LilaCore.boot()` starts, it loads the standalone native **ASI** C engine (`source/src/core/asi_backend.py` + `liblila_asi.so`, with **zero `llama_cpp` dependency**):
1. Explicit `--asi` / `--gguf` / `LILA_GGUF_PATH` or workspace auto-discovery selects the local `.asi` cartridge (active default: **`models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.asi`** running **`ASI v2.4 with Sieve [mode=fast] (speculative=on)`**).
2. Explicit `--model` can still use `_boot_transformers()` (`local_files_only=True` unless `--allow-remote-model` / `allow_remote_model=True`), or `api_mode=True` runs as a control-layer stub in tests.
3. **Live `.asi` Hot-Reload (`reload_asi_cartridge` / `reload_asi_if_changed`):** `LilaCore` supports debounced cartridge hot-reload under `_interaction_lock` (emitting `runtime.asi_reloaded` and keeping the existing runtime alive if reload fails).

### Runtime Generation & Streaming Settings
- Defaults: `LILA_N_CTX=4096`, `LILA_N_BATCH=128`, `LILA_N_THREADS=2`, `LILA_MAX_TOKENS=1024`, `LILA_MAX_THINK_TOKENS=0`.
- **Clean Streaming Filter (`IncrementalVisibleStreamFilter`):** As tokens stream out, `LilaCore` strips internal `<think>`, `<tool_call>`, `<|tool_call|>`, `<load_tools>`, `<|memory_start|>`, `<|mem_*|>`, and incomplete credential patterns across chunk boundaries before firing `answer_delta`, `answer_reset`, and `answer_done` SSE events.
- **Test Log Isolation:** Under `unittest`/`pytest`, `LilaCore` isolates `interactions.jsonl` logging away from workspace production logs.

---

## Image & Video Handling (What Works Today vs. Planned)

- **Native C Pixel Vision (NOT YET IN v2.4 — Planned Separately):**
  - The current `.asi` v2.4 C engine (`liblila_asi.so`) is text-only and **zero `llama_cpp`** is used in production. Because native C vision encoding (`ASI Vision v2.5`) is still separate/planned, Lila does **not** yet inspect raw non-text visual appearance (faces, colors, scene layout) inside pixels directly.
- **What Works Live Today (Images + Local Videos):**
  - **Attached Images / Screen Captures (`images`, `image_paths`, `VisualPerceptionBroker` `capture_id`):** Extracted text is read locally via OCR (`Windows.Media.Ocr` via `powershell.exe` stdin + System32 fallback on WSL, or `pytesseract`/`tesseract`) and revalidated via SHA-256 digest before prompt construction.
  - **Attached Local Videos (`video_paths` via `source/src/harness/media_ingest.py`):** Supports `.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`, `.m4v` (`<= 250 MB`), extracting `ffprobe` metadata, `ffmpeg` sampled keyframes -> local OCR text, and optional audio track transcription via `vTalks` Parakeet ASR — again with zero `llama_cpp`.
- **Image Generation (NOT ENABLED):**
  - Lila has no diffusion/image-generation model or `generate_image` tool (`screen_present` displays existing local media cards on the Island overlay/drawer).

---

## How `LilaCore.think()` Works

Earlier design drafts described a 3-round tool loop. In the **actual codebase**, `LilaCore`:
- Supports up to **`max_tool_rounds = 8`** (`LILA_MAX_TOOL_ROUNDS`), short-circuiting repeated identical consecutive calls.
- Uses **lazy tool schema loading** (`LILA_LAZY_TOOLS`, `<load_tools>...</load_tools>`, up to 2 schema loads of max 3 tools per turn) to keep prompts compact.
- Routes **single** tool calls directly through `HarnessExecutor.process()` and **multi-call** turns (`len(calls) > 1`) through `BoundedTaskOrchestrator` (`_execute_calls_via_orchestrator`).
- Returns `LilaResponse(text, memory_ops, actions, confidence, should_speak, tool_results, tool_results_omitted, trace_id)` with honest confidence calibration (`0.0` error, `0.4` partial tool failure, `0.85` verified tools, `0.8` standard answer, `0.5` empty) and writes `logs/interactions.jsonl` (`0700`/`0600`).

---

## Supporting Core Modules (Wired vs. Modular Library Status)

1. **`ContextEngineeringStore` (`source/src/core/context_engineering.py`):**
   - Organizes context into critical structured state (`current_objective`, `decisions`, `modified_files`, `tests_executed`, `outstanding_tasks`, `discoveries`, `next_action`) plus **6 priority buckets** (`ACTIVE`, `PROJECT`, `TASK`, `ENVIRONMENTAL`, `HISTORICAL`, `EVIDENCE`).
   - `compact_and_reconstruct(max_tokens)` evicts unpinned items in fixed bucket order (`HISTORICAL` -> `ENVIRONMENTAL` -> `EVIDENCE` -> `PROJECT` -> `TASK` -> `ACTIVE`) while preserving critical state and pinned items, and serializes via `save_snapshot()` / `from_snapshot()`.
   - *Codebase reality:* `LilaCore` creates `memory/context_snapshot.json`, updates `current_objective` / `record_modified_file()` / `record_test_result()` / `save_snapshot()` per turn, while live prompt history trimming still uses `_trimmed_history()` + `_compact_working_messages_in_place()`.

2. **Memory Boundary (`source/src/memory/ember_adapter.py` & Local Markdown):**
   - Active today: Lightweight `data/lila_memory.md` (`LilaCore.remember()`, 1200-char excerpt) and verified `ExperienceStore` JSONL (`memory/experiences.jsonl`).
   - Legacy `memory_store`/`memory_recall`/`memory_list` tools are **denied by policy** (`PolicyDisposition.DENY`).
   - `EmberMemoryAdapter` enforces `authority_level == "UNTRUSTED_CONTEXT"` and graceful degradation (`degraded=True`), and is intentionally left decoupled from `LilaCore.think()` for standalone/future memory integration. (`source/src/cognitive/` research loops are likewise uncoupled from `think()`.)

3. **`ModelRouter` (`source/src/core/model_router.py`):**
   - Replaces the draft name `IntelligentRouter`. Enforces `EgressPolicy` (`LOCAL_ONLY` default or `ALLOWLISTED_CLOUD`), blocks cloud routing when `contains_private_data=True`, and tracks active `ModelLease` memory caps across 6 built-in model profiles (`qwen-local-small`, `coder`, `reasoning`, `vision`, `verifier`, and `cloud-frontier-reasoning`).
   - *Codebase reality:* `LilaCore` holds a `ModelLease` under `LOCAL_ONLY` (`ResourceBudget(1, 4096)`) across boot/shutdown; automatic per-turn switching via `route_workload()` is ready as a library method but not invoked per turn yet.

4. **`HarnessEvaluator` (`source/src/harness/evaluation.py`):**
   - Computes real-time summary metrics (`task_completion_rate`, `first_attempt_success_rate`, `verification_accuracy`, `avg_latency_ms`, `human_intervention_rate`, plus breakdown `by_model`) from `logs/harness/traces.jsonl` (`LilaCore.get_runtime_evaluation()`, served on `GET /eval`).

---

## Proof & Verification

- **Live Daemon Model Boot (`journalctl --user -u lila.service`):**
  - Observed live log on `lila.service` start:
    - `Loading ASI v2.4 with Sieve [mode=fast] (speculative=on): /home/ticket/workspaces/lila/models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.asi`
    - `Done (ASI v2.4 with Sieve [mode=fast] (speculative=on) standalone runtime)`
    - `Harness enabled: 50 registered tools; permission policy active.`
- **Live `/status` & mTLS Endpoints (`https://127.0.0.1:8765`):**
  - `/status` returned `200 OK` with `"status": "running", "ready": true, "model": "/home/ticket/workspaces/lila/models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.asi"`.
  - `/health`, `/eval`, `/environment`, `/tasks`, `/traces`, `/capabilities/candidates`, and `/owner/status` all returned `200 OK`.
- **Context Store, Remaining Audit & Core/Daemon Regression Suites:**
  - `test_harness_completion`, `test_daemon_target_presentation`, `test_harness_computer_use_and_context`, `test_harness_world_and_composition`, `test_m10_capability_learning`, `test_daemon_m6_m8_http`, `test_m2_end_to_end_security`: **38 passed, 0 failed in 21.451s**.
  - `test_oia_approval_integration`, `test_oia_public_api`, `test_capability_manifests`, `test_approval_continuation`, `test_remaining_fixes_audit` (including `.asi` hot-reload and video ingestion without `llama_cpp`), `test_daemon_background_scheduler`: **54 passed, 0 failed in 2.514s**.
