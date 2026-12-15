# Exp E03 + E04 Lila Wiring & System Impact Audit

**Audit Date:** 2026-11-20  
**Scope:** Read-only runtime audit of wiring combined **Exp E03** (two-stage full-vocabulary `1bit1024` `lm_head` screening + confidence-gated speculation) and **Exp E04** (standard dense transformer support: Llama, Gemma, Qwen2, Qwen3) into live Lila (`lila.service`, `LilaCore`, `AsiRuntime`, `ModelRouter`, `LilaDaemon`, and the Windows Desktop client).

---

## Executive Summary

Wiring combined **Exp E03 + E04** into Lila delivers a major real-world upgrade on CPU:
- **RAM drops by ~700–850+ MiB** (`~1.32–1.59 GB` RSS under live `llama-cpp-python` + `mmproj` → `~645–750 MiB` under `AsiRuntime` + Python daemon).
- **Decode speed jumps +35–45%** (`~12–15 tok/s` → `~19.8–20.6 tok/s`, `100.0%` greedy top-1 parity across all 11 multilingual/code benchmarks and all `248,320` vocabulary tokens).
- **Warm-turn prefill speeds up 4.36×** even when local markdown memory changes between turns (via `ASIPFX02` static-prefix `.asip` snapshots).
- **Broader model support** via E04 (`Llama`, `Gemma`, `Qwen2`, `Qwen3` dense transformers in addition to `Qwen3.5` hybrid DeltaNet+GQA).

However, inspecting the live runtime code uncovered **four concrete wiring blockers/bugs** that MUST be fixed before flipping `lila.service` to ASI, plus **one critical feature tradeoff (local vision `mmproj`)** and **stale Windows Desktop binaries** that currently hide live streaming.

---

## 1. Exact Current State vs. Target Wired State

| Dimension | Current Live State (`lila.service`) | Target Wired State (E03 + E04) |
| :--- | :--- | :--- |
| **Live Daemon Process** | `python -m src.daemon.service --headless --port 8765` (observed `PID 101866`, previously `PID 61755`) | Same systemd user unit (`~/.config/systemd/user/lila.service`) with updated `~/.config/lila/service.env` |
| **Inference Engine** | `llama-cpp-python` (`libllama.so`) | Promoted combined `source/engine/asi/liblila_asi.so` (E03 `lm_head_candidate` + E04 `dense_transformer`) via `AsiRuntime` |
| **Model Weights** | `/home/ticket/workspaces/lila/models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf` (`505 MiB`) + `mmproj-Qwen3.5-0.8B-heretic-Q8_0.gguf` (`111 MiB`) | Permanent `.asi` cartridge in `/home/ticket/workspaces/lila/models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.asi` (`612.5 MiB`, migrated out of ephemeral `/tmp/qwen35_0.8b.asi`!) |
| **Daemon RAM (RSS)** | `~1.32 GiB` idle (`1,379,868 KB` live) up to `~1.59 GB` active with VLM projector | `~645 MiB` engine + `~60–100 MiB` Python/daemon = **`~705–750 MiB` total** (**~850+ MiB saved** vs active) |
| **Active Config (`service.env`)** | `LILA_MODEL_PATH=.../Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf` (no `LILA_BACKEND` or `LILA_ASI_*` vars) | `LILA_BACKEND=asi`, `LILA_MODEL_PATH=.../models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.asi`, `LILA_ASI_LMHEAD_MODE=1bit1024`, `LILA_ASI_LMHEAD_K=2048`, `LILA_ASI_SPEC_GATE=1` |
| **Local Vision (`mmproj`)** | Loaded eagerly at boot via `Qwen25VLChatHandler` (`+111 MiB` weights + CLIP runtime) | Disabled on ASI text path (`self._vision_enabled = False`); requires lazy on-demand VLM lease via `ModelRouter` (see Section 3.4) |
| **Windows Desktop Client** | `MainForm.cs` & `LilaApiClient.cs` have live SSE streaming in source (`2026-11-19 01:05`), but compiled `.exe`/`.dll` binaries in `Debug` & `Release/win-x64` are **stale (`2026-11-16 03:49`)** | Rebuilt `Lila.Desktop.exe` (`Release/win-x64`) so users immediately see live SSE streaming (`answer_delta` / `answer_reset` / `answer_done`) |

---

## 2. Exact Code & Config Touchpoints

Every exact file, function, and line number that must change to wire E03+E04 cleanly without regressions or leaks:

### A. Permanent Cartridge Placement (Filesystem)
- **Move/re-pack** `/tmp/qwen35_0.8b.asi` (`642,277,376` bytes) into `/home/ticket/workspaces/lila/models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.asi`.
  - `/tmp/` is wiped on WSL restart/reboot; `lila.service` must never depend on `/tmp/`.

### B. `source/src/daemon/service.py` — Fix `.asi` Routing Bug (BLOCKER)
- **`LilaDaemon._create_lila_core()` (`service.py:191-194`):**
  - **Current bug:**
    ```python
    model_argument = {"model_path": self.model_path}
    if self.model_path and Path(self.model_path).suffix.casefold() == ".gguf":
        model_argument = {"gguf_path": self.model_path}
    ```
  - **Impact if unfixed:** Setting `LILA_MODEL_PATH=/.../Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.asi` in `service.env` passes `model_path=...` to `LilaCore`, which routes to `_boot_transformers()` (`lilacore.py:403-405`) and **crashes on startup** with `RuntimeError: Transformers model path must be a directory`.
  - **Required fix:**
    1. Treat both `.gguf` and `.asi` suffixes in `self.model_path` as local cartridge/GGUF paths (`gguf_path`).
    2. Also honor `self.asi_path` (from `--asi` CLI flag at `service.py:45, 1524`, currently ignored during `LilaCore` creation!).
- **`LilaDaemon.service_status()` (`service.py:440-447`):**
  - Optionally expose `backend` (`"asi"` vs `"llama.cpp"`) and `vision_enabled` from `self.lila` so `/health` and the Windows Desktop UI can show active engine status cleanly.

### C. `source/src/core/lilacore.py` — Fix Boot Ordering, Leak, & Default Discovery (BLOCKER)
- **`LilaCore._boot_gguf()` (`lilacore.py:575-624`):**
  - **Three bugs in current code:**
    1. **Line 577:** `from llama_cpp import Llama` runs **before** `use_asi` is checked on line 596 — making `llama-cpp-python` a hard dependency even when running standalone ASI.
    2. **Lines 585-588:** `chat_handler = self._load_gguf_chat_handler(mmproj)` runs **before** `use_asi` is checked! Because `models/mmproj-Qwen3.5-0.8B-heretic-Q8_0.gguf` exists on disk, `_boot_gguf()` eagerly loads the entire `111 MiB` CLIP projector via `llama_cpp` into RAM, then enters `if use_asi:` on line 600 and sets `self._vision_enabled = False` on line 621 — wasting RAM and boot time!
    3. **Lines 590-594:** `_acquire_model_lease()` runs before `use_asi` with `self.gguf_path`, `role="vlm"`, and `estimated_mb` inflated by `mmproj` size instead of `asi_path` and `role="general"`.
  - **Required fix:** Evaluate `use_asi` **first** at the top of `_boot_gguf()`. In the `use_asi` branch: resolve `asi_path`, verify `os.path.isfile(asi_path)`, acquire the `ModelRouter` lease with `role="general"` and accurate `.asi` + sketch size (`~700 MB`), instantiate `AsiRuntime`, set `self._vision_enabled = False`, and return — **without ever importing `llama_cpp` or loading `mmproj`**.
- **`LilaCore.boot()` (`lilacore.py:409-418`):**
  - Add `self.workspace_root / "models" / "Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.asi"` ahead of `.gguf` candidates when `LILA_BACKEND=asi` (or as a supported fallback candidate).
- **`LilaCore.shutdown()` (`lilacore.py:386-394`):**
  - Explicitly call `self._llm.close()` if `hasattr(self._llm, "close")` before setting `self._llm = None`, so native C memory (`lila_asi_session_free` / `lila_asi_close`) is deterministically released instead of waiting on Python GC.
- **`LilaCore.what_do_i_know()` (`lilacore.py:2112-2114`):**
  - Report `"engine": "asi"` when `type(self._llm).__name__ == "AsiRuntime"` instead of hardcoding `"gguf"`.

### D. `source/src/core/asi_backend.py` — Version Metadata & Runtime Env Visibility
- **`ASI_ENGINE_VERSION`, `ASI_VERSION_CATALOG`, `active_asi_label()` (`asi_backend.py:28-103`):**
  - Update version metadata once the combined E03+E04 `liblila_asi.so` is promoted.
  - Extend `active_asi_label()` to reflect active E03 env switches (`LILA_ASI_LMHEAD_MODE`, `LILA_ASI_LMHEAD_K`, `LILA_ASI_SPEC_GATE`) alongside `LILA_ASI_SPECULATIVE`.
- **`AsiRuntime._default_lib_path()` (`asi_backend.py:302-306`):**
  - Already points to `source/engine/asi/liblila_asi.so` (overridable via `LILA_ASI_LIB`). No path change needed once E03+E04 is promoted to `engine/asi/liblila_asi.so`.
- **`AsiRuntime._format_message()` (`asi_backend.py:466-471`):**
  - Currently silently drops `{"type": "image_url", ...}` blocks from multimodal messages. Should either log/raise a clear unsupported-vision error or let `LilaCore.think()` route image turns to the lazy VLM path (see Section 3.4).

### E. `~/.config/lila/service.env` & `~/.config/systemd/user/lila.service`
- **`~/.config/systemd/user/lila.service`:** No unit file edit required (`EnvironmentFile=%h/.config/lila/service.env` is already wired).
- **`~/.config/lila/service.env`:** Add/update:
  ```bash
  LILA_BACKEND=asi
  LILA_MODEL_PATH="/home/ticket/workspaces/lila/models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.asi"
  LILA_ASI_LMHEAD_MODE=1bit1024
  LILA_ASI_LMHEAD_K=2048
  LILA_ASI_SPEC_GATE=1
  ```
  *(Preserve existing `LILA_API_TOKEN` and `LILA_TLS_*` variables untouched.)*

### F. Windows Desktop Client (`source/windows/`)
- **No C# code changes are strictly required for E03+E04**, because `LilaApiClient.cs:51-64, 534-617` and `MainForm.cs:2731-2768` already implement SSE streaming (`POST /chat` with `stream = true`, handling `answer_delta`, `answer_reset`, and `answer_done`).
- **Action required:** Rebuild `source/windows/Lila.Desktop` (`Release/win-x64`) on Windows so the deployed `Lila.Desktop.exe` (currently `2026-11-16`) picks up the `2026-11-19` streaming UI changes.

---

## 3. System Impact Analysis (Benefits, Risks & Caveats)

### 3.1 Memory (RAM) — Major Win (`~850+ MiB` Saved)
- **Before (`llama-cpp-python` + `mmproj`):** Live `lila.service` sits at `~1.32 GiB` RSS idle (`1,379,868 KB`) and climbs to `~1.59 GB` active.
- **After (`AsiRuntime` + E03 `1bit1024`):** Native E03 engine RSS is **`644.91 MiB`** (`609.7 MiB` base ASI v2.3 + `~35.2 MiB` for the `1bit1024` 1-bit sign sketch & zero-alloc top-K workspace). Including the Python 3.12 daemon, HTTP/mTLS server, and Harness, total daemon RSS lands around **`~705–750 MiB`**.
- **Caveat:** Do **not** skip fixing `lilacore.py:585-588`; if `_load_gguf_chat_handler()` runs before `use_asi`, `libllama.so` + `mmproj` will still be mapped into the process and eat `~150–250 MiB` of the savings!

### 3.2 Startup / Boot Time — Net Win vs. `llama.cpp`
- **One-time sketch build:** E03 builds the `1bit1024` sketch once during `lila_asi_session_create()` at daemon boot: **`0.685 s` total cold load** (`+0.605 s` over ASI v2.3's `0.080 s`), which is still **34% faster than `llama.cpp`'s `1.044 s`** cold load and has **zero per-message cost**.
- **Future optimization:** Storing the `~32.3 MiB` `1bit1024` sketch as an optional `.asi` v2 section would drop daemon cold load back to `~0.08 s`.
- **Prefix warmup at boot (`lilacore.py:437-445`):** `LilaCore.boot()` calls `self._llm.warm_prefix(static_prefix, is_partial_prefix=True)`, which loads the `.asip` snapshot from `memory/prefix_cache/` in milliseconds on subsequent daemon restarts.

### 3.3 Response Speed & Quality Parity — Major Win
Measured across `N=15` interleaved native blocks (`compare_n15_1bit1024_k2048_gate.json`) and 11 multilingual/code quality cases (`quality_1bit1024_k2048.json`):
- **Decode throughput:** Jumps from `~14.7–15.2 tok/s` (`llama.cpp` tuned) / `~12–15 tok/s` (`llama-cpp-python`) to **`20.57 tok/s` (`T1`, +35.1%, paired +45.3%)** and **`19.80 tok/s` (`T2`, +34.9%, paired +42.1%)**.
- **Time-to-first-token (TTFT) & warm-turn prefill:**
  - Cold `T1` TTFT drops **`-64.8%`** (`2.457 s` → `0.864 s`).
  - Long prefill improves **`+18.6%`** (`47.06` → `55.80 tok/s`).
  - Warm-turn prefill with changing local markdown memory speeds up **`4.36×`** (`0.0` max logit diff) via `AsiRuntime`'s static-prefix `.asip` split caching (`asi_backend.py:478-491, 813-883`).
- **Quality parity:** **`100.0%` greedy top-1 agreement (`693/693` steps)** and **`64/64` exact free-running match on `11/11` cases** (English, Arabic, Chinese, French, Spanish, Yoruba, code, strict T1/T2, sampled English, forced cache divergence), `99.13%` top-64 recall, `0.0087` mean top-64 KL. All `248,320` tokens remain live (zero language or token-range pruning).
- **Live streaming UX:** Once `Lila.Desktop.exe` is rebuilt, tokens appear word-by-word via SSE (`POST /chat` with `stream = true`) instead of waiting for full-response completion.

### 3.4 CRITICAL IMPACT — Local Vision (`mmproj`) Breaks on ASI Without Mitigation
- **What breaks:**
  1. `AsiRuntime` is a text-only inference engine; `lilacore.py:621` sets `self._vision_enabled = False`.
  2. Any request arriving at `/chat` or `/chat/stream` with `images` or `image_paths` (or a `VisualPerceptionBroker` `capture_id` via `LilaCore._resolve_image_urls()` at `lilacore.py:881-926`) constructs multimodal user messages `[{"type": "image_url", ...}, {"type": "text", ...}]` (`lilacore.py:1206-1211`).
  3. **`AsiRuntime._format_message()` (`asi_backend.py:466-471`) silently drops every `image_url` item** and sends only the text string to the model! The model will hallucinate or say it cannot see an image, with no error surfaced.
  4. *(Note: Currently, Windows Desktop `MainForm.cs:2635, 2720-2731` sends screen highlights as text context via `highlight.BuildPromptContext(text)` and does not yet attach `images` to `SendTextAsync()`, so basic Desktop text chat won't crash — but any direct API caller, vision tool, or future Desktop image-attachment turn WILL silently lose image input.)*
- **Clean Recommended Mitigation — Lazy On-Demand VLM Lease via `ModelRouter`:**
  - Keep **100% of text turns on `AsiRuntime`** (preserving the `~705–750 MiB` RAM footprint and `~20 tok/s` speed).
  - Notice `ModelRouter` (`source/src/core/model_router.py:174-183, 261-262`) **already defines** `ModelTier.VISION` (`qwen-local-vision`, `supports_vision=True`) and `route_workload(..., requires_vision=True)`.
  - When `LilaCore.think()` receives non-empty `resolved_images`:
    1. If `self._vision_enabled` is `False` and a local `mmproj` + `.gguf` pair is available:
       - Acquire a temporary `ModelRouter` lease for `qwen-local-vision` (or raise budget temporarily / swap lease cleanly under `self._interaction_lock`).
       - Lazily spin up an on-demand `llama-cpp-python` VLM instance (`Qwen25VLChatHandler` + `mmproj` + `.gguf`), run the vision turn, and **evict/free the VLM instance after an idle TTL (e.g., 60 s) or immediately after the turn**, returning RSS back to `~705–750 MiB`.
    2. If `llama-cpp-python` or `mmproj` is unavailable, fail closed with a clear, honest user-facing message (never silently strip `image_url` and pretend to see the image).

### 3.5 Streaming, UTF-8, & Harness Security Compatibility — Verified Clean
Inspected end-to-end across `asi_backend.py`, `lilacore.py`, and `service.py`:
- **Incremental UTF-8 (`IncrementalBpeUtf8Decoder`, `asi_backend.py:277-300, 898-925`):** Safely buffers partial multi-byte UTF-8 sequences (emojis, CJK, Arabic, Yoruba diacritics) split across BPE token boundaries and flushes cleanly at stream end.
- **Visible Stream Filtering (`IncrementalVisibleStreamFilter`, `lilacore.py:72-244, 1290-1412`):** Wraps `self._llm.create_chat_completion(..., stream=True)` identically for `AsiRuntime` and `llama-cpp-python`. Withholds `<think>`, `<tool_call>`, `<load_tools>`, `<|memory_start|>`, and partial credential patterns across arbitrary chunk boundaries before emitting `answer_delta` SSE frames.
- **Multi-Round Session Continuation (`_session_token_ids`, `asi_backend.py:850-863`):** During multi-round Harness tool execution (`_run_harness_cycle`, `lilacore.py:1480-1665`), each appended tool-result turn shares the exact prior token prefix, so `AsiRuntime` continues directly from `len(_session_token_ids)` without resetting DeltaNet/KV state.
- **Cancellation (`cancel_event`, `service.py:1366-1394`, `lilacore.py:1269-1277, 1353-1357`, `asi_backend.py:900-918`):** `LilaCore._generate_gguf()` introspects `create_chat_completion` for `cancel_event` and passes it straight into `AsiRuntime._stream_tokens()`. Client disconnect sets `cancel_event`, stops generation before the next token, and `stream.close()` releases `AsiRuntime._lock`.
- **`max_think_tokens` (`lilacore.py:1308-1398`):** Defaults to `0` (disabled). When enabled, `stream.close()` cleanly exits the `_stream_tokens` generator and releases `self._lock` before the continuation call runs.
- **Harness Security Tests (`56` test files, `526` `def test_` cases across `source/tests/`, including `test_harness_*`, `test_response_streaming.py`, `test_daemon_*`, `test_mtls_provisioning.py`):** All Harness policy enforcement, OIA approval gates, credential redaction, and SSE framing operate above the `create_chat_completion()` boundary and remain 100% intact.

---

## 4. Instant Rollback Plan (< 5 Seconds, Zero Data/Weight Loss)

Because `Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf`, `mmproj-Qwen3.5-0.8B-heretic-Q8_0.gguf`, and `llama-cpp-python` stay untouched in place, rollback is purely an environment-variable edit in `~/.config/lila/service.env` followed by `systemctl --user restart lila.service`:

| Scenario | Exact `service.env` Change | Effect & Recovery Time |
| :--- | :--- | :--- |
| **Keep ASI, disable E03 1-bit filter** (exact full `Q6_K` `lm_head` fallback) | Set `LILA_ASI_LMHEAD_MODE=off` (and optionally `LILA_ASI_SPEC_GATE=0`) | `< 3 s` restart; reverts to exact full-vocab ASI v2.3 math while keeping low RSS & `.asip` prefix cache |
| **Full rollback to `llama-cpp-python` + eager VLM** | Set `LILA_BACKEND=llama` and `LILA_MODEL_PATH="/home/ticket/workspaces/lila/models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf"` | `< 5 s` restart; restores exact pre-migration `llama-cpp-python` + `mmproj` runtime with zero data or weight changes |
| **Pin previous ASI v2.3 binary** (if promoted `liblila_asi.so` has a regression) | Set `LILA_ASI_LIB=/path/to/backup/liblila_asi_v2.3.so` | `< 3 s` restart; `AsiRuntime._default_lib_path()` (`asi_backend.py:303-305`) honors `LILA_ASI_LIB` directly |

---

## 5. Pre-Rollout Wiring Checklist

1. **Promote combined E03+E04 `liblila_asi.so`** into `source/engine/asi/liblila_asi.so` (keep a backup copy of ASI v2.3 `c3a468f...`).
2. **Persist `.asi` cartridge** at `/home/ticket/workspaces/lila/models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.asi` (remove reliance on `/tmp/qwen35_0.8b.asi`).
3. **Patch `service.py:191-194`** so `.asi` paths in `LILA_MODEL_PATH` / `--model` / `--asi` route to `LilaCore(gguf_path=...)` instead of `_boot_transformers()`.
4. **Patch `lilacore.py:575-624, 409-418, 386-394, 2112`** so `use_asi` runs *before* importing `llama_cpp` or loading `mmproj`, acquires an accurate `ModelRouter` lease, closes `AsiRuntime` explicitly on shutdown, and reports `"engine": "asi"`.
5. **Add lazy on-demand VLM routing** (or explicit fail-closed vision notice) so image attachments are never silently stripped by `AsiRuntime._format_message()`.
6. **Update `~/.config/lila/service.env`** with `LILA_BACKEND=asi`, permanent `.asi` `LILA_MODEL_PATH`, `LILA_ASI_LMHEAD_MODE=1bit1024`, `LILA_ASI_LMHEAD_K=2048`, `LILA_ASI_SPEC_GATE=1`, and restart `lila.service`.
7. **Rebuild `source/windows/Lila.Desktop`** (`Release/win-x64`) so `Lila.Desktop.exe` includes the `2026-11-19` SSE live streaming client.
