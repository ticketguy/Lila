# Lila Changelog

All version bumps strictly reflect the components that shipped major new capabilities. Unchanged subsystems remain at their baseline versions, and `lila-asi` is always probed dynamically from `liblila_asi.so`.

## v3.0.0 — Full-Duplex vTalks AEC, `.asiv` Vision Bridge, DPI-Exact Blue Knight & Close↔Far Relay Failover

### `lila-vtalks` (`1.0.0` → `2.0.0`)
- **Zero-Allocation NLMS AEC + Double-Talk Detector (`vtalks_dsp.h/.c`):** Added `vtalks_dsp_feed_playback_ref()` + partitioned-block NLMS AEC strictly first in frame processing, freezing adaptation during double-talk (`ERLE = 34.40–36.97 dB`).
- **Deterministic Turn-Taking & Barge-In (`vtalks_dsp_turn_eval()`):** Distinguishes `< 350 ms` voiced backchannels from `>= 420 ms` barge-in with `70 ms` raised-cosine fade-out (`vtalks_dsp_apply_cosine_fade()`).
- **VTalks-StressBridge Baseline & Prosody Tags (`vtalks_dsp_prosody_tag()`):** Tracks rolling speaker `median_f0` and `normal_db` and emits outlier prosody tags (`[+dB, +Hz, dur]`, `[whisper]`, `[tense]`).

### `lila-harness` & `lila-perception` (`2.10.0` → `3.0.0`)
- **`.asiv` Vision Cartridge Auto-Discovery & Fast Local Decision:** Added `has_asiv` / `asiv_path` in `LilaAsiMeta` + `GET /health`, `lila_asi_bridge_describe_image()` wired into `asi_vt_chat`, and `lila_infer_fast_decide()` (`engine/asi/` untouched at `ASI_DIFF=0`).
- **DPI-Aware Virtual-Screen Scaling (`lila_island_win32.c`):** Added `win32_norm_virtual_xy()` (`SM_XVIRTUALSCREEN`/`SM_CXVIRTUALSCREEN` + `MOUSEEVENTF_VIRTUALDESK`) for pixel-exact mouse actions across DPI scaling and multi-monitor setups.
- **Six-Clock Outerflow Benchmark CLI (`deploy/lila_bench.py`):** Stdlib-only replay & p50/p95/max benchmark CLI for `runs/blue_knight.jsonl` and `GET /harness/clocks` (`--json` for Outerflow).

### `lila-hub` (`1.0.0` → `2.0.0`)
- **Automatic Close (LAN) ↔ Far (`lila-relay`) Failover (`lila_hub.h/.c`, `lila_relay.c`):** `lila_hub_edge_send_cmd()` probes `local_host:local_port` first and automatically fails over to `relay_url` (`POST /relay/push/<node_id>`). Added `GET /health` and `GET /relay/status` to `lila-relay` plus `deploy/relay_server_setup.md`.

---

## v2.10.0 — True Parallel Local/Cloud Subagents + Freefall Real-Time Interaction Upgrades

### `lila-harness` (`2.9.0` → `2.10.0`)
- **Unlimited True Parallel Subagents (Local ASI + Cloud):** Removed the 16-slot subagent cap (`LilaSubagentSlot` array grows dynamically via `realloc`). Each worker now owns an isolated `LilaContextWindow` and `cancel_flag`, skips `history.jsonl` pollution, and runs lock-free in parallel (`lila_asi_bridge_chat_parallel()` creates a per-call `AsiSession` sharing read-only `model`/`tok` with 0 changes to `engine/asi/`).
- **Real-Time SSE Push (`GET /events/stream`):** Added `pthread_cond_t event_cond` wakeup so host actions dispatch in `< 3 ms` over persistent SSE instead of `400 ms` polling.
- **Six-Clock Telemetry (`GET /harness/clocks`):** Added `LilaActionClock6` (`observe_ms`, `transport_ms`, `infer_ms`, `dispatch_ms`, `app_resp_ms`, `feedback_ms`) logged to `~/.local/share/lila/runs/blue_knight.jsonl`.
- **Streaming Action Dispatch:** Added `on_stream_action` callback in `lila_inference.c` + `lila_daemon.c` so `ACTION:` commands execute mid-stream through `lila_policy` before full generation finishes.
- **Blue Knight MCP Server (`POST /mcp` & `lila-cli --mcp`):** Pure-C11 JSON-RPC 2.0 MCP server exposing `ui_tree`, `screen_observe`, `device_act`, `host_control`, `subagent_spawn`, `subagent_list`, and `harness_clocks`.

### `lila-perception` (`2.9.0` → `2.10.0`)
- **Continuous Change-Gated `dHash64` Perception:** `lila_island.exe` watches the desktop at `1.5 Hz` (skipping private/password windows) and pushes compact JPEG frames to `POST /screen/frame` only when `hamming_dist64 >= 6`.

### `lila-island` & `lila_host_agent.py` (`2.9.0` → `2.10.0`)
- Upgraded Windows (`lila_island_win32.c`) and macOS/Linux (`companion/lila_host_agent.py`) bridges to consume SSE `GET /events/stream` with automatic polling fallback.

---

## v2.9.0 — Blue Knight Cross-OS Control, C11 Harness Subagents, Unlimited Skill Book & Native HTTPS Phone Companion

### `lila-harness` (`1.0.0` → `2.9.0`)
- **Blue Knight Cross-OS Computer Use:** Added `ui_tree` (`POST /ui/tree`) for semantic UI accessibility/window tree inspection (`role`, `name`, `x`, `y`, `w`, `h`) on Windows (native Win32 + UI Automation) and macOS/Linux (`lila_host_agent.py`).
- **Full Hands-Free Input Actuation (`device_act`):** Added `local:double_click`, `local:right_click`, `local:drag`, `local:clipboard_set`, `local:clipboard_get`, and `KEYEVENTF_UNICODE` UTF-8 → UTF-16LE typing via `SendInput`.
- **C11 Harness Subagent Spawner:** Added native `subagent_spawn`, `subagent_status`, `subagent_list` tools and `GET /subagents` / `POST /subagents/spawn` endpoints (16 thread-safe background worker slots emitting `subagent_done` events).
- **Closed-Loop Verification & Reliability:** Added 12-round root-cause protocol with before/after change journal (`harness_diagnose`, `GET /harness/journal`), two-way `/events/ack` evidence, and increased `host_processes` timeout to `8000 ms`.
- **Health Telemetry:** Added `harness_version` and `blue_knight_version` (`2.9.0`) to `GET /health`.

### `lila-capabilities` (`1.0.0` → `2.9.0`)
- **Unlimited Dynamic Skill Book:** Removed the fixed skill slot cap (`LilaSkillBook` now grows dynamically via `realloc` and frees cleanly on shutdown with 0 ASan leaks).
- **Anti-Spam Deduplication:** `lila_skills_author()` detects and reuses existing verified skills with matching descriptions or identical code (`reused_existing_skill:<name>`) and supports `@host` promotion.

### `lila-perception` (`1.0.0` → `2.9.0`)
- **Live Visual & Structural Perception:** Added `screen_observe` JPEG vision capture (`POST /screen/frame`), 64-bit perceptual frame diffing (`lila_frame_dhash64`), Blue Knight `ui_tree`, and Phone External Eye frame streaming (`POST /api/eye_frame`).

### `lila-island` & Phone Companion (`2.8.0` → `2.9.0`)
- **Native Win32 HTTPS (SChannel TLS 1.2):** `lila_companion_srv.c` now auto-provisions a persistent `CN=LilaCompanion` self-signed cert in `CurrentUser\MY`, serves `https://<PC_IP>:8768/?pair=...`, and auto-upgrades plain HTTP LAN requests.
- **Direct Camera `Eye`, `Mic`, and `File` Upload:** Separated general `File` upload (images, video keyframes, inline text/code files, binary metadata) from direct live rear/front camera `Eye` (`getUserMedia`) and voice `Mic` (`SpeechRecognition` + `speechSynthesis`).
- **Blue Knight Windows Driver:** Added Windows `ui_tree`, `KEYEVENTF_UNICODE` typing, `double_click`, `right_click`, `drag`, and clipboard control directly inside `lila_island_win32.c`.

### `lila-sandbox` (`1.0.0` → `2.8.0`)
- **Recursive Learning Box:** Added `--self-test` sandboxed skill verification, `rlimit_broker` isolation (`require_bwrap=0` WSL fallback), and clickable Windows artifact handoff.

### Unchanged / Dynamically Probed Modules
- `lila-asi`: Dynamically probed from `liblila_asi.so` (0 bytes touched in `source/engine/asi/`).
- `lila-oia`, `lila-sentinel`, `lila-sensa`, `lila-vtalks`: Remain at `1.0.0` (no breaking or feature changes in this release).
