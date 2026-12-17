# Lila Changelog

All version bumps strictly reflect the components that shipped major new capabilities. Unchanged subsystems remain at their baseline versions, and `lila-asi` is always probed dynamically from `liblila_asi.so`.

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
