# Lila Dynamic Island (`Lila.Desktop`)

## What It Is (In Plain English)

The **Lila Dynamic Island** is Lila's small floating window on Windows. Most of the time it sits quietly near the right edge of your screen as a tiny `64×64` rounded pill showing Lila's avatar and sound equalizer bars. When you need it, clicking the avatar (or triggering voice/highlights) smoothly expands it into a `380×560` assistant panel with chat, live tool progress, screen highlights, approval cards, and inspector tabs. If you want it completely out of the way, you can "tuck" it into a tiny `22×56` tab against the side of your monitor, and it even auto-tucks itself when you open a fullscreen app like a game or video.

It does **not** run heavy AI models inside Windows itself. Instead, it connects over an encrypted local connection (`https://127.0.0.1:8765` with mutual TLS certificates and a Windows Credential Manager token) to the Linux/WSL service (`lila.service`), while handling Windows-only tasks natively: global keyboard listening, non-stealing overlay windows, screen region highlighting, and OS mouse/keyboard/screenshot execution.

---

## Visual Shapes & States

All sizing is scaled automatically for your Windows monitor DPI (`DeviceDpi / 96`, PerMonitorV2).

### 1. Window Modes (`MainForm.cs`, `IslandPlacement.cs`, `IslandPopupForm.cs`)
- **Collapsed Island (`64×64` logical px, `18px` corners):** Shows the `36×36` circular avatar and a `22×14` animated equalizer. Default first-run spot: right side of your screen (`WorkArea.Right - Width - 24`, ~1/3 down). Moving or snapping it near an edge saves the position and clamps it safely if monitors or scaling change.
- **Expanded Panel (`min(380, WorkArea.Width) × min(560, WorkArea.Height)`, `16px` corners):**
  - **Header (`64px`):** Avatar, `"Lila"` title, live status dot + label, equalizer, and three icon buttons: Mute, Menu (`⋯`), and Tuck.
  - **Approval Card (on demand):** Shown at the top when an owner review is open and requested (`292px`–`318px`).
  - **Conversation Stream:** Holds up to `160` chat bubbles (`"Hi, I’m here when you need me."` on fresh boot), tool evidence badges, and error notices.
  - **Highlight Banner (`28px`):** Appears when a screenshot region is attached, with a `Discard` button that zeros the image bytes out of memory immediately.
  - **Composer Row (`42px`):** `"Message Lila"` pill plus 4 composer actions: Highlight Screen button, Voice toggle button, and Send button.
  - **Footer (`36px`):** Displays active shortcut hints and a `Cancel` button while voice recording is active.
- **Tucked Edge Tab (`22×56` logical px, `14px` inward corners):** Sticks quietly to the left or right screen edge with a chevron (`<` / `>`), a red dot if muted, and dims to lower opacity during fullscreen apps. Hovering over it for `>= 250ms` (outside fullscreen) temporarily peeks the collapsed Island; moving the mouse outside `Bounds + 8px` for `>= 320ms` auto-retucks it.
- **Non-Activating Satellite Popups (`WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW`):** Never steal focus from the app you are typing in:
  - `IslandPeekPopup` (up to `280px` wide): Shows brief incoming notices for `6,000ms`.
  - `IslandApprovalToastPopup` (`320px` wide): Shows pending approval prompts when the Island is collapsed/tucked, with a live rejection countdown bar, `Reject`, `Approve`, optional `Speak`, `Details/Less`, and `Open` buttons (auto-tucks into a `"N pending"` chip after `7,000ms` unless `Details` is open).
- **Lila Screen Overlay (`LilaScreenOverlayForm.cs`):** Anchored bottom-center (`max 580px` wide, `<= 62%` screen height). Uses Windows click-through hit-testing (`HTTRANSPARENT` over empty space and live captions; `HTCLIENT` only over the bottom status pill and up to `3` stacked dismissible result cards such as `Research`, `Image`, `Video`, `Task`, or privacy-redacted cards when Screen Sharing mode is toggled on).

### 2. Visual States (`IslandAvatarControl.cs`)
`Idle`, `Listening`, `Speaking`, `Attention`, `Thinking`, `Interrupted`, `Muted`, `Error`, and `Disconnected`.
- Windows 11 (`Build >= 22000`) enables native DWM dark mode, rounded corners, and transient Acrylic/Mica glass (`IslandNativeWindow.cs`); Windows 10 (`Build >= 17134`) uses `WCA_ACCENT_POLICY` blur-behind; older/fallback environments render dark charcoal `#141820` with a subtle breathing wash border (`IslandBackdropForm`).

---

## Menus, Drawers & Built-In Inspectors

Clicking **`⋯`** on the Island header opens 10 controls:
1. **Highlight screen / comment** — Starts interactive region capture.
2. **Lila's work drawer** (`520×600`, 5 tabs) — **System Info** (CPU/RAM/Disk + dynamic ASI v2.7 & cartridge metadata), **Hub** (discovered standalones), **Devices** (`Close (No Internet)` / `Far (Relay)` badges, `Probe All`, `+ Pair Device`, `Ping`, `Remove`), **Capabilities** (interactive skill toggles), and **Harness** (sandbox, approvals, traces).
3. **Screen sharing privacy** — Redacts visible cards when you are sharing your screen.
4. **Live captions** — Toggles live voice captions on the bottom screen overlay.
5. **Settings** (`SettingsSheetControl.cs`) — In-panel settings sheet with WSL distro selection, Windows sign-in startup toggle (`HKCU` Run key, **off by default**), opt-in Sentinel telemetry toggle, Hold/Toggle shortcut switches + arming delay (`100–600ms`), and Credential Manager API token storage (`"Lila.Desktop/127.0.0.1:8765"`).
6. **Ownership enrollment** (visible when not enrolled) — `460×420` dialog for registering a typed owner passphrase (min 6 chars) and/or spoken voice verification (`POST /owner/enroll`, `POST /owner/spoken/*`).
7. **Retry connection** / **Stop Lila** — Reconnects or stops the managed daemon session.
8. **Keyboard diagnostic** (`KeyboardDiagnosticForm.cs`, `920×420`) — Real-time Raw Input key timing table and diagnostic logs in `%LOCALAPPDATA%\LilaDesktop\diagnostics\keyboard-*.log`.
9. **Harness Inspector…** (`HarnessInspectorForm.cs`, `860×580`, press `F5` to refresh, `Esc` to close) — Live 5-tab window reading and controlling daemon state:
   - **Tasks** (`GET /tasks`, `GET /tasks/schedules`)
   - **Environment / Devices** (`GET /environment`)
   - **Eval & Traces** (`GET /eval`, `GET /traces?limit=50`)
   - **Experiences** (`GET /experiences`)
   - **Capabilities** (`GET /capabilities/engine`, `GET /capabilities/gaps`, `GET /capabilities/candidates`, `GET /capabilities/audit?limit=25`, plus interactive `Query / Bundle ID` search box and `Discover` / `Activate` / `Deactivate` buttons calling `POST /capabilities/discover`, `POST /capabilities/activate`, and `POST /capabilities/deactivate`)

---

## Screen Highlighter & Native OS Bridge

### Screen Highlighter (`ScreenHighlightOverlayForm.cs`)
1. Triggered via the composer highlight button, `⋯` menu, tray menu, or assistant `ui_action: "highlight_screen"`.
2. Hides the Island (`Opacity = 0`) briefly (`45ms`), asks the daemon for a single-use OIA gesture token (`POST /perception/gesture` with `{"scope":"region"}`), snapshots the monitor (`Graphics.CopyFromScreen`), and opens a full-screen drag overlay (`Drag to highlight`, `Full Screen`, `Esc · Cancel`).
3. Cropped PNG bytes stay strictly in RAM (`TransientScreenHighlight`, `5 min` TTL, SHA-256 hex digest, **never written to disk**, zeroed via `CryptographicOperations.ZeroMemory` on discard or send).
4. Uploads the capture with `POST /perception/capture` + `POST /perception/observe`, attaches `_highlightBanner`, or sends straight to `POST /chat` (`Ask Lila`).

### Compiled Windows Native Bridge (`NativeBridgeCli.cs`)
To avoid inline PowerShell `Add-Type` scripts being flagged by Windows AMSI or slowing down calls, `Lila.Desktop.exe` also acts as a compiled native automation bridge for Python Harness tools (`source/src/harness/computer_use.py`):
- **Single-user Named Pipe server (`PipeServerHost`):** Starts inside `MainForm.OnHandleCreated` listening on `LilaDesktopBridge_<sanitized_SID_or_UserName>` (`PipeOptions.CurrentUserOnly`) so bridge calls execute inside the running tray session when open.
- **CLI flags** (checked *before* `SingleInstanceGuard` so CLI calls never collide with the tray app's `Global\LilaDesktop_<safeIdentity>` mutex):
  - `--capture-screen <outPath> [x y w h]`: Captures via `Graphics.CopyFromScreen` (falling back to `CreateDC("DISPLAY")` + `BitBlt(SRCCOPY | CAPTUREBLT)`) and writes PNG.
  - `--input-action <base64_json>`: Executes `ping`, `noop`, `click`, `type_text`, `key_combo`, or `focus_window` cleanly via Win32 (`SetCursorPos`, `mouse_event`, `SendKeys.SendWait`, `ShowWindowAsync` + `SetForegroundWindow`).

---

## How Components Decouple (`Lila.Desktop.Core` vs `Lila.Desktop`)

| Assembly / Folder | Purpose | Dependencies |
|---|---|---|
| `source/windows/Lila.Desktop.Core/` | `IslandPlacement`, `LilaScreenStore`, `VoiceSessionController`, `GlobalVoiceShortcutController`, `ShortcutBinding`, `ICredentialStore`, `IWslKeepAlive` | Pure `net10.0` — zero NuGet packages, zero WinForms |
| `source/windows/Lila.Desktop/` | `MainForm`, `Island/*` controls, `LilaApiClient`, `LilaMutualTlsHandler`, `NativeBridgeCli`, `HarnessInspectorForm` | `net10.0-windows` WinForms + `Lila.Desktop.Core` (zero NuGet packages) |
| `source/windows/Lila.Desktop.Tests/` | xUnit UI-logic, placement, keyboard, store, client, and gated mTLS tests | `Microsoft.NET.Test.Sdk 17.13.0`, `xunit 2.9.3` |

---

## Proof & Verification

- **Automated .NET Unit Suite (`Lila.Desktop.Tests.csproj`):**
  - Run `dotnet test ...\Lila.Desktop.Tests.csproj --no-build --filter "FullyQualifiedName!~LiveMutualTlsTests" -v minimal`:
  - **Observed result:** **83 passed, 0 failed, 0 skipped** (`85` total test cases across `8` test files; `2` `[RequiresLiveMutualTlsFact]` tests require `LILA_RUN_LIVE_MTLS_TEST=1` and run offline-excluded here).
- **Live Native Bridge Verification:**
  - Published `win-x64` self-contained binary at `%LOCALAPPDATA%\LilaDesktop\VoiceInput\app\Lila.Desktop.exe`.
  - Live `Lila.Desktop.exe` process running with open Named Pipe `\\.\pipe\LilaDesktopBridge_S_1_5_21_3261087355_119639965_420577512_1001`.
  - Base64 JSON ping (`Lila.Desktop.exe --input-action eyJhY3Rpb24iOiJwaW5nIn0=`) returned exit code `0` and `{"ok":true,"action":"ping","bridge":"native"}`.
- **Desktop Capture Isolation Boundary (Honest Live Observation):**
  - When `Lila.Desktop.exe` is launched inside an isolated agent/sandbox desktop (`ThreadDesktop=exebox-...` while interactive Windows holds `InputDesktop=Default` / lock screen), Win32 `CopyFromScreen` / `BitBlt` cleanly returns `{"ok":false,"error":"BitBlt failed."}` instead of faking pixels. When started from your unlocked interactive Windows desktop session (`explorer.exe`), `BitBlt` operates on `Default`.

---

## Note on Earlier Draft Docs Corrected Here
If you remember earlier notes mentioning `IIslandHost`, `IslandShellForm`, `ApprovalCardControl`, `Global\LilaDesktop.VoiceInput.<SID>`, target `"LilaDesktop/ApiToken"`, or claims that the Island lacked a `Speaking` state, equalizer, or `/tasks` feeds: those belonged to early prototypes. In the current codebase, Island hosting lives in `MainForm.cs` + `Island/*`, Credential Manager uses `"Lila.Desktop/127.0.0.1:8765"`, `Speaking`/equalizer/SSE `/events/stream`/`HarnessInspectorForm` are all live, and the Right Ctrl / Pause shortcut hold bug is fixed and regression-tested in `ShortcutAndLifecycleTests.cs`.

---

## v2.10.0 Pure-C11 Island, Blue Knight & HTTPS Phone Companion Update
The legacy `.NET` `Lila.Desktop.exe` has been retired in favor of the Pure-C11 `native/lila_island/lila_island.exe`:
- **6-Tab Hub & Tasks Drawer:** Separates **Tasks** (Tab 5) from **Harness** (Tab 4), alongside `System Info`, `Hub`, `Devices`, and `Capabilities`.
- **Ambient "No-UI" Control (`POST /ui/control`):** Lets Lila summon, dismiss, close drawer, toast, switch tabs, mute/unmute, and highlight screen regions on demand.
- **Native Win32 HTTPS Phone Companion (`lila_companion_srv.c` + `lila_companion_web.h` + `lila_qr.c`):** Auto-provisions a persistent `CN=LilaCompanion` SChannel TLS 1.2 cert in `CurrentUser\MY`, serves `https://<PC_IP>:8768/?pair=...` via Pure-C11 QR v4-L, prioritizes Hotspot `192.168.137.1` with `Switch IP`, and supports direct camera `Eye` (`POST /api/eye_frame`), `Mic` (`SpeechRecognition` + `speechSynthesis`), `File` upload, and `Stop` cancellation.
- **Blue Knight Windows Driver (`lila_island_win32.c`):** Dedicated `400 ms` event poller + `/events/ack` executing `ui_tree` (Win32 + UIA), `screen_observe` (JPEG), `KEYEVENTF_UNICODE` typing, `double_click`, `right_click`, `drag`, clipboard, and `host_control`.
