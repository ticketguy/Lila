# Lila Island Specification: UI/UX Reference, Native Alignment & Reusable Architecture

**Status:** Canonical specification for Lila Island (`windows/Lila.Desktop` & `windows/Lila.Desktop.Core`)  
**Visual & Interaction Golden Reference:** [docs/design/island-reference/lila-island-preview.html](design/island-reference/lila-island-preview.html)  
**Owner Mandate:** *"For UI (Lila Island), we need that look we designed in HTML, and same features exactly, nothing less... Lila Island might be good to build as infra that can be used anywhere too like vTalks or vNext Harness. Also while building we already have a live Lila running so every feature completion should be live for testing while you still do your own test."*

---

## 1. Architectural Vision: Lila Island as Reusable Infrastructure

Just like `Harness vNext`, `vTalks`, and `OIA`, **Lila Island** serves two goals simultaneously:
1. **Lila's native desktop presence:** The owner's floating, translucent conversational, voice, and approval companion on Windows.
2. **A reusable desktop presence & human-in-the-loop UI framework:** Decoupled from `LilaCore` and WSL specifics so any local or remote AI agent runtime can plug into the Island UI shell for floating presence, global push-to-talk shortcuts, audio visualization, reply peeks, and challenge-bound human approval cards.

### 1.1 Target Layer Separation (`Lila.Desktop.Core` vs. `Lila.Desktop`)

```mermaid
flowchart TB
    subgraph CorePkg["Lila.Desktop.Core (net10.0 — Platform & UI Framework Neutral)"]
        Contracts["Host Contracts\n(IIslandHost, IPresenceStateSource, IConversationFeed, IApprovalSource, IVoiceSessionApi)"]
        Placement["IslandPlacement\n(WorkArea Clamping, 24px Edge Snapping, Tuck/Toast/Peek Geometry)"]
        Keyboard["Global Keyboard Engine\n(RawKeyIdentity, KeyEventInterpreter, GlobalVoiceShortcutController)"]
        VoiceFSM["VoiceSessionController\n(Idle -> Starting -> Recording -> Processing -> Response / Cancelling)"]
        LilaAdapters["Lila Backend Adapters\n(LilaApiClient, LilaMutualTlsHandler, WslLifecycleSupervisor)"]
    end

    subgraph WinFormsPkg["Lila.Desktop (net10.0-windows — Reusable WinForms Glass UI Shell)"]
        Shell["IslandShellForm\n(64x64 Collapsed <-> 380x560 Panel, Flat Tint / Optional Acrylic, DWM Telemetry)"]
        Satellites["Satellite Overlay Windows\n(EdgeTab #tab 22x56, Tucked Approval #toast 300px, Reply #peek 280px)"]
        Controls["Modular Island Controls\n(IslandAvatarControl + .mbadge, EqualizerBarsControl .bars,\nHeader + ⋯ Overflow Menu, ApprovalCardControl + .tbar,\nRounded ConversationLog, Separate Pill Composer + Mic/Send,\nIn-Panel SettingsGlassSheet)"]
    end

    Controls --> Shell
    Satellites --> Shell
    Shell --> Contracts
    Shell --> Placement
    Shell --> Keyboard
    Keyboard --> VoiceFSM
    LilaAdapters -.->|Implements| Contracts
```

---

## 2. Priority 1 Bug Before Any Visual Work: Voice Shortcut Readiness Regression

### 2.1 Root Cause in `MainForm.cs:916-921`
1. Every 5 seconds, `_statusTimer` runs `RefreshStatusAsync()` (`MainForm.cs:868-893`), which calls `ApplyAvailability(result)` at line 884 before `RefreshVoiceStatusAsync()` at line 886.
2. Inside `ApplyAvailability()` (`MainForm.cs:921`):
   ```csharp
   _shortcuts.SetReady(ready && !RemoteVoiceSessionIsActive());
   ```
   Unlike `RefreshVoiceStatusAsync()` at line 962 (`_shortcuts.SetReady(_isReady && (!RemoteVoiceSessionIsActive() || localActive))`), line 921 omits `|| localActive`.
3. In `GlobalVoiceShortcutController.cs:94-104`, `SetReady(false)` immediately calls `_voice.OnServiceUnavailable()`, which in `VoiceSessionController.cs:149-158` calls `CancelActive()` (`POST /voice/cancel`).
4. As soon as `_remoteVoiceStatus` caches `State == "recording"` during an active `Right Ctrl` (hold-to-talk) or `Fn + P` (toggle-to-talk) session, the next `ApplyAvailability()` call sees `RemoteVoiceSessionIsActive() == true`, sets `_shortcuts.SetReady(false)`, and **cancels the user's own active recording with zero submits**.
5. Furthermore, `MainForm` is guessing session ownership from `_remoteVoiceStatus` instead of relying on authoritative `VoiceSessionController` / `vTalks` session state.

### 2.2 Required Fix & Verification (Task 1 — No UI Changes)
- **Protect what the gate was meant to protect:** Shortcuts must be disabled when the backend daemon is not `LilaAvailability.Ready` (so pressing shortcuts while WSL/daemon is stopped does not queue or start sessions, and an active session is cancelled if the daemon actually disconnects).
- **Remove the faulty local ownership guess:** Do not pass `!RemoteVoiceSessionIsActive()` into `_shortcuts.SetReady(...)` in `ApplyAvailability` in a way that treats the client's own active recording (or a cached `"recording"`/`"transcribing"` poll) as "service unavailable". Let `VoiceSessionController` own active session state and handle any external session busy conflict (`HTTP 409`) without calling `OnServiceUnavailable()` during a healthy `Ready` poll.
- **Required automated tests:** Add regression tests in `windows/Lila.Desktop.Tests/` covering both `Fn + P` (`VK_PAUSE`) and `Right Ctrl` (`VK_RCONTROL`) when remote voice status caches `"recording"` across status polls—verifying **exactly one submit (`StopVoiceAsync`) and zero cancels (`CancelVoiceAsync`)**.

---

## 3. Exact Visual & Behavioral Specification (`lila-island-preview.html` + Owner Decisions)

All logical dimensions below are defined at the **96-DPI (100%) baseline** and must scale cleanly at **100%, 125%, 150%, 175%, and 200%** via DPI scaling.

### 3.1 Color Tokens & Surface Tiers
- **Core Palette (`lila-island-preview.html:8-10, 145-152`)**:
  - Primary Text (`--ink`): `#FFFFFF` (`RGB(255, 255, 255)`)
  - Muted Text (`--mute`): `rgba(255, 255, 255, 0.62)`
  - Primary Accent (`--a`): `#7C9CFF` (`RGB(124, 156, 255)`)
  - Secondary Violet Accent (`--b`): `#B06CFF` (`RGB(176, 108, 255)`)
  - Warning / Approval Accent (`--warn`): `#FFB86B` (`RGB(255, 184, 107)`)
  - Error / Redaction Notice (`--err`): `#FF8A80` (`RGB(255, 138, 128)`)
  - Connected Status Dot (`--ok`): `#5EE0A0` (`RGB(94, 224, 160)`)
  - Hard-Mute Red: `#FF5D5D` (`RGB(255, 93, 93)`)
- **Surface & Glass Tiers**:
  - **Tier 1 (Required Baseline Everywhere — Flat Translucent Tint)**:
    - Dark indigo-slate base surface (`RGB(20, 24, 32)`) with layered translucent fills, top/side directional ambient wash (`#wash`), `1.5px` state-reactive gradient border (`#island::before`), and `1px` top inner highlight (`rgba(255, 255, 255, 0.25)`). Must render cleanly with zero white/gray artifacts on Windows 10 build 19045 and Windows 11.
  - **Tier 2 (Separate Spike — Native Acrylic/Backdrop)**:
    - Log OS build (`Environment.OSVersion`), selected glass tier, and exact DWM/composition `HRESULT`s at startup.
    - If acrylic is spiked on Win10/Win11, automatically drop back to Tier 1 if dragging exhibits lag or flicker.

### 3.2 Window Geometry, Launch Placement & States
- **Launch Placement (Before `Show`)**:
  - Compute and apply restored/clamped placement (`RestoreSavedPlacement()`) and initial collapsed/expanded bounds **before** the window is shown (`OnHandleCreated` / `OnLoad` prior to `Visible = true`), eliminating the `(0, 0)` `68×68` creation artifact.
  - Default initial placement when no saved settings exist: `left = WorkArea.Left + 12`, `top = WorkArea.Top + (WorkArea.Height / 2) - 32` (`64×64` collapsed).
- **Four Primary Geometry Modes**:
  1. **Collapsed Island (`#island`)**: `64 × 64` logical px, `border-radius: 18px`.
     - Shows: Circular Avatar (`36 × 36` at `left: 14, top: 6`), `.mbadge` when muted (`14 × 14` at `left: 38, top: 30`), and 5-bar Equalizer `.bars` (`left: 50%, bottom: 7px, height: 12px`).
  2. **Expanded Panel (`#island.panel`)**: `width: min(380px, WorkArea.Width - 24px)`, `height: min(560px, WorkArea.Height - 24px)`, `border-radius: 16px`.
     - Anchors right edge when docked on the right half of the screen (`dockRight`).
  3. **Tucked Edge Tab (`#tab`)**: `22 × 56` logical px at the left or right screen edge (`top = island.Top + 4`), half-rounded `14px` on the inward side (`0 14px 14px 0` left, `14px 0 0 14px` right).
     - Clicking `#tuck` collapses the panel (if open) and slides `#island` off-screen while showing `#tab`.
     - Hovering (`MouseEnter` when not fullscreen) or clicking `#tab` reveals the collapsed `64×64` island; moving the pointer away (`MouseLeave`) while in `tuckMode` (and not dragging, in voice, or pending approval) auto-retucks after `250ms`. Dragging the island clears `tuckMode`.
     - `#tab` shows a `7 × 7` red dot at `top: 5, right: 5` when muted (`.muted`), dims to `45%` opacity when a fullscreen app is active (`.dim`), and replaces its chevron with a 3-bar equalizer during `.live` and `.speak`.
  4. **Satellite Popups (`#toast` and `#peek`)**:
     - **Tucked Approval Toast (`#toast`)**: When an approval request arrives while tucked, the Island **stays tucked** and displays a `300px`-wide floating card (`border-radius: 14px`, border `1px solid rgba(255,184,107,.45)`) `8px` beside `#tab` (`left: 30px` or `right: 30px`). Includes title, operation summary, redaction warning, `.tbar` progress bar, live countdown (`Rejects automatically in X s`), `Reject` and `Approve` buttons, and an `Open Lila` link button.
     - **Reply Peek (`#peek`)**: When Lila finishes a reply while the panel is collapsed or tucked (and not fullscreen or showing an approval), displays a floating bubble (`max-width: 280px`, `border-radius: 14px`, padding `10px 12px`) beside the collapsed island (`+10px`) or `#tab` (`30px` from edge) for `6000ms`, then fades out. Clicking `#peek` untucks and expands the panel.

### 3.3 Expanded Header (`64px` Height) & `⋯` Overflow Menu
- **Avatar (`.ava`)**: `40 × 40` logical px at `left: 16, top: 12`.
  - **Fix**: Enable `ControlStyles.SupportsTransparentBackColor`, `BackColor = Color.Transparent`, and circular clipping/region so **zero gray square** appears behind the circle.
  - **Mute Badge (`.mbadge`)**: `14 × 14` red circle (`#FF5D5D`) with a `7 × 2` white horizontal bar and `2px` dark outline (`rgba(20,24,32,.9)`) at `left: 44, top: 38` (`left: 38, top: 30` when collapsed). When a voice shortcut or mic click is attempted while muted, `.mbadge` flashes (`scale(1.8)` over `500ms`) and shows `#peek` (`"Mic is off. Turn it on to talk."`).
- **Title & Authoritative Status Block (`.title`)**: at `left: 72, top: 14`.
  - Title: `"Lila"` (`15px`, `font-weight: 600`, `#FFFFFF`).
  - Status row (`11px`, `rgba(255,255,255,.62)`, gap `6px`) with `7 × 7` status dot (`.dot`):
    - Idle / Ready: `#5EE0A0` (`"Connected"`)
    - Listening (Hold): `#7C9CFF` (`"Listening: release to send"`)
    - Listening (Toggle / Continuous): `#7C9CFF` (`"Voice on: say what you need"`)
    - Thinking / Processing: `#7C9CFF` (`"Thinking…"`) + spinning conic ring around avatar
    - Speaking: `#7C9CFF` (`"Speaking…"`) + violet avatar ring/glow + animated output bars
    - Approval Needed: `#FFB86B` (`"Approval needed"`) + amber avatar ring & border
    - Hard Muted: `#FF5D5D` (`"Mic off"`)
    - Disconnected / Starting: `#FF5D5D` / `#FFB86B` with authoritative WSL/daemon status
- **5-Bar Audio Equalizer (`.bars`)**:
  - 5 vertical bars (`3px` wide, `12px` tall, `3px` gap, `border-radius: 2px`, resting `scaleY(0.25)`), positioned in the expanded header To the left of the header buttons (`top: 26px`). Animates during listening (`.live`, color `#7C9CFF`) and speaking (`.speak`, color `#B06CFF`).
- **Header Buttons (`32 × 32` circular `.ibtn`, `top: 16px`)**:
  - **Mute Button (`#mute`)**: `18 × 18` mic-with-slash icon; active state uses `rgba(255,93,93,.3)` fill and `#FF5D5D` border.
  - **Overflow Menu Button (`⋯`)**: Opens a compact glass menu containing:
    1. `Settings` (opens the in-panel Settings glass sheet)
    2. `Retry connection` (triggers `StartLilaAsync()`)
    3. `Stop Lila` (triggers `StopLilaAsync()`)
    4. `Keyboard diagnostic` (opens `KeyboardDiagnosticForm`)
  - **Tuck Button (`#tuck`)**: `right: 12px`, `16 × 16` chevron pointing toward the nearest screen edge.

### 3.4 Expanded Body Layout (`.body`, `padding: 0 14px 14px`, `gap: 10px`)

1. **Approval Card (`#ap`, when pending approval exists)**:
   - Fill `rgba(255,255,255,.12)`, border `1px solid rgba(255,184,107,.45)`, `border-radius: 12px`, `padding: 12px`.
   - **Height Fix**: Allocate at least **`200px`** for approval details (or dynamic auto-size with internal scrolling if needed) so capability, target path/locator, redacted argument summary, policy reason/risk, and status notices are never clipped to `96px`. Collapse the picker row (`0px`) when only 1 approval is pending.
   - **Countdown Progress Bar (`.tbar`) & Live Timer (`.tsec`)**: `3px` progress track (`rgba(255,255,255,.15)`) with `#FFB86B` fill bar updated every `250ms` from `RemainingSeconds`, paired with `"Rejects automatically in X s"`.
   - **Action Row**: Two equal-width (`flex: 1`, `border-radius: 8px`) buttons: `Reject` and `Approve` (`.primary` gradient `135deg, #7C9CFF, #B06CFF`), plus inline masked Owner Phrase input / voice challenge instruction (`"Or hold Right Ctrl and say 'approve' or 'reject'."`).
2. **Conversation Log (`#log`)**:
   - Rounded container (`border-radius: 12px`, `padding: 10px`, fill `rgba(0,0,0,.18)`).
   - Bubbles (`max-width: 82%`, `padding: 7px 10px`, `border-radius: 12px`, `12.5px` font):
     - Lila (`.msg.lila`): left-aligned, `rgba(255,255,255,.13)`. Starts with initial greeting `"Hi, I’m here when you need me."` when empty.
     - User (`.msg.me`): right-aligned, `linear-gradient(135deg, rgba(124,156,255,.55), rgba(176,108,255,.55))`.
3. **Composer Row (`.row`) — Separate Controls Matching HTML**:
   - Flex row (`gap: 8px`, `align-items: center`) with **three separate controls** (not one enclosing outer pill):
     1. **Message Input (`#msg`)**: separate pill (`border-radius: 18px`, `padding: 8px 12px`, fill `rgba(255,255,255,.13)`, border `1px solid rgba(255,255,255,.2)`, placeholder `"Message Lila"`).
     2. **Mic Button (`#mic`)**: separate `34 × 34` circular button (`border-radius: 50%`, `18 × 18` mic SVG, with red slash when `.muted`, and `.on` primary gradient + pulse when active). Supports **dual gesture**: pointer hold `>= 300ms` = hold-to-talk (release submits); tap `< 300ms` = toggle/continuous voice mode.
     3. **Send Button (`#send`)**: separate `34 × 34` circular `.primary` gradient button (`border-radius: 50%`, `18 × 18` up-arrow SVG).
4. **Footer Hint (`.keys`) — Below Composer Row**:
   - Placed **below** the composer row (`10.5px`, `rgba(255,255,255,.62)`, `line-height: 1.5`):
     `"Hold Right Ctrl to talk, release to send. Pause (Fn + P) keeps voice on. Voice and text may be retained."`

### 3.5 In-Panel Settings Glass Sheet
- Triggered from `⋯` → `Settings` (or tray menu `Settings`).
- Renders **inside the `380 × 560` Island panel** as a scrollable glass sheet with a `← Back` button in the sheet header (replacing the separate `520 × 610` modal `SettingsForm`).
- Preserves and restyles the existing settings (`Connection`, `Voice Shortcuts`, `Authentication` / API token in Credential Manager) without inventing new settings.

---

## 4. Ordered Implementation & Verification Plan

1. **Stage 1 — Fix Shortcut Readiness Regression (No UI Changes)**:
   - Fix `MainForm.cs:916-921` (`ApplyAvailability`) and `GlobalVoiceShortcutController` / `VoiceSessionController` interaction so cached remote `"recording"` status never cancels a local `Right Ctrl` or `Fn + P` session.
   - Add unit tests in `Lila.Desktop.Tests` and run `dotnet test`.
2. **Stage 2 — Core Control & Layout Fixes**:
   - Fix `IslandAvatarControl` transparency, circular `Region`, and `.mbadge` mute badge (with `.flash` on blocked shortcut).
   - Fix approval card layout (`>= 200px` detail height, collapse single-item picker row, add `.tbar` progress bar & `250ms` countdown timer, equal-width `Reject`/`Approve` buttons).
   - Rebuild Composer & Footer to match HTML (`#msg` separate `18px`-radius pill + `34×34` `#mic` + `34×34` `#send`, with `.keys` footer text **below** the composer row).
   - Add `⋯` overflow menu in header (`Settings`, `Retry connection`, `Stop Lila`, `Keyboard diagnostic`) and convert `SettingsForm` into an in-panel glass sheet with a `Back` button.
3. **Stage 3 — Launch Placement & Glass Telemetry**:
   - Set window placement and size before `Show` (eliminating `(0,0)` creation flash).
   - Log OS build, selected glass tier, and DWM `HRESULT`s.
4. **Stage 4 — Surface Tiers & Interactive HTML Parity**:
   - Complete Tier 1 flat translucent tint surface + state-reactive gradient border & directional `#wash`, then evaluate the Tier 2 acrylic spike.
   - Add 5-bar `.bars` equalizer (collapsed, expanded header, `#tab`), auto-retuck on `MouseLeave`, tucked `#toast` approval card, and 6-second `#peek` reply bubble.
5. **Stage 5 — Multi-DPI & Live Runtime Acceptance**:
   - Verify layout, wrapping, and scrolling at `100%`, `125%`, `150%`, `175%`, and `200%` DPI.
   - Deploy and test live against the running WSL daemon and Windows `Lila.Desktop.exe`.
