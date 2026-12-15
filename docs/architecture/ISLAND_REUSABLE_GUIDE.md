# Lila Island & Lila Screen — Reusable Architecture & Lila Integration Guide

Lila Island (`Lila.Desktop.Core.Island` + `Lila.Desktop.Island`) is structured so the **Island UI, Screen Overlay, and Drawer** can be packaged and reused as a standalone Windows desktop module (e.g., in its own Git repository or inside an `.asi` bundle) while remaining cleanly wired to Lila's WSL daemon, `vTalks`, and `Harness`.

---

## 1. Standalone Package Boundaries

| Layer | Location | Dependencies | Reusable Standalone? |
|---|---|---|---|
| **Island Core Models & State** | `windows/Lila.Desktop.Core/Island/` (`IslandPlacement.cs`, `LilaScreenModels.cs`) | Pure `.NET 10` (no WinForms, no WSL, no Harness) | **Yes** — drop into any `.NET 10` project |
| **Island WinForms Surfaces** | `windows/Lila.Desktop/Island/` (`IslandAvatarControl`, `IslandIconButton`, `IslandEqualizerControl`, `IslandNativeWindow`, `IslandBackdropForm`, `LilaScreenOverlayForm`, `LilaWorkDrawerForm`, `ScreenHighlightOverlayForm`) | `.NET 10 WinForms` + `Lila.Desktop.Core.Island` | **Yes** — driven purely by `LilaScreenStore`, `IslandVisualState`, and events |
| **Lila Host Shell** | `windows/Lila.Desktop/MainForm.cs`, `Settings/`, `Keyboard/`, `Wsl/` | `LilaApiClient`, `WslLifecycleSupervisor`, `GlobalVoiceShortcutController` | Lila-specific host wiring |

### Reusing Lila Screen in Any Host App
1. Instantiate `var store = new LilaScreenStore();`
2. Create `var overlay = new LilaScreenOverlayForm(store);` and `var drawer = new LilaWorkDrawerForm(store);`
3. Wire events:
   - `overlay.PillClicked += () => drawer.OpenForItem(null, currentScreen);`
   - `overlay.CardClicked += id => drawer.OpenForItem(id, currentScreen);`
4. Push authoritative updates from your host:
   - `overlay.UpdateVoiceState(state, title, subtitle, voiceActive);`
   - `overlay.PushCaption(speaker, text, isFinal);`
   - `store.Upsert(new ScreenItem { Kind = ..., Title = ..., Summary = ..., IsPrivate = ... });`
   - `store.SetScreenSharing(true);` / `store.SetCaptionsEnabled(false);`

**Design guarantees enforced by `LilaScreenStore` & `LilaScreenOverlayForm`:**
- **Plain-text only:** Untrusted summaries, sources, and tool outputs are rendered with `TextRenderer`, never HTML/markup.
- **Click-through captions:** `WM_NCHITTEST` returns `HTTRANSPARENT` for empty space and captions, and `HTCLIENT` only for the pill and stacked cards (`max 3` visible; older items stay in the drawer).
- **Upstream sensitivity marker:** `ScreenItem.IsPrivate` must be set by the caller/backend; the UI never guesses privacy.
- **No autoplay & zero idle timers:** Video cards show poster + duration only; when idle with zero active cards, the overlay hides with all animation timers stopped.

---

## 2. How Lila Wires the Island

In `windows/Lila.Desktop/MainForm.cs`:
- **Voice & Status (`RefreshVoiceIndicator`):** Maps `VoiceInteractionSnapshot` and `LilaHealth` to `IslandVisualState` and updates `_screenOverlay.UpdateVoiceState(...)`.
- **Conversation & Captions (`AppendConversation`):** Forwards `"You"` and `"Lila"` turns to `_screenOverlay.PushCaption(...)` unless suppressed or disabled via `Live captions` in the `⋯` menu.
- **Harness Tool Results (`AppendToolResults`):** Converts `ToolResultView` into typed `ScreenItemKind.Task` cards, stopping at `ScreenTaskStage.CompletedNotVerified` (`"Completed, not yet verified"`) unless `VerificationStatus == "verified"` (`ScreenTaskStage.Verified`).
- **Fullscreen Detection (`CheckFullscreenState`):** Calls `_screenOverlay.SetFullscreenSuppressed(fullscreen)` so captions are suppressed over fullscreen apps.
- **Screen Highlight & Commentor (`StartScreenHighlightFlowAsync`):** Captures a transient in-memory `TransientScreenHighlight` (zeroed via `CryptographicOperations.ZeroMemory` on discard/send).

---

## 3. Packaging Standalone or for `.asi`

Use `deploy/windows/Package-LilaIsland.ps1`:

```powershell
# Self-contained folder + zip (win-x64)
powershell -NoProfile -ExecutionPolicy Bypass -File .\deploy\windows\Package-LilaIsland.ps1

# Single-file executable + zip
powershell -NoProfile -ExecutionPolicy Bypass -File .\deploy\windows\Package-LilaIsland.ps1 -SingleFile
```

Outputs `dist/LilaIsland-win-x64/` and `dist/LilaIsland-win-x64.zip`.
