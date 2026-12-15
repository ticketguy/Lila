# Windows Desktop Client Integration (`Lila Island`)

**Complete UI/UX & Infrastructure Specification:** [LILA_ISLAND_SPEC.md](LILA_ISLAND_SPEC.md)  
**Service & mTLS Operations:** [LILA_SERVICE_OPERATIONS.md](LILA_SERVICE_OPERATIONS.md) · [OIA.md](OIA.md)  
**Portable Voice Setup Guide:** [voice-input/README.md](voice-input/README.md)

---

## 1. Architecture & Responsibilities

The `.NET 10` Windows desktop application lives in `windows/` (`Lila.Desktop`, `Lila.Desktop.Core`, `Lila.Desktop.Tests`).
- **Windows owns:** The translucent floating `Lila Island` desktop UI, global Raw Input keyboard shortcuts, Windows Credential Manager token storage, `CurrentUser\My` client TLS certificate selection, and WSL keepalive/service supervision.
- **WSL owns:** `LilaCore` model inference, `vTalks` (`parecord` microphone capture + `parakeet-cli` CPU transcription), `OIA` credential verification, and `HarnessExecutor` authorization/execution.

---

## 2. Startup, WSL Supervision & Mutual TLS Connection

1. **Single-Instance & Optional Run Key:**
   - `SingleInstanceGuard` holds a per-user global mutex (`Global\LilaDesktop.VoiceInput.<SID>`).
   - Windows sign-in autostart (`HKCU\Software\Microsoft\Windows\CurrentVersion\Run`) is off by default and toggled only by user choice in Settings (`--startup` launches hidden to tray).
2. **WSL Lifecycle Supervision (`WslLifecycleSupervisor` + `ManagedWslKeepAlive`):**
   - Checks `wsl.exe --list --running --quiet` for `Ubuntu-24.04` (starting it if stopped).
   - Spawns one tracked `wsl.exe` child waiting on stdin to keep the WSL VM alive while the client is running.
   - Starts/verifies `lila.service` via `systemctl --user` and polls `GET https://127.0.0.1:8765/health`.
3. **Mandatory Mutual TLS + Bearer Authentication (`LilaMutualTlsHandler` & `LilaApiClient`):**
   - Loads the non-exportable client certificate matching `LILA_TLS_CLIENT_CERT_SHA256` from `CurrentUser\My`.
   - Verifies the daemon's server leaf certificate against `LILA_TLS_SERVER_CERT_SHA256` in constant time (`CryptographicOperations.FixedTimeEquals`).
   - Attaches `Authorization: Bearer <token>` from Windows Credential Manager (`LilaDesktop/ApiToken`), disables redirects/cookies, and rejects oversized responses.

---

## 3. Global Keyboard Shortcuts & Voice Session Flow

- **Raw Input (`RawKeyboardListener`):** Uses `RIDEV_INPUTSINK | RIDEV_DEVICENOTIFY` on a hidden message window so shortcuts work in the background without swallowing keys.
- **Default Bindings (`ShortcutBinding` & `GlobalVoiceShortcutController`):**
  - **Right Ctrl (`0xA3`):** Hold-to-talk with a `180ms` arming delay (`100–600ms` configurable). Any non-modifier key-down during arming cancels activation so `Ctrl+C/V/S` work normally. Matching device/scan-code key-up stops and submits; includes a `115s` client safety watchdog.
  - **Pause / ThinkPad Fn + P (`0x13`):** Toggle-to-talk (`220ms` debounce). First press starts capture; key-up is ignored; next press stops and submits.
  - **Escape (`0x1B`):** Cancels active arming, capture, or transcription (`POST /voice/cancel`) without submitting to `LilaCore`.
- **Known Priority 1 Regression (`MainForm.cs:916-921`):**
  - Currently, `MainForm.ApplyAvailability()` calls `_shortcuts.SetReady(ready && !RemoteVoiceSessionIsActive())` (omitting `|| localActive`), which triggers `_voice.OnServiceUnavailable()` → `CancelActive()` when `_remoteVoiceStatus` caches `"recording"`. Fixing this regression (with zero UI changes) is **Task 1** in [LILA_ISLAND_SPEC.md](LILA_ISLAND_SPEC.md).

---

## 4. Build & Test Commands (Windows `.NET 10`)

```powershell
# Run all 66 unit tests (2 live mTLS tests are skipped unless explicitly enabled)
dotnet test windows/Lila.Desktop.Tests/Lila.Desktop.Tests.csproj

# Build and install/update the per-user Windows app + WSL mTLS/service setup
powershell -ExecutionPolicy Bypass -File deploy/windows/Setup-Lila.ps1
```
