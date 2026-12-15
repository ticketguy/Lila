# Lila Background Service Operations

**Related:** [Windows Client Integration](WINDOWS_CLIENT_INTEGRATION.md) · [Owner Identity & Authentication (OIA)](OIA.md) · [Portable Voice Input Guide](voice-input/README.md)

---

## 1. Service Overview & Prerequisites

The repository provides a user `systemd` unit template at `deploy/systemd/lila.service`, Linux activation and mTLS provisioning scripts under `deploy/linux/`, and a per-user Windows setup script at `deploy/windows/Setup-Lila.ps1`.

The headless daemon (`python -m src.daemon.service --headless --port 8765`) loads one `LilaCore` instance and binds an **HTTPS (mutual TLS 1.2+) + Bearer-authenticated API** to `127.0.0.1:8765`.

### Required Configuration (`~/.config/lila/service.env`, mode `0600`)
- `LILA_API_TOKEN` — At least 32 characters (auto-generated if absent).
- `LILA_TLS_SERVER_CERT` — Server leaf certificate path (`~/.config/lila/tls/material/server.crt`).
- `LILA_TLS_SERVER_KEY` — Server private key path (`~/.config/lila/tls/material/server.key`, mode `0600`).
- `LILA_TLS_CLIENT_CA` — Client CA certificate path (`~/.config/lila/tls/material/ca.crt`).
- `LILA_TLS_ALLOWED_CLIENT_SHA256` — Comma-separated allowlist of permitted client certificate SHA-256 fingerprints.
- Optional overrides: `LILA_MODEL_PATH`, `LILA_CAPTURE_DEVICE` (e.g., `RDPSource`), `LILA_PARAKEET_BIN`, `LILA_PARAKEET_MODEL`.

If any required `LILA_TLS_*` variable or `LILA_API_TOKEN` is missing or invalid, the daemon refuses to start its API. There is no plain-HTTP fallback.

---

## 2. Provisioning, Activation & Daily Commands

### Provision mTLS + Activate from Windows (Recommended)
```powershell
powershell -ExecutionPolicy Bypass -File deploy/windows/Setup-Lila.ps1
```
This idempotent script provisions the private CA, server cert, and client cert in WSL (`deploy/linux/provision-mtls.sh`), imports the client certificate into Windows `CurrentUser\My` as non-exportable, writes the SHA-256 pins to WSL `service.env` and Windows `voice-input.env`, and activates `lila.service`.

### Manage the User Service in WSL
```bash
bash deploy/linux/activate-voice-input.sh
systemctl --user status lila.service
journalctl --user -u lila.service -f
systemctl --user restart lila.service
systemctl --user stop lila.service

# Deactivate (removes only an unmodified unit file; preserves credentials, models, and logs)
bash deploy/linux/activate-voice-input.sh --deactivate
```

### Enroll the Local OIA Owner Profile (Interactive WSL Terminal Required)
```bash
/home/ticket/workspaces/lila/environment/.venv/bin/python -m src.oia.cli status
/home/ticket/workspaces/lila/environment/.venv/bin/python -m src.oia.cli enroll
```

---

## 3. WSL Lifecycle & Windows Supervision

While `Lila.Desktop.exe` runs on Windows, `WslLifecycleSupervisor` and `ManagedWslKeepAlive`:
1. Ensure the configured WSL distribution (`Ubuntu-24.04`) is running.
2. Maintain one tracked `wsl.exe` child process waiting on stdin (`/bin/sh -c 'IFS= read -r _ || :'`), because `systemd` user units alone do not prevent WSL from auto-terminating when idle.
3. Start/verify `lila.service` via `systemctl --user` and poll `GET https://127.0.0.1:8765/health` over mTLS.
4. On explicit **Exit** from the tray menu, cancel active voice capture, stop `lila.service`, and close the keepalive helper.

---

## 4. Authenticated HTTPS API Summary (`https://127.0.0.1:8765`)

Every request requires a valid client TLS certificate matching `LILA_TLS_ALLOWED_CLIENT_SHA256` AND `Authorization: Bearer <LILA_API_TOKEN>`. JSON `POST` bodies require `Content-Length` (`<= 1,000,000` bytes, no chunked framing) and `Content-Type: application/json; charset=utf-8`.

| Method & Path | Request Body | Purpose |
|---|---|---|
| `GET /health` or `GET /status` | — | Returns daemon status, `ready`, `voice_ready`, and model name. |
| `POST /chat` | `{"text":"..."}` | Runs `LilaCore.think(text)` and returns response, tool results, and any `pending_approvals`. |
| `GET /voice/status` | — | Returns `vTalks` session state (`idle`, `recording`, `transcribing`, `cancelling`, `completed`, `cancelled`, `failed`, `timed_out`). |
| `POST /voice/start` | `{}` | Starts bounded microphone capture and returns `session_id` (`409` if busy). |
| `POST /voice/stop` | `{"session_id":"..."}` | Stops capture, runs Parakeet ASR, saves `.transcript.txt`, and routes unmodified text to `LilaCore.think()`. |
| `POST /voice/cancel` | `{"session_id":"..."}` | Cancels capture/transcription without delivering text to `LilaCore`. |
| `GET /approvals` | — | Lists active pending Harness approval requests with redacted arguments. |
| `GET /approvals/{id}` | — | Returns detailed pending or terminal approval view (`approval_ready`, `voice_challenge_code`, `remaining_seconds`). |
| `GET /approvals/{id}/status` | — | Read-only status poll for an approval invocation. |
| `POST /approvals/{id}/decision` | `{challenge_id, key_id, operation_digest, decision, proof}` | Low-level Step 4 HMAC proof submission route (`403` if `proof` omitted). |
| `GET /owner/authentication/status` | — | Reports OIA owner profile enrollment and provider availability. |
| `POST /owner/approvals/{id}/decision` | `{"phrase":"...", "decision":"approve\|reject"}` | Authenticates typed Owner Phrase via OIA, generates Step 4 HMAC proof in-process, and executes Steps 5–6 continuation. |
| `POST /owner/approvals/{id}/voice/start` | `{"challenge_id":"..."}` | Starts a private zero-persistence `vTalks` recording bound to the approval challenge (`503` while `spoken_owner_phrase_live_verified=False`). |
| `POST /owner/approvals/{id}/voice/stop` & `/cancel` | `{"session_id":"...", "challenge_id":"..."}` | Stops/cancels private OIA recording; `/stop` transcribes privately and verifies spoken phrase + decision + 6-digit code. |
