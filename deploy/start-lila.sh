#!/usr/bin/env bash
# start-lila.sh — Universal POSIX One-Command Launcher for Pure-C11 Lila
#
# Supported targets:
#   - Linux desktops / servers (x86_64, ARM64)
#   - macOS (Apple Silicon / Intel)
#   - Raspberry Pi / Orange Pi / Edge Linux SBCs
#   - WSL2 Linux side
#
# Rules:
#   - Never overwrites existing TLS certificates, API tokens, OIA profiles, or .asi models.
#   - Builds `native/lila-daemon-c11` and `native/lila-cli` automatically if missing.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
NATIVE_DIR="${SOURCE_DIR}/native"
DAEMON_BIN="${NATIVE_DIR}/lila-daemon-c11"
CLI_BIN="${NATIVE_DIR}/lila-cli"
PORT="${LILA_PORT:-8765}"
PID_FILE="${XDG_RUNTIME_DIR:-/tmp}/lila-daemon-c11.pid"
LOG_FILE="${HOME}/.local/share/lila/logs/lila-daemon-c11.log"

mkdir -p "$(dirname "${LOG_FILE}")"

echo "=== TicketLabs Lila — Cross-OS Pure-C11 Launcher ($(uname -s)/$(uname -m)) ==="

# 1. Build Pure-C11 binaries if missing (never touches source/engine/asi or models)
if [ ! -x "${DAEMON_BIN}" ] || [ ! -x "${CLI_BIN}" ]; then
    echo "[1/3] Building Pure-C11 lila-daemon-c11 and lila-cli..."
    make -C "${NATIVE_DIR}" all
else
    echo "[1/3] Pure-C11 binaries ready (${DAEMON_BIN})."
fi

# 2. Start daemon (prefer systemd user unit on Linux if installed, else portable background process)
if command -v systemctl >/dev/null 2>&1 && systemctl --user list-unit-files lila.service >/dev/null 2>&1; then
    echo "[2/3] Starting via systemd user service (lila.service)..."
    systemctl --user start lila.service
    systemctl --user is-active --quiet lila.service
else
    if [ -f "${PID_FILE}" ] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
        echo "[2/3] lila-daemon-c11 already running (PID $(cat "${PID_FILE}"))."
    else
        echo "[2/3] Starting portable lila-daemon-c11 on 127.0.0.1:${PORT}..."
        nohup "${DAEMON_BIN}" --headless --port "${PORT}" >>"${LOG_FILE}" 2>&1 &
        echo "$!" > "${PID_FILE}"
        sleep 1
        if ! kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
            echo "ERROR: lila-daemon-c11 failed to stay up. Check ${LOG_FILE}" >&2
            exit 1
        fi
    fi
fi

# 3. Ready summary
echo "[3/3] Lila Pure-C11 daemon is UP on port ${PORT}."
echo "      Interactive local CLI: ${CLI_BIN}"
echo "      Logs: ${LOG_FILE}"
