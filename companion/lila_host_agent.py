#!/usr/bin/env python3
"""
lila_host_agent.py — Portable macOS & Linux Host Bridge for Lila

Subscribes to https://127.0.0.1:8765/events?since=<cursor> over mTLS
(zero external dependencies) and executes `host_open`, `host_control`,
and `os_act` natively on macOS (Darwin) and Linux.
"""

import json
import os
import platform
import ssl
import subprocess
import sys
import time
import urllib.request


def load_env(path: str) -> dict:
    env = {}
    if not os.path.isfile(path):
        return env
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def run_cmd(argv: list) -> None:
    try:
        subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as exc:
        print(f"[lila-host-agent] cmd error {argv}: {exc}", file=sys.stderr)


def handle_host_open(sys_name: str, target: str) -> None:
    if not target:
        return
    if sys_name == "Darwin":
        run_cmd(["open", target])
    else:
        run_cmd(["xdg-open", target])


def handle_host_control(sys_name: str, action: str, val: str) -> None:
    if sys_name == "Darwin":
        if action == "volume_set":
            pct = max(0, min(100, int(val or 50)))
            run_cmd(["osascript", "-e", f"set volume output volume {pct}"])
        elif action == "volume_up":
            run_cmd(["osascript", "-e", "set volume output volume ((output volume of (get volume settings)) + 10)"])
        elif action == "volume_down":
            run_cmd(["osascript", "-e", "set volume output volume ((output volume of (get volume settings)) - 10)"])
        elif action == "volume_mute":
            run_cmd(["osascript", "-e", "set volume output muted true"])
        elif action == "media_next":
            run_cmd(["osascript", "-e", 'tell application "Spotify" to next track'])
        elif action == "media_prev":
            run_cmd(["osascript", "-e", 'tell application "Spotify" to previous track'])
        elif action == "media_play_pause":
            run_cmd(["osascript", "-e", 'tell application "Spotify" to playpause'])
        elif action == "brightness_up":
            run_cmd(["osascript", "-e", 'tell application "System Events" to key code 144'])
        elif action == "brightness_down":
            run_cmd(["osascript", "-e", 'tell application "System Events" to key code 145'])
        elif action == "focus_window" and val:
            safe = val.replace('"', "")
            run_cmd(["osascript", "-e", f'tell application "{safe}" to activate'])
        elif action == "minimize_window":
            run_cmd(["osascript", "-e", 'tell application "System Events" to keystroke "m" using command down'])
        elif action == "close_window":
            run_cmd(["osascript", "-e", 'tell application "System Events" to keystroke "w" using command down'])
        elif action == "swap_window":
            run_cmd(["osascript", "-e", 'tell application "System Events" to key code 48 using command down'])
        elif action == "list_windows":
            try:
                out = subprocess.check_output(
                    ["osascript", "-e", 'tell application "System Events" to get name of every process whose visible is true'],
                    text=True, timeout=2
                ).strip()
                return True, out
            except Exception as exc:
                return False, str(exc)
    else:
        if action == "volume_set":
            pct = max(0, min(100, int(val or 50)))
            run_cmd(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{pct}%"])
        elif action == "volume_up":
            run_cmd(["pactl", "set-sink-volume", "@DEFAULT_SINK@", "+10%"])
        elif action == "volume_down":
            run_cmd(["pactl", "set-sink-volume", "@DEFAULT_SINK@", "-10%"])
        elif action == "volume_mute":
            run_cmd(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "toggle"])
        elif action == "media_next":
            run_cmd(["playerctl", "next"])
        elif action == "media_prev":
            run_cmd(["playerctl", "previous"])
        elif action == "media_play_pause":
            run_cmd(["playerctl", "play-pause"])
        elif action == "brightness_set":
            pct = max(10, min(100, int(val or 60)))
            run_cmd(["brightnessctl", "set", f"{pct}%"])
        elif action == "brightness_up":
            run_cmd(["brightnessctl", "set", "+15%"])
        elif action == "brightness_down":
            run_cmd(["brightnessctl", "set", "15%-"])
        elif action == "focus_window" and val:
            run_cmd(["wmctrl", "-a", val])
        elif action == "minimize_window":
            run_cmd(["xdotool", "getactivewindow", "windowminimize"])
        elif action == "maximize_window":
            run_cmd(["wmctrl", "-r", val or ":ACTIVE:", "-b", "add,maximized_vert,maximized_horz"])
        elif action == "close_window":
            run_cmd(["wmctrl", "-c", val] if val else ["wmctrl", "-c", ":ACTIVE:"])
        elif action == "swap_window":
            run_cmd(["xdotool", "key", "alt+Tab"])
        elif action == "list_windows":
            try:
                out = subprocess.check_output(["wmctrl", "-l"], text=True, timeout=2).strip()
                return True, " | ".join(out.splitlines()[:10])
            except Exception as exc:
                return False, str(exc)
    return True, f"executed:{action}"


def handle_os_act(sys_name: str, action: str, detail: str) -> None:
    parts = (detail or "").split(",", 2)
    x = parts[0] if len(parts) > 0 and parts[0].lstrip("-").isdigit() else "0"
    y = parts[1] if len(parts) > 1 and parts[1].lstrip("-").isdigit() else "0"
    txt = parts[2] if len(parts) > 2 else detail
    if sys_name != "Darwin":
        if action == "click":
            run_cmd(["xdotool", "mousemove", x, y, "click", "1"])
        elif action == "move":
            run_cmd(["xdotool", "mousemove", x, y])
        elif action == "type" and txt:
            run_cmd(["xdotool", "type", "--delay", "10", txt])
        elif action == "key" and txt:
            run_cmd(["xdotool", "key", txt.replace(",", "+")])


def main() -> int:
    sys_name = platform.system()
    cfg_dir = os.path.expanduser("~/.config/lila")
    env = load_env(os.path.join(cfg_dir, "service.env"))
    token = os.environ.get("LILA_API_TOKEN") or env.get("LILA_API_TOKEN", "")
    port = os.environ.get("LILA_PORT", "8765")
    tls_dir = os.path.join(cfg_dir, "tls", "material")

    ctx = ssl.create_default_context(cafile=os.path.join(tls_dir, "ca.pem"))
    ctx.load_cert_chain(
        certfile=os.path.join(tls_dir, "client.pem"),
        keyfile=os.path.join(tls_dir, "client.key"),
    )

    cursor = 0
    print(f"[lila-host-agent] active on {sys_name} -> https://127.0.0.1:{port}/events")
    while True:
        try:
            url = f"https://127.0.0.1:{port}/events?since={cursor}"
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
            with urllib.request.urlopen(req, context=ctx, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            cursor = int(data.get("next_cursor", cursor))
            for ev in data.get("events", []):
                seq = int(ev.get("seq", 0))
                kind = ev.get("kind", "")
                title = ev.get("title", "")
                detail = ev.get("detail", "")
                ack_ok, ack_ev = True, ""
                if kind == "host_open":
                    handle_host_open(sys_name, detail)
                    ack_ev = f"opened:{detail}"
                elif kind == "host_control":
                    res = handle_host_control(sys_name, title, detail)
                    if isinstance(res, tuple):
                        ack_ok, ack_ev = res
                    else:
                        ack_ev = f"executed:{title}"
                elif kind == "os_act":
                    handle_os_act(sys_name, title, detail)
                    ack_ev = f"os_act:{title}"
                elif kind == "host_skill_exec" and detail:
                    spath, _, sargs = detail.partition("|")
                    interp = "/bin/sh" if title == "sh" else "python3"
                    cmd = [interp, spath] + ([sargs] if sargs else [])
                    run_cmd(cmd)
                if seq and kind in ("host_open", "host_control", "os_act"):
                    try:
                        ab = json.dumps({"seq": seq, "ok": ack_ok, "evidence": ack_ev}).encode("utf-8")
                        areq = urllib.request.Request(
                            f"https://127.0.0.1:{port}/events/ack",
                            data=ab,
                            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                        )
                        urllib.request.urlopen(areq, context=ctx, timeout=2).close()
                    except Exception:
                        pass
        except KeyboardInterrupt:
            return 0
        except Exception:
            pass
        time.sleep(0.5)


if __name__ == "__main__":
    raise SystemExit(main())
