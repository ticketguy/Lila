#!/usr/bin/env python3
"""
lila_host_agent.py — Portable macOS & Linux Host Bridge for Lila (Blue Knight v2.10.0)

Subscribes to https://127.0.0.1:8765/events/stream?since=<cursor> (SSE with
automatic fallback to /events?since=<cursor> polling) over mTLS
(zero external dependencies) and executes `host_open`, `host_control`,
`ui_tree`, and `os_act` natively on macOS (Darwin) and Linux.
"""

VERSION = "2.10.0"

import json
import os
import platform
import ssl
import subprocess
import sys
import time
import urllib.error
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


def handle_os_act(sys_name: str, action: str, detail: str) -> tuple:
    parts = (detail or "").split(",", 2)
    x = parts[0] if len(parts) > 0 and parts[0].lstrip("-").isdigit() else "0"
    y = parts[1] if len(parts) > 1 and parts[1].lstrip("-").isdigit() else "0"
    txt = parts[2] if len(parts) > 2 else detail
    if sys_name == "Darwin":
        if action == "type" and txt:
            safe = txt.replace("\\", "\\\\").replace('"', '\\"')
            run_cmd(["osascript", "-e", f'tell application "System Events" to keystroke "{safe}"'])
            return True, f"typed:{len(txt)}"
        elif action == "key" and txt:
            safe = txt.replace('"', "")
            run_cmd(["osascript", "-e", f'tell application "System Events" to keystroke "{safe}"'])
            return True, f"key:{txt}"
        elif action == "clipboard_set":
            subprocess.run(["pbcopy"], input=txt.encode("utf-8"), timeout=2)
            return True, f"clipboard_set:{len(txt)}"
        elif action == "clipboard_get":
            out = subprocess.check_output(["pbpaste"], text=True, timeout=2)
            return True, out[:450]
        return False, f"unsupported_darwin_os_act:{action}"
    else:
        if action == "click":
            run_cmd(["xdotool", "mousemove", x, y, "click", "1"])
        elif action == "double_click":
            run_cmd(["xdotool", "mousemove", x, y, "click", "--repeat", "2", "1"])
        elif action == "right_click":
            run_cmd(["xdotool", "mousemove", x, y, "click", "3"])
        elif action == "move":
            run_cmd(["xdotool", "mousemove", x, y])
        elif action == "drag":
            p2 = txt.split(",", 1)
            x2 = p2[0].strip() if len(p2) > 0 and p2[0].strip().lstrip("-").isdigit() else x
            y2 = p2[1].strip() if len(p2) > 1 and p2[1].strip().lstrip("-").isdigit() else y
            run_cmd(["xdotool", "mousemove", x, y, "mousedown", "1", "mousemove", x2, y2, "mouseup", "1"])
        elif action == "scroll":
            amt = int(y) if y.lstrip("-").isdigit() else -120
            btn = "4" if amt > 0 else "5"
            clicks = str(max(1, min(10, abs(amt) // 120 or 1)))
            run_cmd(["xdotool", "click", "--repeat", clicks, btn])
        elif action == "type" and txt:
            run_cmd(["xdotool", "type", "--delay", "10", txt])
        elif action == "key" and txt:
            run_cmd(["xdotool", "key", txt.replace(",", "+")])
        elif action == "clipboard_set":
            subprocess.run(["xclip", "-selection", "clipboard"], input=txt.encode("utf-8"), timeout=2)
            return True, f"clipboard_set:{len(txt)}"
        elif action == "clipboard_get":
            out = subprocess.check_output(["xclip", "-selection", "clipboard", "-o"], text=True, timeout=2)
            return True, out[:450]
        else:
            return False, f"unsupported_linux_os_act:{action}"
    return True, f"os_act:{action}"


def handle_ui_tree(sys_name: str, target: str) -> dict:
    elements = []
    win_title = target or "foreground"
    try:
        if sys_name == "Darwin":
            script = (
                'tell application "System Events" to tell (first process whose frontmost is true) '
                'to get {name, role, position, size} of every UI element of front window'
            )
            out = subprocess.check_output(["osascript", "-e", script], text=True, timeout=2.5).strip()
            elements.append({"role": "Window", "name": out[:200], "x": 0, "y": 0, "w": 0, "h": 0})
        else:
            win_title = subprocess.check_output(
                ["xdotool", "getactivewindow", "getwindowname"], text=True, timeout=1.5
            ).strip()
            geom = subprocess.check_output(
                ["xdotool", "getactivewindow", "getwindowgeometry", "--shell"], text=True, timeout=1.5
            )
            gmap = dict(line.split("=", 1) for line in geom.splitlines() if "=" in line)
            elements.append({
                "role": "Window",
                "name": win_title[:120],
                "x": int(gmap.get("X", 0)),
                "y": int(gmap.get("Y", 0)),
                "w": int(gmap.get("WIDTH", 0)),
                "h": int(gmap.get("HEIGHT", 0)),
            })
    except Exception as exc:
        return {"window": win_title, "elements": elements, "evidence": f"ui_tree_err:{exc}"}
    return {"window": win_title, "elements": elements[:45], "evidence": f"ui_tree:{len(elements)} elements"}


def dispatch_events(sys_name: str, port: str, token: str, ctx: ssl.SSLContext, data: dict, cursor: int) -> int:
    cursor = int(data.get("next_cursor", cursor))
    for ev in data.get("events", []):
        seq = int(ev.get("seq", 0))
        if seq > cursor:
            cursor = seq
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
            ack_ok, ack_ev = handle_os_act(sys_name, title, detail)
        elif kind == "ui_tree":
            tree_payload = handle_ui_tree(sys_name, title)
            tree_payload["seq"] = seq
            try:
                tb = json.dumps(tree_payload).encode("utf-8")[:8000]
                treq = urllib.request.Request(
                    f"https://127.0.0.1:{port}/ui/tree",
                    data=tb,
                    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                )
                urllib.request.urlopen(treq, context=ctx, timeout=3).close()
            except Exception:
                pass
            continue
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
    return cursor


def poll_events_once(sys_name: str, port: str, token: str, ctx: ssl.SSLContext, cursor: int) -> int:
    url = f"https://127.0.0.1:{port}/events?since={cursor}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, context=ctx, timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return dispatch_events(sys_name, port, token, ctx, data, cursor)


def stream_events(sys_name: str, port: str, token: str, ctx: ssl.SSLContext, cursor: int) -> tuple:
    """Connect to SSE /events/stream?since=<cursor>. Returns (cursor, non_200)."""
    url = f"https://127.0.0.1:{port}/events/stream?since={cursor}"
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {token}", "Accept": "text/event-stream"},
    )
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=60) as resp:
            if getattr(resp, "status", 200) != 200:
                return cursor, True
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line.startswith("data:"):
                    continue
                payload_str = line[5:].strip()
                if not payload_str.startswith("{"):
                    continue
                data = json.loads(payload_str)
                if "events" not in data and "seq" in data:
                    data = {"next_cursor": data.get("seq", cursor), "events": [data]}
                cursor = dispatch_events(sys_name, port, token, ctx, data, cursor)
    except urllib.error.HTTPError:
        return cursor, True
    except Exception:
        pass
    return cursor, False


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
    print(f"[lila-host-agent] v{VERSION} active on {sys_name} -> https://127.0.0.1:{port}/events/stream")
    while True:
        try:
            cursor, non_200 = stream_events(sys_name, port, token, ctx, cursor)
            # Automatic fallback to /events polling on non-200 or disconnect
            cursor = poll_events_once(sys_name, port, token, ctx, cursor)
            if non_200:
                for _ in range(20):
                    time.sleep(0.5)
                    cursor = poll_events_once(sys_name, port, token, ctx, cursor)
        except KeyboardInterrupt:
            return 0
        except Exception:
            pass
        time.sleep(0.5)


if __name__ == "__main__":
    raise SystemExit(main())
