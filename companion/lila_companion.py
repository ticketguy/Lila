#!/usr/bin/env python3
"""
lila_companion.py — Zero-Dependency Companion Node for LilaHub

Runs on Android (Termux), Raspberry Pi, Linux, or Windows using only Python's
standard library. Supports:
  1. Close (No-Internet LAN) HTTP /cmd server (ping, status, battery, notify, open)
  2. Far (Internet) polling against your own Pure-C11 `lila-relay` server
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer


def handle_action(node_id: str, action: str, params: dict) -> dict:
    if action == "ping":
        return {"ok": True, "node_id": node_id, "pong": True, "ts": int(time.time())}
    if action == "status":
        return {
            "ok": True,
            "node_id": node_id,
            "system": platform.system(),
            "machine": platform.machine(),
            "hostname": platform.node(),
            "uptime_s": int(time.monotonic()),
        }
    if action == "battery":
        if shutil.which("termux-battery-status"):
            try:
                out = subprocess.check_output(["termux-battery-status"], timeout=3, text=True)
                return {"ok": True, "battery": json.loads(out)}
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
        return {"ok": True, "battery": "not_termux_or_ac"}
    if action == "notify":
        msg = str(params.get("message", "Hello from Lila"))
        if shutil.which("termux-notification"):
            subprocess.Popen(["termux-notification", "-t", "Lila", "-c", msg])
            return {"ok": True, "notified": True}
        print(f"[Lila Notify] {msg}", flush=True)
        return {"ok": True, "notified": True, "fallback": "stdout"}
    if action == "open":
        url = str(params.get("target", ""))
        if url.startswith(("http://", "https://")) and shutil.which("termux-open-url"):
            subprocess.Popen(["termux-open-url", url])
            return {"ok": True, "opened": url}
        return {"ok": False, "error": "unsupported_open_target"}
    return {"ok": False, "error": f"unknown_action:{action}"}


def start_lan_server(node_id: str, host: str, port: int, auth_token: str) -> HTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            if auth_token:
                if self.headers.get("Authorization") != f"Bearer {auth_token}":
                    self.send_response(401)
                    self.end_headers()
                    self.wfile.write(b'{"error":"unauthorized"}')
                    return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(min(length, 65536)).decode("utf-8", errors="replace")
            try:
                body = json.loads(raw) if raw.strip() else {}
            except Exception:
                body = {}
            res = handle_action(node_id, str(body.get("action", "status")), body.get("params") or {})
            payload = json.dumps(res).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = HTTPServer((host, port), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv


def relay_poll_loop(node_id: str, relay_url: str, relay_token: str, stop_ev: threading.Event):
    headers = {"Content-Type": "application/json"}
    if relay_token:
        headers["Authorization"] = f"Bearer {relay_token}"
    base = relay_url.rstrip("/")
    while not stop_ev.is_set():
        try:
            req = urllib.request.Request(f"{base}/relay/poll/{node_id}", headers=headers, method="GET")
            with urllib.request.urlopen(req, timeout=10) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    res = handle_action(node_id, str(data.get("action", "status")), data.get("params") or {})
                    rreq = urllib.request.Request(
                        f"{base}/relay/reply/{node_id}",
                        data=json.dumps(res).encode("utf-8"),
                        headers=headers,
                        method="POST",
                    )
                    urllib.request.urlopen(rreq, timeout=5).close()
        except Exception:
            pass
        stop_ev.wait(1.0)


def main():
    ap = argparse.ArgumentParser(description="LilaHub Zero-Dep Companion Node")
    ap.add_argument("--node-id", default=os.environ.get("LILA_NODE_ID", "phone-1"))
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--auth-token", default=os.environ.get("LILA_NODE_TOKEN", ""))
    ap.add_argument("--relay-url", default=os.environ.get("LILA_RELAY_URL", ""))
    ap.add_argument("--relay-token", default=os.environ.get("LILA_RELAY_TOKEN", ""))
    args = ap.parse_args()

    srv = start_lan_server(args.node_id, args.host, args.port, args.auth_token)
    print(f"[lila-companion] node={args.node_id} LAN=http://{args.host}:{args.port}/cmd", flush=True)

    stop_ev = threading.Event()
    if args.relay_url:
        threading.Thread(
            target=relay_poll_loop,
            args=(args.node_id, args.relay_url, args.relay_token, stop_ev),
            daemon=True,
        ).start()
        print(f"[lila-companion] Far relay polling active -> {args.relay_url}", flush=True)

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        stop_ev.set()
        srv.shutdown()


if __name__ == "__main__":
    main()
