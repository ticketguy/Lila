#!/usr/bin/env python3
"""
End-to-end live integration test:
  asi-control-host (--format outerflow, Unix sockets)
    <-> Outerflow bridge/outerflow-connect.mjs (WebSocket /telemetry + /control + HTTP /health)
"""
import base64
import json
import os
import socket
import struct
import subprocess
import tempfile
import time
import urllib.request

HOST_BIN = os.path.abspath("build/asi-control-host")
MODEL_ROOT = os.path.abspath("../models")
MODEL_08B = os.path.join(MODEL_ROOT, "qwen35_08b_v27_vm.asi")
BRIDGE_JS = "/home/ticket/workspaces/outerflow/source/bridge/outerflow-connect.mjs"
NODE_BIN = "/home/ticket/.nvm/versions/node/v26.13.1/bin/node"


class MiniWsClient:
    def __init__(self, host, port, path):
        self.sock = socket.create_connection((host, port), timeout=5.0)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(1024)
            assert chunk, "EOF during WS upgrade"
            buf += chunk
        assert b"101 Switching Protocols" in buf
        self.rx = buf.split(b"\r\n\r\n", 1)[1]
        self.sock.settimeout(3.0)

    def send_text(self, text):
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        n = len(payload)
        if n < 126:
            hdr = struct.pack("!BB", 0x81, 0x80 | n)
        elif n < 65536:
            hdr = struct.pack("!BBH", 0x81, 0x80 | 126, n)
        else:
            hdr = struct.pack("!BBQ", 0x81, 0x80 | 127, n)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(hdr + mask + masked)

    def recv_text(self, timeout=3.0):
        self.sock.settimeout(timeout)
        while True:
            if len(self.rx) >= 2:
                b1 = self.rx[1] & 0x7F
                off = 2
                if b1 == 126:
                    if len(self.rx) >= 4:
                        plen = struct.unpack("!H", self.rx[2:4])[0]
                        off = 4
                    else:
                        plen = None
                elif b1 == 127:
                    if len(self.rx) >= 10:
                        plen = struct.unpack("!Q", self.rx[2:10])[0]
                        off = 10
                    else:
                        plen = None
                else:
                    plen = b1
                if plen is not None and len(self.rx) >= off + plen:
                    data = self.rx[off : off + plen]
                    self.rx = self.rx[off + plen :]
                    return data.decode("utf-8", errors="replace")
            chunk = self.sock.recv(8192)
            if not chunk:
                return None
            self.rx += chunk

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass


def main():
    port = 18787
    with tempfile.TemporaryDirectory() as td:
        csock = os.path.join(td, "asi_ctrl.sock")
        tsock = os.path.join(td, "asi_tel.sock")

        host = subprocess.Popen(
            [
                HOST_BIN,
                "--control-sock", csock,
                "--telemetry-sock", tsock,
                "--format", "outerflow",
                "--level", "DETAILED",
                "--model-root", MODEL_ROOT,
                "--preload-model", MODEL_08B,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        bridge = None
        try:
            for _ in range(100):
                if os.path.exists(csock) and os.path.exists(tsock):
                    break
                time.sleep(0.05)
            assert os.path.exists(csock) and os.path.exists(tsock), "ASI sockets did not appear"

            bridge = subprocess.Popen(
                [
                    NODE_BIN,
                    BRIDGE_JS,
                    "--port", str(port),
                    "--host", "127.0.0.1",
                    "--telemetry-socket", tsock,
                    "--control-socket", csock,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

            # Wait for /health
            health = None
            for _ in range(50):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as r:
                        health = json.loads(r.read().decode("utf-8"))
                        break
                except Exception:
                    time.sleep(0.08)
            assert health and health["ok"], f"Bridge health check failed: {health}"
            print(f"Bridge /health OK: {health}")

            ws_tel = MiniWsClient("127.0.0.1", port, "/telemetry")
            ws_ctrl = MiniWsClient("127.0.0.1", port, "/control")

            # Send Outerflow's exact handshake command
            ws_ctrl.send_text(json.dumps({
                "type": "control",
                "schema": "outerflow.ctrl.v1",
                "request_id": "req-hs-1",
                "cmd": "handshake",
                "args": {},
            }) + "\n")

            got_hs = False
            got_hs_resp = False
            deadline = time.time() + 5.0
            while time.time() < deadline and not (got_hs and got_hs_resp):
                try:
                    msg = ws_ctrl.recv_text(timeout=1.0)
                except socket.timeout:
                    continue
                for ln in (msg or "").splitlines():
                    if not ln.strip():
                        continue
                    obj = json.loads(ln)
                    if obj.get("type") == "handshake" and "request_id" not in obj:
                        assert obj.get("schema") == "outerflow.tel.v1"
                        assert obj.get("engine") == "ASI v2.7"
                        assert len(obj.get("commands", [])) >= 8
                        sigs = {s["name"]: s for s in obj.get("signals", [])}
                        assert sigs["hw.pmu.cycles"]["status"] == "unavailable"
                        got_hs = True
                    elif obj.get("type") == "control_response" and obj.get("request_id") == "req-hs-1":
                        assert obj.get("ok") is True
                        assert obj["result"]["model_loaded"] == 1
                        got_hs_resp = True
            assert got_hs and got_hs_resp, f"Handshake incomplete: hs={got_hs} resp={got_hs_resp}"
            print("Outerflow handshake + control_response verified!")

            # Trigger real inference via Outerflow control command
            ws_ctrl.send_text(json.dumps({
                "type": "control",
                "schema": "outerflow.ctrl.v1",
                "request_id": "req-gen-1",
                "cmd": "generate",
                "args": {"prompt": "The capital of France is", "max_tokens": 4, "temperature": 0.0},
            }) + "\n")

            gen_resp = None
            deadline = time.time() + 15.0
            while time.time() < deadline and gen_resp is None:
                try:
                    msg = ws_ctrl.recv_text(timeout=2.0)
                except socket.timeout:
                    continue
                for ln in (msg or "").splitlines():
                    if not ln.strip():
                        continue
                    obj = json.loads(ln)
                    if obj.get("type") == "control_response" and obj.get("request_id") == "req-gen-1":
                        gen_resp = obj
                        break
            assert gen_resp and gen_resp["ok"], f"Generate failed: {gen_resp}"
            print(f"Outerflow generate OK: text={gen_resp['result']['text']!r}")

            # Collect live outerflow.tel.v1 signals from /telemetry WebSocket
            seen_signals = set()
            tel_frames = 0
            deadline = time.time() + 2.0
            while time.time() < deadline:
                try:
                    msg = ws_tel.recv_text(timeout=0.3)
                except socket.timeout:
                    break
                for ln in (msg or "").splitlines():
                    if not ln.strip():
                        continue
                    obj = json.loads(ln)
                    if obj.get("schema") == "outerflow.tel.v1" and isinstance(obj.get("signals"), dict):
                        tel_frames += 1
                        seen_signals.update(obj["signals"].keys())

            print(f"Telemetry WS frames={tel_frames}, signals={sorted(seen_signals)}")
            assert tel_frames >= 10
            assert "decode.ms_per_tok" in seen_signals
            assert "decode.tok_per_sec" in seen_signals
            assert "layer.dur_ms" in seen_signals
            assert "sample.entropy_nats" in seen_signals
            assert "memory.vm_rss_mib" in seen_signals

            # Clean shutdown
            ws_ctrl.send_text(json.dumps({
                "type": "control",
                "schema": "outerflow.ctrl.v1",
                "request_id": "req-sd-1",
                "cmd": "shutdown",
                "args": {},
            }) + "\n")
            ws_tel.close()
            ws_ctrl.close()
        finally:
            if bridge:
                bridge.terminate()
                bridge.wait(timeout=5)
            host.terminate()
            host.wait(timeout=5)

    print("\nOUTERFLOW BRIDGE END-TO-END TEST PASSED.")


if __name__ == "__main__":
    main()
