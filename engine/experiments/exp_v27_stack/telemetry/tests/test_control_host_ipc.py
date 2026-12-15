#!/usr/bin/env python3
import json
import os
import socket
import subprocess
import tempfile
import time

HOST_BIN = os.path.abspath("build/asi-control-host")
MODEL_ROOT = os.path.abspath("../models")
MODEL_08B = os.path.join(MODEL_ROOT, "qwen35_08b_v27_vm.asi")


def send_cmd(fin, fout, obj):
    fout.write(json.dumps(obj) + "\n")
    fout.flush()
    line = fin.readline()
    assert line, f"EOF waiting for response to {obj}"
    return json.loads(line)


def test_stdio_dual_channel():
    print("=== IPC Test 1: Stdio Control + Separate FD-3 Telemetry + Validation ===")
    r_fd, w_fd = os.pipe()
    os.set_inheritable(w_fd, True)
    proc = subprocess.Popen(
        [HOST_BIN, "--telemetry-fd", str(w_fd), "--model-root", MODEL_ROOT, "--level", "DETAILED"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        pass_fds=(w_fd,),
        text=True,
    )
    os.close(w_fd)
    tel_file = os.fdopen(r_fd, "r", encoding="utf-8", errors="replace")

    try:
        r = send_cmd(proc.stdout, proc.stdin, {"id": "1", "cmd": "ping"})
        assert r["ok"] and r["abi_version"] == 1

        r = send_cmd(proc.stdout, proc.stdin, {"id": "2", "cmd": "get_capabilities"})
        assert r["ok"] and r["n_cpus"] >= 1
        print("  Capabilities: n_cpus=%d hw_pmu=%d" % (r["n_cpus"], r["hw_pmu_available"]))

        # Security / validation rejections
        r = send_cmd(proc.stdout, proc.stdin, {"id": "v1", "cmd": "nonexistent_exec"})
        assert not r["ok"] and r["error"] == "unknown_command"

        r = send_cmd(proc.stdout, proc.stdin, {"id": "v2", "cmd": "load_model", "path": "../../etc/passwd"})
        assert not r["ok"] and r["error"] == "forbidden_path"

        r = send_cmd(proc.stdout, proc.stdin, {"id": "v3", "cmd": "load_model", "path": MODEL_08B})
        assert r["ok"] and r["n_layers"] == 24

        r = send_cmd(proc.stdout, proc.stdin, {"id": "v4", "cmd": "create_session", "max_ctx": 999999})
        assert not r["ok"] and r["error"] == "invalid_args"

        r = send_cmd(proc.stdout, proc.stdin, {"id": "3", "cmd": "create_session", "max_ctx": 512, "n_threads": 2})
        assert r["ok"]

        r = send_cmd(proc.stdout, proc.stdin, {"id": "4", "cmd": "inspect_tensors", "offset": 0, "limit": 8})
        assert r["ok"] and r["total"] > 200 and len(r["tensors"]) == 8

        r = send_cmd(proc.stdout, proc.stdin, {"id": "5", "cmd": "inspect_kernels"})
        assert r["ok"] and r["arch"] == "hybrid_qwen35"

        r = send_cmd(proc.stdout, proc.stdin, {"id": "6", "cmd": "generate", "prompt": "The capital of France is", "max_tokens": 4, "temperature": 0.0})
        assert r["ok"] and r["generated_tokens"] >= 1
        print("  Generated: %r (ttft=%.2fms)" % (r["text"], r["ttft_ms"]))

        r = send_cmd(proc.stdout, proc.stdin, {"id": "7", "cmd": "anchor_fork", "label": "ipc_root"})
        assert r["ok"] and r["cp_id"] >= 1
        r = send_cmd(proc.stdout, proc.stdin, {"id": "8", "cmd": "anchor_stats"})
        assert r["ok"] and r["live_slots"] == 1

        r = send_cmd(proc.stdout, proc.stdin, {"id": "9", "cmd": "shutdown"})
        assert r["ok"]
    finally:
        proc.stdin.close()
        proc.wait(timeout=10)
        assert proc.returncode == 0

    tel_lines = [ln.strip() for ln in tel_file.readlines() if ln.strip()]
    tel_file.close()
    assert len(tel_lines) >= 20, f"Expected >=20 telemetry lines on FD 3, got {len(tel_lines)}"
    prev_seq = 0
    seen_types = set()
    for ln in tel_lines:
        ev = json.loads(ln)
        assert ev["schema_version"] == "1.0"
        if "seq" in ev:
            assert ev["seq"] > prev_seq
            prev_seq = ev["seq"]
        seen_types.add(ev["event_type"])
    print(f"  FD-3 Telemetry: {len(tel_lines)} NDJSON events, types={sorted(seen_types)}")
    assert "MODEL_OPEN" in seen_types
    assert "LAYER_EXEC" in seen_types
    assert "SAMPLE_STEP" in seen_types
    assert "ANCHOR_OP" in seen_types


def test_unix_socket_dual_channel():
    print("\n=== IPC Test 2: Unix Domain Sockets Dual-Channel ===")
    with tempfile.TemporaryDirectory() as td:
        csock = os.path.join(td, "ctrl.sock")
        tsock = os.path.join(td, "tel.sock")
        proc = subprocess.Popen(
            [HOST_BIN, "--control-sock", csock, "--telemetry-sock", tsock, "--model-root", MODEL_ROOT, "--level", "LIGHT"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            for _ in range(50):
                if os.path.exists(csock) and os.path.exists(tsock):
                    break
                time.sleep(0.05)
            assert os.path.exists(csock) and os.path.exists(tsock)

            t_cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            t_cli.connect(tsock)
            t_cli.settimeout(2.0)

            c_cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            c_cli.connect(csock)
            c_fin = c_cli.makefile("r", encoding="utf-8")
            c_fout = c_cli.makefile("w", encoding="utf-8")

            r = send_cmd(c_fin, c_fout, {"id": "s1", "cmd": "load_model", "path": MODEL_08B})
            assert r["ok"]
            r = send_cmd(c_fin, c_fout, {"id": "s2", "cmd": "create_session", "max_ctx": 256, "n_threads": 2})
            assert r["ok"]
            r = send_cmd(c_fin, c_fout, {"id": "s3", "cmd": "generate", "prompt": "Hello", "max_tokens": 3, "temperature": 0.0})
            assert r["ok"]
            r = send_cmd(c_fin, c_fout, {"id": "s4", "cmd": "shutdown"})
            assert r["ok"]

            time.sleep(0.1)
            chunks = []
            while True:
                try:
                    data = t_cli.recv(4096)
                    if not data:
                        break
                    chunks.append(data.decode("utf-8", errors="replace"))
                except socket.timeout:
                    break
            tel_text = "".join(chunks)
            lines = [ln for ln in tel_text.splitlines() if ln.strip()]
            print(f"  Unix socket telemetry received: {len(lines)} NDJSON lines")
            assert len(lines) >= 5
            c_fin.close()
            c_fout.close()
            c_cli.close()
            t_cli.close()
        finally:
            proc.wait(timeout=10)
            assert proc.returncode == 0


if __name__ == "__main__":
    test_stdio_dual_channel()
    test_unix_socket_dual_channel()
    print("\nCONTROL HOST IPC INTEGRATION TESTS PASSED.")
