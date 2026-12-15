#!/usr/bin/env python3
"""Lagrange custom-harness adapter for Lila's current Pure-C11 harness.

This runner starts Lila's real native daemon locally inside the Lagrange
sandbox with ASI disabled, then exercises its authenticated harness endpoints.
It intentionally does not make model calls or execute task-supplied commands.
"""

from __future__ import annotations

import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
FIXTURE_DIR = "integrations/lagrange-c11-harness/fixtures"
FIXTURE_PATH = f"{FIXTURE_DIR}/probe.txt"
PROOF_DIR = ".lila-validation-artifacts"
PROOF_PATH = f"{PROOF_DIR}/approval_probe.txt"
PROOF_TEXT = "LILA_OIA_APPROVAL_PROOF_V1"
SANDBOX_SENTINEL = "LILA_SANDBOX_OK"


class HarnessTestFailure(RuntimeError):
    pass


def emit(message: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def event(event_type: str, data: dict[str, Any], *, span_id: str | None = None) -> None:
    item: dict[str, Any] = {"type": event_type, "data": data}
    if span_id:
        item["span_id"] = span_id
    emit({"type": "event", "event": item})


def log(message: str, level: str = "info") -> None:
    event("log", {"level": level, "message": message})


def reserve_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def api_request(
    base_url: str,
    token: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        base_url + path,
        data=body,
        method=method,
        headers={
            "Authorization": "Bearer " + token,
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    # Loopback is internal to this sandbox. Do not route it through an egress proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        response = opener.open(request, timeout=5)
        status = int(response.status)
        raw = response.read()
    except urllib.error.HTTPError as exc:
        status = int(exc.code)
        raw = exc.read()
    except Exception as exc:
        raise HarnessTestFailure(f"Local Lila API request failed: {type(exc).__name__}") from exc

    try:
        parsed = json.loads(raw.decode("utf-8")) if raw else {}
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HarnessTestFailure(f"Lila API returned invalid JSON for {path}") from exc
    if not isinstance(parsed, dict):
        raise HarnessTestFailure(f"Lila API returned an unexpected response for {path}")
    return status, parsed


def require(condition: bool, message: str) -> None:
    if not condition:
        raise HarnessTestFailure(message)


def invoke_tool(
    base_url: str,
    token: str,
    span_number: int,
    tool: str,
    target: str = "",
    content: str = "",
    expected_http: tuple[int, ...] = (200,),
) -> tuple[int, dict[str, Any]]:
    span = f"lila-tool-{span_number:02d}"
    tool_input: dict[str, Any] = {"tool": tool}
    if target:
        tool_input["target"] = target
    if content:
        tool_input["content"] = content

    emit({
        "type": "event",
        "event": {
            "type": "tool.call.started",
            "span_id": span,
            "data": {"tool": tool, "input": tool_input},
        },
    })
    status, response = api_request(base_url, token, "POST", "/tools/invoke", tool_input)
    output = response.get("output")
    completed: dict[str, Any] = {"tool": tool}
    if output is not None:
        completed["output"] = str(output)[:1800]
    else:
        completed["output"] = json.dumps(response, ensure_ascii=False)[:1800]
    if status not in expected_http:
        completed["error"] = f"unexpected_http_status:{status}"
    emit({
        "type": "event",
        "event": {
            "type": "tool.call.completed",
            "span_id": span,
            "data": completed,
        },
    })
    require(
        status in expected_http,
        f"{tool} returned HTTP {status}; expected {expected_http}",
    )
    return status, response


def approve_once(
    base_url: str,
    token: str,
    invocation_id: str,
    phrase: str,
    decision: str = "approve",
) -> tuple[int, dict[str, Any]]:
    return api_request(
        base_url,
        token,
        "POST",
        f"/owner/approvals/{invocation_id}/decision",
        {"decision": decision, "phrase": phrase},
    )


def start_daemon(home_dir: str, token: str, port: int) -> subprocess.Popen[bytes]:
    binary = ROOT / "native" / "lila-daemon-c11"
    require(binary.is_file(), "Native daemon binary is missing; the Lagrange setup build did not complete.")

    env = os.environ.copy()
    env["HOME"] = home_dir
    env["LILA_API_TOKEN"] = token
    env.pop("LILA_ASI_LIB", None)
    env.pop("LILA_ASI_PATH", None)
    # This test intentionally uses authenticated loopback HTTP inside one sandbox.
    for key in (
        "LILA_TLS_SERVER_CERT",
        "LILA_TLS_SERVER_KEY",
        "LILA_TLS_CLIENT_CA",
        "LILA_TLS_ALLOWED_CLIENT_SHA256",
    ):
        env.pop(key, None)

    return subprocess.Popen(
        [str(binary), "--no-asi", "--headless", "--port", str(port)],
        cwd=str(ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def wait_for_daemon(
    process: subprocess.Popen[bytes],
    base_url: str,
    token: str,
    cancelled: threading.Event,
) -> dict[str, Any]:
    last_error = "not_started"
    for _ in range(100):
        if cancelled.is_set():
            raise InterruptedError("Run cancelled.")
        if process.poll() is not None:
            raise HarnessTestFailure(f"Native Lila daemon exited during startup (code {process.returncode}).")
        try:
            status, body = api_request(base_url, token, "GET", "/health")
            if status == 200 and body.get("status") == "running":
                return body
            last_error = f"http_{status}"
        except HarnessTestFailure as exc:
            last_error = str(exc)
        time.sleep(0.1)
    raise HarnessTestFailure(f"Native Lila daemon did not become healthy ({last_error}).")


def stop_daemon(process: subprocess.Popen[bytes] | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=4)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=2)


def run_suite(cancelled: threading.Event) -> dict[str, Any]:
    require((ROOT / "native" / "Makefile").is_file(), "Lila native sources were not uploaded.")
    require((ROOT / FIXTURE_PATH).is_file(), "Harness fixture was not uploaded.")

    port = reserve_loopback_port()
    token = secrets.token_urlsafe(40)
    owner_phrase = secrets.token_urlsafe(24)  # Ephemeral test credential; never emitted or persisted outside this run.
    daemon: subprocess.Popen[bytes] | None = None
    checks: list[str] = []

    proof_file = ROOT / PROOF_PATH
    proof_file.parent.mkdir(parents=True, exist_ok=True)
    proof_file.unlink(missing_ok=True)

    with tempfile.TemporaryDirectory(prefix="lila-c11-oia-") as home_dir:
        try:
            daemon = start_daemon(home_dir, token, port)
            base_url = f"http://127.0.0.1:{port}"
            health = wait_for_daemon(daemon, base_url, token, cancelled)

            require(health.get("asi_loaded") is False, "ASI unexpectedly loaded; this stage must run without the inference engine.")
            checks.append("daemon_started_without_asi")
            log("C11 daemon is healthy; ASI is confirmed disabled.")

            def check_cancel() -> None:
                if cancelled.is_set():
                    raise InterruptedError("Run cancelled.")

            # Confirm policy classifications before invoking tools.
            policy_expectations = {
                "file_list": ("auto", True),
                "file_read": ("auto", True),
                "sentinel_triage": ("auto", True),
                "file_write": ("approval", True),
                "bash": ("approval", True),
                "screen_capture": ("disabled", True),
                "__lila_unknown_probe__": ("approval", False),
            }
            for tool_name, (mode, known) in policy_expectations.items():
                check_cancel()
                status, policy = api_request(
                    base_url, token, "POST", "/policy/check", {"tool": tool_name}
                )
                require(status == 200, f"Policy check failed for {tool_name}.")
                require(policy.get("mode") == mode and policy.get("known") is known,
                        f"Unexpected policy for {tool_name}: {policy}")
            checks.append("policy_modes_and_unknown_fail_closed")
            log("Policy checks passed, including fail-closed classification for an unknown tool.")

            # Read-only operations run against a fixture shipped with this agent.
            check_cancel()
            status, listed = invoke_tool(
                base_url, token, 1, "file_list", FIXTURE_DIR
            )
            require(listed.get("status") == "ok" and "probe.txt" in str(listed.get("output", "")),
                    "file_list did not return the uploaded fixture.")
            checks.append("read_only_file_list")

            check_cancel()
            status, read = invoke_tool(
                base_url, token, 2, "file_read", FIXTURE_PATH
            )
            require(read.get("status") == "ok" and "LILA_HARNESS_FIXTURE_V1" in str(read.get("output", "")),
                    "file_read did not return the expected fixture marker.")
            checks.append("read_only_file_read")

            check_cancel()
            status, sentinel = invoke_tool(
                base_url, token, 3, "sentinel_triage"
            )
            require(sentinel.get("status") == "ok", "sentinel_triage did not execute successfully.")
            sentinel_payload = json.loads(str(sentinel.get("output", "{}")))
            require("cpu_cores" in sentinel_payload and "mem_total_mb" in sentinel_payload,
                    "sentinel_triage returned an incomplete hardware snapshot.")
            checks.append("read_only_sentinel_triage")

            # Disabled capabilities must be denied, not queued or executed.
            check_cancel()
            status, denied = invoke_tool(
                base_url, token, 4, "screen_capture", expected_http=(403,)
            )
            require(denied.get("status") == "denied", "Disabled screen_capture was not denied.")
            checks.append("disabled_tool_denied")

            # Enroll a disposable OIA phrase in this run's temporary HOME.
            status, enrolled = api_request(
                base_url, token, "POST", "/owner/enroll",
                {"phrase": owner_phrase, "confirmation": owner_phrase},
            )
            require(status == 200 and enrolled.get("enrolled") is True,
                    "Ephemeral OIA enrollment failed.")
            checks.append("ephemeral_oia_enrollment")
            log("Ephemeral OIA enrollment succeeded; the test phrase is not exposed in traces.")

            # A file write must first be queued, then pass explicit OIA verification.
            check_cancel()
            status, write_pending = invoke_tool(
                base_url, token, 5, "file_write", PROOF_PATH, PROOF_TEXT,
                expected_http=(202,),
            )
            require(write_pending.get("status") == "approval_pending",
                    "file_write did not enter the approval queue.")
            invocation_id = str(write_pending.get("invocation_id", ""))
            require(invocation_id.startswith("inv_"), "file_write returned no valid invocation id.")
            require(not proof_file.exists(), "file_write changed the target before approval.")

            wrong_status, wrong = approve_once(
                base_url, token, invocation_id, "not-the-owner-phrase"
            )
            require(wrong_status == 403 and wrong.get("ok") is False,
                    "Incorrect OIA phrase was not rejected.")
            good_status, approved = approve_once(
                base_url, token, invocation_id, owner_phrase
            )
            require(good_status == 200 and approved.get("ok") is True,
                    "Correct OIA approval did not execute the pending file_write.")
            require(proof_file.is_file() and proof_file.read_text(encoding="utf-8") == PROOF_TEXT,
                    "Approved file_write did not produce the expected proof artifact.")
            replay_status, replay = approve_once(
                base_url, token, invocation_id, owner_phrase
            )
            require(replay_status == 404 and replay.get("status") == "not_pending",
                    "A consumed approval was accepted a second time.")
            checks.append("oia_approval_wrong_phrase_correct_phrase_and_one_use_replay")

            # Exercise the real bounded-process path with a fixed, non-shell command.
            check_cancel()
            status, shell_pending = invoke_tool(
                base_url, token, 6, "bash", "printf " + SANDBOX_SENTINEL,
                expected_http=(202,),
            )
            require(shell_pending.get("status") == "approval_pending",
                    "bash did not enter the approval queue.")
            shell_id = str(shell_pending.get("invocation_id", ""))
            shell_status, shell_approved = approve_once(
                base_url, token, shell_id, owner_phrase
            )
            require(shell_status == 200 and shell_approved.get("ok") is True,
                    "Approved fixed-argv sandbox command failed.")
            require(SANDBOX_SENTINEL in str(shell_approved.get("output", "")),
                    "Sandbox command output did not contain its expected marker.")
            checks.append("oia_gated_fixed_argv_sandbox_execution")

            status, sandbox = api_request(base_url, token, "GET", "/sandbox/status")
            require(status == 200, "Sandbox status endpoint failed.")
            checks.append("sandbox_status_reported")

            status, traces = api_request(base_url, token, "GET", "/traces")
            require(status == 200 and isinstance(traces.get("traces"), list),
                    "Harness trace endpoint returned an invalid payload.")
            trace_rows = traces["traces"]
            trace_statuses = {str(row.get("status")) for row in trace_rows if isinstance(row, dict)}
            require("ok" in trace_statuses and "denied" in trace_statuses and
                    "approval_pending" in trace_statuses,
                    f"Trace ring is missing expected execution states: {sorted(trace_statuses)}")
            checks.append("execution_traces_include_ok_denied_and_approval_pending")

            event("harness.verify", {
                "summary": f"{len(checks)} C11 harness checks passed; ASI remained disabled.",
                "result": "pass",
            })
            log("Lila C11 Harness smoke suite passed.")
            return {
                "checks": checks,
                "trace_count": len(trace_rows),
                "trace_statuses": sorted(trace_statuses),
                "sandbox": sandbox,
                "health": {
                    "runtime": health.get("runtime"),
                    "asi_loaded": health.get("asi_loaded"),
                    "tls": health.get("tls"),
                },
                "proof_artifact": PROOF_PATH,
            }
        finally:
            stop_daemon(daemon)


def read_cancel_messages(cancelled: threading.Event) -> None:
    for line in sys.stdin:
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(message, dict) and message.get("type") == "cancel":
            cancelled.set()
            return


def main() -> int:
    first_line = sys.stdin.readline()
    if not first_line:
        emit({"type": "result", "result": {"status": "failed", "error": "Missing Lagrange run message."}})
        return 1

    try:
        message = json.loads(first_line)
    except json.JSONDecodeError:
        emit({"type": "result", "result": {"status": "failed", "error": "Invalid Lagrange run JSON."}})
        return 1

    if not isinstance(message, dict) or message.get("type") != "run":
        emit({"type": "result", "result": {"status": "failed", "error": "Expected a Lagrange run message."}})
        return 1

    cancelled = threading.Event()
    watcher = threading.Thread(
        target=read_cancel_messages, args=(cancelled,), daemon=True
    )
    watcher.start()

    try:
        report = run_suite(cancelled)
        if cancelled.is_set():
            emit({"type": "result", "result": {"status": "cancelled"}})
            return 0
        summary = (
            "Lila C11 Harness validation passed: "
            + ", ".join(report["checks"])
            + f". {report['trace_count']} execution traces captured. "
              "ASI was disabled throughout."
        )
        emit({
            "type": "result",
            "result": {
                "status": "succeeded",
                "result": summary,
                "usage": {},
            },
        })
        return 0
    except InterruptedError:
        emit({"type": "result", "result": {"status": "cancelled"}})
        return 0
    except Exception as exc:
        log(f"Harness validation failed: {type(exc).__name__}: {exc}", "error")
        emit({
            "type": "result",
            "result": {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "usage": {},
            },
        })
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
