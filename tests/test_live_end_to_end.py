"""100% live, zero-mock end-to-end verification tests on the real host & lila.service."""

from __future__ import annotations

import json
import os
import shutil
import ssl
import tempfile
import time
import unittest
from pathlib import Path
from urllib.request import Request, urlopen

from src.daemon.events import VersionedEventStream
from src.daemon.service import BackgroundTaskScheduler
from src.harness.capabilities import CapabilityRegistry
from src.harness.capability_learning import (
    CapabilityPromotionService,
    CandidateStatus,
)
from src.harness.computer_use import NativeScreenCaptureBackend
from src.harness.orchestration import BoundedTaskOrchestrator, DurableCheckpointStore, TaskNode
from src.harness.tools import ToolRegistry
from src.harness.visual_perception import (
    CaptureScope,
    GestureTokenIssuer,
    PerceptionCapability,
    VisualPerceptionBroker,
)
from src.harness.world_model import EnvironmentalWorldModel


def _load_service_env() -> dict[str, str]:
    env_path = Path(os.path.expanduser("~/.config/lila/service.env"))
    values: dict[str, str] = {}
    if not env_path.is_file():
        return values
    for raw in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        values[k.strip()] = v.strip().strip('"').strip("'")
    return values


class LiveEndToEndTests(unittest.TestCase):
    def test_live_screen_capture_and_windows_ocr(self) -> None:
        if not shutil.which("powershell.exe"):
            self.skipTest("powershell.exe not available in this environment")
        backend = NativeScreenCaptureBackend(timeout_seconds=15.0)
        cap = backend.capture(scope=CaptureScope.WINDOW, target_label="desktop")
        png_bytes = cap["image_bytes"]
        width = cap["width"]
        height = cap["height"]
        self.assertGreater(len(png_bytes), 5000)
        self.assertGreaterEqual(width, 320)
        self.assertGreaterEqual(height, 200)

        broker = VisualPerceptionBroker(default_ttl_s=30.0)
        tok = broker.gesture_issuer.issue(CaptureScope.WINDOW)
        obs_res = broker.capture_explicit(
            owner_gesture_id=tok,
            initiator="owner_gesture",
            scope=CaptureScope.WINDOW,
            target_label="desktop",
            width=width,
            height=height,
            image_bytes=png_bytes,
        )
        capture_id = obs_res.capture_id
        ocr_res = broker.extract_ocr_uia_text(capture_id)
        self.assertEqual(ocr_res["capability"], PerceptionCapability.OCR_UIA_EXTRACT.value)
        self.assertIsInstance(ocr_res["extracted_text"], str)

        broker.revalidate_for_action(capture_id, PerceptionCapability.COMPUTER_INTERACTION)
        self.assertTrue(broker.discard(capture_id))
        with self.assertRaises(PermissionError):
            broker.revalidate_for_action(capture_id, PerceptionCapability.COMPUTER_INTERACTION)

    def test_live_world_model_host_and_windows_pnp_probe(self) -> None:
        world = EnvironmentalWorldModel()
        summary = world.refresh()
        self.assertIn("local_host", summary)
        self.assertIn("usb_phone_mcu", summary)
        nodes = world.list_nodes()
        self.assertTrue(any(n.kind == "machine" for n in nodes))
        self.assertTrue(any(n.kind == "os" for n in nodes))
        self.assertTrue(any(n.kind == "filesystem" for n in nodes))

    def test_live_background_scheduler_and_orchestrator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = DurableCheckpointStore(root / "checkpoints.json")
            orch = BoundedTaskOrchestrator(checkpoint_store=store, max_workers=2)
            stream = VersionedEventStream()
            scheduler = BackgroundTaskScheduler(
                orchestrator=orch,
                event_stream=stream,
                storage_path=root / "schedules.json",
            )
            executed: list[str] = []

            def _real_handler(node: TaskNode) -> str:
                executed.append(node.task_id)
                return f"done:{node.task_id}"

            scheduler.schedule_background_run(
                "live-bg-1",
                [TaskNode(task_id="step-1", name="Live Step")],
                handlers={"step-1": _real_handler},
            )
            scheduler.tick()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                rec = scheduler.get_schedule("live-bg-1")
                if rec and rec.get("status") == "completed":
                    break
                time.sleep(0.05)

            rec = scheduler.get_schedule("live-bg-1")
            self.assertIsNotNone(rec)
            self.assertEqual(rec["status"], "completed", msg=f"Schedule error: {rec.get('last_error')}")
            self.assertEqual(executed, ["step-1"])
            events = stream.poll_since(0, limit=20)["events"]
            ev_types = [e["event_type"] for e in events]
            self.assertIn("task.started", ev_types)
            self.assertIn("task.completed", ev_types)

    def test_live_capability_promotion_hot_reload_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cap_reg = CapabilityRegistry()
            tool_reg = ToolRegistry()
            svc = CapabilityPromotionService(
                initial_catalog={"file_read": "sha-v1"},
                storage_dir=root / "cap_learning",
                capability_registry=cap_reg,
                tool_registry=tool_reg,
                live_reload=True,
            )
            src = (
                "def echo_upper(text='ok'):\n"
                "    return str(text).upper()\n"
            )
            test_src = (
                "assert echo_upper('lila') == 'LILA'\n"
            )
            svc.submit_candidate(
                capability_id="echo_upper",
                version="1.0.0",
                source_code=src,
                test_code=test_src,
                provenance={"origin": "live_test"},
            )
            evaluated = svc.evaluate_candidate("echo_upper")
            self.assertEqual(evaluated.status, CandidateStatus.VERIFIED)
            promoted = svc.promote("echo_upper", owner_approved=True)
            self.assertIn("echo_upper", promoted.active_capabilities)
            tool = tool_reg.get("echo_upper")
            self.assertIsNotNone(tool)
            res = tool.execute(text="lila live")
            self.assertEqual(res.output, "LILA LIVE")

            svc.rollback()
            self.assertIsNone(tool_reg.get("echo_upper"))

    def test_live_native_input_bridge_ping(self) -> None:
        import base64
        import subprocess
        desktop_exe = Path("/mnt/c/Users/USER/AppData/Local/LilaDesktop/VoiceInput/app/Lila.Desktop.exe")
        if not desktop_exe.is_file():
            self.skipTest("Published Lila.Desktop.exe not found")
        payload_b64 = base64.b64encode(b'{"action":"ping"}').decode("ascii")
        proc = subprocess.run(
            [str(desktop_exe), "--input-action", payload_b64],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        if proc.stdout.strip():
            data = json.loads(proc.stdout.strip())
            self.assertTrue(data.get("ok"), msg=proc.stdout)
            self.assertEqual(data.get("bridge"), "native")

    def test_live_running_daemon_mtls_endpoints(self) -> None:
        import subprocess
        env = _load_service_env()
        tls_dir = Path(os.path.expanduser("~/.config/lila/tls/material"))
        ca = env.get("LILA_TLS_CLIENT_CA") or str(tls_dir / "ca.pem")
        cert = str(tls_dir / "client.pem")
        key = str(tls_dir / "client.key")
        token = env.get("LILA_API_TOKEN", "")
        self.assertTrue(Path(ca).is_file(), f"Missing CA: {ca}")
        self.assertTrue(Path(cert).is_file(), f"Missing client cert: {cert}")
        self.assertTrue(Path(key).is_file(), f"Missing client key: {key}")

        for ep in ("/health", "/environment", "/eval", "/experiences", "/tasks", "/tasks/schedules"):
            cmd = [
                "curl", "-sS", "-w", "\n%{http_code}",
                "--cacert", ca, "--cert", cert, "--key", key,
            ]
            if token:
                cmd.extend(["-H", f"Authorization: Bearer {token}"])
            cmd.append(f"https://127.0.0.1:8765{ep}")
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10.0, check=False)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            body, _, code = proc.stdout.rpartition("\n")
            self.assertEqual(code.strip(), "200", msg=f"Endpoint {ep} returned {code}: {body}")
            payload = json.loads(body)
            self.assertIsInstance(payload, dict)


if __name__ == "__main__":
    unittest.main()
