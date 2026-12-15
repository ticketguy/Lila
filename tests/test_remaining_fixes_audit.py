"""Unit tests covering the remaining non-memory fixes (100% pure ASI, zero llama_cpp)."""

from datetime import datetime, timedelta, timezone
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
from urllib.request import Request, urlopen

from src.core.lilacore import LilaCore
from src.daemon.events import VersionedEventStream
from src.daemon.service import BackgroundTaskScheduler, LilaDaemon, _make_api_handler
from src.harness import extended_tools, media_ingest, system_tools
from src.harness.orchestration import BoundedTaskOrchestrator, DurableCheckpointStore, TaskNode
from src.harness.tools import ToolResult


TOKEN = "t" * 48


def _wait_until(predicate, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


class RemainingFixesAuditTests(unittest.TestCase):
    def test_schedule_time_parser_and_reminder_firing(self) -> None:
        anchor = datetime(2026, 11, 22, 10, 0, 0, tzinfo=timezone.utc)

        iso_dt = system_tools.parse_schedule_time("2026-11-22T12:30:00Z", now=anchor)
        self.assertEqual(iso_dt, datetime(2026, 11, 22, 12, 30, 0, tzinfo=timezone.utc))

        rel_min = system_tools.parse_schedule_time("in 5 minutes", now=anchor)
        self.assertEqual(rel_min, anchor + timedelta(minutes=5))

        rel_sec = system_tools.parse_schedule_time("+30s", now=anchor)
        self.assertEqual(rel_sec, anchor + timedelta(seconds=30))

        tmw = system_tools.parse_schedule_time("tomorrow 9am", now=anchor)
        self.assertIsNotNone(tmw)
        assert tmw is not None
        self.assertGreater(tmw, anchor)

        self.assertIsNone(system_tools.parse_schedule_time("not a valid time", now=anchor))

        with tempfile.TemporaryDirectory() as tmp:
            sched_path = Path(tmp) / "schedule.json"
            with mock.patch.object(system_tools, "SCHEDULE_FILE", str(sched_path)), \
                 mock.patch.dict(os.environ, {"LILA_DISABLE_DESKTOP_NOTIFY": "1"}):
                bad = system_tools._schedule_add("Stand up", "whenever maybe")
                self.assertFalse(bad.success)

                ok = system_tools._schedule_add("Take a break", "in 10 seconds")
                self.assertTrue(ok.success)
                items = json.loads(sched_path.read_text(encoding="utf-8"))
                self.assertEqual(len(items), 1)
                self.assertFalse(items[0]["done"])

                daemon = LilaDaemon(voice=False, api_token=TOKEN)
                fired_early = daemon._process_due_reminders(
                    str(sched_path),
                    now_utc=datetime.now(timezone.utc) - timedelta(seconds=5),
                )
                self.assertEqual(fired_early, [])

                fired_due = daemon._process_due_reminders(
                    str(sched_path),
                    now_utc=datetime.now(timezone.utc) + timedelta(seconds=60),
                )
                self.assertEqual(len(fired_due), 1)
                self.assertEqual(fired_due[0]["message"], "Take a break")

                updated = json.loads(sched_path.read_text(encoding="utf-8"))
                self.assertTrue(updated[0]["done"])
                events = daemon.event_stream.poll_since(0, limit=20)["events"]
                self.assertTrue(any(ev["event_type"] == "notification.posted" for ev in events))

    def test_asi_cartridge_hot_reload_swaps_after_success_and_keeps_old_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cart_path = tmp_dir / "model.asi"
            cart_path.write_bytes(b"ASI2TEST")

            core = LilaCore(api_mode=True, log_dir=str(tmp_dir / "logs"))
            old_llm = mock.MagicMock()
            new_llm = mock.MagicMock()
            core._llm = old_llm
            core.gguf_path = str(cart_path)

            call_order: list[str] = []
            old_llm.close.side_effect = lambda: call_order.append("close_old")

            def _make_runtime(**_kwargs):
                call_order.append("load_new")
                return new_llm

            with mock.patch("src.core.asi_backend.AsiRuntime", side_effect=_make_runtime):
                info = core.reload_asi_cartridge(str(cart_path))

            self.assertTrue(info["reloaded"])
            self.assertEqual(core._llm, new_llm)
            self.assertEqual(call_order, ["load_new", "close_old"])

            # Failure during load keeps the existing live runtime intact
            with mock.patch("src.core.asi_backend.AsiRuntime", side_effect=RuntimeError("corrupt cartridge")):
                with self.assertRaises(RuntimeError):
                    core.reload_asi_cartridge(str(cart_path))
            self.assertEqual(core._llm, new_llm)

            daemon = LilaDaemon(asi_path=str(cart_path), voice=False, api_token=TOKEN)
            daemon.lila = core
            with mock.patch("src.core.asi_backend.AsiRuntime", return_value=mock.MagicMock()):
                reloaded = daemon.reload_asi_if_changed(str(cart_path), debounce_seconds=0.0)
            self.assertTrue(reloaded["reloaded"])
            events = daemon.event_stream.poll_since(0, limit=20)["events"]
            self.assertTrue(any(ev["event_type"] == "runtime.asi_reloaded" for ev in events))

    def test_background_scheduler_cancel_via_http_and_subsequent_run_works(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ckpt = DurableCheckpointStore(tmp_dir / "ckpt.json")
            orch = BoundedTaskOrchestrator(checkpoint_store=ckpt, max_workers=2)
            daemon = LilaDaemon(voice=False, api_token=TOKEN)
            daemon.checkpoint_store = ckpt
            daemon.orchestrator = orch
            daemon.background_scheduler = BackgroundTaskScheduler(
                orchestrator=orch,
                event_stream=daemon.event_stream,
                storage_path=tmp_dir / "sched.json",
            )

            started = threading.Event()
            release = threading.Event()

            def _slow_step(_node):
                started.set()
                release.wait(timeout=2.0)
                return "done"

            downstream_ran = []
            daemon.background_scheduler.schedule_background_run(
                "sched-cancel-me",
                [
                    TaskNode(task_id="n1", name="First step"),
                    TaskNode(task_id="n2", name="Second step", dependencies=("n1",)),
                ],
                interval_seconds=60,
                handlers={
                    "n1": _slow_step,
                    "n2": lambda _n: downstream_ran.append("n2") or "ran",
                },
            )
            daemon.background_scheduler.tick()
            self.assertTrue(started.wait(timeout=2.0))

            server = ThreadingHTTPServer(("127.0.0.1", 0), _make_api_handler(daemon, TOKEN))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{server.server_address[1]}"
                req = Request(
                    f"{base}/tasks/sched-cancel-me/cancel",
                    data=b"{}",
                    method="POST",
                    headers={
                        "Authorization": f"Bearer {TOKEN}",
                        "Content-Type": "application/json",
                        "Content-Length": "2",
                    },
                )
                with urlopen(req, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    body = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(body["status"], "cancelled")
            finally:
                release.set()
                server.shutdown()
                server.server_close()

            self.assertTrue(
                _wait_until(
                    lambda: (daemon.background_scheduler.get_schedule("sched-cancel-me") or {}).get("status") == "cancelled"
                    and daemon.background_scheduler.get_schedule("sched-cancel-me").get("next_run_utc") is None
                )
            )
            self.assertEqual(downstream_ran, [])
            events = daemon.event_stream.poll_since(0, limit=20)["events"]
            self.assertTrue(any(ev["event_type"] == "task.cancelled" and ev["payload"]["run_id"] == "sched-cancel-me" for ev in events))

            # Ensure the orchestrator still executes future runs cleanly after cancel_run
            daemon.background_scheduler.schedule_background_run(
                "sched-after-cancel",
                [TaskNode(task_id="ok1", name="Clean step")],
            )
            daemon.background_scheduler.tick()
            self.assertTrue(
                _wait_until(lambda: (daemon.background_scheduler.get_schedule("sched-after-cancel") or {}).get("status") == "completed")
            )

    def test_extended_tools_wsl_windows_bridge_and_real_core_audio_volume(self) -> None:
        recorded_argvs: list[list[str]] = []

        def _fake_isolated(argv, **_kwargs):
            recorded_argvs.append(list(argv))
            return ToolResult(success=True, output="ok")

        # 1. WSL / Windows bridge active
        with mock.patch.object(extended_tools, "_use_windows_bridge", return_value=True), \
             mock.patch.object(extended_tools, "_ps_exe", return_value="/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"), \
             mock.patch.object(extended_tools, "_windows_exe", side_effect=lambda name: f"/mnt/c/Windows/System32/{name}.exe"), \
             mock.patch.object(extended_tools, "_run_isolated_argv", side_effect=_fake_isolated):
            vol = extended_tools._set_volume(level=35)
            self.assertTrue(vol.success)
            self.assertIn("35%", vol.output)
            vol_cmd = recorded_argvs[-1][-1]
            self.assertIn("IAudioEndpointVolume", vol_cmd)
            self.assertIn("SetMasterVolumeLevelScalar", vol_cmd)
            self.assertIn("0.3500f", vol_cmd)
            self.assertNotIn("SendKeys", vol_cmd)

            self.assertTrue(extended_tools._clipboard_get().success)
            self.assertIn("Get-Clipboard -Raw", recorded_argvs[-1][-1])

            self.assertTrue(extended_tools._clipboard_set(content="hello 🌍").success)
            self.assertIn("Set-Clipboard", recorded_argvs[-1][-1])

            self.assertTrue(extended_tools._notify_user(title="Hi", message="Done").success)
            self.assertIn("NotifyIcon", recorded_argvs[-1][-1])
            self.assertNotIn("MessageBox", recorded_argvs[-1][-1])

            self.assertTrue(extended_tools._wifi_scan().success)
            self.assertTrue(recorded_argvs[-1][0].endswith("netsh.exe"))

            self.assertTrue(extended_tools._usb_list().success)
            self.assertIn("Get-PnpDevice", recorded_argvs[-1][-1])

        # 2. Native non-WSL Linux preserved when bridge is False
        recorded_argvs.clear()
        with mock.patch.object(extended_tools, "_use_windows_bridge", return_value=False), \
             mock.patch("src.harness.extended_tools.platform.system", return_value="Linux"), \
             mock.patch.object(extended_tools, "_run_isolated_argv", side_effect=_fake_isolated), \
             mock.patch.object(extended_tools, "_run_argv_with_stdin", return_value=ToolResult(success=True, output="")) as mock_stdin:
            self.assertTrue(extended_tools._set_volume(level=60).success)
            self.assertEqual(recorded_argvs[-1], ["pactl", "set-sink-volume", "@DEFAULT_SINK@", "60%"])
            self.assertTrue(extended_tools._clipboard_get().success)
            self.assertEqual(recorded_argvs[-1], ["xclip", "-selection", "clipboard", "-o"])
            self.assertTrue(extended_tools._clipboard_set(content="abc").success)
            mock_stdin.assert_called_once()
            self.assertTrue(extended_tools._wifi_scan().success)
            self.assertEqual(recorded_argvs[-1], ["nmcli", "dev", "wifi", "list"])
            self.assertTrue(extended_tools._usb_list().success)
            self.assertEqual(recorded_argvs[-1], ["lsusb"])

    def test_video_ingest_extracts_metadata_transcript_and_ocr_without_llama_cpp(self) -> None:
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            self.skipTest("ffmpeg/ffprobe not installed")

        with tempfile.TemporaryDirectory() as tmp:
            video_path = Path(tmp) / "sample.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=blue:s=320x240:d=1",
                    "-f",
                    "lavfi",
                    "-i",
                    "anullsrc=r=16000:cl=mono",
                    "-t",
                    "1",
                    "-c:v",
                    "mpeg4",
                    "-c:a",
                    "aac",
                    str(video_path),
                ],
                check=True,
                capture_output=True,
                timeout=15,
            )

            fake_transcriber = mock.MagicMock()
            fake_transcriber.transcribe.return_value = "Hello from the sample video."

            with mock.patch("src.harness.media_ingest.VisualPerceptionBroker._ocr_image_bytes", return_value="Slide Title 42"):
                info = media_ingest.extract_video_context(
                    str(video_path),
                    transcriber=fake_transcriber,
                    max_frames=2,
                )

            self.assertTrue(info["ok"])
            self.assertEqual(info["width"], 320)
            self.assertEqual(info["height"], 240)
            self.assertEqual(info["transcript"], "Hello from the sample video.")
            self.assertEqual(len(info["frame_ocr"]), 1)
            self.assertIn("Slide Title 42", info["frame_ocr"][0][1])

            block = media_ingest.format_video_context_block(info)
            self.assertIn("Hello from the sample video.", block)
            self.assertIn("Slide Title 42", block)
            self.assertIn("does not currently load a C pixel vision encoder", block)
            self.assertNotIn("llama_cpp", sys.modules)

    def test_lilacore_isolates_logs_during_unit_tests(self) -> None:
        core = LilaCore(api_mode=True)
        prod_logs = (core.workspace_root / "logs").resolve()
        self.assertNotEqual(core.log_dir.resolve(), prod_logs)


if __name__ == "__main__":
    unittest.main()
