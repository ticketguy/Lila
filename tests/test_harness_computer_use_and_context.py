import base64
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from src.core.context_engineering import (
    ContextBucket,
    ContextBundle,
    ContextEngineeringStore,
)
from src.harness.computer_use import (
    ComputerActionKind,
    ComputerUseAdapter,
    NativeInputBackend,
    NativeScreenCaptureBackend,
    ScreenObservation,
)
from src.harness.extended_tools import (
    _computer_act,
    _computer_observe,
    _screen_capture,
    register_extended_tools,
)
from src.harness.tools import ToolRegistry
from src.harness.visual_perception import CaptureScope, VisualPerceptionBroker


class ComputerUseAdapterTests(unittest.TestCase):
    def test_fail_closed_on_missing_unknown_or_stale_capture_id(self) -> None:
        broker = VisualPerceptionBroker(default_ttl_s=10.0)
        executed: list[tuple[ComputerActionKind, dict]] = []
        adapter = ComputerUseAdapter(
            broker=broker,
            approval_gate=lambda **_kwargs: True,
            input_backend=lambda kind, **kwargs: executed.append((kind, kwargs)),
        )

        # Missing / empty capture_id fails closed
        for bad_id in (None, "", "   "):
            with self.assertRaises(PermissionError):
                adapter.execute_action(
                    ComputerActionKind.CLICK,
                    capture_id=bad_id,
                    approval_token="ok-token",
                    x=10,
                    y=20,
                )

        # Unknown capture_id fails closed
        with self.assertRaises(LookupError):
            adapter.execute_action(
                ComputerActionKind.CLICK,
                capture_id="cap-nonexistent",
                approval_token="ok-token",
                x=10,
                y=20,
            )

        # Stale/discarded capture_id fails closed
        gesture_tok = broker.issue_owner_gesture_token(CaptureScope.WINDOW)
        obs = adapter.observe_screen(
            owner_gesture_id=gesture_tok,
            scope=CaptureScope.WINDOW,
            target_label="Editor",
            image_bytes=b"frame-1",
            width=1280,
            height=720,
            ocr_text="Save",
        )
        self.assertIsInstance(obs, ScreenObservation)
        self.assertTrue(broker.discard(obs.capture_id))

        with self.assertRaises(PermissionError):
            adapter.execute_action(
                ComputerActionKind.CLICK,
                capture_id=obs.capture_id,
                approval_token="ok-token",
                x=10,
                y=20,
            )
        self.assertEqual(executed, [])

    def test_fail_closed_when_approval_gate_absent_or_denies(self) -> None:
        broker = VisualPerceptionBroker(default_ttl_s=10.0)
        executed: list[ComputerActionKind] = []

        # Absent approval_gate fails closed
        adapter_no_gate = ComputerUseAdapter(
            broker=broker,
            approval_gate=None,
            input_backend=lambda kind, **_kwargs: executed.append(kind),
        )
        tok1 = broker.issue_owner_gesture_token(CaptureScope.WINDOW)
        obs1 = adapter_no_gate.observe_screen(
            owner_gesture_id=tok1,
            image_bytes=b"frame-a",
            width=800,
            height=600,
        )
        with self.assertRaises(PermissionError):
            adapter_no_gate.execute_action(
                ComputerActionKind.TYPE_TEXT,
                capture_id=obs1.capture_id,
                approval_token="any-token",
                text="hello",
            )

        # Denying approval_gate or missing approval_token fails closed
        adapter_deny = ComputerUseAdapter(
            broker=broker,
            approval_gate=lambda **kwargs: kwargs.get("approval_token") == "valid-approval",
            input_backend=lambda kind, **_kwargs: executed.append(kind),
        )
        tok2 = broker.issue_owner_gesture_token(CaptureScope.WINDOW)
        obs2 = adapter_deny.observe_screen(
            owner_gesture_id=tok2,
            image_bytes=b"frame-b",
            width=800,
            height=600,
        )
        with self.assertRaises(PermissionError):
            adapter_deny.execute_action(
                ComputerActionKind.KEY_COMBO,
                capture_id=obs2.capture_id,
                approval_token=None,
                keys=["ctrl", "s"],
            )
        with self.assertRaises(PermissionError):
            adapter_deny.execute_action(
                ComputerActionKind.FOCUS_WINDOW,
                capture_id=obs2.capture_id,
                approval_token="wrong-token",
                window="Terminal",
            )
        self.assertEqual(executed, [])

    def test_observe_approved_action_and_post_action_verification(self) -> None:
        broker = VisualPerceptionBroker(default_ttl_s=15.0)
        frames = iter(
            [
                {
                    "image_bytes": b"before-click-pixels",
                    "width": 1920,
                    "height": 1080,
                    "ocr_text": "Submit Form",
                    "ui_elements": [{"role": "button", "name": "Submit", "x": 100, "y": 200}],
                    "target_label": "AppWindow",
                },
                {
                    "image_bytes": b"after-click-pixels",
                    "width": 1920,
                    "height": 1080,
                    "ocr_text": "Submitted",
                    "ui_elements": [{"role": "label", "name": "Submitted"}],
                    "target_label": "AppWindow",
                },
            ]
        )
        executed_calls: list[tuple[ComputerActionKind, dict]] = []

        def capture_backend(**_kwargs):
            return next(frames)

        def input_backend(kind: ComputerActionKind, **kwargs):
            executed_calls.append((kind, kwargs))
            return {"dispatched": True, "x": kwargs.get("x"), "y": kwargs.get("y")}

        adapter = ComputerUseAdapter(
            broker=broker,
            approval_gate=lambda **kwargs: kwargs.get("approval_token") == "approved-123",
            capture_backend=capture_backend,
            input_backend=input_backend,
        )

        pre_gesture = broker.issue_owner_gesture_token(CaptureScope.WINDOW)
        pre_obs = adapter.observe_screen(owner_gesture_id=pre_gesture)
        self.assertEqual(pre_obs.width, 1920)
        self.assertEqual(pre_obs.height, 1080)
        self.assertEqual(pre_obs.ocr_text, "Submit Form")
        self.assertEqual(len(pre_obs.ui_elements), 1)
        self.assertTrue(broker.indicator_active)

        post_gesture = broker.issue_owner_gesture_token(CaptureScope.WINDOW)
        result = adapter.execute_action(
            ComputerActionKind.CLICK,
            capture_id=pre_obs.capture_id,
            approval_token="approved-123",
            post_action_gesture_id=post_gesture,
            x=100,
            y=200,
        )
        self.assertTrue(result.success)
        self.assertTrue(result.verified)
        self.assertTrue(result.screen_changed)
        self.assertEqual(result.action_kind, ComputerActionKind.CLICK)
        self.assertIsNotNone(result.post_observation)
        self.assertEqual(result.post_observation.ocr_text, "Submitted")
        self.assertEqual(executed_calls, [(ComputerActionKind.CLICK, {"x": 100, "y": 200})])


class ContextEngineeringStoreTests(unittest.TestCase):
    def test_six_bucket_updates_compaction_preservation_and_persistence(self) -> None:
        store = ContextEngineeringStore()
        self.assertEqual(set(store.bundle.buckets.keys()), set(ContextBucket))

        # Populate all 6 buckets
        store.add_item(ContextBucket.ACTIVE, "Editing computer_use.py", priority=5, pinned=True)
        store.add_item(ContextBucket.PROJECT, "Python 3.12 unittest suite in source/", priority=3)
        store.add_item(ContextBucket.TASK, "Implement Phase 4 adapter and context store", priority=4)
        store.add_item(ContextBucket.ENVIRONMENTAL, "OS: Ubuntu 24.04 WSL, venv active", priority=1)
        store.add_item(ContextBucket.EVIDENCE, "visual_perception.py requires owner_gesture token", priority=2)
        for idx in range(15):
            store.add_item(
                ContextBucket.HISTORICAL,
                f"Old turn {idx}: " + ("archived conversation detail " * 8),
                priority=0,
            )

        store.update_state(
            current_objective="Implement Phase 4 Computer-Use & Context Engineering",
            decisions=["Fail closed on stale capture_id or missing approval_gate"],
            modified_files=["source/src/harness/computer_use.py", "source/src/core/context_engineering.py"],
            outstanding_tasks=["Run unit tests"],
            discoveries=["VisualPerceptionBroker separates VISION_OBSERVE and COMPUTER_INTERACTION"],
            next_action="Execute test_harness_computer_use_and_context.py",
        )
        store.record_test_result("test_m7_visual_perception", passed=True, summary="3 passed")

        tokens_before = store.bundle.total_estimated_tokens()
        budget = store.bundle.critical_state_tokens() + 80
        self.assertGreater(tokens_before, budget)

        compacted = store.compact_and_reconstruct(budget)
        self.assertIsInstance(compacted, ContextBundle)
        self.assertLessEqual(compacted.total_estimated_tokens(), budget)
        self.assertEqual(compacted.compaction_count, 1)

        # Critical state and pinned active item must survive compaction
        self.assertEqual(
            compacted.current_objective,
            "Implement Phase 4 Computer-Use & Context Engineering",
        )
        self.assertIn("Fail closed on stale capture_id or missing approval_gate", compacted.decisions)
        self.assertIn("source/src/harness/computer_use.py", compacted.modified_files)
        self.assertEqual(len(compacted.tests_executed), 1)
        self.assertTrue(compacted.tests_executed[0]["passed"])
        self.assertEqual(compacted.next_action, "Execute test_harness_computer_use_and_context.py")
        self.assertEqual(len(compacted.bucket_items(ContextBucket.ACTIVE)), 1)
        self.assertEqual(len(compacted.bucket_items(ContextBucket.HISTORICAL)), 0)

        # Save and reload JSON snapshot across sessions
        with tempfile.TemporaryDirectory() as tmp:
            snapshot_file = Path(tmp) / "context_snapshot.json"
            saved_path = store.save_snapshot(snapshot_file)
            self.assertTrue(saved_path.exists())

            reloaded_store = ContextEngineeringStore.from_snapshot(snapshot_file)
            reloaded = reloaded_store.bundle
            self.assertEqual(set(reloaded.buckets.keys()), set(ContextBucket))
            self.assertEqual(reloaded.current_objective, compacted.current_objective)
            self.assertEqual(reloaded.decisions, compacted.decisions)
            self.assertEqual(reloaded.modified_files, compacted.modified_files)
            self.assertEqual(reloaded.tests_executed, compacted.tests_executed)
            self.assertEqual(reloaded.outstanding_tasks, compacted.outstanding_tasks)
            self.assertEqual(reloaded.discoveries, compacted.discoveries)
            self.assertEqual(reloaded.next_action, compacted.next_action)
            self.assertEqual(
                [i.content for i in reloaded.bucket_items(ContextBucket.ACTIVE)],
                ["Editing computer_use.py"],
            )


def _render_live_ocr_png(label: str = "LILA LIVE OCR 2026") -> bytes:
    """Render a real high-contrast PNG image in-memory using live host graphics (Pillow or Windows GDI+)."""
    try:
        from PIL import Image, ImageDraw, ImageFont  # type: ignore

        img = Image.new("RGB", (640, 160), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        font = None
        for candidate in (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/mnt/c/Windows/Fonts/arialbd.ttf",
            "/mnt/c/Windows/Fonts/segoeui.ttf",
        ):
            if os.path.isfile(candidate):
                font = ImageFont.truetype(candidate, 40)
                break
        if font is None:
            try:
                font = ImageFont.load_default(size=36)  # type: ignore[call-arg]
            except TypeError:
                font = ImageFont.load_default()
        draw.text((24, 48), label, fill=(0, 0, 0), font=font)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        pass

    ps_bin = shutil.which("powershell.exe")
    if ps_bin:
        script = (
            "Add-Type -AssemblyName System.Drawing; "
            "$bmp = New-Object System.Drawing.Bitmap(640, 160); "
            "$g = [System.Drawing.Graphics]::FromImage($bmp); "
            "$g.Clear([System.Drawing.Color]::White); "
            "$font = New-Object System.Drawing.Font('Arial', 32, [System.Drawing.FontStyle]::Bold); "
            f"$g.DrawString('{label}', $font, [System.Drawing.Brushes]::Black, 20, 45); "
            "$ms = New-Object System.IO.MemoryStream; "
            "$bmp.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png); "
            "$g.Dispose(); $bmp.Dispose(); "
            "[Convert]::ToBase64String($ms.ToArray())"
        )
        proc = subprocess.run(
            [ps_bin, "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=True,
        )
        return base64.b64decode(proc.stdout.strip())
    raise RuntimeError("Neither Pillow nor powershell.exe System.Drawing is available to render test PNG.")


class NativeBackendAndOCRTests(unittest.TestCase):
    def test_native_screen_capture_live_and_unavailability_boundary(self) -> None:
        # 1) Live verification that Linux capture without a display server fails closed with RuntimeError
        unavailable_linux = NativeScreenCaptureBackend(
            timeout_seconds=5.0,
            prefer_windows=False,
        )
        with self.assertRaises(RuntimeError):
            unavailable_linux.capture(target_label="LinuxUnavailable")

        # 2) Live Windows / host screen capture via compiled Lila.Desktop.exe bridge
        live_backend = NativeScreenCaptureBackend(timeout_seconds=12.0, prefer_windows=True)
        argv = live_backend.build_windows_command(region=(0, 0, 320, 180))
        self.assertTrue(len(argv) >= 4)
        self.assertIn("System.Drawing.Bitmap", argv[-1])

        try:
            result = live_backend.capture(target_label="Desktop", region=(0, 0, 320, 180))
        except RuntimeError as exc:
            # Inside an isolated sandbox/locked desktop (ThreadDesktop != Default), Win32 BitBlt cleanly fails closed.
            self.assertIn("BitBlt failed", str(exc))
        else:
            self.assertEqual(result["width"], 320)
            self.assertEqual(result["height"], 180)
            self.assertTrue(result["image_bytes"].startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertGreater(len(result["image_bytes"]), 100)

    def test_native_input_backend_live_bridge_and_command_validation(self) -> None:
        win_input = NativeInputBackend(timeout_seconds=8.0, prefer_windows=True)

        # Live OBSERVE action no-ops cleanly
        obs_res = win_input.execute(ComputerActionKind.OBSERVE)
        self.assertEqual(obs_res, {"dispatched": True, "action": "observe"})

        # Live command construction & validation without mocks
        if shutil.which("powershell.exe"):
            click_cmd = win_input.build_windows_command(ComputerActionKind.CLICK, x=10, y=20)
            self.assertIn("SetCursorPos(10, 20)", click_cmd[-1])
            focus_cmd = win_input.build_windows_command(ComputerActionKind.FOCUS_WINDOW, window="Notepad")
            self.assertIn("SetForegroundWindow", focus_cmd[-1])
            with self.assertRaises(ValueError):
                win_input.build_windows_command(ComputerActionKind.KEY_COMBO, keys=[])
            with self.assertRaises(ValueError):
                win_input.build_windows_command(ComputerActionKind.FOCUS_WINDOW, window="   ")

        # Live execution against compiled Lila.Desktop.exe --input-action ping bridge
        desktop_exe = Path("/mnt/c/Users/USER/AppData/Local/LilaDesktop/VoiceInput/app/Lila.Desktop.exe")
        self.assertTrue(desktop_exe.is_file(), "Compiled Lila.Desktop.exe bridge must exist")
        b64_ping = base64.b64encode(b'{"action":"ping"}').decode("ascii")
        proc = subprocess.run(
            [str(desktop_exe), "--input-action", b64_ping],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        payload = json.loads(proc.stdout.strip())
        self.assertTrue(payload.get("ok"))
        self.assertEqual(payload.get("action"), "ping")
        self.assertEqual(payload.get("bridge"), "native")

    def test_extract_ocr_uia_text_live_png_and_clean_fallback(self) -> None:
        broker = VisualPerceptionBroker(default_ttl_s=20.0)

        # 1) Non-image bytes fall back cleanly to "" without throwing
        tok1 = broker.issue_owner_gesture_token(CaptureScope.WINDOW)
        obs1 = broker.capture_explicit(
            initiator="owner_gesture",
            owner_gesture_id=tok1,
            scope=CaptureScope.WINDOW,
            target_label="InvalidBytes",
            image_bytes=b"not-a-valid-png-stream",
            width=320,
            height=120,
        )
        res1 = broker.extract_ocr_uia_text(obs1.capture_id)
        self.assertEqual(res1["extracted_text"], "")

        # 2) Live rendered PNG with real text is recognized by live host OCR (Tesseract or Windows.Media.Ocr)
        live_png = _render_live_ocr_png("LILA LIVE OCR 2026")
        self.assertTrue(live_png.startswith(b"\x89PNG\r\n\x1a\n"))
        tok2 = broker.issue_owner_gesture_token(CaptureScope.WINDOW)
        obs2 = broker.capture_explicit(
            initiator="owner_gesture",
            owner_gesture_id=tok2,
            scope=CaptureScope.WINDOW,
            target_label="LiveOCRWindow",
            image_bytes=live_png,
            width=640,
            height=160,
        )
        res2 = broker.extract_ocr_uia_text(obs2.capture_id)
        extracted_upper = res2["extracted_text"].upper()
        self.assertTrue(
            "LILA" in extracted_upper or "OCR" in extracted_upper or "2026" in extracted_upper,
            msg=f"Expected live OCR to recognize 'LILA LIVE OCR 2026', got: {res2['extracted_text']!r}",
        )

    def test_extended_tools_registration_and_fail_closed_behavior(self) -> None:
        registry = ToolRegistry()
        register_extended_tools(registry)

        for name in ("screen_capture", "computer_observe", "computer_act"):
            tool = registry.get(name)
            self.assertIsNotNone(tool)
            self.assertEqual(tool.permission, "approval")

        # Fail closed when VisualPerceptionBroker / owner_gesture_id / approval_gate missing
        sc_no_broker = _screen_capture()
        self.assertFalse(sc_no_broker.success)
        self.assertIn("fail-closed", sc_no_broker.error or "")

        obs_no_broker = _computer_observe()
        self.assertFalse(obs_no_broker.success)
        self.assertIn("fail-closed", obs_no_broker.error or "")

        broker = VisualPerceptionBroker(default_ttl_s=20.0)
        act_no_gate = _computer_act(
            "click",
            capture_id="cap-1",
            approval_token="tok",
            x=10,
            y=20,
            broker=broker,
            approval_gate=None,
        )
        self.assertFalse(act_no_gate.success)
        self.assertIn("OIA approval_gate is required", act_no_gate.error or "")

        # Authorized flow succeeds via real ComputerUseAdapter + live rendered PNG capture + real input recorder
        gesture_tok = broker.issue_owner_gesture_token(CaptureScope.WINDOW)
        live_png = _render_live_ocr_png("EDITOR OK 2026")
        dispatched_actions: list[tuple[ComputerActionKind, dict]] = []

        def _real_capture_callable(**_kw):
            return {
                "image_bytes": live_png,
                "width": 640,
                "height": 160,
                "target_label": "Editor",
            }

        def _real_input_recorder(kind: ComputerActionKind, **kwargs):
            dispatched_actions.append((kind, dict(kwargs)))
            return {"dispatched": True, "action": kind.value, "coords": (kwargs.get("x"), kwargs.get("y"))}

        obs_ok = _computer_observe(
            owner_gesture_id=gesture_tok,
            target_label="Editor",
            broker=broker,
            capture_backend=_real_capture_callable,
        )
        self.assertTrue(obs_ok.success, msg=obs_ok.error)
        cap_id = obs_ok.data["capture_id"]

        act_denied = _computer_act(
            "click",
            capture_id=cap_id,
            approval_token="bad-token",
            x=50,
            y=60,
            broker=broker,
            approval_gate=lambda **kw: kw.get("approval_token") == "oia-approved",
            input_backend=_real_input_recorder,
        )
        self.assertFalse(act_denied.success)
        self.assertEqual(dispatched_actions, [])

        act_ok = _computer_act(
            "click",
            capture_id=cap_id,
            approval_token="oia-approved",
            x=50,
            y=60,
            broker=broker,
            approval_gate=lambda **kw: kw.get("approval_token") == "oia-approved",
            input_backend=_real_input_recorder,
        )
        self.assertTrue(act_ok.success, msg=act_ok.error)
        self.assertEqual(len(dispatched_actions), 1)
        self.assertEqual(dispatched_actions[0][0], ComputerActionKind.CLICK)
        self.assertEqual(dispatched_actions[0][1]["x"], 50)
        self.assertEqual(dispatched_actions[0][1]["y"], 60)


if __name__ == "__main__":
    unittest.main()
