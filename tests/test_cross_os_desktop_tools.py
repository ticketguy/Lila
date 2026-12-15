"""Unit tests for cross-OS (Windows + Linux) desktop control tools, policies, and discovery."""

from __future__ import annotations

import base64
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.capability_engine import build_default_capability_engine
from src.daemon.approvals import ApprovalApi
from src.daemon.oia_harness import build_approval_service
from src.harness import extended_tools
from src.harness.capabilities import LEGACY_CAPABILITY_IDS, LEGACY_CONTRACT_VERSION, build_legacy_capability_registry
from src.harness.executor import HarnessExecutor
from src.harness.extended_tools import register_extended_tools
from src.harness.permissions import policy_for
from src.harness.system_tools import register_all_system_tools
from src.harness.tools import ToolResult, get_registry
from src.oia import OwnerAuthenticationService, OwnerProfile
from src.workstation.tools import register_workstation_tools


class CrossOsDesktopToolsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.registry = get_registry()
        self.registry._tools.clear()
        register_all_system_tools()
        register_extended_tools()
        register_workstation_tools()

    def tearDown(self) -> None:
        self.registry._tools.clear()

    def test_policies_registered_with_expected_risk_and_permission(self) -> None:
        self.assertEqual(policy_for("media_control"), ("low", "auto"))
        self.assertEqual(policy_for("open_url"), ("moderate", "approval"))
        self.assertEqual(policy_for("open_app"), ("moderate", "approval"))
        self.assertEqual(self.registry.get("media_control").permission, "auto")
        self.assertEqual(self.registry.get("open_url").permission, "approval")
        self.assertEqual(self.registry.get("open_app").permission, "approval")

    def test_media_control_windows_and_linux_paths(self) -> None:
        calls = []

        def fake_run(argv, **kw):
            calls.append(list(argv))
            return ToolResult(True, "ok")

        with mock.patch.object(extended_tools, "_use_windows_bridge", return_value=True), \
             mock.patch.object(extended_tools, "_ps_exe", return_value="powershell.exe"), \
             mock.patch.object(extended_tools, "_run_isolated_argv", side_effect=fake_run):
            res_pp = extended_tools._media_control("play_pause", target_os="windows")
            res_next = extended_tools._media_control("next", target_os="auto")

        self.assertTrue(res_pp.success)
        self.assertTrue(res_next.success)
        self.assertIn("user32.dll", calls[0][-1])
        self.assertIn("keybd_event", calls[0][-1])
        self.assertIn("0xB3", calls[0][-1])
        self.assertIn("0xB0", calls[1][-1])

        calls.clear()
        with mock.patch.object(extended_tools, "_use_windows_bridge", return_value=True), \
             mock.patch.object(extended_tools, "_run_isolated_argv", side_effect=fake_run):
            res_linux_pp = extended_tools._media_control("play_pause", target_os="linux")
            res_linux_mute = extended_tools._media_control("mute", target_os="linux")
            res_linux_vup = extended_tools._media_control("volume_up", target_os="linux")

        self.assertTrue(res_linux_pp.success)
        self.assertTrue(res_linux_mute.success)
        self.assertTrue(res_linux_vup.success)
        self.assertEqual(calls[0], ["playerctl", "play-pause"])
        self.assertEqual(calls[1], ["pactl", "set-sink-mute", "@DEFAULT_SINK@", "toggle"])
        self.assertEqual(calls[2], ["pactl", "set-sink-volume", "@DEFAULT_SINK@", "+5%"])

        bad = extended_tools._media_control("explode", target_os="linux")
        self.assertFalse(bad.success)

    def test_open_url_windows_linux_and_safety_checks(self) -> None:
        for bad_url in (
            "",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "https://example.com\n calc.exe",
            "https://example.com/foo bar",
        ):
            res = extended_tools._open_url(bad_url)
            self.assertFalse(res.success, f"Should reject {bad_url!r}")

        win_calls = []

        def fake_run(argv, **kw):
            win_calls.append(list(argv))
            return ToolResult(True, "ok")

        target = "https://example.com/watch?v=123"
        expected_b64 = base64.b64encode(target.encode("utf-8")).decode("ascii")
        with mock.patch.object(extended_tools, "_use_windows_bridge", return_value=True), \
             mock.patch.object(extended_tools, "_ps_exe", return_value="powershell.exe"), \
             mock.patch.object(extended_tools, "_run_isolated_argv", side_effect=fake_run):
            res_win = extended_tools._open_url(target, browser="chrome", target_os="windows")

        self.assertTrue(res_win.success)
        self.assertIn(expected_b64, win_calls[0][-1])
        self.assertIn("Start-Process chrome $u", win_calls[0][-1])

        with mock.patch.object(extended_tools, "_use_windows_bridge", return_value=True), \
             mock.patch.object(extended_tools.shutil, "which", return_value="/usr/bin/xdg-open"), \
             mock.patch.object(extended_tools.subprocess, "Popen") as popen_mock:
            res_lin = extended_tools._open_url(target, browser="default", target_os="linux")

        self.assertTrue(res_lin.success)
        popen_mock.assert_called_once()
        args, kwargs = popen_mock.call_args
        self.assertEqual(args[0], ["/usr/bin/xdg-open", target])
        self.assertFalse(kwargs.get("shell"))
        self.assertTrue(kwargs.get("start_new_session"))

    def test_open_app_aliases_and_injection_rejection(self) -> None:
        for bad_app in ("", "calc; whoami", "notepad && dir", "spotify | cat"):
            res = extended_tools._open_app(bad_app, target_os="windows")
            self.assertFalse(res.success, f"Should reject {bad_app!r}")

        res_bad_args = extended_tools._open_app("notepad", args="foo.txt; rm -rf /", target_os="windows")
        self.assertFalse(res_bad_args.success)

        win_calls = []

        def fake_run(argv, **kw):
            win_calls.append(list(argv))
            return ToolResult(True, "ok")

        with mock.patch.object(extended_tools, "_use_windows_bridge", return_value=True), \
             mock.patch.object(extended_tools, "_ps_exe", return_value="powershell.exe"), \
             mock.patch.object(extended_tools, "_run_isolated_argv", side_effect=fake_run):
            for alias in ("spotify", "chrome", "notepad"):
                r = extended_tools._open_app(alias, target_os="windows")
                self.assertTrue(r.success, r.error)

        self.assertEqual(len(win_calls), 3)
        for alias, call_argv in zip(("spotify", "chrome", "notepad"), win_calls):
            b64 = base64.b64encode(alias.encode("utf-8")).decode("ascii")
            self.assertIn(b64, call_argv[-1])
            self.assertIn("Start-Process -FilePath $exe", call_argv[-1])

        def fake_which(name):
            return {"firefox": "/usr/bin/firefox", "code": "/usr/bin/code", "vlc": "/usr/bin/vlc"}.get(name)

        with mock.patch.object(extended_tools, "_use_windows_bridge", return_value=True), \
             mock.patch.object(extended_tools.shutil, "which", side_effect=fake_which), \
             mock.patch.object(extended_tools.subprocess, "Popen") as popen_mock:
            for alias in ("firefox", "code", "vlc"):
                r = extended_tools._open_app(alias, target_os="linux")
                self.assertTrue(r.success, r.error)

        spawned = [c.args[0][0] for c in popen_mock.call_args_list]
        self.assertEqual(spawned, ["/usr/bin/firefox", "/usr/bin/code", "/usr/bin/vlc"])

    def test_existing_desktop_tools_respect_target_os_routing(self) -> None:
        calls = []

        def fake_run(argv, **kw):
            calls.append(list(argv))
            return ToolResult(True, "ok")

        with mock.patch.object(extended_tools, "_use_windows_bridge", return_value=False):
            err_res = extended_tools._set_volume(50, target_os="windows")
            self.assertFalse(err_res.success)
            self.assertIn("unavailable", err_res.error.lower())

        with mock.patch.object(extended_tools, "_use_windows_bridge", return_value=True), \
             mock.patch.object(extended_tools, "_run_isolated_argv", side_effect=fake_run):
            vol = extended_tools._set_volume(65, target_os="linux")
            notif = extended_tools._notify_user("Hi", "Body", target_os="linux")
            cget = extended_tools._clipboard_get(target_os="linux")
            pwr = extended_tools._power_action("status", target_os="linux")

        self.assertTrue(all(x.success for x in (vol, notif, cget, pwr)))
        self.assertEqual(calls[0], ["pactl", "set-sink-volume", "@DEFAULT_SINK@", "65%"])
        self.assertEqual(calls[1], ["notify-send", "Hi", "Body"])
        self.assertEqual(calls[2], ["xclip", "-selection", "clipboard", "-o"])
        self.assertEqual(calls[3], ["uptime"])

    def test_capability_engine_catalog_completeness_and_discovery(self) -> None:
        engine = build_default_capability_engine(
            self.registry,
            storage_dir=Path(self.tmpdir.name) / "cap",
        )
        self.assertEqual(engine.catalog.unassigned_callable_tools(self.registry), [])

        for query in ("open chrome browser", "pause spotify music"):
            matches = engine.discovery.discover(query, kind="all", limit=5)
            ids = [m.item_id for m in matches]
            self.assertIn("cap.desktop-perception-control", ids, f"Missing bundle for {query!r}: {ids}")

    def test_legacy_manifests_and_oia_target_resolvers_cover_desktop_tools(self) -> None:
        catalog = build_legacy_capability_registry(self.registry)
        for tool_name in ("media_control", "open_url", "open_app"):
            self.assertIsNotNone(catalog.get(LEGACY_CAPABILITY_IDS[tool_name], LEGACY_CONTRACT_VERSION))

        class _Store:
            enrolled = True

            def owner_profile(self):
                return OwnerProfile("owner-1", "key-1", 0)

            def profile(self):
                return self.owner_profile()

            def credential(self):
                raise AssertionError("Test overrides _unlock")

        owner = OwnerAuthenticationService(_Store())
        owner._unlock = lambda phrase, *, source: bytearray(b"test-owner-key-32-bytes-long-ok!!")
        service = build_approval_service(owner, self.registry)
        api = ApprovalApi(service)
        executor = HarnessExecutor(
            log_dir=str(Path(self.tmpdir.name) / "logs"),
            workspace_root=self.tmpdir.name,
            approval_continuation_service=service,
        )

        res_url = executor.process(
            '<tool_call>{"name": "open_url", "arguments": {"url": "https://example.com/docs", "browser": "chrome", "target_os": "windows"}}</tool_call>'
        )
        self.assertEqual(res_url[0]["approval"].status.value, "pending", res_url[0]["result"].error)
        detail_url = api.get_pending(res_url[0]["approval"].invocation_id)
        self.assertTrue(detail_url.request.approval_ready)
        api.require_reviewable(res_url[0]["approval"].invocation_id)
        self.assertEqual(detail_url.request.target_kind, "interaction.browser_url")
        service.cancel(res_url[0]["approval"].invocation_id)

        res_app = executor.process(
            '<tool_call>{"name": "open_app", "arguments": {"app": "spotify", "target_os": "windows"}}</tool_call>'
        )
        self.assertEqual(res_app[0]["approval"].status.value, "pending", res_app[0]["result"].error)
        detail_app = api.get_pending(res_app[0]["approval"].invocation_id)
        self.assertTrue(detail_app.request.approval_ready)
        api.require_reviewable(res_app[0]["approval"].invocation_id)
        self.assertEqual(detail_app.request.target_kind, "process.launch_application")
        service.cancel(res_app[0]["approval"].invocation_id)

        bad_url = executor.process(
            '<tool_call>{"name": "open_url", "arguments": {"url": "javascript:alert(1)"}}</tool_call>'
        )
        self.assertFalse(bad_url[0]["result"].success)
        self.assertEqual(bad_url[0]["approval"].status.value, "unavailable")

        bad_app = executor.process(
            '<tool_call>{"name": "open_app", "arguments": {"app": "calc; whoami"}}</tool_call>'
        )
        self.assertFalse(bad_app[0]["result"].success)
        self.assertEqual(bad_app[0]["approval"].status.value, "unavailable")


if __name__ == "__main__":
    unittest.main()
