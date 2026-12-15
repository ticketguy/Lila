"""Tests for upgraded LilaHub auto-discovery, drop-in plugins/, provider lifecycle, and LilaDaemon wiring."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from src.capability_engine import CapabilityBundle, SkillSpec, compute_skill_digest
from src.daemon.service import LilaDaemon
from src.harness.tools import Tool, ToolArg, ToolRegistry, ToolResult
from src.lila_hub import LilaHub


class _CustomProvider:
    provider_id = "custom_test_provider"
    version = "0.1.0"

    def __init__(self) -> None:
        self.closed = False

    def describe_skills(self) -> list[SkillSpec]:
        inst = "Use custom ping to verify attachment."
        return [
            SkillSpec(
                skill_id="skill.custom-test",
                version="1.0.0",
                title="Custom Test Skill",
                summary="Test custom factory discovery.",
                instructions_markdown=inst,
                content_digest=compute_skill_digest(inst),
                tags=("custom", "test"),
                recommended_tools=("custom_ping",),
                origin="provider:custom_test_provider",
            )
        ]

    def describe_bundles(self) -> list[CapabilityBundle]:
        return [
            CapabilityBundle(
                capability_id="cap.custom-test",
                version="1.0.0",
                title="Custom Test Bundle",
                summary="Bundle from custom factory.",
                skill_ids=("skill.custom-test",),
                tool_names=("custom_ping",),
                tags=("custom", "test"),
                trigger_phrases=("custom ping",),
                origin="provider:custom_test_provider",
                auto_activate_allowed=False,
                risk_tier="low",
            )
        ]

    @staticmethod
    def register_tools(tool_registry: ToolRegistry) -> None:
        if tool_registry.get("custom_ping") is None:
            tool_registry.register(
                Tool(
                    name="custom_ping",
                    description="Custom ping tool",
                    args=[ToolArg("msg", "string", "Message", required=False, default="ok")],
                    execute=lambda msg="ok": ToolResult(True, f"pong:{msg}"),
                    category="general",
                )
            )

    def close(self) -> None:
        self.closed = True


class LilaHubTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.root = Path(self.tmpdir.name)

    def test_01_standalone_discovery_and_fixed_chat_bridge(self) -> None:
        # Also verify pip-installed top-level `lila_hub` import works in .venv
        import lila_hub
        self.assertTrue(hasattr(lila_hub, "LilaHub"))

        recorded_messages: list[list[dict[str, str]]] = []

        def fake_llm(messages: list[dict[str, str]]) -> str:
            recorded_messages.append(messages)
            return "hub-ok"

        hub = LilaHub(load_asi=False, custom_llm_fn=fake_llm)
        self.addCleanup(hub.close)
        comps = hub.connect()

        for mod in (
            "lila-capability-engine",
            "lila-asi",
            "lila-vtalks",
            "lila-oia",
            "lila-sensa",
        ):
            self.assertIn(mod, comps.discovered_modules)

        # Public privacy invariant enforced by sync_standalones.py
        self.assertNotIn("security_intel_available", hub.status())

        # Bug #1 fix: register_tool writes a valid ToolDescriptor to Catalog
        sample_tool = Tool(
            name="hub_probe",
            description="Probe the hub board",
            args=[ToolArg("target", "string", "Target")],
            execute=lambda target="": ToolResult(True, target),
            category="diagnostics",
        )
        hub.register_tool(sample_tool)
        desc = comps.capability_engine.catalog.get_tool("hub_probe")
        self.assertIsNotNone(desc)
        self.assertEqual(desc.name, "hub_probe")

        # Bug #2 fix: build_system_prompt / chat uses CoreCapabilityAdapter.build_turn_messages cleanly
        reply = hub.chat("Please inspect CPU health.", system_prompt="BASE_SYS")
        self.assertEqual(reply, "hub-ok")
        self.assertTrue(recorded_messages[0][0]["content"].startswith("BASE_SYS"))

    def test_02_provider_auto_discovery_isolation_and_detach(self) -> None:
        tool_reg = ToolRegistry()
        hub = LilaHub(load_asi=False)
        self.addCleanup(hub.close)
        comps = hub.connect()
        custom_instance = _CustomProvider()

        def broken_factory(**_kwargs):
            raise RuntimeError("simulated broken plugin")

        hub.register_provider_factory("broken_demo", broken_factory)
        hub.register_provider_factory("custom_demo", lambda **_kwargs: custom_instance)

        attached = hub.attach_capability_providers(
            comps.capability_engine,
            tool_registry=tool_reg,
            state_root=self.root / "state",
        )
        self.assertIn("sensa", attached)
        self.assertIn("security_intel", attached)
        self.assertIn("custom_test_provider", attached)
        self.assertNotIn("broken_demo", attached)
        self.assertIn("broken_demo", comps.provider_errors)
        self.assertIn("simulated broken plugin", comps.provider_errors["broken_demo"])

        self.assertIsNotNone(tool_reg.get("sensa_inspect_media"))
        self.assertIsNotNone(tool_reg.get("custom_ping"))
        self.assertIsNotNone(comps.capability_engine.catalog.get_bundle("media_intelligence"))
        self.assertIsNotNone(comps.capability_engine.catalog.get_bundle("cap.custom-test"))
        self.assertEqual(comps.capability_engine.catalog.unassigned_callable_tools(tool_reg), [])

        st = hub.status()
        self.assertIn("sensa", st["attached_providers"])
        self.assertIn("security_intel", st["attached_providers"])
        self.assertTrue(st["sensa_available"])
        self.assertNotIn("security_intel_available", st)

        detached = hub.detach_all_providers(comps.capability_engine)
        self.assertIn("sensa", detached)
        self.assertIn("security_intel", detached)
        self.assertIn("custom_test_provider", detached)
        self.assertTrue(custom_instance.closed)
        self.assertEqual(hub.status()["attached_providers"], [])

    def test_03_lila_daemon_hub_integration_and_cleanup(self) -> None:
        state_dir = self.root / "daemon_state"
        lock_file = self.root / "daemon.lock"
        with mock.patch.dict(os.environ, {"LILA_OIA_STORE_PATH": str(self.root / "oia_profile.json")}):
            daemon = LilaDaemon(
                headless=False,
                voice=False,
                state_root=state_dir,
                runtime_lock_path=lock_file,
                allow_remote_model=False,
            )
            self.addCleanup(daemon._cleanup)
            self.assertTrue(hasattr(daemon, "hub"))
            self.assertIn("lila-sensa", daemon.hub.status()["discovered_modules"])

            tool_reg = ToolRegistry()
            captured_core_kwargs: dict = {}

            class _FakeCore:
                def __init__(self, **kwargs):
                    captured_core_kwargs.update(kwargs)
                    self.gguf_path = "mock.asi"
                    self.session_id = "mock-sid"
                    self.approval_continuation_service = kwargs["approval_service_factory"](tool_reg)

                def shutdown(self) -> None:
                    pass

            with mock.patch("src.daemon.service.LilaCore", _FakeCore):
                daemon.lila = daemon._create_lila_core()

            self.assertIsNotNone(daemon.security_intel_provider)
            self.assertIn("sensa", daemon.hub.status()["attached_providers"])
            self.assertIn("security_intel", daemon.hub.status()["attached_providers"])
            self.assertIsNotNone(daemon.capability_engine.catalog.get_bundle("media_intelligence"))
            self.assertIsNotNone(tool_reg.get("sensa_inspect_media"))

            svc_status = daemon.service_status()
            self.assertIsInstance(svc_status.get("hub"), dict)
            self.assertIn("sensa", svc_status["hub"]["attached_providers"])

            daemon._cleanup()
            self.assertIsNone(daemon.security_intel_provider)
            self.assertEqual(daemon.hub.status()["attached_providers"], [])

    def test_04_drop_in_plugins_folder_zero_pip_discovery(self) -> None:
        plugins_dir = self.root / "dropin_plugins"
        good_dir = plugins_dir / "zero_pip_demo"
        src_dir = good_dir / "src"
        src_dir.mkdir(parents=True)

        (src_dir / "zero_pip_mod.py").write_text(
            '''
from src.capability_engine import CapabilityBundle, SkillSpec, compute_skill_digest
from src.harness.tools import Tool, ToolArg, ToolResult

EVENTS = []

class DropInDemoProvider:
    provider_id = "zero_pip_demo"
    version = "0.1.0"

    def __init__(self):
        self.closed = False

    def describe_skills(self):
        md = "Use dropin_echo to verify zero-pip folder plugins."
        return [
            SkillSpec(
                skill_id="skill.zero-pip-demo",
                version="1.0.0",
                title="Zero Pip Demo",
                summary="Demonstrates drop-in plugins/ manifest discovery.",
                instructions_markdown=md,
                content_digest=compute_skill_digest(md),
                tags=("dropin", "demo"),
                recommended_tools=("dropin_echo",),
                origin="provider:zero_pip_demo",
            )
        ]

    def describe_bundles(self):
        return [
            CapabilityBundle(
                capability_id="cap.zero-pip-demo",
                version="1.0.0",
                title="Zero Pip Demo Bundle",
                summary="Drop-in plugin bundle.",
                skill_ids=("skill.zero-pip-demo",),
                tool_names=("dropin_echo",),
                tags=("dropin", "demo"),
                trigger_phrases=("dropin echo",),
                origin="provider:zero_pip_demo",
                auto_activate_allowed=False,
                risk_tier="low",
            )
        ]

    @staticmethod
    def register_tools(tool_registry):
        if tool_registry.get("dropin_echo") is None:
            tool_registry.register(
                Tool(
                    name="dropin_echo",
                    description="Echo from drop-in plugin",
                    args=[ToolArg("text", "string", "Text")],
                    execute=lambda text="hi": ToolResult(True, f"dropin:{text}"),
                    category="general",
                )
            )

    def close(self):
        self.closed = True
        EVENTS.append("closed")


def create_provider():
    EVENTS.append("created")
    return DropInDemoProvider()


def detach_provider(engine):
    EVENTS.append("detached")
    engine.providers.unregister_provider("zero_pip_demo")
''',
            encoding="utf-8",
        )
        (good_dir / "lila_plugin.json").write_text(
            json.dumps(
                {
                    "provider_id": "zero_pip_demo",
                    "factory": "zero_pip_mod:create_provider",
                    "detach": "zero_pip_mod:detach_provider",
                    "python_paths": ["src"],
                }
            ),
            encoding="utf-8",
        )

        # Second broken drop-in folder must fail isolated without blocking good plugins
        bad_dir = plugins_dir / "broken_dropin"
        bad_dir.mkdir(parents=True)
        (bad_dir / "lila_plugin.json").write_text("{not valid json", encoding="utf-8")

        tool_reg = ToolRegistry()
        hub = LilaHub(load_asi=False, plugin_dirs=[plugins_dir])
        self.addCleanup(hub.close)
        comps = hub.connect()
        attached = hub.attach_capability_providers(
            comps.capability_engine,
            tool_registry=tool_reg,
            state_root=self.root / "state",
        )

        self.assertIn("zero_pip_demo", attached)
        self.assertIn("broken_dropin", comps.provider_errors)
        self.assertIn(str(plugins_dir.resolve()), hub.status()["plugin_dirs"])
        echo_tool = tool_reg.get("dropin_echo")
        self.assertIsNotNone(echo_tool)
        self.assertEqual(echo_tool.execute(text="works").output, "dropin:works")
        self.assertIsNotNone(comps.capability_engine.catalog.get_bundle("cap.zero-pip-demo"))

        detached = hub.detach_all_providers(comps.capability_engine)
        self.assertIn("zero_pip_demo", detached)
        import zero_pip_mod
        self.assertEqual(zero_pip_mod.EVENTS, ["created", "detached", "closed"])


if __name__ == "__main__":
    unittest.main()
