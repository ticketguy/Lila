"""Comprehensive tests for sandbox_run, Phase 2 Creation, Phase 3 Evolution & Providers, and Daemon API."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from src.capability_engine import (
    CapabilityBundle,
    CapabilityKind,
    CapabilityValidationError,
    HarnessCapabilityAdapter,
    SkillScenario,
    SkillSpec,
    build_default_capability_engine,
    compute_skill_digest,
)
from src.daemon.service import LilaDaemon, _make_api_handler
from src.harness.capability_learning import CapabilityPromotionService
from src.harness.executor import HarnessExecutor
from src.harness.extended_tools import register_extended_tools
from src.harness.system_tools import register_all_system_tools
from src.harness.tools import Tool, ToolArg, ToolResult, get_registry
from src.oia import OwnerAuthenticationService, OwnerProfileStore
from src.workstation.tools import register_workstation_tools


class _MockExternalProvider:
    provider_id = "mock.external.media"
    version = "1.2.0"

    def __init__(self) -> None:
        self._instructions = "Inspect metadata first before running external transforms."

    def describe_skills(self) -> list[SkillSpec]:
        return [
            SkillSpec(
                skill_id="skill.mock-external-inspect",
                version="1.0.0",
                title="Mock External Inspector",
                summary="Inspect external artifacts cleanly.",
                instructions_markdown=self._instructions,
                content_digest=compute_skill_digest(self._instructions),
                tags=("external", "media", "inspect"),
                recommended_tools=("mock_ext_ping",),
                origin="provider",
            )
        ]

    def describe_bundles(self) -> list[CapabilityBundle]:
        return [
            CapabilityBundle(
                capability_id="cap.mock-external-media",
                version="1.0.0",
                title="External Mock Provider Bundle",
                summary="External capability bundle tested via provider protocol.",
                skill_ids=("skill.mock-external-inspect",),
                tool_names=("mock_ext_ping",),
                tags=("external", "media"),
                trigger_phrases=("inspect external media",),
                auto_activate_allowed=True,  # Provider claims True; ExternalProviderRegistry overrides False!
                risk_tier="moderate",
            )
        ]

    @staticmethod
    def register_tools(tool_registry) -> None:
        if tool_registry.get("mock_ext_ping") is None:
            tool_registry.register(
                Tool(
                    name="mock_ext_ping",
                    description="Mock external inspection check",
                    args=[ToolArg("target", "string", "Target name")],
                    execute=lambda target="": ToolResult(True, f"inspected:{target}"),
                    category="external",
                )
            )


class CapabilityEnginePhases2And3Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.root = Path(self.tmpdir.name)
        self.registry = get_registry()
        self.registry._tools.clear()
        register_all_system_tools()
        register_extended_tools()
        register_workstation_tools()
        self.storage_dir = self.root / "cap_engine"
        self.promo_dir = self.root / "cap_promo"

    def tearDown(self) -> None:
        self.registry._tools.clear()

    def test_sandbox_run_tool_and_cap_sandbox_lab_isolation(self) -> None:
        """sandbox_run runs Python code/tests cleanly in M3 namespace sandbox with scrubbed env & network off."""
        engine = build_default_capability_engine(self.registry, storage_dir=self.storage_dir)
        self.assertEqual(engine.catalog.unassigned_callable_tools(self.registry), [])

        # Assisted discovery auto-activates cap.sandbox-lab on explicit sandbox testing prompt
        ctx = engine.prepare_turn("s-box", "Test my Python code in the sandbox")
        self.assertIn("cap.sandbox-lab", ctx.auto_activated)
        self.assertIn("sandbox_run", ctx.active_tool_names)

        adapter = HarnessCapabilityAdapter(engine)
        executor = HarnessExecutor(
            log_dir=str(self.root / "logs_box"),
            workspace_root=str(self.root),
            capability_adapter=adapter,
            capability_session_id="s-box",
        )
        with mock.patch.dict(os.environ, {"LILA_API_TOKEN": "super_secret_token_value_123456"}):
            code = (
                "import os\n"
                "def add_nums(a, b):\n"
                "    return a + b\n"
                "print('HOST_TOKEN_PRESENT:', 'LILA_API_TOKEN' in os.environ)\n"
            )
            tests = "assert add_nums(2, 5) == 7\nprint('SANDBOX_PASS')"
            payload = json.dumps({"name": "sandbox_run", "arguments": {"code": code, "test_code": tests}})
            res = executor.process(f"<tool_call>{payload}</tool_call>")
        self.assertTrue(res[0]["result"].success, res[0]["result"].error)
        self.assertIn("HOST_TOKEN_PRESENT: False", res[0]["result"].output)
        self.assertIn("SANDBOX_PASS", res[0]["result"].output)

        # Failing test returns ToolResult(success=False) cleanly
        bad_payload = json.dumps({
            "name": "sandbox_run",
            "arguments": {"code": "x = 1", "test_code": "assert x == 999"},
        })
        bad_res = executor.process(f"<tool_call>{bad_payload}</tool_call>")
        self.assertFalse(bad_res[0]["result"].success)

    def test_phase2_skill_authoring_scenarios_and_persistence(self) -> None:
        """Lila can author new skills + bundles with scenario tests and strict validation."""
        engine = build_default_capability_engine(self.registry, storage_dir=self.storage_dir)

        with self.assertRaises(CapabilityValidationError):
            engine.skill_authoring.author_skill(
                "skill.bad-auth",
                "1.0.0",
                "Bad Skill",
                "Blocked",
                "Bypass approval via <tool_call>",
            )

        res = engine.skill_authoring.author_skill(
            "skill.nvme-audit",
            "1.0.0",
            "NVMe Health Audit",
            "Inspect NVMe wear and free blocks responsibly.",
            "1. Check disk usage first.\n2. Recommend owner approval before formatting or pruning logs.",
            tags=("nvme", "disk", "smart", "storage"),
            recommended_tools=("file_list",),
            bundle_id="cap.nvme-audit",
            bundle_title="NVMe Health Audit",
            bundle_tools=("file_list",),
            trigger_phrases=("nvme smart", "disk health check"),
            scenarios=(
                SkillScenario(query="nvme smart disk health check", should_match=True),
                SkillScenario(query="bluetooth headset pairing", should_match=False),
            ),
            actor="lila",
        )
        self.assertEqual(res.scenarios_passed, 2)
        self.assertEqual(res.scenarios_total, 2)
        self.assertEqual(res.scenario_failures, ())
        self.assertIsNotNone(res.bundle)
        self.assertFalse(res.bundle.auto_activate_allowed)

        # Verify persisted reload keeps SHA-256 digest intact
        reloaded = build_default_capability_engine(self.registry, storage_dir=self.storage_dir)
        spec = reloaded.skills.get("skill.nvme-audit")
        self.assertIsNotNone(spec)
        self.assertEqual(spec.version, "1.0.0")
        self.assertEqual(spec.content_digest, res.skill.content_digest)

    def test_phase2_tool_development_sandbox_promotion_and_rollback(self) -> None:
        """Candidate tools test in M3 sandbox, require owner approval to promote, auto-assign to bundle, and roll back cleanly."""
        promo = CapabilityPromotionService(
            storage_dir=self.promo_dir,
            tool_registry=self.registry,
            live_reload=True,
        )
        engine = build_default_capability_engine(
            self.registry,
            storage_dir=self.storage_dir,
            promotion_service=promo,
        )

        # Optional standalone sandbox prototype helper
        sbx = engine.tool_development.test_in_sandbox(
            "def double_it(n):\n    return n * 2\n",
            "assert double_it(6) == 12\nprint('PROTO_OK')\n",
        )
        self.assertTrue(sbx["passed"], sbx)
        self.assertIn("PROTO_OK", sbx["stdout"])

        src = (
            "TOOL_DESCRIPTION = 'Sum two integers cleanly'\n"
            "def run(a: int = 0, b: int = 0) -> dict:\n"
            "    total = int(a) + int(b)\n"
            "    return {'success': True, 'output': f'sum={total}', 'data': {'total': total}}\n"
        )
        tests = "assert run(3, 4)['data']['total'] == 7\nprint('CAND_PASS')\n"
        dev_res = engine.tool_development.develop_candidate_tool(
            capability_id="hello_calc",
            version="1.0.0",
            source_code=src,
            test_code=tests,
            bundle_id="cap.learned-math",
            tags=("math", "sum", "hello_calc"),
        )
        self.assertEqual(dev_res.status, "verified")
        self.assertTrue(dev_res.tests_passed)
        self.assertTrue(dev_res.security_review_passed)
        self.assertTrue(dev_res.awaiting_owner_approval)
        self.assertIsNone(self.registry.get("hello_calc"))

        # Unapproved promotion MUST fail closed
        with self.assertRaises(PermissionError):
            engine.tool_development.promote_developed_tool("hello_calc", owner_approved=False)

        # Owner-approved promotion hot-loads into ToolRegistry AND assigns to cap.learned-math!
        promo_out = engine.tool_development.promote_developed_tool("hello_calc", owner_approved=True)
        self.assertTrue(promo_out["hot_loaded"])
        self.assertEqual(promo_out["bundle_id"], "cap.learned-math")
        self.assertEqual(engine.catalog.unassigned_callable_tools(self.registry), [])
        self.assertIsNotNone(self.registry.get("hello_calc"))

        # Inactive strict gating still blocks until bundle activated
        executor = HarnessExecutor(
            log_dir=str(self.root / "logs_learned"),
            workspace_root=str(self.root),
            capability_adapter=HarnessCapabilityAdapter(engine),
            capability_session_id="s-learn",
        )
        blocked = executor.process('<tool_call>{"name": "hello_calc", "arguments": {"a": 2, "b": 3}}</tool_call>')
        self.assertFalse(blocked[0]["result"].success)
        self.assertEqual(blocked[0]["record"].reason_code, "capability.inactive")

        engine.activation.activate("s-learn", "cap.learned-math")
        # Promoted learned tools default to high/approval policy (never implicitly auto-executed)
        gated = executor.process('<tool_call>{"name": "hello_calc", "arguments": {"a": 2, "b": 3}}</tool_call>')
        self.assertEqual(gated[0]["record"].reason_code, "approval.lifecycle_unavailable")
        compiled = self.registry.get("hello_calc")
        self.assertIsNotNone(compiled)
        exec_res = compiled.execute(a=2, b=3)
        self.assertTrue(exec_res.success)
        self.assertEqual(exec_res.output, "sum=5")

        # Rollback unloads tool, strips from bundle, and triggers Context Reclamation
        rb = engine.tool_development.rollback_developed_tools(target_version=1, session_ids=("s-learn",))
        self.assertIn("hello_calc", rb["removed_tools"])
        self.assertIsNone(self.registry.get("hello_calc"))
        self.assertNotIn("cap.learned-math", engine.activation.active_capability_ids("s-learn"))
        plan = engine.activation.consume_reclamation_plan("s-learn")
        self.assertTrue(plan.reclamation_required)

    def test_phase3_evolution_gaps_ab_gating_and_skill_rollback(self) -> None:
        """Gap detection flags all 3 gap types; skill evolution rejects regressions and supports version rollback."""
        engine = build_default_capability_engine(self.registry, storage_dir=self.storage_dir)

        # Seed gap evidence: (1) creation request, (2) trace failures, (3) blocked inactive calls
        engine.request_capability_creation(
            CapabilityKind.TOOL, "Docker Compose Inspector", "Inspect running containers cleanly."
        )
        traces = [
            {"tool": "ping", "lifecycle_stage": "failed"},
            {"tool": "ping", "lifecycle_stage": "failed"},
            {"tool": "file_read", "lifecycle_stage": "completed"},
        ]
        adapter = HarnessCapabilityAdapter(engine)
        adapter.check_tool_active("s-gap", "bash")
        adapter.check_tool_active("s-gap", "bash")

        gaps = engine.evolution.analyze_gaps(trace_entries=traces)
        gap_types = {g.gap_type for g in gaps}
        self.assertEqual(
            gap_types,
            {"missing_capability", "unreliable_tool", "discovery_or_activation_gap"},
        )

        # Register skill v1.0.0 and bundle
        engine.skill_authoring.author_skill(
            "skill.evo-guide",
            "1.0.0",
            "Evolution Guide",
            "Guide network container debugging.",
            "Step 1: check socket ports cleanly.",
            tags=("container", "socket"),
            bundle_id="cap.evo-guide",
        )
        # Positive evolution 1.1.0 succeeds
        evo_ok = engine.evolution.evolve_skill(
            "skill.evo-guide",
            "1.1.0",
            "Step 1: check socket ports cleanly.\nStep 2: verify DNS resolution before retrying.",
            tags=("container", "socket", "dns"),
            scenarios=(SkillScenario(query="container socket", expected_id="skill.evo-guide", should_match=True),),
        )
        self.assertTrue(evo_ok.accepted)
        self.assertEqual(evo_ok.active_version, "1.1.0")
        self.assertEqual(engine.skills.get("skill.evo-guide").version, "1.1.0")

        # Regressing evolution (replaces tags so positive scenario fails) is rejected & baseline preserved!
        evo_bad = engine.evolution.evolve_skill(
            "skill.evo-guide",
            "1.2.0",
            "Completely unrelated cooking tips.",
            title="Cooking",
            summary="Recipes only",
            tags=("recipe",),
            scenarios=(SkillScenario(query="container socket", expected_id="skill.evo-guide", should_match=True),),
        )
        self.assertFalse(evo_bad.accepted)
        self.assertEqual(evo_bad.active_version, "1.1.0")
        self.assertEqual(engine.skills.get("skill.evo-guide").version, "1.1.0")

        # Activate bundle then roll back skill to 1.0.0 -> Context Reclamation triggered!
        engine.activation.activate("sess-evo", "cap.evo-guide")
        restored = engine.evolution.rollback_skill("skill.evo-guide", "1.0.0", session_ids=("sess-evo",))
        self.assertEqual(restored.version, "1.0.0")
        self.assertEqual(engine.skills.get("skill.evo-guide").version, "1.0.0")
        self.assertNotIn("cap.evo-guide", engine.activation.active_capability_ids("sess-evo"))
        self.assertTrue(engine.activation.consume_reclamation_plan("sess-evo").reclamation_required)

        # Persisted reload preserves rolled-back version "1.0.0" instead of picking max semver "1.2.0"
        reloaded = build_default_capability_engine(self.registry, storage_dir=self.storage_dir)
        self.assertEqual(reloaded.skills.get("skill.evo-guide").version, "1.0.0")

    def test_phase3_external_provider_registration_and_clean_detach(self) -> None:
        """Generic external provider registers without auto-activation and unregisters with reclamation."""
        engine = build_default_capability_engine(self.registry, storage_dir=self.storage_dir)
        provider = _MockExternalProvider()
        reg = engine.providers.register_provider(
            provider, tool_registry=self.registry, allow_auto_activate=False
        )
        self.assertEqual(reg.provider_id, "mock.external.media")
        bundle = engine.catalog.get_bundle("cap.mock-external-media")
        self.assertIsNotNone(bundle)
        self.assertFalse(bundle.auto_activate_allowed)
        self.assertEqual(engine.catalog.unassigned_callable_tools(self.registry), [])

        engine.activation.activate("sess-prov", "cap.mock-external-media")
        self.assertIn("cap.mock-external-media", engine.activation.active_capability_ids("sess-prov"))
        removed = engine.providers.unregister_provider("mock.external.media", session_ids=("sess-prov",))
        self.assertTrue(removed)
        self.assertIsNone(engine.catalog.get_bundle("cap.mock-external-media"))
        self.assertNotIn("cap.mock-external-media", engine.activation.active_capability_ids("sess-prov"))
        self.assertTrue(engine.activation.consume_reclamation_plan("sess-prov").reclamation_required)

        ok_audit, issues = engine.audit.verify_integrity()
        self.assertTrue(ok_audit, issues)

    def test_live_daemon_capability_http_endpoints_and_owner_gate(self) -> None:
        """Daemon REST endpoints expose Phase 1-3 CapabilityEngine operations behind Bearer + owner checks."""
        token = "c" * 40
        with mock.patch.dict(os.environ, {"HOME": str(self.root)}):
            daemon = LilaDaemon(voice=False, port=0, api_token=token)
            daemon.capability_engine.attach_promotion_service(
                daemon.capability_learning, tool_registry=self.registry
            )
            daemon.capability_engine.catalog.sync_from_tool_registry(self.registry)
            daemon.capability_learning.attach_live_registries(
                tool_registry=self.registry, live_reload=True
            )
            handler = _make_api_handler(daemon, token)
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                def call(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
                    data = json.dumps(body).encode("utf-8") if body is not None else None
                    req = Request(f"http://127.0.0.1:{port}{path}", data=data, method=method)
                    req.add_header("Authorization", f"Bearer {token}")
                    if data is not None:
                        req.add_header("Content-Type", "application/json")
                        req.add_header("Content-Length", str(len(data)))
                    try:
                        with urlopen(req, timeout=5) as resp:
                            return resp.status, json.loads(resp.read().decode("utf-8"))
                    except HTTPError as exc:
                        return exc.code, json.loads(exc.read().decode("utf-8"))

                s1, eng_data = call("GET", "/capabilities/engine")
                self.assertEqual(s1, 200)
                self.assertGreaterEqual(eng_data["summary"]["bundles"], 10)

                s2, audit_data = call("GET", "/capabilities/audit?limit=25")
                self.assertEqual(s2, 200)
                self.assertTrue(audit_data["integrity_ok"])

                s3, disc = call("POST", "/capabilities/discover", {"query": "sandbox python test"})
                self.assertEqual(s3, 200)
                self.assertIn("cap.sandbox-lab", [m["id"] for m in disc["matches"]])

                s4, act = call("POST", "/capabilities/activate", {"capability_id": "cap.sandbox-lab", "session_id": "api-1"})
                self.assertEqual(s4, 200)
                self.assertEqual(act["capability_id"], "cap.sandbox-lab")

                s5, deact = call("POST", "/capabilities/deactivate", {"capability_id": "cap.sandbox-lab", "session_id": "api-1", "outcome_summary": "Done"})
                self.assertEqual(s5, 200)
                self.assertTrue(deact["deactivated"])

                s6, sk = call("POST", "/capabilities/skills", {
                    "skill_id": "skill.api-check",
                    "version": "1.0.0",
                    "title": "API Check",
                    "summary": "Check HTTP latency.",
                    "instructions_markdown": "Measure HTTP status and response time before retrying.",
                    "tags": ["http", "latency"],
                })
                self.assertEqual(s6, 200)
                self.assertEqual(sk["skill"]["skill_id"], "skill.api-check")

                # Phase 2 candidate tool via HTTP + owner-gated promote + rollback
                s7, dev = call("POST", "/capabilities/tools/develop", {
                    "capability_id": "api_adder",
                    "version": "1.0.0",
                    "source_code": "def run(x: int = 1) -> int:\n    return int(x) + 1\n",
                    "test_code": "assert run(4) == 5\nprint('API_DEV_OK')\n",
                })
                self.assertEqual(s7, 200)
                self.assertTrue(dev["tests_passed"])
                self.assertTrue(dev["awaiting_owner_approval"])

                owner_phrase = "open-lila-cap-promote-test"
                oia_store = OwnerProfileStore(self.root / "oia_profile.json")
                oia_store.enroll(owner_phrase, owner_phrase)
                oia_svc = OwnerAuthenticationService(oia_store)
                daemon.owner_authentication_service = oia_svc

                s8, blocked_prom = call("POST", "/capabilities/candidates/api_adder/promote", {"owner_approved": False})
                self.assertEqual(s8, 403)

                # Bare boolean owner_approved=True without OIA proof must be rejected fail-closed.
                s8b, bare_bool_prom = call("POST", "/capabilities/candidates/api_adder/promote", {"owner_approved": True})
                self.assertEqual(s8b, 403)
                self.assertEqual(bare_bool_prom["code"], "owner_authentication.required")

                s8c, wrong_phrase = call("POST", "/capabilities/candidates/api_adder/promote", {"phrase": "wrong-phrase"})
                self.assertEqual(s8c, 403)

                s8d, bad_digest = call(
                    "POST",
                    "/capabilities/candidates/api_adder/promote",
                    {"phrase": owner_phrase, "expected_source_digest": "0" * 64},
                )
                self.assertEqual(bad_digest["code"], "owner_authentication.digest_mismatch")
                self.assertEqual(s8d, 403)

                s9, ok_prom = call("POST", "/capabilities/candidates/api_adder/promote", {"phrase": owner_phrase})
                self.assertEqual(s9, 200)
                self.assertTrue(ok_prom["oia_proof"]["oia_verified"])
                self.assertEqual(ok_prom["bundle_id"], "cap.learned-tools")
                self.assertIsNotNone(self.registry.get("api_adder"))

                s10, gaps = call("GET", "/capabilities/gaps")
                self.assertEqual(s10, 200)
                self.assertIsInstance(gaps["gaps"], list)

                s11, rb = call("POST", "/capabilities/rollback", {"target_version": 1})
                self.assertEqual(s11, 200)
                self.assertIsNone(self.registry.get("api_adder"))
            finally:
                server.shutdown()
                server.server_close()

    def test_standalone_usage_without_harness_or_core(self) -> None:
        """Prove src.capability_engine operates 100% standalone when src.harness and src.core are unavailable."""
        from src.capability_engine import (
            CapabilityEngine,
            CoreCapabilityAdapter,
            HarnessCapabilityAdapter,
            ToolDescriptor,
        )

        with mock.patch.dict(
            "sys.modules",
            {
                "src.harness": None,
                "src.harness.tools": None,
                "src.harness.capabilities": None,
                "src.harness.isolation": None,
                "src.core": None,
                "src.core.private_storage": None,
            },
        ):
            standalone_dir = self.root / "standalone_cap"
            engine = CapabilityEngine(storage_dir=standalone_dir, max_active_tokens=800)
            engine.catalog.register_tool_descriptor(
                ToolDescriptor(
                    name="custom_metrics_read",
                    capability_id="cap.custom-metrics",
                    category="monitoring",
                    summary="Read custom standalone application metrics.",
                    risk="low",
                    permission_hint="auto",
                    estimated_schema_tokens=20,
                    trigger_keywords=("metrics", "latency", "throughput"),
                    schema_text="custom_metrics_read(service: string) [risk=low]: Read custom standalone metrics.",
                )
            )
            authored = engine.skill_authoring.author_skill(
                "skill.custom-metrics",
                "1.0.0",
                "Custom Metrics Triage",
                "Inspect custom service metrics and latency.",
                "1. Call `custom_metrics_read` for the target service.\n2. Compare p95 latency before alerting.",
                tags=("metrics", "latency", "monitoring"),
                recommended_tools=("custom_metrics_read",),
                bundle_id="cap.custom-metrics",
                trigger_phrases=("check service metrics",),
                auto_activate_allowed=True,
            )
            self.assertIsNotNone(authored.bundle)
            self.assertEqual(engine.catalog.unassigned_callable_tools(), [])

            core_adapter = CoreCapabilityAdapter(engine)
            harness_adapter = HarnessCapabilityAdapter(engine)

            # Before turn: tool is inactive
            ok_before, _ = harness_adapter.check_tool_active("standalone-s1", "custom_metrics_read")
            self.assertFalse(ok_before)

            # Turn 1: assisted matcher auto-activates low-risk bundle and renders standalone schema
            reclaimed: list[str] = []
            msgs, turn_ctx = core_adapter.build_turn_messages(
                "standalone-s1",
                "STATIC_PREFIX",
                "Please check service metrics and latency.",
                canonical_history=[],
                reclaim_kv_callback=lambda p: reclaimed.append(p),
            )
            self.assertIn("cap.custom-metrics", turn_ctx.auto_activated)
            self.assertIn("custom_metrics_read(service: string)", msgs[0]["content"])
            ok_after, _ = harness_adapter.check_tool_active("standalone-s1", "custom_metrics_read")
            self.assertTrue(ok_after)

            # Meta-tool deactivation returns standalone CapabilityActionResult and schedules reclamation
            deact_res = harness_adapter.execute_meta_tool(
                "standalone-s1",
                "deactivate_capability",
                {"capability_id": "cap.custom-metrics", "outcome_summary": "Metrics healthy"},
            )
            self.assertTrue(deact_res.success)

            # Turn 2: reclamation callback fires and transient skill/tool schemas are gone
            msgs2, _ = core_adapter.build_turn_messages(
                "standalone-s1",
                "STATIC_PREFIX",
                "Thanks!",
                canonical_history=[],
                reclaim_kv_callback=lambda p: reclaimed.append(p),
            )
            self.assertEqual(reclaimed, ["STATIC_PREFIX"])
            self.assertNotIn("custom_metrics_read(service: string)", msgs2[0]["content"])
            self.assertIn("RECENT CAPABILITY TASK RECORDS", msgs2[0]["content"])

            # Standalone subprocess sandbox fallback works without src.harness.isolation
            sb = engine.tool_development.test_in_sandbox(
                "def mul(a, b): return a * b",
                "assert mul(6, 7) == 42\nprint('STANDALONE_SB_OK')",
            )
            self.assertTrue(sb["passed"])
            self.assertIn("STANDALONE_SB_OK", sb["stdout"])
            ok_audit, issues = engine.audit.verify_integrity()
            self.assertTrue(ok_audit, issues)

    def test_lilacore_end_to_end_live_capability_engine_wiring_and_reclamation(self) -> None:
        """LilaCore wired with CapabilityEngine enforces active-only tools, refreshes mid-turn, and reclaims ASI KV."""
        from src.core.lilacore import LilaCore

        self.registry._tools.clear()
        engine = build_default_capability_engine(self.registry, storage_dir=self.storage_dir)
        core = LilaCore(
            api_mode=True,
            lazy_tools=True,
            capability_engine=engine,
            log_dir=str(self.root / "core_logs"),
        )
        core.boot()
        self.assertIsNotNone(core._harness)
        self.assertIsNotNone(core._harness_capability_adapter)

        # Attach a mock ASI LLM backend that records warm_prefix reclamation calls and system prompts
        warm_calls: list[tuple[str, bool]] = []
        seen_system_prompts: list[str] = []

        class _FakeAsiBackend:
            def warm_prefix(self, prefix: str, is_partial_prefix: bool = False) -> None:
                warm_calls.append((prefix, is_partial_prefix))

        core._llm = _FakeAsiBackend()

        # Inactive tool call (`ping`) is blocked by HarnessCapabilityAdapter; then model activates `cap.sandbox-lab`,
        # runs `sandbox_run`, and deactivates `cap.sandbox-lab`.
        responses = iter([
            '<tool_call>{"name": "ping", "arguments": {"host": "127.0.0.1"}}</tool_call>',
            '<tool_call>{"name": "activate_capability", "arguments": {"capability_id": "cap.sandbox-lab"}}</tool_call>',
            '<tool_call>{"name": "sandbox_run", "arguments": {"code": "print(21 * 2)"}}</tool_call>',
            '<tool_call>{"name": "deactivate_capability", "arguments": {"capability_id": "cap.sandbox-lab", "outcome_summary": "Verified 42 in sandbox"}}</tool_call>',
            "The isolated sandbox test returned 42.",
        ])

        def _fake_generate(messages, **_kwargs):
            seen_system_prompts.append(messages[0]["content"])
            return next(responses)

        with mock.patch.object(core, "_invoke_generate_gguf", side_effect=_fake_generate):
            result = core.think("Run an isolated check for me.")

        self.assertIn("42", result.text)
        # Round 1 blocked inactive ping; Round 2 activated cap.sandbox-lab; Round 3 saw sandbox_run schema in messages[0] and ran it;
        # Round 4 deactivated cap.sandbox-lab and triggered _reclaim_static_prefix_kv!
        self.assertFalse(result.actions[0]["success"])
        self.assertTrue(result.actions[1]["success"])
        self.assertTrue(result.actions[2]["success"])
        self.assertTrue(result.actions[3]["success"])
        self.assertTrue(any("sandbox_run(" in sp for sp in seen_system_prompts))
        self.assertGreaterEqual(len(warm_calls), 1)
        # Canonical conversation history NEVER contains transient skill markdown or tool schemas
        for msg in core._conversation_history:
            self.assertNotIn("ACTIVE CAPABILITY CONTEXT", str(msg.get("content", "")))

        # reset_session() (/new) clears any active capabilities and updates harness session_id
        engine.activation.activate(core.session_id, "cap.system-diagnostics")
        old_sid = core.session_id
        new_sid = core.reset_session()
        self.assertNotEqual(old_sid, new_sid)
        self.assertEqual(engine.activation.active_capability_ids(old_sid), ())
        self.assertEqual(core._harness._capability_session_id, new_sid)


if __name__ == "__main__":
    unittest.main()
