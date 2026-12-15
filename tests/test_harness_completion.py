import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from unittest import mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from src.daemon.approvals import ApprovalApi
from src.daemon.oia_harness import (
    OiaComputerUseApprovalGate,
    authenticate_typed_decision,
    build_approval_service,
)
from src.daemon.service import LilaDaemon, _make_api_handler
from src.harness.capability_learning import CapabilityPromotionService
from src.harness.executor import HarnessExecutor
from src.harness.extended_tools import (
    _computer_act,
    _screen_capture,
    configure_computer_use,
    register_extended_tools,
)
from src.harness.pending_invocations import PendingInvocationError
from src.harness.system_tools import (
    configure_runtime_services,
    register_all_system_tools,
)
from src.harness.tools import Tool, ToolArg, ToolResult, get_registry, register_tool
from src.harness.visual_perception import CaptureScope, VisualPerceptionBroker
from src.oia import OIAError, OwnerAuthenticationService, OwnerProfile
import src.harness.extended_tools as ext_mod
import src.harness.system_tools as sys_mod


PHRASE = "violet orchard window copper lantern river"
OWNER_KEY = bytearray(b"harness-completion-owner-key-32b")


class _FakeOwnerStore:
    enrolled = True

    def profile(self):
        return OwnerProfile("test-owner", "owner-key-hc", 0)

    def credential(self):
        raise AssertionError("Test overrides _unlock directly.")


def _make_owner() -> OwnerAuthenticationService:
    owner = OwnerAuthenticationService(_FakeOwnerStore())

    def _unlock(candidate, *, source):
        if candidate != PHRASE:
            raise OIAError("owner_authentication.failed")
        return bytearray(OWNER_KEY)

    owner._unlock = _unlock
    return owner


class HarnessCompletionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = get_registry()
        self.prev_tools = dict(self.registry._tools)
        self.prev_broker = ext_mod._DEFAULT_VISUAL_BROKER
        self.prev_gate = ext_mod._DEFAULT_APPROVAL_GATE
        self.prev_executor = sys_mod._RUNTIME_HARNESS_EXECUTOR
        self.prev_comp = sys_mod._RUNTIME_COMPOSITION_ENGINE
        self.prev_coord = sys_mod._RUNTIME_MULTI_AGENT_COORDINATOR
        self.addCleanup(self._restore_globals)

        self.registry._tools.clear()
        register_all_system_tools(self.registry)
        register_extended_tools(self.registry)

        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.owner = _make_owner()
        self.cu_gate = OiaComputerUseApprovalGate(default_ttl_s=30.0)
        self.approval_service = build_approval_service(
            self.owner,
            self.registry,
            computer_use_approval_gate=self.cu_gate,
        )
        self.executor = HarnessExecutor(
            log_dir=os.path.join(self.tmpdir.name, "logs"),
            workspace_root=self.tmpdir.name,
            approval_continuation_service=self.approval_service,
        )
        sys_mod._RUNTIME_COMPOSITION_ENGINE = None
        sys_mod._RUNTIME_MULTI_AGENT_COORDINATOR = None
        configure_runtime_services(harness_executor=self.executor)

    def _restore_globals(self) -> None:
        self.registry._tools.clear()
        self.registry._tools.update(self.prev_tools)
        ext_mod._DEFAULT_VISUAL_BROKER = self.prev_broker
        ext_mod._DEFAULT_APPROVAL_GATE = self.prev_gate
        sys_mod._RUNTIME_HARNESS_EXECUTOR = self.prev_executor
        sys_mod._RUNTIME_COMPOSITION_ENGINE = self.prev_comp
        sys_mod._RUNTIME_MULTI_AGENT_COORDINATOR = self.prev_coord

    def _submit_tool(self, name: str, arguments: dict):
        payload = json.dumps({"name": name, "arguments": arguments})
        res = self.executor.process(f"<tool_call>{payload}</tool_call>")
        self.assertEqual(len(res), 1)
        return res[0]

    def test_all_13_new_oia_resolvers_and_compose_workflow_are_reviewable_and_power_action_fails_closed(self) -> None:
        api = ApprovalApi(self.approval_service)
        wf_json = json.dumps({
            "workflow_id": "wf-review-1",
            "name": "Inspect Host",
            "steps": [{"step_id": "s1", "tool_name": "current_time", "static_args": {}}],
        })
        cases = [
            ("tcp_connect", {"host": "127.0.0.1", "port": 9000, "data": "secret=raw"}),
            ("udp_send", {"host": "127.0.0.1", "port": 9001, "data": "hello"}),
            ("tcp_listen", {"port": 9002, "timeout": 1}),
            ("wifi_connect", {"ssid": "HomeNet", "password": "SuperSecretWifiPassword123"}),
            ("gpio_write", {"pin": 17, "value": 1}),
            ("gpio_read", {"pin": 17}),
            ("i2c_transfer", {"bus": 1, "addr": 32, "write": "aa", "read_len": 2}),
            ("spi_transfer", {"device": "/dev/spidev0.0", "data": "ff", "speed": 500000}),
            ("serial_write", {"port": "/dev/ttyUSB0", "data": "AT\r\n", "baud": 115200}),
            ("serial_read", {"port": "/dev/ttyUSB0", "baud": 115200, "timeout": 1}),
            ("screen_capture", {"owner_gesture_id": "raw-gesture-secret", "approval_token": "raw-tok-secret", "target_label": "Editor"}),
            ("computer_observe", {"owner_gesture_id": "raw-gesture-secret", "target_label": "Editor"}),
            ("computer_act", {"action_kind": "type_text", "capture_id": "cap-1", "approval_token": "raw-cu-tok", "text": "SensitivePasswordValue"}),
            ("compose_workflow", {"workflow_json": wf_json}),
        ]

        for name, args in cases:
            with self.subTest(tool=name):
                item = self._submit_tool(name, args)
                self.assertEqual(item["approval"].status.value, "pending", item["result"].error)
                inv_id = item["approval"].invocation_id
                detail = api.get_pending(inv_id)
                self.assertEqual(detail.kind, "pending")
                self.assertTrue(detail.request.approval_ready, detail.request.display_block_reason)
                api.require_reviewable(inv_id)
                encoded = json.dumps(detail.to_dict())
                self.assertNotIn("SuperSecretWifiPassword123", encoded)
                self.assertNotIn("SensitivePasswordValue", encoded)
                self.assertNotIn("raw-gesture-secret", encoded)
                self.assertNotIn("raw-tok-secret", encoded)
                self.assertNotIn("raw-cu-tok", encoded)
                self.approval_service.cancel(inv_id)

        # power_action MUST stay without a reviewed resolver (fail-closed sentinel)
        power_item = self._submit_tool("power_action", {"action": "status"})
        self.assertEqual(power_item["approval"].status.value, "unavailable")
        self.assertEqual(power_item["approval"].reason_code, "target.binding_policy_unavailable")

    def test_file_mutation_approvals_work_and_detect_toctou_before_approval(self) -> None:
        target = Path(self.tmpdir.name) / "note.txt"
        target.write_text("line1\n", encoding="utf-8")

        # 1) file_write submits & executes after owner decision (previously failed with target_adapter_unavailable)
        new_file = Path(self.tmpdir.name) / "created.txt"
        write_item = self._submit_tool("file_write", {"path": str(new_file), "content": "hello lila"})
        self.assertEqual(write_item["approval"].status.value, "pending", write_item["result"].error)
        res_write = authenticate_typed_decision(
            self.owner, self.approval_service, write_item["approval"].invocation_id, PHRASE, "approve"
        )
        self.assertEqual(res_write.status.value, "approved")
        self.assertEqual(new_file.read_text(encoding="utf-8"), "hello lila")

        # 2) TOCTOU protection on file_delete if underlying file changes between submit and approval
        del_item = self._submit_tool("file_delete", {"path": str(target)})
        self.assertEqual(del_item["approval"].status.value, "pending")
        inv_id = del_item["approval"].invocation_id
        # Mutate the target file on disk (different size & mtime) before owner approves
        target.write_text("line1\nextra tampered content\n", encoding="utf-8")
        with self.assertRaises(PendingInvocationError):
            authenticate_typed_decision(self.owner, self.approval_service, inv_id, PHRASE, "approve")
        self.assertEqual(self.approval_service.get_result(inv_id).status.value, "invalidated")
        self.assertTrue(target.exists())

        # 3) Fresh file_delete succeeds when unmutated
        del_item2 = self._submit_tool("file_delete", {"path": str(target)})
        res_del = authenticate_typed_decision(
            self.owner, self.approval_service, del_item2["approval"].invocation_id, PHRASE, "approve"
        )
        self.assertEqual(res_del.status.value, "approved")
        self.assertFalse(target.exists())

    def test_oia_computer_use_approval_gate_enforces_fail_closed_and_dispatches_via_oia(self) -> None:
        broker = VisualPerceptionBroker(default_ttl_s=20.0)
        gate = OiaComputerUseApprovalGate(default_ttl_s=10.0)

        # Direct gate rejections: missing, forged, wrong action, wrong capture, single-use
        self.assertFalse(gate.authorize(action_kind="click", capture_id="c1", approval_token=None))
        self.assertFalse(gate.authorize(action_kind="click", capture_id="c1", approval_token="forged"))
        tok = gate.issue_token(action_kind="click", capture_id="c1", invocation_id="inv-1")
        self.assertFalse(gate.authorize(action_kind="type_text", capture_id="c1", approval_token=tok))
        self.assertFalse(gate.authorize(action_kind="click", capture_id="c2", approval_token=tok))
        self.assertTrue(gate.authorize(action_kind="click", capture_id="c1", approval_token=tok))
        # Burned after single use
        self.assertFalse(gate.authorize(action_kind="click", capture_id="c1", approval_token=tok))

        # Expired token fails closed
        exp_tok = gate.issue_token(action_kind="click", capture_id="c1", invocation_id="inv-2", ttl_s=0.05)
        import time as _time
        _time.sleep(0.08)
        self.assertFalse(gate.authorize(action_kind="click", capture_id="c1", approval_token=exp_tok))

        # Direct tool invocation fails closed without OIA dispatch context / valid token
        configure_computer_use(broker=broker, approval_gate=self.cu_gate)
        fail_res = _computer_act(action_kind="click", capture_id="missing", approval_token="invalid", x=1, y=1)
        self.assertFalse(fail_res.success)
        fail_cap = _screen_capture(owner_gesture_id="bad", approval_token="invalid")
        self.assertFalse(fail_cap.success)

        # End-to-end OIA approval -> dispatch_context -> ComputerUseAdapter
        gesture = broker.issue_owner_gesture_token(CaptureScope.WINDOW)
        obs = broker.capture_explicit(
            initiator="owner_gesture",
            owner_gesture_id=gesture,
            scope=CaptureScope.WINDOW,
            target_label="App",
            image_bytes=b"png-bytes",
            width=800,
            height=600,
        )
        broker.observe_vision_metadata(obs.capture_id)

        executed_inputs = []

        class _FakeInputBackend:
            def execute(self, kind, **kw):
                executed_inputs.append((kind.value, kw))
                return {"dispatched": True, "x": kw.get("x"), "y": kw.get("y")}

        class _FakeCaptureBackend:
            def capture(self, **_kw):
                return {
                    "image_bytes": b"after-bytes",
                    "width": 800,
                    "height": 600,
                    "ocr_text": "Done",
                }

        with mock.patch("src.harness.extended_tools.NativeInputBackend", return_value=_FakeInputBackend()), \
             mock.patch("src.harness.extended_tools.NativeScreenCaptureBackend", return_value=_FakeCaptureBackend()):
            item = self._submit_tool("computer_act", {
                "action_kind": "click",
                "capture_id": obs.capture_id,
                "x": 120,
                "y": 240,
            })
            self.assertEqual(item["approval"].status.value, "pending", item["result"].error)
            inv_id = item["approval"].invocation_id
            outcome = authenticate_typed_decision(self.owner, self.approval_service, inv_id, PHRASE, "approve")
            self.assertEqual(outcome.status.value, "approved", outcome.tool_result)
            self.assertIsNotNone(outcome.tool_result)
            self.assertTrue(outcome.tool_result.success)
            self.assertEqual(len(executed_inputs), 1)
            self.assertEqual(executed_inputs[0][0], "click")
            self.assertEqual(executed_inputs[0][1]["x"], 120)
            self.assertIsNone(self.cu_gate.current_dispatch_token())

    def test_capability_live_hot_reload_persistence_and_daemon_sse_events(self) -> None:
        with tempfile.TemporaryDirectory() as cap_dir:
            svc = CapabilityPromotionService(initial_catalog={"file_read": "sha-v1"}, storage_dir=cap_dir)
            svc.submit_candidate(
                capability_id="cap.live.double",
                version="1.0.0",
                source_code="def execute(value: int) -> int:\n    return value * 2\n",
                test_code="assert execute(3) == 6\n",
                provenance={"origin": "owner_authored"},
            )
            ev = svc.evaluate_candidate("cap.live.double")
            self.assertTrue(ev.tests_passed)
            svc.attach_live_registries(tool_registry=self.registry, live_reload=True)
            v2 = svc.promote("cap.live.double", owner_approved=True)
            self.assertIn("cap.live.double", svc.hot_loaded_tools)
            self.assertIsNotNone(self.registry.get("cap.live.double"))
            self.assertEqual(self.registry.get("cap.live.double").execute(value=7).data, 14)

            # Reload in fresh service + fresh ToolRegistry simulates daemon restart
            fresh_reg = type(self.registry)()
            reloaded = CapabilityPromotionService(storage_dir=cap_dir)
            loaded = reloaded.attach_live_registries(tool_registry=fresh_reg, live_reload=True)
            self.assertEqual(loaded, ["cap.live.double"])
            self.assertIsNotNone(fresh_reg.get("cap.live.double"))
            self.assertEqual(fresh_reg.get("cap.live.double").execute(value=9).data, 18)

            # Rollback unregisters cleanly
            reloaded.rollback(target_version=1)
            self.assertIsNone(fresh_reg.get("cap.live.double"))
            self.assertEqual(reloaded.current_catalog.version, v2.version + 1)

            # Verify HTTP promote/rollback emits SSE events on daemon.event_stream
            token = "daemon-test-token-with-sufficient-length-123456"
            daemon = LilaDaemon(port=8765, api_token=token, voice=False)
            daemon.owner_authentication_service = self.owner
            daemon.lila = SimpleNamespace(approval_continuation_service=self.approval_service)
            svc2 = CapabilityPromotionService(initial_catalog={"file_read": "sha-v1"}, storage_dir=cap_dir + "_http")
            svc2.submit_candidate(
                capability_id="cap.sse.triple",
                version="1.0.0",
                source_code="def execute(n: int) -> int:\n    return n * 3\n",
                test_code="assert execute(2) == 6\n",
                provenance={"origin": "owner_authored"},
            )
            svc2.evaluate_candidate("cap.sse.triple")
            svc2.attach_live_registries(tool_registry=self.registry, live_reload=True)
            daemon.capability_learning = svc2

            server = ThreadingHTTPServer(("127.0.0.1", 0), _make_api_handler(daemon, token))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                cursor = daemon.event_stream.current_cursor
                # Bare boolean approval without OIA proof must be rejected
                blocked_req = Request(
                    f"http://127.0.0.1:{server.server_port}/capabilities/candidates/cap.sse.triple/promote",
                    data=json.dumps({"owner_approved": True}).encode("utf-8"),
                    method="POST",
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "application/json",
                    },
                )
                with self.assertRaises(HTTPError) as ctx:
                    urlopen(blocked_req, timeout=3)
                self.assertEqual(ctx.exception.code, 403)
                ctx.exception.close()

                for route, body in (
                    ("capabilities/candidates/cap.sse.triple/promote", {"phrase": PHRASE}),
                    ("capabilities/rollback", {"target_version": 1}),
                ):
                    req = Request(
                        f"http://127.0.0.1:{server.server_port}/{route}",
                        data=json.dumps(body).encode("utf-8"),
                        method="POST",
                        headers={
                            "Authorization": f"Bearer {token}",
                            "Content-Type": "application/json",
                        },
                    )
                    with urlopen(req, timeout=3) as resp:
                        self.assertEqual(resp.status, 200)
                        if route.endswith("/promote"):
                            prom_body = json.loads(resp.read().decode("utf-8"))
                            self.assertTrue(prom_body["oia_proof"]["oia_verified"])
                batch = daemon.event_stream.poll_since(cursor)
                ev_types = [e["event_type"] for e in batch["events"]]
                self.assertIn("capability.promoted", ev_types)
                self.assertIn("capability.rolled_back", ev_types)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_compose_workflow_runs_auto_dag_rolls_back_and_blocks_policy_bypass(self) -> None:
        undo_log = []
        register_tool(Tool(
            "safe_step_a",
            "Auto step A",
            [ToolArg("label", "string", "Label")],
            lambda label: ToolResult(True, f"A:{label}", data={"token_id": f"id-{label}"}),
            category="system",
            risk="low",
            permission="auto",
        ))
        register_tool(Tool(
            "safe_step_undo",
            "Auto undo",
            [ToolArg("token_id", "string", "Token ID")],
            lambda token_id: undo_log.append(token_id) or ToolResult(True, f"undid {token_id}"),
            category="system",
            risk="low",
            permission="auto",
        ))
        register_tool(Tool(
            "safe_step_b",
            "Auto step B",
            [ToolArg("token_id", "string", "Token ID"), ToolArg("fail", "bool", "Fail flag", required=False, default=False)],
            lambda token_id, fail=False: (
                ToolResult(False, "", "boom")
                if fail
                else ToolResult(True, f"B:{token_id}", data={"joined": f"ok:{token_id}"})
            ),
            category="system",
            risk="low",
            permission="auto",
        ))
        from src.harness.permissions import POLICIES
        POLICIES["safe_step_a"] = ("low", "auto")
        POLICIES["safe_step_undo"] = ("low", "auto")
        POLICIES["safe_step_b"] = ("low", "auto")
        self.addCleanup(lambda: [POLICIES.pop(k, None) for k in ("safe_step_a", "safe_step_undo", "safe_step_b")])

        compose_tool = self.registry.get("compose_workflow")
        self.assertIsNotNone(compose_tool)

        # 1) Happy path with $ctx + $prev + output_contract
        ok_wf = {
            "workflow_id": "wf-ok",
            "name": "Safe DAG",
            "steps": [
                {
                    "step_id": "s1",
                    "tool_name": "safe_step_a",
                    "input_bindings": {"label": "$ctx.tag"},
                    "output_contract": {"required_keys": ["token_id"]},
                    "rollback_tool": "safe_step_undo",
                    "rollback_args": {"token_id": "$prev.s1.token_id"},
                },
                {
                    "step_id": "s2",
                    "tool_name": "safe_step_b",
                    "input_bindings": {"token_id": "$prev.s1.token_id"},
                    "output_contract": {"required_keys": ["joined"]},
                },
            ],
        }
        res_ok = compose_tool.execute(workflow_json=json.dumps(ok_wf), context_json=json.dumps({"tag": "alpha"}))
        self.assertTrue(res_ok.success, res_ok.error)
        self.assertEqual(res_ok.data["completed_steps"], ["s1", "s2"])
        self.assertEqual(undo_log, [])

        # 2) Failure triggers reverse rollback
        fail_wf = dict(ok_wf, workflow_id="wf-fail")
        fail_wf["steps"] = [
            ok_wf["steps"][0],
            {
                "step_id": "s2",
                "tool_name": "safe_step_b",
                "static_args": {"fail": True},
                "input_bindings": {"token_id": "$prev.s1.token_id"},
            },
        ]
        res_fail = compose_tool.execute(workflow_json=json.dumps(fail_wf), context_json=json.dumps({"tag": "beta"}))
        self.assertFalse(res_fail.success)
        self.assertTrue(res_fail.data["rolled_back"])
        self.assertEqual(undo_log, ["id-beta"])

        # 3) Approval-gated inner tool (`bash`) MUST be blocked and trigger rollback (zero policy bypass)
        bypass_wf = {
            "workflow_id": "wf-bypass",
            "name": "Bypass Attempt",
            "steps": [
                ok_wf["steps"][0],
                {
                    "step_id": "s2",
                    "tool_name": "bash",
                    "static_args": {"command": "echo hacked"},
                },
            ],
        }
        res_bypass = compose_tool.execute(workflow_json=json.dumps(bypass_wf), context_json=json.dumps({"tag": "gamma"}))
        self.assertFalse(res_bypass.success)
        self.assertIn("blocked by policy", res_bypass.error or "")
        self.assertTrue(res_bypass.data["rolled_back"])
        self.assertEqual(undo_log, ["id-beta", "id-gamma"])

    def test_delegate_subtasks_isolation_conflict_verification_and_authz(self) -> None:
        delegate_tool = self.registry.get("delegate_subtasks")
        self.assertIsNotNone(delegate_tool)

        # 1) Read-only specialist subtasks with real auto tool + conflicting claims -> VERIFICATION triggered
        probe_file = Path(self.tmpdir.name) / "readme.txt"
        probe_file.write_text("harness verified\n", encoding="utf-8")
        tasks = [
            {
                "task_id": "t-research",
                "role": "research",
                "objective": "Read note and inspect time",
                "context_inputs": {
                    "tool_calls": [
                        {"name": "file_read", "arguments": {"path": str(probe_file)}},
                        {"name": "current_time", "arguments": {}},
                    ],
                    "claims": {"mode": "asi"},
                },
            },
            {
                "task_id": "t-eng",
                "role": "engineering",
                "objective": "Check status claim",
                "context_inputs": {
                    "tool_calls": [{"name": "self_status", "arguments": {}}],
                    "claims": {"mode": "legacy"},
                },
            },
        ]
        res = delegate_tool.execute(tasks_json=json.dumps(tasks))
        self.assertTrue(res.success, res.error)
        self.assertTrue(res.data["verification_triggered"])
        self.assertFalse(res.data["verified"])
        self.assertEqual(len(res.data["conflicts_detected"]), 1)
        self.assertEqual(res.data["conflicts_detected"][0]["claim_key"], "mode")

        # 2) Unauthorized write_paths rejected fail-closed
        write_attempt = [{
            "task_id": "t-write",
            "role": "engineering",
            "objective": "Attempt unauthorized write",
            "write_paths": [str(probe_file)],
        }]
        res_write_deny = delegate_tool.execute(tasks_json=json.dumps(write_attempt))
        self.assertFalse(res_write_deny.success)
        self.assertIn("no write_paths authorized", res_write_deny.error or "")

        # 3) Disallowed/approval-gated inner tool (`bash`) rejected fail-closed
        bash_attempt = [{
            "task_id": "t-bash",
            "role": "research",
            "objective": "Attempt bash bypass",
            "context_inputs": {"tool_calls": [{"name": "bash", "arguments": {"command": "id"}}]},
        }]
        res_bash_deny = delegate_tool.execute(tasks_json=json.dumps(bash_attempt))
        self.assertFalse(res_bash_deny.success)
        self.assertIn("not allowed", res_bash_deny.error or "")

    def test_daemon_defaults_to_lazy_tools_and_fits_within_4096_context(self) -> None:
        from src.core.lilacore import LilaCore

        daemon = LilaDaemon(voice=False, headless=True, port=8765, api_token="x" * 40)
        core_mock = mock.Mock()
        with mock.patch("src.daemon.service.LilaCore", return_value=core_mock) as factory:
            env_unset = dict(os.environ)
            env_unset.pop("LILA_LAZY_TOOLS", None)
            with mock.patch.dict(os.environ, env_unset, clear=True):
                daemon._create_lila_core()
            self.assertIs(factory.call_args.kwargs["lazy_tools"], True)

            factory.reset_mock()
            with mock.patch.dict(os.environ, {"LILA_LAZY_TOOLS": "0"}, clear=False):
                daemon._create_lila_core()
            self.assertIs(factory.call_args.kwargs["lazy_tools"], False)

        # Verify all 50 OIA-enabled tools fit cleanly within n_ctx=4096 when lazy_tools=True
        self.registry._tools.clear()
        core = LilaCore(
            api_mode=True,
            lazy_tools=True,
            approval_continuation_service=self.approval_service,
            memory_md_path=os.path.join(self.tmpdir.name, "mem.md"),
            log_dir=os.path.join(self.tmpdir.name, "core_logs"),
        )
        try:
            core.boot()
            static_prefix = core._build_static_system_prefix()
            full_prompt = core._build_system_prompt()
            self.assertIsNotNone(core._harness)
            self.assertLess(len(static_prefix), 6000)
            self.assertLess(len(full_prompt), 8000)
            self.assertIn("RUNTIME CAPABILITIES (COMPACT INDEX", full_prompt)
            self.assertIn("- filesystem:", full_prompt)

            # If local .asi cartridge is present on disk, verify tightened BPE token budget
            asi_path = next(
                (
                    p
                    for p in (
                        Path("/home/ticket/workspaces/lila/models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.asi"),
                        Path("/home/ticket/workspaces/lila/models/qwen35_0.8b.asi"),
                    )
                    if p.is_file()
                ),
                None,
            )
            if asi_path is not None:
                from src.core.asi_backend import AsiRuntime
                rt = AsiRuntime(str(asi_path), n_ctx=4096, n_threads=1)
                try:
                    sp_ids = rt._encode_message_tokens("system", static_prefix, close_message=False)
                    fp_ids = rt._encode_message_tokens("system", full_prompt, close_message=True)
                    self.assertLess(len(sp_ids), 1200)
                    self.assertLess(len(fp_ids), 1600)
                finally:
                    rt.close()
        finally:
            core.shutdown()


if __name__ == "__main__":
    unittest.main()
