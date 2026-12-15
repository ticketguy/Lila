import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from unittest import mock
from urllib.request import Request, urlopen

from src.core.lilacore import LilaCore
from src.daemon.service import LilaDaemon, _make_api_handler


class HarnessFrontierPhase1To3Tests(unittest.TestCase):
    def _make_core(self, tmp_dir: str) -> LilaCore:
        core = LilaCore(api_mode=True)
        core.log_dir = Path(tmp_dir) / "logs"
        core.log_dir.mkdir(parents=True, exist_ok=True)
        core._booted = True
        return core

    def test_dynamic_max_tool_rounds_limit_message(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            core = self._make_core(tmp)
            core.max_tool_rounds = 5
            core._harness = mock.Mock()
            core._harness.has_pending_tools.return_value = True
            core._harness.process.return_value = [
                {
                    "name": "self_status",
                    "result": SimpleNamespace(success=True, output="ok", error=""),
                }
            ]
            core._harness.format_results.return_value = "self_status: ok"
            core.orchestrator = None

            step_counter = [0]

            def fake_generate_gguf(_messages, **_kwargs):
                step_counter[0] += 1
                # Emit a distinct tool call each round so duplicate-call short-circuit does not trigger.
                return f'<tool_call>{{"name": "self_status", "arguments": {{"step": {step_counter[0]}}}}}</tool_call>'

            core._generate_gguf = fake_generate_gguf

            resp_text, _, _ = core._run_harness_cycle(
                [{"role": "system", "content": "sys"}, {"role": "user", "content": "run"}],
                '<tool_call>{"name": "self_status", "arguments": {"step": 0}}</tool_call>',
            )
            self.assertIn("5-round tool execution limit", resp_text)
            self.assertNotIn("three-round", resp_text)

            # Transformers cycle should use the same dynamic message.
            step_counter[0] = 10

            def fake_generate_transformers(_prompt):
                step_counter[0] += 1
                return f'<tool_call>{{"name": "self_status", "arguments": {{"step": {step_counter[0]}}}}}</tool_call>'

            core._generate_transformers = fake_generate_transformers
            tf_text, _, _ = core._run_transformers_harness_cycle(
                "sys\n\nSammie: run\nLila:",
                '<tool_call>{"name": "self_status", "arguments": {"step": 10}}</tool_call>',
            )
            self.assertIn("5-round tool execution limit", tf_text)
            self.assertNotIn("three-round", tf_text)

    def test_working_state_survives_trimmed_history_and_compaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            core = self._make_core(tmp)
            core.n_ctx = 600
            core.max_tokens = 256
            core._working_state["objective"] = "Fix harness observability and compaction"
            core._update_working_state_from_tools(
                [
                    {"name": "file_edit", "args": {"path": "src/core/lilacore.py"}},
                    {"name": "bash", "args": {"command": "python -m unittest tests/test_service_voice_api.py"}},
                ],
                [
                    {"name": "file_edit", "result": SimpleNamespace(success=True, output="Updated lilacore.py", error="")},
                    {"name": "bash", "result": SimpleNamespace(success=True, output="Ran 10 tests - OK", error="")},
                ],
            )
            self.assertIn("src/core/lilacore.py", core._working_state["modified_files"])
            self.assertEqual(core._working_state["last_tool_outcome"]["tool"], "bash")
            self.assertEqual(core._working_state["last_test_outcome"]["tool"], "bash")

            # Fill conversation history so _trimmed_history drops older turns.
            for idx in range(12):
                core._conversation_history.append({"role": "user", "content": f"Turn {idx} " + ("x" * 160)})
                core._conversation_history.append({"role": "assistant", "content": f"Reply {idx} " + ("y" * 160)})

            trimmed = core._trimmed_history("system prompt", "continue")
            self.assertTrue(trimmed)
            self.assertIn("[Working state preserved across compaction]", trimmed[0]["content"])
            self.assertIn("Fix harness observability and compaction", trimmed[0]["content"])
            self.assertIn("src/core/lilacore.py", trimmed[0]["content"])

            # Verify _compact_working_messages_in_place also injects working state when dropping turns.
            messages = [{"role": "system", "content": "sys"}]
            for idx in range(8):
                messages.append({"role": "user", "content": f"msg {idx} " + ("z" * 180)})
                messages.append({"role": "assistant", "content": f"ans {idx} " + ("w" * 180)})
            core._compact_working_messages_in_place(messages)
            joined = "\n".join(str(m.get("content", "")) for m in messages)
            self.assertIn("[Working state preserved across compaction]", joined)
            self.assertIn("src/core/lilacore.py", joined)

    def test_think_emits_trace_id_latency_and_prefix_cache_stats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            core = self._make_core(tmp)
            core._llm = mock.Mock()
            core._llm.prefix_cache_stats = {"ram": 2, "disk": 0, "miss": 1, "session": 1}
            core._generate_gguf = lambda _messages, **_kwargs: "All done."
            activities: list[str] = []
            core.activity_callback = activities.append

            resp = core.think("Check observability")
            self.assertTrue(resp.trace_id.startswith("turn-"))
            self.assertTrue(any(resp.trace_id in msg and "latency=" in msg for msg in activities))

            log_path = core.log_dir / "interactions.jsonl"
            records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["trace_id"], resp.trace_id)
            self.assertIn("latency_ms", records[0])
            self.assertEqual(records[0]["prefix_cache_stats"], {"ram": 2, "disk": 0, "miss": 1, "session": 1})

    def test_max_think_tokens_default_uncapped_and_env_cap(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LILA_MAX_THINK_TOKENS", None)
            core = LilaCore(api_mode=True)
            self.assertEqual(core.max_think_tokens, 0)

        with mock.patch.dict(os.environ, {"LILA_MAX_THINK_TOKENS": "3"}, clear=False):
            capped_core = LilaCore(api_mode=True)
            self.assertEqual(capped_core.max_think_tokens, 3)

            call_count = [0]

            def fake_create_chat_completion(**_kwargs):
                call_count[0] += 1
                if call_count[0] == 1:
                    chunks = ["<think>", "a ", "b ", "c ", "d "]
                    return iter([{"choices": [{"delta": {"content": c}}]} for c in chunks])
                return iter([{"choices": [{"delta": {"content": "Direct answer."}}]}])

            capped_core._llm = mock.Mock()
            capped_core._llm.create_chat_completion = fake_create_chat_completion
            out = capped_core._generate_gguf([{"role": "user", "content": "hi"}])
            self.assertIn("</think>\n", out)
            self.assertIn("Direct answer.", out)
            self.assertEqual(call_count[0], 2)

    def test_unified_get_traces_and_service_status_capability_learning(self) -> None:
        token = "t" * 40
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"HOME": tmp}):
                daemon = LilaDaemon(voice=False, port=0, api_token=token)
                core_log_dir = Path(tmp) / "core_logs"
                harness_dir = core_log_dir / "harness"
                harness_dir.mkdir(parents=True, exist_ok=True)
                core_trace = harness_dir / "traces.jsonl"
                core_trace.write_text(
                    json.dumps({"trace_id": "tr-core-1", "timestamp": "2026-11-19T01:00:00Z", "tool": "file_read"}) + "\n",
                    encoding="utf-8",
                )
                daemon_trace = Path(tmp) / ".local" / "share" / "lila" / "harness_traces.jsonl"
                daemon_trace.parent.mkdir(parents=True, exist_ok=True)
                daemon_trace.write_text(
                    json.dumps({"trace_id": "tr-daemon-1", "timestamp": "2026-11-19T00:59:00Z", "tool": "self_status"}) + "\n",
                    encoding="utf-8",
                )
                daemon.lila = SimpleNamespace(log_dir=core_log_dir, gguf_path="mock.gguf")

                status_payload = daemon.service_status()
                self.assertIn("capability_learning", status_payload)
                self.assertIsInstance(status_payload["capability_learning"], dict)
                self.assertIn("candidate_count", status_payload["capability_learning"])

                handler = _make_api_handler(daemon, token)
                server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
                port = server.server_address[1]
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    req = Request(f"http://127.0.0.1:{port}/traces?limit=10")
                    req.add_header("Authorization", f"Bearer {token}")
                    with urlopen(req, timeout=5) as resp:
                        self.assertEqual(resp.status, 200)
                        traces = json.loads(resp.read().decode("utf-8"))["traces"]
                    trace_ids = [t.get("trace_id") for t in traces]
                    self.assertIn("tr-core-1", trace_ids)
                    self.assertIn("tr-daemon-1", trace_ids)
                finally:
                    server.shutdown()
                    server.server_close()

    def test_compact_working_messages_preserves_cached_prefix_and_compacts_newest_first(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            core = self._make_core(tmp)
            core.n_ctx = 1024
            core.max_tokens = 256

            # (a) When cached_prefix_count is given and uncached tail is oversized,
            # compacting the uncached tail brings total under safe_budget so the
            # entire cached prefix stays byte-identical.
            core.n_ctx = 1280
            core.max_tokens = 256
            prefix_user = "U0 " + ("p" * 900)
            prefix_asst = "A0 " + ("q" * 900)
            messages_a = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": prefix_user},
                {"role": "assistant", "content": prefix_asst},
                {"role": "user", "content": "TAIL " + ("t" * 2400)},
            ]
            core._compact_working_messages_in_place(messages_a, cached_prefix_count=3)
            self.assertEqual(messages_a[1]["content"], prefix_user)
            self.assertEqual(messages_a[2]["content"], prefix_asst)
            self.assertIn("...[truncated ", messages_a[3]["content"])

            # (b) When no uncached tail exists, Stage 1 compacts newer messages before older prefix ones.
            core.n_ctx = 1280
            messages_b = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": prefix_user},
                {"role": "assistant", "content": prefix_asst},
                {"role": "user", "content": "NEWER " + ("n" * 1600)},
                {"role": "assistant", "content": "latest asst"},
                {"role": "user", "content": "latest user"},
            ]
            core._compact_working_messages_in_place(messages_b)
            self.assertEqual(messages_b[1]["content"], prefix_user)
            self.assertEqual(messages_b[2]["content"], prefix_asst)
            self.assertIn("...[truncated ", messages_b[3]["content"])

    def test_trimmed_history_sticky_watermark_preserves_prefix_across_turns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            core = self._make_core(tmp)
            core.n_ctx = 700
            core.max_tokens = 128
            core._working_state["objective"] = "Verify prefix-preserving compaction"
            for idx in range(8):
                core._conversation_history.append({"role": "user", "content": f"U{idx} " + ("a" * 180)})
                core._conversation_history.append({"role": "assistant", "content": f"A{idx} " + ("b" * 180)})

            trimmed_1 = core._trimmed_history("system prompt", "next")
            self.assertGreater(core._history_trim_start, 0)
            self.assertTrue(trimmed_1[0]["content"].startswith("[Working state preserved across compaction]"))
            prefix_len = len(trimmed_1)

            # Appending one small turn must stay within the 25% headroom without shifting the front watermark
            # or rewriting the frozen compaction note.
            core._working_state["modified_files"].append("src/core/lilacore.py")
            core._conversation_history.append({"role": "user", "content": "short follow-up"})
            core._conversation_history.append({"role": "assistant", "content": "short answer"})
            trim_start_after = core._history_trim_start
            trimmed_2 = core._trimmed_history("system prompt", "next 2")
            self.assertEqual(trim_start_after, core._history_trim_start)
            self.assertEqual(trimmed_2[:prefix_len], trimmed_1)

            core.reset_session()
            self.assertEqual(core._history_trim_start, 0)
            self.assertIsNone(core._history_compaction_note)


if __name__ == "__main__":
    unittest.main()
