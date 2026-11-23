"""
Unit and mock-integration tests for live answer streaming and incremental UTF-8
token decoding across AsiBpeTokenizer, LilaCore, and LilaDaemon.

All tests use lightweight mock/fake model generators so no GGUF or native model
is loaded during test execution. Compatible with both unittest and pytest.
"""

from __future__ import annotations

import http.client
import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Iterator, List

from src.core.asi_backend import (
    AsiBpeTokenizer,
    AsiRuntime,
    IncrementalBpeUtf8Decoder,
    _gpt2_bytes_to_unicode,
)
from src.core.lilacore import IncrementalVisibleStreamFilter, LilaCore
from src.daemon.service import LilaDaemon, _make_api_handler
from src.harness.tools import ToolResult


def _make_byte_level_tokenizer() -> AsiBpeTokenizer:
    """Construct a byte-level BPE tokenizer where token IDs 0..255 are individual UTF-8 bytes."""
    b2u = _gpt2_bytes_to_unicode()
    tokens = [b2u[b] for b in range(256)] + ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
    return AsiBpeTokenizer(
        {
            "tokens": tokens,
            "merges": [],
            "eos_token_id": 258,
        }
    )


class TestIncrementalUtf8Decoding(unittest.TestCase):
    """Verify multi-byte UTF-8 characters split across 2-4 tokens decode without U+FFFD corruption."""

    def test_multibyte_utf8_split_across_2_to_4_tokens(self):
        tok = _make_byte_level_tokenizer()
        sample_text = (
            "Hello 🌸 日本語と絵文字🚀 — Èdè Yorùbá (ẹ kú àárọ̀) — "
            "Привет мир — مرحبا بالعالم — नमस्ते — €100"
        )
        raw_bytes = sample_text.encode("utf-8")
        # Each byte is its own token ID (0..255), so every 2-, 3-, and 4-byte
        # UTF-8 character is split across 2, 3, or 4 individual tokens.
        token_ids = list(raw_bytes)

        # Whole-sequence decode produces the exact original text.
        self.assertEqual(tok.decode(token_ids), sample_text)

        # Naive per-token decode corrupts multi-byte characters into U+FFFD.
        naive_joined = "".join(tok.decode([tid]) for tid in token_ids)
        self.assertIn("\ufffd", naive_joined)
        self.assertNotEqual(naive_joined, sample_text)

        # Incremental decoder buffers partial UTF-8 bytes across token boundaries
        # and produces the exact original text with zero U+FFFD replacement chars.
        inc = tok.create_incremental_decoder()
        pieces: List[str] = []
        for tid in token_ids:
            piece = inc.decode_token(tid, final=False)
            if piece:
                self.assertNotIn("\ufffd", piece)
                pieces.append(piece)
        tail = inc.flush()
        if tail:
            pieces.append(tail)

        self.assertEqual("".join(pieces), sample_text)
        self.assertEqual("".join(tok.iter_decode_tokens(token_ids)), sample_text)

        # Also test multi-byte tokens grouped into 2-byte and 3-byte chunks that still
        # straddle character boundaries.
        inc.reset()
        grouped_pieces: List[str] = []
        step = 3
        for idx in range(0, len(token_ids), step):
            chunk_ids = token_ids[idx : idx + step]
            piece = inc.decode_tokens(chunk_ids, final=False)
            if piece:
                grouped_pieces.append(piece)
        tail = inc.flush()
        if tail:
            grouped_pieces.append(tail)
        self.assertEqual("".join(grouped_pieces), sample_text)

    def test_asi_adapter_stream_tokens_uses_incremental_utf8_decoder(self):
        """Verify AsiRuntime._stream_tokens decodes split UTF-8 tokens without corruption."""
        tok = _make_byte_level_tokenizer()
        multilingual = "🌸東京・Yorùbá ẹ̀kọ́・Русский🚀"
        streamed_token_ids = list(multilingual.encode("utf-8")) + [tok.eos_token_id]

        class _FakeLib:
            def __init__(self, ids: List[int]):
                self._iter = iter(ids)

            def lila_asi_session_reset(self, _session):
                return 0

            def lila_asi_eval_batch(self, _session, _arr, _n, _pos, _logits):
                return 0

            def lila_asi_sample(self, _logits, _vocab_size, _temp, _top_k, _top_p, _rng):
                return next(self._iter, tok.eos_token_id)

            def lila_asi_eval_token(self, _session, _tok, _pos, _logits):
                return 0

            def lila_asi_session_free(self, _session):
                return None

            def lila_asi_close(self, _model):
                return None

        adapter = AsiRuntime.__new__(AsiRuntime)
        adapter._lock = threading.Lock()
        adapter.tokenizer = tok
        adapter._chat_template = ""
        adapter._cached_prefix_text = None
        adapter._cached_prefix_ids = []
        adapter._lib = _FakeLib(streamed_token_ids)
        adapter._model = 1
        adapter._session = 1
        adapter._logits = None
        adapter._cfg = type("_Cfg", (), {"vocab_size": 259})()
        adapter._rng = __import__("ctypes").c_uint64(42)

        chunks = [
            ev["choices"][0]["delta"]["content"]
            for ev in adapter.create_chat_completion(
                messages=[{"role": "user", "content": "Hi"}],
                max_tokens=len(streamed_token_ids) + 4,
                stream=True,
            )
        ]
        joined = "".join(chunks)
        self.assertNotIn("\ufffd", joined)
        self.assertEqual(joined, multilingual)


class TestIncrementalVisibleStreamFilter(unittest.TestCase):
    """Verify hidden markup and credentials never leak across arbitrary 1-char chunk boundaries."""

    def test_hidden_tags_split_single_char_chunks(self):
        cases = [
            (
                "<think>Private reasoning with {json: 123}</think>\n\nHello from Lila!",
                "Hello from Lila!",
            ),
            (
                "Start <|memory_start|>internal note<|memory_end|>middle <|mem_store|>end.",
                "Start middle end.",
            ),
            (
                "<think>step 1</think>Visible prefix<tool_call>{\"name\": \"sys\", \"arguments\": {}}</tool_call>",
                "Visible prefix",
            ),
            (
                "Before <|tool_call|>{\"name\": \"x\"}<|/tool_call|>After",
                "Before After",
            ),
            (
                "<load_tools>[\"a\", \"b\"]</load_tools>Ready to answer.",
                "Ready to answer.",
            ),
            (
                "Math check: 2 < 3 and 5 > 1 works!",
                "Math check: 2 < 3 and 5 > 1 works!",
            ),
        ]
        for raw_stream, expected_visible in cases:
            with self.subTest(raw_stream=raw_stream):
                flt = IncrementalVisibleStreamFilter()
                deltas: List[str] = []
                for ch in raw_stream:
                    d = flt.feed(ch)
                    if d:
                        deltas.append(d)
                    for forbidden in (
                        "<think",
                        "</think",
                        "Private reasoning",
                        "<tool_call",
                        "</tool_call",
                        "<|tool_call|>",
                        "<|memory_start|>",
                        "<|memory_end|>",
                        "internal note",
                        "<|mem_",
                        "<load_tools",
                    ):
                        self.assertNotIn(forbidden, flt.visible_text)

                tail = flt.finish()
                if tail:
                    deltas.append(tail)

                self.assertEqual("".join(deltas).strip(), expected_visible)
                self.assertEqual(flt.visible_text, expected_visible)

    def test_redaction_across_single_char_chunk_boundaries(self):
        raw_stream = (
            'Config passing checks: "api_key": "sk-secret-value-999", '
            "password=my_hunter2_pw and header Bearer eyJhbGci.secret.payload! "
            "Tokens are safe."
        )
        secrets = ("sk-secret-value-999", "my_hunter2_pw", "eyJhbGci", "hunter2")

        flt = IncrementalVisibleStreamFilter()
        deltas: List[str] = []
        for ch in raw_stream:
            d = flt.feed(ch)
            if d:
                for secret in secrets:
                    self.assertNotIn(secret, d)
                    self.assertNotIn(secret[:4], d)
                deltas.append(d)
            for secret in secrets:
                self.assertNotIn(secret, flt.visible_text)
                self.assertNotIn(secret[:4], flt.visible_text)

        tail = flt.finish()
        if tail:
            for secret in secrets:
                self.assertNotIn(secret, tail)
            deltas.append(tail)

        final_text = "".join(deltas)
        for secret in secrets:
            self.assertNotIn(secret, final_text)
        self.assertIn('"api_key": "[REDACTED]"', final_text)
        self.assertIn("password=[REDACTED]", final_text)
        self.assertIn("Bearer [REDACTED]", final_text)
        self.assertIn("Config passing checks:", final_text)
        self.assertIn("Tokens are safe.", final_text)


class TestLilaCoreAndDaemonStreaming(unittest.TestCase):
    """Verify live streaming while blocked, tool-turn reset, cancellation, and HTTP SSE isolation."""

    @staticmethod
    def _make_stub_core(tmp_path: Path, llm) -> LilaCore:
        core = LilaCore(
            memory_md_path=str(tmp_path / "memory.md"),
        )
        core.workspace_root = tmp_path
        core.memory_dir = tmp_path / "memory"
        core.log_dir = tmp_path / "logs"
        core.memory_dir.mkdir(parents=True, exist_ok=True)
        core.log_dir.mkdir(parents=True, exist_ok=True)
        core._llm = llm
        core._booted = True
        return core

    def test_live_fragment_arrives_while_model_blocked_before_final_fragment(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            first_visible_received = threading.Event()
            release_second_part = threading.Event()

            class _BlockingMockLlm:
                def create_chat_completion(self, **_kwargs) -> Iterator[Dict]:
                    def _gen():
                        for piece in ("<thi", "nk>plan", "</think>\n", "First visible part"):
                            yield {"choices": [{"delta": {"content": piece}}]}
                        # Block until the test verifies it already received "First visible part"!
                        assert release_second_part.wait(timeout=5.0), "Timed out waiting for test release signal"
                        yield {"choices": [{"delta": {"content": " and second part."}}]}

                    return _gen()

            core = self._make_stub_core(tmp_path, _BlockingMockLlm())
            events: List[Dict] = []

            def _on_stream(ev: Dict) -> None:
                events.append(ev)
                if ev.get("type") == "answer_delta" and "First visible part" in ev.get("text", ""):
                    first_visible_received.set()

            result_holder: List = []

            def _run_think():
                result_holder.append(core.think("Stream test", stream_callback=_on_stream))

            worker = threading.Thread(target=_run_think, daemon=True)
            worker.start()

            # Prove we receive the first visible fragment while generation is still blocked!
            self.assertTrue(first_visible_received.wait(timeout=3.0))
            self.assertTrue(worker.is_alive())
            self.assertTrue(
                any(
                    ev.get("type") == "answer_delta" and ev.get("text") == "First visible part"
                    for ev in events
                )
            )

            # Now release the blocked generator and verify final completion.
            release_second_part.set()
            worker.join(timeout=3.0)
            self.assertFalse(worker.is_alive())
            self.assertEqual(len(result_holder), 1)
            self.assertEqual(result_holder[0].text, "First visible part and second part.")
            self.assertEqual(events[-1]["type"], "answer_done")
            self.assertEqual(events[-1]["text"], "First visible part and second part.")

    def test_tool_turn_emits_answer_reset_and_streams_post_tool_answer(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)

            class _TwoTurnMockLlm:
                def __init__(self):
                    self.calls = 0

                def create_chat_completion(self, **_kwargs) -> Iterator[Dict]:
                    self.calls += 1
                    call_idx = self.calls

                    def _gen():
                        if call_idx == 1:
                            chunks = [
                                "<think>Need tool</think>",
                                "Checking system...",
                                '<tool_call>{"name": "system_info", "arguments": {}}</tool_call>',
                            ]
                        else:
                            chunks = [
                                "<think>Got result</think>",
                                "The system is ",
                                "online and healthy.",
                            ]
                        for piece in chunks:
                            yield {"choices": [{"delta": {"content": piece}}]}

                    return _gen()

            class _FakeHarness:
                def get_tool_prompt(self, **_kwargs) -> str:
                    return ""

                def process(self, _candidate: str):
                    return [
                        {
                            "name": "system_info",
                            "result": ToolResult(success=True, output="Linux x86_64"),
                        }
                    ]

                def format_results(self, _results) -> str:
                    return "system_info: Linux x86_64"

                def has_pending_tools(self, _text: str) -> bool:
                    return False

            core = self._make_stub_core(tmp_path, _TwoTurnMockLlm())
            core._harness = _FakeHarness()

            events: List[Dict] = []
            resp = core.think("Check status", stream_callback=events.append)

            event_types = [e["type"] for e in events]
            self.assertIn("answer_reset", event_types)
            reset_idx = event_types.index("answer_reset")
            self.assertEqual(events[reset_idx]["turn"], 1)
            self.assertEqual(events[reset_idx]["reason"], "tool_execution")

            # Deltas after answer_reset belong to turn 1 and form the post-tool answer.
            post_reset_deltas = [
                e["delta"] for e in events[reset_idx + 1 :] if e["type"] == "answer_delta"
            ]
            self.assertEqual("".join(post_reset_deltas), "The system is online and healthy.")
            self.assertIn("The system is online and healthy.", resp.text)
            self.assertIn("Linux x86_64", resp.text)
            self.assertEqual(events[-1]["type"], "answer_done")
            self.assertEqual(events[-1]["text"], resp.text)

    def test_cancelled_stream_does_not_execute_partial_tool_call(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            cancel_event = threading.Event()
            tool_executed = False

            class _CancelDuringToolLlm:
                def create_chat_completion(self, **_kwargs) -> Iterator[Dict]:
                    def _gen():
                        yield {"choices": [{"delta": {"content": "Starting reply"}}]}
                        cancel_event.set()
                        yield {
                            "choices": [
                                {
                                    "delta": {
                                        "content": '<tool_call>{"name": "system_info", "arguments": {}}</tool_call>'
                                    }
                                }
                            ]
                        }

                    return _gen()

            class _SpyHarness:
                def get_tool_prompt(self, **_kwargs) -> str:
                    return ""

                def process(self, _candidate: str):
                    nonlocal tool_executed
                    tool_executed = True
                    return []

                def has_pending_tools(self, _text: str) -> bool:
                    return False

            core = self._make_stub_core(tmp_path, _CancelDuringToolLlm())
            core._harness = _SpyHarness()

            events: List[Dict] = []
            core.think("Cancel test", stream_callback=events.append, cancel_event=cancel_event)
            self.assertFalse(tool_executed)
            self.assertFalse(any(e.get("type") == "answer_done" for e in events))

    def test_daemon_http_chat_streaming_and_backward_compatibility(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            first_chunk_arrived = threading.Event()
            allow_finish = threading.Event()

            class _HttpMockLlm:
                def create_chat_completion(self, messages, **_kwargs) -> Iterator[Dict]:
                    user_msg = str(messages[-1].get("content", ""))

                    def _gen():
                        if "block" in user_msg:
                            yield {"choices": [{"delta": {"content": "<think>hidden</think>Live chunk 1"}}]}
                            assert allow_finish.wait(timeout=5.0)
                            yield {"choices": [{"delta": {"content": " + chunk 2"}}]}
                        else:
                            yield {"choices": [{"delta": {"content": f"Echo: {user_msg}"}}]}

                    return _gen()

            core = self._make_stub_core(tmp_path, _HttpMockLlm())
            daemon = LilaDaemon.__new__(LilaDaemon)
            daemon.lila = core
            daemon._core = core
            daemon._interaction_lock = threading.Lock()
            daemon._service_state = "running"
            daemon._service_error = None
            daemon._running = True
            daemon.voice_enabled = False
            daemon.model_path = "mock"
            daemon.task_center = None

            token = "test-secret-token-123"
            handler_cls = _make_api_handler(daemon, token)
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
            port = server.server_address[1]
            server_thread = threading.Thread(target=server.serve_forever, daemon=True)
            server_thread.start()

            try:
                # 1. Non-streaming POST /chat preserves exact backward-compatible JSON response.
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                body = json.dumps({"text": "hello sync"}).encode("utf-8")
                conn.request(
                    "POST",
                    "/chat",
                    body=body,
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "application/json",
                        "Content-Length": str(len(body)),
                    },
                )
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertIn("application/json", resp.getheader("Content-Type", ""))
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(
                    data,
                    {
                        "response": "Echo: hello sync",
                        "tool_results": [],
                        "tool_results_omitted": 0,
                    },
                )
                conn.close()

                # 2. Streaming POST /chat with {"stream": true} delivers SSE frames while model is blocked.
                stream_conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                stream_body = json.dumps({"text": "block test", "stream": True}).encode("utf-8")
                stream_conn.request(
                    "POST",
                    "/chat",
                    body=stream_body,
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "application/json",
                        "Content-Length": str(len(stream_body)),
                    },
                )
                stream_resp = stream_conn.getresponse()
                self.assertEqual(stream_resp.status, 200)
                self.assertIn("text/event-stream", stream_resp.getheader("Content-Type", ""))

                sse_events: List[Dict] = []
                while True:
                    raw_line = stream_resp.fp.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8").strip()
                    if not line.startswith("data:"):
                        continue
                    ev = json.loads(line[5:].strip())
                    sse_events.append(ev)
                    if ev.get("type") == "answer_delta" and ev.get("text") == "Live chunk 1":
                        first_chunk_arrived.set()
                        allow_finish.set()
                    if ev.get("type") == "answer_done":
                        break

                stream_conn.close()
                self.assertTrue(first_chunk_arrived.is_set())
                self.assertTrue(
                    any(e.get("type") == "answer_delta" and e.get("text") == "Live chunk 1" for e in sse_events)
                )
                self.assertEqual(sse_events[-1]["type"], "answer_done")
                self.assertEqual(sse_events[-1]["response"], "Live chunk 1 + chunk 2")
                self.assertEqual(sse_events[-1]["tool_results"], [])
                self.assertEqual(sse_events[-1]["tool_results_omitted"], 0)

                # 3. Request isolation: two concurrent streaming requests do not mix replies.
                results_by_tag: Dict[str, List[Dict]] = {}
                lock = threading.Lock()

                def _stream_client(tag: str):
                    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    b = json.dumps({"text": f"req-{tag}", "stream": True}).encode("utf-8")
                    c.request(
                        "POST",
                        "/chat",
                        body=b,
                        headers={
                            "Authorization": f"Bearer {token}",
                            "Content-Type": "application/json",
                            "Content-Length": str(len(b)),
                        },
                    )
                    r = c.getresponse()
                    evs: List[Dict] = []
                    while True:
                        raw = r.fp.readline()
                        if not raw:
                            break
                        ln = raw.decode("utf-8").strip()
                        if ln.startswith("data:"):
                            ev_obj = json.loads(ln[5:].strip())
                            evs.append(ev_obj)
                            if ev_obj.get("type") == "answer_done":
                                break
                    c.close()
                    with lock:
                        results_by_tag[tag] = evs

                t_a = threading.Thread(target=_stream_client, args=("ALPHA",))
                t_b = threading.Thread(target=_stream_client, args=("BETA",))
                t_a.start()
                t_b.start()
                t_a.join(timeout=5)
                t_b.join(timeout=5)

                self.assertEqual(results_by_tag["ALPHA"][-1]["response"], "Echo: req-ALPHA")
                self.assertEqual(results_by_tag["BETA"][-1]["response"], "Echo: req-BETA")
                for ev in results_by_tag["ALPHA"]:
                    self.assertNotIn("BETA", json.dumps(ev))
                for ev in results_by_tag["BETA"]:
                    self.assertNotIn("ALPHA", json.dumps(ev))
            finally:
                allow_finish.set()
                server.shutdown()
                server.server_close()

    def test_daemon_http_chat_cancel_and_interrupt(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            turn1_started = threading.Event()
            release_turn1_if_not_cancelled = threading.Event()

            class _InterruptibleMockLlm:
                def create_chat_completion(self, messages, cancel_event=None, **_kwargs) -> Iterator[Dict]:
                    user_msg = str(messages[-1].get("content", ""))

                    def _gen():
                        if "slow1" in user_msg:
                            yield {"choices": [{"delta": {"content": "Slow start"}}]}
                            turn1_started.set()
                            for _ in range(100):
                                if cancel_event is not None and cancel_event.is_set():
                                    return
                                if release_turn1_if_not_cancelled.wait(timeout=0.05):
                                    break
                            yield {"choices": [{"delta": {"content": " should not appear"}}]}
                        else:
                            yield {"choices": [{"delta": {"content": f"Fast: {user_msg}"}}]}

                    return _gen()

            core = self._make_stub_core(tmp_path, _InterruptibleMockLlm())
            daemon = LilaDaemon.__new__(LilaDaemon)
            daemon.lila = core
            daemon._core = core
            daemon._interaction_lock = threading.Lock()
            daemon._service_state = "running"
            daemon._service_error = None
            daemon._running = True
            daemon.voice_enabled = False
            daemon.model_path = "mock"
            daemon.task_center = None

            token = "test-secret-token-cancel-1234567890"
            handler_cls = _make_api_handler(daemon, token)
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
            port = server.server_address[1]
            server_thread = threading.Thread(target=server.serve_forever, daemon=True)
            server_thread.start()

            try:
                # 1. Start slow streaming turn, wait until first chunk emitted, then hit POST /chat/cancel.
                c1 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                b1 = json.dumps({"text": "slow1 first", "stream": True}).encode("utf-8")
                c1.request(
                    "POST",
                    "/chat",
                    body=b1,
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "application/json",
                        "Content-Length": str(len(b1)),
                    },
                )
                r1 = c1.getresponse()
                self.assertEqual(r1.status, 200)
                self.assertTrue(turn1_started.wait(timeout=3.0))

                c_cancel = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c_cancel.request(
                    "POST",
                    "/chat/cancel",
                    body=b"{}",
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "application/json",
                        "Content-Length": "2",
                    },
                )
                rc = c_cancel.getresponse()
                self.assertEqual(rc.status, 200)
                self.assertEqual(json.loads(rc.read().decode("utf-8")), {"cancelled": True})
                c_cancel.close()

                # Read remaining SSE frames on c1; must terminate promptly without answer_done.
                evs1 = []
                while True:
                    raw = r1.fp.readline()
                    if not raw:
                        break
                    ln = raw.decode("utf-8").strip()
                    if ln.startswith("data:"):
                        evs1.append(json.loads(ln[5:].strip()))
                c1.close()
                self.assertFalse(any(e.get("type") == "answer_done" for e in evs1))

                # 2. Start another slow streaming turn, then send a second request with interrupt=true.
                turn1_started.clear()
                c2 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                b2 = json.dumps({"text": "slow1 second", "stream": True}).encode("utf-8")
                c2.request(
                    "POST",
                    "/chat",
                    body=b2,
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "application/json",
                        "Content-Length": str(len(b2)),
                    },
                )
                r2 = c2.getresponse()
                self.assertEqual(r2.status, 200)
                self.assertTrue(turn1_started.wait(timeout=3.0))

                c3 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                b3 = json.dumps({"text": "override now", "interrupt": True}).encode("utf-8")
                c3.request(
                    "POST",
                    "/chat",
                    body=b3,
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "application/json",
                        "Content-Length": str(len(b3)),
                    },
                )
                r3 = c3.getresponse()
                self.assertEqual(r3.status, 200)
                d3 = json.loads(r3.read().decode("utf-8"))
                self.assertEqual(d3["response"], "Fast: override now")
                c3.close()
                c2.close()
            finally:
                release_turn1_if_not_cancelled.set()
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
