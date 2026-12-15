"""Milestone M5 (WS-ORCH) tests: durable checkpoints, restart recovery
(non-idempotent -> UNCERTAIN), canonical resource locks, and bounded parallelism.
"""

from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path

from src.harness.orchestration import (
    ApprovalPending,
    ApprovalRequiredError,
    BoundedTaskOrchestrator,
    CanonicalResourceLockManager,
    DurableCheckpointStore,
    TaskNode,
    TaskState,
)


class M5DurableOrchestrationTests(unittest.TestCase):
    def test_restart_recovery_marks_non_idempotent_running_task_uncertain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cp = Path(tmp) / "run_checkpoint.json"
            store = DurableCheckpointStore(cp)
            nodes = {
                "t1": TaskNode("t1", "write_config", idempotent=False, state=TaskState.RUNNING),
                "t2": TaskNode("t2", "read_status", idempotent=True, state=TaskState.RUNNING),
                "t3": TaskNode("t3", "done_step", idempotent=True, state=TaskState.COMPLETED),
            }
            store.save("run-crash", nodes)

            run_id, recovered = store.recover_on_restart()
            self.assertEqual(run_id, "run-crash")
            self.assertEqual(recovered["t1"].state, TaskState.UNCERTAIN)
            self.assertIsNotNone(recovered["t1"].lila_failure_report)
            self.assertEqual(recovered["t2"].state, TaskState.PENDING)
            self.assertEqual(recovered["t3"].state, TaskState.COMPLETED)

    def test_canonical_resource_locks_prevent_concurrent_write_races(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "shared.txt"
            locks = CanonicalResourceLockManager()
            ok1, held1 = locks.try_acquire_all([str(target)])
            ok2, held2 = locks.try_acquire_all([f"{tmp}/./shared.txt"])
            self.assertTrue(ok1)
            self.assertFalse(ok2)
            self.assertEqual(held2, ())
            locks.release_all(held1)
            ok3, held3 = locks.try_acquire_all([f"{tmp}/./shared.txt"])
            self.assertTrue(ok3)
            locks.release_all(held3)

    def test_bounded_orchestrator_respects_worker_cap_and_dependencies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DurableCheckpointStore(Path(tmp) / "orch.json")
            orch = BoundedTaskOrchestrator(store, max_workers=2)

            active_count = 0
            peak_active = 0
            guard = threading.Lock()
            order: list[str] = []

            def make_worker(tid: str):
                def _run(_node: TaskNode) -> str:
                    nonlocal active_count, peak_active
                    with guard:
                        active_count += 1
                        peak_active = max(peak_active, active_count)
                    time.sleep(0.05)
                    with guard:
                        active_count -= 1
                        order.append(tid)
                    return f"ok:{tid}"
                return _run

            nodes = [
                TaskNode("a", "step_a", resource_keys=("res-a",)),
                TaskNode("b", "step_b", resource_keys=("res-b",)),
                TaskNode("c", "step_c", resource_keys=("res-c",)),
                TaskNode("d", "step_d", dependencies=("a", "b", "c")),
            ]
            handlers = {n.task_id: make_worker(n.task_id) for n in nodes}
            summary = orch.run("run-1", nodes, handlers)

            self.assertTrue(summary.all_succeeded)
            self.assertLessEqual(peak_active, 2)
            self.assertEqual(order[-1], "d")

    def test_failed_upstream_cancels_downstream_and_emits_failure_reports(self) -> None:
        orch = BoundedTaskOrchestrator(max_workers=2)

        def fail_fn(_node: TaskNode) -> str:
            raise RuntimeError("disk full")

        nodes = [
            TaskNode("fetch", "web_fetch"),
            TaskNode("save", "file_write", dependencies=("fetch",)),
        ]
        summary = orch.run("run-fail", nodes, {"fetch": fail_fn, "save": lambda _: "ok"})
        self.assertFalse(summary.all_succeeded)
        self.assertEqual(summary.tasks["fetch"].state, TaskState.FAILED)
        self.assertEqual(summary.tasks["save"].state, TaskState.CANCELLED)
        self.assertGreaterEqual(len(summary.failure_reports), 1)

    def test_lilacore_multi_step_task_enters_orchestrator_checkpoints_and_recovers(self) -> None:
        import threading
        import time
        from src.core.lilacore import LilaCore
        from src.harness.tools import get_registry

        get_registry()._tools.clear()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "core_checkpoints.json"
            store = DurableCheckpointStore(ckpt_path)
            orch = BoundedTaskOrchestrator(checkpoint_store=store, max_workers=2)
            core = LilaCore(api_mode=True, orchestrator=orch)

            active = 0
            peak = 0
            order: list[str] = []
            lock = threading.Lock()

            def make_step(tid: str, deps: tuple[str, ...] = ()):
                def _run(_node: TaskNode) -> str:
                    nonlocal active, peak
                    with lock:
                        active += 1
                        peak = max(peak, active)
                    time.sleep(0.02)
                    with lock:
                        active -= 1
                        order.append(tid)
                    return f"done:{tid}"

                return {
                    "task_id": tid,
                    "name": f"step_{tid}",
                    "dependencies": deps,
                    "resource_keys": (f"res-{tid}",),
                    "handler": _run,
                }

            summary, results = core.execute_multi_step_task(
                [make_step("a"), make_step("b"), make_step("c"), make_step("d", ("a", "b", "c"))],
                run_id="core-dag-1",
            )
            self.assertTrue(summary.all_succeeded)
            self.assertLessEqual(peak, 2)
            self.assertEqual(order[-1], "d")
            self.assertEqual(len(results), 4)
            self.assertTrue(ckpt_path.exists())

            # Simulate crash mid-flight on a non-idempotent task in the same store
            run_id, nodes = store.load()
            self.assertEqual(run_id, "core-dag-1")
            nodes["d"].state = TaskState.RUNNING
            nodes["d"].idempotent = False
            store.save(run_id, nodes)

            _, recovered = DurableCheckpointStore(ckpt_path).recover_on_restart()
            self.assertEqual(recovered["d"].state, TaskState.UNCERTAIN)

    def test_lilacore_think_multi_tool_turn_executes_via_orchestrator_and_checkpoints(self):
        from src.core.lilacore import LilaCore
        from src.harness.tools import get_registry

        get_registry()._tools.clear()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "think_checkpoints.json"
            store = DurableCheckpointStore(ckpt_path)
            orch = BoundedTaskOrchestrator(checkpoint_store=store, max_workers=2)
            core = LilaCore(api_mode=True, orchestrator=orch)
            core.boot()
            core._llm = object()

            turns = iter([
                (
                    '<tool_call>{"name": "self_status", "arguments": {}}</tool_call>\n'
                    '<tool_call>{"name": "schedule_list", "arguments": {}}</tool_call>'
                ),
                "Here are your status and schedule details.",
            ])
            core._generate_gguf = lambda _messages: next(turns)

            response = core.think("Check my status and schedule")

            self.assertIn("Here are your status and schedule details.", response.text)
            self.assertEqual(len(response.actions), 2)
            self.assertEqual([a["tool"] for a in response.actions], ["self_status", "schedule_list"])
            self.assertTrue(all(a["success"] for a in response.actions))
            self.assertTrue(ckpt_path.exists())

            run_id, nodes = store.load()
            self.assertTrue(run_id.startswith("core-"))
            self.assertEqual(nodes["step-1"].state, TaskState.COMPLETED)
            self.assertEqual(nodes["step-2"].state, TaskState.COMPLETED)

    def test_lilacore_dependent_tasks_intermediate_failure_cancels_downstream_and_checkpoints(self):
        from src.core.lilacore import LilaCore
        from src.harness.tools import get_registry

        get_registry()._tools.clear()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "fail_checkpoints.json"
            store = DurableCheckpointStore(ckpt_path)
            orch = BoundedTaskOrchestrator(checkpoint_store=store, max_workers=2)
            core = LilaCore(api_mode=True, orchestrator=orch)
            core.boot()

            executed: list[str] = []

            def step1(_node: TaskNode) -> str:
                executed.append("s1")
                return "s1-ok"

            def step2(_node: TaskNode) -> str:
                executed.append("s2")
                raise RuntimeError("intermediate failure")

            def step3(_node: TaskNode) -> str:
                executed.append("s3")
                return "should-not-run"

            summary, _ = core.execute_multi_step_task(
                [
                    {"task_id": "s1", "name": "prepare", "dependencies": (), "handler": step1},
                    {"task_id": "s2", "name": "validate", "dependencies": ("s1",), "handler": step2},
                    {"task_id": "s3", "name": "finalize", "dependencies": ("s2",), "handler": step3},
                ],
                run_id="core-dep-fail",
            )

            self.assertFalse(summary.all_succeeded)
            self.assertEqual(executed, ["s1", "s2"])
            self.assertGreaterEqual(len(summary.failure_reports), 1)
            run_id, nodes = store.load()
            self.assertEqual(run_id, "core-dep-fail")
            self.assertEqual(nodes["s1"].state, TaskState.COMPLETED)
            self.assertEqual(nodes["s2"].state, TaskState.FAILED)
            self.assertEqual(nodes["s3"].state, TaskState.CANCELLED)

    def test_task_node_serializable_round_trip_and_backward_compatibility(self) -> None:
        node = TaskNode(
            task_id="n1",
            name="write_note",
            dependencies=("n0",),
            resource_keys=("file:/tmp/note.txt",),
            idempotent=False,
            state=TaskState.WAITING_APPROVAL,
            attempts=2,
            tool_name="write_file",
            tool_args={"path": "/tmp/note.txt", "content": "hello"},
            invocation_id="inv-42",
            max_attempts=3,
        )
        encoded = node.to_dict()
        restored = TaskNode.from_dict(encoded)
        self.assertEqual(restored, node)
        self.assertEqual(restored.tool_name, "write_file")
        self.assertEqual(restored.tool_args, {"path": "/tmp/note.txt", "content": "hello"})
        self.assertEqual(restored.invocation_id, "inv-42")
        self.assertEqual(restored.max_attempts, 3)

        # Legacy payload without the new optional fields
        legacy = {
            "task_id": "legacy-1",
            "name": "legacy_step",
            "state": "pending",
        }
        legacy_node = TaskNode.from_dict(legacy)
        self.assertEqual(legacy_node.tool_name, "")
        self.assertEqual(legacy_node.tool_args, {})
        self.assertEqual(legacy_node.invocation_id, "")
        self.assertEqual(legacy_node.max_attempts, 1)

    def test_multi_run_checkpoint_save_load_and_list(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DurableCheckpointStore(Path(tmp) / "multi_runs.json")
            run1_nodes = {"a": TaskNode("a", "step_a", state=TaskState.COMPLETED)}
            run2_nodes = {"b": TaskNode("b", "step_b", state=TaskState.WAITING_APPROVAL, invocation_id="inv-b")}

            store.save_run("run-1", run1_nodes)
            store.save_run("run-2", run2_nodes)

            self.assertEqual(store.list_runs(), ["run-1", "run-2"])
            loaded_1 = store.load_run("run-1")
            loaded_2 = store.load_run("run-2")
            self.assertEqual(loaded_1["a"].state, TaskState.COMPLETED)
            self.assertEqual(loaded_2["b"].state, TaskState.WAITING_APPROVAL)
            self.assertEqual(loaded_2["b"].invocation_id, "inv-b")
            self.assertEqual(store.load_run("missing"), {})

            # Backward-compatible load() returns latest saved run
            latest_id, latest_nodes = store.load()
            self.assertEqual(latest_id, "run-2")
            self.assertIn("b", latest_nodes)

    def test_waiting_approval_releases_locks_exits_cleanly_and_resumes_from_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DurableCheckpointStore(Path(tmp) / "approval_ckpt.json")
            orch = BoundedTaskOrchestrator(checkpoint_store=store, max_workers=2)

            approved_flag = {"ok": False}

            def make_handler(node: TaskNode):
                if node.task_id == "t1":
                    def _h1(n: TaskNode) -> str:
                        if not approved_flag["ok"]:
                            raise ApprovalRequiredError("inv-t1", "Needs user approval")
                        return f"ran:{n.tool_name}"
                    return _h1
                return lambda n: f"downstream:{n.task_id}"

            nodes = [
                TaskNode(
                    "t1",
                    "dangerous_write",
                    resource_keys=("res-shared",),
                    tool_name="write_file",
                    tool_args={"path": "x.txt"},
                ),
                TaskNode("t2", "verify_write", dependencies=("t1",), resource_keys=("res-shared",)),
            ]

            summary1 = orch.run("run-approval", nodes, handler_factory=make_handler)
            self.assertFalse(summary1.all_succeeded)
            self.assertEqual(summary1.tasks["t1"].state, TaskState.WAITING_APPROVAL)
            self.assertEqual(summary1.tasks["t1"].invocation_id, "inv-t1")
            self.assertEqual(summary1.tasks["t2"].state, TaskState.PENDING)
            self.assertEqual(summary1.failure_reports, ())

            # Resource lock must be released while WAITING_APPROVAL
            acquired, held = orch._locks.try_acquire_all(["res-shared"])
            self.assertTrue(acquired)
            orch._locks.release_all(held)

            # Simulate approval granted and resume via new orchestrator instance + handler_factory
            approved_flag["ok"] = True
            resumed_orch = BoundedTaskOrchestrator(checkpoint_store=store, max_workers=2)
            summary2 = resumed_orch.resume_node("run-approval", "t1", handler_factory=make_handler)
            self.assertTrue(summary2.all_succeeded)
            self.assertEqual(summary2.tasks["t1"].state, TaskState.COMPLETED)
            self.assertEqual(summary2.tasks["t1"].result_summary, "ran:write_file")
            self.assertEqual(summary2.tasks["t2"].state, TaskState.COMPLETED)

            # Also verify suspend_for_approval + ApprovalPending + re-running run() from checkpoint
            t_pause = TaskNode("p1", "pause_step", resource_keys=("res-p",))
            t_next = TaskNode("p2", "next_step", dependencies=("p1",))
            p_calls = {"n": 0}

            def p_factory(node: TaskNode):
                if node.task_id == "p1":
                    def _p1(n: TaskNode):
                        p_calls["n"] += 1
                        if p_calls["n"] == 1:
                            orch.suspend_for_approval(n.task_id, "inv-p1")
                            return ApprovalPending("inv-p1")
                        return "p1-ok"
                    return _p1
                return lambda _: "p2-ok"

            sum_p1 = orch.run("run-pause-2", [t_pause, t_next], handler_factory=p_factory)
            self.assertEqual(sum_p1.tasks["p1"].state, TaskState.WAITING_APPROVAL)
            self.assertEqual(sum_p1.tasks["p1"].invocation_id, "inv-p1")
            orch.resume_node("run-pause-2", "p1")  # marks PENDING in checkpoint
            sum_p2 = orch.run("run-pause-2", handler_factory=p_factory)
            self.assertTrue(sum_p2.all_succeeded)
            self.assertEqual(sum_p2.tasks["p2"].result_summary, "p2-ok")

    def test_in_run_retry_on_idempotent_node_and_no_retry_on_non_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DurableCheckpointStore(Path(tmp) / "retry_ckpt.json")
            orch = BoundedTaskOrchestrator(checkpoint_store=store, max_workers=2)

            attempts = {"idem": 0, "non_idem": 0}

            def idem_handler(_node: TaskNode) -> str:
                attempts["idem"] += 1
                if attempts["idem"] < 3:
                    raise RuntimeError("transient network error")
                return "recovered-on-3rd"

            def non_idem_handler(_node: TaskNode) -> str:
                attempts["non_idem"] += 1
                raise RuntimeError("side effect failed")

            nodes = [
                TaskNode("idem", "fetch_data", idempotent=True, max_attempts=3),
                TaskNode("non_idem", "charge_card", idempotent=False, max_attempts=3),
            ]
            summary = orch.run(
                "run-retry",
                nodes,
                {"idem": idem_handler, "non_idem": non_idem_handler},
            )
            self.assertEqual(attempts["idem"], 3)
            self.assertEqual(summary.tasks["idem"].state, TaskState.COMPLETED)
            self.assertEqual(summary.tasks["idem"].attempts, 3)
            self.assertEqual(summary.tasks["idem"].result_summary, "recovered-on-3rd")
            self.assertIsNone(summary.tasks["idem"].error)

            self.assertEqual(attempts["non_idem"], 1)
            self.assertEqual(summary.tasks["non_idem"].state, TaskState.FAILED)
            self.assertEqual(summary.tasks["non_idem"].attempts, 1)


if __name__ == "__main__":
    unittest.main()
