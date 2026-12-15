"""End-to-end wiring tests for Phase 3-4 subsystems inside LilaCore and LilaDaemon."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from src.core.lilacore import LilaCore
from src.daemon.service import LilaDaemon
from src.harness.orchestration import TaskNode, TaskState


class LivePhase3And4WiringTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_core(self) -> LilaCore:
        from src.core.context_engineering import ContextEngineeringStore
        from src.harness.experience_loop import ExperienceStore

        core = LilaCore(api_mode=True)
        core.workspace_root = self.root
        core.memory_dir = self.root / "memory"
        core.memory_dir.mkdir(parents=True, exist_ok=True)
        core.log_dir = self.root / "logs"
        core.log_dir.mkdir(parents=True, exist_ok=True)
        core.context_store = ContextEngineeringStore(snapshot_path=core.memory_dir / "context_snapshot.json")
        core.experience_store = ExperienceStore(jsonl_path=core.memory_dir / "experiences.jsonl")
        core.boot()
        return core

    def test_lilacore_think_updates_context_world_and_experiences(self) -> None:
        core = self._make_core()
        core._generate_api = Mock(return_value="Checked files and finished.")
        core._build_prompt = Mock(return_value="prompt")

        resp = core.think("Inspect workspace and verify build")
        self.assertEqual(resp.text, "Checked files and finished.")
        self.assertTrue(resp.trace_id.startswith("turn-"))
        self.assertEqual(core.context_store.bundle.current_objective, "Inspect workspace and verify build")
        self.assertTrue((self.root / "memory" / "context_snapshot.json").is_file())
        self.assertGreater(len(core.world_model.list_nodes()), 0)

        # Simulate a verified recovery sequence in _sync_runtime_subsystems_after_turn
        fake_fail = Mock(success=False, error="ModuleNotFoundError: No module named 'demo'", output="", verification=None, trace_id="ev-1")
        fake_ok = Mock(success=True, error="", output="installed", verification={"verified": True}, trace_id="ev-2")
        core._sync_runtime_subsystems_after_turn(
            trace_id=resp.trace_id,
            raw_tool_results=[
                {"name": "bash", "result": fake_fail},
                {"name": "bash", "result": fake_ok},
            ],
            had_error=False,
        )
        verified = core.experience_store.retrieve(query="demo")
        self.assertGreaterEqual(len(verified), 1)
        self.assertTrue((self.root / "memory" / "experiences.jsonl").is_file())

    def test_daemon_unifies_tasks_and_exposes_world_eval_experiences(self) -> None:
        core = self._make_core()
        daemon = LilaDaemon(voice=False, allow_remote_model=False)
        daemon.lila = core
        daemon.orchestrator = core.orchestrator

        # Save an orchestrator run into DurableCheckpointStore
        node = TaskNode(task_id="n1", name="step1", state=TaskState.COMPLETED, tool_name="file_list")
        daemon.orchestrator._checkpoints.save_run("run-unified-1", {"n1": node})

        all_tasks = daemon.list_all_tasks()
        run_ids = {item.get("task_id") for item in all_tasks}
        self.assertIn("run-unified-1", run_ids)

        loaded = daemon.get_task_or_run("run-unified-1")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["kind"], "orchestrator_run")

        env_snap = daemon.get_environment_snapshot()
        self.assertIn("world_model", env_snap)
        self.assertIn("workspace", env_snap)

        eval_snap = daemon.get_evaluation_summary()
        self.assertIn("summary", eval_snap)
        self.assertIn("by_model", eval_snap)

        exps = daemon.get_experiences()
        self.assertIsInstance(exps, list)


if __name__ == "__main__":
    unittest.main()
