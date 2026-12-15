"""Tests for BackgroundTaskScheduler, BoundedTaskOrchestrator integration, and /tasks/schedule API."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen

from src.daemon.events import VersionedEventStream
from src.daemon.service import BackgroundTaskScheduler, LilaDaemon, _make_api_handler
from src.harness.orchestration import BoundedTaskOrchestrator, DurableCheckpointStore, TaskNode


TOKEN = "s" * 48


def _wait_until(predicate, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


class BackgroundTaskSchedulerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.checkpoint_store = DurableCheckpointStore(self.tmp_dir / "checkpoints.json")
        self.orchestrator = BoundedTaskOrchestrator(checkpoint_store=self.checkpoint_store, max_workers=2)
        self.event_stream = VersionedEventStream()
        self.schedule_path = self.tmp_dir / "scheduled_tasks.json"

    def tearDown(self):
        self._tmp.cleanup()

    def test_due_job_executes_via_orchestrator_and_publishes_events(self):
        executed: list[str] = []
        scheduler = BackgroundTaskScheduler(
            orchestrator=self.orchestrator,
            event_stream=self.event_stream,
            storage_path=self.schedule_path,
            handler_factory=lambda n: (lambda node: executed.append(node.task_id) or f"ok:{node.task_id}"),
        )

        future_at = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        scheduler.schedule_background_run(
            "future-run",
            [TaskNode(task_id="t-future", name="Future task")],
            run_at_utc=future_at,
        )
        scheduler.schedule_background_run(
            "due-run",
            [
                TaskNode(task_id="t1", name="Step 1"),
                TaskNode(task_id="t2", name="Step 2", dependencies=("t1",)),
            ],
        )

        dispatched = scheduler.tick()
        self.assertEqual(dispatched, ["due-run"])

        done = _wait_until(
            lambda: (scheduler.get_schedule("due-run") or {}).get("status") == "completed"
        )
        self.assertTrue(done)
        self.assertEqual(executed, ["t1", "t2"])
        self.assertEqual((scheduler.get_schedule("future-run") or {}).get("status"), "scheduled")

        batch = self.event_stream.poll_since(0, limit=20)
        event_types = [ev["event_type"] for ev in batch["events"]]
        self.assertIn("task.started", event_types)
        self.assertIn("task.completed", event_types)
        started_ev = next(ev for ev in batch["events"] if ev["event_type"] == "task.started")
        completed_ev = next(ev for ev in batch["events"] if ev["event_type"] == "task.completed")
        self.assertEqual(started_ev["payload"]["run_id"], "due-run")
        self.assertEqual(completed_ev["payload"]["run_id"], "due-run")

    def test_failed_job_publishes_task_failed_event(self):
        def _boom(_node):
            raise RuntimeError("boom")

        scheduler = BackgroundTaskScheduler(
            orchestrator=self.orchestrator,
            event_stream=self.event_stream,
            storage_path=self.schedule_path,
            handler_factory=lambda _n: _boom,
        )
        scheduler.schedule_background_run(
            "fail-run",
            [TaskNode(task_id="t-fail", name="Fail task")],
        )
        scheduler.tick()

        done = _wait_until(
            lambda: (scheduler.get_schedule("fail-run") or {}).get("status") == "failed"
        )
        self.assertTrue(done)
        batch = self.event_stream.poll_since(0, limit=20)
        event_types = [ev["event_type"] for ev in batch["events"]]
        self.assertIn("task.started", event_types)
        self.assertIn("task.failed", event_types)
        failed_ev = next(ev for ev in batch["events"] if ev["event_type"] == "task.failed")
        self.assertEqual(failed_ev["payload"]["run_id"], "fail-run")
        self.assertTrue(bool(failed_ev["payload"]["error"]))

    def test_persistence_and_recurring_interval(self):
        scheduler1 = BackgroundTaskScheduler(
            orchestrator=self.orchestrator,
            event_stream=self.event_stream,
            storage_path=self.schedule_path,
        )
        scheduler1.schedule_background_run(
            "recurring-run",
            [TaskNode(task_id="tick-1", name="Recurring")],
            interval_seconds=60,
        )
        self.assertTrue(self.schedule_path.exists())

        scheduler2 = BackgroundTaskScheduler(
            orchestrator=self.orchestrator,
            event_stream=self.event_stream,
            storage_path=self.schedule_path,
        )
        schedules = scheduler2.list_schedules()
        self.assertEqual(len(schedules), 1)
        self.assertEqual(schedules[0]["run_id"], "recurring-run")
        self.assertEqual(schedules[0]["interval_seconds"], 60.0)

        scheduler2.tick()
        ran = _wait_until(
            lambda: (scheduler2.get_schedule("recurring-run") or {}).get("run_count") == 1
        )
        self.assertTrue(ran)
        rec = scheduler2.get_schedule("recurring-run")
        self.assertEqual(rec["status"], "scheduled")
        self.assertIsNotNone(rec["next_run_utc"])

    def test_http_schedule_and_list_endpoints(self):
        daemon = LilaDaemon(voice=False, api_token=TOKEN)
        daemon.checkpoint_store = self.checkpoint_store
        daemon.orchestrator = self.orchestrator
        daemon.background_scheduler = BackgroundTaskScheduler(
            orchestrator=self.orchestrator,
            event_stream=daemon.event_stream,
            storage_path=self.schedule_path,
        )

        server = ThreadingHTTPServer(("127.0.0.1", 0), _make_api_handler(daemon, TOKEN))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}"
            body = json.dumps({
                "run_id": "api-sched-1",
                "interval_seconds": 0,
                "nodes": [{"task_id": "n1", "name": "API Node"}],
            }).encode("utf-8")
            req = Request(
                f"{base}/tasks/schedule",
                data=body,
                method="POST",
                headers={
                    "Authorization": f"Bearer {TOKEN}",
                    "Content-Type": "application/json",
                    "Content-Length": str(len(body)),
                },
            )
            with urlopen(req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                created = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(created["run_id"], "api-sched-1")

            done = _wait_until(
                lambda: (daemon.background_scheduler.get_schedule("api-sched-1") or {}).get("status") == "completed"
            )
            self.assertTrue(done)

            list_req = Request(
                f"{base}/tasks/schedules",
                method="GET",
                headers={"Authorization": f"Bearer {TOKEN}"},
            )
            with urlopen(list_req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                listed = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(len(listed["schedules"]), 1)
                self.assertEqual(listed["schedules"][0]["run_id"], "api-sched-1")
                self.assertEqual(listed["schedules"][0]["status"], "completed")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
