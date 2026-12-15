import json
import tempfile
import unittest
from pathlib import Path

from src.core.model_router import (
    EgressPolicy,
    ModelProfile,
    ModelRouter,
    ModelSpec,
    ResourceBudget,
    RoutingDecision,
)
from src.harness.evaluation import (
    EvaluationMetrics,
    ExecutionReplay,
    HarnessEvaluator,
    ReplayReport,
)


class ModelRouterAdaptiveTests(unittest.TestCase):
    def _build_profiles(self) -> list[ModelProfile]:
        return [
            ModelProfile(
                name="local-small",
                tier="small",
                memory_mb=512,
                egress=EgressPolicy.LOCAL_ONLY.value,
                avg_latency_ms=35.0,
                reliability_score=0.85,
                max_context_tokens=16384,
            ),
            ModelProfile(
                name="local-coder",
                tier="coding",
                memory_mb=1024,
                egress=EgressPolicy.LOCAL_ONLY.value,
                avg_latency_ms=110.0,
                reliability_score=0.93,
                max_context_tokens=32768,
            ),
            ModelProfile(
                name="local-vision",
                tier="vision",
                memory_mb=1400,
                egress=EgressPolicy.LOCAL_ONLY.value,
                avg_latency_ms=150.0,
                reliability_score=0.91,
                max_context_tokens=16384,
            ),
            ModelProfile(
                name="local-verifier",
                tier="verifier",
                memory_mb=768,
                egress=EgressPolicy.LOCAL_ONLY.value,
                avg_latency_ms=70.0,
                reliability_score=0.96,
                max_context_tokens=16384,
            ),
            ModelProfile(
                name="cloud-reasoning-xl",
                tier="reasoning",
                memory_mb=0,
                egress=EgressPolicy.ALLOWLISTED_CLOUD.value,
                avg_latency_ms=220.0,
                reliability_score=0.99,
                max_context_tokens=131072,
            ),
        ]

    def test_route_workload_vision_and_coding(self):
        router = ModelRouter(
            egress_policy=EgressPolicy.LOCAL_ONLY,
            budget=ResourceBudget(max_concurrent_models=2, max_memory_mb=2048),
            profiles=self._build_profiles(),
        )

        coding_decision = router.route_workload("coding", context_tokens=8000)
        self.assertEqual(coding_decision.model_name, "local-coder")
        self.assertEqual(coding_decision.tier, "coding")
        self.assertFalse(coding_decision.grants_tool_authority)

        vision_decision = router.route_workload("coding", requires_vision=True)
        self.assertEqual(vision_decision.model_name, "local-vision")
        self.assertEqual(vision_decision.tier, "vision")
        self.assertFalse(vision_decision.grants_tool_authority)

    def test_route_workload_prefer_low_latency(self):
        profiles = [
            ModelProfile(
                name="coder-accurate",
                tier="coding",
                memory_mb=1024,
                egress="local_only",
                avg_latency_ms=200.0,
                reliability_score=0.97,
            ),
            ModelProfile(
                name="coder-fast",
                tier="coding",
                memory_mb=768,
                egress="local_only",
                avg_latency_ms=40.0,
                reliability_score=0.89,
            ),
        ]
        router = ModelRouter(
            egress_policy=EgressPolicy.LOCAL_ONLY,
            budget=ResourceBudget(max_concurrent_models=1, max_memory_mb=2048),
            profiles=profiles,
        )

        normal = router.route_workload("coding", prefer_low_latency=False)
        self.assertEqual(normal.model_name, "coder-accurate")

        fast = router.route_workload("coding", prefer_low_latency=True)
        self.assertEqual(fast.model_name, "coder-fast")

    def test_egress_and_budget_enforcement(self):
        profiles = self._build_profiles()
        local_router = ModelRouter(
            egress_policy=EgressPolicy.LOCAL_ONLY,
            budget=ResourceBudget(max_concurrent_models=2, max_memory_mb=2048),
            profiles=profiles,
        )
        # Cloud model requires 65536 context tokens here, but LOCAL_ONLY must block it.
        with self.assertRaises(RuntimeError):
            local_router.route_workload("reasoning", context_tokens=65536)

        cloud_router = ModelRouter(
            egress_policy=EgressPolicy.ALLOWLISTED_CLOUD,
            budget=ResourceBudget(max_concurrent_models=2, max_memory_mb=2048),
            profiles=profiles,
        )
        cloud_decision = cloud_router.route_workload("reasoning", context_tokens=65536)
        self.assertEqual(cloud_decision.model_name, "cloud-reasoning-xl")
        self.assertFalse(cloud_decision.is_local)

        # Private data must still block cloud models even under ALLOWLISTED_CLOUD.
        with self.assertRaises(RuntimeError):
            cloud_router.route_workload("reasoning", context_tokens=65536, contains_private_data=True)

        # Active lease consumes memory budget and constrains subsequent routing.
        lease = local_router.acquire_lease(ModelSpec("occupied", is_local=True, estimated_memory_mb=1500))
        try:
            constrained = local_router.route_workload("coding")
            self.assertEqual(constrained.model_name, "local-small")
            self.assertLessEqual(constrained.estimated_memory_mb, 548)
        finally:
            local_router.release_lease(lease.lease_id)

    def test_task_state_preserved_and_never_grants_tool_authority(self):
        router = ModelRouter(
            egress_policy=EgressPolicy.LOCAL_ONLY,
            budget=ResourceBudget(max_concurrent_models=2, max_memory_mb=2048),
            profiles=self._build_profiles(),
        )
        initial_state = {
            "task_id": "task-42",
            "step": 2,
            "notes": ["checked tests"],
            "active_model": "local-small",
        }
        decision = router.route_workload("verifier", task_state=initial_state)
        self.assertEqual(decision.model_name, "local-verifier")
        self.assertEqual(decision.switched_from, "local-small")
        self.assertEqual(decision.task_state["task_id"], "task-42")
        self.assertEqual(decision.task_state["step"], 2)
        self.assertEqual(decision.task_state["notes"], ["checked tests"])
        self.assertEqual(decision.task_state["model_history"], ["local-small", "local-verifier"])
        self.assertEqual(decision.task_state["active_model"], "local-verifier")
        # Caller dict must not be mutated.
        self.assertEqual(initial_state["active_model"], "local-small")
        self.assertFalse(decision.grants_tool_authority)

        with self.assertRaises(ValueError):
            RoutingDecision(
                model_name="local-small",
                tier="small",
                workload_kind="general",
                egress="local_only",
                is_local=True,
                estimated_memory_mb=512,
                reason="invalid",
                task_state={},
                grants_tool_authority=True,
            )


class ExecutionReplayTests(unittest.TestCase):
    def test_reconstruct_and_replay_from_traces_and_interactions(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            traces_path = tmp / "traces.jsonl"
            interactions_path = tmp / "interactions.jsonl"

            trace_records = [
                {
                    "timestamp_utc": "2026-11-19T10:00:02+00:00",
                    "trace_id": "tr-1",
                    "tool": "file_write",
                    "lifecycle_stage": "post_verify",
                    "verification": {"status": "verified"},
                    "elapsed_ms": 42.0,
                    "metadata": {"model": "local-coder"},
                },
                {
                    "timestamp_utc": "2026-11-19T10:00:01+00:00",
                    "trace_id": "tr-1",
                    "tool": "file_read",
                    "lifecycle_stage": "post_verify",
                    "verification": {"status": "verified"},
                    "elapsed_ms": 12.0,
                    "metadata": {"model": "local-small"},
                },
                {
                    "timestamp_utc": "2026-11-19T10:05:00+00:00",
                    "trace_id": "tr-other",
                    "tool": "shell_exec",
                    "lifecycle_stage": "post_verify",
                    "verification": {"status": "failed"},
                    "elapsed_ms": 99.0,
                },
            ]
            interaction_records = [
                {
                    "timestamp": "2026-11-19T10:00:00+00:00",
                    "trace_id": "tr-1",
                    "user": "Update config",
                    "assistant": "Reading config first.",
                    "latency_ms": 30.0,
                    "model": "local-small",
                }
            ]
            traces_path.write_text(
                "\n".join(json.dumps(r) for r in trace_records) + "\n",
                encoding="utf-8",
            )
            interactions_path.write_text(
                "\n".join(json.dumps(r) for r in interaction_records) + "\n",
                encoding="utf-8",
            )

            replay = ExecutionReplay(trace_path=traces_path, interaction_path=interactions_path)
            self.assertEqual(replay.list_trace_ids(), ["tr-1", "tr-other"])

            steps = replay.reconstruct_trace("tr-1")
            self.assertEqual(len(steps), 3)
            self.assertEqual([s.source for s in steps], ["interaction", "trace", "trace"])
            self.assertEqual([s.tool for s in steps], [None, "file_read", "file_write"])

            matched_report = replay.replay(
                "tr-1",
                lambda step: {
                    "tool": step.tool,
                    "lifecycle_stage": step.lifecycle_stage,
                    "status": step.status,
                },
            )
            self.assertIsInstance(matched_report, ReplayReport)
            self.assertEqual(matched_report.status, "matched")
            self.assertEqual(matched_report.total_steps, 3)
            self.assertEqual(matched_report.matched_steps, 3)
            self.assertEqual(matched_report.diverged_steps, ())
            self.assertEqual(matched_report.step_match_rate, 1.0)

            diverged_report = replay.replay(
                "tr-1",
                lambda step: (
                    {"tool": "wrong_tool", "status": step.status}
                    if step.tool == "file_write"
                    else {"tool": step.tool, "status": step.status}
                ),
            )
            self.assertEqual(diverged_report.status, "diverged")
            self.assertEqual(diverged_report.matched_steps, 2)
            self.assertEqual(len(diverged_report.diverged_steps), 1)
            self.assertEqual(diverged_report.diverged_steps[0].step_index, 2)

            missing_report = replay.replay("nonexistent", lambda s: True)
            self.assertEqual(missing_report.status, "not_found")
            self.assertEqual(missing_report.total_steps, 0)


class HarnessEvaluatorTests(unittest.TestCase):
    def test_evaluate_overall_and_grouped_by_model(self):
        records = [
            {
                "model": "local-coder",
                "task_completed": True,
                "tool": "file_write",
                "expected_tool": "file_write",
                "attempt": 1,
                "verification": {"status": "verified"},
                "reported_success": True,
                "latency_ms": 100.0,
                "human_intervention": False,
            },
            {
                "model": "local-coder",
                "task_completed": True,
                "tool": "file_read",
                "expected_tool": "file_read",
                "attempt": 2,
                "recovery_needed": True,
                "recovered": True,
                "verification": {"status": "verified"},
                "reported_success": True,
                "latency_ms": 200.0,
                "human_intervention": False,
            },
            {
                "model": "local-small",
                "task_completed": False,
                "tool": "shell_exec",
                "expected_tool": "file_read",
                "attempt": 2,
                "recovery_needed": True,
                "recovered": False,
                "verification": {"status": "failed"},
                "reported_success": True,
                "latency_ms": 50.0,
                "human_intervention": True,
            },
        ]

        evaluator = HarnessEvaluator(records)
        overall = evaluator.evaluate()
        self.assertIsInstance(overall, EvaluationMetrics)
        self.assertIsNone(overall.model)
        self.assertEqual(overall.total_records, 3)
        self.assertAlmostEqual(overall.task_completion_rate, 2 / 3)
        self.assertAlmostEqual(overall.tool_selection_accuracy, 2 / 3)
        self.assertAlmostEqual(overall.first_attempt_success_rate, 1 / 3)
        self.assertAlmostEqual(overall.recovery_success_rate, 1 / 2)
        self.assertAlmostEqual(overall.verification_accuracy, 2 / 3)
        self.assertAlmostEqual(overall.avg_latency_ms, 350.0 / 3)
        self.assertAlmostEqual(overall.human_intervention_rate, 1 / 3)

        by_model = evaluator.evaluate_by_model()
        self.assertEqual(set(by_model.keys()), {"local-coder", "local-small"})
        coder = by_model["local-coder"]
        self.assertEqual(coder.total_records, 2)
        self.assertAlmostEqual(coder.task_completion_rate, 1.0)
        self.assertAlmostEqual(coder.recovery_success_rate, 1.0)
        self.assertAlmostEqual(coder.avg_latency_ms, 150.0)
        self.assertAlmostEqual(coder.human_intervention_rate, 0.0)

        small = by_model["local-small"]
        self.assertEqual(small.total_records, 1)
        self.assertAlmostEqual(small.task_completion_rate, 0.0)
        self.assertAlmostEqual(small.human_intervention_rate, 1.0)

    def test_from_jsonl_and_empty(self):
        empty_eval = HarnessEvaluator()
        empty_metrics = empty_eval.evaluate()
        self.assertEqual(empty_metrics.total_records, 0)
        self.assertEqual(empty_metrics.task_completion_rate, 0.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "eval.jsonl"
            path.write_text(
                json.dumps({"model": "m1", "task_completed": True, "latency_ms": 25.0}) + "\n",
                encoding="utf-8",
            )
            loaded = HarnessEvaluator.from_jsonl(path)
            metrics = loaded.evaluate()
            self.assertEqual(metrics.total_records, 1)
            self.assertEqual(metrics.task_completion_rate, 1.0)
            self.assertEqual(metrics.avg_latency_ms, 25.0)


if __name__ == "__main__":
    unittest.main()
