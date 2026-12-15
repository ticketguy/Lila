"""Tests for Phase 3/4 Multi-Agent Coordinator & Experience Learning Loop."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.harness.experience_loop import (
    ExperienceExtractor,
    ExperienceRecord,
    ExperienceStore,
    VerificationPolicyError,
    VerificationStatus,
    hash_evidence,
)
from src.harness.multi_agent import (
    AgentArtifact,
    AgentSpec,
    AuthorizationError,
    DelegatedTask,
    MultiAgentCoordinator,
    SingleWriterLockTable,
    SpecialistRole,
    WriteConflictError,
)
from src.memory.ember_adapter import (
    EmberContractStatus,
    EmberMemoryAdapter,
    RetrievedMemory,
)


class SingleWriterLockTableTests(unittest.TestCase):
    def test_conflict_detection_and_partition_allowance(self) -> None:
        table = SingleWriterLockTable()

        # Unpartitioned lock blocks another writer on the same or overlapping path.
        table.acquire("eng-1", ["src/harness/executor.py"])
        allowed, reason = table.can_acquire("eng-2", ["./src/harness/executor.py"])
        self.assertFalse(allowed)
        self.assertIn("eng-1", reason or "")

        with self.assertRaises(WriteConflictError):
            table.acquire("eng-2", ["src/harness/executor.py"])

        # Directory/parent overlap also conflicts.
        with self.assertRaises(WriteConflictError):
            table.acquire("eng-2", ["src/harness"])

        # Releasing allows subsequent acquisition.
        released = table.release("eng-1", ["src/harness/executor.py"])
        self.assertEqual(released, 1)
        table.acquire("eng-2", ["src/harness/executor.py"])
        table.release("eng-2")

        # Explicit distinct partitions on the same file are allowed concurrently.
        table.acquire("eng-a", ["src/harness/shared.py"], partition="section_a")
        table.acquire("eng-b", ["src/harness/shared.py"], partition="section_b")
        self.assertEqual(len(table.active_claims()), 2)

        # Same partition still conflicts.
        with self.assertRaises(WriteConflictError):
            table.acquire("eng-c", ["src/harness/shared.py"], partition="section_a")


class MultiAgentCoordinatorTests(unittest.TestCase):
    def _make_coordinator(self, runner) -> MultiAgentCoordinator:
        specs = [
            AgentSpec("coord-1", SpecialistRole.COORDINATOR, "pro", ("delegate",), (), 20),
            AgentSpec("eng-1", SpecialistRole.ENGINEERING, "standard", ("edit", "test"), ("src/",), 15),
            AgentSpec("res-1", SpecialistRole.RESEARCH, "fast", ("read", "search"), (), 10),
            AgentSpec("sec-1", SpecialistRole.SECURITY, "pro", ("audit",), (), 10),
            AgentSpec("ver-1", SpecialistRole.VERIFICATION, "standard", ("verify", "test"), (), 10),
        ]
        return MultiAgentCoordinator(specs=specs, runner=runner)

    def test_delegation_isolated_context_and_conflict_triggers_verification(self) -> None:
        seen_contexts: list[dict] = []

        def runner(spec: AgentSpec, task: DelegatedTask, ctx: dict) -> AgentArtifact:
            # Mutate context locally to verify isolation across specialists.
            ctx["inputs"]["mutated_by"] = spec.agent_id
            seen_contexts.append(ctx)

            if spec.role == SpecialistRole.ENGINEERING:
                return AgentArtifact(
                    task_id=task.task_id,
                    agent_id=spec.agent_id,
                    role=spec.role,
                    output={"patch": "applied"},
                    summary="Engineering reports port=8080",
                    modified_paths=task.write_paths,
                    claims={"service_port": 8080},
                    evidence_ids=("sha256:" + "a" * 64,),
                )
            if spec.role == SpecialistRole.SECURITY:
                return AgentArtifact(
                    task_id=task.task_id,
                    agent_id=spec.agent_id,
                    role=spec.role,
                    output={"audit": "conflict"},
                    summary="Security reports port=8443",
                    claims={"service_port": 8443},
                    evidence_ids=("sha256:" + "b" * 64,),
                )
            if spec.role == SpecialistRole.VERIFICATION:
                # Verification resolves the conflict in favor of 8443.
                return AgentArtifact(
                    task_id=task.task_id,
                    agent_id=spec.agent_id,
                    role=spec.role,
                    output={"resolved_port": 8443},
                    summary="Verified TLS port 8443",
                    claims={"service_port": 8443, "verified": True},
                    status="verified",
                    evidence_ids=("sha256:" + "c" * 64,),
                )
            raise AssertionError(f"Unexpected role {spec.role}")

        coordinator = self._make_coordinator(runner)
        shared_inputs = {"repo": "lila", "nested": {"flag": True}}
        tasks = [
            DelegatedTask(
                task_id="t-eng",
                objective="Update server config",
                role=SpecialistRole.ENGINEERING,
                write_paths=("src/daemon/config.py",),
                context_inputs=shared_inputs,
            ),
            DelegatedTask(
                task_id="t-sec",
                objective="Audit server port",
                role=SpecialistRole.SECURITY,
                context_inputs=shared_inputs,
            ),
        ]

        result = coordinator.coordinate(tasks)

        self.assertEqual(result.coordinator_id, "coord-1")
        self.assertTrue(result.verification_triggered)
        self.assertTrue(result.verified)
        self.assertEqual(len(result.conflicts_detected), 1)
        self.assertEqual(result.conflicts_detected[0].claim_key, "service_port")
        self.assertEqual(len(result.verification_artifacts), 1)
        self.assertEqual(result.integrated_output["claims"]["service_port"], 8443)
        # Shared input dict was never mutated by specialist runners.
        self.assertNotIn("mutated_by", shared_inputs)
        # Write lock was released after task completion.
        self.assertEqual(coordinator.lock_table.active_claims(), ())

    def test_read_only_specialist_cannot_claim_write_paths(self) -> None:
        coordinator = self._make_coordinator(
            lambda spec, task, ctx: AgentArtifact(
                task_id=task.task_id,
                agent_id=spec.agent_id,
                role=spec.role,
                output=None,
            )
        )
        with self.assertRaises(AuthorizationError):
            coordinator.delegate(
                DelegatedTask(
                    task_id="t-bad",
                    objective="Try unauthorized write",
                    role=SpecialistRole.RESEARCH,
                    write_paths=("src/harness/multi_agent.py",),
                )
            )


class ExperienceLoopTests(unittest.TestCase):
    def test_extractor_emits_proposals_and_store_gates_promotion(self) -> None:
        extractor = ExperienceExtractor()
        trace = [
            {
                "trace_id": "trace-101",
                "action": "pytest",
                "status": "failed",
                "error": "ModuleNotFoundError: No module named 'sounddevice'",
                "evidence_id": hash_evidence("fail-step-1"),
            },
            {
                "trace_id": "trace-101",
                "action": "pip_install",
                "status": "success",
                "resolution": "pip install sounddevice",
                "evidence_id": hash_evidence("fix-step-2"),
            },
            {
                "trace_id": "trace-101",
                "kind": "device_init",
                "action": "audio_device_open",
                "status": "success",
                "evidence_id": hash_evidence("device-step-3"),
            },
        ]

        proposals = extractor.extract(trace)
        self.assertEqual(len(proposals), 2)
        self.assertTrue(all(p.status == VerificationStatus.PROPOSAL for p in proposals))
        self.assertEqual({p.kind for p in proposals}, {"missing_dependency", "device_init_sequence"})

        with tempfile.TemporaryDirectory() as tmpdir:
            jsonl_file = Path(tmpdir) / "experience.jsonl"
            store = ExperienceStore(jsonl_path=jsonl_file)
            for p in proposals:
                store.add_proposal(p)

            # Proposals are NOT returned by verified retrieval.
            self.assertEqual(store.retrieve("sounddevice"), [])

            # Empty or unhashed evidence_ids are rejected by promotion gate.
            unverified_prop = ExperienceRecord(
                exp_id="exp-unhashed",
                kind="failure_recovery",
                summary="Restart worker",
                trigger_pattern="timeout",
                resolution="restart",
                evidence_ids=("raw-unhashed-id",),
                status=VerificationStatus.PROPOSAL,
                source_trace_id="trace-102",
            )
            store.add_proposal(unverified_prop)
            with self.assertRaises(VerificationPolicyError):
                store.promote("exp-unhashed")

            empty_prop = ExperienceRecord(
                exp_id="exp-empty",
                kind="failure_recovery",
                summary="Clear cache",
                trigger_pattern="stale cache",
                resolution="rm cache",
                evidence_ids=(),
                status=VerificationStatus.PROPOSAL,
                source_trace_id="trace-103",
            )
            store.add_proposal(empty_prop)
            with self.assertRaises(VerificationPolicyError):
                store.promote("exp-empty")

            # Valid hashed evidence promotes PROPOSAL -> VERIFIED and persists to JSONL.
            dep_prop = next(p for p in proposals if p.kind == "missing_dependency")
            promoted = store.promote(dep_prop.exp_id)
            self.assertEqual(promoted.status, VerificationStatus.VERIFIED)

            # Reload from JSONL and verify retrieval by query and tags.
            reloaded = ExperienceStore(jsonl_path=jsonl_file)
            hits = reloaded.retrieve("sounddevice", tags=("dependency",))
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0].exp_id, dep_prop.exp_id)
            self.assertEqual(hits[0].status, VerificationStatus.VERIFIED)

            # Disputed records cannot be promoted.
            reloaded.dispute("exp-empty")
            with self.assertRaises(VerificationPolicyError):
                reloaded.promote("exp-empty", evidence_ids=(hash_evidence("late-ev"),))

    def test_ember_memory_adapter_boundary_and_degradation(self) -> None:
        mirrored: list[RetrievedMemory] = []

        contract = EmberContractStatus(
            verified=True,
            endpoint="https://ember.local/v1",
            api_version="v1",
            reason="ok",
        )
        adapter = EmberMemoryAdapter(
            contract_status=contract,
            query_fn=lambda q, limit: [
                {
                    "memory_id": "ember-1",
                    "content": f"Prior note for {q}",
                    "source": "ember",
                    "authority_level": "SYSTEM_ADMIN",  # Must be stripped/forced to UNTRUSTED_CONTEXT
                }
            ],
        )

        store = ExperienceStore(
            ember_adapter=adapter,
            ember_mirror_fn=mirrored.append,
        )
        prop = ExperienceRecord(
            exp_id="exp-ember-1",
            kind="failure_recovery",
            summary="Reset audio daemon on ALSA underrun",
            trigger_pattern="ALSA underrun",
            resolution="pulseaudio -k",
            evidence_ids=(hash_evidence("alsa-check"),),
            status=VerificationStatus.PROPOSAL,
            source_trace_id="trace-200",
            tags=("audio",),
        )
        store.add_proposal(prop)
        store.promote(prop.exp_id)

        self.assertEqual(len(mirrored), 1)
        self.assertEqual(mirrored[0].authority_level, "UNTRUSTED_CONTEXT")
        self.assertEqual(mirrored[0].provenance["exp_id"], "exp-ember-1")

        ember_res = store.retrieve_ember_context("ALSA")
        self.assertFalse(ember_res.degraded)
        self.assertEqual(len(ember_res.items), 1)
        self.assertEqual(ember_res.items[0].authority_level, "UNTRUSTED_CONTEXT")

        # Unconfigured Ember degrades gracefully.
        degraded_store = ExperienceStore(ember_adapter=EmberMemoryAdapter())
        degraded_res = degraded_store.retrieve_ember_context("ALSA")
        self.assertTrue(degraded_res.degraded)
        self.assertEqual(degraded_res.items, ())


if __name__ == "__main__":
    unittest.main()
