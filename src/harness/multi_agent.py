"""Phase 3/4 Multi-Agent Specialist Coordinator & Single-Writer Lock Table.

Provides:
- `SpecialistRole`: canonical specialist roles (`COORDINATOR`, `ENGINEERING`,
  `RESEARCH`, `SECURITY`, `VERIFICATION`).
- `AgentSpec`: declarative capability, tool, write-path, and step budget spec.
- `SingleWriterLockTable`: enforces single-writer ownership on shared file
  paths unless explicitly partitioned with distinct partition keys.
- `MultiAgentCoordinator`: delegates `DelegatedTask`s to specialist
  `AgentSpec`s with isolated per-task contexts, collects `AgentArtifact`s,
  triggers `VERIFICATION` when specialist outputs conflict, and integrates
  verified results under the Coordinator.
"""

from __future__ import annotations

import copy
import hashlib
import posixpath
import threading
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Mapping, Sequence


class SpecialistRole(str, Enum):
    """Canonical specialist roles in the multi-agent harness."""

    COORDINATOR = "coordinator"
    ENGINEERING = "engineering"
    RESEARCH = "research"
    SECURITY = "security"
    VERIFICATION = "verification"


class WriteConflictError(RuntimeError):
    """Raised when a concurrent write claim conflicts with an active lock."""


class AuthorizationError(PermissionError):
    """Raised when a specialist attempts an action outside its AgentSpec."""


def _normalize_path(path: str) -> str:
    """Normalize a file path to a canonical POSIX-style relative/absolute form."""
    raw = str(path).strip().replace("\\", "/")
    if not raw:
        raise ValueError("Write path must be non-empty.")
    norm = posixpath.normpath(raw)
    if norm == ".":
        return "."
    return norm.rstrip("/") or "/"


def _paths_overlap(path_a: str, path_b: str) -> bool:
    """Return True if two normalized paths are identical or one contains the other."""
    if path_a == path_b:
        return True
    if path_a == "." or path_b == ".":
        return True
    prefix_a = path_a if path_a.endswith("/") else f"{path_a}/"
    prefix_b = path_b if path_b.endswith("/") else f"{path_b}/"
    return path_b.startswith(prefix_a) or path_a.startswith(prefix_b)


@dataclass(frozen=True)
class AgentSpec:
    """Specification and bounds for a specialist agent."""

    agent_id: str
    role: SpecialistRole
    model_tier: str = "standard"
    allowed_tools: tuple[str, ...] = ()
    write_paths: tuple[str, ...] = ()
    max_steps: int = 10

    def __post_init__(self) -> None:
        if not self.agent_id or not str(self.agent_id).strip():
            raise ValueError("agent_id must be non-empty.")
        if not isinstance(self.role, SpecialistRole):
            object.__setattr__(self, "role", SpecialistRole(self.role))
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive.")
        object.__setattr__(self, "allowed_tools", tuple(str(t) for t in self.allowed_tools))
        object.__setattr__(
            self,
            "write_paths",
            tuple(_normalize_path(p) for p in self.write_paths),
        )


@dataclass(frozen=True)
class WriteClaim:
    """Active write ownership claim on a normalized path."""

    path: str
    owner_id: str
    partition: str | None = None


class SingleWriterLockTable:
    """Enforces single-writer ownership on shared paths unless explicitly partitioned.

    Two concurrent writers may share a path only when *both* claims specify
    explicit, non-empty, distinct `partition` identifiers (e.g., `"section_a"`
    vs `"section_b"`). Unpartitioned claims are strictly exclusive.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._claims: dict[str, list[WriteClaim]] = {}

    def _check_conflict_unlocked(
        self,
        owner_id: str,
        norm_path: str,
        partition: str | None,
    ) -> WriteClaim | None:
        for existing_path, claims in self._claims.items():
            if not _paths_overlap(norm_path, existing_path):
                continue
            for claim in claims:
                if claim.owner_id == owner_id and claim.partition == partition:
                    continue
                # Distinct non-empty explicit partitions on the exact same path
                # are allowed; everything else conflicts.
                if (
                    norm_path == existing_path
                    and claim.partition is not None
                    and partition is not None
                    and claim.partition != partition
                ):
                    continue
                return claim
        return None

    def can_acquire(
        self,
        owner_id: str,
        paths: Sequence[str],
        *,
        partition: str | None = None,
    ) -> tuple[bool, str | None]:
        """Check whether `owner_id` can acquire write locks on `paths`."""
        clean_partition = partition.strip() if isinstance(partition, str) and partition.strip() else None
        if partition is not None and clean_partition is None:
            return False, "partition must be a non-empty string when provided"
        norm_paths = [_normalize_path(p) for p in paths]
        with self._lock:
            for norm_path in norm_paths:
                conflict = self._check_conflict_unlocked(owner_id, norm_path, clean_partition)
                if conflict is not None:
                    return (
                        False,
                        f"path '{norm_path}' is already claimed by '{conflict.owner_id}' "
                        f"(partition={conflict.partition!r})",
                    )
        return True, None

    def acquire(
        self,
        owner_id: str,
        paths: Sequence[str],
        *,
        partition: str | None = None,
    ) -> tuple[WriteClaim, ...]:
        """Acquire single-writer locks for `paths`, or raise `WriteConflictError`."""
        if not owner_id or not str(owner_id).strip():
            raise ValueError("owner_id must be non-empty.")
        clean_partition = partition.strip() if isinstance(partition, str) and partition.strip() else None
        if partition is not None and clean_partition is None:
            raise ValueError("partition must be a non-empty string when provided.")
        norm_paths = [_normalize_path(p) for p in paths]

        with self._lock:
            for norm_path in norm_paths:
                conflict = self._check_conflict_unlocked(owner_id, norm_path, clean_partition)
                if conflict is not None:
                    raise WriteConflictError(
                        f"Write conflict for '{owner_id}' on '{norm_path}' "
                        f"(partition={clean_partition!r}): held by '{conflict.owner_id}' "
                        f"(partition={conflict.partition!r})."
                    )

            acquired: list[WriteClaim] = []
            for norm_path in norm_paths:
                existing = self._claims.setdefault(norm_path, [])
                claim = WriteClaim(path=norm_path, owner_id=owner_id, partition=clean_partition)
                if claim not in existing:
                    existing.append(claim)
                acquired.append(claim)
            return tuple(acquired)

    def release(
        self,
        owner_id: str,
        paths: Sequence[str] | None = None,
        *,
        partition: str | None = None,
    ) -> int:
        """Release locks held by `owner_id` (optionally filtered by paths/partition)."""
        target_paths = {_normalize_path(p) for p in paths} if paths is not None else None
        released = 0
        with self._lock:
            empty_keys: list[str] = []
            for path_key, claims in self._claims.items():
                if target_paths is not None and path_key not in target_paths:
                    continue
                kept: list[WriteClaim] = []
                for claim in claims:
                    matches_owner = claim.owner_id == owner_id
                    matches_part = partition is None or claim.partition == partition
                    if matches_owner and matches_part:
                        released += 1
                    else:
                        kept.append(claim)
                if kept:
                    self._claims[path_key] = kept
                else:
                    empty_keys.append(path_key)
            for key in empty_keys:
                del self._claims[key]
        return released

    def active_claims(self) -> tuple[WriteClaim, ...]:
        """Return a snapshot of all active write claims."""
        with self._lock:
            result: list[WriteClaim] = []
            for claims in self._claims.values():
                result.extend(claims)
            return tuple(result)


@dataclass(frozen=True)
class DelegatedTask:
    """A unit of work delegated by the Coordinator to a specialist."""

    task_id: str
    objective: str
    role: SpecialistRole
    write_paths: tuple[str, ...] = ()
    partition: str | None = None
    context_inputs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.task_id or not str(self.task_id).strip():
            raise ValueError("task_id must be non-empty.")
        if not isinstance(self.role, SpecialistRole):
            object.__setattr__(self, "role", SpecialistRole(self.role))
        object.__setattr__(
            self,
            "write_paths",
            tuple(_normalize_path(p) for p in self.write_paths),
        )


@dataclass(frozen=True)
class AgentArtifact:
    """Structured output returned by a specialist agent."""

    task_id: str
    agent_id: str
    role: SpecialistRole
    output: Any
    summary: str = ""
    modified_paths: tuple[str, ...] = ()
    claims: Mapping[str, Any] = field(default_factory=dict)
    status: str = "completed"
    evidence_ids: tuple[str, ...] = ()
    context_snapshot_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.role, SpecialistRole):
            object.__setattr__(self, "role", SpecialistRole(self.role))
        object.__setattr__(
            self,
            "modified_paths",
            tuple(_normalize_path(p) for p in self.modified_paths),
        )
        object.__setattr__(self, "evidence_ids", tuple(str(e) for e in self.evidence_ids))


@dataclass(frozen=True)
class ConflictRecord:
    """Detected disagreement between two specialist artifacts."""

    claim_key: str
    left_task_id: str
    left_agent_id: str
    left_value: Any
    right_task_id: str
    right_agent_id: str
    right_value: Any


@dataclass(frozen=True)
class IntegratedResult:
    """Final coordinated result after delegation, conflict verification, and integration."""

    coordinator_id: str
    artifacts: tuple[AgentArtifact, ...]
    conflicts_detected: tuple[ConflictRecord, ...]
    verification_triggered: bool
    verification_artifacts: tuple[AgentArtifact, ...]
    verified: bool
    integrated_output: dict[str, Any]


SpecialistRunner = Callable[[AgentSpec, DelegatedTask, dict[str, Any]], AgentArtifact]


class MultiAgentCoordinator:
    """Coordinates specialist agents with isolated contexts and conflict verification."""

    def __init__(
        self,
        *,
        specs: Sequence[AgentSpec] = (),
        lock_table: SingleWriterLockTable | None = None,
        runner: SpecialistRunner | None = None,
    ) -> None:
        self._lock_table = lock_table or SingleWriterLockTable()
        self._runner = runner
        self._specs_by_id: dict[str, AgentSpec] = {}
        self._specs_by_role: dict[SpecialistRole, list[AgentSpec]] = {}
        for spec in specs:
            self.register_spec(spec)

    @property
    def lock_table(self) -> SingleWriterLockTable:
        return self._lock_table

    def register_spec(self, spec: AgentSpec) -> None:
        self._specs_by_id[spec.agent_id] = spec
        self._specs_by_role.setdefault(spec.role, []).append(spec)

    def get_spec_for_role(self, role: SpecialistRole) -> AgentSpec:
        candidates = self._specs_by_role.get(role)
        if not candidates:
            raise LookupError(f"No AgentSpec registered for role '{role.value}'.")
        return candidates[0]

    def _build_isolated_context(self, spec: AgentSpec, task: DelegatedTask) -> dict[str, Any]:
        """Create a deep-copied, per-task isolated context dict."""
        snapshot_id = hashlib.sha256(
            f"{spec.agent_id}:{task.task_id}:{uuid.uuid4().hex}".encode("utf-8")
        ).hexdigest()[:16]
        return {
            "isolation_id": snapshot_id,
            "task_id": task.task_id,
            "agent_id": spec.agent_id,
            "role": spec.role.value,
            "objective": task.objective,
            "allowed_tools": list(spec.allowed_tools),
            "write_paths": list(task.write_paths),
            "max_steps": spec.max_steps,
            "inputs": copy.deepcopy(dict(task.context_inputs)),
        }

    def _validate_write_authorization(self, spec: AgentSpec, write_paths: tuple[str, ...]) -> None:
        if not write_paths:
            return
        if not spec.write_paths:
            raise AuthorizationError(
                f"Agent '{spec.agent_id}' ({spec.role.value}) has no write_paths authorized."
            )
        for req_path in write_paths:
            allowed = any(
                req_path == allowed_path or _paths_overlap(req_path, allowed_path)
                and (
                    req_path == allowed_path
                    or req_path.startswith(allowed_path.rstrip("/") + "/")
                    or allowed_path == "."
                )
                for allowed_path in spec.write_paths
            )
            if not allowed:
                raise AuthorizationError(
                    f"Agent '{spec.agent_id}' is not authorized to write '{req_path}'."
                )

    def delegate(
        self,
        task: DelegatedTask,
        *,
        runner: SpecialistRunner | None = None,
        hold_locks: bool = False,
    ) -> AgentArtifact:
        """Delegate a single task to a matching specialist with an isolated context."""
        active_runner = runner or self._runner
        if active_runner is None:
            raise RuntimeError("No specialist runner configured for MultiAgentCoordinator.")

        spec = self.get_spec_for_role(task.role)
        self._validate_write_authorization(spec, task.write_paths)
        isolated_ctx = self._build_isolated_context(spec, task)

        acquired = False
        if task.write_paths:
            self._lock_table.acquire(spec.agent_id, task.write_paths, partition=task.partition)
            acquired = True

        try:
            artifact = active_runner(spec, task, isolated_ctx)
            if not artifact.context_snapshot_id:
                artifact = AgentArtifact(
                    task_id=artifact.task_id,
                    agent_id=artifact.agent_id,
                    role=artifact.role,
                    output=artifact.output,
                    summary=artifact.summary,
                    modified_paths=artifact.modified_paths,
                    claims=dict(artifact.claims),
                    status=artifact.status,
                    evidence_ids=artifact.evidence_ids,
                    context_snapshot_id=isolated_ctx["isolation_id"],
                )
            return artifact
        finally:
            if acquired and not hold_locks:
                self._lock_table.release(spec.agent_id, task.write_paths, partition=task.partition)

    @staticmethod
    def detect_conflicts(artifacts: Sequence[AgentArtifact]) -> tuple[ConflictRecord, ...]:
        """Detect conflicting claims across specialist artifacts."""
        seen_claims: dict[str, AgentArtifact] = {}
        conflicts: list[ConflictRecord] = []
        for artifact in artifacts:
            for key, value in artifact.claims.items():
                if key not in seen_claims:
                    seen_claims[key] = artifact
                    continue
                prior = seen_claims[key]
                if prior.claims[key] != value:
                    conflicts.append(
                        ConflictRecord(
                            claim_key=key,
                            left_task_id=prior.task_id,
                            left_agent_id=prior.agent_id,
                            left_value=prior.claims[key],
                            right_task_id=artifact.task_id,
                            right_agent_id=artifact.agent_id,
                            right_value=value,
                        )
                    )
        return tuple(conflicts)

    def coordinate(
        self,
        tasks: Sequence[DelegatedTask],
        *,
        runner: SpecialistRunner | None = None,
    ) -> IntegratedResult:
        """Delegate tasks, detect conflicts, trigger VERIFICATION if needed, and integrate."""
        coordinator_spec = self.get_spec_for_role(SpecialistRole.COORDINATOR)
        artifacts = [self.delegate(task, runner=runner) for task in tasks]
        conflicts = self.detect_conflicts(artifacts)

        verification_artifacts: list[AgentArtifact] = []
        verification_triggered = bool(conflicts)
        verified = not verification_triggered

        if verification_triggered:
            verify_task = DelegatedTask(
                task_id=f"verify-{uuid.uuid4().hex[:8]}",
                objective="Verify and resolve conflicting specialist claims.",
                role=SpecialistRole.VERIFICATION,
                context_inputs={
                    "conflicts": [
                        {
                            "claim_key": c.claim_key,
                            "left": {"task_id": c.left_task_id, "agent_id": c.left_agent_id, "value": c.left_value},
                            "right": {"task_id": c.right_task_id, "agent_id": c.right_agent_id, "value": c.right_value},
                        }
                        for c in conflicts
                    ],
                    "artifacts": [
                        {
                            "task_id": a.task_id,
                            "agent_id": a.agent_id,
                            "role": a.role.value,
                            "claims": dict(a.claims),
                            "summary": a.summary,
                        }
                        for a in artifacts
                    ],
                },
            )
            verify_artifact = self.delegate(verify_task, runner=runner)
            verification_artifacts.append(verify_artifact)
            verified = verify_artifact.status == "verified" or bool(verify_artifact.claims.get("verified"))

        merged_claims: dict[str, Any] = {}
        for artifact in artifacts:
            merged_claims.update(artifact.claims)
        for v_art in verification_artifacts:
            merged_claims.update(v_art.claims)

        integrated_output = {
            "coordinator_id": coordinator_spec.agent_id,
            "task_count": len(tasks),
            "verified": verified,
            "claims": merged_claims,
            "summaries": {a.task_id: a.summary for a in artifacts},
        }

        return IntegratedResult(
            coordinator_id=coordinator_spec.agent_id,
            artifacts=tuple(artifacts),
            conflicts_detected=conflicts,
            verification_triggered=verification_triggered,
            verification_artifacts=tuple(verification_artifacts),
            verified=verified,
            integrated_output=integrated_output,
        )
