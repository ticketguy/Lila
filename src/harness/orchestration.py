"""Milestone M5 (WS-ORCH): Durable Task Orchestration and Bounded Parallelism.

Provides:
- Durable task state machine (PENDING, RUNNING, WAITING_APPROVAL, COMPLETED, FAILED, UNCERTAIN, CANCELLED)
- Atomic JSON checkpoint persistence (`DurableCheckpointStore`)
- Crash/restart recovery that marks interrupted non-idempotent side effects as `uncertain`
- Deadlock-free canonical resource lock manager (`CanonicalResourceLockManager`)
- Dependency-respecting bounded worker pool (`BoundedTaskOrchestrator`)
"""

from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .verification import format_failure_for_lila


class TaskState(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"
    UNCERTAIN = "uncertain"
    CANCELLED = "cancelled"


TERMINAL_STATES = frozenset({
    TaskState.COMPLETED,
    TaskState.FAILED,
    TaskState.UNCERTAIN,
    TaskState.CANCELLED,
})


class ApprovalRequiredError(RuntimeError):
    """Raised by a task handler when execution must pause for approval."""

    def __init__(self, invocation_id: str = "", message: str = "Approval required to continue.") -> None:
        super().__init__(message)
        self.invocation_id = invocation_id


@dataclass(frozen=True)
class ApprovalPending:
    """Marker returned by a task handler when execution is waiting for approval."""

    invocation_id: str = ""
    summary: str | None = None


@dataclass
class TaskNode:
    """One unit of work in a durable task graph."""

    task_id: str
    name: str
    dependencies: tuple[str, ...] = ()
    resource_keys: tuple[str, ...] = ()
    idempotent: bool = True
    state: TaskState = TaskState.PENDING
    attempts: int = 0
    error: str | None = None
    reason_code: str | None = None
    result_summary: str | None = None
    lila_failure_report: dict[str, Any] | None = None
    updated_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    tool_name: str = ""
    tool_args: dict[str, Any] = field(default_factory=dict)
    invocation_id: str = ""
    max_attempts: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "name": self.name,
            "dependencies": list(self.dependencies),
            "resource_keys": list(self.resource_keys),
            "idempotent": self.idempotent,
            "state": self.state.value,
            "attempts": self.attempts,
            "error": self.error,
            "reason_code": self.reason_code,
            "result_summary": self.result_summary,
            "lila_failure_report": self.lila_failure_report,
            "updated_utc": self.updated_utc,
            "tool_name": self.tool_name,
            "tool_args": dict(self.tool_args),
            "invocation_id": self.invocation_id,
            "max_attempts": self.max_attempts,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> TaskNode:
        raw_max_attempts = raw.get("max_attempts", 1)
        max_attempts = max(1, int(1 if raw_max_attempts is None else raw_max_attempts))
        return cls(
            task_id=str(raw["task_id"]),
            name=str(raw.get("name", raw["task_id"])),
            dependencies=tuple(raw.get("dependencies") or ()),
            resource_keys=tuple(raw.get("resource_keys") or ()),
            idempotent=bool(raw.get("idempotent", True)),
            state=TaskState(raw.get("state", TaskState.PENDING.value)),
            attempts=int(raw.get("attempts", 0)),
            error=raw.get("error"),
            reason_code=raw.get("reason_code"),
            result_summary=raw.get("result_summary"),
            lila_failure_report=raw.get("lila_failure_report"),
            updated_utc=str(raw.get("updated_utc") or datetime.now(timezone.utc).isoformat()),
            tool_name=str(raw.get("tool_name") or ""),
            tool_args=dict(raw.get("tool_args") or {}),
            invocation_id=str(raw.get("invocation_id") or ""),
            max_attempts=max_attempts,
        )


def canonicalize_resource_key(key: str) -> str:
    raw = str(key or "").strip()
    if not raw:
        return ""
    if raw.startswith(("file:", "path:")):
        prefix, _, rest = raw.partition(":")
        return f"{prefix}:{Path(rest).expanduser().resolve(strict=False)}"
    if os.sep in raw or raw.startswith(".") or raw.startswith("/"):
        return f"path:{Path(raw).expanduser().resolve(strict=False)}"
    return raw.lower()


class CanonicalResourceLockManager:
    """Deadlock-free canonical resource lock manager (always acquires in sorted order)."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._held: set[str] = set()

    def try_acquire_all(self, keys: Sequence[str]) -> tuple[bool, tuple[str, ...]]:
        canonical = tuple(sorted({canonicalize_resource_key(k) for k in keys if canonicalize_resource_key(k)}))
        with self._guard:
            if any(k in self._held for k in canonical):
                return False, ()
            self._held.update(canonical)
            return True, canonical

    def release_all(self, canonical_keys: Sequence[str]) -> None:
        with self._guard:
            for k in canonical_keys:
                self._held.discard(k)


class DurableCheckpointStore:
    """Atomic JSON checkpoint store with multi-run support and crash/restart recovery."""

    def __init__(self, checkpoint_path: Path | str) -> None:
        self._path = Path(checkpoint_path)
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path

    def _read_raw_unlocked(self) -> dict[str, Any]:
        if not self._path.is_file():
            return {}
        return dict(json.loads(self._path.read_text(encoding="utf-8")))

    def _write_raw_unlocked(self, payload: Mapping[str, Any]) -> None:
        encoded = json.dumps(payload, ensure_ascii=False, indent=2)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        tmp.write_text(encoded, encoding="utf-8")
        os.replace(tmp, self._path)

    def save_run(self, run_id: str, nodes: Mapping[str, TaskNode]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        serialized_tasks = {tid: node.to_dict() for tid, node in nodes.items()}
        with self._lock:
            existing = self._read_raw_unlocked()
            runs: dict[str, Any] = dict(existing.get("runs") or {})
            legacy_run_id = existing.get("run_id")
            if legacy_run_id and legacy_run_id not in runs and isinstance(existing.get("tasks"), Mapping):
                runs[str(legacy_run_id)] = {
                    "run_id": str(legacy_run_id),
                    "updated_utc": existing.get("updated_utc") or now,
                    "tasks": existing["tasks"],
                }
            runs[run_id] = {
                "run_id": run_id,
                "updated_utc": now,
                "tasks": serialized_tasks,
            }
            payload = {
                "run_id": run_id,
                "updated_utc": now,
                "tasks": serialized_tasks,
                "runs": runs,
            }
            self._write_raw_unlocked(payload)

    def save(self, run_id: str, nodes: Mapping[str, TaskNode]) -> None:
        self.save_run(run_id, nodes)

    def load(self) -> tuple[str | None, dict[str, TaskNode]]:
        if not self._path.is_file():
            return None, {}
        with self._lock:
            raw = self._read_raw_unlocked()
        tasks = {
            tid: TaskNode.from_dict(node_dict)
            for tid, node_dict in (raw.get("tasks") or {}).items()
        }
        return raw.get("run_id"), tasks

    def load_run(self, run_id: str) -> dict[str, TaskNode]:
        if not self._path.is_file():
            return {}
        with self._lock:
            raw = self._read_raw_unlocked()
        runs = raw.get("runs") or {}
        if run_id in runs:
            raw_tasks = (runs[run_id] or {}).get("tasks") or {}
        elif raw.get("run_id") == run_id:
            raw_tasks = raw.get("tasks") or {}
        else:
            return {}
        return {
            tid: TaskNode.from_dict(node_dict)
            for tid, node_dict in raw_tasks.items()
        }

    def list_runs(self) -> list[str]:
        if not self._path.is_file():
            return []
        with self._lock:
            raw = self._read_raw_unlocked()
        runs = raw.get("runs") or {}
        run_ids = list(runs.keys())
        top_run_id = raw.get("run_id")
        if top_run_id and top_run_id not in runs:
            run_ids.append(str(top_run_id))
        return run_ids

    def recover_on_restart(self) -> tuple[str | None, dict[str, TaskNode]]:
        """Recover interrupted tasks after a crash/restart.

        Non-idempotent tasks that were RUNNING are marked UNCERTAIN (never COMPLETED).
        Idempotent tasks that were RUNNING are reset to PENDING for safe re-execution.
        """
        run_id, tasks = self.load()
        changed = False
        for node in tasks.values():
            if node.state is TaskState.RUNNING:
                changed = True
                node.updated_utc = datetime.now(timezone.utc).isoformat()
                if node.idempotent:
                    node.state = TaskState.PENDING
                    node.reason_code = "orchestration.recovered_idempotent_retry"
                else:
                    node.state = TaskState.UNCERTAIN
                    node.reason_code = "orchestration.interrupted_non_idempotent"
                    node.error = "Task was interrupted mid-execution and is non-idempotent; outcome is uncertain."
                    node.lila_failure_report = format_failure_for_lila(
                        "harness.orchestration",
                        node.reason_code,
                        node.error,
                        tool_name=node.name,
                        recoverable=False,
                    )
        if changed and run_id is not None:
            self.save(run_id, tasks)
        return run_id, tasks


@dataclass(frozen=True)
class OrchestrationRunSummary:
    run_id: str
    tasks: Mapping[str, TaskNode]
    all_succeeded: bool
    failure_reports: tuple[dict[str, Any], ...]


class BoundedTaskOrchestrator:
    """Executes a durable task DAG with bounded parallelism and canonical resource locks."""

    def __init__(
        self,
        checkpoint_store: DurableCheckpointStore | None = None,
        *,
        max_workers: int = 3,
    ) -> None:
        if max_workers < 1 or max_workers > 16:
            raise ValueError("max_workers must be between 1 and 16.")
        self._max_workers = max_workers
        self._checkpoints = checkpoint_store
        self._locks = CanonicalResourceLockManager()
        self._cancelled = False
        self._cancelled_runs: set[str] = set()
        self._state_lock = threading.Lock()
        self._active_run_id: str | None = None
        self._active_node_map: dict[str, TaskNode] | None = None
        self._pending_approvals: dict[str, str] = {}

    def cancel_all(self) -> None:
        self._cancelled = True

    def cancel_run(self, run_id: str) -> bool:
        """Request cooperative cancellation of a specific orchestrator run."""
        rid = str(run_id or "").strip()
        if not rid:
            return False
        with self._state_lock:
            self._cancelled_runs.add(rid)
            return self._active_run_id == rid

    def suspend_for_approval(self, node_id: str, invocation_id: str = "") -> TaskNode | None:
        """Pause a task node in WAITING_APPROVAL and persist its invocation_id."""
        with self._state_lock:
            self._pending_approvals[node_id] = invocation_id
            if self._active_node_map is not None and node_id in self._active_node_map:
                node = self._active_node_map[node_id]
                if node.state is not TaskState.RUNNING:
                    self._mark_waiting_approval(node, invocation_id)
                    if self._checkpoints is not None and self._active_run_id is not None:
                        self._checkpoints.save_run(self._active_run_id, self._active_node_map)
                    self._pending_approvals.pop(node_id, None)
                return node

        if self._checkpoints is not None:
            run_id, tasks = self._checkpoints.load()
            if run_id is not None and node_id in tasks:
                node = tasks[node_id]
                self._mark_waiting_approval(node, invocation_id)
                self._checkpoints.save_run(run_id, tasks)
                with self._state_lock:
                    self._pending_approvals.pop(node_id, None)
                return node
        return None

    @staticmethod
    def _mark_waiting_approval(node: TaskNode, invocation_id: str) -> None:
        node.state = TaskState.WAITING_APPROVAL
        if invocation_id:
            node.invocation_id = invocation_id
        node.reason_code = "orchestration.waiting_approval"
        node.error = None
        node.lila_failure_report = None
        node.updated_utc = datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _build_summary(run_id: str, node_map: Mapping[str, TaskNode]) -> OrchestrationRunSummary:
        failures = tuple(
            n.lila_failure_report
            for n in node_map.values()
            if n.lila_failure_report is not None
        )
        return OrchestrationRunSummary(
            run_id=run_id,
            tasks=node_map,
            all_succeeded=all(n.state is TaskState.COMPLETED for n in node_map.values()),
            failure_reports=failures,
        )

    def resume_node(
        self,
        run_id: str,
        node_id: str,
        *,
        approved: bool = True,
        handler: Callable[[TaskNode], Any] | None = None,
        handlers: Mapping[str, Callable[[TaskNode], Any]] | None = None,
        handler_factory: Callable[[TaskNode], Callable[[TaskNode], Any]] | None = None,
        result_summary: str | None = None,
    ) -> OrchestrationRunSummary:
        """Resume or deny a WAITING_APPROVAL node from its checkpointed run."""
        if self._checkpoints is None:
            raise ValueError("Cannot resume_node without a DurableCheckpointStore.")
        tasks = self._checkpoints.load_run(run_id)
        if not tasks:
            raise KeyError(f"No checkpoint found for run_id '{run_id}'.")
        if node_id not in tasks:
            raise KeyError(f"Task '{node_id}' not found in run '{run_id}'.")

        node = tasks[node_id]
        if node.state not in {TaskState.WAITING_APPROVAL, TaskState.PENDING}:
            raise ValueError(
                f"Task '{node_id}' is in state '{node.state.value}', expected 'waiting_approval' or 'pending'."
            )

        resolved_handlers = dict(handlers or {})
        if handler is not None:
            resolved_handlers[node_id] = handler

        now = datetime.now(timezone.utc).isoformat()
        if not approved:
            node.state = TaskState.CANCELLED
            node.reason_code = "orchestration.approval_denied"
            node.error = "Approval denied."
            node.lila_failure_report = format_failure_for_lila(
                "harness.orchestration",
                node.reason_code,
                node.error,
                tool_name=node.name,
            )
            node.updated_utc = now
            self._checkpoints.save_run(run_id, tasks)
            return self.run(
                run_id,
                list(tasks.values()),
                resolved_handlers,
                handler_factory=handler_factory,
            )

        if (
            result_summary is not None
            and not resolved_handlers
            and handler_factory is None
        ):
            node.state = TaskState.COMPLETED
            node.result_summary = result_summary
            node.reason_code = "orchestration.completed"
            node.error = None
            node.lila_failure_report = None
            node.updated_utc = now
            self._checkpoints.save_run(run_id, tasks)
            return self._build_summary(run_id, tasks)

        node.state = TaskState.PENDING
        node.reason_code = "orchestration.approval_granted"
        node.error = None
        node.lila_failure_report = None
        node.updated_utc = now
        self._checkpoints.save_run(run_id, tasks)

        if not resolved_handlers and handler_factory is None:
            return self._build_summary(run_id, tasks)

        return self.run(
            run_id,
            list(tasks.values()),
            resolved_handlers,
            handler_factory=handler_factory,
        )

    def run(
        self,
        run_id: str,
        nodes: Sequence[TaskNode] | None = None,
        handlers: Mapping[str, Callable[[TaskNode], Any]] | None = None,
        *,
        handler_factory: Callable[[TaskNode], Callable[[TaskNode], Any]] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> OrchestrationRunSummary:
        if nodes is None:
            if self._checkpoints is None:
                raise ValueError("nodes must be provided when no checkpoint store is configured.")
            loaded = self._checkpoints.load_run(run_id)
            if not loaded:
                raise KeyError(f"No checkpoint found for run_id '{run_id}'.")
            node_map = loaded
        else:
            node_map = {n.task_id: n for n in nodes}
            if len(node_map) != len(nodes):
                raise ValueError("Duplicate task_id in orchestration graph.")

        resolved_handlers = dict(handlers or {})

        def save_checkpoint() -> None:
            if self._checkpoints is not None:
                self._checkpoints.save_run(run_id, node_map)

        save_checkpoint()

        active: dict[Future[tuple[str, str, str | None, str | None, str]], tuple[str, tuple[str, ...]]] = {}

        with self._state_lock:
            self._active_run_id = run_id
            self._active_node_map = node_map
            self._pending_approvals.clear()

        def _is_cancelled() -> bool:
            if self._cancelled or (cancel_event is not None and cancel_event.is_set()):
                return True
            with self._state_lock:
                return run_id in self._cancelled_runs

        try:
            with ThreadPoolExecutor(max_workers=self._max_workers, thread_name_prefix="lila-orch") as pool:
                while True:
                    cancelled_now = _is_cancelled()
                    if cancelled_now:
                        for node in node_map.values():
                            if node.state is TaskState.PENDING:
                                node.state = TaskState.CANCELLED
                                node.reason_code = "orchestration.cancelled"
                        save_checkpoint()

                    # Cancel tasks whose dependency failed/uncertain/cancelled
                    for node in node_map.values():
                        if node.state is not TaskState.PENDING:
                            continue
                        dep_states = [node_map[d].state for d in node.dependencies if d in node_map]
                        if any(s in {TaskState.FAILED, TaskState.UNCERTAIN, TaskState.CANCELLED} for s in dep_states):
                            node.state = TaskState.CANCELLED
                            node.reason_code = "orchestration.dependency_failed"
                            node.error = "Skipped because an upstream dependency did not complete."
                            node.lila_failure_report = format_failure_for_lila(
                                "harness.orchestration",
                                node.reason_code,
                                node.error,
                                tool_name=node.name,
                            )
                            save_checkpoint()

                    blocked_on_lock = False

                    # Dispatch ready tasks up to max_workers
                    for node in node_map.values():
                        if len(active) >= self._max_workers:
                            break
                        if node.state is not TaskState.PENDING or cancelled_now or _is_cancelled():
                            continue
                        if not all(
                            d in node_map and node_map[d].state is TaskState.COMPLETED
                            for d in node.dependencies
                        ):
                            continue
                        handler = resolved_handlers.get(node.task_id)
                        if handler is None and handler_factory is not None:
                            handler = handler_factory(node)
                        if handler is None:
                            node.state = TaskState.FAILED
                            node.reason_code = "orchestration.missing_handler"
                            node.error = f"No handler registered for task '{node.task_id}'."
                            node.lila_failure_report = format_failure_for_lila(
                                "harness.orchestration", node.reason_code, node.error, tool_name=node.name
                            )
                            save_checkpoint()
                            continue

                        acquired, locked_keys = self._locks.try_acquire_all(node.resource_keys)
                        if not acquired:
                            blocked_on_lock = True
                            continue

                        node.state = TaskState.RUNNING
                        node.attempts += 1
                        node.updated_utc = datetime.now(timezone.utc).isoformat()
                        save_checkpoint()

                        def _exec(target_node: TaskNode = node, fn: Callable[[TaskNode], Any] = handler):
                            try:
                                out = fn(target_node)
                                if isinstance(out, ApprovalPending):
                                    return target_node.task_id, "approval", out.summary, None, out.invocation_id
                                if isinstance(out, Mapping) and (
                                    out.get("waiting_approval") is True
                                    or out.get("status") == TaskState.WAITING_APPROVAL.value
                                ):
                                    return (
                                        target_node.task_id,
                                        "approval",
                                        out.get("summary"),
                                        None,
                                        str(out.get("invocation_id") or ""),
                                    )
                                summary = out if (out is None or isinstance(out, str)) else str(out)
                                return target_node.task_id, "ok", summary, None, ""
                            except ApprovalRequiredError as exc:
                                return target_node.task_id, "approval", None, None, exc.invocation_id
                            except Exception as exc:
                                return target_node.task_id, "error", None, f"{type(exc).__name__}: {exc}", ""

                        fut = pool.submit(_exec)
                        active[fut] = (node.task_id, locked_keys)

                    if not active:
                        if not blocked_on_lock:
                            break
                        time.sleep(0.01)
                        continue

                    done, _ = wait(active.keys(), timeout=0.1, return_when=FIRST_COMPLETED)
                    if not done:
                        continue
                    for fut in done:
                        tid, locked_keys = active.pop(fut)
                        self._locks.release_all(locked_keys)
                        node = node_map[tid]
                        _, status_kind, summary, err, inv_id = fut.result()
                        with self._state_lock:
                            pending_inv = self._pending_approvals.pop(tid, None)
                        if pending_inv is not None and status_kind != "error":
                            status_kind = "approval"
                            inv_id = inv_id or pending_inv

                        node.updated_utc = datetime.now(timezone.utc).isoformat()
                        if status_kind == "approval":
                            self._mark_waiting_approval(node, inv_id)
                            if summary is not None:
                                node.result_summary = summary
                        elif status_kind == "ok":
                            node.state = TaskState.COMPLETED
                            node.result_summary = summary
                            node.reason_code = "orchestration.completed"
                            node.error = None
                            node.lila_failure_report = None
                        elif node.idempotent and node.attempts < node.max_attempts:
                            node.state = TaskState.PENDING
                            node.error = err or "Transient task failure; retrying."
                            node.reason_code = "orchestration.retry_pending"
                            node.lila_failure_report = None
                        else:
                            node.state = TaskState.FAILED
                            node.error = err or "Task execution failed."
                            node.reason_code = "orchestration.task_failed"
                            node.lila_failure_report = format_failure_for_lila(
                                "harness.orchestration",
                                node.reason_code,
                                node.error,
                                tool_name=node.name,
                            )
                        save_checkpoint()
        finally:
            with self._state_lock:
                self._active_run_id = None
                self._active_node_map = None
                self._pending_approvals.clear()
                self._cancelled_runs.discard(run_id)

        return self._build_summary(run_id, node_map)
