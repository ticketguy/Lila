"""Phase 3: Deterministic execution replay and harness self-evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence


def load_jsonl_records(path: Path | str) -> list[dict[str, Any]]:
    """Load JSONL records from *path*, skipping blank or malformed lines."""
    file_path = Path(path)
    if not file_path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for raw in file_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            records.append(parsed)
    return records


def _parse_timestamp_sort_key(ts: Optional[str]) -> tuple[int, str]:
    if not ts:
        return (1, "")
    text = str(ts).strip()
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return (0, dt.isoformat())
    except ValueError:
        return (0, text)


@dataclass(frozen=True)
class TraceStep:
    """Single reconstructed step belonging to a correlated trace."""

    trace_id: str
    step_index: int
    source: str
    tool: Optional[str] = None
    lifecycle_stage: Optional[str] = None
    status: Optional[str] = None
    model: Optional[str] = None
    elapsed_ms: Optional[float] = None
    timestamp: Optional[str] = None
    invocation_id: Optional[str] = None
    raw: dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.raw is None:
            object.__setattr__(self, "raw", {})


@dataclass(frozen=True)
class DivergedStep:
    """Details about a step where replay execution diverged from the recorded trace."""

    step_index: int
    expected: dict[str, Any]
    actual: Any
    reason: str


@dataclass(frozen=True)
class ReplayReport:
    """Deterministic replay outcome for a single trace_id."""

    trace_id: str
    total_steps: int
    matched_steps: int
    diverged_steps: tuple[DivergedStep, ...]
    status: str

    @property
    def step_match_rate(self) -> float:
        if self.total_steps <= 0:
            return 0.0
        return self.matched_steps / self.total_steps


class ExecutionReplay:
    """Reads traces.jsonl / interactions.jsonl and replays ordered trace steps deterministically."""

    def __init__(
        self,
        trace_path: Optional[Path | str] = None,
        interaction_path: Optional[Path | str] = None,
        *,
        records: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> None:
        self._trace_path = Path(trace_path) if trace_path is not None else None
        self._interaction_path = Path(interaction_path) if interaction_path is not None else None
        self._raw_records: list[tuple[str, int, dict[str, Any]]] = []
        self._load_sources(records)

    def _load_sources(self, inline_records: Optional[Sequence[Mapping[str, Any]]]) -> None:
        order = 0
        if self._trace_path is not None:
            for rec in load_jsonl_records(self._trace_path):
                self._raw_records.append(("trace", order, rec))
                order += 1
        if self._interaction_path is not None:
            for rec in load_jsonl_records(self._interaction_path):
                self._raw_records.append(("interaction", order, rec))
                order += 1
        if inline_records is not None:
            for rec in inline_records:
                source = str(rec.get("source") or ("interaction" if "user" in rec and "assistant" in rec else "trace"))
                self._raw_records.append((source, order, dict(rec)))
                order += 1

    def list_trace_ids(self) -> list[str]:
        seen: dict[str, None] = {}
        for _, _, rec in self._raw_records:
            tid = rec.get("trace_id")
            if tid:
                seen.setdefault(str(tid), None)
        return list(seen.keys())

    def reconstruct_trace(self, trace_id: str) -> list[TraceStep]:
        """Reconstruct ordered TraceSteps for *trace_id*."""
        matching: list[tuple[tuple[Any, ...], str, dict[str, Any]]] = []
        for source, order, rec in self._raw_records:
            if str(rec.get("trace_id") or "") != trace_id:
                continue
            explicit_step = rec.get("step_index")
            if explicit_step is None:
                explicit_step = rec.get("sequence")
            ts = rec.get("timestamp_utc") or rec.get("timestamp")
            has_explicit = 0 if explicit_step is not None else 1
            explicit_val = int(explicit_step) if explicit_step is not None else 0
            sort_key = (has_explicit, explicit_val, _parse_timestamp_sort_key(ts), order)
            matching.append((sort_key, source, rec))

        matching.sort(key=lambda item: item[0])

        steps: list[TraceStep] = []
        for idx, (_, source, rec) in enumerate(matching):
            verification = rec.get("verification") if isinstance(rec.get("verification"), Mapping) else {}
            metadata = rec.get("metadata") if isinstance(rec.get("metadata"), Mapping) else {}
            status = rec.get("status") or verification.get("status")
            elapsed = rec.get("elapsed_ms")
            if elapsed is None:
                elapsed = rec.get("latency_ms")
            model = rec.get("model") or metadata.get("model")
            ts = rec.get("timestamp_utc") or rec.get("timestamp")
            steps.append(
                TraceStep(
                    trace_id=trace_id,
                    step_index=idx,
                    source=source,
                    tool=rec.get("tool"),
                    lifecycle_stage=rec.get("lifecycle_stage"),
                    status=str(status) if status is not None else None,
                    model=str(model) if model is not None else None,
                    elapsed_ms=float(elapsed) if elapsed is not None else None,
                    timestamp=str(ts) if ts is not None else None,
                    invocation_id=rec.get("invocation_id"),
                    raw=dict(rec),
                )
            )
        return steps

    @staticmethod
    def _compare_step(step: TraceStep, actual: Any) -> Optional[str]:
        if isinstance(actual, bool):
            return None if actual else "executor returned False"

        if isinstance(actual, TraceStep):
            if actual.tool != step.tool:
                return f"tool mismatch: expected {step.tool!r}, got {actual.tool!r}"
            if actual.lifecycle_stage != step.lifecycle_stage:
                return f"lifecycle_stage mismatch: expected {step.lifecycle_stage!r}, got {actual.lifecycle_stage!r}"
            if step.status is not None and actual.status != step.status:
                return f"status mismatch: expected {step.status!r}, got {actual.status!r}"
            return None

        if isinstance(actual, Mapping):
            if "matched" in actual:
                return None if bool(actual["matched"]) else str(actual.get("reason") or "explicit mismatch")
            if "match" in actual:
                return None if bool(actual["match"]) else str(actual.get("reason") or "explicit mismatch")

            checked_any = False
            if "tool" in actual:
                checked_any = True
                if actual["tool"] != step.tool:
                    return f"tool mismatch: expected {step.tool!r}, got {actual['tool']!r}"
            if "lifecycle_stage" in actual:
                checked_any = True
                if actual["lifecycle_stage"] != step.lifecycle_stage:
                    return (
                        f"lifecycle_stage mismatch: expected {step.lifecycle_stage!r}, "
                        f"got {actual['lifecycle_stage']!r}"
                    )
            if "status" in actual:
                checked_any = True
                actual_status = str(actual["status"]).lower() if actual["status"] is not None else None
                expected_status = str(step.status).lower() if step.status is not None else None
                if actual_status != expected_status:
                    return f"status mismatch: expected {step.status!r}, got {actual['status']!r}"
            if checked_any:
                return None
            return None if dict(actual) == step.raw else "record payload mismatch"

        if isinstance(actual, str):
            if step.tool is not None and actual == step.tool:
                return None
            if step.status is not None and actual.lower() == step.status.lower():
                return None
            return f"output mismatch: got {actual!r}"

        return "unsupported executor return value"

    def replay(self, trace_id: str, executor_fn: Callable[[TraceStep], Any]) -> ReplayReport:
        """Deterministically replay all steps for *trace_id* via *executor_fn*."""
        steps = self.reconstruct_trace(trace_id)
        if not steps:
            return ReplayReport(
                trace_id=trace_id,
                total_steps=0,
                matched_steps=0,
                diverged_steps=(),
                status="not_found",
            )

        matched = 0
        diverged: list[DivergedStep] = []
        for step in steps:
            expected_summary = {
                "tool": step.tool,
                "lifecycle_stage": step.lifecycle_stage,
                "status": step.status,
            }
            try:
                actual = executor_fn(step)
            except Exception as exc:  # noqa: BLE001 - capture executor failure as divergence
                diverged.append(
                    DivergedStep(
                        step_index=step.step_index,
                        expected=expected_summary,
                        actual=None,
                        reason=f"executor raised {type(exc).__name__}: {exc}",
                    )
                )
                continue

            mismatch_reason = self._compare_step(step, actual)
            if mismatch_reason is None:
                matched += 1
            else:
                diverged.append(
                    DivergedStep(
                        step_index=step.step_index,
                        expected=expected_summary,
                        actual=actual,
                        reason=mismatch_reason,
                    )
                )

        status = "matched" if not diverged else "diverged"
        return ReplayReport(
            trace_id=trace_id,
            total_steps=len(steps),
            matched_steps=matched,
            diverged_steps=tuple(diverged),
            status=status,
        )


@dataclass(frozen=True)
class EvaluationMetrics:
    """Aggregated harness evaluation metrics for a model or overall."""

    model: Optional[str]
    total_records: int
    task_completion_rate: float
    tool_selection_accuracy: float
    first_attempt_success_rate: float
    recovery_success_rate: float
    verification_accuracy: float
    avg_latency_ms: float
    human_intervention_rate: float


def _extract_model_name(record: Mapping[str, Any]) -> str:
    metadata = record.get("metadata") if isinstance(record.get("metadata"), Mapping) else {}
    model = record.get("model") or metadata.get("model") or "unknown"
    return str(model)


def _is_completed(record: Mapping[str, Any]) -> Optional[bool]:
    if "task_completed" in record:
        return bool(record["task_completed"])
    if "completed" in record:
        return bool(record["completed"])
    verification = record.get("verification") if isinstance(record.get("verification"), Mapping) else {}
    status = record.get("status")
    if status is not None:
        return str(status).strip().lower() in {"completed", "success", "verified", "passed"}
    stage = record.get("lifecycle_stage")
    if stage is not None:
        s_norm = str(stage).strip().lower()
        if s_norm in {"completed", "success", "verified", "passed"}:
            return True
        if s_norm in {"failed", "cancelled", "canceled", "error"}:
            return False
    v_status = verification.get("status")
    if v_status is not None:
        return str(v_status).strip().lower() in {"completed", "success", "verified", "passed"}
    return None


def _is_tool_accurate(record: Mapping[str, Any]) -> Optional[bool]:
    if "tool_selection_correct" in record:
        return bool(record["tool_selection_correct"])
    if "tool_correct" in record:
        return bool(record["tool_correct"])
    if "expected_tool" in record and "tool" in record:
        return record["expected_tool"] == record["tool"]
    return None


def _is_first_attempt_success(record: Mapping[str, Any], completed: Optional[bool]) -> Optional[bool]:
    if "first_attempt_success" in record:
        return bool(record["first_attempt_success"])
    if "attempt" in record and completed is not None:
        return int(record["attempt"]) == 1 and completed
    if completed is not None and not record.get("recovery_needed") and not record.get("had_error"):
        return completed
    return None


def _recovery_outcome(record: Mapping[str, Any]) -> tuple[bool, bool]:
    """Return (recovery_needed, recovery_succeeded)."""
    needed = bool(
        record.get("recovery_needed")
        or record.get("recovery_attempted")
        or record.get("had_error")
        or (isinstance(record.get("attempt"), int) and record["attempt"] > 1)
    )
    if not needed:
        return (False, False)
    if "recovered" in record:
        return (True, bool(record["recovered"]))
    completed = _is_completed(record)
    return (True, bool(completed))


def _is_verification_accurate(record: Mapping[str, Any]) -> Optional[bool]:
    if "verification_accurate" in record:
        return bool(record["verification_accurate"])
    if "verification_correct" in record:
        return bool(record["verification_correct"])
    verification = record.get("verification") if isinstance(record.get("verification"), Mapping) else {}
    v_status = verification.get("status")
    if v_status is None:
        return None
    v_norm = str(v_status).strip().lower()
    if "reported_success" in record:
        reported = bool(record["reported_success"])
        return (v_norm == "verified") if reported else (v_norm == "failed")
    return v_norm == "verified"


def _extract_latency_ms(record: Mapping[str, Any]) -> Optional[float]:
    val = record.get("latency_ms")
    if val is None:
        val = record.get("elapsed_ms")
    if val is None:
        return None
    return float(val)


def _is_human_intervention(record: Mapping[str, Any]) -> bool:
    return bool(
        record.get("human_intervention")
        or record.get("requires_approval")
        or record.get("escalated_to_human")
        or record.get("lifecycle_stage") == "awaiting_approval"
    )


def _safe_rate(num: int, den: int) -> float:
    return (num / den) if den > 0 else 0.0


class HarnessEvaluator:
    """Aggregates trace and evaluation records into EvaluationMetrics."""

    def __init__(self, records: Optional[Sequence[Mapping[str, Any]]] = None) -> None:
        self._records: list[dict[str, Any]] = [dict(r) for r in records] if records else []

    @classmethod
    def from_jsonl(cls, path: Path | str) -> "HarnessEvaluator":
        return cls(load_jsonl_records(path))

    def add_record(self, record: Mapping[str, Any]) -> None:
        self._records.append(dict(record))

    def add_records(self, records: Sequence[Mapping[str, Any]]) -> None:
        for rec in records:
            self._records.append(dict(rec))

    @staticmethod
    def _compute_metrics(records: Sequence[Mapping[str, Any]], *, model: Optional[str]) -> EvaluationMetrics:
        total = len(records)
        if total == 0:
            return EvaluationMetrics(
                model=model,
                total_records=0,
                task_completion_rate=0.0,
                tool_selection_accuracy=0.0,
                first_attempt_success_rate=0.0,
                recovery_success_rate=0.0,
                verification_accuracy=0.0,
                avg_latency_ms=0.0,
                human_intervention_rate=0.0,
            )

        comp_num = comp_den = 0
        tool_num = tool_den = 0
        first_num = first_den = 0
        rec_num = rec_den = 0
        ver_num = ver_den = 0
        latencies: list[float] = []
        human_count = 0

        for rec in records:
            completed = _is_completed(rec)
            if completed is not None:
                comp_den += 1
                if completed:
                    comp_num += 1

            tool_ok = _is_tool_accurate(rec)
            if tool_ok is not None:
                tool_den += 1
                if tool_ok:
                    tool_num += 1

            first_ok = _is_first_attempt_success(rec, completed)
            if first_ok is not None:
                first_den += 1
                if first_ok:
                    first_num += 1

            needed, recovered = _recovery_outcome(rec)
            if needed:
                rec_den += 1
                if recovered:
                    rec_num += 1

            ver_ok = _is_verification_accurate(rec)
            if ver_ok is not None:
                ver_den += 1
                if ver_ok:
                    ver_num += 1

            latency = _extract_latency_ms(rec)
            if latency is not None:
                latencies.append(latency)

            if _is_human_intervention(rec):
                human_count += 1

        avg_latency = (sum(latencies) / len(latencies)) if latencies else 0.0
        return EvaluationMetrics(
            model=model,
            total_records=total,
            task_completion_rate=_safe_rate(comp_num, comp_den),
            tool_selection_accuracy=_safe_rate(tool_num, tool_den),
            first_attempt_success_rate=_safe_rate(first_num, first_den),
            recovery_success_rate=_safe_rate(rec_num, rec_den),
            verification_accuracy=_safe_rate(ver_num, ver_den),
            avg_latency_ms=avg_latency,
            human_intervention_rate=_safe_rate(human_count, total),
        )

    def evaluate(self, *, model: Optional[str] = None) -> EvaluationMetrics:
        """Compute EvaluationMetrics overall or for a specific *model*."""
        if model is None:
            return self._compute_metrics(self._records, model=None)
        filtered = [r for r in self._records if _extract_model_name(r) == model]
        return self._compute_metrics(filtered, model=model)

    def evaluate_by_model(self) -> dict[str, EvaluationMetrics]:
        """Compute EvaluationMetrics grouped by model name."""
        grouped: dict[str, list[dict[str, Any]]] = {}
        for rec in self._records:
            name = _extract_model_name(rec)
            grouped.setdefault(name, []).append(rec)
        return {
            name: self._compute_metrics(recs, model=name)
            for name, recs in grouped.items()
        }

    def summary(self) -> dict[str, Any]:
        return {
            "overall": self.evaluate(),
            "by_model": self.evaluate_by_model(),
        }
