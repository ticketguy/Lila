"""Phase 4 Multi-Bucket Context Engineering Store.

Provides structured 6-bucket context management, token-budget compaction with
critical-state reconstruction, and JSON snapshot persistence across sessions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import json
from pathlib import Path
from typing import Any, Optional
import uuid


class ContextBucket(str, Enum):
    ACTIVE = "active"
    PROJECT = "project"
    TASK = "task"
    ENVIRONMENTAL = "environmental"
    HISTORICAL = "historical"
    EVIDENCE = "evidence"


# Eviction order during compaction: most disposable first, most critical last.
_BUCKET_EVICTION_ORDER: tuple[ContextBucket, ...] = (
    ContextBucket.HISTORICAL,
    ContextBucket.ENVIRONMENTAL,
    ContextBucket.EVIDENCE,
    ContextBucket.PROJECT,
    ContextBucket.TASK,
    ContextBucket.ACTIVE,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def estimate_tokens(text: str) -> int:
    """Deterministic lightweight token estimator (~4 chars per token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _default_buckets() -> dict[ContextBucket, list[ContextItem]]:
    return {bucket: [] for bucket in ContextBucket}


@dataclass
class ContextItem:
    bucket: ContextBucket
    content: str
    item_id: str = field(default_factory=lambda: f"ctx-{uuid.uuid4().hex[:10]}")
    priority: int = 1
    pinned: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp_utc: str = field(default_factory=_utc_now_iso)

    @property
    def estimated_tokens(self) -> int:
        return estimate_tokens(self.content)

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "bucket": self.bucket.value,
            "content": self.content,
            "priority": self.priority,
            "pinned": self.pinned,
            "metadata": dict(self.metadata),
            "timestamp_utc": self.timestamp_utc,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ContextItem:
        return cls(
            item_id=str(data.get("item_id") or f"ctx-{uuid.uuid4().hex[:10]}"),
            bucket=ContextBucket(data["bucket"]),
            content=str(data.get("content", "")),
            priority=int(data.get("priority", 1)),
            pinned=bool(data.get("pinned", False)),
            metadata=dict(data.get("metadata") or {}),
            timestamp_utc=str(data.get("timestamp_utc") or _utc_now_iso()),
        )


@dataclass
class ContextBundle:
    buckets: dict[ContextBucket, list[ContextItem]] = field(default_factory=_default_buckets)
    current_objective: str = ""
    decisions: list[str] = field(default_factory=list)
    modified_files: list[str] = field(default_factory=list)
    tests_executed: list[dict[str, Any]] = field(default_factory=list)
    outstanding_tasks: list[str] = field(default_factory=list)
    discoveries: list[str] = field(default_factory=list)
    next_action: str = ""
    compaction_count: int = 0
    last_compacted_utc: Optional[str] = None

    def __post_init__(self) -> None:
        for bucket in ContextBucket:
            if bucket not in self.buckets:
                self.buckets[bucket] = []

    def bucket_items(self, bucket: ContextBucket) -> list[ContextItem]:
        return self.buckets[bucket]

    def critical_state_text(self) -> str:
        lines: list[str] = []
        if self.current_objective:
            lines.append(f"Objective: {self.current_objective}")
        if self.decisions:
            lines.append("Decisions: " + "; ".join(self.decisions))
        if self.modified_files:
            lines.append("Modified files: " + ", ".join(self.modified_files))
        if self.tests_executed:
            rendered = [
                f"{t.get('name', 'test')}={'PASS' if t.get('passed') else 'FAIL'}"
                for t in self.tests_executed
            ]
            lines.append("Tests: " + "; ".join(rendered))
        if self.outstanding_tasks:
            lines.append("Outstanding: " + "; ".join(self.outstanding_tasks))
        if self.discoveries:
            lines.append("Discoveries: " + "; ".join(self.discoveries))
        if self.next_action:
            lines.append(f"Next action: {self.next_action}")
        return "\n".join(lines)

    def critical_state_tokens(self) -> int:
        return estimate_tokens(self.critical_state_text())

    def bucket_tokens(self, bucket: Optional[ContextBucket] = None) -> int:
        if bucket is not None:
            return sum(item.estimated_tokens for item in self.buckets[bucket])
        return sum(
            item.estimated_tokens
            for items in self.buckets.values()
            for item in items
        )

    def total_estimated_tokens(self) -> int:
        return self.critical_state_tokens() + self.bucket_tokens()

    def to_dict(self) -> dict[str, Any]:
        return {
            "buckets": {
                bucket.value: [item.to_dict() for item in self.buckets[bucket]]
                for bucket in ContextBucket
            },
            "current_objective": self.current_objective,
            "decisions": list(self.decisions),
            "modified_files": list(self.modified_files),
            "tests_executed": [dict(t) for t in self.tests_executed],
            "outstanding_tasks": list(self.outstanding_tasks),
            "discoveries": list(self.discoveries),
            "next_action": self.next_action,
            "compaction_count": self.compaction_count,
            "last_compacted_utc": self.last_compacted_utc,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ContextBundle:
        raw_buckets = data.get("buckets") or {}
        buckets = _default_buckets()
        for bucket in ContextBucket:
            raw_items = raw_buckets.get(bucket.value, [])
            buckets[bucket] = [ContextItem.from_dict(item) for item in raw_items]
        return cls(
            buckets=buckets,
            current_objective=str(data.get("current_objective", "")),
            decisions=[str(x) for x in (data.get("decisions") or [])],
            modified_files=[str(x) for x in (data.get("modified_files") or [])],
            tests_executed=[dict(x) for x in (data.get("tests_executed") or [])],
            outstanding_tasks=[str(x) for x in (data.get("outstanding_tasks") or [])],
            discoveries=[str(x) for x in (data.get("discoveries") or [])],
            next_action=str(data.get("next_action", "")),
            compaction_count=int(data.get("compaction_count", 0)),
            last_compacted_utc=data.get("last_compacted_utc"),
        )


class ContextEngineeringStore:
    """Incremental 6-bucket context store with compaction and JSON snapshot persistence."""

    def __init__(
        self,
        bundle: Optional[ContextBundle] = None,
        *,
        snapshot_path: Optional[Path | str] = None,
    ) -> None:
        self.bundle: ContextBundle = bundle if bundle is not None else ContextBundle()
        self.snapshot_path: Optional[Path] = Path(snapshot_path) if snapshot_path is not None else None

    def add_item(
        self,
        bucket: ContextBucket | str,
        content: str,
        *,
        priority: int = 1,
        pinned: bool = False,
        metadata: Optional[dict[str, Any]] = None,
        item_id: Optional[str] = None,
    ) -> ContextItem:
        resolved_bucket = bucket if isinstance(bucket, ContextBucket) else ContextBucket(str(bucket).lower())
        item = ContextItem(
            bucket=resolved_bucket,
            content=content,
            priority=priority,
            pinned=pinned,
            metadata=dict(metadata or {}),
            **({"item_id": item_id} if item_id else {}),
        )
        self.bundle.buckets[resolved_bucket].append(item)
        return item

    def update_state(
        self,
        *,
        current_objective: Optional[str] = None,
        decisions: Optional[list[str]] = None,
        modified_files: Optional[list[str]] = None,
        tests_executed: Optional[list[dict[str, Any]]] = None,
        outstanding_tasks: Optional[list[str]] = None,
        discoveries: Optional[list[str]] = None,
        next_action: Optional[str] = None,
    ) -> ContextBundle:
        if current_objective is not None:
            self.bundle.current_objective = current_objective
        if next_action is not None:
            self.bundle.next_action = next_action
        if decisions:
            self._append_unique(self.bundle.decisions, decisions)
        if modified_files:
            self._append_unique(self.bundle.modified_files, modified_files)
        if tests_executed:
            for entry in tests_executed:
                self.bundle.tests_executed.append(dict(entry))
        if outstanding_tasks:
            self._append_unique(self.bundle.outstanding_tasks, outstanding_tasks)
        if discoveries:
            self._append_unique(self.bundle.discoveries, discoveries)
        return self.bundle

    def record_decision(self, decision: str) -> None:
        self._append_unique(self.bundle.decisions, [decision])

    def record_modified_file(self, file_path: str) -> None:
        self._append_unique(self.bundle.modified_files, [file_path])

    def record_test_result(
        self,
        name: str,
        *,
        passed: bool,
        summary: str = "",
    ) -> None:
        self.bundle.tests_executed.append(
            {
                "name": name,
                "passed": bool(passed),
                "summary": summary,
                "timestamp_utc": _utc_now_iso(),
            }
        )

    def record_discovery(self, discovery: str) -> None:
        self._append_unique(self.bundle.discoveries, [discovery])

    def add_outstanding_task(self, task: str) -> None:
        self._append_unique(self.bundle.outstanding_tasks, [task])

    def complete_outstanding_task(self, task: str) -> bool:
        if task in self.bundle.outstanding_tasks:
            self.bundle.outstanding_tasks.remove(task)
            return True
        return False

    def compact_and_reconstruct(self, max_tokens: int) -> ContextBundle:
        """Compact bucket items to fit within max_tokens while preserving critical state."""
        budget = max(0, int(max_tokens))

        # Evict lowest-priority, oldest, unpinned items in bucket eviction order.
        for bucket in _BUCKET_EVICTION_ORDER:
            if self.bundle.total_estimated_tokens() <= budget:
                break
            items = self.bundle.buckets[bucket]
            # Sort indices of unpinned items by (priority ascending, original index ascending).
            evict_order = sorted(
                (idx for idx, item in enumerate(items) if not item.pinned),
                key=lambda idx: (items[idx].priority, idx),
            )
            removed_indices: set[int] = set()
            running_tokens = self.bundle.total_estimated_tokens()
            for idx in evict_order:
                if running_tokens <= budget:
                    break
                running_tokens -= items[idx].estimated_tokens
                removed_indices.add(idx)
            if removed_indices:
                self.bundle.buckets[bucket] = [
                    item for idx, item in enumerate(items) if idx not in removed_indices
                ]

        self.bundle.compaction_count += 1
        self.bundle.last_compacted_utc = _utc_now_iso()
        return self.bundle

    def reconstruct_prompt_context(self) -> str:
        """Render preserved critical state and remaining bucket items for prompt injection."""
        sections: list[str] = []
        critical = self.bundle.critical_state_text()
        if critical:
            sections.append("[CRITICAL_STATE]\n" + critical)
        for bucket in ContextBucket:
            items = self.bundle.buckets[bucket]
            if items:
                rendered = "\n".join(f"- {item.content}" for item in items)
                sections.append(f"[{bucket.value.upper()}]\n{rendered}")
        return "\n\n".join(sections)

    def save_snapshot(self, path: Optional[Path | str] = None) -> Path:
        target = Path(path) if path is not None else self.snapshot_path
        if target is None:
            raise ValueError("No snapshot path provided.")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.bundle.to_dict(), indent=2, ensure_ascii=False)
        target.write_text(payload, encoding="utf-8")
        return target

    def load_snapshot(self, path: Optional[Path | str] = None) -> ContextBundle:
        target = Path(path) if path is not None else self.snapshot_path
        if target is None:
            raise ValueError("No snapshot path provided.")
        raw = json.loads(target.read_text(encoding="utf-8"))
        self.bundle = ContextBundle.from_dict(raw)
        return self.bundle

    @classmethod
    def from_snapshot(cls, path: Path | str) -> ContextEngineeringStore:
        store = cls(snapshot_path=path)
        store.load_snapshot(path)
        return store

    @staticmethod
    def _append_unique(target: list[str], values: list[str]) -> None:
        for val in values:
            if val and val not in target:
                target.append(val)
