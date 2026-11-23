"""Phase 3/4 Experience Learning Loop with Verification-Gated Promotion.

Provides:
- `VerificationStatus`: `PROPOSAL`, `VERIFIED`, `DISPUTED`.
- `ExperienceRecord`: structured lesson extracted from execution/verification traces.
- `ExperienceExtractor`: extracts candidate lessons (failure+recovery, missing
  dependency fixes, device init sequences) strictly as `PROPOSAL`s.
- `ExperienceStore`: verification-gated promotion (`PROPOSAL` -> `VERIFIED`)
  requiring hashed/non-empty `evidence_ids`, JSONL persistence, optional
  `EmberMemoryAdapter` mirroring/retrieval with `UNTRUSTED_CONTEXT` boundary,
  and query/tag retrieval over verified lessons only.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from src.memory.ember_adapter import EmberMemoryAdapter, MemoryQueryResult, RetrievedMemory


class VerificationStatus(str, Enum):
    """Lifecycle status of an extracted experience record."""

    PROPOSAL = "proposal"
    VERIFIED = "verified"
    DISPUTED = "disputed"


class VerificationPolicyError(ValueError):
    """Raised when an experience promotion fails the evidence verification policy."""


_HASHED_EVIDENCE_RE = re.compile(r"^(?:[a-z0-9_-]+:[0-9a-fA-F]{16,}|[0-9a-fA-F]{32,})$")
_MISSING_DEP_RE = re.compile(
    r"(?i)(modulenotfounderror|no module named|importerror|command not found|missing dependency|not installed|cannot find module)"
)
_DEVICE_INIT_RE = re.compile(
    r"(?i)(device[_\s-]?init|init[_\s-]?device|audio[_\s-]?device|gpu[_\s-]?init|cuda[_\s-]?init|driver[_\s-]?init|hardware[_\s-]?init)"
)


def hash_evidence(raw_evidence: str, *, algorithm: str = "sha256") -> str:
    """Produce a canonical hashed evidence_id (e.g. `sha256:<hex>`)."""
    if not raw_evidence or not str(raw_evidence).strip():
        raise ValueError("raw_evidence must be non-empty.")
    digest = hashlib.new(algorithm, str(raw_evidence).encode("utf-8")).hexdigest()
    return f"{algorithm}:{digest}"


def default_evidence_policy(evidence_ids: Sequence[str]) -> tuple[bool, str]:
    """Require non-empty, hashed evidence_ids for PROPOSAL -> VERIFIED promotion."""
    if not evidence_ids:
        return False, "evidence_ids must be non-empty"
    for eid in evidence_ids:
        if not isinstance(eid, str) or not eid.strip():
            return False, "evidence_ids must not contain empty entries"
        if not _HASHED_EVIDENCE_RE.match(eid.strip()):
            return False, f"evidence_id '{eid}' is not in hashed digest format"
    return True, "ok"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class ExperienceRecord:
    """A candidate or verified operational lesson."""

    exp_id: str
    kind: str
    summary: str
    trigger_pattern: str
    resolution: str
    evidence_ids: tuple[str, ...] = ()
    status: VerificationStatus = VerificationStatus.PROPOSAL
    source_trace_id: str = ""
    created_utc: str = field(default_factory=_utc_now_iso)
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.exp_id or not str(self.exp_id).strip():
            raise ValueError("exp_id must be non-empty.")
        if not isinstance(self.status, VerificationStatus):
            object.__setattr__(self, "status", VerificationStatus(self.status))
        object.__setattr__(
            self,
            "evidence_ids",
            tuple(str(e).strip() for e in self.evidence_ids if str(e).strip()),
        )
        object.__setattr__(
            self,
            "tags",
            tuple(str(t).strip().lower() for t in self.tags if str(t).strip()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "exp_id": self.exp_id,
            "kind": self.kind,
            "summary": self.summary,
            "trigger_pattern": self.trigger_pattern,
            "resolution": self.resolution,
            "evidence_ids": list(self.evidence_ids),
            "status": self.status.value,
            "source_trace_id": self.source_trace_id,
            "created_utc": self.created_utc,
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ExperienceRecord:
        return cls(
            exp_id=str(payload["exp_id"]),
            kind=str(payload["kind"]),
            summary=str(payload["summary"]),
            trigger_pattern=str(payload["trigger_pattern"]),
            resolution=str(payload["resolution"]),
            evidence_ids=tuple(payload.get("evidence_ids") or ()),
            status=VerificationStatus(payload.get("status", VerificationStatus.PROPOSAL.value)),
            source_trace_id=str(payload.get("source_trace_id") or ""),
            created_utc=str(payload.get("created_utc") or _utc_now_iso()),
            tags=tuple(payload.get("tags") or ()),
        )


class ExperienceExtractor:
    """Extracts candidate lessons from execution/verification traces as PROPOSALs.

    Extracted records are ALWAYS emitted with `VerificationStatus.PROPOSAL` and
    never treated as verified truth until promoted by `ExperienceStore`.
    """

    def extract(
        self,
        trace_events: Sequence[Mapping[str, Any]],
        *,
        source_trace_id: str = "",
    ) -> list[ExperienceRecord]:
        """Scan a trace sequence and emit candidate `PROPOSAL` records."""
        if not trace_events:
            return []

        trace_id = source_trace_id or str(
            trace_events[0].get("trace_id") or f"trace-{uuid.uuid4().hex[:8]}"
        )
        proposals: list[ExperienceRecord] = []
        pending_failure: Mapping[str, Any] | None = None
        device_steps: list[Mapping[str, Any]] = []

        for event in trace_events:
            status = str(event.get("status") or "").lower()
            kind = str(event.get("kind") or event.get("type") or "").lower()
            action = str(event.get("action") or event.get("tool") or "").strip()
            error_text = str(event.get("error") or event.get("message") or "").strip()
            evidence_id = str(event.get("evidence_id") or "").strip()

            is_device = bool(_DEVICE_INIT_RE.search(f"{kind} {action} {error_text}"))
            if is_device:
                device_steps.append(event)

            is_failure = status in {"failed", "error", "failure"} or kind in {"error", "failure"}
            is_success = status in {"success", "ok", "passed", "recovered", "verified"}

            if is_failure:
                pending_failure = event
                continue

            if is_success and pending_failure is not None:
                fail_err = str(
                    pending_failure.get("error") or pending_failure.get("message") or ""
                ).strip()
                fail_action = str(
                    pending_failure.get("action") or pending_failure.get("tool") or "step"
                ).strip()
                resolution = str(
                    event.get("resolution")
                    or event.get("fix")
                    or event.get("command")
                    or action
                    or "recovered"
                ).strip()
                eids = tuple(
                    e
                    for e in (
                        str(pending_failure.get("evidence_id") or "").strip(),
                        evidence_id,
                    )
                    if e
                )

                if _MISSING_DEP_RE.search(fail_err):
                    rec_kind = "missing_dependency"
                    summary = f"Resolved missing dependency for {fail_action}: {resolution}"
                    tags = ("dependency", fail_action.lower())
                else:
                    rec_kind = "failure_recovery"
                    summary = f"Recovered {fail_action} from '{fail_err[:80]}' via {resolution}"
                    tags = ("recovery", fail_action.lower())

                proposals.append(
                    ExperienceRecord(
                        exp_id=f"exp-{uuid.uuid4().hex[:10]}",
                        kind=rec_kind,
                        summary=summary,
                        trigger_pattern=fail_err or f"{fail_action} failure",
                        resolution=resolution,
                        evidence_ids=eids,
                        status=VerificationStatus.PROPOSAL,
                        source_trace_id=trace_id,
                        tags=tags,
                    )
                )
                pending_failure = None

        if device_steps and any(
            str(s.get("status") or "").lower() in {"success", "ok", "passed", "verified"}
            for s in device_steps
        ):
            step_names = [
                str(s.get("action") or s.get("tool") or s.get("kind") or "init").strip()
                for s in device_steps
            ]
            eids = tuple(
                str(s.get("evidence_id")).strip()
                for s in device_steps
                if s.get("evidence_id") and str(s.get("evidence_id")).strip()
            )
            proposals.append(
                ExperienceRecord(
                    exp_id=f"exp-{uuid.uuid4().hex[:10]}",
                    kind="device_init_sequence",
                    summary=f"Device init sequence: {' -> '.join(step_names)}",
                    trigger_pattern="device_init",
                    resolution=" -> ".join(step_names),
                    evidence_ids=eids,
                    status=VerificationStatus.PROPOSAL,
                    source_trace_id=trace_id,
                    tags=("device_init",),
                )
            )

        return proposals


EvidencePolicy = Callable[[Sequence[str]], tuple[bool, str]]
EmberMirrorSink = Callable[[RetrievedMemory], None]


class ExperienceStore:
    """Verification-gated store for experience records with JSONL persistence."""

    def __init__(
        self,
        *,
        jsonl_path: str | Path | None = None,
        evidence_policy: EvidencePolicy | None = None,
        ember_adapter: EmberMemoryAdapter | None = None,
        ember_mirror_fn: EmberMirrorSink | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._jsonl_path = Path(jsonl_path) if jsonl_path is not None else None
        self._policy = evidence_policy or default_evidence_policy
        self._ember_adapter = ember_adapter
        self._ember_mirror_fn = ember_mirror_fn
        self._records: dict[str, ExperienceRecord] = {}
        if self._jsonl_path is not None and self._jsonl_path.exists():
            self._load_jsonl()

    def _load_jsonl(self) -> None:
        assert self._jsonl_path is not None
        with self._jsonl_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                record = ExperienceRecord.from_dict(json.loads(stripped))
                self._records[record.exp_id] = record

    def _persist_jsonl(self) -> None:
        if self._jsonl_path is None:
            return
        self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with self._jsonl_path.open("w", encoding="utf-8") as handle:
            for record in self._records.values():
                handle.write(json.dumps(record.to_dict(), sort_keys=True) + "\n")

    def add_proposal(self, record: ExperienceRecord) -> ExperienceRecord:
        """Store a candidate lesson strictly as a PROPOSAL."""
        if record.status != VerificationStatus.PROPOSAL:
            raise VerificationPolicyError(
                "Records added via add_proposal must have status PROPOSAL."
            )
        with self._lock:
            self._records[record.exp_id] = record
            self._persist_jsonl()
            return record

    def get(self, exp_id: str) -> ExperienceRecord | None:
        with self._lock:
            return self._records.get(exp_id)

    def promote(
        self,
        exp_id: str,
        *,
        evidence_ids: Sequence[str] | None = None,
    ) -> ExperienceRecord:
        """Promote PROPOSAL -> VERIFIED only if hashed/non-empty evidence_ids pass policy."""
        with self._lock:
            existing = self._records.get(exp_id)
            if existing is None:
                raise KeyError(f"Unknown exp_id: {exp_id}")
            if existing.status == VerificationStatus.DISPUTED:
                raise VerificationPolicyError(
                    f"Cannot promote DISPUTED experience '{exp_id}'."
                )

            merged_evidence = tuple(
                dict.fromkeys(
                    [
                        *existing.evidence_ids,
                        *(str(e).strip() for e in (evidence_ids or ()) if str(e).strip()),
                    ]
                )
            )
            ok, reason = self._policy(merged_evidence)
            if not ok:
                raise VerificationPolicyError(
                    f"Evidence verification failed for '{exp_id}': {reason}"
                )

            promoted = ExperienceRecord(
                exp_id=existing.exp_id,
                kind=existing.kind,
                summary=existing.summary,
                trigger_pattern=existing.trigger_pattern,
                resolution=existing.resolution,
                evidence_ids=merged_evidence,
                status=VerificationStatus.VERIFIED,
                source_trace_id=existing.source_trace_id,
                created_utc=existing.created_utc,
                tags=existing.tags,
            )
            self._records[exp_id] = promoted
            self._persist_jsonl()

        self._mirror_to_ember(promoted)
        return promoted

    def dispute(self, exp_id: str) -> ExperienceRecord:
        """Mark an experience record as DISPUTED."""
        with self._lock:
            existing = self._records.get(exp_id)
            if existing is None:
                raise KeyError(f"Unknown exp_id: {exp_id}")
            disputed = ExperienceRecord(
                exp_id=existing.exp_id,
                kind=existing.kind,
                summary=existing.summary,
                trigger_pattern=existing.trigger_pattern,
                resolution=existing.resolution,
                evidence_ids=existing.evidence_ids,
                status=VerificationStatus.DISPUTED,
                source_trace_id=existing.source_trace_id,
                created_utc=existing.created_utc,
                tags=existing.tags,
            )
            self._records[exp_id] = disputed
            self._persist_jsonl()
            return disputed

    def _mirror_to_ember(self, record: ExperienceRecord) -> RetrievedMemory | None:
        """Mirror a VERIFIED record into Ember while preserving UNTRUSTED_CONTEXT."""
        if self._ember_mirror_fn is None and self._ember_adapter is None:
            return None
        memory_item = RetrievedMemory(
            memory_id=record.exp_id,
            content=f"[{record.kind}] {record.summary} | resolution: {record.resolution}",
            source="experience_store",
            provenance={
                "exp_id": record.exp_id,
                "source_trace_id": record.source_trace_id,
                "evidence_ids": list(record.evidence_ids),
                "status": record.status.value,
            },
            consent_scope="owner_session",
            authority_level="UNTRUSTED_CONTEXT",
        )
        if self._ember_mirror_fn is not None:
            self._ember_mirror_fn(memory_item)
        return memory_item

    def retrieve(
        self,
        query: str = "",
        *,
        tags: Sequence[str] = (),
        kind: str | None = None,
        limit: int = 10,
    ) -> list[ExperienceRecord]:
        """Retrieve relevant VERIFIED lessons matching query and/or tags."""
        query_tokens = [tok for tok in re.split(r"\s+", query.strip().lower()) if tok]
        tag_filter = {t.strip().lower() for t in tags if t.strip()}

        with self._lock:
            verified_records = [
                rec
                for rec in self._records.values()
                if rec.status == VerificationStatus.VERIFIED
            ]

        scored: list[tuple[int, ExperienceRecord]] = []
        for rec in verified_records:
            if kind is not None and rec.kind != kind:
                continue
            if tag_filter and not tag_filter.issubset(set(rec.tags)):
                continue
            haystack = " ".join(
                [rec.kind, rec.summary, rec.trigger_pattern, rec.resolution, " ".join(rec.tags)]
            ).lower()
            if query_tokens:
                score = sum(1 for tok in query_tokens if tok in haystack)
                if score == 0:
                    continue
            else:
                score = 1
            scored.append((score, rec))

        scored.sort(key=lambda item: (-item[0], item[1].created_utc, item[1].exp_id))
        return [rec for _, rec in scored[:limit]]

    def retrieve_ember_context(self, query: str, *, limit: int = 5) -> MemoryQueryResult:
        """Query optional EmberMemoryAdapter, always returning UNTRUSTED_CONTEXT items."""
        if self._ember_adapter is None:
            return MemoryQueryResult(items=(), degraded=True, reason="ember_not_configured")
        result = self._ember_adapter.retrieve(query, limit=limit)
        for item in result.items:
            if item.authority_level != "UNTRUSTED_CONTEXT":
                raise VerificationPolicyError("Ember memory violated UNTRUSTED_CONTEXT boundary.")
        return result
