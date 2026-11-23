"""M9 + Phase 3: Local-first adaptive model router with egress policy and load ceiling."""

from __future__ import annotations

import copy
import threading
import uuid
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Optional, Sequence


class EgressPolicy(str, Enum):
    LOCAL_ONLY = "local_only"
    ALLOWLISTED_CLOUD = "allowlisted_cloud"


class ModelTier(str, Enum):
    SMALL = "small"
    CODING = "coding"
    REASONING = "reasoning"
    VISION = "vision"
    VERIFIER = "verifier"


VALID_TIERS = frozenset(t.value for t in ModelTier)

_WORKLOAD_TIER_PREFERENCES: dict[str, tuple[str, ...]] = {
    "small": ("small", "coding", "reasoning"),
    "fast": ("small", "coding", "reasoning"),
    "chat": ("small", "reasoning", "coding"),
    "triage": ("small", "verifier", "reasoning"),
    "general": ("small", "reasoning", "coding"),
    "coding": ("coding", "reasoning", "small"),
    "code": ("coding", "reasoning", "small"),
    "refactor": ("coding", "reasoning", "small"),
    "debug": ("coding", "reasoning", "small"),
    "reasoning": ("reasoning", "coding", "small"),
    "planning": ("reasoning", "coding", "small"),
    "analysis": ("reasoning", "coding", "small"),
    "complex": ("reasoning", "coding", "small"),
    "vision": ("vision",),
    "image": ("vision",),
    "ocr": ("vision",),
    "ui": ("vision",),
    "verifier": ("verifier", "reasoning", "small"),
    "verify": ("verifier", "reasoning", "small"),
    "audit": ("verifier", "reasoning", "small"),
    "check": ("verifier", "reasoning", "small"),
}


def _normalize_egress(egress: str | EgressPolicy) -> tuple[str, bool]:
    raw = egress.value if isinstance(egress, EgressPolicy) else str(egress).strip().lower()
    if raw in {"local", "local_only", "on_device"}:
        return EgressPolicy.LOCAL_ONLY.value, True
    if raw in {"cloud", "remote", "allowlisted_cloud"}:
        return EgressPolicy.ALLOWLISTED_CLOUD.value, False
    raise ValueError(f"Unsupported egress value: {egress!r}")


@dataclass(frozen=True)
class ResourceBudget:
    max_concurrent_models: int = 1
    max_memory_mb: int = 2048


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    is_local: bool
    estimated_memory_mb: int
    role: str = "general"


@dataclass(frozen=True)
class ModelProfile:
    name: str
    tier: str
    memory_mb: int
    egress: str = EgressPolicy.LOCAL_ONLY.value
    avg_latency_ms: float = 100.0
    reliability_score: float = 0.9
    max_context_tokens: int = 32768
    supports_vision: Optional[bool] = None

    def __post_init__(self) -> None:
        tier_val = self.tier.value if isinstance(self.tier, ModelTier) else str(self.tier).strip().lower()
        if tier_val not in VALID_TIERS:
            raise ValueError(f"Invalid model tier {self.tier!r}; expected one of {sorted(VALID_TIERS)}.")
        object.__setattr__(self, "tier", tier_val)

        norm_egress, _ = _normalize_egress(self.egress)
        object.__setattr__(self, "egress", norm_egress)

        if self.memory_mb < 0:
            raise ValueError("memory_mb must be non-negative.")
        if self.avg_latency_ms < 0:
            raise ValueError("avg_latency_ms must be non-negative.")
        if not (0.0 <= float(self.reliability_score) <= 1.0):
            raise ValueError("reliability_score must be between 0.0 and 1.0.")
        if self.supports_vision is None:
            object.__setattr__(self, "supports_vision", tier_val == ModelTier.VISION.value)

    @property
    def is_local(self) -> bool:
        _, local = _normalize_egress(self.egress)
        return local

    def to_spec(self) -> ModelSpec:
        return ModelSpec(
            model_id=self.name,
            is_local=self.is_local,
            estimated_memory_mb=self.memory_mb,
            role=self.tier,
        )


@dataclass(frozen=True)
class RoutingDecision:
    model_name: str
    tier: str
    workload_kind: str
    egress: str
    is_local: bool
    estimated_memory_mb: int
    reason: str
    task_state: dict[str, Any]
    grants_tool_authority: bool = False
    switched_from: Optional[str] = None

    def __post_init__(self) -> None:
        if self.grants_tool_authority:
            raise ValueError("RoutingDecision must never grant tool authority.")


@dataclass(frozen=True)
class ModelLease:
    lease_id: str
    model_id: str
    is_local: bool
    estimated_memory_mb: int


def _default_profiles() -> tuple[ModelProfile, ...]:
    return (
        ModelProfile(
            name="qwen-local-small",
            tier="small",
            memory_mb=512,
            egress=EgressPolicy.LOCAL_ONLY.value,
            avg_latency_ms=45.0,
            reliability_score=0.86,
            max_context_tokens=16384,
        ),
        ModelProfile(
            name="qwen-local-coder",
            tier="coding",
            memory_mb=1024,
            egress=EgressPolicy.LOCAL_ONLY.value,
            avg_latency_ms=110.0,
            reliability_score=0.92,
            max_context_tokens=32768,
        ),
        ModelProfile(
            name="qwen-local-reasoning",
            tier="reasoning",
            memory_mb=1536,
            egress=EgressPolicy.LOCAL_ONLY.value,
            avg_latency_ms=180.0,
            reliability_score=0.94,
            max_context_tokens=32768,
        ),
        ModelProfile(
            name="qwen-local-vision",
            tier="vision",
            memory_mb=1536,
            egress=EgressPolicy.LOCAL_ONLY.value,
            avg_latency_ms=160.0,
            reliability_score=0.90,
            max_context_tokens=16384,
            supports_vision=True,
        ),
        ModelProfile(
            name="qwen-local-verifier",
            tier="verifier",
            memory_mb=768,
            egress=EgressPolicy.LOCAL_ONLY.value,
            avg_latency_ms=75.0,
            reliability_score=0.95,
            max_context_tokens=16384,
        ),
        ModelProfile(
            name="cloud-frontier-reasoning",
            tier="reasoning",
            memory_mb=0,
            egress=EgressPolicy.ALLOWLISTED_CLOUD.value,
            avg_latency_ms=260.0,
            reliability_score=0.98,
            max_context_tokens=131072,
        ),
    )


class ModelRouter:
    """Routes tasks local-first while enforcing egress policy and load ceilings."""

    def __init__(
        self,
        *,
        egress_policy: EgressPolicy = EgressPolicy.LOCAL_ONLY,
        budget: Optional[ResourceBudget] = None,
        profiles: Optional[Sequence[ModelProfile]] = None,
    ) -> None:
        self._egress_policy = egress_policy
        self._budget = budget or ResourceBudget()
        self._lock = threading.RLock()
        self._active_leases: dict[str, ModelLease] = {}
        self._profiles: list[ModelProfile] = (
            list(profiles) if profiles is not None else list(_default_profiles())
        )

    @property
    def active_lease_count(self) -> int:
        with self._lock:
            return len(self._active_leases)

    @property
    def profiles(self) -> tuple[ModelProfile, ...]:
        with self._lock:
            return tuple(self._profiles)

    def register_profile(self, profile: ModelProfile) -> None:
        with self._lock:
            self._profiles = [p for p in self._profiles if p.name != profile.name]
            self._profiles.append(profile)

    def _is_egress_allowed(self, profile: ModelProfile, *, contains_private_data: bool) -> bool:
        if profile.is_local:
            return True
        if self._egress_policy == EgressPolicy.LOCAL_ONLY:
            return False
        return not contains_private_data

    def route_workload(
        self,
        workload_kind: str,
        *,
        context_tokens: int = 0,
        requires_vision: bool = False,
        prefer_low_latency: bool = False,
        task_state: Optional[Mapping[str, Any]] = None,
        contains_private_data: bool = False,
    ) -> RoutingDecision:
        """Select the best eligible model within EgressPolicy and ResourceBudget.

        Preserves task_state metadata across model switches and never grants tool authority.
        """
        kind = str(workload_kind or "general").strip().lower()
        preferred_tiers = _WORKLOAD_TIER_PREFERENCES.get(kind, ("small", "reasoning", "coding"))
        if requires_vision:
            preferred_tiers = ("vision",)

        with self._lock:
            used_mb = sum(lease.estimated_memory_mb for lease in self._active_leases.values())
            available_mb = max(0, self._budget.max_memory_mb - used_mb)
            candidates = list(self._profiles)

        eligible: list[ModelProfile] = []
        for profile in candidates:
            if not self._is_egress_allowed(profile, contains_private_data=contains_private_data):
                continue
            if profile.memory_mb > available_mb:
                continue
            if context_tokens > 0 and profile.max_context_tokens < context_tokens:
                continue
            if requires_vision and not (profile.supports_vision or profile.tier == ModelTier.VISION.value):
                continue
            eligible.append(profile)

        if not eligible:
            raise RuntimeError(
                f"No eligible model for workload {workload_kind!r} under egress={self._egress_policy.value} "
                f"and available_memory_mb={available_mb}."
            )

        def _score(profile: ModelProfile) -> tuple[float, float, float, float]:
            if profile.tier in preferred_tiers:
                tier_rank = float(len(preferred_tiers) - preferred_tiers.index(profile.tier))
            else:
                tier_rank = 0.0

            if prefer_low_latency:
                # Prioritize low latency while still respecting tier match and reliability.
                latency_score = -profile.avg_latency_ms
                reliability = profile.reliability_score
                local_bonus = 1.0 if profile.is_local else 0.0
                return (1.0 if tier_rank > 0 else 0.0, latency_score, tier_rank + reliability, local_bonus)

            local_bonus = 0.05 if profile.is_local else 0.0
            return (tier_rank, profile.reliability_score + local_bonus, -profile.avg_latency_ms, -float(profile.memory_mb))

        chosen = max(eligible, key=_score)

        preserved_state: dict[str, Any] = copy.deepcopy(dict(task_state)) if task_state is not None else {}
        previous_model = preserved_state.get("active_model")
        switched_from = (
            str(previous_model)
            if previous_model is not None and str(previous_model) != chosen.name
            else None
        )
        if switched_from is not None:
            history = list(preserved_state.get("model_history", []))
            if not history or history[-1] != switched_from:
                history.append(switched_from)
            history.append(chosen.name)
            preserved_state["model_history"] = history

        preserved_state["active_model"] = chosen.name
        preserved_state["active_tier"] = chosen.tier

        reason = (
            f"Selected {chosen.name} (tier={chosen.tier}, egress={chosen.egress}, "
            f"memory_mb={chosen.memory_mb}) for workload={kind}"
        )
        return RoutingDecision(
            model_name=chosen.name,
            tier=chosen.tier,
            workload_kind=kind,
            egress=chosen.egress,
            is_local=chosen.is_local,
            estimated_memory_mb=chosen.memory_mb,
            reason=reason,
            task_state=preserved_state,
            grants_tool_authority=False,
            switched_from=switched_from,
        )

    def acquire_lease(
        self,
        spec: ModelSpec,
        *,
        contains_private_data: bool = True,
    ) -> ModelLease:
        if not spec.is_local:
            if self._egress_policy == EgressPolicy.LOCAL_ONLY or contains_private_data:
                raise PermissionError(
                    f"Egress policy ({self._egress_policy.value}) blocks remote model {spec.model_id!r}."
                )
        with self._lock:
            if len(self._active_leases) >= self._budget.max_concurrent_models:
                raise RuntimeError(
                    f"Concurrent model load ceiling ({self._budget.max_concurrent_models}) reached."
                )
            used_mb = sum(l.estimated_memory_mb for l in self._active_leases.values())
            if used_mb + spec.estimated_memory_mb > self._budget.max_memory_mb:
                raise RuntimeError(
                    f"Memory budget ({self._budget.max_memory_mb} MB) exceeded by {spec.model_id!r}."
                )
            lease = ModelLease(
                lease_id=f"lease-{uuid.uuid4().hex[:10]}",
                model_id=spec.model_id,
                is_local=spec.is_local,
                estimated_memory_mb=spec.estimated_memory_mb,
            )
            self._active_leases[lease.lease_id] = lease
            return lease

    def release_lease(self, lease_id: str) -> bool:
        with self._lock:
            return self._active_leases.pop(lease_id, None) is not None
