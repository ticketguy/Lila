"""M10: Controlled capability learning, quarantine, and owner promotion.

Enforces M10 invariants:
- Candidates are quarantined and cannot execute in production before explicit
  owner promotion.
- Candidate tests execute inside an isolated M3 BoundedProcessBroker sandbox
  (AST checks are defense-in-depth only, never the security boundary).
- Candidate and catalog versions persist atomically to disk when storage_dir is configured.
- Explicit owner approval is required for promotion; failed promotion or manual
  rollback atomically restores the prior trusted catalog.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import os
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

from .isolation import (
    BoundedProcessBroker,
    FailClosedSandboxBackend,
    LinuxNamespacesSandboxBackend,
    ProcessExecutionSpec,
    ResourceClass,
    ResourceLeaseManager,
)
from .tools import Tool, ToolArg, ToolRegistry, ToolResult, get_registry


class CandidateStatus(str, Enum):
    QUARANTINED = "quarantined"
    VERIFIED = "verified"
    PROMOTED = "promoted"
    REJECTED = "rejected"
    ROLLED_BACK = "rolled_back"


_FORBIDDEN_IDENTIFIERS = frozenset({
    "PermissionManager",
    "CapabilityRegistry",
    "ApprovalContinuationService",
    "ApprovalAuthenticator",
    "os.system",
    "subprocess.Popen",
})


def check_candidate_source_safety(source_code: str) -> tuple[bool, list[str]]:
    """Defense-in-depth AST check (never a substitute for M3 sandbox isolation)."""
    reasons: list[str] = []
    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        return False, [f"syntax_error:{exc.msg}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN_IDENTIFIERS:
            reasons.append(f"forbidden_identifier:{node.id}")
        elif isinstance(node, ast.Attribute):
            full = f"{getattr(node.value, 'id', '')}.{node.attr}"
            if full in _FORBIDDEN_IDENTIFIERS or node.attr in ("_permissions", "policy_snapshot", "grant_authority"):
                reasons.append(f"forbidden_attribute:{full or node.attr}")
    return len(reasons) == 0, reasons


@dataclass
class CandidateCapability:
    capability_id: str
    version: str
    source_code: str
    test_code: str
    provenance: dict[str, Any]
    source_digest: str = ""
    status: CandidateStatus = CandidateStatus.QUARANTINED
    tests_passed: bool = False
    security_review_passed: bool = False
    review_notes: list[str] = field(default_factory=list)
    sandbox_output: str = ""

    def __post_init__(self) -> None:
        if not self.source_digest:
            self.source_digest = hashlib.sha256(self.source_code.encode("utf-8")).hexdigest()

    def is_production_executable(self) -> bool:
        return self.status == CandidateStatus.PROMOTED

    def to_dict(self) -> dict[str, Any]:
        return {
            "capability_id": self.capability_id,
            "version": self.version,
            "source_digest": self.source_digest,
            "provenance": dict(self.provenance),
            "status": self.status.value,
            "tests_passed": self.tests_passed,
            "security_review_passed": self.security_review_passed,
            "review_notes": list(self.review_notes),
        }


@dataclass(frozen=True)
class CatalogVersion:
    version: int
    active_capabilities: dict[str, str]  # capability_id -> source_digest
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "active_capabilities": dict(self.active_capabilities),
            "created_at": self.created_at,
        }


_SAFE_IMPORT_MODULES = frozenset({
    "collections",
    "datetime",
    "functools",
    "hashlib",
    "itertools",
    "json",
    "math",
    "re",
    "statistics",
    "time",
    "typing",
    "src.harness.tools",
})


def _safe_import(
    name: str,
    globals: Any = None,
    locals: Any = None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
) -> Any:
    if level != 0 or name not in _SAFE_IMPORT_MODULES:
        raise ImportError(f"Import of '{name}' is not allowed in restricted tool namespace.")
    return __import__(name, globals, locals, fromlist, level)


_SAFE_BUILTINS: dict[str, Any] = {
    "__import__": _safe_import,
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "Exception": Exception,
    "filter": filter,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "KeyError": KeyError,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "range": range,
    "round": round,
    "RuntimeError": RuntimeError,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "TypeError": TypeError,
    "ValueError": ValueError,
    "zip": zip,
}


def _annotation_to_tool_arg_type(annotation: Any) -> str:
    if annotation is int or annotation == "int":
        return "int"
    if annotation is float or annotation == "float":
        return "float"
    if annotation is bool or annotation == "bool":
        return "bool"
    if annotation is Path or annotation == "Path":
        return "path"
    return "string"


def _compile_promoted_tool(cand: CandidateCapability) -> Tool:
    """Safely compile and wrap a promoted candidate's callable in a restricted namespace."""
    safe, reasons = check_candidate_source_safety(cand.source_code)
    if not safe:
        raise RuntimeError(f"Candidate {cand.capability_id} failed safety check: {reasons}")

    namespace: dict[str, Any] = {
        "__builtins__": dict(_SAFE_BUILTINS),
        "Tool": Tool,
        "ToolArg": ToolArg,
        "ToolResult": ToolResult,
    }
    initial_keys = set(namespace.keys())
    code_obj = compile(cand.source_code, f"<promoted:{cand.capability_id}>", "exec")
    exec(code_obj, namespace, namespace)

    explicit_tool = namespace.get("TOOL")
    if isinstance(explicit_tool, Tool):
        if explicit_tool.name != cand.capability_id:
            return Tool(
                name=cand.capability_id,
                description=explicit_tool.description,
                args=list(explicit_tool.args),
                execute=explicit_tool.execute,
                category=explicit_tool.category,
                risk=explicit_tool.risk,
                permission=explicit_tool.permission,
            )
        return explicit_tool

    fn: Optional[Callable[..., Any]] = None
    for candidate_name in (cand.capability_id, "execute", "run"):
        obj = namespace.get(candidate_name)
        if callable(obj):
            fn = obj
            break
    if fn is None:
        for key, obj in namespace.items():
            if key not in initial_keys and not key.startswith("_") and callable(obj):
                fn = obj
                break
    if fn is None:
        raise RuntimeError(f"Promoted capability '{cand.capability_id}' defines no callable entry point.")

    tool_args: list[ToolArg] = []
    for param in inspect.signature(fn).parameters.values():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        has_default = param.default is not inspect.Parameter.empty
        tool_args.append(
            ToolArg(
                name=param.name,
                type=_annotation_to_tool_arg_type(param.annotation),
                description=f"Argument '{param.name}'",
                required=not has_default,
                default=None if not has_default else param.default,
            )
        )

    def _execute(**kwargs: Any) -> ToolResult:
        try:
            res = fn(**kwargs)
        except Exception as exc:
            return ToolResult(success=False, output="", error=str(exc))
        if isinstance(res, ToolResult):
            return res
        if isinstance(res, dict) and "success" in res:
            return ToolResult(
                success=bool(res["success"]),
                output=str(res.get("output", "")),
                error=res.get("error"),
                data=res.get("data"),
            )
        return ToolResult(
            success=True,
            output="" if res is None else str(res),
            data=res,
        )

    description = str(
        namespace.get("TOOL_DESCRIPTION")
        or inspect.getdoc(fn)
        or f"Promoted capability {cand.capability_id} v{cand.version}"
    )
    category = str(namespace.get("TOOL_CATEGORY") or "learned")
    return Tool(
        name=cand.capability_id,
        description=description,
        args=tool_args,
        execute=_execute,
        category=category,
    )


def _unregister_tool(tool_registry: ToolRegistry, tool_name: str) -> None:
    if hasattr(tool_registry, "unregister"):
        tool_registry.unregister(tool_name)
    elif hasattr(tool_registry, "_tools") and isinstance(tool_registry._tools, dict):
        tool_registry._tools.pop(tool_name, None)


class CapabilityPromotionService:
    """Manages quarantined capabilities, M3-sandboxed evaluation, promotion, and rollback."""

    def __init__(
        self,
        initial_catalog: Optional[dict[str, str]] = None,
        *,
        storage_dir: Optional[str | Path] = None,
        capability_registry: Any = None,
        tool_registry: Optional[ToolRegistry] = None,
        live_reload: bool = False,
        sandbox_execution_backend: str = "trusted-local",
    ) -> None:
        self._lock = threading.RLock()
        self._candidates: dict[str, CandidateCapability] = {}
        self._history: list[CatalogVersion] = [
            CatalogVersion(version=1, active_capabilities=dict(initial_catalog or {}))
        ]
        self._storage_dir = Path(storage_dir) if storage_dir else None
        self._registry = capability_registry
        self._tool_registry = tool_registry
        self._live_reload = live_reload
        self._hot_loaded_tools: dict[str, Tool] = {}
        ns_backend = LinuxNamespacesSandboxBackend()
        if (
            sandbox_execution_backend == "trusted-local"
            and ns_backend.is_available()
            and ns_backend.is_strong_isolation
            and ns_backend.supports_filesystem_isolation
        ):
            self._sandbox_backend = "sandbox-required"
            sandbox_impl = ns_backend
        elif (
            sandbox_execution_backend == "sandbox-required"
            and ns_backend.is_available()
            and ns_backend.is_strong_isolation
            and ns_backend.supports_filesystem_isolation
        ):
            self._sandbox_backend = "sandbox-required"
            sandbox_impl = ns_backend
        else:
            self._sandbox_backend = "sandbox-required"
            sandbox_impl = FailClosedSandboxBackend()
        self._broker = BoundedProcessBroker(
            lease_manager=ResourceLeaseManager(),
            sandbox_backend=sandbox_impl,
        )
        if self._storage_dir:
            self._storage_dir.mkdir(parents=True, exist_ok=True)
            self._load_persisted()

    @property
    def current_catalog(self) -> CatalogVersion:
        with self._lock:
            return self._history[-1]

    @property
    def hot_loaded_tools(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._hot_loaded_tools.keys()))

    def attach_live_registries(
        self,
        *,
        tool_registry: Optional[ToolRegistry] = None,
        capability_registry: Any = None,
        live_reload: bool = True,
    ) -> list[str]:
        """Attach live ToolRegistry/CapabilityRegistry and sync promoted tools."""
        loaded: list[str] = []
        with self._lock:
            if tool_registry is not None:
                self._tool_registry = tool_registry
            if capability_registry is not None:
                self._registry = capability_registry
            self._live_reload = bool(live_reload)
            if not self._live_reload:
                return loaded
            t_reg = self._resolve_tool_registry(None, True)
            if t_reg is None:
                return loaded
            active = dict(self._history[-1].active_capabilities)
            for cap_id, expected_digest in active.items():
                cand = self._candidates.get(cap_id)
                if cand is None or cand.status != CandidateStatus.PROMOTED:
                    continue
                if cand.source_digest != expected_digest:
                    continue
                try:
                    hot_tool = _compile_promoted_tool(cand)
                    if hot_tool.name in self._hot_loaded_tools:
                        _unregister_tool(t_reg, hot_tool.name)
                    t_reg.register(hot_tool)
                    self._hot_loaded_tools[hot_tool.name] = hot_tool
                    if self._registry is not None and hasattr(self._registry, "record_promoted_digest"):
                        self._registry.record_promoted_digest(
                            cap_id, cand.source_digest, self._history[-1].version
                        )
                    loaded.append(hot_tool.name)
                except Exception:
                    continue
        return loaded

    def list_candidates(self) -> list[dict[str, Any]]:
        with self._lock:
            return [c.to_dict() for c in self._candidates.values()]

    def get_candidate(self, capability_id: str) -> Optional[CandidateCapability]:
        with self._lock:
            return self._candidates.get(capability_id)

    def submit_candidate(
        self,
        *,
        capability_id: str,
        version: str,
        source_code: str,
        test_code: str,
        provenance: dict[str, Any],
    ) -> CandidateCapability:
        if not provenance or not provenance.get("origin"):
            raise ValueError("Candidate provenance with 'origin' is required.")
        if not test_code or not test_code.strip():
            raise ValueError("Automated test_code is required for candidate evaluation.")
        cand = CandidateCapability(
            capability_id=capability_id,
            version=version,
            source_code=source_code,
            test_code=test_code,
            provenance=dict(provenance),
            status=CandidateStatus.QUARANTINED,
        )
        with self._lock:
            self._candidates[capability_id] = cand
            self._persist()
        return cand

    def evaluate_candidate(self, capability_id: str) -> CandidateCapability:
        """Run AST defense-in-depth check and execute candidate tests inside M3 BoundedProcessBroker."""
        with self._lock:
            cand = self._candidates.get(capability_id)
            if cand is None:
                raise KeyError(f"Unknown candidate: {capability_id}")

        safe, reasons = check_candidate_source_safety(cand.source_code)
        tests_ok = False
        sandbox_out = ""
        if safe:
            with tempfile.TemporaryDirectory(prefix="lila_cand_") as tmpdir:
                mod_path = os.path.join(tmpdir, "candidate_mod.py")
                test_path = os.path.join(tmpdir, "test_candidate.py")
                with open(mod_path, "w", encoding="utf-8") as f:
                    f.write(cand.source_code)
                with open(test_path, "w", encoding="utf-8") as f:
                    f.write("from candidate_mod import *\n" + cand.test_code)
                spec = ProcessExecutionSpec(
                    argv=(sys.executable, test_path),
                    cwd=tmpdir,
                    execution_backend=self._sandbox_backend,
                    resource_class=ResourceClass.CPU_HEAVY,
                    timeout_seconds=10.0,
                    max_output_bytes=16384,
                    allow_network_egress=False,
                    explicit_env={"PYTHONPATH": tmpdir},
                )
                outcome = self._broker.execute(spec)
                tests_ok = outcome.state == "succeeded" and outcome.exit_code == 0
                sandbox_out = (outcome.stdout or "") + (f"\n{outcome.stderr}" if outcome.stderr else "")
                if not tests_ok:
                    reasons.append(f"sandbox_tests_failed:{outcome.reason_code or outcome.exit_code}")

        with self._lock:
            cand.tests_passed = tests_ok
            cand.security_review_passed = safe
            cand.review_notes = reasons
            cand.sandbox_output = sandbox_out
            cand.status = CandidateStatus.VERIFIED if (safe and tests_ok) else CandidateStatus.REJECTED
            self._persist()
            return cand

    def _resolve_tool_registry(
        self,
        tool_registry: Optional[ToolRegistry],
        live_reload: Optional[bool],
    ) -> Optional[ToolRegistry]:
        if live_reload is False:
            return None
        if tool_registry is not None:
            return tool_registry
        if self._tool_registry is not None:
            return self._tool_registry
        effective_live = self._live_reload if live_reload is None else live_reload
        if effective_live:
            return get_registry()
        return None

    def promote(
        self,
        capability_id: str,
        *,
        owner_approved: bool,
        post_promote_smoke_ok: bool = True,
        tool_registry: Optional[ToolRegistry] = None,
        live_reload: Optional[bool] = None,
    ) -> CatalogVersion:
        if not owner_approved:
            raise PermissionError("Explicit owner approval is required to promote a capability.")
        with self._lock:
            cand = self._candidates.get(capability_id)
            if cand is None:
                raise KeyError(f"Unknown candidate: {capability_id}")
            if cand.status != CandidateStatus.VERIFIED or not cand.tests_passed or not cand.security_review_passed:
                raise RuntimeError(f"Candidate {capability_id} has not passed verification/security gates.")

            prior = self._history[-1]
            new_caps = dict(prior.active_capabilities)
            new_caps[capability_id] = cand.source_digest
            next_ver = CatalogVersion(version=prior.version + 1, active_capabilities=new_caps)
            self._history.append(next_ver)
            cand.status = CandidateStatus.PROMOTED

            if not post_promote_smoke_ok:
                self._history.pop()
                cand.status = CandidateStatus.ROLLED_BACK
                self._persist()
                raise RuntimeError(f"Promotion of {capability_id} failed post-promote check; restored catalog v{prior.version}.")

            t_reg = self._resolve_tool_registry(tool_registry, live_reload)
            if t_reg is not None:
                try:
                    hot_tool = _compile_promoted_tool(cand)
                    if hot_tool.name in self._hot_loaded_tools:
                        _unregister_tool(t_reg, hot_tool.name)
                    t_reg.register(hot_tool)
                    self._hot_loaded_tools[hot_tool.name] = hot_tool
                except Exception:
                    self._history.pop()
                    cand.status = CandidateStatus.VERIFIED
                    raise

            if self._registry is not None and hasattr(self._registry, "record_promoted_digest"):
                self._registry.record_promoted_digest(capability_id, cand.source_digest, next_ver.version)
            self._persist()
            return next_ver

    def rollback(
        self,
        target_version: Optional[int] = None,
        *,
        tool_registry: Optional[ToolRegistry] = None,
        live_reload: Optional[bool] = None,
    ) -> CatalogVersion:
        with self._lock:
            if len(self._history) <= 1:
                return self._history[-1]
            prior_active = dict(self._history[-1].active_capabilities)
            if target_version is None:
                target = self._history[-2]
            else:
                matches = [v for v in self._history if v.version == target_version]
                if not matches:
                    raise KeyError(f"Unknown catalog version: {target_version}")
                target = matches[-1]
            restored = CatalogVersion(
                version=self._history[-1].version + 1,
                active_capabilities=dict(target.active_capabilities),
            )
            self._history.append(restored)

            t_reg = self._resolve_tool_registry(tool_registry, live_reload)
            removed_caps = set(prior_active.keys()) - set(restored.active_capabilities.keys())
            for cap_id in removed_caps:
                cand = self._candidates.get(cap_id)
                if cand is not None and cand.status == CandidateStatus.PROMOTED:
                    cand.status = CandidateStatus.ROLLED_BACK
                if t_reg is not None and cap_id in self._hot_loaded_tools:
                    _unregister_tool(t_reg, cap_id)
                    self._hot_loaded_tools.pop(cap_id, None)

            if self._registry is not None and hasattr(self._registry, "restore_catalog_snapshot"):
                self._registry.restore_catalog_snapshot(restored.active_capabilities, restored.version)
            self._persist()
            return restored

    def _persist(self) -> None:
        if not self._storage_dir:
            return
        cat_file = self._storage_dir / "catalog_versions.json"
        tmp = self._storage_dir / "catalog_versions.json.tmp"
        tmp.write_text(json.dumps([v.to_dict() for v in self._history], indent=2), encoding="utf-8")
        os.replace(tmp, cat_file)

        cand_file = self._storage_dir / "candidates.json"
        cand_tmp = self._storage_dir / "candidates.json.tmp"
        cand_payload = {
            cid: {
                "capability_id": cand.capability_id,
                "version": cand.version,
                "source_code": cand.source_code,
                "test_code": cand.test_code,
                "provenance": dict(cand.provenance),
                "source_digest": cand.source_digest,
                "status": cand.status.value,
                "tests_passed": bool(cand.tests_passed),
                "security_review_passed": bool(cand.security_review_passed),
                "review_notes": list(cand.review_notes),
                "sandbox_output": str(cand.sandbox_output or "")[:4096],
            }
            for cid, cand in self._candidates.items()
        }
        cand_tmp.write_text(json.dumps(cand_payload, indent=2), encoding="utf-8")
        os.replace(cand_tmp, cand_file)

    def _load_persisted(self) -> None:
        if not self._storage_dir:
            return
        cat_file = self._storage_dir / "catalog_versions.json"
        if cat_file.exists():
            raw = json.loads(cat_file.read_text(encoding="utf-8"))
            if isinstance(raw, list) and raw:
                self._history = [
                    CatalogVersion(
                        version=int(item["version"]),
                        active_capabilities=dict(item["active_capabilities"]),
                        created_at=float(item.get("created_at", time.time())),
                    )
                    for item in raw
                ]
        cand_file = self._storage_dir / "candidates.json"
        if cand_file.exists():
            try:
                raw_cands = json.loads(cand_file.read_text(encoding="utf-8"))
            except Exception:
                return
            if isinstance(raw_cands, dict):
                loaded: dict[str, CandidateCapability] = {}
                for cid, item in raw_cands.items():
                    if not isinstance(item, dict) or not item.get("capability_id"):
                        continue
                    try:
                        status = CandidateStatus(str(item.get("status", CandidateStatus.QUARANTINED.value)))
                    except ValueError:
                        status = CandidateStatus.QUARANTINED
                    loaded[str(cid)] = CandidateCapability(
                        capability_id=str(item["capability_id"]),
                        version=str(item.get("version", "0.1.0")),
                        source_code=str(item.get("source_code", "")),
                        test_code=str(item.get("test_code", "")),
                        provenance=dict(item.get("provenance") or {"origin": "persisted"}),
                        source_digest=str(item.get("source_digest", "")),
                        status=status,
                        tests_passed=bool(item.get("tests_passed", False)),
                        security_review_passed=bool(item.get("security_review_passed", False)),
                        review_notes=list(item.get("review_notes") or []),
                        sandbox_output=str(item.get("sandbox_output", "")),
                    )
                self._candidates = loaded
