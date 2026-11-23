"""
Capability Composition Engine — Declarative DAG workflows with contracts & rollback.

Composes existing harness tools into validated, multi-step workflows where
structured outputs flow from upstream steps (`$prev.<step_id>.<key>`) and
execution context (`$ctx.<key>`) into downstream steps, with declarative
`output_contract` enforcement, privileged self-modification guards, and
reverse-order saga rollback on failure.
"""

from __future__ import annotations

import json
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, Union

from .tools import ToolResult


class WorkflowValidationError(ValueError):
    """Raised when a CompositeWorkflow fails declarative validation."""


_BLOCKED_SELF_MOD_TOOLS = frozenset({
    "self_modify",
    "modify_self",
    "modify_harness",
    "patch_harness",
    "write_harness",
    "edit_harness",
    "upgrade_self",
    "override_policy",
    "eval_code",
    "exec_code",
})

_MUTATING_TOOLS = frozenset({
    "file_write",
    "file_edit",
    "file_delete",
    "write_file",
    "edit_file",
    "patch_file",
    "delete_file",
    "bash",
    "shell",
    "run_command",
})

_PROTECTED_PATH_PATTERNS = (
    re.compile(r"(^|[\\/])src[\\/](harness|core)([\\/]|$)", re.IGNORECASE),
    re.compile(r"(^|[\\/])harness[\\/](world_model|composition|permissions|executor|tools)\.py$", re.IGNORECASE),
    re.compile(r"(^|[\\/])lilacore\.py$", re.IGNORECASE),
)

_TYPE_MAP: Dict[str, Union[Type[Any], Tuple[Type[Any], ...]]] = {
    "str": str,
    "string": str,
    "int": int,
    "integer": int,
    "float": (int, float),
    "number": (int, float),
    "bool": bool,
    "boolean": bool,
    "list": list,
    "array": list,
    "dict": dict,
    "object": dict,
}

_ALLOWED_CONTRACT_KEYS = frozenset({"required_keys", "types", "equals", "non_empty"})


@dataclass
class CompositeStep:
    """A single step in a composite capability workflow."""

    step_id: str
    tool_name: str
    static_args: Dict[str, Any] = field(default_factory=dict)
    input_bindings: Dict[str, str] = field(default_factory=dict)
    output_contract: Dict[str, Any] = field(default_factory=dict)
    rollback_tool: Optional[str] = None
    rollback_args: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_id": self.step_id,
            "tool_name": self.tool_name,
            "static_args": dict(self.static_args),
            "input_bindings": dict(self.input_bindings),
            "output_contract": dict(self.output_contract),
            "rollback_tool": self.rollback_tool,
            "rollback_args": dict(self.rollback_args),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CompositeStep":
        return cls(
            step_id=data["step_id"],
            tool_name=data["tool_name"],
            static_args=dict(data.get("static_args") or {}),
            input_bindings=dict(data.get("input_bindings") or {}),
            output_contract=dict(data.get("output_contract") or {}),
            rollback_tool=data.get("rollback_tool"),
            rollback_args=dict(data.get("rollback_args") or {}),
        )


@dataclass
class CompositeWorkflow:
    """A versioned, declarative DAG workflow of CompositeSteps."""

    workflow_id: str
    name: str
    version: str = "1.0.0"
    steps: List[CompositeStep] = field(default_factory=list)
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "workflow_id": self.workflow_id,
            "name": self.name,
            "version": self.version,
            "steps": [s.to_dict() for s in self.steps],
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CompositeWorkflow":
        return cls(
            workflow_id=data["workflow_id"],
            name=data["name"],
            version=str(data.get("version") or "1.0.0"),
            steps=[CompositeStep.from_dict(s) for s in data.get("steps", [])],
            description=str(data.get("description") or ""),
        )


@dataclass
class RollbackRecord:
    """Outcome of a single rollback invocation."""

    step_id: str
    rollback_tool: str
    args: Dict[str, Any]
    success: bool
    error: Optional[str] = None


@dataclass
class WorkflowExecutionResult:
    """Result of executing a CompositeWorkflow."""

    success: bool
    workflow_id: str
    outputs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    completed_steps: List[str] = field(default_factory=list)
    failed_step_id: Optional[str] = None
    error: Optional[str] = None
    rolled_back: bool = False
    rollback_results: List[RollbackRecord] = field(default_factory=list)


def _lookup_nested(mapping: Dict[str, Any], key_path: str) -> Tuple[bool, Any]:
    """Resolve dot-separated key_path against nested dicts."""
    current: Any = mapping
    for part in key_path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return False, None
    return True, current


def _parse_binding(expr: str) -> Tuple[str, Optional[str], str]:
    """
    Parse a binding expression of form '$prev.<step_id>.<key>' or '$ctx.<key>'.

    Returns (scope, ref_step_id, key_path).
    """
    if not isinstance(expr, str):
        raise WorkflowValidationError(f"Binding expression must be a string, got {type(expr).__name__}.")
    if expr.startswith("$prev."):
        parts = expr.split(".", 2)
        if len(parts) < 3 or not parts[1] or not parts[2]:
            raise WorkflowValidationError(
                f"Invalid $prev binding '{expr}'. Expected '$prev.<step_id>.<key>'."
            )
        return "prev", parts[1], parts[2]
    if expr.startswith("$ctx."):
        parts = expr.split(".", 1)
        if len(parts) < 2 or not parts[1]:
            raise WorkflowValidationError(
                f"Invalid $ctx binding '{expr}'. Expected '$ctx.<key>'."
            )
        return "ctx", None, parts[1]
    raise WorkflowValidationError(
        f"Unsupported binding '{expr}'. Must start with '$prev.' or '$ctx.'."
    )


def _check_no_privileged_self_modification(step: CompositeStep) -> None:
    """Reject any step attempting privileged code self-modification."""
    for tname in (step.tool_name, step.rollback_tool):
        if tname and tname.strip().lower() in _BLOCKED_SELF_MOD_TOOLS:
            raise WorkflowValidationError(
                f"Step '{step.step_id}' uses blocked self-modification tool '{tname}'."
            )

    for args_dict in (step.static_args, step.rollback_args):
        if args_dict.get("self_modify") is True or args_dict.get("privileged") is True:
            raise WorkflowValidationError(
                f"Step '{step.step_id}' requests disallowed privileged/self_modify flag."
            )

    is_mutating = step.tool_name.strip().lower() in _MUTATING_TOOLS
    if is_mutating:
        for arg_key in ("path", "file_path", "target", "command", "cmd"):
            val = step.static_args.get(arg_key)
            if isinstance(val, str):
                for pat in _PROTECTED_PATH_PATTERNS:
                    if pat.search(val):
                        raise WorkflowValidationError(
                            f"Step '{step.step_id}' targets protected harness/core code path '{val}'."
                        )


def _validate_contract_definition(step_id: str, contract: Dict[str, Any]) -> None:
    if not isinstance(contract, dict):
        raise WorkflowValidationError(f"Step '{step_id}' output_contract must be a dict.")
    unknown = set(contract.keys()) - _ALLOWED_CONTRACT_KEYS
    if unknown:
        raise WorkflowValidationError(
            f"Step '{step_id}' output_contract has unsupported keys: {sorted(unknown)}"
        )
    if "required_keys" in contract:
        rk = contract["required_keys"]
        if not isinstance(rk, list) or not all(isinstance(k, str) and k for k in rk):
            raise WorkflowValidationError(
                f"Step '{step_id}' output_contract.required_keys must be a list of non-empty strings."
            )
    if "non_empty" in contract:
        ne = contract["non_empty"]
        if not isinstance(ne, list) or not all(isinstance(k, str) and k for k in ne):
            raise WorkflowValidationError(
                f"Step '{step_id}' output_contract.non_empty must be a list of non-empty strings."
            )
    if "equals" in contract and not isinstance(contract["equals"], dict):
        raise WorkflowValidationError(
            f"Step '{step_id}' output_contract.equals must be a dict."
        )
    if "types" in contract:
        types_spec = contract["types"]
        if not isinstance(types_spec, dict):
            raise WorkflowValidationError(
                f"Step '{step_id}' output_contract.types must be a dict."
            )
        for key, expected in types_spec.items():
            if isinstance(expected, str):
                if expected.lower() not in _TYPE_MAP:
                    raise WorkflowValidationError(
                        f"Step '{step_id}' output_contract.types['{key}'] has unknown type '{expected}'."
                    )
            elif not isinstance(expected, type):
                raise WorkflowValidationError(
                    f"Step '{step_id}' output_contract.types['{key}'] must be a type or type name."
                )


def _check_output_contract(
    step_id: str,
    contract: Dict[str, Any],
    output: Dict[str, Any],
) -> Optional[str]:
    """Return None if output satisfies contract, else an error message."""
    if not contract:
        return None

    for key in contract.get("required_keys", []):
        if key not in output:
            return f"Step '{step_id}' output contract violated: missing required key '{key}'."

    for key in contract.get("non_empty", []):
        if key not in output:
            return f"Step '{step_id}' output contract violated: missing non-empty key '{key}'."
        val = output[key]
        if val is None or (isinstance(val, str) and not val.strip()) or (
            isinstance(val, (list, dict, set, tuple)) and len(val) == 0
        ):
            return f"Step '{step_id}' output contract violated: key '{key}' must be non-empty."

    for key, expected in contract.get("equals", {}).items():
        if key not in output or output[key] != expected:
            return (
                f"Step '{step_id}' output contract violated: key '{key}' "
                f"expected {expected!r}, got {output.get(key)!r}."
            )

    for key, expected in contract.get("types", {}).items():
        if key not in output:
            return f"Step '{step_id}' output contract violated: missing typed key '{key}'."
        val = output[key]
        expected_type = _TYPE_MAP[expected.lower()] if isinstance(expected, str) else expected
        # In Python, bool is a subclass of int; reject bool when int/number is expected.
        if expected_type is int or expected_type == (int, float):
            if isinstance(val, bool) or not isinstance(val, expected_type):
                return (
                    f"Step '{step_id}' output contract violated: key '{key}' "
                    f"expected {expected}, got {type(val).__name__}."
                )
        elif not isinstance(val, expected_type):
            return (
                f"Step '{step_id}' output contract violated: key '{key}' "
                f"expected {expected}, got {type(val).__name__}."
            )

    return None


def _normalize_runner_result(raw: Any) -> Tuple[bool, Dict[str, Any], Optional[str]]:
    """Normalize ToolResult or dict from runner into (success, structured_dict, error)."""
    if isinstance(raw, ToolResult) or (
        hasattr(raw, "success") and hasattr(raw, "output")
    ):
        success = bool(getattr(raw, "success"))
        error = getattr(raw, "error", None)
        data = getattr(raw, "data", None)
        output = getattr(raw, "output", "")
        if isinstance(data, dict):
            return success, dict(data), error
        if isinstance(output, str) and output.strip():
            try:
                parsed = json.loads(output)
                if isinstance(parsed, dict):
                    return success, parsed, error
            except Exception:
                pass
        if data is not None:
            return success, {"value": data}, error
        return success, {"output": output}, error

    if isinstance(raw, dict):
        if "success" in raw:
            success = bool(raw["success"])
            error = raw.get("error")
            if isinstance(raw.get("data"), dict):
                return success, dict(raw["data"]), error
            return success, {k: v for k, v in raw.items() if k not in ("success", "error")}, error
        return True, dict(raw), None

    raise TypeError(f"Unsupported runner return type: {type(raw).__name__}")


class CapabilityCompositionEngine:
    """Validates and executes CompositeWorkflows with contract checks and rollback."""

    def validate(
        self,
        workflow: CompositeWorkflow,
        context: Optional[Dict[str, Any]] = None,
    ) -> List[CompositeStep]:
        """
        Declaratively validate workflow DAG, bindings, contracts, and safety rules.

        Returns steps in valid topological execution order.
        """
        if not workflow.workflow_id or not workflow.name:
            raise WorkflowValidationError("Workflow requires non-empty workflow_id and name.")
        if not workflow.steps:
            raise WorkflowValidationError("Workflow must contain at least one step.")

        step_map: Dict[str, CompositeStep] = {}
        for step in workflow.steps:
            if not step.step_id or not step.tool_name:
                raise WorkflowValidationError("Each step requires non-empty step_id and tool_name.")
            if step.step_id in step_map:
                raise WorkflowValidationError(f"Duplicate step_id '{step.step_id}' in workflow.")
            _check_no_privileged_self_modification(step)
            _validate_contract_definition(step.step_id, step.output_contract)
            step_map[step.step_id] = step

        # Build dependency graph (upstream -> downstream) and validate bindings.
        in_degree: Dict[str, int] = {s.step_id: 0 for s in workflow.steps}
        dependents: Dict[str, List[str]] = {s.step_id: [] for s in workflow.steps}

        for step in workflow.steps:
            seen_deps: set[str] = set()
            for arg_name, expr in step.input_bindings.items():
                if not arg_name:
                    raise WorkflowValidationError(
                        f"Step '{step.step_id}' has an empty input_bindings key."
                    )
                scope, ref_step_id, key_path = _parse_binding(expr)
                if scope == "prev":
                    assert ref_step_id is not None
                    if ref_step_id == step.step_id:
                        raise WorkflowValidationError(
                            f"Step '{step.step_id}' cannot bind to its own output ('{expr}')."
                        )
                    if ref_step_id not in step_map:
                        raise WorkflowValidationError(
                            f"Step '{step.step_id}' references missing upstream step '{ref_step_id}'."
                        )
                    if ref_step_id not in seen_deps:
                        seen_deps.add(ref_step_id)
                        dependents[ref_step_id].append(step.step_id)
                        in_degree[step.step_id] += 1
                elif scope == "ctx" and context is not None:
                    found, _ = _lookup_nested(context, key_path)
                    if not found:
                        raise WorkflowValidationError(
                            f"Step '{step.step_id}' references missing context key '{key_path}'."
                        )

        # Kahn's topological sort preserving declared order for independent steps.
        queue: deque[str] = deque(
            s.step_id for s in workflow.steps if in_degree[s.step_id] == 0
        )
        ordered: List[CompositeStep] = []
        while queue:
            sid = queue.popleft()
            ordered.append(step_map[sid])
            for dep_id in dependents[sid]:
                in_degree[dep_id] -= 1
                if in_degree[dep_id] == 0:
                    queue.append(dep_id)

        if len(ordered) != len(workflow.steps):
            raise WorkflowValidationError(
                f"Cycle detected in workflow '{workflow.workflow_id}'."
            )

        return ordered

    def _resolve_args(
        self,
        static_args: Dict[str, Any],
        bindings: Dict[str, str],
        outputs: Dict[str, Dict[str, Any]],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        resolved = dict(static_args)
        for arg_name, expr in bindings.items():
            scope, ref_step_id, key_path = _parse_binding(expr)
            if scope == "prev":
                assert ref_step_id is not None
                step_out = outputs.get(ref_step_id)
                if step_out is None:
                    raise KeyError(f"Missing output for upstream step '{ref_step_id}'.")
                found, value = _lookup_nested(step_out, key_path)
                if not found:
                    raise KeyError(
                        f"Missing key '{key_path}' in output of step '{ref_step_id}'."
                    )
                resolved[arg_name] = value
            else:
                found, value = _lookup_nested(context, key_path)
                if not found:
                    raise KeyError(f"Missing context key '{key_path}'.")
                resolved[arg_name] = value
        return resolved

    def _resolve_rollback_args(
        self,
        step: CompositeStep,
        outputs: Dict[str, Dict[str, Any]],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        resolved: Dict[str, Any] = {}
        for k, v in step.rollback_args.items():
            if isinstance(v, str) and (v.startswith("$prev.") or v.startswith("$ctx.")):
                try:
                    scope, ref_step_id, key_path = _parse_binding(v)
                    if scope == "prev" and ref_step_id is not None:
                        found, val = _lookup_nested(outputs.get(ref_step_id, {}), key_path)
                        resolved[k] = val if found else v
                    elif scope == "ctx":
                        found, val = _lookup_nested(context, key_path)
                        resolved[k] = val if found else v
                    else:
                        resolved[k] = v
                except Exception:
                    resolved[k] = v
            else:
                resolved[k] = v
        return resolved

    def _run_rollback(
        self,
        completed_steps: List[CompositeStep],
        runner: Callable[[str, Dict[str, Any]], Any],
        outputs: Dict[str, Dict[str, Any]],
        context: Dict[str, Any],
    ) -> List[RollbackRecord]:
        records: List[RollbackRecord] = []
        for step in reversed(completed_steps):
            if not step.rollback_tool:
                continue
            rb_args = self._resolve_rollback_args(step, outputs, context)
            try:
                raw = runner(step.rollback_tool, rb_args)
                ok, _, err = _normalize_runner_result(raw)
                records.append(
                    RollbackRecord(
                        step_id=step.step_id,
                        rollback_tool=step.rollback_tool,
                        args=rb_args,
                        success=ok,
                        error=err,
                    )
                )
            except Exception as exc:
                records.append(
                    RollbackRecord(
                        step_id=step.step_id,
                        rollback_tool=step.rollback_tool,
                        args=rb_args,
                        success=False,
                        error=str(exc),
                    )
                )
        return records

    def execute(
        self,
        workflow: CompositeWorkflow,
        runner: Callable[[str, Dict[str, Any]], Any],
        context: Optional[Dict[str, Any]] = None,
    ) -> WorkflowExecutionResult:
        """Validate and execute workflow topologically, rolling back on failure."""
        ctx = dict(context or {})
        ordered_steps = self.validate(workflow, context=ctx)

        outputs: Dict[str, Dict[str, Any]] = {}
        completed: List[CompositeStep] = []

        for step in ordered_steps:
            try:
                args = self._resolve_args(
                    step.static_args,
                    step.input_bindings,
                    outputs,
                    ctx,
                )
                raw = runner(step.tool_name, args)
                ok, structured, err = _normalize_runner_result(raw)
                if not ok:
                    raise RuntimeError(err or f"Step '{step.step_id}' failed.")
                contract_err = _check_output_contract(
                    step.step_id,
                    step.output_contract,
                    structured,
                )
                if contract_err is not None:
                    raise RuntimeError(contract_err)
            except Exception as exc:
                rollback_records = self._run_rollback(completed, runner, outputs, ctx)
                return WorkflowExecutionResult(
                    success=False,
                    workflow_id=workflow.workflow_id,
                    outputs=outputs,
                    completed_steps=[s.step_id for s in completed],
                    failed_step_id=step.step_id,
                    error=str(exc),
                    rolled_back=True,
                    rollback_results=rollback_records,
                )

            outputs[step.step_id] = structured
            completed.append(step)

        return WorkflowExecutionResult(
            success=True,
            workflow_id=workflow.workflow_id,
            outputs=outputs,
            completed_steps=[s.step_id for s in completed],
        )
