"""Fluent sequential media pipeline with step timings and optional temp workspace."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Callable, Optional

from .resources import ResourceBudgetManager


@dataclass(frozen=True)
class PipelineStepResult:
    """Outcome and timing for one pipeline stage."""

    name: str
    ok: bool
    duration_ms: float
    output: Any = None
    error: Optional[str] = None


@dataclass(frozen=True)
class PipelineResult:
    """End-to-end execution result of a MediaPipeline run."""

    ok: bool
    steps: tuple[PipelineStepResult, ...]
    final_output: Any
    total_duration_ms: float
    error: Optional[str] = None


class MediaPipeline:
    """Composable multi-step pipeline for standalone Sensa workflows."""

    def __init__(
        self,
        *,
        budget: Optional[ResourceBudgetManager] = None,
        use_temp_workspace: bool = False,
    ) -> None:
        self._steps: list[tuple[str, Callable[..., Any]]] = []
        self._budget = budget
        self._use_temp_workspace = bool(use_temp_workspace)

    def add(self, name: str, fn: Callable[..., Any]) -> MediaPipeline:
        """Append a step receiving `(current_value)` (or `(current_value, workspace)` if workspace enabled)."""
        if not callable(fn):
            raise TypeError(f"Pipeline step '{name}' must be callable.")
        self._steps.append((str(name), fn))
        return self

    def _run_with_workspace(self, initial_input: Any, workspace: Optional[Path]) -> PipelineResult:
        current = initial_input
        results: list[PipelineStepResult] = []
        t0 = time.perf_counter()

        for step_name, fn in self._steps:
            s0 = time.perf_counter()
            try:
                if workspace is not None and self._use_temp_workspace:
                    current = fn(current, workspace)
                else:
                    current = fn(current)
                dur = (time.perf_counter() - s0) * 1000.0
                results.append(
                    PipelineStepResult(
                        name=step_name,
                        ok=True,
                        duration_ms=round(dur, 3),
                        output=current,
                    )
                )
            except Exception as exc:
                dur = (time.perf_counter() - s0) * 1000.0
                err_msg = f"{type(exc).__name__}: {exc}"
                results.append(
                    PipelineStepResult(
                        name=step_name,
                        ok=False,
                        duration_ms=round(dur, 3),
                        output=None,
                        error=err_msg,
                    )
                )
                total = (time.perf_counter() - t0) * 1000.0
                return PipelineResult(
                    ok=False,
                    steps=tuple(results),
                    final_output=None,
                    total_duration_ms=round(total, 3),
                    error=f"Step '{step_name}' failed: {err_msg}",
                )

        total = (time.perf_counter() - t0) * 1000.0
        return PipelineResult(
            ok=True,
            steps=tuple(results),
            final_output=current,
            total_duration_ms=round(total, 3),
            error=None,
        )

    def run(self, initial_input: Any = None) -> PipelineResult:
        """Execute steps sequentially, halting cleanly on the first error."""
        if self._use_temp_workspace and self._budget is not None:
            with self._budget.temp_workspace("sensa_pipe_") as ws:
                return self._run_with_workspace(initial_input, ws)
        return self._run_with_workspace(initial_input, None)
