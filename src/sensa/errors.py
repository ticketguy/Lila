"""Sensa exception hierarchy for standalone media intelligence."""

from __future__ import annotations

from typing import Sequence


class SensaError(RuntimeError):
    """Base exception for all Sensa media intelligence errors."""


class SensaConfigError(SensaError):
    """Raised when Sensa configuration or budget parameters are invalid."""


class MissingDependencyError(SensaError):
    """Raised when a required binary or optional package is unavailable."""

    def __init__(self, dependency: str, hint: str = "") -> None:
        self.dependency = str(dependency)
        self.hint = str(hint)
        msg = f"Missing dependency '{self.dependency}'."
        if self.hint:
            msg = f"{msg} {self.hint}"
        super().__init__(msg)


class MediaValidationError(SensaError):
    """Raised when an input media file or operation parameter is invalid."""


class MediaCommandError(SensaError):
    """Raised when a bounded external media subprocess fails."""

    def __init__(self, cmd: Sequence[str], returncode: int, stderr_tail: str = "") -> None:
        self.cmd = tuple(str(part) for part in cmd)
        self.returncode = int(returncode)
        self.stderr_tail = str(stderr_tail)
        joined = " ".join(self.cmd)
        msg = f"Media command exited with code {self.returncode}: {joined}"
        if self.stderr_tail:
            msg = f"{msg}\n{self.stderr_tail}"
        super().__init__(msg)


class ResourceBudgetError(SensaError):
    """Raised when a requested operation cannot fit within configured budgets."""
