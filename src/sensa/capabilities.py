"""Self-describing engine capability contracts and base engine interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import importlib.util
import shutil
from typing import Iterable


@dataclass(frozen=True)
class EngineCapability:
    """Self-describing metadata for one Sensa media engine."""

    engine_id: str
    version: str
    summary: str
    operations: tuple[str, ...]
    required_binaries: tuple[str, ...] = ()
    optional_packages: tuple[str, ...] = ()
    estimated_ram_mb: int = 64
    gpu_optional: bool = True
    available: bool = True
    missing_dependencies: tuple[str, ...] = ()


class SensaEngine(ABC):
    """Base class for lazy-loaded, replaceable Sensa engines."""

    engine_id: str = "base"
    version: str = "0.1.0"

    def __init__(self) -> None:
        self._loaded: bool = False

    @property
    def is_loaded(self) -> bool:
        """Return True when engine resources are currently resident."""
        return self._loaded

    def load(self) -> None:
        """Load runtime resources lazily on demand."""
        self._loaded = True

    def unload(self) -> None:
        """Release resident runtime state to free RAM."""
        self._loaded = False

    @abstractmethod
    def describe(self) -> EngineCapability:
        """Return self-describing capabilities and dependency status."""

    @staticmethod
    def probe_binaries(binaries: Iterable[str]) -> tuple[str, ...]:
        """Return missing executables from the given binary names/paths."""
        missing: list[str] = []
        for name in binaries:
            if not name:
                continue
            if shutil.which(str(name)) is None:
                missing.append(str(name))
        return tuple(missing)

    @staticmethod
    def probe_packages(packages: Iterable[str]) -> tuple[str, ...]:
        """Return missing Python import modules from the given package names."""
        missing: list[str] = []
        for pkg in packages:
            if not pkg:
                continue
            try:
                found = importlib.util.find_spec(str(pkg)) is not None
            except (ImportError, ValueError):
                found = False
            if not found:
                missing.append(str(pkg))
        return tuple(missing)
