"""Bounded subprocess execution and LOWRAM LRU engine budget manager."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Iterator, Sequence

from .capabilities import SensaEngine
from .config import SensaConfig
from .errors import (
    MediaCommandError,
    MediaValidationError,
    MissingDependencyError,
    ResourceBudgetError,
)


@dataclass(frozen=True)
class CommandOutput:
    """Bounded captured output from an external media subprocess."""

    cmd: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str


def _truncate_text(text: str, max_bytes: int) -> str:
    raw = text.encode("utf-8", errors="replace")
    if len(raw) <= max_bytes:
        return text
    clipped = raw[-max_bytes:].decode("utf-8", errors="replace")
    return f"...[truncated]\n{clipped}"


def run_media_command(
    cmd: Sequence[str],
    *,
    timeout: float = 120.0,
    check: bool = True,
    max_capture_bytes: int = 2_000_000,
) -> CommandOutput:
    """Run a media CLI safely with shell=False, timeout, and bounded output."""
    cmd_list = [str(part) for part in cmd]
    if not cmd_list:
        raise MediaValidationError("Command must not be empty.")
    try:
        proc = subprocess.run(
            cmd_list,
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=float(timeout),
        )
    except FileNotFoundError as exc:
        raise MissingDependencyError(
            cmd_list[0],
            hint=f"Install '{cmd_list[0]}' and ensure it is on PATH.",
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaCommandError(
            cmd_list,
            returncode=-1,
            stderr_tail=f"Command timed out after {timeout}s.",
        ) from exc

    stdout = _truncate_text(proc.stdout or "", max_capture_bytes)
    stderr = _truncate_text(proc.stderr or "", max_capture_bytes)
    if check and proc.returncode != 0:
        tail = "\n".join(stderr.splitlines()[-15:])
        raise MediaCommandError(cmd_list, proc.returncode, stderr_tail=tail)

    return CommandOutput(
        cmd=tuple(cmd_list),
        returncode=int(proc.returncode),
        stdout=stdout,
        stderr=stderr,
    )


class ResourceBudgetManager:
    """Tracks resident engines in LRU order and provides bounded temp workspaces."""

    def __init__(self, config: SensaConfig) -> None:
        self.config = config
        self._resident: OrderedDict[str, tuple[SensaEngine, int]] = OrderedDict()

    def ensure_loaded(self, engine: SensaEngine) -> None:
        """Load an engine lazily and evict least-recently-used engines over budget."""
        cap = engine.describe()
        if cap.estimated_ram_mb > self.config.max_memory_mb:
            raise ResourceBudgetError(
                f"Engine '{engine.engine_id}' requires {cap.estimated_ram_mb} MB, "
                f"exceeding max_memory_mb={self.config.max_memory_mb}."
            )

        if engine.engine_id in self._resident:
            self._resident.move_to_end(engine.engine_id)
            if not engine.is_loaded:
                engine.load()
            return

        # Evict oldest engines before loading the new one until both count and RAM fit.
        while self._resident and (
            len(self._resident) >= self.config.max_resident_engines
            or self.resident_ram_mb + cap.estimated_ram_mb > self.config.max_memory_mb
        ):
            _, (evicted, _) = self._resident.popitem(last=False)
            if evicted.is_loaded:
                evicted.unload()

        if not engine.is_loaded:
            engine.load()
        self._resident[engine.engine_id] = (engine, int(cap.estimated_ram_mb))

    def release(self, engine_id: str) -> bool:
        """Explicitly unload and remove one engine from the resident set."""
        entry = self._resident.pop(engine_id, None)
        if entry is None:
            return False
        eng, _ = entry
        if eng.is_loaded:
            eng.unload()
        return True

    def unload_all(self) -> None:
        """Unload every currently resident engine."""
        while self._resident:
            _, (eng, _) = self._resident.popitem(last=False)
            if eng.is_loaded:
                eng.unload()

    @property
    def resident_engine_ids(self) -> tuple[str, ...]:
        """Return resident engine IDs ordered from least to most recently used."""
        return tuple(self._resident.keys())

    @property
    def resident_ram_mb(self) -> int:
        """Return total estimated RAM of currently resident engines."""
        return sum(ram for _, ram in self._resident.values())

    def ffmpeg_thread_args(self) -> list[str]:
        """Return bounded thread flags for ffmpeg."""
        return ["-threads", str(self.config.max_threads)]

    @contextmanager
    def temp_workspace(self, prefix: str = "sensa_") -> Iterator[Path]:
        """Create and clean up a bounded temporary workspace directory."""
        root = Path(self.config.work_dir)
        root.mkdir(parents=True, exist_ok=True)
        path = Path(tempfile.mkdtemp(prefix=prefix, dir=str(root)))
        try:
            yield path
        finally:
            shutil.rmtree(path, ignore_errors=True)
