"""WorkspaceEnvironment — Unified isolated execution, staging, and host assessment.

Unifies:
  - `BoundedProcessBroker` (fixed-argv, resource-leased, scrubbed-env execution)
  - `StagedPatchWorkspace` (isolated copy-on-stage workspace with diff/digest promotion)
  - `assess_host_isolation` & `BubblewrapSandboxBackend` / `LinuxNamespacesSandboxBackend`
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import platform
from typing import Any, Mapping, Sequence

from .isolation import (
    BoundedProcessBroker,
    BubblewrapSandboxBackend,
    CancellationToken,
    FailClosedSandboxBackend,
    HostIsolationAssessment,
    LinuxNamespacesSandboxBackend,
    ProcessExecutionOutcome,
    ProcessExecutionSpec,
    ResourceClass,
    SandboxBackend,
    StagedPatchWorkspace,
    assess_host_isolation,
)


@dataclass(frozen=True)
class EnvironmentModel:
    """Host, OS, sandbox capability, and staging snapshot for a workspace."""

    workspace_root: str
    assessed_utc: str
    os_name: str
    kernel_release: str
    python_version: str
    python_venv_active: bool
    recommended_backend: str
    selected_backend: str
    bwrap_available: bool
    unshare_available: bool
    user_namespaces_available: bool
    git_worktree_available: bool
    cgroup_v2_available: bool
    staging_active: bool
    staging_root: str | None = None
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "workspace_root": self.workspace_root,
            "assessed_utc": self.assessed_utc,
            "os_name": self.os_name,
            "kernel_release": self.kernel_release,
            "python_version": self.python_version,
            "python_venv_active": self.python_venv_active,
            "recommended_backend": self.recommended_backend,
            "selected_backend": self.selected_backend,
            "bwrap_available": self.bwrap_available,
            "unshare_available": self.unshare_available,
            "user_namespaces_available": self.user_namespaces_available,
            "git_worktree_available": self.git_worktree_available,
            "cgroup_v2_available": self.cgroup_v2_available,
            "staging_active": self.staging_active,
            "staging_root": self.staging_root,
            "notes": list(self.notes),
        }


def _resolve_sandbox_backend(
    sandbox_backend: SandboxBackend | None,
    owner_approved_backend: str | None,
) -> SandboxBackend:
    if sandbox_backend is not None:
        return sandbox_backend
    if owner_approved_backend == "bubblewrap":
        return BubblewrapSandboxBackend()
    if owner_approved_backend == "linux-namespaces":
        return LinuxNamespacesSandboxBackend()
    return FailClosedSandboxBackend()


class WorkspaceEnvironment:
    """Unified workspace abstraction for bounded command execution and staged patches."""

    def __init__(
        self,
        root: str | Path,
        *,
        broker: BoundedProcessBroker | None = None,
        sandbox_backend: SandboxBackend | None = None,
        execution_backend: str = "trusted-local",
        owner_approved_backend: str | None = None,
        redaction_secrets: Sequence[str] = (),
    ) -> None:
        self.root = Path(root).resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError(f"Workspace root must be an existing directory: {root}")
        self._execution_backend = execution_backend
        self._owner_approved_backend = owner_approved_backend
        self._redaction_secrets = tuple(redaction_secrets)
        self._sandbox_backend = _resolve_sandbox_backend(sandbox_backend, owner_approved_backend)
        self._broker = broker or BoundedProcessBroker(sandbox_backend=self._sandbox_backend)
        self._staging: StagedPatchWorkspace | None = None
        self._committed_backups: dict[str, bytes | None] = {}

    @property
    def staging(self) -> StagedPatchWorkspace | None:
        """Return the active `StagedPatchWorkspace`, if any."""
        return self._staging

    def environment_snapshot(self) -> EnvironmentModel:
        """Assess host isolation capabilities and return an immutable `EnvironmentModel`."""
        assessment: HostIsolationAssessment = assess_host_isolation(
            owner_approved_backend=self._owner_approved_backend
        )
        return EnvironmentModel(
            workspace_root=str(self.root),
            assessed_utc=assessment.assessed_utc,
            os_name=assessment.os_name,
            kernel_release=assessment.kernel_release,
            python_version=platform.python_version(),
            python_venv_active=assessment.python_venv_active,
            recommended_backend=assessment.recommended_backend,
            selected_backend=self._sandbox_backend.backend_id,
            bwrap_available=assessment.bwrap_available,
            unshare_available=assessment.unshare_available,
            user_namespaces_available=assessment.user_namespaces_available,
            git_worktree_available=assessment.git_worktree_available,
            cgroup_v2_available=assessment.cgroup_v2_available,
            staging_active=self._staging is not None,
            staging_root=str(self._staging.staging_root) if self._staging is not None else None,
            notes=assessment.notes,
        )

    def run_command(
        self,
        argv: Sequence[str],
        *,
        cwd: str | Path | None = None,
        use_staging: bool = False,
        execution_backend: str | None = None,
        resource_class: str = ResourceClass.IO_BOUND,
        timeout_seconds: float = 15.0,
        grace_period_seconds: float = 0.25,
        max_output_bytes: int = 65536,
        max_cpu_seconds: int = 30,
        max_file_bytes: int = 16 * 1024 * 1024,
        max_open_files: int = 64,
        allow_network_egress: bool = False,
        idempotency: str = "non-idempotent",
        explicit_env: Mapping[str, str] | None = None,
        redaction_secrets: Sequence[str] = (),
        cancellation_token: CancellationToken | None = None,
    ) -> ProcessExecutionOutcome:
        """Execute a fixed-argv command through `BoundedProcessBroker`."""
        if cwd is not None:
            target_cwd = str(Path(cwd))
        elif use_staging and self._staging is not None:
            target_cwd = str(self._staging.staging_root)
        else:
            target_cwd = str(self.root)

        combined_secrets = tuple(dict.fromkeys((*self._redaction_secrets, *redaction_secrets)))
        spec = ProcessExecutionSpec(
            argv=tuple(argv),
            cwd=target_cwd,
            execution_backend=execution_backend or self._execution_backend,
            resource_class=resource_class,
            timeout_seconds=timeout_seconds,
            grace_period_seconds=grace_period_seconds,
            max_output_bytes=max_output_bytes,
            max_cpu_seconds=max_cpu_seconds,
            max_file_bytes=max_file_bytes,
            max_open_files=max_open_files,
            allow_network_egress=allow_network_egress,
            idempotency=idempotency,
            explicit_env=dict(explicit_env or {}),
            redaction_secrets=combined_secrets,
        )
        return self._broker.execute(spec, cancellation_token=cancellation_token)

    def _ensure_staging(self) -> StagedPatchWorkspace:
        if self._staging is None:
            self._staging = StagedPatchWorkspace(
                self.root,
                redaction_secrets=self._redaction_secrets,
            )
        return self._staging

    @staticmethod
    def _resolve_staged_target(staging_root: Path, relative_path: str) -> Path:
        rel = Path(relative_path)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"Staged path must be relative within the workspace: {relative_path!r}")
        resolved_root = staging_root.resolve()
        target = (resolved_root / rel).resolve()
        if target == resolved_root or not target.is_relative_to(resolved_root):
            raise ValueError(f"Staged path escapes staging root: {relative_path!r}")
        return target

    def stage_patch(
        self,
        relative_path: str | None = None,
        content: str | bytes | None = None,
        *,
        delete: bool = False,
    ) -> StagedPatchWorkspace:
        """Start (or update) an isolated `StagedPatchWorkspace` without mutating `self.root`."""
        staging = self._ensure_staging()
        if relative_path is not None:
            target = self._resolve_staged_target(staging.staging_root, relative_path)
            if delete:
                if target.exists():
                    target.unlink()
            elif content is not None:
                target.parent.mkdir(parents=True, exist_ok=True)
                if isinstance(content, bytes):
                    target.write_bytes(content)
                else:
                    target.write_text(content, encoding="utf-8")
        return staging

    def staged_diff(self) -> str:
        """Return the unified diff of currently staged changes, or empty string if none."""
        if self._staging is None:
            return ""
        return self._staging.collect_unified_diff()

    def commit_patch(
        self,
        *,
        owner_approved: bool = True,
        expected_diff_sha256: str | None = None,
    ) -> tuple[str, ...]:
        """Promote the staged patch to `self.root` and record pre-commit backups for rollback."""
        if self._staging is None:
            raise RuntimeError("No active staged patch workspace to commit.")

        diff_text = self._staging.collect_unified_diff()
        diff_sha = expected_diff_sha256 or hashlib.sha256(diff_text.encode("utf-8")).hexdigest()

        baseline = self._staging._snapshot_tree(self.root)
        staged = self._staging._snapshot_tree(self._staging.staging_root)
        backups: dict[str, bytes | None] = {}
        for key in sorted(set(baseline) | set(staged)):
            if baseline.get(key) != staged.get(key):
                backups[key] = baseline.get(key)

        promoted = self._staging.promote_reviewed_patch(
            owner_approved=owner_approved,
            expected_diff_sha256=diff_sha,
        )
        self._committed_backups = backups
        self._staging.cleanup()
        self._staging = None
        return promoted

    def rollback_patch(self) -> tuple[str, ...]:
        """Discard uncommitted staged changes, or revert the most recently committed patch."""
        if self._staging is not None:
            self._staging.cleanup()
            self._staging = None
            return ()

        if not self._committed_backups:
            return ()

        restored: list[str] = []
        for key, original_bytes in sorted(self._committed_backups.items()):
            target = self.root / key
            if original_bytes is None:
                if target.exists():
                    target.unlink()
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(original_bytes)
            restored.append(key)
        self._committed_backups.clear()
        return tuple(restored)

    def close(self) -> None:
        if self._staging is not None:
            self._staging.cleanup()
            self._staging = None

    def __enter__(self) -> "WorkspaceEnvironment":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
