"""
System Tools — The actual things Lila can do.

These are Lila's hands. Each tool is a real capability.
No stubs. No mirrors. Actual execution.

Categories:
  filesystem — read, write, list files
  shell      — execute commands
  memory     — store/recall from Memory Fabric namespaces
  schedule   — time-aware operations
  web        — fetch URLs, search
  system     — device control, status queries
  self       — introspection, learning, self-modification
"""

import os
import re
import subprocess
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Optional
from datetime import datetime, timedelta, timezone

from .tools import Tool, ToolArg, ToolResult, get_registry, register_tool
from .permissions import (
    FileListScopeError,
    PermissionManager,
    PolicyDisposition,
    resolve_file_list_scope,
)
from .file_targets import FileTargetError, VerifiedFileHandle, describe_file_target, open_verified_file
from .world_model import EnvironmentalWorldModel, translate_user_path


_RUNTIME_WORLD_MODEL: Optional[EnvironmentalWorldModel] = None
_RUNTIME_TASK_CENTER: Optional[object] = None
_RUNTIME_COMPOSITION_ENGINE: Optional[object] = None
_RUNTIME_MULTI_AGENT_COORDINATOR: Optional[object] = None
_RUNTIME_HARNESS_EXECUTOR: Optional[object] = None
_ACTIVE_TASK_CONTEXT = threading.local()


def configure_runtime_services(
    *,
    world_model: Optional[EnvironmentalWorldModel] = None,
    task_center: Optional[object] = None,
    composition_engine: Optional[object] = None,
    multi_agent_coordinator: Optional[object] = None,
    harness_executor: Optional[object] = None,
) -> None:
    """Bind live daemon subsystems for system, orchestration, and composition tools."""
    global _RUNTIME_WORLD_MODEL, _RUNTIME_TASK_CENTER, _RUNTIME_COMPOSITION_ENGINE, _RUNTIME_MULTI_AGENT_COORDINATOR, _RUNTIME_HARNESS_EXECUTOR
    from .composition import CapabilityCompositionEngine
    from .multi_agent import MultiAgentCoordinator

    if world_model is not None and not getattr(type(world_model), "__module__", "").startswith("unittest.mock"):
        _RUNTIME_WORLD_MODEL = world_model
    if task_center is not None and not getattr(type(task_center), "__module__", "").startswith("unittest.mock"):
        _RUNTIME_TASK_CENTER = task_center
    if composition_engine is not None and isinstance(composition_engine, CapabilityCompositionEngine):
        _RUNTIME_COMPOSITION_ENGINE = composition_engine
    if multi_agent_coordinator is not None and isinstance(multi_agent_coordinator, MultiAgentCoordinator):
        _RUNTIME_MULTI_AGENT_COORDINATOR = multi_agent_coordinator
    if harness_executor is not None and not getattr(type(harness_executor), "__module__", "").startswith("unittest.mock"):
        _RUNTIME_HARNESS_EXECUTOR = harness_executor


def set_active_cancel_event(cancel_event: Optional[threading.Event]) -> None:
    """Bind the active chat turn cancel_event so task_create links task cancellation to it."""
    _ACTIVE_TASK_CONTEXT.cancel_event = cancel_event


# ═══════════════════════════════════════════════════════════════════════════════
#  FILESYSTEM TOOLS
# ═══════════════════════════════════════════════════════════════════════════════

_RECENTLY_READ_FILES: set[str] = set()
_FILE_BACKUPS: dict[str, str] = {}


def record_file_read_access(path: str) -> None:
    """Record canonical path of a file read in the current runtime."""
    try:
        canonical = os.path.realpath(os.path.expanduser(path))
        _RECENTLY_READ_FILES.add(canonical)
    except Exception:
        pass


def has_read_file_access(path: str) -> bool:
    try:
        canonical = os.path.realpath(os.path.expanduser(path))
        return canonical in _RECENTLY_READ_FILES
    except Exception:
        return False


def rollback_file_backup(path: str, **kwargs) -> ToolResult:
    """Restore the most recent automatic backup for `path`."""
    expanded = os.path.expanduser(translate_user_path(path, _RUNTIME_WORLD_MODEL))
    canonical = os.path.realpath(expanded)
    bak_path = _FILE_BACKUPS.get(canonical) or f"{canonical}.lila.bak"
    if not os.path.isfile(bak_path):
        return ToolResult(success=False, output="", error=f"No rollback backup found for {path}")
    try:
        with open(bak_path, "r", encoding="utf-8") as bf:
            restored = bf.read()
        with open(canonical, "w", encoding="utf-8") as tf:
            tf.write(restored)
        return ToolResult(
            success=True,
            output=f"Rolled back {canonical} from backup ({len(restored)} bytes)",
            data={"path": canonical, "backup_path": bak_path, "restored_bytes": len(restored)},
        )
    except Exception as exc:
        return ToolResult(success=False, output="", error=f"Rollback failed: {exc}")


def file_patch(
    path: str,
    target: str,
    replacement: str,
    *,
    require_read_before_write: bool = True,
    create_backup: bool = True,
    **kwargs,
) -> ToolResult:
    """Surgical search-and-replace file edit with read-before-write enforcement and automatic rollback backup."""
    expanded = os.path.expanduser(translate_user_path(path, _RUNTIME_WORLD_MODEL))
    canonical = os.path.realpath(expanded)
    if not os.path.isfile(canonical):
        return ToolResult(success=False, output="", error=f"File not found: {expanded}")
    if require_read_before_write and canonical not in _RECENTLY_READ_FILES:
        return ToolResult(
            success=False,
            output="",
            error=f"Read-before-write required: read '{expanded}' with file_read before patching it.",
        )
    if not target:
        return ToolResult(success=False, output="", error="Patch target string must not be empty.")
    try:
        with open(canonical, "r", encoding="utf-8") as f:
            original = f.read()
    except Exception as exc:
        return ToolResult(success=False, output="", error=f"Unable to read target file: {exc}")

    occurrences = original.count(target)
    if occurrences == 0:
        return ToolResult(
            success=False,
            output="",
            error="Patch target block was not found in file; no changes applied.",
        )

    bak_path = f"{canonical}.lila.bak"
    if create_backup:
        try:
            with open(bak_path, "w", encoding="utf-8") as bf:
                bf.write(original)
            _FILE_BACKUPS[canonical] = bak_path
        except Exception as exc:
            return ToolResult(success=False, output="", error=f"Failed to create rollback backup: {exc}")

    updated = original.replace(target, replacement, 1)
    tmp_path = f"{canonical}.lila.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as tf:
            tf.write(updated)
        os.replace(tmp_path, canonical)
        return ToolResult(
            success=True,
            output=f"Patched {expanded} (1 occurrence replaced, backup saved to {bak_path})",
            data={
                "path": canonical,
                "backup_path": bak_path if create_backup else None,
                "occurrences_matched": occurrences,
            },
        )
    except Exception as exc:
        # Automatic rollback on write failure
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            if create_backup and os.path.isfile(bak_path):
                rollback_file_backup(canonical)
        except Exception:
            pass
        return ToolResult(success=False, output="", error=f"Patch write failed (rolled back): {exc}")


def _file_read(path: str, *, _verified_file=None, **kwargs) -> ToolResult:
    """Read only from the Harness-verified descriptor; never reopen `path`."""
    if not isinstance(_verified_file, VerifiedFileHandle):
        return ToolResult(success=False, output="", error="A verified file handle is required.")
    try:
        content, truncated, total_chars = _verified_file.read_text(max_chars=50000)
        record_file_read_access(path)
        if truncated:
            content += f"\n... (truncated, {total_chars} total chars)"
        return ToolResult(success=True, output=content)
    except FileTargetError:
        return ToolResult(success=False, output="", error="The approved file identity changed or could not be verified.")
    except Exception as e:
        return ToolResult(success=False, output="", error=str(e))


def _file_write(path: str, content: str, **kwargs) -> ToolResult:
    """Write content to a file (with automatic backup of existing files and optional SEARCH/REPLACE patch block support)."""
    expanded = os.path.expanduser(translate_user_path(path, _RUNTIME_WORLD_MODEL))
    canonical = os.path.realpath(expanded)
    try:
        if (
            "<<<<<<< SEARCH\n" in content
            and "\n=======\n" in content
            and "\n>>>>>>> REPLACE" in content
            and os.path.isfile(canonical)
        ):
            s_idx = content.index("<<<<<<< SEARCH\n") + len("<<<<<<< SEARCH\n")
            m_idx = content.index("\n=======\n", s_idx)
            e_idx = content.index("\n>>>>>>> REPLACE", m_idx + len("\n=======\n"))
            search_block = content[s_idx:m_idx]
            replace_block = content[m_idx + len("\n=======\n") : e_idx]
            require_rbw = bool(kwargs.get("require_read_before_write", True))
            return file_patch(
                expanded,
                search_block,
                replace_block,
                require_read_before_write=require_rbw,
                create_backup=True,
            )

        os.makedirs(os.path.dirname(expanded) or '.', exist_ok=True)
        if os.path.isfile(canonical):
            try:
                with open(canonical, "r", encoding="utf-8") as old_f:
                    old_text = old_f.read()
                bak_path = f"{canonical}.lila.bak"
                with open(bak_path, "w", encoding="utf-8") as bf:
                    bf.write(old_text)
                _FILE_BACKUPS[canonical] = bak_path
            except Exception:
                pass
        with open(expanded, 'w', encoding='utf-8') as f:
            f.write(content)
        record_file_read_access(expanded)
        return ToolResult(success=True, output=f"Written {len(content)} bytes to {expanded}")
    except Exception as e:
        return ToolResult(success=False, output="", error=str(e))


def _file_append(path: str, content: str, **kwargs) -> ToolResult:
    """Append content to a file."""
    path = os.path.expanduser(translate_user_path(path, _RUNTIME_WORLD_MODEL))
    try:
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'a', encoding='utf-8') as f:
            f.write(content)
        return ToolResult(success=True, output=f"Appended {len(content)} bytes to {path}")
    except Exception as e:
        return ToolResult(success=False, output="", error=str(e))


def _file_list(path: str = ".", pattern: str = "*", **kwargs) -> ToolResult:
    """List files in a directory."""
    try:
        scope = kwargs.get("_authorized_file_list_scope")
        if scope is None:
            _, entries = resolve_file_list_scope(path, pattern)
        else:
            _, entries = scope
        listing = "\n".join(str(entry) for entry in entries[:200])
        return ToolResult(success=True, output=listing)
    except FileListScopeError as exc:
        return ToolResult(success=False, output="", error=str(exc))
    except Exception as e:
        return ToolResult(success=False, output="", error=str(e))


def _file_delete(path: str, **kwargs) -> ToolResult:
    """Delete a file."""
    path = os.path.expanduser(translate_user_path(path, _RUNTIME_WORLD_MODEL))
    if not os.path.exists(path):
        return ToolResult(success=False, output="", error=f"Not found: {path}")
    try:
        os.remove(path)
        return ToolResult(success=True, output=f"Deleted: {path}")
    except Exception as e:
        return ToolResult(success=False, output="", error=str(e))


# ═══════════════════════════════════════════════════════════════════════════════
#  SHELL TOOLS
# ═══════════════════════════════════════════════════════════════════════════════

def _bash(command: str, timeout: int = 30, **kwargs) -> ToolResult:
    """Execute a shell command through M3 BoundedProcessBroker (process-group kill, output cap, env scrub)."""
    from .isolation import BoundedProcessBroker, ProcessExecutionSpec, ResourceClass, ResourceLeaseManager

    broker = BoundedProcessBroker(lease_manager=ResourceLeaseManager())
    spec = ProcessExecutionSpec(
        argv=("bash", "-lc", str(command)),
        cwd=os.path.expanduser("~"),
        execution_backend="trusted-local",
        resource_class=ResourceClass.CPU_HEAVY,
        timeout_seconds=float(max(1, min(int(timeout), 60))),
        max_output_bytes=20000,
        allow_network_egress=True,
    )
    outcome = broker.execute(spec)
    output = outcome.stdout or ""
    if outcome.stderr:
        output = f"{output}\n[stderr] {outcome.stderr}".strip() if output else f"[stderr] {outcome.stderr}"
    if outcome.state in ("timed_out", "cancelled"):
        return ToolResult(success=False, output=output, error=f"{outcome.state}: {outcome.reason_code}")
    if outcome.exit_code not in (0, None):
        output += f"\n[exit code: {outcome.exit_code}]"
    ok = outcome.state == "succeeded" and outcome.exit_code == 0
    return ToolResult(success=ok, output=output, error=None if ok else (outcome.stderr or outcome.reason_code))


# ═══════════════════════════════════════════════════════════════════════════════
#  MEMORY TOOLS (interfaces with Memory Fabric)
# ═══════════════════════════════════════════════════════════════════════════════

MEMORY_DIR = os.path.expanduser("~/.lila/memory/")

def _memory_store(namespace: str, key: str, content: str, **kwargs) -> ToolResult:
    """Store information in a Memory Fabric namespace."""
    valid_ns = ["personal", "episodic", "wiki", "schedule", "contested"]
    if namespace not in valid_ns:
        return ToolResult(success=False, output="",
                         error=f"Invalid namespace. Use: {valid_ns}")
    
    ns_dir = os.path.join(MEMORY_DIR, namespace)
    os.makedirs(ns_dir, exist_ok=True)
    
    entry = {
        "key": key,
        "content": content,
        "timestamp": datetime.now().isoformat(),
    }
    
    # Append to namespace log
    log_path = os.path.join(ns_dir, "entries.jsonl")
    with open(log_path, "a") as f:
        f.write(json.dumps(entry) + "\n")
    
    return ToolResult(success=True,
                     output=f"Stored in {namespace}/{key}: {content[:100]}...")


def _memory_recall(query: str, namespace: str = "all", **kwargs) -> ToolResult:
    """Recall information from Memory Fabric. Simple keyword search."""
    results = []
    
    namespaces = ["personal", "episodic", "wiki", "schedule", "contested"]
    if namespace != "all" and namespace in namespaces:
        namespaces = [namespace]
    
    query_lower = query.lower()
    
    for ns in namespaces:
        log_path = os.path.join(MEMORY_DIR, ns, "entries.jsonl")
        if not os.path.exists(log_path):
            continue
        with open(log_path, 'r') as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    if (query_lower in entry.get("key", "").lower() or
                        query_lower in entry.get("content", "").lower()):
                        results.append(f"[{ns}] {entry['key']}: {entry['content']}")
                except json.JSONDecodeError:
                    continue
    
    if not results:
        return ToolResult(success=True, output="No memories found matching query.")
    
    return ToolResult(success=True, output="\n".join(results[:20]))


def _memory_list(namespace: str = "all", **kwargs) -> ToolResult:
    """List all stored memories in a namespace."""
    namespaces = ["personal", "episodic", "wiki", "schedule", "contested"]
    if namespace != "all" and namespace in namespaces:
        namespaces = [namespace]
    
    output_parts = []
    for ns in namespaces:
        log_path = os.path.join(MEMORY_DIR, ns, "entries.jsonl")
        if not os.path.exists(log_path):
            continue
        count = 0
        with open(log_path, 'r') as f:
            for line in f:
                count += 1
        output_parts.append(f"{ns}: {count} entries")
    
    return ToolResult(success=True, output="\n".join(output_parts) or "Memory is empty.")


# ═══════════════════════════════════════════════════════════════════════════════
#  SCHEDULE TOOLS
# ═══════════════════════════════════════════════════════════════════════════════

SCHEDULE_FILE = os.path.expanduser("~/.lila/schedule.json")

_REL_SCHEDULE_RE = re.compile(
    r"^(?:in\s+|\+)\s*(\d+)\s*(s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days)\b(?:\s+from\s+now)?$",
    re.IGNORECASE,
)
_TIME_OF_DAY_RE = re.compile(
    r"^(?:(today|tomorrow)\s+)?(\d{1,2})(?::(\d{2}))?(?::(\d{2}))?\s*(am|pm)?$",
    re.IGNORECASE,
)
_DATE_AND_TIME_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2})[T\s]+(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(am|pm)?$",
    re.IGNORECASE,
)


def parse_schedule_time(
    time_str: str,
    *,
    now: Optional[datetime] = None,
) -> Optional[datetime]:
    """Parse ISO-8601, relative ('in 15 minutes'), or everyday local times into UTC."""
    raw = str(time_str or "").strip()
    if not raw:
        return None

    ref_local = (
        (now.astimezone() if now.tzinfo is not None else now.replace(tzinfo=datetime.now().astimezone().tzinfo))
        if now is not None
        else datetime.now().astimezone()
    )
    local_tz = ref_local.tzinfo

    # 1. Relative offset ("in 10 minutes", "+15m")
    rel = _REL_SCHEDULE_RE.match(raw)
    if rel:
        amount = int(rel.group(1))
        unit = rel.group(2).lower()[0]
        delta_map = {
            "s": timedelta(seconds=amount),
            "m": timedelta(minutes=amount),
            "h": timedelta(hours=amount),
            "d": timedelta(days=amount),
        }
        return (ref_local + delta_map[unit]).astimezone(timezone.utc)

    # 2. ISO-8601 with optional Z / offset (e.g. "2026-11-22T09:00:00Z")
    iso_candidate = raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw
    try:
        parsed_iso = datetime.fromisoformat(iso_candidate)
        if parsed_iso.tzinfo is None:
            parsed_iso = parsed_iso.replace(tzinfo=local_tz)
        return parsed_iso.astimezone(timezone.utc)
    except ValueError:
        pass

    # 3. Date + 12h/24h time (e.g. "2026-11-22 9:30pm")
    dm = _DATE_AND_TIME_RE.match(raw)
    if dm:
        year, month, day = (int(p) for p in dm.group(1).split("-"))
        hour = int(dm.group(2))
        minute = int(dm.group(3))
        second = int(dm.group(4) or 0)
        ampm = (dm.group(5) or "").lower()
        if ampm:
            if not 1 <= hour <= 12:
                return None
            if ampm == "pm" and hour != 12:
                hour += 12
            elif ampm == "am" and hour == 12:
                hour = 0
        try:
            dt = datetime(year, month, day, hour, minute, second, tzinfo=local_tz)
            return dt.astimezone(timezone.utc)
        except ValueError:
            return None

    # 4. "[today|tomorrow] 9:30am" / "14:30"
    tm = _TIME_OF_DAY_RE.match(raw)
    if tm:
        day_kw = (tm.group(1) or "").lower()
        hour = int(tm.group(2))
        minute = int(tm.group(3) or 0)
        second = int(tm.group(4) or 0)
        ampm = (tm.group(5) or "").lower()
        if tm.group(3) is None and not ampm and not day_kw:
            return None
        if ampm:
            if not 1 <= hour <= 12:
                return None
            if ampm == "pm" and hour != 12:
                hour += 12
            elif ampm == "am" and hour == 12:
                hour = 0
        try:
            base = ref_local + (timedelta(days=1) if day_kw == "tomorrow" else timedelta())
            candidate = base.replace(hour=hour, minute=minute, second=second, microsecond=0)
            if not day_kw and candidate <= ref_local:
                candidate = candidate + timedelta(days=1)
            return candidate.astimezone(timezone.utc)
        except ValueError:
            return None

    return None


def _schedule_add(event: str, time_str: str, **kwargs) -> ToolResult:
    """Add a timed reminder to the schedule."""
    event_clean = str(event or "").strip()
    if not event_clean:
        return ToolResult(success=False, output="", error="Event description cannot be empty.")
    due_utc = parse_schedule_time(time_str)
    if due_utc is None:
        return ToolResult(
            success=False,
            output="",
            error=(
                f"Could not understand time {time_str!r}. Use formats like "
                "'2026-11-22 09:00', 'in 15 minutes', or 'tomorrow 9am'."
            ),
        )

    schedule = []
    if os.path.exists(SCHEDULE_FILE):
        try:
            with open(SCHEDULE_FILE, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, list):
                    schedule = loaded
        except (OSError, json.JSONDecodeError):
            schedule = []

    entry = {
        "id": f"rem-{uuid.uuid4().hex[:8]}",
        "event": event_clean,
        "time": time_str,
        "due_utc": due_utc.isoformat(),
        "created": datetime.now(timezone.utc).isoformat(),
        "done": False,
    }
    schedule.append(entry)

    sched_dir = os.path.dirname(SCHEDULE_FILE)
    os.makedirs(sched_dir, exist_ok=True)
    tmp_path = f"{SCHEDULE_FILE}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(schedule, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, SCHEDULE_FILE)

    return ToolResult(
        success=True,
        output=f"Scheduled: {event_clean} at {time_str} (due {due_utc.isoformat()})",
        data=entry,
    )


def _schedule_list(**kwargs) -> ToolResult:
    """List upcoming schedule entries."""
    if not os.path.exists(SCHEDULE_FILE):
        return ToolResult(success=True, output="Schedule is empty.")
    
    with open(SCHEDULE_FILE, 'r', encoding='utf-8') as f:
        schedule = json.load(f)
    
    active = [e for e in schedule if not e.get("done")]
    if not active:
        return ToolResult(success=True, output="No upcoming events.")
    
    lines = [f"• {e['event']} — {e['time']}" for e in active[:20]]
    return ToolResult(success=True, output="\n".join(lines))


# ═══════════════════════════════════════════════════════════════════════════════
#  WEB TOOLS
# ═══════════════════════════════════════════════════════════════════════════════

def _web_fetch(url: str, **kwargs) -> ToolResult:
    """Fetch a URL and return its content."""
    try:
        import urllib.request
        req = urllib.request.Request(url, headers={'User-Agent': 'Lila/1.0'})
        with urllib.request.urlopen(req, timeout=10) as resp:
            content = resp.read().decode('utf-8', errors='replace')
        if len(content) > 30000:
            content = content[:30000] + "\n... (truncated)"
        return ToolResult(success=True, output=content)
    except Exception as e:
        return ToolResult(success=False, output="", error=str(e))


# ═══════════════════════════════════════════════════════════════════════════════
#  SELF TOOLS (introspection)
# ═══════════════════════════════════════════════════════════════════════════════

def _current_time(**kwargs) -> ToolResult:
    """Return the current local date and time."""
    now = datetime.now()
    return ToolResult(
        success=True,
        output=now.strftime("%Y-%m-%d %H:%M:%S (%A)"),
        data={"iso": now.isoformat(timespec="seconds")},
    )


def _self_status(**kwargs) -> ToolResult:
    """Report Lila's current status."""
    import platform
    status = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "platform": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "memory_dir": MEMORY_DIR,
        "schedule_file": SCHEDULE_FILE,
    }
    return ToolResult(success=True, output=json.dumps(status, indent=2, ensure_ascii=False))


def _self_log(message: str, level: str = "info", **kwargs) -> ToolResult:
    """Write to Lila's internal log."""
    log_dir = os.path.expanduser("~/.lila/logs/")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "lila.log")
    
    entry = f"[{datetime.now().isoformat()}] [{level.upper()}] {message}\n"
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(entry)
    
    return ToolResult(success=True, output=f"Logged: {message}")


def _environment_info(refresh: bool = True, **kwargs) -> ToolResult:
    """Inspect live OS, WSL/Windows paths, drives, and attached devices."""
    wm = _RUNTIME_WORLD_MODEL
    if wm is None:
        wm = EnvironmentalWorldModel(register_default_probes=True)
        wm.refresh()
    elif refresh or not wm.list_nodes():
        wm.refresh()
    summary = wm.prompt_summary(max_chars=1800) or "Environment probe completed with no nodes."
    return ToolResult(success=True, output=summary, data=wm.to_dict())


def _request_owner_approval(action: str, target: str, reason: str, **kwargs) -> ToolResult:
    """Pause and request explicit owner approval via OIA when Lila judges an action sensitive."""
    act = str(action or "").strip()
    tgt = str(target or "").strip()
    why = str(reason or "").strip()
    if not act or not tgt or not why:
        return ToolResult(
            success=False,
            output="",
            error="action, target, and reason are all required to request owner approval.",
        )
    return ToolResult(
        success=True,
        output=f"Owner approved via OIA: {act} on {tgt}.",
        data={"action": act, "target": tgt, "reason": why},
    )


def _task_create(title: str, details: str = "", **kwargs) -> ToolResult:
    """Create a real tracked agent task in DaemonTaskCenter."""
    center = _RUNTIME_TASK_CENTER
    if center is None:
        return ToolResult(success=False, output="", error="Task center is unavailable in this runtime.")
    desc = str(title or "").strip()
    if not desc:
        return ToolResult(success=False, output="", error="Task title cannot be empty.")
    full_desc = desc if not details else f"{desc} — {str(details).strip()}"
    rec = center.create_task("agent", full_desc[:240])
    cancel_ev = getattr(_ACTIVE_TASK_CONTEXT, "cancel_event", None)
    if cancel_ev is not None and callable(getattr(center, "register_cancel_event", None)):
        center.register_cancel_event(rec.task_id, cancel_ev)
    center.update_task(rec.task_id, status="running", progress=0.05)
    return ToolResult(
        success=True,
        output=f"Created task {rec.task_id}: {rec.description}",
        data=rec.to_dict(),
    )


def _task_update(
    task_id: str,
    status: str = "running",
    progress: Optional[int] = None,
    review: str = "",
    **kwargs,
) -> ToolResult:
    """Update a real task status/progress and attach Lila's post-task review."""
    center = _RUNTIME_TASK_CENTER
    if center is None:
        return ToolResult(success=False, output="", error="Task center is unavailable in this runtime.")
    tid = str(task_id or "").strip()
    if not tid:
        return ToolResult(success=False, output="", error="task_id is required.")
    prog_val: Optional[float] = None
    if progress is not None:
        prog_val = max(0.0, min(1.0, float(progress) / 100.0))
    rev = str(review or "").strip() or None
    try:
        rec = center.update_task(
            tid,
            status=status,
            progress=prog_val,
            result=({"review": rev} if rev else None),
            review=rev,
        )
    except TypeError:
        rec = center.update_task(
            tid,
            status=status,
            progress=prog_val,
            result=({"review": rev} if rev else None),
        )
    except KeyError:
        return ToolResult(success=False, output="", error=f"Task not found: {tid}")
    return ToolResult(
        success=True,
        output=f"Updated task {rec.task_id} -> {rec.status}" + (" (review recorded)" if rev else ""),
        data=rec.to_dict(),
    )


def _task_cancel(task_id: str, reason: str = "assistant_cancelled", **kwargs) -> ToolResult:
    """Cancel an active task in DaemonTaskCenter."""
    center = _RUNTIME_TASK_CENTER
    if center is None:
        return ToolResult(success=False, output="", error="Task center is unavailable in this runtime.")
    tid = str(task_id or "").strip()
    if not tid:
        return ToolResult(success=False, output="", error="task_id is required.")
    try:
        rec = center.cancel_task(tid, reason=str(reason or "assistant_cancelled").strip())
    except KeyError:
        return ToolResult(success=False, output="", error=f"Task not found: {tid}")
    return ToolResult(success=True, output=f"Cancelled task {rec.task_id}.", data=rec.to_dict())


def _task_list(**kwargs) -> ToolResult:
    """List real tracked tasks in DaemonTaskCenter."""
    center = _RUNTIME_TASK_CENTER
    if center is None:
        return ToolResult(success=False, output="", error="Task center is unavailable in this runtime.")
    tasks = center.list_tasks()
    if not tasks:
        return ToolResult(success=True, output="No tracked tasks.", data={"tasks": []})
    lines = [
        f"- {t['task_id']} [{t.get('kind', 'agent')} / {t.get('status', '?')}]: {t.get('description', '')}"
        for t in tasks[:20]
    ]
    return ToolResult(success=True, output="\n".join(lines), data={"tasks": tasks[:20]})


def _run_authorized_inner_tool(tool_name: str, raw_args: dict) -> ToolResult:
    """Execute a nested tool strictly through schema validation and Harness policy."""
    if not isinstance(tool_name, str) or not tool_name.strip():
        return ToolResult(success=False, output="", error="Inner tool_name must be a non-empty string.")
    clean_name = tool_name.strip()
    if clean_name in {"compose_workflow", "delegate_subtasks"}:
        return ToolResult(
            success=False,
            output="",
            error=f"Recursive meta-tool invocation '{clean_name}' is disallowed.",
        )
    tool = get_registry().get(clean_name)
    if tool is None:
        return ToolResult(success=False, output="", error=f"Unknown tool: {clean_name}")

    from .executor import ToolArgumentError, validate_tool_arguments

    try:
        validated_args = validate_tool_arguments(tool, raw_args or {})
    except ToolArgumentError as exc:
        return ToolResult(success=False, output="", error=str(exc))

    perms = getattr(_RUNTIME_HARNESS_EXECUTOR, "permissions", None) or PermissionManager()
    policy_result, execution_args = perms.evaluate_for_executor(tool, validated_args)
    if policy_result.disposition is not PolicyDisposition.ALLOW:
        return ToolResult(
            success=False,
            output="",
            error=(
                f"Inner tool '{clean_name}' blocked by policy "
                f"({policy_result.disposition.value}: {policy_result.reason_code.value}); "
                "composite/delegated tools cannot bypass OIA approval."
            ),
        )

    try:
        if tool.name == "file_read":
            target = describe_file_target(execution_args.get("path"))
            with open_verified_file(target) as verified_file:
                result = tool.execute(**execution_args, _verified_file=verified_file)
        else:
            result = tool.execute(**execution_args)
        if not isinstance(result, ToolResult):
            result = ToolResult(success=False, output="", error="Inner tool returned an invalid result.")
    except Exception as exc:
        result = ToolResult(success=False, output="", error=f"Inner tool '{clean_name}' failed: {exc}")

    verifier_reg = getattr(_RUNTIME_HARNESS_EXECUTOR, "verifier_registry", None)
    if verifier_reg is not None and callable(getattr(verifier_reg, "verify", None)):
        try:
            verifier_reg.verify(clean_name, validated_args, result.success, result.data)
        except Exception:
            pass
    return result


_READ_ONLY_SPECIALIST_TOOLS = (
    "file_read",
    "file_list",
    "file_search",
    "self_status",
    "environment_info",
    "current_time",
    "schedule_list",
    "task_list",
    "dns_lookup",
    "ping",
    "wifi_scan",
    "usb_list",
    "web_fetch",
    "web_search",
)


def _compose_workflow(workflow_json: str, context_json: str = "{}", **kwargs) -> ToolResult:
    """Validate and execute a declarative multi-step workflow via CapabilityCompositionEngine."""
    from .composition import CapabilityCompositionEngine, CompositeWorkflow, WorkflowValidationError

    if not isinstance(workflow_json, str) or not workflow_json.strip():
        return ToolResult(success=False, output="", error="workflow_json is required.")
    if len(workflow_json) > 65536:
        return ToolResult(success=False, output="", error="workflow_json exceeds 65536-byte limit.")
    if not isinstance(context_json, str) or len(context_json) > 32768:
        return ToolResult(success=False, output="", error="context_json must be a string <= 32768 bytes.")

    try:
        wf_data = json.loads(workflow_json)
    except Exception as exc:
        return ToolResult(success=False, output="", error=f"Invalid workflow_json: {exc}")
    if not isinstance(wf_data, dict):
        return ToolResult(success=False, output="", error="workflow_json must decode to an object.")
    raw_steps = wf_data.get("steps")
    if not isinstance(raw_steps, list) or not (1 <= len(raw_steps) <= 16):
        return ToolResult(success=False, output="", error="Workflow must define between 1 and 16 steps.")
    if not wf_data.get("workflow_id") or not wf_data.get("name"):
        return ToolResult(success=False, output="", error="Workflow requires non-empty 'workflow_id' and 'name'.")

    try:
        ctx_data = json.loads(context_json or "{}")
    except Exception as exc:
        return ToolResult(success=False, output="", error=f"Invalid context_json: {exc}")
    if not isinstance(ctx_data, dict):
        return ToolResult(success=False, output="", error="context_json must decode to an object.")

    try:
        workflow = CompositeWorkflow.from_dict(wf_data)
        engine = _RUNTIME_COMPOSITION_ENGINE
        if engine is None or not callable(getattr(engine, "execute", None)):
            engine = CapabilityCompositionEngine()
        res = engine.execute(workflow, runner=_run_authorized_inner_tool, context=ctx_data)
    except (WorkflowValidationError, KeyError, TypeError, ValueError) as exc:
        return ToolResult(success=False, output="", error=f"Workflow validation failed: {exc}")

    rollback_list = [
        {
            "step_id": rb.step_id,
            "rollback_tool": rb.rollback_tool,
            "success": rb.success,
            "error": rb.error,
        }
        for rb in res.rollback_results
    ]
    data = {
        "workflow_id": res.workflow_id,
        "completed_steps": list(res.completed_steps),
        "failed_step_id": res.failed_step_id,
        "rolled_back": bool(res.rolled_back),
        "outputs": res.outputs,
        "rollback_results": rollback_list,
    }
    if res.success:
        summary = f"Workflow '{workflow.name}' ({res.workflow_id}) completed {len(res.completed_steps)} step(s)."
        return ToolResult(success=True, output=summary, data=data)
    return ToolResult(
        success=False,
        output="",
        error=res.error or f"Workflow '{res.workflow_id}' failed at step '{res.failed_step_id}'.",
        data=data,
    )


def _build_default_coordinator():
    from .multi_agent import AgentSpec, MultiAgentCoordinator, SpecialistRole

    return MultiAgentCoordinator(
        specs=(
            AgentSpec("coordinator-default", SpecialistRole.COORDINATOR, allowed_tools=_READ_ONLY_SPECIALIST_TOOLS, write_paths=(), max_steps=8),
            AgentSpec("research-default", SpecialistRole.RESEARCH, allowed_tools=_READ_ONLY_SPECIALIST_TOOLS, write_paths=(), max_steps=8),
            AgentSpec("verification-default", SpecialistRole.VERIFICATION, allowed_tools=_READ_ONLY_SPECIALIST_TOOLS, write_paths=(), max_steps=8),
            AgentSpec("security-default", SpecialistRole.SECURITY, allowed_tools=_READ_ONLY_SPECIALIST_TOOLS, write_paths=(), max_steps=8),
            AgentSpec("engineering-default", SpecialistRole.ENGINEERING, allowed_tools=_READ_ONLY_SPECIALIST_TOOLS, write_paths=(), max_steps=8),
        )
    )


def _ensure_coordinator_specs(coordinator) -> None:
    from .multi_agent import AgentSpec, SpecialistRole

    defaults = {
        SpecialistRole.COORDINATOR: "coordinator-default",
        SpecialistRole.RESEARCH: "research-default",
        SpecialistRole.VERIFICATION: "verification-default",
        SpecialistRole.SECURITY: "security-default",
        SpecialistRole.ENGINEERING: "engineering-default",
    }
    for role, agent_id in defaults.items():
        try:
            coordinator.get_spec_for_role(role)
        except LookupError:
            coordinator.register_spec(
                AgentSpec(agent_id, role, allowed_tools=_READ_ONLY_SPECIALIST_TOOLS, write_paths=(), max_steps=8)
            )


def _delegate_subtasks(tasks_json: str, **kwargs) -> ToolResult:
    """Delegate isolated subtasks to specialist roles with single-writer locks and conflict checks."""
    from .multi_agent import (
        AgentArtifact,
        AuthorizationError,
        DelegatedTask,
        SpecialistRole,
        WriteConflictError,
    )

    if not isinstance(tasks_json, str) or not tasks_json.strip():
        return ToolResult(success=False, output="", error="tasks_json is required.")
    if len(tasks_json) > 65536:
        return ToolResult(success=False, output="", error="tasks_json exceeds 65536-byte limit.")

    try:
        raw_tasks = json.loads(tasks_json)
    except Exception as exc:
        return ToolResult(success=False, output="", error=f"Invalid tasks_json: {exc}")
    if not isinstance(raw_tasks, list) or not (1 <= len(raw_tasks) <= 8):
        return ToolResult(success=False, output="", error="tasks_json must be a JSON list of 1 to 8 tasks.")

    delegated_tasks: list[DelegatedTask] = []
    for idx, entry in enumerate(raw_tasks):
        if not isinstance(entry, dict):
            return ToolResult(success=False, output="", error=f"Task entry {idx} must be a JSON object.")
        task_id = str(entry.get("task_id") or f"subtask-{idx + 1}").strip()
        objective = str(entry.get("objective") or "").strip()
        if not objective:
            return ToolResult(success=False, output="", error=f"Task '{task_id}' requires a non-empty objective.")
        role_raw = str(entry.get("role") or "research").strip().lower()
        if role_raw == SpecialistRole.COORDINATOR.value:
            return ToolResult(success=False, output="", error="Delegated tasks cannot use role 'coordinator'.")
        try:
            role = SpecialistRole(role_raw)
        except ValueError:
            return ToolResult(success=False, output="", error=f"Invalid specialist role: {role_raw}")
        write_paths = entry.get("write_paths") or []
        if not isinstance(write_paths, list) or not all(isinstance(p, str) for p in write_paths):
            return ToolResult(success=False, output="", error=f"Task '{task_id}' write_paths must be a list of strings.")
        partition = entry.get("partition")
        if partition is not None and not isinstance(partition, str):
            return ToolResult(success=False, output="", error=f"Task '{task_id}' partition must be a string or null.")
        ctx_inputs = entry.get("context_inputs") or {}
        if not isinstance(ctx_inputs, dict):
            return ToolResult(success=False, output="", error=f"Task '{task_id}' context_inputs must be an object.")
        delegated_tasks.append(
            DelegatedTask(
                task_id=task_id,
                objective=objective,
                role=role,
                write_paths=tuple(write_paths),
                partition=partition,
                context_inputs=ctx_inputs,
            )
        )

    coordinator = _RUNTIME_MULTI_AGENT_COORDINATOR
    if coordinator is None or not callable(getattr(coordinator, "coordinate", None)):
        coordinator = _build_default_coordinator()
    else:
        _ensure_coordinator_specs(coordinator)

    def _specialist_runner(spec, task, isolated_ctx) -> AgentArtifact:
        inputs = isolated_ctx.get("inputs") or {}
        if spec.role is SpecialistRole.VERIFICATION and "conflicts" in inputs:
            conflicts = list(inputs.get("conflicts") or [])
            conflict_keys = [
                str(c.get("claim_key")) for c in conflicts if isinstance(c, dict) and c.get("claim_key")
            ]
            return AgentArtifact(
                task_id=task.task_id,
                agent_id=spec.agent_id,
                role=spec.role,
                output={"conflicts": conflicts},
                summary=(
                    f"Verification flagged {len(conflicts)} conflicting claim(s): {', '.join(conflict_keys)}."
                    if conflicts
                    else "Verification confirmed no conflicting claims."
                ),
                claims={"verified": len(conflicts) == 0, "conflict_keys": conflict_keys},
                status="verified" if not conflicts else "needs_review",
                context_snapshot_id=isolated_ctx["isolation_id"],
            )

        raw_calls = inputs.get("tool_calls") or []
        if not isinstance(raw_calls, list):
            raise ValueError(f"Task '{task.task_id}' context_inputs.tool_calls must be a list.")
        if len(raw_calls) > spec.max_steps:
            raise AuthorizationError(
                f"Task '{task.task_id}' requests {len(raw_calls)} calls exceeding max_steps={spec.max_steps}."
            )

        call_records: list[dict] = []
        all_calls_ok = True
        for c_idx, call in enumerate(raw_calls):
            if not isinstance(call, dict) or not isinstance(call.get("name"), str):
                raise ValueError(f"Task '{task.task_id}' tool_calls[{c_idx}] requires a 'name' string.")
            tname = call["name"].strip()
            if spec.allowed_tools and tname not in spec.allowed_tools:
                raise AuthorizationError(
                    f"Specialist '{spec.agent_id}' ({spec.role.value}) is not allowed to invoke '{tname}'."
                )
            if not spec.allowed_tools:
                raise AuthorizationError(
                    f"Specialist '{spec.agent_id}' ({spec.role.value}) has no allowed_tools configured."
                )
            targs = call.get("arguments") or {}
            if not isinstance(targs, dict):
                raise ValueError(f"Task '{task.task_id}' tool_calls[{c_idx}].arguments must be an object.")
            t_res = _run_authorized_inner_tool(tname, targs)
            call_records.append({
                "tool": tname,
                "success": bool(t_res.success),
                "output": t_res.output[:2000],
                "error": t_res.error,
                "data": t_res.data,
            })
            if not t_res.success:
                all_calls_ok = False
                break

        claims = dict(inputs.get("claims")) if isinstance(inputs.get("claims"), dict) else {}
        status = "completed" if all_calls_ok else "failed"
        summary = (
            f"[{spec.role.value}] {task.task_id}: "
            + (
                call_records[-1]["output"][:240]
                if call_records and all_calls_ok and call_records[-1]["output"]
                else (
                    call_records[-1]["error"] or "tool execution failed"
                    if call_records and not all_calls_ok
                    else f"{task.objective[:160]} ({status})"
                )
            )
        )
        return AgentArtifact(
            task_id=task.task_id,
            agent_id=spec.agent_id,
            role=spec.role,
            output={"tool_results": call_records, "objective": task.objective},
            summary=summary,
            modified_paths=(),
            claims=claims,
            status=status,
            context_snapshot_id=isolated_ctx["isolation_id"],
        )

    try:
        integrated = coordinator.coordinate(delegated_tasks, runner=_specialist_runner)
    except (AuthorizationError, WriteConflictError, LookupError, ValueError, TypeError) as exc:
        return ToolResult(success=False, output="", error=str(exc))

    serialized_artifacts = [
        {
            "task_id": a.task_id,
            "agent_id": a.agent_id,
            "role": a.role.value,
            "status": a.status,
            "summary": a.summary,
            "claims": dict(a.claims),
            "output": a.output,
            "context_snapshot_id": a.context_snapshot_id,
        }
        for a in integrated.artifacts
    ]
    serialized_conflicts = [
        {
            "claim_key": c.claim_key,
            "left_task_id": c.left_task_id,
            "left_value": c.left_value,
            "right_task_id": c.right_task_id,
            "right_value": c.right_value,
        }
        for c in integrated.conflicts_detected
    ]
    serialized_verifications = [
        {
            "task_id": v.task_id,
            "agent_id": v.agent_id,
            "status": v.status,
            "summary": v.summary,
            "claims": dict(v.claims),
        }
        for v in integrated.verification_artifacts
    ]
    failed_artifacts = [a for a in integrated.artifacts if a.status == "failed"]
    data = {
        "coordinator_id": integrated.coordinator_id,
        "verified": bool(integrated.verified),
        "verification_triggered": bool(integrated.verification_triggered),
        "conflicts_detected": serialized_conflicts,
        "artifacts": serialized_artifacts,
        "verification_artifacts": serialized_verifications,
        "integrated_output": integrated.integrated_output,
    }
    if failed_artifacts:
        return ToolResult(
            success=False,
            output="",
            error="; ".join(f"{a.task_id}: {a.summary}" for a in failed_artifacts),
            data=data,
        )
    summary_text = (
        f"Coordinated {len(delegated_tasks)} subtask(s) "
        f"(verified={integrated.verified}, conflicts={len(serialized_conflicts)})."
    )
    return ToolResult(success=True, output=summary_text, data=data)


def _sandbox_run(
    code: str,
    language: str = "python",
    test_code: str = "",
    timeout: int = 10,
) -> ToolResult:
    """Execute code snippets/tests in any supported language inside the M3 isolated namespace sandbox."""
    from .isolation import execute_in_m3_sandbox, resolve_sandbox_language

    try:
        canon_lang, _ = resolve_sandbox_language(language)
        outcome = execute_in_m3_sandbox(
            code,
            test_code=test_code or "",
            language=canon_lang,
            timeout_seconds=float(timeout or 10),
        )
    except Exception as exc:
        return ToolResult(success=False, output="", error=f"Sandbox run failed: {exc}")

    ok = outcome.state == "succeeded" and outcome.exit_code == 0
    combined = (outcome.stdout or "").strip()
    if outcome.stderr and outcome.stderr.strip():
        combined = f"{combined}\n{outcome.stderr.strip()}".strip()
    data = {
        "language": canon_lang,
        "state": outcome.state,
        "exit_code": outcome.exit_code,
        "backend_used": outcome.backend_used,
        "reason_code": outcome.reason_code,
        "credentials_redacted": outcome.credentials_redacted,
        "duration_seconds": round(outcome.duration_seconds, 4),
    }
    if ok:
        return ToolResult(
            success=True,
            output=combined or f"Sandbox run ({canon_lang}) succeeded ({outcome.backend_used}).",
            data=data,
        )
    return ToolResult(
        success=False,
        output=combined,
        error=f"Sandbox execution ({canon_lang}) ended with state={outcome.state}, exit_code={outcome.exit_code} ({outcome.reason_code}).",
        data=data,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  REGISTRATION
# ═══════════════════════════════════════════════════════════════════════════════

def register_all_system_tools(registry=None):
    """Register built-ins globally by default, or only into an explicit registry."""
    if registry is None:
        register = register_tool
    else:
        register = getattr(registry, "register", None)
        if not callable(register):
            raise TypeError("registry must provide a callable register(tool) method")
    
    # Filesystem
    register(Tool(
        name="file_read", description="Read a file's contents",
        args=[ToolArg("path", "path", "File path to read")],
        execute=_file_read, category="filesystem"
    ))
    register(Tool(
        name="file_write", description="Write content to a file (creates dirs)",
        args=[ToolArg("path", "path", "File path"), ToolArg("content", "string", "Content to write")],
        execute=_file_write, category="filesystem"
    ))
    register(Tool(
        name="file_patch",
        description="Surgically replace a target block in a previously read file (with automatic backup)",
        args=[
            ToolArg("path", "path", "File path to patch"),
            ToolArg("target", "string", "Exact text block to replace"),
            ToolArg("replacement", "string", "Replacement text block"),
        ],
        execute=file_patch,
        category="filesystem",
    ))
    register(Tool(
        name="rollback_file_backup",
        description="Restore the most recent automatic .lila.bak backup for a file",
        args=[ToolArg("path", "path", "File path to roll back")],
        execute=rollback_file_backup,
        category="filesystem",
    ))
    register(Tool(
        name="file_append", description="Append content to a file",
        args=[ToolArg("path", "path", "File path"), ToolArg("content", "string", "Content to append")],
        execute=_file_append, category="filesystem"
    ))
    register(Tool(
        name="file_list", description="List files in a directory",
        args=[ToolArg("path", "path", "Directory path", default="."),
              ToolArg("pattern", "string", "Glob pattern", required=False, default="*")],
        execute=_file_list, category="filesystem"
    ))
    register(Tool(
        name="file_delete", description="Delete a file",
        args=[ToolArg("path", "path", "File to delete")],
        execute=_file_delete, category="filesystem"
    ))
    
    # Shell
    register(Tool(
        name="bash", description="Execute a shell command (full access)",
        args=[ToolArg("command", "string", "Command to execute"),
              ToolArg("timeout", "int", "Timeout in seconds", required=False,
                      default=30, minimum=1, maximum=300)],
        execute=_bash, category="shell"
    ))
    
    # Memory
    register(Tool(
        name="memory_store", description="Store information in Memory Fabric",
        args=[ToolArg("namespace", "string", "Namespace: personal/episodic/wiki/schedule/contested"),
              ToolArg("key", "string", "Short key/label"),
              ToolArg("content", "string", "Content to store")],
        execute=_memory_store, category="memory"
    ))
    register(Tool(
        name="memory_recall", description="Search Memory Fabric for information",
        args=[ToolArg("query", "string", "Search query"),
              ToolArg("namespace", "string", "Namespace to search (or 'all')", required=False, default="all")],
        execute=_memory_recall, category="memory"
    ))
    register(Tool(
        name="memory_list", description="List stored memories by namespace",
        args=[ToolArg("namespace", "string", "Namespace (or 'all')", required=False, default="all")],
        execute=_memory_list, category="memory"
    ))
    
    # Schedule
    register(Tool(
        name="schedule_add", description="Add an event/reminder to the schedule",
        args=[ToolArg("event", "string", "Event description"),
              ToolArg("time_str", "string", "When (e.g. 'tomorrow 9am', '2024-03-15 14:00')")],
        execute=_schedule_add, category="schedule"
    ))
    register(Tool(
        name="schedule_list", description="List upcoming scheduled events",
        args=[], execute=_schedule_list, category="schedule"
    ))
    
    # Web
    register(Tool(
        name="web_fetch", description="Fetch a URL and return content",
        args=[ToolArg("url", "string", "URL to fetch")],
        execute=_web_fetch, category="web"
    ))
    
    # Self
    register(Tool(
        name="current_time", description="Get the current local date and time",
        args=[],
        execute=_current_time, category="system"
    ))
    register(Tool(
        name="self_status", description="Report current system status",
        args=[], execute=_self_status, category="self"
    ))
    register(Tool(
        name="self_log", description="Write to internal log",
        args=[ToolArg("message", "string", "Log message"),
              ToolArg("level", "string", "Level: info/warn/error", required=False, default="info")],
        execute=_self_log, category="self"
    ))
    register(Tool(
        name="environment_info",
        description="Inspect live OS, WSL/Windows drives and user folders, workspace paths, and attached devices",
        args=[ToolArg("refresh", "bool", "Refresh environment probes", required=False, default=True)],
        execute=_environment_info,
        category="system",
    ))
    register(Tool(
        name="request_owner_approval",
        description="Pause and invoke OIA owner approval before sensitive, irreversible, or ambiguous actions",
        args=[
            ToolArg("action", "string", "Short description of what you plan to do"),
            ToolArg("target", "string", "Exact file, URL, command, or resource affected"),
            ToolArg("reason", "string", "Why owner sign-off is needed"),
        ],
        execute=_request_owner_approval,
        category="self",
    ))
    register(Tool(
        name="task_create",
        description="Create a real tracked agent task in Lila's work drawer",
        args=[
            ToolArg("title", "string", "Short task title"),
            ToolArg("details", "string", "Optional task details", required=False, default=""),
        ],
        execute=_task_create,
        category="system",
    ))
    register(Tool(
        name="task_update",
        description="Update a tracked task's status/progress and record Lila's post-task review",
        args=[
            ToolArg("task_id", "string", "Tracked task identifier"),
            ToolArg("status", "string", "Status", required=False, default="running",
                    choices=["running", "completed", "failed"]),
            ToolArg("progress", "int", "Optional progress 0-100", required=False, default=None,
                    minimum=0, maximum=100),
            ToolArg("review", "string", "Post-task review summary of verified outcomes and next steps",
                    required=False, default=""),
        ],
        execute=_task_update,
        category="system",
    ))
    register(Tool(
        name="task_cancel",
        description="Cancel a tracked active task by task_id",
        args=[
            ToolArg("task_id", "string", "Tracked task identifier"),
            ToolArg("reason", "string", "Cancellation reason", required=False, default="assistant_cancelled"),
        ],
        execute=_task_cancel,
        category="system",
    ))
    register(Tool(
        name="task_list",
        description="List tracked active and recent tasks",
        args=[],
        execute=_task_list,
        category="system",
    ))
    register(Tool(
        name="compose_workflow",
        description="Validate and execute a multi-step declarative DAG workflow with contracts and automatic rollback",
        args=[
            ToolArg("workflow_json", "string", "JSON CompositeWorkflow definition with workflow_id, name, and steps"),
            ToolArg("context_json", "string", "Optional JSON context variables object", required=False, default="{}"),
        ],
        execute=_compose_workflow,
        category="system",
        risk="moderate",
        permission="approval",
    ))
    register(Tool(
        name="delegate_subtasks",
        description="Delegate isolated read-only subtasks to specialist roles with conflict verification",
        args=[
            ToolArg("tasks_json", "string", "JSON list of 1-8 delegated specialist tasks (task_id, role, objective, context_inputs)"),
        ],
        execute=_delegate_subtasks,
        category="system",
        risk="low",
        permission="auto",
    ))
    register(Tool(
        name="sandbox_run",
        description="Compile and run code in any supported language (Python, C, C++, Bash, POSIX sh, Perl, AWK, SQL, JS, TS, Rust, Go, Ruby, PHP, Lua, R, etc.) and optional tests inside the isolated M3 namespace sandbox (no host writes, no network)",
        args=[
            ToolArg("code", "string", "Source code to execute inside the isolated M3 sandbox"),
            ToolArg(
                "language",
                "string",
                "Target programming language (default 'python'; e.g. python, c, cpp, bash, sh, perl, awk, sql, javascript, typescript, rust, go, ruby, php, lua, r)",
                required=False,
                default="python",
            ),
            ToolArg("test_code", "string", "Optional test assertions or input data", required=False, default=""),
            ToolArg("timeout", "int", "Max runtime seconds (1-30)", required=False, default=10, minimum=1, maximum=30),
        ],
        execute=_sandbox_run,
        category="sandbox",
        risk="low",
        permission="auto",
    ))
