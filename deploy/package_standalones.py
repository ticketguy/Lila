#!/usr/bin/env python3
"""
Unified Modular Registry & Standalone Exporter for Lila (`deploy/package_standalones.py`).

How Lila's Architecture Works (One Unified System + Plug-and-Play Standalones):
  - In your master `ticketguy` repository (and on this PC), every component is
    already connected and running together as ONE unified system:
      [Windows Lila Island] <--mTLS--> [LilaDaemon / OIA / vTalks]
                                              |
                                         [LilaCore]
                                         /        \
               [CapabilityEngine + Harness]      [Lila ASI v2.4 Engine]

  - At the same time, each major subsystem has a zero-coupling boundary so you
    can export any single component (or all of them) into `dist/<component>/`
    as a self-contained open-source repository ready to push to `ticketlabs`!

Usage:
  python3 deploy/package_standalones.py --status
  python3 deploy/package_standalones.py --target lila-asi
  python3 deploy/package_standalones.py --target lila-capability-engine
  python3 deploy/package_standalones.py --target lila-vtalks
  python3 deploy/package_standalones.py --target lila-oia
  python3 deploy/package_standalones.py --target all
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


REPO_ROOT = Path(__file__).resolve().parents[1]
DIST_ROOT = REPO_ROOT / "dist"


MODULES: Dict[str, Dict[str, str]] = {
    "lila-asi": {
        "title": "Lila ASI v2.4 Inference Engine & SDK",
        "source_path": "engine/asi/ + src/core/asi_backend.py",
        "connected_via": "LilaCore -> AsiRuntime (ctypes to liblila_asi.so, E05 v2 ToolRegistry bridge, E06 State Tree)",
        "standalone_dist": "dist/lila-asi-linux-x86_64",
        "description": "Standalone C11 + Python .asi cartridge runtime (Sieve 1bit1024 lm_head, E05 v2 Sparse Grammar, E06 CoW State Tree & WAL, asi-cli).",
    },
    "lila-capability-engine": {
        "title": "Lila Capability Engine (Skills, Bundles, Lazy Schemas & Runtime Synthesis)",
        "source_path": "src/capability_engine/",
        "connected_via": "LilaCore.capability_engine + HarnessCapabilityAdapter + CoreContextAdapter",
        "standalone_dist": "dist/lila-capability-engine",
        "description": "Zero-dependency Python capability & skill orchestration engine with lazy tool loading, M3 sandboxed tool creation, and A/B evolution gating.",
    },
    "lila-vtalks": {
        "title": "vTalks Local Speech-to-Text & Streaming EdgeGuard",
        "source_path": "src/vtalks/",
        "connected_via": "LilaDaemon /voice/* endpoints & lila.py --voice -> LilaVoice / ParakeetTranscriber",
        "standalone_dist": "dist/lila-vtalks",
        "description": "Local CPU Parakeet speech-to-text wrapper (libparakeet.so / parakeet-cli) with PulseStream & EdgeGuard stabilization.",
    },
    "lila-oia": {
        "title": "OIA (Owner Identity & Challenge-Bound Authentication)",
        "source_path": "src/oia/",
        "connected_via": "LilaDaemon OIADaemonHarness & Harness PermissionManager approval tokens",
        "standalone_dist": "dist/lila-oia",
        "description": "Argon2id + AES-256-GCM local owner identity store and challenge-bound HMAC proof verifier.",
    },
    "lila-island": {
        "title": "Lila Island & Screen Overlay (Windows .NET 10 Desktop UI)",
        "source_path": "windows/Lila.Desktop.Core/ + windows/Lila.Desktop/",
        "connected_via": "LilaApiClient over mTLS (https://127.0.0.1:8765) + SSE /events/stream",
        "standalone_dist": "dist/LilaIsland-win-x64 (via deploy/windows/Package-LilaIsland.ps1)",
        "description": "Translucent Windows Dynamic Island, click-through screen cards, work drawer, and global push-to-talk hotkey listener.",
    },
    "lila-hub": {
        "title": "Lila Hub Connector Board (Snap-Together Spine for TicketLabs Standalones)",
        "source_path": "deploy/package_standalones.py (generates lila_hub/connector.py)",
        "connected_via": "LilaHub.connect() -> auto-discovers lila_asi, capability_engine, vtalks, oia",
        "standalone_dist": "dist/lila-hub",
        "description": "Zero-dependency open-source connector board so TicketLabs users can snap any combination of standalone packages into one unified runtime.",
    },
}


def print_system_architecture_and_status() -> int:
    print("=============================================================================")
    print("  LILA UNIFIED ARCHITECTURE & PLUG-AND-PLAY STANDALONE REGISTRY")
    print("=============================================================================")
    print("  Master Private Repo (`ticketguy`) : All components connected as ONE system")
    print("  Public Open-Source (`ticketlabs`) : Export any component below to `dist/`")
    print("-----------------------------------------------------------------------------\n")

    # Check live daemon & promoted ASI binary
    asi_so = REPO_ROOT / "engine" / "asi" / "liblila_asi.so"
    asi_status = "READY" if asi_so.is_file() else "MISSING"
    try:
        svc = subprocess.run(
            ["systemctl", "--user", "is-active", "lila.service"],
            capture_output=True,
            text=True,
            timeout=3,
        ).stdout.strip()
    except Exception:
        svc = "unknown"

    print(f"  Live Unified System Status on This PC:")
    print(f"    • lila.service (mTLS Daemon) : {svc}")
    print(f"    • Promoted liblila_asi.so    : {asi_status} ({asi_so})")
    print()

    for idx, (slug, info) in enumerate(MODULES.items(), 1):
        dist_path = REPO_ROOT / info["standalone_dist"].split(" ")[0]
        packaged = "PACKAGED" if dist_path.exists() else "not packaged yet"
        print(f"  [{idx}] {slug} — {info['title']}")
        print(f"      • Source in Unified Repo : {info['source_path']}")
        print(f"      • How It Plugs Into Lila : {info['connected_via']}")
        print(f"      • Standalone Export Path : {info['standalone_dist']} [{packaged}]")
        print(f"      • Summary                : {info['description']}\n")

    return 0


def package_capability_engine() -> Path:
    out_dir = DIST_ROOT / "lila-capability-engine"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    pkg_dir = out_dir / "src" / "capability_engine"
    pkg_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        REPO_ROOT / "src" / "capability_engine",
        pkg_dir,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    tests_dir = out_dir / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    if (REPO_ROOT / "tests" / "test_capability_engine.py").is_file():
        shutil.copy2(REPO_ROOT / "tests" / "test_capability_engine.py", tests_dir / "test_capability_engine.py")

    (out_dir / "pyproject.toml").write_text(
        '[build-system]\nrequires = ["setuptools>=64"]\nbuild-backend = "setuptools.build_meta"\n\n'
        '[project]\nname = "lila-capability-engine"\nversion = "1.0.0"\n'
        'description = "Standalone Capability & Skill Orchestration Engine with Lazy Tool Schemas and A/B Evolution"\n'
        'readme = "README.md"\nrequires-python = ">=3.10"\nlicense = {text = "Apache-2.0"}\n'
        'authors = [{name = "TicketLabs"}]\ndependencies = []\n\n'
        '[tool.setuptools.packages.find]\nwhere = ["src"]\n',
        encoding="utf-8",
    )
    readme_src = REPO_ROOT / "docs" / "CAPABILITY_ENGINE_SPEC.md"
    if readme_src.is_file():
        shutil.copy2(readme_src, out_dir / "README.md")
    else:
        (out_dir / "README.md").write_text("# Lila Capability Engine (`lila-capability-engine`)\n", encoding="utf-8")
    print(f"✅ Packaged standalone Capability Engine to: {out_dir}")
    return out_dir


def package_vtalks() -> Path:
    out_dir = DIST_ROOT / "lila-vtalks"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    pkg_dir = out_dir / "src" / "vtalks"
    pkg_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        REPO_ROOT / "src" / "vtalks",
        pkg_dir,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (out_dir / "pyproject.toml").write_text(
        '[build-system]\nrequires = ["setuptools>=64"]\nbuild-backend = "setuptools.build_meta"\n\n'
        '[project]\nname = "lila-vtalks"\nversion = "1.0.0"\n'
        'description = "Standalone Local Parakeet Speech-to-Text & Streaming EdgeGuard"\n'
        'readme = "README.md"\nrequires-python = ">=3.10"\nlicense = {text = "Apache-2.0"}\n'
        'authors = [{name = "TicketLabs"}]\ndependencies = ["numpy"]\n\n'
        '[tool.setuptools.packages.find]\nwhere = ["src"]\n',
        encoding="utf-8",
    )
    readme_src = REPO_ROOT / "docs" / "VTALKS.md"
    if readme_src.is_file():
        shutil.copy2(readme_src, out_dir / "README.md")
    else:
        (out_dir / "README.md").write_text("# Lila vTalks (`lila-vtalks`)\n", encoding="utf-8")
    print(f"✅ Packaged standalone vTalks to: {out_dir}")
    return out_dir


def package_oia() -> Path:
    out_dir = DIST_ROOT / "lila-oia"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    pkg_dir = out_dir / "src" / "oia"
    pkg_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        REPO_ROOT / "src" / "oia",
        pkg_dir,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (out_dir / "pyproject.toml").write_text(
        '[build-system]\nrequires = ["setuptools>=64"]\nbuild-backend = "setuptools.build_meta"\n\n'
        '[project]\nname = "lila-oia"\nversion = "1.0.0"\n'
        'description = "Standalone Owner Identity & Challenge-Bound Authentication (Argon2id + AES-256-GCM)"\n'
        'readme = "README.md"\nrequires-python = ">=3.10"\nlicense = {text = "Apache-2.0"}\n'
        'authors = [{name = "TicketLabs"}]\ndependencies = ["argon2-cffi>=23.1.0", "cryptography>=42.0.0"]\n\n'
        '[tool.setuptools.packages.find]\nwhere = ["src"]\n',
        encoding="utf-8",
    )
    readme_src = REPO_ROOT / "docs" / "OIA.md"
    if readme_src.is_file():
        shutil.copy2(readme_src, out_dir / "README.md")
    else:
        (out_dir / "README.md").write_text("# Lila OIA (`lila-oia`)\n", encoding="utf-8")
    print(f"✅ Packaged standalone OIA to: {out_dir}")
    return out_dir


LILA_HUB_INIT_PY = '''"""
lila_hub — The Open-Source Connector Board for TicketLabs Standalone Packages

Snaps together any installed combination of TicketLabs packages into one unified runtime:
  - `lila-asi`               (ASI v2.4 C11 + Python inference engine)
  - `lila-capability-engine` (Skills, CapabilityBundles, lazy tool schemas, A/B evolution)
  - `lila-vtalks`            (Local Parakeet speech-to-text)
  - `lila-oia`               (Argon2id + AES-256-GCM Owner Identity & Auth)
  - Any custom LLM callable or OpenAI/llama-cpp-python backend
"""

from .connector import ConnectedComponents, LilaHub

__all__ = ["ConnectedComponents", "LilaHub"]
'''


LILA_HUB_CONNECTOR_PY = '''"""
LilaHub Connector Board — auto-discovers and wires TicketLabs standalone modules together.
Works with 1 module, 2 modules, or all 5 modules installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence


def _auto_extend_sys_path(extra_search_dirs: Optional[Sequence[str | Path]] = None) -> List[str]:
    """
    Search common sibling, dist/, home, and LILA_PACKAGES_DIR locations on the device
    so TicketLabs standalone folders are found even if the user only downloaded/cloned
    them without running `pip install`.
    """
    candidates: List[Path] = []
    if extra_search_dirs:
        for d in extra_search_dirs:
            if d:
                candidates.append(Path(d).expanduser())

    env_dirs = os.environ.get("LILA_PACKAGES_DIR", "").strip()
    if env_dirs:
        for part in env_dirs.split(os.pathsep):
            if part.strip():
                candidates.append(Path(part.strip()).expanduser())

    here = Path(__file__).resolve().parent
    # Relative to lila_hub/connector.py (e.g. inside dist/lila-hub/src/lila_hub)
    for root in (
        here.parents[2],              # e.g. dist/ or parent directory of cloned repos
        here.parents[3],              # e.g. repo root above dist/
        Path.cwd(),
        Path.cwd() / "dist",
        Path.home() / "ticketlabs",
        Path.home() / ".local" / "share" / "lila" / "packages",
    ):
        if not root.is_dir():
            continue
        candidates.extend([
            root,
            root / "lila-asi-linux-x86_64" / "python",
            root / "lila-asi" / "python",
            root / "lila-capability-engine" / "src",
            root / "lila-vtalks" / "src",
            root / "lila-oia" / "src",
        ])

    added: List[str] = []
    for c in candidates:
        try:
            resolved = str(c.resolve())
        except OSError:
            continue
        if os.path.isdir(resolved) and resolved not in sys.path:
            sys.path.insert(0, resolved)
            added.append(resolved)
    return added


def _auto_find_asi_model(explicit_path: Optional[str] = None) -> Optional[str]:
    """Locate an .asi cartridge from an explicit path, LILA_ASI_PATH, or standard device folders."""
    search_files: List[Path] = []
    if explicit_path:
        p = Path(explicit_path).expanduser()
        if p.is_file():
            return str(p.resolve())
        search_files.append(p)

    env_model = os.environ.get("LILA_ASI_PATH", "").strip()
    if env_model:
        p = Path(env_model).expanduser()
        if p.is_file():
            return str(p.resolve())

    search_dirs = [
        Path.cwd(),
        Path.cwd() / "models",
        Path.home() / ".lila" / "models",
        Path.home() / ".lila",
        Path.home() / "models",
        Path("/tmp"),
    ]
    if explicit_path:
        fname = Path(explicit_path).name
        for d in search_dirs:
            cand = d / fname
            if cand.is_file():
                return str(cand.resolve())

    for d in search_dirs:
        if not d.is_dir():
            continue
        for cand in sorted(d.glob("*.asi")):
            if cand.is_file():
                return str(cand.resolve())
    return explicit_path


@dataclass
class ConnectedComponents:
    asi_runtime: Optional[Any] = None
    capability_engine: Optional[Any] = None
    core_capability_adapter: Optional[Any] = None
    harness_capability_adapter: Optional[Any] = None
    voice_transcriber: Optional[Any] = None
    owner_auth_service: Optional[Any] = None
    discovered_modules: List[str] = field(default_factory=list)


class LilaHub:
    """
    Plug-and-Play Connector Board for TicketLabs Standalone Repositories.

    Example:
        from lila_hub import LilaHub

        hub = LilaHub(asi_model_path="model.asi")
        hub.connect()
        print(hub.status())
        print(hub.chat("Hello!"))
    """

    def __init__(
        self,
        *,
        asi_model_path: Optional[str] = None,
        n_ctx: int = 8192,
        n_threads: int = 2,
        asi_mode: str = "fast",
        custom_llm_fn: Optional[Callable[[List[Dict[str, str]]], str]] = None,
        session_id: str = "hub-default",
        search_dirs: Optional[Sequence[str | Path]] = None,
    ) -> None:
        self.asi_model_path = asi_model_path
        self.n_ctx = n_ctx
        self.n_threads = n_threads
        self.asi_mode = asi_mode
        self.custom_llm_fn = custom_llm_fn
        self.session_id = session_id
        self.search_dirs = list(search_dirs) if search_dirs else []
        self.components = ConnectedComponents()
        self._tools: Dict[str, Any] = {}
        self._history: List[Dict[str, str]] = []

    def register_tool(self, tool_obj: Any) -> None:
        """Register a tool object (with .name, .args, .execute) on the connector board."""
        self._tools[tool_obj.name] = tool_obj
        if self.components.capability_engine is not None:
            try:
                self.components.capability_engine.catalog.register_callable_tool(tool_obj)
            except Exception:
                pass

    def connect(self) -> ConnectedComponents:
        """Auto-discover and wire all installed or downloaded TicketLabs standalone packages."""
        _auto_extend_sys_path(self.search_dirs)
        resolved_model = _auto_find_asi_model(self.asi_model_path)
        if resolved_model:
            self.asi_model_path = resolved_model
        c = ConnectedComponents()

        # 1. Discover & wire lila-capability-engine
        try:
            try:
                from capability_engine import (
                    CapabilityEngine,
                    CoreCapabilityAdapter,
                    HarnessCapabilityAdapter,
                    register_builtin_capabilities,
                )
            except ImportError:
                from src.capability_engine import (
                    CapabilityEngine,
                    CoreCapabilityAdapter,
                    HarnessCapabilityAdapter,
                    register_builtin_capabilities,
                )
            eng = CapabilityEngine()
            register_builtin_capabilities(eng.skills, eng.catalog)
            c.capability_engine = eng
            c.core_capability_adapter = CoreCapabilityAdapter(eng)
            c.harness_capability_adapter = HarnessCapabilityAdapter(eng, strict_enforcement=True)
            c.discovered_modules.append("lila-capability-engine")
        except ImportError:
            pass

        # 2. Discover & wire lila-asi
        try:
            try:
                from lila_asi import AsiRuntime, apply_asi_mode_preset
            except ImportError:
                from src.core.asi_backend import AsiRuntime, apply_asi_mode_preset
            apply_asi_mode_preset(self.asi_mode)
            c.discovered_modules.append("lila-asi")
            if self.asi_model_path and Path(self.asi_model_path).is_file():
                c.asi_runtime = AsiRuntime(
                    self.asi_model_path,
                    n_ctx=self.n_ctx,
                    n_threads=self.n_threads,
                )
        except ImportError:
            pass

        # 3. Discover & wire lila-vtalks
        try:
            try:
                from vtalks.asr import ParakeetTranscriber
            except ImportError:
                from src.vtalks.asr import ParakeetTranscriber
            c.voice_transcriber = ParakeetTranscriber
            c.discovered_modules.append("lila-vtalks")
        except ImportError:
            pass

        # 4. Discover & wire lila-oia
        try:
            try:
                from oia import OwnerAuthenticationService, OwnerProfileStore
            except ImportError:
                from src.oia import OwnerAuthenticationService, OwnerProfileStore
            c.owner_auth_service = (OwnerAuthenticationService, OwnerProfileStore)
            c.discovered_modules.append("lila-oia")
        except ImportError:
            pass

        self.components = c
        return c

    def status(self) -> Dict[str, Any]:
        """Return a summary of all plugged-in TicketLabs modules."""
        c = self.components
        return {
            "discovered_modules": list(c.discovered_modules),
            "asi_loaded": c.asi_runtime is not None,
            "asi_label": getattr(c.asi_runtime, "runtime_label", None),
            "capability_engine_active": c.capability_engine is not None,
            "capability_bundles_count": (
                len(c.capability_engine.catalog.all_bundles())
                if c.capability_engine is not None
                else 0
            ),
            "vtalks_available": c.voice_transcriber is not None,
            "oia_available": c.owner_auth_service is not None,
            "registered_tools_count": len(self._tools),
        }

    def build_system_prompt(self, base_system: str, user_message: str = "") -> str:
        """If lila-capability-engine is plugged in, automatically assist-match and append compact capability index."""
        c = self.components
        if c.core_capability_adapter is None:
            return base_system
        block = c.core_capability_adapter.build_turn_capability_context(
            session_id=self.session_id,
            user_query=user_message,
        )
        if not block:
            return base_system
        return f"{base_system.rstrip()}\\n\\n{block}"

    def chat(
        self,
        user_message: str,
        *,
        system_prompt: str = "You are a helpful assistant.",
        max_tokens: int = 512,
        temperature: float = 0.2,
    ) -> str:
        """Run a full turn through the connected modules (CapabilityEngine -> ASI E05/E06 or custom LLM)."""
        full_system = self.build_system_prompt(system_prompt, user_message)
        messages = [{"role": "system", "content": full_system}, *self._history, {"role": "user", "content": user_message}]

        if self.components.asi_runtime is not None:
            active_tools = list(self._tools.values()) if self._tools else None
            resp = self.components.asi_runtime.create_chat_completion(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stream=False,
                active_tools=active_tools,
            )
            reply = resp["choices"][0]["message"]["content"]
        elif self.custom_llm_fn is not None:
            reply = self.custom_llm_fn(messages)
        else:
            raise RuntimeError("No inference backend connected (provide asi_model_path or custom_llm_fn).")

        self._history.append({"role": "user", "content": user_message})
        self._history.append({"role": "assistant", "content": reply})
        return reply

    def close(self) -> None:
        if self.components.asi_runtime is not None:
            self.components.asi_runtime.close()
            self.components.asi_runtime = None
'''


LILA_HUB_README = '''# Lila Hub (`lila-hub`) — Plug-and-Play Connector Board for TicketLabs Standalones

`lila-hub` is the open-source connector board that lets anyone snap together any combination of TicketLabs standalone packages (`lila-asi`, `lila-capability-engine`, `lila-vtalks`, `lila-oia`, or their own `llama.cpp` / OpenAI backend) into **one unified system** in 5 lines of Python.

## How It Works

Each TicketLabs package works 100% standalone. When you install two or more of them in the same Python environment and run `LilaHub.connect()`, `lila-hub` automatically discovers which modules are installed and wires their bridges together:

1. **`lila-capability-engine` + `lila-asi` (or `custom_llm_fn`):**
   - Automatically matches user queries to active `CapabilityBundle`s and injects the compact capability index + active tool schemas into the system prompt.
   - Feeds active tools directly into `AsiRuntime(..., active_tools=...)` so **E05 v2 Grammar-Aware Sparse `lm_head`** hardware-locks valid `<tool_call>` JSON.
2. **`lila-vtalks`:**
   - Exposes `ParakeetTranscriber` on `hub.components.voice_transcriber` when installed.
3. **`lila-oia`:**
   - Exposes `OwnerAuthenticationService` and `OwnerProfileStore` on `hub.components.owner_auth_service` when installed.

## Quickstart (3 Lines to Connect Everything Installed)

```python
from lila_hub import LilaHub

hub = LilaHub(asi_model_path="model.asi", asi_mode="fast")
hub.connect()

print("Connected modules:", hub.status())
print(hub.chat("Hello! What can you help me with?"))
hub.close()
```

## Using With `llama.cpp` or OpenAI Instead of `lila-asi`

```python
from lila_hub import LilaHub

hub = LilaHub(custom_llm_fn=lambda messages: my_llama_cpp_chat(messages))
hub.connect()  # Still wires lila-capability-engine, lila-vtalks, and lila-oia!
print(hub.chat("Check the system health diagnostics."))
```
'''


def package_lila_hub() -> Path:
    out_dir = DIST_ROOT / "lila-hub"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    pkg_dir = out_dir / "src" / "lila_hub"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "__init__.py").write_text(LILA_HUB_INIT_PY, encoding="utf-8")
    (pkg_dir / "connector.py").write_text(LILA_HUB_CONNECTOR_PY, encoding="utf-8")
    (out_dir / "pyproject.toml").write_text(
        '[build-system]\nrequires = ["setuptools>=64"]\nbuild-backend = "setuptools.build_meta"\n\n'
        '[project]\nname = "lila-hub"\nversion = "1.0.0"\n'
        'description = "Plug-and-Play Connector Board for TicketLabs Standalone Packages (lila-asi, lila-capability-engine, lila-vtalks, lila-oia)"\n'
        'readme = "README.md"\nrequires-python = ">=3.10"\nlicense = {text = "Apache-2.0"}\n'
        'authors = [{name = "TicketLabs"}]\ndependencies = []\n\n'
        '[tool.setuptools.packages.find]\nwhere = ["src"]\n',
        encoding="utf-8",
    )
    (out_dir / "README.md").write_text(LILA_HUB_README, encoding="utf-8")
    print(f"✅ Packaged standalone Lila Hub Connector Board to: {out_dir}")
    return out_dir


def build_target(target: str) -> None:
    if target == "lila-asi":
        from asi.package_lila_asi import build_package
        build_package()
        print("✅ Packaged standalone Lila ASI v2.4 SDK to:", DIST_ROOT / "lila-asi-linux-x86_64")
    elif target == "lila-capability-engine":
        package_capability_engine()
    elif target == "lila-vtalks":
        package_vtalks()
    elif target == "lila-oia":
        package_oia()
    elif target == "lila-hub":
        package_lila_hub()
    elif target == "all":
        for t in ("lila-asi", "lila-capability-engine", "lila-vtalks", "lila-oia", "lila-hub"):
            build_target(t)
    else:
        raise ValueError(f"Unknown target: {target}")


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    ap = argparse.ArgumentParser(description="Lila Unified System & Standalone Component Packager")
    ap.add_argument("--status", action="store_true", help="Show unified system wiring & standalone package status")
    ap.add_argument(
        "--target",
        choices=["lila-asi", "lila-capability-engine", "lila-vtalks", "lila-oia", "lila-hub", "all"],
        default=None,
        help="Export one or all standalone packages into dist/ for ticketlabs open-source publishing",
    )
    args = ap.parse_args()
    if args.target:
        build_target(args.target)
    if args.status or not args.target:
        print_system_architecture_and_status()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
