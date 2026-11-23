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
    elif target == "all":
        for t in ("lila-asi", "lila-capability-engine", "lila-vtalks", "lila-oia"):
            build_target(t)
    else:
        raise ValueError(f"Unknown target: {target}")


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    ap = argparse.ArgumentParser(description="Lila Unified System & Standalone Component Packager")
    ap.add_argument("--status", action="store_true", help="Show unified system wiring & standalone package status")
    ap.add_argument(
        "--target",
        choices=["lila-asi", "lila-capability-engine", "lila-vtalks", "lila-oia", "all"],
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
