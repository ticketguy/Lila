#!/usr/bin/env python3
"""Fast (<1.5s) Repo Health & Anti-Truncation Integrity Gate for Lila.

Verifies Pure-C11 production binaries and syntax integrity of remaining Python modules.
"""

from __future__ import annotations

import py_compile
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def check_python_tree(root: Path) -> list[str]:
    errors: list[str] = []
    for p in sorted(root.rglob("*.py")):
        if any(part in {"__pycache__", ".venv", "build", "dist"} for part in p.parts):
            continue
        try:
            py_compile.compile(str(p), doraise=True)
        except py_compile.PyCompileError as exc:
            errors.append(f"PY_SYNTAX: {p.relative_to(REPO)} -> {exc.msg}")
    return errors


def main() -> int:
    errors: list[str] = []
    if (REPO / "src").is_dir():
        errors.extend(check_python_tree(REPO / "src"))
    if (REPO / "lila.py").is_file():
        try:
            py_compile.compile(str(REPO / "lila.py"), doraise=True)
        except py_compile.PyCompileError as exc:
            errors.append(f"PY_SYNTAX: lila.py -> {exc.msg}")

    required_native = [
        REPO / "native" / "lila-daemon-c11",
        REPO / "native" / "lila-cli",
        REPO / "native" / "lila_island.exe",
        REPO / "src" / "vtalks" / "native" / "libvtalks_dsp.so",
        REPO / "src" / "vtalks" / "native" / "libvtalks_audio.so",
    ]
    for bin_path in required_native:
        if not bin_path.is_file() or bin_path.stat().st_size < 1024:
            errors.append(f"NATIVE_MISSING: {bin_path.relative_to(REPO)}")

    if errors:
        print(f"[REPO HEALTH FAIL] {len(errors)} issue(s) found:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print("[REPO HEALTH OK] Pure-C11 binaries and remaining src/*.py passed integrity checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
