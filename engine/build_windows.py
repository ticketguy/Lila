#!/usr/bin/env python3
"""
Cross-compile native 64-bit Windows ASI v2.6 DLLs and CLI from Linux/WSL or Windows.
Prefers `x86_64-w64-mingw32-gcc` if installed, else falls back to `python -m ziglang cc`.
Produces standalone artifacts with zero third-party runtime DLL dependencies:
  - engine/asi/libasi_v2.dll
  - engine/asi/lila_asi_scalar.dll    (-march=x86-64)
  - engine/asi/lila_asi_avx2.dll      (-march=x86-64-v3)
  - engine/asi/lila_asi.dll           (default AVX2 build)
  - engine/lila-asi-cli.exe           (AVX2 + scalar portable CLI)
  - engine/lila-asi-cli-portable.exe  (scalar -march=x86-64 CLI)
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import List

ENGINE_DIR = Path(__file__).resolve().parent

ASI_V2_LIB_SRCS = [
    "asi/asi_ed25519.c",
    "asi/asi_v2.c",
    "asi/asi_kernels.c",
    "asi/asi_graph.c",
    "asi/asi_pairing.c",
    "asi/asi_vision.c",
    "asi/asi_arch.c",
    "asi/asi_dense.c",
    "asi/lila_lm_head_candidate.c",
    "asi/lila_asi.c",
    "asi/asi_grammar_sparse.c",
    "asi/e05_bridge.c",
    "asi/asi_state_centric.c",
    "asi/asi_tokenizer.c",
]


def _find_win_cc() -> List[str]:
    mingw = shutil.which("x86_64-w64-mingw32-gcc")
    if mingw:
        return [mingw]
    if sys.platform.startswith("win"):
        gcc = shutil.which("gcc")
        if gcc:
            return [gcc]
    probe = subprocess.run(
        [sys.executable, "-m", "ziglang", "version"],
        capture_output=True,
        text=True,
    )
    if probe.returncode == 0:
        return [sys.executable, "-m", "ziglang", "cc", "-target", "x86_64-windows-gnu"]
    raise RuntimeError(
        "No Windows C compiler found. Install x86_64-w64-mingw32-gcc or `pip install ziglang`."
    )


def _run_cc(cc_prefix: List[str], args: List[str], label: str) -> None:
    cmd = [*cc_prefix, *args]
    print(f"[build_windows] Building {label}...")
    proc = subprocess.run(cmd, cwd=str(ENGINE_DIR), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed building {label}:\nCMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def main() -> int:
    cc = _find_win_cc()
    is_zig = any("ziglang" in part for part in cc)
    arch_scalar = ["-mcpu=x86_64"] if is_zig else ["-march=x86-64"]
    arch_avx2 = ["-mcpu=x86_64_v3"] if is_zig else ["-march=x86-64-v3"]
    common_flags = [
        "-O3",
        "-Wall",
        "-Wextra",
        "-Wno-unknown-pragmas",
        "-std=c11",
        "-D_WIN32",
        "-DWIN32_LEAN_AND_MEAN",
        "-Iruntime",
        "-Iasi",
    ]
    link_flags = ["-lm"] if is_zig else ["-lm", "-static-libgcc"]

    # 1. Portable libasi_v2.dll (scalar x86-64)
    _run_cc(
        cc,
        [
            *common_flags,
            *arch_scalar,
            "-shared",
            "-DLILA_ASI_BUILD_DLL",
            "asi/asi_v2.c",
            "asi/asi_ed25519.c",
            "-o",
            "asi/libasi_v2.dll",
            *link_flags,
        ],
        "asi/libasi_v2.dll",
    )

    # 2. Portable scalar lila_asi_scalar.dll
    _run_cc(
        cc,
        [
            *common_flags,
            *arch_scalar,
            "-shared",
            "-DLILA_ASI_BUILD_DLL",
            *ASI_V2_LIB_SRCS,
            "-o",
            "asi/lila_asi_scalar.dll",
            *link_flags,
        ],
        "asi/lila_asi_scalar.dll",
    )

    # 3. Portable AVX2/FMA/F16C lila_asi_avx2.dll + default lila_asi.dll
    _run_cc(
        cc,
        [
            *common_flags,
            *arch_avx2,
            "-shared",
            "-DLILA_ASI_BUILD_DLL",
            *ASI_V2_LIB_SRCS,
            "-o",
            "asi/lila_asi_avx2.dll",
            *link_flags,
        ],
        "asi/lila_asi_avx2.dll",
    )
    shutil.copy2(ENGINE_DIR / "asi/lila_asi_avx2.dll", ENGINE_DIR / "asi/lila_asi.dll")

    # 4. Windows CLIs (lila-asi-cli.exe AVX2 + lila-asi-cli-portable.exe scalar)
    _run_cc(
        cc,
        [
            *common_flags,
            *arch_avx2,
            "asi/asi_v2_cli.c",
            *ASI_V2_LIB_SRCS,
            "-o",
            "lila-asi-cli.exe",
            *link_flags,
        ],
        "lila-asi-cli.exe",
    )
    _run_cc(
        cc,
        [
            *common_flags,
            *arch_scalar,
            "asi/asi_v2_cli.c",
            *ASI_V2_LIB_SRCS,
            "-o",
            "lila-asi-cli-portable.exe",
            *link_flags,
        ],
        "lila-asi-cli-portable.exe",
    )
    print("[build_windows] SUCCESS: all Windows DLLs & EXEs built cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
