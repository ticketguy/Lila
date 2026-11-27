#!/usr/bin/env python3
"""
One-command sync helper for Lila standalone repositories (`deploy/sync_standalones.py`).

Re-exports selected standalones while preserving each destination repo's `.git`
history, enforces mandatory privacy & license audits, runs standalone checks,
commits changed repositories incrementally, and optionally pushes to `origin main`.

Usage:
  python3 deploy/sync_standalones.py --target public --dry-run
  python3 deploy/sync_standalones.py --target public --push
  python3 deploy/sync_standalones.py --target private --push
  python3 deploy/sync_standalones.py --target lila-capability-engine lila-asi --push
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import List, Optional, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DIST_ROOT = REPO_ROOT / "dist"
VENV_PYTHON = REPO_ROOT.parent / "environment" / ".venv" / "bin" / "python"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from package_standalones import build_target  # noqa: E402


LEAK_PATTERN = re.compile(
    r"security_intel|lila-security-intel|federated technology portfolio|"
    r"Organizational Charter|Outerflow|Flagship authority|"
    r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class StandaloneTarget:
    name: str
    dist_folder: str
    remote_url: str
    git_name: str
    git_email: str
    visibility: str  # "public" or "private"


TARGETS: dict[str, StandaloneTarget] = {
    "lila-asi": StandaloneTarget(
        name="lila-asi",
        dist_folder="lila-asi-linux-x86_64",
        remote_url="git@github-ticketabs:ticketabs/lila-asi.git",
        git_name="TicketLabs",
        git_email="ticketlabs@users.noreply.github.com",
        visibility="public",
    ),
    "lila-hub": StandaloneTarget(
        name="lila-hub",
        dist_folder="lila-hub",
        remote_url="git@github-ticketabs:ticketabs/lila-hub.git",
        git_name="TicketLabs",
        git_email="ticketlabs@users.noreply.github.com",
        visibility="public",
    ),
    "lila-oia": StandaloneTarget(
        name="lila-oia",
        dist_folder="lila-oia",
        remote_url="git@github-ticketabs:ticketabs/lila-oia.git",
        git_name="TicketLabs",
        git_email="ticketlabs@users.noreply.github.com",
        visibility="public",
    ),
    "lila-capability-engine": StandaloneTarget(
        name="lila-capability-engine",
        dist_folder="lila-capability-engine",
        remote_url="git@github-ticketabs:ticketabs/lila-capability-engine.git",
        git_name="TicketLabs",
        git_email="ticketlabs@users.noreply.github.com",
        visibility="public",
    ),
    "lila-island": StandaloneTarget(
        name="lila-island",
        dist_folder="lila-island",
        remote_url="git@github-ticketabs:ticketabs/lila-island.git",
        git_name="TicketLabs",
        git_email="ticketlabs@users.noreply.github.com",
        visibility="public",
    ),
    "lila-vtalks": StandaloneTarget(
        name="lila-vtalks",
        dist_folder="lila-vtalks",
        remote_url="git@github-ticketabs:ticketabs/lila-vtalks.git",
        git_name="TicketLabs",
        git_email="ticketlabs@users.noreply.github.com",
        visibility="public",
    ),
    "lila-sensa": StandaloneTarget(
        name="lila-sensa",
        dist_folder="lila-sensa",
        remote_url="git@github-ticketabs:ticketabs/lila-sensa.git",
        git_name="TicketLabs",
        git_email="ticketlabs@users.noreply.github.com",
        visibility="public",
    ),
    "lila-security-intel": StandaloneTarget(
        name="lila-security-intel",
        dist_folder="lila-security-intel",
        remote_url="git@github.com:ticketguy/lila-security-intel.git",
        git_name="ticketguy",
        git_email="ticketguy@users.noreply.github.com",
        visibility="private",
    ),
}

PUBLIC_DEFAULT_TARGETS = (
    "lila-asi",
    "lila-hub",
    "lila-oia",
    "lila-capability-engine",
    "lila-sensa",
    "lila-island",
)
PRIVATE_TARGETS = ("lila-security-intel",)
ALL_TARGETS = PUBLIC_DEFAULT_TARGETS + PRIVATE_TARGETS


def _python_bin() -> str:
    if VENV_PYTHON.is_file():
        return str(VENV_PYTHON)
    return sys.executable


def _source_short_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
        ).strip()
    except Exception:
        return "workspace"


def _expand_targets(raw_targets: Sequence[str]) -> List[StandaloneTarget]:
    expanded: List[str] = []
    for item in raw_targets:
        for token in item.split(","):
            t = token.strip()
            if not t:
                continue
            if t == "public":
                expanded.extend(PUBLIC_DEFAULT_TARGETS)
            elif t == "private":
                expanded.extend(PRIVATE_TARGETS)
            elif t == "all":
                expanded.extend(ALL_TARGETS)
            elif t in TARGETS:
                expanded.append(t)
            else:
                raise ValueError(f"Unknown target: {t}")
    seen: set[str] = set()
    ordered: List[StandaloneTarget] = []
    for name in expanded:
        if name not in seen:
            seen.add(name)
            ordered.append(TARGETS[name])
    return ordered


def _clean_transient_caches(dist_dir: Path) -> None:
    for cache_name in ("__pycache__", ".pytest_cache"):
        for match in dist_dir.rglob(cache_name):
            if match.is_dir() and ".git" not in match.parts:
                shutil.rmtree(match)
    win_dir = dist_dir / "windows"
    if win_dir.is_dir():
        for folder_name in ("bin", "obj", "TestResults"):
            for match in win_dir.rglob(folder_name):
                if match.is_dir() and ".git" not in match.parts:
                    shutil.rmtree(match)


def _audit_target(target: StandaloneTarget, dist_dir: Path) -> None:
    lic_path = dist_dir / "LICENSE"
    if not lic_path.is_file():
        raise AssertionError(f"{target.name}: missing LICENSE file")
    lic_text = lic_path.read_text(encoding="utf-8", errors="replace")
    if target.visibility == "public":
        if "GNU AFFERO GENERAL PUBLIC LICENSE" not in lic_text:
            raise AssertionError(f"{target.name}: expected AGPL-3.0 LICENSE")
        if not (dist_dir / "NOTICE").is_file():
            raise AssertionError(f"{target.name}: missing NOTICE file")
        if (dist_dir / "lib" / "liblila_asi_promoted_sieve.so").exists():
            raise AssertionError(f"{target.name}: legacy liblila_asi_promoted_sieve.so present")
        for f in dist_dir.rglob("*"):
            if ".git" in f.parts or not f.is_file():
                continue
            if f.suffix in (".so", ".o", ".png", ".ico", ".jpg") or f.name == "lila-asi-cli":
                continue
            txt = f.read_text(encoding="utf-8", errors="ignore")
            m = LEAK_PATTERN.search(txt)
            if m:
                raise AssertionError(f"{target.name}: leak pattern {m.group(0)!r} found in {f}")
    else:
        if "Proprietary" not in lic_text or "All Rights Reserved" not in lic_text:
            raise AssertionError(f"{target.name}: expected Proprietary / All Rights Reserved LICENSE")
        if "ticketabs" in target.remote_url.lower():
            raise AssertionError(f"{target.name}: private repo remote must never target ticketabs")


def _verify_target(target: StandaloneTarget, dist_dir: Path) -> None:
    py = _python_bin()
    env = os.environ.copy()

    if target.name == "lila-capability-engine":
        env["PYTHONPATH"] = str(dist_dir / "src")
        subprocess.run(
            [py, "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=dist_dir,
            env=env,
            check=True,
        )
    elif target.name == "lila-oia":
        env["PYTHONPATH"] = str(dist_dir)
        subprocess.run(
            [py, "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=dist_dir,
            env=env,
            check=True,
        )
    elif target.name == "lila-hub":
        env["PYTHONPATH"] = str(dist_dir / "src")
        subprocess.run(
            [
                py,
                "-c",
                "from lila_hub import LilaHub; h = LilaHub(); h.connect(); "
                "st = h.status(); assert 'security_intel_available' not in st; h.close()",
            ],
            cwd=dist_dir,
            env=env,
            check=True,
        )
    elif target.name == "lila-asi":
        subprocess.run([str(dist_dir / "bin" / "asi-cli"), "--help"], check=True)
        with tempfile.TemporaryDirectory(prefix="asi-verify-") as vtmp:
            vdir = Path(vtmp) / "lila-asi"
            shutil.copytree(dist_dir, vdir, ignore=shutil.ignore_patterns(".git"))
            subprocess.run(["make", "-C", str(vdir / "csrc"), "clean", "all"], check=True)
            env["PYTHONPATH"] = str(vdir / "python")
            verify_code = (
                "import ctypes, pathlib, lila_asi\n"
                "from lila_asi import convert_gguf_to_asi_v2, convert_mmproj_to_asiv, is_vision_gguf, AsiVisionSession\n"
                "assert AsiVisionSession is not None\n"
                f"so = pathlib.Path({str(vdir / 'lib' / 'liblila_asi.so')!r})\n"
                "lib = ctypes.CDLL(str(so))\n"
                "for sym in ('lila_asi_vision_open', 'lila_asi_vision_encode_rgb', 'lila_asi_eval_embd', 'asi_graph_execute_vision'):\n"
                "    assert hasattr(lib, sym), f'Missing ABI symbol: {sym}'\n"
                "print('lila_asi + Vision OK:', lila_asi.__file__)\n"
            )
            subprocess.run(
                [py, "-c", verify_code],
                cwd=vdir,
                env=env,
                check=True,
            )
    elif target.name == "lila-security-intel":
        env["PYTHONPATH"] = str(dist_dir / "src")
        subprocess.run(
            [py, "-c", "import security_intel; print('security_intel OK:', security_intel.__file__)"],
            cwd=dist_dir,
            env=env,
            check=True,
        )
    elif target.name == "lila-island":
        sln_check = (dist_dir / "windows" / "Lila.Desktop" / "Lila.Desktop.csproj").is_file()
        if not sln_check:
            raise AssertionError("lila-island missing windows/Lila.Desktop/Lila.Desktop.csproj")
    elif target.name == "lila-sensa":
        with tempfile.TemporaryDirectory(prefix="sensa-verify-") as vtmp:
            vdir = Path(vtmp) / "lila-sensa"
            shutil.copytree(dist_dir, vdir, ignore=shutil.ignore_patterns(".git"))
            subprocess.run(["make", "-C", str(vdir / "src" / "sensa" / "native"), "all"], check=True)
            env["PYTHONPATH"] = str(vdir / "src")
            subprocess.run(
                [
                    py,
                    "-I",
                    "-c",
                    f"import sys, pathlib; sys.path.insert(0, {str(vdir / 'src')!r}); "
                    "from sensa import Sensa, SensaConfig; "
                    "from sensa.native import is_native_available, native_bg_subtract_boxes, native_spectral_denoise; "
                    "import numpy as np; "
                    "assert is_native_available(); "
                    "pcm = np.zeros(1024, dtype=np.int16); "
                    "assert native_spectral_denoise(pcm, sample_rate=16000) is not None; "
                    "grids = np.zeros((4, 16, 16, 3), dtype=np.uint8); "
                    "assert native_bg_subtract_boxes(grids, 1) == []; "
                    f"s = Sensa(SensaConfig(work_dir=pathlib.Path({str(Path(vtmp) / 'w')!r}))); "
                    "caps = s.capabilities(); assert len(caps) == 6; s.close()",
                ],
                cwd=vdir,
                env=env,
                check=True,
            )


def _ensure_git_repo(target: StandaloneTarget, dist_dir: Path) -> None:
    if not (dist_dir / ".git").exists():
        subprocess.run(["git", "init", "-b", "main"], cwd=dist_dir, check=True)
    subprocess.run(["git", "config", "user.name", target.git_name], cwd=dist_dir, check=True)
    subprocess.run(["git", "config", "user.email", target.git_email], cwd=dist_dir, check=True)
    remotes = subprocess.check_output(["git", "remote"], cwd=dist_dir, text=True).splitlines()
    if "origin" not in remotes:
        subprocess.run(["git", "remote", "add", "origin", target.remote_url], cwd=dist_dir, check=True)
    else:
        cur = subprocess.check_output(["git", "remote", "get-url", "origin"], cwd=dist_dir, text=True).strip()
        if cur != target.remote_url:
            subprocess.run(["git", "remote", "set-url", "origin", target.remote_url], cwd=dist_dir, check=True)
    if target.visibility == "private":
        origin_url = subprocess.check_output(["git", "remote", "get-url", "origin"], cwd=dist_dir, text=True).strip()
        if "ticketabs" in origin_url.lower():
            raise AssertionError(f"Refusing private target with ticketabs origin: {origin_url}")


def _rebuild_preserving_git(target: StandaloneTarget) -> Path:
    dist_dir = DIST_ROOT / target.dist_folder
    git_dir = dist_dir / ".git"
    DIST_ROOT.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f".git-save-{target.name}-", dir=DIST_ROOT) as tmp:
        saved_git: Optional[Path] = None
        if git_dir.exists():
            saved_git = Path(tmp) / ".git"
            shutil.move(str(git_dir), str(saved_git))
        try:
            build_target(target.name)
        finally:
            if saved_git is not None and saved_git.exists():
                dist_dir.mkdir(parents=True, exist_ok=True)
                target_git = dist_dir / ".git"
                if target_git.exists():
                    shutil.rmtree(target_git)
                shutil.move(str(saved_git), str(target_git))
    return dist_dir


def sync_target(
    target: StandaloneTarget,
    *,
    commit_message: str,
    push: bool,
    dry_run: bool,
    skip_tests: bool,
) -> str:
    print(f"\n=== Syncing {target.name} ({target.dist_folder}) ===")
    dist_dir = _rebuild_preserving_git(target)
    _ensure_git_repo(target, dist_dir)
    _audit_target(target, dist_dir)
    if not skip_tests:
        _verify_target(target, dist_dir)
    _clean_transient_caches(dist_dir)

    status = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=dist_dir, text=True
    ).strip()
    if not status:
        print(f"UNCHANGED {target.name}: working tree matches HEAD")
        return "unchanged"

    print(f"CHANGED {target.name}:\n{status}")
    if dry_run:
        print(f"DRY-RUN {target.name}: skipping commit and push")
        return "changed-dry-run"

    subprocess.run(["git", "add", "-A"], cwd=dist_dir, check=True)
    subprocess.run(["git", "commit", "-m", commit_message], cwd=dist_dir, check=True)
    head_short = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=dist_dir, text=True).strip()

    if push:
        git_env = os.environ.copy()
        git_env["GIT_SSH_COMMAND"] = "ssh -o BatchMode=yes"
        subprocess.run(["git", "push", "-u", "origin", "main"], cwd=dist_dir, env=git_env, check=True)
        local_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dist_dir, text=True).strip()
        remote_heads = subprocess.check_output(
            ["git", "ls-remote", "--heads", "origin"], cwd=dist_dir, env=git_env, text=True
        ).strip()
        if f"{local_head}\trefs/heads/main" not in remote_heads:
            raise AssertionError(f"{target.name}: remote HEAD mismatch after push: {remote_heads}")
        print(f"PUSHED {target.name}: main={head_short} -> {target.remote_url}")
        return f"pushed ({head_short})"

    print(f"COMMITTED {target.name}: main={head_short} (not pushed)")
    return f"committed ({head_short})"


def main() -> int:
    parser = argparse.ArgumentParser(description="Rebuild, audit, verify, and sync Lila standalone repos")
    parser.add_argument(
        "--target",
        nargs="+",
        default=["all"],
        help="Targets or presets: public, private, all, lila-asi, lila-hub, lila-oia, lila-capability-engine, lila-sensa, lila-island, lila-vtalks, lila-security-intel",
    )
    parser.add_argument("--push", action="store_true", help="Push updated commits to origin main")
    parser.add_argument("--dry-run", action="store_true", help="Export, audit, and show diffs without committing or pushing")
    parser.add_argument("-m", "--message", default="", help="Commit message for changed standalone repositories")
    parser.add_argument("--skip-tests", action="store_true", help="Skip standalone import/unittest checks")
    args = parser.parse_args()

    selected = _expand_targets(args.target)
    sha = _source_short_sha()
    commit_msg = args.message.strip() or f"chore: sync standalone update from Lila ({sha})"

    summary: list[tuple[str, str]] = []
    for target in selected:
        state = sync_target(
            target,
            commit_message=commit_msg,
            push=bool(args.push),
            dry_run=bool(args.dry_run),
            skip_tests=bool(args.skip_tests),
        )
        summary.append((target.name, state))

    print("\n=== Sync Summary ===")
    for name, state in summary:
        print(f"  {name}: {state}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
