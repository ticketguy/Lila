#!/usr/bin/env python3
"""Build the native benchmark against an exact, unmodified llama.cpp revision."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence


BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_BUILD_DIR = BENCH_DIR / "build"
LOCK_PATH = BENCH_DIR / "llama_cpp.lock.json"
TARGETS = ("lila-bench-worker", "lila_native_bench", "llama-bench", "lila-upstream-speculative-simple")
CMAKE_SETTINGS = {
    "CMAKE_BUILD_TYPE": "Release",
    "CMAKE_EXPORT_COMPILE_COMMANDS": "ON",
    "GGML_NATIVE": "ON",
    "GGML_CPU_REPACK": "ON",
    "GGML_BLAS": "OFF",
    "GGML_BLAS_VENDOR": "OpenBLAS",
    "GGML_CUDA": "OFF",
    "GGML_HIP": "OFF",
    "GGML_METAL": "OFF",
    "GGML_VULKAN": "OFF",
    "GGML_SYCL": "OFF",
    "GGML_OPENCL": "OFF",
    "LLAMA_BUILD_SERVER": "OFF",
    "LLAMA_BUILD_APP": "OFF",
    "LLAMA_OPENSSL": "OFF",
}


class NativeBuildError(RuntimeError):
    pass


def load_lock(path: Path = LOCK_PATH) -> Dict[str, str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise NativeBuildError("llama_cpp.lock.json must contain a JSON object.")
    if data.get("repository") != "https://github.com/ggml-org/llama.cpp.git":
        raise NativeBuildError("The native baseline must use the upstream llama.cpp repository.")
    revision = data.get("revision")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise NativeBuildError("llama_cpp.lock.json must pin a full 40-character revision.")
    return data


def _git(source: Path, *args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(source), *args], text=True, stderr=subprocess.PIPE,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        raise NativeBuildError(f"Cannot inspect llama.cpp checkout {source}: {detail}") from exc


def verify_source(source: Path, expected_revision: str) -> Dict[str, Any]:
    source = source.resolve()
    if not (source / "CMakeLists.txt").is_file() or not (source / "include" / "llama.h").is_file():
        raise NativeBuildError(f"Not a llama.cpp source checkout: {source}")
    top_level = Path(_git(source, "rev-parse", "--show-toplevel")).resolve()
    if top_level != source:
        raise NativeBuildError(f"Source must be its own Git checkout, not a directory inside {top_level}.")
    revision = _git(source, "rev-parse", "HEAD")
    if revision != expected_revision:
        raise NativeBuildError(
            f"llama.cpp revision {revision} does not match pinned {expected_revision}. "
            "Select a matching checkout or use --fetch; supplied checkouts are never reset."
        )
    status = _git(source, "status", "--porcelain=v1", "--untracked-files=normal")
    if status:
        raise NativeBuildError(
            f"llama.cpp checkout is modified: {source}. Use a clean checkout for the upstream baseline."
        )
    return {"source_path": str(source), "revision": revision, "clean": True}


def fetch_source(source: Path, lock: Dict[str, str]) -> None:
    """Publish a verified checkout only after a complete fetch into staging."""
    if source.exists() or source.is_symlink():
        raise NativeBuildError(f"Refusing to overwrite existing source directory: {source}")
    source.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    with tempfile.TemporaryDirectory(prefix=".llama-fetch-", dir=source.parent) as temporary:
        staging = Path(temporary) / "llama.cpp"
        commands = [
            ["git", "init", str(staging)],
            ["git", "-C", str(staging), "remote", "add", "origin", lock["repository"]],
            ["git", "-C", str(staging), "fetch", "--depth", "1", "origin", lock["revision"]],
            ["git", "-C", str(staging), "checkout", "--detach", "FETCH_HEAD"],
        ]
        for command in commands:
            subprocess.run(command, check=True, env=env)
        verify_source(staging, lock["revision"])
        if source.exists() or source.is_symlink():
            raise NativeBuildError(f"Source directory appeared during fetch; leaving it unchanged: {source}")
        staging.rename(source)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cache_values(path: Path) -> Dict[str, str]:
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith(("#", "//")) or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.split(":", 1)[0]] = value
    return values


def select_source(explicit_source: Optional[Path], build_dir: Path) -> Path:
    if explicit_source is not None:
        return explicit_source.resolve()
    cache_path = build_dir / "CMakeCache.txt"
    if cache_path.is_file():
        cached = _cache_values(cache_path).get("LLAMA_CPP_SOURCE")
        if cached:
            source = Path(cached)
            if not source.is_absolute():
                source = build_dir / source
            if source.is_dir():
                return source.resolve()
    return (build_dir / "source" / "llama.cpp").resolve()


def _version(command: Sequence[str]) -> str:
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        return (result.stdout or result.stderr).splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        return "unavailable"


def write_manifest(build_dir: Path, source_info: Dict[str, Any], lock: Dict[str, str]) -> Path:
    cache = _cache_values(build_dir / "CMakeCache.txt")
    artifacts = []
    for name in ("lila-bench-worker", "llama-bench", "lila-upstream-speculative-simple"):
        executable = build_dir / "bin" / (name + (".exe" if os.name == "nt" else ""))
        if not executable.is_file():
            raise NativeBuildError(f"Expected executable was not produced: {executable}")
        artifacts.append(executable)
    native_libraries = sorted(
        path for path in (build_dir / "lib").glob("*lila_native_bench*")
        if path.is_file()
    )
    if not native_libraries:
        raise NativeBuildError("The build did not produce liblila_native_bench in build/lib.")
    artifacts.extend(native_libraries)
    for path in sorted((build_dir / "lib").iterdir()):
        if path.is_file() and path.name.startswith(("libllama", "libggml", "llama", "ggml")):
            artifacts.append(path)
    artifacts = sorted(set(artifacts))
    blas_prefix = cache.get("LILA_OPENBLAS_PREFIX")
    if cache.get("GGML_BLAS") == "ON" and blas_prefix:
        artifacts.extend(path for path in (Path(blas_prefix) / "lib").glob("libopenblas*.so*") if path.is_file())
    manifest = {
        "schema_version": 1,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_kind": "llama.cpp-cpp",
        "llama_cpp": {"repository": lock["repository"], **source_info},
        "build_dir": str(build_dir),
        "cmake_version": _version(["cmake", "--version"]),
        "compiler": {
            name: {"path": cache.get(f"CMAKE_{name}_COMPILER"),
                   "version": _version([cache[f"CMAKE_{name}_COMPILER"], "--version"])
                   if cache.get(f"CMAKE_{name}_COMPILER") else "unavailable"}
            for name in ("C", "CXX")
        },
        "cmake_settings": {name: cache.get(name, value) for name, value in CMAKE_SETTINGS.items()},
        "artifacts": [
            {"path": str(path), "relative_path": os.path.relpath(path, build_dir),
             "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for path in artifacts
        ],
        "benchmark_sources": {
            str(path.relative_to(BENCH_DIR)): sha256_file(path)
            for path in sorted(BENCH_DIR.iterdir())
            if path.is_file() and path.suffix in (".cpp", ".h", ".hpp", ".py", ".json", ".txt")
        },
    }
    output = build_dir / "native_build_manifest.json"
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    return output


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Existing clean checkout at the pinned revision")
    parser.add_argument("--fetch", action="store_true", help="Fetch pinned sources if the source directory is absent")
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--openblas-prefix", type=Path, help="Enable upstream BLAS using a workspace-local OpenBLAS install")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    try:
        lock = load_lock()
        build_dir = args.build_dir.resolve()
        source = select_source(args.source, build_dir)
        if not source.exists():
            if not args.fetch:
                raise NativeBuildError(
                    f"llama.cpp source is absent: {source}. Use --fetch or --source PATH."
                )
            fetch_source(source, lock)
        source_info = verify_source(source, lock["revision"])
        if shutil.which("cmake") is None:
            raise NativeBuildError("CMake is required to build the native benchmark.")
        configure = [
            "cmake", "-S", str(BENCH_DIR), "-B", str(build_dir),
            f"-DLLAMA_CPP_SOURCE={source}", f"-DLILA_LLAMA_CPP_COMMIT={lock['revision']}",
            *(f"-D{name}={value}" for name, value in CMAKE_SETTINGS.items()),
        ]
        if args.openblas_prefix:
            prefix = args.openblas_prefix.resolve()
            configure += ["-DGGML_BLAS=ON", "-DGGML_BLAS_VENDOR=OpenBLAS", f"-DLILA_OPENBLAS_PREFIX={prefix}",
                          f"-DCMAKE_PREFIX_PATH={prefix}", f"-DCMAKE_LIBRARY_PATH={prefix / 'lib'}",
                          f"-DBLAS_INCLUDE_DIRS={prefix / 'include'}"]
        subprocess.run(configure, check=True)
        subprocess.run(
            ["cmake", "--build", str(build_dir), "--config", "Release", "--parallel", str(args.jobs),
             "--target", *TARGETS], check=True,
        )
        source_info = verify_source(source, lock["revision"])
        manifest = write_manifest(build_dir, source_info, lock)
        print(f"Native C++ worker: {build_dir / 'bin' / 'lila-bench-worker'}")
        print(f"Build provenance: {manifest}")
        return 0
    except (NativeBuildError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Native benchmark build failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
