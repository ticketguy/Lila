#!/usr/bin/env python3
"""Build a pinned, workspace-local OpenBLAS for the CPU control (no system install)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
VERSION = "0.3.34"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Official v0.3.34 source archive")
    parser.add_argument("--prefix", type=Path, default=HERE / "build/deps/openblas")
    parser.add_argument("--source", type=Path, default=HERE / "build/deps/openblas-source")
    parser.add_argument("--target", default="HASWELL", help="Broadwell uses the Haswell AVX2 kernels")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    source, prefix = args.source.resolve(), args.prefix.resolve()
    archive_sha = sha(args.archive)
    manifest_path = prefix / "openblas_build_manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing["archive_sha256"] != archive_sha or existing["target"] != args.target:
            raise RuntimeError("Existing dependency differs; choose a new source/prefix")
        artifacts = existing.get("artifacts", [])
        if not artifacts or any(not Path(item["path"]).is_file() or sha(Path(item["path"])) != item["sha256"]
                                for item in artifacts):
            raise RuntimeError("Existing OpenBLAS artifact differs from its recorded build")
        print("Verified existing workspace OpenBLAS: " + str(prefix), flush=True)
        return 0
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        staging = source.parent / (source.name + ".extracting")
        if staging.exists():
            raise RuntimeError("Extraction staging already exists: " + str(staging))
        staging.mkdir()
        with tarfile.open(args.archive) as archive:
            archive.extractall(staging, filter="data")
        roots = list(staging.iterdir())
        if len(roots) != 1 or not (roots[0] / "Makefile").is_file():
            raise RuntimeError("Unexpected OpenBLAS archive layout")
        roots[0].rename(source); staging.rmdir()
    cmake_source = (source / "CMakeLists.txt").read_text()
    version_fields = [re.search(r"set\(OpenBLAS_" + field + r"_VERSION\s+(\d+)\)", cmake_source)
                      for field in ("MAJOR", "MINOR", "PATCH")]
    if any(field is None for field in version_fields) or ".".join(field.group(1) for field in version_fields) != VERSION:
        raise RuntimeError("Source does not declare the pinned OpenBLAS version")
    flags = ["NO_LAPACK=1", "NO_LAPACKE=1", "NOFORTRAN=1", "USE_OPENMP=0", "USE_THREAD=1",
             "NUM_THREADS=4", "DYNAMIC_ARCH=0", "NO_AFFINITY=1", "BINARY=64", "BUILD_SINGLE=1",
             "BUILD_DOUBLE=0", "BUILD_COMPLEX=0", "BUILD_COMPLEX16=0", "TARGET=" + args.target,
             "PREFIX=" + str(prefix)]
    commands = [["make", "-j" + str(args.jobs), *flags], ["make", *flags, "install"]]
    logs = []
    for index, command in enumerate(commands):
        log = source.parent / f"openblas_{index}.log"
        print("Building workspace OpenBLAS" if index == 0 else "Installing into " + str(prefix), flush=True)
        with log.open("w") as output:
            subprocess.run(command, cwd=source, stdout=output, stderr=subprocess.STDOUT, check=True)
        logs.append(str(log))
    artifacts = sorted(path for path in (prefix / "lib").glob("libopenblas*.so*") if path.is_file())
    if not artifacts:
        raise RuntimeError("OpenBLAS shared library was not produced")
    record = {"version": VERSION, "source_url": "https://api.github.com/repos/OpenMathLib/OpenBLAS/tarball/v" + VERSION,
        "archive_sha256": archive_sha, "target": args.target, "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "build_commands": commands, "logs": logs, "prefix": str(prefix), "source": str(source),
        "artifacts": [{"path": str(path.resolve()), "sha256": sha(path)} for path in artifacts]}
    manifest_path.write_text(json.dumps(record, indent=2) + "\n")
    print("OpenBLAS build evidence: " + str(manifest_path), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
