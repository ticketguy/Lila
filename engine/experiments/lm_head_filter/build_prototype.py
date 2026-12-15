#!/usr/bin/env python3
"""Build the isolated Track 4 coarse-to-fine lm_head filter C prototype and test suite."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ENGINE = ROOT / "engine"

EXPECTED = {
    "engine/asi/asi_arch.c": "995717e12932f968d35e9c80bb8091bf0408fa1aac301d6287f98a4b254eb728",
    "engine/runtime/q4k.h": "b077c81c4337472eb7c1a7dd4e83aedf9389ec29d8a2f1ea1c88146b990f4578",
    "engine/asi/liblila_asi.so": "c3a468f080cbf6c594e46fa46edef09dc6578f900753ed70b2a627eb4e7e0c3d",
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run(command: list[str], log: Path) -> None:
    print("Building " + log.stem, flush=True)
    result = subprocess.run(command, cwd=ENGINE, capture_output=True, text=True)
    log.write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError("Build failed: " + str(log) + "\n" + result.stderr[-6000:])
    if result.stderr.strip():
        print(result.stderr, end="")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=HERE / "build")
    parser.add_argument("--cc", default="gcc")
    parser.add_argument("--sanitize", action="store_true", help="Build test binary with ASan and UBSan")
    args = parser.parse_args()

    for name, expected in EXPECTED.items():
        if digest(ROOT / name) != expected:
            raise RuntimeError("Protected baseline file changed: " + name)

    build = args.build_dir.resolve()
    build.mkdir(parents=True, exist_ok=True)

    includes = [
        "-I", str(ENGINE / "runtime"),
        "-I", str(ENGINE / "asi"),
        "-I", str(HERE / "include"),
        "-I", str(HERE / "src"),
    ]
    isa = ["-march=native"]
    if platform.machine().lower() in ("x86_64", "amd64"):
        isa += ["-mavx2", "-mfma", "-mf16c"]
    flags = ["-O3", *isa, "-Wall", "-Wextra", "-std=c11", "-pthread", "-fPIC", *includes]

    obj = build / "lm_head_filter.o"
    run([args.cc, *flags, "-fopenmp", "-c", str(HERE / "src/lm_head_filter.c"), "-o", str(obj)],
        build / "filter_object.log")

    archive = build / "liblila_lm_head_filter.a"
    run(["ar", "rcs", str(archive), str(obj)], build / "filter_static.log")

    shared = build / "liblila_lm_head_filter.so"
    run([args.cc, "-shared", "-fopenmp", str(obj), "-lm", "-o", str(shared)],
        build / "filter_shared.log")

    test_flags = list(flags)
    if args.sanitize:
        test_flags = [f for f in flags if f != "-O3"] + [
            "-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"
        ]
    test_bin = build / "test_lm_head_filter"
    run([
        args.cc, *test_flags, "-fopenmp", "-D_GNU_SOURCE",
        str(HERE / "tests/test_lm_head_filter.c"),
        str(HERE / "src/lm_head_filter.c"),
        str(ENGINE / "asi/asi_v2.c"),
        "-lm", "-lpthread", "-fopenmp", "-o", str(test_bin)
    ], build / "test_build.log")

    manifest = {
        "experiment": "Track 4: Two-stage coarse-to-fine full-vocabulary Q6_K lm_head screening prototype",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "working_fingerprints_verified": EXPECTED,
        "artifacts": {
            p.name: {"path": str(p), "sha256": digest(p)}
            for p in (archive, shared, test_bin)
        },
        "sanitizer": args.sanitize,
    }
    (build / "prototype_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Built Track 4 prototype: " + str(test_bin), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
