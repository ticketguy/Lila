#!/usr/bin/env python3
"""
Build the isolated Exp E04 (dense_transformer) candidate shared library
(liblila_asi_dense_candidate.so) and C test suite (test_dense_transformer).

Never modifies source/engine/asi/asi_arch.c, source/engine/runtime/q4k.h,
or source/engine/asi/liblila_asi.so.
"""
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


def verify_protected_baselines() -> None:
    for rel, expected in EXPECTED.items():
        actual = digest(ROOT / rel)
        if actual != expected:
            raise RuntimeError(
                f"Protected baseline file modified! {rel}: expected={expected} actual={actual}"
            )


def strip_dense_stub(arch_src: str) -> str:
    stub = """const AsiArchHandler g_asi_arch_dense_transformer = {
    .arch_id = ASI_ARCH_DENSE_LLAMA,
    .name = "dense_transformer",
    .init_session = NULL,
    .free_session = NULL,
    .forward_token = NULL,
    .forward_batch = NULL,
    .reset_state = NULL,
};"""
    if arch_src.count(stub) != 1:
        raise RuntimeError("Could not locate unique g_asi_arch_dense_transformer stub in asi_arch.c")
    return arch_src.replace(stub, "/* g_asi_arch_dense_transformer provided by src/asi_dense.c */", 1)


def run(command: list[str], log: Path) -> None:
    print("Building " + log.stem, flush=True)
    result = subprocess.run(command, cwd=ENGINE, capture_output=True, text=True)
    log.write_text(result.stdout + result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"Build failed ({log}):\n{result.stderr[-6000:]}")
    if result.stderr.strip():
        print(result.stderr, end="")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=HERE / "build")
    parser.add_argument("--cc", default="gcc")
    parser.add_argument(
        "--sanitize",
        action="store_true",
        help="Compile both liblila_asi_dense_candidate.so and test_dense_transformer with ASan + UBSan",
    )
    args = parser.parse_args()

    verify_protected_baselines()

    build = args.build_dir.resolve()
    build.mkdir(parents=True, exist_ok=True)

    arch_copy = build / "asi_arch.c"
    arch_copy.write_text(strip_dense_stub((ENGINE / "asi/asi_arch.c").read_text()))

    includes = [
        "-I", str(ENGINE / "runtime"),
        "-I", str(ENGINE / "asi"),
        "-I", str(HERE / "include"),
    ]
    isa = ["-march=native"]
    if platform.machine().lower() in ("x86_64", "amd64"):
        isa += ["-mavx2", "-mfma", "-mf16c"]

    opt_flags = (
        ["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
        if args.sanitize
        else ["-O3"]
    )
    base_flags = [*opt_flags, *isa, "-Wall", "-Wextra", "-std=c11", "-pthread", "-fopenmp", "-fPIC", *includes]
    san_link = ["-fsanitize=address,undefined"] if args.sanitize else []

    dense_obj = build / "asi_dense.o"
    run(
        [args.cc, *base_flags, "-Werror", "-D_GNU_SOURCE", "-c", str(HERE / "src/asi_dense.c"), "-o", str(dense_obj)],
        build / "dense_object.log",
    )

    candidate = build / "liblila_asi_dense_candidate.so"
    so_cmd = [
        args.cc, *base_flags, "-shared", "-D_GNU_SOURCE",
        str(ENGINE / "asi/asi_v2.c"),
        str(arch_copy),
        str(ENGINE / "asi/lila_asi.c"),
        str(dense_obj),
        *san_link, "-lm", "-lpthread", "-Wl,-z,noexecstack",
        "-o", str(candidate),
    ]
    run(so_cmd, build / "candidate_build.log")

    test_bin = build / "test_dense_transformer"
    test_cmd = [
        args.cc, *base_flags, "-Werror", "-D_GNU_SOURCE",
        str(HERE / "tests/test_dense_transformer.c"),
        str(candidate),
        *san_link, "-lm", "-lpthread",
        "-Wl,-rpath,$ORIGIN",
        "-o", str(test_bin),
    ]
    run(test_cmd, build / "test_build.log")

    verify_protected_baselines()

    manifest = {
        "experiment": "Exp E04: standard dense transformer architecture support (ASI)",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "sanitizer": args.sanitize,
        "compiler": subprocess.check_output([args.cc, "--version"], text=True).splitlines()[0],
        "working_fingerprints_verified": EXPECTED,
        "artifacts": {
            p.name: {"path": str(p), "sha256": digest(p)}
            for p in (candidate, test_bin)
        },
    }
    (build / "candidate_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Built isolated candidate: {candidate}")
    print(f"Built test binary:        {test_bin} (sanitize={args.sanitize})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
