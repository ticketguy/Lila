#!/usr/bin/env python3
"""Build E02 separately, retaining E01 and the unchanged production engine."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from engine.experiments.spec_verify import build_candidate as base


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=HERE / "build")
    parser.add_argument("--cc", default="gcc")
    parser.add_argument("--sanitize", action="store_true")
    args = parser.parse_args()
    build = args.build_dir.resolve()
    if build == (base.HERE / "build").resolve():
        parser.error("E02 must not overwrite E01")
    for name, expected in base.EXPECTED.items():
        if base.digest(ROOT / name) != expected:
            raise RuntimeError("Working baseline changed: " + name)
    build.mkdir(parents=True, exist_ok=True)
    frozen = build / "liblila_asi_working.so"
    if not frozen.exists():
        shutil.copy2(ROOT / "engine/asi/liblila_asi.so", frozen)
    if base.digest(frozen) != base.EXPECTED["engine/asi/liblila_asi.so"]:
        raise RuntimeError("Frozen baseline changed")
    arch = build / "asi_arch.c"
    source = base.patched_arch((base.ENGINE / "asi/asi_arch.c").read_text())
    arch.write_text(base.replace_once(source, '#include "q6_head_verify_internal.h"',
                                     '#include "q6_head_probe_internal.h"'))
    test_source = build / "test_spec_verify_probes.c"
    checks = base.replace_once((base.HERE / "tests/test_spec_verify.c").read_text(),
                               '#include "q6_head_verify_internal.h"',
                               '#include "q6_head_probe_internal.h"')
    checks = base.replace_once(checks, '{17, 18, 31, 32, 127, 128, 129}',
                               '{17, 18, 31, 32, 127, 128, 129, 511, 512, 513}')
    checks = base.replace_once(checks, 'int main(void) {', 'static int run_base_tests(void) {')
    test_source.write_text(checks + '\n' + (HERE / 'tests/probe_edges.c').read_text())
    isa = ["-march=native"]
    if platform.machine().lower() in ("x86_64", "amd64"):
        isa += ["-mavx2", "-mfma", "-mf16c"]
    flags = ["-O3", *isa, "-Wall", "-Wextra", "-std=c11", "-pthread", "-fPIC",
             "-I", str(base.ENGINE / "runtime"), "-I", str(base.ENGINE / "asi"),
             "-I", str(HERE / "src"), "-I", str(base.HERE / "include"),
             "-I", str(base.HERE / "src")]
    obj = build / "spec_verify.o"
    base.run([args.cc, *flags, "-c", str(base.HERE / "src/spec_verify.c"), "-o", str(obj)], build / "verifier_object.log")
    archive, shared = build / "liblila_spec_verify.a", build / "liblila_spec_verify.so"
    base.run(["ar", "rcs", str(archive), str(obj)], build / "verifier_static.log")
    base.run([args.cc, "-shared", str(obj), "-o", str(shared)], build / "verifier_shared.log")
    candidate = build / "liblila_asi_candidate.so"
    command = [args.cc, *flags, "-fopenmp", "-shared", "-D_GNU_SOURCE",
               str(base.ENGINE / "asi/asi_v2.c"), str(arch), str(base.ENGINE / "asi/lila_asi.c"),
               str(archive), "-lm", "-lpthread", "-fopenmp", "-Wl,-z,noexecstack", "-o", str(candidate)]
    base.run(command, build / "candidate_build.log")
    test_flags = flags
    if args.sanitize:
        test_flags = [flag for flag in flags if flag != "-O3"] + ["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
    test = build / "test_spec_verify"
    base.run([args.cc, *test_flags, "-fopenmp", str(test_source),
              str(base.HERE / "src/spec_verify.c"), "-lm", "-lpthread", "-o", str(test)], build / "test_build.log")
    inputs = [p for folder in (base.ENGINE / "asi", base.ENGINE / "runtime") for p in folder.glob("*.h")]
    inputs += [base.ENGINE / "asi/asi_v2.c", base.ENGINE / "asi/asi_arch.c", base.ENGINE / "asi/lila_asi.c",
               base.HERE / "build_candidate.py", *base.HERE.glob("src/*"), *base.HERE.glob("include/*"),
               base.HERE / "tests/test_spec_verify.c", HERE / "build_candidate.py", *HERE.glob("src/*")]
    inputs += list(HERE.glob("tests/*"))
    manifest = {
        "experiment": "E02: exact rival-token probes before streaming speculative head scores",
        "novelty_status": "unverified; extends E01 and uses its exact rejection rule",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "compiler": subprocess.check_output([args.cc, "--version"], text=True).splitlines()[0],
        "compile_command": command, "working_fingerprints": base.EXPECTED,
        "sources": {str(p.relative_to(ROOT)): base.digest(p) for p in sorted(set(inputs)) if p.is_file()},
        "generated_arch_sha256": base.digest(arch), "generated_test_sha256": base.digest(test_source),
        "artifacts": {p.name: {"path": str(p), "sha256": base.digest(p)} for p in (candidate, frozen, archive, shared, test)},
        "sanitizer_tests": args.sanitize,
        "scope": "Extra probe scores are counted separately. Live positions keep a full vocabulary scan. No language filter, training or changed weights.",
    }
    (build / "candidate_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Isolated E02 candidate: " + str(candidate), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
