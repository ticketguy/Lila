#!/usr/bin/env python3
"""
Build the unified isolated Exp E03 + Exp E04 combined ASI shared library
(liblila_asi_combined.so) and run both sanitizer test suites
(test_lm_head_candidate and test_dense_transformer).

Never modifies source/engine/asi/asi_arch.c, source/engine/runtime/q4k.h,
or source/engine/asi/liblila_asi.so.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
ROOT = HERE.parents[2]
ENGINE = ROOT / "engine"

E03_DIR = EXPERIMENTS / "lm_head_candidate"
E04_DIR = EXPERIMENTS / "dense_transformer"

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


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise RuntimeError("Patch anchor changed or is ambiguous: " + old[:120])
    return source.replace(old, new, 1)


def patched_lila_asi(source: str) -> str:
    """Wire E03 lm_head_candidate onto E04 dense sessions via asi_dense_set_lm_head_hook."""
    source = replace_once(
        source,
        '#include "lila_asi.h"\n#include "asi_arch.h"',
        '#include "lila_asi.h"\n'
        '#include "asi_arch.h"\n'
        '#include "asi_dense.h"\n'
        '#include "lila_lm_head_candidate.h"\n\n'
        'typedef struct {\n'
        '    const AsiV2Cartridge *cart;\n'
        '    LilaLhcIndex *idx;\n'
        '    LilaLhcWorkspace *ws;\n'
        '    int fp32_ref;\n'
        '} DenseLhcHookCtx;\n\n'
        'static int dense_lhc_hook_cb(void *user_ctx,\n'
        '                             const AsiV2TensorEntry *lm_head,\n'
        '                             const float *x_norm,\n'
        '                             float *out_logits)\n'
        '{\n'
        '    DenseLhcHookCtx *ctx = (DenseLhcHookCtx *)user_ctx;\n'
        '    if (!ctx || !ctx->cart || !ctx->idx || !ctx->ws || !lm_head) return -1;\n'
        '    const uint8_t *w = ctx->cart->base + lm_head->data_offset;\n'
        '    return lila_lhc_forward_pool(ctx->idx, ctx->ws, NULL, NULL, w, x_norm, out_logits, ctx->fp32_ref);\n'
        '}',
    )

    source = replace_once(
        source,
        "struct LilaAsiSession {\n"
        "    LilaAsiModel *model;\n"
        "    AsiArchSession *arch_session;\n"
        "    uint32_t n_threads;\n"
        "};",
        "struct LilaAsiSession {\n"
        "    LilaAsiModel *model;\n"
        "    AsiArchSession *arch_session;\n"
        "    uint32_t n_threads;\n"
        "    DenseLhcHookCtx *dense_lhc;\n"
        "};",
    )

    source = replace_once(
        source,
        "    if (model->handler->init_session(&model->cart, max_ctx, n_threads,\n"
        "                                     &s->arch_session, err_buf, err_cap) != 0)\n"
        "    {\n"
        "        free(s);\n"
        "        return NULL;\n"
        "    }\n"
        "    return s;",
        "    if (model->handler->init_session(&model->cart, max_ctx, n_threads,\n"
        "                                     &s->arch_session, err_buf, err_cap) != 0)\n"
        "    {\n"
        "        free(s);\n"
        "        return NULL;\n"
        "    }\n"
        "    if (model->handler == &g_asi_arch_dense_transformer)\n"
        "    {\n"
        "        LilaLhcMode mode = lila_lhc_parse_mode(getenv(\"LILA_ASI_LMHEAD_MODE\"));\n"
        "        if (mode != LILA_LHC_MODE_OFF)\n"
        "        {\n"
        "            const AsiV2TensorEntry *lm_head = asi_dense_get_lm_head_tensor(s->arch_session);\n"
        "            const float *out_norm = asi_dense_get_output_norm_f32(s->arch_session);\n"
        "            const AsiV2ModelConfig *cfg = &model->cart.config;\n"
        "            if (lm_head && lm_head->quant_type == 14 &&\n"
        "                !(lm_head->layout_flags & ASI_TENSOR_LAYOUT_AVX2_REPACK) &&\n"
        "                cfg->hidden_size == 1024u && cfg->vocab_size > 0u)\n"
        "            {\n"
        "                uint32_t k = 1024u;\n"
        "                const char *k_env = getenv(\"LILA_ASI_LMHEAD_K\");\n"
        "                if (k_env && k_env[0] != '\\0')\n"
        "                {\n"
        "                    long kv = strtol(k_env, NULL, 10);\n"
        "                    if (kv >= 1) k = (uint32_t)kv;\n"
        "                }\n"
        "                if (k > cfg->vocab_size) k = cfg->vocab_size;\n"
        "                DenseLhcHookCtx *dctx = (DenseLhcHookCtx *)calloc(1, sizeof(DenseLhcHookCtx));\n"
        "                if (dctx)\n"
        "                {\n"
        "                    dctx->cart = &model->cart;\n"
        "                    const char *fp32_env = getenv(\"LILA_ASI_FP32_REF\");\n"
        "                    dctx->fp32_ref = (fp32_env && fp32_env[0] != '\\0' && strcmp(fp32_env, \"0\") != 0) ? 1 : 0;\n"
        "                    dctx->idx = lila_lhc_build_q6k(mode, model->cart.base + lm_head->data_offset,\n"
        "                                                   cfg->vocab_size, cfg->hidden_size, out_norm);\n"
        "                    dctx->ws = lila_lhc_workspace_create(cfg->vocab_size, k, 1u, 1u);\n"
        "                    if (dctx->idx && dctx->ws &&\n"
        "                        asi_dense_set_lm_head_hook(s->arch_session, dense_lhc_hook_cb, dctx) == 0)\n"
        "                    {\n"
        "                        s->dense_lhc = dctx;\n"
        "                    }\n"
        "                    else\n"
        "                    {\n"
        "                        lila_lhc_workspace_free(dctx->ws);\n"
        "                        lila_lhc_free(dctx->idx);\n"
        "                        free(dctx);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    return s;",
    )

    source = replace_once(
        source,
        "void lila_asi_session_free(LilaAsiSession *session)\n"
        "{\n"
        "    if (!session) return;\n"
        "    if (session->model && session->model->handler && session->model->handler->free_session)\n"
        "    {\n"
        "        session->model->handler->free_session(session->arch_session);\n"
        "    }\n"
        "    free(session);\n"
        "}",
        "void lila_asi_session_free(LilaAsiSession *session)\n"
        "{\n"
        "    if (!session) return;\n"
        "    if (session->dense_lhc)\n"
        "    {\n"
        "        if (session->arch_session)\n"
        "            asi_dense_set_lm_head_hook(session->arch_session, NULL, NULL);\n"
        "        lila_lhc_workspace_free(session->dense_lhc->ws);\n"
        "        lila_lhc_free(session->dense_lhc->idx);\n"
        "        free(session->dense_lhc);\n"
        "        session->dense_lhc = NULL;\n"
        "    }\n"
        "    if (session->model && session->model->handler && session->model->handler->free_session)\n"
        "    {\n"
        "        session->model->handler->free_session(session->arch_session);\n"
        "    }\n"
        "    free(session);\n"
        "}",
    )
    return source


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
        help="Build sanitizer test binaries (ASan+UBSan) alongside the -O3 combined shared library",
    )
    args = parser.parse_args()

    verify_protected_baselines()

    e03_mod = load_module("e03_build", E03_DIR / "build_candidate.py")
    e04_mod = load_module("e04_build", E04_DIR / "build_candidate.py")

    build = args.build_dir.resolve()
    build.mkdir(parents=True, exist_ok=True)

    # Generate combined asi_arch.c (E03 patches + E04 dense stub stripped)
    raw_arch = (ENGINE / "asi/asi_arch.c").read_text()
    combined_arch_src = e04_mod.strip_dense_stub(e03_mod.patched_arch(raw_arch))
    arch_copy = build / "asi_arch.c"
    arch_copy.write_text(combined_arch_src)

    # Generate combined lila_asi.c (wires E03 lm_head hook onto E04 dense sessions)
    lila_asi_copy = build / "lila_asi.c"
    lila_asi_copy.write_text(patched_lila_asi((ENGINE / "asi/lila_asi.c").read_text()))

    includes = [
        "-I", str(ENGINE / "runtime"),
        "-I", str(ENGINE / "asi"),
        "-I", str(E03_DIR / "include"),
        "-I", str(E03_DIR / "src"),
        "-I", str(E04_DIR / "include"),
    ]
    isa = ["-march=native"]
    if platform.machine().lower() in ("x86_64", "amd64"):
        isa += ["-mavx2", "-mfma", "-mf16c"]

    opt_flags = ["-O3", *isa, "-Wall", "-Wextra", "-std=c11", "-pthread", "-fopenmp", "-fPIC", *includes]

    # 1. Build optimized -O3 objects & liblila_asi_combined.so
    lhc_obj = build / "lm_head_candidate.o"
    run(
        [args.cc, *opt_flags, "-Wno-unknown-pragmas", "-c", str(E03_DIR / "src/lm_head_candidate.c"), "-o", str(lhc_obj)],
        build / "lhc_object.log",
    )

    dense_obj = build / "asi_dense.o"
    run(
        [args.cc, *opt_flags, "-Werror", "-D_GNU_SOURCE", "-c", str(E04_DIR / "src/asi_dense.c"), "-o", str(dense_obj)],
        build / "dense_object.log",
    )

    combined_so = build / "liblila_asi_combined.so"
    so_cmd = [
        args.cc, *opt_flags, "-shared", "-D_GNU_SOURCE",
        str(ENGINE / "asi/asi_v2.c"),
        str(arch_copy),
        str(lila_asi_copy),
        str(lhc_obj),
        str(dense_obj),
        "-lm", "-lpthread", "-fopenmp", "-Wl,-z,noexecstack",
        "-o", str(combined_so),
    ]
    run(so_cmd, build / "combined_build.log")

    # 2. Build test binaries (with ASan+UBSan when --sanitize is passed)
    test_opt = (
        ["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
        if args.sanitize
        else ["-O3"]
    )
    san_link = ["-fsanitize=address,undefined"] if args.sanitize else []
    test_flags = [*test_opt, *isa, "-Wall", "-Wextra", "-std=c11", "-pthread", "-fopenmp", "-fPIC", *includes]

    test_so = combined_so
    if args.sanitize:
        test_so = build / "liblila_asi_combined_asan.so"
        lhc_san_obj = build / "lm_head_candidate_asan.o"
        run(
            [args.cc, *test_flags, "-Wno-unknown-pragmas", "-c", str(E03_DIR / "src/lm_head_candidate.c"), "-o", str(lhc_san_obj)],
            build / "lhc_object_asan.log",
        )
        dense_san_obj = build / "asi_dense_asan.o"
        run(
            [args.cc, *test_flags, "-Werror", "-D_GNU_SOURCE", "-c", str(E04_DIR / "src/asi_dense.c"), "-o", str(dense_san_obj)],
            build / "dense_object_asan.log",
        )
        run(
            [
                args.cc, *test_flags, "-shared", "-D_GNU_SOURCE",
                str(ENGINE / "asi/asi_v2.c"),
                str(arch_copy),
                str(lila_asi_copy),
                str(lhc_san_obj),
                str(dense_san_obj),
                *san_link, "-lm", "-lpthread", "-fopenmp", "-Wl,-z,noexecstack",
                "-o", str(test_so),
            ],
            build / "combined_asan_build.log",
        )

    test_lhc_bin = build / "test_lm_head_candidate"
    run(
        [
            args.cc, *test_flags, "-Wno-unknown-pragmas", "-D_GNU_SOURCE",
            str(E03_DIR / "tests/test_lm_head_candidate.c"),
            str(E03_DIR / "src/lm_head_candidate.c"),
            str(E04_DIR / "src/asi_dense.c"),
            str(ENGINE / "asi/asi_v2.c"),
            str(lila_asi_copy),
            str(arch_copy),
            *san_link, "-lm", "-lpthread", "-fopenmp",
            "-o", str(test_lhc_bin),
        ],
        build / "test_lhc_build.log",
    )

    test_dense_bin = build / "test_dense_transformer"
    run(
        [
            args.cc, *test_flags, "-Werror", "-D_GNU_SOURCE",
            str(E04_DIR / "tests/test_dense_transformer.c"),
            str(test_so),
            *san_link, "-lm", "-lpthread",
            "-Wl,-rpath,$ORIGIN",
            "-o", str(test_dense_bin),
        ],
        build / "test_dense_build.log",
    )

    verify_protected_baselines()

    artifacts = {
        p.name: {"path": str(p), "sha256": digest(p)}
        for p in (combined_so, test_so, test_lhc_bin, test_dense_bin)
        if p.exists()
    }
    manifest = {
        "experiment": "Combined E03 (lm_head_candidate + spec_gate) + E04 (dense_transformer)",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "compiler": subprocess.check_output([args.cc, "--version"], text=True).splitlines()[0],
        "sanitizer_tests": args.sanitize,
        "working_fingerprints_verified": EXPECTED,
        "generated_arch_sha256": digest(arch_copy),
        "generated_lila_asi_sha256": digest(lila_asi_copy),
        "artifacts": artifacts,
    }
    (build / "combined_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Built combined library: {combined_so}", flush=True)
    print(f"Built E03 test binary:  {test_lhc_bin} (sanitize={args.sanitize})", flush=True)
    print(f"Built E04 test binary:  {test_dense_bin} (sanitize={args.sanitize})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
