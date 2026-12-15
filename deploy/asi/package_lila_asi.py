#!/usr/bin/env python3
"""
Package the standalone Lila ASI Runtime SDK (`lila-asi` v2.6.0) into a self-contained
distribution folder (`dist/lila-asi-linux-x86_64/`) that can be used directly
or pushed as an independent open-source repository to `ticketlabs`.

Included in the standalone bundle:
  - bin/asi-cli             : 1-command CLI (`pack`, `info`, `run`, `chat`, `bench`)
  - bin/lila-asi-cli        : Native C11 CLI binary (zero Python required)
  - lib/liblila_asi.so      : Promoted C11 ASI v2.7 engine (Sieve + E05 v2 + E06 + Vision V1-V9 + E07)
  - lib/libasi_v2.so        : Q6_K AVX2 repacker + Ed25519 signing helper library
  - include/*.h             : Public C11 headers (`asi_v2.h`, `lila_asi.h`, `asi_vision.h`, `asi_graph.h`, ...)
  - csrc/                   : Full C11 engine source + standalone Makefile & CMakeLists.txt
  - python/lila_asi/        : Python SDK (`AsiRuntime`, `AsiVisionSession`, `convert_gguf_to_asi_v2`)
  - pyproject.toml          : Standard PEP 621 file so `pip install .` / `pip install .[vision]` works
  - README.md               : Quickstart guide (CLI, Python, Multimodal `.asiv`, and C11 examples)
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_DIR = REPO_ROOT / "engine"
ASI_DIR = ENGINE_DIR / "asi"
CORE_DIR = REPO_ROOT / "src" / "core"
DEFAULT_DIST_DIR = REPO_ROOT / "dist" / "lila-asi-linux-x86_64"
AGPL_LICENSE_PATH = REPO_ROOT / "deploy" / "licenses" / "AGPL-3.0.txt"


ASI_CLI_SOURCE = r'''#!/usr/bin/env python3
"""
asi-cli — Unified Command-Line Interface for Lila ASI v2.7 Cartridges (.asi / .asiv)

Subcommands:
  asi-cli pack  <input.gguf> [-o <output.asi|.asiv>] [--mmproj <mmproj.gguf>]
  asi-cli info  <model.asi|mmproj.asiv>
  asi-cli run   <model.asi> -p "Prompt" [--asiv mmproj.asiv --image img.png] [-n 256] [-t 2]
  asi-cli chat  <model.asi> [-t 2] [--ctx 8192] [--mode fast|balanced|exact]
  asi-cli bench <model.asi> [-n 64] [-t 2] [--mode fast|balanced|exact]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PY_DIR = ROOT / "python"
if PY_DIR.is_dir():
    sys.path.insert(0, str(PY_DIR))
else:
    # Running directly from repo tree
    REPO_SRC = HERE.parents[1]
    sys.path.insert(0, str(REPO_SRC))
    sys.path.insert(0, str(REPO_SRC / "engine" / "asi"))


def _load_sdk():
    try:
        from lila_asi import AsiRuntime, apply_asi_mode_preset, convert_gguf_to_asi_v2
        return AsiRuntime, apply_asi_mode_preset, convert_gguf_to_asi_v2
    except ImportError:
        from src.core.asi_backend import AsiRuntime, apply_asi_mode_preset
        from gguf_to_asi_v2 import convert_gguf_to_asi_v2
        return AsiRuntime, apply_asi_mode_preset, convert_gguf_to_asi_v2


def _load_vision_session_cls():
    try:
        from lila_asi import AsiVisionSession
        if AsiVisionSession is not None:
            return AsiVisionSession
    except ImportError:
        pass
    from asi_vision_sdk import AsiVisionSession
    return AsiVisionSession


def cmd_pack(args: argparse.Namespace) -> int:
    _, _, convert_gguf_to_asi_v2 = _load_sdk()
    gguf_path = Path(args.gguf).expanduser().resolve()
    out_path = Path(args.output).expanduser().resolve() if args.output else None
    mmproj = Path(args.mmproj).expanduser().resolve() if args.mmproj else None
    t0 = time.perf_counter()
    out = convert_gguf_to_asi_v2(gguf_path, out_path, mmproj_path=mmproj)
    dt = time.perf_counter() - t0
    sz_mib = out.stat().st_size / (1024.0 * 1024.0)
    print(f"[asi-cli] Packed {gguf_path.name} -> {out} ({sz_mib:.2f} MiB in {dt:.2f}s)")
    if mmproj is not None and out.suffix.lower() != ".asiv":
        asiv_out = out.with_suffix(".asiv")
        if asiv_out.is_file():
            print(f"[asi-cli] Packed vision sidecar -> {asiv_out} ({asiv_out.stat().st_size / (1024.0 * 1024.0):.2f} MiB)")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    model_path = Path(args.model).expanduser().resolve()
    if model_path.suffix.lower() == ".asiv":
        AsiVisionSession = _load_vision_session_cls()
        vs = AsiVisionSession(model_path)
        try:
            vh = vs.header
            print(f"ASIV Sidecar   : {model_path}")
            print(f"Adapter ID     : {int(vh.adapter_id)}")
            print(f"Layers         : {int(vh.n_layers)} (hidden={int(vh.hidden_size)}, intermediate={int(vh.intermediate_size)})")
            print(f"Projection Dim : {int(vh.projection_dim)} (expected_llm_arch={int(vh.expected_llm_arch_id)})")
            print(f"Patch / Merge  : patch={int(vh.patch_size)}, merge={int(vh.spatial_merge_size)}")
            print(f"Universal Graph: {bool(vs.has_graph())}")
            print(f"Pairing Bridge : {bool(vs.has_pairing())}")
        finally:
            vs.close()
        return 0
    native_cli = HERE / "lila-asi-cli"
    if not native_cli.is_file():
        native_cli = HERE.parents[1] / "engine" / "lila-asi-cli"
    if native_cli.is_file() and os.access(native_cli, os.X_OK):
        return subprocess.call([str(native_cli), str(args.model), "--info"])
    AsiRuntime, _, _ = _load_sdk()
    rt = AsiRuntime(str(args.model), n_ctx=256, n_threads=1)
    try:
        cfg = rt._cfg
        print(f"ASI Cartridge : {args.model}")
        print(f"Engine        : {rt.runtime_label}")
        print(f"Layers        : {cfg.n_layers} (hidden={cfg.hidden_size}, intermediate={cfg.intermediate_size})")
        print(f"Attention     : heads={cfg.n_heads}, kv_heads={cfg.n_kv_heads}, head_dim={cfg.head_dim}")
        print(f"Vocabulary    : {cfg.vocab_size} tokens (max_seq_len={cfg.max_seq_len})")
        print(f"E05 Grammar   : {'supported' if getattr(rt, '_supports_e05', False) else 'off'}")
    finally:
        rt.close()
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    AsiRuntime, apply_asi_mode_preset, _ = _load_sdk()
    apply_asi_mode_preset(args.mode)
    rt = AsiRuntime(str(args.model), n_ctx=args.ctx, n_threads=args.threads)
    try:
        asiv_path = getattr(args, "asiv", None)
        if asiv_path:
            rt.attach_vision(Path(asiv_path).expanduser().resolve())
        elif getattr(args, "image", None):
            stem_asiv = Path(args.model).expanduser().resolve().with_suffix(".asiv")
            if stem_asiv.is_file():
                rt.attach_vision(stem_asiv)
        messages = []
        if args.system:
            messages.append({"role": "system", "content": args.system})
        if getattr(args, "image", None):
            content = [
                {"type": "image_url", "image_url": {"url": str(Path(p).expanduser().resolve())}}
                for p in args.image
            ]
            content.append({"type": "text", "text": args.prompt})
            messages.append({"role": "user", "content": content})
        else:
            messages.append({"role": "user", "content": args.prompt})
        t0 = time.perf_counter()
        n_chunks = 0
        for ev in rt.create_chat_completion(
            messages,
            max_tokens=args.max_tokens,
            temperature=args.temp,
            stream=True,
        ):
            piece = ev["choices"][0]["delta"].get("content", "")
            if piece:
                sys.stdout.write(piece)
                sys.stdout.flush()
                n_chunks += 1
        dt = max(1e-6, time.perf_counter() - t0)
        sys.stdout.write("\n")
        print(f"\n[asi-cli] mode={args.mode} | chunks={n_chunks} | wall={dt:.2f}s ({n_chunks / dt:.2f} chunks/s)", file=sys.stderr)
    finally:
        rt.close()
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    AsiRuntime, apply_asi_mode_preset, _ = _load_sdk()
    apply_asi_mode_preset(args.mode)
    rt = AsiRuntime(str(args.model), n_ctx=args.ctx, n_threads=args.threads)
    messages = [{"role": "system", "content": args.system}]
    print(f"=== Lila ASI Interactive Chat ({rt.runtime_label}, ctx={args.ctx}) ===")
    print("Type 'exit' or Ctrl-D to quit.\n")
    try:
        while True:
            try:
                user_in = input("You > ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_in:
                continue
            if user_in.lower() in {"exit", "quit", "/quit", "/exit"}:
                break
            messages.append({"role": "user", "content": user_in})
            sys.stdout.write("ASI > ")
            sys.stdout.flush()
            reply_parts = []
            for ev in rt.create_chat_completion(
                messages,
                max_tokens=args.max_tokens,
                temperature=args.temp,
                stream=True,
            ):
                piece = ev["choices"][0]["delta"].get("content", "")
                if piece:
                    sys.stdout.write(piece)
                    sys.stdout.flush()
                    reply_parts.append(piece)
            sys.stdout.write("\n\n")
            messages.append({"role": "assistant", "content": "".join(reply_parts)})
    finally:
        rt.close()
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    native_cli = HERE / "lila-asi-cli"
    if not native_cli.is_file():
        native_cli = HERE.parents[1] / "engine" / "lila-asi-cli"
    if native_cli.is_file() and os.access(native_cli, os.X_OK):
        return subprocess.call([
            str(native_cli),
            str(args.model),
            "--bench",
            "-t", str(args.threads),
            "-n", str(args.max_tokens),
            "--mode", args.mode,
        ])
    return cmd_run(args)


def main() -> int:
    ap = argparse.ArgumentParser(prog="asi-cli", description="Lila ASI v2.7 Standalone CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Convert any .gguf model or vision mmproj into an .asi / .asiv cartridge")
    p_pack.add_argument("gguf", help="Input .gguf path")
    p_pack.add_argument("-o", "--output", default=None, help="Output .asi or .asiv path (auto-detected if omitted)")
    p_pack.add_argument("--mmproj", default=None, help="Optional vision projector .gguf")
    p_pack.set_defaults(func=cmd_pack)

    p_info = sub.add_parser("info", help="Inspect an .asi or .asiv cartridge header, sections, and architecture")
    p_info.add_argument("model", help="Path to .asi or .asiv cartridge")
    p_info.set_defaults(func=cmd_info)

    p_run = sub.add_parser("run", help="Run single-turn streaming generation (optional multimodal --asiv + --image)")
    p_run.add_argument("model", help="Path to .asi cartridge")
    p_run.add_argument("-p", "--prompt", required=True, help="User prompt")
    p_run.add_argument("-s", "--system", default="You are a helpful assistant.", help="System prompt")
    p_run.add_argument("--asiv", default=None, help="Optional .asiv vision sidecar path")
    p_run.add_argument("--image", action="append", default=None, help="Optional image file path (repeatable)")
    p_run.add_argument("-n", "--max-tokens", type=int, default=256, help="Max tokens to generate")
    p_run.add_argument("-t", "--threads", type=int, default=2, help="CPU threads")
    p_run.add_argument("--ctx", type=int, default=4096, help="Context window tokens")
    p_run.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (0 = greedy)")
    p_run.add_argument("--mode", choices=["fast", "balanced", "exact"], default="fast", help="Engine preset")
    p_run.set_defaults(func=cmd_run)

    p_chat = sub.add_parser("chat", help="Interactive multi-turn chat with automatic session prefix reuse")
    p_chat.add_argument("model", help="Path to .asi cartridge")
    p_chat.add_argument("-s", "--system", default="You are a helpful assistant.", help="System prompt")
    p_chat.add_argument("-n", "--max-tokens", type=int, default=512, help="Max tokens per turn")
    p_chat.add_argument("-t", "--threads", type=int, default=2, help="CPU threads")
    p_chat.add_argument("--ctx", type=int, default=8192, help="Context window tokens")
    p_chat.add_argument("--temp", type=float, default=0.6, help="Sampling temperature")
    p_chat.add_argument("--mode", choices=["fast", "balanced", "exact"], default="fast", help="Engine preset")
    p_chat.set_defaults(func=cmd_chat)

    p_bench = sub.add_parser("bench", help="Run native prefill & decode speed benchmark")
    p_bench.add_argument("model", help="Path to .asi cartridge")
    p_bench.add_argument("-n", "--max-tokens", type=int, default=64, help="Decode tokens")
    p_bench.add_argument("-t", "--threads", type=int, default=2, help="CPU threads")
    p_bench.add_argument("--mode", choices=["fast", "balanced", "exact"], default="fast", help="Engine preset")
    p_bench.set_defaults(func=cmd_bench)

    args = ap.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
'''


LILA_ASI_INIT_PY = '''"""
lila_asi — Standalone Python SDK for Lila ASI v2.7 Cartridges (.asi + .asiv Universal Vision)

Usage:
    from lila_asi import AsiRuntime, convert_gguf_to_asi_v2

    # 1. Pack any GGUF (text LLM -> .asi, vision mmproj -> .asiv automatically):
    # convert_gguf_to_asi_v2("model.gguf", "model.asi")
    # convert_gguf_to_asi_v2("mmproj.gguf")

    # 2. Run inference (with optional .asiv vision attachment):
    llm = AsiRuntime("model.asi", n_ctx=8192, n_threads=2)
    resp = llm.create_chat_completion([{"role": "user", "content": "Hello!"}])
    print(resp["choices"][0]["message"]["content"])
"""

from .asi_backend import (
    ASI_ENGINE_VERSION,
    ASI_MODE_PRESETS,
    AsiBpeTokenizer,
    AsiRuntime,
    active_asi_label,
    apply_asi_mode_preset,
    describe_asi_modes,
    get_asi_mode_preset,
)
from .gguf_to_asi_v2 import convert_gguf_to_asi_v2
from .gguf_to_asiv import convert_mmproj_to_asiv, is_vision_gguf

try:
    from .asi_vision_sdk import (
        AdaptiveVisionController,
        CoordTransformChain,
        EncodedImage,
        AsiVisionSession,
        VisualEvidenceLedger,
    )
except ImportError:  # numpy/Pillow optional for pure text deployments
    AdaptiveVisionController = None  # type: ignore[assignment]
    CoordTransformChain = None  # type: ignore[assignment]
    EncodedImage = None  # type: ignore[assignment]
    AsiVisionSession = None  # type: ignore[assignment]
    VisualEvidenceLedger = None  # type: ignore[assignment]

__all__ = [
    "ASI_ENGINE_VERSION",
    "ASI_MODE_PRESETS",
    "AdaptiveVisionController",
    "AsiBpeTokenizer",
    "AsiRuntime",
    "AsiVisionSession",
    "CoordTransformChain",
    "EncodedImage",
    "VisualEvidenceLedger",
    "active_asi_label",
    "apply_asi_mode_preset",
    "convert_gguf_to_asi_v2",
    "convert_mmproj_to_asiv",
    "describe_asi_modes",
    "get_asi_mode_preset",
    "is_vision_gguf",
]
'''


PYPROJECT_TOML = '''[build-system]
requires = ["setuptools>=64"]
build-backend = "setuptools.build_meta"

[project]
name = "lila-asi"
version = "2.6.0"
description = "Lila ASI v2.7 Standalone C11 + Python Inference Runtime (Universal 8-Quant, Sieve lm_head, E05 Sparse Grammar, E06 State Tree, Universal .asiv Vision, Ed25519)"
readme = "README.md"
requires-python = ">=3.10"
license = {text = "AGPL-3.0-only"}
authors = [{name = "TicketLabs (Harboria Labs)"}]
dependencies = []

[project.optional-dependencies]
vision = ["numpy>=1.24", "Pillow>=10.0"]

[tool.setuptools]
package-dir = {"" = "python"}

[tool.setuptools.packages.find]
where = ["python"]

[tool.setuptools.package-data]
lila_asi = ["*.so"]
'''


CSRC_CMAKE = '''cmake_minimum_required(VERSION 3.18)
project(lila_asi VERSION 2.6.0 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(LILA_ASI_SOURCES
    asi_ed25519.c
    asi_v2.c
    asi_arch.c
    asi_dense.c
    lila_lm_head_candidate.c
    lila_asi.c
    asi_grammar_sparse.c
    e05_bridge.c
    asi_state_centric.c
    asi_kernels.c
    asi_graph.c
    asi_pairing.c
    asi_vision.c
    asi_mcu.c
    lila_asi_mobile_jni.c
)

add_library(lila_asi SHARED ${LILA_ASI_SOURCES})
add_library(lila_asi_static STATIC ${LILA_ASI_SOURCES})
set_target_properties(lila_asi_static PROPERTIES OUTPUT_NAME lila_asi)

target_include_directories(lila_asi PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(lila_asi_static PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

target_compile_definitions(lila_asi PRIVATE _GNU_SOURCE)
target_compile_definitions(lila_asi_static PRIVATE _GNU_SOURCE)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    if(NOT MSVC)
        target_compile_options(lila_asi PRIVATE -O3 -mavx2 -mfma -mf16c)
        target_compile_options(lila_asi_static PRIVATE -O3 -mavx2 -mfma -mf16c)
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
    if(NOT MSVC)
        target_compile_options(lila_asi PRIVATE -O3 -march=armv8.2-a+dotprod+fp16)
        target_compile_options(lila_asi_static PRIVATE -O3 -march=armv8.2-a+dotprod+fp16)
    endif()
endif()

find_package(Threads REQUIRED)
target_link_libraries(lila_asi PRIVATE Threads::Threads m)
target_link_libraries(lila_asi_static PRIVATE Threads::Threads m)

find_package(OpenMP QUIET)
if(OpenMP_C_FOUND)
    target_link_libraries(lila_asi PRIVATE OpenMP::OpenMP_C)
    target_link_libraries(lila_asi_static PRIVATE OpenMP::OpenMP_C)
endif()

if(ANDROID)
    find_library(LOG_LIB log)
    if(LOG_LIB)
        target_link_libraries(lila_asi PRIVATE ${LOG_LIB})
    endif()
endif()

if(NOT ANDROID AND NOT IOS)
    add_executable(lila-asi-cli asi_v2_cli.c)
    target_link_libraries(lila-asi-cli PRIVATE lila_asi_static Threads::Threads m)
    if(OpenMP_C_FOUND)
        target_link_libraries(lila-asi-cli PRIVATE OpenMP::OpenMP_C)
    endif()
endif()
'''


CSRC_MOBILE_JNI = '''/*
 * lila_asi_mobile_jni.c — High-Level C11 & Android JNI Mobile Bridge for Mode 1 (On-Device Offline)
 *
 * Exposes:
 *   1. Simple C11 text-to-text API (`lila_asi_mobile_generate_utf8`) for iOS Swift, Flutter FFI,
 *      React Native JSI, and Desktop C/C++ apps (using embedded ASI_SEC_TOKENIZER BPE).
 *   2. Android JNI bindings (`Java_com_ticketlabs_lilaasi_LilaAsiEngine_*`) when compiled under
 *      Android NDK (`__ANDROID__` / `<jni.h>`).
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "lila_asi.h"
#include "asi_grammar_sparse.h"
#include "asi_state_centric.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>

typedef struct {
    LilaAsiModel      *model;
    LilaAsiSession    *session;
    AsiV2ModelConfig   cfg;
    AsiGrammarVocab    vocab;
    int                vocab_ok;
    float             *logits;
    uint64_t           rng;
} LilaAsiMobileHandle;

LilaAsiMobileHandle *lila_asi_mobile_open(const char *asi_path,
                                          uint32_t max_ctx,
                                          uint32_t n_threads,
                                          char *err_buf,
                                          size_t err_cap)
{
    LilaAsiMobileHandle *h = (LilaAsiMobileHandle *)calloc(1, sizeof(LilaAsiMobileHandle));
    if (!h) return NULL;
    h->rng = 0x9E3779B97F4A7C15ULL;
    h->model = lila_asi_open(asi_path, err_buf, err_cap);
    if (!h->model) { free(h); return NULL; }
    lila_asi_model_info(h->model, &h->cfg);
    h->session = lila_asi_session_create(h->model, max_ctx ? max_ctx : 2048u, n_threads ? n_threads : 2u, err_buf, err_cap);
    if (!h->session) { lila_asi_close(h->model); free(h); return NULL; }
    h->logits = (float *)calloc(h->cfg.vocab_size, sizeof(float));
    const void *sec_ptr = NULL;
    size_t sec_sz = 0;
    if (lila_asi_get_section(h->model, ASI_SEC_TOKENIZER, &sec_ptr, &sec_sz) == 0 && sec_ptr && sec_sz > 0) {
        if (asi_grammar_vocab_from_asi_json(&h->vocab, sec_ptr, sec_sz) == 0) {
            h->vocab_ok = 1;
        }
    }
    return h;
}

void lila_asi_mobile_close(LilaAsiMobileHandle *h)
{
    if (!h) return;
    if (h->vocab_ok) asi_grammar_vocab_free(&h->vocab);
    free(h->logits);
    if (h->session) lila_asi_session_free(h->session);
    if (h->model) lila_asi_close(h->model);
    free(h);
}

int lila_asi_mobile_generate_utf8(LilaAsiMobileHandle *h,
                                  const char *prompt_utf8,
                                  uint32_t max_new_tokens,
                                  float temperature,
                                  char *out_utf8,
                                  size_t out_cap)
{
    if (!h || !h->vocab_ok || !prompt_utf8 || !out_utf8 || out_cap == 0) return -1;
    out_utf8[0] = '\\0';
    int32_t prompt_ids[2048];
    int n_prompt = asi_grammar_vocab_greedy_encode(&h->vocab, prompt_utf8, strlen(prompt_utf8), prompt_ids, 2048u);
    if (n_prompt <= 0) return -1;

    lila_asi_session_reset(h->session);
    if (lila_asi_eval_batch(h->session, prompt_ids, (uint32_t)n_prompt, 0u, h->logits) != 0) return -1;

    uint32_t pos = (uint32_t)n_prompt;
    size_t written = 0;
    for (uint32_t step = 0; step < max_new_tokens; ++step) {
        AsiSampleStats stats;
        int32_t tok = lila_asi_sample_ex(h->logits, h->cfg.vocab_size, temperature, 20u, 0.95f, &h->rng, &stats);
        if (tok < 0 || (uint32_t)tok >= h->vocab.vocab_size) break;
        const char *piece = h->vocab.tokens[tok];
        uint32_t plen = h->vocab.token_lens[tok];
        if (piece && plen > 0) {
            if (plen == 10 && memcmp(piece, "<|im_end|>", 10) == 0) break;
            if (written + plen + 1 < out_cap) {
                memcpy(out_utf8 + written, piece, plen);
                written += plen;
                out_utf8[written] = '\\0';
            }
        }
        if (step + 1u < max_new_tokens) {
            if (lila_asi_eval_token(h->session, tok, pos++, h->logits) != 0) break;
        }
    }
    return (int)written;
}

#if defined(__ANDROID__)
#include <jni.h>

JNIEXPORT jlong JNICALL
Java_com_ticketlabs_lilaasi_LilaAsiEngine_nativeOpen(JNIEnv *env, jclass clazz, jstring jpath, jint maxCtx, jint nThreads)
{
    (void)clazz;
    const char *path = (*env)->GetStringUTFChars(env, jpath, NULL);
    char err[256] = {0};
    LilaAsiMobileHandle *h = lila_asi_mobile_open(path, (uint32_t)maxCtx, (uint32_t)nThreads, err, sizeof(err));
    (*env)->ReleaseStringUTFChars(env, jpath, path);
    return (jlong)(intptr_t)h;
}

JNIEXPORT jstring JNICALL
Java_com_ticketlabs_lilaasi_LilaAsiEngine_nativeGenerate(JNIEnv *env, jclass clazz, jlong handle, jstring jprompt, jint maxTokens, jfloat temp)
{
    (void)clazz;
    LilaAsiMobileHandle *h = (LilaAsiMobileHandle *)(intptr_t)handle;
    if (!h) return (*env)->NewStringUTF(env, "");
    const char *prompt = (*env)->GetStringUTFChars(env, jprompt, NULL);
    char *buf = (char *)calloc(65536, 1);
    if (buf) {
        lila_asi_mobile_generate_utf8(h, prompt, (uint32_t)maxTokens, (float)temp, buf, 65536);
    }
    (*env)->ReleaseStringUTFChars(env, jprompt, prompt);
    jstring res = (*env)->NewStringUTF(env, buf ? buf : "");
    free(buf);
    return res;
}

JNIEXPORT void JNICALL
Java_com_ticketlabs_lilaasi_LilaAsiEngine_nativeClose(JNIEnv *env, jclass clazz, jlong handle)
{
    (void)env;
    (void)clazz;
    lila_asi_mobile_close((LilaAsiMobileHandle *)(intptr_t)handle);
}
#endif
'''


CSRC_MAKEFILE = '''# Standalone Makefile for Lila ASI v2.7 C11 Engine (TicketLabs Open-Source Bundle)
UNAME_M := $(shell uname -m)
UNAME_S := $(shell uname -s)
CC := gcc
CFLAGS := -O3 -Wall -Wextra -std=c11 -pthread -fopenmp -D_GNU_SOURCE
LDFLAGS := -lm -lpthread -fopenmp

ifeq ($(UNAME_S),Linux)
    LDFLAGS += -Wl,-z,noexecstack
endif

ifeq ($(UNAME_M),x86_64)
    CFLAGS += -march=native -mavx2 -mfma -mf16c
else ifneq ($(filter $(UNAME_M),aarch64 arm64),)
    CFLAGS += -march=armv8.2-a+dotprod+fp16
endif

LIB_SRC := asi_ed25519.c asi_v2.c asi_arch.c asi_dense.c lila_lm_head_candidate.c lila_asi.c asi_grammar_sparse.c e05_bridge.c asi_state_centric.c asi_kernels.c asi_graph.c asi_pairing.c asi_vision.c asi_mcu.c

.PHONY: all clean

all: ../lib/liblila_asi.so ../lib/libasi_v2.so ../bin/lila-asi-cli

../lib/liblila_asi.so: $(LIB_SRC)
	mkdir -p ../lib ../python/lila_asi
	$(CC) $(CFLAGS) -fPIC -shared -I . -o $@ $(LIB_SRC) $(LDFLAGS)
	cp -f $@ ../python/lila_asi/liblila_asi.so

../lib/libasi_v2.so: asi_v2.c asi_ed25519.c
	mkdir -p ../lib ../python/lila_asi
	$(CC) $(CFLAGS) -fPIC -shared -I . -o $@ asi_v2.c asi_ed25519.c
	cp -f $@ ../python/lila_asi/libasi_v2.so

../bin/lila-asi-cli: asi_v2_cli.c $(LIB_SRC)
	mkdir -p ../bin
	$(CC) $(CFLAGS) -I . asi_v2_cli.c $(LIB_SRC) -o $@ $(LDFLAGS)

clean:
	rm -f ../lib/liblila_asi.so ../lib/libasi_v2.so ../bin/lila-asi-cli ../python/lila_asi/*.so
'''


STANDALONE_README = '''# Lila ASI v2.7 (`lila-asi`) — Active System Image + Universal `.asiv` Vision Runtime

`lila-asi` is a standalone C11 + Python inference runtime and cartridge format (`.asi` for LLMs, `.asiv` for vision encoders/projectors) built for fast local CPU inference on **hybrid Gated DeltaNet + Full-Attention** models (`Qwen3.5`, `Qwen3.5-VL`), **dense Transformers** (`Llama`, `Qwen2`, `Qwen3`, `Gemma`), and **Universal ViT / Multimodal Encoders** via declarative `ASIG0001` computation graphs.

Supports universal 8-format quantization (**`F32`**, **`F16`**, **`BF16`**, **`Q4_0`**, **`Q8_0`**, **`Q4_K`**, **`Q5_K`**, **`Q6_K`**) across both the **Sieve `1bit1024` two-stage `lm_head`** and **E05 v2 Grammar-Aware Sparse Head**.

## How It Compares to `llama.cpp`

| Component | `llama.cpp` Equivalent | `lila-asi` Component | Key Capabilities |
|---|---|---|---|
| **Model File** | `.gguf` | **`.asi` (`ASI v2` Cartridge)** | Page-aligned (`4096B`), zero-copy `mmap`, per-section **CRC-64** integrity verification, embedded tokenizer + chat template. |
| **Core C Library** | `libllama.so` + `llama.h` | **`lib/liblila_asi.so`** + `include/lila_asi.h` | Pure C11 with AVX2/FMA/F16C kernels across 8 quant formats, universal **Sieve `1bit1024` two-stage `lm_head`**, **E05 v2 Grammar-Aware Sparse Head** (up to 512 tools, optional args, RFC-8259 UTF-8 strings), and **E06 State-Centric Runtime** (16-slot Copy-on-Write State Tree `ASITREE1` + `SIGKILL`-recoverable Session WAL + confidence sampler `lila_asi_sample_ex`). |
| **CLI Tool** | `llama-cli` / `llama-bench` | **`bin/asi-cli`** & **`bin/lila-asi-cli`** | 1-command GGUF -> `.asi` packing, cartridge inspection, streaming prompt execution, interactive multi-turn chat, and native speed benchmarking. |
| **Python SDK** | `llama-cpp-python` | **`python/lila_asi`** (`from lila_asi import AsiRuntime`) | Pure Python stdlib `ctypes` wrapper (**zero pip dependencies**) exposing an OpenAI-compatible `.create_chat_completion(messages, stream=True)` API with automatic RAM + disk system-prompt prefix caching (`ASIPFX01`). |

---

## 1. Command-Line Quickstart (`asi-cli` & `lila-asi-cli`)

### A. Convert any `.gguf` (LLM or Vision `mmproj`) into `.asi` / `.asiv`
```bash
# Auto-detects LLM GGUF (-> model.asi) or vision mmproj GGUF (-> mmproj.asiv)
./bin/asi-cli pack /path/to/model.gguf -o model.asi
./bin/asi-cli pack /path/to/mmproj.gguf -o mmproj.asiv

# Or pack paired text + vision together in one shot:
./bin/asi-cli pack /path/to/model.gguf -o model.asi --mmproj /path/to/mmproj.gguf
```

### B. Inspect cartridge or `.asiv` vision sidecar headers, sections, and CRC-64
```bash
./bin/asi-cli info model.asi
./bin/asi-cli info mmproj.asiv
```

### C. Run streaming generation or interactive chat
```bash
# Single turn
./bin/asi-cli run model.asi -p "Explain recursion in two sentences." --mode fast

# Interactive multi-turn chat (reuses DeltaNet + KV prefix across turns)
./bin/asi-cli chat model.asi --ctx 8192 --mode fast

# Native C11 benchmark (zero Python overhead)
./bin/lila-asi-cli model.asi --bench -t 2 -n 64 --mode fast
```

---

## 2. Python Quickstart (Zero Third-Party Dependencies)

Install into any virtualenv with `pip install .` or add `python/` to `PYTHONPATH`:

```python
from lila_asi import AsiRuntime, apply_asi_mode_preset

apply_asi_mode_preset("fast")  # "fast" (default Sieve), "balanced", or "exact"
llm = AsiRuntime("model.asi", n_ctx=8192, n_threads=2)

# Non-streaming
resp = llm.create_chat_completion([
    {"role": "system", "content": "You are a concise assistant."},
    {"role": "user", "content": "What is 17 * 23?"},
], max_tokens=128, temperature=0.0)
print(resp["choices"][0]["message"]["content"])

# Streaming (UTF-8 safe across multi-byte token boundaries)
for chunk in llm.create_chat_completion([
    {"role": "user", "content": "Write a haiku about systems programming."},
], stream=True):
    print(chunk["choices"][0]["delta"].get("content", ""), end="", flush=True)

llm.close()
```

---

## 3. C11 API Quickstart (`include/lila_asi.h`)

```c
#include "lila_asi.h"
#include "asi_state_centric.h"
#include <stdio.h>

int main(void) {
    char err[256] = {0};
    LilaAsiModel *model = lila_asi_open("model.asi", err, sizeof(err));
    if (!model) { fprintf(stderr, "open failed: %s\\n", err); return 1; }

    AsiV2ModelConfig cfg;
    lila_asi_model_info(model, &cfg);
    LilaAsiSession *sess = lila_asi_session_create(model, 4096, 2, err, sizeof(err));

    float *logits = calloc(cfg.vocab_size, sizeof(float));
    int32_t prompt[3] = {151644, 872, 198};
    lila_asi_eval_batch(sess, prompt, 3, 0, logits);

    /* Fork a Copy-on-Write checkpoint before speculative branching (E06) */
    uint32_t cp_id = 0;
    uint64_t rng = 0x123456789ABCDEF0ULL;
    lila_asi_cp_fork(sess, 3, rng, "branch_root", &cp_id);

    /* Sample with exact confidence & entropy metrics (E06) */
    AsiSampleStats stats;
    int32_t next_tok = lila_asi_sample_ex(logits, cfg.vocab_size, 0.0f, 20, 0.95f, &rng, &stats);
    printf("Sampled token=%d (margin=%.3f, entropy=%.3f)\\n", next_tok, stats.margin, stats.entropy);

    free(logits);
    lila_asi_session_free(sess);
    lila_asi_close(model);
    return 0;
}
```

## 4. Building from C11 Source

```bash
cd csrc && make
```

## License

Developed and maintained by TicketLabs, part of the Harboria Labs technology portfolio.
Licensed under the GNU Affero General Public License v3.0 (`AGPL-3.0-only`). See [LICENSE](LICENSE) and [NOTICE](NOTICE).
'''


def build_package(dist_dir: Path = DEFAULT_DIST_DIR) -> Path:
    # 1. Ensure native C11 CLI and shared libraries are up to date.
    # Build asi/liblila_asi_candidate.so explicitly and copy to asi/liblila_asi.so
    # because the Makefile's liblila_asi.so target copies legacy rollback files if present.
    subprocess.run(
        ["make", "-C", str(ENGINE_DIR), "asi/liblila_asi_candidate.so", "asi/libasi_v2.so", "lila-asi-cli"],
        check=True,
    )
    shutil.copy2(ASI_DIR / "liblila_asi_candidate.so", ASI_DIR / "liblila_asi.so")

    if dist_dir.exists():
        shutil.rmtree(dist_dir)

    bin_dir = dist_dir / "bin"
    lib_dir = dist_dir / "lib"
    inc_dir = dist_dir / "include"
    csrc_dir = dist_dir / "csrc"
    py_pkg_dir = dist_dir / "python" / "lila_asi"

    for d in (bin_dir, lib_dir, inc_dir, csrc_dir, py_pkg_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 2. Copy fresh shared libraries (never ship legacy rollback .so artifacts)
    for so_name in ("liblila_asi.so", "libasi_v2.so"):
        src_so = ASI_DIR / so_name
        if src_so.is_file():
            shutil.copy2(src_so, lib_dir / so_name)
            shutil.copy2(src_so, py_pkg_dir / so_name)

    # 3. Copy public C11 headers
    public_headers = (
        "asi_v2.h",
        "lila_asi.h",
        "asi_grammar_sparse.h",
        "asi_state_centric.h",
        "lila_lm_head_candidate.h",
        "asi_vision.h",
        "asi_kernels.h",
        "asi_graph.h",
        "asi_pairing.h",
        "asi_ed25519.h",
        "asi_platform.h",
        "asi_cpu.h",
        "asi_mcu.h",
    )
    for h in public_headers:
        shutil.copy2(ASI_DIR / h, inc_dir / h)

    # 4. Copy full C11 engine source into csrc/ so standalone open-source users can compile from source
    c_files = (
        "asi_platform.h",
        "asi_cpu.h",
        "asi_ed25519.h",
        "asi_ed25519.c",
        "asi_v2.h",
        "asi_v2.c",
        "asi_arch.h",
        "asi_arch.c",
        "asi_dense.h",
        "asi_dense.c",
        "asi_pool.h",
        "lila_lm_head_candidate.h",
        "lila_lm_head_candidate.c",
        "lila_asi.h",
        "lila_asi.c",
        "asi_grammar_sparse.h",
        "asi_grammar_sparse.c",
        "e05_bridge.c",
        "asi_state_centric.h",
        "asi_state_centric.c",
        "asi_sc_internal.h",
        "asi_kernels.h",
        "asi_kernels.c",
        "asi_graph.h",
        "asi_graph.c",
        "asi_pairing.h",
        "asi_pairing.c",
        "asi_vision.h",
        "asi_vision.c",
        "asi_mcu.h",
        "asi_mcu.c",
        "asi_v2_cli.c",
    )
    for cf in c_files:
        shutil.copy2(ASI_DIR / cf, csrc_dir / cf)
    q4k_text = (ENGINE_DIR / "runtime" / "q4k.h").read_text(encoding="utf-8")
    q4k_text = q4k_text.replace('#include "../asi/asi_cpu.h"', '#include "asi_cpu.h"')
    (csrc_dir / "q4k.h").write_text(q4k_text, encoding="utf-8")
    (csrc_dir / "Makefile").write_text(CSRC_MAKEFILE, encoding="utf-8")
    (csrc_dir / "CMakeLists.txt").write_text(CSRC_CMAKE, encoding="utf-8")
    (csrc_dir / "lila_asi_mobile_jni.c").write_text(CSRC_MOBILE_JNI, encoding="utf-8")

    # 5. Copy native CLI + write unified asi-cli
    shutil.copy2(ENGINE_DIR / "lila-asi-cli", bin_dir / "lila-asi-cli")
    os.chmod(bin_dir / "lila-asi-cli", 0o755)

    asi_cli_path = bin_dir / "asi-cli"
    asi_cli_path.write_text(ASI_CLI_SOURCE, encoding="utf-8")
    os.chmod(asi_cli_path, 0o755)

    #Also place a convenience symlink/copy at engine/asi-cli
    repo_asi_cli = ENGINE_DIR / "asi-cli"
    repo_asi_cli.write_text(ASI_CLI_SOURCE, encoding="utf-8")
    os.chmod(repo_asi_cli, 0o755)

    # 6. Populate standalone Python package (`python/lila_asi/`)
    (py_pkg_dir / "__init__.py").write_text(LILA_ASI_INIT_PY, encoding="utf-8")
    asi_backend_src = (
        CORE_DIR / "asi_backend.py"
        if (CORE_DIR / "asi_backend.py").is_file()
        else Path(__file__).resolve().parent / "asi_backend.py"
    )
    shutil.copy2(asi_backend_src, py_pkg_dir / "asi_backend.py")
    shutil.copy2(CORE_DIR / "private_storage.py", py_pkg_dir / "private_storage.py")
    py_helpers = (
        "asi_v2.py",
        "gguf_reader.py",
        "gguf_to_asi_v2.py",
        "gguf_to_asiv.py",
        "asi_vision_sdk.py",
        "asi_pairing_registry.py",
        "asi_pairing_seal.py",
        "asi_pairing_trainer.py",
        "asi_sieve_seal.py",
        "asi_requant.py",
    )
    for py_helper in py_helpers:
        shutil.copy2(ASI_DIR / py_helper, py_pkg_dir / py_helper)

    # Normalize sibling imports inside copied standalone python modules
    for mod_name in py_helpers:
        mod_path = py_pkg_dir / mod_name
        txt = mod_path.read_text(encoding="utf-8")
        txt = txt.replace(
            "ASI_DIR = Path(__file__).resolve().parent\nsys.path.insert(0, str(ASI_DIR))",
            "ASI_DIR = Path(__file__).resolve().parent\nif str(ASI_DIR) not in sys.path:\n    sys.path.insert(0, str(ASI_DIR))",
        )
        mod_path.write_text(txt, encoding="utf-8")

    # 7. Write pyproject.toml, README.md, LICENSE, NOTICE, and .gitignore
    (dist_dir / "pyproject.toml").write_text(PYPROJECT_TOML, encoding="utf-8")
    (dist_dir / "README.md").write_text(STANDALONE_README, encoding="utf-8")
    if AGPL_LICENSE_PATH.is_file():
        shutil.copy2(AGPL_LICENSE_PATH, dist_dir / "LICENSE")
    (dist_dir / "NOTICE").write_text(
        "Lila ASI (`lila-asi`)\n"
        "Copyright (c) 2026 Harboria Labs / TicketLabs\n\n"
        "Developed and maintained by TicketLabs, part of the Harboria Labs technology portfolio.\n"
        "Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0-only).\n"
        "See LICENSE for the full license text.\n",
        encoding="utf-8",
    )
    (dist_dir / ".gitignore").write_text(
        "__pycache__/\n*.py[cod]\n*.o\n*.asi\n*.asiv\n*.gguf\nbuild/\n*.egg-info/\n",
        encoding="utf-8",
    )

    return dist_dir


def main() -> int:
    out_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_DIST_DIR
    built = build_package(out_dir)
    print(f"\n✅ Packaged standalone Lila ASI v2.7 SDK to: {built}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
