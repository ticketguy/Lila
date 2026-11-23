#!/usr/bin/env python3
"""
Package the standalone Lila ASI Runtime SDK (`lila-asi`) into a self-contained
distribution folder (`dist/lila-asi-linux-x86_64/`) that can be used directly
or pushed as an independent open-source repository to `ticketlabs`.

Included in the standalone bundle:
  - bin/asi-cli             : 1-command CLI (`pack`, `info`, `run`, `chat`, `bench`)
  - bin/lila-asi-cli        : Native C11 CLI binary (zero Python required)
  - lib/liblila_asi.so      : Promoted C11 ASI v2.4 engine (Sieve + E05 v2 + E06)
  - lib/libasi_v2.so        : Q6_K AVX2 repacker helper library
  - include/*.h             : Public C11 headers (`asi_v2.h`, `lila_asi.h`, `asi_grammar_sparse.h`, `asi_state_centric.h`)
  - csrc/                   : Full C11 engine source + standalone Makefile (so open-source users can build from source)
  - python/lila_asi/        : Zero-dependency Python package (`from lila_asi import AsiRuntime, convert_gguf_to_asi_v2`)
  - pyproject.toml          : Standard PEP 621 file so `pip install .` works out of the box
  - README.md               : Quickstart guide (CLI, Python, and C11 examples)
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


ASI_CLI_SOURCE = r'''#!/usr/bin/env python3
"""
asi-cli — Unified Command-Line Interface for Lila ASI v2.4 Cartridges (.asi)

Subcommands:
  asi-cli pack  <input.gguf> -o <output.asi> [--mmproj <mmproj.gguf>]
  asi-cli info  <model.asi>
  asi-cli run   <model.asi> -p "Prompt" [-n 256] [-t 2] [--temp 0.6] [--mode fast|balanced|exact]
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


def cmd_pack(args: argparse.Namespace) -> int:
    _, _, convert_gguf_to_asi_v2 = _load_sdk()
    gguf_path = Path(args.gguf).expanduser().resolve()
    out_path = Path(args.output).expanduser().resolve()
    mmproj = Path(args.mmproj).expanduser().resolve() if args.mmproj else None
    t0 = time.perf_counter()
    out = convert_gguf_to_asi_v2(gguf_path, out_path, mmproj_path=mmproj)
    dt = time.perf_counter() - t0
    sz_mib = out.stat().st_size / (1024.0 * 1024.0)
    print(f"[asi-cli] Packed {gguf_path.name} -> {out} ({sz_mib:.2f} MiB in {dt:.2f}s)")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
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
        messages = []
        if args.system:
            messages.append({"role": "system", "content": args.system})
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
    ap = argparse.ArgumentParser(prog="asi-cli", description="Lila ASI v2.4 Standalone CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Convert a .gguf model into an .asi v2 cartridge")
    p_pack.add_argument("gguf", help="Input .gguf path")
    p_pack.add_argument("-o", "--output", required=True, help="Output .asi path")
    p_pack.add_argument("--mmproj", default=None, help="Optional vision projector .gguf")
    p_pack.set_defaults(func=cmd_pack)

    p_info = sub.add_parser("info", help="Inspect an .asi cartridge header, sections, and architecture")
    p_info.add_argument("model", help="Path to .asi cartridge")
    p_info.set_defaults(func=cmd_info)

    p_run = sub.add_parser("run", help="Run single-turn streaming generation on an .asi cartridge")
    p_run.add_argument("model", help="Path to .asi cartridge")
    p_run.add_argument("-p", "--prompt", required=True, help="User prompt")
    p_run.add_argument("-s", "--system", default="You are a helpful assistant.", help="System prompt")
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
lila_asi — Standalone Zero-Dependency Python SDK for Lila ASI v2.4 Cartridges (.asi)

Usage:
    from lila_asi import AsiRuntime, convert_gguf_to_asi_v2

    # 1. Pack a GGUF model into a page-aligned, CRC-64 verified .asi cartridge:
    # convert_gguf_to_asi_v2(Path("model.gguf"), Path("model.asi"))

    # 2. Run inference with Sieve lm_head + E05 Grammar + E06 State Tree:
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

__all__ = [
    "ASI_ENGINE_VERSION",
    "ASI_MODE_PRESETS",
    "AsiBpeTokenizer",
    "AsiRuntime",
    "active_asi_label",
    "apply_asi_mode_preset",
    "convert_gguf_to_asi_v2",
    "describe_asi_modes",
    "get_asi_mode_preset",
]
'''


PYPROJECT_TOML = '''[build-system]
requires = ["setuptools>=64"]
build-backend = "setuptools.build_meta"

[project]
name = "lila-asi"
version = "2.4.0"
description = "Lila ASI v2.4 Standalone C11 + Python Inference Runtime (Sieve lm_head, E05 Sparse Grammar, E06 State Tree)"
readme = "README.md"
requires-python = ">=3.10"
license = {text = "Apache-2.0"}
authors = [{name = "TicketLabs"}]
dependencies = []

[tool.setuptools]
package-dir = {"" = "python"}

[tool.setuptools.packages.find]
where = ["python"]

[tool.setuptools.package-data]
lila_asi = ["*.so"]
'''


CSRC_MAKEFILE = '''# Standalone Makefile for Lila ASI v2.4 C11 Engine (TicketLabs Open-Source Bundle)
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
    CFLAGS += -march=native
endif

LIB_SRC := asi_v2.c asi_arch.c asi_dense.c lila_lm_head_candidate.c lila_asi.c asi_grammar_sparse.c e05_bridge.c asi_state_centric.c

.PHONY: all clean

all: ../lib/liblila_asi.so ../lib/libasi_v2.so ../bin/lila-asi-cli

../lib/liblila_asi.so: $(LIB_SRC)
	mkdir -p ../lib ../python/lila_asi
	$(CC) $(CFLAGS) -fPIC -shared -I . -o $@ $(LIB_SRC) $(LDFLAGS)
	cp -f $@ ../python/lila_asi/liblila_asi.so

../lib/libasi_v2.so: asi_v2.c
	mkdir -p ../lib ../python/lila_asi
	$(CC) $(CFLAGS) -fPIC -shared -I . -o $@ asi_v2.c
	cp -f $@ ../python/lila_asi/libasi_v2.so

../bin/lila-asi-cli: asi_v2_cli.c $(LIB_SRC)
	mkdir -p ../bin
	$(CC) $(CFLAGS) -I . asi_v2_cli.c $(LIB_SRC) -o $@ $(LDFLAGS)

clean:
	rm -f ../lib/liblila_asi.so ../lib/libasi_v2.so ../bin/lila-asi-cli ../python/lila_asi/*.so
'''


STANDALONE_README = '''# Lila ASI v2.4 (`lila-asi`) — Active System Image Inference Engine

`lila-asi` is a standalone, zero-dependency C11 + Python inference runtime and cartridge format (`.asi`) built for fast local CPU inference on both **hybrid Gated DeltaNet + Full-Attention** models (`Qwen3.5`) and **dense Transformer** models (`Llama`, `Qwen2`, `Qwen3`, `Gemma`).

## How It Compares to `llama.cpp`

| Component | `llama.cpp` Equivalent | `lila-asi` Component | Key Capabilities |
|---|---|---|---|
| **Model File** | `.gguf` | **`.asi` (`ASI v2` Cartridge)** | Page-aligned (`4096B`), zero-copy `mmap`, per-section **CRC-64** integrity verification, embedded tokenizer + chat template. |
| **Core C Library** | `libllama.so` + `llama.h` | **`lib/liblila_asi.so`** + `include/lila_asi.h` | Pure C11 with AVX2/FMA/F16C kernels, **Sieve `1bit1024` two-stage `lm_head`** (`+35–45%` decode speedup), **E05 v2 Grammar-Aware Sparse Head** (up to 512 tools, optional args, RFC-8259 UTF-8 strings), and **E06 State-Centric Runtime** (16-slot Copy-on-Write State Tree `ASITREE1` + `SIGKILL`-recoverable Session WAL + confidence sampler `lila_asi_sample_ex`). |
| **CLI Tool** | `llama-cli` / `llama-bench` | **`bin/asi-cli`** & **`bin/lila-asi-cli`** | 1-command GGUF -> `.asi` packing, cartridge inspection, streaming prompt execution, interactive multi-turn chat, and native speed benchmarking. |
| **Python SDK** | `llama-cpp-python` | **`python/lila_asi`** (`from lila_asi import AsiRuntime`) | Pure Python stdlib `ctypes` wrapper (**zero pip dependencies**) exposing an OpenAI-compatible `.create_chat_completion(messages, stream=True)` API with automatic RAM + disk system-prompt prefix caching (`ASIPFX01`). |

---

## 1. Command-Line Quickstart (`asi-cli` & `lila-asi-cli`)

### A. Convert a `.gguf` model into an `.asi` cartridge
```bash
./bin/asi-cli pack /path/to/model.gguf -o model.asi
```

### B. Inspect cartridge architecture, memory footprint, and CRC-64 sections
```bash
./bin/asi-cli info model.asi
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
'''


def build_package(dist_dir: Path = DEFAULT_DIST_DIR) -> Path:
    # 1. Ensure native C11 CLI and shared libraries are up to date
    subprocess.run(["make", "-C", str(ENGINE_DIR), "lila-asi-cli", "asi/libasi_v2.so"], check=True)

    if dist_dir.exists():
        shutil.rmtree(dist_dir)

    bin_dir = dist_dir / "bin"
    lib_dir = dist_dir / "lib"
    inc_dir = dist_dir / "include"
    csrc_dir = dist_dir / "csrc"
    py_pkg_dir = dist_dir / "python" / "lila_asi"

    for d in (bin_dir, lib_dir, inc_dir, csrc_dir, py_pkg_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 2. Copy shared libraries
    for so_name in ("liblila_asi.so", "liblila_asi_promoted_sieve.so", "libasi_v2.so"):
        src_so = ASI_DIR / so_name
        if src_so.is_file():
            shutil.copy2(src_so, lib_dir / so_name)
            if so_name in ("liblila_asi.so", "libasi_v2.so"):
                shutil.copy2(src_so, py_pkg_dir / so_name)

    # 3. Copy public C11 headers
    public_headers = (
        "asi_v2.h",
        "lila_asi.h",
        "asi_grammar_sparse.h",
        "asi_state_centric.h",
        "lila_lm_head_candidate.h",
    )
    for h in public_headers:
        shutil.copy2(ASI_DIR / h, inc_dir / h)

    # 4. Copy full C11 engine source into csrc/ so standalone open-source users can compile from source
    c_files = (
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
        "asi_v2_cli.c",
    )
    for cf in c_files:
        shutil.copy2(ASI_DIR / cf, csrc_dir / cf)
    shutil.copy2(ENGINE_DIR / "runtime" / "q4k.h", csrc_dir / "q4k.h")
    (csrc_dir / "Makefile").write_text(CSRC_MAKEFILE, encoding="utf-8")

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
    shutil.copy2(CORE_DIR / "asi_backend.py", py_pkg_dir / "asi_backend.py")
    shutil.copy2(CORE_DIR / "private_storage.py", py_pkg_dir / "private_storage.py")
    for py_helper in ("asi_v2.py", "gguf_reader.py", "gguf_to_asi_v2.py"):
        shutil.copy2(ASI_DIR / py_helper, py_pkg_dir / py_helper)

    # Fix relative imports inside python/lila_asi/gguf_to_asi_v2.py so it works both as a module and script
    g2a_path = py_pkg_dir / "gguf_to_asi_v2.py"
    g2a_text = g2a_path.read_text(encoding="utf-8")
    g2a_text = g2a_text.replace(
        "ASI_DIR = Path(__file__).resolve().parent\nsys.path.insert(0, str(ASI_DIR))",
        "ASI_DIR = Path(__file__).resolve().parent\nif str(ASI_DIR) not in sys.path:\n    sys.path.insert(0, str(ASI_DIR))",
    )
    g2a_path.write_text(g2a_text, encoding="utf-8")

    # 7. Write pyproject.toml and README.md
    (dist_dir / "pyproject.toml").write_text(PYPROJECT_TOML, encoding="utf-8")
    (dist_dir / "README.md").write_text(STANDALONE_README, encoding="utf-8")

    return dist_dir


def main() -> int:
    out_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_DIST_DIR
    built = build_package(out_dir)
    print(f"\n✅ Packaged standalone Lila ASI v2.4 SDK to: {built}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
