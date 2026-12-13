#!/usr/bin/env python3
"""
lila-asi — Standalone Python CLI & OpenAI-Compatible Server for ASI v2.6 Cartridges.

Makes the ASI v2.6 C11 inference runtime (`liblila_asi.so` + `.asi` cartridges,
with Sieve 2-Stage Full-Vocab Screening, Exp E05 Model-Triggered Grammar-Sparse
LM-Head, Anchor State Tree / WAL / Confidence API, V1-V9 Native Vision, and
Torrent speed optimizations) usable by anyone just like `llama.cpp` (`llama-cli` / `llama-server`).

Subcommands:
  lila-asi convert <input.gguf> <output.asi> [--mmproj <mmproj.gguf>] [--max-ctx N]
  lila-asi info    <model.asi>
  lila-asi bench   <model.asi> [--mode fast|balanced|exact] [--threads N] [--max-tokens N]
  lila-asi run     <model.asi> -p "Prompt" [--mode fast|balanced|exact] [--threads N] [--max-tokens N]
  lila-asi chat    <model.asi> [--mode fast|balanced|exact] [--threads N]
  lila-asi serve   <model.asi> [--host 127.0.0.1] [--port 8080] [--mode fast|balanced|exact]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
ENGINE_ROOT = HERE.parent
SOURCE_ROOT = ENGINE_ROOT.parent
for p in (SOURCE_ROOT, ENGINE_ROOT, HERE):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

from engine.asi.gguf_to_asi_v2 import convert_gguf_to_asi_v2
from src.core.asi_backend import (
    ASI_MODE_PRESETS,
    AsiRuntime,
    active_asi_codename,
    resolve_asi_mode,
)

ARCH_NAMES = {
    1: "dense_llama",
    2: "hybrid_qwen35 (Gated DeltaNet + Full Attention)",
    3: "dense_gemma",
    4: "dense_qwen2",
    5: "dense_qwen3",
}


def _apply_mode(mode: Optional[str]) -> str:
    resolved = resolve_asi_mode(mode)
    preset = ASI_MODE_PRESETS[resolved]
    for k, v in preset["env"].items():
        os.environ[k] = v
    return resolved


def cmd_convert(args: argparse.Namespace) -> int:
    in_path = Path(args.input).expanduser().resolve()
    out_path = Path(args.output).expanduser().resolve() if args.output else None
    mmproj = Path(args.mmproj).expanduser().resolve() if args.mmproj else None
    if not in_path.is_file():
        print(f"Error: GGUF file not found: {in_path}", file=sys.stderr)
        return 1
    if mmproj is not None and not mmproj.is_file():
        print(f"Error: mmproj GGUF file not found: {mmproj}", file=sys.stderr)
        return 1
    t0 = time.perf_counter()
    print(f"Converting GGUF -> ASI v2 cartridge:\n  Input : {in_path}\n  Output: {out_path or '(auto .asi/.asiv)'}")
    written = convert_gguf_to_asi_v2(
        in_path,
        out_path,
        mmproj_path=mmproj,
        max_ctx=int(getattr(args, "max_ctx", 0) or 0),
    )
    dt = time.perf_counter() - t0
    sz_mb = written.stat().st_size / (1024 * 1024)
    kind = "ASIV vision sidecar" if written.suffix.lower() == ".asiv" else "ASI cartridge"
    print(f"Done ({kind}) in {dt:.2f} s ({sz_mb:.2f} MiB): {written}")
    if mmproj is not None and written.suffix.lower() != ".asiv":
        asiv_path = written.with_suffix(".asiv")
        if asiv_path.is_file():
            print(f"Vision Sidecar : {asiv_path} ({asiv_path.stat().st_size / (1024 * 1024):.2f} MiB)")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    mode = _apply_mode(args.mode)
    model_path = Path(args.model).expanduser().resolve()
    if not model_path.is_file():
        print(f"Error: ASI cartridge not found: {model_path}", file=sys.stderr)
        return 1
    if model_path.suffix.lower() == ".asiv":
        from engine.asi.asi_vision_sdk import AsiVisionSession

        vs = AsiVisionSession(model_path)
        try:
            vh = vs.header
            print("=== ASI v2.6 Vision Sidecar Info (.asiv) ===")
            print(f"Sidecar        : {model_path} ({model_path.stat().st_size / (1024 * 1024):.2f} MiB)")
            print(f"Adapter ID     : {int(vh.adapter_id)}")
            print(f"Layers         : {int(vh.n_layers)}")
            print(f"Hidden Size    : {int(vh.hidden_size)} (Intermediate: {int(vh.intermediate_size)})")
            print(f"Projection Dim : {int(vh.projection_dim)} (Expected LLM arch={int(vh.expected_llm_arch_id)})")
            print(f"Patch / Merge  : patch={int(vh.patch_size)}, merge={int(vh.spatial_merge_size)}")
            print(f"Universal Graph: {bool(vs.has_graph())}")
            print(f"Pairing Bridge : {bool(vs.has_pairing())}")
        finally:
            vs.close()
        return 0
    rt = AsiRuntime(str(model_path), n_ctx=256, n_threads=1)
    cfg = rt._cfg
    print("=== ASI v2.6 Cartridge & Runtime Info ===")
    print(f"Cartridge      : {model_path} ({model_path.stat().st_size / (1024 * 1024):.2f} MiB)")
    print(f"Runtime Engine : {active_asi_codename()}")
    print(f"Preset Mode    : {mode} — {ASI_MODE_PRESETS[mode]['title']}")
    print(f"Architecture   : {ARCH_NAMES.get(cfg.arch_id, f'arch_{cfg.arch_id}')} (id={cfg.arch_id})")
    print(f"Layers         : {cfg.n_layers}")
    print(f"Hidden Size    : {cfg.hidden_size} (Intermediate: {cfg.intermediate_size})")
    print(f"Attention Heads: {cfg.n_heads} (KV Heads: {cfg.n_kv_heads}, Head Dim: {cfg.head_dim})")
    print(f"Vocab Size     : {cfg.vocab_size}")
    print(f"Max Seq Len    : {cfg.max_seq_len}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    mode = _apply_mode(args.mode)
    model_path = Path(args.model).expanduser().resolve()
    t_open0 = time.perf_counter()
    rt = AsiRuntime(str(model_path), n_ctx=args.ctx, n_threads=args.threads)
    t_open = time.perf_counter() - t_open0

    messages = [
        {"role": "system", "content": "You are a concise technical assistant."},
        {"role": "user", "content": args.prompt},
    ]
    t0 = time.perf_counter()
    t_first: Optional[float] = None
    chunks: List[str] = []
    for item in rt.create_chat_completion(
        messages=messages,
        max_tokens=args.max_tokens,
        temperature=0.0,
        stream=True,
    ):
        if t_first is None:
            t_first = time.perf_counter()
        delta = item["choices"][0]["delta"].get("content", "")
        if delta:
            chunks.append(delta)
    t_end = time.perf_counter()
    ttft = (t_first - t0) if t_first is not None else (t_end - t0)
    dec_s = max(1e-6, t_end - (t_first or t0))
    text = "".join(chunks)
    gen_ids = rt.tokenizer.encode(text)
    n_gen = max(1, len(gen_ids))

    print("=== ASI v2.6 Python Runtime Benchmark ===")
    print(f"Cartridge      : {model_path.name}")
    print(f"Runtime Engine : {active_asi_codename()}")
    print(f"Preset Mode    : {mode} (threads={args.threads}, ctx={args.ctx})")
    print(f"Boot + Sieve   : {t_open * 1000.0:.1f} ms")
    print(f"TTFT           : {ttft * 1000.0:.1f} ms")
    print(f"Decode ({n_gen:2d} tok): {dec_s * 1000.0:.1f} ms ({dec_s * 1000.0 / n_gen:.2f} ms/tok, {n_gen / dec_s:.2f} tok/s)")
    print(f"Output Preview : {text.strip()[:120]!r}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    mode = _apply_mode(args.mode)
    model_path = Path(args.model).expanduser().resolve()
    rt = AsiRuntime(str(model_path), n_ctx=args.ctx, n_threads=args.threads)
    prompt_str = " ".join(args.prompt) if isinstance(args.prompt, list) else str(args.prompt)
    messages: List[Dict[str, str]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": prompt_str})

    t0 = time.perf_counter()
    t_first: Optional[float] = None
    n_chunks = 0
    for item in rt.create_chat_completion(
        messages=messages,
        max_tokens=args.max_tokens,
        temperature=args.temp,
        stream=True,
    ):
        if t_first is None:
            t_first = time.perf_counter()
        delta = item["choices"][0]["delta"].get("content", "")
        if delta:
            sys.stdout.write(delta)
            sys.stdout.flush()
            n_chunks += 1
    t_end = time.perf_counter()
    ttft_ms = ((t_first - t0) if t_first else (t_end - t0)) * 1000.0
    dec_s = max(1e-6, t_end - (t_first or t0))
    print(
        f"\n\n[{active_asi_codename()} | mode={mode} | TTFT={ttft_ms:.1f} ms | "
        f"chunks={n_chunks} in {dec_s * 1000.0:.1f} ms ({n_chunks / dec_s:.2f} tok/s)]"
    )
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    mode = _apply_mode(args.mode)
    model_path = Path(args.model).expanduser().resolve()
    rt = AsiRuntime(str(model_path), n_ctx=args.ctx, n_threads=args.threads)
    print(f"Loaded {active_asi_codename()} ({model_path.name})")
    print("Commands: /reset (clear session), /fork <label> (E06 snapshot), /restore <id>, /quit\n")

    messages: List[Dict[str, str]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})

    snapshots: Dict[int, List[Dict[str, str]]] = {}

    while True:
        try:
            user_in = input("\nYou > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not user_in:
            continue
        if user_in in ("/quit", "/exit"):
            break
        if user_in == "/reset":
            rt.reset()
            messages = [m for m in messages if m["role"] == "system"]
            print("[Session state reset]")
            continue
        if user_in.startswith("/fork"):
            label = user_in[5:].strip() or "chat_fork"
            cp_id = rt.cp_fork(label=label)
            snapshots[cp_id] = [dict(m) for m in messages]
            print(f"[E06 ASITREE1 forked checkpoint slot cp_id={cp_id} label={label!r}]")
            continue
        if user_in.startswith("/restore"):
            arg = user_in[8:].strip()
            try:
                cp_id = int(arg)
                info = rt.cp_restore(cp_id)
                if cp_id in snapshots:
                    messages = [dict(m) for m in snapshots[cp_id]]
                print(f"[E06 ASITREE1 restored cp_id={cp_id} ({info['n_tokens']} tokens)]")
            except Exception as exc:
                print(f"[Restore error: {exc}]")
            continue

        messages.append({"role": "user", "content": user_in})
        sys.stdout.write("ASI > ")
        sys.stdout.flush()
        reply_parts: List[str] = []
        t0 = time.perf_counter()
        t_first: Optional[float] = None
        for item in rt.create_chat_completion(
            messages=messages,
            max_tokens=args.max_tokens,
            temperature=args.temp,
            stream=True,
        ):
            if t_first is None:
                t_first = time.perf_counter()
            delta = item["choices"][0]["delta"].get("content", "")
            if delta:
                sys.stdout.write(delta)
                sys.stdout.flush()
                reply_parts.append(delta)
        t_end = time.perf_counter()
        full_reply = "".join(reply_parts)
        messages.append({"role": "assistant", "content": full_reply})
        dec_s = max(1e-6, t_end - (t_first or t0))
        n_tok = max(1, len(reply_parts))
        print(f"\n  [{n_tok / dec_s:.1f} tok/s | TTFT={((t_first or t_end) - t0) * 1000.0:.0f} ms | mode={mode}]")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    mode = _apply_mode(args.mode)
    model_path = Path(args.model).expanduser().resolve()
    rt = AsiRuntime(str(model_path), n_ctx=args.ctx, n_threads=args.threads)
    lock = threading.Lock()
    model_id = model_path.stem

    class OpenAiHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/health", "/v1/health"):
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "engine": active_asi_codename(),
                        "mode": mode,
                        "model": model_id,
                    },
                )
                return
            if self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": model_id,
                                "object": "model",
                                "owned_by": "lila-asi",
                                "engine": active_asi_codename(),
                            }
                        ],
                    },
                )
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "Not found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            messages = req.get("messages") or []
            max_tokens = int(req.get("max_tokens") or args.max_tokens)
            temperature = float(req.get("temperature") or 0.0)
            top_p = float(req.get("top_p") or 0.95)
            stream = bool(req.get("stream", False))
            stop = req.get("stop")
            comp_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            with lock:
                if not stream:
                    res = rt.create_chat_completion(
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        stop=stop,
                        stream=False,
                    )
                    content = res["choices"][0]["message"]["content"]
                    self._send_json(
                        200,
                        {
                            "id": comp_id,
                            "object": "chat.completion",
                            "created": created,
                            "model": model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": content},
                                    "finish_reason": "stop",
                                }
                            ],
                        },
                    )
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    for chunk in rt.create_chat_completion(
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        stop=stop,
                        stream=True,
                    ):
                        delta = chunk["choices"][0]["delta"]
                        sse = {
                            "id": comp_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }
                        self.wfile.write(f"data: {json.dumps(sse, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    done_sse = {
                        "id": comp_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    self.wfile.write(f"data: {json.dumps(done_sse)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                    self.wfile.flush()

        def log_message(self, fmt: str, *log_args: Any) -> None:
            return

    server = ThreadingHTTPServer((args.host, args.port), OpenAiHandler)
    print(f"=== Lila ASI OpenAI-Compatible Server ===")
    print(f"Engine   : {active_asi_codename()}")
    print(f"Cartridge: {model_path}")
    print(f"Endpoint : http://{args.host}:{args.port}/v1/chat/completions")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        server.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="lila-asi",
        description="Standalone CLI & OpenAI-compatible server for ASI v2.6 cartridges (liblila_asi.so).",
    )
    sub = p.add_subparsers(dest="subcommand", required=True)

    p_conv = sub.add_parser("convert", help="Convert any .gguf model or vision mmproj into a page-aligned .asi / .asiv cartridge")
    p_conv.add_argument("input", help="Input .gguf path")
    p_conv.add_argument("output", nargs="?", default=None, help="Output .asi or .asiv path (auto-detected if omitted)")
    p_conv.add_argument("--mmproj", default=None, help="Optional vision projector .gguf path (emits companion .asiv)")
    p_conv.add_argument("--max-ctx", type=int, default=0, help="Override metadata max context length")
    p_conv.set_defaults(func=cmd_convert)

    p_info = sub.add_parser("info", help="Inspect an .asi v2 cartridge and active ASI runtime configuration")
    p_info.add_argument("model", help="Path to .asi cartridge")
    p_info.add_argument("--mode", choices=("fast", "balanced", "exact"), default=None)
    p_info.set_defaults(func=cmd_info)

    p_bench = sub.add_parser("bench", help="Benchmark TTFT and decode throughput on an .asi cartridge")
    p_bench.add_argument("model", help="Path to .asi cartridge")
    p_bench.add_argument("--mode", choices=("fast", "balanced", "exact"), default="fast")
    p_bench.add_argument("-t", "--threads", type=int, default=2)
    p_bench.add_argument("--ctx", type=int, default=2048)
    p_bench.add_argument("-n", "--max-tokens", type=int, default=32)
    p_bench.add_argument("-p", "--prompt", default="Explain in two sentences why page-aligned mmap model files load quickly.")
    p_bench.set_defaults(func=cmd_bench)

    p_run = sub.add_parser("run", help="Run a one-shot prompt on an .asi cartridge")
    p_run.add_argument("model", help="Path to .asi cartridge")
    p_run.add_argument("-p", "--prompt", nargs="+", required=True, help="Prompt text")
    p_run.add_argument("--system", default=None, help="Optional system prompt")
    p_run.add_argument("--mode", choices=("fast", "balanced", "exact"), default="fast")
    p_run.add_argument("-t", "--threads", type=int, default=2)
    p_run.add_argument("--ctx", type=int, default=2048)
    p_run.add_argument("-n", "--max-tokens", type=int, default=128)
    p_run.add_argument("--temp", type=float, default=0.0)
    p_run.set_defaults(func=cmd_run)

    p_chat = sub.add_parser("chat", help="Interactive multi-turn terminal chat with E06 state-tree /fork & /restore")
    p_chat.add_argument("model", help="Path to .asi cartridge")
    p_chat.add_argument("--system", default="You are a helpful, concise assistant.", help="System prompt")
    p_chat.add_argument("--mode", choices=("fast", "balanced", "exact"), default="fast")
    p_chat.add_argument("-t", "--threads", type=int, default=2)
    p_chat.add_argument("--ctx", type=int, default=4096)
    p_chat.add_argument("-n", "--max-tokens", type=int, default=256)
    p_chat.add_argument("--temp", type=float, default=0.0)
    p_chat.set_defaults(func=cmd_chat)

    p_serve = sub.add_parser("serve", help="Run an OpenAI-compatible HTTP server (/v1/chat/completions)")
    p_serve.add_argument("model", help="Path to .asi cartridge")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8080)
    p_serve.add_argument("--mode", choices=("fast", "balanced", "exact"), default="fast")
    p_serve.add_argument("-t", "--threads", type=int, default=2)
    p_serve.add_argument("--ctx", type=int, default=4096)
    p_serve.add_argument("-n", "--max-tokens", type=int, default=256)
    p_serve.set_defaults(func=cmd_serve)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
