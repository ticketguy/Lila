#!/usr/bin/env python3
"""Minimal Kokoro-82M neural TTS CLI bridge for lila-daemon-c11 (/voice/speak).

Reads UTF-8 text from stdin (or argv[1]), synthesizes warm Lila speech using the
installed Kokoro-82M INT8 ONNX model (~/.local/share/lila/vtalks/models/), and
writes a 24 kHz mono 16-bit PCM WAV file to --out.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import wave
from pathlib import Path

import numpy as np


def _clean_for_speech(text: str) -> str:
    text = re.sub(r"\[[^\[\]]+\]", " ", text)
    text = re.sub(r"[`*_#>~]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:600]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output WAV path")
    ap.add_argument("--voice", default=os.environ.get("LILA_TTS_VOICE", "af_heart"))
    ap.add_argument("--speed", type=float, default=1.02)
    args = ap.parse_args()

    raw = sys.stdin.read()
    text = _clean_for_speech(raw)
    if not text:
        return 2

    models_dir = Path(
        os.environ.get("VTALKS_MODELS_DIR", "")
        or (Path.home() / ".local" / "share" / "lila" / "vtalks" / "models")
    )
    onnx_path = models_dir / "kokoro-v1.0.int8.onnx"
    voices_path = models_dir / "voices-v1.0.bin"
    if not onnx_path.is_file() or not voices_path.is_file():
        sys.stderr.write(f"kokoro models missing in {models_dir}\n")
        return 3

    from kokoro_onnx import Kokoro

    kokoro = Kokoro(str(onnx_path), str(voices_path))
    samples, sr = kokoro.create(text, voice=args.voice, speed=args.speed, lang="en-us")
    pcm = np.clip(samples * 32767.0, -32768.0, 32767.0).astype(np.int16)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
