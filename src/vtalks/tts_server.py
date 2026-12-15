#!/usr/bin/env python3
"""Warm Persistent Kokoro-82M Clause TTS Server for lila-daemon-c11.

Loads kokoro-v1.0.int8.onnx and voices-v1.0.bin ONCE into memory, prints READY,
and synthesizes individual clauses/sentences on demand in ~0.4-1.0s per clause.

Protocol (line-oriented UTF-8):
  Request : <out_wav_path>\t<text>\n
  Response: OK\n  |  ERR <reason>\n
"""

from __future__ import annotations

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

    voice = os.environ.get("LILA_TTS_VOICE", "af_heart")
    kokoro = Kokoro(str(onnx_path), str(voices_path))

    sys.stdout.write("READY\n")
    sys.stdout.flush()

    for raw_line in sys.stdin:
        line = raw_line.rstrip("\r\n")
        if not line:
            continue
        if line == "__QUIT__":
            break
        if "\t" not in line:
            sys.stdout.write("ERR bad_format\n")
            sys.stdout.flush()
            continue
        out_str, text_raw = line.split("\t", 1)
        text = _clean_for_speech(text_raw)
        if not text:
            sys.stdout.write("ERR empty\n")
            sys.stdout.flush()
            continue
        try:
            samples, sr = kokoro.create(text, voice=voice, speed=1.04, lang="en-us")
            pcm = np.clip(samples * 32767.0, -32768.0, 32767.0).astype(np.int16)
            out_path = Path(out_str)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(out_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(int(sr))
                wf.writeframes(pcm.tobytes())
            sys.stdout.write("OK\n")
            sys.stdout.flush()
        except Exception as exc:
            sys.stdout.write(f"ERR {exc}\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
