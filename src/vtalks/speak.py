"""vTalks Bidirectional Speaking Engine (Level 3 — Style-Vector Emotion TTS,
Clause-Level Streaming, Micro-Acoustic Crossfading, 70ms Barge-In & AEC Ref).

Zero coupling to LilaCore or Harness. Accepts any text LLM's output (plain text
or inline [warm, soft] / [pause:250ms] / [sigh] / [chuckle] performance tags),
computes continuous 256-D style vectors via length-deconfounded direction math,
streams clauses with a >=4-word minimum breath-group guard, tracks word-level
timestamps for exact 70ms barge-in cut recovery, and exports 16 kHz playback
reference PCM for C11 MDF Acoustic Echo Cancellation.
"""

from __future__ import annotations

import math
import os
import re
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np


def default_vtalks_models_dir() -> Path:
    """User-data runtime model directory for vTalks (mirrors Sensa's XDG layout).

    Resolves to `VTALKS_MODELS_DIR` or `~/.local/share/lila/vtalks/models/`,
    keeping both workspace `models/` (pure `.asi` Lila Core) and `source/src/vtalks/`
    (pure lightweight code) completely free of bulky neural weight files.
    """
    env_dir = os.environ.get("VTALKS_MODELS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    xdg_data_home = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg_data_home).expanduser() if xdg_data_home else (Path.home() / ".local" / "share")
    return base / "lila" / "vtalks" / "models"

EMOTION_LABELS: tuple[str, ...] = (
    "neutral",
    "warm",
    "amused",
    "empathetic",
    "excited",
    "serious",
    "soft",
    "whispered",
)

EMOTION_ALIASES: dict[str, str] = {
    "calm": "neutral",
    "bright": "excited",
    "happy": "amused",
    "playful": "amused",
    "gentle": "soft",
    "tender": "warm",
    "thoughtful": "empathetic",
    "hesitant": "soft",
    "firm": "serious",
    "quiet": "whispered",
    "whisper": "whispered",
}

MICRO_EVENTS: tuple[str, ...] = ("inhale", "sigh", "chuckle", "mhm")

DEFAULT_CADENCE_TABLE: dict[str, dict[str, float]] = {
    "neutral":    {"rate": 1.00, "gain_db":  0.0, "comma_ms": 180.0, "period_ms": 340.0, "ellipsis_ms": 400.0},
    "warm":       {"rate": 0.96, "gain_db": -0.6, "comma_ms": 210.0, "period_ms": 390.0, "ellipsis_ms": 440.0},
    "amused":     {"rate": 1.06, "gain_db": +1.0, "comma_ms": 160.0, "period_ms": 310.0, "ellipsis_ms": 340.0},
    "empathetic": {"rate": 0.90, "gain_db": -1.8, "comma_ms": 250.0, "period_ms": 450.0, "ellipsis_ms": 520.0},
    "excited":    {"rate": 1.12, "gain_db": +1.8, "comma_ms": 135.0, "period_ms": 270.0, "ellipsis_ms": 290.0},
    "serious":    {"rate": 0.93, "gain_db": +0.4, "comma_ms": 230.0, "period_ms": 430.0, "ellipsis_ms": 480.0},
    "soft":       {"rate": 0.91, "gain_db": -3.2, "comma_ms": 240.0, "period_ms": 440.0, "ellipsis_ms": 500.0},
    "whispered":  {"rate": 0.87, "gain_db": -6.0, "comma_ms": 260.0, "period_ms": 480.0, "ellipsis_ms": 550.0},
}

_TAG_RE = re.compile(r"\[([^\[\]]+)\]")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?…—,:;])\s+")


@dataclass(slots=True)
class SpokenClause:
    clause_index: int
    clean_text: str
    emotion_weights: dict[str, float]
    pace_multiplier: float
    energy_db_offset: float
    pause_before_ms: int = 0
    pause_after_ms: int = 240
    micro_events_before: list[str] = field(default_factory=list)
    micro_events_after: list[str] = field(default_factory=list)


@dataclass(slots=True)
class WordTiming:
    word: str
    word_index: int
    t0_ms: int
    t1_ms: int


@dataclass(slots=True)
class SynthesizedClause:
    clause: SpokenClause
    pcm_f32: np.ndarray
    sample_rate: int
    synth_wall_ms: float
    audio_dur_ms: float
    words: list[WordTiming] = field(default_factory=list)


@dataclass(slots=True)
class BargeInResult:
    cut_ms: int
    duck_fade_ms: int
    interrupted_at_word: str
    interrupted_word_index: int
    assistant_spoken_prefix: str
    ducked_pcm_f32: np.ndarray


def _blend_cadence(emotion_weights: dict[str, float]) -> dict[str, float]:
    total = sum(max(0.0, float(v)) for v in emotion_weights.values())
    if total <= 1e-8:
        return dict(DEFAULT_CADENCE_TABLE["neutral"])
    out = {"rate": 0.0, "gain_db": 0.0, "comma_ms": 0.0, "period_ms": 0.0, "ellipsis_ms": 0.0}
    for emo, w in emotion_weights.items():
        if w <= 0:
            continue
        row = DEFAULT_CADENCE_TABLE.get(emo, DEFAULT_CADENCE_TABLE["neutral"])
        nw = float(w) / total
        for k in out:
            out[k] += nw * row[k]
    out["rate"] = float(np.clip(out["rate"], 0.72, 1.32))
    return out


def _auto_infer_emotion(text: str, user_voice_quality: str | None) -> dict[str, float]:
    w: dict[str, float] = {}
    s = text.strip()
    lo = s.lower()
    if "?!" in s or "!!" in s:
        w["excited"] = 0.70
        w["amused"] = 0.35
    elif s.endswith("!"):
        w["excited"] = 0.50
        w["warm"] = 0.35
    elif "..." in s or "…" in s:
        w["empathetic"] = 0.50
        w["soft"] = 0.45
    elif any(k in lo for k in ("sorry", "didn't realize", "tough", "i hear you", "careful")):
        w["empathetic"] = 0.65
        w["warm"] = 0.40
    elif any(k in lo for k in ("serious right now", "no way", "crazy", "haha", "wild")):
        w["amused"] = 0.65
        w["warm"] = 0.30
    else:
        w["neutral"] = 0.60
        w["warm"] = 0.40

    if user_voice_quality == "whispered":
        w["whispered"] = max(w.get("whispered", 0.0), 0.75)
        w["soft"] = max(w.get("soft", 0.0), 0.50)
        w.pop("excited", None)
    elif user_voice_quality == "soft":
        w["soft"] = max(w.get("soft", 0.0), 0.50)
        w["warm"] = max(w.get("warm", 0.0), 0.40)
    return w


def _punct_pause_ms(clause_text: str, cad: dict[str, float]) -> int:
    s = clause_text.strip()
    if s.endswith("...") or s.endswith("…"):
        return int(round(cad["ellipsis_ms"]))
    if s.endswith((".", "!", "?")):
        return int(round(cad["period_ms"]))
    if s.endswith((",", ";", ":", "—")):
        return int(round(cad["comma_ms"]))
    return int(round(cad["comma_ms"] * 0.75))


def parse_performance_clauses(
    raw_text: str,
    *,
    user_voice_quality: str | None = None,
    min_first_clause_words: int = 4,
) -> list[SpokenClause]:
    """Parse LLM text + optional [tags] into underrun-safe breath-group clauses."""
    tokens = _TAG_RE.split(raw_text)
    active_emos: dict[str, float] = {}
    rate_override: float | None = None
    pending_pause_before = 0
    pending_micro_before: list[str] = []
    clauses: list[SpokenClause] = []

    def _apply_tag(body: str) -> None:
        nonlocal active_emos, rate_override, pending_pause_before
        new_emos: dict[str, float] = {}
        for part in (p.strip().lower() for p in body.split(",") if p.strip()):
            if part.startswith("pause:"):
                raw_ms = part.split(":", 1)[1].strip().rstrip("ms")
                try:
                    ms = int(np.clip(int(float(raw_ms)), 50, 2000))
                except ValueError:
                    ms = 250
                if clauses:
                    clauses[-1].pause_after_ms = max(clauses[-1].pause_after_ms, ms)
                else:
                    pending_pause_before += ms
            elif part.startswith("rate:"):
                try:
                    rate_override = float(np.clip(float(part.split(":", 1)[1]), 0.72, 1.32))
                except ValueError:
                    pass
            elif part in MICRO_EVENTS:
                if clauses and pending_pause_before == 0:
                    clauses[-1].micro_events_after.append(part)
                else:
                    pending_micro_before.append(part)
            else:
                canon = EMOTION_ALIASES.get(part, part)
                if canon in EMOTION_LABELS:
                    new_emos[canon] = 0.75
        if new_emos:
            active_emos = new_emos

    for idx, tok in enumerate(tokens):
        if idx % 2 == 1:
            _apply_tag(tok)
            continue
        chunk = tok.strip()
        if not chunk:
            continue
        for ctext in (c.strip() for c in _CLAUSE_SPLIT_RE.split(chunk) if c.strip()):
            if active_emos:
                emos = dict(active_emos)
                if user_voice_quality == "whispered":
                    emos["whispered"] = max(emos.get("whispered", 0.0), 0.55)
            else:
                emos = _auto_infer_emotion(ctext, user_voice_quality)
            cad = _blend_cadence(emos)
            pace = rate_override if rate_override is not None else cad["rate"]
            gain_db = cad["gain_db"]
            if user_voice_quality == "whispered":
                gain_db = min(gain_db, -6.0)
            clauses.append(SpokenClause(
                clause_index=len(clauses),
                clean_text=ctext,
                emotion_weights=emos,
                pace_multiplier=round(float(pace), 4),
                energy_db_offset=round(float(gain_db), 2),
                pause_before_ms=pending_pause_before,
                pause_after_ms=_punct_pause_ms(ctext, cad),
                micro_events_before=list(pending_micro_before),
                micro_events_after=[],
            ))
            pending_pause_before = 0
            pending_micro_before.clear()

    # M2-proven underrun guard: if Clause 0 is a tiny 1-3 word opener with no
    # explicit micro-event separating it from Clause 1, merge Clause 0 + Clause 1
    # so CPU synthesis of Clause 2 finishes well before Clause 0 playback ends!
    if (
        len(clauses) >= 2
        and len(clauses[0].clean_text.split()) < min_first_clause_words
        and not clauses[0].micro_events_after
        and not clauses[1].micro_events_before
        and clauses[0].emotion_weights == clauses[1].emotion_weights
    ):
        c0, c1 = clauses[0], clauses[1]
        c0.clean_text = f"{c0.clean_text} {c1.clean_text}"
        c0.pause_after_ms = c1.pause_after_ms
        c0.micro_events_after = list(c1.micro_events_after)
        clauses.pop(1)
        for i, c in enumerate(clauses):
            c.clause_index = i

    return clauses


def resample_linear(pcm: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Fast zero-dependency resampling (e.g., Kokoro 24 kHz -> C11 AEC 16 kHz)."""
    if src_sr == dst_sr or pcm.size == 0:
        return np.ascontiguousarray(pcm, dtype=np.float32)
    dst_len = int(round(pcm.size * (dst_sr / float(src_sr))))
    if dst_len <= 1:
        return np.zeros(0, dtype=np.float32)
    src_x = np.arange(pcm.size, dtype=np.float64)
    dst_x = np.linspace(0.0, pcm.size - 1.0, dst_len, dtype=np.float64)
    return np.interp(dst_x, src_x, pcm.astype(np.float64)).astype(np.float32)


def save_wav(path: Path, pcm_f32: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm_i16 = np.clip(np.round(np.asarray(pcm_f32, dtype=np.float32) * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_i16.tobytes())


class KokoroStyleEngine:
    """Real CPU Kokoro-82M style-vector TTS engine with Length-Deconfounded emotion blending."""

    # Gentle speaker-manifold style anchors (keep base voice identity ~80% pure so
    # pitch stays consistent while C11 Frequency Emotion Sculptor drives Hz pitch & spectral tilt!)
    DEFAULT_EMOTION_VOICE_ANCHORS: dict[str, tuple[str, float]] = {
        "warm":       ("af_bella",  0.22),
        "amused":     ("af_sky",    0.20),
        "empathetic": ("af_sarah",  0.22),
        "excited":    ("af_nova",   0.20),
        "serious":    ("bf_emma",   0.22),
        "soft":       ("af_nicole", 0.28),
        "whispered":  ("af_nicole", 0.35),
    }

    def __init__(
        self,
        model_path: Path | None = None,
        voices_path: Path | None = None,
        *,
        base_voice: str = "af_heart",
        r_max_scale: float = 0.85,
    ) -> None:
        from kokoro_onnx import Kokoro  # lazy import so vtalks works without kokoro-onnx

        base_models = default_vtalks_models_dir()
        self.model_path = Path(model_path) if model_path is not None else (base_models / "kokoro-v1.0.int8.onnx")
        self.voices_path = Path(voices_path) if voices_path is not None else (base_models / "voices-v1.0.bin")
        self.base_voice = base_voice
        self.r_max_scale = r_max_scale
        self._kokoro = Kokoro(str(self.model_path), str(self.voices_path))
        self.available_voices: list[str] = sorted(self._kokoro.get_voices())

        # Extract real [510, 1, 256] base speaker pack + emotion direction tensor!
        self.base_style: np.ndarray = np.asarray(
            self._kokoro.get_voice_style(base_voice), dtype=np.float32
        )  # shape (510, 1, 256)
        self.emotion_dirs: dict[str, np.ndarray] = {}
        self.emotion_mean_dirs_256: dict[str, np.ndarray] = {}
        self._build_real_emotion_directions()

    def _build_real_emotion_directions(self) -> None:
        """Compute length-deconfounded emotion directions directly on Kokoro's [510, 1, 256] manifold."""
        base_2d = self.base_style[:, 0, :].astype(np.float64)  # [510, 256]
        # Estimate median radius of real voice-to-voice offsets for manifold clamping
        norms: list[float] = []
        for emo, (vname, _default_scale) in self.DEFAULT_EMOTION_VOICE_ANCHORS.items():
            if vname not in self.available_voices:
                continue
            target = np.asarray(self._kokoro.get_voice_style(vname), dtype=np.float64)[:, 0, :]
            diff = target - base_2d  # exact per-length-slice displacement [510, 256]
            # Length-invariant mean direction [256] (for compact 8 KiB VTAD1 packing)
            mean_dir = diff.mean(axis=0)
            mean_norm = float(np.linalg.norm(mean_dir)) + 1e-12
            self.emotion_mean_dirs_256[emo] = (mean_dir / mean_norm).astype(np.float32)
            # Store exact full-slice displacement for high-fidelity Kokoro synthesis
            self.emotion_dirs[emo] = diff.astype(np.float32)
            norms.append(float(np.median(np.linalg.norm(diff, axis=1))))
        self.r_max = (float(np.median(norms)) * self.r_max_scale) if norms else 1.5

    def blend_style_pack(self, emotion_weights: dict[str, float]) -> np.ndarray:
        """Compute continuous blended [510, 1, 256] style vector with manifold norm-clamping."""
        delta = np.zeros_like(self.base_style, dtype=np.float32)
        for emo, alpha in emotion_weights.items():
            if emo == "neutral" or alpha <= 0.0:
                continue
            if emo in self.emotion_dirs:
                scale = self.DEFAULT_EMOTION_VOICE_ANCHORS[emo][1]
                delta[:, 0, :] += float(alpha) * scale * self.emotion_dirs[emo]

        # Per-slice manifold norm clamp so extreme blends never break voice timbre
        slice_norms = np.linalg.norm(delta[:, 0, :], axis=1, keepdims=True)
        over = slice_norms > self.r_max
        if np.any(over):
            factor = np.where(over, self.r_max / np.maximum(slice_norms, 1e-8), 1.0)
            delta[:, 0, :] *= factor.astype(np.float32)
        return (self.base_style + delta).astype(np.float32)

    def synthesize_clause(
        self,
        clause: SpokenClause,
        *,
        start_time_ms: int = 0,
    ) -> SynthesizedClause:
        style_vec = self.blend_style_pack(clause.emotion_weights)
        t0 = time.perf_counter()
        pcm, sr = self._kokoro.create(
            clause.clean_text,
            voice=style_vec,
            speed=float(clause.pace_multiplier),
            lang="en-us",
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        pcm_f32 = np.asarray(pcm, dtype=np.float32)

        # Apply C11 Frequency-Domain Emotion Sculptor (Hz pitch shift + 4-band tilt + breathiness)
        try:
            from .native import VTalksDspNative
            dominant_emo = max(
                clause.emotion_weights.items(),
                key=lambda kv: kv[1],
                default=("neutral", 1.0),
            )[0]
            dsp_sc = VTalksDspNative()
            try:
                pcm_f32 = dsp_sc.sculpt_emotion_f32(pcm_f32, sample_rate=int(sr), emotion=dominant_emo)
            finally:
                dsp_sc.close()
        except Exception:
            if abs(clause.energy_db_offset) > 0.05:
                gain_lin = 10.0 ** (clause.energy_db_offset / 20.0)
                pcm_f32 = np.clip(pcm_f32 * gain_lin, -0.96, 0.96).astype(np.float32)

        dur_ms = (pcm_f32.size / float(sr)) * 1000.0
        # Estimate proportional word timestamps weighted by character count + punctuation
        raw_words = clause.clean_text.split()
        weights = [max(2, len(re.sub(r"[^\w]", "", w))) + (2 if w[-1:] in ",;:" else 0) for w in raw_words]
        total_w = max(1, sum(weights))
        timings: list[WordTiming] = []
        cur = float(start_time_ms)
        for idx, (w, wt) in enumerate(zip(raw_words, weights)):
            w_dur = dur_ms * (wt / total_w)
            timings.append(WordTiming(word=w, word_index=idx, t0_ms=int(round(cur)), t1_ms=int(round(cur + w_dur))))
            cur += w_dur

        return SynthesizedClause(
            clause=clause,
            pcm_f32=pcm_f32,
            sample_rate=int(sr),
            synth_wall_ms=round(wall_ms, 2),
            audio_dur_ms=round(dur_ms, 2),
            words=timings,
        )

    def stream_speak(
        self,
        raw_text: str,
        *,
        user_voice_quality: str | None = None,
    ) -> Iterator[SynthesizedClause]:
        """Yield synthesized clauses incrementally for low-TTFA clause-level playback."""
        clauses = parse_performance_clauses(raw_text, user_voice_quality=user_voice_quality)
        cursor_ms = 0
        global_word_idx = 0
        for c in clauses:
            cursor_ms += c.pause_before_ms
            syn = self.synthesize_clause(c, start_time_ms=cursor_ms)
            for wt in syn.words:
                wt.word_index = global_word_idx
                global_word_idx += 1
            cursor_ms += int(round(syn.audio_dur_ms)) + c.pause_after_ms
            yield syn


def apply_barge_in_duck_and_recover(
    pcm_f32: np.ndarray,
    sample_rate: int,
    words: list[WordTiming],
    cut_ms: int,
    *,
    fade_ms: int = 70,
) -> BargeInResult:
    """Apply 70ms raised-cosine smooth fade-out at cut_ms and return exact interrupted word."""
    cut_sample = int(np.clip(round(cut_ms * sample_rate / 1000.0), 0, pcm_f32.size))
    fade_n = max(16, int(round(fade_ms * sample_rate / 1000.0)))
    end_fade = min(pcm_f32.size, cut_sample + fade_n)

    out = pcm_f32[:end_fade].copy()
    actual_fade = end_fade - cut_sample
    if actual_fade > 1:
        curve = (0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, actual_fade)))).astype(np.float32)
        out[cut_sample:end_fade] *= curve
    # Append 200ms clean silence tail
    out = np.concatenate([out, np.zeros(int(0.2 * sample_rate), dtype=np.float32)])

    # Exact word lookup
    hit = words[0] if words else WordTiming(word="", word_index=-1, t0_ms=0, t1_ms=0)
    for wt in words:
        if wt.t0_ms <= cut_ms <= wt.t1_ms:
            hit = wt
            break
        if wt.t0_ms <= cut_ms:
            hit = wt
    prefix = " ".join(w.word for w in words[: hit.word_index + 1]) if hit.word_index >= 0 else ""

    return BargeInResult(
        cut_ms=cut_ms,
        duck_fade_ms=fade_ms,
        interrupted_at_word=hit.word,
        interrupted_word_index=hit.word_index,
        assistant_spoken_prefix=prefix,
        ducked_pcm_f32=out,
    )


class ChatterboxTurboEngine:
    """Expressive Q4 ONNX neural TTS plugin (ResembleAI Chatterbox-Turbo 350M, MIT).

    Supports native paralinguistic & emotion tokens ([happy], [laugh], [chuckle],
    [sigh], [whispering], [surprised], [gasp], [shush], [sarcastic], [crying])
    plus zero-shot voice cloning from cached `.npz` voice embeddings (zero PyTorch!).
    """

    SAMPLE_RATE = 24000
    START_SPEECH_TOKEN = 6561
    STOP_SPEECH_TOKEN = 6562
    SILENCE_TOKEN = 4299
    NUM_KV_HEADS = 16
    HEAD_DIM = 64

    EMOTION_TO_NATIVE_TAG: dict[str, str] = {
        "excited": "[happy]",
        "amused": "[chuckle]",
        "whispered": "[whispering]",
        "surprised": "[surprised]",
    }

    EMOTION_TO_MOOD_BANK: dict[str, tuple[str, float]] = {
        "excited":    ("animated", 0.86),
        "amused":     ("animated", 0.86),
        "surprised":  ("animated", 0.86),
        "warm":       ("warm",     0.82),
        "empathetic": ("warm",     0.82),
        "soft":       ("warm",     0.80),
        "whispered":  ("warm",     0.78),
        "serious":    ("warm",     0.74),
        "neutral":    ("casual",   0.84),
    }

    def __init__(
        self,
        model_dir: Path | None = None,
        voice_cache_npz: Path | None = None,
        *,
        threads: int = 2,
        repetition_penalty: float = 1.2,
    ) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        base_models = default_vtalks_models_dir()
        self.model_dir = Path(model_dir) if model_dir is not None else (base_models / "chatterbox_turbo_q4")
        self.voice_cache_npz = (
            Path(voice_cache_npz)
            if voice_cache_npz is not None
            else (base_models / "voices" / "lila_multimood_voice_bank.npz")
        )
        self.repetition_penalty = float(repetition_penalty)

        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, int(threads))
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        self._embed = ort.InferenceSession(str(self.model_dir / "onnx" / "embed_tokens_q4.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
        self._lm = ort.InferenceSession(str(self.model_dir / "onnx" / "language_model_q4.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
        self._dec = ort.InferenceSession(str(self.model_dir / "onnx" / "conditional_decoder_q4.onnx"), sess_options=so, providers=["CPUExecutionProvider"])

        z = np.load(str(self.voice_cache_npz))
        self.voice_bank: dict[str, dict[str, np.ndarray]] = {}
        if "cond_emb" in z.files:
            # Single-voice cache (.npz)
            single = {
                "cond_emb": z["cond_emb"],
                "prompt_token": z["prompt_token"],
                "speaker_embeddings": z["speaker_embeddings"],
                "speaker_features": z["speaker_features"],
            }
            self.voice_bank["default"] = single
            self.default_mood = "default"
        else:
            # Multi-mood voice bank (<mood>_cond_emb, e.g. animated / casual / warm)
            moods = sorted({k[: -len("_cond_emb")] for k in z.files if k.endswith("_cond_emb")})
            for m in moods:
                self.voice_bank[m] = {
                    "cond_emb": z[f"{m}_cond_emb"],
                    "prompt_token": z[f"{m}_prompt_token"],
                    "speaker_embeddings": z[f"{m}_speaker_embeddings"],
                    "speaker_features": z[f"{m}_speaker_features"],
                }
            self.default_mood = "casual" if "casual" in self.voice_bank else moods[0]

        self._kv_specs = [
            (inp.name, np.float16 if inp.type == "tensor(float16)" else np.float32)
            for inp in self._lm.get_inputs()
            if "past_key_values" in inp.name
        ]

    def unload(self) -> None:
        """Release ONNX Runtime sessions cleanly (Sensa-style low-RAM lifecycle)."""
        self._embed = None
        self._lm = None
        self._dec = None

    def _select_voice(self, mood: str | None) -> dict[str, np.ndarray]:
        if mood and mood in self.voice_bank:
            return self.voice_bank[mood]
        return self.voice_bank[self.default_mood]

    @staticmethod
    def _sample(logits: np.ndarray, rng: np.random.Generator, temperature: float, top_p: float, top_k: int) -> int:
        if temperature <= 0.05:
            return int(np.argmax(logits))
        x = logits.astype(np.float64) / float(temperature)
        if 0 < top_k < x.size:
            idx = np.argpartition(x, -top_k)[-top_k:]
            masked = np.full_like(x, -1e30)
            masked[idx] = x[idx]
            x = masked
        x = x - np.max(x)
        probs = np.exp(x)
        probs /= np.sum(probs)
        order = np.argsort(probs)[::-1]
        cut = int(np.searchsorted(np.cumsum(probs[order]), top_p)) + 1
        keep = order[: max(1, cut)]
        pk = probs[keep]
        pk /= np.sum(pk)
        return int(rng.choice(keep, p=pk))

    def synthesize_text(
        self,
        text: str,
        *,
        mood: str | None = None,
        temperature: float = 0.84,
        top_p: float = 0.94,
        top_k: int = 60,
        max_new_tokens: int = 360,
        seed: int | None = None,
    ) -> tuple[np.ndarray, int, float]:
        t0 = time.perf_counter()
        cond = self._select_voice(mood)
        rng = np.random.default_rng(seed)
        input_ids = np.array([self._tokenizer.encode(text).ids], dtype=np.int64)
        gen = np.array([[self.START_SPEECH_TOKEN]], dtype=np.int64)
        past_kv: dict[str, np.ndarray] = {}
        attention_mask = None
        position_ids = None

        for step in range(max_new_tokens):
            embeds = self._embed.run(None, {"input_ids": input_ids})[0]
            if step == 0:
                embeds = np.concatenate((cond["cond_emb"], embeds), axis=1)
                bsz, seq_len, _ = embeds.shape
                past_kv = {
                    kname: np.zeros([bsz, self.NUM_KV_HEADS, 0, self.HEAD_DIM], dtype=kdtype)
                    for kname, kdtype in self._kv_specs
                }
                attention_mask = np.ones((bsz, seq_len), dtype=np.int64)
                position_ids = np.arange(seq_len, dtype=np.int64).reshape(1, -1)

            outs = self._lm.run(
                None,
                {"inputs_embeds": embeds, "attention_mask": attention_mask, "position_ids": position_ids, **past_kv},
            )
            logits = outs[0][:, -1, :].copy()
            present_kv = outs[1:]
            uniq = np.unique(gen[0])
            vals = logits[0, uniq]
            logits[0, uniq] = np.where(vals < 0.0, vals * self.repetition_penalty, vals / self.repetition_penalty)
            if step < 12:
                logits[0, self.STOP_SPEECH_TOKEN] = -1e9
            tok = self._sample(logits[0], rng, temperature=temperature, top_p=top_p, top_k=top_k)
            next_id = np.array([[tok]], dtype=np.int64)
            gen = np.concatenate((gen, next_id), axis=-1)
            if tok == self.STOP_SPEECH_TOKEN:
                break
            input_ids = next_id
            attention_mask = np.concatenate([attention_mask, np.ones((1, 1), dtype=np.int64)], axis=1)
            position_ids = position_ids[:, -1:] + 1
            for j, (kname, _) in enumerate(self._kv_specs):
                past_kv[kname] = present_kv[j]

        speech_tokens = gen[:, 1:-1] if gen[0, -1] == self.STOP_SPEECH_TOKEN else gen[:, 1:]
        silence_tokens = np.full((1, 3), self.SILENCE_TOKEN, dtype=np.int64)
        dec_tokens = np.concatenate([cond["prompt_token"], speech_tokens, silence_tokens], axis=1)
        wav = self._dec.run(
            None,
            {
                "speech_tokens": dec_tokens,
                "speaker_embeddings": cond["speaker_embeddings"],
                "speaker_features": cond["speaker_features"],
            },
        )[0].squeeze(axis=0).astype(np.float32)

        n_prompt_tok = int(cond["prompt_token"].shape[1])
        expected_gen = int((speech_tokens.shape[1] + 3) * 960)
        if len(wav) > expected_gen + int(0.5 * n_prompt_tok * 960):
            cut = len(wav) - expected_gen
            if 0 < cut < len(wav) - 2400:
                wav = wav[cut:]

        return np.clip(wav, -0.98, 0.98).astype(np.float32), self.SAMPLE_RATE, (time.perf_counter() - t0) * 1000.0

    def synthesize_clause(self, clause: SpokenClause, *, start_time_ms: int = 0) -> SynthesizedClause:
        prefix_tags: list[str] = []
        chosen_mood: str | None = None
        chosen_temp = 0.84
        for emo, w in sorted(clause.emotion_weights.items(), key=lambda kv: -kv[1]):
            if w >= 0.45:
                if emo in self.EMOTION_TO_MOOD_BANK and chosen_mood is None:
                    chosen_mood, chosen_temp = self.EMOTION_TO_MOOD_BANK[emo]
                if emo in self.EMOTION_TO_NATIVE_TAG and not prefix_tags:
                    prefix_tags.append(self.EMOTION_TO_NATIVE_TAG[emo])
        for ev in clause.micro_events_before:
            if ev in {"sigh", "chuckle", "laugh", "gasp", "shush"}:
                prefix_tags.append(f"[{ev}]")
        prompt_text = (" ".join(prefix_tags) + " " + clause.clean_text).strip() if prefix_tags else clause.clean_text
        pcm, sr, synth_ms = self.synthesize_text(prompt_text, mood=chosen_mood, temperature=chosen_temp)
        dur_ms = (pcm.size / float(sr)) * 1000.0
        raw_words = [w for w in clause.clean_text.split() if w.strip()]
        words: list[WordTiming] = []
        if raw_words:
            weights = [max(2, len(re.sub(r"[^A-Za-z0-9]", "", w))) for w in raw_words]
            total_w = float(sum(weights))
            cur = float(start_time_ms)
            for idx, (w, wt) in enumerate(zip(raw_words, weights)):
                span = dur_ms * (wt / total_w)
                words.append(WordTiming(word=w, word_index=idx, t0_ms=int(round(cur)), t1_ms=int(round(cur + span))))
                cur += span
        return SynthesizedClause(
            clause=clause,
            sample_rate=sr,
            pcm_f32=pcm,
            synth_wall_ms=round(synth_ms, 2),
            audio_dur_ms=round(dur_ms, 2),
            words=words,
        )

    def stream_speak(
        self,
        raw_text: str,
        *,
        user_voice_quality: str | None = None,
    ) -> Iterator[SynthesizedClause]:
        clauses = parse_performance_clauses(raw_text, user_voice_quality=user_voice_quality)
        cursor_ms = 0
        global_word_idx = 0
        for c in clauses:
            cursor_ms += c.pause_before_ms
            syn = self.synthesize_clause(c, start_time_ms=cursor_ms)
            for wt in syn.words:
                wt.word_index = global_word_idx
                global_word_idx += 1
            cursor_ms += int(round(syn.audio_dur_ms)) + c.pause_after_ms
            yield syn
