"""Sensa subtitle generation, SRT/ASS formatting/parsing, and FFmpeg burn-in."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Sequence, Union

from ..capabilities import EngineCapability, SensaEngine
from ..config import SensaConfig
from ..errors import MediaValidationError
from ..resources import ResourceBudgetManager, run_media_command
from .audio import Transcript


@dataclass(frozen=True)
class SubtitleCue:
    """Single timed subtitle entry."""

    index: int
    start_sec: float
    end_sec: float
    text: str


def _format_srt_ts(seconds: float) -> str:
    ms_total = max(0, int(round(float(seconds) * 1000.0)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _format_ass_ts(seconds: float) -> str:
    cs_total = max(0, int(round(float(seconds) * 100.0)))
    hours, rem = divmod(cs_total, 360_000)
    minutes, rem = divmod(rem, 6_000)
    secs, cs = divmod(rem, 100)
    return f"{hours:d}:{minutes:02d}:{secs:02d}.{cs:02d}"


def _parse_srt_ts(raw: str) -> float:
    m = re.match(r"^\s*(\d+):(\d{2}):(\d{2})[,.](\d{3})\s*$", raw)
    if not m:
        raise MediaValidationError(f"Invalid SRT timestamp: '{raw}'")
    h, mnt, sec, ms = (int(m.group(i)) for i in range(1, 5))
    return h * 3600.0 + mnt * 60.0 + sec + ms / 1000.0


def _wrap_text_chunks(text: str, max_chars: int) -> list[str]:
    words = str(text or "").split()
    if not words:
        return []
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for word in words:
        add = len(word) + (1 if cur else 0)
        if cur and cur_len + add > max_chars:
            chunks.append(" ".join(cur))
            cur = [word]
            cur_len = len(word)
        else:
            cur.append(word)
            cur_len += add
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape path characters that carry meaning inside ffmpeg filtergraphs."""
    raw = str(path.resolve())
    return (
        raw.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace(",", "\\,")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )


class SubtitleEngine(SensaEngine):
    """SRT and ASS subtitle generation, parsing, and FFmpeg burn-in."""

    engine_id = "subtitles"
    version = "0.1.0"

    def __init__(self, config: SensaConfig, budget: ResourceBudgetManager) -> None:
        super().__init__()
        self._config = config
        self._budget = budget

    def describe(self) -> EngineCapability:
        missing = self.probe_binaries((self._config.ffmpeg_bin,))
        return EngineCapability(
            engine_id=self.engine_id,
            version=self.version,
            summary="Subtitle cue segmentation, SRT/ASS serialization/parsing, and FFmpeg ASS/SRT burn-in.",
            operations=("generate", "to_srt", "parse_srt", "write_srt", "to_ass", "write_ass", "burn_in"),
            required_binaries=(self._config.ffmpeg_bin,),
            optional_packages=("pysubs2",),
            estimated_ram_mb=48,
            gpu_optional=True,
            available=len(missing) == 0,
            missing_dependencies=missing,
        )

    def generate(
        self,
        source: Union[Transcript, str, Sequence[SubtitleCue]],
        *,
        duration_sec: Optional[float] = None,
        max_chars_per_cue: int = 42,
        max_cue_duration: float = 4.0,
    ) -> list[SubtitleCue]:
        """Generate timed subtitle cues from a Transcript, plain text, or existing cues."""
        self._budget.ensure_loaded(self)
        if int(max_chars_per_cue) <= 0 or float(max_cue_duration) <= 0:
            raise MediaValidationError("max_chars_per_cue and max_cue_duration must be positive.")

        if isinstance(source, Sequence) and not isinstance(source, str):
            return [
                SubtitleCue(index=i + 1, start_sec=cue.start_sec, end_sec=cue.end_sec, text=cue.text)
                for i, cue in enumerate(source)
            ]

        cues: list[SubtitleCue] = []
        if isinstance(source, Transcript):
            if source.segments:
                idx = 1
                for seg in source.segments:
                    chunks = _wrap_text_chunks(seg.text, int(max_chars_per_cue))
                    if not chunks:
                        continue
                    span = max(0.2, float(seg.end_sec) - float(seg.start_sec))
                    step = span / float(len(chunks))
                    for j, chunk in enumerate(chunks):
                        s = round(seg.start_sec + j * step, 3)
                        e = round(min(seg.end_sec, s + min(float(max_cue_duration), step)), 3)
                        if e <= s:
                            e = round(s + 0.2, 3)
                        cues.append(SubtitleCue(index=idx, start_sec=s, end_sec=e, text=chunk))
                        idx += 1
                return cues
            text = source.text
        else:
            text = str(source or "")

        chunks = _wrap_text_chunks(text, int(max_chars_per_cue))
        if not chunks:
            return []
        total = float(duration_sec) if duration_sec and duration_sec > 0 else len(chunks) * min(float(max_cue_duration), 2.5)
        step = max(0.2, total / float(len(chunks)))
        for idx, chunk in enumerate(chunks):
            s = round(idx * step, 3)
            e = round(min(total, s + min(float(max_cue_duration), step)), 3)
            if e <= s:
                e = round(s + 0.2, 3)
            cues.append(SubtitleCue(index=idx + 1, start_sec=s, end_sec=e, text=chunk))
        return cues

    def to_srt(self, cues: Sequence[SubtitleCue]) -> str:
        """Serialize subtitle cues to standard SubRip (.srt) text."""
        self._budget.ensure_loaded(self)
        blocks: list[str] = []
        for idx, cue in enumerate(cues, start=1):
            blocks.append(
                f"{idx}\n{_format_srt_ts(cue.start_sec)} --> {_format_srt_ts(cue.end_sec)}\n{cue.text.strip()}"
            )
        return ("\n\n".join(blocks) + "\n") if blocks else ""

    def parse_srt(self, srt_text: str) -> list[SubtitleCue]:
        """Parse SubRip (.srt) text back into SubtitleCue entries."""
        self._budget.ensure_loaded(self)
        normalized = str(srt_text or "").replace("\r\n", "\n").strip()
        if not normalized:
            return []
        cues: list[SubtitleCue] = []
        for raw_block in re.split(r"\n\s*\n", normalized):
            lines = [line for line in raw_block.splitlines() if line.strip() != ""]
            if len(lines) < 2:
                continue
            ts_idx = 1 if "-->" in lines[1] else 0
            if "-->" not in lines[ts_idx]:
                continue
            left, right = lines[ts_idx].split("-->", 1)
            start_sec = _parse_srt_ts(left)
            end_sec = _parse_srt_ts(right)
            text = "\n".join(lines[ts_idx + 1 :]).strip()
            cues.append(
                SubtitleCue(
                    index=len(cues) + 1,
                    start_sec=round(start_sec, 3),
                    end_sec=round(end_sec, 3),
                    text=text,
                )
            )
        return cues

    def write_srt(self, cues: Sequence[SubtitleCue], output_path: Path | str) -> Path:
        """Write cues to an .srt file."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_srt(cues), encoding="utf-8")
        return out

    def to_ass(
        self,
        cues: Sequence[SubtitleCue],
        *,
        play_res_x: int = 1280,
        play_res_y: int = 720,
        font_name: str = "DejaVu Sans",
        font_size: int = 36,
    ) -> str:
        """Serialize subtitle cues to styled Advanced SubStation Alpha (.ass) text."""
        self._budget.ensure_loaded(self)
        header = (
            "[Script Info]\n"
            "ScriptType: v4.00+\n"
            f"PlayResX: {int(play_res_x)}\n"
            f"PlayResY: {int(play_res_y)}\n"
            "WrapStyle: 0\n\n"
            "[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
            "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
            "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
            f"Style: Default,{font_name},{int(font_size)},&H00FFFFFF,&H000000FF,&H00000000,"
            "&H64000000,0,0,0,0,100,100,0,0,1,2,1,2,20,20,30,1\n\n"
            "[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        )
        events = []
        for cue in cues:
            clean_text = cue.text.replace("\r\n", "\n").replace("\n", "\\N")
            events.append(
                f"Dialogue: 0,{_format_ass_ts(cue.start_sec)},{_format_ass_ts(cue.end_sec)},"
                f"Default,,0,0,0,,{clean_text}"
            )
        return header + "\n".join(events) + ("\n" if events else "")

    def write_ass(
        self,
        cues: Sequence[SubtitleCue],
        output_path: Path | str,
        *,
        play_res_x: int = 1280,
        play_res_y: int = 720,
        font_name: str = "DejaVu Sans",
        font_size: int = 36,
    ) -> Path:
        """Write cues to an .ass file."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            self.to_ass(
                cues,
                play_res_x=play_res_x,
                play_res_y=play_res_y,
                font_name=font_name,
                font_size=font_size,
            ),
            encoding="utf-8",
        )
        return out

    def burn_in(
        self,
        video_path: Path | str,
        subtitle_path: Path | str,
        output_path: Path | str,
    ) -> Path:
        """Burn an .ass or .srt subtitle track into a video via FFmpeg."""
        self._budget.ensure_loaded(self)
        vid = Path(video_path)
        sub = Path(subtitle_path)
        if not vid.is_file():
            raise MediaValidationError(f"Video file does not exist: {vid}")
        if not sub.is_file():
            raise MediaValidationError(f"Subtitle file does not exist: {sub}")

        ext = sub.suffix.lower()
        escaped = _escape_ffmpeg_filter_path(sub)
        if ext in {".ass", ".ssa"}:
            vf = f"ass={escaped}"
        elif ext == ".srt":
            vf = f"subtitles={escaped}"
        else:
            raise MediaValidationError(f"Unsupported subtitle extension '{ext}'. Use .ass, .ssa, or .srt.")

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        run_media_command(
            [
                self._config.ffmpeg_bin,
                "-y",
                "-v",
                "error",
                *self._budget.ffmpeg_thread_args(),
                "-i",
                str(vid),
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-c:a",
                "copy",
                str(out),
            ],
            timeout=self._config.command_timeout_sec,
        )
        return out
