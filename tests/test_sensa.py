"""Comprehensive standalone & adapter tests for Sensa v0.1 using real FFmpeg test media."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

from src.capability_engine import build_default_capability_engine
from src.harness.media_adapter import (
    SensaCapabilityProvider,
    attach_sensa_provider,
    detach_sensa_provider,
)
from src.harness.tools import ToolRegistry
from src.sensa import (
    MissingDependencyError,
    Sensa,
    SensaConfig,
    SubtitleCue,
    Transcript,
)


def _ffmpeg_cmd(args: list[str]) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", *args],
        check=True,
        capture_output=True,
        text=True,
    )


def _make_scene_cut_video(out_path: Path) -> Path:
    """Create a 2.0s 160x120 MP4 with a sharp blue->yellow scene cut at t=1.0s and 440Hz audio."""
    _ffmpeg_cmd(
        [
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=160x120:d=1.0:r=15",
            "-f",
            "lavfi",
            "-i",
            "color=c=yellow:s=160x120:d=1.0:r=15",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=2.0",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-map",
            "2:a",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(out_path),
        ]
    )
    return out_path


def _make_silence_audio(out_path: Path) -> Path:
    """Create a 2.4s WAV with tone -> 0.8s silence -> tone."""
    _ffmpeg_cmd(
        [
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=0.8",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono:d=0.8",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=550:sample_rate=16000:duration=0.8",
            "-filter_complex",
            "[0:a][1:a][2:a]concat=n=3:v=0:a=1[a]",
            "-map",
            "[a]",
            "-acodec",
            "pcm_s16le",
            str(out_path),
        ]
    )
    return out_path


def _make_moving_box_frames(out_dir: Path, count: int = 5) -> list[Path]:
    """Generate a sequence of PNG frames with a white square moving right."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for idx in range(count):
        img = Image.new("RGB", (160, 120), (15, 20, 30))
        draw = ImageDraw.Draw(img)
        x1 = 15 + idx * 14
        draw.rectangle((x1, 40, x1 + 28, 70), fill=(255, 255, 255))
        p = out_dir / f"move_{idx:02d}.png"
        img.save(p)
        paths.append(p)
    return paths


class _FakeTranscriber:
    def __init__(self, text: str = "Hello world from mocked vTalks transcriber") -> None:
        self.text = text
        self.calls: list[Path] = []

    def transcribe(self, audio_path: Path) -> str:
        self.calls.append(Path(audio_path))
        return self.text


class SensaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.root = Path(self.tmpdir.name)
        self.config = SensaConfig(work_dir=self.root / "work", max_resident_engines=2)
        self.sensa = Sensa(self.config)
        self.addCleanup(self.sensa.close)

    def test_01_standalone_isolation_ast(self) -> None:
        sensa_dir = Path(__file__).resolve().parents[1] / "src" / "sensa"
        forbidden_prefixes = (
            "src.core",
            "src.harness",
            "src.daemon",
            "src.oia",
            "src.capability_engine",
            "engine",
            "vtalks",
            "src.vtalks",
        )
        py_files = sorted(sensa_dir.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 10)
        for py_file in py_files:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            # Check top-level module body statements only for lazy vtalks exclusion;
            # forbid src.core/harness/daemon/oia/capability_engine/engine everywhere.
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for pref in forbidden_prefixes[:6]:
                            self.assertFalse(
                                alias.name == pref or alias.name.startswith(pref + "."),
                                f"Forbidden import {alias.name} in {py_file}",
                            )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    for pref in forbidden_prefixes[:6]:
                        self.assertFalse(
                            mod == pref or mod.startswith(pref + "."),
                            f"Forbidden from-import {mod} in {py_file}",
                        )
            for top_node in tree.body:
                if isinstance(top_node, ast.Import):
                    for alias in top_node.names:
                        self.assertFalse(alias.name.startswith("vtalks"))
                elif isinstance(top_node, ast.ImportFrom):
                    self.assertFalse((top_node.module or "").startswith("vtalks"))

    def test_02_capabilities_and_lru_eviction(self) -> None:
        caps = self.sensa.capabilities()
        self.assertEqual(
            set(caps.keys()),
            {"video", "vision", "tracking", "audio", "subtitles", "enhancement"},
        )
        for cap in caps.values():
            self.assertTrue(cap.available, f"{cap.engine_id} missing {cap.missing_dependencies}")
        # Calling capabilities() must NOT load engines
        self.assertEqual(self.sensa.budget.resident_engine_ids, ())

        # Loading 3 engines with max_resident_engines=2 evicts the oldest
        self.sensa.budget.ensure_loaded(self.sensa.video)
        self.sensa.budget.ensure_loaded(self.sensa.vision)
        self.assertEqual(self.sensa.budget.resident_engine_ids, ("video", "vision"))
        self.assertTrue(self.sensa.video.is_loaded)

        self.sensa.budget.ensure_loaded(self.sensa.audio)
        self.assertEqual(self.sensa.budget.resident_engine_ids, ("vision", "audio"))
        self.assertFalse(self.sensa.video.is_loaded)
        self.assertTrue(self.sensa.audio.is_loaded)

    def test_03_video_engine_real_ffmpeg(self) -> None:
        vid = _make_scene_cut_video(self.root / "scene.mp4")
        meta = self.sensa.video.inspect(vid)
        self.assertEqual(meta.width, 160)
        self.assertEqual(meta.height, 120)
        self.assertGreaterEqual(meta.duration_sec, 1.8)
        self.assertTrue(meta.has_audio)

        frames = self.sensa.video.extract_frames(vid, self.root / "frames", fps=2.0, max_frames=3)
        self.assertEqual(len(frames), 3)
        self.assertTrue(all(f.is_file() for f in frames))

        single = self.sensa.video.extract_frame_at(vid, 0.5, self.root / "single.png")
        self.assertTrue(single.is_file())

        cuts = self.sensa.video.detect_scenes(vid, threshold=0.25)
        self.assertTrue(any(0.7 <= c.timestamp_sec <= 1.3 for c in cuts), f"Cuts were: {cuts}")

        trimmed = self.sensa.video.trim(vid, 0.2, 1.2, self.root / "trimmed.mp4")
        trim_meta = self.sensa.video.inspect(trimmed)
        self.assertGreaterEqual(trim_meta.duration_sec, 0.8)
        self.assertLessEqual(trim_meta.duration_sec, 1.3)

        transcoded = self.sensa.video.transcode(vid, self.root / "scaled.mp4", width=128)
        t_meta = self.sensa.video.inspect(transcoded)
        self.assertEqual(t_meta.width, 128)

    def test_04_vision_engine_vlm_alignment_and_motion(self) -> None:
        img_path = self.root / "odd.png"
        Image.new("RGB", (333, 211), (10, 40, 120)).save(img_path)

        imeta = self.sensa.vision.inspect_image(img_path)
        self.assertEqual((imeta.width, imeta.height), (333, 211))

        prep = self.sensa.vision.prepare_for_vlm(
            img_path,
            output_path=self.root / "vlm.png",
            patch_multiple=32,
        )
        w, h = prep.target_size
        self.assertEqual(w % 32, 0)
        self.assertEqual(h % 32, 0)
        self.assertEqual(prep.grid_size, (w // 32, h // 32))
        self.assertIsNotNone(prep.rgb_bytes)
        self.assertEqual(len(prep.rgb_bytes), w * h * 3)

        frames = _make_moving_box_frames(self.root / "move_frames", count=5)
        boxes = self.sensa.vision.detect_motion_regions(frames[0], frames[1])
        self.assertGreaterEqual(len(boxes), 1)
        # Disjoint frames (0 -> 2 -> 4): 3-frame intersection eliminates trailing ghost boxes cleanly
        clean_boxes = self.sensa.vision.detect_motion_regions(frames[0], frames[2], frame_c=frames[4])
        self.assertEqual(len(clean_boxes), 1)

        # Multi-color card should return distinct perceptual colors rather than near-duplicate background shades
        card_path = self.root / "palette_card.png"
        card = Image.new("RGB", (200, 120), (12, 34, 92))
        draw = ImageDraw.Draw(card)
        draw.rectangle((15, 20, 75, 100), fill=(230, 65, 85))
        draw.rectangle((85, 20, 145, 100), fill=(55, 195, 115))
        draw.ellipse((150, 30, 190, 90), fill=(245, 190, 45))
        card.save(card_path)
        colors = self.sensa.vision.extract_dominant_colors(card_path, k=4)
        self.assertEqual(len(colors), 4)
        for i in range(len(colors)):
            for j in range(i + 1, len(colors)):
                dist_sq = sum((colors[i][c] - colors[j][c]) ** 2 for c in range(3))
                self.assertGreaterEqual(dist_sq, 42 * 42)

        dets = self.sensa.vision.detect(frames[0], max_regions=5)
        self.assertGreaterEqual(len(dets), 1)
        self.assertEqual(dets[0].backend, "saliency_cpu")

    def test_05_tracking_engine_frames_and_video(self) -> None:
        frames = _make_moving_box_frames(self.root / "track_frames", count=5)
        tracks = self.sensa.tracking.track_frames(frames, fps=5.0, iou_threshold=0.1)
        self.assertGreaterEqual(len(tracks), 1)
        longest = max(tracks, key=lambda t: len(t.points))
        self.assertGreaterEqual(len(longest.points), 3)

        # Also run end-to-end track(video) on encoded moving-box clip
        vid_path = self.root / "moving.mp4"
        _ffmpeg_cmd(
            [
                "-framerate",
                "5",
                "-i",
                str(self.root / "track_frames" / "move_%02d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(vid_path),
            ]
        )
        res = self.sensa.tracking.track(vid_path, fps=5.0, max_frames=10, iou_threshold=0.1)
        self.assertGreaterEqual(res.sampled_frames, 4)
        self.assertGreaterEqual(len(res.tracks), 1)

        # Tracks must split cleanly across a hard scene cut
        cut_frames = _make_moving_box_frames(self.root / "cut_frames", count=3)
        shot2_dir = self.root / "cut_shot2"
        shot2_dir.mkdir(exist_ok=True)
        for j in range(3):
            s2_img = Image.new("RGB", (160, 120), (240, 210, 60))
            ImageDraw.Draw(s2_img).rectangle((20 + j * 12, 42, 46 + j * 12, 68), fill=(20, 30, 180))
            p2 = shot2_dir / f"s2_{j:02d}.png"
            s2_img.save(p2)
            cut_frames.append(p2)
        split_tracks = self.sensa.tracking.track_frames(cut_frames, fps=5.0, iou_threshold=0.1)
        for tr in split_tracks:
            self.assertFalse(tr.start_frame < 3 <= tr.end_frame, f"Track crossed cut: {tr}")

    def test_06_audio_engine_and_vtalks_boundary(self) -> None:
        vid = _make_scene_cut_video(self.root / "av.mp4")
        ameta = self.sensa.audio.inspect_audio(vid)
        self.assertEqual(ameta.sample_rate, 44100)

        wav = self.sensa.audio.extract_audio(vid, self.root / "extracted_16k.wav")
        wmeta = self.sensa.audio.inspect_audio(wav)
        self.assertEqual(wmeta.sample_rate, 16000)
        self.assertEqual(wmeta.channels, 1)

        sil_wav = _make_silence_audio(self.root / "silence.wav")
        silences = self.sensa.audio.detect_silence(sil_wav, noise_db=-35.0, min_duration=0.4)
        self.assertGreaterEqual(len(silences), 1)
        self.assertGreaterEqual(silences[0].duration_sec, 0.5)

        denoised = self.sensa.audio.denoise(sil_wav, self.root / "denoised.wav")
        self.assertTrue(denoised.is_file())
        normed = self.sensa.audio.normalize(sil_wav, self.root / "normed.wav")
        self.assertTrue(normed.is_file())
        self.assertEqual(self.sensa.audio.inspect_audio(normed).sample_rate, 16000)

        # Lazy vTalks resolver succeeds when Parakeet assets exist locally
        resolved_tr = self.sensa.audio._resolve_lazy_vtalks_transcriber()
        self.assertEqual(type(resolved_tr).__name__, "ParakeetTranscriber")

        fake = _FakeTranscriber("Sensa delegates speech to vTalks.")
        tr = self.sensa.audio.transcribe(vid, transcriber=fake)
        self.assertEqual(tr.text, "Sensa delegates speech to vTalks.")
        self.assertEqual(tr.backend, "_FakeTranscriber")
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(fake.calls[0].suffix, ".wav")

        # Without transcriber and with missing assets, raises MissingDependencyError cleanly
        with self.assertRaises(MissingDependencyError):
            self.sensa.audio._resolve_lazy_vtalks_transcriber_missing = None  # no-op attribute
            orig = self.sensa.audio._resolve_lazy_vtalks_transcriber
            self.sensa.audio._resolve_lazy_vtalks_transcriber = lambda: (_ for _ in ()).throw(
                MissingDependencyError("vtalks_asr_assets")
            )
            try:
                self.sensa.audio.transcribe(wav)
            finally:
                self.sensa.audio._resolve_lazy_vtalks_transcriber = orig

    def test_07_subtitle_engine_srt_ass_and_burn_in(self) -> None:
        tr = Transcript(source_path="demo.wav", text="First caption line and second caption line.", segments=(), backend="mock")
        cues = self.sensa.subtitles.generate(tr, duration_sec=2.0, max_chars_per_cue=22)
        self.assertGreaterEqual(len(cues), 2)

        srt = self.sensa.subtitles.to_srt(cues)
        parsed = self.sensa.subtitles.parse_srt(srt)
        self.assertEqual(len(parsed), len(cues))
        self.assertEqual(parsed[0].text, cues[0].text)

        ass_path = self.sensa.subtitles.write_ass(cues, self.root / "subs.ass")
        self.assertIn("[Events]", ass_path.read_text(encoding="utf-8"))

        vid = _make_scene_cut_video(self.root / "burn_src.mp4")
        burned = self.sensa.subtitles.burn_in(vid, ass_path, self.root / "burned.mp4")
        bmeta = self.sensa.video.inspect(burned)
        self.assertEqual((bmeta.width, bmeta.height), (160, 120))

    def test_08_enhancement_engine(self) -> None:
        img = self.root / "small.png"
        Image.new("RGB", (64, 48), (120, 80, 40)).save(img)
        up_img = self.sensa.enhancement.upscale(img, self.root / "up.png", scale=2.0)
        with Image.open(up_img) as out_im:
            self.assertEqual(out_im.size, (128, 96))

        vid = _make_scene_cut_video(self.root / "enh_src.mp4")
        up_vid = self.sensa.enhancement.upscale(vid, self.root / "up.mp4", scale=2.0)
        self.assertEqual(self.sensa.video.inspect(up_vid).width, 320)

        interp = self.sensa.enhancement.interpolate_fps(vid, self.root / "fps30.mp4", target_fps=30)
        self.assertGreaterEqual(self.sensa.video.inspect(interp).fps, 29.0)

        den = self.sensa.enhancement.denoise_video(vid, self.root / "den_vid.mp4")
        self.assertTrue(den.is_file())

    def test_09_media_pipeline(self) -> None:
        vid = _make_scene_cut_video(self.root / "pipe_src.mp4")
        fake = _FakeTranscriber("Pipeline subtitle caption")
        srt_out = self.root / "pipeline_out.srt"

        res = (
            self.sensa.pipeline(use_temp_workspace=True)
            .add("inspect", lambda p, ws: (p, self.sensa.video.inspect(p)))
            .add("extract_audio", lambda pair, ws: self.sensa.audio.extract_audio(pair[0], ws / "a.wav"))
            .add("transcribe", lambda wav, ws: self.sensa.audio.transcribe(wav, transcriber=fake))
            .add("cues", lambda tr, ws: self.sensa.subtitles.generate(tr, duration_sec=2.0))
            .add("write_srt", lambda cues, ws: self.sensa.subtitles.write_srt(cues, srt_out))
            .run(vid)
        )
        self.assertTrue(res.ok, res.error)
        self.assertEqual(len(res.steps), 5)
        self.assertTrue(srt_out.is_file())
        self.assertIn("Pipeline subtitle caption", srt_out.read_text(encoding="utf-8"))

        fail_res = (
            self.sensa.pipeline()
            .add("ok", lambda x: x)
            .add("boom", lambda x: 1 / 0)
            .add("never", lambda x: x)
            .run("seed")
        )
        self.assertFalse(fail_res.ok)
        self.assertEqual(len(fail_res.steps), 2)
        self.assertIn("ZeroDivisionError", fail_res.error or "")

    def test_10_harness_capability_provider_attach_run_detach(self) -> None:
        vid = _make_scene_cut_video(self.root / "adapter_src.mp4")
        tool_reg = ToolRegistry()
        cap_engine = build_default_capability_engine(tool_reg, storage_dir=self.root / "cap_store")

        provider, reg = attach_sensa_provider(
            cap_engine.providers,
            tool_registry=tool_reg,
            sensa_config=self.config,
            allow_auto_activate=False,
        )
        self.addCleanup(provider.close)

        self.assertEqual(reg.provider_id, "sensa")
        self.assertIn("media_intelligence", reg.bundle_ids)
        self.assertIsNotNone(cap_engine.catalog.get_bundle("media_intelligence"))
        self.assertIsNotNone(tool_reg.get("sensa_inspect_media"))
        self.assertIsNotNone(tool_reg.get("sensa_subtitles"))

        # Run registered Harness tools directly
        inspect_tool = tool_reg.get("sensa_inspect_media")
        r1 = inspect_tool.execute(media_path=str(vid), kind="video")
        self.assertTrue(r1.success, r1.error)
        self.assertEqual(json.loads(r1.output)["video"]["width"], 160)

        sub_tool = tool_reg.get("sensa_subtitles")
        r2 = sub_tool.execute(
            text="Harness adapter caption check",
            output_path=str(self.root / "harness.srt"),
            fmt="srt",
            duration_sec=1.5,
        )
        self.assertTrue(r2.success, r2.error)
        self.assertTrue((self.root / "harness.srt").is_file())

        # Detach cleanly
        cap_engine.activation.activate("s-media", "media_intelligence")
        self.assertTrue(
            detach_sensa_provider(cap_engine.providers, session_ids=("s-media",))
        )
        self.assertNotIn("media_intelligence", cap_engine.activation.active_capability_ids("s-media"))
        self.assertIsNone(cap_engine.catalog.get_bundle("media_intelligence"))


if __name__ == "__main__":
    unittest.main()
