#!/usr/bin/env python3
"""
ASI Vision Gauntlet — Exp V-New1 (2D-WHT Visual Sieve) + Mode A (YOLOX-S + 2D-WHT)
+ Exp V-New2 (Zero-Training Lexical Subspace Projection) vs mmproj-Qwen3.5 Control.
"""

from __future__ import annotations

import ctypes
import json
import mmap
import resource
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
ASI_DIR = REPO_ROOT / "engine" / "asi"
EXP_DIR = Path(__file__).resolve().parent
GAUNTLET_DIR = EXP_DIR / "gauntlet"

sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(ASI_DIR))

from core.asi_backend import AsiRuntime  # noqa: E402
from sensa.engines.vision import OnnxYoloxDetector  # noqa: E402

ASI_MODEL = Path("/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi")
ASIV_CONTROL = Path("/home/ticket/workspaces/lila/models/mmproj-Qwen3.5-0.8B-heretic-Q8_0.asiv")
YOLOX_MODEL = Path("/home/ticket/workspaces/lila/models/sensa/yolox_s.onnx")
WHT_SO = EXP_DIR / "libwht_visual_sieve.so"

REAL_PHOTOS = [
    Path("/mnt/c/Users/USER/.gemini/antigravity/brain/63b0c7b8-4f0f-4e8e-88b8-0b5ff76cefc0/.user_uploaded/media_1795726387509_23ab20a3.jpg"),
    Path("/mnt/c/Users/USER/.gemini/antigravity/brain/63b0c7b8-4f0f-4e8e-88b8-0b5ff76cefc0/.user_uploaded/media_1795726422285_1755815d.jpg"),
    Path("/mnt/c/Users/USER/.gemini/antigravity/brain/63b0c7b8-4f0f-4e8e-88b8-0b5ff76cefc0/.user_uploaded/media_1795726490159_75afe168.jpg"),
    Path("/mnt/c/Users/USER/.gemini/antigravity/brain/63b0c7b8-4f0f-4e8e-88b8-0b5ff76cefc0/.user_uploaded/media_1795726541548_77b312b9.png"),
]


def _peak_rss_mib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _load_wht_lib():
    lib = ctypes.CDLL(str(WHT_SO))
    lib.wht_sieve_analyze.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.wht_sieve_analyze.restype = ctypes.c_int
    return lib


def run_wht_sieve(lib, rgb: np.ndarray, keep_ratio: float = 0.25) -> Dict[str, Any]:
    h, w, _ = rgb.shape
    bw, bh = w // 16, h // 16
    n_blocks = bw * bh
    energy = np.zeros(n_blocks, dtype=np.float32)
    mask = np.zeros(n_blocks, dtype=np.uint8)
    kept = ctypes.c_int(0)
    total = ctypes.c_int(0)
    roi = (ctypes.c_int * 4)()
    flat = np.ascontiguousarray(rgb, dtype=np.uint8)
    t0 = time.perf_counter()
    rc = lib.wht_sieve_analyze(
        flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        w,
        h,
        ctypes.c_float(keep_ratio),
        energy.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.byref(kept),
        ctypes.byref(total),
        roi,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if rc != 0:
        raise RuntimeError(f"wht_sieve_analyze failed: rc={rc}")
    return {
        "latency_ms": round(dt_ms, 3),
        "kept_blocks": int(kept.value),
        "total_blocks": int(total.value),
        "drop_pct": round(100.0 * (1.0 - kept.value / max(1, total.value)), 2),
        "roi_xyxy": [int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])],
        "mean_energy": round(float(energy.mean()), 2),
        "max_energy": round(float(energy.max()), 2),
    }


def _dequant_q6_k_row(raw_row: bytes, hidden_size: int) -> np.ndarray:
    """Exact GGML Q6_K dequantization for one embedding row (256-elem blocks, 210 B/blk)."""
    n_blocks = hidden_size // 256
    out = np.empty(hidden_size, dtype=np.float32)
    for b in range(n_blocks):
        blk = np.frombuffer(raw_row, dtype=np.uint8, count=210, offset=b * 210)
        ql = blk[:128]
        qh = blk[128:192]
        sc = blk[192:208].view(np.int8).astype(np.float32)
        d = float(np.frombuffer(blk[208:210].tobytes(), dtype=np.float16)[0])
        # Two 128-element halves per 256-element block
        y = out[b * 256 : (b + 1) * 256]
        for half in range(2):
            ql_h = ql[half * 64 : (half + 1) * 64]
            qh_h = qh[half * 32 : (half + 1) * 32]
            sc_h = sc[half * 8 : (half + 1) * 8]
            q1 = ((ql_h[:32] & 0x0F) | (((qh_h >> 0) & 3) << 4)).astype(np.int32) - 32
            q2 = ((ql_h[32:] & 0x0F) | (((qh_h >> 2) & 3) << 4)).astype(np.int32) - 32
            q3 = ((ql_h[:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.int32) - 32
            q4 = ((ql_h[32:] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.int32) - 32
            for l in range(32):
                is_idx = l // 16
                base = half * 128 + l
                y[base + 0] = d * sc_h[is_idx + 0] * q1[l]
                y[base + 32] = d * sc_h[is_idx + 2] * q2[l]
                y[base + 64] = d * sc_h[is_idx + 4] * q3[l]
                y[base + 96] = d * sc_h[is_idx + 6] * q4[l]
    return out


class AsiTokenEmbdReader:
    """Zero-training reader of frozen `token_embd.weight` rows from `.asi`."""

    def __init__(self, asi_path: Path) -> None:
        self._f = asi_path.open("rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        _, _, _, _, n_sec, _, _, tbl_off, _ = struct.unpack_from("<IIIIIIQQ24s", self._mm, 0)
        secs = [struct.unpack_from("<IIQQQ", self._mm, tbl_off + i * 32) for i in range(n_sec)]
        woff = [s[2] for s in secs if s[0] == 2][0]
        nt, _, doff = struct.unpack_from("<IIQ", self._mm, woff)
        wdata_off = woff + doff
        for i in range(nt):
            ent = struct.unpack_from("<40sIIQQQQ", self._mm, woff + 16 + i * 80)
            name = ent[0].split(b"\0", 1)[0].decode("utf-8", errors="ignore")
            if name == "token_embd.weight":
                self.qtype = ent[1]
                self.hidden_size = ent[3]
                self.vocab_size = ent[4]
                self.blob_off = wdata_off + ent[5]
                self.row_bytes = ent[6] // self.vocab_size
                break
        else:
            raise RuntimeError("token_embd.weight not found")
        # Measure typical token embedding L2 norm on common words
        norms = [float(np.linalg.norm(self.get_row(tid))) for tid in range(100, 120)]
        self.target_norm = float(np.mean(norms))

    def get_row(self, token_id: int) -> np.ndarray:
        off = self.blob_off + int(token_id) * self.row_bytes
        raw = self._mm[off : off + self.row_bytes]
        if self.qtype == 14:
            return _dequant_q6_k_row(raw, self.hidden_size)
        if self.qtype == 0:
            return np.frombuffer(raw, dtype=np.float32).copy()
        raise ValueError(f"Unsupported token_embd qtype={self.qtype}")

    def phrase_embedding(self, tokenizer: Any, words_with_weights: List[Tuple[str, float]]) -> np.ndarray:
        vec = np.zeros(self.hidden_size, dtype=np.float32)
        total_w = 0.0
        for word, w in words_with_weights:
            ids = tokenizer.encode(word, allow_special=())
            if not ids:
                continue
            sub = np.mean([self.get_row(tid) for tid in ids], axis=0)
            vec += float(w) * sub
            total_w += float(w)
        n = float(np.linalg.norm(vec))
        if n > 1e-8:
            vec *= self.target_norm / n
        return vec

    def close(self) -> None:
        self._mm.close()
        self._f.close()


def _build_synthetic_gauntlet() -> List[Dict[str, Any]]:
    GAUNTLET_DIR.mkdir(parents=True, exist_ok=True)
    items: List[Dict[str, Any]] = []

    # 3 Counting & Spatial Layout images (448x448)
    s1 = GAUNTLET_DIR / "count_3_circles.png"
    im = Image.new("RGB", (448, 448), (242, 244, 248))
    dr = ImageDraw.Draw(im)
    dr.ellipse([36, 174, 116, 254], fill=(220, 45, 45))
    dr.ellipse([184, 174, 264, 254], fill=(220, 45, 45))
    dr.ellipse([332, 174, 412, 254], fill=(220, 45, 45))
    im.save(s1)
    items.append({"name": "count_3_circles", "cat": "counting", "path": s1, "prompt": "How many red circles are in this image? Reply briefly."})

    s2 = GAUNTLET_DIR / "spatial_left_right.png"
    im = Image.new("RGB", (448, 448), (245, 245, 245))
    dr = ImageDraw.Draw(im)
    dr.rectangle([40, 140, 180, 300], fill=(35, 95, 230))
    dr.ellipse([270, 140, 410, 300], fill=(40, 185, 85))
    im.save(s2)
    items.append({"name": "spatial_left_right", "cat": "spatial", "path": s2, "prompt": "What shape and color is on the left vs on the right? Reply briefly."})

    s3 = GAUNTLET_DIR / "count_5_bars.png"
    im = Image.new("RGB", (448, 448), (20, 24, 34))
    dr = ImageDraw.Draw(im)
    for k in range(5):
        x0 = 44 + k * 76
        dr.rectangle([x0, 90, x0 + 44, 360], fill=(255, 184, 70))
    im.save(s3)
    items.append({"name": "count_5_bars", "cat": "counting", "path": s3, "prompt": "How many vertical yellow/orange bars are shown? Reply with the count."})

    # 3 Sparse 1024x1024 high-res tiny-detail images for V-New1 2D-WHT test
    sp1 = GAUNTLET_DIR / "sparse_top_right.png"
    im = Image.new("RGB", (1024, 1024), (240, 242, 246))
    dr = ImageDraw.Draw(im)
    gt1 = [780, 70, 960, 210]
    dr.rectangle(gt1, fill=(25, 40, 90), outline=(255, 180, 40), width=6)
    dr.text((805, 125), "CODE 749", fill=(255, 255, 255))
    im.save(sp1)
    items.append({"name": "sparse_top_right", "cat": "sparse_1024", "path": sp1, "gt_box": gt1, "prompt": "What text or box is in the corner? Reply briefly."})

    sp2 = GAUNTLET_DIR / "sparse_bottom_left.png"
    im = Image.new("RGB", (1024, 1024), (16, 20, 28))
    dr = ImageDraw.Draw(im)
    gt2 = [64, 790, 256, 940]
    dr.ellipse(gt2, fill=(220, 60, 90), outline=(255, 255, 255), width=5)
    dr.rectangle([120, 845, 200, 885], fill=(255, 230, 80))
    im.save(sp2)
    items.append({"name": "sparse_bottom_left", "cat": "sparse_1024", "path": sp2, "gt_box": gt2, "prompt": "Describe the colored target and where it is located."})

    sp3 = GAUNTLET_DIR / "sparse_center_badge.png"
    im = Image.new("RGB", (1024, 1024), (235, 238, 242))
    dr = ImageDraw.Draw(im)
    gt3 = [430, 430, 594, 594]
    dr.rectangle(gt3, fill=(30, 150, 110), outline=(10, 40, 30), width=5)
    dr.text((465, 500), "LILA OK", fill=(255, 255, 255))
    im.save(sp3)
    items.append({"name": "sparse_center_badge", "cat": "sparse_1024", "path": sp3, "gt_box": gt3, "prompt": "What badge is in the image and what does it say?"})

    return items


def _dominant_color_name(rgb: np.ndarray) -> str:
    mean_rgb = rgb.reshape(-1, 3).mean(axis=0)
    r, g, b = float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])
    if max(r, g, b) < 55:
        return "dark black"
    if min(r, g, b) > 205:
        return "bright white"
    if r > g + 45 and r > b + 45:
        return "red"
    if g > r + 35 and g > b + 35:
        return "green"
    if b > r + 35 and b > g + 35:
        return "blue"
    if r > 170 and g > 130 and b < 110:
        return "yellow orange"
    return "neutral gray"


def _pos_tag(cx: float, cy: float) -> str:
    h = "left" if cx < 0.35 else ("right" if cx > 0.65 else "center")
    v = "top" if cy < 0.35 else ("bottom" if cy > 0.65 else "middle")
    return f"{v} {h}"


def _box_recall(gt: List[int], roi: List[int]) -> float:
    ix1, iy1 = max(gt[0], roi[0]), max(gt[1], roi[1])
    ix2, iy2 = min(gt[2], roi[2]), min(gt[3], roi[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area = max(1, (gt[2] - gt[0]) * (gt[3] - gt[1]))
    return round(100.0 * inter / area, 2)


def main() -> int:
    wht_lib = _load_wht_lib()
    synth_items = _build_synthetic_gauntlet()
    real_items = [
        {"name": p.stem, "cat": "real_photo", "path": p, "prompt": "Describe what is in this photo in 1-2 short sentences."}
        for p in REAL_PHOTOS
        if p.is_file()
    ]
    all_items = real_items + synth_items

    # 1. Pure C11 2D-WHT Visual Sieve benchmark (V-New1)
    v_new1_results = []
    for item in all_items:
        im = Image.open(item["path"]).convert("RGB")
        rgb = np.asarray(im, dtype=np.uint8)
        res = run_wht_sieve(wht_lib, rgb, keep_ratio=0.25)
        res["name"] = item["name"]
        res["size"] = [im.width, im.height]
        if "gt_box" in item:
            res["gt_box"] = item["gt_box"]
            res["gt_recall_pct"] = _box_recall(item["gt_box"], res["roi_xyxy"])
        v_new1_results.append(res)

    # 2. Control Baseline: mmproj-Qwen3.5 full-frame vs V-New1 cropped ROI speed on sparse_1024
    ctrl_cache_path = EXP_DIR / "control_cache.json"
    if ctrl_cache_path.is_file():
        cached = json.loads(ctrl_cache_path.read_text(encoding="utf-8"))
        control_outputs = cached["control_outputs"]
        sparse_speedup = cached["sparse_speedup"]
        ctrl_rss_mib = cached["ctrl_rss_mib"]
    else:
        rt_ctrl = AsiRuntime(str(ASI_MODEL), n_ctx=2048, n_threads=2)
        rt_ctrl.attach_vision(ASIV_CONTROL)

        control_outputs = []
        sparse_speedup = []
        for item in all_items:
            im = Image.open(item["path"]).convert("RGB")
            rgb = np.asarray(im, dtype=np.uint8)
            t0 = time.perf_counter()
            out = rt_ctrl.create_multimodal_completion(
                item["prompt"],
                [rgb],
                max_tokens=40,
                temperature=0.0,
                n_threads=2,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            control_outputs.append(
                {
                    "name": item["name"],
                    "cat": item["cat"],
                    "latency_ms": round(dt_ms, 1),
                    "text": out["text"],
                }
            )
            if item["cat"] == "sparse_1024" and len(sparse_speedup) == 0:
                wht_info = [x for x in v_new1_results if x["name"] == item["name"]][0]
                x1, y1, x2, y2 = wht_info["roi_xyxy"]
                crop = np.ascontiguousarray(rgb[y1:y2, x1:x2])
                t1 = time.perf_counter()
                enc_full = rt_ctrl.encode_image(rgb, max_pixels=1024 * 1024, n_threads=2)
                full_enc_ms = (time.perf_counter() - t1) * 1000.0
                t2 = time.perf_counter()
                enc_crop = rt_ctrl.encode_image(crop, max_pixels=1024 * 1024, n_threads=2)
                crop_enc_ms = (time.perf_counter() - t2) * 1000.0
                sparse_speedup.append(
                    {
                        "name": item["name"],
                        "wht_ms": wht_info["latency_ms"],
                        "drop_pct": wht_info["drop_pct"],
                        "gt_recall_pct": wht_info.get("gt_recall_pct"),
                        "full_encode_ms": round(full_enc_ms, 1),
                        "crop_encode_ms": round(crop_enc_ms, 1),
                        "total_with_wht_ms": round(wht_info["latency_ms"] + crop_enc_ms, 1),
                        "speedup_x": round(full_enc_ms / max(0.1, wht_info["latency_ms"] + crop_enc_ms), 2),
                        "full_tokens": int(enc_full.n_tokens),
                        "crop_tokens": int(enc_crop.n_tokens),
                    }
                )

        ctrl_rss_mib = _peak_rss_mib()
        rt_ctrl.close()
        ctrl_cache_path.write_text(
            json.dumps(
                {
                    "control_outputs": control_outputs,
                    "sparse_speedup": sparse_speedup,
                    "ctrl_rss_mib": ctrl_rss_mib,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # 3. Mode A (Pure CNN YOLOX-S + 2D-WHT on BLIND .asi, zero mmproj) & Exp V-New2 (Sieve Retina)
    rt_blind = AsiRuntime(str(ASI_MODEL), n_ctx=2048, n_threads=2)  # NO attach_vision! 100% blind!
    yolox = OnnxYoloxDetector(YOLOX_MODEL, max_threads=2)
    yolox.load()
    embd_reader = AsiTokenEmbdReader(ASI_MODEL)

    mode_a_outputs = []
    v_new2_outputs = []

    for item in all_items:
        im = Image.open(item["path"]).convert("RGB")
        rgb = np.asarray(im, dtype=np.uint8)

        # Shared pure-math + pure-CNN perception (zero mmproj!)
        t_vis0 = time.perf_counter()
        wht_info = run_wht_sieve(wht_lib, rgb, keep_ratio=0.25)
        dets = yolox.detect_rgb(im, conf_threshold=0.25, max_regions=10)
        x1, y1, x2, y2 = wht_info["roi_xyxy"]
        roi_rgb = rgb[y1:y2, x1:x2]
        roi_color = _dominant_color_name(roi_rgb) if roi_rgb.size > 0 else "neutral"
        bg_color = _dominant_color_name(rgb)
        roi_pos = _pos_tag(((x1 + x2) * 0.5) / im.width, ((y1 + y2) * 0.5) / im.height)
        vis_ms = (time.perf_counter() - t_vis0) * 1000.0

        # Mode A: structured visual evidence string -> blind .asi
        det_strs = []
        for d in dets:
            cx = (d.bbox.x1 + d.bbox.x2) * 0.5 / im.width
            cy = (d.bbox.y1 + d.bbox.y2) * 0.5 / im.height
            crop_d = rgb[max(0, d.bbox.y1):min(im.height, d.bbox.y2), max(0, d.bbox.x1):min(im.width, d.bbox.x2)]
            c_name = _dominant_color_name(crop_d) if crop_d.size > 0 else roi_color
            det_strs.append(f"{d.label} (conf={d.confidence:.2f}, color={c_name}, pos={_pos_tag(cx, cy)}, box=[{d.bbox.x1},{d.bbox.y1},{d.bbox.x2},{d.bbox.y2}])")

        evidence_text = (
            f"[Visual Evidence — Non-Transformer YOLOX-S + 2D-WHT]\n"
            f"Image size: {im.width}x{im.height}, background tone: {bg_color}\n"
            f"2D-WHT salient region: box={wht_info['roi_xyxy']} ({roi_pos}, dominant_color={roi_color}, dropped_bg={wht_info['drop_pct']}%)\n"
            f"Detected objects ({len(det_strs)}): " + ("; ".join(det_strs) if det_strs else "none above 0.25 conf")
        )
        t_ma = time.perf_counter()
        ma_res = rt_blind.create_chat_completion(
            [{"role": "user", "content": f"{evidence_text}\n\nQuestion: {item['prompt']}"}],
            max_tokens=40,
            temperature=0.0,
        )
        ma_text = ma_res.get("text") if isinstance(ma_res, dict) and "text" in ma_res else ma_res["choices"][0]["message"]["content"]
        ma_ms = vis_ms + (time.perf_counter() - t_ma) * 1000.0
        mode_a_outputs.append(
            {
                "name": item["name"],
                "cat": item["cat"],
                "vis_ms": round(vis_ms, 1),
                "total_ms": round(ma_ms, 1),
                "n_detections": len(dets),
                "labels": [d.label for d in dets],
                "text": str(ma_text).strip(),
            }
        )

        # Exp V-New2: Sieve Retina zero-training lexical subspace vector injection (NO text labels in prompt!)
        concept_vecs: List[np.ndarray] = []
        concept_vecs.append(embd_reader.phrase_embedding(rt_blind.tokenizer, [(bg_color, 0.7), ("background", 0.3)]))
        concept_vecs.append(embd_reader.phrase_embedding(rt_blind.tokenizer, [(roi_color, 0.55), (roi_pos, 0.35), ("object", 0.1)]))
        for d in dets[:6]:
            cx = (d.bbox.x1 + d.bbox.x2) * 0.5 / im.width
            cy = (d.bbox.y1 + d.bbox.y2) * 0.5 / im.height
            crop_d = rgb[max(0, d.bbox.y1):min(im.height, d.bbox.y2), max(0, d.bbox.x1):min(im.width, d.bbox.x2)]
            c_name = _dominant_color_name(crop_d) if crop_d.size > 0 else roi_color
            concept_vecs.append(
                embd_reader.phrase_embedding(
                    rt_blind.tokenizer,
                    [(d.label, 0.65), (c_name, 0.2), (_pos_tag(cx, cy), 0.15)],
                )
            )
        embd_mat = np.stack(concept_vecs, axis=0).astype(np.float32)
        t_v2 = time.perf_counter()
        v2_res = rt_blind.create_embd_completion(
            f"Based only on the visual signal above: {item['prompt']}",
            embd_mat,
            max_tokens=40,
            temperature=0.0,
        )
        v2_ms = vis_ms + (time.perf_counter() - t_v2) * 1000.0
        v_new2_outputs.append(
            {
                "name": item["name"],
                "cat": item["cat"],
                "vis_ms": round(vis_ms, 1),
                "total_ms": round(v2_ms, 1),
                "n_embd_tokens": int(embd_mat.shape[0]),
                "text": v2_res["text"],
            }
        )

    blind_rss_mib = _peak_rss_mib()
    embd_reader.close()
    yolox.unload()
    rt_blind.close()

    report = {
        "v_new1_wht": v_new1_results,
        "v_new1_sparse_speedup": sparse_speedup,
        "control_mmproj": control_outputs,
        "mode_a_yolox_wht": mode_a_outputs,
        "exp_v_new2_sieve_retina": v_new2_outputs,
        "peak_rss_mib": {"control_with_mmproj": ctrl_rss_mib, "blind_plus_yolox_wht": blind_rss_mib},
    }
    (EXP_DIR / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Write concise human-readable RESULTS.md
    lines = [
        "# ASI Vision Gauntlet — Batch 1 Results",
        "",
        f"- **Control (`mmproj-Qwen3.5`) Peak RSS:** `{ctrl_rss_mib} MiB`",
        f"- **Blind `.asi` + YOLOX-S + 2D-WHT Peak RSS:** `{blind_rss_mib} MiB`",
        "",
        "## Exp V-New1: Pure C11 2D-WHT Visual Sieve (`keep_ratio=0.25`)",
        "| Image | Size | WHT Time (ms) | Bg Dropped | GT Recall | Full Encode (ms) | Crop Encode (ms) | Total Speedup |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sp in sparse_speedup:
        lines.append(
            f"| {sp['name']} | 1024x1024 | {sp['wht_ms']} | {sp['drop_pct']}% | {sp['gt_recall_pct']}% | {sp['full_encode_ms']} ({sp['full_tokens']} tok) | {sp['crop_encode_ms']} ({sp['crop_tokens']} tok) | **{sp['speedup_x']}x** |"
        )
    lines.extend(["", "## Control vs Mode A vs Exp V-New2 (10-Image Gauntlet)", "| Image | Control (`mmproj`) | Mode A (YOLOX+WHT -> Blind `.asi`) | Exp V-New2 (Lexical Embds -> Blind `.asi`) |", "|---|---|---|---|"])
    for c, a, v2 in zip(control_outputs, mode_a_outputs, v_new2_outputs):
        lines.append(
            f"| **{c['name']}** | `{c['latency_ms']} ms`: {c['text'].replace(chr(10), ' ')[:120]} | `{a['total_ms']} ms`: {a['text'].replace(chr(10), ' ')[:120]} | `{v2['total_ms']} ms`: {v2['text'].replace(chr(10), ' ')[:120]} |"
        )
    (EXP_DIR / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[GAUNTLET DONE] Saved results.json and RESULTS.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
