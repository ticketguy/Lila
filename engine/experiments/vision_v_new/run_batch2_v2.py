#!/usr/bin/env python3
"""
ASI Vision Gauntlet Batch 2 v2 (Hard Real + Synthetic Benchmark):
  - Control: mmproj-Qwen3.5-0.8B-heretic-Q8_0.asiv (full-frame)
  - Mode 4A: Auto-Fovea Split-Brain (2D-WHT + PP-OCRv4 mobile + YOLOX-S + C11 Geometry -> Blind .asi)
  - Mode 4B: Interactive Saccade via strict JSON zoom_inspect tool on sparse_1024 -> Blind .asi
"""

from __future__ import annotations

import ctypes
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
ASI_DIR = REPO_ROOT / "engine" / "asi"
EXP_DIR = Path(__file__).resolve().parent
GAUNTLET_DIR = EXP_DIR / "gauntlet"
ARTIFACT_DIR = Path("/mnt/c/Users/USER/.gemini/antigravity/brain/63b0c7b8-4f0f-4e8e-88b8-0b5ff76cefc0")

sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(ASI_DIR))

from core.asi_backend import AsiRuntime, IncrementalBpeUtf8Decoder  # noqa: E402
from sensa.engines.vision import OnnxYoloxDetector  # noqa: E402

ASI_MODEL = Path("/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi")
ASIV_CONTROL = Path("/home/ticket/workspaces/lila/models/mmproj-Qwen3.5-0.8B-heretic-Q8_0.asiv")
YOLOX_MODEL = Path("/home/ticket/workspaces/lila/models/sensa/yolox_s.onnx")
WHT_SO = EXP_DIR / "libwht_visual_sieve.so"
GEOM_OCR_SO = EXP_DIR / "libwht_geometry_ocr.so"

SHAPE_NAMES = {
    1: "circle",
    2: "square",
    3: "vertical bar",
    4: "horizontal bar",
    5: "rectangle",
    6: "region",
}


class GeomObject(ctypes.Structure):
    _fields_ = [
        ("x1", ctypes.c_int32),
        ("y1", ctypes.c_int32),
        ("x2", ctypes.c_int32),
        ("y2", ctypes.c_int32),
        ("area", ctypes.c_int32),
        ("fill_ratio", ctypes.c_float),
        ("aspect", ctypes.c_float),
        ("r", ctypes.c_uint8),
        ("g", ctypes.c_uint8),
        ("b", ctypes.c_uint8),
        ("shape_id", ctypes.c_int32),
        ("is_nested", ctypes.c_int32),
    ]


def _peak_rss_mib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _color_name(r: float, g: float, b: float) -> str:
    if max(r, g, b) < 55:
        return "black"
    if min(r, g, b) > 205:
        return "white"
    if r > g + 45 and r > b + 45:
        return "red"
    if g > r + 35 and g > b + 35:
        return "green"
    if b > r + 35 and b > g + 35:
        return "blue"
    if r > 170 and g > 130 and b < 110:
        return "yellow-orange"
    return "gray"


def _pos_tag(cx: float, cy: float) -> str:
    h = "left" if cx < 0.35 else ("right" if cx > 0.65 else "center")
    v = "top" if cy < 0.35 else ("bottom" if cy > 0.65 else "middle")
    return f"{v}-{h}"


def _blind_complete(rt: AsiRuntime, prompt: str, *, max_tokens: int = 48, temperature: float = 0.0) -> str:
    """Apples-to-apples ChatML completion matching create_multimodal_completion (<think> skipped)."""
    with rt._lock:
        im_end = rt.tokenizer.vocab.get("<|im_end|>")
        eot = rt.tokenizer.vocab.get("<|endoftext|>", rt.tokenizer.eos_token_id)
        rt._lib.lila_asi_session_reset(rt._session)
        rt._session_token_ids = []
        full_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ids = rt.tokenizer.encode(
            full_prompt,
            allow_special=("<|im_start|>", "<|im_end|>", "<think>", "</think>"),
        )
        arr = (ctypes.c_int32 * len(ids))(*ids)
        if rt._lib.lila_asi_eval_batch(rt._session, arr, len(ids), 0, rt._logits) != 0:
            raise RuntimeError("lila_asi_eval_batch failed")
        kv_pos = len(ids)
        inc_dec = IncrementalBpeUtf8Decoder(rt.tokenizer)
        chunks: List[str] = []
        for _ in range(max_tokens):
            nxt = int(
                rt._lib.lila_asi_sample(
                    rt._logits, rt._cfg.vocab_size, float(temperature), 20, 0.95, ctypes.byref(rt._rng)
                )
            )
            if nxt < 0 or nxt == eot or (im_end is not None and nxt == im_end):
                break
            chunks.append(inc_dec.decode_token(nxt, final=False))
            if rt._lib.lila_asi_eval_token(rt._session, nxt, kv_pos, rt._logits) != 0:
                break
            kv_pos += 1
        chunks.append(inc_dec.flush())
        return "".join(chunks).strip()


def _build_16_items() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    up = ARTIFACT_DIR / ".user_uploaded"
    cached_items = [
        {"name": "media_1795726387509_23ab20a3", "cat": "real_noncoco", "path": up / "media_1795726387509_23ab20a3.jpg", "prompt": "Describe what is in this photo in 1-2 short sentences."},
        {"name": "media_1795726422285_1755815d", "cat": "real_cluttered", "path": up / "media_1795726422285_1755815d.jpg", "prompt": "Describe what is in this photo in 1-2 short sentences."},
        {"name": "media_1795726490159_75afe168", "cat": "real_cluttered", "path": up / "media_1795726490159_75afe168.jpg", "prompt": "Describe what is in this photo in 1-2 short sentences."},
        {"name": "media_1795726541548_77b312b9", "cat": "real_noncoco", "path": up / "media_1795726541548_77b312b9.png", "prompt": "Describe what is in this photo in 1-2 short sentences."},
        {"name": "count_3_circles", "cat": "counting", "path": GAUNTLET_DIR / "count_3_circles.png", "prompt": "How many red circles are in this image? Reply briefly.", "check": ["3"]},
        {"name": "spatial_left_right", "cat": "spatial", "path": GAUNTLET_DIR / "spatial_left_right.png", "prompt": "What shape and color is on the left vs on the right? Reply briefly.", "check": ["square", "circle", "blue", "green"]},
        {"name": "count_5_bars", "cat": "counting", "path": GAUNTLET_DIR / "count_5_bars.png", "prompt": "How many vertical yellow/orange bars are shown? Reply with the count.", "check": ["5"]},
        {"name": "sparse_top_right", "cat": "sparse_1024", "path": GAUNTLET_DIR / "sparse_top_right.png", "prompt": "What text or box is in the corner? Reply briefly.", "check": ["749"]},
        {"name": "sparse_bottom_left", "cat": "sparse_1024", "path": GAUNTLET_DIR / "sparse_bottom_left.png", "prompt": "Describe the colored target and where it is located.", "check": ["red", "yellow", "bottom"]},
        {"name": "sparse_center_badge", "cat": "sparse_1024", "path": GAUNTLET_DIR / "sparse_center_badge.png", "prompt": "What badge is in the image and what does it say?", "check": ["lila", "ok"]},
        {"name": "ui_receipt", "cat": "ui_ocr_1024", "path": GAUNTLET_DIR / "ui_receipt.png", "prompt": "What total amount is shown on the receipt? Reply briefly.", "check": ["48.50"]},
        {"name": "ui_status_panel", "cat": "ui_ocr_1024", "path": GAUNTLET_DIR / "ui_status_panel.png", "prompt": "What CPU value and status does the panel show? Reply briefly.", "check": ["92", "ok"]},
        {"name": "ui_invoice_code", "cat": "ui_ocr_1024", "path": GAUNTLET_DIR / "ui_invoice_code.png", "prompt": "What ID code is shown in the box? Reply briefly.", "check": ["83921"]},
    ]
    new_3_real = [
        {"name": "media_1795726527439_d6b8879f", "cat": "real_cluttered", "path": up / "media_1795726527439_d6b8879f.jpg", "prompt": "Describe the main objects and their positions in 1-2 short sentences."},
        {"name": "phase3_proof_tracking_comparison", "cat": "real_ui_ocr", "path": ARTIFACT_DIR / "phase3_proof_tracking_comparison.png", "prompt": "What title or metric text is visible in this benchmark chart? Quote exact words/numbers.", "check": ["sensa"]},
        {"name": "accept_proof_unseen_images", "cat": "real_ui_ocr", "path": ARTIFACT_DIR / "accept_proof_unseen_images.png", "prompt": "What header text or labels are visible in this screenshot? Quote exact words.", "check": ["sensa"]},
    ]
    return cached_items, new_3_real


def _score(text: str, checks: Optional[List[str]]) -> Optional[bool]:
    if not checks:
        return None
    low = text.lower()
    return all(c in low for c in checks)


def _run_ppocr(ocr: RapidOCR, rgb: np.ndarray, offset_x: int = 0, offset_y: int = 0, min_score: float = 0.60) -> List[Dict[str, Any]]:
    res, _ = ocr(rgb)
    out: List[Dict[str, Any]] = []
    if not res:
        return out
    for box, txt, conf in res:
        if float(conf) < min_score or not str(txt).strip():
            continue
        xs = [int(p[0]) + offset_x for p in box]
        ys = [int(p[1]) + offset_y for p in box]
        out.append({"text": str(txt).strip(), "conf": round(float(conf), 3), "box": [min(xs), min(ys), max(xs), max(ys)]})
    return out


def main() -> int:
    wht_lib = ctypes.CDLL(str(WHT_SO))
    wht_lib.wht_sieve_analyze.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    wht_lib.wht_sieve_analyze.restype = ctypes.c_int

    geom_lib = ctypes.CDLL(str(GEOM_OCR_SO))
    geom_lib.geom_analyze_rgb.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(GeomObject), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ]
    geom_lib.geom_analyze_rgb.restype = ctypes.c_int

    cached_13, new_3_real = _build_16_items()
    all_16 = cached_13 + new_3_real

    # 1. Control (reuse results_batch2.json for existing 13 + run Control on 3 new real screenshots/photos)
    prev_b2 = json.loads((EXP_DIR / "results_batch2.json").read_text(encoding="utf-8"))
    ctrl_by_name: Dict[str, Any] = {r["name"]: r["control"] for r in prev_b2["items"]}

    rt_ctrl = AsiRuntime(str(ASI_MODEL), n_ctx=2048, n_threads=2)
    rt_ctrl.attach_vision(ASIV_CONTROL)
    for item in new_3_real:
        rgb = np.asarray(Image.open(item["path"]).convert("RGB"), dtype=np.uint8)
        t0 = time.perf_counter()
        out = rt_ctrl.create_multimodal_completion(item["prompt"], [rgb], max_tokens=48, temperature=0.0, n_threads=2)
        ctrl_by_name[item["name"]] = {
            "name": item["name"],
            "cat": item["cat"],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "text": out["text"],
        }
    ctrl_rss = _peak_rss_mib()
    rt_ctrl.close()

    # 2. Mode 4A (Auto-Fovea: 2D-WHT + PP-OCRv4 + YOLOX-S + C11 Geometry -> Blind .asi) + Mode 4B (Interactive Saccade)
    rt_blind = AsiRuntime(str(ASI_MODEL), n_ctx=2048, n_threads=2)
    yolox = OnnxYoloxDetector(YOLOX_MODEL, max_threads=2)
    yolox.load()
    ocr = RapidOCR()

    mode4a_by_name: Dict[str, Any] = {}
    mode4b_results: List[Dict[str, Any]] = []

    for item in all_16:
        im = Image.open(item["path"]).convert("RGB")
        rgb = np.ascontiguousarray(im, dtype=np.uint8)
        h, w, _ = rgb.shape
        bw, bh = w // 16, h // 16

        t_vis = time.perf_counter()
        en = np.zeros(bw * bh, dtype=np.float32)
        mk = np.zeros(bw * bh, dtype=np.uint8)
        kept, tot = ctypes.c_int(0), ctypes.c_int(0)
        roi = (ctypes.c_int * 4)()
        t_w0 = time.perf_counter()
        wht_lib.wht_sieve_analyze(
            rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), w, h, ctypes.c_float(0.25),
            en.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), mk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(kept), ctypes.byref(tot), roi,
        )
        wht_ms = (time.perf_counter() - t_w0) * 1000.0
        drop_pct = round(100.0 * (1.0 - kept.value / max(1, tot.value)), 1)
        roi_box = [int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])]

        # Run PP-OCRv4 on full-res 2D-WHT ROI (or full frame if ROI covers >70% of image)
        roi_area = max(1, (roi_box[2] - roi_box[0]) * (roi_box[3] - roi_box[1]))
        t_ocr0 = time.perf_counter()
        if roi_area < 0.70 * w * h:
            crop = np.ascontiguousarray(rgb[roi_box[1]:roi_box[3], roi_box[0]:roi_box[2]])
            ocr_hits = _run_ppocr(ocr, crop, offset_x=roi_box[0], offset_y=roi_box[1])
        else:
            ocr_hits = _run_ppocr(ocr, rgb, offset_x=0, offset_y=0)
        ocr_ms = (time.perf_counter() - t_ocr0) * 1000.0

        # YOLOX-S pure CNN object detector
        t_yx0 = time.perf_counter()
        dets = yolox.detect_rgb(im, conf_threshold=0.25, max_regions=12)
        yolox_ms = (time.perf_counter() - t_yx0) * 1000.0

        # Pure-C11 Geometry + nested objects (used cleanly when not cluttered real photo)
        t_gm0 = time.perf_counter()
        objs = (GeomObject * 32)()
        n_objs = ctypes.c_int(0)
        geom_lib.geom_analyze_rgb(
            rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), w, h, objs, 32, ctypes.byref(n_objs)
        )
        geom_ms = (time.perf_counter() - t_gm0) * 1000.0
        vis_ms = (time.perf_counter() - t_vis) * 1000.0

        # Build clean, non-noisy Evidence Packet
        packet_lines = [f"[Visual Evidence — 2D-WHT + PP-OCRv4 + YOLOX-S + C11 Geometry]"]
        packet_lines.append(f"2D-WHT high-detail ROI: box={roi_box} ({_pos_tag(((roi_box[0]+roi_box[2])*0.5)/w, ((roi_box[1]+roi_box[3])*0.5)/h)}, bg_dropped={drop_pct}%)")

        if ocr_hits:
            txt_parts = [f"[TEXT: \"{h['text']}\" @ box={h['box']} conf={h['conf']}]" for h in ocr_hits[:10]]
            packet_lines.append("Verified OCR text: " + "; ".join(txt_parts))

        if dets:
            coco_counts: Dict[str, int] = {}
            det_parts = []
            for d in dets:
                coco_counts[d.label] = coco_counts.get(d.label, 0) + 1
                cx = (d.bbox.x1 + d.bbox.x2) * 0.5 / w
                cy = (d.bbox.y1 + d.bbox.y2) * 0.5 / h
                det_parts.append(f"{d.label} ({_pos_tag(cx, cy)}, conf={d.confidence:.2f})")
            packet_lines.append(f"COCO object counts: {coco_counts}")
            packet_lines.append("Detected objects: " + "; ".join(det_parts))

        if n_objs.value > 0 and n_objs.value <= 8 and len(dets) <= 1:
            shape_counts: Dict[str, int] = {}
            geom_parts = []
            for i in range(n_objs.value):
                o = objs[i]
                sname = SHAPE_NAMES.get(o.shape_id, "region")
                cname = _color_name(o.r, o.g, o.b)
                if o.is_nested == 0:
                    key = f"{cname} {sname}"
                    shape_counts[key] = shape_counts.get(key, 0) + 1
                cx = (o.x1 + o.x2) * 0.5 / w
                cy = (o.y1 + o.y2) * 0.5 / h
                loc = "nested inside parent" if o.is_nested else _pos_tag(cx, cy)
                geom_parts.append(f"{cname} {sname} ({loc}, box=[{o.x1},{o.y1},{o.x2},{o.y2}])")
            packet_lines.append(f"Verified shape counts: {shape_counts}")
            packet_lines.append("Geometry details: " + "; ".join(geom_parts))

        if not ocr_hits and not dets and (n_objs.value == 0 or n_objs.value > 8):
            packet_lines.append("Scene note: complex/natural texture with no COCO objects or clear text.")

        prompt_4a = "\n".join(packet_lines) + f"\n\nAnswer concisely using only the facts above. Question: {item['prompt']}"
        t_llm0 = time.perf_counter()
        ans_4a = _blind_complete(rt_blind, prompt_4a, max_tokens=48)
        total_ms = vis_ms + (time.perf_counter() - t_llm0) * 1000.0

        mode4a_by_name[item["name"]] = {
            "wht_ms": round(wht_ms, 2),
            "ocr_ms": round(ocr_ms, 1),
            "yolox_ms": round(yolox_ms, 1),
            "geom_ms": round(geom_ms, 1),
            "vis_ms": round(vis_ms, 1),
            "total_ms": round(total_ms, 1),
            "ocr_texts": [h["text"] for h in ocr_hits[:6]],
            "yolox_labels": [d.label for d in dets],
            "text": ans_4a,
        }

        # Mode 4B (Interactive Saccade): run on the 3 sparse_1024 items
        if item["cat"] == "sparse_1024":
            t4b = time.perf_counter()
            turn1_prompt = (
                f"Coarse overview: Image {w}x{h}. 2D-WHT detected [UNREAD_DETAIL_REGION box={roi_box} pos={_pos_tag(((roi_box[0]+roi_box[2])*0.5)/w, ((roi_box[1]+roi_box[3])*0.5)/h)}].\n"
                f"Question: {item['prompt']}\n"
                f"Reply ONLY with valid JSON calling zoom_inspect on that box, e.g. "
                f"{{\"tool\":\"zoom_inspect\",\"box\":{roi_box},\"mode\":\"ocr\"}}"
            )
            t1_raw = _blind_complete(rt_blind, turn1_prompt, max_tokens=48)
            json_valid = False
            req_box = roi_box
            try:
                start_j = t1_raw.find("{")
                end_j = t1_raw.rfind("}")
                if start_j >= 0 and end_j > start_j:
                    parsed = json.loads(t1_raw[start_j : end_j + 1])
                    if parsed.get("tool") == "zoom_inspect" and isinstance(parsed.get("box"), list) and len(parsed["box"]) == 4:
                        req_box = [max(0, min(w, int(parsed["box"][0]))), max(0, min(h, int(parsed["box"][1]))),
                                   max(0, min(w, int(parsed["box"][2]))), max(0, min(h, int(parsed["box"][3])))]
                        json_valid = True
            except Exception:
                json_valid = False

            zcrop = np.ascontiguousarray(rgb[req_box[1]:req_box[3], req_box[0]:req_box[2]])
            z_ocr = _run_ppocr(ocr, zcrop, offset_x=req_box[0], offset_y=req_box[1])
            z_objs = (GeomObject * 16)()
            z_nobjs = ctypes.c_int(0)
            geom_lib.geom_analyze_rgb(rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), w, h, z_objs, 16, ctypes.byref(z_nobjs))
            z_geom = [
                f"{_color_name(z_objs[i].r, z_objs[i].g, z_objs[i].b)} {SHAPE_NAMES.get(z_objs[i].shape_id, 'region')} ({'nested inside' if z_objs[i].is_nested else _pos_tag((z_objs[i].x1+z_objs[i].x2)*0.5/w, (z_objs[i].y1+z_objs[i].y2)*0.5/h)})"
                for i in range(z_nobjs.value)
            ]
            turn2_prompt = (
                f"Zoom result on box={req_box}:\n"
                f"OCR: {[h['text'] for h in z_ocr]}\n"
                f"Shapes: {z_geom}\n"
                f"Answer concisely: {item['prompt']}"
            )
            t2_ans = _blind_complete(rt_blind, turn2_prompt, max_tokens=48)
            mode4b_results.append({
                "name": item["name"],
                "json_valid": json_valid,
                "turn1_raw": t1_raw,
                "req_box": req_box,
                "total_ms": round((time.perf_counter() - t4b) * 1000.0 + wht_ms, 1),
                "text": t2_ans,
                "pass": _score(t2_ans, item.get("check")),
            })

    blind_rss = _peak_rss_mib()
    yolox.unload()
    rt_blind.close()

    # Score deterministic tasks (11 total: 3 counting/spatial + 3 sparse + 3 ui_ocr + 2 real_ui_ocr)
    scores = {"control": [0, 0], "mode4a": [0, 0]}
    rows = []
    for item in all_16:
        nm = item["name"]
        c_row = ctrl_by_name[nm]
        m4a = mode4a_by_name[nm]
        chk = item.get("check")
        c_ok = _score(c_row["text"], chk)
        m_ok = _score(m4a["text"], chk)
        if c_ok is not None:
            scores["control"][1] += 1
            scores["control"][0] += int(c_ok)
            scores["mode4a"][1] += 1
            scores["mode4a"][0] += int(m_ok)
        rows.append({
            "name": nm,
            "cat": item["cat"],
            "control": {**c_row, "pass": c_ok},
            "mode4a": {**m4a, "pass": m_ok},
        })

    out = {
        "scores": scores,
        "mode4b_saccade": mode4b_results,
        "peak_rss_mib": {"control_with_mmproj": ctrl_rss, "mode4a_blind_zero_mmproj": blind_rss},
        "items": rows,
    }
    (EXP_DIR / "results_v2.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    avg_vis_ms = round(sum(r["mode4a"]["vis_ms"] for r in rows) / len(rows), 1)
    max_vis_ms = round(max(r["mode4a"]["vis_ms"] for r in rows), 1)
    m4b_pass = sum(1 for x in mode4b_results if x["pass"])
    m4b_json = sum(1 for x in mode4b_results if x["json_valid"])

    md = [
        "# ASI Vision Gauntlet — Upgraded Batch 2 (`RESULTS_V2.md`)",
        "",
        f"- **Control (`mmproj-Qwen3.5` full-frame) Deterministic Score:** **`{scores['control'][0]} / {scores['control'][1]}`** | Peak RSS: **`{ctrl_rss} MiB`**",
        f"- **Mode 4A (Auto-Fovea `2D-WHT + PP-OCRv4 + YOLOX-S + C11 Geometry` → 100% Blind `.asi`, ZERO `mmproj`):** **`{scores['mode4a'][0]} / {scores['mode4a'][1]}`** | Peak RSS: **`{blind_rss} MiB`**",
        f"- **Vision Front-End Latency (2-core CPU):** avg **`{avg_vis_ms} ms`**, max **`{max_vis_ms} ms`**",
        f"- **Mode 4B (Interactive Saccade `zoom_inspect` on 3 sparse `1024×1024`):** JSON valid **`{m4b_json}/3`**, Answer pass **`{m4b_pass}/3`**",
        "",
        "| Image | Category | Control (`mmproj`) | Mode 4A (Zero-`mmproj` Blind `.asi`) |",
        "|---|---|---|---|",
    ]
    for r in rows:
        ct = ("PASS " if r["control"]["pass"] else "FAIL ") if r["control"]["pass"] is not None else ""
        mt = ("PASS " if r["mode4a"]["pass"] else "FAIL ") if r["mode4a"]["pass"] is not None else ""
        md.append(
            f"| **{r['name']}** | `{r['cat']}` | {ct}`{r['control']['latency_ms']} ms`: {r['control']['text'].replace(chr(10), ' ')[:95]} | {mt}`{r['mode4a']['total_ms']} ms` (`vis {r['mode4a']['vis_ms']} ms`): {r['mode4a']['text'].replace(chr(10), ' ')[:95]} |"
        )
    md.extend(["", "## Mode 4B Interactive Saccade (`sparse_1024`)", "| Image | JSON Valid | Pass | Latency | Answer |", "|---|---|---|---:|---|"])
    for x in mode4b_results:
        md.append(f"| **{x['name']}** | `{x['json_valid']}` | `{x['pass']}` | `{x['total_ms']} ms` | {x['text'].replace(chr(10), ' ')[:100]} |")
    (EXP_DIR / "RESULTS_V2.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("[BATCH 2 V2 DONE] Scores:", scores, "Mode4B:", f"{m4b_pass}/3", "avg_vis_ms:", avg_vis_ms)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
