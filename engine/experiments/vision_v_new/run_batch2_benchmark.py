#!/usr/bin/env python3
"""
ASI Vision Gauntlet Batch 2 — Exp V-New3 (Split-Brain Mode A v2: 2D-WHT + Geometry + OCR + YOLOX-S)
+ Exp V-New4a (2D-WHT Foveated Zoom + mmproj) vs mmproj-Qwen3.5 Control Baseline (13 images).
"""

from __future__ import annotations

import ctypes
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
EXP_DIR = Path(__file__).resolve().parent
GAUNTLET_DIR = EXP_DIR / "gauntlet"

sys.path.insert(0, str(SRC_DIR))

from core.asi_backend import AsiRuntime  # noqa: E402
from sensa.engines.vision import OnnxYoloxDetector  # noqa: E402

ASI_MODEL = Path("/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi")
ASIV_CONTROL = Path("/home/ticket/workspaces/lila/models/mmproj-Qwen3.5-0.8B-heretic-Q8_0.asiv")
YOLOX_MODEL = Path("/home/ticket/workspaces/lila/models/sensa/yolox_s.onnx")
WHT_SO = EXP_DIR / "libwht_visual_sieve.so"
GEOM_OCR_SO = EXP_DIR / "libwht_geometry_ocr.so"
FONT_BOLD = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")

REAL_PHOTOS = [
    Path("/mnt/c/Users/USER/.gemini/antigravity/brain/63b0c7b8-4f0f-4e8e-88b8-0b5ff76cefc0/.user_uploaded/media_1795726387509_23ab20a3.jpg"),
    Path("/mnt/c/Users/USER/.gemini/antigravity/brain/63b0c7b8-4f0f-4e8e-88b8-0b5ff76cefc0/.user_uploaded/media_1795726422285_1755815d.jpg"),
    Path("/mnt/c/Users/USER/.gemini/antigravity/brain/63b0c7b8-4f0f-4e8e-88b8-0b5ff76cefc0/.user_uploaded/media_1795726490159_75afe168.jpg"),
    Path("/mnt/c/Users/USER/.gemini/antigravity/brain/63b0c7b8-4f0f-4e8e-88b8-0b5ff76cefc0/.user_uploaded/media_1795726541548_77b312b9.png"),
]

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


def _build_ocr_templates() -> Tuple[np.ndarray, bytes]:
    """Render 16x16 binary templates for A-Z, 0-9, ., % across DejaVu + PIL default font."""
    chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ.%"
    fonts = [ImageFont.load_default()]
    if FONT_BOLD.is_file():
        fonts.append(ImageFont.truetype(str(FONT_BOLD), 26))
        fonts.append(ImageFont.truetype(str(FONT_BOLD), 18))

    tmpls: List[np.ndarray] = []
    tchars: List[str] = []
    for fnt in fonts:
        for ch in chars:
            canvas = Image.new("L", (48, 48), 0)
            dr = ImageDraw.Draw(canvas)
            dr.text((8, 8), ch, fill=255, font=fnt)
            arr = np.asarray(canvas, dtype=np.uint8)
            ys, xs = np.where(arr > 100)
            if ys.size == 0:
                continue
            crop = canvas.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
            resized = np.asarray(crop.resize((16, 16), Image.Resampling.NEAREST), dtype=np.uint8)
            bits = (resized > 100).astype(np.uint8).reshape(-1)
            tmpls.append(bits)
            tchars.append(ch)
    return np.stack(tmpls, axis=0).astype(np.uint8), "".join(tchars).encode("ascii")


def _build_gauntlet_items() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    GAUNTLET_DIR.mkdir(parents=True, exist_ok=True)
    f_big = ImageFont.truetype(str(FONT_BOLD), 26) if FONT_BOLD.is_file() else ImageFont.load_default()

    # Existing 10 items from Batch 1
    existing_10 = [
        {"name": p.stem, "cat": "real_photo", "path": p, "prompt": "Describe what is in this photo in 1-2 short sentences."}
        for p in REAL_PHOTOS
        if p.is_file()
    ] + [
        {"name": "count_3_circles", "cat": "counting", "path": GAUNTLET_DIR / "count_3_circles.png", "prompt": "How many red circles are in this image? Reply briefly.", "check": ["3"]},
        {"name": "spatial_left_right", "cat": "spatial", "path": GAUNTLET_DIR / "spatial_left_right.png", "prompt": "What shape and color is on the left vs on the right? Reply briefly.", "check": ["square", "circle", "blue", "green"]},
        {"name": "count_5_bars", "cat": "counting", "path": GAUNTLET_DIR / "count_5_bars.png", "prompt": "How many vertical yellow/orange bars are shown? Reply with the count.", "check": ["5"]},
        {"name": "sparse_top_right", "cat": "sparse_1024", "path": GAUNTLET_DIR / "sparse_top_right.png", "prompt": "What text or box is in the corner? Reply briefly.", "check": ["749"]},
        {"name": "sparse_bottom_left", "cat": "sparse_1024", "path": GAUNTLET_DIR / "sparse_bottom_left.png", "prompt": "Describe the colored target and where it is located.", "check": ["red", "yellow", "bottom"]},
        {"name": "sparse_center_badge", "cat": "sparse_1024", "path": GAUNTLET_DIR / "sparse_center_badge.png", "prompt": "What badge is in the image and what does it say?", "check": ["lila", "ok"]},
    ]

    # 3 NEW 1024x1024 crisp UI / Receipt / Status-Screen OCR images
    new_3: List[Dict[str, Any]] = []

    u1 = GAUNTLET_DIR / "ui_receipt.png"
    im = Image.new("RGB", (1024, 1024), (242, 244, 248))
    dr = ImageDraw.Draw(im)
    dr.rectangle([620, 120, 950, 260], fill=(255, 255, 255), outline=(40, 50, 70), width=4)
    dr.text((645, 170), "TOTAL 48.50", fill=(15, 20, 30), font=f_big)
    im.save(u1)
    new_3.append({"name": "ui_receipt", "cat": "ui_ocr_1024", "path": u1, "prompt": "What total amount is shown on the receipt? Reply briefly.", "check": ["48.50"]})

    u2 = GAUNTLET_DIR / "ui_status_panel.png"
    im = Image.new("RGB", (1024, 1024), (16, 20, 30))
    dr = ImageDraw.Draw(im)
    dr.rectangle([90, 680, 420, 820], fill=(28, 38, 60), outline=(90, 220, 150), width=4)
    dr.text((125, 735), "CPU 92 OK", fill=(240, 248, 255), font=f_big)
    im.save(u2)
    new_3.append({"name": "ui_status_panel", "cat": "ui_ocr_1024", "path": u2, "prompt": "What CPU value and status does the panel show? Reply briefly.", "check": ["92", "ok"]})

    u3 = GAUNTLET_DIR / "ui_invoice_code.png"
    im = Image.new("RGB", (1024, 1024), (245, 245, 240))
    dr = ImageDraw.Draw(im)
    dr.rectangle([360, 400, 660, 540], fill=(30, 50, 110), outline=(240, 180, 60), width=4)
    dr.text((405, 455), "ID 83921", fill=(255, 255, 255), font=f_big)
    im.save(u3)
    new_3.append({"name": "ui_invoice_code", "cat": "ui_ocr_1024", "path": u3, "prompt": "What ID code is shown in the box? Reply briefly.", "check": ["83921"]})

    return existing_10, new_3


def _score_answer(text: str, checks: List[str] | None) -> bool | None:
    if not checks:
        return None
    low = text.lower()
    return all(tok in low for tok in checks)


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
    geom_lib.ocr_match_roi.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_char_p,
        ctypes.c_char_p, ctypes.c_int,
    ]
    geom_lib.ocr_match_roi.restype = ctypes.c_int

    tmpl_bits, tmpl_chars = _build_ocr_templates()
    n_tmpls = int(tmpl_bits.shape[0])

    existing_10, new_3 = _build_gauntlet_items()
    all_13 = existing_10 + new_3

    # 1. Control Baseline (reuse control_cache.json for existing 10, run new 3) + V-New4a Foveated Zoom on all 6 sparse/UI 1024x1024
    ctrl_cache = json.loads((EXP_DIR / "control_cache.json").read_text(encoding="utf-8"))
    ctrl_by_name = {x["name"]: x for x in ctrl_cache["control_outputs"]}

    rt_ctrl = AsiRuntime(str(ASI_MODEL), n_ctx=2048, n_threads=2)
    rt_ctrl.attach_vision(ASIV_CONTROL)

    for item in new_3:
        rgb = np.asarray(Image.open(item["path"]).convert("RGB"), dtype=np.uint8)
        t0 = time.perf_counter()
        out = rt_ctrl.create_multimodal_completion(item["prompt"], [rgb], max_tokens=36, temperature=0.0, n_threads=2)
        ctrl_by_name[item["name"]] = {
            "name": item["name"],
            "cat": item["cat"],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "text": out["text"],
        }

    # V-New4a: 2D-WHT Foveated Zoom + mmproj on the 6 1024x1024 sparse/UI items
    v_new4a: Dict[str, Any] = {}
    for item in all_13:
        if item["cat"] not in ("sparse_1024", "ui_ocr_1024"):
            continue
        rgb = np.ascontiguousarray(Image.open(item["path"]).convert("RGB"), dtype=np.uint8)
        h, w, _ = rgb.shape
        bw, bh = w // 16, h // 16
        en = np.zeros(bw * bh, dtype=np.float32)
        mk = np.zeros(bw * bh, dtype=np.uint8)
        kept, tot = ctypes.c_int(0), ctypes.c_int(0)
        roi = (ctypes.c_int * 4)()
        t_wht = time.perf_counter()
        wht_lib.wht_sieve_analyze(
            rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), w, h, ctypes.c_float(0.25),
            en.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), mk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(kept), ctypes.byref(tot), roi,
        )
        wht_ms = (time.perf_counter() - t_wht) * 1000.0
        crop = np.ascontiguousarray(rgb[roi[1]:roi[3], roi[0]:roi[2]])
        t_mm = time.perf_counter()
        out = rt_ctrl.create_multimodal_completion(item["prompt"], [crop], max_tokens=36, temperature=0.0, n_threads=2)
        v_new4a[item["name"]] = {
            "wht_ms": round(wht_ms, 2),
            "total_ms": round(wht_ms + (time.perf_counter() - t_mm) * 1000.0, 1),
            "roi_xyxy": [int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])],
            "text": out["text"],
        }

    ctrl_rss = _peak_rss_mib()
    rt_ctrl.close()

    # 2. Exp V-New3: Split-Brain Mode A v2 (2D-WHT + C11 Geometry + C11 OCR + YOLOX-S) -> 100% Blind .asi
    rt_blind = AsiRuntime(str(ASI_MODEL), n_ctx=2048, n_threads=2)
    yolox = OnnxYoloxDetector(YOLOX_MODEL, max_threads=2)
    yolox.load()

    v_new3_by_name: Dict[str, Any] = {}
    sys_msg = "Answer directly and concisely using only the verified visual facts. Do not output <think> tags."

    for item in all_13:
        im = Image.open(item["path"]).convert("RGB")
        rgb = np.ascontiguousarray(im, dtype=np.uint8)
        h, w, _ = rgb.shape
        bw, bh = w // 16, h // 16

        t_vis = time.perf_counter()
        en = np.zeros(bw * bh, dtype=np.float32)
        mk = np.zeros(bw * bh, dtype=np.uint8)
        kept, tot = ctypes.c_int(0), ctypes.c_int(0)
        roi = (ctypes.c_int * 4)()
        wht_lib.wht_sieve_analyze(
            rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), w, h, ctypes.c_float(0.25),
            en.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), mk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(kept), ctypes.byref(tot), roi,
        )
        drop_pct = round(100.0 * (1.0 - kept.value / max(1, tot.value)), 1)

        # Pure-C11 geometry + color + nested objects
        objs = (GeomObject * 32)()
        n_objs = ctypes.c_int(0)
        geom_lib.geom_analyze_rgb(
            rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), w, h, objs, 32, ctypes.byref(n_objs)
        )
        geom_facts = []
        shape_counts: Dict[str, int] = {}
        for i in range(n_objs.value):
            o = objs[i]
            sname = SHAPE_NAMES.get(o.shape_id, "region")
            cname = _color_name(o.r, o.g, o.b)
            key = f"{cname} {sname}"
            if o.is_nested == 0:
                shape_counts[key] = shape_counts.get(key, 0) + 1
            cx = (o.x1 + o.x2) * 0.5 / w
            cy = (o.y1 + o.y2) * 0.5 / h
            tag = "nested inside" if o.is_nested else _pos_tag(cx, cy)
            geom_facts.append(f"{cname} {sname} ({tag}, box=[{o.x1},{o.y1},{o.x2},{o.y2}])")

        # Pure-C11 OCR on the 2D-WHT salient ROI crop
        crop = np.ascontiguousarray(rgb[roi[1]:roi[3], roi[0]:roi[2]])
        ocr_buf = ctypes.create_string_buffer(256)
        n_glyphs = geom_lib.ocr_match_roi(
            crop.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            crop.shape[1],
            crop.shape[0],
            tmpl_bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n_tmpls,
            tmpl_chars,
            ocr_buf,
            256,
        )
        ocr_text = ocr_buf.value.decode("ascii", errors="ignore").strip()

        # Pure-CNN YOLOX-S detections
        dets = yolox.detect_rgb(im, conf_threshold=0.25, max_regions=10)
        det_facts = [
            f"{d.label} ({_pos_tag((d.bbox.x1+d.bbox.x2)*0.5/w, (d.bbox.y1+d.bbox.y2)*0.5/h)}, conf={d.confidence:.2f})"
            for d in dets
        ]
        vis_ms = (time.perf_counter() - t_vis) * 1000.0

        facts_lines = [
            f"Image: {w}x{h}, 2D-WHT salient ROI={list(roi)} (bg dropped={drop_pct}%)",
            f"C11 Geometry counts: {shape_counts if shape_counts else 'complex/natural scene'}",
            "C11 Geometry objects: " + ("; ".join(geom_facts[:8]) if geom_facts else "none"),
            f"C11 OCR inside ROI ({n_glyphs} glyphs): {ocr_text!r}" if ocr_text else "C11 OCR inside ROI: none",
            "YOLOX-S objects: " + ("; ".join(det_facts) if det_facts else "none"),
        ]
        prompt_full = "\n".join(facts_lines) + f"\n\nQuestion: {item['prompt']}"
        t_llm = time.perf_counter()
        res = rt_blind.create_chat_completion(
            [{"role": "user", "content": f"{sys_msg}\n\n{prompt_full}"}],
            max_tokens=36,
            temperature=0.0,
        )
        ans = (res.get("text") if isinstance(res, dict) and "text" in res else res["choices"][0]["message"]["content"]).strip()
        total_ms = vis_ms + (time.perf_counter() - t_llm) * 1000.0

        v_new3_by_name[item["name"]] = {
            "vis_ms": round(vis_ms, 1),
            "total_ms": round(total_ms, 1),
            "ocr_text": ocr_text,
            "shape_counts": shape_counts,
            "yolox_labels": [d.label for d in dets],
            "text": ans,
        }

    blind_rss = _peak_rss_mib()
    yolox.unload()
    rt_blind.close()

    # Score all 9 deterministic tasks
    scores = {"control": [0, 0], "v_new4a_zoom_mmproj": [0, 0], "v_new3_blind_split_brain": [0, 0]}
    rows = []
    for item in all_13:
        nm = item["name"]
        c_row = ctrl_by_name[nm]
        v3_row = v_new3_by_name[nm]
        v4_row = v_new4a.get(nm)
        chk = item.get("check")

        c_ok = _score_answer(c_row["text"], chk)
        v3_ok = _score_answer(v3_row["text"], chk)
        v4_ok = _score_answer(v4_row["text"], chk) if v4_row else None
        if c_ok is not None:
            scores["control"][1] += 1
            scores["control"][0] += int(c_ok)
            scores["v_new3_blind_split_brain"][1] += 1
            scores["v_new3_blind_split_brain"][0] += int(v3_ok)
        if v4_ok is not None:
            scores["v_new4a_zoom_mmproj"][1] += 1
            scores["v_new4a_zoom_mmproj"][0] += int(v4_ok)

        rows.append({
            "name": nm,
            "cat": item["cat"],
            "control": {**c_row, "pass": c_ok},
            "v_new4a": ({**v4_row, "pass": v4_ok} if v4_row else None),
            "v_new3": {**v3_row, "pass": v3_ok},
        })

    out_json = {
        "scores": scores,
        "peak_rss_mib": {"control_with_mmproj": ctrl_rss, "v_new3_blind_split_brain": blind_rss},
        "items": rows,
    }
    (EXP_DIR / "results_batch2.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    md = [
        "# ASI Vision Gauntlet — Batch 2 Benchmark (13 Images)",
        "",
        f"- **Control (`mmproj-Qwen3.5`) Deterministic Score:** **`{scores['control'][0]}/{scores['control'][1]}`** | Peak RSS: `{ctrl_rss} MiB`",
        f"- **Exp V-New4a (`2D-WHT Zoom + mmproj`) on 6 High-Res Sparse/UI:** **`{scores['v_new4a_zoom_mmproj'][0]}/{scores['v_new4a_zoom_mmproj'][1]}`**",
        f"- **Exp V-New3 (`Split-Brain Mode A v2`, 100% Blind `.asi`, ZERO `mmproj`):** **`{scores['v_new3_blind_split_brain'][0]}/{scores['v_new3_blind_split_brain'][1]}`** | Peak RSS: `{blind_rss} MiB`",
        "",
        "| Image | Control (`mmproj`) | Exp V-New4a (`2D-WHT Zoom+mmproj`) | Exp V-New3 (Zero-`mmproj` Blind `.asi`) |",
        "|---|---|---|---|",
    ]
    for r in rows:
        c_tag = ("PASS " if r["control"]["pass"] else "FAIL ") if r["control"]["pass"] is not None else ""
        v3_tag = ("PASS " if r["v_new3"]["pass"] else "FAIL ") if r["v_new3"]["pass"] is not None else ""
        if r["v_new4a"]:
            v4_tag = "PASS " if r["v_new4a"]["pass"] else "FAIL "
            v4_str = f"{v4_tag}`{r['v_new4a']['total_ms']} ms`: {r['v_new4a']['text'].replace(chr(10), ' ')[:95]}"
        else:
            v4_str = "—"
        md.append(
            f"| **{r['name']}** | {c_tag}`{r['control']['latency_ms']} ms`: {r['control']['text'].replace(chr(10), ' ')[:95]} | {v4_str} | {v3_tag}`{r['v_new3']['total_ms']} ms` (vis `{r['v_new3']['vis_ms']} ms`): {r['v_new3']['text'].replace(chr(10), ' ')[:95]} |"
        )
    (EXP_DIR / "RESULTS_BATCH2.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("[BATCH 2 DONE] Scores:", scores)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
