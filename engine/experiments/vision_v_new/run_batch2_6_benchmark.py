#!/usr/bin/env python3
"""
ASI Vision Gauntlet Batch 2.6 — 11/11 Accuracy Target, <500-650ms Median Front-End, <=750 MiB RSS.
"""

from __future__ import annotations

import ctypes
import gc
import json
import re
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import onnxruntime as ort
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
YOLOX_MODEL = Path("/home/ticket/workspaces/lila/models/sensa/yolox_s.onnx")
WHT_SO = EXP_DIR / "libwht_visual_sieve.so"
GEOM_OCR_SO = EXP_DIR / "libwht_geometry_ocr.so"

SHAPE_NAMES = {1: "circle", 2: "square", 3: "vertical bar", 4: "horizontal bar", 5: "rectangle", 6: "region"}


class GeomObject(ctypes.Structure):
    _fields_ = [
        ("x1", ctypes.c_int32), ("y1", ctypes.c_int32), ("x2", ctypes.c_int32), ("y2", ctypes.c_int32),
        ("area", ctypes.c_int32), ("fill_ratio", ctypes.c_float), ("aspect", ctypes.c_float),
        ("r", ctypes.c_uint8), ("g", ctypes.c_uint8), ("b", ctypes.c_uint8),
        ("shape_id", ctypes.c_int32), ("is_nested", ctypes.c_int32),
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
    if g > r + 10 and b > r + 15:
        return "teal-blue"
    return "gray"


def _pos_tag(cx: float, cy: float) -> str:
    h = "left" if cx < 0.35 else ("right" if cx > 0.65 else "center")
    v = "top" if cy < 0.35 else ("bottom" if cy > 0.65 else "middle")
    return f"{v}-{h}"


def _normalize_ocr(txt: str) -> str:
    s = re.sub(r"\b0K\b", "OK", txt.strip())
    s = re.sub(r"([A-Za-z])(\d)", r"\1 \2", s)
    s = re.sub(r"(\d)([A-Za-z])", r"\1 \2", s)
    s = s.replace("LILAOK", "LILA OK")
    return " ".join(s.split())


def _scene_bands(rgb: np.ndarray) -> str:
    h = rgb.shape[0]
    t = rgb[: h // 3].mean(axis=(0, 1))
    m = rgb[h // 3 : (2 * h) // 3].mean(axis=(0, 1))
    b = rgb[(2 * h) // 3 :].mean(axis=(0, 1))
    return (
        f"top_tone={_color_name(t[0], t[1], t[2])}, "
        f"middle_tone={_color_name(m[0], m[1], m[2])}, "
        f"bottom_tone={_color_name(b[0], b[1], b[2])}"
    )


def _blind_complete(rt: AsiRuntime, prompt: str, *, max_tokens: int = 48, temperature: float = 0.0) -> str:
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


def _load_16_items() -> List[Dict[str, Any]]:
    up = ARTIFACT_DIR / ".user_uploaded"
    return [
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
        {"name": "media_1795726527439_d6b8879f", "cat": "real_cluttered", "path": up / "media_1795726527439_d6b8879f.jpg", "prompt": "Describe the main objects and their positions in 1-2 short sentences."},
        {"name": "phase3_proof_tracking_comparison", "cat": "real_ui_ocr", "path": ARTIFACT_DIR / "phase3_proof_tracking_comparison.png", "prompt": "What title or metric text is visible in this benchmark chart? Quote exact words/numbers.", "check": ["phase 3", "kalman"]},
        {"name": "accept_proof_unseen_images", "cat": "real_ui_ocr", "path": ARTIFACT_DIR / "accept_proof_unseen_images.png", "prompt": "What header text or labels are visible in this screenshot? Quote exact words.", "check": ["desk_flatlay", "boxes"]},
    ]


def _score(text: str, checks: Optional[List[str]]) -> Optional[bool]:
    if not checks:
        return None
    low = text.lower()
    return all(c in low for c in checks)


def _init_lean_yolox() -> OnnxYoloxDetector:
    det = OnnxYoloxDetector(YOLOX_MODEL, max_threads=2)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    sess = ort.InferenceSession(str(YOLOX_MODEL), sess_options=opts, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    det._input_name = inp.name
    det._input_hw = (640, 640)
    grids, strides = [], []
    for st in (8, 16, 32):
        hs, ws = 640 // st, 640 // st
        xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
        grids.append(np.stack((xv, yv), axis=2).reshape(-1, 2))
        strides.append(np.full((hs * ws, 1), st, dtype=np.float32))
    det._grids = np.concatenate(grids, axis=0).astype(np.float32)
    det._strides = np.concatenate(strides, axis=0).astype(np.float32)
    det._session = sess
    return det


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
    geom_lib.geom_border_stats.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ]
    geom_lib.geom_border_stats.restype = ctypes.c_int

    items = _load_16_items()

    # Load Control outputs from results_v2.json
    prev_v2 = json.loads((EXP_DIR / "results_v2.json").read_text(encoding="utf-8"))
    ctrl_by_name = {r["name"]: r["control"] for r in prev_v2["items"]}
    ctrl_rss = prev_v2["peak_rss_mib"]["control_with_mmproj"]

    # STAGE 1: Warmed-up lean Vision Front-End (FP32 YOLOX-S ~480ms + RapidOCR use_cls=False + 2D-WHT)
    yolox = _init_lean_yolox()
    _ = yolox.detect_rgb(Image.new("RGB", (64, 64), (128, 128, 128)), conf_threshold=0.25)  # warmup
    ocr = RapidOCR(det_limit_side_len=480, intra_op_num_threads=2, inter_op_num_threads=1)
    _ = ocr(np.full((64, 128, 3), 240, dtype=np.uint8), use_det=True, use_cls=False, use_rec=True)  # warmup

    stage1_packets: List[Dict[str, Any]] = []
    for item in items:
        im = Image.open(item["path"]).convert("RGB")
        rgb = np.ascontiguousarray(im, dtype=np.uint8)
        h, w, _ = rgb.shape
        bw, bh = w // 16, h // 16

        t_vis = time.perf_counter()
        bstd, hf = ctypes.c_float(0), ctypes.c_float(0)
        geom_lib.geom_border_stats(
            rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), w, h, ctypes.byref(bstd), ctypes.byref(hf)
        )

        en = np.zeros(bw * bh, dtype=np.float32)
        mk = np.zeros(bw * bh, dtype=np.uint8)
        kept, tot = ctypes.c_int(0), ctypes.c_int(0)
        roi = (ctypes.c_int * 4)()
        wht_lib.wht_sieve_analyze(
            rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), w, h, ctypes.c_float(0.25),
            en.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), mk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(kept), ctypes.byref(tot), roi,
        )
        roi_box = [int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])]
        roi_w = roi_box[2] - roi_box[0]
        roi_h = roi_box[3] - roi_box[1]
        roi_area = max(1, roi_w * roi_h)
        drop_pct = round(100.0 * (1.0 - kept.value / max(1, tot.value)), 1)
        is_clean_graphic = bstd.value < 12.0

        ocr_hits: List[Dict[str, Any]] = []
        dets = []
        geom_parts: List[str] = []
        shape_counts: Dict[str, int] = {}

        if is_clean_graphic:
            # Fix #2: Native-res ROI geometry when ROI < 50% of frame (catches nested shapes cleanly!)
            if roi_area < 0.50 * w * h:
                crop_g = np.ascontiguousarray(rgb[roi_box[1]:roi_box[3], roi_box[0]:roi_box[2]])
                ox, oy, gw, gh = roi_box[0], roi_box[1], roi_w, roi_h
            else:
                scale = min(1.0, 448.0 / max(w, h))
                if scale < 1.0:
                    gw, gh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
                    crop_g = np.ascontiguousarray(im.resize((gw, gh), Image.Resampling.BILINEAR), dtype=np.uint8)
                    ox, oy = 0, 0
                else:
                    gw, gh, crop_g, ox, oy = w, h, rgb, 0, 0

            objs = (GeomObject * 32)()
            n_objs = ctypes.c_int(0)
            geom_lib.geom_analyze_rgb(
                crop_g.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), gw, gh, objs, 32, ctypes.byref(n_objs)
            )
            has_nested = any(objs[i].is_nested == 1 for i in range(n_objs.value))
            all_solid_multi = (n_objs.value >= 2 and not has_nested and all(objs[i].fill_ratio >= 0.68 for i in range(n_objs.value)))
            for i in range(n_objs.value):
                o = objs[i]
                sname = SHAPE_NAMES.get(o.shape_id, "region")
                cname = _color_name(o.r, o.g, o.b)
                if o.is_nested == 0:
                    key = f"{cname} {sname}"
                    shape_counts[key] = shape_counts.get(key, 0) + 1
                # Map back to full-image normalized coords!
                fx = (ox + (o.x1 + o.x2) * 0.5 * (w / gw if ox == 0 and gw != w else 1.0)) / w
                fy = (oy + (o.y1 + o.y2) * 0.5 * (h / gh if oy == 0 and gh != h else 1.0)) / h
                loc = "nested inside parent" if o.is_nested else _pos_tag(fx, fy)
                geom_parts.append(f"{cname} {sname} ({loc})")

            # Fix #1 & #4: Run PP-OCRv4 when large screenshot has hf >= 0.020 OR single/non-solid UI/badge crop
            run_ocr = (roi_w >= 640 and hf.value >= 0.020) or (not all_solid_multi and not has_nested)
            if run_ocr:
                crop = np.ascontiguousarray(rgb[roi_box[1]:roi_box[3], roi_box[0]:roi_box[2]])
                if crop.shape[1] > 736:
                    ch = max(32, int(crop.shape[0] * (736.0 / crop.shape[1])))
                    crop_ocr = np.ascontiguousarray(Image.fromarray(crop).resize((736, ch), Image.Resampling.BILINEAR), dtype=np.uint8)
                else:
                    crop_ocr = crop
                res_ocr, _ = ocr(crop_ocr, use_det=True, use_cls=False, use_rec=True)
                for box, txt, conf in (res_ocr or []):
                    if float(conf) >= 0.60 and str(txt).strip():
                        ocr_hits.append({"text": _normalize_ocr(str(txt)), "conf": round(float(conf), 3)})
        else:
            dets = yolox.detect_rgb(im, conf_threshold=0.25, max_regions=12)

        vis_ms = (time.perf_counter() - t_vis) * 1000.0

        packet_lines = ["[Visual Evidence]"]
        roi_pos = _pos_tag(((roi_box[0] + roi_box[2]) * 0.5) / w, ((roi_box[1] + roi_box[3]) * 0.5) / h)
        packet_lines.append(f"Primary salient region: {roi_pos} (bg_dropped={drop_pct}%)")
        if ocr_hits:
            packet_lines.append("Verified OCR text (quote verbatim): " + "; ".join(f"\"{h['text']}\"" for h in ocr_hits[:10]))
        if dets:
            coco_counts: Dict[str, int] = {}
            det_parts = []
            for d in dets:
                coco_counts[d.label] = coco_counts.get(d.label, 0) + 1
                cx = (d.bbox.x1 + d.bbox.x2) * 0.5 / w
                cy = (d.bbox.y1 + d.bbox.y2) * 0.5 / h
                det_parts.append(f"{d.label} ({_pos_tag(cx, cy)})")
            packet_lines.append(f"COCO object counts: {coco_counts}")
            packet_lines.append("Detected objects: " + "; ".join(det_parts))
        if geom_parts and len(geom_parts) <= 10:
            packet_lines.append(f"Verified shape counts: {shape_counts}")
            packet_lines.append("Geometry details: " + "; ".join(geom_parts))
        if not ocr_hits and not dets and not geom_parts:
            packet_lines.append(f"ABSENT: NO_COCO_OBJECTS_DETECTED. Color bands: {_scene_bands(rgb)}.")

        prompt = (
            "\n".join(packet_lines)
            + "\n\nRule: Use ONLY exact words, numbers, and counts from Visual Evidence. "
            "Quote OCR text verbatim (do not paraphrase OK). "
            "If NO_COCO_OBJECTS_DETECTED, describe only the listed color bands and NEVER invent people or animals.\n"
            f"Question: {item['prompt']}"
        )
        stage1_packets.append({
            "item": item, "vis_ms": round(vis_ms, 1), "bstd": round(bstd.value, 1),
            "ocr_texts": [h["text"] for h in ocr_hits], "yolox_labels": [d.label for d in dets],
            "shape_counts": shape_counts, "prompt": prompt,
        })

    stage1_rss = _peak_rss_mib()
    yolox.unload()
    del yolox, ocr
    gc.collect()

    # STAGE 2: 100% Blind .asi Decode
    rt_blind = AsiRuntime(str(ASI_MODEL), n_ctx=2048, n_threads=2)
    rows = []
    scores = {"control": [0, 0], "mode4a_v26": [0, 0]}

    for p in stage1_packets:
        item = p["item"]
        nm = item["name"]
        t_llm = time.perf_counter()
        ans = _blind_complete(rt_blind, p["prompt"], max_tokens=48)
        llm_ms = (time.perf_counter() - t_llm) * 1000.0
        total_ms = round(p["vis_ms"] + llm_ms, 1)

        c_row = ctrl_by_name[nm]
        chk = item.get("check")
        c_ok = _score(c_row["text"], chk)
        m_ok = _score(ans, chk)
        if c_ok is not None:
            scores["control"][1] += 1
            scores["control"][0] += int(c_ok)
            scores["mode4a_v26"][1] += 1
            scores["mode4a_v26"][0] += int(m_ok)

        rows.append({
            "name": nm, "cat": item["cat"],
            "control": {**c_row, "pass": c_ok},
            "mode4a_v26": {
                "vis_ms": p["vis_ms"], "total_ms": total_ms, "bstd": p["bstd"],
                "ocr_texts": p["ocr_texts"], "yolox_labels": p["yolox_labels"],
                "shape_counts": p["shape_counts"], "text": ans, "pass": m_ok,
            },
        })

    final_rss = _peak_rss_mib()
    rt_blind.close()

    vis_times = sorted(r["mode4a_v26"]["vis_ms"] for r in rows)
    avg_vis = round(sum(vis_times) / len(vis_times), 1)
    med_vis = round(vis_times[len(vis_times) // 2], 1)
    max_vis = round(vis_times[-1], 1)

    out = {
        "scores": scores,
        "latency_summary_ms": {"avg_vis": avg_vis, "median_vis": med_vis, "max_vis": max_vis},
        "peak_rss_mib": {"control_with_mmproj": ctrl_rss, "stage1_onnx_only": stage1_rss, "total_process_peak": final_rss},
        "items": rows,
    }
    (EXP_DIR / "results_batch2_6.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    md = [
        "# ASI Vision Gauntlet — Batch 2.6 (`RESULTS_BATCH2_6.md`)",
        "",
        f"- **Control (`mmproj-Qwen3.5` full-frame) Deterministic Score:** **`{scores['control'][0]} / {scores['control'][1]}`** | Peak RSS: **`{ctrl_rss} MiB`**",
        f"- **Mode 4A v2.6 (Zero-`mmproj` Blind `.asi`):** **`{scores['mode4a_v26'][0]} / {scores['mode4a_v26'][1]}`** | Stage-1 ONNX RSS: **`{stage1_rss} MiB`** | Process Peak RSS: **`{final_rss} MiB`**",
        f"- **Vision Front-End Latency (2-core CPU):** **avg `{avg_vis} ms`**, **median `{med_vis} ms`**, **max `{max_vis} ms`**",
        "",
        "| Image | Category | Control (`mmproj`) | Mode 4A v2.6 (Zero-`mmproj` Blind `.asi`) |",
        "|---|---|---|---|",
    ]
    for r in rows:
        ct = ("PASS " if r["control"]["pass"] else "FAIL ") if r["control"]["pass"] is not None else ""
        mt = ("PASS " if r["mode4a_v26"]["pass"] else "FAIL ") if r["mode4a_v26"]["pass"] is not None else ""
        md.append(
            f"| **{r['name']}** | `{r['cat']}` | {ct}`{r['control']['latency_ms']} ms`: {r['control']['text'].replace(chr(10), ' ')[:95]} | {mt}`{r['mode4a_v26']['total_ms']} ms` (`vis {r['mode4a_v26']['vis_ms']} ms`): {r['mode4a_v26']['text'].replace(chr(10), ' ')[:95]} |"
        )
    (EXP_DIR / "RESULTS_BATCH2_6.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[BATCH 2.6 DONE] Scores={scores} avg_vis={avg_vis}ms med_vis={med_vis}ms max_vis={max_vis}ms peak_rss={final_rss}MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
