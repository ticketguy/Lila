"""Bounded isolated subprocess worker for ONNX YOLOX object detection."""

from __future__ import annotations

import json
from pathlib import Path
import sys

from PIL import Image

from .vision import OnnxYoloxDetector


def main() -> int:
    if len(sys.argv) < 2:
        return 2
    model_path = Path(sys.argv[1])
    max_threads = int(sys.argv[2]) if len(sys.argv) > 2 else 2

    detector = OnnxYoloxDetector(model_path, max_threads=max_threads)
    detector.load()
    sys.stdout.write(json.dumps({"ready": True}) + "\n")
    sys.stdout.flush()

    try:
        for line in sys.stdin:
            raw = line.strip()
            if not raw:
                continue
            req = json.loads(raw)
            cmd = req.get("cmd")
            if cmd == "shutdown":
                break
            if cmd == "detect":
                try:
                    with Image.open(req["image_path"]) as im:
                        rgb = im.convert("RGB")
                    dets = detector.detect_rgb(
                        rgb,
                        conf_threshold=float(req.get("conf_threshold", 0.25)),
                        nms_iou=float(req.get("nms_iou", 0.45)),
                        max_regions=int(req.get("max_regions", 25)),
                    )
                    resp = {
                        "ok": True,
                        "detections": [
                            {
                                "label": d.label,
                                "confidence": d.confidence,
                                "bbox": [d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2],
                                "backend": d.backend,
                            }
                            for d in dets
                        ],
                    }
                except Exception as exc:
                    resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
    finally:
        detector.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
