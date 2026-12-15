import ctypes
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from sensa.engines.vision import OnnxYoloxDetector

FP32_PATH = Path("/home/ticket/workspaces/lila/models/sensa/yolox_s.onnx")
MODELS_DIR = EXP_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
INT8_PATH = MODELS_DIR / "yolox_s_int8.onnx"


class GeomObject(ctypes.Structure):
    _fields_ = [
        ("x1", ctypes.c_int32), ("y1", ctypes.c_int32), ("x2", ctypes.c_int32), ("y2", ctypes.c_int32),
        ("area", ctypes.c_int32), ("fill_ratio", ctypes.c_float), ("aspect", ctypes.c_float),
        ("r", ctypes.c_uint8), ("g", ctypes.c_uint8), ("b", ctypes.c_uint8),
        ("shape_id", ctypes.c_int32), ("is_nested", ctypes.c_int32),
    ]


def _make_det(path: Path) -> OnnxYoloxDetector:
    det = OnnxYoloxDetector(path, max_threads=2)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    det._input_name = sess.get_inputs()[0].name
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


def main() -> None:
    if not INT8_PATH.is_file():
        print("Quantizing yolox_s.onnx -> yolox_s_int8.onnx...")
        quantize_dynamic(str(FP32_PATH), str(INT8_PATH), weight_type=QuantType.QUInt8)
    print(f"FP32={FP32_PATH.stat().st_size/1e6:.2f} MB | INT8={INT8_PATH.stat().st_size/1e6:.2f} MB")

    up = Path("/mnt/c/Users/USER/.gemini/antigravity/brain/63b0c7b8-4f0f-4e8e-88b8-0b5ff76cefc0/.user_uploaded")
    imgs = [
        up / "media_1795726387509_23ab20a3.jpg",
        up / "media_1795726422285_1755815d.jpg",
        up / "media_1795726490159_75afe168.jpg",
    ]

    for tag, p in [("FP32", FP32_PATH), ("INT8", INT8_PATH)]:
        det = _make_det(p)
        _ = det.detect_rgb(Image.open(imgs[0]).convert("RGB"), conf_threshold=0.25)  # warmup
        for im_p in imgs:
            im = Image.open(im_p).convert("RGB")
            t0 = time.perf_counter()
            ds = det.detect_rgb(im, conf_threshold=0.25, max_regions=10)
            ms = (time.perf_counter() - t0) * 1000.0
            print(f"{tag} {im_p.name}: {ms:.1f} ms | n={len(ds)} | {[d.label for d in ds[:6]]}")
        det.unload()

    # Check native-res ROI geometry on sparse_bottom_left
    wht = ctypes.CDLL(str(EXP_DIR / "libwht_visual_sieve.so"))
    wht.wht_sieve_analyze.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    gm = ctypes.CDLL(str(EXP_DIR / "libwht_geometry_ocr.so"))
    gm.geom_analyze_rgb.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(GeomObject), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ]
    rgb = np.ascontiguousarray(Image.open(EXP_DIR / "gauntlet" / "sparse_bottom_left.png").convert("RGB"), dtype=np.uint8)
    h, w, _ = rgb.shape
    en = np.zeros((w // 16) * (h // 16), dtype=np.float32)
    mk = np.zeros((w // 16) * (h // 16), dtype=np.uint8)
    kept, tot = ctypes.c_int(0), ctypes.c_int(0)
    roi = (ctypes.c_int * 4)()
    wht.wht_sieve_analyze(rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), w, h, ctypes.c_float(0.25),
                          en.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), mk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                          ctypes.byref(kept), ctypes.byref(tot), roi)
    crop = np.ascontiguousarray(rgb[roi[1]:roi[3], roi[0]:roi[2]])
    objs = (GeomObject * 16)()
    nob = ctypes.c_int(0)
    gm.geom_analyze_rgb(crop.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), crop.shape[1], crop.shape[0], objs, 16, ctypes.byref(nob))
    print("sparse_bottom_left native ROI objs:", [(objs[i].shape_id, objs[i].is_nested, (objs[i].r, objs[i].g, objs[i].b)) for i in range(nob.value)])


if __name__ == "__main__":
    main()
