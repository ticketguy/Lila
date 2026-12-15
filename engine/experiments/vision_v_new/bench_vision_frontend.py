import ctypes
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))
import run_batch2_v2 as b2

wht = ctypes.CDLL(str(EXP_DIR / "libwht_visual_sieve.so"))
wht.wht_sieve_analyze.argtypes = [
    ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int, ctypes.c_float,
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
]

gm = ctypes.CDLL(str(EXP_DIR / "libwht_geometry_ocr.so"))
gm.geom_border_stats.argtypes = [
    ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
]

c13, n3 = b2._build_16_items()
ocr = RapidOCR(det_limit_side_len=480, intra_op_num_threads=2, inter_op_num_threads=1)

for it in c13 + n3:
    im = Image.open(it["path"]).convert("RGB")
    rgb = np.ascontiguousarray(im, dtype=np.uint8)
    h, w, _ = rgb.shape
    bstd, hf = ctypes.c_float(0), ctypes.c_float(0)
    t0 = time.perf_counter()
    gm.geom_border_stats(rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), w, h, ctypes.byref(bstd), ctypes.byref(hf))
    en = np.zeros((w // 16) * (h // 16), dtype=np.float32)
    mk = np.zeros((w // 16) * (h // 16), dtype=np.uint8)
    kept, tot = ctypes.c_int(0), ctypes.c_int(0)
    roi = (ctypes.c_int * 4)()
    wht.wht_sieve_analyze(
        rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), w, h, ctypes.c_float(0.25),
        en.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), mk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.byref(kept), ctypes.byref(tot), roi,
    )
    crop = np.ascontiguousarray(rgb[roi[1]:roi[3], roi[0]:roi[2]])
    cbstd, chf = ctypes.c_float(0), ctypes.c_float(0)
    gm.geom_border_stats(crop.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), crop.shape[1], crop.shape[0], ctypes.byref(cbstd), ctypes.byref(chf))
    c_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    res, _ = ocr(crop, use_det=True, use_cls=False, use_rec=True)
    o_ms = (time.perf_counter() - t1) * 1000.0
    txts = [x[1] for x in (res or [])[:3]]
    print(f"{it['name']:34s} bstd={bstd.value:5.1f} hf={hf.value:.4f} chf={chf.value:.4f} roi={crop.shape[1]}x{crop.shape[0]} c_ms={c_ms:5.1f} ocr_ms={o_ms:6.1f} txts={txts}")
