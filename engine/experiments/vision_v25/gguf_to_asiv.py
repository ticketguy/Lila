#!/usr/bin/env python3
"""
Convert Qwen3.5 mmproj GGUF into an ASI v2 Vision Sidecar (.asiv).

Drafted for Native .asi Vision v2.5 (zero llama_cpp). Reuses engine/asi/gguf_reader.py
and engine/asi/asi_v2.py so CRC-64, 4 KiB section alignment, and 64-byte tensor payload
alignment match the ASI C11 cartridge format.
"""

from __future__ import annotations

import argparse
import json
import mmap
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ASI_DIR = Path(__file__).resolve().parents[2] / "asi"
sys.path.insert(0, str(ASI_DIR))

from asi_v2 import (  # noqa: E402
    ARCH_IDS,
    SEC_METADATA,
    SEC_RUNTIME_HINTS,
    SEC_VISION,
    TENSOR_LAYOUT_ROW_MAJOR,
    pack_weights_section,
    write_asi_v2,
)
from gguf_reader import GgufFile  # noqa: E402

ASI_V2_FLAG_HAS_VISION = 1 << 0

REQUIRED_VISION_KEYS = (
    "clip.has_vision_encoder",
    "clip.projector_type",
    "clip.vision.block_count",
    "clip.vision.embedding_length",
    "clip.vision.attention.head_count",
    "clip.vision.feed_forward_length",
    "clip.vision.patch_size",
    "clip.vision.spatial_merge_size",
    "clip.vision.projection_dim",
    "clip.vision.image_size",
)


def extract_vision_metadata(mm_gguf: GgufFile) -> Dict[str, Any]:
    """Validate and normalize Qwen3.5 ViT + merger hyperparameters from mmproj GGUF."""
    md = mm_gguf.metadata
    missing = [k for k in REQUIRED_VISION_KEYS if k not in md]
    if missing:
        raise ValueError(f"mmproj GGUF missing required keys: {missing}")

    patch_size = int(md["clip.vision.patch_size"])
    merge_size = int(md["clip.vision.spatial_merge_size"])
    deepstack = list(md.get("clip.vision.is_deepstack_layers") or [])

    return {
        "format": "asiv-v2.5",
        "source_gguf": mm_gguf.path.name,
        "general_architecture": str(md.get("general.architecture", "clip")),
        "projector_type": str(md.get("clip.projector_type", "qwen3vl_merger")),
        "use_gelu": bool(md.get("clip.use_gelu", True)),
        "block_count": int(md["clip.vision.block_count"]),
        "embedding_length": int(md["clip.vision.embedding_length"]),
        "attention_head_count": int(md["clip.vision.attention.head_count"]),
        "feed_forward_length": int(md["clip.vision.feed_forward_length"]),
        "layer_norm_epsilon": float(md.get("clip.vision.attention.layer_norm_epsilon", 1e-6)),
        "patch_size": patch_size,
        "temporal_patch_size": 2,
        "spatial_merge_size": merge_size,
        "resize_multiple": patch_size * merge_size,
        "image_size": int(md["clip.vision.image_size"]),
        "projection_dim": int(md["clip.vision.projection_dim"]),
        "image_mean": [float(x) for x in (md.get("clip.vision.image_mean") or [0.5, 0.5, 0.5])],
        "image_std": [float(x) for x in (md.get("clip.vision.image_std") or [0.5, 0.5, 0.5])],
        "has_deepstack": any(bool(v) for v in deepstack),
        "n_tensors": len(mm_gguf.tensors),
    }


def pack_vision_tensors(mm_gguf: GgufFile) -> bytes:
    """Pack all mmproj tensors using AsiV2WeightsHeader + 64-byte aligned payloads."""
    tensors: List[Tuple[str, int, int, Tuple[int, int], bytes]] = []
    with mm_gguf.path.open("rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            for t in mm_gguf.tensors:
                d0 = int(t.dims[0]) if len(t.dims) >= 1 else 1
                d1 = int(t.dims[1]) if len(t.dims) >= 2 else 1
                if len(t.dims) > 2:
                    for extra in t.dims[2:]:
                        d1 *= int(extra)
                raw = mm_gguf.read_tensor_bytes(mm, t)
                tensors.append((t.name, int(t.ggml_type), TENSOR_LAYOUT_ROW_MAJOR, (d0, d1), raw))
    return pack_weights_section(tensors)


def convert_mmproj_to_asiv(mmproj_gguf_path: Path, out_asiv_path: Path) -> Path:
    """Convert an mmproj GGUF into a standalone .asiv sidecar cartridge."""
    mm_gguf = GgufFile(mmproj_gguf_path, skip_large_arrays=False)
    vision_meta = extract_vision_metadata(mm_gguf)
    vision_weights = pack_vision_tensors(mm_gguf)

    runtime_hints = {
        "mrope_sections": [11, 11, 10, 0],
        "llm_rope_theta": 10000000.0,
        "vit_rope_theta": 10000.0,
        "default_max_pixels": 448 * 448,
        "vision_start_id": 248053,
        "vision_end_id": 248054,
        "image_pad_id": 248056,
        "video_pad_id": 248057,
    }

    sections = [
        (SEC_VISION, 0, vision_weights),
        (SEC_METADATA, 0, json.dumps(vision_meta, separators=(",", ":")).encode("utf-8")),
        (SEC_RUNTIME_HINTS, 0, json.dumps(runtime_hints, separators=(",", ":")).encode("utf-8")),
    ]
    return write_asi_v2(
        out_asiv_path,
        arch_id=ARCH_IDS["hybrid_qwen35"],
        flags=ASI_V2_FLAG_HAS_VISION,
        sections=sections,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert Qwen3.5 mmproj GGUF to ASI v2.5 .asiv sidecar")
    ap.add_argument("mmproj_gguf", type=Path, help="Input mmproj .gguf")
    ap.add_argument("output_asiv", type=Path, help="Output .asiv sidecar")
    args = ap.parse_args()

    out = convert_mmproj_to_asiv(args.mmproj_gguf, args.output_asiv)
    print(f"Converted {args.mmproj_gguf.name} -> {out} ({out.stat().st_size / (1024 * 1024):.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
