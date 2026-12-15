#!/usr/bin/env python3
"""
Pure Python + NumPy FP32 Golden Reference for Qwen3.5-0.8B ViT + Merger (Zero llama_cpp).

Drafted as the G0 reference oracle for Native .asi Vision v2.5:
  - Reads mmproj-Qwen3.5-0.8B-heretic-Q8_0.gguf directly via gguf_reader.py
  - Dequantizes Q8_0 (32-elem blocks: float16 scale + 32 int8 quants) and F32 weights
  - Implements exact Qwen3.5 ViT math:
      1) smart_resize (multiple of patch_size * spatial_merge_size = 32)
      2) merged-window block patch ordering (y_blk, x_blk, dy, dx)
      3) temporal_patch_size=2 conv3d via w0 + w1 for static images + bias
      4) bilinear 2D interpolation of v.position_embd.weight (48x48 -> H_p x W_p)
      5) 12 ViT blocks: LayerNorm(1e-6), 2D spatial NeoX RoPE (theta=10000),
         full non-causal multi-head attention, GELU FFN
      6) v.post_ln(1e-6) -> 2x2 spatial concat (3072) -> mm.0 + GELU -> mm.2 (1024)
"""

from __future__ import annotations

import argparse
import math
import mmap
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

ASI_DIR = Path(__file__).resolve().parents[2] / "asi"
sys.path.insert(0, str(ASI_DIR))

from gguf_reader import GgufFile, GgufTensor  # noqa: E402


def dequantize_tensor(mm: mmap.mmap, gguf: GgufFile, t: GgufTensor) -> np.ndarray:
    """Decode GGML F32 (type 0) or Q8_0 (type 8) tensor into reshaped C-order float32 array.

    GGUF stores dims in innermost-first order `(ne0, ne1, ...)`, which maps to NumPy shape
    `(..., ne1, ne0)` in C-contiguous layout.
    """
    raw = gguf.read_tensor_bytes(mm, t)
    np_shape = tuple(reversed(t.dims))
    if t.ggml_type == 0:  # F32
        arr = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
        return arr.reshape(np_shape)
    if t.ggml_type == 8:  # Q8_0: 32 elems -> <f2 scale (2B) + 32 x int8 (32B) = 34B
        n_blocks = t.n_elems // 32
        dt = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])
        blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
        scales = blocks["d"].astype(np.float32)[:, None]
        vals = scales * blocks["qs"].astype(np.float32)
        return vals.reshape(np_shape)
    if t.ggml_type == 1:  # F16 fallback
        arr = np.frombuffer(raw, dtype="<f2").astype(np.float32, copy=True)
        return arr.reshape(np_shape)
    raise ValueError(f"Unsupported ggml_type {t.ggml_type} for {t.name}")


def smart_resize(
    height: int,
    width: int,
    *,
    factor: int = 32,
    min_pixels: int = 56 * 56,
    max_pixels: int = 448 * 448,
) -> Tuple[int, int]:
    """Qwen-VL smart resize keeping aspect ratio and rounding to multiples of 32 px."""
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / max(1, height * width))
        h_bar = max(factor, math.ceil(height * beta / factor) * factor)
        w_bar = max(factor, math.ceil(width * beta / factor) * factor)
    return int(h_bar), int(w_bar)


def resize_rgb_bilinear(rgb_u8: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
    """Pure NumPy bilinear RGB resize -> float32 HxWx3 in [0, 255]."""
    src_h, src_w, _ = rgb_u8.shape
    if src_h == new_h and src_w == new_w:
        return rgb_u8.astype(np.float32)
    y = np.linspace(0.0, src_h - 1.0, new_h, dtype=np.float32)
    x = np.linspace(0.0, src_w - 1.0, new_w, dtype=np.float32)
    y0 = np.floor(y).astype(np.int32)
    x0 = np.floor(x).astype(np.int32)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)
    wy = (y - y0)[:, None, None]
    wx = (x - x0)[None, :, None]

    img = rgb_u8.astype(np.float32)
    out = (
        img[y0[:, None], x0[None, :]] * (1.0 - wy) * (1.0 - wx)
        + img[y0[:, None], x1[None, :]] * (1.0 - wy) * wx
        + img[y1[:, None], x0[None, :]] * wy * (1.0 - wx)
        + img[y1[:, None], x1[None, :]] * wy * wx
    )
    return out


def layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


def gelu(x: np.ndarray, mode: str = "tanh") -> np.ndarray:
    if mode == "erf":
        # Vectorized math.erf scalar loop fallback when scipy unavailable
        v_erf = np.frompyfunc(math.erf, 1, 1)
        return 0.5 * x * (1.0 + v_erf(x / math.sqrt(2.0)).astype(np.float32))
    # gelu_pytorch_tanh
    k = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + np.tanh(k * (x + 0.044715 * (x ** 3))))


def interpolate_pos_embd(
    pos_table: np.ndarray,
    grid_h: int,
    grid_w: int,
    merge_size: int = 2,
) -> np.ndarray:
    """Interpolate (base*base, D) pos_embd -> (grid_h * grid_w, D) in 2x2 merged window order."""
    num_pos, dim = pos_table.shape
    base = int(round(math.sqrt(num_pos)))
    if base * base != num_pos:
        raise ValueError(f"Expected square position table, got {pos_table.shape}")
    grid = pos_table.reshape(base, base, dim)

    y = np.linspace(0.0, base - 1.0, grid_h, dtype=np.float32)
    x = np.linspace(0.0, base - 1.0, grid_w, dtype=np.float32)
    y0 = np.floor(y).astype(np.int32)
    x0 = np.floor(x).astype(np.int32)
    y1 = np.minimum(y0 + 1, base - 1)
    x1 = np.minimum(x0 + 1, base - 1)
    wy = (y - y0)[:, None, None]
    wx = (x - x0)[None, :, None]

    interp = (
        grid[y0[:, None], x0[None, :]] * (1.0 - wy) * (1.0 - wx)
        + grid[y0[:, None], x1[None, :]] * (1.0 - wy) * wx
        + grid[y1[:, None], x0[None, :]] * wy * (1.0 - wx)
        + grid[y1[:, None], x1[None, :]] * wy * wx
    )  # (grid_h, grid_w, D)
    hm, wm = grid_h // merge_size, grid_w // merge_size
    merged_order = interp.reshape(hm, merge_size, wm, merge_size, dim).transpose(0, 2, 1, 3, 4)
    return merged_order.reshape(grid_h * grid_w, dim)


def build_2d_vision_rope(
    grid_h: int,
    grid_w: int,
    *,
    head_dim: int = 64,
    merge_size: int = 2,
    theta: float = 10000.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build cos/sin [N_p, head_dim//2] for Qwen-VL 2D vision RoPE in merged window order."""
    half = head_dim // 2  # 32 -> 16 freq pairs along Y, 16 along X (applied to 32 dims total)
    quarter = head_dim // 4  # 16
    inv_freq = 1.0 / (theta ** (np.arange(0, half, 2, dtype=np.float32) / float(half)))

    hm, wm = grid_h // merge_size, grid_w // merge_size
    ys = np.arange(grid_h, dtype=np.float32)[:, None]
    xs = np.arange(grid_w, dtype=np.float32)[None, :]
    y_grid = np.broadcast_to(ys, (grid_h, grid_w))
    x_grid = np.broadcast_to(xs, (grid_h, grid_w))

    y_ord = y_grid.reshape(hm, merge_size, wm, merge_size).transpose(0, 2, 1, 3).reshape(-1)
    x_ord = x_grid.reshape(hm, merge_size, wm, merge_size).transpose(0, 2, 1, 3).reshape(-1)

    angles_y = y_ord[:, None] * inv_freq[None, :]  # (N_p, quarter)
    angles_x = x_ord[:, None] * inv_freq[None, :]  # (N_p, quarter)
    angles = np.concatenate([angles_y, angles_x], axis=-1)  # (N_p, half=32)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def apply_2d_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Apply NeoX half-split 2D RoPE on (N_p, n_heads, head_dim)."""
    # cos, sin: (N_p, head_dim//2) -> match half-split pairs
    d2 = x.shape[-1] // 2
    x1 = x[..., :d2]
    x2 = x[..., d2:]
    c = cos[:, None, :]
    s = sin[:, None, :]
    return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)


def encode_image_golden_with_stages(
    mmproj_path: Path,
    rgb_u8: np.ndarray,
    *,
    max_pixels: int = 448 * 448,
    min_pixels: int = 56 * 56,
    gelu_mode: str = "tanh",
) -> Tuple[Dict[str, np.ndarray], Tuple[int, int, int]]:
    """Run FP32 golden forward pass returning intermediate stage tensors for parity checks."""
    gguf = GgufFile(mmproj_path, skip_large_arrays=False)
    md = gguf.metadata
    patch_size = int(md["clip.vision.patch_size"])
    merge_size = int(md["clip.vision.spatial_merge_size"])
    n_blocks = int(md["clip.vision.block_count"])
    dim = int(md["clip.vision.embedding_length"])
    n_heads = int(md["clip.vision.attention.head_count"])
    head_dim = dim // n_heads
    eps = float(md.get("clip.vision.attention.layer_norm_epsilon", 1e-6))
    mean = np.array(md.get("clip.vision.image_mean", [0.5, 0.5, 0.5]), dtype=np.float32)
    std = np.array(md.get("clip.vision.image_std", [0.5, 0.5, 0.5]), dtype=np.float32)

    weights: Dict[str, np.ndarray] = {}
    with gguf.path.open("rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            for t in gguf.tensors:
                weights[t.name] = dequantize_tensor(mm, gguf, t)

    stages: Dict[str, np.ndarray] = {}
    new_h, new_w = smart_resize(
        rgb_u8.shape[0],
        rgb_u8.shape[1],
        factor=patch_size * merge_size,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    img_f = (resize_rgb_bilinear(rgb_u8, new_h, new_w) / 255.0 - mean) / std  # (H', W', 3)
    stages["resized_norm"] = img_f.astype(np.float32, copy=True)
    img_chw = img_f.transpose(2, 0, 1)  # (3, H', W')

    gh, gw = new_h // patch_size, new_w // patch_size
    hm, wm = gh // merge_size, gw // merge_size
    # Order patches into (hm, wm, merge, merge, 3, p, p)
    patches = (
        img_chw.reshape(3, hm, merge_size, patch_size, wm, merge_size, patch_size)
        .transpose(1, 4, 2, 5, 0, 3, 6)
        .reshape(gh * gw, 3 * patch_size * patch_size)
    )
    w0 = weights["v.patch_embd.weight"].reshape(dim, -1)
    w1 = weights["v.patch_embd.weight.1"].reshape(dim, -1)
    b_patch = weights["v.patch_embd.bias"]
    x = patches @ (w0 + w1).T + b_patch  # (N_p, 768)
    stages["patch_embd"] = x.astype(np.float32, copy=True)

    pos_emb = interpolate_pos_embd(weights["v.position_embd.weight"], gh, gw, merge_size)
    x = x + pos_emb
    stages["pos_added"] = x.astype(np.float32, copy=True)

    cos, sin = build_2d_vision_rope(gh, gw, head_dim=head_dim, merge_size=merge_size, theta=10000.0)
    scale = 1.0 / math.sqrt(float(head_dim))

    for blk in range(n_blocks):
        p = f"v.blk.{blk}."
        xn = layer_norm(x, weights[p + "ln1.weight"], weights[p + "ln1.bias"], eps)
        qkv = xn @ weights[p + "attn_qkv.weight"].T + weights[p + "attn_qkv.bias"]
        qkv = qkv.reshape(-1, 3, n_heads, head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        q = apply_2d_rope(q, cos, sin)
        k = apply_2d_rope(k, cos, sin)

        # Bidirectional full attention across all N_p patches: (n_heads, N_p, N_p)
        qh = q.transpose(1, 0, 2)
        kh = k.transpose(1, 0, 2)
        vh = v.transpose(1, 0, 2)
        scores = (qh @ kh.transpose(0, 2, 1)) * scale
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        attn_out = (probs @ vh).transpose(1, 0, 2).reshape(-1, dim)
        x = x + (attn_out @ weights[p + "attn_out.weight"].T + weights[p + "attn_out.bias"])

        xn2 = layer_norm(x, weights[p + "ln2.weight"], weights[p + "ln2.bias"], eps)
        up = gelu(xn2 @ weights[p + "ffn_up.weight"].T + weights[p + "ffn_up.bias"], mode=gelu_mode)
        down = up @ weights[p + "ffn_down.weight"].T + weights[p + "ffn_down.bias"]
        x = x + down
        stages[f"blk_{blk}"] = x.astype(np.float32, copy=True)

    x = layer_norm(x, weights["v.post_ln.weight"], weights["v.post_ln.bias"], eps)
    stages["post_ln"] = x.astype(np.float32, copy=True)
    merged = x.reshape(hm * wm, merge_size * merge_size * dim)  # (N_m, 3072)
    h1 = gelu(merged @ weights["mm.0.weight"].T + weights["mm.0.bias"], mode=gelu_mode)
    out = h1 @ weights["mm.2.weight"].T + weights["mm.2.bias"]  # (N_m, 1024)
    stages["final_embds"] = out.astype(np.float32, copy=True)
    return stages, (1, hm, wm)


def encode_image_golden(
    mmproj_path: Path,
    rgb_u8: np.ndarray,
    *,
    max_pixels: int = 448 * 448,
    min_pixels: int = 56 * 56,
    gelu_mode: str = "tanh",
) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """Run full FP32 golden forward pass of mmproj-Qwen3.5-0.8B on RGB24 HxWx3 image."""
    stages, grid_thw = encode_image_golden_with_stages(
        mmproj_path,
        rgb_u8,
        max_pixels=max_pixels,
        min_pixels=min_pixels,
        gelu_mode=gelu_mode,
    )
    return stages["final_embds"], grid_thw


def make_synthetic_test_image(height: int = 224, width: int = 224) -> np.ndarray:
    """Deterministic 4-quadrant synthetic RGB image for G0 golden parity testing."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    hh, hw = height // 2, width // 2
    img[:hh, :hw] = [220, 40, 40]    # Red top-left
    img[:hh, hw:] = [40, 190, 60]    # Green top-right
    img[hh:, :hw] = [40, 90, 230]    # Blue bottom-left
    img[hh:, hw:] = [235, 220, 45]   # Yellow bottom-right
    return img


def main() -> int:
    ap = argparse.ArgumentParser(description="Golden FP32 ViT reference for ASI Vision v2.5")
    ap.add_argument("mmproj_gguf", type=Path, help="Input mmproj .gguf")
    ap.add_argument("--out-npy", type=Path, default=None, help="Optional .npy output path")
    ap.add_argument("--size", type=int, default=224, help="Synthetic image square size (multiple of 32)")
    ap.add_argument("--gelu-mode", choices=("tanh", "erf"), default="tanh")
    args = ap.parse_args()

    rgb = make_synthetic_test_image(args.size, args.size)
    embds, grid_thw = encode_image_golden(args.mmproj_gguf, rgb, max_pixels=args.size * args.size, gelu_mode=args.gelu_mode)
    print(f"Golden ViT output: shape={embds.shape}, grid_thw={grid_thw}, norm={np.linalg.norm(embds):.4f}")
    if args.out_npy is not None:
        np.save(args.out_npy, embds)
        print(f"Saved golden reference to {args.out_npy}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
