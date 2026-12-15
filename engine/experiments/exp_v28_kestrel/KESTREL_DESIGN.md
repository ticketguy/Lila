# ASI v2.8 (`Kestrel`) — Architecture & Predeclared Research Gates

> **Isolation:** Strictly isolated in `engine/experiments/exp_v28_kestrel/`. Zero edits to production `engine/asi/`, `runtime/`, or `tools/`.

---

## 1. The 3 Research Tracks of `ASI v2.8`

### Track A — `Kestrel` On-the-Fly Model Slicer (Dense + Native MoE)
- **What it does (Plain English):** In `v2.7`, `Quartz` pins the hot parts of a model in RAM and `Wafer-Stream` loads an entire cold layer/tensor into a staging buffer before computing. In `v2.8`, **`Kestrel`** dices any cold tensor (or MoE expert) on the fly into small, `4096`-byte `O_DIRECT`-aligned **row-tiles** (`256 KiB`–`2 MiB`) and streams them through a **2-slot ping-pong ring** (`Slot A` + `Slot B`, `< 4 MiB` total RAM):
  - While the CPU computes Tile `t` from `Slot A`, a background I/O thread reads Tile `t+1` from SSD directly into `Slot B` (`O_DIRECT` `pread`).
  - As soon as Tile `t` finishes, CPU switches to `Slot B` and I/O overwrites `Slot A` with Tile `t+2`.
- **Why it unlocks MoE + huge Dense models:** Even a `200+ MiB` cold matrix or `64`-expert MoE layer only needs **`<= 4 MiB` of staging RAM**, and SSD latency hides behind AVX2 `Q4_0x2 dot4` compute.

### Track B — `Sieve Cold KV` (Validated by Probe 3)
- Per-token **Hadamard-rotated 1-bit keys in RAM** (`4.6×` higher Top-16 recall than raw 1-bit sign, `100%` needle recall, `0.9788` attention cosine at `K=64`) + **`16`-token `Q4_0` KV SSD pages** (`0.9919` cosine) on the 25% full-attention layers of hybrid Qwen3.5.

### Track C — Sub-2.5 bpw Minimal-Loss Compression (Shrinking >50%)
- Probe 1 proved plain lossless entropy coding on `Q4_0` hits a hard `4.23 bpw` floor (`5.9%` max savings). To break `50%+` shrinkage with minimal quality loss, Track C will test **Hadamard-rotated mixed-precision (`Q4_0x2` Attention/Gates + `2–2.5 bit` FFN/MoE experts)** and **entropy-constrained quantization**.

---

## 2. Predeclared Phase 1 Gates (`Kestrel` Tile Streamer)

| Gate | Requirement |
|---|---|
| **K1 — Bit-Exactness** | `kestrel_stream_matvec_q4_0x2` matches full in-RAM `q4_0x2_matvec_range` with **`max_abs_diff == 0.000000`**. |
| **K2 — Constant Staging RAM** | Streaming a `256 MiB` cold matrix uses **`<= 4.0 MiB`** of staging RAM (`> 60×` smaller than full-tensor staging). |
| **K3 — Overlap Speedup** | Double-buffered `Kestrel` beats sequential `O_DIRECT` read-then-compute on a real `256 MiB` `ext4` file (`N=5` interleaved rounds, `taskset -c 0,2`). |
