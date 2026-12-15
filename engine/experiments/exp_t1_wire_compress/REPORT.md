# Exp T1: Lossless Entropy Compression on Real `27B` `Q4_REPACK` Wafers + AVX2/BMI2 Decompressor

**Verdict: DROP**

Lossless entropy compression of `Q4_REPACK` (`ASI_QUANT_Q4_REPACK = 100`) weights on Qwen3.5-27B (`qwen38_27b_v27_r4.asi`) is **mathematically capped at `1.1151x` (`10.32%` max savings)** by 0th-order Shannon entropy. Our bit-exact (`memcmp == 0`) 4-stream BMI2 canonical Huffman codec achieves **`1.1108x`** (`99.6%` of the Shannon limit) and **`1.018 GiB/s` (`1093.3 MB/s`)** pure CPU decompression on 2 physical cores (`0,2`), but in real cold `O_DIRECT` (`QD=16`) streaming on a 2-core Broadwell (`i5-5300U`), I/O + decompression thread contention drops effective `Q4_REPACK` delivery from **`225.8 MB/s` (raw)** to **`103.9 MB/s` (compressed+decompressed)**—and even with zero CPU overhead, `1.11x` yields at most `+10%` wire gain.

---

## 1. Exact Entropy & Histogram Audit (`t1_entropy_audit.c`)

Sampled **300 real `256 KiB` `Q4_REPACK` wafers** (`75.00 MiB`, `2,313,000` 34-byte blocks) across `attn_qkv`, `attn_gate`, `attn_q`, `attn_output`, `ffn_gate`, `ffn_up`, and `ffn_down` in Layers `0, 15, 31, 47, 63` of `qwen38_27b_v27_r4.asi`:

| Metric | Measured Value | Raw Baseline | Notes |
|---|---:|---:|---|
| **Nibble Entropy** (`4-bit`, `0..15`) | **`3.64363 bits/nibble`** | `4.00000 bits/nibble` | Gaussian-like centered at `q=0` (`13.425%`) |
| **Scale Byte Entropy** (`2 B/blk`) | **`6.24690 bits/byte`** | `8.00000 bits/byte` | `lo = 7.99770 b/B` (random), `hi = 2.73178 b/B` (compressible) |
| **Bit-Plane Entropies** (`4 x 1-bit`) | `b0=0.99996`, `b1=0.99996`, `b2=0.99938`, `b3(sign)=0.98695` | `4.00000 bits/nibble` | Sum = **`3.98625 bits/nibble`** (splitting destroys joint distribution) |
| **Theoretical Shannon Limit (with scale coding)** | **`1.1151x`** (`89.68%` size) | `1.0000x` | `243.92 bits / 272 bits` per 34B block (`10.32%` savings) |
| **Theoretical Shannon Limit (nibble-only)** | **`1.0915x`** (`91.61%` size) | `1.0000x` | `249.19 bits / 272 bits` per 34B block (`8.39%` savings) |
| **Reference `zlib` (raw wafer, level=1 / 6)** | **`1.0721x` / `1.0768x`** | `1.0000x` | `93.27%` / `92.87%` size |
| **Reference `zlib` (split-stream, level=6, 50 wafers)** | **`1.0999x`** | `1.0000x` | `90.92%` size |

### Nibble Distribution (`q = nibble - 8`)
- `q = 0`: `13.425%`, `q = ±1`: `12.52%`, `q = ±2`: `10.37%`, `q = ±3`: `7.71%`, `q = ±4`: `5.24%`, `q = ±5`: `3.29%`, `q = ±6`: `1.93%`, `q = -7`: `1.09%`, `q = -8`: `1.12%`, `q = +7`: `2.21%`.
- Because `Q4_REPACK` already uses 4-bit symmetric-ish quantization with per-64-element FP16 scales, the quantized weights are already near-uniformly utilized (`3.644 / 4.0` bits/nibble), and the FP16 scale low mantissa byte is incompressible (`7.998 / 8.0` bits/byte).

---

## 2. Custom Fast Lossless Codec (`t1_rans_avx2.c`)

We implemented and evaluated two 100% bit-exact (`memcmp == 0`) per-wafer codecs separating `scale_lo` (raw `memcpy`), `scale_hi` (4-stream coded), and `nibbles` (grouped into 2-nibble bytes or 8-stream nibbles):

1. **8-Stream Interleaved rANS (`PROB_BITS=11`, `M=2048`)**:
   - **300/300 wafers bit-exact (`memcmp == 0`)**
   - Compression ratio: **`1.1165x`** (`89.56%` size, `10.44%` savings — slightly beating global 0th-order entropy via per-wafer adaptive tables).
   - 1-core decode speed: `0.106 GiB/s` (`113.4 MB/s`) — limited by `imul` dependency chains and renormalization branch mispredictions.
2. **4-Stream x2 Branchless BMI2 Canonical Huffman (`MAX_BITS=11`, `2048`-entry `uint16_t` LUT)**:
   - **300/300 wafers bit-exact (`memcmp == 0`)**
   - Compression ratio: **`1.1108x`** (`90.02%` size, `9.98%` savings).
   - Zero conditional branches, zero multiplies, zero register spills (4 streams x 2-byte/iter).

---

## 3. Decompression Speed & Cold `O_DIRECT` Effective Wire Bandwidth (`t1_bench_odirect.c`)

Evaluated on **1024 real `256 KiB` `Q4_REPACK` wafers (`256.00 MiB` raw -> `230.72 MiB` compressed, `1.1095x`)** with `flock /tmp/asi_bench.lock`, `taskset -c 0,2` (2 physical cores on Intel Core i5-5300U @ 2.30 GHz), and `posix_fadvise(POSIX_FADV_DONTNEED)` before each cold `O_DIRECT` (`QD=16`) run:

| Benchmark | Elapsed (s) | Throughput | Effective `Q4_REPACK` Delivered | Verification |
|---|---:|---:|---:|---|
| **Pure CPU Decompress (1-core, pre-faulted)** | — | `0.569 GiB/s` (`611.5 MB/s`) | `611.5 MB/s` | `memcmp == 0` |
| **Pure CPU Decompress (2-core `0,2`, pre-faulted)** | — | **`1.018 GiB/s` (`1093.3 MB/s`)** | `1093.3 MB/s` | `memcmp == 0` |
| **Cold `O_DIRECT` Raw (`QD=16`, `256 MiB`)** | `1.189 s` | `225.8 MB/s` (`215.38 MiB/s`) | **`225.8 MB/s`** | Baseline |
| **Cold `O_DIRECT` Comp I/O Only (`QD=16`, `230.72 MiB`)** | `1.096 s` | `220.9 MB/s` wire | `245.0 MB/s` (theoretical ceiling) | I/O only |
| **Cold `O_DIRECT` Comp + 2-Core Decompress (`QD=16`)** | `2.583 s` | `93.7 MB/s` wire | **`103.9 MB/s` (`99.12 MiB/s`)** | `memcmp == 0` |

*(Temporary `/tmp/exp_t1_raw.bin` and `/tmp/exp_t1_comp.bin` were cleanly unlinked after the run.)*

---

## 4. Conclusion & Verdict: **DROP**

1. **Fundamental Entropy Ceiling (`1.115x`)**: `Q4_REPACK` has very little lossless redundancy (`~10%`). Even an ideal zero-latency decompressor can only raise `225.8 MB/s` SSD wire bandwidth to `~251 MB/s` (`+11%`), which does not move the needle for `27B` cold-streaming inference.
2. **Real System Overhead**: On a 2-core CPU (`i5-5300U`), `O_DIRECT` async I/O (`aio_read`) + 2-core decompression contends for the same 2 physical cores that the GEMV compute engine needs, cutting real effective `Q4_REPACK` delivery in half (`225.8 MB/s -> 103.9 MB/s`).
3. **Recommendation**: **DROP** lossless entropy wire compression for `Q4_REPACK`. Real bandwidth gains must come from lower-bit quantization (`Q3_SPLITLUT` / `3.125 bpw` -> `1.36x` over `Q4_REPACK`) or sparsity/pruning rather than lossless entropy coding of 4-bit nibbles.
