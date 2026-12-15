# Exp M1 (Step 0): Layer-by-Layer Roofline & `Q4_REPACK` Mystery Audit

**Status:** `[MEASURED]`  
**Directory:** `source/engine/experiments/exp_m1_roofline/`  
**Production Guard:** Zero modifications to `source/engine/asi/` production code.  
**Hardware:** Intel Core i5-5300U (Broadwell 2C/4T @ 2.30 GHz, AVX2+FMA+F16C, 64 KiB L1d / 512 KiB L2 / 3 MiB L3, 5.73 GiB DDR3L-1600, Ubuntu 24.04 WSL2).

---

## 1. CLI End-to-End Baseline (`lila-asi-cli --bench -n 32`)

Executed via [run_step1.sh](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_m1_roofline/run_step1.sh) on unmodified `source/engine/lila-asi-cli`:

| Model | Mode | Threads | Prefill (32 tok) | Decode (32 tok) | Decode Throughput | Notes |
|---|---|---:|---:|---:|---:|---|
| `trained.asi` (`Q6_K`) | `fast` (`SPEC=1`) | 2 | `5510.79 ms` (`5.81 tok/s`) | `1707.93 ms` (`53.37 ms/tok`) | **`18.74 tok/s`** | 18/18 drafts accepted; Sieve `build_ms=2760.95` (`+230.86 MiB` RSS) |
| `trained.asi` (`Q6_K`) | `custom` (`SPEC=0`, `Sieve`, `keep=0.5`) | 2 | `1131.81 ms` (`28.27 tok/s`) | `1944.59 ms` (`60.77 ms/tok`) | **`16.46 tok/s`** | Pure `B=1` decode (`avg_s1=4.81 ms`, `avg_s2=0.58 ms`) |
| `trained.asi` (`Q6_K`) | `fast` (`SPEC=1`) | 4 | `1050.41 ms` (`30.46 tok/s`) | `2588.27 ms` (`80.88 ms/tok`) | `12.36 tok/s` | 4T HTT contention regresses vs. 2T |
| `trained.asi` (`Q6_K`) | `custom` (`SPEC=0`) | 4 | `677.87 ms` (`47.21 tok/s`) | `2767.87 ms` (`86.50 ms/tok`) | `11.56 tok/s` | Pure `B=1` 4T |
| `trained.asi` (`Q6_K`) | `exact` | 2 | `1095.66 ms` (`29.21 tok/s`) | `4772.40 ms` (`149.14 ms/tok`) | `6.71 tok/s` | Full 248K `lm_head` (`208.59 MB`) |
| `trained.asi` (`Q6_K`) | `exact` | 4 | `742.87 ms` (`43.08 tok/s`) | `3936.36 ms` (`123.01 ms/tok`) | `8.13 tok/s` | — |
| `v26_r4.asi` (`Q4_REPACK`) | `fast` (`SPEC=1`) | 2 | `8043.99 ms` (`3.98 tok/s`) | `2108.40 ms` (`65.89 ms/tok`) | `15.18 tok/s` | Cold page faults hit prefill & first `avg_s1=34.74 ms`; Sieve `build=0.00 ms` |
| `v26_r4.asi` (`Q4_REPACK`) | `custom` (`SPEC=0`, `Sieve`, `keep=0.5`) | 2 | `1578.87 ms` (`20.27 tok/s`) | `1973.78 ms` (`61.68 ms/tok`) | **`16.21 tok/s`** | Slightly slower than `Q6_K` `16.46 tok/s` despite `-167 MB/tok` weights! |
| `v26_r4.asi` (`Q4_REPACK`) | `fast` (`SPEC=1`) | 4 | `1437.74 ms` (`22.26 tok/s`) | `1710.64 ms` (`53.46 ms/tok`) | **`18.71 tok/s`** | Warm 4T spec (`B<=3`) matches `Q6_K` 2T |
| `v26_r4.asi` (`Q4_REPACK`) | `custom` (`SPEC=0`) | 4 | `1374.41 ms` (`23.28 tok/s`) | `3774.48 ms` (`117.95 ms/tok`) | `8.48 tok/s` | Severe 4T `B=1` regression |
| `v26_r4.asi` (`Q4_REPACK`) | `exact` | 2 | `3292.50 ms` (`9.72 tok/s`) | `3682.81 ms` (`115.09 ms/tok`) | `8.69 tok/s` | — |
| `v26_r4.asi` (`Q4_REPACK`) | `exact` | 4 | `1672.41 ms` (`19.13 tok/s`) | `2796.32 ms` (`87.38 ms/tok`) | `11.44 tok/s` | — |

---

## 2. Layer-by-Layer Operator Roofline (`exp_m1_profiler.c`, Warm `B=1`, Mean Over 24 Tokens After 8 Warmup)

Standalone C11 harness [exp_m1_profiler.c](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_m1_roofline/exp_m1_profiler.c) running the exact production kernels over real weights of both cartridges (`1 MB = 10^6 bytes` for decimal `GB/s`):

### 2.1 Optimal Physical-Core Execution (`threads = 2`)

| Operator | Format (`Q6_K` vs. `Q4R`) | MB/tok (`Q6_K`) | MB/tok (`Q4R`) | ms/tok (`Q6_K`) | ms/tok (`Q4R`) | GB/s (`Q6_K`) | GB/s (`Q4R`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `token_embd` (1 row) | `Q6_K` vs `Q6_K` | `0.001` | `0.001` | `0.004` | `0.005` | `0.22` | `0.18` |
| `rmsnorm` (49 calls) | `F32` vs `F32` | `0.201` | `0.201` | `0.070` | `0.083` | `2.86` | `2.41` |
| `DN qkv+gate+a+b` (quant) | `Q8_K` vs `Q8_64` | `0.000` | `0.000` | `0.022` | `0.131` | `—` | `—` |
| `DN qkv+gate+a+b` (matvec) | `Q6_K` vs `Q4_REPACK` | `124.347` | `80.529` | `17.699` | `17.254` | **`7.03`** | **`4.67`** |
| `DN conv1d` (18L) | `F32` wt+state R+W | `4.424` | `4.424` | `0.667` | `0.532` | `6.63` | `8.32` |
| `DN ssm recurrence` (18L) | `F32` state R+W | `37.749` | `37.749` | `2.877` | `3.449` | `13.12` | `10.95` |
| `DN ssm_out` (quant) | `Q8_K` vs `Q8_64` | `0.000` | `0.000` | `0.060` | `0.167` | `—` | `—` |
| `DN ssm_out` (matvec) | `Q6_K` vs `Q4_REPACK` | `30.966` | `20.054` | `4.120` | `4.363` | **`7.52`** | **`4.60`** |
| `FA q+k+v` (quant) | `Q8_K` vs `Q8_64` | `0.000` | `0.000` | `0.005` | `0.090` | `—` | `—` |
| `FA q+k+v` (matvec) | `Q6_K` vs `Q4_REPACK` | `25.805` | `16.712` | `3.514` | `3.648` | **`7.34`** | **`4.58`** |
| `FA kv_prep + gqa` (6L) | `F16` KV cache | `~0.1–0.3` | `~0.1–0.3` | `0.241` | `0.579` | `—` | `—` |
| `FA attn_output` (quant) | `Q8_K` vs `Q8_64` | `0.000` | `0.000` | `0.010` | `0.035` | `—` | `—` |
| `FA attn_output` (matvec) | `Q6_K` vs `Q4_REPACK` | `10.322` | `6.685` | `1.373` | `1.342` | **`7.52`** | **`4.98`** |
| `FFN gate+up+SiLU*up` (quant) | `Q8_K` vs `Q8_64` | `0.000` | `0.000` | `0.022` | `0.232` | `—` | `—` |
| `FFN gate+up+SiLU*up` (matvec) | `Q6_K` vs `Q4_REPACK` | `144.507` | `93.585` | `20.502` | `19.860` | **`7.05`** | **`4.71`** |
| `FFN down` (quant / topk 50%) | `Q8_K` vs `topk50%` | `0.000` | `0.000` | `0.063` | **`0.887`** | `—` | `—` |
| `FFN down` (matvec / axpy 50%) | `Q6_K` vs `Q4R_COL_50%` | `72.253` | `23.396` | **`8.730`** | **`13.775`** | **`8.28`** | **`1.70`** |
| `Residual adds` (48×1024) | `F32` | `0.000` | `0.000` | `0.063` | `0.076` | `—` | `—` |
| `lm_head` Sieve Stage-1 | 1-bit sketch (`32.28 MB`) | `32.282` | `32.282` | `5.767` | `5.718` | `5.60` | `5.65` |
| `lm_head` Sieve Stage-2 | `Q6_K` `K=2048` (`1.72 MB`) | `1.720` | `1.720` | `0.873` | `0.694` | `1.97` | `2.48` |
| **TOTAL `B=1` Decode (Sieve)** | **End-to-End** | **`442.202`** *(wt+sketch)* | **`274.963`** *(wt+sketch)* | **`66.791`** | **`73.058`** | **`6.62`** | **`3.76`** |
| **Throughput (`B=1` Warm)** | — | — | — | **`14.97 tok/s`** | **`13.69 tok/s`** | — | — |
| *(Ref only)* `lm_head Exact` | `Q6_K` (`208.59 MB`) | `208.589` | `208.589` | `38.421` | `27.022` | `5.43` | `7.72` |

### 2.2 Hyperthreaded Execution (`threads = 4`)
At `threads = 4` (2 physical cores sharing Port-0 and L1/L2), `Q6_K` dropped to **`103.119 ms` (`9.70 tok/s`)** and `Q4_REPACK` to **`95.206 ms` (`10.50 tok/s`)**, with `conv1d` (`0.67 -> 4.03 ms`) and `ffn_down` (`13.78 -> 18.11 ms`) degrading significantly from SMT core contention.

---

## 3. Root-Cause Proof: Why `Q4_REPACK` (`275 MB/tok`) Was Slower Than `Q6_K` (`442 MB/tok`)

Controlled microbenchmark evidence from **Step 3 Audit** (`exp_m1_output.txt`, `threads = 2`):

### Cause #1 (Biggest Single Regression, `+5.93 ms` Loss): Col-Major `50%` Sparse `ffn_down` (`1.70 GB/s`)
Even though `Q4_REPACK` `50%` sparse `ffn_down` reads **`3.09×` fewer bytes** (`23.40 MB` vs `72.25 MB`), it takes **`14.66 ms` (`0.89 ms topk + 13.78 ms axpy`)** vs. **`8.79 ms`** for `Q6_K` dense `dot2`!

Measured 24-layer real-weight `ffn_down` ablations (`[M2]`):
- `Q6_K` dense row-major `dot2` (`68.91 MiB`): **`8.16 ms`** (`8.85 GB/s`)
- `Q4_REPACK` col-major `50%` production (`chunk=128`, `22.31 MiB`): **`13.93 ms`** (`0.75 topk + 13.20 axpy`, **`1.68 GB/s`**)
- `Q4_REPACK` col-major `100%` dense (`chunk=128`, `44.62 MiB`): **`22.55 ms`** (`2.07 GB/s`)
- `Q4_REPACK` col-major `50%` **contiguous prefix** (`0..1791`, `chunk=128`): **`10.67 ms`** (`2.19 GB/s`)
- **`Q4_REPACK` col-major `50%` with `chunk=512` (1 pass/thread instead of 8):** drops AXPY **`13.20 ms -> 7.76 ms` (`-41.2%`)**!
- **`Q4_REPACK` row-major `100%` `dot2` (`44.62 MiB`):** **`8.17 ms`** (`5.73 GB/s`) — **already `5.76 ms` faster** than production `50%` col-major (`13.93 ms`)!

**Why col-major `ffn_down` collapsed to `1.68 GB/s`:**
1. `chunk_rows = 128` (`asi_arch.c:1056`) forces **8 redundant passes per layer** (`192` passes/tok) over all `1,792` sparse columns, loading `2` blocks (`68 B`) per `544 B`-strided column each pass with `~1,088 B` strided skips.
2. `q4_repack_col_major_matvec_range` (`q4k.h:3188-3205`) converts nibbles into 8 separate `_mm256_cvtepu8_epi32 -> sub(8) -> cvtepi32_ps` instructions and executes **8 FP32 read-modify-writes (`_mm256_loadu_ps` + `fmadd` + `storeu`)** per 34-byte block.

### Cause #2 (Erases 35% Body Byte Reduction Across Remaining 110 Projections): Row-Major `Q4_REPACK` `dot2` Runs at `4.58–4.71 GB/s` vs. `Q6_K`'s `7.03–7.52 GB/s`
Across ALL row-major projections (`DN qkv+gate`, `DN ssm_out`, `FA q+k+v`, `FA attn_output`, `FFN gate+up`), `Q4_REPACK` saves `~116.7 MB/tok` yet saves only `~0.9 ms` (`45.8 ms` vs `46.6 ms`) because its achieved bandwidth stalls at **`4.67 GB/s`**:

Measured `[M1]` 65 MB DRAM buffer tests (`threads = 2`):
- `65 MB DRAM_RO` (`_mm256_load`): **`5.35 ms` -> `12.25 GB/s`**
- `65.5 MB Q6_K dot2` (`78K x 1024`): **`7.28 ms` -> `9.00 GB/s`** (`21.94 GFLOP/s`)
- `65.3 MB Q4_REPACK dot2` (`120K x 1024`, production **`+0 B` single-line prefetch**): **`9.31 ms` -> `7.01 GB/s`** (`26.40 GFLOP/s`)
- **`65.3 MB Q4_REPACK dot2` (`120K x 1024`, full-row prefetch at `+128 B`):** **`7.58 ms` -> `8.61 GB/s`** (`32.42 GFLOP/s`, **`-18.6%` time**!)

**Why `Q4_REPACK` row-major `dot2` stalls at `4.67 GB/s` (`7.01 GB/s` in microbench):**
1. **Truncated Prefetch (`q4k.h:2972-2975`):** `q4_repack_matvec_range` only prefetches byte `+0` of future rows `i+2, i+3` (missing lines `+64..+512` on `H=1024` and up to `+1088` on `2048`). Full-row prefetch recovered **`18.6%` (`9.31 -> 7.58 ms`)** immediately.
2. **Higher Compute-to-Byte Intensity & Broadwell Port-0 Bottleneck (`q4k.h:2876-2901`):** At `4.25 bpw`, `Q4_REPACK` performs `3.765 FLOP/B` (`1.54×` higher than `Q6_K`'s `2.438 FLOP/B`), AND pays per-64-weight `_cvtsh_ss` + `2× vpmaddubsw` (single-port Port 0 on Broadwell) + `cvtepi32_ps` + `fmadd` + `bias` FMA every **34 bytes** (4× more frequent scale/float conversion than `Q6_K`'s 256-weight super-blocks).
3. **Uncached `CPUID` in Inner Loops (`q4k.h:2701, 2969` -> `asi_cpu.h:91-119`):** `q4_repack_matvec_range` and `quantize_vec_q8_64_strided` invoke serializing `cpuid` + `xgetbv` on every 64-row work-steal chunk (`chunk=64`), plus `quantize_vec_q8_64` itself takes `0.655 ms/tok` vs `0.137 ms/tok` for `Q8_K` (`[M3]`).
4. **Barriers are NOT the bottleneck (`[M4]`):** `140` `asi_pool_run` barriers at `2T` cost just **`0.034 ms/tok`** (`0.25 us/barrier`).

---

## 4. Immediate High-Leverage Optimizations Unlocked by Step 0

1. **Quick Win #1 (Col-Major `ffn_down`):** Keep `chunk_rows = H / n_threads` (eliminating 8× redundant sparse column scans -> `-5.4 ms/tok` immediately), OR accumulate multiple active columns into YMM registers per `64`-row block (replacing `688K` memory RMWs with register accumulation), OR fuse row-major `Q4_REPACK` `dot2` (`8.17 ms` even at 100%, and `~4.1 ms` if combined with **Exp M2** channel selection before `gate+up`!).
2. **Quick Win #2 (Row-Major `Q4_REPACK` `dot2`):** Add full-row prefetch (`+128 B` stride across `rb`, `-18.6%` measured) + memoize `asi_cpu_has_avx2_fma_f16c()` + widen group size / share FP32 scales across 128/256 elements (or reduce `vpmaddubsw` / `_cvtsh_ss` overhead per 34B). Even fixing prefetch + col-major chunking/register-accum projects a drop from `73.1 ms` (`13.7 tok/s`) down toward `~55–58 ms` (`~17–18 tok/s` pure `B=1`, `~22–26+ tok/s` with `B<=3` spec), **making `Q4_REPACK` strictly faster than `Q6_K`** with `0.0` extra quality loss!
