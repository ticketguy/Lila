# ASI Execution Metrics Table (`B=1` Decode & Batched Prefill)

All tensor dimensions, byte sizes, quantization formats, and kernel names below are verified directly against `models/lila_qwen35_08b_trained.asi` (`Q6_K`), `models/lila_qwen35_08b_v26_r4.asi` (`Q4_REPACK` + `SIEVE_SKETCH`), `source/engine/asi/asi_arch.c`, `source/engine/asi/asi_dense.c`, `source/engine/asi/lila_lm_head_candidate.c`, `source/engine/runtime/q4k.h`, and `source/engine/asi/asi_mcu.c`.

Where fine-grained per-operator timing/bandwidth was **not** directly measured in this session, it is explicitly marked `unknown (pending Exp M1)`.

---

## 1. Qwen3.5-0.8B Per-Token Decode Workload (`B=1`, `lila_asi_eval_token` -> `qwen35_forward_token`)

Model geometry from `ASI_SEC_MODEL_CONFIG`: `n_layers=24` (`18` DeltaNet + `6` Full-Attn GQA at indices `3,7,11,15,19,23`), `H=1024`, `I=3584`, `V=248320`, `n_heads=8`, `n_kv_heads=2`, `head_dim=256`, `rope_dim=64`, `ssm_inner_size=2048`, `ssm_group_count=16`, `ssm_state_size=128`, `ssm_conv_kernel=4`, `ssm_time_step_rank=16`.

| Operation | Input Dims | Weight Dims | Output Dims | Weight Precision | Arithmetic & Active Kernel | Weight/State Bytes Read (`Q6_K` / `Q4_REPACK`) | Scratch/State Bytes Written | Execution Location | Evidence |
|---|---|---|---|---|---|---|---|---|---|
| **Token Embedding Lookup** | `[1]` (`int32`) | `[248320, 1024]` row slice | `[1, 1024]` (`FP32`) | `Q6_K` (`14u`, both models) | AVX2+F16C / scalar row dequant (`lila_dequant_row`) | `840 B` / `840 B` | `4,096 B` (`sc->x`) | RAM (mmap) -> Registers -> `sc->x` (tid 0) | `asi_arch.c:4742`; `q4k.h:3515` |
| **Input RMSNorm (×24)** | `[1024]` (`FP32`) | `[1024]` (`F32`) | `[1024]` (`FP32`) | `F32` | AVX2/FMA FP32 sum-of-squares + scale | `4,096 B` / layer (`98,304 B` total) | `4,096 B` / layer (`sc->x_norm`) | L1/RAM -> `sc->x_norm` (tid 0) | `asi_arch.c:402-477, 4755` |
| **DeltaNet: Activation Quantize (×18)** | `[1024]` (`FP32`) | — | `4×LilaQ8KBlock` or `16×LilaQ8_64Block` | `Q8_K` (`Q6_K`) / `Q8_64` (`Q4_REPACK`) | AVX2 absmax + `round`/`packs_epi16` | `4,096 B` (`sc->x_norm`, L1d) | `1,280 B` (`Q8_K`) / `1,536 B` (`Q8_64`) on stack | L1d Stack (tid 0) | `asi_arch.c:4535-4545, 921-1032` |
| **DeltaNet: Fused QKV / Gate / Alpha / Beta (×18)** | `[1024]` | `qkv [6144,1024]` + `z [2048,1024]` + `a [16,1024]` + `b [16,1024]` | `[6144]`, `[2048]`, `[16]`, `[16]` | `Q6_K` vs. `Q4_REPACK` | `Q6_K`: `vpmaddubs`+`vpmaddwd` INT32->FP32 (`dot2`)<br>`Q4_REPACK`: `vpmaddubs`+`vpmaddwd` (`dot2`, 64-elem blk) | `6,908,160 B` (`6.59 MiB`) / `4,473,856 B` (`4.27 MiB`) per layer | `32,896 B` / layer (`qkv, z, alpha, beta`) | RAM (mmap) -> ThreadPool dynamic rows (`asi_arch.c:921`) | `asi_arch.c:4520-4547`; `q4k.h:872, 2868` |
| **DeltaNet: Conv1d + SiLU (×18)** | `[6144]` + `conv_state [3, 6144]` | `[4, 6144]` (`F32`) | `[6144]` + updated `conv_state [3, 6144]` | `F32` | AVX2 FMA 4-tap depthwise + fused `fast_silu` | `98,304 B` wt + `73,728 B` state / layer | `73,728 B` state + `24,576 B` `sc->qkv` | L2/RAM -> ThreadPool (`8-ch` chunks, `asi_conv1d_worker`) | `asi_arch.c:3161-3385, 4555` |
| **DeltaNet: Recurrent Update + Gated RMSNorm (×18)** | `qkv[6144], z[2048], alpha[16], beta[16]` | `ssm_a[16], dt.bias[16], ssm_norm[128]` (`F32`) + `ssm_state[16,128,128]` | `sc->attn_out [2048]` + updated `ssm_state` | `F32` state & params | L2-norm `Q,K` + rank-1 delta update (`4 v_dim rows` AVX2) + `rmsnorm * SiLU(z)` | `640 B` params + `1,048,576 B` (`1.0 MiB`) `ssm_state` / layer (`18.0 MiB` total) | `1,048,576 B` `ssm_state` + `8,192 B` `sc->attn_out` / layer | L2/RAM -> ThreadPool (`asi_deltanet_worker`, per-head) | `asi_arch.c:3901-4104, 4559` |
| **DeltaNet: Out-Proj + Residual (×18)** | `[2048]` | `[1024, 2048]` | `[1024]` (`sc->proj_out` -> `sc->x`) | `Q6_K` vs. `Q4_REPACK` | Quantize `2048` (`8×Q8_K` or `32×Q8_64`), `matvec_tensor_pool` (`dot2`) + FP32 add | `1,720,320 B` (`1.64 MiB`) / `1,114,112 B` (`1.06 MiB`) per layer | `4,096 B` `proj_out` + `4,096 B` `sc->x` / layer | RAM -> ThreadPool (`matvec_tensor_pool`), residual tid 0 | `asi_arch.c:4578-4582` |
| **Full-Attn: Fused Q(+Gate) / K / V Proj (×6)** | `[1024]` | `Q [4096,1024]`, `K [512,1024]`, `V [512,1024]` | `qg [4096]`, `k [512]`, `v [512]` | `Q6_K` vs. `Q4_REPACK` | Fused `matvec_fused_q8k_pool` (`dot2`) | `4,300,800 B` (`4.10 MiB`) / `2,785,280 B` (`2.66 MiB`) per layer | `20,480 B` (`qg, k, v`) / layer | RAM -> ThreadPool | `asi_arch.c:4604-4630` |
| **Full-Attn: K-Norm + NeoX RoPE + KV Store (×6)** | `k[512], v[512]` (`FP32`) | `k_norm [256]` (`F32`) | `k_cache[pos], v_cache[pos]` (`FP16`) | `F32` norm / `FP16` KV | RMSNorm + `rope_dim=64` rotation + `_mm256_cvtps_ph` | `1,024 B` norm / layer | `2,048 B` (`k_cache + v_cache` @ `pos`) / layer (`12 KiB/tok` total) | L1 -> RAM `kv_cache` (tid 0) | `asi_arch.c:4641-4665` |
| **Full-Attn: Q-Norm + RoPE + GQA + Output Gate (×6)** | `qg[4096]` + `k/v_cache[0..pos]` | `q_norm [256]` (`F32`) | `attn_out [2048]` (`FP32`) | `F32` norm / `FP16` KV | Per-Q-head loop (`n_kv=2 < 4T`): `_mm256_cvtph_ps` + FMA `QK^T` -> softmax -> `P*V` -> `* sigmoid(gate)` | `1,024 B` norm + `2,048 * (pos + 1) B` KV / layer | `8,192 B` `sc->attn_out` / layer | RAM (`kv_cache`) -> ThreadPool (`asi_full_attn_batch_worker`) | `asi_arch.c:4435-4490, 4667` |
| **Full-Attn: O-Proj + Residual (×6)** | `[2048]` | `[1024, 2048]` | `[1024]` (`sc->x`) | `Q6_K` vs. `Q4_REPACK` | `matvec_tensor_pool` (`dot2`) + FP32 add | `1,720,320 B` (`1.64 MiB`) / `1,114,112 B` (`1.06 MiB`) per layer | `8,192 B` (`proj_out + sc->x`) / layer | RAM -> ThreadPool, residual tid 0 | `asi_arch.c:4700-4704` |
| **Post-Attn RMSNorm (×24)** | `[1024]` | `[1024]` (`F32`) | `[1024]` (`sc->x_norm`) | `F32` | AVX2/FMA RMSNorm | `4,096 B` / layer (`98,304 B` total) | `4,096 B` / layer (`sc->x_norm`) | L1/RAM -> tid 0 | `asi_arch.c:4767-4769` |
| **FFN: Gate + Up + Fused SiLU*up (×24)** | `[1024]` | `gate [3584,1024]`, `up [3584,1024]` | `ffn_gate [3584]` (`SiLU(g)*u`), `ffn_up [3584]` | `Q6_K` vs. `Q4_REPACK` | Quant `x_norm` once -> fused `matvec_fused_q8k_pool` (`apply_silu_mul=1`) | `6,021,120 B` (`5.74 MiB`) / `3,899,392 B` (`3.72 MiB`) per layer | `28,672 B` (`ffn_gate + ffn_up`) / layer | RAM -> ThreadPool (32-row chunks) | `asi_arch.c:4777-4804` |
| **FFN: Down-Proj + Residual (×24)** | `[3584]` | `[1024, 3584]` (`Q6_K` row-maj OR `Q4_REPACK` col-maj) | `[1024]` (`sc->proj_out` -> `sc->x`) | `Q6_K` vs. `Q4_REPACK` (`COL_MAJOR`) | `Q6_K`: `quantize_vec_q8k` + `dot2` (`vpmaddubs`)<br>`Q4_REPACK`: `asi_select_topk_abs_cols` (50% in `fast`, 100% in `exact`) + **FP32 col-wise AXPY** (`q4_repack_col_major_matvec_range`, NO Q8 quant) | `Q6_K`: `3,010,560 B` (`2.87 MiB`) / layer<br>`Q4_REPACK` (`fast` 50%): `974,848 B` (`0.93 MiB`) / layer (`1.86 MiB` @ 100%) | `4,096 B` `proj_out` + `4,096 B` `sc->x` / layer | RAM -> ThreadPool (`128`-row disjoint slices, `matvec_q4_col_major_pool`) | `asi_arch.c:4805-4817`; `q4k.h:3077-3248` |
| **Final RMSNorm (×1)** | `[1024]` | `[1024]` (`F32`) | `[1024]` (`sc->x_norm`) | `F32` | AVX2/FMA RMSNorm | `4,096 B` | `4,096 B` | L1/RAM -> tid 0 | `asi_arch.c:4824-4825` |
| **LM Head (`fast`: Sieve Stage 1+2)** | `[1024]` | Sketch `[248320×128B + 248320×2B]` + Top-`2048` rows of `token_embd` | `[248320]` (`FP32` top-K valid, others `-1e30f`) | 1-bit Walsh-Hadamard sketch + `Q6_K` exact | FWHT + 8×POPCNT/XOR score -> min-heap `K=2048` -> `q6k_dot2_q8k_avx2` on `K=2048` rows | `32,281,600 B` sketch (`30.79 MiB`) + `1,720,320 B` Stage-2 (`1.64 MiB`) = **`32.43 MiB`** | `993,280 B` (`out_logits`) + `~475 KiB` `ws` | RAM -> ThreadPool (`lila_lhc_forward_pool`) | `lila_lm_head_candidate.c:900-1530`; `asi_arch.c:4834` |
| **LM Head (`exact`: Full Vocab)** | `[1024]` | `token_embd [248320, 1024]` | `[248320]` (`FP32`) | `Q6_K` (both models!) | Full `matvec_tensor_pool` (`q6k_dot2_q8k_avx2`) | `208,588,800 B` (**`198.93 MiB`**) | `993,280 B` (`out_logits`) | RAM -> ThreadPool (`matvec_tensor_pool`) | `asi_arch.c:4837` |
| **Per-Operator Measured Latency / GB/s (`B=1`, `2T` warm)** | — | — | — | — | `exp_m1_profiler.c` (24 warm toks, decimal GB/s) | See **Section 6** below (`Q6_K`: `66.79 ms` / `14.97 tok/s` @ `6.62 GB/s`; `Q4_REPACK`: `73.06 ms` / `13.69 tok/s` @ `3.76 GB/s`) | — | — | [EXP_M1_ROOFLINE_REPORT.md](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_m1_roofline/EXP_M1_ROOFLINE_REPORT.md) |

---

## 2. Qwen3.5-0.8B Per-Token Aggregate Totals (`B=1` Decode)

| Metric (per generated token at `pos=0..2047`) | `lila_qwen35_08b_trained.asi` (`Q6_K`, `fast`) | `lila_qwen35_08b_trained.asi` (`Q6_K`, `exact`) | `lila_qwen35_08b_v26_r4.asi` (`Q4_REPACK`, `fast`) | `lila_qwen35_08b_v26_r4.asi` (`Q4_REPACK`, `exact`) |
|---|---|---|---|---|
| **24-Layer Body Weights Read** | `410,193,664 B` (`391.19 MiB`) | `410,193,664 B` (`391.19 MiB`) | `242,955,520 B` (`231.70 MiB`) | `266,351,872 B` (`254.01 MiB`) |
| **LM Head + Emb Lookup Read** | `34,002,760 B` (`32.43 MiB`) | `208,589,640 B` (`198.93 MiB`) | `34,002,760 B` (`32.43 MiB`) | `208,589,640 B` (`198.93 MiB`) |
| **Total Static Model Bytes Read** | **`444,196,424 B` (`423.62 MiB`)** | **`618,783,304 B` (`590.12 MiB`)** | **`276,958,280 B` (`264.13 MiB`)** | **`474,941,512 B` (`452.94 MiB`)** |
| **DeltaNet Persistent State Read + Write** | `20.20 MB` read + `20.20 MB` write (`38.53 MiB` R+W) | `20.20 MB` read + `20.20 MB` write (`38.53 MiB` R+W) | `20.20 MB` read + `20.20 MB` write (`38.53 MiB` R+W) | `20.20 MB` read + `20.20 MB` write (`38.53 MiB` R+W) |
| **Full-Attn KV Cache Traffic (`pos = P`)** | `12.0 KiB * (P + 1)` R + `12 KiB` W | `12.0 KiB * (P + 1)` R + `12 KiB` W | `12.0 KiB * (P + 1)` R + `12 KiB` W | `12.0 KiB * (P + 1)` R + `12 KiB` W |
| **Total DRAM Weight+State Traffic (`pos=32`)** | `~462.5 MiB/tok` | `~629.0 MiB/tok` | `~303.0 MiB/tok` | `~491.9 MiB/tok` |
| **ThreadPool Barriers / Token** | `140` (Sieve = 2) | `139` (exact = 1) | `140` (Sieve = 2) | `139` (exact = 1) |

*(Notice the exact anomaly highlighted for **Exp M1**: in `fast` mode at `B=1`, `v26_r4` reads `~159.5 MiB` fewer bytes per token (`303 MiB` vs `462.5 MiB`), yet measured steady decode is historically ~22.87 vs 23.39 tok/s — and in our cold-run `LILA_ASI_PROFILE=1` at 2T (`spec=0`), steady `pos=33..36` showed `dn_proj` clearly faster on `v26_r4` [`15.9–26.7 ms` vs `25.5–44.7 ms`] while `ffn` remained nearly identical [`28.3–48.0 ms` vs `31.0–50.8 ms`]!)*

---

## 3. Batched Prefill (`n_tokens = B > 1`, `qwen35_forward_chunk_ex`)

| Operation | Activation Threshold | Blocking / Kernel | Precision | Temp Scratch Allocation | Evidence |
|---|---|---|---|---|---|
| **BLIS `6x16` L1-Blocked Matmul** | `B >= 96` (`LILA_ASI_BLIS_MIN_TOKENS`), row-major `Q6_K`/`Q4_REPACK`/`Q3_SPLITLUT`, AVX2+FMA+F16C | `MR=6, NR=16, KC=256` (`128` for `Q3_SPLITLUT`); `15` YMMs (zero spills); FP32 FMA (`_mm256_fmadd_ps`) | Input `FP32`, Weights dequantized to `FP32` in L1 (`Bp[256*16]`) | `16 KiB` stack `Bp` per thread (`asi_arch.c:1800`); zero Q8 alloc | `asi_arch.c:1583-1955` |
| **Q8_K Batched Matmul (`Q4_K`, `Q6_K`, `B < 96`)** | `Q4_K` always; `Q6_K` when `B < 96` | `lila_q6k_2xK_reg_avx2` (`B<=4`) or pre-unpacked `4x2` (`B>=16, bpr<=16`) | `Q8_K × Q6_K/Q4_K` INT32->FP32 | Persistent `sc->qx_h`; stack `sv[2][4][8]` / `tile_out` (`18+ YMMs`, spills) | `q4k.h:1047-2032` |
| **E07 Batched Matmul (`Q4_REPACK`, `B < 96`)** | `Q4_REPACK` when `B < 96` | `q4_repack_dot_1xB_q8_avx2` (`B<=3`, splits `4->2+2`), `LilaQ8_64Block` | `Q8_64 × Q4_REPACK` (`vpmaddubsw`) | Stack `stack_qx[128]` -> **heap `lila_q8_64_alloc`/`free` when `B * ceil(cols/64) > 128`** (`B >= 9` at `H=1024`) | `asi_arch.c:1525-1579`; `q4k.h:2911-3070` |
| **`Q3_SPLITLUT` Batched Matmul (`B < 96`)** | `Q3_SPLITLUT` when `B < 96` | `q3_splitlut_tile_simd` (`vpshufb`) | `3.125 bpw` + `1552 B` LUT | **Unconditional per-call heap `asi_aligned_alloc`/`free`** for `q3_luts` | `asi_arch.c:1553-1579` |
| **ChunkWY-16 DeltaNet Prefill** | `B >= 16` (`LILA_ASI_CHUNKWY=auto` ON), `k=v=128`, `!spec_keep_state` | `asi_deltanet_chunkwy16_l1` (WY factor + 16-tok chunk update) | `FP32` | **`28,992 B` (`28.31 KiB`) stack** (`AsiChunkWy16Scratch`), zero heap | `asi_arch.c:3411-3863` |
| **Full-Attn GQA Batch** | `B >= 2`, `hd <= 256, n_rep <= 8`, AVX2+F16C | `4-token x n_rep` KV-shared online softmax | `FP32` Q/O, `FP16` K/V | `~82.25 KiB` stack + prealloc `thread_scores_blk` | `asi_arch.c:4199-4414` |
| **Prefill `ffn_down` (`Q4_REPACK` col-maj)** | `spec_mode == 0` | Dense (`keep_frac = 1.0f`) token loop | `Q4_REPACK` col-major FP32 AXPY | Stack `active_cols` | `asi_arch.c:5318-5328, 1981-1988` |

---

## 4. Dense Transformer (`asi_dense.c`) & E09 Bare-Metal (`asi_mcu.c`) Summary Metrics

| Path | Key Geometry / State | Arithmetic & Precision | Notable Characteristics / Bottlenecks | Evidence |
|---|---|---|---|---|
| **Dense Transformer (`asi_dense.c`)** | All `L` layers have GQA KV cache (`32-token` lazy pages) | Weights: `Q4_K`/`Q6_K` (`Q8_K`), `Q4_REPACK` (`Q8_64`), `Q3_SPLITLUT`, `Q8_0`/`F16`/`BF16` (**FP32 dot**). KV: `FP16` (`_mm256_cvtps_ph` / `cvtph_ps`) or `Q8_0` (`dense_dot_q8_0` via `vpmaddubsw`) or `Q4_0`. | `dense_matmul_multi` supports fused biases + SiLU/GELU; Sieve hook in `lila_asi.c:196,243` hardcodes `H==1024` AND `n_threads=1`; no live dense model on disk (`unknown` runtime ms). | `asi_dense.c:900-1850`; `lila_asi.c:196,243` |
| **E09 Bare-Metal (`asi_mcu.c`)** | Strictly N-layer MLP (`fc0..fc{n-1}`, max `32` layers); no attention/KV/SSM | Pure scalar C11 (`F32`, `Q8_0` scalar, `Q4_0` scalar); zero SIMD, zero threads | `asi_mcu_crc64` (CRC-64-XZ) fails on production ECMA-182 `.asi` cartridges; `e09` MB2 ELF lacks 32->64b trampoline; never booted. | `asi_mcu.c:54-68, 326-634`; `E09_BARE_METAL_REPORT.md` |

---

## 5. Observed `LILA_ASI_PROFILE=1` Baseline (Unmodified `lila-asi-cli`, 2 Threads, Broadwell i5-5300U)

Directly captured from `./lila-asi-cli <model> --bench -n 6 -t 2 --mode fast` (`LILA_ASI_SPECULATIVE=0` env overridden, though `--mode fast` re-enabled `spec=1` in `apply_mode_env`, so `pos=32..36` ran single-token `qwen35_forward_token` and `pos=37` ran `B=3 spec=1`):

| Cartridge | Open + Sieve Init | Prefill (`32 tok`) | Single-Token Steady Range (`pos=33..36`) | Stage Ranges (`pos=33..36`, ms) | Note |
|---|---|---|---|---|---|
| **`lila_qwen35_08b_trained.asi` (`Q6_K`)** | `1985.9 ms` (`mmap=39.8 ms`, `build=1939.76 ms`, `+230.86 MiB` RSS) | `2678.57 ms` (`11.95 tok/s`) | `73.72 – 119.63 ms/tok` (`8.36 – 13.56 tok/s`) | `dn_proj=25.45–44.71`, `ssm=3.52–6.58`, `fa_proj=4.62–10.83`, `fa_gqa=0.20–3.84`, `ffn=32.36–50.80`, `norm=0.07–0.08`, `lm_head=5.70–12.73` | Overall bench decode avg (`6 tok` incl. spec): `114.09 ms/tok` (`8.77 tok/s`) |
| **`lila_qwen35_08b_v26_r4.asi` (`Q4_REPACK`)** | `241.3 ms` (`mmap=237.6 ms`, `build=0.00 ms`, `+0.00 MiB` extra RSS) | `10666.97 ms` (`3.00 tok/s`, cold faults) | `60.83 – 84.02 ms/tok` (`11.90 – 16.44 tok/s`) | `dn_proj=15.95–26.69`, `ssm=2.91–4.29`, `fa_proj=4.04–5.68`, `fa_gqa=0.17–0.34`, `ffn=28.32–48.00`, `norm=0.06–0.07`, `lm_head=7.06–14.69` | First token `pos=32` spiked `lm_head=347.74 ms` (cold `token_embd` faults). Notice `ffn` stays `28.3–48.0 ms`! |

---

## 6. Step 0 Measured Per-Operator Roofline & Storage `B_opt` (`Exp M1` + `Exp S1`)

Full tables in [EXP_M1_ROOFLINE_REPORT.md](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_m1_roofline/EXP_M1_ROOFLINE_REPORT.md) and [EXP_S1_STORAGE_REPORT.md](file:///wsl.localhost/Ubuntu-24.04/home/ticket/workspaces/lila/source/engine/experiments/exp_s1_storage_tile/EXP_S1_STORAGE_REPORT.md):

| Operator (`B=1`, `2T` warm, 24-tok mean) | MB/tok (`Q6_K`) | MB/tok (`Q4_REPACK`) | ms/tok (`Q6_K`) | ms/tok (`Q4_REPACK`) | GB/s (`Q6_K`) | GB/s (`Q4_REPACK`) |
|---|---:|---:|---:|---:|---:|---:|
| `DN qkv+gate+a+b` (quant+matvec) | `124.35` | `80.53` | `17.72` | `17.39` | `7.03` | **`4.67`** |
| `DN conv1d + ssm` (18L state R+W) | `42.17` | `42.17` | `3.54` | `3.98` | `11.91` | `10.59` |
| `DN ssm_out` (quant+matvec) | `30.97` | `20.05` | `4.18` | `4.53` | `7.52` | **`4.60`** |
| `FA q+k+v` + `attn_output` + `kv_gqa` | `36.13` | `23.40` | `5.14` | `5.74` | `~7.4` | **`~4.7`** |
| `FFN gate+up+SiLU*up` (quant+matvec) | `144.51` | `93.59` | `20.52` | `20.09` | `7.05` | **`4.71`** |
| `FFN down` (`Q6_K` vs `Q4R col 50%`) | `72.25` | `23.40` | **`8.79`** | **`14.66`** (`0.89 topk + 13.78 axpy`) | **`8.28`** | **`1.70`** |
| `lm_head Sieve (S1+S2)` | `34.00` | `34.00` | `6.64` | `6.41` | `5.12` | `5.30` |
| **TOTAL (`B=1` Decode)** | **`442.20`** *(wt+sketch)* | **`274.96`** *(wt+sketch)* | **`66.79`** (`14.97 tok/s`) | **`73.06`** (`13.69 tok/s`) | **`6.62`** | **`3.76`** |

- **Storage `B_opt` (`Exp S1`, `O_DIRECT`, `mincore()=0`):** Peak Seq = `505.36 MB/s` (`IDLE`, `2 MiB QD=8`) / `468.83 MB/s` (`SIMD`, `2 MiB QD=32`); **`B_opt = 64 KiB` (`IDLE`, `412.41 MB/s` = `81.6%` at `QD=32`)** and **`B_opt = 256 KiB` (`SIMD` concurrent AVX2 load, `444.14 MB/s` = `94.7%` mode seq / `87.9%` idle seq at `QD=32`)**.

