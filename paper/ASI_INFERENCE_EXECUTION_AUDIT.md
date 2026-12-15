# ASI Inference Execution Audit
## Reconstructing the CPU, RAM, and Storage Workload During Inference

**Date:** 2026-11-30  
**Scope:** Strictly source-level and implementation-level read-only audit of `/home/ticket/workspaces/lila/source/engine/` and `/home/ticket/workspaces/lila/models/`, verified on host Intel Core i5-5300U (Broadwell 2C/4T @ 2.30 GHz, AVX2+FMA+F16C, 64 KiB L1d / 512 KiB L2 / 3 MiB L3, 5.73 GiB RAM, WSL2).

---

## 1. Executive Summary

1. **What ASI actually runs in production (`liblila_asi.so`, `lila-asi-cli`):** A dependency-free C11 + SIMD (`AVX2+FMA+F16C` on x86_64, `NEON`/`DotProd` on ARM64, scalar portable) inference engine executing two architectural families dispatched via `asi_arch_find(arch_id)`:
   - **Hybrid Qwen3.5 (`asi_arch.c`):** 18 Gated DeltaNet recurrent layers + 6 Full-Attention GQA layers (e.g., Qwen3.5-0.8B). Single-token decode executes sequentially across layers with **139–140 thread-pool spin-sleep barriers per token**, streaming mapped weights (`mmap(MAP_PRIVATE)` + `MADV_HUGEPAGE`) from page cache / DRAM.
   - **Dense Transformer (`asi_dense.c`):** Standard LLaMA/Gemma/Qwen2/Qwen3 causal GQA models with 32-token lazy paged KV cache (`fp16`/`q8_0`/`q4_0`), 9 RoPE frequency-scaling modes, and fused-bias/activation projections.
2. **Where the bytes and time go on Qwen3.5-0.8B `B=1` decode:**
   - **Weights dominate DRAM traffic:** In `fast` mode (1-bit Walsh-Hadamard Sieve + 50% col-major sparse `ffn_down`), `lila_qwen35_08b_v26_r4.asi` (`Q4_REPACK`) reads **264.13 MiB** of static weights/sketches + **38.53 MiB** of DeltaNet state R+W (`~303 MiB/tok`), whereas `lila_qwen35_08b_trained.asi` (`Q6_K`) reads **423.62 MiB** weights + **38.53 MiB** DeltaNet R+W (`~462.5 MiB/tok`). Without Sieve (`exact` mode), the tied `token_embd` `lm_head` (`[248320, 1024]`, `Q6_K` = **198.93 MiB**) nearly doubles per-token traffic.
   - **Attention (`fa_gqa`) is negligible at normal context:** With only 6 Full-Attention layers and `n_kv_heads=2`, KV cache is just **12 KiB/token**, taking `< 1 ms` at short contexts (`0.17–0.99 ms` observed in `LILA_ASI_PROFILE=1`).
   - **FFN (`gate + up + down`) is the largest remaining body cost:** On `v26_r4.asi`, FFN accounts for `111.65 MiB` (`47.8%` of the 24-layer body in `fast` mode) and `28.32–48.00 ms` of decode latency (`~40–57%` of steady token time).
3. **Critical boundaries verified in code vs. claims/experiments:**
   - **No `O_DIRECT` / async disk scheduler in production:** `asi_v2.c` uses standard OS `mmap(PROT_READ, MAP_PRIVATE)` + `madvise(MADV_HUGEPAGE)` + conditional `MADV_WILLNEED`/`MADV_DONTNEED` (`LILA_ASI_STREAM_EVICT`). `Exp 8E`'s `O_DIRECT` + `pread()` + `AsyncIoEngine` double-buffering remains standalone in `experiments/e08_scale_multiarch/exp8e_ultrascale_stream.c`.
   - **No native `FP16` arithmetic anywhere, and LLM `Q8_0` weights run as `Q8_0 x FP32`:** Every `F16` and `BF16` weight and `FP16` KV entry is converted to `FP32` for math. `Q8_0 x Q8_0` (`vpmaddubsw`) exists **only** for Vision/Graph (`asi_kernels.c` with `LILA_ASI_VISION_FAST_Q8=1`, or ARM NEON) and Dense `Q8_0` KV cache (`asi_dense.c`), never for LLM weight matrices.
   - **E09 Bare-Metal is prototype-only and cannot boot or run transformers:** `asi_mcu.c` executes strictly single-threaded scalar MLPs (`fc0..fc{n-1}`), has a **CRC-64-XZ vs. ECMA-182 bug** that rejects all production `.asi` files, has **zero storage drivers**, and `asi_multiboot2.c` lacks a 32->64-bit trampoline/page-tables/GDT (guaranteed triple-fault on boot). Neither QEMU nor bare metal was ever executed.

---

## 2. Current Execution Architecture & Invocation Path

- **C11 ABI (`source/engine/asi/lila_asi.{h,c}`):** Exposes `lila_asi_open`, `lila_asi_session_create`, `lila_asi_eval_token` (dispatches to `handler->forward_speculative` if present, else `forward_token`), `lila_asi_eval_batch` (`forward_batch`), and `lila_asi_eval_embd` (`forward_embd`). Note: there are **no** functions named `lila_asi_eval` or `lila_asi_eval_tokens`.
- **Host Callers:**
  - `source/src/core/asi_backend.py`: Opens `liblila_asi.so` (or `_portable_{scalar,avx2}.so` / `.dll` selected via `_host_supports_avx2_fma_f16c()`) via `ctypes.CDLL`, manages RAM/disk `.asip` prefix snapshots, drives `lila_asi_eval_batch` for uncached suffixes, and loops `lila_asi_eval_token` + `lila_asi_sample`.
  - `source/engine/asi/asi_v2_cli.c`: Standalone C11 CLI (`./lila-asi-cli`), statically linked against `$(ASI_V2_LIB_OBJ)` (`Makefile:60-61`), despite header comments claiming `liblila_asi.so`.
- **Architecture Dispatch (`asi_arch.c:6670-6684`):**
  - `arch_id == 2` (`ASI_ARCH_HYBRID_QWEN35`) -> `g_asi_arch_hybrid_qwen35` (`asi_arch.c:6419-6436`).
  - `arch_id in {1, 3, 4, 5}` (`DENSE_LLAMA`, `DENSE_GEMMA`, `DENSE_QWEN2`, `DENSE_QWEN3`) -> `g_asi_arch_dense_transformer` (`asi_dense.c:3192-3205`).
- **Thread Pool (`asi_pool.h`):** Spawns `n_threads - 1` worker pthreads (`_beginthreadex` on Win32); caller runs as `tid=0`. Uses cache-line-aligned (`_Alignas(64)`) generation/completion atomics with adaptive spin-yield-sleep (`spin_limit=2048` when `n_threads <= phys_cores`, else `64`). **Important verified gaps:** `asi_pool.h` has **no** `asi_pool_run_range` symbol and executes **zero CPU affinity pinning** (`pthread_setaffinity_np`/`sched_setaffinity` absent engine-wide).

---

## 3. Production vs. Experimental Component Classification

Verified against `source/engine/Makefile`, `build_windows.py`, `build_arm64.py`, and symbol references in `source/engine/asi/`:

| Classification | Exact Files / Components | Runtime / Build Status |
|---|---|---|
| **(1) Production / Live Engine** | `asi_v2.{c,h}`, `asi_ed25519.{c,h}`, `asi_arch.{c,h}`, `asi_dense.{c,h}`, `lila_asi.{c,h}`, `lila_lm_head_candidate.{c,h}`, `asi_tokenizer.{c,h}`, `asi_kernels.{c,h}`, `asi_platform.h`, `asi_cpu.h`, `asi_pool.h`, `runtime/q4k.h`, `asi_v2_cli.c`, `tools/asi_convert.cpp`, `source/src/core/asi_backend.py` | Compiled into `liblila_asi.so`, `liblila_asi_portable_*.so`, `lila-asi-cli`, Windows `.dll`s, ARM64 `.so`s. Active by default (`Sieve`, `ChunkWY-16`, `BLIS 6x16`, `Q4_REPACK` col-major sparse `ffn_down`, Self-Speculation). |
| **(2) Integrated but Conditional / Separate Build Targets** | **Conditional in `liblila_asi.so`:** `asi_grammar_sparse.{c,h}` + `e05_bridge.c` (zero cost when `g_e05_hook_fast_flag==0`; triggers on `<tool_call>`), `asi_state_centric.{c,h}` + `asi_sc_internal.h` (Anchor E06 CoW/WAL on `cp_fork`/`wal_*`), `asi_vision.{c,h}` + `asi_graph.{c,h}` + `asi_pairing.{c,h}` (requires `.asiv` sidecar), `LILA_ASI_KV_QUANT`, `LILA_ASI_ROPE_SCALE_MODE`, `LILA_ASI_STREAM_EVICT` (auto ON if `weights > 70%` avail RAM).<br>**Separate Targets:** `asi_mcu.{c,h}` (`make mcu` -> `.o` only), legacy `lilavm.c`/`asi_runtime.c`/`runtime/*.c` (`lila-engine` / `lila-asi` only). | Linked conditionally or built only in secondary targets; **not** executed during standard text LLM decode unless triggered. |
| **(3) Standalone Experiments** | `experiments/e09_bare_metal/*` (`BOOTX64.EFI`, `asi_bare_metal.elf`, `exp9_phys_vs_mmap.c`), `experiments/e08_scale_multiarch/exp8e_ultrascale_stream.c` (`O_DIRECT` + `AsyncIoEngine`), `exp8c_moe_stream.c` (MoE + HotExpertLru), unpromoted `exp8a` sink-eviction & `exp8f` `ALiBi`, `experiments/e07_beyond_llama/*` (`roofline_probe.c`, `exp3_lut_gemv.c`), `experiments/{acna,cognitive_vm,...}`. | Independent binaries outside `liblila_asi.so`; zero calls from production runtime. |
| **(4) Design-Only / Future** | Perceptual World Engine L2-3, `Sensa` Vision bridge, `AVX-512` (kernels beyond `rmsnorm`)/`Vulkan`/`CUDA` backends, `z_cal=6.0` Sieve residual certificate, bare-metal NVMe/ATA/UEFI File Protocol storage drivers, 32->64-bit Multiboot2 kernel boot, 2-bit BitNet/QAT production cartridges. | Documentation/specification only; not implemented in C runtime. |

---

## 4. Full Decode Execution Trace (`n_tokens == 1`)

### 4.1 Qwen3.5 Hybrid (`lila_asi_eval_token` -> `qwen35_forward_speculative` -> `qwen35_forward_token`)

1. **Speculative Gate (`asi_arch.c:5666-5848`):** If `!g_e05_hook_fast_flag && s->speculative`:
   - *Cache Hit:* Advances **only** DeltaNet `conv1d + SSM` state from `spec_saved_{qkv,a,b}` (`state_only=1`, 0 GEMVs) and `memcpy`s cached `spec_logits`.
   - *Draft Proposal (`B = 1 + k`):* Caps `k <= 2` (`B <= 3`) if `s->has_q4_repack` (Broadwell 16-YMM register cap) else `k <= 3`, using `<think>` opener or prompt/history n-gram matching (`L=4,3` with `spec_cooldown` and `fail_hash`). Dispatches to `qwen35_forward_chunk_ex(..., spec_mode=1, spec_keep_state=1)` which persists state only for `t=0` and runs `t=1..k` in thread-local scratch (zero rollback on mismatch).
2. **Exact Single-Token Path (`qwen35_forward_token`, `asi_arch.c:4711-4850`):**
   - **Step 0 (`4733-4746`):** `asi_pool_begin(pool)` -> `lila_dequant_row(token_embd[token_id])` -> `sc->x [1024 FP32]`. If `stream_evict`, prefetches layer 0 (`MADV_WILLNEED`).
   - **Layer Loop `l = 0..23` (`4748-4821`):**
     - Lookahead prefetch layer `l+1` if `stream_evict`.
     - `tid 0`: `rmsnorm(sc->x, attn_norm) -> sc->x_norm`.
     - **If DeltaNet (`18` layers, `qwen35_step_deltanet`, `4503-4587`):**
       1. Input quant (`sc->x_norm` -> stack `Q8_K` or `Q8_64` or `Q3_LUT`) + **Barrier 1** (`matvec_fused_q8k_pool`) computing `qkv[6144]`, `z[2048]`, `alpha[16]`, `beta[16]`.
       2. **Barrier 2** (`asi_conv1d_worker`): shifts 3-slot `conv_state [3, 6144]` per channel, 4-tap AVX2 conv + fused `fast_silu` in-place on `sc->qkv`.
       3. **Barrier 3** (`asi_deltanet_worker`, `B=1`): **skips ChunkWY-16** (`B < 16`). Claims 16 heads dynamically; L2-normalizes `Q,K`; computes `g = exp(a * softplus(alpha + dt_bias))`, `beta = sigmoid(beta_raw)`; reads+decays+rank-1 updates `ssm_state [16 x 128 x 128]` 4 `v_dim` rows at a time in AVX2; applies `rmsnorm * fast_silu(z)` -> `sc->attn_out[2048]`.
       4. **Barrier 4** (`matvec_tensor_pool` `ssm_out [2048->1024]`) + `tid 0` residual `sc->x += sc->proj_out`.
     - **If Full-Attn GQA (`6` layers, `qwen35_step_full_attn`, `4589-4709`):**
       1. **Barrier 1** (`matvec_fused_q8k_pool`): `qg[4096]` (`q_h + gate_h`), `k[512]`, `v[512]`.
       2. `tid 0`: `K-Norm` + partial NeoX RoPE (`64` dims) + `_mm256_cvtps_ph` store into FP16 `k_cache[pos]`, `v_cache[pos]`.
       3. **Barrier 2** (`asi_full_attn_batch_worker`): Because `B=1` and `n_kv=2 < n_threads=4`, selects **per-Q-head loop** (`4435-4490`) so all 4 threads participate! Applies Q-Norm + RoPE -> streams FP16 `k_cache`/`v_cache[0..pos]` via `_mm256_cvtph_ps` + FMA -> softmax -> weighted V -> `* sigmoid(gate)`.
       4. **Barrier 3** (`matvec_tensor_pool` `attn_output [2048->1024]`) + `tid 0` residual.
     - **FFN (`4767-4817`):**
       - `tid 0`: `rmsnorm(sc->x, post_attn_norm) -> sc->x_norm`.
       - **Barrier 5/4** (`matvec_fused_q8k_pool`): computes `ffn_gate` and `ffn_up` (`[1024->3584]` each) and fuses `SiLU(gate)*up` in-cache (`fast_silu_mul_vec`).
       - **Barrier 6/5 (`ffn_down`):** On `Q4_REPACK` col-major (`v26_r4`), `matvec_q4_col_major_pool` runs `asi_select_topk_abs_cols` (512-bucket exponent histogram keeping `50%` largest `|ffn_gate|` in `fast` mode) and calls `q4_repack_col_major_matvec_range` (**no Q8 activation quant**, performs column-wise FP32 AXPY directly via `_mm256_fmadd_ps` across 128-row thread slices). On `Q6_K`, runs dense `matvec_tensor_pool` (`Q8_K x Q6_K` `dot2`).
       - `tid 0`: residual + optional `stream_evict` (`MADV_DONTNEED` interior pages of layer `l`).
   - **Final Head (`4823-4849`):** `tid 0` final `rmsnorm` -> if `s->lmhead_idx && s->lmhead_ws` (requires `H == 1024`), calls `lila_lhc_forward_pool`: checks `g_e05_hook_fast_flag` for E05 sparse `<tool_call>` intercept, else runs Sieve Stage-1 1-bit/2-bit Walsh-Hadamard sketch scan (`248,320` rows, `30.79 MiB`) -> Top-`2048` min-heap -> Stage-2 exact quantized dot (`1.64 MiB`). Otherwise runs exact `matvec_tensor_pool` (`198.93 MiB`). Finally `asi_pool_end(pool)`.

### 4.2 Dense Transformer (`dense_forward_token`, `asi_dense.c:2362-2555`)
Mirrors the unified GQA+FFN flow across all `L` layers via `dense_matmul_multi` and `dense_gqa_attn_worker`, adding support for optional QKV/O/FFN biases (`1064`), optional Gemma2 post-norms (`2495, 2545`), lazy 32-token KV pages (`dense_kv_ensure_pages`) storing `FP16`/`Q8_0`/`Q4_0`, and `dense_eval_lm_head` -> `s->lm_head_hook` (`dense_lhc_hook_cb`, **bug:** constructed with `n_threads=1` and `dispatch_fn=NULL` at `lila_asi.c:23,243`).

---

## 5. Prefill Execution Trace (`n_tokens > 1`)

Entry: `lila_asi_eval_batch` / `lila_asi_eval_embd` -> chunks up to `B <= batch_chunk_max` (`512`) inside `qwen35_forward_chunk_ex` (`asi_arch.c:5059-5420`):
1. **Batch Scratch:** `ensure_batch_scratch(s, B)` allocates/grows persistent FP32 token matrices + `qx_h` (`B * ceil(max_dim/256) * 320B`).
2. **BLIS `6x16` Prefill (`use_blis`):** Triggered when `!fp32_ref && B >= 96` (`blis_min_tokens`) on row-major `Q6_K`, `Q4_REPACK`, or `Q3_SPLITLUT` (note: **`Q4_K` has no BLIS support** and stays on `Q8_K`). Dequantizes `16 rows x 256 cols` (`16 KiB`) into stack `Bp[256*16]` (L1-resident) and runs a `6x16` FP32 FMA microkernel consuming **15 YMMs** with **zero Q8 quantization**.
3. **`E07` Sub-Threshold Prefill (`B < 96`):** `Q4_REPACK` uses `1xB` (`B<=3`, splitting `rem==4` into `2+2`) with stack `128`-block `Q8_64` (**overflows to heap `malloc`/`free` whenever `B >= 9` at `H=1024`**). `Q3_SPLITLUT` **always** allocates/frees `LilaQ3LutBlock` on the heap per call.
4. **ChunkWY-16 DeltaNet (`B >= 16`):** `asi_deltanet_chunkwy16_l1` (`3497-3829`) executes chunked WY DeltaNet updates inside **`28,992 B` (`28.31 KiB`)** L1 stack scratch (`AsiChunkWy16Scratch`, `_Static_assert < 32 KiB`), zero heap allocation. For `B < 16`, uses the 4-row AVX2 sequential recurrence (`~68.25 KiB` stack).
5. **Prefill FFN Down:** When `spec_mode == 0`, `Q4_REPACK` col-major runs **dense (`keep_frac = 1.0f`)**, looping over tokens without top-k column pruning.

---

## 6. Mathematical Operation Inventory & Kernel Precision (`runtime/q4k.h`, `asi_kernels.c`)

- **Supported Runtime Quant Formats (`q4k.h:2563-2579`):** `0u=F32` (32 bpw), `1u=F16` (16 bpw), `30u=BF16` (16 bpw), `2u=Q4_0` (18B/32 = 4.5 bpw), `8u=Q8_0` (34B/32 = 8.5 bpw), `12u=Q4_K` (144B/256 = 4.5 bpw), `13u=Q5_K` (176B/256 = 5.5 bpw), `14u=Q6_K` (210B/256 = 6.5625 bpw, or `LilaQ6KRepackedBlock` 288B = 9.0 bpw), `100u=Q4_REPACK` (34B/64 = 4.25 bpw), `101u=Q3_SPLITLUT` (3200B/64×128 = 3.125 bpw). Activation-only blocks: `LilaQ8KBlock` (320B/256), `LilaQ8_64Block` (96B/64), `LilaQ3LutBlock` (1552B/128).
- **Critical Integer-Dot vs. FP32 Split:**
  - `Q4_K`, `Q6_K` (with `Q8_K`) and row-major `Q4_REPACK` (with `Q8_64`) use `vpmaddubsw` (`_mm256_maddubs_epi16`) + `vpmaddwd` (`_mm256_madd_epi16`) -> INT32 -> FP32 accumulation (ARM64 uses `vdotq_s32` / `vmull_s8`).
  - Col-major `Q4_REPACK` (`ffn_down`), `BLIS 6x16`, `Q8_0` LLM weights, `F16`, and `BF16` all unpack/dequantize to **FP32** and execute `_mm256_fmadd_ps`.
  - `Q3_SPLITLUT` uses 16-entry `int8_t` LUTs + `_mm256_shuffle_epi8` (`vpshufb`).

---

## 7. Memory Hierarchy & Data-Movement Analysis

- **Registers (Broadwell 16-YMM Budget):**
  - `asi_kernel_6x16_f32_avx2` (BLIS): **15 YMMs** (`12 acc + 2 B + 1 A`), zero spills.
  - `asi_kernels.c` `6x2` (`Q8_0 x FP32`): **15 YMMs**, zero spills.
  - `q4_repack_dot_1xB_q8_avx2`: Hard-capped at `ASI_SPEC_MAX_BATCH_16YMM = 3` (`<= 11 YMMs`), cleanly fitting Broadwell.
  - `q6k_dot2_q8k_avx2`: **~16 YMMs** live (borderline at Broadwell ceiling).
  - `lila_q4k_2xK_reg_avx2` / `lila_q6k_2xK_reg_avx2` (`B <= 4`): Explicitly spill FP32 accumulators to stack `sv[2][4][8]` (`18+` live regs at `k=4`).
- **L1d (32 KiB/core) & L2 (256 KiB/core):**
  - `Bp[256*16]` = 16 KiB (L1d), `AsiChunkWy16Scratch` = **28,992 B = 28.31 KiB** (L1d), `x_pack[60][256]` = 60 KiB (`asi_kernels.c`, L2-resident).
  - **Uncached `CPUID` Trap (`asi_cpu.h:91-119`):** `asi_cpu_has_avx2_fma_f16c()` runs serializing `cpuid` + `xgetbv` without caching; `lila_quant_dot_fp32` for `Q8_0` calls it inside the **per-32-element block loop**!
- **DRAM & Session Workspace (Host `i5-5300U`):**
  - Measured DDR3L-1600 ceiling: `3.24 GB/s` (1T 4K), `5.25 GB/s` (2T 4K) / `5.73 GB/s` (2T THP), `6.50 GB/s` (4T 4K) / `9.48 GB/s` (4T THP), peaking at **`11.47 GB/s`** (4T THP `exp3_lut_gemv.c`). FP32 FMA compute peak: **`88.63 GFLOP/s`** (4T); Ridge Point: **`7.73–9.35 FLOP/Byte`**.
  - Qwen3.5 persistent state: `conv_state` (`1.27 MiB`) + `ssm_state` (`18.00 MiB`) = **`19.27 MiB`** fixed, independent of `n_ctx`; FP16 KV = **`12.01 KiB/token`** (`~96 MiB` at `8K`). Note: unused scratch `attn_scores` + `v_pred` are still allocated at init (`asi_arch.c:2752, 2755`).
- **Storage (`mmap` vs. `Exp 8E`):**
  - Production `asi_v2_open` relies strictly on POSIX `mmap(MAP_PRIVATE)` + `MADV_HUGEPAGE` + optional `MADV_WILLNEED`/`MADV_DONTNEED` (`stream_evict=1` only when weights > 70% available RAM; OFF on this 6 GiB laptop for 0.8B models).
  - Standalone `Exp 8E` measured WSL2 SSD throughput: Cold seq `O_DIRECT` **`0.463–0.485 GB/s`**, Cold random 4 MiB `O_DIRECT` **`0.367–0.425 GB/s`**, Warm page-cache `pread` **`3.451–5.920 GB/s`**. `mmap` + `MADV_DONTNEED` bounded RSS cleanly (`101.3 -> 146.0 -> 101.3 MiB`), while `Exp 8C` showed cold-fault MoE collapsed to `0.02–0.90 tok/s`.

---

## 8. INT8 (`Q8_0`/`Q8_K`) vs. `F16`/`BF16` Execution Analysis

1. **Zero Native FP16 Arithmetic:** Neither `ARMv8.2-FP16` (`vfmaq_f16`) nor `AVX-512 FP16` exists anywhere in `source/engine/`. All `F16` (`1u`) and `BF16` (`30u`) tensors and `FP16` KV cache values convert to `FP32` (`_mm256_cvtph_ps` or bit-shift) prior to `_mm256_fmadd_ps`. (Bug: BF16 AVX2 conversion in `q4k.h:3538,3671` is unnecessarily gated on `__F16C__`.)
2. **`Q8_K` is Activation-Only:** Never a weight format; `LilaQ8KBlock` (320B/256) pairs only with `Q4_K` and `Q6_K` weights.
3. **`Q8_0` (`34 B / 32 = 8.5 bpw`) Has 3 Divergent Paths:**
   - **LLM weights (`asi_arch.c`, `asi_dense.c`):** Dequantizes weights to `FP32` on the fly inside `lila_quant_dot_fp32` (with the uncached `cpuid` bug!) and runs FP32 FMA — **zero activation quantization, zero `vpmaddubsw`**.
   - **Vision/Graph (`asi_kernels.c`):** Defaults to L2-blocked `6x2` `Q8_0 x FP32` on x86 (`77 KiB` stack/thread); uses `vpmaddubsw` `4x2` `Q8_0 x Q8_0` ONLY if `LILA_ASI_VISION_FAST_Q8=1` on x86, or **unconditionally** on ARM NEON (ignoring the flag).
   - **Dense KV Cache (`asi_dense.c` when `LILA_ASI_KV_QUANT=q8_0`):** Quantizes Q to `Q8_0` and runs `dense_dot_q8_0` via `_mm256_abs_epi8` + `_mm256_sign_epi8` + `_mm256_maddubs_epi16`.
4. **Why `Q8_0` Loses on `B=1` LLM Decode:** At `8.5 bpw` (`2.0×` larger than `Q4_REPACK`'s `4.25 bpw`), `Q8_0` doubles DRAM bandwidth demand (`~6.2–8.05 GB/s` max on `vpmaddubsw` due to Broadwell Port-0 bottleneck), making `B=1` decode strictly slower than `Q4_REPACK`.

---

## 9. Zero-OS Execution Analysis (`Exp E09` & `asi_mcu.c`)

- **`asi_mcu.c` (`634` lines, standalone `make mcu`):** Pure `<stddef.h>`+`<stdint.h>` freestanding C11 using caller-supplied static `AsiMcuArena` bump allocation. Implements **only** scalar `F32`/`Q8_0`/`Q4_0` linear layers, `Conv1D`, `DepthwiseConv2D`, `LayerNorm`, `RMSNorm`, `Softmax`, and N-layer MLPs (`asi_mcu_eval_mlp_cart`). Missing: Transformers, attention, KV cache, DeltaNet, `Q4_K`/`Q6_K`/`Q4_REPACK`, SIMD, threads, tokenizer, Sieve, E05/E06.
- **Boot Targets (`e09_bare_metal/`):**
  - `BOOTX64.EFI` (PE32+): Embeds `1,280 B` MLP in `.rodata`, uses UEFI firmware's pre-initialized 64-bit mode, prints via `ConOut->OutputString`, times via `rdtsc`. Zero `BootServices`/storage/AVX2 init.
  - `asi_bare_metal.elf` (ELF64): **Broken MB2 entry** — declares `MULTIBOOT2_ARCH_I386 = 0` (enters 32-bit protected mode without paging) while `_start` executes 64-bit RIP-relative instructions with **no 32->64-bit trampoline, GDT, PML4/PDPT/PD page tables, or long-mode enable**. Guaranteed triple-fault on real hardware/QEMU.
- **CRC-64 Mismatch:** `asi_mcu_crc64` implements reflected **CRC-64-XZ** while `asi_v2.c` writes non-reflected **CRC-64-ECMA-182**, causing `verify_crc=1` to reject 100% of production `.asi` files.
- **Execution Verification Boundary:** Neither QEMU (`not installed`) nor real bare metal was ever executed; all E09 latency figures (`1.26–1.43 ms` MLP) come from Linux userspace `exp9_phys_vs_mmap.c`.

---

## 10. Identified Bottlenecks & Discrepancies

### Performance Bottlenecks (`B=1` & Prefill)
1. **Single-Channel DDR3 Bandwidth Ceiling (`5.73–11.47 GB/s`):** At `B=1` decode, `Q6_K` (`~462 MiB/tok`) is completely bandwidth-bound (`~40 ms/tok` floor at peak). Yet on `v26_r4.asi` (`Q4_REPACK`, `~303 MiB/tok`), observed `LILA_ASI_PROFILE=1` at 2T shows `dn_proj` improved (`16–27 ms` vs `25–45 ms`) while **`ffn` did NOT improve proportionally (`28.3–48.0 ms` vs `32.4–50.8 ms`)** — isolating **col-major `ffn_down` FP32 AXPY / `ffn_gate+up` `Q4_REPACK` unpacking** as the primary suspect for **Exp M1**.
2. **Thread-Pool Synchronization Overhead:** `139–140` barriers per token across 24 layers + small-row projections limit scaling from 1T->2T->4T.
3. **E07 Prefill Heap & Spill Traps:** `matmul_batch_e07_pool` spills `LilaQ8_64Block` to `aligned_alloc`/`free` on every call with `B >= 9` (`H=1024`), `Q3_SPLITLUT` always heap-allocates LUTs, and `lila_q6k_2xK_reg_avx2` spills registers at `B=4`.
4. **Sieve `H == 1024u` Hardcode:** Non-1024 models silently lose `~84%` `lm_head` byte reduction (`198.9 -> 32.4 MiB`).

### Top Verified Code-vs-Doc Discrepancies
- `asi_v2.h:69-79` `AsiV2QuantType` IDs conflict with GGML IDs used at runtime (`12=Q4_K, 14=Q6_K, 1=F16, 8=Q8_0`).
- `asi_arch.c:2890` & `lila_asi.c:196,204,224` hardcode `H==1024u` for Sieve despite Universal Sieve (`256..8192`) comments.
- `lila_asi.c:23,243` runs Dense Sieve single-threaded (`n_threads=1`).
- `asi_arch.c` `1185,2004,4540,4623,4796` (`q4k.h` as well) free `_aligned_malloc` (`lila_q8k_alloc`) with plain `free()` (Windows heap corruption).
- `asi_cpu.h:91` uncached `cpuid+xgetbv` runs per-block inside `Q8_0` inner loops.
- `asi_mcu.c:54` claims ECMA-182 CRC-64 but computes CRC-64-XZ; `asi_multiboot2.c` claims x86-64 boot without 32->64b switch.
- `asi_arch.c:3840` enables `ChunkWY-16` by default (`B>=16`) while `E08_EXPERIMENT_REPORT.md` claims it is unpromoted/off.

---

## 11. Unknowns & Open Questions (Summary of `ASI_AUDIT_GAPS.md`)
1. Exact per-operator ns & GB/s inside `Q6_K` vs. `Q4_REPACK` (`ffn_gate+up` vs. `ffn_down` sparse col-major AXPY vs. `Q8_64` quant vs. `Sieve S1/S2`) -> **Step 0 / Exp M1**.
2. Small-block random SSD `IOPS`/`p95` curve (`4 KiB..2 MiB` × `QD=1..32`) under CPU load -> **Exp S1**.
3. Empirical Dense Transformer (`Llama`/`Gemma`) `fp16`/`q8_0`/`q4_0` KV & prefill profile (no dense `.asi` on disk).
4. Hardware PMU counters (unavailable/restricted in WSL2 virtualized Hyper-V guest) and bare-metal UEFI/QEMU boot behavior.

---

## 12. Answer to the Final Research Question

> *Given the actual mathematical execution of ASI inference, what data must be available to the CPU, what computations must the CPU perform, what data movement is unavoidable, and which operations or data structures could theoretically be handled differently by a storage-side execution system?*

1. **Data that MUST be available to the CPU:**
   - Active layer's quantized weights for non-pruned channels (`attn_qkv`/`q/k/v`, `ssm_out`/`attn_output`, active `ffn_gate`/`up`/`down`), FP32 norm/conv/SSM scalars (`1.90 MiB`), DeltaNet recurrent `ssm_state` (`18.0 MiB`) & `conv_state` (`1.27 MiB`), Full-Attn KV history (`k_cache`/`v_cache`), and active `lm_head` candidate rows (Top-`K` rows + current token embedding).
2. **Computations the CPU MUST perform:**
   - Token-dependent nonlinear reductions (`RMSNorm`, `SiLU`, `softmax`, `softplus`, `exp`, L2 normalization, RoPE rotations), sequential DeltaNet recurrence updates over `ssm_state` (`S = g*S + beta*(v - S@k)*k^T`), attention `QK^T` / `P@V` over dynamic KV history, Top-K candidate selection (Sieve heap / FFN channel histogram), and final logit sampling.
3. **Unavoidable Data Movement:**
   - **Dynamic per-token activations (`x`, `qkv`, `ffn_gate`) & recurrent states (`19.27 MiB` DeltaNet + `12 KiB/tok` KV):** Even with zero-weight storage compute, token-specific intermediate vectors and recurrent state R+W must reside in CPU caches/RAM.
   - **Entropy floor of weight bits:** Information-theoretically, whichever weights actually participate in the token's computation (non-skipped FFN channels, active MoE experts, and Sieve Top-K vocab rows) must either cross the bus as compressed codes or already be consumed before crossing.
4. **Operations & Data Structures That Could Be Handled Differently by a Storage-Side Execution System (Co-Design Opportunities):**
   - **Coarse Filtering / Pre-Selection Before Bus Transfer:** Sieve Stage-1 (`30.79 MiB` 1-bit Walsh-Hadamard sketch scan -> `2048` integer token IDs) and FFN joint-sketch screening (`Exp M2`) depend only on the small `H=1024` FP32/1-bit query vector (`128 B`) broadcast to static weight/sketch pages, returning tiny sparse ID bitmasks instead of streaming `199 MiB` `lm_head` or dense FFN matrices across slow SATA/PCIe buses.
   - **Storage-Granularity (`B_opt`) Layout & Bit-Plane Separation (`Exp S2`/`S3`):** Replacing row-major OS-4K-agnostic layouts (which scatter small random reads across cold blocks, crashing `Exp 8C` to `0.02–0.90 tok/s`) with **`B_opt`-aligned contiguous weight tiles** and **MSB/LSB progressive bit-planes** (`Plane 0-1` 2-bit coarse weights first, reading `Plane 2-7` ONLY on tokens failing `Exp A1`'s `z_cal` confidence certificate) allows storage to transfer only minimal entropy per token.
   - **Offloading Stateless/Linear Projections to Near-Storage Compute:** Because weight matrices (`Q6_K`, `Q4_REPACK`, `Q3_SPLITLUT`) are strictly **read-only, token-independent, and inner-product linear** (`y = W * x`), broadcasting one `1 KiB–4 KiB` activation vector to storage-side dot engines turns `~243–590 MiB/tok` of downstream weight reads into `~32–64 KiB/tok` of upstream activation/partial-sum results — directly eliminating the `0.46 GB/s` SATA / `11.47 GB/s` DDR3 memory wall.
