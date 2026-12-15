# ASI Inference Decode & Prefill Dataflow Diagrams

**Scope:** Source-verified execution flow of the ASI C11 runtime (`liblila_asi.so`, `lila-asi-cli`, `asi_backend.py`) vs. E08 standalone `O_DIRECT` streaming and E09 standalone bare-metal MLP. Every symbol, branch condition, and memory transfer path below was verified directly in `source/engine/`.

---

## 1. End-to-End Invocation & Dispatch (`lila_asi_open` -> `lila_asi_eval_*`)

```mermaid
flowchart TD
    Host["Python Host (source/src/core/asi_backend.py)<br/>or C11 CLI (asi/asi_v2_cli.c)"]
    Open["lila_asi_open()<br/>POSIX: open(O_RDONLY) -> fstat -> mmap(PROT_READ, MAP_PRIVATE) -> madvise(MADV_HUGEPAGE)<br/>Win32: CreateFileA -> CreateFileMappingA -> MapViewOfFile"]
    Val["asi_v2_validate_memory()<br/>Non-bulk sections CRC-64-ECMA verified;<br/>WEIGHTS/VISION/AUDIO/SIEVE_SKETCH lazy unless LILA_ASI_VERIFY_CRC=1;<br/>Optional Ed25519 signature check"]
    Create["lila_asi_session_create()<br/>Creates AsiThreadPool (if n_threads > 1, NO CPU affinity pinning)<br/>Auto-RAM stream_evict = 1 iff weights_bytes > 70% avail RAM / RAM_BUDGET_MB"]
    Disp{"asi_arch_find(arch_id)<br/>(asi_arch.c:6670)"}
    Qwen["g_asi_arch_hybrid_qwen35<br/>(arch_id = 2, asi_arch.c)"]
    Dense["g_asi_arch_dense_transformer<br/>(arch_id = 1,3,4,5, asi_dense.c)"]

    Host --> Open --> Val --> Create --> Disp
    Disp -->|"ASI_ARCH_HYBRID_QWEN35"| Qwen
    Disp -->|"DENSE_{LLAMA,GEMMA,QWEN2,QWEN3}"| Dense
```

---

## 2. Qwen3.5 Single-Token Decode Dataflow (`lila_asi_eval_token`)

### 2.1 Outer Decode Loop & Speculative Cache Gate

```mermaid
flowchart TD
    EvalTok["lila_asi_eval_token(session, token_id, pos, out_logits)"]
    SpecCheck{"g_e05_hook_fast_flag == 0<br/>AND s->speculative != 0?"}
    HitCheck{"pos == spec_start_pos + spec_cursor<br/>AND token_id == spec_tokens[spec_cursor]?"}
    AdvSpec["SPEC HIT:<br/>qwen35_advance_spec_deltanet(state_only=1)<br/>Replay ONLY conv1d+SSM state from spec_saved_qkv/a/b<br/>memcpy cached spec_logits -> out_logits (0 weight matmuls!)"]
    DraftCheck{"Draft match found?<br/>k <= 3 (Q6_K) or k <= 2 (Q4_REPACK)<br/>B = 1 + k"}
    SpecVerify["qwen35_forward_chunk_ex(B=1+k, spec_mode=1, spec_keep_state=1)<br/>Persist DeltaNet/KV ONLY for t=0;<br/>Run t=1..k in thread-local registers/scratch (zero rollback)"]
    FwdTok["qwen35_forward_token(s, token_id, pos, out_logits)<br/>Exact B=1 single-token decode path"]

    EvalTok --> SpecCheck
    SpecCheck -->|"No (E05 active or spec=0)"| FwdTok
    SpecCheck -->|"Yes"| HitCheck
    HitCheck -->|"Yes"| AdvSpec
    HitCheck -->|"No (miss or empty)"| DraftCheck
    DraftCheck -->|"k > 0"| SpecVerify
    DraftCheck -->|"k == 0"| FwdTok
```

### 2.2 Per-Layer Decode Dataflow Inside `qwen35_forward_token` (`139–140` Barriers/Token)

For Qwen3.5-0.8B (`H=1024`, `I=3584`, `V=248320`, `L=24`: **18 DeltaNet layers** + **6 Full-Attn layers** at indices `3,7,11,15,19,23`):

```mermaid
flowchart TD
    Start["asi_pool_begin(pool)<br/>lila_dequant_row(token_embd[token_id]) -> sc->x [1024 FP32]<br/>Prefetch layer 0 if stream_evict"]
    Loop{"For l = 0 .. 23"}
    PrefetchNext["If stream_evict: MADV_WILLNEED(layer l+1)"]
    InNorm["tid 0: rmsnorm(sc->x) -> sc->x_norm [1024 FP32]"]
    LayerKind{"lw->kind?"}

    %% DeltaNet branch
    DN_Q["Fused Input Quant:<br/>Q8_K (4*320B stack) if Q6_K/Q4_K<br/>OR Q8_64 (16*96B stack) if Q4_REPACK<br/>OR Q3 LUT if Q3_SPLITLUT"]
    DN_Proj["Barrier 1: matvec_fused_q8k_pool<br/>attn_qkv [1024->6144], attn_gate [1024->2048],<br/>ssm_alpha [1024->16], ssm_beta [1024->16]"]
    DN_Conv["Barrier 2: asi_conv1d_worker (AVX2 8-ch)<br/>Shift conv_state[3 x 6144 FP32] (R/W persistent state)<br/>Compute 4-tap conv + SiLU -> sc->qkv [6144]"]
    DN_SSM["Barrier 3: asi_deltanet_worker (B=1 sequential, NO ChunkWY)<br/>Claim 16 heads atomically; L2-norm Q,K; exp(a*dt), sigmoid(beta)<br/>4-row AVX2 R/W over ssm_state[16 x 128 x 128 FP32] (1.0 MiB/layer)<br/>Gated RMSNorm(ssm_norm) * SiLU(z) -> sc->attn_out [2048]"]
    DN_Out["Barrier 4: matvec_tensor_pool(ssm_out [2048->1024]) -> sc->proj_out<br/>tid 0: sc->x += sc->proj_out"]

    %% Full-Attn GQA branch
    FA_Proj["Barrier 1: matvec_fused_q8k_pool<br/>attn_q [1024->4096 (Q+gate)], attn_k [1024->512], attn_v [1024->512]"]
    FA_K["tid 0: K-Norm + NeoX partial RoPE (64 of 256 dims)<br/>Convert K,V FP32->FP16 (_mm256_cvtps_ph) -> k_cache[pos], v_cache[pos]"]
    FA_GQA["Barrier 2: asi_full_attn_batch_worker (B=1, n_kv=2 < n_threads=4 -> per-Q-head loop)<br/>Q-Norm + RoPE -> stream FP16 k_cache[0..pos], v_cache[0..pos]<br/>On-the-fly _mm256_cvtph_ps + FMA -> softmax -> accum -> * sigmoid(gate)"]
    FA_Out["Barrier 3: matvec_tensor_pool(attn_output [2048->1024]) -> sc->proj_out<br/>tid 0: sc->x += sc->proj_out"]

    %% FFN block
    PostNorm["tid 0: rmsnorm(sc->x) -> sc->x_norm [1024 FP32]"]
    FFN_Up["Barrier 5/4: matvec_fused_q8k_pool(ffn_gate, ffn_up [1024->3584 x 2])<br/>Fused in-cache SiLU(gate)*up -> sc->ffn_gate [3584 FP32]"]
    FFN_Down{"ffn_down is<br/>COL_MAJOR Q4_REPACK?"}
    FFN_Sparse["Barrier 6/5: matvec_q4_col_major_pool<br/>512-bucket histogram top-K (50% in fast) -> active_cols<br/>Column-wise FP32 AXPY (NO Q8 quant, _mm256_fmadd_ps RMW on sc->proj_out)"]
    FFN_Dense["Barrier 6/5: matvec_tensor_pool(ffn_down [3584->1024]) -> sc->proj_out"]
    ResEvict["tid 0: sc->x += sc->proj_out<br/>If stream_evict: MADV_DONTNEED(interior pages of layer l)"]

    %% Output Head
    OutNorm["tid 0: rmsnorm(sc->x, output_norm) -> sc->x_norm [1024 FP32]"]
    HeadDisp{"s->lmhead_idx && s->lmhead_ws<br/>(requires H == 1024!)?"}
    E05Check{"g_e05_hook_fast_flag != 0?"}
    E05Disp["E05 Intercept (e05_bridge.c):<br/>skip_lm_head -> return 0 | n_legal <= sparse_limit -> sparse dot<br/>else Sieve + asi_grammar_mask_logits"]
    Sieve["Sieve 2-Stage (lila_lhc_forward_pool):<br/>1) Walsh-Hadamard rotate + LUT<br/>2) Stage-1 1-bit/2-bit tile scan (30.79 MiB sketch, 248,320 rows) -> Top-K=2048 heap<br/>3) Stage-2 exact quantized dot on Top-K rows only"]
    ExactHead["Exact Full-Vocab Matvec (matvec_tensor_pool)<br/>All 248,320 rows of tied token_embd [Q6_K, 198.93 MiB]"]
    End["asi_pool_end(pool) -> return out_logits[248320]"]

    Start --> Loop
    Loop -->|"l < 24"| PrefetchNext --> InNorm --> LayerKind
    LayerKind -->|"DeltaNet (18 layers)"| DN_Q --> DN_Proj --> DN_Conv --> DN_SSM --> DN_Out --> PostNorm
    LayerKind -->|"Full Attn (6 layers)"| FA_Proj --> FA_K --> FA_GQA --> FA_Out --> PostNorm
    PostNorm --> FFN_Up --> FFN_Down
    FFN_Down -->|"Yes (v26_r4)"| FFN_Sparse --> ResEvict
    FFN_Down -->|"No (Q6_K)"| FFN_Dense --> ResEvict
    ResEvict --> Loop
    Loop -->|"l == 24"| OutNorm --> HeadDisp
    HeadDisp -->|"Yes"| E05Check
    HeadDisp -->|"No (exact / H!=1024)"| ExactHead --> End
    E05Check -->|"Yes"| E05Disp --> End
    E05Check -->|"No"| Sieve --> End
```

---

## 3. Qwen3.5 Prefill (`n_tokens > 1`) & BLIS / ChunkWY-16 Path

```mermaid
flowchart LR
    BIn["lila_asi_eval_batch / eval_embd<br/>Chunks of B <= 512 tokens"]
    Embd["Token dequant (parallel B>=16)<br/>or memcpy input_embds -> xb[B, H]"]
    Gate{"!fp32_ref AND B >= 96<br/>AND Q6_K/Q4_REPACK/Q3_SPLITLUT?"}
    BLIS["BLIS 6x16 L1-Blocked GEMM<br/>Stack Bp[256x16] = 16 KiB FP32<br/>15 YMMs (zero spills), NO Q8 quant"]
    E07Q["Batched Q8_64 (1xB/2+2) or Q8_K (2x4)<br/>Note: Q4_K always uses Q8_K, NOT BLIS"]
    DN{"B >= 16 AND<br/>ChunkWY enabled?"}
    CWY["asi_deltanet_chunkwy16_l1()<br/>28.31 KiB stack (AsiChunkWy16Scratch)<br/>4x4-tile L1 recurrence + WY update"]
    SeqDN["4-row AVX2 sequential recurrence<br/>(stack ~68.25 KiB)"]
    FFNPre["Prefill FFN Down:<br/>ALWAYS DENSE (keep_frac=1.0) unless spec_mode=1"]

    BIn --> Embd --> Gate
    Gate -->|"Yes"| BLIS
    Gate -->|"No"| E07Q
    BLIS --> DN
    E07Q --> DN
    DN -->|"Yes"| CWY --> FFNPre
    DN -->|"No"| SeqDN --> FFNPre
```

---

## 4. Dense Transformer Dataflow (`asi_dense.c` — Llama / Gemma / Qwen2 / Qwen3)

```mermaid
flowchart TD
    DStart["dense_forward_token(s, token_id, pos, out_logits)<br/>Wait-free pool begin -> dense_lookup_embed -> sc->x [H]"]
    DLoop{"For l = 0 .. n_layers - 1"}
    DInNorm["dense_rmsnorm(attn_norm_f32) -> sc->x_norm"]
    DQKV["dense_matmul_multi({attn_q, attn_k, attn_v} or fused attn_qkv)<br/>Dispatches Q8_K (Q4_K/Q6_K) | Q8_64 (Q4_REPACK) | Q3_LUT | FP32 dot (Q8_0/F16/BF16)"]
    DKVPage["Coordinator: dense_kv_ensure_pages(32-token lazy K/V pages)<br/>K-Norm (opt) + RoPE (9 scaling modes) + Store KV (FP16 | Q8_0 | Q4_0)"]
    DGQA["dense_gqa_attn_worker (Online Flash-Softmax)<br/>Tiled 4-tok x n_rep (or per-head if B=1 & n_kv < n_threads)<br/>FP16: dequant K,V -> FP32 | Q8_0/Q4_0: dense_dot_q8_0/q4_0 -> dense_accum_v_*"]
    DO["dense_matmul_multi(attn_output) + opt attn_post_norm (Gemma2) + residual"]
    DFFN["dense_rmsnorm(ffn_norm) -> dense_matmul_multi(gate, up, act=SiLU|GELU)<br/>-> dense_matmul_multi(ffn_down) [incl. col-major Q4_REPACK dense keep=1.0]<br/>+ opt ffn_post_norm + residual -> opt stream_evict"]
    DHead["output_norm -> dense_eval_lm_head()<br/>Hooked to Sieve ONLY if (H == 1024 && n_threads=1 bug!), else full dense_matmul_multi"]

    DStart --> DLoop
    DLoop --> DInNorm --> DQKV --> DKVPage --> DGQA --> DO --> DFFN --> DLoop
    DLoop -->|"done"| DHead
```

---

## 5. Standalone Storage / Zero-OS Experiments (NOT in Production Runtime)

```mermaid
flowchart LR
    subgraph E08E["Exp 8E Standalone (exp8e_ultrascale_stream.c)"]
        E8File["SSD Backing File<br/>open(O_RDONLY | O_DIRECT)"] --> E8Async["AsyncIoEngine pthread<br/>blocking pread() into 4KB-aligned<br/>double buffers slot[0]/slot[1]"]
        E8Async --> E8Comp["3-Thread Compute Pool<br/>Q4_Repack GEMV/GEMM (synthetic PRNG)<br/>Overlap on B=32 (101.5%), IO-bound on B=1 (0.463 GB/s)"]
    end

    subgraph E09["Exp E09 Bare-Metal / MCU (asi_mcu.c + e09_bare_metal/)"]
        E9Rom[".rodata e09_asi_cart[1280]<br/>(2-layer F32 MLP 8->16->4)<br/>NO storage driver, CRC-64-XZ mismatch"] --> E9Arena["Static .bss AsiMcuArena (4 KiB)<br/>Zero malloc, zero SIMD, scalar F32/Q8_0/Q4_0<br/>MB2 ELF lacks 32->64b trampoline"]
    end
```
