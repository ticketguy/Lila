# Exp E04: Standard Dense Transformer Architecture Support for ASI (`dense_transformer`)

Isolated implementation and verification of `g_asi_arch_dense_transformer` in `source/engine/experiments/dense_transformer/`.
All production files (`source/engine/asi/liblila_asi.so`, `source/engine/asi/asi_arch.c`, `source/engine/runtime/q4k.h`) remain unmodified.

---

## 1. Read-Only Audit of `source/engine/asi/gguf_to_asi_v2.py`

Auditing `gguf_to_asi_v2.py`, `asi_v2.py`, `asi_v2.h`, `asi_v2.c`, and `asi_arch.c` against upstream `llama.cpp` GGUF conventions (`llama-arch.cpp`, `llama-model.cpp`, `models/{llama,gemma,gemma2,qwen2,qwen3}.cpp`) identified the following gaps:

1. **Quantization Enum Namespace Mismatch (`asi_v2.h:46-53` vs `gguf_to_asi_v2.py:137`)**:
   - `asi_v2.h` defines `AsiV2QuantType` (`ASI_QUANT_F32=0`, `ASI_QUANT_FIGINT4=1`, `ASI_QUANT_Q4_K=2`, `ASI_QUANT_Q6_K=3`, `ASI_QUANT_F16=4`, `ASI_QUANT_Q8_0=5`), whereas `gguf_to_asi_v2.py:137` writes raw GGML type IDs (`t.ggml_type`: `0=F32`, `1=F16`, `8=Q8_0`, `12=Q4_K`, `14=Q6_K`, `30=BF16`) into `AsiV2TensorEntry.quant_type`, and `asi_arch.c` dispatches on `12` (`Q4_K`) and `14` (`Q6_K`).
   - Additionally, `gguf_to_asi_v2.py:80` writes `md.get("general.file_type", 0)` into `AsiV2ModelConfig.default_quant_type` (a GGUF file-type enum, not `AsiV2QuantType` or `ggml_type`).
   - `dense_transformer` dispatches consistently on the GGML type IDs emitted by `gguf_to_asi_v2.py` (`0=F32`, `1=F16`, `8=Q8_0`, `12=Q4_K`, `14=Q6_K`, `30=BF16`).

2. **`rope_dim` Defaults to `0` (`gguf_to_asi_v2.py:70`)**:
   - Standard `llama`, `qwen2`, `qwen3`, `gemma`, and `gemma2` GGUFs commonly omit `{arch}.rope.dimension_count` when RoPE covers the full `head_dim`. `gguf_to_asi_v2.py` sets `rope_dim = 0`, which silently disables RoPE if not defaulted.
   - `dense_cartridge.py` defaults `rope_dim = head_dim` when missing/0, and `dense_init_session` in `src/asi_dense.c` also falls back to `head_dim` when `c->rope_dim == 0`.

3. **`n_kv_heads` Defaults to `0` (`gguf_to_asi_v2.py:62`)**:
   - MHA GGUFs that omit `{arch}.attention.head_count_kv` produce `n_kv_heads = 0`, which would divide by zero in GQA grouping.
   - `dense_cartridge.py` (and `dense_init_session`) defaults `n_kv_heads = n_heads` when missing/0 and handles list metadata.

4. **`head_dim != hidden_size // n_heads` (`gguf_to_asi_v2.py:63-67`)**:
   - In models such as Qwen3-0.6B (`hidden_size=1024`, `n_heads=16`, `head_dim=128` -> `q_dim=2048`) and Gemma/Gemma2 (`hidden_size=2048`, `n_heads=8`, `head_dim=256`), `n_heads * head_dim != hidden_size`.
   - `dense_cartridge.py` checks `{arch}.attention.key_length`, falls back to `blk.0.attn_q.weight` output dimension `// n_heads`, and `src/asi_dense.c` tracks `q_dim = n_heads * head_dim` separately from `hidden_size`.

5. **Gemma `embed_scale` (`gguf_to_asi_v2.py:73`)**:
   - Standard `gemma` and `gemma2` GGUFs do not emit `{arch}.embedding_scale`; `llama.cpp` applies `sqrt(hidden_size)` implicitly. `gguf_to_asi_v2.py` defaults missing `embedding_scale` to `1.0`.
   - `dense_cartridge.py` defaults `embed_scale = sqrt(hidden_size)` for `gemma`/`gemma2` when absent, and `dense_init_session` applies `c->embed_scale` (falling back to `sqrt(hidden_size)` for `ASI_ARCH_DENSE_GEMMA` only if `c->embed_scale == 0.0f`).

6. **Layer Norm & Architecture Naming Differences**:
   - Standard dense GGUFs (`llama`, `gemma`, `gemma2`, `qwen2`, `qwen3`) name the pre-FFN RMSNorm `blk.%u.ffn_norm.weight`, whereas `hybrid_qwen35` uses `blk.%u.post_attention_norm.weight`. In `gemma2`, `blk.%u.post_attention_norm.weight` and `blk.%u.post_ffw_norm.weight` are sandwich post-norms applied *after* `attn_output` and `ffn_down` before residual addition.
   - `src/asi_dense.c` resolves `blk.%u.ffn_norm.weight` first (binding optional `post_attention_norm` and `post_ffw_norm` as Gemma2 sandwich norms when present), and falls back to `blk.%u.post_attention_norm.weight` as the pre-FFN norm only if `blk.%u.ffn_norm.weight` is absent.

7. **39-Byte Tensor Name Truncation (`asi_v2.py:156`)**:
   - `asi_v2.py` truncates tensor names to 39 UTF-8 bytes without error; `dense_cartridge.py` validates `len(name.encode("utf-8")) <= 39`. (All standard dense `blk.%u.*` names fit within 39 bytes.)

---

## 2. Supported Architecture Matrix (`src/asi_dense.c`)

| `AsiV2ArchId` | Name | RoPE Pairing (GGUF Standard) | FFN Activation | Optional Biases / Norms |
| --- | --- | --- | --- | --- |
| `ASI_ARCH_DENSE_LLAMA (1)` | `dense_llama` | `LLAMA_ROPE_TYPE_NORM` adjacent-pair `(2*i, 2*i+1)` | SwiGLU (`silu(gate) * up`) | Optional Q/K/V/O/FFN biases, fused `attn_qkv` |
| `ASI_ARCH_DENSE_GEMMA (3)` | `dense_gemma` | `LLAMA_ROPE_TYPE_NEOX` half-split `(i, i + rope_dim/2)` | GeGLU (`gelu_tanh(gate) * up`) | `c->embed_scale` scaling, optional Gemma2 `post_attention_norm` + `post_ffw_norm` |
| `ASI_ARCH_DENSE_QWEN2 (4)` | `dense_qwen2` | `LLAMA_ROPE_TYPE_NEOX` half-split `(i, i + rope_dim/2)` | SwiGLU (`silu(gate) * up`) | Optional `attn_q/k/v.bias` (`output.bias` if present) |
| `ASI_ARCH_DENSE_QWEN3 (5)` | `dense_qwen3` | `LLAMA_ROPE_TYPE_NEOX` half-split `(i, i + rope_dim/2)` | SwiGLU (`silu(gate) * up`) | Optional Q/K/V biases + per-head `attn_q_norm` / `attn_k_norm` before RoPE |

### Key Implementation Features
- **Quantized & FP32 Kernels**: Reuses `q4k_dot2_q8k_avx2`, `q6k_dot2_q8k_avx2`, `q4k_matmul_batch_q8k_range`, `q6k_matmul_batch_q8k_range`, `lila_quant_dot_fp32`, `lila_quant_matmul_batch_fp32_range`, and `lila_fp32_dot_slice` from `source/engine/runtime/q4k.h`, plus `F32`, `F16`, `BF16`, `Q8_0`, and `AVX2_REPACK` `Q6_K` support, and `LILA_ASI_FP32_REF=1` bit-deterministic reference mode.
- **Online-Softmax GQA + FP16 KV Cache**: Single-pass online softmax over `[max_ctx, n_kv_heads * head_dim]` FP16 K/V caches per layer via `AsiThreadPool`, deterministic across `n_threads = 1` vs `2` and `eval_batch` vs `eval_token`.
- **Two-Stage `lm_head` Filter Hook Ready (Exp E03)**: All logit evaluations route through `dense_eval_lm_head` with optional hook registration (`asi_dense_set_lm_head_hook`, `asi_dense_get_lm_head_tensor`, `asi_dense_get_output_norm_f32` in `include/asi_dense.h`).
- **`ASIPFX02` Prefix Snapshots**: Full RAM (`save_prefix` / `restore_prefix`) and atomic CRC-64 disk (`save_prefix_file` / `load_prefix_file`) snapshots keyed by `LILA_ASI_NUMERICS_VERSION`, `arch_id`, `cart_identity_hash`, `key_hash`, and `fp32_ref`.

---

## 3. Build & Verification

```bash
# ASan + UBSan build (candidate shared library + C verification suite)
python3 source/engine/experiments/dense_transformer/build_candidate.py --sanitize
source/engine/experiments/dense_transformer/build/test_dense_transformer

# Release -O3 build + Python GGUF/cartridge roundtrip test
python3 source/engine/experiments/dense_transformer/build_candidate.py --build-dir source/engine/experiments/dense_transformer/build_rel
python3 source/engine/experiments/dense_transformer/tests/test_dense_python.py
```
