# Track 4: Two-Stage Coarse-to-Fine Full-Vocabulary `lm_head` Screening

## 1. The Decode Bandwidth Wall in `Qwen3.5-0.8B`

In `Qwen3.5-0.8B` (`vocab_size = 248,320`, `hidden_size = 1024`), `output.weight` is tied to `token_embd.weight` and stored in `Q6_K` format (`4` super-blocks of `210` bytes per row = `840` bytes/row):

$$\text{Bytes}(\text{lm\_head}) = 248,320 \times 840 = 208,588,800 \text{ bytes} \approx 208.59 \text{ MB}$$

Out of `518.3 MB` total active decode weights per token, `lm_head` alone accounts for **40.24% of single-token DRAM bandwidth**.

### Where `output_weight` / `lm_head` is Evaluated in `engine/asi/asi_arch.c` & `engine/runtime/q4k.h`
1. **Single-token decode (`qwen35_forward_token`, lines 2901–2902)**:
   - Calls `rmsnorm(sc->x_norm, sc->x, on_w, c->hidden_size, c->rms_norm_eps)` (`output_norm.weight`).
   - Resolves `lm_head = s->output_weight ? s->output_weight : s->token_embd;` (tied to `token_embd.weight` in `Qwen3.5-0.8B`, `quant_type = 14` = `Q6_K`).
   - Calls `matvec_tensor_pool(s->pool, cart, lm_head, out_logits, sc->x_norm, s->fp32_ref)`, which quantizes `sc->x_norm` once into `4` `LilaQ8KBlock`s (`quantize_vec_q8k`) and dispatches `asi_matvec_worker` across `lmhead_chunk = 512` row chunks using `q6k_dot2_q8k_avx2` (`engine/runtime/q4k.h:857`).
   - Measured in `working_nospec.stderr.log`: single-token decode takes `~75–81 ms/token`, of which `lm_head` alone takes **`27–34 ms/token` (~38–42% of total token decode latency)**.
2. **Speculative decode batch (`qwen35_forward_chunk_ex`, lines 3313–3354)**:
   - Calls `matmul_batch_q8k_split_pool` -> `q6k_matmul_batch_q8k_split_range` (`engine/runtime/q4k.h:2188`) using `lila_q6k_2xK_reg_avx2` (`1 <= B <= 4`).
   - Why E01/E02 only saved 23.37% of `lm_head` row-lanes *inside speculative batches*: position 0 (the live anchor token) and the first rejected draft position always require a full 248,320-row scan, and whenever `qwen35_propose_draft` returns `k = 0` (57 out of 64 steps on non-repetitive text), it falls back to `qwen35_forward_token` and streams the entire `208.59 MB` `Q6_K` matrix for 1 token.
3. **Greedy vs Sampled Decode (`lila_asi_sample`, `engine/asi/lila_asi.c:214`)**:
   - At `temperature <= 0.0f` (greedy), `lila_asi_sample` only needs the global argmax token ID.
   - At `temperature > 0.0f`, `lila_asi_sample` extracts only the top-$k$ logits (`default k = 64`, or caller `top_k = 20..40`) via a size-$k$ min-track array, applies temperature scaling and `top_p` nucleus truncation only over those top-$k$ candidates, and samples. Thus, **exact evaluation of a superset $K \ge 512 \gg k$ that contains the true top-$k$ preserves both greedy argmax and top-$k$/top-$p$ sampling distributions**.

---

## 2. Mathematical Analysis on Real `Qwen3.5-0.8B` `Q6_K` Weights

We analyzed the actual `token_embd.weight` (`248,320 x 1024`, `Q6_K`) and `output_norm.weight` (`1024`, `FP32`) from `Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf`.

### Finding 1: Why 64-dim (`16-elem`) and 128-dim (`8-elem`) Sub-Block Means Fail
Within each 16-element `Q6_K` sub-block, weights are nearly zero-mean and orthogonal across adjacent dimensions:
- Total weight variance/energy $\mathbb{E}[w_{r,j}^2] = 4.207 \times 10^{-4}$.
- **64-dim (16-element sub-block mean)** retains only **$6.33\%$** of the weight energy ($2.664 \times 10^{-5}$, equivalent to theoretical $1/16 = 6.25\%$ for uncorrelated elements).
- **128-dim (8-element group mean)** retains only **$12.5\%$** of the weight energy.
- **Strided 64-dim mean** retains only **$1.51\%$** of the weight energy.
- Consequence: On real multilingual rows of `Qwen3.5-0.8B`, a 64-dim sub-block mean (`16.4 MB`) has a worst-case true top-1 rank of `23,877 / 32,768` and **`recall@256 = 21.9%`**, **`recall@1024 = 25.0%`**.

### Finding 2: Why Low-Rank PCA / SVD ($r = 64$ or $128$) Also Fails on Vocabulary Matrices
Unlike internal transformer projections, a `248,320 x 1024` vocabulary embedding matrix has a **flat singular value spectrum** because 248,320 distinct multilingual tokens must pack almost isotropically into $\mathbb{R}^{1024}$:
- Cumulative SVD energy of `output.weight`:
  - Rank `32`: **27.57%**
  - Rank `64`: **32.13%**
  - Rank `128`: **39.95%**
  - Rank `256`: **53.14%**
  - Rank `384`: **64.30%**
  - Rank `512`: **73.95%**
- Furthermore, `output_norm.weight` has median magnitude `4.47` and max `6.31`, spreading activation energy across all 1024 coordinates (top 64 coordinates hold only `8.53%` of `output_norm` energy).
- Consequence: A 64-dim `int8` PCA/SVD sketch (`16.4 MB`) achieves only **`37.5%` recall@1024**, and a 128-dim `int8` PCA/SVD sketch (`32.3 MB`) achieves only **`50.0%` recall@1024**.

### Finding 3: Why Exact Cauchy-Schwarz Upper-Bound Pruning ($L_{\text{hat}}(r) + \|W_{\text{res},r}\|_2 \|x\|_2 < L_{\max}$) Prunes 0% of Rows
In dimension $H = 1024$, the cosine similarity between a target hidden state $x$ and the winning row $w_{r^*}$ is typically $\cos(\theta^*) \approx 0.25 - 0.35$. Even for a high-accuracy sketch capturing $89\%$ of weight variance ($R^2 = 0.8897$), the residual norm is $\|w_{\text{res},r}\|_2 \approx \sqrt{1 - 0.8897}\,\|w_r\|_2 = 0.332\,\|w_r\|_2$. Because the Cauchy-Schwarz bound assumes the worst case where the 1024-dimensional residual vector is $100\%$ collinear with $x$ ($\cos = 1.0$, which is $\sqrt{1024} = 32\times$ larger than a random projection in $\mathbb{R}^{1024}$), the slack $\|w_{\text{res},r}\|_2 \|x\|_2$ exceeds the entire winning logit $w_{r^*} \cdot x$, resulting in **$0.0\%$ pruned rows**.

### Finding 4: The Winning Mathematical Solution — Full-Dimensional 1-Bit Sign (`32.3 MB`) and 2-Bit Symmetric (`64.0 MB`) Sketches
In high dimensions ($H = 1024$), **preserving all 1024 coordinates at 1–2 bits per coordinate dominates reducing dimension to 64–128 coordinates at 8 bits**:
- By arcsine law / Gaussian concentration in $\mathbb{R}^{1024}$, a **1024-dim 1-bit sign sketch** ($\hat{w}_{r,j} = \alpha_r \operatorname{sign}(w_{r,j})$, `128 bytes` packed bits + `2 bytes` FP16 scale = `130 bytes/row` = **`32.28 MB`** for all 248,320 tokens) captures **$R^2 = 62.5\%$** of total weight energy ($\approx 2/\pi = 63.66\%$) uniformly across all 1024 coordinates!
- A **1024-dim 2-bit symmetric Lloyd-Max sketch** ($\hat{w}_{r,j} = \alpha_r q_{r,j}$ with $q_{r,j} \in \{-1.5, -0.5, +0.5, +1.5\}$, `256 bytes` packed 2-bit codes + `2 bytes` FP16 scale = `258 bytes/row` = **`64.07 MB`** for all 248,320 tokens) captures **$R^2 = 84.51\%$** of total weight energy across all 1024 coordinates with only 1 scale per row (no 16-byte sub-block scale overhead!).
- For a `16.4 MB` budget (`66 bytes/row`), **512-dim 2-element pooled 1-bit sign** (`1BIT_512`) or **PCA-512 1-bit sign** outperforms 64-dim `int8` sub-block means by **$3.5\times$** in recall@256 (`75.0%–84.4%` vs `21.9%`).

### Empirical Comparison Across All Sketch Architectures (32,768 Multilingual `Qwen3.5-0.8B` Rows)

| Sketch Representation | Bytes/Row | Full-Vocab Size (`248,320` rows) | Variance Captured ($R^2$) | Median Coarse Rank of True Top-1 | Worst Coarse Rank of True Top-1 | Top-1 Recall @ $K=256$ | Top-1 Recall @ $K=1024$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **64-dim Sub-Block Mean (`int8`)** | `66 B` | `16.39 MB` | `0.0633` | `5,125` | `23,877` | `21.9%` | `25.0%` |
| **64-dim PCA/SVD (`int8`)** | `66 B` | `16.39 MB` | `0.3213` | `1,774` | `28,284` | `21.9%` | `37.5%` |
| **512-dim 2-Elem Mean (`1-bit`)** | `66 B` | `16.39 MB` | `0.4120` | `115` | `8,529` | `75.0%` | `87.5%` |
| **PCA-512 (`1-bit`)** | `66 B` | `16.39 MB` | `0.4710` | `27` | `6,279` | `84.4%` | `87.5%` |
| **128-dim 8-Elem Mean (`int8`)** | `130 B` | `32.28 MB` | `0.1251` | `1,347` | `13,559` | `25.0%` | `43.8%` |
| **128-dim PCA/SVD (`int8`)** | `130 B` | `32.28 MB` | `0.3995` | `1,012` | `15,945` | `34.4%` | `50.0%` |
| **PCA-512 (`2-bit`)** | `130 B` | `32.28 MB` | `0.6249` | `3` | `921` | `87.5%` | **`100.0%`** |
| **1024-dim Full `1-bit` Sign (`1BIT_1024`)** | `130 B` | **`32.28 MB`** | `0.6246` | **`5`** | **`324`** | **`96.9%`** | **`100.0%`** |
| **1024-dim Full `2-bit` (`2BIT_1024`)** | `258 B` | **`64.07 MB`** | **`0.8451`** | **`0`** | **`130`** | **`100.0%`** | **`100.0%`** |

### Total Single-Token `lm_head` DRAM Bandwidth Savings

- **Baseline `Q6_K` `lm_head`**: `208.59 MB` per token (`40.24%` of `518.3 MB` total model traffic).
- **`1BIT_1024` (`32.28 MB`) + Top-$K=2048$ Exact `Q6_K` (`1.72 MB`)**:
  - Total `lm_head` DRAM traffic = **`34.00 MB` per token** (**`6.13x` `lm_head` bandwidth reduction**, saving **`174.59 MB` per token = 33.68% of total model DRAM traffic**).
  - Evaluates all 248,320 tokens across every language in Stage 1 via AVX2 `vpshufb + vpcmpeqb + vpsignb + vpmaddubsw`, then sorts the top-$K$ candidate IDs in ascending order for sequential DRAM prefetching in Stage 2 (`q6k_dot_q8k_simd`).
- **`2BIT_1024` (`64.07 MB`) + Top-$K=1024$ Exact `Q6_K` (`0.86 MB`)**:
  - Total `lm_head` DRAM traffic = **`64.93 MB` per token** (**`3.21x` `lm_head` bandwidth reduction**, saving **`143.66 MB` per token = 27.72% of total model DRAM traffic**), with median rank `0` and `100%` recall already at $K=256$.

---

## 3. Standalone Prototype Structure (`source/engine/experiments/lm_head_filter/`)

- `include/lila_lm_head_filter.h`: Public C API for building `SUBBLOCK64`, `GROUP128`, `1BIT_512`, `1BIT_1024`, and `2BIT_1024` full-vocabulary indices, Stage-1 AVX2 coarse scoring, Stage-2 sorted top-$K$ exact `Q6_K` refinement, and recall/KL/bandwidth evaluation.
- `src/lm_head_filter.c`: AVX2 implementation (`_mm256_shuffle_epi8`, `_mm256_sign_epi8`, `_mm256_maddubs_epi16`) + min-heap top-$K$ selector with ascending-ID sort for hardware prefetcher locality.
- `tests/test_lm_head_filter.c`: Synthetic unit tests + real-weight multilingual evaluation across English, Code, French, Spanish, Chinese, Arabic, and Yoruba tokens.
- `build_prototype.py`: Isolated builder that verifies the SHA-256 fingerprints of `engine/asi/asi_arch.c`, `engine/runtime/q4k.h`, and `engine/asi/liblila_asi.so` before compiling into `build/`.

### Build and Run (when CPU benchmark window is free)

```bash
python3 source/engine/experiments/lm_head_filter/build_prototype.py --sanitize
source/engine/experiments/lm_head_filter/build/test_lm_head_filter
```
