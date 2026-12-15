# Experiment T3: Native MTP (`blk.64`) + Set-Tree Self-Speculation (`exp_t3_mtp_self_spec`)

## 1. Objective & Setup
Evaluate whether Qwen3.5-27B's native Multi-Token Prediction (MTP) head (`blk.64`, extracted to `mtp_blk64_q4r.bin`, 225.7 MB Q4R) combined with a `K=8` Set-Tree + N-gram fallback (`MTP+SetTree`) accelerates **Larger-than-RAM** 27B inference (`qwen38_27b_v27_r4.asi`, 15.95 GB) under a strict `--ram-budget-mb 1024` budget (`taskset -c 0,2`, `--cold-start`, `--eh-order 0`, `n_gen=12`).

- **Zero production edits:** All changes were confined to `source/engine/experiments/exp_t3_mtp_self_spec/` (`exp_t3_mtp_self_spec.c`); `/asi/`, `/runtime/`, `/tools/`, and `/exp_v27_stack/` were untouched.
- **Batched prefill fix & parity check:** `exp_t3_mtp_self_spec.c` originally prefilled `0 .. prompt_len - 2` one token at a time (`~35s/tok`). We replaced `0 .. prompt_len - 2` with `asi_graph_vm_forward_batch(..., chunk, pos, 0, NULL)` (`chunk <= min(k_sweet, 16) = 8`) while keeping `prompt_len - 1` on `asi_graph_vm_forward_token` to capture `h_63`, and added live `stderr` progress per chunk/sweep.
  - Verified on `qwen35_08b_v27_vm.asi` (`np=123`, `chunk<=8`, `--verify-prefill`): `tok_seq=3678`, `tok_bat=3678`, `match=1`, `max_logit_diff=0`, `max_h_diff=0`.

---

## 2. Sanity Check (`sanity.log`): `[e, h]` vs `[h, e]` Concatenation Order
Prompt: `"The capital of France is"`, 6 steps, `eh_order=0` (`[e_norm, h_norm]`) vs `eh_order=1` (`[h_norm, e_norm]`):

| Order | Top-1 Accuracy | Top-3 Accuracy | Avg Draft Latency |
| :--- | :---: | :---: | :---: |
| **`order0 [e, h]`** | **5 / 6 (83.3%)** | **6 / 6 (100.0%)** | 523.33 ms |
| `order1 [h, e]` | 0 / 6 (0.0%) | 0 / 6 (0.0%) | 523.33 ms |

`eh_order=0` (`[e_norm, h_norm]`) is unequivocally the true `blk.64.nextn.eh_proj` input layout.

---

## 3. 3-Domain Benchmark Results (27B, `--ram-budget-mb 1024`, `--k-sweet 8`, `--n-tokens 12`)

| Domain (Prompt Len) | Method | Sweeps | Prefill (s) | Decode (s) | Acc tok/s | Decode Speedup | Eff tok/sweep | MTP 1-step Top-1 / Top-3 | MTP Multi-step | SSD Read (MB) | Peak RSS (MB) | Parity Mismatch |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Prose** (`34` tok) | `1_B1_baseline` (`K=1`) | 12 | 1011.10 | 424.16 | 0.0283 | 1.000x | 1.000 | — | — | 147,900.04 | 2074.6 | 0 |
| **Prose** (`34` tok) | `2_MTP_SetTree` (`K=8`) | **4** | 1227.88 | **236.18** | **0.0508** | **1.796x** | **3.000** | 75.0% / 75.0% | 43.8% | **49,300.11** (0.33x) | 3279.3 | **0** |
| **Code** (`62` tok) | `1_B1_baseline` (`K=1`) | 12 | 2194.14 | 389.72 | 0.0308 | 1.000x | 1.000 | — | — | 147,900.02 | 2074.7 | 0 |
| **Code** (`62` tok) | `2_MTP_SetTree` (`K=8`) | **3** | 1940.94 | **140.15** | **0.0856** | **2.781x** | **4.000** | 100.0% / 100.0% | 75.0% | **36,975.04** (0.25x) | 3279.5 | **0** |
| **JSON** (`123` tok) | `1_B1_baseline` (`K=1`) | 12 | 803.53* | 378.57 | 0.0317 | 1.000x | 1.000 | — | — | 147,900.03 | 2074.2 | 0 |
| **JSON** (`123` tok) | `2_MTP_SetTree` (`K=8`) | **4** | 759.45* | **204.11** | **0.0588** | **1.855x** | **3.000** | 75.0% / 100.0% | 43.8% | **49,300.07** (0.33x) | 3031.5 | **0** |
| **3-Domain Mean** | `1_B1_baseline` -> `2_MTP_SetTree` | **12 -> 3.67** | — | **397.48 -> 193.48** | **0.0303 -> 0.0651** | **2.144x** (mean) / **2.054x** (sum) | **3.333** | **83.3% / 91.7%** | **54.2%** | **147.9 GB -> 45.2 GB** | +1.12 GB | **0 / 36** |

\* JSON prefill used batched `asi_graph_vm_forward_batch` (`chunk <= 8`), reducing 123-token prefill from ~4,300 s (projected single-token) to 803.5 s (`B=1`) and 759.5 s (`MTP+SetTree`). Prose and Code logs (`results_prose.log`, `results_code.log`) were preserved from the prior single-token prefill runs.

### Verbatim Greedy Outputs (`parity_mismatch = 0`)
- **Code** (`results_code.log`, identical for `1_B1_baseline` and `2_MTP_SetTree`):
  ```text
          elif arr[mid] < target:
              left =
  ```
- **JSON** (`results_json.log`, identical for `1_B1_baseline` and `2_MTP_SetTree`):
  ```text
  GET"},
      {"path": "/v1/metrics
  ```
- **Prose** (`results_prose.log`): captured prior to `T3_TEXT` logging; `parity_mismatch=0` verified across all 12 tokens.

---

## 4. Generic `ASIG0002` `DRAFT_GRAPH` Architecture (Zero Model-Brand Hardcoding)
In `asi_graph_v2.h`, `ASIG0002` (`ASI_SEC_GRAPH`, `0x0F`) defines a 64-byte `AsiGraphV2Header` (with `reserved[6]`) and 96-byte `AsiGraphV2Node` instructions over ~18 coarse opcodes (`ASI_V2_OP_EMBED_LOOKUP`, `ASI_V2_OP_RMSNORM`, `ASI_V2_OP_MATVEC_FUSED`, `ASI_V2_OP_ROPE_1D`, `ASI_V2_OP_QK_NORM`, `ASI_V2_OP_KV_GQA_ATTN`, `ASI_V2_OP_SIEVE_LM_HEAD`, etc.), plus `ASI_NODE_F_HOT_PIN` to hint Quartz Runner to pin weights in RAM.

Because `blk.64` uses the exact same primitives (RMSNorm, Q4R MatVec, QK-Norm, 1D RoPE, GQA attention, SwiGLU FFN, and shared Sieve LM head), `ASIG0002` can support MTP/Eagle/Medusa-style draft heads generically via an optional **`DRAFT_GRAPH` slot** (e.g., a header flag `ASI_GRAPH_F_HAS_DRAFT` + node range or sub-graph offset in `AsiGraphV2Header::reserved`, or an optional `ASI_SEC_DRAFT_GRAPH` section):
1. The **cartridge compiler** emits the draft head's `AsiGraphV2Node[]` bytecode with `ASI_NODE_F_HOT_PIN` on its weights and its own `n_state_slots` for draft KV.
2. The **VM (`asi_graph_vm`)** simply checks whether the optional `DRAFT_GRAPH` slot is present: if absent, it falls back to N-gram / B=1; if present, it executes the draft bytecode in RAM and feeds the resulting candidate tree into `asi_graph_vm_forward_tree`.
3. **No model-brand names, layer indices (`blk.64`), or `[e,h]` vs `[h,e]` quirks are hardcoded in the VM**—the graph compiler encodes the exact concatenation/projection order directly in the `ASIG0002` nodes.

---

## 5. Verdict: **KEEP (and ITERATE)**
- **KEEP** the `MTP + Set-Tree` self-speculation mechanism for Larger-than-RAM 27B inference:
  - **2.14x mean decode speedup** (`1.796x` Prose, `2.781x` Code, `1.855x` JSON; `2.054x` on total decode time) with **3.33 tok/sweep** average acceptance and **0/36 greedy parity mismatches**.
  - **69.4% reduction in SSD bytes read** during decode (`147.9 GB` -> `45.2 GB` average per 12-token generation), directly attacking the SSD bandwidth bottleneck.
- **ITERATE** before production integration:
  1. **Lower draft latency (`437–652 ms` per 4-step draft):** Currently ~110–163 ms per `mtp_forward_step` call because it runs un-merged Q4R matvecs, scalar fp16 KV attention, and full Sieve LM head 4 times per sweep. Fusing into `ASIG0002` `DRAFT_GRAPH` + SIMD fp16 attention should cut draft overhead substantially.
  2. **Memory footprint:** `K=8` tree state buffers + `225.7 MB` sidecar add `~1.0–1.2 GB` RSS (`3.0–3.3 GB` vs `2.07 GB` for `B=1`), which is fine on 6 GB+ hosts but should be accounted for in `--ram-budget-mb` auto-planning.
  3. **Batched prefill is mandatory:** Single-token prefill on Larger-than-RAM is prohibitive (`~35s/tok`); `asi_graph_vm_forward_batch` (`chunk <= 8` or `16`) must be the default prefill path.
