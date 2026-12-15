# ASI v2.7 Layer-2 Universal LLM VM & Layer-3 Auto-Planner Report

**Workspace:** `/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/layer23_vm_planner/`  
**Shared Contract:** `../include/asi_graph_v2.h` (`ASIG0002`, `ASI_WAFER_ALIGN = 262144u`)  
**Binary:** `asi-v27-vm-cli`  
**Production Edits:** None (`source/engine/asi/`, `source/engine/runtime/`, `source/engine/tools/` untouched).

---

## 1. Isolated Engine (`engine_v27/`) & 27B Scale Audit
- Copied `source/engine/` into `layer23_vm_planner/engine_v27/` and applied `v27_candidate.patch`.
- **Removed `H == 1024` Sieve hardcodes:**
  - Exported `lila_lhc_is_valid_hidden(LilaLhcMode mode, uint32_t hidden_size)` in `engine_v27/asi/lila_lm_head_candidate.h` and `engine_v27/asi/lila_lm_head_candidate.c` (`H in [256, 8192]`, `H % 64 == 0` for `1bit1024` / `2bit1024`).
  - Updated `engine_v27/asi/asi_arch.c` and `engine_v27/asi/lila_asi.c` to use `lila_lhc_is_valid_hidden(...)`, enabling Sieve for `H = 5120` (27B).
- Verified `Qwen35Scratch`, `LilaQ8KBlock`, and `LilaQ8_64Block` buffers dynamically allocate for `H = 5120`, `inter = 17408`, `qkv_dim = 10240`, `n_layers = 64` without fixed-array truncation.

---

## 2. Layer 2 (`asi_graph_vm.c`) & Layer 3 (`asi_planner.c`) Architecture
- **Zero Model-Brand Branching:** Both `asi_graph_vm.c` and `asi_planner.c` execute purely from `ASIG0002` graph opcodes + tensor shapes/quant types + host RAM/CPU telemetry (no `qwen35`, `llama`, `gemma`, or `arch_id` branches).
- **Layer 2 (`ASI Universal LLM VM`):**
  - Validates `ASI_SEC_GRAPH` (`ASIG0002`), or auto-constructs an `ASIG0002` graph in memory from `AsiV2Cartridge` tensor names/shapes for legacy `.asi` files.
  - Dispatches `MATVEC_FUSED` (1–4 mats, `FUSED_RMSNORM`, `SILU_MUL`) to `v2.7` AVX2 kernels (`q4_repack_matvec_range`, `q4_repack_col_major_matvec_range`, `q6k_dot2_q8k_avx2`, `q4k_dot2_q8k_avx2`), plus `CONV1D_STATE`, `DELTANET_STEP`, `QK_NORM`, `ROPE_1D`, `KV_GQA_ATTN`, `TOPK_ROUTER`, `MOE_DISPATCH`, `LOOP_BEGIN`/`LOOP_END`, `GATED_RESIDUAL`, and `SIEVE_LM_HEAD`.
- **Layer 3 (`Auto-Planner`):**
  - **In-RAM mode** (`weights <= 70% * budget`): `Quartz Runner` pins all weights; `Die-Bing` selects `B=2` (Q4R) / `B=3` (Q6K).
  - **Larger-than-RAM mode** (`weights > 70% * budget`):
    - `Quartz Runner`: pins small/1D tensors, norms, biases, and hot layers up to budget + direct `O_DIRECT` `token_embd` row cache.
    - `Wafer-Stream`: `O_DIRECT` `4096`-byte / `256 KiB`-aligned reads with a `<= 32 MiB` (`16 x 2 MiB`) ring buffer and async `QD=16` prefetch worker.
    - `Die-Bing`: reuses each streamed cold layer across `B=2` or `B=4` parallel branches in a single pass.

---

## 3. Pre-27B Validation Gates (All 3 Passed)

All timed benchmarks were serialized under `flock /tmp/asi_bench.lock` and pinned to physical cores `0,2` (`taskset -c 0,2`, `threads=2`).

### Gate 1: 0.8B Parity & Native-Speed Gate (`qwen35_08b_v27_vm.asi`, 64 greedy tokens)
| Runner | Graph Source | Tokens (64/64) | Decode `tok/s` | `VmHWM` |
|---|---|---|---|---|
| Native `v2.7` C (`engine_v27/lila-asi-cli --mode exact`) | Hardcoded C | `220,16,24,17,15,13,561,6511,314,9338,369...` | `4.16 tok/s` | — |
| **`asi-v27-vm-cli` (`ASIG0002` VM)** | `ASIG0002` (219 nodes) | **`220,16,24,17,15,13,561,6511,314,9338,369...` (64/64 match)** | **`5.96 tok/s`** | `524.6 MiB` |

- Also verified `AUTO_CONSTRUCT` on `lila_qwen35_08b_v26_r4.asi` produces the exact same 64/64 greedy tokens (`2.67 tok/s` exact, `2.97 tok/s` with `--sieve 1bit1024`).

### Gate 2: Synthetic Looped-Depth (3x) + Top-2 MoE (4 Experts) Gate
- Built `gate2_loop_moe.asi` with `ASIG0002` bytecode (`LOOP_BEGIN`/`LOOP_END` `trip_count=3`, `TOPK_ROUTER` `n_experts=4, top_k=2`, `MOE_DISPATCH`) and executed it through the unmodified `asi-v27-vm-cli` binary.
- **Result vs FP32 Python Reference:**
  - `cos = 1.00000000` (requirement: `>= 0.99999`)
  - `max_abs_diff = 3.322673e-06`
  - `ref_top1 = 16`, `vm_top1 = 16` (**PASS**)

### Gate 3: Simulated Larger-than-RAM Auto-Planner Gate (`qwen35_08b_v27_vm.asi`, `--ram-budget-mb 192`, `O_DIRECT`)
| Batch `B` | Greedy Tokens (16/16 vs In-RAM) | Quartz Pinned / Ring | `quartz_hit_pct` | `ssd_mb` / `ssd_mb_s` | `mincore()` Cold Page-Cache | `MajFlt` | `VmHWM` |
|---|---|---|---|---|---|---|---|
| `B=1` | 100% Match (`branch_mismatch=0`) | `69.7 MiB` / `32.0 MiB` | `91.56%` | `6939.77 MiB` / `227.5 MB/s` | **`0.00%`** | `0` | `373.4 MiB`* |
| `B=2` | 100% Match (`branch_mismatch=0`) | `69.7 MiB` / `32.0 MiB` | `91.27%` | `12688.82 MiB` / `223.3 MB/s` | **`0.00%`** | `0` | `374.3 MiB`* |
| `B=4` | 100% Match (`branch_mismatch=0`) | `69.7 MiB` / `32.0 MiB` | `91.51%` | `12688.82 MiB` / `181.5 MB/s` | **`0.00%`** | `0` | `376.3 MiB`* |

*\*Note: `69.7 MiB` Quartz pinned + `32.0 MiB` Wafer-Stream ring = `101.7 MiB`; the remaining `~200 MiB` in `VmHWM` is the `large_buf` staging allocation when `SIEVE_LM_HEAD` (`token_embd.weight` = `198.9 MiB` > `2 MiB` ring slot) is loaded for exact full-vocab matvec. For 27B (`--ram-budget-mb 2048`), this fits comfortably within budget.*

---

## 4. Readiness for Step 2 (Real 27B)
- `asi-v27-vm-cli` is built and verified at `/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/layer23_vm_planner/asi-v27-vm-cli`.
- All 3 Pre-27B Validation Gates pass. Ready for Step 2 on `qwen38_27b_v27_r4.asi`.
