# Layer-1 27B Converter Report (`ASI v2.7` / `exp_v27_stack`)

## Summary
- **Converter:** `layer1_convert/asi_convert_v27.cpp` compiled to `layer1_convert/asi-convert-v27` (`g++ -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra`, zero warnings).
- **Strict Rules Verified:**
  - Zero edits to `source/engine/asi/`, `source/engine/runtime/`, or `source/engine/tools/`.
  - Original 27B GGUF (`/mnt/c/Workstation/AI-Models/Language/Qwen/AtomicChat-Qwen3.8-27B-Uncensored/Qwen3.8-27B-Uncensored-Q8_0.gguf`) untouched (`28887832640` bytes, `Dec  2 18:29`).
  - Zero hardcoded model-brand (`qwen35`, `qwen38`, `llama`, `gemma`) graph or metadata switches; metadata uses generic suffix lookup and `ASIG0002` graph emission is 100% tensor-driven.

## Key Upgrades in `asi_convert_v27.cpp`
1. **Generic `nextn_predict_layers` & MTP Exclusion:**
   - Reads `*.nextn_predict_layers` (default `0`) and computes `n_layers = block_count - nextn_predict_layers` (`65 - 1 = 64` on 27B).
   - Excludes `blk.<i>.*` for `i >= n_layers` and any `*.nextn.*` tensors (`866 -> 851` trunk tensors on 27B, dropping all 15 `blk.64.*` MTP tensors).
2. **OpenMP Bounded-RSS Streaming `Q4_REPACK`:**
   - Streams tensors in bounded row strips (`<= 512` rows, `<= 16 MiB` FP32 buffer) with `#pragma omp parallel for schedule(static)`.
   - Preserves `ssm_conv1d` in `F32` and `token_embd.weight` / `output.weight` in `Q8_0`.
3. **256 KiB Wafer Alignment (`--wafer-align 262144`):**
   - Aligns `ASI_SEC_WEIGHTS` file offset, `WeightsHeader.data_offset`, and every tensor payload offset to `262144` bytes (`256 KiB`).
4. **Declarative `ASIG0002` Execution Graph (`ASI_SEC_GRAPH`, `0x0F`):**
   - Emits `AsiGraphV2Header` + `AsiGraphV2Node` (`96` bytes each, `../include/asi_graph_v2.h`) purely by inspecting layer tensors (`ssm_conv1d`/`ssm_a` -> DeltaNet, `attn_q`/`attn_k`/`attn_v` -> GQA+RoPE+QK_NORM, `ffn_gate_inp` -> MoE, `ffn_gate`/`ffn_up`/`ffn_down` -> SwiGLU FFN).
5. **Streaming `ASISV01` Sieve Sketch (`ASI_SEC_SIEVE_SKETCH`, `0x11`, `--build-sieve`):**
   - Streams `output.weight` in 64-tile (`4096`-row) batches with OpenMP to emit `ASISV01` (`mode=2`, `LILA_LHC_MODE_1BIT_1024`) with `< 25 MiB` working RAM and streaming CRC-64 ECMA-182.

---

## 0.8B Test Gate: `models/qwen35_08b_v27_vm.asi`
- **Source:** `/home/ticket/workspaces/lila/models/lila_qwen35_08b_v26_r4.asi`
- **Output:** `/home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen35_08b_v27_vm.asi`
- **Size:** `581,763,072` bytes (`554.81 MiB`), `7` sections, `320` tensors (`n_layers=24`, `hidden=1024`, `vocab=248320`)
- **Verification (`./verify-asi` with `LILA_ASI_VERIFY_CRC=1`):** PASSED
  - `weights_data_file_off = 524288` (`mod 262144 = 0`), `unaligned_256k_tensors = 0/320`
  - `ASIG0002`: `ver=2`, `n_slots=14`, `n_nodes=219`, `n_state_slots=24`, `flags=0x3`
  - `ASISV01`: `mode=2`, `vocab=248320`, `hidden=1024`, `n_tiles=3880`, `quant=14`, `is_repack=0`

---

## 27B Conversion: `models/qwen38_27b_v27_r4.asi`
- **Command:**
  `./asi-convert-v27 /mnt/c/Workstation/AI-Models/Language/Qwen/AtomicChat-Qwen3.8-27B-Uncensored/Qwen3.8-27B-Uncensored-Q8_0.gguf /home/ticket/workspaces/lila/source/engine/experiments/exp_v27_stack/models/qwen38_27b_v27_r4.asi --requant q4_repack --wafer-align 262144 --build-sieve`
- **Wall-Clock Time:** `1:12:24` (`4,344 s`), CPU: `242%` (`User: 10268.32s`, `Sys: 276.53s`)
- **Peak RSS (`/usr/bin/time -v`):** `50,796 KiB` (**`49.61 MiB`**)
- **Output Size:** `15,952,551,936` bytes (**`15,213.54 MiB`** / `14.86 GiB`)
- **Architecture:** `hybrid_qwen35` (`arch_id=2`), `n_layers=64`, `hidden=5120`, `inter=17408`, `heads=24`, `kv=4`, `head_dim=256`, `vocab=248320`, `n_tensors=851`

### Section Table (`./verify-asi` with `LILA_ASI_VERIFY_CRC=1`)
| Index | Type | Offset | Size (bytes) | CRC-64 ECMA-182 |
| --- | --- | ---: | ---: | --- |
| 0 | `0x01` (`MODEL_CONFIG`) | `4096` | `96` | `0x6e927dcd4b98faec` |
| 1 | `0x02` (`WEIGHTS`) | `262144` | `15784738816` | `0x5846f24d8cce35ca` |
| 2 | `0x04` (`TOKENIZER`) | `15785000960` | `7959902` | `0xa0a6b8f22d89646e` |
| 3 | `0x09` (`CHAT_TEMPLATE`) | `15792963584` | `8952` | `0x7a1951199dc521e1` |
| 4 | `0x08` (`METADATA`) | `15792975872` | `141` | `0x9e9a817f7d72a82d` |
| 5 | `0x0f` (`GRAPH` / `ASIG0002`) | `15792979968` | `55648` | `0x930b5105829c9cb0` |
| 6 | `0x11` (`SIEVE_SKETCH` / `ASISV01`) | `15793127424` | `159421504` | `0xbe8e7d1f91ea1e1e` |

### Verification Results
- `asi_v2_open` with `LILA_ASI_VERIFY_CRC=1`: **PASSED** (all 7 sections verified)
- `weights_data_file_off = 524288` (`mod 262144 = 0`), `unaligned_256k_tensors = 0/851`
- `ASIG0002`: `ver=2`, `n_slots=14`, `n_nodes=579`, `n_state_slots=64`, `flags=0x3`
- `ASISV01`: `mode=2`, `vocab=248320`, `hidden=5120`, `n_tiles=3880`, `quant=8`, `is_repack=0`
