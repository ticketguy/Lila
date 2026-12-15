# ASI Control ABI Specification (`v1`)

**Location:** `source/engine/experiments/exp_v27_stack/telemetry/include/asi_control.h`  
**ABI Version:** `ASI_CONTROL_ABI_VERSION = 1`

## 1. Separation & Validation Guarantees

- **Strictly Separate Plane:** Control commands and responses never carry telemetry event streams; telemetry is routed exclusively through the attached `AsiTelBus *`.
- **Whitelisted Commands Only:** Unknown commands return `{"ok":false,"error":"unknown_command",...}`. No shell execution or arbitrary file/memory access is ever permitted.
- **Model-Root Sandboxing:** `load_model` and `load_vm_planner` canonicalize paths via `realpath()`, reject any `..` segments, require `.asi` extension, and enforce containment within `allowed_model_roots`.
- **Numeric Bounds Checking:** `max_ctx` in `[32, 32768]`, `n_threads` in `[1, 64]`, `max_tokens` in `[1, 4096]`, `temperature` in `[0.0, 5.0]`, `top_p` in `(0.0, 1.0]`, `ram_budget_mb` in `[0, 131072]`.

## 2. Supported JSON Control Commands

| Command | Required / Optional Fields | Response Summary |
|---|---|---|
| `ping` | `id` | `abi_version`, `tel_abi_version` |
| `get_capabilities` | `id` | `n_cpus`, `mem_total_bytes`, `mem_avail_bytes`, `perf_event_paranoid`, `hw_pmu_available`, `has_avx2`, `has_fma`, `has_f16c` |
| `load_model` | `path` | `n_layers`, `hidden_size`, `vocab_size`, `arch_id` |
| `unload_model` | — | `ok` |
| `inspect_tensors` | `offset` (>=0), `limit` (1..64) | `total`, `tensors[]` |
| `inspect_kernels` | — | `arch`, `lmhead_mode`, `lmhead_k`, `n_threads`, `avx2_fma_f16c`, `blis_prefill`, `chunkwy`, `speculative`, `ffn_sparse_keep` |
| `create_session` | `max_ctx`, `n_threads` | `max_ctx`, `n_threads` |
| `reset_session` | — | `ok` |
| `destroy_session` | — | `ok` |
| `configure_telemetry` | `level` (`OFF\|LIGHT\|DETAILED\|DIAGNOSTIC` or `0..3`), optional `mask` | `level`, `mask` |
| `configure_runtime` | optional `mode` (`fast\|balanced\|exact`), `speculative` (`0\|1`), `spec_draft_len` (`1..3`) | `ok` (applies on next `create_session`) |
| `tokenize` | `text` | `n_tokens`, `ids[]` |
| `generate` | `prompt`, optional `max_tokens`, `temperature`, `top_k`, `top_p`, `seed` | `prompt_tokens`, `generated_tokens`, `cancelled`, `ttft_ms`, `total_ms`, `text` |
| `cancel` | — | Sets cooperative atomic cancel flag |
| `anchor_fork` | optional `label` | `cp_id`, `n_tokens` |
| `anchor_restore` | `cp_id` | `cp_id`, `n_tokens` |
| `anchor_commit` | `cp_id` | `cp_id` |
| `anchor_abandon` | `cp_id` | `cp_id` |
| `anchor_stats` | — | `live_slots`, `max_slots`, `physical_kv_pages`, `logical_kv_pages`, `shared_kv_pages`, `cow_reuses`, `cow_allocs`, `branch_id`, `branch_status` |
| `load_vm_planner` | `path`, optional `ram_budget_mb`, `max_ctx`, `n_threads`, `mmap_stream` | `mode`, `quartz_pinned_bytes`, `wafer_ring_bytes`, `o_direct_active` |
| `planner_stats` | optional `measure_mincore` (`0\|1`) | `mode`, `ssd_bytes_read`, `wafer_reads`, `quartz_hits`, `cold_pagecache_pct` |
| `unload_vm_planner` | — | `ok` |
| `shutdown` | — | Cleanly terminates `asi-control-host` |
