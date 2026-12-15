# ASI Telemetry ABI Specification (`v1`)

**Location:** `source/engine/experiments/exp_v27_stack/telemetry/include/asi_telemetry.h`  
**ABI Version:** `ASI_TELEMETRY_ABI_VERSION = 1`  
**NDJSON Schema Version:** `1.0`  
**Promotion Target:** Designed for direct promotion into `source/engine/asi/` with zero duplication.

## 1. Design & Runtime Safety Guarantees

- **Zero UI / Zero Frontend:** Pure C11 + POSIX (`-std=c11 -D_GNU_SOURCE`), zero UI/HTTP/browser dependencies.
- **Disabled by Default (`ASI_TEL_OFF` / `bus == NULL`):** Hot-path checks use `asi_tel_wants(bus, category)` which compiles to a single predicted-not-taken branch (`__builtin_expect`).
- **Wait-Free Bounded MPSC Ring Buffer:**
  - `asi_tel_bus_create(ring_capacity, level, mask)` pre-allocates a power-of-two ring of fixed-size `AsiTelEvent` POD structs.
  - `asi_tel_emit()` NEVER calls `malloc()`, NEVER acquires a blocking mutex, and NEVER performs file/socket I/O on inference threads.
  - When the ring is full, `asi_tel_emit()` atomically increments `dropped` and returns `-1` immediately so inference never stalls.
- **Monotonic Sequencing & Drop Accounting:** Every admitted event gets a strictly monotonic `uint64_t seq`. `asi_tel_stats()` exposes `emitted`, `delivered`, `dropped`, `ring_capacity`, and `ring_occupancy`.

## 2. Instrumentation Levels

| Level | Value | Mask Macro | What Is Collected |
|---|---|---|---|
| `ASI_TEL_OFF` | `0` | `ASI_TEL_MASK_NONE` | Zero hooks, zero ring writes. |
| `ASI_TEL_LIGHT` | `1` | `ASI_TEL_MASK_LIGHT` | Model/session lifecycle, tokenize, prefill/decode step timings, sampling stats, OS memory, kernel snapshot, diag notices. |
| `ASI_TEL_DETAILED` | `2` | `ASI_TEL_MASK_DETAILED` | Adds per-layer timings (`LAYER_EXEC`), FLOPs/bytes, Sieve Stage-1/2 (`SIEVE_STEP`), Die-Bing draft/verify (`DIEBING_STEP`), Anchor (`ANCHOR_OP`), Grammar (`GRAMMAR_STEP`), Storage/Planner (`STORAGE_EVENT`). |
| `ASI_TEL_DIAGNOSTIC` | `3` | `ASI_TEL_MASK_DIAGNOSTIC` | Adds live activation tensor statistics (`OP_MATH`: `l2_norm`, `rms`, `min_val`, `max_val`, `zero_count`, `nan_inf_count`). |

## 3. Engine Attachment & Static Introspection APIs

Declared in `lila_asi.h` (inside `exp_v27_stack`), `asi_graph_vm.h`, and `asi_planner.h`:

- `void lila_asi_session_set_telemetry(LilaAsiSession *session, AsiTelBus *bus);`
- `AsiTelBus *lila_asi_session_get_telemetry(const LilaAsiSession *session);`
- `int lila_asi_model_inspect_tensors(const LilaAsiModel *model, void *out_tensor_infos, uint32_t cap, uint32_t *out_total);`
- `int lila_asi_session_inspect_kernels(const LilaAsiSession *session, void *out_kernel_info);`
- `void asi_graph_vm_set_telemetry(AsiGraphVM *vm, AsiTelBus *bus, uint32_t session_id);`
- `void asi_planner_set_telemetry(AsiPlanner *p, AsiTelBus *bus, uint32_t session_id);`
