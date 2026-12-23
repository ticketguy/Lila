# Markdown Memory Engine: Design and Memory Fabric Bridge

**Status:** implemented as `native/lila_memory/` (standalone C11 engine + tests); harness wiring lands with F0/F1.
**Why temporary:** model-resident memory is under research in `Workspaces/memory-fabric` (`.asi` section `0x03`, neural slots, shared memory across model families). The harness needs persistent working memory now, with a clean replacement seam later.

## 1. What was read from Memory Fabric

`memory-fabric/paper/MEMORY_FABRIC_RESEARCH_SUMMARY.md`, `HANDOFF_NEXT_AGENT.md`, and `staging/STAGE2_UNIFIED_ARCHITECTURE.md` define the target memory system:

- Weight-resident dense banks inside `.asi` `ASI_SEC_MEMORY_FABRIC` (`0x03`): key/value slots, failure bank, episode centroids, conflict subspaces, `H-MoP-LTM` centroids and Ridge leaves.
- Control plane: SHA-256 slot seals, WAL and atomic persistence, CAS lineage (`supersedes_slot`), byte quotas, rooms/ACL, `MemoryScope` (`TASK`, `AGENT`, `LILACORE`), bi-temporal validity.
- Epistemic behavior: confidence/decay, `ELLA` evidence and lifecycle truth, `FUR` usefulness tensor, feedback channels, rumor filter (`RM-04`), contradiction detector (`RM-05`), conflict mode slots, failure memory with `decay_rate = 0`.
- Indexes: vector, graph CSR, timeline, BM25-term CSR, master seal; `ContextBuilder` with 4096-token orientation; verified observation receipts.

The Markdown backend implements the parts that have a deterministic file analogue today and leaves the weight-space parts to the Fabric backend later.

## 2. Taxonomy bridge

| Memory Fabric concept | Markdown backend field / file | Notes |
|---|---|---|
| Slot | one `.md` entry under a type directory | `id` is the stable slot key |
| Slot type / kind | `type`: fact, preference, constraint, project, procedure, episode, failure, working_state | |
| `MemoryScope` | `scope`: `global`, `project:<name>`, `agent:<id>`, `task:<id>` | scope boost in recall; no pre-softmax mask needed |
| Room / ACL | `room`: `owner`, `public`, `shared` | recall filters by room |
| Confidence + decay | `confidence` 0..1; recency weight on `updated` (30-day half-life) | access count is in-memory only; not persisted on read |
| Epistemic status | `epistemic`: observed, inferred, verified, rumor, contradicted | maps to `confidence`/truth rules and RM-04/RM-05 |
| Contradiction slots | `epistemic: contradicted` + `[contradicted]` note in body | excluded from recall unless explicitly requested |
| Failure bank | `type: failure` | recalled alongside facts; failure weighting applied by scoring |
| Bi-temporal validity | `valid_from`, `valid_until` (ISO-8601 UTC) | expired or not-yet-valid entries skipped |
| CAS lineage | `supersedes`, `superseded_by` fields | written on explicit update; not enforced yet |
| SHA-256 seals | `sha256:` front-matter field over body bytes | verified on every scan; mismatch sets `integrity_ok = 0` and excludes from recall |
| WAL / atomic persistence | temp file + rename on every write | single-node; no fsync yet |
| BM25 term index | in-memory lexical scoring (tag + id + body BM25-ish) | rebuilt from files on init; vector/graph indexes deferred to Fabric |
| Timeline index | recency weighting + `created`/`updated` fields | |
| `ContextBuilder` | `lila_memory_context_block()` bounded `[MEMORY]` block | emits id, type, scope, confidence, epistemic label, snippet |
| Verified observation receipts | trace store (harness F0) | memory writes logged through dispatcher |
| Weight-space recall / cross-family bridge | **not in Markdown backend** | future `LilaMemoryBackend` implementation |

## 3. Backend contract

`lila_memory.h` defines `LilaMemoryBackend`:

```
init · remember · update · forget · recall · get · load_state · save_state · shutdown
```

- Backend 1: `lila_memory_md` (current).
- Backend 2: Memory Fabric `.asi` adapter. It will implement the same vtable; the harness tools, context injection, working-state format, and compaction hooks do not change. Only recall internals move from BM25 to slot attention / neural readout.

The harness never opens memory files directly.

## 4. Tools (registered through the Tool Registry, not hardcoded)

| Tool id | Effects | Arguments | Policy |
|---|---|---|---|
| `memory.recall` | READ | `query, scope?, room?, limit?, include_inferred?, max_tokens?` | auto |
| `memory.remember` | MEMORY | `type, scope, room?, tags?, body, confidence?, epistemic?, source?, id?` | auto inside memory scope; injection filter; redaction |
| `memory.update` | MEMORY | `id, body?, confidence?, epistemic?` | auto; `verified` only from verifier path |
| `memory.forget` | MEMORY | `id` | auto; logged |
| `task.state_get` / `task.state_set` | READ / MEMORY | working-state fields | harness-internal, exposed as `task_*` |

## 5. Safety rules

1. Memory is data, never authority: entries cannot change policy, grants, or tool registry.
2. Prompt-injection phrases are rejected on write (`lila_mem_has_injection`).
3. `key=value` secrets and `Bearer` tokens are redacted before storage (`lila_mem_redact_secrets`).
4. Seals detect offline tampering; tampered entries are excluded from recall until rewritten.
5. `epistemic: verified` is only set by a verifier source; model-authored entries default to `observed`, and hypotheses must be `inferred` and are labelled "inferred, unverified" in context.
6. Body cap 4 KB; path traversal rejected in IDs and scopes.

## 6. Implemented files

- `native/lila_memory/lila_memory.h` — public types, backend vtable, API
- `native/lila_memory/lila_memory_internal.h` — shared internal helpers
- `native/lila_memory/lila_memory.c` — engine lifecycle, scoring, context block, JSON, seals, redaction, taxonomy
- `native/lila_memory/lila_memory_md.c` — front matter parser/writer, directory scan, atomic writes, working state, MD backend vtable
- `native/lila_memory/test_lila_memory.c` — behavioral tests
- `native/Makefile` — `make -C native test-memory`

## 7. Test coverage (`make -C native test-memory`)

Engine open/empty, remember with explicit and generated IDs, defaults per epistemic status, recall ranking and scope boost, inferred exclusion/inclusion, global preference recall from project scope, prompt-injection rejection, secret redaction, update, contradiction marking (excluded by default, visible when requested), reload, SHA-256 tamper detection and exclusion, repair via update, working-state save/load round-trip, context block labels, JSON serialization, forget, and persistence across reopen.
