# Ember Diaries — Harness Memory Architecture (C11, `.ember` filesystem type)

**Status:** architecture agreed; core C11 engine underway in `native/lila_ember/`. See "Implementation status" at the end for what is built, tested, and still proposed.
**Companion:** `docs/ember_diaries/schema/memory_schema.md`, `docs/ember_diaries/schema/lifecycle_schema.md`.

## 1. Mission and boundary

Lila has two independent memory systems:

| System | Owner | Where it lives | Responsibility |
|---|---|---|---|
| **ASI Memory Fabric** | The model / `.asi` cartridge | `.asi` section `0x03` (weights, slots, adapters) | The model's internal memory and recall during inference |
| **Ember Diaries** | The Lila harness | Filesystem `.ember` records under `~/.local/share/lila/ember_diaries/` | Operational experience, procedures, environment facts, policies, failures, task state |

They may exchange information only through explicit interfaces. Neither may depend on the other. **Ember Diaries must work with no ASI model loaded, no LLM, and no network.** The model may propose memories; the harness validates, authorizes, and commits them.

Storage representation is the **`.ember` filesystem type**: one record per `.ember` UTF-8 file, Markdown body with line-oriented front matter, atomic writes, append-only identity. This deliberately keeps the harness readable and inspectable in C11 with zero dependencies. The record field model mirrors the existing `embers-diaries` `EmberRecord` (`id`, `namespace`, `record_type`, `version`, `parent_hash`, `content_hash`, `created_at`, `valid_from`, `valid_until`, `supersedes`, `superseded_by`, `deprecated`, `connections`, `confidence`, `decay_rate`, `access_count`, `written_by`, `origin`, `agent_id`, `session_id`, `creation_reason`, `derived_from`, `tags`, `schema_version`), so a codec bridge can map between the Python/Rust store's msgpack `.ember` records and the harness `.ember` files without changing meaning.

## 2. Record model

Every memory is an immutable `EmberRecord`. Updates never overwrite: an update writes a new record with `version = old.version + 1`, `supersedes = old.id`, and marks the old record `superseded_by = new.id`. Deprecation, archival, and forgetting are state transitions, not silent file deletion.

### 2.1 Categories (harness directories)

| Category | Directory | Holds |
|---|---|---|
| episodic | `episodic/` | Meaningful task attempts, observations, actions and outcomes, notable environment changes |
| procedural | `procedural/` | Successful workflows, app procedures, recovery playbooks, tool patterns (with verification status) |
| environment | `environment/` | OS traits, installed apps, window/UI structures, paths, tool availability (with freshness) |
| policies | `policies/` | User instructions, approved preferences, authorization boundaries, constraints |
| failures | `failures/` | Failure conditions, context, failed actions, suspected vs confirmed causes, recovery attempts, known-bad strategies |
| tasks | `tasks/active/`, `tasks/interrupted/`, `tasks/completed/` | Durable task state for active, interrupted, and completed work |

### 2.2 Axes kept separate

- `category` — harness lifecycle domain (directory).
- `record_type` — Ember Diaries primitive: `document`, `evidence`, `proposal`, `failure`, `conflict`, `session`, `node`, `edge`, `feedback`.
- `memory_kind` — Ember `MemoryType`: `episodic`, `skill`, `failure`, `reflective`, `connective`, `raw`, `unscoped`.
- `room` — Ember `MemoryRoom`: `personal`, `project`, `task`, `unscoped`.
- `namespace` / `scope` — storage partition and tree level (`lilacore`, `agent:<id>`, `task:<id>`).

Kind, room, and category are set at write time and never guessed at recall.

### 2.3 Provenance and epistemic fields

- `source_type`: `directly_observed`, `user_provided`, `tool_result`, `model_generated`, `harness_derived`, `inferred`, `imported`.
- `verify`: `unverified`, `observed`, `user_confirmed`, `verified`, `contradicted`, `stale`.
- `confidence` (0..1), `decay_rate` (0 = never decays, e.g. failures and user policies), `access_count`, `last_accessed`.
- `written_by`, `agent_id`, `session_id`, `origin`, `creation_reason`, `derived_from[]`, `tags[]`.
- `valid_from`, `valid_until` (bi-temporal; `0` = open), `created_at`, `updated_at`.
- `schema_version = "1.0"`, `content_hash = SHA-256(canonical body + immutable metadata)`.

Conflicts are preserved: a contradicting record is written as `verify: contradicted` or a `conflict` record; remember never silently deletes the older record.

## 3. Filesystem layout

```text
~/.local/share/lila/ember_diaries/
  SYSTEM.ember                 # store identity, schema version, codec ("ember-fs-v1")
  INDEX.ember                  # rebuilt index manifest (not authoritative)
  schema/                      # copied schema docs (read-only reference)
  episodic/                    # <record-id>.ember
  procedural/
  environment/
  policies/
  failures/
  tasks/active/  tasks/interrupted/  tasks/completed/
  relationships/               # <record-id>.rels (derived_from, conflicts, evidence links)
  consolidation/               # proposals produced by consolidation (record_type=proposal)
  archive/                     # archived/superseded bodies kept for history
  journal/                     # wal.ember + audit trail
```

### 3.1 `.ember` file format

One record per file, UTF-8, human-readable:

```text
---EMBER 1.0
id: proc-vscode-open-folder
namespace: project:lila
category: procedural
record_type: document
memory_kind: skill
room: project
version: 2
created: 2026-12-19T21:10:00Z
updated: 2026-12-19T21:10:00Z
valid_from: 2026-12-19T21:10:00Z
valid_until:
supersedes: proc-vscode-open-folder-v1
superseded_by:
status: active
source_type: harness_derived
verify: verified
confidence: 0.860
decay_rate: 0.000
access_count: 3
written_by: harness
agent_id: lila-main
session_id: sess-01
origin: task:open-folder
creation_reason: repeated verified workflow
derived_from: epi-123, epi-456, epi-789
tags: vscode, workflow, open-folder
content_hash: <sha256 hex>
---END
Markdown body...
```

- Header marker is `---EMBER 1.0`; closing `---END`.
- Unknown keys are preserved on read into a raw appendix (forward compatibility); required keys validated on write.
- `content_hash` covers canonical body bytes plus the immutable identity fields (`id`, `version`, `created`, `record_type`, `supersedes`).
- Format is identical by extension across all directories; directory determines category when the front matter is ambiguous.

### 3.2 Atomicity and crash safety

- Write order: temp file `<id>.ember.tmp` → `fsync` → rename to `<id>.ember` (no overwrite of an existing record file) → append to `journal/wal.ember` with `PENDING → COMMITTED`.
- Startup recovery: any record file present with valid hash is adopted; `.tmp` files are removed; WAL entries without a committed record are reported and ignored; partial/corrupt files are quarantined to `archive/corrupt/` and flagged, never treated as valid memories.
- A write that fails before rename reports failure to the caller; the harness does not claim the memory was stored.
- Locking: single writer per store in a process; cross-process advisory lock file (`ember_diaries/.lock`) where supported.

## 4. Lifecycle

1. **Creation** — validate schema, category/kind/room, source type, injection filter, secret redaction, size caps; compute hash; write atomically; update index; WAL commit.
2. **Validation** — required fields, enum values, valid time order, references exist (`derived_from`, `supersedes`).
3. **Storage** — immutable `.ember` file.
4. **Indexing** — in-memory inverted index rebuilt from files on open and updated on commit; never authoritative.
5. **Retrieval** — filters (category, kind, room, namespace, status, verify, tags, valid window), lexical score, recency, confidence, access frequency, relationship expansion, bounded context block.
6. **Relationships** — `derived_from`, `supersedes` chain, `conflict`/`evidence` record links; stored in front matter and `relationships/`.
7. **Updating / supersession** — new record with incremented version; old marked `superseded_by`; history chain readable in both directions.
8. **Consolidation** — repeated verified episodic records with shared tags can produce a `proposal` record for a procedural memory; provenance (`derived_from`) preserved; contradictions and failure records are never folded away. (Algorithm: deterministic threshold proposal; promotion remains an explicit validated write.)
9. **Relevance / decay** — scoring weights confidence, verify status, recency, access count, expiry; decay lowers retrieval priority without deleting history.
10. **Archival** — archive removes a record from default recall while keeping the file and hash.
11. **Forgetting** — status `forgotten` (retained tombstone, excluded from recall); permanent deletion is a separate explicitly authorized operation that removes the body and leaves a tombstone record.
12. **Deletion/reference cleanup** — removing a record updates `superseded_by`/`derived_from` pointers or marks them dangling in the index; consistency check reports dangling references.

## 5. Retrieval

- ID lookup, category listing, metadata filter, keyword search, tag search, relationship lookup, history chain, evidence lookup, bounded context construction.
- No model inference is required for write, recall, verify, or index rebuild.
- Context block labels each line with id, category, kind, verify/source, confidence, and freshness (`verified`, `observed`, `inferred`, `stale`).

## 6. Harness integration

- **Before task:** inject recalled procedures, environment facts, user policies under a token budget.
- **During task:** write episodic checkpoints for meaningful events only; save task state to `tasks/active/<task>.ember` (objective, stage, completed, pending, last env, evidence, pending approvals, recovery needs).
- **After failure:** write/query failure records and recovery playbooks before retrying a failed action shape.
- **Environment change:** mark affected environment records `stale` (`verify: stale`) and require revalidation before trusted recall.
- **After completion:** save `tasks/completed/`, propose consolidation candidates; verified outcomes may promote procedures.
- **Interruption/restart:** on open, `tasks/active/` records that were running are moved to `tasks/interrupted/` (never invented as completed); the loop can resume from recorded state.
- **Policy memory is data, never authority:** a policy record may inform the model, but authorization remains in `lila_policy` / OIA; inferred preferences can never become authorization rules.

## 7. Independence rules

No dependency on ASI inference, any provider/model, or a running model for storage integrity. Do not modify `.asi` weights, rebuild cartridges, embed Ember Diaries in Memory Fabric, or substitute raw transcripts for structured memory. No RAG/pipelines; deterministic C11 only. No heavyweight dependencies.

## 8. Testing plan

- Storage: create/read/update supersession, metadata integrity, atomic write, interrupted `.tmp`, corrupt hash quarantine, index rebuild.
- Lifecycle: supersession history, conflicting records preserved, consolidation proposals with provenance, decay ordering, archive, forget vs delete, reference cleanup.
- Operational: task state save/restore, restart marks active → interrupted, failure/recovery retrieval, environment staleness, model-independent, concurrent writer lock.
- Performance: records/sec write, recall latency, index rebuild time, memory footprint, storage growth.

## 9. Implementation status

Tracked in `docs/EMBER_DIARIES_IMPLEMENTATION_STATUS.md` and kept honest: implemented + tested, implemented untested, proposed only.
