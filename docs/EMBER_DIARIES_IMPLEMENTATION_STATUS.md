# Ember Diaries — Implementation Status (honest ledger)

**Date:** 2026-12-20
**Scope:** harness-owned Ember Diaries engine and `.ember` filesystem type.

## Implemented and tested (`make -C native test-ember`, 48 checks)

- Store layout creation (`SYSTEM.ember`, category directories, tasks/{active,interrupted,completed}, journal, schema, archive, relationships, consolidation).
- `.ember` text file format (`---EMBER 1.0` front matter + Markdown body + `---END`), atomic temp+rename writes.
- Content seals (SHA-256 over id|version|record_type|supersedes|body), verification on read, `verify_integrity` re-reads disk and detects tampering.
- Append-only creation with explicit or auto category-prefixed IDs; namespace, category, record_type, memory_kind, room, source_type, verify, confidence, decay_rate, tags, derived_from, origin, provenance fields.
- Schema hygiene: required arguments, body cap, prompt-injection rejection, secret redaction.
- Supersession update: new record version + `supersedes`/`parent_hash`, old record `status=superseded` + `superseded_by`, ordered `history()`.
- Lifecycle states: deprecate, archive, forget (tombstone retained), delete_permanent (explicit file + index removal).
- Retrieval: keyword scoring with tags/id/body, category/room/verify filters, valid_until expiry, status exclusions, superseded/archived include flags, confidence + verify + recency + decay + access weights, bounded token result, `[EMBER DIARIES]` context block.
- WAL journal (`journal/wal.ember`: PENDING/COMMITTED/DELETED lines).
- Index rebuild from `.ember` files; corrupt/unsealed files excluded from index; stale `.ember.tmp` files removed (tested).
- Task state: save active/completed tasks, load, restart recovery moves active → interrupted with preserved body (never invented as completed).
- Conflict preservation: conflicting records remain stored; contradicted weighted below verified/observed in recall.

## Implemented but limited / not yet tested

- `decay_rate` affects recall score (exponential over days since last access); no periodic decay persistence job.
- Extraction/consolidation proposals directory exists; no consolidation algorithm yet.
- Relationship files directory exists; `derived_from`/`supersedes` links are stored and traversed in history; a separate graph index is not implemented.
- Concurrency: single-process use only; no cross-process `.lock` file yet.
- Corrupt files are flagged and excluded from the index but are not yet moved to `archive/corrupt/`.
- Format bridge between the harness `.ember` text format and the Python/Rust Ember Diaries msgpack `.ember` format is specified, not implemented.

## Not started yet (proposed in architecture)

- Wiring `lila_ember` into the daemon (memory tools `memory_*`, context injection, working state) to replace the temporary Markdown engine `lila_memory`.
- Consolidation engine (repeated verified episodes → procedural proposal with provenance).
- Environment freshness revalidation hooks (`stale` transitions on environment change).
- Cross-process locking, quota enforcement, index cache, periodic retention/archival job.
- Performance benchmarks (write/recall latency, index rebuild, memory, storage growth).
- ASI Memory Fabric import/export adapter (explicit interface, independent failure).

## Test command

```bash
wsl -e bash -lc "cd /mnt/c/Workstation/Workspaces/lila/source/native && make test-ember"
```
