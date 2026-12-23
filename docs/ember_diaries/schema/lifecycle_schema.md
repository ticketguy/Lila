# Ember Diaries — Lifecycle Schema (v1.0, harness filesystem type)

## States

```text
            write                  update (new version)
  (none) ----------> active ----------------------------> old: superseded
                      |   ^                                     new: active
        deprecate     |   | validate/reverify
                      v   |
                  deprecated
                      |
       archive        v                forget               delete_permanent
        (+include) archived  --------------------> forgotten ----------------> removed
                      \ interrupted (task restart) /     (tombstone, no recall)
                               completed (task done)
```

| State | Recall default | File retained | Meaning |
|---|---|---|---|
| `active` | yes | yes | current usable record |
| `superseded` | no (opt-in) | yes | replaced by a newer version; history preserved |
| `deprecated` | no | yes | marked inactive by owner/harness |
| `archived` | no (opt-in) | yes | out of working set, history retained |
| `forgotten` | no | yes | deliberate forgetting; tombstone only |
| `interrupted` | yes (task context) | yes | active task recovered after process restart |
| `completed` | task archive | yes | finished task state |

`delete_permanent` is a separate explicitly authorized operation that removes the `.ember` file from disk and the in-memory index.

## Operations (engine contract)

| Operation | Effect |
|---|---|
| `lila_ember_write` | validate → redact/injection check → seal → WAL `PENDING` → atomic write → WAL `COMMITTED` → index add |
| `lila_ember_update` | new id, `version+1`, `supersedes=old`, `parent_hash=old.hash`; old `status=superseded`, `superseded_by=new` |
| `lila_ember_deprecate` | `status=deprecated` (front matter state transition; body seal unchanged) |
| `lila_ember_archive` | `status=archived` |
| `lila_ember_forget` | `status=forgotten` (tombstone retained) |
| `lila_ember_delete_permanent` | remove file + index entry; WAL `DELETED` |
| `lila_ember_history` | ordered chain oldest → newest along `supersedes` / `superseded_by` |
| `lila_ember_recover_interrupted` | `tasks/active/*` → `tasks/interrupted/*`, `status=interrupted`; never marks completed |
| `lila_ember_verify_integrity` | re-reads files, recomputes seals, flags mismatches |
| `lila_ember_rebuild_index` | rescans category directories; skips corrupt records and removes stale `.ember.tmp` files |

## Supersession invariants

1. New version never overwrites the old record file path.
2. Old record body and content seal are never modified by supersession; only state metadata changes.
3. `history(id)` is deterministic and ordered.
4. Default recall never returns a superseded/deprecated/archived/forgotten record.
5. A write reports failure if the file was not committed; the index is updated only after a successful write.

## Task recovery invariant

On store open, any task record under `tasks/active/` with `status=active` is transitioned to `tasks/interrupted/` with `status=interrupted`. Objective, stage, completed/pending steps, and evidence text are preserved verbatim in the body. Completion is never inferred.
