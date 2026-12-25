# Ember Diaries — Memory Record Schema (v1.0, `.ember` filesystem type)

A memory record is one immutable `.ember` file. The front matter is line-oriented; the body is Markdown. Identity and content are sealed by `content_hash`.

## File envelope

```text
---EMBER 1.0
<key>: <value>          (one per line)
---END
<Markdown body>
```

- Encoding: UTF-8. Line endings normalized to `\n` on write.
- Unknown keys: preserved for forward compatibility on read (known keys parsed; unknown ignored in engine v1).
- Required keys on write: `id`, `category`, `record_type`, `version`, `status`, `created`, `content_hash`, `body`.
- `content_hash` = SHA-256 of `id|version|record_type|supersedes|body`. State transitions (`status`, `superseded_by`, `updated`, `access_count`, `last_accessed`) do not change the seal.

## Keys

| Key | Type | Notes |
|---|---|---|
| `id` | slug | stable; `[a-z0-9_-]`, unique in store |
| `namespace` | string | default `default`; e.g. `project:lila` |
| `category` | enum | `episodic`, `procedural`, `environment`, `policies`, `failures`, `tasks` |
| `record_type` | enum | `document`, `evidence`, `proposal`, `failure`, `conflict`, `session`, `node`, `edge`, `feedback` |
| `memory_kind` | enum | `episodic`, `skill`, `failure`, `reflective`, `connective`, `raw`, `unscoped` |
| `room` | enum | `personal`, `project`, `task`, `unscoped` |
| `version` | int | 1 for new; +1 per supersession |
| `status` | enum | `active`, `superseded`, `deprecated`, `archived`, `forgotten`, `interrupted`, `completed` |
| `created`, `updated` | ISO-8601 UTC | `YYYY-MM-DDTHH:MM:SSZ` |
| `valid_from`, `valid_until` | ISO-8601 UTC or empty | bi-temporal window; expired records excluded from recall |
| `supersedes`, `superseded_by` | id | append-only version chain |
| `parent_hash` | hex | previous version's `content_hash` |
| `content_hash` | hex | seal over immutable identity + body |
| `source_type` | enum | `directly_observed`, `user_provided`, `tool_result`, `model_generated`, `harness_derived`, `inferred`, `imported` |
| `verify` | enum | `unverified`, `observed`, `user_confirmed`, `verified`, `contradicted`, `stale` |
| `confidence` | float 0..1 | default by verify: verified/user_confirmed 1.0, observed 0.8, unverified 0.5, contradicted 0.2 |
| `decay_rate` | float | 0 = no decay; failures and policies normally 0 |
| `access_count`, `last_accessed` | int, ISO | retrieval history |
| `written_by`, `agent_id`, `session_id` | string | provenance who |
| `origin`, `creation_reason` | string | provenance where / why |
| `derived_from` | comma ids | evidence/provenance links |
| `tags` | comma list | retrieval index |

## Category defaults

| Category | Directory | Default kind | Default verify |
|---|---|---|---|
| episodic | `episodic/` | `episodic` | `observed` |
| procedural | `procedural/` | `skill` | `unverified` |
| environment | `environment/` | `unscoped` | `observed` |
| policies | `policies/` | `unscoped` | `observed` |
| failures | `failures/` | `failure` | `observed` |
| tasks | `tasks/active\|interrupted\|completed/` | `episodic` | `observed` |

Kind, room, and category are never inferred at recall.

## Rules

1. Memory is data, never authority. No record grants permissions or edits policy.
2. `verify: verified` only from a verification source or explicit owner confirmation; model hypotheses use `source_type: model_generated`, `verify: unverified` or `contradicted`.
3. Conflicting records are preserved; never delete the older record on contradiction.
4. Prompt-injection phrases are rejected on write; `key=value` secrets are redacted before storage.
5. Body cap 8 KB; IDs reject path separators.
