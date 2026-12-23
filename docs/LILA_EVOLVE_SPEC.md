# `lila_evolve` — Implementation Specification (repo-grounded)

**Scope:** C11 specification for Nexora's recursive harness engine and the separate protected release/rollback module. Architecture context: `docs/NEXORA_RECURSIVE_HARNESS.md`.
**Names:** Lila = whole collective system. Nexora = harness runtime. `lila_evolve` = evolution engine. `lila_release` = protected promotion/rollback subsystem.
**Status:** R1 + R2 core implemented in pass 10 (`native/lila_evolve/lila_evolve.{h,c}`, `native/lila_release/lila_release.{h,c}`, `native/lila_evolve/test_lila_evolve.c`, daemon endpoints under `/harness/evolve/*` and `/harness/release/status`). R2.5 model-behavior eval/trajectory replay, R3 C11 patch workflow, R4 bounded autonomous cycling and LilaHub module registration remain pending.

**Implementation notes (pass 10):**
- `lila_evolve_request_promotion` takes the `LilaApprovalBinding *` and its canonical hash (plus strings for ids) so a single-use ticket can store every bound field. `lila_evolve_promote(e, ticket_id, release_root, oia_verified, out_version, ...)` performs the OIA-gated promotion; a failed `oia_verified` check returns `oia_verification_required`.
- `lila_release_promote` takes plain string fields (no evolve structs) and checks the raw artifact SHA-256 against `candidate_digest`; `lila_release_rollback` takes a marker (`"oia:verified"` or `"auto:regression"`). This keeps the release kernel link-independent of the model and evolution engine.
- Record reload uses append-only stdio index files (`index.tsv` in each evolve subdir, `release/versions-index.tsv`) rather than directory enumeration, so both engines are portable across POSIX/Windows/any filesystem-capable C11 target (Windows cross-compile verified with Zig). `lila_replay` and the ledger file verifier are stdio-only too.
- Evaluation commands always run through `lila_sandbox_exec` as real fixed-argv commands in the candidate workspace and fail closed with `LE_EVAL_ERROR` where no sandbox backend exists. There is no simulated evaluation mode and no mocked model provider; tests use real shell scripts. Pass 11 added `lila_replay` (real recorded-run analysis) and observer-driven diagnosis via `POST /harness/evolve/diagnose-from-observer`.
- Protected targets rejected at diagnose/candidate time: policy kernel, OIA, sandbox, ledger, release, tokens, HAL, and the engines' own paths; symlink and `..` path-escape candidates are rejected.
- Existing foundations referenced below are live in `native/`.

---

## 1. Repository grounding

| Existing component | File(s) | Reused for |
|---|---|---|
| Tool catalog + registry | `native/lila_harness/lila_catalog.{h,c}`, `lila_registry.{h,c}` | candidate surfaces for tool descriptions; `GET /harness/evolve` tools if exposed |
| Harness executor + approval queue | `native/lila_harness/lila_harness.{h,c}` | OIA approval queue (`lila_harness_request_approval`, `lila_harness_decide_approval`), SHA-256 arg digest, `last_exec_*` |
| Capability tokens | `native/lila_harness/lila_tokens.{h,c}` | scoped rollout/deploy grants, revocation |
| Verifier ledger | `native/lila_harness/lila_ledger.{h,c}` | hash-chain pattern for evolution/promotion ledgers |
| UI frame verifier | `native/lila_harness/lila_ui_frame.{h,c}` | behavioural regression signals |
| Ember Diaries | `native/lila_ember/lila_ember.{h,c}` | `proposal`, `failure`, `procedure`, `task` records; candidate/proposal metadata; lineage evidence |
| Conversation events | `native/lila_conversation/lila_conversation.{h,c}` | event/log evidence for diagnosis; user steering |
| Sandbox | `native/lila_sandbox/lila_sandbox.{h,c}` | isolated evaluation and candidate build commands |
| Policy kernel | `native/lila_core/lila_policy.c` | policy decision for any evolve tool; immutable to recursion |
| OIA | `native/lila_core/lila_oia.{h,c}` | owner identity / approval verification |
| Daemon HTTP/SSE | `native/lila_core/lila_daemon.c` | endpoint registration pattern (`/harness/profile`, `/harness/tokens`, `/harness/ledger`, `/conversations/*`) |
| Eval suite | `native/evals/harness_eval.c`, `native/Makefile` `test-eval` | baseline suite; candidate evaluation runner wraps `make test`, `test-new`, `test-eval` |
| SHA-256 | `native/lila_runtime/rt_sha256.{h,c}` | all digests/bindings |
| LilaHub ABI | `native/lila_hub/lila_hub.{h,c}` | register `lila-evolve`/`lila-release` as standalone modules (`LilaPluginDescriptorV1`) |

Policy table entry required (auto or approval as chosen): `evolution_propose`, `evolution_evaluate`, `evolution_promote` (approval), `evolution_rollback` (approval) in `lila_policy.c`.

---

## 2. Subsystem boundaries

```text
Observer (traces, ledger, events, failures)   [existing, append-only]
        │ evidence IDs
Diagnostician (lila_evolve diagnose)          [proposal-only]
        │ LilaProposal
Evolution Engine (lila_evolve)                [candidates, evals, workspaces]
        │ promote request + binding hash
Protected Release Kernel (lila_release)       [versions, promotion ledger, rollback]
        ▲ OIA owner approval
Owner (OIA passphrase + capability token)
```

Rules:
- `lila_evolve` never edits `lila_core/lila_policy.c`, OIA, sandbox, ledger, or `lila_release` files.
- `lila_release` has no dependency on model, inference, daemon HTTP, or `lila_evolve`; it only needs libc + `rt_sha256` + files, so it can roll back while the daemon/model is unhealthy.
- Observer stores are append-only; Diagnostician writes only proposal records; Evolution writes only candidate/eval/workspace data; Release writes only release store.

---

## 3. C11 ABI

### 3.1 `native/lila_evolve/lila_evolve.h`

```c
#define LE_ID_CAP        48
#define LE_COMPONENT_CAP 64
#define LE_DIGEST_CAP    65
#define LE_PATH_CAP      512
#define LE_MAX_TESTS     64
#define LE_MAX_EVIDENCE  16

typedef enum { LE_KIND_PROMPT=1, LE_KIND_TOOL_DESC, LE_KIND_PROCEDURE,
               LE_KIND_SKILL, LE_KIND_MEMORY_POLICY, LE_KIND_MODULE_PATCH } LilaEvolveKind;
typedef enum { LE_CAND_PROPOSED=1, LE_CAND_ISOLATED, LE_CAND_EVALUATED,
               LE_CAND_APPROVED, LE_CAND_PROMOTED, LE_CAND_REJECTED, LE_CAND_ROLLED_BACK } LilaCandidateState;
typedef enum { LE_EVAL_PENDING=0, LE_EVAL_PASS, LE_EVAL_FAIL, LE_EVAL_ERROR } LilaEvalVerdict;

typedef struct {
    int      max_iterations;     /* per evolution cycle */
    uint32_t max_tokens;         /* diagnose/propose budget */
    uint32_t eval_timeout_ms;    /* candidate evaluation timeout */
    uint64_t storage_bytes;      /* candidate workspace quota */
    int      max_concurrent;     /* simultaneous candidates */
    int      require_oia_promote;/* must be 1; 0 rejected at init */
} LilaEvolveBudget;

typedef struct {
    char     candidate_id[LE_ID_CAP];
    char     proposal_id[LE_ID_CAP];
    char     parent_version[LE_ID_CAP];
    char     base_digest[LE_DIGEST_CAP];
    LilaEvolveKind kind;
    char     component_id[LE_COMPONENT_CAP]; /* e.g. "prompt.recovery", "tool.file_read", "procedure.open-folder" */
    char     content_path[LE_PATH_CAP];      /* isolated candidate artifact/diff */
    char     candidate_digest[LE_DIGEST_CAP];/* SHA-256 of candidate artifact + kind + component + base */
    char     evidence_ids[LE_MAX_EVIDENCE][LE_ID_CAP]; /* trace/ledger/event/Ember IDs */
    int      evidence_count;
    LilaCandidateState state;
    uint64_t created_ms;
} LilaCandidate;

typedef struct {
    char     eval_id[LE_ID_CAP];
    char     eval_run_id[LE_ID_CAP];       /* trace/run correlation */
    char     candidate_id[LE_ID_CAP];
    char     baseline_version[LE_ID_CAP];
    char     baseline_digest[LE_DIGEST_CAP];
    char     candidate_version[LE_ID_CAP];
    char     candidate_digest[LE_DIGEST_CAP];
    char     eval_suite_digest[LE_DIGEST_CAP];  /* SHA-256 over eval file manifest */
    char     environment_digest[LE_DIGEST_CAP]; /* OS/arch/compiler/test-harness config hash */
    char     eval_digest[LE_DIGEST_CAP];        /* SHA-256 over canonical result record */
    LilaEvalVerdict verdict;
    int      tests_total, tests_passed, tests_failed;
    double   regression_delta;             /* candidate metric - baseline metric */
    char     results_path[LE_PATH_CAP];    /* results.json with per-test outcomes */
    uint64_t started_ms, finished_ms;
} LilaEvalRecord;

typedef struct {
    char     candidate_digest[LE_DIGEST_CAP];
    char     target_component[LE_COMPONENT_CAP];
    char     evaluation_digest[LE_DIGEST_CAP];
    char     evaluation_result[16];        /* "pass" only */
    char     deployment_scope[32];         /* "prompt", "procedure", "module" */
    char     approval_nonce[33];
    uint64_t expires_ms;
    char     owner_identity[64];           /* OIA owner id / profile hash prefix */
} LilaApprovalBinding;

typedef struct {
    char     version[LE_ID_CAP];
    char     parent_version[LE_ID_CAP];
    char     candidate_id[LE_ID_CAP];
    char     proposal_id[LE_ID_CAP];
    char     evaluation_id[LE_ID_CAP];
    char     approval_binding_hash[LE_DIGEST_CAP];
    char     artifact_digest[LE_DIGEST_CAP];
    char     state[16];                    /* active | superseded | rolled_back */
    uint64_t promoted_ms;
} LilaLineageNode;

LilaEvolveEngine *lila_evolve_open(const char *root_dir, const LilaEvolveBudget *budget, char *err, size_t err_cap);
void              lila_evolve_close(LilaEvolveEngine *e);

/* R1 Diagnostician: analyze observer evidence, create proposal (Ember proposal-compatible record). */
int lila_evolve_diagnose(LilaEvolveEngine *e, const char *failure_cluster, const char *evidence_ids,
                         const char *proposed_component, const char *hypothesis, char out_proposal_id[LE_ID_CAP], char *err, size_t err_cap);

/* R2 candidate: create isolated candidate (copy artifact into workspace, compute candidate_digest). */
int lila_evolve_candidate_create(LilaEvolveEngine *e, const char *proposal_id, LilaEvolveKind kind,
                                 const char *component_id, const char *base_version,
                                 const char *candidate_file_path, char out_candidate_id[LE_ID_CAP], char *err, size_t err_cap);

/* R2 evaluation: runs sandboxed eval command set, records immutable LilaEvalRecord + per-test results. */
int lila_evolve_evaluate(LilaEvolveEngine *e, const char *candidate_id, const char *eval_cmd,
                         LilaEvalRecord *out_eval, char *err, size_t err_cap);

/* Build canonical approval binding + hash; checks candidate/eval digests match. */
int lila_evolve_binding_build(const LilaCandidate *c, const LilaEvalRecord *ev, const char *scope,
                              uint64_t expires_ms, const char *owner_identity, const char *nonce,
                              LilaApprovalBinding *out, char out_hash[LE_DIGEST_CAP]);
int lila_evolve_binding_verify(const LilaCandidate *c, const LilaEvalRecord *ev,
                               const LilaApprovalBinding *b, const char *expected_hash);

/* Request promotion: writes promotion request (does not promote). */
int lila_evolve_request_promotion(LilaEvolveEngine *e, const char *candidate_id, const char *eval_id,
                                  const char *binding_hash, char out_release_ticket[LE_ID_CAP]);

int lila_evolve_json(LilaEvolveEngine *e, char *out, size_t out_cap);
int lila_evolve_lineage_json(const LilaEvolveEngine *e, const char *component_id, char *out, size_t out_cap);
```

### 3.2 `native/lila_release/lila_release.h` (protected, independent)

```c
typedef struct { char version[48]; char parent_version[48]; char artifact_digest[65];
                 char approval_binding_hash[65]; char evidence_ids[512]; uint64_t promoted_ms; } LilaReleaseRecord;

int lila_release_promote(const char *root, const char *component_id, const char *release_root,
                         const char *version, const char *parent_version,
                         const LilaCandidate *cand, const LilaEvalRecord *eval_rec,
                         const LilaApprovalBinding *binding, const char *binding_hash,
                         const char *oia_verified_marker, char *err, size_t err_cap);
/* Restores last-known-good for a component, or a specific version. No model/evolve deps. */
int lila_release_rollback(const char *root, const char *component_id, const char *target_version,
                          char *err, size_t err_cap);
int lila_release_last_known_good(const char *root, const char *component_id, char out_version[48]);
int lila_release_lineage_json(const char *root, const char *component_id, char *out, size_t out_cap);
int lila_release_verify_ledger(const char *root, int *out_bad_seq);
```

Dependencies allowed: libc, `rt_sha256`, filesystem. **No** model, daemon, or `lila_evolve` linkage. Promotions append to `release/promotion-ledger.jsonl` as hash-chained entries (reuse `lila_ledger` code or identical algorithm). Rollback reads `release/last_known_good/<component>.txt` and local version directory; it never asks the model or evolution engine.

---

## 4. Filesystem layout

```text
~/.local/share/lila/
  evolve/
    PROPOSALS/<proposal_id>.ember        # Ember-compatible proposal records (evidence_ids, hypothesis)
    candidates/<candidate_id>/
      candidate.json                     # LilaCandidate metadata
      artifact/<files>                   # isolated candidate content/diff; quota enforced
    evaluations/<eval_id>/
      evaluation.json                    # LilaEvalRecord
      results.json                       # per-test outcomes, stdout tails, hashes
    workspaces/<candidate_id>/           # sandbox build/test workspace (quota; removed/archived after eval)
    lineage/<component_id>.jsonl         # append-only lineage events (candidate, rejected alternatives, eval)
    release_tickets/<ticket_id>.json     # promotion requests awaiting owner approval
    budgets.json                         # active LilaEvolveBudget snapshot
  release/                               # owned exclusively by lila_release
    versions/<component_id>/<version>/   # immutable promoted artifacts + artifact.json (digest)
    promotion-ledger.jsonl               # hash chain: seq, ts, component, version, candidate_digest,
                                         #   eval_digest, binding_hash, parent_version, artifact_digest, prev_hash, hash
    last_known_good/<component_id>.txt   # version id; read by rollback even if evolve is broken
    rollback-log.jsonl
```

Atomic writes: temp + fsync + rename for every candidate.json/evaluation.json/version artifact. Records immutable once written; promotion appends new version directory; rollback updates last-known-good pointer and appends log.

---

## 5. HTTP API contracts (daemon)

All under existing bearer auth; promotion/rollback require OIA owner proof.

| Method & path | Body | Response |
|---|---|---|
| `GET /harness/evolve/status` | — | `{engine:"lila_evolve", budget:{...}, proposals:N, candidates:N, evaluations:N, lineage_tip:{...}}` |
| `POST /harness/evolve/diagnose` | `{failure_cluster, evidence_ids:[...], proposed_component, hypothesis}` | `{proposal_id, state:"proposed"}` |
| `POST /harness/evolve/candidates` | `{proposal_id, kind, component_id, base_version, candidate_path}` | `{candidate_id, candidate_digest, state:"isolated"}` |
| `POST /harness/evolve/evaluate` | `{candidate_id, eval_cmd?}` | `{eval_id, verdict, tests:{total,passed,failed}, regression_delta, eval_digest, eval_suite_digest, eval_run_id}` |
| `POST /harness/evolve/request-promotion` | `{candidate_id, eval_id}` | `{ticket_id, binding:{...}, binding_hash}` |
| `POST /harness/evolve/promote` | `{ticket_id, phrase, nonce}` | OIA verifies phrase; release kernel promotes; `{promoted:true, version, parent_version, lineage_node}` |
| `POST /harness/evolve/rollback` | `{component_id, target_version?, phrase}` | release kernel restores; `{rolled_back:true, version, last_known_good}` |
| `GET /harness/evolve/lineage?component=` | — | `{component, nodes:[{version,parent_version,proposal_id,candidate_id,evaluation_id,approval_binding_hash,state,promoted_ms}]}` |
| `GET /harness/release/status` | — | `{components:{...: {active_version, last_known_good, ledger_ok}}}` |

Promotion flow verification in `POST /harness/evolve/promote`:
1. Load ticket → candidate + evaluation records; recompute `candidate_digest`, `eval_digest`, `binding_hash`.
2. Require `verdict == pass`, `evaluation_result == "pass"`, `expires_ms > now`, `deployment_scope` allowed.
3. Verify OIA phrase (`lila_oia_verify`), consume one-use approval and matching capability token (if configured).
4. Call `lila_release_promote(...)`; on success append lineage node, mark candidate promoted, revoke related candidate tokens, emit SSE `evolution.promoted`.
5. Rollback endpoint calls `lila_release_rollback` directly; does not require `lila_evolve` state.

---

## 6. Budgets enforcement points

| Resource | Enforced by | Behaviour on exhaustion |
|---|---|---|
| iterations per cycle | `lila_evolve` loop counter | stop cycle, emit `budget.exhausted` |
| tokens (diagnose/propose) | daemon model call wrapper / budget counter | reject new proposals in cycle |
| evaluation timeout | sandbox request timeout + eval runner | `LE_EVAL_ERROR`/timeout recorded; candidate rejected |
| workspace storage quota | candidate workspace writer checks total bytes | refuse candidate creation/evaluation |
| concurrent candidates | evolve store checks active candidate count | queue or reject with `concurrency_limit` |
| promotion | OIA approval + binding check (always required; `require_oia_promote` cannot be disabled) | deny |

---

## 7. Evaluation reproducibility details

`lila_evolve_evaluate`:
1. Compute `eval_suite_digest` = SHA-256 over sorted `(path, sha256)` manifest of eval files (`evals/*.c`, fixtures, `Makefile` targets).
2. Compute `environment_digest` = SHA-256 over canonical string `{os, arch, compiler_version, cflags, eval_targets, config_json}`.
3. Copy candidate workspace (never run in live tree); apply candidate file/patch there.
4. Run baseline and candidate with the same command; collect per-test pass/fail, durations, output tails; cap output; record `eval_run_id` (`evalrun-<ts>`).
5. Build canonical `LilaEvalRecord`, compute `eval_digest` = SHA-256 over canonical JSON of the record (excluding `eval_digest` itself).
6. Write `evaluation.json` + `results.json` atomically; append lineage event.
7. Verdict: pass iff `tests_failed == 0`, `regression_delta >= 0` on frozen cases, and target metric improves.

---

## 8. Approval binding (canonicalization)

`binding_hash = SHA-256(candidate_digest + "|" + target_component + "|" + evaluation_digest + "|" + evaluation_result + "|" + deployment_scope + "|" + approval_nonce + "|" + expires_ms + "|" + owner_identity)`.
- `approval_nonce` = random 16 bytes hex from `lila_hal_random_bytes` (CSPRNG).
- Promotion recomputes the hash from stored records; any mismatch fails closed.
- One approval is single-use: recorded in `release_tickets/<ticket>.json` with consumed state + release ledger; reuse rejected.
- The model never sees or supplies the owner phrase; OIA verification stays in the protected path.

---

## 9. Evolution lineage contract

Each lineage event (JSONL) contains:
`{seq, ts_ms, component_id, type: "proposal|candidate_created|evaluated|rejected|approved|promoted|rolled_back", proposal_id, candidate_id, parent_version, version, evaluation_id, verdict, regression_delta, approval_binding_hash, evidence_ids[], note}`.
Queries answered by `GET /harness/evolve/lineage` and `lila_release_lineage_json`: why introduced, motivating failure evidence, rejected alternatives, justification, measured outcome, rollback target.

---

## 10. Test plan

**Unit (`native/lila_evolve/test_lila_evolve.c`, `test_lila_release.c`, part of `test-new` / `test-evolve`):**
- Proposal record creation with evidence IDs; candidate creation computes stable digests; changing one byte changes `candidate_digest`.
- Budget limits: max candidates, storage quota, token/iteration counters, malformed budget rejected (`require_oia_promote=0` refused).
- Evaluation record reproducibility: same inputs → same `eval_suite_digest`/`environment_digest`; different candidate → different `eval_digest`; failed tests → verdict fail.
- Binding: canonical hash stable; modified candidate digest or expired timestamp fails verification; nonce uniqueness.
- Release kernel: promote writes version + ledger chain; `lila_release_verify_ledger` detects tampering; rollback restores last-known-good with `lila_evolve` absent/blocked; rollback log append.
- Lineage: parent/child chain preserved; rejected candidate remains queryable.
**Adversarial:**
- Approval for candidate A cannot promote candidate B; modified candidate fails binding.
- Candidate path escape/symlink attempts rejected; oversized workspaces rejected.
- Promote with missing/failed evaluation denied; reuse of consumed approval denied; expired approval denied.
- Rollback attempts with invalid digest denied; release kernel has no policy/evolve mutation symbols.
**Integration (daemon, mock provider):**
- HTTP happy path: diagnose → candidate → evaluate → request-promotion → OIA approve → promote; SSE event; lineage JSON.
- Rollback via HTTP restores prior version and survives daemon restart; release ledger intact.
- Candidate cannot alter `lila_policy.c`/OIA/sandbox (protected file list check).
**Performance/reliability:**
- Measure proposal/candidate/eval metadata memory, write latency, eval timeout enforcement, restart reload of evolve store and release store.

---

## 11. Implementation phases (mapped to files)

1. **R1 (Observer/Diagnostician):** add `lila_evolve` headers + proposal store + `POST /harness/evolve/diagnose`, `GET /harness/evolve/status`; add structured failure-event emission in daemon (on failed/blocked run append Ember failure + event). Tests for proposals/status.
2. **R2:** add candidate/eval modules, sandboxed eval runner, `lila_release` promote/rollback/ledger, OIA-bound promote endpoint, lineage; harness eval suite extension (`evals/evolve_eval.c`).
3. **R2.5:** behavioural verification on real recorded runs (no mocks): `lila_replay` trajectory replay/observer over `runs/` files + `POST /harness/evolve/diagnose-from-observer` (landed pass 11); next, a live real-model behavior eval on the configured local model and a continuous regression monitor.
4. **R3:** candidate C11 patch workflow (diff → sandbox copy → `make all test test-new asan` → eval) with protected-file allowlist; staged rollout through `lila_release`.
5. **R4:** scheduler for bounded autonomous cycles; budget/service metrics; owner revoke; regression monitor reading ledger/frames/traces.

Each phase ships with docs update in `HARNESS_STUDY.html` section 09/11 and status in `docs/`.
