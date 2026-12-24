/*
 * lila_evolve.h — Nexora recursive harness evolution engine (R1/R2)
 *
 * Separate from the protected release kernel. Owns proposals, isolated
 * candidates, reproducible evaluation records, approval bindings, budgets,
 * release tickets and lineage. It never edits protected policy/OIA/sandbox/
 * ledger/release code and cannot promote without owner OIA verification.
 */
#ifndef LILA_EVOLVE_H
#define LILA_EVOLVE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LE_ID_CAP        48
#define LE_COMPONENT_CAP 64
#define LE_DIGEST_CAP    65
#define LE_PATH_CAP      512
#define LE_MAX_TESTS     64
#define LE_MAX_EVIDENCE  16

typedef enum {
    LE_KIND_PROMPT = 1,
    LE_KIND_TOOL_DESC,
    LE_KIND_PROCEDURE,
    LE_KIND_SKILL,
    LE_KIND_MEMORY_POLICY,
    LE_KIND_MODULE_PATCH
} LilaEvolveKind;

typedef enum {
    LE_CAND_PROPOSED = 1,
    LE_CAND_ISOLATED,
    LE_CAND_EVALUATED,
    LE_CAND_APPROVED,
    LE_CAND_PROMOTED,
    LE_CAND_REJECTED,
    LE_CAND_ROLLED_BACK
} LilaCandidateState;

typedef enum {
    LE_EVAL_PENDING = 0,
    LE_EVAL_PASS,
    LE_EVAL_FAIL,
    LE_EVAL_ERROR
} LilaEvalVerdict;

typedef struct {
    int      max_iterations;      /* per evolution cycle */
    uint32_t max_tokens;          /* diagnose/propose budget */
    uint32_t eval_timeout_ms;     /* candidate evaluation timeout */
    uint64_t storage_bytes;       /* candidate workspace quota */
    int      max_concurrent;      /* simultaneous candidates */
    int      require_oia_promote; /* must be 1; 0 rejected at init */
} LilaEvolveBudget;

typedef struct {
    char candidate_id[LE_ID_CAP];
    char proposal_id[LE_ID_CAP];
    char parent_version[LE_ID_CAP];
    char base_digest[LE_DIGEST_CAP];
    LilaEvolveKind kind;
    char component_id[LE_COMPONENT_CAP];
    char content_path[LE_PATH_CAP];
    char candidate_digest[LE_DIGEST_CAP];
    char artifact_digest[LE_DIGEST_CAP]; /* raw SHA-256 of artifact bytes */
    char evidence_ids[LE_MAX_EVIDENCE][LE_ID_CAP];
    int  evidence_count;
    LilaCandidateState state;
    uint64_t created_ms;
} LilaCandidate;

typedef struct {
    char eval_id[LE_ID_CAP];
    char eval_run_id[LE_ID_CAP];
    char candidate_id[LE_ID_CAP];
    char baseline_version[LE_ID_CAP];
    char baseline_digest[LE_DIGEST_CAP];
    char candidate_version[LE_ID_CAP];
    char candidate_digest[LE_DIGEST_CAP];
    char eval_suite_digest[LE_DIGEST_CAP];
    char environment_digest[LE_DIGEST_CAP];
    char eval_digest[LE_DIGEST_CAP];
    LilaEvalVerdict verdict;
    int    tests_total, tests_passed, tests_failed;
    double regression_delta;
    char   results_path[LE_PATH_CAP];
    uint64_t started_ms, finished_ms;
} LilaEvalRecord;

typedef struct {
    char candidate_digest[LE_DIGEST_CAP];
    char target_component[LE_COMPONENT_CAP];
    char evaluation_digest[LE_DIGEST_CAP];
    char evaluation_result[16];
    char deployment_scope[32];
    char approval_nonce[33];
    uint64_t expires_ms;
    char owner_identity[64];
} LilaApprovalBinding;

typedef struct LilaEvolveEngine LilaEvolveEngine;

LilaEvolveEngine *lila_evolve_open(const char *root_dir, const LilaEvolveBudget *budget,
                                   char *err, size_t err_cap);
void lila_evolve_close(LilaEvolveEngine *e);
void lila_evolve_set_release_root(LilaEvolveEngine *e, const char *release_root);

/* R1: diagnosis -> proposal record (proposal-only, no mutation). */
int lila_evolve_diagnose(LilaEvolveEngine *e, const char *failure_cluster, const char *evidence_ids,
                         const char *proposed_component, const char *hypothesis,
                         char out_proposal_id[LE_ID_CAP], char *err, size_t err_cap);

/* R2: create isolated candidate in a workspace, compute stable digests. */
int lila_evolve_candidate_create(LilaEvolveEngine *e, const char *proposal_id, LilaEvolveKind kind,
                                 const char *component_id, const char *base_version,
                                 const char *candidate_file_path,
                                 char out_candidate_id[LE_ID_CAP], char *err, size_t err_cap);

/* R2: run sandboxed evaluation and record reproducible result. */
int lila_evolve_evaluate(LilaEvolveEngine *e, const char *candidate_id, const char *eval_cmd,
                         LilaEvalRecord *out_eval, char *err, size_t err_cap);

/* R3: evaluate a C11 module patch inside an isolated vault copy of source_native_dir. */
int lila_evolve_evaluate_c_patch(LilaEvolveEngine *e, const char *candidate_id,
                                 const char *source_native_dir,
                                 const char *target_rel_path,
                                 const char *make_target,
                                 LilaEvalRecord *out_eval,
                                 char *err, size_t err_cap);

/* R4: bounded post-task self-review (never auto-promotes; logs review + optional proposal). */
typedef struct {
    char objective[512];
    char outcome[32];            /* "verified" | "failed" | "escalated" | "cancelled" */
    unsigned rounds;
    unsigned max_rounds;
    unsigned recoveries;
    unsigned max_recoveries;
    char last_failure[64];
    char trace_summary[1024];
    char model_reflection[1024]; /* optional model-authored reflection */
} LilaTaskReviewInput;

typedef struct {
    int  triggered;              /* 1 if a proposal was logged, 0 otherwise */
    char skip_reason[64];        /* empty if proposal logged, else "cooldown_active" / "clean_run" / etc. */
    char review_id[LE_ID_CAP];
    char proposal_id[LE_ID_CAP];
    char summary[512];
} LilaTaskReviewResult;

int lila_evolve_post_task_review(LilaEvolveEngine *e, const LilaTaskReviewInput *in,
                                 uint64_t cooldown_ms, LilaTaskReviewResult *out,
                                 char *err, size_t err_cap);
int lila_evolve_reviews_json(const LilaEvolveEngine *e, char *out, size_t out_cap);
int lila_evolve_proposals_json(const LilaEvolveEngine *e, char *out, size_t out_cap);
int lila_evolve_decide_proposal(LilaEvolveEngine *e, const char *proposal_id,
                                const char *decision, char *err, size_t err_cap);

int lila_evolve_binding_build(const LilaCandidate *c, const LilaEvalRecord *ev, const char *scope,
                              uint64_t expires_ms, const char *owner_identity, const char *nonce,
                              LilaApprovalBinding *out, char out_hash[LE_DIGEST_CAP]);
int lila_evolve_binding_verify(const LilaCandidate *c, const LilaEvalRecord *ev,
                               const LilaApprovalBinding *b, const char *expected_hash);

/* Request promotion: verify binding/eval, write single-use release ticket. */
int lila_evolve_request_promotion(LilaEvolveEngine *e, const char *candidate_id, const char *eval_id,
                                  const LilaApprovalBinding *binding, const char *binding_hash,
                                  char out_release_ticket[LE_ID_CAP], char *err, size_t err_cap);

/* Promote a ticket via lila_release; requires owner OIA verification (1). */
int lila_evolve_promote(LilaEvolveEngine *e, const char *ticket_id, const char *release_root,
                        int oia_verified, char out_version[LE_ID_CAP], char *err, size_t err_cap);

/* Record rollback in evolution lineage (release rollback is independent). */
int lila_evolve_record_rollback(LilaEvolveEngine *e, const char *component_id,
                                const char *from_version, const char *to_version,
                                char *err, size_t err_cap);

const LilaCandidate *lila_evolve_find_candidate(const LilaEvolveEngine *e, const char *candidate_id);
const LilaEvalRecord *lila_evolve_find_eval(const LilaEvolveEngine *e, const char *eval_id);

int lila_evolve_json(LilaEvolveEngine *e, char *out, size_t out_cap);
int lila_evolve_lineage_json(const LilaEvolveEngine *e, const char *component_id,
                             char *out, size_t out_cap);

/* Human-readable promotion brief for owner review before OIA approval. */
int lila_evolve_promotion_brief(const LilaEvolveEngine *e, const char *candidate_id,
                                const char *eval_id, const char *scope,
                                char *out, size_t out_cap);
int lila_evolve_promotion_brief_json(const LilaEvolveEngine *e, const char *candidate_id,
                                     const char *eval_id, const char *scope,
                                     char *out, size_t out_cap);

/* Canonical approval binding hash (also used by tests/daemon). */
void lila_evolve_binding_hash(const LilaApprovalBinding *b, char out_hex[LE_DIGEST_CAP]);

#ifdef __cplusplus
}
#endif

#endif /* LILA_EVOLVE_H */
