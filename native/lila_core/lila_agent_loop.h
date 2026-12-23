#ifndef LILA_AGENT_LOOP_H
#define LILA_AGENT_LOOP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LILA_AGENT_MAX_STEPS      12
#define LILA_AGENT_MAX_DISPATCHED 64

typedef enum {
    LILA_EXEC_ADAPTIVE = 0,
    LILA_EXEC_PLANNED  = 1
} LilaExecMode;

typedef enum {
    LILA_AGENT_PLANNING = 0,
    LILA_AGENT_ACTING,
    LILA_AGENT_OBSERVING,
    LILA_AGENT_EVALUATING,
    LILA_AGENT_RECOVERING,
    LILA_AGENT_REPLANNING,
    LILA_AGENT_VERIFYING,
    LILA_AGENT_VERIFIED,
    LILA_AGENT_PENDING_APPROVAL,
    LILA_AGENT_BLOCKED,
    LILA_AGENT_FAILED
} LilaAgentState;

typedef enum {
    LILA_FAIL_NONE = 0,
    LILA_FAIL_ACTION_ERROR,
    LILA_FAIL_TRANSIENT_ENV,
    LILA_FAIL_FOCUS_MISMATCH,
    LILA_FAIL_NO_SCREEN_CHANGE,
    LILA_FAIL_UNEXPECTED_STATE,
    LILA_FAIL_UNCONFIGURED_HANDLER,
    LILA_FAIL_NO_PROGRESS,
    LILA_FAIL_BUDGET_EXHAUSTED,
    LILA_FAIL_POLICY_DENIED,
    LILA_FAIL_TIMEOUT,
    LILA_FAIL_INVALID_ARGS,
    LILA_FAIL_NOT_FOUND
} LilaFailureKind;

typedef enum {
    LILA_DECIDE_CONTINUE = 0,
    LILA_DECIDE_ADVANCE,
    LILA_DECIDE_RECOVER,
    LILA_DECIDE_REPLAN,
    LILA_DECIDE_VERIFY,
    LILA_DECIDE_ESCALATE,
    LILA_DECIDE_FINISH,
    LILA_DECIDE_FAIL
} LilaLoopDecision;

typedef struct {
    char     desc[192];
    char     expected_outcome[192];
    int      status; /* 0=pending, 1=active, 2=done, 3=failed */
    unsigned retries;
    unsigned actions_dispatched;
    int      requires_ui_frame;
    char     verification_evidence[192];
} LilaTaskStep;

typedef struct {
    uint64_t action_id;
    char     tool[32];
    char     target[128];
    char     content[256];
    int      dispatched;
    int      ok;
} LilaAgentAction;

typedef struct {
    int             ok;
    int             is_os_ui;
    int             is_pure_observe;
    int             screen_changed;
    int             has_pending_approval;
    LilaFailureKind explicit_failure;
    uint64_t        frame_ms;
    char            fg_window[96];
    char            evidence[256];
} LilaAgentObservation;

typedef struct {
    uint64_t             task_id;
    char                 objective[512];
    LilaExecMode         mode;
    LilaAgentState       state;
    LilaFailureKind      last_failure;

    LilaTaskStep         steps[LILA_AGENT_MAX_STEPS];
    size_t               step_count;
    size_t               current_step;

    uint64_t             next_action_id;
    LilaAgentAction      last_action;
    uint64_t             dispatched_ids[LILA_AGENT_MAX_DISPATCHED];
    size_t               dispatched_count;

    LilaAgentObservation last_obs;

    unsigned             round;
    unsigned             max_rounds;
    unsigned             hard_max_rounds;   /* adaptive extension ceiling */
    unsigned             round_extensions;
    uint64_t             max_tokens;        /* 0 = unlimited */
    uint64_t             tokens_used;
    unsigned             retries;
    unsigned             recovery_attempts;
    unsigned             max_recoveries;
    unsigned             no_progress_streak;
    unsigned             repeated_action_streak;
    int                  cycle_detected;
    uint64_t             action_digests[8];
    unsigned             digest_count;
    unsigned             digest_pos;

    uint64_t             started_ms;
    uint64_t             deadline_ms;

    int                  any_os_ui_acted;
    int                  has_pending_approval;
    int                  last_obs_fresh;
    int                  post_act_frame_seen;
    int                  verified_after_last_act;
    unsigned             verify_redirects;
    int                  completion_verified;
    int                  independent_evidence;
    int                  require_independent_evidence;
    uint64_t             last_action_ms;
    uint64_t             last_frame_ms;
    uint64_t             last_action_frame_seq;
    uint64_t             last_frame_seq;
    uint64_t             screen_stable_ms;
    int                  screen_animating;
    int                  scroll_at_end;

    char                 phase_label[128];
    char                 blocked_question[256];
} LilaAgentTask;

void lila_agent_task_init(
    LilaAgentTask *t,
    uint64_t task_id,
    const char *objective,
    LilaExecMode mode,
    uint64_t now_ms
);

int lila_agent_task_add_step(
    LilaAgentTask *t,
    const char *desc,
    const char *expected_outcome
);

/* Completes only the active planned step after usable evidence is available.
   Returns 1=pass, 0=observed failure, -1=invalid step/evidence, -2=needs fresh UI frame. */
int lila_agent_task_verify_step(LilaAgentTask *t, size_t step_index,
                                int passed, const char *evidence);

uint64_t lila_agent_task_begin_action(
    LilaAgentTask *t,
    const char *tool,
    const char *target,
    const char *content,
    uint64_t explicit_action_id
);

LilaFailureKind lila_agent_task_classify_failure(int ok, const char *evidence);

/* Typed failure classification from a structured tool result (parses JSON
 * "error"/"status"/"timed_out"/"ok":false and known error codes) with a
 * legacy free-text fallback for non-JSON outputs. */
LilaFailureKind lila_agent_task_classify_result(const char *result_json, int rc);

/* Budgets: rounds, tokens and wall-clock. `budget_exhausted` returns 1 and
 * records a clean escalation state when any budget is spent. */
void lila_agent_task_set_budget(LilaAgentTask *t, unsigned max_rounds,
                                uint64_t max_tokens, uint64_t max_wall_ms,
                                uint64_t now_ms);
void lila_agent_task_add_tokens(LilaAgentTask *t, uint64_t tokens);
int  lila_agent_task_budget_exhausted(LilaAgentTask *t, uint64_t now_ms);

/* Called when a planned step is verified: adaptively extends the round
 * budget (bounded by hard_max_rounds) and clears cycle state. */
void lila_agent_task_note_progress(LilaAgentTask *t, uint64_t now_ms);

LilaLoopDecision lila_agent_task_observe_and_evaluate(
    LilaAgentTask *t,
    const LilaAgentObservation *obs,
    uint64_t now_ms
);

int lila_agent_task_can_claim_done(
    LilaAgentTask *t,
    const char *proposed_reply,
    int *out_needs_verify
);

void lila_agent_task_build_directive(
    const LilaAgentTask *t,
    LilaLoopDecision dec,
    const char *tool_results,
    char *out,
    size_t cap
);

void lila_agent_task_update_perception(
    LilaAgentTask *t,
    uint64_t frame_seq,
    uint64_t frame_ms,
    uint64_t stable_ms,
    int is_animating,
    int scroll_at_end
);

void lila_agent_task_to_json(const LilaAgentTask *t, char *out, size_t cap);

const char *lila_agent_state_name(LilaAgentState s);
const char *lila_failure_kind_name(LilaFailureKind f);

#ifdef __cplusplus
}
#endif

#endif /* LILA_AGENT_LOOP_H */
