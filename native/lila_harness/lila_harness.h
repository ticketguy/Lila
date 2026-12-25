/*
 * lila_harness.h — Standalone Pure-C11 Lila Harness (Tool Execution, One-Use Approvals, Traces)
 *
 * Replaces `src/harness/{tools,system_tools,executor,permissions,isolation,approval_*,
 * pending_invocations,verification,world_model}.py` with deterministic C11:
 *   - Governed strictly by `lila_policy_for()` (fail-closed)
 *   - High-risk tools (`bash`, `file_write`) queue into in-memory one-use Owner Approvals
 *     verified via `lila_oia_verify()` (never executed without explicit owner proof!)
 *   - Commands execute inside `lila_sandbox_exec()` (scrubbed env, rlimit/bwrap, redaction)
 *   - Independent verification trace ring for `/traces`
 */

#ifndef LILA_HARNESS_H
#define LILA_HARNESS_H

#include <stddef.h>
#include <stdint.h>
#include "../lila_core/lila_oia.h"
#include "../lila_core/lila_policy.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LILA_HARNESS_MAX_APPROVALS 16
#define LILA_HARNESS_MAX_TRACES    32
#define LILA_HARNESS_MAX_CLOCKS    64

typedef enum {
    LILA_APP_EMPTY    = 0,
    LILA_APP_PENDING  = 1,
    LILA_APP_APPROVED = 2,
    LILA_APP_REJECTED = 3,
    LILA_APP_EXPIRED  = 4
} LilaApprovalState;

typedef struct LilaPendingApproval {
    LilaApprovalState state;
    char              invocation_id[40];
    char              tool[64];
    char              target_arg[512];     /* path or command */
    char              content_arg[16384];  /* optional file_write content (full payload, no silent truncation) */
    char              risk[16];
    uint64_t          created_ms;
    uint64_t          expires_ms;
} LilaPendingApproval;

typedef struct LilaTraceEntry {
    uint64_t seq;
    uint64_t timestamp_ms;
    char     tool[64];
    char     status[24];   /* ok, approval_pending, denied, error */
    int      verified;
    int      exit_code;
    uint64_t duration_ms;
    char     run_id[32];
} LilaTraceEntry;

typedef struct LilaActionClock6 {
    uint64_t seq;
    char     action[48];
    double   observe_ms;
    double   transport_ms;
    double   infer_ms;
    double   dispatch_ms;
    double   app_resp_ms;
    double   feedback_ms;
    int      ok;
} LilaActionClock6;

typedef struct LilaHarness {
    LilaPendingApproval approvals[LILA_HARNESS_MAX_APPROVALS];
    LilaTraceEntry      traces[LILA_HARNESS_MAX_TRACES];
    int                 trace_count;
    uint64_t            trace_seq;
    LilaActionClock6    clocks[LILA_HARNESS_MAX_CLOCKS];
    int                 clock_count;
    uint64_t            clock_seq;
    char                active_sandbox_dir[384];
    uint64_t            sandbox_seq;
    /* Last approval execution result (so the loop can resume the same turn). */
    char                last_exec_id[40];
    char                last_exec_output[4096];
    int                 last_exec_rc;
    char                current_run_id[32];
    int                 auto_approve; /* policy profile: delegated (explicit owner opt-in) */
} LilaHarness;

void lila_harness_init(LilaHarness *h);
void lila_harness_set_run_id(LilaHarness *h, const char *run_id);
void lila_harness_sandbox_begin(LilaHarness *h, char *out_id, size_t id_cap);
void lila_harness_sandbox_end(LilaHarness *h);

/* Translate Windows path `C:\foo\bar` -> `/mnt/c/foo/bar` on Linux/WSL (safe passthrough otherwise) */
void lila_harness_translate_path(const char *in_path, char *out_path, size_t out_cap);

/* Execute a tool call governed by lila_policy_for().
 * Returns:
 *   0 = executed (output in out_buf)
 *   1 = queued for owner approval (invocation_id in out_invocation_id)
 *  <0 = error / denied
 */
int lila_harness_invoke(
    LilaHarness *h,
    const char *tool,
    const char *target_arg,
    const char *content_arg,
    char *out_buf,
    size_t out_cap,
    char out_invocation_id[40]
);

/* Queue an approval without executing (for inline-dispatched tools whose
 * handler lives in the daemon). Returns 0 or <0 if queue full. */
int lila_harness_request_approval(
    LilaHarness *h,
    const char *tool,
    const char *target_arg,
    const char *content_arg,
    char out_invocation_id[40]
);

/* Owner approves or rejects a pending invocation with OIA passphrase verification (strictly one-use) */
int lila_harness_decide_approval(
    LilaHarness *h,
    LilaOiaState *oia,
    const char *invocation_id,
    const char *decision,       /* "approve" or "reject" */
    const char *owner_phrase,
    char *out_exec_buf,
    size_t out_exec_cap,
    char *out_status_str,
    size_t out_status_cap
);

/* Record a verification trace for a native registry handler (public wrapper). */
void lila_harness_trace_native(LilaHarness *h, const char *tool, const char *status,
                               int verified, int exit_code, uint64_t duration_ms);

int lila_harness_approvals_json(LilaHarness *h, char *out_buf, size_t out_cap);
int lila_harness_traces_json(const LilaHarness *h, char *out_buf, size_t out_cap);

void lila_harness_record_clock6(LilaHarness *h, const LilaActionClock6 *c);
int  lila_harness_clocks_json(const LilaHarness *h, char *out, size_t cap);

#ifdef __cplusplus
}
#endif

#endif /* LILA_HARNESS_H */
