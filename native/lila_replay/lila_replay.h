/*
 * lila_replay.h — trajectory replay & observer analysis over recorded runs
 *
 * Reads the real append-only run files written by the harness
 * (runs/ledger.jsonl, runs/traces.jsonl, runs/blue_knight.jsonl), verifies
 * the ledger hash chain, summarizes tool outcomes, and clusters failures
 * into evidence-bearing diagnosis candidates. No model, no network, stdio only.
 */
#ifndef LILA_REPLAY_H
#define LILA_REPLAY_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int      ledger_entries;
    int      ledger_chain_ok;
    int      ledger_bad_seq;
    int      ledger_by_verdict_verified;
    int      ledger_by_verdict_unverified;
    int      ledger_by_verdict_contradicted;
    int      trace_entries;
    int      trace_ok;
    int      trace_error;
    int      trace_denied;
    int      trace_approval_pending;
    int      trace_verified;
    int      clocks_entries;
    int      clocks_failed;
    int      runs_seen;
    char     top_tool[64];
    int      top_tool_failures;
    char     top_cluster[128];
    int      top_cluster_count;
    char     top_component[64];
    char     top_evidence[768];
} LilaReplaySummary;

/* Analyze runs_dir (real JSONL files). Returns 0 on success. */
int lila_replay_analyze(const char *runs_dir, LilaReplaySummary *out);

/* Summary as JSON (includes clusters array). */
int lila_replay_summary_json(const char *runs_dir, char *out, size_t cap);

/* Replay interpretation: from a recorded trace line (a real JSON struct with
 * tool/status/verified), classify whether the record is honest evidence:
 *   0 = verified observation, 1 = unverified/ok-not-proof, 2 = failed/denied, -1 = malformed. */
int lila_replay_classify_trace_line(const char *line, char *out_tool, size_t tool_cap,
                                    char *out_status, size_t status_cap, int *out_verified);

typedef struct {
    int    baseline_total;
    int    baseline_failed;
    int    recent_total;
    int    recent_failed;
    double baseline_fail_rate;
    double recent_fail_rate;
    double delta;
    int    regression_detected;
} LilaRegressionReport;

int lila_replay_regression_check(const char *runs_dir, int recent_window,
                                 double threshold_delta, LilaRegressionReport *out);
int lila_replay_regression_json(const char *runs_dir, int recent_window,
                                double threshold_delta, char *out, size_t cap);

#ifdef __cplusplus
}
#endif

#endif /* LILA_REPLAY_H */
