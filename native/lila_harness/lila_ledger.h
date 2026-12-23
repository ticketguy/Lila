/*
 * lila_ledger.h — Standalone Pure-C11 verifier ledger (hash-chained evidence)
 *
 * Every verification verdict is appended with a SHA-256 chain link so the
 * evidence record is tamper-evident. A separate durable JSONL copy can be
 * appended to disk for replay and audit.
 */
#ifndef LILA_LEDGER_H
#define LILA_LEDGER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LILA_LEDGER_MAX 256
#define LILA_LEDGER_RUN_CAP 32
#define LILA_LEDGER_TOOL_CAP 64
#define LILA_LEDGER_VERDICT_CAP 16
#define LILA_LEDGER_SOURCE_CAP 24
#define LILA_LEDGER_EVIDENCE_CAP 256
#define LILA_LEDGER_HASH_CAP 65

typedef struct {
    uint64_t seq;
    uint64_t ts_ms;
    char     run_id[LILA_LEDGER_RUN_CAP];
    unsigned step;
    char     tool[LILA_LEDGER_TOOL_CAP];
    char     verdict[LILA_LEDGER_VERDICT_CAP]; /* verified | unverified | contradicted */
    char     source[LILA_LEDGER_SOURCE_CAP];   /* harness | readback | frame | verifier | owner */
    char     evidence[LILA_LEDGER_EVIDENCE_CAP];
    char     prev_hash[LILA_LEDGER_HASH_CAP];
    char     hash[LILA_LEDGER_HASH_CAP];
} LilaLedgerEntry;

typedef struct {
    LilaLedgerEntry entries[LILA_LEDGER_MAX];
    int             count;
    uint64_t        seq;
    char            head_hash[LILA_LEDGER_HASH_CAP];
} LilaLedger;

void lila_ledger_init(LilaLedger *l);

/* Append one verdict with a SHA-256 chain link; returns seq (>0) or 0 on failure. */
uint64_t lila_ledger_append(LilaLedger *l, const char *run_id, unsigned step,
                            const char *tool, const char *verdict, const char *source,
                            const char *evidence, uint64_t now_ms);

/* Append + write one JSON line to `path` (durable audit/replay copy). */
uint64_t lila_ledger_append_file(LilaLedger *l, const char *path, const char *run_id, unsigned step,
                                 const char *tool, const char *verdict, const char *source,
                                 const char *evidence, uint64_t now_ms);

/* Verify the full chain. Returns 0 when intact, else 1-based index of first bad entry. */
int lila_ledger_verify_chain(const LilaLedger *l);

/* Load a persisted JSONL ledger (written by lila_ledger_append_file). Parses up
 * to LILA_LEDGER_MAX entries and verifies the full on-disk hash chain. Returns 0
 * when the file parses and the chain is intact; non-zero when malformed or
 * tampered, with *out_bad_seq set to the 1-based bad line when available. */
int lila_ledger_load_file(LilaLedger *l, const char *path, int *out_bad_seq);
int lila_ledger_verify_file(const char *path, int *out_bad_seq);

/* Count entries matching optional filters (NULL/empty = any). */
int lila_ledger_count_verdict(const LilaLedger *l, const char *verdict);

/* Serialize entries (optional run_id and verdict filters) to a JSON array. */
int lila_ledger_json(const LilaLedger *l, const char *run_id_filter,
                     const char *verdict_filter, char *out, size_t cap);

#ifdef __cplusplus
}
#endif

#endif /* LILA_LEDGER_H */
