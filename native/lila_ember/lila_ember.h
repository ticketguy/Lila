/*
 * lila_ember.h — Ember Diaries harness memory engine (C11, .ember filesystem type)
 *
 * Append-only record store for harness-owned operational memory. Independent
 * of ASI Memory Fabric and of any model provider. Storage is human-readable
 * `.ember` UTF-8 files (Markdown body + front matter), atomic temp+rename,
 * SHA-256 content seals, WAL journal, deterministic lifecycle operations.
 */
#ifndef LILA_EMBER_H
#define LILA_EMBER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EMBER_ID_CAP        64
#define EMBER_NS_CAP        64
#define EMBER_ROOM_CAP      24
#define EMBER_KIND_CAP      24
#define EMBER_TYPE_CAP      24
#define EMBER_STATUS_CAP    16
#define EMBER_SOURCE_CAP    24
#define EMBER_VERIFY_CAP    24
#define EMBER_TAGS_CAP      256
#define EMBER_PATH_CAP      512
#define EMBER_BODY_CAP      8192
#define EMBER_MAX_HITS      16
#define EMBER_TOKEN_CAP     1024

typedef enum {
    EMBER_CAT_EPISODIC = 1,
    EMBER_CAT_PROCEDURAL,
    EMBER_CAT_ENVIRONMENT,
    EMBER_CAT_POLICIES,
    EMBER_CAT_FAILURES,
    EMBER_CAT_TASKS
} EmberCategory;

typedef struct {
    char          id[EMBER_ID_CAP];
    char          namespace[EMBER_NS_CAP];
    EmberCategory category;
    char          record_type[EMBER_TYPE_CAP];   /* document, evidence, proposal, failure, conflict, ... */
    char          memory_kind[EMBER_KIND_CAP];   /* episodic, skill, failure, reflective, connective, raw, unscoped */
    char          room[EMBER_ROOM_CAP];          /* personal, project, task, unscoped */
    int           version;
    char          status[EMBER_STATUS_CAP];      /* active, deprecated, archived, forgotten, interrupted, completed */
    char          source_type[EMBER_SOURCE_CAP]; /* directly_observed, user_provided, tool_result, model_generated, harness_derived, inferred */
    char          verify[EMBER_VERIFY_CAP];      /* unverified, observed, user_confirmed, verified, contradicted, stale */
    float         confidence;
    float         decay_rate;
    uint32_t      access_count;
    uint64_t      last_accessed_ms;
    char          written_by[64];
    char          agent_id[64];
    char          session_id[64];
    char          origin[160];
    char          creation_reason[256];
    char          derived_from[256];
    char          supersedes[EMBER_ID_CAP];
    char          superseded_by[EMBER_ID_CAP];
    char          parent_hash[65];
    char          content_hash[65];
    char          tags[EMBER_TAGS_CAP];
    uint64_t      created_ms;
    uint64_t      updated_ms;
    uint64_t      valid_from_ms;
    uint64_t      valid_until_ms;
    char          body[EMBER_BODY_CAP];
    int           integrity_ok;
    char          path[EMBER_PATH_CAP];
} EmberRecord;

typedef struct {
    const char   *id;                      /* optional; auto if NULL/empty */
    const char   *namespace;               /* default "default" */
    EmberCategory category;
    const char   *record_type;             /* default "document" */
    const char   *memory_kind;             /* default by category */
    const char   *room;                    /* default "unscoped" */
    const char   *source_type;             /* default "harness_derived" */
    const char   *verify;                  /* default "observed" */
    const char   *written_by;              /* default "harness" */
    const char   *agent_id;
    const char   *session_id;
    const char   *origin;
    const char   *creation_reason;
    const char   *derived_from;            /* comma ids */
    const char   *tags;                    /* comma list */
    const char   *body;                    /* required */
    float         confidence;              /* < 0 -> default 0.8 / 1.0 by verify */
    float         decay_rate;              /* default 0 */
    uint64_t      valid_from_ms;
    uint64_t      valid_until_ms;
    int           task_completed;          /* for TASKS: write under tasks/completed */
} EmberInput;

typedef struct {
    const char   *body;                    /* NULL leaves body */
    const char   *tags;
    const char   *verify;
    const char   *source_type;
    float         confidence;              /* < 0 leaves confidence */
    float         decay_rate;              /* < 0 leaves decay */
    uint64_t      valid_until_ms;
} EmberPatch;

typedef struct {
    const char   *query;                   /* required, non-empty */
    int           category;                /* 0 = any, else EmberCategory */
    const char   *room;                    /* NULL/empty = any */
    const char   *verify;                  /* optional exact filter */
    int           include_archived;        /* 0 default */
    int           include_superseded;      /* 0 default */
    int           limit;                   /* 0 -> 8 */
    int           max_tokens;              /* 0 -> EMBER_TOKEN_CAP */
    uint64_t      now_ms;
} EmberQuery;

typedef struct {
    char     id[EMBER_ID_CAP];
    char     category[16];
    char     memory_kind[EMBER_KIND_CAP];
    char     verify[EMBER_VERIFY_CAP];
    float    confidence;
    float    score;
    char     tags[EMBER_TAGS_CAP];
    char     snippet[600];
} EmberHit;

typedef struct LilaEmberEngine LilaEmberEngine;

LilaEmberEngine *lila_ember_open(const char *root_dir, char *err, size_t err_cap);
void             lila_ember_close(LilaEmberEngine *eng);
const char      *lila_ember_root(const LilaEmberEngine *eng);
int              lila_ember_rebuild_index(LilaEmberEngine *eng);
int              lila_ember_count(const LilaEmberEngine *eng);
const EmberRecord *lila_ember_get(const LilaEmberEngine *eng, const char *id);

/* Append-only writes. Never overwrites an existing record file. */
int lila_ember_write(LilaEmberEngine *eng, const EmberInput *in,
                     char *out_id, size_t id_cap, char *err, size_t err_cap);
/* Supersede: writes a new version and links old -> new. */
int lila_ember_update(LilaEmberEngine *eng, const char *id, const EmberPatch *p,
                      char *out_new_id, size_t new_id_cap, char *err, size_t err_cap);
int lila_ember_deprecate(LilaEmberEngine *eng, const char *id, const char *reason);
int lila_ember_archive(LilaEmberEngine *eng, const char *id);
int lila_ember_forget(LilaEmberEngine *eng, const char *id);          /* tombstone, excluded from recall */
int lila_ember_delete_permanent(LilaEmberEngine *eng, const char *id, char *err, size_t err_cap);

int lila_ember_history(const LilaEmberEngine *eng, const char *id,
                       char out_ids[][EMBER_ID_CAP], int max_ids);

int lila_ember_recall(LilaEmberEngine *eng, const EmberQuery *q, EmberHit *out, int max_out);
int lila_ember_context_block(LilaEmberEngine *eng, const char *query, int category,
                             int max_tokens, char *out, size_t out_cap);

/* Ambient context for the model prompt: like lila_ember_context_block, but
 * excludes transient harness task-state bookkeeping (tasks/session records
 * such as harness-current) and archived/completed task snapshots, which
 * describe the current run rather than durable knowledge. Returns 0 and an
 * empty string when nothing durable matches. */
int lila_ember_ambient_block(LilaEmberEngine *eng, const char *query,
                             int max_tokens, char *out, size_t out_cap);

/* Integrity / maintenance */
int lila_ember_verify_integrity(LilaEmberEngine *eng, int *out_bad, int *out_checked);
int lila_ember_recover_interrupted(LilaEmberEngine *eng, int *out_moved);

/* Task state files under tasks/{active,interrupted,completed}/ */
int lila_ember_task_save(LilaEmberEngine *eng, const char *task_id, const char *objective,
                         const char *stage, const char *state_body, int completed);
int lila_ember_task_load(LilaEmberEngine *eng, const char *task_id, EmberRecord *out);

const char *lila_ember_category_dir(EmberCategory c);
const char *lila_ember_category_name(EmberCategory c);
EmberCategory lila_ember_category_from_name(const char *name);

#ifdef __cplusplus
}
#endif

#endif /* LILA_EMBER_H */
