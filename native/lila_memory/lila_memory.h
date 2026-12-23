/*
 * lila_memory.h — Pure-C11 Lila Memory Engine (Markdown backend, swappable)
 *
 * Temporary filesystem memory while model-file (Memory Fabric) research is
 * paused. The harness talks only to `LilaMemoryBackend`; the built-in
 * Markdown backend can be swapped for a Memory Fabric backend later without
 * changing tools, context injection, or compaction.
 *
 * Taxonomy mirrors Memory Fabric slots where it makes sense on disk:
 *   type (fact/preference/constraint/project/procedure/episode/failure/working_state)
 *   scope (global | project:<name> | agent:<id> | task:<id>)
 *   room (owner/public/shared)
 *   confidence (0..1), epistemic (observed/inferred/verified/rumor/contradicted)
 *   validity window, supersedes/superseded_by, source, SHA-256 content seal.
 *
 * Memory is data, never authority: entries cannot change policy or grants.
 */
#ifndef LILA_MEMORY_H
#define LILA_MEMORY_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LILA_MEM_ID_CAP          80
#define LILA_MEM_SCOPE_CAP       64
#define LILA_MEM_ROOM_CAP        32
#define LILA_MEM_TAGS_CAP        160
#define LILA_MEM_SOURCE_CAP      160
#define LILA_MEM_BODY_CAP        4096
#define LILA_MEM_PATH_CAP        512
#define LILA_MEM_MAX_HITS        16
#define LILA_MEM_MAX_TOKENS      1024
#define LILA_MEM_STATE_STEPS     16
#define LILA_MEM_STATE_FILES     16
#define LILA_MEM_STATE_CHECKS    16
#define LILA_MEM_STATE_FACTS     16
#define LILA_MEM_STATE_QUESTIONS 8
#define LILA_MEM_STATE_LINE_CAP  400

typedef enum {
    LILA_MEM_FACT = 1,
    LILA_MEM_PREFERENCE,
    LILA_MEM_CONSTRAINT,
    LILA_MEM_PROJECT,
    LILA_MEM_PROCEDURE,
    LILA_MEM_EPISODE,
    LILA_MEM_FAILURE,
    LILA_MEM_WORKING_STATE
} LilaMemType;

typedef enum {
    LILA_EPI_OBSERVED = 1,
    LILA_EPI_INFERRED,
    LILA_EPI_VERIFIED,
    LILA_EPI_RUMOR,
    LILA_EPI_CONTRADICTED
} LilaEpistemic;

typedef struct {
    char          id[LILA_MEM_ID_CAP];
    LilaMemType   type;
    char          scope[LILA_MEM_SCOPE_CAP];
    char          room[LILA_MEM_ROOM_CAP];
    char          tags[LILA_MEM_TAGS_CAP];
    float         confidence;               /* 0.0 .. 1.0 */
    LilaEpistemic epistemic;
    char          source[LILA_MEM_SOURCE_CAP];
    uint64_t      created_ms;
    uint64_t      updated_ms;
    uint64_t      valid_from_ms;            /* 0 = open */
    uint64_t      valid_until_ms;           /* 0 = open */
    char          supersedes[LILA_MEM_ID_CAP];
    char          superseded_by[LILA_MEM_ID_CAP];
    char          body[LILA_MEM_BODY_CAP];
    uint8_t       sha256[32];               /* seal over canonical body */
    int           integrity_ok;             /* 0 if file seal did not match */
    uint32_t      access_count;             /* in-memory index only */
    uint64_t      last_access_ms;
    char          path[LILA_MEM_PATH_CAP];  /* backing file (md backend) */
} LilaMemEntry;

typedef struct {
    LilaMemType type;
    const char *scope;        /* NULL -> "global" */
    const char *room;         /* NULL -> "owner" */
    const char *tags;         /* comma list, may be NULL */
    const char *body;
    float       confidence;   /* < 0 -> default by type */
    LilaEpistemic epistemic;  /* 0 -> OBSERVED */
    const char *source;       /* may be NULL */
    const char *id;           /* NULL/empty -> generated slug */
    uint64_t    valid_from_ms;
    uint64_t    valid_until_ms;
    const char *supersedes;   /* may be NULL */
} LilaMemoryInput;

typedef struct {
    const char   *query;            /* required, non-empty */
    const char   *scope;            /* NULL/empty = no scope boost */
    const char   *room;             /* NULL/empty = any room */
    int           limit;            /* 0 -> 8, max LILA_MEM_MAX_HITS */
    int           include_inferred; /* 1 -> include inferred + rumor */
    int           include_contradicted; /* 1 -> include contradicted */
    int           max_tokens;       /* 0 -> LILA_MEM_MAX_TOKENS */
    uint64_t      now_ms;
} LilaMemoryQuery;

typedef struct {
    char       id[LILA_MEM_ID_CAP];
    char       scope[LILA_MEM_SCOPE_CAP];
    LilaMemType type;
    LilaEpistemic epistemic;
    float      confidence;
    float      score;
    char       tags[LILA_MEM_TAGS_CAP];
    char       snippet[600];
} LilaMemoryHit;

typedef struct {
    char scope[LILA_MEM_SCOPE_CAP];
    char objective[512];
    char mode[16];
    char steps[LILA_MEM_STATE_STEPS][LILA_MEM_STATE_LINE_CAP];
    int  step_count;
    int  current_step;
    char files_touched[LILA_MEM_STATE_FILES][256];
    int  files_count;
    char checks[LILA_MEM_STATE_CHECKS][160];
    int  checks_count;
    char facts[LILA_MEM_STATE_FACTS][256];
    int  facts_count;
    char open_questions[LILA_MEM_STATE_QUESTIONS][256];
    int  questions_count;
} LilaWorkingState;

/* Opaque-ish engine: callers allocate one and call init/free. */
typedef struct LilaMemoryEngine LilaMemoryEngine;

/* Backend vtable: Markdown now, Memory Fabric later. */
typedef struct LilaMemoryBackend {
    const char *name;
    int  (*init)(void *self, const char *root_dir);
    int  (*remember)(void *self, const LilaMemoryInput *in, char *out_id, size_t id_cap, char *err, size_t err_cap);
    int  (*update)(void *self, const char *id, const char *body, float confidence, int set_confidence,
                   LilaEpistemic set_epistemic, int set_epistemic_flag, char *err, size_t err_cap);
    int  (*forget)(void *self, const char *id);
    int  (*recall)(void *self, const LilaMemoryQuery *q, LilaMemoryHit *out, int max_out);
    const LilaMemEntry *(*get)(void *self, const char *id);
    int  (*load_state)(void *self, const char *scope, LilaWorkingState *out);
    int  (*save_state)(void *self, const LilaWorkingState *st);
    void (*shutdown)(void *self);
} LilaMemoryBackend;

/* Lifecycle (Markdown backend bound by default). */
LilaMemoryEngine *lila_memory_open(const char *root_dir, char *err, size_t err_cap);
void              lila_memory_close(LilaMemoryEngine *mem);
const char       *lila_memory_root(const LilaMemoryEngine *mem);
int               lila_memory_reload(LilaMemoryEngine *mem);
int               lila_memory_count(const LilaMemoryEngine *mem);
const LilaMemEntry *lila_memory_get(const LilaMemoryEngine *mem, const char *id);
const LilaMemoryBackend *lila_memory_backend(const LilaMemoryEngine *mem);

/* Core operations (through the bound backend). */
int lila_memory_remember(LilaMemoryEngine *mem, const LilaMemoryInput *in,
                         char *out_id, size_t id_cap, char *err, size_t err_cap);
int lila_memory_update(LilaMemoryEngine *mem, const char *id, const char *body,
                       float confidence, int set_confidence,
                       LilaEpistemic epistemic, int set_epistemic,
                       char *err, size_t err_cap);
int lila_memory_forget(LilaMemoryEngine *mem, const char *id);
int lila_memory_recall(LilaMemoryEngine *mem, const LilaMemoryQuery *q,
                       LilaMemoryHit *out, int max_out);
int lila_memory_mark_contradicted(LilaMemoryEngine *mem, const char *id, const char *detail);

/* Context injection: bounded `[MEMORY]` block with id/confidence labels. */
int lila_memory_context_block(LilaMemoryEngine *mem, const char *query,
                              const char *scope, int max_tokens,
                              char *out, size_t out_cap);

/* Working state persistence. */
int lila_memory_state_save(LilaMemoryEngine *mem, const LilaWorkingState *st);
int lila_memory_state_load(LilaMemoryEngine *mem, const char *scope, LilaWorkingState *out);

/* Serialization helpers for tool results / HTTP. Return length or < 0. */
int lila_memory_hits_json(const LilaMemoryHit *hits, int count, char *out, size_t out_cap);
int lila_memory_entry_json(const LilaMemEntry *e, char *out, size_t out_cap);

/* Taxonomy helpers (useful for tools and tests). */
const char *lila_mem_type_str(LilaMemType t);
LilaMemType lila_mem_type_from_str(const char *s);
const char *lila_mem_epistemic_str(LilaEpistemic e);
LilaEpistemic lila_mem_epistemic_from_str(const char *s);

#ifdef __cplusplus
}
#endif

#endif /* LILA_MEMORY_H */
