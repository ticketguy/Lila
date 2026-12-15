/*
 * lila_capabilities.h — Standalone Pure-C11 Lila Capability Engine
 *
 * Strictly separate from `lila_hub` (the hub connects independent standalones;
 * `lila_capabilities` owns skills, bundles, task-scoped activation, context
 * reclamation, gap tracking, version rollback, and the immutable SHA-256
 * hash-chained audit ledger).
 *
 * Zero malloc, zero external deps, bare-metal MCU ready.
 */

#ifndef LILA_CAPABILITIES_H
#define LILA_CAPABILITIES_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LILA_CAP_MAX_ITEMS    32
#define LILA_CAP_MAX_AUDIT    64
#define LILA_CAP_MAX_GAPS     16

typedef enum {
    LILA_CAP_SKILL  = 1,
    LILA_CAP_BUNDLE = 2
} LilaCapKind;

typedef struct LilaCapabilityItem {
    int         used;
    LilaCapKind kind;
    char        cap_id[64];
    uint32_t    version;
    char        tags[128];
    char        instructions[384];
    char        tools[128];
    uint8_t     sha256[32];
    int         active;            /* 1 = active in current task context */
    uint64_t    last_used_ms;
    /* Previous version snapshot for safe rollback */
    int         has_prev;
    uint32_t    prev_version;
    char        prev_instructions[384];
} LilaCapabilityItem;

typedef struct LilaCapAuditEntry {
    uint64_t seq;
    uint64_t timestamp_ms;
    char     actor[32];
    char     action[24];   /* register, activate, reclaim, evolve, rollback, reject */
    char     cap_id[64];
    char     detail[96];
    uint8_t  prev_hash[32];
    uint8_t  entry_hash[32];
} LilaCapAuditEntry;

typedef struct LilaCapGap {
    int      used;
    uint64_t timestamp_ms;
    char     description[160];
} LilaCapGap;

typedef struct LilaCapabilityEngine {
    LilaCapabilityItem items[LILA_CAP_MAX_ITEMS];
    int                item_count;
    LilaCapAuditEntry  audit[LILA_CAP_MAX_AUDIT];
    int                audit_count;
    uint64_t           audit_seq;
    uint8_t            audit_head_hash[32];
    LilaCapGap         gaps[LILA_CAP_MAX_GAPS];
    int                gap_count;
    uint32_t           reclamations_total;
} LilaCapabilityEngine;

void lila_cap_init(LilaCapabilityEngine *eng);

/* Prompt-injection filter (returns 1 if suspicious instruction text is detected) */
int  lila_cap_has_injection(const char *text);

/* Register or evolve a versioned skill/bundle (auto-computes SHA-256 + rejects injections) */
int  lila_cap_register(
    LilaCapabilityEngine *eng,
    LilaCapKind kind,
    const char *cap_id,
    const char *tags,
    const char *tools,
    const char *instructions,
    const char *actor
);

/* Task-scoped activation & Context Reclamation */
int  lila_cap_activate(LilaCapabilityEngine *eng, const char *cap_id, const char *actor, uint64_t now_ms);
int  lila_cap_deactivate(LilaCapabilityEngine *eng, const char *cap_id, const char *actor);
int  lila_cap_reclaim_idle(LilaCapabilityEngine *eng, uint64_t now_ms, uint64_t idle_ttl_ms);

/* Discovery by keyword/tag (fills matching indices, returns count) */
int  lila_cap_discover(const LilaCapabilityEngine *eng, const char *query, int *out_indices, int max_out);

/* Roll back a capability to its previous version */
int  lila_cap_rollback(LilaCapabilityEngine *eng, const char *cap_id, const char *actor);

/* Record a capability gap for future authoring */
int  lila_cap_record_gap(LilaCapabilityEngine *eng, const char *description, uint64_t now_ms);

/* Verify full SHA-256 hash chain integrity across all audit entries (1=intact, 0=tampered) */
int  lila_cap_verify_audit_chain(const LilaCapabilityEngine *eng);

/* Build bounded transient prompt block containing ONLY currently active capabilities */
int  lila_cap_build_active_context(const LilaCapabilityEngine *eng, char *out_buf, size_t out_cap);

/* JSON serializers for HTTP API */
int  lila_cap_snapshot_json(const LilaCapabilityEngine *eng, char *out_buf, size_t out_cap);
int  lila_cap_audit_json(const LilaCapabilityEngine *eng, char *out_buf, size_t out_cap);

#ifdef __cplusplus
}
#endif

#endif /* LILA_CAPABILITIES_H */
