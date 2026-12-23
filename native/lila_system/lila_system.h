/*
 * lila_system.h — Pure C11 Sentinel, Perception, and Workstation Core
 *
 * Replaces:
 *   - `src/sentinel/`     (read-only host CPU/RAM/disk/uptime triage)
 *   - `src/perception/`   (one-shot CSPRNG owner gesture tokens with TTL)
 *   - `src/workstation/`  (zero-malloc workstation tool & surface registry)
 */

#ifndef LILA_SYSTEM_H
#define LILA_SYSTEM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1. Sentinel Read-Only Host Health, Hardware & Performance Snapshot */
typedef struct LilaSentinelSnapshot {
    uint32_t cpu_cores;
    uint32_t cpu_mhz;
    double   cpu_usage_pct;
    uint64_t mem_total_mb;
    uint64_t mem_avail_mb;
    uint64_t swap_total_mb;
    uint64_t swap_free_mb;
    uint64_t disk_total_mb;
    uint64_t disk_free_mb;
    uint64_t daemon_rss_mb;
    uint64_t uptime_sec;
    double   load_1m;
    char     cpu_model[96];
    char     arch[24];
    char     kernel[64];
    char     gpu_hint[64];
    char     thermals[128];
    char     fans[96];
    char     battery[96];
    char     components[192];
    char     highest_tier[16]; /* "normal", "elevated", "critical" */
} LilaSentinelSnapshot;

void lila_sentinel_collect(const char *disk_path, LilaSentinelSnapshot *out);
int  lila_sentinel_json(const LilaSentinelSnapshot *snap, char *out_buf, size_t out_cap);

/* 2. Perception One-Shot Owner Gesture Token Store (Zero Malloc) */
#define LILA_PERCEPTION_MAX_TOKENS 8

typedef struct LilaGestureToken {
    int      active;
    char     token_hex[33];
    char     scope[32];
    uint64_t expires_ms;
} LilaGestureToken;

typedef struct LilaPerceptionStore {
    LilaGestureToken slots[LILA_PERCEPTION_MAX_TOKENS];
} LilaPerceptionStore;

void lila_perception_init(LilaPerceptionStore *st);
int  lila_perception_issue_gesture(LilaPerceptionStore *st, const char *scope, uint64_t ttl_ms,
                                   char out_token_hex[33]);
int  lila_perception_consume_gesture(LilaPerceptionStore *st, const char *token_hex,
                                     const char *expected_scope);

/* 3. Workstation Tool Registry (Zero Malloc) */
#define LILA_WS_MAX_TOOLS 32

typedef struct LilaWorkstationTool {
    int  active;
    char name[48];
    char category[32];
    int  requires_approval;
} LilaWorkstationTool;

typedef struct LilaWorkstation {
    LilaWorkstationTool tools[LILA_WS_MAX_TOOLS];
    int                 count;
} LilaWorkstation;

void lila_workstation_init(LilaWorkstation *ws);
int  lila_workstation_register(LilaWorkstation *ws, const char *name, const char *category, int req_approval);
int  lila_workstation_json(const LilaWorkstation *ws, char *out_buf, size_t out_cap);

#ifdef __cplusplus
}
#endif

#endif /* LILA_SYSTEM_H */
