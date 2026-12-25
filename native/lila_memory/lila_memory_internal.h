/*
 * lila_memory_internal.h — shared internals between lila_memory.c and lila_memory_md.c
 */
#ifndef LILA_MEMORY_INTERNAL_H
#define LILA_MEMORY_INTERNAL_H

#include "lila_memory.h"

#ifdef __cplusplus
extern "C" {
#endif

struct LilaMemoryEngine {
    char                 root[LILA_MEM_PATH_CAP];
    LilaMemEntry        *entries;
    int                  count;
    int                  cap;
    int                  load_errors;
    int                  integrity_failures;
    const LilaMemoryBackend *backend;
};

/* Utilities shared across translation units (defined in lila_memory.c). */
uint64_t lila_mem_now_ms(void);
uint64_t lila_mem_iso_to_ms(const char *iso);
void     lila_mem_ms_to_iso(uint64_t ms, char *out, size_t cap);
void     lila_mem_sha256(const void *data, size_t len, uint8_t out[32]);
void     lila_mem_sha256_hex(const void *data, size_t len, char out_hex[65]);
int      lila_mem_sanitize_id(const char *raw, char *out, size_t cap);
int      lila_mem_has_injection(const char *text);
size_t   lila_mem_redact_secrets(const char *in, char *out, size_t cap);
int      lila_mem_json_escape(const char *src, char *dst, size_t cap);
int      lila_mem_contains_ci(const char *hay, const char *needle);
void     lila_mem_safe_copy(char *dst, size_t cap, const char *src);
int      lila_mem_estimate_tokens(const char *s);

/* Backend registry used by core (set in lila_memory_md.c). */
extern const LilaMemoryBackend lila_memory_md_backend_vtable;

/* Entry-array helpers (defined in lila_memory.c, used by md backend). */
int  lila_mem_engine_reserve(LilaMemoryEngine *mem, int need);
int  lila_mem_engine_add(LilaMemoryEngine *mem, const LilaMemEntry *e);
int  lila_mem_engine_find(const LilaMemoryEngine *mem, const char *id);
void lila_mem_engine_remove_at(LilaMemoryEngine *mem, int idx);
void lila_mem_entry_compute_seal(LilaMemEntry *e);

#ifdef __cplusplus
}
#endif

#endif /* LILA_MEMORY_INTERNAL_H */
