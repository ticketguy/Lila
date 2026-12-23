/*
 * lila_registry.h — Lila Tool Registry and single-gate Dispatcher (F0 core)
 *
 * One table is the source of truth for: model schemas, policy defaults,
 * dispatch target, argument validation, output cap, isolation requirement,
 * verifier hook, and MCP listing. Every model-issued call goes through
 * lila_registry_dispatch(); there is no second dispatch path.
 */
#ifndef LILA_REGISTRY_H
#define LILA_REGISTRY_H

#include <stddef.h>
#include <stdint.h>
#include "../lila_core/lila_policy.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LILA_REG_MAX_TOOLS 128

typedef uint32_t LilaToolEffects;
#define LILA_EFFECT_READ     (1u << 0)
#define LILA_EFFECT_WRITE    (1u << 1)
#define LILA_EFFECT_EXEC     (1u << 2)
#define LILA_EFFECT_NET      (1u << 3)
#define LILA_EFFECT_UI       (1u << 4)
#define LILA_EFFECT_DEVICE   (1u << 5)
#define LILA_EFFECT_MEMORY   (1u << 6)

typedef enum {
    LILA_ISOLATION_NONE = 0,
    LILA_ISOLATION_SANDBOX_PREFERRED = 1,
    LILA_ISOLATION_SANDBOX_REQUIRED = 2
} LilaIsolation;

typedef enum {
    LILA_IDEM_ONCE = 0,
    LILA_IDEM_KEYED = 1,
    LILA_IDEM_IDEMPOTENT = 2
} LilaIdempotency;

/* Handler returns 0 on success; writes JSON result into out. */
typedef int (*LilaToolHandler)(
    const char *args_json,
    void       *ctx,
    char       *out,
    size_t      out_cap,
    int        *out_truncated
);

/* Verifier is independent of the handler.
 * Returns 1 = verified, 0 = unverified, -1 = contradicted. */
typedef int (*LilaToolVerifier)(
    const char *args_json,
    const char *result_json,
    char       *out_evidence,
    size_t      evidence_cap
);

typedef struct LilaToolSpec {
    const char      *id;                /* stable id: "file.read" */
    uint32_t         version;
    const char      *schema_json;       /* JSON Schema subset (string) */
    const char      *tool_group;        /* lazy loading group, e.g. "fs" */
    LilaToolEffects  effects;
    LilaRiskLevel    risk;
    LilaPolicyMode   default_mode;      /* AUTO, APPROVAL, DISABLED */
    LilaIsolation    isolation;
    LilaIdempotency  idempotency;
    uint32_t         timeout_ms;
    uint32_t         max_output_bytes;
    LilaToolHandler  handler;
    LilaToolVerifier verify;            /* NULL = no independent proof yet */
} LilaToolSpec;

typedef struct LilaToolRegistry {
    const LilaToolSpec *tools[LILA_REG_MAX_TOOLS];
    LilaToolHandler     bound[LILA_REG_MAX_TOOLS]; /* optional registry-native handler per tool */
    int                 count;
} LilaToolRegistry;

typedef struct LilaDispatchResult {
    char arg_digest[65];   /* SHA-256 of the canonical structured argument string */
    char status[32];       /* ok | error | invalid_args | denied_* | approval_required | unimplemented */
    char detail[160];
    char evidence[256];    /* verifier evidence, if any */
    char postcondition[128]; /* declared postcondition checked by the verifier */
    char output_handle[48];/* content-addressed handle when output is large or truncated */
    int  output_len;       /* bytes of output produced (before the cap) */
    int  rc;               /* handler return code (0 ok) */
    int  verified;         /* 0 unverified, 1 verified, -1 unknown (no verifier or not run) */
    int  contradicted;     /* 1 if verifier returned -1 */
    int  truncated;
} LilaDispatchResult;

void lila_registry_init(LilaToolRegistry *r);
int  lila_registry_register(LilaToolRegistry *r, const LilaToolSpec *spec);
const LilaToolSpec *lila_registry_find(const LilaToolRegistry *r, const char *id);
int  lila_registry_count(const LilaToolRegistry *r);

/* Bind a registry-native handler to a registered tool id. The bound handler
 * takes precedence over the host fallback handler but not over an explicit
 * spec->handler. Returns 0 on success, <0 if the tool is unknown or full. */
int  lila_registry_bind_handler(LilaToolRegistry *r, const char *id, LilaToolHandler fn);

/* Returns the registry-bound handler for a tool id, or NULL. */
LilaToolHandler lila_registry_bound_handler(const LilaToolRegistry *r, const char *id);

/* Validate args_json against the schema subset: top-level object, required
 * keys exist, and declared property types match. Returns 0 if valid. */
int lila_registry_validate_args(const LilaToolSpec *spec, const char *args_json,
                                char *err, size_t err_cap);

/* SHA-256 over the exact argument bytes (approval binding primitive). */
void lila_registry_arg_digest(const char *args_json, char out_hex[65]);

/* Declared postcondition for a tool id ("" when the tool has none). Tools
 * with a read-back or observation postcondition are verified automatically
 * when the spec carries no explicit verifier. */
const char *lila_registry_postcondition(const char *tool);

/* Built-in verifier for catalog tools without an explicit verify hook.
 * Returns 1 = postcondition met, 0 = unverified/ack-only, -1 = contradicted. */
int lila_registry_default_verify(const char *tool, const char *args_json,
                                 const char *result_json, char *out_evidence,
                                 size_t evidence_cap);

/* Single gate. `approved` is 1 only after a verified OIA/owner decision for
 * the same tool + arg_digest. Returns 0 on success, 1 if approval required,
 * < 0 otherwise. */
int lila_registry_dispatch(
    const LilaToolRegistry *r,
    const char *tool,
    const char *args_json,
    int approved,
    void *ctx,
    char *out,
    size_t out_cap,
    LilaDispatchResult *res
);

/* Same single gate, but a host that owns its executor (e.g. the daemon) may
 * supply a fallback handler when the spec itself has no handler. Catalog specs
 * have NULL handlers, so the daemon passes its executor here while every call
 * still passes the registry's lookup, policy, approval, schema validation,
 * output cap and verifier stages. */
int lila_registry_dispatch_with(
    const LilaToolRegistry *r,
    const char *tool,
    const char *args_json,
    int approved,
    LilaToolHandler fallback_handler,
    void *ctx,
    char *out,
    size_t out_cap,
    LilaDispatchResult *res
);

#ifdef __cplusplus
}
#endif

#endif /* LILA_REGISTRY_H */
