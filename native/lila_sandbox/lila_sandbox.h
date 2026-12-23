/*
 * lila_sandbox.h — Pure C11 Execution Isolation & Bounded Process Broker
 *
 * Direct C11 port of `src/harness/isolation.py` (`WS-EXEC`):
 *   - Read-only host isolation probe (`bwrap`, `unshare`, `userns`, `cgroup_v2`, `prlimit`)
 *   - Strict environment allowlist (`PATH`, `LANG`, `LC_ALL`, `TERM`, `TZ`) blocking
 *     all secret/token/credential variables (`LILA_`, `TOKEN`, `SECRET`, `SSH_`, etc.)
 *   - Automatic credential/secret redaction (`Bearer ...`, `PRIVATE KEY`, `api_key=...`)
 *   - Fixed-argv process execution (zero shell injection!) with `setpgid`, `setrlimit`,
 *     optional fail-closed `bwrap` sandbox, strict wall-clock timeout + process-group
 *     `SIGKILL`, and bounded output byte caps.
 */

#ifndef LILA_SANDBOX_H
#define LILA_SANDBOX_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LilaHostIsolation {
    int  bwrap_available;
    int  unshare_available;
    int  userns_available;
    int  prlimit_available;
    int  cgroup_v2_available;
    int  posix_rlimit_available;
    char bwrap_path[128];
    char recommended_backend[32]; /* "bubblewrap", "rlimit_broker", or "baremetal_disabled" */
} LilaHostIsolation;

typedef struct LilaExecRequest {
    const char *const *argv;       /* NULL-terminated fixed argv (never passed through /bin/sh!) */
    const char        *cwd;        /* optional working directory */
    uint32_t           timeout_ms; /* wall-clock timeout (default 10000 ms, max 120000 ms) */
    size_t             max_bytes;  /* max captured stdout+stderr bytes (default 65536) */
    uint64_t           mem_limit_mb; /* optional RLIMIT_AS cap in MiB (0 = default 512 MiB) */
    int                require_bwrap; /* 1 = fail closed if bwrap unavailable */
    const char        *ro_bind_source; /* optional host file exposed read-only inside bwrap */
    const char        *ro_bind_target; /* absolute path visible to the child inside bwrap */
} LilaExecRequest;

typedef struct LilaExecResult {
    int      exit_code;
    int      timed_out;
    int      truncated;
    int      secrets_redacted;
    int      sandbox_used;         /* 1 = ran under bubblewrap, 0 = rlimit broker */
    uint64_t duration_ms;
    size_t   output_len;
} LilaExecResult;

void lila_sandbox_assess_host(LilaHostIsolation *out);
int  lila_sandbox_status_json(const LilaHostIsolation *iso, char *out_buf, size_t out_cap);

/* Returns 1 if env var name is in the strict safe allowlist and free of forbidden tokens */
int  lila_sandbox_is_env_allowed(const char *env_key);

/* Redact Bearer tokens, PEM private keys, and key=value secrets in-place -> out_buf */
int  lila_sandbox_redact_secrets(const char *in, char *out, size_t out_cap, int *out_detected);

/* Execute fixed-argv command under strict C11 resource limits & optional bwrap isolation */
int  lila_sandbox_exec(const LilaExecRequest *req, char *out_buf, size_t out_cap, LilaExecResult *res);

#ifdef __cplusplus
}
#endif

#endif /* LILA_SANDBOX_H */
