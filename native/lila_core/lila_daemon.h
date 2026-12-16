/*
 * lila_daemon.h — Portable Pure C11 Local Daemon Core (Linux / Windows / macOS)
 *
 * Replaces Python daemon glue (`service.py` + `permissions.py` + `oia/`) with a
 * tiny, deterministic C11 binary (zero Python/venv).
 * Dynamically bridges into `liblila_asi` (never mutates engine/asi), speaks
 * full mTLS HTTPS via `libssl.so.3` when configured, and embeds OIA + Policy.
 */

#ifndef LILA_DAEMON_H
#define LILA_DAEMON_H

#include <stddef.h>
#include <stdint.h>
#include "lila_oia.h"
#include "lila_policy.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LilaDaemonConfig {
    uint16_t    port;                       /* loopback port, e.g. 8765 */
    const char *api_token;                  /* required >= 32-char Bearer token */
    const char *profile_path;               /* optional binary LOIA profile persistence file */
    const char *asi_lib_path;               /* optional liblila_asi.so path */
    const char *asi_model_path;             /* optional .asi cartridge path */
    uint32_t    asi_max_ctx;                /* default 4096 */
    uint32_t    asi_n_threads;              /* default 2 */
    const char *llm_provider;               /* optional "asi", "openai_compat", "anthropic" */
    const char *llm_base_url;               /* optional OpenAI-compat or Anthropic base URL */
    const char *llm_model;                  /* optional OpenAI-compatible model name */
    const char *llm_api_key;                /* optional Bearer API key */
    const char *tls_server_cert;            /* optional PEM server cert (enables HTTPS) */
    const char *tls_server_key;             /* optional PEM server key */
    const char *tls_client_ca;              /* optional PEM client CA (enables mTLS) */
    const char *tls_allowed_client_sha256;  /* optional 64-hex client cert pin */
} LilaDaemonConfig;

typedef struct LilaDaemon LilaDaemon;

LilaDaemon *lila_daemon_create(const LilaDaemonConfig *cfg);
void        lila_daemon_destroy(LilaDaemon *d);

int         lila_daemon_has_tls(const LilaDaemon *d);
int         lila_daemon_has_asi(const LilaDaemon *d);

/* Route one raw HTTP/1.1 request buffer -> HTTP/1.1 response (also testable headless/bare-metal!) */
int lila_daemon_handle_http(
    LilaDaemon *d,
    const char *req_buf,
    size_t req_len,
    char *resp_buf,
    size_t resp_cap
);

/* Start blocking loopback server on 127.0.0.1:port (returns 0 on clean stop) */
int  lila_daemon_serve_forever(LilaDaemon *d);
void lila_daemon_request_stop(LilaDaemon *d);

#ifdef __cplusplus
}
#endif

#endif /* LILA_DAEMON_H */
