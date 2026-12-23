/*
 * lila_schannel.h — Pure C11 Windows Native Schannel mTLS + HTTP/1.1 + SSE Client
 *
 * Uses built-in Windows `ws2_32.dll` + `secur32.dll` + `crypt32.dll` (the exact
 * same Schannel stack .NET SslStream uses) with SCH_CRED_MANUAL_CRED_VALIDATION
 * so self-signed local mTLS works with zero OS Root CA pollution and strict
 * constant-time SHA-256 server certificate pinning.
 */

#ifndef LILA_SCHANNEL_H
#define LILA_SCHANNEL_H

#ifdef _WIN32

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wincrypt.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    const char    *bearer_token;
    PCCERT_CONTEXT client_cert;
    const uint8_t *server_sha256_pin; /* optional 32-byte SHA-256 pin */
} LilaSchannelAuth;

typedef void (*LilaSseLineFn)(const char *line, void *user_ctx);

/* Reset the persistent keep-alive mTLS connection pool (used by Retry Connection button). */
void lila_schannel_reset_pool(void);

/* Returns 1 if the persistent mTLS keep-alive socket is currently connected. */
int  lila_schannel_is_connected(void);

/* Perform an mTLS HTTPS JSON request to 127.0.0.1:port using persistent keep-alive + auto-reconnect. */
int lila_schannel_json(
    const LilaSchannelAuth *auth,
    uint16_t port,
    const char *method,
    const char *path,
    const char *json_body,
    char *out_body,
    size_t out_cap
);

/* Perform an mTLS HTTPS streaming SSE POST to 127.0.0.1:port, invoking on_line per line. */
int lila_schannel_sse_post(
    const LilaSchannelAuth *auth,
    uint16_t port,
    const char *path,
    const char *json_body,
    LilaSseLineFn on_line,
    void *user_ctx
);

/* Perform an mTLS HTTPS POST returning raw binary payload (e.g. audio/wav from /voice/speak).
 * Caller frees *out_buf with free(). Returns 0 on HTTP 2xx, else error/<0. */
int lila_schannel_post_binary(
    const LilaSchannelAuth *auth,
    uint16_t port,
    const char *path,
    const char *json_body,
    uint8_t **out_buf,
    size_t *out_len
);

#endif /* _WIN32 */
#endif /* LILA_SCHANNEL_H */
