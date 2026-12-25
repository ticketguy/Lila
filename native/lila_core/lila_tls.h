/*
 * lila_tls.h — Zero-Build-Dep Dynamic mTLS Transport (libssl.so.3 via dlopen)
 *
 * Speaks full HTTPS + mutual TLS (client cert verification + SHA-256 peer
 * fingerprint pinning) matching Lila's existing service.env credentials,
 * without requiring OpenSSL development headers at compile time.
 */

#ifndef LILA_TLS_H
#define LILA_TLS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LilaTlsContext LilaTlsContext;
typedef struct LilaTlsConn    LilaTlsConn;

typedef struct {
    const char *server_cert_path;
    const char *server_key_path;
    const char *client_ca_path;             /* Optional: enables mTLS client cert verification */
    const char *allowed_client_sha256_hex;  /* Optional: 64-hex SHA-256 client cert pin */
} LilaTlsConfig;

LilaTlsContext *lila_tls_create(const LilaTlsConfig *cfg, char *err_buf, size_t err_cap);
void            lila_tls_destroy(LilaTlsContext *ctx);

LilaTlsConn    *lila_tls_accept(LilaTlsContext *ctx, int sock_fd);
LilaTlsConn    *lila_tls_client_connect(const char *host, uint16_t port, int timeout_sec, char *err_buf, size_t err_cap);
int             lila_tls_read(LilaTlsConn *conn, void *buf, int cap);
int             lila_tls_write(LilaTlsConn *conn, const void *buf, int len);
void            lila_tls_close(LilaTlsConn *conn);

#ifdef __cplusplus
}
#endif

#endif /* LILA_TLS_H */
