/*
 * lila_tls.c — Dynamic OpenSSL 3 mTLS Server Transport via dlopen
 */

#include "lila_tls.h"
#include "../lila_hal.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
LilaTlsContext *lila_tls_create(const LilaTlsConfig *cfg, char *err_buf, size_t err_cap) {
    (void)cfg;
    if (err_buf && err_cap) snprintf(err_buf, err_cap, "Win32 Schannel TLS not yet enabled; use WSL/Linux OpenSSL3");
    return NULL;
}
void lila_tls_destroy(LilaTlsContext *ctx) { (void)ctx; }
LilaTlsConn *lila_tls_accept(LilaTlsContext *ctx, int sock_fd) { (void)ctx; (void)sock_fd; return NULL; }
int lila_tls_read(LilaTlsConn *conn, void *buf, int cap) { (void)conn; (void)buf; (void)cap; return -1; }
int lila_tls_write(LilaTlsConn *conn, const void *buf, int len) { (void)conn; (void)buf; (void)len; return -1; }
void lila_tls_close(LilaTlsConn *conn) { (void)conn; }
#else

#include <dlfcn.h>

#define LILA_SSL_FILETYPE_PEM             1
#define LILA_SSL_VERIFY_PEER              0x01
#define LILA_SSL_VERIFY_FAIL_IF_NO_CERT   0x02

typedef const void *(*fn_tls_server_method_t)(void);
typedef void       *(*fn_ssl_ctx_new_t)(const void *);
typedef void        (*fn_ssl_ctx_free_t)(void *);
typedef int         (*fn_ssl_ctx_use_cert_chain_t)(void *, const char *);
typedef int         (*fn_ssl_ctx_use_privkey_t)(void *, const char *, int);
typedef int         (*fn_ssl_ctx_check_privkey_t)(const void *);
typedef int         (*fn_ssl_ctx_load_verify_t)(void *, const char *, const char *);
typedef void        (*fn_ssl_ctx_set_verify_t)(void *, int, void *);
typedef void       *(*fn_ssl_new_t)(void *);
typedef void        (*fn_ssl_free_t)(void *);
typedef int         (*fn_ssl_set_fd_t)(void *, int);
typedef int         (*fn_ssl_accept_t)(void *);
typedef int         (*fn_ssl_read_t)(void *, void *, int);
typedef int         (*fn_ssl_write_t)(void *, const void *, int);
typedef int         (*fn_ssl_shutdown_t)(void *);
typedef void       *(*fn_ssl_get_peer_cert_t)(const void *);

typedef const void *(*fn_evp_sha256_t)(void);
typedef int         (*fn_x509_digest_t)(const void *, const void *, unsigned char *, unsigned int *);
typedef void        (*fn_x509_free_t)(void *);

struct LilaTlsContext {
    void *dl_ssl;
    void *dl_crypto;
    void *ssl_ctx;
    int   has_pin;
    uint8_t pinned_sha256[32];

    fn_ssl_ctx_free_t      p_ctx_free;
    fn_ssl_new_t           p_ssl_new;
    fn_ssl_free_t          p_ssl_free;
    fn_ssl_set_fd_t        p_ssl_set_fd;
    fn_ssl_accept_t        p_ssl_accept;
    fn_ssl_read_t          p_ssl_read;
    fn_ssl_write_t         p_ssl_write;
    fn_ssl_shutdown_t      p_ssl_shutdown;
    fn_ssl_get_peer_cert_t p_get_peer_cert;
    fn_evp_sha256_t        p_evp_sha256;
    fn_x509_digest_t       p_x509_digest;
    fn_x509_free_t         p_x509_free;
};

struct LilaTlsConn {
    LilaTlsContext *ctx;
    void           *ssl;
};

static int parse_hex_sha256(const char *hex, uint8_t out[32]) {
    if (!hex) return 0;
    size_t o = 0;
    int hi = -1;
    for (const char *p = hex; *p; ++p) {
        if (*p == ':' || *p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') continue;
        int v = -1;
        if (*p >= '0' && *p <= '9') v = *p - '0';
        else if (*p >= 'a' && *p <= 'f') v = 10 + (*p - 'a');
        else if (*p >= 'A' && *p <= 'F') v = 10 + (*p - 'A');
        else return 0;
        if (hi < 0) hi = v;
        else {
            if (o >= 32) return 0;
            out[o++] = (uint8_t)((hi << 4) | v);
            hi = -1;
        }
    }
    return (o == 32 && hi < 0) ? 1 : 0;
}

#define TLS_SYM(handle, dst, name) do { \
    void *_s = dlsym((handle), (name)); \
    if (!_s) { \
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "missing TLS symbol %s", (name)); \
        lila_tls_destroy(c); \
        return NULL; \
    } \
    memcpy(&(dst), &_s, sizeof(_s)); \
} while (0)

LilaTlsContext *lila_tls_create(const LilaTlsConfig *cfg, char *err_buf, size_t err_cap) {
    if (!cfg || !cfg->server_cert_path || !cfg->server_key_path) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "missing cert/key path");
        return NULL;
    }

    LilaTlsContext *c = (LilaTlsContext *)calloc(1, sizeof(LilaTlsContext));
    if (!c) return NULL;

    c->dl_crypto = dlopen("libcrypto.so.3", RTLD_NOW | RTLD_GLOBAL);
    if (!c->dl_crypto) c->dl_crypto = dlopen("libcrypto.so.1.1", RTLD_NOW | RTLD_GLOBAL);
    c->dl_ssl = dlopen("libssl.so.3", RTLD_NOW | RTLD_LOCAL);
    if (!c->dl_ssl) c->dl_ssl = dlopen("libssl.so.1.1", RTLD_NOW | RTLD_LOCAL);
    if (!c->dl_ssl || !c->dl_crypto) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "libssl.so.3 / libcrypto.so.3 not found");
        lila_tls_destroy(c);
        return NULL;
    }

    fn_tls_server_method_t      p_method = NULL;
    fn_ssl_ctx_new_t            p_ctx_new = NULL;
    fn_ssl_ctx_use_cert_chain_t p_use_cert = NULL;
    fn_ssl_ctx_use_privkey_t    p_use_key = NULL;
    fn_ssl_ctx_check_privkey_t  p_check_key = NULL;
    fn_ssl_ctx_load_verify_t    p_load_verify = NULL;
    fn_ssl_ctx_set_verify_t     p_set_verify = NULL;

    TLS_SYM(c->dl_ssl, p_method,        "TLS_server_method");
    TLS_SYM(c->dl_ssl, p_ctx_new,       "SSL_CTX_new");
    TLS_SYM(c->dl_ssl, c->p_ctx_free,   "SSL_CTX_free");
    TLS_SYM(c->dl_ssl, p_use_cert,      "SSL_CTX_use_certificate_chain_file");
    TLS_SYM(c->dl_ssl, p_use_key,       "SSL_CTX_use_PrivateKey_file");
    TLS_SYM(c->dl_ssl, p_check_key,     "SSL_CTX_check_private_key");
    TLS_SYM(c->dl_ssl, p_load_verify,   "SSL_CTX_load_verify_locations");
    TLS_SYM(c->dl_ssl, p_set_verify,    "SSL_CTX_set_verify");
    TLS_SYM(c->dl_ssl, c->p_ssl_new,    "SSL_new");
    TLS_SYM(c->dl_ssl, c->p_ssl_free,   "SSL_free");
    TLS_SYM(c->dl_ssl, c->p_ssl_set_fd, "SSL_set_fd");
    TLS_SYM(c->dl_ssl, c->p_ssl_accept, "SSL_accept");
    TLS_SYM(c->dl_ssl, c->p_ssl_read,   "SSL_read");
    TLS_SYM(c->dl_ssl, c->p_ssl_write,  "SSL_write");
    TLS_SYM(c->dl_ssl, c->p_ssl_shutdown,"SSL_shutdown");

    /* OpenSSL 3 renamed SSL_get_peer_certificate -> SSL_get1_peer_certificate */
    void *s_peer = dlsym(c->dl_ssl, "SSL_get1_peer_certificate");
    if (!s_peer) s_peer = dlsym(c->dl_ssl, "SSL_get_peer_certificate");
    if (!s_peer) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "missing SSL_get1_peer_certificate");
        lila_tls_destroy(c);
        return NULL;
    }
    memcpy(&c->p_get_peer_cert, &s_peer, sizeof(s_peer));

    TLS_SYM(c->dl_crypto, c->p_evp_sha256,  "EVP_sha256");
    TLS_SYM(c->dl_crypto, c->p_x509_digest, "X509_digest");
    TLS_SYM(c->dl_crypto, c->p_x509_free,   "X509_free");

    c->ssl_ctx = p_ctx_new(p_method());
    if (!c->ssl_ctx) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "SSL_CTX_new failed");
        lila_tls_destroy(c);
        return NULL;
    }

    if (p_use_cert(c->ssl_ctx, cfg->server_cert_path) != 1) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "failed to load server cert %s", cfg->server_cert_path);
        lila_tls_destroy(c);
        return NULL;
    }
    if (p_use_key(c->ssl_ctx, cfg->server_key_path, LILA_SSL_FILETYPE_PEM) != 1 ||
        p_check_key(c->ssl_ctx) != 1) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "failed to load/verify server key %s", cfg->server_key_path);
        lila_tls_destroy(c);
        return NULL;
    }

    if (cfg->client_ca_path && cfg->client_ca_path[0]) {
        if (p_load_verify(c->ssl_ctx, cfg->client_ca_path, NULL) != 1) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "failed to load client CA %s", cfg->client_ca_path);
            lila_tls_destroy(c);
            return NULL;
        }
        p_set_verify(c->ssl_ctx, LILA_SSL_VERIFY_PEER | LILA_SSL_VERIFY_FAIL_IF_NO_CERT, NULL);
    }

    if (cfg->allowed_client_sha256_hex && cfg->allowed_client_sha256_hex[0]) {
        if (!parse_hex_sha256(cfg->allowed_client_sha256_hex, c->pinned_sha256)) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "invalid LILA_TLS_ALLOWED_CLIENT_SHA256");
            lila_tls_destroy(c);
            return NULL;
        }
        c->has_pin = 1;
    }

    return c;
}

void lila_tls_destroy(LilaTlsContext *ctx) {
    if (!ctx) return;
    if (ctx->ssl_ctx && ctx->p_ctx_free) {
        ctx->p_ctx_free(ctx->ssl_ctx);
        ctx->ssl_ctx = NULL;
    }
    if (ctx->dl_ssl)    dlclose(ctx->dl_ssl);
    if (ctx->dl_crypto) dlclose(ctx->dl_crypto);
    free(ctx);
}

LilaTlsConn *lila_tls_accept(LilaTlsContext *ctx, int sock_fd) {
    if (!ctx || !ctx->ssl_ctx || sock_fd < 0) return NULL;
    void *ssl = ctx->p_ssl_new(ctx->ssl_ctx);
    if (!ssl) return NULL;
    if (ctx->p_ssl_set_fd(ssl, sock_fd) != 1 || ctx->p_ssl_accept(ssl) != 1) {
        ctx->p_ssl_free(ssl);
        return NULL;
    }

    if (ctx->has_pin) {
        void *cert = ctx->p_get_peer_cert(ssl);
        if (!cert) {
            ctx->p_ssl_shutdown(ssl);
            ctx->p_ssl_free(ssl);
            return NULL;
        }
        unsigned char md[32] = {0};
        unsigned int md_len = 0;
        int ok = (ctx->p_x509_digest(cert, ctx->p_evp_sha256(), md, &md_len) == 1 &&
                  md_len == 32u &&
                  lila_ct_equal(md, ctx->pinned_sha256, 32u));
        ctx->p_x509_free(cert);
        if (!ok) {
            ctx->p_ssl_shutdown(ssl);
            ctx->p_ssl_free(ssl);
            return NULL;
        }
    }

    LilaTlsConn *conn = (LilaTlsConn *)calloc(1, sizeof(LilaTlsConn));
    if (!conn) {
        ctx->p_ssl_shutdown(ssl);
        ctx->p_ssl_free(ssl);
        return NULL;
    }
    conn->ctx = ctx;
    conn->ssl = ssl;
    return conn;
}

int lila_tls_read(LilaTlsConn *conn, void *buf, int cap) {
    if (!conn || !conn->ssl || !buf || cap <= 0) return -1;
    return conn->ctx->p_ssl_read(conn->ssl, buf, cap);
}

int lila_tls_write(LilaTlsConn *conn, const void *buf, int len) {
    if (!conn || !conn->ssl || !buf || len <= 0) return -1;
    int sent = 0;
    while (sent < len) {
        int n = conn->ctx->p_ssl_write(conn->ssl, (const uint8_t *)buf + sent, len - sent);
        if (n <= 0) return -1;
        sent += n;
    }
    return sent;
}

void lila_tls_close(LilaTlsConn *conn) {
    if (!conn) return;
    if (conn->ssl) {
        conn->ctx->p_ssl_shutdown(conn->ssl);
        conn->ctx->p_ssl_free(conn->ssl);
        conn->ssl = NULL;
    }
    free(conn);
}

#endif /* _WIN32 */
