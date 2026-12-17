/*
 * lila_schannel.c — Pure C11 Windows Native Schannel mTLS + HTTP/1.1 + SSE Client
 */

#ifdef _WIN32

#define SECURITY_WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <security.h>
#include <schannel.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lila_schannel.h"
#include "../lila_core/lila_oia.h"
#include "../lila_hal.h"

#ifndef SP_PROT_TLS1_2_CLIENT
#define SP_PROT_TLS1_2_CLIENT 0x00000800
#endif
#ifndef SP_PROT_TLS1_3_CLIENT
#define SP_PROT_TLS1_3_CLIENT 0x00002000
#endif

typedef struct {
    SOCKET                     sock;
    CredHandle                 cred;
    CtxtHandle                 ctxt;
    SecPkgContext_StreamSizes  sizes;
    int                        has_cred;
    int                        has_ctxt;
    uint8_t                    enc_buf[32768];
    size_t                     enc_len;
    uint8_t                    dec_buf[32768];
    size_t                     dec_pos;
    size_t                     dec_len;
} SchannelConn;

static int sock_send_all(SOCKET s, const uint8_t *buf, int len) {
    int sent = 0;
    while (sent < len) {
        int n = send(s, (const char *)buf + sent, len - sent, 0);
        if (n <= 0) return -1;
        sent += n;
    }
    return sent;
}

static void schannel_close(SchannelConn *c) {
    if (!c) return;
    if (c->has_ctxt) { DeleteSecurityContext(&c->ctxt); c->has_ctxt = 0; }
    if (c->has_cred) { FreeCredentialsHandle(&c->cred); c->has_cred = 0; }
    if (c->sock != INVALID_SOCKET) { closesocket(c->sock); c->sock = INVALID_SOCKET; }
}

static int schannel_connect(SchannelConn *c, const LilaSchannelAuth *auth, uint16_t port) {
    static int wsa_ready = 0;
    if (!wsa_ready) {
        WSADATA wd;
        if (WSAStartup(MAKEWORD(2, 2), &wd) == 0) wsa_ready = 1;
    }

    memset(c, 0, sizeof(*c));
    c->sock = INVALID_SOCKET;

    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return -1;
    DWORD rcv_to = 180000, snd_to = 10000;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char *)&rcv_to, sizeof(rcv_to));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char *)&snd_to, sizeof(snd_to));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port        = htons(port);
    if (connect(s, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        closesocket(s);
        return -1;
    }
    c->sock = s;

    SCHANNEL_CRED sc;
    memset(&sc, 0, sizeof(sc));
    sc.dwVersion = SCHANNEL_CRED_VERSION;
    sc.grbitEnabledProtocols = SP_PROT_TLS1_2_CLIENT;
    sc.dwFlags = SCH_CRED_MANUAL_CRED_VALIDATION | SCH_CRED_NO_DEFAULT_CREDS | SCH_CRED_NO_SERVERNAME_CHECK;
    PCCERT_CONTEXT cert_arr[1] = { NULL };
    if (auth && auth->client_cert) {
        cert_arr[0] = auth->client_cert;
        sc.cCreds = 1;
        sc.paCred = cert_arr;
    }

    TimeStamp ts;
    SECURITY_STATUS st = AcquireCredentialsHandleA(
        NULL, (SEC_CHAR *)UNISP_NAME_A, SECPKG_CRED_OUTBOUND,
        NULL, &sc, NULL, NULL, &c->cred, &ts
    );
    if (st != SEC_E_OK) { schannel_close(c); return -2; }
    c->has_cred = 1;

    DWORD req_flags = ISC_REQ_SEQUENCE_DETECT | ISC_REQ_REPLAY_DETECT | ISC_REQ_CONFIDENTIALITY |
                      ISC_REQ_EXTENDED_ERROR | ISC_REQ_ALLOCATE_MEMORY | ISC_REQ_STREAM |
                      ISC_REQ_MANUAL_CRED_VALIDATION;
    DWORD out_flags = 0;

    SecBuffer out_b = { 0, SECBUFFER_TOKEN, NULL };
    SecBufferDesc out_d = { SECBUFFER_VERSION, 1, &out_b };

    st = InitializeSecurityContextA(
        &c->cred, NULL, (SEC_CHAR *)"127.0.0.1", req_flags, 0, 0, NULL, 0,
        &c->ctxt, &out_d, &out_flags, &ts
    );
    if (st != SEC_I_CONTINUE_NEEDED) { schannel_close(c); return -3; }
    c->has_ctxt = 1;

    if (out_b.cbBuffer > 0 && out_b.pvBuffer) {
        int wr = sock_send_all(c->sock, (const uint8_t *)out_b.pvBuffer, (int)out_b.cbBuffer);
        FreeContextBuffer(out_b.pvBuffer);
        if (wr < 0) { schannel_close(c); return -4; }
    }

    /* Complete TLS handshake loop */
    while (st == SEC_I_CONTINUE_NEEDED || st == SEC_E_INCOMPLETE_MESSAGE || st == SEC_I_INCOMPLETE_CREDENTIALS) {
        if (c->enc_len == 0 || st == SEC_E_INCOMPLETE_MESSAGE) {
            if (c->enc_len >= sizeof(c->enc_buf)) { schannel_close(c); return -5; }
            int n = recv(c->sock, (char *)c->enc_buf + c->enc_len, (int)(sizeof(c->enc_buf) - c->enc_len), 0);
            if (n <= 0) { schannel_close(c); return -6; }
            c->enc_len += (size_t)n;
        }

        SecBuffer in_b[2];
        in_b[0].pvBuffer   = c->enc_buf;
        in_b[0].cbBuffer   = (unsigned long)c->enc_len;
        in_b[0].BufferType = SECBUFFER_TOKEN;
        in_b[1].pvBuffer   = NULL;
        in_b[1].cbBuffer   = 0;
        in_b[1].BufferType = SECBUFFER_EMPTY;
        SecBufferDesc in_d = { SECBUFFER_VERSION, 2, in_b };

        out_b.pvBuffer   = NULL;
        out_b.cbBuffer   = 0;
        out_b.BufferType = SECBUFFER_TOKEN;

        st = InitializeSecurityContextA(
            &c->cred, &c->ctxt, (SEC_CHAR *)"127.0.0.1", req_flags, 0, 0, &in_d, 0,
            NULL, &out_d, &out_flags, &ts
        );

        if (st == SEC_E_OK || st == SEC_I_CONTINUE_NEEDED ||
            (FAILED(st) && (out_flags & ISC_RET_EXTENDED_ERROR))) {
            if (out_b.cbBuffer > 0 && out_b.pvBuffer) {
                int wr = sock_send_all(c->sock, (const uint8_t *)out_b.pvBuffer, (int)out_b.cbBuffer);
                FreeContextBuffer(out_b.pvBuffer);
                if (wr < 0) { schannel_close(c); return -7; }
            }
        }

        if (st == SEC_E_INCOMPLETE_MESSAGE) continue;

        if (in_b[1].BufferType == SECBUFFER_EXTRA && in_b[1].cbBuffer > 0) {
            memmove(c->enc_buf, c->enc_buf + (c->enc_len - in_b[1].cbBuffer), in_b[1].cbBuffer);
            c->enc_len = in_b[1].cbBuffer;
        } else if (st == SEC_E_OK || st == SEC_I_CONTINUE_NEEDED) {
            c->enc_len = 0;
        }

        if (st == SEC_E_OK) break;
        if (st != SEC_I_CONTINUE_NEEDED && st != SEC_I_INCOMPLETE_CREDENTIALS) {
            schannel_close(c);
            return -8;
        }
    }

    /* Enforce strict constant-time SHA-256 server certificate pin */
    if (auth && auth->server_sha256_pin) {
        PCCERT_CONTEXT srv = NULL;
        if (QueryContextAttributesA(&c->ctxt, SECPKG_ATTR_REMOTE_CERT_CONTEXT, &srv) != SEC_E_OK || !srv) {
            schannel_close(c);
            return -9;
        }
        uint8_t md[32];
        lila_sha256(srv->pbCertEncoded, srv->cbCertEncoded, md);
        int ok = lila_ct_equal(md, auth->server_sha256_pin, 32);
        CertFreeCertificateContext(srv);
        if (!ok) { schannel_close(c); return -10; }
    }

    if (QueryContextAttributesA(&c->ctxt, SECPKG_ATTR_STREAM_SIZES, &c->sizes) != SEC_E_OK) {
        schannel_close(c);
        return -11;
    }
    return 0;
}

static int schannel_write(SchannelConn *c, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    size_t max_msg = c->sizes.cbMaximumMessage;
    if (max_msg > 16384) max_msg = 16384;
    uint8_t *frame = (uint8_t *)malloc(c->sizes.cbHeader + max_msg + c->sizes.cbTrailer);
    if (!frame) return -1;

    size_t off = 0;
    while (off < len) {
        size_t chunk = len - off;
        if (chunk > max_msg) chunk = max_msg;
        memcpy(frame + c->sizes.cbHeader, p + off, chunk);

        SecBuffer bufs[4];
        bufs[0].pvBuffer   = frame;
        bufs[0].cbBuffer   = c->sizes.cbHeader;
        bufs[0].BufferType = SECBUFFER_STREAM_HEADER;
        bufs[1].pvBuffer   = frame + c->sizes.cbHeader;
        bufs[1].cbBuffer   = (unsigned long)chunk;
        bufs[1].BufferType = SECBUFFER_DATA;
        bufs[2].pvBuffer   = frame + c->sizes.cbHeader + chunk;
        bufs[2].cbBuffer   = c->sizes.cbTrailer;
        bufs[2].BufferType = SECBUFFER_STREAM_TRAILER;
        bufs[3].pvBuffer   = NULL;
        bufs[3].cbBuffer   = 0;
        bufs[3].BufferType = SECBUFFER_EMPTY;
        SecBufferDesc desc = { SECBUFFER_VERSION, 4, bufs };

        if (EncryptMessage(&c->ctxt, 0, &desc, 0) != SEC_E_OK) { free(frame); return -1; }
        int total = (int)(bufs[0].cbBuffer + bufs[1].cbBuffer + bufs[2].cbBuffer);
        if (sock_send_all(c->sock, frame, total) < 0) { free(frame); return -1; }
        off += chunk;
    }
    free(frame);
    return (int)len;
}

static int schannel_read(SchannelConn *c, void *out, size_t cap) {
    if (c->dec_pos < c->dec_len) {
        size_t avail = c->dec_len - c->dec_pos;
        if (avail > cap) avail = cap;
        memcpy(out, c->dec_buf + c->dec_pos, avail);
        c->dec_pos += avail;
        if (c->dec_pos == c->dec_len) c->dec_pos = c->dec_len = 0;
        return (int)avail;
    }

    for (;;) {
        if (c->enc_len > 0) {
            SecBuffer bufs[4];
            bufs[0].pvBuffer   = c->enc_buf;
            bufs[0].cbBuffer   = (unsigned long)c->enc_len;
            bufs[0].BufferType = SECBUFFER_DATA;
            for (int i = 1; i < 4; ++i) {
                bufs[i].pvBuffer = NULL; bufs[i].cbBuffer = 0; bufs[i].BufferType = SECBUFFER_EMPTY;
            }
            SecBufferDesc desc = { SECBUFFER_VERSION, 4, bufs };
            SECURITY_STATUS st = DecryptMessage(&c->ctxt, &desc, 0, NULL);

            if (st == SEC_E_OK) {
                SecBuffer *data_b = NULL, *extra_b = NULL;
                for (int i = 0; i < 4; ++i) {
                    if (bufs[i].BufferType == SECBUFFER_DATA)  data_b  = &bufs[i];
                    if (bufs[i].BufferType == SECBUFFER_EXTRA) extra_b = &bufs[i];
                }
                size_t got = 0;
                if (data_b && data_b->cbBuffer > 0) {
                    got = data_b->cbBuffer;
                    if (got > sizeof(c->dec_buf)) got = sizeof(c->dec_buf);
                    memcpy(c->dec_buf, data_b->pvBuffer, got);
                    c->dec_pos = 0;
                    c->dec_len = got;
                }
                if (extra_b && extra_b->cbBuffer > 0) {
                    memmove(c->enc_buf, extra_b->pvBuffer, extra_b->cbBuffer);
                    c->enc_len = extra_b->cbBuffer;
                } else {
                    c->enc_len = 0;
                }
                if (got > 0) return schannel_read(c, out, cap);
                continue;
            }
            if (st == SEC_I_CONTEXT_EXPIRED) return 0;
            if (st != SEC_E_INCOMPLETE_MESSAGE) return -1;
        }

        if (c->enc_len >= sizeof(c->enc_buf)) return -1;
        int n = recv(c->sock, (char *)c->enc_buf + c->enc_len, (int)(sizeof(c->enc_buf) - c->enc_len), 0);
        if (n <= 0) return 0;
        c->enc_len += (size_t)n;
    }
}

/* Persistent pooled mTLS keep-alive connection with transparent auto-reconnect */
static CRITICAL_SECTION g_pool_cs;
static LONG             g_pool_cs_init = 0;
static SchannelConn     g_pool_conn;
static int              g_pool_open = 0;
static uint16_t         g_pool_port = 0;

static void ensure_pool_cs(void) {
    if (InterlockedCompareExchange(&g_pool_cs_init, 1, 0) == 0) {
        InitializeCriticalSection(&g_pool_cs);
        memset(&g_pool_conn, 0, sizeof(g_pool_conn));
        g_pool_conn.sock = INVALID_SOCKET;
        InterlockedExchange(&g_pool_cs_init, 2);
    } else {
        while (InterlockedCompareExchange(&g_pool_cs_init, 2, 2) != 2) Sleep(0);
    }
}

void lila_schannel_reset_pool(void) {
    ensure_pool_cs();
    EnterCriticalSection(&g_pool_cs);
    if (g_pool_open) {
        schannel_close(&g_pool_conn);
        g_pool_open = 0;
    }
    LeaveCriticalSection(&g_pool_cs);
}

int lila_schannel_is_connected(void) {
    ensure_pool_cs();
    EnterCriticalSection(&g_pool_cs);
    int ok = (g_pool_open && g_pool_conn.sock != INVALID_SOCKET) ? 1 : 0;
    LeaveCriticalSection(&g_pool_cs);
    return ok;
}

static int parse_resp_content_length(const char *hdr, size_t hdr_len) {
    for (size_t i = 0; i + 15 < hdr_len; ++i) {
        if (i == 0 || hdr[i - 1] == '\n') {
            if ((hdr[i] == 'C' || hdr[i] == 'c') && (hdr[i + 8] == 'L' || hdr[i + 8] == 'l')) {
                char tag[16];
                for (int k = 0; k < 15; ++k) {
                    char ch = hdr[i + k];
                    tag[k] = (ch >= 'A' && ch <= 'Z') ? (char)(ch + 32) : ch;
                }
                tag[15] = '\0';
                if (strcmp(tag, "content-length:") == 0) return atoi(hdr + i + 15);
            }
        }
    }
    return -1;
}

static int resp_wants_close(const char *hdr, size_t hdr_len) {
    for (size_t i = 0; i + 16 < hdr_len; ++i) {
        if (i == 0 || hdr[i - 1] == '\n') {
            if ((hdr[i] == 'C' || hdr[i] == 'c') && _strnicmp(hdr + i, "Connection:", 11) == 0) {
                const char *v = hdr + i + 11;
                while (*v == ' ' || *v == '\t') v++;
                if (_strnicmp(v, "close", 5) == 0) return 1;
            }
        }
    }
    return 0;
}

static int schannel_json_once(
    SchannelConn *conn,
    const LilaSchannelAuth *auth,
    uint16_t port,
    const char *method,
    const char *path,
    const char *json_body,
    char *out_body,
    size_t out_cap,
    int *out_should_close
) {
    *out_should_close = 1;
    size_t blen = json_body ? strlen(json_body) : 0;
    size_t req_cap = blen + 1024u;
    char *req = (char *)malloc(req_cap);
    if (!req) return -1;
    int rlen;
    if (json_body) {
        rlen = snprintf(
            req, req_cap,
            "%s %s HTTP/1.1\r\n"
            "Host: 127.0.0.1:%u\r\n"
            "Authorization: Bearer %s\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: %zu\r\n"
            "Connection: keep-alive\r\n\r\n%s",
            method, path, (unsigned)port,
            (auth && auth->bearer_token) ? auth->bearer_token : "",
            blen, json_body
        );
    } else {
        rlen = snprintf(
            req, req_cap,
            "%s %s HTTP/1.1\r\n"
            "Host: 127.0.0.1:%u\r\n"
            "Authorization: Bearer %s\r\n"
            "Connection: keep-alive\r\n\r\n",
            method, path, (unsigned)port,
            (auth && auth->bearer_token) ? auth->bearer_token : ""
        );
    }
    int wrc = (rlen > 0 && (size_t)rlen < req_cap) ? schannel_write(conn, req, (size_t)rlen) : -1;
    free(req);
    if (wrc < 0) return -1;

    size_t raw_cap = (out_cap > 32768) ? (out_cap + 1024) : 32768;
    char *raw = (char *)malloc(raw_cap);
    if (!raw) return -1;
    size_t total = 0;
    int expected = -1;
    size_t hdr_len = 0;

    while (total + 1 < raw_cap) {
        int n = schannel_read(conn, raw + total, raw_cap - 1 - total);
        if (n <= 0) break;
        total += (size_t)n;
        raw[total] = '\0';
        if (expected < 0) {
            char *sep = strstr(raw, "\r\n\r\n");
            if (sep) {
                hdr_len = (size_t)((sep + 4) - raw);
                int cl = parse_resp_content_length(raw, hdr_len);
                if (cl >= 0) {
                    expected = (int)hdr_len + cl;
                    if ((size_t)expected >= raw_cap) expected = (int)(raw_cap - 1);
                }
            }
        }
        if (expected >= 0 && (int)total >= expected) break;
    }

    if (total == 0 || hdr_len == 0) {
        free(raw);
        return -1;
    }

    int status = 0;
    sscanf(raw, "HTTP/%*s %d", &status);
    if (expected >= 0 && !resp_wants_close(raw, hdr_len) && (int)total == expected) {
        *out_should_close = 0; /* Keep persistent mTLS tunnel open for next request! */
    }
    if (out_body && out_cap) {
        size_t body_len = total - hdr_len;
        if (body_len >= out_cap) body_len = out_cap - 1;
        memcpy(out_body, raw + hdr_len, body_len);
        out_body[body_len] = '\0';
    }
    free(raw);
    return (status >= 200 && status < 300) ? 0 : (status > 0 ? status : -1);
}

int lila_schannel_json(
    const LilaSchannelAuth *auth,
    uint16_t port,
    const char *method,
    const char *path,
    const char *json_body,
    char *out_body,
    size_t out_cap
) {
    if (out_body && out_cap) out_body[0] = '\0';
    ensure_pool_cs();
    EnterCriticalSection(&g_pool_cs);

    int rc = -1;
    for (int attempt = 0; attempt < 2; ++attempt) {
        if (!g_pool_open || g_pool_port != port) {
            if (g_pool_open) { schannel_close(&g_pool_conn); g_pool_open = 0; }
            if (schannel_connect(&g_pool_conn, auth, port) != 0) {
                rc = -1;
                break;
            }
            g_pool_open = 1;
            g_pool_port = port;
        }
        int should_close = 1;
        rc = schannel_json_once(&g_pool_conn, auth, port, method, path, json_body, out_body, out_cap, &should_close);
        if (should_close || rc < 0) {
            schannel_close(&g_pool_conn);
            g_pool_open = 0;
        }
        if (rc >= 0) break; /* HTTP 2xx or valid HTTP status -> done; if rc < 0 on attempt 0 -> auto-reconnect! */
    }

    LeaveCriticalSection(&g_pool_cs);
    return rc;
}

int lila_schannel_sse_post(
    const LilaSchannelAuth *auth,
    uint16_t port,
    const char *path,
    const char *json_body,
    LilaSseLineFn on_line,
    void *user_ctx
) {
    SchannelConn conn;
    if (schannel_connect(&conn, auth, port) != 0) return -1;

    char req[8192];
    size_t blen = json_body ? strlen(json_body) : 0;
    int rlen = snprintf(
        req, sizeof(req),
        "POST %s HTTP/1.1\r\n"
        "Host: 127.0.0.1:%u\r\n"
        "Authorization: Bearer %s\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n%s",
        path, (unsigned)port,
        (auth && auth->bearer_token) ? auth->bearer_token : "",
        blen, json_body ? json_body : ""
    );
    if (rlen <= 0 || schannel_write(&conn, req, (size_t)rlen) < 0) {
        schannel_close(&conn);
        return -1;
    }

    size_t line_cap = 65536u;
    char *line = (char *)malloc(line_cap);
    if (!line) {
        schannel_close(&conn);
        return -1;
    }
    size_t lpos = 0;
    int in_body = 0;
    int prev_cr = 0;
    int blank_state = 0;
    char chunk[1024];

    for (;;) {
        int n = schannel_read(&conn, chunk, sizeof(chunk));
        if (n <= 0) break;
        for (int i = 0; i < n; ++i) {
            char ch = chunk[i];
            if (!in_body) {
                if ((blank_state == 0 && ch == '\r') ||
                    (blank_state == 1 && ch == '\n') ||
                    (blank_state == 2 && ch == '\r') ||
                    (blank_state == 3 && ch == '\n')) {
                    blank_state++;
                    if (blank_state == 4) in_body = 1;
                } else {
                    blank_state = (ch == '\r') ? 1 : 0;
                }
                continue;
            }
            if (ch == '\n') {
                line[lpos] = '\0';
                if (on_line && lpos > 0) on_line(line, user_ctx);
                lpos = 0;
            } else if (ch != '\r' && lpos + 1 < line_cap) {
                line[lpos++] = ch;
            }
            prev_cr = (ch == '\r');
            (void)prev_cr;
        }
    }
    if (in_body && lpos > 0 && on_line) {
        line[lpos] = '\0';
        on_line(line, user_ctx);
    }

    free(line);
    schannel_close(&conn);
    return 0;
}

int lila_schannel_post_binary(
    const LilaSchannelAuth *auth,
    uint16_t port,
    const char *path,
    const char *json_body,
    uint8_t **out_buf,
    size_t *out_len
) {
    if (out_buf) *out_buf = NULL;
    if (out_len) *out_len = 0;
    SchannelConn conn;
    if (schannel_connect(&conn, auth, port) != 0) return -1;

    char req[8192];
    size_t blen = json_body ? strlen(json_body) : 0;
    int rlen = snprintf(
        req, sizeof(req),
        "POST %s HTTP/1.1\r\n"
        "Host: 127.0.0.1:%u\r\n"
        "Authorization: Bearer %s\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n%s",
        path, (unsigned)port,
        (auth && auth->bearer_token) ? auth->bearer_token : "",
        blen, json_body ? json_body : ""
    );
    if (rlen <= 0 || schannel_write(&conn, req, (size_t)rlen) < 0) {
        schannel_close(&conn);
        return -1;
    }

    size_t cap = 512 * 1024, total = 0;
    uint8_t *raw = (uint8_t *)malloc(cap);
    if (!raw) { schannel_close(&conn); return -1; }
    for (;;) {
        if (total + 8192 > cap) {
            if (cap >= 4 * 1024 * 1024) break;
            cap *= 2;
            uint8_t *nr = (uint8_t *)realloc(raw, cap);
            if (!nr) { free(raw); schannel_close(&conn); return -1; }
            raw = nr;
        }
        int n = schannel_read(&conn, raw + total, cap - total);
        if (n <= 0) break;
        total += (size_t)n;
    }
    schannel_close(&conn);

    /* Locate \r\n\r\n header boundary cleanly */
    size_t body_off = 0;
    for (size_t i = 0; i + 3 < total; ++i) {
        if (raw[i] == '\r' && raw[i+1] == '\n' && raw[i+2] == '\r' && raw[i+3] == '\n') {
            body_off = i + 4;
            break;
        }
    }
    int status = 0;
    if (body_off > 12) {
        char h0[32] = {0};
        size_t hl = body_off < 31 ? body_off : 31;
        memcpy(h0, raw, hl);
        sscanf(h0, "HTTP/%*s %d", &status);
    }
    if (status < 200 || status >= 300 || body_off == 0 || body_off >= total) {
        free(raw);
        return status > 0 ? status : -1;
    }
    size_t payload_len = total - body_off;
    uint8_t *payload = (uint8_t *)malloc(payload_len);
    if (!payload) { free(raw); return -1; }
    memcpy(payload, raw + body_off, payload_len);
    free(raw);
    if (out_buf) *out_buf = payload; else free(payload);
    if (out_len) *out_len = payload_len;
    return 0;
}

#endif /* _WIN32 */
