/*
 * lila_live.c — Gemini Live Bidirectional WebSocket Client (TLS via dlopen)
 */

#include "lila_live.h"
#include "../lila_hal.h"

#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#define LIVE_HOST "generativelanguage.googleapis.com"
#define LIVE_PORT 443
#define LIVE_WS_GUID "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
#define LIVE_MAX_FRAME_LEN (16u * 1024u * 1024u)

#define LILA_SSL_VERIFY_PEER 0x01
#define LILA_SSL_ERROR_WANT_READ  2
#define LILA_SSL_ERROR_WANT_WRITE 3

typedef const void *(*fn_tls_client_method_t)(void);
typedef void       *(*fn_ssl_ctx_new_t)(const void *);
typedef void        (*fn_ssl_ctx_free_t)(void *);
typedef void        (*fn_ssl_ctx_set_verify_t)(void *, int, void *);
typedef int         (*fn_ssl_ctx_set_def_paths_t)(void *);
typedef void       *(*fn_ssl_new_t)(void *);
typedef void        (*fn_ssl_free_t)(void *);
typedef int         (*fn_ssl_set_fd_t)(void *, int);
typedef int         (*fn_ssl_connect_t)(void *);
typedef long        (*fn_ssl_ctrl_t)(void *, int, long, void *);
typedef int         (*fn_ssl_read_t)(void *, void *, int);
typedef int         (*fn_ssl_write_t)(void *, const void *, int);
typedef int         (*fn_ssl_shutdown_t)(void *);
typedef int         (*fn_ssl_get_error_t)(const void *, int);
typedef int         (*fn_ssl_pending_t)(const void *);

struct LilaLiveSession {
    void *dl_crypto;
    void *dl_ssl;
    void *ssl_ctx;
    void *ssl;
    int   sock_fd;
    int   wake_pipe[2];

    fn_ssl_ctx_free_t p_ctx_free;
    fn_ssl_free_t     p_ssl_free;
    fn_ssl_read_t     p_ssl_read;
    fn_ssl_write_t    p_ssl_write;
    fn_ssl_shutdown_t p_ssl_shutdown;
    fn_ssl_get_error_t p_ssl_get_error;
    fn_ssl_pending_t  p_ssl_pending;

    pthread_mutex_t   mu;
    pthread_mutex_t   ssl_mu;
    pthread_t         thread;
    int               thread_started;
    int               connected;
    int               stop_flag;

    LilaLiveTextCb    on_text;
    void             *cb_ctx;
    char              model[128];
    unsigned long long msgs_sent;
    unsigned long long frames_sent;
    unsigned long long msgs_recv;
};

/* ---- Pure-C11 SHA-1 & Base64 ---- */

static uint32_t rotl32(uint32_t x, int n) {
    return (x << n) | (x >> (32 - n));
}

static void sha1_digest(const uint8_t *data, size_t len, uint8_t out[20]) {
    uint32_t h0 = 0x67452301u, h1 = 0xEFCDAB89u, h2 = 0x98BADCFEu,
             h3 = 0x10325476u, h4 = 0xC3D2E1F0u;

    size_t padded_len = ((len + 8u) / 64u + 1u) * 64u;
    uint8_t *msg = (uint8_t *)calloc(1, padded_len);
    if (!msg) return;
    if (len > 0) memcpy(msg, data, len);
    msg[len] = 0x80u;
    uint64_t bit_len = (uint64_t)len * 8u;
    for (int i = 0; i < 8; ++i) {
        msg[padded_len - 1u - (size_t)i] = (uint8_t)((bit_len >> (i * 8)) & 0xFFu);
    }

    for (size_t off = 0; off < padded_len; off += 64u) {
        uint32_t w[80];
        for (int i = 0; i < 16; ++i) {
            const uint8_t *b = msg + off + (size_t)i * 4u;
            w[i] = ((uint32_t)b[0] << 24) | ((uint32_t)b[1] << 16) |
                   ((uint32_t)b[2] << 8)  | (uint32_t)b[3];
        }
        for (int i = 16; i < 80; ++i) {
            w[i] = rotl32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
        }
        uint32_t a = h0, b = h1, c = h2, d = h3, e = h4;
        for (int i = 0; i < 80; ++i) {
            uint32_t f, k;
            if (i < 20)      { f = (b & c) | ((~b) & d);           k = 0x5A827999u; }
            else if (i < 40) { f = b ^ c ^ d;                      k = 0x6ED9EBA1u; }
            else if (i < 60) { f = (b & c) | (b & d) | (c & d);    k = 0x8F1BBCDCu; }
            else             { f = b ^ c ^ d;                      k = 0xCA62C1D6u; }
            uint32_t tmp = rotl32(a, 5) + f + e + k + w[i];
            e = d; d = c; c = rotl32(b, 30); b = a; a = tmp;
        }
        h0 += a; h1 += b; h2 += c; h3 += d; h4 += e;
    }
    free(msg);

    uint32_t hs[5] = {h0, h1, h2, h3, h4};
    for (int i = 0; i < 5; ++i) {
        out[i * 4 + 0] = (uint8_t)(hs[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(hs[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(hs[i] >> 8);
        out[i * 4 + 3] = (uint8_t)(hs[i]);
    }
}

static size_t b64_encode(const uint8_t *in, size_t len, char *out, size_t cap) {
    static const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t o = 0;
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = (uint32_t)in[i] << 16;
        if (i + 1 < len) v |= (uint32_t)in[i + 1] << 8;
        if (i + 2 < len) v |= (uint32_t)in[i + 2];
        if (o + 4 >= cap) break;
        out[o++] = tbl[(v >> 18) & 0x3Fu];
        out[o++] = tbl[(v >> 12) & 0x3Fu];
        out[o++] = (i + 1 < len) ? tbl[(v >> 6) & 0x3Fu] : '=';
        out[o++] = (i + 2 < len) ? tbl[v & 0x3Fu] : '=';
    }
    if (o < cap) out[o] = '\0';
    return o;
}

static void get_random_bytes(uint8_t *out, size_t len) {
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd >= 0) {
        size_t got = 0;
        while (got < len) {
            ssize_t n = read(fd, out + got, len - got);
            if (n <= 0) break;
            got += (size_t)n;
        }
        close(fd);
        if (got == len) return;
    }
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    uint64_t seed = (uint64_t)ts.tv_nsec ^ ((uint64_t)ts.tv_sec << 20) ^ (uint64_t)getpid();
    for (size_t i = 0; i < len; ++i) {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        out[i] = (uint8_t)(seed & 0xFFu);
    }
}

/* ---- Dynamic String Buffer & JSON Helpers ---- */

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} StrBuf;

static int sb_ensure(StrBuf *sb, size_t add) {
    if (sb->len + add + 1 <= sb->cap) return 0;
    size_t ncap = sb->cap ? sb->cap * 2u : 512u;
    while (ncap < sb->len + add + 1) ncap *= 2u;
    char *nd = (char *)realloc(sb->data, ncap);
    if (!nd) return -1;
    sb->data = nd;
    sb->cap = ncap;
    return 0;
}

static int sb_append(StrBuf *sb, const char *s, size_t n) {
    if (sb_ensure(sb, n) != 0) return -1;
    if (n > 0) memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
    return 0;
}

static int sb_append_cstr(StrBuf *sb, const char *s) {
    return sb_append(sb, s, s ? strlen(s) : 0);
}

static int sb_append_json_str(StrBuf *sb, const char *s) {
    if (!s) s = "";
    if (sb_append(sb, "\"", 1) != 0) return -1;
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        unsigned char c = *p;
        if (c == '"')       { if (sb_append(sb, "\\\"", 2) != 0) return -1; }
        else if (c == '\\') { if (sb_append(sb, "\\\\", 2) != 0) return -1; }
        else if (c == '\n') { if (sb_append(sb, "\\n", 2) != 0) return -1; }
        else if (c == '\r') { if (sb_append(sb, "\\r", 2) != 0) return -1; }
        else if (c == '\t') { if (sb_append(sb, "\\t", 2) != 0) return -1; }
        else if (c < 0x20)  {
            char esc[7];
            snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)c);
            if (sb_append(sb, esc, 6) != 0) return -1;
        } else {
            if (sb_append(sb, (const char *)&c, 1) != 0) return -1;
        }
    }
    return sb_append(sb, "\"", 1);
}

static const char *json_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static const char *json_parse_string(const char *p, const char *end, StrBuf *out) {
    if (p >= end || *p != '"') return NULL;
    p++;
    if (out) { out->len = 0; if (out->data) out->data[0] = '\0'; }
    while (p < end) {
        char c = *p++;
        if (c == '"') return p;
        if (c == '\\') {
            if (p >= end) return NULL;
            char e = *p++;
            char rep = e;
            if (e == 'n') rep = '\n';
            else if (e == 'r') rep = '\r';
            else if (e == 't') rep = '\t';
            else if (e == 'b') rep = '\b';
            else if (e == 'f') rep = '\f';
            else if (e == 'u' && p + 4 <= end) {
                int h0 = hex_val(p[0]), h1 = hex_val(p[1]),
                    h2 = hex_val(p[2]), h3 = hex_val(p[3]);
                if (h0 >= 0 && h1 >= 0 && h2 >= 0 && h3 >= 0) {
                    uint32_t cp = (uint32_t)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                    p += 4;
                    if (out) {
                        if (cp < 0x80u) {
                            char u[1] = { (char)cp };
                            sb_append(out, u, 1);
                        } else if (cp < 0x800u) {
                            char u[2] = { (char)(0xC0u | (cp >> 6)), (char)(0x80u | (cp & 0x3Fu)) };
                            sb_append(out, u, 2);
                        } else {
                            char u[3] = {
                                (char)(0xE0u | (cp >> 12)),
                                (char)(0x80u | ((cp >> 6) & 0x3Fu)),
                                (char)(0x80u | (cp & 0x3Fu))
                            };
                            sb_append(out, u, 3);
                        }
                    }
                    continue;
                }
            }
            if (out) sb_append(out, &rep, 1);
        } else {
            if (out) sb_append(out, &c, 1);
        }
    }
    return NULL;
}

static const char *json_skip_value(const char *p, const char *end) {
    p = json_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') return json_parse_string(p, end, NULL);
    if (*p == '{' || *p == '[') {
        char open_c = *p++;
        char close_c = (open_c == '{') ? '}' : ']';
        int depth = 1;
        while (p < end && depth > 0) {
            if (*p == '"') {
                p = json_parse_string(p, end, NULL);
                if (!p) return NULL;
            } else if (*p == open_c) {
                depth++;
                p++;
            } else if (*p == close_c) {
                depth--;
                p++;
            } else {
                p++;
            }
        }
        return (depth == 0) ? p : NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' &&
           *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') {
        p++;
    }
    return p;
}

static const char *json_find_key(const char *obj, const char *end, const char *key) {
    const char *p = json_ws(obj, end);
    if (p >= end || *p != '{') return NULL;
    p = json_ws(p + 1, end);
    StrBuf kbuf = {0};
    while (p < end && *p != '}') {
        if (*p != '"') break;
        p = json_parse_string(p, end, &kbuf);
        if (!p) break;
        p = json_ws(p, end);
        if (p >= end || *p != ':') break;
        p = json_ws(p + 1, end);
        if (kbuf.data && strcmp(kbuf.data, key) == 0) {
            free(kbuf.data);
            return p;
        }
        p = json_skip_value(p, end);
        if (!p) break;
        p = json_ws(p, end);
        if (p < end && *p == ',') p = json_ws(p + 1, end);
    }
    free(kbuf.data);
    return NULL;
}

static void handle_gemini_json(LilaLiveSession *s, const char *json, size_t len) {
    const char *end = json + len;
    const char *sc = json_find_key(json, end, "serverContent");
    if (!sc) return;
    const char *mt = json_find_key(sc, end, "modelTurn");
    if (!mt) return;
    const char *parts = json_find_key(mt, end, "parts");
    if (!parts) return;

    const char *p = json_ws(parts, end);
    if (p >= end || *p != '[') return;
    p = json_ws(p + 1, end);

    StrBuf text_buf = {0};
    while (p < end && *p != ']') {
        if (*p == '{') {
            const char *t_val = json_find_key(p, end, "text");
            const char *th_val = json_find_key(p, end, "thought");
            int is_thought = 0;
            if (th_val) {
                const char *tw = json_ws(th_val, end);
                if (tw + 4 <= end && strncmp(tw, "true", 4) == 0) is_thought = 1;
            }
            if (t_val && *t_val == '"') {
                if (json_parse_string(t_val, end, &text_buf) != NULL &&
                    text_buf.data && text_buf.len > 0 && s->on_text) {
                    s->on_text(text_buf.data, is_thought, s->cb_ctx);
                }
            }
        }
        p = json_skip_value(p, end);
        if (!p) break;
        p = json_ws(p, end);
        if (p < end && *p == ',') p = json_ws(p + 1, end);
    }
    free(text_buf.data);
}

/* ---- TLS & WebSocket Transport ---- */

static int tls_write_all_locked(LilaLiveSession *s, const uint8_t *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        int chunk = (len - sent > 65536u) ? 65536 : (int)(len - sent);
        int n = s->p_ssl_write(s->ssl, buf + sent, chunk);
        if (n > 0) {
            sent += (size_t)n;
            continue;
        }
        int err = s->p_ssl_get_error(s->ssl, n);
        if (err == LILA_SSL_ERROR_WANT_WRITE || err == LILA_SSL_ERROR_WANT_READ) {
            struct pollfd pfd;
            pfd.fd = s->sock_fd;
            pfd.events = (err == LILA_SSL_ERROR_WANT_WRITE) ? POLLOUT : POLLIN;
            pfd.revents = 0;
            int rc = poll(&pfd, 1, 200);
            if (rc < 0 && errno != EINTR) return -1;
            pthread_mutex_lock(&s->mu);
            int stop = s->stop_flag;
            pthread_mutex_unlock(&s->mu);
            if (stop) return -1;
            continue;
        }
        return -1;
    }
    return 0;
}

static int ws_send_frame(LilaLiveSession *s, uint8_t opcode, const uint8_t *payload, size_t len) {
    uint8_t hdr[14];
    size_t hlen = 0;
    hdr[hlen++] = (uint8_t)(0x80u | (opcode & 0x0Fu));
    if (len <= 125u) {
        hdr[hlen++] = (uint8_t)(0x80u | (uint8_t)len);
    } else if (len <= 65535u) {
        hdr[hlen++] = 0x80u | 126u;
        hdr[hlen++] = (uint8_t)((len >> 8) & 0xFFu);
        hdr[hlen++] = (uint8_t)(len & 0xFFu);
    } else {
        hdr[hlen++] = 0x80u | 127u;
        uint64_t l64 = (uint64_t)len;
        for (int i = 7; i >= 0; --i) {
            hdr[hlen++] = (uint8_t)((l64 >> (i * 8)) & 0xFFu);
        }
    }

    uint8_t mask[4];
    get_random_bytes(mask, 4);
    memcpy(hdr + hlen, mask, 4);
    hlen += 4;

    uint8_t *frame = (uint8_t *)malloc(hlen + len);
    if (!frame) return -1;
    memcpy(frame, hdr, hlen);
    for (size_t i = 0; i < len; ++i) {
        frame[hlen + i] = payload[i] ^ mask[i & 3u];
    }

    pthread_mutex_lock(&s->ssl_mu);
    int rc = -1;
    if (s->ssl) {
        rc = tls_write_all_locked(s, frame, hlen + len);
    }
    pthread_mutex_unlock(&s->ssl_mu);

    free(frame);
    return rc;
}

static int ci_strstr_header(const char *headers, const char *name, char *val_out, size_t val_cap) {
    size_t nlen = strlen(name);
    const char *p = headers;
    while (*p) {
        const char *eol = strstr(p, "\r\n");
        if (!eol) break;
        if ((size_t)(eol - p) > nlen + 1 && p[nlen] == ':') {
            int match = 1;
            for (size_t i = 0; i < nlen; ++i) {
                if (tolower((unsigned char)p[i]) != tolower((unsigned char)name[i])) {
                    match = 0;
                    break;
                }
            }
            if (match) {
                const char *v = p + nlen + 1;
                while (v < eol && (*v == ' ' || *v == '\t')) v++;
                const char *ve = eol;
                while (ve > v && (ve[-1] == ' ' || ve[-1] == '\t')) ve--;
                size_t vlen = (size_t)(ve - v);
                if (vlen >= val_cap) vlen = val_cap - 1;
                memcpy(val_out, v, vlen);
                val_out[vlen] = '\0';
                return 0;
            }
        }
        p = eol + 2;
    }
    return -1;
}

static int ws_handshake(LilaLiveSession *s, const char *api_key, char *err_buf, size_t err_cap) {
    uint8_t nonce[16];
    char ws_key[32];
    get_random_bytes(nonce, sizeof(nonce));
    b64_encode(nonce, sizeof(nonce), ws_key, sizeof(ws_key));

    StrBuf req = {0};
    sb_append_cstr(&req, "GET /ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key=");
    sb_append_cstr(&req, api_key ? api_key : "");
    sb_append_cstr(&req, " HTTP/1.1\r\nHost: " LIVE_HOST "\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: ");
    sb_append_cstr(&req, ws_key);
    sb_append_cstr(&req, "\r\nSec-WebSocket-Version: 13\r\n\r\n");

    if (!req.data || tls_write_all_locked(s, (const uint8_t *)req.data, req.len) != 0) {
        free(req.data);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "WebSocket upgrade write failed");
        return -1;
    }
    free(req.data);

    char resp[16384];
    size_t rlen = 0;
    const char *hdr_end = NULL;
    while (rlen + 1 < sizeof(resp)) {
        int n = s->p_ssl_read(s->ssl, resp + rlen, (int)(sizeof(resp) - 1 - rlen));
        if (n <= 0) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "WebSocket upgrade read failed");
            return -1;
        }
        rlen += (size_t)n;
        resp[rlen] = '\0';
        hdr_end = strstr(resp, "\r\n\r\n");
        if (hdr_end) break;
    }
    if (!hdr_end) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "WebSocket upgrade header too large");
        return -1;
    }

    if (strncmp(resp, "HTTP/1.1 101", 12) != 0 && strncmp(resp, "HTTP/1.0 101", 12) != 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "WebSocket upgrade rejected (not 101)");
        return -1;
    }

    char expected_src[96];
    snprintf(expected_src, sizeof(expected_src), "%s%s", ws_key, LIVE_WS_GUID);
    uint8_t sha1[20];
    sha1_digest((const uint8_t *)expected_src, strlen(expected_src), sha1);
    char expected_accept[64];
    b64_encode(sha1, sizeof(sha1), expected_accept, sizeof(expected_accept));

    char got_accept[128];
    if (ci_strstr_header(resp, "Sec-WebSocket-Accept", got_accept, sizeof(got_accept)) != 0 ||
        strcmp(got_accept, expected_accept) != 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "Invalid Sec-WebSocket-Accept");
        return -1;
    }
    return 0;
}

static void *live_reader_thread(void *arg) {
    LilaLiveSession *s = (LilaLiveSession *)arg;
    uint8_t *rx = NULL;
    size_t rx_len = 0, rx_cap = 0;

    uint8_t *frag = NULL;
    size_t frag_len = 0, frag_cap = 0;
    uint8_t frag_opcode = 0;

    for (;;) {
        pthread_mutex_lock(&s->mu);
        int stop = s->stop_flag;
        pthread_mutex_unlock(&s->mu);
        if (stop) break;

        pthread_mutex_lock(&s->ssl_mu);
        int pending = (s->ssl && s->p_ssl_pending) ? s->p_ssl_pending(s->ssl) : 0;
        pthread_mutex_unlock(&s->ssl_mu);

        if (pending <= 0) {
            struct pollfd pfds[2];
            pfds[0].fd = s->wake_pipe[0];
            pfds[0].events = POLLIN;
            pfds[0].revents = 0;
            pfds[1].fd = s->sock_fd;
            pfds[1].events = POLLIN;
            pfds[1].revents = 0;

            int rc = poll(pfds, 2, -1);
            if (rc < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR)) {
                char drain[64];
                while (read(s->wake_pipe[0], drain, sizeof(drain)) > 0) {}
                break;
            }
        }

        uint8_t tmp[16384];
        pthread_mutex_lock(&s->ssl_mu);
        int n = s->ssl ? s->p_ssl_read(s->ssl, tmp, (int)sizeof(tmp)) : -1;
        int ssl_err = (n <= 0 && s->ssl) ? s->p_ssl_get_error(s->ssl, n) : 0;
        pthread_mutex_unlock(&s->ssl_mu);

        if (n > 0) {
            if (rx_len + (size_t)n > rx_cap) {
                size_t ncap = rx_cap ? rx_cap * 2u : 32768u;
                while (ncap < rx_len + (size_t)n) ncap *= 2u;
                uint8_t *nrx = (uint8_t *)realloc(rx, ncap);
                if (!nrx) break;
                rx = nrx;
                rx_cap = ncap;
            }
            memcpy(rx + rx_len, tmp, (size_t)n);
            rx_len += (size_t)n;
        } else {
            if (ssl_err == LILA_SSL_ERROR_WANT_READ || ssl_err == LILA_SSL_ERROR_WANT_WRITE) {
                continue;
            }
            break;
        }

        /* Decode all complete WebSocket frames in rx */
        size_t pos = 0;
        int fatal = 0;
        while (pos + 2 <= rx_len) {
            uint8_t b0 = rx[pos];
            uint8_t b1 = rx[pos + 1];
            int fin = (b0 & 0x80u) != 0;
            uint8_t opcode = b0 & 0x0Fu;
            int masked = (b1 & 0x80u) != 0;
            uint64_t plen = b1 & 0x7Fu;
            size_t hlen = 2;

            if (plen == 126u) {
                if (pos + 4 > rx_len) break;
                plen = ((uint64_t)rx[pos + 2] << 8) | (uint64_t)rx[pos + 3];
                hlen += 2;
            } else if (plen == 127u) {
                if (pos + 10 > rx_len) break;
                plen = 0;
                for (int i = 0; i < 8; ++i) plen = (plen << 8) | (uint64_t)rx[pos + 2 + i];
                hlen += 8;
            }

            if (plen > LIVE_MAX_FRAME_LEN) { fatal = 1; break; }
            if (masked) {
                if (pos + hlen + 4 > rx_len) break;
                hlen += 4;
            }
            if (pos + hlen + (size_t)plen > rx_len) break;

            uint8_t *payload = rx + pos + hlen;
            if (masked) {
                const uint8_t *m = rx + pos + hlen - 4;
                for (size_t i = 0; i < (size_t)plen; ++i) payload[i] ^= m[i & 3u];
            }

            pos += hlen + (size_t)plen;

            if (opcode == 0x8u) { /* Close */
                ws_send_frame(s, 0x8u, NULL, 0);
                fatal = 1;
                break;
            } else if (opcode == 0x9u) { /* Ping -> Pong */
                size_t pong_len = (plen <= 125u) ? (size_t)plen : 125u;
                ws_send_frame(s, 0xAu, payload, pong_len);
            } else if (opcode == 0xAu) { /* Pong */
                /* no-op */
            } else if (opcode == 0x1u || opcode == 0x2u || opcode == 0x0u) {
                if (opcode != 0x0u) {
                    frag_len = 0;
                    frag_opcode = opcode;
                }
                if (frag_len + (size_t)plen + 1 > frag_cap) {
                    size_t ncap = frag_cap ? frag_cap * 2u : 32768u;
                    while (ncap < frag_len + (size_t)plen + 1) ncap *= 2u;
                    uint8_t *nf = (uint8_t *)realloc(frag, ncap);
                    if (!nf) { fatal = 1; break; }
                    frag = nf;
                    frag_cap = ncap;
                }
                if (plen > 0) memcpy(frag + frag_len, payload, (size_t)plen);
                frag_len += (size_t)plen;

                if (fin) {
                    pthread_mutex_lock(&s->mu);
                    s->msgs_recv++;
                    pthread_mutex_unlock(&s->mu);

                    if (frag_opcode == 0x1u && frag) {
                        frag[frag_len] = '\0';
                        handle_gemini_json(s, (const char *)frag, frag_len);
                    }
                    frag_len = 0;
                }
            }
        }

        if (pos > 0) {
            if (pos < rx_len) memmove(rx, rx + pos, rx_len - pos);
            rx_len -= pos;
        }
        if (fatal) break;
    }

    pthread_mutex_lock(&s->mu);
    s->connected = 0;
    pthread_mutex_unlock(&s->mu);

    free(frag);
    free(rx);
    return NULL;
}

LilaLiveSession *lila_live_connect(const char *api_key, const char *model,
                                   const char *system_prompt,
                                   LilaLiveTextCb on_text, void *cb_ctx,
                                   char *err_buf, size_t err_cap) {
    signal(SIGPIPE, SIG_IGN);
    if (!api_key || !api_key[0]) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "missing api_key");
        return NULL;
    }

    LilaLiveSession *s = (LilaLiveSession *)calloc(1, sizeof(LilaLiveSession));
    if (!s) return NULL;
    s->sock_fd = -1;
    s->wake_pipe[0] = -1;
    s->wake_pipe[1] = -1;
    s->on_text = on_text;
    s->cb_ctx = cb_ctx;
    pthread_mutex_init(&s->mu, NULL);
    pthread_mutex_init(&s->ssl_mu, NULL);

    const char *eff_model = (model && model[0]) ? model : "gemini-2.5-flash";
    if (strncmp(eff_model, "models/", 7) == 0) {
        snprintf(s->model, sizeof(s->model), "%s", eff_model);
    } else {
        snprintf(s->model, sizeof(s->model), "models/%s", eff_model);
    }

    if (pipe(s->wake_pipe) != 0) {
        lila_live_close(s);
        return NULL;
    }

    s->dl_crypto = dlopen("libcrypto.so.3", RTLD_NOW | RTLD_GLOBAL);
    if (!s->dl_crypto) s->dl_crypto = dlopen("libcrypto.so.1.1", RTLD_NOW | RTLD_GLOBAL);
    if (!s->dl_crypto) s->dl_crypto = dlopen("libcrypto.so", RTLD_NOW | RTLD_GLOBAL);

    s->dl_ssl = dlopen("libssl.so.3", RTLD_NOW | RTLD_LOCAL);
    if (!s->dl_ssl) s->dl_ssl = dlopen("libssl.so.1.1", RTLD_NOW | RTLD_LOCAL);
    if (!s->dl_ssl) s->dl_ssl = dlopen("libssl.so", RTLD_NOW | RTLD_LOCAL);
    if (!s->dl_ssl) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "libssl.so.3 not found");
        lila_live_close(s);
        return NULL;
    }

    fn_tls_client_method_t     p_method     = (fn_tls_client_method_t)dlsym(s->dl_ssl, "TLS_client_method");
    fn_ssl_ctx_new_t           p_ctx_new    = (fn_ssl_ctx_new_t)dlsym(s->dl_ssl, "SSL_CTX_new");
    fn_ssl_ctx_set_verify_t    p_set_verify = (fn_ssl_ctx_set_verify_t)dlsym(s->dl_ssl, "SSL_CTX_set_verify");
    fn_ssl_ctx_set_def_paths_t p_def_paths  = (fn_ssl_ctx_set_def_paths_t)dlsym(s->dl_ssl, "SSL_CTX_set_default_verify_paths");
    fn_ssl_new_t               p_ssl_new    = (fn_ssl_new_t)dlsym(s->dl_ssl, "SSL_new");
    fn_ssl_set_fd_t            p_ssl_set_fd = (fn_ssl_set_fd_t)dlsym(s->dl_ssl, "SSL_set_fd");
    fn_ssl_connect_t           p_ssl_conn   = (fn_ssl_connect_t)dlsym(s->dl_ssl, "SSL_connect");
    fn_ssl_ctrl_t              p_ssl_ctrl   = (fn_ssl_ctrl_t)dlsym(s->dl_ssl, "SSL_ctrl");

    s->p_ctx_free      = (fn_ssl_ctx_free_t)dlsym(s->dl_ssl, "SSL_CTX_free");
    s->p_ssl_free      = (fn_ssl_free_t)dlsym(s->dl_ssl, "SSL_free");
    s->p_ssl_read      = (fn_ssl_read_t)dlsym(s->dl_ssl, "SSL_read");
    s->p_ssl_write     = (fn_ssl_write_t)dlsym(s->dl_ssl, "SSL_write");
    s->p_ssl_shutdown  = (fn_ssl_shutdown_t)dlsym(s->dl_ssl, "SSL_shutdown");
    s->p_ssl_get_error = (fn_ssl_get_error_t)dlsym(s->dl_ssl, "SSL_get_error");
    s->p_ssl_pending   = (fn_ssl_pending_t)dlsym(s->dl_ssl, "SSL_pending");

    if (!p_method || !p_ctx_new || !s->p_ctx_free || !p_ssl_new || !s->p_ssl_free ||
        !p_ssl_set_fd || !p_ssl_conn || !s->p_ssl_read || !s->p_ssl_write ||
        !s->p_ssl_shutdown || !s->p_ssl_get_error) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "missing OpenSSL client symbols");
        lila_live_close(s);
        return NULL;
    }

    s->ssl_ctx = p_ctx_new(p_method());
    if (!s->ssl_ctx) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "SSL_CTX_new failed");
        lila_live_close(s);
        return NULL;
    }
    if (p_def_paths) (void)p_def_paths(s->ssl_ctx);
    if (p_set_verify) p_set_verify(s->ssl_ctx, LILA_SSL_VERIFY_PEER, NULL);

    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(LIVE_HOST, "443", &hints, &res) != 0 || !res) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "DNS resolve failed for %s", LIVE_HOST);
        lila_live_close(s);
        return NULL;
    }

    int fd = -1;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        struct timeval tv = {15, 0};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        if (connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "TCP connect failed to %s:%d", LIVE_HOST, LIVE_PORT);
        lila_live_close(s);
        return NULL;
    }
    s->sock_fd = fd;

    s->ssl = p_ssl_new(s->ssl_ctx);
    if (!s->ssl) {
        lila_live_close(s);
        return NULL;
    }
    if (p_ssl_ctrl) (void)p_ssl_ctrl(s->ssl, 55 /* SNI */, 0, (void *)LIVE_HOST);
    if (p_ssl_set_fd(s->ssl, fd) != 1 || p_ssl_conn(s->ssl) != 1) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "TLS handshake failed");
        lila_live_close(s);
        return NULL;
    }

    if (ws_handshake(s, api_key, err_buf, err_cap) != 0) {
        lila_live_close(s);
        return NULL;
    }

    /* Switch socket to non-blocking for concurrent reader/writer */
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags >= 0) (void)fcntl(fd, F_SETFL, flags | O_NONBLOCK);

    /* Send initial Gemini Live setup JSON frame */
    StrBuf setup = {0};
    sb_append_cstr(&setup, "{\"setup\":{\"model\":");
    sb_append_json_str(&setup, s->model);
    sb_append_cstr(&setup, ",\"generationConfig\":{\"responseModalities\":[\"TEXT\"]},\"systemInstruction\":{\"parts\":[{\"text\":");
    sb_append_json_str(&setup, system_prompt ? system_prompt : "");
    sb_append_cstr(&setup, "}]}}}");

    if (!setup.data || ws_send_frame(s, 0x1u, (const uint8_t *)setup.data, setup.len) != 0) {
        free(setup.data);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "failed to send setup frame");
        lila_live_close(s);
        return NULL;
    }
    free(setup.data);

    s->connected = 1;
    if (pthread_create(&s->thread, NULL, live_reader_thread, s) != 0) {
        s->connected = 0;
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "failed to start reader thread");
        lila_live_close(s);
        return NULL;
    }
    s->thread_started = 1;
    return s;
}

int lila_live_send_text(LilaLiveSession *s, const char *text) {
    if (!s || !text || !lila_live_is_connected(s)) return -1;

    StrBuf sb = {0};
    sb_append_cstr(&sb, "{\"clientContent\":{\"turns\":[{\"role\":\"user\",\"parts\":[{\"text\":");
    sb_append_json_str(&sb, text);
    sb_append_cstr(&sb, "}]}],\"turnComplete\":true}}");
    if (!sb.data) return -1;

    int rc = ws_send_frame(s, 0x1u, (const uint8_t *)sb.data, sb.len);
    free(sb.data);
    if (rc == 0) {
        pthread_mutex_lock(&s->mu);
        s->msgs_sent++;
        pthread_mutex_unlock(&s->mu);
    }
    return rc;
}

int lila_live_send_frame(LilaLiveSession *s, const char *jpeg_b64) {
    if (!s || !jpeg_b64 || !lila_live_is_connected(s)) return -1;

    StrBuf sb = {0};
    sb_append_cstr(&sb, "{\"realtimeInput\":{\"mediaChunks\":[{\"mimeType\":\"image/jpeg\",\"data\":");
    sb_append_json_str(&sb, jpeg_b64);
    sb_append_cstr(&sb, "}]}}");
    if (!sb.data) return -1;

    int rc = ws_send_frame(s, 0x1u, (const uint8_t *)sb.data, sb.len);
    free(sb.data);
    if (rc == 0) {
        pthread_mutex_lock(&s->mu);
        s->frames_sent++;
        pthread_mutex_unlock(&s->mu);
    }
    return rc;
}

int lila_live_is_connected(LilaLiveSession *s) {
    if (!s) return 0;
    pthread_mutex_lock(&s->mu);
    int c = (s->connected && !s->stop_flag) ? 1 : 0;
    pthread_mutex_unlock(&s->mu);
    return c;
}

int lila_live_status_json(LilaLiveSession *s, char *out, size_t cap) {
    if (!out || cap == 0) return -1;
    if (!s) {
        return snprintf(out, cap, "{\"connected\":false}");
    }
    pthread_mutex_lock(&s->mu);
    int conn = (s->connected && !s->stop_flag) ? 1 : 0;
    unsigned long long ms = s->msgs_sent;
    unsigned long long fs = s->frames_sent;
    unsigned long long mr = s->msgs_recv;
    char mod[128];
    snprintf(mod, sizeof(mod), "%s", s->model);
    pthread_mutex_unlock(&s->mu);

    return snprintf(out, cap,
                    "{\"connected\":%s,\"model\":\"%s\",\"msgs_sent\":%llu,\"frames_sent\":%llu,\"msgs_recv\":%llu}",
                    conn ? "true" : "false", mod, ms, fs, mr);
}

void lila_live_close(LilaLiveSession *s) {
    if (!s) return;

    pthread_mutex_lock(&s->mu);
    s->stop_flag = 1;
    s->connected = 0;
    pthread_mutex_unlock(&s->mu);

    if (s->wake_pipe[1] >= 0) {
        char b = 1;
        ssize_t r = write(s->wake_pipe[1], &b, 1);
        (void)r;
    }

    if (s->thread_started) {
        pthread_join(s->thread, NULL);
        s->thread_started = 0;
    }

    if (s->ssl) {
        if (s->p_ssl_shutdown) s->p_ssl_shutdown(s->ssl);
        if (s->p_ssl_free) s->p_ssl_free(s->ssl);
        s->ssl = NULL;
    }
    if (s->sock_fd >= 0) {
        close(s->sock_fd);
        s->sock_fd = -1;
    }
    if (s->ssl_ctx && s->p_ctx_free) {
        s->p_ctx_free(s->ssl_ctx);
        s->ssl_ctx = NULL;
    }
    if (s->wake_pipe[0] >= 0) close(s->wake_pipe[0]);
    if (s->wake_pipe[1] >= 0) close(s->wake_pipe[1]);
    if (s->dl_ssl) dlclose(s->dl_ssl);
    if (s->dl_crypto) dlclose(s->dl_crypto);

    pthread_mutex_destroy(&s->ssl_mu);
    pthread_mutex_destroy(&s->mu);
    free(s);
}
